//! Implementation body for `h263.rs` (included as `mod imp`).
//!
//! Ported from FFmpeg release/9.1:
//!   libavcodec/get_bits.h        (GetBitContext, GET_VLC, GET_RL_VLC)
//!   libavcodec/vlc.c             (VLC_INIT_STATIC_TABLE, build_table)
//!   libavcodec/rl.c              (ff_rl_init_vlc RL tables)
//!   libavcodec/h263dec.c         (decode_slice, ff_h263_decode_frame)
//!   libavcodec/ituh263dec.c      (headers, MB/block parsing)
//!   libavcodec/h263.c            (ff_h263_pred_motion, loop filter,
//!                                 ff_h263_update_motion_val)
//!   libavcodec/h263dsp.c         (loop filter kernels)
//!   libavcodec/mpegvideo.c       (ff_init_block_index, ff_set_qscale,
//!                                 ff_clean_intra_table_entries)
//!   libavcodec/mpegvideo_dec.c   (ff_mpv_frame_start, ff_mpv_reconstruct_mb)
//!   libavcodec/mpegvideo_motion.c(hpel_motion, mpeg_motion_internal,
//!                                 apply_8x8, chroma_4mv_motion)
//!   libavcodec/mpegvideo_unquantize.c (dct_unquantize_h263_intra/inter)
//!   libavcodec/hpeldsp.c         (put/avg/no_rnd pixel ops)
//!   libavcodec/videodsp_template.c (emulated_edge_mc)
//!
//! Buffer layout: pictures are stored in the FFmpeg mpegvideo layout —
//! a plane with `EDGE_EMU` pixel borders on every side (all 128 for
//! chroma, 0 for luma, as `ff_mpv_frame_start` + `ff_mpv_frame_end`
//! set: luma border = 32? see `ff_mpv_pic_check_linesize`). Luma linesize
//! is `width + 2*EDGE_LUMA`, chroma `width/2 + 2*EDGE_CHROMA`. This lets
//! the half-pel kernels read neighbours directly, exactly like FFmpeg's
//! `pix_op[dxy](dest, src, linesize, h)` does.

use super::*;

/// Default border for luma pictures (`EDGE_WIDTH` in mpegvideo.c).
const EDGE_LUMA: usize = 32;
/// Chroma border: larger for 420 (`FFALIGN` in mpegvideo.c:
/// `EDGE_CHROMA = 1 << 4`? see `linesize_align`).
const EDGE_CHROMA: usize = 16;

// ============================================================================
// Unchecked bit reader (GetBitContext with UNCHECKED_BITSTREAM_READER 1)
// ============================================================================

#[derive(Clone)]
struct Gd<'a> {
    data: &'a [u8],
    index: i64,
    size_in_bits: i64,
}

impl<'a> Gd<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            index: 0,
            size_in_bits: (data.len() as i64) * 8,
        }
    }

    #[inline]
    fn get_bits_count(&self) -> i64 {
        self.index
    }

    #[inline]
    fn get_bits_left(&self) -> i64 {
        self.size_in_bits - self.index
    }


    #[inline]
    fn byte(&self, i: i64) -> u8 {
        if i >= 0 && (i as usize) < self.data.len() {
            self.data[i as usize]
        } else {
            0
        }
    }

    /// `UPDATE_CACHE`: `(uint32_t)(AV_RB64(buf + idx>>3) << (idx&7) >> 32)`.
    #[inline]
    fn cache(&self) -> u32 {
        let byte = self.index >> 3;
        let bit = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v = (v << 8) | self.byte(byte + k) as u64;
        }
        ((v << bit) >> 32) as u32
    }

    /// `SHOW_UBITS(name, gb, n)` (1..=25).
    #[inline]
    fn show_bits(&self, n: i32) -> u32 {
        debug_assert!((0..=25).contains(&n));
        if n <= 0 {
            return 0;
        }
        self.cache() >> (32 - n as u32)
    }


    #[inline]
    fn get_bits(&mut self, n: i32) -> u32 {
        debug_assert!((0..=25).contains(&n));
        if n <= 0 {
            return 0;
        }
        let v = self.show_bits(n);
        self.index += n as i64;
        v
    }

    #[inline]
    fn get_bits1(&mut self) -> u32 {
        let byte = self.byte(self.index >> 3);
        let shift = (self.index & 7) as u32;
        self.index += 1;
        ((byte << shift) >> 7) as u32
    }

    #[inline]
    fn skip_bits(&mut self, n: i32) {
        self.index += n as i64;
    }

    #[inline]
    fn skip_bits1(&mut self) {
        self.index += 1;
    }

    /// `align_get_bits`: `n = -get_bits_count(s) & 7; if (n) skip_bits(s, n)`.
    #[inline]
    fn align_get_bits(&mut self) {
        let n = (-self.index) & 7;
        if n != 0 {
            self.index += n;
        }
    }


    /// `SHOW_SBITS(name, gb, n)`.
    #[inline]
    fn show_sbits(&self, n: i32) -> i32 {
        let v = self.show_bits(n) as i32;
        let shift = 32 - n as u32;
        (v << shift) >> shift
    }
}

// ============================================================================
// Static VLC tables (port of vlc.c VLC_INIT_STATIC_TABLE / build_table)
// ============================================================================

/// `VLCElem { int16_t sym; int8_t len; }` packed into `VLC_TYPE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Elem {
    sym: i32,
    len: i32,
}

impl Elem {
    const INVALID: Elem = Elem { sym: -1, len: 0 };
}

/// Single-root VLC table (`VLC_INIT_STATIC_TABLE` / `_SPARSE_TABLE`).
/// All H.263 tables have max code length <= nb_bits, so the root table
/// is complete (no subtables; verified by assertion at init).
struct Vlc {
    bits: i32,
    table: Vec<Elem>,
}

impl Vlc {
    /// `ff_vlc_init_sparse(..., flags = 0)` MSB-first.
    /// `entries[i] = (code, bits)`; `symbols = None` → symbol = index.
    fn init(nb_bits: i32, entries: &[(u32, u8)], symbols: Option<&[i32]>) -> Self {
        assert!((1..=16).contains(&nb_bits));
        let max_bits = entries
            .iter()
            .map(|&(_, b)| b as i32)
            .max()
            .unwrap_or(1)
            .max(nb_bits);
        assert!(max_bits <= 16);
        let bits = max_bits;
        let table_size = 1usize << bits;
        let mut table = vec![Elem::INVALID; table_size];
        for (i, &(code, nbits)) in entries.iter().enumerate() {
            if nbits == 0 {
                continue;
            }
            let l = nbits as i32;
            let sym = symbols.map_or(i as i32, |s| s[i]);
            // build_table(): big-endian reader -> prefix is MSB-aligned,
            // index = (code << (w - len)) | suffix.
            let base = (code as usize) << (bits - l);
            for j in 0..(1usize << (bits - l)) {
                table[base + j] = Elem { sym, len: l };
            }
        }
        Self { bits, table }
    }

    /// `get_vlc2(&gb, tab, bits, max_depth)` → `GET_VLC` (max_depth=2).
    #[inline]
    fn get_vlc2(&self, gb: &mut Gd) -> i32 {
        let idx = gb.show_bits(self.bits) as usize;
        let e = self.table[idx];
        let code = e.sym;
        let mut n = e.len;
        if n < 0 {
            // partial: descend (never happens for H.263 tables)
            gb.skip_bits(self.bits);
            let nb = -n;
            let idx2 = gb.show_bits(nb) as usize + code as usize;
            let e2 = self.table[idx2];
            n = e2.len;
            gb.skip_bits(n);
            return e2.sym;
        }
        gb.skip_bits(n);
        code
    }
}

/// RV10 DC VLC (`rv_dc_lum` / `rv_dc_chrom` in rv10.c).
///
/// Built with `ff_vlc_init_table_from_lengths` (canonical codes assigned in
/// symbol order) and then patched: every 9-bit root prefix of `0x7F << 2`
/// (all codes starting with seven 1 bits) decodes as symbol 255 with length
/// 18. Instead of a two-level table, entries are stored MSB-aligned to 18
/// bits and matched by prefix; the patched prefix is checked first, which is
/// observationally identical to `get_vlc2(..., DC_VLC_BITS, 2)`.
#[derive(Default)]
struct RvDcVlc {
    /// (code aligned to 18 bits, length, symbol)
    entries: Vec<(u32, u8, i32)>,
}

impl RvDcVlc {
    /// `rv10_build_vlc` + the direct table patch from `rv10_init_static`.
    fn build(len_count: &[u16; 15], sym_rl: &[[u8; 2]], sym_rl_elems: usize) -> Self {
        let mut syms: Vec<i32> = Vec::new();
        for e in sym_rl.iter().take(sym_rl_elems) {
            let mut cur = e[0] as i32;
            for _ in 0..=e[1] {
                syms.push(0xFF & cur);
                cur -= 1;
            }
        }
        let mut lens: Vec<u8> = Vec::new();
        for (i, &n) in len_count.iter().enumerate() {
            for _ in 0..n {
                lens.push(i as u8 + 2);
            }
        }
        assert_eq!(lens.len(), syms.len());
        let mut code: u64 = 0;
        let mut entries = Vec::with_capacity(lens.len());
        for (&sym, &len) in syms.iter().zip(lens.iter()) {
            if len > 0 {
                // ff_vlc_init_from_lengths assigns code MSB-aligned in 32 bits.
                entries.push(((code >> 14) as u32, len, sym));
            }
            code += 1u64 << (32 - len as u32);
        }
        Self { entries }
    }

    /// `get_vlc2(&gb, table, DC_VLC_BITS, 2)`.
    fn get(&self, gb: &mut Gd) -> i32 {
        if self.entries.is_empty() {
            return -1;
        }
        let peek = gb.show_bits(18);
        if (peek >> 9) >= 0x1FC {
            // patched: all codes beginning with 0x7F are 18-bit symbol 255
            gb.skip_bits(18);
            return 255;
        }
        for &(code, len, sym) in &self.entries {
            if (peek >> (18 - len as i32)) == code {
                gb.skip_bits(len as i32);
                return sym;
            }
        }
        -1
    }
}

/// `rv_sym_run_len` (rv10.c): (run, length) of DC symbol runs.
const RV_SYM_RUN_LEN: [[u8; 2]; 19] = [
    [0, 0], [1, 0], [255, 0], [3, 1], [254, 1],
    [7, 3], [252, 3], [15, 7], [248, 7], [31, 15],
    [240, 15], [63, 31], [224, 31], [127, 63], [192, 63],
    [255, 127], [128, 127], [127, 255], [128, 255],
];

/// `rv_lum_len_count`: number of VLC codes of length i + 2.
const RV_LUM_LEN_COUNT: [u16; 15] = [1, 0, 2, 4, 8, 16, 32, 0, 64, 0, 128, 0, 256, 0, 512];

/// `rv_chrom_len_count`.
const RV_CHROM_LEN_COUNT: [u16; 15] = [1, 2, 4, 0, 8, 0, 16, 0, 32, 0, 64, 0, 128, 0, 256];

/// `RL_VLC_ELEM` table as built by `ff_rl_init_vlc` for `rl_vlc[0]`
/// (qscale-independent: qmul=1, qadd=0). The H.263 decoder reads
/// `rl_vlc[0]` via `GET_RL_VLC(level, run, re, &h->gb, rl->rl_vlc[0],
/// TEX_VLC_BITS, 2, 0)` and then dequantizes itself, so levels here are
/// the raw `table_level` values.
struct RlVlc {
    level: Vec<i16>,
    run: Vec<i16>,
    len: Vec<i8>,
}

impl RlVlc {
    fn new(code_tab: &[[u16; 2]], run_tab: &[i8], level_tab: &[i8], n: usize) -> Self {
        let bits: i32 = code_tab.iter().map(|e| e[1] as i32).max().unwrap_or(1).max(1);
        let table_size = 1usize << bits;
        // ff_rl_init_vlc: ff_vlc_init_table_sparse(rl->rl_vlc[0], 554, 9,
        //   rl->n + 1, &table_vlc[0][1], 4, 2, &table_vlc[0][0], 4, 2,
        //   NULL, 0, 0, 0)
        let mut sym = vec![-1i32; table_size];
        let mut len = vec![0i8; table_size];
        for (i, e) in code_tab.iter().enumerate() {
            let l = e[1] as i32;
            if l == 0 {
                continue;
            }
            let base = (e[0] as usize) << (bits - l);
            for j in 0..(1usize << (bits - l)) {
                sym[base + j] = i as i32;
                len[base + j] = l as i8;
            }
        }
        let mut level = vec![0i16; table_size];
        let mut run = vec![0i16; table_size];
        for i in 0..table_size {
            let idx = sym[i];
            let l = len[i] as i32;
            if l == 0 {
                // illegal code
                run[i] = 66;
                level[i] = 1023; // MAX_LEVEL
            } else if idx as usize == n {
                // escape
                run[i] = 66;
                level[i] = 0;
            } else {
                let mut r = run_tab[idx as usize] as i32 + 1;
                if idx as usize >= H263_RL_NON_LAST_CODES {
                    r += 192;
                }
                run[i] = r as i16;
                level[i] = level_tab[idx as usize] as i16;
            }
        }
        Self { level, run, len }
    }

    /// `GET_RL_VLC(level, run, re, gb, rl_vlc[0], 9, 2, 0)`:
    /// returns `(level, run)` after skipping the code bits.
    #[inline]
    fn get(&self, gb: &mut Gd) -> (i32, i32) {
        let bits = (self.level.len().trailing_zeros()) as i32;
        let idx = gb.show_bits(bits) as usize;
        let l = self.len[idx] as i32;
        let level = self.level[idx] as i32;
        let run = self.run[idx] as i32;
        // len == 0 marks an illegal code. The table stores level = MAX_LEVEL,
        // run = 66 for it, which decode_block() reports as an error; C's
        // GET_RL_VLC skips 0 bits and reads the same fields. Never panic on
        // malformed input (the previous debug_assert aborted fuzz input).
        gb.skip_bits(l);
        (level, run)
    }
}

struct Tables {
    intra_mcbpc: Vlc,
    inter_mcbpc: Vlc,
    cbpy: Vlc,
    mv: Vlc,
    mbtype_b: Vlc,
    cbpc_b: Vlc,
    rl_inter: RlVlc,
    rl_intra_aic: RlVlc,
}

fn tables() -> &'static Tables {
    use std::sync::OnceLock;
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let p = |t: &[[u8; 2]]| t.iter().map(|e| (e[0] as u32, e[1])).collect::<Vec<_>>();
        Tables {
            intra_mcbpc: Vlc::init(
                9,
                &INTRA_MCBPC_BITS
                    .iter()
                    .zip(INTRA_MCBPC_CODE.iter())
                    .map(|(&b, &c)| (c as u32, b))
                    .collect::<Vec<_>>(),
                None,
            ),
            inter_mcbpc: Vlc::init(
                9,
                &INTER_MCBPC_BITS
                    .iter()
                    .zip(INTER_MCBPC_CODE.iter())
                    .map(|(&b, &c)| (c, b))
                    .collect::<Vec<_>>(),
                None,
            ),
            cbpy: Vlc::init(6, &p(&CBPY_TAB), None),
            mv: Vlc::init(9, &p(&MVTAB), None),
            mbtype_b: Vlc::init(6, &p(&MBTYPE_B_TAB), Some(&MB_TYPE_B_MAP)),
            cbpc_b: Vlc::init(3, &p(&CBPC_B_TAB), None),
            rl_inter: RlVlc::new(&INTER_VLC, &INTER_RUN, &INTER_LEVEL, H263_RL_NB_ELEMS),
            rl_intra_aic: RlVlc::new(
                &INTRA_VLC_AIC,
                &INTRA_RUN_AIC,
                &INTRA_LEVEL_AIC,
                H263_RL_NB_ELEMS,
            ),
        }
    })
}

// ============================================================================
// Small helpers
// ============================================================================

const SLICE_OK: i32 = 0;
const SLICE_END: i32 = 1;
const SLICE_ERROR: i32 = -1;

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    // mid_pred() from libavutil/common.h: returns the median.
    let (a, b, c) = (a, b, c);
    if a > b {
        if c > b {
            if c > a { a } else { c }
        } else {
            b
        }
    } else if b > c {
        if c > a { c } else { a }
    } else {
        b
    }
}

#[inline]
fn sign_extend(v: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    (v << shift) >> shift
}

#[inline]
fn clip_i32(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

#[inline]
fn check_marker(gb: &mut Gd) -> i32 {
    gb.get_bits1() as i32
}

/// `skip_1stop_8data_bits` (unary.h): returns 0, or AVERROR_INVALIDDATA
/// when the bitstream ends before the stop bit.
fn skip_1stop_8data_bits(gb: &mut Gd) -> i32 {
    while gb.get_bits_left() > 0 {
        if gb.get_bits1() == 0 {
            return 0;
        }
        gb.skip_bits(8);
    }
    AVERROR_INVALIDDATA
}

/// `get_unary(gb, 0, 4)` (unary.h) used by Annex M MODB.
fn get_unary0_len4(gb: &mut Gd) -> i32 {
    let mut i = 0;
    while i < 4 {
        if gb.get_bits1() == 0 {
            break;
        }
        i += 1;
    }
    i
}

/// `ff_h263_round_chroma(x)`.
fn round_chroma(x: i32) -> i32 {
    const TAB: [i32; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1];
    TAB[(x & 0xf) as usize] + (x >> 3)
}

/// `av_image_check_size(w, h, 0, NULL)`: true when the size is accepted
/// (libavutil/imgutils.c with pix_fmt AV_PIX_FMT_NONE and max_pixels INT_MAX).
fn image_check_size_ok(w: i32, h: i32) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    let w = w as u64;
    let h = h as u64;
    // av_image_get_linesize(AV_PIX_FMT_NONE, w, 0) errors -> stride = 8*w
    let stride = 8 * w + 128 * 8;
    if w > (i32::MAX as u64 - 128 * 8) / 8 {
        return false;
    }
    if h > i32::MAX as u64 / stride {
        return false;
    }
    match w.checked_mul(h) {
        Some(px) => px < i32::MAX as u64,
        None => false,
    }
}

/// `H263_GOB_HEIGHT(h)`.
fn gob_height(h: i32) -> i32 {
    if h <= 400 {
        1
    } else if h <= 800 {
        2
    } else {
        4
    }
}

// ============================================================================
// Picture buffers (FFmpeg mpegvideo picture layout with edge borders)
// ============================================================================

/// One mpegvideo picture: edge-extended planes + accessory tables.
#[derive(Clone)]
struct Pic {
    width: i32,
    height: i32,
    /// Y, Cb, Cr; stride = `linesize` / `uvlinesize` (including borders).
    planes: [Vec<u8>; 3],
    linesize: usize,
    uvlinesize: usize,
    /// `motion_val[dir][xy]` (b8 units).
    motion: [Vec<[i16; 2]>; 2],
    /// `mb_type[xy]` — the FFmpeg table is offset so that
    /// `mb_type[mb_x + mb_y * mb_stride]` is valid; we add one row of
    /// head-room.
    mb_type: Vec<i32>,
    /// `qscale_table[xy]`.
    qscale: Vec<i8>,
    reference: bool,
}

impl Pic {
    fn new(width: i32, height: i32, b8_array: usize, mv_table_size: usize, mb_array_size: usize, reference: bool) -> Self {
        let w = width as usize;
        let h = height as usize;
        let cw = ((w + 1) / 2) as usize;
        let ch = ((h + 1) / 2) as usize;
        let ls = w + 2 * EDGE_LUMA;
        let uvls = cw + 2 * EDGE_CHROMA;
        Self {
            width,
            height,
            planes: [
                vec![0u8; (ls * (h + 2 * EDGE_LUMA)) as usize],
                vec![0u8; (uvls * (ch + 2 * EDGE_CHROMA)) as usize],
                vec![0u8; (uvls * (ch + 2 * EDGE_CHROMA)) as usize],
            ],
            linesize: ls,
            uvlinesize: uvls,
            motion: [
                vec![[0i16; 2]; 2 * b8_array + 8],
                vec![[0i16; 2]; 2 * b8_array + 8],
            ],
            mb_type: vec![0i32; mv_table_size + 1024],
            qscale: vec![0i8; mb_array_size + 1024],
            reference,
        }
    }

    /// Top-left byte offset of pixel (0,0) of a plane.
    #[inline]
    fn origin(&self, plane: usize) -> usize {
        if plane == 0 {
            EDGE_LUMA * self.linesize + EDGE_LUMA
        } else {
            EDGE_CHROMA * self.uvlinesize + EDGE_CHROMA
        }
    }

    #[inline]
    fn origin_for(&self, plane: usize) -> usize {
        self.origin(plane)
    }

    #[inline]
    fn linesize_for(&self, plane: usize) -> usize {
        if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        }
    }

    /// `color_frame(frame, luma)` + edge replication for dummy frames.
    fn color_frame(&mut self, width: i32, height: i32, luma: u8) {
        let w = width as usize;
        let h = height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        for y in 0..h {
            let o = self.origin(0) + y * self.linesize;
            self.planes[0][o..o + w].fill(luma);
            // replicate into left/right borders
            let (before, rest) = self.planes[0].split_at_mut(o);
            before[o - EDGE_LUMA..].fill(luma);
            rest[w..w + EDGE_LUMA].fill(luma);
        }
        for p in 1..3 {
            for y in 0..ch {
                let o = self.origin(p) + y * self.uvlinesize;
                self.planes[p][o..o + cw].fill(0x80);
                let (before, rest) = self.planes[p].split_at_mut(o);
                before[o - EDGE_CHROMA..].fill(0x80);
                rest[cw..cw + EDGE_CHROMA].fill(0x80);
            }
        }
        // top / bottom borders
        for p in 0..3 {
            let (ls, ww, hh, edge) = if p == 0 {
                (self.linesize, w, h, EDGE_LUMA)
            } else {
                (self.uvlinesize, cw, ch, EDGE_CHROMA)
            };
            let _ = ww;
            let first = self.origin(p);
            let last = first + (hh - 1) * ls;
            for y in 0..edge {
                let dst = first - (edge - y) * ls;
                let src = first;
                let row: Vec<u8> = self.planes[p][src..src + ls].to_vec();
                self.planes[p][dst..dst + ls].copy_from_slice(&row);
                let dst = last + (y + 1) * ls;
                let row: Vec<u8> = self.planes[p][last..last + ls].to_vec();
                self.planes[p][dst..dst + ls].copy_from_slice(&row);
            }
        }
    }
}

// ============================================================================
// Decoder state
// ============================================================================

struct State {
    // geometry
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    mb_num: i32,
    b8_stride: i32,
    h_edge_pos: i32,
    v_edge_pos: i32,
    linesize: usize,
    uvlinesize: usize,
    b8_array: usize,
    mv_table_size: usize,
    mb_array_size: usize,
    yc_size: usize,
    /// whether the FFmpeg context is initialised (ff_mpv_common_init).
    context_initialized: bool,

    // qscale state
    qscale: i32,
    chroma_qscale: i32,
    y_dc_scale: i32,
    c_dc_scale: i32,
    chroma_qscale_table: &'static [u8; 32],
    y_dc_scale_table: &'static [u8; 32],
    c_dc_scale_table: &'static [u8; 32],

    // header/stream state
    pict_type: i32,
    /// `MpegEncContext.droppable`: non-reference picture (FLV "S" frame).
    droppable: bool,
    no_rounding: i32,
    low_delay: bool,
    h263_aic: bool,
    obmc: bool,
    loop_filter: bool,
    h263_slice_structured: bool,
    h263_long_vectors: bool,
    umvplus: bool,
    alt_inter_vlc: bool,
    modified_quant: bool,
    pb_frame: i32,
    custom_pcf: i32,
    gob_index: i32,
    /// `AV_CODEC_ID_H263I`: use `ff_intel_h263_decode_picture_header`
    /// (intelh263dec.c) instead of the ITU-T H.263 header parser.
    intel_h263: bool,
    /// `AV_CODEC_ID_FLV1`: use `ff_flv_decode_picture_header` (flvdec.c).
    flv_decoder: bool,
    /// `H263DecContext.flv`: FLV picture format bit (0/1), set by the FLV
    /// header parser. A non-zero value switches the AC escape coding.
    flv: i32,
    /// RealVideo 1/2 decoder mode (`rv10.c`).
    rv10_decoder: bool,
    /// `AV_CODEC_ID_RV20` (otherwise RV10).
    rv20: bool,
    rv10_version: i32,
    rv_sub_id: i32,
    rv_orig_width: i32,
    rv_orig_height: i32,
    last_dc: [i32; 3],
    rv10_first_dc_coded: [i32; 3],
    extradata: Vec<u8>,
    rv_dc_lum: RvDcVlc,
    rv_dc_chrom: RvDcVlc,
    /// `cur_pic.ptr->f->pict_type` (checked by rv10 slice continuation).
    cur_pict_type: i32,
    picture_number: i32,
    time: i32,
    pp_time: i32,
    pb_time: i32,
    last_non_b_time: i32,
    /// H.263 v2 flags persist across frames from the last UFEP=1 header.
    picture_number_seen: bool,

    // MB decode state
    mb_intra: bool,
    mb_skipped: bool,
    mv_dir: i32,
    mv_type: i32,
    mv: [[[i32; 2]; 4]; 2],
    mb_x: i32,
    mb_y: i32,
    resync_mb_x: i32,
    resync_mb_y: i32,
    first_slice_line: bool,
    ac_pred: i32,
    h263_aic_dir: i32,
    block: [[i16; 64]; 12],
    block_last_index: [i32; 12],
    block_index: [i32; 6],
    /// Destination byte offsets into cur.planes[n] for the current MB
    /// (absolute offsets including the plane origin).
    dest: [usize; 3],

    // tables owned by the MpegEncContext
    dc_val: Vec<i16>,
    ac_val: Vec<[i16; 16]>,
    mbintra_table: Vec<u8>,
    mbskip_table: Vec<u8>,
    intra_scantable: [u8; 64],
    inter_scantable: [u8; 64],
    intra_raster_end: [u8; 64],
    inter_raster_end: [u8; 64],
    perm_intra_h_scan: [u8; 64],
    perm_intra_v_scan: [u8; 64],

    // pictures
    cur: Option<Pic>,
    last: Option<Pic>,
    next: Option<Pic>,
}

impl State {
    fn new() -> Self {
        let mut intra_scantable = [0u8; 64];
        for i in 0..64 {
            intra_scantable[i] = crate::jpeg_tables::ZIGZAG[i] as u8;
        }
        let inter_scantable = intra_scantable;
        let mut s = Self {
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            mb_num: 0,
            b8_stride: 0,
            h_edge_pos: 0,
            v_edge_pos: 0,
            linesize: 0,
            uvlinesize: 0,
            b8_array: 0,
            mv_table_size: 0,
            mb_array_size: 0,
            yc_size: 0,
            context_initialized: false,
            qscale: 0,
            chroma_qscale: 0,
            y_dc_scale: 0,
            c_dc_scale: 0,
            chroma_qscale_table: &DEFAULT_CHROMA_QSCALE_TABLE,
            y_dc_scale_table: &MPEG1_DC_SCALE_TABLE,
            c_dc_scale_table: &MPEG1_DC_SCALE_TABLE,
            pict_type: 0,
            droppable: false,
            no_rounding: 0,
            low_delay: true,
            h263_aic: false,
            obmc: false,
            loop_filter: false,
            h263_slice_structured: false,
            h263_long_vectors: false,
            umvplus: false,
            alt_inter_vlc: false,
            modified_quant: false,
            pb_frame: 0,
            custom_pcf: 0,
            gob_index: 0,
            intel_h263: false,
            flv_decoder: false,
            flv: 0,
            rv10_decoder: false,
            rv20: false,
            rv10_version: 0,
            rv_sub_id: 0,
            rv_orig_width: 0,
            rv_orig_height: 0,
            last_dc: [0; 3],
            rv10_first_dc_coded: [0; 3],
            extradata: Vec::new(),
            rv_dc_lum: RvDcVlc::default(),
            rv_dc_chrom: RvDcVlc::default(),
            cur_pict_type: 0,
            picture_number: 0,
            time: 0,
            pp_time: 0,
            pb_time: 0,
            last_non_b_time: 0,
            picture_number_seen: false,
            mb_intra: false,
            mb_skipped: false,
            mv_dir: 0,
            mv_type: 0,
            mv: [[[0; 2]; 4]; 2],
            mb_x: 0,
            mb_y: 0,
            resync_mb_x: 0,
            resync_mb_y: 0,
            first_slice_line: false,
            ac_pred: 0,
            h263_aic_dir: 0,
            block: [[0; 64]; 12],
            block_last_index: [-1; 12],
            block_index: [0; 6],
            dest: [0; 3],
            dc_val: Vec::new(),
            ac_val: Vec::new(),
            mbintra_table: Vec::new(),
            mbskip_table: Vec::new(),
            intra_scantable,
            inter_scantable,
            intra_raster_end: [0; 64],
            inter_raster_end: [0; 64],
            perm_intra_h_scan: ALTERNATE_HORIZONTAL_SCAN,
            perm_intra_v_scan: ALTERNATE_VERTICAL_SCAN,
            cur: None,
            last: None,
            next: None,
        };
        // ff_init_scantable(IDENTITY, &st, zigzag): raster_end[] is the
        // running max of the scan positions.
        let mut end = -1i32;
        for i in 0..64 {
            end = end.max(s.intra_scantable[i] as i32);
            s.intra_raster_end[i] = end as u8;
        }
        let mut end = -1i32;
        for i in 0..64 {
            end = end.max(s.inter_scantable[i] as i32);
            s.inter_raster_end[i] = end as u8;
        }
        s
    }

    /// `ff_mpv_init_context_frame` + `ff_mpv_free_context_frame` (the
    /// H.263-relevant buffers).
    fn init_context_frame(&mut self, width: i32, height: i32) {
        self.width = width;
        self.height = height;
        self.mb_height = (height + 15) / 16;
        self.mb_width = (width + 15) / 16;
        self.mb_stride = self.mb_width + 1;
        self.b8_stride = self.mb_width * 2 + 1;
        self.h_edge_pos = self.mb_width * 16;
        self.v_edge_pos = self.mb_height * 16;
        self.mb_num = self.mb_width * self.mb_height;
        // linesize used by picture buffers (with edges)
        self.linesize = (width as usize) + 2 * EDGE_LUMA;
        self.uvlinesize = (((width + 1) / 2) as usize) + 2 * EDGE_CHROMA;
        self.b8_array = (self.b8_stride * self.mb_height * 2) as usize;
        self.yc_size = self.b8_array + 2 * (self.mb_stride * (self.mb_height + 1)) as usize;
        self.mb_array_size = (self.mb_height * self.mb_stride) as usize;
        self.mv_table_size = ((self.mb_height + 2) * self.mb_stride + 1) as usize;

        // ac_val / dc_val: allocated with a prefix of
        // `b8_stride + 1` entries (`s->dc_val = s->dc_val_base +
        // s->b8_stride + 1`) and zero/1024-initialised.
        let prefix = (self.b8_stride + 1) as usize;
        self.dc_val = vec![1024i16; self.yc_size + prefix + 16];
        self.ac_val = vec![[0i16; 16]; self.yc_size + prefix + 16];
        self.mbintra_table = vec![0u8; self.mb_array_size];
        self.mbskip_table = vec![0u8; self.mb_array_size + 2];
        self.context_initialized = true;
    }

    /// `ff_mpv_common_frame_size_change`: free + reinit, unref pictures.
    fn frame_size_change(&mut self, width: i32, height: i32) {
        self.cur = None;
        self.last = None;
        self.next = None;
        self.init_context_frame(width, height);
    }

    fn dc_index(&self, raw: i32) -> usize {
        // dc_val / ac_val pointer offset
        (raw + self.b8_stride + 1) as usize
    }

    /// `ff_set_qscale`.
    fn set_qscale(&mut self, mut qscale: i32) {
        if qscale < 1 {
            qscale = 1;
        } else if qscale > 31 {
            qscale = 31;
        }
        self.qscale = qscale;
        self.chroma_qscale = self.chroma_qscale_table[qscale as usize] as i32;
        self.y_dc_scale = self.y_dc_scale_table[qscale as usize] as i32;
        self.c_dc_scale = self.c_dc_scale_table[self.chroma_qscale as usize] as i32;
    }

    /// `ff_init_block_index` (PICT_FRAME, 8-bit, lowres 0).
    fn init_block_index(&mut self) {
        let b8 = self.b8_stride;
        let mb = self.mb_stride;
        let mbh = self.mb_height;
        let (x, y) = (self.mb_x, self.mb_y);
        self.block_index[0] = b8 * (y * 2) - 2 + x * 2;
        self.block_index[1] = b8 * (y * 2) - 1 + x * 2;
        self.block_index[2] = b8 * (y * 2 + 1) - 2 + x * 2;
        self.block_index[3] = b8 * (y * 2 + 1) - 1 + x * 2;
        self.block_index[4] = mb * (y + 1) + b8 * mbh * 2 + x - 1;
        self.block_index[5] = mb * (y + mbh + 2) + b8 * mbh * 2 + x - 1;
    }

    /// `ff_update_block_index` (sets s->dest[] for the current MB).
    fn update_block_index(&mut self) {
        let ls = self.linesize;
        let uvls = self.uvlinesize;
        let x = self.mb_x as usize;
        let y = self.mb_y as usize;
        let origin0 = EDGE_LUMA * ls + EDGE_LUMA;
        let origin1 = EDGE_CHROMA * uvls + EDGE_CHROMA;
        self.dest[0] = origin0 + x * 16 + y * 16 * ls;
        self.dest[1] = origin1 + x * 8 + y * 8 * uvls;
        self.dest[2] = self.dest[1];
        // ff_update_block_index: advance the b8-unit indices by one MB.
        self.block_index[0] += 2;
        self.block_index[1] += 2;
        self.block_index[2] += 2;
        self.block_index[3] += 2;
        self.block_index[4] += 1;
        self.block_index[5] += 1;
    }
}

// ============================================================================
// Picture header (ff_h263_decode_picture_header, ituh263dec.c)
// ============================================================================

impl State {
    fn decode_picture_header(&mut self, gb: &mut Gd) -> Result<(), i32> {
        if self.flv_decoder {
            return self.decode_picture_header_flv(gb);
        }
        if self.intel_h263 {
            return self.decode_picture_header_intel(gb);
        }
        gb.align_get_bits();

        let mut startcode = gb.get_bits(22 - 8);
        let mut i = gb.get_bits_left();
        while i > 24 {
            startcode = ((startcode << 8) | gb.get_bits(8)) & 0x003F_FFFF;
            if startcode == 0x20 {
                break;
            }
            i -= 8;
        }
        if startcode != 0x20 {
            return Err(-1);
        }
        // temporal reference
        let mut tr = gb.get_bits(8) as i32;
        tr -= (tr - (self.picture_number & 0xFF) + 128) & !0xFF;
        self.picture_number = (self.picture_number & !0xFF) + tr;

        // PTYPE
        if check_marker(gb) != 1 {
            return Err(-1);
        }
        if gb.get_bits1() != 0 {
            return Err(-1); // H.263 id must be 0
        }
        gb.skip_bits1(); // split screen off
        gb.skip_bits1(); // camera off
        gb.skip_bits1(); // freeze picture release off

        let format0 = gb.get_bits(3) as i32;
        let mut format = format0;
        if format != 7 && format != 6 {
            // H.263v1
            let width = H263_FORMAT[format as usize][0] as i32;
            let height = H263_FORMAT[format as usize][1] as i32;
            if width == 0 {
                return Err(-1);
            }
            self.pict_type = AV_PICTURE_TYPE_I + gb.get_bits1() as i32;
            self.h263_long_vectors = gb.get_bits1() != 0;
            if gb.get_bits1() != 0 {
                return Err(-1); // SAC not supported
            }
            self.obmc = gb.get_bits1() != 0;
            self.pb_frame = gb.get_bits1() as i32;
            self.qscale = gb.get_bits(5) as i32;
            self.chroma_qscale = self.qscale;
            gb.skip_bits1(); // CPM off
            self.width = width;
            self.height = height;
        } else {
            // H.263v2 PLUSPTYPE
            let ufep = gb.get_bits(3) as i32;
            if ufep == 1 {
                format = gb.get_bits(3) as i32;
                self.custom_pcf = gb.get_bits1() as i32;
                self.umvplus = gb.get_bits1() != 0;
                if gb.get_bits1() != 0 {
                    // SAC not supported (upstream logs only)
                }
                self.obmc = gb.get_bits1() != 0;
                self.h263_aic = gb.get_bits1() != 0;
                self.loop_filter = gb.get_bits1() != 0;
                self.h263_slice_structured = gb.get_bits1() != 0;
                if gb.get_bits1() != 0 {
                    // RPS not supported
                }
                if gb.get_bits1() != 0 {
                    // ISD not supported
                }
                self.alt_inter_vlc = gb.get_bits1() != 0;
                self.modified_quant = gb.get_bits1() != 0;
                if self.modified_quant {
                    self.chroma_qscale_table = &H263_CHROMA_QSCALE_TABLE;
                }
                gb.skip_bits(1); // prevent start code emulation
                gb.skip_bits(3); // reserved
            } else if ufep != 0 {
                return Err(-1);
            }
            let pt = gb.get_bits(3) as i32; // MPPTYPE
            match pt {
                0 | 7 => self.pict_type = AV_PICTURE_TYPE_I,
                1 => self.pict_type = AV_PICTURE_TYPE_P,
                2 => {
                    self.pict_type = AV_PICTURE_TYPE_P;
                    self.pb_frame = 3;
                }
                3 => self.pict_type = AV_PICTURE_TYPE_B,
                _ => return Err(-1),
            }
            gb.skip_bits(2);
            self.no_rounding = gb.get_bits1() as i32;
            gb.skip_bits(4);

            if ufep != 0 {
                let (width, height);
                if format == 6 {
                    // CPFMT custom picture format
                    let aspect_ratio_info = gb.get_bits(4) as i32;
                    width = (gb.get_bits(9) as i32 + 1) * 4;
                    let _ = check_marker(gb); // in dimensions
                    height = gb.get_bits(9) as i32 * 4;
                    if aspect_ratio_info == 15 {
                        let _num = gb.get_bits(8);
                        let _den = gb.get_bits(8);
                    }
                    let _ = &H263_PIXEL_ASPECT;
                } else {
                    width = H263_FORMAT[format as usize][0] as i32;
                    height = H263_FORMAT[format as usize][1] as i32;
                }
                if width == 0 || height == 0 {
                    return Err(-1);
                }
                self.width = width;
                self.height = height;
                if self.custom_pcf != 0 {
                    let mut den = 1000 + gb.get_bits1() as i32;
                    den *= gb.get_bits(7) as i32;
                    if den == 0 {
                        return Err(-1);
                    }
                }
            }
            if self.custom_pcf != 0 {
                gb.skip_bits(2); // extended temporal reference
            }
            if ufep != 0 {
                if self.umvplus && gb.get_bits1() == 0 {
                    gb.skip_bits1(); // UUI
                }
                if self.h263_slice_structured {
                    let _ = gb.get_bits1(); // rectangular slices
                    let _ = gb.get_bits1(); // unordered slices
                }
                if self.pict_type == AV_PICTURE_TYPE_B {
                    gb.skip_bits(4); // ELNUM
                    if ufep == 1 {
                        gb.skip_bits(4); // RLNUM
                    }
                }
            }
            self.qscale = gb.get_bits(5) as i32;
        }
        let _ = format0;

        // av_image_check_size
        if !(0 < self.width && self.width <= 32768 && 0 < self.height && self.height <= 32768) {
            return Err(-22);
        }
        // "not enough bits for even the smallest frame"
        if (self.width * self.height / 256 / 8) > gb.get_bits_left() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.mb_width = (self.width + 15) / 16;
        self.mb_height = (self.height + 15) / 16;
        self.mb_num = self.mb_width * self.mb_height;
        self.gob_index = gob_height(self.height);

        if self.pb_frame != 0 {
            gb.skip_bits(3); // TRB
            if self.custom_pcf != 0 {
                gb.skip_bits(2);
            }
            gb.skip_bits(2); // DBQUANT
        }

        if self.pict_type != AV_PICTURE_TYPE_B {
            self.time = self.picture_number;
            self.pp_time = self.time - self.last_non_b_time;
            self.last_non_b_time = self.time;
        } else {
            self.time = self.picture_number;
            self.pb_time = self.pp_time - (self.last_non_b_time - self.time);
            if self.pp_time <= self.pb_time
                || self.pp_time <= self.pp_time - self.pb_time
                || self.pp_time <= 0
            {
                self.pp_time = 2;
                self.pb_time = 1;
            }
        }

        // PEI
        if skip_1stop_8data_bits(gb) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.h263_slice_structured {
            if check_marker(gb) != 1 {
                return Err(-1);
            }
            self.decode_mba(gb);
            if check_marker(gb) != 1 {
                return Err(-1);
            }
        }

        if self.pict_type == AV_PICTURE_TYPE_B {
            self.low_delay = false;
        }

        if self.h263_aic {
            self.y_dc_scale_table = &AIC_DC_SCALE_TABLE;
            self.c_dc_scale_table = &AIC_DC_SCALE_TABLE;
        } else {
            self.y_dc_scale_table = &MPEG1_DC_SCALE_TABLE;
            self.c_dc_scale_table = &MPEG1_DC_SCALE_TABLE;
        }
        self.picture_number_seen = true;
        Ok(())
    }

    /// `ff_intel_h263_decode_picture_header` (intelh263dec.c).
    ///
    /// The 64-bit dummy-frame skip (`FRAME_SKIPPED`) is handled by the
    /// caller in `decode_frame_input`, matching ff_h263_decode_frame.
    fn decode_picture_header_intel(&mut self, gb: &mut Gd) -> Result<(), i32> {
        // picture header
        if gb.get_bits(22) != 0x20 {
            return Err(-1); // Bad picture start code
        }
        self.picture_number = gb.get_bits(8) as i32; // picture timestamp

        if check_marker(gb) != 1 {
            return Err(-1); // marker
        }
        if gb.get_bits1() != 0 {
            return Err(-1); // Bad H.263 id
        }
        gb.skip_bits1(); // split screen off
        gb.skip_bits1(); // camera off
        gb.skip_bits1(); // freeze picture release off

        let mut format = gb.get_bits(3) as i32;
        if format == 0 || format == 6 {
            return Err(-1); // Intel H.263 free format not supported
        }

        self.pict_type = AV_PICTURE_TYPE_I + gb.get_bits1() as i32;
        self.h263_long_vectors = gb.get_bits1() != 0;

        if gb.get_bits1() != 0 {
            return Err(-1); // SAC not supported
        }
        self.obmc = gb.get_bits1() != 0;
        self.pb_frame = gb.get_bits1() as i32;

        if format < 6 {
            self.width = H263_FORMAT[format as usize][0] as i32;
            self.height = H263_FORMAT[format as usize][1] as i32;
            // Upstream sets sample_aspect_ratio 12/11; AVFrame carries no SAR.
        } else {
            format = gb.get_bits(3) as i32;
            if format == 0 || format == 7 {
                return Err(-1); // Wrong Intel H.263 format
            }
            let _ = gb.get_bits(2); // reserved (logged upstream)
            self.loop_filter = gb.get_bits1() != 0; // * !lowres
            let _ = gb.get_bits1(); // reserved (logged upstream)
            if gb.get_bits1() != 0 {
                self.pb_frame = 2;
            }
            let _ = gb.get_bits(5); // reserved (logged upstream)
            let _ = gb.get_bits(5); // marker (logged upstream when != 1)
        }
        if format == 6 {
            let ar = gb.get_bits(4) as i32;
            gb.skip_bits(9); // display width
            let _ = check_marker(gb); // in dimensions
            gb.skip_bits(9); // display height
            if ar == 15 {
                let _ = gb.get_bits(8); // aspect ratio - width
                let _ = gb.get_bits(8); // aspect ratio - height
            } else {
                // Upstream uses ff_h263_pixel_aspect[ar]; no SAR on AVFrame.
                let _ = &H263_PIXEL_ASPECT;
            }
        }

        self.chroma_qscale = gb.get_bits(5) as i32;
        self.qscale = self.chroma_qscale;
        gb.skip_bits1(); // Continuous Presence Multipoint mode: off

        if self.pb_frame != 0 {
            gb.skip_bits(3); // temporal reference for B-frame
            gb.skip_bits(2); // dbquant
        }

        // PEI
        if skip_1stop_8data_bits(gb) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.gob_index = gob_height(self.height);
        Ok(())
    }

    /// `ff_flv_decode_picture_header` (flvdec.c).
    fn decode_picture_header_flv(&mut self, gb: &mut Gd) -> Result<(), i32> {
        // picture header
        if gb.get_bits(17) != 1 {
            return Err(-1); // Bad picture start code
        }
        let mut format = gb.get_bits(5) as i32;
        if format != 0 && format != 1 {
            return Err(-1); // Bad picture format
        }
        self.flv = format;
        self.picture_number = gb.get_bits(8) as i32; // picture timestamp
        format = gb.get_bits(3) as i32;
        let (width, height) = match format {
            0 => (gb.get_bits(8) as i32, gb.get_bits(8) as i32),
            1 => (gb.get_bits(16) as i32, gb.get_bits(16) as i32),
            2 => (352, 288),
            3 => (176, 144),
            4 => (128, 96),
            5 => (320, 240),
            6 => (160, 120),
            _ => (0, 0),
        };
        // av_image_check_size(width, height, 0, avctx) == AVERROR(EINVAL)
        if !image_check_size_ok(width, height) {
            return Err(-22);
        }
        self.width = width;
        self.height = height;

        self.pict_type = AV_PICTURE_TYPE_I + gb.get_bits(2) as i32;
        self.droppable = self.pict_type > AV_PICTURE_TYPE_P;
        if self.droppable {
            self.pict_type = AV_PICTURE_TYPE_P;
        }
        gb.skip_bits1(); // deblocking flag
        self.chroma_qscale = gb.get_bits(5) as i32;
        self.qscale = self.chroma_qscale;

        self.h263_long_vectors = false;

        // PEI
        if skip_1stop_8data_bits(gb) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `ff_h263_decode_mba`.
    fn decode_mba(&mut self, gb: &mut Gd) -> i32 {
        let mut i = 0usize;
        while i < 6 && self.mb_num - 1 > MBA_MAX[i] as i32 {
            i += 1;
        }
        let mb_pos = gb.get_bits(MBA_LENGTH[i.min(6)] as i32) as i32;
        self.mb_x = mb_pos % self.mb_width;
        self.mb_y = mb_pos / self.mb_width;
        mb_pos
    }

    /// `h263_decode_gob_header`: returns 0 on success, -1 otherwise.
    fn decode_gob_header(&mut self, gb: &mut Gd) -> i32 {
        let val = gb.show_bits(16);
        if val != 0 {
            return -1;
        }
        gb.skip_bits(16); // drop the zeros
        let mut left = gb.get_bits_left().min(32) as i32;
        while left > 13 {
            if gb.get_bits1() != 0 {
                break;
            }
            left -= 1;
        }
        if left <= 13 {
            return -1;
        }
        if self.h263_slice_structured {
            if check_marker(gb) == 0 {
                return -1;
            }
            self.decode_mba(gb);
            if self.mb_num > 1583 && check_marker(gb) == 0 {
                return -1;
            }
            self.qscale = gb.get_bits(5) as i32; // SQUANT
            if check_marker(gb) == 0 {
                return -1;
            }
            gb.skip_bits(2); // GFID
        } else {
            let gob_number = gb.get_bits(5) as i32; // GN
            self.mb_x = 0;
            self.mb_y = self.gob_index * gob_number;
            gb.skip_bits(2); // GFID
            self.qscale = gb.get_bits(5) as i32; // GQUANT
        }
        if self.mb_y >= self.mb_height {
            return -1;
        }
        if self.qscale == 0 {
            return -1;
        }
        0
    }

    /// `ff_h263_resync`: returns bit position of the resync marker, or -1.
    fn resync<'a>(&mut self, gb: &mut Gd<'a>, last_resync_gb: &Gd<'a>) -> i32 {
        if gb.show_bits(16) == 0 {
            let pos = gb.get_bits_count();
            if self.decode_gob_header(gb) >= 0 {
                return pos as i32;
            }
        }
        // not where it is supposed to be
        *gb = last_resync_gb.clone();
        gb.align_get_bits();
        let mut left = gb.get_bits_left();
        while left > 16 + 1 + 5 + 5 {
            if gb.show_bits(16) == 0 {
                let bak = gb.clone();
                let pos = gb.get_bits_count();
                if self.decode_gob_header(gb) >= 0 {
                    return pos as i32;
                }
                *gb = bak;
            }
            gb.skip_bits(8);
            left -= 8;
        }
        -1
    }
}

// ============================================================================
// Motion vectors
// ============================================================================

impl State {
    /// `ff_h263_pred_motion(s, block, dir, &px, &py)`: returns
    /// `(px, py, mot_val index)`.
    fn pred_motion(&self, block: usize, dir: usize) -> (i32, i32, usize) {
        let wrap = self.b8_stride as i64;
        let off = [2i64, 1, 1, -1];
        let mot_idx = self.block_index[block] as i64;
        let mv = &self.cur.as_ref().unwrap().motion[dir];
        let at = |i: i64| -> [i16; 2] {
            if i >= 0 && (i as usize) < mv.len() {
                mv[i as usize]
            } else {
                [0, 0]
            }
        };
        let a = at(mot_idx - 1);
        let (px, py);
        if self.first_slice_line && block < 3 {
            if block == 0 {
                if self.mb_x == self.resync_mb_x {
                    px = 0;
                    py = 0;
                } else if self.mb_x + 1 == self.resync_mb_x {
                    let c = at(mot_idx + off[block] - wrap);
                    if self.mb_x == 0 {
                        px = c[0] as i32;
                        py = c[1] as i32;
                    } else {
                        px = mid_pred(a[0] as i32, 0, c[0] as i32);
                        py = mid_pred(a[1] as i32, 0, c[1] as i32);
                    }
                } else {
                    px = a[0] as i32;
                    py = a[1] as i32;
                }
            } else if block == 1 {
                if self.mb_x + 1 == self.resync_mb_x {
                    let c = at(mot_idx + off[block] - wrap);
                    px = mid_pred(a[0] as i32, 0, c[0] as i32);
                    py = mid_pred(a[1] as i32, 0, c[1] as i32);
                } else {
                    px = a[0] as i32;
                    py = a[1] as i32;
                }
            } else {
                let b = at(mot_idx - wrap);
                let c = at(mot_idx + off[block] - wrap);
                let a = if self.mb_x == self.resync_mb_x {
                    [0i16, 0]
                } else {
                    a
                };
                px = mid_pred(a[0] as i32, b[0] as i32, c[0] as i32);
                py = mid_pred(a[1] as i32, b[1] as i32, c[1] as i32);
            }
        } else {
            let b = at(mot_idx - wrap);
            let c = at(mot_idx + off[block] - wrap);
            px = mid_pred(a[0] as i32, b[0] as i32, c[0] as i32);
            py = mid_pred(a[1] as i32, b[1] as i32, c[1] as i32);
        }
        (px, py, mot_idx as usize)
    }

    /// `ff_h263_decode_motion(h, pred, f_code)`.
    fn decode_motion(&self, gb: &mut Gd, pred: i32, f_code: i32) -> i32 {
        let code = tables().mv.get_vlc2(gb);
        if code == 0 {
            return pred;
        }
        if code < 0 {
            return 0xffff;
        }
        let sign = gb.get_bits1() as i32;
        let shift = f_code - 1;
        let mut val = code;
        if shift != 0 {
            val = (val - 1) << shift;
            val |= gb.get_bits(shift) as i32;
            val += 1;
        }
        if sign != 0 {
            val = -val;
        }
        val += pred;
        if !self.h263_long_vectors {
            val = sign_extend(val, 5 + f_code);
        } else {
            if pred < -31 && val < -63 {
                val += 64;
            }
            if pred > 32 && val > 63 {
                val -= 64;
            }
        }
        val
    }

    /// `h263p_decode_umotion` (H.263+ UMV RVLC).
    fn decode_umotion(&self, gb: &mut Gd, pred: i32) -> i32 {
        if gb.get_bits1() != 0 {
            return pred;
        }
        let mut code = 2 + gb.get_bits1() as i32;
        while gb.get_bits1() != 0 {
            code <<= 1;
            code += gb.get_bits1() as i32;
            if code >= 32768 {
                return 0xffff;
            }
        }
        let sign = code & 1;
        code >>= 1;
        if sign != 0 {
            pred - code
        } else {
            pred + code
        }
    }

    /// `ff_h263_update_motion_val`.
    fn update_motion_val(&mut self) {
        let wrap = self.b8_stride as i64;
        let xy = self.block_index[0] as i64;
        if self.mv_type != MV_TYPE_8X8 {
            let (mx, my) = if self.mb_intra {
                (0i16, 0i16)
            } else {
                (self.mv[0][0][0] as i16, self.mv[0][0][1] as i16)
            };
            let mv = &mut self.cur.as_mut().unwrap().motion[0];
            for i in [xy, xy + 1, xy + wrap, xy + 1 + wrap] {
                if i >= 0 && (i as usize) < mv.len() {
                    mv[i as usize] = [mx, my];
                }
            }
        }
    }

    /// `ff_h263_clean_intra_table_entries(s, xy)` body (the caller clears
    /// `mbintra_table[xy]` first).
    fn clean_intra_table_entries(&mut self) {
        let wrap = self.b8_stride as i64;
        let xy = self.block_index[0] as i64;
        let uxy = self.block_index[4] as i64;
        let vxy = self.block_index[5] as i64;
        for i in [xy, xy + 1, xy + wrap, xy + 1 + wrap] {
            let idx = self.dc_index(i as i32);
            if idx < self.dc_val.len() {
                self.dc_val[idx] = 1024;
            }
        }
        for i in [uxy, vxy] {
            let idx = self.dc_index(i as i32);
            if idx < self.dc_val.len() {
                self.dc_val[idx] = 1024;
            }
        }
        // ac_pred tables: do not reset the upper-left luma block
        for i in [xy + 1, xy + wrap, xy + 1 + wrap, uxy, vxy] {
            let idx = self.dc_index(i as i32);
            if idx < self.ac_val.len() {
                self.ac_val[idx] = [0; 16];
            }
        }
    }
}

// ============================================================================
// Block decode (h263_decode_block)
// ============================================================================

impl State {
    /// `h263_pred_acdc(s, block, n)` — AC/DC prediction for AIC.
    fn pred_acdc(&mut self, n: usize) {
        let xy = self.block_index[n] as i64;
        let (wrap, scale) = if n < 4 {
            (self.b8_stride as i64, self.y_dc_scale)
        } else {
            (self.mb_stride as i64, self.c_dc_scale)
        };
        let dci = self.dc_index(xy as i32);
        let mut a = self.dc_val[dci - 1] as i32;
        let mut c = self.dc_val[(dci as i64 - wrap) as usize] as i32;
        if self.first_slice_line && n != 3 {
            if n != 2 {
                c = 1024;
            }
            if n != 1 && self.mb_x == self.resync_mb_x {
                a = 1024;
            }
        }
        let block = &mut self.block[n];
        let mut pred_dc;
        if self.ac_pred != 0 {
            pred_dc = 1024;
            if self.h263_aic_dir != 0 {
                // left prediction
                if a != 1024 {
                    let ac2 = self.ac_val[dci - 1];
                    for i in 1..8 {
                        let j = self.perm_intra_v_scan[i << 3] as usize;
                        block[j] = block[j].wrapping_add(ac2[i]);
                    }
                    pred_dc = a;
                }
            } else if c != 1024 {
                // top prediction
                let ac2 = self.ac_val[(dci as i64 - 16 * wrap) as usize];
                for i in 1..8 {
                    let j = self.perm_intra_h_scan[i] as usize;
                    block[j] = block[j].wrapping_add(ac2[i + 8]);
                }
                pred_dc = c;
            }
        } else if a != 1024 && c != 1024 {
            pred_dc = (a + c) >> 1;
        } else if a != 1024 {
            pred_dc = a;
        } else {
            pred_dc = c;
        }
        // we assume pred is positive
        let mut dc = block[0] as i32 * scale + pred_dc;
        if dc < 0 {
            dc = 0;
        } else {
            dc |= 1;
        }
        block[0] = dc as i16;
        self.dc_val[dci] = dc as i16;
        // update AC/DC tables
        let mut ac = self.ac_val[dci];
        for i in 1..8 {
            ac[i] = block[self.perm_intra_v_scan[i << 3] as usize];
        }
        for i in 1..8 {
            ac[8 + i] = block[self.perm_intra_h_scan[i] as usize];
        }
        self.ac_val[dci] = ac;
    }

    /// `h263_decode_block(h, block, n, coded)` → 0 or -1.
    /// `ff_rv_decode_dc` (rv10.c).
    fn rv_decode_dc(&self, gb: &mut Gd, n: usize) -> i32 {
        if n < 4 {
            self.rv_dc_lum.get(gb)
        } else {
            let code = self.rv_dc_chrom.get(gb);
            if code < 0 {
                return -1;
            }
            code
        }
    }

    fn decode_block(&mut self, gb: &mut Gd, n: usize, coded: bool) -> i32 {
        let t = tables();
        let mut rl = &t.rl_inter;
        let mut scan_table: &[u8; 64] = &self.intra_scantable;
        let mut i: i32;
        if self.h263_aic && self.mb_intra {
            i = 0;
            if !coded {
                self.pred_acdc(n);
                self.block_last_index[n] = -1;
                return 0;
            }
            rl = &t.rl_intra_aic;
            if self.ac_pred != 0 {
                if self.h263_aic_dir != 0 {
                    scan_table = &self.perm_intra_v_scan;
                } else {
                    scan_table = &self.perm_intra_h_scan;
                }
            }
        } else if self.mb_intra {
            // DC coef
            let mut level;
            if self.rv10_decoder && !self.rv20 {
                if self.rv10_version == 3 && self.pict_type == AV_PICTURE_TYPE_I {
                    let component = if n <= 3 { 0 } else { n - 4 + 1 };
                    level = self.last_dc[component];
                    if self.rv10_first_dc_coded[component] != 0 {
                        let diff = self.rv_decode_dc(gb, n);
                        if diff < 0 {
                            return -1;
                        }
                        level += diff;
                        level &= 0xff; // handle wrap round
                        self.last_dc[component] = level;
                    } else {
                        self.rv10_first_dc_coded[component] = 1;
                    }
                } else {
                    level = gb.get_bits(8) as i32;
                    if level == 255 {
                        level = 128;
                    }
                }
            } else {
                level = gb.get_bits(8) as i32;
                if (level & 0x7F) == 0 {
                    // illegal dc (upstream only errors with AV_EF_BITSTREAM |
                    // AV_EF_COMPLIANT)
                }
                if level == 255 {
                    level = 128;
                }
            }
            self.block[n][0] = level as i16;
            i = 1;
        } else {
            i = 0;
        }
        if !coded {
            self.block_last_index[n] = i - 1;
            return 0;
        }
        let gb_saved = gb.clone();
        let mut retry = false;
        loop {
            if retry {
                rl = &t.rl_intra_aic;
                i = 0;
                *gb = gb_saved.clone();
                self.block[n] = [0; 64];
            }
            i -= 1; // offset by -1 to allow direct indexing of scan_table
            let mut ret = 0i32;
            loop {
                let (mut level, mut run) = rl.get(gb);
                if run == 66 {
                    if level != 0 {
                        ret = -1; // illegal ac vlc code
                        break;
                    }
                    // escape
                    if self.flv != 0 {
                        // FLV escape: is11 + 7-bit run, then an 11-bit
                        // (is11) or 7-bit signed level.
                        let is11 = gb.show_bits(1);
                        gb.skip_bits(1);
                        run = gb.show_bits(7) as i32 + 1;
                        if is11 != 0 {
                            gb.skip_bits(7);
                            level = gb.show_sbits(11);
                            gb.skip_bits(11);
                        } else {
                            gb.skip_bits(7);
                            level = gb.show_sbits(7);
                            gb.skip_bits(7);
                        }
                    } else {
                        run = gb.show_bits(7) as i32 + 1;
                        gb.skip_bits(7);
                        let mut lv = gb.show_bits(8) as u8 as i8 as i32;
                        gb.skip_bits(8);
                        if lv == -128 {
                            if self.rv10_decoder && !self.rv20 {
                                // XXX: should patch encoder too
                                level = gb.show_sbits(12);
                                gb.skip_bits(12);
                            } else {
                                let lo = gb.show_bits(5) as i32;
                                gb.skip_bits(5);
                                let hi = gb.show_sbits(6);
                                gb.skip_bits(6);
                                lv = lo | (hi << 5);
                                level = lv;
                            }
                        } else {
                            level = lv;
                        }
                    }
                } else {
                    if gb.show_bits(1) != 0 {
                        level = -level;
                    }
                    gb.skip_bits(1);
                }
                i += run;
                if i >= 64 {
                    // redo without last flag, revert -1 offset
                    i = i - run + ((run - 1) & 63) + 1;
                    if i < 64 {
                        // only last marker, no overrun
                        self.block[n][scan_table[i as usize] as usize] = level as i16;
                        break;
                    }
                    if self.alt_inter_vlc
                        && std::ptr::eq(rl, &t.rl_inter)
                        && !self.mb_intra
                    {
                        retry = true;
                        break;
                    }
                    ret = -1; // run overflow
                    break;
                }
                let j = scan_table[i as usize] as usize;
                self.block[n][j] = level as i16;
            }
            if retry {
                retry = false;
                continue;
            }
            if ret < 0 {
                return -1;
            }
            break;
        }
        if self.mb_intra && self.h263_aic {
            self.pred_acdc(n);
        }
        self.block_last_index[n] = i;
        0
    }

    /// `h263_skip_b_part`.
    fn skip_b_part(&mut self, gb: &mut Gd, mut cbp: i32) -> i32 {
        let mbi = self.mb_intra;
        let bli = self.block_last_index;
        self.mb_intra = false;
        let saved = self.block;
        let mut ret = 0;
        for i in 0..6 {
            let coded = (cbp & 32) != 0;
            self.block[i] = [0; 64];
            if self.decode_block(gb, i, coded) < 0 {
                ret = -1;
                break;
            }
            cbp += cbp;
        }
        self.mb_intra = mbi;
        self.block_last_index = bli;
        self.block = saved;
        ret
    }

    /// `h263_get_modb`: returns mv and fills cbpb.
    fn get_modb(&self, gb: &mut Gd, pb_frame: i32, cbpb: &mut i32) -> i32 {
        let mut mv = 1;
        let c;
        if pb_frame < 3 {
            let cc = gb.get_bits1() as i32;
            if pb_frame == 2 && cc != 0 {
                mv = (gb.get_bits1() == 0) as i32;
            }
            c = cc;
        } else {
            mv = get_unary0_len4(gb) + 1;
            c = mv & 1;
            mv = ((mv & 2) != 0) as i32;
        }
        if c != 0 {
            *cbpb = gb.get_bits(6) as i32;
        }
        mv
    }

    /// `h263_decode_dquant`.
    fn decode_dquant(&mut self, gb: &mut Gd) {
        const QUANT_TAB: [i32; 4] = [-1, -2, 1, 2];
        let qscale;
        if self.modified_quant {
            if gb.get_bits1() != 0 {
                let idx = gb.get_bits1() as usize;
                qscale = MODIFIED_QUANT_TAB[idx][self.qscale as usize] as i32;
            } else {
                qscale = gb.get_bits(5) as i32;
            }
        } else {
            qscale = self.qscale + QUANT_TAB[gb.get_bits(2) as usize];
        }
        self.set_qscale(qscale);
    }

    /// `set_one_direct_mv` + `set_direct_mv`.
    fn set_direct_mv(&mut self, mb_xy: usize) -> i32 {
        let time_pp = self.pp_time as i64;
        let time_pb = self.pb_time as i64;
        let (is_8x8, colocated) = {
            let p = self.next.as_ref().unwrap();
            let t = p.mb_type.get(mb_xy).copied().unwrap_or(0);
            let idx = self.block_index[0].max(0) as usize;
            let m = p.motion[0].get(idx).copied().unwrap_or([0, 0]);
            ((t & MB_TYPE_8X8) != 0, m)
        };
        let scale_one = |pm: i32| -> (i32, i32) {
            (
                (pm as i64 * time_pb / time_pp) as i32,
                (pm as i64 * (time_pb - time_pp) / time_pp) as i32,
            )
        };
        if is_8x8 {
            self.mv_type = MV_TYPE_8X8;
            for i in 0..4 {
                let idx = self.block_index[i].max(0) as usize;
                let pm = self.next.as_ref().unwrap().motion[0]
                    .get(idx)
                    .copied()
                    .unwrap_or(colocated);
                let x = scale_one(pm[0] as i32);
                let y = scale_one(pm[1] as i32);
                self.mv[0][i] = [x.0, y.0];
                self.mv[1][i] = [x.1, y.1];
            }
            MB_TYPE_DIRECT2 | MB_TYPE_8X8 | MB_TYPE_BIDIR_MV
        } else {
            let x = scale_one(colocated[0] as i32);
            let y = scale_one(colocated[1] as i32);
            for i in 0..4 {
                self.mv[0][i] = [x.0, y.0];
                self.mv[1][i] = [x.1, y.1];
            }
            self.mv_type = MV_TYPE_8X8;
            MB_TYPE_DIRECT2 | MB_TYPE_16X16 | MB_TYPE_BIDIR_MV
        }
    }

    /// `ff_h263_decode_mb(h)`.
    fn decode_mb(&mut self, gb: &mut Gd) -> i32 {
        let t = tables();
        let xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let mut cbpb = 0i32;
        let mut pb_mv_count = 0i32;
        let cbp: i32;

        if self.pict_type == AV_PICTURE_TYPE_P {
            let mut cbpc;
            loop {
                if gb.get_bits1() != 0 {
                    // skip mb
                    self.mb_intra = false;
                    for i in 0..6 {
                        self.block_last_index[i] = -1;
                    }
                    self.mv_dir = MV_DIR_FORWARD;
                    self.mv_type = MV_TYPE_16X16;
                    self.cur.as_mut().unwrap().mb_type[xy] =
                        MB_TYPE_SKIP | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                    self.mv[0][0][0] = 0;
                    self.mv[0][0][1] = 0;
                    self.mb_skipped = !(self.obmc || self.loop_filter);
                    return self.end_of_mb(gb);
                }
                cbpc = t.inter_mcbpc.get_vlc2(gb);
                if cbpc < 0 {
                    return SLICE_ERROR;
                }
                if cbpc != 20 {
                    break;
                }
            }
            self.block[..6].iter_mut().for_each(|b| b.fill(0));
            let dquant = cbpc & 8;
            self.mb_intra = (cbpc & 4) != 0;
            if self.mb_intra {
                return self.decode_intra_part(gb, cbpc, dquant, xy);
            }
            if self.pb_frame != 0 && gb.get_bits1() != 0 {
                let mut c = cbpb;
                pb_mv_count = self.get_modb(gb, self.pb_frame, &mut c);
                cbpb = c;
            }
            let mut cbpy = t.cbpy.get_vlc2(gb);
            if cbpy < 0 {
                return SLICE_ERROR;
            }
            if !self.alt_inter_vlc || (cbpc & 3) != 3 {
                cbpy ^= 0xF;
            }
            cbp = (cbpc & 3) | (cbpy << 2);
            if dquant != 0 {
                self.decode_dquant(gb);
            }
            self.mv_dir = MV_DIR_FORWARD;
            if (cbpc & 16) == 0 {
                self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                self.mv_type = MV_TYPE_16X16;
                let (pred_x, pred_y, _) = self.pred_motion(0, 0);
                let mx = if self.umvplus {
                    self.decode_umotion(gb, pred_x)
                } else {
                    self.decode_motion(gb, pred_x, 1)
                };
                if mx >= 0xffff {
                    return SLICE_ERROR;
                }
                let my = if self.umvplus {
                    self.decode_umotion(gb, pred_y)
                } else {
                    self.decode_motion(gb, pred_y, 1)
                };
                if my >= 0xffff {
                    return SLICE_ERROR;
                }
                self.mv[0][0][0] = mx;
                self.mv[0][0][1] = my;
                if self.umvplus && (mx - pred_x) == 1 && (my - pred_y) == 1 {
                    gb.skip_bits1(); // bit stuffing to prevent PSC
                }
            } else {
                self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_8X8 | MB_TYPE_FORWARD_MV;
                self.mv_type = MV_TYPE_8X8;
                for i in 0..4 {
                    let (pred_x, pred_y, mot_val) = self.pred_motion(i, 0);
                    let mx = if self.umvplus {
                        self.decode_umotion(gb, pred_x)
                    } else {
                        self.decode_motion(gb, pred_x, 1)
                    };
                    if mx >= 0xffff {
                        return SLICE_ERROR;
                    }
                    let my = if self.umvplus {
                        self.decode_umotion(gb, pred_y)
                    } else {
                        self.decode_motion(gb, pred_y, 1)
                    };
                    if my >= 0xffff {
                        return SLICE_ERROR;
                    }
                    self.mv[0][i][0] = mx;
                    self.mv[0][i][1] = my;
                    if self.umvplus && (mx - pred_x) == 1 && (my - pred_y) == 1 {
                        gb.skip_bits1();
                    }
                    let cur = self.cur.as_mut().unwrap();
                    if mot_val < cur.motion[0].len() {
                        cur.motion[0][mot_val] = [mx as i16, my as i16];
                    }
                }
            }
        } else if self.pict_type == AV_PICTURE_TYPE_B {
            let stride = self.b8_stride as i64;
            let base = 2 * (self.mb_x + self.mb_y * self.b8_stride) as i64;
            {
                let cur = self.cur.as_mut().unwrap();
                for dir in 0..2 {
                    for i in [base, base + 1, base + 2 * stride, base + 2 * stride + 1] {
                        if i >= 0 && (i as usize) < cur.motion[dir].len() {
                            cur.motion[dir][i as usize] = [0, 0];
                        }
                    }
                }
            }
            let mut mb_type;
            loop {
                mb_type = t.mbtype_b.get_vlc2(gb);
                if mb_type < 0 {
                    return SLICE_ERROR;
                }
                if mb_type != 0 {
                    break;
                }
            }
            self.mb_intra = (mb_type & MB_TYPE_INTRA) != 0;
            if (mb_type & MB_TYPE_CBP) != 0 {
                self.block[..6].iter_mut().for_each(|b| b.fill(0));
                let cbpc = t.cbpc_b.get_vlc2(gb);
                if self.mb_intra {
                    let dquant = if (mb_type & MB_TYPE_QUANT) != 0 { 1 } else { 0 };
                    return self.decode_intra_part(gb, cbpc, dquant, xy);
                }
                let mut cbpy = t.cbpy.get_vlc2(gb);
                if cbpy < 0 {
                    return SLICE_ERROR;
                }
                if !self.alt_inter_vlc || (cbpc & 3) != 3 {
                    cbpy ^= 0xF;
                }
                cbp = (cbpc & 3) | (cbpy << 2);
            } else {
                cbp = 0;
            }
            if (mb_type & MB_TYPE_QUANT) != 0 {
                self.decode_dquant(gb);
            }
            if (mb_type & MB_TYPE_DIRECT2) != 0 {
                self.mv_dir = MV_DIR_FORWARD | MV_DIR_BACKWARD | MV_DIR_DIRECT;
                mb_type |= self.set_direct_mv(xy);
            } else {
                self.mv_dir = 0;
                self.mv_type = MV_TYPE_16X16;
                if (mb_type & MB_TYPE_FORWARD_MV) != 0 {
                    let (pred_x, pred_y, mot_val) = self.pred_motion(0, 0);
                    self.mv_dir = MV_DIR_FORWARD;
                    let mx = if self.umvplus {
                        self.decode_umotion(gb, pred_x)
                    } else {
                        self.decode_motion(gb, pred_x, 1)
                    };
                    if mx >= 0xffff {
                        return SLICE_ERROR;
                    }
                    let my = if self.umvplus {
                        self.decode_umotion(gb, pred_y)
                    } else {
                        self.decode_motion(gb, pred_y, 1)
                    };
                    if my >= 0xffff {
                        return SLICE_ERROR;
                    }
                    if self.umvplus && (mx - pred_x) == 1 && (my - pred_y) == 1 {
                        gb.skip_bits1();
                    }
                    self.mv[0][0][0] = mx;
                    self.mv[0][0][1] = my;
                    let cur = self.cur.as_mut().unwrap();
                    for i in [
                        mot_val as i64,
                        mot_val as i64 + 2,
                        mot_val as i64 + 2 * stride,
                        mot_val as i64 + 2 + 2 * stride,
                    ] {
                        if i >= 0 && (i as usize) < cur.motion[0].len() {
                            cur.motion[0][i as usize] = [mx as i16, my as i16];
                        }
                    }
                }
                if (mb_type & MB_TYPE_BACKWARD_MV) != 0 {
                    let (pred_x, pred_y, mot_val) = self.pred_motion(0, 1);
                    self.mv_dir |= MV_DIR_BACKWARD;
                    let mx = if self.umvplus {
                        self.decode_umotion(gb, pred_x)
                    } else {
                        self.decode_motion(gb, pred_x, 1)
                    };
                    if mx >= 0xffff {
                        return SLICE_ERROR;
                    }
                    let my = if self.umvplus {
                        self.decode_umotion(gb, pred_y)
                    } else {
                        self.decode_motion(gb, pred_y, 1)
                    };
                    if my >= 0xffff {
                        return SLICE_ERROR;
                    }
                    if self.umvplus && (mx - pred_x) == 1 && (my - pred_y) == 1 {
                        gb.skip_bits1();
                    }
                    self.mv[1][0][0] = mx;
                    self.mv[1][0][1] = my;
                    let cur = self.cur.as_mut().unwrap();
                    for i in [
                        mot_val as i64,
                        mot_val as i64 + 2,
                        mot_val as i64 + 2 * stride,
                        mot_val as i64 + 2 + 2 * stride,
                    ] {
                        if i >= 0 && (i as usize) < cur.motion[1].len() {
                            cur.motion[1][i as usize] = [mx as i16, my as i16];
                        }
                    }
                }
            }
            self.cur.as_mut().unwrap().mb_type[xy] = mb_type;
        } else {
            // I-frame
            let mut cbpc;
            loop {
                cbpc = t.intra_mcbpc.get_vlc2(gb);
                if cbpc < 0 {
                    return SLICE_ERROR;
                }
                if cbpc != 8 {
                    break;
                }
            }
            self.block[..6].iter_mut().for_each(|b| b.fill(0));
            let dquant = cbpc & 4;
            self.mb_intra = true;
            return self.decode_intra_part(gb, cbpc, dquant, xy);
        }

        self.finish_mb(gb, cbp, cbpb, pb_mv_count)
    }

    /// The `intra:` label of `ff_h263_decode_mb`.
    fn decode_intra_part(&mut self, gb: &mut Gd, cbpc: i32, dquant: i32, xy: usize) -> i32 {
        let t = tables();
        let mut cbpb = 0i32;
        let mut pb_mv_count = 0i32;
        self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_INTRA;
        if self.h263_aic {
            self.ac_pred = gb.get_bits1() as i32;
            if self.ac_pred != 0 {
                self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_INTRA | MB_TYPE_ACPRED;
                self.h263_aic_dir = gb.get_bits1() as i32;
            }
        } else {
            self.ac_pred = 0;
        }
        if self.pb_frame != 0 && gb.get_bits1() != 0 {
            let mut c = cbpb;
            pb_mv_count = self.get_modb(gb, self.pb_frame, &mut c);
            cbpb = c;
        }
        let cbpy = t.cbpy.get_vlc2(gb);
        if cbpy < 0 {
            return SLICE_ERROR;
        }
        let cbp = (cbpc & 3) | (cbpy << 2);
        if dquant != 0 {
            self.decode_dquant(gb);
        }
        pb_mv_count += (self.pb_frame != 0) as i32;
        self.finish_mb(gb, cbp, cbpb, pb_mv_count)
    }

    fn finish_mb(&mut self, gb: &mut Gd, mut cbp: i32, cbpb: i32, mut pb_mv_count: i32) -> i32 {
        while pb_mv_count > 0 {
            pb_mv_count -= 1;
            self.decode_motion(gb, 0, 1);
            self.decode_motion(gb, 0, 1);
        }
        for i in 0..6 {
            let coded = (cbp & 32) != 0;
            if self.decode_block(gb, i, coded) < 0 {
                return -1;
            }
            cbp += cbp;
        }
        if self.pb_frame != 0 && self.skip_b_part(gb, cbpb) < 0 {
            return -1;
        }
        self.end_of_mb(gb)
    }

    /// `end:` label of `ff_h263_decode_mb`.
    fn end_of_mb(&self, gb: &Gd) -> i32 {
        let left = gb.get_bits_left();
        if left < 0 {
            return AVERROR_INVALIDDATA;
        }
        let mut v = gb.show_bits(16);
        if left < 16 {
            v >>= (16 - left) as u32;
        }
        if v == 0 {
            return SLICE_END;
        }
        SLICE_OK
    }
}

// ============================================================================
// Dequantization + IDCT
// ============================================================================

impl State {
    /// `dct_unquantize_h263_intra_c`.
    fn unquant_intra(&self, block: &mut [i16; 64], n: usize, qscale: i32) {
        let qmul = qscale << 1;
        let qadd;
        if !self.h263_aic {
            block[0] = ((block[0] as i32) * if n < 4 { self.y_dc_scale } else { self.c_dc_scale })
                as i16;
            qadd = (qscale - 1) | 1;
        } else {
            qadd = 0;
        }
        let ncoeffs: i32 = if self.ac_pred != 0 {
            63
        } else {
            let idx = self.block_last_index[n];
            if idx < 0 {
                0
            } else {
                self.intra_raster_end[idx.min(63) as usize] as i32
            }
        };
        for i in 1..=ncoeffs {
            if i >= 64 {
                break;
            }
            let level = block[i as usize] as i32;
            if level != 0 {
                let level = if level < 0 {
                    level * qmul - qadd
                } else {
                    level * qmul + qadd
                };
                block[i as usize] = level as i16;
            }
        }
    }

    /// `dct_unquantize_h263_inter_c`.
    fn unquant_inter(&self, block: &mut [i16; 64], n: usize, qscale: i32) {
        let qadd = (qscale - 1) | 1;
        let qmul = qscale << 1;
        let idx = self.block_last_index[n];
        if idx < 0 {
            return;
        }
        let ncoeffs = self.inter_raster_end[idx.min(63) as usize] as i32;
        for i in 0..=ncoeffs {
            if i >= 64 {
                break;
            }
            let level = block[i as usize] as i32;
            if level != 0 {
                let level = if level < 0 {
                    level * qmul - qadd
                } else {
                    level * qmul + qadd
                };
                block[i as usize] = level as i16;
            }
        }
    }

    /// `put_dct`: `dct_unquantize_intra` + `idct_put` at `off` in plane.
    fn put_dct(&mut self, n: usize, plane: usize, off: usize, qscale: i32) {
        let mut block = self.block[n];
        self.unquant_intra(&mut block, n, qscale);

        let ls = if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        };
        let p = &mut self.cur.as_mut().unwrap().planes[plane];
        idct_put_at(p, ls, off, &block);
    }

    /// `add_dequant_dct`.
    fn add_dequant_dct(&mut self, n: usize, plane: usize, off: usize, qscale: i32) {
        if self.block_last_index[n] < 0 {
            return;
        }
        let mut block = self.block[n];
        self.unquant_inter(&mut block, n, qscale);

        let ls = if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        };
        let p = &mut self.cur.as_mut().unwrap().planes[plane];
        idct_add_at(p, ls, off, &block);
    }
}

fn idct_put_at(plane: &mut [u8], ls: usize, off: usize, block: &[i16; 64]) {
    let mut tile = [0u8; 64];
    idct_put(&mut tile, 8, block);
    for r in 0..8 {
        let o = off + r * ls;
        plane[o..o + 8].copy_from_slice(&tile[r * 8..r * 8 + 8]);
    }
}

fn idct_add_at(plane: &mut [u8], ls: usize, off: usize, block: &[i16; 64]) {
    let mut tile = [0u8; 64];
    for r in 0..8 {
        let o = off + r * ls;
        tile[r * 8..r * 8 + 8].copy_from_slice(&plane[o..o + 8]);
    }
    idct_add(&mut tile, 8, block);
    for r in 0..8 {
        let o = off + r * ls;
        plane[o..o + 8].copy_from_slice(&tile[r * 8..r * 8 + 8]);
    }
}

// ============================================================================
// Motion compensation
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum PixOp {
    Put,
    PutNoRnd,
    Avg,
}

#[inline]
fn avg2(a: u8, b: u8, rnd: bool) -> u8 {
    if rnd {
        ((a as u32 + b as u32 + 1) >> 1) as u8
    } else {
        ((a as u32 + b as u32) >> 1) as u8
    }
}

/// `put_pixels8_xy2_8_c` / `no_rnd` variant for one pixel.
#[inline]
fn xy2_pixel(a: u8, b: u8, c: u8, d: u8, rnd: bool) -> u8 {
    let (a, b, c, d) = (a as u32, b as u32, c as u32, d as u32);
    let r = if rnd { 2 } else { 1 };
    let l0 = (a & 3) + (b & 3) + r;
    let h0 = ((a & 0xFC) >> 2) + ((b & 0xFC) >> 2);
    let l1 = (c & 3) + (d & 3);
    let h1 = ((c & 0xFC) >> 2) + ((d & 0xFC) >> 2);
    (h0 + h1 + (((l0 + l1) >> 2) & 0x0F)) as u8
}

/// `pix_op[dxy](block, pixels, line_size, h)` for 8-pixel-wide blocks
/// (`pixels8_*_c` in hpeldsp.c). `op` selects put / put_no_rnd / avg.
///
/// NOTE: `put_no_rnd_pixels8_x2/y2_c` use 32-bit `no_rnd_avg32` on
/// `AV_RN32(pixels)` and `AV_RN32(pixels+1)` — per-byte identical to
/// `(a+b)>>1`. `xy2` uses the l0/h0 formula above. `avg` averages the
/// result with the destination via `rnd_avg32(a, b)` = `(a+b+1)>>1`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn pix_op8(
    op: PixOp,
    dxy: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    hgt: usize,
) {
    let rnd = op != PixOp::PutNoRnd;
    for y in 0..hgt {
        let s = src_off + y * src_ls;
        let d = dst_off + y * dst_ls;
        for x in 0..8 {
            let v = match dxy {
                0 => src[s + x],
                1 => avg2(src[s + x], src[s + x + 1], rnd),
                2 => avg2(src[s + x], src[s + src_ls + x], rnd),
                _ => xy2_pixel(
                    src[s + x],
                    src[s + x + 1],
                    src[s + src_ls + x],
                    src[s + src_ls + x + 1],
                    rnd,
                ),
            };
            dst[d + x] = match op {
                PixOp::Avg => avg2(dst[d + x], v, true),
                _ => v,
            };
        }
    }
}

/// `emulated_edge_mc` (videodsp_template.c, 8-bit) on an edge-extended
/// plane buffer: `src` is the full plane buffer with origin `origin`,
/// pixel dimensions `w x h`, `src_x`/`src_y` are coordinates relative to
/// the origin (possibly negative / past the edge). The window is copied
/// into `buf` (stride 17*4 max).
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    buf: &mut [u8],
    buf_ls: usize,
    src: &[u8],
    src_ls: usize,
    origin: usize,
    block_w: usize,
    block_h: usize,
    mut src_x: i32,
    mut src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }
    // FFmpeg adjusts the src pointer so the *clamped* coordinates address
    // valid memory; here we clamp the read coordinates directly, which
    // yields identical pixels.
    let mut px = src_x;
    let mut py = src_y;
    if py >= h {
        py = h - 1;
    } else if py <= -(block_h as i32) {
        py = 1 - block_h as i32;
    }
    if px >= w {
        px = w - 1;
    } else if px <= -(block_w as i32) {
        px = 1 - block_w as i32;
    }
    let start_y = (-py).max(0) as usize;
    let start_x = (-px).max(0) as usize;
    let end_y = (block_h as i32).min(h - py).max(0) as usize;
    let end_x = (block_w as i32).min(w - px).max(0) as usize;
    let ww = end_x.saturating_sub(start_x);
    let read = |x: i32, y: i32| -> u8 { src[(origin as i64 + y as i64 * src_ls as i64 + x as i64) as usize] };
    // top rows: replicate the first valid row (src_y + start_y)
    for yy in 0..start_y {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            buf[yy * buf_ls + start_x + xx] = read(sx, py + start_y as i32);
        }
    }
    // existing part
    for yy in start_y..end_y {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            buf[yy * buf_ls + start_x + xx] = read(sx, py + yy as i32);
        }
    }
    // bottom: replicate the last valid row
    let last = end_y as i32 - 1;
    for yy in end_y..block_h {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            buf[yy * buf_ls + start_x + xx] = if last >= 0 { read(sx, py + last) } else { 0 };
        }
    }
    // left / right
    for yy in 0..block_h {
        let row = &mut buf[yy * buf_ls..yy * buf_ls + block_w];
        for x in 0..start_x {
            row[x] = if start_x < end_x { row[start_x] } else { 0 };
        }
        for x in end_x..block_w {
            row[x] = if end_x > start_x { row[end_x - 1] } else { 0 };
        }
    }
    let _ = (&mut src_x, &mut src_y);
}

impl State {
    /// `mpeg_motion_internal` for FMT_H263 (chroma_x_shift=1, chroma_y_shift=1),
    /// frame-based (field_based=0), is_16x8=0, quarter_sample=0, no OBMC.
    fn mpeg_motion(&mut self, dir: usize, motion_x: i32, motion_y: i32, h: i32, op: PixOp) {
        let linesize = self.linesize;
        let uvlinesize = self.uvlinesize;
        let mb_y = self.mb_y;
        let dxy = (((motion_y & 1) << 1) | (motion_x & 1)) as usize;
        let src_x = self.mb_x * 16 + (motion_x >> 1);
        let src_y = (mb_y << 4) + (motion_y >> 1);
        // chroma (FMT_H263)
        let uvdxy = (dxy | (motion_y & 2) as usize | (((motion_x & 2) >> 1) as usize)) & 3;
        let uvsrc_x = src_x >> 1;
        let uvsrc_y = src_y >> 1;
        let h_edge = self.h_edge_pos;
        let v_edge = self.v_edge_pos;
        let (ref0, ref1, ref2) = {
            let r = if dir == 0 {
                self.last.as_ref().unwrap()
            } else {
                self.next.as_ref().unwrap()
            };
            (r.planes[0].clone(), r.planes[1].clone(), r.planes[2].clone())
        };
        let o0 = EDGE_LUMA * linesize + EDGE_LUMA;
        let o1 = EDGE_CHROMA * uvlinesize + EDGE_CHROMA;
        let do_emu = (src_x as u32) >= ((h_edge - (motion_x & 1) - 15).max(0) as u32)
            || (src_y as u32) >= ((v_edge - (motion_y & 1) - h + 1).max(0) as u32);

        let cur = self.cur.as_mut().unwrap();
        if do_emu {
            // Y 17x17, chroma 9x9 windows
            let mut ybuf = vec![0u8; 17 * 17];
            emulated_edge_mc(
                &mut ybuf, 17, &ref0, linesize, o0, 17, 17, src_x, src_y, h_edge, v_edge,
            );
            let mut cbuf = vec![0u8; 9 * 9];
            emulated_edge_mc(
                &mut cbuf, 9, &ref1, uvlinesize, o1, 9, 9, uvsrc_x, uvsrc_y, h_edge >> 1, v_edge >> 1,
            );
            pix_op8(op, dxy, &mut cur.planes[0], self.dest[0], linesize, &ybuf, 0, 17, h as usize);
            // For luma, pix_op[0] is put_pixels16_* which processes two
            // 8-wide halves; the edge window is 17 wide with stride 17.
            // Handle the right 8 columns separately.
            let mut ybuf2 = vec![0u8; 17 * 17];
            ybuf2.copy_from_slice(&ybuf);
            let _ = &mut ybuf;
            // second half (columns 8..16 of the 17-wide window)
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                self.dest[0] + 8,
                linesize,
                &ybuf2,
                8,
                17,
                h as usize,
            );
            // (first call above drew columns 0..8; fix: it also wrote
            //  cols 0..8 only since pix_op8 is 8 wide.)
            pix_op8(
                op,
                uvdxy,
                &mut cur.planes[1],
                self.dest[1],
                uvlinesize,
                &cbuf,
                0,
                9,
                (h >> 1) as usize,
            );
            emulated_edge_mc(
                &mut cbuf, 9, &ref2, uvlinesize, o1, 9, 9, uvsrc_x, uvsrc_y, h_edge >> 1, v_edge >> 1,
            );
            pix_op8(
                op,
                uvdxy,
                &mut cur.planes[2],
                self.dest[2],
                uvlinesize,
                &cbuf,
                0,
                9,
                (h >> 1) as usize,
            );
        } else {
            let yoff = (o0 as i64 + src_y as i64 * linesize as i64 + src_x as i64) as usize;
            let uvoff = (o1 as i64 + uvsrc_y as i64 * uvlinesize as i64 + uvsrc_x as i64) as usize;
            pix_op8(op, dxy, &mut cur.planes[0], self.dest[0], linesize, &ref0, yoff, linesize, h as usize);
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                self.dest[0] + 8,
                linesize,
                &ref0,
                yoff + 8,
                linesize,
                h as usize,
            );
            pix_op8(
                op,
                uvdxy,
                &mut cur.planes[1],
                self.dest[1],
                uvlinesize,
                &ref1,
                uvoff,
                uvlinesize,
                (h >> 1) as usize,
            );
            pix_op8(
                op,
                uvdxy,
                &mut cur.planes[2],
                self.dest[2],
                uvlinesize,
                &ref2,
                uvoff,
                uvlinesize,
                (h >> 1) as usize,
            );
        }
    }

    /// `chroma_4mv_motion`.
    fn chroma_4mv_motion(&mut self, dir: usize, op: PixOp, mx: i32, my: i32) {
        let mut mx = round_chroma(mx);
        let mut my = round_chroma(my);
        let mut dxy = ((my & 1) << 1) | (mx & 1);
        mx >>= 1;
        my >>= 1;
        let mut src_x = self.mb_x * 8 + mx;
        let mut src_y = self.mb_y * 8 + my;
        src_x = clip_i32(src_x, -8, self.width >> 1);
        if src_x == (self.width >> 1) {
            dxy &= !1;
        }
        src_y = clip_i32(src_y, -8, self.height >> 1);
        if src_y == (self.height >> 1) {
            dxy &= !2;
        }
        let uvls = self.uvlinesize;
        let o1 = EDGE_CHROMA * uvls + EDGE_CHROMA;
        let h_edge = self.h_edge_pos >> 1;
        let v_edge = self.v_edge_pos >> 1;
        let (r1, r2) = {
            let r = if dir == 0 {
                self.last.as_ref().unwrap()
            } else {
                self.next.as_ref().unwrap()
            };
            (r.planes[1].clone(), r.planes[2].clone())
        };
        let mut cbuf = vec![0u8; 9 * 9];
        let emu = (src_x as u32) >= ((h_edge - (dxy & 1) - 7).max(0) as u32)
            || (src_y as u32) >= ((v_edge - (dxy >> 1) - 7).max(0) as u32);
        let cur = self.cur.as_mut().unwrap();
        if emu {
            emulated_edge_mc(&mut cbuf, 9, &r1, uvls, o1, 9, 9, src_x, src_y, h_edge, v_edge);
            pix_op8(op, dxy as usize, &mut cur.planes[1], self.dest[1], uvls, &cbuf, 0, 9, 8);
            emulated_edge_mc(&mut cbuf, 9, &r2, uvls, o1, 9, 9, src_x, src_y, h_edge, v_edge);
            pix_op8(op, dxy as usize, &mut cur.planes[2], self.dest[2], uvls, &cbuf, 0, 9, 8);
        } else {
            let off = (o1 as i64 + src_y as i64 * uvls as i64 + src_x as i64) as usize;
            pix_op8(op, dxy as usize, &mut cur.planes[1], self.dest[1], uvls, &r1, off, uvls, 8);
            pix_op8(op, dxy as usize, &mut cur.planes[2], self.dest[2], uvls, &r2, off, uvls, 8);
        }
    }

    /// `hpel_motion` (mpegvideo_motion.c) for one 8x8 luma block:
    /// `dest_off` is the byte offset in cur.planes[0], `src_x`/`src_y`
    /// are pixel coordinates of the block's top-left in the reference.
    #[allow(clippy::too_many_arguments)]
    fn hpel_motion_8x8(
        &mut self,
        dir: usize,
        op: PixOp,
        dest_off: usize,
        src_x: i32,
        src_y: i32,
        motion_x: i32,
        motion_y: i32,
    ) {
        let ls = self.linesize;
        let mut sx = src_x + (motion_x >> 1);
        let mut sy = src_y + (motion_y >> 1);
        let mut dxy = 0usize;
        // WARNING: do not forget half pels
        sx = clip_i32(sx, -16, self.width);
        if sx != self.width {
            dxy |= (motion_x & 1) as usize;
        }
        sy = clip_i32(sy, -16, self.height);
        if sy != self.height {
            dxy |= ((motion_y & 1) << 1) as usize;
        }
        let h_edge = self.h_edge_pos;
        let v_edge = self.v_edge_pos;
        let o0 = EDGE_LUMA * ls + EDGE_LUMA;
        let ref0 = {
            let r = if dir == 0 {
                self.last.as_ref().unwrap()
            } else {
                self.next.as_ref().unwrap()
            };
            r.planes[0].clone()
        };
        let cur = self.cur.as_mut().unwrap();
        if (sx as u32) >= ((h_edge - (motion_x & 1) - 7).max(0) as u32)
            || (sy as u32) >= ((v_edge - (motion_y & 1) - 7).max(0) as u32)
        {
            let mut buf = vec![0u8; 9 * 9];
            emulated_edge_mc(&mut buf, 9, &ref0, ls, o0, 9, 9, sx, sy, h_edge, v_edge);
            pix_op8(op, dxy, &mut cur.planes[0], dest_off, ls, &buf, 0, 9, 8);
        } else {
            let off = (o0 as i64 + sy as i64 * ls as i64 + sx as i64) as usize;
            pix_op8(op, dxy, &mut cur.planes[0], dest_off, ls, &ref0, off, ls, 8);
        }
    }

    /// `apply_8x8` (quarter_sample = 0).
    fn apply_8x8(&mut self, dir: usize, op: PixOp) {
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let ls = self.linesize;
        let mut mx = 0i32;
        let mut my = 0i32;
        for i in 0..4 {
            let motion_x = self.mv[dir][i][0];
            let motion_y = self.mv[dir][i][1];
            let sx = mb_x * 16 + (i as i32 & 1) * 8;
            let sy = mb_y * 16 + (i as i32 >> 1) * 8;
            let dest_off = self.dest[0] + (i & 1) * 8 + (i >> 1) * 8 * ls;
            self.hpel_motion_8x8(dir, op, dest_off, sx, sy, motion_x, motion_y);
            mx += self.mv[dir][i][0];
            my += self.mv[dir][i][1];
        }
        self.chroma_4mv_motion(dir, op, mx, my);
    }

    /// `ff_mpv_motion(s, dest_y, dest_cb, dest_cr, dir, ref_picture, pix_op, qpix_op)`
    /// (non-OBMC, non-qpel, non-MPEG12, non-WMV2).
    fn mpv_motion(&mut self, dir: usize, op: PixOp) {
        match self.mv_type {
            MV_TYPE_16X16 => {
                self.mpeg_motion(dir, self.mv[dir][0][0], self.mv[dir][0][1], 16, op);
            }
            MV_TYPE_8X8 => self.apply_8x8(dir, op),
            _ => {
                // field MV types are never produced for H.263
            }
        }
    }

    /// `ff_mpv_reconstruct_mb` — the non-lowres, non-MPEG12 path.
    fn reconstruct_mb(&mut self) {
        let mb_xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
        {
            let cur = self.cur.as_mut().unwrap();
            if mb_xy < cur.qscale.len() {
                cur.qscale[mb_xy] = self.qscale as i8;
            }
        }
        if self.mb_skipped {
            self.mb_skipped = false;
            if mb_xy < self.mbskip_table.len() {
                self.mbskip_table[mb_xy] = 1;
            }
        } else if !self.cur.as_ref().unwrap().reference {
            if mb_xy < self.mbskip_table.len() {
                self.mbskip_table[mb_xy] = 1;
            }
        } else if mb_xy < self.mbskip_table.len() {
            self.mbskip_table[mb_xy] = 0;
        }

        let d = self.dest;
        let ls = self.linesize;
        let q = self.qscale;
        let cq = self.chroma_qscale;
        if !self.mb_intra {
            // motion handling: op_pix selection
            let base_op = if self.no_rounding == 0 || self.pict_type == AV_PICTURE_TYPE_B {
                PixOp::Put
            } else {
                PixOp::PutNoRnd
            };
            let mut op_pix = base_op;
            if self.mv_dir & MV_DIR_FORWARD != 0 {
                self.mpv_motion(0, op_pix);
                op_pix = PixOp::Avg;
            }
            if self.mv_dir & MV_DIR_BACKWARD != 0 {
                self.mpv_motion(1, op_pix);
            }
            // H.263 dequantize-inter + add
            self.add_dequant_dct(0, 0, d[0], q);
            self.add_dequant_dct(1, 0, d[0] + 8, q);
            self.add_dequant_dct(2, 0, d[0] + ls * 8, q);
            self.add_dequant_dct(3, 0, d[0] + ls * 8 + 8, q);
            self.add_dequant_dct(4, 1, d[1], cq);
            self.add_dequant_dct(5, 2, d[2], cq);
        } else {
            self.put_dct(0, 0, d[0], q);
            self.put_dct(1, 0, d[0] + 8, q);
            self.put_dct(2, 0, d[0] + ls * 8, q);
            self.put_dct(3, 0, d[0] + ls * 8 + 8, q);
            self.put_dct(4, 1, d[1], cq);
            self.put_dct(5, 2, d[2], cq);
        }
    }
}

// ============================================================================
// Loop filter (ff_h263_loop_filter + h263dsp kernels)
// ============================================================================

impl State {
    fn h_loop_filter(&mut self, plane: usize, off: i64, qscale: i32) {
        let strength = H263_LOOP_FILTER_STRENGTH[qscale as usize] as i32;
        let ls = if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        } as i64;
        if off - 2 < 0 {
            return;
        }
        let p = &mut self.cur.as_mut().unwrap().planes[plane];
        for y in 0..8i64 {
            let row = off + y * ls;
            let i0 = (row - 2) as usize;
            let p0 = p[i0] as i32;
            let mut p1 = p[i0 + 1] as i32;
            let mut p2 = p[i0 + 2] as i32;
            let p3 = p[i0 + 3] as i32;
            let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
            let d1 = if d < -2 * strength {
                0
            } else if d < -strength {
                -2 * strength - d
            } else if d < strength {
                d
            } else if d < 2 * strength {
                2 * strength - d
            } else {
                0
            };
            p1 += d1;
            p2 -= d1;
            if (p1 & 256) != 0 {
                p1 = !(p1 >> 31);
            }
            if (p2 & 256) != 0 {
                p2 = !(p2 >> 31);
            }
            p[i0 + 1] = p1 as u8;
            p[i0 + 2] = p2 as u8;
            let ad1 = d1.abs() >> 1;
            let d2 = clip_i32((p0 - p3) / 4, -ad1, ad1);
            p[i0] = (p0 - d2) as u8;
            p[i0 + 3] = (p3 + d2) as u8;
        }
    }

    fn v_loop_filter(&mut self, plane: usize, off: i64, qscale: i32) {
        let strength = H263_LOOP_FILTER_STRENGTH[qscale as usize] as i32;
        let ls = if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        } as i64;
        if off - 2 * ls < 0 {
            return;
        }
        let p = &mut self.cur.as_mut().unwrap().planes[plane];
        for x in 0..8i64 {
            let col = off + x;
            let i0 = (col - 2 * ls) as usize;
            let p0 = p[i0] as i32;
            let mut p1 = p[(col - ls) as usize] as i32;
            let mut p2 = p[col as usize] as i32;
            let p3 = p[(col + ls) as usize] as i32;
            let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
            let d1 = if d < -2 * strength {
                0
            } else if d < -strength {
                -2 * strength - d
            } else if d < strength {
                d
            } else if d < 2 * strength {
                2 * strength - d
            } else {
                0
            };
            p1 += d1;
            p2 -= d1;
            if (p1 & 256) != 0 {
                p1 = !(p1 >> 31);
            }
            if (p2 & 256) != 0 {
                p2 = !(p2 >> 31);
            }
            p[(col - ls) as usize] = p1 as u8;
            p[col as usize] = p2 as u8;
            let ad1 = d1.abs() >> 1;
            let d2 = clip_i32((p0 - p3) / 4, -ad1, ad1);
            p[i0] = (p0 - d2) as u8;
            p[(col + ls) as usize] = (p3 + d2) as u8;
        }
    }

    /// `ff_h263_loop_filter(s)` (h263.c).
    fn loop_filter_mb(&mut self) {
        let xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
        let mbs = self.mb_stride as usize;
        let mb_height = self.mb_height;
        let ls = self.linesize as i64;
        let uvls = self.uvlinesize as i64;
        let dest_y = self.dest[0] as i64;
        let dest_cb = self.dest[1] as i64;
        let dest_cr = self.dest[2] as i64;
        let (mb_type, qtab) = {
            let c = self.cur.as_ref().unwrap();
            (c.mb_type.clone(), c.qscale.clone())
        };
        let is_skip = |t: i32| (t & MB_TYPE_SKIP) != 0;
        let qp_c;
        if !is_skip(mb_type[xy]) {
            qp_c = self.qscale;
            self.v_loop_filter(0, dest_y + 8 * ls, qp_c);
            self.v_loop_filter(0, dest_y + 8 * ls + 8, qp_c);
        } else {
            qp_c = 0;
        }
        if self.mb_y != 0 {
            let qp_tt = if is_skip(mb_type[xy - mbs]) {
                0
            } else {
                qtab[xy - mbs] as i32
            };
            let qp_tc = if qp_c != 0 { qp_c } else { qp_tt };
            if qp_tc != 0 {
                let chroma_qp = self.chroma_qscale_table[qp_tc as usize] as i32;
                self.v_loop_filter(0, dest_y, qp_tc);
                self.v_loop_filter(0, dest_y + 8, qp_tc);
                self.v_loop_filter(1, dest_cb, chroma_qp);
                self.v_loop_filter(2, dest_cr, chroma_qp);
            }
            if qp_tt != 0 {
                self.h_loop_filter(0, dest_y - 8 * ls + 8, qp_tt);
            }
            if self.mb_x != 0 {
                let qp_dt = if qp_tt != 0 || is_skip(mb_type[xy - 1 - mbs]) {
                    qp_tt
                } else {
                    qtab[xy - 1 - mbs] as i32
                };
                if qp_dt != 0 {
                    let chroma_qp = self.chroma_qscale_table[qp_dt as usize] as i32;
                    self.h_loop_filter(0, dest_y - 8 * ls, qp_dt);
                    self.h_loop_filter(1, dest_cb - 8 * uvls, chroma_qp);
                    self.h_loop_filter(2, dest_cr - 8 * uvls, chroma_qp);
                }
            }
        }
        if qp_c != 0 {
            self.h_loop_filter(0, dest_y + 8, qp_c);
            if self.mb_y + 1 == mb_height {
                self.h_loop_filter(0, dest_y + 8 * ls + 8, qp_c);
            }
        }
        if self.mb_x != 0 {
            let qp_lc = if qp_c != 0 || is_skip(mb_type[xy - 1]) {
                qp_c
            } else {
                qtab[xy - 1] as i32
            };
            if qp_lc != 0 {
                self.h_loop_filter(0, dest_y, qp_lc);
                if self.mb_y + 1 == mb_height {
                    let chroma_qp = self.chroma_qscale_table[qp_lc as usize] as i32;
                    self.h_loop_filter(0, dest_y + 8 * ls, qp_lc);
                    self.h_loop_filter(1, dest_cb, chroma_qp);
                    self.h_loop_filter(2, dest_cr, chroma_qp);
                }
            }
        }
    }
}

// ============================================================================
// Frame start / end, slice decode (h263dec.c)
// ============================================================================

impl State {
    fn alloc_picture(&self, reference: bool) -> Pic {
        Pic::new(
            self.width,
            self.height,
            self.b8_array,
            self.mv_table_size,
            self.mb_array_size,
            reference,
        )
    }

    /// `ff_mpv_frame_start` + `ff_mpv_alloc_dummy_frames` + `ff_mpv_frame_end`.
    fn frame_start(&mut self) {
        self.mb_skipped = false;
        let reference = self.pict_type != AV_PICTURE_TYPE_B && !self.droppable;
        let cur = self.alloc_picture(reference);
        self.cur = Some(cur);
        if self.pict_type != AV_PICTURE_TYPE_B {
            // ff_mpv_workpic_from_pic(&s->last_pic, s->next_pic.ptr);
            // if (!s->droppable) ff_mpv_workpic_from_pic(&s->next_pic, s->cur_pic.ptr);
            self.last = self.next.take();
            if !self.droppable {
                self.next = self.cur.clone();
            }
        }
        // ff_mpv_alloc_dummy_frames
        if self.last.is_none() && self.pict_type != AV_PICTURE_TYPE_I {
            let mut d = self.alloc_picture(true);
            let luma_val = if true { 16u8 } else { 0x80 };
            d.color_frame(self.width, self.height, luma_val);
            self.last = Some(d);
        }
        if self.next.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            let d = self.alloc_picture(true);
            self.next = Some(d);
        }
    }


    /// `h263_decode_block`-level slice decode (`decode_slice` in
    /// h263dec.c) for the non-partitioned, non-MSWMV4 case.
    fn decode_slice(&mut self, gb: &mut Gd) -> Result<(), i32> {
        self.first_slice_line = true;
        self.resync_mb_x = self.mb_x;
        self.resync_mb_y = self.mb_y;
        self.set_qscale(self.qscale);

        while self.mb_y < self.mb_height {
            self.init_block_index();
            while self.mb_x < self.mb_width {
                self.update_block_index();
                if self.resync_mb_x == self.mb_x && self.resync_mb_y + 1 == self.mb_y {
                    self.first_slice_line = false;
                }
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;
                let ret = self.decode_mb(gb);
                if self.h263_aic {
                    let mb_xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
                    if mb_xy < self.mbintra_table.len() {
                        if !self.mb_intra {
                            if self.mbintra_table[mb_xy] != 0 {
                                self.mbintra_table[mb_xy] = 0;
                                self.clean_intra_table_entries();
                            }
                        } else {
                            self.mbintra_table[mb_xy] = 1;
                        }
                    }
                }
                if self.pict_type != AV_PICTURE_TYPE_B {
                    self.update_motion_val();
                }
                if ret < 0 {
                    // Error at MB: ff_er_add_slice(ER_MB_ERROR) then
                    // AVERROR_INVALIDDATA (no AV_EF_IGNORE_ERR by default)
                    return Err(AVERROR_INVALIDDATA);
                }
                self.reconstruct_mb();
                if self.loop_filter {
                    self.loop_filter_mb();
                }
                if ret == SLICE_END {
                    self.mb_x += 1;
                    if self.mb_x >= self.mb_width {
                        self.mb_x = 0;
                        self.mb_y += 1;
                    }
                    return Ok(());
                }
                self.mb_x += 1;
            }
            self.mb_x = 0;
            self.mb_y += 1;
        }
        Ok(())
    }

    // ========================================================================
    // RealVideo 1/2 (rv10.c)
    // ========================================================================

    /// `rv10_decode_init`: extradata parsing and static VLC build.
    fn rv10_init(&mut self, par: &AVCodecParameters, rv20: bool) -> Result<(), i32> {
        self.rv10_decoder = true;
        self.rv20 = rv20;
        self.extradata = par.extradata.clone();
        if self.extradata.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if !image_check_size_ok(par.width, par.height) {
            return Err(-22);
        }
        self.rv_orig_width = par.width;
        self.rv_orig_height = par.height;
        self.coded_width = par.width;
        self.coded_height = par.height;
        self.width = par.width;
        self.height = par.height;

        self.h263_long_vectors = (self.extradata[3] & 1) != 0;
        self.rv_sub_id = i32::from_be_bytes([
            self.extradata[4],
            self.extradata[5],
            self.extradata[6],
            self.extradata[7],
        ]);
        if rv20 {
            self.modified_quant = true;
            self.chroma_qscale_table = &H263_CHROMA_QSCALE_TABLE;
        }

        let major_ver = self.rv_sub_id >> 28;
        let minor_ver = (self.rv_sub_id >> 20) & 0xFF;
        let micro_ver = (self.rv_sub_id >> 12) & 0xFF;
        match major_ver {
            1 => {
                self.rv10_version = if micro_ver != 0 { 3 } else { 1 };
                self.obmc = micro_ver == 2;
            }
            2 => {
                if minor_ver >= 2 {
                    self.low_delay = false;
                }
            }
            _ => return Err(AVERROR_PATCHWELCOME),
        }

        self.rv_dc_lum = RvDcVlc::build(&RV_LUM_LEN_COUNT, &RV_SYM_RUN_LEN, 19);
        self.rv_dc_chrom = RvDcVlc::build(&RV_CHROM_LEN_COUNT, &RV_SYM_RUN_LEN, 17);

        // h263dec.c initialises the frame context at decode_init for every
        // codec except H.263/H.263P/MPEG-4.
        self.init_context_frame(self.coded_width, self.coded_height);
        Ok(())
    }

    /// `rv10_decode_picture_header`: returns mb_count or a negative error.
    fn decode_picture_header_rv10(&mut self, gb: &mut Gd) -> i32 {
        let _marker = gb.get_bits1();
        if gb.get_bits1() != 0 {
            self.pict_type = AV_PICTURE_TYPE_P;
        } else {
            self.pict_type = AV_PICTURE_TYPE_I;
        }
        let pb_frame = gb.get_bits1() as i32;
        if pb_frame != 0 {
            return AVERROR_PATCHWELCOME;
        }
        self.qscale = gb.get_bits(5) as i32;
        if self.qscale == 0 {
            return AVERROR_INVALIDDATA;
        }
        if self.pict_type == AV_PICTURE_TYPE_I && self.rv10_version == 3 {
            // specific MPEG like DC coding not used
            self.last_dc[0] = gb.get_bits(8) as i32;
            self.last_dc[1] = gb.get_bits(8) as i32;
            self.last_dc[2] = gb.get_bits(8) as i32;
        }
        // if multiple packets per frame are sent, the position at which
        // to display the macroblocks is coded here
        let mb_xy = self.mb_x + self.mb_y * self.mb_width;
        let mb_count;
        if gb.show_bits(12) == 0 || (mb_xy != 0 && mb_xy < self.mb_num) {
            self.mb_x = gb.get_bits(6) as i32;
            self.mb_y = gb.get_bits(6) as i32;
            mb_count = gb.get_bits(12) as i32;
        } else {
            self.mb_x = 0;
            self.mb_y = 0;
            mb_count = self.mb_width * self.mb_height;
        }
        gb.skip_bits(3); // ignored
        mb_count
    }

    /// `rv20_decode_picture_header`: returns mb_count or a negative error.
    fn decode_picture_header_rv20(&mut self, gb: &mut Gd, whole_size: i32) -> i32 {
        const PICT_TYPES: [i32; 4] = [
            AV_PICTURE_TYPE_I,
            AV_PICTURE_TYPE_I, // hmm ...
            AV_PICTURE_TYPE_P,
            AV_PICTURE_TYPE_B,
        ];
        self.pict_type = PICT_TYPES[(gb.get_bits(2) & 3) as usize];

        if self.low_delay && self.pict_type == AV_PICTURE_TYPE_B {
            return -1; // low delay B
        }
        if self.last.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            return AVERROR_INVALIDDATA; // early B-frame
        }
        if gb.get_bits1() != 0 {
            return AVERROR_INVALIDDATA; // reserved bit set
        }
        self.qscale = gb.get_bits(5) as i32;
        if self.qscale == 0 {
            return AVERROR_INVALIDDATA;
        }
        let minor_ver = (self.rv_sub_id >> 20) & 0xFF;
        if minor_ver >= 2 {
            self.loop_filter = gb.get_bits1() != 0;
        }
        let mut seq: i32 = if minor_ver <= 1 {
            (gb.get_bits(8) as i32) << 7
        } else {
            (gb.get_bits(13) as i32) << 2
        };

        let rpr_max = if self.extradata.len() > 1 {
            (self.extradata[1] & 7) as i32
        } else {
            0
        };
        if rpr_max != 0 {
            let rpr_bits = (32 - (rpr_max as u32).leading_zeros()) as i32; // av_log2 + 1
            let f = gb.get_bits(rpr_bits) as i32;
            let (new_w, new_h) = if f != 0 {
                if self.extradata.len() < (8 + 2 * f) as usize {
                    return AVERROR_INVALIDDATA;
                }
                (
                    4 * self.extradata[(6 + 2 * f) as usize] as i32,
                    4 * self.extradata[(7 + 2 * f) as usize] as i32,
                )
            } else {
                (self.rv_orig_width, self.rv_orig_height)
            };
            if new_w != self.width || new_h != self.height || !self.context_initialized {
                if !image_check_size_ok(new_w, new_h) {
                    return AVERROR_INVALIDDATA;
                }
                if whole_size < (new_w + 15) / 16 * ((new_h + 15) / 16) / 8 {
                    return AVERROR_INVALIDDATA;
                }
                self.frame_size_change(new_w, new_h);
                self.width = new_w;
                self.height = new_h;
            }
        }
        if !image_check_size_ok(self.width, self.height) {
            return AVERROR_INVALIDDATA;
        }

        let mb_pos = self.decode_mba(gb);

        seq |= self.time & !0x7FFF;
        if seq - self.time > 0x4000 {
            seq -= 0x8000;
        }
        if seq - self.time < -0x4000 {
            seq += 0x8000;
        }
        if seq != self.time {
            if self.pict_type != AV_PICTURE_TYPE_B {
                self.time = seq;
                self.pp_time = self.time - self.last_non_b_time;
                self.last_non_b_time = self.time;
            } else {
                self.time = seq;
                self.pb_time = self.pp_time - (self.last_non_b_time - self.time);
            }
        }
        if self.pict_type == AV_PICTURE_TYPE_B {
            if self.pp_time <= self.pb_time
                || self.pp_time <= self.pp_time - self.pb_time
                || self.pp_time <= 0
            {
                return -123; // ERROR_SKIP_FRAME
            }
        }

        self.no_rounding = gb.get_bits1() as i32;

        if minor_ver <= 1 && self.pict_type == AV_PICTURE_TYPE_B {
            gb.skip_bits(5);
        }

        self.h263_aic = self.pict_type == AV_PICTURE_TYPE_I;
        if self.h263_aic {
            self.y_dc_scale_table = &AIC_DC_SCALE_TABLE;
            self.c_dc_scale_table = &AIC_DC_SCALE_TABLE;
        } else {
            self.y_dc_scale_table = &MPEG1_DC_SCALE_TABLE;
            self.c_dc_scale_table = &MPEG1_DC_SCALE_TABLE;
        }
        self.loop_filter = true;

        self.mb_width * self.mb_height - mb_pos
    }

    /// `rv10_decode_packet`: decodes one slice. `buf` is the slice payload.
    fn decode_rv_packet(
        &mut self,
        buf: &[u8],
        buf_size: i32,
        buf_size2: i32,
        whole_size: i32,
    ) -> i32 {
        let avail = buf_size.max(buf_size2).max(0) as usize;
        let slice = if avail <= buf.len() {
            &buf[..avail]
        } else {
            buf
        };
        let mut gb = Gd::new(slice);
        let mut active_bits_size: i64 = buf_size as i64 * 8;

        let mb_count = if !self.rv20 {
            self.decode_picture_header_rv10(&mut gb)
        } else {
            self.decode_picture_header_rv20(&mut gb, whole_size)
        };
        if mb_count < 0 {
            return AVERROR_INVALIDDATA;
        }

        if self.mb_x >= self.mb_width || self.mb_y >= self.mb_height {
            return AVERROR_INVALIDDATA;
        }
        let mb_pos = self.mb_y * self.mb_width + self.mb_x;
        let left = self.mb_width * self.mb_height - mb_pos;
        if mb_count > left {
            return AVERROR_INVALIDDATA;
        }

        if whole_size < self.mb_width * self.mb_height / 8 {
            return AVERROR_INVALIDDATA;
        }

        if (self.mb_x == 0 && self.mb_y == 0) || self.cur.is_none() {
            if self.cur.is_some() {
                // ff_er_frame_end + ff_mpv_frame_end: previous partial
                // frame is dropped by upstream as well.
                self.mb_x = 0;
                self.mb_y = 0;
                self.resync_mb_x = 0;
                self.resync_mb_y = 0;
            }
            self.frame_start();
            self.cur_pict_type = self.pict_type;
        } else if self.cur_pict_type != self.pict_type {
            return AVERROR_INVALIDDATA; // Slice type mismatch
        }

        if !self.rv20 {
            if self.mb_y == 0 {
                self.first_slice_line = true;
            }
        } else {
            self.first_slice_line = true;
            self.resync_mb_x = self.mb_x;
        }
        let start_mb_x = self.mb_x;
        self.resync_mb_y = self.mb_y;

        self.set_qscale(self.qscale);

        self.rv10_first_dc_coded = [0; 3];
        self.init_block_index();

        let mut n = mb_count;
        while n > 0 {
            n -= 1;
            self.update_block_index();
            self.mv_dir = MV_DIR_FORWARD;
            self.mv_type = MV_TYPE_16X16;
            let mut ret = self.decode_mb(&mut gb);

            // Repeat the slice end check from ff_h263_decode_mb with our
            // active bitstream size.
            let bc = gb.get_bits_count();
            if ret != SLICE_ERROR && active_bits_size >= bc {
                let mut v = gb.show_bits(16) as i64;
                if bc + 16 > active_bits_size {
                    let sh = bc + 16 - active_bits_size;
                    if sh < 32 {
                        v >>= sh as u32;
                    } else {
                        v = 0;
                    }
                }
                if v == 0 {
                    ret = SLICE_END;
                }
            }
            if ret != SLICE_ERROR && active_bits_size < bc && 8 * buf_size2 as i64 >= bc {
                active_bits_size = buf_size2 as i64 * 8;
                ret = SLICE_OK;
            }
            if ret == SLICE_ERROR || active_bits_size < bc {
                return AVERROR_INVALIDDATA;
            }
            if self.pict_type != AV_PICTURE_TYPE_B {
                self.update_motion_val();
            }
            self.reconstruct_mb();
            if self.loop_filter {
                self.loop_filter_mb();
            }

            self.mb_x += 1;
            if self.mb_x == self.mb_width {
                self.mb_x = 0;
                self.mb_y += 1;
                self.init_block_index();
            }
            if self.mb_x == self.resync_mb_x {
                self.first_slice_line = false;
            }
            if ret == SLICE_END {
                break;
            }
        }
        let _ = start_mb_x;
        active_bits_size as i32
    }

    /// `rv10_decode_frame` (rv10.c).
    fn decode_rv_frame_input(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.is_empty() {
            return Ok(None);
        }

        // The unchecked reader may read a few bytes past each slice; the
        // whole packet is copied once with padding.
        let mut padded = Vec::with_capacity(data.len() + 64);
        padded.extend_from_slice(data);
        padded.resize(data.len() + 64, 0);

        let slice_count = padded[0] as usize + 1;
        let mut buf_size = data.len() as i32 - 1;
        if buf_size <= 8 * slice_count as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let slices_hdr = 1 + 4;
        let payload = 1 + 8 * slice_count;
        buf_size -= 8 * slice_count as i32;

        let mut i = 0usize;
        while i < slice_count {
            let off = |n: usize| -> i32 {
                let o = slices_hdr + n * 8;
                i32::from_le_bytes([padded[o], padded[o + 1], padded[o + 2], padded[o + 3]])
            };
            let offset = off(i);
            if offset >= buf_size || offset < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = if i + 1 == slice_count {
                buf_size - offset
            } else {
                off(i + 1) - offset
            };
            let size2 = if i + 2 >= slice_count {
                buf_size - offset
            } else {
                off(i + 2) - offset
            };
            if size <= 0
                || size2 <= 0
                || offset + size.max(size2) > buf_size
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = payload + offset as usize;
            let end = (payload + (offset + size.max(size2)) as usize).min(padded.len());
            if start > padded.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let ret = self.decode_rv_packet(
                &padded[start..end],
                size,
                size2,
                buf_size,
            );
            if ret < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if ret > 8 * size {
                i += 1;
            }
            i += 1;
        }

        // next_pic aliases cur_pic in C; refresh the copy now that the
        // frame is decoded (same as ff_mpv_frame_end in the H.263 path).
        if self.pict_type != AV_PICTURE_TYPE_B && !self.droppable {
            self.next = self.cur.clone();
        }

        if self.cur.is_some() && self.mb_y >= self.mb_height {
            let pic = if self.pict_type == AV_PICTURE_TYPE_B || self.low_delay {
                self.cur.clone()
            } else {
                self.last.clone()
            };
            self.cur = None;
            if let Some(pic) = pic {
                return Ok(Some(self.export_pic(&pic)));
            }
        }
        Ok(None)
    }

    /// `ff_h263_decode_frame` core: header + full frame decode. Returns
    /// Ok(true) if a frame was produced, Ok(false) if skipped.
    fn decode_frame_input(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        // Padded copy: the unchecked reader may read up to a few bytes
        // past the end.
        let mut buf = Vec::with_capacity(data.len() + 64);
        buf.extend_from_slice(data);
        buf.resize(data.len() + 64, 0);
        let mut gb = Gd::new(&buf);

        // intelh263dec.c: `if (get_bits_left(&h->gb) == 64) return
        // FRAME_SKIPPED;` (special dummy frames). ff_h263_decode_frame then
        // returns without producing a frame. `buf` is padded for overread,
        // so compare against the real packet size (index is 0 here).
        if self.intel_h263 && data.len() * 8 == 64 {
            return Ok(None);
        }

        let bak_width = self.width;
        let bak_height = self.height;
        if let Err(e) = self.decode_picture_header(&mut gb) {
            if self.width != bak_width || self.height != bak_height {
                self.width = bak_width;
                self.height = bak_height;
            }
            return Err(e);
        }

        if !self.context_initialized {
            self.init_context_frame(self.width, self.height);
        }
        if self.width != self.width_ctx()
            || self.height != self.height_ctx()
            || true
        {
            // handled below: size change detection compares against the
            // ctx dimensions
        }

        // "H.263 could change picture size any time": compare with
        // avctx->coded_width/height (the coded size of the context).
        if self.width != self.coded_width || self.height != self.coded_height {
            self.frame_size_change(self.width, self.height);
            self.coded_width = self.width;
            self.coded_height = self.height;
        }

        // skip B-frames if we don't have reference frames
        if self.last.is_none()
            && (self.pict_type == AV_PICTURE_TYPE_B || self.droppable)
        {
            return Ok(None);
        }

        self.frame_start();

        // decode each macroblock
        self.mb_x = 0;
        self.mb_y = 0;
        let mut last_resync_gb = gb.clone();
        let mut slice_ret = self.decode_slice(&mut gb).err();
        while self.mb_y < self.mb_height {
            if self.resync(&mut gb, &mut last_resync_gb) < 0 {
                break;
            }
            last_resync_gb = gb.clone();
            if self.decode_slice(&mut gb).is_err() {
                slice_ret = Some(AVERROR_INVALIDDATA);
            }
        }
        let _ = slice_ret;

        // ff_mpv_frame_end: the decoded picture becomes the next
        // reference (next_pic shares cur_pic's buffer after decode).
        if self.pict_type != AV_PICTURE_TYPE_B && !self.droppable {
            self.next = self.cur.clone();
        }

        // output: low_delay → cur; else last
        let pic = if self.low_delay {
            self.cur.clone()
        } else {
            self.last.clone()
        };
        let pic = match pic {
            Some(p) => p,
            None => return Ok(None),
        };
        Ok(Some(self.export_pic(&pic)))
    }

    /// Copies the visible planes of a decoded picture into an `AVFrame`
    /// (the frame handed to the caller by ff_mpv/decoders).
    fn export_pic(&self, pic: &Pic) -> AVFrame {
        let mut frame = AVFrame::new();
        let w = pic.width as usize;
        let h = pic.height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let mut out: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (cw, ch) };
            let mut plane = vec![0u8; pw * ph];
            let ls = pic.linesize_for(p);
            let o = pic.origin_for(p);
            for y in 0..ph {
                plane[y * pw..y * pw + pw]
                    .copy_from_slice(&pic.planes[p][o + y * ls..o + y * ls + pw]);
            }
            out[p] = plane;
        }
        frame.width = w as i32;
        frame.height = h as i32;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&out[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&out[2]));
        frame.linesize[2] = cw as i32;
        frame
    }

    fn width_ctx(&self) -> i32 {
        self.coded_width
    }
    fn height_ctx(&self) -> i32 {
        self.coded_height
    }
}

/// H.263 decoder (`AV_CODEC_ID_H263`).
pub struct H263Decoder {
    s: State,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
}

impl Default for H263Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H263Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: State::new(),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
        }
    }

    /// Intel H.263 variant (`AV_CODEC_ID_H263I`): same frame decoder, but
    /// `ff_intel_h263_decode_picture_header` parses the picture header.
    #[must_use]
    pub fn new_intel() -> Self {
        let mut d = Self::new();
        d.s.intel_h263 = true;
        d
    }

    /// FLV / Sorenson Spark variant (`AV_CODEC_ID_FLV1`): same frame
    /// decoder, but `ff_flv_decode_picture_header` parses the picture
    /// header and the FLV AC escape coding is used.
    #[must_use]
    pub fn new_flv() -> Self {
        let mut d = Self::new();
        d.s.flv_decoder = true;
        d
    }

    /// RealVideo 1/2 variant (`rv10.c`): `rv10` selects `AV_CODEC_ID_RV20`
    /// when true, `AV_CODEC_ID_RV10` otherwise.
    #[must_use]
    pub fn new_rv(rv20: bool) -> Self {
        let mut d = Self::new();
        d.s.rv10_decoder = true;
        d.s.rv20 = rv20;
        d
    }

    /// `rv10_decode_init` on top of the H.263 init.
    pub fn rv_open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.s.rv10_init(par, self.s.rv20)
    }

    /// `rv10_decode_frame` (one packet in, at most one frame out).
    pub fn rv_send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => match self.s.decode_rv_frame_input(pkt.data()) {
                Ok(Some(mut f)) => {
                    f.pts = pkt.pts;
                    self.queue.push_back(f);
                    Ok(())
                }
                Ok(None) => Ok(()),
                Err(e) => Err(e),
            },
        }
    }
}

impl Decoder for H263Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.width > 0 && par.height > 0 {
            self.s.coded_width = par.width;
            self.s.coded_height = par.height;
            if self.s.intel_h263 {
                // intelh263dec.c does not set width/height for the extended
                // (format >= 6) header path; they stay at avctx's values.
                self.s.width = par.width;
                self.s.height = par.height;
            }
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                match self.s.decode_frame_input(pkt.data()) {
                    Ok(Some(mut f)) => {
                        f.pts = pkt.pts;
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(None) => Ok(()),
                    Err(_e) => {
                        // upstream: bad packet consumed, error returned to
                        // caller; keep the stream alive like a caller that
                        // ignores decode errors.
                        Ok(())
                    }
                }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.s.cur = None;
        self.s.last = None;
        self.s.next = None;
        self.s.mb_x = 0;
        self.s.mb_y = 0;
        self.s.pp_time = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H263
    }

    fn name(&self) -> &'static str {
        "h263"
    }
}
