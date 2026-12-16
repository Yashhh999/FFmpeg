//! MPEG-4 Part 2 decoder (simple profile, I/P/B VOPs, yuv420p).
//!
//! Port of FFmpeg release/9.1:
//!   libavcodec/mpeg4videodec.c  (headers, macroblock/block parsing, AC/DC
//!                                prediction, B-frame direct mode)
//!   libavcodec/mpeg4video.c    (direct-MV helpers, buffer cleaning)
//!   libavcodec/mpeg4data.h     (MPEG-4 VLC / quantizer tables)
//!   libavcodec/h263dec.c       (frame decode loop, slice loop)
//!   libavcodec/ituh263dec.c    (MCBPC/CBPY/MV VLCs, resync search)
//!   libavcodec/h263.c          (MV prediction, motion-val bookkeeping)
//!   libavcodec/mpegvideo_dec.c (ff_mpv_frame_start/end, ff_mpv_reconstruct_mb)
//!   libavcodec/mpegvideo_motion.c (half-pel MC, 4MV, chroma MC)
//!   libavcodec/mpegvideo_unquantize.c (H.263 and MPEG-2 style dequant)
//!   libavcodec/mpegvideo.c     (block index setup, context buffers)
//!   libavcodec/hpeldsp.c       (put/avg/no_rnd pixel ops)
//!   libavcodec/videodsp_template.c (emulated_edge_mc)
//!   libavcodec/simple_idct_template.c (8x8 IDCT; copied from
//!                                `crate::idct` so this module is
//!                                self-contained)
//!
//! Supported: visual object sequence, VOL control parameters (dimensions,
//! aspect, time base, quant type incl. custom matrices, quarter-sample flag,
//! interlaced flag, sprite flags, data partitioning flag), VOP header
//! (I/P/B/S coding type, time base/increment, rounding, intra DC threshold),
//! macroblock parsing for I/P/B VOPs (I/P with 16x16 and 8x8/4MV motion,
//! B with forward/backward/bidirectional/direct modes), MPEG-4 DC and AC
//! prediction, MPEG-4 and H.263 quantization, MPEG-2-style quantization with
//! (custom) matrices, half-pel motion compensation with edge emulation,
//! B-frame reordering, GOP headers, user-data detection, video packet
//! resynchronisation and data-partitioned VOPs (partitions A/B/C).
//!
//! Deliberately unsupported (documented, clean error instead of garbage):
//! - GMC / sprites (`vol_sprite_usage != 0`): flags are parsed, decoding of
//!   a GMC VOP returns `AVERROR_PATCHWELCOME`.
//! - Interlaced streams (`progressive_sequence == 0`): the flags are parsed
//!   but field motion / interlaced DCT is declined.
//! - Quarter-sample (`quarter_sample`): flag parsed, declined.
//! - Simple Studio profile, non-rectangular shapes, scalability
//!   enhancement layers, `new_pred` reference selection and reversible VLC
//!   (RVLC, `rvlc == 1`).
//! - DivX/Xvid encoder bug workarounds and packed B-frames are not applied
//!   (streams from those encoders may differ slightly).
//! - Error concealment (`error_resilience.c`): on a mid-frame error the
//!   macroblocks decoded so far are output; clean streams are bit-exact.
//!
//! Blocks are kept in raster order (the IDCT below is a raster IDCT), so
//! every `idct_permutation[...]` lookup of the C code collapses to the
//! identity/zigzag position it denotes; `raster_end[]` is recomputed for the
//! raster scan.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[path = "mpeg4_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants (h263dec.h, mpegvideo.h, mpegutils.h, h263data.h)
// ============================================================================

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;
const AV_PICTURE_TYPE_S: i32 = 4;

// mb_type bit flags: exact values from libavcodec/mpegutils.h.
const MB_TYPE_INTRA: i32 = 1; // MB_TYPE_INTRA4x4
#[allow(dead_code)]
const MB_TYPE_CBP: i32 = 1 << 10;
#[allow(dead_code)]
const MB_TYPE_QUANT: i32 = 1 << 11;
const MB_TYPE_16X16: i32 = 1 << 3;
const MB_TYPE_16X8: i32 = 1 << 4;
#[allow(dead_code)]
const MB_TYPE_8X16: i32 = 1 << 5;
const MB_TYPE_8X8: i32 = 1 << 6;
const MB_TYPE_INTERLACED: i32 = 1 << 7;
const MB_TYPE_DIRECT2: i32 = 1 << 8;
const MB_TYPE_ACPRED: i32 = 1 << 18;
#[allow(dead_code)]
const MB_TYPE_GMC: i32 = 1 << 16;
const MB_TYPE_FORWARD_MV: i32 = 1 << 12;
const MB_TYPE_BACKWARD_MV: i32 = 1 << 13;
const MB_TYPE_BIDIR_MV: i32 = MB_TYPE_FORWARD_MV | MB_TYPE_BACKWARD_MV;
const MB_TYPE_SKIP: i32 = 1 << 17;

const MV_DIR_FORWARD: i32 = 1;
const MV_DIR_BACKWARD: i32 = 2;
const MV_DIR_DIRECT: i32 = 4;

const MV_TYPE_16X16: i32 = 0;
const MV_TYPE_8X8: i32 = 1;
#[allow(dead_code)]
const MV_TYPE_FIELD: i32 = 2;

const SLICE_OK: i32 = 0;
const SLICE_ERROR: i32 = -1;
const SLICE_END: i32 = -2;
const SLICE_NOEND: i32 = -3;

/// `AVERROR_PATCHWELCOME` = -MKTAG('P','A','W','E').
const AVERROR_PATCHWELCOME: i32 = -0x4557_4150;

/// Start codes (mpeg4videodefs.h).
const VOS_STARTCODE: u32 = 0x1B0;
const USER_DATA_STARTCODE: u32 = 0x1B2;
const GOP_STARTCODE: u32 = 0x1B3;
const VISUAL_OBJ_STARTCODE: u32 = 0x1B5;
const VOP_STARTCODE: u32 = 0x1B6;

const RECT_SHAPE: i32 = 0;
#[allow(dead_code)]
const BIN_SHAPE: i32 = 1;
#[allow(dead_code)]
const BIN_ONLY_SHAPE: i32 = 2;
#[allow(dead_code)]
const GRAY_SHAPE: i32 = 3;

#[allow(dead_code)]
const SIMPLE_VO_TYPE: i32 = 1;
#[allow(dead_code)]
const CORE_VO_TYPE: i32 = 3;
#[allow(dead_code)]
const MAIN_VO_TYPE: i32 = 4;
#[allow(dead_code)]
const ADV_SIMPLE_VO_TYPE: i32 = 17;
const SIMPLE_STUDIO_VO_TYPE: i32 = 14;
const CORE_STUDIO_VO_TYPE: i32 = 15;

const STATIC_SPRITE: i32 = 1;
const GMC_SPRITE: i32 = 2;

const CHROMA_420: i32 = 1;

const FF_ASPECT_EXTENDED: i32 = 15;

/// `DC_MARKER` (19 bits) and `MOTION_MARKER` (17 bits), mpeg4videodefs.h.
const DC_MARKER: u32 = 0x6B001;
const MOTION_MARKER: u32 = 0x1F001;

/// Frame was skipped (no picture to output), matches FFmpeg's FRAME_SKIPPED.
const FRAME_SKIPPED: i32 = 1;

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

    /// Peek the next 32 bits (8-byte window, big endian).
    #[allow(dead_code)]
    #[inline]
    fn show_bits32(&self) -> u32 {
        let byte = self.index >> 3;
        let bit = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v = (v << 8) | self.byte(byte + k) as u64;
        }
        ((v << bit) >> 32) as u32
    }

    /// `show_bits_long` for 0..=32.
    #[allow(dead_code)]
    #[inline]
    fn show_bits_long(&self, n: i32) -> u32 {
        if n <= 25 {
            self.show_bits(n)
        } else if n <= 32 {
            self.show_bits32() >> (32 - n as u32)
        } else {
            0
        }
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

    /// `get_bits_long` (works for n up to 32).
    #[allow(dead_code)]
    #[inline]
    fn get_bits_long(&mut self, n: i32) -> u32 {
        let v = self.show_bits_long(n);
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

    #[inline]
    fn skip_bits_long(&mut self, n: i64) {
        self.index += n;
    }

    /// `align_get_bits`: `n = -get_bits_count(s) & 7; if (n) skip_bits(s, n)`.
    #[inline]
    fn align_get_bits(&mut self) {
        let n = (-self.index) & 7;
        if n != 0 {
            self.index += n;
        }
    }

    /// `SHOW_SBITS(name, gb, n)` = sign extension of the next n bits.
    #[inline]
    fn show_sbits(&self, n: i32) -> i32 {
        let v = self.show_bits(n) as i32;
        let shift = 32 - n as u32;
        (v << shift) >> shift
    }

    /// `get_sbits` (n in 1..=25).
    #[inline]
    fn get_sbits(&mut self, n: i32) -> i32 {
        let v = self.show_sbits(n);
        self.index += n as i64;
        v
    }

    /// `get_xbits`: MPEG-style signed code; the MSB of the n-bit code is the
    /// sign (1 = positive). Exact port of get_bits.h's bit-twiddling:
    /// `v >= 2^(n-1) ? v : v - (2^n - 1)`.
    #[inline]
    fn get_xbits(&mut self, n: i32) -> i32 {
        debug_assert!(n > 0 && n <= 25);
        let v = self.get_bits(n) as i32;
        if v >= (1 << (n - 1)) {
            v
        } else {
            v - ((1 << n) - 1)
        }
    }
}

// ============================================================================
// Static VLC tables (vlc.c build_table semantics, MSB-first)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Elem {
    sym: i32,
    len: i32,
}

impl Elem {
    const INVALID: Elem = Elem { sym: -1, len: 0 };
}

/// Single-root VLC table. All MPEG-4 tables used here have code lengths
/// <= the root bits (or are built with a full max-length root), so a flat
/// table is equivalent to FFmpeg's two-level table.
struct Vlc {
    bits: i32,
    table: Vec<Elem>,
}

impl Vlc {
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
            let base = (code as usize) << (bits - l);
            for j in 0..(1usize << (bits - l)) {
                table[base + j] = Elem { sym, len: l };
            }
        }
        Self { bits, table }
    }

    #[inline]
    fn get_vlc2(&self, gb: &mut Gd) -> i32 {
        let idx = gb.show_bits(self.bits) as usize;
        let e = self.table[idx];
        gb.skip_bits(e.len);
        e.sym
    }
}

/// `RL_VLC_ELEM` table for one qscale (ff_rl_init_vlc).
struct RlVlc {
    level: Vec<i16>,
    run: Vec<i16>,
    len: Vec<i8>,
}

impl RlVlc {
    fn new(
        code_tab: &[[u16; 2]],
        run_tab: &[i8],
        level_tab: &[i8],
        n: usize,
        last: usize,
        qmul: i32,
        qadd: i32,
    ) -> Self {
        let bits: i32 = code_tab
            .iter()
            .map(|e| e[1] as i32)
            .max()
            .unwrap_or(1)
            .max(1);
        let table_size = 1usize << bits;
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
                level[i] = 64; // MAX_LEVEL
            } else if idx as usize == n {
                // escape
                run[i] = 66;
                level[i] = 0;
            } else {
                let mut r = run_tab[idx as usize] as i32 + 1;
                let lv = level_tab[idx as usize] as i32 * qmul + qadd;
                if idx as usize >= last {
                    r += 192;
                }
                run[i] = r as i16;
                level[i] = lv as i16;
            }
        }
        Self { level, run, len }
    }

    /// `GET_RL_VLC(level, run, re, gb, rl_vlc, TEX_VLC_BITS, 2, show)`.
    /// With `show`, the code bits are not consumed.
    #[inline]
    fn get(&self, gb: &mut Gd, show: bool) -> (i32, i32) {
        let bits = self.level.len().trailing_zeros() as i32;
        let idx = gb.show_bits(bits) as usize;
        let l = self.len[idx] as i32;
        let level = self.level[idx] as i32;
        let run = self.run[idx] as i32;
        if !show {
            gb.skip_bits(l);
        }
        (level, run)
    }
}

/// `ff_rl_init` max_level/max_run/index_run arrays.
struct RlTable {
    max_level: [[i8; 65]; 2],
    max_run: [[i8; 65]; 2],
    #[allow(dead_code)]
    index_run: [[u8; 65]; 2],
}

impl RlTable {
    fn init(
        _code: &'static [[u16; 2]],
        run_tab: &'static [i8],
        level_tab: &'static [i8],
        n: usize,
        last: usize,
    ) -> Self {
        let mut max_level = [[0i8; 65]; 2];
        let mut max_run = [[0i8; 65]; 2];
        let mut index_run = [[0u8; 65]; 2];
        for l in 0..2 {
            let (start, end) = if l == 0 { (0, last) } else { (last, n) };
            index_run[l] = [n as u8; 65];
            for i in start..end {
                let run = run_tab[i] as usize;
                let level = level_tab[i] as usize;
                if index_run[l][run] as usize == n {
                    index_run[l][run] = i as u8;
                }
                if level_tab[i] > max_level[l][run] {
                    max_level[l][run] = level_tab[i];
                }
                if (run as i8) > max_run[l][level] {
                    max_run[l][level] = run as i8;
                }
            }
        }
        Self {
            max_level,
            max_run,
            index_run,
        }
    }
}

struct Tables {
    dc_lum: Vlc,
    dc_chrom: Vlc,
    intra_mcbpc: Vlc,
    inter_mcbpc: Vlc,
    cbpy: Vlc,
    mv: Vlc,
    mb_type_b: Vlc,
    rl_intra: RlTable,
    rl_inter: RlTable,
    /// `ff_rl_init_vlc` output for q=0..31 of the inter table.
    rl_inter_vlc: Vec<RlVlc>,
    /// q=0 of the intra table.
    rl_intra_vlc: RlVlc,
}

fn tables() -> &'static Tables {
    use std::sync::OnceLock;
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let p = |t: &[[u8; 2]]| t.iter().map(|e| (e[0] as u32, e[1])).collect::<Vec<_>>();
        let rl_intra = RlTable::init(
            &INTRA_VLC,
            &INTRA_RUN,
            &INTRA_LEVEL,
            RL_NB_ELEMS,
            MPEG4_RL_LAST,
        );
        let rl_inter = RlTable::init(
            &INTER_VLC,
            &INTER_RUN,
            &INTER_LEVEL,
            RL_NB_ELEMS,
            H263_INTER_RL_LAST,
        );
        let mut rl_inter_vlc = Vec::with_capacity(32);
        rl_inter_vlc.push(RlVlc::new(
            &INTER_VLC,
            &INTER_RUN,
            &INTER_LEVEL,
            RL_NB_ELEMS,
            H263_INTER_RL_LAST,
            1,
            0,
        ));
        for q in 1..32 {
            rl_inter_vlc.push(RlVlc::new(
                &INTER_VLC,
                &INTER_RUN,
                &INTER_LEVEL,
                RL_NB_ELEMS,
                H263_INTER_RL_LAST,
                q * 2,
                (q - 1) | 1,
            ));
        }
        let rl_intra_vlc = RlVlc::new(
            &INTRA_VLC,
            &INTRA_RUN,
            &INTRA_LEVEL,
            RL_NB_ELEMS,
            MPEG4_RL_LAST,
            1,
            0,
        );
        Tables {
            // FFmpeg initializes the DC VLCs with only the first 10 codes
            // (`10 /* 13 */` in mpeg4videodec.c) - mirror that exactly.
            dc_lum: Vlc::init(
                9,
                &(0..10)
                    .map(|i| (DC_LUM_CODE[i][0] as u32, DC_LUM_CODE[i][1]))
                    .collect::<Vec<_>>(),
                None,
            ),
            dc_chrom: Vlc::init(
                9,
                &(0..10)
                    .map(|i| (DC_CHROM_CODE[i][0] as u32, DC_CHROM_CODE[i][1]))
                    .collect::<Vec<_>>(),
                None,
            ),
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
            mb_type_b: Vlc::init(
                4,
                &p(&MB_TYPE_B_TAB),
                Some(&[
                    MB_TYPE_DIRECT2 | MB_TYPE_BIDIR_MV,
                    MB_TYPE_BIDIR_MV | MB_TYPE_16X16,
                    MB_TYPE_BACKWARD_MV | MB_TYPE_16X16,
                    MB_TYPE_FORWARD_MV | MB_TYPE_16X16,
                ]),
            ),
            rl_intra,
            rl_inter,
            rl_inter_vlc,
            rl_intra_vlc,
        }
    })
}

// ============================================================================
// Small helpers
// ============================================================================

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if c > b {
            if c > a {
                a
            } else {
                c
            }
        } else {
            b
        }
    } else if b > c {
        if c > a {
            c
        } else {
            a
        }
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

fn check_marker(gb: &mut Gd) -> i32 {
    gb.get_bits1() as i32
}

/// `ff_h263_round_chroma(x)`.
fn round_chroma(x: i32) -> i32 {
    const TAB: [i32; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1];
    TAB[(x & 0xf) as usize] + (x >> 3)
}

/// `ROUNDED_DIV(a, b)` for positive b.
#[inline]
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

/// `av_log2`.
#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

// ============================================================================
// 8x8 IDCT (ff_simple_idct, copied from `crate::idct` - keep in sync)
// ============================================================================

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

fn idct_row(row: &mut [i32; 8]) {
    if row[1] == 0
        && row[2] == 0
        && row[3] == 0
        && row[4] == 0
        && row[5] == 0
        && row[6] == 0
        && row[7] == 0
    {
        let temp = (row[0] * (1 << DC_SHIFT)) & 0xFFFF;
        let v = (temp & 0xFFFF) as i16 as i32;
        row.iter_mut().for_each(|p| *p = v);
        return;
    }
    let mut a0 = W4 * row[0] + (1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 += W2 * row[2];
    a1 += W6 * row[2];
    a2 -= W6 * row[2];
    a3 -= W2 * row[2];

    let mut b0 = W1 * row[1];
    b0 += W3 * row[3];
    let mut b1 = W3 * row[1];
    b1 += -W7 * row[3];
    let mut b2 = W5 * row[1];
    b2 += -W1 * row[3];
    let mut b3 = W7 * row[1];
    b3 += -W5 * row[3];

    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        a0 += W4 * row[4] + W6 * row[6];
        a1 += -W4 * row[4] - W2 * row[6];
        a2 += -W4 * row[4] + W2 * row[6];
        a3 += W4 * row[4] - W6 * row[6];

        b0 += W5 * row[5];
        b0 += W7 * row[7];
        b1 += -W1 * row[5];
        b1 += -W5 * row[7];
        b2 += W7 * row[5];
        b2 += W3 * row[7];
        b3 += W3 * row[5];
        b3 += -W1 * row[7];
    }

    row[0] = (a0 + b0) >> ROW_SHIFT;
    row[7] = (a0 - b0) >> ROW_SHIFT;
    row[1] = (a1 + b1) >> ROW_SHIFT;
    row[6] = (a1 - b1) >> ROW_SHIFT;
    row[2] = (a2 + b2) >> ROW_SHIFT;
    row[5] = (a2 - b2) >> ROW_SHIFT;
    row[3] = (a3 + b3) >> ROW_SHIFT;
    row[4] = (a3 - b3) >> ROW_SHIFT;
}

fn idct_col_sums(block: &[i32; 64], c: usize) -> [i32; 8] {
    let col = |r: usize| block[r * 8 + c];
    let mut a0 = W4 * (col(0) + ((1 << (COL_SHIFT - 1)) / W4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 += W2 * col(2);
    a1 += W6 * col(2);
    a2 += -W6 * col(2);
    a3 += -W2 * col(2);

    let mut b0 = W1 * col(1);
    let mut b1 = W3 * col(1);
    let mut b2 = W5 * col(1);
    let mut b3 = W7 * col(1);
    b0 += W3 * col(3);
    b1 += -W7 * col(3);
    b2 += -W1 * col(3);
    b3 += -W5 * col(3);

    if col(4) != 0 {
        a0 += W4 * col(4);
        a1 += -W4 * col(4);
        a2 += -W4 * col(4);
        a3 += W4 * col(4);
    }
    if col(5) != 0 {
        b0 += W5 * col(5);
        b1 += -W1 * col(5);
        b2 += W7 * col(5);
        b3 += W3 * col(5);
    }
    if col(6) != 0 {
        a0 += W6 * col(6);
        a1 += -W2 * col(6);
        a2 += W2 * col(6);
        a3 += -W6 * col(6);
    }
    if col(7) != 0 {
        b0 += W7 * col(7);
        b1 += -W5 * col(7);
        b2 += W3 * col(7);
        b3 += -W1 * col(7);
    }
    [
        (a0 + b0) >> COL_SHIFT,
        (a1 + b1) >> COL_SHIFT,
        (a2 + b2) >> COL_SHIFT,
        (a3 + b3) >> COL_SHIFT,
        (a3 - b3) >> COL_SHIFT,
        (a2 - b2) >> COL_SHIFT,
        (a1 - b1) >> COL_SHIFT,
        (a0 - b0) >> COL_SHIFT,
    ]
}

fn idct(block: &mut [i32; 64]) {
    for i in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        let s = idct_col_sums(block, c);
        for r in 0..8 {
            out[r * 8 + c] = s[r];
        }
    }
    *block = out;
}

fn idct_put(dst: &mut [u8], stride: usize, block: &[i16]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = block[i] as i32;
    }
    idct(&mut b);
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = b[y * 8 + x].clamp(0, 255) as u8;
        }
    }
}

fn idct_add(dst: &mut [u8], stride: usize, block: &[i16]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = block[i] as i32;
    }
    idct(&mut b);
    for y in 0..8 {
        for x in 0..8 {
            let o = y * stride + x;
            dst[o] = (dst[o] as i32 + b[y * 8 + x]).clamp(0, 255) as u8;
        }
    }
}

// ============================================================================
// Picture buffers (FFmpeg mpegvideo picture layout with edge borders)
// ============================================================================

/// Default border for luma pictures (`EDGE_WIDTH` in mpegvideo.c).
const EDGE_LUMA: usize = 32;
/// Chroma border used by the H.263/MPEG-4 scratchpad line alignment.
const EDGE_CHROMA: usize = 16;

#[derive(Clone)]
struct Pic {
    width: i32,
    height: i32,
    planes: [Vec<u8>; 3],
    linesize: usize,
    uvlinesize: usize,
    /// `motion_val[dir][xy]` (b8 units).
    motion: [Vec<[i16; 2]>; 2],
    /// `mb_type[xy]`.
    mb_type: Vec<i32>,
    /// `qscale_table[xy]`.
    qscale: Vec<i8>,
    /// `mbskip_table[xy]`.
    mbskip: Vec<u8>,
    reference: bool,
}

impl Pic {
    fn new(
        width: i32,
        height: i32,
        b8_array: usize,
        mv_table_size: usize,
        mb_array_size: usize,
        reference: bool,
    ) -> Self {
        let w = width as usize;
        let h = height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let ls = w + 2 * EDGE_LUMA;
        let uvls = cw + 2 * EDGE_CHROMA;
        Self {
            width,
            height,
            planes: [
                vec![0u8; ls * (h + 2 * EDGE_LUMA)],
                vec![0u8; uvls * (ch + 2 * EDGE_CHROMA)],
                vec![0u8; uvls * (ch + 2 * EDGE_CHROMA)],
            ],
            linesize: ls,
            uvlinesize: uvls,
            motion: [vec![[0i16; 2]; b8_array + 4], vec![[0i16; 2]; b8_array + 4]],
            mb_type: vec![0i32; mv_table_size + 1024],
            qscale: vec![0i8; mb_array_size + 1024],
            mbskip: vec![0u8; mb_array_size + 2],
            reference,
        }
    }

    #[inline]
    fn origin(&self, plane: usize) -> usize {
        if plane == 0 {
            EDGE_LUMA * self.linesize + EDGE_LUMA
        } else {
            EDGE_CHROMA * self.uvlinesize + EDGE_CHROMA
        }
    }

    #[inline]
    fn linesize_for(&self, plane: usize) -> usize {
        if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        }
    }

    /// `color_frame(frame, luma)` for dummy reference frames, with the
    /// plane borders replicated (the C version only fills the visible area;
    /// the borders are never read for a clean stream, and replication keeps
    /// the edge-emulation reads in bounds).
    fn color_frame(&mut self, width: i32, height: i32, luma: u8) {
        let w = width as usize;
        let h = height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        for p in 0..3 {
            let (ls, pw, ph, edge, val) = if p == 0 {
                (self.linesize, w, h, EDGE_LUMA, luma)
            } else {
                (self.uvlinesize, cw, ch, EDGE_CHROMA, 0x80u8)
            };
            let origin = edge * ls + edge;
            // visible area plus the horizontal borders
            for y in 0..ph {
                let o = origin + y * ls;
                self.planes[p][o - edge..o + pw + edge].fill(val);
            }
            // top / bottom border rows (full rows, row-aligned)
            let first_row = origin - edge;
            let last_row = first_row + (ph - 1) * ls;
            for y in 0..edge {
                let dst = first_row - (edge - y) * ls;
                let row: Vec<u8> = self.planes[p][first_row..first_row + ls].to_vec();
                self.planes[p][dst..dst + ls].copy_from_slice(&row);
                let dst = last_row + (y + 1) * ls;
                let row: Vec<u8> = self.planes[p][last_row..last_row + ls].to_vec();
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
    context_initialized: bool,

    // qscale state
    qscale: i32,
    chroma_qscale: i32,
    y_dc_scale: i32,
    c_dc_scale: i32,
    chroma_qscale_table: &'static [u8; 32],
    y_dc_scale_table: &'static [u8; 32],
    c_dc_scale_table: &'static [u8; 32],

    // stream/header state
    pict_type: i32,
    no_rounding: i32,
    low_delay: bool,
    progressive_sequence: bool,
    quarter_sample: bool,
    mpeg_quant: bool,
    data_partitioning: bool,
    rvlc: bool,
    resync_marker: bool,
    shape: i32,
    vol_sprite_usage: i32,
    sprite_brightness_change: i32,
    sprite_warping_accuracy: i32,
    num_sprite_warping_points: i32,
    // Parsed for header fidelity; GMC/sprite decoding is declined.
    #[allow(dead_code)]
    real_sprite_warping_points: i32,
    #[allow(dead_code)]
    sprite_offset: [[i32; 2]; 2],
    #[allow(dead_code)]
    sprite_delta: [[i32; 2]; 2],
    #[allow(dead_code)]
    sprite_shift: [i32; 2],
    quant_precision: i32,
    intra_dc_threshold: i32,
    time_increment_bits: i32,
    vo_type: i32,
    vol_control_parameters: i32,
    t_frame: i32,
    new_pred: i32,
    #[allow(dead_code)]
    enhancement_type: i32,
    scalability: i32,
    #[allow(dead_code)]
    rgb: i32,
    cplx_estimation_trash_i: i32,
    cplx_estimation_trash_p: i32,
    cplx_estimation_trash_b: i32,
    divx_version: i32,
    divx_build: i32,
    xvid_build: i32,
    lavc_build: i32,
    picture_number: i32,
    skipped_last_frame: bool,
    interlaced_dct: i32,
    top_field_first: i32,
    alternate_scan: i32,
    partitioned_frame: bool,
    mb_num_left: i32,

    // time base
    time_base: i32,
    last_time_base: i32,
    time: i64,
    last_non_b_time: i64,
    pp_time: u16,
    pb_time: u16,
    pp_field_time: u16,
    pb_field_time: u16,
    frame_rate_num: i32,
    frame_rate_den: i32,
    f_code: i32,
    b_code: i32,

    // MB decode state
    mb_intra: bool,
    mb_skipped: bool,
    mv_dir: i32,
    mv_type: i32,
    mv: [[[i32; 2]; 4]; 2],
    mcsel: i32,
    ac_pred: i32,
    block: [[i16; 64]; 12],
    block_last_index: [i32; 12],
    block_index: [i32; 6],
    dest: [usize; 3],
    mb_x: i32,
    mb_y: i32,
    resync_mb_x: i32,
    resync_mb_y: i32,
    first_slice_line: bool,
    last_mv: [[[i32; 2]; 2]; 2],
    direct_scale_mv: [[i16; 64]; 2],
    // Parsed for interlaced field motion; declined.
    #[allow(dead_code)]
    field_select: [[i32; 2]; 2],

    // tables owned by the MpegEncContext
    dc_val: Vec<i16>,
    ac_val: Vec<[i16; 16]>,
    mbintra_table: Vec<u8>,
    cbp_table: Vec<u8>,
    pred_dir_table: Vec<u8>,
    intra_scantable: [u8; 64],
    intra_raster_end: [u8; 64],
    /// AC-prediction scans in raster order (ff_permute_scantable collapses
    /// to the raw scan because blocks are stored in raster order).
    scan_h: [u8; 64],
    scan_v: [u8; 64],
    intra_matrix: [u16; 64],
    inter_matrix: [u16; 64],
    #[allow(dead_code)]
    chroma_intra_matrix: [u16; 64],
    #[allow(dead_code)]
    chroma_inter_matrix: [u16; 64],

    // pictures
    cur: Option<Pic>,
    last: Option<Pic>,
    next: Option<Pic>,
}

impl State {
    fn new() -> Self {
        let intra_scantable = ZIGZAG.map(|v| v as u8);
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
            y_dc_scale_table: &Y_DC_SCALE_TABLE,
            c_dc_scale_table: &C_DC_SCALE_TABLE,
            pict_type: 0,
            no_rounding: 0,
            low_delay: false,
            progressive_sequence: true,
            quarter_sample: false,
            mpeg_quant: false,
            data_partitioning: false,
            rvlc: false,
            resync_marker: false,
            shape: RECT_SHAPE,
            vol_sprite_usage: 0,
            sprite_brightness_change: 0,
            sprite_warping_accuracy: 0,
            num_sprite_warping_points: 0,
            real_sprite_warping_points: 0,
            sprite_offset: [[0; 2]; 2],
            sprite_delta: [[0; 2]; 2],
            sprite_shift: [0; 2],
            quant_precision: 5,
            intra_dc_threshold: 0,
            time_increment_bits: 4,
            vo_type: 0,
            vol_control_parameters: 0,
            t_frame: 0,
            new_pred: 0,
            enhancement_type: 0,
            scalability: 0,
            rgb: 0,
            cplx_estimation_trash_i: 0,
            cplx_estimation_trash_p: 0,
            cplx_estimation_trash_b: 0,
            divx_version: -1,
            divx_build: -1,
            xvid_build: -1,
            lavc_build: -1,
            picture_number: 0,
            skipped_last_frame: false,
            interlaced_dct: 0,
            top_field_first: 0,
            alternate_scan: 0,
            partitioned_frame: false,
            mb_num_left: 0,
            time_base: 0,
            last_time_base: 0,
            time: 0,
            last_non_b_time: 0,
            pp_time: 0,
            pb_time: 0,
            pp_field_time: 0,
            pb_field_time: 0,
            frame_rate_num: 0,
            frame_rate_den: 1,
            f_code: 1,
            b_code: 1,
            mb_intra: false,
            mb_skipped: false,
            mv_dir: 0,
            mv_type: 0,
            mv: [[[0; 2]; 4]; 2],
            mcsel: 0,
            ac_pred: 0,
            block: [[0; 64]; 12],
            block_last_index: [-1; 12],
            block_index: [0; 6],
            dest: [0; 3],
            mb_x: 0,
            mb_y: 0,
            resync_mb_x: 0,
            resync_mb_y: 0,
            first_slice_line: false,
            last_mv: [[[0; 2]; 2]; 2],
            direct_scale_mv: [[0; 64]; 2],
            field_select: [[0; 2]; 2],
            dc_val: Vec::new(),
            ac_val: Vec::new(),
            mbintra_table: Vec::new(),
            cbp_table: Vec::new(),
            pred_dir_table: Vec::new(),
            intra_scantable,
            intra_raster_end: [0; 64],
            scan_h: ALTERNATE_HORIZONTAL_SCAN,
            scan_v: ALTERNATE_VERTICAL_SCAN,
            intra_matrix: DEFAULT_INTRA_MATRIX,
            inter_matrix: DEFAULT_NON_INTRA_MATRIX,
            chroma_intra_matrix: DEFAULT_INTRA_MATRIX,
            chroma_inter_matrix: DEFAULT_NON_INTRA_MATRIX,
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
        s
    }

    /// `ff_mpv_init_context_frame` for the H.263/MPEG-4 relevant buffers.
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
        self.linesize = (width as usize) + 2 * EDGE_LUMA;
        self.uvlinesize = (((width + 1) / 2) as usize) + 2 * EDGE_CHROMA;
        self.b8_array = (self.b8_stride * self.mb_height * 2) as usize;
        self.yc_size = self.b8_array + 2 * (self.mb_stride * (self.mb_height + 1)) as usize;
        self.mb_array_size = (self.mb_height * self.mb_stride) as usize;
        self.mv_table_size = ((self.mb_height + 2) * self.mb_stride + 1) as usize;

        let prefix = (self.b8_stride + 1) as usize;
        self.dc_val = vec![1024i16; self.yc_size + prefix + 16];
        self.ac_val = vec![[0i16; 16]; self.yc_size + prefix + 16];
        self.mbintra_table = vec![0u8; self.mb_array_size];
        self.cbp_table = vec![0u8; self.mb_array_size];
        self.pred_dir_table = vec![0u8; self.mb_array_size];
        self.context_initialized = true;
    }

    fn frame_size_change(&mut self, width: i32, height: i32) {
        self.cur = None;
        self.last = None;
        self.next = None;
        self.init_context_frame(width, height);
    }

    fn dc_index(&self, raw: i32) -> usize {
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

    /// `ff_update_block_index`: advance the b8-unit indices by one MB and
    /// compute the destination byte offsets.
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
        self.block_index[0] += 2;
        self.block_index[1] += 2;
        self.block_index[2] += 2;
        self.block_index[3] += 2;
        self.block_index[4] += 1;
        self.block_index[5] += 1;
    }

    /// `s->block_wrap[n]`.
    #[inline]
    fn block_wrap(&self, n: usize) -> i32 {
        if n < 4 {
            self.b8_stride
        } else {
            self.mb_stride
        }
    }
}

// ============================================================================
// Motion vectors
// ============================================================================

impl State {
    /// `ff_h263_pred_motion(s, block, dir, &px, &py)`: returns the mot_val
    /// index.
    fn pred_motion(&mut self, block: usize, dir: usize) -> (i32, i32, usize) {
        let wrap = self.b8_stride;
        let off = [2i32, 1, 1, -1];
        let mot_idx = self.block_index[block];
        let cur = self.cur.as_mut().unwrap();
        let mv = &mut cur.motion[dir];
        let at = |mv: &Vec<[i16; 2]>, i: i32| -> [i16; 2] {
            if i >= 0 && (i as usize) < mv.len() {
                mv[i as usize]
            } else {
                [0, 0]
            }
        };
        let a = at(mv, mot_idx - 1);
        let (px, py);
        if self.first_slice_line && block < 3 {
            if block == 0 {
                if self.mb_x == self.resync_mb_x {
                    px = 0;
                    py = 0;
                } else if self.mb_x + 1 == self.resync_mb_x {
                    let c = at(mv, mot_idx + off[block] - wrap);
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
                    let c = at(mv, mot_idx + off[block] - wrap);
                    px = mid_pred(a[0] as i32, 0, c[0] as i32);
                    py = mid_pred(a[1] as i32, 0, c[1] as i32);
                } else {
                    px = a[0] as i32;
                    py = a[1] as i32;
                }
            } else {
                let b = at(mv, mot_idx - wrap);
                let c = at(mv, mot_idx + off[block] - wrap);
                let a = if self.mb_x == self.resync_mb_x {
                    // the C code writes 0 into the motion-val array here
                    if mot_idx - 1 >= 0 && ((mot_idx - 1) as usize) < mv.len() {
                        mv[(mot_idx - 1) as usize] = [0, 0];
                    }
                    [0i16, 0]
                } else {
                    a
                };
                px = mid_pred(a[0] as i32, b[0] as i32, c[0] as i32);
                py = mid_pred(a[1] as i32, b[1] as i32, c[1] as i32);
            }
        } else {
            let b = at(mv, mot_idx - wrap);
            let c = at(mv, mot_idx + off[block] - wrap);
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
        // h263_long_vectors is never set for MPEG-4
        sign_extend(val, 5 + f_code)
    }

    /// `ff_h263_update_motion_val`.
    fn update_motion_val(&mut self) {
        let wrap = self.b8_stride;
        let xy = self.block_index[0];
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

    /// `ff_h263_clean_intra_table_entries(s, xy)` body (caller clears
    /// `mbintra_table[xy]` first).
    fn clean_intra_table_entries(&mut self) {
        let wrap = self.b8_stride;
        let xy = self.block_index[0];
        let uxy = self.block_index[4];
        let vxy = self.block_index[5];
        for i in [xy, xy + 1, xy + wrap, xy + 1 + wrap] {
            let idx = self.dc_index(i);
            if idx < self.dc_val.len() {
                self.dc_val[idx] = 1024;
            }
        }
        for i in [uxy, vxy] {
            let idx = self.dc_index(i);
            if idx < self.dc_val.len() {
                self.dc_val[idx] = 1024;
            }
        }
        for i in [xy + 1, xy + wrap, xy + 1 + wrap, uxy, vxy] {
            let idx = self.dc_index(i);
            if idx < self.ac_val.len() {
                self.ac_val[idx] = [0; 16];
            }
        }
    }
}

// ============================================================================
// Headers (mpeg4videodec.c: GOP / profile-level / visual object / VOL / VOP)
// ============================================================================

impl State {
    /// `mpeg4_decode_gop_header`.
    fn decode_gop_header(&mut self, gb: &mut Gd) -> i32 {
        if gb.show_bits(23) == 0 {
            return AVERROR_INVALIDDATA;
        }
        let hours = gb.get_bits(5) as i32;
        let minutes = gb.get_bits(6) as i32;
        check_marker(gb);
        let seconds = gb.get_bits(6) as i32;
        self.time_base = seconds + 60 * (minutes + 60 * hours);
        gb.skip_bits1();
        gb.skip_bits1();
        0
    }

    /// `mpeg4_decode_profile_level`.
    fn decode_profile_level(&mut self, gb: &mut Gd) -> (i32, i32) {
        let profile = gb.get_bits(4) as i32;
        let mut level = gb.get_bits(4) as i32;
        if profile == 0 && level == 8 {
            level = 0;
        }
        (profile, level)
    }

    /// `mpeg4_decode_visual_object`.
    fn decode_visual_object(&mut self, gb: &mut Gd) {
        let is_visual_object_identifier = gb.get_bits1();
        if is_visual_object_identifier != 0 {
            gb.skip_bits(4 + 3);
        }
        let visual_object_type = gb.get_bits(4);
        if visual_object_type == 1 || visual_object_type == 2 {
            let video_signal_type = gb.get_bits1();
            if video_signal_type != 0 {
                gb.skip_bits(3); // video_format
                gb.skip_bits1(); // video_range
                let color_description = gb.get_bits1();
                if color_description != 0 {
                    gb.skip_bits(8); // color_primaries
                    gb.skip_bits(8); // color_trc
                    gb.skip_bits(8); // colorspace
                }
            }
        }
    }

    /// `mpeg4_load_default_matrices` (raster order: the idct permutation
    /// collapses because blocks are stored in raster order).
    fn load_default_matrices(&mut self) {
        self.intra_matrix = DEFAULT_INTRA_MATRIX;
        self.chroma_intra_matrix = DEFAULT_INTRA_MATRIX;
        self.inter_matrix = DEFAULT_NON_INTRA_MATRIX;
        self.chroma_inter_matrix = DEFAULT_NON_INTRA_MATRIX;
    }

    /// `decode_vol_header`. Returns 0, or a negative error.
    fn decode_vol_header(&mut self, gb: &mut Gd) -> i32 {
        gb.skip_bits(1); // random_accessible_vol
        self.vo_type = gb.get_bits(8) as i32;

        if self.vo_type == CORE_STUDIO_VO_TYPE || self.vo_type == SIMPLE_STUDIO_VO_TYPE {
            // Simple Studio Profile: declined.
            return AVERROR_PATCHWELCOME;
        }

        let vo_ver_id;
        if gb.get_bits1() != 0 {
            vo_ver_id = gb.get_bits(4) as i32;
            gb.skip_bits(3); // vo_priority
        } else {
            vo_ver_id = 1;
        }
        let aspect_ratio_info = gb.get_bits(4) as i32;
        if aspect_ratio_info == FF_ASPECT_EXTENDED {
            gb.skip_bits(8); // par_width
            gb.skip_bits(8); // par_height
        }
        let _ = vo_ver_id;

        self.vol_control_parameters = gb.get_bits1() as i32;
        if self.vol_control_parameters != 0 {
            let chroma_format = gb.get_bits(2) as i32;
            if chroma_format != CHROMA_420 {
                // only 4:2:0 is supported
            }
            self.low_delay = gb.get_bits1() != 0;
            if gb.get_bits1() != 0 {
                // vbv parameters
                gb.skip_bits(15);
                check_marker(gb);
                gb.skip_bits(15);
                check_marker(gb);
                gb.skip_bits(15);
                check_marker(gb);
                gb.skip_bits(3);
                gb.skip_bits(11);
                check_marker(gb);
                gb.skip_bits(15);
                check_marker(gb);
            }
        } else if self.picture_number == 0 {
            match self.vo_type {
                SIMPLE_VO_TYPE | ADV_SIMPLE_VO_TYPE => self.low_delay = true,
                _ => self.low_delay = false,
            }
        }

        self.shape = gb.get_bits(2) as i32;
        if self.shape != RECT_SHAPE {
            // only rectangular shapes are supported
            return AVERROR_PATCHWELCOME;
        }
        if self.shape == GRAY_SHAPE && vo_ver_id != 1 {
            gb.skip_bits(4); // video_object_layer_shape_extension
        }

        check_marker(gb);

        self.frame_rate_num = gb.get_bits(16) as i32;
        if self.frame_rate_num == 0 {
            return AVERROR_INVALIDDATA;
        }
        self.time_increment_bits = av_log2(self.frame_rate_num as u32 - 1) + 1;
        if self.time_increment_bits < 1 {
            self.time_increment_bits = 1;
        }

        check_marker(gb);

        if gb.get_bits1() != 0 {
            self.frame_rate_den = gb.get_bits(self.time_increment_bits) as i32;
        } else {
            self.frame_rate_den = 1;
        }

        self.t_frame = 0;

        let mut quarter_sample = false;
        {
            check_marker(gb);
            let width = gb.get_bits(13) as i32;
            check_marker(gb);
            let height = gb.get_bits(13) as i32;
            check_marker(gb);
            if width != 0 && height != 0 {
                if self.width != 0
                    && self.height != 0
                    && (self.width != width || self.height != height)
                {
                    // context_reinit: handled by the caller comparing sizes
                }
                self.width = width;
                self.height = height;
            }

            self.progressive_sequence = gb.get_bits1() == 0;
            self.interlaced_dct = 0;
            gb.skip_bits1(); // OBMC disable
            self.vol_sprite_usage = if vo_ver_id == 1 {
                gb.get_bits1() as i32
            } else {
                gb.get_bits(2) as i32
            };
            if self.vol_sprite_usage == STATIC_SPRITE || self.vol_sprite_usage == GMC_SPRITE {
                if self.vol_sprite_usage == STATIC_SPRITE {
                    gb.skip_bits(13); // sprite_width
                    check_marker(gb);
                    gb.skip_bits(13); // sprite_height
                    check_marker(gb);
                    gb.skip_bits(13); // sprite_left
                    check_marker(gb);
                    gb.skip_bits(13); // sprite_top
                    check_marker(gb);
                }
                self.num_sprite_warping_points = gb.get_bits(6) as i32;
                if self.num_sprite_warping_points > 3 {
                    self.num_sprite_warping_points = 0;
                    return AVERROR_INVALIDDATA;
                }
                self.sprite_warping_accuracy = gb.get_bits(2) as i32;
                self.sprite_brightness_change = gb.get_bits1() as i32;
                if self.vol_sprite_usage == STATIC_SPRITE {
                    gb.skip_bits1(); // low_latency_sprite
                }
            }

            if gb.get_bits1() != 0 {
                // not_8_bit
                self.quant_precision = gb.get_bits(4) as i32;
                let _bits_per_pixel = gb.get_bits(4);
                if self.quant_precision < 3 || self.quant_precision > 9 {
                    self.quant_precision = 5;
                }
            } else {
                self.quant_precision = 5;
            }

            self.mpeg_quant = gb.get_bits1() != 0;
            if self.mpeg_quant {
                self.load_default_matrices();
                if gb.get_bits1() != 0 {
                    // custom intra matrix
                    let mut last = 0u16;
                    let mut i = 0;
                    while i < 64 {
                        if gb.get_bits_left() < 8 {
                            return AVERROR_INVALIDDATA;
                        }
                        let v = gb.get_bits(8) as u16;
                        if v == 0 {
                            break;
                        }
                        last = v;
                        self.intra_matrix[ZIGZAG[i] as usize] = last;
                        i += 1;
                    }
                    while i < 64 {
                        self.intra_matrix[ZIGZAG[i] as usize] = last;
                        i += 1;
                    }
                }
                if gb.get_bits1() != 0 {
                    // custom non-intra matrix
                    let mut last = 0u16;
                    let mut i = 0;
                    while i < 64 {
                        if gb.get_bits_left() < 8 {
                            return AVERROR_INVALIDDATA;
                        }
                        let v = gb.get_bits(8) as u16;
                        if v == 0 {
                            break;
                        }
                        last = v;
                        self.inter_matrix[ZIGZAG[i] as usize] = last;
                        i += 1;
                    }
                    while i < 64 {
                        self.inter_matrix[ZIGZAG[i] as usize] = last;
                        i += 1;
                    }
                }
            }

            if vo_ver_id != 1 {
                quarter_sample = gb.get_bits1() != 0;
            }
            self.quarter_sample = quarter_sample;

            if gb.get_bits_left() < 4 {
                return AVERROR_INVALIDDATA;
            }

            // complexity estimation
            if gb.get_bits1() == 0 {
                let pos = gb.get_bits_count();
                let estimation_method = gb.get_bits(2) as i32;
                if estimation_method < 2 {
                    if gb.get_bits1() == 0 {
                        for _ in 0..6 {
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                        }
                    }
                    if gb.get_bits1() == 0 {
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                        self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                        self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                    }
                    if check_marker(gb) == 0 {
                        gb.skip_bits_long(pos - gb.get_bits_count());
                        self.cplx_estimation_trash_i = 0;
                        self.cplx_estimation_trash_p = 0;
                        self.cplx_estimation_trash_b = 0;
                    } else {
                        if gb.get_bits1() == 0 {
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_i += 4 * gb.get_bits1() as i32;
                        }
                        if gb.get_bits1() == 0 {
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_b += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                        }
                        if check_marker(gb) == 0 {
                            gb.skip_bits_long(pos - gb.get_bits_count());
                            self.cplx_estimation_trash_i = 0;
                            self.cplx_estimation_trash_p = 0;
                            self.cplx_estimation_trash_b = 0;
                        } else {
                            if estimation_method == 1 {
                                self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32;
                                self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32;
                            }
                        }
                    }
                }
            } else {
                self.cplx_estimation_trash_i = 0;
                self.cplx_estimation_trash_p = 0;
                self.cplx_estimation_trash_b = 0;
            }

            self.resync_marker = gb.get_bits1() == 0;
            self.data_partitioning = gb.get_bits1() != 0;
            if self.data_partitioning {
                self.rvlc = gb.get_bits1() != 0;
            }

            if vo_ver_id != 1 {
                self.new_pred = gb.get_bits1() as i32;
                if self.new_pred != 0 {
                    gb.skip_bits(2); // requested upstream message type
                    gb.skip_bits1(); // newpred segment type
                }
                gb.skip_bits1(); // reduced_res_vop
            } else {
                self.new_pred = 0;
            }

            self.scalability = gb.get_bits1() as i32;
            if self.scalability != 0 {
                let bak = gb.clone();
                gb.skip_bits1(); // hierarchy_type
                gb.skip_bits(4); // ref_layer_id
                gb.skip_bits1(); // ref_layer_sampling_dir
                let h_sampling_factor_n = gb.get_bits(5);
                let h_sampling_factor_m = gb.get_bits(5);
                let v_sampling_factor_n = gb.get_bits(5);
                let v_sampling_factor_m = gb.get_bits(5);
                self.enhancement_type = gb.get_bits1() as i32;
                if h_sampling_factor_n == 0
                    || h_sampling_factor_m == 0
                    || v_sampling_factor_n == 0
                    || v_sampling_factor_m == 0
                {
                    // illegal scalability header; upstream rewinds
                    self.scalability = 0;
                    *gb = bak;
                }
            }
        }
        0
    }

    /// `decode_user_data` (divx / xvid / lavc build detection).
    fn decode_user_data(&mut self, gb: &mut Gd) {
        let mut buf: Vec<u8> = Vec::new();
        for _ in 0..255 {
            if gb.get_bits_count() >= gb.size_in_bits {
                break;
            }
            if gb.show_bits(23) == 0 {
                break;
            }
            buf.push(gb.get_bits(8) as u8);
        }
        let text = String::from_utf8_lossy(&buf).to_string();

        // DivX%dBuild%d%c  /  DivX%db%d%c
        if let Some(rest) = text.strip_prefix("DivX") {
            if let Some((ver, build, last)) = parse_divx(rest) {
                self.divx_version = ver;
                self.divx_build = build;
                let _ = last;
            }
        }

        // FFmpe...b%d  /  FFmpeg v%d.%d.%d / libavcodec build: %d
        if let Some(idx) = text.find("b") {
            if text.starts_with("FFmpe") {
                if let Some(build) = parse_leading_int(&text[idx + 1..]) {
                    self.lavc_build = build;
                }
            }
        }
        if text.starts_with("FFmpeg v") {
            if let Some(build) = text.rsplit("build: ").next().and_then(parse_leading_int) {
                self.lavc_build = build;
            }
        }

        if let Some(rest) = text.strip_prefix("Lavc") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() >= 3 {
                let ver = parse_leading_int(parts[0]).unwrap_or(0);
                let ver2 = parse_leading_int(parts[1]).unwrap_or(0);
                let ver3 = parse_leading_int(parts[2]).unwrap_or(0);
                self.lavc_build = ((ver & 0xFF) << 16) + ((ver2 & 0xFF) << 8) + (ver3 & 0xFF);
            }
        }
        if text == "ffmpeg" {
            self.lavc_build = 4600;
        }

        if let Some(rest) = text.strip_prefix("XviD") {
            if let Some(build) = parse_leading_int(rest) {
                self.xvid_build = build;
            }
        }
    }

    /// `decode_new_pred`.
    fn decode_new_pred(&mut self, gb: &mut Gd) {
        let len = (self.time_increment_bits + 3).min(15);
        gb.get_bits(len);
        if gb.get_bits1() != 0 {
            gb.get_bits(len);
        }
        check_marker(gb);
    }

    /// `decode_vop_header`. Returns 0, FRAME_SKIPPED or a negative error.
    fn decode_vop_header(&mut self, gb: &mut Gd) -> i32 {
        self.mcsel = 0;
        self.pict_type = gb.get_bits(2) as i32 + AV_PICTURE_TYPE_I;
        if self.pict_type == AV_PICTURE_TYPE_B && self.low_delay && self.vol_control_parameters == 0
        {
            self.low_delay = false;
        }

        self.partitioned_frame = self.data_partitioning && self.pict_type != AV_PICTURE_TYPE_B;
        if self.partitioned_frame && self.rvlc {
            // reversible VLC (RVLC) is not supported
            return AVERROR_PATCHWELCOME;
        }

        let mut time_incr = 0i32;
        while gb.get_bits1() != 0 {
            time_incr += 1;
        }

        check_marker(gb);

        if self.time_increment_bits == 0 || (gb.show_bits(self.time_increment_bits + 1) & 1) == 0 {
            self.time_increment_bits = 1;
            while self.time_increment_bits < 16 {
                let found = if self.pict_type == AV_PICTURE_TYPE_P
                    || (self.pict_type == AV_PICTURE_TYPE_S && self.vol_sprite_usage == GMC_SPRITE)
                {
                    (gb.show_bits(self.time_increment_bits + 6) & 0x37) == 0x30
                } else {
                    (gb.show_bits(self.time_increment_bits + 5) & 0x1F) == 0x18
                };
                if found {
                    break;
                }
                self.time_increment_bits += 1;
            }
        }

        let time_increment = gb.get_bits(self.time_increment_bits) as i64;

        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last_time_base = self.time_base;
            self.time_base = self.time_base.wrapping_add(time_incr);
            self.time = self.time_base as i64 * self.frame_rate_num as i64 + time_increment;
            self.pp_time = (self.time - self.last_non_b_time) as u16;
            self.last_non_b_time = self.time;
        } else {
            self.time = (self.last_time_base as i64 + time_incr as i64)
                * self.frame_rate_num as i64
                + time_increment;
            self.pb_time = self
                .pp_time
                .wrapping_sub((self.last_non_b_time - self.time) as u16);
            if self.pp_time <= self.pb_time
                || (self.pp_time as i32) <= (self.pp_time as i32 - self.pb_time as i32)
                || self.pp_time == 0
            {
                return FRAME_SKIPPED;
            }
            self.init_direct_mv();

            if self.t_frame == 0 {
                self.t_frame = self.pb_time as i32;
            }
            if self.t_frame == 0 {
                self.t_frame = 1;
            }
            self.pp_field_time = ((rounded_div(self.last_non_b_time, self.t_frame as i64)
                - rounded_div(
                    self.last_non_b_time - self.pp_time as i64,
                    self.t_frame as i64,
                ))
                * 2) as u16;
            self.pb_field_time = ((rounded_div(self.time, self.t_frame as i64)
                - rounded_div(
                    self.last_non_b_time - self.pp_time as i64,
                    self.t_frame as i64,
                ))
                * 2) as u16;
            if self.pp_field_time <= self.pb_field_time || self.pb_field_time <= 1 {
                self.pb_field_time = 2;
                self.pp_field_time = 4;
                if !self.progressive_sequence {
                    return FRAME_SKIPPED;
                }
            }
        }

        check_marker(gb);

        if gb.get_bits1() != 1 {
            self.skipped_last_frame = true;
            return FRAME_SKIPPED;
        }
        if self.new_pred != 0 {
            self.decode_new_pred(gb);
        }

        if self.shape != BIN_ONLY_SHAPE
            && (self.pict_type == AV_PICTURE_TYPE_P
                || (self.pict_type == AV_PICTURE_TYPE_S && self.vol_sprite_usage == GMC_SPRITE))
        {
            self.no_rounding = gb.get_bits1() as i32;
        } else {
            self.no_rounding = 0;
        }

        if self.shape != RECT_SHAPE {
            // declined earlier in the VOL header
            return AVERROR_PATCHWELCOME;
        }

        if self.shape != BIN_ONLY_SHAPE {
            gb.skip_bits_long(self.cplx_estimation_trash_i as i64);
            if self.pict_type != AV_PICTURE_TYPE_I {
                gb.skip_bits_long(self.cplx_estimation_trash_p as i64);
            }
            if self.pict_type == AV_PICTURE_TYPE_B {
                gb.skip_bits_long(self.cplx_estimation_trash_b as i64);
            }

            if gb.get_bits_left() < 3 {
                return AVERROR_INVALIDDATA;
            }
            self.intra_dc_threshold = DC_THRESHOLD[gb.get_bits(3) as usize] as i32;
            if !self.progressive_sequence {
                self.top_field_first = gb.get_bits1() as i32;
                self.alternate_scan = gb.get_bits1() as i32;
            } else {
                self.alternate_scan = 0;
            }
        }

        if self.alternate_scan != 0 {
            self.intra_scantable = ALTERNATE_VERTICAL_SCAN;
            self.scan_h = ALTERNATE_VERTICAL_SCAN;
        } else {
            self.intra_scantable = ZIGZAG.map(|v| v as u8);
            self.scan_h = ALTERNATE_HORIZONTAL_SCAN;
        }
        self.scan_v = ALTERNATE_VERTICAL_SCAN;
        let mut end = -1i32;
        for i in 0..64 {
            end = end.max(self.intra_scantable[i] as i32);
            self.intra_raster_end[i] = end as u8;
        }

        if self.pict_type == AV_PICTURE_TYPE_S {
            // GMC / sprites are not supported.
            return AVERROR_PATCHWELCOME;
        }

        if !self.progressive_sequence {
            // interlaced: declined
            return AVERROR_PATCHWELCOME;
        }
        if self.quarter_sample {
            // 1/4-pel MC: declined
            return AVERROR_PATCHWELCOME;
        }

        let mut f_code = 1;
        let mut b_code = 1;
        if self.shape != BIN_ONLY_SHAPE {
            self.qscale = gb.get_bits(self.quant_precision) as i32;
            self.chroma_qscale = self.qscale;
            if self.qscale == 0 {
                return AVERROR_INVALIDDATA;
            }

            if self.pict_type != AV_PICTURE_TYPE_I {
                f_code = gb.get_bits(3) as i32;
                if f_code == 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
            if self.pict_type == AV_PICTURE_TYPE_B {
                b_code = gb.get_bits(3) as i32;
                if b_code == 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
            self.f_code = f_code;
            self.b_code = b_code;

            if self.scalability == 0 {
                // shape != RECT was declined
            } else if self.enhancement_type != 0 {
                let load_backward_shape = gb.get_bits1();
                let _ = load_backward_shape;
                gb.skip_bits(2); // ref_select_code
            } else {
                gb.skip_bits(2); // ref_select_code
            }
        }

        if self.vo_type == 0
            && self.vol_control_parameters == 0
            && self.divx_version == -1
            && self.picture_number == 0
        {
            self.low_delay = true;
        }

        self.picture_number += 1;
        0
    }

    /// `ff_mpeg4_parse_picture_header(ctx, gb, header, parse_only)`
    /// (parse_only is only used by the parser, which is not ported).
    fn parse_picture_header(&mut self, gb: &mut Gd, header: bool) -> i32 {
        gb.align_get_bits();

        if self.width != 0 && self.height != 0 {
            // dimensions may change with each VOL
        }

        let mut vol = 0;
        let mut startcode: u32 = 0xff;
        loop {
            if gb.get_bits_count() >= gb.size_in_bits {
                if header && gb.get_bits_count() == gb.size_in_bits {
                    return 0;
                }
                return AVERROR_INVALIDDATA;
            }
            let v = gb.get_bits(8);
            startcode = ((startcode << 8) | v) & 0xffff_ffff;

            if (startcode & 0xFFFF_FF00) != 0x100 {
                continue;
            }

            if (0x120..=0x12F).contains(&startcode) {
                if vol != 0 {
                    continue;
                }
                vol += 1;
                let ret = self.decode_vol_header(gb);
                if ret < 0 {
                    return ret;
                }
            } else if startcode == USER_DATA_STARTCODE {
                self.decode_user_data(gb);
            } else if startcode == GOP_STARTCODE {
                let _ = self.decode_gop_header(gb);
            } else if startcode == VOS_STARTCODE {
                let (profile, level) = self.decode_profile_level(gb);
                if profile == 14 && level > 0 && level < 9 {
                    // MPEG-4 Simple Studio profile
                    return AVERROR_PATCHWELCOME;
                }
            } else if startcode == VISUAL_OBJ_STARTCODE {
                self.decode_visual_object(gb);
            } else if startcode == VOP_STARTCODE {
                break;
            }

            gb.align_get_bits();
            startcode = 0xff;
        }

        self.decode_vop_header(gb)
    }
}

// ============================================================================
// Direct motion vectors for B-frames (mpeg4video.c)
// ============================================================================

impl State {
    /// `ff_mpeg4_init_direct_mv`: tab_size = 64, tab_bias = 32.
    fn init_direct_mv(&mut self) {
        let tab_size = 64i64;
        let tab_bias = tab_size / 2;
        let pp = self.pp_time as i64;
        let pb = self.pb_time as i64;
        for i in 0..tab_size {
            self.direct_scale_mv[0][i as usize] = ((i - tab_bias) * pb / pp) as i16;
            self.direct_scale_mv[1][i as usize] = ((i - tab_bias) * (pb - pp) / pp) as i16;
        }
    }

    /// `ff_mpeg4_set_one_direct_mv(s, mx, my, i)`.
    fn set_one_direct_mv(&mut self, mx: i32, my: i32, i: usize) {
        let xy = self.block_index[i];
        let time_pp = self.pp_time as i64;
        let time_pb = self.pb_time as i64;
        let tab_size = 64i64;
        let tab_bias = tab_size / 2;

        let p_mx = {
            let np = self.next.as_ref().unwrap();
            np.motion[0]
                .get(xy.max(0) as usize)
                .copied()
                .unwrap_or([0, 0])[0] as i32
        };
        if ((p_mx + tab_bias as i32) as u32) < tab_size as u32 {
            self.mv[0][i][0] =
                self.direct_scale_mv[0][(p_mx + tab_bias as i32) as usize] as i32 + mx;
            self.mv[1][i][0] = if mx != 0 {
                self.mv[0][i][0] - p_mx
            } else {
                self.direct_scale_mv[1][(p_mx + tab_bias as i32) as usize] as i32
            };
        } else {
            self.mv[0][i][0] = (p_mx as i64 * time_pb / time_pp) as i32 + mx;
            self.mv[1][i][0] = if mx != 0 {
                self.mv[0][i][0] - p_mx
            } else {
                (p_mx as i64 * (time_pb - time_pp) / time_pp) as i32
            };
        }
        let p_my = {
            let np = self.next.as_ref().unwrap();
            np.motion[0]
                .get(xy.max(0) as usize)
                .copied()
                .unwrap_or([0, 0])[1] as i32
        };
        if ((p_my + tab_bias as i32) as u32) < tab_size as u32 {
            self.mv[0][i][1] =
                self.direct_scale_mv[0][(p_my + tab_bias as i32) as usize] as i32 + my;
            self.mv[1][i][1] = if my != 0 {
                self.mv[0][i][1] - p_my
            } else {
                self.direct_scale_mv[1][(p_my + tab_bias as i32) as usize] as i32
            };
        } else {
            self.mv[0][i][1] = (p_my as i64 * time_pb / time_pp) as i32 + my;
            self.mv[1][i][1] = if my != 0 {
                self.mv[0][i][1] - p_my
            } else {
                (p_my as i64 * (time_pb - time_pp) / time_pp) as i32
            };
        }
    }

    /// `ff_mpeg4_set_direct_mv(s, mx, my)`: returns the mb_type bits to OR.
    fn set_direct_mv(&mut self, mx: i32, my: i32) -> i32 {
        let mb_index = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let colocated_mb_type = self
            .next
            .as_ref()
            .unwrap()
            .mb_type
            .get(mb_index)
            .copied()
            .unwrap_or(0);

        if (colocated_mb_type & MB_TYPE_8X8) != 0 {
            self.mv_type = MV_TYPE_8X8;
            for i in 0..4 {
                self.set_one_direct_mv(mx, my, i);
            }
            MB_TYPE_DIRECT2 | MB_TYPE_8X8 | MB_TYPE_BIDIR_MV
        } else if (colocated_mb_type & MB_TYPE_16X8) != 0 {
            // interlaced direct mode: declined with interlaced streams
            MB_TYPE_DIRECT2 | MB_TYPE_16X8 | MB_TYPE_BIDIR_MV | MB_TYPE_INTERLACED
        } else {
            self.set_one_direct_mv(mx, my, 0);
            for i in 1..4 {
                self.mv[0][i] = self.mv[0][0];
                self.mv[1][i] = self.mv[1][0];
            }
            self.mv_type = MV_TYPE_16X16;
            MB_TYPE_DIRECT2 | MB_TYPE_16X16 | MB_TYPE_BIDIR_MV
        }
    }
}

// ============================================================================
// DC / AC prediction (mpeg4videodec.c)
// ============================================================================

impl State {
    /// `mpeg4_pred_dc`.
    fn pred_dc(&mut self, n: usize) -> (i32, i32) {
        let wrap = self.block_wrap(n);
        let base = self.block_index[n];
        let dci = self.dc_index(base);
        let get = |v: &Vec<i16>, i: usize| v.get(i).copied().unwrap_or(0) as i32;
        let mut a = get(&self.dc_val, dci.wrapping_sub(1));
        let mut b = get(&self.dc_val, dci.wrapping_sub(1 + wrap as usize));
        let mut c = get(&self.dc_val, dci.wrapping_sub(wrap as usize));

        if self.first_slice_line && n != 3 {
            if n != 2 {
                b = 1024;
                c = 1024;
            }
            if n != 1 && self.mb_x == self.resync_mb_x {
                b = 1024;
                a = 1024;
            }
        }
        if self.mb_x == self.resync_mb_x && self.mb_y == self.resync_mb_y + 1 {
            if n == 0 || n == 4 || n == 5 {
                b = 1024;
            }
        }

        if (a - b).abs() < (b - c).abs() {
            (c, 1) // top
        } else {
            (a, 0) // left
        }
    }

    /// `mpeg4_get_level_dc`.
    fn get_level_dc(&mut self, n: usize, pred: i32, mut level: i32) -> i32 {
        let scale = if n < 4 {
            self.y_dc_scale
        } else {
            self.c_dc_scale
        };
        let pred = (pred + (scale >> 1)) / scale;
        level += pred;
        let ret = level;
        level *= scale;
        if (level & !2047) != 0 {
            if level < 0 {
                level = 0;
            } else {
                level = 2047;
            }
        }
        let idx = self.dc_index(self.block_index[n]);
        if idx < self.dc_val.len() {
            self.dc_val[idx] = level as i16;
        }
        ret
    }

    /// `mpeg4_decode_dc`.
    fn decode_dc(&mut self, gb: &mut Gd, n: usize) -> (i32, i32) {
        let code = if n < 4 {
            tables().dc_lum.get_vlc2(gb)
        } else {
            tables().dc_chrom.get_vlc2(gb)
        };
        if code < 0 {
            return (AVERROR_INVALIDDATA, 0);
        }
        let level;
        if code == 0 {
            level = 0;
        } else {
            level = gb.get_xbits(code);
            if code > 8 && gb.get_bits1() == 0 {
                // missing marker bit: tolerated (AV_EF_BITSTREAM off)
            }
        }
        let (pred, dir) = self.pred_dc(n);
        (self.get_level_dc(n, pred, level), dir)
    }

    /// `ff_mpeg4_pred_ac`.
    fn pred_ac(&mut self, block: &mut [i16; 64], n: usize, dir: i32) {
        let qscale_table_xy = {
            let xy = if dir == 0 {
                self.mb_x - 1 + self.mb_y * self.mb_stride
            } else {
                self.mb_x + self.mb_y * self.mb_stride - self.mb_stride
            };
            if xy < 0 {
                0
            } else {
                self.cur
                    .as_ref()
                    .and_then(|p| p.qscale.get(xy as usize).copied())
                    .unwrap_or(0) as i32
            }
        };
        let base = self.dc_index(self.block_index[n]);
        if self.ac_pred != 0 {
            if dir == 0 {
                // left prediction (one [16] entry back)
                let idx = base.saturating_sub(1);
                let av = self.ac_val.get(idx).copied().unwrap_or([0; 16]);
                if self.mb_x == 0 || self.qscale == qscale_table_xy || n == 1 || n == 3 {
                    for i in 1..8 {
                        block[i << 3] = block[i << 3].wrapping_add(av[i]);
                    }
                } else {
                    for i in 1..8 {
                        block[i << 3] = block[i << 3].wrapping_add(rounded_div(
                            av[i] as i64 * qscale_table_xy as i64,
                            self.qscale as i64,
                        )
                            as i16);
                    }
                }
            } else {
                // top prediction (block_wrap[n] entries back)
                let idx = base.saturating_sub(self.block_wrap(n) as usize);
                let av = self.ac_val.get(idx).copied().unwrap_or([0; 16]);
                if self.mb_y == 0 || self.qscale == qscale_table_xy || n == 2 || n == 3 {
                    for i in 1..8 {
                        block[i] = block[i].wrapping_add(av[i + 8]);
                    }
                } else {
                    for i in 1..8 {
                        block[i] = block[i].wrapping_add(rounded_div(
                            av[i + 8] as i64 * qscale_table_xy as i64,
                            self.qscale as i64,
                        ) as i16);
                    }
                }
            }
        }
        // left copy
        let mut ac = self.ac_val.get(base).copied().unwrap_or([0; 16]);
        for i in 1..8 {
            ac[i] = block[i << 3];
        }
        // top copy
        for i in 1..8 {
            ac[8 + i] = block[i];
        }
        if base < self.ac_val.len() {
            self.ac_val[base] = ac;
        }
    }

    // `mpeg4_pred_dc` is `pred_dc` above; `ff_mpeg4_pred_ac` is `pred_ac`.
}

// ============================================================================
// Block decode (mpeg4_decode_block)
// ============================================================================

impl State {
    /// `mpeg4_decode_block(ctx, block, n, coded, intra, use_intra_dc_vlc, rvlc)`.
    fn decode_block(
        &mut self,
        gb: &mut Gd,
        n: usize,
        coded: bool,
        intra: bool,
        use_intra_dc_vlc: bool,
    ) -> i32 {
        let mut block = self.block[n];
        let mut i: i32;
        let mut dc_pred_dir = 0i32;
        let mut pred = 0i32;

        if intra {
            if use_intra_dc_vlc {
                if self.partitioned_frame {
                    // DC was decoded in partition A; recover the scaled value.
                    let dci = self.dc_index(self.block_index[n]);
                    let mut level = self.dc_val.get(dci).copied().unwrap_or(0) as i32;
                    if n < 4 {
                        level = (level + (self.y_dc_scale >> 1)) / self.y_dc_scale;
                    } else {
                        level = (level + (self.c_dc_scale >> 1)) / self.c_dc_scale;
                    }
                    let mb_xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
                    let pd = self.pred_dir_table.get(mb_xy).copied().unwrap_or(0) as i32;
                    dc_pred_dir = (pd << n) & 32;
                    block[0] = level as i16;
                    i = 0;
                } else {
                    let (level, dir) = self.decode_dc(gb, n);
                    dc_pred_dir = dir;
                    if level < 0 {
                        return level;
                    }
                    block[0] = level as i16;
                    i = 0;
                }
            } else {
                i = -1;
                let (p, dir) = self.pred_dc(n);
                pred = p;
                dc_pred_dir = dir;
            }
            if !coded {
                // not_coded
                if !use_intra_dc_vlc {
                    block[0] = self.get_level_dc(n, pred, block[0] as i32) as i16;
                    i -= i >> 31;
                }
                self.pred_ac(&mut block, n, dc_pred_dir);
                if self.ac_pred != 0 {
                    i = 63;
                }
                self.block[n] = block;
                self.block_last_index[n] = i;
                return 0;
            }
        } else {
            i = -1;
            if !coded {
                self.block_last_index[n] = i;
                return 0;
            }
        }

        let t = tables();
        let rl: &RlTable;
        let rl_vlc: &RlVlc;
        let qmul: i32;
        let qadd: i32;
        let scan_table: [u8; 64];
        if intra {
            rl = &t.rl_intra;
            rl_vlc = &t.rl_intra_vlc;
            scan_table = if self.ac_pred != 0 {
                if dc_pred_dir == 0 {
                    self.scan_v
                } else {
                    self.scan_h
                }
            } else {
                self.intra_scantable
            };
            qmul = 1;
            qadd = 0;
        } else {
            rl = &t.rl_inter;
            scan_table = self.intra_scantable;
            if self.mpeg_quant {
                qmul = 1;
                qadd = 0;
                rl_vlc = &t.rl_inter_vlc[0];
            } else {
                qmul = self.qscale << 1;
                qadd = (self.qscale - 1) | 1;
                rl_vlc = &t.rl_inter_vlc[(self.qscale as usize).min(31)];
            }
        }

        loop {
            let (mut level, mut run) = rl_vlc.get(gb, false);
            if level == 0 {
                // escape
                let cache = gb.show_bits(2);
                if (cache & 2) != 0 {
                    if (cache & 1) != 0 {
                        // third escape
                        gb.skip_bits(2);
                        let last = gb.get_bits1() as i32;
                        run = gb.get_bits(6) as i32;
                        if gb.get_bits1() == 0 {
                            // 1. marker bit missing in 3. esc
                            return AVERROR_INVALIDDATA;
                        }
                        let mut lv = gb.get_sbits(12);
                        if gb.get_bits1() == 0 {
                            // 2. marker bit missing in 3. esc
                            return AVERROR_INVALIDDATA;
                        }
                        if lv > 0 {
                            lv = lv * qmul + qadd;
                        } else {
                            lv = lv * qmul - qadd;
                        }
                        if ((lv + 2048) as u32) > 4095 {
                            lv = if lv < 0 { -2048 } else { 2047 };
                        }
                        level = lv;
                        i += run + 1;
                        if last != 0 {
                            i += 192;
                        }
                    } else {
                        // second escape
                        gb.skip_bits(2);
                        let (l2, r2) = rl_vlc.get(gb, false);
                        i += r2 + self.rl_max_run(rl, r2, l2, qmul) + 1;
                        let sign = gb.show_sbits(1);
                        level = (l2 ^ sign) - sign;
                        gb.skip_bits(1);
                    }
                } else {
                    // first escape
                    gb.skip_bits(1);
                    let (l2, r2) = rl_vlc.get(gb, false);
                    i += r2;
                    let ml = self.rl_max_level(rl, r2);
                    level = l2 + ml * qmul;
                    let sign = gb.show_sbits(1);
                    level = (level ^ sign) - sign;
                    gb.skip_bits(1);
                }
            } else {
                i += run;
                let sign = gb.show_sbits(1);
                level = (level ^ sign) - sign;
                gb.skip_bits(1);
            }

            if i > 62 {
                i -= 192;
                if (i & !63) != 0 {
                    return AVERROR_INVALIDDATA;
                }
                block[scan_table[i as usize] as usize] = level as i16;
                break;
            }
            block[scan_table[i as usize] as usize] = level as i16;
        }

        if intra {
            if !use_intra_dc_vlc {
                block[0] = self.get_level_dc(n, pred, block[0] as i32) as i16;
                i -= i >> 31;
            }
            self.pred_ac(&mut block, n, dc_pred_dir);
            if self.ac_pred != 0 {
                i = 63;
            }
        }
        self.block[n] = block;
        self.block_last_index[n] = i;
        0
    }

    #[inline]
    fn rl_max_run(&self, rl: &RlTable, run: i32, level: i32, qmul: i32) -> i32 {
        let last = (run >> 7) as usize;
        let lev = (level / qmul) as usize;
        let v = rl.max_run[last.min(1)][lev.min(64)];
        v as i32
    }

    #[inline]
    fn rl_max_level(&self, rl: &RlTable, run: i32) -> i32 {
        let last = (run >> 7) as usize;
        let r = ((run - 1) & 63) as usize;
        rl.max_level[last.min(1)][r] as i32
    }
}

// ============================================================================
// Macroblock decode (mpeg4_decode_mb)
// ============================================================================

impl State {
    /// `mpeg4_decode_mb`. Returns SLICE_OK / SLICE_END / SLICE_NOEND / error.
    fn decode_mb(&mut self, gb: &mut Gd) -> i32 {
        let t = tables();
        let xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        const QUANT_TAB: [i32; 4] = [-1, -2, 1, 2];
        let cbp: i32;

        if self.pict_type == AV_PICTURE_TYPE_P || self.pict_type == AV_PICTURE_TYPE_S {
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
                    self.mcsel = 0;
                    self.mv[0][0] = [0, 0];
                    self.cur.as_mut().unwrap().mb_type[xy] =
                        MB_TYPE_SKIP | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                    self.cur.as_mut().unwrap().mbskip[xy] = 1;
                    self.mb_skipped = true;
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

            let dquant = cbpc & 8;
            self.mb_intra = (cbpc & 4) != 0;
            if self.mb_intra {
                return self.decode_mb_intra(gb, cbpc, dquant, xy);
            }
            self.block[..6].iter_mut().for_each(|b| b.fill(0));

            self.mcsel = 0;
            let mut cbpy = t.cbpy.get_vlc2(gb);
            cbpy ^= 0x0F;
            if cbpy < 0 {
                return SLICE_ERROR;
            }
            cbp = (cbpc & 3) | (cbpy << 2);
            if dquant != 0 {
                self.set_qscale(self.qscale + QUANT_TAB[gb.get_bits(2) as usize]);
            }

            self.mv_dir = MV_DIR_FORWARD;
            if (cbpc & 16) == 0 {
                self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                self.mv_type = MV_TYPE_16X16;
                let (pred_x, pred_y, _) = self.pred_motion(0, 0);
                let mx = self.decode_motion(gb, pred_x, self.f_code);
                if mx >= 0xffff {
                    return SLICE_ERROR;
                }
                let my = self.decode_motion(gb, pred_y, self.f_code);
                if my >= 0xffff {
                    return SLICE_ERROR;
                }
                self.mv[0][0][0] = mx;
                self.mv[0][0][1] = my;
            } else {
                self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_8X8 | MB_TYPE_FORWARD_MV;
                self.mv_type = MV_TYPE_8X8;
                for i in 0..4 {
                    let (pred_x, pred_y, mot_val) = self.pred_motion(i, 0);
                    let mx = self.decode_motion(gb, pred_x, self.f_code);
                    if mx >= 0xffff {
                        return SLICE_ERROR;
                    }
                    let my = self.decode_motion(gb, pred_y, self.f_code);
                    if my >= 0xffff {
                        return SLICE_ERROR;
                    }
                    self.mv[0][i][0] = mx;
                    self.mv[0][i][1] = my;
                    let cur = self.cur.as_mut().unwrap();
                    if mot_val < cur.motion[0].len() {
                        cur.motion[0][mot_val] = [mx as i16, my as i16];
                    }
                }
            }
        } else if self.pict_type == AV_PICTURE_TYPE_B {
            self.mb_intra = false;
            self.mcsel = 0;

            if self.mb_x == 0 {
                for i in 0..2 {
                    self.last_mv[i][0] = [0, 0];
                    self.last_mv[i][1] = [0, 0];
                }
            }

            self.mb_skipped = {
                let idx = (self.mb_y * self.mb_stride + self.mb_x) as usize;
                self.next
                    .as_ref()
                    .and_then(|p| p.mbskip.get(idx).copied())
                    .unwrap_or(0)
                    != 0
            };

            if self.mb_skipped {
                for i in 0..6 {
                    self.block_last_index[i] = -1;
                }
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;
                self.mv[0][0] = [0, 0];
                self.mv[1][0] = [0, 0];
                self.cur.as_mut().unwrap().mb_type[xy] =
                    MB_TYPE_SKIP | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                return self.end_of_mb(gb);
            }

            let mut mb_type;
            let modb1 = gb.get_bits1();
            if modb1 != 0 {
                mb_type = MB_TYPE_DIRECT2 | MB_TYPE_SKIP | MB_TYPE_BIDIR_MV;
                cbp = 0;
            } else {
                let modb2 = gb.get_bits1();
                mb_type = t.mb_type_b.get_vlc2(gb);
                if mb_type < 0 {
                    return SLICE_ERROR;
                }
                if modb2 != 0 {
                    cbp = 0;
                } else {
                    self.block[..6].iter_mut().for_each(|b| b.fill(0));
                    cbp = gb.get_bits(6) as i32;
                }

                if (mb_type & MB_TYPE_DIRECT2) == 0 && cbp != 0 && gb.get_bits1() != 0 {
                    self.set_qscale(self.qscale + gb.get_bits1() as i32 * 4 - 2);
                }

                self.mv_dir = 0;
                if (mb_type & (MB_TYPE_DIRECT2 | MB_TYPE_16X8)) == 0 {
                    self.mv_type = MV_TYPE_16X16;

                    if (mb_type & MB_TYPE_FORWARD_MV) != 0 {
                        self.mv_dir = MV_DIR_FORWARD;
                        let mx = self.decode_motion(gb, self.last_mv[0][0][0], self.f_code);
                        let my = self.decode_motion(gb, self.last_mv[0][0][1], self.f_code);
                        if mx >= 0xffff || my >= 0xffff {
                            return SLICE_ERROR;
                        }
                        self.last_mv[0][1] = [mx, my];
                        self.last_mv[0][0] = [mx, my];
                        self.mv[0][0] = [mx, my];
                    }

                    if (mb_type & MB_TYPE_BACKWARD_MV) != 0 {
                        self.mv_dir |= MV_DIR_BACKWARD;
                        let mx = self.decode_motion(gb, self.last_mv[1][0][0], self.b_code);
                        let my = self.decode_motion(gb, self.last_mv[1][0][1], self.b_code);
                        if mx >= 0xffff || my >= 0xffff {
                            return SLICE_ERROR;
                        }
                        self.last_mv[1][1] = [mx, my];
                        self.last_mv[1][0] = [mx, my];
                        self.mv[1][0] = [mx, my];
                    }
                } else if (mb_type & MB_TYPE_DIRECT2) == 0 {
                    // field motion: declined with interlaced streams
                    return AVERROR_PATCHWELCOME;
                }
            }

            if (mb_type & MB_TYPE_DIRECT2) != 0 {
                let (mx, my) = if (mb_type & MB_TYPE_SKIP) != 0 {
                    (0, 0)
                } else {
                    let mx = self.decode_motion(gb, 0, 1);
                    let my = self.decode_motion(gb, 0, 1);
                    (mx, my)
                };
                self.mv_dir = MV_DIR_FORWARD | MV_DIR_BACKWARD | MV_DIR_DIRECT;
                mb_type |= self.set_direct_mv(mx, my);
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
            let dquant = cbpc & 4;
            self.mb_intra = true;
            return self.decode_mb_intra(gb, cbpc, dquant, xy);
        }

        let mut cbp = cbp;
        for i_block in 0..6 {
            let coded = (cbp & 32) != 0;
            if self.decode_block(gb, i_block, coded, false, false) < 0 {
                return SLICE_ERROR;
            }
            cbp += cbp;
        }
        self.end_of_mb(gb)
    }

    /// The `intra:` label of `mpeg4_decode_mb`.
    fn decode_mb_intra(&mut self, gb: &mut Gd, cbpc: i32, dquant: i32, xy: usize) -> i32 {
        let t = tables();
        self.ac_pred = gb.get_bits1() as i32;
        self.cur.as_mut().unwrap().mb_type[xy] = if self.ac_pred != 0 {
            MB_TYPE_INTRA | MB_TYPE_ACPRED
        } else {
            MB_TYPE_INTRA
        };
        let cbpy = t.cbpy.get_vlc2(gb);
        if cbpy < 0 {
            return SLICE_ERROR;
        }
        let mut cbp = (cbpc & 3) | (cbpy << 2);

        let use_intra_dc_vlc = self.qscale < self.intra_dc_threshold;

        if dquant != 0 {
            const QUANT_TAB: [i32; 4] = [-1, -2, 1, 2];
            self.set_qscale(self.qscale + QUANT_TAB[gb.get_bits(2) as usize]);
        }

        self.block[..6].iter_mut().for_each(|b| b.fill(0));
        for i in 0..6 {
            let coded = (cbp & 32) != 0;
            if self.decode_block(gb, i, coded, true, use_intra_dc_vlc) < 0 {
                return SLICE_ERROR;
            }
            cbp += cbp;
        }
        self.end_of_mb(gb)
    }

    /// `end:` label of `mpeg4_decode_mb` (resync detection).
    fn end_of_mb(&mut self, gb: &mut Gd) -> i32 {
        let next = self.mpeg4_is_resync(gb);
        if next != 0 {
            let mb_pos = self.mb_x + self.mb_y * self.mb_width + 1;
            if mb_pos >= next {
                return SLICE_END;
            }
            if self.pict_type == AV_PICTURE_TYPE_B {
                let delta = if self.mb_x + 1 == self.mb_width { 2 } else { 1 };
                let idx = (self.mb_x + self.mb_y * self.mb_stride + delta) as usize;
                if self
                    .next
                    .as_ref()
                    .and_then(|p| p.mbskip.get(idx).copied())
                    .unwrap_or(0)
                    != 0
                {
                    return SLICE_OK;
                }
            }
            return SLICE_END;
        }
        SLICE_OK
    }

    /// `mpeg4_is_resync`.
    fn mpeg4_is_resync(&self, gb: &mut Gd) -> i32 {
        let mut bits_count = gb.get_bits_count() as i32;
        let mut v = gb.show_bits(16) as i32;

        while v <= 0xFF {
            if self.pict_type == AV_PICTURE_TYPE_B || (v >> (8 - self.pict_type) != 1) {
                break;
            }
            gb.skip_bits(8 + self.pict_type);
            bits_count += 8 + self.pict_type;
            v = gb.show_bits(16) as i32;
        }

        if bits_count + 8 >= gb.size_in_bits as i32 {
            v >>= 8;
            v |= 0x7F >> (7 - (bits_count & 7));
            if v == 0x7F {
                return self.mb_num;
            }
        } else {
            const MPEG4_RESYNC_PREFIX: [i32; 8] = [
                0x7F00, 0x7E00, 0x7C00, 0x7800, 0x7000, 0x6000, 0x4000, 0x0000,
            ];
            if v == MPEG4_RESYNC_PREFIX[(bits_count & 7) as usize] {
                let mb_num_bits = av_log2(self.mb_num as u32 - 1) + 1;
                let mut g2 = gb.clone();
                g2.skip_bits(1);
                g2.align_get_bits();
                let mut len = 0;
                while len < 32 {
                    if g2.get_bits1() != 0 {
                        break;
                    }
                    len += 1;
                }
                let mut mb_num = g2.get_bits(mb_num_bits) as i32;
                if mb_num == 0 || mb_num > self.mb_num || g2.get_bits_count() + 6 > g2.size_in_bits
                {
                    mb_num = -1;
                }
                if len >= mpeg4_video_packet_prefix_length(self.pict_type, self.f_code, self.b_code)
                {
                    return mb_num;
                }
            }
        }
        0
    }
}

/// `ff_mpeg4_get_video_packet_prefix_length`.
fn mpeg4_video_packet_prefix_length(pict_type: i32, f_code: i32, b_code: i32) -> i32 {
    match pict_type {
        AV_PICTURE_TYPE_I => 16,
        AV_PICTURE_TYPE_P | AV_PICTURE_TYPE_S => f_code + 15,
        AV_PICTURE_TYPE_B => f_code.max(b_code).max(2) + 15,
        _ => -1,
    }
}

// ============================================================================
// Data partitioning (mpeg4_decode_partition_a/b, mpeg4_decode_partitioned_mb)
// ============================================================================

impl State {
    /// `ff_mpeg4_pred_ac` is `pred_ac`; `mpeg4_decode_dc` is `decode_dc`.
    fn decode_partition_a(&mut self, gb: &mut Gd) -> i32 {
        const QUANT_TAB: [i32; 4] = [-1, -2, 1, 2];
        let t = tables();
        let mut mb_num = 0;

        self.first_slice_line = true;
        while self.mb_y < self.mb_height {
            self.init_block_index();
            while self.mb_x < self.mb_width {
                let xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
                mb_num += 1;
                self.update_block_index();
                if self.mb_x == self.resync_mb_x && self.mb_y == self.resync_mb_y + 1 {
                    self.first_slice_line = false;
                }

                if self.pict_type == AV_PICTURE_TYPE_I {
                    let mut cbpc;
                    loop {
                        if gb.show_bits(19) == DC_MARKER {
                            return mb_num - 1;
                        }
                        cbpc = t.intra_mcbpc.get_vlc2(gb);
                        if cbpc < 0 {
                            return AVERROR_INVALIDDATA;
                        }
                        if cbpc != 8 {
                            break;
                        }
                    }
                    self.cbp_table[xy] = (cbpc & 3) as u8;
                    self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_INTRA;
                    self.mb_intra = true;

                    if (cbpc & 4) != 0 {
                        self.set_qscale(self.qscale + QUANT_TAB[gb.get_bits(2) as usize]);
                    }
                    self.cur.as_mut().unwrap().qscale[xy] = self.qscale as i8;
                    self.mbintra_table[xy] = 1;
                    let mut dir = 0i32;
                    for i in 0..6 {
                        let (dc, dc_pred_dir) = self.decode_dc(gb, i);
                        if dc < 0 {
                            return dc;
                        }
                        dir <<= 1;
                        if dc_pred_dir != 0 {
                            dir |= 1;
                        }
                    }
                    self.pred_dir_table[xy] = dir as u8;
                } else {
                    // P / S type
                    let stride = self.b8_stride * 2;
                    let mut mx;
                    let mut my;
                    loop {
                        let bits = gb.show_bits(17);
                        if bits == MOTION_MARKER {
                            return mb_num - 1;
                        }
                        gb.skip_bits1();
                        if (bits & 0x10000) != 0 {
                            // skip mb
                            self.cur.as_mut().unwrap().mb_type[xy] =
                                MB_TYPE_SKIP | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                            mx = 0;
                            my = 0;
                            let mot = self.block_index[0];
                            {
                                let cur = self.cur.as_mut().unwrap();
                                let m = &mut cur.motion[0];
                                for i in [mot, mot + 2, mot + stride, mot + 2 + stride] {
                                    if i >= 0 && (i as usize) < m.len() {
                                        m[i as usize][0] = mx as i16;
                                    }
                                }
                                for i in [mot + 1, mot + 3, mot + 1 + stride, mot + 3 + stride] {
                                    if i >= 0 && (i as usize) < m.len() {
                                        m[i as usize][1] = my as i16;
                                    }
                                }
                            }
                            if self.mbintra_table[xy] != 0 {
                                self.mbintra_table[xy] = 0;
                                self.clean_intra_table_entries();
                            }
                            break;
                        }
                        let cbpc = t.inter_mcbpc.get_vlc2(gb);
                        if cbpc < 0 {
                            return AVERROR_INVALIDDATA;
                        }
                        if cbpc == 20 {
                            continue;
                        }
                        self.cbp_table[xy] = (cbpc & (8 + 3)) as u8;
                        self.mb_intra = (cbpc & 4) != 0;
                        if self.mb_intra {
                            self.cur.as_mut().unwrap().mb_type[xy] = MB_TYPE_INTRA;
                            self.mbintra_table[xy] = 1;
                            let mot = self.block_index[0];
                            let cur = self.cur.as_mut().unwrap();
                            for i in [mot, mot + 2, mot + stride, mot + 2 + stride] {
                                if i >= 0 && (i as usize) < cur.motion[0].len() {
                                    cur.motion[0][i as usize][0] = 0;
                                }
                            }
                            for i in [mot + 1, mot + 3, mot + 1 + stride, mot + 3 + stride] {
                                if i >= 0 && (i as usize) < cur.motion[0].len() {
                                    cur.motion[0][i as usize][1] = 0;
                                }
                            }
                        } else {
                            if self.mbintra_table[xy] != 0 {
                                self.mbintra_table[xy] = 0;
                                self.clean_intra_table_entries();
                            }
                            self.mcsel = 0;
                            if (cbpc & 16) == 0 {
                                let (pred_x, pred_y, _) = self.pred_motion(0, 0);
                                mx = self.decode_motion(gb, pred_x, self.f_code);
                                if mx >= 0xffff {
                                    return AVERROR_INVALIDDATA;
                                }
                                my = self.decode_motion(gb, pred_y, self.f_code);
                                if my >= 0xffff {
                                    return AVERROR_INVALIDDATA;
                                }
                                self.cur.as_mut().unwrap().mb_type[xy] =
                                    MB_TYPE_16X16 | MB_TYPE_FORWARD_MV;
                                let mot = self.block_index[0];
                                let cur = self.cur.as_mut().unwrap();
                                for i in [mot, mot + 2, mot + stride, mot + 2 + stride] {
                                    if i >= 0 && (i as usize) < cur.motion[0].len() {
                                        cur.motion[0][i as usize][0] = mx as i16;
                                    }
                                }
                                for i in [mot + 1, mot + 3, mot + 1 + stride, mot + 3 + stride] {
                                    if i >= 0 && (i as usize) < cur.motion[0].len() {
                                        cur.motion[0][i as usize][1] = my as i16;
                                    }
                                }
                            } else {
                                self.cur.as_mut().unwrap().mb_type[xy] =
                                    MB_TYPE_8X8 | MB_TYPE_FORWARD_MV;
                                for _i in 0..4 {
                                    let (pred_x, pred_y, mot_val) = self.pred_motion(_i, 0);
                                    mx = self.decode_motion(gb, pred_x, self.f_code);
                                    if mx >= 0xffff {
                                        return AVERROR_INVALIDDATA;
                                    }
                                    my = self.decode_motion(gb, pred_y, self.f_code);
                                    if my >= 0xffff {
                                        return AVERROR_INVALIDDATA;
                                    }
                                    let cur = self.cur.as_mut().unwrap();
                                    if mot_val < cur.motion[0].len() {
                                        cur.motion[0][mot_val] = [mx as i16, my as i16];
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
                self.mb_x += 1;
            }
            self.mb_x = 0;
            self.mb_y += 1;
        }
        mb_num
    }

    fn decode_partition_b(&mut self, gb: &mut Gd, mb_count: i32) -> i32 {
        const QUANT_TAB: [i32; 4] = [-1, -2, 1, 2];
        let t = tables();
        let mut mb_num = 0;

        self.mb_x = self.resync_mb_x;
        self.first_slice_line = true;
        self.mb_y = self.resync_mb_y;
        while mb_num < mb_count {
            self.init_block_index();
            while mb_num < mb_count && self.mb_x < self.mb_width {
                let xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
                mb_num += 1;
                self.update_block_index();
                if self.mb_x == self.resync_mb_x && self.mb_y == self.resync_mb_y + 1 {
                    self.first_slice_line = false;
                }

                if self.pict_type == AV_PICTURE_TYPE_I {
                    let ac_pred = gb.get_bits1() as i32;
                    let cbpy = t.cbpy.get_vlc2(gb);
                    if cbpy < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    self.cbp_table[xy] |= (cbpy << 2) as u8;
                    if ac_pred != 0 {
                        self.cur.as_mut().unwrap().mb_type[xy] |= MB_TYPE_ACPRED;
                    }
                } else {
                    let mb_type = self.cur.as_ref().unwrap().mb_type[xy];
                    if (mb_type & MB_TYPE_INTRA) != 0 {
                        let ac_pred = gb.get_bits1() as i32;
                        let cbpy = t.cbpy.get_vlc2(gb);
                        if cbpy < 0 {
                            return AVERROR_INVALIDDATA;
                        }
                        if (self.cbp_table[xy] & 8) != 0 {
                            self.set_qscale(self.qscale + QUANT_TAB[gb.get_bits(2) as usize]);
                        }
                        let qs = self.qscale;
                        self.cur.as_mut().unwrap().qscale[xy] = qs as i8;
                        let mut dir = 0i32;
                        for i in 0..6 {
                            let (dc, dc_pred_dir) = self.decode_dc(gb, i);
                            if dc < 0 {
                                return dc;
                            }
                            dir <<= 1;
                            if dc_pred_dir != 0 {
                                dir |= 1;
                            }
                        }
                        self.cbp_table[xy] &= 3;
                        self.cbp_table[xy] |= (cbpy << 2) as u8;
                        if ac_pred != 0 {
                            self.cur.as_mut().unwrap().mb_type[xy] |= MB_TYPE_ACPRED;
                        }
                        self.pred_dir_table[xy] = dir as u8;
                    } else if (mb_type & MB_TYPE_SKIP) != 0 {
                        let qs = self.qscale;
                        self.cur.as_mut().unwrap().qscale[xy] = qs as i8;
                        self.cbp_table[xy] = 0;
                    } else {
                        let cbpy = t.cbpy.get_vlc2(gb);
                        if cbpy < 0 {
                            return AVERROR_INVALIDDATA;
                        }
                        if (self.cbp_table[xy] & 8) != 0 {
                            self.set_qscale(self.qscale + QUANT_TAB[gb.get_bits(2) as usize]);
                        }
                        let qs = self.qscale;
                        self.cur.as_mut().unwrap().qscale[xy] = qs as i8;
                        self.cbp_table[xy] &= 3;
                        self.cbp_table[xy] |= ((cbpy ^ 0xf) << 2) as u8;
                    }
                }
                self.mb_x += 1;
            }
            if mb_num >= mb_count {
                return 0;
            }
            self.mb_x = 0;
            self.mb_y += 1;
        }
        0
    }

    /// `ff_mpeg4_decode_partitions`.
    fn decode_partitions(&mut self, gb: &mut Gd) -> i32 {
        let mb_num = self.decode_partition_a(gb);
        if mb_num <= 0 {
            return if mb_num != 0 {
                mb_num
            } else {
                AVERROR_INVALIDDATA
            };
        }
        if self.resync_mb_x + self.resync_mb_y * self.mb_width + mb_num > self.mb_num {
            return AVERROR_INVALIDDATA;
        }
        self.mb_num_left = mb_num;

        if self.pict_type == AV_PICTURE_TYPE_I {
            while gb.show_bits(9) == 1 {
                gb.skip_bits(9);
            }
            if gb.get_bits(19) != DC_MARKER {
                return AVERROR_INVALIDDATA;
            }
        } else {
            while gb.show_bits(10) == 1 {
                gb.skip_bits(10);
            }
            if gb.get_bits(17) != MOTION_MARKER {
                return AVERROR_INVALIDDATA;
            }
        }

        self.decode_partition_b(gb, mb_num)
    }

    /// `mpeg4_decode_partitioned_mb`.
    fn decode_partitioned_mb(&mut self, gb: &mut Gd) -> i32 {
        let xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let mb_type = self.cur.as_ref().unwrap().mb_type[xy];
        let mut cbp = self.cbp_table[xy] as i32;
        let use_intra_dc_vlc = self.qscale < self.intra_dc_threshold;

        let qs = self.cur.as_ref().unwrap().qscale[xy] as i32;
        if qs != self.qscale {
            self.set_qscale(qs);
        }

        if self.pict_type == AV_PICTURE_TYPE_P || self.pict_type == AV_PICTURE_TYPE_S {
            for i in 0..4 {
                let idx = self.block_index[i].max(0) as usize;
                let m = self
                    .cur
                    .as_ref()
                    .and_then(|p| p.motion[0].get(idx).copied())
                    .unwrap_or([0, 0]);
                self.mv[0][i][0] = m[0] as i32;
                self.mv[0][i][1] = m[1] as i32;
            }
            self.mb_intra = (mb_type & MB_TYPE_INTRA) != 0;

            if (mb_type & MB_TYPE_SKIP) != 0 {
                for i in 0..6 {
                    self.block_last_index[i] = -1;
                }
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;
                self.mcsel = 0;
                self.mb_skipped = true;
                self.cur.as_mut().unwrap().mbskip[xy] = 1;
            } else if self.mb_intra {
                self.ac_pred = if (mb_type & MB_TYPE_ACPRED) != 0 {
                    1
                } else {
                    0
                };
            } else {
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = if (mb_type & MB_TYPE_8X8) != 0 {
                    MV_TYPE_8X8
                } else {
                    MV_TYPE_16X16
                };
            }
        } else {
            // I-frame
            self.mb_intra = true;
            self.ac_pred = if (mb_type & MB_TYPE_ACPRED) != 0 {
                1
            } else {
                0
            };
        }

        if (mb_type & MB_TYPE_SKIP) == 0 {
            self.block[..6].iter_mut().for_each(|b| b.fill(0));
            for i in 0..6 {
                let coded = (cbp & 32) != 0;
                if self.decode_block(gb, i, coded, self.mb_intra, use_intra_dc_vlc) < 0 {
                    return AVERROR_INVALIDDATA;
                }
                cbp += cbp;
            }
        }

        // per-MB end of slice check
        self.mb_num_left -= 1;
        if self.mb_num_left <= 0 {
            if self.mpeg4_is_resync(gb) != 0 {
                SLICE_END
            } else {
                SLICE_NOEND
            }
        } else {
            if self.mpeg4_is_resync(gb) != 0 {
                let delta = if self.mb_x + 1 == self.mb_width { 2 } else { 1 };
                if self.cbp_table.get(xy + delta).copied().unwrap_or(0) != 0 {
                    return SLICE_END;
                }
            }
            SLICE_OK
        }
    }
}

// ============================================================================
// Dequantization + IDCT
// ============================================================================

impl State {
    /// `dct_unquantize_h263_intra_c`.
    fn unquant_h263_intra(&self, block: &mut [i16; 64], n: usize, qscale: i32) {
        let qmul = qscale << 1;
        block[0] = ((block[0] as i32)
            * if n < 4 {
                self.y_dc_scale
            } else {
                self.c_dc_scale
            }) as i16;
        let qadd = (qscale - 1) | 1;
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

    /// `dct_unquantize_mpeg2_intra_c` (q_scale_type == 0).
    fn unquant_mpeg2_intra(&self, block: &mut [i16; 64], n: usize, qscale: i32) {
        let qscale = qscale << 1;
        block[0] = ((block[0] as i32)
            * if n < 4 {
                self.y_dc_scale
            } else {
                self.c_dc_scale
            }) as i16;
        let idx = self.block_last_index[n];
        if idx < 0 {
            return;
        }
        let ncoeffs = self.intra_raster_end[idx.min(63) as usize] as i32;
        for i in 1..=ncoeffs {
            if i >= 64 {
                break;
            }
            let j = self.intra_scantable[i as usize] as usize;
            let level = block[j] as i32;
            if level != 0 {
                let qm = self.intra_matrix[j] as i32;
                let neg = level < 0;
                let mag = if neg { -level } else { level };
                let mut level = (mag * qscale * qm) >> 4;
                if neg {
                    level = -level;
                }
                block[j] = level as i16;
            }
        }
    }

    /// `dct_unquantize_mpeg2_inter_c` (q_scale_type == 0), including the
    /// bit-exactness `sum` parity fixup of the last coefficient.
    fn unquant_mpeg2_inter(&self, block: &mut [i16; 64], n: usize, qscale: i32) {
        let qscale = qscale << 1;
        let idx = self.block_last_index[n];
        if idx < 0 {
            return;
        }
        let ncoeffs = self.intra_raster_end[idx.min(63) as usize] as i32;
        let mut sum = -1i32;
        for i in 0..=ncoeffs {
            if i >= 64 {
                break;
            }
            let j = self.intra_scantable[i as usize] as usize;
            let level = block[j] as i32;
            if level != 0 {
                let qm = self.inter_matrix[j] as i32;
                let level = if level < 0 {
                    let level = -level;
                    let level = (((level << 1) + 1) * qscale * qm) >> 5;
                    -level
                } else {
                    (((level << 1) + 1) * qscale * qm) >> 5
                };
                block[j] = level as i16;
                sum += level;
            }
        }
        block[63] ^= (sum & 1) as i16;
    }

    /// `put_dct`: dct_unquantize_intra + idct_put.
    fn put_dct(&mut self, n: usize, plane: usize, off: usize, qscale: i32) {
        let mut block = self.block[n];
        if self.mpeg_quant {
            self.unquant_mpeg2_intra(&mut block, n, qscale);
        } else {
            self.unquant_h263_intra(&mut block, n, qscale);
        }
        let ls = if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        };
        let p = &mut self.cur.as_mut().unwrap().planes[plane];
        idct_put_at(p, ls, off, &block);
    }

    /// `add_dct` (already dequantized during VLC decode).
    fn add_dct(&mut self, n: usize, plane: usize, off: usize) {
        if self.block_last_index[n] < 0 {
            return;
        }
        let block = self.block[n];
        let ls = if plane == 0 {
            self.linesize
        } else {
            self.uvlinesize
        };
        let p = &mut self.cur.as_mut().unwrap().planes[plane];
        idct_add_at(p, ls, off, &block);
    }

    /// `add_dequant_dct` (MPEG-2 quantizers only).
    fn add_dequant_dct(&mut self, n: usize, plane: usize, off: usize, qscale: i32) {
        if self.block_last_index[n] < 0 {
            return;
        }
        let mut block = self.block[n];
        self.unquant_mpeg2_inter(&mut block, n, qscale);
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
// Motion compensation (mpegvideo_motion.c + hpeldsp.c + videodsp)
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

/// `pix_op[dxy](block, pixels, line_size, h)` for 8-pixel-wide blocks.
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

/// `emulated_edge_mc` (videodsp_template.c, 8-bit).
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    buf: &mut [u8],
    buf_ls: usize,
    src: &[u8],
    src_ls: usize,
    origin: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }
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
    let read = |x: i32, y: i32| -> u8 {
        src[(origin as i64 + y as i64 * src_ls as i64 + x as i64) as usize]
    };
    for yy in 0..start_y {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            buf[yy * buf_ls + start_x + xx] = read(sx, py + start_y as i32);
        }
    }
    for yy in start_y..end_y {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            buf[yy * buf_ls + start_x + xx] = read(sx, py + yy as i32);
        }
    }
    let last = end_y as i32 - 1;
    for yy in end_y..block_h {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            buf[yy * buf_ls + start_x + xx] = if last >= 0 { read(sx, py + last) } else { 0 };
        }
    }
    for yy in 0..block_h {
        let row = &mut buf[yy * buf_ls..yy * buf_ls + block_w];
        for x in 0..start_x {
            row[x] = if start_x < end_x { row[start_x] } else { 0 };
        }
        for x in end_x..block_w {
            row[x] = if end_x > start_x { row[end_x - 1] } else { 0 };
        }
    }
}

impl State {
    /// `mpeg_motion_internal` for FMT_H263, frame-based, is_16x8 = 0.
    fn mpeg_motion(&mut self, dir: usize, motion_x: i32, motion_y: i32, h: i32, op: PixOp) {
        let linesize = self.linesize;
        let uvlinesize = self.uvlinesize;
        let mb_y = self.mb_y;
        let dxy = (((motion_y & 1) << 1) | (motion_x & 1)) as usize;
        let src_x = self.mb_x * 16 + (motion_x >> 1);
        let src_y = (mb_y << 4) + (motion_y >> 1);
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
            (
                r.planes[0].clone(),
                r.planes[1].clone(),
                r.planes[2].clone(),
            )
        };
        let o0 = EDGE_LUMA * linesize + EDGE_LUMA;
        let o1 = EDGE_CHROMA * uvlinesize + EDGE_CHROMA;
        let do_emu = (src_x as u32) >= ((h_edge - (motion_x & 1) - 15).max(0) as u32)
            || (src_y as u32) >= ((v_edge - (motion_y & 1) - h + 1).max(0) as u32);

        let cur = self.cur.as_mut().unwrap();
        if do_emu {
            let mut ybuf = vec![0u8; 17 * 17];
            emulated_edge_mc(
                &mut ybuf, 17, &ref0, linesize, o0, 17, 17, src_x, src_y, h_edge, v_edge,
            );
            let ybuf2 = ybuf.clone();
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                self.dest[0],
                linesize,
                &ybuf,
                0,
                17,
                h as usize,
            );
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
            let mut cbuf = vec![0u8; 9 * 9];
            emulated_edge_mc(
                &mut cbuf,
                9,
                &ref1,
                uvlinesize,
                o1,
                9,
                9,
                uvsrc_x,
                uvsrc_y,
                h_edge >> 1,
                v_edge >> 1,
            );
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
                &mut cbuf,
                9,
                &ref2,
                uvlinesize,
                o1,
                9,
                9,
                uvsrc_x,
                uvsrc_y,
                h_edge >> 1,
                v_edge >> 1,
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
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                self.dest[0],
                linesize,
                &ref0,
                yoff,
                linesize,
                h as usize,
            );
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
            emulated_edge_mc(
                &mut cbuf, 9, &r1, uvls, o1, 9, 9, src_x, src_y, h_edge, v_edge,
            );
            pix_op8(
                op,
                dxy as usize,
                &mut cur.planes[1],
                self.dest[1],
                uvls,
                &cbuf,
                0,
                9,
                8,
            );
            emulated_edge_mc(
                &mut cbuf, 9, &r2, uvls, o1, 9, 9, src_x, src_y, h_edge, v_edge,
            );
            pix_op8(
                op,
                dxy as usize,
                &mut cur.planes[2],
                self.dest[2],
                uvls,
                &cbuf,
                0,
                9,
                8,
            );
        } else {
            let off = (o1 as i64 + src_y as i64 * uvls as i64 + src_x as i64) as usize;
            pix_op8(
                op,
                dxy as usize,
                &mut cur.planes[1],
                self.dest[1],
                uvls,
                &r1,
                off,
                uvls,
                8,
            );
            pix_op8(
                op,
                dxy as usize,
                &mut cur.planes[2],
                self.dest[2],
                uvls,
                &r2,
                off,
                uvls,
                8,
            );
        }
    }

    /// `hpel_motion` for one 8x8 luma block.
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

    /// `ff_mpv_motion` (non-OBMC, non-qpel, non-MPEG12).
    fn mpv_motion(&mut self, dir: usize, op: PixOp) {
        match self.mv_type {
            MV_TYPE_16X16 => {
                self.mpeg_motion(dir, self.mv[dir][0][0], self.mv[dir][0][1], 16, op);
            }
            MV_TYPE_8X8 => self.apply_8x8(dir, op),
            _ => {
                // field motion is only produced for interlaced streams
            }
        }
    }

    /// `ff_mpv_reconstruct_mb` (non-lowres, yuv420p).
    fn reconstruct_mb(&mut self) {
        let mb_xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
        {
            let cur = self.cur.as_mut().unwrap();
            if mb_xy < cur.qscale.len() {
                cur.qscale[mb_xy] = self.qscale as i8;
            }
            if self.mb_skipped {
                cur.mbskip[mb_xy] = 1;
            } else if !cur.reference {
                cur.mbskip[mb_xy] = 1;
            } else {
                cur.mbskip[mb_xy] = 0;
            }
        }
        if self.mb_skipped {
            self.mb_skipped = false;
        }

        let d = self.dest;
        let ls = self.linesize;
        let q = self.qscale;
        let cq = self.chroma_qscale;
        if !self.mb_intra {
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
            if self.mpeg_quant {
                self.add_dequant_dct(0, 0, d[0], q);
                self.add_dequant_dct(1, 0, d[0] + 8, q);
                self.add_dequant_dct(2, 0, d[0] + ls * 8, q);
                self.add_dequant_dct(3, 0, d[0] + ls * 8 + 8, q);
                self.add_dequant_dct(4, 1, d[1], cq);
                self.add_dequant_dct(5, 2, d[2], cq);
            } else {
                self.add_dct(0, 0, d[0]);
                self.add_dct(1, 0, d[0] + 8);
                self.add_dct(2, 0, d[0] + ls * 8);
                self.add_dct(3, 0, d[0] + ls * 8 + 8);
                self.add_dct(4, 1, d[1]);
                self.add_dct(5, 2, d[2]);
            }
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
// Video packet resync (ff_h263_resync / ff_mpeg4_decode_video_packet_header)
// ============================================================================

impl State {
    /// `ff_mpeg4_decode_video_packet_header`. Returns 0 or error.
    fn decode_video_packet_header(&mut self, gb: &mut Gd) -> i32 {
        let mb_num_bits = av_log2(self.mb_num as u32 - 1) + 1;

        if gb.get_bits_count() > gb.size_in_bits - 20 {
            return AVERROR_INVALIDDATA;
        }

        let mut len = 0;
        while len < 32 {
            if gb.get_bits1() != 0 {
                break;
            }
            len += 1;
        }
        if len != mpeg4_video_packet_prefix_length(self.pict_type, self.f_code, self.b_code) {
            return AVERROR_INVALIDDATA;
        }

        let mut header_extension = 0;
        if self.shape != RECT_SHAPE {
            header_extension = gb.get_bits1() as i32;
        }

        let mb_num = gb.get_bits(mb_num_bits) as i32;
        if mb_num >= self.mb_num || mb_num == 0 {
            return AVERROR_INVALIDDATA;
        }

        self.mb_x = mb_num % self.mb_width;
        self.mb_y = mb_num / self.mb_width;

        if self.shape != BIN_ONLY_SHAPE {
            let qscale = gb.get_bits(self.quant_precision) as i32;
            if qscale != 0 {
                self.chroma_qscale = qscale;
                self.qscale = qscale;
            }
        }

        if self.shape == RECT_SHAPE {
            header_extension = gb.get_bits1() as i32;
        }

        if header_extension != 0 {
            while gb.get_bits1() != 0 {}
            check_marker(gb);
            gb.skip_bits(self.time_increment_bits);
            check_marker(gb);
            gb.skip_bits(2); // vop coding type
            if self.shape != BIN_ONLY_SHAPE {
                gb.skip_bits(3); // intra dc vlc threshold
                if self.pict_type == AV_PICTURE_TYPE_S && self.vol_sprite_usage == GMC_SPRITE {
                    return AVERROR_PATCHWELCOME;
                }
                if self.pict_type != AV_PICTURE_TYPE_I {
                    gb.skip_bits(3); // f_code
                }
                if self.pict_type == AV_PICTURE_TYPE_B {
                    gb.skip_bits(3); // b_code
                }
            }
        }
        if self.new_pred != 0 {
            self.decode_new_pred(gb);
        }
        0
    }

    /// `ff_h263_resync` (MPEG-4 branch). Returns bit position or -1.
    fn resync<'a>(&mut self, gb: &mut Gd<'a>, last_resync_gb: &Gd<'a>) -> i32 {
        gb.skip_bits1();
        gb.align_get_bits();

        if gb.show_bits(16) == 0 {
            let pos = gb.get_bits_count();
            if self.decode_video_packet_header(gb) >= 0 {
                return pos as i32;
            }
        }
        *gb = last_resync_gb.clone();
        gb.align_get_bits();
        let mut left = gb.get_bits_left();
        while left > 16 + 1 + 5 + 5 {
            if gb.show_bits(16) == 0 {
                let bak = gb.clone();
                let pos = gb.get_bits_count();
                if self.decode_video_packet_header(gb) >= 0 {
                    return pos as i32;
                }
                *gb = bak;
            }
            gb.skip_bits(8);
            left -= 8;
        }
        -1
    }

    /// `ff_mpeg4_clean_buffers`.
    fn clean_buffers(&mut self) {
        let mb_height = self.mb_height;
        let l_wrap = self.b8_stride;
        let l_xy = (2 * self.mb_y - 1) * l_wrap + self.mb_x * 2 - 1;
        let c_wrap = self.mb_stride;
        let u_xy = 2 * mb_height * l_wrap + self.mb_y * c_wrap + self.mb_x - 1;
        let v_xy = u_xy + c_wrap * (mb_height + 1);
        let base = self.b8_stride + 1;
        let clear = |tbl: &mut Vec<[i16; 16]>, start: i64, count: i64| {
            for k in 0..count {
                let idx = start + k;
                if idx >= 0 && (idx as usize) < tbl.len() {
                    tbl[idx as usize] = [0; 16];
                }
            }
        };
        clear(
            &mut self.ac_val,
            (base + l_xy) as i64,
            (l_wrap * 2 + 1) as i64,
        );
        clear(&mut self.ac_val, (base + u_xy) as i64, (c_wrap + 1) as i64);
        clear(&mut self.ac_val, (base + v_xy) as i64, (c_wrap + 1) as i64);

        self.last_mv = [[[0; 2]; 2]; 2];
    }
}

// ============================================================================
// Frame management (ff_mpv_frame_start / ff_mpv_frame_end)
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

    /// `ff_mpv_frame_start` + `ff_mpv_alloc_dummy_frames`.
    fn frame_start(&mut self) {
        self.mb_skipped = false;
        let reference = self.pict_type != AV_PICTURE_TYPE_B;
        let cur = self.alloc_picture(reference);
        self.cur = Some(cur);
        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last = self.next.take();
            self.next = self.cur.clone();
        }
        if self.last.is_none() && self.pict_type != AV_PICTURE_TYPE_I {
            let mut d = self.alloc_picture(true);
            // MPEG-4: luma_val = 0x80
            d.color_frame(self.width, self.height, 0x80);
            self.last = Some(d);
        }
        if self.next.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            let d = self.alloc_picture(true);
            self.next = Some(d);
        }
    }

    /// `ff_mpv_frame_end` + the reference rotation done after decoding.
    fn frame_end(&mut self) {
        if self.pict_type != AV_PICTURE_TYPE_B {
            self.next = self.cur.clone();
        }
    }

    /// Output selection of ff_h263_decode_frame: B or low delay -> cur,
    /// else the delayed last reference picture.
    fn output_picture(&self) -> Option<Pic> {
        if self.pict_type == AV_PICTURE_TYPE_B || self.low_delay {
            self.cur.clone()
        } else {
            self.last.clone()
        }
    }

    /// End-of-stream flush (buf_size == 0 path).
    fn flush_picture(&mut self) -> Option<Pic> {
        if !self.low_delay || self.skipped_last_frame {
            self.next.take()
        } else {
            None
        }
    }
}

// ============================================================================
// Slice decode (h263dec.c decode_slice)
// ============================================================================

impl State {
    fn decode_slice(&mut self, gb: &mut Gd) -> i32 {
        self.first_slice_line = true;
        self.resync_mb_x = self.mb_x;
        self.resync_mb_y = self.mb_y;
        self.set_qscale(self.qscale);

        if self.partitioned_frame {
            let qscale = self.qscale;
            let ret = self.decode_partitions(gb);
            if ret < 0 {
                return ret;
            }
            self.first_slice_line = true;
            self.mb_x = self.resync_mb_x;
            self.mb_y = self.resync_mb_y;
            self.set_qscale(qscale);
        }

        while self.mb_y < self.mb_height {
            self.init_block_index();
            while self.mb_x < self.mb_width {
                self.update_block_index();
                if self.resync_mb_x == self.mb_x && self.resync_mb_y + 1 == self.mb_y {
                    self.first_slice_line = false;
                }
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;

                let ret = if self.partitioned_frame {
                    self.decode_partitioned_mb(gb)
                } else {
                    self.decode_mb(gb)
                };

                let mb_xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
                if !self.mb_intra {
                    if mb_xy < self.mbintra_table.len() && self.mbintra_table[mb_xy] != 0 {
                        self.mbintra_table[mb_xy] = 0;
                        self.clean_intra_table_entries();
                    }
                } else if mb_xy < self.mbintra_table.len() {
                    self.mbintra_table[mb_xy] = 1;
                }

                if self.pict_type != AV_PICTURE_TYPE_B {
                    self.update_motion_val();
                }

                if ret < 0 {
                    if ret == SLICE_END {
                        self.reconstruct_mb();
                        self.mb_x += 1;
                        if self.mb_x >= self.mb_width {
                            self.mb_x = 0;
                            self.mb_y += 1;
                        }
                        return 0;
                    }
                    if ret == SLICE_NOEND {
                        return AVERROR_INVALIDDATA;
                    }
                    return AVERROR_INVALIDDATA;
                }
                self.reconstruct_mb();
                self.mb_x += 1;
            }
            self.mb_x = 0;
            self.mb_y += 1;
        }
        0
    }
}

// ============================================================================
// Frame decode driver (ff_h263_decode_frame)
// ============================================================================

impl State {
    /// Returns Ok(Some(pic)) to output, Ok(None) if the frame was skipped or
    /// delayed, Err on a fatal header error.
    fn decode_frame_input(&mut self, data: &[u8]) -> Result<Option<Pic>, i32> {
        let mut buf = Vec::with_capacity(data.len() + 64);
        buf.extend_from_slice(data);
        buf.resize(data.len() + 64, 0);
        let mut gb = Gd::new(&buf);

        let bak_width = self.width;
        let bak_height = self.height;
        self.skipped_last_frame = false;
        let ret = self.parse_picture_header(&mut gb, false);
        if ret < 0 {
            if self.width != bak_width || self.height != bak_height {
                self.width = bak_width;
                self.height = bak_height;
            }
            return Err(ret);
        }
        if ret == FRAME_SKIPPED {
            return Ok(None);
        }

        // av_image_check_size
        if self.width <= 0 || self.height <= 0 || self.width > 32768 || self.height > 32768 {
            return Err(AVERROR_INVALIDDATA);
        }

        if !self.context_initialized
            || self.coded_width != self.width
            || self.coded_height != self.height
        {
            self.coded_width = self.width;
            self.coded_height = self.height;
            self.frame_size_change(self.width, self.height);
        }
        if self.mb_width <= 0 || self.mb_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // "not enough bits for even the smallest frame"
        if self.pict_type != AV_PICTURE_TYPE_B && self.mb_num / 2 > gb.get_bits_left() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        // skip B-frames if we don't have reference frames
        if self.last.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            return Ok(None);
        }

        self.frame_start();

        self.mb_x = 0;
        self.mb_y = 0;
        let mut last_resync_gb = gb.clone();
        let mut slice_ret = self.decode_slice(&mut gb);
        while self.mb_y < self.mb_height {
            if self.resync(&mut gb, &last_resync_gb) < 0 {
                break;
            }
            last_resync_gb = gb.clone();
            self.clean_buffers();
            if self.decode_slice(&mut gb) < 0 {
                slice_ret = AVERROR_INVALIDDATA;
            }
        }
        let _ = slice_ret;

        self.frame_end();

        Ok(self.output_picture())
    }
}

/// Parse a leading decimal integer (sscanf `%d`).
fn parse_leading_int(s: &str) -> Option<i32> {
    let t = s.trim_start();
    let mut chars = t.chars().peekable();
    let mut sign = 1i64;
    if let Some(&c) = chars.peek() {
        if c == '-' {
            sign = -1;
            chars.next();
        } else if c == '+' {
            chars.next();
        }
    }
    let mut val: i64 = 0;
    let mut any = false;
    while let Some(&c) = chars.peek() {
        if let Some(d) = c.to_digit(10) {
            val = val * 10 + d as i64;
            any = true;
            chars.next();
        } else {
            break;
        }
    }
    if any {
        Some((sign * val) as i32)
    } else {
        None
    }
}

/// `sscanf(buf, "DivX%dBuild%d%c")` / `"DivX%db%d%c"`: returns
/// `(version, build, has_trailing_char)`.
fn parse_divx(s: &str) -> Option<(i32, i32, bool)> {
    let (ver, rest) = split_leading_int(s)?;
    let rest = if let Some(r) = rest.strip_prefix("Build") {
        r
    } else if let Some(r) = rest.strip_prefix('b') {
        r
    } else {
        return None;
    };
    let (build, rest2) = split_leading_int(rest)?;
    Some((ver, build, !rest2.is_empty()))
}

fn split_leading_int(s: &str) -> Option<(i32, &str)> {
    let t = s.trim_start();
    let bytes = t.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        i += 1;
    }
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    let v: i32 = t[..i].parse().ok()?;
    Some((v, &t[i..]))
}

// ============================================================================
// Public decoder
// ============================================================================

/// MPEG-4 Part 2 decoder (`AV_CODEC_ID_MPEG4`), simple profile, yuv420p.
pub struct Mpeg4Decoder {
    s: State,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
}

impl Default for Mpeg4Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mpeg4Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: State::new(),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
        }
    }

    fn frame_from_pic(&self, pic: &Pic, pts: i64) -> AVFrame {
        let w = pic.width as usize;
        let h = pic.height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let mut out: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (cw, ch) };
            let mut plane = vec![0u8; pw * ph];
            let ls = pic.linesize_for(p);
            let o = pic.origin(p);
            for y in 0..ph {
                plane[y * pw..y * pw + pw]
                    .copy_from_slice(&pic.planes[p][o + y * ls..o + y * ls + pw]);
            }
            out[p] = plane;
        }
        let mut frame = AVFrame::new();
        frame.width = pic.width;
        frame.height = pic.height;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&out[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&out[2]));
        frame.linesize[2] = cw as i32;
        frame.pts = pts;
        frame
    }
}

impl Decoder for Mpeg4Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.width > 0 && par.height > 0 {
            self.s.coded_width = par.width;
            self.s.coded_height = par.height;
        }
        // decode_init(): parse the extradata (VOL header) up front.
        if !par.extradata.is_empty() {
            let mut buf = par.extradata.clone();
            buf.resize(par.extradata.len() + 64, 0);
            let mut gb = Gd::new(&buf);
            let ret = self.s.parse_picture_header(&mut gb, true);
            if ret < 0 && ret != FRAME_SKIPPED {
                return Err(ret);
            }
            if par.width <= 0 || par.height <= 0 {
                self.s.coded_width = self.s.width;
                self.s.coded_height = self.s.height;
            }
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                if let Some(pic) = self.s.flush_picture() {
                    let f = self.frame_from_pic(&pic, i64::MIN);
                    self.queue.push_back(f);
                }
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                match self.s.decode_frame_input(pkt.data()) {
                    Ok(Some(pic)) => {
                        let f = self.frame_from_pic(&pic, pkt.pts);
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(None) => Ok(()),
                    Err(_e) => Ok(()),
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
        AV_CODEC_ID_MPEG4
    }

    fn name(&self) -> &'static str {
        "mpeg4"
    }
}
