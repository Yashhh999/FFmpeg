//! MPEG-1/2 video decoder.
//!
//! Port of FFmpeg release/9.1 `libavcodec/mpeg12dec.c`, `libavcodec/mpeg12.c`,
//! `libavcodec/mpeg12data.c` plus the mpegvideo helpers they rely on
//! (`mpegvideo_dec.c` reconstruction, `mpegvideo_motion.c` MPEG-2 motion
//! compensation, `mpegpicture.c`/`mpegvideo.c` picture management), and the
//! `mpegvideo_parser.c` packetizer (so a raw elementary stream can be fed as
//! one packet, exactly like the FFmpeg parser + decoder pipeline).
//!
//! Deliberate limits (documented):
//! - `error_resilience.c` is not ported; a damaged picture is dropped instead
//!   of concealed. Clean streams decode bit-exactly.
// - closed-caption / AFD / stereo3d side data, pan-scan side data, and the
//!   debug/QP-table exports are not produced (only the TMPGEXS user-data
//!   quirk that changes reconstruction is honored).
//! - `AV_CODEC_FLAG_GRAY`, `lowres`, `skip_frame`/`skip_idct` and
//!   `err_recognition` are not exposed by the common `Decoder` trait; the
//!   defaults of a plain FFmpeg invocation are implemented.
//! - IPU (`AV_CODEC_ID_IPU`) shares mpeg12dec.c upstream but is not
//!   implemented here.
//! - 4:2:0, 4:2:2 and 4:4:4 chroma are supported; frame and field pictures,
//!   interlaced DCT, frame/field/16x8/dual-prime motion are implemented.
//!   4:4:4 is the only layout not oracle-tested (the FFmpeg MPEG-2 encoder
//!   falls back to 4:2:0 when asked for 4:4:4); field pictures and the
//!   interlaced motion types are covered by hand-crafted streams in
//!   `tests/oracle_mpeg12.rs` because the encoder only emits frame pictures.

#[path = "mpeg12_tables.rs"]
mod tables;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use tables::*;

// ============================================================================
// Start codes (mpeg12.h)
// ============================================================================

const SEQ_END_CODE: u32 = 0x0000_01b7;
const SEQ_START_CODE: u32 = 0x0000_01b3;
const GOP_START_CODE: u32 = 0x0000_01b8;
const PICTURE_START_CODE: u32 = 0x0000_0100;
const SLICE_MIN_START_CODE: u32 = 0x0000_0101;
const SLICE_MAX_START_CODE: u32 = 0x0000_01af;
const EXT_START_CODE: u32 = 0x0000_01b5;
const USER_START_CODE: u32 = 0x0000_01b2;

// picture structure (mpegutils.h)
const PICT_TOP_FIELD: i32 = 1;
const PICT_BOTTOM_FIELD: i32 = 2;
const PICT_FRAME: i32 = 3;

// MB types (mpegutils.h)
const MB_TYPE_INTRA: i32 = 1 << 0;
const MB_TYPE_16X16: i32 = 1 << 3;
const MB_TYPE_16X8: i32 = 1 << 4;
const MB_TYPE_INTERLACED: i32 = 1 << 7;
const MB_TYPE_ZERO_MV: i32 = 1 << 9; // MB_TYPE_CODEC_SPECIFIC
const MB_TYPE_CBP: i32 = 1 << 10;
const MB_TYPE_QUANT: i32 = 1 << 11;
const MB_TYPE_FORWARD_MV: i32 = 1 << 12;
const MB_TYPE_BACKWARD_MV: i32 = 1 << 13;
const MB_TYPE_SKIP: i32 = 1 << 17;

#[inline]
fn has_mv(mb_type: i32, dir: usize) -> bool {
    mb_type & (MB_TYPE_FORWARD_MV << dir) != 0
}

// mv_dir / mv_type (mpegvideo.h)
const MV_DIR_FORWARD: i32 = 1;
const MV_DIR_BACKWARD: i32 = 2;
const MV_TYPE_16X16: i32 = 0;
const MV_TYPE_16X8: i32 = 2;
const MV_TYPE_FIELD: i32 = 3;
const MV_TYPE_DMV: i32 = 4;

// chroma formats
const CHROMA_420: i32 = 1;
const CHROMA_422: i32 = 2;
const CHROMA_444: i32 = 3;

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;

// mpeg12.c ptype2mb_type / btype2mb_type
const PTYPE2MB_TYPE: [i32; 7] = [
    MB_TYPE_INTRA,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP | MB_TYPE_ZERO_MV | MB_TYPE_16X16,
    MB_TYPE_FORWARD_MV,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP,
    MB_TYPE_QUANT | MB_TYPE_INTRA,
    MB_TYPE_QUANT | MB_TYPE_FORWARD_MV | MB_TYPE_CBP | MB_TYPE_ZERO_MV | MB_TYPE_16X16,
    MB_TYPE_QUANT | MB_TYPE_FORWARD_MV | MB_TYPE_CBP,
];

const BTYPE2MB_TYPE: [i32; 11] = [
    MB_TYPE_INTRA,
    MB_TYPE_BACKWARD_MV,
    MB_TYPE_BACKWARD_MV | MB_TYPE_CBP,
    MB_TYPE_FORWARD_MV,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP,
    MB_TYPE_FORWARD_MV | MB_TYPE_BACKWARD_MV,
    MB_TYPE_FORWARD_MV | MB_TYPE_BACKWARD_MV | MB_TYPE_CBP,
    MB_TYPE_QUANT | MB_TYPE_INTRA,
    MB_TYPE_QUANT | MB_TYPE_BACKWARD_MV | MB_TYPE_CBP,
    MB_TYPE_QUANT | MB_TYPE_FORWARD_MV | MB_TYPE_CBP,
    MB_TYPE_QUANT | MB_TYPE_FORWARD_MV | MB_TYPE_BACKWARD_MV | MB_TYPE_CBP,
];

// mpeg12.c table_mb_ptype / table_mb_btype
const TABLE_MB_PTYPE: [(u16, u8); 7] = [(3, 5), (1, 2), (1, 3), (1, 1), (1, 6), (1, 5), (2, 5)];
const TABLE_MB_BTYPE: [(u16, u8); 11] = [
    (3, 5),
    (2, 3),
    (3, 3),
    (2, 4),
    (3, 4),
    (2, 2),
    (3, 2),
    (1, 6),
    (2, 6),
    (3, 6),
    (2, 5),
];

// Non-linear MPEG-2 quantiser scale (mpegvideodata.c)
const MPEG2_NON_LINEAR_QSCALE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64,
    72, 80, 88, 96, 104, 112,
];



// ============================================================================
// Bit reader - GetBitContext compiled with UNCHECKED_BITSTREAM_READER 1.
// The index is never clamped; reads past the end return zero bits.
// ============================================================================

#[derive(Clone)]
struct Gd<'a> {
    data: &'a [u8],
    index: usize,
}

impl<'a> Gd<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, index: 0 }
    }

    /// `SHOW_UBITS` / `show_bits`: up to 32 bits, zero-padded past the end.
    fn show(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte = self.index >> 3;
        let bit = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..5usize {
            let b = self.data.get(byte + k).copied().unwrap_or(0) as u64;
            v |= b << (56 - 8 * k);
        }
        ((v << bit) >> (64 - n)) as u32
    }

    /// `SHOW_SBITS`.
    fn show_sbits(&self, n: u32) -> i32 {
        sign_extend(self.show(n) as i32, n as i32)
    }

    /// `SKIP_BITS`/`SKIP_COUNTER`: unchecked, index may pass the end.
    fn skip(&mut self, n: u32) {
        self.index += n as usize;
    }

    fn get(&mut self, n: u32) -> u32 {
        let v = self.show(n);
        self.skip(n);
        v
    }

    fn get1(&mut self) -> u32 {
        self.get(1)
    }

    fn get_sbits(&mut self, n: u32) -> i32 {
        let v = self.show_sbits(n);
        self.skip(n);
        v
    }

    /// `get_xbits` (mpeg12 uses it for DC/large levels).
    fn get_xbits(&mut self, n: u32) -> i32 {
        if n == 0 || n > 25 {
            return 0;
        }
        let cache = self.show(n);
        let sign = if cache >> (n - 1) != 0 { 0i32 } else { -1i32 };
        self.skip(n);
        let v = (cache ^ (sign as u32)) & ((1u32 << n) - 1);
        (v as i32 ^ sign) - sign
    }

    fn bits_left(&self) -> i64 {
        self.data.len() as i64 * 8 - self.index as i64
    }

    fn align(&mut self) {
        self.index = (self.index + 7) & !7;
    }
}

#[inline]
fn sign_extend(v: i32, bits: i32) -> i32 {
    if bits <= 0 || bits >= 32 {
        return v;
    }
    let shift = 32 - bits;
    (v << shift) >> shift
}

// ============================================================================
// Wrapping simple IDCT
//
// The shared `crate::idct` port uses checked i32 arithmetic and panics on
// overflow. C's `simple_idct` computes in `int` (two's complement wrap), which
// only ever overflows for extreme coefficients - reachable from damaged
// bitstreams, where a panic is not acceptable. This local copy is
// bit-identical to `crate::idct` whenever no intermediate overflows (i.e. for
// every ordinary stream) and wraps exactly like C otherwise.
// ============================================================================

const IW1: i32 = 22725;
const IW2: i32 = 21407;
const IW3: i32 = 19266;
const IW4: i32 = 16383;
const IW5: i32 = 12873;
const IW6: i32 = 8867;
const IW7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

fn idct_row(row: &mut [i32; 8]) {
    if row[1] == 0 && row[2] == 0 && row[3] == 0 && row[4] == 0 && row[5] == 0 && row[6] == 0
        && row[7] == 0
    {
        let temp = row[0].wrapping_shl(DC_SHIFT as u32) & 0xFFFF;
        let v = (temp as u16 as i16) as i32;
        row.fill(v);
        return;
    }
    let mut a0 = IW4
        .wrapping_mul(row[0])
        .wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    let w2r2 = IW2.wrapping_mul(row[2]);
    let w6r2 = IW6.wrapping_mul(row[2]);
    a0 = a0.wrapping_add(w2r2);
    a1 = a1.wrapping_add(w6r2);
    a2 = a2.wrapping_sub(w6r2);
    a3 = a3.wrapping_sub(w2r2);

    let mut b0 = IW1.wrapping_mul(row[1]);
    let mut b1 = IW3.wrapping_mul(row[1]);
    let mut b2 = IW5.wrapping_mul(row[1]);
    let mut b3 = IW7.wrapping_mul(row[1]);
    b0 = b0.wrapping_add(IW3.wrapping_mul(row[3]));
    b1 = b1.wrapping_sub(IW7.wrapping_mul(row[3]));
    b2 = b2.wrapping_sub(IW1.wrapping_mul(row[3]));
    b3 = b3.wrapping_sub(IW5.wrapping_mul(row[3]));

    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        let w4r4 = IW4.wrapping_mul(row[4]);
        let w6r6 = IW6.wrapping_mul(row[6]);
        a0 = a0.wrapping_add(w4r4).wrapping_add(w6r6);
        a1 = a1.wrapping_sub(w4r4).wrapping_sub(IW2.wrapping_mul(row[6]));
        a2 = a2.wrapping_sub(w4r4).wrapping_add(IW2.wrapping_mul(row[6]));
        a3 = a3.wrapping_add(w4r4).wrapping_sub(w6r6);

        b0 = b0.wrapping_add(IW5.wrapping_mul(row[5]));
        b0 = b0.wrapping_add(IW7.wrapping_mul(row[7]));
        b1 = b1.wrapping_sub(IW1.wrapping_mul(row[5]));
        b1 = b1.wrapping_sub(IW5.wrapping_mul(row[7]));
        b2 = b2.wrapping_add(IW7.wrapping_mul(row[5]));
        b2 = b2.wrapping_add(IW3.wrapping_mul(row[7]));
        b3 = b3.wrapping_add(IW3.wrapping_mul(row[5]));
        b3 = b3.wrapping_sub(IW1.wrapping_mul(row[7]));
    }

    row[0] = a0.wrapping_add(b0) >> ROW_SHIFT;
    row[7] = a0.wrapping_sub(b0) >> ROW_SHIFT;
    row[1] = a1.wrapping_add(b1) >> ROW_SHIFT;
    row[6] = a1.wrapping_sub(b1) >> ROW_SHIFT;
    row[2] = a2.wrapping_add(b2) >> ROW_SHIFT;
    row[5] = a2.wrapping_sub(b2) >> ROW_SHIFT;
    row[3] = a3.wrapping_add(b3) >> ROW_SHIFT;
    row[4] = a3.wrapping_sub(b3) >> ROW_SHIFT;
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
        let col = |r: usize| block[r * 8 + c];
        let mut a0 = IW4.wrapping_mul(
            col(0).wrapping_add(((1 << (COL_SHIFT - 1)) as i32) / IW4),
        );
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let w2c2 = IW2.wrapping_mul(col(2));
        let w6c2 = IW6.wrapping_mul(col(2));
        a0 = a0.wrapping_add(w2c2);
        a1 = a1.wrapping_add(w6c2);
        a2 = a2.wrapping_sub(w6c2);
        a3 = a3.wrapping_sub(w2c2);

        let mut b0 = IW1.wrapping_mul(col(1));
        let mut b1 = IW3.wrapping_mul(col(1));
        let mut b2 = IW5.wrapping_mul(col(1));
        let mut b3 = IW7.wrapping_mul(col(1));
        b0 = b0.wrapping_add(IW3.wrapping_mul(col(3)));
        b1 = b1.wrapping_sub(IW7.wrapping_mul(col(3)));
        b2 = b2.wrapping_sub(IW1.wrapping_mul(col(3)));
        b3 = b3.wrapping_sub(IW5.wrapping_mul(col(3)));

        if col(4) != 0 {
            let w4 = IW4.wrapping_mul(col(4));
            a0 = a0.wrapping_add(w4);
            a1 = a1.wrapping_sub(w4);
            a2 = a2.wrapping_sub(w4);
            a3 = a3.wrapping_add(w4);
        }
        if col(5) != 0 {
            let v = col(5);
            b0 = b0.wrapping_add(IW5.wrapping_mul(v));
            b1 = b1.wrapping_sub(IW1.wrapping_mul(v));
            b2 = b2.wrapping_add(IW7.wrapping_mul(v));
            b3 = b3.wrapping_add(IW3.wrapping_mul(v));
        }
        if col(6) != 0 {
            let v = col(6);
            a0 = a0.wrapping_add(IW6.wrapping_mul(v));
            a1 = a1.wrapping_sub(IW2.wrapping_mul(v));
            a2 = a2.wrapping_add(IW2.wrapping_mul(v));
            a3 = a3.wrapping_sub(IW6.wrapping_mul(v));
        }
        if col(7) != 0 {
            let v = col(7);
            b0 = b0.wrapping_add(IW7.wrapping_mul(v));
            b1 = b1.wrapping_sub(IW5.wrapping_mul(v));
            b2 = b2.wrapping_add(IW3.wrapping_mul(v));
            b3 = b3.wrapping_sub(IW1.wrapping_mul(v));
        }
        out[c] = a0.wrapping_add(b0) >> COL_SHIFT;
        out[8 + c] = a1.wrapping_add(b1) >> COL_SHIFT;
        out[16 + c] = a2.wrapping_add(b2) >> COL_SHIFT;
        out[24 + c] = a3.wrapping_add(b3) >> COL_SHIFT;
        out[32 + c] = a3.wrapping_sub(b3) >> COL_SHIFT;
        out[40 + c] = a2.wrapping_sub(b2) >> COL_SHIFT;
        out[48 + c] = a1.wrapping_sub(b1) >> COL_SHIFT;
        out[56 + c] = a0.wrapping_sub(b0) >> COL_SHIFT;
    }
    *block = out;
}

fn idct_put(dst: &mut [u8], stride: usize, block: &[i16; 64]) {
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

fn idct_add(dst: &mut [u8], stride: usize, block: &[i16; 64]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = block[i] as i32;
    }
    idct(&mut b);
    for y in 0..8 {
        for x in 0..8 {
            let o = y * stride + x;
            dst[o] = (dst[o] as i32).wrapping_add(b[y * 8 + x]).clamp(0, 255) as u8;
        }
    }
}

// ============================================================================
// VLC tables - built from the (code, length) tables and decoded by prefix
// match, which is exactly what get_vlc2 returns for a prefix code (invalid
// codes yield -1 and consume no bits, matching an empty table entry).
// ============================================================================

#[derive(Clone, Copy)]
struct VlcEntry {
    code: u16,
    len: u8,
    sym: i16,
}

fn build_vlc(codes: &[u16], lens: &[u8], syms: &[i16]) -> Vec<VlcEntry> {
    codes
        .iter()
        .zip(lens)
        .zip(syms)
        .map(|((&code, &len), &sym)| VlcEntry { code, len, sym })
        .collect()
}

/// Build from FFmpeg's flat `{code, len}` uint8 tables.
fn build_vlc_flat(flat: &[u8], n: usize, syms: &[i16]) -> Vec<VlcEntry> {
    (0..n)
        .map(|i| VlcEntry {
            code: flat[2 * i] as u16,
            len: flat[2 * i + 1],
            sym: syms[i],
        })
        .collect()
}

fn get_vlc(gb: &mut Gd, tab: &[VlcEntry]) -> i32 {
    let maxlen = tab.iter().map(|e| e.len).max().unwrap_or(0) as u32;
    if maxlen == 0 {
        return -1;
    }
    let bits = gb.show(maxlen);
    for len in 1..=maxlen {
        let prefix = bits >> (maxlen - len);
        for e in tab {
            if e.len as u32 == len && e.code as u32 == prefix {
                gb.skip(len);
                return e.sym as i32;
            }
        }
    }
    -1
}

struct Tables {
    dc_lum: Vec<VlcEntry>,
    dc_chroma: Vec<VlcEntry>,
    mv: Vec<VlcEntry>,
    mbincr: Vec<VlcEntry>,
    mb_pat: Vec<VlcEntry>,
    mb_ptype: Vec<VlcEntry>,
    mb_btype: Vec<VlcEntry>,
    rl_mpeg1: Vec<VlcEntry>,
    rl_mpeg2: Vec<VlcEntry>,
}

impl Tables {
    fn new() -> Self {
        let mut mv_syms = [0i16; 17];
        let mut incr_syms = [0i16; 36];
        let mut pat_syms = [0i16; 64];
        let mut pt_syms = [0i16; 7];
        let mut bt_syms = [0i16; 11];
        for (i, s) in mv_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        for (i, s) in incr_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        for (i, s) in pat_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        for (i, s) in pt_syms.iter_mut().enumerate() {
            *s = PTYPE2MB_TYPE[i] as i16;
        }
        for (i, s) in bt_syms.iter_mut().enumerate() {
            *s = BTYPE2MB_TYPE[i] as i16;
        }
        let mut rl1_codes = [0u16; 113];
        let mut rl1_lens = [0u8; 113];
        let mut rl2_codes = [0u16; 113];
        let mut rl2_lens = [0u8; 113];
        for i in 0..111 {
            rl1_codes[i] = MPEG1_RL_CODEBITS[2 * i];
            rl1_lens[i] = MPEG1_RL_CODEBITS[2 * i + 1] as u8;
            rl2_codes[i] = MPEG2_RL_CODEBITS[2 * i];
            rl2_lens[i] = MPEG2_RL_CODEBITS[2 * i + 1] as u8;
        }
        rl1_codes[111] = MPEG1_RL_ESC.0;
        rl1_lens[111] = MPEG1_RL_ESC.1;
        rl1_codes[112] = MPEG1_RL_EOB.0;
        rl1_lens[112] = MPEG1_RL_EOB.1;
        rl2_codes[111] = MPEG2_RL_CODEBITS[222];
        rl2_lens[111] = MPEG2_RL_CODEBITS[223] as u8;
        rl2_codes[112] = MPEG2_RL_CODEBITS[224];
        rl2_lens[112] = MPEG2_RL_CODEBITS[225] as u8;
        let mut rl_syms = [0i16; 113];
        for (i, s) in rl_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        let dc_lum = build_vlc(&MPEG12_DC_LUM_CODE, &MPEG12_DC_LUM_BITS, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let dc_chroma = build_vlc(&MPEG12_DC_CHR_CODE, &MPEG12_DC_CHR_BITS, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let mv = build_vlc_flat(&MPEG12_MB_MOTION_VECTOR, 17, &mv_syms);
        let mbincr = build_vlc_flat(&MPEG12_MB_ADDR_INCR, 36, &incr_syms);
        let mb_pat = build_vlc_flat(&MPEG12_MB_PAT, 64, &pat_syms);
        let mu_ptype: Vec<u16> = TABLE_MB_PTYPE.iter().map(|t| t.0).collect();
        let mu_ptype_l: Vec<u8> = TABLE_MB_PTYPE.iter().map(|t| t.1).collect();
        let mu_btype: Vec<u16> = TABLE_MB_BTYPE.iter().map(|t| t.0).collect();
        let mu_btype_l: Vec<u8> = TABLE_MB_BTYPE.iter().map(|t| t.1).collect();
        let mb_ptype = build_vlc(&mu_ptype, &mu_ptype_l, &pt_syms);
        let mb_btype = build_vlc(&mu_btype, &mu_btype_l, &bt_syms);
        Self {
            dc_lum,
            dc_chroma,
            mv,
            mbincr,
            mb_pat,
            mb_ptype,
            mb_btype,
            rl_mpeg1: build_vlc(&rl1_codes, &rl1_lens, &rl_syms),
            rl_mpeg2: build_vlc(&rl2_codes, &rl2_lens, &rl_syms),
        }
    }
}

/// `GET_RL_VLC` result: (level, run) where the invalid code is
/// (MAX_LEVEL, 65), escape is (0, 65) and EOB is (127, 0).
fn get_rl(gb: &mut Gd, tab: &[VlcEntry]) -> (i32, i32) {
    let sym = get_vlc(gb, tab);
    match sym {
        0..=110 => (MPEG12_LEVEL[sym as usize] as i32, MPEG12_RUN[sym as usize] as i32 + 1),
        111 => (0, 65),
        112 => (127, 0),
        _ => (64, 65), // MAX_LEVEL
    }
}

// ============================================================================
// Block decoding (mpeg12dec.c / mpeg12.c)
// ============================================================================

fn decode_dc(gb: &mut Gd, t: &Tables, component: usize) -> i32 {
    let code = if component == 0 {
        get_vlc(gb, &t.dc_lum)
    } else {
        get_vlc(gb, &t.dc_chroma)
    };
    if code == 0 {
        0
    } else if code > 0 {
        gb.get_xbits(code as u32)
    } else {
        0
    }
}

/// `mpeg1_decode_block_intra` from mpeg12.c.
#[allow(clippy::too_many_arguments)]
fn mpeg1_decode_block_intra(
    gb: &mut Gd,
    t: &Tables,
    quant_matrix: &[u16; 64],
    scantable: &[u8; 64],
    last_dc: &mut [i32; 3],
    block: &mut [i16; 64],
    index: usize,
    qscale: i32,
) -> i32 {
    let component = if index <= 3 { 0 } else { index - 4 + 1 };
    let diff = decode_dc(gb, t, component);
    let dc = last_dc[component] + diff;
    last_dc[component] = dc;
    block[0] = (dc * quant_matrix[0] as i32) as i16;

    let mut i = 0usize;
    if gb.show(2) != 0b10 {
        loop {
            let (level, run) = get_rl(gb, &t.rl_mpeg1);
            let mut level = level;
            let j;
            if level != 0 {
                i += run as usize;
                if i > 63 {
                    break;
                }
                j = scantable[i] as usize;
                level = (level * qscale * quant_matrix[j] as i32) >> 4;
                level = (level - 1) | 1;
                let s = gb.show_sbits(1);
                level = (level ^ s) - s;
                gb.skip(1);
            } else {
                // escape
                let run = gb.get(6) as usize + 1;
                level = gb.get_sbits(8);
                if level == -128 {
                    level = gb.get(8) as i32 - 256;
                } else if level == 0 {
                    level = gb.get(8) as i32;
                }
                i += run;
                if i > 63 {
                    break;
                }
                j = scantable[i] as usize;
                if level < 0 {
                    level = -level;
                    level = (level * qscale * quant_matrix[j] as i32) >> 4;
                    level = (level - 1) | 1;
                    level = -level;
                } else {
                    level = (level * qscale * quant_matrix[j] as i32) >> 4;
                    level = (level - 1) | 1;
                }
            }
            block[j] = level as i16;
            if gb.show(2) == 0b10 {
                break;
            }
        }
    }
    gb.skip(2); // LAST_SKIP_BITS
    if i > 63 {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `mpeg1_decode_block_inter` from mpeg12dec.c.
impl State {
    fn mpeg1_decode_block_inter(&mut self, gb: &mut Gd, n: usize) -> i32 {
        let qscale = self.qscale;
        let quant_matrix = self.inter_matrix;
        let scantable = self.intra_scantable;
        let t = &self.t;
        let block = &mut self.block[n];
        let mut i: isize = -1;
        if (gb.show(32) as i32) < 0 {
            let mut level = (3 * qscale * quant_matrix[0] as i32) >> 5;
            level = (level - 1) | 1;
            if gb.show(32) & 0x4000_0000 != 0 {
                level = -level;
            }
            block[0] = level as i16;
            i += 1;
            gb.skip(2);
            if gb.show(2) == 0b10 {
                gb.skip(2);
                self.block_last_index[n] = i as i32;
                return 0;
            }
        }
        loop {
            let (level, run) = get_rl(gb, &t.rl_mpeg1);
            let mut level = level;
            let j;
            if level != 0 {
                i += run as isize;
                if i > 63 {
                    break;
                }
                j = scantable[i as usize] as usize;
                level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                level = (level - 1) | 1;
                let sb = gb.show_sbits(1);
                level = (level ^ sb) - sb;
                gb.skip(1);
            } else {
                let run = gb.get(6) as isize + 1;
                level = gb.get_sbits(8);
                if level == -128 {
                    level = gb.get(8) as i32 - 256;
                } else if level == 0 {
                    level = gb.get(8) as i32;
                }
                i += run;
                if i > 63 {
                    break;
                }
                j = scantable[i as usize] as usize;
                if level < 0 {
                    level = -level;
                    level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                    level = (level - 1) | 1;
                    level = -level;
                } else {
                    level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                    level = (level - 1) | 1;
                }
            }
            block[j] = level as i16;
            if gb.show(2) == 0b10 {
                break;
            }
        }
        gb.skip(2);
        if i > 63 {
            return AVERROR_INVALIDDATA;
        }
        self.block_last_index[n] = i as i32;
        0
    }

    /// `mpeg2_decode_block_non_intra` from mpeg12dec.c.
    fn mpeg2_decode_block_non_intra(&mut self, gb: &mut Gd, n: usize) -> i32 {
        let qscale = self.qscale;
        let quant_matrix = if n < 4 { self.inter_matrix } else { self.chroma_inter_matrix };
        let scantable = self.intra_scantable;
        let t = &self.t;
        let block = &mut self.block[n];
        let mut mismatch: i32 = 1;
        let mut i: isize = -1;
        if (gb.show(32) as i32) < 0 {
            let mut level = (3 * qscale * quant_matrix[0] as i32) >> 5;
            if gb.show(32) & 0x4000_0000 != 0 {
                level = -level;
            }
            block[0] = level as i16;
            mismatch ^= level;
            i += 1;
            gb.skip(2);
            if gb.show(2) == 0b10 {
                gb.skip(2);
                block[63] ^= (mismatch & 1) as i16;
                self.block_last_index[n] = i as i32;
                return 0;
            }
        }
        loop {
            let (level, run) = get_rl(gb, &t.rl_mpeg1);
            let mut level = level;
            let j;
            if level != 0 {
                i += run as isize;
                if i > 63 {
                    break;
                }
                j = scantable[i as usize] as usize;
                level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                let sb = gb.show_sbits(1);
                level = (level ^ sb) - sb;
                gb.skip(1);
            } else {
                let run = gb.get(6) as isize + 1;
                level = gb.get_sbits(12);
                i += run;
                if i > 63 {
                    break;
                }
                j = scantable[i as usize] as usize;
                if level < 0 {
                    level = ((-level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                    level = -level;
                } else {
                    level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                }
            }
            mismatch ^= level;
            block[j] = level as i16;
            if gb.show(2) == 0b10 {
                break;
            }
        }
        gb.skip(2);
        block[63] ^= (mismatch & 1) as i16;
        if i > 63 {
            return AVERROR_INVALIDDATA;
        }
        self.block_last_index[n] = i as i32;
        0
    }

    /// `mpeg2_decode_block_intra` from mpeg12dec.c.
    fn mpeg2_decode_block_intra(&mut self, gb: &mut Gd, n: usize) -> i32 {
        let qscale = self.qscale;
        let quant_matrix = if n < 4 { self.intra_matrix } else { self.chroma_intra_matrix };
        let component = if n < 4 { 0 } else { (n & 1) + 1 };
        let scantable = self.intra_scantable;
        let intra_vlc_format = self.intra_vlc_format;
        let intra_dc_precision = self.intra_dc_precision;

        let t = &self.t;
        let block = &mut self.block[n];

        let diff = decode_dc(gb, t, component);
        let dc = self.last_dc[component] + diff;
        self.last_dc[component] = dc;
        block[0] = (dc * (1 << (3 - intra_dc_precision))) as i16;
        let mut mismatch: i32 = block[0] as i32 ^ 1;
        let mut i = 0usize;

        loop {
            let (level, run) = if intra_vlc_format {
                get_rl(gb, &t.rl_mpeg2)
            } else {
                get_rl(gb, &t.rl_mpeg1)
            };
            let mut level = level;
            let j;
            if level == 127 {
                break;
            } else if level != 0 {
                i += run as usize;
                if i > 63 {
                    break;
                }
                j = scantable[i] as usize;
                level = (level * qscale * quant_matrix[j] as i32) >> 4;
                let sb = gb.show_sbits(1);
                level = (level ^ sb) - sb;
                gb.skip(1);
            } else {
                let run = gb.get(6) as usize + 1;
                level = gb.get_sbits(12);
                i += run;
                if i > 63 {
                    break;
                }
                j = scantable[i] as usize;
                if level < 0 {
                    level = (-level * qscale * quant_matrix[j] as i32) >> 4;
                    level = -level;
                } else {
                    level = (level * qscale * quant_matrix[j] as i32) >> 4;
                }
            }
            mismatch ^= level;
            block[j] = level as i16;
        }
        block[63] ^= (mismatch & 1) as i16;
        if i > 63 {
            return AVERROR_INVALIDDATA;
        }
        0
    }
}

// ============================================================================
// Picture buffers
// ============================================================================

const EDGE: usize = 16;

/// One decoded picture (MPVPicture + its AVFrame planes), stored with an
/// edge border so motion compensation can over-read a little.
#[derive(Clone)]
struct Pic {
    data: [Vec<u8>; 3],
    stride: [usize; 3],
    origin: [usize; 3],
    width: i32,
    height: i32,
    pts: i64,
    dummy: bool,
}

impl Pic {
    #[inline]
    fn at(&self, plane: usize, off: usize) -> u8 {
        self.data[plane].get(off).copied().unwrap_or(0)
    }
}

type PicRef = Rc<RefCell<Pic>>;

// ============================================================================
// Decoder state (Mpeg1Context + MPVContext)
// ============================================================================

struct State {
    t: Tables,

    // geometry
    width: i32,
    height: i32,
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    chroma_format: i32,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    progressive_sequence: bool,
    context_initialized: bool,
    save_chroma_format: i32,
    save_progressive_seq: bool,
    save_width: i32,
    save_height: i32,

    // sequence / picture header state
    codec_id: i32,
    aspect_ratio_info: u32,
    frame_rate_index: u32,
    frame_rate_ext: (i32, i32),
    bit_rate: i64,
    vbv_delay: i32,
    low_delay: bool,
    profile: i32,
    level: i32,
    pan_scan: (i32, i32),
    closed_gop: bool,
    sync: bool,
    tmpgexs: bool,
    pict_type: i32,
    picture_structure: i32,
    top_field_first: bool,
    frame_pred_frame_dct: bool,
    concealment_motion_vectors: bool,
    q_scale_type: bool,
    intra_vlc_format: bool,
    alternate_scan: bool,
    repeat_first_field: bool,
    chroma_420_type: bool,
    progressive_frame: bool,
    intra_dc_precision: i32,
    full_pel: [bool; 2],
    mpeg_f_code: [[i32; 2]; 2],
    first_field: bool,

    // slice / macroblock state
    qscale: i32,
    mb_x: i32,
    mb_y: i32,
    resync_mb_x: i32,
    resync_mb_y: i32,
    first_slice: bool,
    mb_intra: bool,
    mb_skipped: bool,
    mv_dir: i32,
    mv_type: i32,
    mv: [[[i32; 2]; 4]; 2],
    field_select: [[i32; 2]; 2],
    last_mv: [[[i32; 2]; 2]; 2],
    interlaced_dct: bool,
    block: [[i16; 64]; 12],
    block_last_index: [i32; 12],
    last_dc: [i32; 3],
    intra_scantable: [u8; 64],
    intra_matrix: [u16; 64],
    chroma_intra_matrix: [u16; 64],
    inter_matrix: [u16; 64],
    chroma_inter_matrix: [u16; 64],

    // pictures
    cur: Option<PicRef>,
    last: Option<PicRef>,
    next: Option<PicRef>,
    /// Presentation timestamp of the picture currently being started.
    cur_pts: i64,
    /// `mb_type` table of the current picture (persists across the two
    /// fields of a field picture, reset when a new picture starts).
    mb_type: Vec<i32>,

    // current-picture decode view (field offset / doubled stride)
    view_off: [usize; 3],
    view_ls: [usize; 3],
    dest: [usize; 3],

    // packetizer (mpegvideo_parser.c)
    parse_state: u32,
    frame_start_found: i32,
    parse_buf: Vec<u8>,
    scan_pos: usize,
    packet_start: usize,
}

impl State {
    fn new(codec_id: i32) -> Self {
        let mut s = Self {
            t: Tables::new(),
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            chroma_format: CHROMA_420,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            progressive_sequence: true,
            context_initialized: false,
            save_chroma_format: 0,
            save_progressive_seq: true,
            save_width: 0,
            save_height: 0,
            codec_id,
            aspect_ratio_info: 0,
            frame_rate_index: 0,
            frame_rate_ext: (1, 1),
            bit_rate: 0,
            vbv_delay: 0,
            low_delay: false,
            profile: 0,
            level: 0,
            pan_scan: (0, 0),
            closed_gop: false,
            sync: false,
            tmpgexs: false,
            pict_type: 0,
            picture_structure: PICT_FRAME,
            top_field_first: false,
            frame_pred_frame_dct: true,
            concealment_motion_vectors: false,
            q_scale_type: false,
            intra_vlc_format: false,
            alternate_scan: false,
            repeat_first_field: false,
            chroma_420_type: false,
            progressive_frame: true,
            intra_dc_precision: 0,
            full_pel: [false; 2],
            mpeg_f_code: [[0; 2]; 2],
            first_field: false,
            qscale: 0,
            mb_x: 0,
            mb_y: 0,
            resync_mb_x: 0,
            resync_mb_y: 0,
            first_slice: false,
            mb_intra: false,
            mb_skipped: false,
            mv_dir: 0,
            mv_type: 0,
            mv: [[[0; 2]; 4]; 2],
            field_select: [[0; 2]; 2],
            last_mv: [[[0; 2]; 2]; 2],
            interlaced_dct: false,
            block: [[0i16; 64]; 12],
            block_last_index: [-1; 12],
            last_dc: [0; 3],
            intra_scantable: [0; 64],
            intra_matrix: [0; 64],
            chroma_intra_matrix: [0; 64],
            inter_matrix: [0; 64],
            chroma_inter_matrix: [0; 64],
            cur: None,
            last: None,
            next: None,
            cur_pts: -1,
            mb_type: Vec::new(),
            view_off: [0; 3],
            view_ls: [0; 3],
            dest: [0; 3],
            parse_state: u32::MAX,
            frame_start_found: 0,
            parse_buf: Vec::new(),
            scan_pos: 0,
            packet_start: 0,
        };
        for i in 0..64 {
            s.intra_matrix[i] = MPEG1_INTRA_MATRIX[i];
            s.chroma_intra_matrix[i] = MPEG1_INTRA_MATRIX[i];
            s.inter_matrix[i] = MPEG1_DEFAULT_NON_INTRA_MATRIX[i];
            s.chroma_inter_matrix[i] = MPEG1_DEFAULT_NON_INTRA_MATRIX[i];
        }
        s.intra_scantable.copy_from_slice(&ZIGZAG_DIRECT);
        s
    }

    fn reset_pictures(&mut self) {
        self.cur = None;
        self.last = None;
        self.next = None;
        self.context_initialized = false;
        self.mb_type.clear();
    }

    fn plane_dims(&self, plane: usize, cw: i32, ch: i32) -> (usize, usize) {
        if plane == 0 {
            (cw as usize, ch as usize)
        } else {
            let w = (cw >> self.chroma_x_shift) as usize;
            let h = (ch >> self.chroma_y_shift) as usize;
            (w.max(1), h.max(1))
        }
    }

    fn alloc_pic(&self) -> Pic {
        let cw = self.mb_width * 16;
        let ch = self.mb_height * 16;
        let mut data: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut stride = [0usize; 3];
        let mut origin = [0usize; 3];
        for p in 0..3 {
            let (pw, ph) = self.plane_dims(p, cw, ch);
            let st = pw + 2 * EDGE + 8;
            stride[p] = st;
            origin[p] = EDGE * st + EDGE;
            data[p] = vec![0u8; st * (ph + 2 * EDGE)];
        }
        Pic {
            data,
            stride,
            origin,
            width: self.width,
            height: self.height,
            pts: -1,
            dummy: false,
        }
    }

    // ------------------------------------------------------------------
    // Header parsing (mpeg12dec.c)
    // ------------------------------------------------------------------

    fn mpeg1_decode_sequence(&mut self, gb: &mut Gd) -> Result<(), i32> {
        let width = gb.get(12);
        let height = gb.get(12);
        let _ = (width, height); // zero sizes are only a warning without err_recognition
        self.aspect_ratio_info = gb.get(4);
        self.frame_rate_index = gb.get(4);
        if self.frame_rate_index == 0 || self.frame_rate_index > 13 {
            self.frame_rate_index = 1;
        }
        self.bit_rate = gb.get(18) as i64 * 400;
        if check_marker(gb) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _vbv_buffer_size = gb.get(10);
        gb.get1();

        /* get matrix */
        if gb.get1() != 0 {
            load_matrix(gb, &mut self.chroma_intra_matrix, Some(&mut self.intra_matrix), true)?;
        } else {
            for i in 0..64 {
                let j = i; // idct_permutation is identity
                let v = MPEG1_INTRA_MATRIX[i];
                self.intra_matrix[j] = v;
                self.chroma_intra_matrix[j] = v;
            }
        }
        if gb.get1() != 0 {
            load_matrix(gb, &mut self.chroma_inter_matrix, Some(&mut self.inter_matrix), false)?;
        } else {
            for i in 0..64 {
                let j = i;
                let v = MPEG1_DEFAULT_NON_INTRA_MATRIX[i];
                self.inter_matrix[j] = v;
                self.chroma_inter_matrix[j] = v;
            }
        }

        if gb.show(23) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.width = width as i32;
        self.height = height as i32;

        /* We set MPEG-2 parameters so that it emulates MPEG-1. */
        self.progressive_sequence = true;
        self.progressive_frame = true;
        self.picture_structure = PICT_FRAME;
        self.first_field = false;
        self.frame_pred_frame_dct = true;
        self.chroma_format = CHROMA_420;
        self.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        Ok(())
    }

    fn mpeg_decode_sequence_extension(&mut self, gb: &mut Gd) {
        gb.skip(1); /* profile and level esc */
        self.profile = gb.get(3) as i32;
        self.level = gb.get(4) as i32;
        self.progressive_sequence = gb.get1() != 0;
        self.chroma_format = gb.get(2) as i32;
        if self.chroma_format == 0 {
            self.chroma_format = CHROMA_420;
        }
        let horiz_size_ext = gb.get(2);
        let vert_size_ext = gb.get(2);
        self.width |= (horiz_size_ext << 12) as i32;
        self.height |= (vert_size_ext << 12) as i32;
        let bit_rate_ext = gb.get(12);
        self.bit_rate += ((bit_rate_ext as i64) << 18) * 400;
        let _ = check_marker(gb);
        let _vbv = gb.get(8);
        self.low_delay = gb.get1() != 0;
        self.frame_rate_ext = ((gb.get(2) as i32) + 1, (gb.get(5) as i32) + 1);
        self.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    }

    fn mpeg_decode_sequence_display_extension(&mut self, gb: &mut Gd) {
        gb.skip(3); /* video format */
        let color_description = gb.get1();
        if color_description != 0 {
            let _ = gb.get(8); // color primaries
            let _ = gb.get(8); // transfer characteristics
            let _ = gb.get(8); // matrix coefficients
        }
        let w = gb.get(14) as i32;
        gb.skip(1); // marker
        let h = gb.get(14) as i32;
        self.pan_scan = (16 * w, 16 * h);
    }

    fn mpeg_decode_picture_display_extension(&mut self, gb: &mut Gd) {
        let mut nofco = 1;
        if self.progressive_sequence {
            if self.repeat_first_field {
                nofco += 1;
                if self.top_field_first {
                    nofco += 1;
                }
            }
        } else if self.picture_structure == PICT_FRAME {
            nofco += 1;
            if self.repeat_first_field {
                nofco += 1;
            }
        }
        for _ in 0..nofco {
            let _ = gb.get_sbits(16);
            gb.skip(1); // marker
            let _ = gb.get_sbits(16);
            gb.skip(1); // marker
        }
    }

    fn mpeg_decode_quant_matrix_extension(&mut self, gb: &mut Gd) -> Result<(), i32> {
        if gb.get1() != 0 {
            load_matrix(gb, &mut self.chroma_intra_matrix, Some(&mut self.intra_matrix), true)?;
        }
        if gb.get1() != 0 {
            load_matrix(gb, &mut self.chroma_inter_matrix, Some(&mut self.inter_matrix), false)?;
        }
        if gb.get1() != 0 {
            load_matrix(gb, &mut self.chroma_intra_matrix, None, true)?;
        }
        if gb.get1() != 0 {
            load_matrix(gb, &mut self.chroma_inter_matrix, None, false)?;
        }
        Ok(())
    }

    fn mpeg1_decode_picture(&mut self, gb: &mut Gd) -> Result<(), i32> {
        let _ref = gb.get(10); /* temporal ref */
        self.pict_type = gb.get(3) as i32;
        if self.pict_type == 0 || self.pict_type > 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.vbv_delay = gb.get(16) as i32;
        if self.pict_type == AV_PICTURE_TYPE_P || self.pict_type == AV_PICTURE_TYPE_B {
            self.full_pel[0] = gb.get1() != 0;
            let mut f_code = gb.get(3) as i32;
            f_code += (f_code == 0) as i32;
            self.mpeg_f_code[0][0] = f_code;
            self.mpeg_f_code[0][1] = f_code;
        }
        if self.pict_type == AV_PICTURE_TYPE_B {
            self.full_pel[1] = gb.get1() != 0;
            let mut f_code = gb.get(3) as i32;
            f_code += (f_code == 0) as i32;
            self.mpeg_f_code[1][0] = f_code;
            self.mpeg_f_code[1][1] = f_code;
        }
        Ok(())
    }

    fn mpeg_decode_picture_coding_extension(&mut self, gb: &mut Gd) {
        self.full_pel[0] = false;
        self.full_pel[1] = false;
        for i in 0..2 {
            for j in 0..2 {
                let mut v = gb.get(4) as i32;
                v += (v == 0) as i32;
                self.mpeg_f_code[i][j] = v;
            }
        }
        if self.pict_type == 0 && self.context_initialized {
            if self.mpeg_f_code[1][0] == 15 && self.mpeg_f_code[1][1] == 15 {
                if self.mpeg_f_code[0][0] == 15 && self.mpeg_f_code[0][1] == 15 {
                    self.pict_type = AV_PICTURE_TYPE_I;
                } else {
                    self.pict_type = AV_PICTURE_TYPE_P;
                }
            } else {
                self.pict_type = AV_PICTURE_TYPE_B;
            }
        }
        self.intra_dc_precision = gb.get(2) as i32;
        self.picture_structure = gb.get(2) as i32;
        self.top_field_first = gb.get1() != 0;
        self.frame_pred_frame_dct = gb.get1() != 0;
        self.concealment_motion_vectors = gb.get1() != 0;
        self.q_scale_type = gb.get1() != 0;
        self.intra_vlc_format = gb.get1() != 0;
        self.alternate_scan = gb.get1() != 0;
        self.repeat_first_field = gb.get1() != 0;
        self.chroma_420_type = gb.get1() != 0;
        self.progressive_frame = gb.get1() != 0;

        let scan = if self.alternate_scan {
            &ALTERNATE_VERTICAL_SCAN
        } else {
            &ZIGZAG_DIRECT
        };
        for i in 0..64 {
            self.intra_scantable[i] = scan[i];
        }

    }

    fn mpeg_decode_gop(&mut self, gb: &mut Gd) -> Result<(), i32> {
        let _tc = gb.get(25);
        self.closed_gop = gb.get1() != 0;
        let _broken_link = gb.get1();
        Ok(())
    }

    fn mpeg_decode_user_data(&mut self, buf: &[u8]) {
        if buf.len() > 29 {
            for i in 0..20 {
                if buf.len() >= i + 9 && &buf[i..i + 9] == b"\0TMPGEXS\0" {
                    self.tmpgexs = true;
                }
            }
        }
        // DTG1 / JPS3 / A/53 CC / SCTE-20 / DVD / Dish user data only feed
        // side data (AFD, stereo3d, closed captions) which the AVFrame ABI
        // here does not carry.
    }

    fn mpeg_decode_postinit(&mut self) -> Result<(), i32> {
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let new_mb_width = (self.width + 15) / 16;
        let new_mb_height = if self.codec_id == AV_CODEC_ID_MPEG2VIDEO
            && !self.progressive_sequence
        {
            (self.height + 31) / 32 * 2
        } else {
            (self.height + 15) / 16
        };
        let align = |h: i32, a: i32| (h + a - 1) / a * a;
        if !self.context_initialized
            || self.mb_width != new_mb_width
            || self.mb_height != new_mb_height
            || self.save_width != self.width
            || self.save_height != self.height
            || self.save_chroma_format != self.chroma_format
            || (self.save_progressive_seq != self.progressive_sequence
                && align(self.height, 16) != align(self.height, 32))
        {
            if self.context_initialized {
                self.reset_pictures();
            }
            self.mb_width = new_mb_width;
            self.mb_height = new_mb_height;
            self.mb_stride = new_mb_width + 1;
            match self.chroma_format {
                CHROMA_422 => {
                    self.chroma_x_shift = 1;
                    self.chroma_y_shift = 0;
                }
                CHROMA_444 => {
                    self.chroma_x_shift = 0;
                    self.chroma_y_shift = 0;
                }
                _ => {
                    self.chroma_x_shift = 1;
                    self.chroma_y_shift = 1;
                }
            }
            self.save_progressive_seq = self.progressive_sequence;
            self.save_chroma_format = self.chroma_format;
            self.save_width = self.width;
            self.save_height = self.height;
            self.mb_type = vec![0i32; (self.mb_stride * self.mb_height) as usize + 64];
            self.context_initialized = true;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Picture management (mpegpicture.c / mpegvideo_dec.c)
    // ------------------------------------------------------------------

    fn color_frame(&self, pic: &mut Pic, luma: u8) {
        let w = pic.width as usize;
        let h = pic.height as usize;
        for y in 0..h {
            let o = pic.origin[0] + y * pic.stride[0];
            pic.data[0][o..o + w].fill(luma);
        }
        let cw = (w + (1 << self.chroma_x_shift) - 1) >> self.chroma_x_shift;
        let ch = (h + (1 << self.chroma_y_shift) - 1) >> self.chroma_y_shift;
        for p in 1..3 {
            for y in 0..ch {
                let o = pic.origin[p] + y * pic.stride[p];
                pic.data[p][o..o + cw.max(1)].fill(0x80);
            }
        }
    }

    fn alloc_dummy_frames(&mut self) -> Result<(), i32> {
        if self.last.is_none() && self.pict_type != AV_PICTURE_TYPE_I {
            let mut p = self.alloc_pic();
            p.dummy = true;
            let luma_val = 0x80;
            self.color_frame(&mut p, luma_val);
            self.last = Some(Rc::new(RefCell::new(p)));
        }
        if self.next.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            let mut p = self.alloc_pic();
            p.dummy = true;
            self.color_frame(&mut p, 0x80);
            self.next = Some(Rc::new(RefCell::new(p)));
        }
        Ok(())
    }

    /// `ff_mpv_frame_start`
    fn frame_start(&mut self) -> Result<(), i32> {
        self.mb_skipped = false;
        self.cur = None;
        let mut p = self.alloc_pic();
        p.pts = self.cur_pts;
        let p = Rc::new(RefCell::new(p));
        self.cur = Some(p.clone());
        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last = self.next.take();
            self.next = Some(p);
        }
        self.alloc_dummy_frames()?;
        Ok(())
    }

    fn set_frame_view(&mut self) {
        let cur = self.cur.as_ref().unwrap().borrow();
        for p in 0..3 {
            self.view_off[p] = cur.origin[p];
            self.view_ls[p] = cur.stride[p];
        }
    }

    fn set_field_view(&mut self) {
        let bottom = self.picture_structure == PICT_BOTTOM_FIELD;
        let cur = self.cur.as_ref().unwrap().borrow();
        for p in 0..3 {
            self.view_off[p] = cur.origin[p] + if bottom { cur.stride[p] } else { 0 };
            self.view_ls[p] = cur.stride[p] * 2;
        }
    }

    /// `mpeg_field_start`
    fn field_start(&mut self, buf_size: usize) -> Result<(), i32> {
        let min_size = (self.mb_width as i64 * self.mb_height as i64 * 11) / (33 * 2 * 8);
        if min_size > buf_size as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.first_field || self.picture_structure == PICT_FRAME {
            self.frame_start()?;
            if self.picture_structure != PICT_FRAME {
                self.set_field_view();
            } else {
                self.set_frame_view();
            }
        } else {
            // second field
            if self.cur.is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.alloc_dummy_frames()?;
            self.set_field_view();
        }
        Ok(())
    }

    /// `slice_end` - returns true when a picture was output.
    fn slice_end(&mut self, out: &mut Vec<AVFrame>) -> bool {
        if !self.context_initialized || self.cur.is_none() {
            return false;
        }
        if !self.first_field && !self.first_slice {
            if self.pict_type == AV_PICTURE_TYPE_B || self.low_delay {
                let f = self.pic_to_frame(self.cur.as_ref().unwrap());
                out.push(f);
            } else if let Some(last) = &self.last {
                if !last.borrow().dummy {
                    let f = self.pic_to_frame(last);
                    out.push(f);
                }
            }
            true
        } else {
            false
        }
    }

    fn pic_to_frame(&self, pic: &PicRef) -> AVFrame {
        let pic = pic.borrow();
        let mut frame = AVFrame::new();
        let w = pic.width as usize;
        let h = pic.height as usize;
        frame.width = pic.width;
        frame.height = pic.height;
        frame.format = match self.chroma_format {
            CHROMA_422 => AV_PIX_FMT_YUV422P,
            CHROMA_444 => AV_PIX_FMT_YUV444P,
            _ => AV_PIX_FMT_YUV420P,
        };
        for p in 0..3 {
            let (pw, ph) = if p == 0 {
                (w, h)
            } else {
                (
                    ((w + (1 << self.chroma_x_shift) - 1) >> self.chroma_x_shift) as usize,
                    ((h + (1 << self.chroma_y_shift) - 1) >> self.chroma_y_shift) as usize,
                )
            };
            let pw = pw.max(1);
            let ph = ph.max(1);
            let mut plane = vec![0u8; pw * ph];
            let ls = pic.stride[p];
            let o = pic.origin[p];
            for y in 0..ph {
                for x in 0..pw {
                    plane[y * pw + x] = pic.at(p, o + y * ls + x);
                }
            }
            frame.buf[p] = Some(AVBuffer::from_bytes(&plane));
            frame.linesize[p] = pw as i32;
        }
        frame.pts = pic.pts;
        frame
    }
}

fn check_marker(gb: &mut Gd) -> u32 {
    gb.get1()
}



fn mpeg_get_qscale(gb: &mut Gd, q_scale_type: bool) -> i32 {
    let q = gb.get(5) as usize;
    if q_scale_type {
        MPEG2_NON_LINEAR_QSCALE[q] as i32
    } else {
        (q as i32) << 1
    }
}

fn load_matrix(
    gb: &mut Gd,
    matrix0: &mut [u16; 64],
    matrix1: Option<&mut [u16; 64]>,
    intra: bool,
) -> Result<(), i32> {
    let mut m1 = matrix1;
    for i in 0..64 {
        let j = ZIGZAG_DIRECT[i] as usize;
        let mut v = gb.get(8) as u16;
        if v == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if intra && i == 0 && v != 8 {
            v = 8;
        }
        matrix0[j] = v;
        if let Some(m) = m1.as_deref_mut() {
            m[j] = v;
        }
    }
    Ok(())
}

// ============================================================================
// Slice and macroblock layer (mpeg12dec.c)
// ============================================================================

impl State {
    fn mpeg_decode_motion(&mut self, gb: &mut Gd, fcode: i32, pred: i32) -> i32 {
        let code = get_vlc(gb, &self.t.mv);
        if code == 0 {
            return pred;
        }
        if code < 0 {
            return 0xffff;
        }
        let sign = gb.get1();
        let shift = fcode - 1;
        let mut val = code;
        if shift > 0 {
            val = (val - 1) << shift;
            val |= gb.get(shift as u32) as i32;
            val += 1;
        }
        if sign != 0 {
            val = -val;
        }
        val += pred;
        sign_extend(val, 5 + shift)
    }

    fn mpeg_decode_mb(&mut self, gb: &mut Gd, mb_skip_run: &mut i32) -> i32 {
        let mb_block_count = 4 + (1usize << self.chroma_format);
        let mb_xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;

        let skip = *mb_skip_run;
        *mb_skip_run -= 1;
        if skip != 0 {
            if self.pict_type == AV_PICTURE_TYPE_P {
                self.mb_skipped = true;
                if mb_xy < self.mb_type.len() {
                    self.mb_type[mb_xy] = MB_TYPE_SKIP | MB_TYPE_FORWARD_MV | MB_TYPE_16X16;
                }
            } else {
                let mut mb_type = if self.mb_x > 0 {
                    self.mb_type.get(mb_xy.wrapping_sub(1)).copied().unwrap_or(0)
                } else {
                    let idx = (self.mb_width + (self.mb_y - 1) * self.mb_stride - 1) as isize;
                    if idx >= 0 {
                        self.mb_type.get(idx as usize).copied().unwrap_or(0)
                    } else {
                        0
                    }
                };
                if mb_type & 7 != 0 {
                    return AVERROR_INVALIDDATA;
                }
                mb_type |= MB_TYPE_SKIP;
                if mb_xy < self.mb_type.len() {
                    self.mb_type[mb_xy] = mb_type;
                }
                let mv = &self.mv;
                if (mv[0][0][0] | mv[0][0][1] | mv[1][0][0] | mv[1][0][1]) == 0 {
                    self.mb_skipped = true;
                }
            }
            return 0;
        }

        let mut mb_type: i32;
        match self.pict_type {
            AV_PICTURE_TYPE_I => {
                if gb.get1() == 0 {
                    if gb.get1() == 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    mb_type = MB_TYPE_QUANT | MB_TYPE_INTRA;
                } else {
                    mb_type = MB_TYPE_INTRA;
                }
            }
            AV_PICTURE_TYPE_P => {
                mb_type = get_vlc(gb, &self.t.mb_ptype);
                if mb_type < 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
            _ => {
                mb_type = get_vlc(gb, &self.t.mb_btype);
                if mb_type < 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
        }

        if mb_type & 7 != 0 {
            // intra
            self.clear_blocks(0, 6);
            if self.chroma_y_shift == 0 {
                self.clear_blocks(6, 6);
            }

            if self.picture_structure == PICT_FRAME && !self.frame_pred_frame_dct {
                self.interlaced_dct = gb.get1() != 0;
            }

            if mb_type & MB_TYPE_QUANT != 0 {
                self.qscale = mpeg_get_qscale(gb, self.q_scale_type);
            }

            if self.concealment_motion_vectors {
                if self.picture_structure != PICT_FRAME {
                    gb.get1(); /* field select */
                }
                let (fc0, fc1) = (self.mpeg_f_code[0][0], self.mpeg_f_code[0][1]);
                self.mv[0][0][0] = self.mpeg_decode_motion(gb, fc0, self.last_mv[0][0][0]);
                self.last_mv[0][0][0] = self.mv[0][0][0];
                self.last_mv[0][1][0] = self.mv[0][0][0];
                self.mv[0][0][1] = self.mpeg_decode_motion(gb, fc1, self.last_mv[0][0][1]);
                self.last_mv[0][0][1] = self.mv[0][0][1];
                self.last_mv[0][1][1] = self.mv[0][0][1];
                check_marker(gb);
            } else {
                self.last_mv = [[[0; 2]; 2]; 2];
            }
            self.mb_intra = true;

            if self.codec_id == AV_CODEC_ID_MPEG2VIDEO {
                for i in 0..mb_block_count {
                    if self.mpeg2_decode_block_intra(gb, i) < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            } else {
                for i in 0..6 {
                    let ret = mpeg1_decode_block_intra(
                        gb,
                        &self.t,
                        &self.intra_matrix,
                        &self.intra_scantable,
                        &mut self.last_dc,
                        &mut self.block[i],
                        i,
                        self.qscale,
                    );
                    if ret < 0 {
                        return ret;
                    }
                }
            }
        } else {
            if mb_type & MB_TYPE_ZERO_MV != 0 {
                self.mv_dir = MV_DIR_FORWARD;
                if self.picture_structure == PICT_FRAME {
                    if !self.frame_pred_frame_dct {
                        self.interlaced_dct = gb.get1() != 0;
                    }
                    self.mv_type = MV_TYPE_16X16;
                } else {
                    self.mv_type = MV_TYPE_FIELD;
                    mb_type |= MB_TYPE_INTERLACED;
                    self.field_select[0][0] = self.picture_structure - 1;
                }
                if mb_type & MB_TYPE_QUANT != 0 {
                    self.qscale = mpeg_get_qscale(gb, self.q_scale_type);
                }
                self.last_mv[0][0] = [0, 0];
                self.last_mv[0][1] = [0, 0];
                self.mv[0][0] = [0, 0];
            } else {
                let motion_type;
                if self.picture_structure == PICT_FRAME && self.frame_pred_frame_dct {
                    motion_type = 2; // MT_FRAME
                } else {
                    motion_type = gb.get(2) as i32;
                    if self.picture_structure == PICT_FRAME && mb_type & MB_TYPE_CBP != 0 {
                        self.interlaced_dct = gb.get1() != 0;
                    }
                }
                if mb_type & MB_TYPE_QUANT != 0 {
                    self.qscale = mpeg_get_qscale(gb, self.q_scale_type);
                }
                self.mv_dir = (mb_type >> 12) & (MV_DIR_FORWARD | MV_DIR_BACKWARD);
                match motion_type {
                    2 => {
                        // MT_FRAME (or MT_16X8)
                        if self.picture_structure == PICT_FRAME {
                            mb_type |= MB_TYPE_16X16;
                            self.mv_type = MV_TYPE_16X16;
                            for i in 0..2usize {
                                if has_mv(mb_type, i) {
                                    let (fc0, fc1) = (self.mpeg_f_code[i][0], self.mpeg_f_code[i][1]);
                                    self.mv[i][0][0] = self.mpeg_decode_motion(gb, fc0, self.last_mv[i][0][0]);
                                    self.last_mv[i][0][0] = self.mv[i][0][0];
                                    self.last_mv[i][1][0] = self.mv[i][0][0];
                                    self.mv[i][0][1] = self.mpeg_decode_motion(gb, fc1, self.last_mv[i][0][1]);
                                    self.last_mv[i][0][1] = self.mv[i][0][1];
                                    self.last_mv[i][1][1] = self.mv[i][0][1];
                                    if self.full_pel[i] {
                                        self.mv[i][0][0] *= 2;
                                        self.mv[i][0][1] *= 2;
                                    }
                                }
                            }
                        } else {
                            mb_type |= MB_TYPE_16X8 | MB_TYPE_INTERLACED;
                            self.mv_type = MV_TYPE_16X8;
                            for i in 0..2usize {
                                if has_mv(mb_type, i) {
                                    for j in 0..2usize {
                                        self.field_select[i][j] = gb.get1() as i32;
                                        for k in 0..2usize {
                                            let val = self.mpeg_decode_motion(
                                                gb,
                                                self.mpeg_f_code[i][k],
                                                self.last_mv[i][j][k],
                                            );
                                            self.last_mv[i][j][k] = val;
                                            self.mv[i][j][k] = val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    1 => {
                        // MT_FIELD
                        self.mv_type = MV_TYPE_FIELD;
                        if self.picture_structure == PICT_FRAME {
                            mb_type |= MB_TYPE_16X8 | MB_TYPE_INTERLACED;
                            for i in 0..2usize {
                                if has_mv(mb_type, i) {
                                    for j in 0..2usize {
                                        self.field_select[i][j] = gb.get1() as i32;
                                        let v = self.mpeg_decode_motion(gb, self.mpeg_f_code[i][0], self.last_mv[i][j][0]);
                                        self.last_mv[i][j][0] = v;
                                        self.mv[i][j][0] = v;
                                        let v = self.mpeg_decode_motion(gb, self.mpeg_f_code[i][1], self.last_mv[i][j][1] >> 1);
                                        self.last_mv[i][j][1] = 2 * v;
                                        self.mv[i][j][1] = v;
                                    }
                                }
                            }
                        } else {
                            mb_type |= MB_TYPE_16X16 | MB_TYPE_INTERLACED;
                            for i in 0..2usize {
                                if has_mv(mb_type, i) {
                                    self.field_select[i][0] = gb.get1() as i32;
                                    for k in 0..2usize {
                                        let val = self.mpeg_decode_motion(
                                            gb,
                                            self.mpeg_f_code[i][k],
                                            self.last_mv[i][0][k],
                                        );
                                        self.last_mv[i][0][k] = val;
                                        self.last_mv[i][1][k] = val;
                                        self.mv[i][0][k] = val;
                                    }
                                }
                            }
                        }
                    }
                    3 => {
                        // MT_DMV
                        if self.progressive_sequence {
                            return AVERROR_INVALIDDATA;
                        }
                        self.mv_type = MV_TYPE_DMV;
                        for i in 0..2usize {
                            if has_mv(mb_type, i) {
                                let my_shift = (self.picture_structure == PICT_FRAME) as i32;
                                let mx = self.mpeg_decode_motion(gb, self.mpeg_f_code[i][0], self.last_mv[i][0][0]);
                                self.last_mv[i][0][0] = mx;
                                self.last_mv[i][1][0] = mx;
                                let dmx = get_dmv(gb);
                                let my = self.mpeg_decode_motion(gb, self.mpeg_f_code[i][1], self.last_mv[i][0][1] >> my_shift);
                                let dmy = get_dmv(gb);
                                self.last_mv[i][0][1] = my * (1 << my_shift);
                                self.last_mv[i][1][1] = my * (1 << my_shift);
                                self.mv[i][0][0] = mx;
                                self.mv[i][0][1] = my;
                                self.mv[i][1][0] = mx;
                                self.mv[i][1][1] = my;
                                if self.picture_structure == PICT_FRAME {
                                    mb_type |= MB_TYPE_16X16 | MB_TYPE_INTERLACED;
                                    let mut m = if self.top_field_first { 1 } else { 3 };
                                    self.mv[i][2][0] = ((mx * m + (mx > 0) as i32) >> 1) + dmx;
                                    self.mv[i][2][1] = ((my * m + (my > 0) as i32) >> 1) + dmy - 1;
                                    m = 4 - m;
                                    self.mv[i][3][0] = ((mx * m + (mx > 0) as i32) >> 1) + dmx;
                                    self.mv[i][3][1] = ((my * m + (my > 0) as i32) >> 1) + dmy + 1;
                                } else {
                                    mb_type |= MB_TYPE_16X16;
                                    self.mv[i][2][0] = ((mx + (mx > 0) as i32) >> 1) + dmx;
                                    self.mv[i][2][1] = ((my + (my > 0) as i32) >> 1) + dmy;
                                    if self.picture_structure == PICT_TOP_FIELD {
                                        self.mv[i][2][1] -= 1;
                                    } else {
                                        self.mv[i][2][1] += 1;
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }

            self.mb_intra = false;
            self.last_dc = [
                128 << self.intra_dc_precision,
                128 << self.intra_dc_precision,
                128 << self.intra_dc_precision,
            ];
            if mb_type & MB_TYPE_CBP != 0 {
                self.clear_blocks(0, 6);
                let mut cbp = get_vlc(gb, &self.t.mb_pat);
                if mb_block_count > 6 {
                    cbp *= 1 << (mb_block_count - 6);
                    cbp |= gb.get((mb_block_count - 6) as u32) as i32;
                    self.clear_blocks(6, 6);
                }
                if cbp <= 0 {
                    return AVERROR_INVALIDDATA;
                }
                if self.codec_id == AV_CODEC_ID_MPEG2VIDEO {
                    cbp <<= 12 - mb_block_count;
                    for i in 0..mb_block_count {
                        if cbp & (1 << 11) != 0 {
                            if self.mpeg2_decode_block_non_intra(gb, i) < 0 {
                                return AVERROR_INVALIDDATA;
                            }
                        } else {
                            self.block_last_index[i] = -1;
                        }
                        cbp += cbp;
                    }
                } else {
                    for i in 0..6 {
                        if cbp & 32 != 0 {
                            if self.mpeg1_decode_block_inter(gb, i) < 0 {
                                return AVERROR_INVALIDDATA;
                            }
                        } else {
                            self.block_last_index[i] = -1;
                        }
                        cbp += cbp;
                    }
                }
            } else {
                for i in 0..12 {
                    self.block_last_index[i] = -1;
                }
            }
        }

        if mb_xy < self.mb_type.len() {
            self.mb_type[mb_xy] = mb_type;
        }
        0
    }

    fn clear_blocks(&mut self, start: usize, count: usize) {
        for b in start..(start + count).min(12) {
            self.block[b] = [0i16; 64];
        }
    }

    fn slice_eos(&self, gb: &Gd) -> Result<usize, i32> {
        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        Ok(gb.index.saturating_sub(1) / 8)
    }

    fn mpeg_decode_slice(&mut self, mb_y: i32, buf: &[u8]) -> Result<usize, i32> {

        self.resync_mb_x = -1;
        self.resync_mb_y = -1;
        if mb_y >= self.mb_height {
            return Err(AVERROR_INVALIDDATA);
        }
        let field_pic = self.picture_structure != PICT_FRAME;
        let mut gb = Gd::new(buf);

        if self.codec_id != AV_CODEC_ID_MPEG1VIDEO && self.mb_height > 2800 / 16 {
            gb.skip(3);
        }
        self.interlaced_dct = false;
        self.qscale = mpeg_get_qscale(&mut gb, self.q_scale_type);
        if self.qscale == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // extra slice info: 1-bits terminated by a 0
        if gb.bits_left() > 0 {
            loop {
                if gb.get1() == 0 {
                    break;
                }
                if gb.bits_left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        self.mb_x = 0;
        while gb.bits_left() > 0 {
            let code = get_vlc(&mut gb, &self.t.mbincr);
            if code < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if code >= 33 {
                if code == 33 {
                    self.mb_x += 33;
                }
                // otherwise stuffing
            } else {
                self.mb_x += code;
                break;
            }
        }
        if self.mb_x >= self.mb_width {
            return Err(AVERROR_INVALIDDATA);
        }
        self.resync_mb_x = self.mb_x;
        self.resync_mb_y = mb_y;
        self.mb_y = mb_y;
        let dc = 128 << self.intra_dc_precision;
        self.last_dc = [dc, dc, dc];
        self.last_mv = [[[0; 2]; 2]; 2];

        let mut mb_skip_run: i32 = 0;
        loop {
            let ret = self.mpeg_decode_mb(&mut gb, &mut mb_skip_run);
            if ret < 0 {
                return Err(ret);
            }

            self.dest_compute();
            self.reconstruct_mb();

            self.mb_x += 1;
            if self.mb_x >= self.mb_width {
                self.mb_x = 0;
                self.mb_y += 1 << (field_pic as i32);
                if self.mb_y >= self.mb_height {
                    let left = gb.bits_left();
                    let mut is_d10 = self.chroma_format == CHROMA_422
                        && self.pict_type == AV_PICTURE_TYPE_I
                        && self.profile == 0
                        && self.level == 5
                        && self.intra_dc_precision == 2
                        && self.q_scale_type
                        && !self.alternate_scan
                        && !self.progressive_frame;
                    if left >= 32 && !is_d10 {
                        let mut g2 = gb.clone();
                        g2.align();
                        if g2.show(24) == 0x060E2B {
                            is_d10 = true;
                        }
                        if left > 32 && g2.show(32) == 0x201 {
                            return self.slice_eos(&gb);
                        }
                    }
                    if left < 0
                        || (left != 0 && gb.show(left.min(23) as u32) != 0 && !is_d10)
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    return self.slice_eos(&gb);
                }
                let left = gb.bits_left();
                if self.mb_y >= (self.height + 15) >> 4
                    && !self.progressive_sequence
                    && left <= 25
                    && left >= 0
                    && mb_skip_run == -1
                    && (left == 0 || gb.show(left as u32) == 0)
                {
                    return self.slice_eos(&gb);
                }
            }

            if mb_skip_run == -1 {
                mb_skip_run = 0;
                loop {
                    let code = get_vlc(&mut gb, &self.t.mbincr);
                    if code < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if code >= 33 {
                        if code == 33 {
                            mb_skip_run += 33;
                        } else if code == 35 {
                            if mb_skip_run != 0 || gb.show(15) != 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            return self.slice_eos(&gb);
                        }
                        // stuffing
                    } else {
                        mb_skip_run += code;
                        break;
                    }
                }
                if mb_skip_run != 0 {
                    if self.pict_type == AV_PICTURE_TYPE_I {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.mb_intra = false;
                    for i in 0..12 {
                        self.block_last_index[i] = -1;
                    }
                    let dc = 128 << self.intra_dc_precision;
                    self.last_dc = [dc, dc, dc];
                    if self.picture_structure == PICT_FRAME {
                        self.mv_type = MV_TYPE_16X16;
                    } else {
                        self.mv_type = MV_TYPE_FIELD;
                    }
                    if self.pict_type == AV_PICTURE_TYPE_P {
                        self.mv_dir = MV_DIR_FORWARD;
                        self.mv[0][0] = [0, 0];
                        self.last_mv[0][0] = [0, 0];
                        self.last_mv[0][1] = [0, 0];
                        self.field_select[0][0] = (self.picture_structure - 1) & 1;
                    } else {
                        self.mv[0][0] = self.last_mv[0][0];
                        self.mv[1][0] = self.last_mv[1][0];
                        self.field_select[0][0] = (self.picture_structure - 1) & 1;
                        self.field_select[1][0] = (self.picture_structure - 1) & 1;
                    }
                }
            }
        }
    }
}

fn get_dmv(gb: &mut Gd) -> i32 {
    if gb.get1() != 0 {
        1 - ((gb.get1() as i32) << 1)
    } else {
        0
    }
}

// ============================================================================
// Motion compensation (mpegvideo_motion.c, MPEG-1/2 paths)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum PixOp {
    Put,
    Avg,
}

/// `pix_op[dxy](dst, src, stride, h)` for 8-bit pixels. The source is staged
/// in a tightly packed buffer (stride = width + 1) by the caller.
#[allow(clippy::too_many_arguments)]
fn pix_op(
    op: PixOp,
    width: usize,
    dxy: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_ls: usize,
    h: usize,
) {
    for y in 0..h {
        let d = dst_off + y * dst_ls;
        let s = y * src_ls;
        for x in 0..width {
            let v = match dxy {
                0 => src[s + x],
                1 => ((src[s + x] as u32 + src[s + x + 1] as u32 + 1) >> 1) as u8,
                2 => ((src[s + x] as u32 + src[s + src_ls + x] as u32 + 1) >> 1) as u8,
                _ => {
                    ((src[s + x] as u32
                        + src[s + x + 1] as u32
                        + src[s + src_ls + x] as u32
                        + src[s + src_ls + x + 1] as u32
                        + 2)
                        >> 2) as u8
                }
            };
            if let Some(slot) = dst.get_mut(d + x) {
                *slot = match op {
                    PixOp::Avg => ((*slot as u32 + v as u32 + 1) >> 1) as u8,
                    PixOp::Put => v,
                };
            }
        }
    }
}

impl State {
    fn v_edge_pos(&self) -> i32 {
        if self.picture_structure == PICT_FRAME {
            self.mb_height * 16
        } else {
            self.mb_height * 8
        }
    }

    /// `mpeg_motion_internal` (is_mpeg12 path only).
    #[allow(clippy::too_many_arguments)]
    fn mc_motion(
        &mut self,
        dir: usize,
        op: PixOp,
        field_based: bool,
        bottom_field: bool,
        field_select: bool,
        motion_x: i32,
        motion_y: i32,
        h: i32,
        is_16x8: bool,
        mb_y: i32,
        use_cur: bool,
        extra_rows: i32,
    ) {
        let frame_ls = self.cur.as_ref().unwrap().borrow().stride;
        let view_ls = self.view_ls;
        let h_edge_pos = self.mb_width * 16;
        let v_edge_pos = self.v_edge_pos() >> (field_based as i32);
        let block_y_half = (field_based as i32) | (is_16x8 as i32);
        let mc_ls_y = view_ls[0] << (field_based as usize);
        let mc_ls_uv = view_ls[1] << (field_based as usize);

        let dxy = (((motion_y & 1) << 1) | (motion_x & 1)) as usize;
        let src_x = self.mb_x * 16 + (motion_x >> 1);
        let src_y = (mb_y << (4 - block_y_half)) + (motion_y >> 1);

        let (uvdxy, uvsrc_x, uvsrc_y);
        if self.chroma_y_shift == 1 {
            let mx = motion_x / 2;
            let my = motion_y / 2;
            uvdxy = (((my & 1) << 1) | (mx & 1)) as usize;
            uvsrc_x = self.mb_x * 8 + (mx >> 1);
            uvsrc_y = (mb_y << (3 - block_y_half)) + (my >> 1);
        } else if self.chroma_x_shift == 1 {
            let mx = motion_x / 2;
            uvdxy = (((motion_y & 1) << 1) | (mx & 1)) as usize;
            uvsrc_x = self.mb_x * 8 + (mx >> 1);
            uvsrc_y = src_y;
        } else {
            uvdxy = dxy;
            uvsrc_x = src_x;
            uvsrc_y = src_y;
        }

        if (src_x as u32) >= (h_edge_pos - (motion_x & 1) - 15).max(0) as u32 {
            return;
        }
        if (src_y as u32) >= (v_edge_pos - (motion_y & 1) - h + 1).max(0) as u32 {
            return;
        }

        let refpic = if use_cur {
            self.cur.clone().unwrap()
        } else if dir == 0 {
            match self.last.clone() {
                Some(p) => p,
                None => return,
            }
        } else {
            match self.next.clone() {
                Some(p) => p,
                None => return,
            }
        };

        let src_off_y = refpic.borrow().origin[0]
            + src_y as usize * mc_ls_y
            + src_x as usize
            + if field_select { frame_ls[0] } else { 0 };
        let src_off_u = refpic.borrow().origin[1]
            + uvsrc_y as usize * mc_ls_uv
            + uvsrc_x as usize
            + if field_select { frame_ls[1] } else { 0 };
        let src_off_v = refpic.borrow().origin[2]
            + uvsrc_y as usize * mc_ls_uv
            + uvsrc_x as usize
            + if field_select { frame_ls[2] } else { 0 };

        let hw = 16usize;
        let hh = h as usize;
        let w_uv = 16usize >> self.chroma_x_shift;
        let h_uv = (h >> self.chroma_y_shift) as usize;

        // Stage the source window so reads/writes never alias.
        let mut tmp_y = vec![0u8; (hw + 1) * (hh + 1)];
        let mut tmp_u = vec![0u8; (w_uv + 1) * (h_uv + 1)];
        let mut tmp_v = vec![0u8; (w_uv + 1) * (h_uv + 1)];
        {
            let rp = refpic.borrow();
            for r in 0..=hh {
                for c in 0..=hw {
                    tmp_y[r * (hw + 1) + c] = rp.at(0, src_off_y + r * mc_ls_y + c);
                }
            }
            for r in 0..=h_uv {
                for c in 0..=w_uv {
                    tmp_u[r * (w_uv + 1) + c] = rp.at(1, src_off_u + r * mc_ls_uv + c);
                    tmp_v[r * (w_uv + 1) + c] = rp.at(2, src_off_v + r * mc_ls_uv + c);
                }
            }
        }

        let mut dest = self.dest;
        if bottom_field {
            for p in 0..3 {
                dest[p] += frame_ls[p];
            }
        }
        if extra_rows != 0 {
            dest[0] += extra_rows as usize * frame_ls[0];
            dest[1] += ((extra_rows >> self.chroma_y_shift) as usize) * frame_ls[1];
            dest[2] += ((extra_rows >> self.chroma_y_shift) as usize) * frame_ls[2];
        }

        let cur = self.cur.clone().unwrap();
        let mut c = cur.borrow_mut();
        pix_op(op, hw, dxy, &mut c.data[0], dest[0], mc_ls_y, &tmp_y, hw + 1, hh);
        pix_op(op, w_uv, uvdxy, &mut c.data[1], dest[1], mc_ls_uv, &tmp_u, w_uv + 1, h_uv);
        pix_op(op, w_uv, uvdxy, &mut c.data[2], dest[2], mc_ls_uv, &tmp_v, w_uv + 1, h_uv);
    }

    /// `mpv_motion_internal` for the MPEG-1/2 motion types.
    fn motion(&mut self, dir: usize, mut op: PixOp) {

        match self.mv_type {
            MV_TYPE_16X16 => {
                self.mc_motion(
                    dir, op, false, false, false, self.mv[dir][0][0], self.mv[dir][0][1], 16, false,
                    self.mb_y, false, 0,
                );
            }
            MV_TYPE_16X8 => {
                for i in 0..2usize {
                    let fs = self.field_select[dir][i] != 0;
                    let use_cur = self.picture_structure != self.field_select[dir][i] + 1
                        && self.pict_type != AV_PICTURE_TYPE_B
                        && !self.first_field;
                    let (mx, my) = (self.mv[dir][i][0], self.mv[dir][i][1]);
                    let mb_y = (self.mb_y & !1) + i as i32;
                    self.mc_motion(dir, op, false, false, fs, mx, my, 8, true, mb_y, use_cur, 16 * i as i32);
                }
            }
            MV_TYPE_FIELD => {
                if self.picture_structure == PICT_FRAME {
                    for i in 0..2usize {
                        let fs = self.field_select[dir][i] != 0;
                        let (mx, my) = (self.mv[dir][i][0], self.mv[dir][i][1]);
                        self.mc_motion(dir, op, true, i == 1, fs, mx, my, 8, false, self.mb_y, false, 0);
                    }
                } else {
                    let fs = self.field_select[dir][0] != 0;
                    let use_cur = self.picture_structure != self.field_select[dir][0] + 1
                        && self.pict_type != AV_PICTURE_TYPE_B
                        && !self.first_field;
                    let (mx, my) = (self.mv[dir][0][0], self.mv[dir][0][1]);
                    self.mc_motion(dir, op, false, false, fs, mx, my, 16, false, self.mb_y >> 1, use_cur, 0);
                }
            }
            MV_TYPE_DMV => {
                if self.picture_structure == PICT_FRAME {
                    for i in 0..2usize {
                        for j in 0..2usize {
                            let fs = (j ^ i) != 0;
                            let (mx, my) = (self.mv[dir][2 * i + j][0], self.mv[dir][2 * i + j][1]);
                            self.mc_motion(dir, op, true, j == 1, fs, mx, my, 8, false, self.mb_y, false, 0);
                        }
                        op = PixOp::Avg;
                    }
                } else {
                    for i in 0..2usize {
                        let fs = self.picture_structure != i as i32 + 1;
                        let use_cur = i == 1 && !self.first_field;
                        let (mx, my) = (self.mv[dir][2 * i][0], self.mv[dir][2 * i][1]);
                        self.mc_motion(dir, op, false, false, fs, mx, my, 16, false, self.mb_y >> 1, use_cur, 0);
                        op = PixOp::Avg;
                    }
                }
            }
            _ => {}
        }
    }

    fn dest_compute(&mut self) {
        let row = if self.picture_structure == PICT_FRAME {
            self.mb_y
        } else {
            self.mb_y >> 1
        };
        let y = row as usize * 16;
        self.dest[0] = self.view_off[0] + y * self.view_ls[0] + self.mb_x as usize * 16;
        let cx = (self.mb_x as usize * 16) >> self.chroma_x_shift;
        let cy = y >> self.chroma_y_shift;
        self.dest[1] = self.view_off[1] + cy * self.view_ls[1] + cx;
        self.dest[2] = self.view_off[2] + cy * self.view_ls[2] + cx;
    }

    fn dct_dest(&self, i: usize) -> (usize, usize, usize) {
        let ls = self.view_ls;
        let interlaced = self.interlaced_dct;
        let dct_linesize = ls[0] << (interlaced as usize);
        let dct_offset = if interlaced { ls[0] } else { ls[0] * 8 };
        match i {
            0..=3 => {
                let off = self.dest[0] + (i & 1) * 8 + (i >> 1) * dct_offset;
                (0, off, dct_linesize)
            }
            _ => {
                if self.chroma_y_shift == 1 {
                    let plane = 1 + (i - 4);
                    (plane, self.dest[plane], ls[1])
                } else {
                    let k = i - 4;
                    let plane = 1 + (k & 1);
                    let cl = ls[1] << (interlaced as usize);
                    let co = if interlaced { ls[1] } else { ls[1] * 8 };
                    let off = self.dest[plane] + ((k >> 1) & 1) * co + (k >> 2) * 8;
                    (plane, off, cl)
                }
            }
        }
    }

    fn dct_put_add(&mut self, i: usize, add: bool) {
        let (plane, off, ls) = self.dct_dest(i);
        let block = self.block[i];
        let cur = self.cur.clone().unwrap();
        let mut c = cur.borrow_mut();
        let data = &mut c.data[plane];
        let mut tile = [0u8; 64];
        if add {
            for r in 0..8 {
                let o = off + r * ls;
                for x in 0..8 {
                    tile[r * 8 + x] = data.get(o + x).copied().unwrap_or(0);
                }
            }
            idct_add(&mut tile, 8, &block);
        } else {
            idct_put(&mut tile, 8, &block);
        }
        for r in 0..8 {
            let o = off + r * ls;
            for x in 0..8 {
                if let Some(slot) = data.get_mut(o + x) {
                    *slot = tile[r * 8 + x];
                }
            }
        }
    }

    /// `ff_mpv_reconstruct_mb` for MPEG-1/2 (is_mpeg12).
    fn reconstruct_mb(&mut self) {
        let mb_block_count = (4 + (1usize << self.chroma_format)).min(12);
        if !self.mb_intra {
            let mut op = PixOp::Put;
            if self.mv_dir & MV_DIR_FORWARD != 0 {
                self.motion(0, op);
                op = PixOp::Avg;
            }
            if self.mv_dir & MV_DIR_BACKWARD != 0 {
                self.motion(1, op);
            }
            for i in 0..mb_block_count {
                if self.block_last_index[i] >= 0 {
                    self.dct_put_add(i, true);
                }
            }
        } else {
            for i in 0..mb_block_count {
                self.dct_put_add(i, false);
            }
        }
    }
}

// ============================================================================
// Start-code scanning and chunk decoding (mpeg12dec.c decode_chunks)
// ============================================================================

/// `avpriv_find_start_code` (libavcodec/utils.c), safe version.
fn find_start_code(buf: &[u8], mut p: usize, state: &mut u32) -> usize {
    let end = buf.len();
    if p >= end {
        return end;
    }
    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        *state = tmp.wrapping_add(buf[p] as u32);
        p += 1;
        if tmp == 0x100 || p == end {
            return p;
        }
    }
    while p < end {
        if buf[p - 1] > 1 {
            p += 3;
        } else if buf[p - 2] != 0 {
            p += 2;
        } else if buf[p - 3] != 0 || buf[p - 1] != 1 {
            p += 1;
        } else {
            p += 1;
            break;
        }
    }
    let p = p.min(end);
    if p < 4 {
        return end;
    }
    let p = p - 4;
    *state = u32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
    p + 4
}

/// `mpeg1_find_frame_end` (libavcodec/mpegvideo_parser.c), the packet
/// splitting state machine only. The returned index may be negative: like
/// FFmpeg's `ff_combine_frame` overread handling, the boundary then lies a
/// few bytes before the scanned region (a start code split across packets).
fn find_frame_end(buf: &[u8], state: &mut u32, frame_start_found: &mut i32) -> Option<i64> {
    if buf.is_empty() {
        return Some(0);
    }
    let mut i = 0usize;
    while i < buf.len() {
        if *frame_start_found & 1 != 0 {
            if *state == EXT_START_CODE && (buf[i] & 0xF0) != 0x80 {
                *frame_start_found -= 1;
            } else if *state == EXT_START_CODE + 2 {
                if (buf[i] & 3) == 3 {
                    *frame_start_found = 0;
                } else {
                    *frame_start_found = (*frame_start_found + 1) & 3;
                }
            }
            *state += 1;
            i += 1;
        } else {
            let after = find_start_code(buf, i, state);
            i = after - 1;
            if *frame_start_found == 0
                && *state >= SLICE_MIN_START_CODE
                && *state <= SLICE_MAX_START_CODE
            {
                i += 1;
                *frame_start_found = 4;
            }
            if *state == SEQ_END_CODE {
                *frame_start_found = 0;
                *state = u32::MAX;
                return Some(i as i64 + 1);
            }
            if *frame_start_found == 2 && *state == SEQ_START_CODE {
                *frame_start_found = 0;
            }
            if *frame_start_found < 4 && *state == EXT_START_CODE {
                *frame_start_found += 1;
            }
            if *frame_start_found == 4 && (*state & 0xFFFF_FF00) == 0x100 {
                if *state < SLICE_MIN_START_CODE || *state > SLICE_MAX_START_CODE {
                    *frame_start_found = 0;
                    *state = u32::MAX;
                    return Some(i as i64 - 3);
                }
            }
            i += 1;
        }
    }
    None
}

impl State {
    /// Buffer input like the mpegvideo parser and return complete packets.
    fn feed_parser(&mut self, data: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        self.parse_buf.extend_from_slice(data);
        loop {
            if self.scan_pos >= self.parse_buf.len() {
                break;
            }
            let from = self.scan_pos;
            let n = find_frame_end(
                &self.parse_buf[from..],
                &mut self.parse_state,
                &mut self.frame_start_found,
            );
            match n {
                Some(n) => {
                    let abs = (from as i64 + n).max(self.packet_start as i64) as usize;
                    if abs == self.packet_start && n <= 0 {
                        // Boundary at the packet start with no data: rescan
                        // from the start code prefix (state was reset).
                        continue;
                    }
                    out.push(self.parse_buf[self.packet_start..abs].to_vec());
                    self.packet_start = abs;
                    self.scan_pos = abs;
                }
                None => {
                    self.scan_pos = self.parse_buf.len();
                    break;
                }
            }
        }
        if self.packet_start > 0 {
            let cut = self.packet_start;
            self.parse_buf.drain(..cut);
            self.scan_pos -= cut;
            self.packet_start = 0;
        }
        out
    }

    fn flush_parser(&mut self) -> Option<Vec<u8>> {
        if self.parse_buf.is_empty() {
            None
        } else {
            let pkt = std::mem::take(&mut self.parse_buf);
            self.scan_pos = 0;
            self.packet_start = 0;
            Some(pkt)
        }
    }

    fn flush_delayed(&mut self, out: &mut Vec<AVFrame>) {
        if !self.low_delay {
            if let Some(n) = self.next.take() {
                let f = self.pic_to_frame(&n);
                out.push(f);
            }
        }
    }

    /// `decode_chunks` from mpeg12dec.c.
    fn decode_chunks(&mut self, buf: &[u8], out: &mut Vec<AVFrame>) -> Result<usize, i32> {
        let mut pos = 0usize;
        let mut last_code = 0u32;
        let mut skip_frame = false;
        let mut picture_start_code_seen = false;
        loop {
            let mut state = u32::MAX;
            pos = find_start_code(buf, pos, &mut state);
            if state > 0x1ff {
                if !skip_frame {
                    self.slice_end(out);
                }
                self.pict_type = 0;
                return Ok(pos);
            }
            match state {
                SEQ_START_CODE => {
                    if last_code == 0 {
                        let mut gb = Gd::new(&buf[pos..]);
                        self.mpeg1_decode_sequence(&mut gb)?;
                        self.sync = true;
                    }
                }
                PICTURE_START_CODE => {
                    if picture_start_code_seen && self.picture_structure == PICT_FRAME {
                        continue;
                    }
                    picture_start_code_seen = true;
                    if self.width <= 0 || self.height <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if self.tmpgexs {
                        self.intra_dc_precision = 3;
                        self.intra_matrix[0] = 1;
                    }
                    if last_code == 0 || last_code == SLICE_MIN_START_CODE {
                        self.mpeg_decode_postinit()?;
                        let mut gb = Gd::new(&buf[pos..]);
                        if self.mpeg1_decode_picture(&mut gb).is_err() {
                            self.pict_type = 0;
                        }
                        self.first_slice = true;
                        last_code = PICTURE_START_CODE;
                    }
                }
                EXT_START_CODE => {
                    let mut gb = Gd::new(&buf[pos..]);
                    match gb.get(4) {
                        0x1 => {
                            if last_code == 0 {
                                self.mpeg_decode_sequence_extension(&mut gb);
                            }
                        }
                        0x2 => self.mpeg_decode_sequence_display_extension(&mut gb),
                        0x3 => self.mpeg_decode_quant_matrix_extension(&mut gb)?,
                        0x7 => self.mpeg_decode_picture_display_extension(&mut gb),
                        0x8 => {
                            if last_code == PICTURE_START_CODE {
                                self.mpeg_decode_picture_coding_extension(&mut gb);
                            }
                        }
                        _ => {}
                    }
                }
                USER_START_CODE => {
                    self.mpeg_decode_user_data(&buf[pos..]);
                }
                GOP_START_CODE => {
                    if last_code == 0 {
                        self.first_field = false;
                        let mut gb = Gd::new(&buf[pos..]);
                        self.mpeg_decode_gop(&mut gb)?;
                        self.sync = true;
                    }
                }
                _ => {
                    if state >= SLICE_MIN_START_CODE
                        && state <= SLICE_MAX_START_CODE
                        && last_code == PICTURE_START_CODE
                    {
                        if self.progressive_sequence && !self.progressive_frame {
                            self.progressive_frame = true;
                        }
                        if self.picture_structure == 0
                            || (self.progressive_frame && self.picture_structure != PICT_FRAME)
                        {
                            self.picture_structure = PICT_FRAME;
                        }
                        if self.picture_structure == PICT_FRAME {
                            self.first_field = false;
                        } else {
                            self.first_field = !self.first_field;
                        }
                    }
                    if state >= SLICE_MIN_START_CODE
                        && state <= SLICE_MAX_START_CODE
                        && last_code != 0
                    {
                        let field_pic = self.picture_structure != PICT_FRAME;
                        let mut mb_y = state as i32 - SLICE_MIN_START_CODE as i32;
                        last_code = SLICE_MIN_START_CODE;
                        if self.codec_id != AV_CODEC_ID_MPEG1VIDEO
                            && self.mb_height > 2800 / 16
                        {
                            mb_y += ((buf.get(pos).copied().unwrap_or(0) as i32) & 0xE0) << 2;
                        }
                        mb_y <<= field_pic as i32;
                        if self.picture_structure == PICT_BOTTOM_FIELD {
                            mb_y += 1;
                        }
                        if buf.len() - pos < 2 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if mb_y >= self.mb_height {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if self.last.is_none()
                            && self.pict_type == AV_PICTURE_TYPE_B
                            && !self.closed_gop
                        {
                            skip_frame = true;
                            continue;
                        }
                        if self.pict_type == AV_PICTURE_TYPE_I {
                            self.sync = true;
                        }
                        if self.next.is_none() && self.pict_type == AV_PICTURE_TYPE_P && !self.sync {
                            skip_frame = true;
                            continue;
                        }
                        if !self.context_initialized {
                            continue;
                        }
                        if self.pict_type == 0 {
                            continue;
                        }
                        if self.first_slice {
                            skip_frame = false;
                            self.first_slice = false;
                            self.field_start(buf.len())?;
                        }
                        if self.cur.is_none() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if let Ok(consumed) = self.mpeg_decode_slice(mb_y, &buf[pos..]) {
                            pos += consumed;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Public decoder (mpeg12dec.c Mpeg1Context + ff_mpeg1video_decoder)
// ============================================================================

/// MPEG-1/2 video decoder (`AV_CODEC_ID_MPEG1VIDEO` / `AV_CODEC_ID_MPEG2VIDEO`).
pub struct Mpeg12Decoder {
    s: State,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    codec_id: i32,
    extradata_decoded: bool,
}

impl Default for Mpeg12Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mpeg12Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: State::new(AV_CODEC_ID_MPEG2VIDEO),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            codec_id: AV_CODEC_ID_MPEG2VIDEO,
            extradata_decoded: false,
        }
    }

    /// `mpeg_decode_frame`
    fn decode_packet(&mut self, data: &[u8], out: &mut Vec<AVFrame>) -> Result<(), i32> {
        if data.is_empty()
            || (data.len() == 4
                && u32::from_be_bytes([data[0], data[1], data[2], data[3]]) == SEQ_END_CODE)
        {
            self.s.flush_delayed(out);
            return Ok(());
        }
        let got_before = out.len();
        let ret = self.s.decode_chunks(data, out);
        let got = out.len() > got_before;
        if ret.is_err() || got {
            self.s.cur = None;
        }
        ret.map(|_| ())
    }
}

impl Decoder for Mpeg12Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.codec_id = par.codec_id;
        self.s.codec_id = par.codec_id;
        self.s.reset_pictures();
        self.extradata_decoded = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let mut out: Vec<AVFrame> = Vec::new();
        match packet {
            None => {
                if let Some(pkt) = self.s.flush_parser() {
                    let _ = self.decode_packet(&pkt, &mut out);
                }
                self.s.flush_delayed(&mut out);
                self.flushed = true;
            }
            Some(pkt) => {
                self.s.cur_pts = pkt.pts;
                if !self.extradata_decoded {
                    self.extradata_decoded = true;
                    if let Some(par) = self.par.as_ref() {
                        if !par.extradata.is_empty() {
                            let ed = par.extradata.clone();
                            let mut tmp = Vec::new();
                            let _ = self.decode_packet(&ed, &mut tmp);
                            if !tmp.is_empty() {
                                self.s.cur = None;
                            }
                        }
                    }
                }
                let data = pkt.data();
                let packets = self.s.feed_parser(data);
                for p in packets {
                    let _ = self.decode_packet(&p, &mut out);
                }
            }
        }
        for f in out {
            self.queue.push_back(f);
        }
        Ok(())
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
        self.s.reset_pictures();
        self.s.parse_buf.clear();
        self.s.scan_pos = 0;
        self.s.packet_start = 0;
        self.s.parse_state = u32::MAX;
        self.s.frame_start_found = 0;
        self.s.first_field = false;
        self.s.first_slice = false;
        self.s.pict_type = 0;
        self.s.closed_gop = false;
        self.s.sync = false;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_MPEG1VIDEO {
            "mpeg1video"
        } else {
            "mpeg2video"
        }
    }
}






