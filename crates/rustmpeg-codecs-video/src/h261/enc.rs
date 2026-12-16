//! H.261 encoder - port of `libavcodec/h261enc.c` together with the
//! mpegvideo-encoder machinery it is built on (`mpegvideo_enc.c`,
//! `ratecontrol.c`, `motion_est.c`, `jfdctint_template.c`), restricted to
//! what the H.261 encoder uses.
//!
//! Supported: yuv420p, CIF (352x288) and QCIF (176x144), intra and inter
//! macroblocks, EPZS motion estimation and ffmpeg's one-pass rate control.
//! Bitstream layout (PSC/GOB/MB/block layers, MBA stuffing, TCOEFF VLCs)
//! follows `h261enc.c` literally.
//!
//! Byte-identical to system ffmpeg 9.1 for the fixtures in
//! `tests/oracle_h261_enc.rs` (QCIF/CIF, fixed quantizer and bitrate-driven
//! rate control, intra-only and inter, multi-GOP).

// This is a bit-exact port of C code: explicit narrowing/wrapping casts,
// short register names and C-style table indexing are intentional.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::manual_div_ceil,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::wildcard_imports
)]

use crate::jpeg_tables::ZIGZAG;
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H261;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// H.261 tables (h261data.c)
// ---------------------------------------------------------------------------

const MBA_CODE: [u32; 35] = [
    1, 3, 2, 3, 2, 3, 2, 7, 6, 11, 10, 9, 8, 7, 6, 23, 22, 21, 20, 19, 18, 35, 34, 33, 32, 31,
    30, 29, 28, 27, 26, 25, 24, 15, 1,
];
const MBA_BITS: [u8; 35] = [
    1, 3, 3, 4, 4, 5, 5, 7, 7, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 16,
];
const MTYPE_BITS: [u8; 10] = [4, 7, 1, 5, 9, 8, 10, 3, 2, 6];
const MTYPE_MAP: [u16; 10] = [
    MT_INTRA,
    MT_INTRA | MT_QUANT,
    MT_CBP,
    MT_CBP | MT_QUANT,
    MT_MC,
    MT_MC | MT_CBP,
    MT_MC | MT_CBP | MT_QUANT,
    MT_MC | MT_FIL,
    MT_MC | MT_FIL | MT_CBP,
    MT_MC | MT_FIL | MT_CBP | MT_QUANT,
];
const MV_TAB: [[u8; 2]; 17] = [
    [1, 1], [1, 2], [1, 3], [1, 4], [3, 6], [5, 7], [4, 7], [3, 7], [11, 9], [10, 9], [9, 9],
    [17, 10], [16, 10], [15, 10], [14, 10], [13, 10], [12, 10],
];
const CBP_TAB: [[u8; 2]; 63] = [
    [11, 5], [9, 5], [13, 6], [13, 4], [23, 7], [19, 7], [31, 8], [12, 4],
    [22, 7], [18, 7], [30, 8], [19, 5], [27, 8], [23, 8], [19, 8], [11, 4],
    [21, 7], [17, 7], [29, 8], [17, 5], [25, 8], [21, 8], [17, 8], [15, 6],
    [15, 8], [13, 8], [3, 9], [15, 5], [11, 8], [7, 8], [7, 9], [10, 4],
    [20, 7], [16, 7], [28, 8], [14, 6], [14, 8], [12, 8], [2, 9], [16, 5],
    [24, 8], [20, 8], [16, 8], [14, 5], [10, 8], [6, 8], [6, 9], [18, 5],
    [26, 8], [22, 8], [18, 8], [13, 5], [9, 8], [5, 8], [5, 9], [12, 5],
    [8, 8], [4, 8], [4, 9], [7, 3], [10, 5], [8, 5], [12, 6],
];
const TCOEFF_VLC: [[u16; 2]; 65] = [
    [0x2, 2], [0x3, 2], [0x4, 4], [0x5, 5], [0x6, 7], [0x26, 8], [0x21, 8], [0xa, 10],
    [0x1d, 12], [0x18, 12], [0x13, 12], [0x10, 12], [0x1a, 13], [0x19, 13], [0x18, 13],
    [0x17, 13], [0x3, 3], [0x6, 6], [0x25, 8], [0xc, 10], [0x1b, 12], [0x16, 13],
    [0x15, 13], [0x5, 4], [0x4, 7], [0xb, 10], [0x14, 12], [0x14, 13], [0x7, 5],
    [0x24, 8], [0x1c, 12], [0x13, 13], [0x6, 5], [0xf, 10], [0x12, 12], [0x7, 6],
    [0x9, 10], [0x12, 13], [0x5, 6], [0x1e, 12], [0x4, 6], [0x15, 12], [0x7, 7],
    [0x11, 12], [0x5, 7], [0x11, 13], [0x27, 8], [0x10, 13], [0x23, 8], [0x22, 8],
    [0x20, 8], [0xe, 10], [0xd, 10], [0x8, 10], [0x1f, 12], [0x1a, 12], [0x19, 12],
    [0x17, 12], [0x16, 12], [0x1f, 13], [0x1e, 13], [0x1d, 13], [0x1c, 13], [0x1b, 13],
    [0x1, 6],
];
const TCOEFF_LEVEL: [i8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 1, 2, 3, 4,
    1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
const TCOEFF_RUN: [i8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
];

// Macroblock-type flags (mirror MB_TYPE_* from mpegutils.h as used by
// h261enc.c: IS_QUANT / IS_16X16 / HAS_CBP / intra).
const MT_INTRA: u16 = 1;
const MT_QUANT: u16 = 2;
const MT_CBP: u16 = 4;
const MT_MC: u16 = 8;
const MT_FIL: u16 = 16;

const H261_MAX_RUN: usize = 26;
const H261_MAX_LEVEL: i32 = 15;

/// `vlc_lut[run][level + H261_MAX_LEVEL] = (len, code)` built by
/// `h261_encode_init_static`.
fn vlc_lut() -> &'static [[(u8, u32); 32]; H261_MAX_RUN + 1] {
    static LUT: std::sync::OnceLock<[[(u8, u32); 32]; H261_MAX_RUN + 1]> =
        std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [[(0u8, 0u32); 32]; H261_MAX_RUN + 1];
        for i in 1..TCOEFF_VLC.len() - 1 {
            let run = TCOEFF_RUN[i] as usize;
            let level = TCOEFF_LEVEL[i] as i32;
            let len = TCOEFF_VLC[i][1] as u8 + 1; // sign bit
            let code = TCOEFF_VLC[i][0] as u32;
            t[run][(H261_MAX_LEVEL + level) as usize] = (len, code << 1);
            t[run][(H261_MAX_LEVEL - level) as usize] = (len, (code << 1) | 1);
        }
        t
    })
}

/// `h261_mv_codes[64][2]` built by `h261_encode_init_static`
/// (index = 32 + mv difference).
fn mv_codes() -> &'static [(u8, u32); 64] {
    static MV: std::sync::OnceLock<[(u8, u32); 64]> = std::sync::OnceLock::new();
    MV.get_or_init(|| {
        let mut t = [(0u8, 0u32); 64];
        let mut i = 1usize;
        loop {
            // mv_codes[32 - i] = mv_codes[-i] = (tab << 1) | 1, tab_bits + 1
            let sign_one = ((MV_TAB[i][0] as u32) << 1) | 1;
            let len_one = MV_TAB[i][1] + 1;
            t[32 + (32 - i)] = (len_one, sign_one);
            t[32 - i] = (len_one, sign_one);
            if i == 16 {
                break;
            }
            // mv_codes[i] = mv_codes[i - 32] = tab << 1, tab_bits + 1
            let sign_zero = (MV_TAB[i][0] as u32) << 1;
            let len_zero = MV_TAB[i][1] + 1;
            t[32 + i] = (len_zero, sign_zero);
            t[i] = (len_zero, sign_zero);
            i += 1;
        }
        t[32] = (1, 1);
        t
    })
}

// ---------------------------------------------------------------------------
// IDCT permutation / scan tables (idctdsp.c, mpegvideo_unquantize.c)
// ---------------------------------------------------------------------------

/// `FF_IDCT_PERM_TRANSPOSE` (the x86-64 simple_idct permutation).
fn idct_permutation() -> [u8; 64] {
    let mut p = [0u8; 64];
    for i in 0..64 {
        p[i] = (((i & 7) << 3) | (i >> 3)) as u8;
    }
    p
}

struct ScanTable {
    /// `ff_zigzag_direct` (natural order).
    scantable: [u8; 64],
    /// `permutation[scantable[i]]`.
    permutated: [u8; 64],
}

fn init_scantable(permutation: &[u8; 64]) -> ScanTable {
    let mut zigzag = [0u8; 64];
    for (i, &z) in ZIGZAG.iter().enumerate() {
        zigzag[i] = z as u8;
    }
    let mut t = ScanTable {
        scantable: zigzag,
        permutated: [0; 64],
    };
    for i in 0..64 {
        t.permutated[i] = permutation[t.scantable[i] as usize];
    }
    t
}

// ---------------------------------------------------------------------------
// Forward DCT (jfdctint_template.c, 8-bit: CONST_BITS 13, PASS1_BITS 4,
// OUT_SHIFT 4)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ff_fdct_sse2 (x86/fdct.c) - scalar emulation of the SSE2 intrinsics.
//
// The oracle build uses this DCT on x86-64 (dct_algo == AUTO), and it is not
// bit-identical to the C islow transform.  Registers are modelled as arrays:
// [i16; 8] for a packed word register, [i32; 4] for a packed dword register.
// ---------------------------------------------------------------------------

type XW = [i16; 8];
type XD = [i32; 4];

#[inline]
fn paddsw(a: XW, b: XW) -> XW {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = a[i].saturating_add(b[i]);
    }
    r
}

#[inline]
fn psubsw(a: XW, b: XW) -> XW {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = a[i].saturating_sub(b[i]);
    }
    r
}

#[inline]
fn psllw(a: XW, n: u32) -> XW {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = ((a[i] as u16) << n) as i16;
    }
    r
}

#[inline]
fn pmulhw(a: XW, b: XW) -> XW {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = (((a[i] as i32) * (b[i] as i32)) >> 16) as i16;
    }
    r
}

#[inline]
fn por(a: XW, b: XW) -> XW {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = a[i] | b[i];
    }
    r
}

#[inline]
fn load_w(src: &[i16], index: usize) -> XW {
    let mut r = [0i16; 8];
    r.copy_from_slice(&src[index..index + 8]);
    r
}

#[inline]
fn store_w(dst: &mut [i16], index: usize, v: XW) {
    dst[index..index + 8].copy_from_slice(&v);
}

#[inline]
fn pmaddwd(a: XW, b: XW) -> XD {
    let mut r = [0i32; 4];
    for i in 0..4 {
        r[i] = (a[2 * i] as i32)
            .wrapping_mul(b[2 * i] as i32)
            .wrapping_add((a[2 * i + 1] as i32).wrapping_mul(b[2 * i + 1] as i32));
    }
    r
}

#[inline]
fn paddd(a: XD, b: XD) -> XD {
    let mut r = [0i32; 4];
    for i in 0..4 {
        r[i] = a[i].wrapping_add(b[i]);
    }
    r
}

#[inline]
fn psrad(a: XD, n: u32) -> XD {
    let mut r = [0i32; 4];
    for i in 0..4 {
        r[i] = a[i] >> n;
    }
    r
}

#[inline]
fn packssdw(a: XD, b: XD) -> XW {
    let mut r = [0i16; 8];
    for i in 0..4 {
        r[i] = a[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        r[4 + i] = b[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    r
}

#[inline]
fn pshuflw(a: XW, imm: u32) -> XW {
    let mut r = a;
    for i in 0..4 {
        r[i] = a[((imm >> (2 * i)) & 3) as usize];
    }
    r
}

#[inline]
fn punpckldq(a: XW, b: XW) -> XW {
    [a[0], a[1], b[0], b[1], a[2], a[3], b[2], b[3]]
}

#[inline]
fn pshufd(a: XW, imm: u32) -> XW {
    // Operates on the four 32-bit dwords.
    let d = |i: usize| -> [i16; 2] { [a[2 * i], a[2 * i + 1]] };
    let mut r = [0i16; 8];
    for i in 0..4 {
        let src = d(((imm >> (2 * i)) & 3) as usize);
        r[2 * i] = src[0];
        r[2 * i + 1] = src[1];
    }
    r
}

/// `fdct_col_sse2`: one column pass on 8 rows.
fn fdct_col(inp: &[i16; 64], out: &mut [i16; 64]) {
    const TG: [i16; 24] = [13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036,
                           27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146,
                           -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746];
    const OCOS: [i16; 8] = [23170; 8];
    const ONE: [i16; 8] = [1; 8];

    let mut x0 = load_w(inp, 8);
    let mut x1 = load_w(inp, 48);
    let mut x2 = x0;
    let mut x3 = load_w(inp, 16);
    x0 = paddsw(x0, x1);
    let mut x4 = load_w(inp, 40);
    x0 = psllw(x0, 3);
    let mut x5 = load_w(inp, 0);
    x4 = paddsw(x4, x3);
    x5 = paddsw(x5, load_w(inp, 56));
    x4 = psllw(x4, 3);
    let mut x6 = x0;
    x2 = psubsw(x2, x1);
    x1 = load_w(&TG, 8);
    x0 = psubsw(x0, x4);
    let mut x7 = load_w(inp, 24);
    x1 = pmulhw(x1, x0);
    x7 = paddsw(x7, load_w(inp, 32));
    x5 = psllw(x5, 3);
    x6 = paddsw(x6, x4);
    x7 = psllw(x7, 3);
    x4 = x5;
    x5 = psubsw(x5, x7);
    x1 = paddsw(x1, x5);
    x4 = paddsw(x4, x7);
    x1 = por(x1, ONE);
    x2 = psllw(x2, 4);
    x5 = pmulhw(x5, load_w(&TG, 8));
    x7 = x4;
    x3 = psubsw(x3, load_w(inp, 40));
    x4 = psubsw(x4, x6);
    store_w(out, 16, x1);
    x7 = paddsw(x7, x6);
    x1 = load_w(inp, 24);
    x3 = psllw(x3, 4);
    x1 = psubsw(x1, load_w(inp, 32));
    x6 = x2;
    store_w(out, 32, x4);
    x2 = paddsw(x2, x3);
    x2 = pmulhw(x2, load_w(&OCOS, 0));
    x6 = psubsw(x6, x3);
    x6 = pmulhw(x6, load_w(&OCOS, 0));
    x5 = psubsw(x5, x0);
    x5 = por(x5, ONE);
    x1 = psllw(x1, 3);
    x2 = por(x2, ONE);
    x4 = x1;
    x3 = load_w(inp, 0);
    x1 = paddsw(x1, x6);
    x3 = psubsw(x3, load_w(inp, 56));
    x4 = psubsw(x4, x6);
    x0 = load_w(&TG, 0);
    x3 = psllw(x3, 3);
    x6 = load_w(&TG, 16);
    x0 = pmulhw(x0, x1);
    store_w(out, 0, x7);
    x6 = pmulhw(x6, x4);
    store_w(out, 48, x5);
    x7 = x3;
    x5 = load_w(&TG, 16);
    x7 = psubsw(x7, x2);
    x3 = paddsw(x3, x2);
    x5 = pmulhw(x5, x7);
    x0 = paddsw(x0, x3);
    x6 = paddsw(x6, x4);
    x3 = pmulhw(x3, load_w(&TG, 0));
    x0 = por(x0, ONE);
    x5 = paddsw(x5, x7);
    x7 = psubsw(x7, x6);
    store_w(out, 8, x0);
    x5 = paddsw(x5, x4);
    store_w(out, 24, x7);
    x3 = psubsw(x3, x1);
    store_w(out, 40, x5);
    store_w(out, 56, x3);
}

/// `fdct_row_sse2`: one row pass.
fn fdct_row(inp: &[i16; 64], out: &mut [i16; 64]) {
    // tab_frw_01234567_sse2, 8 groups of 4 vectors of 8 words.
    const C: [[i32; 8]; 8] = [
        [22725, 21407, 19266, 16384, 12873, 8867, 4520, 0],
        [31521, 29692, 26722, 22725, 17855, 12299, 6270, 0],
        [29692, 27969, 25172, 21407, 16819, 11585, 5906, 0],
        [26722, 25172, 22654, 19266, 15137, 10426, 5315, 0],
        [22725, 21407, 19266, 16384, 12873, 8867, 4520, 0],
        [26722, 25172, 22654, 19266, 15137, 10426, 5315, 0],
        [29692, 27969, 25172, 21407, 16819, 11585, 5906, 0],
        [31521, 29692, 26722, 22725, 17855, 12299, 6270, 0],
    ];
    // Each group's four vectors V0..V3:
    // V0 = [ C4,  C4,  C1,  C3, -C6, -C2, -C1, -C5]
    // V1 = [ C4,  C4,  C5,  C7,  C2,  C6,  C3, -C7]
    // V2 = [-C4,  C4,  C7,  C3,  C6, -C2,  C7, -C5]
    // V3 = [ C4, -C4,  C5, -C1,  C2, -C6,  C3, -C1]
    let group = |g: usize| -> [XW; 4] {
        let c = C[g];
        let (c1, c2, c3, c4, c5, c6, c7) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
        [
            [c4, c4, c1, c3, -c6, -c2, -c1, -c5],
            [c4, c4, c5, c7, c2, c6, c3, -c7],
            [-c4, c4, c7, c3, c6, -c2, c7, -c5],
            [c4, -c4, c5, -c1, c2, -c6, c3, -c1],
        ]
        .map(|v| {
            let mut r = [0i16; 8];
            for i in 0..8 {
                r[i] = v[i] as i16;
            }
            r
        })
    };
    const RND: i32 = 1 << 16;

    // xmm4/xmm5 are only loaded by the H1 variant and persist across rows
    // (the inline asm keeps them live between FDCT_ROW_SSE2 invocations).
    let mut xmm4: XW = [0; 8];
    let mut xmm5: XW = [0; 8];
    let row = |inp: &[i16; 64], out: &mut [i16; 64], i: usize, g: usize, h1: bool,
                   xmm4: &mut XW, xmm5: &mut XW| {
        let mut xmm2: XW = [0; 8];
        xmm2[..4].copy_from_slice(&inp[i / 2..i / 2 + 4]);
        let mut xmm0: XW = [0; 8];
        xmm0[..4].copy_from_slice(&inp[i / 2 + 4..i / 2 + 8]);
        let v = group(g);
        let xmm3 = v[2];
        let xmm7 = v[3];
        if h1 {
            *xmm4 = v[0];
            *xmm5 = v[1];
        }
        let mut xmm1 = xmm2;
        xmm0 = pshuflw(xmm0, 27);
        xmm1 = paddsw(xmm1, xmm0);
        xmm2 = psubsw(xmm2, xmm0);
        xmm1 = punpckldq(xmm1, xmm2);
        xmm2 = pshufd(xmm1, 78);
        let mut d3 = pmaddwd(xmm3, xmm2);
        let d7 = pmaddwd(xmm7, xmm1);
        let d2 = pmaddwd(xmm2, *xmm5);
        let mut d1 = pmaddwd(xmm1, *xmm4);
        d3 = paddd(d3, d7);
        d1 = paddd(d1, d2);
        let xmm6: XD = [RND; 4];
        d3 = paddd(d3, xmm6);
        d1 = paddd(d1, xmm6);
        d3 = psrad(d3, 17);
        d1 = psrad(d1, 17);
        let res = packssdw(d1, d3);
        store_w(out, i / 2, res);
    };

    row(inp, out, 0, 0, true, &mut xmm4, &mut xmm5);
    row(inp, out, 64, 0, false, &mut xmm4, &mut xmm5);
    row(inp, out, 16, 1, true, &mut xmm4, &mut xmm5);
    row(inp, out, 112, 1, false, &mut xmm4, &mut xmm5);
    row(inp, out, 32, 2, true, &mut xmm4, &mut xmm5);
    row(inp, out, 96, 2, false, &mut xmm4, &mut xmm5);
    row(inp, out, 48, 3, true, &mut xmm4, &mut xmm5);
    row(inp, out, 80, 3, false, &mut xmm4, &mut xmm5);
}

/// `ff_fdct_sse2`.
fn fdct_sse2(block: &mut [i16; 64]) {
    let mut tmp = [0i16; 64];
    fdct_col(block, &mut tmp);
    fdct_row(&tmp, block);
}

// ---------------------------------------------------------------------------
// dct_quantize_c (mpegvideo_enc.c)
// ---------------------------------------------------------------------------

/// ff_mpeg1_default_non_intra_matrix is a flat 16.
const QUANT_MATRIX: [u16; 64] = [16; 64];

/// Per-qscale quantization tables (`ff_convert_matrix` for the default fdct
/// and the flat 16 quant matrix).
struct QuantTables {
    /// `q_intra_matrix16[qscale][0][i]` (16-bit, used by the SSE2 quantizer).
    qmat16: [[u16; 64]; 32],
    /// `q_inter_matrix16[qscale][1][i]` (inter rounding bias).
    bias16: [[i16; 64]; 32],
}

impl QuantTables {
    fn new(perm: &[u8; 64]) -> Self {
        let mut qmat16 = [[0u16; 64]; 32];
        let mut bias16 = [[0i16; 64]; 32];
        // s->c.intra_matrix[j] = intra_matrix[i]; all entries 16, so the
        // permuted matrix is 16 everywhere. Then:
        // qmat[q][i]   = (2 << QMAT_SHIFT) / (qscale2 * quant_matrix[j]),
        // qmat16[q][i] = (2 << 16)        / (qscale2 * quant_matrix[j]),
        // qscale2 = qscale << 1.
        for q in 0..32usize {
            let qscale2 = (q as i64) << 1;
            for i in 0..64 {
                let j = perm[i] as usize;
                let den = qscale2 * QUANT_MATRIX[j] as i64;
                if den != 0 {
                    let mut v = ((2u64 << 16) / den as u64) as u16;
                    if v == 0 || v == 128 * 256 {
                        v = 128 * 256 - 1;
                    }
                    qmat16[q][i] = v;
                    // ROUNDED_DIV(-64 * (1 << (16 - 8)), qmat16)
                    let a = -64i32 * (1 << 8);
                    let b = v as i32;
                    let r = if a >= 0 { a + (b >> 1) } else { a - (b >> 1) } / b;
                    bias16[q][i] = r as i16;
                }
            }
        }
        Self { qmat16, bias16 }
    }
}

/// `inv_zigzag_direct16` (x86/mpegvideoenc.c): inverse zigzag + 1.
const INV_ZIGZAG_DIRECT16: [u8; 64] = [
    1, 2, 6, 7, 15, 16, 28, 29, 3, 5, 8, 14, 17, 27, 30, 43,
    4, 9, 13, 18, 26, 31, 42, 44, 10, 12, 19, 25, 32, 41, 45, 54,
    11, 20, 24, 33, 40, 46, 53, 55, 21, 23, 34, 39, 47, 52, 56, 61,
    22, 35, 38, 48, 51, 57, 60, 62, 36, 37, 49, 50, 58, 59, 63, 64,
];

/// `dct_quantize_ssse3` (x86/mpegvideoenc_template.c).  The oracle build uses
/// this, and it is not bit-identical to the C quantizer above.
fn dct_quantize_simd(
    block: &mut [i16; 64],
    qscale: i32,
    quant: &QuantTables,
    perm: &[u8; 64],
    max_qcoeff: i32,
    mb_intra: bool,
) -> (i32, bool) {
    fdct_sse2(block);

    let qmat16 = &quant.qmat16[qscale as usize];
    let mut temp = [0i16; 64];
    let mut or_acc = [0u16; 8];
    let mut dc_level = 0i32;
    let mut last_non_zero_p1;

    if mb_intra {
        let q = 8i32; // y_dc_scale / c_dc_scale
        // mul %%ecx: level = high32(((block[0] >> 2) + q) * ff_inverse[q << 1])
        let inv = if (q << 1) == 16 { 268_435_456u64 } else { 0 };
        dc_level = ((((block[0] >> 2) as i64 + q as i64) * inv as i64) >> 32) as i32;
        block[0] = 0; // avoid fake overflow
        last_non_zero_p1 = 1;
    } else {
        last_non_zero_p1 = 0;
    }

    for i in 0..64 {
        let v = block[i];
        // SAVE_SIGN: xmm1 = v, xmm0 = ABS(v)
        let mag = if v < 0 { v.wrapping_neg() } else { v };
        // The H.261/H.263 branch uses psubusw with -bias[0] (the flat
        // quant matrix makes every entry equal), then pmulhw with qmat[0].
        let bias = if mb_intra { 0 } else { quant.bias16[qscale as usize][0] };
        let biased = (mag as u16).saturating_sub((-(bias as i32)) as u16);
        let prod = (((biased as i16) as i32 * (qmat16[i] as i32)) >> 16) as i16;
        or_acc[i & 7] |= prod as u16;
        // RESTORE_SIGN (psignw: zero input gives zero output)
        let out = match v.cmp(&0) {
            std::cmp::Ordering::Less => prod.wrapping_neg(),
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => prod,
        };
        temp[i] = out;
        block[i] = 0;
        if out != 0 {
            last_non_zero_p1 = last_non_zero_p1.max(INV_ZIGZAG_DIRECT16[i] as usize);
        }
    }

    let overflow = or_acc.iter().any(|&a| a as i32 > max_qcoeff);
    block[0] = if mb_intra { dc_level as i16 } else { temp[0] };
    for k in 1..last_non_zero_p1 {
        let j = ZIGZAG[k];
        block[perm[j] as usize] = temp[j];
    }
    (last_non_zero_p1 as i32 - 1, overflow)
}

/// `clip_coeffs` (mpegvideo_enc.c).
fn clip_coeffs(block: &mut [i16; 64], last_index: i32, maxlevel: i32, minlevel: i32,
               scan: &ScanTable, mb_intra: bool) {
    let start = usize::from(mb_intra);
    for i in start..=last_index as usize {
        let j = scan.permutated[i] as usize;
        let level = block[j] as i32;
        if level > maxlevel {
            block[j] = maxlevel as i16;
        } else if level < minlevel {
            block[j] = minlevel as i16;
        }
    }
}

// ---------------------------------------------------------------------------
// simple_idct (simple_idct_template.c, 8-bit C reference)
// ---------------------------------------------------------------------------

const IDCT_W1: u32 = 22725;
const IDCT_W2: u32 = 21407;
const IDCT_W3: u32 = 19266;
const IDCT_W4: u32 = 16383;
const IDCT_W5: u32 = 12873;
const IDCT_W6: u32 = 8867;
const IDCT_W7: u32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

#[inline]
fn mul16(a: u32, b: i16) -> i32 {
    a.wrapping_mul(b as i32 as u32) as i32
}

#[inline]
fn mac16(a: u32, b: u32, c: i16) -> u32 {
    a.wrapping_add(b.wrapping_mul(c as i32 as u32))
}

/// `idctRowCondDC` for an 8-element row (extra_shift = 0).
fn idct_row_cond_dc(row: &mut [i16; 8]) {
    if row[1..].iter().all(|&x| x == 0) {
        let dc = (row[0] as i32 * (1 << DC_SHIFT)) as u16 as i16;
        *row = [dc; 8];
        return;
    }
    let mut a0 = (IDCT_W4).wrapping_mul(row[0] as i32 as u32);
    a0 = a0.wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(IDCT_W2.wrapping_mul(row[2] as i32 as u32));
    a1 = a1.wrapping_add(IDCT_W6.wrapping_mul(row[2] as i32 as u32));
    a2 = a2.wrapping_sub(IDCT_W6.wrapping_mul(row[2] as i32 as u32));
    a3 = a3.wrapping_sub(IDCT_W2.wrapping_mul(row[2] as i32 as u32));

    let mut b0 = mul16(IDCT_W1, row[1]) as u32;
    b0 = mac16(b0, IDCT_W3, row[3]);
    let mut b1 = mul16(IDCT_W3, row[1]) as u32;
    b1 = mac16(b1, IDCT_W7.wrapping_neg(), row[3]);
    let mut b2 = mul16(IDCT_W5, row[1]) as u32;
    b2 = mac16(b2, IDCT_W1.wrapping_neg(), row[3]);
    let mut b3 = mul16(IDCT_W7, row[1]) as u32;
    b3 = mac16(b3, IDCT_W5.wrapping_neg(), row[3]);

    if row[4..].iter().any(|&x| x != 0) {
        a0 = a0.wrapping_add((IDCT_W4.wrapping_mul(row[4] as i32 as u32))
            .wrapping_add(IDCT_W6.wrapping_mul(row[6] as i32 as u32)));
        a1 = a1.wrapping_sub((IDCT_W4.wrapping_mul(row[4] as i32 as u32))
            .wrapping_add(IDCT_W2.wrapping_mul(row[6] as i32 as u32)));
        a2 = a2.wrapping_add((IDCT_W4.wrapping_mul(row[4] as i32 as u32).wrapping_neg())
            .wrapping_add(IDCT_W2.wrapping_mul(row[6] as i32 as u32)));
        a3 = a3.wrapping_add(IDCT_W4.wrapping_mul(row[4] as i32 as u32))
            .wrapping_sub(IDCT_W6.wrapping_mul(row[6] as i32 as u32));

        b0 = mac16(b0, IDCT_W5, row[5]);
        b0 = mac16(b0, IDCT_W7, row[7]);
        b1 = mac16(b1, IDCT_W1.wrapping_neg(), row[5]);
        b1 = mac16(b1, IDCT_W5.wrapping_neg(), row[7]);
        b2 = mac16(b2, IDCT_W7, row[5]);
        b2 = mac16(b2, IDCT_W3, row[7]);
        b3 = mac16(b3, IDCT_W3, row[5]);
        b3 = mac16(b3, IDCT_W1.wrapping_neg(), row[7]);
    }

    row[0] = (a0.wrapping_add(b0) as i32 >> ROW_SHIFT) as i16;
    row[7] = (a0.wrapping_sub(b0) as i32 >> ROW_SHIFT) as i16;
    row[1] = (a1.wrapping_add(b1) as i32 >> ROW_SHIFT) as i16;
    row[6] = (a1.wrapping_sub(b1) as i32 >> ROW_SHIFT) as i16;
    row[2] = (a2.wrapping_add(b2) as i32 >> ROW_SHIFT) as i16;
    row[5] = (a2.wrapping_sub(b2) as i32 >> ROW_SHIFT) as i16;
    row[3] = (a3.wrapping_add(b3) as i32 >> ROW_SHIFT) as i16;
    row[4] = (a3.wrapping_sub(b3) as i32 >> ROW_SHIFT) as i16;
}

/// The eight column outputs of `IDCT_COLS`, shared by the sparse-col variants.
fn idct_cols(col: &[i16; 64], out: &mut [i32; 8]) {
    let mut a0 = IDCT_W4.wrapping_mul(
        (col[0] as i32 + ((1 << (COL_SHIFT - 1)) / IDCT_W4 as i32)) as u32,
    );
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(IDCT_W2.wrapping_mul(col[16] as i32 as u32));
    a1 = a1.wrapping_add(IDCT_W6.wrapping_mul(col[16] as i32 as u32));
    a2 = a2.wrapping_sub(IDCT_W6.wrapping_mul(col[16] as i32 as u32));
    a3 = a3.wrapping_sub(IDCT_W2.wrapping_mul(col[16] as i32 as u32));

    let mut b0 = mul16(IDCT_W1, col[8]) as u32;
    let mut b1 = mul16(IDCT_W3, col[8]) as u32;
    let mut b2 = mul16(IDCT_W5, col[8]) as u32;
    let mut b3 = mul16(IDCT_W7, col[8]) as u32;

    b0 = mac16(b0, IDCT_W3, col[24]);
    b1 = mac16(b1, IDCT_W7.wrapping_neg(), col[24]);
    b2 = mac16(b2, IDCT_W1.wrapping_neg(), col[24]);
    b3 = mac16(b3, IDCT_W5.wrapping_neg(), col[24]);

    if col[32] != 0 {
        a0 = a0.wrapping_add(IDCT_W4.wrapping_mul(col[32] as i32 as u32));
        a1 = a1.wrapping_sub(IDCT_W4.wrapping_mul(col[32] as i32 as u32));
        a2 = a2.wrapping_sub(IDCT_W4.wrapping_mul(col[32] as i32 as u32));
        a3 = a3.wrapping_add(IDCT_W4.wrapping_mul(col[32] as i32 as u32));
    }
    if col[40] != 0 {
        b0 = mac16(b0, IDCT_W5, col[40]);
        b1 = mac16(b1, IDCT_W1.wrapping_neg(), col[40]);
        b2 = mac16(b2, IDCT_W7, col[40]);
        b3 = mac16(b3, IDCT_W3, col[40]);
    }
    if col[48] != 0 {
        a0 = a0.wrapping_add(IDCT_W6.wrapping_mul(col[48] as i32 as u32));
        a1 = a1.wrapping_sub(IDCT_W2.wrapping_mul(col[48] as i32 as u32));
        a2 = a2.wrapping_add(IDCT_W2.wrapping_mul(col[48] as i32 as u32));
        a3 = a3.wrapping_sub(IDCT_W6.wrapping_mul(col[48] as i32 as u32));
    }
    if col[56] != 0 {
        b0 = mac16(b0, IDCT_W7, col[56]);
        b1 = mac16(b1, IDCT_W5.wrapping_neg(), col[56]);
        b2 = mac16(b2, IDCT_W3, col[56]);
        b3 = mac16(b3, IDCT_W1.wrapping_neg(), col[56]);
    }

    out[0] = (a0.wrapping_add(b0)) as i32 >> COL_SHIFT;
    out[1] = (a1.wrapping_add(b1)) as i32 >> COL_SHIFT;
    out[2] = (a2.wrapping_add(b2)) as i32 >> COL_SHIFT;
    out[3] = (a3.wrapping_add(b3)) as i32 >> COL_SHIFT;
    out[4] = (a3.wrapping_sub(b3)) as i32 >> COL_SHIFT;
    out[5] = (a2.wrapping_sub(b2)) as i32 >> COL_SHIFT;
    out[6] = (a1.wrapping_sub(b1)) as i32 >> COL_SHIFT;
    out[7] = (a0.wrapping_sub(b0)) as i32 >> COL_SHIFT;
}

fn idct_rows(block: &mut [i16; 64]) {
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row_cond_dc(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
}

/// `ff_simple_idct_put_8` into one 8x8 block of a plane.
fn idct_put(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    idct_rows(block);
    let mut colv = [0i32; 8];
    for x in 0..8 {
        let mut col = [0i16; 64];
        for k in 0..8 {
            col[k * 8] = block[k * 8 + x];
        }
        idct_cols(&col, &mut colv);
        for y in 0..8 {
            dst[y * stride + x] = colv[y].clamp(0, 255) as u8;
        }
    }
}

/// `ff_simple_idct_add_8` into one 8x8 block of a plane.
fn idct_add(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    idct_rows(block);
    let mut colv = [0i32; 8];
    for x in 0..8 {
        let mut col = [0i16; 64];
        for k in 0..8 {
            col[k * 8] = block[k * 8 + x];
        }
        idct_cols(&col, &mut colv);
        for y in 0..8 {
            let o = y * stride + x;
            dst[o] = (dst[o] as i32 + colv[y]).clamp(0, 255) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Motion compensation helpers (zero / integer-pel 16x16)
// ---------------------------------------------------------------------------

/// `put_pixels16x16` style copy with edge clipping.
fn copy_block(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize,
              x: i32, y: i32, w: i32, h: i32, pw: i32, ph: i32) {
    for yy in 0..h as usize {
        let sy = (y + yy as i32).clamp(0, ph - 1) as usize;
        for xx in 0..w as usize {
            let sx = (x + xx as i32).clamp(0, pw - 1) as usize;
            dst[yy * dstride + xx] = src[sy * sstride + sx];
        }
    }
}

// ---------------------------------------------------------------------------
// Pixel statistics (mpegvideoencdsp.c, me_cmp.c, mathops.h)
// ---------------------------------------------------------------------------

const CANDIDATE_MB_TYPE_INTRA: u32 = 1 << 0;
const CANDIDATE_MB_TYPE_INTER: u32 = 1 << 1;

fn pix_sum16(pix: &[u8], stride: usize) -> u32 {
    let mut s = 0u32;
    for y in 0..16 {
        for x in 0..16 {
            s = s.wrapping_add(pix[y * stride + x] as u32);
        }
    }
    s
}

fn pix_norm1_16(pix: &[u8], stride: usize) -> u32 {
    let mut s = 0u32;
    for y in 0..16 {
        for x in 0..16 {
            let p = pix[y * stride + x] as u32;
            s = s.wrapping_add(p * p);
        }
    }
    s
}

fn sse16(a: &[u8], sa: usize, b: &[u8], sb: usize) -> u64 {
    let mut s = 0u64;
    for y in 0..16 {
        for x in 0..16 {
            let d = a[y * sa + x] as i32 - b[y * sb + x] as i32;
            s += (d * d) as u64;
        }
    }
    s
}

fn sad8(a: &[u8], sa: usize, b: &[u8], sb: usize) -> i32 {
    let mut s = 0i32;
    for y in 0..8 {
        for x in 0..8 {
            s += (a[y * sa + x] as i32 - b[y * sb + x] as i32).abs();
        }
    }
    s
}

fn sad16_mean(mean: u8, pix: &[u8], stride: usize) -> i32 {
    let mut s = 0i32;
    for y in 0..16 {
        for x in 0..16 {
            s += (pix[y * stride + x] as i32 - mean as i32).abs();
        }
    }
    s
}

fn sad16(a: &[u8], sa: usize, b: &[u8], sb: usize) -> i32 {
    let mut s = 0i32;
    for y in 0..16 {
        for x in 0..16 {
            s += (a[y * sa + x] as i32 - b[y * sb + x] as i32).abs();
        }
    }
    s
}

/// `median3_c` (mathops.h); x86 `mid_pred` is the same median of three.
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

// ---------------------------------------------------------------------------
// EPZS motion estimation (motion_est.c, motion_est_template.c)
// ---------------------------------------------------------------------------

const ME_MAP_SHIFT: u32 = 3;
const ME_MAP_MV_BITS: u32 = 11;
const ME_MAP_SIZE: usize = 64;

#[derive(Clone, Copy)]
struct MotionEst {
    map: [u32; ME_MAP_SIZE],
    score_map: [u32; ME_MAP_SIZE],
    map_generation: u32,
}

impl MotionEst {
    fn new() -> Self {
        Self {
            map: [0; ME_MAP_SIZE],
            score_map: [0; ME_MAP_SIZE],
            map_generation: 0,
        }
    }
}

/// `ff_epzs_motion_search` for the 16x16 fullpel path used by H.261.
/// `src`/`refp` point at the macroblock origin; `p` is
/// `[unused, left, top, topright, median]` in halfpel units.
#[allow(clippy::too_many_arguments)]
fn epzs_motion_search(
    me: &mut MotionEst,
    src: &[u8],
    sstride: usize,
    refp: &[u8],
    rstride: usize,
    base_x: i32,
    base_y: i32,
    p: &[[i32; 2]; 5],
    last_mv: &[[i32; 2]],
    ref_mv_scale: i32,
    ref_mv_xy: i32,
    ref_mv_stride: i32,
    first_slice_line: bool,
    xmin: i32,
    ymin: i32,
    xmax: i32,
    ymax: i32,
    mv0_threshold: i32,
) -> (i32, i32, i32) {
    let shift = 1;
    let mut best = [0i32, 0];
    let mut dmin: i32;
    let mut next_dir: i32 = -1;
    let mut map = me.map;
    let mut score_map = me.score_map;
    let mut map_generation = me.map_generation.wrapping_add(1 << (ME_MAP_MV_BITS * 2));
    if map_generation == 0 {
        map_generation = 1 << (ME_MAP_MV_BITS * 2);
        map = [0; ME_MAP_SIZE];
    }
    me.map_generation = map_generation;

    macro_rules! cmp_at {
        ($x:expr, $y:expr) => {{
            let x: i32 = $x;
            let y: i32 = $y;
            let off = (base_y + y) as isize * (rstride as isize) + (base_x + x) as isize;
            sad16(src, sstride, &refp[off as usize..], rstride)
        }};
    }
    macro_rules! check_mv {
        ($x:expr, $y:expr) => {{
            let x: i32 = $x;
            let y: i32 = $y;
            let key = ((y as u32) << ME_MAP_MV_BITS)
                .wrapping_add(x as u32)
                .wrapping_add(map_generation);
            let index = ((((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32)) as usize)
                & (ME_MAP_SIZE - 1);
            if map[index] != key {
                let d0 = cmp_at!(x, y);
                map[index] = key;
                score_map[index] = d0 as u32;
                let d = d0; // mv_penalty is all-zero for H.261
                if d < dmin {
                    dmin = d;
                    best = [x, y];
                }
            }
        }};
    }
    macro_rules! check_clipped_mv {
        ($x:expr, $y:expr) => {{
            let lx = ($x).max(xmin).min(xmax);
            let ly = ($y).max(ymin).min(ymax);
            check_mv!(lx, ly);
        }};
    }
    macro_rules! check_mv_dir {
        ($x:expr, $y:expr, $dir:expr) => {{
            let x: i32 = $x;
            let y: i32 = $y;
            let key = ((y as u32) << ME_MAP_MV_BITS)
                .wrapping_add(x as u32)
                .wrapping_add(map_generation);
            let index = ((((y as u32) << ME_MAP_SHIFT).wrapping_add(x as u32)) as usize)
                & (ME_MAP_SIZE - 1);
            if map[index] != key {
                let d0 = cmp_at!(x, y);
                map[index] = key;
                score_map[index] = d0 as u32;
                let d = d0;
                if d < dmin {
                    best = [x, y];
                    dmin = d;
                    next_dir = $dir;
                }
            }
        }};
    }

    dmin = sad16(src, sstride, &refp[(base_y as usize) * rstride + base_x as usize..], rstride);
    map[0] = map_generation;
    score_map[0] = dmin as u32;

    if first_slice_line {
        check_mv!(p[1][0] >> shift, p[1][1] >> shift);
        let lmv = last_mv[ref_mv_xy as usize];
        check_clipped_mv!(
            ((lmv[0] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32,
            ((lmv[1] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32
        );
    } else {
        if dmin < ((16 * 16 * mv0_threshold) >> 8)
            && (p[1][0] | p[1][1] | p[2][0] | p[2][1] | p[3][0] | p[3][1]) == 0
        {
            me.map = map;
            me.score_map = score_map;
            return (0, 0, dmin);
        }
        check_mv!(p[4][0] >> shift, p[4][1] >> shift);
        check_clipped_mv!(p[4][0] >> shift, (p[4][1] >> shift) - 1);
        check_clipped_mv!(p[4][0] >> shift, (p[4][1] >> shift) + 1);
        check_clipped_mv!((p[4][0] >> shift) - 1, p[4][1] >> shift);
        check_clipped_mv!((p[4][0] >> shift) + 1, p[4][1] >> shift);
        let lmv = last_mv[ref_mv_xy as usize];
        check_clipped_mv!(
            ((lmv[0] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32,
            ((lmv[1] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32
        );
        check_mv!(p[1][0] >> shift, p[1][1] >> shift);
        check_mv!(p[2][0] >> shift, p[2][1] >> shift);
        check_mv!(p[3][0] >> shift, p[3][1] >> shift);
    }

    if dmin > 16 * 16 * 4 {
        let lmv = last_mv[(ref_mv_xy + 1) as usize];
        check_clipped_mv!(
            ((lmv[0] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32,
            ((lmv[1] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32
        );
        // mb_y + 1 < end_mb_y: end_mb_y == mb_height in single-slice mode
        let lmv = last_mv[(ref_mv_xy + ref_mv_stride) as usize];
        check_clipped_mv!(
            ((lmv[0] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32,
            ((lmv[1] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16) as i32
        );
    }

    // diamond_search: dia_size is 0 => small_diamond_search.
    {
        // ensure the best point is in the map
        let key = ((best[1] as u32) << ME_MAP_MV_BITS)
            .wrapping_add(best[0] as u32)
            .wrapping_add(map_generation);
        let index = (((best[1] as u32) << ME_MAP_SHIFT).wrapping_add(best[0] as u32) as usize)
            & (ME_MAP_SIZE - 1);
        if map[index] != key {
            let d0 = cmp_at!(best[0], best[1]);
            score_map[index] = d0 as u32;
            map[index] = key;
        }
        loop {
            let dir = next_dir;
            let x = best[0];
            let y = best[1];
            next_dir = -1;
            if dir != 2 && x > xmin {
                check_mv_dir!(x - 1, y, 0);
            }
            if dir != 3 && y > ymin {
                check_mv_dir!(x, y - 1, 1);
            }
            if dir != 0 && x < xmax {
                check_mv_dir!(x + 1, y, 2);
            }
            if dir != 1 && y < ymax {
                check_mv_dir!(x, y + 1, 3);
            }
            if next_dir == -1 {
                break;
            }
        }
    }

    me.map = map;
    me.score_map = score_map;
    (best[0], best[1], dmin)
}

const FF_SQRT_TAB: [u8; 256] = [
    0, 16, 23, 28, 32, 36, 40, 43, 46, 48, 51, 54, 56, 58, 60, 62,
    64, 66, 68, 70, 72, 74, 76, 77, 79, 80, 82, 84, 85, 87, 88, 90,
    91, 92, 94, 95, 96, 98, 99, 100, 102, 103, 104, 105, 107, 108, 109, 110,
    111, 112, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 144, 145, 146, 147, 148, 149, 150, 151, 151, 152, 153, 154, 155, 156, 156,
    157, 158, 159, 160, 160, 161, 162, 163, 164, 164, 165, 166, 167, 168, 168, 169,
    170, 171, 171, 172, 173, 174, 174, 175, 176, 176, 177, 178, 179, 179, 180, 181,
    182, 182, 183, 184, 184, 185, 186, 186, 187, 188, 188, 189, 190, 190, 191, 192,
    192, 193, 194, 194, 195, 196, 196, 197, 198, 198, 199, 200, 200, 201, 202, 202,
    203, 204, 204, 205, 205, 206, 207, 207, 208, 208, 209, 210, 210, 211, 212, 212,
    213, 213, 214, 215, 215, 216, 216, 217, 218, 218, 219, 219, 220, 220, 221, 222,
    222, 223, 223, 224, 224, 225, 226, 226, 227, 227, 228, 228, 229, 230, 230, 231,
    231, 232, 232, 233, 233, 234, 235, 235, 236, 236, 237, 237, 238, 238, 239, 239,
    240, 240, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246, 246, 247, 247, 248,
    248, 249, 249, 250, 250, 251, 251, 252, 252, 253, 253, 254, 254, 255, 255, 255,
];

#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    let inv = if b == 1 {
        u32::MAX
    } else {
        (((1u64 << 32) + b as u64 - 1) / b as u64) as u32
    };
    ((a as u64 * inv as u64) >> 32) as u32
}

/// `ff_sqrt` (mathops.h).
fn ff_sqrt(a: u32) -> u32 {
    let mut b: u32;
    if a < 255 {
        return ((FF_SQRT_TAB[a as usize + 1] as u32) - 1) >> 4;
    } else if a < (1 << 12) {
        b = FF_SQRT_TAB[(a >> 4) as usize] as u32 >> 2;
    } else if a < (1 << 14) {
        b = FF_SQRT_TAB[(a >> 6) as usize] as u32 >> 1;
    } else if a < (1 << 16) {
        b = FF_SQRT_TAB[(a >> 8) as usize] as u32;
    } else {
        let s = ((a >> 16).ilog2()) >> 1;
        let c = a >> (s + 2);
        b = FF_SQRT_TAB[(c >> (s + 8)) as usize] as u32;
        b = fastdiv(c, b) + (b << s);
    }
    b - u32::from(a < b * b)
}

// ---------------------------------------------------------------------------
// Encoder state / bitstream
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Qcif,
    Cif,
}

impl Format {
    fn value(self) -> i32 {
        match self {
            Format::Qcif => 0,
            Format::Cif => 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PicType {
    I,
    P,
}

/// Subset of ffmpeg's `RateControlContext` needed for 1-pass encoding.
struct RateControl {
    pred_coeff: [f64; 5],
    pred_count: [f64; 5],
    i_cplx_sum: [f64; 5],
    p_cplx_sum: [f64; 5],
    mv_bits_sum: [f64; 5],
    frame_count: [f64; 5],
    last_qscale_for: [f64; 5],
    last_non_b_pict_type: usize,
    short_term_qsum: f64,
    short_term_qcount: f64,
    pass1_rc_eq_output_sum: f64,
    pass1_wanted_bits: f64,
    last_qscale: f64,
    last_mb_var_sum: i64,
    last_mc_mb_var_sum: i64,
    total_bits: i64,
}

impl RateControl {
    fn new() -> Self {
        Self {
            pred_coeff: [826.0; 5],
            pred_count: [1.0; 5],
            i_cplx_sum: [1.0; 5],
            p_cplx_sum: [1.0; 5],
            mv_bits_sum: [1.0; 5],
            frame_count: [1.0; 5],
            last_qscale_for: [590.0; 5],
            last_non_b_pict_type: 0,
            short_term_qsum: 0.001,
            short_term_qcount: 0.001,
            pass1_rc_eq_output_sum: 0.001,
            pass1_wanted_bits: 0.001,
            last_qscale: 0.0,
            last_mb_var_sum: 0,
            last_mc_mb_var_sum: 0,
            total_bits: 0,
        }
    }
}

/// Fixed encoder constants matching FFmpeg defaults for this build.
const FF_QP2LAMBDA: i32 = 118;
const FF_LAMBDA_SHIFT: i32 = 7;
const FF_LAMBDA_SCALE: i32 = 1 << FF_LAMBDA_SHIFT;
const FF_LAMBDA_MAX: i32 = 256 * 128 - 1;

/// H.261 encoder for yuv420p CIF/QCIF frames.
///
/// `open` takes the usual `AVCodecParameters`; `framerate` and `bit_rate`
/// drive the picture header and the one-pass rate control.  Use
/// [`with_qscale`](Self::with_qscale) for a fixed quantizer (ffmpeg `-q:v`)
/// and [`with_gop_size`](Self::with_gop_size) for the intra period.
pub struct H261Encoder {
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,

    width: i32,
    height: i32,
    format: Format,
    mb_width: i32,
    mb_height: i32,

    /// Fixed quantizer (ffmpeg `-q:v` / AV_CODEC_FLAG_QSCALE). `None` =>
    /// one-pass rate control from the bitrate.
    qscale_opt: Option<i32>,
    qscale: i32,
    picture_number: i32,
    gob_number: i32,
    mb_skip_run: i32,
    last_mv: [i32; 2],
    gop_size: i32,

    // MPV-like per-frame state
    mb_stride: i32,
    b8_stride: i32,
    /// Current reconstructed picture and the reference (previous) one.
    cur: [Vec<u8>; 3],
    refp: [Vec<u8>; 3],
    mb_type_tab: Vec<u32>,
    mb_var: Vec<i32>,
    mc_mb_var: Vec<i32>,
    p_mv: Vec<[i32; 2]>,
    /// Per-8x8 motion vectors of the current picture (`cur_pic.motion_val`),
    /// zeroed at every frame start.
    motion_val: Vec<[i32; 2]>,
    me: MotionEst,
    mb_var_sum: i64,
    mc_mb_var_sum: i64,
    scene_change_score: f64,
    lambda: i32,
    raster_end: [usize; 64],
    /// Reconstructed block coefficients / last nonzero index.
    block: [[i16; 64]; 6],
    block_last_index: [i32; 6],

    // rate control
    rc: RateControl,
    bit_rate: i64,
    fps: f64,
    framerate: (i32, i32),
    bit_rate_tolerance: f64,
    frame_bits: i64,

    perm: [u8; 64],
    scan: ScanTable,
    quant: QuantTables,
}

impl Default for H261Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H261Encoder {
    #[must_use]
    pub fn new() -> Self {
        let perm = idct_permutation();
        Self {
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            width: 0,
            height: 0,
            format: Format::Qcif,
            mb_width: 0,
            mb_height: 0,
            qscale_opt: None,
            qscale: 2,
            picture_number: 0,
            gob_number: 0,
            mb_skip_run: 0,
            last_mv: [0, 0],
            gop_size: 12,
            mb_stride: 0,
            b8_stride: 0,
            cur: [Vec::new(), Vec::new(), Vec::new()],
            refp: [Vec::new(), Vec::new(), Vec::new()],
            mb_type_tab: Vec::new(),
            mb_var: Vec::new(),
            mc_mb_var: Vec::new(),
            p_mv: Vec::new(),
            motion_val: Vec::new(),
            me: MotionEst::new(),
            mb_var_sum: 0,
            mc_mb_var_sum: 0,
            scene_change_score: 0.0,
            lambda: 0,
            raster_end: [0; 64],
            block: [[0i16; 64]; 6],
            block_last_index: [0; 6],
            rc: RateControl::new(),
            bit_rate: 200_000,
            fps: 25.0,
            framerate: (25, 1),
            bit_rate_tolerance: 4_000_000.0,
            frame_bits: 0,
            perm,
            scan: init_scantable(&perm),
            quant: QuantTables::new(&perm),
        }
    }

    /// Force a fixed quantizer instead of rate control (ffmpeg `-q:v`).
    #[must_use]
    pub fn with_qscale(mut self, qscale: Option<i32>) -> Self {
        self.qscale_opt = qscale;
        self
    }

    /// Set the GOP size (ffmpeg `-g`). `0`/`1` mean intra-only, matching
    /// `ff_mpv_encode_init` (which then resets the stored size to 12).
    #[must_use]
    pub fn with_gop_size(mut self, gop_size: i32) -> Self {
        self.gop_size = gop_size;
        self
    }

    /// `h261_encode_init`: size validation is done in `open`.
    fn configure(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if (par.width, par.height) == (176, 144) {
            self.format = Format::Qcif;
        } else if (par.width, par.height) == (352, 288) {
            self.format = Format::Cif;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format >= 0 && par.format != AV_PIX_FMT_YUV420P {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.mb_width = (par.width + 15) / 16;
        self.mb_height = (par.height + 15) / 16;
        self.bit_rate = if par.bit_rate > 0 { par.bit_rate } else { 200_000 };
        self.framerate = if par.framerate.num > 0 && par.framerate.den > 0 {
            (par.framerate.num, par.framerate.den)
        } else {
            (25, 1)
        };
        self.fps = f64::from(self.framerate.0) / f64::from(self.framerate.1);

        // ff_mpv_init_context_frame() layout fields we need.
        self.mb_stride = self.mb_width + 1;
        self.b8_stride = self.mb_width * 2 + 1;
        let mb_array = (self.mb_height * self.mb_stride) as usize;
        self.mb_type_tab = vec![0u32; mb_array];
        self.mb_var = vec![0i32; mb_array];
        self.mc_mb_var = vec![0i32; mb_array];
        let mv_size = ((self.mb_height + 2) * self.mb_stride + 1) as usize;
        self.p_mv = vec![[0i32; 2]; mv_size];
        let b8_array = (self.b8_stride * self.mb_height * 2) as usize;
        self.motion_val = vec![[0i32; 2]; b8_array];
        let (w, h) = (self.width as usize, self.height as usize);
        for i in 0..3 {
            let (pw, ph) = if i == 0 { (w, h) } else { (w / 2, h / 2) };
            self.cur[i] = vec![0u8; pw * ph];
            self.refp[i] = vec![0u8; pw * ph];
        }
        let mut end = 0usize;
        for i in 0..64 {
            end = end.max(self.scan.permutated[i] as usize);
            self.raster_end[i] = end;
        }
        Ok(())
    }

    // -- picture / GOB headers (h261enc.c) --------------------------------

    fn encode_picture_header(&mut self, pb: &mut PutBitContext, pict_type: PicType) {
        pb.put_bits(20, 0x10); // PSC

        // temp_ref = picture_number * 30000 * time_base.num / (1001 * time_base.den)
        // with time_base = 1 / framerate.
        let temp_ref = (self.picture_number as i64 * 30000 * self.framerate.1 as i64
            / (1001 * self.framerate.0 as i64)) as i32;
        pb.put_bits(5, (temp_ref as u32 & 0x1f) as u64); // TemporalReference

        pb.put_bits(1, 0); // split screen off
        pb.put_bits(1, 0); // camera off
        pb.put_bits(1, u64::from(pict_type == PicType::I)); // freeze picture release
        pb.put_bits(1, self.format.value() as u64); // 0 == QCIF, 1 == CIF
        pb.put_bits(1, 1); // still image mode
        pb.put_bits(1, 1); // reserved
        pb.put_bits(1, 0); // no PEI

        self.gob_number = self.format.value() - 1;
        self.mb_skip_run = 0;
    }

    fn encode_gob_header(&mut self, pb: &mut PutBitContext) {
        if self.format == Format::Qcif {
            self.gob_number += 2;
        } else {
            self.gob_number += 1;
        }
        pb.put_bits(16, 1); // GBSC
        pb.put_bits(4, self.gob_number as u64); // GN
        pb.put_bits(5, self.qscale as u64); // GQUANT
        pb.put_bits(1, 0); // no GEI
        self.mb_skip_run = 0;
        self.last_mv = [0, 0];
    }

    /// `ff_h261_reorder_mb_index`: returns the (possibly GOB-reordered)
    /// macroblock coordinates.
    fn reorder_mb_index(&mut self, pb: &mut PutBitContext, mb_x: i32, mb_y: i32) -> (i32, i32) {
        let mut index = mb_x + mb_y * self.mb_width;
        let mut x = mb_x;
        let mut y = mb_y;

        if index % 11 == 0 {
            if index % 33 == 0 {
                self.encode_gob_header(pb);
            }
            self.last_mv = [0, 0];
        }

        if self.format == Format::Cif {
            x = index % 11;
            index /= 11;
            y = index % 3;
            index /= 3;
            x += 11 * (index % 2);
            index /= 2;
            y += 3 * index;
        }
        (x, y)
    }

    // -- macroblock / block encoding --------------------------------------

    fn encode_block(&self, pb: &mut PutBitContext, block: &mut [i16; 64],
                    last_index: i32, mb_intra: bool) {
        let mut i: usize;
        if mb_intra {
            // Intra DC coefficient.
            let mut level = block[0] as i32;
            if level > 254 {
                level = 254;
                block[0] = 254;
            } else if level < 1 {
                level = 1;
                block[0] = 1;
            }
            if level == 128 {
                pb.put_bits(8, 0xff);
            } else {
                pb.put_bits(8, level as u64);
            }
            i = 1;
        } else if (block[0] == 1 || block[0] == -1) && last_index > -1 {
            // special case for the first AC coefficient
            pb.put_bits(2, if block[0] > 0 { 2 } else { 3 });
            i = 1;
        } else {
            i = 0;
        }

        // AC coefficients.
        let lut = vlc_lut();
        let mut last_non_zero = i as i32 - 1;
        while (i as i32) <= last_index {
            let j = self.scan.permutated[i] as usize;
            let level = block[j] as i32;
            if level != 0 {
                let run = i as i32 - last_non_zero - 1;
                let mut coded = false;
                if run as usize <= H261_MAX_RUN
                    && (level + H261_MAX_LEVEL) as u32 <= 2 * H261_MAX_LEVEL as u32
                {
                    let e = lut[run as usize][(level + H261_MAX_LEVEL) as usize];
                    if e.0 != 0 {
                        pb.put_bits(e.0 as i32, e.1 as u64);
                        coded = true;
                    }
                }
                if !coded {
                    pb.put_bits(6 + 6, ((1 << 6) | run) as u64);
                    pb.put_bits(8, (level as u32 & 0xff) as u64);
                }
                last_non_zero = i as i32;
            }
            i += 1;
        }
        if last_index > -1 {
            pb.put_bits(2, 0x2); // EOB
        }
    }

    fn get_cbp(last_index: &[i32; 6]) -> i32 {
        let mut cbp = 0;
        for i in 0..6 {
            if last_index[i] >= 0 {
                cbp |= 1 << (5 - i);
            }
        }
        cbp
    }

    fn encode_motion(pb: &mut PutBitContext, val: i32) {
        let (len, code) = mv_codes()[(32 + val) as usize];
        pb.put_bits(len as i32, code as u64);
    }

    /// `h261_encode_mb` (no adaptive quant, no loop filter).
    fn encode_mb(&mut self, pb: &mut PutBitContext, motion_x: i32, motion_y: i32,
                 mb_intra: bool) {
        let mut cbp = 63;
        let mut mvd = 0;
        if !mb_intra {
            cbp = Self::get_cbp(&self.block_last_index);
            mvd = motion_x | motion_y;
            if (cbp | mvd) == 0 {
                // skip macroblock
                self.mb_skip_run += 1;
                self.last_mv = [0, 0];
                return;
            }
        }

        pb.put_bits(MBA_BITS[self.mb_skip_run as usize] as i32,
                    MBA_CODE[self.mb_skip_run as usize] as u64);
        self.mb_skip_run = 0;

        let mut mtype = 0usize;
        if !mb_intra {
            mtype += 1;
            if mvd != 0 {
                mtype += 3;
            }
            if cbp != 0 {
                mtype += 1;
            }
        }
        pb.put_bits(MTYPE_BITS[mtype] as i32, 1);
        let mt = MTYPE_MAP[mtype];

        if mt & MT_MC != 0 {
            let mv_diff_x = (motion_x >> 1) - self.last_mv[0];
            let mv_diff_y = (motion_y >> 1) - self.last_mv[1];
            self.last_mv = [motion_x >> 1, motion_y >> 1];
            Self::encode_motion(pb, mv_diff_x);
            Self::encode_motion(pb, mv_diff_y);
        }
        if mt & MT_CBP != 0 {
            let e = CBP_TAB[cbp as usize - 1];
            pb.put_bits(e[1] as i32, e[0] as u64);
        }
        let mut blocks = self.block;
        for i in 0..6 {
            self.encode_block(pb, &mut blocks[i], self.block_last_index[i], mb_intra);
        }
        self.block = blocks;
        if mt & MT_MC == 0 {
            self.last_mv = [0, 0];
        }
    }

    // -- motion estimation / reconstruction -------------------------------

    /// `ff_estimate_p_frame_motion` for every macroblock (EPZS search,
    /// simple MB decision).
    fn me_pass(&mut self, frame: &AVFrame) {
        self.scene_change_score = 0.0;
        self.mb_var_sum = 0;
        self.mc_mb_var_sum = 0;
        // cur_pic.motion_val is allocated with ZERO_EVERY_TIME.
        self.motion_val.fill([0, 0]);
        let stride = frame.linesize[0].max(0) as usize;
        let y = frame.plane(0);
        let refstride = self.width as usize;
        let refy = self.refp[0].clone();
        let lambda = self.lambda;
        let lambda2 =
            ((lambda as i64 * lambda as i64 + FF_LAMBDA_SCALE as i64 / 2) >> FF_LAMBDA_SHIFT) as i32;
        let mb_penalty = lambda >> FF_LAMBDA_SHIFT;
        let b8_stride = self.b8_stride;
        let mb_stride = self.mb_stride;
        let mb_width = self.mb_width;
        let mb_height = self.mb_height;
        let _ = mb_height;

        for mb_y in 0..self.mb_height {
            let first_slice_line = mb_y == 0;
            for mb_x in 0..self.mb_width {
                let xy = (mb_y * mb_stride + mb_x) as usize;
                let px = mb_x as usize * 16;
                let py = mb_y as usize * 16;
                let pix = &y[py * stride + px..];

                // get_limits(): H.261 search range.
                let xmin = if px > 15 { -15 } else { 0 };
                let ymin = if py > 15 { -15 } else { 0 };
                let xmax = if px < mb_width as usize * 16 - 16 { 15 } else { 0 };
                let ymax = if py < mb_height as usize * 16 - 16 { 15 } else { 0 };

                let mot_xy = 2 * mb_x + 2 * mb_y * b8_stride;
                let mval = |idx: i32| -> [i32; 2] {
                    if idx < 0 {
                        [0, 0]
                    } else {
                        self.motion_val.get(idx as usize).copied().unwrap_or([0, 0])
                    }
                };
                let mut p_left = mval(mot_xy - 1);
                if p_left[0] > (xmax << 1) {
                    p_left[0] = xmax << 1;
                }
                let mut p_top = [0i32; 2];
                let mut p_topright = [0i32; 2];
                let mut p_median = [0i32; 2];
                if !first_slice_line {
                    p_top = mval(mot_xy - b8_stride);
                    p_topright = mval(mot_xy - b8_stride + 2);
                    if p_top[1] > (ymax << 1) {
                        p_top[1] = ymax << 1;
                    }
                    if p_topright[0] < (xmin << 1) {
                        p_topright[0] = xmin << 1;
                    }
                    if p_topright[1] > (ymax << 1) {
                        p_topright[1] = ymax << 1;
                    }
                    p_median = [
                        mid_pred(p_left[0], p_top[0], p_topright[0]),
                        mid_pred(p_left[1], p_top[1], p_topright[1]),
                    ];
                }
                // H.261 (out_format != FMT_H263) uses P_LEFT as the predictor.
                let p = [[0, 0], p_left, p_top, p_topright, p_median];

                let (mx, my, dmin) = epzs_motion_search(
                    &mut self.me,
                    pix,
                    stride,
                    &refy,
                    refstride,
                    px as i32,
                    py as i32,
                    &p,
                    &self.p_mv,
                    32768,
                    xy as i32,
                    mb_stride,
                    first_slice_line,
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                    256,
                );

                let sum = pix_sum16(pix, stride);
                let norm = pix_norm1_16(pix, stride);
                let varc = norm
                    .wrapping_sub(sum.wrapping_mul(sum) >> 8)
                    .wrapping_add(500) as i32;
                self.mb_var[xy] = (varc + 128) >> 8;
                self.mb_var_sum += self.mb_var[xy] as i64;

                let off = (py as isize + my as isize) * (refstride as isize)
                    + px as isize
                    + mx as isize;
                let vard = sse16(pix, stride, &refy[off as usize..], refstride) as i32;
                self.mc_mb_var[xy] = (vard + 128) >> 8;
                self.mc_mb_var_sum += self.mc_mb_var[xy] as i64;

                // no_sub_motion_search: fullpel -> halfpel
                let mx = mx * 2;
                let my = my * 2;
                // set_p_mv_tables(mv4 = 1)
                self.p_mv[xy] = [mx, my];
                let mot = mot_xy as usize;
                self.motion_val[mot] = [mx, my];
                self.motion_val[mot + 1] = [mx, my];
                self.motion_val[mot + b8_stride as usize] = [mx, my];
                self.motion_val[mot + b8_stride as usize + 1] = [mx, my];

                let mean = ((sum + 128) >> 8) as u8;
                let intra_score = sad16_mean(mean, pix, stride) + mb_penalty * 16;
                self.mb_type_tab[xy] = if intra_score < dmin {
                    CANDIDATE_MB_TYPE_INTRA
                } else {
                    CANDIDATE_MB_TYPE_INTER
                };

                let p_score = vard.min(varc - 500 + (lambda2 >> FF_LAMBDA_SHIFT) * 100);
                let i_score = varc - 500 + (lambda2 >> FF_LAMBDA_SHIFT) * 20;
                self.scene_change_score += ff_sqrt(p_score.max(0) as u32) as f64
                    - ff_sqrt(i_score.max(0) as u32) as f64;
            }
        }
    }

    fn mc_mb(&mut self, ex: i32, ey: i32, motion: [i32; 2]) {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w / 2;
        let ch = h / 2;
        let sx = ex * 16 + (motion[0] >> 1);
        let sy = ey * 16 + (motion[1] >> 1);
        // H.261 chroma: mx = motion_x / 4 (truncating division).
        let ux = ex * 8 + motion[0] / 4;
        let uy = ey * 8 + motion[1] / 4;
        let d = ex as usize * 16;
        let e = ey as usize * 16;
        copy_block(&mut self.cur[0][e * w + d..], w, &self.refp[0], w, sx, sy, 16, 16,
                   w as i32, h as i32);
        copy_block(&mut self.cur[1][(e / 2) * cw + d / 2..], cw, &self.refp[1], cw,
                   ux, uy, 8, 8, cw as i32, ch as i32);
        copy_block(&mut self.cur[2][(e / 2) * cw + d / 2..], cw, &self.refp[2], cw,
                   ux, uy, 8, 8, cw as i32, ch as i32);
    }

    fn unquant_intra(block: &mut [i16; 64], n: usize, qscale: i32, raster_end: &[usize; 64],
                     last_index: i32) {
        let _ = n;
        let qmul = qscale << 1;
        block[0] *= 8; // y_dc_scale / c_dc_scale
        let qadd = (qscale - 1) | 1;
        let ncoeffs = raster_end[last_index.max(0) as usize];
        for i in 1..=ncoeffs {
            let level = block[i] as i32;
            if level != 0 {
                block[i] = (if level < 0 { level * qmul - qadd } else { level * qmul + qadd })
                    as i16;
            }
        }
    }

    fn unquant_inter(block: &mut [i16; 64], qscale: i32, raster_end: &[usize; 64],
                     last_index: i32) {
        let qadd = (qscale - 1) | 1;
        let qmul = qscale << 1;
        let ncoeffs = raster_end[last_index.max(0) as usize];
        for i in 0..=ncoeffs {
            let level = block[i] as i32;
            if level != 0 {
                block[i] = (if level < 0 { level * qmul - qadd } else { level * qmul + qadd })
                    as i16;
            }
        }
    }

    /// Undo the IDCT input permutation (the C simple_idct expects the
    /// natural coefficient order; the permuted order is for the SIMD IDCT).
    fn unpermute(&self, block: &[i16; 64]) -> [i16; 64] {
        let mut nat = [0i16; 64];
        for j in 0..64 {
            nat[j] = block[self.perm[j] as usize];
        }
        nat
    }

    fn put_block(&mut self, n: usize, ex: i32, ey: i32, block: &mut [i16; 64]) {
        let mut nat = self.unpermute(block);
        let block = &mut nat;
        let stride = self.width as usize;
        match n {
            0..=3 => {
                let bx = ex as usize * 16 + (n & 1) * 8;
                let by = ey as usize * 16 + (n >> 1) * 8;
                idct_put(&mut self.cur[0][by * stride + bx..], stride, block);
            }
            4 => {
                let s = stride / 2;
                idct_put(&mut self.cur[1][ey as usize * 8 * s + ex as usize * 8..], s, block);
            }
            _ => {
                let s = stride / 2;
                idct_put(&mut self.cur[2][ey as usize * 8 * s + ex as usize * 8..], s, block);
            }
        }
    }

    fn add_block(&mut self, n: usize, ex: i32, ey: i32, block: &mut [i16; 64]) {
        let mut nat = self.unpermute(block);
        let block = &mut nat;
        let stride = self.width as usize;
        match n {
            0..=3 => {
                let bx = ex as usize * 16 + (n & 1) * 8;
                let by = ey as usize * 16 + (n >> 1) * 8;
                idct_add(&mut self.cur[0][by * stride + bx..], stride, block);
            }
            4 => {
                let s = stride / 2;
                idct_add(&mut self.cur[1][ey as usize * 8 * s + ex as usize * 8..], s, block);
            }
            _ => {
                let s = stride / 2;
                idct_add(&mut self.cur[2][ey as usize * 8 * s + ex as usize * 8..], s, block);
            }
        }
    }

    fn encode_mb_intra(&mut self, pb: &mut PutBitContext, frame: &AVFrame, ex: i32, ey: i32) {
        let ls = frame.linesize[0].max(0) as usize;
        let cs = frame.linesize[1].max(0) as usize;
        let px = ex as usize * 16;
        let py = ey as usize * 16;
        let y = frame.plane(0);
        let u = frame.plane(1);
        let v = frame.plane(2);
        Self::get_pixels(&mut self.block[0], &y[py * ls + px..], ls);
        Self::get_pixels(&mut self.block[1], &y[py * ls + px + 8..], ls);
        Self::get_pixels(&mut self.block[2], &y[(py + 8) * ls + px..], ls);
        Self::get_pixels(&mut self.block[3], &y[(py + 8) * ls + px + 8..], ls);
        Self::get_pixels(&mut self.block[4], &u[(py / 2) * cs + px / 2..], cs);
        Self::get_pixels(&mut self.block[5], &v[(py / 2) * cs + px / 2..], cs);

        for n in 0..6 {
            let (last, overflow) = dct_quantize_simd(
                &mut self.block[n], self.qscale, &self.quant, &self.perm, 127, true,
            );
            self.block_last_index[n] = last;
            if overflow {
                clip_coeffs(&mut self.block[n], last, 127, -127, &self.scan, true);
            }
        }

        self.encode_mb(pb, 0, 0, true);

        if !self.is_intra_only() {
            for n in 0..6 {
                let mut b = self.block[n];
                Self::unquant_intra(&mut b, n, self.qscale, &self.raster_end,
                                    self.block_last_index[n]);
                self.put_block(n, ex, ey, &mut b);
            }
        }
    }

    fn encode_mb_inter(&mut self, pb: &mut PutBitContext, frame: &AVFrame, ex: i32, ey: i32,
                       motion: [i32; 2]) {
        let ls = frame.linesize[0].max(0) as usize;
        let cs = frame.linesize[1].max(0) as usize;
        let px = ex as usize * 16;
        let py = ey as usize * 16;
        let y = frame.plane(0);
        let u = frame.plane(1);
        let v = frame.plane(2);

        self.mc_mb(ex, ey, motion);

        // diff_pixels
        let w = self.width as usize;
        let cw = w / 2;
        let d = ex as usize * 16;
        let e = ey as usize * 16;
        for yy in 0..16 {
            for xx in 0..16 {
                self.block[(xx / 8) + 2 * (yy / 8)][(yy % 8) * 8 + xx % 8] =
                    y[(py + yy) * ls + px + xx] as i16 - self.cur[0][(e + yy) * w + d + xx] as i16;
            }
        }
        for yy in 0..8 {
            for xx in 0..8 {
                self.block[4][yy * 8 + xx] =
                    u[(py / 2 + yy) * cs + px / 2 + xx] as i16
                        - self.cur[1][(e / 2 + yy) * cw + d / 2 + xx] as i16;
                self.block[5][yy * 8 + xx] =
                    v[(py / 2 + yy) * cs + px / 2 + xx] as i16
                        - self.cur[2][(e / 2 + yy) * cw + d / 2 + xx] as i16;
            }
        }

        let mut skip_dct = [false; 6];
        let xy = (ey * self.mb_stride + ex) as usize;
        if self.mc_mb_var[xy] < 2 * self.qscale * self.qscale {
            let vend = 20 * self.qscale;
            // luma blocks
            for n in 0..4 {
                let bx = px + (n & 1) * 8;
                let by = py + (n >> 1) * 8;
                let dx = d + (n & 1) * 8;
                let dy = e + (n >> 1) * 8;
                if sad8(&y[by * ls + bx..], ls, &self.cur[0][dy * w + dx..], w) < vend {
                    skip_dct[n] = true;
                }
            }
            if sad8(&u[(py / 2) * cs + px / 2..], cs,
                    &self.cur[1][(e / 2) * cw + d / 2..], cw) < vend {
                skip_dct[4] = true;
            }
            if sad8(&v[(py / 2) * cs + px / 2..], cs,
                    &self.cur[2][(e / 2) * cw + d / 2..], cw) < vend {
                skip_dct[5] = true;
            }
        }

        for n in 0..6 {
            if skip_dct[n] {
                self.block_last_index[n] = -1;
            } else {
                let (last, overflow) = dct_quantize_simd(
                    &mut self.block[n], self.qscale, &self.quant, &self.perm, 127, false,
                );
                self.block_last_index[n] = last;
                if overflow {
                    clip_coeffs(&mut self.block[n], last, 127, -127, &self.scan, false);
                }
            }
        }

        self.encode_mb(pb, motion[0], motion[1], false);

        for n in 0..6 {
            if self.block_last_index[n] >= 0 {
                let mut b = self.block[n];
                Self::unquant_inter(&mut b, self.qscale, &self.raster_end,
                                    self.block_last_index[n]);
                self.add_block(n, ex, ey, &mut b);
            }
        }
    }

    // -- frame encoding ---------------------------------------------------

    fn get_pixels(dst: &mut [i16; 64], src: &[u8], stride: usize) {
        for y in 0..8 {
            for x in 0..8 {
                dst[y * 8 + x] = src[y * stride + x] as i16;
            }
        }
    }

    /// Encode one frame; returns the packet payload.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let mut pict_type = if self.is_intra_only() || self.picture_number % self.gop_size() == 0 {
            PicType::I
        } else {
            PicType::P
        };

        // encode_picture(): lambda for the ME penalty factors comes from the
        // previous frame's quality; update_qscale() converts it.
        self.lambda = if let Some(q) = self.qscale_opt {
            q * FF_QP2LAMBDA
        } else {
            self.rc.last_qscale as i32
        };
        self.update_qscale(self.lambda);

        let w = self.width as usize;
        let h = self.height as usize;
        if frame.format >= 0 && frame.format != AV_PIX_FMT_YUV420P {
            return Err(AVERROR_INVALIDDATA);
        }
        if frame.linesize[0] < self.width
            || frame.linesize[1] < self.width / 2
            || frame.linesize[2] < self.width / 2
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let luma_stride = frame.linesize[0] as usize;
        let chroma_stride = frame.linesize[1] as usize;
        if frame.plane(0).len() < luma_stride * h
            || frame.plane(1).len() < chroma_stride * (h / 2)
            || frame.plane(2).len() < chroma_stride * (h / 2)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        // --- motion estimation / variance pass ---
        if pict_type == PicType::P {
            self.me_pass(frame);
        } else {
            for i in 0..(self.mb_stride * self.mb_height) as usize {
                self.mb_type_tab[i] = CANDIDATE_MB_TYPE_INTRA;
            }
            self.mc_mb_var_sum = 0;
            self.mb_var_sum = if self.qscale_opt.is_none() {
                self.frame_variances(frame)
            } else {
                0
            };
        }

        // Scene change detection (scenechange_threshold defaults to 0).
        if pict_type == PicType::P && self.scene_change_score > 0.0 {
            pict_type = PicType::I;
            for i in 0..(self.mb_stride * self.mb_height) as usize {
                self.mb_type_tab[i] = CANDIDATE_MB_TYPE_INTRA;
            }
        }

        // --- estimate_qp ---
        if let Some(q) = self.qscale_opt {
            self.lambda = q * FF_QP2LAMBDA;
        } else {
            let pts = if frame.pts == i64::MIN {
                self.picture_number as f64
            } else {
                frame.pts as f64
            };
            let q = self.rate_estimate_qscale(
                pict_type,
                self.mb_var_sum,
                self.mc_mb_var_sum,
                pts,
            );
            self.lambda = q.max(1.0) as i32;
        }
        self.update_qscale(self.lambda);
        if self.qscale < 3 && pict_type == PicType::I && self.qscale_opt.is_none() {
            self.qscale = 3; // reduce clipping problems
        }
        let mut pb = PutBitContext::with_capacity(w * h);
        self.encode_picture_header(&mut pb, pict_type);

        for mb_y in 0..self.mb_height {
            for mb_x in 0..self.mb_width {
                let (ex, ey) = self.reorder_mb_index(&mut pb, mb_x, mb_y);
                let xy = (ey * self.mb_stride + ex) as usize;
                if self.mb_type_tab[xy] & CANDIDATE_MB_TYPE_INTRA != 0 {
                    self.encode_mb_intra(&mut pb, frame, ex, ey);
                } else {
                    let motion = self.p_mv[xy];
                    self.encode_mb_inter(&mut pb, frame, ex, ey, motion);
                }
            }
        }

        pb.flush_put_bits();
        let out = pb.output().to_vec();
        self.frame_bits = (out.len() * 8) as i64;
        self.rc.total_bits += self.frame_bits;
        self.picture_number += 1;
        // frame_end(): the reconstructed picture becomes the reference.
        std::mem::swap(&mut self.refp, &mut self.cur);
        Ok(out)
    }

    fn gop_size(&self) -> i32 {
        if self.gop_size <= 1 {
            12
        } else {
            self.gop_size
        }
    }

    fn is_intra_only(&self) -> bool {
        self.gop_size <= 1
    }

    /// `mb_var_thread`: spatial complexity sum for I-frame rate control.
    fn frame_variances(&self, frame: &AVFrame) -> i64 {
        let stride = frame.linesize[0].max(0) as usize;
        let y = frame.plane(0);
        let mut sum_var: i64 = 0;
        for mb_y in 0..self.mb_height as usize {
            for mb_x in 0..self.mb_width as usize {
                let pix = &y[mb_y * 16 * stride + mb_x * 16..];
                let sum = pix_sum16(pix, stride);
                let norm = pix_norm1_16(pix, stride);
                let varc = (norm
                    .wrapping_sub(sum.wrapping_mul(sum) >> 8)
                    .wrapping_add(500)
                    .wrapping_add(128))
                    >> 8;
                sum_var += varc as i64;
            }
        }
        sum_var
    }

    fn update_qscale(&mut self, lambda: i32) {
        let mut q = (lambda * 139 + FF_LAMBDA_SCALE * 64) >> (FF_LAMBDA_SHIFT + 7);
        q = q.clamp(2, 31);
        self.qscale = q;
    }

    fn get_qminmax(pict_type: PicType) -> (i32, i32) {
        let mut qmin = 2 * FF_QP2LAMBDA;
        let mut qmax = 31 * FF_QP2LAMBDA;
        if pict_type == PicType::I {
            // C: (int)(qmin * FFABS(i_quant_factor) + i_quant_offset + 0.5)
            // with a float factor and double 0.5.
            let factor = 0.8f32;
            qmin = ((qmin as f32 * factor) as f64 + 0.0 + 0.5) as i32;
            qmax = ((qmax as f32 * factor) as f64 + 0.0 + 0.5) as i32;
        }
        qmin = qmin.clamp(1, FF_LAMBDA_MAX);
        qmax = qmax.clamp(1, FF_LAMBDA_MAX);
        if qmax < qmin {
            qmax = qmin;
        }
        (qmin, qmax)
    }

    fn get_diff_limited_q(&mut self, pict_type: PicType, q: f64) -> f64 {
        let pi = 1usize; // AV_PICTURE_TYPE_I
        let pp = 2usize; // AV_PICTURE_TYPE_P
        let mut q = q;
        let last_p_q = self.rc.last_qscale_for[pp];
        let last_non_b_q = self.rc.last_qscale_for[self.rc.last_non_b_pict_type];
        let _ = last_non_b_q;

        if pict_type == PicType::I
            && (-0.8f32 > 0.0 || self.rc.last_non_b_pict_type == pp)
        {
            q = last_p_q * (-0.8f64).abs() + 0.0;
        }
        if q < 1.0 {
            q = 1.0;
        }

        let ptype = if pict_type == PicType::I { pi } else { pp };
        if self.rc.last_non_b_pict_type == ptype || ptype != pi {
            let last_q = self.rc.last_qscale_for[ptype];
            let maxdiff = (FF_QP2LAMBDA * 3) as f64;
            if q > last_q + maxdiff {
                q = last_q + maxdiff;
            } else if q < last_q - maxdiff {
                q = last_q - maxdiff;
            }
        }

        self.rc.last_qscale_for[ptype] = q;
        if ptype != 3 {
            self.rc.last_non_b_pict_type = ptype;
        }
        q
    }

    /// `ff_rate_estimate_qscale` for the 1-pass, non-PASS2 path.
    fn rate_estimate_qscale(
        &mut self,
        pict_type: PicType,
        mb_var_sum: i64,
        mc_mb_var_sum: i64,
        pts: f64,
    ) -> f64 {
        let ptype = if pict_type == PicType::I { 1usize } else { 2usize };
        let (qmin, qmax) = Self::get_qminmax(pict_type);
        let picture_number = self.picture_number;

        // update predictors
        if picture_number > 2 {
            let last_var = if self.rc.last_non_b_pict_type == 1 {
                self.rc.last_mb_var_sum
            } else {
                self.rc.last_mc_mb_var_sum
            };
            let var = (last_var as f64).sqrt();
            let q = self.rc.last_qscale;
            let size = self.frame_bits as f64; // stuffing_bits == 0
            let new_coeff = size * q / (var + 1.0);
            if var >= 10.0 {
                let last_ptype = self.rc.last_non_b_pict_type;
                self.rc.pred_count[last_ptype] *= 0.4;
                self.rc.pred_coeff[last_ptype] *= 0.4;
                self.rc.pred_count[last_ptype] += 1.0;
                self.rc.pred_coeff[last_ptype] += new_coeff;
            }
        }

        // wanted_bits: bit_rate * pts / fps (pts in time_base units)
        let _ = picture_number;
        let wanted_bits = self.bit_rate as f64 * pts / self.fps;
        let diff = self.rc.total_bits as f64 - wanted_bits;
        let mut br_compensation = (self.bit_rate_tolerance - diff) / self.bit_rate_tolerance;
        if br_compensation <= 0.0 {
            br_compensation = 0.001;
        }

        let var = if pict_type == PicType::I { mb_var_sum } else { mc_mb_var_sum };
        let rce_qscale = (FF_QP2LAMBDA * 2) as f64;
        let var_sqrt = (var as f64).sqrt();
        let bits = self.rc.pred_coeff[ptype] * var_sqrt / (rce_qscale * self.rc.pred_count[ptype]);
        let (i_tex_bits, p_tex_bits, mv_bits);
        if pict_type == PicType::I {
            i_tex_bits = bits;
            p_tex_bits = 0.0;
            mv_bits = 0.0;
        } else {
            i_tex_bits = 0.0;
            p_tex_bits = bits * 0.9;
            mv_bits = bits * 0.1;
        }
        self.rc.i_cplx_sum[ptype] += i_tex_bits * rce_qscale;
        self.rc.p_cplx_sum[ptype] += p_tex_bits * rce_qscale;
        self.rc.mv_bits_sum[ptype] += mv_bits;
        self.rc.frame_count[ptype] += 1.0;

        let rate_factor =
            self.rc.pass1_wanted_bits / self.rc.pass1_rc_eq_output_sum * br_compensation;

        // get_qscale with the default rc_eq "tex^qComp"
        let tex = (i_tex_bits + p_tex_bits) * rce_qscale;
        let mut expr = tex.powf(0.5);
        self.rc.pass1_rc_eq_output_sum += expr;
        expr *= rate_factor;
        if expr < 0.0 {
            expr = 0.0;
        }
        expr += 1.0;
        let mut q = rce_qscale * (i_tex_bits + p_tex_bits + 1.0) / expr;
        // I/B difference: i_quant_factor is negative => q *= 0.8.
        if pict_type == PicType::I {
            q = -q * -0.8f64 + 0.0;
        }
        if q < 1.0 {
            q = 1.0;
        }

        q = self.get_diff_limited_q(pict_type, q);
        if q <= 0.0 {
            q = 1.0;
        }

        if pict_type == PicType::P || self.is_intra_only() {
            self.rc.short_term_qsum *= 0.5;
            self.rc.short_term_qcount *= 0.5;
            self.rc.short_term_qsum += q;
            self.rc.short_term_qcount += 1.0;
            q = self.rc.short_term_qsum / self.rc.short_term_qcount;
        }

        // modify_qscale: no VBV buffer, qsquish == 0 => clip.
        if q < qmin as f64 {
            q = qmin as f64;
        } else if q > qmax as f64 {
            q = qmax as f64;
        }

        self.rc.pass1_wanted_bits += self.bit_rate as f64 / self.fps;
        q = (q + 0.5) as i32 as f64;
        self.rc.last_qscale = q;
        self.rc.last_mc_mb_var_sum = mc_mb_var_sum;
        self.rc.last_mb_var_sum = mb_var_sum;
        q
    }
}

impl Encoder for H261Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.configure(par)?;
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if self.par.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.time_base = rustmpeg_util::AVRational::new(1, self.fps as i32);
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H261
    }

    fn name(&self) -> &'static str {
        "h261"
    }
}
