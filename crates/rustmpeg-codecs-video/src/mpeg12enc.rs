//! MPEG-1/2 video encoder - literal port of `libavcodec/mpeg12enc.c` on top
//! of the `libavcodec/mpegvideo_enc.c` encoder core, restricted to the paths
//! the MPEG-1/2 encoders use.
//!
//! Supported: yuv420p (MPEG-1 and MPEG-2) and yuv422p (MPEG-2), I/P/B frames
//! with the default EPZS motion estimation (`me_cmp`/`me_sub_cmp`/`mb_cmp` =
//! SAD), the x86 FDCT/DCT-quantize/IDCT/dequant SIMD paths the oracle build
//! selects, one-pass rate control (`rc_eq` = "tex^qComp") or a fixed
//! quantizer (`-q:v`), `gop_size`, `max_b_frames`, `qmin`/`qmax` and slice
//! threading partitions.
//!
//! Bitstream layout follows `mpeg12enc.c` literally: sequence/extension/GOP
//! headers on key frames, picture headers (+ MPEG-2 picture extension),
//! per-row slice headers (MPEG-2 always; MPEG-1 when slices > 1), macroblock
//! address increments, motion VLCs, coded-block patterns and the MPEG-1/2 AC
//! coefficient VLCs.
//!
//! Byte-identical to system ffmpeg 9.1 for the 64x48 fixtures in
//! `tests/oracle_mpeg12_enc.rs` (MPEG-1 and MPEG-2, 4:2:0 and 4:2:2, I/P/B
//! frames, fixed quantizer and one-pass rate control) and for P-only long
//! streams.  The x86 SIMD paths the Gyan build selects are emulated
//! exactly: `ff_fdct_sse2` (x86/fdct.c), `dct_quantize_ssse3`
//! (x86/mpegvideoenc_template.c) and the MPEG-1/2 dequantizers
//! (x86/mpegvideo.c); halfpel MC is bit-exact by construction.
//!
//! Documented limit: longer or larger streams containing B pictures
//! eventually diverge from ffmpeg by a few bytes.  The remaining
//! non-emulated SIMD path is the 8-bit simple IDCT (`ff_simple_idct8_sse2` /
//! `_avx`, x86/simple_idct.asm): this port uses the C
//! `simple_idct_template.c` reference, which differs from the SIMD version
//! by +-1 in rare reconstructed pixels.  That can flip a quantized
//! coefficient once enough macroblocks have been coded; the test records
//! the exact byte offset of the divergence for each affected fixture, and
//! everything before it is byte-identical.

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
    clippy::wildcard_imports,
    clippy::float_cmp,
    clippy::excessive_precision
)]

use crate::mpeg12_tables::{
    MPEG12_DC_CHR_BITS, MPEG12_DC_CHR_CODE, MPEG12_DC_LUM_BITS,
    MPEG12_DC_LUM_CODE, MPEG12_MB_ADDR_INCR, MPEG12_MB_MOTION_VECTOR, MPEG12_MB_PAT,
    MPEG1_DEFAULT_NON_INTRA_MATRIX, MPEG1_INTRA_MATRIX, ZIGZAG_DIRECT,
};
use crate::mpeg12enc_tables::{
    FF_SQRT_TAB, INV_ZIGZAG_DIRECT16, MPEG12_DC_SCALE_TABLE,
    MPEG12_FRAME_RATE_TAB, MPEG12_RL_NB_ELEMS, MPEG1_ASPECT, MPEG1_VLC_TABLE, MPEG2_ASPECT,
    MPEG2_NON_LINEAR_QSCALE, MPEG2_VLC_TABLE,
};
use crate::msmpeg4::tables::FF_INVERSE;
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Constants (mpegvideo.h / mpegvideoenc.h / mpegutils.h)
// ---------------------------------------------------------------------------

const AVERROR_EINVAL: i32 = -22;

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;

const CHROMA_420: i32 = 1;
const CHROMA_422: i32 = 2;

const MV_DIR_FORWARD: i32 = 1;
const MV_DIR_BACKWARD: i32 = 2;

const MV_TYPE_16X16: i32 = 0;
const MV_TYPE_FIELD: i32 = 1;
const MV_TYPE_8X8: i32 = 2;

const CANDIDATE_MB_TYPE_INTRA: u32 = 1 << 0;
const CANDIDATE_MB_TYPE_INTER: u32 = 1 << 1;
const CANDIDATE_MB_TYPE_INTER4V: u32 = 1 << 2;
const CANDIDATE_MB_TYPE_SKIPPED: u32 = 1 << 3;
const CANDIDATE_MB_TYPE_FORWARD: u32 = 1 << 5;
const CANDIDATE_MB_TYPE_BACKWARD: u32 = 1 << 6;
const CANDIDATE_MB_TYPE_BIDIR: u32 = 1 << 7;

const FF_LAMBDA_SHIFT: i32 = 7;
const FF_LAMBDA_SCALE: i32 = 1 << FF_LAMBDA_SHIFT;
const FF_QP2LAMBDA: i32 = 118;
const FF_LAMBDA_MAX: i32 = 256 * 128 - 1;

const QUANT_BIAS_SHIFT: i32 = 8;
const QMAT_SHIFT_MMX: i32 = 16;
const QMAT_SHIFT: i32 = 21;

const MAX_MV: i32 = 4096;
const MAX_DMV: i32 = 2 * MAX_MV;
const MAX_FCODE: usize = 7;
const ME_MAP_SHIFT: u32 = 3;
const ME_MAP_MV_BITS: u32 = 11;
const ME_MAP_SIZE: usize = 64;

const EDGE_WIDTH: usize = 16;
const INPLACE_OFFSET: usize = 16;

const MPVENC_MAX_B_FRAMES: usize = 16;

// Start codes (mpeg12.h).
const SEQ_START_CODE: u32 = 0x0000_01b3;
const GOP_START_CODE: u32 = 0x0000_01b8;
const PICTURE_START_CODE: u32 = 0x0000_0100;
const SLICE_MIN_START_CODE: u32 = 0x0000_0101;
const SLICE_MAX_START_CODE: u32 = 0x0000_01af;
const EXT_START_CODE: u32 = 0x0000_01b5;
const USER_START_CODE: u32 = 0x0000_01b2;

// ---------------------------------------------------------------------------
// Small helpers (mathops.h)
// ---------------------------------------------------------------------------

#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

#[inline]
fn av_log2_16bit(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        15 - (v as u16).leading_zeros() as i32
    }
}

#[inline]
fn sign_extend(val: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (((val as u32) << shift) as i32) >> shift
}

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

#[inline]
fn av_clip(v: i32, lo: i32, hi: i32) -> i32 {
    v.max(lo).min(hi)
}

#[inline]
fn av_clip_uint8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `fastdiv` from mathops.h (exact reciprocal table).
#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    let inv = FF_INVERSE[(b as usize).min(256)] as u64;
    ((a as u64 * inv) >> 32) as u32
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
        let s = av_log2(a >> 16) >> 1;
        let c = a >> (s + 2);
        b = FF_SQRT_TAB[(c >> (s + 8)) as usize] as u32;
        b = fastdiv(c, b) + (b << s);
    }
    b - u32::from(a < b * b)
}

/// `put_sbits`: write the low `n` bits of a signed value.
#[inline]
fn put_sbits(pb: &mut PutBitContext, n: i32, value: i32) {
    let mask: u64 = if n >= 32 { u32::MAX as u64 } else { (1u64 << n) - 1 };
    pb.put_bits(n, (value as u32 as u64) & mask);
}

/// `put_header`: byte-align then write the 32-bit start code.
#[inline]
fn put_header(pb: &mut PutBitContext, header: u32) {
    pb.align_put_bits();
    pb.put_bits32(header);
}

#[inline]
fn av_zero_extend(v: i32, bits: i32) -> u32 {
    if bits == 0 {
        0
    } else {
        (v as u32) & ((1u32 << bits) - 1)
    }
}

/// `ROUNDED_DIV(a, b)` for positive `b`.
#[inline]
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

/// `av_rescale_rnd(a, b, c, AV_ROUND_ZERO)`.
#[inline]
fn rescale_rnd_zero(a: i64, b: i64, c: i64) -> i64 {
    a.wrapping_mul(b) / c
}

/// `av_rescale_rnd(a, b, c, AV_ROUND_DOWN)`.
#[inline]
fn rescale_rnd_down(a: i64, b: i64, c: i64) -> i64 {
    let p = a.wrapping_mul(b);
    let q = p / c;
    if p % c != 0 && (p < 0) != (c < 0) {
        q - 1
    } else {
        q
    }
}

/// `av_rescale_rnd(a, b, c, AV_ROUND_UP)`.
#[inline]
fn rescale_rnd_up(a: i64, b: i64, c: i64) -> i64 {
    let p = a.wrapping_mul(b);
    let q = p / c;
    if p % c != 0 && (p < 0) == (c < 0) {
        q + 1
    } else {
        q
    }
}

/// `av_rescale_rnd(a, b, c, AV_ROUND_NEAR_INF)`.
#[inline]
fn rescale_rnd_near_inf(a: i64, b: i64, c: i64) -> i64 {
    let p = a.wrapping_mul(b);
    if c == 0 {
        return 0;
    }
    let q = p / c;
    let r = p % c;
    if 2 * r.abs() >= c.abs() {
        q + i64::from((p < 0) == (c < 0))
    } else {
        q
    }
}

// ---------------------------------------------------------------------------
// Forward DCT (x86/fdct.c ff_fdct_sse2)
//
// The oracle build uses the SSE2 FDCT on x86-64 (dct_algo == AUTO), and it is
// not bit-identical to the C islow transform. Registers are modelled as
// arrays: [i16; 8] for a packed word register, [i32; 4] for a packed dword.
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
    const TG: [i16; 24] = [
        13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036, 27146, 27146, 27146, 27146,
        27146, 27146, 27146, 27146, -21746, -21746, -21746, -21746, -21746, -21746, -21746,
        -21746,
    ];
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

    let mut xmm4: XW = [0; 8];
    let mut xmm5: XW = [0; 8];
    #[allow(clippy::too_many_arguments)]
    let mut row = |inp: &[i16; 64],
                   out: &mut [i16; 64],
                   i: usize,
                   g: usize,
                   h1: bool,
                   xmm4: &mut XW,
                   xmm5: &mut XW| {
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
// Quantization matrices (ff_convert_matrix)
// ---------------------------------------------------------------------------

struct QuantMatrix {
    /// `qmat16[qscale][0][i]`
    qmat16: Box<[[u16; 64]; 32]>,
    /// `qmat16[qscale][1][i]` (bias)
    bias16: Box<[[i16; 64]; 32]>,
}

impl QuantMatrix {
    fn new(quant_matrix: &[u16; 64], perm: &[u8; 64], bias: i32) -> Self {
        let mut qmat16 = Box::new([[0u16; 64]; 32]);
        let mut bias16 = Box::new([[0i16; 64]; 32]);
        for q in 0..32usize {
            let qscale2 = (q as i64) << 1;
            for i in 0..64 {
                // The C passes s->c.intra_matrix, which is already in
                // IDCT-permuted order: quant_matrix[perm[i]] == base[i].
                let den = qscale2 * quant_matrix[i] as i64;
                if den == 0 {
                    continue;
                }
                let mut v = ((2u64 << QMAT_SHIFT_MMX) / den as u64) as u32;
                if v == 0 || v == 128 * 256 {
                    v = 128 * 256 - 1;
                }
                qmat16[q][i] = v as u16;
                bias16[q][i] =
                    rounded_div(bias as i64 * (1 << (16 - QUANT_BIAS_SHIFT)), v as i64) as i16;
            }
        }
        Self { qmat16, bias16 }
    }
}

struct QuantContext {
    intra: QuantMatrix,
    inter: QuantMatrix,
    /// `s->c.intra_matrix` / `s->c.inter_matrix` in IDCT-permuted order.
    intra_matrix: [u16; 64],
    inter_matrix: [u16; 64],
}

impl QuantContext {
    fn new(perm: &[u8; 64]) -> Self {
        let mut intra_matrix = [0u16; 64];
        let mut inter_matrix = [0u16; 64];
        for i in 0..64 {
            let j = perm[i] as usize;
            intra_matrix[j] = MPEG1_INTRA_MATRIX[i];
            inter_matrix[j] = MPEG1_DEFAULT_NON_INTRA_MATRIX[i];
        }
        let intra = QuantMatrix::new(&MPEG1_INTRA_MATRIX, perm, 3 << (QUANT_BIAS_SHIFT - 3));
        let inter = QuantMatrix::new(&MPEG1_DEFAULT_NON_INTRA_MATRIX, perm, 0);
        Self {
            intra,
            inter,
            intra_matrix,
            inter_matrix,
        }
    }
}

// ---------------------------------------------------------------------------
// dct_quantize_ssse3 (x86/mpegvideoenc_template.c) for FMT_MPEG1
// ---------------------------------------------------------------------------

/// `inv_zigzag_direct16` is 1-based; the loop stores `temp[j]` back into
/// `block[perm[j]]` for the zigzag order.
fn dct_quantize_ssse3(
    block: &mut [i16; 64],
    qscale: i32,
    quant: &QuantContext,
    perm: &[u8; 64],
    n: usize,
    y_dc_scale: i32,
    c_dc_scale: i32,
    max_qcoeff: i32,
    mb_intra: bool,
) -> (i32, bool) {
    fdct_sse2(block);

    let qmat = if mb_intra {
        if n < 4 {
            &quant.intra
        } else {
            &quant.intra
        }
    } else {
        &quant.inter
    };
    let q = if n < 4 { y_dc_scale } else { c_dc_scale };
    let qmat16 = &qmat.qmat16[qscale as usize];
    let bias16 = &qmat.bias16[qscale as usize];

    let mut temp = [0i16; 64];
    let mut or_acc = [0u16; 8];
    let mut dc_level = 0i32;
    let mut last_non_zero_p1;

    if mb_intra {
        // mul %%ecx: high 32 bits of ((block[0] >> 2) + q) * ff_inverse[q << 1]
        let a = ((block[0] as i32) >> 2).wrapping_add(q) as u32;
        let inv = FF_INVERSE[(q << 1) as usize] as u64;
        dc_level = (((a as u64) * inv) >> 32) as u32 as i32;
        block[0] = 0; // avoid fake overflow
        last_non_zero_p1 = 1i32;
    } else {
        last_non_zero_p1 = 0i32;
    }

    for i in 0..64 {
        let v = block[i];
        let abs = if v < 0 { v.wrapping_neg() } else { v } as u16;
        let biased = abs.saturating_add(bias16[i] as u16);
        let prod = (((biased as i16 as i32).wrapping_mul(qmat16[i] as i32)) >> 16) as i16;
        or_acc[i & 7] |= prod as u16;
        let out = match v.cmp(&0) {
            std::cmp::Ordering::Less => prod.wrapping_neg(),
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => prod,
        };
        temp[i] = out;
        block[i] = 0;
        if out != 0 {
            last_non_zero_p1 = last_non_zero_p1.max(INV_ZIGZAG_DIRECT16[i] as i32);
        }
    }

    let overflow = or_acc.iter().any(|&a| a as i32 > max_qcoeff);
    block[0] = if mb_intra { dc_level as i16 } else { temp[0] };
    for k in 1..last_non_zero_p1 as usize {
        let j = ZIGZAG_DIRECT[k] as usize;
        block[perm[j] as usize] = temp[j];
    }
    (last_non_zero_p1 - 1, overflow)
}

/// `clip_coeffs` (mpegvideo_enc.c).
fn clip_coeffs(block: &mut [i16; 64], last_index: i32, maxlevel: i32, minlevel: i32,
               scan: &ScanTable, mb_intra: bool) {
    let start = usize::from(mb_intra);
    for i in start..=last_index.max(0) as usize {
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
// Scan tables (ff_init_scantable)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ScanTable {
    scantable: [u8; 64],
    permutated: [u8; 64],
    raster_end: [usize; 64],
}

fn init_scantable(permutation: &[u8; 64], src: &[u8; 64]) -> ScanTable {
    let mut t = ScanTable {
        scantable: *src,
        permutated: [0; 64],
        raster_end: [0; 64],
    };
    let mut end: i32 = -1;
    for i in 0..64 {
        let j = src[i] as usize;
        t.permutated[i] = permutation[j];
        if permutation[j] as i32 > end {
            end = permutation[j] as i32;
        }
        t.raster_end[i] = end as usize;
    }
    t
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
        a0 = a0.wrapping_add(
            (IDCT_W4.wrapping_mul(row[4] as i32 as u32))
                .wrapping_add(IDCT_W6.wrapping_mul(row[6] as i32 as u32)),
        );
        a1 = a1.wrapping_sub(
            (IDCT_W4.wrapping_mul(row[4] as i32 as u32))
                .wrapping_add(IDCT_W2.wrapping_mul(row[6] as i32 as u32)),
        );
        a2 = a2.wrapping_add(
            (IDCT_W4.wrapping_mul(row[4] as i32 as u32).wrapping_neg())
                .wrapping_add(IDCT_W2.wrapping_mul(row[6] as i32 as u32)),
        );
        a3 = a3
            .wrapping_add(IDCT_W4.wrapping_mul(row[4] as i32 as u32))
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
            dst[y * stride + x] = av_clip_uint8(colv[y]);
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
            dst[o] = av_clip_uint8(dst[o] as i32 + colv[y]);
        }
    }
}

// ---------------------------------------------------------------------------
// Dequantization (mpegvideo_unquantize.c + x86/mpegvideo.c SIMD variants)
// ---------------------------------------------------------------------------

fn unquant_mpeg1_intra(block: &mut [i16; 64], qscale: i32, y_dc_scale: i32,
                       intra_matrix: &[u16; 64], raster_end: &[usize; 64], last_index: i32) {
    // dct_unquantize_mpeg1_intra_ssse3
    let ncoeffs = raster_end[last_index.max(0) as usize] + 1;
    let block0 = block[0] as i32 * y_dc_scale;
    let q = qscale as u16;
    for i in 1..ncoeffs {
        let a = block[i];
        let abs = a.unsigned_abs();
        let qm = intra_matrix[i] as u16;
        let v = ((abs as u32).wrapping_mul(qm as u32).wrapping_mul(q as u32)) >> 3;
        let v = ((v as u16).wrapping_sub(1)) | 1; // (level - 1) | 1 then sign
        block[i] = if a == 0 { 0 } else if a < 0 { (v as i16).wrapping_neg() } else { v as i16 };
    }
    block[0] = block0 as i16;
}

fn unquant_mpeg1_inter(block: &mut [i16; 64], qscale: i32, inter_matrix: &[u16; 64],
                       raster_end: &[usize; 64], last_index: i32) {
    // dct_unquantize_mpeg1_inter_ssse3
    let ncoeffs = raster_end[last_index.max(0) as usize] + 1;
    let q = qscale as u16;
    for i in 0..ncoeffs {
        let a = block[i];
        let abs = a.unsigned_abs();
        let qm = inter_matrix[i] as u16;
        let v = (((abs as u32) * 2 + 1)
            .wrapping_mul(qm as u32)
            .wrapping_mul(q as u32))
            >> 4;
        let v = ((v as u16).wrapping_sub(1)) | 1;
        block[i] = if a == 0 { 0 } else if a < 0 { (v as i16).wrapping_neg() } else { v as i16 };
    }
}

fn unquant_mpeg2_intra(block: &mut [i16; 64], qscale: i32, y_dc_scale: i32,
                       intra_matrix: &[u16; 64], raster_end: &[usize; 64], last_index: i32,
                       q_scale_type: bool) {
    // dct_unquantize_mpeg2_intra_sse2
    let qscale = if q_scale_type {
        MPEG2_NON_LINEAR_QSCALE[qscale as usize] as i32
    } else {
        qscale << 1
    };
    let ncoeffs = raster_end[last_index.max(0) as usize];
    let block0 = block[0] as i32 * y_dc_scale;
    let q = qscale as u16;
    for i in 1..=ncoeffs {
        let a = block[i];
        let qm = intra_matrix[i] as u16;
        // bias negative blocks so that an arithmetic right shift rounds to zero
        let bias: u16 = ((a as u16) >> 12) & 0xF; // 0 for positive, 0xF for negative
        let v = (((a as u16).wrapping_mul(qm).wrapping_mul(q)).wrapping_add(bias)) as i16 >> 4;
        block[i] = v;
    }
    block[0] = block0 as i16;
}

fn unquant_mpeg2_inter(block: &mut [i16; 64], qscale: i32, inter_matrix: &[u16; 64],
                       raster_end: &[usize; 64], last_index: i32, q_scale_type: bool) {
    // dct_unquantize_mpeg2_inter_ssse3
    let qscale2 = if q_scale_type {
        MPEG2_NON_LINEAR_QSCALE[qscale as usize] as u16
    } else {
        (qscale as u16) << 1
    };
    let ncoeffs = raster_end[last_index.max(0) as usize];
    for i in 0..=ncoeffs {
        let a = block[i];
        let abs = a.unsigned_abs();
        let qm = inter_matrix[i] as u16;
        let v = (((abs as u32) * 2)
            .wrapping_mul(qm as u32)
            .wrapping_add(qm as u32)
            .wrapping_mul(qscale2 as u32))
            >> 5;
        let v = v as u16;
        block[i] = if a == 0 { 0 } else if a < 0 { (v as i16).wrapping_neg() } else { v as i16 };
    }
    // mismatch control: xmm7 starts as 0xFFFF in word 0, xors every
    // (signed) dequantized coefficient, then folds to bit 0 and flips
    // block[63]'s LSB.
    let mut acc: u16 = 0xFFFF;
    for i in 0..=ncoeffs {
        acc ^= block[i] as u16;
    }
    let parity = acc & 1;
    block[63] ^= parity as i16;
}

// ---------------------------------------------------------------------------
// Half-pel motion compensation (hpeldsp.c C semantics; the x86 pavgb
// implementations are bit-identical by construction)
// ---------------------------------------------------------------------------

type OpPixels = fn(&mut [u8], usize, &[u8], usize, i32, usize);

fn put_pixels(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            dst[y * dstride + x] = src[y * sstride + x];
        }
    }
}

fn avg_pixels(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = dst[y * dstride + x] as u32;
            let b = src[y * sstride + x] as u32;
            dst[y * dstride + x] = ((a + b + 1) >> 1) as u8;
        }
    }
}

fn put_pixels_x2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[y * sstride + x + 1] as u32;
            dst[y * dstride + x] = ((a + b + 1) >> 1) as u8;
        }
    }
}

fn put_pixels_y2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[(y + 1) * sstride + x] as u32;
            dst[y * dstride + x] = ((a + b + 1) >> 1) as u8;
        }
    }
}

fn put_pixels_xy2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[y * sstride + x + 1] as u32;
            let c = src[(y + 1) * sstride + x] as u32;
            let d = src[(y + 1) * sstride + x + 1] as u32;
            let h0 = (a + b + 1) >> 1;
            let h1 = (c + d + 1) >> 1;
            dst[y * dstride + x] = ((h0 + h1 + 1) >> 1) as u8;
        }
    }
}

fn avg_pixels_x2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[y * sstride + x + 1] as u32;
            let v = (a + b + 1) >> 1;
            let d = dst[y * dstride + x] as u32;
            dst[y * dstride + x] = ((d + v + 1) >> 1) as u8;
        }
    }
}

fn avg_pixels_y2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[(y + 1) * sstride + x] as u32;
            let v = (a + b + 1) >> 1;
            let d = dst[y * dstride + x] as u32;
            dst[y * dstride + x] = ((d + v + 1) >> 1) as u8;
        }
    }
}

fn avg_pixels_xy2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[y * sstride + x + 1] as u32;
            let c = src[(y + 1) * sstride + x] as u32;
            let d = src[(y + 1) * sstride + x + 1] as u32;
            let h0 = (a + b + 1) >> 1;
            let h1 = (c + d + 1) >> 1;
            let v = (h0 + h1 + 1) >> 1;
            let e = dst[y * dstride + x] as u32;
            dst[y * dstride + x] = ((e + v + 1) >> 1) as u8;
        }
    }
}

fn put_no_rnd_pixels_x2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[y * sstride + x + 1] as u32;
            dst[y * dstride + x] = ((a + b) >> 1) as u8;
        }
    }
}

fn put_no_rnd_pixels_y2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[(y + 1) * sstride + x] as u32;
            dst[y * dstride + x] = ((a + b) >> 1) as u8;
        }
    }
}

fn put_no_rnd_pixels_xy2(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: i32, w: usize) {
    for y in 0..h as usize {
        for x in 0..w {
            let a = src[y * sstride + x] as u32;
            let b = src[y * sstride + x + 1] as u32;
            let c = src[(y + 1) * sstride + x] as u32;
            let d = src[(y + 1) * sstride + x + 1] as u32;
            let h0 = (a + b) >> 1;
            let h1 = (c + d) >> 1;
            dst[y * dstride + x] = ((h0 + h1) >> 1) as u8;
        }
    }
}

/// `op_pixels_func` table: [full, x2, y2, xy2].
#[derive(Clone, Copy)]
struct HpelTab {
    f: [OpPixels; 4],
}

const HPEL_PUT: HpelTab = HpelTab {
    f: [put_pixels, put_pixels_x2, put_pixels_y2, put_pixels_xy2],
};
const HPEL_AVG: HpelTab = HpelTab {
    f: [avg_pixels, avg_pixels_x2, avg_pixels_y2, avg_pixels_xy2],
};
const HPEL_PUT_NO_RND: HpelTab = HpelTab {
    f: [
        put_pixels,
        put_no_rnd_pixels_x2,
        put_no_rnd_pixels_y2,
        put_no_rnd_pixels_xy2,
    ],
};
// ---------------------------------------------------------------------------
// Picture storage
// ---------------------------------------------------------------------------

const EDGE: usize = 16;

/// One picture plane with the C encoder's edge padding: the coded area is
/// `coded_w x coded_h`, surrounded by `EDGE` replicated pixels on every side
/// (draw_edges). Reads outside the coded area hit the replicated border.
#[derive(Clone)]
struct Plane {
    data: Vec<u8>,
    stride: usize,
    offset: usize,
    coded_w: i32,
    coded_h: i32,
}

impl Plane {
    fn new(coded_w: i32, coded_h: i32) -> Self {
        let stride = coded_w as usize + 2 * EDGE;
        let rows = coded_h as usize + 2 * EDGE;
        Self {
            data: vec![0u8; stride * rows],
            stride,
            offset: EDGE * stride + EDGE,
            coded_w,
            coded_h,
        }
    }

    #[inline]
    fn idx(&self, x: i32, y: i32) -> usize {
        (self.offset as isize + y as isize * self.stride as isize + x as isize) as usize
    }

    #[inline]
    fn get(&self, x: i32, y: i32) -> u8 {
        self.data[self.idx(x, y)]
    }

    #[inline]
    fn set(&mut self, x: i32, y: i32, v: u8) {
        let i = self.idx(x, y);
        self.data[i] = v;
    }

    #[inline]
    fn row(&self, x: i32, y: i32) -> &[u8] {
        &self.data[self.idx(x, y)..]
    }

    #[inline]
    fn row_mut(&mut self, x: i32, y: i32) -> &mut [u8] {
        let i = self.idx(x, y);
        &mut self.data[i..]
    }

    /// Fill the border from the coded area (draw_edges).
    fn draw_edges(&mut self) {
        self.fill_edges(self.coded_w, self.coded_h);
    }

    /// `draw_edges`: replicate the `w x h` visible area into the rest of the
    /// coded area and the edge border.
    fn fill_edges(&mut self, w: i32, h: i32) {
        let cw = self.coded_w;
        let ch = self.coded_h;
        // replicate right/bottom of the visible area within the coded area
        for y in 0..h {
            let r = self.get(w - 1, y);
            for x in w..cw {
                self.set(x, y, r);
            }
        }
        for x in 0..cw {
            let b = self.get(x, h - 1);
            for y in h..ch {
                self.set(x, y, b);
            }
        }
        // border
        for y in -(EDGE as i32)..ch + EDGE as i32 {
            let yy = y.clamp(0, ch - 1);
            let l = self.get(0, yy);
            for x in 1..=EDGE as i32 {
                self.set(-x, y, l);
            }
            let r = self.get(cw - 1, yy);
            for x in 0..EDGE as i32 {
                self.set(cw + x, y, r);
            }
        }
        for y in 1..=EDGE as i32 {
            for x in -(EDGE as i32)..cw + EDGE as i32 {
                let v = self.get(x, 0);
                self.set(x, -y, v);
            }
            for x in -(EDGE as i32)..cw + EDGE as i32 {
                let v = self.get(x, ch - 1);
                self.set(x, ch - 1 + y, v);
            }
        }
    }
}

/// Three picture planes (Y, Cb, Cr).
#[derive(Clone)]
struct Frame {
    planes: [Plane; 3],
}

impl Frame {
    fn new(mb_w: i32, mb_h: i32, chroma_x_shift: i32, chroma_y_shift: i32) -> Self {
        let cw = mb_w * 16 >> chroma_x_shift;
        let ch = mb_h * 16 >> chroma_y_shift;
        Self {
            planes: [
                Plane::new(mb_w * 16, mb_h * 16),
                Plane::new(cw, ch),
                Plane::new(cw, ch),
            ],
        }
    }

    fn draw_edges(&mut self) {
        for p in &mut self.planes {
            p.draw_edges();
        }
    }
}
// ---------------------------------------------------------------------------
// Input picture (AVFrame copy kept while B-frame reordering delays output)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Pic {
    f: Frame,
    width: i32,
    height: i32,
    display_picture_number: i32,
    coded_picture_number: i32,
    pts: i64,
    pict_type: i32,
    quality: i32,
    reference: bool,
    b_frame_score: i32,
}

impl Pic {
    fn plane(&self, i: usize) -> &[u8] {
        &self.f.planes[i].data
    }

    fn stride(&self, i: usize) -> usize {
        self.f.planes[i].stride
    }
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            planes: [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)],
        }
    }
}

/// Saved macroblock-coding state for the HQ candidate competition.
#[derive(Clone)]
struct MbSnapshot {
    last_dc: [i32; 3],
    last_mv: [[[i32; 2]; 2]; 2],
    mb_skip_run: i32,
    qscale: i32,
    block: [[i16; 64]; 12],
    block_last_index: [i32; 8],
    mv_dir: i32,
    mv_type: i32,
    mb_intra: bool,
    mv: [[[i32; 2]; 4]; 2],
    mv_bits: i32,
    i_tex_bits: i32,
    p_tex_bits: i32,
    i_count: i32,
    misc_bits: i32,
    last_bits: i32,
    recon: Frame,
}

/// Copy an `AVFrame` plane into a tight buffer.
fn copy_plane(frame: &AVFrame, data: &[u8], plane: usize, w: usize, h: usize) -> Vec<u8> {
    let stride = frame.linesize[plane].max(0) as usize;
    if stride == w {
        return data[..w * h].to_vec();
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        out[y * w..(y + 1) * w].copy_from_slice(&data[y * stride..y * stride + w]);
    }
    out
}

// ---------------------------------------------------------------------------
// MotionEstContext (subset)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MotionEst {
    map: [u32; ME_MAP_SIZE],
    score_map: [u32; ME_MAP_SIZE],
    map_generation: u32,
    xmin: i32,
    ymin: i32,
    xmax: i32,
    ymax: i32,
    pred_x: i32,
    pred_y: i32,
    penalty_factor: i32,
    sub_penalty_factor: i32,
    mb_penalty_factor: i32,
    skip: bool,
    pre_pass: bool,
    dia_size: i32,
    mb_var_sum: i64,
    mc_mb_var_sum: i64,
    scene_change_score: i32,
}

impl MotionEst {
    fn new() -> Self {
        Self {
            map: [0; ME_MAP_SIZE],
            score_map: [0; ME_MAP_SIZE],
            map_generation: 0,
            xmin: 0,
            ymin: 0,
            xmax: 0,
            ymax: 0,
            pred_x: 0,
            pred_y: 0,
            penalty_factor: 0,
            sub_penalty_factor: 0,
            mb_penalty_factor: 0,
            skip: false,
            pre_pass: false,
            dia_size: 0,
            mb_var_sum: 0,
            mc_mb_var_sum: 0,
            scene_change_score: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Rate control context (ratecontrol.c; one-pass, non-pass2)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct RateControl {
    pred_coeff: [f64; 5],
    pred_count: [f64; 5],
    i_cplx_sum: [f64; 5],
    p_cplx_sum: [f64; 5],
    mv_bits_sum: [f64; 5],
    frame_count: [f64; 5],
    last_qscale_for: [f64; 5],
    last_non_b_pict_type: usize,
    last_pict_type: usize,
    short_term_qsum: f64,
    short_term_qcount: f64,
    pass1_rc_eq_output_sum: f64,
    pass1_wanted_bits: f64,
    last_qscale: f64,
    last_mb_var_sum: i64,
    last_mc_mb_var_sum: i64,
    total_bits: i64,
    // from ff_rate_control_init
    bit_rate: i64,
    framerate: f64,
    picture_number: i32,
    qcomp: f64,
    qmin: i32,
    qmax: i32,
    i_quant_factor: f32,
    i_quant_offset: f32,
    b_quant_factor: f32,
    b_quant_offset: f32,
    br_compensation: f64,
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
            last_pict_type: 0,
            short_term_qsum: 0.001,
            short_term_qcount: 0.001,
            pass1_rc_eq_output_sum: 0.001,
            pass1_wanted_bits: 0.001,
            last_qscale: 0.0,
            last_mb_var_sum: 0,
            last_mc_mb_var_sum: 0,
            total_bits: 0,
            bit_rate: 0,
            framerate: 25.0,
            picture_number: 0,
            qcomp: 0.5,
            qmin: 2,
            qmax: 31,
            i_quant_factor: -0.8,
            i_quant_offset: 0.0,
            b_quant_factor: 1.25,
            b_quant_offset: 1.25,
            br_compensation: 1.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

const MV_DIRS: usize = 2;
const MV_BLOCKS: usize = 4;

/// MPEG-1/2 video encoder.
pub struct Mpeg12Encoder {
    codec_id: i32,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    drain_pending: bool,

    // -- user options ------------------------------------------------------
    gop_size: i32,
    max_b_frames: i32,
    qscale_opt: Option<i32>,
    slices_opt: i32,
    qmin: i32,
    qmax: i32,

    // -- geometry ----------------------------------------------------------
    width: i32,
    height: i32,
    chroma_format: i32,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    b8_stride: i32,
    intra_only: bool,
    fixed_qscale: bool,
    mpeg_quant: bool,
    max_qcoeff: i32,
    min_qcoeff: i32,

    bit_rate: i64,
    bit_rate_tolerance: i64,
    framerate: (i32, i32),
    time_base: (i32, i32),
    frame_rate_index: u32,
    frame_rate_ext: (i32, i32),
    sample_aspect_ratio: (i32, i32),
    profile: i32,
    level: i32,

    // -- picture queue (mpegvideo_enc.c) ------------------------------------
    input_picture: Vec<Option<Pic>>,
    reordered_input_picture: Vec<Option<Pic>>,
    input_picture_number: i32,
    coded_picture_number: i32,
    picture_number: i32,
    picture_in_gop_number: i32,
    user_specified_pts: i64,
    dts_delta: i64,

    last_pic: Option<Pic>,
    next_pic: Option<Pic>,
    cur_pic: Pic,
    cur_key: bool,
    /// Picture selected for encoding (C's `s->new_pic`).
    new_pic: Pic,
    /// Selected-but-not-yet-encoded picture from the reorder queue.
    cur_picture: Option<Pic>,
    /// Reconstruction buffer of the current picture (`cur_pic.ptr->f`).
    recon: Frame,
    last_ref_pts: i64,
    last_pict_type: i32,
    last_non_b_pict_type: i32,
    last_lambda_for: [i32; 5],
    no_rounding: bool,
    stuffing: i32,
    time: i64,
    pp_time: i64,
    pb_time: i64,
    last_non_b_time: i64,

    // -- per-picture state --------------------------------------------------
    pict_type: i32,
    qscale: i32,
    chroma_qscale: i32,
    lambda: i32,
    lambda2: i32,
    y_dc_scale: i32,
    c_dc_scale: i32,
    intra_dc_precision: i32,
    f_code: i32,
    b_code: i32,
    last_mv: [[[i32; 2]; 2]; MV_DIRS],
    last_mv_dir: i32,
    mb_skip_run: i32,
    last_dc: [i32; 3],
    first_slice_line: bool,
    resync_mb_x: i32,
    resync_mb_y: i32,
    mb_x: i32,
    mb_y: i32,
    start_mb_y: i32,
    end_mb_y: i32,
    mv_dir: i32,
    mv_type: i32,
    mb_intra: bool,
    mb_skipped: bool,
    mv: [[[i32; 2]; MV_BLOCKS]; MV_DIRS],
    field_select: [[i32; 2]; MV_DIRS],
    dquant: i32,
    interlaced_dct: bool,
    gop_picture_number: i32,
    vbv_delay_pos: usize,

    // -- block state ---------------------------------------------------------
    block: [[i16; 64]; 12],
    block_last_index: [i32; 8],

    // -- tables ---------------------------------------------------------------
    p_mv_table: Vec<[i32; 2]>,
    b_forw_mv_table: Vec<[i32; 2]>,
    b_back_mv_table: Vec<[i32; 2]>,
    b_bidir_forw_mv_table: Vec<[i32; 2]>,
    b_bidir_back_mv_table: Vec<[i32; 2]>,
    mb_type: Vec<u32>,
    mb_var: Vec<i32>,
    mc_mb_var: Vec<i32>,
    mb_mean: Vec<u8>,
    motion_val: Vec<[i32; 2]>,
    qscale_table: Vec<i8>,
    mbintra_table: Vec<u8>,

    me: MotionEst,
    mb_var_sum: i64,
    mc_mb_var_sum: i64,
    mv_penalty: Box<[[u8; (MAX_DMV * 2 + 1) as usize]; MAX_FCODE + 1]>,
    fcode_tab: Vec<u8>,
    mpeg1_lum_dc_uni: [u32; 512],
    mpeg1_chr_dc_uni: [u32; 512],
    mpeg12_max_level: [u8; 65],
    mpeg12_index_run: [u8; 65],
    uni_mpeg1_ac_vlc_len: Vec<u8>,
    uni_mpeg2_ac_vlc_len: Vec<u8>,

    // -- slices ---------------------------------------------------------------
    slice_context_count: i32,
    slice_start: Vec<i32>,
    slice_end: Vec<i32>,

    // -- stats -----------------------------------------------------------------
    mv_bits: i32,
    misc_bits: i32,
    i_tex_bits: i32,
    p_tex_bits: i32,
    i_count: i32,
    last_bits: i32,
    frame_bits: i32,
    header_bits: i32,
    total_bits: i64,
    dct_count: [i32; 2],
    encoding_error: [i64; 3],

    // -- precomputed ------------------------------------------------------------
    perm: [u8; 64],
    intra_scan: ScanTable,
    inter_scan: ScanTable,
    quant: QuantContext,
    alt_scan: bool,
    q_scale_type: bool,
    intra_vlc: bool,

    rc: RateControl,
}

impl Default for Mpeg12Encoder {
    fn default() -> Self {
        Self::new(AV_CODEC_ID_MPEG2VIDEO)
    }
}

impl Mpeg12Encoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut perm = [0u8; 64];
        for i in 0..64 {
            perm[i] = (((i & 7) << 3) | (i >> 3)) as u8;
        }
        let intra_scan = init_scantable(&perm, &ZIGZAG_DIRECT);
        let inter_scan = init_scantable(&perm, &ZIGZAG_DIRECT);
        let quant = QuantContext::new(&perm);


        let mut mv_penalty = Box::new([[0u8; (MAX_DMV * 2 + 1) as usize]; MAX_FCODE + 1]);
        // mpeg12_encode_init_static
        for f_code in 1..=MAX_FCODE {
            for mv in -MAX_DMV..=MAX_DMV {
                let mut len;
                if mv == 0 {
                    len = 1;
                } else {
                    let bit_size = f_code as i32 - 1;
                    let mut val = mv;
                    if val < 0 {
                        val = -val;
                    }
                    val -= 1;
                    let code = (val >> bit_size) + 1;
                    if code < 17 {
                        len = MPEG12_MB_MOTION_VECTOR[2 * code as usize + 1] as i32
                            + 1
                            + bit_size;
                    } else {
                        len = 10 + 2 + bit_size;
                    }
                }
                mv_penalty[f_code][(mv + MAX_DMV) as usize] = len as u8;
            }
        }
        let mut fcode_tab = vec![0u8; (MAX_MV * 2 + 1) as usize];
        for f_code in (1..=MAX_FCODE).rev() {
            for mv in -(8 << f_code)..(8 << f_code) {
                fcode_tab[(mv + MAX_MV) as usize] = f_code as u8;
            }
        }

        let mut mpeg12_max_level = [0u8; 65];
        let mut mpeg12_index_run = [0u8; 65];
        {
            let n = MPEG12_RL_NB_ELEMS;
            mpeg12_index_run = [n as u8; 65];
            for i in 0..n {
                let run = crate::mpeg12_tables::MPEG12_RUN[i] as usize;
                let level = crate::mpeg12_tables::MPEG12_LEVEL[i] as u8;
                if mpeg12_index_run[run] == n as u8 {
                    mpeg12_index_run[run] = i as u8;
                }
                if level > mpeg12_max_level[run] {
                    mpeg12_max_level[run] = level;
                }
            }
        }

        // mpeg1_lum_dc_uni / mpeg1_chr_dc_uni
        let mut mpeg1_lum_dc_uni = [0u32; 512];
        let mut mpeg1_chr_dc_uni = [0u32; 512];
        for i in -255..256i32 {
            let mut diff = i;
            let adiff = diff.abs();
            if diff < 0 {
                diff -= 1;
            }
            let index = av_log2((2 * adiff) as u32) as usize;
            let bits = MPEG12_DC_LUM_BITS[index] as u32 + index as u32;
            let code = ((MPEG12_DC_LUM_CODE[index] as u32) << index) + av_zero_extend(diff, index as i32);
            mpeg1_lum_dc_uni[(i + 255) as usize] = bits + (code << 8);

            let bits = MPEG12_DC_CHR_BITS[index] as u32 + index as u32;
            let code = ((MPEG12_DC_CHR_CODE[index] as u32) << index) + av_zero_extend(diff, index as i32);
            mpeg1_chr_dc_uni[(i + 255) as usize] = bits + (code << 8);
        }

        let mut uni_mpeg1_ac_vlc_len = vec![0u8; 64 * 64 * 2];
        let mut uni_mpeg2_ac_vlc_len = vec![0u8; 64 * 64 * 2];
        mpeg1_init_uni_ac_vlc(&mpeg12_max_level, &mpeg12_index_run, &MPEG1_VLC_TABLE, &mut uni_mpeg1_ac_vlc_len);
        mpeg1_init_uni_ac_vlc(&mpeg12_max_level, &mpeg12_index_run, &MPEG2_VLC_TABLE, &mut uni_mpeg2_ac_vlc_len);

        Self {
            codec_id,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            drain_pending: false,
            gop_size: 12,
            max_b_frames: 0,
            qscale_opt: None,
            slices_opt: 0,
            qmin: 2,
            qmax: 31,
            width: 0,
            height: 0,
            chroma_format: CHROMA_420,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            b8_stride: 0,
            intra_only: false,
            fixed_qscale: false,
            mpeg_quant: false,
            max_qcoeff: 2047,
            min_qcoeff: -2048,
            bit_rate: 200_000,
            bit_rate_tolerance: 4_000_000,
            framerate: (25, 1),
            time_base: (1, 25),
            frame_rate_index: 0,
            frame_rate_ext: (1, 1),
            sample_aspect_ratio: (0, 1),
            profile: -99,
            level: -99,
            input_picture: (0..MPVENC_MAX_B_FRAMES + 1).map(|_| None).collect(),
            reordered_input_picture: (0..MPVENC_MAX_B_FRAMES + 1).map(|_| None).collect(),
            input_picture_number: 0,
            coded_picture_number: 0,
            picture_number: 0,
            picture_in_gop_number: 0,
            user_specified_pts: i64::MIN,
            dts_delta: 0,
            last_pic: None,
            next_pic: None,
            cur_pic: Pic::default(),
            cur_key: false,
            new_pic: Pic::default(),
            cur_picture: None,
            recon: Frame {
                planes: [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)],
            },
            last_ref_pts: i64::MIN,
            last_pict_type: 0,
            last_non_b_pict_type: 0,
            last_lambda_for: [0; 5],
            no_rounding: false,
            stuffing: 0,
            time: 0,
            pp_time: 0,
            pb_time: 0,
            last_non_b_time: 0,
            pict_type: AV_PICTURE_TYPE_I,
            qscale: 2,
            chroma_qscale: 2,
            lambda: 0,
            lambda2: 0,
            y_dc_scale: 8,
            c_dc_scale: 8,
            intra_dc_precision: 0,
            f_code: 1,
            b_code: 1,
            last_mv: [[[0; 2]; 2]; MV_DIRS],
            last_mv_dir: 0,
            mb_skip_run: 0,
            last_dc: [0; 3],
            first_slice_line: true,
            resync_mb_x: 0,
            resync_mb_y: 0,
            mb_x: 0,
            mb_y: 0,
            start_mb_y: 0,
            end_mb_y: 0,
            mv_dir: 0,
            mv_type: MV_TYPE_16X16,
            mb_intra: false,
            mb_skipped: false,
            mv: [[[0; 2]; MV_BLOCKS]; MV_DIRS],
            field_select: [[0; 2]; MV_DIRS],
            dquant: 0,
            interlaced_dct: false,
            gop_picture_number: 0,
            vbv_delay_pos: 0,
            block: [[0i16; 64]; 12],
            block_last_index: [-1; 8],
            p_mv_table: Vec::new(),
            b_forw_mv_table: Vec::new(),
            b_back_mv_table: Vec::new(),
            b_bidir_forw_mv_table: Vec::new(),
            b_bidir_back_mv_table: Vec::new(),
            mb_type: Vec::new(),
            mb_var: Vec::new(),
            mc_mb_var: Vec::new(),
            mb_mean: Vec::new(),
            motion_val: Vec::new(),
            qscale_table: Vec::new(),
            mbintra_table: Vec::new(),
            me: MotionEst::new(),
            mb_var_sum: 0,
            mc_mb_var_sum: 0,
            mv_penalty,
            fcode_tab,
            mpeg1_lum_dc_uni,
            mpeg1_chr_dc_uni,
            mpeg12_max_level,
            mpeg12_index_run,
            uni_mpeg1_ac_vlc_len,
            uni_mpeg2_ac_vlc_len,
            slice_context_count: 1,
            slice_start: vec![0],
            slice_end: vec![0],
            mv_bits: 0,
            misc_bits: 0,
            i_tex_bits: 0,
            p_tex_bits: 0,
            i_count: 0,
            last_bits: 0,
            frame_bits: 0,
            header_bits: 0,
            total_bits: 0,
            dct_count: [0; 2],
            encoding_error: [0; 3],
            perm,
            intra_scan,
            inter_scan,
            quant,
            alt_scan: false,
            q_scale_type: false,
            intra_vlc: false,
            rc: RateControl::new(),
        }
    }

    /// Force a fixed quantizer instead of rate control (ffmpeg `-q:v`).
    #[must_use]
    pub fn with_qscale(mut self, qscale: Option<i32>) -> Self {
        self.qscale_opt = qscale;
        self
    }

    /// Set the GOP size (ffmpeg `-g`). `0`/`1` mean intra-only.
    #[must_use]
    pub fn with_gop_size(mut self, gop_size: i32) -> Self {
        self.gop_size = gop_size;
        self
    }

    /// Set the maximum number of B frames between references (ffmpeg `-bf`).
    #[must_use]
    pub fn with_b_frames(mut self, b: i32) -> Self {
        self.max_b_frames = b;
        self
    }

    /// Number of slice partitions (ffmpeg `-threads`). `0` = automatic: one
    /// slice per macroblock row, which is what ffmpeg's auto thread count
    /// selects for small frames.
    #[must_use]
    pub fn with_slices(mut self, slices: i32) -> Self {
        self.slices_opt = slices;
        self
    }

    /// Quantizer range for rate control (ffmpeg `-qmin`/`-qmax`).
    #[must_use]
    pub fn with_qrange(mut self, qmin: i32, qmax: i32) -> Self {
        self.qmin = qmin;
        self.qmax = qmax;
        self
    }
}

/// `ff_mpeg1_init_uni_ac_vlc` (mpeg12enc.c).
fn mpeg1_init_uni_ac_vlc(
    max_level: &[u8; 65],
    index_run: &[u8; 65],
    table_vlc: &[[u16; 2]; MPEG12_RL_NB_ELEMS + 2],
    uni_ac_vlc_len: &mut [u8],
) {
    for i in 0..128 {
        let level: i32 = i - 64;
        if level == 0 {
            continue;
        }
        for run in 0..64 {
            let alevel = level.abs();
            let code = if alevel > max_level[run] as i32 {
                MPEG12_RL_NB_ELEMS as i32
            } else {
                index_run[run] as i32 + alevel - 1
            };
            let len = if code < MPEG12_RL_NB_ELEMS as i32 {
                table_vlc[code as usize][1] as i32 + 1
            } else {
                let mut l = table_vlc[MPEG12_RL_NB_ELEMS][1] as i32 + 6;
                if alevel < 128 {
                    l += 8;
                } else {
                    l += 16;
                }
                l
            };
            // UNI_AC_ENC_INDEX(run, i) = run*128 + i
            uni_ac_vlc_len[run * 128 + i as usize] = len as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Rational helpers (libavutil/rational.h)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
struct Rational {
    num: i32,
    den: i32,
}

fn av_cmp_q(a: Rational, b: Rational) -> i32 {
    let tmp = a.num as i64 * b.den as i64 - b.num as i64 * a.den as i64;
    if tmp != 0 {
        (((tmp ^ a.den as i64 ^ b.den as i64) >> 63) as i32) | 1
    } else if b.den != 0 && a.den != 0 {
        0
    } else if a.num != 0 && b.num != 0 {
        (a.num >> 31) - (b.num >> 31)
    } else {
        i32::MIN
    }
}

fn av_nearer_q(q: Rational, q1: Rational, q2: Rational) -> i32 {
    let a = q1.num as i64 * q2.den as i64 + q2.num as i64 * q1.den as i64;
    let b = 2 * q1.den as i64 * q2.den as i64;
    let x_up = rescale_rnd_up(a, q.den as i64, b);
    let x_down = rescale_rnd_down(a, q.den as i64, b);
    (((x_up > q.num as i64) as i32) - ((x_down < q.num as i64) as i32)) * av_cmp_q(q2, q1)
}

// ---------------------------------------------------------------------------
// Encoder setup
// ---------------------------------------------------------------------------

impl Mpeg12Encoder {
    fn qscale_from_lambda(&self, lambda: i32) -> i32 {
        let q = (lambda * 139 + FF_LAMBDA_SCALE * 64) >> (FF_LAMBDA_SHIFT + 7);
        av_clip(q, self.qmin, self.qmax)
    }

    fn update_qscale(&mut self) {
        self.qscale = self.qscale_from_lambda(self.lambda);
        self.lambda2 = ((self.lambda as i64 * self.lambda as i64 + FF_LAMBDA_SCALE as i64 / 2)
            >> FF_LAMBDA_SHIFT) as i32;
        self.set_qscale(self.qscale);
    }

    /// `ff_set_qscale` (mpegvideo.c).
    fn set_qscale(&mut self, qscale: i32) {
        let qscale = qscale.clamp(1, 31);
        self.qscale = qscale;
        self.chroma_qscale = qscale; // ff_default_chroma_qscale_table is identity
        self.y_dc_scale = MPEG12_DC_SCALE_TABLE[self.intra_dc_precision as usize][qscale as usize]
            as i32;
        self.c_dc_scale =
            MPEG12_DC_SCALE_TABLE[self.intra_dc_precision as usize][self.chroma_qscale as usize]
                as i32;
    }

    fn find_frame_rate_index(&mut self) -> Result<(u32, (i32, i32)), i32> {
        let target = Rational {
            num: self.framerate.0,
            den: self.framerate.1,
        };
        let mut bestq = Rational { num: 0, den: 0 };
        let mut best = (0u32, (1, 1));
        for i in 1..14usize {
            // strict_std_compliance is FF_COMPLIANCE_NORMAL by default
            if i >= 9 {
                break;
            }
            for ext_num in 1..=4i32 {
                'den: for ext_den in 1..=32i32 {
                    let ext = Rational {
                        num: ext_num,
                        den: ext_den,
                    };
                    let tab = MPEG12_FRAME_RATE_TAB[i];
                    let q = Rational {
                        num: (ext.num as i64 * tab.0 as i64) as i32,
                        den: (ext.den as i64 * tab.1 as i64) as i32,
                    };
                    // av_mul_q reduces by gcd
                    let g = gcd(q.num as i64, q.den as i64) as i32;
                    let q = Rational {
                        num: q.num / g,
                        den: q.den / g,
                    };
                    if self.codec_id != AV_CODEC_ID_MPEG2VIDEO && (ext.den != 1 || ext.num != 1) {
                        continue;
                    }
                    if gcd(ext.den as i64, ext.num as i64) != 1 {
                        continue 'den;
                    }
                    if bestq.num == 0
                        || av_nearer_q(target, bestq, q) < 0
                        || (ext.num == 1 && ext.den == 1 && av_nearer_q(target, bestq, q) == 0)
                    {
                        bestq = q;
                        best = (i as u32, (ext.num, ext.den));
                    }
                }
            }
        }
        if av_cmp_q(target, bestq) != 0 {
            Err(AVERROR_EINVAL)
        } else {
            Ok(best)
        }
    }

    fn configure(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // -- mpeg12 encode_init validation ---------------------------------
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        let max_size = if self.codec_id == AV_CODEC_ID_MPEG2VIDEO {
            16383
        } else {
            4095
        };
        if par.width > max_size || par.height > max_size {
            return Err(AVERROR_EINVAL);
        }
        if (par.width & 0xFFF) == 0 && (par.height & 0xFFF) == 1 {
            return Err(AVERROR_EINVAL);
        }
        // strict_std_compliance is FF_COMPLIANCE_NORMAL by default
        if (par.width & 0xFFF) == 0 || (par.height & 0xFFF) == 0 {
            return Err(AVERROR_EINVAL);
        }
        match par.format {
            AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUVJ420P => {
                self.chroma_format = CHROMA_420;
                self.chroma_x_shift = 1;
                self.chroma_y_shift = 1;
            }
            AV_PIX_FMT_YUV422P => {
                if self.codec_id != AV_CODEC_ID_MPEG2VIDEO {
                    return Err(AVERROR_EINVAL);
                }
                self.chroma_format = CHROMA_422;
                self.chroma_x_shift = 1;
                self.chroma_y_shift = 0;
            }
            _ => return Err(AVERROR_EINVAL),
        }

        self.width = par.width;
        self.height = par.height;
        self.mb_width = (par.width + 15) / 16;
        self.mb_height = (par.height + 15) / 16;
        self.mb_stride = self.mb_width + 1;
        self.b8_stride = self.mb_width * 2 + 1;

        if self.max_b_frames > MPVENC_MAX_B_FRAMES as i32 {
            self.max_b_frames = MPVENC_MAX_B_FRAMES as i32;
        } else if self.max_b_frames < 0 {
            return Err(AVERROR_EINVAL);
        }

        if self.gop_size > 600 {
            self.gop_size = 600;
        }
        self.intra_only = self.gop_size <= 1;
        if self.intra_only {
            self.gop_size = 12;
        }

        self.fixed_qscale = self.qscale_opt.is_some();
        if self.qmin > self.qmax || self.qmin <= 0 {
            return Err(AVERROR_EINVAL);
        }
        self.mpeg_quant = self.codec_id == AV_CODEC_ID_MPEG2VIDEO;
        if self.codec_id == AV_CODEC_ID_MPEG1VIDEO {
            self.min_qcoeff = -255;
            self.max_qcoeff = 255;
        } else {
            self.min_qcoeff = -2047;
            self.max_qcoeff = 2047;
        }
        self.intra_dc_precision = 0;

        // -- mpeg1/2 codec parameters --------------------------------------
        self.bit_rate = if par.bit_rate > 0 {
            par.bit_rate
        } else {
            200_000
        };
        self.framerate = if par.framerate.num > 0 && par.framerate.den > 0 {
            (par.framerate.num, par.framerate.den)
        } else {
            (25, 1)
        };
        self.time_base = (self.framerate.1, self.framerate.0);
        self.sample_aspect_ratio = (par.sample_aspect_ratio.num, par.sample_aspect_ratio.den);

        // profile/level
        self.profile = par.profile;
        self.level = par.level;
        if self.profile == -99 {
            self.profile = if self.chroma_format == CHROMA_420 { 4 } else { 0 };
        }
        if self.level == -99 {
            if self.profile == 0 {
                self.level = if self.width <= 720 && self.height <= 608 { 5 } else { 2 };
            } else if self.width <= 720 && self.height <= 576 {
                self.level = 8;
            } else if self.width <= 1440 {
                self.level = 6;
            } else {
                self.level = 4;
            }
        }

        let (idx, ext) = self.find_frame_rate_index()?;
        self.frame_rate_index = idx;
        self.frame_rate_ext = ext;

        // -- rate control defaults -----------------------------------------
        self.rc.qcomp = 0.5;
        self.rc.bit_rate = self.bit_rate;
        self.rc.framerate =
            self.framerate.0 as f64 / self.framerate.1 as f64;
        self.rc.qmin = self.qmin;
        self.rc.qmax = self.qmax;

        if !self.fixed_qscale {
            let tb = self.time_base;
            if self.bit_rate * tb.0 as i64 > self.bit_rate_tolerance * tb.1 as i64 {
                let nbt = self.bit_rate * tb.0 as i64 * 5 / tb.1 as i64;
                self.bit_rate_tolerance = nbt;
            }
        }

        // -- buffers ---------------------------------------------------------
        let mb_array = (self.mb_stride * self.mb_height) as usize;
        self.mb_type = vec![0u32; mb_array];
        self.mb_var = vec![0i32; mb_array];
        self.mc_mb_var = vec![0i32; mb_array];
        self.mb_mean = vec![0u8; mb_array];
        self.qscale_table = vec![0i8; mb_array];
        self.mbintra_table = vec![0u8; mb_array];
        let mv_size = ((self.mb_height + 2) * self.mb_stride + 1) as usize;
        let mv_off = (self.mb_stride + 1) as usize;
        let mv_alloc = mv_size + mv_off;
        self.p_mv_table = vec![[0i32; 2]; mv_alloc];
        if self.max_b_frames > 0 {
            self.b_forw_mv_table = vec![[0i32; 2]; mv_alloc];
            self.b_back_mv_table = vec![[0i32; 2]; mv_alloc];
            self.b_bidir_forw_mv_table = vec![[0i32; 2]; mv_alloc];
            self.b_bidir_back_mv_table = vec![[0i32; 2]; mv_alloc];
        }
        let motion_elems = (self.b8_stride * (2 * self.mb_height + 1)) as usize;
        self.motion_val = vec![[0i32; 2]; motion_elems];

        // -- slices ------------------------------------------------------------
        let mut nb = if self.slices_opt > 0 {
            self.slices_opt
        } else {
            self.mb_height
        };
        if nb > 32 || (nb > self.mb_height && self.mb_height > 0) {
            nb = self.mb_height.min(32);
        }
        if nb < 1 {
            nb = 1;
        }
        self.slice_context_count = nb;
        self.slice_start = vec![0; nb as usize];
        self.slice_end = vec![0; nb as usize];
        for i in 0..nb as usize {
            self.slice_start[i] = (self.mb_height * i as i32 + nb / 2) / nb;
            self.slice_end[i] = (self.mb_height * (i as i32 + 1) + nb / 2) / nb;
        }
        if self.codec_id == AV_CODEC_ID_MPEG1VIDEO
            && nb > 1
            && self.slice_start[nb as usize - 1] > 174
        {
            let mb_height = 174;
            let nb_slices = (nb - 1) as usize;
            self.slice_start[nb_slices] = mb_height;
            for i in 0..nb_slices {
                self.slice_start[i] = (mb_height * i as i32 + nb_slices as i32 / 2) / nb_slices as i32;
                self.slice_end[i] =
                    (mb_height * (i as i32 + 1) + nb_slices as i32 / 2) / nb_slices as i32;
            }
        }

        // -- misc state ------------------------------------------------------
        self.picture_number = 0;
        self.coded_picture_number = 0;
        self.input_picture_number = 0;
        self.picture_in_gop_number = 0;
        self.user_specified_pts = i64::MIN;
        self.f_code = 1;
        self.b_code = 1;
        self.qscale = if let Some(q) = self.qscale_opt { q } else { 2 };
        self.lambda = if let Some(q) = self.qscale_opt {
            q * FF_QP2LAMBDA
        } else {
            0
        };
        self.set_qscale(self.qscale);
        Ok(())
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

// ---------------------------------------------------------------------------
// Headers (mpeg12enc.c)
// ---------------------------------------------------------------------------

impl Mpeg12Encoder {
    /// `mpeg1_encode_sequence_header`.
    fn encode_sequence_header(&mut self, pb: &mut PutBitContext) {
        if !self.cur_key {
            return;
        }
        let framerate = MPEG12_FRAME_RATE_TAB[self.frame_rate_index as usize];

        let mut aspect = self.sample_aspect_ratio;
        if aspect.0 == 0 || aspect.1 == 0 {
            aspect = (1, 1);
        }
        let mut best_aspect_error: i64 = i64::MAX;
        let mut aspect_ratio_info = 0i32;
        for i in 1..15usize {
            let mut error: i64 = aspect.0 as i64 * (1i64 << 32) / aspect.1 as i64;
            if self.codec_id == AV_CODEC_ID_MPEG1VIDEO || i <= 1 {
                error -= ((1i64 << 32) as f32 / MPEG1_ASPECT[i]) as i64;
            } else {
                error -= (1i64 << 32) * MPEG2_ASPECT[i].0 as i64 * self.height as i64
                    / self.width as i64
                    / MPEG2_ASPECT[i].1 as i64;
            }
            error = error.abs();
            if error - 2 <= best_aspect_error {
                best_aspect_error = error;
                aspect_ratio_info = i as i32;
            }
        }

        put_header(pb, SEQ_START_CODE);
        put_sbits(pb, 12, self.width & 0xFFF);
        put_sbits(pb, 12, self.height & 0xFFF);
        pb.put_bits(4, aspect_ratio_info as u64);
        pb.put_bits(4, self.frame_rate_index as u64);

        let v: i32 = if self.rc.bit_rate != 0 {
            // rc_max_rate is not exposed: no maxrate => 0x3FFFF
            0x3FFFF
        } else {
            0x3FFFF
        };
        let vbv_buffer_size: i32 = {
            let b = rescale_rnd_zero(self.bit_rate, 20, 1151929 / 2) * 8 * 1024;
            ((b + 16383) / 16384) as i32
        };
        put_sbits(pb, 18, v);
        pb.put_bits(1, 1); // marker
        put_sbits(pb, 10, vbv_buffer_size);

        let constraint_parameter_flag = self.width <= 768
            && self.height <= 576
            && self.mb_width * self.mb_height <= 396
            && self.mb_width * self.mb_height * framerate.0 <= 396 * 25 * framerate.1
            && framerate.0 <= framerate.1 * 30
            && false // me_range == 0 in the default configuration
            && vbv_buffer_size <= 20
            && v <= 1856000 / 400
            && self.codec_id == AV_CODEC_ID_MPEG1VIDEO;
        pb.put_bits(1, u64::from(constraint_parameter_flag));

        // avctx->intra_matrix / inter_matrix are unset
        pb.put_bits(1, 0);
        pb.put_bits(1, 0);

        if self.codec_id == AV_CODEC_ID_MPEG2VIDEO {
            put_header(pb, EXT_START_CODE);
            pb.put_bits(4, 1); // sequence extension
            pb.put_bits(1, u64::from(self.profile == 0)); // escx for 4:2:2 profile
            pb.put_bits(3, self.profile as u64);
            pb.put_bits(4, self.level as u64);
            pb.put_bits(1, 1); // progressive_sequence
            pb.put_bits(2, self.chroma_format as u64);
            pb.put_bits(2, (self.width >> 12) as u64);
            pb.put_bits(2, (self.height >> 12) as u64);
            pb.put_bits(12, (v >> 18) as u64);
            pb.put_bits(1, 1); // marker
            pb.put_bits(8, (vbv_buffer_size >> 10) as u64);
            pb.put_bits(1, 0); // low_delay
            pb.put_bits(2, self.frame_rate_ext.0 as u64 - 1);
            pb.put_bits(5, self.frame_rate_ext.1 as u64 - 1);
            // seq_disp_ext: only when width/height/colour/video_format
            // differ from the defaults; they do not here.
        }

        put_header(pb, GOP_START_CODE);
        pb.put_bits(1, 0); // drop frame flag
        let fps = ((framerate.0 + framerate.1 / 2) / framerate.1) as i64;
        let time_code = self.cur_pic.coded_picture_number as i64;
        self.gop_picture_number = self.cur_pic.coded_picture_number;
        pb.put_bits(5, (((time_code / (fps * 3600)) % 24) as u32) as u64);
        pb.put_bits(6, (((time_code / (fps * 60)) % 60) as u32) as u64);
        pb.put_bits(1, 1);
        pb.put_bits(6, (((time_code / fps) % 60) as u32) as u64);
        pb.put_bits(6, ((time_code % fps) as u32) as u64);
        pb.put_bits(
            1,
            u64::from(self.intra_only || self.gop_picture_number == 0),
        );
        pb.put_bits(1, 0); // broken link
    }

    /// `mpeg1_encode_picture_header`.
    fn encode_picture_header(&mut self, pb: &mut PutBitContext) {
        self.encode_sequence_header(pb);

        put_header(pb, PICTURE_START_CODE);
        pb.put_bits(10, ((self.picture_number - self.gop_picture_number) & 0x3ff) as u64);
        pb.put_bits(3, self.pict_type as u64);

        self.vbv_delay_pos = pb.put_bytes_count(false) as usize;
        pb.put_bits(16, 0xFFFF); // vbv_delay

        if self.pict_type == AV_PICTURE_TYPE_P || self.pict_type == AV_PICTURE_TYPE_B {
            pb.put_bits(1, 0); // half pel coordinates
            pb.put_bits(3, if self.codec_id == AV_CODEC_ID_MPEG1VIDEO { self.f_code as u64 } else { 7 });
        }
        if self.pict_type == AV_PICTURE_TYPE_B {
            pb.put_bits(1, 0); // half pel coordinates
            pb.put_bits(3, if self.codec_id == AV_CODEC_ID_MPEG1VIDEO { self.b_code as u64 } else { 7 });
        }
        pb.put_bits(1, 0); // extra bit picture

        if self.codec_id == AV_CODEC_ID_MPEG2VIDEO {
            put_header(pb, EXT_START_CODE);
            pb.put_bits(4, 8); // picture extension
            if self.pict_type == AV_PICTURE_TYPE_P || self.pict_type == AV_PICTURE_TYPE_B {
                pb.put_bits(4, self.f_code as u64);
                pb.put_bits(4, self.f_code as u64);
            } else {
                pb.put_bits(8, 255);
            }
            if self.pict_type == AV_PICTURE_TYPE_B {
                pb.put_bits(4, self.b_code as u64);
                pb.put_bits(4, self.b_code as u64);
            } else {
                pb.put_bits(8, 255);
            }
            pb.put_bits(2, self.intra_dc_precision as u64);
            pb.put_bits(2, 3); // picture_structure: frame
            pb.put_bits(1, 0); // no repeat (progressive sequence)
            pb.put_bits(1, 1); // frame_pred_frame_dct
            pb.put_bits(1, 0); // concealment_motion_vectors
            pb.put_bits(1, u64::from(self.q_scale_type));
            pb.put_bits(1, u64::from(self.intra_vlc));
            pb.put_bits(1, u64::from(self.alt_scan));
            pb.put_bits(1, 0); // repeat_first_field
            pb.put_bits(1, u64::from(self.chroma_format == CHROMA_420)); // chroma_420_type
            pb.put_bits(1, 1); // progressive_frame
            pb.put_bits(1, 0); // composite_display_flag
        }
        self.mb_y = 0;
        self.encode_slice_header(pb);
    }

    /// `ff_mpeg1_encode_slice_header`.
    fn encode_slice_header(&mut self, pb: &mut PutBitContext) {
        if self.codec_id == AV_CODEC_ID_MPEG2VIDEO && self.height > 2800 {
            put_header(pb, SLICE_MIN_START_CODE + (self.mb_y as u32 & 127));
            pb.put_bits(3, (self.mb_y >> 7) as u64);
        } else {
            put_header(pb, SLICE_MIN_START_CODE + self.mb_y as u32);
        }
        pb.put_bits(5, self.qscale as u64);
        pb.put_bits(1, 0); // slice extra information
    }

    /// `ff_mpeg1_clean_buffers` (mpeg12enc.h).
    fn clean_buffers(&mut self) {
        self.last_dc[0] = 128 << self.intra_dc_precision;
        self.last_dc[1] = self.last_dc[0];
        self.last_dc[2] = self.last_dc[0];
        self.last_mv = [[[0; 2]; 2]; MV_DIRS];
    }
}

// ---------------------------------------------------------------------------
// Macroblock / block bitstream (mpeg12enc.c)
// ---------------------------------------------------------------------------

impl Mpeg12Encoder {
    fn bits_diff(&mut self, pb: &PutBitContext) -> i32 {
        let bits = pb.put_bits_count();
        let last = self.last_bits;
        self.last_bits = bits;
        bits - last
    }

    /// `encode_dc`.
    fn encode_dc(&self, pb: &mut PutBitContext, diff: i32, component: usize) {
        let diff_u = (diff + 255) as u32;
        if diff_u >= 511 {
            let mut d = diff;
            let index = if diff < 0 {
                let i = av_log2_16bit((-2 * diff) as u32);
                d -= 1;
                i
            } else {
                av_log2_16bit((2 * diff) as u32)
            };
            let idx = index as usize;
            if component == 0 {
                pb.put_bits(
                    MPEG12_DC_LUM_BITS[idx] as i32 + index,
                    (((MPEG12_DC_LUM_CODE[idx] as u32) << index) as u64)
                        + av_zero_extend(d, index) as u64,
                );
            } else {
                pb.put_bits(
                    MPEG12_DC_CHR_BITS[idx] as i32 + index,
                    (((MPEG12_DC_CHR_CODE[idx] as u32) << index) as u64)
                        + av_zero_extend(d, index) as u64,
                );
            }
        } else if component == 0 {
            let e = self.mpeg1_lum_dc_uni[(diff + 255) as usize];
            pb.put_bits((e & 0xFF) as i32, (e >> 8) as u64);
        } else {
            let e = self.mpeg1_chr_dc_uni[(diff + 255) as usize];
            pb.put_bits((e & 0xFF) as i32, (e >> 8) as u64);
        }
    }

    /// `mpeg1_encode_block`.
    fn encode_block(&mut self, pb: &mut PutBitContext, n: usize) {
        let block = self.block[n];
        let mut table_vlc: &[[u16; 2]; MPEG12_RL_NB_ELEMS + 2] = &MPEG1_VLC_TABLE;
        let last_index = self.block_last_index[n];
        let mut i: usize;
        let mut last_non_zero: i32 = 0;
        // The C code jumps into the coefficient loop for the inter case where
        // the first coefficient is neither 0 nor +-1, skipping the
        // `last_non_zero = i - 1` initialisation.
        let mut skip_init = false;

        if self.mb_intra {
            let component = if n <= 3 { 0 } else { (n & 1) + 1 };
            let dc = block[0] as i32;
            let diff = dc - self.last_dc[component];
            self.encode_dc(pb, diff, component);
            self.last_dc[component] = dc;
            i = 1;
            if self.intra_vlc {
                table_vlc = &MPEG2_VLC_TABLE;
            }
        } else {
            let level = block[0] as i32;
            if level.abs() == 1 {
                let code = ((level as u32) >> 31) as u64;
                pb.put_bits(2, code | 0x02);
                i = 1;
            } else {
                i = 0;
                last_non_zero = -1;
                self.encode_ac(pb, table_vlc, 0, level, &mut last_non_zero);
                i = 1;
                skip_init = true;
            }
        }
        if !skip_init {
            last_non_zero = i as i32 - 1;
        }

        while (i as i32) <= last_index {
            let j = self.intra_scan.permutated[i] as usize;
            let level = block[j] as i32;
            self.encode_ac(pb, table_vlc, i as i32, level, &mut last_non_zero);
            i += 1;
        }
        // end of block
        pb.put_bits(table_vlc[112][1] as i32, table_vlc[112][0] as u64);
    }

    /// The `next_coef` body shared by both first-coefficient paths.
    fn encode_ac(
        &self,
        pb: &mut PutBitContext,
        table_vlc: &[[u16; 2]; MPEG12_RL_NB_ELEMS + 2],
        i: i32,
        level: i32,
        last_non_zero: &mut i32,
    ) {
        if level == 0 {
            return;
        }
        let run = i - *last_non_zero - 1;
        // MASK_ABS
        let mask = level >> 31;
        let alevel = (level ^ mask) - mask;
        let sign = mask & 1;

        if alevel <= self.mpeg12_max_level[run as usize] as i32 {
            let code = self.mpeg12_index_run[run as usize] as usize + alevel as usize - 1;
            pb.put_bits(
                table_vlc[code][1] as i32 + 1,
                ((table_vlc[code][0] as u64) << 1) + sign as u64,
            );
        } else {
            pb.put_bits(6 + 6, (0x01 << 6) | run as u64);
            if self.codec_id == AV_CODEC_ID_MPEG1VIDEO {
                if alevel < 128 {
                    put_sbits(pb, 8, level);
                } else if level < 0 {
                    pb.put_bits(16, (0x8001 + level + 255) as u32 as u64);
                } else {
                    put_sbits(pb, 16, level);
                }
            } else {
                put_sbits(pb, 12, level);
            }
        }
        *last_non_zero = i;
    }

    /// `encode_mb_skip_run`.
    fn encode_mb_skip_run(&self, pb: &mut PutBitContext, mut run: i32) {
        while run >= 33 {
            pb.put_bits(11, 0x008);
            run -= 33;
        }
        pb.put_bits(
            MPEG12_MB_ADDR_INCR[2 * run as usize + 1] as i32,
            MPEG12_MB_ADDR_INCR[2 * run as usize] as u64,
        );
    }

    /// `mpeg1_encode_motion`.
    fn encode_motion(&self, pb: &mut PutBitContext, val: i32, f_or_b_code: i32) {
        if val == 0 {
            pb.put_bits(1, 0x01);
        } else {
            let bit_size = f_or_b_code - 1;
            let range = 1 << bit_size;
            let mut val = sign_extend(val, (5 + bit_size) as u32);
            let code;
            let bits;
            let sign;
            if val >= 0 {
                val -= 1;
                code = (val >> bit_size) + 1;
                bits = val & (range - 1);
                sign = 0;
            } else {
                val = -val;
                val -= 1;
                code = (val >> bit_size) + 1;
                bits = val & (range - 1);
                sign = 1;
            }
            pb.put_bits(
                MPEG12_MB_MOTION_VECTOR[2 * code as usize + 1] as i32,
                MPEG12_MB_MOTION_VECTOR[2 * code as usize] as u64,
            );
            pb.put_bits(1, sign);
            if bit_size > 0 {
                pb.put_bits(bit_size, bits as u64);
            }
        }
    }

    #[inline]
    fn put_mb_modes(&self, pb: &mut PutBitContext, n: i32, bits: u64, has_mv: bool,
                    field_motion: i32) {
        pb.put_bits(n, bits);
        if !self.frame_pred_frame_dct() {
            if has_mv {
                pb.put_bits(2, (2 - field_motion) as u64);
            }
            pb.put_bits(1, u64::from(self.interlaced_dct));
        }
    }

    #[inline]
    fn frame_pred_frame_dct(&self) -> bool {
        // progressive_sequence is always 1 in this port
        true
    }

    /// `mpeg1_encode_mb_internal`.
    fn encode_mb_internal(
        &mut self,
        pb: &mut PutBitContext,
        motion_x: i32,
        motion_y: i32,
        mb_block_count: usize,
        chroma_y_shift: i32,
    ) {
        let is_mpeg1 = chroma_y_shift == 1 && self.codec_id == AV_CODEC_ID_MPEG1VIDEO;
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let first_mb = mb_x == self.resync_mb_x && mb_y == self.resync_mb_y;

        let mut cbp = 0i32;
        for i in 0..mb_block_count {
            if self.block_last_index[i] >= 0 {
                cbp |= 1 << (mb_block_count - 1 - i);
            }
        }

        let mut dir_diff = 0i32;
        if self.mv_dir & MV_DIR_FORWARD != 0 {
            dir_diff |= (self.mv[0][0][0] - self.last_mv[0][0][0])
                | (self.mv[0][0][1] - self.last_mv[0][0][1]);
        }
        if self.mv_dir & MV_DIR_BACKWARD != 0 {
            dir_diff |= (self.mv[1][0][0] - self.last_mv[1][0][0])
                | (self.mv[1][0][1] - self.last_mv[1][0][1]);
        }
        let skip = cbp == 0
            && !first_mb
            && self.mv_type == MV_TYPE_16X16
            && (mb_x != self.mb_width - 1 || (mb_y != self.end_mb_y - 1 && is_mpeg1))
            && ((self.pict_type == AV_PICTURE_TYPE_P && (motion_x | motion_y) == 0)
                || (self.pict_type == AV_PICTURE_TYPE_B
                    && self.mv_dir == self.last_mv_dir
                    && dir_diff == 0));
        if skip {
            self.mb_skip_run += 1;
            self.qscale -= self.dquant;
            self.misc_bits += 1;
            self.last_bits += 1;
            if self.pict_type == AV_PICTURE_TYPE_P {
                self.last_mv[0][0] = [0, 0];
                self.last_mv[0][1] = [0, 0];
            }
        } else {
            if first_mb {
                let run = mb_x;
                self.encode_mb_skip_run(pb, run);
            } else {
                let run = self.mb_skip_run;
                self.encode_mb_skip_run(pb, run);
            }

            if self.pict_type == AV_PICTURE_TYPE_I {
                if self.dquant != 0 && cbp != 0 {
                    self.put_mb_modes(pb, 2, 1, false, 0);
                    pb.put_bits(5, self.qscale as u64);
                } else {
                    self.put_mb_modes(pb, 1, 1, false, 0);
                    self.qscale -= self.dquant;
                }
                self.misc_bits += self.bits_diff(pb);
                self.i_count += 1;
            } else if self.mb_intra {
                if self.dquant != 0 && cbp != 0 {
                    self.put_mb_modes(pb, 6, 0x01, false, 0);
                    pb.put_bits(5, self.qscale as u64);
                } else {
                    self.put_mb_modes(pb, 5, 0x03, false, 0);
                    self.qscale -= self.dquant;
                }
                self.misc_bits += self.bits_diff(pb);
                self.i_count += 1;
                self.last_mv = [[[0; 2]; 2]; MV_DIRS];
            } else if self.pict_type == AV_PICTURE_TYPE_P {
                if self.mv_type == MV_TYPE_16X16 {
                    if cbp != 0 {
                        if (motion_x | motion_y) == 0 {
                            if self.dquant != 0 {
                                self.put_mb_modes(pb, 5, 1, false, 0);
                                pb.put_bits(5, self.qscale as u64);
                            } else {
                                self.put_mb_modes(pb, 2, 1, false, 0);
                            }
                            self.misc_bits += self.bits_diff(pb);
                        } else {
                            if self.dquant != 0 {
                                self.put_mb_modes(pb, 5, 2, true, 0);
                                pb.put_bits(5, self.qscale as u64);
                            } else {
                                self.put_mb_modes(pb, 1, 1, true, 0);
                            }
                            self.misc_bits += self.bits_diff(pb);
                            let dx = motion_x - self.last_mv[0][0][0];
                            let dy = motion_y - self.last_mv[0][0][1];
                            self.encode_motion(pb, dx, self.f_code);
                            self.encode_motion(pb, dy, self.f_code);
                            self.mv_bits += self.bits_diff(pb);
                        }
                    } else {
                        pb.put_bits(3, 1); // motion only
                        if !self.frame_pred_frame_dct() {
                            pb.put_bits(2, 2);
                        }
                        self.misc_bits += self.bits_diff(pb);
                        let dx = motion_x - self.last_mv[0][0][0];
                        let dy = motion_y - self.last_mv[0][0][1];
                        self.encode_motion(pb, dx, self.f_code);
                        self.encode_motion(pb, dy, self.f_code);
                        self.qscale -= self.dquant;
                        self.mv_bits += self.bits_diff(pb);
                    }
                    self.last_mv[0][1][0] = motion_x;
                    self.last_mv[0][0][0] = motion_x;
                    self.last_mv[0][1][1] = motion_y;
                    self.last_mv[0][0][1] = motion_y;
                } else {
                    // field motion (not supported: interlaced ME is rejected)
                }
                if cbp != 0 {
                    if chroma_y_shift == 1 {
                        pb.put_bits(
                            MPEG12_MB_PAT[2 * cbp as usize + 1] as i32,
                            MPEG12_MB_PAT[2 * cbp as usize] as u64,
                        );
                    } else {
                        pb.put_bits(
                            MPEG12_MB_PAT[2 * (cbp >> 2) as usize + 1] as i32,
                            MPEG12_MB_PAT[2 * (cbp >> 2) as usize] as u64,
                        );
                        put_sbits(pb, 2, cbp);
                    }
                }
            } else {
                // B picture
                if self.mv_type == MV_TYPE_16X16 {
                    if cbp != 0 {
                        if self.dquant != 0 {
                            if self.mv_dir == MV_DIR_FORWARD {
                                self.put_mb_modes(pb, 6, 3, true, 0);
                            } else {
                                self.put_mb_modes(pb, 8 - self.mv_dir, 2, true, 0);
                            }
                            pb.put_bits(5, self.qscale as u64);
                        } else {
                            self.put_mb_modes(pb, 5 - self.mv_dir, 3, true, 0);
                        }
                    } else {
                        pb.put_bits((5 - self.mv_dir) as i32, 2);
                        if !self.frame_pred_frame_dct() {
                            pb.put_bits(2, 2);
                        }
                        self.qscale -= self.dquant;
                    }
                    self.misc_bits += self.bits_diff(pb);
                    if self.mv_dir & MV_DIR_FORWARD != 0 {
                        let dx = self.mv[0][0][0] - self.last_mv[0][0][0];
                        let dy = self.mv[0][0][1] - self.last_mv[0][0][1];
                        self.encode_motion(pb, dx, self.f_code);
                        self.encode_motion(pb, dy, self.f_code);
                        self.last_mv[0][0][0] = self.mv[0][0][0];
                        self.last_mv[0][1][0] = self.mv[0][0][0];
                        self.last_mv[0][0][1] = self.mv[0][0][1];
                        self.last_mv[0][1][1] = self.mv[0][0][1];
                    }
                    if self.mv_dir & MV_DIR_BACKWARD != 0 {
                        let dx = self.mv[1][0][0] - self.last_mv[1][0][0];
                        let dy = self.mv[1][0][1] - self.last_mv[1][0][1];
                        self.encode_motion(pb, dx, self.b_code);
                        self.encode_motion(pb, dy, self.b_code);
                        self.last_mv[1][0][0] = self.mv[1][0][0];
                        self.last_mv[1][1][0] = self.mv[1][0][0];
                        self.last_mv[1][0][1] = self.mv[1][0][1];
                        self.last_mv[1][1][1] = self.mv[1][0][1];
                    }
                }
                self.mv_bits += self.bits_diff(pb);
                if cbp != 0 {
                    if chroma_y_shift == 1 {
                        pb.put_bits(
                            MPEG12_MB_PAT[2 * cbp as usize + 1] as i32,
                            MPEG12_MB_PAT[2 * cbp as usize] as u64,
                        );
                    } else {
                        pb.put_bits(
                            MPEG12_MB_PAT[2 * (cbp >> 2) as usize + 1] as i32,
                            MPEG12_MB_PAT[2 * (cbp >> 2) as usize] as u64,
                        );
                        put_sbits(pb, 2, cbp);
                    }
                }
            }

            for i in 0..mb_block_count {
                if cbp & (1 << (mb_block_count - 1 - i)) != 0 {
                    self.encode_block(pb, i);
                }
            }
            self.mb_skip_run = 0;
            let d = self.bits_diff(pb);
            if self.mb_intra {
                self.i_tex_bits += d;
            } else {
                self.p_tex_bits += d;
            }
        }
    }

    /// `mpeg12_encode_mb`.
    fn encode_mb_12(&mut self, pb: &mut PutBitContext, motion_x: i32, motion_y: i32) {
        if !self.mb_intra {
            self.last_dc[0] = 128 << self.intra_dc_precision;
            self.last_dc[1] = self.last_dc[0];
            self.last_dc[2] = self.last_dc[0];
        }
        if self.chroma_format == CHROMA_420 {
            self.encode_mb_internal(pb, motion_x, motion_y, 6, 1);
        } else {
            self.encode_mb_internal(pb, motion_x, motion_y, 8, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// Frame input / reordering (mpegvideo_enc.c)
// ---------------------------------------------------------------------------

impl Mpeg12Encoder {
    #[inline]
    fn mb_num(&self) -> i32 {
        self.mb_width * self.mb_height
    }

    #[inline]
    fn mv_off(&self) -> usize {
        (self.mb_stride + 1) as usize
    }

    fn input_pic_from_frame(&self, f: &AVFrame) -> Pic {
        let mut fr = Frame::new(
            self.mb_width,
            self.mb_height,
            self.chroma_x_shift,
            self.chroma_y_shift,
        );
        for p in 0..3 {
            let w = if p == 0 {
                self.width as usize
            } else {
                ((self.width + (1 << self.chroma_x_shift) - 1) >> self.chroma_x_shift) as usize
            };
            let h = if p == 0 {
                self.height as usize
            } else {
                ((self.height + (1 << self.chroma_y_shift) - 1) >> self.chroma_y_shift) as usize
            };
            let data = f.plane(p);
            let stride = f.linesize[p].max(0) as usize;
            for y in 0..h {
                for x in 0..w {
                    fr.planes[p].set(x as i32, y as i32, data[y * stride + x]);
                }
            }
            fr.planes[p].fill_edges(w as i32, h as i32);
        }
        Pic {
            f: fr,
            width: self.width,
            height: self.height,
            display_picture_number: 0,
            coded_picture_number: 0,
            pts: f.pts,
            pict_type: 0,
            quality: 0,
            reference: false,
            b_frame_score: 0,
        }
    }

    /// `load_input_picture`.
    fn load_input_picture(&mut self, pic_arg: Option<Pic>) {
        let mut encoding_delay = if self.max_b_frames != 0 {
            self.max_b_frames
        } else {
            1 // low_delay is 0 for MPEG-1/2
        };
        let mut flush_offset = 1i32;
        let mut pic = pic_arg;

        if let Some(p) = pic.as_mut() {
            let mut pts = p.pts;
            let display_picture_number = self.input_picture_number;
            self.input_picture_number += 1;

            if pts != i64::MIN {
                if self.user_specified_pts != i64::MIN {
                    let last = self.user_specified_pts;
                    if pts <= last {
                        // AVERROR(EINVAL) in C; the encoder would fail
                        pts = last + 1;
                    }
                    if display_picture_number == 1 {
                        self.dts_delta = pts - last;
                    }
                }
                self.user_specified_pts = pts;
            } else if self.user_specified_pts != i64::MIN {
                self.user_specified_pts += 1;
                pts = self.user_specified_pts;
            } else {
                pts = display_picture_number as i64;
            }
            p.pts = pts;
            p.display_picture_number = display_picture_number;
        } else if self.reordered_input_picture[1].is_none() {
            flush_offset = 0;
            for o in 0..encoding_delay + 1 {
                if self.input_picture[o as usize].is_some() {
                    flush_offset = o;
                    break;
                }
            }
            encoding_delay -= flush_offset - 1;
        }

        for i in flush_offset..=MPVENC_MAX_B_FRAMES as i32 {
            self.input_picture[(i - flush_offset) as usize] =
                self.input_picture[i as usize].take();
        }
        for i in (MPVENC_MAX_B_FRAMES as i32 + 1 - flush_offset)..=MPVENC_MAX_B_FRAMES as i32 {
            self.input_picture[i as usize] = None;
        }
        self.input_picture[encoding_delay as usize] = pic;
    }

    /// `set_bframe_chain_length` (b_frame_strategy 0, no frame skipping).
    fn set_bframe_chain_length(&mut self) {
        if self.reordered_input_picture[0].is_some() || self.input_picture[0].is_none() {
            return;
        }

        if self.next_pic.is_none() || self.intra_only {
            let mut pic = self.input_picture[0].take().unwrap();
            pic.pict_type = AV_PICTURE_TYPE_I;
            pic.coded_picture_number = self.coded_picture_number;
            self.coded_picture_number += 1;
            self.reordered_input_picture[0] = Some(pic);
            return;
        }

        let mut b_frames = self.max_b_frames;
        while b_frames > 0 && self.input_picture[b_frames as usize].is_none() {
            b_frames -= 1;
        }

        // input pictures normally have no pict_type yet (0)
        for i in (0..b_frames).rev() {
            let ty = self.input_picture[i as usize].as_ref().unwrap().pict_type;
            if ty != 0 && ty != AV_PICTURE_TYPE_B {
                b_frames = i;
            }
        }
        if self.picture_in_gop_number + b_frames >= self.gop_size {
            if self.input_picture[b_frames as usize].as_ref().unwrap().pict_type != 0 {
                // will be handled below
            }
            self.input_picture[b_frames as usize].as_mut().unwrap().pict_type =
                AV_PICTURE_TYPE_I;
        }

        let mut pic = self.input_picture[b_frames as usize].take().unwrap();
        if pic.pict_type != AV_PICTURE_TYPE_I {
            pic.pict_type = AV_PICTURE_TYPE_P;
        }
        pic.coded_picture_number = self.coded_picture_number;
        self.coded_picture_number += 1;
        self.reordered_input_picture[0] = Some(pic);

        for i in 0..b_frames as usize {
            let mut b = self.input_picture[i].take().unwrap();
            b.pict_type = AV_PICTURE_TYPE_B;
            b.coded_picture_number = self.coded_picture_number;
            self.coded_picture_number += 1;
            self.reordered_input_picture[i + 1] = Some(b);
        }
    }

    /// `select_input_picture`: fills `self.new_pic` when a picture is ready.
    fn select_input_picture(&mut self) -> Option<Pic> {
        for i in 1..=MPVENC_MAX_B_FRAMES {
            self.reordered_input_picture[i - 1] = self.reordered_input_picture[i].take();
        }
        self.reordered_input_picture[MPVENC_MAX_B_FRAMES] = None;

        self.set_bframe_chain_length();

        if let Some(mut pic) = self.reordered_input_picture[0].take() {
            pic.reference = pic.pict_type != AV_PICTURE_TYPE_B;
            Some(pic)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Rate control (ratecontrol.c, one-pass path)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Rce {
    pict_type: i32,
    new_pict_type: i32,
    qscale: f32,
    i_tex_bits: i32,
    p_tex_bits: i32,
    mv_bits: i32,
    mc_mb_var_sum: i64,
    mb_var_sum: i64,
    f_code: i32,
    b_code: i32,
    misc_bits: i32,
    i_count: i32,
}

impl Mpeg12Encoder {
    fn get_qminmax(&self, pict_type: i32) -> (i32, i32) {
        let mut qmin = 2 * FF_QP2LAMBDA; // m->lmin
        let mut qmax = 31 * FF_QP2LAMBDA; // m->lmax
        match pict_type {
            AV_PICTURE_TYPE_B => {
                qmin = ((qmin as f32 * self.rc.b_quant_factor.abs() + self.rc.b_quant_offset)
                    as f64
                    + 0.5) as i32;
                qmax = ((qmax as f32 * self.rc.b_quant_factor.abs() + self.rc.b_quant_offset)
                    as f64
                    + 0.5) as i32;
            }
            AV_PICTURE_TYPE_I => {
                qmin = ((qmin as f32 * self.rc.i_quant_factor.abs() + self.rc.i_quant_offset)
                    as f64
                    + 0.5) as i32;
                qmax = ((qmax as f32 * self.rc.i_quant_factor.abs() + self.rc.i_quant_offset)
                    as f64
                    + 0.5) as i32;
            }
            _ => {}
        }
        qmin = qmin.clamp(1, FF_LAMBDA_MAX);
        qmax = qmax.clamp(1, FF_LAMBDA_MAX);
        if qmax < qmin {
            qmax = qmin;
        }
        (qmin, qmax)
    }

    fn get_diff_limited_q(&mut self, pict_type: i32, q: f64) -> f64 {
        let pi = AV_PICTURE_TYPE_P as usize;
        let mut q = q;
        let last_p_q = self.rc.last_qscale_for[pi];
        let last_non_b_q = self.rc.last_qscale_for[self.rc.last_non_b_pict_type];

        if pict_type == AV_PICTURE_TYPE_I
            && (self.rc.i_quant_factor > 0.0 || self.rc.last_non_b_pict_type == pi)
        {
            q = last_p_q * (self.rc.i_quant_factor as f64).abs()
                + self.rc.i_quant_offset as f64;
        } else if pict_type == AV_PICTURE_TYPE_B && self.rc.b_quant_factor > 0.0 {
            q = last_non_b_q * self.rc.b_quant_factor as f64 + self.rc.b_quant_offset as f64;
        }
        if q < 1.0 {
            q = 1.0;
        }

        if self.rc.last_non_b_pict_type == pict_type as usize
            || pict_type != AV_PICTURE_TYPE_I
        {
            let last_q = self.rc.last_qscale_for[pict_type as usize];
            let maxdiff = (FF_QP2LAMBDA * 3) as f64;
            if q > last_q + maxdiff {
                q = last_q + maxdiff;
            } else if q < last_q - maxdiff {
                q = last_q - maxdiff;
            }
        }

        self.rc.last_qscale_for[pict_type as usize] = q;
        if pict_type != AV_PICTURE_TYPE_B {
            self.rc.last_non_b_pict_type = pict_type as usize;
        }
        q
    }

    fn bits2qp(&self, rce: &Rce, bits: f64) -> f64 {
        rce.qscale as f64 * (rce.i_tex_bits + rce.p_tex_bits + 1) as f64 / bits
    }

    fn get_qscale(&mut self, rce: &Rce, rate_factor: f64, _frame_num: i32) -> f64 {
        let pict_type = rce.new_pict_type;
        let tex = (rce.i_tex_bits + rce.p_tex_bits) as f64 * rce.qscale as f64;
        // rc_eq "tex^qComp"; glibc pow(x, 0.5) is exactly sqrt(x).
        let bits = if self.rc.qcomp == 0.5 {
            tex.sqrt()
        } else {
            tex.powf(self.rc.qcomp)
        };
        self.rc.pass1_rc_eq_output_sum += bits;
        let mut bits = bits * rate_factor;
        if bits < 0.0 {
            bits = 0.0;
        }
        bits += 1.0;

        let mut q = self.bits2qp(rce, bits);
        if pict_type == AV_PICTURE_TYPE_I && self.rc.i_quant_factor < 0.0 {
            q = -q * self.rc.i_quant_factor as f64 + self.rc.i_quant_offset as f64;
        } else if pict_type == AV_PICTURE_TYPE_B && self.rc.b_quant_factor < 0.0 {
            q = -q * self.rc.b_quant_factor as f64 + self.rc.b_quant_offset as f64;
        }
        if q < 1.0 {
            q = 1.0;
        }
        q
    }

    /// `ff_rate_estimate_qscale` for the one-pass path (no VBV buffer).
    fn rate_estimate_qscale(&mut self) -> f64 {
        let pict_type = self.pict_type;
        let (qmin, qmax) = self.get_qminmax(pict_type);
        let fps = self.rc.framerate;
        let picture_number = self.picture_number;

        // update predictors
        if picture_number > 2 {
            let last_var = if self.last_pict_type == AV_PICTURE_TYPE_I {
                self.rc.last_mb_var_sum
            } else {
                self.rc.last_mc_mb_var_sum
            };
            let var = (last_var as f64).sqrt();
            let q = self.rc.last_qscale;
            let size = (self.frame_bits - self.stuffing_bits()) as f64;
            let new_coeff = size * q / (var + 1.0);
            if var >= 10.0 {
                let ptype = self.last_pict_type as usize;
                self.rc.pred_count[ptype] *= 0.4;
                self.rc.pred_coeff[ptype] *= 0.4;
                self.rc.pred_count[ptype] += 1.0;
                self.rc.pred_coeff[ptype] += new_coeff;
            }
        }

        let dts_pts = if self.pict_type == AV_PICTURE_TYPE_B {
            self.new_pic.pts
        } else {
            self.last_ref_pts
        };
        let wanted_bits_double = if dts_pts == i64::MIN {
            self.bit_rate as f64 * picture_number as f64 / fps
        } else {
            self.bit_rate as f64 * dts_pts as f64 / fps
        };
        let wanted_bits = wanted_bits_double.clamp(i64::MIN as f64, i64::MAX as f64) as i64;

        let diff = self.total_bits as f64 - wanted_bits as f64;
        let mut br_compensation =
            (self.bit_rate_tolerance as f64 - diff) / self.bit_rate_tolerance as f64;
        if br_compensation <= 0.0 {
            br_compensation = 0.001;
        }

        let var = if pict_type == AV_PICTURE_TYPE_I {
            self.mb_var_sum
        } else {
            self.mc_mb_var_sum
        };

        let mut rce = Rce {
            pict_type,
            new_pict_type: pict_type,
            mc_mb_var_sum: self.mc_mb_var_sum,
            mb_var_sum: self.mb_var_sum,
            qscale: (FF_QP2LAMBDA * 2) as f32,
            f_code: self.f_code,
            b_code: self.b_code,
            misc_bits: 1,
            ..Default::default()
        };

        let ptype = pict_type as usize;
        let bits = self.rc.pred_coeff[ptype] * (var as f64).sqrt()
            / (rce.qscale as f64 * self.rc.pred_count[ptype]);
        if pict_type == AV_PICTURE_TYPE_I {
            rce.i_count = self.mb_num();
            rce.i_tex_bits = bits as i32;
            rce.p_tex_bits = 0;
            rce.mv_bits = 0;
        } else {
            rce.i_count = 0;
            rce.i_tex_bits = 0;
            rce.p_tex_bits = (bits * 0.9) as i32;
            rce.mv_bits = (bits * 0.1) as i32;
        }
        // uint64 sums: the C multiplies int * float and truncates
        self.rc.i_cplx_sum[ptype] += (rce.i_tex_bits as f32 * rce.qscale) as f64;
        self.rc.p_cplx_sum[ptype] += (rce.p_tex_bits as f32 * rce.qscale) as f64;
        self.rc.mv_bits_sum[ptype] += rce.mv_bits as f64;
        self.rc.frame_count[ptype] += 1.0;

        let rate_factor =
            self.rc.pass1_wanted_bits / self.rc.pass1_rc_eq_output_sum * br_compensation;

        let mut q = self.get_qscale(&rce, rate_factor, picture_number);
        q = self.get_diff_limited_q(pict_type, q);

        if pict_type == AV_PICTURE_TYPE_P || self.intra_only {
            self.rc.short_term_qsum *= 0.5;
            self.rc.short_term_qcount *= 0.5;
            self.rc.short_term_qsum += q;
            self.rc.short_term_qcount += 1.0;
            q = self.rc.short_term_qsum / self.rc.short_term_qcount;
        }

        // modify_qscale: no VBV buffer, qsquish == 0 -> plain clipping
        if q < qmin as f64 {
            q = qmin as f64;
        } else if q > qmax as f64 {
            q = qmax as f64;
        }

        self.rc.pass1_wanted_bits += self.bit_rate as f64 / fps;
        if q < qmin as f64 {
            q = qmin as f64;
        } else if q > qmax as f64 {
            q = qmax as f64;
        }

        q = (q + 0.5) as i32 as f64;
        self.rc.last_qscale = q;
        self.rc.last_mc_mb_var_sum = self.mc_mb_var_sum;
        self.rc.last_mb_var_sum = self.mb_var_sum;
        q
    }
}

// ---------------------------------------------------------------------------
// Encoding pipeline (mpegvideo_enc.c encode_picture / encode_thread)
// ---------------------------------------------------------------------------

impl Mpeg12Encoder {
    fn stuffing_bits(&self) -> i32 {
        self.stuffing
    }

    /// `set_frame_distances`.
    fn set_frame_distances(&mut self) {
        self.time = self.new_pic.pts * self.time_base.0 as i64;
        if self.pict_type == AV_PICTURE_TYPE_B {
            self.pb_time = self.pp_time - (self.last_non_b_time - self.time);
        } else {
            self.pp_time = self.time - self.last_non_b_time;
            self.last_non_b_time = self.time;
        }
    }

    /// `estimate_qp`.
    fn estimate_qp(&mut self) -> Result<(), i32> {
        if let Some(q) = self.qscale_opt {
            self.lambda = q * FF_QP2LAMBDA;
        } else {
            let q = self.rate_estimate_qscale();
            if q < 0.0 {
                return Err(-1);
            }
            self.lambda = q as i32;
        }
        self.update_qscale();
        self.cur_pic.quality = self.lambda;
        self.new_pic.quality = self.lambda;
        Ok(())
    }

    /// `mb_var_thread` for all slices (I-frame rate control complexity).
    fn mb_var_pass(&mut self) -> i64 {
        let mut sum = 0i64;
        for mb_y in 0..self.mb_height {
            for mb_x in 0..self.mb_width {
                let pix = self.new_pic.f.planes[0].row(mb_x * 16, mb_y * 16);
                let stride = self.new_pic.f.planes[0].stride;
                let s = pix_sum(pix, stride, 16, 16);
                let norm = pix_norm1(pix, stride, 16, 16);
                let varc = (norm.wrapping_sub(((s as u32 * s) >> 8) as u32)
                    .wrapping_add(500)
                    .wrapping_add(128))
                    >> 8;
                let xy = (self.mb_stride * mb_y + mb_x) as usize;
                self.mb_var[xy] = varc as i32;
                self.mb_mean[xy] = ((s + 128) >> 8) as u8;
                sum += varc as i64;
            }
        }
        sum
    }

    /// `mpv_reconstruct_mb` destination for block `n`.
    fn recon_dest(&self, n: usize) -> (usize, usize, usize) {
        // (plane, x, y)
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        if n < 4 {
            (0, (mb_x * 16 + (n as i32 & 1) * 8) as usize, (mb_y * 16 + (n as i32 >> 1) * 8) as usize)
        } else {
            let p = if n & 1 != 0 { 2 } else { 1 };
            if self.chroma_y_shift == 1 {
                (p, (mb_x * 8) as usize, (mb_y * 8) as usize)
            } else {
                let y = mb_y * 16 + if n < 6 { 0 } else { 8 };
                (p, (mb_x * 8) as usize, y as usize)
            }
        }
    }

    /// `mpv_reconstruct_mb`: dequant + IDCT into the current reconstruction.
    fn reconstruct_mb(&mut self) {
        if !self.layer_reconstructed() {
            return;
        }
        let mb_block_count = if self.chroma_format == CHROMA_420 { 6 } else { 8 };
        // dequant
        for i in 0..mb_block_count {
            if self.mb_intra {
                if self.codec_id == AV_CODEC_ID_MPEG1VIDEO {
                    unquant_mpeg1_intra(
                        &mut self.block[i],
                        self.qscale,
                        self.y_dc_scale,
                        &self.quant.intra_matrix,
                        &self.intra_scan.raster_end,
                        self.block_last_index[i],
                    );
                } else {
                    unquant_mpeg2_intra(
                        &mut self.block[i],
                        self.qscale,
                        self.y_dc_scale,
                        &self.quant.intra_matrix,
                        &self.intra_scan.raster_end,
                        self.block_last_index[i],
                        self.q_scale_type,
                    );
                }
            } else if self.block_last_index[i] >= 0 {
                if self.codec_id == AV_CODEC_ID_MPEG1VIDEO {
                    unquant_mpeg1_inter(
                        &mut self.block[i],
                        self.qscale,
                        &self.quant.inter_matrix,
                        &self.intra_scan.raster_end,
                        self.block_last_index[i],
                    );
                } else {
                    unquant_mpeg2_inter(
                        &mut self.block[i],
                        self.qscale,
                        &self.quant.inter_matrix,
                        &self.intra_scan.raster_end,
                        self.block_last_index[i],
                        self.q_scale_type,
                    );
                }
            }
        }
        for i in 0..mb_block_count {
            if !self.mb_intra && self.block_last_index[i] < 0 {
                continue;
            }
            let mut nat = [0i16; 64];
            for j in 0..64 {
                nat[j] = self.block[i][self.perm[j] as usize];
            }
            let (plane, x, y) = self.recon_dest(i);
            let stride = self.recon.planes[plane].stride;
            let dst = self.recon.planes[plane].row_mut(x as i32, y as i32);
            if self.mb_intra {
                idct_put(dst, stride, &mut nat);
            } else {
                idct_add(dst, stride, &mut nat);
            }
        }
    }

    fn layer_reconstructed(&self) -> bool {
        // frame_reconstruction_bitfield: I and P always, B never (no RD/PSNR)
        self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_P
    }

    /// `ff_mpv_motion` for MV_TYPE_16X16 MPEG-12, one reference.
    fn motion_mb(&mut self, dir: i32, op: HpelTab) {
        let motion_x = self.mv[dir as usize][0][0];
        let motion_y = self.mv[dir as usize][0][1];
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;

        let src_x = mb_x * 16 + (motion_x >> 1);
        let src_y = mb_y * 16 + (motion_y >> 1);

        let h_edge_pos = self.mb_width * 16;
        let v_edge_pos = self.mb_height * 16;
        if (src_x as u32) >= ((h_edge_pos - (motion_x & 1) - 15).max(0) as u32)
            || (src_y as u32) >= ((v_edge_pos - (motion_y & 1) - 16 + 1).max(0) as u32)
        {
            return;
        }

        let dxy = (((motion_y & 1) << 1) | (motion_x & 1)) as usize;
        let (uvdxy, uvsrc_x, uvsrc_y, mx, my);
        if self.chroma_y_shift == 1 {
            mx = motion_x / 2;
            my = motion_y / 2;
            uvdxy = ((((my & 1) << 1) | (mx & 1)) as usize).min(3);
            uvsrc_x = mb_x * 8 + (mx >> 1);
            uvsrc_y = mb_y * 8 + (my >> 1);
        } else {
            mx = motion_x / 2;
            uvdxy = (((motion_y & 1) << 1) | (mx & 1)) as usize;
            uvsrc_x = mb_x * 8 + (mx >> 1);
            uvsrc_y = src_y;
        }
        let _ = my;

        let ref_frame: &Frame = if dir == 0 {
            &self.last_pic.as_ref().unwrap().f
        } else {
            &self.next_pic.as_ref().unwrap().f
        };
        let op_fn = op.f[dxy];
        let uop_fn = op.f[uvdxy];
        // luma
        {
            let src = ref_frame.planes[0].row(src_x, src_y);
            let sstride = ref_frame.planes[0].stride;
            let dstride = self.recon.planes[0].stride;
            let dst = self.recon.planes[0].row_mut(mb_x * 16, mb_y * 16);
            op_fn(dst, dstride, src, sstride, 16, 16);
        }
        // chroma: 8 wide, 8 high (420) or 16 high (422)
        let ch = 16 >> self.chroma_y_shift;
        for p in 1..3 {
            let src = ref_frame.planes[p].row(uvsrc_x, uvsrc_y);
            let sstride = ref_frame.planes[p].stride;
            let dstride = self.recon.planes[p].stride;
            let dst = self.recon.planes[p].row_mut(mb_x * 8, mb_y * (16 >> self.chroma_y_shift));
            uop_fn(dst, dstride, src, sstride, ch, 8);
        }
    }

    /// `encode_mb` (mpegvideo_enc.c): pixels -> DCT/quant -> bitstream.
    fn encode_mb_pixels(&mut self, pb: &mut PutBitContext, motion_x: i32, motion_y: i32) {
        let mb_block_height = if self.chroma_format == CHROMA_420 { 8 } else { 16 };
        let mb_block_width = 8;
        let mb_block_count = if self.chroma_format == CHROMA_420 { 6 } else { 8 };
        let chroma_format = self.chroma_format;
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let mut skip_dct = [false; 12];

        let wrap_y = self.new_pic.f.planes[0].stride;
        let wrap_c = self.new_pic.f.planes[1].stride;
        let dct_offset = wrap_y * 8;
        let uv_dct_offset = wrap_c * 8;

        if self.mb_intra {
            self.get_pixels_block(0, 0, mb_x * 16, mb_y * 16);
            self.get_pixels_block(1, 0, mb_x * 16 + 8, mb_y * 16);
            self.get_pixels_block(2, 0, mb_x * 16, mb_y * 16 + 8);
            self.get_pixels_block(3, 0, mb_x * 16 + 8, mb_y * 16 + 8);
            self.get_pixels_block(4, 1, mb_x * 8, mb_y * mb_block_height);
            self.get_pixels_block(5, 2, mb_x * 8, mb_y * mb_block_height);
            if chroma_format == CHROMA_422 {
                self.get_pixels_block(6, 1, mb_x * 8, mb_y * mb_block_height + 8);
                self.get_pixels_block(7, 2, mb_x * 8, mb_y * mb_block_height + 8);
            }
        } else {
            let mut op = HPEL_PUT;
            if self.mv_dir & MV_DIR_FORWARD != 0 {
                self.motion_mb(0, op);
                op = HPEL_AVG;
            }
            if self.mv_dir & MV_DIR_BACKWARD != 0 {
                self.motion_mb(1, op);
            }
            // diff_pixels
            for y in 0..16usize {
                for x in 0..16usize {
                    let s = self.new_pic.f.planes[0].get(mb_x * 16 + x as i32, mb_y * 16 + y as i32) as i16;
                    let d = self.recon.planes[0].get(mb_x * 16 + x as i32, mb_y * 16 + y as i32) as i16;
                    self.block[(x / 8) + 2 * (y / 8)][(y % 8) * 8 + x % 8] = s - d;
                }
            }
            if self.pict_type == AV_PICTURE_TYPE_P && self.picture_number == 1 && mb_x == 0 && mb_y == 0 {
            }
            for y in 0..8usize {
                for x in 0..8usize {
                    for (bi, p) in [(4usize, 1usize), (5, 2)] {
                        let s = self.new_pic.f.planes[p].get(mb_x * 8 + x as i32, mb_y * mb_block_height + y as i32) as i16;
                        let d = self.recon.planes[p].get(mb_x * 8 + x as i32, mb_y * mb_block_height + y as i32) as i16;
                        self.block[bi][y * 8 + x] = s - d;
                    }
                    if chroma_format == CHROMA_422 {
                        for (bi, p) in [(6usize, 1usize), (7, 2)] {
                            let s = self.new_pic.f.planes[p]
                                .get(mb_x * 8 + x as i32, mb_y * mb_block_height + 8 + y as i32) as i16;
                            let d = self.recon.planes[p]
                                .get(mb_x * 8 + x as i32, mb_y * mb_block_height + 8 + y as i32) as i16;
                            self.block[bi][y * 8 + x] = s - d;
                        }
                    }
                }
            }
            // pre quantization
            let xy = (self.mb_stride * mb_y + mb_x) as usize;
            if self.mc_mb_var[xy] < 2 * self.qscale * self.qscale {
                let vend = 20 * self.qscale;
                if sad8(self.new_pic.f.planes[0].row(mb_x * 16, mb_y * 16),
                        wrap_y, self.recon.planes[0].row(mb_x * 16, mb_y * 16), self.recon.planes[0].stride) < vend { skip_dct[0] = true; }
                if sad8(self.new_pic.f.planes[0].row(mb_x * 16 + 8, mb_y * 16),
                        wrap_y, self.recon.planes[0].row(mb_x * 16 + 8, mb_y * 16), self.recon.planes[0].stride) < vend { skip_dct[1] = true; }
                if sad8(self.new_pic.f.planes[0].row(mb_x * 16, mb_y * 16 + 8),
                        wrap_y, self.recon.planes[0].row(mb_x * 16, mb_y * 16 + 8), self.recon.planes[0].stride) < vend { skip_dct[2] = true; }
                if sad8(self.new_pic.f.planes[0].row(mb_x * 16 + 8, mb_y * 16 + 8),
                        wrap_y, self.recon.planes[0].row(mb_x * 16 + 8, mb_y * 16 + 8), self.recon.planes[0].stride) < vend { skip_dct[3] = true; }
                for (bi, p) in [(4usize, 1usize), (5, 2)] {
                    if sad8(self.new_pic.f.planes[p].row(mb_x * 8, mb_y * mb_block_height),
                            wrap_c, self.recon.planes[p].row(mb_x * 8, mb_y * mb_block_height), self.recon.planes[p].stride) < vend { skip_dct[bi] = true; }
                }
                if chroma_format == CHROMA_422 {
                    for (bi, p) in [(6usize, 1usize), (7, 2)] {
                        if sad8(self.new_pic.f.planes[p].row(mb_x * 8, mb_y * mb_block_height + 8),
                                wrap_c, self.recon.planes[p].row(mb_x * 8, mb_y * mb_block_height + 8), self.recon.planes[p].stride) < vend { skip_dct[bi] = true; }
                    }
                }
            }
        }

        // DCT & quantize
        for i in 0..mb_block_count {
            if !skip_dct[i] {
                let (last, overflow) = dct_quantize_ssse3(
                    &mut self.block[i],
                    self.qscale,
                    &self.quant,
                    &self.perm,
                    i,
                    self.y_dc_scale,
                    self.c_dc_scale,
                    self.max_qcoeff,
                    self.mb_intra,
                );
                self.block_last_index[i] = last;
                if overflow {
                    clip_coeffs(
                        &mut self.block[i],
                        last,
                        self.max_qcoeff,
                        self.min_qcoeff,
                        &self.intra_scan,
                        self.mb_intra,
                    );
                }
            } else {
                self.block_last_index[i] = -1;
            }
        }

        self.encode_mb_12(pb, motion_x, motion_y);
    }


    fn get_pixels_block(&mut self, block: usize, plane: usize, x: i32, y: i32) {
        let stride = self.new_pic.f.planes[plane].stride;
        let src = self.new_pic.f.planes[plane].row(x, y);
        for yy in 0..8 {
            for xx in 0..8 {
                self.block[block][yy * 8 + xx] = src[yy * stride + xx] as i16;
            }
        }
    }

    /// `write_slice_end`.
    fn write_slice_end(&mut self, pb: &mut PutBitContext) {
        pb.flush_put_bits();
    }

    /// One `encode_thread` invocation: encode rows `slice_start..slice_end`.
    fn encode_slice(&mut self, slice: usize, pb: &mut PutBitContext) -> Result<(), i32> {
        self.last_bits = pb.put_bits_count();
        self.mv_bits = 0;
        self.misc_bits = 0;
        self.i_tex_bits = 0;
        self.p_tex_bits = 0;
        self.i_count = 0;
        for i in 0..3 {
            self.last_dc[i] = 128 << self.intra_dc_precision;
            self.encoding_error[i] = 0;
        }
        self.mb_skip_run = 0;
        self.last_mv = [[[0; 2]; 2]; MV_DIRS];
        self.last_mv_dir = 0;
        self.resync_mb_x = 0;
        self.resync_mb_y = 0;
        self.first_slice_line = true;
        self.start_mb_y = self.slice_start[slice];
        self.end_mb_y = self.slice_end[slice];
        let start_mb_y = self.start_mb_y;
        let end_mb_y = self.end_mb_y;

        for mb_y in start_mb_y..end_mb_y {
            self.mb_x = 0;
            self.mb_y = mb_y;
            self.set_qscale(self.qscale);

            for mb_x in 0..self.mb_width {
                self.mb_x = mb_x;
                self.mb_y = mb_y;

                if self.rtp_mode() {
                    let mut is_gob_start = false;
                    if start_mb_y == mb_y && mb_y > 0 && mb_x == 0 {
                        is_gob_start = true;
                    }
                    match self.codec_id {
                        AV_CODEC_ID_MPEG2VIDEO => {
                            if mb_x == 0 && mb_y != 0 {
                                is_gob_start = true;
                            }
                            if self.mb_skip_run != 0 {
                                is_gob_start = false;
                            }
                        }
                        AV_CODEC_ID_MPEG1VIDEO => {
                            if mb_y >= 175 || self.mb_skip_run != 0 {
                                is_gob_start = false;
                            }
                        }
                        _ => {}
                    }
                    if is_gob_start {
                        if start_mb_y != mb_y || mb_x != 0 {
                            self.write_slice_end(pb);
                        }
                        self.encode_slice_header(pb);
                        self.clean_buffers();
                        self.first_slice_line = true;
                        self.resync_mb_x = mb_x;
                        self.resync_mb_y = mb_y;
                    }
                }

                if self.resync_mb_x == self.mb_x && self.resync_mb_y + 1 == self.mb_y {
                    self.first_slice_line = false;
                }

                self.mb_skipped = false;
                self.dquant = 0;

                let xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
                let mb_type = self.mb_type[xy];

                if mb_type.count_ones() > 1 {
                    self.encode_mb_hq(pb)?;
                } else {
                    let mut motion_x = 0;
                    let mut motion_y = 0;
                    self.mv_type = MV_TYPE_16X16;
                    match mb_type {
                        CANDIDATE_MB_TYPE_INTRA => {
                            self.mv_dir = 0;
                            self.mb_intra = true;
                            motion_x = 0;
                            motion_y = 0;
                            self.mv[0][0] = [0, 0];
                            self.mbintra_table[xy] = 1;
                        }
                        CANDIDATE_MB_TYPE_INTER => {
                            self.mv_dir = MV_DIR_FORWARD;
                            self.mb_intra = false;
                            motion_x = self.p_mv_table[self.mv_off() + xy][0];
                            motion_y = self.p_mv_table[self.mv_off() + xy][1];
                            self.mv[0][0] = [motion_x, motion_y];
                        }
                        CANDIDATE_MB_TYPE_BIDIR => {
                            self.mv_dir = MV_DIR_FORWARD | MV_DIR_BACKWARD;
                            self.mb_intra = false;
                            self.mv[0][0] = self.b_bidir_forw_mv_table[self.mv_off() + xy];
                            self.mv[1][0] = self.b_bidir_back_mv_table[self.mv_off() + xy];
                        }
                        CANDIDATE_MB_TYPE_BACKWARD => {
                            self.mv_dir = MV_DIR_BACKWARD;
                            self.mb_intra = false;
                            motion_x = self.b_back_mv_table[self.mv_off() + xy][0];
                            motion_y = self.b_back_mv_table[self.mv_off() + xy][1];
                            self.mv[1][0] = [motion_x, motion_y];
                        }
                        CANDIDATE_MB_TYPE_FORWARD => {
                            self.mv_dir = MV_DIR_FORWARD;
                            self.mb_intra = false;
                            motion_x = self.b_forw_mv_table[self.mv_off() + xy][0];
                            motion_y = self.b_forw_mv_table[self.mv_off() + xy][1];
                            self.mv[0][0] = [motion_x, motion_y];
                        }
                        _ => return Err(AVERROR_INVALIDDATA),
                    }

                    self.encode_mb_pixels(pb, motion_x, motion_y);
                    self.last_mv_dir = self.mv_dir;
                    self.reconstruct_mb();
                }

                self.qscale_table[xy] = self.qscale as i8;

                if self.mb_intra {
                    let off = self.mv_off();
                    self.p_mv_table[off + xy] = [0, 0];
                }
            }
        }
        self.write_slice_end(pb);
        Ok(())
    }

    fn rtp_mode(&self) -> bool {
        // MPEG-2 always; MPEG-1 only with multiple slice contexts.
        self.codec_id == AV_CODEC_ID_MPEG2VIDEO || self.slice_context_count > 1
    }

    /// `encode_mb_hq`-style candidate competition: encode every possible
    /// macroblock type and keep the one with the fewest bits
    /// (mb_decision == FF_MB_DECISION_SIMPLE).  Not reached with the default
    /// options for MPEG-1/2, but kept complete for correctness.
    fn encode_mb_hq(&mut self, pb: &mut PutBitContext) -> Result<(), i32> {
        let base = self.snapshot_mb();
        let xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
        let off = self.mv_off() + xy;
        // (mv_dir, mv_type, mb_intra, mv, motion_x, motion_y)
        let mut candidates: Vec<(i32, i32, bool, [[[i32; 2]; 4]; 2], i32, i32)> = Vec::new();
        let mt = self.mb_type[xy];
        if mt & CANDIDATE_MB_TYPE_INTER != 0 {
            let mv = self.p_mv_table[off];
            let mut m = [[[0; 2]; 4]; 2];
            m[0][0] = mv;
            candidates.push((MV_DIR_FORWARD, MV_TYPE_16X16, false, m, mv[0], mv[1]));
        }
        if mt & CANDIDATE_MB_TYPE_SKIPPED != 0 {
            candidates.push((MV_DIR_FORWARD, MV_TYPE_16X16, false, [[[0; 2]; 4]; 2], 0, 0));
        }
        if mt & CANDIDATE_MB_TYPE_FORWARD != 0 {
            let mv = self.b_forw_mv_table[off];
            let mut m = [[[0; 2]; 4]; 2];
            m[0][0] = mv;
            candidates.push((MV_DIR_FORWARD, MV_TYPE_16X16, false, m, mv[0], mv[1]));
        }
        if mt & CANDIDATE_MB_TYPE_BACKWARD != 0 {
            let mv = self.b_back_mv_table[off];
            let mut m = [[[0; 2]; 4]; 2];
            m[1][0] = mv;
            candidates.push((MV_DIR_BACKWARD, MV_TYPE_16X16, false, m, mv[0], mv[1]));
        }
        if mt & CANDIDATE_MB_TYPE_BIDIR != 0 {
            let mut m = [[[0; 2]; 4]; 2];
            m[0][0] = self.b_bidir_forw_mv_table[off];
            m[1][0] = self.b_bidir_back_mv_table[off];
            candidates.push((MV_DIR_FORWARD | MV_DIR_BACKWARD, MV_TYPE_16X16, false, m, 0, 0));
        }
        if mt & CANDIDATE_MB_TYPE_INTRA != 0 {
            candidates.push((0, MV_TYPE_16X16, true, [[[0; 2]; 4]; 2], 0, 0));
        }
        if candidates.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut best_bits = i32::MAX;
        let mut best_data = Vec::new();
        let mut best_state = base.clone();
        for (mv_dir, mv_type, mb_intra, mv, motion_x, motion_y) in candidates {
            self.restore_mb(&base);
            self.mv_dir = mv_dir;
            self.mv_type = mv_type;
            self.mb_intra = mb_intra;
            self.mv = mv;
            let mut tpb = PutBitContext::with_capacity(4096);
            self.encode_mb_pixels(&mut tpb, motion_x, motion_y);
            tpb.flush_put_bits();
            let bits = tpb.put_bits_count();
            if bits < best_bits {
                best_bits = bits;
                best_data = tpb.output().to_vec();
                best_state = self.snapshot_mb();
            }
        }
        self.restore_mb(&best_state);
        // append the winning bits
        let mut acc: u32 = 0;
        let mut nbits = 0;
        for k in 0..best_bits as usize {
            let bit = (best_data[k / 8] >> (7 - k % 8)) & 1;
            acc = (acc << 1) | bit as u32;
            nbits += 1;
            if nbits == 24 {
                pb.put_bits(24, acc as u64);
                acc = 0;
                nbits = 0;
            }
        }
        if nbits > 0 {
            pb.put_bits(nbits, acc as u64);
        }
        Ok(())
    }

    fn snapshot_mb(&self) -> MbSnapshot {
        MbSnapshot {
            last_dc: self.last_dc,
            last_mv: self.last_mv,
            mb_skip_run: self.mb_skip_run,
            qscale: self.qscale,
            block: self.block,
            block_last_index: self.block_last_index,
            mv_dir: self.mv_dir,
            mv_type: self.mv_type,
            mb_intra: self.mb_intra,
            mv: self.mv,
            mv_bits: self.mv_bits,
            i_tex_bits: self.i_tex_bits,
            p_tex_bits: self.p_tex_bits,
            i_count: self.i_count,
            misc_bits: self.misc_bits,
            last_bits: self.last_bits,
            recon: self.recon.clone(),
        }
    }

    fn restore_mb(&mut self, s: &MbSnapshot) {
        self.last_dc = s.last_dc;
        self.last_mv = s.last_mv;
        self.mb_skip_run = s.mb_skip_run;
        self.qscale = s.qscale;
        self.block = s.block;
        self.block_last_index = s.block_last_index;
        self.mv_dir = s.mv_dir;
        self.mv_type = s.mv_type;
        self.mb_intra = s.mb_intra;
        self.mv = s.mv;
        self.mv_bits = s.mv_bits;
        self.i_tex_bits = s.i_tex_bits;
        self.p_tex_bits = s.p_tex_bits;
        self.i_count = s.i_count;
        self.misc_bits = s.misc_bits;
        self.last_bits = s.last_bits;
        self.recon = s.recon.clone();
    }

    /// Encode one selected picture into an elementary-stream packet.
    fn encode_picture(&mut self) -> Result<Vec<u8>, i32> {
        self.set_frame_distances();

        if self.pict_type == AV_PICTURE_TYPE_I {
            self.no_rounding = false;
        } else if self.pict_type != AV_PICTURE_TYPE_B {
            // flipflop_rounding is 0 for MPEG-1/2
            self.no_rounding ^= false;
        }

        if self.qscale_opt.is_none() {
            self.lambda = if self.pict_type == AV_PICTURE_TYPE_B {
                self.last_lambda_for[3]
            } else {
                self.last_lambda_for[self.last_non_b_pict_type as usize]
            };
            self.update_qscale();
        }

        if self.pict_type != AV_PICTURE_TYPE_I {
            self.lambda = (self.lambda * 256 + 128) >> 8; // me_penalty_compensation = 256
            self.lambda2 = ((self.lambda2 as i64 * 256 + 128) >> 8) as i32;
            self.estimate_motion()?;
        } else {
            for i in 0..(self.mb_stride * self.mb_height) as usize {
                self.mb_type[i] = CANDIDATE_MB_TYPE_INTRA;
            }
            if self.qscale_opt.is_none() {
                self.mb_var_sum = self.mb_var_pass();
            }
            self.mc_mb_var_sum = 0;
        }

        // Scene change detection (scenechange_threshold == 0).
        if self.me.scene_change_score > 0 && self.pict_type == AV_PICTURE_TYPE_P {
            self.pict_type = AV_PICTURE_TYPE_I;
            for i in 0..(self.mb_stride * self.mb_height) as usize {
                self.mb_type[i] = CANDIDATE_MB_TYPE_INTRA;
            }
        }

        // f_code selection.
        if self.pict_type == AV_PICTURE_TYPE_P {
            self.f_code = self.get_best_fcode(&self.p_mv_table, CANDIDATE_MB_TYPE_INTER);
            self.fix_long_p_mvs(CANDIDATE_MB_TYPE_INTRA);
            // ff_fix_long_mvs(p_mv_table) with intra_penalty == 0
            let mut table = self.p_mv_table.clone();
            self.fix_long_mvs(&mut table, self.f_code, CANDIDATE_MB_TYPE_INTER, false);
            self.p_mv_table = table;
        } else if self.pict_type == AV_PICTURE_TYPE_B {
            let a = self.get_best_fcode(&self.b_forw_mv_table, CANDIDATE_MB_TYPE_FORWARD);
            let b = self.get_best_fcode(&self.b_bidir_forw_mv_table, CANDIDATE_MB_TYPE_BIDIR);
            self.f_code = a.max(b);
            let a = self.get_best_fcode(&self.b_back_mv_table, CANDIDATE_MB_TYPE_BACKWARD);
            let b = self.get_best_fcode(&self.b_bidir_back_mv_table, CANDIDATE_MB_TYPE_BIDIR);
            self.b_code = a.max(b);

            let mut t = self.b_forw_mv_table.clone();
            self.fix_long_mvs(&mut t, self.f_code, CANDIDATE_MB_TYPE_FORWARD, true);
            self.b_forw_mv_table = t;
            let mut t = self.b_back_mv_table.clone();
            self.fix_long_mvs(&mut t, self.b_code, CANDIDATE_MB_TYPE_BACKWARD, true);
            self.b_back_mv_table = t;
            let mut t = self.b_bidir_forw_mv_table.clone();
            self.fix_long_mvs(&mut t, self.f_code, CANDIDATE_MB_TYPE_BIDIR, true);
            self.b_bidir_forw_mv_table = t;
            let mut t = self.b_bidir_back_mv_table.clone();
            self.fix_long_mvs(&mut t, self.b_code, CANDIDATE_MB_TYPE_BIDIR, true);
            self.b_bidir_back_mv_table = t;
        }

        self.estimate_qp()?;

        if self.qscale < 3 && self.max_qcoeff <= 128 && self.pict_type == AV_PICTURE_TYPE_I
            && self.qscale_opt.is_none()
        {
            self.qscale = 3;
        }

        self.cur_key = self.pict_type == AV_PICTURE_TYPE_I;
        if self.cur_key {
            self.picture_in_gop_number = 0;
        }
        self.mb_x = 0;
        self.mb_y = 0;

        let mut out = Vec::new();
        for slice in 0..self.slice_context_count as usize {
            let mut pb = PutBitContext::with_capacity((self.width * self.height) as usize);
            if slice == 0 {
                self.last_bits = pb.put_bits_count();
                self.encode_picture_header(&mut pb);
                self.header_bits = pb.put_bits_count() - self.last_bits;
            }
            self.encode_slice(slice, &mut pb)?;
            pb.flush_put_bits();
            out.extend_from_slice(pb.output());
        }

        self.frame_bits = (out.len() * 8) as i32;
        self.total_bits += self.frame_bits as i64;

        // frame_end
        self.last_pict_type = self.pict_type;
        self.last_lambda_for[self.pict_type as usize] = self.cur_pic.quality;
        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last_non_b_pict_type = self.pict_type;
            let mut r = self.recon.clone();
            r.draw_edges();
            self.next_pic = Some(Pic {
                f: r,
                pts: self.cur_pic.pts,
                ..Pic::default()
            });
            self.last_ref_pts = self.cur_pic.pts;
        }
        Ok(out)
    }

    fn encode_next(&mut self) -> Result<Option<Vec<u8>>, i32> {
        let Some(pic) = self.select_input_picture() else {
            return Ok(None);
        };
        self.new_pic = pic.clone();
        self.cur_pic = pic;
        self.picture_number = self.cur_pic.display_picture_number;
        self.pict_type = self.cur_pic.pict_type;
        self.recon = Frame::new(
            self.mb_width,
            self.mb_height,
            self.chroma_x_shift,
            self.chroma_y_shift,
        );
        // cur_pic accessories are allocated from ZERO_EVERY_TIME pools.
        self.motion_val.fill([0, 0]);
        // frame_start(): non-B pictures rotate the reference pictures.
        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last_pic = self.next_pic.take();
        }
        let out = self.encode_picture()?;
        Ok(Some(out))
    }
}

// ---------------------------------------------------------------------------
// Pixel helpers (mpegvideoencdsp.c / me_cmp.c)
// ---------------------------------------------------------------------------

fn pix_sum(pix: &[u8], stride: usize, w: usize, h: usize) -> u32 {
    let mut s = 0u32;
    for y in 0..h {
        for x in 0..w {
            s = s.wrapping_add(pix[y * stride + x] as u32);
        }
    }
    s
}

fn pix_norm1(pix: &[u8], stride: usize, w: usize, h: usize) -> u32 {
    let mut s = 0u32;
    for y in 0..h {
        for x in 0..w {
            let p = pix[y * stride + x] as u32;
            s = s.wrapping_add(p * p);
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

fn sad16(a: &[u8], sa: usize, b: &[u8], sb: usize) -> i32 {
    let mut s = 0i32;
    for y in 0..16 {
        for x in 0..16 {
            s += (a[y * sa + x] as i32 - b[y * sb + x] as i32).abs();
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

fn sad8_mean(mean: u8, pix: &[u8], stride: usize) -> i32 {
    let mut s = 0i32;
    for y in 0..8 {
        for x in 0..8 {
            s += (pix[y * stride + x] as i32 - mean as i32).abs();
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

/// `pix_abs` SAD with halfpel interpolation of the reference: idx selects
/// [full, x2, y2, xy2], width `w` (8 or 16).
fn pix_abs_hpel(idx: usize, w: usize, src: &[u8], sstride: usize, refp: &[u8],
                rstride: usize, h: usize) -> i32 {
    let mut s = 0i32;
    match idx {
        0 => {
            for y in 0..h {
                for x in 0..w {
                    s += (src[y * sstride + x] as i32 - refp[y * rstride + x] as i32).abs();
                }
            }
        }
        1 => {
            for y in 0..h {
                for x in 0..w {
                    let v = (refp[y * rstride + x] as u32
                        + refp[y * rstride + x + 1] as u32
                        + 1)
                        >> 1;
                    s += (src[y * sstride + x] as i32 - v as i32).abs();
                }
            }
        }
        2 => {
            for y in 0..h {
                for x in 0..w {
                    let v = (refp[y * rstride + x] as u32
                        + refp[(y + 1) * rstride + x] as u32
                        + 1)
                        >> 1;
                    s += (src[y * sstride + x] as i32 - v as i32).abs();
                }
            }
        }
        _ => {
            for y in 0..h {
                for x in 0..w {
                    let a = refp[y * rstride + x] as u32;
                    let b = refp[y * rstride + x + 1] as u32;
                    let c = refp[(y + 1) * rstride + x] as u32;
                    let d = refp[(y + 1) * rstride + x + 1] as u32;
                    let h0 = (a + b + 1) >> 1;
                    let h1 = (c + d + 1) >> 1;
                    let v = (h0 + h1 + 1) >> 1;
                    s += (src[y * sstride + x] as i32 - v as i32).abs();
                }
            }
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Motion estimation (motion_est.c / motion_est_template.c)
// ---------------------------------------------------------------------------

impl Mpeg12Encoder {
    /// `get_limits` (restricted MV search).
    fn get_limits(&mut self, x: i32, y: i32, bframe: bool) {
        let range = 0; // avctx->me_range is 0
        let max_range = MAX_MV >> 1;
        let unrestricted = false;
        if unrestricted {
            self.me.xmin = -x - 16;
            self.me.ymin = -y - 16;
            self.me.xmax = -x + self.width;
            self.me.ymax = -y + self.height;
        } else {
            let _ = bframe;
            self.me.xmin = -x;
            self.me.ymin = -y;
            self.me.xmax = -x + self.mb_width * 16 - 16;
            self.me.ymax = -y + self.mb_height * 16 - 16;
        }
        let mut range = range;
        if range == 0 || range > max_range {
            range = max_range;
        }
        if range != 0 {
            self.me.xmin = self.me.xmin.max(-range);
            self.me.xmax = self.me.xmax.min(range);
            self.me.ymin = self.me.ymin.max(-range);
            self.me.ymax = self.me.ymax.min(range);
        }
    }

    /// `update_map_generation`.
    fn update_map_generation(&mut self) -> u32 {
        let c = &mut self.me;
        c.map_generation = c
            .map_generation
            .wrapping_add(1u32 << (ME_MAP_MV_BITS * 2));
        if c.map_generation == 0 {
            c.map_generation = 1u32 << (ME_MAP_MV_BITS * 2);
            c.map = [0; ME_MAP_SIZE];
        }
        c.map_generation
    }

    /// `ff_epzs_motion_search` for the halfpel 16x16 case (flags == 0).
    #[allow(clippy::too_many_arguments)]
    fn epzs(
        &mut self,
        src: &Frame,
        refp: &Frame,
        base_x: i32,
        base_y: i32,
        p: &[[i32; 2]; 10],
        last_mv: &[[i32; 2]],
        ref_mv_scale: i32,
        penalty_factor: i32,
        f_code: usize,
    ) -> (i32, i32, i32) {
        let shift = 1;
        let mut best = [0i32, 0];
        let mut dmin: i32;
        let mut next_dir: i32 = -1;
        let map_generation = self.update_map_generation();
        let pred_x = self.me.pred_x;
        let pred_y = self.me.pred_y;
        let xmin = self.me.xmin;
        let ymin = self.me.ymin;
        let xmax = self.xmax_me();
        let ymax = self.ymax_me();
        let ref_mv_stride = self.mb_stride;
        let ref_mv_xy = self.mb_x + self.mb_y * ref_mv_stride;
        let first_slice_line = self.first_slice_line;
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let mv_penalty: &[u8] = &self.mv_penalty[f_code];
        let sstride = src.planes[0].stride;
        let rstride = refp.planes[0].stride;
        let srow = src.planes[0].row(base_x, base_y);

        macro_rules! cmp_at {
            ($x:expr, $y:expr) => {{
                let x: i32 = $x;
                let y: i32 = $y;
                sad16(
                    srow,
                    sstride,
                    refp.planes[0].row(base_x + x, base_y + y),
                    rstride,
                )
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
                let map = &mut self.me.map;
                let score_map = &mut self.me.score_map;
                if map[index] != key {
                    let d0 = cmp_at!(x, y);
                    map[index] = key;
                    score_map[index] = d0 as u32;
                    let d = d0
                        + (mv_penalty[(MAX_DMV + (x << shift) - pred_x) as usize] as i32
                            + mv_penalty[(MAX_DMV + (y << shift) - pred_y) as usize] as i32)
                            * penalty_factor;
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
                let map = &mut self.me.map;
                let score_map = &mut self.me.score_map;
                if map[index] != key {
                    let d0 = cmp_at!(x, y);
                    map[index] = key;
                    score_map[index] = d0 as u32;
                    let d = d0
                        + (mv_penalty[(MAX_DMV + (x << shift) - pred_x) as usize] as i32
                            + mv_penalty[(MAX_DMV + (y << shift) - pred_y) as usize] as i32)
                            * penalty_factor;
                    if d < dmin {
                        best = [x, y];
                        dmin = d;
                        next_dir = $dir;
                    }
                }
            }};
        }

        dmin = cmp_at!(0, 0);
        self.me.map[0] = map_generation;
        self.me.score_map[0] = dmin as u32;

        if self.pict_type == AV_PICTURE_TYPE_B {
            dmin += (mv_penalty[(MAX_DMV + pred_x) as usize] as i32
                + mv_penalty[(MAX_DMV + pred_y) as usize] as i32)
                * penalty_factor;
        }

        if first_slice_line {
            check_mv!(p[1][0] >> shift, p[1][1] >> shift);
            check_clipped_mv!(
                ((last_mv[ref_mv_xy as usize][0] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16)
                    as i32,
                ((last_mv[ref_mv_xy as usize][1] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16)
                    as i32
            );
        } else {
            if dmin < ((16 * 16 * 256) >> 8)
                && (p[1][0] | p[1][1] | p[2][0] | p[2][1] | p[3][0] | p[3][1]) == 0
            {
                self.me.skip = true;
                return (0, 0, dmin);
            }
            check_mv!(p[4][0] >> shift, p[4][1] >> shift);
            check_clipped_mv!(p[4][0] >> shift, (p[4][1] >> shift) - 1);
            check_clipped_mv!(p[4][0] >> shift, (p[4][1] >> shift) + 1);
            check_clipped_mv!((p[4][0] >> shift) - 1, p[4][1] >> shift);
            check_clipped_mv!((p[4][0] >> shift) + 1, p[4][1] >> shift);
            check_clipped_mv!(
                ((last_mv[ref_mv_xy as usize][0] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16)
                    as i32,
                ((last_mv[ref_mv_xy as usize][1] as i64 * ref_mv_scale as i64 + (1 << 15)) >> 16)
                    as i32
            );
            check_mv!(p[1][0] >> shift, p[1][1] >> shift);
            check_mv!(p[2][0] >> shift, p[2][1] >> shift);
            check_mv!(p[3][0] >> shift, p[3][1] >> shift);
        }

        if dmin > 16 * 16 * 4 {
            check_clipped_mv!(
                ((last_mv[(ref_mv_xy + 1) as usize][0] as i64 * ref_mv_scale as i64 + (1 << 15))
                    >> 16) as i32,
                ((last_mv[(ref_mv_xy + 1) as usize][1] as i64 * ref_mv_scale as i64 + (1 << 15))
                    >> 16) as i32
            );
            if self.mb_y + 1 < self.end_mb_y {
                check_clipped_mv!(
                    ((last_mv[(ref_mv_xy + ref_mv_stride) as usize][0] as i64 * ref_mv_scale as i64
                        + (1 << 15))
                        >> 16) as i32,
                    ((last_mv[(ref_mv_xy + ref_mv_stride) as usize][1] as i64 * ref_mv_scale as i64
                        + (1 << 15))
                        >> 16) as i32
                );
            }
        }

        // small_diamond_search (dia_size == 0)
        {
            let key = ((best[1] as u32) << ME_MAP_MV_BITS)
                .wrapping_add(best[0] as u32)
                .wrapping_add(map_generation);
            let index = (((best[1] as u32) << ME_MAP_SHIFT).wrapping_add(best[0] as u32) as usize)
                & (ME_MAP_SIZE - 1);
            if self.me.map[index] != key {
                let d0 = cmp_at!(best[0], best[1]);
                self.me.score_map[index] = d0 as u32;
                self.me.map[index] = key;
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

        (best[0], best[1], dmin)
    }

    #[inline]
    fn xmax_me(&self) -> i32 {
        self.me.xmax
    }
    #[inline]
    fn ymax_me(&self) -> i32 {
        self.me.ymax
    }

    /// `sad_hpel_motion_search`.
    fn sad_hpel(
        &mut self,
        src: &Frame,
        refp: &Frame,
        mx_ptr: &mut i32,
        my_ptr: &mut i32,
        dmin: i32,
        f_code: usize,
    ) -> i32 {
        let penalty_factor = self.me.sub_penalty_factor;
        let mut dminh = dmin;
        if self.me.skip {
            *mx_ptr = 0;
            *my_ptr = 0;
            return dmin;
        }
        let mut mx = *mx_ptr;
        let mut my = *my_ptr;
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let base_x = mb_x * 16 + mx;
        let base_y = mb_y * 16 + my;
        let xmin = self.me.xmin;
        let ymin = self.me.ymin;
        let xmax = self.me.xmax;
        let ymax = self.me.ymax;
        let pred_x = self.me.pred_x;
        let pred_y = self.me.pred_y;
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let sstride = src.planes[0].stride;
        let rstride = refp.planes[0].stride;
        let srow = src.planes[0].row(mb_x * 16, mb_y * 16);
        let mv_penalty: &[u8] = &self.mv_penalty[f_code];

        let mut check = |x: i32, y: i32, dx: &mut i32, dy: &mut i32, dminh: &mut i32,
                         pen_x: i32, pen_y: i32| {
            let idx = ((x != 0) as usize) + 2 * ((y != 0) as usize);
            let d0 = pix_abs_hpel(idx, 16, srow, sstride,
                refp.planes[0].row(base_x + (x >> 1), base_y + (y >> 1)), rstride, 16);
            let d = d0
                + (mv_penalty[(MAX_DMV + pen_x + x) as usize] as i32
                    + mv_penalty[(MAX_DMV + pen_y + y) as usize] as i32)
                    * penalty_factor;
            if d < *dminh {
                *dminh = d;
                *dx = x;
                *dy = y;
            }
        };

        if mx > xmin && mx < xmax && my > ymin && my < ymax {
            let mut dx = 0;
            let mut dy = 0;
            let index = my * (1 << ME_MAP_SHIFT) + mx;
            let mask = ME_MAP_SIZE as i32 - 1;
            let t = self.me.score_map[((index - (1 << ME_MAP_SHIFT)) & mask) as usize] as i32;
            let l = self.me.score_map[((index - 1) & mask) as usize] as i32;
            let r = self.me.score_map[((index + 1) & mask) as usize] as i32;
            let b = self.me.score_map[((index + (1 << ME_MAP_SHIFT)) & mask) as usize] as i32;
            mx += mx;
            my += my;
            let pen_x = pred_x + mx;
            let pen_y = pred_y + my;

            let mut yy = my - 2;
            if t <= b {
                check(0, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                if l <= r {
                    check(-1, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    if t + r <= b + l {
                        check(1, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                        yy += 2;
                    } else {
                        yy += 2;
                        check(-1, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    }
                    check(-1, 0, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                } else {
                    check(1, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    if t + l <= b + r {
                        check(-1, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                        yy += 2;
                    } else {
                        yy += 2;
                        check(1, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    }
                    check(1, 0, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                }
            } else {
                if l <= r {
                    if t + l <= b + r {
                        check(-1, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                        yy += 2;
                    } else {
                        yy += 2;
                        check(1, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    }
                    check(-1, 0, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    check(-1, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                } else {
                    if t + r <= b + l {
                        check(1, -1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                        yy += 2;
                    } else {
                        yy += 2;
                        check(-1, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    }
                    check(1, 0, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                    check(1, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
                }
                check(0, 1, &mut dx, &mut dy, &mut dminh, pen_x, pen_y);
            }
            let _ = yy;
            mx += dx;
            my += dy;
        } else {
            mx += mx;
            my += my;
        }
        *mx_ptr = mx;
        *my_ptr = my;
        dminh
    }

    /// `set_p_mv_tables` (mv4 = 1).
    fn set_p_mv_tables(&mut self, mx: i32, my: i32) {
        let xy = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let off = self.mv_off();
        self.p_mv_table[off + xy] = [mx, my];
        let mot_xy = 2 * self.mb_x + 2 * self.mb_y * self.b8_stride;
        for i in 0..4 {
            let off = match i {
                0 => mot_xy,
                1 => mot_xy + 1,
                2 => mot_xy + self.b8_stride,
                _ => mot_xy + self.b8_stride + 1,
            };
            self.motion_val[(2 + off) as usize] = [mx, my];
        }
    }

    /// `ff_estimate_p_frame_motion` for the SIMPLE mb_decision path.
    fn estimate_p_frame_motion(&mut self, src: &Frame, last: &Frame) {
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let shift = 1;
        let mut mb_type = 0u32;
        let mut mx = 0;
        let mut my = 0;

        let lambda = self.lambda;
        let lambda2 = self.lambda2;
        self.me.penalty_factor = lambda >> FF_LAMBDA_SHIFT;
        self.me.sub_penalty_factor = lambda >> FF_LAMBDA_SHIFT;
        self.me.mb_penalty_factor = lambda >> FF_LAMBDA_SHIFT;
        let _ = lambda2;

        self.get_limits(16 * mb_x, 16 * mb_y, false);
        self.me.skip = false;

        let sstride = src.planes[0].stride;
        let pix = src.planes[0].row(mb_x * 16, mb_y * 16);
        let sum = pix_sum(pix, sstride, 16, 16);
        let varc = (pix_norm1(pix, sstride, 16, 16)
            .wrapping_sub(((sum as u32 * sum) >> 8))
            .wrapping_add(500)) as i32;
        let xy = (self.mb_stride * mb_y + mb_x) as usize;
        self.mb_mean[xy] = ((sum + 128) >> 8) as u8;
        self.mb_var[xy] = (varc + 128) >> 8;
        self.me.mb_var_sum += ((varc + 128) >> 8) as i64;

        // predictors from cur_pic.motion_val
        let mot_xy = 2 * mb_x + 2 * mb_y * self.b8_stride;
        let mval = |s: &Self, idx: i32| -> [i32; 2] {
            if idx < 0 {
                [0, 0]
            } else {
                s.motion_val.get((2 + idx) as usize).copied().unwrap_or([0, 0])
            }
        };
        let mut p = [[0i32; 2]; 10];
        p[1] = mval(self, mot_xy - 1);
        if p[1][0] > (self.me.xmax << shift) {
            p[1][0] = self.me.xmax << shift;
        }
        if !self.first_slice_line {
            p[2] = mval(self, mot_xy - self.b8_stride);
            p[3] = mval(self, mot_xy - self.b8_stride + 2);
            if p[2][1] > (self.me.ymax << shift) {
                p[2][1] = self.me.ymax << shift;
            }
            if p[3][0] < (self.me.xmin << shift) {
                p[3][0] = self.me.xmin << shift;
            }
            if p[3][1] > (self.me.ymax << shift) {
                p[3][1] = self.me.ymax << shift;
            }
            p[4] = [
                mid_pred(p[1][0], p[2][0], p[3][0]),
                mid_pred(p[1][1], p[2][1], p[3][1]),
            ];
            self.me.pred_x = p[1][0];
            self.me.pred_y = p[1][1];
        } else {
            self.me.pred_x = p[1][0];
            self.me.pred_y = p[1][1];
        }

        let last_mv = self.p_mv_table.clone();
        let (mut mx, mut my, dmin) = self.epzs(src, last, 16 * mb_x, 16 * mb_y, &p, &last_mv,
                                              32768, self.me.penalty_factor, self.f_code as usize);

        // vard = SSE between src and ref at the fullpel MV
        let vard = {
            let srow = src.planes[0].row(mb_x * 16, mb_y * 16);
            let rrow = last.planes[0].row(mb_x * 16 + mx, mb_y * 16 + my);
            sse16(srow, sstride, rrow, last.planes[0].stride) as i32
        };
        self.mc_mb_var[xy] = (vard + 128) >> 8;
        self.me.mc_mb_var_sum += ((vard + 128) >> 8) as i64;

        // SIMPLE mb_decision path
        mb_type = CANDIDATE_MB_TYPE_INTER;
        let dmin = self.sad_hpel(src, last, &mut mx, &mut my, dmin, self.f_code as usize);

        self.set_p_mv_tables(mx, my);

        // intra luma score (mb_cmp == SAD)
        let mean = ((sum + 128) >> 8) as u8;
        let mut intra_score = sad16_mean(mean, pix, sstride);
        intra_score += self.me.mb_penalty_factor * 16;

        if intra_score < dmin {
            mb_type = CANDIDATE_MB_TYPE_INTRA;
        }

        {
            let p_score = vard.min(varc - 500 + (lambda2 >> FF_LAMBDA_SHIFT) * 100);
            let i_score = varc - 500 + (lambda2 >> FF_LAMBDA_SHIFT) * 20;
            self.me.scene_change_score += ff_sqrt(p_score.max(0) as u32) as i32
                - ff_sqrt(i_score.max(0) as u32) as i32;
        }

        self.mb_type[xy] = mb_type;
    }

    /// `estimate_motion_b`.
    fn estimate_motion_b(
        &mut self,
        src: &Frame,
        refp: &Frame,
        mv_table: &mut [[i32; 2]],
        ref_index: usize,
        f_code: i32,
    ) -> i32 {
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let shift = 1;
        let mot_stride = self.mb_stride;
        let mot_xy = mb_y * mot_stride + mb_x;
        let off = self.mv_off();
        let mut p = [[0i32; 2]; 10];

        self.get_limits(16 * mb_x, 16 * mb_y, true);

        p[1] = mv_table[off + mot_xy as usize - 1];
        if p[1][0] > (self.me.xmax << shift) {
            p[1][0] = self.me.xmax << shift;
        }
        if !self.first_slice_line {
            p[2] = mv_table[off + (mot_xy - mot_stride) as usize];
            p[3] = mv_table[off + (mot_xy - mot_stride + 1) as usize];
            if p[2][1] > (self.me.ymax << shift) {
                p[2][1] = self.me.ymax << shift;
            }
            if p[3][0] < self.me.xmin * (1 << shift) {
                p[3][0] = self.me.xmin * (1 << shift);
            }
            if p[3][1] > (self.me.ymax << shift) {
                p[3][1] = self.me.ymax << shift;
            }
            p[4] = [
                mid_pred(p[1][0], p[2][0], p[3][0]),
                mid_pred(p[1][1], p[2][1], p[3][1]),
            ];
        }
        self.me.pred_x = p[1][0];
        self.me.pred_y = p[1][1];

        let pp = self.next_pic.as_ref().unwrap().pts - self.last_pic.as_ref().unwrap().pts;
        let pb = self.new_pic.pts - self.last_pic.as_ref().unwrap().pts;
        let mv_scale = if ref_index == 0 {
            ((pb << (16 - shift)) / pp) as i32
        } else {
            (((pb - pp) * (1 << (16 - shift))) / pp) as i32
        };
        let last_mv = self.p_mv_table.clone();

        let (mut mx, mut my, dmin) = self.epzs(
            src,
            refp,
            16 * mb_x,
            16 * mb_y,
            &p,
            &last_mv,
            mv_scale,
            self.me.penalty_factor,
            f_code as usize,
        );

        let dmin = self.sad_hpel(src, refp, &mut mx, &mut my, dmin, f_code as usize);

        mv_table[off + mot_xy as usize] = [mx, my];
        dmin
    }

    /// `bidir_refine` with bidir_refine == 1 (limit 8).
    fn bidir_refine(&mut self, src: &Frame, last: &Frame, next: &Frame) -> i32 {
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let mot_stride = self.mb_stride;
        let xy = mb_y * mot_stride + mb_x;
        let off = self.mv_off();
        let shift = 1;
        let xmin = self.me.xmin * (1 << shift);
        let ymin = self.me.ymin * (1 << shift);
        let xmax = self.me.xmax << shift;
        let ymax = self.me.ymax << shift;

        let pred_fx = self.b_bidir_forw_mv_table[off + xy as usize - 1][0];
        let pred_fy = self.b_bidir_forw_mv_table[off + xy as usize - 1][1];
        let pred_bx = self.b_bidir_back_mv_table[off + xy as usize - 1][0];
        let pred_by = self.b_bidir_back_mv_table[off + xy as usize - 1][1];
        let mut motion_fx = self.b_forw_mv_table[off + xy as usize][0];
        let mut motion_fy = self.b_forw_mv_table[off + xy as usize][1];
        let mut motion_bx = self.b_back_mv_table[off + xy as usize][0];
        let mut motion_by = self.b_back_mv_table[off + xy as usize][1];
        self.b_bidir_forw_mv_table[off + xy as usize] = [motion_fx, motion_fy];
        self.b_bidir_back_mv_table[off + xy as usize] = [motion_bx, motion_by];

        #[inline]
        fn hash(fx: i32, fy: i32, bx: i32, by: i32) -> i32 {
            fx + 17 * fy + 63 * bx + 117 * by
        }
        let mut hashidx = hash(motion_fx, motion_fy, motion_bx, motion_by);
        let mut map = [0u8; 256];
        map[(hashidx & 255) as usize] = 1;

        let mut fbmin = self.check_bidir_mv(
            src, last, next, motion_fx, motion_fy, motion_bx, motion_by, pred_fx, pred_fy,
            pred_bx, pred_by,
        );

        const VECT: [[i8; 4]; 80] = [
            [0, 0, 0, 1], [0, 0, 0, -1], [0, 0, 1, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, -1, 0, 0], [1, 0, 0, 0], [-1, 0, 0, 0],
            [0, 0, 1, 1], [0, 0, -1, -1], [0, 1, 1, 0], [0, -1, -1, 0], [1, 1, 0, 0], [-1, -1, 0, 0], [1, 0, 0, 1], [-1, 0, 0, -1],
            [0, 1, 0, 1], [0, -1, 0, -1], [1, 0, 1, 0], [-1, 0, -1, 0],
            [0, 0, -1, 1], [0, 0, 1, -1], [0, -1, 1, 0], [0, 1, -1, 0], [-1, 1, 0, 0], [1, -1, 0, 0], [1, 0, 0, -1], [-1, 0, 0, 1],
            [0, -1, 0, 1], [0, 1, 0, -1], [-1, 0, 1, 0], [1, 0, -1, 0],
            [0, 1, 1, 1], [0, -1, -1, -1], [1, 1, 1, 0], [-1, -1, -1, 0], [1, 1, 0, 1], [-1, -1, 0, -1], [1, 0, 1, 1], [-1, 0, -1, -1],
            [0, -1, 1, 1], [0, 1, -1, -1], [-1, 1, 1, 0], [1, -1, -1, 0], [1, 1, 0, -1], [-1, -1, 0, 1], [1, 0, -1, 1], [-1, 0, 1, -1],
            [0, 1, -1, 1], [0, -1, 1, -1], [1, -1, 1, 0], [-1, 1, -1, 0], [-1, 1, 0, 1], [1, -1, 0, -1], [1, 0, 1, -1], [-1, 0, -1, 1],
            [0, 1, 1, -1], [0, -1, -1, 1], [1, 1, -1, 0], [-1, -1, 1, 0], [1, -1, 0, 1], [-1, 1, 0, -1], [-1, 0, 1, 1], [1, 0, -1, -1],
            [1, 1, 1, 1], [-1, -1, -1, -1],
            [1, 1, 1, -1], [-1, -1, -1, 1], [1, 1, -1, 1], [-1, -1, 1, -1], [1, -1, 1, 1], [-1, 1, -1, -1], [-1, 1, 1, 1], [1, -1, -1, -1],
            [1, 1, -1, -1], [-1, -1, 1, 1], [1, -1, -1, 1], [-1, 1, 1, -1], [1, -1, 1, -1], [-1, 1, -1, 1],
        ];
        let limit = 8usize; // bidir_refine == 1
        let mut end;
        let mut borderdist = 0i32;
        loop {
            end = 1;
            borderdist = 0;
            macro_rules! check_bidir {
                ($fx:expr, $fy:expr, $bx:expr, $by:expr) => {{
                    let (fx, fy, bx, by): (i32, i32, i32, i32) = ($fx, $fy, $bx, $by);
                    if map[((hashidx + hash(fx, fy, bx, by)) & 255) as usize] == 0
                        && (fx <= 0 || motion_fx + fx <= xmax)
                        && (fy <= 0 || motion_fy + fy <= ymax)
                        && (bx <= 0 || motion_bx + bx <= xmax)
                        && (by <= 0 || motion_by + by <= ymax)
                        && (fx >= 0 || motion_fx + fx >= xmin)
                        && (fy >= 0 || motion_fy + fy >= ymin)
                        && (bx >= 0 || motion_bx + bx >= xmin)
                        && (by >= 0 || motion_by + by >= ymin)
                    {
                        map[((hashidx + hash(fx, fy, bx, by)) & 255) as usize] = 1;
                        let score = self.check_bidir_mv(
                            src,
                            last,
                            next,
                            motion_fx + fx,
                            motion_fy + fy,
                            motion_bx + bx,
                            motion_by + by,
                            pred_fx,
                            pred_fy,
                            pred_bx,
                            pred_by,
                        );
                        if score < fbmin {
                            hashidx += hash(fx, fy, bx, by);
                            fbmin = score;
                            motion_fx += fx;
                            motion_fy += fy;
                            motion_bx += bx;
                            motion_by += by;
                            end = 0;
                        }
                    }
                }};
            }
            macro_rules! check_bidir2 {
                ($a:expr, $b:expr, $c:expr, $d:expr) => {{
                    check_bidir!($a, $b, $c, $d);
                    check_bidir!(-$a, -$b, -$c, -$d);
                }};
            }
            check_bidir2!(0, 0, 0, 1);
            check_bidir2!(0, 0, 1, 0);
            check_bidir2!(0, 1, 0, 0);
            check_bidir2!(1, 0, 0, 0);
            for i in 8..limit {
                let fx = motion_fx + VECT[i][0] as i32;
                let fy = motion_fy + VECT[i][1] as i32;
                let bx = motion_bx + VECT[i][2] as i32;
                let by = motion_by + VECT[i][3] as i32;
                if borderdist <= 0 {
                    let a = (xmax - fx.max(bx)) | (fx.min(bx) - xmin);
                    let b = (ymax - fy.max(by)) | (fy.min(by) - ymin);
                    if (a | b) < 0 {
                        map[((hashidx + hash(fx, fy, bx, by)) & 255) as usize] = 1;
                    }
                }
                if map[((hashidx + hash(fx, fy, bx, by)) & 255) as usize] == 0 {
                    map[((hashidx + hash(fx, fy, bx, by)) & 255) as usize] = 1;
                    let score = self.check_bidir_mv(
                        src, last, next, fx, fy, bx, by, pred_fx, pred_fy, pred_bx, pred_by,
                    );
                    if score < fbmin {
                        hashidx += hash(fx, fy, bx, by);
                        fbmin = score;
                        motion_fx = fx;
                        motion_fy = fy;
                        motion_bx = bx;
                        motion_by = by;
                        end = 0;
                        borderdist -= 1;
                        if borderdist <= 0 {
                            let a = (xmax - fx.max(bx)).min(fx.min(bx) - xmin);
                            let b = (ymax - fy.max(by)).min(fy.min(by) - ymin);
                            borderdist = a.min(b);
                        }
                    }
                }
            }
            if end != 0 {
                break;
            }
        }

        self.b_bidir_forw_mv_table[off + xy as usize] = [motion_fx, motion_fy];
        self.b_bidir_back_mv_table[off + xy as usize] = [motion_bx, motion_by];
        fbmin
    }

    /// `check_bidir_mv`.
    #[allow(clippy::too_many_arguments)]
    fn check_bidir_mv(
        &mut self,
        src: &Frame,
        last: &Frame,
        next: &Frame,
        motion_fx: i32,
        motion_fy: i32,
        motion_bx: i32,
        motion_by: i32,
        pred_fx: i32,
        pred_fy: i32,
        pred_bx: i32,
        pred_by: i32,
    ) -> i32 {
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let sstride = src.planes[0].stride;
        let lstride = last.planes[0].stride;
        let nstride = next.planes[0].stride;
        let srow = src.planes[0].row(mb_x * 16, mb_y * 16);
        let mut dest = vec![0u8; 16 * 16];
        let dstride = 16usize;

        let dxy = (((motion_fy & 1) << 1) | (motion_fx & 1)) as usize;
        let src_x = motion_fx >> 1;
        let src_y = motion_fy >> 1;
        let ptr = last.planes[0].row(mb_x * 16 + src_x, mb_y * 16 + src_y);
        HPEL_PUT.f[dxy](&mut dest, dstride, ptr, lstride, 16, 16);

        let dxy = (((motion_by & 1) << 1) | (motion_bx & 1)) as usize;
        let src_x = motion_bx >> 1;
        let src_y = motion_by >> 1;
        let ptr = next.planes[0].row(mb_x * 16 + src_x, mb_y * 16 + src_y);
        HPEL_AVG.f[dxy](&mut dest, dstride, ptr, nstride, 16, 16);

        let mv_penalty_f = &self.mv_penalty[self.f_code as usize];
        let mv_penalty_b = &self.mv_penalty[self.b_code as usize];
        let mb_penalty_factor = self.me.mb_penalty_factor;
        let sad = sad16(srow, sstride, &dest, dstride);
        let pen = (mv_penalty_f[(MAX_DMV + motion_fx - pred_fx) as usize] as i32
            + mv_penalty_f[(MAX_DMV + motion_fy - pred_fy) as usize] as i32)
            * mb_penalty_factor
            + (mv_penalty_b[(MAX_DMV + motion_bx - pred_bx) as usize] as i32
                + mv_penalty_b[(MAX_DMV + motion_by - pred_by) as usize] as i32)
                * mb_penalty_factor;
        sad + pen
    }

    /// `ff_estimate_b_frame_motion` for MPEG-1/2 (SIMPLE mb_decision).
    fn estimate_b_frame_motion(&mut self, src: &Frame, last: &Frame, next: &Frame) {
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let xy = (mb_y * self.mb_stride + mb_x) as usize;
        self.get_limits(16 * mb_x, 16 * mb_y, true);
        self.me.skip = false;

        let lambda = self.lambda;
        self.me.penalty_factor = lambda >> FF_LAMBDA_SHIFT;
        self.me.sub_penalty_factor = lambda >> FF_LAMBDA_SHIFT;
        self.me.mb_penalty_factor = lambda >> FF_LAMBDA_SHIFT;

        self.me.skip = false;
        let mut t = self.b_forw_mv_table.clone();
        let fmin = self.estimate_motion_b(src, last, &mut t, 0, self.f_code) + 3 * self.me.mb_penalty_factor;
        self.b_forw_mv_table = t;
        self.me.skip = false;
        let mut t = self.b_back_mv_table.clone();
        let bmin = self.estimate_motion_b(src, next, &mut t, 2, self.b_code) + 2 * self.me.mb_penalty_factor;
        self.b_back_mv_table = t;
        self.me.skip = false;
        let fbmin = self.bidir_refine(src, last, next) + self.me.mb_penalty_factor;

        let mut score = fmin;
        let mut mbtype = CANDIDATE_MB_TYPE_FORWARD;
        if bmin < score {
            score = bmin;
            mbtype = CANDIDATE_MB_TYPE_BACKWARD;
        }
        if fbmin < score {
            score = fbmin;
            mbtype = CANDIDATE_MB_TYPE_BIDIR;
        }
        let score = (((score as i64 * score as i64 + 128 * 256) as u64) >> 16) as i32;
        self.me.mc_mb_var_sum += score as i64;
        self.mc_mb_var[xy] = score;

        self.mb_type[xy] = mbtype;
    }

    /// Port of `ff_estimate_p_frame_motion` / `ff_estimate_b_frame_motion`
    /// over all slices.
    fn estimate_motion(&mut self) -> Result<(), i32> {
        let src = self.new_pic.f.clone();
        let last = self.last_pic.as_ref().ok_or(AVERROR_INVALIDDATA)?.f.clone();
        let next = self.next_pic.as_ref().map(|p| p.f.clone());
        if self.pict_type == AV_PICTURE_TYPE_B && next.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        let base_me = self.me.clone();
        let mut me0 = None;
        let mut var_sum = 0i64;
        let mut mc_var_sum = 0i64;
        let mut scene = 0i32;

        for slice in 0..self.slice_context_count as usize {
            if slice > 0 {
                self.me = base_me.clone();
            }
            self.me.mb_var_sum = 0;
            self.me.mc_mb_var_sum = 0;
            self.me.scene_change_score = 0;
            self.first_slice_line = true;
            self.start_mb_y = self.slice_start[slice];
            self.end_mb_y = self.slice_end[slice];
            for mb_y in self.start_mb_y..self.end_mb_y {
                self.mb_y = mb_y;
                for mb_x in 0..self.mb_width {
                    self.mb_x = mb_x;
                    if self.pict_type == AV_PICTURE_TYPE_B {
                        self.estimate_b_frame_motion(&src, &last, next.as_ref().unwrap());
                    } else {
                        self.estimate_p_frame_motion(&src, &last);
                    }
                }
                self.first_slice_line = false;
            }
            var_sum += self.me.mb_var_sum;
            mc_var_sum += self.me.mc_mb_var_sum;
            scene += self.me.scene_change_score;
            if slice == 0 {
                me0 = Some(self.me.clone());
            }
        }
        if let Some(m) = me0 {
            self.me = m;
        }
        self.mb_var_sum = var_sum;
        self.mc_mb_var_sum = mc_var_sum;
        self.me.scene_change_score = scene;
        Ok(())
    }

    /// `ff_get_best_fcode`.
    fn get_best_fcode(&self, mv_table: &[[i32; 2]], mbtype: u32) -> i32 {
        let range = if self.codec_id == AV_CODEC_ID_MPEG2VIDEO { 256 } else { i32::MAX / 2 };
        let mut score = [0i32; 8];
        for (i, s) in score.iter_mut().enumerate() {
            *s = self.mb_num() * (8 - i as i32);
        }
        for y in 0..self.mb_height {
            let mut xy = (y * self.mb_stride) as usize;
            for _x in 0..self.mb_width {
                if self.mb_type[xy] & mbtype != 0 {
                    let mv = mv_table[self.mv_off() + xy];
                    let mx = mv[0];
                    let my = mv[1];
                    let fcode = self.fcode_tab[(mx + MAX_MV) as usize]
                        .max(self.fcode_tab[(my + MAX_MV) as usize]);
                    if mx >= range || mx < -range || my >= range || my < -range {
                        xy += 1;
                        continue;
                    }
                    for j in 0..(fcode as usize).min(8) {
                        if self.pict_type == AV_PICTURE_TYPE_B || self.mc_mb_var[xy] < self.mb_var[xy] {
                            score[j] -= 170;
                        }
                    }
                }
                xy += 1;
            }
        }
        let mut best_fcode = -1;
        let mut best_score = -10_000_000;
        for i in 1..8 {
            if score[i] > best_score {
                best_score = score[i];
                best_fcode = i as i32;
            }
        }
        best_fcode
    }

    /// `ff_fix_long_mvs`.
    fn fix_long_mvs(&mut self, mv_table: &mut [[i32; 2]], f_code: i32, mbtype: u32, truncate: bool) {
        let mut range = 8i32 << f_code; // FMT_MPEG1
        if self.mb_height == 0 {
            return;
        }
        let h_range = range;
        let v_range = range;
        for y in 0..self.mb_height {
            let mut xy = (y * self.mb_stride) as usize;
            for _x in 0..self.mb_width {
                if self.mb_type[xy] & mbtype != 0 {
                    let off = self.mv_off() + xy;
                    if mv_table[off][0] >= h_range
                        || mv_table[off][0] < -h_range
                        || mv_table[off][1] >= v_range
                        || mv_table[off][1] < -v_range
                    {
                        if truncate {
                            if mv_table[off][0] > h_range - 1 {
                                mv_table[off][0] = h_range - 1;
                            } else if mv_table[off][0] < -h_range {
                                mv_table[off][0] = -h_range;
                            }
                            if mv_table[off][1] > v_range - 1 {
                                mv_table[off][1] = v_range - 1;
                            } else if mv_table[off][1] < -v_range {
                                mv_table[off][1] = -v_range;
                            }
                        } else {
                            self.mb_type[xy] &= !mbtype;
                            self.mb_type[xy] |= CANDIDATE_MB_TYPE_INTRA;
                            mv_table[off][0] = 0;
                            mv_table[off][1] = 0;
                        }
                    }
                }
                xy += 1;
            }
        }
    }

    /// `ff_fix_long_p_mvs` (only the 4MV path has effects; 4MV is rejected).
    fn fix_long_p_mvs(&mut self, _type: u32) {}
}

// ---------------------------------------------------------------------------
// Encoder API
// ---------------------------------------------------------------------------

impl Encoder for Mpeg12Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.configure(par)?;
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if self.par.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        // ff_mpv_encode_picture() increments this for every call, including
        // the NULL flush calls.
        self.picture_in_gop_number += 1;
        match frame {
            None => {
                self.flushed = true;
                return Ok(());
            }
            Some(f) => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                let pic = self.input_pic_from_frame(f);
                self.load_input_picture(Some(pic));
            }
        }
        if let Some(data) = self.encode_next()? {
            let pkt = self.packet_for(&data);
            self.queue.push_back(pkt);
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        if !self.flushed {
            return Err(AVERROR_EAGAIN);
        }
        // Drain delayed pictures: FFmpeg calls the encode callback with a NULL
        // frame once per receive.
        loop {
            self.load_input_picture(None);
            match self.encode_next()? {
                Some(data) => return Ok(self.packet_for(&data)),
                None => return Err(AVERROR_EOF),
            }
        }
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

impl Mpeg12Encoder {
    fn packet_for(&self, data: &[u8]) -> AVPacket {
        let mut pkt = AVPacket::new(data);
        pkt.pts = self.new_pic.pts;
        pkt.dts = self.new_pic.pts;
        pkt.time_base = rustmpeg_util::AVRational::new(self.time_base.0, self.time_base.1);
        pkt
    }
}



