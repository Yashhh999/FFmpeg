//! IMC / IAC decoder — literal port of `libavcodec/imc.c` (release/9.1).
//!
//! IMC (Intel Music Coder) is a 256-point MDCT codec with 32 bands; upstream
//! forces mono. IAC (Indeo Audio Coder) shares the decoder and derives its
//! band tables from the sample rate at init.
//!
//! Bit-exactness notes:
//! - The inverse MDCT is the literal av_tx C path (`ff_tx_mdct_inv` +
//!   split-radix `fft*_ns`, the same code already used by the ATRAC9 port), so
//!   references must be produced with `ffmpeg -cpuflags 0`: the AVX2 codelets
//!   round differently.
//! - All float expressions keep C's evaluation order and mixed float/double
//!   promotions (`float * double` is computed in double, then rounded back on
//!   assignment).
//! - `log2f`/`exp2`/`powf`/`pow` come from the platform libm exactly as in C.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, AVRational,
};

const IMC_BLOCK_SIZE: usize = 64;
#[allow(dead_code)]
const IMC_FRAME_ID: i32 = 0x21;
const BANDS: usize = 32;
const COEFFS: usize = 256;
const IMC_VLC_BITS: i32 = 9;

// ---------------------------------------------------------------------------
// imcdata.h tables
// ---------------------------------------------------------------------------

mod imcdata {
    #![allow(clippy::unreadable_literal)]
    #![allow(non_upper_case_globals)]

    pub const band_tab: [u16; 33] = [
        0, 3, 6, 9, 12, 16, 20, 24, 29, 34, 40, 46, 53, 60, 68, 76, 84, 93, 102, 111, 121, 131,
        141, 151, 162, 173, 184, 195, 207, 219, 231, 243, 256,
    ];

    pub const CYCL_TAB: [i8; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26,
        27, 28, 29, 30, 31, 32, 32,
    ];

    pub const CYCL_TAB2: [i8; 32] = [
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 21, 22,
        23, 24, 25, 26, 27, 28, 29,
    ];

    pub const IMC_WEIGHTS1: [f32; 31] = [
        0.119595, 0.123124, 0.129192, 9.97377e-2, 8.1923e-2, 9.61153e-2, 8.77885e-2, 8.61174e-2,
        9.00882e-2, 9.91658e-2, 0.112991, 0.131126, 0.152886, 0.177292, 0.221782, 0.244917,
        0.267386, 0.306816, 0.323046, 0.33729, 0.366773, 0.392557, 0.398076, 0.403302, 0.42451,
        0.444777, 0.449188, 0.455445, 0.477853, 0.500669, 0.510395,
    ];

    pub const IMC_WEIGHTS2: [f32; 31] = [
        3.23466e-3, 3.49886e-3, 3.98413e-3, 1.98116e-3, 1.16465e-3, 1.79283e-3, 1.40372e-3,
        1.33274e-3, 1.50523e-3, 1.95064e-3, 2.77472e-3, 4.14725e-3, 6.2776e-3, 9.36401e-3,
        1.71397e-2, 2.24052e-2, 2.83971e-2, 4.11689e-2, 4.73165e-2, 5.31631e-2, 6.66614e-2,
        8.00824e-2, 8.31588e-2, 8.61397e-2, 9.89229e-2, 0.112197, 0.115227, 0.119613, 0.136174,
        0.15445, 0.162685,
    ];

    pub const IMC_QUANTIZER1: [[f32; 8]; 4] = [
        [
            8.4431201e-1,
            4.7358301e-1,
            1.448354,
            2.7073899e-1,
            7.4449003e-1,
            1.241991,
            1.845484,
            0.0,
        ],
        [
            8.6876702e-1,
            4.7659001e-1,
            1.478224,
            2.5672799e-1,
            7.55777e-1,
            1.3229851,
            2.03438,
            0.0,
        ],
        [
            7.5891501e-1,
            6.2272799e-1,
            1.271322,
            3.47904e-1,
            7.5317699e-1,
            1.150767,
            1.628476,
            0.0,
        ],
        [
            7.65257e-1,
            6.44647e-1,
            1.263824,
            3.4548101e-1,
            7.6384902e-1,
            1.214466,
            1.7638789,
            0.0,
        ],
    ];

    pub const IMC_QUANTIZER2: [[f32; 56]; 2] = [
        [
            1.39236e-1,
            3.50548e-1,
            5.9547901e-1,
            8.5772401e-1,
            1.121545,
            1.3882281,
            1.695882,
            2.1270809,
            7.2221003e-2,
            1.85177e-1,
            2.9521701e-1,
            4.12568e-1,
            5.4068601e-1,
            6.7679501e-1,
            8.1196898e-1,
            9.4765198e-1,
            1.0779999,
            1.203415,
            1.337265,
            1.481871,
            1.639982,
            1.814766,
            2.0701399,
            2.449862,
            3.7533998e-2,
            1.02722e-1,
            1.6021401e-1,
            2.16043e-1,
            2.7231601e-1,
            3.3025399e-1,
            3.9022601e-1,
            4.52849e-1,
            5.1794899e-1,
            5.8529502e-1,
            6.53956e-1,
            7.2312802e-1,
            7.9150802e-1,
            8.5891002e-1,
            9.28141e-1,
            9.9706203e-1,
            1.062153,
            1.12564,
            1.189834,
            1.256122,
            1.324469,
            1.3955311,
            1.468906,
            1.545084,
            1.6264729,
            1.711524,
            1.802705,
            1.91023,
            2.0533991,
            2.22333,
            2.4830019,
            3.253329,
        ],
        [
            1.11654e-1,
            3.54469e-1,
            6.4232099e-1,
            9.6128798e-1,
            1.295053,
            1.61777,
            1.989839,
            2.51107,
            5.7721999e-2,
            1.69879e-1,
            2.97589e-1,
            4.3858799e-1,
            5.9039903e-1,
            7.4934798e-1,
            9.1628098e-1,
            1.087297,
            1.262751,
            1.4288321,
            1.6040879,
            1.79067,
            2.000668,
            2.2394669,
            2.649332,
            5.2760072,
            2.9722e-2,
            8.7316997e-2,
            1.4445201e-1,
            2.04247e-1,
            2.6879501e-1,
            3.3716801e-1,
            4.08811e-1,
            4.8306999e-1,
            5.6049401e-1,
            6.3955498e-1,
            7.2044599e-1,
            8.0427998e-1,
            8.8933599e-1,
            9.7537601e-1,
            1.062461,
            1.1510431,
            1.240236,
            1.326715,
            1.412513,
            1.500502,
            1.591749,
            1.686413,
            1.785239,
            1.891233,
            2.0051291,
            2.127681,
            2.2709141,
            2.475826,
            2.7219379,
            3.101985,
            4.686213,
            6.2287788,
        ],
    ];

    pub const XTAB: [f32; 14] = [
        7.6, 3.6, 4.4, 3.7, 6.1, 5.1, 2.3, 1.6, 6.2, 1.5, 1.8, 1.2, 0.0, 0.0,
    ];

    /// `imc_exp_tab` (`imc_exp_tab2 = imc_exp_tab + 8` at use sites).
    pub const IMC_EXP_TAB: [f32; 32] = [
        1.778280e-4,
        3.162278e-4,
        5.623413e-4,
        1.000000e-3,
        1.778280e-3,
        3.162278e-3,
        5.623413e-3,
        1.000000e-2,
        1.778280e-2,
        3.162278e-2,
        5.623413e-2,
        1.000000e-1,
        1.778280e-1,
        3.162278e-1,
        5.623413e-1,
        1.000000e00,
        1.778280e00,
        3.162278e00,
        5.623413e00,
        1.000000e01,
        1.778280e01,
        3.162278e01,
        5.623413e01,
        1.000000e02,
        1.778280e02,
        3.162278e02,
        5.623413e02,
        1.000000e03,
        1.778280e03,
        3.162278e03,
        5.623413e03,
        1.000000e04,
    ];

    pub const IMC_CB_SELECT: [[u8; 32]; 4] = [
        [
            1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
            2, 2, 2,
        ],
        [
            0, 2, 0, 3, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1,
        ],
        [
            1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 2,
            2, 2, 2,
        ],
        [
            0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0,
        ],
    ];

    pub const IMC_HUFFMAN_SIZES: [u8; 4] = [17, 17, 18, 18];

    pub const IMC_HUFFMAN_LENS: [[[u8; 18]; 4]; 4] = [
        [
            [1, 2, 5, 6, 11, 12, 15, 16, 16, 14, 13, 10, 9, 8, 7, 4, 3, 0],
            [2, 3, 3, 4, 4, 4, 6, 6, 7, 7, 7, 8, 9, 10, 11, 11, 2, 0],
            [1, 4, 4, 7, 9, 10, 12, 15, 15, 14, 13, 11, 8, 6, 5, 4, 2, 0],
            [2, 2, 4, 8, 9, 14, 15, 15, 13, 12, 11, 10, 7, 6, 5, 3, 2, 0],
        ],
        [
            [2, 2, 3, 4, 7, 7, 10, 11, 12, 14, 14, 13, 9, 8, 7, 5, 2, 0],
            [2, 3, 14, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 0],
            [2, 3, 3, 4, 4, 5, 7, 9, 11, 12, 13, 13, 10, 8, 6, 4, 2, 0],
            [2, 3, 3, 4, 4, 5, 7, 9, 11, 12, 13, 13, 10, 8, 6, 4, 2, 0],
        ],
        [
            [
                3, 5, 8, 9, 12, 15, 17, 17, 16, 14, 13, 11, 10, 7, 6, 4, 2, 1,
            ],
            [4, 7, 8, 10, 11, 12, 15, 16, 16, 14, 13, 9, 6, 5, 3, 2, 2, 2],
            [
                4, 5, 6, 7, 12, 13, 17, 17, 16, 15, 14, 11, 10, 9, 8, 3, 2, 1,
            ],
            [2, 5, 7, 8, 14, 15, 16, 16, 13, 12, 11, 10, 9, 6, 4, 3, 2, 2],
        ],
        [
            [2, 4, 7, 9, 10, 12, 13, 15, 16, 16, 14, 11, 8, 6, 5, 3, 2, 2],
            [3, 5, 5, 7, 10, 11, 11, 9, 8, 6, 5, 4, 4, 3, 3, 3, 3, 3],
            [5, 8, 9, 9, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2],
            [2, 3, 5, 7, 8, 11, 12, 13, 15, 15, 14, 10, 9, 6, 4, 3, 3, 2],
        ],
    ];

    pub const IMC_HUFFMAN_SYMS: [[[u8; 18]; 4]; 4] = [
        [
            [7, 8, 5, 10, 3, 13, 1, 0, 15, 14, 2, 12, 11, 4, 16, 9, 6, 0],
            [8, 9, 6, 10, 5, 4, 11, 3, 16, 12, 2, 1, 13, 0, 14, 15, 7, 0],
            [8, 6, 9, 11, 12, 13, 14, 1, 0, 2, 15, 3, 4, 5, 10, 16, 7, 0],
            [8, 6, 5, 3, 12, 16, 15, 14, 0, 13, 1, 2, 11, 4, 10, 9, 7, 0],
        ],
        [
            [8, 7, 9, 5, 16, 4, 2, 13, 1, 15, 0, 14, 12, 3, 11, 10, 6, 0],
            [8, 16, 0, 15, 1, 14, 2, 13, 12, 3, 11, 4, 10, 5, 6, 9, 7, 0],
            [8, 6, 9, 10, 16, 4, 3, 13, 14, 1, 0, 15, 2, 12, 11, 5, 7, 0],
            [8, 6, 9, 10, 16, 4, 3, 13, 14, 1, 0, 15, 2, 12, 11, 5, 7, 0],
        ],
        [
            [6, 5, 4, 11, 2, 14, 15, 17, 0, 1, 13, 12, 3, 10, 16, 9, 8, 7],
            [5, 11, 3, 12, 2, 13, 0, 17, 15, 14, 1, 16, 4, 10, 9, 6, 7, 8],
            [16, 9, 5, 10, 1, 12, 15, 17, 14, 13, 0, 2, 11, 3, 4, 6, 8, 7],
            [8, 5, 4, 12, 1, 15, 0, 17, 14, 2, 13, 16, 3, 11, 10, 9, 6, 7],
        ],
        [
            [7, 9, 4, 11, 2, 12, 0, 14, 17, 15, 13, 1, 3, 10, 5, 16, 8, 6],
            [8, 17, 15, 5, 2, 1, 0, 3, 4, 16, 6, 7, 14, 13, 9, 10, 12, 11],
            [4, 16, 0, 1, 2, 3, 17, 15, 14, 13, 11, 5, 12, 10, 9, 7, 6, 8],
            [7, 9, 4, 11, 3, 13, 1, 0, 15, 17, 14, 2, 12, 16, 10, 6, 5, 8],
        ],
    ];
}

use imcdata::*;

// ---------------------------------------------------------------------------
// Small float helpers (libavutil/common.h, libavutil/float_dsp.c)
// ---------------------------------------------------------------------------

#[inline]
fn ffmaxf(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline]
fn ffminf(a: f32, b: f32) -> f32 {
    if a > b { b } else { a }
}

/// `av_clipf`.
#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffminf(ffmaxf(a, amin), amax)
}

/// `ff_vector_fmul_window_c` (libavutil/float_dsp.c). The C version advances
/// `dst`, `win` and `src0` by `len`:
/// `dst[i] = src0[i]*win[2*len-1-i] - src1[len-1-i]*win[i]`,
/// `dst[2*len-1-i] = src0[i]*win[i] + src1[len-1-i]*win[2*len-1-i]`.
fn vector_fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32], len: usize) {
    for i in 0..len {
        let j = len - 1 - i;
        let s0 = src0[i];
        let s1 = src1[j];
        let wi = win[i];
        let wj = win[2 * len - 1 - i];
        dst[i] = s0 * wj - s1 * wi;
        dst[2 * len - 1 - i] = s0 * wi + s1 * wj;
    }
}

/// `ff_butterflies_float_c`.
fn butterflies_float(v1: &mut [f32], v2: &mut [f32], len: usize) {
    for i in 0..len {
        let a = v1[i];
        let b = v2[i];
        v1[i] = a + b;
        v2[i] = a - b;
    }
}

/// `ff_sine_window_init` (sinf) for the 256-point IMC window.
fn sine_window_init(window: &mut [f32; COEFFS]) {
    let n = COEFFS;
    for i in 0..n {
        // C: sinf((i + 0.5) * (M_PI / (2.0 * n))) -- the argument is computed
        // in double and converted to float for sinf.
        let arg = ((i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64))) as f32;
        window[i] = arg.sin();
    }
}

// ---------------------------------------------------------------------------
// av_tx inverse MDCT (portable C path): ff_tx_mdct_inv + split-radix fft*_ns
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f32,
    im: f32,
}

/// `CMUL(dre, dim, are, aim, bre, bim)`.
#[inline]
fn cmul(are: f32, aim: f32, bre: f32, bim: f32) -> (f32, f32) {
    (are * bre - aim * bim, are * bim + aim * bre)
}

/// `BF(x, y, a, b)` returns `(x, y) = (a - b, a + b)`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

fn fft2_ns(b: &mut [Cpx]) {
    let (tre, d0re) = bf(b[0].re, b[1].re);
    let (tim, d0im) = bf(b[0].im, b[1].im);
    b[0].re = d0re;
    b[0].im = d0im;
    b[1] = Cpx { re: tre, im: tim };
}

fn fft4_ns(b: &mut [Cpx]) {
    let (t3, t1) = bf(b[0].re, b[1].re);
    let (t8, t6) = bf(b[3].re, b[2].re);
    let (d2re, d0re) = bf(t1, t6);
    let (t4, t2) = bf(b[0].im, b[1].im);
    let (t7, t5) = bf(b[2].im, b[3].im);
    let (d3im, d1im) = bf(t4, t8);
    let (d3re, d1re) = bf(t3, t7);
    let (d2im, d0im) = bf(t2, t5);
    b[2].re = d2re;
    b[0].re = d0re;
    b[3].im = d3im;
    b[1].im = d1im;
    b[3].re = d3re;
    b[1].re = d1re;
    b[2].im = d2im;
    b[0].im = d0im;
}

/// `BUTTERFLIES(a0, a1, a2, a3)` from tx_template.c.
#[allow(clippy::too_many_arguments)]
fn butterflies(
    z: &mut [Cpx],
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    t1: f32,
    t2: f32,
    t5_in: f32,
    t6_in: f32,
) {
    let r0 = z[a0].re;
    let i0 = z[a0].im;
    let r1 = z[a1].re;
    let i1 = z[a1].im;
    let (t3, t5) = bf(t5_in, t1);
    let (a2re, a0re) = bf(r0, t5);
    let (a3im, a1im) = bf(i1, t3);
    let (t4, t6) = bf(t2, t6_in);
    let (a3re, a1re) = bf(r1, t4);
    let (a2im, a0im) = bf(i0, t6);
    z[a2].re = a2re;
    z[a0].re = a0re;
    z[a3].im = a3im;
    z[a1].im = a1im;
    z[a3].re = a3re;
    z[a1].re = a1re;
    z[a2].im = a2im;
    z[a0].im = a0im;
}

/// `TRANSFORM(a0, a1, a2, a3, wre, wim)`.
#[allow(clippy::too_many_arguments)]
fn transform(z: &mut [Cpx], a0: usize, a1: usize, a2: usize, a3: usize, wre: f32, wim: f32) {
    let (t1, t2) = cmul(z[a2].re, z[a2].im, wre, -wim);
    let (t5, t6) = cmul(z[a3].re, z[a3].im, wre, wim);
    butterflies(z, a0, a1, a2, a3, t1, t2, t5, t6);
}

fn fft8_ns(b: &mut [Cpx], tab8: &[f32]) {
    fft4_ns(&mut b[0..4]);
    let (t1, d5re) = bf(b[4].re, -b[5].re);
    let (t2, d5im) = bf(b[4].im, -b[5].im);
    let (t5, d7re) = bf(b[6].re, -b[7].re);
    let (t6, d7im) = bf(b[6].im, -b[7].im);
    b[5].re = d5re;
    b[5].im = d5im;
    b[7].re = d7re;
    b[7].im = d7im;
    butterflies(b, 0, 2, 4, 6, t1, t2, t5, t6);
    transform(b, 1, 3, 5, 7, tab8[1], tab8[1]);
}

fn fft16_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let cos = &tabs[4];
    let (c1, c2, c3) = (cos[1], cos[2], cos[3]);
    fft8_ns(&mut b[0..8], &tabs[3]);
    fft4_ns(&mut b[8..12]);
    fft4_ns(&mut b[12..16]);
    let t1 = b[8].re;
    let t2 = b[8].im;
    let t5 = b[12].re;
    let t6 = b[12].im;
    butterflies(b, 0, 4, 8, 12, t1, t2, t5, t6);
    transform(b, 2, 6, 10, 14, c2, c2);
    transform(b, 1, 5, 9, 13, c1, c3);
    transform(b, 3, 7, 11, 15, c3, c1);
}

/// `ff_tx_fft_sr_combine`.
fn sr_combine(z: &mut [Cpx], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut base = 0usize;
    let mut cbase = 0usize;
    let mut k = 0usize;
    while k < len {
        let w = o1 - 7 - 2 * k;
        transform(
            z,
            base,
            o1 + base,
            o2 + base,
            o3 + base,
            cos[cbase],
            cos[w + 7],
        );
        transform(
            z,
            base + 2,
            o1 + base + 2,
            o2 + base + 2,
            o3 + base + 2,
            cos[cbase + 2],
            cos[w + 5],
        );
        transform(
            z,
            base + 4,
            o1 + base + 4,
            o2 + base + 4,
            o3 + base + 4,
            cos[cbase + 4],
            cos[w + 3],
        );
        transform(
            z,
            base + 6,
            o1 + base + 6,
            o2 + base + 6,
            o3 + base + 6,
            cos[cbase + 6],
            cos[w + 1],
        );

        transform(
            z,
            base + 1,
            o1 + base + 1,
            o2 + base + 1,
            o3 + base + 1,
            cos[cbase + 1],
            cos[w + 6],
        );
        transform(
            z,
            base + 3,
            o1 + base + 3,
            o2 + base + 3,
            o3 + base + 3,
            cos[cbase + 3],
            cos[w + 4],
        );
        transform(
            z,
            base + 5,
            o1 + base + 5,
            o2 + base + 5,
            o3 + base + 5,
            cos[cbase + 5],
            cos[w + 2],
        );
        transform(
            z,
            base + 7,
            o1 + base + 7,
            o2 + base + 7,
            o3 + base + 7,
            cos[cbase + 7],
            cos[w],
        );

        base += 8;
        cbase += 8;
        k += 4;
    }
}

/// `ff_tx_fft##_ns` for any power-of-two length (split radix).
fn fft_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let n = b.len();
    match n {
        2 => fft2_ns(b),
        4 => fft4_ns(b),
        8 => fft8_ns(b, &tabs[3]),
        16 => fft16_ns(b, tabs),
        _ => {
            let n2 = n / 2;
            let n4 = n / 4;
            fft_ns(&mut b[..n2], tabs);
            fft_ns(&mut b[2 * n4..3 * n4], tabs);
            fft_ns(&mut b[3 * n4..4 * n4], tabs);
            let log = n.trailing_zeros() as usize;
            sr_combine(b, &tabs[log], n4 >> 1);
        }
    }
}

/// `split_radix_permutation` (libavutil/tx.c).
fn split_radix_permutation(i: i32, len: i32, inv: i32) -> i32 {
    let mut len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    len >>= 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
}

/// Inverse MDCT exactly as `av_tx_init(AV_TX_FLOAT_MDCT, inv=1, n, scale)`
/// + `ff_tx_mdct_inv` on the portable C path.
struct Imdct {
    n: usize,
    /// `s->map`, already doubled for the inverse transform.
    map: Vec<usize>,
    exp: Vec<Cpx>,
    /// Twiddle cosine tables indexed by log2(FFT length).
    tabs: Vec<Vec<f32>>,
    scratch: Vec<Cpx>,
}

impl Imdct {
    fn new(n: usize, scale_d: f64) -> Self {
        let fft_len = n >> 1;
        let inv = 1i32;
        let map: Vec<usize> = (0..fft_len)
            .map(|i| {
                let p = split_radix_permutation(i as i32, fft_len as i32, inv);
                ((-p) & (fft_len as i32 - 1)) as usize
            })
            .collect();

        // ff_tx_tab_<len>[i] = cos(i * 2*M_PI/len) as TXSample, i < len/4,
        // with a trailing zero.
        let max_log = fft_len.trailing_zeros() as usize;
        let mut tabs: Vec<Vec<f32>> = vec![Vec::new(); max_log + 1];
        for log in 3..=max_log {
            let len = 1usize << log;
            let freq = 2.0 * std::f64::consts::PI / len as f64;
            let mut t: Vec<f32> = (0..len / 4)
                .map(|i| (i as f64 * freq).cos() as f32)
                .collect();
            t.push(0.0);
            tabs[log] = t;
        }

        // ff_tx_mdct_gen_exp (scale > 0).
        let len4 = n >> 1;
        let theta = 1.0 / 8.0;
        let scale = scale_d.abs().sqrt();
        let mut exp = vec![Cpx::default(); 2 * len4];
        for i in 0..len4 {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + theta) / len4 as f64;
            exp[len4 + i] = Cpx {
                re: (alpha.cos() * scale) as f32,
                im: (alpha.sin() * scale) as f32,
            };
        }
        for i in 0..len4 {
            exp[i] = exp[len4 + map[i]];
        }

        let map = map.iter().map(|&k| k << 1).collect();

        Imdct {
            n,
            map,
            exp,
            tabs,
            scratch: vec![Cpx::default(); fft_len],
        }
    }

    /// `ff_tx_mdct_inv`: `src` is `n` coefficients, `dst` is `n` samples.
    fn imdct(&mut self, dst: &mut [f32], src: &[f32]) {
        let len2 = self.n >> 1;
        let len4 = self.n >> 2;
        let z = &mut self.scratch;
        for i in 0..len2 {
            let k = self.map[i];
            let tmp = Cpx {
                re: src[len2 * 2 - 1 - k],
                im: src[k],
            };
            let (re, im) = cmul(tmp.re, tmp.im, self.exp[i].re, self.exp[i].im);
            z[i] = Cpx { re, im };
        }

        fft_ns(z, &self.tabs);

        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let src1 = Cpx {
                re: z[i1].im,
                im: z[i1].re,
            };
            let src0 = Cpx {
                re: z[i0].im,
                im: z[i0].re,
            };
            let (re, im) = cmul(
                src1.re,
                src1.im,
                self.exp[len2 + i1].im,
                self.exp[len2 + i1].re,
            );
            z[i1].re = re;
            z[i0].im = im;
            let (re, im) = cmul(
                src0.re,
                src0.im,
                self.exp[len2 + i0].im,
                self.exp[len2 + i0].re,
            );
            z[i0].re = re;
            z[i1].im = im;
        }

        for i in 0..len2 {
            dst[2 * i] = z[i].re;
            dst[2 * i + 1] = z[i].im;
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

/// `IMCChannel`.
#[derive(Clone)]
struct ImcChannel {
    old_floor: [f32; BANDS],
    flcoeffs1: [f32; BANDS],
    flcoeffs2: [f32; BANDS],
    flcoeffs3: [f32; BANDS],
    flcoeffs4: [f32; BANDS],
    flcoeffs5: [f32; BANDS],
    flcoeffs6: [f32; BANDS],
    cw_decoded: [f32; COEFFS],

    band_width_t: [i32; BANDS], // codewords per band
    bits_band_t: [i32; BANDS],  // how many bits per codeword in band
    cw_length_t: [i32; COEFFS], // how many bits in each codeword
    levl_coeff_buf: [i32; BANDS],
    band_flags_buf: [i32; BANDS],  // flags for each band
    sum_len_arr: [i32; BANDS],     // bits for all coeffs in band
    skip_flag_raw: [i32; BANDS],   // skip flags are stored in raw form or not
    skip_flag_bits: [i32; BANDS],  // bits used to code skip flags
    skip_flag_count: [i32; BANDS], // skipped coefficients per band
    skip_flags: [i32; COEFFS],     // skip coefficient decoding or not
    codewords: [i32; COEFFS],      // raw codewords read from bitstream

    decoder_reset: i32,
    prev_win: [f32; 128],
}

impl Default for ImcChannel {
    fn default() -> Self {
        Self {
            old_floor: [0.0; BANDS],
            flcoeffs1: [0.0; BANDS],
            flcoeffs2: [0.0; BANDS],
            flcoeffs3: [0.0; BANDS],
            flcoeffs4: [0.0; BANDS],
            flcoeffs5: [0.0; BANDS],
            flcoeffs6: [0.0; BANDS],
            cw_decoded: [0.0; COEFFS],
            band_width_t: [0; BANDS],
            bits_band_t: [0; BANDS],
            cw_length_t: [0; COEFFS],
            levl_coeff_buf: [0; BANDS],
            band_flags_buf: [0; BANDS],
            sum_len_arr: [0; BANDS],
            skip_flag_raw: [0; BANDS],
            skip_flag_bits: [0; BANDS],
            skip_flag_count: [0; BANDS],
            skip_flags: [0; COEFFS],
            codewords: [0; COEFFS],
            decoder_reset: 0,
            prev_win: [0.0; 128],
        }
    }
}

/// `freq2bark`.
fn freq2bark(freq: f64) -> f64 {
    3.5 * ((freq / 7500.0) * (freq / 7500.0)).atan() + 13.0 * (freq * 0.00076).atan()
}

/// `ff_exp10`.
fn ff_exp10(x: f64) -> f64 {
    const M_LOG2_10: f64 = 3.32192809488736234787;
    (M_LOG2_10 * x).exp2()
}

/// `iac_generate_tabs`.
fn iac_generate_tabs(
    cycl_tab: &mut [i8; BANDS],
    cycl_tab2: &mut [i8; BANDS],
    weights1: &mut [f32; 31],
    weights2: &mut [f32; 31],
    sampling_rate: i32,
) {
    let mut freqmin = [0f64; 32];
    let mut freqmid = [0f64; 32];
    let mut freqmax = [0f64; 32];
    let scale = sampling_rate as f64 / (256.0 * 2.0 * 2.0);
    let nyquist_freq = sampling_rate as f64 * 0.5;
    let mut prev_bark = 0f64;

    for i in 0..32usize {
        let freq = (band_tab[i] + band_tab[i + 1] - 1) as f64 * scale;
        let bark = freq2bark(freq);

        if i > 0 {
            let tb = bark - prev_bark;
            weights1[i - 1] = ff_exp10(-1.0 * tb) as f32;
            weights2[i - 1] = ff_exp10(-2.7 * tb) as f32;
        }
        prev_bark = bark;

        freqmid[i] = freq;

        let mut tf = freq;
        while tf < nyquist_freq {
            tf += 0.5;
            let tb = freq2bark(tf);
            if tb > bark + 0.5 {
                break;
            }
        }
        freqmax[i] = tf;

        tf = freq;
        while tf > 0.0 {
            tf -= 0.5;
            let tb = freq2bark(tf);
            if tb <= bark - 0.5 {
                break;
            }
        }
        freqmin[i] = tf;
    }

    for i in 0..32usize {
        let freq = freqmax[i];
        let mut j = 31i32;
        while j > 0 && freq <= freqmid[j as usize] {
            j -= 1;
        }
        cycl_tab[i] = (j + 1) as i8;

        let freq = freqmin[i];
        let mut j = 0i32;
        while j < 32 && freq >= freqmid[j as usize] {
            j += 1;
        }
        cycl_tab2[i] = (j - 1) as i8;
    }
}

// ---------------------------------------------------------------------------
// Level coefficient decoding
// ---------------------------------------------------------------------------

/// `imc_read_level_coeffs_raw`.
fn imc_read_level_coeffs_raw(
    gb: &mut GetBitContext,
    levl_coeffs: &mut [i32; BANDS],
    coef0_pos: &mut i32,
) {
    *coef0_pos = gb.get_bits(5) as i32;
    levl_coeffs[0] = gb.get_bits(7) as i32;
    for i in 1..BANDS {
        levl_coeffs[i] = gb.get_bits(4) as i32;
    }
}

/// `imc_decode_level_coefficients`.
fn imc_decode_level_coefficients(chctx: &mut ImcChannel) {
    chctx.flcoeffs1[0] = (20000.0f64 / (chctx.levl_coeff_buf[0] as f64 * 0.18945).exp2()) as f32;
    chctx.flcoeffs2[0] = chctx.flcoeffs1[0].log2();
    let mut tmp = chctx.flcoeffs1[0];
    let mut tmp2 = chctx.flcoeffs2[0];

    for i in 1..BANDS {
        let mut level = chctx.levl_coeff_buf[i];
        if level == 16 {
            chctx.flcoeffs1[i] = 1.0;
            chctx.flcoeffs2[i] = 0.0;
        } else {
            if level < 17 {
                level -= 7;
            } else if level <= 24 {
                level -= 32;
            } else {
                level -= 16;
            }
            tmp *= IMC_EXP_TAB[(15 + level) as usize];
            tmp2 = (tmp2 as f64 + 0.83048 * level as f64) as f32;
            chctx.flcoeffs1[i] = tmp;
            chctx.flcoeffs2[i] = tmp2;
        }
    }
}

/// `imc_decode_level_coefficients2`.
fn imc_decode_level_coefficients2(chctx: &mut ImcChannel) {
    for i in 0..BANDS {
        chctx.flcoeffs1[i] = 0.0;
        if chctx.levl_coeff_buf[i] < 16 {
            chctx.flcoeffs1[i] =
                IMC_EXP_TAB[8 + chctx.levl_coeff_buf[i] as usize] * chctx.old_floor[i];
            chctx.flcoeffs2[i] =
                ((chctx.levl_coeff_buf[i] - 7) as f64 * 0.83048 + chctx.flcoeffs2[i] as f64) as f32;
        } else {
            chctx.flcoeffs1[i] = chctx.old_floor[i];
        }
    }
}

/// `imc_decode_level_coefficients_raw`.
fn imc_decode_level_coefficients_raw(chctx: &mut ImcChannel, coef0_pos: i32) {
    let pos = coef0_pos as usize;
    chctx.flcoeffs1[pos] =
        (20000.0f64 / 2.0f64.powf(chctx.levl_coeff_buf[0] as f64 * 0.18945)) as f32;
    chctx.flcoeffs2[pos] = chctx.flcoeffs1[pos].log2();
    let tmp = chctx.flcoeffs1[pos];
    let tmp2 = chctx.flcoeffs2[pos];

    let mut li = 1usize;
    for i in 0..BANDS {
        if i == pos {
            continue;
        }
        let level = chctx.levl_coeff_buf[li];
        li += 1;
        chctx.flcoeffs1[i] = tmp * 10.0f32.powf((-(level as f64) * 0.4375) as f32);
        chctx.flcoeffs2[i] = (tmp2 as f64 - 1.4533435415 * level as f64) as f32;
    }
}

/// `imc_calculate_coeffs`.
fn imc_calculate_coeffs(
    chctx: &mut ImcChannel,
    cycl_tab: &[i8; BANDS],
    cycl_tab2: &[i8; BANDS],
    weights1: &[f32; 31],
    weights2: &[f32; 31],
) {
    let mut work_t1 = [0f32; BANDS];
    let mut work_t2 = [0f32; BANDS];
    let mut work_t3 = [0f32; BANDS];
    let snr_limit = 1.0e-30f32;
    let mut accum = 0.0f32;

    for i in 0..BANDS {
        chctx.flcoeffs5[i] = 0.0;
        work_t2[i] = 0.0;
        if chctx.band_width_t[i] != 0 {
            work_t1[i] = chctx.flcoeffs1[i] * chctx.flcoeffs1[i];
            chctx.flcoeffs3[i] = 2.0 * chctx.flcoeffs2[i];
        } else {
            work_t1[i] = 0.0;
            chctx.flcoeffs3[i] = -30000.0;
        }
        work_t3[i] = ((chctx.band_width_t[i] as f32 * work_t1[i]) as f64 * 0.01) as f32;
        if work_t3[i] <= snr_limit {
            work_t3[i] = 0.0;
        }
    }

    for i in 0..BANDS {
        let mut cnt2 = i as i32;
        while cnt2 < cycl_tab[i] as i32 {
            chctx.flcoeffs5[cnt2 as usize] += work_t3[i];
            cnt2 += 1;
        }
        work_t2[(cnt2 - 1) as usize] += work_t3[i];
    }

    for i in 1..BANDS {
        accum = (work_t2[i - 1] + accum) * weights1[i - 1];
        chctx.flcoeffs5[i] += accum;
    }

    for w in work_t2.iter_mut() {
        *w = 0.0;
    }

    for i in 0..BANDS {
        let mut cnt2 = i as i32 - 1;
        while cnt2 > cycl_tab2[i] as i32 {
            chctx.flcoeffs5[cnt2 as usize] += work_t3[i];
            cnt2 -= 1;
        }
        work_t2[(cnt2 + 1) as usize] += work_t3[i];
    }

    accum = 0.0;

    for i in (0..BANDS - 1).rev() {
        accum = (work_t2[i + 1] + accum) * weights2[i];
        chctx.flcoeffs5[i] += accum;
    }
}

// ---------------------------------------------------------------------------
// Bit allocation
// ---------------------------------------------------------------------------

/// `bit_allocation`.
fn bit_allocation(
    chctx: &mut ImcChannel,
    stream_format_code: i32,
    freebits: i32,
    flag: i32,
) -> Result<(), i32> {
    let limit = -1.0e20f32;
    let mut highest = 0.0f32;
    let mut t1 = 0i32;
    let mut t2 = 1i32;
    let mut summa = 0.0f32;
    let mut iacc = 0i32;
    let mut summer = 0i32;
    let mut lowest: f32;
    let mut work_t = [0f32; 32];

    if freebits < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    for i in 0..BANDS {
        highest = ffmaxf(highest, chctx.flcoeffs1[i]);
    }

    for i in 0..BANDS - 1 {
        if chctx.flcoeffs5[i] <= 0.0 {
            return Err(AVERROR_INVALIDDATA);
        }
        chctx.flcoeffs4[i] = chctx.flcoeffs3[i] - chctx.flcoeffs5[i].log2();
    }
    chctx.flcoeffs4[BANDS - 1] = limit;

    highest *= 0.25;

    for i in 0..BANDS {
        let mut indx: i32 = -1;
        if band_tab[i + 1] as i32 - band_tab[i] as i32 == chctx.band_width_t[i] {
            indx = 0;
        }
        if band_tab[i + 1] as i32 - band_tab[i] as i32 > chctx.band_width_t[i] {
            indx = 1;
        }
        if (band_tab[i + 1] as i32 - band_tab[i] as i32) / 2 >= chctx.band_width_t[i] {
            indx = 2;
        }
        if indx == -1 {
            return Err(AVERROR_INVALIDDATA);
        }
        chctx.flcoeffs4[i] +=
            XTAB[(indx * 2 + (chctx.flcoeffs1[i] < highest) as i32) as usize * 2 + flag as usize];
    }

    if stream_format_code & 0x2 != 0 {
        chctx.flcoeffs4[0] = limit;
        chctx.flcoeffs4[1] = limit;
        chctx.flcoeffs4[2] = limit;
        chctx.flcoeffs4[3] = limit;
    }

    let start = if stream_format_code & 0x2 != 0 { 4 } else { 0 };
    for i in start..BANDS - 1 {
        iacc += chctx.band_width_t[i];
        summa += chctx.band_width_t[i] as f32 * chctx.flcoeffs4[i];
    }

    if iacc == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    chctx.band_width_t[BANDS - 1] = 0;
    summa = ((summa as f64 * 0.5 - freebits as f64) / iacc as f64) as f32;

    for i in 0..BANDS / 2 {
        let rres = summer - freebits;
        if (-8..=8).contains(&rres) {
            break;
        }
        summer = 0;
        iacc = 0;

        for j in start..BANDS {
            let cwlen = av_clipf(
                (chctx.flcoeffs4[j] as f64 * 0.5 - summa as f64 + 0.5) as f32,
                0.0,
                6.0,
            ) as i32;
            chctx.bits_band_t[j] = cwlen;
            summer += chctx.band_width_t[j] * cwlen;
            if cwlen > 0 {
                iacc += chctx.band_width_t[j];
            }
        }

        let mut flg = t2;
        t2 = 1;
        if freebits < summer {
            t2 = -1;
        }
        if i == 0 {
            flg = t2;
        }
        if flg != t2 {
            t1 += 1;
        }
        summa = (summer - freebits) as f32 / ((t1 + 1) * iacc) as f32 + summa;
    }

    for i in start..BANDS {
        for j in band_tab[i] as usize..band_tab[i + 1] as usize {
            chctx.cw_length_t[j] = chctx.bits_band_t[i];
        }
    }

    if freebits > summer {
        for i in 0..BANDS {
            work_t[i] = if chctx.bits_band_t[i] == 6 {
                -1.0e20f32
            } else {
                (((chctx.bits_band_t[i] * -2) as f32 + chctx.flcoeffs4[i]) as f64 - 0.415) as f32
            };
        }

        highest = 0.0;

        loop {
            if (highest as f64) <= -1.0e20 {
                break;
            }

            let mut found_indx = 0usize;
            highest = -1.0e20f32;

            for i in 0..BANDS {
                if work_t[i] > highest {
                    highest = work_t[i];
                    found_indx = i;
                }
            }

            if (highest as f64) > -1.0e20 {
                work_t[found_indx] -= 2.0;
                chctx.bits_band_t[found_indx] += 1;
                if chctx.bits_band_t[found_indx] == 6 {
                    work_t[found_indx] = -1.0e20;
                }

                let mut j = band_tab[found_indx] as usize;
                while j < band_tab[found_indx + 1] as usize && freebits > summer {
                    chctx.cw_length_t[j] += 1;
                    summer += 1;
                    j += 1;
                }
            }
            if freebits <= summer {
                break;
            }
        }
    }
    if freebits < summer {
        for i in 0..BANDS {
            work_t[i] = if chctx.bits_band_t[i] != 0 {
                (((chctx.bits_band_t[i] * -2) as f32 + chctx.flcoeffs4[i]) as f64 + 1.585) as f32
            } else {
                1.0e20
            };
        }
        if stream_format_code & 0x2 != 0 {
            work_t[0] = 1.0e20;
            work_t[1] = 1.0e20;
            work_t[2] = 1.0e20;
            work_t[3] = 1.0e20;
        }
        while freebits < summer {
            lowest = 1.0e10;
            let mut low_indx = 0usize;
            for i in 0..BANDS {
                if work_t[i] < lowest {
                    lowest = work_t[i];
                    low_indx = i;
                }
            }
            work_t[low_indx] = lowest + 2.0;

            chctx.bits_band_t[low_indx] -= 1;
            if chctx.bits_band_t[low_indx] == 0 {
                work_t[low_indx] = 1.0e20;
            }

            let mut j = band_tab[low_indx] as usize;
            while j < band_tab[low_indx + 1] as usize && freebits < summer {
                if chctx.cw_length_t[j] > 0 {
                    chctx.cw_length_t[j] -= 1;
                    summer -= 1;
                }
                j += 1;
            }
        }
    }
    Ok(())
}

/// `imc_get_skip_coeff`.
fn imc_get_skip_coeff(gb: &mut GetBitContext, chctx: &mut ImcChannel) {
    chctx.skip_flag_bits = [0; BANDS];
    chctx.skip_flag_count = [0; BANDS];
    for i in 0..BANDS {
        if chctx.band_flags_buf[i] == 0 || chctx.band_width_t[i] == 0 {
            continue;
        }

        if chctx.skip_flag_raw[i] == 0 {
            chctx.skip_flag_bits[i] = band_tab[i + 1] as i32 - band_tab[i] as i32;

            for j in band_tab[i] as usize..band_tab[i + 1] as usize {
                chctx.skip_flags[j] = gb.get_bits1() as i32;
                if chctx.skip_flags[j] != 0 {
                    chctx.skip_flag_count[i] += 1;
                }
            }
        } else {
            let mut j = band_tab[i] as usize;
            while j < band_tab[i + 1] as usize - 1 {
                if gb.get_bits1() == 0 {
                    // 0
                    chctx.skip_flag_bits[i] += 1;
                    chctx.skip_flags[j] = 1;
                    chctx.skip_flags[j + 1] = 1;
                    chctx.skip_flag_count[i] += 2;
                } else if gb.get_bits1() != 0 {
                    // 11
                    chctx.skip_flag_bits[i] += 2;
                    chctx.skip_flags[j] = 0;
                    chctx.skip_flags[j + 1] = 1;
                    chctx.skip_flag_count[i] += 1;
                } else {
                    chctx.skip_flag_bits[i] += 3;
                    chctx.skip_flags[j + 1] = 0;
                    if gb.get_bits1() == 0 {
                        // 100
                        chctx.skip_flags[j] = 1;
                        chctx.skip_flag_count[i] += 1;
                    } else {
                        // 101
                        chctx.skip_flags[j] = 0;
                    }
                }
                j += 2;
            }

            if j < band_tab[i + 1] as usize {
                chctx.skip_flag_bits[i] += 1;
                chctx.skip_flags[j] = gb.get_bits1() as i32;
                if chctx.skip_flags[j] != 0 {
                    chctx.skip_flag_count[i] += 1;
                }
            }
        }
    }
}

/// `imc_adjust_bit_allocation`.
fn imc_adjust_bit_allocation(chctx: &mut ImcChannel, summer: i32) {
    let mut work_t = [0f32; 32];
    let mut corrected = 0i32;
    let mut highest = 0f32;

    for i in 0..BANDS {
        work_t[i] = if chctx.bits_band_t[i] == 6 {
            -1.0e20f32
        } else {
            (((chctx.bits_band_t[i] * -2) as f32 + chctx.flcoeffs4[i]) as f64 - 0.415) as f32
        };
    }

    while corrected < summer {
        if (highest as f64) <= -1.0e20 {
            break;
        }

        highest = -1.0e20f32;
        let mut found_indx = 0usize;

        for i in 0..BANDS {
            if work_t[i] > highest {
                highest = work_t[i];
                found_indx = i;
            }
        }

        if (highest as f64) > -1.0e20 {
            work_t[found_indx] -= 2.0;
            chctx.bits_band_t[found_indx] += 1;
            if chctx.bits_band_t[found_indx] == 6 {
                work_t[found_indx] = -1.0e20;
            }

            let mut j = band_tab[found_indx] as usize;
            while j < band_tab[found_indx + 1] as usize && corrected < summer {
                if chctx.skip_flags[j] == 0 && chctx.cw_length_t[j] < 6 {
                    chctx.cw_length_t[j] += 1;
                    corrected += 1;
                }
                j += 1;
            }
        }
    }
}

/// `imc_refine_bit_allocation`.
fn imc_refine_bit_allocation(gb: &mut GetBitContext, chctx: &mut ImcChannel, sqrt_tab: &[f32; 30]) {
    for i in 0..BANDS {
        chctx.sum_len_arr[i] = 0;
        chctx.skip_flag_raw[i] = 0;
        for j in band_tab[i] as usize..band_tab[i + 1] as usize {
            chctx.sum_len_arr[i] += chctx.cw_length_t[j];
        }
        if chctx.band_flags_buf[i] != 0
            && ((band_tab[i + 1] as f64 - band_tab[i] as f64) * 1.5) as i32 > chctx.sum_len_arr[i]
            && chctx.sum_len_arr[i] > 0
        {
            chctx.skip_flag_raw[i] = 1;
        }
    }

    imc_get_skip_coeff(gb, chctx);

    for i in 0..BANDS {
        chctx.flcoeffs6[i] = chctx.flcoeffs1[i];
        /* band has flag set and at least one coded coefficient */
        if chctx.band_flags_buf[i] != 0
            && (band_tab[i + 1] as i32 - band_tab[i] as i32) != chctx.skip_flag_count[i]
        {
            chctx.flcoeffs6[i] *= sqrt_tab[band_tab[i + 1] as usize - band_tab[i] as usize]
                / sqrt_tab[band_tab[i + 1] as usize
                    - band_tab[i] as usize
                    - chctx.skip_flag_count[i] as usize];
        }
    }

    /* calculate bits left, bits needed and adjust bit allocation */
    let mut summer = 0i32;

    for i in 0..BANDS {
        if chctx.band_flags_buf[i] != 0 {
            for j in band_tab[i] as usize..band_tab[i + 1] as usize {
                if chctx.skip_flags[j] != 0 {
                    summer += chctx.cw_length_t[j];
                    chctx.cw_length_t[j] = 0;
                }
            }
            summer -= chctx.skip_flag_bits[i];
        }
    }
    imc_adjust_bit_allocation(chctx, summer);
}

/// `imc_get_coeffs`.
fn imc_get_coeffs(gb: &mut GetBitContext, chctx: &mut ImcChannel) {
    for i in 0..BANDS {
        if chctx.sum_len_arr[i] == 0 {
            continue;
        }
        if chctx.band_flags_buf[i] != 0 || chctx.band_width_t[i] != 0 {
            for j in band_tab[i] as usize..band_tab[i + 1] as usize {
                let cw_len = chctx.cw_length_t[j];
                let mut cw = 0i32;

                if cw_len != 0 && (chctx.band_flags_buf[i] == 0 || chctx.skip_flags[j] == 0) {
                    if gb.get_bits_count() + cw_len > 512 {
                        // upstream logs a warning; codeword stays 0
                    } else {
                        cw = gb.get_bits(cw_len) as i32;
                    }
                }

                chctx.codewords[j] = cw;
            }
        }
    }
}

/// `inverse_quant_coeff`.
fn inverse_quant_coeff(chctx: &mut ImcChannel, stream_format_code: i32) -> Result<(), i32> {
    for i in 0..BANDS {
        for j in band_tab[i] as usize..band_tab[i + 1] as usize {
            chctx.cw_decoded[j] = 0.0;
            let cw_len = chctx.cw_length_t[j];

            if cw_len <= 0 || chctx.skip_flags[j] != 0 {
                continue;
            }

            let max_size = 1i32 << cw_len;
            let middle_value = max_size >> 1;

            if chctx.codewords[j] >= max_size || chctx.codewords[j] < 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            if cw_len >= 4 {
                let quantizer = &IMC_QUANTIZER2[((stream_format_code & 2) >> 1) as usize];
                if chctx.codewords[j] >= middle_value {
                    chctx.cw_decoded[j] =
                        quantizer[(chctx.codewords[j] - 8) as usize] * chctx.flcoeffs6[i];
                } else {
                    chctx.cw_decoded[j] = -quantizer
                        [(max_size - chctx.codewords[j] - 8 - 1) as usize]
                        * chctx.flcoeffs6[i];
                }
            } else {
                let quantizer = &IMC_QUANTIZER1
                    [(((stream_format_code & 2) >> 1) | (chctx.band_flags_buf[i] << 1)) as usize];
                if chctx.codewords[j] >= middle_value {
                    chctx.cw_decoded[j] =
                        quantizer[(chctx.codewords[j] - 1) as usize] * chctx.flcoeffs6[i];
                } else {
                    chctx.cw_decoded[j] = -quantizer[(max_size - 2 - chctx.codewords[j]) as usize]
                        * chctx.flcoeffs6[i];
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Main decoder
// ---------------------------------------------------------------------------

/// IMC / IAC decoder (`ff_imc_decoder` / `ff_iac_decoder`).
pub struct ImcDecoder {
    chctx: [ImcChannel; 2],
    /// MDCT sine window, normalized with sqrt(2).
    mdct_sine_window: [f32; COEFFS],
    sqrt_tab: [f32; 30],
    huffman_vlc: Vec<Vec<VlcTable>>,
    cycl_tab: [i8; BANDS],
    cycl_tab2: [i8; BANDS],
    weights1: [f32; 31],
    weights2: [f32; 31],
    mdct: Imdct,
    out_samples: [[f32; COEFFS]; 2],
    coef0_pos: i32,
    codec_id: i32,
    channels: usize,
    sample_rate: i32,
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl ImcDecoder {
    /// Create a decoder for `AV_CODEC_ID_IMC` or `AV_CODEC_ID_IAC`.
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            chctx: [ImcChannel::default(), ImcChannel::default()],
            mdct_sine_window: [0.0; COEFFS],
            sqrt_tab: [0.0; 30],
            huffman_vlc: Vec::new(),
            cycl_tab: imcdata::CYCL_TAB,
            cycl_tab2: imcdata::CYCL_TAB2,
            weights1: imcdata::IMC_WEIGHTS1,
            weights2: imcdata::IMC_WEIGHTS2,
            mdct: Imdct::new(COEFFS, 1.0 / 16384.0),
            out_samples: [[0.0; COEFFS]; 2],
            coef0_pos: 0,
            codec_id,
            channels: 1,
            sample_rate: 44100,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `imc_init_static`: build the 16 Huffman VLC tables.
    fn init_huffman(&mut self) -> Result<(), i32> {
        self.huffman_vlc.clear();
        for i in 0..4usize {
            let mut row = Vec::with_capacity(4);
            let size = IMC_HUFFMAN_SIZES[i] as usize;
            for j in 0..4usize {
                let lens: Vec<i8> = IMC_HUFFMAN_LENS[i][j][..size]
                    .iter()
                    .map(|&x| x as i8)
                    .collect();
                let syms: Vec<i32> = IMC_HUFFMAN_SYMS[i][j][..size]
                    .iter()
                    .map(|&x| x as i32)
                    .collect();
                row.push(VlcTable::init_from_lengths(
                    IMC_VLC_BITS,
                    &lens,
                    Some(&syms),
                    0,
                )?);
            }
            self.huffman_vlc.push(row);
        }
        Ok(())
    }

    /// `imc_decode_init`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.sample_rate <= 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        if self.codec_id == AV_CODEC_ID_IAC && par.sample_rate > 96000 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        self.chctx = [ImcChannel::default(), ImcChannel::default()];
        if self.codec_id == AV_CODEC_ID_IMC {
            self.channels = 1;
        } else {
            self.channels = par.ch_layout.nb_channels.max(1) as usize;
            if self.channels > 2 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
        }
        self.sample_rate = par.sample_rate;

        for j in 0..self.channels {
            self.chctx[j].decoder_reset = 1;
            for i in 0..BANDS {
                self.chctx[j].old_floor[i] = 1.0;
            }
        }

        /* Build mdct window, a simple sine window normalized with sqrt(2) */
        sine_window_init(&mut self.mdct_sine_window);
        for i in 0..COEFFS {
            self.mdct_sine_window[i] = (self.mdct_sine_window[i] as f64 * 2.0f64.sqrt()) as f32;
        }

        /* Generate a square root table */
        for i in 0..30 {
            self.sqrt_tab[i] = (i as f64).sqrt() as f32;
        }

        if self.codec_id == AV_CODEC_ID_IAC {
            iac_generate_tabs(
                &mut self.cycl_tab,
                &mut self.cycl_tab2,
                &mut self.weights1,
                &mut self.weights2,
                par.sample_rate,
            );
        }

        self.init_huffman()?;
        Ok(())
    }

    /// `imc_decode_block`.
    fn imc_decode_block(&mut self, ch: usize, gb: &mut GetBitContext) -> Result<(), i32> {
        let mut chctx = self.chctx[ch].clone();

        /* Check the frame header */
        let imc_hdr = gb.get_bits(9) as i32;
        if imc_hdr & 0x18 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stream_format_code = gb.get_bits(3) as i32;

        if stream_format_code & 0x04 != 0 {
            chctx.decoder_reset = 1;
        }

        if chctx.decoder_reset != 0 {
            for i in 0..BANDS {
                chctx.old_floor[i] = 1.0;
            }
            for i in 0..COEFFS {
                chctx.cw_decoded[i] = 0.0;
            }
            chctx.decoder_reset = 0;
        }

        let flag = gb.get_bits1() as i32;
        if stream_format_code & 0x1 != 0 {
            imc_read_level_coeffs_raw(gb, &mut chctx.levl_coeff_buf, &mut self.coef0_pos);
        } else {
            let s = (stream_format_code >> 1) as usize;
            let start = if stream_format_code & 4 != 0 { 1 } else { 0 };
            imc_read_level_coeffs_at(gb, s, &self.huffman_vlc, &mut chctx.levl_coeff_buf, start);
        }

        if stream_format_code & 0x1 != 0 {
            imc_decode_level_coefficients_raw(&mut chctx, self.coef0_pos);
        } else if stream_format_code & 0x4 != 0 {
            imc_decode_level_coefficients(&mut chctx);
        } else {
            imc_decode_level_coefficients2(&mut chctx);
        }

        for i in 0..BANDS {
            if chctx.flcoeffs1[i] > i32::MAX as f32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        chctx.old_floor.copy_from_slice(&chctx.flcoeffs1);

        if stream_format_code & 0x1 != 0 {
            for i in 0..BANDS {
                chctx.band_width_t[i] = band_tab[i + 1] as i32 - band_tab[i] as i32;
                chctx.band_flags_buf[i] = 0;
                chctx.flcoeffs3[i] = chctx.flcoeffs2[i] * 2.0;
                chctx.flcoeffs5[i] = 1.0;
            }
        } else {
            for i in 0..BANDS {
                if chctx.levl_coeff_buf[i] == 16 {
                    chctx.band_width_t[i] = 0;
                } else {
                    chctx.band_width_t[i] = band_tab[i + 1] as i32 - band_tab[i] as i32;
                }
            }

            chctx.band_flags_buf = [0; BANDS];
            for i in 0..BANDS - 1 {
                if chctx.band_width_t[i] != 0 {
                    chctx.band_flags_buf[i] = gb.get_bits1() as i32;
                }
            }

            imc_calculate_coeffs(
                &mut chctx,
                &self.cycl_tab,
                &self.cycl_tab2,
                &self.weights1,
                &self.weights2,
            );
        }

        let mut bitscount = 0i32;
        /* first 4 bands will be assigned 5 bits per coefficient */
        if stream_format_code & 0x2 != 0 {
            bitscount += 15;

            chctx.bits_band_t[0] = 5;
            chctx.cw_length_t[0] = 5;
            chctx.cw_length_t[1] = 5;
            chctx.cw_length_t[2] = 5;
            for i in 1..4usize {
                let bits = if stream_format_code & 0x1 != 0 {
                    5
                } else if chctx.levl_coeff_buf[i] == 16 {
                    0
                } else {
                    5
                };
                chctx.bits_band_t[i] = bits;
                for j in band_tab[i] as usize..band_tab[i + 1] as usize {
                    chctx.cw_length_t[j] = bits;
                    bitscount += bits;
                }
            }
        }
        if self.codec_id == AV_CODEC_ID_IAC {
            bitscount += (chctx.band_width_t[BANDS - 1] != 0) as i32;
            if stream_format_code & 0x2 == 0 {
                bitscount += 16;
            }
        }

        if let Err(e) = bit_allocation(
            &mut chctx,
            stream_format_code,
            512 - bitscount - gb.get_bits_count(),
            flag,
        ) {
            chctx.decoder_reset = 1;
            self.chctx[ch] = chctx;
            return Err(e);
        }

        if stream_format_code & 0x1 != 0 {
            for i in 0..BANDS {
                chctx.skip_flags[i] = 0;
            }
        } else {
            imc_refine_bit_allocation(gb, &mut chctx, &self.sqrt_tab);
        }

        for i in 0..BANDS {
            chctx.sum_len_arr[i] = 0;
            for j in band_tab[i] as usize..band_tab[i + 1] as usize {
                if chctx.skip_flags[j] == 0 {
                    chctx.sum_len_arr[i] += chctx.cw_length_t[j];
                }
            }
        }

        chctx.codewords = [0; COEFFS];

        imc_get_coeffs(gb, &mut chctx);

        if inverse_quant_coeff(&mut chctx, stream_format_code).is_err() {
            chctx.decoder_reset = 1;
            self.chctx[ch] = chctx;
            return Err(AVERROR_INVALIDDATA);
        }

        chctx.skip_flags = [0; COEFFS];

        let mut temp = [0f32; COEFFS];
        self.mdct.imdct(&mut temp, &chctx.cw_decoded);
        vector_fmul_window(
            &mut self.out_samples[ch],
            &chctx.prev_win,
            &temp,
            &self.mdct_sine_window,
            128,
        );
        chctx.prev_win.copy_from_slice(&temp[128..COEFFS]);

        self.chctx[ch] = chctx;
        Ok(())
    }

    /// `imc_decode_frame` for one 64-byte block per channel.
    fn decode_block(&mut self, data: &[u8]) -> Result<(), i32> {
        let channels = self.channels;
        if data.len() < IMC_BLOCK_SIZE * channels {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..channels {
            let src = &data[i * IMC_BLOCK_SIZE..(i + 1) * IMC_BLOCK_SIZE];
            // bswap16_buf(buf16, (const uint16_t *)buf, IMC_BLOCK_SIZE / 2)
            let mut buf16 = [0u8; IMC_BLOCK_SIZE];
            for k in 0..IMC_BLOCK_SIZE / 2 {
                buf16[2 * k] = src[2 * k + 1];
                buf16[2 * k + 1] = src[2 * k];
            }
            let mut gb = GetBitContext::init_get_bits(&buf16);
            self.imc_decode_block(i, &mut gb)?;
        }

        if channels == 2 {
            let (p0, p1) = self.out_samples.split_at_mut(1);
            butterflies_float(&mut p0[0], &mut p1[0], COEFFS);
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = COEFFS as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = if channels == 2 { 0x3 } else { 0x4 };
        for i in 0..channels {
            let bytes: Vec<u8> = self.out_samples[i]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

/// `imc_read_level_coeffs` with the `start` derived from
/// `stream_format_code & 4` (the literal function re-computes it internally;
/// split out so the bit order stays identical).
fn imc_read_level_coeffs_at(
    gb: &mut GetBitContext,
    s: usize,
    huffman_vlc: &[Vec<VlcTable>],
    levl_coeffs: &mut [i32; BANDS],
    start: usize,
) {
    let cb_sel = &IMC_CB_SELECT[s];
    let hufftab = &huffman_vlc[s];

    if start != 0 {
        levl_coeffs[0] = gb.get_bits(7) as i32;
    }
    for i in start..BANDS {
        levl_coeffs[i] = hufftab[cb_sel[i] as usize].get_vlc2(gb, 2);
        if levl_coeffs[i] == 17 {
            levl_coeffs[i] += gb.get_bits(4) as i32;
        }
    }
}

impl Decoder for ImcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = pkt.data();
                let block = IMC_BLOCK_SIZE * self.channels;
                let mut off = 0usize;
                while off + block <= data.len() {
                    self.decode_block(&data[off..off + block])?;
                    off += block;
                }
                // The C decode loop calls the decoder again with the remainder,
                // which is then shorter than one block -> AVERROR_INVALIDDATA.
                if off < data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                Ok(())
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
        self.chctx[0].decoder_reset = 1;
        self.chctx[1].decoder_reset = 1;
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_IAC {
            "iac"
        } else {
            "imc"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Literal `ff_tx_mdct_naive_inv` (tx_template.c): double accumulation.
    fn naive_imdct(n: usize, scale: f64, src: &[f32]) -> Vec<f32> {
        let len = n >> 1;
        let len2 = len * 2;
        let phase = std::f64::consts::PI / (4.0 * len2 as f64);
        let mut dst = vec![0.0f32; n];
        for i in 0..len {
            let mut sum_d = 0.0f64;
            let mut sum_u = 0.0f64;
            let i_d = phase * (4 * len - 2 * i - 1) as f64;
            let i_u = phase * (3 * len2 + 2 * i + 1) as f64;
            for j in 0..len2 {
                let a = (2 * j + 1) as f64;
                let val = f64::from(src[j]);
                sum_d += (a * i_d).cos() * val;
                sum_u += (a * i_u).cos() * val;
            }
            dst[i] = (sum_d * scale) as f32;
            dst[i + len] = (-sum_u * scale) as f32;
        }
        dst
    }

    #[test]
    fn imdct_matches_naive_inverse() {
        for n in [64usize, 128, 256] {
            let scale = 1.0 / 16384.0;
            let mut m = Imdct::new(n, scale);
            let src: Vec<f32> = (0..n)
                .map(|i| ((i as f64 * 0.37).sin() * ((i % 7) as f64 + 0.5)) as f32)
                .collect();
            let want = naive_imdct(n, scale, &src);
            let mut got = vec![0.0f32; n];
            m.imdct(&mut got, &src);
            let maxv = want.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-5 * maxv.max(1.0),
                    "n={n} [{i}] got {g} want {w}"
                );
            }
        }
    }

    fn naive_dft(x: &[Cpx], sign: f64) -> Vec<Cpx> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for j in 0..n {
                    let a = sign * 2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                    let (c, s) = (a.cos(), a.sin());
                    re += x[j].re as f64 * c - x[j].im as f64 * s;
                    im += x[j].re as f64 * s + x[j].im as f64 * c;
                }
                Cpx {
                    re: re as f32,
                    im: im as f32,
                }
            })
            .collect()
    }

    #[test]
    fn fft_matches_naive_dft_up_to_permutation() {
        for n in [16usize, 32, 64, 128] {
            let max_log = n.trailing_zeros() as usize;
            let mut tabs: Vec<Vec<f32>> = vec![Vec::new(); max_log + 1];
            for log in 3..=max_log {
                let len = 1usize << log;
                let freq = 2.0 * std::f64::consts::PI / len as f64;
                let mut t: Vec<f32> = (0..len / 4)
                    .map(|i| (i as f64 * freq).cos() as f32)
                    .collect();
                t.push(0.0);
                tabs[log] = t;
            }
            let x: Vec<Cpx> = (0..n)
                .map(|i| Cpx {
                    re: ((i * 7 + 1) as f32).sin(),
                    im: ((i * 3 + 2) as f32).cos(),
                })
                .collect();
            let want = naive_dft(&x, -1.0);
            // The FFT consumes preshuffled input (GATHER map of the inverse transform).
            let perm: Vec<usize> = (0..n)
                .map(|i| {
                    ((-split_radix_permutation(i as i32, n as i32, 1)) & (n as i32 - 1)) as usize
                })
                .collect();
            let mut got: Vec<Cpx> = perm.iter().map(|&k| x[k]).collect();
            fft_ns(&mut got, &tabs);
            let maxv = want
                .iter()
                .fold(0.0f32, |a, b| a.max(b.re.abs().max(b.im.abs())));
            let mut perm = vec![usize::MAX; n];
            for (k, w) in want.iter().enumerate() {
                let mut best = usize::MAX;
                let mut bestd = f32::MAX;
                for (m, g) in got.iter().enumerate() {
                    let d = (g.re - w.re).abs().max((g.im - w.im).abs());
                    if d < bestd {
                        bestd = d;
                        best = m;
                    }
                }
                assert!(
                    bestd <= 1e-4 * maxv.max(1.0),
                    "n={n} bin {k}: best match {best} dist {bestd}"
                );
                perm[k] = best;
            }
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), n, "n={n} permutation not injective: {perm:?}");
        }
    }

    fn par(sample_rate: i32, channels: i32, codec_id: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(1, codec_id);
        p.sample_rate = sample_rate;
        p.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
        p
    }

    #[test]
    fn init_rejects_zero_sample_rate() {
        let mut d = ImcDecoder::new(AV_CODEC_ID_IMC);
        assert_eq!(d.open(&par(0, 1, AV_CODEC_ID_IMC)).unwrap_err(), -22);
    }

    #[test]
    fn imc_is_mono_even_for_stereo_input() {
        let mut d = ImcDecoder::new(AV_CODEC_ID_IMC);
        d.open(&par(11025, 2, AV_CODEC_ID_IMC)).unwrap();
        assert_eq!(d.channels, 1);
    }

    #[test]
    fn iac_rejects_strange_sample_rate() {
        let mut d = ImcDecoder::new(AV_CODEC_ID_IAC);
        assert_eq!(
            d.open(&par(192000, 2, AV_CODEC_ID_IAC)).unwrap_err(),
            rustmpeg_util::AVERROR_PATCHWELCOME
        );
    }

    #[test]
    fn short_packet_is_invalid() {
        let mut d = ImcDecoder::new(AV_CODEC_ID_IMC);
        d.open(&par(11025, 1, AV_CODEC_ID_IMC)).unwrap();
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0u8; 32]))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
