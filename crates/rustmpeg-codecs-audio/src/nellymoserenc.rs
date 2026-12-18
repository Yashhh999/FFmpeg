//! Nellymoser Asao encoder - literal port of `libavcodec/nellymoserenc.c`
//! (release/9.1), using the shared `nellymoser.c` helpers.
//!
//! The forward transform is the exact `av_tx` FLOAT MDCT from
//! `libavutil/tx_template.c` (`ff_tx_mdct_fwd`, scale 32768) with the
//! split-radix power-of-two FFT (`ff_tx_fft64_ns`), ported operation by
//! operation in f32 so the floating-point rounding matches upstream's C path.
//! Output is written with the little-endian `PutBitContext`
//! (`BITSTREAM_WRITER_LE`).
//!
//! Traps carried over from C:
//! - `ff_nelly_get_sample_bits` mixes `int` and `float` comparisons and
//!   truncates on assignment (`max = FFMAX(max, buf[i])`).
//! - `find_best` uses `lrintf` (round to nearest, ties to even) and shifts the
//!   negative result arithmetically.
//! - The last block writes its coefficients only after block 0 has been padded
//!   to exactly `NELLY_HEADER_BITS + NELLY_DETAIL_BITS` bits.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::unnecessary_wraps
)]

use crate::nellymoser_tables::{
    NELLY_BAND_SIZES, NELLY_DELTA_TABLE, NELLY_DEQUANT, NELLY_INIT_TABLE,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NELLYMOSER;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_FLT};
use std::collections::VecDeque;

const BLOCK_LEN: usize = 64;
const BUF_LEN: usize = 128;
const FILL_LEN: usize = 124;
const HEADER_BITS: i32 = 116;
const DETAIL_BITS: i32 = 198;
const BIT_CAP: i32 = 6;
const BASE_OFF: i32 = 4228;
const BASE_SHIFT: i32 = 19;
const SAMPLES: usize = 2 * BUF_LEN;
const BANDS: usize = 23;

const POW_TABLE_SIZE: usize = 1 << 11;
const POW_TABLE_OFFSET: i32 = 3;
const OPT_SIZE: usize = (1 << 15) + 3000;

const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// Little-endian bit writer (put_bits.h with BITSTREAM_WRITER_LE)
// ---------------------------------------------------------------------------

/// LSB-first bit accumulation; equivalent to `PutBitContext` with
/// `BITSTREAM_WRITER_LE` (the 64-bit cache only changes how many bytes are
/// flushed at a time, never their order).
struct BitWriterLe {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
    cap: usize,
}

impl BitWriterLe {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            nbits: 0,
            cap,
        }
    }

    /// `put_bits(n, v)`: v is zero-extended to n bits (upstream masks).
    fn put_bits(&mut self, n: i32, v: u32) {
        if n <= 0 {
            return;
        }
        let n = n as u32;
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let v = (v & mask) as u64;
        self.acc |= v << self.nbits;
        self.nbits += n;
        while self.nbits >= 8 {
            if self.out.len() < self.cap {
                self.out.push(self.acc as u8);
            }
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    fn bit_count(&self) -> i32 {
        (self.out.len() * 8) as i32 + self.nbits as i32
    }

    /// `flush_put_bits` + `memset(put_bits_ptr, 0, end - ptr)`.
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 && self.out.len() < self.cap {
            self.out.push(self.acc as u8);
        }
        self.out.resize(self.cap, 0);
        self.out
    }
}

// ---------------------------------------------------------------------------
// av_tx FLOAT MDCT forward (tx_template.c / tx_float.c), N = 128
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug)]
struct Cx {
    re: f32,
    im: f32,
}

/// `BF(x, y, a, b)`: x = a - b; y = a + b.
fn butterflies(z: &mut [Cx], a0: usize, a1: usize, a2: usize, a3: usize, t: &mut [f32; 6]) {
    let r0 = z[a0].re;
    let i0 = z[a0].im;
    let r1 = z[a1].re;
    let i1 = z[a1].im;

    let t3 = t[4] - t[0];
    let t5 = t[4] + t[0];
    t[2] = t3;
    t[4] = t5;

    z[a2].re = r0 - t[4];
    z[a0].re = r0 + t[4];
    z[a3].im = i1 - t[2];
    z[a1].im = i1 + t[2];

    let t4 = t[1] - t[5];
    let t6 = t[1] + t[5];
    t[3] = t4;
    t[5] = t6;

    z[a3].re = r1 - t[3];
    z[a1].re = r1 + t[3];
    z[a2].im = i0 - t[5];
    z[a0].im = i0 + t[5];
}

/// `TRANSFORM(a0, a1, a2, a3, wre, wim)` then `BUTTERFLIES`.
fn transform(
    z: &mut [Cx],
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    wre: f32,
    wim: f32,
    t: &mut [f32; 6],
) {
    // CMUL(t1, t2, a2.re, a2.im, wre, -wim)
    t[0] = z[a2].re * wre - z[a2].im * (-wim);
    t[1] = z[a2].re * (-wim) + z[a2].im * wre;
    // CMUL(t5, t6, a3.re, a3.im, wre, wim)
    t[4] = z[a3].re * wre - z[a3].im * wim;
    t[5] = z[a3].re * wim + z[a3].im * wre;
    butterflies(z, a0, a1, a2, a3, t);
}

fn fft4_ns(z: &mut [Cx], o: usize) {
    let t3 = z[o].re - z[o + 1].re;
    let t1 = z[o].re + z[o + 1].re;
    let t8 = z[o + 3].re - z[o + 2].re;
    let t6 = z[o + 3].re + z[o + 2].re;
    z[o + 2].re = t1 - t6;
    z[o].re = t1 + t6;
    let t4 = z[o].im - z[o + 1].im;
    let t2 = z[o].im + z[o + 1].im;
    let t7 = z[o + 2].im - z[o + 3].im;
    let t5 = z[o + 2].im + z[o + 3].im;
    z[o + 3].im = t4 - t8;
    z[o + 1].im = t4 + t8;
    z[o + 3].re = t3 - t7;
    z[o + 1].re = t3 + t7;
    z[o + 2].im = t2 - t5;
    z[o].im = t2 + t5;
}

fn fft8_ns(z: &mut [Cx], o: usize, cos8_1: f32) {
    fft4_ns(z, o);
    let t1 = z[o + 4].re + z[o + 5].re;
    z[o + 5].re = z[o + 4].re - z[o + 5].re;
    let t2 = z[o + 4].im + z[o + 5].im;
    z[o + 5].im = z[o + 4].im - z[o + 5].im;
    let t5 = z[o + 6].re + z[o + 7].re;
    z[o + 7].re = z[o + 6].re - z[o + 7].re;
    let t6 = z[o + 6].im + z[o + 7].im;
    z[o + 7].im = z[o + 6].im - z[o + 7].im;
    let mut t = [t1, t2, 0.0, 0.0, t5, t6];
    butterflies(z, o, o + 2, o + 4, o + 6, &mut t);
    transform(z, o + 1, o + 3, o + 5, o + 7, cos8_1, cos8_1, &mut t);
}

fn fft16_ns(z: &mut [Cx], o: usize, tabs: &TxTabs) {
    let cos1 = tabs.t16[1];
    let cos2 = tabs.t16[2];
    let cos3 = tabs.t16[3];
    fft8_ns(z, o, tabs.t8[1]);
    fft4_ns(z, o + 8);
    fft4_ns(z, o + 12);
    let mut t = [
        z[o + 8].re,
        z[o + 8].im,
        0.0,
        0.0,
        z[o + 12].re,
        z[o + 12].im,
    ];
    butterflies(z, o, o + 4, o + 8, o + 12, &mut t);
    transform(z, o + 2, o + 6, o + 10, o + 14, cos2, cos2, &mut t);
    transform(z, o + 1, o + 5, o + 9, o + 13, cos1, cos3, &mut t);
    transform(z, o + 3, o + 7, o + 11, o + 15, cos3, cos1, &mut t);
}

/// `ff_tx_fft_sr_combine`: one split-radix combination stage.
fn sr_combine(z: &mut [Cx], o: usize, cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut t = [0f32; 6];
    let mut i = 0;
    while i < len {
        let b = 2 * i;
        for (a, ci, wi) in [
            (0usize, 0usize, 7usize),
            (2, 2, 5),
            (4, 4, 3),
            (6, 6, 1),
            (1, 1, 6),
            (3, 3, 4),
            (5, 5, 2),
            (7, 7, 0),
        ] {
            transform(
                z,
                o + b + a,
                o + o1 + b + a,
                o + o2 + b + a,
                o + o3 + b + a,
                cos[b + ci],
                cos[o1 - 7 - b + wi],
                &mut t,
            );
        }
        i += 4;
    }
}

fn fft32_ns(z: &mut [Cx], o: usize, tabs: &TxTabs) {
    fft16_ns(z, o, tabs);
    fft8_ns(z, o + 16, tabs.t8[1]);
    fft8_ns(z, o + 24, tabs.t8[1]);
    sr_combine(z, o, &tabs.t32, 4);
}

fn fft64_ns(z: &mut [Cx], tabs: &TxTabs) {
    fft32_ns(z, 0, tabs);
    fft16_ns(z, 32, tabs);
    fft16_ns(z, 48, tabs);
    sr_combine(z, 0, &tabs.t64, 8);
}

struct TxTabs {
    t8: Vec<f32>,
    t16: Vec<f32>,
    t32: Vec<f32>,
    t64: Vec<f32>,
}

/// `SR_TABLE(len)`: `tab[i] = cos(i*2*pi/len)` for i < len/4, then a trailing 0.
fn sr_tab(len: usize) -> Vec<f32> {
    let mut t = vec![0f32; len / 4 + 1];
    let freq = 2.0 * std::f64::consts::PI / len as f64;
    for (i, v) in t.iter_mut().enumerate().take(len / 4) {
        *v = ((i as f64) * freq).cos() as f32;
    }
    t
}

/// `split_radix_permutation` from libavutil/tx.c.
fn split_radix_permutation(i: i32, len: i32, inv: i32) -> i32 {
    let len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    let len = len >> 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
}

/// The 128-point forward MDCT as `av_tx_init(..., AV_TX_FLOAT_MDCT, 0, 128,
/// &scale = 32768.0, 0)` configures it: `ff_tx_mdct_init` + `ff_tx_mdct_fwd`.
struct Mdct128Fwd {
    exp: [Cx; 64],
    map: [usize; 64],
    tabs: TxTabs,
}

impl Mdct128Fwd {
    fn new() -> Self {
        let tabs = TxTabs {
            t8: sr_tab(8),
            t16: sr_tab(16),
            t32: sr_tab(32),
            t64: sr_tab(64),
        };
        // ff_tx_gen_ptwo_revtab with FF_TX_MAP_SCATTER (forward): map[perm(i)] = i.
        let mut map = [0usize; 64];
        for i in 0..64 {
            let p = ((-split_radix_permutation(i as i32, 64, 0)) & 63) as usize;
            map[p] = i;
        }
        // ff_tx_mdct_gen_exp_float with pre_tab = NULL: len4 = 64 and
        // alpha = pi/2 * (i + 1/8) / len4, scaled by sqrt(|scale|).
        let scale = (32768.0f64).sqrt();
        let mut exp = [Cx::default(); 64];
        for (i, e) in exp.iter_mut().enumerate() {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + 0.125) / 64.0;
            e.re = (alpha.cos() * scale) as f32;
            e.im = (alpha.sin() * scale) as f32;
        }
        Self { exp, map, tabs }
    }

    /// `ff_tx_mdct_fwd`: 256 inputs -> 128 outputs.
    fn forward(&self, src: &[f32; 256], dst: &mut [f32; 128]) {
        const LEN2: usize = 64;
        const LEN3: usize = 192;
        let mut z = [Cx::default(); 64];

        for i in 0..LEN2 {
            let k = 2 * i;
            let idx = self.map[i];
            let (tmp_re, tmp_im);
            if k < LEN2 {
                // FOLD(a, b) = a + b
                tmp_re = -src[LEN2 + k] + src[LEN2 - 1 - k];
                tmp_im = -src[LEN3 + k] + -src[LEN3 - 1 - k];
            } else {
                tmp_re = -src[LEN2 + k] + -src[5 * LEN2 - 1 - k];
                tmp_im = src[k - LEN2] + -src[LEN3 - 1 - k];
            }
            // CMUL(z[idx].im, z[idx].re, tmp.re, tmp.im, exp[i].re, exp[i].im)
            z[idx].im = tmp_re * self.exp[i].re - tmp_im * self.exp[i].im;
            z[idx].re = tmp_re * self.exp[i].im + tmp_im * self.exp[i].re;
        }

        fft64_ns(&mut z, &self.tabs);

        for i in 0..32 {
            let i0 = 32 + i;
            let i1 = 31 - i;
            let src1 = z[i1];
            let src0 = z[i0];
            // CMUL(dst[2*i1+1], dst[2*i0], src0.re, src0.im, exp[i0].im, exp[i0].re)
            dst[2 * i1 + 1] = src0.re * self.exp[i0].im - src0.im * self.exp[i0].re;
            dst[2 * i0] = src0.re * self.exp[i0].re + src0.im * self.exp[i0].im;
            // CMUL(dst[2*i0+1], dst[2*i1], src1.re, src1.im, exp[i1].im, exp[i1].re)
            dst[2 * i0 + 1] = src1.re * self.exp[i1].im - src1.im * self.exp[i1].re;
            dst[2 * i1] = src1.re * self.exp[i1].re + src1.im * self.exp[i1].im;
        }
    }
}

// ---------------------------------------------------------------------------
// Bit allocation (nellymoser.c ff_nelly_get_sample_bits)
// ---------------------------------------------------------------------------

/// nellymoser.c `signed_shift`: positive shifts are logical (`(unsigned)i << shift`).
fn signed_shift(i: i32, shift: i32) -> i32 {
    if shift > 0 {
        i.wrapping_shl(shift as u32)
    } else {
        i.wrapping_shr(shift.wrapping_neg() as u32)
    }
}

fn headroom(la: &mut i32) -> i32 {
    if *la == 0 {
        return 31;
    }
    let a = la.wrapping_abs() as u32;
    let l = 30 - (31 - a.leading_zeros() as i32);
    *la = la.wrapping_mul(1i32.wrapping_shl(l as u32));
    l
}

/// `sum_bits(short *buf, short shift, short off)`.
fn sum_bits(buf: &[i16; 128], shift: i16, off: i16) -> i32 {
    let mut ret = 0i32;
    for &b in buf.iter().take(FILL_LEN) {
        let b = b as i32 - off as i32;
        let b = ((b.wrapping_shr((shift as i32).wrapping_sub(1) as u32)) + 1) >> 1;
        ret += b.clamp(0, BIT_CAP);
    }
    ret
}

fn get_sample_bits(buf: &[f32; FILL_LEN], bits: &mut [i32; BUF_LEN]) {
    let mut sbuf = [0i16; 128];
    let mut max = 0i32;
    for &b in buf.iter() {
        // max = FFMAX(max, buf[i]): int vs float compare, float result
        // truncated when it wins.
        if max as f32 > b {
            // keep
        } else {
            max = b as i32;
        }
    }
    let mut shift: i16 = -16;
    shift = shift.wrapping_add(headroom(&mut max) as i16);

    let mut sum = 0i32;
    for i in 0..FILL_LEN {
        let mut v = signed_shift(buf[i] as i32, shift as i32);
        v = 3i32.wrapping_mul(v) >> 2;
        sbuf[i] = v as i16;
        sum = sum.wrapping_add(sbuf[i] as i32);
    }

    shift = shift.wrapping_add(11);
    let shift_saved = shift;
    sum = sum.wrapping_sub((DETAIL_BITS as i32).wrapping_shl(shift as u32));
    shift = shift.wrapping_add(headroom(&mut sum) as i16);
    let mut small_off = BASE_OFF.wrapping_mul(sum >> 16) >> 15;
    shift = (shift_saved as i32 - (BASE_SHIFT + shift as i32 - 31)) as i16;
    small_off = signed_shift(small_off, shift as i32);

    let mut bitsum = sum_bits(&sbuf, shift_saved, small_off as i16);
    let mut big_off;
    let mut big_bitsum;
    let mut small_bitsum;
    if bitsum != DETAIL_BITS {
        let mut off = bitsum - DETAIL_BITS;
        let mut shift2: i16 = 0;
        while off.wrapping_abs() <= 16383 {
            off = off.wrapping_mul(2);
            shift2 = shift2.wrapping_add(1);
        }
        off = off.wrapping_mul(BASE_OFF) >> 15;
        shift2 = (shift_saved as i32 - (BASE_SHIFT + shift2 as i32 - 15)) as i16;
        off = signed_shift(off, shift2 as i32);

        let mut last_off = small_off;
        let mut last_bitsum = bitsum;
        let mut j = 1i32;
        while j < 20 {
            last_off = small_off;
            small_off = small_off.wrapping_add(off);
            last_bitsum = bitsum;
            bitsum = sum_bits(&sbuf, shift_saved, small_off as i16);
            if (bitsum - DETAIL_BITS).wrapping_mul(last_bitsum - DETAIL_BITS) <= 0 {
                break;
            }
            j += 1;
        }

        if bitsum > DETAIL_BITS {
            big_off = small_off;
            small_off = last_off;
            big_bitsum = bitsum;
            small_bitsum = last_bitsum;
        } else {
            big_off = last_off;
            big_bitsum = last_bitsum;
            small_bitsum = bitsum;
        }

        let mut jj = j;
        while bitsum != DETAIL_BITS && jj <= 19 {
            off = big_off.wrapping_add(small_off) >> 1;
            bitsum = sum_bits(&sbuf, shift_saved, off as i16);
            if bitsum > DETAIL_BITS {
                big_off = off;
                big_bitsum = bitsum;
            } else {
                small_off = off;
                small_bitsum = bitsum;
            }
            jj += 1;
        }

        if (big_bitsum - DETAIL_BITS).wrapping_abs() >= (small_bitsum - DETAIL_BITS).wrapping_abs()
        {
            bitsum = small_bitsum;
        } else {
            small_off = big_off;
            bitsum = big_bitsum;
        }
    }

    for i in 0..FILL_LEN {
        let mut tmp = sbuf[i] as i32 - small_off;
        tmp = ((tmp.wrapping_shr((shift_saved as i32).wrapping_sub(1) as u32)) + 1) >> 1;
        bits[i] = tmp.clamp(0, BIT_CAP);
    }

    if bitsum > DETAIL_BITS {
        let mut tmp = 0i32;
        let mut i = 0usize;
        while tmp < DETAIL_BITS && i < FILL_LEN {
            tmp += bits[i];
            i += 1;
        }
        bits[i - 1] -= tmp - DETAIL_BITS;
        for b in bits.iter_mut().take(FILL_LEN).skip(i) {
            *b = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Encoder tables
// ---------------------------------------------------------------------------

const SF_LUT: [u8; 96] = [
    0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6, 7, 7, 8, 8, 9, 10, 11, 11, 12, 13,
    13, 14, 15, 15, 16, 17, 17, 18, 19, 19, 20, 21, 22, 22, 23, 24, 25, 26, 27, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 41, 42, 43, 44, 45, 45, 46, 47, 48, 49, 50, 51, 52,
    52, 53, 54, 55, 55, 56, 57, 57, 58, 59, 59, 60, 60, 60, 61, 61, 61, 62,
];

const SF_DELTA_LUT: [u8; 78] = [
    0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 10, 10, 11,
    11, 12, 13, 13, 14, 15, 16, 17, 17, 18, 19, 19, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 25,
    26, 26, 26, 26, 27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 30,
];

const QUANT_LUT: [u8; 230] = [
    0, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 12, 13, 13,
    13, 14, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 29, 30, 0,
    1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 8, 8, 9, 9, 9,
    10, 10, 11, 11, 11, 12, 12, 13, 13, 13, 13, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 17, 17, 17,
    18, 18, 18, 19, 19, 20, 20, 20, 21, 21, 22, 22, 23, 23, 24, 25, 26, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 42, 43, 44, 44, 45, 45, 46, 47, 47, 48, 48, 49, 49, 50,
    50, 50, 51, 51, 51, 52, 52, 52, 53, 53, 53, 54, 54, 54, 55, 55, 55, 56, 56, 56, 57, 57, 57, 57,
    58, 58, 58, 58, 59, 59, 59, 59, 60, 60, 60, 60, 60, 61, 61, 61, 61, 61, 61, 61, 62,
];

const QUANT_LUT_MUL: [f32; 7] = [0.0, 0.0, 2.0, 2.0, 5.0, 12.0, 36.6];
const QUANT_LUT_ADD: [f32; 7] = [0.0, 0.0, 2.0, 7.0, 21.0, 56.0, 157.0];
const QUANT_LUT_OFFSET: [usize; 8] = [0, 0, 1, 4, 11, 32, 81, 230];

/// `pow(2, -i / 2048.0 - 3.0 + POW_TABLE_OFFSET)` folded into the four
/// symmetric quarters, computed with doubles exactly like upstream.
fn init_pow_table() -> [f32; POW_TABLE_SIZE] {
    let mut t = [0f32; POW_TABLE_SIZE];
    t[0] = 1.0;
    t[1024] = std::f64::consts::FRAC_1_SQRT_2 as f32;
    for i in 1..513usize {
        let tmp = (-(i as f64) / 2048.0).exp2();
        t[i] = tmp as f32;
        t[1024 - i] = (std::f64::consts::FRAC_1_SQRT_2 / tmp) as f32;
        t[1024 + i] = (tmp * std::f64::consts::FRAC_1_SQRT_2) as f32;
        t[2048 - i] = (0.5 / tmp) as f32;
    }
    t
}

/// `ff_init_ff_sine_windows(7)`: `sinf((i + 0.5) * M_PI / (2 * n))` with the
/// argument computed in double, `n = 128`.
fn sine_window_128() -> [f32; BUF_LEN] {
    let mut w = [0f32; BUF_LEN];
    for (i, v) in w.iter_mut().enumerate() {
        let arg = (i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * BUF_LEN as f64));
        *v = arg.sin() as f32;
    }
    w
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// `NellyMoserEncodeContext`.
pub struct NellymoserEncoder {
    last_frame: bool,
    buf: [f32; 3 * BUF_LEN],
    in_buff: [f32; SAMPLES],
    mdct_out: [f32; SAMPLES],
    mdct: Mdct128Fwd,
    sine: [f32; BUF_LEN],
    pow_table: [f32; POW_TABLE_SIZE],
    /// `opt`/`path` for `-trellis 1`, allocated lazily like upstream's
    /// `if (s->avctx->trellis)` branch.
    opt: Vec<f32>,
    path: Vec<u8>,
    trellis: bool,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for NellymoserEncoder {
    fn default() -> Self {
        Self {
            last_frame: false,
            buf: [0.0; 3 * BUF_LEN],
            in_buff: [0.0; SAMPLES],
            mdct_out: [0.0; SAMPLES],
            mdct: Mdct128Fwd::new(),
            sine: sine_window_128(),
            pow_table: init_pow_table(),
            opt: Vec::new(),
            path: Vec::new(),
            trellis: false,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl NellymoserEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->frame_size` after `encode_init`.
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        SAMPLES as i32
    }

    /// `avctx->initial_padding` after `encode_init`.
    #[must_use]
    pub fn initial_padding(&self) -> i32 {
        BUF_LEN as i32
    }

    /// `avctx->trellis` (test hook; the CLI default is 0).
    pub fn set_trellis(&mut self, trellis: bool) {
        self.trellis = trellis;
        if trellis && self.opt.is_empty() {
            self.opt = vec![0.0; BANDS * OPT_SIZE];
            self.path = vec![0u8; BANDS * OPT_SIZE];
        }
    }

    /// `apply_mdct()`.
    fn apply_mdct(&mut self) {
        let sine = self.sine;
        let buf = self.buf;
        // vector_fmul(in_buff, in0, ff_sine_128, 128)
        for i in 0..BUF_LEN {
            self.in_buff[i] = buf[i] * sine[i];
        }
        // vector_fmul_reverse(in_buff + 128, in1, ff_sine_128, 128)
        for i in 0..BUF_LEN {
            self.in_buff[BUF_LEN + i] = buf[BUF_LEN + BUF_LEN - 1 - i] * sine[i];
        }
        let mut out0 = [0f32; BUF_LEN];
        self.mdct.forward(&self.in_buff, &mut out0);
        self.mdct_out[..BUF_LEN].copy_from_slice(&out0);

        // vector_fmul(in_buff, in1, ff_sine_128, 128)
        for i in 0..BUF_LEN {
            self.in_buff[i] = buf[BUF_LEN + i] * sine[i];
        }
        // vector_fmul_reverse(in_buff + 128, in2, ff_sine_128, 128)
        for i in 0..BUF_LEN {
            self.in_buff[BUF_LEN + i] = buf[2 * BUF_LEN + BUF_LEN - 1 - i] * sine[i];
        }
        let mut out1 = [0f32; BUF_LEN];
        self.mdct.forward(&self.in_buff, &mut out1);
        self.mdct_out[BUF_LEN..].copy_from_slice(&out1);
    }

    /// `find_best(val, table, LUT, LUT_add, LUT_size)`.
    fn find_best(val: f32, table: &[f32], lut: &[u8], lut_add: i32, lut_size: usize) -> usize {
        let idx = ((lrintf(val) >> 8) + lut_add).clamp(0, lut_size as i32 - 1) as usize;
        let mut best_idx = lut[idx] as usize;
        let d0 = (val as f64 - table[best_idx] as f64).abs();
        let d1 = (val as f64 - table[best_idx + 1] as f64).abs();
        if d0 > d1 {
            best_idx += 1;
        }
        best_idx
    }

    /// `get_exponent_greedy()`.
    fn get_exponent_greedy(&self, cand: &[f32; BANDS], idx_table: &mut [usize; BANDS]) {
        let init: Vec<f32> = NELLY_INIT_TABLE.iter().map(|&v| v as f32).collect();
        let delta: Vec<f32> = NELLY_DELTA_TABLE.iter().map(|&v| v as f32).collect();

        let mut best_idx = Self::find_best(cand[0], &init, &SF_LUT, -20, 96);
        idx_table[0] = best_idx;
        let mut power_idx = init[best_idx] as i32;

        for band in 1..BANDS {
            let power_candidate = cand[band] - power_idx as f32;
            best_idx = Self::find_best(power_candidate, &delta, &SF_DELTA_LUT, 37, 78);
            idx_table[band] = best_idx;
            power_idx += delta[best_idx] as i32;
        }
    }

    /// `distance(x, y, band)`.
    fn distance(x: f32, y: f32, _band: usize) -> f32 {
        let tmp = x - y;
        tmp * tmp
    }

    /// `get_exponent_dynamic()` (`-trellis 1`).
    fn get_exponent_dynamic(
        &mut self,
        cand: &[f32; BANDS],
        idx_table: &mut [usize; BANDS],
    ) -> Result<(), i32> {
        let init: Vec<f32> = NELLY_INIT_TABLE.iter().map(|&v| v as f32).collect();

        for band in 0..BANDS {
            for i in 0..OPT_SIZE {
                self.opt[band * OPT_SIZE + i] = f32::INFINITY;
            }
        }

        for i in 0..64 {
            self.opt[init[i] as usize] = Self::distance(cand[0], init[i], 0);
            self.path[init[i] as usize] = i as u8;
        }

        for band in 1..BANDS {
            let mut q = 1000i32;
            let mut c = 0;
            let power_candidate = cand[band];
            while c == 0 && q < 2 * OPT_SIZE as i32 {
                let idx_min = 0.max(cand[band] as i32 - q);
                let idx_max = (OPT_SIZE as i32 - 1).min(cand[band - 1] as i32 + q);
                let lo = 0.max(cand[band - 1] as i32 - q);
                let hi = (OPT_SIZE as i32).min(cand[band - 1] as i32 + q);
                for i in lo..hi {
                    let prev = self.opt[(band - 1) * OPT_SIZE + i as usize];
                    if prev.is_infinite() {
                        continue;
                    }
                    for j in 0..32 {
                        let idx = i.wrapping_add(NELLY_DELTA_TABLE[j] as i32);
                        if idx > idx_max {
                            break;
                        }
                        if idx >= idx_min {
                            let tmp = prev + Self::distance(idx as f32, power_candidate, band);
                            let slot = band * OPT_SIZE + idx as usize;
                            if self.opt[slot] > tmp {
                                self.opt[slot] = tmp;
                                self.path[slot] = j as u8;
                                c = 1;
                            }
                        }
                    }
                }
                q <<= 2;
            }
        }

        let mut best_val = f32::INFINITY;
        let mut best_idx: i64 = -1;
        let band = BANDS - 1;
        for i in 0..OPT_SIZE {
            let v = self.opt[band * OPT_SIZE + i];
            if best_val > v {
                best_val = v;
                best_idx = i as i64;
            }
        }
        if best_idx < 0 {
            return Err(AVERROR_EINVAL);
        }
        for band in (0..BANDS).rev() {
            let p = self.path[band * OPT_SIZE + best_idx as usize] as usize;
            idx_table[band] = p;
            if band > 0 {
                best_idx -= NELLY_DELTA_TABLE[p] as i64;
            }
        }
        Ok(())
    }

    /// `encode_block()`: one 64-byte Nellymoser block.
    fn encode_block(&mut self) -> Result<[u8; BLOCK_LEN], i32> {
        self.apply_mdct();

        let mut pb = BitWriterLe::new(BLOCK_LEN);
        let mut bits = [0i32; BUF_LEN];
        let mut idx_table = [0usize; BANDS];
        let mut cand = [0f32; BANDS];

        let mut i = 0usize;
        for band in 0..BANDS {
            let mut coeff_sum = 0f32;
            for _ in 0..NELLY_BAND_SIZES[band] {
                coeff_sum += self.mdct_out[i] * self.mdct_out[i]
                    + self.mdct_out[i + BUF_LEN] * self.mdct_out[i + BUF_LEN];
                i += 1;
            }
            cand[band] = (1.0f32)
                .max(coeff_sum / ((NELLY_BAND_SIZES[band] as i32) << 7) as f32)
                .log2()
                * 1024.0;
            if !cand[band].is_finite() {
                return Err(AVERROR_EINVAL);
            }
        }

        if self.trellis {
            self.get_exponent_dynamic(&cand, &mut idx_table)?;
        } else {
            self.get_exponent_greedy(&cand, &mut idx_table);
        }

        let mut pows = [0f32; FILL_LEN];
        let mut i = 0usize;
        let mut power_idx = 0i32;
        for band in 0..BANDS {
            if band > 0 {
                power_idx = power_idx.wrapping_add(NELLY_DELTA_TABLE[idx_table[band]] as i32);
                pb.put_bits(5, idx_table[band] as u32);
            } else {
                power_idx = NELLY_INIT_TABLE[idx_table[0]] as i32;
                pb.put_bits(6, idx_table[0] as u32);
            }
            if power_idx >= (31 - POW_TABLE_OFFSET) << 11 {
                return Err(AVERROR_EINVAL);
            }
            let power_val = self.pow_table[(power_idx & 0x7FF) as usize]
                / (1i32 << ((power_idx >> 11) + POW_TABLE_OFFSET)) as f32;
            for _ in 0..NELLY_BAND_SIZES[band] {
                self.mdct_out[i] *= power_val;
                self.mdct_out[i + BUF_LEN] *= power_val;
                pows[i] = power_idx as f32;
                i += 1;
            }
        }

        get_sample_bits(&pows, &mut bits);

        for block in 0..2 {
            for i in 0..FILL_LEN {
                if bits[i] > 0 {
                    let b = bits[i] as usize;
                    let table_off = (1usize << b) - 1;
                    let coeff = self.mdct_out[block * BUF_LEN + i];
                    let v = coeff * QUANT_LUT_MUL[b] + QUANT_LUT_ADD[b];
                    let idx = (v as i32).clamp(
                        QUANT_LUT_OFFSET[b] as i32,
                        QUANT_LUT_OFFSET[b + 1] as i32 - 1,
                    ) as usize;
                    let mut best_idx = QUANT_LUT[idx] as usize;
                    let t0 = NELLY_DEQUANT[table_off + best_idx];
                    let t1 = NELLY_DEQUANT[(table_off + best_idx + 1).min(NELLY_DEQUANT.len() - 1)];
                    if (coeff - t0).abs() > (coeff - t1).abs() {
                        best_idx += 1;
                    }
                    pb.put_bits(bits[i], best_idx as u32);
                }
            }
            if block == 0 {
                let pad = HEADER_BITS + DETAIL_BITS - pb.bit_count();
                pb.put_bits(pad, 0);
            }
        }

        Ok(pb.finish().try_into().expect("64-byte block"))
    }

    /// `encode_frame()`: buffer 128 history + 256 current, emit one block.
    fn encode_frame(&mut self, frame: Option<&AVFrame>) -> Result<Option<AVPacket>, i32> {
        if self.last_frame {
            return Ok(None);
        }

        self.buf.copy_within(SAMPLES..SAMPLES + BUF_LEN, 0);
        match frame {
            Some(f) => {
                let nb = f.nb_samples.max(0) as usize;
                let src = f.plane(0);
                let n = nb.min(SAMPLES);
                for k in 0..n {
                    let b = k * 4;
                    self.buf[BUF_LEN + k] = f32::from_le_bytes([
                        src.get(b).copied().unwrap_or(0),
                        src.get(b + 1).copied().unwrap_or(0),
                        src.get(b + 2).copied().unwrap_or(0),
                        src.get(b + 3).copied().unwrap_or(0),
                    ]);
                }
                for v in self.buf[BUF_LEN + n..BUF_LEN + SAMPLES].iter_mut() {
                    *v = 0.0;
                }
                if nb < SAMPLES && nb >= BUF_LEN {
                    self.last_frame = true;
                }
            }
            None => {
                for v in self.buf[BUF_LEN..BUF_LEN + SAMPLES].iter_mut() {
                    *v = 0.0;
                }
                self.last_frame = true;
            }
        }

        let block = self.encode_block()?;
        Ok(Some(AVPacket::new(&block)))
    }
}

/// `lrintf`: round to nearest, ties to even (the default C rounding mode on
/// Windows), returning a 32-bit integer.
fn lrintf(x: f32) -> i32 {
    x.round_ties_even() as i32
}

impl Encoder for NellymoserEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_CH_LAYOUTS(MONO), CODEC_SAMPLEFMTS(FLT).
        if par.ch_layout.nb_channels != 1 {
            return Err(AVERROR_EINVAL);
        }
        if par.format != AV_SAMPLE_FMT_FLT {
            return Err(AVERROR_EINVAL);
        }
        let rate_ok = matches!(par.sample_rate, 8000 | 11025 | 16000 | 22050 | 44100);
        if !rate_ok {
            return Err(AVERROR_EINVAL);
        }
        self.last_frame = false;
        self.buf = [0.0; 3 * BUF_LEN];
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened && frame.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        match frame {
            None => {
                // The generic layer calls the encoder with NULL once; the
                // encoder emits a final packet only if it has not already
                // marked the last real frame as final.
                if let Some(pkt) = self.encode_frame(None)? {
                    self.queue.push_back(pkt);
                }
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if self.last_frame {
                    return Ok(());
                }
                if let Some(pkt) = self.encode_frame(Some(f))? {
                    self.queue.push_back(pkt);
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_NELLYMOSER
    }

    fn name(&self) -> &'static str {
        "nellymoser"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_mdct_fwd(src: &[f32; 256], scale: f64) -> [f32; 128] {
        let mut out = [0f32; 128];
        let phase = std::f64::consts::PI / (4.0 * 128.0f64);
        for (i, o) in out.iter_mut().enumerate() {
            let mut sum = 0f64;
            for (j, s) in src.iter().enumerate() {
                let a = (2 * j + 1 + 128) * (2 * i + 1);
                sum += *s as f64 * (a as f64 * phase).cos();
            }
            *o = (sum * scale) as f32;
        }
        out
    }

    #[test]
    fn mdct_forward_matches_naive() {
        let mdct = Mdct128Fwd::new();
        let mut src = [0f32; 256];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i * 29 + 3) % 17) as f32 * 0.0625 - 0.5;
        }
        let mut got = [0f32; 128];
        mdct.forward(&src, &mut got);
        let want = naive_mdct_fwd(&src, 32768.0);
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        for i in 0..128 {
            let e = (got[i] - want[i]).abs();
            assert!(e < 2e-3 * peak, "bin {i}: got {} want {}", got[i], want[i]);
        }
    }

    #[test]
    fn pow_table_is_symmetric() {
        let t = init_pow_table();
        assert_eq!(t[0], 1.0);
        assert!((t[1024] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-7);
        // pow(2, -i/2048 - 3 + 3) at i=2048 wraps to index 0.
        assert!((t[2048 - 513] - 0.5 / (-(513.0f64) / 2048.0).exp2() as f32).abs() < 1e-6);
    }

    #[test]
    fn bit_writer_is_lsb_first() {
        let mut w = BitWriterLe::new(4);
        w.put_bits(3, 0b101);
        w.put_bits(5, 0b10001);
        w.put_bits(8, 0xA5);
        // bits land LSB-first: 101 then 10001 -> 0b1000_1101.
        assert_eq!(w.finish(), vec![0b1000_1101, 0xA5, 0, 0]);
    }
}
