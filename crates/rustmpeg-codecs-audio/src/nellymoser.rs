//! Nellymoser Asao decoder - port of `libavcodec/nellymoserdec.c` +
//! `libavcodec/nellymoser.c` (release/9.1).
//!
//! The inverse transform is the exact `av_tx` FLOAT MDCT from
//! `libavutil/tx_template.c` (`ff_tx_mdct_init` / `ff_tx_mdct_inv`) with the
//! split-radix power-of-two FFT (`ff_tx_fft64_ns` and its sub-transforms),
//! ported operation by operation in f32 so the floating-point rounding
//! matches upstream. The C helper functions keep C's integer types exactly:
//! several values are `short` upstream and must be truncated on assignment
//! (`shift`, `off`), and signed overflow wraps like the C build does.
//!
//! Notes from the C code:
//! - `val` is a float accumulated from the integer tables; `pval` is
//!   `(float)(-exp2(val/2048.0) * scale_bias)` with a double `exp2`.
//! - The overlap window is `ff_sine_128` (`sinf((i+0.5)*M_PI/(2*n))`) and the
//!   overlap-add is `vector_fmul_window` (float_dsp.c).
//! - The noise generator is `AVLFG` (`av_lfg_init(0)` seeds the state through
//!   MD5; `av_lfg_get` is a 24/55 lagged Fibonacci).

use crate::nellymoser_tables::{
    NELLY_BAND_SIZES, NELLY_DELTA_TABLE, NELLY_DEQUANT, NELLY_INIT_TABLE,
};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NELLYMOSER;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{av_md5_sum, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const BLOCK_LEN: usize = 64;
const BUF_LEN: usize = 128;
const FILL_LEN: usize = 124;
const HEADER_BITS: i32 = 116;
const DETAIL_BITS: i32 = 198;
const BIT_CAP: i32 = 6;
const BASE_OFF: i32 = 4228;
const BASE_SHIFT: i32 = 19;

// ---------------------------------------------------------------------------
// AVLFG (libavutil/lfg.c) - the decoder seeds it with 0.
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct AvLfg {
    state: [u32; 64],
    index: i32,
}

impl AvLfg {
    fn init(seed: u32) -> Self {
        // av_lfg_init(): state[0..8] stay zero; every 4 words from 8 on are the
        // little-endian words of md5({seed_le32, i, 0...}).
        let mut state = [0u32; 64];
        let mut tmp = [0u8; 16];
        let mut i = 8;
        while i < 64 {
            tmp[0..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let mut digest = [0u8; 16];
            av_md5_sum(&mut digest, &tmp);
            tmp = digest;
            for k in 0..4 {
                state[i + k] = u32::from_le_bytes([
                    tmp[4 * k],
                    tmp[4 * k + 1],
                    tmp[4 * k + 2],
                    tmp[4 * k + 3],
                ]);
            }
            i += 4;
        }
        Self { state, index: 0 }
    }

    fn get(&mut self) -> u32 {
        let i = self.index;
        let a = self.state[((i - 24) & 63) as usize]
            .wrapping_add(self.state[((i - 55) & 63) as usize]);
        self.state[(i & 63) as usize] = a;
        self.index = self.index.wrapping_add(1);
        a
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
    // av_log2(x) == floor(log2(x)) for x != 0.
    let l = 30 - (31 - a.leading_zeros() as i32);
    *la = la.wrapping_mul(1i32.wrapping_shl(l as u32));
    l
}

/// `sum_bits(short *buf, short shift, short off)` - the short parameters are
/// part of the arithmetic and callers pass possibly-truncated values.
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
        // max = FFMAX(max, buf[i]): int vs float compare, float result truncated
        // when it wins.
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
// av_tx FLOAT MDCT inverse (tx_template.c / tx_float.c)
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
        // The loop counter advances by 4 while the data pointers advance by
        // 8 per iteration (upstream `z += 2*4`).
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

#[derive(Debug)]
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

/// The 128-point inverse MDCT exactly as `av_tx_init(..., AV_TX_FLOAT_MDCT, 1,
/// 128, &scale=1.0, 0)` configures it: pre-rotation, 64-point SR FFT,
/// post-rotation (`ff_tx_mdct_init` + `ff_tx_mdct_inv`).
#[derive(Debug)]
struct Mdct128 {
    exp: [Cx; 128],
    map: [usize; 64],
    tabs: TxTabs,
}

impl Mdct128 {
    fn new() -> Self {
        let tabs = TxTabs {
            t8: sr_tab(8),
            t16: sr_tab(16),
            t32: sr_tab(32),
            t64: sr_tab(64),
        };
        // ff_tx_gen_ptwo_revtab with FF_TX_MAP_GATHER (inverse: inv = 1).
        let mut map = [0usize; 64];
        for (i, m) in map.iter_mut().enumerate() {
            *m = ((-split_radix_permutation(i as i32, 64, 1)) & 63) as usize;
        }
        // ff_tx_mdct_gen_exp_float: double cos/sin rounded to f32, then the
        // first half is shuffled by the pre-permutation table.
        let len4 = 64usize;
        let mut exp = [Cx::default(); 128];
        for i in 0..len4 {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + 0.125) / len4 as f64;
            exp[len4 + i] = Cx {
                re: alpha.cos() as f32,
                im: alpha.sin() as f32,
            };
        }
        for i in 0..len4 {
            exp[i] = exp[len4 + map[i]];
        }
        for m in map.iter_mut() {
            *m <<= 1;
        }
        Self { exp, map, tabs }
    }

    fn inverse(&self, dst: &mut [f32; BUF_LEN], src: &[f32; BUF_LEN]) {
        let mut z = [Cx::default(); 64];
        for i in 0..64 {
            let k = self.map[i];
            let tmp = Cx {
                re: src[127 - k],
                im: src[k],
            };
            z[i].re = tmp.re * self.exp[i].re - tmp.im * self.exp[i].im;
            z[i].im = tmp.re * self.exp[i].im + tmp.im * self.exp[i].re;
        }

        fft64_ns(&mut z, &self.tabs);
        for i in 0..32 {
            let i0 = 32 + i;
            let i1 = 31 - i;
            let src1 = Cx {
                re: z[i1].im,
                im: z[i1].re,
            };
            let src0 = Cx {
                re: z[i0].im,
                im: z[i0].re,
            };
            let e1 = self.exp[64 + i1];
            let e0 = self.exp[64 + i0];
            z[i1].re = src1.re * e1.im - src1.im * e1.re;
            z[i0].im = src1.re * e1.re + src1.im * e1.im;
            z[i0].re = src0.re * e0.im - src0.im * e0.re;
            z[i1].im = src0.re * e0.re + src0.im * e0.im;
        }

        for k in 0..64 {
            dst[2 * k] = z[k].re;
            dst[2 * k + 1] = z[k].im;
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct NellymoserDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    lfg: AvLfg,
    imdct: Mdct128,
    imdct_prev: [f32; BUF_LEN],
    imdct_out: [f32; BUF_LEN],
    sine128: Vec<f32>,
}

impl Default for NellymoserDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            lfg: AvLfg::init(0),
            imdct: Mdct128::new(),
            imdct_prev: [0.0; BUF_LEN],
            imdct_out: [0.0; BUF_LEN],
            sine128: Vec::new(),
        }
    }
}

impl NellymoserDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_block(&mut self, block: &[u8], audio: &mut [f32]) {
        let mut gb = GetBitContext::init_get_bits(block);
        let mut buf = [0f32; FILL_LEN];
        let mut pows = [0f32; FILL_LEN];
        let scale_bias = 1.0f32 / (32768.0 * 8.0);

        let mut val = NELLY_INIT_TABLE[gb.get_bits_le(6) as usize] as f32;
        let mut bi = 0usize;
        for i in 0..23 {
            if i > 0 {
                val += NELLY_DELTA_TABLE[gb.get_bits_le(5) as usize] as f32;
            }
            // pval = -exp2(val/2048) * scale_bias, evaluated in double.
            let pval = (-((val as f64) / 2048.0).exp2() * scale_bias as f64) as f32;
            for _ in 0..NELLY_BAND_SIZES[i] {
                buf[bi] = val;
                pows[bi] = pval;
                bi += 1;
            }
        }

        let mut bits = [0i32; BUF_LEN];
        get_sample_bits(&buf, &mut bits);

        for i in 0..2 {
            let mut aptr = [0f32; BUF_LEN];
            let mut gb2 = GetBitContext::init_get_bits(block);
            gb2.skip_bits_long(HEADER_BITS + i as i32 * DETAIL_BITS);
            for j in 0..FILL_LEN {
                if bits[j] <= 0 {
                    aptr[j] = (std::f64::consts::FRAC_1_SQRT_2 * pows[j] as f64) as f32;
                    if self.lfg.get() & 1 != 0 {
                        aptr[j] = -aptr[j];
                    }
                } else {
                    let v = gb2.get_bits_le(bits[j]) as usize;
                    aptr[j] = NELLY_DEQUANT[((1usize << bits[j]) - 1) + v] * pows[j];
                }
            }

            self.imdct.inverse(&mut self.imdct_out, &aptr);

            // vector_fmul_window(aptr, prev + 64, out, ff_sine_128, 64)
            let win = &self.sine128;
            let base = i * BUF_LEN;
            for k in 0..64usize {
                let j = 63 - k;
                audio[base + k] =
                    self.imdct_prev[64 + k] * win[127 - k] - self.imdct_out[j] * win[k];
                audio[base + 64 + j] =
                    self.imdct_prev[64 + k] * win[k] + self.imdct_out[j] * win[127 - k];
            }
            self.imdct_prev = self.imdct_out;
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let blocks = data.len() / BLOCK_LEN;
        if blocks == 0 || blocks > i32::MAX as usize / (2 * BUF_LEN) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut samples = vec![0f32; 2 * BUF_LEN * blocks];
        for b in 0..blocks {
            self.decode_block(
                &data[b * BLOCK_LEN..(b + 1) * BLOCK_LEN],
                &mut samples[b * 2 * BUF_LEN..],
            );
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("flt");
        frame.nb_samples = samples.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for NellymoserDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.sample_rate <= 0 {
            return Err(-22);
        }
        // decode_init: av_lfg_init(&s->random_state, 0) and a fresh imdct state.
        self.lfg = AvLfg::init(0);
        self.imdct_prev = [0.0; BUF_LEN];
        self.imdct_out = [0.0; BUF_LEN];
        // ff_init_ff_sine_windows(7): sinf((i+0.5)*(M_PI/(2*n))) with the
        // argument computed in double and converted to float.
        self.sine128 = (0..BUF_LEN)
            .map(|i| {
                let arg =
                    ((i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * BUF_LEN as f64))) as f32;
                arg.sin()
            })
            .collect();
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
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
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

    fn tabs() -> TxTabs {
        TxTabs {
            t8: sr_tab(8),
            t16: sr_tab(16),
            t32: sr_tab(32),
            t64: sr_tab(64),
        }
    }

    fn probe_input(n: usize) -> Vec<Cx> {
        (0..n)
            .map(|i| Cx {
                re: ((i * 37 + 11) % 23) as f32 * 0.125 - 1.0,
                im: ((i * 53 + 7) % 19) as f32 * 0.25 - 2.0,
            })
            .collect()
    }

    fn naive_fft(x: &[Cx]) -> Vec<Cx> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let mut re = 0f64;
                let mut im = 0f64;
                for (j, v) in x.iter().enumerate() {
                    let ang = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                    re += v.re as f64 * ang.cos() - v.im as f64 * ang.sin();
                    im += v.re as f64 * ang.sin() + v.im as f64 * ang.cos();
                }
                Cx { re: re as f32, im: im as f32 }
            })
            .collect()
    }

    /// An SR FFT codelet expects its input pre-shuffled by the split-radix
    /// revtab; with that permutation the output is the natural-order DFT.
    #[test]
    fn fft64_matches_dft() {
        let tabs = tabs();
        let x = probe_input(64);
        let mut z = [Cx::default(); 64];
        for (i, v) in z.iter_mut().enumerate() {
            *v = x[((-split_radix_permutation(i as i32, 64, 0)) & 63) as usize];
        }
        let want = naive_fft(&x);
        fft64_ns(&mut z, &tabs);
        for i in 0..64 {
            let e = ((z[i].re - want[i].re).powi(2) + (z[i].im - want[i].im).powi(2)).sqrt();
            assert!(e < 1e-4, "fft bin {i}: got {:?} want {:?}", z[i], want[i]);
        }
    }

    /// `ff_tx_mdct_naive_inv` (the reference av_tx MDCT) in f64.
    fn naive_imdct(x: &[f32; BUF_LEN]) -> [f32; BUF_LEN] {
        let len = BUF_LEN / 2;
        let len2 = BUF_LEN;
        let phase = std::f64::consts::PI / (4.0 * len2 as f64);
        let mut out = [0f32; BUF_LEN];
        for i in 0..len {
            let i_d = phase * (4 * len - 2 * i - 1) as f64;
            let i_u = phase * (3 * len2 + 2 * i + 1) as f64;
            let mut sum_d = 0f64;
            let mut sum_u = 0f64;
            for (j, v) in x.iter().enumerate() {
                let a = (2 * j + 1) as f64;
                sum_d += (a * i_d).cos() * *v as f64;
                sum_u += (a * i_u).cos() * *v as f64;
            }
            out[i] = sum_d as f32;
            out[i + len] = -(sum_u as f32);
        }
        out
    }

    #[test]
    fn mdct_matches_naive() {
        let mdct = Mdct128::new();
        let mut x = [0f32; BUF_LEN];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 29 + 3) % 17) as f32 * 0.0625 - 0.5;
        }
        let mut got = [0f32; BUF_LEN];
        mdct.inverse(&mut got, &x);
        let want = naive_imdct(&x);
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        for i in 0..BUF_LEN {
            let e = (got[i] - want[i]).abs();
            assert!(e < 1e-4 * peak, "bin {i}: got {} want {}", got[i], want[i]);
        }
    }
}
