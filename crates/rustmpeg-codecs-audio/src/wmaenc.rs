//! WMA v1/v2 encoder - literal port of `libavcodec/wmaenc.c` plus the
//! encoder-relevant parts of `libavcodec/wma.c` (release/9.1).
//!
//! The forward transform is the exact `av_tx` FLOAT MDCT from
//! `libavutil/tx_template.c` (`ff_tx_mdct_fwd`, scale 1.0) using the
//! split-radix power-of-two FFT codelets, ported operation by operation in
//! f32. Only the fixed-block-length, exponent-VLC, no-bit-reservoir
//! configuration is reachable: `encode_init` hard-codes `flags2 = 1`, and
//! `use_variable_block_len` is always 0 for the encoders.
//!
//! Traps carried over from C:
//! - `WMACoef` is `float`; `lrint()` stores an integral float and the later
//!   `int level = *ptr` truncates it.
//! - `mult` is a float: the `ff_exp10` result is rounded to f32 before the
//!   per-coefficient division.
//! - `total_gain` is searched with the exact bisection in `encode_superframe`;
//!   the packet is padded with `'N'` bytes to `block_align`.
//! - The `AudioFrameQueue` decides whether a NULL frame produces a packet:
//!   one is emitted only while delayed samples remain.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::unnecessary_wraps
)]

#[path = "wma_tables.rs"]
mod tables;

use tables::*;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_WMAV1, AV_CODEC_ID_WMAV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_FLTP};
use std::collections::VecDeque;

const BLOCK_MIN_BITS: i32 = 7;
const MAX_CODED_SUPERFRAME_SIZE: usize = 32768;
const MAX_CHANNELS: usize = 2;
const M_LOG2_10: f64 = 3.321_928_094_887_362_347_87;

const AVERROR_EINVAL: i32 = -22;

/// `ff_wma_get_frame_len_bits` (wma_common.c).
fn wma_get_frame_len_bits(sample_rate: i32, version: i32) -> i32 {
    if sample_rate <= 16000 {
        9
    } else if sample_rate <= 22050 || (sample_rate <= 32000 && version == 1) {
        10
    } else if sample_rate <= 48000 || version < 3 {
        11
    } else if sample_rate <= 96000 {
        12
    } else {
        13
    }
}

/// `ff_exp10(x)` = exp2(log2(10) * x) (double).
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
}

/// `av_log2(x)`: floor(log2(x)) for x > 0, 0 otherwise.
fn av_log2(x: i32) -> i32 {
    if x <= 0 {
        0
    } else {
        31 - (x as u32).leading_zeros() as i32
    }
}

/// `ff_wma_total_gain_to_bits` (wma.c).
fn wma_total_gain_to_bits(total_gain: i32) -> i32 {
    if total_gain < 15 {
        13
    } else if total_gain < 32 {
        12
    } else if total_gain < 40 {
        11
    } else if total_gain < 45 {
        10
    } else {
        9
    }
}

/// C `lrint()`: round to nearest, ties to even (default rounding mode),
/// returning a 32-bit integer.
fn lrint(x: f64) -> i32 {
    x.round_ties_even() as i32
}

// ---------------------------------------------------------------------------
// Big-endian bit writer (put_bits.h, default BITSTREAM_WRITER_BE)
// ---------------------------------------------------------------------------

struct BitWriterBe {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriterBe {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            nbits: 0,
        }
    }

    fn put_bits(&mut self, n: i32, v: u32) {
        if n <= 0 {
            return;
        }
        let n = n as u32;
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        self.acc = (self.acc << n) | (v & mask) as u64;
        self.nbits += n;
        while self.nbits >= 8 {
            self.out.push((self.acc >> (self.nbits - 8)) as u8);
            self.nbits -= 8;
        }
        self.acc &= (1u64 << self.nbits) - 1;
    }

    /// `align_put_bits()`: pad with zero bits to the next byte.
    fn align(&mut self) {
        if self.nbits > 0 {
            self.out.push((self.acc << (8 - self.nbits)) as u8);
            self.nbits = 0;
            self.acc = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// av_tx FLOAT MDCT forward (tx_template.c / tx_float.c), generic power of two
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
    t[0] = z[a2].re * wre - z[a2].im * (-wim);
    t[1] = z[a2].re * (-wim) + z[a2].im * wre;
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

fn fft8_ns(z: &mut [Cx], o: usize, tabs: &Tabs) {
    let cos8_1 = tabs.t[8][1];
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

fn fft16_ns(z: &mut [Cx], o: usize, tabs: &Tabs) {
    let t16 = &tabs.t[16];
    let cos1 = t16[1];
    let cos2 = t16[2];
    let cos3 = t16[3];
    fft8_ns(z, o, tabs);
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

macro_rules! fft_stage {
    ($name:ident, $half:ident, $quarter:ident, $len:expr) => {
        fn $name(z: &mut [Cx], o: usize, tabs: &Tabs) {
            $half(z, o, tabs);
            $quarter(z, o + $len / 2, tabs);
            $quarter(z, o + $len * 3 / 4, tabs);
            sr_combine(z, o, &tabs.t[$len], $len / 8);
        }
    };
}

fft_stage!(fft32_ns, fft16_ns, fft8_ns, 32);
fft_stage!(fft64_ns, fft32_ns, fft16_ns, 64);
fft_stage!(fft128_ns, fft64_ns, fft32_ns, 128);
fft_stage!(fft256_ns, fft128_ns, fft64_ns, 256);
fft_stage!(fft512_ns, fft256_ns, fft128_ns, 512);
fft_stage!(fft1024_ns, fft512_ns, fft256_ns, 1024);

/// Dispatch to the split-radix codelet matching `z.len()`.
fn fft_ns(z: &mut [Cx], tabs: &Tabs) {
    match z.len() {
        2 => {
            let a = z[0];
            let b = z[1];
            z[0] = Cx {
                re: a.re + b.re,
                im: a.im + b.im,
            };
            z[1] = Cx {
                re: a.re - b.re,
                im: a.im - b.im,
            };
        }
        4 => fft4_ns(z, 0),
        8 => fft8_ns(z, 0, tabs),
        16 => fft16_ns(z, 0, tabs),
        32 => fft32_ns(z, 0, tabs),
        64 => fft64_ns(z, 0, tabs),
        128 => fft128_ns(z, 0, tabs),
        256 => fft256_ns(z, 0, tabs),
        512 => fft512_ns(z, 0, tabs),
        1024 => fft1024_ns(z, 0, tabs),
        n => panic!("unsupported FFT size {n}"),
    }
}

/// `SR_TABLE(len)` tables, indexed by transform length.
struct Tabs {
    t: Vec<Vec<f32>>,
}

impl Tabs {
    fn new(max_log2: u32) -> Self {
        let mut t = vec![Vec::new(); (1 << max_log2) + 1];
        for b in 3..=max_log2 {
            let len = 1usize << b;
            let mut tab = vec![0f32; len / 4 + 1];
            let freq = 2.0 * std::f64::consts::PI / len as f64;
            for (i, v) in tab.iter_mut().enumerate().take(len / 4) {
                *v = ((i as f64) * freq).cos() as f32;
            }
            t[len] = tab;
        }
        Self { t }
    }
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

/// Forward MDCT of length `n` (`ff_tx_mdct_fwd`, scale 1.0).
struct Mdct {
    n: usize,
    exp: Vec<Cx>,
    map: Vec<usize>,
    tabs: Tabs,
}

impl Mdct {
    fn new(n: usize) -> Self {
        let tabs = Tabs::new((n / 2).ilog2().max(3));
        let half = n / 2;
        let mut map = vec![0usize; half];
        for i in 0..half {
            let p =
                ((-split_radix_permutation(i as i32, half as i32, 0)) & (half as i32 - 1)) as usize;
            map[p] = i;
        }
        let mut exp = vec![Cx::default(); half];
        for (i, e) in exp.iter_mut().enumerate() {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + 0.125) / half as f64;
            e.re = alpha.cos() as f32;
            e.im = alpha.sin() as f32;
        }
        Self { n, exp, map, tabs }
    }

    /// `n` inputs -> `n/2` outputs.
    fn forward(&self, src: &[f32], dst: &mut [f32]) {
        let len2 = self.n / 2;
        let len4 = self.n / 4;
        let len3 = len2 * 3;
        let mut z = vec![Cx::default(); len2];

        for i in 0..len2 {
            let k = 2 * i;
            let idx = self.map[i];
            let (tmp_re, tmp_im);
            if k < len2 {
                tmp_re = -src[len2 + k] + src[len2 - 1 - k];
                tmp_im = -src[len3 + k] + -src[len3 - 1 - k];
            } else {
                tmp_re = -src[len2 + k] + -src[5 * len2 - 1 - k];
                tmp_im = src[k - len2] + -src[len3 - 1 - k];
            }
            z[idx].im = tmp_re * self.exp[i].re - tmp_im * self.exp[i].im;
            z[idx].re = tmp_re * self.exp[i].im + tmp_im * self.exp[i].re;
        }

        fft_ns(&mut z, &self.tabs);

        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let src1 = z[i1];
            let src0 = z[i0];
            dst[2 * i1 + 1] = src0.re * self.exp[i0].im - src0.im * self.exp[i0].re;
            dst[2 * i0] = src0.re * self.exp[i0].re + src0.im * self.exp[i0].im;
            dst[2 * i0 + 1] = src1.re * self.exp[i1].im - src1.im * self.exp[i1].re;
            dst[2 * i1] = src1.re * self.exp[i1].re + src1.im * self.exp[i1].im;
        }
    }
}

// ---------------------------------------------------------------------------
// Coefficient VLC metadata (wma.c init_coef_vlc)
// ---------------------------------------------------------------------------

fn coef_tables(idx: usize) -> (&'static [u32], &'static [u8], &'static [u16]) {
    match idx {
        0 => (&COEF0_HUFFCODES, &COEF0_HUFFBITS, &LEVELS0),
        1 => (&COEF1_HUFFCODES, &COEF1_HUFFBITS, &LEVELS1),
        2 => (&COEF2_HUFFCODES, &COEF2_HUFFBITS, &LEVELS2),
        3 => (&COEF3_HUFFCODES, &COEF3_HUFFBITS, &LEVELS3),
        4 => (&COEF4_HUFFCODES, &COEF4_HUFFBITS, &LEVELS4),
        _ => (&COEF5_HUFFCODES, &COEF5_HUFFBITS, &LEVELS5),
    }
}

/// Encoder view of one `CoefVLCTable` plus the `int_table` built by
/// `init_coef_vlc`.
struct CoefVlc {
    n: usize,
    max_level: usize,
    huffcodes: &'static [u32],
    huffbits: &'static [u8],
    levels: &'static [u16],
    int_table: Vec<u16>,
}

fn init_coef_vlc(idx: usize) -> CoefVlc {
    let (huffcodes, huffbits, levels) = coef_tables(idx);
    let n = huffbits.len();
    let mut int_table = Vec::new();
    let mut i = 2usize;
    let mut k = 0usize;
    while i < n {
        int_table.push(i as u16);
        let l = levels[k] as usize;
        k += 1;
        i += l;
    }
    CoefVlc {
        n,
        max_level: levels.len(),
        huffcodes,
        huffbits,
        levels,
        int_table,
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// Decoder-facing parameters that the encoder init also computes.
struct WmaParams {
    version: i32,
    channels: usize,
    frame_len_bits: i32,
    frame_len: usize,
    block_align: i32,
    use_noise_coding: bool,
    use_exp_vlc: bool,
    coefs_start: i32,
    coefs_end: i32,
    exponent_bands: Vec<u16>,
    exponent_high_sizes: usize,
    coef_vlc: [CoefVlc; 2],
}

impl WmaParams {
    /// `ff_wma_init` restricted to the encoder configuration: flags2 = 1,
    /// `use_variable_block_len = 0`.
    fn init(par: &AVCodecParameters) -> Result<Self, i32> {
        let version = if par.codec_id == AV_CODEC_ID_WMAV1 {
            1
        } else {
            2
        };
        let channels = par.ch_layout.nb_channels;
        let sample_rate = par.sample_rate;
        let bit_rate = par.bit_rate as i32;
        if sample_rate > 50000 || channels > 2 || channels <= 0 || bit_rate <= 0 || sample_rate <= 0
        {
            return Err(-1);
        }
        let channels = channels as usize;

        let frame_len_bits = wma_get_frame_len_bits(sample_rate, version);
        let frame_len = 1usize << frame_len_bits;

        // Rate-dependent parameters.
        let mut use_noise_coding = true;
        let mut high_freq = sample_rate as f32 * 0.5;
        let mut sample_rate1 = sample_rate;
        if version == 2 {
            if sample_rate1 >= 44100 {
                sample_rate1 = 44100;
            } else if sample_rate1 >= 22050 {
                sample_rate1 = 22050;
            } else if sample_rate1 >= 16000 {
                sample_rate1 = 16000;
            } else if sample_rate1 >= 11025 {
                sample_rate1 = 11025;
            } else if sample_rate1 >= 8000 {
                sample_rate1 = 8000;
            }
        }
        let bps = bit_rate as f32 / (channels as f32 * sample_rate as f32);
        let byte_offset_bits = av_log2((bps * frame_len as f32 / 8.0 + 0.5) as i32) + 2;
        if byte_offset_bits + 3 > 25 {
            return Err(-116); // AVERROR_PATCHWELCOME
        }
        let mut bps1 = bps;
        if channels == 2 {
            bps1 = bps * 1.6;
        }
        if sample_rate1 == 44100 {
            if bps1 >= 0.61 {
                use_noise_coding = false;
            } else {
                high_freq *= 0.4;
            }
        } else if sample_rate1 == 22050 {
            if bps1 >= 1.16 {
                use_noise_coding = false;
            } else if bps1 >= 0.72 {
                high_freq *= 0.7;
            } else {
                high_freq *= 0.6;
            }
        } else if sample_rate1 == 16000 {
            if bps > 0.5 {
                high_freq *= 0.5;
            } else {
                high_freq *= 0.3;
            }
        } else if sample_rate1 == 11025 {
            high_freq *= 0.7;
        } else if sample_rate1 == 8000 {
            if bps <= 0.625 {
                high_freq *= 0.5;
            } else if bps > 0.75 {
                use_noise_coding = false;
            } else {
                high_freq *= 0.65;
            }
        } else if bps >= 0.8 {
            high_freq *= 0.75;
        } else if bps >= 0.6 {
            high_freq *= 0.6;
        } else {
            high_freq *= 0.5;
        }

        // Scale factor band sizes (nb_block_sizes == 1).
        let coefs_start = if version == 1 { 3 } else { 0 };
        let block_len = frame_len;
        let mut exponent_bands = vec![0u16; 25];
        let exponent_sizes;
        if version == 1 {
            let mut lpos = 0usize;
            let mut i = 0usize;
            while i < 25 {
                let a = CRITICAL_FREQS[i] as i64;
                let b = sample_rate as i64;
                let mut pos = ((block_len as i64 * 2 * a) + (b >> 1)) / b;
                if pos > block_len as i64 {
                    pos = block_len as i64;
                }
                exponent_bands[i] = (pos - lpos as i64) as u16;
                if pos >= block_len as i64 {
                    i += 1;
                    break;
                }
                lpos = pos as usize;
                i += 1;
            }
            exponent_sizes = i;
        } else {
            let a = frame_len_bits - BLOCK_MIN_BITS;
            let table: Option<&[u8]> = if (0..3).contains(&a) {
                let base = a as usize * 25;
                if sample_rate >= 44100 {
                    Some(&EXPONENT_BAND_44100[base..base + 25])
                } else if sample_rate >= 32000 {
                    Some(&EXPONENT_BAND_32000[base..base + 25])
                } else if sample_rate >= 22050 {
                    Some(&EXPONENT_BAND_22050[base..base + 25])
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(table) = table {
                let n = table[0] as usize;
                for i in 0..n {
                    exponent_bands[i] = table[i + 1] as u16;
                }
                exponent_sizes = n;
            } else {
                let mut j = 0usize;
                let mut lpos = 0usize;
                for i in 0..25 {
                    let a = CRITICAL_FREQS[i] as i64;
                    let b = sample_rate as i64;
                    let mut pos = ((block_len as i64 * 2 * a) + (b << 1)) / (4 * b);
                    pos <<= 2;
                    if pos > block_len as i64 {
                        pos = block_len as i64;
                    }
                    if pos > lpos as i64 {
                        exponent_bands[j] = (pos - lpos as i64) as u16;
                        j += 1;
                    }
                    if pos >= block_len as i64 {
                        break;
                    }
                    lpos = pos as usize;
                }
                exponent_sizes = j;
            }
        }

        let coefs_end = (frame_len - (frame_len * 9) / 100) as i32;
        let high_band_start =
            ((block_len as f64 * 2.0 * high_freq as f64) / sample_rate as f64 + 0.5) as i32;
        let mut exponent_high_bands = Vec::new();
        let mut pos = 0i32;
        for i in 0..exponent_sizes {
            let start0 = pos;
            pos += exponent_bands[i] as i32;
            let end0 = pos;
            let start = start0.max(high_band_start);
            let end = end0.min(coefs_end);
            if end > start {
                exponent_high_bands.push(end - start);
            }
        }
        let exponent_high_sizes = exponent_high_bands.len();

        // Coefficient VLC selection.
        let mut coef_vlc_table = 2usize;
        if sample_rate >= 32000 {
            if bps1 < 0.72 {
                coef_vlc_table = 0;
            } else if bps1 < 1.16 {
                coef_vlc_table = 1;
            }
        }
        let coef_vlc = [
            init_coef_vlc(coef_vlc_table * 2),
            init_coef_vlc(coef_vlc_table * 2 + 1),
        ];

        let block_align = (bit_rate as i64 * frame_len as i64 / (sample_rate as i64 * 8))
            .min(MAX_CODED_SUPERFRAME_SIZE as i64) as i32;

        Ok(Self {
            version,
            channels,
            frame_len_bits,
            frame_len,
            block_align,
            use_noise_coding,
            use_exp_vlc: true,
            coefs_start,
            coefs_end,
            exponent_bands,
            exponent_high_sizes,
            coef_vlc,
        })
    }
}

/// `ff_init_ff_sine_windows(n)`: `sin((i + 0.5) * pi / (2 * (1 << n)))`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|x| {
            let arg = (x as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64));
            (arg as f32).sin()
        })
        .collect()
}

/// `WMACodecContext` fields used by the encoder.
pub struct WmaEncoder {
    p: Option<WmaParams>,
    frame_len_bits: i32,
    frame_len: usize,
    block_len_bits: i32,
    block_len: usize,
    ms_stereo: bool,
    window: Vec<f32>,
    mdct: Option<Mdct>,
    /// `frame_out[ch]`: overlap memory, two window lengths.
    frame_out: Vec<Vec<f32>>,
    output: Vec<f32>,
    coefs: Vec<Vec<f32>>,
    coefs1: Vec<Vec<i32>>,
    exponents: Vec<Vec<f32>>,
    max_exponent: Vec<f32>,
    channel_coded: [bool; MAX_CHANNELS],
    /// Bitstream of the most recent successful gain attempt.
    last_block: Vec<u8>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for WmaEncoder {
    fn default() -> Self {
        Self {
            p: None,
            frame_len_bits: 0,
            frame_len: 0,
            block_len_bits: 0,
            block_len: 0,
            ms_stereo: false,
            window: Vec::new(),
            mdct: None,
            frame_out: Vec::new(),
            output: Vec::new(),
            coefs: Vec::new(),
            coefs1: Vec::new(),
            exponents: Vec::new(),
            max_exponent: vec![1.0; MAX_CHANNELS],
            channel_coded: [false; MAX_CHANNELS],
            last_block: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl WmaEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->frame_size`.
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_len as i32
    }

    /// `avctx->block_align`.
    #[must_use]
    pub fn block_align(&self) -> i32 {
        self.p.as_ref().map_or(0, |p| p.block_align)
    }

    /// `apply_window_and_mdct()` (release/9.1: in-place `frame_out`).
    fn apply_window_and_mdct(&mut self, frame: &AVFrame) -> Result<(), i32> {
        let p = self.p.as_ref().ok_or(AVERROR_EINVAL)?;
        let channels = p.channels;
        let window_len = 1usize << self.block_len_bits;
        let len = (frame.nb_samples.max(0) as usize).min(window_len);
        let n = 2.0 * 32768.0 / window_len as f32;

        let Self {
            window,
            frame_out,
            output,
            coefs,
            mdct,
            ..
        } = self;

        for ch in 0..channels {
            let win = &window[..];
            let fo = &mut frame_out[ch];
            let plane = frame.plane(ch);

            // memcpy(output, frame_out[ch], window_len)
            output[..window_len].copy_from_slice(&fo[..window_len]);
            // vector_fmul_scalar(frame_out[ch], audio[ch], n, len)
            for i in 0..len {
                let b = i * 4;
                fo[i] = f32::from_le_bytes([
                    plane.get(b).copied().unwrap_or(0),
                    plane.get(b + 1).copied().unwrap_or(0),
                    plane.get(b + 2).copied().unwrap_or(0),
                    plane.get(b + 3).copied().unwrap_or(0),
                ]) * n;
            }
            // vector_fmul_reverse(output + window_len, frame_out[ch], win, len)
            for i in 0..len {
                output[window_len + i] = fo[len - 1 - i] * win[i];
            }
            // vector_fmul(frame_out[ch], frame_out[ch], win, len)
            for i in 0..len {
                fo[i] *= win[i];
            }
            if let Some(mdct) = mdct.as_ref() {
                mdct.forward(output, &mut coefs[ch]);
            }
            if !coefs[ch][0].is_finite() {
                return Err(AVERROR_EINVAL);
            }
        }
        Ok(())
    }

    /// `init_exp()`.
    fn init_exp(&mut self, ch: usize, exp_param: &[i32], bands: &[u16]) {
        let q_end = self.block_len;
        let mut q = 0usize;
        let mut max_scale = 0f32;
        let mut ei = 0usize;
        let mut bi = 0usize;
        while q < q_end {
            let v = ff_exp10(exp_param[ei.min(exp_param.len() - 1)] as f64 * (1.0 / 16.0)) as f32;
            ei += 1;
            if v > max_scale {
                max_scale = v;
            }
            let band = bands.get(bi).copied().unwrap_or(0) as usize;
            bi += 1;
            for _ in 0..band {
                if q < q_end {
                    self.exponents[ch][q] = v;
                    q += 1;
                }
            }
            if band == 0 {
                break;
            }
        }
        self.max_exponent[ch] = max_scale;
    }

    /// `encode_exp_vlc()` with a fixed exponent array.
    fn encode_exp_vlc(&self, pb: &mut BitWriterBe, exp_param: &[i32], version: i32, bands: &[u16]) {
        let q_end = self.block_len;
        let mut q = 0usize;
        let mut ei = 0usize;
        let mut bi = 0usize;
        let mut last_exp;
        if version == 1 {
            last_exp = exp_param[ei];
            ei += 1;
            pb.put_bits(5, (last_exp - 10) as u32);
            q += bands[bi] as usize;
            bi += 1;
        } else {
            last_exp = 36;
        }
        while q < q_end {
            let exp = exp_param[ei.min(exp_param.len() - 1)];
            ei += 1;
            let code = exp - last_exp + 60;
            pb.put_bits(
                AAC_SCALEFACTOR_BITS[code as usize] as i32,
                AAC_SCALEFACTOR_CODE[code as usize],
            );
            q += bands.get(bi).copied().unwrap_or(0) as usize;
            bi += 1;
            last_exp = exp;
            if bi > bands.len() {
                break;
            }
        }
    }

    /// `encode_block()`. Returns the aligned bitstream on success; upstream
    /// returns a negative value when the block cannot be represented.
    fn encode_block(&mut self, total_gain: i32) -> Result<Vec<u8>, i32> {
        let (channels, version, frame_len_bits, block_align, use_noise_coding, use_exp_vlc) = {
            let p = self.p.as_ref().ok_or(AVERROR_EINVAL)?;
            (
                p.channels,
                p.version,
                p.frame_len_bits,
                p.block_align,
                p.use_noise_coding,
                p.use_exp_vlc,
            )
        };
        let (coefs_end, coefs_start, exponent_high_sizes, bands) = {
            let p = self.p.as_ref().unwrap();
            (
                p.coefs_end,
                p.coefs_start,
                p.exponent_high_sizes,
                p.exponent_bands.clone(),
            )
        };

        self.block_len_bits = self.frame_len_bits;
        self.block_len = 1usize << self.block_len_bits;

        let nb_coefs = (coefs_end - coefs_start) as usize;
        let n4 = self.block_len / 2;
        let mut mdct_norm = 1.0f32 / n4 as f32;
        if version == 1 {
            mdct_norm *= (n4 as f32).sqrt();
        }

        let mut pb = BitWriterBe::new((block_align as usize).max(64));

        if channels == 2 {
            pb.put_bits(1, u32::from(self.ms_stereo));
        }

        const FIXED_EXP: [i32; 25] = [20; 25];
        for ch in 0..channels {
            self.channel_coded[ch] = true;
            self.init_exp(ch, &FIXED_EXP, &bands);
        }

        for ch in 0..channels {
            if self.channel_coded[ch] {
                let max_exp = self.max_exponent[ch];
                let mut mult = (ff_exp10(total_gain as f64 * 0.05) / max_exp as f64) as f32;
                mult *= mdct_norm;
                for i in 0..nb_coefs {
                    let c = self.coefs[ch][coefs_start as usize + i];
                    let t = c / (self.exponents[ch][i] * mult);
                    let td = t as f64;
                    if td < -32768.0 || td > 32767.0 {
                        return Err(1);
                    }
                    self.coefs1[ch][i] = lrint(td);
                }
            }
        }

        let mut v = 0u32;
        for ch in 0..channels {
            let a = u32::from(self.channel_coded[ch]);
            pb.put_bits(1, a);
            v |= a;
        }
        if v == 0 {
            pb.align();
            return Ok(pb.out);
        }

        let mut v = total_gain - 1;
        while v >= 127 {
            pb.put_bits(7, 127);
            v -= 127;
        }
        pb.put_bits(7, v as u32);

        let coef_nb_bits = wma_total_gain_to_bits(total_gain);

        if use_noise_coding {
            for ch in 0..channels {
                if self.channel_coded[ch] {
                    for _ in 0..exponent_high_sizes {
                        pb.put_bits(1, 0);
                    }
                }
            }
        }

        let parse_exponents = 1;
        if self.block_len_bits != frame_len_bits {
            pb.put_bits(1, parse_exponents);
        }
        if parse_exponents != 0 && use_exp_vlc {
            for ch in 0..channels {
                if self.channel_coded[ch] {
                    self.encode_exp_vlc(&mut pb, &FIXED_EXP, version, &bands);
                }
            }
        }

        for ch in 0..channels {
            if self.channel_coded[ch] {
                let tindex = usize::from(ch == 1 && self.ms_stereo);
                let vlcs = &self.p.as_ref().unwrap().coef_vlc[tindex];
                let mut run = 0i32;
                for i in 0..nb_coefs {
                    let level = self.coefs1[ch][i];
                    if level != 0 {
                        let abs_level = level.unsigned_abs() as usize;
                        let mut code = 0usize;
                        if abs_level <= vlcs.max_level
                            && (run as usize)
                                < vlcs.levels.get(abs_level - 1).copied().unwrap_or(0) as usize
                        {
                            code = run as usize + vlcs.int_table[abs_level - 1] as usize;
                        }
                        if code >= vlcs.n {
                            return Err(1);
                        }
                        pb.put_bits(vlcs.huffbits[code] as i32, vlcs.huffcodes[code]);
                        if code == 0 {
                            if (1i32 << coef_nb_bits) <= abs_level as i32 {
                                return Err(1);
                            }
                            pb.put_bits(coef_nb_bits, abs_level as u32);
                            pb.put_bits(frame_len_bits, run as u32);
                        }
                        pb.put_bits(1, u32::from(level < 0));
                        run = 0;
                    } else {
                        run += 1;
                    }
                }
                if run > 0 {
                    pb.put_bits(vlcs.huffbits[1] as i32, vlcs.huffcodes[1]);
                }
            }
            if version == 1 && channels >= 2 {
                pb.align();
            }
        }
        pb.align();
        Ok(pb.out)
    }

    /// `encode_superframe()` (release/9.1: one packet per input frame, no
    /// delay/flush packet and no AudioFrameQueue).
    fn encode_superframe(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        let (channels, block_align) = match &self.p {
            Some(p) => (p.channels, p.block_align),
            None => return Err(AVERROR_EINVAL),
        };

        self.block_len_bits = self.frame_len_bits;
        self.block_len = 1usize << self.block_len_bits;

        self.apply_window_and_mdct(frame)?;

        if self.ms_stereo && channels == 2 {
            let (a_ch, b_ch) = self.coefs.split_at_mut(1);
            let a = &mut a_ch[0];
            let b = &mut b_ch[0];
            for i in 0..self.block_len {
                let x = a[i] * 0.5;
                let y = b[i] * 0.5;
                a[i] = x + y;
                b[i] = x - y;
            }
        }

        // Gain search, exactly as upstream.
        let mut total_gain = 128i32;
        let mut error = i32::MAX;
        let mut i = 64i32;
        while i != 0 {
            match self.encode_block(total_gain - i) {
                Ok(d) => {
                    error = d.len() as i32 - block_align;
                    self.last_block = d;
                }
                Err(_) => error = i32::MAX,
            }
            if error <= 0 {
                total_gain -= i;
            }
            i >>= 1;
        }
        while total_gain <= 128 && error > 0 {
            match self.encode_block(total_gain) {
                Ok(d) => {
                    error = d.len() as i32 - block_align;
                    self.last_block = d;
                }
                Err(_) => error = i32::MAX,
            }
            total_gain += 1;
        }
        if error > 0 {
            return Err(AVERROR_EINVAL);
        }

        let mut data = std::mem::take(&mut self.last_block);
        data.resize(block_align as usize, b'N');
        Ok(AVPacket::new(&data))
    }
}

impl Encoder for WmaEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_SAMPLE_FMT_FLTP {
            return Err(AVERROR_EINVAL);
        }
        if !matches!(par.codec_id, AV_CODEC_ID_WMAV1 | AV_CODEC_ID_WMAV2) {
            return Err(AVERROR_EINVAL);
        }
        // encode_init checks these before ff_wma_init.
        if par.sample_rate > 48000 || par.bit_rate < 24_000 {
            return Err(AVERROR_EINVAL);
        }
        let p = WmaParams::init(par)?;
        let channels = p.channels;
        let frame_len = p.frame_len;
        self.frame_len_bits = p.frame_len_bits;
        self.frame_len = frame_len;
        self.block_len_bits = p.frame_len_bits;
        self.block_len = frame_len;
        self.ms_stereo = channels == 2;
        self.window = sine_window(frame_len);
        self.mdct = Some(Mdct::new(frame_len));
        self.frame_out = vec![vec![0.0; 2 * frame_len]; channels];
        self.output = vec![0.0; 2 * frame_len];
        self.coefs = vec![vec![0.0; frame_len]; channels];
        self.coefs1 = vec![vec![0; frame_len]; channels];
        self.exponents = vec![vec![0.0; frame_len]; channels];
        self.max_exponent = vec![1.0; MAX_CHANNELS];
        self.p = Some(p);
        self.last_block.clear();
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened && frame.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.flushed {
            return Ok(());
        }
        match frame {
            Some(f) => {
                let p = self.encode_superframe(f)?;
                self.queue.push_back(p);
                Ok(())
            }
            None => {
                // No AV_CODEC_CAP_DELAY upstream: draining emits nothing.
                self.flushed = true;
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
        match self.p.as_ref() {
            Some(p) if p.version == 1 => AV_CODEC_ID_WMAV1,
            _ => AV_CODEC_ID_WMAV2,
        }
    }

    fn name(&self) -> &'static str {
        "wma"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_mdct_fwd(src: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        let phase = std::f64::consts::PI / (4.0 * n as f64);
        for (i, o) in out.iter_mut().enumerate() {
            let mut sum = 0f64;
            for (j, s) in src.iter().enumerate() {
                let a = (2 * j + 1 + n) * (2 * i + 1);
                sum += *s as f64 * (a as f64 * phase).cos();
            }
            *o = sum as f32;
        }
        out
    }

    #[test]
    fn mdct_forward_matches_naive() {
        for n in [128usize, 256, 512] {
            let mdct = Mdct::new(n);
            let mut src = vec![0f32; 2 * n];
            for (i, v) in src.iter_mut().enumerate() {
                *v = ((i * 29 + 3) % 17) as f32 * 0.0625 - 0.5;
            }
            let mut got = vec![0f32; n];
            mdct.forward(&src, &mut got);
            let want = naive_mdct_fwd(&src, n);
            let peak = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            for i in 0..n {
                let e = (got[i] - want[i]).abs();
                assert!(
                    e < 2e-4 * peak,
                    "n={n} bin {i}: got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn bit_writer_is_msb_first() {
        let mut w = BitWriterBe::new(4);
        w.put_bits(3, 0b101);
        w.put_bits(5, 0b10001);
        w.put_bits(8, 0xA5);
        w.align();
        assert_eq!(w.out, vec![0b1011_0001, 0xA5]);
    }
}
