//! Siren decoder - port of siren.c (release/9.1), covering both the
//! Siren 7 / G.722.1 (`siren`) and MSN Siren (`msnsiren`) variants.
//!
//! Output is `AV_SAMPLE_FMT_FLT` (packed float, mono), 320 samples per
//! packet.
//!
//! The inverse MDCT is a literal port of the exact av_tx path the portable
//! C build selects for length 320: `ff_tx_mdct_pfa_5xM_inv` (inline 5-point
//! FFT + 32-point split-radix sub-FFT, `fft32_ns`), including
//! `ff_tx_gen_compound_mapping`, `ff_tx_mdct_gen_exp`, `fft5` and
//! `ff_tx_mdct_pfa_init`'s table initialization. The overlap-add is the C
//! `vector_fmul_window_c`.
//!
//! Two init tables (`standard_deviation`, `window`) are embedded with the
//! exact bit patterns the C init produces: the platform libm's `powf`/`sinf`
//! are not bit-identical to Rust's. Everything else is computed literally.

use crate::siren_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MSNSIREN, AV_CODEC_ID_SIREN};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_FLT,
};
use std::collections::VecDeque;

const FRAME_SIZE: usize = 320;
const REGION_SIZE: usize = 20;

// ---------------------------------------------------------------------------
// MDCT (av_tx float MDCT inverse, portable C codelets)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug)]
struct Cpx {
    re: f32,
    im: f32,
}

/// `CMUL(dre, dim, are, aim, bre, bim)` for floats.
#[inline]
fn cmul(are: f32, aim: f32, bre: f32, bim: f32) -> (f32, f32) {
    (are * bre - aim * bim, are * bim + aim * bre)
}

/// `BF(x, y, a, b)`: `x = a - b`, `y = a + b`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

/// `fft2_ns`.
fn fft2_ns(b: &mut [Cpx]) {
    let (tre, d0re) = bf(b[0].re, b[1].re);
    let (tim, d0im) = bf(b[0].im, b[1].im);
    b[0].re = d0re;
    b[0].im = d0im;
    b[1] = Cpx { re: tre, im: tim };
}

/// `fft4_ns`.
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

/// `BUTTERFLIES(a0, a1, a2, a3)`.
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

/// `fft8_ns`.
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

/// `fft16_ns`.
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
        transform(z, base, o1 + base, o2 + base, o3 + base, cos[cbase], cos[w + 7]);
        transform(z, base + 2, o1 + base + 2, o2 + base + 2, o3 + base + 2, cos[cbase + 2], cos[w + 5]);
        transform(z, base + 4, o1 + base + 4, o2 + base + 4, o3 + base + 4, cos[cbase + 4], cos[w + 3]);
        transform(z, base + 6, o1 + base + 6, o2 + base + 6, o3 + base + 6, cos[cbase + 6], cos[w + 1]);

        transform(z, base + 1, o1 + base + 1, o2 + base + 1, o3 + base + 1, cos[cbase + 1], cos[w + 6]);
        transform(z, base + 3, o1 + base + 3, o2 + base + 3, o3 + base + 3, cos[cbase + 3], cos[w + 4]);
        transform(z, base + 5, o1 + base + 5, o2 + base + 5, o3 + base + 5, cos[cbase + 5], cos[w + 2]);
        transform(z, base + 7, o1 + base + 7, o2 + base + 7, o3 + base + 7, cos[cbase + 7], cos[w]);

        base += 8;
        cbase += 8;
        k += 4;
    }
}

/// `ff_tx_fft##_ns` (split radix, power-of-two lengths).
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

/// `mulinv()` (libavutil/tx.c).
fn mulinv(n: i32, m: i32) -> i32 {
    let n = n % m;
    for x in 1..m {
        if (n * x) % m == 1 {
            return x;
        }
    }
    0
}

/// `fft5` (`DECL_FFT5(fft5, 0, 1, 2, 3, 4)`).
fn fft5(out: &mut [Cpx], base: usize, input: &[Cpx; 5], stride: usize, tab: &[f32; 12]) {
    let dc = input[0];
    let (t1im, t0re) = bf(input[1].re, input[4].re);
    let (t1re, t0im) = bf(input[1].im, input[4].im);
    let (t3im, t2re) = bf(input[2].re, input[3].re);
    let (t3re, t2im) = bf(input[2].im, input[3].im);

    out[base].re = dc.re + t0re + t2re;
    out[base].im = dc.im + t0im + t2im;

    // SMUL(t[4].re, t[0].re, tab[0], tab[2], t[2].re, t[0].re);
    let (t4re, t0re) = (tab[0] * t2re - tab[2] * t0re, tab[0] * t0re - tab[2] * t2re);
    // SMUL(t[4].im, t[0].im, tab[0], tab[2], t[2].im, t[0].im);
    let (t4im, t0im) = (tab[0] * t2im - tab[2] * t0im, tab[0] * t0im - tab[2] * t2im);
    // CMUL(t[5].re, t[1].re, tab[4], tab[6], t[3].re, t[1].re);
    let (t5re, t1re) = cmul(tab[4], tab[6], t3re, t1re);
    // CMUL(t[5].im, t[1].im, tab[4], tab[6], t[3].im, t[1].im);
    let (t5im, t1im) = cmul(tab[4], tab[6], t3im, t1im);

    let (z00re, z03re) = bf(t0re, t1re);
    let (z00im, z03im) = bf(t0im, t1im);
    let (z02re, z01re) = bf(t4re, t5re);
    let (z02im, z01im) = bf(t4im, t5im);

    out[base + stride].re = dc.re + z03re;
    out[base + stride].im = dc.im + z00im;
    out[base + 2 * stride].re = dc.re + z02re;
    out[base + 2 * stride].im = dc.im + z01im;
    out[base + 3 * stride].re = dc.re + z01re;
    out[base + 3 * stride].im = dc.im + z02im;
    out[base + 4 * stride].re = dc.re + z00re;
    out[base + 4 * stride].im = dc.im + z03im;
}

/// Init-time tables and maps for the Siren IMDCT.
#[derive(Debug)]
struct SirenMdct {
    /// `s->map` first half (in_map), doubled; second half is `out_map`.
    in_map: [usize; 160],
    out_map: [usize; 160],
    /// `s->sub->map` of the 32-point split-radix FFT (scatter direction).
    sub_map: [usize; 32],
    /// `s->exp` (320 entries).
    exp: [Cpx; 320],
    /// Twiddle tables for the 32-point SR FFT, indexed by log2(len).
    tabs: [Vec<f32>; 6],
    /// `s->tmp` (160 complex).
    tmp: [Cpx; 160],
    /// `ff_tx_tab_53`.
    tab53: [f32; 12],
}

impl SirenMdct {
    fn new(scale_d: f64) -> Self {
        let fft_len = 32usize;
        let inv = 1i32;

        // ff_tx_gen_ptwo_revtab (SCATTER).
        let mut sub_map = [0usize; 32];
        for i in 0..fft_len {
            let p = split_radix_permutation(i as i32, fft_len as i32, inv);
            sub_map[(-p & (fft_len as i32 - 1)) as usize] = i;
        }

        // ff_tx_gen_compound_mapping (opts NULL -> GATHER branch, inv=1).
        let n = 5usize;
        let m = 32usize;
        let len = n * m;
        let m_inv = mulinv(m as i32, n as i32) as usize;
        let n_inv = mulinv(n as i32, m as i32) as usize;
        let mut in_map = [0usize; 160];
        let mut out_map = [0usize; 160];
        for j in 0..m {
            for i in 0..n {
                in_map[j * n + i] = (i * m + j * n) % len;
                out_map[(i * m * m_inv + j * n * n_inv) % len] = i * m + j;
            }
        }
        // inv: reverse the non-DC entries of each 5-point group.
        for i in 0..m {
            let s = i * n + 1;
            for j in 0..((n - 1) >> 1) {
                in_map.swap(s + j, s + n - j - 2);
            }
        }

        // ff_tx_mdct_gen_exp (s->len == 320, pre_tab != NULL, scale > 0).
        let len4 = 160usize;
        let theta = 1.0 / 8.0;
        let scale = scale_d.abs().sqrt();
        let mut exp = [Cpx::default(); 320];
        for i in 0..len4 {
            let alpha =
                std::f64::consts::FRAC_PI_2 * (i as f64 + theta) / len4 as f64;
            exp[len4 + i] = Cpx {
                re: (alpha.cos() * scale) as f32,
                im: (alpha.sin() * scale) as f32,
            };
        }
        for i in 0..len4 {
            exp[i] = exp[len4 + in_map[i]];
        }

        // Saves multiplies in loops: only the input map is doubled.
        for v in in_map.iter_mut() {
            *v <<= 1;
        }

        // ff_tx_init_tabs(5): only the 5-point table is initialized here.
        let mut tab53 = [0.0f32; 12];
        let pi = std::f64::consts::PI;
        tab53[0] = (2.0 * pi / 5.0).cos() as f32;
        tab53[1] = (2.0 * pi / 5.0).cos() as f32;
        tab53[2] = (2.0 * pi / 10.0).cos() as f32;
        tab53[3] = (2.0 * pi / 10.0).cos() as f32;
        tab53[4] = (2.0 * pi / 5.0).sin() as f32;
        tab53[5] = (2.0 * pi / 5.0).sin() as f32;
        tab53[6] = (2.0 * pi / 10.0).sin() as f32;
        tab53[7] = (2.0 * pi / 10.0).sin() as f32;
        tab53[8] = (2.0 * pi / 12.0).cos() as f32;
        tab53[9] = (2.0 * pi / 12.0).cos() as f32;
        tab53[10] = (2.0 * pi / 6.0).cos() as f32;
        tab53[11] = (8.0 * pi / 6.0).cos() as f32;

        // Split-radix cosine tables (ff_tx_init_tab_<len>).
        let mut tabs: [Vec<f32>; 6] = Default::default();
        for log in 3..=5usize {
            let l = 1usize << log;
            let freq = 2.0 * std::f64::consts::PI / l as f64;
            let mut t: Vec<f32> = (0..l / 4).map(|i| (i as f64 * freq).cos() as f32).collect();
            t.push(0.0);
            tabs[log] = t;
        }

        SirenMdct {
            in_map,
            out_map,
            sub_map,
            exp,
            tabs,
            tmp: [Cpx::default(); 160],
            tab53,
        }
    }

    /// `ff_tx_mdct_pfa_5xM_inv` for N = 5, m = 32; `src`/`dst` are 320
    /// samples.
    fn imdct(&mut self, dst: &mut [f32; FRAME_SIZE], src: &[f32; FRAME_SIZE]) {
        let n = 5usize;
        let m = 32usize;
        let len4 = FRAME_SIZE >> 2; // 80
        let len2 = FRAME_SIZE >> 1; // 160

        let in1 = src;
        let in2 = |k: usize| src[(n * m * 2 - 1) - k];

        let mut fft5in = [Cpx::default(); 5];
        for i in (0..len2).step_by(n) {
            for j in 0..n {
                let k = self.in_map[i + j];
                let tmp = Cpx {
                    re: in2(k),
                    im: in1[k],
                };
                let e = self.exp[i + j];
                let (re, im) = cmul(tmp.re, tmp.im, e.re, e.im);
                fft5in[j] = Cpx { re, im };
            }
            let base = self.sub_map[i / n];
            fft5(&mut self.tmp, base, &fft5in, m, &self.tab53);
        }

        for i in 0..n {
            fft_ns(&mut self.tmp[m * i..m * i + m], &self.tabs);
        }

        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let s0 = self.out_map[i0];
            let s1 = self.out_map[i1];
            let src1 = Cpx {
                re: self.tmp[s1].im,
                im: self.tmp[s1].re,
            };
            let src0 = Cpx {
                re: self.tmp[s0].im,
                im: self.tmp[s0].re,
            };

            let (a_re, a_im) = cmul(src1.re, src1.im, self.exp[160 + i1].im, self.exp[160 + i1].re);
            let (b_re, b_im) = cmul(src0.re, src0.im, self.exp[160 + i0].im, self.exp[160 + i0].re);
            // `z` is a TXComplex view over the float output: z[k] occupies
            // dst[2k] (re) and dst[2k+1] (im).
            dst[2 * i1] = a_re;
            dst[2 * i0 + 1] = a_im;
            dst[2 * i0] = b_re;
            dst[2 * i1 + 1] = b_im;
        }
    }
}

/// `vector_fmul_window_c` (libavutil/float_dsp.c).
fn vector_fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32], len: usize) {
    let mut i = -(len as i32);
    let mut j = len as i32 - 1;
    while i < 0 {
        let s0 = src0[(len as i32 + i) as usize];
        let s1 = src1[j as usize];
        let wi = win[(len as i32 + i) as usize];
        let wj = win[(len as i32 + j) as usize];
        dst[(len as i32 + i) as usize] = s0 * wj - s1 * wi;
        dst[(len as i32 + j) as usize] = s0 * wi + s1 * wj;
        i += 1;
        j -= 1;
    }
}

/// `av_clip`.
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_uintp2`.
#[inline]
fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    let mask = (1i32 << p) - 1;
    if a & !mask != 0 {
        (!(a >> 31)) & mask
    } else {
        a
    }
}

/// `SirenContext`.
#[derive(Debug)]
pub struct SirenDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    sample_rate: i32,
    channel_mask: u64,

    microsoft: bool,
    rate_control_possibilities: i32,
    esf_adjustment: i32,
    number_of_regions: i32,
    scale_factor: i32,
    sample_rate_bits: i32,
    checksum_bits: i32,

    dw1: u32,
    dw2: u32,
    dw3: u32,
    dw4: u32,

    absolute_region_power_index: [i32; 32],
    decoder_standard_deviation: [f32; 32],
    power_categories: [i32; 32],
    category_balance: [i32; 32],
    standard_deviation: [f32; 64],
    backup_frame: [f32; FRAME_SIZE],

    imdct_in: [f32; FRAME_SIZE],
    imdct_out: [f32; FRAME_SIZE],
    imdct_prev: [f32; FRAME_SIZE],
    window: [f32; FRAME_SIZE],
    mdct: Option<SirenMdct>,
}

impl Default for SirenDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: AV_CODEC_ID_SIREN,
            sample_rate: 0,
            channel_mask: 0,
            microsoft: false,
            rate_control_possibilities: 0,
            esf_adjustment: 0,
            number_of_regions: 0,
            scale_factor: 0,
            sample_rate_bits: 0,
            checksum_bits: 0,
            dw1: 0,
            dw2: 0,
            dw3: 0,
            dw4: 0,
            absolute_region_power_index: [0; 32],
            decoder_standard_deviation: [0.0; 32],
            power_categories: [0; 32],
            category_balance: [0; 32],
            standard_deviation: [0.0; 64],
            backup_frame: [0.0; FRAME_SIZE],
            imdct_in: [0.0; FRAME_SIZE],
            imdct_out: [0.0; FRAME_SIZE],
            imdct_prev: [0.0; FRAME_SIZE],
            window: [0.0; FRAME_SIZE],
            mdct: None,
        }
    }
}

impl SirenDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `siren_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        self.sample_rate = par.sample_rate;
        self.channel_mask = par.ch_layout.mask;
        self.microsoft = self.codec_id == AV_CODEC_ID_MSNSIREN;

        if self.sample_rate == 0 && self.codec_id == AV_CODEC_ID_SIREN {
            self.sample_rate = 16000;
        }

        self.rate_control_possibilities = 16;
        self.esf_adjustment = 7;
        self.number_of_regions = 14;
        self.scale_factor = 22;
        self.dw1 = 1;
        self.dw2 = 1;
        self.dw3 = 1;
        self.dw4 = 1;

        // Init tables are embedded with their exact C bit patterns: the
        // platform libm's powf/sinf differ from Rust's for these inputs.
        self.standard_deviation = STANDARD_DEVIATION;
        self.window = WINDOW;

        if self.microsoft {
            self.esf_adjustment = -2;
            self.number_of_regions = 14;
            self.scale_factor = 1;
            self.sample_rate_bits = 2;
            self.checksum_bits = 4;
        }

        let scale = 1.0f32 / (22.0f32 * 32768.0f32);
        self.mdct = Some(SirenMdct::new(scale as f64));

        self.opened = true;
        Ok(())
    }

    /// `decode_envelope()`.
    fn decode_envelope(&mut self, gb: &mut GetBitContext) -> i32 {
        self.absolute_region_power_index[0] = gb.get_bits(5) as i32 - self.esf_adjustment;
        self.absolute_region_power_index[0] = av_clip(self.absolute_region_power_index[0], -24, 39);
        self.decoder_standard_deviation[0] =
            self.standard_deviation[(self.absolute_region_power_index[0] + 24) as usize];

        for i in 1..self.number_of_regions as usize {
            let mut index = 0i32;
            loop {
                if gb.bits_left()
                    < 4 + self.number_of_regions - i as i32 + self.checksum_bits
                {
                    return AVERROR_INVALIDDATA;
                }
                index = DIFFERENTIAL_DECODER_TREE[i - 1][index as usize]
                    [gb.get_bits1() as usize] as i32;
                if index <= 0 {
                    break;
                }
            }

            self.absolute_region_power_index[i] =
                av_clip(self.absolute_region_power_index[i - 1] - index - 12, -24, 39);
            self.decoder_standard_deviation[i] =
                self.standard_deviation[(self.absolute_region_power_index[i] + 24) as usize];
        }

        gb.get_bits_count()
    }

    /// `categorize_regions()`.
    fn categorize_regions(&mut self, number_of_available_bits: i32) -> i32 {
        let number_of_regions = self.number_of_regions as usize;
        let arpi = &self.absolute_region_power_index;
        let power_categories = &mut self.power_categories;
        let category_balance = &mut self.category_balance;

        let mut offset: i32 = -32;
        let mut delta = 32i32;
        while number_of_regions > 0 && delta > 0 {
            let mut expected = 0i32;
            for region in 0..number_of_regions {
                let mut i = (delta + offset - arpi[region]) >> 1;
                i = av_clip_uintp2(i, 3);
                power_categories[region] = i;
                expected += i32::from(EXPECTED_BITS_TABLE[i as usize]);
            }
            if expected >= number_of_available_bits - 32 {
                offset += delta;
            }
            delta /= 2;
        }

        let mut max_rate_categories = [0i32; 28];
        let mut min_rate_categories = [0i32; 28];
        let mut temp_category_balances = [0i32; 64];

        let mut expected = 0i32;
        for region in 0..number_of_regions {
            let mut i = (offset - arpi[region]) >> 1;
            i = av_clip_uintp2(i, 3);
            max_rate_categories[region] = i;
            min_rate_categories[region] = i;
            power_categories[region] = i;
            expected += i32::from(EXPECTED_BITS_TABLE[i as usize]);
        }

        let mut min = expected;
        let mut max = expected;
        let mut min_rate_ptr = self.rate_control_possibilities as usize;
        let mut max_rate_ptr = min_rate_ptr;
        let mut raw_min_idx = 0usize;
        let mut raw_max_idx = 0usize;

        for _ in 0..self.rate_control_possibilities - 1 {
            if min + max > number_of_available_bits * 2 {
                let mut raw_value = -99i32;
                for region in (0..number_of_regions).rev() {
                    if min_rate_categories[region] < 7 {
                        let temp = offset
                            - arpi[region]
                            - 2 * min_rate_categories[region];
                        if temp > raw_value {
                            raw_value = temp;
                            raw_min_idx = region;
                        }
                    }
                }
                if raw_value == -99 {
                    return AVERROR_INVALIDDATA;
                }
                temp_category_balances[min_rate_ptr] = raw_min_idx as i32;
                min_rate_ptr += 1;
                min += i32::from(EXPECTED_BITS_TABLE[min_rate_categories[raw_min_idx] as usize + 1])
                    - i32::from(EXPECTED_BITS_TABLE[min_rate_categories[raw_min_idx] as usize]);
                min_rate_categories[raw_min_idx] += 1;
            } else {
                let mut raw_value = 99i32;
                for region in 0..number_of_regions {
                    if max_rate_categories[region] > 0 {
                        let temp = offset
                            - arpi[region]
                            - 2 * max_rate_categories[region];
                        if temp < raw_value {
                            raw_value = temp;
                            raw_max_idx = region;
                        }
                    }
                }
                if raw_value == 99 {
                    return AVERROR_INVALIDDATA;
                }

                max_rate_ptr -= 1;
                temp_category_balances[max_rate_ptr] = raw_max_idx as i32;
                max += i32::from(EXPECTED_BITS_TABLE[max_rate_categories[raw_max_idx] as usize - 1])
                    - i32::from(EXPECTED_BITS_TABLE[max_rate_categories[raw_max_idx] as usize]);
                max_rate_categories[raw_max_idx] -= 1;
            }
        }

        for region in 0..number_of_regions {
            power_categories[region] = max_rate_categories[region];
        }

        for i in 0..self.rate_control_possibilities as usize - 1 {
            category_balance[i] = temp_category_balances[max_rate_ptr];
            max_rate_ptr += 1;
        }

        0
    }

    /// `get_dw()`.
    fn get_dw(&mut self) -> i32 {
        let mut ret = self.dw1.wrapping_add(self.dw4);

        if ret & 0x8000 != 0 {
            ret = ret.wrapping_add(1);
        }

        self.dw1 = self.dw2;
        self.dw2 = self.dw3;
        self.dw3 = self.dw4;
        self.dw4 = ret;

        ret as i32
    }

    /// `decode_vector()`.
    fn decode_vector(&mut self, gb: &mut GetBitContext) -> i32 {
        let number_of_regions = self.number_of_regions as usize;
        let mut error = 0i32;

        for region in 0..number_of_regions {
            let mut category = self.power_categories[region];
            let mut coefs_ptr = region * REGION_SIZE;

            if (0..7).contains(&category) {
                let cat = category as usize;
                let tree = DECODER_TABLES[cat];

                for _ in 0..NUMBER_OF_VECTORS[cat] {
                    let mut index = 0usize;
                    loop {
                        if gb.bits_left() - self.checksum_bits <= 0 {
                            error = 1;
                            break;
                        }
                        if index + gb.show_bits1() as usize >= tree.len() {
                            error = 1;
                            break;
                        }
                        index = tree[index + gb.get_bits1() as usize] as usize;
                        if index & 1 != 0 {
                            break;
                        }
                    }

                    index >>= 1;

                    if error == 0 {
                        for _ in 0..VECTOR_DIMENSION[cat] {
                            let mask = (1usize << INDEX_TABLE[cat]) - 1;
                            let mut decoded_value = MLT_QUANT[cat][index & mask];
                            index >>= INDEX_TABLE[cat];

                            if decoded_value != 0.0 {
                                if gb.bits_left() - self.checksum_bits <= 0 {
                                    error = 1;
                                    break;
                                }
                                if gb.get_bits1() == 0 {
                                    decoded_value *= -self.decoder_standard_deviation[region];
                                } else {
                                    decoded_value *= self.decoder_standard_deviation[region];
                                }
                            }

                            self.imdct_in[coefs_ptr] = decoded_value * self.scale_factor as f32;
                            coefs_ptr += 1;
                        }
                    } else {
                        error = 1;
                        break;
                    }
                }

                if error == 1 {
                    for j in region + 1..number_of_regions {
                        self.power_categories[j] = 7;
                    }
                    category = 7;
                }
            }

            coefs_ptr = region * REGION_SIZE;

            let noise;
            if category == 5 && self.microsoft {
                let mut i = 0usize;
                for _ in 0..REGION_SIZE {
                    let v = self.imdct_in[coefs_ptr];
                    if v != 0.0 {
                        i += 1;
                        if (v as f64).abs() > 2.0 * self.decoder_standard_deviation[region] as f64 {
                            i += 3;
                        }
                    }
                    coefs_ptr += 1;
                }
                if i >= NOISE_CATEGORY5.len() {
                    return AVERROR_INVALIDDATA;
                }
                noise = self.decoder_standard_deviation[region] * NOISE_CATEGORY5[i];
            } else if category == 5 || category == 6 {
                let mut i = 0usize;
                for _ in 0..REGION_SIZE {
                    if self.imdct_in[coefs_ptr] != 0.0 {
                        i += 1;
                    }
                    coefs_ptr += 1;
                }
                if category == 5 {
                    noise = self.decoder_standard_deviation[region] * NOISE_CATEGORY5[i];
                } else {
                    noise = self.decoder_standard_deviation[region] * NOISE_CATEGORY6[i];
                }
            } else if category == 7 {
                noise = self.decoder_standard_deviation[region] * 0.70711f32;
            } else {
                noise = 0.0;
            }

            coefs_ptr = region * REGION_SIZE;

            if category == 5 || category == 6 || category == 7 {
                let mut dw1 = self.get_dw();
                let mut dw2 = self.get_dw();

                for _ in 0..10 {
                    if category == 7 || self.imdct_in[coefs_ptr] == 0.0 {
                        self.imdct_in[coefs_ptr] = if dw1 & 1 != 0 { noise } else { -noise };
                    }
                    coefs_ptr += 1;
                    dw1 >>= 1;

                    if category == 7 || self.imdct_in[coefs_ptr] == 0.0 {
                        self.imdct_in[coefs_ptr] = if dw2 & 1 != 0 { noise } else { -noise };
                    }
                    coefs_ptr += 1;
                    dw2 >>= 1;
                }
            }
        }

        if error == 1 {
            AVERROR_INVALIDDATA
        } else {
            gb.bits_left() - self.checksum_bits
        }
    }

    /// `siren_decode()`: one packet -> 320 float samples.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb;
        if self.microsoft {
            let bits_per_frame = self.sample_rate / 50;
            if (data.len() as i32) < bits_per_frame / 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb = GetBitContext::init_get_bits(&data[..(bits_per_frame / 8) as usize]);
        } else {
            gb = GetBitContext::init_get_bits(data);
        }

        gb.skip_bits(self.sample_rate_bits);

        let ret = self.decode_envelope(&mut gb);
        if ret < 0 {
            return Err(ret);
        }

        let rate_control = gb.get_bits(4) as usize;

        let ret = self.categorize_regions(gb.bits_left() - self.checksum_bits);
        if ret < 0 {
            return Err(ret);
        }

        for i in 0..rate_control {
            let idx = self.category_balance[i] as usize;
            self.power_categories[idx] += 1;
        }

        let ret = self.decode_vector(&mut gb);
        if ret < 0 && !self.microsoft {
            return Err(ret);
        }

        let mut frame_error = 0i32;
        if gb.bits_left() - self.checksum_bits > 0 {
            loop {
                if gb.get_bits1() == 0 {
                    frame_error = 1;
                }
                if gb.bits_left() - self.checksum_bits <= 0 {
                    break;
                }
            }
        } else if gb.bits_left() - self.checksum_bits < 0
            && rate_control as i32 + 1 < self.rate_control_possibilities
        {
            frame_error = 1;
        }

        for i in 0..self.number_of_regions as usize {
            if self.absolute_region_power_index[i] > 33
                || self.absolute_region_power_index[i] < -31
            {
                frame_error = 1;
            }
        }

        // The optional CRC check (`avctx->err_recognition & AV_EF_CRCCHECK`)
        // is skipped: this API carries no err_recognition and upstream's
        // default is 0. The checksum bits are still excluded from the data
        // through `checksum_bits` above, exactly as upstream.

        let number_of_valid_coefs = REGION_SIZE * self.number_of_regions as usize;

        if frame_error != 0 {
            self.imdct_in[..number_of_valid_coefs]
                .copy_from_slice(&self.backup_frame[..number_of_valid_coefs]);
            self.backup_frame[..number_of_valid_coefs].fill(0.0);
        } else {
            self.backup_frame[..number_of_valid_coefs]
                .copy_from_slice(&self.imdct_in[..number_of_valid_coefs]);
        }

        for i in (0..FRAME_SIZE).step_by(2) {
            self.imdct_in[i] *= -1.0;
        }

        let mut imdct_out = [0.0f32; FRAME_SIZE];
        if let Some(mdct) = self.mdct.as_mut() {
            mdct.imdct(&mut imdct_out, &self.imdct_in);
        }

        let mut out = [0.0f32; FRAME_SIZE];
        vector_fmul_window(
            &mut out,
            &self.imdct_prev[FRAME_SIZE / 2..],
            &imdct_out,
            &self.window,
            FRAME_SIZE / 2,
        );
        self.imdct_out = imdct_out;
        std::mem::swap(&mut self.imdct_out, &mut self.imdct_prev);

        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLT;
        frame.nb_samples = FRAME_SIZE as i32;
        frame.channels = 1;
        frame.channel_layout = self.channel_mask;
        frame.sample_rate = self.sample_rate;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;

        Ok(frame)
    }
}

impl Decoder for SirenDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)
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
                if self.microsoft {
                    // The generic wrapper re-feeds the rest of the packet
                    // after each `bits_per_frame/8`-byte frame.
                    let frame_bytes = (self.sample_rate / 50 / 8).max(0) as usize;
                    let mut off = 0usize;
                    while frame_bytes > 0 && off + frame_bytes <= data.len() {
                        let frame = self.decode_frame(&data[off..off + frame_bytes])?;
                        self.queue.push_back(frame);
                        off += frame_bytes;
                    }
                    if off < data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    Ok(())
                } else {
                    let frame = self.decode_frame(data)?;
                    self.queue.push_back(frame);
                    Ok(())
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

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_MSNSIREN {
            "msnsiren"
        } else {
            "siren"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn garbage_never_panics() {
        for id in [AV_CODEC_ID_SIREN, AV_CODEC_ID_MSNSIREN] {
            let mut d = SirenDecoder::new();
            let mut par = AVCodecParameters::new(1, id);
            par.sample_rate = 16000;
            par.ch_layout.nb_channels = 1;
            d.open(&par).unwrap();
            let mut x = 0x51ee_7000u32;
            for len in [0usize, 1, 5, 39, 40, 41, 80, 400] {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                        (x >> 24) as u8
                    })
                    .collect();
                let _ = d.send_packet(Some(&AVPacket::new(&data)));
                while d.receive_frame().is_ok() {}
            }
        }
    }
}
