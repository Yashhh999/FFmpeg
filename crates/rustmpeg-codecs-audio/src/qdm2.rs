//! QDM2 decoder - literal port of `libavcodec/qdm2.c` (FFmpeg release/9.1)
//! plus the tables of `qdm2data.h` / `qdm2_tablegen.h` in [`crate::qdm2_tables`].
//!
//! The port follows the C control flow statement by statement. C integer
//! truncation into `int8_t`/`int16_t` fields is reproduced with Rust `as`
//! casts (which wrap identically on two's complement), and float expressions
//! keep the C evaluation order (`f32` operands, `f64` only where the C source
//! promotes via a double constant or `sin`/`cos`).
//!
//! # Documented deviations (all in malformed-input paths)
//!
//! - Subpacket data ranges that point past the end of the padded packet are
//!   clamped instead of being read as out-of-bounds memory (C relies on
//!   `AV_INPUT_BUFFER_PADDING_SIZE` and, for hostile headers, reads beyond it).
//!   The decoded bytes are zero in that region, matching the padding.
//! - `samples[10]` in `synthfilt_build_sb_samples` is initialized to zero: C
//!   leaves it uninitialized and can read stale stack values when a run is
//!   cut short at `j + k >= 128` (undefined behaviour, not reproducible).
//! - The float -> int conversion in `qdm2_decode` mimics x86 `cvttss2si`
//!   (out-of-range/NaN -> `INT_MIN`) rather than Rust's saturating `as`.
//! - `fix_coding_method_array` writes that would run past the end of the C
//!   `coding_method` array are dropped (C undefined behaviour).
//!
//! Verified sample-exact against the FFmpeg 9.1 oracle on the FATE sample
//! `qdm2/subpacket12.mov` (8/8 frames, max error 0), see
//! `tests/oracle_qdm2.rs`.

#![allow(clippy::unreadable_literal)]

use crate::aacenc_mdct::Cf;
use crate::mp3_tables::ENWINDOW;
use crate::qdm2_tables::{
    self, CODING_METHOD_TABLE, COEFF_PER_SB_FOR_AVG, COEFF_PER_SB_FOR_DEQUANT, DEQUANT_1BIT,
    DEQUANT_TABLE, FFT_CUTOFF_INDEX_TABLE, FFT_LEVEL_INDEX_TABLE, FFT_SUBPACKETS,
    FFT_TONE_ENVELOPE_TABLE, FFT_TONE_LEVEL_TABLE, FFT_TONE_SAMPLE_TABLE, LAST_COEFF,
    SB_NOISE_ATTENUATION, TYPE30_DEQUANT, TYPE34_DELTA, VLC_STAGE3_VALUES,
};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QDM2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

const MPA_MAX_CHANNELS: usize = 2;
const SBLIMIT: usize = 32;
const MPA_FRAME_SIZE: usize = 1152;
const QDM2_MAX_FRAME_SIZE: usize = 512;
/// Bytes of zero padding kept after the compressed packet, covering the
/// 16-bit subpacket size field plus the `AV_INPUT_BUFFER_PADDING_SIZE`
/// overread allowance of the C bitreader.
const PACKET_PADDING: usize = 65536 + 64;

/// `QDM2_SB_USED(sub_sampling)`: 8, 16 or 30.
#[inline]
const fn qdm2_sb_used(sub_sampling: i32) -> usize {
    if sub_sampling >= 2 {
        30
    } else {
        8usize << sub_sampling
    }
}

/// `av_log2` (0 for 0, like libavutil).
#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// x86 `cvttss2si`: truncate toward zero, out-of-range and NaN give
/// `INT_MIN` (what the C oracle actually executes for `(int)float`).
#[inline]
fn f32_to_i32_c(v: f32) -> i32 {
    if v.is_nan() || v >= 2147483648.0 || v < -2147483648.0 {
        i32::MIN
    } else {
        v as i32
    }
}

/* ------------------------------------------------------------------ */
/* Float FFT primitives (libavutil/tx_template.c), shared with the AAC  */
/* encoder MDCT port.                                                   */
/* ------------------------------------------------------------------ */

#[inline]
fn cmul(are: f32, aim: f32, bre: f32, bim: f32) -> Cf {
    Cf {
        re: are * bre - aim * bim,
        im: are * bim + aim * bre,
    }
}

/// `BF(x, y, a, b)`: `x = a - b; y = a + b`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

const SR_TABLES: [usize; 7] = [8, 16, 32, 64, 128, 256, 512];

fn sr_tab_init(len: usize) -> Vec<f32> {
    let freq = 2.0 * std::f64::consts::PI / len as f64;
    let mut tab = vec![0f32; len / 4 + 1];
    for (i, t) in tab.iter_mut().take(len / 4).enumerate() {
        *t = (i as f64 * freq).cos() as f32;
    }
    tab
}

fn tx_tab(len: usize) -> &'static [f32] {
    static TABS: [OnceLock<Vec<f32>>; 7] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let idx = SR_TABLES
        .iter()
        .position(|&l| l == len)
        .expect("fft table size");
    TABS[idx].get_or_init(|| sr_tab_init(len))
}

fn fft2_ns(b: &mut [Cf]) {
    let (a0, a1) = (b[0], b[1]);
    let (t_re, y0_re) = bf(a0.re, a1.re);
    let (t_im, y0_im) = bf(a0.im, a1.im);
    b[0] = Cf {
        re: y0_re,
        im: y0_im,
    };
    b[1] = Cf { re: t_re, im: t_im };
}

fn fft4_ns(b: &mut [Cf]) {
    let (s0, s1, s2, s3) = (b[0], b[1], b[2], b[3]);
    let (t3, t1) = bf(s0.re, s1.re);
    let (t8, t6) = bf(s3.re, s2.re);
    let (d2re, d0re) = bf(t1, t6);
    let (t4, t2) = bf(s0.im, s1.im);
    let (t7, t5) = bf(s2.im, s3.im);
    let (d3im, d1im) = bf(t4, t8);
    let (d3re, d1re) = bf(t3, t7);
    let (d2im, d0im) = bf(t2, t5);
    b[0] = Cf { re: d0re, im: d0im };
    b[1] = Cf { re: d1re, im: d1im };
    b[2] = Cf { re: d2re, im: d2im };
    b[3] = Cf { re: d3re, im: d3im };
}

#[allow(clippy::too_many_arguments)]
fn butterflies_like(
    a0: Cf,
    a1: Cf,
    a2: Cf,
    a3: Cf,
    q1: f32,
    q2: f32,
    q5: f32,
    q6: f32,
) -> (Cf, Cf, Cf, Cf) {
    let (r0, i0, r1, i1) = (a0.re, a0.im, a1.re, a1.im);
    let (mut q5, mut q6) = (q5, q6);
    let q3 = q5 - q1;
    q5 += q1;
    let a2re = r0 - q5;
    let a0re = r0 + q5;
    let a3im = i1 - q3;
    let a1im = i1 + q3;
    let q4 = q2 - q6;
    q6 = q2 + q6;
    let a3re = r1 - q4;
    let a1re = r1 + q4;
    let a2im = i0 - q6;
    let a0im = i0 + q6;
    (
        Cf { re: a0re, im: a0im },
        Cf { re: a1re, im: a1im },
        Cf { re: a2re, im: a2im },
        Cf { re: a3re, im: a3im },
    )
}

fn transform(a0: Cf, a1: Cf, a2: Cf, a3: Cf, wre: f32, wim: f32) -> (Cf, Cf, Cf, Cf) {
    let q12 = cmul(a2.re, a2.im, wre, -wim);
    let q56 = cmul(a3.re, a3.im, wre, wim);
    butterflies_like(a0, a1, a2, a3, q12.re, q12.im, q56.re, q56.im)
}

fn fft8_ns(b: &mut [Cf]) {
    {
        let (l, _) = b.split_at_mut(4);
        fft4_ns(l);
    }
    let cos = tx_tab(8)[1];
    let t1 = b[4].re + b[5].re;
    let t2 = b[4].im + b[5].im;
    b[5] = Cf {
        re: b[4].re - b[5].re,
        im: b[4].im - b[5].im,
    };
    let t5 = b[6].re + b[7].re;
    let t6 = b[6].im + b[7].im;
    b[7] = Cf {
        re: b[6].re - b[7].re,
        im: b[6].im - b[7].im,
    };

    {
        let (n0, n1, n2, n3) = butterflies_like(b[0], b[2], b[4], b[6], t1, t2, t5, t6);
        b[0] = n0;
        b[2] = n1;
        b[4] = n2;
        b[6] = n3;
    }
    {
        let (n0, n1, n2, n3) = transform(b[1], b[3], b[5], b[7], cos, cos);
        b[1] = n0;
        b[3] = n1;
        b[5] = n2;
        b[7] = n3;
    }
}

fn fft16_ns(b: &mut [Cf]) {
    let cos = tx_tab(16);
    let (cos_16_1, cos_16_2, cos_16_3) = (cos[1], cos[2], cos[3]);
    {
        let (l, _) = b.split_at_mut(8);
        fft8_ns(l);
    }
    {
        let (_, m) = b.split_at_mut(8);
        let (l, _) = m.split_at_mut(4);
        fft4_ns(l);
        let (_, r) = m.split_at_mut(4);
        fft4_ns(r);
    }
    let t1 = b[8].re;
    let t2 = b[8].im;
    let t5 = b[12].re;
    let t6 = b[12].im;
    {
        let (n0, n1, n2, n3) = butterflies_like(b[0], b[4], b[8], b[12], t1, t2, t5, t6);
        b[0] = n0;
        b[4] = n1;
        b[8] = n2;
        b[12] = n3;
    }
    {
        let (n0, n1, n2, n3) = transform(b[2], b[6], b[10], b[14], cos_16_2, cos_16_2);
        b[2] = n0;
        b[6] = n1;
        b[10] = n2;
        b[14] = n3;
    }
    {
        let (n0, n1, n2, n3) = transform(b[1], b[5], b[9], b[13], cos_16_1, cos_16_3);
        b[1] = n0;
        b[5] = n1;
        b[9] = n2;
        b[13] = n3;
    }
    {
        let (n0, n1, n2, n3) = transform(b[3], b[7], b[11], b[15], cos_16_3, cos_16_1);
        b[3] = n0;
        b[7] = n1;
        b[11] = n2;
        b[15] = n3;
    }
}

/// `ff_tx_fft_sr_combine()`.
fn fft_sr_combine(z: &mut [Cf], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    for it in 0..len / 4 {
        let zo = it * 8;
        let co = it * 8;
        for j in 0..8 {
            let wre = cos[co + j];
            let wim = cos[o1 - co - j];
            let (n0, n1, n2, n3) = transform(
                z[zo + j],
                z[zo + o1 + j],
                z[zo + o2 + j],
                z[zo + o3 + j],
                wre,
                wim,
            );
            z[zo + j] = n0;
            z[zo + o1 + j] = n1;
            z[zo + o2 + j] = n2;
            z[zo + o3 + j] = n3;
        }
    }
}

/// In-place split-radix FFT of power-of-two size `n` (>= 2), preshuffled.
fn fft_ns(n: usize, b: &mut [Cf]) {
    match n {
        2 => fft2_ns(b),
        4 => fft4_ns(b),
        8 => fft8_ns(b),
        16 => fft16_ns(b),
        _ => {
            let n4 = n / 4;
            {
                let (l, _) = b.split_at_mut(2 * n4);
                fft_ns(n / 2, l);
            }
            {
                let (_, m) = b.split_at_mut(2 * n4);
                let (l, _) = m.split_at_mut(n4);
                fft_ns(n4, l);
            }
            {
                let (_, m) = b.split_at_mut(3 * n4);
                fft_ns(n4, m);
            }
            fft_sr_combine(b, tx_tab(n), n4 / 2);
        }
    }
}

/// `split_radix_permutation()` (libavutil/tx.c).
fn split_radix_permutation(i: i32, mut len: i32, inv: i32) -> i32 {
    len >>= 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        split_radix_permutation(i, len, inv) * 2
    } else {
        len >>= 1;
        split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
    }
}

/// Out-of-place FFT of length `n` with the gather permutation of
/// `ff_tx_gen_ptwo_revtab` (`dst[i] = src[map[i]]`) followed by the
/// split-radix recursion. `inv != 0` selects the inverse transform. Also
/// reused by the QDMC decoder.
pub(crate) fn fft_permuted(src: &[Cf], dst: &mut [Cf], n: usize, inv: i32) {
    let mask = n as i32 - 1;
    for i in 0..n {
        let idx = (-split_radix_permutation(i as i32, n as i32, inv) & mask) as usize;
        dst[i] = src[idx];
    }
    fft_ns(n, &mut dst[..n]);
}

/* ------------------------------------------------------------------ */
/* RDFT (`ff_tx_rdft_c2r`), inverse real DFT used by the QDM2 FFT stage. */
/* ------------------------------------------------------------------ */

struct Rdft {
    len: usize,
    fact: [f32; 8],
    tcos: Vec<f32>,
    tsin: Vec<f32>,
}

impl Rdft {
    /// `ff_tx_rdft_init` for `AV_TX_FLOAT_RDFT`, inverse, `scale = 0.5`.
    fn new_inv(len: usize, scale: f64) -> Self {
        let len4 = (len + 3) / 4;
        let inv = 1;
        let f = 2.0 * std::f64::consts::PI / len as f64;
        let m = if inv != 0 { 2.0 * scale } else { scale };
        let mut fact = [0f32; 8];
        fact[0] = ((if inv != 0 { 0.5 } else { 1.0 }) * m) as f32;
        fact[1] = (if inv != 0 { 0.5 * m } else { m }) as f32;
        fact[2] = m as f32;
        fact[3] = (-m) as f32;
        fact[4] = ((0.5 - 0.0) * m) as f32;
        fact[5] = ((0.0 - 0.5) * m) as f32;
        fact[6] = ((0.5 - inv as f64) * m) as f32;
        fact[7] = (-(0.5 - inv as f64) * m) as f32;
        let tcos = (0..len4).map(|i| (i as f64 * f).cos() as f32).collect();
        let tsin = (0..len4)
            .map(|i| ((len as f64 - i as f64 * 4.0) / 4.0 * f).cos() as f32)
            .collect();
        Self {
            len,
            fact,
            tcos,
            tsin,
        }
    }

    /// `ff_tx_rdft_c2r`: `src` is the half-complex spectrum (`len/2 + 1`
    /// entries), `dst` receives `len` real samples interleaved in pairs.
    fn c2r(&self, dst: &mut [Cf], src: &[Cf]) {
        let len = self.len;
        let len2 = len >> 1;
        let len4 = len >> 2;
        let fact = &self.fact;
        let mut data = src.to_vec();

        // inv: data[0].im = data[len2].re
        data[0].im = data[len2].re;

        let t0re = data[0].re;
        data[0].re = t0re + data[0].im;
        data[0].im = t0re - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];

        for i in 1..len4 {
            let t0re = fact[4] * (data[i].re + data[len2 - i].re);
            let t0im = fact[5] * (data[i].im - data[len2 - i].im);
            let t1re = fact[6] * (data[i].im + data[len2 - i].im);
            let t1im = fact[7] * (data[i].re - data[len2 - i].re);

            let t2 = cmul(t1re, t1im, self.tcos[i], self.tsin[i]);

            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }

        fft_permuted(&data[..len2], dst, len2, 1);
    }
}

/* ------------------------------------------------------------------ */
/* MPEG audio synthesis filter (mpegaudiodsp_template.c + dct32).       */
/* ------------------------------------------------------------------ */

const COS0: [f32; 16] = [
    0.50060299823519630134 / 2.0,
    0.50547095989754365998 / 2.0,
    0.51544730992262454697 / 2.0,
    0.53104259108978417447 / 2.0,
    0.55310389603444452782 / 2.0,
    0.58293496820613387367 / 2.0,
    0.62250412303566481615 / 2.0,
    0.67480834145500574602 / 2.0,
    0.74453627100229844977 / 2.0,
    0.83934964541552703873 / 2.0,
    0.97256823786196069369 / 2.0,
    1.16943993343288495515 / 4.0,
    1.48416461631416627724 / 4.0,
    2.05778100995341155085 / 8.0,
    3.40760841846871878570 / 8.0,
    10.19000812354805681150 / 32.0,
];
const COS1: [f32; 8] = [
    0.50241928618815570551 / 2.0,
    0.52249861493968888062 / 2.0,
    0.56694403481635770368 / 2.0,
    0.64682178335999012954 / 2.0,
    0.78815462345125022473 / 2.0,
    1.06067768599034747134 / 4.0,
    1.72244709823833392782 / 4.0,
    5.10114861868916385802 / 16.0,
];
const COS2: [f32; 4] = [
    0.50979557910415916894 / 2.0,
    0.60134488693504528054 / 2.0,
    0.89997622313641570463 / 2.0,
    2.56291544774150617881 / 8.0,
];
const COS3: [f32; 2] = [0.54119610014619698439 / 2.0, 1.30656296487637652785 / 4.0];
const COS4: f32 = core::f32::consts::FRAC_1_SQRT_2 / 2.0;

macro_rules! bf {
    ($v:ident, $a:literal, $b:literal, $c:expr, $s:literal) => {{
        let tmp0 = $v[$a] + $v[$b];
        let tmp1 = $v[$a] - $v[$b];
        $v[$a] = tmp0;
        $v[$b] = ((1u32 << $s) as f32) * $c * tmp1;
    }};
}
macro_rules! bf0 {
    ($v:ident, $tab:ident, $a:literal, $b:literal, $c:expr, $s:literal) => {{
        let tmp0 = $tab[$a] + $tab[$b];
        let tmp1 = $tab[$a] - $tab[$b];
        $v[$a] = tmp0;
        $v[$b] = ((1u32 << $s) as f32) * $c * tmp1;
    }};
}

/// `ff_dct32_float()` from `dct32_template.c`.
fn dct32(out: &mut [f32; 32], tab: &[f32; 32]) {
    let mut v = [0f32; 32];
    macro_rules! bf1 {
        ($a:literal, $b:literal, $c:literal, $d:literal) => {{
            bf!(v, $a, $b, COS4, 1);
            bf!(v, $c, $d, -COS4, 1);
            v[$c] += v[$d];
        }};
    }
    macro_rules! bf2 {
        ($a:literal, $b:literal, $c:literal, $d:literal) => {{
            bf!(v, $a, $b, COS4, 1);
            bf!(v, $c, $d, -COS4, 1);
            v[$c] += v[$d];
            v[$a] += v[$c];
            v[$c] += v[$b];
            v[$b] += v[$d];
        }};
    }
    bf0!(v, tab, 0, 31, COS0[0], 1);
    bf0!(v, tab, 15, 16, COS0[15], 5);
    bf!(v, 0, 15, COS1[0], 1);
    bf!(v, 16, 31, -COS1[0], 1);
    bf0!(v, tab, 7, 24, COS0[7], 1);
    bf0!(v, tab, 8, 23, COS0[8], 1);
    bf!(v, 7, 8, COS1[7], 4);
    bf!(v, 23, 24, -COS1[7], 4);
    bf!(v, 0, 7, COS2[0], 1);
    bf!(v, 8, 15, -COS2[0], 1);
    bf!(v, 16, 23, COS2[0], 1);
    bf!(v, 24, 31, -COS2[0], 1);
    bf0!(v, tab, 3, 28, COS0[3], 1);
    bf0!(v, tab, 12, 19, COS0[12], 2);
    bf!(v, 3, 12, COS1[3], 1);
    bf!(v, 19, 28, -COS1[3], 1);
    bf0!(v, tab, 4, 27, COS0[4], 1);
    bf0!(v, tab, 11, 20, COS0[11], 2);
    bf!(v, 4, 11, COS1[4], 1);
    bf!(v, 20, 27, -COS1[4], 1);
    bf!(v, 3, 4, COS2[3], 3);
    bf!(v, 11, 12, -COS2[3], 3);
    bf!(v, 19, 20, COS2[3], 3);
    bf!(v, 27, 28, -COS2[3], 3);
    bf!(v, 0, 3, COS3[0], 1);
    bf!(v, 4, 7, -COS3[0], 1);
    bf!(v, 8, 11, COS3[0], 1);
    bf!(v, 12, 15, -COS3[0], 1);
    bf!(v, 16, 19, COS3[0], 1);
    bf!(v, 20, 23, -COS3[0], 1);
    bf!(v, 24, 27, COS3[0], 1);
    bf!(v, 28, 31, -COS3[0], 1);
    bf0!(v, tab, 1, 30, COS0[1], 1);
    bf0!(v, tab, 14, 17, COS0[14], 3);
    bf!(v, 1, 14, COS1[1], 1);
    bf!(v, 17, 30, -COS1[1], 1);
    bf0!(v, tab, 6, 25, COS0[6], 1);
    bf0!(v, tab, 9, 22, COS0[9], 1);
    bf!(v, 6, 9, COS1[6], 2);
    bf!(v, 22, 25, -COS1[6], 2);
    bf!(v, 1, 6, COS2[1], 1);
    bf!(v, 9, 14, -COS2[1], 1);
    bf!(v, 17, 22, COS2[1], 1);
    bf!(v, 25, 30, -COS2[1], 1);
    bf0!(v, tab, 2, 29, COS0[2], 1);
    bf0!(v, tab, 13, 18, COS0[13], 3);
    bf!(v, 2, 13, COS1[2], 1);
    bf!(v, 18, 29, -COS1[2], 1);
    bf0!(v, tab, 5, 26, COS0[5], 1);
    bf0!(v, tab, 10, 21, COS0[10], 1);
    bf!(v, 5, 10, COS1[5], 2);
    bf!(v, 21, 26, -COS1[5], 2);
    bf!(v, 2, 5, COS2[2], 1);
    bf!(v, 10, 13, -COS2[2], 1);
    bf!(v, 18, 21, COS2[2], 1);
    bf!(v, 26, 29, -COS2[2], 1);
    bf!(v, 1, 2, COS3[1], 2);
    bf!(v, 5, 6, -COS3[1], 2);
    bf!(v, 9, 10, COS3[1], 2);
    bf!(v, 13, 14, -COS3[1], 2);
    bf!(v, 17, 18, COS3[1], 2);
    bf!(v, 21, 22, -COS3[1], 2);
    bf!(v, 25, 26, COS3[1], 2);
    bf!(v, 29, 30, -COS3[1], 2);
    bf1!(0, 1, 2, 3);
    bf2!(4, 5, 6, 7);
    bf1!(8, 9, 10, 11);
    bf2!(12, 13, 14, 15);
    bf1!(16, 17, 18, 19);
    bf2!(20, 21, 22, 23);
    bf1!(24, 25, 26, 27);
    bf2!(28, 29, 30, 31);
    v[8] += v[12];
    v[12] += v[10];
    v[10] += v[14];
    v[14] += v[9];
    v[9] += v[13];
    v[13] += v[11];
    v[11] += v[15];
    out[0] = v[0];
    out[16] = v[1];
    out[8] = v[2];
    out[24] = v[3];
    out[4] = v[4];
    out[20] = v[5];
    out[12] = v[6];
    out[28] = v[7];
    out[2] = v[8];
    out[18] = v[9];
    out[10] = v[10];
    out[26] = v[11];
    out[6] = v[12];
    out[22] = v[13];
    out[14] = v[14];
    out[30] = v[15];
    v[24] += v[28];
    v[28] += v[26];
    v[26] += v[30];
    v[30] += v[25];
    v[25] += v[29];
    v[29] += v[27];
    v[27] += v[31];
    out[1] = v[16] + v[24];
    out[17] = v[17] + v[25];
    out[9] = v[18] + v[26];
    out[25] = v[19] + v[27];
    out[5] = v[20] + v[28];
    out[21] = v[21] + v[29];
    out[13] = v[22] + v[30];
    out[29] = v[23] + v[31];
    out[3] = v[24] + v[20];
    out[19] = v[25] + v[21];
    out[11] = v[26] + v[22];
    out[27] = v[27] + v[23];
    out[7] = v[28] + v[18];
    out[23] = v[29] + v[19];
    out[15] = v[30] + v[17];
    out[31] = v[31];
}

/// `ff_mpadsp_apply_window_float()`.
fn apply_window(
    buf: &mut [f32],
    base: usize,
    window: &[f32],
    dither_state: &mut i32,
    out: &mut [f32],
) {
    {
        let tmp: [f32; 32] = buf[base..base + 32].try_into().unwrap();
        buf[base + 512..base + 512 + 32].copy_from_slice(&tmp);
    }
    let mut sum: f32 = *dither_state as f32;
    let mut sum2: f32;
    let round = |sum: &mut f32| -> f32 {
        let s = *sum;
        *sum = 0.0;
        s
    };
    {
        let mut p = base + 16;
        for k in 0..8 {
            sum += window[k * 64] * buf[p + k * 64];
        }
        p = base + 48;
        for k in 0..8 {
            sum -= window[32 + k * 64] * buf[p + k * 64];
        }
        out[0] = round(&mut sum);
    }
    let mut w = 1usize;
    let mut w2 = 31usize;
    for j in 1..16usize {
        sum2 = 0.0;
        {
            let p = base + 16 + j;
            for k in 0..8 {
                let tmp = buf[p + k * 64];
                sum += window[w + k * 64] * tmp;
                sum2 -= window[w2 + k * 64] * tmp;
            }
        }
        {
            let p = base + 48 - j;
            for k in 0..8 {
                let tmp = buf[p + k * 64];
                sum -= window[32 + w + k * 64] * tmp;
                sum2 -= window[32 + w2 + k * 64] * tmp;
            }
        }
        out[j] = round(&mut sum);
        sum += sum2;
        out[32 - j] = round(&mut sum);
        w += 1;
        w2 -= 1;
    }
    {
        let p = base + 32;
        for k in 0..8 {
            sum -= window[32 + w + k * 64] * buf[p + k * 64];
        }
        out[16] = round(&mut sum);
    }
    *dither_state = sum as i32;
}

/// `ff_mpa_synth_filter_float()`: one 32-band subband block.
#[allow(clippy::too_many_arguments)]
fn mpa_synth_filter(
    synth_buf: &mut [f32],
    synth_buf_offset: &mut i32,
    window: &[f32],
    dither_state: &mut i32,
    samples: &mut [f32],
    incr: usize,
    sb_samples: &[f32; SBLIMIT],
) {
    let offset = *synth_buf_offset as usize;
    let mut tmp = [0f32; 32];
    dct32(&mut tmp, sb_samples);
    synth_buf[offset..offset + 32].copy_from_slice(&tmp);

    let mut dst = [0f32; 32];
    apply_window(synth_buf, offset, window, dither_state, &mut dst);
    for (i, &v) in dst.iter().enumerate() {
        samples[i * incr] = v;
    }

    *synth_buf_offset = ((offset as i32 - 32) & 511) as i32;
}

/* ------------------------------------------------------------------ */
/* Decoder context                                                     */
/* ------------------------------------------------------------------ */

#[derive(Clone, Copy, Default)]
struct SubPacket {
    type_: i32,
    size: u32,
    /// Offset into `Qdm2Context::buf`; `None` mirrors C's `data == NULL`.
    data: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct FftTone {
    level: f32,
    complex_ch: usize,
    complex_off: usize,
    /// `fft_tone_sample_table[duration][table_col]`.
    table_col: usize,
    phase: i32,
    phase_shift: i32,
    duration: usize,
    time_index: i16,
    cutoff: i32,
}

#[derive(Clone, Copy, Default)]
struct FftCoefficient {
    sub_packet: i16,
    channel: u8,
    offset: i16,
    exp: i16,
    phase: u8,
}

struct Qdm2Fft {
    complex: [[Cf; 256 + 1]; MPA_MAX_CHANNELS],
    temp: [[Cf; 256]; MPA_MAX_CHANNELS],
}

impl Default for Qdm2Fft {
    fn default() -> Self {
        Self {
            complex: [[Cf::default(); 256 + 1]; MPA_MAX_CHANNELS],
            temp: [[Cf::default(); 256]; MPA_MAX_CHANNELS],
        }
    }
}

struct Qdm2Context {
    // Parameters from the codec header (constant during playback)
    nb_channels: usize,
    channels: usize,
    group_size: i32,
    fft_size: i32,
    checksum_size: i32,
    sample_rate: i32,

    // Derived parameters
    group_order: i32,
    fft_order: i32,
    frame_size: i32,
    frequency_range: i32,
    sub_sampling: i32,
    coeff_per_sb_select: i32,
    cm_table_select: i32,

    // Packets and packet lists
    sub_packets: [SubPacket; 16],
    sub_packet_list_b: Vec<usize>,
    sub_packet_list_d: Vec<usize>,

    // FFT and tones
    fft_tones: Box<[FftTone; 1000]>,
    fft_tone_start: usize,
    fft_tone_end: usize,
    fft_coefs: Box<[FftCoefficient; 1000]>,
    fft_coefs_index: usize,
    fft_coefs_min_index: [i32; 5],
    fft_coefs_max_index: [i32; 5],
    fft_level_exp: [i32; 6],
    fft: Qdm2Fft,

    // I/O data
    buf: Vec<u8>,
    compressed_size: usize,
    output_buffer: [f32; QDM2_MAX_FRAME_SIZE * MPA_MAX_CHANNELS * 2],

    // Synthesis filter
    synth_buf: [[f32; 512 * 2]; MPA_MAX_CHANNELS],
    synth_buf_offset: [i32; MPA_MAX_CHANNELS],
    sb_samples: Box<[[[f32; SBLIMIT]; 128]; MPA_MAX_CHANNELS]>,
    samples: [f32; MPA_MAX_CHANNELS * MPA_FRAME_SIZE],

    // Mixed temporary data
    tone_level: Box<[[[f32; 64]; 30]; MPA_MAX_CHANNELS]>,
    coding_method: Box<[[[i8; 64]; 30]; MPA_MAX_CHANNELS]>,
    quantized_coeffs: Box<[[[i8; 8]; 10]; MPA_MAX_CHANNELS]>,
    tone_level_idx_base: Box<[[[i8; 8]; 30]; MPA_MAX_CHANNELS]>,
    tone_level_idx_hi1: Box<[[[[i8; 8]; 8]; 3]; MPA_MAX_CHANNELS]>,
    tone_level_idx_mid: Box<[[[i8; 8]; 26]; MPA_MAX_CHANNELS]>,
    tone_level_idx_hi2: Box<[[i8; 26]; MPA_MAX_CHANNELS]>,
    tone_level_idx: Box<[[[i8; 64]; 30]; MPA_MAX_CHANNELS]>,
    tone_level_idx_temp: Box<[[[i8; 64]; 30]; MPA_MAX_CHANNELS]>,

    // Flags
    has_errors: bool,
    superblocktype_2_3: bool,
    do_synth_filter: bool,

    sub_packet: usize,
    noise_idx: usize,
}

impl Default for Qdm2Context {
    fn default() -> Self {
        Self {
            nb_channels: 0,
            channels: 0,
            group_size: 0,
            fft_size: 0,
            checksum_size: 0,
            sample_rate: 0,
            group_order: 0,
            fft_order: 0,
            frame_size: 0,
            frequency_range: 0,
            sub_sampling: 0,
            coeff_per_sb_select: 0,
            cm_table_select: 0,
            sub_packets: [SubPacket::default(); 16],
            sub_packet_list_b: Vec::new(),
            sub_packet_list_d: Vec::new(),
            fft_tones: Box::new([FftTone::default(); 1000]),
            fft_tone_start: 0,
            fft_tone_end: 0,
            fft_coefs: Box::new([FftCoefficient::default(); 1000]),
            fft_coefs_index: 0,
            fft_coefs_min_index: [-1; 5],
            fft_coefs_max_index: [0; 5],
            fft_level_exp: [0; 6],
            fft: Qdm2Fft::default(),
            buf: Vec::new(),
            compressed_size: 0,
            output_buffer: [0.0; QDM2_MAX_FRAME_SIZE * MPA_MAX_CHANNELS * 2],
            synth_buf: [[0.0; 512 * 2]; MPA_MAX_CHANNELS],
            synth_buf_offset: [0; MPA_MAX_CHANNELS],
            sb_samples: Box::new([[[0.0; SBLIMIT]; 128]; MPA_MAX_CHANNELS]),
            samples: [0.0; MPA_MAX_CHANNELS * MPA_FRAME_SIZE],
            tone_level: Box::new([[[0.0; 64]; 30]; MPA_MAX_CHANNELS]),
            coding_method: Box::new([[[0i8; 64]; 30]; MPA_MAX_CHANNELS]),
            quantized_coeffs: Box::new([[[0i8; 8]; 10]; MPA_MAX_CHANNELS]),
            tone_level_idx_base: Box::new([[[0i8; 8]; 30]; MPA_MAX_CHANNELS]),
            tone_level_idx_hi1: Box::new([[[[0i8; 8]; 8]; 3]; MPA_MAX_CHANNELS]),
            tone_level_idx_mid: Box::new([[[0i8; 8]; 26]; MPA_MAX_CHANNELS]),
            tone_level_idx_hi2: Box::new([[0i8; 26]; MPA_MAX_CHANNELS]),
            tone_level_idx: Box::new([[[0i8; 64]; 30]; MPA_MAX_CHANNELS]),
            tone_level_idx_temp: Box::new([[[0i8; 64]; 30]; MPA_MAX_CHANNELS]),
            has_errors: false,
            superblocktype_2_3: false,
            do_synth_filter: false,
            sub_packet: 0,
            noise_idx: 0,
        }
    }
}

/// `GetBitContext` wrapper tracking the absolute offset of its buffer in
/// `Qdm2Context::buf` (needed for C's `&gb->buffer[get_bits_count(gb)/8]`).
struct BitReader<'a> {
    gb: GetBitContext<'a>,
    base: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8], base: usize) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(buf),
            base,
        }
    }

    #[inline]
    fn get_bits(&mut self, n: i32) -> u32 {
        self.gb.get_bits_le(n)
    }

    #[inline]
    fn get_bits1(&mut self) -> u32 {
        self.gb.get_bits_le(1)
    }

    #[inline]
    fn bits_left(&self) -> i32 {
        self.gb.bits_left()
    }

    #[inline]
    fn skip_bits(&mut self, n: i32) {
        self.gb.skip_bits(n)
    }

    /// Absolute byte position of the read cursor in `Qdm2Context::buf`.
    #[inline]
    fn byte_pos(&self) -> usize {
        let idx = self.gb.get_bits_count().max(0) as usize;
        self.base.saturating_add(idx / 8)
    }
}

/// `qdm2_get_vlc()`.
fn qdm2_get_vlc(gb: &mut BitReader, vlc: &qdm2_tables::Qdm2Vlc, flag: i32, depth: i32) -> i32 {
    let mut value = vlc.get_vlc2(&mut gb.gb, depth);

    // stage-2, 3 bits exponent escape sequence
    if value < 0 {
        let n = gb.get_bits(3) as i32;
        value = gb.get_bits(n + 1) as i32;
    }

    // stage-3, optional
    if flag != 0 {
        if value >= 60 {
            return 0;
        }
        let mut tmp = VLC_STAGE3_VALUES[value as usize];
        if (value & !3) > 0 {
            tmp += gb.get_bits(value >> 2) as i32;
        }
        value = tmp;
    }

    value
}

/// `qdm2_get_se_vlc()`.
fn qdm2_get_se_vlc(gb: &mut BitReader, vlc: &qdm2_tables::Qdm2Vlc, depth: i32) -> i32 {
    let value = qdm2_get_vlc(gb, vlc, 0, depth);
    if value & 1 != 0 {
        (value + 1) >> 1
    } else {
        -(value >> 1)
    }
}

/// `qdm2_packet_checksum()`.
fn qdm2_packet_checksum(data: &[u8], length: usize, value: i32) -> u16 {
    let mut value = value;
    for &b in data.iter().take(length) {
        value = value.wrapping_sub(b as i32);
    }
    (value & 0xffff) as u16
}

/* ------------------------------------------------------------------ */
/* Decoder                                                             */
/* ------------------------------------------------------------------ */

/// QDM2 decoder (`ff_qdm2_decoder`).
pub struct Qdm2Decoder {
    q: Box<Qdm2Context>,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for Qdm2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Qdm2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            q: Box::new(Qdm2Context::default()),
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// `qdm2_decode_init`: parse the QuickTime `wave`/`QDCA` extradata.
    fn decode_init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // avcodec_open2() hands the decoder a zeroed priv_data.
        *self.q = Qdm2Context::default();
        self.queue.clear();
        self.flushed = false;
        let extra = &par.extradata;
        if extra.len() < 48 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 0usize;
        let target: u64 = ((u64::from(u32::from_be_bytes(*b"frma"))) << 32)
            | u64::from(u32::from_be_bytes(*b"QDM2"));
        while extra.len() - pos > 8 {
            let mut v = [0u8; 8];
            v.copy_from_slice(&extra[pos..pos + 8]);
            if u64::from_be_bytes(v) == target {
                break;
            }
            pos += 1;
        }
        let get_be32 = |p: usize| -> u32 {
            if p + 4 <= extra.len() {
                u32::from_be_bytes([extra[p], extra[p + 1], extra[p + 2], extra[p + 3]])
            } else {
                0
            }
        };
        if extra.len() - pos < 44 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += 8;
        let size = get_be32(pos) as i32;
        pos += 4;
        // C compares `int size` against the unsigned bytes-left count.
        if (size as u32) > (extra.len() - pos) as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if get_be32(pos) != u32::from_be_bytes(*b"QDCA") {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += 4;
        pos += 4; // skip unknown

        let q = &mut self.q;
        q.nb_channels = get_be32(pos) as i32 as usize;
        q.channels = q.nb_channels;
        pos += 4;
        if q.channels == 0 || q.channels > MPA_MAX_CHANNELS {
            return Err(AVERROR_INVALIDDATA);
        }
        let sample_rate = get_be32(pos) as i32;
        pos += 4;
        if sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        q.sample_rate = sample_rate;
        let bit_rate = get_be32(pos) as i32;
        pos += 4;
        q.group_size = get_be32(pos) as i32;
        pos += 4;
        q.fft_size = get_be32(pos) as i32;
        pos += 4;
        q.checksum_size = get_be32(pos) as i32;
        let _ = pos;
        if (q.checksum_size as u32) >= (1u32 << 28) || q.checksum_size <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        q.fft_order = av_log2(q.fft_size as u32) + 1;
        if !(7..=9).contains(&q.fft_order) {
            return Err(AVERROR_PATCHWELCOME);
        }
        q.group_order = av_log2(q.group_size as u32) + 1;
        q.frame_size = q.group_size / 16;
        if q.frame_size < 0 {
            // C would carry a negative frame size into ff_get_buffer; reject.
            return Err(AVERROR_INVALIDDATA);
        }
        if q.frame_size > QDM2_MAX_FRAME_SIZE as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        q.sub_sampling = q.fft_order - 7;
        q.frequency_range = 255 / (1 << (2 - q.sub_sampling));
        if (q.frame_size * 4) >> q.sub_sampling > MPA_FRAME_SIZE as i32 {
            return Err(AVERROR_PATCHWELCOME);
        }

        let tmp = match q.sub_sampling * 2 + q.channels as i32 - 1 {
            0 => 40,
            1 => 48,
            2 => 56,
            3 => 72,
            4 => 80,
            5 => 100,
            _ => q.sub_sampling,
        };
        let mut tmp_val = 0;
        if tmp * 1000 < bit_rate {
            tmp_val = 1;
        }
        if tmp * 1440 < bit_rate {
            tmp_val = 2;
        }
        if tmp * 1760 < bit_rate {
            tmp_val = 3;
        }
        if tmp * 2240 < bit_rate {
            tmp_val = 4;
        }
        q.cm_table_select = tmp_val;

        if bit_rate <= 8000 {
            q.coeff_per_sb_select = 0;
        } else if bit_rate < 16000 {
            q.coeff_per_sb_select = 1;
        } else {
            q.coeff_per_sb_select = 2;
        }

        if q.fft_size != 1 << (q.fft_order - 1) {
            return Err(AVERROR_INVALIDDATA);
        }

        // av_tx_init(AV_TX_FLOAT_RDFT, inv, 2*fft_size, scale=0.5) is
        // instantiated per call in `qdm2_calculate_fft` via `Rdft`.
        q.sub_packet = 0;
        q.has_errors = false;
        q.do_synth_filter = false;
        q.noise_idx = 0;
        self.par = Some(par.clone());
        Ok(())
    }

    /// `qdm2_decode_sub_packet_header()`.
    fn decode_sub_packet_header(&mut self, gb: &mut BitReader, sub_packet: &mut SubPacket) {
        sub_packet.type_ = gb.get_bits(8) as i32;
        if sub_packet.type_ == 0 {
            sub_packet.size = 0;
            sub_packet.data = None;
        } else {
            sub_packet.size = gb.get_bits(8);
            if sub_packet.type_ & 0x80 != 0 {
                sub_packet.size <<= 8;
                sub_packet.size |= gb.get_bits(8);
                sub_packet.type_ &= 0x7f;
            }
            if sub_packet.type_ == 0x7f {
                sub_packet.type_ |= (gb.get_bits(8) as i32) << 8;
            }
            sub_packet.data = Some(gb.byte_pos());
        }
    }

    /// Borrowed reader over `buf[off .. off + size]`; `size` is the C
    /// logical size, clamped to the available (padded) bytes for hostile
    /// headers. Used where the buffer is a local copy, so `&mut self`
    /// methods can run while the reader is alive.
    fn slice_reader(buf: &[u8], off: usize, size: i64) -> Result<BitReader<'_>, i32> {
        let off = off.min(buf.len());
        if size < 0 || size > (i32::MAX / 8) as i64 {
            return Err(-22); // AVERROR(EINVAL), as init_get_bits8
        }
        let end = off.saturating_add(size as usize).min(buf.len());
        Ok(BitReader::new(&buf[off..end], off))
    }

    /// Owned copy of `buf[off .. off + size]` for a reader, with the
    /// absolute base offset. The copy keeps the reader independent of
    /// `&self`, so decoding methods can take `&mut self` while it is alive.
    fn owned_reader(buf: &[u8], off: usize, size: i64) -> Result<(Vec<u8>, usize), i32> {
        let off = off.min(buf.len());
        if size < 0 || size > (i32::MAX / 8) as i64 {
            return Err(-22); // AVERROR(EINVAL), as init_get_bits8
        }
        let end = off.saturating_add(size as usize).min(buf.len());
        Ok((buf[off..end].to_vec(), off))
    }

    /// `qdm2_search_subpacket_type_in_list()`.
    fn search_subpacket(
        list: &[usize],
        sub_packets: &[SubPacket; 16],
        type_: i32,
    ) -> Option<usize> {
        list.iter()
            .copied()
            .find(|&i| sub_packets[i].type_ == type_)
    }

    /// `average_quantized_coeffs()`.
    fn average_quantized_coeffs(&mut self) {
        let q = &mut self.q;
        let sel = q.coeff_per_sb_select as usize;
        let n = COEFF_PER_SB_FOR_AVG[sel][qdm2_sb_used(q.sub_sampling) - 1] as usize + 1;

        for ch in 0..q.nb_channels {
            for i in 0..n {
                let mut sum: i32 = 0;
                for j in 0..8 {
                    sum += q.quantized_coeffs[ch][i][j] as i32;
                }
                sum /= 8;
                if sum > 0 {
                    sum -= 1;
                }
                for j in 0..8 {
                    q.quantized_coeffs[ch][i][j] = sum as i8;
                }
            }
        }
    }

    /// `build_sb_samples_from_noise()`.
    fn build_sb_samples_from_noise(&mut self, sb: usize) -> Result<(), i32> {
        let tables = qdm2_tables::tables();
        let q = &mut self.q;
        if q.noise_idx >= 3840 {
            q.noise_idx -= 3840;
        }
        if q.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        for ch in 0..q.nb_channels {
            for j in 0..64 {
                // C calls SB_DITHERING_NOISE twice (two consecutive noise
                // samples, each advancing noise_idx).
                let noise0 = tables.noise_table[q.noise_idx.min(tables.noise_table.len() - 1)]
                    * SB_NOISE_ATTENUATION[sb];
                q.noise_idx += 1;
                let noise1 = tables.noise_table[q.noise_idx.min(tables.noise_table.len() - 1)]
                    * SB_NOISE_ATTENUATION[sb];
                q.noise_idx += 1;
                q.sb_samples[ch][j * 2][sb] = noise0 * q.tone_level[ch][sb][j];
                q.sb_samples[ch][j * 2 + 1][sb] = noise1 * q.tone_level[ch][sb][j];
            }
        }
        Ok(())
    }

    /// `fix_coding_method_array()`: returns `-1` where C returns `-1`,
    /// `0` otherwise.
    fn fix_coding_method_array(&mut self, sb: usize, channels: usize) -> i32 {
        const SWITCHTABLE: [i32; 23] = [
            0, 5, 1, 5, 5, 5, 5, 5, 2, 5, 5, 5, 5, 5, 5, 5, 3, 5, 5, 5, 5, 5, 4,
        ];
        for ch in 0..channels {
            let mut j = 0usize;
            while j < 64 {
                let cm_j = self.q.coding_method[ch][sb][j] as i32;
                if cm_j < 8 {
                    return -1;
                }
                let (run, case_val);
                if (cm_j - 8) > 22 {
                    run = 1;
                    case_val = 8;
                } else {
                    match SWITCHTABLE[(cm_j - 8) as usize] {
                        0 => {
                            run = 10;
                            case_val = 10;
                        }
                        1 => {
                            run = 1;
                            case_val = 16;
                        }
                        2 => {
                            run = 5;
                            case_val = 24;
                        }
                        3 => {
                            run = 3;
                            case_val = 30;
                        }
                        4 => {
                            run = 1;
                            case_val = 30;
                        }
                        5 => {
                            run = 1;
                            case_val = 8;
                        }
                        _ => {
                            run = 1;
                            case_val = 8;
                        }
                    }
                }
                for k in 0..run {
                    let jk = j + k;
                    if jk < 128 {
                        let sbjk = sb + jk / 64;
                        if sbjk > 29 {
                            continue;
                        }
                        if (self.q.coding_method[ch][sbjk][jk % 64] as i32) > cm_j && k > 0 {
                            // Two memsets at [j+k]: max(k, 3) bytes; C may
                            // write past a row. Model the spill flat and
                            // clamp at the end of the per-channel array.
                            let start = sb * 64 + jk;
                            for off in 0..k {
                                let idx = start + off;
                                if idx < 30 * 64 {
                                    self.q.coding_method[ch][idx / 64][idx % 64] = case_val as i8;
                                }
                            }
                            for off in 0..3 {
                                let idx = start + off;
                                if idx < 30 * 64 {
                                    self.q.coding_method[ch][idx / 64][idx % 64] = case_val as i8;
                                }
                            }
                        }
                    }
                }
                j += run as usize;
            }
        }
        0
    }

    /// `fill_tone_level_array()`.
    fn fill_tone_level_array(&mut self, flag: bool) {
        let q = &mut self.q;
        let sel = q.coeff_per_sb_select as usize;
        for ch in 0..q.nb_channels {
            for sb in 0..30usize {
                for i in 0..8usize {
                    let tab = COEFF_PER_SB_FOR_DEQUANT[sel][sb] as usize;
                    let tmp: i32 = if tab < (LAST_COEFF[sel] as usize - 1) {
                        q.quantized_coeffs[ch][tab + 1][i] as i32
                            * DEQUANT_TABLE[sel][tab + 1][sb] as i32
                            + q.quantized_coeffs[ch][tab][i] as i32
                                * DEQUANT_TABLE[sel][tab][sb] as i32
                    } else {
                        q.quantized_coeffs[ch][tab][i] as i32 * DEQUANT_TABLE[sel][tab][sb] as i32
                    };
                    let tmp = if tmp < 0 { tmp + 0xff } else { tmp };
                    q.tone_level_idx_base[ch][sb][i] = ((tmp / 256) & 0xff) as i8;
                }
            }
        }

        let sb_used = qdm2_sb_used(q.sub_sampling);
        if q.superblocktype_2_3 && !flag {
            for sb in 0..sb_used {
                for ch in 0..q.nb_channels {
                    for i in 0..64usize {
                        q.tone_level_idx[ch][sb][i] = q.tone_level_idx_base[ch][sb][i / 8];
                        if q.tone_level_idx[ch][sb][i] < 0 {
                            q.tone_level[ch][sb][i] = 0.0;
                        } else {
                            let idx = (q.tone_level_idx[ch][sb][i] as i32 & 0x3f) as usize;
                            q.tone_level[ch][sb][i] = FFT_TONE_LEVEL_TABLE[0][idx];
                        }
                    }
                }
            }
        } else {
            let tab = if q.superblocktype_2_3 { 0 } else { 1 };
            for sb in 0..sb_used {
                if (4..=23).contains(&sb) {
                    for ch in 0..q.nb_channels {
                        for i in 0..64usize {
                            let tmp = q.tone_level_idx_base[ch][sb][i / 8] as i32
                                - q.tone_level_idx_hi1[ch][sb / 8][i / 8][i % 8] as i32
                                - q.tone_level_idx_mid[ch][sb - 4][i / 8] as i32
                                - q.tone_level_idx_hi2[ch][sb - 4] as i32;
                            q.tone_level_idx[ch][sb][i] = (tmp & 0xff) as i8;
                            if tmp < 0 || (!q.superblocktype_2_3 && tmp == 0) {
                                q.tone_level[ch][sb][i] = 0.0;
                            } else {
                                q.tone_level[ch][sb][i] =
                                    FFT_TONE_LEVEL_TABLE[tab][(tmp & 0x3f) as usize];
                            }
                        }
                    }
                } else if sb > 4 {
                    for ch in 0..q.nb_channels {
                        for i in 0..64usize {
                            let tmp = q.tone_level_idx_base[ch][sb][i / 8] as i32
                                - q.tone_level_idx_hi1[ch][2][i / 8][i % 8] as i32
                                - q.tone_level_idx_hi2[ch][sb - 4] as i32;
                            q.tone_level_idx[ch][sb][i] = (tmp & 0xff) as i8;
                            if tmp < 0 || (!q.superblocktype_2_3 && tmp == 0) {
                                q.tone_level[ch][sb][i] = 0.0;
                            } else {
                                q.tone_level[ch][sb][i] =
                                    FFT_TONE_LEVEL_TABLE[tab][(tmp & 0x3f) as usize];
                            }
                        }
                    }
                } else {
                    for ch in 0..q.nb_channels {
                        for i in 0..64usize {
                            let tmp = q.tone_level_idx_base[ch][sb][i / 8] as i32;
                            q.tone_level_idx[ch][sb][i] = tmp as i8;
                            if tmp < 0 || (!q.superblocktype_2_3 && tmp == 0) {
                                q.tone_level[ch][sb][i] = 0.0;
                            } else {
                                q.tone_level[ch][sb][i] =
                                    FFT_TONE_LEVEL_TABLE[tab][(tmp & 0x3f) as usize];
                            }
                        }
                    }
                }
            }
        }
    }

    /// `fill_coding_method_array()` (the `superblocktype_2_3 != 0` branch;
    /// the other branch returns AVERROR_PATCHWELCOME in C).
    fn fill_coding_method_array(&mut self) -> Result<(), i32> {
        if !self.q.superblocktype_2_3 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let sel = self.q.cm_table_select;
        if !(0..5).contains(&sel) {
            return Err(AVERROR_INVALIDDATA);
        }
        for ch in 0..self.q.nb_channels {
            for sb in 0..30usize {
                for j in 0..64usize {
                    self.q.coding_method[ch][sb][j] = CODING_METHOD_TABLE[sel as usize][sb];
                }
            }
        }
        Ok(())
    }

    /// `synthfilt_build_sb_samples()`.
    fn synthfilt_build_sb_samples(
        &mut self,
        gb: &mut BitReader,
        length: i32,
        sb_min: usize,
        sb_max: usize,
    ) -> Result<(), i32> {
        let tables = qdm2_tables::tables();
        let mut sign_bits = [0i32; 16];
        // C leaves this uninitialized; we keep stale values across runs like
        // a C stack would but start from zero (documented deviation).
        let mut samples = [0f32; 10];

        if length == 0 {
            for sb in sb_min..sb_max {
                self.build_sb_samples_from_noise(sb)?;
            }
            return Ok(());
        }

        for sb in sb_min..sb_max {
            let mut channels = self.q.nb_channels;

            let joined_stereo = if self.q.nb_channels <= 1 || sb < 12 {
                0
            } else if sb >= 24 {
                1
            } else if gb.bits_left() >= 1 {
                gb.get_bits1() as i32
            } else {
                0
            };

            if joined_stereo != 0 {
                if gb.bits_left() >= 16 {
                    for sb_bit in sign_bits.iter_mut() {
                        *sb_bit = gb.get_bits1() as i32;
                    }
                }
                for j in 0..64usize {
                    if self.q.coding_method[1][sb][j] > self.q.coding_method[0][sb][j] {
                        self.q.coding_method[0][sb][j] = self.q.coding_method[1][sb][j];
                    }
                }
                if self.fix_coding_method_array(sb, self.q.nb_channels) != 0 {
                    self.build_sb_samples_from_noise(sb)?;
                    continue;
                }
                channels = 1;
            }

            for ch in 0..channels {
                if self.q.noise_idx >= 3840 {
                    self.q.noise_idx -= 3840;
                }
                let zero_encoding = if gb.bits_left() >= 1 {
                    gb.get_bits1() as i32
                } else {
                    0
                };
                let mut type34_predictor = 0.0f32;
                let mut type34_first = true;
                let mut type34_div = 0.0f32;

                let mut j = 0usize;
                while j < 128 {
                    match self.q.coding_method[ch][sb][j / 2] {
                        8 => {
                            if gb.bits_left() >= 10 {
                                if zero_encoding != 0 {
                                    for k in 0..5 {
                                        if j + 2 * k >= 128 {
                                            break;
                                        }
                                        samples[2 * k] = if gb.get_bits1() != 0 {
                                            DEQUANT_1BIT[joined_stereo as usize]
                                                [2 * gb.get_bits1() as usize]
                                        } else {
                                            0.0
                                        };
                                    }
                                } else {
                                    let n = gb.get_bits(8) as usize;
                                    if n >= 243 {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    for k in 0..5 {
                                        samples[2 * k] = DEQUANT_1BIT[joined_stereo as usize]
                                            [tables.random_dequant_index[n][k] as usize];
                                    }
                                }
                                for k in 0..5 {
                                    let noise = tables.noise_table
                                        [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                        * SB_NOISE_ATTENUATION[sb];
                                    self.q.noise_idx += 1;
                                    samples[2 * k + 1] = noise;
                                }
                            } else {
                                for s in samples.iter_mut() {
                                    *s = tables.noise_table
                                        [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                        * SB_NOISE_ATTENUATION[sb];
                                    self.q.noise_idx += 1;
                                }
                            }
                            let run = 10;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                        10 => {
                            if gb.bits_left() >= 1 {
                                let mut f: f32 = 0.81;
                                if gb.get_bits1() != 0 {
                                    f = -f;
                                }
                                let idx = ((sb + 1) * (j + 5 * ch + 1)) & 127;
                                f = (f as f64 - (tables.noise_samples[idx] as f64) * 9.0 / 40.0)
                                    as f32;
                                samples[0] = f;
                            } else {
                                samples[0] = tables.noise_table
                                    [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                    * SB_NOISE_ATTENUATION[sb];
                                self.q.noise_idx += 1;
                            }
                            let run = 1;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                        16 => {
                            if gb.bits_left() >= 10 {
                                if zero_encoding != 0 {
                                    for k in 0..5 {
                                        if j + k >= 128 {
                                            break;
                                        }
                                        samples[k] = if gb.get_bits1() == 0 {
                                            0.0
                                        } else {
                                            DEQUANT_1BIT[joined_stereo as usize]
                                                [2 * gb.get_bits1() as usize]
                                        };
                                    }
                                } else {
                                    let n = gb.get_bits(8) as usize;
                                    if n >= 243 {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    for k in 0..5 {
                                        samples[k] = DEQUANT_1BIT[joined_stereo as usize]
                                            [tables.random_dequant_index[n][k] as usize];
                                    }
                                }
                            } else {
                                for s in samples.iter_mut().take(5) {
                                    *s = tables.noise_table
                                        [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                        * SB_NOISE_ATTENUATION[sb];
                                    self.q.noise_idx += 1;
                                }
                            }
                            let run = 5;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                        24 => {
                            if gb.bits_left() >= 7 {
                                let n = gb.get_bits(7) as usize;
                                if n >= 125 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                for k in 0..3 {
                                    samples[k] =
                                        (((tables.random_dequant_type24[n][k] as f64) - 2.0) * 0.5)
                                            as f32;
                                }
                            } else {
                                for s in samples.iter_mut().take(3) {
                                    *s = tables.noise_table
                                        [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                        * SB_NOISE_ATTENUATION[sb];
                                    self.q.noise_idx += 1;
                                }
                            }
                            let run = 3;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                        30 => {
                            if gb.bits_left() >= 4 {
                                let index = qdm2_get_vlc(gb, &tables.vlc.type30, 0, 1);
                                if index < 0 || index as usize >= TYPE30_DEQUANT.len() {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                samples[0] = TYPE30_DEQUANT[index as usize];
                            } else {
                                samples[0] = tables.noise_table
                                    [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                    * SB_NOISE_ATTENUATION[sb];
                                self.q.noise_idx += 1;
                            }
                            let run = 1;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                        34 => {
                            if gb.bits_left() >= 7 {
                                if type34_first {
                                    type34_div = (1 << gb.get_bits(2)) as f32;
                                    samples[0] =
                                        ((((gb.get_bits(5) as f32) as f64) - 16.0) / 15.0) as f32;
                                    type34_predictor = samples[0];
                                    type34_first = false;
                                } else {
                                    let index = qdm2_get_vlc(gb, &tables.vlc.type34, 0, 1);
                                    if index < 0 || index as usize >= TYPE34_DELTA.len() {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    samples[0] = TYPE34_DELTA[index as usize] / type34_div
                                        + type34_predictor;
                                    type34_predictor = samples[0];
                                }
                            } else {
                                samples[0] = tables.noise_table
                                    [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                    * SB_NOISE_ATTENUATION[sb];
                                self.q.noise_idx += 1;
                            }
                            let run = 1;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                        _ => {
                            samples[0] = tables.noise_table
                                [self.q.noise_idx.min(tables.noise_table.len() - 1)]
                                * SB_NOISE_ATTENUATION[sb];
                            self.q.noise_idx += 1;
                            let run = 1;
                            self.store_samples(sb, ch, j, run, joined_stereo, &sign_bits, &samples);
                            j += run;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn store_samples(
        &mut self,
        sb: usize,
        ch: usize,
        j: usize,
        run: usize,
        joined_stereo: i32,
        sign_bits: &[i32; 16],
        samples: &[f32; 10],
    ) {
        if joined_stereo != 0 {
            for k in 0..run {
                if j + k >= 128 {
                    break;
                }
                self.q.sb_samples[0][j + k][sb] =
                    self.q.tone_level[0][sb][(j + k) / 2] * samples[k];
                if self.q.nb_channels == 2 {
                    if sign_bits[(j + k) / 8] != 0 {
                        self.q.sb_samples[1][j + k][sb] =
                            self.q.tone_level[1][sb][(j + k) / 2] * -samples[k];
                    } else {
                        self.q.sb_samples[1][j + k][sb] =
                            self.q.tone_level[1][sb][(j + k) / 2] * samples[k];
                    }
                }
            }
        } else {
            for k in 0..run {
                if j + k < 128 {
                    self.q.sb_samples[ch][j + k][sb] =
                        self.q.tone_level[ch][sb][(j + k) / 2] * samples[k];
                }
            }
        }
    }

    /// `init_quantized_coeffs_elem0()`.
    fn init_quantized_coeffs_elem0(&mut self, ch: usize, gb: &mut BitReader) -> Result<(), i32> {
        let tables = qdm2_tables::tables();
        if gb.bits_left() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut level = qdm2_get_vlc(gb, &tables.vlc.level, 0, 2);
        self.q.quantized_coeffs[ch][0][0] = level as i8;

        let mut i = 0usize;
        while i < 7 {
            if gb.bits_left() < 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let run = qdm2_get_vlc(gb, &tables.vlc.run, 0, 1) as usize + 1;
            if i + run >= 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            if gb.bits_left() < 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let diff = qdm2_get_se_vlc(gb, &tables.vlc.diff, 2);
            for k in 1..=run {
                self.q.quantized_coeffs[ch][0][i + k] =
                    (level + ((k as i32 * diff) / run as i32)) as i8;
            }
            level += diff;
            i += run;
        }
        Ok(())
    }

    /// `init_tone_level_dequantization()`.
    fn init_tone_level_dequantization(&mut self, gb: &mut BitReader) -> Result<(), i32> {
        let tables = qdm2_tables::tables();

        for ch in 0..self.q.nb_channels {
            self.init_quantized_coeffs_elem0(ch, gb)?;
            if gb.bits_left() < 16 {
                for i in 0..8 {
                    self.q.quantized_coeffs[ch][0][i] = 0;
                }
                break;
            }
        }

        let n = (self.q.sub_sampling + 1) as usize;
        for sb in 0..n {
            for ch in 0..self.q.nb_channels {
                for j in 0..8usize {
                    if gb.bits_left() < 1 {
                        break;
                    }
                    if gb.get_bits1() != 0 {
                        for k in 0..8usize {
                            if gb.bits_left() < 16 {
                                break;
                            }
                            self.q.tone_level_idx_hi1[ch][sb][j][k] =
                                qdm2_get_vlc(gb, &tables.vlc.tone_level_idx_hi1, 0, 2) as i8;
                        }
                    } else {
                        for k in 0..8usize {
                            self.q.tone_level_idx_hi1[ch][sb][j][k] = 0;
                        }
                    }
                }
            }
        }

        let n = qdm2_sb_used(self.q.sub_sampling) - 4;
        for sb in 0..n {
            for ch in 0..self.q.nb_channels {
                if gb.bits_left() < 16 {
                    break;
                }
                self.q.tone_level_idx_hi2[ch][sb] =
                    qdm2_get_vlc(gb, &tables.vlc.tone_level_idx_hi2, 0, 2) as i8;
                if sb > 19 {
                    self.q.tone_level_idx_hi2[ch][sb] =
                        self.q.tone_level_idx_hi2[ch][sb].wrapping_sub(16);
                } else {
                    for j in 0..8usize {
                        self.q.tone_level_idx_mid[ch][sb][j] = -16;
                    }
                }
            }
        }

        let n = qdm2_sb_used(self.q.sub_sampling) - 5;
        for sb in 0..n {
            for ch in 0..self.q.nb_channels {
                for j in 0..8usize {
                    if gb.bits_left() < 16 {
                        break;
                    }
                    self.q.tone_level_idx_mid[ch][sb][j] =
                        (qdm2_get_vlc(gb, &tables.vlc.tone_level_idx_mid, 0, 2) - 32) as i8;
                }
            }
        }
        Ok(())
    }

    /// `process_subpacket_9()`.
    fn process_subpacket_9(&mut self, node: usize) -> Result<(), i32> {
        let tables = qdm2_tables::tables();
        let pkt = self.q.sub_packets[node];
        let data = pkt.data.unwrap_or(0);
        let (rdata, base) = Self::owned_reader(&self.q.buf, data, pkt.size as i64)?;
        let mut gb = BitReader::new(&rdata, base);

        let sel = self.q.coeff_per_sb_select as usize;
        let n = COEFF_PER_SB_FOR_AVG[sel][qdm2_sb_used(self.q.sub_sampling) - 1] as usize + 1;

        for i in 1..n {
            for ch in 0..self.q.nb_channels {
                let mut level = qdm2_get_vlc(&mut gb, &tables.vlc.level, 0, 2);
                self.q.quantized_coeffs[ch][i][0] = level as i8;

                let mut j = 0usize;
                while j < 7 {
                    let run = qdm2_get_vlc(&mut gb, &tables.vlc.run, 0, 1) + 1;
                    let diff = qdm2_get_se_vlc(&mut gb, &tables.vlc.diff, 2);
                    if j + run as usize >= 8 {
                        return Err(-1);
                    }
                    for k in 1..=run as usize {
                        self.q.quantized_coeffs[ch][i][j + k] =
                            (level + ((k as i32 * diff) / run)) as i8;
                    }
                    level += diff;
                    j += run as usize;
                }
            }
        }
        for ch in 0..self.q.nb_channels {
            for i in 0..8 {
                self.q.quantized_coeffs[ch][0][i] = 0;
            }
        }
        Ok(())
    }

    /// `process_subpacket_10()`.
    fn process_subpacket_10(&mut self, node: Option<usize>) -> Result<(), i32> {
        if let Some(node) = node {
            let pkt = self.q.sub_packets[node];
            let data = pkt.data.unwrap_or(0);
            let (rdata, base) = Self::owned_reader(&self.q.buf, data, pkt.size as i64)?;
            let mut gb = BitReader::new(&rdata, base);
            self.init_tone_level_dequantization(&mut gb)?;
            self.fill_tone_level_array(true);
        } else {
            self.fill_tone_level_array(false);
        }
        Ok(())
    }

    /// `process_subpacket_11()`.
    fn process_subpacket_11(&mut self, node: Option<usize>) -> Result<(), i32> {
        let mut length = 0i32;
        let mut rdata: Vec<u8> = Vec::new();
        let mut base = 0usize;
        if let Some(node) = node {
            let pkt = self.q.sub_packets[node];
            let data = pkt.data.unwrap_or(0);
            (rdata, base) = Self::owned_reader(&self.q.buf, data, pkt.size as i64)?;
            length = pkt.size as i32 * 8;
        }
        let mut gb = BitReader::new(&rdata, base);

        if length >= 32 {
            let c = gb.get_bits(13) as i32;
            if c > 3 {
                self.fill_coding_method_array()?;
            }
        }
        self.synthfilt_build_sb_samples(&mut gb, length, 0, 8)
    }

    /// `process_subpacket_12()` (the C init passes `length == 0`).
    fn process_subpacket_12(&mut self, node: Option<usize>) -> Result<(), i32> {
        let mut length = 0i32;
        let mut rdata: Vec<u8> = Vec::new();
        let mut base = 0usize;
        if let Some(node) = node {
            let pkt = self.q.sub_packets[node];
            let data = pkt.data.unwrap_or(0);
            (rdata, base) = Self::owned_reader(&self.q.buf, data, 0)?;
            length = pkt.size as i32 * 8;
        }
        let mut gb = BitReader::new(&rdata, base);
        self.synthfilt_build_sb_samples(&mut gb, length, 8, qdm2_sb_used(self.q.sub_sampling))
    }

    /// `process_synthesis_subpackets()`.
    fn process_synthesis_subpackets(&mut self, list: &[usize]) -> Result<(), i32> {
        let sp = &self.q.sub_packets;
        let nodes = [
            Self::search_subpacket(list, sp, 9),
            Self::search_subpacket(list, sp, 10),
            Self::search_subpacket(list, sp, 11),
            Self::search_subpacket(list, sp, 12),
        ];
        if let Some(n) = nodes[0] {
            self.process_subpacket_9(n)?;
        }
        if let Some(n) = nodes[1] {
            self.process_subpacket_10(Some(n))?;
        } else {
            self.process_subpacket_10(None)?;
        }
        if nodes[0].is_some() && nodes[1].is_some() && nodes[2].is_some() {
            self.process_subpacket_11(nodes[2])?;
        } else {
            self.process_subpacket_11(None)?;
        }
        if nodes[0].is_some() && nodes[1].is_some() && nodes[3].is_some() {
            self.process_subpacket_12(nodes[3])?;
        } else {
            self.process_subpacket_12(None)?;
        }
        Ok(())
    }

    /// `qdm2_decode_super_block()`.
    fn decode_super_block(&mut self) -> Result<(), i32> {
        for ch in 0..MPA_MAX_CHANNELS {
            self.q.tone_level_idx_hi1[ch] = [[[0; 8]; 8]; 3];
            self.q.tone_level_idx_mid[ch] = [[0; 8]; 26];
            self.q.tone_level_idx_hi2[ch] = [0; 26];
        }
        self.q.sub_packet_list_b.clear();
        self.q.sub_packet_list_d.clear();

        self.average_quantized_coeffs();

        let compressed_size = self.q.compressed_size;
        // Local copy so readers can coexist with `&mut self` calls below.
        let buf_copy = self.q.buf.clone();
        let mut gb = BitReader::new(&buf_copy[..compressed_size.min(buf_copy.len())], 0);
        let mut header = SubPacket::default();
        self.decode_sub_packet_header(&mut gb, &mut header);

        if header.type_ < 2 || header.type_ >= 8 {
            self.q.has_errors = true;
            return Err(AVERROR_INVALIDDATA);
        }
        self.q.superblocktype_2_3 = header.type_ == 2 || header.type_ == 3;

        let mut packet_bytes: i32 = compressed_size as i32 - gb.gb.get_bits_count() / 8;

        let hdr_data = header.data.unwrap_or(0);
        let hdr_size = header.size;
        let mut gb = Self::slice_reader(&buf_copy, hdr_data, hdr_size as i64)?;

        if header.type_ == 2 || header.type_ == 4 || header.type_ == 5 {
            let mut csum = 257 * gb.get_bits(8) as i32;
            csum += 2 * gb.get_bits(8) as i32;
            csum = qdm2_packet_checksum(&self.q.buf, self.q.checksum_size as usize, csum) as i32;
            if csum != 0 {
                self.q.has_errors = true;
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.q.sub_packet_list_b.clear();
        self.q.sub_packet_list_d.clear();

        for i in 0..6 {
            self.q.fft_level_exp[i] -= 1;
            if self.q.fft_level_exp[i] < 0 {
                self.q.fft_level_exp[i] = 0;
            }
        }

        let mut next_index: u32 = 0;
        let mut i = 0usize;
        while packet_bytes > 0 {
            if i >= 16 {
                return Err(AVERROR_PATCHWELCOME);
            }

            if i > 0 {
                // seek to next block
                gb = Self::slice_reader(&buf_copy, hdr_data, hdr_size as i64)?;
                // C: skip_bits(next_index * 8) with unsigned wrap; the
                // checked reader clamps a negative result at the start.
                gb.gb.skip_bits_long(next_index.wrapping_mul(8) as i32);
                if next_index >= hdr_size {
                    break;
                }
            }

            let mut packet = SubPacket::default();
            self.decode_sub_packet_header(&mut gb, &mut packet);
            next_index = packet
                .size
                .wrapping_add((gb.gb.get_bits_count() / 8) as u32);
            let sub_packet_size: i32 =
                (if packet.size > 0xff { 1 } else { 0 }) + packet.size as i32 + 2;

            if packet.type_ == 0 {
                break;
            }

            if sub_packet_size > packet_bytes {
                if packet.type_ != 10 && packet.type_ != 11 && packet.type_ != 12 {
                    break;
                }
                packet.size = packet
                    .size
                    .wrapping_add(packet_bytes.wrapping_sub(sub_packet_size) as u32);
            }

            packet_bytes -= sub_packet_size;

            self.q.sub_packets[i] = packet;

            if packet.type_ == 8 {
                return Err(AVERROR_PATCHWELCOME);
            } else if (9..=12).contains(&packet.type_) {
                self.q.sub_packet_list_d.push(i);
            } else if packet.type_ == 13 {
                for j in 0..6 {
                    self.q.fft_level_exp[j] = gb.get_bits(6) as i32;
                }
            } else if packet.type_ == 14 {
                let tables = qdm2_tables::tables();
                for j in 0..6 {
                    self.q.fft_level_exp[j] =
                        qdm2_get_vlc(&mut gb, &tables.vlc.fft_level_exp, 0, 2);
                }
            } else if packet.type_ == 15 {
                return Err(AVERROR_PATCHWELCOME);
            } else if (16..48).contains(&packet.type_)
                && FFT_SUBPACKETS[packet.type_ as usize - 16] == 0
            {
                self.q.sub_packet_list_b.push(i);
            }

            i += 1;
        }

        if !self.q.sub_packet_list_d.is_empty() {
            let list = self.q.sub_packet_list_d.clone();
            self.process_synthesis_subpackets(&list)?;
            self.q.do_synth_filter = true;
        } else if self.q.do_synth_filter {
            self.process_subpacket_10(None)?;
            self.process_subpacket_11(None)?;
            self.process_subpacket_12(None)?;
        }
        Ok(())
    }

    /// `qdm2_fft_init_coefficient()`.
    fn fft_init_coefficient(
        &mut self,
        sub_packet: i32,
        offset: i32,
        duration: usize,
        channel: i32,
        exp: i32,
        phase: i32,
    ) {
        if self.q.fft_coefs_min_index[duration] < 0 {
            self.q.fft_coefs_min_index[duration] = self.q.fft_coefs_index as i32;
        }
        let idx = self.q.fft_coefs_index;
        self.q.fft_coefs[idx].sub_packet = (if sub_packet >= 16 {
            sub_packet - 16
        } else {
            sub_packet
        }) as i16;
        self.q.fft_coefs[idx].channel = channel as u8;
        self.q.fft_coefs[idx].offset = offset as i16;
        self.q.fft_coefs[idx].exp = exp as i16;
        self.q.fft_coefs[idx].phase = phase as u8;
        self.q.fft_coefs_index += 1;
    }

    /// `qdm2_fft_decode_tones()`.
    #[allow(clippy::similar_names)]
    fn fft_decode_tones(&mut self, duration: usize, gb: &mut BitReader, b: i32) -> Result<(), i32> {
        let tables = qdm2_tables::tables();
        let mut local_int_4: i32 = 0;
        let mut local_int_28: i32 = 0;
        let local_int_20: i32 = 2;
        let local_int_8: i32 = 4 - duration as i32;
        // `1 << ...` with large group orders is C's signed-shift UB; use the
        // x86 two's-complement result so hostile headers cannot panic.
        let local_int_10: i32 =
            (1i32).wrapping_shl((self.q.group_order - duration as i32 - 1) as u32);
        let mut offset: i32 = 1;

        while gb.bits_left() > 0 {
            if self.q.superblocktype_2_3 {
                loop {
                    let n =
                        qdm2_get_vlc(gb, &tables.vlc.fft_tone_offset[local_int_8 as usize], 1, 2);
                    if n >= 2 {
                        offset = offset.wrapping_add(n - 2);
                        break;
                    }
                    if gb.bits_left() < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    offset = 1;
                    if n == 0 {
                        local_int_4 = local_int_4.wrapping_add(local_int_10);
                        local_int_28 = local_int_28.wrapping_add(1 << local_int_8);
                    } else {
                        local_int_4 = local_int_4.wrapping_add(8i32.wrapping_mul(local_int_10));
                        local_int_28 = local_int_28.wrapping_add(8 << local_int_8);
                    }
                }
            } else {
                if local_int_10 <= 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                offset = offset.wrapping_add(qdm2_get_vlc(
                    gb,
                    &tables.vlc.fft_tone_offset[local_int_8 as usize],
                    1,
                    2,
                ));
                while offset >= local_int_10 - 1 {
                    offset = offset.wrapping_add(1 - (local_int_10 - 1));
                    local_int_4 = local_int_4.wrapping_add(local_int_10);
                    local_int_28 = local_int_28.wrapping_add(1 << local_int_8);
                }
            }

            if local_int_4 >= self.q.group_size {
                return Err(AVERROR_INVALIDDATA);
            }

            let local_int_14 = offset >> local_int_8;
            if !(0..FFT_LEVEL_INDEX_TABLE.len() as i32).contains(&local_int_14) {
                return Err(AVERROR_INVALIDDATA);
            }

            let (channel, stereo) = if self.q.nb_channels > 1 {
                (gb.get_bits1() as i32, gb.get_bits1() as i32)
            } else {
                (0, 0)
            };

            let mut exp = qdm2_get_vlc(
                gb,
                if b != 0 {
                    &tables.vlc.fft_level_exp
                } else {
                    &tables.vlc.fft_level_exp_alt
                },
                0,
                2,
            );
            exp += self.q.fft_level_exp[FFT_LEVEL_INDEX_TABLE[local_int_14 as usize] as usize];
            let exp = if exp < 0 { 0 } else { exp };

            let phase = gb.get_bits(3) as i32;
            let mut stereo_exp = 0;
            let mut stereo_phase = 0;

            if stereo != 0 {
                stereo_exp = exp - qdm2_get_vlc(gb, &tables.vlc.fft_stereo_exp, 0, 1);
                stereo_phase = phase - qdm2_get_vlc(gb, &tables.vlc.fft_stereo_phase, 0, 1);
                if stereo_phase < 0 {
                    stereo_phase += 8;
                }
            }

            if self.q.frequency_range > local_int_14 + 1 {
                let sub_packet = local_int_20.wrapping_add(local_int_28);
                if self.q.fft_coefs_index + stereo as usize >= self.q.fft_coefs.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.fft_init_coefficient(sub_packet, offset, duration, channel, exp, phase);
                if stereo != 0 {
                    self.fft_init_coefficient(
                        sub_packet,
                        offset,
                        duration,
                        1 - channel,
                        stereo_exp,
                        stereo_phase,
                    );
                }
            }
            offset += 1;
        }
        Ok(())
    }

    /// `qdm2_decode_fft_packets()`.
    fn decode_fft_packets(&mut self) -> Result<(), i32> {
        if self.q.sub_packet_list_b.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.q.fft_coefs_index = 0;
        self.q.fft_coefs_min_index = [-1; 5];

        let mut max: i32 = 256;
        for i in 0..self.q.sub_packet_list_b.len() {
            let mut min: i32 = 0;
            let mut packet: Option<usize> = None;
            for &node in &self.q.sub_packet_list_b {
                let value = self.q.sub_packets[node].type_;
                if value > min && value < max {
                    min = value;
                    packet = Some(node);
                }
            }
            max = min;

            let packet = match packet {
                Some(p) => p,
                None => return Err(AVERROR_INVALIDDATA),
            };

            if i == 0 {
                let t = self.q.sub_packets[packet].type_;
                if !(16..48).contains(&t) || FFT_SUBPACKETS[t as usize - 16] != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            let pkt = self.q.sub_packets[packet];
            let data = pkt.data.unwrap_or(0);
            let (rdata, base) = Self::owned_reader(&self.q.buf, data, pkt.size as i64)?;
            let mut gb = BitReader::new(&rdata, base);

            let type_ = pkt.type_;
            let unknown_flag =
                i32::from((32..48).contains(&type_) && FFT_SUBPACKETS[type_ as usize - 16] == 0);

            if (17..24).contains(&type_) || (33..40).contains(&type_) {
                let duration = self.q.sub_sampling + 5 - (type_ & 15);
                if (0..4).contains(&duration) {
                    // C ignores the return value here.
                    let _ = self.fft_decode_tones(duration as usize, &mut gb, unknown_flag);
                }
            } else if type_ == 31 {
                for j in 0..4 {
                    let _ = self.fft_decode_tones(j, &mut gb, unknown_flag);
                }
            } else if type_ == 46 {
                for j in 0..6 {
                    self.q.fft_level_exp[j] = gb.get_bits(6) as i32;
                }
                for j in 0..4 {
                    let _ = self.fft_decode_tones(j, &mut gb, unknown_flag);
                }
            }
        }

        let mut j: i32 = -1;
        for i in 0..5 {
            if self.q.fft_coefs_min_index[i] >= 0 {
                if j >= 0 {
                    self.q.fft_coefs_max_index[j as usize] = self.q.fft_coefs_min_index[i];
                }
                j = i as i32;
            }
        }
        if j >= 0 {
            self.q.fft_coefs_max_index[j as usize] = self.q.fft_coefs_index as i32;
        }
        Ok(())
    }

    /// `qdm2_fft_generate_tone()`.
    fn fft_generate_tone(&mut self, tone: &mut FftTone) {
        let iscale = 2.0 * std::f64::consts::PI / 512.0;

        tone.phase = tone.phase.wrapping_add(tone.phase_shift);

        let level = FFT_TONE_ENVELOPE_TABLE[tone.duration][tone.time_index as usize] * tone.level;
        let ph = (tone.phase as f64) * iscale;
        let c = Cf {
            im: (level as f64 * ph.sin()) as f32,
            re: (level as f64 * ph.cos()) as f32,
        };

        let ch = tone.complex_ch;
        let base = tone.complex_off;
        if tone.duration >= 3 || tone.cutoff >= 3 {
            self.q.fft.complex[ch][base].im += c.im;
            self.q.fft.complex[ch][base].re += c.re;
            self.q.fft.complex[ch][base + 1].im -= c.im;
            self.q.fft.complex[ch][base + 1].re -= c.re;
        } else {
            let tab = &FFT_TONE_SAMPLE_TABLE[tone.duration][tone.table_col];
            let mut f = [0f32; 6];
            f[1] = -tab[4];
            f[0] = tab[3] - tab[0];
            f[2] = ((1.0f64 - tab[2] as f64) - tab[3] as f64) as f32;
            f[3] = ((tab[1] as f64 + tab[4] as f64) - 1.0) as f32;
            f[4] = tab[0] - tab[1];
            f[5] = tab[2];
            for i in 0..2usize {
                let idx = FFT_CUTOFF_INDEX_TABLE[tone.cutoff as usize][i];
                let pos = (base as isize + idx as isize) as usize;
                self.q.fft.complex[ch][pos].re += c.re * f[i];
                self.q.fft.complex[ch][pos].im +=
                    c.im * (if tone.cutoff <= i as i32 { -f[i] } else { f[i] });
            }
            for i in 0..4usize {
                self.q.fft.complex[ch][base + i].re += c.re * f[i + 2];
                self.q.fft.complex[ch][base + i].im += c.im * f[i + 2];
            }
        }

        tone.time_index += 1;
        if (tone.time_index as i32) < ((1 << (5 - tone.duration)) - 1) {
            self.q.fft_tones[self.q.fft_tone_end] = *tone;
            self.q.fft_tone_end = (self.q.fft_tone_end + 1) % 1000;
        }
    }

    /// `qdm2_fft_tone_synthesizer()`.
    fn fft_tone_synthesizer(&mut self, sub_packet: usize) {
        let iscale = 0.25 * std::f64::consts::PI;

        for ch in 0..self.q.channels {
            for e in self.q.fft.complex[ch]
                .iter_mut()
                .take(self.q.fft_size as usize)
            {
                *e = Cf::default();
            }
        }

        // apply FFT tones with duration 4 (1 FFT period)
        if self.q.fft_coefs_min_index[4] >= 0 {
            let mut i = self.q.fft_coefs_min_index[4] as usize;
            while i < self.q.fft_coefs_max_index[4] as usize {
                if self.q.fft_coefs[i].sub_packet as i32 != sub_packet as i32 {
                    break;
                }
                let ch = if self.q.channels == 1 {
                    0
                } else {
                    self.q.fft_coefs[i].channel as usize
                };
                let exp = self.q.fft_coefs[i].exp as i32;
                let level = if exp < 0 {
                    0.0
                } else {
                    FFT_TONE_LEVEL_TABLE[if self.q.superblocktype_2_3 { 0 } else { 1 }]
                        [(exp & 63) as usize]
                };
                let phase = self.q.fft_coefs[i].phase as i32;
                let c = Cf {
                    re: (level as f64 * (phase as f64 * iscale).cos()) as f32,
                    im: (level as f64 * (phase as f64 * iscale).sin()) as f32,
                };
                let off = self.q.fft_coefs[i].offset as usize;
                self.q.fft.complex[ch][off].re += c.re;
                self.q.fft.complex[ch][off].im += c.im;
                self.q.fft.complex[ch][off + 1].re -= c.re;
                self.q.fft.complex[ch][off + 1].im -= c.im;
                i += 1;
            }
        }

        // generate existing FFT tones: C snapshots fft_tone_end once; tones
        // appended during generation are handled on the next call.
        let snapshot_end = self.q.fft_tone_end;
        while snapshot_end != self.q.fft_tone_start {
            let mut tone = self.q.fft_tones[self.q.fft_tone_start];
            self.fft_generate_tone(&mut tone);
            self.q.fft_tone_start = (self.q.fft_tone_start + 1) % 1000;
        }

        // create and generate new FFT tones with duration 0 (long) to 3 (short)
        for i in 0..4usize {
            if self.q.fft_coefs_min_index[i] >= 0 {
                let mut j = self.q.fft_coefs_min_index[i] as usize;
                while j < self.q.fft_coefs_max_index[i] as usize {
                    if self.q.fft_coefs[j].sub_packet as i32 != sub_packet as i32 {
                        break;
                    }
                    let four_i = 4 - i;
                    let offset = (self.q.fft_coefs[j].offset as i32) >> four_i;
                    let ch = if self.q.channels == 1 {
                        0
                    } else {
                        self.q.fft_coefs[j].channel as usize
                    };
                    if offset < self.q.frequency_range {
                        let cutoff = if offset < 2 {
                            offset
                        } else if offset >= 60 {
                            3
                        } else {
                            2
                        };
                        let exp = self.q.fft_coefs[j].exp as i32;
                        let level = if exp < 0 {
                            0.0
                        } else {
                            FFT_TONE_LEVEL_TABLE[if self.q.superblocktype_2_3 { 0 } else { 1 }]
                                [(exp & 63) as usize]
                        };
                        let mut tone = FftTone {
                            level,
                            complex_ch: ch,
                            complex_off: offset as usize,
                            table_col: ((self.q.fft_coefs[j].offset as i32) - (offset << four_i))
                                as usize,
                            phase: 64 * self.q.fft_coefs[j].phase as i32 - (offset << 8) - 128,
                            phase_shift: (2 * self.q.fft_coefs[j].offset as i32 + 1)
                                << (7 - four_i),
                            duration: i,
                            time_index: 0,
                            cutoff,
                        };
                        self.fft_generate_tone(&mut tone);
                    }
                    j += 1;
                }
                self.q.fft_coefs_min_index[i] = j as i32;
            }
        }
    }

    /// `qdm2_calculate_fft()`: inverse RDFT of one channel's spectrum and
    /// accumulation into the output buffer.
    fn calculate_fft(&mut self, channel: usize, rdft: &Rdft) {
        let gain: f32 = if self.q.channels == 1 && self.q.nb_channels == 2 {
            0.5
        } else {
            1.0
        };
        let fft_size = self.q.fft_size as usize;

        self.q.fft.complex[channel][0].re *= 2.0;
        self.q.fft.complex[channel][0].im = 0.0;
        self.q.fft.complex[channel][fft_size].re = 0.0;
        self.q.fft.complex[channel][fft_size].im = 0.0;

        let mut dst = [Cf::default(); 256];
        rdft.c2r(&mut dst[..fft_size], &self.q.fft.complex[channel]);
        self.q.fft.temp[channel][..fft_size].copy_from_slice(&dst[..fft_size]);

        let mut out = channel;
        for i in 0..(fft_size + 7) / 8 * 8 {
            if out < self.q.output_buffer.len() {
                self.q.output_buffer[out] += self.q.fft.temp[channel][i].re * gain;
            }
            if out + self.q.channels < self.q.output_buffer.len() {
                self.q.output_buffer[out + self.q.channels] +=
                    self.q.fft.temp[channel][i].im * gain;
            }
            out += 2 * self.q.channels;
        }
    }

    /// `qdm2_synthesis_filter()`.
    fn synthesis_filter(&mut self, index: usize, tables: &qdm2_tables::Qdm2Tables) {
        let sb_used = qdm2_sb_used(self.q.sub_sampling);

        for ch in 0..self.q.channels {
            for i in 0..8usize {
                for k in sb_used..SBLIMIT {
                    self.q.sb_samples[ch][8 * index + i][k] = 0.0;
                }
            }
        }

        for ch in 0..self.q.nb_channels {
            let mut samples_ptr = ch;
            let mut dither_state = 0i32;
            for i in 0..8usize {
                let sb = self.q.sb_samples[ch][8 * index + i];
                mpa_synth_filter(
                    &mut self.q.synth_buf[ch],
                    &mut self.q.synth_buf_offset[ch],
                    &tables.synth_window,
                    &mut dither_state,
                    &mut self.q.samples[samples_ptr..],
                    self.q.nb_channels,
                    &sb,
                );
                samples_ptr += 32 * self.q.nb_channels;
            }
        }

        let sub_sampling = 4 >> self.q.sub_sampling;
        for ch in 0..self.q.channels {
            for i in 0..self.q.frame_size as usize {
                let idx = self.q.nb_channels * sub_sampling as usize * i + ch;
                if idx < self.q.samples.len()
                    && self.q.channels * i + ch < self.q.output_buffer.len()
                {
                    self.q.output_buffer[self.q.channels * i + ch] +=
                        (1 << 23) as f32 * self.q.samples[idx];
                }
            }
        }
    }

    /// `qdm2_decode()`: one sub-packet of the 16 in a frame.
    fn decode(
        &mut self,
        tables: &qdm2_tables::Qdm2Tables,
        rdft: &Rdft,
        out: &mut [i16],
    ) -> Result<(), i32> {
        let frame_size = {
            let q = &mut self.q;
            let frame_size = q.frame_size as usize * q.channels;

            if frame_size > q.output_buffer.len() / 2 {
                return Err(AVERROR_INVALIDDATA);
            }

            // copy old block, clear new block of output samples
            q.output_buffer.copy_within(frame_size..2 * frame_size, 0);
            for e in q.output_buffer[frame_size..2 * frame_size].iter_mut() {
                *e = 0.0;
            }
            frame_size
        };

        if self.q.sub_packet == 0 {
            self.q.has_errors = false;
            self.decode_super_block()?;
        }

        if !self.q.has_errors {
            let mut ret = Ok(());
            if self.q.sub_packet == 2 {
                ret = self.decode_fft_packets();
            }
            ret?;
            self.fft_tone_synthesizer(self.q.sub_packet);
        }

        for ch in 0..self.q.channels {
            self.calculate_fft(ch, rdft);
            if !self.q.has_errors && !self.q.sub_packet_list_c_is_empty() {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        if !self.q.has_errors && self.q.do_synth_filter {
            self.synthesis_filter(self.q.sub_packet, tables);
        }

        self.q.sub_packet = (self.q.sub_packet + 1) % 16;

        for i in 0..frame_size.min(out.len()) {
            let mut value = f32_to_i32_c(self.q.output_buffer[i]);
            if value > qdm2_tables::SOFTCLIP_THRESHOLD {
                value = if value > qdm2_tables::HARDCLIP_THRESHOLD {
                    32767
                } else {
                    tables.softclip_table[(value - qdm2_tables::SOFTCLIP_THRESHOLD) as usize] as i32
                };
            } else if value < -qdm2_tables::SOFTCLIP_THRESHOLD {
                value = if value < -qdm2_tables::HARDCLIP_THRESHOLD {
                    -32767
                } else {
                    -(tables.softclip_table[(-value - qdm2_tables::SOFTCLIP_THRESHOLD) as usize]
                        as i32)
                };
            }
            out[i] = value as i16;
        }
        Ok(())
    }

    /// `qdm2_decode_frame()`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let checksum_size = self.q.checksum_size as usize;
        if data.len() < checksum_size {
            return Err(AVERROR_INVALIDDATA);
        }
        self.q.sub_packet = 0;

        // Keep the packet plus zero padding for the C bitreader overreads.
        self.q.buf.clear();
        self.q.buf.extend_from_slice(&data[..checksum_size]);
        self.q.buf.resize(checksum_size + PACKET_PADDING, 0);
        self.q.compressed_size = checksum_size;

        let tables = qdm2_tables::tables();
        let rdft = Rdft::new_inv(2 * self.q.fft_size as usize, 0.5);

        let channels = self.q.channels;
        let frame_size = self.q.frame_size as usize;
        let nb_samples = 16 * frame_size;
        let mut out = vec![0i16; nb_samples * channels];

        for i in 0..16 {
            let off = i * channels * frame_size;
            self.decode(tables, &rdft, &mut out[off..])?;
        }

        let mut bytes = Vec::with_capacity(out.len() * 2);
        for s in &out {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = nb_samples as i32;
        frame.channels = channels as i32;
        // av_channel_layout_default() for 1/2 channels.
        frame.sample_rate = self.q.sample_rate;
        frame.channel_layout = if channels == 1 { 0x4 } else { 0x3 };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Qdm2Context {
    /// `sub_packet_list_C` is never filled by the C decoder either; the
    /// check in `qdm2_decode` is kept for fidelity.
    fn sub_packet_list_c_is_empty(&self) -> bool {
        true
    }
}

impl Decoder for Qdm2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.decode_init(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.par.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_frame(pkt.data())?;
                self.queue.push_back(frame);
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
        // libavcodec's qdm2 has no flush callback; avcodec_flush_buffers
        // only drops queued frames.
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_QDM2
    }

    fn name(&self) -> &'static str {
        "qdm2"
    }
}

/// `ff_mpa_synth_init_float()` window is built in [`qdm2_tables`] from the
/// shared `ff_mpa_enwindow` table.
const _: &[i32; 257] = &ENWINDOW;

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive inverse DFT of a half-complex spectrum, interleaved exactly like
    /// `ff_tx_rdft_c2r` output (real samples in `.re`/`.im` pairs).
    fn naive_rdft_inv(src: &[Cf], len: usize) -> Vec<f32> {
        let len2 = len / 2;
        let mut full = vec![Cf::default(); len];
        full[0] = Cf {
            re: src[0].re,
            im: 0.0,
        };
        for k in 1..len2 {
            full[k] = src[k];
            full[len - k] = Cf {
                re: src[k].re,
                im: -src[k].im,
            };
        }
        full[len2] = Cf {
            re: src[len2].re,
            im: 0.0,
        };
        let mut out = Vec::with_capacity(len);
        for n in 0..len {
            let mut acc = Cf::default();
            for (k, x) in full.iter().enumerate() {
                let ang = 2.0 * std::f64::consts::PI * (k * n) as f64 / len as f64;
                let w = Cf {
                    re: ang.cos() as f32,
                    im: ang.sin() as f32,
                };
                let p = cmul(x.re, x.im, w.re, w.im);
                acc.re += p.re;
                acc.im += p.im;
            }
            out.push(acc.re * 0.5);
            out.push(acc.im * 0.5);
        }
        out
    }

    #[test]
    fn fft_inverse_matches_naive() {
        for &n in &[2usize, 4, 8, 16, 32, 128] {
            let mut seed = 0x1234_5678u32;
            let src: Vec<Cf> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let re = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let im = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                    Cf { re, im }
                })
                .collect();
            let mut dst = vec![Cf::default(); n];
            fft_permuted(&src, &mut dst, n, 1);
            let mut maxerr = 0f64;
            for k in 0..n {
                let mut acc = Cf::default();
                for (j, x) in src.iter().enumerate() {
                    let ang = 2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                    let w = Cf {
                        re: ang.cos() as f32,
                        im: ang.sin() as f32,
                    };
                    let p = cmul(x.re, x.im, w.re, w.im);
                    acc.re += p.re;
                    acc.im += p.im;
                }
                maxerr = maxerr.max((dst[k].re - acc.re).abs() as f64);
                maxerr = maxerr.max((dst[k].im - acc.im).abs() as f64);
            }
            eprintln!("fft inv n={n} maxerr {maxerr}");
            assert!(maxerr < 1e-3, "n={n} maxerr {maxerr}");
        }
    }

    #[test]
    fn rdft_matches_naive() {
        let len = 256usize;
        let mut src = vec![Cf::default(); len / 2 + 1];
        for (i, e) in src.iter_mut().enumerate() {
            e.re = ((i as f32 * 0.37).sin()) * 10.0;
            e.im = ((i as f32 * 0.11).cos()) * 3.0;
        }
        src[len / 2].im = 0.0;
        src[0].im = 0.0;

        let rdft = Rdft::new_inv(len, 0.5);
        let mut dst = vec![Cf::default(); len / 2];
        rdft.c2r(&mut dst, &src);
        // The complex output holds two real samples per entry.
        let got: Vec<f32> = dst.iter().flat_map(|c| [c.re, c.im]).collect();
        // The naive full inverse DFT of the half spectrum is real; its
        // interleaved representation stores each sample in `.re`.
        let want: Vec<f32> = naive_rdft_inv(&src, len)
            .iter()
            .step_by(2)
            .copied()
            .collect();
        let mut maxerr = 0f64;
        for (a, b) in got.iter().zip(want.iter()) {
            maxerr = maxerr.max((*a as f64 - *b as f64).abs());
        }
        eprintln!("rdft maxerr {maxerr}");
        assert!(maxerr < 1e-3, "maxerr {maxerr}");
    }

    fn par_for(extradata: &[u8], rate: i32, ch: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(1, AV_CODEC_ID_QDM2);
        p.extradata = extradata.to_vec();
        p.sample_rate = rate;
        p.ch_layout =
            rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(if ch == 2 { 3 } else { 4 });
        p
    }

    const EXTRADATA: [u8; 84] = [
        0, 0, 0, 12, 0x66, 0x72, 0x6d, 0x61, 0x51, 0x44, 0x4d, 0x32, 0, 0, 0, 36, 0x51, 0x44, 0x43,
        0x41, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0xac, 0x44, 0, 0, 0xbb, 0x80, 0, 0, 8, 0, 0, 0, 0,
        0x80, 0, 0, 2, 0, 0, 0, 0, 36, 0x51, 0x44, 0x43, 0x50, 0x3f, 0x80, 0, 0, 0, 0, 0, 0, 0x3f,
        0x80, 0, 0, 0x3f, 0x80, 0, 0, 0, 0, 0, 0x1b, 0, 0, 0, 8, 0, 0, 0, 0,
    ];

    #[test]
    fn init_parses_extradata() {
        let mut d = Qdm2Decoder::new();
        d.open(&par_for(&EXTRADATA, 44100, 1)).unwrap();
        assert_eq!(d.q.nb_channels, 1);
        assert_eq!(d.q.checksum_size, 512);
        assert_eq!(d.q.frame_size, 128);
        assert_eq!(d.q.fft_order, 8);
        assert_eq!(d.q.sub_sampling, 1);
        assert_eq!(d.q.coeff_per_sb_select, 2);
        assert_eq!(d.q.cm_table_select, 0);
    }

    #[test]
    fn truncated_extradata_rejected() {
        let mut d = Qdm2Decoder::new();
        assert_eq!(
            d.open(&par_for(&EXTRADATA[..47], 44100, 1)).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let mut d = Qdm2Decoder::new();
        assert_eq!(
            d.open(&par_for(&[0u8; 84], 44100, 1)).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn garbage_packets_never_panic() {
        // Exercise every FFT order (sub_sampling 0/1/2 -> sb_used 8/16/30)
        // and both channel counts with deterministic garbage.
        for (fft_size, channels) in [(128u32, 1u8), (128, 2), (64, 1), (256, 2), (64, 2)] {
            let mut extra = EXTRADATA.to_vec();
            extra[27] = channels;
            extra[40..44].copy_from_slice(&fft_size.to_be_bytes());
            let mut d = Qdm2Decoder::new();
            d.open(&par_for(&extra, 44100, channels as i32)).unwrap();

            let mut seed = 0x1234_5678u32;
            for round in 0..60 {
                let mut pkt = vec![0u8; 512];
                for b in pkt.iter_mut() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (seed >> 24) as u8;
                }
                if round == 0 {
                    pkt.iter_mut().for_each(|b| *b = 0);
                } else if round == 1 {
                    pkt.iter_mut().for_each(|b| *b = 0xff);
                }
                let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
                while d.receive_frame().is_ok() {}
            }
        }
    }

    #[test]
    fn short_packet_rejected() {
        let mut d = Qdm2Decoder::new();
        d.open(&par_for(&EXTRADATA, 44100, 1)).unwrap();
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0u8; 511])))
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
