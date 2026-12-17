//! AAC encoder MDCT - literal port of the `AV_TX_FLOAT_MDCT` forward path
//! used by `aacenc.c` (`av_tx_init(&s->mdct1024, ..., 1024, &scale, 0)` with
//! `scale = 32768.0f`), from `libavutil/tx_template.c`, `libavutil/tx.c` and
//! the split-radix FFT in the same files.
//!
//! The sub-FFT of length 512 (or 64 for the short MDCT) is requested in-place
//! with `FF_TX_PRESHUFFLE` and a scatter map, so the MDCT folding loop applies
//! the permutation while copying and the FFT itself runs in-place on the
//! split-radix recursion.
//!
//! All arithmetic is the C source's exact sequence of float operations
//! (`CMUL`, `BF`, `FOLD`); no FMA contraction ever happens, matching a
//! generic x86-64 C build.

use std::sync::OnceLock;

/// `AVComplexFloat`
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Cf {
    pub re: f32,
    pub im: f32,
}

#[inline]
fn cf(re: f32, im: f32) -> Cf {
    Cf { re, im }
}

/// `CMUL(dre, dim, are, aim, bre, bim)` for float.
#[inline]
fn cmul(are: f32, aim: f32, bre: f32, bim: f32) -> Cf {
    Cf {
        re: are * bre - aim * bim,
        im: are * bim + aim * bre,
    }
}

/// `BF(x, y, a, b)`
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

/* ------------------------------------------------------------------ */
/* Shared FFT cosine tables (`ff_tx_tab_N_float`), generated lazily.    */
/* ------------------------------------------------------------------ */

const SR_TABLES: [usize; 7] = [8, 16, 32, 64, 128, 256, 512];

fn sr_tab_init(len: usize) -> Vec<f32> {
    // double freq = 2*M_PI/len; tab[i] = (float)cos(i*freq); tab[len/4] = 0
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
    let idx = SR_TABLES.iter().position(|&l| l == len).expect("fft table size");
    TABS[idx].get_or_init(|| sr_tab_init(len))
}

/* ------------------------------------------------------------------ */
/* Split-radix in-place no-stride FFT (`ff_tx_fft*_ns`).               */
/* ------------------------------------------------------------------ */

fn fft2_ns(b: &mut [Cf]) {
    let (a0, a1) = (b[0], b[1]);
    let (t_re, y0_re) = bf(a0.re, a1.re);
    let (t_im, y0_im) = bf(a0.im, a1.im);
    b[0] = cf(y0_re, y0_im);
    b[1] = cf(t_re, t_im);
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
    b[0] = cf(d0re, d0im);
    b[1] = cf(d1re, d1im);
    b[2] = cf(d2re, d2im);
    b[3] = cf(d3re, d3im);
}

/// `BUTTERFLIES` with the `q1, q2, q5, q6` temporaries already computed by
/// the `TRANSFORM` call.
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
    // BF(q3, q5, q5, q1)
    let q3 = q5 - q1;
    q5 = q5 + q1;
    // BF(a2.re, a0.re, r0, q5)
    let a2re = r0 - q5;
    let a0re = r0 + q5;
    // BF(a3.im, a1.im, i1, q3)
    let a3im = i1 - q3;
    let a1im = i1 + q3;
    // BF(q4, q6, q2, q6)
    let q4 = q2 - q6;
    q6 = q2 + q6;
    // BF(a3.re, a1.re, r1, q4)
    let a3re = r1 - q4;
    let a1re = r1 + q4;
    // BF(a2.im, a0.im, i0, q6)
    let a2im = i0 - q6;
    let a0im = i0 + q6;
    (cf(a0re, a0im), cf(a1re, a1im), cf(a2re, a2im), cf(a3re, a3im))
}

/// `TRANSFORM(a0, a1, a2, a3, wre, wim)`.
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
    // BF(t1, b[5].re, b[4].re, -b[5].re); BF(t2, b[5].im, b[4].im, -b[5].im);
    let t1 = b[4].re + b[5].re;
    let t2 = b[4].im + b[5].im;
    b[5] = cf(b[4].re - b[5].re, b[4].im - b[5].im);
    // BF(t5, b[7].re, b[6].re, -b[7].re); BF(t6, b[7].im, b[6].im, -b[7].im);
    let t5 = b[6].re + b[7].re;
    let t6 = b[6].im + b[7].im;
    b[7] = cf(b[6].re - b[7].re, b[6].im - b[7].im);

    // BUTTERFLIES(dst[0], dst[2], dst[4], dst[6]);
    {
        let (n0, n1, n2, n3) = butterflies_like(b[0], b[2], b[4], b[6], t1, t2, t5, t6);
        b[0] = n0;
        b[2] = n1;
        b[4] = n2;
        b[6] = n3;
    }
    // TRANSFORM(dst[1], dst[3], dst[5], dst[7], cos, cos);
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

/// `ff_tx_fft_sr_combine()`
fn fft_sr_combine(z: &mut [Cf], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    // C: for (i = 0; i < len; i += 4) { 8 transforms; z += 8; cos += 8; wim -= 8; }
    // so there are len/4 iterations, both z and cos offsets advance by 8.
    for it in 0..len / 4 {
        let zo = it * 8;
        let co = it * 8;
        for j in 0..8 {
            let wre = cos[co + j];
            let wim = cos[o1 - co - j];
            let (n0, n1, n2, n3) =
                transform(z[zo + j], z[zo + o1 + j], z[zo + o2 + j], z[zo + o3 + j], wre, wim);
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

/* ------------------------------------------------------------------ */
/* Permutation (`split_radix_permutation`, `ff_tx_gen_ptwo_revtab`)      */
/* ------------------------------------------------------------------ */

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

/* ------------------------------------------------------------------ */
/* Forward MDCT (`ff_tx_mdct_fwd`)                                      */
/* ------------------------------------------------------------------ */

pub struct Mdct {
    len: usize,
    /// Pre-baked exptab (`ff_tx_mdct_gen_exp`), len/2 entries.
    exp: Vec<Cf>,
    /// Sub-FFT permutation applied during folding (`s->map`), len/2 entries.
    map: Vec<i32>,
    /// Scratch for the in-place FFT, len/2 complex.
    scratch: std::cell::RefCell<Vec<Cf>>,
    /// Interleaved scratch for the AVX2-order sub-transform.
    flat: std::cell::RefCell<Vec<f32>>,
}

impl Mdct {
    /// `av_tx_init(..., AV_TX_FLOAT_MDCT, 0 /* forward */, len, &scale, 0)`.
    pub fn new(len: usize, scale: f32) -> Self {
        // ff_tx_mdct_init: sub FFT of len/2, in-place, preshuffle, scatter map.
        // On x86-64 with AVX2 the selected sub-FFT is
        // `ff_tx_fft_sr_ns_float_avx2`, whose split-radix parity map (basis 8,
        // interleave 2) is what the folding loop applies.
        let sub_len = len / 2;
        let map = crate::aacenc_fft::parity_map(sub_len, 8, 2);

        // ff_tx_mdct_gen_exp(s, NULL) for the forward transform.
        let len4 = len >> 1;
        let scale_d = scale as f64;
        let theta = if scale_d < 0.0 { len4 as f64 } else { 0.0 } + 1.0 / 8.0;
        let scale = scale_d.abs().sqrt();
        let mut exp = vec![Cf::default(); len4];
        for (i, e) in exp.iter_mut().enumerate() {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + theta) / len4 as f64;
            *e = cf((alpha.cos() * scale) as f32, (alpha.sin() * scale) as f32);
        }

        Self {
            len,
            exp,
            map,
            scratch: std::cell::RefCell::new(vec![Cf::default(); sub_len]),
            flat: std::cell::RefCell::new(vec![0f32; sub_len * 2]),
        }
    }

    /// `ff_tx_mdct_fwd()`: `dst` gets len samples, `src` holds 2*len samples.
    pub fn calc(&self, dst: &mut [f32], src: &[f32]) {
        let mut z = self.scratch.borrow_mut();
        let z = &mut z[..self.len >> 1];
        self.fold(z, src);
        {
            let mut flat = self.flat.borrow_mut();
            let flat = &mut flat[..self.len];
            for (i, c) in z.iter().enumerate() {
                flat[2 * i] = c.re;
                flat[2 * i + 1] = c.im;
            }
            crate::aacenc_fft::fft_sr_ns_avx2(flat, self.len >> 1);
            for (i, c) in z.iter_mut().enumerate() {
                c.re = flat[2 * i];
                c.im = flat[2 * i + 1];
            }
        }
        self.post(dst, z);
    }

    /// Folding and pre-reindexing stage of `ff_tx_mdct_fwd()`.
    fn fold(&self, z: &mut [Cf], src: &[f32]) {
        let len = self.len;
        let len2 = len >> 1;
        let len3 = len2 * 3;
        let exp = &self.exp;

        for i in 0..len2 {
            let k = 2 * i;
            let idx = self.map[i] as usize;
            let tmp = if k < len2 {
                cf(
                    -src[len2 + k] + src[len2 - 1 - k],
                    -src[len3 + k] + -src[len3 - 1 - k],
                )
            } else {
                cf(
                    -src[len2 + k] + -src[5 * len2 - 1 - k],
                    src[k - len2] + -src[len3 - 1 - k],
                )
            };
            // C: CMUL(z[idx].im, z[idx].re, tmp.re, tmp.im, exp[i].re, exp[i].im);
            let a = cmul(tmp.re, tmp.im, exp[i].re, exp[i].im);
            z[idx].im = a.re;
            z[idx].re = a.im;
        }
    }

    /// Post-rotation stage of `ff_tx_mdct_fwd()`.
    fn post(&self, dst: &mut [f32], z: &[Cf]) {
        let len4 = self.len >> 2;
        let exp = &self.exp;
        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let src1 = z[i1];
            let src0 = z[i0];
            // CMUL(dst[2*i1 + 1], dst[2*i0], src0.re, src0.im, exp[i0].im, exp[i0].re);
            let a = cmul(src0.re, src0.im, exp[i0].im, exp[i0].re);
            dst[2 * i1 + 1] = a.re;
            dst[2 * i0] = a.im;
            // CMUL(dst[2*i0 + 1], dst[2*i1], src1.re, src1.im, exp[i1].im, exp[i1].re);
            let a = cmul(src1.re, src1.im, exp[i1].im, exp[i1].re);
            dst[2 * i0 + 1] = a.re;
            dst[2 * i1] = a.im;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_naive_dft() {
        // Compare the split-radix FFT against a naive DFT for n=512.
        let n = 512usize;
        let mut input = vec![Cf::default(); n];
        for (i, v) in input.iter_mut().enumerate() {
            *v = cf((i as f32 * 0.71).sin(), (i as f32 * 0.37).cos());
        }
        let mut map = vec![0i32; n];
        for i in 0..n as i32 {
            map[(-split_radix_permutation(i, n as i32, 0) & (n as i32 - 1)) as usize] = i;
        }
        let mut b = vec![Cf::default(); n];
        for i in 0..n {
            b[map[i] as usize] = input[i];
        }
        fft_ns(n, &mut b);
        let mut err: f64 = 0.0;
        for k in 0..n {
            let (mut re, mut im) = (0f64, 0f64);
            for (j, x) in input.iter().enumerate() {
                let phase = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                re += x.re as f64 * phase.cos() - x.im as f64 * phase.sin();
                im += x.re as f64 * phase.sin() + x.im as f64 * phase.cos();
            }
            let d = ((b[k].re as f64 - re).powi(2) + (b[k].im as f64 - im).powi(2)).sqrt();
            err = err.max(d);
        }
        assert!(err < 1e-2, "fft error {err}");
    }
}


