//! `libavutil/tx` subset shared by the audio codecs in this crate - literal
//! port of the portable C path of `libavutil/tx.c` + `libavutil/tx_template.c`
//! (release/9.1).
//!
//! Provided transforms:
//! * [`Fft`]: `AV_TX_FLOAT_FFT` for power-of-two lengths (gather map from
//!   `ff_tx_gen_ptwo_revtab`, then the split-radix `fft*_ns` codelets).
//! * [`Imdct`]: `AV_TX_FLOAT_MDCT` inverse (`ff_tx_mdct_inv`).
//! * [`FullImdct`]: the `AV_TX_FULL_IMDCT` wrapper (`ff_tx_mdct_inv_full`).
//!
//! Bit-exactness notes:
//! * Twiddle tables are `(float)cos(i * 2*M_PI/len)` computed in double, like
//!   `RESCALE(cos(...))` upstream; MDCT pre/post rotations keep the upstream
//!   double math rounded on assignment.
//! * The AVX2 codelets round differently, so oracle references must be
//!   produced with `ffmpeg -cpuflags 0`.

#![allow(clippy::needless_range_loop)]

/// `TXComplex` (`libavutil/tx.h`).
#[derive(Clone, Copy, Default, Debug)]
pub struct Cpx {
    pub re: f32,
    pub im: f32,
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

/// `BUTTERFLIES(a0, a1, a2, a3)` from `tx_template.c`.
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
pub fn fft_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let n = b.len();
    match n {
        0 | 1 => {}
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

/// `split_radix_permutation` (`libavutil/tx.c`).
#[must_use]
pub fn split_radix_permutation(i: i32, len: i32, inv: i32) -> i32 {
    let mut len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    len >>= 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (i32::from((i & len) == 0) ^ inv)
}

/// `ff_tx_gen_ptwo_revtab` with a gather map:
/// `map[i] = -split_radix_permutation(i, len, inv) & (len - 1)`.
#[must_use]
pub fn ptwo_map(len: usize, inv: bool) -> Vec<usize> {
    (0..len)
        .map(|i| {
            let p = split_radix_permutation(i as i32, len as i32, i32::from(inv));
            ((-p) & (len as i32 - 1)) as usize
        })
        .collect()
}

/// `ff_tx_tab_<len>[i] = cos(i * 2*M_PI/len)` as float for `i < len/4`,
/// with the trailing zero entry. Indexed by log2(len).
fn sr_tabs(max_log: usize) -> Vec<Vec<f32>> {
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
    tabs
}

/// `AV_TX_FLOAT_FFT` for a power-of-two length.
///
/// The top-level `ff_tx_fft` codelet gathers through the split-radix map and
/// then runs the `fft*_ns` codelet in place.
#[derive(Clone)]
pub struct Fft {
    n: usize,
    map: Vec<usize>,
    tabs: Vec<Vec<f32>>,
    scratch: Vec<Cpx>,
}

impl Fft {
    #[must_use]
    pub fn new(n: usize, inv: bool) -> Self {
        // n == 1 is the trivial "fft1" codelet (identity).
        let map = if n > 1 { ptwo_map(n, inv) } else { vec![0] };
        let max_log = n.max(2).trailing_zeros() as usize;
        Self {
            n,
            map,
            tabs: sr_tabs(max_log),
            scratch: vec![Cpx::default(); n],
        }
    }

    /// Gather through the map, then the split-radix codelet.
    pub fn run(&mut self, src: &[Cpx], dst: &mut [Cpx]) {
        let n = self.n;
        for i in 0..n {
            self.scratch[i] = src[self.map[i]];
        }
        fft_ns(&mut self.scratch[..n], &self.tabs);
        dst[..n].copy_from_slice(&self.scratch[..n]);
    }

    /// Interleaved re/im variant matching the C `av_tx_fn` on `float` data.
    pub fn run_f32(&mut self, src: &[f32], dst: &mut [f32]) {
        let n = self.n;
        let inp: Vec<Cpx> = (0..n)
            .map(|i| Cpx {
                re: src[2 * i],
                im: src[2 * i + 1],
            })
            .collect();
        let mut out = vec![Cpx::default(); n];
        self.run(&inp, &mut out);
        for i in 0..n {
            dst[2 * i] = out[i].re;
            dst[2 * i + 1] = out[i].im;
        }
    }
}

/// Inverse MDCT exactly as `av_tx_init(AV_TX_FLOAT_MDCT, inv=1, n, scale)`
/// + `ff_tx_mdct_inv` on the portable C path.
pub struct Imdct {
    n: usize,
    /// `s->map`, already doubled for the inverse transform.
    map: Vec<usize>,
    exp: Vec<Cpx>,
    tabs: Vec<Vec<f32>>,
    scratch: Vec<Cpx>,
}

impl Imdct {
    #[must_use]
    pub fn new(n: usize, scale_d: f64) -> Self {
        let fft_len = n >> 1;
        let map = ptwo_map(fft_len.max(1), true);

        let max_log = fft_len.max(2).trailing_zeros() as usize;
        let tabs = sr_tabs(max_log);

        // ff_tx_mdct_gen_exp (theta = 1/8 for scale >= 0).
        let len4 = n >> 1;
        let theta = if scale_d < 0.0 {
            len4 as f64 + 1.0 / 8.0
        } else {
            1.0 / 8.0
        };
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

        Self {
            n,
            map,
            exp,
            tabs,
            scratch: vec![Cpx::default(); fft_len.max(1)],
        }
    }

    /// `ff_tx_mdct_inv`: `src` is `n` coefficients, `dst` is `n` samples.
    pub fn imdct(&mut self, dst: &mut [f32], src: &[f32]) {
        let len2 = self.n >> 1;
        let len4 = self.n >> 2;
        let z = &mut self.scratch[..len2.max(1)];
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

/// `AV_TX_FULL_IMDCT` wrapper: an inverse MDCT of half the output length plus
/// the upstream mirroring (`ff_tx_mdct_inv_full`).
pub struct FullImdct {
    sub: Imdct,
    n: usize,
}

impl FullImdct {
    #[must_use]
    pub fn new(n: usize, scale_d: f64) -> Self {
        Self {
            sub: Imdct::new(n, scale_d),
            n,
        }
    }

    /// `src` is `n` coefficients; `dst` receives `2*n` samples.
    pub fn imdct(&mut self, dst: &mut [f32], src: &[f32]) {
        let n = self.n;
        let len = n << 1;
        let len2 = len >> 1;
        let len4 = len >> 2;
        self.sub.imdct(&mut dst[len4..len4 + n], src);
        for i in 0..len4 {
            dst[i] = -dst[len2 - i - 1];
            dst[len - i - 1] = dst[len2 + i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for n in [16usize, 32, 64, 128, 512] {
            let tabs = sr_tabs(n.trailing_zeros() as usize);
            let x: Vec<Cpx> = (0..n)
                .map(|i| Cpx {
                    re: ((i * 7 + 1) as f32).sin(),
                    im: ((i * 3 + 2) as f32).cos(),
                })
                .collect();
            let want = naive_dft(&x, -1.0);
            // The SR codelet consumes preshuffled input (GATHER map of the
            // inverse transform).
            let perm = ptwo_map(n, true);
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
            assert_eq!(sorted.len(), n, "n={n} permutation not injective");
        }
    }

    #[test]
    fn fft_inverse_matches_forward_permutation() {
        // inv only changes the map; running with the inverse map must invert
        // the forward transform (up to the 1/n scaling of the naive DFT).
        for &n in &[64usize, 128, 256, 512] {
            let src: Vec<Cpx> = (0..n)
                .map(|i| Cpx {
                    re: ((i as f64 * 0.37).sin()) as f32,
                    im: ((i as f64 * 0.11).cos()) as f32,
                })
                .collect();
            let mut fwd = Fft::new(n, false);
            let mut inv = Fft::new(n, true);
            let mut freq = vec![Cpx::default(); n];
            fwd.run(&src, &mut freq);
            let mut back = vec![Cpx::default(); n];
            inv.run(&freq, &mut back);
            let maxv = src
                .iter()
                .fold(0.0f32, |a, b| a.max(b.re.abs().max(b.im.abs())));
            for (i, (a, b)) in src.iter().zip(&back).enumerate() {
                // Unnormalised inverse DFT: back == n * src.
                let e = ((a.re - b.re / n as f32).abs()).max((a.im - b.im / n as f32).abs());
                assert!(e <= 1e-3 * maxv.max(1.0), "n={n} [{i}]: error {e}");
            }
        }
    }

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
        for n in [64usize, 128, 256, 1024] {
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

    #[test]
    fn full_imdct_smoke() {
        let n = 128usize;
        let src: Vec<f32> = (0..n).map(|i| ((i as f64 * 0.3).sin()) as f32).collect();
        let mut m = FullImdct::new(n, 1.0 / 32768.0);
        let mut got = vec![0f32; 2 * n];
        m.imdct(&mut got, &src);
        assert!(got.iter().all(|v| v.is_finite()));
    }
}
