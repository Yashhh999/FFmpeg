//! Filter batch 48: convolve/deconvolve/xcorrelate, fftfilt and fftdnoiz
//! (wave-126).
//!
//! Clean-room ports of `libavfilter/vf_convolve.c`,
//! `libavfilter/vf_fftfilt.c` and `libavfilter/vf_fftdnoiz.c` (with
//! `libavfilter/window_func.h`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: the three upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `convolve`, `deconvolve`, `xcorrelate`,
//! `fftfilt` and `fftdnoiz`. All are deterministic scalar C once
//! `-cpuflags 0` disables SIMD and `-filter_threads 1` forces a single slice
//! job. None needs a GPU, an external library or a codec. Their only shared
//! dependency is libavutil's `tx` (FFT/RDFT); the scalar algorithm is
//! re-stated here exactly so the module stays self-contained:
//!
//! * `AV_TX_FLOAT_FFT` for a power-of-two length resolves to the generic
//!   `ff_tx_fft` wrapper (split-radix input permutation
//!   `split_radix_permutation`) around the `fftN_ns` split-radix codelets.
//!   Lengths 1 and 3 are the `null` codelet and the radix-3 `fft3` codelet.
//! * `AV_TX_FLOAT_RDFT` wraps an FFT of half the length with the
//!   half-complex post-rotation (`rdft_r2c`/`rdft_c2r`).
//!
//! `vf_detelecine.c` is a documented reject (`.rustmpeg/JOURNAL.md`:
//! "detelecine 9.1 is not oracle-stable") and was not picked. The rest of
//! the PENDING `vf_*` pool is dominated by GPU/hwaccel filters,
//! external-library wrappers (lcms2, quirc, freetype, libass, ...), DNN
//! filters and codec-backed filters (Snow).
//!
//! Twiddle tables are `cos(2*pi*i/N)` computed in double and rounded to f32,
//! with a zero padding entry at `N/4` exactly like upstream. The inverse FFT
//! uses the same butterflies with the AC-reversed permutation (upstream's
//! direction flip), not conjugated twiddles.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `convolve` / `deconvolve`:
//!   - `planes` (int, default 7, range 0..15).
//!   - `impulse` (int, default `all` 1, range 0..1, unit `impulse`):
//!     `first`=0, `all`=1.
//!   - `noise` (float, default 1e-7, range 0..1).
//!   - Positional: `planes impulse noise`.
//! * `xcorrelate`:
//!   - `planes` (int, default 7, range 0..15).
//!   - `secondary` (int, default `all` 1, range 0..1, unit `impulse`):
//!     `first`=0, `all`=1.
//!   - Positional: `planes secondary`.
//! * `fftfilt`:
//!   - `dc_Y`, `dc_U`, `dc_V` (int, default 0, range 0..1000).
//!   - `weight_Y` (string, default "1"), `weight_U`, `weight_V` (string,
//!     default NULL; unset chroma weights inherit).
//!   - `eval` (int, default `init` 0, range 0..1): `init`/`frame`.
//!   - Positional: `dc_Y dc_U dc_V weight_Y weight_U weight_V eval`.
//!   - Expression variables: `X`, `Y`, `W`, `H`, `N`, `WS`, `HS`; functions
//!     `weight_Y`, `weight_U`, `weight_V` (read the vertical spectrum).
//! * `fftdnoiz`:
//!   - `sigma` (float, default 1, range 0..100).
//!   - `amount` (float, default 1, range 0.01..1).
//!   - `block` (int, default 32, range 8..256).
//!   - `overlap` (float, default 0.5, range 0.2..0.8).
//!   - `method` (int, default `wiener` 0, range 0..1): `wiener`/`hard`.
//!   - `prev`, `next` (int, default 0, range 0..1).
//!   - `planes` (int, default 7, range 0..15).
//!   - `window` (int, default `hanning`, range 0..`NB_WFUNC-1`, unit
//!     `win_func`): rect, bartlett, hann/hanning, hamming, blackman, welch,
//!     flattop, bharris, bnuttall, bhann, sine, nuttall, lanczos, gauss,
//!     tukey, dolph, cauchy, parzen, poisson, bohman, kaiser.
//!   - Positional: `sigma amount block overlap method prev next planes
//!     window`.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all` (and named unit constants),
//! then the `write_number()` conversions (`llrint` for integers, a float
//! cast for floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name tables
//! (`CONVOLVE_FORMATS`, `FFTFILT_FORMATS`, `FFTDNOIZ_FORMATS`) and resolved
//! against the crate's pixel format descriptors.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit processing paths are implemented (the task scope).
//!   `fftdnoiz` and `fftfilt` return `EINVAL` for >8-bit input.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting), so every per-slice loop runs sequentially in C order.
//! * Runtime `process_command` updates and timeline `is_disabled` handling
//!   are not modelled: options apply at configure time.
//! * `convolve`/`deconvolve`/`xcorrelate` are two-input filters. The C
//!   framesync/activate plumbing is exposed as [`ConvolveFilter::process`]
//!   (main + impulse frame) and [`ConvolveFilter::push_main`] /
//!   [`ConvolveFilter::push_impulse`]; the graph plumbing itself is not
//!   modelled.
//! * `fftdnoiz` buffers frames for `prev`/`next`: [`FftDnoizFilter::push_frame`]
//!   can return no frame, and [`FftDnoizFilter::flush`] drains the delayed
//!   one at EOF.
//! * `fftdnoiz`'s `block` must be a power of two here (upstream also accepts
//!   PFA lengths through av_tx; only the ptwo/1/3 codelets are ported).
//! * `convolve`/`xcorrelate` with a `planes` mask that skips a plane write
//!   only the selected planes into a fresh, uninitialized output frame:
//!   the other plane bytes are nondeterministic in C, so only full masks
//!   are oracle-testable (`fftdnoiz` copies unselected planes instead).
//!
//! # Traps preserved
//!
//! * `convolve`'s FFT length is `1 << av_log2(2*max(w,h) - 1)` - the next
//!   power of two at least `2n-1`, which for a power-of-two plane is just
//!   `n` (a circular convolution, not linear). `get_output` scatters the
//!   four wrapped quadrants into `h/2` x `w/2` windows, so odd rows/columns
//!   of the output are never written.
//! * `xcorrelate` overwrites the input frame in place over the full plane
//!   and scales by `(1/n^2) * (255 * 16)`; its input is zero-padded (no
//!   mirror) and normalized by the per-plane mean and standard deviation.
//! * `fftfilt`'s RDFT length is `1 << (32 - clz(w))`, i.e. the next power of
//!   two strictly greater than `w` when `w` is a power of two; rows are
//!   mirror-padded by `copy_rev` and the inverse is scaled by
//!   `1/(hlen*vlen)` with `lrintf`. `N` in expressions is the 0-based frame
//!   counter (the C `frame_count_out` at `filter_frame` time).
//! * `fftdnoiz`'s window LUT has `block+1` points; `o = lrintf(block *
//!   overlap)`; overlapping blocks read pixels already written by earlier
//!   blocks (the C in-place path); the temporal FFT has length
//!   `1+prev+next` (radix-3 for 3); the first frame is duplicated for
//!   `prev`; the last is flushed at EOF.

#![allow(
    clippy::too_many_arguments,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::comparison_chain,
    clippy::if_same_then_else,
    clippy::option_if_let_else,
    clippy::redundant_clone,
    clippy::unnecessary_wraps,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::assign_op_pattern,
    clippy::precedence,
    clippy::field_reassign_with_default,
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::large_stack_arrays,
    clippy::excessive_precision,
    clippy::nonminimal_bool,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::unnecessary_literal_bound,
    clippy::needless_pass_by_value,
    clippy::assigning_clones,
    clippy::collapsible_if,
    clippy::manual_clamp
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, av_pix_fmt_desc_get};

const EINVAL: i32 = -22;

// =====================================================================
// libavutil/tx scalar float FFT / RDFT (split-radix), release/9.1
// =====================================================================

/// Complex float sample (`AVComplexFloat`).
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Cpx {
    pub re: f32,
    pub im: f32,
}

impl Cpx {
    const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

/// `split_radix_permutation()` (`libavutil/tx.c`), literal recursion.
fn split_radix_permutation(i: i32, len: i32, inv: bool) -> i32 {
    let len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    let len = len >> 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ (inv as i32))
}

/// `ff_tx_gen_ptwo_revtab()` gather map for a power-of-two FFT.
fn ptwo_map(len: usize, inv: bool) -> Vec<u32> {
    (0..len)
        .map(|i| ((-split_radix_permutation(i as i32, len as i32, inv)) & (len as i32 - 1)) as u32)
        .collect()
}

/// Twiddle table `ff_tx_tab_N`: `cos(2*pi*i/N)` for `i < N/4`, then a zero
/// padding entry.
fn fft_twiddles(n: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(n / 4 + 1);
    let freq = 2.0 * std::f64::consts::PI / n as f64;
    for i in 0..n / 4 {
        t.push((i as f64 * freq).cos() as f32);
    }
    t.push(0.0);
    t
}

/// `BF(x, y, a, b)`: `x = a - b; y = a + b`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

/// `CMUL(dre, dim, are, aim, bre, bim)`.
#[inline]
fn cmul(a: Cpx, b: Cpx) -> Cpx {
    Cpx::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// The `BUTTERFLIES` + `TRANSFORM` macro pair, as one function. `t` carries
/// the macro-local temporaries across calls in the C expansion order.
#[inline]
fn transform(a0: &mut Cpx, a1: &mut Cpx, a2: &mut Cpx, a3: &mut Cpx, wre: f32, wim: f32) {
    let (t1, t2) = {
        let m = cmul(*a2, Cpx::new(wre, -wim));
        (m.re, m.im)
    };
    let (t5, t6) = {
        let m = cmul(*a3, Cpx::new(wre, wim));
        (m.re, m.im)
    };
    let (r0, i0) = (a0.re, a0.im);
    let (r1, i1) = (a1.re, a1.im);
    // BF(t3, t5, t5, t1);
    let (t3, t5n) = bf(t5, t1);
    // BF(a2.re, a0.re, r0, t5);
    let (a2re, a0re) = bf(r0, t5n);
    // BF(a3.im, a1.im, i1, t3);
    let (a3im, a1im) = bf(i1, t3);
    // BF(t4, t6, t2, t6);
    let (t4, t6n) = bf(t2, t6);
    // BF(a3.re, a1.re, r1, t4);
    let (a3re, a1re) = bf(r1, t4);
    // BF(a2.im, a0.im, i0, t6);
    let (a2im, a0im) = bf(i0, t6n);
    a0.re = a0re;
    a0.im = a0im;
    a1.re = a1re;
    a1.im = a1im;
    a2.re = a2re;
    a2.im = a2im;
    a3.re = a3re;
    a3.im = a3im;
}

/// `ff_tx_fft4_ns`.
fn fft4(src: &[Cpx]) -> Vec<Cpx> {
    let mut dst = vec![Cpx::default(); 4];
    let (t3, t1) = bf(src[0].re, src[1].re);
    let (t8, t6) = bf(src[3].re, src[2].re);
    let (d2re, d0re) = bf(t1, t6);
    let (t4, t2) = bf(src[0].im, src[1].im);
    let (t7, t5) = bf(src[2].im, src[3].im);
    let (d3im, d1im) = bf(t4, t8);
    let (d3re, d1re) = bf(t3, t7);
    let (d2im, d0im) = bf(t2, t5);
    dst[0] = Cpx::new(d0re, d0im);
    dst[1] = Cpx::new(d1re, d1im);
    dst[2] = Cpx::new(d2re, d2im);
    dst[3] = Cpx::new(d3re, d3im);
    dst
}

/// `ff_tx_fft8_ns`.
fn fft8(src: &[Cpx]) -> Vec<Cpx> {
    let mut dst = fft4(src);
    dst.resize(8, Cpx::default());
    let cos = fft_twiddles(8)[1];
    let (t1, d5re) = bf(src[4].re, -src[5].re);
    let (t2, d5im) = bf(src[4].im, -src[5].im);
    let (t5, d7re) = bf(src[6].re, -src[7].re);
    let (t6, d7im) = bf(src[6].im, -src[7].im);
    dst[5] = Cpx::new(d5re, d5im);
    dst[7] = Cpx::new(d7re, d7im);
    // BUTTERFLIES(dst[0], dst[2], dst[4], dst[6]);
    {
        let (a0, a1) = (dst[0], dst[2]);
        let (r0, i0) = (a0.re, a0.im);
        let (r1, i1) = (a1.re, a1.im);
        let (t3, t5b) = bf(t5, t1);
        let (a2re, a0re) = bf(r0, t5b);
        let (a3im, a1im) = bf(i1, t3);
        let (t4, t6b) = bf(t2, t6);
        let (a3re, a1re) = bf(r1, t4);
        let (a2im, a0im) = bf(i0, t6b);
        dst[0] = Cpx::new(a0re, a0im);
        dst[2] = Cpx::new(a1re, a1im);
        dst[4] = Cpx::new(a2re, a2im);
        dst[6] = Cpx::new(a3re, a3im);
    }
    // TRANSFORM(dst[1], dst[3], dst[5], dst[7], cos, cos);
    {
        let mut a0 = dst[1];
        let mut a1 = dst[3];
        let mut a2 = dst[5];
        let mut a3 = dst[7];
        transform(&mut a0, &mut a1, &mut a2, &mut a3, cos, cos);
        dst[1] = a0;
        dst[3] = a1;
        dst[5] = a2;
        dst[7] = a3;
    }
    dst
}

/// `ff_tx_fft16_ns`.
fn fft16(src: &[Cpx]) -> Vec<Cpx> {
    let mut dst = vec![Cpx::default(); 16];
    dst[0..8].copy_from_slice(&fft8(&src[0..8]));
    dst[8..12].copy_from_slice(&fft4(&src[8..12]));
    dst[12..16].copy_from_slice(&fft4(&src[12..16]));
    let tab = fft_twiddles(16);
    let (c1, c2, c3) = (tab[1], tab[2], tab[3]);
    let (t1, t2, t5, t6) = (dst[8].re, dst[8].im, dst[12].re, dst[12].im);
    {
        let (a0, a1) = (dst[0], dst[4]);
        let (r0, i0) = (a0.re, a0.im);
        let (r1, i1) = (a1.re, a1.im);
        let (t3, t5b) = bf(t5, t1);
        let (a2re, a0re) = bf(r0, t5b);
        let (a3im, a1im) = bf(i1, t3);
        let (t4, t6b) = bf(t2, t6);
        let (a3re, a1re) = bf(r1, t4);
        let (a2im, a0im) = bf(i0, t6b);
        dst[0] = Cpx::new(a0re, a0im);
        dst[4] = Cpx::new(a1re, a1im);
        dst[8] = Cpx::new(a2re, a2im);
        dst[12] = Cpx::new(a3re, a3im);
    }
    for (i0, i1, i2, i3, wre, wim) in [
        (2usize, 6usize, 10usize, 14usize, c2, c2),
        (1, 5, 9, 13, c1, c3),
        (3, 7, 11, 15, c3, c1),
    ] {
        let (mut a0, mut a1, mut a2, mut a3) = (dst[i0], dst[i1], dst[i2], dst[i3]);
        transform(&mut a0, &mut a1, &mut a2, &mut a3, wre, wim);
        dst[i0] = a0;
        dst[i1] = a1;
        dst[i2] = a2;
        dst[i3] = a3;
    }
    dst
}

/// `ff_tx_fft_sr_combine`.
fn sr_combine(z: &mut [Cpx], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut zbase = 0usize;
    let mut cbase = 0usize;
    let mut wbase = o1 as isize - 7;
    let mut i = 0usize;
    while i < len {
        for k in 0..4 {
            let idx = zbase + 2 * k;
            let v1 = zbase + o1 + 2 * k;
            let v2 = zbase + o2 + 2 * k;
            let v3 = zbase + o3 + 2 * k;
            let wre = cos[cbase + 2 * k];
            // C: wim = cos + o1 - 7, advanced by -8 per iteration
            let wim = cos[(wbase + 7 - 2 * k as isize) as usize];
            let (mut a0, mut a1, mut a2, mut a3) = (z[idx], z[v1], z[v2], z[v3]);
            transform(&mut a0, &mut a1, &mut a2, &mut a3, wre, wim);
            z[idx] = a0;
            z[v1] = a1;
            z[v2] = a2;
            z[v3] = a3;
        }
        for k in 0..4 {
            let idx = zbase + 2 * k + 1;
            let v1 = zbase + o1 + 2 * k + 1;
            let v2 = zbase + o2 + 2 * k + 1;
            let v3 = zbase + o3 + 2 * k + 1;
            let wre = cos[cbase + 2 * k + 1];
            let wim = cos[(wbase + 7 - (2 * k + 1) as isize) as usize];
            let (mut a0, mut a1, mut a2, mut a3) = (z[idx], z[v1], z[v2], z[v3]);
            transform(&mut a0, &mut a1, &mut a2, &mut a3, wre, wim);
            z[idx] = a0;
            z[v1] = a1;
            z[v2] = a2;
            z[v3] = a3;
        }
        zbase += 8;
        cbase += 8;
        wbase -= 8;
        i += 4;
    }
}

/// `ff_tx_fftN_ns` for any power of two N >= 2.
fn fft_ns(src: &[Cpx]) -> Vec<Cpx> {
    let n = src.len();
    match n {
        2 => {
            let (d1re, d0re) = bf(src[0].re, src[1].re);
            let (d1im, d0im) = bf(src[0].im, src[1].im);
            vec![Cpx::new(d0re, d0im), Cpx::new(d1re, d1im)]
        }
        4 => fft4(src),
        8 => fft8(src),
        16 => fft16(src),
        _ => {
            let n2 = n / 2;
            let n4 = n / 4;
            let mut dst = vec![Cpx::default(); n];
            let lo = fft_ns(&src[..n2]);
            dst[..n2].copy_from_slice(&lo);
            let m1 = fft_ns(&src[n2..n2 + n4]);
            dst[n2..n2 + n4].copy_from_slice(&m1);
            let m2 = fft_ns(&src[n2 + n4..]);
            dst[n2 + n4..].copy_from_slice(&m2);
            let cos = fft_twiddles(n);
            sr_combine(&mut dst, &cos, n4 >> 1);
            dst
        }
    }
}

/// `fft3()` from `tx_template.c` (radix-3, uses the shared 5/3 table).
fn fft3(src: &[Cpx]) -> Vec<Cpx> {
    let pi = std::f64::consts::PI;
    let t8 = (2.0 * pi / 12.0).cos() as f32;
    let t9 = t8;
    let t10 = (2.0 * pi / 6.0).cos() as f32;

    let tmp0 = src[0];
    let (mut t1re, mut t2im) = bf(src[1].im, src[2].im);
    let (mut t1im, mut t2re) = bf(src[1].re, src[2].re);
    let mut out = vec![Cpx::default(); 3];
    out[0].re = tmp0.re + t2re;
    out[0].im = tmp0.im + t2im;
    t1re *= t8;
    t1im *= t9;
    t2re *= t10;
    t2im *= t10;
    out[1].re = tmp0.re - t2re + t1re;
    out[1].im = tmp0.im - t2im - t1im;
    out[2].re = tmp0.re - t2re - t1re;
    out[2].im = tmp0.im - t2im + t1im;
    out
}

/// Transform flavour of an [`FftCtx`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FftKind {
    One,
    Three,
    Ptwo,
}

/// `AV_TX_FLOAT_FFT` for the lengths the filters in this module need
/// (1, 3 and powers of two): gather through the codelet's input map, then the
/// codelet itself.
#[derive(Clone)]
pub struct FftCtx {
    n: usize,
    kind: FftKind,
    map: Vec<u32>,
}

impl FftCtx {
    #[must_use]
    pub fn new(n: usize, inv: bool) -> Self {
        match n {
            1 => Self {
                n,
                kind: FftKind::One,
                map: vec![0],
            },
            3 => Self {
                n,
                kind: FftKind::Three,
                // ff_tx_gen_default_map: DC first, ACs reversed for inverse
                map: if inv { vec![0, 2, 1] } else { vec![0, 1, 2] },
            },
            _ => {
                debug_assert!(n.is_power_of_two());
                Self {
                    n,
                    kind: FftKind::Ptwo,
                    map: ptwo_map(n, inv),
                }
            }
        }
    }

    pub fn run(&self, src: &[Cpx], dst: &mut [Cpx]) {
        let gathered: Vec<Cpx> = self.map.iter().map(|&m| src[m as usize]).collect();
        let out = match self.kind {
            FftKind::One => gathered,
            FftKind::Three => fft3(&gathered),
            FftKind::Ptwo => fft_ns(&gathered),
        };
        dst[..self.n].copy_from_slice(&out);
    }
}

/// Real-input DFT (`AV_TX_FLOAT_RDFT`) for a power-of-two length, forward
/// (`inv = false`) or inverse. Forward output is `n/2+1` complex values;
/// inverse input is `n/2+1` complex values and output is `n` reals.
#[derive(Clone)]
pub struct RdftCtx {
    n: usize,
    inv: bool,
    fft: FftCtx,
    fact: [f32; 8],
    tcos: Vec<f32>,
    tsin: Vec<f32>,
    len4: usize,
}

impl RdftCtx {
    #[must_use]
    pub fn new(n: usize, inv: bool) -> Self {
        let len4 = ((n + 3) & !3) / 4;
        let fft = FftCtx::new(n >> 1, inv);
        let f = 2.0 * std::f64::consts::PI / n as f64;
        let m: f32 = if inv { 2.0 } else { 1.0 }; // (inv ? 2*scale : scale), scale = 1
        let mut fact = [0f32; 8];
        fact[0] = (if inv { 0.5 } else { 1.0 }) * m;
        fact[1] = if inv { 0.5 * m } else { m };
        fact[2] = m;
        fact[3] = -m;
        fact[4] = 0.5 * m;
        fact[5] = -0.5 * m; // r2c/c2r path (not REAL_TO_REAL)
        fact[6] = (0.5 - inv as i32 as f64) as f32 * m;
        fact[7] = -((0.5 - inv as i32 as f64) as f32) * m;
        let mut tcos = Vec::with_capacity(len4);
        for i in 0..len4 {
            tcos.push((i as f64 * f).cos() as f32);
        }
        let mut tsin = Vec::with_capacity(len4);
        for i in 0..len4 {
            let v = (((n as f64 - i as f64 * 4.0) / 4.0) * f).cos() as f32;
            tsin.push(v * if inv { 1.0 } else { -1.0 });
        }
        Self {
            n,
            inv,
            fft,
            fact,
            tcos,
            tsin,
            len4,
        }
    }

    /// Forward: `src` has `n` reals, `dst` receives `n+2` floats
    /// (`n/2+1` complex values).
    pub fn forward(&self, src: &[f32], dst: &mut [f32]) {
        debug_assert!(!self.inv);
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let half: Vec<Cpx> = src[..n]
            .chunks_exact(2)
            .map(|c| Cpx::new(c[0], c[1]))
            .collect();
        let mut data = vec![Cpx::default(); len2 + 1];
        self.fft.run(&half, &mut data);
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cmul(Cpx::new(t1re, t1im), Cpx::new(self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }
        data[len2].re = data[0].im;
        data[0].im = 0.0;
        data[len2].im = 0.0;
        for i in 0..=len2 {
            dst[2 * i] = data[i].re;
            dst[2 * i + 1] = data[i].im;
        }
    }

    /// Inverse: `src` has `n+2` floats (`n/2+1` complex), `dst` receives
    /// `n` reals.
    pub fn inverse(&self, src: &[f32], dst: &mut [f32]) {
        debug_assert!(self.inv);
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let mut data: Vec<Cpx> = (0..=len2)
            .map(|i| Cpx::new(src[2 * i], src[2 * i + 1]))
            .collect();
        data[0].im = data[len2].re;
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cmul(Cpx::new(t1re, t1im), Cpx::new(self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }
        let mut out = vec![Cpx::default(); len2];
        self.fft.run(&data[..len2], &mut out);
        for i in 0..len2 {
            dst[2 * i] = out[i].re;
            dst[2 * i + 1] = out[i].im;
        }
    }
}

// =====================================================================
// shared argument/frame helpers (self-contained per batch convention)
// =====================================================================

/// Split a filter argument string on ':' outside quotes (graphparser-style).
fn split_segments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in args.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => {
                in_single = !in_single;
                cur.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                cur.push(c);
            }
            ':' if !in_single && !in_double => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let b = t.as_bytes();
        if b.len() >= 2
            && ((b[0] == b'\'' && b[b.len() - 1] == b'\'')
                || (b[0] == b'"' && b[b.len() - 1] == b'"'))
        {
            t = t[1..t.len() - 1].trim();
        } else {
            return t.to_string();
        }
    }
}

/// `key=value`, split on the first '=' outside quotes.
fn segment_kv(seg: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in seg.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '=' if !in_single && !in_double => {
                let key = seg[..i].trim();
                let valid = !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
                if valid {
                    return Some((key.to_string(), seg[i + 1..].to_string()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:ff_filter_opt_parse`.
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut no_more_shorthand = false;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            if !no_more_shorthand {
                pos += 1;
            }
            continue;
        }
        let (key, val) = if let Some((k, v)) = segment_kv(&seg) {
            no_more_shorthand = true;
            (k, v)
        } else {
            if no_more_shorthand {
                return Err(EINVAL);
            }
            let k = *positional.get(pos).ok_or(EINVAL)?;
            pos += 1;
            (k.to_string(), strip_quotes(&seg))
        };
        set(&key, &val)?;
    }
    Ok(())
}

/// `av_expr_parse_and_eval` with `set_string_number()`'s constants.
fn eval_number(
    val: &str,
    min: f64,
    max: f64,
    named: &[(&str, f64)],
    default: f64,
) -> Result<f64, i32> {
    let t = strip_quotes(val);
    let mut names: Vec<&str> = named.iter().map(|(n, _)| *n).collect();
    let mut values: Vec<f64> = named.iter().map(|(_, v)| *v).collect();
    names.extend_from_slice(&["default", "max", "min", "none", "all"]);
    values.extend_from_slice(&[default, max, min, 0.0, -1.0]);
    let mut opaque = ();
    let d = rustmpeg_util::av_expr_parse_and_eval(
        &t,
        &names,
        &values,
        &[],
        &[],
        &[],
        &[],
        &mut opaque,
    )?;
    if d < min || d > max {
        return Err(EINVAL);
    }
    Ok(d)
}

/// `llrint()` (round to nearest, ties to even).
fn llrint(d: f64) -> i64 {
    d.round_ties_even() as i64
}

fn parse_int_opt(s: &str, min: f64, max: f64, default: f64) -> Result<i32, i32> {
    Ok(llrint(eval_number(s, min, max, &[], default)?) as i32)
}

fn parse_float_opt(s: &str, min: f64, max: f64, default: f64) -> Result<f32, i32> {
    Ok(eval_number(s, min, max, &[], default)? as f32)
}

fn parse_int_unit(
    s: &str,
    min: f64,
    max: f64,
    default: f64,
    named: &[(&str, f64)],
) -> Result<i32, i32> {
    let t = strip_quotes(s);
    for (name, v) in named {
        if t == *name {
            return Ok(*v as i32);
        }
    }
    Ok(llrint(eval_number(&t, min, max, named, default)?) as i32)
}

/// `AV_CEIL_RSHIFT` for non-negative values.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { (a + (1 << b) - 1) >> b }
}

/// `av_log2` (floor).
fn av_log2(v: u32) -> u32 {
    v.ilog2()
}

/// Number of planes used by a pixel format descriptor.
pub(crate) fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for comp in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(comp.plane as usize + 1);
    }
    n
}

/// Active (w, h) of plane `p` for a `w`x`h` frame.
pub(crate) fn plane_dims(d: &rustmpeg_util::PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !alpha {
        if d.log2_chroma_w > 0 {
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

/// `ff_get_video_buffer` equivalent (aligned frame via av_frame_get_buffer).
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let ret = rustmpeg_util::av_frame_get_buffer(&mut f, 0);
    if ret < 0 {
        return Err(ret);
    }
    Ok(f)
}

/// `av_clip_uint8`.
fn clip_u8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

// =====================================================================
// vf_convolve.c: convolve / deconvolve / xcorrelate
// =====================================================================

/// The three filters defined by `vf_convolve.c`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConvolveMode {
    Convolve,
    Deconvolve,
    XCorrelate,
}

/// `pixel_fmts_fftfilt[]` (shared by all three), as upstream pixel format
/// names in table order (LE variants on this platform).
pub const CONVOLVE_FORMATS: &[&str] = &[
    "yuva444p",
    "yuv444p",
    "yuv440p",
    "yuvj444p",
    "yuvj440p",
    "yuva422p",
    "yuv422p",
    "yuva420p",
    "yuv420p",
    "yuvj422p",
    "yuvj420p",
    "yuvj411p",
    "yuv411p",
    "yuv410p",
    "yuv420p9le",
    "yuv422p9le",
    "yuv444p9le",
    "yuv420p10le",
    "yuv422p10le",
    "yuv444p10le",
    "yuv420p12le",
    "yuv422p12le",
    "yuv444p12le",
    "yuv440p12le",
    "yuv420p14le",
    "yuv422p14le",
    "yuv444p14le",
    "yuv420p16le",
    "yuv422p16le",
    "yuv444p16le",
    "yuva420p9le",
    "yuva422p9le",
    "yuva444p9le",
    "yuva420p10le",
    "yuva422p10le",
    "yuva444p10le",
    "yuva420p16le",
    "yuva422p16le",
    "yuva444p16le",
    "gbrp",
    "gbrp9le",
    "gbrp10le",
    "gbrp12le",
    "gbrp14le",
    "gbrp16le",
    "gbrap",
    "gbrap10le",
    "gbrap12le",
    "gbrap16le",
    "gray8",
    "gray9le",
    "gray10le",
    "gray12le",
    "gray14le",
    "gray16le",
];

/// Resolve [`CONVOLVE_FORMATS`] to pixel format ids.
pub fn convolve_formats() -> Vec<i32> {
    CONVOLVE_FORMATS
        .iter()
        .filter_map(|n| av_pix_fmt_from_name(n))
        .collect()
}

/// Per-plane state of `ConvolveContext`.
struct ConvolveCfg {
    n: [usize; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    primarywidth: [i32; 4],
    primaryheight: [i32; 4],
    secondarywidth: [i32; 4],
    secondaryheight: [i32; 4],
    nb_planes: usize,
    fft: Vec<FftCtx>,
    ifft: Vec<FftCtx>,
    hdata_in: [Vec<Cpx>; 4],
    vdata_in: [Vec<Cpx>; 4],
    hdata_out: [Vec<Cpx>; 4],
    vdata_out: [Vec<Cpx>; 4],
    hdata_imp_in: [Vec<Cpx>; 4],
    vdata_imp_in: [Vec<Cpx>; 4],
    hdata_imp_out: [Vec<Cpx>; 4],
    vdata_imp_out: [Vec<Cpx>; 4],
    got_impulse: [bool; 4],
}

/// `vf_convolve.c`: Convolve first video stream with second video stream
/// (also `deconvolve` and `xcorrelate`).
pub struct ConvolveFilter {
    mode: ConvolveMode,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `planes` (default 7, range 0..15).
    pub planes: i32,
    /// `impulse` / `secondary` (default 1, range 0..1).
    pub impulse: i32,
    /// `noise` (default 1e-7, range 0..1).
    pub noise: f32,
    cfg: Option<ConvolveCfg>,
    pending_main: Option<AVFrame>,
}

impl ConvolveFilter {
    pub fn parse(args: &str, mode: ConvolveMode) -> Result<Box<Self>, i32> {
        let fmts = convolve_formats();
        let mut s = Box::new(Self {
            mode,
            in_pads: vec![
                FilterPad::with_formats("main", MEDIA_VIDEO, &fmts),
                FilterPad::with_formats("impulse", MEDIA_VIDEO, &fmts),
            ],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_VIDEO, &fmts)],
            planes: 7,
            impulse: 1,
            noise: 1e-7,
            cfg: None,
            pending_main: None,
        });
        let positional: &[&str] = match mode {
            ConvolveMode::XCorrelate => &["planes", "secondary"],
            _ => &["planes", "impulse", "noise"],
        };
        walk_opts(args, positional, |k, v| {
            match k {
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0, 7.0)?,
                "impulse" if mode != ConvolveMode::XCorrelate => {
                    s.impulse = parse_int_unit(v, 0.0, 1.0, 1.0, &[("first", 0.0), ("all", 1.0)])?
                }
                "secondary" if mode == ConvolveMode::XCorrelate => {
                    s.impulse = parse_int_unit(v, 0.0, 1.0, 1.0, &[("first", 0.0), ("all", 1.0)])?
                }
                "noise" if mode != ConvolveMode::XCorrelate => {
                    s.noise = parse_float_opt(v, 0.0, 1.0, 1e-7)?
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        let w = link.w;
        let h = link.h;
        let mut cfg = ConvolveCfg {
            n: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            primarywidth: [0; 4],
            primaryheight: [0; 4],
            secondarywidth: [0; 4],
            secondaryheight: [0; 4],
            nb_planes: plane_count(&d),
            fft: Vec::new(),
            ifft: Vec::new(),
            hdata_in: std::array::from_fn(|_| Vec::new()),
            vdata_in: std::array::from_fn(|_| Vec::new()),
            hdata_out: std::array::from_fn(|_| Vec::new()),
            vdata_out: std::array::from_fn(|_| Vec::new()),
            hdata_imp_in: std::array::from_fn(|_| Vec::new()),
            vdata_imp_in: std::array::from_fn(|_| Vec::new()),
            hdata_imp_out: std::array::from_fn(|_| Vec::new()),
            vdata_imp_out: std::array::from_fn(|_| Vec::new()),
            got_impulse: [false; 4],
        };
        cfg.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        cfg.planewidth[2] = cfg.planewidth[1];
        cfg.planewidth[0] = w;
        cfg.planewidth[3] = w;
        cfg.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        cfg.planeheight[2] = cfg.planeheight[1];
        cfg.planeheight[0] = h;
        cfg.planeheight[3] = h;
        for i in 0..cfg.nb_planes {
            let pw = cfg.planewidth[i] as u32;
            let ph = cfg.planeheight[i] as u32;
            let n = pw.max(ph);
            cfg.n[i] = 1usize << av_log2(2 * n - 1);
            if cfg.n[i] < 2 {
                return Err(EINVAL);
            }
            cfg.fft.push(FftCtx::new(cfg.n[i], false));
            cfg.ifft.push(FftCtx::new(cfg.n[i], true));
            let nn = cfg.n[i] * cfg.n[i];
            cfg.hdata_in[i] = vec![Cpx::default(); nn];
            cfg.vdata_in[i] = vec![Cpx::default(); nn];
            cfg.hdata_out[i] = vec![Cpx::default(); nn];
            cfg.vdata_out[i] = vec![Cpx::default(); nn];
            cfg.hdata_imp_in[i] = vec![Cpx::default(); nn];
            cfg.vdata_imp_in[i] = vec![Cpx::default(); nn];
            cfg.hdata_imp_out[i] = vec![Cpx::default(); nn];
            cfg.vdata_imp_out[i] = vec![Cpx::default(); nn];
        }
        self.cfg = Some(cfg);
        Ok(())
    }

    /// `config_output`: secondary link dimensions (the second input).
    pub fn config_output(&mut self, main: &Link, secondary: &Link) -> Result<(), i32> {
        let cfg = self.cfg.as_mut().ok_or(EINVAL)?;
        let d = av_pix_fmt_desc_get(main.format).ok_or(EINVAL)?;
        cfg.primarywidth[1] = ceil_rshift(main.w, d.log2_chroma_w);
        cfg.primarywidth[2] = cfg.primarywidth[1];
        cfg.primarywidth[0] = main.w;
        cfg.primarywidth[3] = main.w;
        cfg.primaryheight[1] = ceil_rshift(main.h, d.log2_chroma_h);
        cfg.primaryheight[2] = cfg.primaryheight[1];
        cfg.primaryheight[0] = main.h;
        cfg.primaryheight[3] = main.h;

        cfg.secondarywidth[1] = ceil_rshift(secondary.w, d.log2_chroma_w);
        cfg.secondarywidth[2] = cfg.secondarywidth[1];
        cfg.secondarywidth[0] = secondary.w;
        cfg.secondarywidth[3] = secondary.w;
        cfg.secondaryheight[1] = ceil_rshift(secondary.h, d.log2_chroma_h);
        cfg.secondaryheight[2] = cfg.secondaryheight[1];
        cfg.secondaryheight[0] = secondary.h;
        cfg.secondaryheight[3] = secondary.h;

        if self.mode == ConvolveMode::Convolve || self.mode == ConvolveMode::Deconvolve {
            if main.w != secondary.w || main.h != secondary.h {
                return Err(EINVAL);
            }
        } else if main.w <= secondary.w || main.h <= secondary.h {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `get_input()` for 8-bit planes.
    #[allow(clippy::too_many_arguments)]
    fn get_input(
        hdata: &mut [Cpx],
        frame: &AVFrame,
        w: i32,
        h: i32,
        n: usize,
        plane: usize,
        scale: f32,
    ) {
        let iw = (n as i32 - w) / 2;
        let ih = (n as i32 - h) / 2;
        let src = frame.plane(plane);
        let ls = frame.linesize[plane].max(0) as usize;
        for y in 0..h as usize {
            let row = &src[y * ls..];
            let base = (y + ih as usize) * n;
            for x in 0..w as usize {
                hdata[base + iw as usize + x] = Cpx::new(row[x] as f32 * scale, 0.0);
            }
            for x in 0..iw as usize {
                hdata[base + x] = hdata[base + iw as usize];
            }
            for x in (n - iw as usize)..n {
                hdata[base + x] = hdata[base + n - iw as usize - 1];
            }
        }
        for y in 0..ih as usize {
            for x in 0..n {
                hdata[y * n + x] = hdata[ih as usize * n + x];
            }
        }
        for y in (n - ih as usize)..n {
            for x in 0..n {
                hdata[y * n + x] = hdata[(n - ih as usize - 1) * n + x];
            }
        }
    }

    /// `get_zeropadded_input()` for 8-bit planes.
    #[allow(clippy::too_many_arguments)]
    fn get_zeropadded_input(
        hdata: &mut [Cpx],
        frame: &AVFrame,
        w: i32,
        h: i32,
        n: usize,
        plane: usize,
        mut scale: f32,
    ) {
        let src = frame.plane(plane);
        let ls = frame.linesize[plane].max(0) as usize;
        let mut sum = 0f32;
        for y in 0..h as usize {
            let row = &src[y * ls..];
            for x in 0..w as usize {
                sum += row[x] as f32;
            }
        }
        let mean = sum / (w * h) as f32;
        sum = 0.0;
        for y in 0..h as usize {
            let row = &src[y * ls..];
            for x in 0..w as usize {
                let d = row[x] as f32 - mean;
                sum += d * d;
            }
        }
        let dev = (sum / (w * h) as f32).sqrt();
        scale /= dev;
        for y in 0..h as usize {
            let row = &src[y * ls..];
            let base = y * n;
            for x in 0..w as usize {
                hdata[base + x] = Cpx::new((row[x] as f32 - mean) * scale, 0.0);
            }
            for x in w as usize..n {
                hdata[base + x] = Cpx::default();
            }
        }
        for y in h as usize..n {
            for x in 0..n {
                hdata[y * n + x] = Cpx::default();
            }
        }
    }

    /// `prepare_impulse()` / `prepare_secondary()`.
    fn prepare(&mut self, plane: usize, impulsepic: &AVFrame) {
        let mode = self.mode;
        let cfg = self.cfg.as_mut().unwrap();
        let n = cfg.n[plane];
        let w = cfg.secondarywidth[plane];
        let h = cfg.secondaryheight[plane];
        // total = FFMAX(1, sum of the 8-bit plane)
        let src = impulsepic.plane(plane);
        let ls = impulsepic.linesize[plane].max(0) as usize;
        let mut total = 0f32;
        for y in 0..h as usize {
            let row = &src[y * ls..];
            for x in 0..w as usize {
                total += row[x] as f32;
            }
        }
        let total = total.max(1.0);
        let scale = if mode == ConvolveMode::XCorrelate {
            1.0
        } else {
            1.0 / total
        };
        if mode == ConvolveMode::XCorrelate {
            Self::get_zeropadded_input(
                &mut cfg.hdata_imp_in[plane],
                impulsepic,
                w,
                h,
                n,
                plane,
                scale,
            );
        } else {
            Self::get_input(
                &mut cfg.hdata_imp_in[plane],
                impulsepic,
                w,
                h,
                n,
                plane,
                scale,
            );
        }
        // horizontal FFT
        {
            let fft = &cfg.fft[plane];
            for y in 0..n {
                let row: Vec<Cpx> = cfg.hdata_imp_in[plane][y * n..(y + 1) * n].to_vec();
                fft.run(&row, &mut cfg.hdata_imp_out[plane][y * n..(y + 1) * n]);
            }
        }
        // vertical FFT
        {
            let fft = &cfg.fft[plane];
            for y in 0..n {
                for x in 0..n {
                    cfg.vdata_imp_in[plane][y * n + x] = cfg.hdata_imp_out[plane][x * n + y];
                }
                let row: Vec<Cpx> = cfg.vdata_imp_in[plane][y * n..(y + 1) * n].to_vec();
                fft.run(&row, &mut cfg.vdata_imp_out[plane][y * n..(y + 1) * n]);
            }
        }
        cfg.got_impulse[plane] = true;
    }

    /// `do_convolve()`: main frame + optional impulse frame.
    pub fn process(
        &mut self,
        mainpic: AVFrame,
        impulsepic: Option<&AVFrame>,
    ) -> Result<AVFrame, i32> {
        if let Some(imp) = impulsepic {
            let width = mainpic.width;
            let height = mainpic.height;
            let mut out = alloc_video_frame(mainpic.format, width, height)?;
            rustmpeg_util::av_frame_copy_props(&mut out, &mainpic);
            let mode = self.mode;
            let planes = self.planes;
            let impulse = self.impulse;
            let noise = self.noise;
            let nb_planes = self.cfg.as_ref().unwrap().nb_planes;
            for plane in 0..nb_planes {
                if planes & (1 << plane) == 0 {
                    continue;
                }
                let (n, w, h, ow, oh) = {
                    let cfg = self.cfg.as_ref().unwrap();
                    (
                        cfg.n[plane],
                        cfg.primarywidth[plane],
                        cfg.primaryheight[plane],
                        cfg.planewidth[plane],
                        cfg.planeheight[plane],
                    )
                };
                {
                    let cfg = self.cfg.as_mut().unwrap();
                    let hi = &mut cfg.hdata_in[plane];
                    if mode == ConvolveMode::XCorrelate {
                        Self::get_zeropadded_input(hi, &mainpic, w, h, n, plane, 1.0);
                    } else {
                        Self::get_input(hi, &mainpic, w, h, n, plane, 1.0);
                    }
                }
                {
                    let cfg = self.cfg.as_mut().unwrap();
                    let fft = &cfg.fft[plane];
                    for y in 0..n {
                        let row: Vec<Cpx> = cfg.hdata_in[plane][y * n..(y + 1) * n].to_vec();
                        fft.run(&row, &mut cfg.hdata_out[plane][y * n..(y + 1) * n]);
                    }
                    for y in 0..n {
                        for x in 0..n {
                            cfg.vdata_in[plane][y * n + x] = cfg.hdata_out[plane][x * n + y];
                        }
                        let row: Vec<Cpx> = cfg.vdata_in[plane][y * n..(y + 1) * n].to_vec();
                        fft.run(&row, &mut cfg.vdata_out[plane][y * n..(y + 1) * n]);
                    }
                }
                if (impulse == 0 && !self.cfg.as_ref().unwrap().got_impulse[plane]) || impulse != 0
                {
                    self.prepare(plane, imp);
                }
                {
                    let cfg = self.cfg.as_mut().unwrap();
                    let input = &mut cfg.vdata_out[plane];
                    let filter = &cfg.vdata_imp_out[plane];
                    match mode {
                        ConvolveMode::Convolve | ConvolveMode::Deconvolve => {
                            for k in 0..n * n {
                                let re = input[k].re;
                                let im = input[k].im;
                                let ire = filter[k].re;
                                let iim = filter[k].im;
                                if mode == ConvolveMode::Convolve {
                                    let ire = ire + noise;
                                    input[k].re = ire * re - iim * im;
                                    input[k].im = iim * re + ire * im;
                                } else {
                                    let div = ire * ire + iim * iim + noise;
                                    input[k].re = (ire * re + iim * im) / div;
                                    input[k].im = (ire * im - iim * re) / div;
                                }
                            }
                        }
                        ConvolveMode::XCorrelate => {
                            let scale = 1.0f32 / (n * n) as f32;
                            for k in 0..n * n {
                                let re = input[k].re;
                                let im = input[k].im;
                                let ire = filter[k].re * scale;
                                let iim = -filter[k].im * scale;
                                input[k].re = ire * re - iim * im;
                                input[k].im = iim * re + ire * im;
                            }
                        }
                    }
                }
                {
                    let cfg = self.cfg.as_mut().unwrap();
                    let ifft = &cfg.ifft[plane];
                    for y in 0..n {
                        let row: Vec<Cpx> = cfg.vdata_out[plane][y * n..(y + 1) * n].to_vec();
                        ifft.run(&row, &mut cfg.vdata_in[plane][y * n..(y + 1) * n]);
                        for x in 0..n {
                            cfg.hdata_in[plane][x * n + y] = cfg.vdata_in[plane][y * n + x];
                        }
                    }
                    for y in 0..n {
                        let row: Vec<Cpx> = cfg.hdata_in[plane][y * n..(y + 1) * n].to_vec();
                        ifft.run(&row, &mut cfg.hdata_out[plane][y * n..(y + 1) * n]);
                    }
                    let scale = 1.0f32 / (n * n) as f32;
                    if mode == ConvolveMode::XCorrelate {
                        let imax_scale = 255.0 * 16.0;
                        write_xoutput(
                            &mut out,
                            plane,
                            &cfg.hdata_out[plane],
                            ow,
                            oh,
                            n,
                            scale * imax_scale,
                        );
                    } else {
                        write_output(&mut out, plane, &cfg.hdata_out[plane], ow, oh, n, scale);
                    }
                }
            }
            return Ok(out);
        }
        Ok(mainpic)
    }

    /// Feed the main input; holds it until an impulse frame arrives.
    pub fn push_main(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        self.pending_main = Some(frame);
        Ok(AVFrame::new())
    }

    /// Feed the impulse input; processes the pending main frame when present.
    pub fn push_impulse(&mut self, impulse: AVFrame) -> Result<Option<AVFrame>, i32> {
        if let Some(main) = self.pending_main.take() {
            Ok(Some(self.process(main, Some(&impulse))?))
        } else {
            Ok(None)
        }
    }
}

/// `get_output()` 8-bit path.
fn write_output(
    out: &mut AVFrame,
    plane: usize,
    input: &[Cpx],
    w: i32,
    h: i32,
    n: usize,
    scale: f32,
) {
    let hh = (h / 2) as usize;
    let hw = (w / 2) as usize;
    let ls = out.linesize[plane].max(0) as usize;
    let dst = out.plane_mut(plane);
    for y in 0..hh {
        let d = (y + hh) * ls + hw;
        for x in 0..hw {
            dst[d + x] = clip_u8((input[y * n + x].re * scale) as i32);
        }
    }
    for y in 0..hh {
        let d = (y + hh) * ls;
        for x in 0..hw {
            dst[d + x] = clip_u8((input[y * n + n - hw + x].re * scale) as i32);
        }
    }
    for y in 0..hh {
        let d = y * ls + hw;
        for x in 0..hw {
            dst[d + x] = clip_u8((input[(n - hh + y) * n + x].re * scale) as i32);
        }
    }
    for y in 0..hh {
        let d = y * ls;
        for x in 0..hw {
            dst[d + x] = clip_u8((input[(n - hh + y) * n + n - hw + x].re * scale) as i32);
        }
    }
}

/// `get_xoutput()` 8-bit path.
fn write_xoutput(
    out: &mut AVFrame,
    plane: usize,
    input: &[Cpx],
    w: i32,
    h: i32,
    n: usize,
    scale: f32,
) {
    let ls = out.linesize[plane].max(0) as usize;
    let dst = out.plane_mut(plane);
    for y in 0..h as usize {
        for x in 0..w as usize {
            dst[y * ls + x] = clip_u8((input[y * n + x].re * scale) as i32);
        }
    }
}

impl FilterInstance for ConvolveFilter {
    fn name(&self) -> &str {
        match self.mode {
            ConvolveMode::Convolve => "convolve",
            ConvolveMode::Deconvolve => "deconvolve",
            ConvolveMode::XCorrelate => "xcorrelate",
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_input(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.push_main(frame)
    }
}

// =====================================================================
// vf_fftfilt.c: FFT domain filtering (RDFT)
// =====================================================================

/// `pixel_fmts_fftfilt[]` for `fftfilt`, as upstream names in table order.
pub const FFTFILT_FORMATS: &[&str] = &[
    "gray8",
    "gray9le",
    "gray10le",
    "gray12le",
    "gray14le",
    "gray16le",
    "yuv444p",
    "yuvj444p",
    "yuv420p",
    "yuvj420p",
    "yuv422p",
    "yuvj422p",
    "yuv420p9le",
    "yuv420p10le",
    "yuv420p12le",
    "yuv420p14le",
    "yuv420p16le",
    "yuv422p9le",
    "yuv422p10le",
    "yuv422p12le",
    "yuv422p14le",
    "yuv422p16le",
    "yuv444p9le",
    "yuv444p10le",
    "yuv444p12le",
    "yuv444p14le",
    "yuv444p16le",
];

/// `var_names[]` of `fftfilt` (`N` = frame count out, `W`/`H` plane size,
/// `WS`/`HS` RDFT size, `X`/`Y` the current bin).
const FFTFILT_VAR_NAMES: &[&str] = &["X", "Y", "W", "H", "N", "WS", "HS"];

/// Opaque state the `weight_Y`/`weight_U`/`weight_V` expression functions read
/// (`lum()` in C reads `s->rdft_vdata_out[plane]`).
struct LumOpaque {
    vdata: [Vec<f32>; 4],
    vstride: [usize; 4],
    hlen: [usize; 4],
    vlen: [usize; 4],
}

fn lum_eval(op: &mut dyn core::any::Any, x: f64, y: f64, plane: usize) -> f64 {
    let Some(st) = op.downcast_mut::<LumOpaque>() else {
        return 0.0;
    };
    if st.vdata[plane].is_empty() {
        return 0.0;
    }
    let xi = x as i32;
    let yi = y as i32;
    let idx = ((xi & (st.hlen[plane] as i32 - 1)) as usize) * st.vstride[plane]
        + ((yi & (st.vlen[plane] as i32 - 1)) as usize);
    st.vdata[plane][idx] as f64
}

fn weight_y(op: &mut dyn core::any::Any, x: f64, y: f64) -> f64 {
    lum_eval(op, x, y, 0)
}
fn weight_u(op: &mut dyn core::any::Any, x: f64, y: f64) -> f64 {
    lum_eval(op, x, y, 1)
}
fn weight_v(op: &mut dyn core::any::Any, x: f64, y: f64) -> f64 {
    lum_eval(op, x, y, 2)
}

/// `copy_rev()`: mirror-pad one RDFT row from `w` to `w2`.
fn copy_rev(dest: &mut [f32], w: usize, w2: usize) {
    let mut i = w;
    while i < w + (w2 - w) / 2 {
        dest[i] = dest[2 * w - i - 1];
        i += 1;
    }
    while i < w2 {
        dest[i] = dest[w2 - i];
        i += 1;
    }
}

struct FftFiltCfg {
    depth: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    hlen: [usize; 4],
    vlen: [usize; 4],
    hstride: [usize; 4],
    vstride: [usize; 4],
    hfft: Vec<RdftCtx>,
    ihfft: Vec<RdftCtx>,
    vfft: Vec<RdftCtx>,
    ivfft: Vec<RdftCtx>,
    hdata_in: [Vec<f32>; 4],
    hdata_out: [Vec<f32>; 4],
    vdata_in: [Vec<f32>; 4],
    vdata_out: [Vec<f32>; 4],
    weight_expr: [Option<rustmpeg_util::eval::AVExpr>; 3],
    weight: [Vec<f64>; 3],
}

/// `vf_fftfilt.c`: apply arbitrary expressions to pixels in the frequency
/// domain.
pub struct FftFiltFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `dc_Y`, `dc_U`, `dc_V` (default 0, range 0..1000).
    pub dc: [i32; 3],
    /// `weight_Y`, `weight_U`, `weight_V` (default "1", NULL, NULL).
    pub weight_str: [Option<String>; 3],
    /// `eval` (default `init` 0, range 0..1).
    pub eval_mode: i32,
    cfg: Option<FftFiltCfg>,
    frames: i64,
}

impl FftFiltFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &FFTFILT_FORMATS
                    .iter()
                    .filter_map(|n| av_pix_fmt_from_name(n))
                    .collect::<Vec<_>>(),
            )],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            dc: [0; 3],
            weight_str: [Some("1".to_string()), None, None],
            eval_mode: 0,
            cfg: None,
            frames: 0,
        });
        walk_opts(
            args,
            &[
                "dc_Y", "dc_U", "dc_V", "weight_Y", "weight_U", "weight_V", "eval",
            ],
            |k, v| {
                match k {
                    "dc_Y" => s.dc[0] = parse_int_opt(v, 0.0, 1000.0, 0.0)?,
                    "dc_U" => s.dc[1] = parse_int_opt(v, 0.0, 1000.0, 0.0)?,
                    "dc_V" => s.dc[2] = parse_int_opt(v, 0.0, 1000.0, 0.0)?,
                    "weight_Y" => s.weight_str[0] = Some(strip_quotes(v)),
                    "weight_U" => s.weight_str[1] = Some(strip_quotes(v)),
                    "weight_V" => s.weight_str[2] = Some(strip_quotes(v)),
                    "eval" => {
                        s.eval_mode =
                            parse_int_unit(v, 0.0, 1.0, 0.0, &[("init", 0.0), ("frame", 1.0)])?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn config(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        let mut cfg = FftFiltCfg {
            depth: d.comp[0].depth,
            nb_planes: plane_count(&d),
            planewidth: [0; 4],
            planeheight: [0; 4],
            hlen: [0; 4],
            vlen: [0; 4],
            hstride: [0; 4],
            vstride: [0; 4],
            hfft: Vec::new(),
            ihfft: Vec::new(),
            vfft: Vec::new(),
            ivfft: Vec::new(),
            hdata_in: std::array::from_fn(|_| Vec::new()),
            hdata_out: std::array::from_fn(|_| Vec::new()),
            vdata_in: std::array::from_fn(|_| Vec::new()),
            vdata_out: std::array::from_fn(|_| Vec::new()),
            weight_expr: [None, None, None],
            weight: [Vec::new(), Vec::new(), Vec::new()],
        };
        cfg.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        cfg.planewidth[2] = cfg.planewidth[1];
        cfg.planewidth[0] = link.w;
        cfg.planewidth[3] = link.w;
        cfg.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        cfg.planeheight[2] = cfg.planeheight[1];
        cfg.planeheight[0] = link.h;
        cfg.planeheight[3] = link.h;

        // dc fallback (initialize())
        if self.dc[1] == 0 && self.dc[2] == 0 {
            self.dc[1] = self.dc[0];
            self.dc[2] = self.dc[0];
        } else {
            if self.dc[1] == 0 {
                self.dc[1] = self.dc[2];
            }
            if self.dc[2] == 0 {
                self.dc[2] = self.dc[1];
            }
        }
        // weight fallback
        if self.weight_str[1].is_none() && self.weight_str[2].is_none() {
            self.weight_str[1] = self.weight_str[0].clone();
            self.weight_str[2] = self.weight_str[0].clone();
        } else {
            if self.weight_str[1].is_none() {
                self.weight_str[1] = self.weight_str[2].clone();
            }
            if self.weight_str[2].is_none() {
                self.weight_str[2] = self.weight_str[1].clone();
            }
        }

        for i in 0..cfg.nb_planes {
            let w = cfg.planewidth[i].max(1) as u32;
            let h = cfg.planeheight[i].max(1) as u32;
            cfg.hlen[i] = 1usize << (32 - w.leading_zeros());
            cfg.vlen[i] = 1usize << (32 - h.leading_zeros());
            cfg.hstride[i] = cfg.hlen[i] + 2;
            cfg.vstride[i] = cfg.vlen[i] + 2;
            if cfg.hlen[i] < 4 || cfg.vlen[i] < 4 {
                return Err(EINVAL);
            }
            cfg.hfft.push(RdftCtx::new(cfg.hlen[i], false));
            cfg.ihfft.push(RdftCtx::new(cfg.hlen[i], true));
            cfg.vfft.push(RdftCtx::new(cfg.vlen[i], false));
            cfg.ivfft.push(RdftCtx::new(cfg.vlen[i], true));
            cfg.hdata_in[i] = vec![0f32; cfg.planeheight[i].max(0) as usize * cfg.hstride[i]];
            cfg.hdata_out[i] = vec![0f32; cfg.planeheight[i].max(0) as usize * cfg.hstride[i]];
            cfg.vdata_in[i] = vec![0f32; cfg.hstride[i] * cfg.vstride[i]];
            cfg.vdata_out[i] = vec![0f32; cfg.hstride[i] * cfg.vstride[i]];
        }
        for plane in 0..3 {
            cfg.weight[plane] = vec![0f64; cfg.hlen[plane] * cfg.vlen[plane]];
            let expr = self.weight_str[plane].clone().unwrap_or_default();
            cfg.weight_expr[plane] = Some(rustmpeg_util::eval::av_expr_parse(
                &expr,
                FFTFILT_VAR_NAMES,
                &[],
                &[],
                &["weight_Y", "weight_U", "weight_V"],
                &[weight_y, weight_u, weight_v],
            )?);
        }
        self.cfg = Some(cfg);
        if self.eval_mode == 0 {
            fftfilt_eval(self.cfg.as_mut().unwrap(), 0);
        }
        Ok(())
    }

    /// `filter_frame()` for the 8-bit path.
    pub fn process(&mut self, in_frame: AVFrame) -> Result<AVFrame, i32> {
        let cfg = self.cfg.as_mut().ok_or(EINVAL)?;
        let mut out = alloc_video_frame(in_frame.format, in_frame.width, in_frame.height)?;
        rustmpeg_util::av_frame_copy_props(&mut out, &in_frame);

        // rdft_horizontal
        for plane in 0..cfg.nb_planes {
            let w = cfg.planewidth[plane].max(0) as usize;
            let h = cfg.planeheight[plane].max(0) as usize;
            let hlen = cfg.hlen[plane];
            let hstride = cfg.hstride[plane];
            let ls = in_frame.linesize[plane].max(0) as usize;
            let src = in_frame.plane(plane);
            for i in 0..h {
                let row = &src[i * ls..];
                let hi = &mut cfg.hdata_in[plane][i * hstride..(i + 1) * hstride];
                for j in 0..w {
                    hi[j] = row[j] as f32;
                }
                copy_rev(hi, w, hlen);
                let input: Vec<f32> = hi[..hlen].to_vec();
                let dst = &mut cfg.hdata_out[plane][i * hstride..(i + 1) * hstride];
                cfg.hfft[plane].forward(&input, dst);
            }
        }
        // copy_vertical
        for plane in 0..cfg.nb_planes {
            let hlen = cfg.hlen[plane];
            let vlen = cfg.vlen[plane];
            let hstride = cfg.hstride[plane];
            let vstride = cfg.vstride[plane];
            let h = cfg.planeheight[plane].max(0) as usize;
            for i in 0..hlen {
                for j in 0..h {
                    cfg.vdata_in[plane][i * vstride + j] = cfg.hdata_out[plane][j * hstride + i];
                }
                let base = i * vstride;
                let row = &mut cfg.vdata_in[plane][base..base + vstride];
                copy_rev(row, h, vlen);
            }
        }
        // rdft_vertical
        for plane in 0..cfg.nb_planes {
            let hlen = cfg.hlen[plane];
            let vstride = cfg.vstride[plane];
            for i in 0..hlen {
                let input: Vec<f32> =
                    cfg.vdata_in[plane][i * vstride..i * vstride + cfg.vlen[plane]].to_vec();
                let dst = &mut cfg.vdata_out[plane][i * vstride..(i + 1) * vstride];
                cfg.vfft[plane].forward(&input, dst);
            }
        }

        if self.eval_mode == 1 {
            fftfilt_eval(cfg, self.frames);
        }

        // multiply_data
        for plane in 0..cfg.nb_planes {
            for i in 0..cfg.hlen[plane] {
                let base = i * cfg.vstride[plane];
                for j in 0..cfg.vlen[plane] {
                    let w = cfg.weight[plane][i * cfg.vlen[plane] + j] as f32;
                    cfg.vdata_out[plane][base + j] *= w;
                }
            }
        }
        // DC adjust: vdata_out[0] += hlen*vlen*dc*(1 << (depth-8))
        for plane in 0..cfg.nb_planes {
            let delta = (cfg.hlen[plane] * cfg.vlen[plane]) as f32
                * self.dc[plane] as f32
                * (1 << (cfg.depth - 8)) as f32;
            cfg.vdata_out[plane][0] += delta;
        }
        // irdft_vertical
        for plane in 0..cfg.nb_planes {
            let hlen = cfg.hlen[plane];
            let vstride = cfg.vstride[plane];
            for i in 0..hlen {
                let input: Vec<f32> =
                    cfg.vdata_out[plane][i * vstride..i * vstride + cfg.vlen[plane] + 2].to_vec();
                let dst = &mut cfg.vdata_in[plane][i * vstride..i * vstride + cfg.vlen[plane]];
                cfg.ivfft[plane].inverse(&input, dst);
            }
        }
        // copy_horizontal
        for plane in 0..cfg.nb_planes {
            let hlen = cfg.hlen[plane];
            let hstride = cfg.hstride[plane];
            let vstride = cfg.vstride[plane];
            let h = cfg.planeheight[plane].max(0) as usize;
            for i in 0..hlen {
                for j in 0..h {
                    cfg.hdata_in[plane][j * hstride + i] = cfg.vdata_in[plane][i * vstride + j];
                }
            }
        }
        // irdft_horizontal
        for plane in 0..cfg.nb_planes {
            let w = cfg.planewidth[plane].max(0) as usize;
            let h = cfg.planeheight[plane].max(0) as usize;
            let hlen = cfg.hlen[plane];
            let vlen = cfg.vlen[plane];
            let hstride = cfg.hstride[plane];
            let scale = 1.0f32 / (hlen * vlen) as f32;
            let ls = out.linesize[plane].max(0) as usize;
            let dst = out.plane_mut(plane);
            for i in 0..h {
                let input: Vec<f32> =
                    cfg.hdata_in[plane][i * hstride..i * hstride + hlen + 2].to_vec();
                let mut src = vec![0f32; hlen];
                cfg.ihfft[plane].inverse(&input, &mut src);
                for j in 0..w {
                    dst[i * ls + j] = clip_u8(llrintf(src[j] * scale));
                }
            }
        }
        self.frames += 1;
        Ok(out)
    }
}

/// `do_eval()`: fill `weight[plane][i*vlen + j]` (`N` = frames consumed).
fn fftfilt_eval(cfg: &mut FftFiltCfg, frames: i64) {
    let mut opaque = LumOpaque {
        vdata: std::array::from_fn(|i| cfg.vdata_out[i].clone()),
        vstride: cfg.vstride,
        hlen: cfg.hlen,
        vlen: cfg.vlen,
    };
    let n = frames as f64;
    for plane in 0..3 {
        let mut values = [0f64; 7];
        values[2] = cfg.planewidth[plane] as f64;
        values[3] = cfg.planeheight[plane] as f64;
        values[4] = n;
        values[5] = cfg.hlen[plane] as f64;
        values[6] = cfg.vlen[plane] as f64;
        for i in 0..cfg.hlen[plane] {
            values[0] = i as f64;
            for j in 0..cfg.vlen[plane] {
                values[1] = j as f64;
                let v = rustmpeg_util::eval::av_expr_eval(
                    cfg.weight_expr[plane].as_mut().expect("parsed"),
                    &values,
                    &mut opaque,
                );
                cfg.weight[plane][i * cfg.vlen[plane] + j] = v;
            }
        }
    }
}

impl FilterInstance for FftFiltFilter {
    fn name(&self) -> &str {
        "fftfilt"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(frame)
    }
}

/// `lrintf()`: round to nearest, ties to even (default FP rounding).
fn llrintf(v: f32) -> i32 {
    (v as f64).round_ties_even() as i32
}

/// `pix_fmts[]` of `fftdnoiz`, as upstream names in table order.
pub const FFTDNOIZ_FORMATS: &[&str] = &[
    "gray8",
    "gray9le",
    "gray10le",
    "gray12le",
    "gray14le",
    "gray16le",
    "yuv410p",
    "yuv411p",
    "yuv420p",
    "yuv422p",
    "yuv440p",
    "yuv444p",
    "yuvj420p",
    "yuvj422p",
    "yuvj440p",
    "yuvj444p",
    "yuvj411p",
    "yuv420p9le",
    "yuv422p9le",
    "yuv444p9le",
    "yuv420p10le",
    "yuv422p10le",
    "yuv444p10le",
    "yuv440p10le",
    "yuv444p12le",
    "yuv422p12le",
    "yuv420p12le",
    "yuv440p12le",
    "yuv444p14le",
    "yuv422p14le",
    "yuv420p14le",
    "yuv420p16le",
    "yuv422p16le",
    "yuv444p16le",
    "gbrp",
    "gbrp9le",
    "gbrp10le",
    "gbrp12le",
    "gbrp14le",
    "gbrp16le",
    "yuva420p",
    "yuva422p",
    "yuva444p",
    "yuva444p9le",
    "yuva444p10le",
    "yuva444p12le",
    "yuva444p16le",
    "yuva422p9le",
    "yuva422p10le",
    "yuva422p12le",
    "yuva422p16le",
    "yuva420p9le",
    "yuva420p10le",
    "yuva420p16le",
    "gbrap",
    "gbrap10le",
    "gbrap12le",
    "gbrap16le",
];

/// Resolve a name table to pixel format ids.
pub fn formats_by_name(names: &[&str]) -> Vec<i32> {
    names
        .iter()
        .filter_map(|n| av_pix_fmt_from_name(n))
        .collect()
}

// =====================================================================
// window functions (libavfilter/window_func.h)
// =====================================================================

/// `enum WindowFunc`.
pub const WFUNC_RECT: i32 = 0;
pub const WFUNC_HANNING: i32 = 1;
pub const WFUNC_HAMMING: i32 = 2;
pub const WFUNC_BLACKMAN: i32 = 3;
pub const WFUNC_BARTLETT: i32 = 4;
pub const WFUNC_WELCH: i32 = 5;
pub const WFUNC_FLATTOP: i32 = 6;
pub const WFUNC_BHARRIS: i32 = 7;
pub const WFUNC_BNUTTALL: i32 = 8;
pub const WFUNC_SINE: i32 = 9;
pub const WFUNC_NUTTALL: i32 = 10;
pub const WFUNC_BHANN: i32 = 11;
pub const WFUNC_LANCZOS: i32 = 12;
pub const WFUNC_GAUSS: i32 = 13;
pub const WFUNC_TUKEY: i32 = 14;
pub const WFUNC_DOLPH: i32 = 15;
pub const WFUNC_CAUCHY: i32 = 16;
pub const WFUNC_PARZEN: i32 = 17;
pub const WFUNC_POISSON: i32 = 18;
pub const WFUNC_BOHMAN: i32 = 19;
pub const WFUNC_KAISER: i32 = 20;
pub const NB_WFUNC: i32 = 21;

/// The `window`/`win_func` option unit constants.
pub const WINDOW_NAMES: &[(&str, f64)] = &[
    ("rect", WFUNC_RECT as f64),
    ("bartlett", WFUNC_BARTLETT as f64),
    ("hann", WFUNC_HANNING as f64),
    ("hanning", WFUNC_HANNING as f64),
    ("hamming", WFUNC_HAMMING as f64),
    ("blackman", WFUNC_BLACKMAN as f64),
    ("welch", WFUNC_WELCH as f64),
    ("flattop", WFUNC_FLATTOP as f64),
    ("bharris", WFUNC_BHARRIS as f64),
    ("bnuttall", WFUNC_BNUTTALL as f64),
    ("bhann", WFUNC_BHANN as f64),
    ("sine", WFUNC_SINE as f64),
    ("nuttall", WFUNC_NUTTALL as f64),
    ("lanczos", WFUNC_LANCZOS as f64),
    ("gauss", WFUNC_GAUSS as f64),
    ("tukey", WFUNC_TUKEY as f64),
    ("dolph", WFUNC_DOLPH as f64),
    ("cauchy", WFUNC_CAUCHY as f64),
    ("parzen", WFUNC_PARZEN as f64),
    ("poisson", WFUNC_POISSON as f64),
    ("bohman", WFUNC_BOHMAN as f64),
    ("kaiser", WFUNC_KAISER as f64),
];

/// `generate_window_func()` (libavfilter/window_func.h), literal port.
pub fn generate_window_func(lut: &mut [f32], n: usize, win_func: i32, overlap: &mut f32) {
    let pi = std::f64::consts::PI;
    let nm1 = (n - 1) as f64;
    match win_func {
        WFUNC_RECT => {
            for i in 0..n {
                lut[i] = 1.0;
            }
            *overlap = 0.0;
        }
        WFUNC_BARTLETT => {
            for i in 0..n {
                lut[i] = (1.0 - ((i as f64 - (n - 1) as f64 / 2.0) / ((n - 1) as f64 / 2.0)).abs())
                    as f32;
            }
            *overlap = 0.5;
        }
        WFUNC_HANNING => {
            for i in 0..n {
                lut[i] = (0.5 * (1.0 - (2.0 * pi * i as f64 / nm1).cos())) as f32;
            }
            *overlap = 0.5;
        }
        WFUNC_HAMMING => {
            for i in 0..n {
                lut[i] = (0.54 - 0.46 * (2.0 * pi * i as f64 / nm1).cos()) as f32;
            }
            *overlap = 0.5;
        }
        WFUNC_BLACKMAN => {
            for i in 0..n {
                lut[i] = (0.42659 - 0.49656 * (2.0 * pi * i as f64 / nm1).cos()
                    + 0.076849 * (4.0 * pi * i as f64 / nm1).cos()) as f32;
            }
            *overlap = 0.661;
        }
        WFUNC_WELCH => {
            for i in 0..n {
                let t = (i as f64 - (n - 1) as f64 / 2.0) / ((n - 1) as f64 / 2.0);
                lut[i] = (1.0 - t * t) as f32;
            }
            *overlap = 0.293;
        }
        WFUNC_FLATTOP => {
            for i in 0..n {
                let x = 2.0 * pi * i as f64 / nm1;
                lut[i] = (1.0 - 1.985844164102 * x.cos() + 1.791176438506 * (2.0 * x).cos()
                    - 1.282075284005 * (3.0 * x).cos()
                    + 0.667777530266 * (4.0 * x).cos()
                    - 0.240160796576 * (5.0 * x).cos()
                    + 0.056656381764 * (6.0 * x).cos()
                    - 0.008134974479 * (7.0 * x).cos()
                    + 0.000624544650 * (8.0 * x).cos()
                    - 0.000019808998 * (9.0 * x).cos()
                    + 0.000000132974 * (10.0 * x).cos()) as f32;
            }
            *overlap = 0.841;
        }
        WFUNC_BHARRIS => {
            for i in 0..n {
                let x = 2.0 * pi * i as f64 / nm1;
                lut[i] = (0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos()
                    - 0.01168 * (3.0 * x).cos()) as f32;
            }
            *overlap = 0.661;
        }
        WFUNC_BNUTTALL => {
            for i in 0..n {
                let x = 2.0 * pi * i as f64 / nm1;
                lut[i] = (0.3635819 - 0.4891775 * x.cos() + 0.1365995 * (2.0 * x).cos()
                    - 0.0106411 * (3.0 * x).cos()) as f32;
            }
            *overlap = 0.661;
        }
        WFUNC_BHANN => {
            for i in 0..n {
                lut[i] = (0.62
                    - 0.48 * (i as f64 / nm1 - 0.5).abs()
                    - 0.38 * (2.0 * pi * i as f64 / nm1).cos()) as f32;
            }
            *overlap = 0.5;
        }
        WFUNC_SINE => {
            for i in 0..n {
                lut[i] = (pi * i as f64 / nm1).sin() as f32;
            }
            *overlap = 0.75;
        }
        WFUNC_NUTTALL => {
            for i in 0..n {
                let x = 2.0 * pi * i as f64 / nm1;
                lut[i] = (0.355768 - 0.487396 * x.cos() + 0.144232 * (2.0 * x).cos()
                    - 0.012604 * (3.0 * x).cos()) as f32;
            }
            *overlap = 0.663;
        }
        WFUNC_LANCZOS => {
            for i in 0..n {
                let x = (2.0 * i as f64) / nm1 - 1.0;
                lut[i] = if x == 0.0 {
                    1.0
                } else {
                    (pi * x).sin() / (pi * x)
                } as f32;
            }
            *overlap = 0.75;
        }
        WFUNC_GAUSS => {
            for i in 0..n {
                let t = (i as f64 - (n - 1) as f64 / 2.0) / (0.4 * (n - 1) as f64 / 2.0);
                lut[i] = (-0.5 * t * t).exp() as f32;
            }
            *overlap = 0.75;
        }
        WFUNC_TUKEY => {
            let m = (n - 1) as f64 / 2.0;
            for i in 0..n {
                let r = (i as f64 - m).abs();
                if r >= 0.3 * m {
                    lut[i] = (0.5 * (1.0 + (pi * (r - 0.3 * m) / ((1.0 - 0.3) * m)).cos())) as f32;
                } else {
                    lut[i] = 1.0;
                }
            }
            *overlap = 0.33;
        }
        WFUNC_DOLPH => {
            let mut b = (7.6009022095419887 / nm1).cosh();
            let mut norm = 0.0f64;
            let c = 1.0 - 1.0 / (b * b);
            let mut i = ((n - 1) / 2) as i64;
            while i >= 0 {
                let mut sum = if i == 0 { 1.0 } else { 0.0 };
                let mut bb = 1.0f64;
                let mut t = 1.0f64;
                let mut j = 1i64;
                while j <= i && sum != t {
                    t = sum;
                    bb *= (i - j) as f64 * (1.0 / j as f64);
                    let inc = bb * c * (n as i64 - i - j) as f64 * (1.0 / j as f64);
                    bb = inc;
                    sum += inc;
                    j += 1;
                }
                sum /= (n as i64 - 1 - i) as f64;
                if norm == 0.0 {
                    norm = sum;
                }
                sum /= norm;
                lut[i as usize] = sum as f32;
                lut[n - 1 - i as usize] = sum as f32;
                i -= 1;
            }
            let _ = &mut b;
            *overlap = 0.5;
        }
        WFUNC_CAUCHY => {
            for i in 0..n {
                let x = 2.0 * ((i as f64 / nm1) - 0.5);
                lut[i] = if x <= -0.5 || x >= 0.5 {
                    0.0
                } else {
                    (1.0f64.min((1.0 / (1.0 + 4.0 * 16.0 * x * x)).abs())) as f32
                };
            }
            *overlap = 0.75;
        }
        WFUNC_PARZEN => {
            for i in 0..n {
                let x = 2.0 * ((i as f64 / nm1) - 0.5);
                lut[i] = if x > 0.25 && x <= 0.5 {
                    (-2.0 * (-1.0 + 2.0 * x as f32).powi(3)) as f64 as f32
                } else if x >= -0.5 && x < -0.25 {
                    (2.0 * (1.0 + 2.0 * x as f32).powi(3)) as f64 as f32
                } else if x >= -0.25 && x < 0.0 {
                    (1.0 - 24.0 * x * x - 48.0 * x * x * x) as f32
                } else if x >= 0.0 && x <= 0.25 {
                    (1.0 - 24.0 * x * x + 48.0 * x * x * x) as f32
                } else {
                    0.0
                };
            }
            *overlap = 0.75;
        }
        WFUNC_POISSON => {
            for i in 0..n {
                let x = 2.0 * ((i as f64 / nm1) - 0.5);
                lut[i] = if x >= 0.0 && x <= 0.5 {
                    (-6.0 * x).exp() as f32
                } else if x < 0.0 && x >= -0.5 {
                    (6.0 * x).exp() as f32
                } else {
                    0.0
                };
            }
            *overlap = 0.75;
        }
        WFUNC_BOHMAN => {
            for i in 0..n {
                let x = 2.0 * (i as f64 / nm1) - 1.0;
                lut[i] = ((1.0 - x.abs()) * (pi * x.abs()).cos() + 1.0 / pi * (pi * x.abs()).sin())
                    as f32;
            }
            *overlap = 0.75;
        }
        WFUNC_KAISER => {
            let scale = 1.0 / rustmpeg_util::av_bessel_i0(12.0);
            for i in 0..n {
                let x = 2.0 / nm1;
                let t = i as f64 * x - 1.0;
                lut[i] = (rustmpeg_util::av_bessel_i0(12.0 * (1.0 - t * t).max(0.0).sqrt()) * scale)
                    as f32;
            }
            *overlap = 0.75;
        }
        _ => {}
    }
}

// =====================================================================
// vf_fftdnoiz.c: 2D/3D FFT denoiser
// =====================================================================

/// `avpriv_mirror()` (`libavutil/internal.h`).
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    while (x as u32) > (w as u32) {
        x = -x;
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

/// One `PlaneContext`.
struct FftDnoizPlane {
    planewidth: i32,
    planeheight: i32,
    nox: i32,
    noy: i32,
    b: i32,
    o: i32,
    n: f32,
    buffer_current: Vec<f32>,
    buffer_prev: Vec<f32>,
    buffer_next: Vec<f32>,
    hdata: Vec<Cpx>,
    hdata_out: Vec<Cpx>,
    vdata: Vec<Cpx>,
    vdata_out: Vec<Cpx>,
    data_linesize: usize,
    buffer_linesize: usize,
}

impl FftDnoizPlane {
    fn new() -> Self {
        Self {
            planewidth: 0,
            planeheight: 0,
            nox: 0,
            noy: 0,
            b: 0,
            o: 0,
            n: 0.0,
            buffer_current: Vec::new(),
            buffer_prev: Vec::new(),
            buffer_next: Vec::new(),
            hdata: Vec::new(),
            hdata_out: Vec::new(),
            vdata: Vec::new(),
            vdata_out: Vec::new(),
            data_linesize: 0,
            buffer_linesize: 0,
        }
    }
}

struct FftDnoizCfg {
    depth: i32,
    nb_planes: usize,
    planes: [FftDnoizPlane; 4],
    win: Vec<f32>,
    fft: FftCtx,
    ifft: FftCtx,
    fft_r: FftCtx,
    ifft_r: FftCtx,
}

/// `vf_fftdnoiz.c`: denoise frames using 3D FFT.
pub struct FftDnoizFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `sigma` (default 1, range 0..100).
    pub sigma: f32,
    /// `amount` (default 1, range 0.01..1).
    pub amount: f32,
    /// `block` (default 32, range 8..256).
    pub block_size: i32,
    /// `overlap` (default 0.5, range 0.2..0.8).
    pub overlap: f32,
    /// `method` (default `wiener` 0, range 0..1).
    pub method: i32,
    /// `prev` (default 0, range 0..1).
    pub nb_prev: i32,
    /// `next` (default 0, range 0..1).
    pub nb_next: i32,
    /// `planes` (default 7, range 0..15).
    pub planesf: i32,
    /// `window` (default `hanning`).
    pub window: i32,
    cfg: Option<FftDnoizCfg>,
    prev: Option<AVFrame>,
    cur: Option<AVFrame>,
    next: Option<AVFrame>,
}

impl FftDnoizFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let fmts = formats_by_name(FFTDNOIZ_FORMATS);
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_VIDEO, &fmts)],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_VIDEO, &fmts)],
            sigma: 1.0,
            amount: 1.0,
            block_size: 32,
            overlap: 0.5,
            method: 0,
            nb_prev: 0,
            nb_next: 0,
            planesf: 7,
            window: WFUNC_HANNING,
            cfg: None,
            prev: None,
            cur: None,
            next: None,
        });
        walk_opts(
            args,
            &[
                "sigma", "amount", "block", "overlap", "method", "prev", "next", "planes", "window",
            ],
            |k, v| {
                match k {
                    "sigma" => s.sigma = parse_float_opt(v, 0.0, 100.0, 1.0)?,
                    "amount" => s.amount = parse_float_opt(v, 0.01, 1.0, 1.0)?,
                    "block" => s.block_size = parse_int_opt(v, 8.0, 256.0, 32.0)?,
                    "overlap" => s.overlap = parse_float_opt(v, 0.2, 0.8, 0.5)?,
                    "method" => {
                        s.method =
                            parse_int_unit(v, 0.0, 1.0, 0.0, &[("wiener", 0.0), ("hard", 1.0)])?
                    }
                    "prev" => s.nb_prev = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "next" => s.nb_next = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "planes" => s.planesf = parse_int_opt(v, 0.0, 15.0, 7.0)?,
                    "window" | "win_func" => {
                        s.window = parse_int_unit(
                            v,
                            0.0,
                            (NB_WFUNC - 1) as f64,
                            WFUNC_HANNING as f64,
                            WINDOW_NAMES,
                        )?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn config(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if d.comp[0].depth > 8 {
            // 16-bit path not ported (documented limit)
            return Err(EINVAL);
        }
        if !(self.block_size as u32).is_power_of_two() {
            // upstream uses av_tx PFA for other sizes; only ptwo ported
            return Err(EINVAL);
        }
        let temporal = 1 + self.nb_prev + self.nb_next;
        let mut cfg = FftDnoizCfg {
            depth: d.comp[0].depth,
            nb_planes: plane_count(&d),
            planes: [
                FftDnoizPlane::new(),
                FftDnoizPlane::new(),
                FftDnoizPlane::new(),
                FftDnoizPlane::new(),
            ],
            win: Vec::new(),
            fft: FftCtx::new(self.block_size as usize, false),
            ifft: FftCtx::new(self.block_size as usize, true),
            fft_r: FftCtx::new(temporal as usize, false),
            ifft_r: FftCtx::new(temporal as usize, true),
        };
        cfg.planes[1].planewidth = ceil_rshift(link.w, d.log2_chroma_w);
        cfg.planes[2].planewidth = cfg.planes[1].planewidth;
        cfg.planes[0].planewidth = link.w;
        cfg.planes[3].planewidth = link.w;
        cfg.planes[1].planeheight = ceil_rshift(link.h, d.log2_chroma_h);
        cfg.planes[2].planeheight = cfg.planes[1].planeheight;
        cfg.planes[0].planeheight = link.h;
        cfg.planes[3].planeheight = link.h;

        for i in 0..cfg.nb_planes {
            let p = &mut cfg.planes[i];
            p.b = self.block_size;
            p.n = 1.0 / (p.b * p.b) as f32;
            p.o = llrintf(p.b as f32 * self.overlap);
            let size = p.b - p.o;
            p.nox = (p.planewidth + (size - 1)) / size;
            p.noy = (p.planeheight + (size - 1)) / size;
            p.data_linesize = p.b as usize;
            p.buffer_linesize = 2 * p.b as usize;
            let bb = (p.b * p.b) as usize;
            p.hdata = vec![Cpx::default(); bb];
            p.hdata_out = vec![Cpx::default(); bb];
            p.vdata = vec![Cpx::default(); bb];
            p.vdata_out = vec![Cpx::default(); bb];
            let buf_len = p.b as usize * p.buffer_linesize;
            p.buffer_current = vec![0f32; buf_len];
            if self.nb_prev > 0 {
                p.buffer_prev = vec![0f32; buf_len];
            }
            if self.nb_next > 0 {
                p.buffer_next = vec![0f32; buf_len];
            }
        }
        let mut lut = vec![0f32; self.block_size as usize + 1];
        let mut ov = 0f32;
        generate_window_func(&mut lut, self.block_size as usize + 1, self.window, &mut ov);
        cfg.win = vec![0f32; (self.block_size * self.block_size) as usize];
        for y in 0..self.block_size as usize {
            for x in 0..self.block_size as usize {
                cfg.win[y * self.block_size as usize + x] = lut[y] * lut[x];
            }
        }
        self.cfg = Some(cfg);
        Ok(())
    }

    /// One `filter_frame()` call: returns the produced frame (if any).
    pub fn push_frame(&mut self, in_frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        let use3 = self.nb_prev > 0 && self.nb_next > 0;
        let use_next = self.nb_next > 0;
        let use_prev = self.nb_prev > 0;
        if use3 {
            self.prev = self.cur.take();
            self.cur = self.next.take();
            self.next = Some(in_frame);
            if self.prev.is_none() {
                if let Some(c) = &self.cur {
                    self.prev = Some(c.clone());
                }
            }
            if self.cur.is_none() {
                return Ok(None);
            }
        } else if use_next {
            self.cur = self.next.take();
            self.next = Some(in_frame);
            if self.cur.is_none() {
                return Ok(None);
            }
        } else if use_prev {
            self.prev = self.cur.take();
            self.cur = Some(in_frame);
            if self.prev.is_none() {
                self.prev = self.cur.clone();
            }
        } else {
            self.cur = Some(in_frame);
        }

        let direct = !use3 && !use_next && !use_prev;
        let mut out = if direct {
            self.cur.take().unwrap()
        } else {
            let cur = self.cur.as_ref().unwrap();
            let mut o = alloc_video_frame(cur.format, cur.width, cur.height)?;
            rustmpeg_util::av_frame_copy_props(&mut o, cur);
            o
        };
        let nb_planes = self.cfg.as_ref().ok_or(EINVAL)?.nb_planes;
        let planesf = self.planesf;
        for plane in 0..nb_planes {
            if planesf & (1 << plane) == 0 {
                if !direct {
                    let cur = self.cur.as_ref().unwrap();
                    let d = av_pix_fmt_desc_get(cur.format).ok_or(EINVAL)?;
                    let (pw, ph) = plane_dims(&d, cur.width, cur.height, plane);
                    let sls = cur.linesize[plane].max(0) as usize;
                    let dls = out.linesize[plane].max(0) as usize;
                    let src = cur.plane(plane);
                    let dst = out.plane_mut(plane);
                    for y in 0..ph {
                        dst[y * dls..y * dls + pw].copy_from_slice(&src[y * sls..y * sls + pw]);
                    }
                }
                continue;
            }
            self.denoise_plane(&mut out, plane, direct)?;
        }
        Ok(Some(out))
    }

    /// Flush the delayed frames at EOF (`request_frame`).
    pub fn flush(&mut self) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        if self.nb_next > 0 {
            let buf = if let Some(n) = &self.next {
                n.clone()
            } else if let Some(c) = &self.cur {
                c.clone()
            } else if let Some(p) = &self.prev {
                p.clone()
            } else {
                return Ok(out);
            };
            if let Some(f) = self.push_frame(buf)? {
                out.push(f);
            }
            self.next = None;
            self.cur = None;
        }
        Ok(out)
    }

    fn denoise_plane(&mut self, out: &mut AVFrame, plane: usize, direct: bool) -> Result<(), i32> {
        let Self {
            cfg,
            cur,
            prev,
            next,
            nb_prev,
            nb_next,
            sigma,
            amount,
            method,
            ..
        } = self;
        let cfg = cfg.as_mut().ok_or(EINVAL)?;
        let (nb_prev, nb_next) = (*nb_prev, *nb_next);
        let (sigma, amount, method) = (*sigma, *amount, *method);
        let b = cfg.planes[plane].b as usize;
        let nox = cfg.planes[plane].nox;
        let noy = cfg.planes[plane].noy;

        for y in 0..noy {
            for x in 0..nox {
                // import (reads the source frame)
                {
                    let src_cur: &AVFrame = if direct { out } else { cur.as_ref().unwrap() };
                    let src_prev = prev.as_ref();
                    let src_next = next.as_ref();
                    import_block(
                        cfg, plane, src_cur, src_prev, src_next, nb_prev, nb_next, y, x,
                    );
                }
                // filter
                {
                    let p = &mut cfg.planes[plane];
                    let bls = p.buffer_linesize;
                    match (nb_prev > 0, nb_next > 0) {
                        (true, true) => filter_block3d2(
                            &mut p.buffer_current,
                            &p.buffer_prev,
                            &p.buffer_next,
                            b,
                            bls,
                            cfg.depth,
                            sigma,
                            amount,
                            method,
                            &cfg.fft_r,
                            &cfg.ifft_r,
                        ),
                        (true, false) => filter_block3d1(
                            &mut p.buffer_current,
                            &p.buffer_prev,
                            b,
                            bls,
                            cfg.depth,
                            sigma,
                            amount,
                            method,
                            &cfg.fft_r,
                            &cfg.ifft_r,
                        ),
                        (false, true) => filter_block3d1(
                            &mut p.buffer_current,
                            &p.buffer_next,
                            b,
                            bls,
                            cfg.depth,
                            sigma,
                            amount,
                            method,
                            &cfg.fft_r,
                            &cfg.ifft_r,
                        ),
                        (false, false) => filter_block2d(
                            &mut p.buffer_current,
                            b,
                            bls,
                            cfg.depth,
                            sigma,
                            amount,
                            method,
                        ),
                    }
                }
                // export (writes the output frame)
                export_block(cfg, out, plane, y, x);
            }
        }
        Ok(())
    }
}

/// `import_row8()`.
fn import_row8(
    dst: &mut [Cpx],
    src: &[u8],
    rw: usize,
    scale: f32,
    win: &[f32],
    off: i32,
    last: i32,
) {
    let mirrored = ((-off).min(rw as i32)).max(0) as usize;
    for j in 0..mirrored {
        dst[j].re = src[avpriv_mirror(j as i32 + off, last) as usize] as f32 * scale * win[j];
        dst[j].im = 0.0;
    }
    for j in mirrored..rw {
        dst[j].re = src[(j as i32 + off) as usize] as f32 * scale * win[j];
        dst[j].im = 0.0;
    }
}

/// `export_row8()`.
fn export_row8(src: &[Cpx], dst: &mut [u8], rw: usize, win: &[f32]) {
    for j in 0..rw {
        dst[j] = clip_u8(llrintf(src[j].re / win[j]));
    }
}

/// Horizontal + vertical FFT of one padded block; writes the `b x b`
/// vertical spectrum into `spec` (row-major).
#[allow(clippy::too_many_arguments)]
fn load_block_spectrum(
    fft: &FftCtx,
    hdata: &mut [Cpx],
    hdata_out: &mut [Cpx],
    vdata: &mut [Cpx],
    spec: &mut [Cpx],
    frame: &AVFrame,
    plane: usize,
    y: i32,
    x: i32,
    b: usize,
    size: usize,
    width: i32,
    height: i32,
    hoverlap: i32,
    scale: f32,
    win: &[f32],
) {
    let last = width - 1 - x * size as i32;
    let rh = (b as i32).min(height - y * size as i32 + hoverlap).max(0) as usize;
    let rw = (b as i32).min(width - x * size as i32 + hoverlap).max(0) as usize;
    let srcp = frame.plane(plane);
    let sls = frame.linesize[plane].max(0) as usize;
    let hoff = -hoverlap;
    let mut ddst = 0usize; // row index of the last transformed row

    for i in 0..rh {
        let row = avpriv_mirror(y * size as i32 + i as i32 + hoff, height - 1) as usize;
        let src = &srcp[row * sls + (x as usize) * size..];
        let dst = &mut hdata[i * b..(i + 1) * b];
        import_row8(dst, src, rw, scale, &win[i * b..(i + 1) * b], hoff, last);
        for j in rw..b {
            dst[j].re = dst[rw - 1].re;
            dst[j].im = 0.0;
        }
        let in_row: Vec<Cpx> = hdata[i * b..(i + 1) * b].to_vec();
        fft.run(&in_row, &mut hdata_out[i * b..(i + 1) * b]);
        ddst = i;
    }
    for i in rh..b {
        let src_row: Vec<Cpx> = hdata_out[ddst * b..(ddst + 1) * b].to_vec();
        hdata_out[i * b..(i + 1) * b].copy_from_slice(&src_row);
    }
    for i in 0..b {
        for j in 0..b {
            vdata[j] = hdata_out[j * b + i];
        }
        let in_row: Vec<Cpx> = vdata[..b].to_vec();
        fft.run(&in_row, &mut spec[i * b..(i + 1) * b]);
    }
}

/// One frame's spectrum inside [`import_block`].
#[allow(clippy::too_many_arguments)]
fn import_frame(
    fft: &FftCtx,
    p: &mut FftDnoizPlane,
    frame: &AVFrame,
    plane: usize,
    y: i32,
    x: i32,
    b: usize,
    size: usize,
    width: i32,
    height: i32,
    hoverlap: i32,
    scale: f32,
    win: &[f32],
) -> Vec<Cpx> {
    let mut spec = vec![Cpx::default(); b * b];
    load_block_spectrum(
        fft,
        &mut p.hdata,
        &mut p.hdata_out,
        &mut p.vdata,
        &mut spec,
        frame,
        plane,
        y,
        x,
        b,
        size,
        width,
        height,
        hoverlap,
        scale,
        win,
    );
    spec
}

fn store_spec(buf: &mut [f32], spec: &[Cpx]) {
    for (k, c) in spec.iter().enumerate() {
        buf[2 * k] = c.re;
        buf[2 * k + 1] = c.im;
    }
}

/// `import_block()`: fill the plane's current/prev/next spectra.
fn import_block(
    cfg: &mut FftDnoizCfg,
    plane: usize,
    src_cur: &AVFrame,
    src_prev: Option<&AVFrame>,
    src_next: Option<&AVFrame>,
    nb_prev: i32,
    nb_next: i32,
    y: i32,
    x: i32,
) {
    let b = cfg.planes[plane].b as usize;
    let o = cfg.planes[plane].o as usize;
    let size = b - o;
    let hoverlap = (o / 2) as i32;
    let width = cfg.planes[plane].planewidth;
    let height = cfg.planes[plane].planeheight;
    let scale = 1.0 / ((1 + nb_prev + nb_next) as f32 * b as f32 * b as f32);
    let win = cfg.win.clone();
    let fft = cfg.fft.clone();
    let p = &mut cfg.planes[plane];

    let spec = import_frame(
        &fft, p, src_cur, plane, y, x, b, size, width, height, hoverlap, scale, &win,
    );
    store_spec(&mut p.buffer_current, &spec);
    if nb_prev > 0 {
        if let Some(f) = src_prev {
            let spec = import_frame(
                &fft, p, f, plane, y, x, b, size, width, height, hoverlap, scale, &win,
            );
            store_spec(&mut p.buffer_prev, &spec);
        }
    }
    if nb_next > 0 {
        if let Some(f) = src_next {
            let spec = import_frame(
                &fft, p, f, plane, y, x, b, size, width, height, hoverlap, scale, &win,
            );
            store_spec(&mut p.buffer_next, &spec);
        }
    }
}

/// `export_block()`.
fn export_block(cfg: &mut FftDnoizCfg, out: &mut AVFrame, plane: usize, y: i32, x: i32) {
    let b = cfg.planes[plane].b as usize;
    let o = cfg.planes[plane].o as usize;
    let hoverlap = o / 2;
    let size = b - o;
    let width = cfg.planes[plane].planewidth;
    let height = cfg.planes[plane].planeheight;
    let win = cfg.win.clone();
    let ifft = cfg.ifft.clone();
    let p = &mut cfg.planes[plane];
    let dst_ls = out.linesize[plane].max(0) as usize;

    for i in 0..b {
        let row: Vec<Cpx> = p.buffer_current[2 * i * b..2 * (i + 1) * b]
            .chunks_exact(2)
            .map(|c| Cpx::new(c[0], c[1]))
            .collect();
        let mut out_row = vec![Cpx::default(); b];
        ifft.run(&row, &mut out_row);
        for j in 0..b {
            p.hdata[j * b + i] = out_row[j];
        }
    }

    let rw = (size as i32).min(width - x * size as i32).max(0) as usize;
    let rh = (size as i32).min(height - y * size as i32).max(0) as usize;
    let dstp = out.plane_mut(plane);
    let src_h = &p.hdata;
    for i in 0..rh {
        let row_start = (hoverlap + i) * b;
        let in_row: Vec<Cpx> = src_h[row_start..row_start + b].to_vec();
        let mut out_row = vec![Cpx::default(); b];
        ifft.run(&in_row, &mut out_row);
        let dst = &mut dstp[(y * size as i32 + i as i32) as usize * dst_ls + (x as usize) * size..];
        let wrow = &win[(i + hoverlap) * b + hoverlap..];
        export_row8(&out_row[hoverlap..], dst, rw, wrow);
    }
}

/// `filter_block2d()`.
fn filter_block2d(
    buffer: &mut [f32],
    block: usize,
    bls: usize,
    depth: i32,
    sigma: f32,
    amount: f32,
    method: i32,
) {
    let depthx = (1 << (depth - 8)) as f32 * (1 << (depth - 8)) as f32;
    let sigma = sigma * depthx / (block * block) as f32;
    let limit = 1.0 - amount;
    for i in 0..block {
        for j in 0..block {
            let re = buffer[i * bls + 2 * j];
            let im = buffer[i * bls + 2 * j + 1];
            let power = re * re + im * im;
            let factor = match method {
                0 => (limit).max((power - sigma) / (power + 1e-15)),
                _ => {
                    if power < sigma {
                        limit
                    } else {
                        1.0
                    }
                }
            };
            buffer[i * bls + 2 * j] *= factor;
            buffer[i * bls + 2 * j + 1] *= factor;
        }
    }
}

/// `filter_block3d1()`.
#[allow(clippy::too_many_arguments)]
fn filter_block3d1(
    buffer: &mut [f32],
    prev: &[f32],
    block: usize,
    bls: usize,
    depth: i32,
    sigma: f32,
    amount: f32,
    method: i32,
    fft_r: &FftCtx,
    ifft_r: &FftCtx,
) {
    let depthx = (1 << (depth - 8)) as f32 * (1 << (depth - 8)) as f32;
    let sigma = sigma * depthx / (2.0 * block as f32 * block as f32);
    let limit = 1.0 - amount;
    for i in 0..block {
        for j in 0..block {
            let mut cb = [Cpx::default(); 2];
            cb[0] = Cpx::new(prev[i * bls + 2 * j], prev[i * bls + 2 * j + 1]);
            cb[1] = Cpx::new(buffer[i * bls + 2 * j], buffer[i * bls + 2 * j + 1]);
            let mut ob = [Cpx::default(); 2];
            fft_r.run(&cb, &mut ob);
            for z in 0..2 {
                let power = ob[z].re * ob[z].re + ob[z].im * ob[z].im;
                let factor = match method {
                    0 => (limit).max((power - sigma) / (power + 1e-15)),
                    _ => {
                        if power < sigma {
                            limit
                        } else {
                            1.0
                        }
                    }
                };
                ob[z].re *= factor;
                ob[z].im *= factor;
            }
            let mut rb = [Cpx::default(); 2];
            ifft_r.run(&ob, &mut rb);
            buffer[i * bls + 2 * j] = rb[1].re;
            buffer[i * bls + 2 * j + 1] = rb[1].im;
        }
    }
}

/// `filter_block3d2()`.
#[allow(clippy::too_many_arguments)]
fn filter_block3d2(
    buffer: &mut [f32],
    prev: &[f32],
    next: &[f32],
    block: usize,
    bls: usize,
    depth: i32,
    sigma: f32,
    amount: f32,
    method: i32,
    fft_r: &FftCtx,
    ifft_r: &FftCtx,
) {
    let depthx = (1 << (depth - 8)) as f32 * (1 << (depth - 8)) as f32;
    let sigma = sigma * depthx / (3.0 * block as f32 * block as f32);
    let limit = 1.0 - amount;
    for i in 0..block {
        for j in 0..block {
            let mut cb = [Cpx::default(); 3];
            cb[0] = Cpx::new(prev[i * bls + 2 * j], prev[i * bls + 2 * j + 1]);
            cb[1] = Cpx::new(buffer[i * bls + 2 * j], buffer[i * bls + 2 * j + 1]);
            cb[2] = Cpx::new(next[i * bls + 2 * j], next[i * bls + 2 * j + 1]);
            let mut ob = [Cpx::default(); 3];
            fft_r.run(&cb, &mut ob);
            for z in 0..3 {
                let power = ob[z].re * ob[z].re + ob[z].im * ob[z].im;
                let factor = match method {
                    0 => (limit).max((power - sigma) / (power + 1e-15)),
                    _ => {
                        if power < sigma {
                            limit
                        } else {
                            1.0
                        }
                    }
                };
                ob[z].re *= factor;
                ob[z].im *= factor;
            }
            let mut rb = [Cpx::default(); 3];
            ifft_r.run(&ob, &mut rb);
            buffer[i * bls + 2 * j] = rb[1].re;
            buffer[i * bls + 2 * j + 1] = rb[1].im;
        }
    }
}

impl FilterInstance for FftDnoizFilter {
    fn name(&self) -> &str {
        "fftdnoiz"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        Ok(self.push_frame(frame)?.unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(input: &[Cpx], inv: bool) -> Vec<Cpx> {
        let n = input.len();
        let mut out = vec![Cpx::default(); n];
        for (k, o) in out.iter_mut().enumerate() {
            let mut re = 0f64;
            let mut im = 0f64;
            for (j, x) in input.iter().enumerate() {
                let phase = if inv {
                    2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64
                } else {
                    -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64
                };
                let (s, c) = phase.sin_cos();
                re += x.re as f64 * c - x.im as f64 * s;
                im += x.re as f64 * s + x.im as f64 * c;
            }
            *o = Cpx::new(re as f32, im as f32);
        }
        out
    }

    #[test]
    fn fft_bit_exact_vs_c_reference() {
        // Reference words produced by compiling the real release/9.1
        // libavutil tx sources (gcc -O2, scalar C) and running
        // AV_TX_FLOAT_FFT on the input below.
        let cases: &[(usize, bool, &str)] = &[
            (1, false, "c2480000 c1a00000"),
            (1, true, "c2480000 c1a00000"),
            (
                3,
                false,
                "c21c0000 c1d80000 c2820d74 4178afe0 c237e517 c2422bf8",
            ),
            (
                3,
                true,
                "c21c0000 c1d80000 c237e517 c2422bf8 c2820d74 4178afe0",
            ),
            (
                32,
                false,
                "c2400000 c1b00000 c2360a6c c1e52cd4 c311ea3f c1d59c0e c331a335 c1c8f25d 429c9ecc c240b138 c284feb1 c2f6f3c4 4245324c c243c264 c1d8c3de c1cb2464 43090000 c3730000 c35bfee7 432bf394 c33784b7 c12eeb04 c3253cc2 c2a91682 4321bb42 43d4e7a4 c1aa8f70 c1a057ce c28ad705 42af5e61 c286b23c 4152b5d8 41000000 c1400000 c363c415 c3178c76 c2182c65 c2bbd164 4205e88c c258d45e 4343b09a c3c3e9d9 c2671f77 42f054a0 c33941eb 42989720 c3024c58 4293efc4 429e0000 c1d80000 41163ba0 c2ea0584 c24217c4 424e2b91 c29cf810 42cd3ace c06ed0a0 c2073d20 c34a8500 c1364378 c2e53e4b c3030a28 c1db019a c201f5d8",
            ),
            (
                32,
                true,
                "c2400000 c1b00000 c1db019a c201f5d8 c2e53e4b c3030a28 c34a8500 c1364378 c06ed0a0 c2073d20 c29cf810 42cd3ace c24217c4 424e2b91 41163ba0 c2ea0584 429e0000 c1d80000 c3024c58 4293efc4 c33941eb 42989720 c2671f77 42f054a0 4343b09a c3c3e9d9 4205e88c c258d45e c2182c65 c2bbd164 c363c415 c3178c76 41000000 c1400000 c286b23c 4152b5d8 c28ad705 42af5e61 c1aa8f70 c1a057ce 4321bb42 43d4e7a4 c3253cc2 c2a91682 c33784b7 c12eeb04 c35bfee7 432bf394 43090000 c3730000 c1d8c3de c1cb2464 4245324c c243c264 c284feb1 c2f6f3c4 429c9ecc c240b138 c331a335 c1c8f25d c311ea3f c1d59c0e c2360a6c c1e52cd4",
            ),
            (
                64,
                false,
                "c1000000 c1600000 c1cfe660 c1d70e5c 40db4160 422b220a c2cc9e06 c2752f32 c2cf5918 c17bb1ac c26c0469 40c7da4c c26f15fe 4157f8c4 c29ad409 43b5be09 c1cc0660 c29ef93a 4237f1dc 4123ac60 c34db7ad c212384a c304c564 c184054c 41a43b28 41ad4050 c2c9dc74 c29cdf0c c2bdad1b 42c139e3 c2215b6f c2409e4d 424c0000 41980000 c4421986 c3ece353 c30efb44 c24166fc c27b274c c2fe0d3c c2f0b1ee c2236335 c337d147 41e4a1e9 c39c381c c31cb9b1 c3cb3a94 c36e0292 4421e6a2 43cd3f7c 4310a812 42079760 431c7b56 c255e75d c28bf222 4299a87b c24cf388 42b9ced9 c2c2d210 40bece84 c2094052 c35e41bc 43434aaa 41c75ec0 41800000 c1c00000 432b9704 c3420620 c3088fdf c2f82c3b c190129a 4318b8b8 c220e6e4 c2ab0370 bee65280 c110e882 4304fce4 41cb9e52 420344ea c2dadda7 442ce033 c3c841b2 c3d673f6 43608ec8 c31be46f 4324c678 c3465a58 c20aa2b2 c3686dab 4264493c c2a6efde 4301486a c395c69b 43001c14 c2f96728 c13d9b44 43350000 c3150000 c111a420 41173520 c171b720 c36cd249 c1e8b0c8 c2cdf434 c0703100 431215a0 c2f2a542 41631c82 c33893b9 42de761a 422b0388 c2b27153 c2466a20 c1d3f7c0 c1cb7c64 c39e33b7 c22c4ac0 c1e22746 42bb61f0 42c7a491 c30cdcd8 c21e8716 c331ff90 c0749758 42320192 c26faff2 c2796858 c0d4bed0",
            ),
            (
                64,
                true,
                "c1000000 c1600000 c2796858 c0d4bed0 42320192 c26faff2 c331ff90 c0749758 c30cdcd8 c21e8716 42bb61f0 42c7a491 c22c4ac0 c1e22746 c1cb7c64 c39e33b7 c2466a20 c1d3f7c0 422b0388 c2b27153 c33893b9 42de761a c2f2a542 41631c82 c0703100 431215a0 c1e8b0c8 c2cdf434 c171b720 c36cd249 c111a420 41173520 43350000 c3150000 c2f96728 c13d9b44 c395c69b 43001c14 c2a6efde 4301486a c3686dab 4264493c c3465a58 c20aa2b2 c31be46f 4324c678 c3d673f6 43608ec8 442ce033 c3c841b2 420344ea c2dadda7 4304fce4 41cb9e52 bee65280 c110e882 c220e6e4 c2ab0370 c190129a 4318b8b8 c3088fdf c2f82c3b 432b9704 c3420620 41800000 c1c00000 43434aaa 41c75ec0 c2094052 c35e41bc c2c2d210 40bece84 c24cf388 42b9ced9 c28bf222 4299a87b 431c7b56 c255e75d 4310a812 42079760 4421e6a2 43cd3f7c c3cb3a94 c36e0292 c39c381c c31cb9b1 c337d147 41e4a1e9 c2f0b1ee c2236335 c27b274c c2fe0d3c c30efb44 c24166fc c4421986 c3ece353 424c0000 41980000 c2215b6f c2409e4d c2bdad1b 42c139e3 c2c9dc74 c29cdf0c 41a43b28 41ad4050 c304c564 c184054c c34db7ad c212384a 4237f1dc 4123ac60 c1cc0660 c29ef93a c29ad409 43b5be09 c26f15fe 4157f8c4 c26c0469 40c7da4c c2cf5918 c17bb1ac c2cc9e06 c2752f32 40db4160 422b220a c1cfe660 c1d70e5c",
            ),
            (
                128,
                false,
                "c2800000 c1f80000 4052d9a0 c2e27790 405dbd00 c24cead2 3efa3200 c28fd709 bf84d4c0 42987a9b 4234fed0 c3865616 42a0e8aa c2569a62 c1e7737e c11b65c0 c1c3f3d8 41399dc4 c279f4f8 4150ea48 4221b12a c14f0242 4135bd80 42312ba7 41c4eb48 42951bcf c29d2d4a 4315b65c c36955cc 4423531b 42619550 c292a6fc c1129e00 c2f95160 c0a86400 c1b15690 408926a0 41300d08 42854824 c3a94d6a c24df451 41f54c0a c257f902 425bb1ea c2aa79eb 40735d40 c2d234e0 42d4dcad 423582c8 c2fab2ef 4360581a c29035d6 c2731ca8 42168ced c2bb89c0 42835c3c c36fd0cd 43072fe2 42b0539e c3132dec 40839b9c c2803b9c 422486b0 c2b71f7c c1800000 c2f20000 4408d3ce c43a8360 c405e9f0 c3c225f2 c1eef302 43f134dc c2c5214b 4385df4e c2c432ef 434e062c 42031166 42680c04 c312a1ee 43371855 c3182734 43504c61 c36b2a09 42dc29b0 c38d772d 4336fed7 41966104 40f909a8 c3ad9c58 435745fa c3aa23f7 4346076f c3fb821e 4387827f c4c0ab00 441efd04 44555755 c3ac58c2 4377710e c2a3a5ea 436d4d4d c2e1b420 429f5936 c17d6cd0 43968c7f c2a46484 c3050d1a c2282d62 c262069e 4220dbe4 c27a1f37 42154590 c223ce5f 4127d200 4321819c 41b36baa c1d7a4f6 429e12d2 42fe5ef7 438a93d3 c37c2660 c2df17c3 c3a4e7bb c2160e3c 43bed8ea c2acb73b 41e97d00 409308f0 42000000 c0e00000 42b823a9 40f24900 43a46bb5 c24dce42 c3909e74 c2a65af5 c2865427 c30eff02 c3b7ae5c 4377882b c31c4fb6 424f681e 42c22688 42869765 c34b49a5 c2185fb1 c30536ac c0d46900 c2e90515 c047e928 c257cf04 c2bb9718 43887426 42b7da37 424152b2 41d395a4 c15912b8 c2033160 4379aeb4 42dbe034 4456ca78 43b65458 c4b837cb c42f22c0 c3fc5cfa c34d9b80 c39a0a25 c30053fe c2e3f6aa c1f9f58e c2cf193d c220ea72 c3a79501 c33b79fc c360d7e4 c3353714 c37528d2 c264b5b2 c34a0e6a c279eadb 41be565d 42c7eaf0 c38999ed c2aa9b72 c3809dbf c1c201ac c3ae384a 431c14f8 40bddaa4 c4591a2a 442a5449 43d3d931 42a00000 c2640000 c2330358 c2bebb1c 4109e860 c2484684 42babb82 427d0e2c c32fb542 c3b990a6 c2a0625b c31d3b00 c25bed22 c2ece460 c391c7b0 c3278b5f 429fdea8 4278c6bc c291ce92 c32eac20 c1b008e0 c32f1ee5 c1b947dc c2a28aa6 3f68cb00 c27fdc26 43885867 43a7c3fe c242e00c c2a5e25b c1379680 c26fb2a0 41c51560 c2ae9cf6 42202ce8 4330af43 c35d53db c41a5982 c10dcf38 c2e603ba c2824ddd c26c50a9 c1b2cdb4 40925ca0 40f91850 43338416 c1c45a9e c3bb429a c05111f0 c2ffec78 41985f10 c2855ca8 c297ae4a c1b45d8e 416175a8 435471b7 c1901924 c2ea5b7d c085f5c0 c2f41832 bff41180 c19c24f4 3f348600 4246c9c6",
            ),
            (
                128,
                true,
                "c2800000 c1f80000 3f348600 4246c9c6 bff41180 c19c24f4 c085f5c0 c2f41832 c1901924 c2ea5b7d 416175a8 435471b7 c297ae4a c1b45d8e 41985f10 c2855ca8 c05111f0 c2ffec78 c1c45a9e c3bb429a 40f91850 43338416 c1b2cdb4 40925ca0 c2824ddd c26c50a9 c10dcf38 c2e603ba c35d53db c41a5982 42202ce8 4330af43 41c51560 c2ae9cf6 c1379680 c26fb2a0 c242e00c c2a5e25b 43885867 43a7c3fe 3f68cb00 c27fdc26 c1b947dc c2a28aa6 c1b008e0 c32f1ee5 c291ce92 c32eac20 429fdea8 4278c6bc c391c7b0 c3278b5f c25bed22 c2ece460 c2a0625b c31d3b00 c32fb542 c3b990a6 42babb82 427d0e2c 4109e860 c2484684 c2330358 c2bebb1c 42a00000 c2640000 442a5449 43d3d931 40bddaa4 c4591a2a c3ae384a 431c14f8 c3809dbf c1c201ac c38999ed c2aa9b72 41be565d 42c7eaf0 c34a0e6a c279eadb c37528d2 c264b5b2 c360d7e4 c3353714 c3a79501 c33b79fc c2cf193d c220ea72 c2e3f6aa c1f9f58e c39a0a25 c30053fe c3fc5cfa c34d9b80 c4b837cb c42f22c0 4456ca78 43b65458 4379aeb4 42dbe034 c15912b8 c2033160 424152b2 41d395a4 43887426 42b7da37 c257cf04 c2bb9718 c2e90515 c047e928 c30536ac c0d46900 c34b49a5 c2185fb1 42c22688 42869765 c31c4fb6 424f681e c3b7ae5c 4377882b c2865427 c30eff02 c3909e74 c2a65af5 43a46bb5 c24dce42 42b823a9 40f24900 42000000 c0e00000 41e97d00 409308f0 43bed8ea c2acb73b c3a4e7bb c2160e3c c37c2660 c2df17c3 42fe5ef7 438a93d3 c1d7a4f6 429e12d2 4321819c 41b36baa c223ce5f 4127d200 c27a1f37 42154590 c262069e 4220dbe4 c3050d1a c2282d62 43968c7f c2a46484 429f5936 c17d6cd0 436d4d4d c2e1b420 4377710e c2a3a5ea 44555755 c3ac58c2 c4c0ab00 441efd04 c3fb821e 4387827f c3aa23f7 4346076f c3ad9c58 435745fa 41966104 40f909a8 c38d772d 4336fed7 c36b2a09 42dc29b0 c3182734 43504c61 c312a1ee 43371855 42031166 42680c04 c2c432ef 434e062c c2c5214b 4385df4e c1eef302 43f134dc c405e9f0 c3c225f2 4408d3ce c43a8360 c1800000 c2f20000 422486b0 c2b71f7c 40839b9c c2803b9c 42b0539e c3132dec c36fd0cd 43072fe2 c2bb89c0 42835c3c c2731ca8 42168ced 4360581a c29035d6 423582c8 c2fab2ef c2d234e0 42d4dcad c2aa79eb 40735d40 c257f902 425bb1ea c24df451 41f54c0a 42854824 c3a94d6a 408926a0 41300d08 c0a86400 c1b15690 c1129e00 c2f95160 42619550 c292a6fc c36955cc 4423531b c29d2d4a 4315b65c 41c4eb48 42951bcf 4135bd80 42312ba7 4221b12a c14f0242 c279f4f8 4150ea48 c1c3f3d8 41399dc4 c1e7737e c11b65c0 42a0e8aa c2569a62 4234fed0 c3865616 bf84d4c0 42987a9b 3efa3200 c28fd709 405dbd00 c24cead2 4052d9a0 c2e27790",
            ),
        ];
        for &(n, inv, hex) in cases {
            let input: Vec<Cpx> = (0..n)
                .map(|i| {
                    Cpx::new(
                        ((i * 37) % 100) as f32 - 50.0,
                        ((i * 11) % 41) as f32 - 20.0,
                    )
                })
                .collect();
            let ctx = FftCtx::new(n, inv);
            let mut got = vec![Cpx::default(); n];
            ctx.run(&input, &mut got);
            let want: Vec<u32> = hex
                .split_whitespace()
                .map(|w| u32::from_str_radix(w, 16).unwrap())
                .collect();
            assert_eq!(want.len(), 2 * n);
            for i in 0..n {
                assert_eq!(
                    got[i].re.to_bits(),
                    want[2 * i],
                    "n={n} inv={inv} bin {i} re"
                );
                assert_eq!(
                    got[i].im.to_bits(),
                    want[2 * i + 1],
                    "n={n} inv={inv} bin {i} im"
                );
            }
        }
    }

    #[test]
    fn fft_matches_naive_dft() {
        for &n in &[2usize, 4, 8, 16, 32, 64, 128] {
            for &inv in &[false, true] {
                let input: Vec<Cpx> = (0..n)
                    .map(|i| {
                        Cpx::new(
                            ((i * 37) % 100) as f32 - 50.0,
                            ((i * 11) % 41) as f32 - 20.0,
                        )
                    })
                    .collect();
                let ctx = FftCtx::new(n, inv);
                let mut got = vec![Cpx::default(); n];
                ctx.run(&input, &mut got);
                let want = naive_dft(&input, inv);
                for i in 0..n {
                    let d = ((got[i].re - want[i].re).abs()).max((got[i].im - want[i].im).abs());
                    assert!(d < 1e-2, "fft n={n} inv={inv} bin {i}: {d}");
                }
            }
        }
    }

    #[test]
    fn rdft_roundtrip() {
        for &n in &[4usize, 8, 16, 32, 64] {
            let input: Vec<f32> = (0..n).map(|i| ((i * 53) % 120) as f32 - 60.0).collect();
            let fwd = RdftCtx::new(n, false);
            let inv = RdftCtx::new(n, true);
            let mut spec = vec![0f32; n + 2];
            fwd.forward(&input, &mut spec);
            let mut out = vec![0f32; n];
            inv.inverse(&spec, &mut out);
            for i in 0..n {
                let want = input[i] * n as f32;
                assert!(
                    (out[i] - want).abs() < 0.05 * n as f32,
                    "rdft n={n} sample {i}: got {} want {want}",
                    out[i]
                );
            }
        }
    }
    #[test]
    fn rdft_bit_exact_vs_c_reference() {
        // Reference words from the real release/9.1 libavutil tx sources.
        let cases: &[(usize, bool, &str)] = &[
            (
                4,
                false,
                "c2280000 00000000 c2d40000 c1600000 41600000 00000000",
            ),
            (4, true, "42800000 c2480000 c2f00000 c3060000"),
            (
                8,
                false,
                "c2980000 00000000 c2b80000 c287322a c2b80000 c1e00000 c2b80000 c1399154 43140000 00000000",
            ),
            (
                8,
                true,
                "43080000 431097ca c3300000 c29534c0 c2f00000 c30497ca c2800000 c34165a0",
            ),
            (
                16,
                false,
                "00000000 00000000 c27ffffe 42002d28 c2800000 c307322a c2800000 42384efe c2800000 c2600000 c2800000 42b8f029 c2800000 c1b99154 c2800001 439737cf c2800000 00000000",
            ),
            (
                16,
                true,
                "c2600000 431e0084 433d04f3 42595958 c3680000 c357bd8e c285f61a 417bf560 c2f00000 c362a3b8 c32d04f3 4181ee60 c1000000 c34b9f3e c3d6827a 43a8d644",
            ),
            (
                32,
                false,
                "41000000 00000000 c1fb4966 c211e021 c189135c 41915460 426aac78 42fc4c31 c354da52 c3398a03 c2d78d7e c24ece52 c2a427ee c195b0ac 42db6372 4204a2ae c3000000 41000000 c2fb6374 41efcf68 c32dec09 42942529 42b78d7e c27991c2 c22c96b8 4219d7f4 c295563c 42cc67ff c36edd94 440bbccd 417692cc c2e9d008 c1000000 00000000",
            ),
            (
                32,
                true,
                "41800000 42c50f07 c31f9006 43d99168 43bd04f3 c38e9f36 4383f90c 426a479c c3e80000 c344b191 c3654f23 c21bb626 c305f61a c30db851 43732ebf c2bc7c02 c3700000 c2bbb24b c3732ebe c30c81b1 c3ad04f3 c21328c4 43654f24 c3416931 c1800000 427dc69c c383f90c c38ae154 c456827a 43e0293e 431f9005 430b245e",
            ),
            (
                64,
                false,
                "42400000 00000000 424251f6 420d03a5 c2d42896 c25c1450 420368a4 c20c1306 c23cbf80 42450070 410d1b48 c27f744a 43285cd8 43011c46 43b3ae16 c03e1740 c3d4da52 421a827a c3060870 c282164d c30b2fea 42a1eb5e c32dda22 c1427ae0 c26d9357 4286addb c3754ca1 4314bffa 3ff57d20 c1be179c c2942df4 c398b46b c1800000 41800000 c3127a1f c1d2cf10 c207abe9 c1f1038c c2ef2e32 4291a76a c2e263c4 c2ad020d 43501164 4397d0ab 42d65fd7 426e4fdd c3342d5c 42c285e3 c2ac96b8 40d413d0 c2da4cc2 43129ac1 c3485cd8 42a2702b c2d611eb 43512882 c4490e5a 4445da0a 438604c8 c34eb96c 42942896 c357e50c 42d7f937 c0ee020e c1800000 00000000",
            ),
            (
                64,
                true,
                "42800000 c2886e1c 43526cff c174c810 c3966d98 4389167d 42052430 44856c39 4376f5de c3bd1dcf 42e91261 c37da9c2 43bdde22 c2a06814 442c9d7a c41deafe c42c0000 411c6ca0 c36219f2 c3cd4ee2 c2fd8c6a c25d5e70 c3053506 c27f724c c2c46f20 c2bf4ad6 c3c26ec2 43a291a5 41c512c0 43b39731 c3150bd8 c3e2dd1f 00000000 c313d562 c3641659 c33e3635 c1c512c0 c3a39c53 c38a74f9 c27a8040 c336f5de c4332450 4384d1c4 4344f8ba 42fd8c68 42d08f5a c3a928d3 426918c8 c3880001 439b6bbb c2fc14a0 42b250d2 c3bdde22 c3a51eca c378f7b4 c2a9d9de c4ebb90e 43969afc 441e1f9a 42f7ca53 43966d98 42202568 4326b534 42a390e4",
            ),
        ];
        for &(n, inv, hex) in cases {
            let input: Vec<f32> = (0..n + 2).map(|i| ((i * 53) % 120) as f32 - 60.0).collect();
            let want: Vec<u32> = hex
                .split_whitespace()
                .map(|w| u32::from_str_radix(w, 16).unwrap())
                .collect();
            let mut got = vec![0f32; if inv { n } else { n + 2 }];
            if inv {
                RdftCtx::new(n, true).inverse(&input, &mut got);
            } else {
                RdftCtx::new(n, false).forward(&input[..n], &mut got);
            }
            assert_eq!(want.len(), got.len());
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), want[i], "n={n} inv={inv} word {i}");
            }
        }
    }

    #[test]
    fn convolve_option_table() {
        let d = ConvolveFilter::parse("", ConvolveMode::Convolve).unwrap();
        assert_eq!((d.planes, d.impulse), (7, 1));
        assert_eq!(d.noise, 1e-7);
        let d = ConvolveFilter::parse("planes=15:impulse=first:noise=0.5", ConvolveMode::Convolve)
            .unwrap();
        assert_eq!((d.planes, d.impulse), (15, 0));
        assert_eq!(d.noise, 0.5);
        // positional shorthand: planes impulse noise
        let d = ConvolveFilter::parse("1:all:0.25", ConvolveMode::Convolve).unwrap();
        assert_eq!((d.planes, d.impulse), (1, 1));
        assert_eq!(d.noise, 0.25);
        assert!(ConvolveFilter::parse("planes=16", ConvolveMode::Convolve).is_err());
        assert!(ConvolveFilter::parse("impulse=2", ConvolveMode::Convolve).is_err());
        assert!(ConvolveFilter::parse("noise=2", ConvolveMode::Convolve).is_err());
        // xcorrelate: secondary unit, no noise option
        let x = ConvolveFilter::parse("secondary=first", ConvolveMode::XCorrelate).unwrap();
        assert_eq!(x.impulse, 0);
        assert!(ConvolveFilter::parse("noise=0.5", ConvolveMode::XCorrelate).is_err());
    }

    #[test]
    fn fftfilt_option_table() {
        let d = FftFiltFilter::parse("").unwrap();
        assert_eq!(d.dc, [0, 0, 0]);
        assert_eq!(d.eval_mode, 0);
        assert_eq!(d.weight_str[0].as_deref(), Some("1"));
        assert_eq!(d.weight_str[1], None);
        let f = FftFiltFilter::parse(
            "dc_Y=1000:dc_U=1:dc_V=2:weight_Y=X:weight_U=Y:weight_V=1:eval=frame",
        )
        .unwrap();
        assert_eq!(f.dc, [1000, 1, 2]);
        assert_eq!(f.eval_mode, 1);
        assert!(FftFiltFilter::parse("dc_Y=1001").is_err());
        assert!(FftFiltFilter::parse("eval=2").is_err());
    }

    #[test]
    fn fftdnoiz_option_table() {
        let d = FftDnoizFilter::parse("").unwrap();
        assert_eq!(d.sigma, 1.0);
        assert_eq!(d.amount, 1.0);
        assert_eq!(d.block_size, 32);
        assert_eq!(d.overlap, 0.5);
        assert_eq!((d.method, d.nb_prev, d.nb_next, d.planesf), (0, 0, 0, 7));
        assert_eq!(d.window, WFUNC_HANNING);
        let f = FftDnoizFilter::parse(
            "sigma=100:amount=0.01:block=8:overlap=0.2:method=hard:prev=1:next=1:planes=15:window=kaiser",
        )
        .unwrap();
        assert_eq!(f.sigma, 100.0);
        assert_eq!(f.amount, 0.01);
        assert_eq!(f.block_size, 8);
        assert_eq!(f.overlap, 0.2);
        assert_eq!((f.method, f.nb_prev, f.nb_next, f.planesf), (1, 1, 1, 15));
        assert_eq!(f.window, WFUNC_KAISER);
        assert!(FftDnoizFilter::parse("block=257").is_err());
        assert!(FftDnoizFilter::parse("sigma=101").is_err());
        assert!(FftDnoizFilter::parse("window=nope").is_err());
    }

    #[test]
    fn window_functions_cover_the_range() {
        let mut lut = [0f32; 33];
        for w in 0..NB_WFUNC {
            let mut ov = 0f32;
            generate_window_func(&mut lut, 33, w, &mut ov);
            assert!(lut.iter().all(|v| v.is_finite()), "window {w}");
        }
    }
}
