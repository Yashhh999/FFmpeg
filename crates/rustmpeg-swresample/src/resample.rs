//! Windowed-sinc polyphase resampler — port of `libswresample/resample.c`
//! (`build_filter` + `resample_init`) and the float (`FLTP`) instantiation of
//! `resample_template.c` (`resample_common` / `resample_linear`), upstream
//! @ 6f15ff6 (fetched to `upstream-refs/resample.c`).
//!
//! Defaults mirror `libswresample/options.c`: `filter_size = 32`,
//! `phase_shift = 10` (1024 phases), `cutoff = 0` → `0.97` in
//! `resample_init`, `filter_type = Kaiser`, `kaiser_beta = 9`,
//! `linear_interp = 1`, `exact_rational = 1`. For downsampling the Kaiser
//! sinc is widened by `1/factor` with `factor = min(out*cutoff/in, 1)`
//! (true anti-alias lowpass); for upsampling `factor` clamps to 1 and the
//! bank is a pure interpolation kernel. Each phase row is normalized by the
//! phase-0 row sum exactly as C (`norm` accumulated only for `ph == 0`), so
//! DC is preserved up to the per-phase row-sum ripple inherent in C.
//!
//! Deviations from upstream C (honest list):
//! - f32 only. C's default internal format for s16 graphs is `S16P` with a
//!   fixed-point bank (`filter_shift = 15`, coefficients `lrintf(tab*scale/
//!   norm)`, integer accumulation). We build the `FLTP` bank
//!   (`filter_shift = 0`, scale 1) and accumulate in f32, so `SwrContext`
//!   s16 output differs from C's integer path by roughly the fixed-point
//!   quantization noise (~1 s16 LSB), not bit-exact. Accumulation is a
//!   plain sequential f32 sum; C's template splits even/odd taps and the
//!   SIMD DSP (`resample_dsp.c`) reorders further, so we are not bit-exact
//!   against the SIMD float path either.
//! - Phase stepping uses the exact gcd-reduced rational `in_rate/out_rate`
//!   (i128 numerator per output) instead of C's `src_incr`/`dst_incr`
//!   counters (`av_reduce(out, in*phase_count)` then scaled by powers of
//!   two in `resample_init`). Both visit the same rational grid; C's
//!   `av_reduce` bound can in principle approximate where ours stays exact.
//!   The fractional position is quantized to the phase grid and, with
//!   `linear_interp`, linearly interpolated between adjacent phase rows
//!   (C `resample_linear`); the duplicated/mirrored last bank row is built
//!   exactly as in C's `build_filter` / `resample_init` epilogue.
//! - The `Cubic` filter type is ported literally from `build_filter`; its
//!   polynomial kernel grows unboundedly for `|x| > 2`, so at the default
//!   `filter_size = 32` it is not a usable anti-alias filter (upstream
//!   behaviour — cubic is only sensible with a tiny filter size). The
//!   default and tested-quality types are Kaiser / Blackman-Nuttall.
//! - `exact_rational` phase-count reduction at init is ported
//!   (`av_reduce(out, in, INT_MAX)` numerator becomes the phase count when
//!   it fits, e.g. 2:1 → 1 phase). `rebuild_filter_bank_with_compensation`
//!   / `set_compensation` (timestamp-drift compensation) is *not* ported;
//!   there is no compensation distance.
//! - Streaming edges: the start of stream is even-reflected
//!   (`x[-1] = x[0]`, `x[-2] = x[1]`, edge-repeat mirror), mirroring C's
//!   `invert_initial_buffer`; the end (on [`SincResampler::flush_planar`])
//!   is reflected the same way (`x[N] = x[N-1]`), mirroring
//!   `resample_flush`. Unlike soxr there is no additional latency trimming
//!   beyond this: output sample 0 is the zero-phase filtered value at
//!   input time 0. `process_planar` emits an output only once every tap
//!   (including the phase-interpolation row, same window) is available, so
//!   a stream delays output by roughly half the filter length in input
//!   samples — like C's `swr_convert` — and the tail is drained by
//!   `flush_planar`.
//! - Oracle fixtures (`tests/fixtures/`): generated with system FFmpeg
//!   9.1 (Gyan) as `ffmpeg -i sine1000_44100.wav -ar 22050 -f f32le`.
//!   Note the CLI default aresample engine in this build is the *swr*
//!   Kaiser sinc, not soxr (the generated fixture is bit-identical to an
//!   explicit `aresample=resampler=swr` run and differs from
//!   `resampler=soxr` by up to ~0.0029 absolute). So the oracle compares
//!   against the same kernel family, differing only in fixed-point vs
//!   float arithmetic and edge handling; the test therefore asserts
//!   interior RMS difference, length, and frequency content rather than
//!   bit equality.

use rustmpeg_util::{av_bessel_i0, av_gcd, av_reduce};

/// `enum SwrFilterType` values (swresample.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    /// `SWR_FILTER_TYPE_CUBIC` (0)
    Cubic = 0,
    /// `SWR_FILTER_TYPE_BLACKMAN_NUTTALL` (1)
    BlackmanNuttall = 1,
    /// `SWR_FILTER_TYPE_KAISER` (2) — upstream default.
    Kaiser = 2,
}

impl Default for FilterType {
    fn default() -> Self {
        Self::Kaiser
    }
}

/// Resampler parameters mirroring the AVOptions that affect the kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SincResamplerConfig {
    /// `filter_size` (default 32): taps at `factor == 1` before widening.
    pub filter_size: i32,
    /// `phase_shift` (default 10): `phase_count = 1 << phase_shift`.
    pub phase_shift: u32,
    /// `cutoff` (default 0 → 0.97 in `resample_init`).
    pub cutoff: f64,
    /// `kaiser_beta` (default 9).
    pub kaiser_beta: f64,
    /// `filter_type` (default Kaiser).
    pub filter_type: FilterType,
    /// `linear_interp` (default true): interpolate between adjacent phases.
    pub linear_interp: bool,
    /// `exact_rational` (default true): reduce the phase count to the
    /// numerator of the reduced out/in ratio when it fits.
    pub exact_rational: bool,
}

impl Default for SincResamplerConfig {
    fn default() -> Self {
        Self {
            filter_size: 32,
            phase_shift: 10,
            cutoff: 0.0,
            kaiser_beta: 9.0,
            filter_type: FilterType::Kaiser,
            linear_interp: true,
            exact_rational: true,
        }
    }
}

/// Exact output length for one-shot resampling:
/// `round(in_len * out_rate / in_rate)` (half up), matching the length
/// produced by [`resample_planar`] / process+flush.
pub fn output_sample_count(in_len: usize, in_rate: i32, out_rate: i32) -> usize {
    if in_len == 0 || in_rate <= 0 || out_rate <= 0 {
        return 0;
    }
    let num = in_len as i128 * out_rate as i128;
    let den = in_rate as i128;
    // floor(num/den + 1/2) for non-negative values.
    ((2 * num + den) / (2 * den)) as usize
}

/// Windowed-sinc polyphase resampler for f32 planar audio.
///
/// Streaming state: input is appended to a history buffer (the consumed
/// prefix is dropped once no future window — including start reflection —
/// can reference it). Channel count is fixed by the first
/// [`process_planar`](Self::process_planar) call.
#[derive(Debug, Clone)]
pub struct SincResampler {
    in_rate: i32,
    out_rate: i32,
    config: SincResamplerConfig,
    factor: f64,
    phase_count: usize,
    filter_length: usize,
    filter_alloc: usize,
    /// `(phase_count + 1) * filter_alloc` f32 coefficients; the extra row
    /// is the mirrored phase-0 row built by C for linear interpolation.
    filter_bank: Vec<f32>,
    /// gcd-reduced step: input position of output k is `k*step_num/step_den`.
    step_num: i64,
    step_den: i64,
    // --- stream state ---
    channels: usize,
    history: Vec<Vec<f32>>,
    history_start: i64,
    total_in: i64,
    next_out: i64,
    flushed: bool,
}

impl SincResampler {
    /// `resample_init(out_rate, in_rate, ...)` for the FLTP format.
    /// Returns `AVERROR(EINVAL)` (-22) on invalid rates/config.
    pub fn new(in_rate: i32, out_rate: i32, config: SincResamplerConfig) -> Result<Self, i32> {
        if in_rate <= 0 || out_rate <= 0 {
            return Err(-22);
        }
        if config.filter_size < 0 || config.phase_shift > 24 {
            return Err(-22);
        }
        if !(config.cutoff >= 0.0 && config.cutoff <= 1.0) || !config.kaiser_beta.is_finite() {
            return Err(-22);
        }
        // resample_init: cutoff = cutoff0 ? cutoff0 : 0.97
        let cutoff = if config.cutoff != 0.0 {
            config.cutoff
        } else {
            0.97
        };
        let factor = (out_rate as f64 * cutoff / in_rate as f64).min(1.0);
        if config.filter_size as f64 / factor > (i32::MAX as f64) / 256.0 {
            return Err(-22); // C: "Filter length too large"
        }
        let mut phase_count: usize = 1usize << config.phase_shift;
        if config.exact_rational {
            // av_reduce(&pc_exact, &pc_exact_den, out_rate, in_rate, INT_MAX)
            let (pc_exact, _, _) = av_reduce(out_rate as i64, in_rate as i64, i32::MAX as i64);
            if pc_exact >= 1 && (pc_exact as usize) <= phase_count {
                phase_count = pc_exact as usize;
            }
        }
        let mut filter_length = ((config.filter_size as f64 / factor).ceil() as i64).max(1);
        if filter_length > 1 {
            filter_length = (filter_length + 1) & !1; // FFALIGN(..., 2)
        }
        let filter_length = filter_length as usize;
        let filter_alloc = align_up(filter_length, 8);
        let bank_len = (phase_count + 1).checked_mul(filter_alloc).ok_or(-22)?;
        let mut filter_bank = vec![0.0f32; bank_len];
        build_filter(
            &mut filter_bank,
            factor,
            filter_length,
            filter_alloc,
            phase_count,
            &config,
        );
        let g = av_gcd(in_rate as i64, out_rate as i64).max(1);
        Ok(Self {
            in_rate,
            out_rate,
            config,
            factor,
            phase_count,
            filter_length,
            filter_alloc,
            filter_bank,
            step_num: in_rate as i64 / g,
            step_den: out_rate as i64 / g,
            channels: 0,
            history: Vec::new(),
            history_start: 0,
            total_in: 0,
            next_out: 0,
            flushed: false,
        })
    }

    /// Default-config constructor.
    pub fn with_default_rates(in_rate: i32, out_rate: i32) -> Result<Self, i32> {
        Self::new(in_rate, out_rate, SincResamplerConfig::default())
    }

    pub fn in_rate(&self) -> i32 {
        self.in_rate
    }

    pub fn out_rate(&self) -> i32 {
        self.out_rate
    }

    pub fn config(&self) -> &SincResamplerConfig {
        &self.config
    }

    /// `filter_length` after widening/aligning (C `c->filter_length`).
    pub fn filter_length(&self) -> usize {
        self.filter_length
    }

    /// Phase count actually built (after exact-rational reduction).
    pub fn phase_count(&self) -> usize {
        self.phase_count
    }

    /// Anti-alias factor `min(out*cutoff/in, 1)`.
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// Coefficients of one phase row (length `filter_length`).
    pub fn phase_coefficients(&self, phase: usize) -> &[f32] {
        let base = phase * self.filter_alloc;
        &self.filter_bank[base..base + self.filter_length]
    }

    /// True once the stream has been flushed (tail drained).
    pub fn is_flushed(&self) -> bool {
        self.flushed
    }

    /// Discard stream state (history, counters), keeping the filter bank.
    pub fn reset(&mut self) {
        self.channels = 0;
        self.history.clear();
        self.history_start = 0;
        self.total_in = 0;
        self.next_out = 0;
        self.flushed = false;
    }

    /// Append one chunk of planar input and emit every output whose full
    /// window is now available (at most `max_out` per channel). The start
    /// of stream is reflection-extended; the end is *not* (call
    /// [`flush_planar`](Self::flush_planar) at EOF). Calling with empty
    /// planes drains backlog up to `max_out`. After flush, returns empty
    /// planes. Planes shorter than the first are zero-padded, longer are
    /// truncated to the first plane's length.
    pub fn process_planar(&mut self, input: &[&[f32]], max_out: usize) -> Vec<Vec<f32>> {
        if self.flushed {
            return vec![Vec::new(); self.channels];
        }
        if self.channels == 0 {
            self.channels = input.len();
            if self.channels == 0 {
                return Vec::new();
            }
            self.history = vec![Vec::new(); self.channels];
        }
        let n_in = input.first().map(|p| p.len()).unwrap_or(0);
        if n_in > 0 {
            for ch in 0..self.channels {
                let plane: &[f32] = input.get(ch).copied().unwrap_or(&[]);
                let take = plane.len().min(n_in);
                self.history[ch].extend_from_slice(&plane[..take]);
                if take < n_in {
                    let cur_len = self.history[ch].len();
                    self.history[ch].resize(cur_len + (n_in - take), 0.0);
                }
            }
            self.total_in += n_in as i64;
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        while out[0].len() < max_out {
            let out_idx = self.next_out;
            let (base, _, _) = self.position(out_idx);
            let window_end = base - self.center() + self.filter_length as i64 - 1;
            if window_end >= self.total_in {
                break;
            }
            for ch in 0..self.channels {
                let v = self.compute_output(ch, out_idx);
                out[ch].push(v);
            }
            self.next_out += 1;
        }
        self.drop_consumed_history();
        out
    }

    /// Drain the remaining tail (reflection-extended at the end, as in C
    /// `resample_flush`), at most `max_out` samples per channel. Repeated
    /// calls continue draining until [`output_sample_count`] total outputs
    /// have been produced for the stream. Marks the stream flushed.
    pub fn flush_planar(&mut self, max_out: usize) -> Vec<Vec<f32>> {
        if self.channels == 0 {
            return Vec::new();
        }
        self.flushed = true;
        let total_out =
            output_sample_count(self.total_in.max(0) as usize, self.in_rate, self.out_rate) as i64;
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        while out[0].len() < max_out && self.next_out < total_out {
            let out_idx = self.next_out;
            for ch in 0..self.channels {
                let v = self.compute_output(ch, out_idx);
                out[ch].push(v);
            }
            self.next_out += 1;
        }
        out
    }

    fn center(&self) -> i64 {
        ((self.filter_length - 1) / 2) as i64
    }

    /// Exact input position of output `k`: `(floor, frac_num, step_den)`.
    fn position(&self, k: i64) -> (i64, i64, i64) {
        let num = k as i128 * self.step_num as i128;
        let den = self.step_den as i128;
        ((num / den) as i64, (num % den) as i64, self.step_den)
    }

    /// Sample at absolute input index `idx`, mirroring upstream edges:
    /// start reflection is about sample 0 (`x[-k] = x[k]`, from
    /// `invert_initial_buffer`), end reflection is about the half-sample
    /// past the last sample (`x[N+j] = x[N-1-j]`, from `resample_flush`).
    fn sample_at(&self, ch: usize, idx: i64) -> f32 {
        let n = self.total_in;
        if n <= 0 || self.history[ch].is_empty() {
            return 0.0;
        }
        let r = if (0..n).contains(&idx) {
            idx
        } else if n == 1 {
            0
        } else if idx < 0 {
            let period = 2 * n;
            let m = idx.rem_euclid(period);
            if m > n { period - m } else if m == n { n - 1 } else { m }
        } else {
            let period = 2 * n;
            let m = idx.rem_euclid(period);
            if m >= n { period - 1 - m } else { m }
        };
        let pos = r - self.history_start;
        if pos < 0 {
            // Only reachable if history was dropped past a still-needed
            // reflected index; treat as silence rather than panicking.
            // drop_consumed_history keeps a margin preventing this.
            return 0.0;
        }
        self.history[ch].get(pos as usize).copied().unwrap_or(0.0)
    }

    fn compute_output(&self, ch: usize, out_idx: i64) -> f32 {
        let (base, frac_num, den) = self.position(out_idx);
        let start = base - self.center();
        let phase_float = frac_num as f64 / den as f64 * self.phase_count as f64;
        let mut phase = phase_float as usize;
        if phase >= self.phase_count {
            phase = self.phase_count - 1;
        }
        let mut acc = 0.0f32;
        let row = phase * self.filter_alloc;
        for i in 0..self.filter_length {
            acc += self.sample_at(ch, start + i as i64) * self.filter_bank[row + i];
        }
        if self.config.linear_interp && self.phase_count > 1 {
            let t = (phase_float - phase as f64) as f32;
            if t > 0.0 {
                let mut acc2 = 0.0f32;
                let row2 = (phase + 1) * self.filter_alloc;
                for i in 0..self.filter_length {
                    acc2 += self.sample_at(ch, start + i as i64) * self.filter_bank[row2 + i];
                }
                acc += (acc2 - acc) * t;
            }
        }
        acc
    }

    fn drop_consumed_history(&mut self) {
        if self.total_in <= 0 || self.history_start >= self.total_in {
            return;
        }
        let (base, _, _) = self.position(self.next_out);
        // Keep everything from two samples before the next window start,
        // and always retain at least the last filter_length+16 samples
        // (end-reflection on flush needs the tail).
        let by_pos = (base - self.center() - 2).max(0);
        let tail = self
            .total_in
            .saturating_sub(self.filter_length as i64 + 16)
            .max(0);
        let drop_before = by_pos.min(tail);
        if drop_before > self.history_start {
            let nd = (drop_before - self.history_start) as usize;
            for plane in &mut self.history {
                let nd = nd.min(plane.len());
                plane.drain(..nd);
            }
            self.history_start = drop_before;
        }
    }
}

/// One-shot resample of planar f32 audio with default config: process all
/// input, then flush the reflection-extended tail. Output length per
/// channel is exactly [`output_sample_count`].
pub fn resample_planar(
    input: &[&[f32]],
    in_rate: i32,
    out_rate: i32,
) -> Result<Vec<Vec<f32>>, i32> {
    let mut r = SincResampler::with_default_rates(in_rate, out_rate)?;
    let mut out = r.process_planar(input, usize::MAX);
    let tail = r.flush_planar(usize::MAX);
    for (ch, t) in out.iter_mut().zip(tail) {
        ch.extend(t);
    }
    Ok(out)
}

#[inline]
fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

/// Literal port of `build_filter` (FLTP branch, scale = 1<<0 = 1) for a
/// bank of `phase_count + 1` rows x `alloc` f32.
#[allow(clippy::too_many_arguments)]
fn build_filter(
    filter: &mut [f32],
    factor_in: f64,
    tap_count: usize,
    alloc: usize,
    phase_count: usize,
    config: &SincResamplerConfig,
) {
    let mut factor = factor_in;
    if factor > 1.0 {
        factor = 1.0;
    }
    let ph_nb = if phase_count % 2 == 1 {
        phase_count
    } else {
        phase_count / 2 + 1
    };
    let center = (tap_count - 1) / 2;
    // sin_lut is only built (and only used) when factor == 1.0.
    let sin_lut: Vec<f64> = if factor == 1.0 {
        (0..ph_nb)
            .map(|ph| {
                (std::f64::consts::PI * ph as f64 / phase_count as f64).sin()
                    * if center & 1 != 0 { 1.0 } else { -1.0 }
            })
            .collect()
    } else {
        vec![0.0; ph_nb]
    };
    let mut tab = vec![0.0f64; tap_count];
    let mut norm = 0.0f64;
    for ph in 0..ph_nb {
        let mut s = if factor == 1.0 { sin_lut[ph] } else { 0.0 };
        for i in 0..tap_count {
            let offset = (i as f64 - center as f64) - ph as f64 / phase_count as f64;
            let x = std::f64::consts::PI * offset * factor;
            let mut y = if x == 0.0 {
                1.0
            } else if factor == 1.0 {
                s / x
            } else {
                x.sin() / x
            };
            match config.filter_type {
                FilterType::Cubic => {
                    let d = -0.5f64;
                    let xx = (offset * factor).abs();
                    if xx < 1.0 {
                        y = 1.0 - 3.0 * xx * xx
                            + 2.0 * xx * xx * xx
                            + d * (-xx * xx + xx * xx * xx);
                    } else {
                        y = d * (-4.0 + 8.0 * xx - 5.0 * xx * xx + xx * xx * xx);
                    }
                }
                FilterType::BlackmanNuttall => {
                    let w = 2.0 * x / (factor * tap_count as f64);
                    let t = -w.cos();
                    y *= 0.3635819 - 0.4891775 * t + 0.1365995 * (2.0 * t * t - 1.0)
                        - 0.0106411 * (4.0 * t * t * t - 3.0 * t);
                }
                FilterType::Kaiser => {
                    let w = 2.0 * x / (factor * tap_count as f64 * std::f64::consts::PI);
                    y *= av_bessel_i0(config.kaiser_beta * (1.0 - w * w).max(0.0).sqrt());
                }
            }
            tab[i] = y;
            s = -s;
            if ph == 0 {
                norm += y;
            }
        }
        // FLTP store: tab[i] * scale / norm with scale = 1<<0 = 1 (f64 math).
        for i in 0..tap_count {
            filter[ph * alloc + i] = (tab[i] / norm) as f32;
        }
        if phase_count % 2 == 0 {
            // Mirror row; for ph == 0 this fills the extra (phase_count+1)th
            // row used by resample_linear at the last phase.
            for i in 0..tap_count {
                filter[(phase_count - ph) * alloc + tap_count - 1 - i] = filter[ph * alloc + i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKIP: usize = 512;

    fn sine(freq: f64, rate: i32, n: usize, amp: f64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin()) as f32
            })
            .collect()
    }

    fn rms(x: &[f32]) -> f64 {
        if x.is_empty() {
            return 0.0;
        }
        (x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64).sqrt()
    }

    fn rms_diff(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len().min(b.len());
        if n == 0 {
            return 0.0;
        }
        (a[..n]
            .iter()
            .zip(&b[..n])
            .map(|(p, q)| {
                let d = *p as f64 - *q as f64;
                d * d
            })
            .sum::<f64>()
            / n as f64)
            .sqrt()
    }

    fn interior(x: &[f32]) -> &[f32] {
        if x.len() > 2 * SKIP {
            &x[SKIP..x.len() - SKIP]
        } else {
            x
        }
    }

    /// Correlation amplitude at `freq`SR (Goertzel-style sin/cos pair).
    fn amplitude_at(x: &[f32], freq: f64, rate: i32) -> f64 {
        let (mut s, mut c) = (0.0f64, 0.0f64);
        for (i, v) in x.iter().enumerate() {
            let p = 2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64;
            s += *v as f64 * p.sin();
            c += *v as f64 * p.cos();
        }
        2.0 * (s * s + c * c).sqrt() / x.len().max(1) as f64
    }

    #[test]
    fn downsample_sine_rms_and_length() {
        let n = 44100usize;
        let inp = sine(1000.0, 44100, n, 0.5);
        let out = resample_planar(&[&inp], 44100, 22050).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), output_sample_count(n, 44100, 22050));
        assert_eq!(out[0].len(), 22050);
        let ideal = sine(1000.0, 22050, out[0].len(), 0.5);
        let rel = rms_diff(interior(&out[0]), interior(&ideal)) / rms(interior(&ideal));
        // Kaiser sinc vs ideal sine: passband ripple + s16-free float path.
        assert!(rel < 2e-3, "rel rms diff {rel:e}");
        let amp = amplitude_at(interior(&out[0]), 1000.0, 22050);
        assert!((amp - 0.5).abs() < 0.01 * 0.5, "amp {amp}");
        let off = amplitude_at(interior(&out[0]), 1137.0, 22050);
        assert!(off < 0.05 * 0.5, "off-freq amp {off}");
    }

    #[test]
    fn upsample_sine_rms_and_length() {
        let n = 22050usize;
        let inp = sine(1000.0, 22050, n, 0.5);
        let out = resample_planar(&[&inp], 22050, 44100).unwrap();
        assert_eq!(out[0].len(), output_sample_count(n, 22050, 44100));
        assert_eq!(out[0].len(), 44100);
        let ideal = sine(1000.0, 44100, out[0].len(), 0.5);
        let rel = rms_diff(interior(&out[0]), interior(&ideal)) / rms(interior(&ideal));
        assert!(rel < 2e-3, "rel rms diff {rel:e}");
        let amp = amplitude_at(interior(&out[0]), 1000.0, 44100);
        assert!((amp - 0.5).abs() < 0.01 * 0.5, "amp {amp}");
    }

    #[test]
    fn arbitrary_rate_length_exactness() {
        for (n, ir, orr) in [
            (1000usize, 44100, 48000),
            (999, 48000, 44100),
            (441, 44100, 48000),
            (12345, 96000, 44100),
            (7, 8000, 44100),
            (1, 44100, 22050),
        ] {
            let inp = vec![0.25f32; n];
            let out = resample_planar(&[&inp], ir, orr).unwrap();
            let expect = ((2 * n as i128 * orr as i128 + ir as i128) / (2 * ir as i128)) as usize;
            assert_eq!(out[0].len(), expect, "n={n} {ir}->{orr}");
            assert_eq!(out[0].len(), output_sample_count(n, ir, orr));
        }
        // Empty input -> empty output.
        let out = resample_planar(&[&[]], 44100, 22050).unwrap();
        assert!(out[0].is_empty());
    }

    #[test]
    fn dc_preservation() {
        for (ir, orr) in [(44100, 22050), (22050, 44100), (44100, 48000)] {
            let inp = vec![0.25f32; 44100];
            let out = resample_planar(&[&inp], ir, orr).unwrap();
            let mid = interior(&out[0]);
            let md = mid
                .iter()
                .map(|v| (*v as f64 - 0.25).abs())
                .fold(0.0f64, f64::max);
            assert!(md < 2e-3, "dc dev {md:e} {ir}->{orr}");
            // Reflection edges also preserve DC exactly-ish at the ends.
            let edge = out[0]
                .iter()
                .map(|v| (*v as f64).abs())
                .fold(0.0f64, f64::max);
            assert!((edge - 0.25).abs() < 5e-3, "edge max {edge}");
        }
    }

    #[test]
    fn alias_rejection_downsample() {
        // 15 kHz is above the 22050 Nyquist (11025) and above the 0.97
        // cutoff; a proper anti-alias sinc must remove it (linear interp
        // would alias it at near-full amplitude).
        let inp = sine(15000.0, 44100, 44100, 0.5);
        let out = resample_planar(&[&inp], 44100, 22050).unwrap();
        let r = rms(interior(&out[0]));
        assert!(r < 0.02 * 0.5 / (2.0f64).sqrt() * 4.0, "alias rms {r}");
        assert!(r < 0.01, "alias rms {r} (input rms {})", rms(&inp));
    }

    #[test]
    fn streaming_chunked_equals_oneshot() {
        let inp = sine(1000.0, 44100, 44100, 0.5);
        let mut r = SincResampler::with_default_rates(44100, 22050).unwrap();
        let mut acc: Vec<f32> = Vec::new();
        let mut off = 0;
        while off < inp.len() {
            let take = 100.min(inp.len() - off); // odd chunk < filter window
            let out = r.process_planar(&[&inp[off..off + take]], usize::MAX);
            acc.extend_from_slice(&out[0]);
            off += take;
        }
        // Capacity-limited draining of the same backlog.
        loop {
            let out = r.process_planar(&[&[]], 7);
            if out[0].is_empty() {
                break;
            }
            acc.extend_from_slice(&out[0]);
        }
        acc.extend_from_slice(&r.flush_planar(usize::MAX)[0]);
        // After flush, further process yields nothing.
        assert!(r.process_planar(&[&inp[..10]], usize::MAX)[0].is_empty());
        let whole = resample_planar(&[&inp], 44100, 22050).unwrap();
        assert_eq!(acc.len(), whole[0].len());
        assert_eq!(acc.len(), 22050);
        assert_eq!(acc, whole[0], "chunked stream must be bit-identical");
    }

    #[test]
    fn filter_types_smoke() {
        let inp = sine(1000.0, 44100, 44100, 0.5);
        let ideal = sine(1000.0, 22050, 22050, 0.5);
        for ft in [FilterType::Kaiser, FilterType::BlackmanNuttall] {
            let cfg = SincResamplerConfig {
                filter_type: ft,
                ..Default::default()
            };
            let mut r = SincResampler::new(44100, 22050, cfg).unwrap();
            let mut out = r.process_planar(&[&inp], usize::MAX);
            out[0].extend_from_slice(&r.flush_planar(usize::MAX)[0]);
            assert_eq!(out[0].len(), 22050, "{ft:?}");
            let rel = rms_diff(interior(&out[0]), interior(&ideal)) / rms(interior(&ideal));
            assert!(rel < 2e-3, "{ft:?} rel {rel:e}");
        }
        // Cubic is ported literally from build_filter; its polynomial kernel
        // grows unboundedly beyond |x| > 2, so (as upstream) it is only a
        // sane interpolation kernel with a tiny filter_size. Smoke-test it
        // there: correct length, finite, roughly tracks a sine.
        let cfg = SincResamplerConfig {
            filter_size: 4,
            filter_type: FilterType::Cubic,
            ..Default::default()
        };
        let mut r = SincResampler::new(22050, 44100, cfg).unwrap();
        let up_in = sine(1000.0, 22050, 22050, 0.5);
        let mut out = r.process_planar(&[&up_in], usize::MAX);
        out[0].extend_from_slice(&r.flush_planar(usize::MAX)[0]);
        assert_eq!(out[0].len(), 44100);
        assert!(out[0].iter().all(|v| v.is_finite()));
        let ideal_up = sine(1000.0, 44100, 44100, 0.5);
        let rel = rms_diff(interior(&out[0]), interior(&ideal_up)) / rms(interior(&ideal_up));
        assert!(rel < 0.05, "cubic rel {rel:e}");
    }

    #[test]
    fn bank_shape_and_validation() {
        let r = SincResampler::with_default_rates(44100, 22050).unwrap();
        // factor = 22050*0.97/44100 = 0.485; ceil(32/0.485)=66 (already even)
        assert!((r.factor() - 0.485).abs() < 1e-12);
        assert_eq!(r.filter_length(), 66);
        // exact_rational: 22050/44100 reduces to 1/2 -> 1 phase.
        assert_eq!(r.phase_count(), 1);
        let row_sum: f32 = r.phase_coefficients(0).iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-6, "row0 sum {row_sum}");
        let up = SincResampler::with_default_rates(22050, 44100).unwrap();
        assert_eq!(up.filter_length(), 32);
        assert_eq!(up.phase_count(), 2);
        // Invalid inputs.
        assert!(SincResampler::with_default_rates(0, 44100).is_err());
        assert_eq!(
            SincResampler::with_default_rates(44100, -1).unwrap_err(),
            -22
        );
        let bad = SincResamplerConfig {
            phase_shift: 25,
            ..Default::default()
        };
        assert_eq!(SincResampler::new(44100, 48000, bad).unwrap_err(), -22);
        let bad_cut = SincResamplerConfig {
            cutoff: 1.5,
            ..Default::default()
        };
        assert_eq!(SincResampler::new(44100, 48000, bad_cut).unwrap_err(), -22);
    }

    #[test]
    fn multi_channel_independent() {
        let l = sine(1000.0, 44100, 22050, 0.5);
        let rr = sine(2000.0, 44100, 22050, 0.25);
        let out = resample_planar(&[&l, &rr], 44100, 22050).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 11025);
        assert_eq!(out[1].len(), 11025);
        let a1 = amplitude_at(interior(&out[1]), 2000.0, 22050);
        assert!((a1 - 0.25).abs() < 0.01 * 0.25, "ch1 amp {a1}");
        let a0 = amplitude_at(interior(&out[0]), 1000.0, 22050);
        assert!((a0 - 0.5).abs() < 0.01 * 0.5, "ch0 amp {a0}");
    }
}
