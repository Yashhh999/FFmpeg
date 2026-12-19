//! FLAC DSP functions - literal port of `libavcodec/flacdsp.c`,
//! `libavcodec/flacdsp_template.c` and the LPC helpers of
//! `libavcodec/flacdsp.h`.
//!
//! The C code instantiates `flacdsp_template.c` four times (16/32-bit
//! samples, packed/planar output) and installs the function pointers in
//! [`FlacDspContext`] from [`FlacDspContext::new`] exactly like
//! `ff_flacdsp_init`. The template is reproduced with `macro_rules!`.
//!
//! Semantics notes (kept from the C source):
//! * `SUINT` is `unsigned` in production builds (`libavutil/internal.h`),
//!   so the 16-bit LPC path accumulates in wrapping 32-bit arithmetic.
//!   Rust uses `wrapping_*` for every operation the C code performs on
//!   unsigned values (signed overflow is UB in C but wraps on the
//!   supported two's-complement targets).
//! * `int16_t`/`int32_t` stores truncate; the byte planes written here are
//!   the same little-endian machine representation `AVFrame.data` holds.
//! * The only deviations are safety guards: indexes are clipped to the
//!   supplied slices (C would read/write out of bounds on malformed
//!   arguments) so no input can panic. Valid inputs behave identically.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_arguments,
    clippy::similar_names
)]

use rustmpeg_util::av_log2;

/// `enum AVSampleFormat` subset accepted by `ff_flacdsp_init`
/// (the decoder negotiates S16/S16P/S32/S32P only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlacSampleFormat {
    /// `AV_SAMPLE_FMT_S16` - packed 16-bit.
    S16,
    /// `AV_SAMPLE_FMT_S16P` - planar 16-bit.
    S16P,
    /// `AV_SAMPLE_FMT_S32` - packed 32-bit.
    S32,
    /// `AV_SAMPLE_FMT_S32P` - planar 32-bit.
    S32P,
}

/// `void (*decorrelate[4])(uint8_t **out, int32_t **in, int channels,
///                        int len, int shift)`.
///
/// `out` holds the destination planes as raw bytes (one plane per channel
/// for the planar layouts, a single interleaved plane for the packed
/// layouts), `input` the decoded i32 planes, `shift` the sample shift
/// (`flac_set_bps`: `16 - streaminfo.bps` or `32 - streaminfo.bps`).
pub type DecorrelateFn =
    fn(out: &mut [Vec<u8>], input: &[Vec<i32>], channels: usize, len: usize, shift: u32);

/// `void (*lpc16)(int32_t *samples, const int coeffs[32], int order,
///                int qlevel, int len)`.
pub type Lpc16Fn = fn(decoded: &mut [i32], coeffs: &[i32], pred_order: usize, qlevel: u32, len: usize);
/// `void (*lpc32)(...)` - 64-bit accumulator over i32 samples.
pub type Lpc32Fn = Lpc16Fn;
/// `void (*lpc33)(int64_t *samples, const int32_t *residual,
///                const int coeffs[32], int pred_order, int qlevel, int len)`.
pub type Lpc33Fn = fn(
    decoded: &mut [i64],
    residual: &[i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
);
/// `void (*wasted32)(int32_t *decoded, int wasted, int len)`.
pub type Wasted32Fn = fn(decoded: &mut [i32], wasted: u32, len: usize);
/// `void (*wasted33)(int64_t *decoded, const int32_t *residual,
///                   int wasted, int len)`.
pub type Wasted33Fn = fn(decoded: &mut [i64], residual: &[i32], wasted: u32, len: usize);

/// `FLACDSPContext`.
#[derive(Clone, Copy)]
pub struct FlacDspContext {
    /// Indexed by `ch_mode`: 0 = independent, 1 = left/side, 2 = right/side,
    /// 3 = mid/side (`FLAC_CHMODE_*`).
    pub decorrelate: [DecorrelateFn; 4],
    pub lpc16: Lpc16Fn,
    pub lpc32: Lpc32Fn,
    pub lpc33: Lpc33Fn,
    pub wasted32: Wasted32Fn,
    pub wasted33: Wasted33Fn,
}

impl std::fmt::Debug for FlacDspContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlacDspContext").finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// flacdsp_template.c
// ---------------------------------------------------------------------------

fn put_s16(out: &mut [Vec<u8>], plane: usize, index: usize, v: i32) {
    let off = index * 2;
    if let Some(slot) = out.get_mut(plane).and_then(|p| p.get_mut(off..off + 2)) {
        slot.copy_from_slice(&(v as i16).to_le_bytes());
    }
}

fn put_s32(out: &mut [Vec<u8>], plane: usize, index: usize, v: i32) {
    let off = index * 4;
    if let Some(slot) = out.get_mut(plane).and_then(|p| p.get_mut(off..off + 4)) {
        slot.copy_from_slice(&v.to_le_bytes());
    }
}

fn in_sample(input: &[Vec<i32>], ch: usize, index: usize) -> i32 {
    input
        .get(ch)
        .and_then(|p| p.get(index))
        .copied()
        .unwrap_or(0)
}

/// `SAMPLE_SIZE`/`PLANAR` instantiation of `flacdsp_template.c`.
///
/// `$planar`: `OUT(n) = n` and `S(s,c,i) = s[c][i]`; otherwise
/// `OUT(n) = n[0]` and `S(s,c,i) = *s++` (interleaved).
macro_rules! flac_decorrelate_template {
    ($modname:ident, $put:ident, $planar:expr) => {
        mod $modname {
            use super::{$put, DecorrelateFn, in_sample};

            /// Source/destination index of channel `c`, sample `j`.
            #[inline]
            fn index(c: usize, j: usize, channels: usize) -> (usize, usize) {
                if $planar { (c, j) } else { (0, j * channels + c) }
            }

            pub(super) fn indep(
                out: &mut [Vec<u8>],
                input: &[Vec<i32>],
                channels: usize,
                len: usize,
                shift: u32,
            ) {
                for j in 0..len {
                    for i in 0..channels {
                        let v = (in_sample(input, i, j) as u32).wrapping_shl(shift);
                        let (plane, pos) = index(i, j, channels);
                        $put(out, plane, pos, v as i32);
                    }
                }
            }

            pub(super) fn ls(
                out: &mut [Vec<u8>],
                input: &[Vec<i32>],
                channels: usize,
                len: usize,
                shift: u32,
            ) {
                for i in 0..len {
                    let a = in_sample(input, 0, i) as u32;
                    let b = in_sample(input, 1, i) as u32;
                    let (p0, o0) = index(0, i, channels);
                    let (p1, o1) = index(1, i, channels);
                    $put(out, p0, o0, a.wrapping_shl(shift) as i32);
                    $put(out, p1, o1, a.wrapping_sub(b).wrapping_shl(shift) as i32);
                }
            }

            pub(super) fn rs(
                out: &mut [Vec<u8>],
                input: &[Vec<i32>],
                channels: usize,
                len: usize,
                shift: u32,
            ) {
                for i in 0..len {
                    let a = in_sample(input, 0, i) as u32;
                    let b = in_sample(input, 1, i) as u32;
                    let (p0, o0) = index(0, i, channels);
                    let (p1, o1) = index(1, i, channels);
                    $put(out, p0, o0, a.wrapping_add(b).wrapping_shl(shift) as i32);
                    $put(out, p1, o1, b.wrapping_shl(shift) as i32);
                }
            }

            pub(super) fn ms(
                out: &mut [Vec<u8>],
                input: &[Vec<i32>],
                channels: usize,
                len: usize,
                shift: u32,
            ) {
                for i in 0..len {
                    let mut a = in_sample(input, 0, i) as u32;
                    let b = in_sample(input, 1, i);
                    a = a.wrapping_sub((b >> 1) as u32);
                    let (p0, o0) = index(0, i, channels);
                    let (p1, o1) = index(1, i, channels);
                    $put(out, p0, o0, a.wrapping_add(b as u32).wrapping_shl(shift) as i32);
                    $put(out, p1, o1, a.wrapping_shl(shift) as i32);
                }
            }

            pub(super) const FUNCS: [DecorrelateFn; 4] = [indep, ls, rs, ms];
        }
    };
}

flac_decorrelate_template!(decorr_16, put_s16, false);
flac_decorrelate_template!(decorr_16p, put_s16, true);
flac_decorrelate_template!(decorr_32, put_s32, false);
flac_decorrelate_template!(decorr_32p, put_s32, true);

// ---------------------------------------------------------------------------
// LPC / wasted helpers (flacdsp.c)
// ---------------------------------------------------------------------------

/// `flac_lpc_16_c`: the 16-bit unrolled LPC synthesis (`SUINT` = unsigned).
pub fn flac_lpc_16_c(
    decoded: &mut [i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    let len = len.min(decoded.len());
    let mut i = pred_order;
    // for (i = pred_order; i < len - 1; i += 2, decoded += 2)
    while i < len && i + 1 < len {
        let base = i - pred_order;
        let mut c = coeffs.first().copied().unwrap_or(0) as u32;
        let mut d = decoded[base] as u32;
        let mut s0: i32 = 0;
        let mut s1: i32 = 0;
        // for (j = 1; j < pred_order; j++) { s0 += c*d; d = decoded[j];
        //                                    s1 += c*d; c = coeffs[j]; }
        let mut j = 1usize;
        while j < pred_order {
            s0 = s0.wrapping_add(c.wrapping_mul(d) as i32);
            d = decoded[base + j] as u32;
            s1 = s1.wrapping_add(c.wrapping_mul(d) as i32);
            c = coeffs.get(j).copied().unwrap_or(0) as u32;
            j += 1;
        }
        s0 = s0.wrapping_add(c.wrapping_mul(d) as i32);
        let d_next = (decoded[i] as u32).wrapping_add(s0.wrapping_shr(qlevel) as u32);
        decoded[i] = d_next as i32;
        s1 = s1.wrapping_add(c.wrapping_mul(d_next) as i32);
        decoded[i + 1] =
            (decoded[i + 1] as u32).wrapping_add(s1.wrapping_shr(qlevel) as u32) as i32;
        i += 2;
    }
    // if (i < len) { scalar tail }
    if i < len {
        let base = i - pred_order;
        let mut sum: i32 = 0;
        for j in 0..pred_order {
            let c = coeffs.get(j).copied().unwrap_or(0);
            sum = sum.wrapping_add(c.wrapping_mul(decoded[base + j]));
        }
        decoded[i] = (decoded[i] as u32).wrapping_add(sum.wrapping_shr(qlevel) as u32) as i32;
    }
}

/// `flac_lpc_32_c`: 64-bit accumulator LPC synthesis.
pub fn flac_lpc_32_c(
    decoded: &mut [i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    let len = len.min(decoded.len());
    for i in pred_order..len {
        let base = i - pred_order;
        let mut sum: i64 = 0;
        for j in 0..pred_order {
            let c = coeffs.get(j).copied().unwrap_or(0);
            sum = sum.wrapping_add(i64::from(c).wrapping_mul(i64::from(decoded[base + j])));
        }
        decoded[i] = decoded[i].wrapping_add(sum.wrapping_shr(qlevel) as i32);
    }
}

/// `flac_lpc_33_c`: 64-bit samples, residual supplied separately.
pub fn flac_lpc_33_c(
    decoded: &mut [i64],
    residual: &[i32],
    coeffs: &[i32],
    pred_order: usize,
    qlevel: u32,
    len: usize,
) {
    let len = len.min(decoded.len());
    for i in pred_order..len {
        let base = i - pred_order;
        let mut sum: i64 = 0;
        for j in 0..pred_order {
            let c = coeffs.get(j).copied().unwrap_or(0);
            sum = sum.wrapping_add((c as u64).wrapping_mul(decoded[base + j] as u64) as i64);
        }
        let res = residual.get(i).copied().unwrap_or(0);
        decoded[i] = (res as i64 as u64).wrapping_add(sum.wrapping_shr(qlevel) as u64) as i64;
    }
}

/// `flac_wasted_32_c`: `decoded[i] = (unsigned)decoded[i] << wasted`.
pub fn flac_wasted_32_c(decoded: &mut [i32], wasted: u32, len: usize) {
    for v in decoded.iter_mut().take(len) {
        *v = (*v as u32).wrapping_shl(wasted) as i32;
    }
}

/// `flac_wasted_33_c`: `decoded[i] = (uint64_t)residual[i] << wasted`.
pub fn flac_wasted_33_c(decoded: &mut [i64], residual: &[i32], wasted: u32, len: usize) {
    for (i, v) in decoded.iter_mut().take(len).enumerate() {
        let r = residual.get(i).copied().unwrap_or(0);
        *v = (r as i64 as u64).wrapping_shl(wasted) as i64;
    }
}

impl FlacDspContext {
    /// `ff_flacdsp_init(c, fmt, channels)` (C-only SIMD initialisers omitted).
    #[must_use]
    pub fn new(fmt: FlacSampleFormat, channels: usize) -> Self {
        let _ = channels;
        let decorrelate = match fmt {
            FlacSampleFormat::S32 => decorr_32::FUNCS,
            FlacSampleFormat::S32P => decorr_32p::FUNCS,
            FlacSampleFormat::S16 => decorr_16::FUNCS,
            FlacSampleFormat::S16P => decorr_16p::FUNCS,
        };
        Self {
            decorrelate,
            lpc16: flac_lpc_16_c,
            lpc32: flac_lpc_32_c,
            lpc33: flac_lpc_33_c,
            wasted32: flac_wasted_32_c,
            wasted33: flac_wasted_33_c,
        }
    }
}

impl Default for FlacDspContext {
    fn default() -> Self {
        Self::new(FlacSampleFormat::S16P, 1)
    }
}

/// `av_log2` helper re-exported for the decoder's LPC-path selection
/// (`bps + coeff_prec + av_log2(pred_order) <= 32`).
#[must_use]
pub fn flac_lpc16_sufficient(bps: i32, coeff_prec: i32, pred_order: usize) -> bool {
    bps <= 16 && bps + coeff_prec + av_log2(pred_order as u32) <= 32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u32) -> i32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state as i32
    }

    /// Straight scalar reference: the FLAC LPC synthesis
    ///   decoded[i] += (sum_j coeffs[j]*decoded[i-order+j]) >> shift
    /// with the 16-bit path's wrapping 32-bit unsigned arithmetic. (The
    /// decoder stores coefficients reversed, so `coeffs[0]` pairs with the
    /// *oldest* sample `i - order`, unlike the encoder template.)
    fn lpc16_scalar(decoded: &mut [i32], coeffs: &[i32], order: usize, qlevel: u32) {
        let n = decoded.len();
        for i in order..n {
            let mut sum: i32 = 0;
            for j in 0..order {
                sum = sum.wrapping_add(
                    (coeffs[j] as u32).wrapping_mul(decoded[i - order + j] as u32) as i32,
                );
            }
            decoded[i] = (decoded[i] as u32)
                .wrapping_add(sum.wrapping_shr(qlevel) as u32) as i32;
        }
    }

    #[test]
    fn lpc16_matches_scalar_for_all_orders() {
        let mut st = 0x1234_5678u32;
        for order in 0..=32usize {
            for len in [0usize, 1, 2, 3, 7, 8, 33, 64] {
                if order > len {
                    continue;
                }
                let samples: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 8).collect();
                let coeffs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 20).collect();
                let qlevel = (st % 15) as u32;
                let mut a = samples.clone();
                let mut b = samples;
                flac_lpc_16_c(&mut a, &coeffs, order, qlevel, len);
                lpc16_scalar(&mut b, &coeffs, order, qlevel);
                assert_eq!(a, b, "order {order} len {len} qlevel {qlevel}");
            }
        }
    }

    #[test]
    fn lpc32_matches_i64_reference() {
        let mut st = 0x9E37_79B9u32;
        for order in [0usize, 1, 2, 4, 8, 12, 32] {
            let len = 65;
            let samples: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
            let coeffs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 16).collect();
            let qlevel = (st % 15) as u32;
            let mut a = samples.clone();
            flac_lpc_32_c(&mut a, &coeffs, order, qlevel, len);
            let mut b = samples;
            for i in order..len {
                let mut sum: i64 = 0;
                for j in 0..order {
                    sum += i64::from(coeffs[j]) * i64::from(b[i - order + j]);
                }
                b[i] = b[i].wrapping_add((sum >> qlevel) as i32);
            }
            assert_eq!(a, b, "order {order}");
        }
    }

    #[test]
    fn lpc33_matches_u64_reference() {
        let mut st = 0xDEAD_BEEFu32;
        let len = 40;
        let order = 6;
        let decoded: Vec<i64> = (0..len).map(|i| (i as i64 - 20) << 27).collect();
        let residual: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 3).collect();
        let coeffs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 18).collect();
        let qlevel = 9u32;
        let mut a = decoded.clone();
        flac_lpc_33_c(&mut a, &residual, &coeffs, order, qlevel, len);
        let mut b = decoded;
        for i in order..len {
            let mut sum: i64 = 0;
            for j in 0..order {
                sum = sum.wrapping_add(
                    (coeffs[j] as i64 as u64).wrapping_mul(b[i - order + j] as u64) as i64,
                );
            }
            b[i] = (residual[i] as i64 as u64).wrapping_add((sum >> qlevel) as u64) as i64;
        }
        assert_eq!(a, b);
    }

    #[test]
    fn wasted_and_decorrelate() {
        // wasted32 is an unsigned shift stored back.
        let mut d = [1i32, -2, 3, 0x4000_0001u32 as i32];
        flac_wasted_32_c(&mut d, 1, 4);
        assert_eq!(d, [2, -4, 6, 0x8000_0002u32 as i32]);

        let mut w = [0i64; 3];
        flac_wasted_33_c(&mut w, &[-1, 2, -3], 2, 3);
        assert_eq!(w, [-4, 8, -12]);

        // Planar stereo 16-bit independent.
        let dsp = FlacDspContext::new(FlacSampleFormat::S16P, 2);
        let input = vec![vec![1i32, -2, 3], vec![4, 5, -6]];
        let mut out = vec![vec![0u8; 3 * 2]; 2];
        (dsp.decorrelate[0])(&mut out, &input, 2, 3, 0);
        assert_eq!(out[0], [1i16.to_le_bytes(), (-2i16).to_le_bytes(), 3i16.to_le_bytes()].concat());
        assert_eq!(out[1], [4i16.to_le_bytes(), 5i16.to_le_bytes(), (-6i16).to_le_bytes()].concat());

        // Packed stereo 16-bit mid/side.
        let dsp = FlacDspContext::new(FlacSampleFormat::S16, 2);
        let input = vec![vec![10i32, -10], vec![3, 7]];
        let mut out = vec![vec![0u8; 4 * 2]];
        (dsp.decorrelate[3])(&mut out, &input, 2, 2, 0);
        // a = mid - (side >> 1): 10 - 1 = 9, -10 - 3 = -13
        // L = a + side: 12, -6 ; R = a: 9, -13
        let expect: Vec<i16> = vec![12, 9, -6, -13];
        let got: Vec<i16> = out[0]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, expect);
    }

    #[test]
    fn decorrelate_matches_scalar_reference_all_modes() {
        let mut st = 0x0BAD_F00Du32;
        for channels in [1usize, 2, 4] {
            // Modes 1..3 take two channels by construction upstream.
            let max_mode = if channels >= 2 { 4 } else { 1 };
            let len = 17;
            let input: Vec<Vec<i32>> =
                (0..channels).map(|_| (0..len).map(|_| lcg(&mut st)).collect()).collect();
            for mode in 0..max_mode {
                for fmt in [
                    FlacSampleFormat::S16,
                    FlacSampleFormat::S16P,
                    FlacSampleFormat::S32,
                    FlacSampleFormat::S32P,
                ] {
                    let planar = matches!(fmt, FlacSampleFormat::S16P | FlacSampleFormat::S32P);
                    let wide = matches!(fmt, FlacSampleFormat::S32 | FlacSampleFormat::S32P);
                    let shift = 3u32;
                    let planes = if planar { channels } else { 1 };
                    let sample_bytes = if wide { 4 } else { 2 };
                    let mut out = vec![vec![0u8; len * sample_bytes * (if planar { 1 } else { channels })]; planes];
                    let dsp = FlacDspContext::new(fmt, channels);
                    (dsp.decorrelate[mode])(&mut out, &input, channels, len, shift);
                    let get = |out: &[Vec<u8>], c: usize, i: usize| -> i32 {
                        let (plane, pos) = if planar { (c, i) } else { (0, i * channels + c) };
                        if wide {
                            let o = pos * 4;
                            i32::from_le_bytes([out[plane][o], out[plane][o + 1], out[plane][o + 2], out[plane][o + 3]])
                        } else {
                            let o = pos * 2;
                            i32::from(i16::from_le_bytes([out[plane][o], out[plane][o + 1]]))
                        }
                    };
                    for i in 0..len {
                        let expect: Vec<i32> = match mode {
                            0 => (0..channels)
                                .map(|c| (input[c][i] as u32).wrapping_shl(shift) as i32)
                                .collect(),
                            1 => {
                                let a = input[0][i] as u32;
                                let b = input[1][i] as u32;
                                vec![a.wrapping_shl(shift) as i32, a.wrapping_sub(b).wrapping_shl(shift) as i32]
                            }
                            2 => {
                                let a = input[0][i] as u32;
                                let b = input[1][i] as u32;
                                vec![a.wrapping_add(b).wrapping_shl(shift) as i32, b.wrapping_shl(shift) as i32]
                            }
                            _ => {
                                let mut a = input[0][i] as u32;
                                let b = input[1][i];
                                a = a.wrapping_sub((b >> 1) as u32);
                                vec![a.wrapping_add(b as u32).wrapping_shl(shift) as i32, a.wrapping_shl(shift) as i32]
                            }
                        };
                        for (c, e) in expect.iter().enumerate() {
                            let got = get(&out, c, i);
                            let want = if wide { *e } else { i32::from(*e as i16) };
                            assert_eq!(got, want, "mode {mode} ch {channels} fmt {fmt:?} c {c} i {i}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dsp_never_panics_on_short_buffers() {
        let mut st = 0x5EED_1234u32;
        for len in [0usize, 1, 2, 3, 5, 32, 33] {
            let samples: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
            let coeffs: Vec<i32> = (0..2).map(|_| lcg(&mut st)).collect();
            for order in [0usize, 1, 2, 3, 8, 40] {
                for qlevel in [0u32, 15, 31, 32, 63] {
                    let mut d = samples.clone();
                    flac_lpc_16_c(&mut d, &coeffs, order, qlevel, len);
                    let mut d = samples.clone();
                    flac_lpc_32_c(&mut d, &coeffs, order, qlevel, len);
                    let mut d64: Vec<i64> = samples.iter().map(|&x| i64::from(x)).collect();
                    flac_lpc_33_c(&mut d64, &samples, &coeffs, order, qlevel, len);
                    flac_wasted_32_c(&mut d, 31, len);
                    flac_wasted_33_c(&mut d64, &samples, 31, len);
                }
            }
            // Decorrelate with empty/undersized output planes must not panic.
            for fmt in [FlacSampleFormat::S16, FlacSampleFormat::S16P, FlacSampleFormat::S32, FlacSampleFormat::S32P] {
                let dsp = FlacDspContext::new(fmt, 2);
                let input = vec![samples.clone(), samples.clone()];
                let mut out = vec![Vec::new(); 2];
                for mode in 0..4 {
                    (dsp.decorrelate[mode])(&mut out, &input, 2, len, 0);
                }
            }
            // Order > len is tolerated by the guards.
            let mut d = samples.clone();
            flac_lpc_16_c(&mut d, &coeffs, len + 5, 3, len);
            flac_lpc_32_c(&mut d, &coeffs, len + 5, 3, len);
        }
    }

    #[test]
    fn lpc16_sufficiency() {
        // bps <= 16 && bps + coeff_prec + av_log2(pred_order) <= 32
        assert!(flac_lpc16_sufficient(16, 12, 4)); // 16+12+2 = 30
        assert!(!flac_lpc16_sufficient(16, 15, 8)); // 16+15+3 = 34
        assert!(!flac_lpc16_sufficient(17, 12, 4)); // bps > 16
        assert!(flac_lpc16_sufficient(12, 12, 4)); // 12+12+2 = 26
        assert!(flac_lpc16_sufficient(12, 12, 32)); // 12+12+5 = 29
        assert!(!flac_lpc16_sufficient(16, 15, 32)); // 16+15+5 = 36
    }
}
