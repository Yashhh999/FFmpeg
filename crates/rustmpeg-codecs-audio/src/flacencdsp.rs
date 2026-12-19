//! FLAC encoder DSP - literal port of `libavcodec/flacencdsp.c` and
//! `libavcodec/flacdsp_lpc_template.c`.
//!
//! The template is instantiated twice by the C file (`SAMPLE_SIZE` 16 and
//! 32) producing `flac_lpc_encode_c_16` / `flac_lpc_encode_c_32`, installed
//! into [`FlacEncDspContext`] by [`FlacEncDspContext::new`] exactly like
//! `ff_flacencdsp_init`.
//!
//! Arithmetic notes:
//! * `MUL(a, b)` is `(a) * (b)` for 16-bit and `MUL64(a, b)` for 32-bit;
//!   the 16-bit product is `int` (wrapping on overflow in practice), the
//!   32-bit one is `int64_t`.
//! * `CLIP(x)` is the identity for 16-bit and `av_clipl_int32(x)` for
//!   32-bit (saturating cast).
//! * The unrolled loop writes `res[i + 1]` unconditionally in C; with an odd
//!   `len - order` that is one past the end of the residual array (never
//!   read afterwards). The Rust port guards the write, which is the only
//!   observable difference and only for that discarded element.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_arguments
)]

/// `void (*lpc_encode)(int32_t *res, const int32_t *smp, int len, int order,
///                     const int32_t coefs[32], int shift)`.
pub type LpcEncodeFn = fn(
    res: &mut [i32],
    smp: &[i32],
    len: usize,
    order: usize,
    coefs: &[i32],
    shift: u32,
);

/// `FLACEncDSPContext`.
#[derive(Clone, Copy)]
pub struct FlacEncDspContext {
    pub lpc16_encode: LpcEncodeFn,
    pub lpc32_encode: LpcEncodeFn,
}

impl std::fmt::Debug for FlacEncDspContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlacEncDspContext").finish_non_exhaustive()
    }
}

/// `av_clipl_int32(a)` (`libavutil/common.h`): saturating i64 -> i32.
#[inline]
fn av_clipl_int32(a: i64) -> i32 {
    if a > i64::from(i32::MAX) {
        i32::MAX
    } else if a < i64::from(i32::MIN) {
        i32::MIN
    } else {
        a as i32
    }
}

/// `flacdsp_lpc_template.c` for one `SAMPLE_SIZE`.
macro_rules! flac_lpc_encode_template {
    ($name:ident, $sum:ty, $mul:expr, $clip:expr) => {
        /// `flac_lpc_encode_c`: fill the warm-up samples, then the unrolled
        /// two-samples-per-iteration predictor.
        pub fn $name(
            res: &mut [i32],
            smp: &[i32],
            len: usize,
            order: usize,
            coefs: &[i32],
            shift: u32,
        ) {
            let len = len.min(res.len()).min(smp.len());
            for i in 0..order.min(len) {
                res[i] = smp[i];
            }
            let mul = $mul;
            let clip = $clip;
            let mut i = order;
            while i < len {
                let mut s = smp[i - order];
                let mut p0: $sum = 0;
                let mut p1: $sum = 0;
                // LPC1(x) expanded from x = order down to 1 (the C fallthrough
                // switch order): accumulate p0 with the running sample, advance
                // the sample, accumulate p1.
                for j in (0..order).rev() {
                    let c = coefs.get(j).copied().unwrap_or(0);
                    p0 = p0.wrapping_add(mul(c, s));
                    s = smp[i - j];
                    p1 = p1.wrapping_add(mul(c, s));
                }
                res[i] = smp[i].wrapping_sub(clip(p0.wrapping_shr(shift)));
                if i + 1 < len {
                    res[i + 1] = smp[i + 1].wrapping_sub(clip(p1.wrapping_shr(shift)));
                }
                i += 2;
            }
        }
    };
}

// SAMPLE_SIZE 16: sum_type int32_t, MUL(a,b) = a*b, CLIP(x) = x.
flac_lpc_encode_template!(
    flac_lpc_encode_c_16,
    i32,
    |a: i32, b: i32| a.wrapping_mul(b),
    |x: i32| x
);

// SAMPLE_SIZE 32: sum_type int64_t, MUL(a,b) = MUL64(a,b), CLIP = av_clipl_int32.
flac_lpc_encode_template!(
    flac_lpc_encode_c_32,
    i64,
    |a: i32, b: i32| i64::from(a).wrapping_mul(i64::from(b)),
    av_clipl_int32
);

impl FlacEncDspContext {
    /// `ff_flacencdsp_init(c)` (C-only SIMD initialisers omitted).
    #[must_use]
    pub fn new() -> Self {
        Self {
            lpc16_encode: flac_lpc_encode_c_16,
            lpc32_encode: flac_lpc_encode_c_32,
        }
    }
}

impl Default for FlacEncDspContext {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u32) -> i32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state as i32
    }

    /// Direct transcription of the de-obfuscation comment:
    ///   for i in order..len: res[i] = smp[i] - (sum c[j]*smp[i-1-j] >> shift)
    fn reference(res: &mut [i32], smp: &[i32], len: usize, order: usize, coefs: &[i32], shift: u32, wide: bool) {
        for i in 0..order.min(len) {
            res[i] = smp[i];
        }
        for i in order..len {
            if wide {
                let mut p: i64 = 0;
                for j in 0..order {
                    p = p.wrapping_add(i64::from(coefs[j]).wrapping_mul(i64::from(smp[i - 1 - j])));
                }
                res[i] = smp[i].wrapping_sub(av_clipl_int32(p >> shift));
            } else {
                let mut p: i32 = 0;
                for j in 0..order {
                    p = p.wrapping_add(coefs[j].wrapping_mul(smp[i - 1 - j]));
                }
                res[i] = smp[i].wrapping_sub(p >> shift);
            }
        }
    }

    #[test]
    fn lpc16_matches_reference_all_orders() {
        let mut st = 0x2468_ACE0u32;
        for order in 1..=32usize {
            for len in [order, order + 1, order + 2, 33, 64, 65] {
                let smp: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 8).collect();
                let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 24).collect();
                let shift = (st % 15) as u32;
                let mut a = vec![0i32; len];
                let mut b = vec![0i32; len];
                flac_lpc_encode_c_16(&mut a, &smp, len, order, &coefs, shift);
                reference(&mut b, &smp, len, order, &coefs, shift, false);
                assert_eq!(a[..len], b[..len], "order {order} len {len}");
            }
        }
    }

    #[test]
    fn lpc32_matches_reference_all_orders() {
        let mut st = 0x1357_9BDFu32;
        for order in 1..=32usize {
            for len in [order, order + 1, 47, 64] {
                let smp: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
                let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 20).collect();
                let shift = (st % 15) as u32;
                let mut a = vec![0i32; len];
                let mut b = vec![0i32; len];
                flac_lpc_encode_c_32(&mut a, &smp, len, order, &coefs, shift);
                reference(&mut b, &smp, len, order, &coefs, shift, true);
                assert_eq!(a[..len], b[..len], "order {order} len {len}");
            }
        }
    }

    #[test]
    fn fixed_predictor_residuals_match_coefficients() {
        // FLAC fixed predictors are LPC with shift 0 and the binomial
        // coefficients in descending order.
        const FIXED: [&[i32]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
        let mut st = 0xFEED_C0DEu32;
        let len = 37;
        let smp: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 12).collect();
        for order in 0..=4usize {
            let mut res = vec![0i32; len];
            flac_lpc_encode_c_16(&mut res, &smp, len, order, FIXED[order], 0);
            for i in order..len {
                let mut p: i32 = 0;
                for (j, &c) in FIXED[order].iter().enumerate() {
                    p = p.wrapping_add(c.wrapping_mul(smp[i - 1 - j]));
                }
                assert_eq!(res[i], smp[i].wrapping_sub(p), "order {order} i {i}");
            }
        }
    }

    #[test]
    fn enc_dsp_never_panics() {
        let mut st = 0x7777_1111u32;
        for len in [0usize, 1, 2, 3] {
            let smp: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
            let coefs: Vec<i32> = vec![1, -2, 3];
            for order in [0usize, 1, 2, 3, 10] {
                for shift in [0u32, 15, 31, 32, 40] {
                    let mut res = vec![0i32; len];
                    flac_lpc_encode_c_16(&mut res, &smp, len, order, &coefs, shift);
                    flac_lpc_encode_c_32(&mut res, &smp, len, order, &coefs, shift);
                    // Mismatched buffer lengths are clamped, not indexed.
                    flac_lpc_encode_c_16(&mut res[..0], &smp, len, order, &coefs, shift);
                }
            }
        }
    }
}
