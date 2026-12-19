//! Various filters for CELP-based codecs - literal port of
//! `libavcodec/celp_filters.c`.
//!
//! As in the C code, the `*_filterf` functions read history samples before
//! the output pointer (`out[n - i]`), so the Rust ports take the whole buffer
//! plus the start offset of the logical output pointer.

use rustmpeg_util::av_clip_int16;

#[inline]
fn at(buf: &[f32], idx: isize) -> f32 {
    if idx < 0 {
        return 0.0;
    }
    buf.get(idx as usize).copied().unwrap_or(0.0)
}

#[inline]
fn at_i16(buf: &[i16], idx: isize) -> i16 {
    if idx < 0 {
        return 0;
    }
    buf.get(idx as usize).copied().unwrap_or(0)
}

/// `ff_celp_convolve_circ`.
pub fn ff_celp_convolve_circ(fc_out: &mut [i16], fc_in: &[i16], filter: &[i16], len: usize) {
    for v in fc_out[..len].iter_mut() {
        *v = 0;
    }
    for i in 0..len {
        if fc_in[i] != 0 {
            for (k, o) in fc_out.iter_mut().take(i).enumerate() {
                *o = o.wrapping_add((fc_in[i] as i32 * filter[len + k - i] as i32 >> 15) as i16);
            }
            for k in i..len {
                fc_out[k] = fc_out[k]
                    .wrapping_add((fc_in[i] as i32 * filter[k - i] as i32 >> 15) as i16);
            }
        }
    }
}

/// `ff_celp_circ_addf`.
pub fn ff_celp_circ_addf(
    out: &mut [f32],
    input: &[f32],
    lagged: &[f32],
    lag: usize,
    fac: f32,
    n: usize,
) {
    let mut k = 0;
    while k < lag {
        out[k] = input[k] + fac * at(lagged, (n + k) as isize - lag as isize);
        k += 1;
    }
    while k < n {
        out[k] = input[k] + fac * at(lagged, k as isize - lag as isize);
        k += 1;
    }
}

/// `ff_celp_lp_synthesis_filter` (fixed point).
#[allow(clippy::too_many_arguments)]
pub fn ff_celp_lp_synthesis_filter(
    out: &mut [i16],
    out_start: usize,
    filter_coeffs: &[i16],
    input: &[i16],
    buffer_length: usize,
    filter_length: usize,
    stop_on_overflow: bool,
    shift: i32,
    rounder: i32,
) -> i32 {
    for n in 0..buffer_length {
        let mut sum = rounder;
        for i in 1..=filter_length {
            sum = sum.wrapping_sub(
                (filter_coeffs[i - 1] as i32)
                    .wrapping_mul(at_i16(out, out_start as isize + n as isize - i as isize)
                        as i32),
            );
        }
        let sum1 = ((sum >> 12) + input[n] as i32) >> shift;
        let sum = i32::from(av_clip_int16(sum1));
        if stop_on_overflow && sum != sum1 {
            return 1;
        }
        if let Some(o) = out.get_mut(out_start + n) {
            *o = sum as i16;
        }
    }
    0
}

/// `ff_celp_lp_synthesis_filterf`.
///
/// `buf[out_start + n]` is written; `buf[out_start + n - i]` is the history.
/// The 4-at-a-time unrolled loop is ported literally (its float operation
/// order differs from the naive loop and is what the oracle emits).
pub fn ff_celp_lp_synthesis_filterf(
    buf: &mut [f32],
    out_start: usize,
    filter_coeffs: &[f32],
    input: &[f32],
    buffer_length: usize,
    filter_length: usize,
) {
    debug_assert!(filter_length & 1 == 0 && filter_length >= 4);

    let a = filter_coeffs[0];
    let mut b = filter_coeffs[1];
    let mut c = filter_coeffs[2];
    b -= filter_coeffs[0] * filter_coeffs[0];
    c -= filter_coeffs[1] * filter_coeffs[0];
    c -= filter_coeffs[0] * b;

    let rd = |buf: &[f32], idx: isize| at(buf, out_start as isize + idx);

    let mut old_out0 = rd(buf, -4);
    let mut old_out1 = rd(buf, -3);
    let mut old_out2 = rd(buf, -2);
    let mut old_out3 = rd(buf, -1);

    let mut n = 0usize;
    while n + 4 <= buffer_length {
        let mut out0 = input[n];
        let mut out1 = input[n + 1];
        let mut out2 = input[n + 2];
        let mut out3 = input[n + 3];

        out0 -= filter_coeffs[2] * old_out1;
        out1 -= filter_coeffs[2] * old_out2;
        out2 -= filter_coeffs[2] * old_out3;

        out0 -= filter_coeffs[1] * old_out2;
        out1 -= filter_coeffs[1] * old_out3;

        out0 -= filter_coeffs[0] * old_out3;

        let mut val = filter_coeffs[3];

        out0 -= val * old_out0;
        out1 -= val * old_out1;
        out2 -= val * old_out2;
        out3 -= val * old_out3;

        let mut i = 5;
        while i < filter_length {
            old_out3 = rd(buf, n as isize - i as isize);
            val = filter_coeffs[i - 1];

            out0 -= val * old_out3;
            out1 -= val * old_out0;
            out2 -= val * old_out1;
            out3 -= val * old_out2;

            old_out2 = rd(buf, n as isize - i as isize - 1);

            val = filter_coeffs[i];

            out0 -= val * old_out2;
            out1 -= val * old_out3;
            out2 -= val * old_out0;
            out3 -= val * old_out1;

            std::mem::swap(&mut old_out0, &mut old_out2);
            old_out1 = old_out3;
            i += 2;
        }

        let tmp0 = out0;
        let tmp1 = out1;
        let tmp2 = out2;

        out3 -= a * tmp2;
        out2 -= a * tmp1;
        out1 -= a * tmp0;

        out3 -= b * tmp1;
        out2 -= b * tmp0;

        out3 -= c * tmp0;

        let base = out_start + n;
        buf[base] = out0;
        buf[base + 1] = out1;
        buf[base + 2] = out2;
        buf[base + 3] = out3;

        old_out0 = out0;
        old_out1 = out1;
        old_out2 = out2;
        old_out3 = out3;

        n += 4;
    }

    // C: out -= n; in -= n; for (; n < buffer_length; n++) ...
    for m in n..buffer_length {
        let mut v = input[m];
        for i in 1..=filter_length {
            v -= filter_coeffs[i - 1] * rd(buf, m as isize - i as isize);
        }
        buf[out_start + m] = v;
    }
}

/// `ff_celp_lp_zero_synthesis_filterf`.
///
/// `out[n]` accumulates `filter_coeffs[i-1] * input[in_start + n-i]`, so
/// `input` must carry `filter_length` history samples before `in_start`
/// (C pointer semantics).
pub fn ff_celp_lp_zero_synthesis_filterf(
    out: &mut [f32],
    filter_coeffs: &[f32],
    input: &[f32],
    in_start: usize,
    buffer_length: usize,
    filter_length: usize,
) {
    for n in 0..buffer_length {
        out[n] = at(input, in_start as isize + n as isize);
        for i in 1..=filter_length {
            out[n] += filter_coeffs[i - 1] * at(input, in_start as isize + n as isize - i as isize);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrolled_lp_synthesis_matches_naive_recurrence() {
        // The unrolled loop is algebraically equivalent to the naive
        // recurrence; compare on a case where the naive float order is close.
        let coeffs = [0.5f32, -0.25, 0.125, 0.0625, -0.03125, 0.015625];
        let input: Vec<f32> = (0..16).map(|i| ((i as f32) - 7.0) * 0.1).collect();
        let mut buf = vec![0f32; 8 + 16];
        ff_celp_lp_synthesis_filterf(&mut buf, 8, &coeffs, &input, 16, 6);

        let mut want = vec![0f32; 8 + 16];
        for n in 0..16 {
            let mut v = input[n];
            for i in 1..=6 {
                v -= coeffs[i - 1] * want[8 + n - i];
            }
            want[8 + n] = v;
        }
        for i in 0..16 {
            assert!((buf[8 + i] - want[8 + i]).abs() <= 1e-6, "at {i}");
        }
    }

    #[test]
    fn zero_synthesis_uses_input_history() {
        let coeffs = [0.5f32, -0.25];
        // Two history samples, then the four processed samples.
        let input = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let mut out = [0f32; 4];
        ff_celp_lp_zero_synthesis_filterf(&mut out, &coeffs, &input, 2, 4, 2);
        // out[0] = input[2] + 0.5*input[1] - 0.25*input[0]
        assert_eq!(out[0], 0.3 + 0.5 * 0.2 - 0.25 * 0.1);
        assert_eq!(out[3], 0.6 + 0.5 * 0.5 - 0.25 * 0.4);
    }
}
