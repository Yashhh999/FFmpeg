//! Various filters for ACELP-based codecs - literal port of
//! `libavcodec/acelp_filters.c`.
//!
//! The C functions take raw pointers and rely on negative indexing into the
//! input (`in[n - i]`); the Rust signatures keep that access pattern by
//! taking the whole buffer plus the start offset of the logical `in`/`out`
//! pointers, so in-place operation (where `out` aliases `in + pitch`) behaves
//! exactly like the C code.

use rustmpeg_util::av_clip_int16;

/// `ff_acelp_interp_filter` (Q15, (0.15) fixed point).
pub const FF_ACELP_INTERP_FILTER: [i16; 61] = [
    29443, 28346, 25207, 20449, 14701, 8693, 3143, -1352, -4402, -5865, -5850, -4673, -2783, -672,
    1211, 2536, 3130, 2991, 2259, 1170, 0, -1001, -1652, -1868, -1666, -1147, -464, 218, 756, 1060,
    1099, 904, 550, 135, -245, -514, -634, -602, -451, -231, 0, 191, 308, 340, 296, 198, 78, -36,
    -120, -163, -165, -132, -79, -19, 34, 73, 91, 89, 70, 38, 0,
];

/// Read `in[n + off]` with the C pointer's negative indexing allowed
/// (`in` is the base pointer at index 0 of the logical buffer).
#[inline]
fn at<T: Copy + Default>(buf: &[T], idx: isize) -> T {
    if idx < 0 {
        return T::default();
    }
    buf.get(idx as usize).copied().unwrap_or_default()
}

/// `ff_acelp_interpolate` (fixed point): `out[n]` from `in[n +/- i]`.
///
/// `in_start` is the index in `input` that corresponds to C's `in[0]`;
/// entries before it are the filter history.
#[allow(clippy::too_many_arguments)]
pub fn ff_acelp_interpolate(
    out: &mut [i16],
    input: &[i16],
    in_start: usize,
    filter_coeffs: &[i16],
    precision: usize,
    frac_pos: usize,
    filter_length: usize,
    length: usize,
) {
    debug_assert!(frac_pos < precision);
    for n in 0..length {
        let mut idx = 0usize;
        let mut v: i32 = 0x4000;
        let mut i = 0usize;
        while i < filter_length {
            // v += R(n-i)*filter(t+6i); v += R(n+i+1)*filter(6-t+6i)
            v = v.wrapping_add(
                at(input, in_start as isize + n as isize + i as isize) as i32
                    * filter_coeffs[idx + frac_pos] as i32,
            );
            idx += precision;
            i += 1;
            v = v.wrapping_add(
                at(input, in_start as isize + n as isize - i as isize) as i32
                    * filter_coeffs[idx - frac_pos] as i32,
            );
        }
        // C logs a warning when rounding would overflow; the value written is
        // the plain arithmetic shift either way.
        out[n] = (v >> 15) as i16;
    }
}

/// `ff_acelp_interpolatef` (float) with C pointer semantics:
/// `buf[out_start + n]` is written while `buf[in_start + n +/- i]` is read,
/// so `in_start` may be negative or overlap the output (in-place use).
#[allow(clippy::too_many_arguments)]
pub fn ff_acelp_interpolatef(
    buf: &mut [f32],
    out_start: usize,
    in_start: isize,
    filter_coeffs: &[f32],
    precision: usize,
    frac_pos: usize,
    filter_length: usize,
    length: usize,
) {
    for n in 0..length {
        let mut idx = 0usize;
        let mut v = 0.0f32;
        let mut i = 0usize;
        while i < filter_length {
            v += at(buf, in_start + n as isize + i as isize) * filter_coeffs[idx + frac_pos];
            idx += precision;
            i += 1;
            v += at(buf, in_start + n as isize - i as isize) * filter_coeffs[idx - frac_pos];
        }
        buf[out_start + n] = v;
    }
}

/// `ff_acelp_high_pass_filter`: `input` must carry two history samples
/// before the first processed sample (`in[-1]`, `in[-2]`).
pub fn ff_acelp_high_pass_filter(
    out: &mut [i16],
    hpf_f: &mut [i32; 2],
    input: &[i16],
    length: usize,
) {
    for i in 0..length {
        let mut tmp = (i64::from(hpf_f[0]) * 15836) >> 13;
        tmp += (i64::from(hpf_f[1]) * -7667) >> 13;
        tmp += 7699
            * (input[i + 2] as i64 - 2 * input[i + 1] as i64 + input[i] as i64);
        let tmp = tmp as i32;
        out[i] = av_clip_int16(tmp.wrapping_add(0x800) >> 12);
        hpf_f[1] = hpf_f[0];
        hpf_f[0] = tmp;
    }
}

/// `ff_acelp_apply_order_2_transfer_function`.
pub fn ff_acelp_apply_order_2_transfer_function(
    out: &mut [f32],
    input: &[f32],
    zero_coeffs: &[f32; 2],
    pole_coeffs: &[f32; 2],
    gain: f32,
    mem: &mut [f32; 2],
    n: usize,
) {
    for i in 0..n {
        let tmp = gain * input[i] - pole_coeffs[0] * mem[0] - pole_coeffs[1] * mem[1];
        out[i] = tmp + zero_coeffs[0] * mem[0] + zero_coeffs[1] * mem[1];
        mem[1] = mem[0];
        mem[0] = tmp;
    }
}

/// `ff_tilt_compensation`.
pub fn ff_tilt_compensation(mem: &mut f32, tilt: f32, samples: &mut [f32], size: usize) {
    let new_tilt_mem = samples[size - 1];
    for i in (1..size).rev() {
        samples[i] -= tilt * samples[i - 1];
    }
    samples[0] -= tilt * *mem;
    *mem = new_tilt_mem;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolatef_matches_naive_when_not_aliased() {
        let input: Vec<f32> = (0..56).map(|i| i as f32 * 0.25).collect();
        let coeffs: Vec<f32> = (0..17 * 9).map(|i| (i as f32 % 7.0) - 3.0).collect();
        // in pointer at index 16, out pointer at index 40: no overlap.
        let mut buf = input.clone();
        ff_acelp_interpolatef(&mut buf, 40, 16, &coeffs, 17, 5, 9, 16);
        let out = &buf[40..56];

        for n in 0..16 {
            let mut idx = 0;
            let mut v = 0.0f32;
            let mut i = 0;
            while i < 9 {
                v += input[16 + n + i] * coeffs[idx + 5];
                idx += 17;
                i += 1;
                v += input[16 + n - i] * coeffs[idx - 5];
            }
            assert_eq!(out[n], v);
        }
    }

    #[test]
    fn order2_transfer_function_is_stable_and_literal() {
        let input: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.5).collect();
        let zero = [-1.99997f32, 1.0];
        let pole = [-1.9330735188f32, 0.93589198496];
        let gain = 0.93980580475f32;
        let mut out = vec![0f32; 16];
        let mut mem = [0f32; 2];
        ff_acelp_apply_order_2_transfer_function(
            &mut out,
            &input,
            &zero,
            &pole,
            gain,
            &mut mem,
            16,
        );
        // Literal reference loop.
        let mut want = vec![0f32; 16];
        let mut m = [0f32; 2];
        for i in 0..16 {
            let tmp = gain * input[i] - pole[0] * m[0] - pole[1] * m[1];
            want[i] = tmp + zero[0] * m[0] + zero[1] * m[1];
            m[1] = m[0];
            m[0] = tmp;
        }
        assert_eq!(out, want);
        assert_eq!(mem, m);
    }

    #[test]
    fn tilt_compensation_is_literal() {
        let mut samples = [1.0f32, 2.0, 3.0, 4.0];
        let mut mem = 0.5f32;
        ff_tilt_compensation(&mut mem, 0.25, &mut samples, 4);
        assert_eq!(samples[3], 4.0 - 0.25 * 3.0);
        assert_eq!(samples[2], 3.0 - 0.25 * 2.0);
        assert_eq!(samples[1], 2.0 - 0.25 * 1.0);
        assert_eq!(samples[0], 1.0 - 0.25 * 0.5);
        assert_eq!(mem, 4.0);
    }
}
