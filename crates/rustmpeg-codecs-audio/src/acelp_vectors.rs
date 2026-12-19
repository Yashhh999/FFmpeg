//! Adaptive and fixed codebook vector operations for ACELP-based codecs -
//! literal port of `libavcodec/acelp_vectors.c`.

use crate::celp_math::ff_scalarproduct_float_c;
use rustmpeg_util::av_clip_int16;

/// `AMRFixed` (`acelp_vectors.h`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AmrFixed {
    pub n: i32,
    pub x: [i32; 10],
    pub y: [f32; 10],
    pub no_repeat_mask: i32,
    pub pitch_lag: i32,
    pub pitch_fac: f32,
}

/// `ff_fc_2pulses_9bits_track1_gray[16]`.
pub const FF_FC_2PULSES_9BITS_TRACK1_GRAY: [u8; 16] = [
    1, 3, 8, 6, 18, 16, 11, 13, 38, 36, 31, 33, 21, 23, 28, 26,
];

/// `ff_fc_2pulses_9bits_track2_gray[32]`.
pub const FF_FC_2PULSES_9BITS_TRACK2_GRAY: [u8; 32] = [
    0, 2, 5, 4, 12, 10, 7, 9, 25, 24, 20, 22, 14, 15, 19, 17, 36, 31, 21, 26, 1, 6, 16, 11, 27, 29,
    32, 30, 39, 37, 34, 35,
];

/// `ff_fc_4pulses_8bits_tracks_13[16]`.
pub const FF_FC_4PULSES_8BITS_TRACKS_13: [u8; 16] =
    [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75];

/// `ff_fc_4pulses_8bits_track_4[32]`.
pub const FF_FC_4PULSES_8BITS_TRACK_4: [u8; 32] = [
    3, 4, 8, 9, 13, 14, 18, 19, 23, 24, 28, 29, 33, 34, 38, 39, 43, 44, 48, 49, 53, 54, 58, 59, 63,
    64, 68, 69, 73, 74, 78, 79,
];

/// `ff_pow_0_7[10]`.
pub const FF_POW_0_7: [f32; 10] = [
    0.700000, 0.490000, 0.343000, 0.240100, 0.168070, 0.117649, 0.082354, 0.057648, 0.040354,
    0.028248,
];

/// `ff_pow_0_75[10]`.
pub const FF_POW_0_75: [f32; 10] = [
    0.750000, 0.562500, 0.421875, 0.316406, 0.237305, 0.177979, 0.133484, 0.100113, 0.075085,
    0.056314,
];

/// `ff_pow_0_55[10]`.
pub const FF_POW_0_55: [f32; 10] = [
    0.550000, 0.302500, 0.166375, 0.091506, 0.050328, 0.027681, 0.015224, 0.008373, 0.004605,
    0.002533,
];

/// `ff_b60_sinc[61]`.
pub const FF_B60_SINC: [f32; 61] = [
    0.898529, 0.865051, 0.769257, 0.624054, 0.448639, 0.265289, 0.0959167, -0.0412598, -0.134338,
    -0.178986, -0.178528, -0.142609, -0.0849304, -0.0205078, 0.0369568, 0.0773926, 0.0955200,
    0.0912781, 0.0689392, 0.0357056, 0.0, -0.0305481, -0.0504150, -0.0570068, -0.0508423,
    -0.0350037, -0.0141602, 0.00665283, 0.0230713, 0.0323486, 0.0335388, 0.0275879, 0.0167847,
    0.00411987, -0.00747681, -0.0156860, -0.0193481, -0.0183716, -0.0137634, -0.00704956, 0.0,
    0.00582886, 0.00939941, 0.0103760, 0.00903320, 0.00604248, 0.00238037, -0.00109863, -0.00366211,
    -0.00497437, -0.00503540, -0.00402832, -0.00241089, -0.000579834, 0.00103760, 0.00222778,
    0.00277710, 0.00271606, 0.00213623, 0.00115967, 0.0,
];

/// `ff_acelp_fc_pulse_per_track`.
pub fn ff_acelp_fc_pulse_per_track(
    fc_v: &mut [i16],
    tab1: &[u8],
    tab2: &[u8],
    mut pulse_indexes: i32,
    mut pulse_signs: i32,
    pulse_count: i32,
    bits: i32,
) {
    let mask = (1i32 << bits) - 1;
    for i in 0..pulse_count {
        let idx = (pulse_indexes & mask) as usize;
        let v = if pulse_signs & 1 != 0 { 8191i16 } else { -8192 };
        let p = i as usize + tab1[idx] as usize;
        if let Some(s) = fc_v.get_mut(p) {
            *s = s.wrapping_add(v);
        }
        pulse_indexes >>= bits;
        pulse_signs >>= 1;
    }
    let p = tab2[pulse_indexes as usize] as usize;
    let v = if pulse_signs & 1 != 0 { 8191i16 } else { -8192 };
    if let Some(s) = fc_v.get_mut(p) {
        *s = s.wrapping_add(v);
    }
}

/// `ff_decode_10_pulses_35bits`.
pub fn ff_decode_10_pulses_35bits(
    fixed_index: &[i16],
    fixed_sparse: &mut AmrFixed,
    gray_decode: &[u8],
    half_pulse_count: usize,
    bits: i32,
) {
    let mask = (1i32 << bits) - 1;
    fixed_sparse.no_repeat_mask = 0;
    fixed_sparse.n = 2 * half_pulse_count as i32;
    for i in 0..half_pulse_count {
        let pos1 = gray_decode[(fixed_index[2 * i + 1] as i32 & mask) as usize] as i32
            + i as i32;
        let pos2 =
            gray_decode[(fixed_index[2 * i] as i32 & mask) as usize] as i32 + i as i32;
        let sign = if fixed_index[2 * i + 1] as i32 & (1 << bits) != 0 {
            -1.0f32
        } else {
            1.0
        };
        fixed_sparse.x[2 * i + 1] = pos1;
        fixed_sparse.x[2 * i] = pos2;
        fixed_sparse.y[2 * i + 1] = sign;
        fixed_sparse.y[2 * i] = if pos2 < pos1 { -sign } else { sign };
    }
}

/// `ff_acelp_weighted_vector_sum` (fixed point).
pub fn ff_acelp_weighted_vector_sum(
    out: &mut [i16],
    in_a: &[i16],
    in_b: &[i16],
    weight_coeff_a: i16,
    weight_coeff_b: i16,
    rounder: i16,
    shift: i32,
    length: usize,
) {
    for i in 0..length {
        out[i] = av_clip_int16(
            (i32::from(in_a[i]) * i32::from(weight_coeff_a)
                + i32::from(in_b[i]) * i32::from(weight_coeff_b)
                + i32::from(rounder))
                >> shift,
        );
    }
}

/// `ff_weighted_vector_sumf`.
pub fn ff_weighted_vector_sumf(
    out: &mut [f32],
    in_a: &[f32],
    in_b: &[f32],
    weight_coeff_a: f32,
    weight_coeff_b: f32,
    length: usize,
) {
    for i in 0..length {
        out[i] = weight_coeff_a * in_a[i] + weight_coeff_b * in_b[i];
    }
}

/// `ff_adaptive_gain_control`.
pub fn ff_adaptive_gain_control(
    out: &mut [f32],
    input: &[f32],
    speech_energ: f32,
    size: usize,
    alpha: f32,
    gain_mem: &mut f32,
) {
    let postfilter_energ = ff_scalarproduct_float_c(&input[..size], &input[..size]);
    let mut gain_scale_factor = 1.0f32;
    let mut mem = *gain_mem;

    if postfilter_energ != 0.0 {
        gain_scale_factor = (speech_energ / postfilter_energ).sqrt();
    }
    gain_scale_factor *= 1.0 - alpha;

    for i in 0..size {
        mem = alpha * mem + gain_scale_factor;
        out[i] = input[i] * mem;
    }
    *gain_mem = mem;
}

/// `ff_scale_vector_to_given_sum_of_squares`.
pub fn ff_scale_vector_to_given_sum_of_squares(
    out: &mut [f32],
    input: &[f32],
    sum_of_squares: f32,
    n: usize,
) {
    let mut scalefactor = ff_scalarproduct_float_c(&input[..n], &input[..n]);
    if scalefactor != 0.0 {
        scalefactor = (sum_of_squares / scalefactor).sqrt();
    }
    for i in 0..n {
        out[i] = input[i] * scalefactor;
    }
}

/// `ff_set_fixed_vector`.
///
/// The C code asserts `x < size`; to keep arbitrary bitstreams panic-free the
/// Rust port skips writes outside the output buffer instead.
pub fn ff_set_fixed_vector(out: &mut [f32], input: &AmrFixed, scale: f32, size: usize) {
    for i in 0..input.n as usize {
        let mut x = input.x[i];
        let repeats = (input.no_repeat_mask >> i) & 1 == 0;
        let mut y = input.y[i] * scale;
        if input.pitch_lag > 0 {
            loop {
                if let Some(s) = out.get_mut(x.max(0) as usize) {
                    *s += y;
                }
                y *= input.pitch_fac;
                x += input.pitch_lag;
                if !(x < size as i32 && repeats) {
                    break;
                }
            }
        }
    }
}

/// `ff_clear_fixed_vector`.
pub fn ff_clear_fixed_vector(out: &mut [f32], input: &AmrFixed, size: usize) {
    for i in 0..input.n as usize {
        let mut x = input.x[i];
        let repeats = (input.no_repeat_mask >> i) & 1 == 0;
        if input.pitch_lag > 0 {
            loop {
                if let Some(s) = out.get_mut(x.max(0) as usize) {
                    *s = 0.0;
                }
                x += input.pitch_lag;
                if !(x < size as i32 && repeats) {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_sum_is_literal() {
        let a = [1.0f32, -2.0, 3.0];
        let b = [0.5f32, 4.0, -1.0];
        let mut out = [0f32; 3];
        ff_weighted_vector_sumf(&mut out, &a, &b, 0.25, -0.5, 3);
        assert_eq!(out[0], 0.25 * 1.0 + (-0.5) * 0.5);
        assert_eq!(out[1], 0.25 * -2.0 + (-0.5) * 4.0);
        assert_eq!(out[2], 0.25 * 3.0 + (-0.5) * -1.0);
    }

    #[test]
    fn set_fixed_vector_repeats_and_masks() {
        let f = AmrFixed {
            n: 2,
            x: [3, 7, 0, 0, 0, 0, 0, 0, 0, 0],
            y: [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            no_repeat_mask: 0b01, // pulse 0 does not repeat, pulse 1 repeats
            pitch_lag: 4,
            pitch_fac: 0.5,
        };
        let mut out = [0f32; 16];
        ff_set_fixed_vector(&mut out, &f, 1.0, 16);
        assert_eq!(out[3], 1.0);
        assert_eq!(out[7], 2.0);
        assert_eq!(out[11], 1.0); // repeat of pulse 1: y *= 0.5
        assert_eq!(out[15], 0.5);
        let mut cleared = out;
        ff_clear_fixed_vector(&mut cleared, &f, 16);
        assert_eq!(cleared[3], 0.0);
        assert_eq!(cleared[11], 0.0);
        assert_eq!(cleared[15], 0.0);
        // Pulse 1 repeats, so its whole chain at 7/11/15 is cleared too.
        assert_eq!(cleared[7], 0.0);
    }
}
