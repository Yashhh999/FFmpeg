//! `acelp_pitch_delay.c` - gain code, gain pitch and pitch delay decoding.
//!
//! Literal port of `libavcodec/acelp_pitch_delay.c` (+ the inline decoders from
//! `acelp_pitch_delay.h`). Used by the CELP-family decoders (G.729, AMR-NB,
//! QCELP, SIPR).
//!
//! `G729_BITEXACT` is a compile-time switch that is *not* defined in the 9.1
//! tree, so the shipped build uses the floating-point gain path and the
//! default `tab_log2`. Both variants are exposed here, mirroring
//! `crate::celp_math`: [`decode_gain_code`] is the shipped path and
//! [`decode_gain_code_bitexact`] is the `#ifdef` variant.
//!
//! Oracle: `tests/acelp_pitch_delay/goldens.txt` was produced by compiling the
//! real upstream C file with gcc and comparing every output (see
//! `tests/oracle_audio_batch19.rs`).

use crate::celp_math::{ff_exp2, ff_log2_q15, ff_log2_q15_default, ff_scalarproduct_float_c};

/// `PITCH_DELAY_MIN` (`acelp_pitch_delay.h`).
pub const PITCH_DELAY_MIN: i32 = 20;
/// `PITCH_DELAY_MAX` (`acelp_pitch_delay.h`).
pub const PITCH_DELAY_MAX: i32 = 143;

/// `M_LOG2_10` (`libavutil/mathematics.h`).
const M_LOG2_10: f64 = 3.321_928_094_887_362_3;

/// `ff_exp10()` (`libavutil/ffmath.h`): `exp2(M_LOG2_10 * x)`.
#[inline]
#[must_use]
pub fn ff_exp10(x: f64) -> f64 {
    f64::exp2(M_LOG2_10 * x)
}

/// C `av_clip()`.
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `ff_acelp_decode_8bit_to_1st_delay3()`.
#[inline]
#[must_use]
pub fn decode_8bit_to_1st_delay3(mut ac_index: i32) -> i32 {
    ac_index += 58;
    if ac_index > 254 {
        ac_index = 3 * ac_index - 510;
    }
    ac_index
}

/// `ff_acelp_decode_5_6_bit_to_2nd_delay3()`.
#[inline]
#[must_use]
pub fn decode_5_6_bit_to_2nd_delay3(ac_index: i32, pitch_delay_min: i32) -> i32 {
    3 * pitch_delay_min + ac_index - 2
}

/// `ff_acelp_decode_4bit_to_2nd_delay3()`.
#[inline]
#[must_use]
pub fn decode_4bit_to_2nd_delay3(ac_index: i32, pitch_delay_min: i32) -> i32 {
    if ac_index < 4 {
        3 * (ac_index + pitch_delay_min)
    } else if ac_index < 12 {
        3 * pitch_delay_min + ac_index + 6
    } else {
        3 * (ac_index + pitch_delay_min) - 18
    }
}

/// `ff_acelp_decode_9bit_to_1st_delay6()`.
#[inline]
#[must_use]
pub fn decode_9bit_to_1st_delay6(ac_index: i32) -> i32 {
    if ac_index < 463 {
        ac_index + 105
    } else {
        6 * (ac_index - 368)
    }
}

/// `ff_acelp_decode_6bit_to_2nd_delay6()`.
#[inline]
#[must_use]
pub fn decode_6bit_to_2nd_delay6(ac_index: i32, pitch_delay_min: i32) -> i32 {
    6 * pitch_delay_min + ac_index - 3
}

/// `scalarproduct_int16_c()` (`audiodsp.c`): the accumulator is `unsigned`
/// in C, so the sum wraps in 32 bits.
#[inline]
fn scalarproduct_int16(v1: &[i16], v2: &[i16], len: usize) -> i32 {
    let mut res: u32 = 0;
    for i in 0..len {
        let a = v1.get(i).copied().unwrap_or(0) as i32;
        let b = v2.get(i).copied().unwrap_or(0) as i32;
        res = res.wrapping_add(a.wrapping_mul(b) as u32);
    }
    res as i32
}

/// `ff_acelp_update_past_gain()` (shipped default `tab_log2`).
pub fn update_past_gain(
    quant_energy: &mut [i16; 4],
    gain_corr_factor: i32,
    log2_ma_pred_order: i32,
    erasure: bool,
) {
    // The C array is int16_t[4]; callers pass log2(order) <= 2 (order <= 4).
    let log2_ma_pred_order = log2_ma_pred_order.clamp(0, 2);
    let n = (1i32 << log2_ma_pred_order) as usize;
    let mut avg_gain: i32 = i32::from(quant_energy[n - 1]);

    let mut i = n - 1;
    while i > 0 {
        avg_gain = avg_gain.wrapping_add(i32::from(quant_energy[i - 1]));
        quant_energy[i] = quant_energy[i - 1];
        i -= 1;
    }

    if erasure {
        quant_energy[0] = ((avg_gain >> log2_ma_pred_order).max(-10240) - 4096) as i16;
    } else {
        quant_energy[0] = (6165u32
            .wrapping_mul(((ff_log2_q15_default(gain_corr_factor as u32) >> 2) - (13 << 13)) as u32)
            as i32
            >> 13) as i16;
    }
}

/// `ff_acelp_update_past_gain()` compiled with `G729_BITEXACT`.
pub fn update_past_gain_bitexact(
    quant_energy: &mut [i16; 4],
    gain_corr_factor: i32,
    log2_ma_pred_order: i32,
    erasure: bool,
) {
    let log2_ma_pred_order = log2_ma_pred_order.clamp(0, 2);
    let n = (1i32 << log2_ma_pred_order) as usize;
    let mut avg_gain: i32 = i32::from(quant_energy[n - 1]);
    let mut i = n - 1;
    while i > 0 {
        avg_gain = avg_gain.wrapping_add(i32::from(quant_energy[i - 1]));
        quant_energy[i] = quant_energy[i - 1];
        i -= 1;
    }
    if erasure {
        quant_energy[0] = ((avg_gain >> log2_ma_pred_order).max(-10240) - 4096) as i16;
    } else {
        quant_energy[0] = (6165u32
            .wrapping_mul(((ff_log2_q15(gain_corr_factor as u32) >> 2) - (13 << 13)) as u32)
            as i32
            >> 13) as i16;
    }
}

/// x86 `cvttsd2si` semantics for `(int)double` (truncation; out-of-range and
/// NaN become `INT_MIN`). Rust's `as i32` saturates instead, so the C cast is
/// reproduced explicitly.
#[inline]
fn cvt_double_to_int(v: f64) -> i32 {
    if v.is_nan() || v >= 2147483648.0 || v < -2147483648.0 {
        i32::MIN
    } else {
        v as i32
    }
}

/// `ff_acelp_decode_gain_code()` - shipped (non `G729_BITEXACT`) path.
///
/// `ma_pred_order` coefficients are consumed from `ma_prediction_coeff`;
/// missing coefficients read as 0 instead of running off the slice.
pub fn decode_gain_code(
    gain_corr_factor: i32,
    fc_v: &[i16],
    mr_energy: i32,
    quant_energy: &[i16; 4],
    ma_prediction_coeff: &[i16],
    subframe_size: usize,
    ma_pred_order: usize,
) -> i16 {
    let mut mr_energy: i32 = mr_energy.wrapping_shl(10);
    for i in 0..ma_pred_order {
        let q = i32::from(quant_energy.get(i).copied().unwrap_or(0));
        let c = i32::from(ma_prediction_coeff.get(i).copied().unwrap_or(0));
        mr_energy = mr_energy.wrapping_add(q.wrapping_mul(c));
    }

    let sp = scalarproduct_int16(fc_v, fc_v, subframe_size);
    let v = f64::from(gain_corr_factor) * ff_exp10(f64::from(mr_energy) / (20 << 23) as f64)
        / f64::from(sp).sqrt();
    // `mr_energy = <double>; return mr_energy >> 12;` (truncated to int16_t)
    (cvt_double_to_int(v) >> 12) as i16
}

/// `ff_acelp_decode_gain_code()` compiled with `G729_BITEXACT`.
pub fn decode_gain_code_bitexact(
    gain_corr_factor: i32,
    fc_v: &[i16],
    mr_energy: i32,
    quant_energy: &[i16; 4],
    ma_prediction_coeff: &[i16],
    subframe_size: usize,
    ma_pred_order: usize,
) -> i16 {
    let mut mr_energy: i32 = mr_energy.wrapping_shl(10);
    for i in 0..ma_pred_order {
        let q = i32::from(quant_energy.get(i).copied().unwrap_or(0));
        let c = i32::from(ma_prediction_coeff.get(i).copied().unwrap_or(0));
        mr_energy = mr_energy.wrapping_add(q.wrapping_mul(c));
    }

    let sp = scalarproduct_int16(fc_v, fc_v, subframe_size);
    let log2 = if sp == 0 {
        0
    } else {
        (31 - (sp as u32).leading_zeros()) as i32
    };
    mr_energy = mr_energy.wrapping_add(((-6165i64 * i64::from(log2)) >> 3) as i32 & !0x3ff);

    let scaled = (5439i64 * i64::from(mr_energy >> 15) >> 8) as i32;

    let value = (((ff_exp2((scaled & 0x7fff) as u16) + 16) >> 5) as u32)
        .wrapping_mul((gain_corr_factor >> 1) as u32);
    let offset = (scaled >> 15) - 25;
    let out = if offset >= 0 {
        value.wrapping_shl(offset as u32)
    } else {
        value.wrapping_shr((-offset) as u32)
    };
    out as i16
}

/// `ff_amr_set_fixed_gain()`.
pub fn amr_set_fixed_gain(
    fixed_gain_factor: f32,
    fixed_mean_energy: f32,
    prediction_error: &mut [f32; 4],
    energy_mean: f32,
    pred_table: &[f32; 4],
) -> f32 {
    let dot = ff_scalarproduct_float_c(pred_table, prediction_error);
    // C computes the divisor with sqrtf (float), then promotes it for the
    // double division.
    let den = if fixed_mean_energy != 0.0 {
        fixed_mean_energy
    } else {
        1.0
    }
    .sqrt();
    let val = f64::from(fixed_gain_factor)
        * ff_exp10(0.05 * f64::from(dot + energy_mean))
        / f64::from(den);

    // memmove(&prediction_error[0], &prediction_error[1], 3 * sizeof);
    prediction_error.copy_within(1..4, 0);
    prediction_error[3] = (20.0 * f64::from(fixed_gain_factor.log10())) as f32;

    val as f32
}

/// `ff_decode_pitch_lag()`: returns `(lag_int, lag_frac)`.
///
/// `pitch_index * 10923` can overflow i32 in C (UB); the wrapping result is
/// reproduced here.
#[must_use]
pub fn decode_pitch_lag(
    mut pitch_index: i32,
    prev_lag_int: i32,
    subframe: i32,
    third_as_first: bool,
    resolution: i32,
) -> (i32, i32) {
    // Signed overflow is UB in C but wraps on x86; use wrapping ops so no
    // input can panic in debug builds.
    if subframe == 0 || (subframe == 2 && third_as_first) {
        if pitch_index < 197 {
            pitch_index = pitch_index.wrapping_add(59);
        } else {
            pitch_index = 3i32.wrapping_mul(pitch_index).wrapping_sub(335);
        }
    } else if resolution == 4 {
        let search_range_min = av_clip(
            prev_lag_int.wrapping_sub(5),
            PITCH_DELAY_MIN,
            PITCH_DELAY_MAX - 9,
        );
        if pitch_index < 4 {
            pitch_index = 3i32
                .wrapping_mul(pitch_index.wrapping_add(search_range_min))
                .wrapping_add(1);
        } else if pitch_index < 12 {
            pitch_index = pitch_index.wrapping_add(3i32.wrapping_mul(search_range_min).wrapping_add(7));
        } else {
            pitch_index = 3i32
                .wrapping_mul(pitch_index.wrapping_add(search_range_min).wrapping_sub(6))
                .wrapping_add(1);
        }
    } else {
        pitch_index = pitch_index.wrapping_sub(1);
        if resolution == 5 {
            pitch_index = pitch_index.wrapping_add(3i32.wrapping_mul(av_clip(
                prev_lag_int.wrapping_sub(10),
                PITCH_DELAY_MIN,
                PITCH_DELAY_MAX - 19,
            )));
        } else {
            pitch_index = pitch_index.wrapping_add(3i32.wrapping_mul(av_clip(
                prev_lag_int.wrapping_sub(5),
                PITCH_DELAY_MIN,
                PITCH_DELAY_MAX - 9,
            )));
        }
    }
    let lag_int = pitch_index.wrapping_mul(10923) >> 15;
    let lag_frac = pitch_index.wrapping_sub(3i32.wrapping_mul(lag_int)).wrapping_sub(1);
    (lag_int, lag_frac)
}
