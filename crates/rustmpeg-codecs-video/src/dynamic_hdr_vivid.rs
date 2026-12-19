//! Dynamic HDR Vivid metadata parser - literal port of
//! `libavcodec/dynamic_hdr_vivid.c` (FFmpeg release/9.1).
//!
//! The T.35 payload is parsed with a checked `GetBitContext`
//! ([`rustmpeg_bitstream::reader::GetBitContext`]): every read is guarded by
//! `get_bits_left`, exactly like the C code, and overreads yield zero bits,
//! so arbitrary/truncated payloads never panic.
//!
//! The C entry point takes a nullable `AVDynamicHDRVivid *`; the Rust port
//! takes `&mut`, so the `!s -> AVERROR(ENOMEM)` branch is represented by the
//! type system instead (documented deviation, same observable behavior for
//! every non-null call).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::rational::AVRational;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR_INVALIDDATA`.
const AVERROR_INVALIDDATA: i32 = -1094995529;

const MAXRGB_DEN: i32 = 4095;
const COLOR_SATURATION_GAIN_DEN: i32 = 128;
const MAXIMUM_LUMINANCE_DEN: i32 = 4095;
const BASE_PARAM_M_P_DEN: i32 = 16383;
const BASE_PARAM_M_M_DEN: i32 = 10;
const BASE_PARAM_M_A_DEN: i32 = 1023;
const BASE_PARAM_M_B_DEN: i32 = 1023;
const BASE_PARAM_M_N_DEN: i32 = 10;
const BASE_PARAM_DELTA_DEN: i32 = 127;

/// `AVHDRVivid3SplineParams`.
#[allow(non_snake_case)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct AVHDRVivid3SplineParams {
    pub th_mode: i32,
    pub th_enable_mb: AVRational,
    pub th_enable: AVRational,
    pub th_delta1: AVRational,
    pub th_delta2: AVRational,
    pub enable_strength: AVRational,
}

/// `AVHDRVividColorToneMappingParams`.
#[allow(non_snake_case)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct AVHDRVividColorToneMappingParams {
    pub targeted_system_display_maximum_luminance: AVRational,
    pub base_enable_flag: i32,
    pub base_param_m_p: AVRational,
    pub base_param_m_m: AVRational,
    pub base_param_m_a: AVRational,
    pub base_param_m_b: AVRational,
    pub base_param_m_n: AVRational,
    pub base_param_k1: i32,
    pub base_param_k2: i32,
    pub base_param_k3: i32,
    pub base_param_Delta_enable_mode: i32,
    pub base_param_Delta: AVRational,
    pub three_Spline_enable_flag: i32,
    pub three_Spline_num: i32,
    pub three_spline: [AVHDRVivid3SplineParams; 2],
}

/// `AVHDRVividColorTransformParams`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct AVHDRVividColorTransformParams {
    pub minimum_maxrgb: AVRational,
    pub average_maxrgb: AVRational,
    pub variance_maxrgb: AVRational,
    pub maximum_maxrgb: AVRational,
    pub tone_mapping_mode_flag: i32,
    pub tone_mapping_param_num: i32,
    pub tm_params: [AVHDRVividColorToneMappingParams; 2],
    pub color_saturation_mapping_flag: i32,
    pub color_saturation_num: i32,
    pub color_saturation_gain: [AVRational; 8],
}

/// `AVDynamicHDRVivid`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct AVDynamicHDRVivid {
    pub system_start_code: u8,
    pub num_windows: u8,
    pub params: [AVHDRVividColorTransformParams; 3],
}

/// `ff_parse_itu_t_t35_to_dynamic_hdr_vivid()`: parse the ITU-T T.35
/// payload of `data[..size]` into `s`. Returns 0 on success, otherwise the
/// upstream error code (`AVERROR_INVALIDDATA`, or `AVERROR(EINVAL)` for an
/// invalid size).
pub fn ff_parse_itu_t_t35_to_dynamic_hdr_vivid(
    s: &mut AVDynamicHDRVivid,
    data: &[u8],
    size: i32,
) -> i32 {
    // init_get_bits8(): reject negative / huge sizes; the Rust slice is
    // clamped so a lying `size` can never index out of bounds.
    if size < 0 {
        return AVERROR_EINVAL;
    }
    let buf = data.get(..size as usize).unwrap_or(data);
    let mut gb = GetBitContext::init_get_bits(buf);

    if gb.bits_left() < 8 {
        return AVERROR_INVALIDDATA;
    }

    s.system_start_code = gb.get_bits(8) as u8;
    // T/UWA 005.1-2022, table 11
    if (0x01..=0x07).contains(&s.system_start_code) {
        s.num_windows = 1;

        if gb.bits_left() < 12 * 4 * i32::from(s.num_windows) {
            return AVERROR_INVALIDDATA;
        }
        for w in 0..usize::from(s.num_windows) {
            let params = &mut s.params[w];
            params.minimum_maxrgb = AVRational::new(gb.get_bits(12) as i32, MAXRGB_DEN);
            params.average_maxrgb = AVRational::new(gb.get_bits(12) as i32, MAXRGB_DEN);
            params.variance_maxrgb = AVRational::new(gb.get_bits(12) as i32, MAXRGB_DEN);
            params.maximum_maxrgb = AVRational::new(gb.get_bits(12) as i32, MAXRGB_DEN);
        }

        if gb.bits_left() < 2 * i32::from(s.num_windows) {
            return AVERROR_INVALIDDATA;
        }
        for w in 0..usize::from(s.num_windows) {
            let params = &mut s.params[w];

            params.tone_mapping_mode_flag = gb.get_bits(1) as i32;
            if params.tone_mapping_mode_flag != 0 {
                if gb.bits_left() < 1 {
                    return AVERROR_INVALIDDATA;
                }
                params.tone_mapping_param_num = gb.get_bits(1) as i32 + 1;
                for i in 0..params.tone_mapping_param_num as usize {
                    let tm_params = &mut params.tm_params[i];

                    if gb.bits_left() < 13 {
                        return AVERROR_INVALIDDATA;
                    }
                    tm_params.targeted_system_display_maximum_luminance =
                        AVRational::new(gb.get_bits(12) as i32, MAXIMUM_LUMINANCE_DEN);
                    tm_params.base_enable_flag = gb.get_bits(1) as i32;
                    if tm_params.base_enable_flag != 0 {
                        if gb.bits_left() < (14 + 6 + 10 + 10 + 6 + 8 + 10) {
                            return AVERROR_INVALIDDATA;
                        }
                        tm_params.base_param_m_p =
                            AVRational::new(gb.get_bits(14) as i32, BASE_PARAM_M_P_DEN);
                        tm_params.base_param_m_m =
                            AVRational::new(gb.get_bits(6) as i32, BASE_PARAM_M_M_DEN);
                        tm_params.base_param_m_a =
                            AVRational::new(gb.get_bits(10) as i32, BASE_PARAM_M_A_DEN);
                        tm_params.base_param_m_b =
                            AVRational::new(gb.get_bits(10) as i32, BASE_PARAM_M_B_DEN);
                        tm_params.base_param_m_n =
                            AVRational::new(gb.get_bits(6) as i32, BASE_PARAM_M_N_DEN);
                        tm_params.base_param_k1 = gb.get_bits(2) as i32;
                        tm_params.base_param_k2 = gb.get_bits(2) as i32;
                        tm_params.base_param_k3 = gb.get_bits(4) as i32;
                        tm_params.base_param_Delta_enable_mode = gb.get_bits(3) as i32;
                        tm_params.base_param_Delta =
                            AVRational::new(gb.get_bits(7) as i32, BASE_PARAM_DELTA_DEN);
                    }
                    if gb.bits_left() < 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    tm_params.three_Spline_enable_flag = gb.get_bits(1) as i32;
                    if tm_params.three_Spline_enable_flag != 0 {
                        if gb.bits_left() < 1 {
                            return AVERROR_INVALIDDATA;
                        }
                        tm_params.three_Spline_num = gb.get_bits(1) as i32 + 1;
                        if tm_params.three_Spline_num > tm_params.three_spline.len() as i32 {
                            return AVERROR_INVALIDDATA;
                        }
                        for j in 0..tm_params.three_Spline_num as usize {
                            let three_spline = &mut tm_params.three_spline[j];
                            if gb.bits_left() < 2 + 12 + 10 + 10 + 8 {
                                return AVERROR_INVALIDDATA;
                            }
                            three_spline.th_mode = gb.get_bits(2) as i32;
                            if three_spline.th_mode == 0 || three_spline.th_mode == 2 {
                                if gb.bits_left() < 8 + 12 + 10 + 10 + 8 {
                                    return AVERROR_INVALIDDATA;
                                }
                                three_spline.th_enable_mb =
                                    AVRational::new(gb.get_bits(8) as i32, 255);
                            }
                            three_spline.th_enable =
                                AVRational::new(gb.get_bits(12) as i32, 4095);
                            three_spline.th_delta1 =
                                AVRational::new(gb.get_bits(10) as i32, 1023);
                            three_spline.th_delta2 =
                                AVRational::new(gb.get_bits(10) as i32, 1023);
                            three_spline.enable_strength =
                                AVRational::new(gb.get_bits(8) as i32, 255);
                        }
                    }
                }
            }

            if gb.bits_left() < 1 {
                return AVERROR_INVALIDDATA;
            }
            params.color_saturation_mapping_flag = gb.get_bits(1) as i32;
            if params.color_saturation_mapping_flag != 0 {
                if gb.bits_left() < 3 {
                    return AVERROR_INVALIDDATA;
                }
                params.color_saturation_num = gb.get_bits(3) as i32;
                if gb.bits_left() < params.color_saturation_num * 8 {
                    return AVERROR_INVALIDDATA;
                }
                for i in 0..params.color_saturation_num as usize {
                    params.color_saturation_gain[i] =
                        AVRational::new(gb.get_bits(8) as i32, COLOR_SATURATION_GAIN_DEN);
                }
            }
        }
    }

    0
}

/// Canonical little-endian dump of a parsed structure, byte-identical to the
/// C harness used to generate the oracle fixture (see
/// `tests/oracle_video_batch13.rs`).
pub fn dump_dynamic_hdr_vivid(s: &AVDynamicHDRVivid, ret: i32, out: &mut Vec<i32>) {
    fn rat(out: &mut Vec<i32>, r: AVRational) {
        out.push(r.num);
        out.push(r.den);
    }
    out.push(ret);
    out.push(i32::from(s.system_start_code));
    out.push(i32::from(s.num_windows));
    for p in &s.params {
        rat(out, p.minimum_maxrgb);
        rat(out, p.average_maxrgb);
        rat(out, p.variance_maxrgb);
        rat(out, p.maximum_maxrgb);
        out.push(p.tone_mapping_mode_flag);
        out.push(p.tone_mapping_param_num);
        for m in &p.tm_params {
            rat(out, m.targeted_system_display_maximum_luminance);
            out.push(m.base_enable_flag);
            rat(out, m.base_param_m_p);
            rat(out, m.base_param_m_m);
            rat(out, m.base_param_m_a);
            rat(out, m.base_param_m_b);
            rat(out, m.base_param_m_n);
            out.push(m.base_param_k1);
            out.push(m.base_param_k2);
            out.push(m.base_param_k3);
            out.push(m.base_param_Delta_enable_mode);
            rat(out, m.base_param_Delta);
            out.push(m.three_Spline_enable_flag);
            out.push(m.three_Spline_num);
            for q in &m.three_spline {
                out.push(q.th_mode);
                rat(out, q.th_enable_mb);
                rat(out, q.th_enable);
                rat(out, q.th_delta1);
                rat(out, q.th_delta2);
                rat(out, q.enable_strength);
            }
        }
        out.push(p.color_saturation_mapping_flag);
        out.push(p.color_saturation_num);
        for g in &p.color_saturation_gain {
            rat(out, *g);
        }
    }
}
