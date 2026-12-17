//! Channel rematrixing - literal port of `libswresample/rematrix.c` and
//! `rematrix_template.c` (release/9.1): layout cleaning, the full
//! `build_matrix` channel-mixing table, matrix normalization and volume,
//! fixed-point quantization for the integer internal formats, per-format
//! mix kernels (`mix_1_1` / `mix_2_1` / `mix_any`) and the driver
//! `swri_rematrix`.

use crate::convert::{AudioData, SWR_CH_MAX};
use crate::channel_layout::{
    av_channel_layout_channel_from_index, av_channel_layout_check,
    av_channel_layout_index_from_channel, av_channel_layout_subset, AV_CHANNEL_ORDER_CUSTOM,
    AV_CHANNEL_ORDER_NATIVE, AV_CH_BACK_CENTER, AV_CH_BACK_LEFT, AV_CH_BACK_RIGHT,
    AV_CH_BOTTOM_FRONT_CENTER, AV_CH_BOTTOM_FRONT_LEFT, AV_CH_BOTTOM_FRONT_RIGHT, AV_CH_FRONT_CENTER,
    AV_CH_FRONT_LEFT, AV_CH_FRONT_LEFT_OF_CENTER, AV_CH_FRONT_RIGHT, AV_CH_FRONT_RIGHT_OF_CENTER,
    AV_CH_LAYOUT_STEREO, AV_CH_LAYOUT_STEREO_DOWNMIX, AV_CH_LAYOUT_SURROUND, AV_CH_LOW_FREQUENCY,
    AV_CH_LOW_FREQUENCY_2, AV_CH_SIDE_LEFT, AV_CH_SIDE_RIGHT, AV_CH_TOP_BACK_CENTER,
    AV_CH_TOP_BACK_LEFT, AV_CH_TOP_BACK_RIGHT, AV_CH_TOP_CENTER, AV_CH_TOP_FRONT_CENTER,
    AV_CH_TOP_FRONT_LEFT, AV_CH_TOP_FRONT_RIGHT, AV_CH_TOP_SIDE_LEFT, AV_CH_TOP_SIDE_RIGHT,
    AVChannelLayout,
};
use crate::context::SwrContext;
use rustmpeg_util::{
    av_get_packed_sample_fmt, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
};

pub const M_SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const SQRT1_3: f64 = 0.57735026918962576451;
const SQRT2_3: f64 = 0.81649658092772603273;
const SQRT3_2: f64 = 1.22474487139158904909;

pub const AV_MATRIX_ENCODING_NONE: i32 = 0;
pub const AV_MATRIX_ENCODING_DOLBY: i32 = 1;
pub const AV_MATRIX_ENCODING_DPLII: i32 = 2;

// Matrix slot indices, exactly as rematrix.c names them (they are channel
// ids for the first 18 entries; the rest follow the C file's own numbers).
const FRONT_LEFT: usize = 0;
const FRONT_RIGHT: usize = 1;
const FRONT_CENTER: usize = 2;
const LOW_FREQUENCY: usize = 3;
const BACK_LEFT: usize = 4;
const BACK_RIGHT: usize = 5;
const FRONT_LEFT_OF_CENTER: usize = 6;
const FRONT_RIGHT_OF_CENTER: usize = 7;
const BACK_CENTER: usize = 8;
const SIDE_LEFT: usize = 9;
const SIDE_RIGHT: usize = 10;
const TOP_CENTER: usize = 11;
const TOP_FRONT_LEFT: usize = 12;
const TOP_FRONT_CENTER: usize = 13;
const TOP_FRONT_RIGHT: usize = 14;
const TOP_BACK_LEFT: usize = 15;
const TOP_BACK_CENTER: usize = 16;
const TOP_BACK_RIGHT: usize = 17;
const LOW_FREQUENCY_2: usize = 35;
const TOP_SIDE_LEFT: usize = 36;
const TOP_SIDE_RIGHT: usize = 37;
const BOTTOM_FRONT_CENTER: usize = 38;
const BOTTOM_FRONT_LEFT: usize = 39;
const BOTTOM_FRONT_RIGHT: usize = 40;
const NUM_NAMED_CHANNELS: usize = 41;

/// `NativeMatrix`: quantized coefficients used by the mix kernels.
#[derive(Clone, Debug)]
pub enum NativeMatrix {
    Int(Vec<i32>),
    Float(Vec<f32>),
    Double(Vec<f64>),
}

/// `native_one` union.
#[derive(Clone, Debug)]
pub enum NativeOne {
    I(i32),
    F(f32),
    D(f64),
}

impl Default for NativeOne {
    fn default() -> Self {
        Self::I(0)
    }
}

/// `mix_any_f` selection (get_mix_any_func).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MixAny {
    #[default]
    None,
    Mix6to2,
    Mix8to2,
}

/// `swr_set_matrix`.
pub fn swr_set_matrix(s: &mut SwrContext, matrix: &[f64], stride: usize) -> i32 {
    if s.is_initialized() {
        return -22;
    }
    s.matrix = [[0.0f64; SWR_CH_MAX]; SWR_CH_MAX];
    let nb_in = s.user_in_chlayout.nb_channels.max(0) as usize;
    let nb_out = s.user_out_chlayout.nb_channels.max(0) as usize;
    for out in 0..nb_out {
        for in_ in 0..nb_in {
            s.matrix[out][in_] = matrix[out * stride + in_];
        }
    }
    s.rematrix_custom = true;
    0
}

fn even(layout: u64) -> bool {
    if layout == 0 {
        return true;
    }
    if layout & (layout - 1) != 0 {
        return true;
    }
    false
}

/// `clean_layout`: treat single-channel layouts that are not FC as mono.
fn clean_layout(out: &mut AVChannelLayout, input: &AVChannelLayout) {
    let mut used = input.nb_channels;
    let mut idx = 0usize;
    if input.order == AV_CHANNEL_ORDER_CUSTOM && input.nb_channels > 1 {
        used = 0;
        for (i, &id) in input.map.iter().enumerate() {
            if id != crate::channel_layout::AV_CHAN_UNUSED {
                idx = i;
                used += 1;
            }
        }
    }
    if used != 1
        || av_channel_layout_channel_from_index(input, idx as u32)
            == crate::channel_layout::AV_CHAN_FRONT_CENTER
    {
        *out = input.clone();
        return;
    }
    if input.nb_channels == 1 {
        *out = AVChannelLayout::mono();
        return;
    }
    *out = input.clone();
    if idx < out.map.len() {
        out.map[idx] = crate::channel_layout::AV_CHAN_FRONT_CENTER;
    }
}

/// `clean_downmix`: stereo-downmix channels are mixed like stereo.
fn clean_downmix(ch_layout: &mut AVChannelLayout, other: &AVChannelLayout) {
    if av_channel_layout_subset(ch_layout, u64::MAX) != AV_CH_LAYOUT_STEREO_DOWNMIX
        || av_channel_layout_subset(other, AV_CH_LAYOUT_STEREO_DOWNMIX) != 0
    {
        return;
    }
    if ch_layout.order == AV_CHANNEL_ORDER_NATIVE {
        ch_layout.mask = AV_CH_LAYOUT_STEREO;
    } else if ch_layout.order == AV_CHANNEL_ORDER_CUSTOM {
        for id in ch_layout.map.iter_mut() {
            if *id == crate::channel_layout::AV_CHAN_STEREO_LEFT {
                *id = crate::channel_layout::AV_CHAN_FRONT_LEFT;
            } else if *id == crate::channel_layout::AV_CHAN_STEREO_RIGHT {
                *id = crate::channel_layout::AV_CHAN_FRONT_RIGHT;
            }
        }
    }
}

fn sane_layout(l: &AVChannelLayout, mixed: bool) -> bool {
    if l.nb_channels > SWR_CH_MAX as i32 {
        return false;
    }
    if l.order == AV_CHANNEL_ORDER_CUSTOM {
        for &id in &l.map {
            if id == crate::channel_layout::AV_CHAN_UNUSED {
                continue;
            }
            if id >= 64 {
                return false;
            }
        }
    } else if l.order != AV_CHANNEL_ORDER_NATIVE {
        return false;
    }
    if !mixed {
        return true;
    }
    let mask = av_channel_layout_subset(l, u64::MAX);
    if mask & AV_CH_LAYOUT_SURROUND == 0 {
        return false;
    }
    if !even(mask & (AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT)) {
        return false;
    }
    if !even(mask & (AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT)) {
        return false;
    }
    if !even(mask & (AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT)) {
        return false;
    }
    if !even(mask & (AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER)) {
        return false;
    }
    if !even(mask & (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT)) {
        return false;
    }
    if !even(mask & (AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT)) {
        return false;
    }
    if !even(mask & (AV_CH_TOP_SIDE_LEFT | AV_CH_TOP_SIDE_RIGHT)) {
        return false;
    }
    if !even(mask & (AV_CH_BOTTOM_FRONT_LEFT | AV_CH_BOTTOM_FRONT_RIGHT)) {
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn build_matrix(
    in_ch_layout: &AVChannelLayout,
    out_ch_layout: &AVChannelLayout,
    center_mix_level: f64,
    surround_mix_level: f64,
    lfe_mix_level: f64,
    maxval: f64,
    rematrix_volume: f64,
    matrix_param: &mut [f64],
    stride: usize,
    matrix_encoding: i32,
) {
    let mut matrix = [[0.0f64; NUM_NAMED_CHANNELS]; NUM_NAMED_CHANNELS];
    let in_mask = av_channel_layout_subset(in_ch_layout, u64::MAX);
    let out_mask = av_channel_layout_subset(out_ch_layout, u64::MAX);
    let unaccounted = in_mask & !out_mask;
    let mut maxcoef: f64 = 0.0;

    if in_ch_layout.order == AV_CHANNEL_ORDER_CUSTOM {
        for (j, &id) in in_ch_layout.map.iter().enumerate() {
            if id == crate::channel_layout::AV_CHAN_UNUSED {
                for i in 0..out_ch_layout.nb_channels.max(0) as usize {
                    matrix_param[stride * i + j] = 0.0;
                }
            }
        }
    }
    if out_ch_layout.order == AV_CHANNEL_ORDER_CUSTOM {
        for (i, &id) in out_ch_layout.map.iter().enumerate() {
            if id == crate::channel_layout::AV_CHAN_UNUSED {
                for j in 0..in_ch_layout.nb_channels.max(0) as usize {
                    matrix_param[stride * i + j] = 0.0;
                }
            }
        }
    }

    for i in 0..matrix.len() {
        if in_mask & out_mask & (1u64 << i) != 0 {
            matrix[i][i] = 1.0;
        }
    }

    if unaccounted & AV_CH_FRONT_CENTER != 0 {
        if (out_mask & AV_CH_LAYOUT_STEREO) == AV_CH_LAYOUT_STEREO {
            if in_mask & AV_CH_LAYOUT_STEREO != 0 {
                matrix[FRONT_LEFT][FRONT_CENTER] += center_mix_level;
                matrix[FRONT_RIGHT][FRONT_CENTER] += center_mix_level;
            } else {
                matrix[FRONT_LEFT][FRONT_CENTER] += M_SQRT1_2;
                matrix[FRONT_RIGHT][FRONT_CENTER] += M_SQRT1_2;
            }
        } else {
            debug_assert!(false, "unaccounted front center without stereo out");
        }
    }
    if unaccounted & AV_CH_LAYOUT_STEREO != 0 {
        if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][FRONT_LEFT] += M_SQRT1_2;
            matrix[FRONT_CENTER][FRONT_RIGHT] += M_SQRT1_2;
            if in_mask & AV_CH_FRONT_CENTER != 0 {
                matrix[FRONT_CENTER][FRONT_CENTER] = center_mix_level * 2.0f64.sqrt();
            }
        } else {
            debug_assert!(false, "unaccounted stereo without center out");
        }
    }

    if unaccounted & AV_CH_BACK_CENTER != 0 {
        if out_mask & AV_CH_BACK_LEFT != 0 {
            matrix[BACK_LEFT][BACK_CENTER] += M_SQRT1_2;
            matrix[BACK_RIGHT][BACK_CENTER] += M_SQRT1_2;
        } else if out_mask & AV_CH_SIDE_LEFT != 0 {
            matrix[SIDE_LEFT][BACK_CENTER] += M_SQRT1_2;
            matrix[SIDE_RIGHT][BACK_CENTER] += M_SQRT1_2;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            if matrix_encoding == AV_MATRIX_ENCODING_DOLBY
                || matrix_encoding == AV_MATRIX_ENCODING_DPLII
            {
                if unaccounted & (AV_CH_BACK_LEFT | AV_CH_SIDE_LEFT) != 0 {
                    matrix[FRONT_LEFT][BACK_CENTER] -= surround_mix_level * M_SQRT1_2;
                    matrix[FRONT_RIGHT][BACK_CENTER] += surround_mix_level * M_SQRT1_2;
                } else {
                    matrix[FRONT_LEFT][BACK_CENTER] -= surround_mix_level;
                    matrix[FRONT_RIGHT][BACK_CENTER] += surround_mix_level;
                }
            } else {
                matrix[FRONT_LEFT][BACK_CENTER] += surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][BACK_CENTER] += surround_mix_level * M_SQRT1_2;
            }
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][BACK_CENTER] += surround_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted back center");
        }
    }
    if unaccounted & AV_CH_BACK_LEFT != 0 {
        if out_mask & AV_CH_BACK_CENTER != 0 {
            matrix[BACK_CENTER][BACK_LEFT] += M_SQRT1_2;
            matrix[BACK_CENTER][BACK_RIGHT] += M_SQRT1_2;
        } else if out_mask & AV_CH_SIDE_LEFT != 0 {
            if in_mask & AV_CH_SIDE_LEFT != 0 {
                matrix[SIDE_LEFT][BACK_LEFT] += M_SQRT1_2;
                matrix[SIDE_RIGHT][BACK_RIGHT] += M_SQRT1_2;
            } else {
                matrix[SIDE_LEFT][BACK_LEFT] += 1.0;
                matrix[SIDE_RIGHT][BACK_RIGHT] += 1.0;
            }
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            if matrix_encoding == AV_MATRIX_ENCODING_DOLBY {
                matrix[FRONT_LEFT][BACK_LEFT] -= surround_mix_level * M_SQRT1_2;
                matrix[FRONT_LEFT][BACK_RIGHT] -= surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][BACK_LEFT] += surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][BACK_RIGHT] += surround_mix_level * M_SQRT1_2;
            } else if matrix_encoding == AV_MATRIX_ENCODING_DPLII {
                matrix[FRONT_LEFT][BACK_LEFT] -= surround_mix_level * SQRT3_2;
                matrix[FRONT_LEFT][BACK_RIGHT] -= surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][BACK_LEFT] += surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][BACK_RIGHT] += surround_mix_level * SQRT3_2;
            } else {
                matrix[FRONT_LEFT][BACK_LEFT] += surround_mix_level;
                matrix[FRONT_RIGHT][BACK_RIGHT] += surround_mix_level;
            }
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][BACK_LEFT] += surround_mix_level * M_SQRT1_2;
            matrix[FRONT_CENTER][BACK_RIGHT] += surround_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted back left");
        }
    }

    if unaccounted & AV_CH_SIDE_LEFT != 0 {
        if out_mask & AV_CH_BACK_LEFT != 0 {
            if in_mask & AV_CH_BACK_LEFT != 0 {
                matrix[BACK_LEFT][SIDE_LEFT] += M_SQRT1_2;
                matrix[BACK_RIGHT][SIDE_RIGHT] += M_SQRT1_2;
            } else {
                matrix[BACK_LEFT][SIDE_LEFT] += 1.0;
                matrix[BACK_RIGHT][SIDE_RIGHT] += 1.0;
            }
        } else if out_mask & AV_CH_BACK_CENTER != 0 {
            matrix[BACK_CENTER][SIDE_LEFT] += M_SQRT1_2;
            matrix[BACK_CENTER][SIDE_RIGHT] += M_SQRT1_2;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            if matrix_encoding == AV_MATRIX_ENCODING_DOLBY {
                matrix[FRONT_LEFT][SIDE_LEFT] -= surround_mix_level * M_SQRT1_2;
                matrix[FRONT_LEFT][SIDE_RIGHT] -= surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][SIDE_LEFT] += surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][SIDE_RIGHT] += surround_mix_level * M_SQRT1_2;
            } else if matrix_encoding == AV_MATRIX_ENCODING_DPLII {
                matrix[FRONT_LEFT][SIDE_LEFT] -= surround_mix_level * SQRT3_2;
                matrix[FRONT_LEFT][SIDE_RIGHT] -= surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][SIDE_LEFT] += surround_mix_level * M_SQRT1_2;
                matrix[FRONT_RIGHT][SIDE_RIGHT] += surround_mix_level * SQRT3_2;
            } else {
                matrix[FRONT_LEFT][SIDE_LEFT] += surround_mix_level;
                matrix[FRONT_RIGHT][SIDE_RIGHT] += surround_mix_level;
            }
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][SIDE_LEFT] += surround_mix_level * M_SQRT1_2;
            matrix[FRONT_CENTER][SIDE_RIGHT] += surround_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted side left");
        }
    }

    if unaccounted & AV_CH_FRONT_LEFT_OF_CENTER != 0 {
        if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][FRONT_LEFT_OF_CENTER] += 1.0;
            matrix[FRONT_RIGHT][FRONT_RIGHT_OF_CENTER] += 1.0;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][FRONT_LEFT_OF_CENTER] += M_SQRT1_2;
            matrix[FRONT_CENTER][FRONT_RIGHT_OF_CENTER] += M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted front left of center");
        }
    }

    if unaccounted & AV_CH_TOP_FRONT_LEFT != 0 {
        if out_mask & AV_CH_TOP_FRONT_CENTER != 0 {
            matrix[TOP_FRONT_CENTER][TOP_FRONT_LEFT] += M_SQRT1_2;
            matrix[TOP_FRONT_CENTER][TOP_FRONT_RIGHT] += M_SQRT1_2;
            if in_mask & AV_CH_TOP_FRONT_CENTER != 0 {
                matrix[TOP_FRONT_CENTER][TOP_FRONT_CENTER] =
                    center_mix_level * 2.0f64.sqrt();
            }
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][TOP_FRONT_LEFT] += 1.0;
            matrix[FRONT_RIGHT][TOP_FRONT_RIGHT] += 1.0;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][TOP_FRONT_LEFT] += M_SQRT1_2;
            matrix[FRONT_CENTER][TOP_FRONT_RIGHT] += M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted top front left");
        }
    }

    if unaccounted & AV_CH_TOP_FRONT_CENTER != 0 {
        if out_mask & AV_CH_TOP_FRONT_LEFT != 0 {
            matrix[TOP_FRONT_LEFT][TOP_FRONT_CENTER] += M_SQRT1_2;
            matrix[TOP_FRONT_RIGHT][TOP_FRONT_CENTER] += M_SQRT1_2;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][TOP_FRONT_CENTER] += 1.0;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][TOP_FRONT_CENTER] += center_mix_level;
            matrix[FRONT_RIGHT][TOP_FRONT_CENTER] += center_mix_level;
        } else {
            debug_assert!(false, "unaccounted top front center");
        }
    }

    if unaccounted & AV_CH_TOP_BACK_LEFT != 0 {
        if out_mask & AV_CH_TOP_BACK_CENTER != 0 {
            matrix[TOP_BACK_CENTER][TOP_BACK_LEFT] += M_SQRT1_2;
            matrix[TOP_BACK_CENTER][TOP_BACK_RIGHT] += M_SQRT1_2;
        } else if out_mask & AV_CH_TOP_FRONT_LEFT != 0 {
            matrix[TOP_FRONT_LEFT][TOP_BACK_LEFT] += M_SQRT1_2;
            matrix[TOP_FRONT_RIGHT][TOP_BACK_RIGHT] += M_SQRT1_2;
        } else if out_mask & AV_CH_BACK_LEFT != 0 {
            matrix[BACK_LEFT][TOP_BACK_LEFT] += 1.0;
            matrix[BACK_RIGHT][TOP_BACK_RIGHT] += 1.0;
        } else if out_mask & AV_CH_SIDE_LEFT != 0 {
            matrix[SIDE_LEFT][TOP_BACK_LEFT] += 1.0;
            matrix[SIDE_RIGHT][TOP_BACK_RIGHT] += 1.0;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][TOP_BACK_LEFT] += surround_mix_level;
            matrix[FRONT_RIGHT][TOP_BACK_RIGHT] += surround_mix_level;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][TOP_BACK_LEFT] += surround_mix_level * M_SQRT1_2;
            matrix[FRONT_CENTER][TOP_BACK_RIGHT] += surround_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted top back left");
        }
    }

    if unaccounted & AV_CH_TOP_BACK_CENTER != 0 {
        if out_mask & AV_CH_TOP_BACK_LEFT != 0 {
            matrix[TOP_BACK_LEFT][TOP_BACK_CENTER] += M_SQRT1_2;
            matrix[TOP_BACK_RIGHT][TOP_BACK_CENTER] += M_SQRT1_2;
        } else if out_mask & AV_CH_BACK_LEFT != 0 {
            matrix[BACK_LEFT][TOP_BACK_CENTER] += M_SQRT1_2;
            matrix[BACK_RIGHT][TOP_BACK_CENTER] += M_SQRT1_2;
        } else if out_mask & AV_CH_SIDE_LEFT != 0 {
            matrix[SIDE_LEFT][TOP_BACK_CENTER] += M_SQRT1_2;
            matrix[SIDE_RIGHT][TOP_BACK_CENTER] += M_SQRT1_2;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][TOP_BACK_CENTER] += 0.5;
            matrix[FRONT_RIGHT][TOP_BACK_CENTER] += 0.5;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][TOP_BACK_CENTER] += 0.5;
        } else {
            debug_assert!(false, "unaccounted top back center");
        }
    }

    if unaccounted & AV_CH_TOP_SIDE_LEFT != 0 {
        if (out_mask & (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_CENTER))
            == (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_CENTER)
        {
            matrix[TOP_FRONT_LEFT][TOP_SIDE_LEFT] += SQRT2_3;
            matrix[TOP_FRONT_RIGHT][TOP_SIDE_RIGHT] += SQRT2_3;
            matrix[TOP_BACK_CENTER][TOP_SIDE_LEFT] += SQRT1_3;
            matrix[TOP_BACK_CENTER][TOP_SIDE_RIGHT] += SQRT1_3;
        } else if (out_mask & (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_LEFT))
            == (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_LEFT)
        {
            matrix[TOP_FRONT_LEFT][TOP_SIDE_LEFT] += M_SQRT1_2;
            matrix[TOP_FRONT_RIGHT][TOP_SIDE_RIGHT] += M_SQRT1_2;
            matrix[TOP_BACK_LEFT][TOP_SIDE_LEFT] += M_SQRT1_2;
            matrix[TOP_BACK_RIGHT][TOP_SIDE_RIGHT] += M_SQRT1_2;
        } else if out_mask & AV_CH_TOP_FRONT_LEFT != 0
            && (out_mask & (AV_CH_BACK_LEFT | AV_CH_SIDE_LEFT)) != 0
        {
            matrix[TOP_FRONT_LEFT][TOP_SIDE_LEFT] += M_SQRT1_2;
            matrix[TOP_FRONT_RIGHT][TOP_SIDE_RIGHT] += M_SQRT1_2;
            if out_mask & AV_CH_BACK_LEFT != 0 {
                matrix[BACK_LEFT][TOP_SIDE_LEFT] += M_SQRT1_2;
                matrix[BACK_RIGHT][TOP_SIDE_RIGHT] += M_SQRT1_2;
            } else if out_mask & AV_CH_SIDE_LEFT != 0 {
                matrix[SIDE_LEFT][TOP_SIDE_LEFT] += M_SQRT1_2;
                matrix[SIDE_RIGHT][TOP_SIDE_RIGHT] += M_SQRT1_2;
            }
        } else if out_mask & AV_CH_SIDE_LEFT != 0 {
            matrix[SIDE_LEFT][TOP_SIDE_LEFT] += 1.0;
            matrix[SIDE_RIGHT][TOP_SIDE_RIGHT] += 1.0;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][TOP_SIDE_LEFT] += surround_mix_level;
            matrix[FRONT_RIGHT][TOP_SIDE_RIGHT] += surround_mix_level;
            if out_mask & AV_CH_BACK_LEFT != 0 {
                matrix[BACK_LEFT][TOP_SIDE_LEFT] += M_SQRT1_2;
                matrix[BACK_RIGHT][TOP_SIDE_RIGHT] += M_SQRT1_2;
            }
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][TOP_SIDE_LEFT] += surround_mix_level * M_SQRT1_2;
            matrix[FRONT_CENTER][TOP_SIDE_RIGHT] += surround_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted top side left");
        }
    }

    if unaccounted & AV_CH_TOP_CENTER != 0 {
        if (out_mask & (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_LEFT))
            == (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_LEFT)
        {
            matrix[TOP_FRONT_LEFT][TOP_CENTER] += 0.5;
            matrix[TOP_FRONT_RIGHT][TOP_CENTER] += 0.5;
            matrix[TOP_BACK_LEFT][TOP_CENTER] += 0.5;
            matrix[TOP_BACK_RIGHT][TOP_CENTER] += 0.5;
        } else if (out_mask & (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_CENTER))
            == (AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_BACK_CENTER)
        {
            matrix[TOP_FRONT_LEFT][TOP_CENTER] += SQRT1_3;
            matrix[TOP_FRONT_RIGHT][TOP_CENTER] += SQRT1_3;
            matrix[TOP_BACK_CENTER][TOP_CENTER] += SQRT1_3;
        } else if out_mask & AV_CH_TOP_FRONT_LEFT != 0
            && (out_mask & (AV_CH_BACK_LEFT | AV_CH_SIDE_LEFT)) != 0
        {
            matrix[TOP_FRONT_LEFT][TOP_CENTER] += 0.5;
            matrix[TOP_FRONT_RIGHT][TOP_CENTER] += 0.5;
            if out_mask & AV_CH_BACK_LEFT != 0 {
                matrix[BACK_LEFT][TOP_CENTER] += 0.5;
                matrix[BACK_RIGHT][TOP_CENTER] += 0.5;
            } else if out_mask & AV_CH_SIDE_LEFT != 0 {
                matrix[SIDE_LEFT][TOP_CENTER] += 0.5;
                matrix[SIDE_RIGHT][TOP_CENTER] += 0.5;
            }
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][TOP_CENTER] += 0.5;
            matrix[FRONT_RIGHT][TOP_CENTER] += 0.5;
            if out_mask & AV_CH_BACK_LEFT != 0 {
                matrix[BACK_LEFT][TOP_CENTER] += 0.5;
                matrix[BACK_RIGHT][TOP_CENTER] += 0.5;
            } else if out_mask & AV_CH_SIDE_LEFT != 0 {
                matrix[SIDE_LEFT][TOP_CENTER] += 0.5;
                matrix[SIDE_RIGHT][TOP_CENTER] += 0.5;
            }
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][TOP_CENTER] += 0.5;
        } else {
            debug_assert!(false, "unaccounted top center");
        }
    }

    if unaccounted & AV_CH_BOTTOM_FRONT_CENTER != 0 {
        if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][BOTTOM_FRONT_CENTER] += 1.0;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][BOTTOM_FRONT_CENTER] += center_mix_level;
            matrix[FRONT_RIGHT][BOTTOM_FRONT_CENTER] += center_mix_level;
        } else {
            debug_assert!(false, "unaccounted bottom front center");
        }
    }

    if unaccounted & AV_CH_BOTTOM_FRONT_LEFT != 0 {
        if out_mask & AV_CH_BOTTOM_FRONT_CENTER != 0 {
            matrix[BOTTOM_FRONT_CENTER][BOTTOM_FRONT_LEFT] += M_SQRT1_2;
            matrix[BOTTOM_FRONT_CENTER][BOTTOM_FRONT_RIGHT] += M_SQRT1_2;
            if in_mask & AV_CH_BOTTOM_FRONT_CENTER != 0 {
                matrix[BOTTOM_FRONT_CENTER][BOTTOM_FRONT_CENTER] =
                    center_mix_level * 2.0f64.sqrt();
            }
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][BOTTOM_FRONT_LEFT] += 1.0;
            matrix[FRONT_RIGHT][BOTTOM_FRONT_RIGHT] += 1.0;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][BOTTOM_FRONT_LEFT] += M_SQRT1_2;
            matrix[FRONT_CENTER][BOTTOM_FRONT_RIGHT] += M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted bottom front left");
        }
    }

    if unaccounted & AV_CH_LOW_FREQUENCY != 0 {
        if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][LOW_FREQUENCY] += lfe_mix_level;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][LOW_FREQUENCY] += lfe_mix_level * M_SQRT1_2;
            matrix[FRONT_RIGHT][LOW_FREQUENCY] += lfe_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted LFE");
        }
    }

    if unaccounted & AV_CH_LOW_FREQUENCY_2 != 0 {
        if out_mask & AV_CH_LOW_FREQUENCY != 0 {
            matrix[LOW_FREQUENCY][LOW_FREQUENCY_2] += M_SQRT1_2;
        } else if out_mask & AV_CH_FRONT_CENTER != 0 {
            matrix[FRONT_CENTER][LOW_FREQUENCY_2] += lfe_mix_level;
        } else if out_mask & AV_CH_FRONT_LEFT != 0 {
            matrix[FRONT_LEFT][LOW_FREQUENCY_2] += lfe_mix_level * M_SQRT1_2;
            matrix[FRONT_RIGHT][LOW_FREQUENCY_2] += lfe_mix_level * M_SQRT1_2;
        } else {
            debug_assert!(false, "unaccounted LFE2");
        }
    }

    for i in 0..64usize {
        let mut sum = 0.0;
        let out_i = av_channel_layout_index_from_channel(out_ch_layout, i as i32);
        if out_i < 0 {
            continue;
        }
        for j in 0..64usize {
            let in_i = av_channel_layout_index_from_channel(in_ch_layout, j as i32);
            if in_i < 0 {
                continue;
            }
            if i < NUM_NAMED_CHANNELS && j < NUM_NAMED_CHANNELS {
                matrix_param[stride * out_i as usize + in_i as usize] = matrix[i][j];
            } else {
                matrix_param[stride * out_i as usize + in_i as usize] =
                    if i == j && (in_mask & out_mask & (1u64 << i)) != 0 {
                        1.0
                    } else {
                        0.0
                    };
            }
            sum += matrix_param[stride * out_i as usize + in_i as usize].abs();
        }
        maxcoef = f64::max(maxcoef, sum);
    }
    if rematrix_volume < 0.0 {
        maxcoef = -rematrix_volume;
    }
    if maxcoef > maxval || rematrix_volume < 0.0 {
        maxcoef /= maxval;
        for i in 0..SWR_CH_MAX {
            for j in 0..SWR_CH_MAX {
                matrix_param[stride * i + j] /= maxcoef;
            }
        }
    }
}

/// `swr_build_matrix2` (returns 0 or AVERROR(EINVAL)).
#[allow(clippy::too_many_arguments)]
pub fn swr_build_matrix2(
    in_layout: &AVChannelLayout,
    out_layout: &AVChannelLayout,
    center_mix_level: f64,
    surround_mix_level: f64,
    lfe_mix_level: f64,
    maxval: f64,
    rematrix_volume: f64,
    matrix_param: &mut [f64],
    stride: usize,
    matrix_encoding: i32,
) -> i32 {
    let mut in_ch_layout = AVChannelLayout::default();
    let mut out_ch_layout = AVChannelLayout::default();
    clean_layout(&mut in_ch_layout, in_layout);
    clean_layout(&mut out_ch_layout, out_layout);
    clean_downmix(&mut out_ch_layout, &in_ch_layout);
    clean_downmix(&mut in_ch_layout, &out_ch_layout);
    let mixed = av_channel_layout_subset(&in_ch_layout, u64::MAX)
        != av_channel_layout_subset(&out_ch_layout, u64::MAX);

    if !av_channel_layout_check(&in_ch_layout) || !sane_layout(&in_ch_layout, mixed) {
        return -22;
    }
    if !av_channel_layout_check(&out_ch_layout) || !sane_layout(&out_ch_layout, mixed) {
        return -22;
    }
    build_matrix(
        &in_ch_layout,
        &out_ch_layout,
        center_mix_level,
        surround_mix_level,
        lfe_mix_level,
        maxval,
        rematrix_volume,
        matrix_param,
        stride,
        matrix_encoding,
    );
    if rematrix_volume > 0.0 {
        for i in 0..SWR_CH_MAX {
            for j in 0..SWR_CH_MAX {
                matrix_param[stride * i + j] *= rematrix_volume;
            }
        }
    }
    0
}

/// `auto_matrix`.
pub fn auto_matrix(s: &mut SwrContext) -> i32 {
    let maxval: f64 = if s.rematrix_maxval > 0.0 {
        s.rematrix_maxval as f64
    } else if av_get_packed_sample_fmt(s.out_sample_fmt) < AV_SAMPLE_FMT_FLT
        || (s.user_int_sample_fmt != rustmpeg_util::AV_SAMPLE_FMT_NONE
            && av_get_packed_sample_fmt(s.user_int_sample_fmt) < AV_SAMPLE_FMT_FLT)
    {
        1.0
    } else {
        i32::MAX as f64
    };
    s.matrix = [[0.0f64; SWR_CH_MAX]; SWR_CH_MAX];
    // matrix[i][j] lives in a fixed 64-wide array; pass a flat view.
    let mut flat = vec![0.0f64; SWR_CH_MAX * SWR_CH_MAX];
    let r = swr_build_matrix2(
        &s.in_ch_layout,
        &s.out_ch_layout,
        s.clev as f64,
        s.slev as f64,
        s.lfe_mix_level as f64,
        maxval,
        s.rematrix_volume as f64,
        &mut flat,
        SWR_CH_MAX,
        s.matrix_encoding,
    );
    for i in 0..SWR_CH_MAX {
        for j in 0..SWR_CH_MAX {
            s.matrix[i][j] = flat[SWR_CH_MAX * i + j];
        }
    }
    r
}

/// `swri_rematrix_build`: build the matrix and report whether any channel
/// actually mixes (>1 source or a non-unity coefficient).
pub fn swri_rematrix_build(s: &mut SwrContext) -> Result<i32, i32> {
    let nb_in = s.used_ch_layout.nb_channels.max(0) as usize;
    let nb_out = s.out_count() as usize;
    if !s.rematrix_custom {
        let r = auto_matrix(s);
        if r != 0 {
            return Err(r);
        }
    }
    for i in 0..nb_out {
        let mut sources = 0;
        for j in 0..nb_in {
            if s.matrix[i][j] == 0.0 {
                continue;
            }
            if s.matrix[i][j] != 1.0 || sources > 0 {
                return Ok(1);
            }
            sources += 1;
        }
    }
    Ok(0)
}

/// `swri_rematrix_init`.
pub fn swri_rematrix_init(s: &mut SwrContext) -> Result<(), i32> {
    let nb_in = s.used_ch_layout.nb_channels.max(0) as usize;
    let nb_out = s.out_count() as usize;
    s.mix_any = MixAny::None;

    if !s.rematrix {
        let r = auto_matrix(s);
        if r != 0 {
            return Err(r);
        }
    }

    match s.int_sample_fmt {
        AV_SAMPLE_FMT_S16P => {
            let mut m = vec![0i32; nb_in * nb_out];
            let mut maxsum: i32 = 0;
            for i in 0..nb_out {
                let mut rem = 0.0f64;
                let mut sum = 0i32;
                for j in 0..nb_in {
                    let target = s.matrix[i][j] * 32768.0 + rem;
                    let q = crate::convert::lrintf(target as f32);
                    m[i * nb_in + j] = q;
                    rem += target - q as f64;
                    sum += q.abs();
                }
                maxsum = maxsum.max(sum);
            }
            s.native_matrix = NativeMatrix::Int(m);
            s.native_one = NativeOne::I(32768);
            s.mix_clip = maxsum > 32768;
        }
        AV_SAMPLE_FMT_FLTP => {
            let mut m = vec![0.0f32; nb_in * nb_out];
            for i in 0..nb_out {
                for j in 0..nb_in {
                    m[i * nb_in + j] = s.matrix[i][j] as f32;
                }
            }
            s.native_matrix = NativeMatrix::Float(m);
            s.native_one = NativeOne::F(1.0);
        }
        AV_SAMPLE_FMT_DBLP => {
            let mut m = vec![0.0f64; nb_in * nb_out];
            for i in 0..nb_out {
                for j in 0..nb_in {
                    m[i * nb_in + j] = s.matrix[i][j];
                }
            }
            s.native_matrix = NativeMatrix::Double(m);
            s.native_one = NativeOne::D(1.0);
        }
        AV_SAMPLE_FMT_S32P => {
            let mut m = vec![0i32; nb_in * nb_out];
            for i in 0..nb_out {
                let mut rem = 0.0f64;
                for j in 0..nb_in {
                    let target = s.matrix[i][j] * 32768.0 + rem;
                    let q = crate::convert::lrintf(target as f32);
                    m[i * nb_in + j] = q;
                    rem += target - q as f64;
                }
            }
            s.native_matrix = NativeMatrix::Int(m);
            s.native_one = NativeOne::I(32768);
        }
        _ => return Err(-22),
    }

    for i in 0..SWR_CH_MAX {
        let mut ch_in = 0usize;
        for j in 0..SWR_CH_MAX {
            let coeff = s.matrix[i][j];
            if coeff != 0.0 {
                ch_in += 1;
                s.matrix_ch[i][ch_in] = j as u8;
            }
            match s.int_sample_fmt {
                AV_SAMPLE_FMT_FLTP => s.matrix_flt[i][j] = coeff as f32,
                AV_SAMPLE_FMT_DBLP => {}
                _ => s.matrix32[i][j] = crate::convert::lrintf((coeff * 32768.0) as f32),
            }
        }
        s.matrix_ch[i][0] = ch_in as u8;
    }

    s.mix_any = get_mix_any_func(s);
    Ok(())
}

/// `get_mix_any_func`.
fn get_mix_any_func(s: &SwrContext) -> MixAny {
    use crate::channel_layout::{
        av_channel_layout_compare, AV_CH_LAYOUT_5POINT1, AV_CH_LAYOUT_5POINT1_BACK,
        AV_CH_LAYOUT_7POINT1,
    };
    let stereo = AVChannelLayout::stereo();
    let out_stereo = av_channel_layout_compare(&s.out_ch_layout, &stereo) == 0;
    let in_51 = av_channel_layout_compare(
        &s.in_ch_layout,
        &AVChannelLayout::from_mask(6, AV_CH_LAYOUT_5POINT1),
    ) == 0
        || av_channel_layout_compare(
            &s.in_ch_layout,
            &AVChannelLayout::from_mask(6, AV_CH_LAYOUT_5POINT1_BACK),
        ) == 0;
    let in_71 = av_channel_layout_compare(
        &s.in_ch_layout,
        &AVChannelLayout::from_mask(8, AV_CH_LAYOUT_7POINT1),
    ) == 0;
    if out_stereo
        && in_51
        && s.matrix[0][2] == s.matrix[1][2]
        && s.matrix[0][3] == s.matrix[1][3]
        && s.matrix[0][1] == 0.0
        && s.matrix[0][5] == 0.0
        && s.matrix[1][0] == 0.0
        && s.matrix[1][4] == 0.0
    {
        return MixAny::Mix6to2;
    }
    if out_stereo
        && in_71
        && s.matrix[0][2] == s.matrix[1][2]
        && s.matrix[0][3] == s.matrix[1][3]
        && s.matrix[0][1] == 0.0
        && s.matrix[0][5] == 0.0
        && s.matrix[1][0] == 0.0
        && s.matrix[1][4] == 0.0
        && s.matrix[0][7] == 0.0
        && s.matrix[1][6] == 0.0
    {
        return MixAny::Mix8to2;
    }
    MixAny::None
}

#[inline]
fn rd_i16(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}
#[inline]
fn rd_i32(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}
#[inline]
fn rd_f32(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}
#[inline]
fn rd_f64(b: &[u8], i: usize) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[8 * i..8 * i + 8]);
    f64::from_le_bytes(a)
}

/// `swri_rematrix`.
pub fn swri_rematrix(
    s: &mut SwrContext,
    out: &mut AudioData,
    input: &AudioData,
    len: i32,
    mustcopy: bool,
) {
    let len = len.max(0) as usize;
    if s.mix_any != MixAny::None {
        mix_any(s, out, input, len);
        return;
    }
    let out_ch = out.ch_count.max(0) as usize;
    for out_i in 0..out_ch {
        let src_count = s.matrix_ch[out_i][0] as usize;
        match src_count {
            0 => {
                if mustcopy {
                    let n = len * out.bps;
                    out.ch[out_i][..n].fill(0);
                }
            }
            1 => {
                let in_i = s.matrix_ch[out_i][1] as usize;
                if s.matrix[out_i][in_i] != 1.0 {
                    mix_1_1(s, out_i, &mut out.ch[out_i], &input.ch[in_i], in_i, len);
                } else {
                    let n = (len * out.bps).min(out.ch[out_i].len()).min(input.ch[in_i].len());
                    out.ch[out_i][..n].copy_from_slice(&input.ch[in_i][..n]);
                }
            }
            2 => {
                let in_i1 = s.matrix_ch[out_i][1] as usize;
                let in_i2 = s.matrix_ch[out_i][2] as usize;
                mix_2_1_out(
                    s,
                    out_i,
                    &mut out.ch[out_i],
                    &input.ch[in_i1],
                    &input.ch[in_i2],
                    in_i1,
                    in_i2,
                    len,
                );
            }
            _ => {
                general_mix(s, out_i, &mut out.ch[out_i], input, len);
            }
        }
    }
}

/// `mix_1_1_f` dispatch for one output channel.
fn mix_1_1(s: &SwrContext, out_i: usize, out: &mut [u8], in_: &[u8], in_i: usize, len: usize) {
    let idx = s.used_ch_layout.nb_channels.max(0) as usize * out_i + in_i;
    match (&s.native_matrix, s.int_sample_fmt) {
        (NativeMatrix::Float(c), AV_SAMPLE_FMT_FLTP) => {
            let coeff = c[idx];
            for i in 0..len {
                out[4 * i..4 * i + 4]
                    .copy_from_slice(&(coeff * rd_f32(in_, i)).to_le_bytes());
            }
        }
        (NativeMatrix::Double(c), AV_SAMPLE_FMT_DBLP) => {
            let coeff = c[idx];
            for i in 0..len {
                out[8 * i..8 * i + 8]
                    .copy_from_slice(&(coeff * rd_f64(in_, i)).to_le_bytes());
            }
        }
        (NativeMatrix::Int(c), AV_SAMPLE_FMT_S16P) => {
            let coeff = c[idx];
            for i in 0..len {
                let v = coeff.wrapping_mul(rd_i16(in_, i) as i32);
                let q = if s.mix_clip {
                    rustmpeg_util::av_clip_int16((v + 16384) >> 15)
                } else {
                    ((v + 16384) >> 15) as i16
                };
                out[2 * i..2 * i + 2].copy_from_slice(&q.to_le_bytes());
            }
        }
        (NativeMatrix::Int(c), AV_SAMPLE_FMT_S32P) => {
            let coeff = c[idx] as i64;
            for i in 0..len {
                let v = coeff.wrapping_mul(rd_i32(in_, i) as i64);
                let q = ((v + 16384) >> 15) as i32;
                out[4 * i..4 * i + 4].copy_from_slice(&q.to_le_bytes());
            }
        }
        _ => {}
    }
}

/// `mix_2_1_f` dispatch for rematrix (dither uses its own copy).
#[allow(clippy::too_many_arguments)]
fn mix_2_1_out(
    s: &SwrContext,
    out_i: usize,
    out: &mut [u8],
    in1: &[u8],
    in2: &[u8],
    in_i1: usize,
    in_i2: usize,
    len: usize,
) {
    let base = s.used_ch_layout.nb_channels.max(0) as usize * out_i;
    let (idx1, idx2) = (base + in_i1, base + in_i2);
    match (&s.native_matrix, s.int_sample_fmt) {
        (NativeMatrix::Float(c), AV_SAMPLE_FMT_FLTP) => {
            let (c1, c2) = (c[idx1], c[idx2]);
            for i in 0..len {
                let v = c1 * rd_f32(in1, i) + c2 * rd_f32(in2, i);
                out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        (NativeMatrix::Double(c), AV_SAMPLE_FMT_DBLP) => {
            let (c1, c2) = (c[idx1], c[idx2]);
            for i in 0..len {
                let v = c1 * rd_f64(in1, i) + c2 * rd_f64(in2, i);
                out[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        (NativeMatrix::Int(c), AV_SAMPLE_FMT_S16P) => {
            let (c1, c2) = (c[idx1], c[idx2]);
            for i in 0..len {
                let v = c1
                    .wrapping_mul(rd_i16(in1, i) as i32)
                    .wrapping_add(c2.wrapping_mul(rd_i16(in2, i) as i32));
                let q = ((v + 16384) >> 15) as i16;
                out[2 * i..2 * i + 2].copy_from_slice(&q.to_le_bytes());
            }
        }
        (NativeMatrix::Int(c), AV_SAMPLE_FMT_S32P) => {
            let (c1, c2) = (c[idx1] as i64, c[idx2] as i64);
            for i in 0..len {
                let v = c1
                    .wrapping_mul(rd_i32(in1, i) as i64)
                    .wrapping_add(c2.wrapping_mul(rd_i32(in2, i) as i64));
                let q = ((v + 16384) >> 15) as i32;
                out[4 * i..4 * i + 4].copy_from_slice(&q.to_le_bytes());
            }
        }
        _ => {}
    }
}

/// General path for >2 sources (literal C, including its int16_t casts for
/// the integer formats).
fn general_mix(s: &mut SwrContext, out_i: usize, out: &mut [u8], input: &AudioData, len: usize) {
    let nsources = s.matrix_ch[out_i][0] as usize;
    match s.int_sample_fmt {
        AV_SAMPLE_FMT_FLTP => {
            for i in 0..len {
                let mut v = 0.0f32;
                for j in 0..nsources {
                    let in_i = s.matrix_ch[out_i][1 + j] as usize;
                    v += rd_f32(&input.ch[in_i], i) * s.matrix_flt[out_i][in_i];
                }
                out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        AV_SAMPLE_FMT_DBLP => {
            for i in 0..len {
                let mut v = 0.0f64;
                for j in 0..nsources {
                    let in_i = s.matrix_ch[out_i][1 + j] as usize;
                    v += rd_f64(&input.ch[in_i], i) * s.matrix[out_i][in_i];
                }
                out[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => {
            // C casts the planes to int16_t regardless of S16P/S32P and
            // stores int16_t back; replicate literally.
            for i in 0..len {
                let mut v: i32 = 0;
                for j in 0..nsources {
                    let in_i = s.matrix_ch[out_i][1 + j] as usize;
                    v = v.wrapping_add(
                        (rd_i16(&input.ch[in_i], i) as i32)
                            .wrapping_mul(s.matrix32[out_i][in_i]),
                    );
                }
                out[2 * i..2 * i + 2].copy_from_slice(&(((v + 16384) >> 15) as i16).to_le_bytes());
            }
        }
    }
}

/// `mix_any_f` (mix6to2 / mix8to2) per format.
fn mix_any(s: &SwrContext, out: &mut AudioData, input: &AudioData, len: usize) {
    let six = s.mix_any == MixAny::Mix6to2;
    let stride = if six { 6 } else { 8 };
    match s.int_sample_fmt {
        AV_SAMPLE_FMT_FLTP => {
            let coeffs: Vec<f32> = match &s.native_matrix {
                NativeMatrix::Float(c) => c.clone(),
                _ => return,
            };
            for i in 0..len {
                let t = rd_f32(&input.ch[2], i) * coeffs[0 * stride + 2]
                    + rd_f32(&input.ch[3], i) * coeffs[0 * stride + 3];
                let o0 = t
                    + rd_f32(&input.ch[0], i) * coeffs[0 * stride + 0]
                    + rd_f32(&input.ch[4], i) * coeffs[0 * stride + 4]
                    + if six {
                        0.0
                    } else {
                        rd_f32(&input.ch[6], i) * coeffs[0 * stride + 6]
                    };
                let o1 = t
                    + rd_f32(&input.ch[1], i) * coeffs[1 * stride + 1]
                    + rd_f32(&input.ch[5], i) * coeffs[1 * stride + 5]
                    + if six {
                        0.0
                    } else {
                        rd_f32(&input.ch[7], i) * coeffs[1 * stride + 7]
                    };
                out.ch[0][4 * i..4 * i + 4].copy_from_slice(&o0.to_le_bytes());
                out.ch[1][4 * i..4 * i + 4].copy_from_slice(&o1.to_le_bytes());
            }
        }
        AV_SAMPLE_FMT_S16P => {
            let coeffs: Vec<i32> = match &s.native_matrix {
                NativeMatrix::Int(c) => c.clone(),
                _ => return,
            };
            for i in 0..len {
                let t = (rd_i16(&input.ch[2], i) as i32)
                    .wrapping_mul(coeffs[0 * stride + 2])
                    .wrapping_add((rd_i16(&input.ch[3], i) as i32).wrapping_mul(coeffs[0 * stride + 3]));
                let o0 = t
                    .wrapping_add((rd_i16(&input.ch[0], i) as i32).wrapping_mul(coeffs[0 * stride + 0]))
                    .wrapping_add((rd_i16(&input.ch[4], i) as i32).wrapping_mul(coeffs[0 * stride + 4]))
                    .wrapping_add(if six {
                        0
                    } else {
                        (rd_i16(&input.ch[6], i) as i32).wrapping_mul(coeffs[0 * stride + 6])
                    });
                let o1 = t
                    .wrapping_add((rd_i16(&input.ch[1], i) as i32).wrapping_mul(coeffs[1 * stride + 1]))
                    .wrapping_add((rd_i16(&input.ch[5], i) as i32).wrapping_mul(coeffs[1 * stride + 5]))
                    .wrapping_add(if six {
                        0
                    } else {
                        (rd_i16(&input.ch[7], i) as i32).wrapping_mul(coeffs[1 * stride + 7])
                    });
                out.ch[0][2 * i..2 * i + 2].copy_from_slice(&(((o0 + 16384) >> 15) as i16).to_le_bytes());
                out.ch[1][2 * i..2 * i + 2].copy_from_slice(&(((o1 + 16384) >> 15) as i16).to_le_bytes());
            }
        }
        AV_SAMPLE_FMT_DBLP => {
            let coeffs: Vec<f64> = match &s.native_matrix {
                NativeMatrix::Double(c) => c.clone(),
                _ => return,
            };
            for i in 0..len {
                let t = rd_f64(&input.ch[2], i) * coeffs[0 * stride + 2]
                    + rd_f64(&input.ch[3], i) * coeffs[0 * stride + 3];
                let o0 = t
                    + rd_f64(&input.ch[0], i) * coeffs[0 * stride + 0]
                    + rd_f64(&input.ch[4], i) * coeffs[0 * stride + 4]
                    + if six {
                        0.0
                    } else {
                        rd_f64(&input.ch[6], i) * coeffs[0 * stride + 6]
                    };
                let o1 = t
                    + rd_f64(&input.ch[1], i) * coeffs[1 * stride + 1]
                    + rd_f64(&input.ch[5], i) * coeffs[1 * stride + 5]
                    + if six {
                        0.0
                    } else {
                        rd_f64(&input.ch[7], i) * coeffs[1 * stride + 7]
                    };
                out.ch[0][8 * i..8 * i + 8].copy_from_slice(&o0.to_le_bytes());
                out.ch[1][8 * i..8 * i + 8].copy_from_slice(&o1.to_le_bytes());
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::SwrContext;
    use rustmpeg_util::{AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16};

    fn ctx(in_layout: AVChannelLayout, out_layout: AVChannelLayout) -> SwrContext {
        let mut s = SwrContext::new();
        s.in_sample_fmt = AV_SAMPLE_FMT_S16;
        s.out_sample_fmt = AV_SAMPLE_FMT_FLT;
        s.in_sample_rate = 48000;
        s.out_sample_rate = 48000;
        s.user_in_chlayout = in_layout;
        s.user_out_chlayout = out_layout;
        s
    }

    #[test]
    fn mono_to_stereo_matrix() {
        let mut s = ctx(AVChannelLayout::mono(), AVChannelLayout::stereo());
        s.init().unwrap();
        // FC -> FL/FR uses the double M_SQRT1_2 constant directly. The
        // matrix is indexed by layout indices: mono's only channel is 0.
        assert_eq!(s.matrix[0][0], M_SQRT1_2);
        assert_eq!(s.matrix[1][0], M_SQRT1_2);
    }

    #[test]
    fn stereo_to_mono_matrix() {
        let mut s = ctx(AVChannelLayout::stereo(), AVChannelLayout::mono());
        s.init().unwrap();
        assert_eq!(s.matrix[0][0], M_SQRT1_2);
        assert_eq!(s.matrix[0][1], M_SQRT1_2);
    }

    #[test]
    fn fiftyone_to_stereo_matrix_and_normalization() {
        let l51 = AVChannelLayout::from_mask(6, crate::channel_layout::AV_CH_LAYOUT_5POINT1_BACK);
        // float output: maxval = INT_MAX, no normalization.
        let mut s = ctx(l51.clone(), AVChannelLayout::stereo());
        s.init().unwrap();
        let clev = std::f32::consts::FRAC_1_SQRT_2 as f64;
        assert_eq!(s.matrix[0][0], 1.0);
        assert_eq!(s.matrix[0][2], clev);
        assert_eq!(s.matrix[0][4], clev);
        assert_eq!(s.matrix[1][2], clev);
        assert_eq!(s.matrix[1][5], clev);
        // S16 output: maxval = 1.0 -> row sums normalized to 1.
        let mut s = ctx(l51, AVChannelLayout::stereo());
        s.out_sample_fmt = AV_SAMPLE_FMT_S16;
        s.init().unwrap();
        let row: f64 = s.matrix[0][..6].iter().map(|v| v.abs()).sum();
        assert!((row - 1.0).abs() < 1e-6, "row sum {row}");
    }

    #[test]
    fn fltp_native_matrix_is_float() {
        let mut s = ctx(AVChannelLayout::mono(), AVChannelLayout::stereo());
        s.out_sample_fmt = AV_SAMPLE_FMT_FLTP;
        s.init().unwrap();
        match &s.native_matrix {
            NativeMatrix::Float(v) => {
                // nb_in = 1: native index = out_i * nb_in + in_i = 0.
                assert_eq!(v[0], std::f32::consts::FRAC_1_SQRT_2);
                assert_eq!(v[1], std::f32::consts::FRAC_1_SQRT_2);
            }
            other => panic!("unexpected native matrix {other:?}"),
        }
    }
}