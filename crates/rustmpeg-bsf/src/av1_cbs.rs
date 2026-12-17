//! AV1 Coded Bitstream support (`libavcodec/cbs_av1.c`,
//! `libavcodec/cbs_av1_syntax_template.c`, release/9.1), as needed by the
//! `av1_frame_merge`, `av1_frame_split` and `av1_metadata` filters.
//!
//! The read side (sequence header, color config, full uncompressed frame
//! header including tile info, segmentation, loop filter, CDEF, loop
//! restoration, global motion and film grain) is the same port that already
//! lives in `rustmpeg-codecs-video`'s AV1 decoder (`CbsAv1Context`); it is
//! copied here so the bsf crate stays self-contained.  On top of it this
//! module adds the fragment/OBU layer (`cbs_av1_split_fragment`, OBU header
//! read/write, leb128) and the sequence-header writer used by
//! `av1_metadata`.
//!
//! The write side is only implemented for the sequence header (the one OBU
//! `av1_metadata` edits); every other OBU is carried through as raw bytes,
//! which is byte-identical to the C read/write round trip for valid streams
//! (verified against the oracle).

#![allow(dead_code, unused_variables, unused_assignments, unused_mut)]

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_util::AVERROR_INVALIDDATA;
pub const AV1_MAX_OPERATING_POINTS: usize = 32;
pub const AV1_MAX_TILE_WIDTH: usize = 4096;
pub const AV1_MAX_TILE_AREA: usize = 4096 * 2304;
pub const AV1_MAX_TILE_ROWS: usize = 64;
pub const AV1_MAX_TILE_COLS: usize = 64;
pub const AV1_NUM_REF_FRAMES: usize = 8;
pub const AV1_REFS_PER_FRAME: usize = 7;
pub const AV1_TOTAL_REFS_PER_FRAME: usize = 8;
pub const AV1_PRIMARY_REF_NONE: usize = 7;
pub const AV1_MAX_SEGMENTS: usize = 8;
pub const AV1_SEG_LVL_MAX: usize = 8;
pub const AV1_SUPERRES_NUM: i32 = 8;
pub const AV1_SUPERRES_DENOM_MIN: i32 = 9;
pub const AV1_INTERPOLATION_FILTER_SWITCHABLE: u8 = 4;
pub const AV1_WARPEDMODEL_PREC_BITS: i32 = 16;
pub const AV1_WARP_PARAM_REDUCE_BITS: u32 = 6;
pub const AV1_DIV_LUT_BITS: u32 = 8;
pub const AV1_DIV_LUT_PREC_BITS: u32 = 14;
pub const AV1_DIV_LUT_NUM: usize = 257;
pub const AV1_MAX_LOOP_FILTER: u8 = 63;

pub const AV1_GM_ABS_ALPHA_BITS: u32 = 12;
pub const AV1_GM_ALPHA_PREC_BITS: u32 = 15;
pub const AV1_GM_ABS_TRANS_ONLY_BITS: u32 = 9;
pub const AV1_GM_TRANS_ONLY_PREC_BITS: u32 = 3;
pub const AV1_GM_ABS_TRANS_BITS: u32 = 12;
pub const AV1_GM_TRANS_PREC_BITS: u32 = 6;

pub const AV1_WARP_MODEL_IDENTITY: u8 = 0;
pub const AV1_WARP_MODEL_TRANSLATION: u8 = 1;
pub const AV1_WARP_MODEL_ROTZOOM: u8 = 2;
pub const AV1_WARP_MODEL_AFFINE: u8 = 3;

// OBU types (section 6.2.2).
pub const AV1_OBU_SEQUENCE_HEADER: u8 = 1;
pub const AV1_OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const AV1_OBU_FRAME_HEADER: u8 = 3;
pub const AV1_OBU_TILE_GROUP: u8 = 4;
pub const AV1_OBU_METADATA: u8 = 5;
pub const AV1_OBU_FRAME: u8 = 6;
pub const AV1_OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const AV1_OBU_TILE_LIST: u8 = 8;
pub const AV1_OBU_PADDING: u8 = 15;

// Metadata types (section 6.7.1).
pub const AV1_METADATA_TYPE_HDR_CLL: u64 = 1;
pub const AV1_METADATA_TYPE_HDR_MDCV: u64 = 2;
pub const AV1_METADATA_TYPE_SCALABILITY: u64 = 3;
pub const AV1_METADATA_TYPE_ITUT_T35: u64 = 4;
pub const AV1_METADATA_TYPE_TIMECODE: u64 = 5;

// Frame types (section 6.8.2).
pub const AV1_FRAME_KEY: u8 = 0;
pub const AV1_FRAME_INTER: u8 = 1;
pub const AV1_FRAME_INTRA_ONLY: u8 = 2;
pub const AV1_FRAME_SWITCH: u8 = 3;

// Reference frame names (section 6.10.24).
pub const AV1_REF_FRAME_NONE: i32 = -1;
pub const AV1_REF_FRAME_INTRA: usize = 0;
pub const AV1_REF_FRAME_LAST: usize = 1;
pub const AV1_REF_FRAME_LAST2: usize = 2;
pub const AV1_REF_FRAME_LAST3: usize = 3;
pub const AV1_REF_FRAME_GOLDEN: usize = 4;
pub const AV1_REF_FRAME_BWDREF: usize = 5;
pub const AV1_REF_FRAME_ALTREF2: usize = 6;
pub const AV1_REF_FRAME_ALTREF: usize = 7;

// Segment feature levels (section 6.10.11).
pub const AV1_SEG_LVL_ALT_Q: usize = 0;
pub const AV1_SEG_LVL_ALT_LF_Y_V: usize = 1;
pub const AV1_SEG_LVL_ALT_LF_Y_H: usize = 2;
pub const AV1_SEG_LVL_ALT_LF_U: usize = 3;
pub const AV1_SEG_LVL_ALT_LF_V: usize = 4;
pub const AV1_SEG_LVL_REF_FRAME: usize = 5;
pub const AV1_SEG_LVL_SKIP: usize = 6;
pub const AV1_SEG_LVL_GLOBAL_MV: usize = 7;

pub const AV1_SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
pub const AV1_SELECT_INTEGER_MV: u8 = 2;

// Restoration types (section 6.10.15).
pub const AV1_RESTORE_NONE: u8 = 0;
pub const AV1_RESTORE_WIENER: u8 = 1;
pub const AV1_RESTORE_SGRPROJ: u8 = 2;
pub const AV1_RESTORE_SWITCHABLE: u8 = 3;

// TX modes (section 6.8.21).
pub const AV1_ONLY_4X4: u8 = 0;
pub const AV1_TX_MODE_LARGEST: u8 = 1;
pub const AV1_TX_MODE_SELECT: u8 = 2;

// Chroma sample position (section 6.4.2).
pub const AV1_CSP_UNKNOWN: u8 = 0;
pub const AV1_CSP_VERTICAL: u8 = 1;
pub const AV1_CSP_COLOCATED: u8 = 2;

// ============================================================================
// OBU parsing (av1_parse.h)
// ============================================================================

/// One OBU extracted from a packet (AV1OBU).
#[derive(Clone, Copy, Debug, Default)]
pub struct Av1Obu {
    /// Size of payload.
    pub size: usize,
    /// Offset of payload within the packet.
    pub data_offset: usize,
    /// Size, in bits, of just the data, excluding trailing_one_bit and
    /// trailing padding.
    pub size_bits: i32,
    /// Size of the entire OBU including header.
    pub raw_size: usize,
    /// Offset of the OBU within the packet.
    pub raw_offset: usize,
    pub obu_type: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
}

/// `parse_obu_header` (av1_parse.h): returns `(consumed, obu_size, start_pos,
/// type, temporal_id, spatial_id)`.
fn parse_obu_header(buf: &[u8], buf_size: usize) -> Result<(usize, i64, usize, u8, u8, u8), i32> {
    let mut gb = GetBitContext::init_get_bits(&buf[..buf_size.min(2 + 8)]);
    if gb.get_bits1() != 0 {
        // obu_forbidden_bit
        return Err(AVERROR_INVALIDDATA);
    }
    let obu_type = gb.get_bits(4) as u8;
    let extension_flag = gb.get_bits1();
    let has_size_flag = gb.get_bits1();
    gb.skip_bits1(); // obu_reserved_1bit

    let (temporal_id, spatial_id) = if extension_flag != 0 {
        let t = gb.get_bits(3) as u8;
        let s = gb.get_bits(2) as u8;
        gb.skip_bits(3); // extension_header_reserved_3bits
        (t, s)
    } else {
        (0, 0)
    };

    let obu_size: i64 = if has_size_flag != 0 {
        read_leb128(&mut gb)? as i64
    } else {
        buf_size as i64 - 1 - extension_flag as i64
    };

    if gb.bits_left() < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start_pos = (gb.get_bits_count() / 8) as usize;
    let size = obu_size + start_pos as i64;
    if size > buf_size as i64 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((
        size as usize,
        obu_size,
        start_pos,
        obu_type,
        temporal_id,
        spatial_id,
    ))
}

/// `get_obu_bit_length` (av1_parse.h).
fn get_obu_bit_length(buf: &[u8], size: usize, obu_type: u8) -> i32 {
    if obu_type == AV1_OBU_TILE_GROUP || obu_type == AV1_OBU_TILE_LIST || obu_type == AV1_OBU_FRAME
    {
        if size > i32::MAX as usize / 8 {
            return -(34); // AVERROR(ERANGE)
        }
        return (size * 8) as i32;
    }
    let mut size = size;
    while size > 0 && buf[size - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return 0;
    }
    let v = buf[size - 1];
    if size > i32::MAX as usize / 8 {
        return -(34);
    }
    let mut bits = (size * 8) as i32;
    if v != 0 {
        bits -= v.trailing_zeros() as i32 + 1;
    }
    bits
}

/// `ff_av1_packet_split` (av1_parse.c).
fn av1_packet_split(buf: &[u8]) -> Result<Vec<Av1Obu>, i32> {
    let mut obus = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let (consumed, obu_size, start_pos, obu_type, temporal_id, spatial_id) =
            parse_obu_header(&buf[pos..], buf.len() - pos)?;
        let mut obu = Av1Obu {
            size: obu_size as usize,
            data_offset: pos + start_pos,
            raw_offset: pos,
            raw_size: consumed,
            obu_type,
            temporal_id,
            spatial_id,
            size_bits: 0,
        };
        obu.size_bits = get_obu_bit_length(&buf[obu.data_offset..], obu.size, obu.obu_type);
        if obu.size_bits < 0
            || (obu.size_bits == 0
                && obu.obu_type != AV1_OBU_TEMPORAL_DELIMITER
                && obu.obu_type != AV1_OBU_PADDING)
        {
            // Invalid OBU, skipping (matches av1_parse.c).
            pos += consumed;
            continue;
        }
        obus.push(obu);
        pos += consumed;
    }
    Ok(obus)
}

/// `get_leb128` (get_bits.h).
fn read_leb128(gb: &mut GetBitContext) -> Result<u32, i32> {
    let mut value: u64 = 0;
    for i in 0..8 {
        if gb.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let byte = gb.get_bits(8);
        value |= ((byte & 0x7f) as u64) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    if value > u32::MAX as u64 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value as u32)
}

// ============================================================================
// Header data structures (cbs_av1.h)
// ============================================================================

#[derive(Clone, Default, Debug)]
pub struct ColorConfig {
    pub high_bitdepth: u8,
    pub twelve_bit: u8,
    pub mono_chrome: u8,
    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: u8,
}

#[derive(Clone, Default, Debug)]
pub struct TimingInfo {
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    pub equal_picture_interval: u8,
    pub num_ticks_per_picture_minus_1: u32,
}

#[derive(Clone, Default, Debug)]
pub struct DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub num_units_in_decoding_tick: u32,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
}

#[derive(Clone, Default, Debug)]
pub struct SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: u8,
    pub reduced_still_picture_header: u8,
    pub timing_info_present_flag: u8,
    pub decoder_model_info_present_flag: u8,
    pub initial_display_delay_present_flag: u8,
    pub operating_points_cnt_minus_1: u8,
    pub timing_info: TimingInfo,
    pub decoder_model_info: DecoderModelInfo,
    pub operating_point_idc: [u16; AV1_MAX_OPERATING_POINTS],
    pub seq_level_idx: [u8; AV1_MAX_OPERATING_POINTS],
    pub seq_tier: [u8; AV1_MAX_OPERATING_POINTS],
    pub decoder_model_present_for_this_op: [u8; AV1_MAX_OPERATING_POINTS],
    pub decoder_buffer_delay: [u32; AV1_MAX_OPERATING_POINTS],
    pub encoder_buffer_delay: [u32; AV1_MAX_OPERATING_POINTS],
    pub low_delay_mode_flag: [u8; AV1_MAX_OPERATING_POINTS],
    pub initial_display_delay_present_for_this_op: [u8; AV1_MAX_OPERATING_POINTS],
    pub initial_display_delay_minus_1: [u8; AV1_MAX_OPERATING_POINTS],
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u16,
    pub max_frame_height_minus_1: u16,
    pub frame_id_numbers_present_flag: u8,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub use_128x128_superblock: u8,
    pub enable_filter_intra: u8,
    pub enable_intra_edge_filter: u8,
    pub enable_interintra_compound: u8,
    pub enable_masked_compound: u8,
    pub enable_warped_motion: u8,
    pub enable_dual_filter: u8,
    pub enable_order_hint: u8,
    pub enable_jnt_comp: u8,
    pub enable_ref_frame_mvs: u8,
    pub seq_choose_screen_content_tools: u8,
    pub seq_force_screen_content_tools: u8,
    pub seq_choose_integer_mv: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits_minus_1: u8,
    pub enable_superres: u8,
    pub enable_cdef: u8,
    pub enable_restoration: u8,
    pub color_config: ColorConfig,
    pub film_grain_params_present: u8,
}

impl SequenceHeader {
    pub fn order_hint_bits(&self) -> u8 {
        if self.enable_order_hint != 0 {
            self.order_hint_bits_minus_1 + 1
        } else {
            0
        }
    }
}

#[derive(Clone, Default, Debug)]
pub struct FilmGrainParams {
    pub apply_grain: u8,
    pub grain_seed: u16,
    pub update_grain: u8,
    pub film_grain_params_ref_idx: u8,
    pub num_y_points: u8,
    pub point_y_value: [u8; 14],
    pub point_y_scaling: [u8; 14],
    pub chroma_scaling_from_luma: u8,
    pub num_cb_points: u8,
    pub point_cb_value: [u8; 10],
    pub point_cb_scaling: [u8; 10],
    pub num_cr_points: u8,
    pub point_cr_value: [u8; 10],
    pub point_cr_scaling: [u8; 10],
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeffs_y_plus_128: [u8; 24],
    pub ar_coeffs_cb_plus_128: [u8; 25],
    pub ar_coeffs_cr_plus_128: [u8; 25],
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub overlap_flag: u8,
    pub clip_to_restricted_range: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct TileSb([u8; AV1_MAX_TILE_COLS]);

impl Default for TileSb {
    fn default() -> Self {
        TileSb([0; AV1_MAX_TILE_COLS])
    }
}

impl std::ops::Index<usize> for TileSb {
    type Output = u8;
    #[inline]
    fn index(&self, i: usize) -> &u8 {
        &self.0[i]
    }
}

impl std::ops::IndexMut<usize> for TileSb {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut u8 {
        &mut self.0[i]
    }
}

#[derive(Clone, Default, Debug)]
pub struct FrameHeader {
    pub show_existing_frame: u8,
    pub frame_to_show_map_idx: u8,
    pub frame_presentation_time: u32,
    pub display_frame_id: u32,
    pub frame_type: u8,
    pub show_frame: u8,
    pub showable_frame: u8,
    pub error_resilient_mode: u8,
    pub disable_cdf_update: u8,
    pub allow_screen_content_tools: u8,
    pub force_integer_mv: u8,
    pub current_frame_id: u32,
    pub frame_size_override_flag: u8,
    pub order_hint: u8,
    pub buffer_removal_time_present_flag: u8,
    pub buffer_removal_time: [u32; AV1_MAX_OPERATING_POINTS],
    pub primary_ref_frame: u8,
    pub frame_width_minus_1: u16,
    pub frame_height_minus_1: u16,
    pub use_superres: u8,
    pub coded_denom: u8,
    pub render_and_frame_size_different: u8,
    pub render_width_minus_1: u16,
    pub render_height_minus_1: u16,
    pub found_ref: [u8; AV1_REFS_PER_FRAME],
    pub refresh_frame_flags: u8,
    pub allow_intrabc: u8,
    pub ref_order_hint: [u8; AV1_NUM_REF_FRAMES],
    pub frame_refs_short_signaling: u8,
    pub last_frame_idx: u8,
    pub golden_frame_idx: u8,
    pub ref_frame_idx: [i8; AV1_REFS_PER_FRAME],
    pub delta_frame_id_minus1: [u32; AV1_REFS_PER_FRAME],
    pub allow_high_precision_mv: u8,
    pub is_filter_switchable: u8,
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: u8,
    pub use_ref_frame_mvs: u8,
    pub disable_frame_end_update_cdf: u8,
    pub uniform_tile_spacing_flag: u8,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub tile_start_col_sb: TileSb,
    pub tile_start_row_sb: TileSb,
    pub width_in_sbs_minus_1: TileSb,
    pub height_in_sbs_minus_1: TileSb,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus1: u8,
    pub tile_cols: u16,
    pub tile_rows: u16,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub diff_uv_delta: u8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: u8,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
    pub segmentation_enabled: u8,
    pub segmentation_update_map: u8,
    pub segmentation_temporal_update: u8,
    pub segmentation_update_data: u8,
    pub feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub delta_q_present: u8,
    pub delta_q_res: u8,
    pub delta_lf_present: u8,
    pub delta_lf_res: u8,
    pub delta_lf_multi: u8,
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: u8,
    pub loop_filter_delta_update: u8,
    pub update_ref_delta: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub update_mode_delta: [u8; 2],
    pub loop_filter_mode_deltas: [i8; 2],
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; 8],
    pub cdef_y_sec_strength: [u8; 8],
    pub cdef_uv_pri_strength: [u8; 8],
    pub cdef_uv_sec_strength: [u8; 8],
    pub lr_type: [u8; 3],
    pub lr_unit_shift: u8,
    pub lr_uv_shift: u8,
    pub tx_mode: u8,
    pub reference_select: u8,
    pub skip_mode_present: u8,
    pub allow_warped_motion: u8,
    pub reduced_tx_set: u8,
    pub is_global: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub is_rot_zoom: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub is_translation: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_params: [[u32; 6]; AV1_TOTAL_REFS_PER_FRAME],
    pub film_grain: FilmGrainParams,
}

/// `AV1ReferenceFrameState` (cbs_av1.h): reference metadata kept while
/// parsing frame headers.
#[derive(Clone, Default)]
pub struct ReferenceFrameState {
    pub valid: bool,
    pub frame_id: u32,
    pub upscaled_width: i32,
    pub frame_width: i32,
    pub frame_height: i32,
    pub render_width: i32,
    pub render_height: i32,
    pub frame_type: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub bit_depth: u8,
    pub order_hint: u8,
    pub saved_order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],
    pub feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
}

/// `CodedBitstreamAV1Context`: parsing state shared across OBUs.
#[derive(Default)]
pub struct CbsAv1Context {
    pub seen_frame_header: bool,
    pub frame_header: Vec<u8>,
    pub frame_header_size: usize,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub operating_point_idc: u16,
    pub bit_depth: u8,
    pub order_hint: u8,
    pub frame_width: i32,
    pub frame_height: i32,
    pub upscaled_width: i32,
    pub render_width: i32,
    pub render_height: i32,
    pub num_planes: u8,
    pub coded_lossless: bool,
    pub all_lossless: bool,
    pub tile_cols: u16,
    pub tile_rows: u16,
    pub tile_num: u16,
    pub order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub ref_frame_sign_bias: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub refs: [ReferenceFrameState; AV1_NUM_REF_FRAMES],
    pub operating_point: usize,
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],
    pub feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
}

// ============================================================================
// Bit reader helpers (get_bits.h / cbs_av1.c)
// ============================================================================

#[inline]
fn need(gb: &GetBitContext, n: i32) -> Result<(), i32> {
    if gb.bits_left() < n {
        Err(AVERROR_INVALIDDATA)
    } else {
        Ok(())
    }
}

#[inline]
fn read_unsigned(gb: &mut GetBitContext, n: i32) -> Result<u32, i32> {
    need(gb, n)?;
    Ok(gb.get_bits(n))
}

#[inline]
fn read_signed(gb: &mut GetBitContext, n: i32) -> Result<i32, i32> {
    need(gb, n)?;
    Ok(gb.get_sbits(n))
}

/// `av_log2` for 32-bit integers (floor log2).  av_log2(0) is undefined in C;
/// callers here never pass 0.
#[inline]
fn av_log2(v: u32) -> u32 {
    debug_assert!(v > 0);
    31 - v.leading_zeros()
}

#[inline]
fn clip_u32(v: i32, lo: i32, hi: i32) -> i32 {
    v.max(lo).min(hi)
}

/// `cbs_av1_read_uvlc`.
fn read_uvlc(gb: &mut GetBitContext) -> Result<u32, i32> {
    let mut zeroes = 0u32;
    while zeroes < 32 {
        need(gb, 1)?;
        if gb.get_bits1() != 0 {
            break;
        }
        zeroes += 1;
    }
    if zeroes >= 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    need(gb, zeroes as i32)?;
    let bits_value = gb.get_bits_long(zeroes as i32);
    Ok(bits_value + (1u32 << zeroes) - 1)
}

/// `cbs_av1_read_ns`.
fn read_ns(gb: &mut GetBitContext, n: u32) -> Result<u32, i32> {
    debug_assert!(n > 0);
    let w = av_log2(n) + 1;
    let m = (1u32 << w) - n;
    need(gb, w as i32)?;
    let v = if w > 1 { gb.get_bits(w as i32 - 1) } else { 0 };
    if v < m {
        Ok(v)
    } else {
        let extra_bit = gb.get_bits1();
        Ok((v << 1) - m + extra_bit)
    }
}

/// `cbs_av1_read_increment`.
fn read_increment(gb: &mut GetBitContext, range_min: u32, range_max: u32) -> Result<u32, i32> {
    debug_assert!(range_min <= range_max && range_max - range_min < 32);
    let mut value = range_min;
    while value < range_max {
        need(gb, 1)?;
        if gb.get_bits1() != 0 {
            value += 1;
        } else {
            break;
        }
    }
    Ok(value)
}

/// `cbs_av1_read_subexp`.
fn read_subexp(gb: &mut GetBitContext, range_max: u32) -> Result<u32, i32> {
    debug_assert!(range_max > 0);
    let max_len = av_log2(range_max - 1) - 3;
    let len = read_increment(gb, 0, max_len)?;
    let (range_bits, range_offset) = if len != 0 {
        (2 + len, 1u32 << (2 + len))
    } else {
        (3, 0)
    };
    let mut value = if len < max_len {
        read_unsigned(gb, range_bits as i32)?
    } else {
        read_ns(gb, range_max - range_offset)?
    };
    value += range_offset;
    Ok(value)
}

/// `cbs_av1_tile_log2`.
fn tile_log2(blksize: i32, target: i32) -> i32 {
    let mut k = 0;
    while (blksize << k) < target {
        k += 1;
    }
    k
}

/// `cbs_av1_get_relative_dist`.
fn get_relative_dist(seq: &SequenceHeader, a: u32, b: u32) -> i32 {
    if seq.enable_order_hint == 0 {
        return 0;
    }
    let mut diff = a.wrapping_sub(b);
    let m = 1u32 << seq.order_hint_bits_minus_1;
    diff = (diff & (m - 1)).wrapping_sub(diff & m);
    diff as i32
}

// ============================================================================
// Header parsing (cbs_av1_syntax_template.c)
// ============================================================================

#[inline]
fn read_range(gb: &mut GetBitContext, n: i32, min: u32, max: u32) -> Result<u32, i32> {
    let v = read_unsigned(gb, n)?;
    if v < min || v > max {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(v)
}

impl CbsAv1Context {
    /// `color_config` (cbs_av1_syntax_template.c).
    fn read_color_config(
        &mut self,
        gb: &mut GetBitContext,
        cc: &mut ColorConfig,
        seq_profile: u8,
    ) -> Result<(), i32> {
        cc.high_bitdepth = gb.get_bits1() as u8;
        if seq_profile == 2 && cc.high_bitdepth != 0 {
            cc.twelve_bit = gb.get_bits1() as u8;
            self.bit_depth = if cc.twelve_bit != 0 { 12 } else { 10 };
        } else {
            self.bit_depth = if cc.high_bitdepth != 0 { 10 } else { 8 };
        }

        if seq_profile == 1 {
            cc.mono_chrome = 0;
        } else {
            cc.mono_chrome = gb.get_bits1() as u8;
        }
        self.num_planes = if cc.mono_chrome != 0 { 1 } else { 3 };

        cc.color_description_present_flag = gb.get_bits1() as u8;
        if cc.color_description_present_flag != 0 {
            cc.color_primaries = gb.get_bits(8) as u8;
            cc.transfer_characteristics = gb.get_bits(8) as u8;
            cc.matrix_coefficients = gb.get_bits(8) as u8;
        } else {
            cc.color_primaries = 2; // AVCOL_PRI_UNSPECIFIED
            cc.transfer_characteristics = 2; // AVCOL_TRC_UNSPECIFIED
            cc.matrix_coefficients = 2; // AVCOL_SPC_UNSPECIFIED
        }

        if cc.mono_chrome != 0 {
            cc.color_range = gb.get_bits1() as u8;
            cc.subsampling_x = 1;
            cc.subsampling_y = 1;
            cc.chroma_sample_position = AV1_CSP_UNKNOWN;
            cc.separate_uv_delta_q = 0;
        } else if cc.color_primaries == 1
            && cc.transfer_characteristics == 13
            && cc.matrix_coefficients == 0
        {
            // BT.709 / sRGB / identity
            cc.color_range = 1;
            cc.subsampling_x = 0;
            cc.subsampling_y = 0;
            cc.separate_uv_delta_q = gb.get_bits1() as u8;
        } else {
            cc.color_range = gb.get_bits1() as u8;
            if seq_profile == 0 {
                cc.subsampling_x = 1;
                cc.subsampling_y = 1;
            } else if seq_profile == 1 {
                cc.subsampling_x = 0;
                cc.subsampling_y = 0;
            } else if self.bit_depth == 12 {
                cc.subsampling_x = gb.get_bits1() as u8;
                if cc.subsampling_x != 0 {
                    cc.subsampling_y = gb.get_bits1() as u8;
                } else {
                    cc.subsampling_y = 0;
                }
            } else {
                cc.subsampling_x = 1;
                cc.subsampling_y = 0;
            }
            if cc.subsampling_x != 0 && cc.subsampling_y != 0 {
                cc.chroma_sample_position =
                    read_range(gb, 2, AV1_CSP_UNKNOWN as u32, AV1_CSP_COLOCATED as u32)? as u8;
            }
            cc.separate_uv_delta_q = gb.get_bits1() as u8;
        }
        Ok(())
    }

    /// `sequence_header_obu`.
    pub fn read_sequence_header(
        &mut self,
        gb: &mut GetBitContext,
        seq: &mut SequenceHeader,
    ) -> Result<(), i32> {
        self.seen_frame_header = false;
        seq.seq_profile = read_range(gb, 3, 0, 2)? as u8;
        seq.still_picture = gb.get_bits1() as u8;
        seq.reduced_still_picture_header = gb.get_bits1() as u8;

        if seq.reduced_still_picture_header != 0 {
            seq.timing_info_present_flag = 0;
            seq.decoder_model_info_present_flag = 0;
            seq.initial_display_delay_present_flag = 0;
            seq.operating_points_cnt_minus_1 = 0;
            seq.operating_point_idc[0] = 0;
            seq.seq_level_idx[0] = gb.get_bits(5) as u8;
            seq.seq_tier[0] = 0;
            seq.decoder_model_present_for_this_op[0] = 0;
            seq.initial_display_delay_present_for_this_op[0] = 0;
        } else {
            seq.timing_info_present_flag = gb.get_bits1() as u8;
            if seq.timing_info_present_flag != 0 {
                seq.timing_info.num_units_in_display_tick = read_range(gb, 32, 1, u32::MAX)?;
                seq.timing_info.time_scale = read_range(gb, 32, 1, u32::MAX)?;
                seq.timing_info.equal_picture_interval = gb.get_bits1() as u8;
                if seq.timing_info.equal_picture_interval != 0 {
                    seq.timing_info.num_ticks_per_picture_minus_1 = read_uvlc(gb)?;
                }
                seq.decoder_model_info_present_flag = gb.get_bits1() as u8;
                if seq.decoder_model_info_present_flag != 0 {
                    seq.decoder_model_info.buffer_delay_length_minus_1 = gb.get_bits(5) as u8;
                    seq.decoder_model_info.num_units_in_decoding_tick =
                        read_range(gb, 32, 1, u32::MAX)?;
                    seq.decoder_model_info.buffer_removal_time_length_minus_1 =
                        gb.get_bits(5) as u8;
                    seq.decoder_model_info
                        .frame_presentation_time_length_minus_1 = gb.get_bits(5) as u8;
                }
            } else {
                seq.decoder_model_info_present_flag = 0;
            }
            seq.initial_display_delay_present_flag = gb.get_bits1() as u8;
            seq.operating_points_cnt_minus_1 = gb.get_bits(5) as u8;
            for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                seq.operating_point_idc[i] = gb.get_bits(12) as u16;
                seq.seq_level_idx[i] = gb.get_bits(5) as u8;
                if seq.seq_level_idx[i] > 7 {
                    seq.seq_tier[i] = gb.get_bits1() as u8;
                } else {
                    seq.seq_tier[i] = 0;
                }
                if seq.decoder_model_info_present_flag != 0 {
                    seq.decoder_model_present_for_this_op[i] = gb.get_bits1() as u8;
                    if seq.decoder_model_present_for_this_op[i] != 0 {
                        let n = seq.decoder_model_info.buffer_delay_length_minus_1 as i32 + 1;
                        seq.decoder_buffer_delay[i] = read_unsigned(gb, n)?;
                        seq.encoder_buffer_delay[i] = read_unsigned(gb, n)?;
                        seq.low_delay_mode_flag[i] = gb.get_bits1() as u8;
                    }
                } else {
                    seq.decoder_model_present_for_this_op[i] = 0;
                }
                if seq.initial_display_delay_present_flag != 0 {
                    seq.initial_display_delay_present_for_this_op[i] = gb.get_bits1() as u8;
                    if seq.initial_display_delay_present_for_this_op[i] != 0 {
                        seq.initial_display_delay_minus_1[i] = gb.get_bits(4) as u8;
                    }
                }
            }
        }

        seq.frame_width_bits_minus_1 = gb.get_bits(4) as u8;
        seq.frame_height_bits_minus_1 = gb.get_bits(4) as u8;

        seq.max_frame_width_minus_1 = gb.get_bits(seq.frame_width_bits_minus_1 as i32 + 1) as u16;
        seq.max_frame_height_minus_1 = gb.get_bits(seq.frame_height_bits_minus_1 as i32 + 1) as u16;

        if seq.reduced_still_picture_header != 0 {
            seq.frame_id_numbers_present_flag = 0;
        } else {
            seq.frame_id_numbers_present_flag = gb.get_bits1() as u8;
        }
        if seq.frame_id_numbers_present_flag != 0 {
            seq.delta_frame_id_length_minus_2 = gb.get_bits(4) as u8;
            seq.additional_frame_id_length_minus_1 = gb.get_bits(3) as u8;
        }

        seq.use_128x128_superblock = gb.get_bits1() as u8;
        seq.enable_filter_intra = gb.get_bits1() as u8;
        seq.enable_intra_edge_filter = gb.get_bits1() as u8;

        if seq.reduced_still_picture_header != 0 {
            seq.enable_interintra_compound = 0;
            seq.enable_masked_compound = 0;
            seq.enable_warped_motion = 0;
            seq.enable_dual_filter = 0;
            seq.enable_order_hint = 0;
            seq.enable_jnt_comp = 0;
            seq.enable_ref_frame_mvs = 0;
            seq.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
            seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
        } else {
            seq.enable_interintra_compound = gb.get_bits1() as u8;
            seq.enable_masked_compound = gb.get_bits1() as u8;
            seq.enable_warped_motion = gb.get_bits1() as u8;
            seq.enable_dual_filter = gb.get_bits1() as u8;
            seq.enable_order_hint = gb.get_bits1() as u8;
            if seq.enable_order_hint != 0 {
                seq.enable_jnt_comp = gb.get_bits1() as u8;
                seq.enable_ref_frame_mvs = gb.get_bits1() as u8;
            } else {
                seq.enable_jnt_comp = 0;
                seq.enable_ref_frame_mvs = 0;
            }
            seq.seq_choose_screen_content_tools = gb.get_bits1() as u8;
            if seq.seq_choose_screen_content_tools != 0 {
                seq.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
            } else {
                seq.seq_force_screen_content_tools = gb.get_bits1() as u8;
            }
            if seq.seq_force_screen_content_tools > 0 {
                seq.seq_choose_integer_mv = gb.get_bits1() as u8;
                if seq.seq_choose_integer_mv != 0 {
                    seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
                } else {
                    seq.seq_force_integer_mv = gb.get_bits1() as u8;
                }
            } else {
                seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
            }
            if seq.enable_order_hint != 0 {
                seq.order_hint_bits_minus_1 = gb.get_bits(3) as u8;
            }
        }

        seq.enable_superres = gb.get_bits1() as u8;
        seq.enable_cdef = gb.get_bits1() as u8;
        seq.enable_restoration = gb.get_bits1() as u8;

        let mut cc = ColorConfig::default();
        self.read_color_config(gb, &mut cc, seq.seq_profile)?;
        seq.color_config = cc;

        seq.film_grain_params_present = gb.get_bits1() as u8;
        Ok(())
    }
}

impl CbsAv1Context {
    /// `set_frame_refs` (cbs_av1_syntax_template.c).
    fn set_frame_refs(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let ref_frame_list = [
            AV1_REF_FRAME_LAST2,
            AV1_REF_FRAME_LAST3,
            AV1_REF_FRAME_BWDREF,
            AV1_REF_FRAME_ALTREF2,
            AV1_REF_FRAME_ALTREF,
        ];
        let mut ref_frame_idx = [AV1_REF_FRAME_NONE; AV1_REFS_PER_FRAME];
        ref_frame_idx[AV1_REF_FRAME_LAST - AV1_REF_FRAME_LAST] = fh.last_frame_idx as i32;
        ref_frame_idx[AV1_REF_FRAME_GOLDEN - AV1_REF_FRAME_LAST] = fh.golden_frame_idx as i32;

        let mut used_frame = [0u8; AV1_NUM_REF_FRAMES];
        used_frame[fh.last_frame_idx as usize] = 1;
        used_frame[fh.golden_frame_idx as usize] = 1;

        let cur_frame_hint = 1i32 << seq.order_hint_bits_minus_1;
        let mut shifted_order_hints = [0i32; AV1_NUM_REF_FRAMES];
        for i in 0..AV1_NUM_REF_FRAMES {
            shifted_order_hints[i] = cur_frame_hint
                + get_relative_dist(seq, self.refs[i].order_hint as u32, self.order_hint as u32);
        }

        let mut latest_order_hint = shifted_order_hints[fh.last_frame_idx as usize];
        let mut earliest_order_hint = shifted_order_hints[fh.golden_frame_idx as usize];

        let mut rf: i32 = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if used_frame[i] == 0 && hint >= cur_frame_hint && (rf < 0 || hint >= latest_order_hint)
            {
                rf = i as i32;
                latest_order_hint = hint;
            }
        }
        if rf >= 0 {
            ref_frame_idx[AV1_REF_FRAME_ALTREF - AV1_REF_FRAME_LAST] = rf;
            used_frame[rf as usize] = 1;
        }

        rf = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if used_frame[i] == 0
                && hint >= cur_frame_hint
                && (rf < 0 || hint < earliest_order_hint)
            {
                rf = i as i32;
                earliest_order_hint = hint;
            }
        }
        if rf >= 0 {
            ref_frame_idx[AV1_REF_FRAME_BWDREF - AV1_REF_FRAME_LAST] = rf;
            used_frame[rf as usize] = 1;
        }

        rf = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if used_frame[i] == 0
                && hint >= cur_frame_hint
                && (rf < 0 || hint < earliest_order_hint)
            {
                rf = i as i32;
                earliest_order_hint = hint;
            }
        }
        if rf >= 0 {
            ref_frame_idx[AV1_REF_FRAME_ALTREF2 - AV1_REF_FRAME_LAST] = rf;
            used_frame[rf as usize] = 1;
        }

        for i in 0..AV1_REFS_PER_FRAME - 2 {
            let ref_frame = ref_frame_list[i];
            if ref_frame_idx[ref_frame - AV1_REF_FRAME_LAST] < 0 {
                rf = AV1_REF_FRAME_NONE;
                for j in 0..AV1_NUM_REF_FRAMES {
                    let hint = shifted_order_hints[j];
                    if used_frame[j] == 0
                        && hint < cur_frame_hint
                        && (rf < 0 || hint >= latest_order_hint)
                    {
                        rf = j as i32;
                        latest_order_hint = hint;
                    }
                }
                if rf >= 0 {
                    ref_frame_idx[ref_frame - AV1_REF_FRAME_LAST] = rf;
                    used_frame[rf as usize] = 1;
                }
            }
        }

        rf = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if rf < 0 || hint < earliest_order_hint {
                rf = i as i32;
                earliest_order_hint = hint;
            }
        }
        for i in 0..AV1_REFS_PER_FRAME {
            if ref_frame_idx[i] < 0 {
                ref_frame_idx[i] = rf;
            }
            fh.ref_frame_idx[i] = ref_frame_idx[i] as i8;
        }
        let _ = gb;
        Ok(())
    }

    /// `superres_params`.
    fn superres_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if seq.enable_superres != 0 {
            fh.use_superres = gb.get_bits1() as u8;
        } else {
            fh.use_superres = 0;
        }
        let denom = if fh.use_superres != 0 {
            fh.coded_denom = gb.get_bits(3) as u8;
            fh.coded_denom as i32 + AV1_SUPERRES_DENOM_MIN
        } else {
            AV1_SUPERRES_NUM
        };
        self.upscaled_width = self.frame_width;
        self.frame_width = (self.upscaled_width * AV1_SUPERRES_NUM + denom / 2) / denom;
        Ok(())
    }

    /// `frame_size`.
    fn frame_size(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if fh.frame_size_override_flag != 0 {
            fh.frame_width_minus_1 = gb.get_bits(seq.frame_width_bits_minus_1 as i32 + 1) as u16;
            fh.frame_height_minus_1 = gb.get_bits(seq.frame_height_bits_minus_1 as i32 + 1) as u16;
        } else {
            fh.frame_width_minus_1 = seq.max_frame_width_minus_1;
            fh.frame_height_minus_1 = seq.max_frame_height_minus_1;
        }
        self.frame_width = fh.frame_width_minus_1 as i32 + 1;
        self.frame_height = fh.frame_height_minus_1 as i32 + 1;
        self.superres_params(gb, seq, fh)
    }

    /// `render_size`.
    fn render_size(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
        fh.render_and_frame_size_different = gb.get_bits1() as u8;
        if fh.render_and_frame_size_different != 0 {
            fh.render_width_minus_1 = gb.get_bits(16) as u16;
            fh.render_height_minus_1 = gb.get_bits(16) as u16;
        } else {
            fh.render_width_minus_1 = fh.frame_width_minus_1;
            fh.render_height_minus_1 = fh.frame_height_minus_1;
        }
        self.render_width = fh.render_width_minus_1 as i32 + 1;
        self.render_height = fh.render_height_minus_1 as i32 + 1;
        Ok(())
    }

    /// `frame_size_with_refs`.
    fn frame_size_with_refs(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let mut i = 0;
        while i < AV1_REFS_PER_FRAME {
            fh.found_ref[i] = gb.get_bits1() as u8;
            if fh.found_ref[i] != 0 {
                let r = &self.refs[fh.ref_frame_idx[i] as usize];
                if !r.valid {
                    return Err(AVERROR_INVALIDDATA);
                }
                fh.frame_width_minus_1 = r.upscaled_width as u16 - 1;
                fh.frame_height_minus_1 = r.frame_height as u16 - 1;
                fh.render_width_minus_1 = r.render_width as u16 - 1;
                fh.render_height_minus_1 = r.render_height as u16 - 1;
                self.upscaled_width = r.upscaled_width;
                self.frame_width = self.upscaled_width;
                self.frame_height = r.frame_height;
                self.render_width = r.render_width;
                self.render_height = r.render_height;
                break;
            }
            i += 1;
        }
        if i >= AV1_REFS_PER_FRAME {
            self.frame_size(gb, seq, fh)?;
            self.render_size(gb, fh)?;
        } else {
            self.superres_params(gb, seq, fh)?;
        }
        Ok(())
    }

    /// `interpolation_filter`.
    fn interpolation_filter(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        fh.is_filter_switchable = gb.get_bits1() as u8;
        if fh.is_filter_switchable != 0 {
            fh.interpolation_filter = AV1_INTERPOLATION_FILTER_SWITCHABLE;
        } else {
            fh.interpolation_filter = gb.get_bits(2) as u8;
        }
    }

    /// `tile_info`.
    fn tile_info(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let mi_cols = 2 * ((self.frame_width + 7) >> 3);
        let mi_rows = 2 * ((self.frame_height + 7) >> 3);

        let (sb_cols, sb_rows, sb_shift) = if seq.use_128x128_superblock != 0 {
            ((mi_cols + 31) >> 5, (mi_rows + 31) >> 5, 5)
        } else {
            ((mi_cols + 15) >> 4, (mi_rows + 15) >> 4, 4)
        };
        let sb_size = sb_shift + 2;

        let max_tile_width_sb = AV1_MAX_TILE_WIDTH as i32 >> sb_size;
        let mut max_tile_area_sb = AV1_MAX_TILE_AREA as i32 >> (2 * sb_size);

        let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_tile_cols = tile_log2(1, sb_cols.min(AV1_MAX_TILE_COLS as i32));
        let max_log2_tile_rows = tile_log2(1, sb_rows.min(AV1_MAX_TILE_ROWS as i32));
        let min_log2_tiles = tile_log2(max_tile_area_sb, sb_rows * sb_cols).max(min_log2_tile_cols);

        fh.uniform_tile_spacing_flag = gb.get_bits1() as u8;

        if fh.uniform_tile_spacing_flag != 0 {
            fh.tile_cols_log2 =
                read_increment(gb, min_log2_tile_cols as u32, max_log2_tile_cols as u32)? as u8;

            let tile_width_sb = (sb_cols + (1 << fh.tile_cols_log2) - 1) >> fh.tile_cols_log2;
            let mut off = 0;
            let mut j = 0;
            while off < sb_cols {
                fh.tile_start_col_sb[j] = off as u8;
                j += 1;
                off += tile_width_sb;
            }
            fh.tile_cols = ((sb_cols + tile_width_sb - 1) / tile_width_sb) as u16;

            let min_log2_tile_rows = (min_log2_tiles - fh.tile_cols_log2 as i32).max(0);
            fh.tile_rows_log2 =
                read_increment(gb, min_log2_tile_rows as u32, max_log2_tile_rows as u32)? as u8;

            let tile_height_sb = (sb_rows + (1 << fh.tile_rows_log2) - 1) >> fh.tile_rows_log2;
            let mut off = 0;
            let mut j = 0;
            while off < sb_rows {
                fh.tile_start_row_sb[j] = off as u8;
                j += 1;
                off += tile_height_sb;
            }
            fh.tile_rows = ((sb_rows + tile_height_sb - 1) / tile_height_sb) as u16;

            let cols = fh.tile_cols as usize;
            let rows = fh.tile_rows as usize;
            for i in 0..cols - 1 {
                fh.width_in_sbs_minus_1[i] = tile_width_sb as u8 - 1;
            }
            fh.width_in_sbs_minus_1[cols - 1] =
                (sb_cols - (cols as i32 - 1) * tile_width_sb - 1) as u8;
            for i in 0..rows - 1 {
                fh.height_in_sbs_minus_1[i] = tile_height_sb as u8 - 1;
            }
            fh.height_in_sbs_minus_1[rows - 1] =
                (sb_rows - (rows as i32 - 1) * tile_height_sb - 1) as u8;
        } else {
            let mut widest_tile_sb = 0;
            let mut start_sb = 0;
            let mut i = 0;
            while start_sb < sb_cols && i < AV1_MAX_TILE_COLS {
                fh.tile_start_col_sb[i] = start_sb as u8;
                let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
                fh.width_in_sbs_minus_1[i] = read_ns(gb, max_width as u32)? as u8;
                let size_sb = fh.width_in_sbs_minus_1[i] as i32 + 1;
                widest_tile_sb = widest_tile_sb.max(size_sb);
                start_sb += size_sb;
                i += 1;
            }
            fh.tile_cols_log2 = tile_log2(1, i as i32) as u8;
            fh.tile_cols = i as u16;

            if min_log2_tiles > 0 {
                max_tile_area_sb = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
            } else {
                max_tile_area_sb = sb_rows * sb_cols;
            }
            let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb).max(1);

            start_sb = 0;
            i = 0;
            while start_sb < sb_rows && i < AV1_MAX_TILE_ROWS {
                fh.tile_start_row_sb[i] = start_sb as u8;
                let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
                fh.height_in_sbs_minus_1[i] = read_ns(gb, max_height as u32)? as u8;
                let size_sb = fh.height_in_sbs_minus_1[i] as i32 + 1;
                start_sb += size_sb;
                i += 1;
            }
            fh.tile_rows_log2 = tile_log2(1, i as i32) as u8;
            fh.tile_rows = i as u16;
        }

        if fh.tile_cols_log2 > 0 || fh.tile_rows_log2 > 0 {
            fh.context_update_tile_id =
                gb.get_bits(fh.tile_cols_log2 as i32 + fh.tile_rows_log2 as i32) as u16;
            fh.tile_size_bytes_minus1 = gb.get_bits(2) as u8;
        } else {
            fh.context_update_tile_id = 0;
        }

        self.tile_cols = fh.tile_cols;
        self.tile_rows = fh.tile_rows;
        Ok(())
    }

    /// `quantization_params`.
    fn quantization_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        fh.base_q_idx = gb.get_bits(8) as u8;
        fh.delta_q_y_dc = read_delta_q(gb)?;
        if self.num_planes > 1 {
            if seq.color_config.separate_uv_delta_q != 0 {
                fh.diff_uv_delta = gb.get_bits1() as u8;
            } else {
                fh.diff_uv_delta = 0;
            }
            fh.delta_q_u_dc = read_delta_q(gb)?;
            fh.delta_q_u_ac = read_delta_q(gb)?;
            if fh.diff_uv_delta != 0 {
                fh.delta_q_v_dc = read_delta_q(gb)?;
                fh.delta_q_v_ac = read_delta_q(gb)?;
            } else {
                fh.delta_q_v_dc = fh.delta_q_u_dc;
                fh.delta_q_v_ac = fh.delta_q_u_ac;
            }
        } else {
            fh.delta_q_u_dc = 0;
            fh.delta_q_u_ac = 0;
            fh.delta_q_v_dc = 0;
            fh.delta_q_v_ac = 0;
        }

        fh.using_qmatrix = gb.get_bits1() as u8;
        if fh.using_qmatrix != 0 {
            fh.qm_y = gb.get_bits(4) as u8;
            fh.qm_u = gb.get_bits(4) as u8;
            if seq.color_config.separate_uv_delta_q != 0 {
                fh.qm_v = gb.get_bits(4) as u8;
            } else {
                fh.qm_v = fh.qm_u;
            }
        }
        Ok(())
    }

    /// `segmentation_params`.
    fn segmentation_params(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        const BITS: [u8; AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
        const SIGN: [u8; AV1_SEG_LVL_MAX] = [1, 1, 1, 1, 1, 0, 0, 0];

        fh.segmentation_enabled = gb.get_bits1() as u8;
        if fh.segmentation_enabled != 0 {
            if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                fh.segmentation_update_map = 1;
                fh.segmentation_temporal_update = 0;
                fh.segmentation_update_data = 1;
            } else {
                fh.segmentation_update_map = gb.get_bits1() as u8;
                if fh.segmentation_update_map != 0 {
                    fh.segmentation_temporal_update = gb.get_bits1() as u8;
                } else {
                    fh.segmentation_temporal_update = 0;
                }
                fh.segmentation_update_data = gb.get_bits1() as u8;
            }

            for i in 0..AV1_MAX_SEGMENTS {
                let (ref_feature_enabled, ref_feature_value) = if fh.primary_ref_frame as usize
                    == AV1_PRIMARY_REF_NONE
                {
                    ([0u8; AV1_SEG_LVL_MAX], [0i16; AV1_SEG_LVL_MAX])
                } else {
                    let r = &self.refs[fh.ref_frame_idx[fh.primary_ref_frame as usize] as usize];
                    (r.feature_enabled[i], r.feature_value[i])
                };
                for j in 0..AV1_SEG_LVL_MAX {
                    if fh.segmentation_update_data != 0 {
                        fh.feature_enabled[i][j] = gb.get_bits1() as u8;
                        if fh.feature_enabled[i][j] != 0 && BITS[j] > 0 {
                            if SIGN[j] != 0 {
                                fh.feature_value[i][j] =
                                    read_signed(gb, 1 + BITS[j] as i32)? as i16;
                            } else {
                                fh.feature_value[i][j] = read_unsigned(gb, BITS[j] as i32)? as i16;
                            }
                        } else {
                            fh.feature_value[i][j] = 0;
                        }
                    } else {
                        fh.feature_enabled[i][j] = ref_feature_enabled[j];
                        fh.feature_value[i][j] = ref_feature_value[j];
                    }
                }
            }
        } else {
            for i in 0..AV1_MAX_SEGMENTS {
                for j in 0..AV1_SEG_LVL_MAX {
                    fh.feature_enabled[i][j] = 0;
                    fh.feature_value[i][j] = 0;
                }
            }
        }
        Ok(())
    }

    /// `delta_q_params`.
    fn delta_q_params(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        if fh.base_q_idx > 0 {
            fh.delta_q_present = gb.get_bits1() as u8;
        } else {
            fh.delta_q_present = 0;
        }
        if fh.delta_q_present != 0 {
            fh.delta_q_res = gb.get_bits(2) as u8;
        }
    }

    /// `delta_lf_params`.
    fn delta_lf_params(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        if fh.delta_q_present != 0 {
            if fh.allow_intrabc == 0 {
                fh.delta_lf_present = gb.get_bits1() as u8;
            } else {
                fh.delta_lf_present = 0;
            }
            if fh.delta_lf_present != 0 {
                fh.delta_lf_res = gb.get_bits(2) as u8;
                fh.delta_lf_multi = gb.get_bits1() as u8;
            } else {
                fh.delta_lf_res = 0;
                fh.delta_lf_multi = 0;
            }
        } else {
            fh.delta_lf_present = 0;
            fh.delta_lf_res = 0;
            fh.delta_lf_multi = 0;
        }
    }
}

/// `delta_q(name)` macro.
fn read_delta_q(gb: &mut GetBitContext) -> Result<i8, i32> {
    let delta_coded = gb.get_bits1();
    if delta_coded != 0 {
        Ok(read_signed(gb, 7)? as i8)
    } else {
        Ok(0)
    }
}

impl CbsAv1Context {
    /// `loop_filter_params`.
    fn loop_filter_params(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        const DEFAULT_REF_DELTAS: [i8; AV1_TOTAL_REFS_PER_FRAME] = [1, 0, 0, 0, -1, 0, -1, -1];
        const DEFAULT_MODE_DELTAS: [i8; 2] = [0, 0];

        if self.coded_lossless || fh.allow_intrabc != 0 {
            fh.loop_filter_level[0] = 0;
            fh.loop_filter_level[1] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_INTRA] = 1;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST2] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST3] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_BWDREF] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_GOLDEN] = -1;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF] = -1;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF2] = -1;
            fh.loop_filter_mode_deltas[0] = 0;
            fh.loop_filter_mode_deltas[1] = 0;
            return Ok(());
        }

        fh.loop_filter_level[0] = gb.get_bits(6) as u8;
        fh.loop_filter_level[1] = gb.get_bits(6) as u8;
        if self.num_planes > 1 {
            if fh.loop_filter_level[0] != 0 || fh.loop_filter_level[1] != 0 {
                fh.loop_filter_level[2] = gb.get_bits(6) as u8;
                fh.loop_filter_level[3] = gb.get_bits(6) as u8;
            }
        }
        fh.loop_filter_sharpness = gb.get_bits(3) as u8;

        fh.loop_filter_delta_enabled = gb.get_bits1() as u8;
        if fh.loop_filter_delta_enabled != 0 {
            let (ref_ref_deltas, ref_mode_deltas) =
                if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                    (DEFAULT_REF_DELTAS, DEFAULT_MODE_DELTAS)
                } else {
                    let r = &self.refs[fh.ref_frame_idx[fh.primary_ref_frame as usize] as usize];
                    (r.loop_filter_ref_deltas, r.loop_filter_mode_deltas)
                };
            fh.loop_filter_delta_update = gb.get_bits1() as u8;
            for i in 0..AV1_TOTAL_REFS_PER_FRAME {
                if fh.loop_filter_delta_update != 0 {
                    fh.update_ref_delta[i] = gb.get_bits1() as u8;
                } else {
                    fh.update_ref_delta[i] = 0;
                }
                if fh.update_ref_delta[i] != 0 {
                    fh.loop_filter_ref_deltas[i] = read_signed(gb, 7)? as i8;
                } else {
                    fh.loop_filter_ref_deltas[i] = ref_ref_deltas[i];
                }
            }
            for i in 0..2 {
                if fh.loop_filter_delta_update != 0 {
                    fh.update_mode_delta[i] = gb.get_bits1() as u8;
                } else {
                    fh.update_mode_delta[i] = 0;
                }
                if fh.update_mode_delta[i] != 0 {
                    fh.loop_filter_mode_deltas[i] = read_signed(gb, 7)? as i8;
                } else {
                    fh.loop_filter_mode_deltas[i] = ref_mode_deltas[i];
                }
            }
        } else {
            fh.loop_filter_ref_deltas = DEFAULT_REF_DELTAS;
            fh.loop_filter_mode_deltas = DEFAULT_MODE_DELTAS;
        }
        Ok(())
    }

    /// `cdef_params`.
    fn cdef_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if self.coded_lossless || fh.allow_intrabc != 0 || seq.enable_cdef == 0 {
            fh.cdef_damping_minus_3 = 0;
            fh.cdef_bits = 0;
            fh.cdef_y_pri_strength[0] = 0;
            fh.cdef_y_sec_strength[0] = 0;
            fh.cdef_uv_pri_strength[0] = 0;
            fh.cdef_uv_sec_strength[0] = 0;
            return Ok(());
        }
        fh.cdef_damping_minus_3 = gb.get_bits(2) as u8;
        fh.cdef_bits = gb.get_bits(2) as u8;
        for i in 0..(1usize << fh.cdef_bits) {
            fh.cdef_y_pri_strength[i] = gb.get_bits(4) as u8;
            fh.cdef_y_sec_strength[i] = gb.get_bits(2) as u8;
            if fh.cdef_y_sec_strength[i] == 3 {
                fh.cdef_y_sec_strength[i] += 1;
            }
            if self.num_planes > 1 {
                fh.cdef_uv_pri_strength[i] = gb.get_bits(4) as u8;
                fh.cdef_uv_sec_strength[i] = gb.get_bits(2) as u8;
                if fh.cdef_uv_sec_strength[i] == 3 {
                    fh.cdef_uv_sec_strength[i] += 1;
                }
            }
        }
        Ok(())
    }

    /// `lr_params`.
    fn lr_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if self.all_lossless || fh.allow_intrabc != 0 || seq.enable_restoration == 0 {
            return Ok(());
        }
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        for i in 0..self.num_planes as usize {
            fh.lr_type[i] = gb.get_bits(2) as u8;
            if fh.lr_type[i] != AV1_RESTORE_NONE {
                uses_lr = true;
                if i > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if uses_lr {
            if seq.use_128x128_superblock != 0 {
                fh.lr_unit_shift = read_increment(gb, 1, 2)? as u8;
            } else {
                fh.lr_unit_shift = read_increment(gb, 0, 2)? as u8;
            }
            if seq.color_config.subsampling_x != 0
                && seq.color_config.subsampling_y != 0
                && uses_chroma_lr
            {
                fh.lr_uv_shift = gb.get_bits1() as u8;
            } else {
                fh.lr_uv_shift = 0;
            }
        }
        Ok(())
    }

    /// `read_tx_mode`.
    fn read_tx_mode(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
        if self.coded_lossless {
            fh.tx_mode = AV1_ONLY_4X4;
        } else {
            fh.tx_mode =
                read_increment(gb, AV1_TX_MODE_LARGEST as u32, AV1_TX_MODE_SELECT as u32)? as u8;
        }
        Ok(())
    }

    /// `frame_reference_mode`.
    fn frame_reference_mode(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        if fh.frame_type == AV1_FRAME_INTRA_ONLY || fh.frame_type == AV1_FRAME_KEY {
            fh.reference_select = 0;
        } else {
            fh.reference_select = gb.get_bits1() as u8;
        }
    }

    /// `skip_mode_params`.
    fn skip_mode_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let skip_mode_allowed;
        if fh.frame_type == AV1_FRAME_KEY
            || fh.frame_type == AV1_FRAME_INTRA_ONLY
            || fh.reference_select == 0
            || seq.enable_order_hint == 0
        {
            skip_mode_allowed = false;
        } else {
            let mut forward_idx: i32 = -1;
            let mut backward_idx: i32 = -1;
            let mut forward_hint = 0u32;
            let mut backward_hint = 0u32;
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_hint = self.refs[fh.ref_frame_idx[i] as usize].order_hint as u32;
                let dist = get_relative_dist(seq, ref_hint, self.order_hint as u32);
                if dist < 0 {
                    if forward_idx < 0 || get_relative_dist(seq, ref_hint, forward_hint) > 0 {
                        forward_idx = i as i32;
                        forward_hint = ref_hint;
                    }
                } else if dist > 0 {
                    if backward_idx < 0 || get_relative_dist(seq, ref_hint, backward_hint) < 0 {
                        backward_idx = i as i32;
                        backward_hint = ref_hint;
                    }
                }
            }
            if forward_idx < 0 {
                skip_mode_allowed = false;
            } else if backward_idx >= 0 {
                skip_mode_allowed = true;
            } else {
                let mut second_forward_idx: i32 = -1;
                let mut second_forward_hint = 0u32;
                for i in 0..AV1_REFS_PER_FRAME {
                    let ref_hint = self.refs[fh.ref_frame_idx[i] as usize].order_hint as u32;
                    if get_relative_dist(seq, ref_hint, forward_hint) < 0
                        && (second_forward_idx < 0
                            || get_relative_dist(seq, ref_hint, second_forward_hint) > 0)
                    {
                        second_forward_idx = i as i32;
                        second_forward_hint = ref_hint;
                    }
                }
                skip_mode_allowed = second_forward_idx >= 0;
            }
        }
        if skip_mode_allowed {
            fh.skip_mode_present = gb.get_bits1() as u8;
        } else {
            fh.skip_mode_present = 0;
        }
        Ok(())
    }

    /// `global_motion_param`.
    fn global_motion_param(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
        warp_type: u8,
        rf: usize,
        idx: usize,
    ) -> Result<(), i32> {
        let (abs_bits, _prec_bits) = if idx < 2 {
            if warp_type == AV1_WARP_MODEL_TRANSLATION {
                let hp = fh.allow_high_precision_mv == 0;
                (
                    AV1_GM_ABS_TRANS_ONLY_BITS - hp as u32,
                    AV1_GM_TRANS_ONLY_PREC_BITS - hp as u32,
                )
            } else {
                (AV1_GM_ABS_TRANS_BITS, AV1_GM_TRANS_PREC_BITS)
            }
        } else {
            (AV1_GM_ABS_ALPHA_BITS, AV1_GM_ALPHA_PREC_BITS)
        };
        let num_syms = 2 * (1 << abs_bits) + 1;
        fh.gm_params[rf][idx] = read_subexp(gb, num_syms)?;
        Ok(())
    }

    /// `global_motion_params`.
    fn global_motion_params(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if fh.frame_type == AV1_FRAME_KEY || fh.frame_type == AV1_FRAME_INTRA_ONLY {
            return Ok(());
        }
        for rf in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
            fh.is_global[rf] = gb.get_bits1() as u8;
            let warp_type;
            if fh.is_global[rf] != 0 {
                fh.is_rot_zoom[rf] = gb.get_bits1() as u8;
                if fh.is_rot_zoom[rf] != 0 {
                    warp_type = AV1_WARP_MODEL_ROTZOOM;
                } else {
                    fh.is_translation[rf] = gb.get_bits1() as u8;
                    warp_type = if fh.is_translation[rf] != 0 {
                        AV1_WARP_MODEL_TRANSLATION
                    } else {
                        AV1_WARP_MODEL_AFFINE
                    };
                }
            } else {
                warp_type = AV1_WARP_MODEL_IDENTITY;
            }
            if warp_type >= AV1_WARP_MODEL_ROTZOOM {
                self.global_motion_param(gb, fh, warp_type, rf, 2)?;
                self.global_motion_param(gb, fh, warp_type, rf, 3)?;
                if warp_type == AV1_WARP_MODEL_AFFINE {
                    self.global_motion_param(gb, fh, warp_type, rf, 4)?;
                    self.global_motion_param(gb, fh, warp_type, rf, 5)?;
                }
            }
            if warp_type >= AV1_WARP_MODEL_TRANSLATION {
                self.global_motion_param(gb, fh, warp_type, rf, 0)?;
                self.global_motion_param(gb, fh, warp_type, rf, 1)?;
            }
        }
        Ok(())
    }

    /// `film_grain_params`.
    fn film_grain_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fg: &mut FilmGrainParams,
        fh: &FrameHeader,
    ) -> Result<(), i32> {
        if seq.film_grain_params_present == 0 || (fh.show_frame == 0 && fh.showable_frame == 0) {
            return Ok(());
        }
        fg.apply_grain = gb.get_bits1() as u8;
        if fg.apply_grain == 0 {
            return Ok(());
        }
        fg.grain_seed = gb.get_bits(16) as u16;
        if fh.frame_type == AV1_FRAME_INTER {
            fg.update_grain = gb.get_bits1() as u8;
        } else {
            fg.update_grain = 1;
        }
        if fg.update_grain == 0 {
            fg.film_grain_params_ref_idx = gb.get_bits(3) as u8;
            return Ok(());
        }
        fg.num_y_points = read_range(gb, 4, 0, 14)? as u8;
        for i in 0..fg.num_y_points as usize {
            let lo = if i != 0 {
                fg.point_y_value[i - 1] as u32 + 1
            } else {
                0
            };
            let hi = 255 - (fg.num_y_points as u32 - i as u32 - 1);
            fg.point_y_value[i] = read_range(gb, 8, lo, hi)? as u8;
            fg.point_y_scaling[i] = gb.get_bits(8) as u8;
        }
        if seq.color_config.mono_chrome != 0 {
            fg.chroma_scaling_from_luma = 0;
        } else {
            fg.chroma_scaling_from_luma = gb.get_bits1() as u8;
        }
        if seq.color_config.mono_chrome != 0
            || fg.chroma_scaling_from_luma != 0
            || (seq.color_config.subsampling_x != 0
                && seq.color_config.subsampling_y != 0
                && fg.num_y_points == 0)
        {
            fg.num_cb_points = 0;
            fg.num_cr_points = 0;
        } else {
            fg.num_cb_points = read_range(gb, 4, 0, 10)? as u8;
            for i in 0..fg.num_cb_points as usize {
                let lo = if i != 0 {
                    fg.point_cb_value[i - 1] as u32 + 1
                } else {
                    0
                };
                let hi = 255 - (fg.num_cb_points as u32 - i as u32 - 1);
                fg.point_cb_value[i] = read_range(gb, 8, lo, hi)? as u8;
                fg.point_cb_scaling[i] = gb.get_bits(8) as u8;
            }
            fg.num_cr_points = read_range(gb, 4, 0, 10)? as u8;
            for i in 0..fg.num_cr_points as usize {
                let lo = if i != 0 {
                    fg.point_cr_value[i - 1] as u32 + 1
                } else {
                    0
                };
                let hi = 255 - (fg.num_cr_points as u32 - i as u32 - 1);
                fg.point_cr_value[i] = read_range(gb, 8, lo, hi)? as u8;
                fg.point_cr_scaling[i] = gb.get_bits(8) as u8;
            }
        }
        fg.grain_scaling_minus_8 = gb.get_bits(2) as u8;
        fg.ar_coeff_lag = gb.get_bits(2) as u8;
        let num_pos_luma = 2 * fg.ar_coeff_lag as usize * (fg.ar_coeff_lag as usize + 1);
        let num_pos_chroma;
        if fg.num_y_points != 0 {
            num_pos_chroma = num_pos_luma + 1;
            for i in 0..num_pos_luma {
                fg.ar_coeffs_y_plus_128[i] = gb.get_bits(8) as u8;
            }
        } else {
            num_pos_chroma = num_pos_luma;
        }
        if fg.chroma_scaling_from_luma != 0 || fg.num_cb_points != 0 {
            for i in 0..num_pos_chroma {
                fg.ar_coeffs_cb_plus_128[i] = gb.get_bits(8) as u8;
            }
        }
        if fg.chroma_scaling_from_luma != 0 || fg.num_cr_points != 0 {
            for i in 0..num_pos_chroma {
                fg.ar_coeffs_cr_plus_128[i] = gb.get_bits(8) as u8;
            }
        }
        fg.ar_coeff_shift_minus_6 = gb.get_bits(2) as u8;
        fg.grain_scale_shift = gb.get_bits(2) as u8;
        if fg.num_cb_points != 0 {
            fg.cb_mult = gb.get_bits(8) as u8;
            fg.cb_luma_mult = gb.get_bits(8) as u8;
            fg.cb_offset = gb.get_bits(9) as u16;
        }
        if fg.num_cr_points != 0 {
            fg.cr_mult = gb.get_bits(8) as u8;
            fg.cr_luma_mult = gb.get_bits(8) as u8;
            fg.cr_offset = gb.get_bits(9) as u16;
        }
        fg.overlap_flag = gb.get_bits1() as u8;
        fg.clip_to_restricted_range = gb.get_bits1() as u8;
        Ok(())
    }
}

impl CbsAv1Context {
    /// `uncompressed_header` (cbs_av1_syntax_template.c).
    pub fn read_uncompressed_header(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let id_len = seq.additional_frame_id_length_minus_1 as i32
            + seq.delta_frame_id_length_minus_2 as i32
            + 3;
        let all_frames = ((1u32 << AV1_NUM_REF_FRAMES) - 1) as u8;
        let frame_is_intra;
        let mut update_refs_only = false;

        if seq.reduced_still_picture_header != 0 {
            fh.show_existing_frame = 0;
            fh.frame_type = AV1_FRAME_KEY;
            fh.show_frame = 1;
            fh.showable_frame = 0;
            frame_is_intra = true;
        } else {
            fh.show_existing_frame = gb.get_bits1() as u8;
            if fh.show_existing_frame != 0 {
                fh.frame_to_show_map_idx = gb.get_bits(3) as u8;
                let rf = self.refs[fh.frame_to_show_map_idx as usize].clone();
                if !rf.valid {
                    return Err(AVERROR_INVALIDDATA);
                }
                if seq.decoder_model_info_present_flag != 0
                    && seq.timing_info.equal_picture_interval == 0
                {
                    let n = seq
                        .decoder_model_info
                        .frame_presentation_time_length_minus_1 as i32
                        + 1;
                    fh.frame_presentation_time = gb.get_bits(n);
                }
                if seq.frame_id_numbers_present_flag != 0 {
                    fh.display_frame_id = gb.get_bits(id_len);
                }
                fh.frame_type = rf.frame_type;
                if fh.frame_type == AV1_FRAME_KEY {
                    fh.refresh_frame_flags = all_frames;
                    fh.current_frame_id = rf.frame_id;
                    self.upscaled_width = rf.upscaled_width;
                    self.frame_width = rf.frame_width;
                    self.frame_height = rf.frame_height;
                    self.render_width = rf.render_width;
                    self.render_height = rf.render_height;
                    self.bit_depth = rf.bit_depth;
                    self.order_hint = rf.order_hint;
                    self.loop_filter_ref_deltas = rf.loop_filter_ref_deltas;
                    self.loop_filter_mode_deltas = rf.loop_filter_mode_deltas;
                    self.feature_enabled = rf.feature_enabled;
                    self.feature_value = rf.feature_value;
                } else {
                    fh.refresh_frame_flags = 0;
                }
                fh.frame_width_minus_1 = rf.upscaled_width as u16 - 1;
                fh.frame_height_minus_1 = rf.frame_height as u16 - 1;
                fh.render_width_minus_1 = rf.render_width as u16 - 1;
                fh.render_height_minus_1 = rf.render_height as u16 - 1;
                update_refs_only = true;
                frame_is_intra = false;
                if !update_refs_only {
                    unreachable!();
                }
            } else {
                fh.frame_type = gb.get_bits(2) as u8;
                frame_is_intra =
                    fh.frame_type == AV1_FRAME_INTRA_ONLY || fh.frame_type == AV1_FRAME_KEY;
                fh.show_frame = gb.get_bits1() as u8;
                if fh.show_frame != 0
                    && seq.decoder_model_info_present_flag != 0
                    && seq.timing_info.equal_picture_interval == 0
                {
                    let n = seq
                        .decoder_model_info
                        .frame_presentation_time_length_minus_1 as i32
                        + 1;
                    fh.frame_presentation_time = gb.get_bits(n);
                }
                if fh.show_frame != 0 {
                    fh.showable_frame = (fh.frame_type != AV1_FRAME_KEY) as u8;
                } else {
                    fh.showable_frame = gb.get_bits1() as u8;
                }
                if fh.frame_type == AV1_FRAME_SWITCH
                    || (fh.frame_type == AV1_FRAME_KEY && fh.show_frame != 0)
                {
                    fh.error_resilient_mode = 1;
                } else {
                    fh.error_resilient_mode = gb.get_bits1() as u8;
                }
            }
        }

        if update_refs_only {
            // show_existing_frame: only the reference update below applies.
            self.update_refs(seq, fh);
            return Ok(());
        }

        if fh.frame_type == AV1_FRAME_KEY && fh.show_frame != 0 {
            for i in 0..AV1_NUM_REF_FRAMES {
                self.refs[i].valid = false;
                self.refs[i].order_hint = 0;
            }
            for i in 0..AV1_REFS_PER_FRAME {
                self.order_hints[i + AV1_REF_FRAME_LAST] = 0;
            }
        }

        fh.disable_cdf_update = gb.get_bits1() as u8;

        if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
            fh.allow_screen_content_tools = gb.get_bits1() as u8;
        } else {
            fh.allow_screen_content_tools = seq.seq_force_screen_content_tools;
        }
        if fh.allow_screen_content_tools != 0 {
            if seq.seq_force_integer_mv == AV1_SELECT_INTEGER_MV {
                fh.force_integer_mv = gb.get_bits1() as u8;
            } else {
                fh.force_integer_mv = seq.seq_force_integer_mv;
            }
        } else {
            fh.force_integer_mv = 0;
        }

        if seq.frame_id_numbers_present_flag != 0 {
            fh.current_frame_id = gb.get_bits(id_len);
            let diff_len = seq.delta_frame_id_length_minus_2 as i32 + 2;
            for i in 0..AV1_NUM_REF_FRAMES {
                if fh.current_frame_id > (1u32 << diff_len) {
                    if self.refs[i].frame_id > fh.current_frame_id
                        || self.refs[i].frame_id < (fh.current_frame_id - (1u32 << diff_len))
                    {
                        self.refs[i].valid = false;
                    }
                } else if self.refs[i].frame_id > fh.current_frame_id
                    && self.refs[i].frame_id
                        < ((1u32 << id_len) + fh.current_frame_id - (1u32 << diff_len))
                {
                    self.refs[i].valid = false;
                }
            }
        } else {
            fh.current_frame_id = 0;
        }

        if fh.frame_type == AV1_FRAME_SWITCH {
            fh.frame_size_override_flag = 1;
        } else if seq.reduced_still_picture_header != 0 {
            fh.frame_size_override_flag = 0;
        } else {
            fh.frame_size_override_flag = gb.get_bits1() as u8;
        }

        let order_hint_bits = seq.order_hint_bits();
        if order_hint_bits > 0 {
            fh.order_hint = gb.get_bits(order_hint_bits as i32) as u8;
        } else {
            fh.order_hint = 0;
        }
        self.order_hint = fh.order_hint;

        if frame_is_intra || fh.error_resilient_mode != 0 {
            fh.primary_ref_frame = AV1_PRIMARY_REF_NONE as u8;
        } else {
            fh.primary_ref_frame = gb.get_bits(3) as u8;
        }

        if seq.decoder_model_info_present_flag != 0 {
            fh.buffer_removal_time_present_flag = gb.get_bits1() as u8;
            if fh.buffer_removal_time_present_flag != 0 {
                for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                    if seq.decoder_model_present_for_this_op[i] != 0 {
                        let op_pt_idc = seq.operating_point_idc[i] as u32;
                        let in_temporal_layer = (op_pt_idc >> self.temporal_id) & 1;
                        let in_spatial_layer = (op_pt_idc >> (self.spatial_id + 8)) & 1;
                        if seq.operating_point_idc[i] == 0
                            || (in_temporal_layer != 0 && in_spatial_layer != 0)
                        {
                            let n = seq.decoder_model_info.buffer_removal_time_length_minus_1
                                as i32
                                + 1;
                            fh.buffer_removal_time[i] = gb.get_bits(n);
                        }
                    }
                }
            }
        }

        if fh.frame_type == AV1_FRAME_SWITCH
            || (fh.frame_type == AV1_FRAME_KEY && fh.show_frame != 0)
        {
            fh.refresh_frame_flags = all_frames;
        } else {
            fh.refresh_frame_flags = gb.get_bits(8) as u8;
        }

        if !frame_is_intra || fh.refresh_frame_flags != all_frames {
            if seq.enable_order_hint != 0 {
                for i in 0..AV1_NUM_REF_FRAMES {
                    if fh.error_resilient_mode != 0 {
                        fh.ref_order_hint[i] = gb.get_bits(order_hint_bits as i32) as u8;
                    } else {
                        fh.ref_order_hint[i] = self.refs[i].order_hint;
                    }
                    if fh.ref_order_hint[i] != self.refs[i].order_hint {
                        self.refs[i].valid = false;
                    }
                }
            }
        }

        if fh.frame_type == AV1_FRAME_KEY || fh.frame_type == AV1_FRAME_INTRA_ONLY {
            self.frame_size(gb, seq, fh)?;
            self.render_size(gb, fh)?;
            if fh.allow_screen_content_tools != 0 && self.upscaled_width == self.frame_width {
                fh.allow_intrabc = gb.get_bits1() as u8;
            } else {
                fh.allow_intrabc = 0;
            }
        } else {
            if seq.enable_order_hint == 0 {
                fh.frame_refs_short_signaling = 0;
            } else {
                fh.frame_refs_short_signaling = gb.get_bits1() as u8;
                if fh.frame_refs_short_signaling != 0 {
                    fh.last_frame_idx = gb.get_bits(3) as u8;
                    fh.golden_frame_idx = gb.get_bits(3) as u8;
                    self.set_frame_refs(gb, seq, fh)?;
                }
            }
            for i in 0..AV1_REFS_PER_FRAME {
                if fh.frame_refs_short_signaling == 0 {
                    fh.ref_frame_idx[i] = gb.get_bits(3) as i8;
                }
                if seq.frame_id_numbers_present_flag != 0 {
                    fh.delta_frame_id_minus1[i] =
                        gb.get_bits(seq.delta_frame_id_length_minus_2 as i32 + 2);
                }
            }
            if fh.frame_size_override_flag != 0 && fh.error_resilient_mode == 0 {
                self.frame_size_with_refs(gb, seq, fh)?;
            } else {
                self.frame_size(gb, seq, fh)?;
                self.render_size(gb, fh)?;
            }
            if fh.force_integer_mv != 0 {
                fh.allow_high_precision_mv = 0;
            } else {
                fh.allow_high_precision_mv = gb.get_bits1() as u8;
            }
            Self::interpolation_filter(gb, fh);
            fh.is_motion_mode_switchable = gb.get_bits1() as u8;
            if fh.error_resilient_mode != 0 || seq.enable_ref_frame_mvs == 0 {
                fh.use_ref_frame_mvs = 0;
            } else {
                fh.use_ref_frame_mvs = gb.get_bits1() as u8;
            }
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_frame = AV1_REF_FRAME_LAST + i;
                let hint = self.refs[fh.ref_frame_idx[i] as usize].order_hint;
                self.order_hints[ref_frame] = hint;
                if seq.enable_order_hint == 0 {
                    self.ref_frame_sign_bias[ref_frame] = 0;
                } else {
                    self.ref_frame_sign_bias[ref_frame] =
                        (get_relative_dist(seq, hint as u32, fh.order_hint as u32) > 0) as u8;
                }
            }
            fh.allow_intrabc = 0;
        }

        if seq.reduced_still_picture_header != 0 || fh.disable_cdf_update != 0 {
            fh.disable_frame_end_update_cdf = 1;
        } else {
            fh.disable_frame_end_update_cdf = gb.get_bits1() as u8;
        }

        self.tile_info(gb, seq, fh)?;
        self.quantization_params(gb, seq, fh)?;
        self.segmentation_params(gb, fh)?;
        Self::delta_q_params(gb, fh);
        Self::delta_lf_params(gb, fh);

        self.coded_lossless = true;
        for i in 0..AV1_MAX_SEGMENTS {
            let mut qindex = if fh.feature_enabled[i][AV1_SEG_LVL_ALT_Q] != 0 {
                fh.base_q_idx as i32 + fh.feature_value[i][AV1_SEG_LVL_ALT_Q] as i32
            } else {
                fh.base_q_idx as i32
            };
            qindex = clip_u32(qindex, 0, 255);
            if qindex != 0
                || fh.delta_q_y_dc != 0
                || fh.delta_q_u_ac != 0
                || fh.delta_q_u_dc != 0
                || fh.delta_q_v_ac != 0
                || fh.delta_q_v_dc != 0
            {
                self.coded_lossless = false;
            }
        }
        self.all_lossless = self.coded_lossless && self.frame_width == self.upscaled_width;

        self.loop_filter_params(gb, fh)?;
        self.cdef_params(gb, seq, fh)?;
        self.lr_params(gb, seq, fh)?;
        self.read_tx_mode(gb, fh)?;
        Self::frame_reference_mode(gb, fh);
        self.skip_mode_params(gb, seq, fh)?;

        if frame_is_intra || fh.error_resilient_mode != 0 || seq.enable_warped_motion == 0 {
            fh.allow_warped_motion = 0;
        } else {
            fh.allow_warped_motion = gb.get_bits1() as u8;
        }
        fh.reduced_tx_set = gb.get_bits1() as u8;
        self.global_motion_params(gb, fh)?;

        let mut fg = FilmGrainParams::default();
        self.film_grain_params(gb, seq, &mut fg, fh)?;
        fh.film_grain = fg;

        self.update_refs(seq, fh);
        Ok(())
    }

    /// The `update_refs` label at the end of `uncompressed_header`.
    fn update_refs(&mut self, seq: &SequenceHeader, fh: &FrameHeader) {
        for i in 0..AV1_NUM_REF_FRAMES {
            if fh.refresh_frame_flags & (1 << i) != 0 {
                let mut r = ReferenceFrameState {
                    valid: true,
                    frame_id: fh.current_frame_id,
                    upscaled_width: self.upscaled_width,
                    frame_width: self.frame_width,
                    frame_height: self.frame_height,
                    render_width: self.render_width,
                    render_height: self.render_height,
                    frame_type: fh.frame_type,
                    subsampling_x: seq.color_config.subsampling_x,
                    subsampling_y: seq.color_config.subsampling_y,
                    bit_depth: self.bit_depth,
                    order_hint: self.order_hint,
                    ..Default::default()
                };
                for j in 0..AV1_REFS_PER_FRAME {
                    r.saved_order_hints[j + AV1_REF_FRAME_LAST] =
                        self.order_hints[j + AV1_REF_FRAME_LAST];
                }
                if fh.show_existing_frame != 0 {
                    r.loop_filter_ref_deltas = self.loop_filter_ref_deltas;
                    r.loop_filter_mode_deltas = self.loop_filter_mode_deltas;
                    r.feature_enabled = self.feature_enabled;
                    r.feature_value = self.feature_value;
                } else {
                    r.loop_filter_ref_deltas = fh.loop_filter_ref_deltas;
                    r.loop_filter_mode_deltas = fh.loop_filter_mode_deltas;
                    r.feature_enabled = fh.feature_enabled;
                    r.feature_value = fh.feature_value;
                }
                self.refs[i] = r;
            }
        }
    }
}

// ============================================================================
// OBU header and fragment split (cbs_av1.c / cbs_av1_syntax_template.c)
// ============================================================================

/// `MAX_FRAGMENT_OBUS` (`cbs_av1.c`).
pub(crate) const MAX_FRAGMENT_OBUS: usize = 1 << 16;

/// `AV1RawOBUHeader` (`cbs_av1.h`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ObuHeader {
    pub obu_type: u8,
    pub obu_extension_flag: u8,
    pub obu_has_size_field: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
}

/// One unit of a `CodedBitstreamFragment`: the raw OBU bytes plus the offsets
/// of its payload.
#[derive(Debug, Clone)]
pub(crate) struct Av1Unit {
    pub type_: u8,
    pub header: ObuHeader,
    /// Whole OBU (header + size field + payload).
    pub raw: Vec<u8>,
    /// Payload offset inside `raw`.
    pub payload_start: usize,
    /// Payload size (`obu_size`).
    pub payload_size: usize,
}

impl Av1Unit {
    pub fn payload(&self) -> &[u8] {
        &self.raw[self.payload_start..self.payload_start + self.payload_size]
    }
}

/// `cbs_av1_read_leb128` (8-byte maximum, value must fit 32 bits).
fn read_leb128_u64(gb: &mut GetBitContext<'_>) -> Result<u64, i32> {
    let mut value: u64 = 0;
    for i in 0..8 {
        if gb.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let byte = gb.get_bits(8);
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    if value > u64::from(u32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `av_log2` for a u64 (floor log2, 0 for values < 2).
fn av_log2_u64(v: u64) -> u64 {
    if v < 2 {
        0
    } else {
        63 - u64::from(v.leading_zeros())
    }
}

/// `cbs_av1_write_leb128`.
fn write_leb128(pb: &mut PutBitContext, value: u64, fixed_length: usize) -> Result<(), i32> {
    let mut len = ((av_log2_u64(value) + 7) / 7) as usize;
    if fixed_length > 0 {
        if fixed_length < len {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        len = fixed_length;
    }
    for i in 0..len {
        let mut byte = ((value >> (7 * i)) & 0x7f) as u8;
        if i < len - 1 {
            byte |= 0x80;
        }
        pb.put_bits(8, u64::from(byte));
    }
    Ok(())
}

/// `cbs_av1_read_obu_header`.
pub(crate) fn read_obu_header(gb: &mut GetBitContext<'_>) -> Result<ObuHeader, i32> {
    let mut h = ObuHeader::default();
    if gb.get_bits1() != 0 {
        // obu_forbidden_bit must be 0
        return Err(AVERROR_INVALIDDATA);
    }
    h.obu_type = gb.get_bits(4) as u8;
    if h.obu_type > AV1_OBU_PADDING {
        return Err(AVERROR_INVALIDDATA);
    }
    h.obu_extension_flag = gb.get_bits1() as u8;
    h.obu_has_size_field = gb.get_bits1() as u8;
    if gb.get_bits1() != 0 {
        // obu_reserved_1bit must be 0
        return Err(AVERROR_INVALIDDATA);
    }
    if h.obu_extension_flag != 0 {
        h.temporal_id = gb.get_bits(3) as u8;
        h.spatial_id = gb.get_bits(2) as u8;
        if gb.get_bits(3) != 0 {
            // extension_header_reserved_3bits must be 0
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(h)
}

/// `cbs_av1_write_obu_header`.
pub(crate) fn write_obu_header(pb: &mut PutBitContext, h: &ObuHeader) -> Result<(), i32> {
    if h.obu_type > AV1_OBU_PADDING {
        return Err(AVERROR_INVALIDDATA);
    }
    pb.put_bits(1, 0); // obu_forbidden_bit
    pb.put_bits(4, u64::from(h.obu_type));
    pb.put_bits(1, u64::from(h.obu_extension_flag));
    pb.put_bits(1, u64::from(h.obu_has_size_field));
    pb.put_bits(1, 0); // obu_reserved_1bit
    if h.obu_extension_flag != 0 {
        pb.put_bits(3, u64::from(h.temporal_id));
        pb.put_bits(2, u64::from(h.spatial_id));
        pb.put_bits(3, 0); // extension_header_reserved_3bits
    } else if h.temporal_id != 0 || h.spatial_id != 0 {
        // infer(temporal_id, 0) / infer(spatial_id, 0) mismatch
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `cbs_av1_split_fragment`: splits a fragment (packet or extradata) into
/// OBUs.  `header` is set for extradata (allows an AV1CodecConfigurationRecord).
pub(crate) fn split_fragment(data: &[u8], header: bool) -> Result<Vec<Av1Unit>, i32> {
    let mut data = data;
    if header && !data.is_empty() && data[0] & 0x80 != 0 {
        // MP4/Matroska AV1CodecConfigurationRecord
        let config_record_version = data[0] & 0x7f;
        if config_record_version != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() <= 4 {
            if data.len() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            return Ok(Vec::new());
        }
        data = &data[4..];
    }

    let mut units = Vec::new();
    let mut size = data.len();
    while size > 0 {
        let mut gb = GetBitContext::init_get_bits(data);
        let oh = read_obu_header(&mut gb)?;
        let obu_size = if oh.obu_has_size_field != 0 {
            if gb.bits_left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            read_leb128_u64(&mut gb)?
        } else {
            size as u64 - 1 - u64::from(oh.obu_extension_flag)
        };
        let pos = gb.get_bits_count();
        debug_assert!(pos % 8 == 0 && pos as usize / 8 <= size);
        let obu_length = (pos as usize / 8)
            .checked_add(obu_size as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        if size < obu_length {
            return Err(AVERROR_INVALIDDATA);
        }
        if units.len() >= MAX_FRAGMENT_OBUS {
            return Err(AVERROR_INVALIDDATA);
        }
        units.push(Av1Unit {
            type_: oh.obu_type,
            header: oh,
            raw: data[..obu_length].to_vec(),
            payload_start: pos as usize / 8,
            payload_size: obu_size as usize,
        });
        data = &data[obu_length..];
        size -= obu_length;
    }
    Ok(units)
}

// ============================================================================
// Sequence header write (cbs_av1_syntax_template.c, WRITE side)
// ============================================================================

/// `MAX_UINT_BITS(width)`.
fn max_uint_bits(width: i32) -> u32 {
    if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    }
}

/// `fb(width, name)` on write: range `[0, MAX_UINT_BITS(width)]`.
fn write_fb(pb: &mut PutBitContext, width: i32, value: u32) -> Result<(), i32> {
    if value > max_uint_bits(width) {
        return Err(AVERROR_INVALIDDATA);
    }
    pb.put_bits(width, u64::from(value));
    Ok(())
}

/// `fc(width, name, range_min, range_max)` on write.
fn write_fc(
    pb: &mut PutBitContext,
    width: i32,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    pb.put_bits(width, u64::from(value));
    Ok(())
}

/// `infer(name, value)` on write: the stored value must match.
fn write_infer<T: PartialEq + std::fmt::Debug>(current: T, value: T) -> Result<(), i32> {
    if current != value {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `uvlc(name, range_min, range_max)` write side.
fn write_uvlc(
    pb: &mut PutBitContext,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    let zp1 = value.wrapping_add(1);
    let zeroes = if zp1 < 2 { 0 } else { 31 - zp1.leading_zeros() };
    let v = value.wrapping_sub(1u32.wrapping_shl(zeroes)).wrapping_add(1);
    for _ in 0..zeroes {
        pb.put_bits(1, 0);
    }
    pb.put_bits(1, 1);
    for i in (0..zeroes).rev() {
        pb.put_bits(1, u64::from((v >> i) & 1));
    }
    Ok(())
}

/// `color_config()` write side.
fn write_color_config(
    pb: &mut PutBitContext,
    cc: &ColorConfig,
    seq_profile: u8,
    bit_depth: &mut u8,
) -> Result<(), i32> {
    write_fb(pb, 1, u32::from(cc.high_bitdepth))?;
    if seq_profile == 2 && cc.high_bitdepth != 0 {
        write_fb(pb, 1, u32::from(cc.twelve_bit))?;
        *bit_depth = if cc.twelve_bit != 0 { 12 } else { 10 };
    } else {
        *bit_depth = if cc.high_bitdepth != 0 { 10 } else { 8 };
    }

    if seq_profile == 1 {
        write_infer(cc.mono_chrome, 0)?;
    } else {
        write_fb(pb, 1, u32::from(cc.mono_chrome))?;
    }

    write_fb(pb, 1, u32::from(cc.color_description_present_flag))?;
    if cc.color_description_present_flag != 0 {
        write_fb(pb, 8, u32::from(cc.color_primaries))?;
        write_fb(pb, 8, u32::from(cc.transfer_characteristics))?;
        write_fb(pb, 8, u32::from(cc.matrix_coefficients))?;
    } else {
        write_infer(cc.color_primaries, 2)?;
        write_infer(cc.transfer_characteristics, 2)?;
        write_infer(cc.matrix_coefficients, 2)?;
    }

    // AVCOL_PRI_BT709 = 1, AVCOL_TRC_IEC61966_2_1 = 13, AVCOL_SPC_RGB = 0.
    if cc.mono_chrome != 0 {
        write_fb(pb, 1, u32::from(cc.color_range))?;
        write_infer(cc.subsampling_x, 1)?;
        write_infer(cc.subsampling_y, 1)?;
        write_infer(cc.chroma_sample_position, 0)?; // AV1_CSP_UNKNOWN
        write_infer(cc.separate_uv_delta_q, 0)?;
    } else if cc.color_primaries == 1
        && cc.transfer_characteristics == 13
        && cc.matrix_coefficients == 0
    {
        write_infer(cc.color_range, 1)?;
        write_infer(cc.subsampling_x, 0)?;
        write_infer(cc.subsampling_y, 0)?;
        write_fb(pb, 1, u32::from(cc.separate_uv_delta_q))?;
    } else {
        write_fb(pb, 1, u32::from(cc.color_range))?;

        if seq_profile == 0 {
            write_infer(cc.subsampling_x, 1)?;
            write_infer(cc.subsampling_y, 1)?;
        } else if seq_profile == 1 {
            write_infer(cc.subsampling_x, 0)?;
            write_infer(cc.subsampling_y, 0)?;
        } else if *bit_depth == 12 {
            write_fb(pb, 1, u32::from(cc.subsampling_x))?;
            if cc.subsampling_x != 0 {
                write_fb(pb, 1, u32::from(cc.subsampling_y))?;
            } else {
                write_infer(cc.subsampling_y, 0)?;
            }
        } else {
            write_infer(cc.subsampling_x, 1)?;
            write_infer(cc.subsampling_y, 0)?;
        }
        if cc.subsampling_x != 0 && cc.subsampling_y != 0 {
            write_fc(pb, 2, u32::from(cc.chroma_sample_position), 0, 2)?;
        }
        write_fb(pb, 1, u32::from(cc.separate_uv_delta_q))?;
    }
    Ok(())
}

/// `timing_info()` write side.
fn write_timing_info(pb: &mut PutBitContext, ti: &TimingInfo) -> Result<(), i32> {
    write_fc(pb, 32, ti.num_units_in_display_tick, 1, u32::MAX)?;
    write_fc(pb, 32, ti.time_scale, 1, u32::MAX)?;
    write_fb(pb, 1, u32::from(ti.equal_picture_interval))?;
    if ti.equal_picture_interval != 0 {
        write_uvlc(pb, ti.num_ticks_per_picture_minus_1, 0, u32::MAX - 1)?;
    }
    Ok(())
}

/// `decoder_model_info()` write side.
fn write_decoder_model_info(pb: &mut PutBitContext, dmi: &DecoderModelInfo) -> Result<(), i32> {
    write_fb(pb, 5, u32::from(dmi.buffer_delay_length_minus_1))?;
    write_fc(pb, 32, dmi.num_units_in_decoding_tick, 1, u32::MAX)?;
    write_fb(pb, 5, u32::from(dmi.buffer_removal_time_length_minus_1))?;
    write_fb(pb, 5, u32::from(dmi.frame_presentation_time_length_minus_1))?;
    Ok(())
}

/// `sequence_header_obu()` write side.  `bit_depth` mirrors the C context
/// update in `color_config`.
pub(crate) fn write_sequence_header(
    pb: &mut PutBitContext,
    seq: &SequenceHeader,
) -> Result<(), i32> {
    write_fc(pb, 3, u32::from(seq.seq_profile), 0, 2)?;
    write_fb(pb, 1, u32::from(seq.still_picture))?;
    write_fb(pb, 1, u32::from(seq.reduced_still_picture_header))?;

    if seq.reduced_still_picture_header != 0 {
        write_infer(seq.timing_info_present_flag, 0)?;
        write_infer(seq.decoder_model_info_present_flag, 0)?;
        write_infer(seq.initial_display_delay_present_flag, 0)?;
        write_infer(seq.operating_points_cnt_minus_1, 0)?;
        write_infer(seq.operating_point_idc[0], 0)?;
        write_fb(pb, 5, u32::from(seq.seq_level_idx[0]))?;
        write_infer(seq.seq_tier[0], 0)?;
        write_infer(seq.decoder_model_present_for_this_op[0], 0)?;
        write_infer(seq.initial_display_delay_present_for_this_op[0], 0)?;
    } else {
        write_fb(pb, 1, u32::from(seq.timing_info_present_flag))?;
        if seq.timing_info_present_flag != 0 {
            write_timing_info(pb, &seq.timing_info)?;
            write_fb(pb, 1, u32::from(seq.decoder_model_info_present_flag))?;
            if seq.decoder_model_info_present_flag != 0 {
                write_decoder_model_info(pb, &seq.decoder_model_info)?;
            }
        } else {
            write_infer(seq.decoder_model_info_present_flag, 0)?;
        }
        write_fb(pb, 1, u32::from(seq.initial_display_delay_present_flag))?;
        write_fb(pb, 5, u32::from(seq.operating_points_cnt_minus_1))?;
        for i in 0..=seq.operating_points_cnt_minus_1 as usize {
            write_fb(pb, 12, u32::from(seq.operating_point_idc[i]))?;
            write_fb(pb, 5, u32::from(seq.seq_level_idx[i]))?;
            if seq.seq_level_idx[i] > 7 {
                write_fb(pb, 1, u32::from(seq.seq_tier[i]))?;
            } else {
                write_infer(seq.seq_tier[i], 0)?;
            }
            if seq.decoder_model_info_present_flag != 0 {
                write_fb(pb, 1, u32::from(seq.decoder_model_present_for_this_op[i]))?;
                if seq.decoder_model_present_for_this_op[i] != 0 {
                    let n = i32::from(seq.decoder_model_info.buffer_delay_length_minus_1) + 1;
                    pb.put_bits(n, u64::from(seq.decoder_buffer_delay[i]));
                    pb.put_bits(n, u64::from(seq.encoder_buffer_delay[i]));
                    write_fb(pb, 1, u32::from(seq.low_delay_mode_flag[i]))?;
                }
            } else {
                write_infer(seq.decoder_model_present_for_this_op[i], 0)?;
            }
            if seq.initial_display_delay_present_flag != 0 {
                write_fb(
                    pb,
                    1,
                    u32::from(seq.initial_display_delay_present_for_this_op[i]),
                )?;
                if seq.initial_display_delay_present_for_this_op[i] != 0 {
                    write_fb(pb, 4, u32::from(seq.initial_display_delay_minus_1[i]))?;
                }
            }
        }
    }

    write_fb(pb, 4, u32::from(seq.frame_width_bits_minus_1))?;
    write_fb(pb, 4, u32::from(seq.frame_height_bits_minus_1))?;
    write_fb(
        pb,
        i32::from(seq.frame_width_bits_minus_1) + 1,
        u32::from(seq.max_frame_width_minus_1),
    )?;
    write_fb(
        pb,
        i32::from(seq.frame_height_bits_minus_1) + 1,
        u32::from(seq.max_frame_height_minus_1),
    )?;

    if seq.reduced_still_picture_header != 0 {
        write_infer(seq.frame_id_numbers_present_flag, 0)?;
    } else {
        write_fb(pb, 1, u32::from(seq.frame_id_numbers_present_flag))?;
    }
    if seq.frame_id_numbers_present_flag != 0 {
        write_fb(pb, 4, u32::from(seq.delta_frame_id_length_minus_2))?;
        write_fb(pb, 3, u32::from(seq.additional_frame_id_length_minus_1))?;
    }

    write_fb(pb, 1, u32::from(seq.use_128x128_superblock))?;
    write_fb(pb, 1, u32::from(seq.enable_filter_intra))?;
    write_fb(pb, 1, u32::from(seq.enable_intra_edge_filter))?;

    if seq.reduced_still_picture_header != 0 {
        write_infer(seq.enable_interintra_compound, 0)?;
        write_infer(seq.enable_masked_compound, 0)?;
        write_infer(seq.enable_warped_motion, 0)?;
        write_infer(seq.enable_dual_filter, 0)?;
        write_infer(seq.enable_order_hint, 0)?;
        write_infer(seq.enable_jnt_comp, 0)?;
        write_infer(seq.enable_ref_frame_mvs, 0)?;
        write_infer(
            seq.seq_force_screen_content_tools,
            AV1_SELECT_SCREEN_CONTENT_TOOLS,
        )?;
        write_infer(seq.seq_force_integer_mv, AV1_SELECT_INTEGER_MV)?;
    } else {
        write_fb(pb, 1, u32::from(seq.enable_interintra_compound))?;
        write_fb(pb, 1, u32::from(seq.enable_masked_compound))?;
        write_fb(pb, 1, u32::from(seq.enable_warped_motion))?;
        write_fb(pb, 1, u32::from(seq.enable_dual_filter))?;
        write_fb(pb, 1, u32::from(seq.enable_order_hint))?;
        if seq.enable_order_hint != 0 {
            write_fb(pb, 1, u32::from(seq.enable_jnt_comp))?;
            write_fb(pb, 1, u32::from(seq.enable_ref_frame_mvs))?;
        } else {
            write_infer(seq.enable_jnt_comp, 0)?;
            write_infer(seq.enable_ref_frame_mvs, 0)?;
        }
        write_fb(pb, 1, u32::from(seq.seq_choose_screen_content_tools))?;
        if seq.seq_choose_screen_content_tools != 0 {
            write_infer(
                seq.seq_force_screen_content_tools,
                AV1_SELECT_SCREEN_CONTENT_TOOLS,
            )?;
        } else {
            write_fb(pb, 1, u32::from(seq.seq_force_screen_content_tools))?;
        }
        if seq.seq_force_screen_content_tools > 0 {
            write_fb(pb, 1, u32::from(seq.seq_choose_integer_mv))?;
            if seq.seq_choose_integer_mv != 0 {
                write_infer(seq.seq_force_integer_mv, AV1_SELECT_INTEGER_MV)?;
            } else {
                write_fb(pb, 1, u32::from(seq.seq_force_integer_mv))?;
            }
        } else {
            write_infer(seq.seq_force_integer_mv, AV1_SELECT_INTEGER_MV)?;
        }
        if seq.enable_order_hint != 0 {
            write_fb(pb, 3, u32::from(seq.order_hint_bits_minus_1))?;
        }
    }

    write_fb(pb, 1, u32::from(seq.enable_superres))?;
    write_fb(pb, 1, u32::from(seq.enable_cdef))?;
    write_fb(pb, 1, u32::from(seq.enable_restoration))?;

    let mut bit_depth = 8u8;
    write_color_config(pb, &seq.color_config, seq.seq_profile, &mut bit_depth)?;

    write_fb(pb, 1, u32::from(seq.film_grain_params_present))?;
    Ok(())
}

// ============================================================================
// Trailing bits (cbs_av1_syntax_template.c)
// ============================================================================

/// `trailing_bits(nb_bits)` write side: a one bit then zeros.
pub(crate) fn write_trailing_bits(pb: &mut PutBitContext, nb_bits: i32) -> Result<(), i32> {
    debug_assert!(nb_bits > 0);
    pb.put_bits(1, 1);
    for _ in 1..nb_bits {
        pb.put_bits(1, 0);
    }
    Ok(())
}

/// `byte_alignment()` write side.
pub(crate) fn write_byte_alignment(pb: &mut PutBitContext) {
    while pb.put_bits_count() % 8 != 0 {
        pb.put_bits(1, 0);
    }
}

// ============================================================================
// CodedBitstreamContext read side (cbs_av1.c read_unit)
// ============================================================================

/// `AV1RawTileGroup` fields used by the read path.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TileGroup {
    pub tile_start_and_end_present_flag: u8,
    pub tg_start: u32,
    pub tg_end: u32,
}

/// One `CodedBitstreamContext` for AV1: the syntax-template context plus the
/// sequence header and the stored frame header (for redundant headers).
pub(crate) struct Av1Cbs {
    pub cbs: CbsAv1Context,
    pub seq: SequenceHeader,
    pub have_seq: bool,
    /// Bits of the last uncompressed frame header (`priv->frame_header`,
    /// `priv->frame_header_size`).
    stored_header: Vec<u8>,
    stored_header_bits: usize,
    /// Last parsed frame header (the C stores a pointer to the unit content).
    pub frame: FrameHeader,
    /// Last parsed tile group header.
    pub last_tile_group: TileGroup,
}

impl Default for Av1Cbs {
    fn default() -> Self {
        Self {
            cbs: CbsAv1Context::default(),
            seq: SequenceHeader::default(),
            have_seq: false,
            stored_header: Vec::new(),
            stored_header_bits: 0,
            frame: FrameHeader::default(),
            last_tile_group: TileGroup::default(),
        }
    }
}

/// Read `n` bits (MSB first) at bit offset `pos` of `data`.
fn bits_at(data: &[u8], pos: usize, n: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..n {
        let bit = pos + i;
        let byte = data.get(bit >> 3).copied().unwrap_or(0);
        v = (v << 1) | u32::from((byte >> (7 - (bit & 7))) & 1);
    }
    v
}

impl Av1Cbs {
    /// `sequence_header_obu` on the read side, keeping the sequence header.
    pub fn read_sequence_header(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let mut seq = SequenceHeader::default();
        self.cbs.read_sequence_header(gb, &mut seq)?;
        self.seq = seq;
        self.have_seq = true;
        Ok(())
    }

    /// `cbs_av1_get_payload_bytes_left`: size of the payload up to the last
    /// nonzero byte (trailing bits/zeroes excluded), on a copy of the reader.
    fn payload_bytes_left(gb: &GetBitContext<'_>) -> usize {
        let mut tmp = gb.clone_ctx();
        let mut size = 0usize;
        let mut i = 0usize;
        while tmp.bits_left() >= 8 {
            if tmp.get_bits(8) != 0 {
                size = i;
            }
            i += 1;
        }
        size
    }

    /// `read_trailing_bits`: exactly one 1 bit followed by zeros.
    fn read_trailing_bits(gb: &mut GetBitContext<'_>, nb_bits: i64) -> Result<(), i32> {
        debug_assert!(nb_bits > 0);
        if gb.get_bits1() != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut nb = nb_bits - 1;
        while nb > 0 {
            if gb.get_bits1() != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            nb -= 1;
        }
        Ok(())
    }

    /// `byte_alignment()` read side.
    fn read_byte_alignment(gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        while gb.get_bits_count() % 8 != 0 {
            if gb.get_bits1() != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    /// `frame_header_obu` (the wrapper around `uncompressed_header`).
    fn read_frame_header_obu(
        &mut self,
        gb: &mut GetBitContext<'_>,
        redundant: bool,
    ) -> Result<(), i32> {
        if self.cbs.seen_frame_header {
            if !redundant {
                // "Invalid repeated frame header OBU."
                return Err(AVERROR_INVALIDDATA);
            }
            // Compare the redundant header with the stored one.
            let mut i = 0usize;
            while i < self.stored_header_bits {
                let b = (self.stored_header_bits - i).min(8);
                let val = gb.get_bits(b as i32);
                if val != bits_at(&self.stored_header, i, b) {
                    return Err(AVERROR_INVALIDDATA);
                }
                i += 8;
            }
        } else {
            // A redundant frame header read as a normal one is accepted.
            let start_pos = gb.get_bits_count();
            let mut fh = FrameHeader::default();
            self.cbs.read_uncompressed_header(gb, &self.seq, &mut fh)?;
            self.cbs.tile_num = 0;
            if fh.show_existing_frame != 0 {
                self.cbs.seen_frame_header = false;
            } else {
                self.cbs.seen_frame_header = true;
                let end_pos = gb.get_bits_count();
                self.stored_header_bits = (end_pos - start_pos).max(0) as usize;
                let bytes = self.stored_header_bits.div_ceil(8);
                self.stored_header.clear();
                for i in 0..self.stored_header_bits {
                    let bit = bits_at(gb.buffer(), start_pos as usize + i, 1) as u8;
                    if i % 8 == 0 {
                        self.stored_header.push(0);
                    }
                    let last = self.stored_header.last_mut().unwrap();
                    *last |= bit << (7 - (i % 8));
                }
                debug_assert_eq!(self.stored_header.len(), bytes);
            }
            self.frame = fh;
        }
        Ok(())
    }

    /// `tile_group_obu` read side.
    fn read_tile_group(&mut self, gb: &mut GetBitContext<'_>) -> Result<TileGroup, i32> {
        let mut tg = TileGroup::default();
        let num_tiles = i32::from(self.cbs.tile_cols) * i32::from(self.cbs.tile_rows);
        if num_tiles > 1 {
            tg.tile_start_and_end_present_flag = gb.get_bits1() as u8;
        }
        if num_tiles == 1 || tg.tile_start_and_end_present_flag == 0 {
            tg.tg_start = 0;
            tg.tg_end = (num_tiles - 1) as u32;
        } else {
            let tile_bits = tile_log2(1, i32::from(self.cbs.tile_cols))
                + tile_log2(1, i32::from(self.cbs.tile_rows));
            tg.tg_start = read_range(
                gb,
                tile_bits,
                self.cbs.tile_num as u32,
                (num_tiles - 1) as u32,
            )?;
            tg.tg_end = read_range(gb, tile_bits, tg.tg_start, (num_tiles - 1) as u32)?;
        }
        self.cbs.tile_num = tg.tg_end as u16 + 1;
        Self::read_byte_alignment(gb)?;

        self.last_tile_group = tg;

        // Reset header for next frame.
        if tg.tg_end as i32 == num_tiles - 1 {
            self.cbs.seen_frame_header = false;
        }
        Ok(tg)
    }

    /// `metadata_obu` read side (bit-exact consumption; the values are not
    /// kept because metadata OBUs are carried through raw).
    fn read_metadata(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let metadata_type = read_leb128_u64(gb)? as u32;
        match metadata_type {
            1 => {
                // HDR CLL
                read_unsigned(gb, 16)?;
                read_unsigned(gb, 16)?;
            }
            2 => {
                // HDR MDCV
                for _ in 0..3 {
                    read_unsigned(gb, 16)?;
                    read_unsigned(gb, 16)?;
                }
                read_unsigned(gb, 16)?;
                read_unsigned(gb, 16)?;
                read_unsigned(gb, 32)?;
                read_unsigned(gb, 32)?;
            }
            3 => {
                // Scalability
                let scalability_mode_idc = read_unsigned(gb, 8)?;
                if scalability_mode_idc == 14 {
                    // AV1_SCALABILITY_SS: scalability_structure()
                    if !self.have_seq {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let spatial_layers_cnt_minus_1 = read_unsigned(gb, 2)?;
                    let dims_present = gb.get_bits1();
                    let desc_present = gb.get_bits1();
                    let tg_present = gb.get_bits1();
                    read_range(gb, 3, 0, 0)?; // reserved
                    if dims_present != 0 {
                        for _ in 0..=spatial_layers_cnt_minus_1 {
                            read_range(gb, 16, 0, u32::from(self.seq.max_frame_width_minus_1) + 1)?;
                            read_range(
                                gb,
                                16,
                                0,
                                u32::from(self.seq.max_frame_height_minus_1) + 1,
                            )?;
                        }
                    }
                    if desc_present != 0 {
                        for _ in 0..=spatial_layers_cnt_minus_1 {
                            read_unsigned(gb, 8)?;
                        }
                    }
                    if tg_present != 0 {
                        let temporal_group_size = read_unsigned(gb, 8)?;
                        for _ in 0..temporal_group_size {
                            read_unsigned(gb, 3)?;
                            gb.get_bits1();
                            gb.get_bits1();
                            let ref_cnt = read_unsigned(gb, 3)?;
                            for _ in 0..ref_cnt {
                                read_unsigned(gb, 8)?;
                            }
                        }
                    }
                }
            }
            4 => {
                // ITU-T T.35
                let country_code = read_unsigned(gb, 8)?;
                if country_code == 0xff {
                    read_unsigned(gb, 8)?;
                }
                let payload_size = Self::payload_bytes_left(gb);
                for _ in 0..payload_size {
                    read_range(gb, 8, 0, 0xff)?;
                }
            }
            5 => {
                // Timecode
                read_unsigned(gb, 5)?;
                let full_timestamp_flag = gb.get_bits1();
                gb.get_bits1();
                gb.get_bits1();
                read_unsigned(gb, 9)?;
                if full_timestamp_flag != 0 {
                    read_range(gb, 6, 0, 59)?;
                    read_range(gb, 6, 0, 59)?;
                    read_range(gb, 5, 0, 23)?;
                } else {
                    let seconds_flag = gb.get_bits1();
                    if seconds_flag != 0 {
                        read_range(gb, 6, 0, 59)?;
                        let minutes_flag = gb.get_bits1();
                        if minutes_flag != 0 {
                            read_range(gb, 6, 0, 59)?;
                            let hours_flag = gb.get_bits1();
                            if hours_flag != 0 {
                                read_range(gb, 5, 0, 23)?;
                            }
                        }
                    }
                }
                let time_offset_length = read_unsigned(gb, 5)?;
                if time_offset_length > 0 {
                    read_unsigned(gb, time_offset_length as i32)?;
                }
            }
            _ => {
                let payload_size = Self::payload_bytes_left(gb);
                for _ in 0..payload_size {
                    read_unsigned(gb, 8)?;
                }
            }
        }
        Ok(())
    }

    /// `cbs_av1_read_unit`: parse one OBU, updating the CBS state.  This is
    /// the same sequence of operations as the C read_unit (including the
    /// trailing-bits check); unit content is not stored.
    pub fn read_unit(&mut self, unit: &Av1Unit) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(&unit.raw);
        let oh = read_obu_header(&mut gb)?;
        let obu_size = if oh.obu_has_size_field != 0 {
            read_leb128_u64(&mut gb)?
        } else {
            if unit.raw.len() < 1 + usize::from(oh.obu_extension_flag) {
                return Err(AVERROR_INVALIDDATA);
            }
            (unit.raw.len() - 1 - usize::from(oh.obu_extension_flag)) as u64
        };
        let start_pos = gb.get_bits_count();

        match oh.obu_type {
            AV1_OBU_SEQUENCE_HEADER => {
                self.read_sequence_header(&mut gb)?;
            }
            AV1_OBU_TEMPORAL_DELIMITER => {
                self.cbs.seen_frame_header = false;
            }
            AV1_OBU_FRAME_HEADER | AV1_OBU_REDUNDANT_FRAME_HEADER => {
                if !self.have_seq {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.read_frame_header_obu(&mut gb, oh.obu_type == AV1_OBU_REDUNDANT_FRAME_HEADER)?;
            }
            AV1_OBU_FRAME => {
                if !self.have_seq {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.read_frame_header_obu(&mut gb, false)?;
                Self::read_byte_alignment(&mut gb)?;
                if !self.cbs.seen_frame_header {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.read_tile_group(&mut gb)?;
            }
            AV1_OBU_TILE_GROUP => {
                if !self.have_seq {
                    return Err(AVERROR_INVALIDDATA);
                }
                if !self.cbs.seen_frame_header {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.read_tile_group(&mut gb)?;
            }
            AV1_OBU_METADATA => {
                self.read_metadata(&mut gb)?;
            }
            AV1_OBU_PADDING => {
                let payload_size = Self::payload_bytes_left(&gb);
                for _ in 0..payload_size {
                    read_range(&mut gb, 8, 0, 0xff)?;
                }
            }
            _ => {
                // AV1_OBU_TILE_LIST is compiled out upstream? It is
                // supported by cbs_av1 (CBS_AV1_OBU_TILE_LIST); the read
                // syntax is ported here.
                if oh.obu_type == AV1_OBU_TILE_LIST {
                    // tile_list_obu
                    read_unsigned(&mut gb, 8)?; // output_frame_width_in_tiles_minus_1
                    read_unsigned(&mut gb, 8)?; // output_frame_height_in_tiles_minus_1
                    read_unsigned(&mut gb, 16)?; // tile_count_minus_1
                } else {
                    return Err(rustmpeg_util::error::averror(38)); // AVERROR(ENOSYS)
                }
            }
        }

        let end_pos = gb.get_bits_count();
        debug_assert!(end_pos <= unit.raw.len() as i32 * 8);

        if obu_size > 0
            && oh.obu_type != AV1_OBU_TILE_GROUP
            && oh.obu_type != AV1_OBU_TILE_LIST
            && oh.obu_type != AV1_OBU_FRAME
        {
            let nb_bits = obu_size as i64 * 8 + i64::from(start_pos) - i64::from(end_pos);
            if nb_bits <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            Self::read_trailing_bits(&mut gb, nb_bits)?;
        }

        Ok(())
    }
}

/// `cbs_av1_write_obu` in raw-payload form: the OBU header is re-emitted
/// (always with a size field, like C) followed by the payload.  When
/// `payload_override` is given it replaces the unit payload (already
/// including trailing bits).
pub(crate) fn write_unit(unit: &Av1Unit, payload_override: Option<&[u8]>) -> Result<Vec<u8>, i32> {
    let payload = match payload_override {
        Some(p) => p,
        None => unit.payload(),
    };
    let mut pb = PutBitContext::new();
    let mut oh = unit.header;
    oh.obu_has_size_field = 1;
    write_obu_header(&mut pb, &oh)?;
    write_leb128(&mut pb, payload.len() as u64, 0)?;
    pb.flush_put_bits();
    let mut out = pb.output().to_vec();
    out.extend_from_slice(payload);
    Ok(out)
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    #[test]
    fn reduced_still_picture_header_roundtrip() {
        let mut seq = SequenceHeader::default();
        seq.seq_profile = 0;
        seq.still_picture = 1;
        seq.reduced_still_picture_header = 1;
        seq.seq_level_idx[0] = 7;
        seq.frame_width_bits_minus_1 = 5;
        seq.frame_height_bits_minus_1 = 5;
        seq.max_frame_width_minus_1 = 63;
        seq.max_frame_height_minus_1 = 47;
        // Values inferred by the reader for reduced headers.
        seq.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
        seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
        seq.color_config = ColorConfig {
            color_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            subsampling_x: 1,
            subsampling_y: 1,
            ..ColorConfig::default()
        };

        let mut pb = PutBitContext::new();
        write_sequence_header(&mut pb, &seq).unwrap();
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();

        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut cbs = CbsAv1Context::default();
        let mut got = SequenceHeader::default();
        cbs.read_sequence_header(&mut gb, &mut got).unwrap();

        assert_eq!(got.seq_profile, 0);
        assert_eq!(got.still_picture, 1);
        assert_eq!(got.reduced_still_picture_header, 1);
        assert_eq!(got.seq_level_idx[0], 7);
        assert_eq!(got.max_frame_width_minus_1, 63);
        assert_eq!(got.max_frame_height_minus_1, 47);
        assert_eq!(got.color_config.subsampling_x, 1);
        assert_eq!(got.color_config.subsampling_y, 1);
        assert_eq!(got.film_grain_params_present, 0);
    }

    #[test]
    fn obu_header_roundtrip() {
        let h = ObuHeader {
            obu_type: AV1_OBU_FRAME,
            obu_extension_flag: 1,
            obu_has_size_field: 1,
            temporal_id: 5,
            spatial_id: 2,
        };
        let mut pb = PutBitContext::new();
        write_obu_header(&mut pb, &h).unwrap();
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let got = read_obu_header(&mut gb).unwrap();
        assert_eq!(got.obu_type, h.obu_type);
        assert_eq!(got.obu_extension_flag, 1);
        assert_eq!(got.obu_has_size_field, 1);
        assert_eq!(got.temporal_id, 5);
        assert_eq!(got.spatial_id, 2);
    }

    #[test]
    fn leb128_roundtrip() {
        for v in [0u64, 1, 127, 128, 300, 0xFFFF, u64::from(u32::MAX)] {
            let mut pb = PutBitContext::new();
            write_leb128(&mut pb, v, 0).unwrap();
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            assert_eq!(read_leb128_u64(&mut gb).unwrap(), v);
        }
    }
}