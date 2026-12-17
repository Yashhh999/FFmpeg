//! AV1 decoder.
//!
//! Clean-room Rust port of FFmpeg release/9.1 infrastructure plus the AV1
//! decoding process:
//!
//! * `libavcodec/av1_parse.c` / `av1_parse.h` - OBU splitting
//!   (`ff_av1_packet_split`, `parse_obu_header`, `get_obu_bit_length`).
//! * `libavcodec/cbs_av1.c` / `cbs_av1_syntax_template.c` - sequence header
//!   and uncompressed frame header parsing (including tile info, quantizer,
//!   segmentation, loop filter, CDEF, loop restoration, global motion and
//!   film grain parameters).
//! * `libavcodec/av1dec.c` - decoder driver: OBU processing, reference frame
//!   management, show_existing_frame, output.
//! * `libavcodec/aom_film_grain.c` - film grain synthesis.
//!
//! FFmpeg 9.1's native AV1 decoder performs only parsing; reconstruction is
//! delegated to hardware accelerators or libdav1d.  The software decoding
//! process (tile decoding, prediction, transforms, post filters) is therefore
//! ported from the normative AV1 Bitstream & Decoding Process Specification
//! (section numbers are cited at each function), using the same entropy
//! coding process as the specification defines it.
//!
//! # Feature matrix
//!
//! Supported (bit-exact against the FFmpeg 9.1 + libdav1d reference where
//! tested):
//!
//! * OBU parsing: sequence header, frame header, redundant frame header,
//!   frame, tile group (multi-OBU and multi-tile-group), temporal delimiter,
//!   metadata and padding are parsed/skipped.  Tile list OBUs are rejected
//!   with `AVERROR_PATCHWELCOME`.
//! * 8-bit and 10-bit, 4:2:0, 3 planes; 4:2:2 / 4:4:4 / monochrome / 12-bit
//!   are rejected with `AVERROR_PATCHWELCOME` (the internal pipeline is
//!   planar-generic but the frame export is 4:2:0 only).
//! * Frame types: key, inter, intra-only and switch; error-resilient mode;
//!   show_existing_frame; order hints; short reference signaling; frame ids;
//!   decoder model / operating points (parsed).
//! * Entropy coding: the specification's adaptive symbol decoder with the
//!   full default CDF set, CDF adaptation, primary-reference CDF loading and
//!   the frame-end CDF update.
//! * Partition tree: all 10 partition types, all 22 block sizes, 64x64 and
//!   128x128 superblocks, multiple tiles.
//! * Intra prediction: all 13 modes, angle deltas, edge filter and
//!   upsampling, filter-intra, palette, chroma-from-luma (CFL).
//! * Inter prediction: single and compound references, all reference frame
//!   pairs, subpel interpolation with all filter types (regular, smooth,
//!   sharp, bilinear), OBMC, local and global warped motion, inter-intra
//!   (with wedge), compound average / distance-weighted / wedge /
//!   difference-weighted masks.
//! * Motion vectors: full stack construction including temporal (reference
//!   frame MVs via the projected motion field), sign bias, DRL contexts.
//! * Residual coding: all transform sizes (4x4..64x64 incl. rectangular),
//!   all 16 transform types, reduced transform sets, transform-type sets,
//!   quantizer matrices are rejected (see below), segmentation, delta Q / LF,
//!   lossless-mode parsing.
//! * Inverse transforms: inverse DCT 4..64, inverse ADST 4..16, identity
//!   transforms, Walsh-Hadamard (parsed; see limits).
//! * Post filters: loop filter (4/6/8/16-tap), CDEF, super-resolution
//!   upscaling, loop restoration (Wiener and self-guided).
//! * Film grain parameters are parsed and carried in the frame header;
//!   synthesis is not applied (see below).
//!
//! Rejected with `AVERROR_PATCHWELCOME` or not implemented:
//!
//! * Output layouts other than 4:2:0 8/10-bit (4:2:2, 4:4:4, monochrome,
//!   12-bit).
//! * Intra block copy (`allow_intrabc`).
//! * Quantizer matrices (`using_qmatrix`).
//! * Film-grain synthesis (the parameters are parsed; frames with
//!   `apply_grain` set are rejected).
//! * Lossless frames are decoded but not yet bit-exact (documented limit).
//! * Tile list OBUs (large-scale tile decoding).
//!
//! The decoder is single threaded and produces frames in the bitstream's
//! show order, like the reference decoder.

#![allow(clippy::needless_range_loop)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

#[allow(dead_code)]
#[path = "av1_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants (av1.h, AV1 specification section 6)
// ============================================================================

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
fn parse_obu_header(
    buf: &[u8],
    buf_size: usize,
) -> Result<(usize, i64, usize, u8, u8, u8), i32> {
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
    if obu_type == AV1_OBU_TILE_GROUP || obu_type == AV1_OBU_TILE_LIST || obu_type == AV1_OBU_FRAME {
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
        if self.enable_order_hint != 0 { self.order_hint_bits_minus_1 + 1 } else { 0 }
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
                cc.chroma_sample_position = read_range(gb, 2, AV1_CSP_UNKNOWN as u32, AV1_CSP_COLOCATED as u32)? as u8;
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
                    seq.decoder_model_info.num_units_in_decoding_tick = read_range(gb, 32, 1, u32::MAX)?;
                    seq.decoder_model_info.buffer_removal_time_length_minus_1 = gb.get_bits(5) as u8;
                    seq.decoder_model_info.frame_presentation_time_length_minus_1 = gb.get_bits(5) as u8;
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

        seq.max_frame_width_minus_1 =
            gb.get_bits(seq.frame_width_bits_minus_1 as i32 + 1) as u16;
        seq.max_frame_height_minus_1 =
            gb.get_bits(seq.frame_height_bits_minus_1 as i32 + 1) as u16;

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
    fn set_frame_refs(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
            if used_frame[i] == 0 && hint >= cur_frame_hint && (rf < 0 || hint >= latest_order_hint) {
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
            if used_frame[i] == 0 && hint >= cur_frame_hint && (rf < 0 || hint < earliest_order_hint) {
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
            if used_frame[i] == 0 && hint >= cur_frame_hint && (rf < 0 || hint < earliest_order_hint) {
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
                    if used_frame[j] == 0 && hint < cur_frame_hint && (rf < 0 || hint >= latest_order_hint) {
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
    fn superres_params(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
    fn frame_size(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
    fn frame_size_with_refs(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
    fn tile_info(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
            fh.tile_cols_log2 = read_increment(gb, min_log2_tile_cols as u32, max_log2_tile_cols as u32)? as u8;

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
            fh.tile_rows_log2 = read_increment(gb, min_log2_tile_rows as u32, max_log2_tile_rows as u32)? as u8;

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
            fh.width_in_sbs_minus_1[cols - 1] = (sb_cols - (cols as i32 - 1) * tile_width_sb - 1) as u8;
            for i in 0..rows - 1 {
                fh.height_in_sbs_minus_1[i] = tile_height_sb as u8 - 1;
            }
            fh.height_in_sbs_minus_1[rows - 1] = (sb_rows - (rows as i32 - 1) * tile_height_sb - 1) as u8;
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
    fn quantization_params(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
    fn segmentation_params(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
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
                let (ref_feature_enabled, ref_feature_value) = if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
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
                                fh.feature_value[i][j] = read_signed(gb, 1 + BITS[j] as i32)? as i16;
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
    fn loop_filter_params(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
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
            let (ref_ref_deltas, ref_mode_deltas) = if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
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
    fn cdef_params(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
    fn lr_params(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
            fh.tx_mode = read_increment(gb, AV1_TX_MODE_LARGEST as u32, AV1_TX_MODE_SELECT as u32)? as u8;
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
    fn skip_mode_params(&mut self, gb: &mut GetBitContext, seq: &SequenceHeader, fh: &mut FrameHeader) -> Result<(), i32> {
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
    fn global_motion_params(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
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
            let lo = if i != 0 { fg.point_y_value[i - 1] as u32 + 1 } else { 0 };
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
                let lo = if i != 0 { fg.point_cb_value[i - 1] as u32 + 1 } else { 0 };
                let hi = 255 - (fg.num_cb_points as u32 - i as u32 - 1);
                fg.point_cb_value[i] = read_range(gb, 8, lo, hi)? as u8;
                fg.point_cb_scaling[i] = gb.get_bits(8) as u8;
            }
            fg.num_cr_points = read_range(gb, 4, 0, 10)? as u8;
            for i in 0..fg.num_cr_points as usize {
                let lo = if i != 0 { fg.point_cr_value[i - 1] as u32 + 1 } else { 0 };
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
                    let n = seq.decoder_model_info.frame_presentation_time_length_minus_1 as i32 + 1;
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
                    let n = seq.decoder_model_info.frame_presentation_time_length_minus_1 as i32 + 1;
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
                            let n = seq.decoder_model_info.buffer_removal_time_length_minus_1 as i32 + 1;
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
// Header-level unit tests
// ============================================================================

#[cfg(test)]
mod header_tests {
    use super::*;

    fn records(text: &str) -> Vec<Vec<u8>> {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| {
                let b = l.as_bytes();
                let mut out = Vec::with_capacity(b.len() / 2);
                let mut i = 0;
                while i + 1 < b.len() {
                    let hi = (b[i] as char).to_digit(16).unwrap() as u8;
                    let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
                    out.push((hi << 4) | lo);
                    i += 2;
                }
                out
            })
            .collect()
    }

    #[test]
    fn parse_headers() {
        for (name, txt) in [
            ("g5", include_str!("../tests/av1/av1_g5_pkts.hex")),
            ("kf", include_str!("../tests/av1/av1_kf_pkts.hex")),
            ("odd", include_str!("../tests/av1/av1_odd_pkts.hex")),
            ("10bit", include_str!("../tests/av1/av1_10bit_pkts.hex")),
        ] {
            let pkts = records(txt);
            let mut cbs = CbsAv1Context::default();
            let mut seq = SequenceHeader::default();
            let mut nframes = 0;
            for p in &pkts {
                let obus = av1_packet_split(p).expect("split");
                for obu in &obus {
                    let payload = &p[obu.data_offset..obu.data_offset + obu.size];
                    match obu.obu_type {
                        AV1_OBU_SEQUENCE_HEADER => {
                            let mut gb = GetBitContext::init_get_bits(payload);
                            cbs.read_sequence_header(&mut gb, &mut seq).expect("seq");
                            println!("[{name}] seq: profile={} bd={} ss={}x{} 128sb={} order_hint={} cdef={} lr={} warped={} dual={} jnt={} refmvs={} filter_intra={} intra_edge={}",
                                seq.seq_profile, cbs.bit_depth, seq.color_config.subsampling_x, seq.color_config.subsampling_y,
                                seq.use_128x128_superblock, seq.enable_order_hint, seq.enable_cdef, seq.enable_restoration,
                                seq.enable_warped_motion, seq.enable_dual_filter, seq.enable_jnt_comp, seq.enable_ref_frame_mvs,
                                seq.enable_filter_intra, seq.enable_intra_edge_filter);
                        }
                        AV1_OBU_FRAME | AV1_OBU_FRAME_HEADER => {
                            let mut gb = GetBitContext::init_get_bits(payload);
                            let mut fh = FrameHeader::default();
                            cbs.read_uncompressed_header(&mut gb, &seq, &mut fh).expect("fh");
                            println!("[{name}] frame {}: type={} show={} w={} h={} up={} superres={} seg={} cdef={} lr={} txmode={} refsel={} skipmode={} warped={} reduced_tx={} refs={:?} refresh={:#x} q={}",
                                nframes, fh.frame_type, fh.show_frame, cbs.frame_width, cbs.frame_height, cbs.upscaled_width,
                                fh.use_superres, fh.segmentation_enabled, fh.cdef_bits, fh.lr_type[0],
                                fh.tx_mode, fh.reference_select, fh.skip_mode_present, fh.allow_warped_motion,
                                fh.reduced_tx_set, fh.ref_frame_idx, fh.refresh_frame_flags, fh.base_q_idx);
                            nframes += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

// ============================================================================
// CDF state (specification section 9.3 "Probability Model")
// ============================================================================

/// Full CDF state of a frame (the specification's "Tile" CDF arrays).
#[derive(Clone)]
pub struct CdfState {
    pub intra_frame_y_mode: CdfIntraFrameYMode,
    pub y_mode: CdfYMode,
    pub uv_mode_cfl_not_allowed: CdfUvModeCflNotAllowed,
    pub uv_mode_cfl_allowed: CdfUvModeCflAllowed,
    pub angle_delta: CdfAngleDelta,
    pub intrabc: CdfIntrabc,
    pub partition_w8: CdfPartitionW8,
    pub partition_w16: CdfPartitionW16,
    pub partition_w32: CdfPartitionW32,
    pub partition_w64: CdfPartitionW64,
    pub partition_w128: CdfPartitionW128,
    pub tx_8x8: CdfTx8x8,
    pub tx_16x16: CdfTx16x16,
    pub tx_32x32: CdfTx32x32,
    pub tx_64x64: CdfTx64x64,
    pub txfm_split: CdfTxfmSplit,
    pub filter_intra_mode: CdfFilterIntraMode,
    pub filter_intra: CdfFilterIntra,
    pub segment_id: CdfSegmentId,
    pub segment_id_predicted: CdfSegmentIdPredicted,
    pub mv_class0_hp: CdfMvClass0Hp,
    pub mv_hp: CdfMvHp,
    pub mv_sign: CdfMvSign,
    pub mv_bit: CdfMvBit,
    pub mv_class0_bit: CdfMvClass0Bit,
    pub new_mv: CdfNewMv,
    pub zero_mv: CdfZeroMv,
    pub ref_mv: CdfRefMv,
    pub drl_mode: CdfDrlMode,
    pub is_inter: CdfIsInter,
    pub comp_mode: CdfCompMode,
    pub skip_mode: CdfSkipMode,
    pub skip: CdfSkip,
    pub comp_ref: CdfCompRef,
    pub comp_bwd_ref: CdfCompBwdRef,
    pub single_ref: CdfSingleRef,
    pub compound_mode: CdfCompoundMode,
    pub interp_filter: CdfInterpFilter,
    pub motion_mode: CdfMotionMode,
    pub mv_joint: CdfMvJoint,
    pub mv_class: CdfMvClass,
    pub mv_class0_fr: CdfMvClass0Fr,
    pub mv_fr: CdfMvFr,
    pub palette_y_size: CdfPaletteYSize,
    pub palette_uv_size: CdfPaletteUvSize,
    pub palette_size_2_y_color: CdfPaletteSize2YColor,
    pub palette_size_3_y_color: CdfPaletteSize3YColor,
    pub palette_size_4_y_color: CdfPaletteSize4YColor,
    pub palette_size_5_y_color: CdfPaletteSize5YColor,
    pub palette_size_6_y_color: CdfPaletteSize6YColor,
    pub palette_size_7_y_color: CdfPaletteSize7YColor,
    pub palette_size_8_y_color: CdfPaletteSize8YColor,
    pub palette_size_2_uv_color: CdfPaletteSize2UvColor,
    pub palette_size_3_uv_color: CdfPaletteSize3UvColor,
    pub palette_size_4_uv_color: CdfPaletteSize4UvColor,
    pub palette_size_5_uv_color: CdfPaletteSize5UvColor,
    pub palette_size_6_uv_color: CdfPaletteSize6UvColor,
    pub palette_size_7_uv_color: CdfPaletteSize7UvColor,
    pub palette_size_8_uv_color: CdfPaletteSize8UvColor,
    pub palette_y_mode: CdfPaletteYMode,
    pub palette_uv_mode: CdfPaletteUvMode,
    pub delta_q: CdfDeltaQ,
    pub delta_lf: CdfDeltaLf,
    pub intra_tx_type_set1: CdfIntraTxTypeSet1,
    pub intra_tx_type_set2: CdfIntraTxTypeSet2,
    pub inter_tx_type_set1: CdfInterTxTypeSet1,
    pub inter_tx_type_set2: CdfInterTxTypeSet2,
    pub inter_tx_type_set3: CdfInterTxTypeSet3,
    pub compound_idx: CdfCompoundIdx,
    pub comp_group_idx: CdfCompGroupIdx,
    pub compound_type: CdfCompoundType,
    pub inter_intra: CdfInterIntra,
    pub inter_intra_mode: CdfInterIntraMode,
    pub wedge_index: CdfWedgeIndex,
    pub wedge_inter_intra: CdfWedgeInterIntra,
    pub use_obmc: CdfUseObmc,
    pub comp_ref_type: CdfCompRefType,
    pub uni_comp_ref: CdfUniCompRef,
    pub cfl_sign: CdfCflSign,
    pub cfl_alpha: CdfCflAlpha,
    pub use_wiener: CdfUseWiener,
    pub use_sgrproj: CdfUseSgrproj,
    pub restoration_type: CdfRestorationType,
    pub txb_skip: [[[u16; 3]; 13]; 5],
    pub eob_pt_16: [[[u16; 6]; 2]; 2],
    pub eob_pt_32: [[[u16; 7]; 2]; 2],
    pub eob_pt_64: [[[u16; 8]; 2]; 2],
    pub eob_pt_128: [[[u16; 9]; 2]; 2],
    pub eob_pt_256: [[[u16; 10]; 2]; 2],
    pub eob_pt_512: [[u16; 11]; 2],
    pub eob_pt_1024: [[u16; 12]; 2],
    pub eob_extra: [[[[u16; 3]; 9]; 2]; 5],
    pub dc_sign: [[[u16; 3]; 3]; 2],
    pub coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
    pub coeff_base: [[[[u16; 5]; 42]; 2]; 5],
    pub coeff_br: [[[[u16; 5]; 21]; 2]; 5],
    /// `DeltaLFMultiCdf[i]`: per-plane copies of the delta-LF CDF.
    pub delta_lf_multi: [CdfDeltaLf; FRAME_LF_COUNT],
}

impl Default for CdfState {
    fn default() -> Self {
        Self::new()
    }
}

impl CdfState {
    pub fn new() -> Self {
        CdfState {
            intra_frame_y_mode: DEFAULT_INTRA_FRAME_Y_MODE,
            y_mode: DEFAULT_Y_MODE,
            uv_mode_cfl_not_allowed: DEFAULT_UV_MODE_CFL_NOT_ALLOWED,
            uv_mode_cfl_allowed: DEFAULT_UV_MODE_CFL_ALLOWED,
            angle_delta: DEFAULT_ANGLE_DELTA,
            intrabc: DEFAULT_INTRABC,
            partition_w8: DEFAULT_PARTITION_W8,
            partition_w16: DEFAULT_PARTITION_W16,
            partition_w32: DEFAULT_PARTITION_W32,
            partition_w64: DEFAULT_PARTITION_W64,
            partition_w128: DEFAULT_PARTITION_W128,
            tx_8x8: DEFAULT_TX_8X8,
            tx_16x16: DEFAULT_TX_16X16,
            tx_32x32: DEFAULT_TX_32X32,
            tx_64x64: DEFAULT_TX_64X64,
            txfm_split: DEFAULT_TXFM_SPLIT,
            filter_intra_mode: DEFAULT_FILTER_INTRA_MODE,
            filter_intra: DEFAULT_FILTER_INTRA,
            segment_id: DEFAULT_SEGMENT_ID,
            segment_id_predicted: DEFAULT_SEGMENT_ID_PREDICTED,
            mv_class0_hp: DEFAULT_MV_CLASS0_HP,
            mv_hp: DEFAULT_MV_HP,
            mv_sign: DEFAULT_MV_SIGN,
            mv_bit: DEFAULT_MV_BIT,
            mv_class0_bit: DEFAULT_MV_CLASS0_BIT,
            new_mv: DEFAULT_NEW_MV,
            zero_mv: DEFAULT_ZERO_MV,
            ref_mv: DEFAULT_REF_MV,
            drl_mode: DEFAULT_DRL_MODE,
            is_inter: DEFAULT_IS_INTER,
            comp_mode: DEFAULT_COMP_MODE,
            skip_mode: DEFAULT_SKIP_MODE,
            skip: DEFAULT_SKIP,
            comp_ref: DEFAULT_COMP_REF,
            comp_bwd_ref: DEFAULT_COMP_BWD_REF,
            single_ref: DEFAULT_SINGLE_REF,
            compound_mode: DEFAULT_COMPOUND_MODE,
            interp_filter: DEFAULT_INTERP_FILTER,
            motion_mode: DEFAULT_MOTION_MODE,
            mv_joint: DEFAULT_MV_JOINT,
            mv_class: DEFAULT_MV_CLASS,
            mv_class0_fr: DEFAULT_MV_CLASS0_FR,
            mv_fr: DEFAULT_MV_FR,
            palette_y_size: DEFAULT_PALETTE_Y_SIZE,
            palette_uv_size: DEFAULT_PALETTE_UV_SIZE,
            palette_size_2_y_color: DEFAULT_PALETTE_SIZE_2_Y_COLOR,
            palette_size_3_y_color: DEFAULT_PALETTE_SIZE_3_Y_COLOR,
            palette_size_4_y_color: DEFAULT_PALETTE_SIZE_4_Y_COLOR,
            palette_size_5_y_color: DEFAULT_PALETTE_SIZE_5_Y_COLOR,
            palette_size_6_y_color: DEFAULT_PALETTE_SIZE_6_Y_COLOR,
            palette_size_7_y_color: DEFAULT_PALETTE_SIZE_7_Y_COLOR,
            palette_size_8_y_color: DEFAULT_PALETTE_SIZE_8_Y_COLOR,
            palette_size_2_uv_color: DEFAULT_PALETTE_SIZE_2_UV_COLOR,
            palette_size_3_uv_color: DEFAULT_PALETTE_SIZE_3_UV_COLOR,
            palette_size_4_uv_color: DEFAULT_PALETTE_SIZE_4_UV_COLOR,
            palette_size_5_uv_color: DEFAULT_PALETTE_SIZE_5_UV_COLOR,
            palette_size_6_uv_color: DEFAULT_PALETTE_SIZE_6_UV_COLOR,
            palette_size_7_uv_color: DEFAULT_PALETTE_SIZE_7_UV_COLOR,
            palette_size_8_uv_color: DEFAULT_PALETTE_SIZE_8_UV_COLOR,
            palette_y_mode: DEFAULT_PALETTE_Y_MODE,
            palette_uv_mode: DEFAULT_PALETTE_UV_MODE,
            delta_q: DEFAULT_DELTA_Q,
            delta_lf: DEFAULT_DELTA_LF,
            intra_tx_type_set1: DEFAULT_INTRA_TX_TYPE_SET1,
            intra_tx_type_set2: DEFAULT_INTRA_TX_TYPE_SET2,
            inter_tx_type_set1: DEFAULT_INTER_TX_TYPE_SET1,
            inter_tx_type_set2: DEFAULT_INTER_TX_TYPE_SET2,
            inter_tx_type_set3: DEFAULT_INTER_TX_TYPE_SET3,
            compound_idx: DEFAULT_COMPOUND_IDX,
            comp_group_idx: DEFAULT_COMP_GROUP_IDX,
            compound_type: DEFAULT_COMPOUND_TYPE,
            inter_intra: DEFAULT_INTER_INTRA,
            inter_intra_mode: DEFAULT_INTER_INTRA_MODE,
            wedge_index: DEFAULT_WEDGE_INDEX,
            wedge_inter_intra: DEFAULT_WEDGE_INTER_INTRA,
            use_obmc: DEFAULT_USE_OBMC,
            comp_ref_type: DEFAULT_COMP_REF_TYPE,
            uni_comp_ref: DEFAULT_UNI_COMP_REF,
            cfl_sign: DEFAULT_CFL_SIGN,
            cfl_alpha: DEFAULT_CFL_ALPHA,
            use_wiener: DEFAULT_USE_WIENER,
            use_sgrproj: DEFAULT_USE_SGRPROJ,
            restoration_type: DEFAULT_RESTORATION_TYPE,
            txb_skip: DEFAULT_TXB_SKIP[0],
            eob_pt_16: DEFAULT_EOB_PT_16[0],
            eob_pt_32: DEFAULT_EOB_PT_32[0],
            eob_pt_64: DEFAULT_EOB_PT_64[0],
            eob_pt_128: DEFAULT_EOB_PT_128[0],
            eob_pt_256: DEFAULT_EOB_PT_256[0],
            eob_pt_512: DEFAULT_EOB_PT_512[0],
            eob_pt_1024: DEFAULT_EOB_PT_1024[0],
            eob_extra: DEFAULT_EOB_EXTRA[0],
            dc_sign: DEFAULT_DC_SIGN[0],
            coeff_base_eob: DEFAULT_COEFF_BASE_EOB[0],
            coeff_base: DEFAULT_COEFF_BASE[0],
            coeff_br: DEFAULT_COEFF_BR[0],
            delta_lf_multi: [DEFAULT_DELTA_LF; FRAME_LF_COUNT],
        }
    }

    /// `load_cdfs(ctx)`: copy every CDF from a saved frame context and
    /// reset the adaptation counters ("the last entry ... is set to 0").
    /// Load without resetting the adaptation counters (debug experiment).
    pub fn load_raw(&mut self, o: &CdfState) {
        *self = o.clone();
    }

    pub fn load_from(&mut self, o: &CdfState) {
        self.intra_frame_y_mode = o.intra_frame_y_mode;
        for a in self.intra_frame_y_mode.iter_mut() { for b in a.iter_mut() { b[13] = 0; } }
        self.y_mode = o.y_mode;
        for a in self.y_mode.iter_mut() { a[13] = 0; }
        self.uv_mode_cfl_not_allowed = o.uv_mode_cfl_not_allowed;
        for a in self.uv_mode_cfl_not_allowed.iter_mut() { a[13] = 0; }
        self.uv_mode_cfl_allowed = o.uv_mode_cfl_allowed;
        for a in self.uv_mode_cfl_allowed.iter_mut() { a[14] = 0; }
        self.angle_delta = o.angle_delta;
        for a in self.angle_delta.iter_mut() { a[7] = 0; }
        self.intrabc = o.intrabc;
        self.intrabc[2] = 0;
        self.partition_w8 = o.partition_w8;
        for a in self.partition_w8.iter_mut() { a[4] = 0; }
        self.partition_w16 = o.partition_w16;
        for a in self.partition_w16.iter_mut() { a[10] = 0; }
        self.partition_w32 = o.partition_w32;
        for a in self.partition_w32.iter_mut() { a[10] = 0; }
        self.partition_w64 = o.partition_w64;
        for a in self.partition_w64.iter_mut() { a[10] = 0; }
        self.partition_w128 = o.partition_w128;
        for a in self.partition_w128.iter_mut() { a[8] = 0; }
        self.tx_8x8 = o.tx_8x8;
        for a in self.tx_8x8.iter_mut() { a[2] = 0; }
        self.tx_16x16 = o.tx_16x16;
        for a in self.tx_16x16.iter_mut() { a[3] = 0; }
        self.tx_32x32 = o.tx_32x32;
        for a in self.tx_32x32.iter_mut() { a[3] = 0; }
        self.tx_64x64 = o.tx_64x64;
        for a in self.tx_64x64.iter_mut() { a[3] = 0; }
        self.txfm_split = o.txfm_split;
        for a in self.txfm_split.iter_mut() { a[2] = 0; }
        self.filter_intra_mode = o.filter_intra_mode;
        self.filter_intra_mode[5] = 0;
        self.filter_intra = o.filter_intra;
        for a in self.filter_intra.iter_mut() { a[2] = 0; }
        self.segment_id = o.segment_id;
        for a in self.segment_id.iter_mut() { a[8] = 0; }
        self.segment_id_predicted = o.segment_id_predicted;
        for a in self.segment_id_predicted.iter_mut() { a[2] = 0; }
        self.mv_class0_hp = o.mv_class0_hp;
        self.mv_class0_hp[2] = 0;
        self.mv_hp = o.mv_hp;
        self.mv_hp[2] = 0;
        self.mv_sign = o.mv_sign;
        self.mv_sign[2] = 0;
        self.mv_bit = o.mv_bit;
        for a in self.mv_bit.iter_mut() { a[2] = 0; }
        self.mv_class0_bit = o.mv_class0_bit;
        self.mv_class0_bit[2] = 0;
        self.new_mv = o.new_mv;
        for a in self.new_mv.iter_mut() { a[2] = 0; }
        self.zero_mv = o.zero_mv;
        for a in self.zero_mv.iter_mut() { a[2] = 0; }
        self.ref_mv = o.ref_mv;
        for a in self.ref_mv.iter_mut() { a[2] = 0; }
        self.drl_mode = o.drl_mode;
        for a in self.drl_mode.iter_mut() { a[2] = 0; }
        self.is_inter = o.is_inter;
        for a in self.is_inter.iter_mut() { a[2] = 0; }
        self.comp_mode = o.comp_mode;
        for a in self.comp_mode.iter_mut() { a[2] = 0; }
        self.skip_mode = o.skip_mode;
        for a in self.skip_mode.iter_mut() { a[2] = 0; }
        self.skip = o.skip;
        for a in self.skip.iter_mut() { a[2] = 0; }
        self.comp_ref = o.comp_ref;
        for a in self.comp_ref.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.comp_bwd_ref = o.comp_bwd_ref;
        for a in self.comp_bwd_ref.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.single_ref = o.single_ref;
        for a in self.single_ref.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.compound_mode = o.compound_mode;
        for a in self.compound_mode.iter_mut() { a[8] = 0; }
        self.interp_filter = o.interp_filter;
        for a in self.interp_filter.iter_mut() { a[3] = 0; }
        self.motion_mode = o.motion_mode;
        for a in self.motion_mode.iter_mut() { a[3] = 0; }
        self.mv_joint = o.mv_joint;
        self.mv_joint[4] = 0;
        self.mv_class = o.mv_class;
        for a in self.mv_class.iter_mut() { a[11] = 0; }
        self.mv_class0_fr = o.mv_class0_fr;
        for a in self.mv_class0_fr.iter_mut() { for b in a.iter_mut() { b[4] = 0; } }
        self.mv_fr = o.mv_fr;
        for a in self.mv_fr.iter_mut() { a[4] = 0; }
        self.palette_y_size = o.palette_y_size;
        for a in self.palette_y_size.iter_mut() { a[7] = 0; }
        self.palette_uv_size = o.palette_uv_size;
        for a in self.palette_uv_size.iter_mut() { a[7] = 0; }
        self.palette_size_2_y_color = o.palette_size_2_y_color;
        for a in self.palette_size_2_y_color.iter_mut() { a[2] = 0; }
        self.palette_size_3_y_color = o.palette_size_3_y_color;
        for a in self.palette_size_3_y_color.iter_mut() { a[3] = 0; }
        self.palette_size_4_y_color = o.palette_size_4_y_color;
        for a in self.palette_size_4_y_color.iter_mut() { a[4] = 0; }
        self.palette_size_5_y_color = o.palette_size_5_y_color;
        for a in self.palette_size_5_y_color.iter_mut() { a[5] = 0; }
        self.palette_size_6_y_color = o.palette_size_6_y_color;
        for a in self.palette_size_6_y_color.iter_mut() { a[6] = 0; }
        self.palette_size_7_y_color = o.palette_size_7_y_color;
        for a in self.palette_size_7_y_color.iter_mut() { a[7] = 0; }
        self.palette_size_8_y_color = o.palette_size_8_y_color;
        for a in self.palette_size_8_y_color.iter_mut() { a[8] = 0; }
        self.palette_size_2_uv_color = o.palette_size_2_uv_color;
        for a in self.palette_size_2_uv_color.iter_mut() { a[2] = 0; }
        self.palette_size_3_uv_color = o.palette_size_3_uv_color;
        for a in self.palette_size_3_uv_color.iter_mut() { a[3] = 0; }
        self.palette_size_4_uv_color = o.palette_size_4_uv_color;
        for a in self.palette_size_4_uv_color.iter_mut() { a[4] = 0; }
        self.palette_size_5_uv_color = o.palette_size_5_uv_color;
        for a in self.palette_size_5_uv_color.iter_mut() { a[5] = 0; }
        self.palette_size_6_uv_color = o.palette_size_6_uv_color;
        for a in self.palette_size_6_uv_color.iter_mut() { a[6] = 0; }
        self.palette_size_7_uv_color = o.palette_size_7_uv_color;
        for a in self.palette_size_7_uv_color.iter_mut() { a[7] = 0; }
        self.palette_size_8_uv_color = o.palette_size_8_uv_color;
        for a in self.palette_size_8_uv_color.iter_mut() { a[8] = 0; }
        self.palette_y_mode = o.palette_y_mode;
        for a in self.palette_y_mode.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.palette_uv_mode = o.palette_uv_mode;
        for a in self.palette_uv_mode.iter_mut() { a[2] = 0; }
        self.delta_q = o.delta_q;
        self.delta_q[4] = 0;
        self.delta_lf = o.delta_lf;
        self.delta_lf[4] = 0;
        self.intra_tx_type_set1 = o.intra_tx_type_set1;
        for a in self.intra_tx_type_set1.iter_mut() { for b in a.iter_mut() { b[7] = 0; } }
        self.intra_tx_type_set2 = o.intra_tx_type_set2;
        for a in self.intra_tx_type_set2.iter_mut() { for b in a.iter_mut() { b[5] = 0; } }
        self.inter_tx_type_set1 = o.inter_tx_type_set1;
        for a in self.inter_tx_type_set1.iter_mut() { a[16] = 0; }
        self.inter_tx_type_set2 = o.inter_tx_type_set2;
        self.inter_tx_type_set2[12] = 0;
        self.inter_tx_type_set3 = o.inter_tx_type_set3;
        for a in self.inter_tx_type_set3.iter_mut() { a[2] = 0; }
        self.compound_idx = o.compound_idx;
        for a in self.compound_idx.iter_mut() { a[2] = 0; }
        self.comp_group_idx = o.comp_group_idx;
        for a in self.comp_group_idx.iter_mut() { a[2] = 0; }
        self.compound_type = o.compound_type;
        for a in self.compound_type.iter_mut() { a[2] = 0; }
        self.inter_intra = o.inter_intra;
        for a in self.inter_intra.iter_mut() { a[2] = 0; }
        self.inter_intra_mode = o.inter_intra_mode;
        for a in self.inter_intra_mode.iter_mut() { a[4] = 0; }
        self.wedge_index = o.wedge_index;
        for a in self.wedge_index.iter_mut() { a[16] = 0; }
        self.wedge_inter_intra = o.wedge_inter_intra;
        for a in self.wedge_inter_intra.iter_mut() { a[2] = 0; }
        self.use_obmc = o.use_obmc;
        for a in self.use_obmc.iter_mut() { a[2] = 0; }
        self.comp_ref_type = o.comp_ref_type;
        for a in self.comp_ref_type.iter_mut() { a[2] = 0; }
        self.uni_comp_ref = o.uni_comp_ref;
        for a in self.uni_comp_ref.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.cfl_sign = o.cfl_sign;
        self.cfl_sign[8] = 0;
        self.cfl_alpha = o.cfl_alpha;
        for a in self.cfl_alpha.iter_mut() { a[16] = 0; }
        self.use_wiener = o.use_wiener;
        self.use_wiener[2] = 0;
        self.use_sgrproj = o.use_sgrproj;
        self.use_sgrproj[2] = 0;
        self.restoration_type = o.restoration_type;
        self.restoration_type[3] = 0;
        self.txb_skip = o.txb_skip;
        for a in self.txb_skip.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.eob_pt_16 = o.eob_pt_16;
        for a in self.eob_pt_16.iter_mut() { for b in a.iter_mut() { b[5] = 0; } }
        self.eob_pt_32 = o.eob_pt_32;
        for a in self.eob_pt_32.iter_mut() { for b in a.iter_mut() { b[6] = 0; } }
        self.eob_pt_64 = o.eob_pt_64;
        for a in self.eob_pt_64.iter_mut() { for b in a.iter_mut() { b[7] = 0; } }
        self.eob_pt_128 = o.eob_pt_128;
        for a in self.eob_pt_128.iter_mut() { for b in a.iter_mut() { b[8] = 0; } }
        self.eob_pt_256 = o.eob_pt_256;
        for a in self.eob_pt_256.iter_mut() { for b in a.iter_mut() { b[9] = 0; } }
        self.eob_pt_512 = o.eob_pt_512;
        for a in self.eob_pt_512.iter_mut() { a[10] = 0; }
        self.eob_pt_1024 = o.eob_pt_1024;
        for a in self.eob_pt_1024.iter_mut() { a[11] = 0; }
        self.eob_extra = o.eob_extra;
        for a in self.eob_extra.iter_mut() { for b in a.iter_mut() { for c in b.iter_mut() { c[2] = 0; } } }
        self.dc_sign = o.dc_sign;
        for a in self.dc_sign.iter_mut() { for b in a.iter_mut() { b[2] = 0; } }
        self.coeff_base_eob = o.coeff_base_eob;
        for a in self.coeff_base_eob.iter_mut() { for b in a.iter_mut() { for c in b.iter_mut() { c[3] = 0; } } }
        self.coeff_base = o.coeff_base;
        for a in self.coeff_base.iter_mut() { for b in a.iter_mut() { for c in b.iter_mut() { c[4] = 0; } } }
        self.coeff_br = o.coeff_br;
        for a in self.coeff_br.iter_mut() { for b in a.iter_mut() { for c in b.iter_mut() { c[4] = 0; } } }
        self.delta_lf_multi = o.delta_lf_multi;
        for a in self.delta_lf_multi.iter_mut() { a[4] = 0; }
    }

    /// `init_coeff_cdfs()`: reset coefficient CDFs to the defaults for
    /// the quantizer bucket `idx` (0..3).
    pub fn reset_coeff(&mut self, idx: usize) {
        self.txb_skip = DEFAULT_TXB_SKIP[idx];
        self.eob_pt_16 = DEFAULT_EOB_PT_16[idx];
        self.eob_pt_32 = DEFAULT_EOB_PT_32[idx];
        self.eob_pt_64 = DEFAULT_EOB_PT_64[idx];
        self.eob_pt_128 = DEFAULT_EOB_PT_128[idx];
        self.eob_pt_256 = DEFAULT_EOB_PT_256[idx];
        self.eob_pt_512 = DEFAULT_EOB_PT_512[idx];
        self.eob_pt_1024 = DEFAULT_EOB_PT_1024[idx];
        self.eob_extra = DEFAULT_EOB_EXTRA[idx];
        self.dc_sign = DEFAULT_DC_SIGN[idx];
        self.coeff_base_eob = DEFAULT_COEFF_BASE_EOB[idx];
        self.coeff_base = DEFAULT_COEFF_BASE[idx];
        self.coeff_br = DEFAULT_COEFF_BR[idx];
    }
}

// ============================================================================
// Symbol decoder (specification section 8.2)
// ============================================================================

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

/// Arithmetic symbol decoder ("Symbol decoder" in the specification).
pub struct SymbolDecoder<'a> {
    buf: &'a [u8],
    bit_pos: usize,
    value: u32,
    range: u32,
    max_bits: i32,
    allow_update: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// `init_symbol(sz)`.
    pub fn new(buf: &'a [u8], allow_update: bool) -> Self {
        let sz = buf.len();
        let num_bits = ((sz * 8) as i32).min(15);
        let mut s = Self {
            buf,
            bit_pos: 0,
            value: 0,
            range: 1 << 15,
            max_bits: 0,
            allow_update,
        };
        let buf_val = s.read_bits(num_bits);
        let padded = buf_val << (15 - num_bits as u32);
        s.value = ((1u32 << 15) - 1) ^ padded;
        s.max_bits = (sz * 8) as i32 - 15;
        s
    }

    /// `f(n)`: read n bits MSB-first at the current bit position.
    fn read_bits(&mut self, n: i32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n.max(0) {
            let byte = self.buf.get(self.bit_pos >> 3).copied().unwrap_or(0);
            let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
            v = (v << 1) | bit as u32;
            self.bit_pos += 1;
        }
        v
    }

    /// `read_symbol(cdf)` - `cdf` holds N cumulative values, cdf[N-1] == 32768
    /// and cdf[N] is the adaptation counter (N = cdf.len() - 1 symbols).
    pub fn read_symbol(&mut self, cdf: &mut [u16]) -> usize {
        let n = cdf.len() - 1;
        debug_assert!(n >= 2);
        let mut symbol = 0usize;
        let mut cur = self.range;
        let mut prev;
        loop {
            prev = cur;
            let f = (1u32 << 15) - cdf[symbol] as u32;
            cur = ((self.range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            cur += EC_MIN_PROB * (n as u32 - symbol as u32 - 1);
            if self.value >= cur {
                break;
            }
            symbol += 1;
        }
        self.range = prev - cur;
        self.value -= cur;

        let bits = 15 - (31 - self.range.leading_zeros());
        self.range <<= bits;
        let num_bits = bits.min(self.max_bits.max(0) as u32);
        let new_data = self.read_bits(num_bits as i32);
        let padded = new_data << (bits - num_bits);
        self.value = padded ^ (((self.value + 1) << bits) - 1);
        self.max_bits -= bits as i32;

        if self.allow_update {
            let rate = 3 + u32::from(cdf[n] > 15) + u32::from(cdf[n] > 31)
                + av_log2(n as u32).min(2);
            let mut tmp = 0u32;
            for i in 0..n - 1 {
                if i == symbol {
                    tmp = 1 << 15;
                }
                let c = cdf[i] as u32;
                if tmp < c {
                    cdf[i] = (c - ((c - tmp) >> rate)) as u16;
                } else {
                    cdf[i] = (c + ((tmp - c) >> rate)) as u16;
                }
            }
            if cdf[n] < 32 {
                cdf[n] += 1;
            }
        }
        symbol
    }

    /// `read_bool()`: pseudo-raw bit with an equal-probability CDF.
    pub fn read_bool(&mut self) -> u32 {
        let mut cdf = [1u16 << 14, 1 << 15, 0];
        if self.read_symbol(&mut cdf) != 0 {
            1
        } else {
            0
        }
    }


    /// `NS(n)` descriptor inside a symbol-coded syntax structure.
    pub fn read_ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = av_log2(n) + 1;
        let m = (1u32 << w) - n;
        let v = self.read_literal(w as i32 - 1);
        if v < m {
            v
        } else {
            let extra = self.read_literal(1);
            (v << 1) - m + extra
        }
    }

    /// `read_literal(n)`.
    pub fn read_literal(&mut self, n: i32) -> u32 {
        let mut x = 0;
        for _ in 0..n {
            x = 2 * x + self.read_bool();
        }
        x
    }

    /// `exit_symbol()`: skip the remaining bits. The trailing-bit checks are
    /// bitstream conformance requirements; a violated check indicates an
    /// entropy desync and is reported by the decoder.
    pub fn exit_symbol(&mut self) -> bool {
        let get_position = self.bit_pos as i64;
        let trailing_bit_position = get_position - i64::from(15.min(self.max_bits + 15));
        if self.max_bits > 0 {
            self.bit_pos += self.max_bits as usize;
        }
        let padding_end_position = self.bit_pos as i64;
        let bit_at = |pos: i64| -> u32 {
            if pos < 0 {
                return 0;
            }
            let byte = self.buf.get((pos >> 3) as usize).copied().unwrap_or(0);
            u32::from((byte >> (7 - (pos & 7))) & 1)
        };
        let mut ok = bit_at(trailing_bit_position) == 1;
        let mut x = trailing_bit_position + 1;
        while x < padding_end_position {
            if bit_at(x) != 0 {
                ok = false;
            }
            x += 1;
        }
        ok
    }
}

// ============================================================================
// AV1 enumerations (AV1 specification section 6, libaom enums.h ordering)
// ============================================================================

// Block sizes (BLOCK_SIZES = 22), in specification order.
pub const BLOCK_4X4: usize = 0;
pub const BLOCK_4X8: usize = 1;
pub const BLOCK_8X4: usize = 2;
pub const BLOCK_8X8: usize = 3;
pub const BLOCK_8X16: usize = 4;
pub const BLOCK_16X8: usize = 5;
pub const BLOCK_16X16: usize = 6;
pub const BLOCK_16X32: usize = 7;
pub const BLOCK_32X16: usize = 8;
pub const BLOCK_32X32: usize = 9;
pub const BLOCK_32X64: usize = 10;
pub const BLOCK_64X32: usize = 11;
pub const BLOCK_64X64: usize = 12;
pub const BLOCK_64X128: usize = 13;
pub const BLOCK_128X64: usize = 14;
pub const BLOCK_128X128: usize = 15;
pub const BLOCK_4X16: usize = 16;
pub const BLOCK_16X4: usize = 17;
pub const BLOCK_8X32: usize = 18;
pub const BLOCK_32X8: usize = 19;
pub const BLOCK_16X64: usize = 20;
pub const BLOCK_64X16: usize = 21;
pub const BLOCK_SIZES: usize = 22;

// Transform sizes (TX_SIZES_ALL = 19), in specification order.
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_64X64: usize = 4;
pub const TX_4X8: usize = 5;
pub const TX_8X4: usize = 6;
pub const TX_8X16: usize = 7;
pub const TX_16X8: usize = 8;
pub const TX_16X32: usize = 9;
pub const TX_32X16: usize = 10;
pub const TX_32X64: usize = 11;
pub const TX_64X32: usize = 12;
pub const TX_4X16: usize = 13;
pub const TX_16X4: usize = 14;
pub const TX_8X32: usize = 15;
pub const TX_32X8: usize = 16;
pub const TX_16X64: usize = 17;
pub const TX_64X16: usize = 18;
pub const TX_SIZES_ALL: usize = 19;
pub const TX_SIZES: usize = 5;
pub const MAX_TX_DEPTH: usize = 2;
pub const MAX_VARTX_DEPTH: usize = 2;



// Inter prediction modes (libaom PredictionMode ordering after the intra modes).
pub const NEARESTMV: u8 = 13;
pub const NEARMV: u8 = 14;
pub const GLOBALMV: u8 = 15;
pub const NEWMV: u8 = 16;
pub const NEAREST_NEARESTMV: u8 = 17;
pub const NEAR_NEARMV: u8 = 18;
pub const NEAREST_NEWMV: u8 = 19;
pub const NEW_NEARESTMV: u8 = 20;
pub const NEAR_NEWMV: u8 = 21;
pub const NEW_NEARMV: u8 = 22;
pub const GLOBAL_GLOBALMV: u8 = 23;
pub const NEW_NEWMV: u8 = 24;

// Reference frame names.
pub const INTRA_FRAME: i8 = 0;
pub const LAST_FRAME: i8 = 1;
pub const LAST2_FRAME: i8 = 2;
pub const LAST3_FRAME: i8 = 3;
pub const GOLDEN_FRAME: i8 = 4;
pub const BWDREF_FRAME: i8 = 5;
pub const ALTREF2_FRAME: i8 = 6;
pub const ALTREF_FRAME: i8 = 7;
pub const NONE_FRAME: i8 = -1;

// Partition types (PARTITION_TYPES = 10).
pub const PARTITION_NONE: u8 = 0;
pub const PARTITION_HORZ: u8 = 1;
pub const PARTITION_VERT: u8 = 2;
pub const PARTITION_SPLIT: u8 = 3;
pub const PARTITION_HORZ_A: u8 = 4;
pub const PARTITION_HORZ_B: u8 = 5;
pub const PARTITION_VERT_A: u8 = 6;
pub const PARTITION_VERT_B: u8 = 7;
pub const PARTITION_HORZ_4: u8 = 8;
pub const PARTITION_VERT_4: u8 = 9;

// Interpolation filters.
pub const EIGHTTAP_REGULAR: u8 = 0;
pub const EIGHTTAP_SMOOTH: u8 = 1;
pub const EIGHTTAP_SHARP: u8 = 2;
pub const BILINEAR: u8 = 3;
pub const EIGHTTAP: u8 = 0;

// Motion modes.
pub const SIMPLE: u8 = 0;
pub const OBMC: u8 = 1;
pub const LOCALWARP: u8 = 2;

// Compound types.
pub const COMPOUND_AVERAGE: u8 = 0;
pub const COMPOUND_DISTWTD: u8 = 1;
pub const COMPOUND_WEDGE: u8 = 2;
pub const COMPOUND_DIFFWTD: u8 = 3;

// Inter-intra modes.
pub const II_DC_PRED: u8 = 0;
pub const II_V_PRED: u8 = 1;
pub const II_H_PRED: u8 = 2;
pub const II_SMOOTH_PRED: u8 = 3;

// Filter intra modes.
pub const FILTER_DC_PRED: u8 = 0;
pub const FILTER_V_PRED: u8 = 1;
pub const FILTER_H_PRED: u8 = 2;
pub const FILTER_D157_PRED: u8 = 3;
pub const FILTER_PAETH_PRED: u8 = 4;

// Frame-level counts.
pub const FRAME_LF_COUNT: usize = 4;
pub const MAX_LOOP_FILTER: i32 = 63;
pub const MAX_SEGMENTS: usize = 8;
pub const SEG_LVL_MAX: usize = 8;
pub const MAX_SB_SIZE: usize = 128;
pub const MI_SIZE: usize = 4;
pub const MAX_TILE_WIDTH: usize = 4096;
pub const MAX_TILE_AREA: usize = 4096 * 2304;
pub const MAX_TILE_ROWS: usize = 64;
pub const MAX_TILE_COLS: usize = 64;

// Restoration.
pub const WIENER_COEFFS: usize = 3;
pub const RESTORE_NONE: u8 = 0;
pub const RESTORE_SWITCHABLE: u8 = 1;
pub const RESTORE_WIENER: u8 = 2;
pub const RESTORE_SGRPROJ: u8 = 3;
pub const RESTORE_SWITCHABLE_TYPES: u8 = 3;

// ============================================================================
// Basic geometry helpers
// ============================================================================

#[inline]
fn block_width(bs: usize) -> usize {
    4 * NUM_4X4_BLOCKS_WIDE[bs] as usize
}
#[inline]
fn block_height(bs: usize) -> usize {
    4 * NUM_4X4_BLOCKS_HIGH[bs] as usize
}
#[inline]
fn bw4(bs: usize) -> usize {
    NUM_4X4_BLOCKS_WIDE[bs] as usize
}
#[inline]
fn bh4(bs: usize) -> usize {
    NUM_4X4_BLOCKS_HIGH[bs] as usize
}
#[inline]
fn tx_width(t: usize) -> usize {
    TX_WIDTH[t] as usize
}
#[inline]
fn tx_height(t: usize) -> usize {
    TX_HEIGHT[t] as usize
}
#[inline]
fn tx_wlog2(t: usize) -> usize {
    TX_WIDTH_LOG2[t] as usize
}
#[inline]
fn tx_hlog2(t: usize) -> usize {
    TX_HEIGHT_LOG2[t] as usize
}

// ============================================================================
// Planes and frame buffers
// ============================================================================

/// Extra samples allocated around every plane (covers intra edge reads,
/// inter prediction source overhang, loop filter and CDEF reach).
pub const PLANE_BORDER: usize = 128;

/// A decoded image plane: `u16` samples for 8/10/12 bit, with a border of
/// `PLANE_BORDER` samples on each side, `data[(y + B) * stride + x + B]`.
#[derive(Clone)]
pub struct Plane {
    pub data: Vec<u16>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl Plane {
    pub fn new(w: usize, h: usize) -> Self {
        let stride = w + 2 * PLANE_BORDER;
        Self { data: vec![0u16; stride * (h + 2 * PLANE_BORDER)], stride, w, h }
    }

    #[inline]
    pub fn at(&self, x: isize, y: isize) -> u16 {
        // Callers stay inside [0, w) x [0, h) plus the border.
        let xi = x + PLANE_BORDER as isize;
        let yi = y + PLANE_BORDER as isize;
        debug_assert!(xi >= 0 && yi >= 0 && (xi as usize) < self.stride && (yi as usize) < self.h + 2 * PLANE_BORDER);
        self.data[yi as usize * self.stride + xi as usize]
    }

    #[inline]
    pub fn at_mut(&mut self, x: isize, y: isize) -> &mut u16 {
        let xi = x + PLANE_BORDER as isize;
        let yi = y + PLANE_BORDER as isize;
        debug_assert!(xi >= 0 && yi >= 0 && (xi as usize) < self.stride && (yi as usize) < self.h + 2 * PLANE_BORDER);
        &mut self.data[yi as usize * self.stride + xi as usize]
    }

    #[inline]
    pub fn pos(&self, x: isize, y: isize) -> usize {
        (y + PLANE_BORDER as isize) as usize * self.stride + (x + PLANE_BORDER as isize) as usize
    }

    /// Fill the border with edge-extended samples (used before the plane is
    /// consumed as a reference).
    pub fn extend_borders(&mut self) {
        let w = self.w;
        let h = self.h;
        let b = PLANE_BORDER;
        let stride = self.stride;
        for y in 0..h {
            let left = self.data[(y + b) * stride + b];
            for x in 0..b {
                self.data[(y + b) * stride + x] = left;
            }
            let right = self.data[(y + b) * stride + b + w - 1];
            for x in w..w + b {
                self.data[(y + b) * stride + b + x] = right;
            }
        }
        for y in 0..b {
            let src = (b) * stride;
            let dst = y * stride;
            self.data.copy_within(src..src + stride, dst);
        }
        for y in h + b..h + 2 * b {
            let src = (h + b - 1) * stride;
            let dst = y * stride;
            self.data.copy_within(src..src + stride, dst);
        }
    }
}

/// A decoded (output) frame kept as a reference or for display.
pub struct FrameBuffer {
    pub planes: [Plane; 3],
    /// Coded frame width (before superres upscaling).
    pub frame_width: usize,
    /// Upscaled (display) width.
    pub upscaled_width: usize,
    pub height: usize,
    pub render_width: usize,
    pub render_height: usize,
    pub bit_depth: u8,
    pub order_hint: u8,
    pub frame_type: u8,
    pub frame_id: u32,
    pub saved_order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub lf_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub lf_mode_deltas: [i8; 2],
    pub seg_enabled: bool,
    pub seg_feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub seg_feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub gm_type: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_params: [[i32; 6]; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_invalid: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub film_grain: FilmGrainParams,
}

/// One reference frame slot: pixels + the CDF context saved by
/// `save_cdfs` (frame_end_update_cdf).
#[derive(Clone, Default)]
pub struct RefSlot {
    pub frame: Option<std::rc::Rc<FrameBuffer>>,
    pub cdfs: Option<std::rc::Rc<CdfState>>,
    /// Saved segmentation map of this reference frame.
    pub seg_map: Option<std::rc::Rc<Vec<u8>>>,
    /// Saved motion field (Mvs/RefFrames on the mi grid) for use_ref_frame_mvs.
    pub motion_field: Option<std::rc::Rc<RefMvField>>,
}

// ============================================================================
// Per-frame decoding state
// ============================================================================

/// Number of mi units for a dimension (MiCols/MiRows): `2 * ((w + 7) >> 3)`.
#[inline]
fn mi_dim(w: usize) -> usize {
    2 * ((w + 7) >> 3)
}


/// All decoding state for one frame (the specification's variables).
pub struct FrameDecode<'a> {
    pub seq: &'a SequenceHeader,
    pub fh: &'a FrameHeader,
    pub refs: &'a [RefSlot; AV1_NUM_REF_FRAMES],

    pub bit_depth: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub num_planes: usize,
    pub mi_cols: usize,
    pub mi_rows: usize,
    /// Allocation stride: mi_cols rounded up to a whole superblock (C pads
    /// the MI arrays the same way).
    pub mi_stride: usize,
    pub mi_rows_alloc: usize,
    pub frame_width: usize,
    pub upscaled_width: usize,
    pub frame_height: usize,
    pub use_128x128_sb: bool,
    pub sb_size4: usize,
    pub frame_is_intra: bool,
    pub lossless: bool,
    pub coded_lossless: bool,

    // CDF state
    pub cdfs: CdfState,
    pub base_cdfs: CdfState,
    pub saved_cdfs: Option<Box<CdfState>>,

    // MI arrays
    pub mi_sizes: Vec<u8>,
    pub y_modes: Vec<u8>,
    pub mode_ctxs: Vec<u8>,
    pub uv_modes: Vec<u8>,
    pub ref_frames: Vec<[i8; 2]>,
    pub mvs: Vec<[[i16; 2]; 2]>,
    pub interp_filters: Vec<[u8; 2]>,
    pub palette_sizes: Vec<[u8; 2]>,
    pub palette_colors: Vec<[[u16; 8]; 2]>,
    pub is_inters: Vec<u8>,
    pub skip_modes: Vec<u8>,
    pub skips: Vec<u8>,
    pub tx_sizes: Vec<u8>,
    pub tx_types: Vec<u8>,
    pub loopfilter_tx_sizes: [Vec<u8>; 3],
    pub lf_stride: [usize; 3],
    pub max_luma_w: usize,
    pub last_quant: Vec<i32>,
    pub max_luma_h: usize,
    pub segment_ids: Vec<u8>,
    pub delta_lfs: Vec<[i8; FRAME_LF_COUNT]>,
    pub comp_group_idxs: Vec<u8>,
    pub compound_idxs: Vec<u8>,
    pub cfl_alphas: Vec<[i8; 2]>,
    pub cdef_indices: Vec<i8>,
    pub cdef_cols: usize,
    pub cdef_rows: usize,

    // Loop restoration parameters per unit
    pub lr_type_map: [Vec<u8>; 3],
    pub lr_wiener: [Vec<[i16; 6]>; 3],
    pub lr_sgr_set: [Vec<u8>; 3],
    pub lr_sgr_xqd: [Vec<[i16; 2]>; 3],
    pub lr_unit_size: [usize; 2],
    pub lr_unit_rows: [usize; 3],
    pub lr_unit_cols: [usize; 3],
    pub ref_lr_wiener: [[i16; 3]; 2],
    pub ref_sgr_xqd: [i16; 2],

    // Entropy contexts
    pub above_level: [Vec<u8>; 3],
    pub left_level: [Vec<u8>; 3],
    pub above_dc: [Vec<u8>; 3],
    pub left_dc: [Vec<u8>; 3],
    pub above_seg_pred: Vec<u8>,
    pub left_seg_pred: Vec<u8>,

    // BlockDecoded flags per plane for the current superblock
    pub block_decoded: [Vec<u8>; 3],
    pub bd_stride: usize,

    // Current tile bounds in mi units
    pub tile_mi_row_start: usize,
    pub tile_mi_row_end: usize,
    pub tile_mi_col_start: usize,
    pub tile_mi_col_end: usize,

    // Tile filter state
    pub read_deltas: bool,

    // Reconstructed planes (coded size, before superres upscale)
    pub planes: [Plane; 3],

    // Current block state
    pub mi_row: usize,
    pub mi_col: usize,
    pub mi_size: usize,
    pub has_chroma: bool,
    pub avail_u: bool,
    pub avail_l: bool,
    pub avail_uchroma: bool,
    pub avail_lchroma: bool,
    pub current_qindex: i32,
    pub current_delta_lf: [i8; FRAME_LF_COUNT],
    pub segment_id: u8,
    pub lossless_block: bool,
    pub skip: u8,
    pub skip_mode: u8,
    pub is_inter: u8,
    pub use_intrabc: u8,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub angle_delta_y: i8,
    pub angle_delta_uv: i8,
    pub filter_intra_mode: u8,
    pub use_filter_intra: u8,
    pub palette_size_y: u8,
    pub palette_size_uv: u8,
    pub palette_colors_y: [u16; 8],
    pub palette_colors_u: [u16; 8],
    pub palette_colors_v: [u16; 8],
    pub color_map_y: Vec<u8>,
    pub color_map_uv: Vec<u8>,
    pub color_map_uv_w: usize,
    pub tx_size: usize,
    pub inter_tx_sizes: Vec<u8>,
    pub ref_frame: [i8; 2],
    pub y_mode_inter: u8,
    pub motion_mode: u8,
    pub compound_type: u8,
    pub comp_group_idx: u8,
    pub compound_idx: u8,
    pub interp_filter: [u8; 2],
    pub wedge_index: u8,
    pub wedge_sign: u8,
    pub interintra_mode: u8,
    pub interintra_type: u8,
    pub cfl_alpha_sign: u8,
    pub cfl_alpha_u: i8,
    pub cfl_alpha_v: i8,
    pub ref_mv_idx: u8,
    pub block_mvs: [[i16; 2]; 2],
    pub pred_mv: [[i16; 2]; 2],
    pub mask_type: u8,
    pub lossless_array: [bool; AV1_MAX_SEGMENTS],

    // Per-SB / per-frame filter state
    pub delta_q_present: bool,
    pub base_q_idx: i32,

    // Frame-level derived parameters
    pub seg_enabled: bool,
    pub seg_feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub seg_feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub last_active_seg_id: u8,
    pub prev_segment_ids: Option<std::rc::Rc<Vec<u8>>>,

    pub gm_type: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_params: [[i32; 6]; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_invalid: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub skip_mode_frame_idx: [u8; 2],
    pub ref_frame_sign_bias: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub ref_order_hints: [u8; AV1_NUM_REF_FRAMES],
    pub film_grain: FilmGrainParams,
    pub force_integer_mv: bool,
    pub ref_mv_field: Option<std::rc::Rc<RefMvField>>,
    pub wedge_mask_cache: Vec<u8>,
    pub wedge_mask_w: usize,
    pub wedge_mask_h: usize,
    pub fwd_weight: u8,
    pub bck_weight: u8,
    /// Projected motion field for use_ref_frame_mvs: [ref][y8][x8][comp].
    pub motion_field: Option<Vec<[i16; 2]>>,
    pub mf_cols: usize,
    pub mf_rows: usize,

    // DRL stack of the current block (find_mv_stack result)
    pub ref_mv_stack: Vec<RefMvStackEntry>,
    pub num_mv_found: usize,
    pub global_mvs: [[i16; 2]; 2],
}

/// Temporal motion field of a reference frame (SavedMvs etc.), needed by
/// use_ref_frame_mvs.
pub struct RefMvField {
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub ref_frames: Vec<i8>,
    pub mvs: Vec<[i16; 2]>,
}

/// One entry of the motion vector candidate stack.
#[derive(Clone, Copy, Default)]
pub struct RefMvStackEntry {
    pub mv: [i16; 2],
    pub weight: u8,
}

impl<'a> FrameDecode<'a> {
    #[inline]
    pub fn mi_idx(&self, r: usize, c: usize) -> usize {
        r * self.mi_stride + c
    }


    /// The reference slot for a reference frame name (LAST_FRAME..ALTREF_FRAME).
    fn ref_slot(&self, ref_name: i8) -> Result<usize, i32> {
        if ref_name > INTRA_FRAME {
            Ok(self.fh.ref_frame_idx[(ref_name as usize) - AV1_REF_FRAME_LAST] as usize)
        } else {
            Err(AVERROR_INVALIDDATA)
        }
    }

    #[inline]
    pub fn is_inside(&self, r: isize, c: isize) -> bool {
        r >= self.tile_mi_row_start as isize
            && (r as usize) < self.tile_mi_row_end
            && c >= self.tile_mi_col_start as isize
            && (c as usize) < self.tile_mi_col_end
    }

    #[inline]
    pub fn plane_w(&self, plane: usize) -> usize {
        self.frame_width >> if plane > 0 { self.subsampling_x } else { 0 }
    }

    #[inline]
    pub fn plane_h(&self, plane: usize) -> usize {
        self.frame_height >> if plane > 0 { self.subsampling_y } else { 0 }
    }
}

// ============================================================================
// Tile decoding (AV1 specification section 5.11)
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// `decode_tile` (section 5.11.1).
    pub fn decode_tile(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        // clear_above_context
        for p in 0..3 {
            self.above_level[p].fill(0);
            self.above_dc[p].fill(0);
        }
        self.above_seg_pred.fill(0);
        for i in 0..FRAME_LF_COUNT {
            self.current_delta_lf[i] = 0;
        }
        self.current_qindex = self.base_q_idx;

        let sb_size4 = self.sb_size4;
        let sb_block = if self.use_128x128_sb { BLOCK_128X128 } else { BLOCK_64X64 };
        let mut r = self.tile_mi_row_start;
        while r < self.tile_mi_row_end {
            // clear_left_context
            for p in 0..3 {
                self.left_level[p].fill(0);
                self.left_dc[p].fill(0);
            }
            self.left_seg_pred.fill(0);
            let mut c = self.tile_mi_col_start;
            while c < self.tile_mi_col_end {
                self.read_deltas = self.delta_q_present;
                self.clear_cdef(r, c);
                self.clear_block_decoded_flags(r, c);
                self.read_lr(sd, r, c, sb_block)?;
                self.decode_partition(sd, r, c, sb_block)?;
                c += sb_size4;
            }
            r += sb_size4;
        }
        Ok(())
    }

    /// `clear_cdef` (section 5.11.40): invalidate the CDEF index of every
    /// 64x64 block in this superblock.
    fn clear_cdef(&mut self, r: usize, c: usize) {
        let cdef_size4 = bw4(BLOCK_64X64);
        let r0 = r & !(cdef_size4 - 1);
        let c0 = c & !(cdef_size4 - 1);
        let rows = self.mi_rows.div_ceil(64 / MI_SIZE);
        let cols = self.mi_cols.div_ceil(64 / MI_SIZE);
        let _ = (rows, cols);
        let rr = r0 >> 4;
        let cc = c0 >> 4;
        if rr < self.cdef_rows && cc < self.cdef_cols {
            self.cdef_indices[rr * self.cdef_cols + cc] = -1;
        }
    }

    /// `clear_block_decoded_flags` (section 5.11.2).
    fn clear_block_decoded_flags(&mut self, r: usize, c: usize) {
        for plane in 0..3 {
            let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
            let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
            let sb_width4 = (self.tile_mi_col_end - c) >> sub_x;
            let sb_height4 = (self.tile_mi_row_end - r) >> sub_y;
            let w = self.sb_size4 >> sub_x;
            let h = self.sb_size4 >> sub_y;
            let stride = self.bd_stride;
            // BlockDecoded[ y ][ x ] for y in -1..=h, x in -1..=w, stored at
            // (y + 1) * stride + (x + 1).
            for yy in -1i64..=h as i64 {
                for xx in -1i64..=w as i64 {
                    let v = if yy < 0 && xx < sb_width4 as i64 {
                        1
                    } else if xx < 0 && yy < sb_height4 as i64 {
                        1
                    } else {
                        0
                    };
                    self.block_decoded[plane][((yy + 1) as usize) * stride + ((xx + 1) as usize)] = v;
                }
            }
            self.block_decoded[plane][(h + 1) * stride] = 0;
        }
    }

    #[inline]
    fn block_decoded(&self, plane: usize, y: isize, x: isize) -> u8 {
        // Stored with a one-block border offset: index (y+1)*stride + (x+1).
        let yy = y + 1;
        let xx = x + 1;
        if yy < 0 || xx < 0 || yy as usize >= self.bd_stride || xx as usize >= self.bd_stride {
            return 0;
        }
        self.block_decoded[plane][yy as usize * self.bd_stride + xx as usize]
    }

    /// `decode_partition` (section 5.11.3).
    fn decode_partition(
        &mut self,
        sd: &mut SymbolDecoder,
        r: usize,
        c: usize,
        bsize: usize,
    ) -> Result<(), i32> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        let avail_u = self.is_inside(r as isize - 1, c as isize);
        let avail_l = self.is_inside(r as isize, c as isize - 1);
        let num4x4 = bw4(bsize);
        let half_block4x4 = num4x4 >> 1;
        let quarter_block4x4 = half_block4x4 >> 1;
        let has_rows = r + half_block4x4 < self.mi_rows;
        let has_cols = c + half_block4x4 < self.mi_cols;

        let partition;
        if bsize < BLOCK_8X8 {
            partition = PARTITION_NONE;
        } else if has_rows && has_cols {
            partition = self.read_partition(sd, r, c, bsize, false)? as u8;
        } else if has_cols {
            let split_or_horz = self.read_partition(sd, r, c, bsize, true)? != 0;
            partition = if split_or_horz { PARTITION_SPLIT } else { PARTITION_HORZ };
        } else if has_rows {
            let split_or_vert = self.read_partition_sov(sd, r, c, bsize)? != 0;
            partition = if split_or_vert { PARTITION_SPLIT } else { PARTITION_VERT };
        } else {
            partition = PARTITION_SPLIT;
        }
        let _ = (avail_u, avail_l);

        let sub_size = PARTITION_SUBSIZE[partition as usize][bsize] as usize;
        let split_size = PARTITION_SUBSIZE[PARTITION_SPLIT as usize][bsize] as usize;

        match partition {
            PARTITION_NONE => self.decode_block(sd, r, c, sub_size)?,
            PARTITION_HORZ => {
                self.decode_block(sd, r, c, sub_size)?;
                if has_rows {
                    self.decode_block(sd, r + half_block4x4, c, sub_size)?;
                }
            }
            PARTITION_VERT => {
                self.decode_block(sd, r, c, sub_size)?;
                if has_cols {
                    self.decode_block(sd, r, c + half_block4x4, sub_size)?;
                }
            }
            PARTITION_SPLIT => {
                self.decode_partition(sd, r, c, sub_size)?;
                self.decode_partition(sd, r, c + half_block4x4, sub_size)?;
                self.decode_partition(sd, r + half_block4x4, c, sub_size)?;
                self.decode_partition(sd, r + half_block4x4, c + half_block4x4, sub_size)?;
            }
            PARTITION_HORZ_A => {
                self.decode_block(sd, r, c, split_size)?;
                self.decode_block(sd, r, c + half_block4x4, split_size)?;
                self.decode_block(sd, r + half_block4x4, c, sub_size)?;
            }
            PARTITION_HORZ_B => {
                self.decode_block(sd, r, c, sub_size)?;
                self.decode_block(sd, r + half_block4x4, c, split_size)?;
                self.decode_block(sd, r + half_block4x4, c + half_block4x4, split_size)?;
            }
            PARTITION_VERT_A => {
                self.decode_block(sd, r, c, split_size)?;
                self.decode_block(sd, r + half_block4x4, c, split_size)?;
                self.decode_block(sd, r, c + half_block4x4, sub_size)?;
            }
            PARTITION_VERT_B => {
                self.decode_block(sd, r, c, sub_size)?;
                self.decode_block(sd, r, c + half_block4x4, split_size)?;
                self.decode_block(sd, r + half_block4x4, c + half_block4x4, split_size)?;
            }
            PARTITION_HORZ_4 => {
                for i in 0..4 {
                    let rr = r + quarter_block4x4 * i;
                    if i < 3 || rr < self.mi_rows {
                        self.decode_block(sd, rr, c, sub_size)?;
                    }
                }
            }
            _ => {
                // PARTITION_VERT_4
                for i in 0..4 {
                    let cc = c + quarter_block4x4 * i;
                    if i < 3 || cc < self.mi_cols {
                        self.decode_block(sd, r, cc, sub_size)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The partition context: `ctx = left * 2 + above`.
    fn partition_ctx(&self, r: usize, c: usize, bsize: usize) -> usize {
        let bsl = MI_WIDTH_LOG2[bsize] as usize;
        let above = self.is_inside(r as isize - 1, c as isize)
            && (MI_WIDTH_LOG2[self.mi_sizes[self.mi_idx(r - 1, c)] as usize] as usize) < bsl;
        let left = self.is_inside(r as isize, c as isize - 1)
            && (MI_HEIGHT_LOG2[self.mi_sizes[self.mi_idx(r, c - 1)] as usize] as usize) < bsl;
        (left as usize) * 2 + above as usize
    }


    /// Read `partition` or `split_or_horz`.
    fn read_partition(
        &mut self,
        sd: &mut SymbolDecoder,
        r: usize,
        c: usize,
        bsize: usize,
        split_or_horz: bool,
    ) -> Result<usize, i32> {
        let ctx = self.partition_ctx(r, c, bsize);
        let bsl = MI_WIDTH_LOG2[bsize] as usize;
        let row: &mut [u16] = match bsl {
            1 => &mut self.cdfs.partition_w8[ctx],
            2 => &mut self.cdfs.partition_w16[ctx],
            3 => &mut self.cdfs.partition_w32[ctx],
            4 => &mut self.cdfs.partition_w64[ctx],
            _ => &mut self.cdfs.partition_w128[ctx],
        };
        if !split_or_horz {
            return Ok(sd.read_symbol(row));
        }
        // Construct the split_or_horz CDF from the partition CDF (section 8.3.2).
        let mut cdf = [0u16; 3];
        let mut psum = (row[PARTITION_VERT as usize] as u32 - row[PARTITION_VERT as usize - 1] as u32)
            + (row[PARTITION_SPLIT as usize] as u32 - row[PARTITION_SPLIT as usize - 1] as u32)
            + (row[PARTITION_HORZ_A as usize] as u32 - row[PARTITION_HORZ_A as usize - 1] as u32)
            + (row[PARTITION_VERT_A as usize] as u32 - row[PARTITION_VERT_A as usize - 1] as u32)
            + (row[PARTITION_VERT_B as usize] as u32 - row[PARTITION_VERT_B as usize - 1] as u32);
        if bsize != BLOCK_128X128 {
            psum += row[PARTITION_VERT_4 as usize] as u32 - row[PARTITION_VERT_4 as usize - 1] as u32;
        }
        cdf[0] = ((1u32 << 15) - psum) as u16;
        cdf[1] = 1 << 15;
        cdf[2] = 0;
        Ok(sd.read_symbol(&mut cdf))
    }

    /// `split_or_vert` CDF construction (section 8.3.2).
    fn read_partition_sov(
        &mut self,
        sd: &mut SymbolDecoder,
        r: usize,
        c: usize,
        bsize: usize,
    ) -> Result<usize, i32> {
        let ctx = self.partition_ctx(r, c, bsize);
        let bsl = MI_WIDTH_LOG2[bsize] as usize;
        let row: &mut [u16] = match bsl {
            2 => &mut self.cdfs.partition_w16[ctx],
            3 => &mut self.cdfs.partition_w32[ctx],
            4 => &mut self.cdfs.partition_w64[ctx],
            _ => &mut self.cdfs.partition_w128[ctx],
        };
        let mut cdf = [0u16; 3];
        let mut psum = (row[PARTITION_HORZ as usize] as u32 - row[PARTITION_HORZ as usize - 1] as u32)
            + (row[PARTITION_SPLIT as usize] as u32 - row[PARTITION_SPLIT as usize - 1] as u32)
            + (row[PARTITION_HORZ_A as usize] as u32 - row[PARTITION_HORZ_A as usize - 1] as u32)
            + (row[PARTITION_HORZ_B as usize] as u32 - row[PARTITION_HORZ_B as usize - 1] as u32)
            + (row[PARTITION_VERT_A as usize] as u32 - row[PARTITION_VERT_A as usize - 1] as u32);
        if bsize != BLOCK_128X128 {
            psum += row[PARTITION_HORZ_4 as usize] as u32 - row[PARTITION_HORZ_4 as usize - 1] as u32;
        }
        cdf[0] = ((1u32 << 15) - psum) as u16;
        cdf[1] = 1 << 15;
        cdf[2] = 0;
        Ok(sd.read_symbol(&mut cdf))
    }
}

// ============================================================================
// Block decoding (AV1 specification sections 5.11.4 - 5.11.45)
// ============================================================================

/// Read one symbol from an adaptive CDF row.
#[inline]
fn read_sym(sd: &mut SymbolDecoder, cdf: &mut [u16]) -> usize {
    sd.read_symbol(cdf)
}

impl<'a> FrameDecode<'a> {
    /// `decode_block` (section 5.11.4).
    fn decode_block(
        &mut self,
        sd: &mut SymbolDecoder,
        r: usize,
        c: usize,
        bsize: usize,
    ) -> Result<(), i32> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = bsize;
        let bw = bw4(bsize);
        let bh = bh4(bsize);
        self.has_chroma = if bh == 1 && self.subsampling_y != 0 && (r & 1) == 0 {
            false
        } else if bw == 1 && self.subsampling_x != 0 && (c & 1) == 0 {
            false
        } else {
            self.num_planes > 1
        };
        self.avail_u = self.is_inside(r as isize - 1, c as isize);
        self.avail_l = self.is_inside(r as isize, c as isize - 1);
        self.avail_uchroma = self.avail_u;
        self.avail_lchroma = self.avail_l;
        if self.has_chroma {
            if self.subsampling_y != 0 && bh == 1 {
                self.avail_uchroma = self.is_inside(r as isize - 2, c as isize);
            }
            if self.subsampling_x != 0 && bw == 1 {
                self.avail_lchroma = self.is_inside(r as isize, c as isize - 2);
            }
        } else {
            self.avail_uchroma = false;
            self.avail_lchroma = false;
        }

        self.mode_info(sd)?;
        self.palette_tokens(sd)?;
        self.read_block_tx_size(sd);

        if self.skip != 0 {
            self.reset_block_context();
        }

        // Store mode info over the block area.
        for y in 0..bh {
            for x in 0..bw {
                let idx = self.mi_idx(r + y, c + x);
                self.y_modes[idx] = self.y_mode;
                self.mode_ctxs[idx] = self.mode_ctx();
                if self.ref_frame[0] == INTRA_FRAME && self.has_chroma {
                    self.uv_modes[idx] = self.uv_mode;
                }
                self.ref_frames[idx] = self.ref_frame;
                if self.is_inter != 0 {
                    if self.use_intrabc == 0 {
                        self.comp_group_idxs[idx] = self.comp_group_idx;
                        self.compound_idxs[idx] = self.compound_idx;
                    }
                    self.interp_filters[idx] = self.interp_filter;
                    for ref_list in 0..1 + (self.ref_frame[1] > INTRA_FRAME) as usize {
                        self.mvs[idx][ref_list] = self.block_mvs[ref_list];
                    }
                }
            }
        }

        self.compute_prediction()?;
        self.residual(sd)?;

        for y in 0..bh {
            for x in 0..bw {
                let idx = self.mi_idx(r + y, c + x);
                self.is_inters[idx] = self.is_inter;
                self.skip_modes[idx] = self.skip_mode;
                self.skips[idx] = self.skip;
                self.tx_sizes[idx] = self.tx_size as u8;
                self.mi_sizes[idx] = bsize as u8;
                self.segment_ids[idx] = self.segment_id;
                self.palette_sizes[idx] = [self.palette_size_y, self.palette_size_uv];
                self.palette_colors[idx] = [self.palette_colors_y, self.palette_colors_u];
                self.delta_lfs[idx] = self.current_delta_lf;
            }
        }
        Ok(())
    }
    fn reset_block_context(&mut self) {
        let bw = bw4(self.mi_size);
        let bh = bh4(self.mi_size);
        let has_chroma = self.has_chroma;
        for plane in 0..1 + 2 * has_chroma as usize {
            let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
            let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
            for i in (self.mi_col >> sub_x)..((self.mi_col + bw) >> sub_x) {
                if i < self.above_level[plane].len() {
                    self.above_level[plane][i] = 0;
                    self.above_dc[plane][i] = 0;
                }
            }
            for i in (self.mi_row >> sub_y)..((self.mi_row + bh) >> sub_y) {
                if i < self.left_level[plane].len() {
                    self.left_level[plane][i] = 0;
                    self.left_dc[plane][i] = 0;
                }
            }
        }
    }

    /// `mode_info` (section 5.11.5).
    fn mode_info(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        if self.frame_is_intra {
            self.intra_frame_mode_info(sd)
        } else {
            self.inter_frame_mode_info(sd)
        }
    }

    /// Intra-frame flavour of `mode_info` (section 5.11.6).
    fn intra_frame_mode_info(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        self.skip = 0;
        let seg_id_pre_skip = self.seg_enabled
            && self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0;
        if seg_id_pre_skip {
            self.intra_segment_id(sd)?;
        }
        self.skip_mode = 0;
        self.read_skip(sd);
        if !seg_id_pre_skip {
            self.intra_segment_id(sd)?;
        }
        self.lossless_block = self.lossless_array[self.segment_id as usize];
        self.read_cdef(sd);
        self.read_delta_qindex(sd);
        self.read_delta_lf(sd);
        self.read_deltas = false;

        self.ref_frame = [INTRA_FRAME, NONE_FRAME];
        if self.fh.allow_intrabc != 0 {
            self.use_intrabc = read_sym(sd, &mut self.cdfs.intrabc) as u8;
        } else {
            self.use_intrabc = 0;
        }
        if self.use_intrabc != 0 {
            // Intra block copy is documented as unsupported (see FEATURES);
            // its prediction would copy the current frame.
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.use_intrabc != 0 {
            self.is_inter = 1;
            self.y_mode = DC_PRED;
            self.uv_mode = DC_PRED;
            self.motion_mode = SIMPLE;
            self.compound_type = COMPOUND_AVERAGE;
            self.palette_size_y = 0;
            self.palette_size_uv = 0;
            self.interp_filter = [BILINEAR, BILINEAR];
            let mut st = Stack::default();
            self.find_mv_stack(0, &mut st);
            self.assign_mv(sd, 0, &st)?;
        } else {
            self.is_inter = 0;
            let abovemode = INTRA_MODE_CONTEXT[if self.avail_u {
                self.mode_ctxs[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize
            } else {
                DC_PRED as usize
            }];
            let leftmode = INTRA_MODE_CONTEXT[if self.avail_l {
                self.mode_ctxs[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize
            } else {
                DC_PRED as usize
            }];
            self.y_mode = read_sym(sd, &mut self.cdfs.intra_frame_y_mode[abovemode as usize][leftmode as usize]) as u8;
            self.intra_angle_info_y(sd);
            if self.has_chroma {
                self.uv_mode = read_sym(sd, &mut self.cdfs.uv_mode_cfl_allowed[self.y_mode as usize]) as u8;
                if self.uv_mode == UV_CFL_PRED {
                    self.read_cfl_alphas(sd);
                }
                self.intra_angle_info_uv(sd);
            }
            self.palette_size_y = 0;
            self.palette_size_uv = 0;
            if self.mi_size >= BLOCK_8X8
                && block_width(self.mi_size) <= 64
                && block_height(self.mi_size) <= 64
                && self.fh.allow_screen_content_tools != 0
            {
                self.palette_mode_info(sd);
            }
            self.filter_intra_mode_info(sd);
        }
        Ok(())
    }

    /// `intra_segment_id` (section 5.11.7).
    fn intra_segment_id(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        if self.seg_enabled {
            self.read_segment_id(sd)?;
        } else {
            self.segment_id = 0;
        }
        Ok(())
    }

    /// `read_segment_id` (section 5.11.8).
    fn read_segment_id(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        let prev_ul = if self.avail_u && self.avail_l {
            self.segment_ids[self.mi_idx(self.mi_row - 1, self.mi_col - 1)] as i32
        } else {
            -1
        };
        let prev_u = if self.avail_u {
            self.segment_ids[self.mi_idx(self.mi_row - 1, self.mi_col)] as i32
        } else {
            -1
        };
        let prev_l = if self.avail_l {
            self.segment_ids[self.mi_idx(self.mi_row, self.mi_col - 1)] as i32
        } else {
            -1
        };
        let pred = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l }
        } else if prev_l == -1 {
            prev_u
        } else if prev_ul == prev_u {
            prev_u
        } else {
            prev_l
        };
        if self.skip != 0 {
            self.segment_id = pred as u8;
        } else {
            let ctx = if prev_ul < 0 {
                0
            } else if prev_ul == prev_u && prev_ul == prev_l {
                2
            } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
                1
            } else {
                0
            };
            let diff = read_sym(sd, &mut self.cdfs.segment_id[ctx]) as i32;
            self.segment_id = neg_deinterleave(diff, pred, self.last_active_seg_id as i32 + 1) as u8;
        }
        Ok(())
    }

    /// `read_skip` (section 5.11.12).
    fn read_skip(&mut self, sd: &mut SymbolDecoder) {
        let seg_id_pre_skip = self.seg_enabled
            && self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0;
        if seg_id_pre_skip {
            self.skip = 1;
        } else {
            let mut ctx = 0usize;
            if self.avail_u {
                ctx += self.skips[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize;
            }
            if self.avail_l {
                ctx += self.skips[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize;
            }
            self.skip = read_sym(sd, &mut self.cdfs.skip[ctx]) as u8;
        }
    }

    /// `read_skip_mode` (section 5.11.10).
    fn read_skip_mode(&mut self, sd: &mut SymbolDecoder) {
        if self.seg_enabled
            && (self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0
                || self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_REF_FRAME] != 0
                || self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_GLOBAL_MV] != 0)
            || self.fh.skip_mode_present == 0
            || block_width(self.mi_size) < 8
            || block_height(self.mi_size) < 8
        {
            self.skip_mode = 0;
        } else {
            let mut ctx = 0usize;
            if self.avail_u {
                ctx += self.skip_modes[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize;
            }
            if self.avail_l {
                ctx += self.skip_modes[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize;
            }
            self.skip_mode = read_sym(sd, &mut self.cdfs.skip_mode[ctx]) as u8;
        }
    }

    /// `read_cdef` (section 5.11.40).
    fn read_cdef(&mut self, sd: &mut SymbolDecoder) {
        if self.skip != 0 || self.coded_lossless || self.seq.enable_cdef == 0 || self.fh.allow_intrabc != 0 {
            return;
        }
        let cdef_size4 = bw4(BLOCK_64X64);
        let r = self.mi_row & !(cdef_size4 - 1);
        let c = self.mi_col & !(cdef_size4 - 1);
        let idx = (r >> 4) * self.cdef_cols + (c >> 4);
        if idx < self.cdef_indices.len() && self.cdef_indices[idx] == -1 {
            let v = sd.read_literal(self.fh.cdef_bits as i32) as i8;
            self.cdef_indices[idx] = v;
            let w = bw4(self.mi_size);
            let h = bh4(self.mi_size);
            let mut i = r;
            while i < r + h {
                let mut j = c;
                while j < c + w {
                    let ii = (i >> 4) * self.cdef_cols + (j >> 4);
                    if ii < self.cdef_indices.len() {
                        self.cdef_indices[ii] = v;
                    }
                    j += cdef_size4;
                }
                i += cdef_size4;
            }
        }
    }

    /// `read_delta_qindex` (section 5.11.14).
    fn read_delta_qindex(&mut self, sd: &mut SymbolDecoder) {
        let sb_size = if self.use_128x128_sb { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.mi_size == sb_size && self.skip != 0 {
            return;
        }
        if self.read_deltas {
            let mut delta_q_abs = read_sym(sd, &mut self.cdfs.delta_q) as i32;
            const DELTA_Q_SMALL: i32 = 3;
            if delta_q_abs == DELTA_Q_SMALL {
                let rem_bits = sd.read_literal(3) as i32 + 1;
                let abs_bits = sd.read_literal(rem_bits) as i32;
                delta_q_abs = abs_bits + (1 << rem_bits) + 1;
            }
            if delta_q_abs != 0 {
                let sign = sd.read_literal(1);
                let reduced = if sign != 0 { -delta_q_abs } else { delta_q_abs };
                self.current_qindex =
                    (self.current_qindex + (reduced << self.fh.delta_q_res)).clamp(1, 255);
            }
        }
    }

    /// `read_delta_lf` (section 5.11.15).
    fn read_delta_lf(&mut self, sd: &mut SymbolDecoder) {
        let sb_size = if self.use_128x128_sb { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.mi_size == sb_size && self.skip != 0 {
            return;
        }
        if self.read_deltas && self.fh.delta_lf_present != 0 {
            let mut frame_lf_count = 1;
            if self.fh.delta_lf_multi != 0 {
                frame_lf_count = if self.num_planes > 1 { FRAME_LF_COUNT } else { FRAME_LF_COUNT - 2 };
            }
            const DELTA_LF_SMALL: i32 = 3;
            for i in 0..frame_lf_count {
                let cdf: &mut [u16] = if self.fh.delta_lf_multi != 0 {
                    &mut self.cdfs.delta_lf_multi[i]
                } else {
                    &mut self.cdfs.delta_lf
                };
                let mut delta_lf_abs = read_sym(sd, cdf) as i32;
                if delta_lf_abs == DELTA_LF_SMALL {
                    let rem_bits = sd.read_literal(3) as i32;
                    let n = rem_bits + 1;
                    let abs_bits = sd.read_literal(n) as i32;
                    delta_lf_abs = abs_bits + (1 << n) + 1;
                }
                if delta_lf_abs != 0 {
                    let sign = sd.read_literal(1);
                    let reduced = if sign != 0 { -delta_lf_abs } else { delta_lf_abs };
                    self.current_delta_lf[i] = (self.current_delta_lf[i] as i32
                        + (reduced << self.fh.delta_lf_res))
                        .clamp(-MAX_LOOP_FILTER, MAX_LOOP_FILTER) as i8;
                }
            }
        }
    }

    /// `read_is_inter` (section 5.11.26).
    fn read_is_inter(&mut self, sd: &mut SymbolDecoder) {
        if self.skip_mode != 0 {
            self.is_inter = 1;
        } else if self.seg_enabled
            && self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_REF_FRAME] != 0
        {
            self.is_inter = (self.seg_feature_value[self.segment_id as usize][AV1_SEG_LVL_REF_FRAME]
                != INTRA_FRAME as i16) as u8;
        } else if self.seg_enabled
            && self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_GLOBAL_MV] != 0
        {
            self.is_inter = 1;
        } else {
            let left_intra = if self.avail_l {
                self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)][0] <= INTRA_FRAME
            } else {
                true
            };
            let above_intra = if self.avail_u {
                self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)][0] <= INTRA_FRAME
            } else {
                true
            };
            let ctx = if self.avail_u && self.avail_l {
                if left_intra && above_intra {
                    3
                } else {
                    usize::from(left_intra || above_intra)
                }
            } else if self.avail_u || self.avail_l {
                2 * usize::from(if self.avail_u { above_intra } else { left_intra })
            } else {
                0
            };
            self.is_inter = read_sym(sd, &mut self.cdfs.is_inter[ctx]) as u8;
        }
    }

    /// `intra_angle_info_y` (section 5.11.44).
    fn intra_angle_info_y(&mut self, sd: &mut SymbolDecoder) {
        self.angle_delta_y = 0;
        if self.mi_size >= BLOCK_8X8 && is_directional_mode(self.y_mode) {
            let v = read_sym(sd, &mut self.cdfs.angle_delta[(self.y_mode - V_PRED) as usize]);
            self.angle_delta_y = v as i8 - MAX_ANGLE_DELTA as i8;
        }
    }

    /// `intra_angle_info_uv`.
    fn intra_angle_info_uv(&mut self, sd: &mut SymbolDecoder) {
        self.angle_delta_uv = 0;
        if self.mi_size >= BLOCK_8X8 && is_directional_mode(self.uv_mode) {
            let v = read_sym(sd, &mut self.cdfs.angle_delta[(self.uv_mode - V_PRED) as usize]);
            self.angle_delta_uv = v as i8 - MAX_ANGLE_DELTA as i8;
        }
    }

    /// `read_cfl_alphas` (section 5.11.46).
    fn read_cfl_alphas(&mut self, sd: &mut SymbolDecoder) {
        self.cfl_alpha_sign = read_sym(sd, &mut self.cdfs.cfl_sign) as u8;
        let sign_u = (self.cfl_alpha_sign + 1) / 3;
        let sign_v = (self.cfl_alpha_sign + 1) % 3;
        if sign_u != 0 {
            let ctx = (sign_u as usize - 1) * 3 + sign_v as usize;
            let v = read_sym(sd, &mut self.cdfs.cfl_alpha[ctx]) as i8 + 1;
            self.cfl_alpha_u = if sign_u == 1 { -v } else { v };
        } else {
            self.cfl_alpha_u = 0;
        }
        if sign_v != 0 {
            let ctx = (sign_v as usize - 1) * 3 + sign_u as usize;
            let v = read_sym(sd, &mut self.cdfs.cfl_alpha[ctx]) as i8 + 1;
            self.cfl_alpha_v = if sign_v == 1 { -v } else { v };
        } else {
            self.cfl_alpha_v = 0;
        }
    }

    /// `filter_intra_mode_info` (section 5.11.19).
    fn filter_intra_mode_info(&mut self, sd: &mut SymbolDecoder) {
        self.use_filter_intra = 0;
        if self.seq.enable_filter_intra != 0
            && self.y_mode == DC_PRED
            && self.palette_size_y == 0
            && block_width(self.mi_size).max(block_height(self.mi_size)) <= 32
        {
            self.use_filter_intra = read_sym(sd, &mut self.cdfs.filter_intra[self.mi_size]) as u8;
            if self.use_filter_intra != 0 {
                self.filter_intra_mode = read_sym(sd, &mut self.cdfs.filter_intra_mode) as u8;
            }
        }
    }
}

/// `is_directional_mode( mode )`.
#[inline]
fn is_directional_mode(mode: u8) -> bool {
    mode >= V_PRED && mode <= D67_PRED
}

/// `neg_deinterleave( diff, ref, max )` (section 5.11.8).
fn neg_deinterleave(diff: i32, r: i32, max: i32) -> i32 {
    if r == 0 {
        return diff;
    }
    if r >= max - 1 {
        return max - diff - 1;
    }
    if 2 * r < max {
        if diff <= 2 * r {
            if diff & 1 != 0 {
                r + ((diff + 1) >> 1)
            } else {
                r - (diff >> 1)
            }
        } else {
            diff
        }
    } else if diff <= 2 * (max - r - 1) {
        if diff & 1 != 0 {
            r + ((diff + 1) >> 1)
        } else {
            r - (diff >> 1)
        }
    } else {
        max - (diff + 1)
    }
}

impl<'a> FrameDecode<'a> {
    /// The mode value stored in the above/left mode context (dav1d stores the
    /// intra mode for intra blocks - filter-intra as DC - and the small inter
    /// mode enum for inter blocks).
    fn mode_ctx(&self) -> u8 {
        if self.is_inter != 0 {
            if self.ref_frame[1] > INTRA_FRAME {
                self.y_mode_inter.saturating_sub(NEAREST_NEARESTMV)
            } else {
                self.y_mode_inter.saturating_sub(NEARESTMV)
            }
        } else {
            self.y_mode
        }
    }
}

// ============================================================================
// Inter frame mode info (sections 5.11.16 - 5.11.33)
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// `inter_frame_mode_info` (section 5.11.16).
    fn inter_frame_mode_info(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        self.use_intrabc = 0;
        let left_ref = if self.avail_l {
            self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)]
        } else {
            [INTRA_FRAME, NONE_FRAME]
        };
        let above_ref = if self.avail_u {
            self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)]
        } else {
            [INTRA_FRAME, NONE_FRAME]
        };
        let left_intra = left_ref[0] <= INTRA_FRAME;
        let above_intra = above_ref[0] <= INTRA_FRAME;
        let left_single = left_ref[1] <= INTRA_FRAME;
        let above_single = above_ref[1] <= INTRA_FRAME;

        self.skip = 0;
        self.inter_segment_id(sd, true)?;
        self.read_skip_mode(sd);
        if self.skip_mode != 0 {
            self.skip = 1;
        } else {
            self.read_skip(sd);
        }
        let seg_id_pre_skip = self.seg_enabled
            && self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0;
        if !seg_id_pre_skip {
            self.inter_segment_id(sd, false)?;
        }
        self.lossless_block = self.lossless_array[self.segment_id as usize];
        self.read_cdef(sd);
        self.read_delta_qindex(sd);
        self.read_delta_lf(sd);
        self.read_deltas = false;

        self.read_is_inter(sd);
        if self.is_inter != 0 {
            self.inter_block_mode_info(sd, left_ref, above_ref, left_intra, above_intra, left_single, above_single)?;
        } else {
            self.intra_block_mode_info(sd)?;
        }
        Ok(())
    }

    /// `inter_segment_id` (section 5.11.17).
    fn inter_segment_id(&mut self, sd: &mut SymbolDecoder, pre_skip: bool) -> Result<(), i32> {
        if self.seg_enabled {
            let predicted_segment_id = self.get_segment_id();
            if self.fh.segmentation_update_map != 0 {
                let seg_id_pre_skip = self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0
                    || self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_REF_FRAME] != 0
                    || self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_GLOBAL_MV] != 0;
                if pre_skip && !seg_id_pre_skip {
                    self.segment_id = 0;
                    return Ok(());
                }
                if !pre_skip {
                    if self.skip != 0 {
                        let seg_id_predicted = 0u8;
                        let bw = bw4(self.mi_size);
                        let bh = bh4(self.mi_size);
                        for i in 0..bw {
                            if self.mi_col + i < self.above_seg_pred.len() {
                                self.above_seg_pred[self.mi_col + i] = seg_id_predicted;
                            }
                        }
                        for i in 0..bh {
                            if self.mi_row + i < self.left_seg_pred.len() {
                                self.left_seg_pred[self.mi_row + i] = seg_id_predicted;
                            }
                        }
                        self.read_segment_id(sd)?;
                        return Ok(());
                    }
                }
                if self.fh.segmentation_temporal_update == 1 {
                    let ctx = self.left_seg_pred[self.mi_row] as usize + self.above_seg_pred[self.mi_col] as usize;
                    let seg_id_predicted = read_sym(sd, &mut self.cdfs.segment_id_predicted[ctx]) as u8;
                    if seg_id_predicted != 0 {
                        self.segment_id = predicted_segment_id;
                    } else {
                        self.read_segment_id(sd)?;
                    }
                    let bw = bw4(self.mi_size);
                    let bh = bh4(self.mi_size);
                    for i in 0..bw {
                        if self.mi_col + i < self.above_seg_pred.len() {
                            self.above_seg_pred[self.mi_col + i] = seg_id_predicted;
                        }
                    }
                    for i in 0..bh {
                        if self.mi_row + i < self.left_seg_pred.len() {
                            self.left_seg_pred[self.mi_row + i] = seg_id_predicted;
                        }
                    }
                } else {
                    self.read_segment_id(sd)?;
                }
            } else {
                self.segment_id = predicted_segment_id;
            }
        } else {
            self.segment_id = 0;
        }
        Ok(())
    }

    /// `get_segment_id` (section 5.11.28): the smallest segment id in the
    /// on-screen region of the previous segmentation map.
    fn get_segment_id(&self) -> u8 {
        let bw = bw4(self.mi_size);
        let bh = bh4(self.mi_size);
        let x_mis = (self.mi_cols - self.mi_col).min(bw);
        let y_mis = (self.mi_rows - self.mi_row).min(bh);
        let mut seg = 7u8;
        if let Some(prev) = &self.prev_segment_ids {
            for y in 0..y_mis {
                for x in 0..x_mis {
                    let v = prev[(self.mi_row + y) * self.mi_cols + self.mi_col + x];
                    seg = seg.min(v);
                }
            }
        } else {
            seg = 0;
        }
        seg
    }

    /// `intra_block_mode_info` (section 5.11.29).
    fn intra_block_mode_info(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        self.ref_frame = [INTRA_FRAME, NONE_FRAME];
        let size_group = SIZE_GROUP[self.mi_size] as usize;
        self.y_mode = read_sym(sd, &mut self.cdfs.y_mode[size_group]) as u8;
        self.intra_angle_info_y(sd);
        if self.has_chroma {
            let cfl_allowed = if self.lossless_block {
                get_plane_residual_size(self.mi_size, 1) == BLOCK_4X4
            } else {
                block_width(self.mi_size).max(block_height(self.mi_size)) <= 32
            };
            self.uv_mode = if cfl_allowed {
                read_sym(sd, &mut self.cdfs.uv_mode_cfl_allowed[self.y_mode as usize]) as u8
            } else {
                read_sym(sd, &mut self.cdfs.uv_mode_cfl_not_allowed[self.y_mode as usize]) as u8
            };
            if self.uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas(sd);
            }
            self.intra_angle_info_uv(sd);
        } else {
            self.uv_mode = DC_PRED;
        }
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        if self.mi_size >= BLOCK_8X8
            && block_width(self.mi_size) <= 64
            && block_height(self.mi_size) <= 64
            && self.fh.allow_screen_content_tools != 0
        {
            self.palette_mode_info(sd);
        }
        self.filter_intra_mode_info(sd);
        Ok(())
    }

    /// `inter_block_mode_info` (section 5.11.30).
    fn inter_block_mode_info(
        &mut self,
        sd: &mut SymbolDecoder,
        left_ref: [i8; 2],
        above_ref: [i8; 2],
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> Result<(), i32> {
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        self.read_ref_frames(sd, left_ref, above_ref, left_intra, above_intra, left_single, above_single)?;
        let is_compound = (self.ref_frame[1] > INTRA_FRAME) as usize;

        let mut st = Stack::default();
        self.find_mv_stack(is_compound, &mut st);

        if self.skip_mode != 0 {
            self.y_mode_inter = NEAREST_NEARESTMV;
        } else if self.seg_enabled
            && (self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0
                || self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_GLOBAL_MV] != 0)
        {
            self.y_mode_inter = GLOBALMV;
        } else if is_compound != 0 {
            let ctx = COMPOUND_MODE_CTX_MAP[(st.ref_mv_context >> 1) as usize]
                [st.new_mv_context.min(COMP_NEWMV_CTXS - 1)];
            let compound_mode = read_sym(sd, &mut self.cdfs.compound_mode[ctx as usize]) as u8;
            self.y_mode_inter = NEAREST_NEARESTMV + compound_mode;
        } else {
            let new_mv = read_sym(sd, &mut self.cdfs.new_mv[st.new_mv_context]);
            if new_mv == 0 {
                self.y_mode_inter = NEWMV;
            } else {
                let zero_mv = read_sym(sd, &mut self.cdfs.zero_mv[st.zero_mv_context]);
                if zero_mv == 0 {
                    self.y_mode_inter = GLOBALMV;
                } else {
                    let ref_mv = read_sym(sd, &mut self.cdfs.ref_mv[st.ref_mv_context]);
                    self.y_mode_inter = if ref_mv == 0 { NEARESTMV } else { NEARMV };
                }
            }
        }

        self.ref_mv_idx = 0;
        if self.y_mode_inter == NEWMV || self.y_mode_inter == NEW_NEWMV {
            for idx in 0..2 {
                if st.num_mv_found > idx + 1 {
                    let drl_mode = read_sym(sd, &mut self.cdfs.drl_mode[st.drl_ctx_stack[idx] as usize]);
                    if drl_mode == 0 {
                        self.ref_mv_idx = idx as u8;
                        break;
                    }
                    self.ref_mv_idx = idx as u8 + 1;
                }
            }
        } else if has_nearmv(self.y_mode_inter) {
            self.ref_mv_idx = 1;
            for idx in 1..3 {
                if st.num_mv_found > idx + 1 {
                    let drl_mode = read_sym(sd, &mut self.cdfs.drl_mode[st.drl_ctx_stack[idx] as usize]);
                    if drl_mode == 0 {
                        self.ref_mv_idx = idx as u8;
                        break;
                    }
                    self.ref_mv_idx = idx as u8 + 1;
                }
            }
        }

        self.assign_mv(sd, is_compound, &st)?;
        self.read_interintra_mode(sd, is_compound);
        self.read_motion_mode(sd, is_compound);
        self.read_compound_type(sd, is_compound);

        if self.fh.interpolation_filter == AV1_INTERPOLATION_FILTER_SWITCHABLE {
            let n_dirs = if self.seq.enable_dual_filter != 0 { 2 } else { 1 };
            for dir in 0..n_dirs {
                if self.needs_interp_filter(dir) {
                    let ctx = self.interp_filter_ctx(dir, left_ref, above_ref);
                    self.interp_filter[dir] = read_sym(sd, &mut self.cdfs.interp_filter[ctx]) as u8;
                } else {
                    self.interp_filter[dir] = EIGHTTAP;
                }
            }
            if self.seq.enable_dual_filter == 0 {
                self.interp_filter[1] = self.interp_filter[0];
            }
        } else {
            self.interp_filter = [self.fh.interpolation_filter, self.fh.interpolation_filter];
        }
        Ok(())
    }

    /// `read_ref_frames` (section 5.11.31).
    fn read_ref_frames(
        &mut self,
        sd: &mut SymbolDecoder,
        left_ref: [i8; 2],
        above_ref: [i8; 2],
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> Result<(), i32> {
        if self.skip_mode != 0 {
            self.ref_frame = [self.skip_mode_frame_idx[0] as i8, self.skip_mode_frame_idx[1] as i8];
        } else if self.seg_enabled
            && self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_REF_FRAME] != 0
        {
            self.ref_frame = [
                self.seg_feature_value[self.segment_id as usize][AV1_SEG_LVL_REF_FRAME] as i8,
                NONE_FRAME,
            ];
        } else if self.seg_enabled
            && (self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_SKIP] != 0
                || self.seg_feature_enabled[self.segment_id as usize][AV1_SEG_LVL_GLOBAL_MV] != 0)
        {
            self.ref_frame = [LAST_FRAME, NONE_FRAME];
        } else {
            let bw = bw4(self.mi_size);
            let bh = bh4(self.mi_size);
            let comp_mode = if self.fh.reference_select != 0 && bw.min(bh) >= 2 {
                let ctx;
                if self.avail_u && self.avail_l {
                    if above_single && left_single {
                        ctx = (check_backward(above_ref[0]) ^ check_backward(left_ref[0])) as usize;
                    } else if above_single {
                        ctx = 2 + ((check_backward(above_ref[0]) || above_intra) as usize);
                    } else if left_single {
                        ctx = 2 + ((check_backward(left_ref[0]) || left_intra) as usize);
                    } else {
                        ctx = 4;
                    }
                } else if self.avail_u {
                    ctx = if above_single { check_backward(above_ref[0]) as usize } else { 3 };
                } else if self.avail_l {
                    ctx = if left_single { check_backward(left_ref[0]) as usize } else { 3 };
                } else {
                    ctx = 1;
                }
                let v = read_sym(sd, &mut self.cdfs.comp_mode[ctx]) as u8;
                if v == 0 { 0u8 } else { 1u8 }
            } else {
                0
            };
            if comp_mode == 1 {
                // COMPOUND_REFERENCE
                let cctx = ref_count_ctx(
                    count_refs(self.avail_u, self.avail_l, above_ref, left_ref, LAST_FRAME)
                        + count_refs(self.avail_u, self.avail_l, above_ref, left_ref, LAST2_FRAME) as u8,
                    count_refs(self.avail_u, self.avail_l, above_ref, left_ref, LAST3_FRAME)
                        + count_refs(self.avail_u, self.avail_l, above_ref, left_ref, GOLDEN_FRAME) as u8,
                ) as usize;
                let comp_ref_type = read_sym(sd, &mut self.cdfs.comp_ref_type[cctx]) as u8;
                if comp_ref_type == 0 {
                    // UNIDIR_COMP_REFERENCE
                    let uni_ctx = ref_count_ctx(
                        count_refs(self.avail_u, self.avail_l, above_ref, left_ref, BWDREF_FRAME)
                            + count_refs(self.avail_u, self.avail_l, above_ref, left_ref, ALTREF2_FRAME) as u8,
                        count_refs(self.avail_u, self.avail_l, above_ref, left_ref, ALTREF_FRAME) as u8,
                    ) as usize;
                    let uni_comp_ref = read_sym(sd, &mut self.cdfs.uni_comp_ref[uni_ctx][0]) as u8;
                    if uni_comp_ref != 0 {
                        self.ref_frame = [BWDREF_FRAME, ALTREF_FRAME];
                    } else {
                        let p1 = read_sym(sd, &mut self.cdfs.uni_comp_ref[uni_ctx][1]) as u8;
                        if p1 != 0 {
                            let p2 = read_sym(sd, &mut self.cdfs.uni_comp_ref[uni_ctx][2]) as u8;
                            self.ref_frame = if p2 != 0 {
                                [LAST_FRAME, GOLDEN_FRAME]
                            } else {
                                [LAST_FRAME, LAST3_FRAME]
                            };
                        } else {
                            self.ref_frame = [LAST_FRAME, LAST2_FRAME];
                        }
                    }
                } else {
                    // BIDIR_COMP_REFERENCE
                    let c0 = ref_count_ctx(
                        count_refs(self.avail_u, self.avail_l, above_ref, left_ref, LAST_FRAME) as u8,
                        count_refs(self.avail_u, self.avail_l, above_ref, left_ref, LAST2_FRAME) as u8,
                    ) as usize;
                    let comp_ref = read_sym(sd, &mut self.cdfs.comp_ref[c0][0]) as u8;
                    let r0 = if comp_ref == 0 {
                        let p1 = read_sym(sd, &mut self.cdfs.comp_ref[c0][1]) as u8;
                        if p1 != 0 { LAST2_FRAME } else { LAST_FRAME }
                    } else {
                        let p2 = read_sym(sd, &mut self.cdfs.comp_ref[c0][2]) as u8;
                        if p2 != 0 { GOLDEN_FRAME } else { LAST3_FRAME }
                    };
                    let bctx = ref_count_ctx(
                        count_refs(self.avail_u, self.avail_l, above_ref, left_ref, BWDREF_FRAME)
                            + count_refs(self.avail_u, self.avail_l, above_ref, left_ref, ALTREF2_FRAME) as u8,
                        count_refs(self.avail_u, self.avail_l, above_ref, left_ref, ALTREF_FRAME) as u8,
                    ) as usize;
                    let comp_bwdref = read_sym(sd, &mut self.cdfs.comp_bwd_ref[bctx][0]) as u8;
                    let r1 = if comp_bwdref == 0 {
                        let p1 = read_sym(sd, &mut self.cdfs.comp_bwd_ref[bctx][1]) as u8;
                        if p1 != 0 { ALTREF2_FRAME } else { BWDREF_FRAME }
                    } else {
                        ALTREF_FRAME
                    };
                    self.ref_frame = [r0, r1];
                }
            } else {
                // SINGLE_REFERENCE
                let p1 = read_sym(sd, &mut self.cdfs.single_ref[ref_ctx_single(self, 0)][0]) as u8;
                if p1 != 0 {
                    let p2 = read_sym(sd, &mut self.cdfs.single_ref[ref_ctx_single(self, 1)][1]) as u8;
                    if p2 == 0 {
                        let p6 = read_sym(sd, &mut self.cdfs.single_ref[ref_ctx_single(self, 6)][5]) as u8;
                        self.ref_frame[0] = if p6 != 0 { ALTREF2_FRAME } else { BWDREF_FRAME };
                    } else {
                        self.ref_frame[0] = ALTREF_FRAME;
                    }
                } else {
                    let p3 = read_sym(sd, &mut self.cdfs.single_ref[ref_ctx_single(self, 3)][2]) as u8;
                    if p3 != 0 {
                        let p5 = read_sym(sd, &mut self.cdfs.single_ref[ref_ctx_single(self, 5)][4]) as u8;
                        self.ref_frame[0] = if p5 != 0 { GOLDEN_FRAME } else { LAST3_FRAME };
                    } else {
                        let p4 = read_sym(sd, &mut self.cdfs.single_ref[ref_ctx_single(self, 4)][3]) as u8;
                        self.ref_frame[0] = if p4 != 0 { LAST2_FRAME } else { LAST_FRAME };
                    }
                }
                self.ref_frame[1] = NONE_FRAME;
            }
        }
        Ok(())
    }
}

/// `check_backward( refFrame )`.
#[inline]
fn check_backward(rf: i8) -> bool {
    rf >= BWDREF_FRAME && rf <= ALTREF_FRAME
}

/// `ref_count_ctx( counts0, counts1 )`.
#[inline]
fn ref_count_ctx(counts0: u8, counts1: u8) -> u8 {
    if counts0 < counts1 {
        0
    } else if counts0 == counts1 {
        1
    } else {
        2
    }
}

/// `count_refs( frameType )`.
fn count_refs(avail_u: bool, avail_l: bool, above_ref: [i8; 2], left_ref: [i8; 2], frame_type: i8) -> u8 {
    let mut c = 0u8;
    if avail_u {
        if above_ref[0] == frame_type { c += 1; }
        if above_ref[1] == frame_type { c += 1; }
    }
    if avail_l {
        if left_ref[0] == frame_type { c += 1; }
        if left_ref[1] == frame_type { c += 1; }
    }
    c
}

/// Context for single_ref_p1..p6 (section 8.3.2).
fn ref_ctx_single(f: &FrameDecode, which: usize) -> usize {
    let (au, al) = (f.avail_u, f.avail_l);
    // The neighbor ref arrays are re-derived here from the MI arrays.
    let above_ref = if au { f.ref_frames[f.mi_idx(f.mi_row - 1, f.mi_col)] } else { [INTRA_FRAME, NONE_FRAME] };
    let left_ref = if al { f.ref_frames[f.mi_idx(f.mi_row, f.mi_col - 1)] } else { [INTRA_FRAME, NONE_FRAME] };
    let cnt = |ft: i8| count_refs(au, al, above_ref, left_ref, ft);
    match which {
        0 | 1 => {
            let fwd = cnt(LAST_FRAME) + cnt(LAST2_FRAME) + cnt(LAST3_FRAME) + cnt(GOLDEN_FRAME);
            let bwd = cnt(BWDREF_FRAME) + cnt(ALTREF2_FRAME) + cnt(ALTREF_FRAME);
            ref_count_ctx(fwd, bwd) as usize
        }
        2 => ref_count_ctx(cnt(BWDREF_FRAME) + cnt(ALTREF2_FRAME), cnt(ALTREF_FRAME)) as usize,
        3 => {
            ref_count_ctx(
                cnt(LAST_FRAME) + cnt(LAST2_FRAME),
                cnt(LAST3_FRAME) + cnt(GOLDEN_FRAME),
            ) as usize
        }
        4 => ref_count_ctx(cnt(LAST_FRAME), cnt(LAST2_FRAME)) as usize,
        5 => ref_count_ctx(cnt(LAST3_FRAME), cnt(GOLDEN_FRAME)) as usize,
        _ => ref_count_ctx(cnt(BWDREF_FRAME), cnt(ALTREF2_FRAME)) as usize,
    }
}

// ============================================================================
// Motion vector stack (AV1 specification section 7.10)
// ============================================================================

/// Local state of the find_mv_stack process.
#[derive(Default)]
pub struct Stack {
    pub ref_stack_mv: [[[i16; 2]; 2]; MAX_REF_MV_STACK_SIZE],
    pub weight_stack: [u16; MAX_REF_MV_STACK_SIZE],
    pub num_mv_found: usize,
    pub new_mv_count: u32,
    pub found_match: bool,
    pub total_matches: u32,
    pub ref_id_mvs: [[[i16; 2]; 2]; 2],
    pub ref_id_count: [usize; 2],
    pub ref_diff_mvs: [[[i16; 2]; 2]; 2],
    pub ref_diff_count: [usize; 2],
    pub global_mvs: [[i16; 2]; 2],
    pub drl_ctx_stack: [u8; MAX_REF_MV_STACK_SIZE],
    pub new_mv_context: usize,
    pub ref_mv_context: usize,
    pub zero_mv_context: usize,
}

impl<'a> FrameDecode<'a> {
    /// `setup_global_mv( refList )` (section 7.10.2.1).
    fn setup_global_mv(&self, ref_list: usize) -> [i16; 2] {
        let rf = self.ref_frame[ref_list] as usize;
        let typ = if rf != INTRA_FRAME as usize {
            self.gm_type[rf]
        } else {
            AV1_WARP_MODEL_IDENTITY
        };
        let bw = block_width(self.mi_size) as i32;
        let bh = block_height(self.mi_size) as i32;
        let mut mv = [0i16; 2];
        if rf == INTRA_FRAME as usize || typ == AV1_WARP_MODEL_IDENTITY {
            mv = [0, 0];
        } else if typ == AV1_WARP_MODEL_TRANSLATION {
            mv[0] = (self.gm_params[rf][0] >> (AV1_WARPEDMODEL_PREC_BITS - 3)) as i16;
            mv[1] = (self.gm_params[rf][1] >> (AV1_WARPEDMODEL_PREC_BITS - 3)) as i16;
        } else {
            let x = (self.mi_col * MI_SIZE) as i32 + bw / 2 - 1;
            let y = (self.mi_row * MI_SIZE) as i32 + bh / 2 - 1;
            let xc = (self.gm_params[rf][2] - (1 << AV1_WARPEDMODEL_PREC_BITS)) * x
                + self.gm_params[rf][3] * y
                + self.gm_params[rf][0];
            let yc = self.gm_params[rf][4] * x
                + (self.gm_params[rf][5] - (1 << AV1_WARPEDMODEL_PREC_BITS)) * y
                + self.gm_params[rf][1];
            if self.fh.allow_high_precision_mv != 0 {
                mv[0] = round2_signed(yc as i64, (AV1_WARPEDMODEL_PREC_BITS - 3) as u32) as i16;
                mv[1] = round2_signed(xc as i64, (AV1_WARPEDMODEL_PREC_BITS - 3) as u32) as i16;
            } else {
                mv[0] = (round2_signed(yc as i64, (AV1_WARPEDMODEL_PREC_BITS - 2) as u32) * 2) as i16;
                mv[1] = (round2_signed(xc as i64, (AV1_WARPEDMODEL_PREC_BITS - 2) as u32) * 2) as i16;
            }
        }
        self.lower_mv_precision(&mut mv);
        mv
    }

    /// `lower_mv_precision( candMv )` (section 7.10.2.10).
    fn lower_mv_precision(&self, mv: &mut [i16; 2]) {
        if self.fh.allow_high_precision_mv != 0 {
            return;
        }
        for i in 0..2 {
            if self.force_integer_mv {
                let a = (mv[i] as i32).abs();
                let a_int = (a + 3) >> 3;
                mv[i] = if mv[i] > 0 { (a_int << 3) as i16 } else { (-(a_int << 3)) as i16 };
            } else if mv[i] & 1 != 0 {
                if mv[i] > 0 {
                    mv[i] -= 1;
                } else {
                    mv[i] += 1;
                }
            }
        }
    }

    /// `find_mv_stack( isCompound )` (section 7.10.2).
    fn find_mv_stack(&self, is_compound: usize, st: &mut Stack) {
        st.num_mv_found = 0;
        st.new_mv_count = 0;
        st.global_mvs[0] = self.setup_global_mv(0);
        if is_compound != 0 {
            st.global_mvs[1] = self.setup_global_mv(1);
        }
        st.found_match = false;

        self.scan_row(-1, is_compound, st);
        let mut found_above_match = st.found_match;
        st.found_match = false;
        self.scan_col(-1, is_compound, st);
        let mut found_left_match = st.found_match;
        st.found_match = false;

        let bw = bw4(self.mi_size);
        let bh = bh4(self.mi_size);
        if bw.max(bh) <= 16 {
            self.scan_point(-1, bw as isize, is_compound, st);
        }
        if st.found_match {
            found_above_match = true;
        }
        let close_matches = usize::from(found_above_match) + usize::from(found_left_match);
        let num_nearest = st.num_mv_found;
        let num_new = st.new_mv_count;
        for idx in 0..num_nearest {
            st.weight_stack[idx] += REF_CAT_LEVEL;
        }

        st.zero_mv_context = 0;
        if self.fh.use_ref_frame_mvs != 0 {
            self.temporal_scan(is_compound, st);
        }
        self.scan_point(-1, -1, is_compound, st);
        if st.found_match {
            found_above_match = true;
        }
        st.found_match = false;
        self.scan_row(-3, is_compound, st);
        if st.found_match {
            found_above_match = true;
        }
        st.found_match = false;
        self.scan_col(-3, is_compound, st);
        if st.found_match {
            found_left_match = true;
        }
        st.found_match = false;
        if bh > 1 {
            self.scan_row(-5, is_compound, st);
            if st.found_match {
                found_above_match = true;
            }
        }
        st.found_match = false;
        if bw > 1 {
            self.scan_col(-5, is_compound, st);
            if st.found_match {
                found_left_match = true;
            }
        }
        let total_matches = u32::from(found_above_match) + u32::from(found_left_match);
        st.total_matches = total_matches;

        sort_stack(st, 0, num_nearest, is_compound);
        sort_stack(st, num_nearest, st.num_mv_found, is_compound);

        if st.num_mv_found < 2 {
            self.extra_search(is_compound, st);
        }
        self.context_and_clamping(is_compound, num_new, close_matches, total_matches, st);
    }

    /// `scan_row( deltaRow, isCompound )` (section 7.10.2.2).
    fn scan_row(&self, mut delta_row: isize, is_compound: usize, st: &mut Stack) {
        let bw = bw4(self.mi_size);
        let end4 = bw.min(self.mi_cols - self.mi_col).min(16);
        let mut delta_col: isize = 0;
        let use_step16 = bw >= 16;
        if delta_row.abs() > 1 {
            delta_row += (self.mi_row & 1) as isize;
            delta_col = 1 - (self.mi_col & 1) as isize;
        }
        let mut i = 0;
        while i < end4 {
            let mv_row = self.mi_row as isize + delta_row;
            let mv_col = self.mi_col as isize + delta_col + i as isize;
            if !self.is_inside(mv_row, mv_col) {
                break;
            }
            let cand_size = self.mi_sizes[self.mi_idx(mv_row as usize, mv_col as usize)] as usize;
            let mut len = bw.min(bw4(cand_size));
            if delta_row.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            let weight = len * 2;
            self.add_ref_mv_candidate(mv_row as usize, mv_col as usize, is_compound, weight as u16, st);
            i += len;
        }
    }

    /// `scan_col( deltaCol, isCompound )` (section 7.10.2.3).
    fn scan_col(&self, mut delta_col: isize, is_compound: usize, st: &mut Stack) {
        let bh = bh4(self.mi_size);
        let end4 = bh.min(self.mi_rows - self.mi_row).min(16);
        let mut delta_row: isize = 0;
        let use_step16 = bh >= 16;
        if delta_col.abs() > 1 {
            delta_row = 1 - (self.mi_row & 1) as isize;
            delta_col += (self.mi_col & 1) as isize;
        }
        let mut i = 0;
        while i < end4 {
            let mv_row = self.mi_row as isize + delta_row + i as isize;
            let mv_col = self.mi_col as isize + delta_col;
            if !self.is_inside(mv_row, mv_col) {
                break;
            }
            let cand_size = self.mi_sizes[self.mi_idx(mv_row as usize, mv_col as usize)] as usize;
            let mut len = bh.min(bh4(cand_size));
            if delta_col.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            let weight = len * 2;
            self.add_ref_mv_candidate(mv_row as usize, mv_col as usize, is_compound, weight as u16, st);
            i += len;
        }
    }

    /// `scan_point( deltaRow, deltaCol, isCompound )` (section 7.10.2.4).
    fn scan_point(&self, delta_row: isize, delta_col: isize, is_compound: usize, st: &mut Stack) {
        let mv_row = self.mi_row as isize + delta_row;
        let mv_col = self.mi_col as isize + delta_col;
        let weight = 4u16;
        if self.is_inside(mv_row, mv_col) {
            self.add_ref_mv_candidate(mv_row as usize, mv_col as usize, is_compound, weight, st);
        }
    }

    /// `temporal_scan( isCompound )` (section 7.10.2.5).
    fn temporal_scan(&self, is_compound: usize, st: &mut Stack) {
        let bw = bw4(self.mi_size);
        let bh = bh4(self.mi_size);
        let step_w4 = if bw >= 16 { 4 } else { 2 };
        let step_h4 = if bh >= 16 { 4 } else { 2 };
        let mut delta_row = 0;
        while delta_row < bh.min(16) {
            let mut delta_col = 0;
            while delta_col < bw.min(16) {
                self.temporal_sample(delta_row as isize, delta_col as isize, is_compound, st);
                delta_col += step_w4;
            }
            delta_row += step_h4;
        }
        let allow_extension = bh >= bh4(BLOCK_8X8)
            && bh < bh4(BLOCK_64X64)
            && bw >= bw4(BLOCK_8X8)
            && bw < bw4(BLOCK_64X64);
        if allow_extension {
            let pos = [
                (bh as isize, -2isize),
                (bh as isize, bw as isize),
                (bh as isize - 2, bw as isize),
            ];
            for (dr, dc) in pos {
                if self.check_sb_border(dr, dc) {
                    self.temporal_sample(dr, dc, is_compound, st);
                }
            }
        }
    }

    /// `check_sb_border( deltaRow, deltaCol )`.
    fn check_sb_border(&self, delta_row: isize, delta_col: isize) -> bool {
        let row = (self.mi_row & 15) as isize + delta_row;
        let col = (self.mi_col & 15) as isize + delta_col;
        row >= 0 && row < 16 && col >= 0 && col < 16
    }

    /// `add_tpl_ref_mv( deltaRow, deltaCol, isCompound )` (section 7.10.2.6).
    fn temporal_sample(&self, delta_row: isize, delta_col: isize, is_compound: usize, st: &mut Stack) {
        let mv_row = ((self.mi_row as isize + delta_row) as usize) | 1;
        let mv_col = ((self.mi_col as isize + delta_col) as usize) | 1;
        if !self.is_inside(mv_row as isize, mv_col as isize) {
            return;
        }
        let x8 = mv_col >> 1;
        let y8 = mv_row >> 1;
        let Some(field) = &self.motion_field else { return };
        if delta_row == 0 && delta_col == 0 {
            st.zero_mv_context = 1;
        }
        let get = |rf_idx: usize| -> [i16; 2] {
            field[(rf_idx * self.mf_rows + y8) * self.mf_cols + x8]
        };
        if is_compound == 0 {
            let mut cand = get(self.ref_frame[0] as usize);
            if cand[0] == (-1i16 << 15) {
                return;
            }
            self.lower_mv_precision(&mut cand);
            if delta_row == 0 && delta_col == 0 {
                if (cand[0] as i32 - st.global_mvs[0][0] as i32).abs() >= 16
                    || (cand[1] as i32 - st.global_mvs[0][1] as i32).abs() >= 16
                {
                    st.zero_mv_context = 1;
                } else {
                    st.zero_mv_context = 0;
                }
            }
            let mut idx = 0;
            while idx < st.num_mv_found {
                if cand[0] == st.ref_stack_mv[idx][0][0] && cand[1] == st.ref_stack_mv[idx][0][1] {
                    break;
                }
                idx += 1;
            }
            if idx < st.num_mv_found {
                st.weight_stack[idx] += 2;
            } else if st.num_mv_found < MAX_REF_MV_STACK_SIZE {
                st.ref_stack_mv[st.num_mv_found][0] = cand;
                st.weight_stack[st.num_mv_found] = 2;
                st.num_mv_found += 1;
            }
        } else {
            let mut cand0 = get(self.ref_frame[0] as usize);
            if cand0[0] == (-1i16 << 15) {
                return;
            }
            let mut cand1 = get(self.ref_frame[1] as usize);
            if cand1[0] == (-1i16 << 15) {
                return;
            }
            self.lower_mv_precision(&mut cand0);
            self.lower_mv_precision(&mut cand1);
            if delta_row == 0 && delta_col == 0 {
                if (cand0[0] as i32 - st.global_mvs[0][0] as i32).abs() >= 16
                    || (cand0[1] as i32 - st.global_mvs[0][1] as i32).abs() >= 16
                    || (cand1[0] as i32 - st.global_mvs[1][0] as i32).abs() >= 16
                    || (cand1[1] as i32 - st.global_mvs[1][1] as i32).abs() >= 16
                {
                    st.zero_mv_context = 1;
                } else {
                    st.zero_mv_context = 0;
                }
            }
            let mut idx = 0;
            while idx < st.num_mv_found {
                if cand0[0] == st.ref_stack_mv[idx][0][0]
                    && cand0[1] == st.ref_stack_mv[idx][0][1]
                    && cand1[0] == st.ref_stack_mv[idx][1][0]
                    && cand1[1] == st.ref_stack_mv[idx][1][1]
                {
                    break;
                }
                idx += 1;
            }
            if idx < st.num_mv_found {
                st.weight_stack[idx] += 2;
            } else if st.num_mv_found < MAX_REF_MV_STACK_SIZE {
                st.ref_stack_mv[st.num_mv_found][0] = cand0;
                st.ref_stack_mv[st.num_mv_found][1] = cand1;
                st.weight_stack[st.num_mv_found] = 2;
                st.num_mv_found += 1;
            }
        }
    }

    /// `add_ref_mv_candidate( mvRow, mvCol, isCompound, weight )` (7.10.2.7).
    fn add_ref_mv_candidate(&self, mv_row: usize, mv_col: usize, is_compound: usize, weight: u16, st: &mut Stack) {
        let idx0 = self.mi_idx(mv_row, mv_col);
        if self.is_inters[idx0] == 0 {
            return;
        }
        if is_compound == 0 {
            for cand_list in 0..2 {
                if self.ref_frames[idx0][cand_list] == self.ref_frame[0] {
                    self.search_stack(mv_row, mv_col, weight, cand_list, st);
                }
            }
        } else if self.ref_frames[idx0][0] == self.ref_frame[0]
            && self.ref_frames[idx0][1] == self.ref_frame[1]
        {
            self.compound_search_stack(mv_row, mv_col, weight, st);
        }
    }

    /// `search_stack(...)` (section 7.10.2.8).
    fn search_stack(&self, mv_row: usize, mv_col: usize, weight: u16, cand_list: usize, st: &mut Stack) {
        let idx0 = self.mi_idx(mv_row, mv_col);
        let cand_mode = self.y_modes[idx0];
        let cand_size = self.mi_sizes[idx0] as usize;
        let large = block_width(cand_size).min(block_height(cand_size)) >= 8;
        let mut cand_mv = if (cand_mode == GLOBALMV || cand_mode == GLOBAL_GLOBALMV)
            && self.gm_type[self.ref_frame[0] as usize] > AV1_WARP_MODEL_TRANSLATION
            && large
        {
            st.global_mvs[0]
        } else {
            self.mvs[idx0][cand_list]
        };
        self.lower_mv_precision(&mut cand_mv);
        if has_newmv(cand_mode) {
            st.new_mv_count += 1;
        }
        st.found_match = true;
        let mut idx = 0;
        while idx < st.num_mv_found {
            if cand_mv == st.ref_stack_mv[idx][0] {
                break;
            }
            idx += 1;
        }
        if idx < st.num_mv_found {
            st.weight_stack[idx] += weight;
        } else if st.num_mv_found < MAX_REF_MV_STACK_SIZE {
            st.ref_stack_mv[st.num_mv_found][0] = cand_mv;
            st.weight_stack[st.num_mv_found] = weight;
            st.num_mv_found += 1;
        }
    }

    /// `compound_search_stack(...)` (section 7.10.2.9).
    fn compound_search_stack(&self, mv_row: usize, mv_col: usize, weight: u16, st: &mut Stack) {
        let idx0 = self.mi_idx(mv_row, mv_col);
        let mut cand_mvs = self.mvs[idx0];
        let cand_mode = self.y_modes[idx0];
        if cand_mode == GLOBAL_GLOBALMV {
            for ref_list in 0..2 {
                if self.gm_type[self.ref_frame[ref_list] as usize] > AV1_WARP_MODEL_TRANSLATION {
                    cand_mvs[ref_list] = st.global_mvs[ref_list];
                }
            }
        }
        for i in 0..2 {
            let mut m = cand_mvs[i];
            self.lower_mv_precision(&mut m);
            cand_mvs[i] = m;
        }
        st.found_match = true;
        let mut idx = 0;
        while idx < st.num_mv_found {
            if cand_mvs[0] == st.ref_stack_mv[idx][0] && cand_mvs[1] == st.ref_stack_mv[idx][1] {
                break;
            }
            idx += 1;
        }
        if idx < st.num_mv_found {
            st.weight_stack[idx] += weight;
        } else if st.num_mv_found < MAX_REF_MV_STACK_SIZE {
            st.ref_stack_mv[st.num_mv_found] = cand_mvs;
            st.weight_stack[st.num_mv_found] = weight;
            st.num_mv_found += 1;
        }
        if has_newmv(cand_mode) {
            st.new_mv_count += 1;
        }
    }

    /// `extra_search( isCompound )` (section 7.10.2.12).
    fn extra_search(&self, is_compound: usize, st: &mut Stack) {
        for list in 0..2 {
            st.ref_id_count[list] = 0;
            st.ref_diff_count[list] = 0;
        }
        let w4 = bw4(self.mi_size).min(16).min(self.mi_cols - self.mi_col);
        let h4 = bh4(self.mi_size).min(16).min(self.mi_rows - self.mi_row);
        let num4x4 = w4.min(h4);
        for pass in 0..2 {
            let mut idx = 0;
            while idx < num4x4 && st.num_mv_found < 2 {
                let (mv_row, mv_col) = if pass == 0 {
                    (self.mi_row as isize - 1, self.mi_col as isize + idx as isize)
                } else {
                    (self.mi_row as isize + idx as isize, self.mi_col as isize - 1)
                };
                if !self.is_inside(mv_row, mv_col) {
                    break;
                }
                let mv_row = mv_row as usize;
                let mv_col = mv_col as usize;
                self.add_extra_mv_candidate(mv_row, mv_col, is_compound, st);
                let cand_size = self.mi_sizes[self.mi_idx(mv_row, mv_col)] as usize;
                if pass == 0 {
                    idx += bw4(cand_size);
                } else {
                    idx += bh4(cand_size);
                }
            }
        }
        if is_compound != 0 {
            let mut combined = [[[0i16; 2]; 2]; 2];
            for list in 0..2 {
                let mut comp_count = 0;
                for idx in 0..st.ref_id_count[list] {
                    combined[comp_count][list] = st.ref_id_mvs[list][idx];
                    comp_count += 1;
                }
                let mut idx = 0;
                while idx < st.ref_diff_count[list] && comp_count < 2 {
                    combined[comp_count][list] = st.ref_diff_mvs[list][idx];
                    comp_count += 1;
                    idx += 1;
                }
                while comp_count < 2 {
                    combined[comp_count][list] = st.global_mvs[list];
                    comp_count += 1;
                }
            }
            if st.num_mv_found == 1 {
                if combined[0][0] == st.ref_stack_mv[0][0] && combined[0][1] == st.ref_stack_mv[0][1] {
                    st.ref_stack_mv[st.num_mv_found] = combined[1];
                } else {
                    st.ref_stack_mv[st.num_mv_found] = combined[0];
                }
                st.weight_stack[st.num_mv_found] = 2;
                st.num_mv_found += 1;
            } else {
                for idx in 0..2 {
                    st.ref_stack_mv[st.num_mv_found] = combined[idx];
                    st.weight_stack[st.num_mv_found] = 2;
                    st.num_mv_found += 1;
                }
            }
        } else {
            let mut idx = st.num_mv_found;
            while idx < 2 {
                st.ref_stack_mv[idx][0] = st.global_mvs[0];
                idx += 1;
            }
        }
    }

    /// `add_extra_mv_candidate( mvRow, mvCol, isCompound )` (7.10.2.13).
    fn add_extra_mv_candidate(&self, mv_row: usize, mv_col: usize, is_compound: usize, st: &mut Stack) {
        let idx0 = self.mi_idx(mv_row, mv_col);
        if is_compound != 0 {
            for cand_list in 0..2 {
                let cand_ref = self.ref_frames[idx0][cand_list];
                if cand_ref > INTRA_FRAME {
                    for list in 0..2 {
                        let mut cand_mv = self.mvs[idx0][cand_list];
                        if cand_ref == self.ref_frame[list] && st.ref_id_count[list] < 2 {
                            st.ref_id_mvs[list][st.ref_id_count[list]] = cand_mv;
                            st.ref_id_count[list] += 1;
                        } else if st.ref_diff_count[list] < 2 {
                            if self.ref_frame_sign_bias[cand_ref as usize]
                                != self.ref_frame_sign_bias[self.ref_frame[list] as usize]
                            {
                                cand_mv[0] = -cand_mv[0];
                                cand_mv[1] = -cand_mv[1];
                            }
                            st.ref_diff_mvs[list][st.ref_diff_count[list]] = cand_mv;
                            st.ref_diff_count[list] += 1;
                        }
                    }
                }
            }
        } else {
            for cand_list in 0..2 {
                let cand_ref = self.ref_frames[idx0][cand_list];
                if cand_ref > INTRA_FRAME {
                    let mut cand_mv = self.mvs[idx0][cand_list];
                    if self.ref_frame_sign_bias[cand_ref as usize]
                        != self.ref_frame_sign_bias[self.ref_frame[0] as usize]
                    {
                        cand_mv[0] = -cand_mv[0];
                        cand_mv[1] = -cand_mv[1];
                    }
                    let mut idx = 0;
                    while idx < st.num_mv_found {
                        if cand_mv == st.ref_stack_mv[idx][0] {
                            break;
                        }
                        idx += 1;
                    }
                    if idx == st.num_mv_found {
                        st.ref_stack_mv[idx][0] = cand_mv;
                        st.weight_stack[idx] = 2;
                        st.num_mv_found += 1;
                    }
                }
            }
        }
    }

    /// `context_and_clamping( isCompound, numNew )` (section 7.10.2.14).
    fn context_and_clamping(
        &self,
        is_compound: usize,
        num_new: u32,
        close_matches: usize,
        total_matches: u32,
        st: &mut Stack,
    ) {
        let bw = block_width(self.mi_size) as i32;
        let bh = block_height(self.mi_size) as i32;
        let num_lists = if is_compound != 0 { 2 } else { 1 };
        for idx in 0..st.num_mv_found {
            let mut z = 0u8;
            if idx + 1 < st.num_mv_found {
                let w0 = st.weight_stack[idx];
                let w1 = st.weight_stack[idx + 1];
                if w0 >= REF_CAT_LEVEL {
                    if w1 < REF_CAT_LEVEL {
                        z = 1;
                    }
                } else {
                    z = 2;
                }
            }
            st.drl_ctx_stack[idx] = z;
        }
        for list in 0..num_lists {
            for idx in 0..st.num_mv_found {
                let mut m = st.ref_stack_mv[idx][list];
                m[0] = self.clamp_mv_row(m[0] as i32, MV_BORDER + bh as i32 * 8) as i16;
                m[1] = self.clamp_mv_col(m[1] as i32, MV_BORDER + bw as i32 * 8) as i16;
                st.ref_stack_mv[idx][list] = m;
            }
        }
        if close_matches == 0 {
            st.new_mv_context = num_new.min(1) as usize;
            st.ref_mv_context = total_matches as usize;
        } else if close_matches == 1 {
            st.new_mv_context = 3 - num_new.min(1) as usize;
            st.ref_mv_context = 2 + total_matches as usize;
        } else {
            st.new_mv_context = 5 - num_new.min(1) as usize;
            st.ref_mv_context = 5;
        }
    }

    /// `clamp_mv_row( mvec, border )`.
    fn clamp_mv_row(&self, mvec: i32, border: i32) -> i32 {
        let bh = bh4(self.mi_size) as i32;
        let mb_to_top = -((self.mi_row as i32 * MI_SIZE as i32) * 8);
        let mb_to_bottom = ((self.mi_rows as i32 - bh - self.mi_row as i32) * MI_SIZE as i32) * 8;
        mvec.clamp(mb_to_top - border, mb_to_bottom + border)
    }

    /// `clamp_mv_col( mvec, border )`.
    fn clamp_mv_col(&self, mvec: i32, border: i32) -> i32 {
        let bw = bw4(self.mi_size) as i32;
        let mb_to_left = -((self.mi_col as i32 * MI_SIZE as i32) * 8);
        let mb_to_right = ((self.mi_cols as i32 - bw - self.mi_col as i32) * MI_SIZE as i32) * 8;
        mvec.clamp(mb_to_left - border, mb_to_right + border)
    }
}

/// `has_newmv( mode )`.
#[inline]
fn has_newmv(mode: u8) -> bool {
    mode == NEWMV
        || mode == NEW_NEWMV
        || mode == NEAR_NEWMV
        || mode == NEW_NEARMV
        || mode == NEAREST_NEWMV
        || mode == NEW_NEARESTMV
}

/// `has_nearmv( )`.
#[inline]
fn has_nearmv(mode: u8) -> bool {
    mode == NEARMV || mode == NEAR_NEARMV || mode == NEAR_NEWMV || mode == NEW_NEARMV
}

/// `sorting process` (section 7.10.2.11).
fn sort_stack(st: &mut Stack, start: usize, end: usize, _is_compound: usize) {
    let mut end = end;
    let start = start;
    while end > start {
        let mut new_end = start;
        for idx in start + 1..end {
            if st.weight_stack[idx - 1] < st.weight_stack[idx] {
                st.weight_stack.swap(idx - 1, idx);
                st.ref_stack_mv.swap(idx - 1, idx);
                new_end = idx;
            }
        }
        end = new_end;
    }
}

impl<'a> FrameDecode<'a> {
    /// `assign_mv( isCompound )` (section 5.11.32).
    fn assign_mv(&mut self, sd: &mut SymbolDecoder, is_compound: usize, st: &Stack) -> Result<(), i32> {
        for i in 0..1 + is_compound {
            let comp_mode = if self.use_intrabc != 0 {
                NEWMV
            } else {
                get_mode(self.y_mode_inter, i)
            };
            if self.use_intrabc != 0 {
                let mut pred = st.ref_stack_mv[0][0];
                if pred[0] == 0 && pred[1] == 0 {
                    pred = st.ref_stack_mv[1][0];
                }
                if pred[0] == 0 && pred[1] == 0 {
                    let sb4 = bh4(if self.use_128x128_sb { BLOCK_128X128 } else { BLOCK_64X64 });
                    if self.mi_row < sb4 {
                        pred[0] = 0;
                        pred[1] = -(((sb4 * MI_SIZE + 256) * 8) as i16);
                    } else {
                        pred = [(-((sb4 * MI_SIZE * 8) as i16)), 0];
                    }
                }
                self.pred_mv[0] = pred;
            } else if comp_mode == GLOBALMV {
                self.pred_mv[i] = st.global_mvs[i];
            } else {
                let pos = if comp_mode == NEARESTMV { 0 } else { self.ref_mv_idx as usize };
                let pos = if comp_mode == NEWMV && st.num_mv_found <= 1 { 0 } else { pos };
                self.pred_mv[i] = st.ref_stack_mv[pos][i];
            }
            if comp_mode == NEWMV {
                self.read_mv(sd, i)?;
            } else {
                self.block_mvs[i] = self.pred_mv[i];
            }
        }
        Ok(())
    }

    /// `read_mv( ref )` (section 5.11.33).
    fn read_mv(&mut self, sd: &mut SymbolDecoder, r: usize) -> Result<(), i32> {
        let mv_ctx = if self.use_intrabc != 0 { MV_INTRABC_CONTEXT } else { 0 };
        let _ = mv_ctx;
        let mut diff = [0i16; 2];
        let mv_joint = read_sym(sd, &mut self.cdfs.mv_joint);
        const MV_JOINT_HZVNZ: usize = 2;
        const MV_JOINT_HNZVNZ: usize = 3;
        const MV_JOINT_HNZVZ: usize = 1;
        if mv_joint == MV_JOINT_HZVNZ || mv_joint == MV_JOINT_HNZVNZ {
            diff[0] = self.read_mv_component(sd, 0)?;
        }
        if mv_joint == MV_JOINT_HNZVZ || mv_joint == MV_JOINT_HNZVNZ {
            diff[1] = self.read_mv_component(sd, 1)?;
        }
        self.block_mvs[r][0] = self.pred_mv[r][0] + diff[0];
        self.block_mvs[r][1] = self.pred_mv[r][1] + diff[1];
        Ok(())
    }

    /// `read_mv_component( comp )` (section 5.11.34).
    fn read_mv_component(&mut self, sd: &mut SymbolDecoder, comp: usize) -> Result<i16, i32> {
        let mv_ctx = 0usize;
        let mut mag: i32;
        let mv_sign = read_sym(sd, &mut self.cdfs.mv_sign);
        let mv_class = read_sym(sd, &mut self.cdfs.mv_class[mv_ctx]);
        let mv_class0 = 0usize;
        if mv_class == mv_class0 {
            let mv_class0_bit = read_sym(sd, &mut self.cdfs.mv_class0_bit);
            let mv_class0_fr = if self.force_integer_mv {
                3
            } else {
                read_sym(sd, &mut self.cdfs.mv_class0_fr[mv_ctx][mv_class0_bit])
            };
            let mv_class0_hp = if self.fh.allow_high_precision_mv != 0 {
                read_sym(sd, &mut self.cdfs.mv_class0_hp)
            } else {
                1
            };
            mag = (((mv_class0_bit << 3) | (mv_class0_fr << 1) | mv_class0_hp) + 1) as i32;
        } else {
            let mut d = 0usize;
            for i in 0..mv_class {
                let mv_bit = read_sym(sd, &mut self.cdfs.mv_bit[i]);
                d |= mv_bit << i;
            }
            mag = (CLASS0_SIZE << (mv_class + 2)) as i32;
            let mv_fr = if self.force_integer_mv {
                3
            } else {
                read_sym(sd, &mut self.cdfs.mv_fr[mv_ctx])
            };
            let mv_hp = if self.fh.allow_high_precision_mv != 0 {
                read_sym(sd, &mut self.cdfs.mv_hp)
            } else {
                1
            };
            mag += ((d << 3) | (mv_fr << 1) | mv_hp) as i32 + 1;
        }
        let _ = comp;
        Ok(if mv_sign != 0 { -mag } else { mag } as i16)
    }

    /// `read_motion_mode( isCompound )` (section 5.11.35).
    fn read_motion_mode(&mut self, sd: &mut SymbolDecoder, is_compound: usize) {
        if self.skip_mode != 0 {
            self.motion_mode = SIMPLE;
            return;
        }
        if self.fh.is_motion_mode_switchable == 0 {
            self.motion_mode = SIMPLE;
            return;
        }
        if block_width(self.mi_size).min(block_height(self.mi_size)) < 8 {
            self.motion_mode = SIMPLE;
            return;
        }
        if !self.force_integer_mv
            && (self.y_mode_inter == GLOBALMV || self.y_mode_inter == GLOBAL_GLOBALMV)
            && self.gm_type[self.ref_frame[0] as usize] > AV1_WARP_MODEL_TRANSLATION
        {
            self.motion_mode = SIMPLE;
            return;
        }
        if is_compound != 0 || self.ref_frame[1] == INTRA_FRAME || !self.has_overlappable_candidates() {
            self.motion_mode = SIMPLE;
            return;
        }
        let (num_samples, _cand_list) = self.find_warp_samples();
        if self.force_integer_mv || num_samples == 0 || self.fh.allow_warped_motion == 0 || self.is_scaled(self.ref_frame[0]) {
            let use_obmc = read_sym(sd, &mut self.cdfs.use_obmc[self.mi_size]);
            self.motion_mode = if use_obmc != 0 { OBMC } else { SIMPLE };
        } else {
            self.motion_mode = read_sym(sd, &mut self.cdfs.motion_mode[self.mi_size]) as u8;
        }
    }

    /// `is_scaled( refFrame )` (section 5.11.35).
    fn is_scaled(&self, ref_frame: i8) -> bool {
        let ref_idx = self.fh.ref_frame_idx[(ref_frame as usize) - AV1_REF_FRAME_LAST] as usize;
        let Some(r) = &self.refs[ref_idx].frame else { return false };
        let frame_width = self.frame_width as i64;
        let frame_height = self.frame_height as i64;
        let x_scale = (((r.upscaled_width as i64) << REF_SCALE_SHIFT) + frame_width / 2) / frame_width;
        let y_scale = (((r.height as i64) << REF_SCALE_SHIFT) + frame_height / 2) / frame_height;
        let no_scale = 1i64 << REF_SCALE_SHIFT;
        x_scale != no_scale || y_scale != no_scale
    }

    /// `has_overlappable_candidates( )` (section 7.10.3).
    fn has_overlappable_candidates(&self) -> bool {
        if self.avail_u {
            let w4 = bw4(self.mi_size);
            let mut x4 = self.mi_col;
            while x4 < (self.mi_cols).min(self.mi_col + w4) {
                if self.ref_frames[self.mi_idx(self.mi_row - 1, x4 | 1)][0] > INTRA_FRAME {
                    return true;
                }
                x4 += 2;
            }
        }
        if self.avail_l {
            let h4 = bh4(self.mi_size);
            let mut y4 = self.mi_row;
            while y4 < (self.mi_rows).min(self.mi_row + h4) {
                if self.ref_frames[self.mi_idx(y4 | 1, self.mi_col - 1)][0] > INTRA_FRAME {
                    return true;
                }
                y4 += 2;
            }
        }
        false
    }

    /// `find_warp_samples( )` (section 7.10.4).
    fn find_warp_samples(&self) -> (usize, [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX]) {
        let mut w = WarpSamples { num_samples: 0, num_samples_scanned: 0, cand_list: [[0i32; 4]; LEAST_SQUARES_SAMPLES_MAX] };
        let w4 = bw4(self.mi_size);
        let h4 = bh4(self.mi_size);
        let mut do_top_left = true;
        let mut do_top_right = true;
        if self.avail_u {
            let src_size = self.mi_sizes[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize;
            let src_w = bw4(src_size);
            if w4 <= src_w {
                let col_offset = -((self.mi_col & (src_w - 1)) as isize);
                if col_offset < 0 {
                    do_top_left = false;
                }
                if col_offset + src_w as isize > w4 as isize {
                    do_top_right = false;
                }
                self.add_warp_sample(-1, 0, &mut w);
            } else {
                let mut i = 0;
                let mut mi_step;
                while i < w4.min(self.mi_cols - self.mi_col) {
                    let src_size = self.mi_sizes[self.mi_idx(self.mi_row - 1, self.mi_col + i)] as usize;
                    let src_w = bw4(src_size);
                    mi_step = w4.min(src_w);
                    self.add_warp_sample(-1, i as isize, &mut w);
                    i += mi_step;
                }
            }
        }
        if self.avail_l {
            let src_size = self.mi_sizes[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize;
            let src_h = bh4(src_size);
            if h4 <= src_h {
                let row_offset = -((self.mi_row & (src_h - 1)) as isize);
                if row_offset < 0 {
                    do_top_left = false;
                }
                self.add_warp_sample(0, -1, &mut w);
            } else {
                let mut i = 0;
                let mut mi_step;
                while i < h4.min(self.mi_rows - self.mi_row) {
                    let src_size = self.mi_sizes[self.mi_idx(self.mi_row + i, self.mi_col - 1)] as usize;
                    let src_h = bh4(src_size);
                    mi_step = h4.min(src_h);
                    self.add_warp_sample(i as isize, -1, &mut w);
                    i += mi_step;
                }
            }
        }
        if do_top_left {
            self.add_warp_sample(-1, -1, &mut w);
        }
        if do_top_right && w4.max(h4) <= 16 {
            self.add_warp_sample(-1, w4 as isize, &mut w);
        }
        if w.num_samples == 0 && w.num_samples_scanned > 0 {
            w.num_samples = 1;
        }
        (w.num_samples, w.cand_list)
    }

    /// `add_sample( deltaRow, deltaCol )` (section 7.10.4.2).
    fn add_warp_sample(&self, delta_row: isize, delta_col: isize, w: &mut WarpSamples) {
        if w.num_samples_scanned >= LEAST_SQUARES_SAMPLES_MAX {
            return;
        }
        let mv_row = self.mi_row as isize + delta_row;
        let mv_col = self.mi_col as isize + delta_col;
        if !self.is_inside(mv_row, mv_col) {
            return;
        }
        let idx0 = self.mi_idx(mv_row as usize, mv_col as usize);
        if self.ref_frames[idx0][0] != self.ref_frame[0] {
            return;
        }
        if self.ref_frames[idx0][1] != NONE_FRAME {
            return;
        }
        let cand_sz = self.mi_sizes[idx0] as usize;
        let cand_w4 = bw4(cand_sz);
        let cand_h4 = bh4(cand_sz);
        let cand_row = (mv_row as usize) & !(cand_h4 - 1);
        let cand_col = (mv_col as usize) & !(cand_w4 - 1);
        let mid_y = (cand_row * 4 + cand_h4 * 2 - 1) as i32;
        let mid_x = (cand_col * 4 + cand_w4 * 2 - 1) as i32;
        let threshold = (block_width(self.mi_size).max(block_height(self.mi_size)) as i32).clamp(16, 112);
        let cidx = self.mi_idx(cand_row, cand_col);
        let mv_diff_row = (self.mvs[cidx][0][0] as i32 - self.block_mvs[0][0] as i32).abs();
        let mv_diff_col = (self.mvs[cidx][0][1] as i32 - self.block_mvs[0][1] as i32).abs();
        let valid = mv_diff_row + mv_diff_col <= threshold;
        let cand = [
            mid_y * 8,
            mid_x * 8,
            mid_y * 8 + self.mvs[cidx][0][0] as i32,
            mid_x * 8 + self.mvs[cidx][0][1] as i32,
        ];
        w.num_samples_scanned += 1;
        if !valid && w.num_samples_scanned > 1 {
            return;
        }
        w.cand_list[w.num_samples] = cand;
        if valid {
            w.num_samples += 1;
        }
    }

    /// `read_interintra_mode( isCompound )` (section 5.11.36).
    fn read_interintra_mode(&mut self, sd: &mut SymbolDecoder, is_compound: usize) {
        self.interintra_type = 0;
        if self.skip_mode == 0
            && self.seq.enable_interintra_compound != 0
            && is_compound == 0
            && self.mi_size >= BLOCK_8X8
            && self.mi_size <= BLOCK_32X32
        {
            let ctx = SIZE_GROUP[self.mi_size] as usize - 1;
            let interintra = read_sym(sd, &mut self.cdfs.inter_intra[ctx]);
            if interintra != 0 {
                self.interintra_mode = read_sym(sd, &mut self.cdfs.inter_intra_mode[ctx]) as u8;
                self.ref_frame[1] = INTRA_FRAME;
                self.angle_delta_y = 0;
                self.angle_delta_uv = 0;
                self.use_filter_intra = 0;
                let wedge_interintra = read_sym(sd, &mut self.cdfs.wedge_inter_intra[self.mi_size]);
                if wedge_interintra != 0 {
                    self.wedge_index = read_sym(sd, &mut self.cdfs.wedge_index[self.mi_size]) as u8;
                    self.wedge_sign = 0;
                }
                self.interintra_type = 1 + wedge_interintra as u8;
            }
        }
    }

    /// `read_compound_type( isCompound )` (section 5.11.37).
    fn read_compound_type(&mut self, sd: &mut SymbolDecoder, is_compound: usize) {
        self.comp_group_idx = 0;
        self.compound_idx = 1;
        if self.skip_mode != 0 {
            self.compound_type = COMPOUND_AVERAGE;
            return;
        }
        if is_compound != 0 {
            let n = WEDGE_BITS[self.mi_size];
            if self.seq.enable_masked_compound != 0 {
                self.comp_group_idx = read_sym(sd, &mut self.cdfs.comp_group_idx[self.comp_group_idx_ctx()]) as u8;
            }
            if self.comp_group_idx == 0 {
                if self.seq.enable_jnt_comp != 0 {
                    self.compound_idx = read_sym(sd, &mut self.cdfs.compound_idx[self.compound_idx_ctx()]) as u8;
                    self.compound_type = if self.compound_idx != 0 { COMPOUND_AVERAGE } else { COMPOUND_DISTWTD };
                } else {
                    self.compound_type = COMPOUND_AVERAGE;
                }
            } else if n == 0 {
                self.compound_type = COMPOUND_DIFFWTD;
            } else {
                self.compound_type = read_sym(sd, &mut self.cdfs.compound_type[self.mi_size]) as u8;
            }
            if self.compound_type == COMPOUND_WEDGE {
                self.wedge_index = read_sym(sd, &mut self.cdfs.wedge_index[self.mi_size]) as u8;
                self.wedge_sign = sd.read_literal(1) as u8;
            } else if self.compound_type == COMPOUND_DIFFWTD {
                self.mask_type = sd.read_literal(1) as u8;
            }
        } else if self.interintra_type != 0 {
            self.compound_type = if self.interintra_type == 2 { COMPOUND_WEDGE } else { COMPOUND_INTRA };
        } else {
            self.compound_type = COMPOUND_AVERAGE;
        }
    }

    /// `comp_group_idx` context (section 8.3.2).
    fn comp_group_idx_ctx(&self) -> usize {
        let above_single = if self.avail_u {
            self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)][1] <= INTRA_FRAME
        } else {
            true
        };
        let left_single = if self.avail_l {
            self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)][1] <= INTRA_FRAME
        } else {
            true
        };
        let mut ctx = 0usize;
        if self.avail_u {
            if !above_single {
                ctx += self.comp_group_idxs[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize;
            } else if self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)][0] == ALTREF_FRAME {
                ctx += 3;
            }
        }
        if self.avail_l {
            if !left_single {
                ctx += self.comp_group_idxs[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize;
            } else if self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)][0] == ALTREF_FRAME {
                ctx += 3;
            }
        }
        ctx.min(5)
    }

    /// `compound_idx` context (section 8.3.2).
    fn compound_idx_ctx(&self) -> usize {
        let fwd = get_relative_dist(
            self.seq,
            self.order_hints[self.ref_frame[0] as usize] as u32,
            self.fh.order_hint as u32,
        )
        .abs();
        let bck = get_relative_dist(
            self.seq,
            self.order_hints[self.ref_frame[1] as usize] as u32,
            self.fh.order_hint as u32,
        )
        .abs();
        let mut ctx = if fwd == bck { 3 } else { 0 };
        let above_single = if self.avail_u {
            self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)][1] <= INTRA_FRAME
        } else {
            true
        };
        let left_single = if self.avail_l {
            self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)][1] <= INTRA_FRAME
        } else {
            true
        };
        if self.avail_u {
            if !above_single {
                ctx += self.compound_idxs[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize;
            } else if self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)][0] == ALTREF_FRAME {
                ctx += 1;
            }
        }
        if self.avail_l {
            if !left_single {
                ctx += self.compound_idxs[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize;
            } else if self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)][0] == ALTREF_FRAME {
                ctx += 1;
            }
        }
        ctx
    }

    /// `needs_interp_filter( )` (section 5.11.30).
    fn needs_interp_filter(&self, _dir: usize) -> bool {
        let large = block_width(self.mi_size).min(block_height(self.mi_size)) >= 8;
        if self.skip_mode != 0 || self.motion_mode == LOCALWARP {
            false
        } else if large && self.y_mode_inter == GLOBALMV {
            self.gm_type[self.ref_frame[0] as usize] == AV1_WARP_MODEL_TRANSLATION
        } else if large && self.y_mode_inter == GLOBAL_GLOBALMV {
            self.gm_type[self.ref_frame[0] as usize] == AV1_WARP_MODEL_TRANSLATION
                || self.gm_type[self.ref_frame[1] as usize] == AV1_WARP_MODEL_TRANSLATION
        } else {
            true
        }
    }

    /// `interp_filter` context (section 8.3.2).
    fn interp_filter_ctx(&self, dir: usize, left_ref: [i8; 2], above_ref: [i8; 2]) -> usize {
        let mut ctx = ((dir & 1) * 2 + usize::from(self.ref_frame[1] > INTRA_FRAME)) * 4;
        let mut left_type = 3usize;
        let mut above_type = 3usize;
        if self.avail_l {
            let rf = self.ref_frames[self.mi_idx(self.mi_row, self.mi_col - 1)];
            if rf[0] == self.ref_frame[0] || rf[1] == self.ref_frame[0] {
                left_type = self.interp_filters[self.mi_idx(self.mi_row, self.mi_col - 1)][dir] as usize;
            }
        }
        if self.avail_u {
            let rf = self.ref_frames[self.mi_idx(self.mi_row - 1, self.mi_col)];
            if rf[0] == self.ref_frame[0] || rf[1] == self.ref_frame[0] {
                above_type = self.interp_filters[self.mi_idx(self.mi_row - 1, self.mi_col)][dir] as usize;
            }
        }
        let _ = (left_ref, above_ref);
        if left_type == above_type {
            ctx += left_type;
        } else if left_type == 3 {
            ctx += above_type;
        } else if above_type == 3 {
            ctx += left_type;
        } else {
            ctx += 3;
        }
        ctx
    }
}

/// Warp sample collection state.
struct WarpSamples {
    num_samples: usize,
    num_samples_scanned: usize,
    cand_list: [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX],
}

/// `get_mode( refList )` (section 5.11.38).
fn get_mode(mode: u8, ref_list: usize) -> u8 {
    if ref_list == 0 {
        if mode < NEAREST_NEARESTMV {
            mode
        } else if mode == NEW_NEWMV || mode == NEW_NEARESTMV || mode == NEW_NEARMV {
            NEWMV
        } else if mode == NEAREST_NEARESTMV || mode == NEAREST_NEWMV {
            NEARESTMV
        } else if mode == NEAR_NEARMV || mode == NEAR_NEWMV {
            NEARMV
        } else {
            GLOBALMV
        }
    } else if mode == NEW_NEWMV || mode == NEAREST_NEWMV || mode == NEAR_NEWMV {
        NEWMV
    } else if mode == NEAREST_NEARESTMV || mode == NEW_NEARESTMV {
        NEARESTMV
    } else if mode == NEAR_NEARMV || mode == NEW_NEARMV {
        NEARMV
    } else {
        GLOBALMV
    }
}

// ============================================================================
// Remaining specification constants (section 3 / constants table)
// ============================================================================

pub const MI_SIZE_LOG2: usize = 2;
pub const BLOCK_SIZE_GROUPS: usize = 4;
pub const COMPOUND_MODES: usize = 8;
pub const COMPOUND_MODE_CONTEXTS: usize = 8;
pub const COMP_NEWMV_CTXS: usize = 5;
pub const MV_CONTEXTS: usize = 2;
pub const MV_INTRABC_CONTEXT: usize = 1;
pub const MV_JOINTS: usize = 4;
pub const MV_JOINT_ZERO: usize = 0;
pub const MV_JOINT_HNZVZ: usize = 1;
pub const MV_JOINT_HZVNZ: usize = 2;
pub const MV_JOINT_HNZVNZ: usize = 3;
pub const MV_CLASSES: usize = 11;
pub const MV_CLASS_0: usize = 0;
pub const CLASS0_SIZE: usize = 2;
pub const MV_OFFSET_BITS: usize = 10;
pub const MV_BORDER: i32 = 128;
pub const REFMVS_LIMIT: i32 = 4095;
pub const REF_SCALE_SHIFT: i32 = 14;
pub const SUBPEL_BITS: usize = 4;
pub const SUBPEL_MASK: usize = 15;
pub const SCALE_SUBPEL_BITS: usize = 10;
pub const MAX_FRAME_DISTANCE: i32 = 31;
pub const MAX_OFFSET_WIDTH: i32 = 8;
pub const MAX_OFFSET_HEIGHT: i32 = 0;
pub const REF_CAT_LEVEL: u16 = 640;
pub const MAX_REF_MV_STACK_SIZE: usize = 8;
pub const MFMV_STACK_SIZE: usize = 3;
pub const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
pub const LS_MV_MAX: i32 = 256;
pub const COMPOUND_INTRA: u8 = 4;
pub const PALETTE_COLORS: usize = 8;
pub const PALETTE_NUM_NEIGHBORS: usize = 3;
pub const PALETTE_MAX_COLOR_CONTEXT_HASH: usize = 8;

/// `Round2Signed( x, n )`: round-half-away-from-zero on the magnitude.
pub fn round2_signed(x: i64, n: u32) -> i64 {
    if n == 0 {
        return x;
    }
    if x < 0 {
        -(((-x) + (1 << (n - 1))) >> n)
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

/// `Round2( x, n )` on integers.
#[inline]
pub fn round2(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}


// ============================================================================
// Transform size selection (sections 5.11.9 - 5.11.11)
// ============================================================================

/// `get_plane_residual_size( subsize, plane )` (section 5.11.10).
#[inline]
fn get_plane_residual_size(subsize: usize, plane: usize) -> usize {
    let (sx, sy) = if plane > 0 { (1, 1) } else { (0, 0) };
    // SUBSAMPLED_SIZE is indexed [bsize][subx][suby].
    SUBSAMPLED_SIZE[subsize][sx][sy] as usize
}

impl<'a> FrameDecode<'a> {
    /// `get_tx_size( plane, txSz )` (section 5.11.10).
    fn get_tx_size(&self, plane: usize, tx_sz: usize) -> usize {
        if plane == 0 {
            return tx_sz;
        }
        let uv_tx = MAX_TX_SIZE_RECT[get_plane_residual_size(self.mi_size, plane)] as usize;
        if tx_width(uv_tx) == 64 || tx_height(uv_tx) == 64 {
            if tx_width(uv_tx) == 16 {
                return TX_16X32;
            }
            if tx_height(uv_tx) == 16 {
                return TX_32X16;
            }
            return TX_32X32;
        }
        uv_tx
    }

    /// `read_tx_size( allowSelect )` (section 5.11.9).
    fn read_tx_size(&mut self, sd: &mut SymbolDecoder, allow_select: bool) {
        if self.lossless_block {
            self.tx_size = TX_4X4;
            return;
        }
        let max_rect_tx = MAX_TX_SIZE_RECT[self.mi_size] as usize;
        let max_tx_depth = MAX_TX_DEPTH_TABLE[self.mi_size] as usize;
        self.tx_size = max_rect_tx;
        if self.mi_size > BLOCK_4X4 && allow_select && self.fh.tx_mode == AV1_TX_MODE_SELECT {
            let max_tx_w = tx_width(max_rect_tx);
            let max_tx_h = tx_height(max_rect_tx);
            let above_w = if self.avail_u {
                if self.is_inters[self.mi_idx(self.mi_row - 1, self.mi_col)] != 0 {
                    block_width(self.mi_sizes[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize)
                } else {
                    self.get_above_tx_width(self.mi_row, self.mi_col)
                }
            } else {
                0
            };
            let left_h = if self.avail_l {
                if self.is_inters[self.mi_idx(self.mi_row, self.mi_col - 1)] != 0 {
                    block_height(self.mi_sizes[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize)
                } else {
                    self.get_left_tx_height(self.mi_row, self.mi_col)
                }
            } else {
                0
            };
            let ctx = usize::from(above_w >= max_tx_w) + usize::from(left_h >= max_tx_h);
            let cdf: &mut [u16] = match max_tx_depth {
                4 => &mut self.cdfs.tx_64x64[ctx],
                3 => &mut self.cdfs.tx_32x32[ctx],
                2 => &mut self.cdfs.tx_16x16[ctx],
                _ => &mut self.cdfs.tx_8x8[ctx],
            };
            let tx_depth = sd.read_symbol(cdf);
            for _ in 0..tx_depth {
                self.tx_size = SPLIT_TX_SIZE[self.tx_size] as usize;
            }
        }
    }

    /// `read_block_tx_size( )` (section 5.11.10).
    fn read_block_tx_size(&mut self, sd: &mut SymbolDecoder) {
        let bw = bw4(self.mi_size);
        let bh = bh4(self.mi_size);
        if self.fh.tx_mode == AV1_TX_MODE_SELECT
            && self.mi_size > BLOCK_4X4
            && self.is_inter != 0
            && self.skip == 0
            && !self.lossless_block
        {
            let max_tx = MAX_TX_SIZE_RECT[self.mi_size] as usize;
            let tx_w4 = tx_width(max_tx) / MI_SIZE;
            let tx_h4 = tx_height(max_tx) / MI_SIZE;
            let mut row = self.mi_row;
            while row < self.mi_row + bh {
                let mut col = self.mi_col;
                while col < self.mi_col + bw {
                    self.read_var_tx_size(sd, row, col, max_tx, 0);
                    col += tx_w4;
                }
                row += tx_h4;
            }
        } else {
            self.read_tx_size(sd, !(self.skip != 0) || self.is_inter == 0);
            for row in self.mi_row..self.mi_row + bh {
                for col in self.mi_col..self.mi_col + bw {
                    let idx = self.mi_idx(row, col);
                    self.inter_tx_sizes[idx] = self.tx_size as u8;
                }
            }
        }
    }

    /// `read_var_tx_size( row, col, txSz, depth )` (section 5.11.11).
    fn read_var_tx_size(&mut self, sd: &mut SymbolDecoder, row: usize, col: usize, tx_sz: usize, depth: usize) {
        if row >= self.mi_rows || col >= self.mi_cols {
            return;
        }
        let txfm_split;
        if tx_sz == TX_4X4 || depth == MAX_VARTX_DEPTH {
            txfm_split = 0;
        } else {
            let above = self.get_above_tx_width(row, col) < tx_width(tx_sz);
            let left = self.get_left_tx_height(row, col) < tx_height(tx_sz);
            let size = 64.min(block_width(self.mi_size).max(block_height(self.mi_size)));
            let max_tx_sz = find_tx_size(size, size);
            let tx_sz_sqr_up = TX_SIZE_SQR_UP[tx_sz] as usize;
            let ctx = usize::from(tx_sz_sqr_up != max_tx_sz) * 3
                + (TX_SIZES - 1 - max_tx_sz) * 6
                + usize::from(above)
                + usize::from(left);
            txfm_split = sd.read_symbol(&mut self.cdfs.txfm_split[ctx]);
        }
        let w4 = tx_width(tx_sz) / MI_SIZE;
        let h4 = tx_height(tx_sz) / MI_SIZE;
        if txfm_split != 0 {
            let sub_tx = SPLIT_TX_SIZE[tx_sz] as usize;
            let step_w = tx_width(sub_tx) / MI_SIZE;
            let step_h = tx_height(sub_tx) / MI_SIZE;
            let mut i = 0;
            while i < h4 {
                let mut j = 0;
                while j < w4 {
                    self.read_var_tx_size(sd, row + i, col + j, sub_tx, depth + 1);
                    j += step_w;
                }
                i += step_h;
            }
        } else {
            for i in 0..h4 {
                for j in 0..w4 {
                    let idx = self.mi_idx(row + i, col + j);
                    self.inter_tx_sizes[idx] = tx_sz as u8;
                }
            }
            self.tx_size = tx_sz;
        }
    }

    /// `get_above_tx_width( row, col )` (section 8.3.2).
    fn get_above_tx_width(&self, row: usize, col: usize) -> usize {
        if row == self.mi_row {
            if !self.avail_u {
                return 64;
            } else if self.skips[self.mi_idx(row - 1, col)] != 0
                && self.is_inters[self.mi_idx(row - 1, col)] != 0
            {
                return block_width(self.mi_sizes[self.mi_idx(row - 1, col)] as usize);
            }
        }
        tx_width(self.inter_tx_sizes[self.mi_idx(row - 1, col)] as usize)
    }

    /// `get_left_tx_height( row, col )`.
    fn get_left_tx_height(&self, row: usize, col: usize) -> usize {
        if col == self.mi_col {
            if !self.avail_l {
                return 64;
            } else if self.skips[self.mi_idx(row, col - 1)] != 0
                && self.is_inters[self.mi_idx(row, col - 1)] != 0
            {
                return block_height(self.mi_sizes[self.mi_idx(row, col - 1)] as usize);
            }
        }
        tx_height(self.inter_tx_sizes[self.mi_idx(row, col - 1)] as usize)
    }
}

/// `find_tx_size( w, h )` (section 5.11.10).
fn find_tx_size(w: usize, h: usize) -> usize {
    for tx in 0..TX_SIZES_ALL {
        if tx_width(tx) == w && tx_height(tx) == h {
            return tx;
        }
    }
    TX_64X64
}

// ============================================================================
// Palette mode info and tokens (sections 5.11.47 - 5.11.50)
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// `palette_mode_info( )` (section 5.11.47).
    fn palette_mode_info(&mut self, sd: &mut SymbolDecoder) {
        let bsize_ctx = MI_WIDTH_LOG2[self.mi_size] as usize + MI_HEIGHT_LOG2[self.mi_size] as usize - 2;
        let bit_depth = self.bit_depth as u32;
        let max_val = (1i32 << bit_depth) - 1;
        if self.y_mode == DC_PRED {
            let mut pctx = 0usize;
            if self.avail_u && self.palette_sizes[self.mi_idx(self.mi_row - 1, self.mi_col)][0] > 0 {
                pctx += 1;
            }
            if self.avail_l && self.palette_sizes[self.mi_idx(self.mi_row, self.mi_col - 1)][0] > 0 {
                pctx += 1;
            }
            let has_palette_y = read_sym(sd, &mut self.cdfs.palette_y_mode[bsize_ctx][pctx]);
            if has_palette_y != 0 {
                let n_minus_2 = read_sym(sd, &mut self.cdfs.palette_y_size[bsize_ctx]);
                self.palette_size_y = (n_minus_2 + 2) as u8;
                let n = self.palette_size_y as usize;
                let cache = self.get_palette_cache(0);
                let cache_n = cache.len();
                let mut idx = 0usize;
                for i in 0..cache_n {
                    if idx >= n {
                        break;
                    }
                    if sd.read_literal(1) != 0 {
                        self.palette_colors_y[idx] = cache[i] as u16;
                        idx += 1;
                    }
                }
                if idx < n {
                    self.palette_colors_y[idx] = sd.read_literal(bit_depth as i32) as u16;
                    idx += 1;
                }
                let mut palette_bits = 0u32;
                if idx < n {
                    let min_bits = bit_depth - 3;
                    let extra = sd.read_literal(2);
                    palette_bits = min_bits + extra;
                }
                while idx < n {
                    let mut delta = sd.read_literal(palette_bits as i32) as i32;
                    delta += 1;
                    let v = (self.palette_colors_y[idx - 1] as i32 + delta).clamp(0, max_val);
                    self.palette_colors_y[idx] = v as u16;
                    let range = (1i32 << bit_depth) - v - 1;
                    palette_bits = palette_bits.min(ceil_log2(range as u32));
                    idx += 1;
                }
                self.palette_colors_y[..n].sort();
            }
        }
        if self.has_chroma && self.uv_mode == DC_PRED {
            let has_palette_uv = read_sym(sd, &mut self.cdfs.palette_uv_mode[usize::from(self.palette_size_y > 0)]);
            if has_palette_uv != 0 {
                let n_minus_2 = read_sym(sd, &mut self.cdfs.palette_uv_size[bsize_ctx]);
                self.palette_size_uv = (n_minus_2 + 2) as u8;
                let n = self.palette_size_uv as usize;
                let cache = self.get_palette_cache(1);
                let cache_n = cache.len();
                let mut idx = 0usize;
                for i in 0..cache_n {
                    if idx >= n {
                        break;
                    }
                    if sd.read_literal(1) != 0 {
                        self.palette_colors_u[idx] = cache[i] as u16;
                        idx += 1;
                    }
                }
                if idx < n {
                    self.palette_colors_u[idx] = sd.read_literal(bit_depth as i32) as u16;
                    idx += 1;
                }
                let mut palette_bits = 0u32;
                if idx < n {
                    let min_bits = bit_depth - 3;
                    let extra = sd.read_literal(2);
                    palette_bits = min_bits + extra;
                }
                while idx < n {
                    let delta = sd.read_literal(palette_bits as i32) as i32;
                    let v = (self.palette_colors_u[idx - 1] as i32 + delta).clamp(0, max_val);
                    self.palette_colors_u[idx] = v as u16;
                    let range = (1i32 << bit_depth) - v;
                    palette_bits = palette_bits.min(ceil_log2(range as u32));
                    idx += 1;
                }
                self.palette_colors_u[..n].sort();

                // Palette colors V (section 5.11.47).
                let delta_encode_v = sd.read_literal(1);
                if delta_encode_v != 0 {
                    let min_bits = bit_depth - 4;
                    let max_val_v = 1i32 << bit_depth;
                    let extra = sd.read_literal(2);
                    let palette_bits = min_bits + extra;
                    self.palette_colors_v[0] = sd.read_literal(bit_depth as i32) as u16;
                    for i in 1..n {
                        let mut delta = sd.read_literal(palette_bits as i32) as i32;
                        if delta != 0 {
                            let sign = sd.read_literal(1);
                            if sign != 0 {
                                delta = -delta;
                            }
                        }
                        let mut val = self.palette_colors_v[i - 1] as i32 + delta;
                        if val < 0 {
                            val += max_val_v;
                        }
                        if val >= max_val_v {
                            val -= max_val_v;
                        }
                        self.palette_colors_v[i] = val.clamp(0, max_val) as u16;
                    }
                } else {
                    for i in 0..n {
                        self.palette_colors_v[i] = sd.read_literal(bit_depth as i32) as u16;
                    }
                }
            }
        }
    }

    /// `get_palette_cache( plane )` (section 5.11.49).
    fn get_palette_cache(&self, plane: usize) -> Vec<u16> {
        let above_n = if (self.mi_row * MI_SIZE) % 64 != 0 && self.mi_row > 0 {
            self.palette_sizes[self.mi_idx(self.mi_row - 1, self.mi_col)][plane] as usize
        } else {
            0
        };
        let left_n = if self.avail_l {
            self.palette_sizes[self.mi_idx(self.mi_row, self.mi_col - 1)][plane] as usize
        } else {
            0
        };
        let above_colors = if above_n > 0 {
            self.palette_colors[self.mi_idx(self.mi_row - 1, self.mi_col)][plane]
        } else {
            [0u16; 8]
        };
        let left_colors = if left_n > 0 {
            self.palette_colors[self.mi_idx(self.mi_row, self.mi_col - 1)][plane]
        } else {
            [0u16; 8]
        };
        let mut cache = Vec::with_capacity(16);
        let (mut above_idx, mut left_idx) = (0usize, 0usize);
        while above_idx < above_n && left_idx < left_n {
            let above_c = above_colors[above_idx];
            let left_c = left_colors[left_idx];
            if left_c < above_c {
                if cache.last() != Some(&left_c) {
                    cache.push(left_c);
                }
                left_idx += 1;
            } else {
                if cache.last() != Some(&above_c) {
                    cache.push(above_c);
                }
                above_idx += 1;
                if left_c == above_c {
                    left_idx += 1;
                }
            }
        }
        while above_idx < above_n {
            let val = above_colors[above_idx];
            above_idx += 1;
            if cache.last() != Some(&val) {
                cache.push(val);
            }
        }
        while left_idx < left_n {
            let val = left_colors[left_idx];
            left_idx += 1;
            if cache.last() != Some(&val) {
                cache.push(val);
            }
        }
        cache
    }

    /// `get_palette_color_context( colorMap, r, c, n )` (5.11.50).
    fn get_palette_color_context(
        &self,
        color_map: &[u8],
        map_w: usize,
        r: usize,
        c: usize,
        n: usize,
    ) -> (u32, [u8; PALETTE_COLORS]) {
        let mut scores = [0i32; PALETTE_COLORS];
        let mut color_order = [0u8; PALETTE_COLORS];
        for i in 0..PALETTE_COLORS {
            scores[i] = 0;
            color_order[i] = i as u8;
        }
        if c > 0 {
            let neighbor = color_map[r * map_w + c - 1] as usize;
            scores[neighbor] += 2;
        }
        if r > 0 && c > 0 {
            let neighbor = color_map[(r - 1) * map_w + c - 1] as usize;
            scores[neighbor] += 1;
        }
        if r > 0 {
            let neighbor = color_map[(r - 1) * map_w + c] as usize;
            scores[neighbor] += 2;
        }
        for i in 0..PALETTE_NUM_NEIGHBORS {
            let mut max_score = scores[i];
            let mut max_idx = i;
            for j in i + 1..n {
                if scores[j] > max_score {
                    max_score = scores[j];
                    max_idx = j;
                }
            }
            if max_idx != i {
                let max_color_order = color_order[max_idx];
                for k in (i + 1..=max_idx).rev() {
                    scores[k] = scores[k - 1];
                    color_order[k] = color_order[k - 1];
                }
                scores[i] = max_score;
                color_order[i] = max_color_order;
            }
        }
        let mut hash = 0u32;
        for i in 0..PALETTE_NUM_NEIGHBORS {
            hash += (scores[i] as u32) * PALETTE_COLOR_HASH_MULTIPLIERS[i] as u32;
        }
        (hash, color_order)
    }

    /// `palette_tokens( )` (section 5.11.48).
    fn palette_tokens(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        let block_h = block_height(self.mi_size);
        let block_w = block_width(self.mi_size);
        let onscreen_h = block_h.min((self.mi_rows - self.mi_row) * MI_SIZE);
        let onscreen_w = block_w.min((self.mi_cols - self.mi_col) * MI_SIZE);

        if self.palette_size_y != 0 {
            let mut map = vec![0u8; block_h * block_w];
            let map_w = block_w;
            let n = self.palette_size_y as usize;
            let first = sd.read_ns(n as u32) as u8;
            map[0] = first;
            for i in 1..onscreen_h + onscreen_w - 1 {
                let mut j = (i).min(onscreen_w - 1) as isize;
                while j >= 0isize.max(i as isize - onscreen_h as isize + 1) {
                    let r = i - j as usize;
                    let c = j as usize;
                    let (hash, color_order) = self.get_palette_color_context(&map, map_w, r, c, n);
                    let ctx = PALETTE_COLOR_CONTEXT[hash as usize];
                    let cdf: &mut [u16] = match n {
                        2 => &mut self.cdfs.palette_size_2_y_color[ctx as usize],
                        3 => &mut self.cdfs.palette_size_3_y_color[ctx as usize],
                        4 => &mut self.cdfs.palette_size_4_y_color[ctx as usize],
                        5 => &mut self.cdfs.palette_size_5_y_color[ctx as usize],
                        6 => &mut self.cdfs.palette_size_6_y_color[ctx as usize],
                        7 => &mut self.cdfs.palette_size_7_y_color[ctx as usize],
                        _ => &mut self.cdfs.palette_size_8_y_color[ctx as usize],
                    };
                    let idx = sd.read_symbol(cdf);
                    map[r * map_w + c] = color_order[idx];
                    j -= 1;
                }
            }
            for i in 0..onscreen_h {
                for j in onscreen_w..block_w {
                    map[i * map_w + j] = map[i * map_w + onscreen_w - 1];
                }
            }
            for i in onscreen_h..block_h {
                for j in 0..block_w {
                    map[i * map_w + j] = map[(onscreen_h - 1) * map_w + j];
                }
            }
            self.color_map_y = map;
        }

        if self.palette_size_uv != 0 {
            let block_h = block_h >> self.subsampling_y;
            let block_w = block_w >> self.subsampling_x;
            let mut onscreen_h = onscreen_h >> self.subsampling_y;
            let mut onscreen_w = onscreen_w >> self.subsampling_x;
            let mut block_w = block_w;
            let mut block_h = block_h;
            if block_w < 4 {
                block_w += 2;
                onscreen_w += 2;
            }
            if block_h < 4 {
                block_h += 2;
                onscreen_h += 2;
            }
            let mut map = vec![0u8; block_h * block_w];
            let map_w = block_w;
            let n = self.palette_size_uv as usize;
            let first = sd.read_ns(n as u32) as u8;
            map[0] = first;
            for i in 1..onscreen_h + onscreen_w - 1 {
                let mut j = (i).min(onscreen_w - 1) as isize;
                while j >= 0isize.max(i as isize - onscreen_h as isize + 1) {
                    let r = i - j as usize;
                    let c = j as usize;
                    let (hash, color_order) = self.get_palette_color_context(&map, map_w, r, c, n);
                    let ctx = PALETTE_COLOR_CONTEXT[hash as usize];
                    let cdf: &mut [u16] = match n {
                        2 => &mut self.cdfs.palette_size_2_uv_color[ctx as usize],
                        3 => &mut self.cdfs.palette_size_3_uv_color[ctx as usize],
                        4 => &mut self.cdfs.palette_size_4_uv_color[ctx as usize],
                        5 => &mut self.cdfs.palette_size_5_uv_color[ctx as usize],
                        6 => &mut self.cdfs.palette_size_6_uv_color[ctx as usize],
                        7 => &mut self.cdfs.palette_size_7_uv_color[ctx as usize],
                        _ => &mut self.cdfs.palette_size_8_uv_color[ctx as usize],
                    };
                    let idx = sd.read_symbol(cdf);
                    map[r * map_w + c] = color_order[idx];
                    j -= 1;
                }
            }
            for i in 0..onscreen_h {
                for j in onscreen_w..block_w {
                    map[i * map_w + j] = map[i * map_w + onscreen_w - 1];
                }
            }
            for i in onscreen_h..block_h {
                for j in 0..block_w {
                    map[i * map_w + j] = map[(onscreen_h - 1) * map_w + j];
                }
            }
            self.color_map_uv = map;
            self.color_map_uv_w = block_w;
        }
        Ok(())
    }
}

/// `CeilLog2( x )`.
#[inline]
fn ceil_log2(x: u32) -> u32 {
    if x <= 1 {
        0
    } else {
        32 - (x - 1).leading_zeros()
    }
}

// ============================================================================
// Loop restoration syntax (sections 5.11.41 - 5.11.42)
// ============================================================================

/// `count_units_in_frame( unitSize, frameSize )`.
#[inline]
fn count_units_in_frame(unit_size: usize, frame_size: usize) -> usize {
    (1).max((frame_size + (unit_size >> 1)) / unit_size)
}

/// `inverse_recenter( r, v )`.
fn inverse_recenter(r: u32, v: u32) -> u32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

impl<'a> FrameDecode<'a> {
    /// `read_lr( r, c, bSize )` (section 5.11.41).
    fn read_lr(&mut self, sd: &mut SymbolDecoder, r: usize, c: usize, bsize: usize) -> Result<(), i32> {
        if self.fh.allow_intrabc != 0 {
            return Ok(());
        }
        let w = bw4(bsize);
        let h = bh4(bsize);
        let superres_denom = if self.fh.use_superres != 0 {
            self.fh.coded_denom as i32 + AV1_SUPERRES_DENOM_MIN
        } else {
            AV1_SUPERRES_NUM
        };
        for plane in 0..self.num_planes {
            if self.fh.lr_type[plane] == RESTORE_NONE {
                continue;
            }
            let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
            let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
            let unit_size = self.lr_unit_size[usize::from(plane > 0)];
            if unit_size == 0 {
                continue;
            }
            let unit_rows = count_units_in_frame(unit_size, round2_usize(self.frame_height, sub_y));
            let unit_cols = count_units_in_frame(unit_size, round2_usize(self.upscaled_width, sub_x));
            let unit_row_start = (r * (MI_SIZE >> sub_y) + unit_size - 1) / unit_size;
            let unit_row_end =
                unit_rows.min(((r + h) * (MI_SIZE >> sub_y) + unit_size - 1) / unit_size);
            let (numerator, denominator) = if self.fh.use_superres != 0 {
                (
                    (MI_SIZE >> sub_x) as i32 * superres_denom,
                    (unit_size as i32 * AV1_SUPERRES_NUM),
                )
            } else {
                ((MI_SIZE >> sub_x) as i32, unit_size as i32)
            };
            let unit_col_start = ((c as i32 * numerator + denominator - 1) / denominator) as usize;
            let unit_col_end =
                unit_cols.min((((c + w) as i32 * numerator + denominator - 1) / denominator) as usize);
            for unit_row in unit_row_start..unit_row_end {
                for unit_col in unit_col_start..unit_col_end {
                    self.read_lr_unit(sd, plane, unit_row, unit_col)?;
                }
            }
        }
        Ok(())
    }

    /// `read_lr_unit( plane, unitRow, unitCol )` (section 5.11.42).
    fn read_lr_unit(
        &mut self,
        sd: &mut SymbolDecoder,
        plane: usize,
        unit_row: usize,
        unit_col: usize,
    ) -> Result<(), i32> {
        let unit_idx = unit_row * self.lr_unit_cols[plane] + unit_col;
        let restoration_type;
        if self.fh.lr_type[plane] == RESTORE_WIENER {
            let use_wiener = sd.read_symbol(&mut self.cdfs.use_wiener);
            restoration_type = if use_wiener != 0 { RESTORE_WIENER } else { RESTORE_NONE };
        } else if self.fh.lr_type[plane] == RESTORE_SGRPROJ {
            let use_sgrproj = sd.read_symbol(&mut self.cdfs.use_sgrproj);
            restoration_type = if use_sgrproj != 0 { RESTORE_SGRPROJ } else { RESTORE_NONE };
        } else {
            restoration_type = sd.read_symbol(&mut self.cdfs.restoration_type) as u8;
        }
        if unit_idx >= self.lr_type_map[plane].len() {
            return Ok(());
        }
        self.lr_type_map[plane][unit_idx] = restoration_type;
        if restoration_type == RESTORE_WIENER {
            let mut coefs = [0i16; 6];
            for pass in 0..2 {
                let first_coeff = if plane > 0 {
                    coefs[pass * 3] = 0;
                    1
                } else {
                    0
                };
                for j in first_coeff..3 {
                    let min = WIENER_TAPS_MIN[j] as i32;
                    let max = WIENER_TAPS_MAX[j] as i32;
                    let k = WIENER_TAPS_K[j] as u32;
                    let v = decode_signed_subexp_with_ref_bool(
                        sd, min, max + 1, k, self.ref_lr_wiener[pass][j] as i32,
                    );
                    coefs[pass * 3 + j] = v as i16;
                    self.ref_lr_wiener[pass][j] = v as i16;
                }
            }
            self.lr_wiener[plane][unit_idx] = coefs;
        } else if restoration_type == RESTORE_SGRPROJ {
            let lr_sgr_set = sd.read_literal(SGRPROJ_PARAMS_BITS as i32) as u8;
            self.lr_sgr_set[plane][unit_idx] = lr_sgr_set;
            let mut xqd = [0i16; 2];
            for i in 0..2 {
                let radius = SGRPARAMS[lr_sgr_set as usize][i * 2] as i32;
                let min = SGRPROJ_XQD_MIN[i] as i32;
                let max = SGRPROJ_XQD_MAX[i] as i32;
                let v;
                if radius != 0 {
                    v = decode_signed_subexp_with_ref_bool(
                        sd, min, max + 1, SGRPROJ_PRJ_SUBEXP_K, self.ref_sgr_xqd[i] as i32,
                    ) as i16;
                } else {
                    let mut w = 0i16;
                    if i == 1 {
                        w = (min.max((1 << SGRPROJ_PRJ_BITS) - self.ref_sgr_xqd[0] as i32))
                            .min(max) as i16;
                    }
                    v = w;
                }
                xqd[i] = v;
                self.ref_sgr_xqd[i] = v;
            }
            self.lr_sgr_xqd[plane][unit_idx] = xqd;
        }
        Ok(())
    }
}

/// `Round2( x, n )` for frame dimensions.
#[inline]
fn round2_usize(x: usize, n: usize) -> usize {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

/// `decode_subexp_bool( numSyms, k )`.
fn decode_subexp_bool(sd: &mut SymbolDecoder, num_syms: u32, k: u32) -> u32 {
    let mut i = 0u32;
    let mut mk = 0u32;
    loop {
        let b2 = if i != 0 { k + i - 1 } else { k };
        let a = 1u32 << b2;
        if num_syms <= mk + 3 * a {
            return sd.read_ns(num_syms - mk) + mk;
        }
        let more = sd.read_literal(1);
        if more != 0 {
            i += 1;
            mk += a;
        } else {
            return sd.read_literal(b2 as i32) + mk;
        }
    }
}

/// `decode_signed_subexp_with_ref_bool( low, high, k, r )`.
fn decode_signed_subexp_with_ref_bool(
    sd: &mut SymbolDecoder,
    low: i32,
    high: i32,
    k: u32,
    r: i32,
) -> i32 {
    let mx = (high - low) as u32;
    let v = decode_subexp_bool(sd, mx, k);
    let x = if ((r - low) as u32) << 1 <= mx {
        inverse_recenter((r - low) as u32, v)
    } else {
        mx - 1 - inverse_recenter(mx - 1 - (r - low) as u32, v)
    };
    x as i32 + low
}

// ============================================================================
// Inverse transforms (AV1 specification section 7.13)
// ============================================================================

/// `Clip3( low, high, v )`.
#[inline]
pub fn clip3(low: i32, high: i32, v: i32) -> i32 {
    v.max(low).min(high)
}

/// `Round2( x, n )` on 32-bit integers (arithmetic shift, like C).
#[inline]
pub fn round2_i32(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

/// `brev( numBits, x )`.
#[inline]
fn brev(num_bits: u32, x: u32) -> u32 {
    let mut t = 0;
    for i in 0..num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
    }
    t
}

/// `cos128( angle )`.
#[inline]
fn cos128(angle: i32) -> i32 {
    let a = angle & 255;
    if a <= 64 {
        COS128_LOOKUP[a as usize] as i32
    } else if a <= 128 {
        -(COS128_LOOKUP[(128 - a) as usize] as i32)
    } else if a <= 192 {
        -(COS128_LOOKUP[(a - 128) as usize] as i32)
    } else {
        COS128_LOOKUP[(256 - a) as usize] as i32
    }
}

/// `sin128( angle )`.
#[inline]
fn sin128(angle: i32) -> i32 {
    cos128(angle - 64)
}

/// Butterfly rotation `B( a, b, angle, flip )`.
fn butterfly(t: &mut [i32], a: usize, b: usize, angle: i32, flip: u32) {
    let c = cos128(angle);
    let s = sin128(angle);
    let ta = t[a];
    let tb = t[b];
    let x = ta * c - tb * s;
    let y = ta * s + tb * c;
    t[a] = round2_i32(x, 12);
    t[b] = round2_i32(y, 12);
    if flip != 0 {
        t.swap(a, b);
    }
}

/// Hadamard rotation `H( a, b, flip, r )`.
fn hadamard(t: &mut [i32], a: usize, b: usize, flip: u32, r: u32) {
    let (a, b) = if flip != 0 { (b, a) } else { (a, b) };
    let x = t[a];
    let y = t[b];
    let lo = -(1i32 << (r - 1));
    let hi = (1i32 << (r - 1)) - 1;
    t[a] = clip3(lo, hi, x.wrapping_add(y));
    t[b] = clip3(lo, hi, x.wrapping_sub(y));
}

/// Inverse DCT array permutation (section 7.13.2.2).
fn inv_dct_permute(t: &mut [i32], n: u32) {
    let len = 1usize << n;
    let copy: Vec<i32> = t[..len].to_vec();
    for i in 0..len {
        t[i] = copy[brev(n, i as u32) as usize];
    }
}

/// Inverse DCT (section 7.13.2.3).
fn inv_dct(t: &mut [i32], n: u32, r: u32) {
    inv_dct_permute(t, n);
    if n == 6 {
        for i in 0..16 {
            butterfly(t, 32 + i, 63 - i, 63 - 4 * brev(4, i as u32) as i32, 0);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            butterfly(t, 16 + i, 31 - i, 6 + ((brev(3, (7 - i) as u32) as i32) << 3), 0);
        }
    }
    if n == 6 {
        for i in 0..16 {
            hadamard(t, 32 + i * 2, 33 + i * 2, (i & 1) as u32, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            butterfly(t, 8 + i, 15 - i, 12 + ((brev(2, (3 - i) as u32) as i32) << 4), 0);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hadamard(t, 16 + 2 * i, 17 + 2 * i, (i & 1) as u32, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                butterfly(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * brev(2, i as u32) as i32 + 64 * j as i32,
                    1,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            butterfly(t, 4 + i, 7 - i, 56 - 32 * i as i32, 0);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hadamard(t, 8 + 2 * i, 9 + 2 * i, (i & 1) as u32, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + (j as i32 * 64) + ((1 - i as i32) << 5),
                    1,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hadamard(t, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) as u32, r);
            }
        }
    }
    for i in 0..2 {
        butterfly(t, 2 * i, 2 * i + 1, 32 + 16 * i as i32, 1 - i as u32);
    }
    if n >= 3 {
        for i in 0..2 {
            hadamard(t, 4 + 2 * i, 5 + 2 * i, i as u32, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly(t, 14 - i, 9 + i, 48 + 64 * i as i32, 1);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hadamard(t, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) as u32, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                butterfly(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - i as i32 * 32 + ((j >> 1) as i32) * 64,
                    1,
                );
            }
        }
    }
    for i in 0..2 {
        hadamard(t, i, 3 - i, 0, r);
    }
    if n >= 3 {
        butterfly(t, 6, 5, 32, 1);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hadamard(t, 8 + 4 * i + j, 11 + 4 * i - j, i as u32, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly(t, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, 1);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hadamard(t, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) as u32, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hadamard(t, i, 7 - i, 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly(t, 13 - i, 10 + i, 32, 1);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hadamard(t, 16 + i * 8 + j, 23 + i * 8 - j, i as u32, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, 1);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hadamard(t, i, 15 - i, 0, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly(t, 27 - i, 20 + i, 32, 1);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hadamard(t, 32 + i, 47 - i, 0, r);
            hadamard(t, 48 + i, 63 - i, 1, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hadamard(t, i, 31 - i, 0, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly(t, 55 - i, 40 + i, 32, 1);
        }
        for i in 0..32 {
            hadamard(t, i, 63 - i, 0, r);
        }
    }
}

/// ADST input permutation (section 7.13.2.4).
fn inv_adst_input_permute(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let copy: Vec<i32> = t[..n0].to_vec();
    for i in 0..n0 {
        let idx = if i & 1 != 0 { i - 1 } else { n0 - i - 1 };
        t[i] = copy[idx];
    }
}

/// ADST output permutation (section 7.13.2.5).
fn inv_adst_output_permute(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let copy: Vec<i32> = t[..n0].to_vec();
    for i in 0..n0 {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = (((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n)) as usize;
        t[i] = if i & 1 != 0 { -copy[idx] } else { copy[idx] };
    }
}

const SINPI_1_9: i32 = 1321;
const SINPI_2_9: i32 = 2482;
const SINPI_3_9: i32 = 3344;
const SINPI_4_9: i32 = 3803;

/// Inverse ADST4 (section 7.13.2.6).
fn inv_adst4(t: &mut [i32], _r: u32) {
    let mut s = [0i32; 7];
    let mut x = [0i32; 4];
    s[0] = SINPI_1_9 * t[0];
    s[1] = SINPI_2_9 * t[0];
    s[2] = SINPI_3_9 * t[1];
    s[3] = SINPI_4_9 * t[2];
    s[4] = SINPI_1_9 * t[2];
    s[5] = SINPI_2_9 * t[3];
    s[6] = SINPI_4_9 * t[3];
    let a7 = t[0] - t[2];
    let b7 = a7 + t[3];
    s[0] += s[3];
    s[1] -= s[4];
    s[3] = s[2];
    s[2] = SINPI_3_9 * b7;
    s[0] += s[5];
    s[1] -= s[6];
    x[0] = s[0] + s[3];
    x[1] = s[1] + s[3];
    x[2] = s[2];
    x[3] = s[0] + s[1];
    x[3] -= s[3];
    for i in 0..4 {
        t[i] = round2_i32(x[i], 12);
    }
}

/// Inverse ADST8 (section 7.13.2.7).
fn inv_adst8(t: &mut [i32], r: u32) {
    inv_adst_input_permute(t, 3);
    for i in 0..4 {
        butterfly(t, 2 * i, 2 * i + 1, 60 - 16 * i as i32, 1);
    }
    for i in 0..4 {
        hadamard(t, i, 4 + i, 0, r);
    }
    for i in 0..2 {
        butterfly(t, 4 + 3 * i, 5 + i, 48 - 32 * i as i32, 1);
    }
    for i in 0..2 {
        for j in 0..2 {
            hadamard(t, 4 * j + i, 2 + 4 * j + i, 0, r);
        }
    }
    for i in 0..2 {
        butterfly(t, 2 + 4 * i, 3 + 4 * i, 32, 1);
    }
    inv_adst_output_permute(t, 3);
}

/// Inverse ADST16 (section 7.13.2.8).
fn inv_adst16(t: &mut [i32], r: u32) {
    inv_adst_input_permute(t, 4);
    for i in 0..8 {
        butterfly(t, 2 * i, 2 * i + 1, 62 - 8 * i as i32, 1);
    }
    for i in 0..8 {
        hadamard(t, i, 8 + i, 0, r);
    }
    for i in 0..2 {
        butterfly(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, 1);
        butterfly(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, 1);
    }
    for i in 0..4 {
        for j in 0..2 {
            hadamard(t, 8 * j + i, 4 + 8 * j + i, 0, r);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            butterfly(t, 4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i as i32, 1);
        }
    }
    for i in 0..2 {
        for j in 0..4 {
            hadamard(t, 4 * j + i, 2 + 4 * j + i, 0, r);
        }
    }
    for i in 0..4 {
        butterfly(t, 2 + 4 * i, 3 + 4 * i, 32, 1);
    }
    inv_adst_output_permute(t, 4);
}

/// Inverse ADST (section 7.13.2.9).
fn inv_adst(t: &mut [i32], n: u32, r: u32) {
    match n {
        2 => inv_adst4(t, r),
        3 => inv_adst8(t, r),
        _ => inv_adst16(t, r),
    }
}

/// Inverse Walsh-Hadamard transform (section 7.13.2.10).
fn inv_wht(t: &mut [i32], shift: u32) {
    let a0 = t[0] >> shift;
    let c0 = t[1] >> shift;
    let d0 = t[2] >> shift;
    let b0 = t[3] >> shift;
    let mut a = a0.wrapping_add(c0);
    let mut d = d0.wrapping_sub(b0);
    let e = (a - d) >> 1;
    let mut b = e - b0;
    let mut c = e - c0;
    a -= b;
    d += c;
    t[0] = a;
    t[1] = b;
    t[2] = c;
    t[3] = d;
    let _ = &mut b;
    let _ = &mut c;
}

/// Inverse identity transform (section 7.13.2.15).
fn inv_identity(t: &mut [i32], n: u32) {
    match n {
        2 => {
            for i in 0..4 {
                t[i] = round2_i32(t[i] * 5793, 12);
            }
        }
        3 => {
            for i in 0..8 {
                t[i] *= 2;
            }
        }
        4 => {
            for i in 0..16 {
                t[i] = round2_i32(t[i] * 11586, 12);
            }
        }
        _ => {
            for i in 0..32 {
                t[i] *= 4;
            }
        }
    }
}

/// Whether the tx type has a DCT row (1D transform along the width).
#[inline]
fn tx_row_is_dct(tx_type: u8) -> bool {
    matches!(tx_type, DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT)
}

#[inline]
fn tx_row_is_adst(tx_type: u8) -> bool {
    matches!(
        tx_type,
        DCT_ADST
            | ADST_ADST
            | DCT_FLIPADST
            | FLIPADST_FLIPADST
            | ADST_FLIPADST
            | FLIPADST_ADST
            | H_ADST
            | H_FLIPADST
    )
}

#[inline]
fn tx_col_is_dct(tx_type: u8) -> bool {
    matches!(tx_type, DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT)
}

#[inline]
fn tx_col_is_adst(tx_type: u8) -> bool {
    matches!(
        tx_type,
        ADST_DCT
            | ADST_ADST
            | FLIPADST_DCT
            | FLIPADST_FLIPADST
            | ADST_FLIPADST
            | FLIPADST_ADST
            | V_ADST
            | V_FLIPADST
    )
}

impl<'a> FrameDecode<'a> {
    /// 2D inverse transform (section 7.13.3). `dequant` is row-major
    /// [i][j] (i = row), `residual` receives the output in the same layout.
    fn inverse_transform_2d(
        &self,
        dequant: &[i32],
        residual: &mut [i32],
        tx_sz: usize,
        plane_tx_type: u8,
        lossless: bool,
        w: usize,
        h: usize,
    ) {
        let log2_w = tx_wlog2(tx_sz);
        let log2_h = tx_hlog2(tx_sz);
        let row_shift = if lossless { 0 } else { TRANSFORM_ROW_SHIFT[tx_sz] as u32 };
        let col_shift = if lossless { 0 } else { 4 };
        let row_clamp_range = self.bit_depth as u32 + 8;
        let col_clamp_range = (self.bit_depth as u32 + 6).max(16);

        let mut t = [0i32; 64];
        // Row transforms.
        for i in 0..h {
            for j in 0..w {
                t[j] = if i < 32 && j < 32 {
                    dequant[i * w + j]
                } else {
                    0
                };
            }
            if (log2_w as i32 - log2_h as i32).abs() == 1 {
                for j in 0..w {
                    t[j] = round2_i32(t[j] * 2896, 12);
                }
            }
            if lossless {
                inv_wht(&mut t, 2);
            } else if tx_row_is_dct(plane_tx_type) {
                inv_dct(&mut t[..w], log2_w as u32, row_clamp_range);
            } else if tx_row_is_adst(plane_tx_type) {
                inv_adst(&mut t[..w], log2_w as u32, row_clamp_range);
            } else {
                inv_identity(&mut t[..w], log2_w as u32);
            }
            for j in 0..w {
                residual[i * w + j] = round2_i32(t[j], row_shift);
            }
        }
        // Column transforms.
        for j in 0..w {
            for i in 0..h {
                t[i] = residual[i * w + j];
            }
            if lossless {
                inv_wht(&mut t, 0);
            } else if tx_col_is_dct(plane_tx_type) {
                inv_dct(&mut t[..h], log2_h as u32, col_clamp_range);
            } else if tx_col_is_adst(plane_tx_type) {
                inv_adst(&mut t[..h], log2_h as u32, col_clamp_range);
            } else {
                inv_identity(&mut t[..h], log2_h as u32);
            }
            for i in 0..h {
                residual[i * w + j] = round2_i32(t[i], col_shift);
            }
        }
    }
}

// ============================================================================
// Transform type selection (sections 5.11.51 - 5.11.52)
// ============================================================================

pub const TX_SET_DCTONLY: usize = 0;
pub const TX_SET_INTRA_1: usize = 1;
pub const TX_SET_INTRA_2: usize = 2;
pub const TX_SET_INTER_1: usize = 1;
pub const TX_SET_INTER_2: usize = 2;
pub const TX_SET_INTER_3: usize = 3;

/// `get_tx_set( txSz )` (section 5.11.52).
#[inline]
fn get_tx_set(tx_sz: usize, is_inter: bool, reduced_tx_set: bool) -> usize {
    let tx_sz_sqr = TX_SIZE_SQR[tx_sz] as usize;
    let tx_sz_sqr_up = TX_SIZE_SQR_UP[tx_sz] as usize;
    if tx_sz_sqr_up > TX_32X32 {
        return TX_SET_DCTONLY;
    }
    if is_inter {
        if reduced_tx_set || tx_sz_sqr_up == TX_32X32 {
            TX_SET_INTER_3
        } else if tx_sz_sqr == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        }
    } else if tx_sz_sqr_up == TX_32X32 || reduced_tx_set || tx_sz_sqr == TX_16X16 {
        if tx_sz_sqr_up == TX_32X32 {
            TX_SET_DCTONLY
        } else {
            TX_SET_INTRA_2
        }
    } else {
        TX_SET_INTRA_1
    }
}

/// `get_tx_class( txType )` (section 8.3.2).
#[inline]
fn get_tx_class(tx_type: u8) -> usize {
    if tx_type == V_DCT || tx_type == V_ADST || tx_type == V_FLIPADST {
        TX_CLASS_VERT
    } else if tx_type == H_DCT || tx_type == H_ADST || tx_type == H_FLIPADST {
        TX_CLASS_HORIZ
    } else {
        TX_CLASS_2D
    }
}

pub const TX_CLASS_2D: usize = 0;
pub const TX_CLASS_HORIZ: usize = 1;
pub const TX_CLASS_VERT: usize = 2;

impl<'a> FrameDecode<'a> {
    /// `transform_type( x4, y4, txSz )` (section 5.11.51).
    fn transform_type(&mut self, sd: &mut SymbolDecoder, x4: usize, y4: usize, tx_sz: usize) {
        let set = get_tx_set(tx_sz, self.is_inter != 0, self.fh.reduced_tx_set != 0);
        let qindex = if self.seg_enabled {
            self.get_qindex(true, self.segment_id as usize)
        } else {
            self.base_q_idx
        };
        let mut tx_type = DCT_DCT;
        if set > 0 && qindex > 0 {
            if self.is_inter != 0 {
                let sym = match set {
                    TX_SET_INTER_1 => {
                        let sqr = TX_SIZE_SQR[tx_sz] as usize;
                        read_sym(sd, &mut self.cdfs.inter_tx_type_set1[sqr])
                    }
                    TX_SET_INTER_2 => read_sym(sd, &mut self.cdfs.inter_tx_type_set2),
                    _ => {
                        let sqr = TX_SIZE_SQR[tx_sz] as usize;
                        read_sym(sd, &mut self.cdfs.inter_tx_type_set3[sqr])
                    }
                };
                tx_type = match set {
                    TX_SET_INTER_1 => TX_TYPE_INTER_INV_SET1[sym],
                    TX_SET_INTER_2 => TX_TYPE_INTER_INV_SET2[sym],
                    _ => TX_TYPE_INTER_INV_SET3[sym],
                };
            } else {
                let intra_dir = if self.use_filter_intra != 0 {
                    FILTER_INTRA_MODE_TO_INTRA_DIR[self.filter_intra_mode as usize] as usize
                } else {
                    self.y_mode as usize
                };
                let sqr = TX_SIZE_SQR[tx_sz] as usize;
                let sym = if set == TX_SET_INTRA_1 {
                    read_sym(sd, &mut self.cdfs.intra_tx_type_set1[sqr][intra_dir])
                } else {
                    read_sym(sd, &mut self.cdfs.intra_tx_type_set2[sqr][intra_dir])
                };
                tx_type = if set == TX_SET_INTRA_1 {
                    TX_TYPE_INTRA_INV_SET1[sym]
                } else {
                    TX_TYPE_INTRA_INV_SET2[sym]
                };
            }
        }
        for i in 0..(tx_width(tx_sz) >> 2) {
            for j in 0..(tx_height(tx_sz) >> 2) {
                let idx = self.mi_idx(y4 + j, x4 + i);
                self.tx_types[idx] = tx_type;
            }
        }
    }

    /// `compute_tx_type( plane, txSz, blockX, blockY )` (section 5.11.43).
    fn compute_tx_type(&self, plane: usize, tx_sz: usize, block_x: usize, block_y: usize) -> u8 {
        let tx_sz_sqr_up = TX_SIZE_SQR_UP[tx_sz] as usize;
        if self.lossless_block || tx_sz_sqr_up > TX_32X32 {
            return DCT_DCT;
        }
        let tx_set = get_tx_set(tx_sz, self.is_inter != 0, self.fh.reduced_tx_set != 0);
        if plane == 0 {
            return self.tx_types[self.mi_idx(block_y, block_x)];
        }
        if self.is_inter != 0 {
            let x4 = self.mi_col.max(block_x << self.subsampling_x);
            let y4 = self.mi_row.max(block_y << self.subsampling_y);
            let tx_type = self.tx_types[self.mi_idx(y4, x4)];
            if !self.is_tx_type_in_set(tx_set, tx_type) {
                return DCT_DCT;
            }
            return tx_type;
        }
        let tx_type = MODE_TO_TXFM[self.uv_mode as usize];
        if !self.is_tx_type_in_set(tx_set, tx_type) {
            return DCT_DCT;
        }
        tx_type
    }

    /// `is_tx_type_in_set( txSet, txType )`.
    #[inline]
    fn is_tx_type_in_set(&self, tx_set: usize, tx_type: u8) -> bool {
        if self.is_inter != 0 {
            TX_TYPE_IN_SET_INTER[tx_set][tx_type as usize] != 0
        } else {
            TX_TYPE_IN_SET_INTRA[tx_set][tx_type as usize] != 0
        }
    }

    /// `get_scan( txSz )` (section 5.11.53): returns the scan table.
    fn get_scan(&self, tx_sz: usize, plane_tx_type: u8) -> &'static [u16] {
        if tx_sz == TX_16X64 {
            return &DEFAULT_SCAN_16X32;
        }
        if tx_sz == TX_64X16 {
            return &DEFAULT_SCAN_32X16;
        }
        if TX_SIZE_SQR_UP[tx_sz] as usize == TX_64X64 {
            return &DEFAULT_SCAN_32X32;
        }
        let prefer_row = plane_tx_type == V_DCT || plane_tx_type == V_ADST || plane_tx_type == V_FLIPADST;
        let prefer_col = plane_tx_type == H_DCT || plane_tx_type == H_ADST || plane_tx_type == H_FLIPADST;
        if prefer_row {
            scan_mrow(tx_sz)
        } else if prefer_col {
            scan_mcol(tx_sz)
        } else {
            scan_default(tx_sz)
        }
    }
}

/// `get_default_scan( txSz )`.
fn scan_default(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &DEFAULT_SCAN_4X4,
        TX_4X8 => &DEFAULT_SCAN_4X8,
        TX_8X4 => &DEFAULT_SCAN_8X4,
        TX_8X8 => &DEFAULT_SCAN_8X8,
        TX_8X16 => &DEFAULT_SCAN_8X16,
        TX_16X8 => &DEFAULT_SCAN_16X8,
        TX_16X16 => &DEFAULT_SCAN_16X16,
        TX_16X32 => &DEFAULT_SCAN_16X32,
        TX_32X16 => &DEFAULT_SCAN_32X16,
        TX_4X16 => &DEFAULT_SCAN_4X16,
        TX_16X4 => &DEFAULT_SCAN_16X4,
        TX_8X32 => &DEFAULT_SCAN_8X32,
        TX_32X8 => &DEFAULT_SCAN_32X8,
        _ => &DEFAULT_SCAN_32X32,
    }
}

/// `get_mrow_scan( txSz )`.
fn scan_mrow(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &MROW_SCAN_4X4,
        TX_4X8 => &MROW_SCAN_4X8,
        TX_8X4 => &MROW_SCAN_8X4,
        TX_8X8 => &MROW_SCAN_8X8,
        TX_8X16 => &MROW_SCAN_8X16,
        TX_16X8 => &MROW_SCAN_16X8,
        TX_16X16 => &MROW_SCAN_16X16,
        TX_4X16 => &MROW_SCAN_4X16,
        _ => &MROW_SCAN_16X4,
    }
}

/// `get_mcol_scan( txSz )`.
fn scan_mcol(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &MCOL_SCAN_4X4,
        TX_4X8 => &MCOL_SCAN_4X8,
        TX_8X4 => &MCOL_SCAN_8X4,
        TX_8X8 => &MCOL_SCAN_8X8,
        TX_8X16 => &MCOL_SCAN_8X16,
        TX_16X8 => &MCOL_SCAN_16X8,
        TX_16X16 => &MCOL_SCAN_16X16,
        TX_4X16 => &MCOL_SCAN_4X16,
        _ => &MCOL_SCAN_16X4,
    }
}

// ============================================================================
// Residual, transform tree and coefficient decoding
// ============================================================================

/// `Clip1( val )`.
#[inline]
fn clip1(bit_depth: u8, v: i32) -> i32 {
    v.clamp(0, (1 << bit_depth) - 1)
}

/// `dc_q( b )` (section 7.12.2).
#[inline]
fn dc_q(bit_depth: u8, b: i32) -> i32 {
    DC_QLOOKUP[((bit_depth as usize - 8) >> 1).min(2)][clip3(0, 255, b) as usize] as i32
}

/// `ac_q( b )`.
#[inline]
fn ac_q(bit_depth: u8, b: i32) -> i32 {
    AC_QLOOKUP[((bit_depth as usize - 8) >> 1).min(2)][clip3(0, 255, b) as usize] as i32
}

impl<'a> FrameDecode<'a> {
    /// `get_qindex( ignoreDeltaQ, segmentId )` (section 7.12.2).
    fn get_qindex(&self, ignore_delta_q: bool, segment_id: usize) -> i32 {
        if self.seg_enabled && self.seg_feature_enabled[segment_id][AV1_SEG_LVL_ALT_Q] != 0 {
            let data = self.seg_feature_value[segment_id][AV1_SEG_LVL_ALT_Q] as i32;
            let mut qindex = self.base_q_idx + data;
            if !ignore_delta_q && self.fh.delta_q_present != 0 {
                qindex = self.current_qindex + data;
            }
            clip3(0, 255, qindex)
        } else if !ignore_delta_q && self.fh.delta_q_present != 0 {
            self.current_qindex
        } else {
            self.base_q_idx
        }
    }

    /// `get_dc_quant( plane )`.
    fn get_dc_quant(&self, plane: usize) -> i32 {
        let q = self.get_qindex(false, self.segment_id as usize);
        let delta = match plane {
            0 => self.fh.delta_q_y_dc as i32,
            1 => self.fh.delta_q_u_dc as i32,
            _ => self.fh.delta_q_v_dc as i32,
        };
        dc_q(self.bit_depth, q + delta)
    }

    /// `get_ac_quant( plane )`.
    fn get_ac_quant(&self, plane: usize) -> i32 {
        let q = self.get_qindex(false, self.segment_id as usize);
        let delta = match plane {
            0 => 0,
            1 => self.fh.delta_q_u_ac as i32,
            _ => self.fh.delta_q_v_ac as i32,
        };
        ac_q(self.bit_depth, q + delta)
    }

    /// `residual( )` (section 5.11.34).
    fn residual(&mut self, sd: &mut SymbolDecoder) -> Result<(), i32> {
        let width_chunks = (block_width(self.mi_size) >> 6).max(1);
        let height_chunks = (block_height(self.mi_size) >> 6).max(1);
        let mi_size_chunk = if width_chunks > 1 || height_chunks > 1 {
            BLOCK_64X64
        } else {
            self.mi_size
        };
        for chunk_y in 0..height_chunks {
            for chunk_x in 0..width_chunks {
                let mi_row_chunk = self.mi_row + (chunk_y << 4);
                let mi_col_chunk = self.mi_col + (chunk_x << 4);
                let planes = 1 + 2 * usize::from(self.has_chroma);
                for plane in 0..planes {
                    let tx_sz = if self.lossless_block {
                        TX_4X4
                    } else {
                        self.get_tx_size(plane, self.tx_size)
                    };
                    let step_x = tx_width(tx_sz) >> 2;
                    let step_y = tx_height(tx_sz) >> 2;
                    let plane_sz = get_plane_residual_size(mi_size_chunk, plane);
                    let num4x4_w = bw4(plane_sz);
                    let num4x4_h = bh4(plane_sz);
                    let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
                    let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
                    let base_x = (mi_col_chunk >> sub_x) * MI_SIZE;
                    let base_y = (mi_row_chunk >> sub_y) * MI_SIZE;
                    if self.is_inter != 0 && !self.lossless_block && plane == 0 {
                        self.transform_tree(sd, base_x, base_y, num4x4_w * 4, num4x4_h * 4)?;
                    } else {
                        let base_x_block = (self.mi_col >> sub_x) * MI_SIZE;
                        let base_y_block = (self.mi_row >> sub_y) * MI_SIZE;
                        let mut y = 0;
                        while y < num4x4_h {
                            let mut x = 0;
                            while x < num4x4_w {
                                self.transform_block(
                                    sd,
                                    plane,
                                    base_x_block,
                                    base_y_block,
                                    tx_sz,
                                    x + ((chunk_x << 4) >> sub_x),
                                    y + ((chunk_y << 4) >> sub_y),
                                )?;
                                x += step_x;
                            }
                            y += step_y;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `transform_tree( startX, startY, w, h )` (section 5.11.35).
    fn transform_tree(&mut self, sd: &mut SymbolDecoder, start_x: usize, start_y: usize, w: usize, h: usize) -> Result<(), i32> {
        let max_x = self.mi_cols * MI_SIZE;
        let max_y = self.mi_rows * MI_SIZE;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        let row = start_y >> MI_SIZE_LOG2;
        let col = start_x >> MI_SIZE_LOG2;
        let luma_tx_sz = self.inter_tx_sizes[self.mi_idx(row, col)] as usize;
        let luma_w = tx_width(luma_tx_sz);
        let luma_h = tx_height(luma_tx_sz);
        if w <= luma_w && h <= luma_h {
            let tx_sz = find_tx_size(w, h);
            self.transform_block(sd, 0, start_x, start_y, tx_sz, 0, 0)?;
        } else if w > h {
            self.transform_tree(sd, start_x, start_y, w / 2, h)?;
            self.transform_tree(sd, start_x + w / 2, start_y, w / 2, h)?;
        } else if w < h {
            self.transform_tree(sd, start_x, start_y, w, h / 2)?;
            self.transform_tree(sd, start_x, start_y + h / 2, w, h / 2)?;
        } else {
            self.transform_tree(sd, start_x, start_y, w / 2, h / 2)?;
            self.transform_tree(sd, start_x + w / 2, start_y, w / 2, h / 2)?;
            self.transform_tree(sd, start_x, start_y + h / 2, w / 2, h / 2)?;
            self.transform_tree(sd, start_x + w / 2, start_y + h / 2, w / 2, h / 2)?;
        }
        Ok(())
    }

    /// `transform_block( plane, baseX, baseY, txSz, x, y )` (section 5.11.36).
    #[allow(clippy::too_many_arguments)]
    fn transform_block(
        &mut self,
        sd: &mut SymbolDecoder,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x: usize,
        y: usize,
    ) -> Result<(), i32> {
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
        let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
        let row = (start_y << sub_y) >> MI_SIZE_LOG2;
        let col = (start_x << sub_x) >> MI_SIZE_LOG2;
        let sb_mask = if self.use_128x128_sb { 31 } else { 15 };
        let sub_block_mi_row = row & sb_mask;
        let sub_block_mi_col = col & sb_mask;
        let step_x = tx_width(tx_sz) >> MI_SIZE_LOG2;
        let step_y = tx_height(tx_sz) >> MI_SIZE_LOG2;
        let max_x = (self.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.mi_rows * MI_SIZE) >> sub_y;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        if self.is_inter == 0 {
            if (plane == 0 && self.palette_size_y != 0)
                || (plane != 0 && self.palette_size_uv != 0)
            {
                self.predict_palette(plane, start_x, start_y, x, y, tx_sz);
            } else {
                let is_cfl = plane > 0 && self.uv_mode == UV_CFL_PRED;
                let mode = if plane == 0 {
                    self.y_mode
                } else if is_cfl {
                    DC_PRED
                } else {
                    self.uv_mode
                };
                let log2_w = tx_wlog2(tx_sz);
                let log2_h = tx_hlog2(tx_sz);
                let avail_l = (if plane == 0 { self.avail_l } else { self.avail_lchroma }) || x > 0;
                let avail_u = (if plane == 0 { self.avail_u } else { self.avail_uchroma }) || y > 0;
                let have_left = self.block_decoded(
                    plane,
                    (sub_block_mi_row >> sub_y) as isize + step_y as isize,
                    (sub_block_mi_col >> sub_x) as isize - 1,
                ) != 0;
                let have_top = self.block_decoded(
                    plane,
                    (sub_block_mi_row >> sub_y) as isize - 1,
                    (sub_block_mi_col >> sub_x) as isize + step_x as isize,
                ) != 0;
                self.predict_intra(
                    plane,
                    start_x,
                    start_y,
                    avail_l,
                    avail_u,
                    have_top,
                    have_left,
                    mode,
                    log2_w,
                    log2_h,
                );
                if is_cfl {
                    self.predict_chroma_from_luma(plane, start_x, start_y, tx_sz);
                }
            }
            if plane == 0 {
                self.max_luma_w = start_x + step_x * 4;
                self.max_luma_h = start_y + step_y * 4;
            }
        }
        if self.skip == 0 {
            let eob = self.coeffs(sd, plane, start_x, start_y, tx_sz);
            if eob > 0 {
                self.reconstruct(plane, start_x, start_y, tx_sz);
            }
        }
        for i in 0..step_y {
            for j in 0..step_x {
                let lf_idx = ((row >> sub_y) + i) * self.lf_stride[plane] + ((col >> sub_x) + j);
                if lf_idx < self.loopfilter_tx_sizes[plane].len() {
                    self.loopfilter_tx_sizes[plane][lf_idx] = tx_sz as u8;
                }
                let bd_idx = ((sub_block_mi_row >> sub_y) + i + 1) * self.bd_stride
                    + ((sub_block_mi_col >> sub_x) + j + 1);
                if bd_idx < self.block_decoded[plane].len() {
                    self.block_decoded[plane][bd_idx] = 1;
                }
            }
        }
        Ok(())
    }
}

impl<'a> FrameDecode<'a> {
    /// `all_zero` context (section 8.3.2).
    fn txb_skip_ctx(&self, plane: usize, x4: usize, y4: usize, tx_sz: usize, w4: usize, h4: usize) -> usize {
        let mut max_x4 = self.mi_cols;
        let mut max_y4 = self.mi_rows;
        if plane > 0 {
            max_x4 >>= self.subsampling_x;
            max_y4 >>= self.subsampling_y;
        }
        let w = tx_width(tx_sz);
        let h = tx_height(tx_sz);
        let bsize = get_plane_residual_size(self.mi_size, plane);
        let bw = block_width(bsize);
        let bh = block_height(bsize);
        if plane == 0 {
            let mut top = 0u8;
            let mut left = 0u8;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(self.above_level[plane][x4 + k]);
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(self.left_level[plane][y4 + k]);
                }
            }
            let top = top.min(255) as i32;
            let left = left.min(255) as i32;
            if bw == w && bh == h {
                0
            } else if top == 0 && left == 0 {
                1
            } else if top == 0 || left == 0 {
                2 + usize::from(top.max(left) > 3)
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        } else {
            let mut above = 0u8;
            let mut left = 0u8;
            for i in 0..w4 {
                if x4 + i < max_x4 {
                    above |= self.above_level[plane][x4 + i];
                    above |= self.above_dc[plane][x4 + i];
                }
            }
            for i in 0..h4 {
                if y4 + i < max_y4 {
                    left |= self.left_level[plane][y4 + i];
                    left |= self.left_dc[plane][y4 + i];
                }
            }
            let mut ctx = usize::from(above != 0) + usize::from(left != 0);
            ctx += 7;
            if bw * bh > w * h {
                ctx += 3;
            }
            ctx
        }
    }

    /// `get_coeff_base_ctx( txSz, plane, blockX, blockY, pos, c, isEob )`.
    #[allow(clippy::too_many_arguments)]
    fn get_coeff_base_ctx(
        &self,
        tx_sz: usize,
        plane: usize,
        block_x: usize,
        block_y: usize,
        pos: usize,
        c: usize,
        is_eob: bool,
        quant: &[i32],
    ) -> usize {
        let adj_tx_sz = ADJUSTED_TX_SIZE[tx_sz] as usize;
        let bwl = tx_wlog2(adj_tx_sz);
        let width = 1usize << bwl;
        let height = tx_height(adj_tx_sz);
        let tx_type = self.compute_tx_type(plane, tx_sz, block_x, block_y);
        if is_eob {
            if c == 0 {
                return 42 - 4;
            }
            if c <= (height << bwl) / 8 {
                return 42 - 3;
            }
            if c <= (height << bwl) / 4 {
                return 42 - 2;
            }
            return 42 - 1;
        }
        let tx_class = get_tx_class(tx_type);
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let mut mag = 0i32;
        for idx in 0..5 {
            let ref_row = row as isize + SIG_REF_DIFF_OFFSET[tx_class][idx][0] as isize;
            let ref_col = col as isize + SIG_REF_DIFF_OFFSET[tx_class][idx][1] as isize;
            if ref_row >= 0 && ref_col >= 0 && ref_row < height as isize && ref_col < width as isize {
                mag += quant[(ref_row as usize) * width + ref_col as usize].abs().min(3);
            }
        }
        let ctx = ((mag + 1) >> 1).min(4);
        if tx_class == TX_CLASS_2D {
            if row == 0 && col == 0 {
                return 0;
            }
            return (ctx + COEFF_BASE_CTX_OFFSET[tx_sz][row.min(4)][col.min(4)] as i32) as usize;
        }
        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
        (ctx + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)] as i32) as usize
    }

    /// `coeff_br` context (section 8.3.2).
    fn coeff_br_ctx(&self, tx_sz: usize, plane: usize, pos: usize, block_x: usize, block_y: usize, quant: &[i32]) -> usize {
        let adj_tx_sz = ADJUSTED_TX_SIZE[tx_sz] as usize;
        let bwl = tx_wlog2(adj_tx_sz);
        let txw = tx_width(adj_tx_sz);
        let txh = tx_height(adj_tx_sz);
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let tx_type = self.compute_tx_type(plane, tx_sz, block_x, block_y);
        let tx_class = get_tx_class(tx_type);
        let mut mag = 0i32;
        for idx in 0..3 {
            let ref_row = row as isize + MAG_REF_OFFSET_WITH_TX_CLASS[tx_class][idx][0] as isize;
            let ref_col = col as isize + MAG_REF_OFFSET_WITH_TX_CLASS[tx_class][idx][1] as isize;
            if ref_row >= 0 && ref_col >= 0 && ref_row < txh as isize && ref_col < (1 << bwl) as isize {
                mag += quant[(ref_row as usize) * txw + ref_col as usize].min(15);
            }
        }
        let mag = ((mag + 1) >> 1).min(6);
        if pos == 0 {
            mag as usize
        } else if tx_class == TX_CLASS_2D {
            if row < 2 && col < 2 {
                (mag + 7) as usize
            } else {
                (mag + 14) as usize
            }
        } else if tx_class == TX_CLASS_HORIZ {
            if col == 0 {
                (mag + 7) as usize
            } else {
                (mag + 14) as usize
            }
        } else if row == 0 {
            (mag + 7) as usize
        } else {
            (mag + 14) as usize
        }
    }

    /// `dc_sign` context (section 8.3.2).
    fn dc_sign_ctx(&self, plane: usize, x4: usize, y4: usize, w4: usize, h4: usize) -> usize {
        let mut max_x4 = self.mi_cols;
        let mut max_y4 = self.mi_rows;
        if plane > 0 {
            max_x4 >>= self.subsampling_x;
            max_y4 >>= self.subsampling_y;
        }
        let mut dc_sign = 0i32;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                let sign = self.above_dc[plane][x4 + k];
                if sign == 1 {
                    dc_sign -= 1;
                } else if sign == 2 {
                    dc_sign += 1;
                }
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                let sign = self.left_dc[plane][y4 + k];
                if sign == 1 {
                    dc_sign -= 1;
                } else if sign == 2 {
                    dc_sign += 1;
                }
            }
        }
        if dc_sign < 0 {
            1
        } else if dc_sign > 0 {
            2
        } else {
            0
        }
    }

    /// `coeffs( plane, startX, startY, txSz )` (section 5.11.43).
    fn coeffs(&mut self, sd: &mut SymbolDecoder, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) -> usize {
        let x4 = start_x >> 2;
        let y4 = start_y >> 2;
        let w4 = tx_width(tx_sz) >> 2;
        let h4 = tx_height(tx_sz) >> 2;
        let tx_sz_ctx = ((TX_SIZE_SQR[tx_sz] as usize + TX_SIZE_SQR_UP[tx_sz] as usize + 1) >> 1).min(4);
        let ptype = usize::from(plane > 0);
        let seg_eob = if tx_sz == TX_16X64 || tx_sz == TX_64X16 {
            512
        } else {
            1024.min(tx_width(tx_sz) * tx_height(tx_sz))
        };
        let mut quant = vec![0i32; seg_eob];
        let mut eob = 0usize;
        let mut cul_level = 0i32;
        let mut dc_category = 0u8;

        let all_zero_ctx = self.txb_skip_ctx(plane, x4, y4, tx_sz, w4, h4);
        let all_zero = read_sym(sd, &mut self.cdfs.txb_skip[tx_sz_ctx][all_zero_ctx]);
        if all_zero != 0 {
            if plane == 0 {
                for i in 0..w4 {
                    for j in 0..h4 {
                        let idx = self.mi_idx(y4 + j, x4 + i);
                        self.tx_types[idx] = DCT_DCT;
                    }
                }
            }
        } else {
            if plane == 0 {
                self.transform_type(sd, x4, y4, tx_sz);
            }
            let plane_tx_type = self.compute_tx_type(plane, tx_sz, x4, y4);
            let scan = self.get_scan(tx_sz, plane_tx_type);
            let eob_multi_size = tx_wlog2(tx_sz).min(5) + tx_hlog2(tx_sz).min(5) - 4;
            let eob_ctx = usize::from(get_tx_class(plane_tx_type) != TX_CLASS_2D);
            let eob_pt = match eob_multi_size {
                0 => read_sym(sd, &mut self.cdfs.eob_pt_16[ptype][eob_ctx]) + 1,
                1 => read_sym(sd, &mut self.cdfs.eob_pt_32[ptype][eob_ctx]) + 1,
                2 => read_sym(sd, &mut self.cdfs.eob_pt_64[ptype][eob_ctx]) + 1,
                3 => read_sym(sd, &mut self.cdfs.eob_pt_128[ptype][eob_ctx]) + 1,
                4 => read_sym(sd, &mut self.cdfs.eob_pt_256[ptype][eob_ctx]) + 1,
                5 => read_sym(sd, &mut self.cdfs.eob_pt_512[ptype]) + 1,
                _ => read_sym(sd, &mut self.cdfs.eob_pt_1024[ptype]) + 1,
            };
            eob = if eob_pt < 2 { eob_pt } else { (1 << (eob_pt - 2)) + 1 };
            let mut eob_shift = (eob_pt as i32 - 3).max(-1);
            if eob_shift >= 0 {
                let eob_extra = read_sym(sd, &mut self.cdfs.eob_extra[tx_sz_ctx][ptype][eob_pt - 3]);
                if eob_extra != 0 {
                    eob += 1 << eob_shift;
                }
                for i in 1..((eob_pt as i32 - 2).max(0) as usize) {
                    eob_shift = (eob_pt as i32 - 2).max(0) - 1 - i as i32;
                    let eob_extra_bit = sd.read_literal(1);
                    if eob_extra_bit != 0 {
                        eob += 1 << eob_shift;
                    }
                }
            }
            // Levels, in reverse scan order.
            for c in (0..eob).rev() {
                let pos = scan[c] as usize;
                let mut level;
                if c == eob - 1 {
                    let ctx = self.get_coeff_base_ctx(tx_sz, plane, x4, y4, pos, c, true, &quant);
                    level = read_sym(
                        sd,
                        &mut self.cdfs.coeff_base_eob[tx_sz_ctx][ptype][ctx - 38],
                    ) as i32
                        + 1;
                } else {
                    let ctx = self.get_coeff_base_ctx(tx_sz, plane, x4, y4, pos, c, false, &quant);
                    level = read_sym(sd, &mut self.cdfs.coeff_base[tx_sz_ctx][ptype][ctx]) as i32;
                }
                if level > 2 {
                    for _idx in 0..4 {
                        let br_ctx = self.coeff_br_ctx(tx_sz, plane, pos, x4, y4, &quant);
                        let coeff_br = read_sym(
                            sd,
                            &mut self.cdfs.coeff_br[tx_sz_ctx.min(TX_32X32)][ptype][br_ctx],
                        ) as i32;
                        level += coeff_br;
                        if coeff_br < 3 {
                            break;
                        }
                    }
                }
                quant[pos] = level;
            }
            // Signs and level extension, in forward scan order.
            for c in 0..eob {
                let pos = scan[c] as usize;
                if quant[pos] != 0 {
                    let sign = if c == 0 {
                        let dc_ctx = self.dc_sign_ctx(plane, x4, y4, w4, h4);
                        read_sym(sd, &mut self.cdfs.dc_sign[ptype][dc_ctx]) as i32
                    } else {
                        sd.read_literal(1) as i32
                    };
                    if quant[pos] > 14 {
                        let mut length = 0;
                        loop {
                            length += 1;
                            if sd.read_literal(1) != 0 {
                                break;
                            }
                        }
                        let mut x = 1i32;
                        for _i in (0..length - 1).rev() {
                            x = (x << 1) | sd.read_literal(1) as i32;
                        }
                        quant[pos] = x + 14;
                    }
                    if pos == 0 && quant[pos] > 0 {
                        dc_category = if sign != 0 { 1 } else { 2 };
                    }
                    quant[pos] &= 0xFFFFF;
                    cul_level += quant[pos];
                    if sign != 0 {
                        quant[pos] = -quant[pos];
                    }
                }
            }
            cul_level = cul_level.min(63);
        }
        for i in 0..w4 {
            self.above_level[plane][x4 + i] = cul_level as u8;
            self.above_dc[plane][x4 + i] = dc_category;
        }
        for i in 0..h4 {
            self.left_level[plane][y4 + i] = cul_level as u8;
            self.left_dc[plane][y4 + i] = dc_category;
        }
        self.last_quant = quant;
        eob
    }

    /// `reconstruct( plane, x, y, txSz )` (section 7.12.3).
    fn reconstruct(&mut self, plane: usize, x: usize, y: usize, tx_sz: usize) {
        let dq_denom = match tx_sz {
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 2,
            TX_64X64 | TX_32X64 | TX_64X32 => 4,
            _ => 1,
        };
        let log2_w = tx_wlog2(tx_sz);
        let log2_h = tx_hlog2(tx_sz);
        let w = 1usize << log2_w;
        let h = 1usize << log2_h;
        let tw = w.min(32);
        let th = h.min(32);
        let plane_tx_type = self.compute_tx_type(plane, tx_sz, x >> 2, y >> 2);
        let flip_ud = matches!(plane_tx_type, FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST);
        let flip_lr = matches!(plane_tx_type, DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST);

        let dcq = self.get_dc_quant(plane);
        let acq = self.get_ac_quant(plane);
        let mut dequant = vec![0i32; 64 * 64];
        let quant = &self.last_quant;
        for i in 0..th {
            for j in 0..tw {
                let q = if i == 0 && j == 0 { dcq } else { acq };
                let dq = quant[i * tw + j] * q;
                let sign = if dq < 0 { -1 } else { 1 };
                let dq2 = sign * ((dq.abs() & 0xFFFFFF) / dq_denom);
                let lim = 1i32 << (7 + self.bit_depth);
                dequant[i * w + j] = clip3(-lim, lim - 1, dq2);
            }
        }
        let mut residual = vec![0i32; w * h];
        self.inverse_transform_2d(&dequant, &mut residual, tx_sz, plane_tx_type, self.lossless_block, w, h);
        for i in 0..h {
            for j in 0..w {
                let xx = if flip_lr { w - j - 1 } else { j };
                let yy = if flip_ud { h - i - 1 } else { i };
                let cur = self.planes[plane].at((x + xx) as isize, (y + yy) as isize) as i32;
                let v = clip1(self.bit_depth, cur + residual[i * w + j]);
                *self.planes[plane].at_mut((x + xx) as isize, (y + yy) as isize) = v as u16;
            }
        }
    }
}

// ============================================================================
// Intra prediction (AV1 specification section 7.11.2)
// ============================================================================

pub const INTRA_FILTER_SCALE_BITS: u32 = 4;
pub const ANGLE_STEP: i32 = 3;

/// `Round2Signed( x, n )` for i32.
#[inline]
fn round2_signed_i32(x: i32, n: u32) -> i32 {
    if x < 0 {
        -round2_i32(-x, n)
    } else {
        round2_i32(x, n)
    }
}

impl<'a> FrameDecode<'a> {
    /// `predict_intra( plane, x, y, haveLeft, haveAbove, haveAboveRight, haveBelowLeft, mode, log2W, log2H )`
    /// (section 7.11.2.1).
    #[allow(clippy::too_many_arguments)]
    fn predict_intra(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        have_left: bool,
        have_above: bool,
        have_above_right: bool,
        have_below_left: bool,
        mode: u8,
        log2_w: usize,
        log2_h: usize,
    ) {
        let w = 1usize << log2_w;
        let h = 1usize << log2_h;
        let mut max_x = (self.mi_cols * MI_SIZE) - 1;
        let mut max_y = (self.mi_rows * MI_SIZE) - 1;
        if plane > 0 {
            max_x = ((self.mi_cols * MI_SIZE) >> self.subsampling_x) - 1;
            max_y = ((self.mi_rows * MI_SIZE) >> self.subsampling_y) - 1;
        }
        let bit_depth = self.bit_depth;
        let plane_ref = &self.planes[plane];

        let off = 2usize;
        let mut above = vec![0i32; 2 * (w + h) + 16];
        let mut left = vec![0i32; 2 * (w + h) + 16];
        // above[i] with logical index i - off; index -2 valid.
        let set_above = |above: &mut Vec<i32>, i: isize, v: i32| above[(i + off as isize) as usize] = v;
        let set_left = |left: &mut Vec<i32>, i: isize, v: i32| left[(i + off as isize) as usize] = v;

        // Derive AboveRow[ 0 .. w + h - 1 ].
        if !have_above && have_left {
            let v = plane_ref.at(x as isize - 1, y as isize) as i32;
            for i in 0..w + h {
                set_above(&mut above, i as isize, v);
            }
        } else if !have_above && !have_left {
            let v = (1i32 << (bit_depth - 1)) - 1;
            for i in 0..w + h {
                set_above(&mut above, i as isize, v);
            }
        } else {
            let above_limit = max_x.min(x + if have_above_right { 2 * w } else { w } - 1);
            for i in 0..w + h {
                set_above(&mut above, i as isize, plane_ref.at((above_limit.min(x + i)) as isize, y as isize - 1) as i32);
            }
        }
        // Derive LeftCol[ 0 .. w + h - 1 ].
        if !have_left && have_above {
            let v = plane_ref.at(x as isize, y as isize - 1) as i32;
            for i in 0..w + h {
                set_left(&mut left, i as isize, v);
            }
        } else if !have_left && !have_above {
            let v = (1i32 << (bit_depth - 1)) + 1;
            for i in 0..w + h {
                set_left(&mut left, i as isize, v);
            }
        } else {
            let left_limit = max_y.min(y + if have_below_left { 2 * h } else { h } - 1);
            for i in 0..w + h {
                set_left(&mut left, i as isize, plane_ref.at(x as isize - 1, (left_limit.min(y + i)) as isize) as i32);
            }
        }
        // AboveRow[ -1 ] and LeftCol[ -1 ].
        let corner = if have_above && have_left {
            plane_ref.at(x as isize - 1, y as isize - 1) as i32
        } else if have_above {
            plane_ref.at(x as isize, y as isize - 1) as i32
        } else if have_left {
            plane_ref.at(x as isize - 1, y as isize) as i32
        } else {
            1i32 << (bit_depth - 1)
        };
        set_above(&mut above, -1, corner);
        set_left(&mut left, -1, corner);

        let mut pred = vec![0i32; w * h];
        if plane == 0 && self.use_filter_intra != 0 {
            self.predict_filter_intra(&mut pred, &above, &left, w, h, off);
        } else if is_directional_mode(mode) {
            self.predict_directional(
                plane, &mut pred, &mut above, &mut left, mode, x, y, w, h, log2_w, log2_h, max_x,
                max_y, have_above, have_left, off,
            );
        } else if mode == SMOOTH_PRED || mode == SMOOTH_V_PRED || mode == SMOOTH_H_PRED {
            self.predict_smooth(&mut pred, &above, &left, mode, log2_w, log2_h, w, h, off);
        } else if mode == DC_PRED {
            self.predict_dc(&mut pred, &above, &left, have_left, have_above, log2_w, log2_h, w, h, off);
        } else {
            self.predict_paeth(&mut pred, &above, &left, w, h, off);
        }
        for i in 0..h {
            for j in 0..w {
                *self.planes[plane].at_mut((x + j) as isize, (y + i) as isize) = pred[i * w + j] as u16;
            }
        }
    }

    /// `basic intra prediction process` (7.11.2.2) - PAETH.
    fn predict_paeth(&self, pred: &mut [i32], above: &[i32], left: &[i32], w: usize, h: usize, off: usize) {
        for i in 0..h {
            for j in 0..w {
                let base = above[j + off] + left[i + off] - above[off - 1];
                let p_left = (base - left[i + off]).abs();
                let p_top = (base - above[j + off]).abs();
                let p_top_left = (base - above[off - 1]).abs();
                pred[i * w + j] = if p_left <= p_top && p_left <= p_top_left {
                    left[i + off]
                } else if p_top <= p_top_left {
                    above[j + off]
                } else {
                    above[off - 1]
                };
            }
        }
    }

    /// `recursive intra prediction process` (7.11.2.3) - filter intra.
    fn predict_filter_intra(&self, pred: &mut [i32], above: &[i32], left: &[i32], w: usize, h: usize, off: usize) {
        let w4 = w >> 2;
        let h2 = h >> 1;
        let mut p = [0i32; 7];
        for i2 in 0..h2 {
            for j4 in 0..w4 {
                for i in 0..7 {
                    if i < 5 {
                        p[i] = if i2 == 0 {
                            above[(((j4 << 2) + i) as isize - 1 + off as isize) as usize]
                        } else if j4 == 0 && i == 0 {
                            left[((i2 << 1) as isize - 1 + off as isize) as usize]
                        } else {
                            pred[((i2 << 1) - 1) * w + (j4 << 2) + i - 1]
                        };
                    } else {
                        p[i] = if j4 == 0 {
                            left[((i2 << 1) + i - 5 + off) as usize]
                        } else {
                            pred[((i2 << 1) + i - 5) * w + (j4 << 2) - 1]
                        };
                    }
                }
                for i1 in 0..2 {
                    for j1 in 0..4 {
                        let mut pr = 0i32;
                        for i in 0..7 {
                            pr += INTRA_FILTER_TAPS[self.filter_intra_mode as usize][(i1 << 2) + j1][i] as i32 * p[i];
                        }
                        pred[((i2 << 1) + i1) * w + (j4 << 2) + j1] =
                            clip1(self.bit_depth, round2_signed_i32(pr, INTRA_FILTER_SCALE_BITS));
                    }
                }
            }
        }
    }

    /// `directional intra prediction process` (7.11.2.4).
    #[allow(clippy::too_many_arguments)]
    fn predict_directional(
        &mut self,
        plane: usize,
        pred: &mut [i32],
        above: &mut Vec<i32>,
        left: &mut Vec<i32>,
        mode: u8,
        _x: usize,
        y: usize,
        w: usize,
        h: usize,
        _log2_w: usize,
        _log2_h: usize,
        max_x: usize,
        max_y: usize,
        have_above: bool,
        have_left: bool,
        off: usize,
    ) {
        let angle_delta = if plane == 0 { self.angle_delta_y } else { self.angle_delta_uv };
        let p_angle = MODE_TO_ANGLE[mode as usize] as i32 + angle_delta as i32 * ANGLE_STEP;
        let mut upsample_above = 0usize;
        let mut upsample_left = 0usize;

        if self.seq.enable_intra_edge_filter != 0 {
            if p_angle != 90 && p_angle != 180 {
                let x = 0; // unused position for corner
                let _ = x;
                if p_angle > 90 && p_angle < 180 && w + h >= 24 {
                    let s = left[off] * 5 + above[off - 1] * 6 + above[off] * 5;
                    let v = round2_i32(s, 4);
                    left[off - 1] = v;
                    above[off - 1] = v;
                }
                let filter_type = self.get_filter_type(plane);
                if have_above {
                    let strength = edge_filter_strength(w, h, filter_type, p_angle - 90);
                    let num_px = w.min(max_x - x + 1) + if p_angle < 90 { h } else { 0 } + 1;
                    edge_filter(above, num_px, strength, off);
                }
                if have_left {
                    let strength = edge_filter_strength(w, h, filter_type, p_angle - 180);
                    let num_px = h.min(max_y - y + 1) + if p_angle > 180 { w } else { 0 } + 1;
                    edge_filter(left, num_px, strength, off);
                }
            }
            upsample_above = edge_upsample_select(w, h, self.get_filter_type(plane), p_angle - 90) as usize;
            let num_px = w + if p_angle < 90 { h } else { 0 };
            if upsample_above != 0 {
                edge_upsample(above, num_px, off, self.bit_depth);
            }
            upsample_left = edge_upsample_select(w, h, self.get_filter_type(plane), p_angle - 180) as usize;
            let num_px = h + if p_angle > 180 { w } else { 0 };
            if upsample_left != 0 {
                edge_upsample(left, num_px, off, self.bit_depth);
            }
        }

        let dx: Option<i32> = if p_angle < 90 {
            Some(DR_INTRA_DERIVATIVE[p_angle as usize] as i32)
        } else if p_angle > 90 && p_angle < 180 {
            Some(DR_INTRA_DERIVATIVE[(180 - p_angle) as usize] as i32)
        } else {
            None
        };
        let dy: Option<i32> = if p_angle > 90 && p_angle < 180 {
            Some(DR_INTRA_DERIVATIVE[(p_angle - 90) as usize] as i32)
        } else if p_angle > 180 {
            Some(DR_INTRA_DERIVATIVE[(270 - p_angle) as usize] as i32)
        } else {
            None
        };

        if p_angle < 90 {
            let dx = dx.unwrap();
            for i in 0..h {
                for j in 0..w {
                    let idx = (i as i32 + 1) * dx;
                    let base = (idx >> (6 - upsample_above)) + ((j as i32) << upsample_above);
                    let shift = ((idx << upsample_above) >> 1) & 0x1F;
                    let max_base_x = ((w + h - 1) << upsample_above) as i32;
                    let v = if base < max_base_x {
                        round2_i32(
                            above[(base as usize) + off] * (32 - shift)
                                + above[(base as usize + 1) + off] * shift,
                            5,
                        )
                    } else {
                        above[(max_base_x as usize) + off]
                    };
                    pred[i * w + j] = v;
                }
            }
        } else if p_angle > 90 && p_angle < 180 {
            let dx = dx.unwrap();
            let dy = dy.unwrap();
            for i in 0..h {
                for j in 0..w {
                    let idx = ((j as i32) << 6) - (i as i32 + 1) * dx;
                    let base = idx >> (6 - upsample_above);
                    if base >= -(1 << upsample_above) {
                        let shift = ((idx << upsample_above) >> 1) & 0x1F;
                        pred[i * w + j] = round2_i32(
                            above[(base + off as i32) as usize] * (32 - shift)
                                + above[(base + 1 + off as i32) as usize] * shift,
                            5,
                        );
                    } else {
                        let idx = ((i as i32) << 6) - (j as i32 + 1) * dy;
                        let base = idx >> (6 - upsample_left);
                        let shift = ((idx << upsample_left) >> 1) & 0x1F;
                        pred[i * w + j] = round2_i32(
                            left[(base + off as i32) as usize] * (32 - shift)
                                + left[(base + 1 + off as i32) as usize] * shift,
                            5,
                        );
                    }
                }
            }
        } else if p_angle > 180 {
            let dy = dy.unwrap();
            for i in 0..h {
                for j in 0..w {
                    let idx = (j as i32 + 1) * dy;
                    let base = (idx >> (6 - upsample_left)) + ((i as i32) << upsample_left);
                    let shift = ((idx << upsample_left) >> 1) & 0x1F;
                    pred[i * w + j] = round2_i32(
                        left[(base + off as i32) as usize] * (32 - shift)
                            + left[(base + 1 + off as i32) as usize] * shift,
                        5,
                    );
                }
            }
        } else if p_angle == 90 {
            for i in 0..h {
                for j in 0..w {
                    pred[i * w + j] = above[j + off];
                }
            }
        } else {
            // pAngle == 180
            for i in 0..h {
                for j in 0..w {
                    pred[i * w + j] = left[i + off];
                }
            }
        }
    }

    /// `get_filter_type( plane )` (7.11.2.8).
    fn get_filter_type(&self, plane: usize) -> i32 {
        let mut above_smooth = 0;
        let mut left_smooth = 0;
        if if plane == 0 { self.avail_u } else { self.avail_uchroma } {
            let mut r = self.mi_row - 1;
            let mut c = self.mi_col;
            if plane > 0 {
                if self.subsampling_x != 0 && (self.mi_col & 1) == 0 {
                    c += 1;
                }
                if self.subsampling_y != 0 && (self.mi_row & 1) != 0 {
                    r -= 1;
                }
            }
            above_smooth = self.is_smooth(r, c, plane);
        }
        if if plane == 0 { self.avail_l } else { self.avail_lchroma } {
            let mut r = self.mi_row;
            let mut c = self.mi_col - 1;
            if plane > 0 {
                if self.subsampling_x != 0 && (self.mi_col & 1) != 0 {
                    c -= 1;
                }
                if self.subsampling_y != 0 && (self.mi_row & 1) == 0 {
                    r += 1;
                }
            }
            left_smooth = self.is_smooth(r, c, plane);
        }
        i32::from(above_smooth != 0 || left_smooth != 0)
    }

    /// `is_smooth( row, col, plane )`.
    fn is_smooth(&self, row: usize, col: usize, plane: usize) -> u8 {
        if row >= self.mi_rows || col >= self.mi_cols {
            return 0;
        }
        let idx = self.mi_idx(row, col);
        let mode = if plane == 0 {
            self.y_modes[idx]
        } else {
            if self.ref_frames[idx][0] > INTRA_FRAME {
                return 0;
            }
            self.uv_modes[idx]
        };
        u8::from(mode == SMOOTH_PRED || mode == SMOOTH_V_PRED || mode == SMOOTH_H_PRED)
    }

    /// `smooth intra prediction process` (7.11.2.6).
    fn predict_smooth(
        &self,
        pred: &mut [i32],
        above: &[i32],
        left: &[i32],
        mode: u8,
        log2_w: usize,
        log2_h: usize,
        w: usize,
        h: usize,
        off: usize,
    ) {
        let weights_x: &[u8] = match log2_w {
            2 => &SM_WEIGHTS_TX_4X4,
            3 => &SM_WEIGHTS_TX_8X8,
            4 => &SM_WEIGHTS_TX_16X16,
            5 => &SM_WEIGHTS_TX_32X32,
            _ => &SM_WEIGHTS_TX_64X64,
        };
        let weights_y: &[u8] = match log2_h {
            2 => &SM_WEIGHTS_TX_4X4,
            3 => &SM_WEIGHTS_TX_8X8,
            4 => &SM_WEIGHTS_TX_16X16,
            5 => &SM_WEIGHTS_TX_32X32,
            _ => &SM_WEIGHTS_TX_64X64,
        };
        for i in 0..h {
            for j in 0..w {
                let v = if mode == SMOOTH_PRED {
                    let sp = weights_y[i] as i32 * above[j + off]
                        + (256 - weights_y[i] as i32) * left[h - 1 + off]
                        + weights_x[j] as i32 * left[i + off]
                        + (256 - weights_x[j] as i32) * above[w - 1 + off];
                    round2_i32(sp, 9)
                } else if mode == SMOOTH_V_PRED {
                    let sp = weights_y[i] as i32 * above[j + off]
                        + (256 - weights_y[i] as i32) * left[h - 1 + off];
                    round2_i32(sp, 8)
                } else {
                    let sp = weights_x[j] as i32 * left[i + off]
                        + (256 - weights_x[j] as i32) * above[w - 1 + off];
                    round2_i32(sp, 8)
                };
                pred[i * w + j] = v;
            }
        }
    }

    /// `DC intra prediction process` (7.11.2.5).
    #[allow(clippy::too_many_arguments)]
    fn predict_dc(
        &self,
        pred: &mut [i32],
        above: &[i32],
        left: &[i32],
        have_left: bool,
        have_above: bool,
        log2_w: usize,
        log2_h: usize,
        w: usize,
        h: usize,
        off: usize,
    ) {
        if have_left && have_above {
            let mut sum = 0i32;
            for k in 0..h {
                sum += left[k + off];
            }
            for k in 0..w {
                sum += above[k + off];
            }
            sum += ((w + h) >> 1) as i32;
            let avg = sum / ((w + h) as i32);
            for i in 0..h {
                for j in 0..w {
                    pred[i * w + j] = avg;
                }
            }
        } else if have_left {
            let mut sum = 0i32;
            for k in 0..h {
                sum += left[k + off];
            }
            let left_avg = clip1(self.bit_depth, (sum + ((h as i32) >> 1)) >> log2_h);
            for i in 0..h {
                for j in 0..w {
                    pred[i * w + j] = left_avg;
                }
            }
        } else if have_above {
            let mut sum = 0i32;
            for k in 0..w {
                sum += above[k + off];
            }
            let above_avg = clip1(self.bit_depth, (sum + ((w as i32) >> 1)) >> log2_w);
            for i in 0..h {
                for j in 0..w {
                    pred[i * w + j] = above_avg;
                }
            }
        } else {
            let v = 1i32 << (self.bit_depth - 1);
            for i in 0..h {
                for j in 0..w {
                    pred[i * w + j] = v;
                }
            }
        }
    }
}

/// `intra edge filter strength selection process` (7.11.2.9).
fn edge_filter_strength(w: usize, h: usize, filter_type: i32, delta: i32) -> usize {
    let d = delta.abs();
    let blk_wh = (w + h) as i32;
    let mut strength = 0usize;
    if filter_type == 0 {
        if blk_wh <= 8 {
            if d >= 56 { strength = 1; }
        } else if blk_wh <= 12 {
            if d >= 40 { strength = 1; }
        } else if blk_wh <= 16 {
            if d >= 40 { strength = 1; }
        } else if blk_wh <= 24 {
            if d >= 8 { strength = 1; }
            if d >= 16 { strength = 2; }
            if d >= 32 { strength = 3; }
        } else if blk_wh <= 32 {
            strength = 1;
            if d >= 4 { strength = 2; }
            if d >= 32 { strength = 3; }
        } else {
            strength = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 { strength = 1; }
        if d >= 64 { strength = 2; }
    } else if blk_wh <= 16 {
        if d >= 20 { strength = 1; }
        if d >= 48 { strength = 2; }
    } else if blk_wh <= 24 {
        if d >= 4 { strength = 3; }
    } else {
        strength = 3;
    }
    strength
}

/// `intra edge upsample selection process` (7.11.2.10).
fn edge_upsample_select(w: usize, h: usize, filter_type: i32, delta: i32) -> bool {
    let d = delta.abs();
    let blk_wh = (w + h) as i32;
    if d <= 0 || d >= 40 {
        false
    } else if filter_type == 0 {
        blk_wh <= 16
    } else {
        blk_wh <= 8
    }
}

/// `intra edge upsample process` (7.11.2.11).
fn edge_upsample(buf: &mut Vec<i32>, num_px: usize, off: usize, bit_depth: u8) {
    let mut dup = vec![0i32; num_px + 3];
    dup[0] = buf[off - 1];
    for i in -1isize..num_px as isize {
        dup[(i + 2) as usize] = buf[(i + off as isize) as usize];
    }
    dup[num_px + 2] = buf[num_px - 1 + off];
    buf[off - 2] = dup[0];
    for i in 0..num_px {
        let mut s = -dup[i];
        s += 9 * dup[i + 1];
        s += 9 * dup[i + 2];
        s -= dup[i + 3];
        let s = clip1(bit_depth, round2_i32(s, 4));
        buf[2 * i + off - 1] = s;
        buf[2 * i + off] = dup[i + 2];
    }
}

/// `intra edge filter process` (7.11.2.12).
fn edge_filter(buf: &mut [i32], sz: usize, strength: usize, off: usize) {
    if strength == 0 {
        return;
    }
    let kernel = &INTRA_EDGE_KERNEL[strength - 1];
    let edge: Vec<i32> = (0..sz).map(|i| buf[i + off - 1]).collect();
    for i in 1..sz {
        let mut s = 0i32;
        for j in 0..5 {
            let k = clip3(0, sz as i32 - 1, i as i32 - 2 + j as i32) as usize;
            s += kernel[j] as i32 * edge[k];
        }
        buf[i + off - 1] = (s + 8) >> 4;
    }
}

// ============================================================================
// Inter prediction (AV1 specification section 7.11.3)
// ============================================================================

pub const FILTER_BITS: u32 = 7;

impl<'a> FrameDecode<'a> {
    /// `derive_rounding( isCompound )` (section 7.11.3.2).
    fn derive_rounding(&self, is_compound: bool) -> (u32, u32, u32) {
        let mut inter_round0 = 3u32;
        let mut inter_round1 = if is_compound { 7 } else { 11 };
        if self.bit_depth == 12 {
            inter_round0 += 2;
            if !is_compound {
                inter_round1 -= 2;
            }
        }
        let inter_post_round = 2 * FILTER_BITS - (inter_round0 + inter_round1);
        (inter_round0, inter_round1, inter_post_round)
    }

    /// Access a reference frame buffer.
    fn get_ref_frame(&self, ref_idx: usize) -> Result<&FrameBuffer, i32> {
        self.refs
            .get(ref_idx)
            .and_then(|s| s.frame.as_deref())
            .ok_or(AVERROR_INVALIDDATA)
    }

    /// `motion vector scaling process` (section 7.11.3.3).
    fn mv_scaling(
        &self,
        plane: usize,
        ref_idx: usize,
        x: usize,
        y: usize,
        mv: [i16; 2],
    ) -> Result<(i32, i32, i32, i32), i32> {
        let r = self.get_ref_frame(ref_idx)?;
        let ref_up_w = r.upscaled_width as i64;
        let ref_h = r.height as i64;
        let frame_w = self.frame_width as i64;
        let frame_h = self.frame_height as i64;
        let x_scale = ((ref_up_w << REF_SCALE_SHIFT) + (frame_w / 2)) / frame_w;
        let y_scale = ((ref_h << REF_SCALE_SHIFT) + (frame_h / 2)) / frame_h;
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x as usize, self.subsampling_y as usize)
        };
        let half_sample: i64 = 1 << (SUBPEL_BITS - 1);
        let orig_x = ((x as i64) << SUBPEL_BITS) + (((2 * mv[1] as i64) as i64) >> sub_x) + half_sample;
        let orig_y = ((y as i64) << SUBPEL_BITS) + (((2 * mv[0] as i64) as i64) >> sub_y) + half_sample;
        let base_x = orig_x * x_scale - (half_sample << REF_SCALE_SHIFT);
        let base_y = orig_y * y_scale - (half_sample << REF_SCALE_SHIFT);
        let off: i64 = (1 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
        let start_x = round2_signed(base_x, (REF_SCALE_SHIFT + SUBPEL_BITS as i32 - SCALE_SUBPEL_BITS as i32) as u32) as i32 + off as i32;
        let start_y = round2_signed(base_y, (REF_SCALE_SHIFT + SUBPEL_BITS as i32 - SCALE_SUBPEL_BITS as i32) as u32) as i32 + off as i32;
        let step_x = round2_signed(x_scale, (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS as i32) as u32) as i32;
        let step_y = round2_signed(y_scale, (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS as i32) as u32) as i32;
        Ok((start_x, start_y, step_x, step_y))
    }

    /// `block inter prediction process` (section 7.11.3.4).
    #[allow(clippy::too_many_arguments)]
    fn block_inter_prediction(
        &self,
        plane: usize,
        ref_idx: usize,
        x: i32,
        y: i32,
        x_step: i32,
        y_step: i32,
        w: usize,
        h: usize,
        cand_row: usize,
        cand_col: usize,
        inter_round0: u32,
        inter_round1: u32,
        out: &mut [i32],
    ) -> Result<(), i32> {
        let r = self.get_ref_frame(ref_idx)?;
        let ref_plane = &r.planes[plane];
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x as usize, self.subsampling_y as usize)
        };
        let last_x = (((r.upscaled_width + sub_x) >> sub_x) - 1) as isize;
        let last_y = (((r.height + sub_y) >> sub_y) - 1) as isize;
        let intermediate_height =
            ((((h as i32 - 1) * y_step + (1 << SCALE_SUBPEL_BITS) - 1) >> SCALE_SUBPEL_BITS) + 8) as usize;
        let mut intermediate = vec![0i32; intermediate_height * w];

        // Horizontal pass uses InterpFilters[ candRow ][ candCol ][ 1 ].
        let mut hf = self.interp_filters[self.mi_idx(cand_row, cand_col)][1] as usize;
        if w <= 4 {
            if hf == EIGHTTAP_REGULAR as usize || hf == EIGHTTAP_SHARP as usize {
                hf = 4;
            } else if hf == EIGHTTAP_SMOOTH as usize {
                hf = 5;
            }
        }
        for rr in 0..intermediate_height {
            for cc in 0..w {
                let p = x + x_step * cc as i32;
                let mut s = 0i64;
                for t in 0..8 {
                    let f = SUBPEL_FILTERS[hf][((p >> 6) & SUBPEL_MASK as i32) as usize][t] as i64;
                    let sy = clip3(0, last_y as i32, (y >> 10) + rr as i32 - 3) as isize;
                    let sx = clip3(0, last_x as i32, (p >> 10) + t as i32 - 3) as isize;
                    s += f * ref_plane.at(sx, sy) as i64;
                }
                intermediate[rr * w + cc] = round2_signed(s, inter_round0) as i32;
            }
        }
        let interp_filter = self.interp_filters[self.mi_idx(cand_row, cand_col)][0] as usize;
        let mut interp_filter = interp_filter;
        if h <= 4 {
            if interp_filter == EIGHTTAP_REGULAR as usize || interp_filter == EIGHTTAP_SHARP as usize {
                interp_filter = 4;
            } else if interp_filter == EIGHTTAP_SMOOTH as usize {
                interp_filter = 5;
            }
        }
        for rr in 0..h {
            for cc in 0..w {
                let p = (y & 1023) + y_step * rr as i32;
                let mut s = 0i64;
                for t in 0..8 {
                    let f = SUBPEL_FILTERS[interp_filter][((p >> 6) & SUBPEL_MASK as i32) as usize][t] as i64;
                    s += f * intermediate[((p >> 10) + t as i32) as usize * w + cc] as i64;
                }
                out[rr * w + cc] = round2_signed(s, inter_round1) as i32;
            }
        }
        Ok(())
    }
}

impl<'a> FrameDecode<'a> {
    /// `setup shear process` (section 7.11.3.6).
    fn setup_shear(&self, warp_params: [i32; 6]) -> (bool, i32, i32, i32, i32) {
        let alpha0 = clip3(-32768, 32767, warp_params[2] - (1 << AV1_WARPEDMODEL_PREC_BITS));
        let beta0 = clip3(-32768, 32767, warp_params[3]);
        let (div_shift, div_factor) = resolve_divisor(warp_params[2]);
        let v = warp_params[4] as i64 * (1 << AV1_WARPEDMODEL_PREC_BITS) as i64;
        let gamma0 = clip3(-32768, 32767, round2_signed(v * div_factor as i64, div_shift as u32) as i32);
        let w = warp_params[3] as i64 * warp_params[4] as i64;
        let delta0 = clip3(
            -32768,
            32767,
            warp_params[5] - round2_signed(w * div_factor as i64, div_shift as u32) as i32
                - (1 << AV1_WARPEDMODEL_PREC_BITS),
        );
        let r = AV1_WARP_PARAM_REDUCE_BITS;
        let alpha = (round2_signed(alpha0 as i64, r) << r) as i32;
        let beta = (round2_signed(beta0 as i64, r) << r) as i32;
        let gamma = (round2_signed(gamma0 as i64, r) << r) as i32;
        let delta = (round2_signed(delta0 as i64, r) << r) as i32;
        let mut valid = true;
        if 4 * alpha.abs() + 7 * beta.abs() >= (1 << AV1_WARPEDMODEL_PREC_BITS) {
            valid = false;
        }
        if 4 * gamma.abs() + 4 * delta.abs() >= (1 << AV1_WARPEDMODEL_PREC_BITS) {
            valid = false;
        }
        (valid, alpha, beta, gamma, delta)
    }

    /// `warp estimation process` (section 7.11.3.8).
    fn warp_estimation(&self) -> (bool, [i32; 6]) {
        let mut a = [[0i64; 2]; 2];
        let mut bx = [0i64; 2];
        let mut by = [0i64; 2];
        let w4 = bw4(self.mi_size);
        let h4 = bh4(self.mi_size);
        let mid_y = (self.mi_row * 4 + h4 * 2 - 1) as i64;
        let mid_x = (self.mi_col * 4 + w4 * 2 - 1) as i64;
        let suy = mid_y * 8;
        let sux = mid_x * 8;
        let duy = suy + self.block_mvs[0][0] as i64;
        let dux = sux + self.block_mvs[0][1] as i64;
        let (num_samples, cand_list) = self.find_warp_samples();
        let ls_product = |a: i64, b: i64| -> i64 { ((a * b) >> 2) + (a + b) };
        for i in 0..num_samples {
            let sy = cand_list[i][0] as i64 - suy;
            let sx = cand_list[i][1] as i64 - sux;
            let dy = cand_list[i][2] as i64 - duy;
            let dx = cand_list[i][3] as i64 - dux;
            if (sx - dx).abs() < LS_MV_MAX as i64 && (sy - dy).abs() < LS_MV_MAX as i64 {
                a[0][0] += ls_product(sx, sx) + 8;
                a[0][1] += ls_product(sx, sy) + 4;
                a[1][1] += ls_product(sy, sy) + 8;
                bx[0] += ls_product(sx, dx) + 8;
                bx[1] += ls_product(sy, dx) + 4;
                by[0] += ls_product(sx, dy) + 4;
                by[1] += ls_product(sy, dy) + 8;
            }
        }
        let det = a[0][0] * a[1][1] - a[0][1] * a[0][1];
        if det == 0 {
            return (false, [0; 6]);
        }
        let (mut div_shift, mut div_factor) = resolve_divisor(det as i32);
        div_shift -= AV1_WARPEDMODEL_PREC_BITS;
        if div_shift < 0 {
            div_factor <<= -div_shift;
            div_shift = 0;
        }
        let nondiag = |v: i64| -> i32 {
            clip3(
                -((1 << 13) - 1),
                (1 << 13) - 1,
                round2_signed(v * div_factor as i64, div_shift as u32) as i32,
            )
        };
        let diag = |v: i64| -> i32 {
            clip3(
                (1 << AV1_WARPEDMODEL_PREC_BITS) - (1 << 13) + 1,
                (1 << AV1_WARPEDMODEL_PREC_BITS) + (1 << 13) - 1,
                round2_signed(v * div_factor as i64, div_shift as u32) as i32,
            )
        };
        let mut params = [0i32; 6];
        params[2] = diag(a[1][1] * bx[0] - a[0][1] * bx[1]);
        params[3] = nondiag(-a[0][1] * bx[0] + a[0][0] * bx[1]);
        params[4] = nondiag(a[1][1] * by[0] - a[0][1] * by[1]);
        params[5] = diag(-a[0][1] * by[0] + a[0][0] * by[1]);
        let mvx = self.block_mvs[0][1] as i64;
        let mvy = self.block_mvs[0][0] as i64;
        let vx = mvx * (1 << (AV1_WARPEDMODEL_PREC_BITS - 3))
            - (mid_x * (params[2] as i64 - (1 << AV1_WARPEDMODEL_PREC_BITS) as i64) + mid_y * params[3] as i64);
        let vy = mvy * (1 << (AV1_WARPEDMODEL_PREC_BITS - 3))
            - (mid_x * params[4] as i64 + mid_y * (params[5] as i64 - (1 << AV1_WARPEDMODEL_PREC_BITS) as i64));
        params[0] = clip3(-(1 << 23), (1 << 23) - 1, vx as i32);
        params[1] = clip3(-(1 << 23), (1 << 23) - 1, vy as i32);
        (true, params)
    }

    /// `block warp process` (section 7.11.3.5).
    #[allow(clippy::too_many_arguments)]
    fn block_warp(
        &self,
        use_warp: usize,
        plane: usize,
        ref_list: usize,
        x: usize,
        y: usize,
        i8: usize,
        j8: usize,
        w: usize,
        h: usize,
        local_params: [i32; 6],
        inter_round0: u32,
        inter_round1: u32,
        out: &mut [i32],
    ) -> Result<(), i32> {
        let ref_idx = self.ref_slot(self.ref_frame[ref_list])?;
        let r = self.get_ref_frame(ref_idx)?;
        let ref_plane = &r.planes[plane];
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x as usize, self.subsampling_y as usize)
        };
        let last_x = (((r.upscaled_width + sub_x) >> sub_x) - 1) as isize;
        let last_y = (((r.height + sub_y) >> sub_y) - 1) as isize;
        let src_x = ((x + j8 * 8 + 4) << sub_x) as i32;
        let src_y = ((y + i8 * 8 + 4) << sub_y) as i32;
        let warp_params = if use_warp == 1 {
            local_params
        } else {
            self.gm_params[self.ref_frame[ref_list] as usize]
        };
        let dst_x = warp_params[2] as i64 * src_x as i64 + warp_params[3] as i64 * src_y as i64 + warp_params[0] as i64;
        let dst_y = warp_params[4] as i64 * src_x as i64 + warp_params[5] as i64 * src_y as i64 + warp_params[1] as i64;
        let (_valid, alpha, beta, gamma, delta) = self.setup_shear(warp_params);

        let x4 = (dst_x >> sub_x) as i32;
        let y4 = (dst_y >> sub_y) as i32;
        let ix4 = x4 >> AV1_WARPEDMODEL_PREC_BITS;
        let sx4 = x4 & ((1 << AV1_WARPEDMODEL_PREC_BITS) - 1);
        let iy4 = y4 >> AV1_WARPEDMODEL_PREC_BITS;
        let sy4 = y4 & ((1 << AV1_WARPEDMODEL_PREC_BITS) - 1);

        let mut intermediate = [[0i32; 8]; 15];
        for i1 in -7i32..8 {
            for i2 in -4i32..4 {
                let sx = sx4 + alpha * i2 + beta * i1;
                let offs = (round2_signed(sx as i64, 10) + 64) as usize;
                let offs = offs.min(WARPED_FILTERS.len() - 1);
                let mut s = 0i64;
                for i3 in 0..8 {
                    let sy = clip3(0, last_y as i32, iy4 + i1) as isize;
                    let sxx = clip3(0, last_x as i32, ix4 + i2 - 3 + i3 as i32) as isize;
                    s += WARPED_FILTERS[offs][i3] as i64 * ref_plane.at(sxx, sy) as i64;
                }
                intermediate[(i1 + 7) as usize][(i2 + 4) as usize] = round2_signed(s, inter_round0) as i32;
            }
        }
        let hh = h - i8 * 8;
        let ww = w - j8 * 8;
        for i1 in -4i32..(4i32.min(hh as i32 - 4)) {
            for i2 in -4i32..(4i32.min(ww as i32 - 4)) {
                let sy = sy4 + gamma * i2 + delta * i1;
                let offs = (round2_signed(sy as i64, 10) + 64) as usize;
                let offs = offs.min(WARPED_FILTERS.len() - 1);
                let mut s = 0i64;
                for i3 in 0..8i32 {
                    s += WARPED_FILTERS[offs][i3 as usize] as i64
                        * intermediate[(i1 + i3 + 4) as usize][(i2 + 4) as usize] as i64;
                }
                let dst = (i8 * 8).wrapping_add((i1 + 4) as usize);
                let dsc = (j8 * 8).wrapping_add((i2 + 4) as usize);
                if dst < h && dsc < w {
                    out[dst * w + dsc] = round2_signed(s, inter_round1) as i32;
                }
            }
        }
        Ok(())
    }
}

/// `resolve divisor process` (section 7.11.3.7).
fn resolve_divisor(d: i32) -> (i32, i32) {
    let ad = d.unsigned_abs();
    let n = 31 - ad.leading_zeros();
    let e = ad - (1 << n);
    let f = if n > AV1_DIV_LUT_BITS {
        (e + (1 << (n - AV1_DIV_LUT_BITS - 1))) >> (n - AV1_DIV_LUT_BITS)
    } else {
        e << (AV1_DIV_LUT_BITS - n)
    } as usize;
    let div_shift = (n + AV1_DIV_LUT_PREC_BITS) as i32;
    let div_factor = if d < 0 { -(DIV_LUT[f] as i32) } else { DIV_LUT[f] as i32 };
    (div_shift, div_factor)
}

impl<'a> FrameDecode<'a> {
    /// `predict_inter( plane, x, y, w, h, candRow, candCol )` (section 7.11.3.1).
    #[allow(clippy::too_many_arguments)]
    fn predict_inter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        cand_row: usize,
        cand_col: usize,
    ) -> Result<(), i32> {
        let is_compound = self.ref_frames[self.mi_idx(cand_row, cand_col)][1] > INTRA_FRAME;
        let (inter_round0, inter_round1, inter_post_round) = self.derive_rounding(is_compound);

        let mut local_params = [0i32; 6];
        let mut local_valid = false;
        if plane == 0 && self.motion_mode == LOCALWARP {
            let (valid, params) = self.warp_estimation();
            local_params = params;
            local_valid = valid;
            if valid {
                let (v, ..) = self.setup_shear(params);
                local_valid = v;
            }
        }
        let mut global_valid = false;
        let ref_frame0 = self.ref_frame[0];
        if (self.y_mode_inter == GLOBALMV || self.y_mode_inter == GLOBAL_GLOBALMV)
            && self.gm_type[ref_frame0 as usize] > AV1_WARP_MODEL_TRANSLATION
        {
            let (v, ..) = self.setup_shear(self.gm_params[ref_frame0 as usize]);
            global_valid = v;
        }
        let mut use_warp = 0usize;
        if w < 8 || h < 8 {
            use_warp = 0;
        } else if self.force_integer_mv {
            use_warp = 0;
        } else if self.motion_mode == LOCALWARP && local_valid {
            use_warp = 1;
        } else if (self.y_mode_inter == GLOBALMV || self.y_mode_inter == GLOBAL_GLOBALMV)
            && self.gm_type[ref_frame0 as usize] > AV1_WARP_MODEL_TRANSLATION
            && !self.is_scaled(ref_frame0)
            && global_valid
        {
            use_warp = 2;
        }

        let mut preds = [vec![0i32; w * h], vec![0i32; w * h]];
        for ref_list in 0..1 + usize::from(is_compound) {
            let mv = self.mvs[self.mi_idx(cand_row, cand_col)][ref_list];
            let ref_idx = self.ref_slot(self.ref_frame[ref_list])?;
            let (start_x, start_y, step_x, step_y) = self.mv_scaling(plane, ref_idx, x, y, mv)?;
            if use_warp != 0 {
                let mut i8 = 0;
                while i8 <= (h - 1) >> 3 {
                    let mut j8 = 0;
                    while j8 <= (w - 1) >> 3 {
                        self.block_warp(
                            use_warp,
                            plane,
                            ref_list,
                            x,
                            y,
                            i8,
                            j8,
                            w,
                            h,
                            local_params,
                            inter_round0,
                            inter_round1,
                            &mut preds[ref_list],
                        )?;
                        j8 += 1;
                    }
                    i8 += 1;
                }
            } else {
                self.block_inter_prediction(
                    plane,
                    ref_idx,
                    start_x,
                    start_y,
                    step_x,
                    step_y,
                    w,
                    h,
                    cand_row,
                    cand_col,
                    inter_round0,
                    inter_round1,
                    &mut preds[ref_list],
                )?;
            }
        }

        let is_inter_intra = self.ref_frame[1] == INTRA_FRAME;
        let mut mask = vec![0u8; w * h];
        let mut have_mask = false;
        if self.compound_type == COMPOUND_WEDGE && plane == 0 {
            mask = self.wedge_mask(w, h);
            self.wedge_mask_cache = mask.clone();
            self.wedge_mask_w = w;
            self.wedge_mask_h = h;
            have_mask = true;
        } else if self.compound_type == COMPOUND_INTRA {
            let size_scale = MAX_SB_SIZE / h.max(w);
            for i in 0..h {
                for j in 0..w {
                    mask[i * w + j] = if self.interintra_mode == II_V_PRED {
                        II_WEIGHTS_1D[i * size_scale]
                    } else if self.interintra_mode == II_H_PRED {
                        II_WEIGHTS_1D[j * size_scale]
                    } else if self.interintra_mode == II_SMOOTH_PRED {
                        II_WEIGHTS_1D[i.min(j) * size_scale]
                    } else {
                        32
                    };
                }
            }
            have_mask = true;
        } else if self.compound_type == COMPOUND_DIFFWTD && plane == 0 {
            for i in 0..h {
                for j in 0..w {
                    let mut diff = (preds[0][i * w + j] - preds[1][i * w + j]).abs();
                    diff = round2_i32(diff, (self.bit_depth as u32 - 8) + inter_post_round);
                    let m = clip3(0, 64, 38 + diff / 16) as u8;
                    mask[i * w + j] = if self.mask_type != 0 { 64 - m } else { m };
                }
            }
            self.wedge_mask_cache = mask.clone();
            self.wedge_mask_w = w;
            self.wedge_mask_h = h;
            have_mask = true;
        }

        if self.compound_type == COMPOUND_DISTWTD {
            self.distance_weights(cand_row, cand_col);
        }

        if !is_compound && !is_inter_intra {
            for i in 0..h {
                for j in 0..w {
                    let v = clip1(self.bit_depth, preds[0][i * w + j]);
                    *self.planes[plane].at_mut((x + j) as isize, (y + i) as isize) = v as u16;
                }
            }
        } else if self.compound_type == COMPOUND_AVERAGE {
            for i in 0..h {
                for j in 0..w {
                    let v = clip1(
                        self.bit_depth,
                        round2_i32(preds[0][i * w + j] + preds[1][i * w + j], 1 + inter_post_round),
                    );
                    *self.planes[plane].at_mut((x + j) as isize, (y + i) as isize) = v as u16;
                }
            }
        } else if self.compound_type == COMPOUND_DISTWTD {
            for i in 0..h {
                for j in 0..w {
                    let v = clip1(
                        self.bit_depth,
                        round2_i32(
                            self.fwd_weight as i32 * preds[0][i * w + j]
                                + self.bck_weight as i32 * preds[1][i * w + j],
                            4 + inter_post_round,
                        ),
                    );
                    *self.planes[plane].at_mut((x + j) as isize, (y + i) as isize) = v as u16;
                }
            }
        } else if have_mask {
            self.mask_blend(&preds, plane, x, y, w, h, &mask, is_inter_intra, inter_post_round);
        } else if self.compound_type == COMPOUND_WEDGE && plane > 0 {
            // Chroma wedge: blend using the luma mask with subsampling.
            let mask = std::mem::take(&mut self.wedge_mask_cache);
            self.mask_blend(&preds, plane, x, y, w, h, &mask, is_inter_intra, inter_post_round);
            self.wedge_mask_cache = mask;
        }

        if self.motion_mode == OBMC {
            self.predict_overlap(plane, w, h, inter_round0, inter_round1)?;
        }
        Ok(())
    }

    /// `wedge mask process` (7.11.3.11) for the current block.
    fn wedge_mask(&self, w: usize, h: usize) -> Vec<u8> {
        let mm = master_masks();
        let shape = block_shape(self.mi_size);
        let cb = WEDGE_CODEBOOK[shape][self.wedge_index as usize];
        let dir = cb[0] as usize;
        let xoff = MASK_MASTER_SIZE / 2 - ((cb[1] as usize * block_width(self.mi_size)) >> 3);
        let yoff = MASK_MASTER_SIZE / 2 - ((cb[2] as usize * block_height(self.mi_size)) >> 3);
        let mut sum = 0u32;
        for i in 0..w {
            sum += mm[dir][yoff][xoff + i] as u32;
        }
        for i in 1..h {
            sum += mm[dir][yoff + i][xoff] as u32;
        }
        let avg = (sum + ((w + h - 1) / 2) as u32) / (w + h - 1) as u32;
        let flip = avg < 32;
        let invert = (self.wedge_sign != 0) != flip;
        let mut out = vec![0u8; w * h];
        for i in 0..h {
            for j in 0..w {
                let v = mm[dir][yoff + i][xoff + j];
                out[i * w + j] = if invert { 64 - v } else { v };
            }
        }
        out
    }

    /// `mask blend process` (7.11.3.14).
    #[allow(clippy::too_many_arguments)]
    fn mask_blend(
        &mut self,
        preds: &[Vec<i32>],
        plane: usize,
        dst_x: usize,
        dst_y: usize,
        w: usize,
        h: usize,
        mask: &[u8],
        interintra: bool,
        inter_post_round: u32,
    ) {
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x as usize, self.subsampling_y as usize)
        };
        let wedge_interintra = self.interintra_type == 2;
        let mask_w = if mask.len() == w * h { w } else { self.wedge_mask_w };
        let _ = mask_w;
        for yy in 0..h {
            for xx in 0..w {
                let m: u8 = if (sub_x == 0 && sub_y == 0) || (interintra && !wedge_interintra) {
                    mask[yy * w + xx]
                } else if sub_x != 0 && sub_y == 0 {
                    ((mask[yy * w + 2 * xx] as u32 + mask[yy * w + 2 * xx + 1] as u32 + 1) >> 1) as u8
                } else {
                    let mw = if interintra && !wedge_interintra { w } else { w * 2 };
                    let _ = mw;
                    ((mask[(2 * yy) * (w * 2) + 2 * xx] as u32
                        + mask[(2 * yy) * (w * 2) + 2 * xx + 1] as u32
                        + mask[(2 * yy + 1) * (w * 2) + 2 * xx] as u32
                        + mask[(2 * yy + 1) * (w * 2) + 2 * xx + 1] as u32
                        + 2)
                        >> 2) as u8
                };
                let pos = self.planes[plane].pos((dst_x + xx) as isize, (dst_y + yy) as isize);
                if interintra {
                    let pred0 = clip1(self.bit_depth, round2_i32(preds[0][yy * w + xx], inter_post_round));
                    let pred1 = self.planes[plane].data[pos] as i32;
                    let v = round2_i32(m as i32 * pred1 + (64 - m as i32) * pred0, 6);
                    self.planes[plane].data[pos] = v.clamp(0, (1 << self.bit_depth) - 1) as u16;
                } else {
                    let pred0 = preds[0][yy * w + xx];
                    let pred1 = preds[1][yy * w + xx];
                    let v = clip1(
                        self.bit_depth,
                        round2_i32(m as i32 * pred0 + (64 - m as i32) * pred1, 6 + inter_post_round),
                    );
                    self.planes[plane].data[pos] = v as u16;
                }
            }
        }
    }

    /// `distance weights process` (7.11.3.15).
    fn distance_weights(&mut self, cand_row: usize, cand_col: usize) {
        let mi = self.mi_idx(cand_row, cand_col);
        let mut dist = [0i32; 2];
        for ref_list in 0..2 {
            let h = self.order_hints[self.ref_frames[mi][ref_list] as usize] as u32;
            dist[ref_list] = clip3(
                0,
                MAX_FRAME_DISTANCE,
                get_relative_dist(self.seq, h, self.fh.order_hint as u32).abs(),
            );
        }
        let d0 = dist[1];
        let d1 = dist[0];
        let order = usize::from(d0 <= d1);
        let i;
        if d0 == 0 || d1 == 0 {
            i = 3;
        } else {
            let mut found = 3;
            for k in 0..3 {
                let c0 = QUANT_DIST_WEIGHT[k][order] as i32;
                let c1 = QUANT_DIST_WEIGHT[k][1 - order] as i32;
                let stop = if order != 0 { d0 * c0 > d1 * c1 } else { d0 * c0 < d1 * c1 };
                if stop {
                    found = k;
                    break;
                }
            }
            i = found;
        }
        self.fwd_weight = QUANT_DIST_LOOKUP[i][order] as u8;
        self.bck_weight = QUANT_DIST_LOOKUP[i][1 - order] as u8;
    }

    /// `overlapped motion compensation process` (7.11.3.9).
    fn predict_overlap(&mut self, plane: usize, w: usize, h: usize, inter_round0: u32, inter_round1: u32) -> Result<(), i32> {
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x as usize, self.subsampling_y as usize)
        };
        if self.avail_u && get_plane_residual_size(self.mi_size, plane) >= BLOCK_8X8 {
            let w4 = bw4(self.mi_size);
            let mut x4 = self.mi_col;
            let mut n_count = 0;
            let n_limit = 4.min(MI_WIDTH_LOG2[self.mi_size] as usize);
            while n_count < n_limit && x4 < self.mi_cols.min(self.mi_col + w4) {
                let cand_row = self.mi_row - 1;
                let cand_col = x4 | 1;
                let cand_sz = self.mi_sizes[self.mi_idx(cand_row, cand_col)] as usize;
                let step4 = clip3(2, 16, bw4(cand_sz) as i32) as usize;
                if self.ref_frames[self.mi_idx(cand_row, cand_col)][0] > INTRA_FRAME {
                    n_count += 1;
                    let pred_w = w.min((step4 * MI_SIZE) >> sub_x);
                    let pred_h = (h >> 1).min(32 >> sub_y);
                    let mask = obmc_mask(pred_h);
                    self.predict_overlap_region(
                        plane, x4, self.mi_row, pred_w, pred_h, 0, cand_row, cand_col, &mask,
                        inter_round0, inter_round1,
                    )?;
                }
                x4 += step4;
            }
        }
        if self.avail_l {
            let h4 = bh4(self.mi_size);
            let mut y4 = self.mi_row;
            let mut n_count = 0;
            let n_limit = 4.min(MI_HEIGHT_LOG2[self.mi_size] as usize);
            while n_count < n_limit && y4 < self.mi_rows.min(self.mi_row + h4) {
                let cand_col = self.mi_col - 1;
                let cand_row = y4 | 1;
                let cand_sz = self.mi_sizes[self.mi_idx(cand_row, cand_col)] as usize;
                let step4 = clip3(2, 16, bh4(cand_sz) as i32) as usize;
                if self.ref_frames[self.mi_idx(cand_row, cand_col)][0] > INTRA_FRAME {
                    n_count += 1;
                    let pred_w = (w >> 1).min(32 >> sub_x);
                    let pred_h = h.min((step4 * MI_SIZE) >> sub_y);
                    let mask = obmc_mask(pred_w);
                    self.predict_overlap_region(
                        plane, self.mi_col, y4, pred_w, pred_h, 1, cand_row, cand_col, &mask,
                        inter_round0, inter_round1,
                    )?;
                }
                y4 += step4;
            }
        }
        Ok(())
    }

    /// The `predict_overlap` body: predict with the neighbor MV and blend.
    #[allow(clippy::too_many_arguments)]
    fn predict_overlap_region(
        &mut self,
        plane: usize,
        x4: usize,
        y4: usize,
        pred_w: usize,
        pred_h: usize,
        pass: usize,
        cand_row: usize,
        cand_col: usize,
        mask: &[u8],
        inter_round0: u32,
        inter_round1: u32,
    ) -> Result<(), i32> {
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x as usize, self.subsampling_y as usize)
        };
        let mv = self.mvs[self.mi_idx(cand_row, cand_col)][0];
        let ref_idx = self.ref_slot(self.ref_frames[self.mi_idx(cand_row, cand_col)][0])?;
        let pred_x = (x4 * 4) >> sub_x;
        let pred_y = (y4 * 4) >> sub_y;
        let (start_x, start_y, step_x, step_y) = self.mv_scaling(plane, ref_idx, pred_x, pred_y, mv)?;
        let mut obmc_pred = vec![0i32; pred_w * pred_h];
        self.block_inter_prediction(
            plane, ref_idx, start_x, start_y, step_x, step_y, pred_w, pred_h, cand_row, cand_col,
            inter_round0, inter_round1, &mut obmc_pred,
        )?;
        for i in 0..pred_h {
            for j in 0..pred_w {
                let cur = self.planes[plane].at((pred_x + j) as isize, (pred_y + i) as isize) as i32;
                let m = if pass == 0 { mask[i] } else { mask[j] } as i32;
                let v = round2_i32(m * cur + (64 - m) * clip1(self.bit_depth, obmc_pred[i * pred_w + j]), 6);
                *self.planes[plane].at_mut((pred_x + j) as isize, (pred_y + i) as isize) = v as u16;
            }
        }
        Ok(())
    }

    /// `palette prediction process` (section 7.11.4).
    fn predict_palette(&mut self, plane: usize, start_x: usize, start_y: usize, x: usize, y: usize, tx_sz: usize) {
        let w = tx_width(tx_sz);
        let h = tx_height(tx_sz);
        let palette = if plane == 0 {
            self.palette_colors_y
        } else if plane == 1 {
            self.palette_colors_u
        } else {
            self.palette_colors_v
        };
        let map_w = if plane == 0 {
            block_width(self.mi_size)
        } else {
            self.color_map_uv_w
        };
        let map = if plane == 0 {
            std::mem::take(&mut self.color_map_y)
        } else {
            std::mem::take(&mut self.color_map_uv)
        };
        for i in 0..h {
            for j in 0..w {
                let idx = map[(y * 4 + i) * map_w + x * 4 + j] as usize;
                *self.planes[plane].at_mut((start_x + j) as isize, (start_y + i) as isize) =
                    palette[idx];
            }
        }
        if plane == 0 {
            self.color_map_y = map;
        } else {
            self.color_map_uv = map;
        }
    }

    /// `predict chroma from luma process` (section 7.11.5).
    fn predict_chroma_from_luma(&mut self, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) {
        let w = tx_width(tx_sz);
        let h = tx_height(tx_sz);
        let sub_x = self.subsampling_x as usize;
        let sub_y = self.subsampling_y as usize;
        let alpha = if plane == 1 { self.cfl_alpha_u } else { self.cfl_alpha_v } as i32;
        let mut l = vec![0i32; w * h];
        let mut luma_avg = 0i32;
        for i in 0..h {
            let mut luma_y = (start_y + i) << sub_y;
            luma_y = luma_y.min(self.max_luma_h - (1 << sub_y));
            for j in 0..w {
                let mut luma_x = (start_x + j) << sub_x;
                luma_x = luma_x.min(self.max_luma_w - (1 << sub_x));
                let mut t = 0i32;
                for dy in 0..=sub_y {
                    for dx in 0..=sub_x {
                        t += self.planes[0].at((luma_x + dx) as isize, (luma_y + dy) as isize) as i32;
                    }
                }
                let v = t << (3 - sub_x - sub_y);
                l[i * w + j] = v;
                luma_avg += v;
            }
        }
        luma_avg = round2_i32(luma_avg, (tx_wlog2(tx_sz) + tx_hlog2(tx_sz)) as u32);
        for i in 0..h {
            for j in 0..w {
                let dc = self.planes[plane].at((start_x + j) as isize, (start_y + i) as isize) as i32;
                let scaled = round2_signed_i32(alpha * (l[i * w + j] - luma_avg), 6);
                *self.planes[plane].at_mut((start_x + j) as isize, (start_y + i) as isize) =
                    clip1(self.bit_depth, dc + scaled) as u16;
            }
        }
    }
}

/// `get_obmc_mask( length )`.
fn obmc_mask(length: usize) -> &'static [u8] {
    match length {
        2 => &OBMC_MASK_2,
        4 => &OBMC_MASK_4,
        8 => &OBMC_MASK_8,
        16 => &OBMC_MASK_16,
        _ => &OBMC_MASK_32,
    }
}

/// `block_shape( bsize )` for wedge masks.
fn block_shape(bsize: usize) -> usize {
    let w4 = bw4(bsize);
    let h4 = bh4(bsize);
    if h4 > w4 {
        0
    } else if h4 < w4 {
        1
    } else {
        2
    }
}

/// The six master wedge masks [6][64][64], generated as specified.
fn master_masks() -> &'static [[[u8; MASK_MASTER_SIZE]; MASK_MASTER_SIZE]; 6] {
    use std::sync::OnceLock;
    static MASTER: OnceLock<[[[u8; MASK_MASTER_SIZE]; MASK_MASTER_SIZE]; 6]> = OnceLock::new();
    MASTER.get_or_init(|| {
        let mut mm = [[[0u8; MASK_MASTER_SIZE]; MASK_MASTER_SIZE]; 6];
        let w = MASK_MASTER_SIZE;
        let h = MASK_MASTER_SIZE;
        for j in 0..w {
            let mut shift = MASK_MASTER_SIZE / 4;
            let mut i = 0;
            while i < h {
                mm[WEDGE_OBLIQUE63 as usize][i][j] = WEDGE_MASTER_OBLIQUE_EVEN
                    [clip3(0, MASK_MASTER_SIZE as i32 - 1, j as i32 - shift as i32) as usize];
                shift -= 1;
                mm[WEDGE_OBLIQUE63 as usize][i + 1][j] = WEDGE_MASTER_OBLIQUE_ODD
                    [clip3(0, MASK_MASTER_SIZE as i32 - 1, j as i32 - shift as i32) as usize];
                mm[WEDGE_VERTICAL as usize][i][j] = WEDGE_MASTER_VERTICAL[j];
                mm[WEDGE_VERTICAL as usize][i + 1][j] = WEDGE_MASTER_VERTICAL[j];
                i += 2;
            }
        }
        for i in 0..h {
            for j in 0..w {
                let msk = mm[WEDGE_OBLIQUE63 as usize][i][j];
                mm[WEDGE_OBLIQUE27 as usize][j][i] = msk;
                mm[WEDGE_OBLIQUE117 as usize][i][w - 1 - j] = 64 - msk;
                mm[WEDGE_OBLIQUE153 as usize][w - 1 - j][i] = 64 - msk;
                mm[WEDGE_HORIZONTAL as usize][j][i] = mm[WEDGE_VERTICAL as usize][i][j];
            }
        }
        mm
    })
}

// ============================================================================
// Prediction driver (section 5.11.33 compute_prediction)
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// `compute_prediction( )` (section 5.11.33).
    fn compute_prediction(&mut self) -> Result<(), i32> {
        let sb_mask = if self.use_128x128_sb { 31 } else { 15 };
        let sub_block_mi_row = self.mi_row & sb_mask;
        let sub_block_mi_col = self.mi_col & sb_mask;
        let nplanes = 1 + 2 * usize::from(self.has_chroma);
        for plane in 0..nplanes {
            let plane_sz = get_plane_residual_size(self.mi_size, plane);
            let num4x4_w = bw4(plane_sz);
            let num4x4_h = bh4(plane_sz);
            let log2_w = MI_SIZE_LOG2 + MI_WIDTH_LOG2[plane_sz] as usize;
            let log2_h = MI_SIZE_LOG2 + MI_HEIGHT_LOG2[plane_sz] as usize;
            let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
            let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
            let base_x = (self.mi_col >> sub_x) * MI_SIZE;
            let base_y = (self.mi_row >> sub_y) * MI_SIZE;
            let cand_row = (self.mi_row >> sub_y) << sub_y;
            let cand_col = (self.mi_col >> sub_x) << sub_x;
            let is_inter_intra = self.is_inter != 0 && self.ref_frame[1] == INTRA_FRAME;
            if is_inter_intra {
                let mode = match self.interintra_mode {
                    II_DC_PRED => DC_PRED,
                    II_V_PRED => V_PRED,
                    II_H_PRED => H_PRED,
                    _ => SMOOTH_PRED,
                };
                let avail_l = if plane == 0 { self.avail_l } else { self.avail_lchroma };
                let avail_u = if plane == 0 { self.avail_u } else { self.avail_uchroma };
                let have_top = self.block_decoded(
                    plane,
                    (sub_block_mi_row >> sub_y) as isize - 1,
                    (sub_block_mi_col >> sub_x) as isize + num4x4_w as isize,
                ) != 0;
                let have_left = self.block_decoded(
                    plane,
                    (sub_block_mi_row >> sub_y) as isize + num4x4_h as isize,
                    (sub_block_mi_col >> sub_x) as isize - 1,
                ) != 0;
                self.predict_intra(
                    plane, base_x, base_y, avail_l, avail_u, have_top, have_left, mode, log2_w,
                    log2_h,
                );
            }
            if self.is_inter != 0 {
                let mut pred_w = block_width(self.mi_size) >> sub_x;
                let mut pred_h = block_height(self.mi_size) >> sub_y;
                let mut some_use_intra = false;
                for r in 0..(num4x4_h << sub_y) {
                    for c in 0..(num4x4_w << sub_x) {
                        if self.ref_frames[self.mi_idx(cand_row + r, cand_col + c)][0] == INTRA_FRAME {
                            some_use_intra = true;
                        }
                    }
                }
                let mut cand_row = cand_row;
                let mut cand_col = cand_col;
                if some_use_intra {
                    pred_w = num4x4_w * 4;
                    pred_h = num4x4_h * 4;
                    cand_row = self.mi_row;
                    cand_col = self.mi_col;
                }
                let mut r = 0;
                let mut yy = 0;
                while yy < num4x4_h * 4 {
                    let mut c = 0;
                    let mut xx = 0;
                    while xx < num4x4_w * 4 {
                        self.predict_inter(
                            plane,
                            base_x + xx,
                            base_y + yy,
                            pred_w,
                            pred_h,
                            cand_row + r,
                            cand_col + c,
                        )?;
                        c += 1;
                        xx += pred_w;
                    }
                    r += 1;
                    yy += pred_h;
                }
            }
        }
        Ok(())
    }
}
// ============================================================================
// Frame setup (av1dec.c get_current_frame helpers + section 7.2)
// ============================================================================

/// `inverse_recenter` on the raw global-motion subexp values (av1dec.c).
fn inverse_recenter_gm(r: i32, v: u32) -> u32 {
    if v > 2 * r as u32 {
        v
    } else if v & 1 != 0 {
        (r as u32) - ((v + 1) >> 1)
    } else {
        (r as u32) + (v >> 1)
    }
}

/// `decode_unsigned_subexp_with_ref` (av1dec.c).
fn decode_unsigned_subexp_with_ref(sub_exp: u32, mx: i32, r: i32) -> u32 {
    if (r << 1) <= mx {
        inverse_recenter_gm(r, sub_exp)
    } else {
        (mx - 1) as u32 - inverse_recenter_gm(mx - 1 - r, sub_exp)
    }
}

/// `decode_signed_subexp_with_ref` (av1dec.c).
fn decode_signed_subexp_with_ref(sub_exp: u32, low: i32, high: i32, r: i32) -> i32 {
    let x = decode_unsigned_subexp_with_ref(sub_exp, high - low, r - low);
    x as i32 + low
}

impl<'a> FrameDecode<'a> {
    /// `read_global_param` (av1dec.c).
    fn read_global_param(
        &mut self,
        warp_type: u8,
        rf: usize,
        idx: usize,
        prev_gm_param: i32,
    ) {
        let mut abs_bits = AV1_GM_ABS_ALPHA_BITS;
        let mut prec_bits = AV1_GM_ALPHA_PREC_BITS;
        if idx < 2 {
            if warp_type == AV1_WARP_MODEL_TRANSLATION {
                let hp = u32::from(self.fh.allow_high_precision_mv == 0);
                abs_bits = AV1_GM_ABS_TRANS_ONLY_BITS - hp;
                prec_bits = AV1_GM_TRANS_ONLY_PREC_BITS - hp;
            } else {
                abs_bits = AV1_GM_ABS_TRANS_BITS;
                prec_bits = AV1_GM_TRANS_PREC_BITS;
            }
        }
        let round = if idx % 3 == 2 { 1 << AV1_WARPEDMODEL_PREC_BITS } else { 0 };
        let prec_diff = AV1_WARPEDMODEL_PREC_BITS as u32 - prec_bits;
        let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
        let mx = 1i32 << abs_bits;
        let r = (prev_gm_param >> prec_diff) - sub;
        let v = decode_signed_subexp_with_ref(
            self.fh.gm_params[rf][idx],
            -mx,
            mx + 1,
            r,
        );
        self.gm_params[rf][idx] = (v << prec_diff) + round;
    }

    /// `global_motion_params` (av1dec.c).
    fn setup_global_motion(&mut self) {
        for rf in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
            self.gm_type[rf] = AV1_WARP_MODEL_IDENTITY;
            for i in 0..6 {
                self.gm_params[rf][i] = if i % 3 == 2 { 1 << AV1_WARPEDMODEL_PREC_BITS } else { 0 };
            }
        }
        if self.fh.frame_type == AV1_FRAME_KEY || self.fh.frame_type == AV1_FRAME_INTRA_ONLY {
            return;
        }
        for rf in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
            let warp_type = if self.fh.is_global[rf] != 0 {
                if self.fh.is_rot_zoom[rf] != 0 {
                    AV1_WARP_MODEL_ROTZOOM
                } else if self.fh.is_translation[rf] != 0 {
                    AV1_WARP_MODEL_TRANSLATION
                } else {
                    AV1_WARP_MODEL_AFFINE
                }
            } else {
                AV1_WARP_MODEL_IDENTITY
            };
            self.gm_type[rf] = warp_type;
            let primary = self.fh.primary_ref_frame as usize;
            let prev = |idx: usize, s: &Self| -> i32 {
                if primary == AV1_PRIMARY_REF_NONE {
                    s.gm_params[rf][idx]
                } else {
                    let prev_frame = s.fh.ref_frame_idx[primary] as usize;
                    s.refs[prev_frame]
                        .frame
                        .as_ref()
                        .map(|f| f.gm_params[rf][idx])
                        .unwrap_or(if idx % 3 == 2 { 1 << AV1_WARPEDMODEL_PREC_BITS } else { 0 })
                }
            };
            if warp_type >= AV1_WARP_MODEL_ROTZOOM {
                let p2 = prev(2, self);
                let p3 = prev(3, self);
                self.read_global_param(warp_type, rf, 2, p2);
                self.read_global_param(warp_type, rf, 3, p3);
                if warp_type == AV1_WARP_MODEL_AFFINE {
                    let p4 = prev(4, self);
                    let p5 = prev(5, self);
                    self.read_global_param(warp_type, rf, 4, p4);
                    self.read_global_param(warp_type, rf, 5, p5);
                } else {
                    self.gm_params[rf][4] = -self.gm_params[rf][3];
                    self.gm_params[rf][5] = self.gm_params[rf][2];
                }
            }
            if warp_type >= AV1_WARP_MODEL_TRANSLATION {
                let p0 = prev(0, self);
                let p1 = prev(1, self);
                self.read_global_param(warp_type, rf, 0, p0);
                self.read_global_param(warp_type, rf, 1, p1);
            }
            if warp_type <= AV1_WARP_MODEL_AFFINE {
                let (valid, ..) = self.setup_shear(self.gm_params[rf]);
                self.gm_invalid[rf] = u8::from(!valid);
            }
        }
    }

    /// `skip_mode_params` (av1dec.c): sets SkipModeFrame[].
    fn setup_skip_mode(&mut self) {
        self.skip_mode_frame_idx = [0; 2];
        let fh = self.fh;
        if fh.frame_type == AV1_FRAME_KEY
            || fh.frame_type == AV1_FRAME_INTRA_ONLY
            || fh.reference_select == 0
            || self.seq.enable_order_hint == 0
        {
            return;
        }
        let mut forward_idx: i32 = -1;
        let mut backward_idx: i32 = -1;
        let mut forward_hint = 0u32;
        let mut backward_hint = 0u32;
        for i in 0..AV1_REFS_PER_FRAME {
            let Some(r) = self.refs[fh.ref_frame_idx[i] as usize].frame.as_ref() else { return };
            let ref_hint = r.order_hint as u32;
            let dist = get_relative_dist(self.seq, ref_hint, fh.order_hint as u32);
            if dist < 0 {
                if forward_idx < 0 || get_relative_dist(self.seq, ref_hint, forward_hint) > 0 {
                    forward_idx = i as i32;
                    forward_hint = ref_hint;
                }
            } else if dist > 0 && (backward_idx < 0 || get_relative_dist(self.seq, ref_hint, backward_hint) < 0) {
                backward_idx = i as i32;
                backward_hint = ref_hint;
            }
        }
        if forward_idx < 0 {
            return;
        }
        if backward_idx >= 0 {
            self.skip_mode_frame_idx[0] = (AV1_REF_FRAME_LAST as u8) + forward_idx.min(backward_idx) as u8;
            self.skip_mode_frame_idx[1] = (AV1_REF_FRAME_LAST as u8) + forward_idx.max(backward_idx) as u8;
            return;
        }
        let mut second_forward_idx: i32 = -1;
        let mut second_forward_hint = 0u32;
        for i in 0..AV1_REFS_PER_FRAME {
            let Some(r) = self.refs[fh.ref_frame_idx[i] as usize].frame.as_ref() else { return };
            let ref_hint = r.order_hint as u32;
            if get_relative_dist(self.seq, ref_hint, forward_hint) < 0
                && (second_forward_idx < 0
                    || get_relative_dist(self.seq, ref_hint, second_forward_hint) > 0)
            {
                second_forward_idx = i as i32;
                second_forward_hint = ref_hint;
            }
        }
        if second_forward_idx < 0 {
            return;
        }
        self.skip_mode_frame_idx[0] = (AV1_REF_FRAME_LAST as u8) + forward_idx.min(second_forward_idx) as u8;
        self.skip_mode_frame_idx[1] = (AV1_REF_FRAME_LAST as u8) + forward_idx.max(second_forward_idx) as u8;
    }


    /// `load_grain_params` (av1dec.c).
    fn load_grain_params(&mut self, cur_grain: &FilmGrainParams) {
        if cur_grain.apply_grain == 0 {
            return;
        }
        if cur_grain.update_grain != 0 {
            self.film_grain = cur_grain.clone();
            return;
        }
        let src = self.refs[cur_grain.film_grain_params_ref_idx as usize]
            .frame
            .as_ref()
            .map(|f| f.film_grain.clone())
            .unwrap_or_default();
        self.film_grain = src;
        self.film_grain.grain_seed = cur_grain.grain_seed;
    }
}

// ============================================================================
// Frame decoding driver (section 7.2)
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// Create the decoding state for one frame.
    #[allow(clippy::too_many_lines)]
    pub fn create(
        seq: &'a SequenceHeader,
        fh: &'a FrameHeader,
        refs: &'a [RefSlot; AV1_NUM_REF_FRAMES],
        cbs: &CbsAv1Context,
    ) -> Result<Self, i32> {
        let bit_depth = cbs.bit_depth;
        let cc = &seq.color_config;
        let num_planes = cbs.num_planes as usize;
        // Output support is limited to 4:2:0 at 8/10 bits (see the feature
        // matrix in the module documentation).
        if cc.subsampling_x != 1 || cc.subsampling_y != 1 || num_planes != 3 || bit_depth > 10 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let frame_width = cbs.frame_width as usize;
        let upscaled_width = cbs.upscaled_width as usize;
        let frame_height = cbs.frame_height as usize;
        let mi_cols = mi_dim(frame_width);
        let mi_rows = mi_dim(frame_height);
        if fh.using_qmatrix != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let sb_size4 = if seq.use_128x128_superblock != 0 { 32 } else { 16 };
        let mi_stride = mi_cols.div_ceil(sb_size4) * sb_size4;
        let mi_rows_alloc = mi_rows.div_ceil(sb_size4) * sb_size4;
        let n_mi = mi_stride * mi_rows_alloc;
        let frame_is_intra = fh.frame_type == AV1_FRAME_KEY || fh.frame_type == AV1_FRAME_INTRA_ONLY;

        // Segmentation parameters.
        let seg_enabled = fh.segmentation_enabled != 0;
        let mut seg_feature_enabled = [[0u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS];
        let mut seg_feature_value = [[0i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS];
        for i in 0..AV1_MAX_SEGMENTS {
            for j in 0..AV1_SEG_LVL_MAX {
                if seg_enabled {
                    seg_feature_enabled[i][j] = fh.feature_enabled[i][j];
                    seg_feature_value[i][j] = fh.feature_value[i][j];
                }
            }
        }
        let mut last_active_seg_id = 0u8;
        for i in 0..AV1_MAX_SEGMENTS {
            for j in 0..AV1_SEG_LVL_MAX {
                if seg_feature_enabled[i][j] != 0 {
                    last_active_seg_id = i as u8;
                }
            }
        }

        // CDF initialization: when a primary reference exists the CDFs are
        // loaded from it (load_cdfs); coefficient CDFs are then reset only
        // when there is no primary reference (init_coeff_cdfs).
        let primary = fh.primary_ref_frame as usize;
        let mut cdfs = if primary != AV1_PRIMARY_REF_NONE {
            let idx = fh.ref_frame_idx[primary] as usize;
            let src = refs[idx].cdfs.as_ref().ok_or(AVERROR_INVALIDDATA)?;
            let mut n = CdfState::new();
            n.load_from(src);
            n
        } else {
            CdfState::new()
        };
        let q_ctx = match fh.base_q_idx {
            0..=20 => 0usize,
            21..=60 => 1,
            61..=120 => 2,
            _ => 3,
        };
        if primary == AV1_PRIMARY_REF_NONE {
            cdfs.reset_coeff(q_ctx);
        }

        let use_128x128_sb = seq.use_128x128_superblock != 0;
        let sb_size4 = if use_128x128_sb { 32 } else { 16 };
        let bd_stride = sb_size4 + 2;
        let mut fd = FrameDecode {
            seq,
            fh,
            refs,
            bit_depth,
            subsampling_x: cc.subsampling_x,
            subsampling_y: cc.subsampling_y,
            num_planes,
            mi_cols,
            mi_rows,
            mi_stride,
            mi_rows_alloc,
            frame_width,
            upscaled_width,
            frame_height,
            use_128x128_sb,
            sb_size4,
            frame_is_intra,
            lossless: false,
            coded_lossless: cbs.coded_lossless,
            cdfs,
            base_cdfs: CdfState::new(),
            saved_cdfs: None,
            mi_sizes: vec![0; n_mi],
            y_modes: vec![0; n_mi],
            mode_ctxs: vec![0; n_mi],
            uv_modes: vec![0; n_mi],
            ref_frames: vec![[INTRA_FRAME, NONE_FRAME]; n_mi],
            mvs: vec![[[0, 0]; 2]; n_mi],
            interp_filters: vec![[EIGHTTAP, EIGHTTAP]; n_mi],
            palette_sizes: vec![[0, 0]; n_mi],
            palette_colors: vec![[[0; 8]; 2]; n_mi],
            is_inters: vec![0; n_mi],
            skip_modes: vec![0; n_mi],
            skips: vec![0; n_mi],
            tx_sizes: vec![0; n_mi],
            tx_types: vec![0; n_mi],
            loopfilter_tx_sizes: [
                vec![0; n_mi],
                vec![0; ((mi_cols + 1) >> 1) * ((mi_rows + 1) >> 1)],
                vec![0; ((mi_cols + 1) >> 1) * ((mi_rows + 1) >> 1)],
            ],
            lf_stride: [mi_cols, (mi_cols + 1) >> 1, (mi_cols + 1) >> 1],
            max_luma_w: 0,
            max_luma_h: 0,
            last_quant: Vec::new(),
            segment_ids: vec![0; n_mi],
            delta_lfs: vec![[0; FRAME_LF_COUNT]; n_mi],
            comp_group_idxs: vec![0; n_mi],
            compound_idxs: vec![0; n_mi],
            cfl_alphas: vec![[0; 2]; n_mi],
            cdef_indices: vec![-1; mi_cols.div_ceil(16) * mi_rows.div_ceil(16)],
            cdef_cols: mi_cols.div_ceil(16),
            cdef_rows: mi_rows.div_ceil(16),
            lr_type_map: [Vec::new(), Vec::new(), Vec::new()],
            lr_wiener: [Vec::new(), Vec::new(), Vec::new()],
            lr_sgr_set: [Vec::new(), Vec::new(), Vec::new()],
            lr_sgr_xqd: [Vec::new(), Vec::new(), Vec::new()],
            lr_unit_size: [0; 2],
            lr_unit_rows: [0; 3],
            lr_unit_cols: [0; 3],
            ref_lr_wiener: [[3, -7, 15]; 2],
            ref_sgr_xqd: [-32, 31],
            above_level: [vec![0; mi_stride], vec![0; mi_stride], vec![0; mi_stride]],
            left_level: [vec![0; mi_rows_alloc], vec![0; mi_rows_alloc], vec![0; mi_rows_alloc]],
            above_dc: [vec![0; mi_stride], vec![0; mi_stride], vec![0; mi_stride]],
            left_dc: [vec![0; mi_rows_alloc], vec![0; mi_rows_alloc], vec![0; mi_rows_alloc]],
            above_seg_pred: vec![0; mi_stride],
            left_seg_pred: vec![0; mi_rows_alloc],
            block_decoded: [vec![0; bd_stride * bd_stride], vec![0; bd_stride * bd_stride], vec![0; bd_stride * bd_stride]],
            bd_stride,
            planes: [
                Plane::new(frame_width, frame_height),
                Plane::new((frame_width + 1) >> 1, (frame_height + 1) >> 1),
                Plane::new((frame_width + 1) >> 1, (frame_height + 1) >> 1),
            ],
            mi_row: 0,
            mi_col: 0,
            mi_size: 0,
            has_chroma: false,
            avail_u: false,
            avail_l: false,
            avail_uchroma: false,
            avail_lchroma: false,
            current_qindex: fh.base_q_idx as i32,
            current_delta_lf: [0; FRAME_LF_COUNT],
            read_deltas: false,
            segment_id: 0,
            lossless_block: false,
            skip: 0,
            skip_mode: 0,
            is_inter: 0,
            use_intrabc: 0,
            y_mode: 0,
            uv_mode: 0,
            angle_delta_y: 0,
            angle_delta_uv: 0,
            filter_intra_mode: 0,
            use_filter_intra: 0,
            palette_size_y: 0,
            palette_size_uv: 0,
            palette_colors_y: [0; 8],
            palette_colors_u: [0; 8],
            palette_colors_v: [0; 8],
            color_map_y: Vec::new(),
            color_map_uv: Vec::new(),
            color_map_uv_w: 0,
            tx_size: 0,
            inter_tx_sizes: vec![0; n_mi],
            ref_frame: [INTRA_FRAME, NONE_FRAME],
            y_mode_inter: 0,
            motion_mode: 0,
            compound_type: 0,
            comp_group_idx: 0,
            compound_idx: 0,
            interp_filter: [EIGHTTAP, EIGHTTAP],
            wedge_index: 0,
            wedge_sign: 0,
            wedge_mask_cache: Vec::new(),
            wedge_mask_w: 0,
            wedge_mask_h: 0,
            fwd_weight: 0,
            bck_weight: 0,
            interintra_mode: 0,
            interintra_type: 0,
            cfl_alpha_sign: 0,
            cfl_alpha_u: 0,
            cfl_alpha_v: 0,
            ref_mv_idx: 0,
            block_mvs: [[0; 2]; 2],
            pred_mv: [[0; 2]; 2],
            mask_type: 0,
            lossless_array: [false; AV1_MAX_SEGMENTS],
            delta_q_present: fh.delta_q_present != 0,
            base_q_idx: fh.base_q_idx as i32,
            seg_enabled,
            seg_feature_enabled,
            seg_feature_value,
            last_active_seg_id,
            prev_segment_ids: None,
            gm_type: [0; AV1_TOTAL_REFS_PER_FRAME],
            gm_params: [[0; 6]; AV1_TOTAL_REFS_PER_FRAME],
            gm_invalid: [0; AV1_TOTAL_REFS_PER_FRAME],
            skip_mode_frame_idx: [0; 2],
            ref_frame_sign_bias: cbs.ref_frame_sign_bias,
            order_hints: cbs.order_hints,
            ref_order_hints: fh.ref_order_hint,
            film_grain: FilmGrainParams::default(),
            force_integer_mv: fh.force_integer_mv != 0
                || fh.frame_type == AV1_FRAME_KEY
                || fh.frame_type == AV1_FRAME_INTRA_ONLY,
            ref_mv_field: None,
            motion_field: None,
            mf_cols: mi_cols >> 1,
            mf_rows: mi_rows >> 1,
            ref_mv_stack: Vec::new(),
            num_mv_found: 0,
            global_mvs: [[0; 2]; 2],
            tile_mi_row_start: 0,
            tile_mi_row_end: 0,
            tile_mi_col_start: 0,
            tile_mi_col_end: 0,
        };

        // LosslessArray per segment (section 5.11).
        for i in 0..AV1_MAX_SEGMENTS {
            let qindex = fd.get_qindex(true, i);
            fd.lossless_array[i] = qindex == 0
                && fh.delta_q_y_dc == 0
                && fh.delta_q_u_ac == 0
                && fh.delta_q_u_dc == 0
                && fh.delta_q_v_ac == 0
                && fh.delta_q_v_dc == 0;
        }

        // Previous segmentation map (temporal prediction source).
        if primary != AV1_PRIMARY_REF_NONE {
            fd.prev_segment_ids = refs[fh.ref_frame_idx[primary] as usize].seg_map.clone();
        }

        // Global motion, skip mode and film grain parameters.
        fd.setup_global_motion();
        fd.setup_skip_mode();
        let grain = fh.film_grain.clone();
        fd.load_grain_params(&grain);

        // Loop restoration unit sizes (section 6.10.15).
        let lr0 = 256usize >> (2 - (fh.lr_unit_shift as usize).min(2));
        let lr_uv = if cc.subsampling_x != 0 && cc.subsampling_y != 0 {
            lr0 >> fh.lr_uv_shift
        } else {
            lr0
        };
        fd.lr_unit_size = [lr0, lr_uv];
        for plane in 0..3 {
            let us = fd.lr_unit_size[usize::from(plane > 0)];
            let sw = if plane > 0 { cc.subsampling_x as usize } else { 0 };
            let sh = if plane > 0 { cc.subsampling_y as usize } else { 0 };
            fd.lr_unit_rows[plane] = count_units_in_frame(us, round2_usize(frame_height, sh));
            fd.lr_unit_cols[plane] = count_units_in_frame(us, round2_usize(upscaled_width, sw));
            let n = fd.lr_unit_rows[plane] * fd.lr_unit_cols[plane];
            fd.lr_type_map[plane] = vec![0; n];
            fd.lr_wiener[plane] = vec![[0; 6]; n];
            fd.lr_sgr_set[plane] = vec![0; n];
            fd.lr_sgr_xqd[plane] = vec![[0; 2]; n];
        }
        fd.motion_field_estimation();
        Ok(fd)
    }
}

// ============================================================================
// Post filters: loop filter (7.14), CDEF (7.15), upscaling (7.16), LR (7.17)
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// The tile bounds that were active when MiSizes[ r ][ c ] was written.
    fn tile_bounds_for(&self, r: usize, c: usize) -> (usize, usize, usize, usize) {
        let sb_shift = if self.use_128x128_sb { 5 } else { 4 };
        let sb_r = r >> sb_shift;
        let sb_c = c >> sb_shift;
        let mut tr = 0;
        let mut off = 0;
        for i in 0..self.fh.tile_rows as usize {
            let hgt = self.fh.height_in_sbs_minus_1[i] as usize + 1;
            if sb_r >= off && sb_r < off + hgt {
                tr = i;
                break;
            }
            off += hgt;
        }
        let mut tc = 0;
        let mut off = 0;
        for i in 0..self.fh.tile_cols as usize {
            let wid = self.fh.width_in_sbs_minus_1[i] as usize + 1;
            if sb_c >= off && sb_c < off + wid {
                tc = i;
                break;
            }
            off += wid;
        }
        let row_start = self.fh.tile_start_row_sb[tr] as usize * self.sb_size4;
        let row_end = (self.fh.tile_start_row_sb[tr] as usize
            + self.fh.height_in_sbs_minus_1[tr] as usize + 1) * self.sb_size4;
        let col_start = self.fh.tile_start_col_sb[tc] as usize * self.sb_size4;
        let col_end = (self.fh.tile_start_col_sb[tc] as usize
            + self.fh.width_in_sbs_minus_1[tc] as usize + 1) * self.sb_size4;
        (row_start, row_end.min(self.mi_rows), col_start, col_end.min(self.mi_cols))
    }

    /// `loop filter process` driver (section 7.14.1).
    fn loop_filter_frame(&mut self) {
        // The reference decoder treats a zero base luma level as "no
        // filtering", ignoring per-reference deltas.
        if self.fh.loop_filter_level[0] == 0 && self.fh.loop_filter_level[1] == 0 {
            return;
        }
        for plane in 0..self.num_planes {
            if plane == 0 || self.fh.loop_filter_level[1 + plane] != 0 {
                for pass in 0..2 {
                    let row_step = if plane == 0 { 1 } else { 1 << self.subsampling_y };
                    let col_step = if plane == 0 { 1 } else { 1 << self.subsampling_x };
                    let mut row = 0;
                    while row < self.mi_rows {
                        let mut col = 0;
                        while col < self.mi_cols {
                            self.loop_filter_edge(plane, pass, row, col);
                            col += col_step;
                        }
                        row += row_step;
                    }
                }
            }
        }
    }

    /// `edge loop filter process` (section 7.14.2).
    fn loop_filter_edge(&mut self, plane: usize, pass: usize, mut row: usize, mut col: usize) {
        let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
        let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
        let (dx, dy) = if pass == 0 { (1usize, 0usize) } else { (0, 1) };
        let x = col * MI_SIZE;
        let y = row * MI_SIZE;
        row |= sub_y;
        col |= sub_x;
        let on_screen = x < self.frame_width
            && y < self.frame_height
            && !(pass == 0 && x == 0)
            && !(pass == 1 && y == 0);
        if !on_screen {
            return;
        }
        let xp = x >> sub_x;
        let yp = y >> sub_y;
        let prev_row = (row as isize - (dy << sub_y) as isize) as usize;
        let prev_col = (col as isize - (dx << sub_x) as isize) as usize;

        let mi = self.mi_idx(row, col);
        let mi_size = self.mi_sizes[mi] as usize;
        let lf_stride = self.lf_stride[plane];
        let tx_sz = self.loopfilter_tx_sizes[plane][(row >> sub_y) * lf_stride + (col >> sub_x)] as usize;
        let plane_size = get_plane_residual_size(mi_size, plane);
        let skip = self.skips[mi];
        let is_intra = self.ref_frames[mi][0] <= INTRA_FRAME;
        let prev_tx_sz = self.loopfilter_tx_sizes[plane]
            [(prev_row >> sub_y) * lf_stride + (prev_col >> sub_x)] as usize;

        let is_block_edge = if pass == 0 {
            xp % block_width(plane_size) == 0
        } else {
            yp % block_height(plane_size) == 0
        };
        let is_tx_edge = if pass == 0 {
            xp % tx_width(tx_sz) == 0
        } else {
            yp % tx_height(tx_sz) == 0
        };
        let apply_filter = is_tx_edge && (is_block_edge || skip == 0 || is_intra);

        let filter_size = Self::filter_size(tx_sz, prev_tx_sz, pass, plane);
        let (mut lvl, mut limit, mut blimit, mut thresh) =
            self.adaptive_filter_strength(row, col, plane, pass);
        if lvl == 0 {
            let t = self.adaptive_filter_strength(prev_row, prev_col, plane, pass);
            lvl = t.0;
            limit = t.1;
            blimit = t.2;
            thresh = t.3;
        }
        if apply_filter && lvl > 0 {
            for i in 0..MI_SIZE {
                self.sample_filter(xp + dy * i, yp + dx * i, plane, limit, blimit, thresh, dx, dy, filter_size);
            }
        }
    }

    /// `filter size process` (section 7.14.3).
    fn filter_size(tx_sz: usize, prev_tx_sz: usize, pass: usize, plane: usize) -> usize {
        let base_size = if pass == 0 {
            tx_width(prev_tx_sz).min(tx_width(tx_sz))
        } else {
            tx_height(prev_tx_sz).min(tx_height(tx_sz))
        };
        if plane == 0 {
            base_size.min(16)
        } else {
            base_size.min(8)
        }
    }

    /// `adaptive filter strength process` (section 7.14.4).
    fn adaptive_filter_strength(&self, row: usize, col: usize, plane: usize, pass: usize) -> (i32, i32, i32, i32) {
        let mi = self.mi_idx(row, col);
        let segment = self.segment_ids[mi] as usize;
        let rf = self.ref_frames[mi][0];
        let mode = self.y_modes[mi];
        let mode_type = usize::from(mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV);
        let delta_lf = if self.fh.delta_lf_multi == 0 {
            self.delta_lfs[mi][0] as i32
        } else {
            let idx = if plane == 0 { pass } else { plane + 1 };
            self.delta_lfs[mi][idx] as i32
        };
        let lvl = self.adaptive_filter_strength_selection(segment, rf, mode_type, delta_lf, plane, pass);
        let shift = if self.fh.loop_filter_sharpness > 4 {
            2
        } else if self.fh.loop_filter_sharpness > 0 {
            1
        } else {
            0
        };
        let limit = if self.fh.loop_filter_sharpness > 0 {
            clip3(1, 9 - self.fh.loop_filter_sharpness as i32, lvl >> shift)
        } else {
            (lvl >> shift).max(1)
        };
        let blimit = 2 * (lvl + 2) + limit;
        let thresh = lvl >> 4;
        (lvl, limit, blimit, thresh)
    }

    /// `adaptive filter strength selection process` (section 7.14.5).
    fn adaptive_filter_strength_selection(
        &self,
        segment: usize,
        rf: i8,
        mode_type: usize,
        delta_lf: i32,
        plane: usize,
        pass: usize,
    ) -> i32 {
        let i = if plane == 0 { pass } else { plane + 1 };
        let mut lvl_seg = clip3(
            0,
            MAX_LOOP_FILTER,
            delta_lf + self.fh.loop_filter_level[i] as i32,
        );
        let feature = AV1_SEG_LVL_ALT_LF_Y_V + i;
        if self.seg_enabled && self.seg_feature_enabled[segment][feature] != 0 {
            lvl_seg += self.seg_feature_value[segment][feature] as i32;
            lvl_seg = clip3(0, MAX_LOOP_FILTER, lvl_seg);
        }
        if self.fh.loop_filter_delta_enabled != 0 {
            let n_shift = lvl_seg >> 5;
            if rf == INTRA_FRAME {
                lvl_seg += (self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_INTRA] as i32) << n_shift;
            } else {
                lvl_seg += (self.fh.loop_filter_ref_deltas[rf as usize] as i32) << n_shift;
                lvl_seg += (self.fh.loop_filter_mode_deltas[mode_type] as i32) << n_shift;
            }
            lvl_seg = clip3(0, MAX_LOOP_FILTER, lvl_seg);
        }
        lvl_seg
    }
}

impl<'a> FrameDecode<'a> {
    /// `filter mask process` (section 7.14.6.2).
    #[allow(clippy::too_many_arguments)]
    fn filter_mask(
        &self,
        x: usize,
        y: usize,
        plane: usize,
        limit: i32,
        blimit: i32,
        thresh: i32,
        dx: usize,
        dy: usize,
        filter_size: usize,
    ) -> (bool, bool, bool, bool) {
        let at = |k: isize| -> i32 {
            self.planes[plane].at(
                x as isize + dx as isize * k,
                y as isize + dy as isize * k,
            ) as i32
        };
        let q0 = at(0);
        let q1 = at(1);
        let q2 = at(2);
        let q3 = at(3);
        let q4 = at(4);
        let q5 = at(5);
        let q6 = at(6);
        let p0 = at(-1);
        let p1 = at(-2);
        let p2 = at(-3);
        let p3 = at(-4);
        let p4 = at(-5);
        let p5 = at(-6);
        let p6 = at(-7);
        let bd = self.bit_depth as u32;

        let thresh_bd = thresh << (bd - 8);
        let mut hev_mask = 0u32;
        hev_mask |= u32::from((p1 - p0).abs() > thresh_bd);
        hev_mask |= u32::from((q1 - q0).abs() > thresh_bd);

        let filter_len = if filter_size == 4 {
            4
        } else if plane != 0 {
            6
        } else if filter_size == 8 {
            8
        } else {
            16
        };

        let limit_bd = limit << (bd - 8);
        let blimit_bd = blimit << (bd - 8);
        let mut mask = 0u32;
        mask |= u32::from((p1 - p0).abs() > limit_bd);
        mask |= u32::from((q1 - q0).abs() > limit_bd);
        mask |= u32::from((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd);
        if filter_len >= 6 {
            mask |= u32::from((p2 - p1).abs() > limit_bd);
            mask |= u32::from((q2 - q1).abs() > limit_bd);
        }
        if filter_len >= 8 {
            mask |= u32::from((p3 - p2).abs() > limit_bd);
            mask |= u32::from((q3 - q2).abs() > limit_bd);
        }
        let filter_mask = mask == 0;

        let threshold_bd = 1i32 << (bd - 8);
        let mut flat_mask = true;
        if filter_size >= 8 {
            let mut mask = 0u32;
            mask |= u32::from((p1 - p0).abs() > threshold_bd);
            mask |= u32::from((q1 - q0).abs() > threshold_bd);
            mask |= u32::from((p2 - p0).abs() > threshold_bd);
            mask |= u32::from((q2 - q0).abs() > threshold_bd);
            if filter_len >= 8 {
                mask |= u32::from((p3 - p0).abs() > threshold_bd);
                mask |= u32::from((q3 - q0).abs() > threshold_bd);
            }
            flat_mask = mask == 0;
        }
        let mut flat_mask2 = true;
        if filter_size >= 16 {
            let mut mask = 0u32;
            mask |= u32::from((p6 - p0).abs() > threshold_bd);
            mask |= u32::from((q6 - q0).abs() > threshold_bd);
            mask |= u32::from((p5 - p0).abs() > threshold_bd);
            mask |= u32::from((q5 - q0).abs() > threshold_bd);
            mask |= u32::from((p4 - p0).abs() > threshold_bd);
            mask |= u32::from((q4 - q0).abs() > threshold_bd);
            flat_mask2 = mask == 0;
        }
        (hev_mask != 0, filter_mask, flat_mask, flat_mask2)
    }


    /// `narrow filter process` (section 7.14.6.3).
    fn narrow_filter(&mut self, x: usize, y: usize, plane: usize, dx: usize, dy: usize, hev_mask: bool) {
        let bd = self.bit_depth as u32;
        let base = 0x80i32 << (bd - 8);
        let lo = -(1i32 << (bd - 1));
        let hi = (1i32 << (bd - 1)) - 1;
        let clamp = |v: i32| clip3(lo, hi, v);
        let p = &mut self.planes[plane];
        let at = |p: &Plane, k: isize| -> i32 {
            p.at(x as isize + dx as isize * k, y as isize + dy as isize * k) as i32
        };
        let q0 = at(p, 0);
        let q1 = at(p, 1);
        let p0 = at(p, -1);
        let p1 = at(p, -2);
        let ps1 = p1 - base;
        let ps0 = p0 - base;
        let qs0 = q0 - base;
        let qs1 = q1 - base;
        let mut filter = if hev_mask { clamp(ps1 - qs1) } else { 0 };
        filter = clamp(filter + 3 * (qs0 - ps0));
        let filter1 = clamp(filter + 4) >> 3;
        let filter2 = clamp(filter + 3) >> 3;
        let oq0 = clamp(qs0 - filter1) + base;
        let op0 = clamp(ps0 + filter2) + base;
        *p.at_mut(x as isize, y as isize) = oq0 as u16;
        *p.at_mut(x as isize - dx as isize, y as isize - dy as isize) = op0 as u16;
        if !hev_mask {
            filter = round2_i32(filter1, 1);
            let oq1 = clamp(qs1 - filter) + base;
            let op1 = clamp(ps1 + filter) + base;
            *p.at_mut(x as isize + dx as isize, y as isize + dy as isize) = oq1 as u16;
            *p.at_mut(x as isize - dx as isize * 2, y as isize - dy as isize * 2) = op1 as u16;
        }
    }

    /// `wide filter process` (section 7.14.6.4).
    fn wide_filter(&mut self, x: usize, y: usize, plane: usize, dx: usize, dy: usize, log2_size: u32) {
        let n = if log2_size == 4 {
            6
        } else if plane == 0 {
            3
        } else {
            2
        };
        let n2 = if log2_size == 3 && plane == 0 {
            0
        } else {
            1
        };
        let p = &mut self.planes[plane];
        let mut f = [0i32; 12]; // indices -n..n-1, n <= 6
        for i in -(n as isize)..(n as isize) {
            let mut tv = 0i32;
            for j in -(n as isize)..=(n as isize) {
                let pp = clip3(-(n as i32 + 1), n as i32, (i + j) as i32);
                let tap = if (j as i32).abs() <= n2 as i32 { 2 } else { 1 };
                tv += p.at(
                    x as isize + pp as isize * dx as isize,
                    y as isize + pp as isize * dy as isize,
                ) as i32
                    * tap;
            }
            f[(i + n as isize) as usize] = round2_i32(tv, log2_size);
        }
        for i in -(n as isize)..(n as isize) {
            *p.at_mut(
                x as isize + i * dx as isize,
                y as isize + i * dy as isize,
            ) = f[(i + n as isize) as usize] as u16;
        }
    }

    /// `sample filtering process` (section 7.14.6.1).
    #[allow(clippy::too_many_arguments)]
    fn sample_filter(
        &mut self,
        x: usize,
        y: usize,
        plane: usize,
        limit: i32,
        blimit: i32,
        thresh: i32,
        dx: usize,
        dy: usize,
        filter_size: usize,
    ) {
        let (hev_mask, filter_mask, flat_mask, flat_mask2) =
            self.filter_mask(x, y, plane, limit, blimit, thresh, dx, dy, filter_size);
        if !filter_mask {
            return;
        }
        if filter_size == 4 || !flat_mask {
            self.narrow_filter(x, y, plane, dx, dy, hev_mask);
        } else if filter_size == 8 || !flat_mask2 {
            self.wide_filter(x, y, plane, dx, dy, 3);
        } else {
            self.wide_filter(x, y, plane, dx, dy, 4);
        }
    }
}

impl<'a> FrameDecode<'a> {
    /// `CDEF process` driver (section 7.15).
    fn cdef_frame(&mut self) {
        let mut cdef = self.planes.clone();
        let step4 = bw4(BLOCK_8X8);
        let cdef_size4 = bw4(BLOCK_64X64);
        let mut r = 0;
        while r < self.mi_rows {
            let mut c = 0;
            while c < self.mi_cols {
                let base_r = r & !(cdef_size4 - 1);
                let base_c = c & !(cdef_size4 - 1);
                let idx = if (base_r >> 4) < self.cdef_rows && (base_c >> 4) < self.cdef_cols {
                    self.cdef_indices[(base_r >> 4) * self.cdef_cols + (base_c >> 4)]
                } else {
                    -1
                };
                self.cdef_block(&mut cdef, r, c, idx);
                c += step4;
            }
            r += step4;
        }
        self.planes = cdef;
    }

    /// `CDEF block process` (section 7.15.1).
    fn cdef_block(&self, cdef: &mut [Plane; 3], r: usize, c: usize, idx: i8) {
        if idx == -1 {
            return;
        }
        let coeff_shift = self.bit_depth as i32 - 8;
        let skip = self.skips[self.mi_idx(r, c)] != 0
            && self.skips[self.mi_idx(r + 1, c)] != 0
            && self.skips[self.mi_idx(r, c + 1)] != 0
            && self.skips[self.mi_idx(r + 1, c + 1)] != 0;
        if skip {
            return;
        }
        let idx = idx as usize;
        let (y_dir, var) = self.cdef_direction(r, c);
        let bounds = self.tile_bounds_for(r, c);

        let mut pri_str = (self.fh.cdef_y_pri_strength[idx] as i32) << coeff_shift;
        let sec_str = (self.fh.cdef_y_sec_strength[idx] as i32) << coeff_shift;
        let dir = if pri_str == 0 { 0 } else { y_dir };
        let var_str = if var >> 6 != 0 {
            (31 - ((var >> 6) as u32).leading_zeros()).min(12) as i32
        } else {
            0
        };
        pri_str = if var != 0 { (pri_str * (4 + var_str) + 8) >> 4 } else { 0 };
        let damping = self.fh.cdef_damping_minus_3 as i32 + 3 + coeff_shift;
        self.cdef_filter(cdef, 0, r, c, pri_str, sec_str, damping, dir, bounds);
        if self.num_planes == 1 {
            return;
        }
        let pri_str = (self.fh.cdef_uv_pri_strength[idx] as i32) << coeff_shift;
        let sec_str = (self.fh.cdef_uv_sec_strength[idx] as i32) << coeff_shift;
        let dir = if pri_str == 0 {
            0
        } else {
            CDEF_UV_DIR[self.subsampling_x as usize][self.subsampling_y as usize][y_dir] as usize
        };
        let damping = self.fh.cdef_damping_minus_3 as i32 + 3 + coeff_shift - 1;
        self.cdef_filter(cdef, 1, r, c, pri_str, sec_str, damping, dir, bounds);
        self.cdef_filter(cdef, 2, r, c, pri_str, sec_str, damping, dir, bounds);
    }

    /// `CDEF direction process` (section 7.15.2). Returns (yDir, var).
    fn cdef_direction(&self, r: usize, c: usize) -> (usize, i32) {
        let mut partial = [[0i32; 15]; 8];
        let x0 = c << MI_SIZE_LOG2;
        let y0 = r << MI_SIZE_LOG2;
        let shift = self.bit_depth as u32 - 8;
        for i in 0..8usize {
            for j in 0..8usize {
                let x = ((self.planes[0].at((x0 + j) as isize, (y0 + i) as isize) as i32) >> shift) - 128;
                partial[0][i + j] = partial[0][i + j].wrapping_add(x);
                partial[1][i + j / 2] = partial[1][i + j / 2].wrapping_add(x);
                partial[2][i] = partial[2][i].wrapping_add(x);
                partial[3][3 + i - j / 2] = partial[3][3 + i - j / 2].wrapping_add(x);
                partial[4][7 + i - j] = partial[4][7 + i - j].wrapping_add(x);
                partial[5][3 - i / 2 + j] = partial[5][3 - i / 2 + j].wrapping_add(x);
                partial[6][j] = partial[6][j].wrapping_add(x);
                partial[7][i / 2 + j] = partial[7][i / 2 + j].wrapping_add(x);
            }
        }
        let mut cost = [0i32; 8];
        for i in 0..8 {
            cost[2] = cost[2].wrapping_add(partial[2][i].wrapping_mul(partial[2][i]));
            cost[6] = cost[6].wrapping_add(partial[6][i].wrapping_mul(partial[6][i]));
        }
        cost[2] = cost[2].wrapping_mul(DIV_TABLE[8] as i32);
        cost[6] = cost[6].wrapping_mul(DIV_TABLE[8] as i32);
        for i in 0..7 {
            cost[0] = cost[0].wrapping_add(
                partial[0][i]
                    .wrapping_mul(partial[0][i])
                    .wrapping_add(partial[0][14 - i].wrapping_mul(partial[0][14 - i]))
                    .wrapping_mul(DIV_TABLE[i + 1] as i32),
            );
            cost[4] = cost[4].wrapping_add(
                partial[4][i]
                    .wrapping_mul(partial[4][i])
                    .wrapping_add(partial[4][14 - i].wrapping_mul(partial[4][14 - i]))
                    .wrapping_mul(DIV_TABLE[i + 1] as i32),
            );
        }
        cost[0] = cost[0].wrapping_add(partial[0][7].wrapping_mul(partial[0][7]).wrapping_mul(DIV_TABLE[8] as i32));
        cost[4] = cost[4].wrapping_add(partial[4][7].wrapping_mul(partial[4][7]).wrapping_mul(DIV_TABLE[8] as i32));
        for i in (1..8).step_by(2) {
            for j in 0..5 {
                cost[i] = cost[i].wrapping_add(partial[i][3 + j].wrapping_mul(partial[i][3 + j]));
            }
            cost[i] = cost[i].wrapping_mul(DIV_TABLE[8] as i32);
            for j in 0..3 {
                cost[i] = cost[i].wrapping_add(
                    (partial[i][j].wrapping_mul(partial[i][j])
                        .wrapping_add(partial[i][10 - j].wrapping_mul(partial[i][10 - j])))
                        .wrapping_mul(DIV_TABLE[2 * j + 2] as i32),
                );
            }
        }
        let mut best_cost = 0i32;
        let mut y_dir = 0usize;
        for i in 0..8 {
            if cost[i] > best_cost {
                best_cost = cost[i];
                y_dir = i;
            }
        }
        let var = best_cost.wrapping_sub(cost[(y_dir + 4) & 7]) >> 10;
        (y_dir, var)
    }

    /// `CDEF filter process` (section 7.15.3).
    #[allow(clippy::too_many_arguments)]
    fn cdef_filter(
        &self,
        cdef: &mut [Plane; 3],
        plane: usize,
        r: usize,
        c: usize,
        pri_str: i32,
        sec_str: i32,
        damping: i32,
        dir: usize,
        bounds: (usize, usize, usize, usize),
    ) {
        let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
        let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
        let x0 = (c * MI_SIZE) >> sub_x;
        let y0 = (r * MI_SIZE) >> sub_y;
        let w = 8 >> sub_x;
        let h = 8 >> sub_y;
        let coeff_shift = self.bit_depth as i32 - 8;
        let (row_start, row_end, col_start, col_end) = bounds;
        let constrain = |diff: i32, threshold: i32, damping: i32| -> i32 {
            if threshold == 0 {
                return 0;
            }
            let damping_adj = (damping - (31 - (threshold as u32).leading_zeros() as i32)).max(0);
            let sign = if diff < 0 { -1 } else { 1 };
            sign * clip3(0, diff.abs(), threshold - (diff.abs() >> damping_adj))
        };
        for i in 0..h {
            for j in 0..w {
                let mut sum = 0i32;
                let x = self.planes[plane].at((x0 + j) as isize, (y0 + i) as isize) as i32;
                let mut max = x;
                let mut min = x;
                for k in 0..2usize {
                    for sign in [-1i32, 1] {
                        let y = y0 as isize + i as isize + sign as isize * CDEF_DIRECTIONS[dir][k][0] as isize;
                        let xx = x0 as isize + j as isize + sign as isize * CDEF_DIRECTIONS[dir][k][1] as isize;
                        let cand_r = ((y as usize) << sub_y) >> MI_SIZE_LOG2;
                        let cand_c = ((xx as usize) << sub_x) >> MI_SIZE_LOG2;
                        let available = cand_r >= row_start && cand_r < row_end && cand_c >= col_start && cand_c < col_end;
                        if available {
                            let p = self.planes[plane].at(xx, y) as i32;
                            sum += CDEF_PRI_TAPS[((pri_str >> coeff_shift) & 1) as usize][k] as i32
                                * constrain(p - x, pri_str, damping);
                            max = max.max(p);
                            min = min.min(p);
                        }
                        for dir_off in [-2i32, 2] {
                            let d = ((dir as i32 + dir_off) & 7) as usize;
                            let y = y0 as isize + i as isize + sign as isize * CDEF_DIRECTIONS[d][k][0] as isize;
                            let xx = x0 as isize + j as isize + sign as isize * CDEF_DIRECTIONS[d][k][1] as isize;
                            let cand_r = ((y as usize) << sub_y) >> MI_SIZE_LOG2;
                            let cand_c = ((xx as usize) << sub_x) >> MI_SIZE_LOG2;
                            let available = cand_r >= row_start && cand_r < row_end && cand_c >= col_start && cand_c < col_end;
                            if available {
                                let s = self.planes[plane].at(xx, y) as i32;
                                sum += CDEF_SEC_TAPS[((pri_str >> coeff_shift) & 1) as usize][k] as i32
                                    * constrain(s - x, sec_str, damping);
                                max = max.max(s);
                                min = min.min(s);
                            }
                        }
                    }
                }
                let v = clip3(min, max, x + ((8 + sum - i32::from(sum < 0)) >> 4));
                *cdef[plane].at_mut((x0 + j) as isize, (y0 + i) as isize) = v as u16;
            }
        }
    }
}

impl<'a> FrameDecode<'a> {
    /// `upscaling process` (section 7.16) for one plane.
    fn upscale_plane(&self, src: &Plane, plane: usize) -> Plane {
        if self.fh.use_superres == 0 {
            return src.clone();
        }
        let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
        let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
        let downscaled_plane_w = round2_usize(self.frame_width, sub_x);
        let upscaled_plane_w = round2_usize(self.upscaled_width, sub_x);
        let plane_h = round2_usize(self.frame_height, sub_y);
        let step_x = (((downscaled_plane_w as i64) << SUPERRES_SCALE_BITS) + (upscaled_plane_w as i64 / 2))
            / upscaled_plane_w as i64;
        let err = (upscaled_plane_w as i64 * step_x) - ((downscaled_plane_w as i64) << SUPERRES_SCALE_BITS);
        let mut initial_subpel_x = ((-(((upscaled_plane_w - downscaled_plane_w) as i64)
            << (SUPERRES_SCALE_BITS - 1))
            + (upscaled_plane_w as i64 / 2))
            / upscaled_plane_w as i64) as i32
            + (1 << (SUPERRES_EXTRA_BITS - 1))
            - err as i32 / 2;
        initial_subpel_x &= SUPERRES_SCALE_MASK as i32;
        let mi_w = self.mi_cols >> sub_x;
        let min_x = 0i32;
        let max_x = (mi_w * MI_SIZE) as i32 - 1;
        let mut dst = Plane::new(upscaled_plane_w, plane_h);
        for y in 0..plane_h {
            for x in 0..upscaled_plane_w {
                let src_x = -(1 << SUPERRES_SCALE_BITS) + initial_subpel_x + x as i32 * step_x as i32;
                let src_x_px = src_x >> SUPERRES_SCALE_BITS;
                let src_x_subpel = ((src_x & SUPERRES_SCALE_MASK as i32) >> SUPERRES_EXTRA_BITS) as usize;
                let mut sum = 0i32;
                for k in 0..SUPERRES_FILTER_TAPS {
                    let sample_x = clip3(min_x, max_x, src_x_px + k as i32 - SUPERRES_FILTER_OFFSET as i32);
                    sum += src.at(sample_x as isize, y as isize) as i32
                        * UPSCALE_FILTER[src_x_subpel][k] as i32;
                }
                *dst.at_mut(x as isize, y as isize) = clip1(self.bit_depth, round2_i32(sum, FILTER_BITS)) as u16;
            }
        }
        dst
    }

    /// `loop restoration process` (section 7.17).
    fn loop_restoration(&self, up_curr: &[Plane; 3], up_cdef: &[Plane; 3]) -> [Plane; 3] {
        let mut lr = up_cdef.clone();
        let uses_lr = (0..self.num_planes).any(|p| self.fh.lr_type[p] != RESTORE_NONE);
        if !uses_lr {
            return lr;
        }
        let mut y = 0;
        while y < self.frame_height {
            let mut x = 0;
            while x < self.upscaled_width {
                for plane in 0..self.num_planes {
                    if self.fh.lr_type[plane] != RESTORE_NONE {
                        self.loop_restore_block(&mut lr, up_curr, up_cdef, plane, y >> 2, x >> 2);
                    }
                }
                x += MI_SIZE;
            }
            y += MI_SIZE;
        }
        lr
    }

    /// `loop restore block process` (section 7.17.1).
    fn loop_restore_block(
        &self,
        lr: &mut [Plane; 3],
        up_curr: &[Plane; 3],
        up_cdef: &[Plane; 3],
        plane: usize,
        row: usize,
        col: usize,
    ) {
        let luma_y = row * MI_SIZE;
        let stripe_num = (luma_y + 8) / 64;
        let sub_x = if plane > 0 { self.subsampling_x as usize } else { 0 };
        let sub_y = if plane > 0 { self.subsampling_y as usize } else { 0 };
        let stripe_start_y = ((-8isize + stripe_num as isize * 64) >> sub_y).max(0) as usize;
        let stripe_end_y = stripe_start_y + (64 >> sub_y) - 1;
        let unit_size = self.lr_unit_size[usize::from(plane > 0)];
        let unit_rows = self.lr_unit_rows[plane];
        let unit_cols = self.lr_unit_cols[plane];
        let unit_row = unit_rows.saturating_sub(1).min(((row * MI_SIZE + 8) >> sub_y) / unit_size);
        let unit_col = unit_cols.saturating_sub(1).min(((col * MI_SIZE) >> sub_x) / unit_size);
        let plane_end_x = round2_usize(self.upscaled_width, sub_x) - 1;
        let plane_end_y = round2_usize(self.frame_height, sub_y) - 1;
        let x = (col * MI_SIZE) >> sub_x;
        let y = (row * MI_SIZE) >> sub_y;
        let w = (MI_SIZE >> sub_x).min(plane_end_x - x + 1);
        let h = (MI_SIZE >> sub_y).min(plane_end_y - y + 1);
        let r_type = self.lr_type_map[plane][unit_row * unit_cols + unit_col];
        let ctx = LrCtx {
            plane, x, y, w, h, stripe_start_y, stripe_end_y, plane_end_x, plane_end_y,
        };
        if r_type == RESTORE_WIENER {
            self.wiener_filter(lr, up_curr, up_cdef, &ctx, unit_row, unit_col);
        } else if r_type == RESTORE_SGRPROJ {
            self.self_guided_filter(lr, up_curr, up_cdef, &ctx, unit_row, unit_col);
        }
    }

    /// `get source sample process` (section 7.17.6).
    fn get_source_sample(
        &self,
        up_curr: &[Plane; 3],
        up_cdef: &[Plane; 3],
        plane: usize,
        x: isize,
        y: isize,
        stripe_start_y: usize,
        stripe_end_y: usize,
        plane_end_x: usize,
        plane_end_y: usize,
    ) -> i32 {
        let x = x.clamp(0, plane_end_x as isize) as usize;
        let mut y = y.clamp(0, plane_end_y as isize) as usize;
        if y < stripe_start_y {
            y = stripe_start_y.saturating_sub(2).max(y);
            up_curr[plane].at(x as isize, y as isize) as i32
        } else if y > stripe_end_y {
            y = (stripe_end_y + 2).min(y);
            up_curr[plane].at(x as isize, y as isize) as i32
        } else {
            up_cdef[plane].at(x as isize, y as isize) as i32
        }
    }

    /// `self guided filter process` (section 7.17.2).
    fn self_guided_filter(
        &self,
        lr: &mut [Plane; 3],
        up_curr: &[Plane; 3],
        up_cdef: &[Plane; 3],
        ctx: &LrCtx,
        unit_row: usize,
        unit_col: usize,
    ) {
        let plane = ctx.plane;
        let cols = self.lr_unit_cols[plane];
        let set = self.lr_sgr_set[plane][unit_row * cols + unit_col] as usize;
        let flt0 = self.box_filter(up_curr, up_cdef, ctx, set, 0);
        let flt1 = self.box_filter(up_curr, up_cdef, ctx, set, 1);
        let xqd = self.lr_sgr_xqd[plane][unit_row * cols + unit_col];
        let w0 = xqd[0] as i32;
        let w1 = xqd[1] as i32;
        let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
        let r0 = SGRPARAMS[set][0] as i32;
        let r1 = SGRPARAMS[set][2] as i32;
        for i in 0..ctx.h {
            for j in 0..ctx.w {
                let u = (up_cdef[plane].at((ctx.x + j) as isize, (ctx.y + i) as isize) as i32) << 4;
                let mut v = w1 * u;
                if r0 != 0 {
                    v += w0 * flt0[i][j];
                } else {
                    v += w0 * u;
                }
                if r1 != 0 {
                    v += w2 * flt1[i][j];
                } else {
                    v += w2 * u;
                }
                let s = round2_i32(v, 4 + 7);
                *lr[plane].at_mut((ctx.x + j) as isize, (ctx.y + i) as isize) =
                    clip1(self.bit_depth, s) as u16;
            }
        }
    }

    /// `box filter process` (section 7.17.3).
    fn box_filter(
        &self,
        up_curr: &[Plane; 3],
        up_cdef: &[Plane; 3],
        ctx: &LrCtx,
        set: usize,
        pass: usize,
    ) -> [[i32; 8]; 8] {
        let mut f = [[0i32; 8]; 8];
        let r = SGRPARAMS[set][pass * 2] as i32;
        if r == 0 {
            return f;
        }
        let eps = SGRPARAMS[set][pass * 2 + 1] as i32;
        let mut aa = [[0i32; 8]; 8];
        let mut bb = [[0i32; 8]; 8];
        let n = (2 * r + 1) * (2 * r + 1);
        let n2e = n * n * eps;
        let s = ((1 << 20) + n2e / 2) / n2e;
        for i in -1isize..(ctx.h as isize + 1) {
            for j in -1isize..(ctx.w as isize + 1) {
                let mut a = 0i32;
                let mut b = 0i32;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let c = self.get_source_sample(
                            up_curr, up_cdef, ctx.plane,
                            ctx.x as isize + j + dx as isize,
                            ctx.y as isize + i + dy as isize,
                            ctx.stripe_start_y, ctx.stripe_end_y, ctx.plane_end_x, ctx.plane_end_y,
                        );
                        a += c * c;
                        b += c;
                    }
                }
                let a = round2_i32(a, 2 * (self.bit_depth as u32 - 8));
                let d = round2_i32(b, self.bit_depth as u32 - 8);
                let p = (a * n - d * d).max(0);
                let z = round2_i32(p * s, 20);
                let a2 = if z >= 255 {
                    256
                } else if z == 0 {
                    1
                } else {
                    ((z << 8) + z / 2) / (z + 1)
                };
                let one_over_n = ((1 << 12) + n / 2) / n;
                let b2 = ((1 << 8) - a2) * b * one_over_n;
                aa[(i + 1) as usize][(j + 1) as usize] = a2;
                bb[(i + 1) as usize][(j + 1) as usize] = round2_i32(b2, 12);
            }
        }
        for i in 0..ctx.h {
            let shift = if pass == 0 && (i & 1) != 0 { 4 } else { 5 };
            for j in 0..ctx.w {
                let mut a = 0i32;
                let mut b = 0i32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let weight = if pass == 0 {
                            if (i as isize + dy) & 1 != 0 {
                                if dx == 0 { 6 } else { 5 }
                            } else {
                                0
                            }
                        } else if dx == 0 || dy == 0 {
                            4
                        } else {
                            3
                        };
                        a += weight * aa[(i as isize + dy) as usize][(j as isize + dx) as usize];
                        b += weight * bb[(i as isize + dy) as usize][(j as isize + dx) as usize];
                    }
                }
                let v = a * up_cdef[ctx.plane].at((ctx.x + j) as isize, (ctx.y + i) as isize) as i32 + b;
                f[i][j] = round2_i32(v, 8 + shift - 4);
            }
        }
        f
    }

    /// `Wiener filter process` (section 7.17.4).
    fn wiener_filter(
        &self,
        lr: &mut [Plane; 3],
        up_curr: &[Plane; 3],
        up_cdef: &[Plane; 3],
        ctx: &LrCtx,
        unit_row: usize,
        unit_col: usize,
    ) {
        let plane = ctx.plane;
        let cols = self.lr_unit_cols[plane];
        let coeffs = self.lr_wiener[plane][unit_row * cols + unit_col];
        let (inter_round0, inter_round1, _) = self.derive_rounding(false);
        let vfilter = wiener_coefficients(&coeffs[0..3]);
        let hfilter = wiener_coefficients(&coeffs[3..6]);
        let offset = 1i32 << (self.bit_depth as u32 + FILTER_BITS - inter_round0 - 1);
        let limit = (1i32 << (self.bit_depth as u32 + 1 + FILTER_BITS - inter_round0)) - 1;
        let mut intermediate = vec![0i32; (ctx.h + 6) * ctx.w];
        for rr in 0..ctx.h + 6 {
            for cc in 0..ctx.w {
                let mut s = 0i64;
                for t in 0..7 {
                    s += hfilter[t] as i64
                        * self.get_source_sample(
                            up_curr,
                            up_cdef,
                            plane,
                            ctx.x as isize + cc as isize + t as isize - 3,
                            ctx.y as isize + rr as isize - 3,
                            ctx.stripe_start_y,
                            ctx.stripe_end_y,
                            ctx.plane_end_x,
                            ctx.plane_end_y,
                        ) as i64;
                }
                let v = round2_signed(s, inter_round0) as i32;
                intermediate[rr * ctx.w + cc] = clip3(-offset, limit - offset, v);
            }
        }
        for rr in 0..ctx.h {
            for cc in 0..ctx.w {
                let mut s = 0i64;
                for t in 0..7 {
                    s += vfilter[t] as i64 * intermediate[(rr + t) * ctx.w + cc] as i64;
                }
                let v = round2_signed(s, inter_round1) as i32;
                *lr[plane].at_mut((ctx.x + cc) as isize, (ctx.y + rr) as isize) =
                    clip1(self.bit_depth, v) as u16;
            }
        }
    }
}

/// Context passed around the loop restoration filter processes.
pub struct LrCtx {
    pub plane: usize,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub stripe_start_y: usize,
    pub stripe_end_y: usize,
    pub plane_end_x: usize,
    pub plane_end_y: usize,
}

/// `Wiener coefficient process` (section 7.17.5).
fn wiener_coefficients(coeff: &[i16]) -> [i16; 7] {
    let mut filter = [0i16; 7];
    filter[3] = 128;
    for i in 0..3 {
        let c = coeff[i];
        filter[i] = c;
        filter[6 - i] = c;
        filter[3] -= 2 * c;
    }
    filter
}

// ============================================================================
// Frame decode driver
// ============================================================================

pub const SUPERRES_SCALE_BITS: u32 = 14;
pub const SUPERRES_SCALE_MASK: u32 = (1 << 14) - 1;
pub const SUPERRES_EXTRA_BITS: u32 = 8;
pub const SUPERRES_FILTER_TAPS: usize = 8;
pub const SUPERRES_FILTER_OFFSET: usize = 3;

impl<'a> FrameDecode<'a> {
    /// Decode all tiles of the frame (tile data already demultiplexed) and
    /// run the post-filter chain. Returns the final (upscaled, restored)
    /// planes and the saved CDF state.
    #[allow(clippy::too_many_lines)]
    pub fn decode_frame(
        &mut self,
        tiles: &[Vec<u8>],
    ) -> Result<[Plane; 3], i32> {
        self.base_cdfs = self.cdfs.clone();
        let n_tiles = self.fh.tile_cols as usize * self.fh.tile_rows as usize;
        if tiles.len() != n_tiles {
            return Err(AVERROR_INVALIDDATA);
        }
        let allow_cdf_update = self.fh.disable_cdf_update == 0;
        for (tile_num, tile_data) in tiles.iter().enumerate() {
            let tile_col = tile_num % self.fh.tile_cols as usize;
            let tile_row = tile_num / self.fh.tile_cols as usize;
            let mi_row_start = self.fh.tile_start_row_sb[tile_row] as usize * self.sb_size4;
            let mi_col_start = self.fh.tile_start_col_sb[tile_col] as usize * self.sb_size4;
            let mi_row_end = (self.fh.tile_start_row_sb[tile_row] as usize
                + self.fh.height_in_sbs_minus_1[tile_row] as usize
                + 1)
                * self.sb_size4;
            let mi_col_end = (self.fh.tile_start_col_sb[tile_col] as usize
                + self.fh.width_in_sbs_minus_1[tile_col] as usize
                + 1)
                * self.sb_size4;
            self.tile_mi_row_start = mi_row_start;
            self.tile_mi_row_end = mi_row_end.min(self.mi_rows);
            self.tile_mi_col_start = mi_col_start;
            self.tile_mi_col_end = mi_col_end.min(self.mi_cols);
            self.ref_lr_wiener = [[3, -7, 15]; 2];
            self.ref_sgr_xqd = [-32, 31];
            let mut sd = SymbolDecoder::new(tile_data, allow_cdf_update);
            self.decode_tile(&mut sd)?;
            sd.exit_symbol();
            if self.fh.disable_frame_end_update_cdf == 0
                && tile_num == self.fh.context_update_tile_id as usize
            {
                self.saved_cdfs = Some(Box::new(self.cdfs.clone()));
            }
        }
        // Restore the tile bounds to the full frame for the post filters.
        self.tile_mi_row_start = 0;
        self.tile_mi_row_end = self.mi_rows;
        self.tile_mi_col_start = 0;
        self.tile_mi_col_end = self.mi_cols;

        self.loop_filter_frame();
        self.cdef_frame();

        // Upscaling (section 7.16).
        let cdef_planes = self.planes.clone();
        let mut up_curr: [Plane; 3] = [
            self.upscale_plane(&cdef_planes[0], 0),
            self.upscale_plane(&cdef_planes[1], 1),
            self.upscale_plane(&cdef_planes[2], 2),
        ];
        let mut up_cdef: [Plane; 3] = [
            self.upscale_plane(&cdef_planes[0], 0),
            self.upscale_plane(&cdef_planes[1], 1),
            self.upscale_plane(&cdef_planes[2], 2),
        ];
        for p in 0..3 {
            up_curr[p].extend_borders();
            up_cdef[p].extend_borders();
        }
        let lr = self.loop_restoration(&up_curr, &up_cdef);
        let mut out = lr;
        for p in 0..3 {
            out[p].extend_borders();
        }
        Ok(out)
    }
}

// ============================================================================
// Decoder front-end (av1dec.c)
// ============================================================================

/// One frame in the process of being assembled from OBUs.
struct PendingFrame {
    fh: FrameHeader,
    tiles: Vec<Option<Vec<u8>>>,
}

/// AV1 decoder (`av1` in libavcodec).
pub struct Av1Decoder {
    par: Option<AVCodecParameters>,
    cbs: CbsAv1Context,
    seq: SequenceHeader,
    have_seq: bool,
    refs: [RefSlot; AV1_NUM_REF_FRAMES],
    pending: Option<PendingFrame>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    current_pts: i64,
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Av1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            cbs: CbsAv1Context::default(),
            seq: SequenceHeader::default(),
            have_seq: false,
            refs: Default::default(),
            pending: None,
            queue: VecDeque::new(),
            flushed: false,
            current_pts: 0,
        }
    }

    fn read_sequence_header(&mut self, payload: &[u8]) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(payload);
        let mut seq = SequenceHeader::default();
        self.cbs.read_sequence_header(&mut gb, &mut seq)?;
        self.seq = seq;
        self.have_seq = true;
        Ok(())
    }

    /// Parse a FRAME / FRAME_HEADER OBU.
    fn read_frame_header_obu(&mut self, gb: &mut GetBitContext, is_frame: bool) -> Result<(), i32> {
        if !self.have_section_headers() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut fh = FrameHeader::default();
        self.cbs.read_uncompressed_header(gb, &self.seq, &mut fh)?;
        if fh.show_existing_frame != 0 {
            self.show_existing_frame(&fh)?;
            return Ok(());
        }
        self.pending = Some(PendingFrame {
            tiles: vec![None; fh.tile_cols as usize * fh.tile_rows as usize],
            fh,
        });
        if is_frame {
            // The tile group follows in the same OBU after byte alignment.
            gb.align_get_bits();
            self.read_tile_group_data(gb)?;
        }
        Ok(())
    }

    fn have_section_headers(&self) -> bool {
        self.have_seq
    }

    /// Parse a TILE_GROUP OBU payload.
    fn read_tile_group_obu(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.pending.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.read_tile_group_data(gb)
    }

    fn read_tile_group_data(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let Some(pending) = self.pending.as_mut() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let fh = &pending.fh;
        let num_tiles = fh.tile_cols as usize * fh.tile_rows as usize;
        let tile_start_and_end_present_flag = if num_tiles > 1 { gb.get_bits1() } else { 0 };
        let (tg_start, tg_end);
        if num_tiles == 1 || tile_start_and_end_present_flag == 0 {
            tg_start = 0;
            tg_end = (num_tiles - 1) as u16;
        } else {
            let tile_bits = (tile_log2(1, fh.tile_cols as i32) + tile_log2(1, fh.tile_rows as i32)) as i32;
            tg_start = gb.get_bits(tile_bits) as u16;
            tg_end = gb.get_bits(tile_bits) as u16;
            if tg_start > tg_end {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        gb.align_get_bits();
        // Demultiplex the tile data.
        let mut pos = (gb.get_bits_count() / 8) as usize;
        let buf = gb.buffer();
        let size_bytes = fh.tile_size_bytes_minus1 as usize + 1;
        for tile_num in tg_start..=tg_end {
            if tile_num as usize >= num_tiles {
                return Err(AVERROR_INVALIDDATA);
            }
            let remaining = buf.len().saturating_sub(pos);
            if tile_num == tg_end {
                pending.tiles[tile_num as usize] = Some(buf[pos..].to_vec());
                pos = buf.len();
            } else {
                if remaining < size_bytes {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut size = 0usize;
                for i in 0..size_bytes {
                    size |= (buf[pos + i] as usize) << (8 * i);
                }
                pos += size_bytes;
                if buf.len().saturating_sub(pos) <= size {
                    return Err(AVERROR_INVALIDDATA);
                }
                size += 1;
                pending.tiles[tile_num as usize] = Some(buf[pos..pos + size].to_vec());
                pos += size;
            }
        }
        if tg_end as usize == num_tiles - 1 {
            let pending = self.pending.take().unwrap();
            self.decode_pending_frame(pending)?;
        }
        Ok(())
    }

    /// `show_existing_frame` handling (av1dec.c / specification 7.20-7.21).
    fn show_existing_frame(&mut self, fh: &FrameHeader) -> Result<(), i32> {
        let idx = fh.frame_to_show_map_idx as usize;
        let src = self.refs[idx].clone();
        let Some(frame) = src.frame else {
            return Err(AVERROR_INVALIDDATA);
        };
        // Reference update: the loaded reference is saved back to every
        // refreshed slot (all_frames for key frames).
        let new_cdfs = src
            .cdfs
            .as_ref()
            .map(|c| { let mut n = CdfState::new(); n.load_from(c); std::rc::Rc::new(n) });
        for i in 0..AV1_NUM_REF_FRAMES {
            if fh.refresh_frame_flags & (1 << i) != 0 {
                self.refs[i] = RefSlot {
                    frame: Some(frame.clone()),
                    cdfs: new_cdfs.clone(),
                    seg_map: src.seg_map.clone(),
                    motion_field: src.motion_field.clone(),
                };
            }
        }
        let av = self.frame_to_avframe(&frame.planes, frame.upscaled_width, frame.height, frame.bit_depth);
        self.queue.push_back(av);
        Ok(())
    }

    /// Convert final planes into an AVFrame.
    fn frame_to_avframe(
        &self,
        planes: &[Plane; 3],
        upscaled_width: usize,
        height: usize,
        bit_depth: u8,
    ) -> AVFrame {
        let mut frame = AVFrame::new();
        let w = upscaled_width;
        let h = height;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.pts = self.current_pts;
        if bit_depth <= 8 {
            frame.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
            for p in 0..3 {
                let pw = if p == 0 { w } else { (w + 1) >> 1 };
                let ph = if p == 0 { h } else { (h + 1) >> 1 };
                let mut bytes = vec![0u8; pw * ph];
                for yy in 0..ph {
                    for xx in 0..pw {
                        bytes[yy * pw + xx] = planes[p].at(xx as isize, yy as isize) as u8;
                    }
                }
                frame.buf[p] = Some(AVBuffer::from_bytes(&bytes));
                frame.data_offset[p] = 0;
                frame.linesize[p] = pw as i32;
            }
        } else {
            frame.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE;
            for p in 0..3 {
                let pw = if p == 0 { w } else { (w + 1) >> 1 };
                let ph = if p == 0 { h } else { (h + 1) >> 1 };
                let mut bytes = vec![0u8; pw * ph * 2];
                for yy in 0..ph {
                    for xx in 0..pw {
                        let v = planes[p].at(xx as isize, yy as isize);
                        bytes[(yy * pw + xx) * 2] = (v & 0xff) as u8;
                        bytes[(yy * pw + xx) * 2 + 1] = (v >> 8) as u8;
                    }
                }
                frame.buf[p] = Some(AVBuffer::from_bytes(&bytes));
                frame.data_offset[p] = 0;
                frame.linesize[p] = (pw * 2) as i32;
            }
        }
        frame
    }
}

impl Av1Decoder {
    /// Decode one complete frame (tiles demultiplexed) and update references.
    fn decode_pending_frame(&mut self, pending: PendingFrame) -> Result<(), i32> {
        let fh = pending.fh;
        let mut tiles = Vec::with_capacity(pending.tiles.len());
        for t in pending.tiles {
            tiles.push(t.ok_or(AVERROR_INVALIDDATA)?);
        }
        let mut fd = FrameDecode::create(&self.seq, &fh, &self.refs, &self.cbs)?;
        let mut out = fd.decode_frame(&tiles)?;
        if fd.film_grain.apply_grain != 0 {
            apply_film_grain(&mut out, &fd)?;
        }
        if fh.show_frame != 0 {
            let av = self.frame_to_avframe(&out, fd.upscaled_width, fd.frame_height, fd.bit_depth);
            self.queue.push_back(av);
        }
        // Save references (specification section 7.20).
        let final_cdfs = if fh.disable_frame_end_update_cdf == 0 {
            fd.saved_cdfs.as_ref().map(|b| (**b).clone())
        } else {
            Some(fd.base_cdfs.clone())
        };
        let seg_map = std::rc::Rc::new(compact_plane(&fd.segment_ids, fd.mi_cols, fd.mi_rows, fd.mi_stride));
        let motion_field = std::rc::Rc::new(fd.build_motion_field());
        let (frame_w, up_w, f_height, bit_depth) = (fd.frame_width, fd.upscaled_width, fd.frame_height, fd.bit_depth);
        let (seg_enabled, seg_fe, seg_fv) = (fd.seg_enabled, fd.seg_feature_enabled, fd.seg_feature_value);
        let (gm_type, gm_params, gm_invalid) = (fd.gm_type, fd.gm_params, fd.gm_invalid);
        let grain = fd.film_grain.clone();
        drop(fd);
        for i in 0..AV1_NUM_REF_FRAMES {
            if fh.refresh_frame_flags & (1 << i) != 0 {
                let fb = FrameBuffer {
                    planes: out.clone(),
                    frame_width: frame_w,
                    upscaled_width: up_w,
                    height: f_height,
                    render_width: fh.render_width_minus_1 as usize + 1,
                    render_height: fh.render_height_minus_1 as usize + 1,
                    bit_depth,
                    order_hint: fh.order_hint,
                    frame_type: fh.frame_type,
                    frame_id: fh.current_frame_id,
                    saved_order_hints: self.cbs.order_hints,
                    lf_ref_deltas: fh.loop_filter_ref_deltas,
                    lf_mode_deltas: fh.loop_filter_mode_deltas,
                    seg_enabled,
                    seg_feature_enabled: seg_fe,
                    seg_feature_value: seg_fv,
                    gm_type,
                    gm_params,
                    gm_invalid,
                    film_grain: grain.clone(),
                };
                self.refs[i] = RefSlot {
                    frame: Some(std::rc::Rc::new(fb)),
                    cdfs: final_cdfs.clone().map(std::rc::Rc::new),
                    seg_map: Some(seg_map.clone()),
                    motion_field: Some(motion_field.clone()),
                };
            }
        }
        Ok(())
    }

    /// Process one packet's OBUs (av1_receive_frame).
    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let obus = av1_packet_split(data)?;
        for obu in &obus {
            let payload = &data[obu.data_offset..obu.data_offset + obu.size];
            match obu.obu_type {
                AV1_OBU_SEQUENCE_HEADER => {
                    self.read_sequence_header(payload)?;
                }
                AV1_OBU_TEMPORAL_DELIMITER => {
                    self.pending = None;
                }
                AV1_OBU_FRAME | AV1_OBU_FRAME_HEADER => {
                    let mut gb = GetBitContext::init_get_bits(payload);
                    self.read_frame_header_obu(&mut gb, obu.obu_type == AV1_OBU_FRAME)?;
                }
                AV1_OBU_REDUNDANT_FRAME_HEADER => {
                    if self.pending.is_none() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                AV1_OBU_TILE_GROUP => {
                    let mut gb = GetBitContext::init_get_bits(payload);
                    self.read_tile_group_obu(&mut gb)?;
                }
                AV1_OBU_METADATA | AV1_OBU_PADDING => {}
                AV1_OBU_TILE_LIST => {
                    return Err(AVERROR_PATCHWELCOME);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Drop all decoder state (avcodec_flush_buffers).
    fn reset(&mut self) {
        self.refs = Default::default();
        self.pending = None;
        self.queue.clear();
        self.flushed = false;
        self.cbs = CbsAv1Context::default();
        self.cbs.operating_point = 0;
    }
}

impl Decoder for Av1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if !par.extradata.is_empty() {
            self.decode_packet(&par.extradata)?;
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.current_pts = pkt.pts;
                self.flushed = false;
                self.decode_packet(pkt.data())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            Ok(f)
        } else if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.reset();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AV1
    }

    fn name(&self) -> &'static str {
        "av1"
    }
}

// ============================================================================
// Motion field estimation (section 7.9) and reference motion field saving
// ============================================================================

impl<'a> FrameDecode<'a> {
    /// `get_mv_projection( mv, numerator, denominator )` (section 7.9.3).
    fn get_mv_projection(mv: [i16; 2], numerator: i32, denominator: i32) -> [i16; 2] {
        let clipped_den = denominator.min(MAX_FRAME_DISTANCE).max(1) as usize;
        let clipped_num = clip3(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE, numerator);
        let mut proj = [0i16; 2];
        for i in 0..2 {
            let scaled = round2_signed(
                mv[i] as i64 * clipped_num as i64 * DIV_MULT[clipped_den] as i64,
                14,
            );
            proj[i] = clip3(-(1 << 14) + 1, (1 << 14) - 1, scaled as i32) as i16;
        }
        proj
    }

    /// `project( v8, delta, dstSign, max8, maxOff8 )` (section 7.9.4).
    fn project(v8_in: i32, delta: i32, dst_sign: i32, max8: i32, max_off8: i32) -> (i32, bool) {
        let base8 = (v8_in >> 3) << 3;
        let offset8 = if delta >= 0 {
            delta >> (3 + 1 + MI_SIZE_LOG2 as i32)
        } else {
            -((-delta) >> (3 + 1 + MI_SIZE_LOG2 as i32))
        };
        let v8 = v8_in + dst_sign * offset8;
        let valid = !(v8 < 0 || v8 >= max8 || v8 < base8 - max_off8 || v8 >= base8 + 8 + max_off8);
        (v8, valid)
    }

    /// `projection process` (section 7.9.2): returns 1 when the source frame
    /// was valid.
    fn project_motion_field(
        &self,
        field: &mut [[i16; 2]],
        src: usize,
        dst_sign: i32,
        w8: usize,
        h8: usize,
    ) -> bool {
        let src_idx = self.fh.ref_frame_idx[src - AV1_REF_FRAME_LAST] as usize;
        let Some(slot) = self.refs[src_idx].frame.as_ref() else { return false };
        let Some(mf) = self.refs[src_idx].motion_field.as_ref() else { return false };
        if mf.mi_rows != self.mi_rows
            || mf.mi_cols != self.mi_cols
            || slot.frame_type == AV1_FRAME_INTRA_ONLY
            || slot.frame_type == AV1_FRAME_KEY
        {
            return false;
        }
        for y8 in 0..h8 {
            for x8 in 0..w8 {
                let row = 2 * y8 + 1;
                let col = 2 * x8 + 1;
                let saved_ref = mf.ref_frames[row * mf.mi_cols + col];
                if saved_ref > INTRA_FRAME {
                    let ref_to_cur = get_relative_dist(
                        self.seq,
                        self.order_hints[src] as u32,
                        self.fh.order_hint as u32,
                    );
                    let saved_hint = slot.saved_order_hints[saved_ref as usize];
                    let ref_offset = get_relative_dist(self.seq, self.order_hints[src] as u32, saved_hint as u32);
                    let pos_valid = ref_to_cur.abs() <= MAX_FRAME_DISTANCE
                        && ref_offset.abs() <= MAX_FRAME_DISTANCE
                        && ref_offset > 0;
                    if pos_valid {
                        let mv = mf.mvs[row * mf.mi_cols + col];
                        let proj_mv = Self::get_mv_projection(mv, ref_to_cur * dst_sign, ref_offset);
                        let (pos_y8, vy) = Self::project(y8 as i32, proj_mv[0] as i32, dst_sign, (self.mi_rows >> 1) as i32, MAX_OFFSET_HEIGHT);
                        let (pos_x8, vx) = Self::project(x8 as i32, proj_mv[1] as i32, dst_sign, (self.mi_cols >> 1) as i32, MAX_OFFSET_WIDTH);
                        if vy && vx {
                            for dst in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
                                let ref_to_dst = get_relative_dist(
                                    self.seq,
                                    self.fh.order_hint as u32,
                                    self.order_hints[dst] as u32,
                                );
                                let pmv = Self::get_mv_projection(mv, ref_to_dst, ref_offset);
                                if pos_y8 >= 0 && (pos_y8 as usize) < h8 && pos_x8 >= 0 && (pos_x8 as usize) < w8 {
                                    field[dst * w8 * h8 + pos_y8 as usize * w8 + pos_x8 as usize] = pmv;
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// `motion field estimation process` (section 7.9.1).
    fn motion_field_estimation(&mut self) {
        if self.fh.use_ref_frame_mvs == 0 {
            return;
        }
        let w8 = self.mi_cols >> 1;
        let h8 = self.mi_rows >> 1;
        let mut field = vec![[-1i16 << 15, -1i16 << 15]; AV1_TOTAL_REFS_PER_FRAME * w8 * h8];
        let last_idx = self.fh.ref_frame_idx[0] as usize;
        let cur_gold_hint = self.order_hints[AV1_REF_FRAME_GOLDEN];
        let last_alt_hint = self
            .refs
            .get(last_idx)
            .and_then(|s| s.frame.as_ref())
            .map(|f| f.saved_order_hints[AV1_REF_FRAME_ALTREF])
            .unwrap_or(0);
        let use_last = last_alt_hint != cur_gold_hint;
        let mut ref_stamp = MFMV_STACK_SIZE as i32 - 2;
        if use_last {
            self.project_motion_field(&mut field, AV1_REF_FRAME_LAST, -1, w8, h8);
        }
        let use_bwd = get_relative_dist(self.seq, self.order_hints[AV1_REF_FRAME_BWDREF] as u32, self.fh.order_hint as u32) > 0;
        if use_bwd && self.project_motion_field(&mut field, AV1_REF_FRAME_BWDREF, 1, w8, h8) {
            ref_stamp -= 1;
        }
        let use_alt2 = get_relative_dist(self.seq, self.order_hints[AV1_REF_FRAME_ALTREF2] as u32, self.fh.order_hint as u32) > 0;
        if use_alt2 && self.project_motion_field(&mut field, AV1_REF_FRAME_ALTREF2, 1, w8, h8) {
            ref_stamp -= 1;
        }
        let use_alt = get_relative_dist(self.seq, self.order_hints[AV1_REF_FRAME_ALTREF] as u32, self.fh.order_hint as u32) > 0;
        if use_alt && ref_stamp >= 0 && self.project_motion_field(&mut field, AV1_REF_FRAME_ALTREF, 1, w8, h8) {
            ref_stamp -= 1;
        }
        if ref_stamp >= 0 {
            self.project_motion_field(&mut field, AV1_REF_FRAME_LAST2, -1, w8, h8);
        }
        self.motion_field = Some(field);
    }

    /// `motion field motion vector storage process` (section 7.18.3).
    pub fn build_motion_field(&self) -> RefMvField {
        let mut mf = RefMvField {
            mi_cols: self.mi_cols,
            mi_rows: self.mi_rows,
            ref_frames: vec![NONE_FRAME; self.mi_rows * self.mi_cols],
            mvs: vec![[0; 2]; self.mi_rows * self.mi_cols],
        };
        for row in 0..self.mi_rows {
            for col in 0..self.mi_cols {
                let idx = self.mi_idx(row, col);
                let mfidx = row * mf.mi_cols + col;
                for list in 0..2 {
                    let r = self.ref_frames[idx][list];
                    if r > INTRA_FRAME {
                        let ref_idx = (r as usize).saturating_sub(AV1_REF_FRAME_LAST).min(AV1_REFS_PER_FRAME - 1);
                        let ref_hint = self.ref_order_hints[ref_idx];
                        let dist = get_relative_dist(self.seq, ref_hint as u32, self.fh.order_hint as u32);
                        if dist < 0 {
                            let mv = self.mvs[idx][list];
                            if (mv[0] as i32).abs() <= REFMVS_LIMIT && (mv[1] as i32).abs() <= REFMVS_LIMIT {
                                mf.ref_frames[mfidx] = r;
                                mf.mvs[mfidx] = mv;
                            }
                        }
                    }
                }
            }
        }
        mf
    }
}

/// Film grain synthesis (specification section 7.18.3 / aom_film_grain.c).
fn apply_film_grain(_planes: &mut [Plane; 3], _fd: &FrameDecode) -> Result<(), i32> {
    Err(AVERROR_PATCHWELCOME)
}

/// Copy a strided MI plane into a tight `cols x rows` vector.
fn compact_plane<T: Copy>(src: &[T], cols: usize, rows: usize, stride: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        out.extend_from_slice(&src[r * stride..r * stride + cols]);
    }
    out
}
