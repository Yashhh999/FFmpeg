//! Local subset of the H.266/VVC Coded Bitstream (CBS) layer
//! (`libavcodec/cbs_h266.c`, `cbs_h266.h`,
//! `cbs_h266_syntax_template.c`, `cbs_h2645.c`, `h2645_parse.c`,
//! release/9.1) used by the `vvc_metadata` bitstream filter
//! (`libavcodec/bsf/h266_metadata.c`).
//!
//! The C filter runs every packet (and the extradata) through
//! `ff_cbs_read_packet()` -> `update_fragment()` -> `ff_cbs_write_packet()`.
//! The only edit is the insertion/removal of an Access Unit Delimiter; the
//! insertion derives `aud_pic_type` from the slice types and
//! `aud_irap_or_gdr_flag` from the picture header, so the read side of SPS,
//! PPS, PH and the slice header prefix is needed.  Everything else is
//! carried as raw RBSP data and replayed verbatim on write, which is
//! byte-identical to the C round trip for valid streams.
//!
//! Ported literally (read side): `ff_h2645_packet_split` for VVC (Annex B
//! and NALFF), the VVCC extradata header (`cbs_h266_split_fragment`),
//! `ff_cbs_h2645_fragment_add_nals`, the NAL unit header, profile tier level
//! with general constraints info, DPB parameters, reference picture list
//! structures, HRD timing parameters, VUI payload/extension, the full SPS,
//! the full PPS, the picture header (with reference picture lists and
//! prediction weight table) and the slice header prefix up to
//! `sh_slice_type`.  `ff_cbs_h2645_assemble_fragment` is ported with the
//! H.266 zero-byte rule.
//!
//! Documented limits:
//! * single-layer streams only: the VPS is tracked by id presence and the
//!   multi-layer fields of `ref_pic_list_struct` assume one layer
//!   (`vps_max_layers_minus1 == 0`, layer id 0).  Streams using VPS id > 0
//!   or non-zero `nuh_layer_id` are rejected.
//! * slice data, ALF/LMCS/APS payloads, SEI messages, AUD payloads and
//!   extension payloads beyond what SPS/PPS/PH need are raw-carried.
//! * units of NAL types without a parsed model are raw-carried; the C
//!   parsers for APS/SEI/AUD are not ported (they are never modified by the
//!   filter).

use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::filter_units::{find_next_start_code, get_bit_length, h2645_extract_rbsp};
use crate::h264_cbs::{CbsReader, read_rbsp_trailing_bits};

// NAL unit types (`libavcodec/vvc.h`).
pub(crate) const VVC_RASL_NUT: u32 = 3;
pub(crate) const VVC_IDR_W_RADL: u32 = 7;
pub(crate) const VVC_GDR_NUT: u32 = 10;
pub(crate) const VVC_OPI_NUT: u32 = 12;
pub(crate) const VVC_DCI_NUT: u32 = 13;
pub(crate) const VVC_VPS_NUT: u32 = 14;
pub(crate) const VVC_SPS_NUT: u32 = 15;
pub(crate) const VVC_PPS_NUT: u32 = 16;
pub(crate) const VVC_SUFFIX_APS_NUT: u32 = 18;
pub(crate) const VVC_PH_NUT: u32 = 19;
pub(crate) const VVC_AUD_NUT: u32 = 20;

// Slice types.
pub(crate) const VVC_SLICE_TYPE_B: u8 = 0;
pub(crate) const VVC_SLICE_TYPE_P: u8 = 1;
pub(crate) const VVC_SLICE_TYPE_I: u8 = 2;

// `vvc.h` limits.
pub(crate) const VVC_MAX_SUBLAYERS: usize = 7;
pub(crate) const VVC_MAX_SPS_COUNT: usize = 16;
pub(crate) const VVC_MAX_PPS_COUNT: usize = 64;
pub(crate) const VVC_MAX_DPB_SIZE: usize = 16;
pub(crate) const VVC_MAX_REF_PIC_LISTS: usize = 64;
pub(crate) const VVC_MAX_REF_ENTRIES: usize = VVC_MAX_DPB_SIZE + 13;
pub(crate) const VVC_MAX_WIDTH: u32 = 25332;
pub(crate) const VVC_MAX_HEIGHT: u32 = 25332;
pub(crate) const VVC_MAX_TILES_PER_AU: usize = 990;
pub(crate) const VVC_MAX_TILE_ROWS: usize = VVC_MAX_TILES_PER_AU;
pub(crate) const VVC_MAX_TILE_COLUMNS: usize = 30;
pub(crate) const VVC_MAX_SLICES: usize = 1000;
pub(crate) const VVC_MAX_VBS: usize = 3;

/// `AV_CEIL_RSHIFT` for positive values.
#[inline]
pub(crate) fn ceil_rshift(a: u32, b: u32) -> u32 {
    (a + (1u32 << b) - 1) >> b
}

/// `av_ceil_log2` for positive values.
#[inline]
pub(crate) fn ceil_log2(x: u32) -> u32 {
    if x <= 1 {
        0
    } else {
        u32::BITS - (x - 1).leading_zeros()
    }
}

/// `MAX_UINT_BITS(width)`.
#[inline]
fn max_uint_bits(width: u32) -> u32 {
    if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    }
}

// ---------------------------------------------------------------------------
// Stored parameter set fields (only the fields read by later syntax)
// ---------------------------------------------------------------------------

/// One `H266RefPicListStruct` (fields used by `ref_pic_lists`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H266RefPicListStruct {
    pub num_ref_entries: u32,
    pub ltrp_in_header_flag: u8,
    pub inter_layer_ref_pic_flag: [u8; VVC_MAX_REF_ENTRIES],
    pub st_ref_pic_flag: [u8; VVC_MAX_REF_ENTRIES],
}

/// `H266RawSPS` (the fields later syntax reads).
#[derive(Clone, Debug)]
pub(crate) struct H266Sps {
    pub sps_seq_parameter_set_id: u8,
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sublayers_minus1: u8,
    pub sps_chroma_format_idc: u8,
    pub sps_log2_ctu_size_minus5: u8,
    pub sps_ptl_dpb_hrd_params_present_flag: u8,
    pub sps_gdr_enabled_flag: u8,
    pub sps_ref_pic_resampling_enabled_flag: u8,
    pub sps_res_change_in_clvs_allowed_flag: u8,
    pub sps_pic_width_max_in_luma_samples: u32,
    pub sps_pic_height_max_in_luma_samples: u32,
    pub sps_conf_win_left_offset: u32,
    pub sps_conf_win_right_offset: u32,
    pub sps_conf_win_top_offset: u32,
    pub sps_conf_win_bottom_offset: u32,
    pub sps_subpic_info_present_flag: u8,
    pub sps_num_subpics_minus1: u32,
    pub sps_independent_subpics_flag: u8,
    pub sps_subpic_same_size_flag: u8,
    pub sps_subpic_ctu_top_left_x: [u32; VVC_MAX_SLICES],
    pub sps_subpic_ctu_top_left_y: [u32; VVC_MAX_SLICES],
    pub sps_subpic_width_minus1: [u32; VVC_MAX_SLICES],
    pub sps_subpic_height_minus1: [u32; VVC_MAX_SLICES],
    pub sps_subpic_id_len_minus1: u32,
    pub sps_subpic_id_mapping_explicitly_signalled_flag: u8,
    pub sps_subpic_id: [u32; VVC_MAX_SLICES],
    pub sps_bitdepth_minus8: u32,
    pub sps_entropy_coding_sync_enabled_flag: u8,
    pub sps_entry_point_offsets_present_flag: u8,
    pub sps_log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_poc_msb_cycle_flag: u8,
    pub sps_poc_msb_cycle_len_minus1: u32,
    pub sps_num_extra_ph_bytes: u8,
    pub sps_extra_ph_bit_present_flag: [u8; 16],
    pub sps_num_extra_sh_bytes: u8,
    pub sps_extra_sh_bit_present_flag: [u8; 16],
    pub sps_log2_min_luma_coding_block_size_minus2: u32,
    pub sps_partition_constraints_override_enabled_flag: u8,
    pub sps_log2_diff_min_qt_min_cb_intra_slice_luma: u32,
    pub sps_max_mtt_hierarchy_depth_intra_slice_luma: u32,
    pub sps_log2_diff_max_bt_min_qt_intra_slice_luma: u32,
    pub sps_log2_diff_max_tt_min_qt_intra_slice_luma: u32,
    pub sps_qtbtt_dual_tree_intra_flag: u8,
    pub sps_log2_diff_min_qt_min_cb_intra_slice_chroma: u32,
    pub sps_max_mtt_hierarchy_depth_intra_slice_chroma: u32,
    pub sps_log2_diff_max_bt_min_qt_intra_slice_chroma: u32,
    pub sps_log2_diff_max_tt_min_qt_intra_slice_chroma: u32,
    pub sps_log2_diff_min_qt_min_cb_inter_slice: u32,
    pub sps_max_mtt_hierarchy_depth_inter_slice: u32,
    pub sps_log2_diff_max_bt_min_qt_inter_slice: u32,
    pub sps_log2_diff_max_tt_min_qt_inter_slice: u32,
    pub sps_max_luma_transform_size_64_flag: u8,
    pub sps_transform_skip_enabled_flag: u8,
    pub sps_joint_cbcr_enabled_flag: u8,
    pub sps_sao_enabled_flag: u8,
    pub sps_alf_enabled_flag: u8,
    pub sps_ccalf_enabled_flag: u8,
    pub sps_lmcs_enabled_flag: u8,
    pub sps_weighted_pred_flag: u8,
    pub sps_weighted_bipred_flag: u8,
    pub sps_long_term_ref_pics_flag: u8,
    pub sps_inter_layer_prediction_enabled_flag: u8,
    pub sps_idr_rpl_present_flag: u8,
    pub sps_rpl1_same_as_rpl0_flag: u8,
    pub sps_num_ref_pic_lists: [u32; 2],
    pub sps_ref_pic_list_struct: [[H266RefPicListStruct; VVC_MAX_REF_PIC_LISTS]; 2],
    pub sps_ref_wraparound_enabled_flag: u8,
    pub sps_temporal_mvp_enabled_flag: u8,
    pub sps_sbtmvp_enabled_flag: u8,
    pub sps_amvr_enabled_flag: u8,
    pub sps_bdof_enabled_flag: u8,
    pub sps_bdof_control_present_in_ph_flag: u8,
    pub sps_smvd_enabled_flag: u8,
    pub sps_dmvr_enabled_flag: u8,
    pub sps_dmvr_control_present_in_ph_flag: u8,
    pub sps_mmvd_enabled_flag: u8,
    pub sps_mmvd_fullpel_only_enabled_flag: u8,
    pub sps_six_minus_max_num_merge_cand: u32,
    pub sps_sbt_enabled_flag: u8,
    pub sps_affine_enabled_flag: u8,
    pub sps_affine_prof_enabled_flag: u8,
    pub sps_prof_control_present_in_ph_flag: u8,
    pub sps_bcw_enabled_flag: u8,
    pub sps_ciip_enabled_flag: u8,
    pub sps_gpm_enabled_flag: u8,
    pub sps_log2_parallel_merge_level_minus2: u32,
    pub sps_isp_enabled_flag: u8,
    pub sps_mrl_enabled_flag: u8,
    pub sps_mip_enabled_flag: u8,
    pub sps_cclm_enabled_flag: u8,
    pub sps_chroma_horizontal_collocated_flag: u8,
    pub sps_chroma_vertical_collocated_flag: u8,
    pub sps_palette_enabled_flag: u8,
    pub sps_act_enabled_flag: u8,
    pub sps_ibc_enabled_flag: u8,
    pub sps_ladf_enabled_flag: u8,
    pub sps_explicit_scaling_list_enabled_flag: u8,
    pub sps_dep_quant_enabled_flag: u8,
    pub sps_sign_data_hiding_enabled_flag: u8,
    pub sps_virtual_boundaries_enabled_flag: u8,
    pub sps_virtual_boundaries_present_flag: u8,
    pub sps_num_ver_virtual_boundaries: u32,
    pub sps_num_hor_virtual_boundaries: u32,
    pub sps_timing_hrd_params_present_flag: u8,
    pub sps_field_seq_flag: u8,
    pub sps_vui_parameters_present_flag: u8,
    pub sps_extension_flag: u8,
}

impl Default for H266Sps {
    fn default() -> Self {
        Self {
            sps_seq_parameter_set_id: 0,
            sps_video_parameter_set_id: 0,
            sps_max_sublayers_minus1: 0,
            sps_chroma_format_idc: 0,
            sps_log2_ctu_size_minus5: 0,
            sps_ptl_dpb_hrd_params_present_flag: 0,
            sps_gdr_enabled_flag: 0,
            sps_ref_pic_resampling_enabled_flag: 0,
            sps_res_change_in_clvs_allowed_flag: 0,
            sps_pic_width_max_in_luma_samples: 0,
            sps_pic_height_max_in_luma_samples: 0,
            sps_conf_win_left_offset: 0,
            sps_conf_win_right_offset: 0,
            sps_conf_win_top_offset: 0,
            sps_conf_win_bottom_offset: 0,
            sps_subpic_info_present_flag: 0,
            sps_num_subpics_minus1: 0,
            sps_independent_subpics_flag: 0,
            sps_subpic_same_size_flag: 0,
            sps_subpic_ctu_top_left_x: [0; VVC_MAX_SLICES],
            sps_subpic_ctu_top_left_y: [0; VVC_MAX_SLICES],
            sps_subpic_width_minus1: [0; VVC_MAX_SLICES],
            sps_subpic_height_minus1: [0; VVC_MAX_SLICES],
            sps_subpic_id_len_minus1: 0,
            sps_subpic_id_mapping_explicitly_signalled_flag: 0,
            sps_subpic_id: [0; VVC_MAX_SLICES],
            sps_bitdepth_minus8: 0,
            sps_entropy_coding_sync_enabled_flag: 0,
            sps_entry_point_offsets_present_flag: 0,
            sps_log2_max_pic_order_cnt_lsb_minus4: 0,
            sps_poc_msb_cycle_flag: 0,
            sps_poc_msb_cycle_len_minus1: 0,
            sps_num_extra_ph_bytes: 0,
            sps_extra_ph_bit_present_flag: [0; 16],
            sps_num_extra_sh_bytes: 0,
            sps_extra_sh_bit_present_flag: [0; 16],
            sps_log2_min_luma_coding_block_size_minus2: 0,
            sps_partition_constraints_override_enabled_flag: 0,
            sps_log2_diff_min_qt_min_cb_intra_slice_luma: 0,
            sps_max_mtt_hierarchy_depth_intra_slice_luma: 0,
            sps_log2_diff_max_bt_min_qt_intra_slice_luma: 0,
            sps_log2_diff_max_tt_min_qt_intra_slice_luma: 0,
            sps_qtbtt_dual_tree_intra_flag: 0,
            sps_log2_diff_min_qt_min_cb_intra_slice_chroma: 0,
            sps_max_mtt_hierarchy_depth_intra_slice_chroma: 0,
            sps_log2_diff_max_bt_min_qt_intra_slice_chroma: 0,
            sps_log2_diff_max_tt_min_qt_intra_slice_chroma: 0,
            sps_log2_diff_min_qt_min_cb_inter_slice: 0,
            sps_max_mtt_hierarchy_depth_inter_slice: 0,
            sps_log2_diff_max_bt_min_qt_inter_slice: 0,
            sps_log2_diff_max_tt_min_qt_inter_slice: 0,
            sps_max_luma_transform_size_64_flag: 0,
            sps_transform_skip_enabled_flag: 0,
            sps_joint_cbcr_enabled_flag: 0,
            sps_sao_enabled_flag: 0,
            sps_alf_enabled_flag: 0,
            sps_ccalf_enabled_flag: 0,
            sps_lmcs_enabled_flag: 0,
            sps_weighted_pred_flag: 0,
            sps_weighted_bipred_flag: 0,
            sps_long_term_ref_pics_flag: 0,
            sps_inter_layer_prediction_enabled_flag: 0,
            sps_idr_rpl_present_flag: 0,
            sps_rpl1_same_as_rpl0_flag: 0,
            sps_num_ref_pic_lists: [0; 2],
            sps_ref_pic_list_struct: [[H266RefPicListStruct::default(); VVC_MAX_REF_PIC_LISTS]; 2],
            sps_ref_wraparound_enabled_flag: 0,
            sps_temporal_mvp_enabled_flag: 0,
            sps_sbtmvp_enabled_flag: 0,
            sps_amvr_enabled_flag: 0,
            sps_bdof_enabled_flag: 0,
            sps_bdof_control_present_in_ph_flag: 0,
            sps_smvd_enabled_flag: 0,
            sps_dmvr_enabled_flag: 0,
            sps_dmvr_control_present_in_ph_flag: 0,
            sps_mmvd_enabled_flag: 0,
            sps_mmvd_fullpel_only_enabled_flag: 0,
            sps_six_minus_max_num_merge_cand: 0,
            sps_sbt_enabled_flag: 0,
            sps_affine_enabled_flag: 0,
            sps_affine_prof_enabled_flag: 0,
            sps_prof_control_present_in_ph_flag: 0,
            sps_bcw_enabled_flag: 0,
            sps_ciip_enabled_flag: 0,
            sps_gpm_enabled_flag: 0,
            sps_log2_parallel_merge_level_minus2: 0,
            sps_isp_enabled_flag: 0,
            sps_mrl_enabled_flag: 0,
            sps_mip_enabled_flag: 0,
            sps_cclm_enabled_flag: 0,
            sps_chroma_horizontal_collocated_flag: 0,
            sps_chroma_vertical_collocated_flag: 0,
            sps_palette_enabled_flag: 0,
            sps_act_enabled_flag: 0,
            sps_ibc_enabled_flag: 0,
            sps_ladf_enabled_flag: 0,
            sps_explicit_scaling_list_enabled_flag: 0,
            sps_dep_quant_enabled_flag: 0,
            sps_sign_data_hiding_enabled_flag: 0,
            sps_virtual_boundaries_enabled_flag: 0,
            sps_virtual_boundaries_present_flag: 0,
            sps_num_ver_virtual_boundaries: 0,
            sps_num_hor_virtual_boundaries: 0,
            sps_timing_hrd_params_present_flag: 0,
            sps_field_seq_flag: 0,
            sps_vui_parameters_present_flag: 0,
            sps_extension_flag: 0,
        }
    }
}

/// `H266RawPPS` (the fields later syntax reads).
#[derive(Clone, Debug)]
pub(crate) struct H266Pps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub pps_mixed_nalu_types_in_pic_flag: u8,
    pub pps_pic_width_in_luma_samples: u32,
    pub pps_pic_height_in_luma_samples: u32,
    pub pps_conformance_window_flag: u8,
    pub pps_conf_win_left_offset: u32,
    pub pps_conf_win_right_offset: u32,
    pub pps_conf_win_top_offset: u32,
    pub pps_conf_win_bottom_offset: u32,
    pub pps_scaling_window_explicit_signalling_flag: u8,
    pub pps_scaling_win_left_offset: i32,
    pub pps_scaling_win_right_offset: i32,
    pub pps_scaling_win_top_offset: i32,
    pub pps_scaling_win_bottom_offset: i32,
    pub pps_output_flag_present_flag: u8,
    pub pps_no_pic_partition_flag: u8,
    pub pps_subpic_id_mapping_present_flag: u8,
    pub pps_num_subpics_minus1: u32,
    pub pps_subpic_id_len_minus1: u32,
    pub pps_subpic_id: [u32; VVC_MAX_SLICES],
    pub sub_pic_id_val: [u32; VVC_MAX_SLICES],
    pub num_tiles_in_pic: u32,
    pub pps_loop_filter_across_tiles_enabled_flag: u8,
    pub pps_rect_slice_flag: u8,
    pub pps_single_slice_per_subpic_flag: u8,
    pub pps_num_slices_in_pic_minus1: u32,
    pub pps_tile_idx_delta_present_flag: u8,
    pub pps_slice_width_in_tiles_minus1: [u32; VVC_MAX_SLICES],
    pub pps_slice_height_in_tiles_minus1: [u32; VVC_MAX_SLICES],
    pub pps_num_exp_slices_in_tile: [u32; VVC_MAX_SLICES],
    pub pps_exp_slice_height_in_ctus_minus1: [u32; VVC_MAX_SLICES],
    pub pps_tile_idx_delta_val: [i32; VVC_MAX_SLICES],
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    pub col_width_val: [u32; VVC_MAX_TILE_COLUMNS],
    pub row_height_val: [u32; VVC_MAX_TILE_ROWS],
    pub num_slices_in_tile: [u32; VVC_MAX_SLICES],
    pub slice_height_in_ctus: [u32; VVC_MAX_SLICES],
    pub slice_top_left_tile_idx: [u32; VVC_MAX_SLICES],
    pub num_slices_in_subpic: [u32; VVC_MAX_SLICES],
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub pps_cabac_init_present_flag: u8,
    pub pps_num_ref_idx_default_active_minus1: [u32; 2],
    pub pps_rpl1_idx_present_flag: u8,
    pub pps_weighted_pred_flag: u8,
    pub pps_weighted_bipred_flag: u8,
    pub pps_ref_wraparound_enabled_flag: u8,
    pub pps_pic_width_minus_wraparound_offset: u32,
    pub pps_init_qp_minus26: i32,
    pub pps_cu_qp_delta_enabled_flag: u8,
    pub pps_chroma_tool_offsets_present_flag: u8,
    pub pps_cb_qp_offset: i32,
    pub pps_cr_qp_offset: i32,
    pub pps_joint_cbcr_qp_offset_present_flag: u8,
    pub pps_joint_cbcr_qp_offset_value: i32,
    pub pps_slice_chroma_qp_offsets_present_flag: u8,
    pub pps_cu_chroma_qp_offset_list_enabled_flag: u8,
    pub pps_deblocking_filter_control_present_flag: u8,
    pub pps_deblocking_filter_override_enabled_flag: u8,
    pub pps_deblocking_filter_disabled_flag: u8,
    pub pps_dbf_info_in_ph_flag: u8,
    pub pps_luma_beta_offset_div2: i32,
    pub pps_luma_tc_offset_div2: i32,
    pub pps_cb_beta_offset_div2: i32,
    pub pps_cb_tc_offset_div2: i32,
    pub pps_cr_beta_offset_div2: i32,
    pub pps_cr_tc_offset_div2: i32,
    pub pps_rpl_info_in_ph_flag: u8,
    pub pps_sao_info_in_ph_flag: u8,
    pub pps_alf_info_in_ph_flag: u8,
    pub pps_wp_info_in_ph_flag: u8,
    pub pps_qp_delta_info_in_ph_flag: u8,
    pub pps_picture_header_extension_present_flag: u8,
    pub pps_slice_header_extension_present_flag: u8,
    pub pps_extension_flag: u8,
}

impl Default for H266Pps {
    fn default() -> Self {
        Self {
            pps_pic_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            pps_mixed_nalu_types_in_pic_flag: 0,
            pps_pic_width_in_luma_samples: 0,
            pps_pic_height_in_luma_samples: 0,
            pps_conformance_window_flag: 0,
            pps_conf_win_left_offset: 0,
            pps_conf_win_right_offset: 0,
            pps_conf_win_top_offset: 0,
            pps_conf_win_bottom_offset: 0,
            pps_scaling_window_explicit_signalling_flag: 0,
            pps_scaling_win_left_offset: 0,
            pps_scaling_win_right_offset: 0,
            pps_scaling_win_top_offset: 0,
            pps_scaling_win_bottom_offset: 0,
            pps_output_flag_present_flag: 0,
            pps_no_pic_partition_flag: 0,
            pps_subpic_id_mapping_present_flag: 0,
            pps_num_subpics_minus1: 0,
            pps_subpic_id_len_minus1: 0,
            pps_subpic_id: [0; VVC_MAX_SLICES],
            sub_pic_id_val: [0; VVC_MAX_SLICES],
            num_tiles_in_pic: 0,
            pps_loop_filter_across_tiles_enabled_flag: 0,
            pps_rect_slice_flag: 0,
            pps_single_slice_per_subpic_flag: 0,
            pps_num_slices_in_pic_minus1: 0,
            pps_tile_idx_delta_present_flag: 0,
            pps_slice_width_in_tiles_minus1: [0; VVC_MAX_SLICES],
            pps_slice_height_in_tiles_minus1: [0; VVC_MAX_SLICES],
            pps_num_exp_slices_in_tile: [0; VVC_MAX_SLICES],
            pps_exp_slice_height_in_ctus_minus1: [0; VVC_MAX_SLICES],
            pps_tile_idx_delta_val: [0; VVC_MAX_SLICES],
            num_tile_columns: 0,
            num_tile_rows: 0,
            col_width_val: [0; VVC_MAX_TILE_COLUMNS],
            row_height_val: [0; VVC_MAX_TILE_ROWS],
            num_slices_in_tile: [0; VVC_MAX_SLICES],
            slice_height_in_ctus: [0; VVC_MAX_SLICES],
            slice_top_left_tile_idx: [0; VVC_MAX_SLICES],
            num_slices_in_subpic: [0; VVC_MAX_SLICES],
            pps_loop_filter_across_slices_enabled_flag: 0,
            pps_cabac_init_present_flag: 0,
            pps_num_ref_idx_default_active_minus1: [0; 2],
            pps_rpl1_idx_present_flag: 0,
            pps_weighted_pred_flag: 0,
            pps_weighted_bipred_flag: 0,
            pps_ref_wraparound_enabled_flag: 0,
            pps_pic_width_minus_wraparound_offset: 0,
            pps_init_qp_minus26: 0,
            pps_cu_qp_delta_enabled_flag: 0,
            pps_chroma_tool_offsets_present_flag: 0,
            pps_cb_qp_offset: 0,
            pps_cr_qp_offset: 0,
            pps_joint_cbcr_qp_offset_present_flag: 0,
            pps_joint_cbcr_qp_offset_value: 0,
            pps_slice_chroma_qp_offsets_present_flag: 0,
            pps_cu_chroma_qp_offset_list_enabled_flag: 0,
            pps_deblocking_filter_control_present_flag: 0,
            pps_deblocking_filter_override_enabled_flag: 0,
            pps_deblocking_filter_disabled_flag: 0,
            pps_dbf_info_in_ph_flag: 0,
            pps_luma_beta_offset_div2: 0,
            pps_luma_tc_offset_div2: 0,
            pps_cb_beta_offset_div2: 0,
            pps_cb_tc_offset_div2: 0,
            pps_cr_beta_offset_div2: 0,
            pps_cr_tc_offset_div2: 0,
            pps_rpl_info_in_ph_flag: 0,
            pps_sao_info_in_ph_flag: 0,
            pps_alf_info_in_ph_flag: 0,
            pps_wp_info_in_ph_flag: 0,
            pps_qp_delta_info_in_ph_flag: 0,
            pps_picture_header_extension_present_flag: 0,
            pps_slice_header_extension_present_flag: 0,
            pps_extension_flag: 0,
        }
    }
}

/// `H266RawPictureHeader` (the fields the filter observes).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H266Ph {
    pub ph_gdr_or_irap_pic_flag: u8,
    pub ph_inter_slice_allowed_flag: u8,
    pub ph_pic_parameter_set_id: u32,
}

/// One unit of the fragment.
#[derive(Clone, Debug)]
pub(crate) struct H266Unit {
    pub type_: u32,
    pub layer_id: u8,
    pub temporal_id_plus1: u8,
    /// RBSP data (emulation prevention removed, trailing zeroes trimmed).
    pub data: Vec<u8>,
    /// `H266RawPH` for PH units.
    pub ph: Option<H266Ph>,
    /// Slice units: whether the picture header is embedded in the slice
    /// header, the slice type and the embedded picture header.
    pub slice: Option<H266SliceInfo>,
}

/// Slice header prefix information.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H266SliceInfo {
    pub sh_picture_header_in_slice_header_flag: u8,
    pub sh_slice_type: u8,
    pub sh_picture_header: H266Ph,
}

/// `CodedBitstreamH266Context`: parameter sets and current picture header.
#[derive(Clone, Debug)]
pub(crate) struct H266Cbs {
    pub vps_present: [bool; VVC_MAX_SPS_COUNT],
    pub sps: [Option<Box<H266Sps>>; VVC_MAX_SPS_COUNT],
    pub pps: [Option<Box<H266Pps>>; VVC_MAX_PPS_COUNT],
    pub ph: Option<H266Ph>,
    /// `CodedBitstreamH2645Context` state.
    pub mp4: bool,
    pub nal_length_size: usize,
}

impl Default for H266Cbs {
    fn default() -> Self {
        Self {
            vps_present: [false; VVC_MAX_SPS_COUNT],
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            ph: None,
            mp4: false,
            nal_length_size: 0,
        }
    }
}

impl H266Cbs {
    pub(crate) fn sps(&self, id: u32) -> Option<&H266Sps> {
        self.sps.get(id as usize)?.as_deref()
    }

    pub(crate) fn pps(&self, id: u32) -> Option<&H266Pps> {
        self.pps.get(id as usize)?.as_deref()
    }
}

// ---------------------------------------------------------------------------
// Syntax helpers (cbs_h266_syntax_template.c, read side)
// ---------------------------------------------------------------------------

/// `nal_unit_header()`; `expected_nal_unit_type < 0` means `ub(5)`.
fn read_nal_unit_header(
    r: &mut CbsReader,
    expected_nal_unit_type: i32,
) -> Result<(u8, u8, u8), i32> {
    r.fixed(1, 0)?; // forbidden_zero_bit
    let _nuh_reserved_zero_bit = r.flag()?;
    let layer_id = r.u(6, 0, 55)? as u8;
    let type_ = if expected_nal_unit_type >= 0 {
        r.u(5, expected_nal_unit_type as u32, expected_nal_unit_type as u32)?
    } else {
        r.ub(5)?
    };
    let temporal_id_plus1 = r.u(3, 1, 7)? as u8;
    Ok((type_ as u8, layer_id, temporal_id_plus1))
}

/// `general_constraints_info()`.
fn read_general_constraints_info(r: &mut CbsReader) -> Result<(), i32> {
    let gci_present_flag = r.flag()?;
    if gci_present_flag != 0 {
        // general
        r.flag()?; // gci_intra_only_constraint_flag
        r.flag()?; // gci_all_layers_independent_constraint_flag
        r.flag()?; // gci_one_au_only_constraint_flag
        // picture format
        r.u(4, 0, 8)?; // gci_sixteen_minus_max_bitdepth_constraint_idc
        r.ub(2)?; // gci_three_minus_max_chroma_format_constraint_idc
        // NAL unit type related
        for _ in 0..10 {
            r.flag()?;
        }
        // tile, slice, subpicture partitioning
        for _ in 0..6 {
            r.flag()?;
        }
        // CTU and block partitioning
        r.ub(2)?; // gci_three_minus_max_log2_ctu_size_constraint_idc
        for _ in 0..3 {
            r.flag()?;
        }
        // intra
        for _ in 0..6 {
            r.flag()?;
        }
        // inter
        for _ in 0..17 {
            r.flag()?;
        }
        // transform, quantization, residual
        for _ in 0..13 {
            r.flag()?;
        }
        // loop filter
        for _ in 0..6 {
            r.flag()?;
        }
        let gci_num_additional_bits = r.ub(8)?;
        let num_additional_bits_used;
        if gci_num_additional_bits > 5 {
            for _ in 0..6 {
                r.flag()?;
            }
            num_additional_bits_used = 6;
        } else {
            num_additional_bits_used = 0;
        }
        for _ in 0..gci_num_additional_bits.saturating_sub(num_additional_bits_used) {
            r.flag()?;
        }
    }
    while r.byte_alignment() != 0 {
        r.fixed(1, 0)?; // gci_alignment_zero_bit
    }
    Ok(())
}

/// `profile_tier_level()`.
fn read_profile_tier_level(
    r: &mut CbsReader,
    profile_tier_present_flag: bool,
    max_num_sub_layers_minus1: u32,
) -> Result<(), i32> {
    if profile_tier_present_flag {
        r.ub(7)?; // general_profile_idc
        r.flag()?; // general_tier_flag
    }
    r.ub(8)?; // general_level_idc
    r.flag()?; // ptl_frame_only_constraint_flag
    r.flag()?; // ptl_multilayer_enabled_flag
    if profile_tier_present_flag {
        read_general_constraints_info(r)?;
    }
    let mut ptl_sublayer_level_present_flag = [0u8; VVC_MAX_SUBLAYERS];
    let mut i = max_num_sub_layers_minus1 as i32 - 1;
    while i >= 0 {
        ptl_sublayer_level_present_flag[i as usize] = r.flag()?;
        i -= 1;
    }
    while r.byte_alignment() != 0 {
        r.flag()?; // ptl_reserved_zero_bit
    }
    let mut i = max_num_sub_layers_minus1 as i32 - 1;
    while i >= 0 {
        if ptl_sublayer_level_present_flag[i as usize] != 0 {
            r.ub(8)?; // sublayer_level_idc
        }
        i -= 1;
    }
    if profile_tier_present_flag {
        let ptl_num_sub_profiles = r.ub(8)?;
        for _ in 0..ptl_num_sub_profiles {
            r.ub(32)?; // general_sub_profile_idc
        }
    }
    Ok(())
}

/// `vui_parameters()`.
fn read_vui_parameters(r: &mut CbsReader, chroma_format_idc: u8) -> Result<(), i32> {
    let progressive = r.flag()?; // vui_progressive_source_flag
    let interlaced = r.flag()?; // vui_interlaced_source_flag
    r.flag()?; // vui_non_packed_constraint_flag
    r.flag()?; // vui_non_projected_constraint_flag
    let aspect_ratio_info_present_flag = r.flag()?;
    if aspect_ratio_info_present_flag != 0 {
        r.flag()?; // vui_aspect_ratio_constant_flag
        let aspect_ratio_idc = r.ub(8)?;
        if aspect_ratio_idc == 255 {
            r.ub(16)?; // vui_sar_width
            r.ub(16)?; // vui_sar_height
        }
    }
    let overscan_info_present_flag = r.flag()?;
    if overscan_info_present_flag != 0 {
        r.flag()?; // vui_overscan_appropriate_flag
    }
    let colour_description_present_flag = r.flag()?;
    if colour_description_present_flag != 0 {
        r.ub(8)?; // vui_colour_primaries
        r.ub(8)?; // vui_transfer_characteristics
        r.ub(8)?; // vui_matrix_coeffs
        r.flag()?; // vui_full_range_flag
    }
    let chroma_loc_info_present_flag = r.flag()?;
    if chroma_format_idc != 1 && chroma_loc_info_present_flag != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if chroma_loc_info_present_flag != 0 {
        if progressive != 0 && interlaced == 0 {
            r.ue(0, 6)?; // vui_chroma_sample_loc_type_frame
        } else {
            r.ue(0, 6)?; // vui_chroma_sample_loc_type_top_field
            r.ue(0, 6)?; // vui_chroma_sample_loc_type_bottom_field
        }
    }
    Ok(())
}

/// `ff_cbs_h2645_payload_extension_present`.
fn payload_extension_present(r: &CbsReader, payload_size: u32, cur_pos: i32) -> bool {
    let bits_left = 8 * payload_size as i32 - cur_pos;
    bits_left > 0
        && (bits_left > 7
            || r.show_bits(bits_left) & max_uint_bits(bits_left as u32 - 1) != 0)
}

/// `payload_extension()` (read side): the extension bits are discarded.
fn read_payload_extension(
    r: &mut CbsReader,
    payload_size: u32,
    cur_pos: i32,
) -> Result<(), i32> {
    if !payload_extension_present(r, payload_size, cur_pos) {
        return Ok(());
    }
    let bits_left = 8 * payload_size as i32 - cur_pos;
    // tmp = *rw; if (bits_left > 8) skip_bits_long(&tmp, bits_left - 8);
    // payload_zero_bits = get_bits(&tmp, FFMIN(bits_left, 8));
    let peek_at = r.position() + (bits_left - 8).max(0);
    let n = bits_left.min(8);
    let mut tmp = *r;
    tmp.skip_bits_long(peek_at - r.position());
    let payload_zero_bits = tmp.get_bits(n);
    if payload_zero_bits == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let payload_zero_bits = payload_zero_bits.trailing_zeros() as i32;
    let bit_length = bits_left - payload_zero_bits - 1;
    for _ in 0..bit_length {
        r.get_bits(1);
    }
    Ok(())
}

/// `vui_payload()`.
fn read_vui_payload(
    r: &mut CbsReader,
    vui_payload_size: u32,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    let start_position = r.position();
    read_vui_parameters(r, chroma_format_idc)?;
    let current_position = r.position() - start_position;

    if current_position < 8 * vui_payload_size as i32 {
        read_payload_extension(r, vui_payload_size, current_position)?;
        r.fixed(1, 1)?; // vui_payload_bit_equal_to_one
        while r.byte_alignment() != 0 {
            r.fixed(1, 0)?; // vui_payload_bit_equal_to_zero
        }
    }
    Ok(())
}

/// `extension_data()` (read side): the bits are discarded.
fn read_extension_data(r: &mut CbsReader) -> Result<(), i32> {
    while r.more_rbsp_data() {
        r.skip_bits_long(1);
    }
    Ok(())
}

/// `dpb_parameters()`.
fn read_dpb_parameters(
    r: &mut CbsReader,
    max_sublayers_minus1: u8,
    sublayer_info_flag: u8,
) -> Result<(), i32> {
    let first = if sublayer_info_flag != 0 {
        0
    } else {
        max_sublayers_minus1
    };
    for _ in first..=max_sublayers_minus1 {
        let dpb_max_dec_pic_buffering_minus1 = r.ue(0, VVC_MAX_DPB_SIZE as u32 - 1)?;
        r.ue(0, dpb_max_dec_pic_buffering_minus1)?; // dpb_max_num_reorder_pics
        r.ue(0, u32::MAX - 1)?; // dpb_max_latency_increase_plus1
    }
    Ok(())
}

/// `ref_pic_list_struct()`.
///
/// Documented limit: single-layer streams (the C code derives the direct
/// reference layer count from the full VPS; with one layer it is 0).
#[allow(clippy::too_many_arguments)]
fn read_ref_pic_list_struct(
    r: &mut CbsReader,
    list_idx: u8,
    rpls_idx: u8,
    sps: &H266Sps,
) -> Result<H266RefPicListStruct, i32> {
    let mut current = H266RefPicListStruct::default();

    current.num_ref_entries = r.ue(0, VVC_MAX_REF_ENTRIES as u32)?;
    if sps.sps_long_term_ref_pics_flag != 0
        && u32::from(rpls_idx) < sps.sps_num_ref_pic_lists[list_idx as usize]
        && current.num_ref_entries > 0
    {
        current.ltrp_in_header_flag = r.flag()?;
    }
    if sps.sps_long_term_ref_pics_flag != 0
        && u32::from(rpls_idx) == sps.sps_num_ref_pic_lists[list_idx as usize]
    {
        // infer(ltrp_in_header_flag, 1)
        current.ltrp_in_header_flag = 1;
    }

    for i in 0..current.num_ref_entries as usize {
        if sps.sps_inter_layer_prediction_enabled_flag != 0 {
            current.inter_layer_ref_pic_flag[i] = r.flag()?;
        } else {
            current.inter_layer_ref_pic_flag[i] = 0;
        }

        if current.inter_layer_ref_pic_flag[i] == 0 {
            if sps.sps_long_term_ref_pics_flag != 0 {
                current.st_ref_pic_flag[i] = r.flag()?;
            } else {
                current.st_ref_pic_flag[i] = 1;
            }
            if current.st_ref_pic_flag[i] != 0 {
                let abs_delta_poc_st = r.ue(0, max_uint_bits(15))?;
                let abs_delta_poc_st = if (sps.sps_weighted_pred_flag != 0
                    || sps.sps_weighted_bipred_flag != 0)
                    && i != 0
                {
                    abs_delta_poc_st
                } else {
                    abs_delta_poc_st + 1
                };
                if abs_delta_poc_st > 0 {
                    r.flag()?; // strp_entry_sign_flag
                }
            } else if current.ltrp_in_header_flag == 0 {
                let bits = u32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4;
                r.ub(bits as i32)?; // rpls_poc_lsb_lt
            }
        } else {
            // Documented limit: no direct reference layers.
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(current)
}

/// `ref_pic_lists()`: returns the two resolved reference picture lists.
fn read_ref_pic_lists(
    r: &mut CbsReader,
    sps: &H266Sps,
    pps: &H266Pps,
) -> Result<[H266RefPicListStruct; 2], i32> {
    let mut rpl_ref_list = [H266RefPicListStruct::default(); 2];
    let mut rpl_sps_flag = [0u8; 2];
    let mut rpl_idx = [0u32; 2];

    for i in 0..2usize {
        if sps.sps_num_ref_pic_lists[i] > 0
            && (i == 0 || (i == 1 && pps.pps_rpl1_idx_present_flag != 0))
        {
            rpl_sps_flag[i] = r.flag()?;
        } else if sps.sps_num_ref_pic_lists[i] == 0 {
            rpl_sps_flag[i] = 0;
        } else if pps.pps_rpl1_idx_present_flag == 0 && i == 1 {
            rpl_sps_flag[1] = rpl_sps_flag[0];
        }

        if rpl_sps_flag[i] != 0 {
            if sps.sps_num_ref_pic_lists[i] > 1
                && (i == 0 || (i == 1 && pps.pps_rpl1_idx_present_flag != 0))
            {
                let bits = ceil_log2(sps.sps_num_ref_pic_lists[i]) as i32;
                rpl_idx[i] = r.u(bits, 0, sps.sps_num_ref_pic_lists[i] - 1)?;
            } else if sps.sps_num_ref_pic_lists[i] == 1 {
                rpl_idx[i] = 0;
            } else if i == 1 && pps.pps_rpl1_idx_present_flag == 0 {
                rpl_idx[1] = rpl_idx[0];
            } else {
                return Err(-116); // AVERROR_PATCHWELCOME
            }
            rpl_ref_list[i] = sps.sps_ref_pic_list_struct[i][rpl_idx[i] as usize];
        } else {
            rpl_ref_list[i] = read_ref_pic_list_struct(
                r,
                i as u8,
                sps.sps_num_ref_pic_lists[i] as u8,
                sps,
            )?;
        }

        let ref_list = &rpl_ref_list[i];
        let mut num_ltrp_entries = 0usize;
        for k in 0..ref_list.num_ref_entries as usize {
            if ref_list.inter_layer_ref_pic_flag[k] == 0 && ref_list.st_ref_pic_flag[k] == 0 {
                num_ltrp_entries += 1;
            }
        }

        for _ in 0..num_ltrp_entries {
            if ref_list.ltrp_in_header_flag != 0 {
                r.ub(i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4)?;
            }
            let delta_poc_msb_cycle_present_flag = r.flag()?;
            if delta_poc_msb_cycle_present_flag != 0 {
                let max = 1u32 << (32 - sps.sps_log2_max_pic_order_cnt_lsb_minus4 - 4);
                r.ue(0, max)?;
            }
        }
    }
    Ok(rpl_ref_list)
}

/// `general_timing_hrd_parameters()`; returns
/// `(nal_present, vcl_present, du_present, hrd_cpb_cnt_minus1)`.
fn read_general_timing_hrd_parameters(r: &mut CbsReader) -> Result<(bool, bool, bool, u32), i32> {
    r.ub(32)?; // num_units_in_tick
    r.u(32, 1, u32::MAX)?; // time_scale
    let general_nal_hrd_params_present_flag = r.flag()? != 0;
    let general_vcl_hrd_params_present_flag = r.flag()? != 0;
    let mut general_du_hrd_params_present_flag = false;
    let mut hrd_cpb_cnt_minus1 = 0;

    if general_nal_hrd_params_present_flag || general_vcl_hrd_params_present_flag {
        r.flag()?; // general_same_pic_timing_in_all_ols_flag
        general_du_hrd_params_present_flag = r.flag()? != 0;
        if general_du_hrd_params_present_flag {
            r.ub(8)?; // tick_divisor_minus2
        }
        r.ub(4)?; // bit_rate_scale
        r.ub(4)?; // cpb_size_scale
        if general_du_hrd_params_present_flag {
            r.ub(4)?; // cpb_size_du_scale
        }
        hrd_cpb_cnt_minus1 = r.ue(0, 31)?;
    }
    Ok((
        general_nal_hrd_params_present_flag,
        general_vcl_hrd_params_present_flag,
        general_du_hrd_params_present_flag,
        hrd_cpb_cnt_minus1,
    ))
}

/// `sublayer_hrd_parameters()`.
fn read_sublayer_hrd_parameters(r: &mut CbsReader, hrd_cpb_cnt_minus1: u32, du: bool) -> Result<(), i32> {
    for _ in 0..=hrd_cpb_cnt_minus1 {
        r.ue(0, u32::MAX - 1)?; // bit_rate_value_minus1
        r.ue(0, u32::MAX - 1)?; // cpb_size_value_minus1
        if du {
            r.ue(0, u32::MAX - 1)?; // cpb_size_du_value_minus1
            r.ue(0, u32::MAX - 1)?; // bit_rate_du_value_minus1
        }
        r.flag()?; // cbr_flag
    }
    Ok(())
}

/// `ols_timing_hrd_parameters()`.
fn read_ols_timing_hrd_parameters(
    r: &mut CbsReader,
    first_sublayer: u8,
    max_sublayers_minus1: u8,
    general_nal_present: bool,
    general_vcl_present: bool,
    general_du_present: bool,
    hrd_cpb_cnt_minus1: u32,
) -> Result<(), i32> {
    for _ in first_sublayer..=max_sublayers_minus1 {
        let fixed_pic_rate_general_flag = r.flag()?;
        let fixed_pic_rate_within_cvs_flag = if fixed_pic_rate_general_flag == 0 {
            r.flag()?
        } else {
            1
        };
        if fixed_pic_rate_within_cvs_flag != 0 {
            r.ue(0, 2047)?; // elemental_duration_in_tc_minus1
        } else if (general_nal_present || general_vcl_present) && hrd_cpb_cnt_minus1 == 0 {
            r.flag()?; // low_delay_hrd_flag
        }
        if general_nal_present {
            read_sublayer_hrd_parameters(r, hrd_cpb_cnt_minus1, general_du_present)?;
        }
        if general_vcl_present {
            read_sublayer_hrd_parameters(r, hrd_cpb_cnt_minus1, general_du_present)?;
        }
    }
    Ok(())
}

/// `sps()` (read side).
fn read_sps(r: &mut CbsReader, vps_present: &mut [bool; VVC_MAX_SPS_COUNT]) -> Result<H266Sps, i32> {
    const SUB_WIDTH_C: [u32; 4] = [1, 2, 2, 1];
    const SUB_HEIGHT_C: [u32; 4] = [1, 2, 1, 1];

    let mut sps = H266Sps::default();

    let (_type, layer_id, _tid) = read_nal_unit_header(r, VVC_SPS_NUT as i32)?;

    sps.sps_seq_parameter_set_id = r.ub(4)? as u8;
    sps.sps_video_parameter_set_id = r.ub(4)? as u8;
    if sps.sps_video_parameter_set_id == 0 && !vps_present[0] {
        // Fake VPS created by the C code when the SPS has no VPS.
        vps_present[0] = true;
    }
    let _ = layer_id;

    sps.sps_max_sublayers_minus1 = r.u(3, 0, VVC_MAX_SUBLAYERS as u32 - 1)? as u8;
    sps.sps_chroma_format_idc = r.u(2, 0, 3)? as u8;
    let sub_width_c = SUB_WIDTH_C[sps.sps_chroma_format_idc as usize];
    let sub_height_c = SUB_HEIGHT_C[sps.sps_chroma_format_idc as usize];

    sps.sps_log2_ctu_size_minus5 = r.u(2, 0, 3)? as u8;
    let ctb_log2_size_y = u32::from(sps.sps_log2_ctu_size_minus5) + 5;
    let ctb_size_y = 1u32 << ctb_log2_size_y;

    sps.sps_ptl_dpb_hrd_params_present_flag = r.flag()?;
    if sps.sps_ptl_dpb_hrd_params_present_flag != 0 {
        read_profile_tier_level(r, true, u32::from(sps.sps_max_sublayers_minus1))?;
    }
    sps.sps_gdr_enabled_flag = r.flag()?;
    sps.sps_ref_pic_resampling_enabled_flag = r.flag()?;
    if sps.sps_ref_pic_resampling_enabled_flag != 0 {
        sps.sps_res_change_in_clvs_allowed_flag = r.flag()?;
    } else {
        sps.sps_res_change_in_clvs_allowed_flag = 0;
    }

    sps.sps_pic_width_max_in_luma_samples = r.ue(1, VVC_MAX_WIDTH)?;
    sps.sps_pic_height_max_in_luma_samples = r.ue(1, VVC_MAX_HEIGHT)?;

    let sps_conformance_window_flag = r.flag()?;
    if sps_conformance_window_flag != 0 {
        let max_offsets_x = (sps.sps_pic_width_max_in_luma_samples - 1) / sub_width_c;
        let max_offsets_y = (sps.sps_pic_height_max_in_luma_samples - 1) / sub_height_c;
        sps.sps_conf_win_left_offset = r.ue(0, max_offsets_x)?;
        sps.sps_conf_win_right_offset = r.ue(0, max_offsets_x - sps.sps_conf_win_left_offset)?;
        sps.sps_conf_win_top_offset = r.ue(0, max_offsets_y)?;
        sps.sps_conf_win_bottom_offset = r.ue(0, max_offsets_y - sps.sps_conf_win_top_offset)?;
    } else {
        sps.sps_conf_win_left_offset = 0;
        sps.sps_conf_win_right_offset = 0;
        sps.sps_conf_win_top_offset = 0;
        sps.sps_conf_win_bottom_offset = 0;
    }

    let tmp_width_val = ceil_rshift(sps.sps_pic_width_max_in_luma_samples, ctb_log2_size_y);
    let tmp_height_val = ceil_rshift(sps.sps_pic_height_max_in_luma_samples, ctb_log2_size_y);
    let mut max_width_minus1 = tmp_width_val - 1;
    let mut max_height_minus1 = tmp_height_val - 1;

    sps.sps_subpic_info_present_flag = r.u(
        1,
        0,
        u32::from(sps.sps_res_change_in_clvs_allowed_flag == 0),
    )? as u8;
    if sps.sps_subpic_info_present_flag != 0 {
        sps.sps_num_subpics_minus1 = r.ue(0, VVC_MAX_SLICES as u32 - 1)?;
        if sps.sps_num_subpics_minus1 > 0 {
            sps.sps_independent_subpics_flag = r.flag()?;
            sps.sps_subpic_same_size_flag = r.flag()?;
        }

        if sps.sps_num_subpics_minus1 > 0 {
            let wlen = ceil_log2(tmp_width_val) as i32;
            let hlen = ceil_log2(tmp_height_val) as i32;
            // infer(sps_subpic_ctu_top_left_x[0], 0); y[0] = 0
            if sps.sps_pic_width_max_in_luma_samples > ctb_size_y {
                sps.sps_subpic_width_minus1[0] = r.u(wlen, 0, max_width_minus1)?;
            } else {
                sps.sps_subpic_width_minus1[0] = max_width_minus1;
            }
            if sps.sps_pic_height_max_in_luma_samples > ctb_size_y {
                sps.sps_subpic_height_minus1[0] = r.u(hlen, 0, max_height_minus1)?;
            } else {
                sps.sps_subpic_height_minus1[0] = max_height_minus1;
            }
            if sps.sps_independent_subpics_flag == 0 {
                r.flag()?; // sps_subpic_treated_as_pic_flag[0]
                r.flag()?; // sps_loop_filter_across_subpic_enabled_flag[0]
            }
            for i in 1..=sps.sps_num_subpics_minus1 as usize {
                if sps.sps_subpic_same_size_flag == 0 {
                    let win_right_edge = sps.sps_pic_width_max_in_luma_samples as i32
                        - sps.sps_conf_win_right_offset as i32 * sub_width_c as i32;
                    let win_bottom_edge = sps.sps_pic_height_max_in_luma_samples as i32
                        - sps.sps_conf_win_bottom_offset as i32 * sub_height_c as i32;
                    let win_left_edge = sps.sps_conf_win_left_offset as i32 * sub_width_c as i32;
                    let win_top_edge = sps.sps_conf_win_top_offset as i32 * sub_height_c as i32;
                    let win_left_edge_ctus = ceil_rshift(win_left_edge as u32, ctb_log2_size_y);
                    let win_right_edge_ctus = ceil_rshift(win_right_edge as u32, ctb_log2_size_y);
                    let win_top_edge_ctus = ceil_rshift(win_top_edge as u32, ctb_log2_size_y);
                    let win_bottom_edge_ctus = ceil_rshift(win_bottom_edge as u32, ctb_log2_size_y);
                    let min_width = (win_left_edge_ctus as i32
                        - sps.sps_subpic_ctu_top_left_x[i] as i32)
                        .max(0) as u32;
                    let min_height = (win_top_edge_ctus as i32
                        - sps.sps_subpic_ctu_top_left_y[i] as i32)
                        .max(0) as u32;

                    if sps.sps_pic_width_max_in_luma_samples > ctb_size_y {
                        sps.sps_subpic_ctu_top_left_x[i] =
                            r.u(wlen, 0, win_right_edge_ctus - 1)?;
                    } else {
                        sps.sps_subpic_ctu_top_left_x[i] = 0;
                    }
                    if sps.sps_pic_height_max_in_luma_samples > ctb_size_y {
                        sps.sps_subpic_ctu_top_left_y[i] =
                            r.u(hlen, 0, win_bottom_edge_ctus - 1)?;
                    } else {
                        sps.sps_subpic_ctu_top_left_y[i] = 0;
                    }

                    max_width_minus1 =
                        tmp_width_val - sps.sps_subpic_ctu_top_left_x[i] - 1;
                    max_height_minus1 =
                        tmp_height_val - sps.sps_subpic_ctu_top_left_y[i] - 1;

                    if (i as u32) < sps.sps_num_subpics_minus1
                        && sps.sps_pic_width_max_in_luma_samples > ctb_size_y
                    {
                        sps.sps_subpic_width_minus1[i] = r.u(wlen, min_width, max_width_minus1)?;
                    } else {
                        sps.sps_subpic_width_minus1[i] = max_width_minus1;
                    }
                    if (i as u32) < sps.sps_num_subpics_minus1
                        && sps.sps_pic_height_max_in_luma_samples > ctb_size_y
                    {
                        sps.sps_subpic_height_minus1[i] = r.u(hlen, min_height, max_height_minus1)?;
                    } else {
                        sps.sps_subpic_height_minus1[i] = max_height_minus1;
                    }
                } else {
                    let num_subpic_cols =
                        tmp_width_val / (sps.sps_subpic_width_minus1[0] + 1);
                    if tmp_width_val % (sps.sps_subpic_width_minus1[0] + 1) != 0
                        || tmp_height_val % (sps.sps_subpic_height_minus1[0] + 1) != 0
                        || sps.sps_num_subpics_minus1
                            != (num_subpic_cols * tmp_height_val
                                / (sps.sps_subpic_height_minus1[0] + 1)
                                - 1)
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sps.sps_subpic_ctu_top_left_x[i] = (i as u32 % num_subpic_cols)
                        * (sps.sps_subpic_width_minus1[0] + 1);
                    sps.sps_subpic_ctu_top_left_y[i] = (i as u32 / num_subpic_cols)
                        * (sps.sps_subpic_height_minus1[0] + 1);
                    sps.sps_subpic_width_minus1[i] = sps.sps_subpic_width_minus1[0];
                    sps.sps_subpic_height_minus1[i] = sps.sps_subpic_height_minus1[0];
                }
                if sps.sps_independent_subpics_flag == 0 {
                    r.flag()?; // sps_subpic_treated_as_pic_flag[i]
                    r.flag()?; // sps_loop_filter_across_subpic_enabled_flag[i]
                }
            }
        } else {
            sps.sps_subpic_ctu_top_left_x[0] = 0;
            sps.sps_subpic_ctu_top_left_y[0] = 0;
            sps.sps_subpic_width_minus1[0] = max_width_minus1;
            sps.sps_subpic_height_minus1[0] = max_height_minus1;
        }
        sps.sps_subpic_id_len_minus1 = r.ue(0, 15)?;
        if (1u32 << (sps.sps_subpic_id_len_minus1 + 1)) < sps.sps_num_subpics_minus1 + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.sps_subpic_id_mapping_explicitly_signalled_flag = r.flag()?;
        if sps.sps_subpic_id_mapping_explicitly_signalled_flag != 0 {
            let sps_subpic_id_mapping_present_flag = r.flag()?;
            if sps_subpic_id_mapping_present_flag != 0 {
                for i in 0..=sps.sps_num_subpics_minus1 as usize {
                    sps.sps_subpic_id[i] = r.ub(sps.sps_subpic_id_len_minus1 as i32 + 1)?;
                }
            }
        }
    } else {
        sps.sps_num_subpics_minus1 = 0;
        sps.sps_independent_subpics_flag = 1;
        sps.sps_subpic_same_size_flag = 0;
        sps.sps_subpic_id_mapping_explicitly_signalled_flag = 0;
        sps.sps_subpic_ctu_top_left_x[0] = 0;
        sps.sps_subpic_ctu_top_left_y[0] = 0;
        sps.sps_subpic_width_minus1[0] = max_width_minus1;
        sps.sps_subpic_height_minus1[0] = max_height_minus1;
    }

    sps.sps_bitdepth_minus8 = r.ue(0, 8)?;
    let qp_bd_offset = 6 * sps.sps_bitdepth_minus8;

    sps.sps_entropy_coding_sync_enabled_flag = r.flag()?;
    sps.sps_entry_point_offsets_present_flag = r.flag()?;

    sps.sps_log2_max_pic_order_cnt_lsb_minus4 = r.u(4, 0, 12)? as u8;
    sps.sps_poc_msb_cycle_flag = r.flag()?;
    if sps.sps_poc_msb_cycle_flag != 0 {
        sps.sps_poc_msb_cycle_len_minus1 = r.ue(
            0,
            32 - u32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) - 5,
        )?;
    }

    sps.sps_num_extra_ph_bytes = r.u(2, 0, 2)? as u8;
    for i in 0..(sps.sps_num_extra_ph_bytes as usize * 8) {
        sps.sps_extra_ph_bit_present_flag[i] = r.flag()?;
    }

    sps.sps_num_extra_sh_bytes = r.u(2, 0, 2)? as u8;
    for i in 0..(sps.sps_num_extra_sh_bytes as usize * 8) {
        sps.sps_extra_sh_bit_present_flag[i] = r.flag()?;
    }

    if sps.sps_ptl_dpb_hrd_params_present_flag != 0 {
        let sps_sublayer_dpb_params_flag = if sps.sps_max_sublayers_minus1 > 0 {
            r.flag()?
        } else {
            0
        };
        read_dpb_parameters(
            r,
            sps.sps_max_sublayers_minus1,
            sps_sublayer_dpb_params_flag,
        )?;
    }

    sps.sps_log2_min_luma_coding_block_size_minus2 =
        r.ue(0, (4).min(u32::from(sps.sps_log2_ctu_size_minus5) + 3))?;
    let min_cb_log2_size_y = sps.sps_log2_min_luma_coding_block_size_minus2 + 2;

    sps.sps_partition_constraints_override_enabled_flag = r.flag()?;

    sps.sps_log2_diff_min_qt_min_cb_intra_slice_luma =
        r.ue(0, (6).min(ctb_log2_size_y) - min_cb_log2_size_y)?;
    let min_qt_log2_size_intra_y =
        sps.sps_log2_diff_min_qt_min_cb_intra_slice_luma + min_cb_log2_size_y;

    sps.sps_max_mtt_hierarchy_depth_intra_slice_luma =
        r.ue(0, 2 * (ctb_log2_size_y - min_cb_log2_size_y))?;

    if sps.sps_max_mtt_hierarchy_depth_intra_slice_luma != 0 {
        sps.sps_log2_diff_max_bt_min_qt_intra_slice_luma =
            r.ue(0, ctb_log2_size_y - min_qt_log2_size_intra_y)?;
        sps.sps_log2_diff_max_tt_min_qt_intra_slice_luma =
            r.ue(0, (6).min(ctb_log2_size_y) - min_qt_log2_size_intra_y)?;
    } else {
        sps.sps_log2_diff_max_bt_min_qt_intra_slice_luma = 0;
        sps.sps_log2_diff_max_tt_min_qt_intra_slice_luma = 0;
    }


    if sps.sps_chroma_format_idc != 0 {
        sps.sps_qtbtt_dual_tree_intra_flag = r.flag()?;
    } else {
        sps.sps_qtbtt_dual_tree_intra_flag = 0;
    }

    if sps.sps_qtbtt_dual_tree_intra_flag != 0 {
        sps.sps_log2_diff_min_qt_min_cb_intra_slice_chroma =
            r.ue(0, (6).min(ctb_log2_size_y) - min_cb_log2_size_y)?;
        sps.sps_max_mtt_hierarchy_depth_intra_slice_chroma =
            r.ue(0, 2 * (ctb_log2_size_y - min_cb_log2_size_y))?;
        if sps.sps_max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
            let min_qt_log2_size_intra_c =
                sps.sps_log2_diff_min_qt_min_cb_intra_slice_chroma + min_cb_log2_size_y;
            sps.sps_log2_diff_max_bt_min_qt_intra_slice_chroma =
                r.ue(0, (6).min(ctb_log2_size_y) - min_qt_log2_size_intra_c)?;
            sps.sps_log2_diff_max_tt_min_qt_intra_slice_chroma =
                r.ue(0, (6).min(ctb_log2_size_y) - min_qt_log2_size_intra_c)?;
        }
    } else {
        sps.sps_log2_diff_min_qt_min_cb_intra_slice_chroma = 0;
        sps.sps_max_mtt_hierarchy_depth_intra_slice_chroma = 0;
    }
    if sps.sps_max_mtt_hierarchy_depth_intra_slice_chroma == 0 {
        sps.sps_log2_diff_max_bt_min_qt_intra_slice_chroma = 0;
        sps.sps_log2_diff_max_tt_min_qt_intra_slice_chroma = 0;
    }

    sps.sps_log2_diff_min_qt_min_cb_inter_slice =
        r.ue(0, (6).min(ctb_log2_size_y) - min_cb_log2_size_y)?;
    let min_qt_log2_size_inter_y =
        sps.sps_log2_diff_min_qt_min_cb_inter_slice + min_cb_log2_size_y;

    sps.sps_max_mtt_hierarchy_depth_inter_slice =
        r.ue(0, 2 * (ctb_log2_size_y - min_cb_log2_size_y))?;
    if sps.sps_max_mtt_hierarchy_depth_inter_slice != 0 {
        sps.sps_log2_diff_max_bt_min_qt_inter_slice =
            r.ue(0, ctb_log2_size_y - min_qt_log2_size_inter_y)?;
        sps.sps_log2_diff_max_tt_min_qt_inter_slice =
            r.ue(0, (6).min(ctb_log2_size_y) - min_qt_log2_size_inter_y)?;
    } else {
        sps.sps_log2_diff_max_bt_min_qt_inter_slice = 0;
        sps.sps_log2_diff_max_tt_min_qt_inter_slice = 0;
    }

    if ctb_size_y > 32 {
        sps.sps_max_luma_transform_size_64_flag = r.flag()?;
    } else {
        sps.sps_max_luma_transform_size_64_flag = 0;
    }

    sps.sps_transform_skip_enabled_flag = r.flag()?;
    if sps.sps_transform_skip_enabled_flag != 0 {
        r.ue(0, 3)?; // sps_log2_transform_skip_max_size_minus2
        r.flag()?; // sps_bdpcm_enabled_flag
    }

    let sps_mts_enabled_flag = r.flag()?;
    if sps_mts_enabled_flag != 0 {
        r.flag()?; // sps_explicit_mts_intra_enabled_flag
        r.flag()?; // sps_explicit_mts_inter_enabled_flag
    }

    let sps_lfnst_enabled_flag = r.flag()?;

    if sps.sps_chroma_format_idc != 0 {
        sps.sps_joint_cbcr_enabled_flag = r.flag()?;
        let sps_same_qp_table_for_chroma_flag = r.flag()?;
        let num_qp_tables = if sps_same_qp_table_for_chroma_flag != 0 {
            1
        } else if sps.sps_joint_cbcr_enabled_flag != 0 {
            3
        } else {
            2
        };
        for _ in 0..num_qp_tables {
            let start = r.se(-26 - qp_bd_offset as i32, 36)?; // sps_qp_table_start_minus26
            let npoints = r.ue(0, (36 - start) as u32)?;
            for _ in 0..=npoints {
                r.ue(0, 255)?; // sps_delta_qp_in_val_minus1
                r.ue(0, 255)?; // sps_delta_qp_diff_val
            }
        }
    } else {
        sps.sps_joint_cbcr_enabled_flag = 0;
    }

    sps.sps_sao_enabled_flag = r.flag()?;
    sps.sps_alf_enabled_flag = r.flag()?;
    if sps.sps_alf_enabled_flag != 0 && sps.sps_chroma_format_idc != 0 {
        sps.sps_ccalf_enabled_flag = r.flag()?;
    } else {
        sps.sps_ccalf_enabled_flag = 0;
    }
    sps.sps_lmcs_enabled_flag = r.flag()?;
    sps.sps_weighted_pred_flag = r.flag()?;
    sps.sps_weighted_bipred_flag = r.flag()?;
    sps.sps_long_term_ref_pics_flag = r.flag()?;
    if sps.sps_video_parameter_set_id > 0 {
        sps.sps_inter_layer_prediction_enabled_flag = r.flag()?;
    } else {
        sps.sps_inter_layer_prediction_enabled_flag = 0;
    }
    sps.sps_idr_rpl_present_flag = r.flag()?;
    sps.sps_rpl1_same_as_rpl0_flag = r.flag()?;

    for i in 0..(if sps.sps_rpl1_same_as_rpl0_flag != 0 { 1 } else { 2 }) {
        sps.sps_num_ref_pic_lists[i] = r.ue(0, VVC_MAX_REF_PIC_LISTS as u32)?;
        for j in 0..sps.sps_num_ref_pic_lists[i] {
            let rpl = read_ref_pic_list_struct(r, i as u8, j as u8, &sps)?;
            sps.sps_ref_pic_list_struct[i][j as usize] = rpl;
        }
    }

    if sps.sps_rpl1_same_as_rpl0_flag != 0 {
        sps.sps_num_ref_pic_lists[1] = sps.sps_num_ref_pic_lists[0];
        for j in 0..sps.sps_num_ref_pic_lists[0] as usize {
            sps.sps_ref_pic_list_struct[1][j] = sps.sps_ref_pic_list_struct[0][j];
        }
    }

    sps.sps_ref_wraparound_enabled_flag = r.flag()?;

    sps.sps_temporal_mvp_enabled_flag = r.flag()?;
    if sps.sps_temporal_mvp_enabled_flag != 0 {
        sps.sps_sbtmvp_enabled_flag = r.flag()?;
    } else {
        sps.sps_sbtmvp_enabled_flag = 0;
    }

    sps.sps_amvr_enabled_flag = r.flag()?;
    sps.sps_bdof_enabled_flag = r.flag()?;
    if sps.sps_bdof_enabled_flag != 0 {
        sps.sps_bdof_control_present_in_ph_flag = r.flag()?;
    } else {
        sps.sps_bdof_control_present_in_ph_flag = 0;
    }

    sps.sps_smvd_enabled_flag = r.flag()?;
    sps.sps_dmvr_enabled_flag = r.flag()?;
    if sps.sps_dmvr_enabled_flag != 0 {
        sps.sps_dmvr_control_present_in_ph_flag = r.flag()?;
    } else {
        sps.sps_dmvr_control_present_in_ph_flag = 0;
    }

    sps.sps_mmvd_enabled_flag = r.flag()?;
    if sps.sps_mmvd_enabled_flag != 0 {
        sps.sps_mmvd_fullpel_only_enabled_flag = r.flag()?;
    } else {
        sps.sps_mmvd_fullpel_only_enabled_flag = 0;
    }

    sps.sps_six_minus_max_num_merge_cand = r.ue(0, 5)?;
    let max_num_merge_cand = 6 - sps.sps_six_minus_max_num_merge_cand;

    sps.sps_sbt_enabled_flag = r.flag()?;

    sps.sps_affine_enabled_flag = r.flag()?;
    if sps.sps_affine_enabled_flag != 0 {
        r.ue(0, 5 - u32::from(sps.sps_sbtmvp_enabled_flag))?; // sps_five_minus_max_num_subblock_merge_cand
        r.flag()?; // sps_6param_affine_enabled_flag
        if sps.sps_amvr_enabled_flag != 0 {
            r.flag()?; // sps_affine_amvr_enabled_flag
        }
        sps.sps_affine_prof_enabled_flag = r.flag()?;
        if sps.sps_affine_prof_enabled_flag != 0 {
            sps.sps_prof_control_present_in_ph_flag = r.flag()?;
        } else {
            sps.sps_prof_control_present_in_ph_flag = 0;
        }
    } else {
        sps.sps_affine_prof_enabled_flag = 0;
        sps.sps_prof_control_present_in_ph_flag = 0;
    }

    sps.sps_bcw_enabled_flag = r.flag()?;
    sps.sps_ciip_enabled_flag = r.flag()?;

    if max_num_merge_cand >= 2 {
        sps.sps_gpm_enabled_flag = r.flag()?;
        if sps.sps_gpm_enabled_flag != 0 && max_num_merge_cand >= 3 {
            r.ue(0, max_num_merge_cand - 2)?; // sps_max_num_merge_cand_minus_max_num_gpm_cand
        }
    } else {
        sps.sps_gpm_enabled_flag = 0;
    }

    sps.sps_log2_parallel_merge_level_minus2 = r.ue(0, ctb_log2_size_y - 2)?;

    sps.sps_isp_enabled_flag = r.flag()?;
    sps.sps_mrl_enabled_flag = r.flag()?;
    sps.sps_mip_enabled_flag = r.flag()?;

    if sps.sps_chroma_format_idc != 0 {
        sps.sps_cclm_enabled_flag = r.flag()?;
    } else {
        sps.sps_cclm_enabled_flag = 0;
    }
    if sps.sps_chroma_format_idc == 1 {
        sps.sps_chroma_horizontal_collocated_flag = r.flag()?;
        sps.sps_chroma_vertical_collocated_flag = r.flag()?;
    } else {
        sps.sps_chroma_horizontal_collocated_flag = 1;
        sps.sps_chroma_vertical_collocated_flag = 1;
    }

    sps.sps_palette_enabled_flag = r.flag()?;
    if sps.sps_chroma_format_idc == 3 && sps.sps_max_luma_transform_size_64_flag == 0 {
        sps.sps_act_enabled_flag = r.flag()?;
    } else {
        sps.sps_act_enabled_flag = 0;
    }
    if sps.sps_transform_skip_enabled_flag != 0 || sps.sps_palette_enabled_flag != 0 {
        r.ue(0, 8)?; // sps_min_qp_prime_ts
    }

    sps.sps_ibc_enabled_flag = r.flag()?;
    if sps.sps_ibc_enabled_flag != 0 {
        r.ue(0, 5)?; // sps_six_minus_max_num_ibc_merge_cand
    }

    sps.sps_ladf_enabled_flag = r.flag()?;
    if sps.sps_ladf_enabled_flag != 0 {
        r.ub(2)?; // sps_num_ladf_intervals_minus2
        r.se(-63, 63)?; // sps_ladf_lowest_interval_qp_offset
        let n = r.ub(2)? + 1;
        for _ in 0..n {
            r.se(-63, 63)?; // sps_ladf_qp_offset
            r.ue(0, (2u32 << (8 + sps.sps_bitdepth_minus8)) - 3)?; // sps_ladf_delta_threshold_minus1
        }
    }

    sps.sps_explicit_scaling_list_enabled_flag = r.flag()?;
    if sps_lfnst_enabled_flag != 0 && sps.sps_explicit_scaling_list_enabled_flag != 0 {
        r.flag()?; // sps_scaling_matrix_for_lfnst_disabled_flag
    }

    let sps_scaling_matrix_for_alternative_colour_space_disabled_flag =
        if sps.sps_act_enabled_flag != 0 && sps.sps_explicit_scaling_list_enabled_flag != 0 {
            r.flag()?
        } else {
            0
        };
    if sps_scaling_matrix_for_alternative_colour_space_disabled_flag != 0 {
        r.flag()?; // sps_scaling_matrix_designated_colour_space_flag
    }

    sps.sps_dep_quant_enabled_flag = r.flag()?;
    sps.sps_sign_data_hiding_enabled_flag = r.flag()?;

    sps.sps_virtual_boundaries_enabled_flag = r.flag()?;
    if sps.sps_virtual_boundaries_enabled_flag != 0 {
        sps.sps_virtual_boundaries_present_flag = r.u(
            1,
            0,
            u32::from(sps.sps_res_change_in_clvs_allowed_flag == 0),
        )? as u8;
        if sps.sps_virtual_boundaries_present_flag != 0 {
            sps.sps_num_ver_virtual_boundaries = r.ue(
                0,
                if sps.sps_pic_width_max_in_luma_samples <= 8 {
                    0
                } else {
                    VVC_MAX_VBS as u32
                },
            )?;
            for _ in 0..sps.sps_num_ver_virtual_boundaries {
                r.ue(0, (sps.sps_pic_width_max_in_luma_samples + 7) / 8 - 2)?;
            }
            sps.sps_num_hor_virtual_boundaries = r.ue(
                0,
                if sps.sps_pic_height_max_in_luma_samples <= 8 {
                    0
                } else {
                    VVC_MAX_VBS as u32
                },
            )?;
            for _ in 0..sps.sps_num_hor_virtual_boundaries {
                r.ue(0, (sps.sps_pic_height_max_in_luma_samples + 7) / 8 - 2)?;
            }
        }
    } else {
        sps.sps_virtual_boundaries_present_flag = 0;
        sps.sps_num_ver_virtual_boundaries = 0;
        sps.sps_num_hor_virtual_boundaries = 0;
    }

    if sps.sps_ptl_dpb_hrd_params_present_flag != 0 {
        sps.sps_timing_hrd_params_present_flag = r.flag()?;
        if sps.sps_timing_hrd_params_present_flag != 0 {
            let (nal, vcl, du, cpb) = read_general_timing_hrd_parameters(r)?;
            let sps_sublayer_cpb_params_present_flag = if sps.sps_max_sublayers_minus1 > 0 {
                r.flag()?
            } else {
                0
            };
            let first_sublayer = if sps_sublayer_cpb_params_present_flag != 0 {
                0
            } else {
                sps.sps_max_sublayers_minus1
            };
            read_ols_timing_hrd_parameters(
                r,
                first_sublayer,
                sps.sps_max_sublayers_minus1,
                nal,
                vcl,
                du,
                cpb,
            )?;
        }
    }

    sps.sps_field_seq_flag = r.flag()?;
    sps.sps_vui_parameters_present_flag = r.flag()?;
    if sps.sps_vui_parameters_present_flag != 0 {
        let vui_payload_size_minus1 = r.ue(0, 1023)?;
        while r.byte_alignment() != 0 {
            r.fixed(1, 0)?; // sps_vui_alignment_zero_bit
        }
        read_vui_payload(r, vui_payload_size_minus1 + 1, sps.sps_chroma_format_idc)?;
    }

    sps.sps_extension_flag = r.flag()?;
    if sps.sps_extension_flag != 0 {
        let sps_range_extension_flag = r.flag()?;
        let sps_extension_7bits = r.ub(7)?;
        if sps_range_extension_flag != 0 {
            if sps.sps_bitdepth_minus8 <= 10 - 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            r.flag()?; // sps_extended_precision_flag
            if sps.sps_transform_skip_enabled_flag != 0 {
                r.flag()?; // sps_ts_residual_coding_rice_present_in_sh_flag
            }
            r.flag()?; // sps_rrc_rice_extension_flag
            r.flag()?; // sps_persistent_rice_adaptation_enabled_flag
            r.flag()?; // sps_reverse_last_sig_coeff_enabled_flag
        }
        if sps_extension_7bits != 0 {
            read_extension_data(r)?;
        }
    }

    read_rbsp_trailing_bits(r)?;

    Ok(sps)
}

/// `pps()` (read side).
fn read_pps(r: &mut CbsReader, h266: &mut H266Cbs) -> Result<H266Pps, i32> {
    const SUB_WIDTH_C: [u32; 4] = [1, 2, 2, 1];
    const SUB_HEIGHT_C: [u32; 4] = [1, 2, 1, 1];

    let mut pps = H266Pps::default();

    read_nal_unit_header(r, VVC_PPS_NUT as i32)?;

    pps.pps_pic_parameter_set_id = r.ub(6)? as u8;
    pps.pps_seq_parameter_set_id = r.ub(4)? as u8;
    let sps = h266
        .sps(pps.pps_seq_parameter_set_id as u32)
        .ok_or(AVERROR_INVALIDDATA)?;

    pps.pps_mixed_nalu_types_in_pic_flag = r.flag()?;
    pps.pps_pic_width_in_luma_samples = r.ue(1, sps.sps_pic_width_max_in_luma_samples)?;
    pps.pps_pic_height_in_luma_samples = r.ue(1, sps.sps_pic_height_max_in_luma_samples)?;

    let min_cb_size_y = 1u32 << (sps.sps_log2_min_luma_coding_block_size_minus2 + 2);
    let divisor = min_cb_size_y.max(8);
    if pps.pps_pic_width_in_luma_samples % divisor != 0
        || pps.pps_pic_height_in_luma_samples % divisor != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }
    if sps.sps_res_change_in_clvs_allowed_flag == 0
        && (pps.pps_pic_width_in_luma_samples != sps.sps_pic_width_max_in_luma_samples
            || pps.pps_pic_height_in_luma_samples != sps.sps_pic_height_max_in_luma_samples)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let ctb_size_y = 1u32 << (sps.sps_log2_ctu_size_minus5 + 5);
    if sps.sps_ref_wraparound_enabled_flag != 0
        && (ctb_size_y / min_cb_size_y + 1)
            > (pps.pps_pic_width_in_luma_samples / min_cb_size_y - 1)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    pps.pps_conformance_window_flag = r.flag()?;
    if pps.pps_pic_width_in_luma_samples == sps.sps_pic_width_max_in_luma_samples
        && pps.pps_pic_height_in_luma_samples == sps.sps_pic_height_max_in_luma_samples
        && pps.pps_conformance_window_flag != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let sub_width_c = SUB_WIDTH_C[sps.sps_chroma_format_idc as usize];
    let sub_height_c = SUB_HEIGHT_C[sps.sps_chroma_format_idc as usize];
    if pps.pps_conformance_window_flag != 0 {
        pps.pps_conf_win_left_offset = r.ue(0, pps.pps_pic_width_in_luma_samples)?;
        pps.pps_conf_win_right_offset = r.ue(0, pps.pps_pic_width_in_luma_samples)?;
        pps.pps_conf_win_top_offset = r.ue(0, pps.pps_pic_height_in_luma_samples)?;
        pps.pps_conf_win_bottom_offset = r.ue(0, pps.pps_pic_height_in_luma_samples)?;
        if sub_width_c * (pps.pps_conf_win_left_offset + pps.pps_conf_win_right_offset)
            >= pps.pps_pic_width_in_luma_samples
            || sub_height_c * (pps.pps_conf_win_top_offset + pps.pps_conf_win_bottom_offset)
                >= pps.pps_pic_height_in_luma_samples
        {
            return Err(AVERROR_INVALIDDATA);
        }
    } else if pps.pps_pic_width_in_luma_samples == sps.sps_pic_width_max_in_luma_samples
        && pps.pps_pic_height_in_luma_samples == sps.sps_pic_height_max_in_luma_samples
    {
        pps.pps_conf_win_left_offset = sps.sps_conf_win_left_offset;
        pps.pps_conf_win_right_offset = sps.sps_conf_win_right_offset;
        pps.pps_conf_win_top_offset = sps.sps_conf_win_top_offset;
        pps.pps_conf_win_bottom_offset = sps.sps_conf_win_bottom_offset;
    } else {
        pps.pps_conf_win_left_offset = 0;
        pps.pps_conf_win_right_offset = 0;
        pps.pps_conf_win_top_offset = 0;
        pps.pps_conf_win_bottom_offset = 0;
    }

    pps.pps_scaling_window_explicit_signalling_flag = r.flag()?;
    if sps.sps_ref_pic_resampling_enabled_flag == 0
        && pps.pps_scaling_window_explicit_signalling_flag != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }
    if pps.pps_scaling_window_explicit_signalling_flag != 0 {
        let w = pps.pps_pic_width_in_luma_samples as i32;
        let h = pps.pps_pic_height_in_luma_samples as i32;
        pps.pps_scaling_win_left_offset = r.se(-w * 15 / sub_width_c as i32, w / sub_width_c as i32)?;
        pps.pps_scaling_win_right_offset = r.se(-w * 15 / sub_width_c as i32, w / sub_width_c as i32)?;
        pps.pps_scaling_win_top_offset = r.se(-h * 15 / sub_height_c as i32, h / sub_height_c as i32)?;
        pps.pps_scaling_win_bottom_offset =
            r.se(-h * 15 / sub_height_c as i32, h / sub_height_c as i32)?;
        if sub_width_c
            * (pps.pps_scaling_win_left_offset as u32 + pps.pps_scaling_win_right_offset as u32)
            >= pps.pps_pic_width_in_luma_samples
            || sub_height_c
                * (pps.pps_scaling_win_top_offset as u32 + pps.pps_scaling_win_bottom_offset as u32)
                >= pps.pps_pic_height_in_luma_samples
        {
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        pps.pps_scaling_win_left_offset = pps.pps_conf_win_left_offset as i32;
        pps.pps_scaling_win_right_offset = pps.pps_conf_win_right_offset as i32;
        pps.pps_scaling_win_top_offset = pps.pps_conf_win_top_offset as i32;
        pps.pps_scaling_win_bottom_offset = pps.pps_conf_win_bottom_offset as i32;
    }

    pps.pps_output_flag_present_flag = r.flag()?;
    pps.pps_no_pic_partition_flag = r.flag()?;
    pps.pps_subpic_id_mapping_present_flag = r.flag()?;

    if pps.pps_subpic_id_mapping_present_flag != 0 {
        if pps.pps_no_pic_partition_flag == 0 {
            pps.pps_num_subpics_minus1 =
                r.ue(sps.sps_num_subpics_minus1, sps.sps_num_subpics_minus1)?;
        } else {
            pps.pps_num_subpics_minus1 = 0;
        }
        pps.pps_subpic_id_len_minus1 = r.ue(sps.sps_subpic_id_len_minus1, sps.sps_subpic_id_len_minus1)?;
        for i in 0..=pps.pps_num_subpics_minus1 as usize {
            pps.pps_subpic_id[i] = r.ub(sps.sps_subpic_id_len_minus1 as i32 + 1)?;
        }
    }

    for i in 0..=sps.sps_num_subpics_minus1 as usize {
        if sps.sps_subpic_id_mapping_explicitly_signalled_flag != 0 {
            pps.sub_pic_id_val[i] = if pps.pps_subpic_id_mapping_present_flag != 0 {
                pps.pps_subpic_id[i]
            } else {
                sps.sps_subpic_id[i]
            };
        } else {
            pps.sub_pic_id_val[i] = i as u32;
        }
    }

    let pic_width_in_ctbs_y = ceil_rshift(
        pps.pps_pic_width_in_luma_samples,
        u32::from(sps.sps_log2_ctu_size_minus5) + 5,
    );
    let pic_height_in_ctbs_y = ceil_rshift(
        pps.pps_pic_height_in_luma_samples,
        u32::from(sps.sps_log2_ctu_size_minus5) + 5,
    );

    if pps.pps_no_pic_partition_flag == 0 {
        let mut exp_tile_width = 0u32;
        let mut exp_tile_height = 0u32;

        r.u(2, u32::from(sps.sps_log2_ctu_size_minus5), u32::from(sps.sps_log2_ctu_size_minus5))?;
        let pps_num_exp_tile_columns_minus1 =
            r.ue(0, (pic_width_in_ctbs_y - 1).min(VVC_MAX_TILE_COLUMNS as u32 - 1))?;
        let pps_num_exp_tile_rows_minus1 =
            r.ue(0, (pic_height_in_ctbs_y - 1).min(VVC_MAX_TILE_ROWS as u32 - 1))?;

        let mut pps_tile_column_width_minus1 = [0u32; VVC_MAX_TILE_COLUMNS];
        let mut pps_tile_row_height_minus1 = [0u32; VVC_MAX_TILE_ROWS];

        for i in 0..=pps_num_exp_tile_columns_minus1 as usize {
            pps_tile_column_width_minus1[i] =
                r.ue(0, pic_width_in_ctbs_y - exp_tile_width - 1)?;
            exp_tile_width += pps_tile_column_width_minus1[i] + 1;
        }
        for i in 0..=pps_num_exp_tile_rows_minus1 as usize {
            pps_tile_row_height_minus1[i] =
                r.ue(0, pic_height_in_ctbs_y - exp_tile_height - 1)?;
            exp_tile_height += pps_tile_row_height_minus1[i] + 1;
        }

        let mut remaining_size = pic_width_in_ctbs_y;
        let mut i = 0usize;
        while i <= pps_num_exp_tile_columns_minus1 as usize {
            if pps_tile_column_width_minus1[i] >= remaining_size {
                return Err(AVERROR_INVALIDDATA);
            }
            pps.col_width_val[i] = pps_tile_column_width_minus1[i] + 1;
            remaining_size -= pps_tile_column_width_minus1[i] + 1;
            i += 1;
        }
        let mut unified_size = pps_tile_column_width_minus1[i - 1] + 1;
        while remaining_size > 0 {
            if i == VVC_MAX_TILE_COLUMNS {
                return Err(AVERROR_INVALIDDATA);
            }
            unified_size = remaining_size.min(unified_size);
            pps.col_width_val[i] = unified_size;
            remaining_size -= unified_size;
            i += 1;
        }
        pps.num_tile_columns = i as u32;

        remaining_size = pic_height_in_ctbs_y;
        let mut i = 0usize;
        while i <= pps_num_exp_tile_rows_minus1 as usize {
            if pps_tile_row_height_minus1[i] >= remaining_size {
                return Err(AVERROR_INVALIDDATA);
            }
            pps.row_height_val[i] = pps_tile_row_height_minus1[i] + 1;
            remaining_size -= pps_tile_row_height_minus1[i] + 1;
            i += 1;
        }
        unified_size = pps_tile_row_height_minus1[i - 1] + 1;
        while remaining_size > 0 {
            if i == VVC_MAX_TILE_ROWS {
                return Err(AVERROR_INVALIDDATA);
            }
            unified_size = remaining_size.min(unified_size);
            pps.row_height_val[i] = unified_size;
            remaining_size -= unified_size;
            i += 1;
        }
        pps.num_tile_rows = i as u32;

        pps.num_tiles_in_pic = pps.num_tile_columns * pps.num_tile_rows;
        if pps.num_tiles_in_pic as usize > VVC_MAX_TILES_PER_AU {
            return Err(AVERROR_INVALIDDATA);
        }

        if pps.num_tiles_in_pic > 1 {
            pps.pps_loop_filter_across_tiles_enabled_flag = r.flag()?;
            pps.pps_rect_slice_flag = r.flag()?;
        } else {
            pps.pps_loop_filter_across_tiles_enabled_flag = 0;
            pps.pps_rect_slice_flag = 1;
        }
        if pps.pps_rect_slice_flag != 0 {
            pps.pps_single_slice_per_subpic_flag = r.flag()?;
        } else {
            pps.pps_single_slice_per_subpic_flag = 1;
        }
        if pps.pps_rect_slice_flag != 0 && pps.pps_single_slice_per_subpic_flag == 0 {
            let mut slice_top_left_ctu_x = [0u32; VVC_MAX_SLICES];
            let mut slice_top_left_ctu_y = [0u32; VVC_MAX_SLICES];
            let mut num_slices = 0u32;
            let mut tile_idx = 0u32;

            pps.pps_num_slices_in_pic_minus1 = r.ue(0, VVC_MAX_SLICES as u32 - 1)?;
            if pps.pps_num_slices_in_pic_minus1 > 1 {
                pps.pps_tile_idx_delta_present_flag = r.flag()?;
            } else {
                pps.pps_tile_idx_delta_present_flag = 0;
            }
            let mut i = 0usize;
            while i < pps.pps_num_slices_in_pic_minus1 as usize {
                pps.slice_top_left_tile_idx[i] = tile_idx;
                let tile_x = tile_idx % pps.num_tile_columns;
                let tile_y = tile_idx / pps.num_tile_columns;
                if (tile_y as usize) >= pps.num_tile_rows as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                if tile_x != pps.num_tile_columns - 1 {
                    pps.pps_slice_width_in_tiles_minus1[i] =
                        r.ue(0, pps.num_tile_columns - 1 - tile_x)?;
                } else {
                    pps.pps_slice_width_in_tiles_minus1[i] = 0;
                }
                if (tile_y as usize) != pps.num_tile_rows as usize - 1
                    && (pps.pps_tile_idx_delta_present_flag != 0 || tile_x == 0)
                {
                    pps.pps_slice_height_in_tiles_minus1[i] =
                        r.ue(0, pps.num_tile_rows - 1 - tile_y)?;
                } else if (tile_y as usize) == pps.num_tile_rows as usize - 1 {
                    pps.pps_slice_height_in_tiles_minus1[i] = 0;
                } else {
                    pps.pps_slice_height_in_tiles_minus1[i] =
                        pps.pps_slice_height_in_tiles_minus1[i - 1];
                }

                let mut ctu_x = 0u32;
                let mut ctu_y = 0u32;
                for j in 0..tile_x as usize {
                    ctu_x += pps.col_width_val[j];
                }
                for j in 0..tile_y as usize {
                    ctu_y += pps.row_height_val[j];
                }
                if pps.pps_slice_width_in_tiles_minus1[i] == 0
                    && pps.pps_slice_height_in_tiles_minus1[i] == 0
                    && pps.row_height_val[tile_y as usize] > 1
                {
                    let mut remaining_height_in_ctbs_y = pps.row_height_val[tile_y as usize];
                    pps.pps_num_exp_slices_in_tile[i] =
                        r.ue(0, pps.row_height_val[tile_y as usize] - 1)?;
                    if pps.pps_num_exp_slices_in_tile[i] == 0 {
                        pps.num_slices_in_tile[i] = 1;
                        pps.slice_height_in_ctus[i] = pps.row_height_val[tile_y as usize];
                        slice_top_left_ctu_x[i] = ctu_x;
                        slice_top_left_ctu_y[i] = ctu_y;
                    } else {
                        let num_exp = pps.pps_num_exp_slices_in_tile[i];
                        if i + num_exp as usize > pps.pps_num_slices_in_pic_minus1 as usize + 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut j = 0usize;
                        while j < num_exp as usize {
                            let v = r.ue(
                                0,
                                remaining_height_in_ctbs_y.wrapping_sub(num_exp - j as u32),
                            )?;
                            pps.pps_exp_slice_height_in_ctus_minus1[i + j] = v;
                            let slice_height_in_ctus = v + 1;
                            pps.slice_height_in_ctus[i + j] = slice_height_in_ctus;
                            slice_top_left_ctu_x[i + j] = ctu_x;
                            slice_top_left_ctu_y[i + j] = ctu_y;
                            ctu_y += slice_height_in_ctus;
                            remaining_height_in_ctbs_y -= slice_height_in_ctus;
                            j += 1;
                        }
                        let uniform_slice_height = 1
                            + if j == 0 {
                                pps.row_height_val[tile_y as usize] - 1
                            } else {
                                pps.pps_exp_slice_height_in_ctus_minus1[i + j - 1]
                            };
                        let num_uniform_slices = remaining_height_in_ctbs_y
                            .div_ceil(uniform_slice_height);
                        if i + num_exp as usize + num_uniform_slices as usize
                            > pps.pps_num_slices_in_pic_minus1 as usize + 1
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        while remaining_height_in_ctbs_y > uniform_slice_height {
                            pps.slice_height_in_ctus[i + j] = uniform_slice_height;
                            slice_top_left_ctu_x[i + j] = ctu_x;
                            slice_top_left_ctu_y[i + j] = ctu_y;
                            ctu_y += uniform_slice_height;
                            remaining_height_in_ctbs_y -= uniform_slice_height;
                            j += 1;
                        }
                        if remaining_height_in_ctbs_y > 0 {
                            pps.slice_height_in_ctus[i + j] = remaining_height_in_ctbs_y;
                            slice_top_left_ctu_x[i + j] = ctu_x;
                            slice_top_left_ctu_y[i + j] = ctu_y;
                            j += 1;
                        }
                        pps.num_slices_in_tile[i] = j as u32;
                    }
                    for k in 0..pps.num_slices_in_tile[i] as usize {
                        pps.slice_top_left_tile_idx[i + k] = tile_idx;
                    }
                    i += pps.num_slices_in_tile[i] as usize - 1;
                } else {
                    pps.pps_num_exp_slices_in_tile[i] = 0;
                    if pps.pps_slice_width_in_tiles_minus1[i] == 0
                        && pps.pps_slice_height_in_tiles_minus1[i] == 0
                    {
                        pps.num_slices_in_tile[i] = 1;
                    }
                    let mut height = 0u32;
                    for j in 0..=pps.pps_slice_height_in_tiles_minus1[i] as usize {
                        height += pps.row_height_val[tile_y as usize + j];
                    }
                    pps.slice_height_in_ctus[i] = height;
                    slice_top_left_ctu_x[i] = ctu_x;
                    slice_top_left_ctu_y[i] = ctu_y;
                }
                if i < pps.pps_num_slices_in_pic_minus1 as usize {
                    if pps.pps_tile_idx_delta_present_flag != 0 {
                        let v = r.se(
                            -(tile_idx as i32),
                            pps.num_tiles_in_pic as i32 - 1 - tile_idx as i32,
                        )?;
                        pps.pps_tile_idx_delta_val[i] = v;
                        tile_idx = (tile_idx as i32 + v) as u32;
                    } else {
                        pps.pps_tile_idx_delta_val[i] = 0;
                        tile_idx += pps.pps_slice_width_in_tiles_minus1[i] + 1;
                        if tile_idx % pps.num_tile_columns == 0 {
                            tile_idx += pps.pps_slice_height_in_tiles_minus1[i]
                                * pps.num_tile_columns;
                        }
                    }
                }
                i += 1;
            }
            if i == pps.pps_num_slices_in_pic_minus1 as usize {
                let tile_x = tile_idx % pps.num_tile_columns;
                let tile_y = tile_idx / pps.num_tile_columns;
                pps.slice_top_left_tile_idx[i] = tile_idx;
                pps.num_slices_in_tile[i] = 1;
                if (tile_y as usize) >= pps.num_tile_rows as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut ctu_x = 0u32;
                let mut ctu_y = 0u32;
                for j in 0..tile_x as usize {
                    ctu_x += pps.col_width_val[j];
                }
                for j in 0..tile_y as usize {
                    ctu_y += pps.row_height_val[j];
                }
                slice_top_left_ctu_x[i] = ctu_x;
                slice_top_left_ctu_y[i] = ctu_y;
                pps.pps_slice_width_in_tiles_minus1[i] =
                    pps.num_tile_columns - tile_x - 1;
                pps.pps_slice_height_in_tiles_minus1[i] =
                    pps.num_tile_rows - tile_y - 1;
                let mut height = 0u32;
                for j in 0..=pps.pps_slice_height_in_tiles_minus1[i] as usize {
                    height += pps.row_height_val[tile_y as usize + j];
                }
                pps.slice_height_in_ctus[i] = height;
                pps.pps_num_exp_slices_in_tile[i] = 0;
            }
            for i in 0..=sps.sps_num_subpics_minus1 as usize {
                pps.num_slices_in_subpic[i] = 0;
                for j in 0..=pps.pps_num_slices_in_pic_minus1 as usize {
                    let pos_x = slice_top_left_ctu_x[j];
                    let pos_y = slice_top_left_ctu_y[j];
                    if pos_x >= sps.sps_subpic_ctu_top_left_x[i]
                        && pos_x
                            < sps.sps_subpic_ctu_top_left_x[i]
                                + sps.sps_subpic_width_minus1[i]
                                + 1
                        && pos_y >= sps.sps_subpic_ctu_top_left_y[i]
                        && pos_y
                            < sps.sps_subpic_ctu_top_left_y[i]
                                + sps.sps_subpic_height_minus1[i]
                                + 1
                    {
                        pps.num_slices_in_subpic[i] += 1;
                    }
                }
                if pps.num_slices_in_subpic[i] == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                num_slices += pps.num_slices_in_subpic[i];
            }
            if pps.pps_num_slices_in_pic_minus1 + 1 != num_slices {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if pps.pps_no_pic_partition_flag != 0 {
            pps.pps_num_slices_in_pic_minus1 = 0;
        } else if pps.pps_single_slice_per_subpic_flag != 0 {
            for i in 0..=sps.sps_num_subpics_minus1 as usize {
                pps.num_slices_in_subpic[i] = 1;
            }
            pps.pps_num_slices_in_pic_minus1 = sps.sps_num_subpics_minus1;
        }
        if pps.pps_rect_slice_flag == 0
            || pps.pps_single_slice_per_subpic_flag != 0
            || pps.pps_num_slices_in_pic_minus1 > 0
        {
            pps.pps_loop_filter_across_slices_enabled_flag = r.flag()?;
        } else {
            pps.pps_loop_filter_across_slices_enabled_flag = 0;
        }
    } else {
        pps.num_tile_columns = 1;
        pps.num_tile_rows = 1;
        pps.num_tiles_in_pic = 1;
        pps.col_width_val[0] = pic_width_in_ctbs_y;
        pps.row_height_val[0] = pic_height_in_ctbs_y;
    }

    pps.pps_cabac_init_present_flag = r.flag()?;
    for i in 0..2 {
        pps.pps_num_ref_idx_default_active_minus1[i] = r.ue(0, 14)?;
    }
    pps.pps_rpl1_idx_present_flag = r.flag()?;
    pps.pps_weighted_pred_flag = r.flag()?;
    pps.pps_weighted_bipred_flag = r.flag()?;
    pps.pps_ref_wraparound_enabled_flag = r.flag()?;
    if pps.pps_ref_wraparound_enabled_flag != 0 {
        pps.pps_pic_width_minus_wraparound_offset = r.ue(
            0,
            pps.pps_pic_width_in_luma_samples / min_cb_size_y - ctb_size_y / min_cb_size_y - 2,
        )?;
    }

    let qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
    pps.pps_init_qp_minus26 = r.se(-(26 + qp_bd_offset as i32), 37)?;
    pps.pps_cu_qp_delta_enabled_flag = r.flag()?;
    pps.pps_chroma_tool_offsets_present_flag = r.flag()?;
    if pps.pps_chroma_tool_offsets_present_flag != 0 {
        pps.pps_cb_qp_offset = r.se(-12, 12)?;
        pps.pps_cr_qp_offset = r.se(-12, 12)?;
        pps.pps_joint_cbcr_qp_offset_present_flag = r.flag()?;
        if pps.pps_joint_cbcr_qp_offset_present_flag != 0 {
            pps.pps_joint_cbcr_qp_offset_value = r.se(-12, 12)?;
        } else {
            pps.pps_joint_cbcr_qp_offset_value = 0;
        }
        pps.pps_slice_chroma_qp_offsets_present_flag = r.flag()?;
        pps.pps_cu_chroma_qp_offset_list_enabled_flag = r.flag()?;
        if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            let len_minus1 = r.ue(0, 5)?;
            for _ in 0..=len_minus1 {
                r.se(-12, 12)?; // pps_cb_qp_offset_list
                r.se(-12, 12)?; // pps_cr_qp_offset_list
                if pps.pps_joint_cbcr_qp_offset_present_flag != 0 {
                    r.se(-12, 12)?; // pps_joint_cbcr_qp_offset_list
                }
            }
        }
    } else {
        pps.pps_cb_qp_offset = 0;
        pps.pps_cr_qp_offset = 0;
        pps.pps_joint_cbcr_qp_offset_present_flag = 0;
        pps.pps_joint_cbcr_qp_offset_value = 0;
        pps.pps_slice_chroma_qp_offsets_present_flag = 0;
        pps.pps_cu_chroma_qp_offset_list_enabled_flag = 0;
    }
    pps.pps_deblocking_filter_control_present_flag = r.flag()?;
    if pps.pps_deblocking_filter_control_present_flag != 0 {
        pps.pps_deblocking_filter_override_enabled_flag = r.flag()?;
        pps.pps_deblocking_filter_disabled_flag = r.flag()?;
        if pps.pps_no_pic_partition_flag == 0
            && pps.pps_deblocking_filter_override_enabled_flag != 0
        {
            pps.pps_dbf_info_in_ph_flag = r.flag()?;
        } else {
            pps.pps_dbf_info_in_ph_flag = 0;
        }
        if pps.pps_deblocking_filter_disabled_flag == 0 {
            pps.pps_luma_beta_offset_div2 = r.se(-12, 12)?;
            pps.pps_luma_tc_offset_div2 = r.se(-12, 12)?;
            if pps.pps_chroma_tool_offsets_present_flag != 0 {
                pps.pps_cb_beta_offset_div2 = r.se(-12, 12)?;
                pps.pps_cb_tc_offset_div2 = r.se(-12, 12)?;
                pps.pps_cr_beta_offset_div2 = r.se(-12, 12)?;
                pps.pps_cr_tc_offset_div2 = r.se(-12, 12)?;
            } else {
                pps.pps_cb_beta_offset_div2 = pps.pps_luma_beta_offset_div2;
                pps.pps_cb_tc_offset_div2 = pps.pps_luma_tc_offset_div2;
                pps.pps_cr_beta_offset_div2 = pps.pps_luma_beta_offset_div2;
                pps.pps_cr_tc_offset_div2 = pps.pps_luma_tc_offset_div2;
            }
        } else {
            pps.pps_luma_beta_offset_div2 = 0;
            pps.pps_luma_tc_offset_div2 = 0;
            pps.pps_cb_beta_offset_div2 = 0;
            pps.pps_cb_tc_offset_div2 = 0;
            pps.pps_cr_beta_offset_div2 = 0;
            pps.pps_cr_tc_offset_div2 = 0;
        }
    } else {
        pps.pps_deblocking_filter_override_enabled_flag = 0;
        pps.pps_deblocking_filter_disabled_flag = 0;
        pps.pps_dbf_info_in_ph_flag = 0;
        pps.pps_luma_beta_offset_div2 = 0;
        pps.pps_luma_tc_offset_div2 = 0;
        pps.pps_cb_beta_offset_div2 = 0;
        pps.pps_cb_tc_offset_div2 = 0;
        pps.pps_cr_beta_offset_div2 = 0;
        pps.pps_cr_tc_offset_div2 = 0;
    }

    if pps.pps_no_pic_partition_flag == 0 {
        pps.pps_rpl_info_in_ph_flag = r.flag()?;
        pps.pps_sao_info_in_ph_flag = r.flag()?;
        pps.pps_alf_info_in_ph_flag = r.flag()?;
        if (pps.pps_weighted_pred_flag != 0 || pps.pps_weighted_bipred_flag != 0)
            && pps.pps_rpl_info_in_ph_flag != 0
        {
            pps.pps_wp_info_in_ph_flag = r.flag()?;
        }
        pps.pps_qp_delta_info_in_ph_flag = r.flag()?;
    }
    pps.pps_picture_header_extension_present_flag = r.flag()?;
    pps.pps_slice_header_extension_present_flag = r.flag()?;

    pps.pps_extension_flag = r.flag()?;
    if pps.pps_extension_flag != 0 {
        read_extension_data(r)?;
    }

    read_rbsp_trailing_bits(r)?;

    if let Some(ph) = h266.ph {
        if ph.ph_pic_parameter_set_id == u32::from(pps.pps_pic_parameter_set_id) {
            h266.ph = None;
        }
    }
    h266.pps[pps.pps_pic_parameter_set_id as usize] = Some(Box::new(pps.clone()));
    Ok(pps)
}

/// `pred_weight_table()` (read side).
fn read_pred_weight_table(
    r: &mut CbsReader,
    sps: &H266Sps,
    pps: &H266Pps,
    rpl_ref_list: &[H266RefPicListStruct; 2],
    num_ref_idx_active: [u32; 2],
) -> Result<(), i32> {
    let luma_log2_weight_denom = r.ue(0, 7)?;
    if sps.sps_chroma_format_idc != 0 {
        r.se(-(luma_log2_weight_denom as i32), 7 - luma_log2_weight_denom as i32)?;
    }
    let num_weights_l0 = if pps.pps_wp_info_in_ph_flag != 0 {
        r.ue(0, 15.min(rpl_ref_list[0].num_ref_entries))?
    } else {
        num_ref_idx_active[0]
    };
    let mut luma_weight_l0_flag = [0u8; 32];
    let mut chroma_weight_l0_flag = [0u8; 32];
    for i in 0..num_weights_l0 as usize {
        luma_weight_l0_flag[i] = r.flag()?;
    }
    if sps.sps_chroma_format_idc != 0 {
        for i in 0..num_weights_l0 as usize {
            chroma_weight_l0_flag[i] = r.flag()?;
        }
    }
    for i in 0..num_weights_l0 as usize {
        if luma_weight_l0_flag[i] != 0 {
            r.se(-128, 127)?; // delta_luma_weight_l0
            r.se(-128, 127)?; // luma_offset_l0
        }
        if chroma_weight_l0_flag[i] != 0 {
            for _ in 0..2 {
                r.se(-128, 127)?; // delta_chroma_weight_l0
                r.se(-4 * 128, 4 * 127)?; // delta_chroma_offset_l0
            }
        }
    }

    let num_weights_l1 = if pps.pps_weighted_bipred_flag != 0
        && rpl_ref_list[1].num_ref_entries > 0
    {
        if pps.pps_wp_info_in_ph_flag != 0 {
            r.ue(0, 15.min(rpl_ref_list[1].num_ref_entries))?
        } else {
            num_ref_idx_active[1]
        }
    } else {
        0
    };

    let mut luma_weight_l1_flag = [0u8; 32];
    let mut chroma_weight_l1_flag = [0u8; 32];
    for i in 0..num_weights_l1 as usize {
        luma_weight_l1_flag[i] = r.flag()?;
    }
    if sps.sps_chroma_format_idc != 0 {
        for i in 0..num_weights_l1 as usize {
            chroma_weight_l1_flag[i] = r.flag()?;
        }
    }
    for i in 0..num_weights_l1 as usize {
        if luma_weight_l1_flag[i] != 0 {
            r.se(-128, 127)?;
            r.se(-128, 127)?;
        }
        if chroma_weight_l1_flag[i] != 0 {
            for _ in 0..2 {
                r.se(-128, 127)?;
                r.se(-4 * 128, 4 * 127)?;
            }
        }
    }
    Ok(())
}


/// `picture_header()` (read side): returns the subset the filter observes.
fn read_picture_header(r: &mut CbsReader, h266: &H266Cbs) -> Result<H266Ph, i32> {
    let mut ph = H266Ph::default();

    ph.ph_gdr_or_irap_pic_flag = r.flag()?;
    let ph_non_ref_pic_flag = r.flag()?;
    let ph_gdr_pic_flag = if ph.ph_gdr_or_irap_pic_flag != 0 {
        r.flag()?
    } else {
        0
    };
    ph.ph_inter_slice_allowed_flag = r.flag()?;
    let ph_intra_slice_allowed_flag = if ph.ph_inter_slice_allowed_flag != 0 {
        r.flag()?
    } else {
        1
    };
    ph.ph_pic_parameter_set_id = r.ue(0, VVC_MAX_PPS_COUNT as u32 - 1)?;
    let pps = h266
        .pps(ph.ph_pic_parameter_set_id)
        .ok_or(AVERROR_INVALIDDATA)?;
    let sps = h266
        .sps(pps.pps_seq_parameter_set_id as u32)
        .ok_or(AVERROR_INVALIDDATA)?;
    if !h266
        .vps_present
        .get(sps.sps_video_parameter_set_id as usize)
        .copied()
        .unwrap_or(false)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let _ph_pic_order_cnt_lsb =
        r.ub(i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4)?;
    if ph_gdr_pic_flag != 0 {
        r.ue(0, u32::MAX - 1)?; // ph_recovery_poc_cnt
    }

    for i in 0..sps.sps_num_extra_ph_bytes as usize * 8 {
        if sps.sps_extra_ph_bit_present_flag[i] != 0 {
            r.flag()?; // ph_extra_bit
        }
    }
    if sps.sps_poc_msb_cycle_flag != 0 {
        let ph_poc_msb_cycle_present_flag = r.flag()?;
        if ph_poc_msb_cycle_present_flag != 0 {
            r.ub(sps.sps_poc_msb_cycle_len_minus1 as i32 + 1)?;
        }
    }
    if sps.sps_alf_enabled_flag != 0 && pps.pps_alf_info_in_ph_flag != 0 {
        let ph_alf_enabled_flag = r.flag()?;
        if ph_alf_enabled_flag != 0 {
            let ph_num_alf_aps_ids_luma = r.ub(3)?;
            for _ in 0..ph_num_alf_aps_ids_luma {
                r.ub(3)?; // ph_alf_aps_id_luma
            }
            if sps.sps_chroma_format_idc != 0 {
                let ph_alf_cb_enabled_flag = r.flag()?;
                let ph_alf_cr_enabled_flag = r.flag()?;
                if ph_alf_cb_enabled_flag != 0 || ph_alf_cr_enabled_flag != 0 {
                    r.ub(3)?; // ph_alf_aps_id_chroma
                }
            }
            if sps.sps_ccalf_enabled_flag != 0 {
                let ph_alf_cc_cb_enabled_flag = r.flag()?;
                if ph_alf_cc_cb_enabled_flag != 0 {
                    r.ub(3)?; // ph_alf_cc_cb_aps_id
                }
                let ph_alf_cc_cr_enabled_flag = r.flag()?;
                if ph_alf_cc_cr_enabled_flag != 0 {
                    r.ub(3)?; // ph_alf_cc_cr_aps_id
                }
            }
        }
    }
    if sps.sps_lmcs_enabled_flag != 0 {
        let ph_lmcs_enabled_flag = r.flag()?;
        if ph_lmcs_enabled_flag != 0 {
            r.ub(2)?; // ph_lmcs_aps_id
            if sps.sps_chroma_format_idc != 0 {
                r.flag()?; // ph_chroma_residual_scale_flag
            }
        }
    }

    if sps.sps_explicit_scaling_list_enabled_flag != 0 {
        let ph_explicit_scaling_list_enabled_flag = r.flag()?;
        if ph_explicit_scaling_list_enabled_flag != 0 {
            r.ub(3)?; // ph_scaling_list_aps_id
        }
    }
    if sps.sps_virtual_boundaries_enabled_flag != 0 && sps.sps_virtual_boundaries_present_flag == 0 {
        let ph_virtual_boundaries_present_flag = r.flag()?;
        if ph_virtual_boundaries_present_flag != 0 {
            let num_ver = r.ue(
                0,
                if pps.pps_pic_width_in_luma_samples <= 8 {
                    0
                } else {
                    VVC_MAX_VBS as u32
                },
            )?;
            for _ in 0..num_ver {
                r.ue(0, (pps.pps_pic_width_in_luma_samples + 7) / 8 - 2)?;
            }
            let num_hor = r.ue(
                0,
                if pps.pps_pic_height_in_luma_samples <= 8 {
                    0
                } else {
                    VVC_MAX_VBS as u32
                },
            )?;
            for _ in 0..num_hor {
                r.ue(0, (pps.pps_pic_height_in_luma_samples + 7) / 8 - 2)?;
            }
        }
    }
    if pps.pps_output_flag_present_flag != 0 && ph_non_ref_pic_flag == 0 {
        r.flag()?; // ph_pic_output_flag
    }
    let mut rpl_ref_list = [H266RefPicListStruct::default(); 2];
    if pps.pps_rpl_info_in_ph_flag != 0 {
        rpl_ref_list = read_ref_pic_lists(r, &sps, &pps)?;
    }
    let rpl_num_entries = [rpl_ref_list[0].num_ref_entries, rpl_ref_list[1].num_ref_entries];
    let ph_partition_constraints_override_flag =
        if sps.sps_partition_constraints_override_enabled_flag != 0 {
            r.flag()?
        } else {
            0
        };

    let ctb_log2_size_y = u32::from(sps.sps_log2_ctu_size_minus5) + 5;
    let min_cb_log2_size_y = sps.sps_log2_min_luma_coding_block_size_minus2 + 2;

    let ph_log2_diff_min_qt_min_cb_intra_slice_luma;
    let ph_max_mtt_hierarchy_depth_intra_slice_luma;
    if ph_intra_slice_allowed_flag != 0 {
        if ph_partition_constraints_override_flag != 0 {
            ph_log2_diff_min_qt_min_cb_intra_slice_luma =
                r.ue(0, 6.min(ctb_log2_size_y) - min_cb_log2_size_y)?;
            ph_max_mtt_hierarchy_depth_intra_slice_luma =
                r.ue(0, 2 * (ctb_log2_size_y - min_cb_log2_size_y))?;
            if ph_max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                let min_qt_log2_size_intra_y =
                    ph_log2_diff_min_qt_min_cb_intra_slice_luma + min_cb_log2_size_y;
                r.ue(
                    0,
                    (if sps.sps_qtbtt_dual_tree_intra_flag != 0 {
                        6.min(ctb_log2_size_y)
                    } else {
                        ctb_log2_size_y
                    }) - min_qt_log2_size_intra_y,
                )?;
                r.ue(0, 6.min(ctb_log2_size_y) - min_qt_log2_size_intra_y)?;
            }
            if sps.sps_qtbtt_dual_tree_intra_flag != 0 {
                r.ue(0, 6.min(ctb_log2_size_y) - min_cb_log2_size_y)?;
                r.ue(0, 2 * (ctb_log2_size_y - min_cb_log2_size_y))?;
            }
        } else {
            ph_log2_diff_min_qt_min_cb_intra_slice_luma =
                sps.sps_log2_diff_min_qt_min_cb_intra_slice_luma;
            ph_max_mtt_hierarchy_depth_intra_slice_luma =
                sps.sps_max_mtt_hierarchy_depth_intra_slice_luma;
        }

        let min_qt_log2_size_intra_y =
            ph_log2_diff_min_qt_min_cb_intra_slice_luma + min_cb_log2_size_y;
        if pps.pps_cu_qp_delta_enabled_flag != 0 {
            r.ue(
                0,
                2 * (ctb_log2_size_y - min_qt_log2_size_intra_y
                    + ph_max_mtt_hierarchy_depth_intra_slice_luma),
            )?;
        }
        if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            r.ue(
                0,
                2 * (ctb_log2_size_y - min_qt_log2_size_intra_y
                    + ph_max_mtt_hierarchy_depth_intra_slice_luma),
            )?;
        }
    }

    let ph_log2_diff_min_qt_min_cb_inter_slice;
    let ph_max_mtt_hierarchy_depth_inter_slice;
    let mut ph_temporal_mvp_enabled_flag = 0u8;
    if ph.ph_inter_slice_allowed_flag != 0 {
        if ph_partition_constraints_override_flag != 0 {
            ph_log2_diff_min_qt_min_cb_inter_slice =
                r.ue(0, 6.min(ctb_log2_size_y) - min_cb_log2_size_y)?;
            ph_max_mtt_hierarchy_depth_inter_slice =
                r.ue(0, 2 * (ctb_log2_size_y - min_cb_log2_size_y))?;
            if ph_max_mtt_hierarchy_depth_inter_slice != 0 {
                let min_qt_log2_size_inter_y =
                    ph_log2_diff_min_qt_min_cb_inter_slice + min_cb_log2_size_y;
                r.ue(0, ctb_log2_size_y - min_qt_log2_size_inter_y)?;
                r.ue(0, 6.min(ctb_log2_size_y) - min_qt_log2_size_inter_y)?;
            }
        } else {
            ph_log2_diff_min_qt_min_cb_inter_slice =
                sps.sps_log2_diff_min_qt_min_cb_inter_slice;
            ph_max_mtt_hierarchy_depth_inter_slice =
                sps.sps_max_mtt_hierarchy_depth_inter_slice;
        }

        if pps.pps_cu_qp_delta_enabled_flag != 0 {
            let min_qt_log2_size_inter_y =
                ph_log2_diff_min_qt_min_cb_inter_slice + min_cb_log2_size_y;
            r.ue(
                0,
                2 * (ctb_log2_size_y - min_qt_log2_size_inter_y
                    + ph_max_mtt_hierarchy_depth_inter_slice),
            )?;
        }
        if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            let min_qt_log2_size_inter_y =
                ph_log2_diff_min_qt_min_cb_inter_slice + min_cb_log2_size_y;
            r.ue(
                0,
                2 * (ctb_log2_size_y - min_qt_log2_size_inter_y
                    + ph_max_mtt_hierarchy_depth_inter_slice),
            )?;
        }
        if sps.sps_temporal_mvp_enabled_flag != 0 {
            ph_temporal_mvp_enabled_flag = r.flag()?;
            if ph_temporal_mvp_enabled_flag != 0 && pps.pps_rpl_info_in_ph_flag != 0 {
                let ph_collocated_from_l0_flag = if rpl_num_entries[1] > 0 {
                    r.flag()?
                } else {
                    1
                };
                if (ph_collocated_from_l0_flag != 0 && rpl_num_entries[0] > 1)
                    || (ph_collocated_from_l0_flag == 0 && rpl_num_entries[1] > 1)
                {
                    let idx = if ph_collocated_from_l0_flag != 0 { 0 } else { 1 };
                    r.ue(0, rpl_num_entries[idx] - 1)?;
                }
            }
        }
        if sps.sps_mmvd_fullpel_only_enabled_flag != 0 {
            r.flag()?; // ph_mmvd_fullpel_only_flag
        }
        if pps.pps_rpl_info_in_ph_flag == 0 || rpl_num_entries[1] > 0 {
            r.flag()?; // ph_mvd_l1_zero_flag
            if sps.sps_bdof_control_present_in_ph_flag != 0 {
                r.flag()?; // ph_bdof_disabled_flag
            }
            if sps.sps_dmvr_control_present_in_ph_flag != 0 {
                r.flag()?; // ph_dmvr_disabled_flag
            }
        }
        if sps.sps_prof_control_present_in_ph_flag != 0 {
            r.flag()?; // ph_prof_disabled_flag
        }
        if (pps.pps_weighted_pred_flag != 0 || pps.pps_weighted_bipred_flag != 0)
            && pps.pps_wp_info_in_ph_flag != 0
        {
            read_pred_weight_table(r, &sps, &pps, &rpl_ref_list, [0, 0])?;
        }
    }
    let _ = ph_temporal_mvp_enabled_flag;

    let qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
    if pps.pps_qp_delta_info_in_ph_flag != 0 {
        r.se(
            -(qp_bd_offset as i32) - (26 + pps.pps_init_qp_minus26),
            63 - (26 + pps.pps_init_qp_minus26),
        )?;
    }

    if sps.sps_joint_cbcr_enabled_flag != 0 {
        r.flag()?; // ph_joint_cbcr_sign_flag
    }
    if sps.sps_sao_enabled_flag != 0 && pps.pps_sao_info_in_ph_flag != 0 {
        r.flag()?; // ph_sao_luma_enabled_flag
        if sps.sps_chroma_format_idc != 0 {
            r.flag()?; // ph_sao_chroma_enabled_flag
        }
    }

    let ph_deblocking_params_present_flag = if pps.pps_dbf_info_in_ph_flag != 0 {
        r.flag()?
    } else {
        0
    };
    if ph_deblocking_params_present_flag != 0 {
        if pps.pps_deblocking_filter_disabled_flag == 0 {
            let ph_deblocking_filter_disabled_flag = r.flag()?;
            if ph_deblocking_filter_disabled_flag == 0 {
                r.se(-12, 12)?; // ph_luma_beta_offset_div2
                r.se(-12, 12)?; // ph_luma_tc_offset_div2
                if pps.pps_chroma_tool_offsets_present_flag != 0 {
                    r.se(-12, 12)?;
                    r.se(-12, 12)?;
                    r.se(-12, 12)?;
                    r.se(-12, 12)?;
                }
            }
        }
    }

    if pps.pps_picture_header_extension_present_flag != 0 {
        let ph_extension_length = r.ue(0, 256)?;
        for _ in 0..ph_extension_length {
            r.ub(8)?; // ph_extension_data_byte
        }
    }

    Ok(ph)
}

/// `slice_header()` prefix: reads up to and including `sh_slice_type`.
fn read_slice_header_prefix(
    r: &mut CbsReader,
    h266: &H266Cbs,
) -> Result<H266SliceInfo, i32> {
    let mut info = H266SliceInfo::default();

    read_nal_unit_header(r, -1)?;

    info.sh_picture_header_in_slice_header_flag = r.flag()?;
    if info.sh_picture_header_in_slice_header_flag != 0 {
        info.sh_picture_header = read_picture_header(r, h266)?;
    } else {
        info.sh_picture_header = h266.ph.ok_or(AVERROR_INVALIDDATA)?;
    }
    let ph = info.sh_picture_header;

    let pps = h266
        .pps(ph.ph_pic_parameter_set_id)
        .ok_or(AVERROR_INVALIDDATA)?;
    let sps = h266
        .sps(pps.pps_seq_parameter_set_id as u32)
        .ok_or(AVERROR_INVALIDDATA)?;

    let curr_subpic_idx;
    if sps.sps_subpic_info_present_flag != 0 {
        let sh_subpic_id = r.ub(sps.sps_subpic_id_len_minus1 as i32 + 1)?;
        let mut i = 0u32;
        loop {
            if pps.sub_pic_id_val[i as usize] == sh_subpic_id {
                curr_subpic_idx = i;
                break;
            }
            i += 1;
            if i > sps.sps_num_subpics_minus1 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else {
        curr_subpic_idx = 0;
    }

    let num_slices_in_subpic = pps.num_slices_in_subpic[curr_subpic_idx as usize];

    let mut sh_slice_address = 0u32;
    if (pps.pps_rect_slice_flag != 0 && num_slices_in_subpic > 1)
        || (pps.pps_rect_slice_flag == 0 && pps.num_tiles_in_pic > 1)
    {
        let (bits, max) = if pps.pps_rect_slice_flag == 0 {
            (ceil_log2(pps.num_tiles_in_pic), pps.num_tiles_in_pic - 1)
        } else {
            (ceil_log2(num_slices_in_subpic), num_slices_in_subpic - 1)
        };
        sh_slice_address = r.u(bits as i32, 0, max)?;
    }

    for i in 0..sps.sps_num_extra_sh_bytes as usize * 8 {
        if sps.sps_extra_sh_bit_present_flag[i] != 0 {
            r.flag()?; // sh_extra_bit
        }
    }

    if pps.pps_rect_slice_flag == 0
        && pps.num_tiles_in_pic - sh_slice_address > 1
    {
        r.ue(0, pps.num_tiles_in_pic - 1 - sh_slice_address)?;
    }

    info.sh_slice_type = if ph.ph_inter_slice_allowed_flag != 0 {
        r.ue(0, 2)? as u8
    } else {
        VVC_SLICE_TYPE_I
    };

    Ok(info)
}

// ---------------------------------------------------------------------------
// NAL unit splitting / assembly
// ---------------------------------------------------------------------------

/// One NAL unit as produced by `ff_h2645_packet_split` for VVC.
struct VvcNal {
    type_: u32,
    layer_id: u8,
    temporal_id_plus1: u8,
    data: Vec<u8>,
}

/// `vvc_parse_nal_header` over a checked bit reader.
fn parse_vvc_nal_header(data: &[u8], size_bits: i64) -> Option<(u8, u32, u8)> {
    let mut index: i64 = 0;
    let size_in_bits_plus8 = size_bits + 8;
    let get_bit = |index: &mut i64| -> u32 {
        let byte = data.get((*index >> 3) as usize).copied().unwrap_or(0);
        let bit = u32::from((byte >> (7 - (*index & 7))) & 1);
        *index = (*index + 1).min(size_in_bits_plus8);
        bit
    };
    if get_bit(&mut index) != 0 {
        return None; // forbidden_zero_bit
    }
    let _nuh_reserved_zero_bit = get_bit(&mut index);
    let mut layer_id = 0u32;
    for _ in 0..6 {
        layer_id = (layer_id << 1) | get_bit(&mut index);
    }
    let mut type_ = 0u32;
    for _ in 0..5 {
        type_ = (type_ << 1) | get_bit(&mut index);
    }
    let mut tid = 0u32;
    for _ in 0..3 {
        tid = (tid << 1) | get_bit(&mut index);
    }
    let temporal_id = tid as i32 - 1;
    if temporal_id < 0 {
        return None;
    }
    if (VVC_IDR_W_RADL..=11).contains(&type_) && temporal_id != 0 {
        return None;
    }
    Some((layer_id as u8, type_, tid as u8))
}

/// `ff_h2645_packet_split` for VVC (Annex B or NALFF).
fn vvc_packet_split(
    data: &[u8],
    nal_length_size: usize,
    mp4: bool,
) -> Result<Vec<VvcNal>, i32> {
    let length = data.len();
    let mut next_avc = if mp4 { 0usize } else { length };
    let mut pos = 0usize;
    let mut nals: Vec<VvcNal> = Vec::new();

    while length - pos >= 4 {
        let mut skip_trailing_zeros = true;
        let extract_length;

        if pos == next_avc {
            if pos + nal_length_size >= length {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut n = 0u32;
            for k in 0..nal_length_size {
                n = (n << 8) | u32::from(data[pos + k]);
            }
            pos += nal_length_size;
            if n == 0 || n as usize > length - pos {
                return Err(AVERROR_INVALIDDATA);
            }
            next_avc = pos + n as usize;
            extract_length = n as usize;
        } else {
            let buf_index = find_next_start_code(data, pos, next_avc);
            pos = if buf_index < 0 {
                length
            } else {
                pos + buf_index as usize
            };
            if pos >= length {
                if !nals.is_empty() {
                    return Ok(nals);
                }
                return Err(AVERROR_INVALIDDATA);
            }
            if pos >= next_avc {
                if pos > next_avc {
                    pos = length;
                }
                continue;
            }
            extract_length = (length - pos).min(next_avc - pos);
        }

        let src = &data[pos..pos + extract_length];
        let (nal_data, consumed) = h2645_extract_rbsp(src, extract_length, true);
        pos += consumed;

        if length - pos >= 4 && crate::rb32(&data[pos..]) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        let size_bits = get_bit_length(&nal_data, 1, skip_trailing_zeros);
        if nal_data.is_empty() || size_bits <= 0 {
            continue;
        }

        let Some((layer_id, type_, temporal_id_plus1)) =
            parse_vvc_nal_header(&nal_data, size_bits)
        else {
            continue;
        };

        // ff_cbs_h2645_fragment_add_nals: remove trailing zeroes.
        let mut size = nal_data.len();
        while size > 0 && nal_data[size - 1] == 0 {
            size -= 1;
        }
        if size == 0 {
            continue;
        }
        nals.push(VvcNal {
            type_,
            layer_id,
            temporal_id_plus1,
            data: nal_data[..size].to_vec(),
        });
    }

    Ok(nals)
}

/// `ff_h2645_unit_requires_zero_byte` for VVC.
fn unit_requires_zero_byte(type_: u32, nal_unit_index: usize) -> bool {
    if nal_unit_index == 0 {
        return true;
    }
    (VVC_OPI_NUT..=VVC_SUFFIX_APS_NUT).contains(&type_)
}

impl H266Cbs {
    /// Splits VVCC extradata into NAL units (setting the NAL length size).
    fn split_vvcc(&mut self, data: &[u8]) -> Result<Vec<VvcNal>, i32> {
        use crate::ByteReader;

        let mut gb = ByteReader::new(data);
        let b = gb.get_byte();
        self.nal_length_size = (usize::from((b >> 1) & 3)) + 1;
        let ptl_present_flag = b & 1;

        if ptl_present_flag != 0 {
            let num_sublayers = (gb.get_be16u() >> 4) & 7;
            gb.skip(1);
            let num_bytes_constraint_info = gb.get_byte() & 0x3f;
            gb.skip(2 + num_bytes_constraint_info as usize);
            if num_sublayers > 1 {
                let b = gb.get_byte();
                let mut count_present_flags = 0usize;
                let mut i = num_sublayers as i32 - 2;
                while i >= 0 {
                    if (b >> (7 - (num_sublayers as i32 - 2 - i))) & 1 != 0 {
                        count_present_flags += 1;
                    }
                    i -= 1;
                }
                gb.skip(count_present_flags);
            }
            let num_sub_profiles = gb.get_byte();
            gb.skip(4 * num_sub_profiles as usize);
            gb.skip(3 * 2);
        }

        let num_arrays = gb.get_byte();
        let mut nals = Vec::new();
        for _ in 0..num_arrays {
            let nal_unit_type = gb.get_byte() & 0x1f;
            let num_nalus = if nal_unit_type != VVC_DCI_NUT as u8
                && nal_unit_type != VVC_OPI_NUT as u8
            {
                gb.get_be16()
            } else {
                1
            };

            let start = gb.tell();
            for _ in 0..num_nalus {
                if gb.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let size = usize::from(gb.get_be16());
                if gb.bytes_left() < size as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(size);
            }
            let end = gb.tell();

            nals.extend(vvc_packet_split(&data[start..end], 2, true)?);
        }
        Ok(nals)
    }

    /// Parses one unit's content (the `read_unit` dispatch of cbs_h266.c).
    fn parse_unit(&mut self, unit: &mut H266Unit) -> Result<(), i32> {
        let mut r = CbsReader::new(&unit.data);
        match unit.type_ {
            VVC_VPS_NUT => {
                // Only the id presence matters for this filter.
                read_nal_unit_header(&mut r, VVC_VPS_NUT as i32)?;
                let id = r.ub(4)?;
                if (id as usize) < self.vps_present.len() {
                    self.vps_present[id as usize] = true;
                }
            }
            VVC_SPS_NUT => {
                let sps = read_sps(&mut r, &mut self.vps_present)?;
                let id = sps.sps_seq_parameter_set_id as usize;
                self.sps[id] = Some(Box::new(sps));
            }
            VVC_PPS_NUT => {
                read_pps(&mut r, self)?;
            }
            VVC_PH_NUT => {
                read_nal_unit_header(&mut r, VVC_PH_NUT as i32)?;
                let ph = read_picture_header(&mut r, self)?;
                read_rbsp_trailing_bits(&mut r)?;
                self.ph = Some(ph);
                unit.ph = Some(ph);
            }
            t if (0..=3).contains(&t) || (7..=10).contains(&t) => {
                let info = read_slice_header_prefix(&mut r, self)?;
                if info.sh_picture_header_in_slice_header_flag != 0 {
                    self.ph = Some(info.sh_picture_header);
                }
                unit.slice = Some(info);
            }
            _ => {}
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` / `ff_cbs_read_packet`: split and parse units.
    pub(crate) fn read_fragment(
        &mut self,
        data: &[u8],
        header: bool,
    ) -> Result<Vec<H266Unit>, i32> {
        let mut units: Vec<H266Unit> = Vec::new();
        if data.is_empty() {
            return Ok(units);
        }

        let nals = if header && data[0] != 0 {
            self.mp4 = true;
            self.split_vvcc(data)?
        } else {
            vvc_packet_split(data, self.nal_length_size, self.mp4)?
        };

        for nal in nals {
            let mut unit = H266Unit {
                type_: nal.type_,
                layer_id: nal.layer_id,
                temporal_id_plus1: nal.temporal_id_plus1,
                data: nal.data,
                ph: None,
                slice: None,
            };
            self.parse_unit(&mut unit)?;
            units.push(unit);
        }

        Ok(units)
    }
    /// `ff_cbs_write_fragment_data` + `ff_cbs_h2645_assemble_fragment`.
    pub(crate) fn write_fragment(&self, units: &[H266Unit]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            if unit_requires_zero_byte(unit.type_, i) {
                out.push(0);
            }
            out.extend_from_slice(&[0, 0, 1]);
            let mut zero_run = 0;
            for &b in &unit.data {
                if zero_run < 2 {
                    if b == 0 {
                        zero_run += 1;
                    } else {
                        zero_run = 0;
                    }
                } else {
                    if (b & !3) == 0 {
                        out.push(3);
                    }
                    zero_run = usize::from(b == 0);
                }
                out.push(b);
            }
        }
        out
    }
}

/// `IS_H266_SLICE(nut)`.
pub(crate) fn is_slice(nut: u32) -> bool {
    nut <= VVC_RASL_NUT || (VVC_IDR_W_RADL..=VVC_GDR_NUT).contains(&nut)
}
