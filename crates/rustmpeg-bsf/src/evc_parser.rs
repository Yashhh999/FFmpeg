//! EVC parameter set / slice header parser
//! (`libavcodec/evc_ps.c` + `libavcodec/evc_parse.c`, release/9.1), used by
//! the `evc_frame_merge` bitstream filter.
//!
//! The C parser is a pure reader over `GetBitContext`; this port keeps the
//! exact same read order, range checks and integer widths (including the
//! `uint8_t`/`uint16_t` field truncations of the C structs, which are
//! observable) so the derived POC and the end-of-access-unit decision match
//! upstream bit for bit.
//!
//! Documented limits: none of the parsed values is used for anything but the
//! filter decisions; fields the C structs do not keep are parsed and
//! discarded exactly like upstream.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_bitstream::golomb::{
    get_se_golomb_long, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
};
use rustmpeg_util::char::av_log2;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

pub(crate) const EVC_MAX_SPS_COUNT: usize = 16;
pub(crate) const EVC_MAX_PPS_COUNT: usize = 64;
pub(crate) const EVC_MAX_NUM_REF_PICS: usize = 21;
pub(crate) const EVC_MAX_NUM_RPLS: usize = 64;
pub(crate) const EVC_MAX_QP_TABLE_SIZE: usize = 58;
pub(crate) const EVC_MAX_TILE_ROWS: usize = 22;
pub(crate) const EVC_MAX_TILE_COLUMNS: usize = 20;
const NUM_CPB: usize = 32;

#[derive(Clone, Debug, Default)]
pub(crate) struct EvcRefPicListStruct {
    pub ref_pic_num: u32,
    pub ref_pics: [u32; EVC_MAX_NUM_REF_PICS],
}

#[derive(Clone, Debug)]
pub(crate) struct EvcChromaQpTable {
    pub chroma_qp_table_present_flag: u8,
    pub same_qp_table_for_chroma: u8,
    pub global_offset_flag: u8,
    pub num_points_in_qp_table_minus1: [u8; 2],
    pub delta_qp_in_val_minus1: [[u8; EVC_MAX_QP_TABLE_SIZE]; 2],
    pub delta_qp_out_val: [[i32; EVC_MAX_QP_TABLE_SIZE]; 2],
}

impl Default for EvcChromaQpTable {
    fn default() -> Self {
        Self {
            chroma_qp_table_present_flag: 0,
            same_qp_table_for_chroma: 0,
            global_offset_flag: 0,
            num_points_in_qp_table_minus1: [0; 2],
            delta_qp_in_val_minus1: [[0; EVC_MAX_QP_TABLE_SIZE]; 2],
            delta_qp_out_val: [[0; EVC_MAX_QP_TABLE_SIZE]; 2],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct EvcHrdParameters {
    pub cpb_cnt_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub bit_rate_value_minus1: [u32; NUM_CPB],
    pub cpb_size_value_minus1: [u32; NUM_CPB],
    pub cbr_flag: [u8; NUM_CPB],
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub time_offset_length: u8,
}

impl Default for EvcHrdParameters {
    fn default() -> Self {
        Self {
            cpb_cnt_minus1: 0,
            bit_rate_scale: 0,
            cpb_size_scale: 0,
            bit_rate_value_minus1: [0; NUM_CPB],
            cpb_size_value_minus1: [0; NUM_CPB],
            cbr_flag: [0; NUM_CPB],
            initial_cpb_removal_delay_length_minus1: 0,
            cpb_removal_delay_length_minus1: 0,
            dpb_output_delay_length_minus1: 0,
            time_offset_length: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct EvcVuiParameters {
    pub aspect_ratio_info_present_flag: u8,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,
    pub overscan_info_present_flag: u8,
    pub overscan_appropriate_flag: u8,
    pub video_signal_type_present_flag: u8,
    pub video_format: u8,
    pub video_full_range_flag: u8,
    pub colour_description_present_flag: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub chroma_loc_info_present_flag: u8,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub neutral_chroma_indication_flag: u8,
    pub field_seq_flag: u8,
    pub timing_info_present_flag: u8,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_pic_rate_flag: u8,
    pub nal_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters_present_flag: u8,
    pub low_delay_hrd_flag: u8,
    pub pic_struct_present_flag: u8,
    pub bitstream_restriction_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_mb_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
    pub num_reorder_pics: u32,
    pub max_dec_pic_buffering: u32,
    pub hrd_parameters: EvcHrdParameters,
}

#[derive(Clone, Debug)]
pub(crate) struct EvcParserSps {
    pub sps_seq_parameter_set_id: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u8,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,

    pub sps_btt_flag: u8,
    pub log2_ctu_size_minus2: u32,
    pub log2_min_cb_size_minus2: u32,
    pub log2_diff_ctu_max_14_cb_size: u32,
    pub log2_diff_ctu_max_tt_cb_size: u32,
    pub log2_diff_min_cb_min_tt_cb_size_minus2: u32,

    pub sps_suco_flag: u8,
    pub log2_diff_ctu_size_max_suco_cb_size: u32,
    pub log2_diff_max_suco_min_suco_cb_size: u32,

    pub sps_admvp_flag: u8,
    pub sps_affine_flag: u8,
    pub sps_amvr_flag: u8,
    pub sps_dmvr_flag: u8,
    pub sps_mmvd_flag: u8,
    pub sps_hmvp_flag: u8,

    pub sps_eipd_flag: u8,
    pub sps_ibc_flag: u8,
    pub log2_max_ibc_cand_size_minus2: u32,

    pub sps_cm_init_flag: u8,
    pub sps_adcc_flag: u8,

    pub sps_iqt_flag: u8,
    pub sps_ats_flag: u8,

    pub sps_addb_flag: u8,
    pub sps_alf_flag: u8,
    pub sps_htdf_flag: u8,
    pub sps_rpl_flag: u8,
    pub sps_pocs_flag: u8,
    pub sps_dquant_flag: u8,
    pub sps_dra_flag: u8,

    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub log2_sub_gop_length: u32,
    pub log2_ref_pic_gap_length: u32,

    pub max_num_tid0_ref_pics: u8,

    pub sps_max_dec_pic_buffering_minus1: u32,
    pub long_term_ref_pic_flag: u8,
    pub rpl1_same_as_rpl0_flag: u8,
    pub num_ref_pic_list_in_sps: [u8; 2],
    pub rpls: [[EvcRefPicListStruct; EVC_MAX_NUM_RPLS]; 2],

    pub picture_cropping_flag: u8,
    pub picture_crop_left_offset: u32,
    pub picture_crop_right_offset: u32,
    pub picture_crop_top_offset: u32,
    pub picture_crop_bottom_offset: u32,

    pub chroma_qp_table_struct: EvcChromaQpTable,

    pub vui_parameters_present_flag: u8,
    pub vui_parameters: EvcVuiParameters,
}

impl Default for EvcParserSps {
    fn default() -> Self {
        Self {
            sps_seq_parameter_set_id: 0,
            profile_idc: 0,
            level_idc: 0,
            chroma_format_idc: 0,
            pic_width_in_luma_samples: 0,
            pic_height_in_luma_samples: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            sps_btt_flag: 0,
            log2_ctu_size_minus2: 0,
            log2_min_cb_size_minus2: 0,
            log2_diff_ctu_max_14_cb_size: 0,
            log2_diff_ctu_max_tt_cb_size: 0,
            log2_diff_min_cb_min_tt_cb_size_minus2: 0,
            sps_suco_flag: 0,
            log2_diff_ctu_size_max_suco_cb_size: 0,
            log2_diff_max_suco_min_suco_cb_size: 0,
            sps_admvp_flag: 0,
            sps_affine_flag: 0,
            sps_amvr_flag: 0,
            sps_dmvr_flag: 0,
            sps_mmvd_flag: 0,
            sps_hmvp_flag: 0,
            sps_eipd_flag: 0,
            sps_ibc_flag: 0,
            log2_max_ibc_cand_size_minus2: 0,
            sps_cm_init_flag: 0,
            sps_adcc_flag: 0,
            sps_iqt_flag: 0,
            sps_ats_flag: 0,
            sps_addb_flag: 0,
            sps_alf_flag: 0,
            sps_htdf_flag: 0,
            sps_rpl_flag: 0,
            sps_pocs_flag: 0,
            sps_dquant_flag: 0,
            sps_dra_flag: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            log2_sub_gop_length: 0,
            log2_ref_pic_gap_length: 0,
            max_num_tid0_ref_pics: 0,
            sps_max_dec_pic_buffering_minus1: 0,
            long_term_ref_pic_flag: 0,
            rpl1_same_as_rpl0_flag: 0,
            num_ref_pic_list_in_sps: [0; 2],
            rpls: std::array::from_fn(|_| std::array::from_fn(|_| EvcRefPicListStruct::default())),
            picture_cropping_flag: 0,
            picture_crop_left_offset: 0,
            picture_crop_right_offset: 0,
            picture_crop_top_offset: 0,
            picture_crop_bottom_offset: 0,
            chroma_qp_table_struct: EvcChromaQpTable::default(),
            vui_parameters_present_flag: 0,
            vui_parameters: EvcVuiParameters::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct EvcParserPps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub num_ref_idx_default_active_minus1: [u8; 2],
    pub additional_lt_poc_lsb_len: u8,
    pub rpl1_idx_present_flag: u8,
    pub single_tile_in_pic_flag: u8,
    pub num_tile_columns_minus1: u32,
    pub num_tile_rows_minus1: u32,
    pub uniform_tile_spacing_flag: u8,
    pub tile_column_width_minus1: [u32; EVC_MAX_TILE_COLUMNS],
    pub tile_row_height_minus1: [u32; EVC_MAX_TILE_ROWS],
    pub loop_filter_across_tiles_enabled_flag: u8,
    pub tile_offset_len_minus1: u32,
    pub tile_id_len_minus1: u8,
    pub explicit_tile_id_flag: u8,
    pub tile_id_val: [[u32; EVC_MAX_TILE_COLUMNS]; EVC_MAX_TILE_ROWS],
    pub pic_dra_enabled_flag: u8,
    pub pic_dra_aps_id: u8,
    pub arbitrary_slice_present_flag: u8,
    pub constrained_intra_pred_flag: u8,
    pub cu_qp_delta_enabled_flag: u8,
    pub log2_cu_qp_delta_area_minus6: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct EvcParamSets {
    pub sps: Vec<Option<EvcParserSps>>,
    pub pps: Vec<Option<EvcParserPps>>,
}

impl Default for EvcParamSets {
    fn default() -> Self {
        Self {
            sps: vec![None; EVC_MAX_SPS_COUNT],
            pps: vec![None; EVC_MAX_PPS_COUNT],
        }
    }
}

impl EvcParamSets {
    /// `ff_evc_ps_free`.
    pub fn free(&mut self) {
        for s in &mut self.sps {
            *s = None;
        }
        for p in &mut self.pps {
            *p = None;
        }
    }

    pub fn sps(&self, id: usize) -> Option<&EvcParserSps> {
        self.sps.get(id).and_then(Option::as_ref)
    }

    pub fn pps(&self, id: usize) -> Option<&EvcParserPps> {
        self.pps.get(id).and_then(Option::as_ref)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EvcParserSliceHeader {
    pub slice_pic_parameter_set_id: u8,
    pub single_tile_in_slice_flag: u8,
    pub first_tile_id: u8,
    pub arbitrary_slice_flag: u8,
    pub last_tile_id: u8,
    pub num_remaining_tiles_in_slice_minus1: u32,
    pub delta_tile_id_minus1: [u16; EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS],
    pub slice_type: u8,
    pub no_output_of_prior_pics_flag: u8,
    pub mmvd_group_enable_flag: u8,
    pub slice_alf_enabled_flag: u8,
    pub slice_alf_luma_aps_id: u8,
    pub slice_alf_map_flag: u8,
    pub slice_alf_chroma_idc: u8,
    pub slice_alf_chroma_aps_id: u8,
    pub slice_alf_chroma_map_flag: u8,
    pub slice_alf_chroma2_aps_id: u8,
    pub slice_alf_chroma2_map_flag: u8,
    pub slice_pic_order_cnt_lsb: u16,
}

impl Default for EvcParserSliceHeader {
    fn default() -> Self {
        Self {
            slice_pic_parameter_set_id: 0,
            single_tile_in_slice_flag: 0,
            first_tile_id: 0,
            arbitrary_slice_flag: 0,
            last_tile_id: 0,
            num_remaining_tiles_in_slice_minus1: 0,
            delta_tile_id_minus1: [0; EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS],
            slice_type: 0,
            no_output_of_prior_pics_flag: 0,
            mmvd_group_enable_flag: 0,
            slice_alf_enabled_flag: 0,
            slice_alf_luma_aps_id: 0,
            slice_alf_map_flag: 0,
            slice_alf_chroma_idc: 0,
            slice_alf_chroma_aps_id: 0,
            slice_alf_chroma_map_flag: 0,
            slice_alf_chroma2_aps_id: 0,
            slice_alf_chroma2_map_flag: 0,
            slice_pic_order_cnt_lsb: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EvcParserPoc {
    pub pic_order_cnt_val: i32,
    pub prev_pic_order_cnt_val: i32,
    pub doc_offset: i32,
}

// ---------------------------------------------------------------------------
// evc_ps.c
// ---------------------------------------------------------------------------

/// `get_ue_golomb` as the C `unsigned` assignment (an error becomes a huge
/// unsigned value, which the callers' range checks reject).
fn ue_as_u32(gb: &mut GetBitContext) -> u32 {
    match get_ue_golomb(gb) {
        Ok(v) => v as u32,
        Err(_) => u32::MAX,
    }
}

/// `ref_pic_list_struct` (7.3.7).
fn ref_pic_list_struct(
    max_dec_pic_buffering_minus1: u32,
    gb: &mut GetBitContext,
    rpl: &mut EvcRefPicListStruct,
) -> Result<(), i32> {
    let mut strp_entry_sign_flag: u32 = 0;
    rpl.ref_pic_num = get_ue_golomb_long(gb);

    if rpl.ref_pic_num > max_dec_pic_buffering_minus1 {
        return Err(AVERROR_INVALIDDATA);
    }

    if rpl.ref_pic_num > 0 {
        let delta_poc_st = get_ue_golomb_long(gb);
        rpl.ref_pics[0] = delta_poc_st;
        if rpl.ref_pics[0] != 0 {
            strp_entry_sign_flag = gb.get_bits(1);
            // rpl->ref_pics[0] *= 1 - (strp_entry_sign_flag << 1);
            rpl.ref_pics[0] =
                rpl.ref_pics[0].wrapping_mul(1u32.wrapping_sub(strp_entry_sign_flag << 1));
        }
    }

    for i in 1..rpl.ref_pic_num as usize {
        let delta_poc_st = get_ue_golomb_long(gb);
        if delta_poc_st != 0 {
            strp_entry_sign_flag = gb.get_bits(1);
        }
        rpl.ref_pics[i] = rpl.ref_pics[i - 1]
            .wrapping_add(delta_poc_st.wrapping_mul(1u32.wrapping_sub(strp_entry_sign_flag << 1)));
    }

    Ok(())
}

/// `hrd_parameters` (E.2.2).
fn hrd_parameters(gb: &mut GetBitContext, hrd: &mut EvcHrdParameters) -> Result<(), i32> {
    hrd.cpb_cnt_minus1 = get_ue_golomb_31(gb) as u8;
    if hrd.cpb_cnt_minus1 as usize >= NUM_CPB {
        return Err(AVERROR_INVALIDDATA);
    }

    hrd.bit_rate_scale = gb.get_bits(4) as u8;
    hrd.cpb_size_scale = gb.get_bits(4) as u8;
    for sched_sel_idx in 0..=hrd.cpb_cnt_minus1 as usize {
        hrd.bit_rate_value_minus1[sched_sel_idx] = get_ue_golomb_long(gb);
        hrd.cpb_size_value_minus1[sched_sel_idx] = get_ue_golomb_long(gb);
        hrd.cbr_flag[sched_sel_idx] = gb.get_bits(1) as u8;
    }
    hrd.initial_cpb_removal_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.cpb_removal_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.dpb_output_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.time_offset_length = gb.get_bits(5) as u8;

    Ok(())
}

/// `vui_parameters` (E.2.1).
fn vui_parameters(gb: &mut GetBitContext, vui: &mut EvcVuiParameters) -> Result<(), i32> {
    const EXTENDED_SAR: u8 = 255;

    vui.aspect_ratio_info_present_flag = gb.get_bits(1) as u8;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as u8;
        if vui.aspect_ratio_idc == EXTENDED_SAR {
            vui.sar_width = gb.get_bits(16) as u16;
            vui.sar_height = gb.get_bits(16) as u16;
        }
    }
    vui.overscan_info_present_flag = gb.get_bits(1) as u8;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = gb.get_bits(1) as u8;
    }
    vui.video_signal_type_present_flag = gb.get_bits(1) as u8;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = gb.get_bits(3) as u8;
        vui.video_full_range_flag = gb.get_bits(1) as u8;
        vui.colour_description_present_flag = gb.get_bits(1) as u8;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = gb.get_bits(8) as u8;
            vui.transfer_characteristics = gb.get_bits(8) as u8;
            vui.matrix_coefficients = gb.get_bits(8) as u8;
        }
    }
    vui.chroma_loc_info_present_flag = gb.get_bits(1) as u8;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = get_ue_golomb_31(gb) as u8;
        vui.chroma_sample_loc_type_bottom_field = get_ue_golomb_31(gb) as u8;
    }
    vui.neutral_chroma_indication_flag = gb.get_bits(1) as u8;

    vui.field_seq_flag = gb.get_bits(1) as u8;

    vui.timing_info_present_flag = gb.get_bits(1) as u8;
    if vui.timing_info_present_flag != 0 {
        vui.num_units_in_tick = gb.get_bits_long(32);
        vui.time_scale = gb.get_bits_long(32);
        vui.fixed_pic_rate_flag = gb.get_bits(1) as u8;
    }
    vui.nal_hrd_parameters_present_flag = gb.get_bits(1) as u8;
    if vui.nal_hrd_parameters_present_flag != 0 {
        hrd_parameters(gb, &mut vui.hrd_parameters)?;
    }

    vui.vcl_hrd_parameters_present_flag = gb.get_bits(1) as u8;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        hrd_parameters(gb, &mut vui.hrd_parameters)?;
    }
    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        vui.low_delay_hrd_flag = gb.get_bits(1) as u8;
    }
    vui.pic_struct_present_flag = gb.get_bits(1) as u8;
    vui.bitstream_restriction_flag = gb.get_bits(1) as u8;
    if vui.bitstream_restriction_flag != 0 {
        vui.motion_vectors_over_pic_boundaries_flag = gb.get_bits(1) as u8;
        vui.max_bytes_per_pic_denom = get_ue_golomb_31(gb) as u8;
        vui.max_bits_per_mb_denom = get_ue_golomb_31(gb) as u8;
        vui.log2_max_mv_length_horizontal = get_ue_golomb_31(gb) as u8;
        vui.log2_max_mv_length_vertical = get_ue_golomb_31(gb) as u8;
        vui.num_reorder_pics = get_ue_golomb_long(gb);
        vui.max_dec_pic_buffering = get_ue_golomb_long(gb);
    }

    Ok(())
}

/// `ff_evc_parse_sps` (7.3.2.1).
pub(crate) fn evc_parse_sps(gb: &mut GetBitContext, ps: &mut EvcParamSets) -> Result<(), i32> {
    let sps_seq_parameter_set_id = ue_as_u32(gb);
    if sps_seq_parameter_set_id as usize >= EVC_MAX_SPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut sps = EvcParserSps::default();
    sps.sps_seq_parameter_set_id = sps_seq_parameter_set_id as u8;

    sps.profile_idc = gb.get_bits(8) as u8;
    sps.level_idc = gb.get_bits(8) as u8;

    gb.skip_bits_long(32); // toolset_idc_h
    gb.skip_bits_long(32); // toolset_idc_l

    sps.chroma_format_idc = get_ue_golomb_31(gb) as u8;
    if sps.chroma_format_idc > 3 {
        return Err(AVERROR_INVALIDDATA);
    }

    sps.pic_width_in_luma_samples = get_ue_golomb_long(gb);
    sps.pic_height_in_luma_samples = get_ue_golomb_long(gb);

    sps.bit_depth_luma_minus8 = get_ue_golomb_31(gb) as u8;
    sps.bit_depth_chroma_minus8 = get_ue_golomb_31(gb) as u8;

    sps.sps_btt_flag = gb.get_bits1() as u8;
    if sps.sps_btt_flag != 0 {
        sps.log2_ctu_size_minus2 = get_ue_golomb_long(gb);
        sps.log2_min_cb_size_minus2 = get_ue_golomb_long(gb);
        sps.log2_diff_ctu_max_14_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_ctu_max_tt_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_min_cb_min_tt_cb_size_minus2 = get_ue_golomb_long(gb);
    }

    sps.sps_suco_flag = gb.get_bits1() as u8;
    if sps.sps_suco_flag != 0 {
        sps.log2_diff_ctu_size_max_suco_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_max_suco_min_suco_cb_size = get_ue_golomb_long(gb);
    }

    sps.sps_admvp_flag = gb.get_bits1() as u8;
    if sps.sps_admvp_flag != 0 {
        sps.sps_affine_flag = gb.get_bits1() as u8;
        sps.sps_amvr_flag = gb.get_bits1() as u8;
        sps.sps_dmvr_flag = gb.get_bits1() as u8;
        sps.sps_mmvd_flag = gb.get_bits1() as u8;
        sps.sps_hmvp_flag = gb.get_bits1() as u8;
    }

    sps.sps_eipd_flag = gb.get_bits1() as u8;
    if sps.sps_eipd_flag != 0 {
        sps.sps_ibc_flag = gb.get_bits1() as u8;
        if sps.sps_ibc_flag != 0 {
            sps.log2_max_ibc_cand_size_minus2 = ue_as_u32(gb);
        }
    }

    sps.sps_cm_init_flag = gb.get_bits1() as u8;
    if sps.sps_cm_init_flag != 0 {
        sps.sps_adcc_flag = gb.get_bits1() as u8;
    }

    sps.sps_iqt_flag = gb.get_bits1() as u8;
    if sps.sps_iqt_flag != 0 {
        sps.sps_ats_flag = gb.get_bits1() as u8;
    }

    sps.sps_addb_flag = gb.get_bits1() as u8;
    sps.sps_alf_flag = gb.get_bits1() as u8;
    sps.sps_htdf_flag = gb.get_bits1() as u8;
    sps.sps_rpl_flag = gb.get_bits1() as u8;
    sps.sps_pocs_flag = gb.get_bits1() as u8;
    sps.sps_dquant_flag = gb.get_bits1() as u8;
    sps.sps_dra_flag = gb.get_bits1() as u8;

    if sps.sps_pocs_flag != 0 {
        sps.log2_max_pic_order_cnt_lsb_minus4 = ue_as_u32(gb);
        if sps.log2_max_pic_order_cnt_lsb_minus4 > 12 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    if sps.sps_pocs_flag == 0 || sps.sps_rpl_flag == 0 {
        sps.log2_sub_gop_length = ue_as_u32(gb);
        if sps.log2_sub_gop_length > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        if sps.log2_sub_gop_length == 0 {
            sps.log2_ref_pic_gap_length = ue_as_u32(gb);
        }
    }

    if sps.sps_rpl_flag == 0 {
        sps.max_num_tid0_ref_pics = get_ue_golomb_31(gb) as u8;
    } else {
        sps.sps_max_dec_pic_buffering_minus1 = get_ue_golomb_long(gb);
        if sps.sps_max_dec_pic_buffering_minus1 > 16 - 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.long_term_ref_pic_flag = gb.get_bits1() as u8;
        sps.rpl1_same_as_rpl0_flag = gb.get_bits1() as u8;
        sps.num_ref_pic_list_in_sps[0] = ue_as_u32(gb) as u8;

        if (sps.num_ref_pic_list_in_sps[0] as usize) >= EVC_MAX_NUM_RPLS {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..sps.num_ref_pic_list_in_sps[0] as usize {
            ref_pic_list_struct(
                sps.sps_max_dec_pic_buffering_minus1,
                gb,
                &mut sps.rpls[0][i],
            )?;
        }

        if sps.rpl1_same_as_rpl0_flag == 0 {
            sps.num_ref_pic_list_in_sps[1] = ue_as_u32(gb) as u8;
            if (sps.num_ref_pic_list_in_sps[1] as usize) >= EVC_MAX_NUM_RPLS {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..sps.num_ref_pic_list_in_sps[1] as usize {
                ref_pic_list_struct(
                    sps.sps_max_dec_pic_buffering_minus1,
                    gb,
                    &mut sps.rpls[1][i],
                )?;
            }
        }
    }

    sps.picture_cropping_flag = gb.get_bits1() as u8;

    if sps.picture_cropping_flag != 0 {
        sps.picture_crop_left_offset = get_ue_golomb_long(gb);
        sps.picture_crop_right_offset = get_ue_golomb_long(gb);
        sps.picture_crop_top_offset = get_ue_golomb_long(gb);
        sps.picture_crop_bottom_offset = get_ue_golomb_long(gb);
    }

    if sps.chroma_format_idc != 0 {
        sps.chroma_qp_table_struct.chroma_qp_table_present_flag = gb.get_bits1() as u8;

        if sps.chroma_qp_table_struct.chroma_qp_table_present_flag != 0 {
            sps.chroma_qp_table_struct.same_qp_table_for_chroma = gb.get_bits1() as u8;
            sps.chroma_qp_table_struct.global_offset_flag = gb.get_bits1() as u8;
            let n = if sps.chroma_qp_table_struct.same_qp_table_for_chroma != 0 {
                1
            } else {
                2
            };
            for i in 0..n {
                sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] = ue_as_u32(gb) as u8;
                if sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] as usize
                    >= EVC_MAX_QP_TABLE_SIZE
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                for j in 0..=sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] as usize {
                    sps.chroma_qp_table_struct.delta_qp_in_val_minus1[i][j] = gb.get_bits(6) as u8;
                    sps.chroma_qp_table_struct.delta_qp_out_val[i][j] = get_se_golomb_long(gb);
                }
            }
        }
    }

    sps.vui_parameters_present_flag = gb.get_bits1() as u8;
    if sps.vui_parameters_present_flag != 0 {
        vui_parameters(gb, &mut sps.vui_parameters)?;
    }

    let sps_id = sps.sps_seq_parameter_set_id as usize;
    ps.sps[sps_id] = Some(sps);

    Ok(())
}

/// `ff_evc_parse_pps` (7.3.2.2).
pub(crate) fn evc_parse_pps(gb: &mut GetBitContext, ps: &mut EvcParamSets) -> Result<(), i32> {
    let pps_pic_parameter_set_id = ue_as_u32(gb);
    if pps_pic_parameter_set_id as usize >= EVC_MAX_PPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut pps = EvcParserPps::default();
    pps.pps_pic_parameter_set_id = pps_pic_parameter_set_id as u8;

    pps.pps_seq_parameter_set_id = ue_as_u32(gb) as u8;
    if pps.pps_seq_parameter_set_id as usize >= EVC_MAX_SPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    pps.num_ref_idx_default_active_minus1[0] = ue_as_u32(gb) as u8;
    pps.num_ref_idx_default_active_minus1[1] = ue_as_u32(gb) as u8;
    pps.additional_lt_poc_lsb_len = ue_as_u32(gb) as u8;
    pps.rpl1_idx_present_flag = gb.get_bits1() as u8;
    pps.single_tile_in_pic_flag = gb.get_bits1() as u8;

    if pps.single_tile_in_pic_flag == 0 {
        pps.num_tile_columns_minus1 = ue_as_u32(gb);
        pps.num_tile_rows_minus1 = ue_as_u32(gb);
        if pps.num_tile_columns_minus1 as usize >= EVC_MAX_TILE_COLUMNS
            || pps.num_tile_rows_minus1 as usize >= EVC_MAX_TILE_ROWS
        {
            return Err(AVERROR_INVALIDDATA);
        }
        pps.uniform_tile_spacing_flag = gb.get_bits1() as u8;

        if pps.uniform_tile_spacing_flag == 0 {
            for i in 0..pps.num_tile_columns_minus1 as usize {
                pps.tile_column_width_minus1[i] = ue_as_u32(gb);
            }
            for i in 0..pps.num_tile_rows_minus1 as usize {
                pps.tile_row_height_minus1[i] = ue_as_u32(gb);
            }
        }
        pps.loop_filter_across_tiles_enabled_flag = gb.get_bits1() as u8;
        pps.tile_offset_len_minus1 = ue_as_u32(gb);
    }

    pps.tile_id_len_minus1 = ue_as_u32(gb) as u8;
    if pps.tile_id_len_minus1 > 15 {
        return Err(AVERROR_INVALIDDATA);
    }
    pps.explicit_tile_id_flag = gb.get_bits1() as u8;

    if pps.explicit_tile_id_flag != 0 {
        for i in 0..=pps.num_tile_rows_minus1 as usize {
            for j in 0..=pps.num_tile_columns_minus1 as usize {
                pps.tile_id_val[i][j] = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1);
            }
        }
    }

    pps.pic_dra_enabled_flag = 0;
    pps.pic_dra_enabled_flag = gb.get_bits1() as u8;

    if pps.pic_dra_enabled_flag != 0 {
        pps.pic_dra_aps_id = gb.get_bits(5) as u8;
    }

    pps.arbitrary_slice_present_flag = gb.get_bits1() as u8;
    pps.constrained_intra_pred_flag = gb.get_bits1() as u8;
    pps.cu_qp_delta_enabled_flag = gb.get_bits1() as u8;

    if pps.cu_qp_delta_enabled_flag != 0 {
        pps.log2_cu_qp_delta_area_minus6 = ue_as_u32(gb);
    }

    let pps_id = pps.pps_pic_parameter_set_id as usize;
    ps.pps[pps_id] = Some(pps);

    Ok(())
}

// ---------------------------------------------------------------------------
// evc_parse.c
// ---------------------------------------------------------------------------

/// `ff_evc_parse_slice_header` (7.3.2.6).
pub(crate) fn evc_parse_slice_header(
    gb: &mut GetBitContext,
    sh: &mut EvcParserSliceHeader,
    ps: &EvcParamSets,
    nalu_type: u32,
) -> Result<(), i32> {
    const EVC_IDR_NUT: u32 = 1;
    const EVC_SLICE_TYPE_B: u8 = 0;
    const EVC_SLICE_TYPE_P: u8 = 1;

    let slice_pic_parameter_set_id = get_ue_golomb_31(gb) as u32;

    if slice_pic_parameter_set_id as usize >= EVC_MAX_PPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    let Some(pps) = ps.pps(slice_pic_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };

    let Some(sps) = ps.sps(pps.pps_seq_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };

    *sh = EvcParserSliceHeader::default();
    sh.slice_pic_parameter_set_id = slice_pic_parameter_set_id as u8;

    if pps.single_tile_in_pic_flag == 0 {
        sh.single_tile_in_slice_flag = gb.get_bits1() as u8;
        sh.first_tile_id = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1) as u8;
    } else {
        sh.single_tile_in_slice_flag = 1;
    }

    if sh.single_tile_in_slice_flag == 0 {
        if pps.arbitrary_slice_present_flag != 0 {
            sh.arbitrary_slice_flag = gb.get_bits1() as u8;
        }

        if sh.arbitrary_slice_flag == 0 {
            sh.last_tile_id = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1) as u8;
        } else {
            let num_remaining_tiles_in_slice_minus1 = get_ue_golomb_long(gb);
            if num_remaining_tiles_in_slice_minus1
                > (EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS) as u32 - 2
            {
                return Err(AVERROR_INVALIDDATA);
            }

            let num_tiles_in_slice = num_remaining_tiles_in_slice_minus1 + 2;
            sh.num_remaining_tiles_in_slice_minus1 = num_remaining_tiles_in_slice_minus1;
            for i in 0..num_tiles_in_slice as usize - 1 {
                sh.delta_tile_id_minus1[i] = get_ue_golomb_long(gb) as u16;
            }
        }
    }

    sh.slice_type = get_ue_golomb_31(gb) as u8;

    if nalu_type == EVC_IDR_NUT {
        sh.no_output_of_prior_pics_flag = gb.get_bits1() as u8;
    }

    if sps.sps_mmvd_flag != 0
        && (sh.slice_type == EVC_SLICE_TYPE_B || sh.slice_type == EVC_SLICE_TYPE_P)
    {
        sh.mmvd_group_enable_flag = gb.get_bits1() as u8;
    } else {
        sh.mmvd_group_enable_flag = 0;
    }

    if sps.sps_alf_flag != 0 {
        let chroma_array_type = sps.chroma_format_idc;

        sh.slice_alf_enabled_flag = gb.get_bits1() as u8;

        if sh.slice_alf_enabled_flag != 0 {
            sh.slice_alf_luma_aps_id = gb.get_bits(5) as u8;
            sh.slice_alf_map_flag = gb.get_bits1() as u8;
            sh.slice_alf_chroma_idc = gb.get_bits(2) as u8;

            if (chroma_array_type == 1 || chroma_array_type == 2) && sh.slice_alf_chroma_idc > 0 {
                sh.slice_alf_chroma_aps_id = gb.get_bits(5) as u8;
            }
        }
        if chroma_array_type == 3 {
            let mut slice_chroma_alf_enabled_flag = 0;
            let mut slice_chroma2_alf_enabled_flag = 0;

            if sh.slice_alf_chroma_idc == 1 {
                slice_chroma_alf_enabled_flag = 1;
                slice_chroma2_alf_enabled_flag = 0;
            } else if sh.slice_alf_chroma_idc == 2 {
                slice_chroma_alf_enabled_flag = 0;
                slice_chroma2_alf_enabled_flag = 1;
            } else if sh.slice_alf_chroma_idc == 3 {
                slice_chroma_alf_enabled_flag = 1;
                slice_chroma2_alf_enabled_flag = 1;
            }

            if sh.slice_alf_enabled_flag == 0 {
                sh.slice_alf_chroma_idc = gb.get_bits(2) as u8;
            }

            if slice_chroma_alf_enabled_flag != 0 {
                sh.slice_alf_chroma_aps_id = gb.get_bits(5) as u8;
                sh.slice_alf_chroma_map_flag = gb.get_bits1() as u8;
            }

            if slice_chroma2_alf_enabled_flag != 0 {
                sh.slice_alf_chroma2_aps_id = gb.get_bits(5) as u8;
                sh.slice_alf_chroma2_map_flag = gb.get_bits1() as u8;
            }
        }
    }

    if nalu_type != EVC_IDR_NUT && sps.sps_pocs_flag != 0 {
        sh.slice_pic_order_cnt_lsb =
            gb.get_bits(sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4) as u16;
    }

    Ok(())
}

/// `ff_evc_derive_poc` (8.3.1).
pub(crate) fn evc_derive_poc(
    ps: &EvcParamSets,
    sh: &EvcParserSliceHeader,
    poc: &mut EvcParserPoc,
    nalu_type: u32,
    tid: u32,
) -> Result<(), i32> {
    const EVC_IDR_NUT: u32 = 1;

    let Some(pps) = ps.pps(sh.slice_pic_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(sps) = ps.sps(pps.pps_seq_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };

    if sps.sps_pocs_flag != 0 {
        let pic_order_cnt_msb: i32;
        poc.prev_pic_order_cnt_val = poc.pic_order_cnt_val;

        if nalu_type == EVC_IDR_NUT {
            pic_order_cnt_msb = 0;
        } else {
            let max_pic_order_cnt_lsb = 1i32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
            let prev_pic_order_cnt_lsb = poc.pic_order_cnt_val & (max_pic_order_cnt_lsb - 1);
            let prev_pic_order_cnt_msb = poc.pic_order_cnt_val - prev_pic_order_cnt_lsb;

            let lsb = i32::from(sh.slice_pic_order_cnt_lsb);
            if (lsb < prev_pic_order_cnt_lsb)
                && ((prev_pic_order_cnt_lsb - lsb) >= (max_pic_order_cnt_lsb / 2))
            {
                pic_order_cnt_msb = prev_pic_order_cnt_msb + max_pic_order_cnt_lsb;
            } else if (lsb > prev_pic_order_cnt_lsb)
                && ((lsb - prev_pic_order_cnt_lsb) > (max_pic_order_cnt_lsb / 2))
            {
                pic_order_cnt_msb = prev_pic_order_cnt_msb - max_pic_order_cnt_lsb;
            } else {
                pic_order_cnt_msb = prev_pic_order_cnt_msb;
            }
        }
        poc.pic_order_cnt_val = pic_order_cnt_msb + i32::from(sh.slice_pic_order_cnt_lsb);
    } else if nalu_type == EVC_IDR_NUT {
        poc.pic_order_cnt_val = 0;
        poc.doc_offset = -1;
    } else {
        let sub_gop_length = 1i32 << sps.log2_sub_gop_length;

        if tid
            > (if sub_gop_length > 1 {
                1 + av_log2((sub_gop_length - 1) as u32)
            } else {
                0
            }) as u32
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if tid == 0 {
            poc.pic_order_cnt_val = poc.prev_pic_order_cnt_val + sub_gop_length;
            poc.doc_offset = 0;
            poc.prev_pic_order_cnt_val = poc.pic_order_cnt_val;
        } else {
            let mut expected_temporal_id;
            let poc_offset;
            let prev_doc_offset = poc.doc_offset;

            poc.doc_offset = (prev_doc_offset + 1) % sub_gop_length;
            if poc.doc_offset == 0 {
                poc.prev_pic_order_cnt_val += sub_gop_length;
                expected_temporal_id = 0;
            } else {
                expected_temporal_id = 1 + av_log2(poc.doc_offset as u32);
            }

            while tid != expected_temporal_id as u32 {
                poc.doc_offset = (poc.doc_offset + 1) % sub_gop_length;
                if poc.doc_offset == 0 {
                    expected_temporal_id = 0;
                } else {
                    expected_temporal_id = 1 + av_log2(poc.doc_offset as u32);
                }
            }
            // C: (int)(SubGopLength * ((2.0 * DocOffset + 1) / (1 << tid) - 2))
            poc_offset = (f64::from(sub_gop_length)
                * ((2.0 * f64::from(poc.doc_offset) + 1.0) / f64::from(1u32 << tid) - 2.0))
                as i32;
            poc.pic_order_cnt_val = poc.prev_pic_order_cnt_val + poc_offset;
        }
    }

    Ok(())
}
