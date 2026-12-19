//! Local subset of the H.264 Coded Bitstream (CBS) layer
//! (`libavcodec/cbs_h2645.c`, `cbs_h264.c`, `cbs_h264_syntax_template.c`,
//! `cbs_sei.c`, `cbs_sei_syntax_template.c`, release/9.1) used by the
//! `h264_metadata` bitstream filter.
//!
//! The C `h264_metadata` filter runs every packet (and the extradata) through
//! `ff_cbs_read_packet()` -> `update_fragment()` -> `ff_cbs_write_packet()`:
//! the fragment is split into NAL units, each unit is decomposed into a
//! syntax structure, modified and serialised again.  A byte-identical port
//! therefore needs the read *and* write side of the units the filter
//! touches.
//!
//! Ported here:
//! * `ff_h2645_packet_split` / `ff_h2645_extract_rbsp` / `ff_cbs_h2645_
//!   fragment_add_nals` / `ff_cbs_h2645_assemble_fragment` (shared with
//!   [`crate::filter_units`], which already ports them);
//! * the bit-level primitive readers/writers (`ff_cbs_read_unsigned`,
//!   `ff_cbs_read_ue_golomb`, ... including their exact range checks);
//! * the full SPS syntax including VUI and HRD parameters (the filter edits
//!   VUI fields, so the whole structure must round-trip);
//! * the SEI message list with the H.264 display orientation message (the
//!   filter inserts/removes/extracts it), user data unregistered (inserted by
//!   `sei_user_data`) and raw payloads for every other SEI type;
//! * AUD, filler data and the NAL unit header.
//!
//! Documented limits (see `h264_metadata.rs`): PPS, SPS extension, slice
//! headers and end-of-sequence/end-of-stream units are kept as raw RBSP data
//! instead of being decomposed and re-serialised; for valid streams the CBS
//! round trip is byte-identical, so the output is unaffected.  Slice units
//! are parsed just far enough (`first_mb_in_slice`, `slice_type`) for the
//! AUD insertion logic.

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};

use crate::filter_units::{
    NalUnit, h2645_assemble_fragment, h2645_packet_split, split_avcc_extradata,
};

// NAL unit types (`libavcodec/h264.h`).
pub(crate) const H264_NAL_SLICE: u32 = 1;
pub(crate) const H264_NAL_IDR_SLICE: u32 = 5;
pub(crate) const H264_NAL_SEI: u32 = 6;
pub(crate) const H264_NAL_SPS: u32 = 7;
pub(crate) const H264_NAL_PPS: u32 = 8;
pub(crate) const H264_NAL_AUD: u32 = 9;
pub(crate) const H264_NAL_FILLER_DATA: u32 = 12;
pub(crate) const H264_NAL_AUXILIARY_SLICE: u32 = 19;

pub(crate) const H264_MAX_DPB_FRAMES: u32 = 16;
pub(crate) const H264_MAX_CPB_CNT: usize = 32;
pub(crate) const H264_MAX_MB_PIC_SIZE: u32 = 139_264;
pub(crate) const H264_MAX_MB_WIDTH: u32 = 1055;
pub(crate) const H264_MAX_MB_HEIGHT: u32 = 1055;
pub(crate) const H264_MAX_WIDTH: u32 = H264_MAX_MB_WIDTH * 16;
pub(crate) const H264_MAX_HEIGHT: u32 = H264_MAX_MB_HEIGHT * 16;

// SEI payload types (`libavcodec/sei.h`).
pub(crate) const SEI_TYPE_FILLER_PAYLOAD: u32 = 3;
pub(crate) const SEI_TYPE_USER_DATA_UNREGISTERED: u32 = 5;
pub(crate) const SEI_TYPE_DISPLAY_ORIENTATION: u32 = 47;

/// `MAX_FRAGMENT_SEI_MESSAGES` (`cbs_sei.c`).
pub(crate) const MAX_FRAGMENT_SEI_MESSAGES: u32 = 1024;

/// `MAX_UINT_BITS(width)` (`libavcodec/cbs_internal.h`).
#[inline]
pub(crate) fn max_uint_bits(width: i32) -> u32 {
    if width <= 0 {
        0
    } else if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    }
}

/// `av_log2()` for non-zero values.
#[inline]
fn av_log2(v: u32) -> i32 {
    debug_assert!(v != 0);
    31 - v.leading_zeros() as i32
}

// ---------------------------------------------------------------------------
// Bit-level reader
// ---------------------------------------------------------------------------

/// Thin wrapper over [`GetBitContext`] adding the CBS range-checked accessors.
#[derive(Clone, Copy)]
pub(crate) struct CbsReader<'a> {
    gb: GetBitContext<'a>,
}

impl<'a> CbsReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(data),
        }
    }

    #[inline]
    pub(crate) fn position(&self) -> i32 {
        self.gb.get_bits_count()
    }

    #[inline]
    pub(crate) fn bits_left(&self) -> i32 {
        self.gb.bits_left()
    }

    #[inline]
    pub(crate) fn byte_alignment(&self) -> i32 {
        self.gb.get_bits_count() % 8
    }

    #[inline]
    pub(crate) fn show_byte(&self) -> u32 {
        self.gb.show_bits(8)
    }

    /// The underlying input buffer (`GetBitContext.buffer`).
    #[inline]
    pub(crate) fn buffer(&self) -> &'a [u8] {
        self.gb.buffer()
    }

    /// `show_bits(s, n)` (peek without consuming).
    #[inline]
    pub(crate) fn show_bits(&self, n: i32) -> u32 {
        self.gb.show_bits(n)
    }

    #[inline]
    pub(crate) fn skip_bits_long(&mut self, n: i32) {
        self.gb.skip_bits_long(n);
    }

    #[inline]
    pub(crate) fn get_bits(&mut self, n: i32) -> u32 {
        self.gb.get_bits(n)
    }

    /// `ff_cbs_read_unsigned`: width 1..=32, errors when the bitstream ends.
    pub(crate) fn u(&mut self, width: i32, range_min: u32, range_max: u32) -> Result<u32, i32> {
        debug_assert!(width > 0 && width <= 32);
        if self.gb.bits_left() < width {
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(width);
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ub(width, name)`: range `[0, MAX_UINT_BITS(width)]`.
    pub(crate) fn ub(&mut self, width: i32) -> Result<u32, i32> {
        self.u(width, 0, max_uint_bits(width))
    }

    /// `flag(name)`.
    pub(crate) fn flag(&mut self) -> Result<u8, i32> {
        Ok(self.ub(1)? as u8)
    }

    /// `fixed(width, name, value)`.
    pub(crate) fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32> {
        self.u(width, value, value)?;
        Ok(())
    }

    /// `ff_cbs_read_ue_golomb` (cbs_h2645.c), literal port.
    pub(crate) fn ue(&mut self, range_min: u32, range_max: u32) -> Result<u32, i32> {
        let max_length = self.gb.bits_left().min(32);
        let leading_bits = if max_length > 0 {
            self.gb.show_bits_long(max_length)
        } else {
            0
        };
        if leading_bits == 0 {
            // "Invalid ue-golomb code: more than 31 zeroes" or
            // "bitstream ended".
            return Err(AVERROR_INVALIDDATA);
        }
        let leading_zeroes = max_length - 1 - av_log2(leading_bits);
        self.gb.skip_bits_long(leading_zeroes);

        if self.gb.bits_left() < leading_zeroes + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(leading_zeroes + 1) - 1;
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_read_se_golomb`, literal port.
    pub(crate) fn se(&mut self, range_min: i32, range_max: i32) -> Result<i32, i32> {
        let max_length = self.gb.bits_left().min(32);
        let leading_bits = if max_length > 0 {
            self.gb.show_bits_long(max_length)
        } else {
            0
        };
        if leading_bits == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let leading_zeroes = max_length - 1 - av_log2(leading_bits);
        self.gb.skip_bits_long(leading_zeroes);

        if self.gb.bits_left() < leading_zeroes + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let unsigned_value = self.gb.get_bits_long(leading_zeroes + 1);
        let value: i32 = if unsigned_value & 1 != 0 {
            (unsigned_value / 2).wrapping_neg() as i32
        } else {
            (unsigned_value / 2) as i32
        };
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_h2645_read_more_rbsp_data`.
    pub(crate) fn more_rbsp_data(&self) -> bool {
        let bits_left = self.gb.bits_left();
        if bits_left > 8 {
            return true;
        }
        if bits_left == 0 {
            return false;
        }
        (self.gb.show_bits(bits_left) & max_uint_bits(bits_left - 1)) != 0
    }
}

// ---------------------------------------------------------------------------
// Bit-level writer
// ---------------------------------------------------------------------------

/// Thin wrapper over [`PutBitContext`] adding the CBS range-checked accessors.
#[derive(Clone, Default)]
pub(crate) struct CbsWriter {
    pub(crate) pb: PutBitContext,
}

impl CbsWriter {
    pub(crate) fn new() -> Self {
        Self {
            pb: PutBitContext::new(),
        }
    }

    #[inline]
    pub(crate) fn put_bits_count(&self) -> i32 {
        self.pb.put_bits_count()
    }

    #[inline]
    pub(crate) fn put_bits(&mut self, n: i32, value: u32) {
        self.pb.put_bits(n, value as u64);
    }

    pub(crate) fn into_bytes(mut self) -> Vec<u8> {
        self.pb.flush_put_bits();
        self.pb.output().to_vec()
    }

    /// `ff_cbs_write_unsigned`.
    pub(crate) fn u(
        &mut self,
        width: i32,
        value: u32,
        range_min: u32,
        range_max: u32,
    ) -> Result<(), i32> {
        debug_assert!(width > 0 && width <= 32);
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        // C checks put_bits_left(pbc) < width and returns ENOSPC; the Rust
        // writer grows instead, so it can never be exhausted.
        self.put_bits(width, value);
        Ok(())
    }

    /// `ub(width, name)`.
    pub(crate) fn ub(&mut self, width: i32, value: u32) -> Result<(), i32> {
        self.u(width, value, 0, max_uint_bits(width))
    }

    /// `flag(name)`.
    pub(crate) fn flag(&mut self, value: u8) -> Result<(), i32> {
        self.ub(1, value as u32)
    }

    /// `fixed(width, name, value)`.
    pub(crate) fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32> {
        self.u(width, value, value, value)
    }

    /// `ff_cbs_write_ue_golomb`, literal port.
    pub(crate) fn ue(&mut self, value: u32, range_min: u32, range_max: u32) -> Result<(), i32> {
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        // C: av_assert0(value != UINT32_MAX).
        if value == u32::MAX {
            return Err(AVERROR_INVALIDDATA);
        }
        let len = av_log2(value + 1);
        self.put_bits(len, 0);
        if len + 1 < 32 {
            self.put_bits(len + 1, value + 1);
        } else {
            self.put_bits(32, value + 1);
        }
        Ok(())
    }

    /// `ff_cbs_write_se_golomb`, literal port.
    pub(crate) fn se(&mut self, value: i32, range_min: i32, range_max: i32) -> Result<(), i32> {
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        // C: av_assert0(value != INT32_MIN).
        if value == i32::MIN {
            return Err(AVERROR_INVALIDDATA);
        }
        let uvalue: u32 = if value == 0 {
            0
        } else if value > 0 {
            2 * value as u32 - 1
        } else {
            2 * (value as i64).unsigned_abs() as u32
        };
        let len = av_log2(uvalue + 1);
        self.put_bits(len, 0);
        if len + 1 < 32 {
            self.put_bits(len + 1, uvalue + 1);
        } else {
            self.put_bits(32, uvalue + 1);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Generic syntax helpers
// ---------------------------------------------------------------------------

/// `rbsp_trailing_bits()` read.
pub(crate) fn read_rbsp_trailing_bits(r: &mut CbsReader) -> Result<(), i32> {
    r.fixed(1, 1)?; // rbsp_stop_one_bit
    while r.byte_alignment() != 0 {
        r.fixed(1, 0)?; // rbsp_alignment_zero_bit
    }
    Ok(())
}

/// `rbsp_trailing_bits()` write.
pub(crate) fn write_rbsp_trailing_bits(w: &mut CbsWriter) -> Result<(), i32> {
    w.put_bits(1, 1);
    while w.put_bits_count() % 8 != 0 {
        w.put_bits(1, 0);
    }
    Ok(())
}

/// `infer()` on the write side: value must match the inferred one.
fn infer<T: PartialEq>(current: T, expected: T) -> Result<(), i32> {
    if current != expected {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// NAL unit header
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct H264RawNalUnitHeader {
    pub nal_ref_idc: u8,
    pub nal_unit_type: u8,
    pub svc_extension_flag: u8,
    pub avc_3d_extension_flag: u8,
}

pub(crate) fn read_nal_unit_header(
    r: &mut CbsReader,
    h: &mut H264RawNalUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    r.fixed(1, 0)?; // forbidden_zero_bit
    h.nal_ref_idc = r.ub(2)? as u8;
    h.nal_unit_type = r.ub(5)? as u8;

    if (1u32 << h.nal_unit_type) & valid_type_mask == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if h.nal_unit_type == 14 || h.nal_unit_type == 20 || h.nal_unit_type == 21 {
        if h.nal_unit_type != 21 {
            h.svc_extension_flag = r.flag()?;
        } else {
            h.avc_3d_extension_flag = r.flag()?;
        }
        // SVC / 3DAVC / MVC are not supported by the C syntax template
        // either (AVERROR_PATCHWELCOME).
        return Err(AVERROR_PATCHWELCOME);
    }
    Ok(())
}

pub(crate) fn write_nal_unit_header(w: &mut CbsWriter, h: &H264RawNalUnitHeader) -> Result<(), i32> {
    w.fixed(1, 0)?; // forbidden_zero_bit
    w.ub(2, h.nal_ref_idc as u32)?;
    w.ub(5, h.nal_unit_type as u32)?;
    if h.nal_unit_type == 14 || h.nal_unit_type == 20 || h.nal_unit_type == 21 {
        return Err(AVERROR_PATCHWELCOME);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SPS
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct H264RawScalingList {
    pub delta_scale: [i8; 64],
}

impl Default for H264RawScalingList {
    fn default() -> Self {
        Self {
            delta_scale: [0; 64],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct H264RawHrd {
    pub cpb_cnt_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub bit_rate_value_minus1: [u32; H264_MAX_CPB_CNT],
    pub cpb_size_value_minus1: [u32; H264_MAX_CPB_CNT],
    pub cbr_flag: [u8; H264_MAX_CPB_CNT],
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub time_offset_length: u8,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct H264RawVui {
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

    pub timing_info_present_flag: u8,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate_flag: u8,

    pub nal_hrd_parameters_present_flag: u8,
    pub nal_hrd_parameters: H264RawHrd,
    pub vcl_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters: H264RawHrd,
    pub low_delay_hrd_flag: u8,

    pub pic_struct_present_flag: u8,

    pub bitstream_restriction_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_mb_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
    pub max_num_reorder_frames: u8,
    pub max_dec_frame_buffering: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct H264RawSps {
    pub nal_unit_header: H264RawNalUnitHeader,

    pub profile_idc: u8,
    pub constraint_set0_flag: u8,
    pub constraint_set1_flag: u8,
    pub constraint_set2_flag: u8,
    pub constraint_set3_flag: u8,
    pub constraint_set4_flag: u8,
    pub constraint_set5_flag: u8,
    pub reserved_zero_2bits: u8,
    pub level_idc: u8,

    pub seq_parameter_set_id: u8,

    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub qpprime_y_zero_transform_bypass_flag: u8,

    pub seq_scaling_matrix_present_flag: u8,
    pub seq_scaling_list_present_flag: [u8; 12],
    pub scaling_list_4x4: [H264RawScalingList; 6],
    pub scaling_list_8x8: [H264RawScalingList; 6],

    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: u8,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    pub offset_for_ref_frame: [i32; 256],

    pub max_num_ref_frames: u8,
    pub gaps_in_frame_num_allowed_flag: u8,

    pub pic_width_in_mbs_minus1: u16,
    pub pic_height_in_map_units_minus1: u16,

    pub frame_mbs_only_flag: u8,
    pub mb_adaptive_frame_field_flag: u8,
    pub direct_8x8_inference_flag: u8,

    pub frame_cropping_flag: u8,
    pub frame_crop_left_offset: u16,
    pub frame_crop_right_offset: u16,
    pub frame_crop_top_offset: u16,
    pub frame_crop_bottom_offset: u16,

    pub vui_parameters_present_flag: u8,
    pub vui: H264RawVui,
}

impl Default for H264RawSps {
    fn default() -> Self {
        Self {
            nal_unit_header: H264RawNalUnitHeader::default(),
            profile_idc: 0,
            constraint_set0_flag: 0,
            constraint_set1_flag: 0,
            constraint_set2_flag: 0,
            constraint_set3_flag: 0,
            constraint_set4_flag: 0,
            constraint_set5_flag: 0,
            reserved_zero_2bits: 0,
            level_idc: 0,
            seq_parameter_set_id: 0,
            chroma_format_idc: 0,
            separate_colour_plane_flag: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: 0,
            seq_scaling_matrix_present_flag: 0,
            seq_scaling_list_present_flag: [0; 12],
            scaling_list_4x4: [H264RawScalingList::default(); 6],
            scaling_list_8x8: [H264RawScalingList::default(); 6],
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: 0,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: [0; 256],
            max_num_ref_frames: 0,
            gaps_in_frame_num_allowed_flag: 0,
            pic_width_in_mbs_minus1: 0,
            pic_height_in_map_units_minus1: 0,
            frame_mbs_only_flag: 0,
            mb_adaptive_frame_field_flag: 0,
            direct_8x8_inference_flag: 0,
            frame_cropping_flag: 0,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: 0,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: 0,
            vui_parameters_present_flag: 0,
            vui: H264RawVui::default(),
        }
    }
}

fn read_scaling_list(
    r: &mut CbsReader,
    list: &mut H264RawScalingList,
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    let mut scale: i32 = 8;
    for i in 0..size_of_scaling_list as usize {
        let delta = r.se(-128, 127)?;
        list.delta_scale[i] = delta as i8;
        scale = (scale + delta + 256) % 256;
        if scale == 0 {
            break;
        }
    }
    Ok(())
}

fn write_scaling_list(
    w: &mut CbsWriter,
    list: &H264RawScalingList,
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    let mut scale: i32 = 8;
    for i in 0..size_of_scaling_list as usize {
        let delta = i32::from(list.delta_scale[i]);
        w.se(delta, -128, 127)?;
        scale = (scale + delta + 256) % 256;
        if scale == 0 {
            break;
        }
    }
    Ok(())
}

fn read_hrd_parameters(r: &mut CbsReader, hrd: &mut H264RawHrd) -> Result<(), i32> {
    hrd.cpb_cnt_minus1 = r.ue(0, 31)? as u8;
    hrd.bit_rate_scale = r.ub(4)? as u8;
    hrd.cpb_size_scale = r.ub(4)? as u8;

    for i in 0..=hrd.cpb_cnt_minus1 as usize {
        hrd.bit_rate_value_minus1[i] = r.ue(0, u32::MAX - 1)?;
        hrd.cpb_size_value_minus1[i] = r.ue(0, u32::MAX - 1)?;
        hrd.cbr_flag[i] = r.flag()?;
    }
    hrd.initial_cpb_removal_delay_length_minus1 = r.ub(5)? as u8;
    hrd.cpb_removal_delay_length_minus1 = r.ub(5)? as u8;
    hrd.dpb_output_delay_length_minus1 = r.ub(5)? as u8;
    hrd.time_offset_length = r.ub(5)? as u8;
    Ok(())
}

fn write_hrd_parameters(w: &mut CbsWriter, hrd: &H264RawHrd) -> Result<(), i32> {
    w.ue(hrd.cpb_cnt_minus1 as u32, 0, 31)?;
    w.ub(4, hrd.bit_rate_scale as u32)?;
    w.ub(4, hrd.cpb_size_scale as u32)?;

    for i in 0..=hrd.cpb_cnt_minus1 as usize {
        w.ue(hrd.bit_rate_value_minus1[i], 0, u32::MAX - 1)?;
        w.ue(hrd.cpb_size_value_minus1[i], 0, u32::MAX - 1)?;
        w.flag(hrd.cbr_flag[i])?;
    }
    w.ub(5, hrd.initial_cpb_removal_delay_length_minus1 as u32)?;
    w.ub(5, hrd.cpb_removal_delay_length_minus1 as u32)?;
    w.ub(5, hrd.dpb_output_delay_length_minus1 as u32)?;
    w.ub(5, hrd.time_offset_length as u32)?;
    Ok(())
}

/// `max_num_reorder_frames` / `max_dec_frame_buffering` inference for the
/// default VUI (shared by read and write).
fn default_dpb_values(profile_idc: u8, constraint_set3_flag: u8) -> (u8, u8) {
    if (profile_idc == 44
        || profile_idc == 86
        || profile_idc == 100
        || profile_idc == 110
        || profile_idc == 122
        || profile_idc == 244)
        && constraint_set3_flag != 0
    {
        (0, 0)
    } else {
        (H264_MAX_DPB_FRAMES as u8, H264_MAX_DPB_FRAMES as u8)
    }
}

fn read_vui_parameters(
    r: &mut CbsReader,
    vui: &mut H264RawVui,
    profile_idc: u8,
    constraint_set3_flag: u8,
) -> Result<(), i32> {
    vui.aspect_ratio_info_present_flag = r.flag()?;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = r.ub(8)? as u8;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = r.ub(16)? as u16;
            vui.sar_height = r.ub(16)? as u16;
        }
    } else {
        vui.aspect_ratio_idc = 0;
    }

    vui.overscan_info_present_flag = r.flag()?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = r.flag()?;
    }

    vui.video_signal_type_present_flag = r.flag()?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = r.ub(3)? as u8;
        vui.video_full_range_flag = r.flag()?;
        vui.colour_description_present_flag = r.flag()?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = r.ub(8)? as u8;
            vui.transfer_characteristics = r.ub(8)? as u8;
            vui.matrix_coefficients = r.ub(8)? as u8;
        } else {
            vui.colour_primaries = 2;
            vui.transfer_characteristics = 2;
            vui.matrix_coefficients = 2;
        }
    } else {
        vui.video_format = 5;
        vui.video_full_range_flag = 0;
        vui.colour_primaries = 2;
        vui.transfer_characteristics = 2;
        vui.matrix_coefficients = 2;
    }

    vui.chroma_loc_info_present_flag = r.flag()?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = r.ue(0, 5)? as u8;
        vui.chroma_sample_loc_type_bottom_field = r.ue(0, 5)? as u8;
    } else {
        vui.chroma_sample_loc_type_top_field = 0;
        vui.chroma_sample_loc_type_bottom_field = 0;
    }

    vui.timing_info_present_flag = r.flag()?;
    if vui.timing_info_present_flag != 0 {
        vui.num_units_in_tick = r.u(32, 1, u32::MAX)?;
        vui.time_scale = r.u(32, 1, u32::MAX)?;
        vui.fixed_frame_rate_flag = r.flag()?;
    } else {
        vui.fixed_frame_rate_flag = 0;
    }

    vui.nal_hrd_parameters_present_flag = r.flag()?;
    if vui.nal_hrd_parameters_present_flag != 0 {
        read_hrd_parameters(r, &mut vui.nal_hrd_parameters)?;
    }

    vui.vcl_hrd_parameters_present_flag = r.flag()?;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        read_hrd_parameters(r, &mut vui.vcl_hrd_parameters)?;
    }

    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        vui.low_delay_hrd_flag = r.flag()?;
    } else {
        vui.low_delay_hrd_flag = 1 - vui.fixed_frame_rate_flag;
    }

    vui.pic_struct_present_flag = r.flag()?;

    vui.bitstream_restriction_flag = r.flag()?;
    if vui.bitstream_restriction_flag != 0 {
        vui.motion_vectors_over_pic_boundaries_flag = r.flag()?;
        vui.max_bytes_per_pic_denom = r.ue(0, 16)? as u8;
        vui.max_bits_per_mb_denom = r.ue(0, 16)? as u8;
        vui.log2_max_mv_length_horizontal = r.ue(0, 16)? as u8;
        vui.log2_max_mv_length_vertical = r.ue(0, 16)? as u8;
        vui.max_num_reorder_frames = r.ue(0, H264_MAX_DPB_FRAMES)? as u8;
        vui.max_dec_frame_buffering = r.ue(0, H264_MAX_DPB_FRAMES)? as u8;
    } else {
        vui.motion_vectors_over_pic_boundaries_flag = 1;
        vui.max_bytes_per_pic_denom = 2;
        vui.max_bits_per_mb_denom = 1;
        vui.log2_max_mv_length_horizontal = 15;
        vui.log2_max_mv_length_vertical = 15;
        let (reorder, buffering) = default_dpb_values(profile_idc, constraint_set3_flag);
        vui.max_num_reorder_frames = reorder;
        vui.max_dec_frame_buffering = buffering;
    }
    Ok(())
}

fn write_vui_parameters(
    w: &mut CbsWriter,
    vui: &H264RawVui,
    profile_idc: u8,
    constraint_set3_flag: u8,
) -> Result<(), i32> {
    w.flag(vui.aspect_ratio_info_present_flag)?;
    if vui.aspect_ratio_info_present_flag != 0 {
        w.ub(8, vui.aspect_ratio_idc as u32)?;
        if vui.aspect_ratio_idc == 255 {
            w.ub(16, vui.sar_width as u32)?;
            w.ub(16, vui.sar_height as u32)?;
        }
    } else {
        infer(vui.aspect_ratio_idc, 0)?;
    }

    w.flag(vui.overscan_info_present_flag)?;
    if vui.overscan_info_present_flag != 0 {
        w.flag(vui.overscan_appropriate_flag)?;
    }

    w.flag(vui.video_signal_type_present_flag)?;
    if vui.video_signal_type_present_flag != 0 {
        w.ub(3, vui.video_format as u32)?;
        w.flag(vui.video_full_range_flag)?;
        w.flag(vui.colour_description_present_flag)?;
        if vui.colour_description_present_flag != 0 {
            w.ub(8, vui.colour_primaries as u32)?;
            w.ub(8, vui.transfer_characteristics as u32)?;
            w.ub(8, vui.matrix_coefficients as u32)?;
        } else {
            infer(vui.colour_primaries, 2)?;
            infer(vui.transfer_characteristics, 2)?;
            infer(vui.matrix_coefficients, 2)?;
        }
    } else {
        infer(vui.video_format, 5)?;
        infer(vui.video_full_range_flag, 0)?;
        infer(vui.colour_primaries, 2)?;
        infer(vui.transfer_characteristics, 2)?;
        infer(vui.matrix_coefficients, 2)?;
    }

    w.flag(vui.chroma_loc_info_present_flag)?;
    if vui.chroma_loc_info_present_flag != 0 {
        w.ue(vui.chroma_sample_loc_type_top_field as u32, 0, 5)?;
        w.ue(vui.chroma_sample_loc_type_bottom_field as u32, 0, 5)?;
    } else {
        infer(vui.chroma_sample_loc_type_top_field, 0)?;
        infer(vui.chroma_sample_loc_type_bottom_field, 0)?;
    }

    w.flag(vui.timing_info_present_flag)?;
    if vui.timing_info_present_flag != 0 {
        w.u(32, vui.num_units_in_tick, 1, u32::MAX)?;
        w.u(32, vui.time_scale, 1, u32::MAX)?;
        w.flag(vui.fixed_frame_rate_flag)?;
    } else {
        infer(vui.fixed_frame_rate_flag, 0)?;
    }

    w.flag(vui.nal_hrd_parameters_present_flag)?;
    if vui.nal_hrd_parameters_present_flag != 0 {
        write_hrd_parameters(w, &vui.nal_hrd_parameters)?;
    }

    w.flag(vui.vcl_hrd_parameters_present_flag)?;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        write_hrd_parameters(w, &vui.vcl_hrd_parameters)?;
    }

    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        w.flag(vui.low_delay_hrd_flag)?;
    } else {
        infer(vui.low_delay_hrd_flag, 1 - vui.fixed_frame_rate_flag)?;
    }

    w.flag(vui.pic_struct_present_flag)?;

    w.flag(vui.bitstream_restriction_flag)?;
    if vui.bitstream_restriction_flag != 0 {
        w.flag(vui.motion_vectors_over_pic_boundaries_flag)?;
        w.ue(vui.max_bytes_per_pic_denom as u32, 0, 16)?;
        w.ue(vui.max_bits_per_mb_denom as u32, 0, 16)?;
        w.ue(vui.log2_max_mv_length_horizontal as u32, 0, 16)?;
        w.ue(vui.log2_max_mv_length_vertical as u32, 0, 16)?;
        w.ue(vui.max_num_reorder_frames as u32, 0, H264_MAX_DPB_FRAMES)?;
        w.ue(vui.max_dec_frame_buffering as u32, 0, H264_MAX_DPB_FRAMES)?;
    } else {
        infer(vui.motion_vectors_over_pic_boundaries_flag, 1)?;
        infer(vui.max_bytes_per_pic_denom, 2)?;
        infer(vui.max_bits_per_mb_denom, 1)?;
        infer(vui.log2_max_mv_length_horizontal, 15)?;
        infer(vui.log2_max_mv_length_vertical, 15)?;
        let (reorder, buffering) = default_dpb_values(profile_idc, constraint_set3_flag);
        infer(vui.max_num_reorder_frames, reorder)?;
        infer(vui.max_dec_frame_buffering, buffering)?;
    }
    Ok(())
}

fn read_vui_parameters_default(vui: &mut H264RawVui, profile_idc: u8, constraint_set3_flag: u8) {
    vui.aspect_ratio_idc = 0;

    vui.video_format = 5;
    vui.video_full_range_flag = 0;
    vui.colour_primaries = 2;
    vui.transfer_characteristics = 2;
    vui.matrix_coefficients = 2;

    vui.chroma_sample_loc_type_top_field = 0;
    vui.chroma_sample_loc_type_bottom_field = 0;

    vui.fixed_frame_rate_flag = 0;
    vui.low_delay_hrd_flag = 1;

    vui.pic_struct_present_flag = 0;

    vui.motion_vectors_over_pic_boundaries_flag = 1;
    vui.max_bytes_per_pic_denom = 2;
    vui.max_bits_per_mb_denom = 1;
    vui.log2_max_mv_length_horizontal = 15;
    vui.log2_max_mv_length_vertical = 15;

    let (reorder, buffering) = default_dpb_values(profile_idc, constraint_set3_flag);
    vui.max_num_reorder_frames = reorder;
    vui.max_dec_frame_buffering = buffering;
}

fn write_vui_parameters_default(
    _w: &mut CbsWriter,
    vui: &H264RawVui,
    profile_idc: u8,
    constraint_set3_flag: u8,
) -> Result<(), i32> {
    infer(vui.aspect_ratio_idc, 0)?;

    infer(vui.video_format, 5)?;
    infer(vui.video_full_range_flag, 0)?;
    infer(vui.colour_primaries, 2)?;
    infer(vui.transfer_characteristics, 2)?;
    infer(vui.matrix_coefficients, 2)?;

    infer(vui.chroma_sample_loc_type_top_field, 0)?;
    infer(vui.chroma_sample_loc_type_bottom_field, 0)?;

    infer(vui.fixed_frame_rate_flag, 0)?;
    infer(vui.low_delay_hrd_flag, 1)?;

    infer(vui.pic_struct_present_flag, 0)?;

    infer(vui.motion_vectors_over_pic_boundaries_flag, 1)?;
    infer(vui.max_bytes_per_pic_denom, 2)?;
    infer(vui.max_bits_per_mb_denom, 1)?;
    infer(vui.log2_max_mv_length_horizontal, 15)?;
    infer(vui.log2_max_mv_length_vertical, 15)?;

    let (reorder, buffering) = default_dpb_values(profile_idc, constraint_set3_flag);
    infer(vui.max_num_reorder_frames, reorder)?;
    infer(vui.max_dec_frame_buffering, buffering)?;
    Ok(())
}

pub(crate) fn read_sps(r: &mut CbsReader) -> Result<H264RawSps, i32> {
    let mut s = H264RawSps::default();

    read_nal_unit_header(r, &mut s.nal_unit_header, 1 << H264_NAL_SPS)?;

    s.profile_idc = r.ub(8)? as u8;

    s.constraint_set0_flag = r.flag()?;
    s.constraint_set1_flag = r.flag()?;
    s.constraint_set2_flag = r.flag()?;
    s.constraint_set3_flag = r.flag()?;
    s.constraint_set4_flag = r.flag()?;
    s.constraint_set5_flag = r.flag()?;

    s.reserved_zero_2bits = r.u(2, 0, 0)? as u8;

    s.level_idc = r.ub(8)? as u8;

    s.seq_parameter_set_id = r.ue(0, 31)? as u8;

    if s.profile_idc == 100
        || s.profile_idc == 110
        || s.profile_idc == 122
        || s.profile_idc == 244
        || s.profile_idc == 44
        || s.profile_idc == 83
        || s.profile_idc == 86
        || s.profile_idc == 118
        || s.profile_idc == 128
        || s.profile_idc == 138
    {
        s.chroma_format_idc = r.ue(0, 3)? as u8;

        if s.chroma_format_idc == 3 {
            s.separate_colour_plane_flag = r.flag()?;
        } else {
            s.separate_colour_plane_flag = 0;
        }

        s.bit_depth_luma_minus8 = r.ue(0, 6)? as u8;
        s.bit_depth_chroma_minus8 = r.ue(0, 6)? as u8;

        s.qpprime_y_zero_transform_bypass_flag = r.flag()?;

        s.seq_scaling_matrix_present_flag = r.flag()?;
        if s.seq_scaling_matrix_present_flag != 0 {
            let count = if s.chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                let present = r.flag()?;
                s.seq_scaling_list_present_flag[i] = present;
                if present != 0 {
                    if i < 6 {
                        read_scaling_list(r, &mut s.scaling_list_4x4[i], 16)?;
                    } else {
                        read_scaling_list(r, &mut s.scaling_list_8x8[i - 6], 64)?;
                    }
                }
            }
        }
    } else {
        s.chroma_format_idc = if s.profile_idc == 183 { 0 } else { 1 };
        s.separate_colour_plane_flag = 0;
        s.bit_depth_luma_minus8 = 0;
        s.bit_depth_chroma_minus8 = 0;
    }

    s.log2_max_frame_num_minus4 = r.ue(0, 12)? as u8;
    s.pic_order_cnt_type = r.ue(0, 2)? as u8;

    if s.pic_order_cnt_type == 0 {
        s.log2_max_pic_order_cnt_lsb_minus4 = r.ue(0, 12)? as u8;
    } else if s.pic_order_cnt_type == 1 {
        s.delta_pic_order_always_zero_flag = r.flag()?;
        s.offset_for_non_ref_pic = r.se(i32::MIN + 1, i32::MAX)?;
        s.offset_for_top_to_bottom_field = r.se(i32::MIN + 1, i32::MAX)?;
        s.num_ref_frames_in_pic_order_cnt_cycle = r.ue(0, 255)? as u8;

        for i in 0..s.num_ref_frames_in_pic_order_cnt_cycle as usize {
            s.offset_for_ref_frame[i] = r.se(i32::MIN + 1, i32::MAX)?;
        }
    }

    s.max_num_ref_frames = r.ue(0, H264_MAX_DPB_FRAMES)? as u8;
    s.gaps_in_frame_num_allowed_flag = r.flag()?;

    s.pic_width_in_mbs_minus1 = r.ue(0, H264_MAX_MB_WIDTH)? as u16;
    s.pic_height_in_map_units_minus1 = r.ue(0, H264_MAX_MB_HEIGHT)? as u16;

    s.frame_mbs_only_flag = r.flag()?;
    if s.frame_mbs_only_flag == 0 {
        s.mb_adaptive_frame_field_flag = r.flag()?;
    }

    s.direct_8x8_inference_flag = r.flag()?;

    s.frame_cropping_flag = r.flag()?;
    if s.frame_cropping_flag != 0 {
        s.frame_crop_left_offset = r.ue(0, H264_MAX_WIDTH)? as u16;
        s.frame_crop_right_offset = r.ue(0, H264_MAX_WIDTH)? as u16;
        s.frame_crop_top_offset = r.ue(0, H264_MAX_HEIGHT)? as u16;
        s.frame_crop_bottom_offset = r.ue(0, H264_MAX_HEIGHT)? as u16;
    }

    s.vui_parameters_present_flag = r.flag()?;
    if s.vui_parameters_present_flag != 0 {
        read_vui_parameters(r, &mut s.vui, s.profile_idc, s.constraint_set3_flag)?;
    } else {
        read_vui_parameters_default(&mut s.vui, s.profile_idc, s.constraint_set3_flag);
    }

    read_rbsp_trailing_bits(r)?;
    Ok(s)
}

pub(crate) fn write_sps(w: &mut CbsWriter, s: &H264RawSps) -> Result<(), i32> {
    write_nal_unit_header(w, &s.nal_unit_header)?;

    w.ub(8, s.profile_idc as u32)?;

    w.flag(s.constraint_set0_flag)?;
    w.flag(s.constraint_set1_flag)?;
    w.flag(s.constraint_set2_flag)?;
    w.flag(s.constraint_set3_flag)?;
    w.flag(s.constraint_set4_flag)?;
    w.flag(s.constraint_set5_flag)?;

    w.u(2, s.reserved_zero_2bits as u32, 0, 0)?;

    w.ub(8, s.level_idc as u32)?;

    w.ue(s.seq_parameter_set_id as u32, 0, 31)?;

    if s.profile_idc == 100
        || s.profile_idc == 110
        || s.profile_idc == 122
        || s.profile_idc == 244
        || s.profile_idc == 44
        || s.profile_idc == 83
        || s.profile_idc == 86
        || s.profile_idc == 118
        || s.profile_idc == 128
        || s.profile_idc == 138
    {
        w.ue(s.chroma_format_idc as u32, 0, 3)?;

        if s.chroma_format_idc == 3 {
            w.flag(s.separate_colour_plane_flag)?;
        } else {
            infer(s.separate_colour_plane_flag, 0)?;
        }

        w.ue(s.bit_depth_luma_minus8 as u32, 0, 6)?;
        w.ue(s.bit_depth_chroma_minus8 as u32, 0, 6)?;

        w.flag(s.qpprime_y_zero_transform_bypass_flag)?;

        w.flag(s.seq_scaling_matrix_present_flag)?;
        if s.seq_scaling_matrix_present_flag != 0 {
            let count = if s.chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                w.flag(s.seq_scaling_list_present_flag[i])?;
                if s.seq_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        write_scaling_list(w, &s.scaling_list_4x4[i], 16)?;
                    } else {
                        write_scaling_list(w, &s.scaling_list_8x8[i - 6], 64)?;
                    }
                }
            }
        }
    } else {
        infer(
            s.chroma_format_idc,
            if s.profile_idc == 183 { 0 } else { 1 },
        )?;
        infer(s.separate_colour_plane_flag, 0)?;
        infer(s.bit_depth_luma_minus8, 0)?;
        infer(s.bit_depth_chroma_minus8, 0)?;
    }

    w.ue(s.log2_max_frame_num_minus4 as u32, 0, 12)?;
    w.ue(s.pic_order_cnt_type as u32, 0, 2)?;

    if s.pic_order_cnt_type == 0 {
        w.ue(s.log2_max_pic_order_cnt_lsb_minus4 as u32, 0, 12)?;
    } else if s.pic_order_cnt_type == 1 {
        w.flag(s.delta_pic_order_always_zero_flag)?;
        w.se(s.offset_for_non_ref_pic, i32::MIN + 1, i32::MAX)?;
        w.se(s.offset_for_top_to_bottom_field, i32::MIN + 1, i32::MAX)?;
        w.ue(s.num_ref_frames_in_pic_order_cnt_cycle as u32, 0, 255)?;

        for i in 0..s.num_ref_frames_in_pic_order_cnt_cycle as usize {
            w.se(s.offset_for_ref_frame[i], i32::MIN + 1, i32::MAX)?;
        }
    }

    w.ue(s.max_num_ref_frames as u32, 0, H264_MAX_DPB_FRAMES)?;
    w.flag(s.gaps_in_frame_num_allowed_flag)?;

    w.ue(s.pic_width_in_mbs_minus1 as u32, 0, H264_MAX_MB_WIDTH)?;
    w.ue(
        s.pic_height_in_map_units_minus1 as u32,
        0,
        H264_MAX_MB_HEIGHT,
    )?;

    w.flag(s.frame_mbs_only_flag)?;
    if s.frame_mbs_only_flag == 0 {
        w.flag(s.mb_adaptive_frame_field_flag)?;
    }

    w.flag(s.direct_8x8_inference_flag)?;

    w.flag(s.frame_cropping_flag)?;
    if s.frame_cropping_flag != 0 {
        w.ue(s.frame_crop_left_offset as u32, 0, H264_MAX_WIDTH)?;
        w.ue(s.frame_crop_right_offset as u32, 0, H264_MAX_WIDTH)?;
        w.ue(s.frame_crop_top_offset as u32, 0, H264_MAX_HEIGHT)?;
        w.ue(s.frame_crop_bottom_offset as u32, 0, H264_MAX_HEIGHT)?;
    }

    w.flag(s.vui_parameters_present_flag)?;
    if s.vui_parameters_present_flag != 0 {
        write_vui_parameters(w, &s.vui, s.profile_idc, s.constraint_set3_flag)?;
    } else {
        write_vui_parameters_default(w, &s.vui, s.profile_idc, s.constraint_set3_flag)?;
    }

    write_rbsp_trailing_bits(w)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// PPS
// ---------------------------------------------------------------------------

/// `H264_MAX_SLICE_GROUPS` (libavcodec/h264.h).
pub(crate) const H264_MAX_SLICE_GROUPS: usize = 8;
/// `H264_MAX_REFS` = `2 * H264_MAX_DPB_FRAMES`.
pub(crate) const H264_MAX_REFS: usize = 32;
/// `H264_MAX_RPLM_COUNT` (libavcodec/h264.h).
pub(crate) const H264_MAX_RPLM_COUNT: usize = H264_MAX_REFS + 1;
/// `H264_MAX_MMCO_COUNT` (libavcodec/h264.h).
pub(crate) const H264_MAX_MMCO_COUNT: usize = H264_MAX_REFS * 2 + 3;

/// `H264RawPPS` (libavcodec/cbs_h264.h), with the scaling lists of the
/// picture parameter set.
#[derive(Clone, Debug)]
pub(crate) struct H264RawPps {
    pub nal_unit_header: H264RawNalUnitHeader,

    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,

    pub entropy_coding_mode_flag: u8,
    pub bottom_field_pic_order_in_frame_present_flag: u8,

    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub run_length_minus1: [u16; H264_MAX_SLICE_GROUPS],
    pub top_left: [u16; H264_MAX_SLICE_GROUPS],
    pub bottom_right: [u16; H264_MAX_SLICE_GROUPS],
    pub slice_group_change_direction_flag: u8,
    pub slice_group_change_rate_minus1: u16,
    pub pic_size_in_map_units_minus1: u16,

    pub slice_group_id: Vec<u8>,

    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,

    pub weighted_pred_flag: u8,
    pub weighted_bipred_idc: u8,

    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,

    pub deblocking_filter_control_present_flag: u8,
    pub constrained_intra_pred_flag: u8,

    pub more_rbsp_data: u8,

    pub redundant_pic_cnt_present_flag: u8,
    pub transform_8x8_mode_flag: u8,

    pub pic_scaling_matrix_present_flag: u8,
    pub pic_scaling_list_present_flag: [u8; 12],
    pub scaling_list_4x4: [H264RawScalingList; 6],
    pub scaling_list_8x8: [H264RawScalingList; 6],

    pub second_chroma_qp_index_offset: i8,
}

impl Default for H264RawPps {
    fn default() -> Self {
        Self {
            nal_unit_header: H264RawNalUnitHeader::default(),
            pic_parameter_set_id: 0,
            seq_parameter_set_id: 0,
            entropy_coding_mode_flag: 0,
            bottom_field_pic_order_in_frame_present_flag: 0,
            num_slice_groups_minus1: 0,
            slice_group_map_type: 0,
            run_length_minus1: [0; H264_MAX_SLICE_GROUPS],
            top_left: [0; H264_MAX_SLICE_GROUPS],
            bottom_right: [0; H264_MAX_SLICE_GROUPS],
            slice_group_change_direction_flag: 0,
            slice_group_change_rate_minus1: 0,
            pic_size_in_map_units_minus1: 0,
            slice_group_id: Vec::new(),
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: 0,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: 0,
            constrained_intra_pred_flag: 0,
            more_rbsp_data: 0,
            redundant_pic_cnt_present_flag: 0,
            transform_8x8_mode_flag: 0,
            pic_scaling_matrix_present_flag: 0,
            pic_scaling_list_present_flag: [0; 12],
            scaling_list_4x4: [H264RawScalingList::default(); 6],
            scaling_list_8x8: [H264RawScalingList::default(); 6],
            second_chroma_qp_index_offset: 0,
        }
    }
}

/// `pps()` of `cbs_h264_syntax_template.c`. `sps_list` is
/// `CodedBitstreamH264Context.sps[]`.
pub(crate) fn read_pps(
    r: &mut CbsReader,
    sps_list: &[Option<H264RawSps>],
) -> Result<H264RawPps, i32> {
    let mut p = H264RawPps::default();

    read_nal_unit_header(r, &mut p.nal_unit_header, 1 << H264_NAL_PPS)?;

    p.pic_parameter_set_id = r.ue(0, 255)? as u8;
    p.seq_parameter_set_id = r.ue(0, 31)? as u8;

    let Some(sps) = sps_list
        .get(p.seq_parameter_set_id as usize)
        .and_then(Option::as_ref)
    else {
        return Err(AVERROR_INVALIDDATA);
    };

    p.entropy_coding_mode_flag = r.flag()?;
    p.bottom_field_pic_order_in_frame_present_flag = r.flag()?;

    p.num_slice_groups_minus1 = r.ue(0, 7)? as u8;
    if p.num_slice_groups_minus1 > 0 {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);

        p.slice_group_map_type = r.ue(0, 6)? as u8;
        if p.slice_group_map_type == 0 {
            for i_group in 0..=p.num_slice_groups_minus1 as usize {
                p.run_length_minus1[i_group] = r.ue(0, pic_size - 1)? as u16;
            }
        } else if p.slice_group_map_type == 2 {
            for i_group in 0..p.num_slice_groups_minus1 as usize {
                p.top_left[i_group] = r.ue(0, pic_size - 1)? as u16;
                p.bottom_right[i_group] =
                    r.ue(u32::from(p.top_left[i_group]), pic_size - 1)? as u16;
            }
        } else if p.slice_group_map_type == 3
            || p.slice_group_map_type == 4
            || p.slice_group_map_type == 5
        {
            p.slice_group_change_direction_flag = r.flag()?;
            p.slice_group_change_rate_minus1 = r.ue(0, pic_size - 1)? as u16;
        } else if p.slice_group_map_type == 6 {
            p.pic_size_in_map_units_minus1 = r.ue(pic_size - 1, pic_size - 1)? as u16;
            let n = p.pic_size_in_map_units_minus1 as usize + 1;
            p.slice_group_id.reserve(n);
            let width = av_log2(2 * u32::from(p.num_slice_groups_minus1) + 1);
            for _ in 0..n {
                p.slice_group_id.push(
                    r.u(width as i32, 0, u32::from(p.num_slice_groups_minus1))? as u8,
                );
            }
        }
    }

    p.num_ref_idx_l0_default_active_minus1 = r.ue(0, 31)? as u8;
    p.num_ref_idx_l1_default_active_minus1 = r.ue(0, 31)? as u8;

    p.weighted_pred_flag = r.flag()?;
    p.weighted_bipred_idc = r.u(2, 0, 2)? as u8;

    p.pic_init_qp_minus26 =
        r.se(-26 - 6 * i32::from(sps.bit_depth_luma_minus8), 25)? as i8;
    p.pic_init_qs_minus26 = r.se(-26, 25)? as i8;
    p.chroma_qp_index_offset = r.se(-12, 12)? as i8;

    p.deblocking_filter_control_present_flag = r.flag()?;
    p.constrained_intra_pred_flag = r.flag()?;
    p.redundant_pic_cnt_present_flag = r.flag()?;

    p.more_rbsp_data = u8::from(r.more_rbsp_data());
    if p.more_rbsp_data != 0 {
        p.transform_8x8_mode_flag = r.flag()?;

        p.pic_scaling_matrix_present_flag = r.flag()?;
        if p.pic_scaling_matrix_present_flag != 0 {
            let count = 6
                + (if sps.chroma_format_idc != 3 { 2 } else { 6 })
                    * i32::from(p.transform_8x8_mode_flag != 0);
            for i in 0..count as usize {
                p.pic_scaling_list_present_flag[i] = r.flag()?;
                if p.pic_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        read_scaling_list(r, &mut p.scaling_list_4x4[i], 16)?;
                    } else {
                        read_scaling_list(r, &mut p.scaling_list_8x8[i - 6], 64)?;
                    }
                }
            }
        }

        p.second_chroma_qp_index_offset = r.se(-12, 12)? as i8;
    } else {
        p.transform_8x8_mode_flag = 0;
        p.pic_scaling_matrix_present_flag = 0;
        p.second_chroma_qp_index_offset = p.chroma_qp_index_offset;
    }

    read_rbsp_trailing_bits(r)?;

    Ok(p)
}

/// `pps()` write (`cbs_h264_syntax_template.c`). `sps_list` is the SPS table
/// of the writing context.
pub(crate) fn write_pps(
    w: &mut CbsWriter,
    p: &H264RawPps,
    sps_list: &[Option<H264RawSps>],
) -> Result<(), i32> {
    write_nal_unit_header(w, &p.nal_unit_header)?;

    w.ue(u32::from(p.pic_parameter_set_id), 0, 255)?;
    w.ue(u32::from(p.seq_parameter_set_id), 0, 31)?;

    let Some(sps) = sps_list
        .get(p.seq_parameter_set_id as usize)
        .and_then(Option::as_ref)
    else {
        return Err(AVERROR_INVALIDDATA);
    };

    w.flag(p.entropy_coding_mode_flag)?;
    w.flag(p.bottom_field_pic_order_in_frame_present_flag)?;

    w.ue(u32::from(p.num_slice_groups_minus1), 0, 7)?;
    if p.num_slice_groups_minus1 > 0 {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);

        w.ue(u32::from(p.slice_group_map_type), 0, 6)?;

        if p.slice_group_map_type == 0 {
            for i_group in 0..=p.num_slice_groups_minus1 as usize {
                w.ue(u32::from(p.run_length_minus1[i_group]), 0, pic_size - 1)?;
            }
        } else if p.slice_group_map_type == 2 {
            for i_group in 0..p.num_slice_groups_minus1 as usize {
                w.ue(u32::from(p.top_left[i_group]), 0, pic_size - 1)?;
                w.ue(
                    u32::from(p.bottom_right[i_group]),
                    u32::from(p.top_left[i_group]),
                    pic_size - 1,
                )?;
            }
        } else if p.slice_group_map_type == 3
            || p.slice_group_map_type == 4
            || p.slice_group_map_type == 5
        {
            w.flag(p.slice_group_change_direction_flag)?;
            w.ue(u32::from(p.slice_group_change_rate_minus1), 0, pic_size - 1)?;
        } else if p.slice_group_map_type == 6 {
            w.ue(
                u32::from(p.pic_size_in_map_units_minus1),
                pic_size - 1,
                pic_size - 1,
            )?;

            let width = av_log2(2 * u32::from(p.num_slice_groups_minus1) + 1);
            for i in 0..=p.pic_size_in_map_units_minus1 as usize {
                let Some(&group_id) = p.slice_group_id.get(i) else {
                    // C would read past the allocated array here.
                    return Err(AVERROR_INVALIDDATA);
                };
                w.u(width as i32, u32::from(group_id), 0, u32::from(p.num_slice_groups_minus1))?;
            }
        }
    }

    w.ue(u32::from(p.num_ref_idx_l0_default_active_minus1), 0, 31)?;
    w.ue(u32::from(p.num_ref_idx_l1_default_active_minus1), 0, 31)?;

    w.flag(p.weighted_pred_flag)?;
    w.u(2, u32::from(p.weighted_bipred_idc), 0, 2)?;

    w.se(
        i32::from(p.pic_init_qp_minus26),
        -26 - 6 * i32::from(sps.bit_depth_luma_minus8),
        25,
    )?;
    w.se(i32::from(p.pic_init_qs_minus26), -26, 25)?;
    w.se(i32::from(p.chroma_qp_index_offset), -12, 12)?;

    w.flag(p.deblocking_filter_control_present_flag)?;
    w.flag(p.constrained_intra_pred_flag)?;
    w.flag(p.redundant_pic_cnt_present_flag)?;

    if p.more_rbsp_data != 0 {
        w.flag(p.transform_8x8_mode_flag)?;

        w.flag(p.pic_scaling_matrix_present_flag)?;
        if p.pic_scaling_matrix_present_flag != 0 {
            let count = 6
                + (if sps.chroma_format_idc != 3 { 2 } else { 6 })
                    * i32::from(p.transform_8x8_mode_flag != 0);
            for i in 0..count as usize {
                w.flag(p.pic_scaling_list_present_flag[i])?;
                if p.pic_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        write_scaling_list(w, &p.scaling_list_4x4[i], 16)?;
                    } else {
                        write_scaling_list(w, &p.scaling_list_8x8[i - 6], 64)?;
                    }
                }
            }
        }

        w.se(i32::from(p.second_chroma_qp_index_offset), -12, 12)?;
    } else {
        infer(p.transform_8x8_mode_flag, 0)?;
        infer(p.pic_scaling_matrix_present_flag, 0)?;
        infer(p.second_chroma_qp_index_offset, p.chroma_qp_index_offset)?;
    }

    write_rbsp_trailing_bits(w)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Slice header
// ---------------------------------------------------------------------------

/// `H264RawSliceHeader` (`libavcodec/cbs_h264.h`), full field set so that the
/// header can be read and written back exactly like C.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct H264RawRplm {
    pub modification_of_pic_nums_idc: u8,
    pub abs_diff_pic_num_minus1: i32,
    pub long_term_pic_num: u8,
}

/// One `mmco[]` entry of `H264RawSliceHeader`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct H264RawMmco {
    pub memory_management_control_operation: u8,
    pub difference_of_pic_nums_minus1: i32,
    pub long_term_pic_num: u8,
    pub long_term_frame_idx: u8,
    pub max_long_term_frame_idx_plus1: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct H264RawSliceHeader {
    pub nal_unit_header: H264RawNalUnitHeader,

    /// `seq_parameter_set_id` of the SPS the slice header activated
    /// (`CodedBitstreamH264Context.active_sps` after parsing).
    pub active_sps_id: u8,

    pub first_mb_in_slice: u32,
    pub slice_type: u8,

    pub pic_parameter_set_id: u8,

    pub colour_plane_id: u8,

    pub frame_num: u16,
    pub field_pic_flag: u8,
    pub bottom_field_flag: u8,

    pub idr_pic_id: u16,

    pub pic_order_cnt_lsb: u16,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],

    pub redundant_pic_cnt: u8,
    pub direct_spatial_mv_pred_flag: u8,

    pub num_ref_idx_active_override_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,

    pub ref_pic_list_modification_flag_l0: u8,
    pub ref_pic_list_modification_flag_l1: u8,
    pub rplm_l0: [H264RawRplm; H264_MAX_RPLM_COUNT],
    pub rplm_l1: [H264RawRplm; H264_MAX_RPLM_COUNT],

    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,

    pub luma_weight_l0_flag: [u8; H264_MAX_REFS],
    pub luma_weight_l0: [i8; H264_MAX_REFS],
    pub luma_offset_l0: [i8; H264_MAX_REFS],
    pub chroma_weight_l0_flag: [u8; H264_MAX_REFS],
    pub chroma_weight_l0: [[i8; 2]; H264_MAX_REFS],
    pub chroma_offset_l0: [[i8; 2]; H264_MAX_REFS],

    pub luma_weight_l1_flag: [u8; H264_MAX_REFS],
    pub luma_weight_l1: [i8; H264_MAX_REFS],
    pub luma_offset_l1: [i8; H264_MAX_REFS],
    pub chroma_weight_l1_flag: [u8; H264_MAX_REFS],
    pub chroma_weight_l1: [[i8; 2]; H264_MAX_REFS],
    pub chroma_offset_l1: [[i8; 2]; H264_MAX_REFS],

    pub no_output_of_prior_pics_flag: u8,
    pub long_term_reference_flag: u8,

    pub adaptive_ref_pic_marking_mode_flag: u8,
    pub mmco: [H264RawMmco; H264_MAX_MMCO_COUNT],

    pub cabac_init_idc: u8,

    pub slice_qp_delta: i8,

    pub sp_for_switch_flag: u8,
    pub slice_qs_delta: i8,

    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,

    pub slice_group_change_cycle: u16,
}

impl Default for H264RawSliceHeader {
    fn default() -> Self {
        Self {
            nal_unit_header: H264RawNalUnitHeader::default(),
            active_sps_id: 0,
            first_mb_in_slice: 0,
            slice_type: 0,
            pic_parameter_set_id: 0,
            colour_plane_id: 0,
            frame_num: 0,
            field_pic_flag: 0,
            bottom_field_flag: 0,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0; 2],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred_flag: 0,
            num_ref_idx_active_override_flag: 0,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ref_pic_list_modification_flag_l0: 0,
            ref_pic_list_modification_flag_l1: 0,
            rplm_l0: [H264RawRplm::default(); H264_MAX_RPLM_COUNT],
            rplm_l1: [H264RawRplm::default(); H264_MAX_RPLM_COUNT],
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight_l0_flag: [0; H264_MAX_REFS],
            luma_weight_l0: [0; H264_MAX_REFS],
            luma_offset_l0: [0; H264_MAX_REFS],
            chroma_weight_l0_flag: [0; H264_MAX_REFS],
            chroma_weight_l0: [[0; 2]; H264_MAX_REFS],
            chroma_offset_l0: [[0; 2]; H264_MAX_REFS],
            luma_weight_l1_flag: [0; H264_MAX_REFS],
            luma_weight_l1: [0; H264_MAX_REFS],
            luma_offset_l1: [0; H264_MAX_REFS],
            chroma_weight_l1_flag: [0; H264_MAX_REFS],
            chroma_weight_l1: [[0; 2]; H264_MAX_REFS],
            chroma_offset_l1: [[0; 2]; H264_MAX_REFS],
            no_output_of_prior_pics_flag: 0,
            long_term_reference_flag: 0,
            adaptive_ref_pic_marking_mode_flag: 0,
            mmco: [H264RawMmco::default(); H264_MAX_MMCO_COUNT],
            cabac_init_idc: 0,
            slice_qp_delta: 0,
            sp_for_switch_flag: 0,
            slice_qs_delta: 0,
            disable_deblocking_filter_idc: 0,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            slice_group_change_cycle: 0,
        }
    }
}

/// `ref_pic_list_modification()` read.
fn read_ref_pic_list_modification(
    r: &mut CbsReader,
    hdr: &mut H264RawSliceHeader,
    sps: &H264RawSps,
) -> Result<(), i32> {
    let st = u32::from(hdr.slice_type);
    if st % 5 != 2 && st % 5 != 4 {
        hdr.ref_pic_list_modification_flag_l0 = r.flag()?;
        if hdr.ref_pic_list_modification_flag_l0 != 0 {
            for i in 0..H264_MAX_RPLM_COUNT {
                hdr.rplm_l0[i].modification_of_pic_nums_idc = r.ue(0, 3)? as u8;
                let mopn = u32::from(hdr.rplm_l0[i].modification_of_pic_nums_idc);
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    hdr.rplm_l0[i].abs_diff_pic_num_minus1 = r.ue(
                        0,
                        (1 + u32::from(hdr.field_pic_flag))
                            * (1 << (u32::from(sps.log2_max_frame_num_minus4) + 4)),
                    )? as i32;
                } else if mopn == 2 {
                    hdr.rplm_l0[i].long_term_pic_num =
                        r.ue(0, u32::from(sps.max_num_ref_frames).wrapping_sub(1))? as u8;
                }
            }
        }
    }

    if st % 5 == 1 {
        hdr.ref_pic_list_modification_flag_l1 = r.flag()?;
        if hdr.ref_pic_list_modification_flag_l1 != 0 {
            for i in 0..H264_MAX_RPLM_COUNT {
                hdr.rplm_l1[i].modification_of_pic_nums_idc = r.ue(0, 3)? as u8;
                let mopn = u32::from(hdr.rplm_l1[i].modification_of_pic_nums_idc);
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    hdr.rplm_l1[i].abs_diff_pic_num_minus1 = r.ue(
                        0,
                        (1 + u32::from(hdr.field_pic_flag))
                            * (1 << (u32::from(sps.log2_max_frame_num_minus4) + 4)),
                    )? as i32;
                } else if mopn == 2 {
                    hdr.rplm_l1[i].long_term_pic_num =
                        r.ue(0, u32::from(sps.max_num_ref_frames).wrapping_sub(1))? as u8;
                }
            }
        }
    }

    Ok(())
}

/// `ref_pic_list_modification()` write.
fn write_ref_pic_list_modification(
    w: &mut CbsWriter,
    hdr: &H264RawSliceHeader,
    sps: &H264RawSps,
) -> Result<(), i32> {
    let st = u32::from(hdr.slice_type);
    if st % 5 != 2 && st % 5 != 4 {
        w.flag(hdr.ref_pic_list_modification_flag_l0)?;
        if hdr.ref_pic_list_modification_flag_l0 != 0 {
            for i in 0..H264_MAX_RPLM_COUNT {
                w.ue(
                    u32::from(hdr.rplm_l0[i].modification_of_pic_nums_idc),
                    0,
                    3,
                )?;
                let mopn = u32::from(hdr.rplm_l0[i].modification_of_pic_nums_idc);
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    w.ue(
                        hdr.rplm_l0[i].abs_diff_pic_num_minus1 as u32,
                        0,
                        (1 + u32::from(hdr.field_pic_flag))
                            * (1 << (u32::from(sps.log2_max_frame_num_minus4) + 4)),
                    )?;
                } else if mopn == 2 {
                    w.ue(
                        u32::from(hdr.rplm_l0[i].long_term_pic_num),
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
            }
        }
    }

    if st % 5 == 1 {
        w.flag(hdr.ref_pic_list_modification_flag_l1)?;
        if hdr.ref_pic_list_modification_flag_l1 != 0 {
            for i in 0..H264_MAX_RPLM_COUNT {
                w.ue(
                    u32::from(hdr.rplm_l1[i].modification_of_pic_nums_idc),
                    0,
                    3,
                )?;
                let mopn = u32::from(hdr.rplm_l1[i].modification_of_pic_nums_idc);
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    w.ue(
                        hdr.rplm_l1[i].abs_diff_pic_num_minus1 as u32,
                        0,
                        (1 + u32::from(hdr.field_pic_flag))
                            * (1 << (u32::from(sps.log2_max_frame_num_minus4) + 4)),
                    )?;
                } else if mopn == 2 {
                    w.ue(
                        u32::from(hdr.rplm_l1[i].long_term_pic_num),
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
            }
        }
    }

    Ok(())
}

/// `pred_weight_table()` read.
fn read_pred_weight_table(
    r: &mut CbsReader,
    hdr: &mut H264RawSliceHeader,
    sps: &H264RawSps,
) -> Result<(), i32> {
    hdr.luma_log2_weight_denom = r.ue(0, 7)? as u8;

    let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;
    if chroma {
        hdr.chroma_log2_weight_denom = r.ue(0, 7)? as u8;
    }

    for i in 0..=hdr.num_ref_idx_l0_active_minus1 as usize {
        hdr.luma_weight_l0_flag[i] = r.flag()?;
        if hdr.luma_weight_l0_flag[i] != 0 {
            hdr.luma_weight_l0[i] = r.se(-128, 127)? as i8;
            hdr.luma_offset_l0[i] = r.se(-128, 127)? as i8;
        }
        if chroma {
            hdr.chroma_weight_l0_flag[i] = r.flag()?;
            if hdr.chroma_weight_l0_flag[i] != 0 {
                for j in 0..2 {
                    hdr.chroma_weight_l0[i][j] = r.se(-128, 127)? as i8;
                    hdr.chroma_offset_l0[i][j] = r.se(-128, 127)? as i8;
                }
            }
        }
    }

    if u32::from(hdr.slice_type) % 5 == 1 {
        for i in 0..=hdr.num_ref_idx_l1_active_minus1 as usize {
            hdr.luma_weight_l1_flag[i] = r.flag()?;
            if hdr.luma_weight_l1_flag[i] != 0 {
                hdr.luma_weight_l1[i] = r.se(-128, 127)? as i8;
                hdr.luma_offset_l1[i] = r.se(-128, 127)? as i8;
            }
            if chroma {
                hdr.chroma_weight_l1_flag[i] = r.flag()?;
                if hdr.chroma_weight_l1_flag[i] != 0 {
                    for j in 0..2 {
                        hdr.chroma_weight_l1[i][j] = r.se(-128, 127)? as i8;
                        hdr.chroma_offset_l1[i][j] = r.se(-128, 127)? as i8;
                    }
                }
            }
        }
    }

    Ok(())
}

/// `pred_weight_table()` write.
fn write_pred_weight_table(
    w: &mut CbsWriter,
    hdr: &H264RawSliceHeader,
    sps: &H264RawSps,
) -> Result<(), i32> {
    w.ue(u32::from(hdr.luma_log2_weight_denom), 0, 7)?;

    let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;
    if chroma {
        w.ue(u32::from(hdr.chroma_log2_weight_denom), 0, 7)?;
    }

    for i in 0..=hdr.num_ref_idx_l0_active_minus1 as usize {
        w.flag(hdr.luma_weight_l0_flag[i])?;
        if hdr.luma_weight_l0_flag[i] != 0 {
            w.se(i32::from(hdr.luma_weight_l0[i]), -128, 127)?;
            w.se(i32::from(hdr.luma_offset_l0[i]), -128, 127)?;
        }
        if chroma {
            w.flag(hdr.chroma_weight_l0_flag[i])?;
            if hdr.chroma_weight_l0_flag[i] != 0 {
                for j in 0..2 {
                    w.se(i32::from(hdr.chroma_weight_l0[i][j]), -128, 127)?;
                    w.se(i32::from(hdr.chroma_offset_l0[i][j]), -128, 127)?;
                }
            }
        }
    }

    if u32::from(hdr.slice_type) % 5 == 1 {
        for i in 0..=hdr.num_ref_idx_l1_active_minus1 as usize {
            w.flag(hdr.luma_weight_l1_flag[i])?;
            if hdr.luma_weight_l1_flag[i] != 0 {
                w.se(i32::from(hdr.luma_weight_l1[i]), -128, 127)?;
                w.se(i32::from(hdr.luma_offset_l1[i]), -128, 127)?;
            }
            if chroma {
                w.flag(hdr.chroma_weight_l1_flag[i])?;
                if hdr.chroma_weight_l1_flag[i] != 0 {
                    for j in 0..2 {
                        w.se(i32::from(hdr.chroma_weight_l1[i][j]), -128, 127)?;
                        w.se(i32::from(hdr.chroma_offset_l1[i][j]), -128, 127)?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// `dec_ref_pic_marking()` read.
fn read_dec_ref_pic_marking(
    r: &mut CbsReader,
    hdr: &mut H264RawSliceHeader,
    sps: &H264RawSps,
    idr_pic_flag: bool,
) -> Result<(), i32> {
    if idr_pic_flag {
        hdr.no_output_of_prior_pics_flag = r.flag()?;
        hdr.long_term_reference_flag = r.flag()?;
    } else {
        hdr.adaptive_ref_pic_marking_mode_flag = r.flag()?;
        if hdr.adaptive_ref_pic_marking_mode_flag != 0 {
            let mut i = 0usize;
            while i < H264_MAX_MMCO_COUNT {
                let mmco = r.ue(0, 6)?;
                hdr.mmco[i].memory_management_control_operation = mmco as u8;
                if mmco == 0 {
                    break;
                }
                if mmco == 1 || mmco == 3 {
                    hdr.mmco[i].difference_of_pic_nums_minus1 = r.ue(0, i32::MAX as u32)? as i32;
                }
                if mmco == 2 {
                    hdr.mmco[i].long_term_pic_num =
                        r.ue(0, u32::from(sps.max_num_ref_frames).wrapping_sub(1))? as u8;
                }
                if mmco == 3 || mmco == 6 {
                    hdr.mmco[i].long_term_frame_idx =
                        r.ue(0, u32::from(sps.max_num_ref_frames).wrapping_sub(1))? as u8;
                }
                if mmco == 4 {
                    hdr.mmco[i].max_long_term_frame_idx_plus1 =
                        r.ue(0, u32::from(sps.max_num_ref_frames))? as u8;
                }
                i += 1;
            }
            if i == H264_MAX_MMCO_COUNT {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    Ok(())
}

/// `dec_ref_pic_marking()` write.
fn write_dec_ref_pic_marking(
    w: &mut CbsWriter,
    hdr: &H264RawSliceHeader,
    sps: &H264RawSps,
    idr_pic_flag: bool,
) -> Result<(), i32> {
    if idr_pic_flag {
        w.flag(hdr.no_output_of_prior_pics_flag)?;
        w.flag(hdr.long_term_reference_flag)?;
    } else {
        w.flag(hdr.adaptive_ref_pic_marking_mode_flag)?;
        if hdr.adaptive_ref_pic_marking_mode_flag != 0 {
            let mut i = 0usize;
            while i < H264_MAX_MMCO_COUNT {
                w.ue(
                    u32::from(hdr.mmco[i].memory_management_control_operation),
                    0,
                    6,
                )?;
                let mmco = u32::from(hdr.mmco[i].memory_management_control_operation);
                if mmco == 0 {
                    break;
                }
                if mmco == 1 || mmco == 3 {
                    w.ue(hdr.mmco[i].difference_of_pic_nums_minus1 as u32, 0, i32::MAX as u32)?;
                }
                if mmco == 2 {
                    w.ue(
                        u32::from(hdr.mmco[i].long_term_pic_num),
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
                if mmco == 3 || mmco == 6 {
                    w.ue(
                        u32::from(hdr.mmco[i].long_term_frame_idx),
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
                if mmco == 4 {
                    w.ue(
                        u32::from(hdr.mmco[i].max_long_term_frame_idx_plus1),
                        0,
                        u32::from(sps.max_num_ref_frames),
                    )?;
                }
                i += 1;
            }
            if i == H264_MAX_MMCO_COUNT {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    Ok(())
}

/// `slice_header()` of `cbs_h264_syntax_template.c`. The SPS/PPS arrays are
/// `CodedBitstreamH264Context.sps[]`/`pps[]`, and
/// `last_slice_nal_unit_type` is its `last_slice_nal_unit_type`, updated in
/// place.
pub(crate) fn read_slice_header(
    r: &mut CbsReader,
    sps_list: &[Option<H264RawSps>],
    pps_list: &[Option<H264RawPps>],
    last_slice_nal_unit_type: &mut u32,
) -> Result<H264RawSliceHeader, i32> {
    let mut hdr = H264RawSliceHeader::default();

    read_nal_unit_header(
        r,
        &mut hdr.nal_unit_header,
        (1 << H264_NAL_SLICE) | (1 << H264_NAL_IDR_SLICE) | (1 << H264_NAL_AUXILIARY_SLICE),
    )?;

    let idr_pic_flag =
        if hdr.nal_unit_header.nal_unit_type == H264_NAL_AUXILIARY_SLICE as u8 {
            if *last_slice_nal_unit_type == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            *last_slice_nal_unit_type == H264_NAL_IDR_SLICE
        } else {
            hdr.nal_unit_header.nal_unit_type == H264_NAL_IDR_SLICE as u8
        };

    hdr.first_mb_in_slice = r.ue(0, H264_MAX_MB_PIC_SIZE - 1)?;
    hdr.slice_type = r.ue(0, 9)? as u8;

    let slice_type_i = hdr.slice_type % 5 == 2;
    let slice_type_p = hdr.slice_type % 5 == 0;
    let slice_type_b = hdr.slice_type % 5 == 1;
    let slice_type_si = hdr.slice_type % 5 == 4;
    let slice_type_sp = hdr.slice_type % 5 == 3;

    if idr_pic_flag && !(slice_type_i || slice_type_si) {
        return Err(AVERROR_INVALIDDATA);
    }

    hdr.pic_parameter_set_id = r.ue(0, 255)? as u8;

    let Some(pps) = pps_list
        .get(hdr.pic_parameter_set_id as usize)
        .and_then(Option::as_ref)
    else {
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(sps) = sps_list
        .get(pps.seq_parameter_set_id as usize)
        .and_then(Option::as_ref)
    else {
        return Err(AVERROR_INVALIDDATA);
    };
    hdr.active_sps_id = pps.seq_parameter_set_id;

    if sps.separate_colour_plane_flag != 0 {
        hdr.colour_plane_id = r.u(2, 0, 2)? as u8;
    }

    hdr.frame_num = r.ub(i32::from(sps.log2_max_frame_num_minus4) + 4)? as u16;

    if sps.frame_mbs_only_flag == 0 {
        hdr.field_pic_flag = r.flag()?;
        if hdr.field_pic_flag != 0 {
            hdr.bottom_field_flag = r.flag()?;
        } else {
            hdr.bottom_field_flag = 0; // infer(bottom_field_flag, 0)
        }
    } else {
        hdr.field_pic_flag = 0; // infer(field_pic_flag, 0)
        hdr.bottom_field_flag = 0; // infer(bottom_field_flag, 0)
    }

    if idr_pic_flag {
        hdr.idr_pic_id = r.ue(0, 65535)? as u16;
    }

    if sps.pic_order_cnt_type == 0 {
        hdr.pic_order_cnt_lsb =
            r.ub(i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4)? as u16;
        if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
            hdr.delta_pic_order_cnt_bottom = r.se(i32::MIN + 1, i32::MAX)?;
        }
    } else if sps.pic_order_cnt_type == 1 {
        if sps.delta_pic_order_always_zero_flag == 0 {
            hdr.delta_pic_order_cnt[0] = r.se(i32::MIN + 1, i32::MAX)?;
            if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
                hdr.delta_pic_order_cnt[1] = r.se(i32::MIN + 1, i32::MAX)?;
            } else {
                hdr.delta_pic_order_cnt[1] = 0; // infer
            }
        } else {
            hdr.delta_pic_order_cnt = [0; 2]; // infer
        }
    }

    if pps.redundant_pic_cnt_present_flag != 0 {
        hdr.redundant_pic_cnt = r.ue(0, 127)? as u8;
    } else {
        hdr.redundant_pic_cnt = 0; // infer
    }

    if hdr.nal_unit_header.nal_unit_type != H264_NAL_AUXILIARY_SLICE as u8
        && hdr.redundant_pic_cnt == 0
    {
        *last_slice_nal_unit_type = u32::from(hdr.nal_unit_header.nal_unit_type);
    }

    if slice_type_b {
        hdr.direct_spatial_mv_pred_flag = r.flag()?;
    }

    if slice_type_p || slice_type_sp || slice_type_b {
        hdr.num_ref_idx_active_override_flag = r.flag()?;
        if hdr.num_ref_idx_active_override_flag != 0 {
            hdr.num_ref_idx_l0_active_minus1 = r.ue(0, 31)? as u8;
            if slice_type_b {
                hdr.num_ref_idx_l1_active_minus1 = r.ue(0, 31)? as u8;
            }
        } else {
            hdr.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
            hdr.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
        }
    }

    read_ref_pic_list_modification(r, &mut hdr, sps)?;

    if (pps.weighted_pred_flag != 0 && (slice_type_p || slice_type_sp))
        || (pps.weighted_bipred_idc == 1 && slice_type_b)
    {
        read_pred_weight_table(r, &mut hdr, sps)?;
    }

    if hdr.nal_unit_header.nal_ref_idc != 0 {
        read_dec_ref_pic_marking(r, &mut hdr, sps, idr_pic_flag)?;
    }

    if pps.entropy_coding_mode_flag != 0 && !slice_type_i && !slice_type_si {
        hdr.cabac_init_idc = r.ue(0, 2)? as u8;
    }

    hdr.slice_qp_delta = r.se(
        -51 - 6 * i32::from(sps.bit_depth_luma_minus8),
        51 + 6 * i32::from(sps.bit_depth_luma_minus8),
    )? as i8;
    if slice_type_sp || slice_type_si {
        if slice_type_sp {
            hdr.sp_for_switch_flag = r.flag()?;
        }
        hdr.slice_qs_delta = r.se(-51, 51)? as i8;
    }

    if pps.deblocking_filter_control_present_flag != 0 {
        hdr.disable_deblocking_filter_idc = r.ue(0, 2)? as u8;
        if hdr.disable_deblocking_filter_idc != 1 {
            hdr.slice_alpha_c0_offset_div2 = r.se(-6, 6)? as i8;
            hdr.slice_beta_offset_div2 = r.se(-6, 6)? as i8;
        }
    }

    if pps.num_slice_groups_minus1 > 0
        && pps.slice_group_map_type >= 3
        && pps.slice_group_map_type <= 5
    {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);
        let max = (pic_size + u32::from(pps.slice_group_change_rate_minus1))
            / (u32::from(pps.slice_group_change_rate_minus1) + 1);
        let bits = crate::av_ceil_log2((max + 1) as i32);
        hdr.slice_group_change_cycle = r.u(bits, 0, max)? as u16;
    }

    if pps.entropy_coding_mode_flag != 0 {
        while r.byte_alignment() != 0 {
            r.fixed(1, 1)?;
        }
    }

    Ok(hdr)
}

/// `slice_header()` write. Like C, it uses the SPS/PPS tables of the writing
/// context and updates `last_slice_nal_unit_type` in place.
pub(crate) fn write_slice_header(
    w: &mut CbsWriter,
    sps_list: &[Option<H264RawSps>],
    pps_list: &[Option<H264RawPps>],
    hdr: &H264RawSliceHeader,
    last_slice_nal_unit_type: &mut u32,
) -> Result<(), i32> {
    write_nal_unit_header(w, &hdr.nal_unit_header)?;

    let idr_pic_flag =
        if hdr.nal_unit_header.nal_unit_type == H264_NAL_AUXILIARY_SLICE as u8 {
            if *last_slice_nal_unit_type == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            *last_slice_nal_unit_type == H264_NAL_IDR_SLICE
        } else {
            hdr.nal_unit_header.nal_unit_type == H264_NAL_IDR_SLICE as u8
        };

    w.ue(hdr.first_mb_in_slice, 0, H264_MAX_MB_PIC_SIZE - 1)?;
    w.ue(u32::from(hdr.slice_type), 0, 9)?;

    let slice_type_i = hdr.slice_type % 5 == 2;
    let slice_type_p = hdr.slice_type % 5 == 0;
    let slice_type_b = hdr.slice_type % 5 == 1;
    let slice_type_si = hdr.slice_type % 5 == 4;
    let slice_type_sp = hdr.slice_type % 5 == 3;

    if idr_pic_flag && !(slice_type_i || slice_type_si) {
        return Err(AVERROR_INVALIDDATA);
    }

    w.ue(u32::from(hdr.pic_parameter_set_id), 0, 255)?;

    let Some(pps) = pps_list
        .get(hdr.pic_parameter_set_id as usize)
        .and_then(Option::as_ref)
    else {
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(sps) = sps_list
        .get(pps.seq_parameter_set_id as usize)
        .and_then(Option::as_ref)
    else {
        return Err(AVERROR_INVALIDDATA);
    };

    if sps.separate_colour_plane_flag != 0 {
        w.u(2, u32::from(hdr.colour_plane_id), 0, 2)?;
    }

    w.ub(i32::from(sps.log2_max_frame_num_minus4) + 4, u32::from(hdr.frame_num))?;

    if sps.frame_mbs_only_flag == 0 {
        w.flag(hdr.field_pic_flag)?;
        if hdr.field_pic_flag != 0 {
            w.flag(hdr.bottom_field_flag)?;
        } else {
            infer(hdr.bottom_field_flag, 0)?;
        }
    } else {
        infer(hdr.field_pic_flag, 0)?;
        infer(hdr.bottom_field_flag, 0)?;
    }

    if idr_pic_flag {
        w.ue(u32::from(hdr.idr_pic_id), 0, 65535)?;
    }

    if sps.pic_order_cnt_type == 0 {
        w.ub(
            i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
            u32::from(hdr.pic_order_cnt_lsb),
        )?;
        if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
            w.se(hdr.delta_pic_order_cnt_bottom, i32::MIN + 1, i32::MAX)?;
        }
    } else if sps.pic_order_cnt_type == 1 {
        if sps.delta_pic_order_always_zero_flag == 0 {
            w.se(hdr.delta_pic_order_cnt[0], i32::MIN + 1, i32::MAX)?;
            if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
                w.se(hdr.delta_pic_order_cnt[1], i32::MIN + 1, i32::MAX)?;
            } else {
                infer(hdr.delta_pic_order_cnt[1], 0)?;
            }
        } else {
            infer(hdr.delta_pic_order_cnt[0], 0)?;
            infer(hdr.delta_pic_order_cnt[1], 0)?;
        }
    }

    if pps.redundant_pic_cnt_present_flag != 0 {
        w.ue(u32::from(hdr.redundant_pic_cnt), 0, 127)?;
    } else {
        infer(hdr.redundant_pic_cnt, 0)?;
    }

    if hdr.nal_unit_header.nal_unit_type != H264_NAL_AUXILIARY_SLICE as u8
        && hdr.redundant_pic_cnt == 0
    {
        *last_slice_nal_unit_type = u32::from(hdr.nal_unit_header.nal_unit_type);
    }

    if slice_type_b {
        w.flag(hdr.direct_spatial_mv_pred_flag)?;
    }

    if slice_type_p || slice_type_sp || slice_type_b {
        w.flag(hdr.num_ref_idx_active_override_flag)?;
        if hdr.num_ref_idx_active_override_flag != 0 {
            w.ue(u32::from(hdr.num_ref_idx_l0_active_minus1), 0, 31)?;
            if slice_type_b {
                w.ue(u32::from(hdr.num_ref_idx_l1_active_minus1), 0, 31)?;
            }
        } else {
            infer(
                hdr.num_ref_idx_l0_active_minus1,
                pps.num_ref_idx_l0_default_active_minus1,
            )?;
            infer(
                hdr.num_ref_idx_l1_active_minus1,
                pps.num_ref_idx_l1_default_active_minus1,
            )?;
        }
    }

    if hdr.nal_unit_header.nal_unit_type == 20 || hdr.nal_unit_header.nal_unit_type == 21 {
        return Err(AVERROR_PATCHWELCOME);
    }
    write_ref_pic_list_modification(w, hdr, sps)?;

    if (pps.weighted_pred_flag != 0 && (slice_type_p || slice_type_sp))
        || (pps.weighted_bipred_idc == 1 && slice_type_b)
    {
        write_pred_weight_table(w, hdr, sps)?;
    }

    if hdr.nal_unit_header.nal_ref_idc != 0 {
        write_dec_ref_pic_marking(w, hdr, sps, idr_pic_flag)?;
    }

    if pps.entropy_coding_mode_flag != 0 && !slice_type_i && !slice_type_si {
        w.ue(u32::from(hdr.cabac_init_idc), 0, 2)?;
    }

    w.se(
        i32::from(hdr.slice_qp_delta),
        -51 - 6 * i32::from(sps.bit_depth_luma_minus8),
        51 + 6 * i32::from(sps.bit_depth_luma_minus8),
    )?;
    if slice_type_sp || slice_type_si {
        if slice_type_sp {
            w.flag(hdr.sp_for_switch_flag)?;
        }
        w.se(i32::from(hdr.slice_qs_delta), -51, 51)?;
    }

    if pps.deblocking_filter_control_present_flag != 0 {
        w.ue(u32::from(hdr.disable_deblocking_filter_idc), 0, 2)?;
        if hdr.disable_deblocking_filter_idc != 1 {
            w.se(i32::from(hdr.slice_alpha_c0_offset_div2), -6, 6)?;
            w.se(i32::from(hdr.slice_beta_offset_div2), -6, 6)?;
        } else {
            infer(hdr.slice_alpha_c0_offset_div2, 0)?;
            infer(hdr.slice_beta_offset_div2, 0)?;
        }
    } else {
        infer(hdr.disable_deblocking_filter_idc, 0)?;
        infer(hdr.slice_alpha_c0_offset_div2, 0)?;
        infer(hdr.slice_beta_offset_div2, 0)?;
    }

    if pps.num_slice_groups_minus1 > 0
        && pps.slice_group_map_type >= 3
        && pps.slice_group_map_type <= 5
    {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);
        let max = (pic_size + u32::from(pps.slice_group_change_rate_minus1))
            / (u32::from(pps.slice_group_change_rate_minus1) + 1);
        let bits = crate::av_ceil_log2((max + 1) as i32);
        w.u(bits, u32::from(hdr.slice_group_change_cycle), 0, max)?;
    }

    if pps.entropy_coding_mode_flag != 0 {
        while w.put_bits_count() % 8 != 0 {
            w.fixed(1, 1)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// SEI
// ---------------------------------------------------------------------------

/// `H264RawSEIDisplayOrientation` (H.264 specific display orientation SEI,
/// payload type 47).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct H264RawSeiDisplayOrientation {
    pub display_orientation_cancel_flag: u8,
    pub hor_flip: u8,
    pub ver_flip: u8,
    pub anticlockwise_rotation: u16,
    pub display_orientation_repetition_period: u16,
    pub display_orientation_extension_flag: u8,
}

/// Payload of one SEI message.
#[derive(Clone, Debug)]
pub(crate) enum SeiPayload {
    /// Any SEI type this port does not decompose: payload bytes verbatim.
    Raw(Vec<u8>),
    DisplayOrientation(H264RawSeiDisplayOrientation),
    UserDataUnregistered {
        uuid: [u8; 16],
        data: Vec<u8>,
    },
}

/// `SEIRawMessage`.
#[derive(Clone, Debug)]
pub(crate) struct SeiMessage {
    pub payload_type: u32,
    pub payload_size: u32,
    pub payload: SeiPayload,
    pub extension_bit_length: usize,
    pub extension_data: Vec<u8>,
}

/// `H264RawSEI`.
#[derive(Clone, Debug, Default)]
pub(crate) struct H264RawSei {
    pub nal_unit_header: H264RawNalUnitHeader,
    pub messages: Vec<SeiMessage>,
}

fn read_display_orientation(
    r: &mut CbsReader,
    d: &mut H264RawSeiDisplayOrientation,
) -> Result<(), i32> {
    d.display_orientation_cancel_flag = r.flag()?;
    if d.display_orientation_cancel_flag == 0 {
        d.hor_flip = r.flag()?;
        d.ver_flip = r.flag()?;
        d.anticlockwise_rotation = r.ub(16)? as u16;
        d.display_orientation_repetition_period = r.ue(0, 16384)? as u16;
        d.display_orientation_extension_flag = r.flag()?;
    }
    Ok(())
}

fn write_display_orientation(
    w: &mut CbsWriter,
    d: &H264RawSeiDisplayOrientation,
) -> Result<(), i32> {
    w.flag(d.display_orientation_cancel_flag)?;
    if d.display_orientation_cancel_flag == 0 {
        w.flag(d.hor_flip)?;
        w.flag(d.ver_flip)?;
        w.ub(16, d.anticlockwise_rotation as u32)?;
        w.ue(d.display_orientation_repetition_period as u32, 0, 16384)?;
        w.flag(d.display_orientation_extension_flag)?;
    }
    Ok(())
}

fn write_user_data_unregistered(
    w: &mut CbsWriter,
    uuid: &[u8; 16],
    data: &[u8],
) -> Result<(), i32> {
    for b in uuid {
        w.u(8, u32::from(*b), 0, 0xff)?;
    }
    for b in data {
        w.u(8, u32::from(*b), 0, 0xff)?;
    }
    Ok(())
}

/// `FUNC(message)` read: body of one SEI message plus its trailing/extension
/// bits.
fn read_sei_message_body(r: &mut CbsReader, msg: &mut SeiMessage) -> Result<(), i32> {
    match msg.payload_type {
        SEI_TYPE_DISPLAY_ORIENTATION => {
            let mut d = H264RawSeiDisplayOrientation::default();
            read_display_orientation(r, &mut d)?;
            msg.payload = SeiPayload::DisplayOrientation(d);
        }
        SEI_TYPE_USER_DATA_UNREGISTERED => {
            if msg.payload_size < 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut uuid = [0u8; 16];
            for b in &mut uuid {
                *b = r.u(8, 0, 0xff)? as u8;
            }
            let mut data = Vec::new();
            for _ in 16..msg.payload_size {
                data.push(r.u(8, 0, 0xff)? as u8);
            }
            msg.payload = SeiPayload::UserDataUnregistered { uuid, data };
        }
        _ => {
            let mut data = Vec::with_capacity(msg.payload_size as usize);
            for _ in 0..msg.payload_size {
                data.push(r.u(8, 0, 0xff)? as u8);
            }
            msg.payload = SeiPayload::Raw(data);
            return Ok(());
        }
    }

    // Trailing bits / payload extension handling of cbs_sei_syntax_template.
    let bits_written = r.position();
    if r.byte_alignment() != 0
        || msg.extension_bit_length > 0
        || (bits_written as i64) < 8 * i64::from(msg.payload_size)
    {
        let bits_left = 8 * i64::from(msg.payload_size) - i64::from(bits_written);
        if bits_left < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tmp = *r;
        if bits_left > 8 {
            tmp.skip_bits_long((bits_left - 8) as i32);
        }
        let trailing_bits = tmp.get_bits(bits_left.min(8) as i32);
        if trailing_bits == 0 {
            // The trailing bits must contain a bit_equal_to_one.
            return Err(AVERROR_INVALIDDATA);
        }
        let trailing_zero_bits = trailing_bits.trailing_zeros();
        msg.extension_bit_length = (bits_left - 1 - i64::from(trailing_zero_bits)) as usize;

        if msg.extension_bit_length > 0 {
            let mut left = msg.extension_bit_length;
            while left > 0 {
                let length = left.min(8) as i32;
                msg.extension_data
                    .push(r.u(length, 0, max_uint_bits(length))? as u8);
                left -= length as usize;
            }
        }

        r.fixed(1, 1)?; // bit_equal_to_one
        while r.byte_alignment() != 0 {
            r.fixed(1, 0)?; // bit_equal_to_zero
        }
    }
    Ok(())
}

/// Write the body of a typed SEI message and its trailing bits.  The message
/// is written twice exactly like C: the first pass determines `payload_size`,
/// the second pass produces the final bits.
fn write_sei_typed_message(w: &mut CbsWriter, msg: &mut SeiMessage) -> Result<(), i32> {
    let start = w.put_bits_count();

    // Pass 1: probe (discarded) to update payload_size.
    {
        let mut probe = w.clone();
        write_sei_typed_body(&mut probe, msg)?;
        let bits_written = probe.put_bits_count() - start;
        if probe.put_bits_count() % 8 != 0
            || msg.extension_bit_length > 0
            || bits_written < 8 * msg.payload_size as i32
        {
            write_sei_extension(&mut probe, msg)?;
        }
        msg.payload_size = ((probe.put_bits_count() - start) / 8) as u32;
    }

    // Type and size bytes with the updated size.
    write_sei_message_type_size(w, msg)?;

    // Pass 2.
    let start = w.put_bits_count();
    write_sei_typed_body(w, msg)?;
    let bits_written = w.put_bits_count() - start;
    if w.put_bits_count() % 8 != 0
        || msg.extension_bit_length > 0
        || bits_written < 8 * msg.payload_size as i32
    {
        write_sei_extension(w, msg)?;
    }
    msg.payload_size = ((w.put_bits_count() - start) / 8) as u32;
    Ok(())
}

fn write_sei_typed_body(w: &mut CbsWriter, msg: &SeiMessage) -> Result<(), i32> {
    match &msg.payload {
        SeiPayload::DisplayOrientation(d) => write_display_orientation(w, d),
        SeiPayload::UserDataUnregistered { uuid, data } => {
            write_user_data_unregistered(w, uuid, data)
        }
        SeiPayload::Raw(data) => {
            for b in data {
                w.u(8, *b as u32, 0, 0xff)?;
            }
            Ok(())
        }
    }
}

fn write_sei_extension(w: &mut CbsWriter, msg: &SeiMessage) -> Result<(), i32> {
    let mut left = msg.extension_bit_length;
    let mut i = 0usize;
    while left > 0 {
        let length = left.min(8) as i32;
        let value = if i < msg.extension_data.len() {
            msg.extension_data[i] as u32
        } else {
            0
        };
        w.u(length, value, 0, max_uint_bits(length))?;
        left -= length as usize;
        i += 1;
    }
    w.fixed(1, 1)?; // bit_equal_to_one
    while w.put_bits_count() % 8 != 0 {
        w.fixed(1, 0)?; // bit_equal_to_zero
    }
    Ok(())
}

fn write_sei_message_type_size(w: &mut CbsWriter, msg: &SeiMessage) -> Result<(), i32> {
    let mut tmp = msg.payload_type;
    while tmp >= 255 {
        w.fixed(8, 0xff)?;
        tmp -= 255;
    }
    w.u(8, tmp, 0, 254)?;

    let mut tmp = msg.payload_size;
    while tmp >= 255 {
        w.fixed(8, 0xff)?;
        tmp -= 255;
    }
    w.u(8, tmp, 0, 254)?;
    Ok(())
}

fn read_sei_message_list(
    r: &mut CbsReader,
    messages: &mut Vec<SeiMessage>,
    sei_count: &mut u32,
) -> Result<(), i32> {
    loop {
        let mut payload_type: u32 = 0;
        while r.show_byte() == 0xff {
            r.fixed(8, 0xff)?;
            payload_type += 255;
        }
        payload_type += r.u(8, 0, 254)?;

        let mut payload_size: u32 = 0;
        while r.show_byte() == 0xff {
            r.fixed(8, 0xff)?;
            payload_size += 255;
        }
        payload_size += r.u(8, 0, 254)?;

        // There must be space remaining for both the payload and the
        // trailing bits on the SEI NAL unit.
        if i64::from(payload_size) + 1 > i64::from(r.bits_left() / 8) {
            return Err(AVERROR_INVALIDDATA);
        }

        if *sei_count >= MAX_FRAGMENT_SEI_MESSAGES {
            return Err(AVERROR_PATCHWELCOME);
        }
        *sei_count += 1;

        // Payload sub-reader (payload starts byte-aligned).
        debug_assert_eq!(r.byte_alignment(), 0);
        let start = (r.position() / 8) as usize;
        let end = start + payload_size as usize;
        let payload_bytes = &r.gb.buffer()[start..end];
        let mut payload_reader = CbsReader::new(payload_bytes);

        let mut msg = SeiMessage {
            payload_type,
            payload_size,
            payload: SeiPayload::Raw(Vec::new()),
            extension_bit_length: 0,
            extension_data: Vec::new(),
        };
        read_sei_message_body(&mut payload_reader, &mut msg)?;
        messages.push(msg);

        r.skip_bits_long((8 * payload_size) as i32);

        if !r.more_rbsp_data() {
            break;
        }
    }
    Ok(())
}

fn write_sei_message_list(w: &mut CbsWriter, messages: &mut [SeiMessage]) -> Result<(), i32> {
    for msg in messages.iter_mut() {
        match msg.payload {
            SeiPayload::Raw(_) => {
                write_sei_message_type_size(w, msg)?;
                if let SeiPayload::Raw(data) = &msg.payload {
                    for b in data {
                        w.u(8, *b as u32, 0, 0xff)?;
                    }
                }
            }
            _ => {
                write_sei_typed_message(w, msg)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn read_sei(r: &mut CbsReader, sei_count: &mut u32) -> Result<H264RawSei, i32> {
    let mut sei = H264RawSei::default();
    read_nal_unit_header(r, &mut sei.nal_unit_header, 1 << H264_NAL_SEI)?;
    read_sei_message_list(r, &mut sei.messages, sei_count)?;
    read_rbsp_trailing_bits(r)?;
    Ok(sei)
}

pub(crate) fn write_sei(w: &mut CbsWriter, sei: &mut H264RawSei) -> Result<(), i32> {
    write_nal_unit_header(w, &sei.nal_unit_header)?;
    write_sei_message_list(w, &mut sei.messages)?;
    write_rbsp_trailing_bits(w)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// AUD / filler
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H264RawAud {
    pub nal_unit_header: H264RawNalUnitHeader,
    pub primary_pic_type: u8,
}

pub(crate) fn read_aud(r: &mut CbsReader) -> Result<H264RawAud, i32> {
    let mut aud = H264RawAud::default();
    read_nal_unit_header(r, &mut aud.nal_unit_header, 1 << H264_NAL_AUD)?;
    aud.primary_pic_type = r.ub(3)? as u8;
    read_rbsp_trailing_bits(r)?;
    Ok(aud)
}

pub(crate) fn write_aud(w: &mut CbsWriter, aud: &H264RawAud) -> Result<(), i32> {
    write_nal_unit_header(w, &aud.nal_unit_header)?;
    w.ub(3, aud.primary_pic_type as u32)?;
    write_rbsp_trailing_bits(w)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H264RawFiller {
    pub nal_unit_header: H264RawNalUnitHeader,
    pub filler_size: u32,
}

pub(crate) fn read_filler(r: &mut CbsReader) -> Result<H264RawFiller, i32> {
    let mut filler = H264RawFiller::default();
    read_nal_unit_header(r, &mut filler.nal_unit_header, 1 << H264_NAL_FILLER_DATA)?;
    while r.show_byte() == 0xff {
        r.fixed(8, 0xff)?;
        filler.filler_size += 1;
    }
    read_rbsp_trailing_bits(r)?;
    Ok(filler)
}

pub(crate) fn write_filler(w: &mut CbsWriter, filler: &H264RawFiller) -> Result<(), i32> {
    write_nal_unit_header(w, &filler.nal_unit_header)?;
    for _ in 0..filler.filler_size {
        w.fixed(8, 0xff)?;
    }
    write_rbsp_trailing_bits(w)
}

// ---------------------------------------------------------------------------
// Fragment / unit pipeline
// ---------------------------------------------------------------------------

/// Parsed content of one NAL unit.
#[derive(Clone, Debug)]
pub(crate) enum UnitContent {
    /// Not decomposed (PPS, SPS extension, slices, end of sequence/stream,
    /// unknown types): the RBSP data is carried verbatim.
    Raw,
    Sps(Box<H264RawSps>),
    Sei(Box<H264RawSei>),
    Aud(H264RawAud),
    Filler(H264RawFiller),
    /// Slice: only `slice_type` was parsed (enough for AUD insertion).
    Slice {
        slice_type: u8,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct CbsUnit {
    pub type_: u32,
    pub data: Vec<u8>,
    pub content: UnitContent,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct H264Fragment {
    pub units: Vec<CbsUnit>,
}

/// H.264 CBS context state shared between fragments: NAL length size for
/// MP4-style input, the `mp4` flag and the SEI message counter.
#[derive(Clone, Debug, Default)]
pub(crate) struct H264Cbs {
    pub mp4: bool,
    pub nal_length_size: usize,
    pub sei_count: u32,
}

/// `first_mb_in_slice` and `slice_type` of a slice NAL (RBSP, header byte
/// included), with the C range checks.
fn parse_slice_type(data: &[u8]) -> Result<u8, i32> {
    if data.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut r = CbsReader::new(&data[1..]);
    let _first_mb_in_slice = r.ue(0, H264_MAX_MB_PIC_SIZE - 1)?;
    let slice_type = r.ue(0, 9)?;
    Ok(slice_type as u8)
}

impl H264Cbs {
    /// `cbs_h264_split_fragment` + `cbs_read_fragment_content` for extradata
    /// (`header = 1`).
    pub(crate) fn read_extradata(&mut self, data: &[u8]) -> Result<H264Fragment, i32> {
        self.sei_count = 0;
        if data.is_empty() {
            return Ok(H264Fragment::default());
        }
        let units = if data[0] != 0 {
            // AVCC header.
            self.mp4 = true;
            let mut nls = 0usize;
            let units = split_avcc_extradata(data, &mut nls)?;
            self.nal_length_size = nls;
            units
        } else {
            // Annex B.
            h2645_packet_split(data, self.nal_length_size, self.mp4)?
        };
        self.decompose(units)
    }

    /// `cbs_h264_split_fragment` + `cbs_read_fragment_content` for a packet.
    pub(crate) fn read_packet(&mut self, data: &[u8]) -> Result<H264Fragment, i32> {
        self.sei_count = 0;
        let units = h2645_packet_split(data, self.nal_length_size, self.mp4)?;
        self.decompose(units)
    }

    fn decompose(&mut self, nals: Vec<NalUnit>) -> Result<H264Fragment, i32> {
        let mut units = Vec::with_capacity(nals.len());
        for nal in nals {
            let mut unit = CbsUnit {
                type_: nal.type_,
                data: nal.data,
                content: UnitContent::Raw,
            };
            match unit.type_ {
                H264_NAL_SPS => {
                    let mut r = CbsReader::new(&unit.data);
                    unit.content = UnitContent::Sps(Box::new(read_sps(&mut r)?));
                }
                H264_NAL_SEI => {
                    let mut r = CbsReader::new(&unit.data);
                    unit.content =
                        UnitContent::Sei(Box::new(read_sei(&mut r, &mut self.sei_count)?));
                }
                H264_NAL_AUD => {
                    let mut r = CbsReader::new(&unit.data);
                    unit.content = UnitContent::Aud(read_aud(&mut r)?);
                }
                H264_NAL_FILLER_DATA => {
                    let mut r = CbsReader::new(&unit.data);
                    unit.content = UnitContent::Filler(read_filler(&mut r)?);
                }
                H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_AUXILIARY_SLICE => {
                    let slice_type = parse_slice_type(&unit.data)?;
                    unit.content = UnitContent::Slice { slice_type };
                }
                _ => {}
            }
            units.push(unit);
        }
        Ok(H264Fragment { units })
    }

    /// `ff_cbs_write_fragment_data` + `ff_h2645_assemble_fragment`.
    pub(crate) fn write_fragment(&mut self, frag: &mut H264Fragment) -> Result<Vec<u8>, i32> {
        let mut nals = Vec::with_capacity(frag.units.len());
        for unit in &mut frag.units {
            let data = match &mut unit.content {
                UnitContent::Raw => unit.data.clone(),
                UnitContent::Sps(sps) => {
                    let mut w = CbsWriter::new();
                    write_sps(&mut w, sps)?;
                    w.into_bytes()
                }
                UnitContent::Sei(sei) => {
                    let mut w = CbsWriter::new();
                    write_sei(&mut w, sei)?;
                    w.into_bytes()
                }
                UnitContent::Aud(aud) => {
                    let mut w = CbsWriter::new();
                    write_aud(&mut w, aud)?;
                    w.into_bytes()
                }
                UnitContent::Filler(filler) => {
                    let mut w = CbsWriter::new();
                    write_filler(&mut w, filler)?;
                    w.into_bytes()
                }
                UnitContent::Slice { .. } => unit.data.clone(),
            };
            let ref_idc = data.first().map_or(0, |b| (b >> 5) & 3);
            nals.push(NalUnit {
                type_: unit.type_,
                ref_idc,
                data,
            });
        }
        Ok(h2645_assemble_fragment(&nals))
    }
}

// `averror` is used by the metadata module through this module's error
// conventions; keep the import referenced here for the EINVAL helpers.
pub(crate) fn einval() -> i32 {
    averror(22)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue_roundtrip() {
        for value in [0u32, 1, 2, 3, 7, 8, 100, 1000, 65535] {
            let mut w = CbsWriter::new();
            w.ue(value, 0, u32::MAX - 1).unwrap();
            let bytes = w.into_bytes();
            let mut r = CbsReader::new(&bytes);
            assert_eq!(r.ue(0, u32::MAX - 1).unwrap(), value);
        }
    }

    #[test]
    fn se_roundtrip() {
        for value in [0i32, 1, -1, 2, -2, 127, -128, 32767, -32768] {
            let mut w = CbsWriter::new();
            w.se(value, i32::MIN + 1, i32::MAX).unwrap();
            let bytes = w.into_bytes();
            let mut r = CbsReader::new(&bytes);
            assert_eq!(r.se(i32::MIN + 1, i32::MAX).unwrap(), value);
        }
    }
}
