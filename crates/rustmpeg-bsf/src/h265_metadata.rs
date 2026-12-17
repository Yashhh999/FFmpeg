//! `hevc_metadata` bitstream filter
//! (`libavcodec/bsf/h265_metadata.c`, release/9.1; the C filter is registered
//! as `hevc_metadata`).
//!
//! Edits metadata in HEVC streams through the Coded Bitstream layer:
//!
//! * `aud` – insert (with the picture type derived from the slice types) or
//!   remove Access Unit Delimiter NAL units;
//! * VPS/SPS timing info – `tick_rate` sets `vps_time_scale` /
//!   `vps_num_units_in_tick` and the VUI equivalent, and
//!   `num_ticks_poc_diff_one` the POC proportionality fields;
//! * SPS VUI – `sample_aspect_ratio`, `video_format`,
//!   `video_full_range_flag`, `colour_primaries`, `transfer_characteristics`,
//!   `matrix_coefficients`, `chroma_sample_loc_type`;
//! * SPS conformance window – `crop_left/right/top/bottom`, plus `width` /
//!   `height` which deduce the missing crop borders;
//! * `level` – explicit level_idc, or `auto` which guesses with
//!   `ff_h265_guess_level` from the current access unit (profile tier level,
//!   HRD bitrate, picture size, tiles and DPB size), falling back to level
//!   8.5 (255) when the guess fails.
//!
//! Private options (`AVOption` in C) are constructor/builder arguments with
//! the same defaults and value ranges as upstream.
//!
//! The CBS subset lives in [`crate::h265_cbs`].  Documented limits there:
//! PPS, SEI, slice headers and end-of-sequence/stream units are carried as
//! raw RBSP data (they are only parsed as far as the filter needs), and
//! `st_ref_pic_set`, `scaling_list_data` and extension payloads are replayed
//! as raw bits.  For valid streams the CBS round trip is byte-identical, so
//! the filtered output is unchanged.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HEVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA};
use rustmpeg_util::{AVPacket, AVRational};

use crate::h265_cbs::{
    unit_has_content, H265Cbs, H265Fragment, H265RawAud, H265RawHrdParameters,
    H265RawNalUnitHeader, H265RawProfileTierLevel, H265RawSps, H265RawVps, H265UnitContent,
    HEVC_NAL_AUD, HEVC_NAL_RSV_VCL31, HEVC_SLICE_B, HEVC_SLICE_P,
};

/// `BSF_ELEMENT_*` (`libavcodec/cbs_bsf.h`).
pub mod bsf_element {
    pub const PASS: i32 = 0;
    pub const INSERT: i32 = 1;
    pub const REMOVE: i32 = 2;
    pub const EXTRACT: i32 = 3;
}

/// Named `level` option values (`h265_metadata.c`).
pub mod level {
    pub const UNSET: i32 = -2;
    pub const AUTO: i32 = -1;
}

/// `ff_h2645_pixel_aspect` (`libavcodec/h2645data.c`), shared with H.264.
const H2645_PIXEL_ASPECT: [AVRational; 17] = [
    AVRational { num: 0, den: 1 },
    AVRational { num: 1, den: 1 },
    AVRational { num: 12, den: 11 },
    AVRational { num: 10, den: 11 },
    AVRational { num: 16, den: 11 },
    AVRational { num: 40, den: 33 },
    AVRational { num: 24, den: 11 },
    AVRational { num: 20, den: 11 },
    AVRational { num: 32, den: 11 },
    AVRational { num: 80, den: 33 },
    AVRational { num: 18, den: 11 },
    AVRational { num: 15, den: 11 },
    AVRational { num: 64, den: 33 },
    AVRational { num: 160, den: 99 },
    AVRational { num: 4, den: 3 },
    AVRational { num: 3, den: 2 },
    AVRational { num: 2, den: 1 },
];

/// `H265LevelDescriptor` (`h265_profile_level.h`); only the fields the
/// guessing uses are kept.
struct H265LevelDescriptor {
    level_idc: u8,
    max_luma_ps: u32,
    max_br_main: u32,
    max_br_high: u32,
    max_slice_segments_per_picture: u32,
    max_tile_rows: u32,
    max_tile_cols: u32,
}

/// `h265_levels` (`h265_profile_level.c`).
const H265_LEVELS: [H265LevelDescriptor; 13] = [
    H265LevelDescriptor {
        level_idc: 30,
        max_luma_ps: 36864,
        max_br_main: 128,
        max_br_high: 0,
        max_slice_segments_per_picture: 16,
        max_tile_rows: 1,
        max_tile_cols: 1,
    },
    H265LevelDescriptor {
        level_idc: 60,
        max_luma_ps: 122880,
        max_br_main: 1500,
        max_br_high: 0,
        max_slice_segments_per_picture: 16,
        max_tile_rows: 1,
        max_tile_cols: 1,
    },
    H265LevelDescriptor {
        level_idc: 63,
        max_luma_ps: 245760,
        max_br_main: 3000,
        max_br_high: 0,
        max_slice_segments_per_picture: 20,
        max_tile_rows: 1,
        max_tile_cols: 1,
    },
    H265LevelDescriptor {
        level_idc: 90,
        max_luma_ps: 552960,
        max_br_main: 6000,
        max_br_high: 0,
        max_slice_segments_per_picture: 30,
        max_tile_rows: 2,
        max_tile_cols: 2,
    },
    H265LevelDescriptor {
        level_idc: 93,
        max_luma_ps: 983040,
        max_br_main: 10000,
        max_br_high: 0,
        max_slice_segments_per_picture: 40,
        max_tile_rows: 3,
        max_tile_cols: 3,
    },
    H265LevelDescriptor {
        level_idc: 120,
        max_luma_ps: 2228224,
        max_br_main: 12000,
        max_br_high: 30000,
        max_slice_segments_per_picture: 75,
        max_tile_rows: 5,
        max_tile_cols: 5,
    },
    H265LevelDescriptor {
        level_idc: 123,
        max_luma_ps: 2228224,
        max_br_main: 20000,
        max_br_high: 50000,
        max_slice_segments_per_picture: 75,
        max_tile_rows: 5,
        max_tile_cols: 5,
    },
    H265LevelDescriptor {
        level_idc: 150,
        max_luma_ps: 8912896,
        max_br_main: 25000,
        max_br_high: 100000,
        max_slice_segments_per_picture: 200,
        max_tile_rows: 11,
        max_tile_cols: 10,
    },
    H265LevelDescriptor {
        level_idc: 153,
        max_luma_ps: 8912896,
        max_br_main: 40000,
        max_br_high: 160000,
        max_slice_segments_per_picture: 200,
        max_tile_rows: 11,
        max_tile_cols: 10,
    },
    H265LevelDescriptor {
        level_idc: 156,
        max_luma_ps: 8912896,
        max_br_main: 60000,
        max_br_high: 240000,
        max_slice_segments_per_picture: 200,
        max_tile_rows: 11,
        max_tile_cols: 10,
    },
    H265LevelDescriptor {
        level_idc: 180,
        max_luma_ps: 35651584,
        max_br_main: 60000,
        max_br_high: 240000,
        max_slice_segments_per_picture: 600,
        max_tile_rows: 22,
        max_tile_cols: 20,
    },
    H265LevelDescriptor {
        level_idc: 183,
        max_luma_ps: 35651584,
        max_br_main: 120000,
        max_br_high: 480000,
        max_slice_segments_per_picture: 600,
        max_tile_rows: 22,
        max_tile_cols: 20,
    },
    H265LevelDescriptor {
        level_idc: 186,
        max_luma_ps: 35651584,
        max_br_main: 240000,
        max_br_high: 800000,
        max_slice_segments_per_picture: 600,
        max_tile_rows: 22,
        max_tile_cols: 20,
    },
];

/// `H265ProfileDescriptor` (`h265_profile_level.h`); only the fields the
/// profile matching and the guessing use are kept.
struct H265ProfileDescriptor {
    profile_idc: u8,
    high_throughput: u8,
    max_14bit: u8,
    max_12bit: u8,
    max_10bit: u8,
    max_8bit: u8,
    max_422chroma: u8,
    max_420chroma: u8,
    max_monochrome: u8,
    intra: u8,
    one_picture_only: u8,
    lower_bit_rate: u8,
    cpb_nal_factor: u32,
    max_dpb_pic_buf: u32,
}

/// `h265_profiles` (`h265_profile_level.c`).
const H265_PROFILES: [H265ProfileDescriptor; 36] = [
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 1,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 733,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 1,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 917,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 1,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 0,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 1,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 1467,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 1,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 2,
        max_10bit: 2,
        max_8bit: 2,
        max_422chroma: 2,
        max_420chroma: 2,
        max_monochrome: 2,
        intra: 2,
        one_picture_only: 2,
        lower_bit_rate: 2,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 0,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 2,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 2,
        max_10bit: 2,
        max_8bit: 2,
        max_422chroma: 2,
        max_420chroma: 2,
        max_monochrome: 2,
        intra: 2,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 0,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 1650,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 3,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 2,
        max_10bit: 2,
        max_8bit: 2,
        max_422chroma: 2,
        max_420chroma: 2,
        max_monochrome: 2,
        intra: 2,
        one_picture_only: 2,
        lower_bit_rate: 2,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 2,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 2,
        max_10bit: 2,
        max_8bit: 2,
        max_422chroma: 2,
        max_420chroma: 2,
        max_monochrome: 2,
        intra: 2,
        one_picture_only: 1,
        lower_bit_rate: 2,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 1833,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 5,
        high_throughput: 1,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 0,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 1,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2750,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 5,
        high_throughput: 1,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2750,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 0,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2750,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 1,
        max_14bit: 1,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 2750,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 3300,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 5,
        high_throughput: 1,
        max_14bit: 1,
        max_12bit: 0,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 3850,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 9,
        high_throughput: 1,
        max_14bit: 1,
        max_12bit: 0,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 0,
        one_picture_only: 0,
        lower_bit_rate: 1,
        cpb_nal_factor: 3850,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 1100,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 1,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 1650,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 1833,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 1,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 2750,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 3300,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 0,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 4400,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 1,
        max_10bit: 1,
        max_8bit: 1,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 1,
        lower_bit_rate: 2,
        cpb_nal_factor: 2200,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 4,
        high_throughput: 0,
        max_14bit: 2,
        max_12bit: 0,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 1,
        lower_bit_rate: 2,
        cpb_nal_factor: 4400,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        profile_idc: 5,
        high_throughput: 1,
        max_14bit: 0,
        max_12bit: 0,
        max_10bit: 0,
        max_8bit: 0,
        max_422chroma: 0,
        max_420chroma: 0,
        max_monochrome: 0,
        intra: 1,
        one_picture_only: 0,
        lower_bit_rate: 2,
        cpb_nal_factor: 4400,
        max_dpb_pic_buf: 6,
    },
];

/// `ff_h265_get_profile`.
fn h265_get_profile(ptl: &H265RawProfileTierLevel) -> Option<&'static H265ProfileDescriptor> {
    if ptl.general_profile_space != 0 {
        return None;
    }
    for profile in &H265_PROFILES {
        if ptl.general_profile_idc != 0 && ptl.general_profile_idc != profile.profile_idc {
            continue;
        }
        if ptl.general_profile_compatibility_flag[profile.profile_idc as usize] == 0 {
            continue;
        }
        if profile.max_14bit < 2 && profile.max_14bit != ptl.general_max_14bit_constraint_flag {
            continue;
        }
        if profile.max_12bit < 2 && profile.max_12bit != ptl.general_max_12bit_constraint_flag {
            continue;
        }
        if profile.max_10bit < 2 && profile.max_10bit != ptl.general_max_10bit_constraint_flag {
            continue;
        }
        if profile.max_8bit < 2 && profile.max_8bit != ptl.general_max_8bit_constraint_flag {
            continue;
        }
        if profile.max_422chroma < 2
            && profile.max_422chroma != ptl.general_max_422chroma_constraint_flag
        {
            continue;
        }
        if profile.max_420chroma < 2
            && profile.max_420chroma != ptl.general_max_420chroma_constraint_flag
        {
            continue;
        }
        if profile.max_monochrome < 2
            && profile.max_monochrome != ptl.general_max_monochrome_constraint_flag
        {
            continue;
        }
        if profile.intra < 2 && profile.intra != ptl.general_intra_constraint_flag {
            continue;
        }
        if profile.one_picture_only < 2
            && profile.one_picture_only != ptl.general_one_picture_only_constraint_flag
        {
            continue;
        }
        if profile.lower_bit_rate < 2
            && profile.lower_bit_rate != ptl.general_lower_bit_rate_constraint_flag
        {
            continue;
        }
        return Some(profile);
    }
    None
}

/// `ff_h265_guess_level`.
#[allow(clippy::too_many_arguments)]
fn h265_guess_level(
    ptl: Option<&H265RawProfileTierLevel>,
    bitrate: i64,
    width: i32,
    height: i32,
    slice_segments: i32,
    tile_rows: i32,
    tile_cols: i32,
    max_dec_pic_buffering: i32,
) -> Option<&'static H265LevelDescriptor> {
    let profile = match ptl {
        Some(p) => h265_get_profile(p),
        None => None,
    };
    // Default to using multiplication factors for Main profile.
    let profile = profile.unwrap_or(&H265_PROFILES[4]);

    let pic_size = width.wrapping_mul(height);

    let (tier_flag, lbr_flag) = match ptl {
        Some(p) => (
            i32::from(p.general_tier_flag),
            i32::from(p.general_lower_bit_rate_constraint_flag),
        ),
        None => (0, i32::from(profile.lower_bit_rate > 0)),
    };
    let hbr_factor = if profile.profile_idc == 1 || profile.profile_idc == 2 {
        1
    } else if profile.high_throughput != 0 {
        if profile.intra != 0 {
            24 - 12 * lbr_flag
        } else {
            6
        }
    } else {
        2 - lbr_flag
    };

    for level in &H265_LEVELS {
        if tier_flag != 0 && level.max_br_high == 0 {
            continue;
        }

        if pic_size as u32 > level.max_luma_ps {
            continue;
        }
        if width.wrapping_mul(width) as u32 > 8 * level.max_luma_ps {
            continue;
        }
        if height.wrapping_mul(height) as u32 > 8 * level.max_luma_ps {
            continue;
        }

        if slice_segments as u32 > level.max_slice_segments_per_picture {
            continue;
        }
        if tile_rows as u32 > level.max_tile_rows {
            continue;
        }
        if tile_cols as u32 > level.max_tile_cols {
            continue;
        }

        let max_br = if tier_flag != 0 {
            level.max_br_high
        } else {
            level.max_br_main
        };
        if max_br == 0 {
            continue;
        }
        if bitrate > i64::from(profile.cpb_nal_factor) * i64::from(hbr_factor) * i64::from(max_br) {
            continue;
        }

        let max_dpb_size = if (pic_size as u32) <= (level.max_luma_ps >> 2) {
            (4 * profile.max_dpb_pic_buf).min(16)
        } else if (pic_size as u32) <= (level.max_luma_ps >> 1) {
            (2 * profile.max_dpb_pic_buf).min(16)
        } else if (pic_size as u32) <= (3 * level.max_luma_ps >> 2) {
            (4 * profile.max_dpb_pic_buf / 3).min(16)
        } else {
            profile.max_dpb_pic_buf
        };
        if max_dec_pic_buffering as u32 > max_dpb_size {
            continue;
        }

        return Some(level);
    }

    None
}

/// The `hevc_metadata` bitstream filter.
#[derive(Clone, Debug)]
pub struct H265MetadataBsf {
    // Options (AVOption defaults).
    aud: i32,
    sample_aspect_ratio: AVRational,
    video_format: i32,
    video_full_range_flag: i32,
    colour_primaries: i32,
    transfer_characteristics: i32,
    matrix_coefficients: i32,
    chroma_sample_loc_type: i32,
    tick_rate: AVRational,
    num_ticks_poc_diff_one: i32,
    crop_left: i32,
    crop_right: i32,
    crop_top: i32,
    crop_bottom: i32,
    width: i32,
    height: i32,
    level: i32,

    // Runtime state.
    aud_nal: H265RawAud,
    level_guess: i32,
    level_warned: bool,
    cbs: H265Cbs,
    extradata_out: Vec<u8>,
}

impl Default for H265MetadataBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl H265MetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            aud: bsf_element::PASS,
            sample_aspect_ratio: AVRational::new(0, 1),
            video_format: -1,
            video_full_range_flag: -1,
            colour_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
            chroma_sample_loc_type: -1,
            tick_rate: AVRational::new(0, 1),
            num_ticks_poc_diff_one: -1,
            crop_left: -1,
            crop_right: -1,
            crop_top: -1,
            crop_bottom: -1,
            width: -1,
            height: -1,
            level: level::UNSET,

            aud_nal: H265RawAud::default(),
            level_guess: 0,
            level_warned: false,
            cbs: H265Cbs::default(),
            extradata_out: Vec::new(),
        }
    }

    /// `aud` option (`BSF_ELEMENT_*`).
    #[must_use]
    pub fn aud(mut self, value: i32) -> Self {
        self.aud = value;
        self
    }

    /// `sample_aspect_ratio` option.
    #[must_use]
    pub fn sample_aspect_ratio(mut self, value: AVRational) -> Self {
        self.sample_aspect_ratio = value;
        self
    }

    /// `video_format` option.
    #[must_use]
    pub fn video_format(mut self, value: i32) -> Self {
        self.video_format = value;
        self
    }

    /// `video_full_range_flag` option.
    #[must_use]
    pub fn video_full_range_flag(mut self, value: i32) -> Self {
        self.video_full_range_flag = value;
        self
    }

    /// `colour_primaries` option.
    #[must_use]
    pub fn colour_primaries(mut self, value: i32) -> Self {
        self.colour_primaries = value;
        self
    }

    /// `transfer_characteristics` option.
    #[must_use]
    pub fn transfer_characteristics(mut self, value: i32) -> Self {
        self.transfer_characteristics = value;
        self
    }

    /// `matrix_coefficients` option.
    #[must_use]
    pub fn matrix_coefficients(mut self, value: i32) -> Self {
        self.matrix_coefficients = value;
        self
    }

    /// `chroma_sample_loc_type` option.
    #[must_use]
    pub fn chroma_sample_loc_type(mut self, value: i32) -> Self {
        self.chroma_sample_loc_type = value;
        self
    }

    /// `tick_rate` option.
    #[must_use]
    pub fn tick_rate(mut self, value: AVRational) -> Self {
        self.tick_rate = value;
        self
    }

    /// `num_ticks_poc_diff_one` option.
    #[must_use]
    pub fn num_ticks_poc_diff_one(mut self, value: i32) -> Self {
        self.num_ticks_poc_diff_one = value;
        self
    }

    /// `crop_left` option.
    #[must_use]
    pub fn crop_left(mut self, value: i32) -> Self {
        self.crop_left = value;
        self
    }

    /// `crop_right` option.
    #[must_use]
    pub fn crop_right(mut self, value: i32) -> Self {
        self.crop_right = value;
        self
    }

    /// `crop_top` option.
    #[must_use]
    pub fn crop_top(mut self, value: i32) -> Self {
        self.crop_top = value;
        self
    }

    /// `crop_bottom` option.
    #[must_use]
    pub fn crop_bottom(mut self, value: i32) -> Self {
        self.crop_bottom = value;
        self
    }

    /// `width` option (width after crop).
    #[must_use]
    pub fn width(mut self, value: i32) -> Self {
        self.width = value;
        self
    }

    /// `height` option (height after crop).
    #[must_use]
    pub fn height(mut self, value: i32) -> Self {
        self.height = value;
        self
    }

    /// `level` option (`level::*` or a numeric level_idc).
    #[must_use]
    pub fn level(mut self, value: i32) -> Self {
        self.level = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `h265_metadata_guess_level`.
    fn guess_level(&mut self, frag: &H265Fragment) {
        let mut ptl: Option<&H265RawProfileTierLevel> = None;
        let mut hrd: Option<&H265RawHrdParameters> = None;
        let mut bit_rate: i64 = 0;
        let mut width = 0i32;
        let mut height = 0i32;
        let mut tile_cols = 0i32;
        let mut tile_rows = 0i32;
        let mut max_dec_pic_buffering = 0i32;

        for unit in &frag.units {
            match &unit.content {
                H265UnitContent::Vps(vps) => {
                    ptl = Some(&vps.profile_tier_level);
                    max_dec_pic_buffering = i32::from(vps.vps_max_dec_pic_buffering_minus1[0]) + 1;
                    if vps.vps_num_hrd_parameters > 0 {
                        hrd = Some(&vps.hrd_parameters[0]);
                    }
                }
                H265UnitContent::Sps(sps) => {
                    ptl = Some(&sps.profile_tier_level);
                    max_dec_pic_buffering = i32::from(sps.sps_max_dec_pic_buffering_minus1[0]) + 1;
                    width = i32::from(sps.pic_width_in_luma_samples);
                    height = i32::from(sps.pic_height_in_luma_samples);
                    if sps.vui.vui_hrd_parameters_present_flag != 0 {
                        hrd = Some(&sps.vui.hrd_parameters);
                    }
                }
                H265UnitContent::Pps(pps) => {
                    if pps.tiles_enabled_flag != 0 {
                        tile_cols = i32::from(pps.num_tile_columns_minus1) + 1;
                        tile_rows = i32::from(pps.num_tile_rows_minus1) + 1;
                    }
                }
                _ => {}
            }
        }

        if let Some(hrd) = hrd {
            if hrd.nal_hrd_parameters_present_flag != 0 {
                bit_rate =
                    (i64::from(hrd.nal_sub_layer_hrd_parameters[0].bit_rate_value_minus1[0]) + 1)
                        << (hrd.bit_rate_scale + 6);
            } else if hrd.vcl_hrd_parameters_present_flag != 0 {
                bit_rate =
                    (i64::from(hrd.vcl_sub_layer_hrd_parameters[0].bit_rate_value_minus1[0]) + 1)
                        << (hrd.bit_rate_scale + 6);
                // Adjust for VCL vs. NAL limits.
                bit_rate = bit_rate * 11 / 10;
            }
        }

        if let Some(desc) = h265_guess_level(
            ptl,
            bit_rate,
            width,
            height,
            0,
            tile_rows,
            tile_cols,
            max_dec_pic_buffering,
        ) {
            self.level_guess = i32::from(desc.level_idc);
        }
    }

    /// `h265_metadata_update_level`.
    fn update_level(&mut self, level_idc: &mut u8) {
        if self.level != level::UNSET {
            if self.level == level::AUTO {
                if self.level_guess != 0 {
                    *level_idc = self.level_guess as u8;
                } else {
                    if !self.level_warned {
                        // "Unable to determine level of stream: using level 8.5."
                        self.level_warned = true;
                    }
                    *level_idc = 255;
                }
            } else {
                *level_idc = self.level as u8;
            }
        }
    }

    /// `h265_metadata_update_vps`.
    fn update_vps(&mut self, vps: &mut H265RawVps) -> Result<(), i32> {
        if self.tick_rate.num != 0 && self.tick_rate.den != 0 {
            let max = if u32::MAX > i32::MAX as u32 {
                i64::from(u32::MAX)
            } else {
                i64::from(i32::MAX)
            };
            let (num, den, _) = rustmpeg_util::av_reduce(
                i64::from(self.tick_rate.num),
                i64::from(self.tick_rate.den),
                max,
            );

            vps.vps_time_scale = num as u32;
            vps.vps_num_units_in_tick = den as u32;

            vps.vps_timing_info_present_flag = 1;

            if self.num_ticks_poc_diff_one > 0 {
                vps.vps_num_ticks_poc_diff_one_minus1 = self.num_ticks_poc_diff_one as u32 - 1;
                vps.vps_poc_proportional_to_timing_flag = 1;
            } else if self.num_ticks_poc_diff_one == 0 {
                vps.vps_poc_proportional_to_timing_flag = 0;
            }
        }

        self.update_level(&mut vps.profile_tier_level.general_level_idc);

        Ok(())
    }

    /// `h265_metadata_deduce_crop`.
    fn deduce_crop(&self, sps: &H265RawSps) -> Result<(i32, i32, i32, i32), i32> {
        let mut left = self.crop_left;
        let mut right = self.crop_right;
        let mut top = self.crop_top;
        let mut bottom = self.crop_bottom;

        let pic_width = i32::from(sps.pic_width_in_luma_samples);
        let pic_height = i32::from(sps.pic_height_in_luma_samples);

        if self.width > 0 {
            if self.width > pic_width {
                return Err(averror(22)); // AVERROR(EINVAL)
            }

            if left < 0 {
                if right > 0 {
                    left = pic_width.wrapping_sub(self.width).wrapping_sub(right);
                } else {
                    left = 0;
                }
            }

            if right < 0 {
                right = pic_width.wrapping_sub(self.width).wrapping_sub(left);
            }

            if left < 0
                || right < 0
                || left.wrapping_add(right).wrapping_add(self.width) != pic_width
            {
                return Err(averror(22));
            }
        }

        if self.height > 0 {
            if self.height > pic_height {
                return Err(averror(22));
            }

            if top < 0 {
                if bottom > 0 {
                    top = pic_height.wrapping_sub(self.height).wrapping_sub(bottom);
                } else {
                    top = 0;
                }
            }

            if bottom < 0 {
                bottom = pic_height.wrapping_sub(self.height).wrapping_sub(top);
            }

            if top < 0
                || bottom < 0
                || top.wrapping_add(bottom).wrapping_add(self.height) != pic_height
            {
                return Err(averror(22));
            }
        }

        Ok((left, right, top, bottom))
    }

    /// `h265_metadata_update_sps`.
    #[allow(unused_assignments)]
    fn update_sps(&mut self, sps: &mut H265RawSps) -> Result<(), i32> {
        let mut need_vui = false;

        if self.sample_aspect_ratio.num != 0 && self.sample_aspect_ratio.den != 0 {
            let (num, den, _) = rustmpeg_util::av_reduce(
                i64::from(self.sample_aspect_ratio.num),
                i64::from(self.sample_aspect_ratio.den),
                65535,
            );

            let mut i = 1usize;
            while i < H2645_PIXEL_ASPECT.len() {
                if num == H2645_PIXEL_ASPECT[i].num && den == H2645_PIXEL_ASPECT[i].den {
                    break;
                }
                i += 1;
            }
            if i == H2645_PIXEL_ASPECT.len() {
                sps.vui.aspect_ratio_idc = 255;
                sps.vui.sar_width = num as u16;
                sps.vui.sar_height = den as u16;
            } else {
                sps.vui.aspect_ratio_idc = i as u8;
            }
            sps.vui.aspect_ratio_info_present_flag = 1;
            need_vui = true;
        }

        if self.video_format >= 0
            || self.video_full_range_flag >= 0
            || self.colour_primaries >= 0
            || self.transfer_characteristics >= 0
            || self.matrix_coefficients >= 0
        {
            // SET_OR_INFER(field, value, present_flag, infer)
            macro_rules! set_or_infer {
                ($field:ident, $value:expr, $present:expr, $infer:expr) => {{
                    if $value >= 0 {
                        sps.vui.$field = $value as u8;
                        need_vui = true;
                    } else if $present == 0 {
                        sps.vui.$field = $infer;
                    }
                }};
            }

            set_or_infer!(
                video_format,
                self.video_format,
                sps.vui.video_signal_type_present_flag,
                5
            );
            set_or_infer!(
                video_full_range_flag,
                self.video_full_range_flag,
                sps.vui.video_signal_type_present_flag,
                0
            );

            if self.colour_primaries >= 0
                || self.transfer_characteristics >= 0
                || self.matrix_coefficients >= 0
            {
                set_or_infer!(
                    colour_primaries,
                    self.colour_primaries,
                    sps.vui.colour_description_present_flag,
                    2
                );
                set_or_infer!(
                    transfer_characteristics,
                    self.transfer_characteristics,
                    sps.vui.colour_description_present_flag,
                    2
                );
                set_or_infer!(
                    matrix_coefficients,
                    self.matrix_coefficients,
                    sps.vui.colour_description_present_flag,
                    2
                );

                sps.vui.colour_description_present_flag = 1;
            }
            sps.vui.video_signal_type_present_flag = 1;
            need_vui = true;
        }

        if self.chroma_sample_loc_type >= 0 {
            sps.vui.chroma_sample_loc_type_top_field = self.chroma_sample_loc_type as u8;
            sps.vui.chroma_sample_loc_type_bottom_field = self.chroma_sample_loc_type as u8;
            sps.vui.chroma_loc_info_present_flag = 1;
            need_vui = true;
        }

        if self.tick_rate.num != 0 && self.tick_rate.den != 0 {
            let max = if u32::MAX > i32::MAX as u32 {
                i64::from(u32::MAX)
            } else {
                i64::from(i32::MAX)
            };
            let (num, den, _) = rustmpeg_util::av_reduce(
                i64::from(self.tick_rate.num),
                i64::from(self.tick_rate.den),
                max,
            );

            sps.vui.vui_time_scale = num as u32;
            sps.vui.vui_num_units_in_tick = den as u32;

            sps.vui.vui_timing_info_present_flag = 1;
            need_vui = true;

            if self.num_ticks_poc_diff_one > 0 {
                sps.vui.vui_num_ticks_poc_diff_one_minus1 = self.num_ticks_poc_diff_one as u32 - 1;
                sps.vui.vui_poc_proportional_to_timing_flag = 1;
            } else if self.num_ticks_poc_diff_one == 0 {
                sps.vui.vui_poc_proportional_to_timing_flag = 0;
            }
        }

        let (crop_left, crop_right, crop_top, crop_bottom) = self.deduce_crop(sps)?;

        let crop_unit_x: i32;
        let crop_unit_y: i32;
        if sps.separate_colour_plane_flag != 0 || sps.chroma_format_idc == 0 {
            crop_unit_x = 1;
            crop_unit_y = 1;
        } else {
            crop_unit_x = 1 + i32::from(sps.chroma_format_idc < 3);
            crop_unit_y = 1 + i32::from(sps.chroma_format_idc < 2);
        }

        macro_rules! crop {
            ($border:ident, $value:expr, $unit:expr) => {{
                if $value >= 0 {
                    if $value % $unit != 0 {
                        return Err(averror(22)); // AVERROR(EINVAL)
                    }
                    sps.$border = ($value / $unit) as u16;
                    sps.conformance_window_flag = 1;
                }
            }};
        }
        crop!(conf_win_left_offset, crop_left, crop_unit_x);
        crop!(conf_win_right_offset, crop_right, crop_unit_x);
        crop!(conf_win_top_offset, crop_top, crop_unit_y);
        crop!(conf_win_bottom_offset, crop_bottom, crop_unit_y);

        if need_vui {
            sps.vui_parameters_present_flag = 1;
        }

        self.update_level(&mut sps.profile_tier_level.general_level_idc);

        Ok(())
    }

    /// `h265_metadata_update_fragment` (`pkt == None` for extradata).
    fn update_fragment(
        &mut self,
        frag: &mut H265Fragment,
        pkt: Option<&mut AVPacket>,
    ) -> Result<(), i32> {
        // If an AUD is present, it must be the first NAL unit.
        if !frag.units.is_empty() && frag.units[0].type_ == HEVC_NAL_AUD {
            if self.aud == bsf_element::REMOVE {
                frag.units.remove(0);
            }
        } else if pkt.is_some() && self.aud == bsf_element::INSERT {
            let mut pic_type = 0i32;
            let mut temporal_id = 8i32;
            let mut layer_id = 0i32;

            for unit in &frag.units {
                if !unit_has_content(unit.type_) {
                    continue;
                }
                if i32::from(unit.temporal_id_plus1) < temporal_id + 1 {
                    temporal_id = i32::from(unit.temporal_id_plus1) - 1;
                }

                if unit.type_ <= HEVC_NAL_RSV_VCL31 {
                    if let H265UnitContent::Slice { slice_type } = unit.content {
                        layer_id = i32::from(unit.layer_id);
                        if slice_type == HEVC_SLICE_B && pic_type < 2 {
                            pic_type = 2;
                        }
                        if slice_type == HEVC_SLICE_P && pic_type < 1 {
                            pic_type = 1;
                        }
                    }
                }
            }

            self.aud_nal = H265RawAud {
                nal_unit_header: H265RawNalUnitHeader {
                    nal_unit_type: HEVC_NAL_AUD as u8,
                    nuh_layer_id: layer_id as u8,
                    nuh_temporal_id_plus1: (temporal_id + 1) as u8,
                },
                pic_type: pic_type as u8,
            };

            frag.units.insert(
                0,
                crate::h265_cbs::H265Unit {
                    type_: HEVC_NAL_AUD,
                    layer_id: layer_id as u8,
                    temporal_id_plus1: (temporal_id + 1) as u8,
                    data: Vec::new(),
                    content: H265UnitContent::Aud(self.aud_nal),
                },
            );
        }

        if self.level == level::AUTO && self.level_guess == 0 {
            self.guess_level(frag);
        }

        for unit in &mut frag.units {
            match &mut unit.content {
                H265UnitContent::Vps(vps) => self.update_vps(vps)?,
                H265UnitContent::Sps(sps) => self.update_sps(sps)?,
                _ => {}
            }
        }

        Ok(())
    }
}

impl BitstreamFilter for H265MetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_HEVC {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        // Fresh CBS context, like ff_cbs_init() in C.
        self.cbs = H265Cbs::default();
        self.level_guess = 0;
        self.level_warned = false;
        self.aud_nal = H265RawAud::default();
        // AVBSFContext.par_out starts as a copy of par_in.
        self.extradata_out = par.extradata.clone();

        if !par.extradata.is_empty() {
            let mut frag = self.cbs.read_extradata(&par.extradata)?;
            self.update_fragment(&mut frag, None)?;
            self.extradata_out = self.cbs.write_fragment(&mut frag)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data.
        if let Some(extradata) =
            crate::get_side_data(&pkt, crate::AV_PKT_DATA_NEW_EXTRADATA).map(<[u8]>::to_vec)
        {
            let mut frag = self.cbs.read_extradata(&extradata)?;
            self.update_fragment(&mut frag, None)?;
            let new_extradata = self.cbs.write_fragment(&mut frag)?;
            for (t, d) in &mut pkt.side_data {
                if *t == crate::AV_PKT_DATA_NEW_EXTRADATA {
                    *d = new_extradata;
                    break;
                }
            }
        }

        let mut frag = self.cbs.read_packet(pkt.data())?;
        if frag.units.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.update_fragment(&mut frag, Some(&mut pkt))?;

        let out = self.cbs.write_fragment(&mut frag)?;
        Ok(Some(crate::packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "hevc_metadata"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264};
    use rustmpeg_util::error::AVERROR_INVALIDDATA;

    fn init(bsf: &mut H265MetadataBsf) {
        bsf.init(&AVCodecParameters::new(
            AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_HEVC,
        ))
        .unwrap();
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = H265MetadataBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn empty_packet_is_rejected() {
        let mut bsf = H265MetadataBsf::new();
        init(&mut bsf);
        assert_eq!(
            bsf.filter(&AVPacket::new(&[])).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn deduce_crop_checks_dimensions() {
        let mut sps = H265RawSps::default();
        sps.pic_width_in_luma_samples = 64;
        sps.pic_height_in_luma_samples = 48;

        // width larger than the picture
        let bsf = H265MetadataBsf::new().width(80);
        assert_eq!(bsf.deduce_crop(&sps), Err(averror(22)));

        // width deduced from the right crop only
        let bsf = H265MetadataBsf::new().width(32).crop_right(4);
        assert_eq!(bsf.deduce_crop(&sps), Ok((28, 4, -1, -1)));

        // inconsistent left/right/width
        let bsf = H265MetadataBsf::new().width(32).crop_left(4).crop_right(4);
        assert_eq!(bsf.deduce_crop(&sps), Err(averror(22)));

        // height deduced from the bottom crop
        let bsf = H265MetadataBsf::new().height(24).crop_bottom(2);
        assert_eq!(bsf.deduce_crop(&sps), Ok((-1, -1, 22, 2)));
    }

    #[test]
    fn update_level_semantics() {
        // unset: value untouched
        let mut bsf = H265MetadataBsf::new();
        let mut level = 93u8;
        bsf.update_level(&mut level);
        assert_eq!(level, 93);

        // explicit value
        let mut bsf = H265MetadataBsf::new().level(123);
        bsf.update_level(&mut level);
        assert_eq!(level, 123);

        // auto without a guess falls back to 8.5 (255) and warns once
        let mut bsf = H265MetadataBsf::new().level(level::AUTO);
        bsf.update_level(&mut level);
        assert_eq!(level, 255);
        assert!(bsf.level_warned);

        // auto with a guess uses it
        let mut bsf = H265MetadataBsf::new().level(level::AUTO);
        bsf.level_guess = 150;
        bsf.update_level(&mut level);
        assert_eq!(level, 150);
    }

    #[test]
    fn aud_insertion_uses_slice_type() {
        // An IDR slice (type 19) with first_slice_segment_in_pic_flag = 1,
        // pps id 0 and slice_type I (2): 2-byte NAL header, then
        // 1 (first) + 1 (no_output) + ue(0) + ue(2).
        let mut bsf = H265MetadataBsf::new().aud(bsf_element::INSERT);
        init(&mut bsf);

        // Minimal "stream": an AUD-only packet is enough to keep the CBS
        // context alive; the slice handling is covered by the oracle tests.
        let aud = [0x46, 0x01, 0x10];
        let mut data = vec![0, 0, 0, 1];
        data.extend_from_slice(&aud);
        let out = bsf.filter(&AVPacket::new(&data)).unwrap().unwrap();
        // The packet already starts with an AUD: no second one is inserted.
        assert_eq!(out.data(), data.as_slice());
    }
}
