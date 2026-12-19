#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_arguments)]
//! HEVC profile/level descriptors and guessing.
//!
//! Literal port of `libavcodec/h265_profile_level.c` (FFmpeg release/9.1).
//! Only the `H265RawProfileTierLevel` fields that this file reads are modelled
//! (the rest of `cbs_h265.h`'s struct is not needed by the port).
//!
//! # Integer-conversion traps
//!
//! Like the H.264 level guesser, the C code compares `int` products against
//! `uint32_t` table fields, so the `int` side is converted to unsigned; the
//! products can also overflow. Both are reproduced with `wrapping_mul` and
//! explicit `as u32` casts.


/// The subset of `H265RawProfileTierLevel` (cbs_h265.h) read by
/// `h265_profile_level.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H265RawProfileTierLevel {
    /// `general_profile_space`.
    pub general_profile_space: u8,
    /// `general_tier_flag`.
    pub general_tier_flag: u8,
    /// `general_profile_idc`.
    pub general_profile_idc: u8,
    /// `general_profile_compatibility_flag[32]`.
    pub general_profile_compatibility_flag: [u8; 32],
    /// `general_max_14bit_constraint_flag`.
    pub general_max_14bit_constraint_flag: u8,
    /// `general_max_12bit_constraint_flag`.
    pub general_max_12bit_constraint_flag: u8,
    /// `general_max_10bit_constraint_flag`.
    pub general_max_10bit_constraint_flag: u8,
    /// `general_max_8bit_constraint_flag`.
    pub general_max_8bit_constraint_flag: u8,
    /// `general_max_422chroma_constraint_flag`.
    pub general_max_422chroma_constraint_flag: u8,
    /// `general_max_420chroma_constraint_flag`.
    pub general_max_420chroma_constraint_flag: u8,
    /// `general_max_monochrome_constraint_flag`.
    pub general_max_monochrome_constraint_flag: u8,
    /// `general_intra_constraint_flag`.
    pub general_intra_constraint_flag: u8,
    /// `general_one_picture_only_constraint_flag`.
    pub general_one_picture_only_constraint_flag: u8,
    /// `general_lower_bit_rate_constraint_flag`.
    pub general_lower_bit_rate_constraint_flag: u8,
}

/// One entry of the HEVC level table (`H265LevelDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H265LevelDescriptor {
    /// Level name, e.g. `"4.1"` (C: `char name[4]`).
    pub name: &'static str,
    /// `level_idc`.
    pub level_idc: u8,
    /// Table A.6: maximum luma picture size.
    pub max_luma_ps: u32,
    /// Table A.6: maximum CPB size for Main tier.
    pub max_cpb_main: u32,
    /// Table A.6: maximum CPB size for High tier.
    pub max_cpb_high: u32,
    /// Table A.6: maximum slice segments per picture.
    pub max_slice_segments_per_picture: u16,
    /// Table A.6: maximum tile rows.
    pub max_tile_rows: u8,
    /// Table A.6: maximum tile columns.
    pub max_tile_cols: u8,
    /// Table A.7: maximum luma sample rate.
    pub max_luma_sr: u32,
    /// Table A.7: maximum bitrate for Main tier.
    pub max_br_main: u32,
    /// Table A.7: maximum bitrate for High tier.
    pub max_br_high: u32,
    /// Table A.7: minimum compression ratio base for Main tier.
    pub min_cr_base_main: u8,
    /// Table A.7: minimum compression ratio base for High tier.
    pub min_cr_base_high: u8,
}

/// One entry of the HEVC profile table (`H265ProfileDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H265ProfileDescriptor {
    /// Profile name (C: `const char *`).
    pub name: &'static str,
    /// `profile_idc`.
    pub profile_idc: u8,
    /// `high_throughput`.
    pub high_throughput: u8,
    /// Tables A.2/A.3/A.5: maximum 14-bit support.
    pub max_14bit: u8,
    /// Maximum 12-bit support.
    pub max_12bit: u8,
    /// Maximum 10-bit support.
    pub max_10bit: u8,
    /// Maximum 8-bit support.
    pub max_8bit: u8,
    /// Maximum 4:2:2 chroma support.
    pub max_422chroma: u8,
    /// Maximum 4:2:0 chroma support.
    pub max_420chroma: u8,
    /// Maximum monochrome support.
    pub max_monochrome: u8,
    /// Intra-only support.
    pub intra: u8,
    /// One-picture-only support.
    pub one_picture_only: u8,
    /// Lower-bit-rate support.
    pub lower_bit_rate: u8,
    /// Table A.8: CPB VCL factor.
    pub cpb_vcl_factor: u16,
    /// Table A.8: CPB NAL factor.
    pub cpb_nal_factor: u16,
    /// Table A.8: format capability factor.
    pub format_capability_factor: f32,
    /// Table A.8: minimum compression ratio scale factor.
    pub min_cr_scale_factor: f32,
    /// Table A.8: maximum DPB picture buffer size.
    pub max_dpb_pic_buf: u8,
}

/// `h265_levels[]` (Table A.6/A.7). Order matters: [`ff_h265_guess_level`]
/// returns the first entry that fits.
pub static H265_LEVELS: [H265LevelDescriptor; 13] = [
    H265LevelDescriptor {
        name: "1",
        level_idc: 30,
        max_luma_ps: 36864,
        max_cpb_main: 350,
        max_cpb_high: 0,
        max_slice_segments_per_picture: 16,
        max_tile_rows: 1,
        max_tile_cols: 1,
        max_luma_sr: 552960,
        max_br_main: 128,
        max_br_high: 0,
        min_cr_base_main: 2,
        min_cr_base_high: 2,
    },
    H265LevelDescriptor {
        name: "2",
        level_idc: 60,
        max_luma_ps: 122880,
        max_cpb_main: 1500,
        max_cpb_high: 0,
        max_slice_segments_per_picture: 16,
        max_tile_rows: 1,
        max_tile_cols: 1,
        max_luma_sr: 3686400,
        max_br_main: 1500,
        max_br_high: 0,
        min_cr_base_main: 2,
        min_cr_base_high: 2,
    },
    H265LevelDescriptor {
        name: "2.1",
        level_idc: 63,
        max_luma_ps: 245760,
        max_cpb_main: 3000,
        max_cpb_high: 0,
        max_slice_segments_per_picture: 20,
        max_tile_rows: 1,
        max_tile_cols: 1,
        max_luma_sr: 7372800,
        max_br_main: 3000,
        max_br_high: 0,
        min_cr_base_main: 2,
        min_cr_base_high: 2,
    },
    H265LevelDescriptor {
        name: "3",
        level_idc: 90,
        max_luma_ps: 552960,
        max_cpb_main: 6000,
        max_cpb_high: 0,
        max_slice_segments_per_picture: 30,
        max_tile_rows: 2,
        max_tile_cols: 2,
        max_luma_sr: 16588800,
        max_br_main: 6000,
        max_br_high: 0,
        min_cr_base_main: 2,
        min_cr_base_high: 2,
    },
    H265LevelDescriptor {
        name: "3.1",
        level_idc: 93,
        max_luma_ps: 983040,
        max_cpb_main: 10000,
        max_cpb_high: 0,
        max_slice_segments_per_picture: 40,
        max_tile_rows: 3,
        max_tile_cols: 3,
        max_luma_sr: 33177600,
        max_br_main: 10000,
        max_br_high: 0,
        min_cr_base_main: 2,
        min_cr_base_high: 2,
    },
    H265LevelDescriptor {
        name: "4",
        level_idc: 120,
        max_luma_ps: 2228224,
        max_cpb_main: 12000,
        max_cpb_high: 30000,
        max_slice_segments_per_picture: 75,
        max_tile_rows: 5,
        max_tile_cols: 5,
        max_luma_sr: 66846720,
        max_br_main: 12000,
        max_br_high: 30000,
        min_cr_base_main: 4,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "4.1",
        level_idc: 123,
        max_luma_ps: 2228224,
        max_cpb_main: 20000,
        max_cpb_high: 50000,
        max_slice_segments_per_picture: 75,
        max_tile_rows: 5,
        max_tile_cols: 5,
        max_luma_sr: 133693440,
        max_br_main: 20000,
        max_br_high: 50000,
        min_cr_base_main: 4,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "5",
        level_idc: 150,
        max_luma_ps: 8912896,
        max_cpb_main: 25000,
        max_cpb_high: 100000,
        max_slice_segments_per_picture: 200,
        max_tile_rows: 11,
        max_tile_cols: 10,
        max_luma_sr: 267386880,
        max_br_main: 25000,
        max_br_high: 100000,
        min_cr_base_main: 6,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "5.1",
        level_idc: 153,
        max_luma_ps: 8912896,
        max_cpb_main: 40000,
        max_cpb_high: 160000,
        max_slice_segments_per_picture: 200,
        max_tile_rows: 11,
        max_tile_cols: 10,
        max_luma_sr: 534773760,
        max_br_main: 40000,
        max_br_high: 160000,
        min_cr_base_main: 8,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "5.2",
        level_idc: 156,
        max_luma_ps: 8912896,
        max_cpb_main: 60000,
        max_cpb_high: 240000,
        max_slice_segments_per_picture: 200,
        max_tile_rows: 11,
        max_tile_cols: 10,
        max_luma_sr: 1069547520,
        max_br_main: 60000,
        max_br_high: 240000,
        min_cr_base_main: 8,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "6",
        level_idc: 180,
        max_luma_ps: 35651584,
        max_cpb_main: 60000,
        max_cpb_high: 240000,
        max_slice_segments_per_picture: 600,
        max_tile_rows: 22,
        max_tile_cols: 20,
        max_luma_sr: 1069547520,
        max_br_main: 60000,
        max_br_high: 240000,
        min_cr_base_main: 8,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "6.1",
        level_idc: 183,
        max_luma_ps: 35651584,
        max_cpb_main: 120000,
        max_cpb_high: 480000,
        max_slice_segments_per_picture: 600,
        max_tile_rows: 22,
        max_tile_cols: 20,
        max_luma_sr: 2139095040,
        max_br_main: 120000,
        max_br_high: 480000,
        min_cr_base_main: 8,
        min_cr_base_high: 4,
    },
    H265LevelDescriptor {
        name: "6.2",
        level_idc: 186,
        max_luma_ps: 35651584,
        max_cpb_main: 240000,
        max_cpb_high: 800000,
        max_slice_segments_per_picture: 600,
        max_tile_rows: 22,
        max_tile_cols: 20,
        max_luma_sr: 4278190080,
        max_br_main: 240000,
        max_br_high: 800000,
        min_cr_base_main: 6,
        min_cr_base_high: 4,
    },
];

/// `h265_profiles[]` (Tables A.2, A.3, A.5 and A.8).
pub static H265_PROFILES: [H265ProfileDescriptor; 36] = [
    H265ProfileDescriptor {
        name: "Monochrome",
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
        cpb_vcl_factor: 667,
        cpb_nal_factor: 733,
        format_capability_factor: 1.000,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Monochrome 10",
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
        cpb_vcl_factor: 833,
        cpb_nal_factor: 917,
        format_capability_factor: 1.250,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Monochrome 12",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.500,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Monochrome 16",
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
        cpb_vcl_factor: 1333,
        cpb_nal_factor: 1467,
        format_capability_factor: 2.000,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.500,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended Main",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.500,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Main 10",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.875,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended Main 10",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.875,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Main 12",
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
        cpb_vcl_factor: 1500,
        cpb_nal_factor: 1650,
        format_capability_factor: 2.250,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main Still Picture",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.500,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 10 Still Picture",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.875,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:2:2 10",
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
        cpb_vcl_factor: 1667,
        cpb_nal_factor: 1833,
        format_capability_factor: 2.500,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:2:2 12",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "High Throughput 4:4:4",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended Main 4:4:4",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended High Throughput 4:4:4",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 10",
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
        cpb_vcl_factor: 2500,
        cpb_nal_factor: 2750,
        format_capability_factor: 3.750,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "High Throughput 4:4:4 10",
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
        cpb_vcl_factor: 2500,
        cpb_nal_factor: 2750,
        format_capability_factor: 3.750,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended Main 4:4:4 10",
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
        cpb_vcl_factor: 2500,
        cpb_nal_factor: 2750,
        format_capability_factor: 3.750,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended High Throughput 4:4:4 10",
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
        cpb_vcl_factor: 2500,
        cpb_nal_factor: 2750,
        format_capability_factor: 3.750,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 12",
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
        cpb_vcl_factor: 3000,
        cpb_nal_factor: 3300,
        format_capability_factor: 4.500,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "High Throughput 4:4:4 14",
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
        cpb_vcl_factor: 3500,
        cpb_nal_factor: 3850,
        format_capability_factor: 5.250,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Screen-Extended High Throughput 4:4:4 14",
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
        cpb_vcl_factor: 3500,
        cpb_nal_factor: 3850,
        format_capability_factor: 5.250,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 7,
    },
    H265ProfileDescriptor {
        name: "Main Intra",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.500,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 10 Intra",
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
        cpb_vcl_factor: 1000,
        cpb_nal_factor: 1100,
        format_capability_factor: 1.875,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 12 Intra",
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
        cpb_vcl_factor: 1500,
        cpb_nal_factor: 1650,
        format_capability_factor: 2.250,
        min_cr_scale_factor: 1.0,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:2:2 10 Intra",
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
        cpb_vcl_factor: 1667,
        cpb_nal_factor: 1833,
        format_capability_factor: 2.500,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:2:2 12 Intra",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 Intra",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 10 Intra",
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
        cpb_vcl_factor: 2500,
        cpb_nal_factor: 2750,
        format_capability_factor: 3.750,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 12 Intra",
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
        cpb_vcl_factor: 3000,
        cpb_nal_factor: 3300,
        format_capability_factor: 4.500,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 16 Intra",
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
        cpb_vcl_factor: 4000,
        cpb_nal_factor: 4400,
        format_capability_factor: 6.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 Still Picture",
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
        cpb_vcl_factor: 2000,
        cpb_nal_factor: 2200,
        format_capability_factor: 3.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "Main 4:4:4 16 Still Picture",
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
        cpb_vcl_factor: 4000,
        cpb_nal_factor: 4400,
        format_capability_factor: 6.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
    H265ProfileDescriptor {
        name: "High Throughput 4:4:4 16 Intra",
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
        cpb_vcl_factor: 4000,
        cpb_nal_factor: 4400,
        format_capability_factor: 6.000,
        min_cr_scale_factor: 0.5,
        max_dpb_pic_buf: 6,
    },
];

/// `ff_h265_get_profile()`: match a profile descriptor against the PTL
/// syntax fields.
#[must_use]
pub fn ff_h265_get_profile(
    ptl: &H265RawProfileTierLevel,
) -> Option<&'static H265ProfileDescriptor> {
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

        macro_rules! check_flag {
            ($p:ident, $f:ident) => {
                if profile.$p < 2 && profile.$p != ptl.$f {
                    continue;
                }
            };
        }
        check_flag!(max_14bit, general_max_14bit_constraint_flag);
        check_flag!(max_12bit, general_max_12bit_constraint_flag);
        check_flag!(max_10bit, general_max_10bit_constraint_flag);
        check_flag!(max_8bit, general_max_8bit_constraint_flag);
        check_flag!(max_422chroma, general_max_422chroma_constraint_flag);
        check_flag!(max_420chroma, general_max_420chroma_constraint_flag);
        check_flag!(max_monochrome, general_max_monochrome_constraint_flag);
        check_flag!(intra, general_intra_constraint_flag);
        check_flag!(one_picture_only, general_one_picture_only_constraint_flag);
        check_flag!(lower_bit_rate, general_lower_bit_rate_constraint_flag);

        return Some(profile);
    }

    None
}

/// `ff_h265_guess_level()`: guess the level of a stream from some
/// parameters. Unknown parameters may be zero, in which case they are
/// ignored.
#[must_use]
pub fn ff_h265_guess_level(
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
        Some(p) => ff_h265_get_profile(p),
        None => None,
    };
    // Default to using multiplication factors for Main profile.
    let profile = profile.unwrap_or(&H265_PROFILES[4]);

    let pic_size = width.wrapping_mul(height);

    let (tier_flag, lbr_flag) = match ptl {
        Some(p) => (
            p.general_tier_flag,
            p.general_lower_bit_rate_constraint_flag,
        ),
        None => (0, u8::from(profile.lower_bit_rate > 0)),
    };
    let hbr_factor = if profile.profile_idc == 1 || profile.profile_idc == 2 {
        1
    } else if profile.high_throughput != 0 {
        if profile.intra != 0 {
            24 - 12 * i32::from(lbr_flag)
        } else {
            6
        }
    } else {
        2 - i32::from(lbr_flag)
    };

    for level in &H265_LEVELS {
        if tier_flag != 0 && level.max_br_high == 0 {
            continue;
        }

        if pic_size as u32 > level.max_luma_ps {
            continue;
        }
        if (width.wrapping_mul(width)) as u32 > 8u32.wrapping_mul(level.max_luma_ps) {
            continue;
        }
        if (height.wrapping_mul(height)) as u32 > 8u32.wrapping_mul(level.max_luma_ps) {
            continue;
        }

        if slice_segments > i32::from(level.max_slice_segments_per_picture) {
            continue;
        }
        if tile_rows > i32::from(level.max_tile_rows) {
            continue;
        }
        if tile_cols > i32::from(level.max_tile_cols) {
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

        let max_luma_ps = level.max_luma_ps;
        let max_dpb_size = if (pic_size as u32) <= (max_luma_ps >> 2) {
            (4 * i32::from(profile.max_dpb_pic_buf)).min(16)
        } else if (pic_size as u32) <= (max_luma_ps >> 1) {
            (2 * i32::from(profile.max_dpb_pic_buf)).min(16)
        } else if (pic_size as u32) <= (3u32.wrapping_mul(max_luma_ps) >> 2) {
            (4 * i32::from(profile.max_dpb_pic_buf) / 3).min(16)
        } else {
            i32::from(profile.max_dpb_pic_buf)
        };
        if max_dec_pic_buffering > max_dpb_size {
            continue;
        }

        return Some(level);
    }

    None
}



