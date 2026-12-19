//! `libavutil/dovi_meta.c` + `dovi_meta.h` (release/9.1) port: Dolby Vision
//! configuration record and RPU metadata structures.
//!
//! API mapping vs the C header:
//! * Every metadata struct is `#[repr(C)]` with the exact C field order and
//!   types, so `AVDOVIRpuDataHeader` (20), `AVDOVIDataMapping` (5168),
//!   `AVDOVIColorMetadata` (196) and the `AVDOVIMetadata` prefix (48) match the
//!   x86-64 oracle `sizeof`/`offsetof`.
//! * The C `union` in `AVDOVIDmData` is flattened into one struct that holds
//!   every level member (`l1`, `l2`, ... `l255`) at once: safe Rust cannot
//!   read a union without `unsafe`, and the members are addressed by name
//!   exactly like C (`ext.l1.min_pq`). `sizeof(AVDOVIDmData)` therefore
//!   differs from C; `ext_block_size` is set to the Rust size.
//! * `AVDOVIMetadata` embeds the header/mapping/color/extension payload in the
//!   same order as the private `AVDOVIMetadataInternal`, so the C offset
//!   fields (48 / 72 / 5216 / 5412 on the oracle) are reproduced; the inline
//!   accessors `av_dovi_get_*()` become functions returning references to the
//!   embedded members.
//! * `av_dovi_alloc()` / `av_dovi_metadata_alloc()` keep the `size_t *size`
//!   out-parameter as `Option<&mut usize>` and honour the process-wide
//!   `av_max_alloc` limit for the modelled `av_mallocz` failure path.

use crate::csp::AVColorPrimariesDesc;
use crate::mem::av_mallocz;
use crate::rational::AVRational;

/// `AV_DOVI_MAX_PIECES`.
pub const AV_DOVI_MAX_PIECES: usize = 8;
/// `AV_DOVI_MAX_EXT_BLOCKS`.
pub const AV_DOVI_MAX_EXT_BLOCKS: usize = 32;

/// `enum AVDOVICompression` (dovi_meta.h).
pub mod dovi_compression {
    pub const NONE: i32 = 0;
    pub const LIMITED: i32 = 1;
    pub const RESERVED: i32 = 2;
    pub const EXTENDED: i32 = 3;
}

/// `enum AVDOVIMappingMethod`.
pub mod dovi_mapping_method {
    pub const POLYNOMIAL: i32 = 0;
    pub const MMR: i32 = 1;
}

/// `enum AVDOVINLQMethod`.
pub mod dovi_nlq_method {
    pub const NONE: i32 = -1;
    pub const LINEAR_DZ: i32 = 0;
}

/// `AVDOVIDecoderConfigurationRecord` (dovi_meta.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDecoderConfigurationRecord {
    pub dv_version_major: u8,
    pub dv_version_minor: u8,
    pub dv_profile: u8,
    pub dv_level: u8,
    pub rpu_present_flag: u8,
    pub el_present_flag: u8,
    pub bl_present_flag: u8,
    pub dv_bl_signal_compatibility_id: u8,
    pub dv_md_compression: u8,
}

/// `AVDOVIRpuDataHeader` (dovi_meta.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIRpuDataHeader {
    pub rpu_type: u8,
    pub rpu_format: u16,
    pub vdr_rpu_profile: u8,
    pub vdr_rpu_level: u8,
    pub chroma_resampling_explicit_filter_flag: u8,
    pub coef_data_type: u8,
    pub coef_log2_denom: u8,
    pub vdr_rpu_normalized_idc: u8,
    pub bl_video_full_range_flag: u8,
    pub bl_bit_depth: u8,
    pub el_bit_depth: u8,
    pub vdr_bit_depth: u8,
    pub spatial_resampling_filter_flag: u8,
    pub el_spatial_resampling_filter_flag: u8,
    pub disable_residual_flag: u8,
    pub ext_mapping_idc_0_4: u8,
    pub ext_mapping_idc_5_7: u8,
}

/// `AVDOVIReshapingCurve` (dovi_meta.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIReshapingCurve {
    pub num_pivots: u8,
    pub pivots: [u16; AV_DOVI_MAX_PIECES + 1],
    pub mapping_idc: [i32; AV_DOVI_MAX_PIECES],
    pub poly_order: [u8; AV_DOVI_MAX_PIECES],
    pub poly_coef: [[i64; 3]; AV_DOVI_MAX_PIECES],
    pub mmr_order: [u8; AV_DOVI_MAX_PIECES],
    pub mmr_constant: [i64; AV_DOVI_MAX_PIECES],
    pub mmr_coef: [[[i64; 7]; 3]; AV_DOVI_MAX_PIECES],
}

/// `AVDOVINLQParams` (dovi_meta.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVINLQParams {
    pub nlq_offset: u16,
    pub vdr_in_max: u64,
    pub linear_deadzone_slope: u64,
    pub linear_deadzone_threshold: u64,
}

/// `AVDOVIDataMapping` (dovi_meta.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDataMapping {
    pub vdr_rpu_id: u8,
    pub mapping_color_space: u8,
    pub mapping_chroma_format_idc: u8,
    pub curves: [AVDOVIReshapingCurve; 3],
    pub nlq_method_idc: i32,
    pub num_x_partitions: u32,
    pub num_y_partitions: u32,
    pub nlq: [AVDOVINLQParams; 3],
    pub nlq_pivots: [u16; 2],
}

/// `AVDOVIColorMetadata` (dovi_meta.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIColorMetadata {
    pub dm_metadata_id: u8,
    pub scene_refresh_flag: u8,
    pub ycc_to_rgb_matrix: [AVRational; 9],
    pub ycc_to_rgb_offset: [AVRational; 3],
    pub rgb_to_lms_matrix: [AVRational; 9],
    pub signal_eotf: u16,
    pub signal_eotf_param0: u16,
    pub signal_eotf_param1: u16,
    pub signal_eotf_param2: u32,
    pub signal_bit_depth: u8,
    pub signal_color_space: u8,
    pub signal_chroma_format: u8,
    pub signal_full_range_flag: u8,
    pub source_min_pq: u16,
    pub source_max_pq: u16,
    pub source_diagonal: u16,
}

/// `AVDOVIDmLevel1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel1 {
    pub min_pq: u16,
    pub max_pq: u16,
    pub avg_pq: u16,
}

/// `AVDOVIDmLevel2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel2 {
    pub target_max_pq: u16,
    pub trim_slope: u16,
    pub trim_offset: u16,
    pub trim_power: u16,
    pub trim_chroma_weight: u16,
    pub trim_saturation_gain: u16,
    pub ms_weight: i16,
}

/// `AVDOVIDmLevel3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel3 {
    pub min_pq_offset: u16,
    pub max_pq_offset: u16,
    pub avg_pq_offset: u16,
}

/// `AVDOVIDmLevel4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel4 {
    pub anchor_pq: u16,
    pub anchor_power: u16,
}

/// `AVDOVIDmLevel5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel5 {
    pub left_offset: u16,
    pub right_offset: u16,
    pub top_offset: u16,
    pub bottom_offset: u16,
}

/// `AVDOVIDmLevel6`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel6 {
    pub max_luminance: u16,
    pub min_luminance: u16,
    pub max_cll: u16,
    pub max_fall: u16,
}

/// `AVDOVIDmLevel8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel8 {
    pub target_display_index: u8,
    pub trim_slope: u16,
    pub trim_offset: u16,
    pub trim_power: u16,
    pub trim_chroma_weight: u16,
    pub trim_saturation_gain: u16,
    pub ms_weight: u16,
    pub target_mid_contrast: u16,
    pub clip_trim: u16,
    pub saturation_vector_field: [u8; 6],
    pub hue_vector_field: [u8; 6],
}

/// `AVDOVIDmLevel9`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel9 {
    pub source_primary_index: u8,
    pub source_display_primaries: AVColorPrimariesDesc,
}

/// `AVDOVIDmLevel10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel10 {
    pub target_display_index: u8,
    pub target_max_pq: u16,
    pub target_min_pq: u16,
    pub target_primary_index: u8,
    pub target_display_primaries: AVColorPrimariesDesc,
}

/// `AVDOVIDmLevel11`. The deprecated fields are kept unconditionally (the C
/// header guards them with `FF_API_DOVI_L11_INVALID_PROPS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel11 {
    pub content_type: u8,
    pub whitepoint: u8,
    pub reference_mode_flag: u8,
    pub sharpness: u8,
    pub noise_reduction: u8,
    pub mpeg_noise_reduction: u8,
    pub frame_rate_conversion: u8,
    pub brightness: u8,
    pub color: u8,
}

/// `AVDOVIDmLevel254`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel254 {
    pub dm_mode: u8,
    pub dm_version_index: u8,
}

/// `AVDOVIDmLevel255`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmLevel255 {
    pub dm_run_mode: u8,
    pub dm_run_version: u8,
    pub dm_debug: [u8; 4],
}

/// `AVDOVIDmData` (dovi_meta.h). The C payload is a `union`; here every
/// member is a separate field (`l1` .. `l255`), documented above.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDOVIDmData {
    pub level: u8,
    pub l1: AVDOVIDmLevel1,
    pub l2: AVDOVIDmLevel2,
    pub l3: AVDOVIDmLevel3,
    pub l4: AVDOVIDmLevel4,
    pub l5: AVDOVIDmLevel5,
    pub l6: AVDOVIDmLevel6,
    pub l8: AVDOVIDmLevel8,
    pub l9: AVDOVIDmLevel9,
    pub l10: AVDOVIDmLevel10,
    pub l11: AVDOVIDmLevel11,
    pub l254: AVDOVIDmLevel254,
    pub l255: AVDOVIDmLevel255,
}

/// Combined header + mapping + color + extension-block metadata
/// (`AVDOVIMetadata` plus the private `AVDOVIMetadataInternal` payload).
///
/// The private `_metadata_tail_padding` models the tail padding of the
/// `AVDOVIMetadata metadata` member in C's `AVDOVIMetadataInternal`, so the
/// offset fields match the C `offsetof` values (48 / 72 / 5216 / 5412).
#[derive(Debug, Clone, Default)]
#[repr(C)]
pub struct AVDOVIMetadata {
    pub header_offset: usize,
    pub mapping_offset: usize,
    pub color_offset: usize,
    pub ext_block_offset: usize,
    pub ext_block_size: usize,
    pub num_ext_blocks: i32,
    _metadata_tail_padding: [u8; 4],
    pub header: AVDOVIRpuDataHeader,
    pub mapping: AVDOVIDataMapping,
    pub color: AVDOVIColorMetadata,
    pub ext_blocks: [AVDOVIDmData; AV_DOVI_MAX_EXT_BLOCKS],
}

/// `av_dovi_alloc()`.
pub fn av_dovi_alloc(mut size: Option<&mut usize>) -> Option<AVDOVIDecoderConfigurationRecord> {
    let alloc_size = std::mem::size_of::<AVDOVIDecoderConfigurationRecord>();
    let mem = av_mallocz(alloc_size);
    if let Some(size_out) = size.as_mut() {
        **size_out = if mem.is_some() { alloc_size } else { 0 };
    }
    mem?;
    Some(AVDOVIDecoderConfigurationRecord::default())
}

/// `av_dovi_metadata_alloc()`.
pub fn av_dovi_metadata_alloc(mut size: Option<&mut usize>) -> Option<AVDOVIMetadata> {
    let alloc_size = std::mem::size_of::<AVDOVIMetadata>();
    let mem = av_mallocz(alloc_size);
    if let Some(size_out) = size.as_mut() {
        **size_out = if mem.is_some() { alloc_size } else { 0 };
    }
    mem?;
    Some(AVDOVIMetadata {
        header_offset: std::mem::offset_of!(AVDOVIMetadata, header),
        mapping_offset: std::mem::offset_of!(AVDOVIMetadata, mapping),
        color_offset: std::mem::offset_of!(AVDOVIMetadata, color),
        ext_block_offset: std::mem::offset_of!(AVDOVIMetadata, ext_blocks),
        ext_block_size: std::mem::size_of::<AVDOVIDmData>(),
        num_ext_blocks: 0,
        ..AVDOVIMetadata::default()
    })
}

/// `av_dovi_get_header()`.
#[must_use]
pub fn av_dovi_get_header(data: &AVDOVIMetadata) -> &AVDOVIRpuDataHeader {
    &data.header
}

/// Mutable `av_dovi_get_header()`.
pub fn av_dovi_get_header_mut(data: &mut AVDOVIMetadata) -> &mut AVDOVIRpuDataHeader {
    &mut data.header
}

/// `av_dovi_get_mapping()`.
#[must_use]
pub fn av_dovi_get_mapping(data: &AVDOVIMetadata) -> &AVDOVIDataMapping {
    &data.mapping
}

/// Mutable `av_dovi_get_mapping()`.
pub fn av_dovi_get_mapping_mut(data: &mut AVDOVIMetadata) -> &mut AVDOVIDataMapping {
    &mut data.mapping
}

/// `av_dovi_get_color()`.
#[must_use]
pub fn av_dovi_get_color(data: &AVDOVIMetadata) -> &AVDOVIColorMetadata {
    &data.color
}

/// Mutable `av_dovi_get_color()`.
pub fn av_dovi_get_color_mut(data: &mut AVDOVIMetadata) -> &mut AVDOVIColorMetadata {
    &mut data.color
}

/// `av_dovi_get_ext()`: extension block `index`. C does no bounds check; this
/// panics outside `[0, AV_DOVI_MAX_EXT_BLOCKS)`.
#[must_use]
pub fn av_dovi_get_ext(data: &AVDOVIMetadata, index: i32) -> &AVDOVIDmData {
    &data.ext_blocks[index as usize]
}

/// Mutable `av_dovi_get_ext()`.
pub fn av_dovi_get_ext_mut(data: &mut AVDOVIMetadata, index: i32) -> &mut AVDOVIDmData {
    &mut data.ext_blocks[index as usize]
}

/// `av_dovi_find_level()`: first extension block with the given level.
#[must_use]
pub fn av_dovi_find_level(data: &AVDOVIMetadata, level: u8) -> Option<&AVDOVIDmData> {
    let count = data.num_ext_blocks.clamp(0, AV_DOVI_MAX_EXT_BLOCKS as i32);
    for i in 0..count {
        let ext = av_dovi_get_ext(data, i);
        if ext.level == level {
            return Some(ext);
        }
    }
    None
}
