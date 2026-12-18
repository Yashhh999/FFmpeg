//! `dovi_rpu` bitstream filter (`libavcodec/bsf/dovi_rpu.c`) plus the Dolby
//! Vision RPU parser/generator (`libavcodec/dovi_rpudec.c`,
//! `libavcodec/dovi_rpuenc.c`, `libavcodec/dovi_rpu.c`, `dovi_rpu.h`,
//! release/9.1).
//!
//! The filter runs the HEVC or AV1 CBS over every packet, replaces (or
//! strips) the Dolby Vision RPU carried in the last NAL unit (`UNSPEC62`, or
//! the T.35 metadata OBU for AV1), and re-serialises the fragment.  The RPU
//! is parsed into `DOVIContext` state, turned into an `AVDOVIMetadata`
//! snapshot (`ff_dovi_get_metadata`) and regenerated from it
//! (`ff_dovi_rpu_generate`), which canonicalises the payload and may reuse
//! the previous frame's data mapping when metadata compression is enabled.
//!
//! Options (constructor arguments, same defaults as the C `AVOption`s):
//! * `strip` - drop the RPU instead of rewriting it (default off);
//! * `compression` - metadata compression mode, `AV_DOVI_COMPRESSION_*`
//!   (default `LIMITED`).
//!
//! Interface note: [`rustmpeg_codec_core::codec_par::AVCodecParameters`] has
//! no `coded_side_data` field, so the `AV_PKT_DATA_DOVI_CONF` record (as
//! demuxed from an MP4 `dvcC` box) is supplied through
//! [`DoviRpuBsf::coded_side_data`] before `init`.  The resulting `par_out`
//! side data and extradata are readable through
//! [`DoviRpuBsf::coded_side_data_out`] and [`DoviRpuBsf::extradata_out`].
//!
//! Documented limits: the AV1 path only re-serialises the ITU-T T.35
//! metadata OBU (every other OBU is carried through verbatim, which is
//! byte-identical to the C CBS round trip for valid streams with size
//! fields); HEVC uses the local `h265_cbs` subset, whose round trip is
//! byte-identical for valid streams.  `ff_dovi_attach_side_data` has no
//! counterpart here because the shared trait only deals in packets.

// The C code relies on implicit integer narrowing all over (uint8_t/uint16_t
// struct fields), so the cast lints are not useful for this literal port.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::derivable_impls,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::struct_field_names,
    clippy::too_many_lines
)]

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AV1, AV_CODEC_ID_H264, AV_CODEC_ID_HEVC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket, AVRational,
    error::{AVERROR_BUG, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror},
};

use crate::av1_cbs;
use crate::h265_cbs::{H265Cbs, H265Fragment};
use crate::{get_side_data, packet_with_data, remove_side_data_typed};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// `DOVI_MAX_DM_ID` (`dovi_rpu.h`).
pub const DOVI_MAX_DM_ID: usize = 15;
/// `AV_DOVI_MAX_PIECES` (`libavutil/dovi_meta.h`).
pub const AV_DOVI_MAX_PIECES: usize = 8;
/// `AV_DOVI_MAX_EXT_BLOCKS`.
pub const AV_DOVI_MAX_EXT_BLOCKS: usize = 32;
/// Size of `AVDOVIDecoderConfigurationRecord`.
pub const DOVI_CONF_SIZE: usize = 9;

/// `AV_DOVI_COMPRESSION_*` (`libavutil/dovi_meta.h`).
pub const AV_DOVI_COMPRESSION_NONE: i32 = 0;
pub const AV_DOVI_COMPRESSION_LIMITED: i32 = 1;
pub const AV_DOVI_COMPRESSION_RESERVED: i32 = 2;
pub const AV_DOVI_COMPRESSION_EXTENDED: i32 = 3;

/// `FF_DOVI_*` generation flags (`dovi_rpu.h`).
pub const FF_DOVI_WRAP_NAL: i32 = 1 << 0;
pub const FF_DOVI_WRAP_T35: i32 = 1 << 1;
pub const FF_DOVI_COMPRESS_RPU: i32 = 1 << 2;
/// `FF_DOVI_AUTOMATIC`.
pub const FF_DOVI_AUTOMATIC: i32 = -1;

/// `AV_EF_*` error recognition flags (`libavutil/error.h`).
pub const AV_EF_CRCCHECK: i32 = 1 << 0;
pub const AV_EF_EXPLODE: i32 = 1 << 3;
pub const AV_EF_CAREFUL: i32 = 1 << 16;
pub const AV_EF_COMPLIANT: i32 = 1 << 17;
pub const AV_EF_AGGRESSIVE: i32 = 1 << 18;

/// `AV_DOVI_MAPPING_*`.
pub const AV_DOVI_MAPPING_POLYNOMIAL: i32 = 0;
pub const AV_DOVI_MAPPING_MMR: i32 = 1;

/// `AV_DOVI_NLQ_*`.
pub const AV_DOVI_NLQ_NONE: i32 = -1;
pub const AV_DOVI_NLQ_LINEAR_DZ: i32 = 0;

/// `RPU_COEFF_*`.
const RPU_COEFF_FIXED: u8 = 0;
const RPU_COEFF_FLOAT: u8 = 1;

/// Packet side data types (`libavcodec/packet.h`).
pub const AV_PKT_DATA_DOVI_CONF: i32 = 29;

/// `ITU_T_T35_COUNTRY_CODE_US` / `ITU_T_T35_PROVIDER_CODE_DOLBY`.
const ITU_T_T35_COUNTRY_CODE_US: u8 = 0xB5;
const ITU_T_T35_PROVIDER_CODE_DOLBY: u16 = 0x003B;
const ITU_T_T35_PROVIDER_ORIENTED_CODE_DOVI: u32 = 0x800;

/// HEVC NAL unit types used by the filter (`libavcodec/hevc/hevc.h`).
const HEVC_NAL_UNSPEC62: u32 = 62;
const HEVC_NAL_UNSPEC63: u32 = 63;

/// `AV_PKT_FLAG_KEY`.
const AV_PKT_FLAG_KEY: i32 = 0x0001;

/// `FF_COMPLIANCE_*` (`libavcodec/defs.h`).
const FF_COMPLIANCE_STRICT: i32 = 1;
const FF_COMPLIANCE_NORMAL: i32 = 0;
const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;
const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

/// `AVCOL_SPC_*` / `AVCOL_PRI_*` / `AVCOL_TRC_*` values used by the config
/// generation (`libavutil/pixfmt.h`).
const AVCOL_SPC_BT709: i32 = 1;
const AVCOL_SPC_UNSPECIFIED: i32 = 2;
const AVCOL_SPC_BT2020_NCL: i32 = 9;
const AVCOL_SPC_IPT_C2: i32 = 15;
const AVCOL_PRI_BT709: i32 = 1;
const AVCOL_PRI_BT2020: i32 = 9;
const AVCOL_TRC_BT709: i32 = 1;
const AVCOL_TRC_UNSPECIFIED: i32 = 2;
const AVCOL_TRC_SMPTE2084: i32 = 16;
const AVCOL_TRC_ARIB_STD_B67: i32 = 18;

/// `AV_PIX_FMT_YUV420P` / `AV_PIX_FMT_YUV420P10` (LE on this platform,
/// `libavutil/pixfmt.h`).
const AV_PIX_FMT_YUV420P: i32 = 0;
const AV_PIX_FMT_YUV420P10: i32 = 62;

// ---------------------------------------------------------------------------
// Dolby Vision metadata structures (`libavutil/dovi_meta.h`)
// ---------------------------------------------------------------------------

/// `AVDOVIDecoderConfigurationRecord`: nine packed bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoviDecoderConfigurationRecord {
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

impl DoviDecoderConfigurationRecord {
    /// Reads the record from nine bytes (short input zero-fills the tail,
    /// like C reading a padded struct).
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        Self {
            dv_version_major: b(0),
            dv_version_minor: b(1),
            dv_profile: b(2),
            dv_level: b(3),
            rpu_present_flag: b(4),
            el_present_flag: b(5),
            bl_present_flag: b(6),
            dv_bl_signal_compatibility_id: b(7),
            dv_md_compression: b(8),
        }
    }

    /// Serialises the record to nine bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; DOVI_CONF_SIZE] {
        [
            self.dv_version_major,
            self.dv_version_minor,
            self.dv_profile,
            self.dv_level,
            self.rpu_present_flag,
            self.el_present_flag,
            self.bl_present_flag,
            self.dv_bl_signal_compatibility_id,
            self.dv_md_compression,
        ]
    }
}

/// `AVDOVIRpuDataHeader`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviRpuDataHeader {
    rpu_type: u8,
    rpu_format: u16,
    vdr_rpu_profile: u8,
    vdr_rpu_level: u8,
    chroma_resampling_explicit_filter_flag: u8,
    coef_data_type: u8,
    coef_log2_denom: u8,
    vdr_rpu_normalized_idc: u8,
    bl_video_full_range_flag: u8,
    bl_bit_depth: u8,
    el_bit_depth: u8,
    vdr_bit_depth: u8,
    spatial_resampling_filter_flag: u8,
    el_spatial_resampling_filter_flag: u8,
    disable_residual_flag: u8,
    ext_mapping_idc_0_4: u8,
    ext_mapping_idc_5_7: u8,
}

/// `AVDOVINLQParams`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviNlqParams {
    nlq_offset: u16,
    vdr_in_max: u64,
    linear_deadzone_slope: u64,
    linear_deadzone_threshold: u64,
}

/// `AVDOVIReshapingCurve`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DoviReshapingCurve {
    num_pivots: u8,
    pivots: [u16; AV_DOVI_MAX_PIECES + 1],
    mapping_idc: [i32; AV_DOVI_MAX_PIECES],
    poly_order: [u8; AV_DOVI_MAX_PIECES],
    poly_coef: [[i64; 3]; AV_DOVI_MAX_PIECES],
    mmr_order: [u8; AV_DOVI_MAX_PIECES],
    mmr_constant: [i64; AV_DOVI_MAX_PIECES],
    mmr_coef: [[[i64; 7]; 3]; AV_DOVI_MAX_PIECES],
}

impl Default for DoviReshapingCurve {
    fn default() -> Self {
        Self {
            num_pivots: 0,
            pivots: [0; AV_DOVI_MAX_PIECES + 1],
            mapping_idc: [0; AV_DOVI_MAX_PIECES],
            poly_order: [0; AV_DOVI_MAX_PIECES],
            poly_coef: [[0; 3]; AV_DOVI_MAX_PIECES],
            mmr_order: [0; AV_DOVI_MAX_PIECES],
            mmr_constant: [0; AV_DOVI_MAX_PIECES],
            mmr_coef: [[[0; 7]; 3]; AV_DOVI_MAX_PIECES],
        }
    }
}

/// `AVDOVIDataMapping`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DoviDataMapping {
    vdr_rpu_id: u8,
    mapping_color_space: u8,
    mapping_chroma_format_idc: u8,
    curves: [DoviReshapingCurve; 3],
    nlq_method_idc: i32,
    num_x_partitions: u32,
    num_y_partitions: u32,
    nlq: [DoviNlqParams; 3],
    nlq_pivots: [u16; 2],
}

impl Default for DoviDataMapping {
    fn default() -> Self {
        Self {
            vdr_rpu_id: 0,
            mapping_color_space: 0,
            mapping_chroma_format_idc: 0,
            curves: [
                DoviReshapingCurve::default(),
                DoviReshapingCurve::default(),
                DoviReshapingCurve::default(),
            ],
            // C: av_refstruct_allocz leaves the enum at 0 (= LINEAR_DZ).
            nlq_method_idc: 0,
            num_x_partitions: 0,
            num_y_partitions: 0,
            nlq: [
                DoviNlqParams::default(),
                DoviNlqParams::default(),
                DoviNlqParams::default(),
            ],
            nlq_pivots: [0; 2],
        }
    }
}

/// `AVDOVIColorMetadata`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DoviColorMetadata {
    dm_metadata_id: u8,
    scene_refresh_flag: u8,
    ycc_to_rgb_matrix: [AVRational; 9],
    ycc_to_rgb_offset: [AVRational; 3],
    rgb_to_lms_matrix: [AVRational; 9],
    signal_eotf: u16,
    signal_eotf_param0: u16,
    signal_eotf_param1: u16,
    signal_eotf_param2: u32,
    signal_bit_depth: u8,
    signal_color_space: u8,
    signal_chroma_format: u8,
    signal_full_range_flag: u8,
    source_min_pq: u16,
    source_max_pq: u16,
    source_diagonal: u16,
}

impl Default for DoviColorMetadata {
    fn default() -> Self {
        Self {
            dm_metadata_id: 0,
            scene_refresh_flag: 0,
            ycc_to_rgb_matrix: [AVRational::default(); 9],
            ycc_to_rgb_offset: [AVRational::default(); 3],
            rgb_to_lms_matrix: [AVRational::default(); 9],
            signal_eotf: 0,
            signal_eotf_param0: 0,
            signal_eotf_param1: 0,
            signal_eotf_param2: 0,
            signal_bit_depth: 0,
            signal_color_space: 0,
            signal_chroma_format: 0,
            signal_full_range_flag: 0,
            source_min_pq: 0,
            source_max_pq: 0,
            source_diagonal: 0,
        }
    }
}

/// `ff_dovi_color_default` (`libavcodec/dovi_rpu.c`).
fn dovi_color_default() -> DoviColorMetadata {
    DoviColorMetadata {
        dm_metadata_id: 0,
        scene_refresh_flag: 0,
        ycc_to_rgb_matrix: [
            AVRational::new(9575, 8192),
            AVRational::new(0, 8192),
            AVRational::new(14742, 8192),
            AVRational::new(9575, 8192),
            AVRational::new(1754, 8192),
            AVRational::new(4383, 8192),
            AVRational::new(9575, 8192),
            AVRational::new(17372, 8192),
            AVRational::new(0, 8192),
        ],
        ycc_to_rgb_offset: [
            AVRational::new(1, 4),
            AVRational::new(2, 1),
            AVRational::new(2, 1),
        ],
        rgb_to_lms_matrix: [
            AVRational::new(5845, 16384),
            AVRational::new(9702, 16384),
            AVRational::new(837, 16384),
            AVRational::new(2568, 16384),
            AVRational::new(12256, 16384),
            AVRational::new(1561, 16384),
            AVRational::new(0, 16384),
            AVRational::new(679, 16384),
            AVRational::new(15705, 16384),
        ],
        signal_eotf: 39322,
        signal_eotf_param0: 15867,
        signal_eotf_param1: 228,
        signal_eotf_param2: 1_383_604,
        signal_bit_depth: 14,
        signal_color_space: 0,
        signal_chroma_format: 0,
        signal_full_range_flag: 1,
        source_min_pq: 62,
        source_max_pq: 3696,
        source_diagonal: 42,
    }
}

// ---- DM extension block payloads (AVDOVIDmLevel*) ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel1 {
    min_pq: u16,
    max_pq: u16,
    avg_pq: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel2 {
    target_max_pq: u16,
    trim_slope: u16,
    trim_offset: u16,
    trim_power: u16,
    trim_chroma_weight: u16,
    trim_saturation_gain: u16,
    ms_weight: i16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel3 {
    min_pq_offset: u16,
    max_pq_offset: u16,
    avg_pq_offset: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel4 {
    anchor_pq: u16,
    anchor_power: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel5 {
    left_offset: u16,
    right_offset: u16,
    top_offset: u16,
    bottom_offset: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel6 {
    max_luminance: u16,
    min_luminance: u16,
    max_cll: u16,
    max_fall: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel8 {
    target_display_index: u8,
    trim_slope: u16,
    trim_offset: u16,
    trim_power: u16,
    trim_chroma_weight: u16,
    trim_saturation_gain: u16,
    ms_weight: u16,
    target_mid_contrast: u16,
    clip_trim: u16,
    saturation_vector_field: [u8; 6],
    hue_vector_field: [u8; 6],
}

/// `AVCIExy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CieXy {
    x: AVRational,
    y: AVRational,
}

/// `AVColorPrimariesDesc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ColorPrimariesDesc {
    prim: [CieXy; 3], // r, g, b
    wp: CieXy,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel9 {
    source_primary_index: u8,
    source_display_primaries: ColorPrimariesDesc,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel10 {
    target_display_index: u8,
    target_max_pq: u16,
    target_min_pq: u16,
    target_primary_index: u8,
    target_display_primaries: ColorPrimariesDesc,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel11 {
    content_type: u8,
    whitepoint: u8,
    reference_mode_flag: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel254 {
    dm_mode: u8,
    dm_version_index: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmLevel255 {
    dm_run_mode: u8,
    dm_run_version: u8,
    dm_debug: [u8; 4],
}

/// `AVDOVIDmData`: the union is flattened into all level fields (unused
/// fields stay zero, so whole-struct equality matches the C `memcmp` of the
/// zero-initialised union).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoviDmData {
    level: u8,
    l1: DoviDmLevel1,
    l2: DoviDmLevel2,
    l3: DoviDmLevel3,
    l4: DoviDmLevel4,
    l5: DoviDmLevel5,
    l6: DoviDmLevel6,
    l8: DoviDmLevel8,
    l9: DoviDmLevel9,
    l10: DoviDmLevel10,
    l11: DoviDmLevel11,
    l254: DoviDmLevel254,
    l255: DoviDmLevel255,
}

/// `DOVIExt`: static and dynamic extension block arrays.
#[derive(Clone, Debug, Default)]
struct DoviExt {
    dm_static: Vec<DoviDmData>,
    dm_dynamic: Vec<DoviDmData>,
    num_static: usize,
    num_dynamic: usize,
}

impl DoviExt {
    fn new() -> Self {
        Self {
            dm_static: vec![DoviDmData::default(); 7],
            dm_dynamic: vec![DoviDmData::default(); 25],
            num_static: 0,
            num_dynamic: 0,
        }
    }
}

/// `AVDOVIMetadata` snapshot: the parts [`get_metadata`] copies out.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DoviMetadata {
    header: DoviRpuDataHeader,
    mapping: DoviDataMapping,
    color: DoviColorMetadata,
    ext_blocks: Vec<DoviDmData>,
}

/// `ff_dovi_rpu_extension_is_static`.
fn dovi_rpu_extension_is_static(level: u8) -> bool {
    matches!(level, 6 | 10 | 32 | 254 | 255)
}

// ---------------------------------------------------------------------------
// RPU context (`DOVIContext`)
// ---------------------------------------------------------------------------

/// `DOVIContext` runtime state.
#[derive(Clone, Debug, Default)]
struct DoviContext {
    /// Tri-state enable; only used by the configuration generator.
    enable: i32,
    /// Currently active config record, or all-zero for none.
    cfg: DoviDecoderConfigurationRecord,
    /// Currently active RPU data header.
    header: DoviRpuDataHeader,
    /// `s->mapping`: index into `vdr`, or `None`.
    mapping_id: Option<usize>,
    /// `s->color`: current colour metadata (default or `dm`).
    color: Option<DoviColorMetadata>,
    /// `s->dm`: stored DM level-0 metadata.
    dm: Option<DoviColorMetadata>,
    /// `s->vdr`: data mappings by RPU id.
    vdr: [Option<DoviDataMapping>; DOVI_MAX_DM_ID + 1],
    /// `s->ext_blocks`.
    ext_blocks: Option<DoviExt>,
}

impl DoviContext {
    /// `ff_dovi_ctx_unref`: resets everything but the logging context.
    fn ctx_unref(&mut self) {
        *self = Self::default();
    }

    /// `ff_dovi_ctx_flush`: resets per-frame state, preserving the stream
    /// configuration.
    fn ctx_flush(&mut self) {
        let cfg = self.cfg;
        *self = Self {
            cfg,
            ..Default::default()
        };
    }

    /// `ff_dovi_get_metadata`: snapshot of the current state, `None` when
    /// incomplete.
    fn get_metadata(&self) -> Option<DoviMetadata> {
        let mapping_id = self.mapping_id?;
        let mapping = self.vdr[mapping_id].as_ref()?;
        let color = self.color.as_ref()?;

        let mut ext_blocks = Vec::new();
        if let Some(ext) = &self.ext_blocks {
            for i in 0..ext.num_static {
                ext_blocks.push(ext.dm_static[i]);
            }
            for i in 0..ext.num_dynamic {
                ext_blocks.push(ext.dm_dynamic[i]);
            }
        }

        Some(DoviMetadata {
            header: self.header,
            mapping: mapping.clone(),
            color: color.clone(),
            ext_blocks,
        })
    }
}

/// `ff_dovi_guess_profile_hevc`.
fn dovi_guess_profile_hevc(hdr: &DoviRpuDataHeader) -> i32 {
    match hdr.vdr_rpu_profile {
        0 => {
            if hdr.bl_video_full_range_flag != 0 {
                return 5;
            }
        }
        1 => {
            if hdr.el_spatial_resampling_filter_flag != 0 && hdr.disable_residual_flag == 0 {
                if hdr.vdr_bit_depth == 12 {
                    return 7;
                }
                return 4;
            }
            return 8;
        }
        _ => {}
    }
    0
}

/// `av_clip_uint16`.
fn av_clip_uint16(a: i32) -> u16 {
    if a < 0 {
        0
    } else if a > 0xFFFF {
        0xFFFF
    } else {
        a as u16
    }
}

/// `get_ue_coef`: unsigned coefficient (fixed or float representation).
fn get_ue_coef(gb: &mut GetBitContext, hdr: &DoviRpuDataHeader) -> u64 {
    match hdr.coef_data_type {
        RPU_COEFF_FIXED => {
            let ipart = u64::from(rustmpeg_bitstream::golomb::get_ue_golomb_long(gb));
            let fpart = u64::from(gb.get_bits_long(i32::from(hdr.coef_log2_denom)));
            (ipart << hdr.coef_log2_denom) | fpart
        }
        RPU_COEFF_FLOAT => {
            let fpart = gb.get_bits_long(32);
            let v = f32::from_bits(fpart) * ((1i64 << hdr.coef_log2_denom) as f32);
            v as i64 as u64
        }
        _ => 0,
    }
}

/// `get_se_coef`: signed coefficient (fixed or float representation).
fn get_se_coef(gb: &mut GetBitContext, hdr: &DoviRpuDataHeader) -> i64 {
    match hdr.coef_data_type {
        RPU_COEFF_FIXED => {
            let ipart = i64::from(rustmpeg_bitstream::golomb::get_se_golomb_long(gb));
            let fpart = i64::from(gb.get_bits_long(i32::from(hdr.coef_log2_denom)));
            (ipart * (1i64 << hdr.coef_log2_denom)) | fpart
        }
        RPU_COEFF_FLOAT => {
            let fpart = gb.get_bits_long(32);
            let v = f32::from_bits(fpart) * ((1i64 << hdr.coef_log2_denom) as f32);
            v as i64
        }
        _ => 0,
    }
}

/// `get_variable_bits`.
fn get_variable_bits(gb: &mut GetBitContext, n: i32) -> u32 {
    let mut value = gb.get_bits(n);
    let mut read_more = gb.get_bits1();
    while read_more != 0 {
        // C unsigned arithmetic wraps.
        value = value.wrapping_add(1) << n;
        value |= gb.get_bits(n);
        read_more = gb.get_bits1();
    }
    value
}

/// `get_cie_xy`.
fn get_cie_xy(gb: &mut GetBitContext) -> CieXy {
    const DENOM: i32 = 32767;
    CieXy {
        x: AVRational::new(gb.get_sbits(16), DENOM),
        y: AVRational::new(gb.get_sbits(16), DENOM),
    }
}

// ---------------------------------------------------------------------------
// RPU parsing (`ff_dovi_rpu_parse`, dovi_rpudec.c)
// ---------------------------------------------------------------------------

macro_rules! validate {
    ($self:ident, $var:expr, $min:expr, $max:expr) => {{
        let v = $var;
        if v < $min || v > $max {
            $self.ctx_unref();
            return Err(AVERROR_INVALIDDATA);
        }
    }};
}

/// `parse_ext_v1`.
fn parse_ext_v1(gb: &mut GetBitContext, dm: &mut DoviDmData) -> Result<(), i32> {
    match dm.level {
        1 => {
            dm.l1.min_pq = gb.get_bits(12) as u16;
            dm.l1.max_pq = gb.get_bits(12) as u16;
            dm.l1.avg_pq = gb.get_bits(12) as u16;
        }
        2 => {
            dm.l2.target_max_pq = gb.get_bits(12) as u16;
            dm.l2.trim_slope = gb.get_bits(12) as u16;
            dm.l2.trim_offset = gb.get_bits(12) as u16;
            dm.l2.trim_power = gb.get_bits(12) as u16;
            dm.l2.trim_chroma_weight = gb.get_bits(12) as u16;
            dm.l2.trim_saturation_gain = gb.get_bits(12) as u16;
            dm.l2.ms_weight = gb.get_sbits(13) as i16;
            if !(-1..=4095).contains(&i32::from(dm.l2.ms_weight)) {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        4 => {
            dm.l4.anchor_pq = gb.get_bits(12) as u16;
            dm.l4.anchor_power = gb.get_bits(12) as u16;
        }
        5 => {
            dm.l5.left_offset = gb.get_bits(13) as u16;
            dm.l5.right_offset = gb.get_bits(13) as u16;
            dm.l5.top_offset = gb.get_bits(13) as u16;
            dm.l5.bottom_offset = gb.get_bits(13) as u16;
        }
        6 => {
            dm.l6.max_luminance = gb.get_bits(16) as u16;
            dm.l6.min_luminance = gb.get_bits(16) as u16;
            dm.l6.max_cll = gb.get_bits(16) as u16;
            dm.l6.max_fall = gb.get_bits(16) as u16;
        }
        255 => {
            dm.l255.dm_run_mode = gb.get_bits(8) as u8;
            dm.l255.dm_run_version = gb.get_bits(8) as u8;
            for i in 0..4 {
                dm.l255.dm_debug[i] = gb.get_bits(8) as u8;
            }
        }
        _ => {}
    }
    Ok(())
}

/// `parse_ext_v2`.
fn parse_ext_v2(
    gb: &mut GetBitContext,
    dm: &mut DoviDmData,
    ext_block_length: i32,
) -> Result<(), i32> {
    match dm.level {
        3 => {
            dm.l3.min_pq_offset = gb.get_bits(12) as u16;
            dm.l3.max_pq_offset = gb.get_bits(12) as u16;
            dm.l3.avg_pq_offset = gb.get_bits(12) as u16;
        }
        8 => {
            dm.l8.target_display_index = gb.get_bits(8) as u8;
            dm.l8.trim_slope = gb.get_bits(12) as u16;
            dm.l8.trim_offset = gb.get_bits(12) as u16;
            dm.l8.trim_power = gb.get_bits(12) as u16;
            dm.l8.trim_chroma_weight = gb.get_bits(12) as u16;
            dm.l8.trim_saturation_gain = gb.get_bits(12) as u16;
            dm.l8.ms_weight = gb.get_bits(12) as u16;
            if ext_block_length < 12 {
                return Ok(());
            }
            dm.l8.target_mid_contrast = gb.get_bits(12) as u16;
            if ext_block_length < 13 {
                return Ok(());
            }
            dm.l8.clip_trim = gb.get_bits(12) as u16;
            if ext_block_length < 19 {
                return Ok(());
            }
            for i in 0..6 {
                dm.l8.saturation_vector_field[i] = gb.get_bits(8) as u8;
            }
            if ext_block_length < 25 {
                return Ok(());
            }
            for i in 0..6 {
                dm.l8.hue_vector_field[i] = gb.get_bits(8) as u8;
            }
        }
        9 => {
            dm.l9.source_primary_index = gb.get_bits(8) as u8;
            if ext_block_length < 17 {
                return Ok(());
            }
            dm.l9.source_display_primaries.prim[0] = get_cie_xy(gb);
            dm.l9.source_display_primaries.prim[1] = get_cie_xy(gb);
            dm.l9.source_display_primaries.prim[2] = get_cie_xy(gb);
            dm.l9.source_display_primaries.wp = get_cie_xy(gb);
        }
        10 => {
            dm.l10.target_display_index = gb.get_bits(8) as u8;
            dm.l10.target_max_pq = gb.get_bits(12) as u16;
            dm.l10.target_min_pq = gb.get_bits(12) as u16;
            dm.l10.target_primary_index = gb.get_bits(8) as u8;
            if ext_block_length < 21 {
                return Ok(());
            }
            dm.l10.target_display_primaries.prim[0] = get_cie_xy(gb);
            dm.l10.target_display_primaries.prim[1] = get_cie_xy(gb);
            dm.l10.target_display_primaries.prim[2] = get_cie_xy(gb);
            dm.l10.target_display_primaries.wp = get_cie_xy(gb);
        }
        11 => {
            dm.l11.content_type = gb.get_bits(8) as u8;
            dm.l11.whitepoint = gb.get_bits(4) as u8;
            dm.l11.reference_mode_flag = gb.get_bits1() as u8;
            gb.skip_bits(3); // reserved
            gb.skip_bits(8); // reserved
            gb.skip_bits(8); // reserved
        }
        254 => {
            dm.l254.dm_mode = gb.get_bits(8) as u8;
            dm.l254.dm_version_index = gb.get_bits(8) as u8;
        }
        _ => {}
    }
    Ok(())
}

/// `parse_ext_blocks`: `compression` is `dm_compression`.
fn parse_ext_blocks(
    ext_blocks: &mut Option<DoviExt>,
    gb: &mut GetBitContext,
    ver: i32,
    compression: u8,
    err_recognition: i32,
) -> Result<(), i32> {
    let mut num_ext_blocks = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
    gb.align_get_bits();

    if num_ext_blocks != 0 && ext_blocks.is_none() {
        *ext_blocks = Some(DoviExt::new());
    }

    while num_ext_blocks > 0 {
        num_ext_blocks -= 1;
        let ext_block_length = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
        let level = gb.get_bits(8) as u8;
        let start_pos = gb.get_bits_count();

        let ext = ext_blocks.as_mut().expect("allocated above");
        let dummy = DoviDmData::default();
        let mut dummy_slot = dummy;
        let dm: &mut DoviDmData;
        if dovi_rpu_extension_is_static(level) {
            if compression != 0 {
                // "Compressed DM RPU contains static extension block level"
                if err_recognition & (AV_EF_AGGRESSIVE | AV_EF_EXPLODE) != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                dm = &mut dummy_slot;
            } else {
                if ext.num_static >= 7 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let idx = ext.num_static;
                ext.num_static += 1;
                dm = &mut ext.dm_static[idx];
            }
        } else {
            if ext.num_dynamic >= 25 {
                return Err(AVERROR_INVALIDDATA);
            }
            let idx = ext.num_dynamic;
            ext.num_dynamic += 1;
            dm = &mut ext.dm_dynamic[idx];
        }

        *dm = DoviDmData::default();
        dm.level = level;
        match ver {
            1 => parse_ext_v1(gb, dm)?,
            2 => parse_ext_v2(gb, dm, ext_block_length)?,
            _ => {}
        }

        let parsed_bits = gb.get_bits_count() - start_pos;
        if parsed_bits > ext_block_length.wrapping_mul(8) {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits(ext_block_length.wrapping_mul(8) - parsed_bits);
    }

    Ok(())
}

impl DoviContext {
    /// `ff_dovi_rpu_parse`.
    fn rpu_parse(&mut self, rpu_in: &[u8], err_recognition: i32) -> Result<(), i32> {
        let compression: u8 = if self.cfg.dv_profile != 0 {
            self.cfg.dv_md_compression
        } else {
            0
        };

        if rpu_in.len() < 5 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut owned: Vec<u8> = Vec::new();
        let mut rpu: &[u8] = rpu_in;
        let mut rpu_size: usize = rpu_in.len();

        // Container.
        if self.cfg.dv_profile == 10 {
            // DV inside AV1: fixed EMDF container skeleton.
            let mut gb = GetBitContext::init_get_bits(rpu);
            let emdf_header = gb.get_bits(27);
            validate!(self, emdf_header, 0x01be_6841, 0x01be_6841);
            let emdf_payload_size = get_variable_bits(&mut gb, 8);
            validate!(self, emdf_payload_size, 6, 512);
            // C: unsigned compare against get_bits_left(); a negative value
            // converts to a huge unsigned and passes.
            if emdf_payload_size.wrapping_mul(8) > gb.bits_left() as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..emdf_payload_size {
                owned.push(gb.get_bits(8) as u8);
            }
            rpu = &owned;
            rpu_size = emdf_payload_size as usize;
            let emdf_protection = gb.get_bits(5 + 12);
            validate!(self, emdf_protection, 0x400, 0x400);
        } else {
            // NAL unit with prefix and trailing zeroes.
            validate!(self, rpu[0], 25, 25);
            rpu = &rpu[1..];
            rpu_size -= 1;
            while rpu_size > 0 && rpu[rpu_size - 1] == 0 {
                rpu_size -= 1;
            }
        }

        let mut gb = GetBitContext::init_get_bits(&rpu[..rpu_size]);

        // RPU header.
        let rpu_type = gb.get_bits(6) as u8;
        if rpu_type != 2 {
            // "Unrecognized RPU type, ignoring"
            return Ok(());
        }

        self.header.rpu_type = rpu_type;
        self.header.rpu_format = gb.get_bits(11) as u16;

        // Values specific to RPU type 2.
        self.header.vdr_rpu_profile = gb.get_bits(4) as u8;
        self.header.vdr_rpu_level = gb.get_bits(4) as u8;

        let vdr_seq_info_present = gb.get_bits1();
        if vdr_seq_info_present != 0 {
            self.header.chroma_resampling_explicit_filter_flag = gb.get_bits1() as u8;
            self.header.coef_data_type = gb.get_bits(2) as u8;
            validate!(
                self,
                self.header.coef_data_type,
                RPU_COEFF_FIXED,
                RPU_COEFF_FLOAT
            );
            match self.header.coef_data_type {
                RPU_COEFF_FIXED => {
                    let v = rustmpeg_bitstream::golomb::get_ue_golomb(&mut gb);
                    self.header.coef_log2_denom = match v {
                        Ok(v) => v as u8,
                        Err(e) => e as u8,
                    };
                    validate!(self, self.header.coef_log2_denom, 13, 32);
                }
                _ => {
                    self.header.coef_log2_denom = 32;
                }
            }

            self.header.vdr_rpu_normalized_idc = gb.get_bits(2) as u8;
            self.header.bl_video_full_range_flag = gb.get_bits1() as u8;

            if self.header.rpu_format & 0x700 == 0 {
                let bl_bit_depth_minus8 = rustmpeg_bitstream::golomb::get_ue_golomb_31(&mut gb);
                let el_bit_depth_minus8 =
                    rustmpeg_bitstream::golomb::get_ue_golomb_long(&mut gb) as i32;
                let vdr_bit_depth_minus8 = rustmpeg_bitstream::golomb::get_ue_golomb_31(&mut gb);
                let ext_mapping_idc = el_bit_depth_minus8 >> 8;
                let el_bit_depth_minus8 = el_bit_depth_minus8 & 0xFF;
                validate!(self, bl_bit_depth_minus8, 0, 8);
                validate!(self, el_bit_depth_minus8, 0, 8);
                validate!(self, ext_mapping_idc, 0, 0xFF);
                validate!(self, vdr_bit_depth_minus8, 0, 8);
                self.header.bl_bit_depth = (bl_bit_depth_minus8 + 8) as u8;
                self.header.el_bit_depth = (el_bit_depth_minus8 + 8) as u8;
                self.header.ext_mapping_idc_0_4 = (ext_mapping_idc & 0x1f) as u8;
                self.header.ext_mapping_idc_5_7 = (ext_mapping_idc >> 5) as u8;
                self.header.vdr_bit_depth = (vdr_bit_depth_minus8 + 8) as u8;
                self.header.spatial_resampling_filter_flag = gb.get_bits1() as u8;
                let dm_compression = gb.get_bits(3) as u8;
                self.header.el_spatial_resampling_filter_flag = gb.get_bits1() as u8;
                self.header.disable_residual_flag = gb.get_bits1() as u8;

                // Continue in the common tail with dm_compression in scope.
                return self.rpu_parse_tail(
                    &mut gb,
                    rpu,
                    dm_compression,
                    compression,
                    err_recognition,
                );
            }
            // "Unsupported RPU format"
            self.ctx_unref();
            return Err(AVERROR_PATCHWELCOME);
        }

        // "Missing RPU VDR sequence info"
        self.ctx_unref();
        Err(AVERROR_PATCHWELCOME)
    }

    /// The remainder of `ff_dovi_rpu_parse` after the RPU header.
    fn rpu_parse_tail(
        &mut self,
        gb: &mut GetBitContext,
        rpu: &[u8],
        dm_compression: u8,
        compression: u8,
        err_recognition: i32,
    ) -> Result<(), i32> {
        let vdr_dm_metadata_present = gb.get_bits1();
        if dm_compression > 1 {
            // "Dynamic metadata compression is not yet implemented"
            return Err(AVERROR_PATCHWELCOME);
        } else if dm_compression != 0 && vdr_dm_metadata_present == 0 {
            // "Nonzero DM metadata compression method but no DM metadata
            // present"
            return Err(AVERROR_INVALIDDATA);
        }

        let use_prev_vdr_rpu = gb.get_bits1();
        let use_nlq = self.header.rpu_format & 0x700 == 0 && self.header.disable_residual_flag == 0;

        let profile = if self.cfg.dv_profile != 0 {
            i32::from(self.cfg.dv_profile)
        } else {
            dovi_guess_profile_hevc(&self.header)
        };
        if profile == 5 && use_nlq {
            // "Profile 5 RPUs should not use NLQ"
            self.ctx_unref();
            return Err(AVERROR_INVALIDDATA);
        }

        if err_recognition & (AV_EF_COMPLIANT | AV_EF_CAREFUL) != 0 {
            if profile < 8 && compression != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if use_prev_vdr_rpu != 0 && compression == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if dm_compression != 0 && compression == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if use_prev_vdr_rpu != 0 {
            let mut prev_vdr_rpu_id = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
            validate!(self, prev_vdr_rpu_id, 0, DOVI_MAX_DM_ID as i32);
            if self.vdr[prev_vdr_rpu_id as usize].is_none() {
                prev_vdr_rpu_id = 0;
            }
            if self.vdr[prev_vdr_rpu_id as usize].is_none() {
                // "Unknown previous RPU ID"
                self.ctx_unref();
                return Err(AVERROR_INVALIDDATA);
            }
            self.mapping_id = Some(prev_vdr_rpu_id as usize);
        } else {
            let vdr_rpu_id = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
            validate!(self, vdr_rpu_id, 0, DOVI_MAX_DM_ID as i32);
            let id = vdr_rpu_id as usize;
            if self.vdr[id].is_none() {
                self.vdr[id] = Some(DoviDataMapping::default());
            }

            let mut mapping = self.vdr[id].take().unwrap_or_default();
            self.mapping_id = Some(id);

            mapping.vdr_rpu_id = vdr_rpu_id as u8;
            mapping.mapping_color_space = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb) as u8;
            mapping.mapping_chroma_format_idc =
                rustmpeg_bitstream::golomb::get_ue_golomb_31(gb) as u8;

            for c in 0..3 {
                let mut pivot = 0i32;
                let num_pivots_minus_2 = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
                validate!(self, num_pivots_minus_2, 0, AV_DOVI_MAX_PIECES as i32 - 1);
                mapping.curves[c].num_pivots = (num_pivots_minus_2 + 2) as u8;
                for i in 0..mapping.curves[c].num_pivots as usize {
                    pivot =
                        pivot.wrapping_add(gb.get_bits(i32::from(self.header.bl_bit_depth)) as i32);
                    mapping.curves[c].pivots[i] = av_clip_uint16(pivot);
                }
            }

            if use_nlq {
                mapping.nlq_method_idc = gb.get_bits(3) as i32;
                let mut nlq_pivot = 0i32;
                for i in 0..2 {
                    nlq_pivot = nlq_pivot
                        .wrapping_add(gb.get_bits(i32::from(self.header.bl_bit_depth)) as i32);
                    mapping.nlq_pivots[i] = av_clip_uint16(nlq_pivot);
                }
                validate!(self, mapping.nlq_method_idc, 0, AV_DOVI_NLQ_LINEAR_DZ);
            } else {
                mapping.nlq_method_idc = AV_DOVI_NLQ_NONE;
            }

            mapping.num_x_partitions =
                rustmpeg_bitstream::golomb::get_ue_golomb_long(gb).wrapping_add(1);
            mapping.num_y_partitions =
                rustmpeg_bitstream::golomb::get_ue_golomb_long(gb).wrapping_add(1);
            validate!(self, mapping.num_x_partitions, 1, 0xFFFF);
            validate!(self, mapping.num_y_partitions, 1, 0xFFFF);

            for c in 0..3 {
                for i in 0..mapping.curves[c].num_pivots as usize - 1 {
                    let mapping_idc = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
                    validate!(self, mapping_idc, 0, 1);
                    mapping.curves[c].mapping_idc[i] = mapping_idc;
                    match mapping_idc {
                        x if x == AV_DOVI_MAPPING_POLYNOMIAL => {
                            let poly_order_minus1 =
                                rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
                            validate!(self, poly_order_minus1, 0, 1);
                            mapping.curves[c].poly_order[i] = (poly_order_minus1 + 1) as u8;
                            if poly_order_minus1 == 0 {
                                let linear_interp_flag = gb.get_bits1();
                                if linear_interp_flag != 0 {
                                    // "Dolby Vision linear interpolation"
                                    self.ctx_unref();
                                    return Err(AVERROR_PATCHWELCOME);
                                }
                            }
                            for k in 0..=mapping.curves[c].poly_order[i] as usize {
                                mapping.curves[c].poly_coef[i][k] = get_se_coef(gb, &self.header);
                            }
                        }
                        _ => {
                            let mmr_order_minus1 = gb.get_bits(2) as i32;
                            validate!(self, mmr_order_minus1, 0, 2);
                            mapping.curves[c].mmr_order[i] = (mmr_order_minus1 + 1) as u8;
                            mapping.curves[c].mmr_constant[i] = get_se_coef(gb, &self.header);
                            for j in 0..mapping.curves[c].mmr_order[i] as usize {
                                for k in 0..7 {
                                    mapping.curves[c].mmr_coef[i][j][k] =
                                        get_se_coef(gb, &self.header);
                                }
                            }
                        }
                    }
                }
            }

            if use_nlq {
                for c in 0..3 {
                    mapping.nlq[c].nlq_offset =
                        gb.get_bits(i32::from(self.header.el_bit_depth)) as u16;
                    mapping.nlq[c].vdr_in_max = get_ue_coef(gb, &self.header);
                    if mapping.nlq_method_idc == AV_DOVI_NLQ_LINEAR_DZ {
                        mapping.nlq[c].linear_deadzone_slope = get_ue_coef(gb, &self.header);
                        mapping.nlq[c].linear_deadzone_threshold = get_ue_coef(gb, &self.header);
                    }
                }
            }

            self.vdr[id] = Some(mapping);
        }

        if vdr_dm_metadata_present != 0 {
            let affected_dm_id = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
            let current_dm_id = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb);
            validate!(self, affected_dm_id, 0, DOVI_MAX_DM_ID as i32);
            validate!(self, current_dm_id, 0, DOVI_MAX_DM_ID as i32);
            if affected_dm_id != current_dm_id {
                // "affected/current_dm_metadata_id mismatch?"
                self.ctx_unref();
                return Err(AVERROR_PATCHWELCOME);
            }

            if self.dm.is_none() {
                self.dm = Some(DoviColorMetadata::default());
            }

            let mut color = self.dm.take().unwrap_or_default();
            color.dm_metadata_id = affected_dm_id as u8;
            color.scene_refresh_flag = rustmpeg_bitstream::golomb::get_ue_golomb_31(gb) as u8;
            if dm_compression == 0 {
                for i in 0..9 {
                    color.ycc_to_rgb_matrix[i] = AVRational::new(gb.get_sbits(16), 1 << 13);
                }
                for i in 0..3 {
                    let denom = if profile == 4 { 1 << 30 } else { 1 << 28 };
                    let mut offset = gb.get_bits_long(32);
                    let mut denom = denom;
                    if offset > i32::MAX as u32 {
                        // Ensure the result fits inside AVRational.
                        offset >>= 1;
                        denom >>= 1;
                    }
                    color.ycc_to_rgb_offset[i] = AVRational::new(offset as i32, denom);
                }
                for i in 0..9 {
                    color.rgb_to_lms_matrix[i] = AVRational::new(gb.get_sbits(16), 1 << 14);
                }

                color.signal_eotf = gb.get_bits(16) as u16;
                color.signal_eotf_param0 = gb.get_bits(16) as u16;
                color.signal_eotf_param1 = gb.get_bits(16) as u16;
                color.signal_eotf_param2 = gb.get_bits_long(32);
                color.signal_bit_depth = gb.get_bits(5) as u8;
                validate!(self, color.signal_bit_depth, 8, 16);
                color.signal_color_space = gb.get_bits(2) as u8;
                color.signal_chroma_format = gb.get_bits(2) as u8;
                color.signal_full_range_flag = gb.get_bits(2) as u8;
                color.source_min_pq = gb.get_bits(12) as u16;
                color.source_max_pq = gb.get_bits(12) as u16;
                color.source_diagonal = gb.get_bits(10) as u16;
            }
            self.dm = Some(color.clone());
            self.color = Some(color);

            // Parse extension blocks.
            if let Some(ext) = self.ext_blocks.as_mut() {
                if dm_compression == 0 {
                    ext.num_static = 0;
                }
                ext.num_dynamic = 0;
            }
            if let Err(e) =
                parse_ext_blocks(&mut self.ext_blocks, gb, 1, dm_compression, err_recognition)
            {
                self.ctx_unref();
                return Err(e);
            }

            // ue(1) + ue(0) + level + CRC32 + terminator
            if gb.bits_left() >= 3 + 1 + 8 + 32 + 8 {
                if let Err(e) =
                    parse_ext_blocks(&mut self.ext_blocks, gb, 2, dm_compression, err_recognition)
                {
                    self.ctx_unref();
                    return Err(e);
                }
            }
        } else {
            self.color = Some(dovi_color_default());
            self.ext_blocks = None;
        }

        let aligned = gb.get_bits_count() % 8 == 0;
        gb.align_get_bits();

        // The payload is followed by a CRC32 and a 0x80 terminator.
        let pad = aligned && gb.show_bits(8) == 0;
        gb.skip_bits(32); // CRC32
        let term_unpadded = gb.get_bits(8) == 0x80;
        let term_padded = pad && gb.show_bits(8) == 0x80;

        if !term_unpadded && !term_padded {
            // "Unexpected RPU format"
            self.ctx_unref();
            return Err(AVERROR_PATCHWELCOME);
        }

        if err_recognition & AV_EF_CRCCHECK != 0 {
            if term_padded && !term_unpadded {
                gb.skip_bits(8);
            }
            let size = (gb.get_bits_count() / 8) as usize;
            let mut crc = rustmpeg_util::crc::av_crc_with(
                rustmpeg_util::crc::AvCrcId::Crc32Ieee,
                u32::MAX,
                &rpu[..size.saturating_sub(1)],
            )
            .swap_bytes();
            if crc != 0 && term_padded && term_unpadded {
                crc = rustmpeg_util::crc::av_crc_with(
                    rustmpeg_util::crc::AvCrcId::Crc32Ieee,
                    u32::MAX,
                    &rpu[..size],
                )
                .swap_bytes();
            }
            if crc != 0 {
                // "RPU CRC mismatch"
                if err_recognition & AV_EF_EXPLODE != 0 {
                    self.ctx_unref();
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RPU generation (`ff_dovi_rpu_generate`, dovi_rpuenc.c)
// ---------------------------------------------------------------------------

/// `put_sbits`.
fn put_sbits(pb: &mut PutBitContext, n: i32, value: i32) {
    pb.put_bits(n, i64::from(value) as u64);
}

/// `set_ue_golomb` with the C range assertions turned into errors.
fn set_ue_golomb(pb: &mut PutBitContext, value: u32) -> Result<(), i32> {
    // av_assert2(i >= 0); av_assert2(i <= 0xFFFE);
    if value > 0xFFFE {
        return Err(AVERROR_INVALIDDATA);
    }
    rustmpeg_bitstream::golomb::put_ue_golomb(pb, value);
    Ok(())
}

/// `set_se_golomb` (negative-first mapping `2*i-1` then xor).
fn set_se_golomb(pb: &mut PutBitContext, value: i32) -> Result<(), i32> {
    let mut i = 2i64 * i64::from(value) - 1;
    if i < 0 {
        i ^= -1;
    }
    set_ue_golomb(pb, i as u32)
}

/// `put_ue_coef`.
fn put_ue_coef(pb: &mut PutBitContext, hdr: &DoviRpuDataHeader, coef: u64) -> Result<(), i32> {
    match hdr.coef_data_type {
        RPU_COEFF_FIXED => {
            set_ue_golomb(pb, (coef >> hdr.coef_log2_denom) as u32)?;
            pb.put_bits63(
                i32::from(hdr.coef_log2_denom),
                coef & ((1u64 << hdr.coef_log2_denom) - 1),
            );
        }
        RPU_COEFF_FLOAT => {
            let f32_val = coef as f32 / (1i64 << hdr.coef_log2_denom) as f32;
            pb.put_bits63(i32::from(hdr.coef_log2_denom), u64::from(f32_val.to_bits()));
        }
        _ => {}
    }
    Ok(())
}

/// `put_se_coef`.
fn put_se_coef(pb: &mut PutBitContext, hdr: &DoviRpuDataHeader, coef: i64) -> Result<(), i32> {
    match hdr.coef_data_type {
        RPU_COEFF_FIXED => {
            // C: set_se_golomb(pb, coef >> denom) with uint64_t coef.
            let ival = ((coef as u64) >> hdr.coef_log2_denom) as u32 as i32;
            set_se_golomb(pb, ival)?;
            pb.put_bits63(
                i32::from(hdr.coef_log2_denom),
                (coef as u64) & ((1u64 << hdr.coef_log2_denom) - 1),
            );
        }
        RPU_COEFF_FLOAT => {
            let f32_val = coef as f32 / (1i64 << hdr.coef_log2_denom) as f32;
            pb.put_bits63(i32::from(hdr.coef_log2_denom), u64::from(f32_val.to_bits()));
        }
        _ => {}
    }
    Ok(())
}

/// `validate_ue_golomb_value`.
fn validate_ue_golomb_value(value: u64) -> bool {
    value <= 0xFFFE
}

/// `validate_se_golomb_value`.
fn validate_se_golomb_value(value: i64) -> bool {
    (-0x7FFF..=0x7FFF).contains(&value)
}

/// `validate_ue_coef`.
fn validate_ue_coef(hdr: &DoviRpuDataHeader, coef: u64) -> bool {
    if hdr.coef_log2_denom >= 63 {
        return false;
    }
    validate_ue_golomb_value(coef >> hdr.coef_log2_denom)
}

/// `validate_se_coef`.
fn validate_se_coef(hdr: &DoviRpuDataHeader, coef: i64) -> bool {
    if hdr.coef_log2_denom >= 63 {
        return false;
    }
    validate_se_golomb_value(coef >> hdr.coef_log2_denom)
}

/// `validate_mapping_for_generation`.
fn validate_mapping_for_generation(hdr: &DoviRpuDataHeader, mapping: &DoviDataMapping) -> bool {
    if mapping.num_x_partitions == 0
        || mapping.num_x_partitions > 0xFFFF
        || mapping.num_y_partitions == 0
        || mapping.num_y_partitions > 0xFFFF
    {
        return false;
    }

    for c in 0..3 {
        let curve = &mapping.curves[c];

        if curve.num_pivots < 2 || curve.num_pivots as usize > AV_DOVI_MAX_PIECES + 1 {
            return false;
        }

        for i in 1..curve.num_pivots as usize {
            if curve.pivots[i] < curve.pivots[i - 1] {
                return false;
            }
        }

        for i in 0..curve.num_pivots as usize - 1 {
            match curve.mapping_idc[i] {
                x if x == AV_DOVI_MAPPING_POLYNOMIAL => {
                    if curve.poly_order[i] < 1 || curve.poly_order[i] > 2 {
                        return false;
                    }
                    for k in 0..=curve.poly_order[i] as usize {
                        if !validate_se_coef(hdr, curve.poly_coef[i][k]) {
                            return false;
                        }
                    }
                }
                x if x == AV_DOVI_MAPPING_MMR => {
                    if curve.mmr_order[i] < 1 || curve.mmr_order[i] > 3 {
                        return false;
                    }
                    if !validate_se_coef(hdr, curve.mmr_constant[i]) {
                        return false;
                    }
                    for j in 0..curve.mmr_order[i] as usize {
                        for k in 0..7 {
                            if !validate_se_coef(hdr, curve.mmr_coef[i][j][k]) {
                                return false;
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    if mapping.nlq_method_idc != AV_DOVI_NLQ_NONE {
        if mapping.nlq_method_idc != AV_DOVI_NLQ_LINEAR_DZ {
            return false;
        }
        for c in 0..3 {
            let nlq = &mapping.nlq[c];
            if !validate_ue_coef(hdr, nlq.vdr_in_max)
                || !validate_ue_coef(hdr, nlq.linear_deadzone_slope)
                || !validate_ue_coef(hdr, nlq.linear_deadzone_threshold)
            {
                return false;
            }
        }
    }

    true
}

/// `av_q2den`.
fn av_q2den(q: AVRational, den: i32) -> i32 {
    if q.den == 0 || q.den == den {
        return q.num;
    }
    let q = q.mul_q(AVRational::new(den, 1));
    q.num.wrapping_add(q.den >> 1).wrapping_div(q.den)
}

/// `cmp_dm_level0`: compares the static DM metadata parts (excluding
/// `dm_metadata_id` and `scene_refresh_flag`).
fn cmp_dm_level0(dm1: &DoviColorMetadata, dm2: &DoviColorMetadata) -> i32 {
    for i in 0..9 {
        let ret = rustmpeg_util::av_cmp_q(dm1.ycc_to_rgb_matrix[i], dm2.ycc_to_rgb_matrix[i]);
        if ret != 0 {
            return ret;
        }
    }
    for i in 0..3 {
        let ret = rustmpeg_util::av_cmp_q(dm1.ycc_to_rgb_offset[i], dm2.ycc_to_rgb_offset[i]);
        if ret != 0 {
            return ret;
        }
    }
    for i in 0..9 {
        let ret = rustmpeg_util::av_cmp_q(dm1.rgb_to_lms_matrix[i], dm2.rgb_to_lms_matrix[i]);
        if ret != 0 {
            return ret;
        }
    }

    // memcmp(&dm1->signal_eotf, &dm2->signal_eotf, tail size)
    let tail1 = (
        dm1.signal_eotf,
        dm1.signal_eotf_param0,
        dm1.signal_eotf_param1,
        dm1.signal_eotf_param2,
        dm1.signal_bit_depth,
        dm1.signal_color_space,
        dm1.signal_chroma_format,
        dm1.signal_full_range_flag,
        dm1.source_min_pq,
        dm1.source_max_pq,
        dm1.source_diagonal,
    );
    let tail2 = (
        dm2.signal_eotf,
        dm2.signal_eotf_param0,
        dm2.signal_eotf_param1,
        dm2.signal_eotf_param2,
        dm2.signal_bit_depth,
        dm2.signal_color_space,
        dm2.signal_chroma_format,
        dm2.signal_full_range_flag,
        dm2.source_min_pq,
        dm2.source_max_pq,
        dm2.source_diagonal,
    );
    match tail1.cmp(&tail2) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

/// `try_reuse_ext`: tries to reuse static ext blocks (may reorder them).
fn try_reuse_ext(ext: Option<&mut DoviExt>, metadata: &DoviMetadata) -> bool {
    let num_static = ext.as_ref().map_or(0, |e| e.num_static);
    let Some(ext) = ext else {
        // C: ext == NULL means num_static == 0, so any static block fails.
        return !metadata
            .ext_blocks
            .iter()
            .any(|dm| dovi_rpu_extension_is_static(dm.level));
    };
    let mut idx = 0usize;

    for dm in &metadata.ext_blocks {
        if !dovi_rpu_extension_is_static(dm.level) {
            continue;
        }

        // Find the first matching ext block and move it to [idx].
        let mut j = idx;
        while j < num_static {
            if ext.dm_static[j] == *dm {
                if j != idx {
                    ext.dm_static.swap(j, idx);
                }
                idx += 1;
                break;
            }
            j += 1;
        }

        if j == num_static {
            // Found no matching ext block.
            return false;
        }
    }

    // Extra unmatched ext blocks inside ext->dm_static mean no reuse.
    idx == num_static
}

/// `generate_ext_v1`.
fn generate_ext_v1(pb: &mut PutBitContext, dm: &DoviDmData) -> Result<(), i32> {
    let ext_block_length: i32 = match dm.level {
        1 => 5,
        2 => 11,
        4 => 3,
        5 => 7,
        6 => 8,
        255 => 6,
        _ => return Ok(()),
    };

    set_ue_golomb(pb, ext_block_length as u32)?;
    pb.put_bits(8, u64::from(dm.level));
    let start_pos = pb.put_bits_count();

    match dm.level {
        1 => {
            pb.put_bits(12, u64::from(dm.l1.min_pq));
            pb.put_bits(12, u64::from(dm.l1.max_pq));
            pb.put_bits(12, u64::from(dm.l1.avg_pq));
        }
        2 => {
            pb.put_bits(12, u64::from(dm.l2.target_max_pq));
            pb.put_bits(12, u64::from(dm.l2.trim_slope));
            pb.put_bits(12, u64::from(dm.l2.trim_offset));
            pb.put_bits(12, u64::from(dm.l2.trim_power));
            pb.put_bits(12, u64::from(dm.l2.trim_chroma_weight));
            pb.put_bits(12, u64::from(dm.l2.trim_saturation_gain));
            put_sbits(pb, 13, i32::from(dm.l2.ms_weight));
        }
        4 => {
            pb.put_bits(12, u64::from(dm.l4.anchor_pq));
            pb.put_bits(12, u64::from(dm.l4.anchor_power));
        }
        5 => {
            pb.put_bits(13, u64::from(dm.l5.left_offset));
            pb.put_bits(13, u64::from(dm.l5.right_offset));
            pb.put_bits(13, u64::from(dm.l5.top_offset));
            pb.put_bits(13, u64::from(dm.l5.bottom_offset));
        }
        6 => {
            pb.put_bits(16, u64::from(dm.l6.max_luminance));
            pb.put_bits(16, u64::from(dm.l6.min_luminance));
            pb.put_bits(16, u64::from(dm.l6.max_cll));
            pb.put_bits(16, u64::from(dm.l6.max_fall));
        }
        255 => {
            pb.put_bits(8, u64::from(dm.l255.dm_run_mode));
            pb.put_bits(8, u64::from(dm.l255.dm_run_version));
            for v in dm.l255.dm_debug {
                pb.put_bits(8, u64::from(v));
            }
        }
        _ => {}
    }

    let pad_bits = ext_block_length * 8 - (pb.put_bits_count() - start_pos);
    if pad_bits > 0 {
        pb.put_bits(pad_bits, 0);
    }
    Ok(())
}

/// `put_cie_xy`.
fn put_cie_xy(pb: &mut PutBitContext, xy: CieXy) {
    const DENOM: i32 = 32767;
    put_sbits(pb, 16, av_q2den(xy.x, DENOM));
    put_sbits(pb, 16, av_q2den(xy.y, DENOM));
}

fn any6(arr: [u8; 6]) -> bool {
    arr.iter().any(|&v| v != 0)
}

fn any_xy(xy: CieXy) -> bool {
    xy.x.num != 0 || xy.y.num != 0
}

fn any_csp(csp: &ColorPrimariesDesc) -> bool {
    any_xy(csp.prim[0]) || any_xy(csp.prim[1]) || any_xy(csp.prim[2]) || any_xy(csp.wp)
}

/// `generate_ext_v2`.
fn generate_ext_v2(pb: &mut PutBitContext, dm: &DoviDmData) -> Result<(), i32> {
    let ext_block_length: i32 = match dm.level {
        3 => 5,
        8 => {
            if any6(dm.l8.hue_vector_field) {
                25
            } else if any6(dm.l8.saturation_vector_field) {
                19
            } else if dm.l8.clip_trim != 0 {
                13
            } else if dm.l8.target_mid_contrast != 0 {
                12
            } else {
                10
            }
        }
        9 => {
            if any_csp(&dm.l9.source_display_primaries) {
                17
            } else {
                1
            }
        }
        10 => {
            if any_csp(&dm.l10.target_display_primaries) {
                21
            } else {
                5
            }
        }
        11 => 4,
        254 => 2,
        _ => return Ok(()),
    };

    set_ue_golomb(pb, ext_block_length as u32)?;
    pb.put_bits(8, u64::from(dm.level));
    let start_pos = pb.put_bits_count();

    match dm.level {
        3 => {
            pb.put_bits(12, u64::from(dm.l3.min_pq_offset));
            pb.put_bits(12, u64::from(dm.l3.max_pq_offset));
            pb.put_bits(12, u64::from(dm.l3.avg_pq_offset));
        }
        8 => {
            pb.put_bits(8, u64::from(dm.l8.target_display_index));
            pb.put_bits(12, u64::from(dm.l8.trim_slope));
            pb.put_bits(12, u64::from(dm.l8.trim_offset));
            pb.put_bits(12, u64::from(dm.l8.trim_power));
            pb.put_bits(12, u64::from(dm.l8.trim_chroma_weight));
            pb.put_bits(12, u64::from(dm.l8.trim_saturation_gain));
            pb.put_bits(12, u64::from(dm.l8.ms_weight));
            if ext_block_length < 12 {
                // unreachable: declared length >= 10
            } else {
                pb.put_bits(12, u64::from(dm.l8.target_mid_contrast));
            }
            if ext_block_length >= 13 {
                pb.put_bits(12, u64::from(dm.l8.clip_trim));
            }
            if ext_block_length >= 19 {
                for v in dm.l8.saturation_vector_field {
                    pb.put_bits(8, u64::from(v));
                }
            }
            if ext_block_length >= 25 {
                for v in dm.l8.hue_vector_field {
                    pb.put_bits(8, u64::from(v));
                }
            }
        }
        9 => {
            pb.put_bits(8, u64::from(dm.l9.source_primary_index));
            if ext_block_length >= 17 {
                put_cie_xy(pb, dm.l9.source_display_primaries.prim[0]);
                put_cie_xy(pb, dm.l9.source_display_primaries.prim[1]);
                put_cie_xy(pb, dm.l9.source_display_primaries.prim[2]);
                put_cie_xy(pb, dm.l9.source_display_primaries.wp);
            }
        }
        10 => {
            pb.put_bits(8, u64::from(dm.l10.target_display_index));
            pb.put_bits(12, u64::from(dm.l10.target_max_pq));
            pb.put_bits(12, u64::from(dm.l10.target_min_pq));
            pb.put_bits(8, u64::from(dm.l10.target_primary_index));
            if ext_block_length >= 21 {
                put_cie_xy(pb, dm.l10.target_display_primaries.prim[0]);
                put_cie_xy(pb, dm.l10.target_display_primaries.prim[1]);
                put_cie_xy(pb, dm.l10.target_display_primaries.prim[2]);
                put_cie_xy(pb, dm.l10.target_display_primaries.wp);
            }
        }
        11 => {
            pb.put_bits(8, u64::from(dm.l11.content_type));
            pb.put_bits(4, u64::from(dm.l11.whitepoint));
            pb.put_bits(1, u64::from(dm.l11.reference_mode_flag));
            pb.put_bits(3, 0); // reserved
            pb.put_bits(8, 0); // reserved
            pb.put_bits(8, 0); // reserved
        }
        254 => {
            pb.put_bits(8, u64::from(dm.l254.dm_mode));
            pb.put_bits(8, u64::from(dm.l254.dm_version_index));
        }
        _ => {}
    }

    let pad_bits = ext_block_length * 8 - (pb.put_bits_count() - start_pos);
    if pad_bits > 0 {
        pb.put_bits(pad_bits, 0);
    }
    Ok(())
}

impl DoviContext {
    /// `ff_dovi_rpu_generate`. Returns the wrapped RPU bytes, or `None` when
    /// no metadata was given.
    fn rpu_generate(
        &mut self,
        metadata: Option<&DoviMetadata>,
        flags: i32,
    ) -> Result<Option<Vec<u8>>, i32> {
        let Some(metadata) = metadata else {
            return Ok(None);
        };

        let hdr = metadata.header;
        let mapping = &metadata.mapping;
        let color = &metadata.color;
        let mut dv_md_compression = i32::from(self.cfg.dv_md_compression);

        if flags & FF_DOVI_COMPRESS_RPU == 0 {
            dv_md_compression = AV_DOVI_COMPRESSION_NONE;
        } else if dv_md_compression == AV_DOVI_COMPRESSION_RESERVED {
            return Err(averror(22));
        }

        if hdr.rpu_type != 2 {
            // "Unhandled RPU type"
            return Err(AVERROR_INVALIDDATA);
        }

        if !validate_mapping_for_generation(&hdr, mapping) {
            // "Coefficient out of range for RPU"
            return Err(AVERROR_INVALIDDATA);
        }

        if flags & FF_DOVI_COMPRESS_RPU == 0 {
            dv_md_compression = AV_DOVI_COMPRESSION_NONE;
        }

        let vdr_rpu_id = mapping.vdr_rpu_id;
        if vdr_rpu_id as usize > DOVI_MAX_DM_ID {
            // "Invalid VDR RPU id"
            return Err(AVERROR_INVALIDDATA);
        }
        let vdr_rpu_id = vdr_rpu_id as usize;
        let mut use_prev_vdr_rpu = 0u8;

        if self.vdr[vdr_rpu_id].is_none() {
            self.vdr[vdr_rpu_id] = Some(DoviDataMapping::default());
        }

        match dv_md_compression {
            AV_DOVI_COMPRESSION_LIMITED => {
                // Limited metadata compression requires vdr_rpu_id == 0.
                if vdr_rpu_id != 0 {
                    // break
                } else {
                    let same = self.vdr[vdr_rpu_id].as_ref() == Some(mapping);
                    if same {
                        use_prev_vdr_rpu = 1;
                    }
                }
            }
            AV_DOVI_COMPRESSION_EXTENDED => {
                let same = self.vdr[vdr_rpu_id].as_ref() == Some(mapping);
                if same {
                    use_prev_vdr_rpu = 1;
                }
            }
            AV_DOVI_COMPRESSION_RESERVED => return Err(averror(22)),
            _ => {}
        }

        if i32::from(self.cfg.dv_md_compression) != AV_DOVI_COMPRESSION_EXTENDED {
            // Flush VDRs to avoid leaking old state.
            for i in 0..=DOVI_MAX_DM_ID {
                if i != vdr_rpu_id {
                    self.vdr[i] = None;
                }
            }
        }

        if !metadata.ext_blocks.is_empty() && self.ext_blocks.is_none() {
            self.ext_blocks = Some(DoviExt::new());
        }

        let color_default = dovi_color_default();
        let mut vdr_dm_metadata_present = i32::from(*color != color_default);
        if !metadata.ext_blocks.is_empty() {
            vdr_dm_metadata_present = 1;
        }

        if vdr_dm_metadata_present != 0 && self.dm.is_none() {
            self.dm = Some(DoviColorMetadata::default());
        }

        let mut dm_compression = 0u8;
        if vdr_dm_metadata_present != 0 && dv_md_compression != AV_DOVI_COMPRESSION_NONE {
            let dm_matches = self
                .dm
                .as_ref()
                .is_some_and(|dm| cmp_dm_level0(dm, color) == 0);
            if dm_matches && try_reuse_ext(self.ext_blocks.as_mut(), metadata) {
                dm_compression = 1;
            }
        }

        let mut num_ext_blocks_v1 = 0i32;
        let mut num_ext_blocks_v2 = 0i32;
        let mut num_static = 0usize;
        let mut num_dynamic = 0usize;
        for dm in &metadata.ext_blocks {
            if dovi_rpu_extension_is_static(dm.level) {
                num_static += 1;
                if dm_compression != 0 {
                    continue;
                }
            } else {
                num_dynamic += 1;
            }

            match dm.level {
                1 | 2 | 4 | 5 | 6 | 255 => num_ext_blocks_v1 += 1,
                3 | 8 | 9 | 10 | 11 | 254 => num_ext_blocks_v2 += 1,
                _ => {
                    // "Invalid ext block level"
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        if num_static > 7 || num_dynamic > 25 {
            // "Too many ext blocks"
            return Err(AVERROR_INVALIDDATA);
        }

        // buffer_size only drives the C allocation; the Rust writer grows.
        let mut buffer_size = 12 + 5;
        buffer_size += num_ext_blocks_v1 as usize * 13;
        buffer_size += num_ext_blocks_v2 as usize * 28;
        if use_prev_vdr_rpu == 0 {
            buffer_size += 160;
            for c in 0..3 {
                for i in 0..mapping.curves[c].num_pivots as usize - 1 {
                    match mapping.curves[c].mapping_idc[i] {
                        x if x == AV_DOVI_MAPPING_POLYNOMIAL => buffer_size += 26,
                        x if x == AV_DOVI_MAPPING_MMR => buffer_size += 177,
                        _ => {}
                    }
                }
            }
        }
        if vdr_dm_metadata_present != 0 {
            buffer_size += 67;
        }

        let mut pb = PutBitContext::with_capacity(buffer_size);

        // RPU header.
        pb.put_bits(6, u64::from(hdr.rpu_type));
        pb.put_bits(11, u64::from(hdr.rpu_format));
        pb.put_bits(4, u64::from(hdr.vdr_rpu_profile));
        pb.put_bits(4, u64::from(hdr.vdr_rpu_level));
        pb.put_bits(1, 1); // vdr_seq_info_present
        pb.put_bits(1, u64::from(hdr.chroma_resampling_explicit_filter_flag));
        pb.put_bits(2, u64::from(hdr.coef_data_type));
        if hdr.coef_data_type == RPU_COEFF_FIXED {
            set_ue_golomb(&mut pb, u32::from(hdr.coef_log2_denom))?;
        }
        pb.put_bits(2, u64::from(hdr.vdr_rpu_normalized_idc));
        pb.put_bits(1, u64::from(hdr.bl_video_full_range_flag));
        if hdr.rpu_format & 0x700 == 0 {
            let ext_mapping_idc =
                (u32::from(hdr.ext_mapping_idc_5_7) << 5) | u32::from(hdr.ext_mapping_idc_0_4);
            set_ue_golomb(&mut pb, u32::from(hdr.bl_bit_depth) - 8)?;
            set_ue_golomb(
                &mut pb,
                (ext_mapping_idc << 8) | (u32::from(hdr.el_bit_depth) - 8),
            )?;
            set_ue_golomb(&mut pb, u32::from(hdr.vdr_bit_depth) - 8)?;
            pb.put_bits(1, u64::from(hdr.spatial_resampling_filter_flag));
            pb.put_bits(3, u64::from(dm_compression));
            pb.put_bits(1, u64::from(hdr.el_spatial_resampling_filter_flag));
            pb.put_bits(1, u64::from(hdr.disable_residual_flag));
        }
        self.header = hdr;

        pb.put_bits(1, u64::from(vdr_dm_metadata_present as u8));
        pb.put_bits(1, u64::from(use_prev_vdr_rpu));
        set_ue_golomb(&mut pb, vdr_rpu_id as u32)?;
        self.mapping_id = Some(vdr_rpu_id);

        let profile = if self.cfg.dv_profile != 0 {
            i32::from(self.cfg.dv_profile)
        } else {
            dovi_guess_profile_hevc(&hdr)
        };

        if use_prev_vdr_rpu == 0 {
            set_ue_golomb(&mut pb, u32::from(mapping.mapping_color_space))?;
            set_ue_golomb(&mut pb, u32::from(mapping.mapping_chroma_format_idc))?;
            for c in 0..3 {
                let curve = &mapping.curves[c];
                let mut prev = 0u16;
                set_ue_golomb(&mut pb, u32::from(curve.num_pivots) - 2)?;
                for i in 0..curve.num_pivots as usize {
                    pb.put_bits(
                        i32::from(hdr.bl_bit_depth),
                        u64::from(curve.pivots[i].wrapping_sub(prev)),
                    );
                    prev = curve.pivots[i];
                }
            }

            if mapping.nlq_method_idc != AV_DOVI_NLQ_NONE {
                pb.put_bits(3, mapping.nlq_method_idc as u64);
                pb.put_bits(
                    i32::from(hdr.bl_bit_depth),
                    u64::from(mapping.nlq_pivots[0]),
                );
                pb.put_bits(
                    i32::from(hdr.bl_bit_depth),
                    u64::from(mapping.nlq_pivots[1].wrapping_sub(mapping.nlq_pivots[0])),
                );
            }

            set_ue_golomb(&mut pb, mapping.num_x_partitions - 1)?;
            set_ue_golomb(&mut pb, mapping.num_y_partitions - 1)?;

            for c in 0..3 {
                let curve = &mapping.curves[c];
                for i in 0..curve.num_pivots as usize - 1 {
                    set_ue_golomb(&mut pb, curve.mapping_idc[i] as u32)?;
                    match curve.mapping_idc[i] {
                        x if x == AV_DOVI_MAPPING_POLYNOMIAL => {
                            set_ue_golomb(&mut pb, u32::from(curve.poly_order[i]) - 1)?;
                            if curve.poly_order[i] == 1 {
                                pb.put_bits(1, 0); // linear_interp_flag
                            }
                            for k in 0..=curve.poly_order[i] as usize {
                                put_se_coef(&mut pb, &hdr, curve.poly_coef[i][k])?;
                            }
                        }
                        _ => {
                            pb.put_bits(2, u64::from(curve.mmr_order[i]) - 1);
                            put_se_coef(&mut pb, &hdr, curve.mmr_constant[i])?;
                            for j in 0..curve.mmr_order[i] as usize {
                                for k in 0..7 {
                                    put_se_coef(&mut pb, &hdr, curve.mmr_coef[i][j][k])?;
                                }
                            }
                        }
                    }
                }
            }

            if mapping.nlq_method_idc != AV_DOVI_NLQ_NONE {
                for c in 0..3 {
                    let nlq = &mapping.nlq[c];
                    pb.put_bits(i32::from(hdr.el_bit_depth), u64::from(nlq.nlq_offset));
                    put_ue_coef(&mut pb, &hdr, nlq.vdr_in_max)?;
                    if mapping.nlq_method_idc == AV_DOVI_NLQ_LINEAR_DZ {
                        put_ue_coef(&mut pb, &hdr, nlq.linear_deadzone_slope)?;
                        put_ue_coef(&mut pb, &hdr, nlq.linear_deadzone_threshold)?;
                    }
                }
            }

            self.vdr[vdr_rpu_id] = Some(mapping.clone());
        }

        if vdr_dm_metadata_present != 0 {
            let denom = if profile == 4 { 1 << 30 } else { 1 << 28 };
            set_ue_golomb(&mut pb, u32::from(color.dm_metadata_id))?; // affected_dm_id
            set_ue_golomb(&mut pb, u32::from(color.dm_metadata_id))?; // current_dm_id
            set_ue_golomb(&mut pb, u32::from(color.scene_refresh_flag))?;
            if dm_compression == 0 {
                for i in 0..9 {
                    put_sbits(&mut pb, 16, av_q2den(color.ycc_to_rgb_matrix[i], 1 << 13));
                }
                for i in 0..3 {
                    pb.put_bits32(av_q2den(color.ycc_to_rgb_offset[i], denom) as u32);
                }
                for i in 0..9 {
                    put_sbits(&mut pb, 16, av_q2den(color.rgb_to_lms_matrix[i], 1 << 14));
                }
                pb.put_bits(16, u64::from(color.signal_eotf));
                pb.put_bits(16, u64::from(color.signal_eotf_param0));
                pb.put_bits(16, u64::from(color.signal_eotf_param1));
                pb.put_bits32(color.signal_eotf_param2);
                pb.put_bits(5, u64::from(color.signal_bit_depth));
                pb.put_bits(2, u64::from(color.signal_color_space));
                pb.put_bits(2, u64::from(color.signal_chroma_format));
                pb.put_bits(2, u64::from(color.signal_full_range_flag));
                pb.put_bits(12, u64::from(color.source_min_pq));
                pb.put_bits(12, u64::from(color.source_max_pq));
                pb.put_bits(10, u64::from(color.source_diagonal));
            }

            self.dm = Some(color.clone());
            self.color = Some(color.clone());

            // Extension blocks.
            set_ue_golomb(&mut pb, num_ext_blocks_v1 as u32)?;
            pb.align_put_bits();
            for dm in &metadata.ext_blocks {
                if dm_compression != 0 && dovi_rpu_extension_is_static(dm.level) {
                    continue;
                }
                generate_ext_v1(&mut pb, dm)?;
            }

            if num_ext_blocks_v2 != 0 {
                set_ue_golomb(&mut pb, num_ext_blocks_v2 as u32)?;
                pb.align_put_bits();
                for dm in &metadata.ext_blocks {
                    if dm_compression != 0 && dovi_rpu_extension_is_static(dm.level) {
                        continue;
                    }
                    generate_ext_v2(&mut pb, dm)?;
                }
            }

            if let Some(ext) = self.ext_blocks.as_mut() {
                ext.num_dynamic = 0;
                if dm_compression == 0 {
                    ext.num_static = 0;
                }
                for dm in &metadata.ext_blocks {
                    if !dovi_rpu_extension_is_static(dm.level) {
                        ext.dm_dynamic[ext.num_dynamic] = *dm;
                        ext.num_dynamic += 1;
                    } else if dm_compression == 0 {
                        ext.dm_static[ext.num_static] = *dm;
                        ext.num_static += 1;
                    }
                }
            }
        } else {
            self.color = Some(dovi_color_default());
            self.ext_blocks = None;
        }

        pb.flush_put_bits();
        let crc = rustmpeg_util::crc::av_crc_with(
            rustmpeg_util::crc::AvCrcId::Crc32Ieee,
            u32::MAX,
            pb.output(),
        )
        .swap_bytes();
        pb.put_bits32(crc);
        pb.put_bits(8, 0x80); // terminator
        pb.flush_put_bits();

        let rpu = pb.output().to_vec();
        let rpu_size = rpu.len();

        if flags & FF_DOVI_WRAP_T35 != 0 {
            let mut pb = PutBitContext::with_capacity(rpu_size + 15);
            pb.put_bits(8, u64::from(ITU_T_T35_COUNTRY_CODE_US));
            pb.put_bits(16, u64::from(ITU_T_T35_PROVIDER_CODE_DOLBY));
            pb.put_bits32(ITU_T_T35_PROVIDER_ORIENTED_CODE_DOVI); // provider_oriented_code
            pb.put_bits(27, 0x01be_6841); // fixed EMDF header
            if rpu_size > 0xFF {
                // av_assert2(rpu_size <= 0x10000)
                if rpu_size > 0x10000 {
                    return Err(AVERROR_INVALIDDATA);
                }
                pb.put_bits(8, ((rpu_size >> 8) - 1) as u64);
                pb.put_bits(1, 1); // read_more
                pb.put_bits(8, (rpu_size & 0xFF) as u64);
                pb.put_bits(1, 0);
            } else {
                pb.put_bits(8, rpu_size as u64);
                pb.put_bits(1, 0);
            }
            for &b in &rpu {
                pb.put_bits(8, u64::from(b));
            }
            pb.put_bits(17, 0x400); // emdf payload id + emdf_protection

            let pad = (8 - pb.put_bits_count() % 8) % 8;
            if pad > 0 {
                pb.put_bits(pad, (1u64 << pad) - 1); // pad with 1 bits
            }
            pb.flush_put_bits();
            return Ok(Some(pb.output().to_vec()));
        } else if flags & FF_DOVI_WRAP_NAL != 0 {
            let mut out = Vec::with_capacity(4 + rpu_size * 3 / 2);
            out.push(25); // NAL prefix
            let mut zero_run = 0;
            for &b in &rpu {
                if zero_run < 2 {
                    if b == 0 {
                        zero_run += 1;
                    } else {
                        zero_run = 0;
                    }
                } else {
                    if b & !3 == 0 {
                        // emulation prevention
                        out.push(3);
                    }
                    zero_run = usize::from(b == 0);
                }
                out.push(b);
            }
            return Ok(Some(out));
        }

        // Return intermediate buffer directly.
        Ok(Some(rpu))
    }
}

// ---------------------------------------------------------------------------
// Configuration record generation (`ff_dovi_configure_from_codedpar`)
// ---------------------------------------------------------------------------

/// `dv_levels` table `(pps, width, main, high)` (`dovi_rpuenc.c`).
const DV_LEVELS: [(u64, i32, i32, i32); 14] = [
    (0, 0, 0, 0),
    (1280 * 720 * 24, 1280, 20, 50),
    (1280 * 720 * 30, 1280, 20, 50),
    (1920 * 1080 * 24, 1920, 20, 70),
    (1920 * 1080 * 30, 2560, 20, 70),
    (1920 * 1080 * 60, 3840, 20, 70),
    (3840 * 2160 * 24, 3840, 25, 130),
    (3840 * 2160 * 30, 3840, 25, 130),
    (3840 * 2160 * 48, 3840, 40, 130),
    (3840 * 2160 * 60, 3840, 40, 130),
    (3840 * 2160 * 120, 3840, 60, 240),
    (3840 * 2160 * 120, 7680, 60, 240),
    (7680 * 4320 * 60, 7680, 120, 450),
    (7680 * 4320 * 120, 7680, 240, 800),
];

impl DoviRpuBsf {
    /// `dovi_configure_ext` for the fields of an `AVCodecParameters`.
    #[allow(clippy::too_many_lines)]
    fn configure_from_codedpar(
        &mut self,
        par: &AVCodecParameters,
        metadata: Option<&DoviMetadata>,
        compression: i32,
        strict_std_compliance: i32,
    ) -> Result<(), i32> {
        let hdr = metadata.map(|m| m.header);

        if self.enc.enable == 0 {
            self.enc.cfg = DoviDecoderConfigurationRecord::default();
            return Ok(());
        }
        if self.enc.enable == FF_DOVI_AUTOMATIC && hdr.is_none() {
            self.enc.cfg = DoviDecoderConfigurationRecord::default();
            return Ok(());
        }

        if compression == AV_DOVI_COMPRESSION_RESERVED || compression > AV_DOVI_COMPRESSION_EXTENDED
        {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        let mut dv_profile: i32 = match par.codec_id {
            AV_CODEC_ID_AV1 => 10,
            AV_CODEC_ID_H264 => 9,
            AV_CODEC_ID_HEVC => {
                if let Some(h) = &hdr {
                    dovi_guess_profile_hevc(h)
                } else if par.color_space == AVCOL_SPC_IPT_C2
                    || (par.color_space == AVCOL_SPC_UNSPECIFIED
                        && par.color_trc == AVCOL_TRC_UNSPECIFIED)
                {
                    // This is likely to be proprietary IPTPQc2.
                    5
                } else {
                    8
                }
            }
            _ => return Err(AVERROR_BUG),
        };

        if strict_std_compliance > FF_COMPLIANCE_UNOFFICIAL {
            if dv_profile == 9 {
                if par.format != AV_PIX_FMT_YUV420P {
                    dv_profile = 0;
                }
            } else if par.format != AV_PIX_FMT_YUV420P10 {
                dv_profile = 0;
            }
        }

        let mut bl_compat_id: i32 = -1;
        match dv_profile {
            4 | 7 => {
                // HEVC with enhancement layer.
                if self.enc.enable > 0 {
                    // "Coding of Dolby Vision enhancement layers is
                    // currently unsupported."
                    return Err(AVERROR_PATCHWELCOME);
                }
                self.enc.cfg = DoviDecoderConfigurationRecord::default();
                return Ok(());
            }
            5 => {
                // HEVC with proprietary IPTPQc2.
                bl_compat_id = 0;
            }
            10 if hdr.is_some_and(|h| h.bl_video_full_range_flag != 0) => {
                // AV1 with proprietary IPTPQc2.
                bl_compat_id = 0;
            }
            8 | 10 => {
                // HEVC (or AV1) with BL compatibility.
                if par.color_space == AVCOL_SPC_BT2020_NCL
                    && par.color_primaries == AVCOL_PRI_BT2020
                    && par.color_trc == AVCOL_TRC_SMPTE2084
                {
                    bl_compat_id = 1;
                } else if par.color_space == AVCOL_SPC_BT2020_NCL
                    && par.color_primaries == AVCOL_PRI_BT2020
                    && par.color_trc == AVCOL_TRC_ARIB_STD_B67
                {
                    bl_compat_id = 4;
                } else if par.color_space == AVCOL_SPC_BT709
                    && par.color_primaries == AVCOL_PRI_BT709
                    && par.color_trc == AVCOL_TRC_BT709
                {
                    bl_compat_id = 2;
                }
            }
            _ => {}
        }

        if dv_profile == 0 || bl_compat_id < 0 {
            if self.enc.enable > 0 {
                // "Dolby Vision enabled, but could not determine profile
                // and compatibility mode."
                return Err(averror(22));
            }
            self.enc.cfg = DoviDecoderConfigurationRecord::default();
            return Ok(());
        }

        if compression != AV_DOVI_COMPRESSION_NONE {
            if dv_profile < 8 && strict_std_compliance > FF_COMPLIANCE_UNOFFICIAL {
                // "Dolby Vision metadata compression is not permitted for
                // profiles 7 and earlier."
                return Err(averror(22));
            } else if compression == AV_DOVI_COMPRESSION_EXTENDED
                && strict_std_compliance > FF_COMPLIANCE_EXPERIMENTAL
            {
                // "Dolby Vision extended metadata compression is
                // experimental and not supported by devices."
                return Err(averror(22));
            }
            // For profile 8, C only logs a warning.
        }

        let framerate = if par.framerate.num <= 0 || par.framerate.den <= 0 {
            AVRational::new(25, 1) // sanity fallback
        } else {
            par.framerate
        };
        let pps = rustmpeg_util::av_rescale_rnd(
            i64::from(par.width) * i64::from(par.height),
            i64::from(framerate.num),
            i64::from(framerate.den),
            rustmpeg_util::AvRounding::Down,
        ) as u64;

        let mut dv_level = 0usize;
        for i in 1..DV_LEVELS.len() {
            if pps > DV_LEVELS[i].0 {
                continue;
            }
            if par.width > DV_LEVELS[i].1 {
                continue;
            }
            dv_level = i;
            break;
        }

        if dv_level == 0 {
            if strict_std_compliance >= FF_COMPLIANCE_STRICT {
                // "Coded PPS and width exceed Dolby Vision limitations"
                return Err(averror(22));
            }
            dv_level = DV_LEVELS.len() - 1;
        }

        let cfg = DoviDecoderConfigurationRecord {
            dv_version_major: 1,
            dv_version_minor: 0,
            dv_profile: dv_profile as u8,
            dv_level: dv_level as u8,
            rpu_present_flag: 1,
            el_present_flag: 0,
            bl_present_flag: 1,
            dv_bl_signal_compatibility_id: bl_compat_id as u8,
            dv_md_compression: compression as u8,
        };

        // av_packet_side_data_add(coded_side_data, nb, DOVI_CONF, cfg, ...):
        // replaces the first entry of the same type, else appends.
        let bytes = cfg.to_bytes().to_vec();
        if let Some((_, d)) = self
            .par_out_coded_side_data
            .iter_mut()
            .find(|(t, _)| *t == AV_PKT_DATA_DOVI_CONF)
        {
            *d = bytes;
        } else {
            self.par_out_coded_side_data
                .push((AV_PKT_DATA_DOVI_CONF, bytes));
        }

        self.enc.cfg = cfg;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AV1 OBU helpers (ITU-T T.35 metadata OBU)
// ---------------------------------------------------------------------------

/// Parsed ITU-T T.35 metadata OBU payload.
struct MetadataT35 {
    country_code: u8,
    country_code_extension: Option<u8>,
    /// Offset of the T.35 payload (after the country code) in the OBU payload.
    payload_offset: usize,
    /// `payload_size` as determined by `cbs_av1_get_payload_bytes_left`.
    payload_size: usize,
}

/// Reads a leb128 value from a bit context (`cbs_av1_read_leb128`).
fn read_leb128(gb: &mut GetBitContext) -> Option<u64> {
    let mut value: u64 = 0;
    for i in 0..8 {
        if gb.bits_left() < 8 {
            return None;
        }
        let byte = gb.get_bits(8);
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    Some(value)
}

/// `av_log2` of a u64.
fn av_log2_u64(v: u64) -> u64 {
    if v < 2 {
        0
    } else {
        63 - u64::from(v.leading_zeros())
    }
}

/// `cbs_av1_write_leb128` (minimal length).
fn put_leb128(pb: &mut PutBitContext, value: u64) {
    let len = ((av_log2_u64(value) + 7) / 7) as usize;
    for i in 0..len {
        let mut byte = ((value >> (7 * i)) & 0x7f) as u8;
        if i < len - 1 {
            byte |= 0x80;
        }
        pb.put_bits(8, u64::from(byte));
    }
}

/// `cbs_av1_get_payload_bytes_left`: number of payload bytes up to the last
/// non-zero byte (the trailing-bits byte is always non-zero).
fn av1_payload_bytes_left(gb: &GetBitContext) -> usize {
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

/// Parses the ITU-T T.35 metadata payload of an AV1 metadata OBU, if any.
fn parse_metadata_t35(unit: &av1_cbs::Av1Unit) -> Option<MetadataT35> {
    let mut gb = GetBitContext::init_get_bits(unit.payload());
    let metadata_type = read_leb128(&mut gb)?;
    if metadata_type != av1_cbs::AV1_METADATA_TYPE_ITUT_T35 {
        return None;
    }

    if gb.bits_left() < 8 {
        return None;
    }
    let country_code = gb.get_bits(8) as u8;
    let country_code_extension = if country_code == 0xff {
        if gb.bits_left() < 8 {
            return None;
        }
        Some(gb.get_bits(8) as u8)
    } else {
        None
    };

    let payload_offset = (gb.get_bits_count() / 8) as usize;
    let payload_size = av1_payload_bytes_left(&gb);
    Some(MetadataT35 {
        country_code,
        country_code_extension,
        payload_offset,
        payload_size,
    })
}

/// Rewrites an ITU-T T.35 metadata OBU with a new T.35 payload (the country
/// code is kept), mirroring the C read/write round trip.
fn write_metadata_t35_obu(
    unit: &av1_cbs::Av1Unit,
    t35: &MetadataT35,
    new_payload: &[u8],
) -> Result<Vec<u8>, i32> {
    let mut pb = PutBitContext::new();
    put_leb128(&mut pb, av1_cbs::AV1_METADATA_TYPE_ITUT_T35);
    pb.put_bits(8, u64::from(t35.country_code));
    if let Some(ext) = t35.country_code_extension {
        pb.put_bits(8, u64::from(ext));
    }
    for &b in new_payload {
        pb.put_bits(8, u64::from(b));
    }

    // Trailing bits: one 1 bit then zeros up to byte alignment.
    pb.put_bits(1, 1);
    while pb.put_bits_count() % 8 != 0 {
        pb.put_bits(1, 0);
    }
    let payload = pb.finish();

    let mut header = unit.header;
    header.obu_has_size_field = 1;
    let mut out = PutBitContext::new();
    av1_cbs::write_obu_header(&mut out, &header)?;
    put_leb128(&mut out, payload.len() as u64);
    out.put_bytes(&payload);
    Ok(out.finish())
}

/// Concatenates the OBUs of a fragment.
fn write_av1_units(units: &[av1_cbs::Av1Unit]) -> Vec<u8> {
    let mut out = Vec::new();
    for unit in units {
        out.extend_from_slice(&unit.raw);
    }
    out
}

// ---------------------------------------------------------------------------
// The `dovi_rpu` bitstream filter
// ---------------------------------------------------------------------------

/// The `dovi_rpu` bitstream filter.
#[derive(Clone, Debug)]
pub struct DoviRpuBsf {
    // Options (AVOption defaults).
    strip: bool,
    compression: i32,

    // Runtime state.
    dec: DoviContext,
    enc: DoviContext,
    codec_id: i32,
    hevc_cbs: H265Cbs,

    // `par_in`/`par_out` state not modelled by AVCodecParameters.
    par_in_coded_side_data: Vec<(i32, Vec<u8>)>,
    par_out_coded_side_data: Vec<(i32, Vec<u8>)>,
    extradata_out: Vec<u8>,
}

impl Default for DoviRpuBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl DoviRpuBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            strip: false,
            compression: AV_DOVI_COMPRESSION_LIMITED,
            dec: DoviContext::default(),
            enc: DoviContext::default(),
            codec_id: 0,
            hevc_cbs: H265Cbs::default(),
            par_in_coded_side_data: Vec::new(),
            par_out_coded_side_data: Vec::new(),
            extradata_out: Vec::new(),
        }
    }

    /// `strip` option: strip Dolby Vision metadata (default off).
    #[must_use]
    pub fn strip(mut self, value: bool) -> Self {
        self.strip = value;
        self
    }

    /// `compression` option (`AV_DOVI_COMPRESSION_*`, default `LIMITED`).
    #[must_use]
    pub fn compression(mut self, value: i32) -> Self {
        self.compression = value;
        self
    }

    /// `par_in.coded_side_data` (`AVCodecParameters` has no such field), as
    /// `(AVPacketSideDataType, bytes)` pairs.
    #[must_use]
    pub fn coded_side_data(mut self, value: Vec<(i32, Vec<u8>)>) -> Self {
        self.par_in_coded_side_data = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `AVBSFContext.par_out.coded_side_data` after `init`.
    #[must_use]
    pub fn coded_side_data_out(&self) -> &[(i32, Vec<u8>)] {
        &self.par_out_coded_side_data
    }

    /// `update_rpu`: parse, get metadata, generate.
    fn update_rpu(
        &mut self,
        pkt: Option<&AVPacket>,
        mut flags: i32,
        rpu: &[u8],
    ) -> Result<Option<Vec<u8>>, i32> {
        if let Err(e) = self.dec.rpu_parse(rpu, 0) {
            self.dec.ctx_flush();
            return Err(e);
        }

        let Some(metadata) = self.dec.get_metadata() else {
            // No metadata.
            return Ok(None);
        };

        if let Some(p) = pkt {
            if p.flags & AV_PKT_FLAG_KEY == 0 {
                flags |= FF_DOVI_COMPRESS_RPU;
            }
        }
        match self.enc.rpu_generate(Some(&metadata), flags) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.enc.ctx_flush();
                Err(e)
            }
        }
    }

    /// `dovi_rpu_update_fragment_hevc`.
    fn update_hevc_fragment(
        &mut self,
        frag: &mut H265Fragment,
        pkt: Option<&AVPacket>,
    ) -> Result<(), i32> {
        let Some(last) = frag.units.last() else {
            return Ok(());
        };
        // UNSPEC62 is Dolby Vision RPU, UNSPEC63 is the Dolby Vision EL.
        if last.type_ != HEVC_NAL_UNSPEC62 && last.type_ != HEVC_NAL_UNSPEC63 {
            return Ok(());
        }

        if self.strip {
            frag.units.pop();
            return Ok(());
        }

        if last.type_ == HEVC_NAL_UNSPEC63 {
            return Ok(());
        }

        let data = frag.units.last().expect("checked").data.clone();
        let rpu = data.get(2..).unwrap_or(&[]);
        let out = self.update_rpu(pkt, 0, rpu)?;
        let Some(rpu) = out else {
            return Ok(());
        };
        if rpu.is_empty() {
            return Ok(());
        }

        // NAL unit header + NAL prefix (first three bytes) followed by the
        // generated RPU.
        let unit = frag.units.last_mut().expect("checked");
        let keep = 3.min(unit.data.len());
        let mut new_data = unit.data[..keep].to_vec();
        new_data.extend_from_slice(&rpu);
        unit.data = new_data;
        Ok(())
    }

    /// `dovi_rpu_update_fragment_av1`.
    fn update_av1_fragment(
        &mut self,
        units: &mut Vec<av1_cbs::Av1Unit>,
        pkt: Option<&AVPacket>,
    ) -> Result<(), i32> {
        let mut i = 0usize;
        while i < units.len() {
            if units[i].type_ != av1_cbs::AV1_OBU_METADATA {
                i += 1;
                continue;
            }
            let Some(t35) = parse_metadata_t35(&units[i]) else {
                i += 1;
                continue;
            };
            if t35.country_code != ITU_T_T35_COUNTRY_CODE_US || t35.payload_size < 6 {
                i += 1;
                continue;
            }

            let payload =
                &units[i].payload()[t35.payload_offset..t35.payload_offset + t35.payload_size];
            let provider_code = u16::from_be_bytes([payload[0], payload[1]]);
            let provider_oriented_code =
                u32::from_be_bytes([payload[2], payload[3], payload[4], payload[5]]);
            if provider_code != ITU_T_T35_PROVIDER_CODE_DOLBY
                || provider_oriented_code != ITU_T_T35_PROVIDER_ORIENTED_CODE_DOVI
            {
                i += 1;
                continue;
            }

            if self.strip {
                units.remove(i);
                return Ok(());
            }

            let out = self.update_rpu(pkt, FF_DOVI_WRAP_T35, &payload[6..])?;
            let Some(rpu) = out else {
                i += 1;
                continue;
            };
            if rpu.len() <= 1 {
                i += 1;
                continue;
            }

            let new_raw = write_metadata_t35_obu(&units[i], &t35, &rpu[1..])?;
            units[i].raw = new_raw;
            // Only one RPU per packet.
            break;
        }
        Ok(())
    }
}

impl BitstreamFilter for DoviRpuBsf {
    #[allow(clippy::too_many_lines)]
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // av_bsf_init(): the filter only supports HEVC and AV1.
        if par.codec_id != AV_CODEC_ID_HEVC && par.codec_id != AV_CODEC_ID_AV1 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        // Fresh contexts, like the C bsf init.
        self.dec = DoviContext::default();
        self.enc = DoviContext::default();
        self.enc.enable = 1;
        self.codec_id = par.codec_id;
        self.hevc_cbs = H265Cbs::default();
        self.par_out_coded_side_data = self.par_in_coded_side_data.clone();
        self.extradata_out.clone_from(&par.extradata);

        if self.compression == AV_DOVI_COMPRESSION_RESERVED {
            // "Invalid compression level"
            return Err(averror(22));
        }

        if self.strip {
            remove_side_data_typed(&mut self.par_out_coded_side_data, AV_PKT_DATA_DOVI_CONF);
        } else if let Some(idx) = self
            .par_out_coded_side_data
            .iter()
            .position(|(t, _)| *t == AV_PKT_DATA_DOVI_CONF)
        {
            let data = &mut self.par_out_coded_side_data[idx].1;
            // C reads a full record from the side data; the demuxer always
            // provides DOVI_CONF_SIZE bytes.  Zero-fill a short record.
            if data.len() < DOVI_CONF_SIZE {
                data.resize(DOVI_CONF_SIZE, 0);
            }
            let mut cfg = DoviDecoderConfigurationRecord::from_bytes(data);
            self.dec.cfg = cfg;

            // Update configuration record before setting to enc ctx.
            cfg.dv_md_compression = self.compression as u8;
            if self.compression != AV_DOVI_COMPRESSION_NONE && self.dec.cfg.dv_profile < 8 {
                // "Invalid compression level for Dolby Vision profile"
                return Err(averror(22));
            }
            self.enc.cfg = cfg;
            data[8] = cfg.dv_md_compression;
        } else {
            // "No Dolby Vision configuration record found? Generating one,
            // but results may be invalid."
            self.configure_from_codedpar(par, None, self.compression, FF_COMPLIANCE_NORMAL)?;
            // Be conservative in accepting all compressed RPUs.
            self.dec.cfg = self.enc.cfg;
            self.dec.cfg.dv_md_compression = AV_DOVI_COMPRESSION_EXTENDED as u8;
        }

        match par.codec_id {
            AV_CODEC_ID_HEVC => {
                if !par.extradata.is_empty() {
                    let mut frag = self.hevc_cbs.read_extradata(&par.extradata)?;
                    self.update_hevc_fragment(&mut frag, None)?;
                    self.extradata_out = self.hevc_cbs.write_fragment(&mut frag)?;
                }
                Ok(())
            }
            AV_CODEC_ID_AV1 => {
                if !par.extradata.is_empty() {
                    let mut units = av1_cbs::split_fragment(&par.extradata, true)?;
                    self.update_av1_fragment(&mut units, None)?;
                    self.extradata_out = write_av1_units(&units);
                }
                Ok(())
            }
            _ => Err(AVERROR_BUG),
        }
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data.
        if let Some(extradata) =
            get_side_data(&pkt, crate::AV_PKT_DATA_NEW_EXTRADATA).map(<[u8]>::to_vec)
        {
            let new_extradata = match self.codec_id {
                AV_CODEC_ID_HEVC => {
                    let mut frag = self.hevc_cbs.read_extradata(&extradata)?;
                    self.update_hevc_fragment(&mut frag, None)?;
                    self.hevc_cbs.write_fragment(&mut frag)?
                }
                AV_CODEC_ID_AV1 => {
                    let mut units = av1_cbs::split_fragment(&extradata, true)?;
                    self.update_av1_fragment(&mut units, None)?;
                    write_av1_units(&units)
                }
                _ => return Err(AVERROR_BUG),
            };
            for (t, d) in &mut pkt.side_data {
                if *t == crate::AV_PKT_DATA_NEW_EXTRADATA {
                    *d = new_extradata;
                    break;
                }
            }
        }

        let out = match self.codec_id {
            AV_CODEC_ID_HEVC => {
                let mut frag = self.hevc_cbs.read_packet(pkt.data())?;
                if frag.units.is_empty() {
                    // "No NAL unit found in packet."
                    return Err(AVERROR_INVALIDDATA);
                }
                self.update_hevc_fragment(&mut frag, Some(&pkt))?;
                self.hevc_cbs.write_fragment(&mut frag)?
            }
            AV_CODEC_ID_AV1 => {
                let mut units = av1_cbs::split_fragment(pkt.data(), false)?;
                if units.is_empty() {
                    // "No OBU found in packet."
                    return Err(AVERROR_INVALIDDATA);
                }
                self.update_av1_fragment(&mut units, Some(&pkt))?;
                write_av1_units(&units)
            }
            _ => return Err(AVERROR_BUG),
        };

        Ok(Some(packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "dovi_rpu"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{
        AV_CODEC_ID_H264, AV_CODEC_ID_MPEG2VIDEO, AVMEDIA_TYPE_VIDEO,
    };

    const SAMPLE_RPU_NAL: &str = "7c011908000840e0db02f003ff801ffc00ffc001fff90001000320002000640004000000a00060004000000a00060004000000a00060004000e4ace0000732c4ace0db4223e4ace87b800000000000200000004000000042daa4bcc068a14105fc00c320000054e7ab333347bf601c8002a3968e040fb9c02a80e21699a580";

    fn hex_to_bytes(text: &str) -> Vec<u8> {
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        (0..text.len() / 2)
            .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn sample_nal() -> Vec<u8> {
        hex_to_bytes(SAMPLE_RPU_NAL)
    }

    fn dec_ctx() -> DoviContext {
        DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 8,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn sample_metadata() -> DoviMetadata {
        let nal = sample_nal();
        let mut dec = dec_ctx();
        dec.rpu_parse(&nal[2..], 0).unwrap();
        dec.get_metadata().unwrap()
    }

    #[test]
    fn parses_sample_rpu() {
        let nal = sample_nal();
        let mut dec = dec_ctx();
        dec.rpu_parse(&nal[2..], 0).unwrap();
        assert_eq!(dec.header.rpu_type, 2);
        assert_eq!(dec.header.bl_bit_depth, 10);
        assert_eq!(dec.header.coef_log2_denom, 13);
        let md = dec.get_metadata().unwrap();
        assert_eq!(md.mapping.vdr_rpu_id, 0);
        assert_eq!(md.mapping.curves[0].num_pivots, 2);
        assert_eq!(md.mapping.curves[0].pivots[1], 1023);
        assert_eq!(md.mapping.nlq_method_idc, AV_DOVI_NLQ_LINEAR_DZ);
        assert_eq!(md.color.signal_bit_depth, 14);
    }

    #[test]
    fn parse_is_lenient_about_unknown_rpu_type() {
        // rpu_type != 2: parse succeeds without touching the state.
        let mut bits = rustmpeg_bitstream::PutBitContext::new();
        bits.put_bits(6, 3);
        bits.put_bits(11, 0);
        bits.flush_put_bits();
        let mut payload = vec![25u8];
        payload.extend_from_slice(bits.output());
        payload.extend_from_slice(&[0, 0, 0, 0, 0x80]);
        let mut dec = dec_ctx();
        dec.rpu_parse(&payload, 0).unwrap();
        assert!(dec.get_metadata().is_none());
    }

    #[test]
    fn parse_rejects_bad_prefix_and_short_input() {
        let mut dec = dec_ctx();
        assert_eq!(dec.rpu_parse(&[25, 0, 0, 0], 0), Err(AVERROR_INVALIDDATA));
        let mut dec = dec_ctx();
        assert_eq!(
            dec.rpu_parse(&[24, 0, 0, 0, 0], 0),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn profile5_with_nlq_is_rejected() {
        let nal = sample_nal();
        let mut dec = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 5,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(dec.rpu_parse(&nal[2..], 0), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn av1_container_magic_is_validated() {
        let mut dec = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 10,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(dec.rpu_parse(&[0u8; 16], 0), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn crc_check_only_when_requested() {
        let mut nal = sample_nal();
        let len = nal.len();
        nal[len - 2] ^= 0xFF; // corrupt the CRC32 field

        // No AV_EF_CRCCHECK: the corruption is ignored.
        let mut dec = dec_ctx();
        dec.rpu_parse(&nal[2..], 0).unwrap();

        // AV_EF_CRCCHECK without AV_EF_EXPLODE: error is only logged.
        let mut dec = dec_ctx();
        dec.rpu_parse(&nal[2..], AV_EF_CRCCHECK).unwrap();

        // AV_EF_CRCCHECK | AV_EF_EXPLODE: hard failure.
        let mut dec = dec_ctx();
        assert_eq!(
            dec.rpu_parse(&nal[2..], AV_EF_CRCCHECK | AV_EF_EXPLODE),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn generate_roundtrip_is_stable() {
        let md = sample_metadata();
        let mut enc = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 8,
                ..Default::default()
            },
            enable: 1,
            ..Default::default()
        };
        let rpu = enc.rpu_generate(Some(&md), 0).unwrap().unwrap();

        // The HEVC path feeds the NAL prefix byte followed by the raw RPU.
        let mut input = vec![25u8];
        input.extend_from_slice(&rpu);
        let mut dec = dec_ctx();
        dec.rpu_parse(&input, 0).unwrap();
        let md2 = dec.get_metadata().unwrap();
        assert_eq!(md, md2);
    }

    #[test]
    fn generate_reuses_mapping_with_compression() {
        let md = sample_metadata();
        let mut enc = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 8,
                dv_md_compression: AV_DOVI_COMPRESSION_LIMITED as u8,
                ..Default::default()
            },
            enable: 1,
            ..Default::default()
        };
        let first = enc
            .rpu_generate(Some(&md), FF_DOVI_COMPRESS_RPU)
            .unwrap()
            .unwrap();
        let second = enc
            .rpu_generate(Some(&md), FF_DOVI_COMPRESS_RPU)
            .unwrap()
            .unwrap();
        assert!(
            second.len() < first.len(),
            "expected compressed reuse: {} vs {}",
            second.len(),
            first.len()
        );

        // Without the per-RPU compression flag the output stays uncompressed.
        let third = enc.rpu_generate(Some(&md), 0).unwrap().unwrap();
        assert_eq!(third.len(), first.len());
    }

    #[test]
    fn t35_emdf_wrap_roundtrip() {
        let md = sample_metadata();
        let mut enc = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 10,
                ..Default::default()
            },
            enable: 1,
            ..Default::default()
        };
        let t35 = enc
            .rpu_generate(Some(&md), FF_DOVI_WRAP_T35)
            .unwrap()
            .unwrap();
        assert_eq!(t35[0], ITU_T_T35_COUNTRY_CODE_US);
        assert_eq!(&t35[1..3], &[0x00, 0x3B]);
        assert_eq!(&t35[3..7], &[0x00, 0x00, 0x08, 0x00]);

        let mut dec = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 10,
                ..Default::default()
            },
            ..Default::default()
        };
        dec.rpu_parse(&t35[7..], 0).unwrap();
        let md2 = dec.get_metadata().unwrap();
        assert_eq!(md, md2);
    }

    #[test]
    fn nal_wrap_has_prefix_and_escapes() {
        let md = sample_metadata();
        let mut enc = DoviContext {
            cfg: DoviDecoderConfigurationRecord {
                dv_profile: 8,
                ..Default::default()
            },
            enable: 1,
            ..Default::default()
        };
        let nal = enc
            .rpu_generate(Some(&md), FF_DOVI_WRAP_NAL)
            .unwrap()
            .unwrap();
        assert_eq!(nal[0], 25);
        // No 00 00 00..03 sequences survive unescaped.
        for w in nal.windows(3) {
            assert!(w != [0, 0, 0] && w != [0, 0, 1] && w != [0, 0, 2]);
        }
    }

    #[test]
    fn config_record_roundtrip() {
        let cfg = DoviDecoderConfigurationRecord {
            dv_version_major: 1,
            dv_version_minor: 0,
            dv_profile: 8,
            dv_level: 6,
            rpu_present_flag: 1,
            el_present_flag: 0,
            bl_present_flag: 1,
            dv_bl_signal_compatibility_id: 1,
            dv_md_compression: 3,
        };
        assert_eq!(
            DoviDecoderConfigurationRecord::from_bytes(&cfg.to_bytes()),
            cfg
        );
        // Short input zero-fills.
        assert_eq!(
            DoviDecoderConfigurationRecord::from_bytes(&[1, 0, 8]),
            DoviDecoderConfigurationRecord {
                dv_version_major: 1,
                dv_version_minor: 0,
                dv_profile: 8,
                ..Default::default()
            }
        );
    }

    fn hevc_par() -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
        par.width = 1920;
        par.height = 1080;
        par.format = AV_PIX_FMT_YUV420P10;
        par.color_space = AVCOL_SPC_BT2020_NCL;
        par.color_primaries = AVCOL_PRI_BT2020;
        par.color_trc = AVCOL_TRC_SMPTE2084;
        par.framerate = AVRational::new(25, 1);
        par
    }

    #[test]
    fn configure_from_codedpar_profile8() {
        let mut bsf = DoviRpuBsf::new();
        bsf.init(&hevc_par()).unwrap();
        // 1920x1080@25: pps = 51,840,000 fits level 4 (pps 62,208,000,
        // width 2560).
        assert_eq!(
            bsf.coded_side_data_out(),
            &[(AV_PKT_DATA_DOVI_CONF, vec![1, 0, 8, 4, 1, 0, 1, 1, 1])]
        );
    }

    #[test]
    fn configure_requires_10bit_for_profile8() {
        let mut par = hevc_par();
        par.format = AV_PIX_FMT_YUV420P;
        let mut bsf = DoviRpuBsf::new();
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn reserved_compression_is_rejected() {
        let mut bsf = DoviRpuBsf::new().compression(AV_DOVI_COMPRESSION_RESERVED);
        assert_eq!(bsf.init(&hevc_par()), Err(averror(22)));
    }

    #[test]
    fn profile5_with_compression_is_rejected() {
        let conf = [1u8, 0, 5, 1, 1, 0, 1, 0, 1];
        let mut bsf =
            DoviRpuBsf::new().coded_side_data(vec![(AV_PKT_DATA_DOVI_CONF, conf.to_vec())]);
        assert_eq!(bsf.init(&hevc_par()), Err(averror(22)));
    }

    #[test]
    fn strip_removes_dovi_conf() {
        let conf = [1u8, 0, 8, 1, 1, 0, 1, 1, 1];
        let mut bsf = DoviRpuBsf::new()
            .strip(true)
            .coded_side_data(vec![(AV_PKT_DATA_DOVI_CONF, conf.to_vec())]);
        bsf.init(&hevc_par()).unwrap();
        assert!(bsf.coded_side_data_out().is_empty());
    }

    #[test]
    fn dovi_conf_compression_field_is_updated() {
        let conf = [1u8, 0, 8, 1, 1, 0, 1, 1, 1];
        let mut bsf = DoviRpuBsf::new()
            .compression(AV_DOVI_COMPRESSION_EXTENDED)
            .coded_side_data(vec![(AV_PKT_DATA_DOVI_CONF, conf.to_vec())]);
        bsv_init(&mut bsf);
        assert_eq!(bsf.coded_side_data_out()[0].1[8], 3);
    }

    fn bsv_init(bsf: &mut DoviRpuBsf) {
        bsf.init(&hevc_par()).unwrap();
    }

    #[test]
    fn unsupported_codec_is_rejected() {
        // av_bsf_init() checks the filter's codec list before the filter
        // init runs.
        let mut bsf = DoviRpuBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn h264_never_gets_a_compat_id() {
        // ff_dovi_configure_ext() does not assign a compatibility id for
        // profile 9, so configuration fails with EINVAL (upstream quirk).
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        par.format = AV_PIX_FMT_YUV420P;
        par.framerate = AVRational::new(25, 1);
        let mut bsf = DoviRpuBsf::new();
        bsf.enc.enable = 1;
        assert_eq!(
            bsf.configure_from_codedpar(
                &par,
                None,
                AV_DOVI_COMPRESSION_LIMITED,
                FF_COMPLIANCE_NORMAL
            ),
            Err(averror(22))
        );
    }

    #[test]
    fn av_q2den_truncates_like_c() {
        assert_eq!(av_q2den(AVRational::new(7, 4), 4), 7);
        assert_eq!(av_q2den(AVRational::new(1, 4), 8), 2);
        assert_eq!(av_q2den(AVRational::new(3, 2), 4), 6);
        assert_eq!(av_q2den(AVRational::new(5, 0), 4), 5);
    }
}
