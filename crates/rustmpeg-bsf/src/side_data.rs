//! `side_data` bitstream filter (`libavcodec/bsf/side_data.c`, release/9.1).
//!
//! Removes side data from packets and/or selects packets by their side data:
//!
//! * `remove`: side data types removed from every output packet (and, in C,
//!   from `par_out->coded_side_data` in `init` — the Rust
//!   [`AVCodecParameters`] has no coded side data field, documented limit).
//! * `select`: when non-empty, only packets carrying at least one of the
//!   listed side data types are kept; the others are dropped by returning
//!   `AVERROR(EAGAIN)` (the C filter unrefs the packet and signals EAGAIN).
//!
//! Upstream options are integer arrays of `AV_PKT_DATA_*` values joined with
//! `+` and named through `FF_PACKET_SIDE_DATA_HANDLES` (`displaymatrix`, ...).
//! Here they are constructor arguments; [`side_data_type_from_name`] maps a
//! handle to its enum value. Removal follows `av_packet_side_data_remove`,
//! i.e. exactly one entry per requested value.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::AVPacket;

// enum AVPacketSideDataType (libavcodec/packet.h), in declaration order.
pub const AV_PKT_DATA_PALETTE: i32 = 0;
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;
pub const AV_PKT_DATA_PARAM_CHANGE: i32 = 2;
pub const AV_PKT_DATA_H263_MB_INFO: i32 = 3;
pub const AV_PKT_DATA_REPLAYGAIN: i32 = 4;
pub const AV_PKT_DATA_DISPLAYMATRIX: i32 = 5;
pub const AV_PKT_DATA_STEREO3D: i32 = 6;
pub const AV_PKT_DATA_AUDIO_SERVICE_TYPE: i32 = 7;
pub const AV_PKT_DATA_QUALITY_STATS: i32 = 8;
pub const AV_PKT_DATA_FALLBACK_TRACK: i32 = 9;
pub const AV_PKT_DATA_CPB_PROPERTIES: i32 = 10;
pub const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;
pub const AV_PKT_DATA_JP_DUALMONO: i32 = 12;
pub const AV_PKT_DATA_STRINGS_METADATA: i32 = 13;
pub const AV_PKT_DATA_SUBTITLE_POSITION: i32 = 14;
pub const AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL: i32 = 15;
pub const AV_PKT_DATA_WEBVTT_IDENTIFIER: i32 = 16;
pub const AV_PKT_DATA_WEBVTT_SETTINGS: i32 = 17;
pub const AV_PKT_DATA_METADATA_UPDATE: i32 = 18;
pub const AV_PKT_DATA_MPEGTS_STREAM_ID: i32 = 19;
pub const AV_PKT_DATA_MASTERING_DISPLAY_METADATA: i32 = 20;
pub const AV_PKT_DATA_SPHERICAL: i32 = 21;
pub const AV_PKT_DATA_CONTENT_LIGHT_LEVEL: i32 = 22;
pub const AV_PKT_DATA_A53_CC: i32 = 23;
pub const AV_PKT_DATA_ENCRYPTION_INIT_INFO: i32 = 24;
pub const AV_PKT_DATA_ENCRYPTION_INFO: i32 = 25;
pub const AV_PKT_DATA_AFD: i32 = 26;
pub const AV_PKT_DATA_PRFT: i32 = 27;
pub const AV_PKT_DATA_ICC_PROFILE: i32 = 28;
pub const AV_PKT_DATA_DOVI_CONF: i32 = 29;
pub const AV_PKT_DATA_S12M_TIMECODE: i32 = 30;
pub const AV_PKT_DATA_DYNAMIC_HDR10_PLUS: i32 = 31;
pub const AV_PKT_DATA_IAMF_MIX_GAIN_PARAM: i32 = 32;
pub const AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM: i32 = 33;
pub const AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM: i32 = 34;
pub const AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT: i32 = 35;
pub const AV_PKT_DATA_FRAME_CROPPING: i32 = 36;
pub const AV_PKT_DATA_LCEVC: i32 = 37;
pub const AV_PKT_DATA_3D_REFERENCE_DISPLAYS: i32 = 38;
pub const AV_PKT_DATA_RTCP_SR: i32 = 39;
pub const AV_PKT_DATA_EXIF: i32 = 40;
pub const AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5: i32 = 41;
pub const AV_PKT_DATA_HEVC_CONF: i32 = 42;
pub const AV_PKT_DATA_GAIN_MAP_PARAMS: i32 = 43;
/// `AV_PKT_DATA_NB` (one past the last declared type).
pub const AV_PKT_DATA_NB: i32 = 44;

/// `FF_PACKET_SIDE_DATA_HANDLES`: the stable option handle of every type.
const SIDE_DATA_HANDLES: &[(&str, i32)] = &[
    ("palette", AV_PKT_DATA_PALETTE),
    ("new_extradata", AV_PKT_DATA_NEW_EXTRADATA),
    ("param_change", AV_PKT_DATA_PARAM_CHANGE),
    ("h263_mb_info", AV_PKT_DATA_H263_MB_INFO),
    ("replaygain", AV_PKT_DATA_REPLAYGAIN),
    ("displaymatrix", AV_PKT_DATA_DISPLAYMATRIX),
    ("stereo3d", AV_PKT_DATA_STEREO3D),
    ("audio_service_type", AV_PKT_DATA_AUDIO_SERVICE_TYPE),
    ("quality_stats", AV_PKT_DATA_QUALITY_STATS),
    ("fallback_track", AV_PKT_DATA_FALLBACK_TRACK),
    ("cpb_properties", AV_PKT_DATA_CPB_PROPERTIES),
    ("skip_samples", AV_PKT_DATA_SKIP_SAMPLES),
    ("jp_dualmono", AV_PKT_DATA_JP_DUALMONO),
    ("strings_metadata", AV_PKT_DATA_STRINGS_METADATA),
    ("subtitle_position", AV_PKT_DATA_SUBTITLE_POSITION),
    ("matroska_blockadditional", AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL),
    ("webvtt_identifier", AV_PKT_DATA_WEBVTT_IDENTIFIER),
    ("webvtt_settings", AV_PKT_DATA_WEBVTT_SETTINGS),
    ("metadata_update", AV_PKT_DATA_METADATA_UPDATE),
    ("mpegts_stream_id", AV_PKT_DATA_MPEGTS_STREAM_ID),
    ("mastering_display_metadata", AV_PKT_DATA_MASTERING_DISPLAY_METADATA),
    ("content_light_level", AV_PKT_DATA_CONTENT_LIGHT_LEVEL),
    ("spherical", AV_PKT_DATA_SPHERICAL),
    ("a53_cc", AV_PKT_DATA_A53_CC),
    ("encryption_init_info", AV_PKT_DATA_ENCRYPTION_INIT_INFO),
    ("encryption_info", AV_PKT_DATA_ENCRYPTION_INFO),
    ("afd", AV_PKT_DATA_AFD),
    ("prft", AV_PKT_DATA_PRFT),
    ("icc_profile", AV_PKT_DATA_ICC_PROFILE),
    ("dovi_conf", AV_PKT_DATA_DOVI_CONF),
    ("s12m_timecode", AV_PKT_DATA_S12M_TIMECODE),
    ("hdr10_plus", AV_PKT_DATA_DYNAMIC_HDR10_PLUS),
    ("hdr_smpte_2094_app5", AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5),
    ("ambient_viewing_environment", AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT),
    ("iamf_mix_gain_param", AV_PKT_DATA_IAMF_MIX_GAIN_PARAM),
    ("iamf_demixing_info_param", AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM),
    ("iamf_recon_gain_info_param", AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM),
    ("frame_cropping", AV_PKT_DATA_FRAME_CROPPING),
    ("lcevc", AV_PKT_DATA_LCEVC),
    ("3d_reference_displays", AV_PKT_DATA_3D_REFERENCE_DISPLAYS),
    ("rtcp_sr", AV_PKT_DATA_RTCP_SR),
    ("exif", AV_PKT_DATA_EXIF),
    ("hevc_conf", AV_PKT_DATA_HEVC_CONF),
    ("gain_map_params", AV_PKT_DATA_GAIN_MAP_PARAMS),
];

/// Map an option handle (`displaymatrix`, ...) to its `AV_PKT_DATA_*` value.
#[must_use]
pub fn side_data_type_from_name(name: &str) -> Option<i32> {
    SIDE_DATA_HANDLES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| *v)
}

/// The `side_data` bitstream filter.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SideDataBsf {
    remove: Vec<i32>,
    select: Vec<i32>,
}

impl SideDataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `remove` option array (types removed from every packet).
    #[must_use]
    pub fn remove(mut self, types: &[i32]) -> Self {
        self.remove = types.to_vec();
        self
    }

    /// Set the `select` option array (keep only packets carrying one of
    /// these types; empty = keep all).
    #[must_use]
    pub fn select(mut self, types: &[i32]) -> Self {
        self.select = types.to_vec();
        self
    }

    /// `is_selected()`: true when no `select` option is set or the packet
    /// carries at least one selected side data type.
    fn is_selected(&self, pkt: &AVPacket) -> bool {
        if self.select.is_empty() {
            return true;
        }
        self.select
            .iter()
            .any(|ty| crate::get_side_data(pkt, *ty).is_some())
    }
}

impl BitstreamFilter for SideDataBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // side_data_init() removes the types from par_out->coded_side_data.
        // AVCodecParameters in this workspace has no coded_side_data field,
        // so only the per-packet removal of `filter` is modeled.
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();
        if !self.is_selected(&pkt) {
            // av_packet_unref(pkt); return AVERROR(EAGAIN);
            return Err(AVERROR_EAGAIN);
        }
        for ty in &self.remove {
            crate::remove_side_data(&mut pkt, *ty);
        }
        Ok(Some(pkt))
    }

    fn name(&self) -> &'static str {
        "side_data"
    }
}
