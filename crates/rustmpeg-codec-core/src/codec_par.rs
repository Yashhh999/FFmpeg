//! `AVCodecParameters` — stream codec descriptor (libavcodec/codec_par.h).
//! Field order/semantics mirror upstream; `ch_layout` uses the upstream
//! mask+count pair (AVChannelLayout's mask view for fixed layouts).

use rustmpeg_util::AVRational;

/// `AVFieldOrder` (avutil: field order enum).
pub mod field_order {
    pub const UNKNOWN: i32 = 0;
    pub const PROGRESSIVE: i32 = 1;
    pub const TT: i32 = 2;
    pub const BB: i32 = 3;
    pub const TB: i32 = 4;
    pub const BT: i32 = 5;
}

/// `AVColorRange` etc. (avutil/pixfmt.h enums; values ABI).
pub mod color {
    pub const RANGE_UNSPECIFIED: i32 = 0;
    pub const RANGE_MPEG: i32 = 1;
    pub const RANGE_JPEG: i32 = 2;
    pub const RANGE_NB: i32 = 3;
    // primaries
    pub const PRIM_RESERVED0: i32 = 0;
    pub const PRIM_BT709: i32 = 1;
    pub const PRIM_UNSPECIFIED: i32 = 2;
    pub const PRIM_BT470M: i32 = 4;
    pub const PRIM_BT470BG: i32 = 5;
    pub const PRIM_SMPTE170M: i32 = 6;
    pub const PRIM_SMPTE240M: i32 = 7;
    pub const PRIM_FILM: i32 = 8;
    pub const PRIM_BT2020: i32 = 9;
    pub const PRIM_SMPTEST428_1: i32 = 10;
    pub const PRIM_SMPTE431: i32 = 11;
    pub const PRIM_SMPTE432: i32 = 12;
    pub const PRIM_JPEG: i32 = 22;
    // transfer
    pub const TRC_RESERVED0: i32 = 0;
    pub const TRC_BT709: i32 = 1;
    pub const TRC_UNSPECIFIED: i32 = 2;
    pub const TRC_BT470M: i32 = 4;
    pub const TRC_BT470BG: i32 = 5;
    pub const TRC_LINEAR: i32 = 8;
    pub const TRC_LOG100: i32 = 9;
    pub const TRC_LOG316: i32 = 10;
    pub const TRC_IEC61966_2_4: i32 = 11;
    pub const TRC_BT1361E: i32 = 12;
    pub const TRC_IEC61966_2_1: i32 = 13;
    pub const TRC_BT2020_10: i32 = 14;
    pub const TRC_BT2020_12: i32 = 15;
    pub const TRC_SMPTE2084: i32 = 16;
    pub const TRC_SMPTEST428_1: i32 = 17;
    pub const TRC_ARIB_STD_B67: i32 = 18;
    // space
    pub const SPC_RGB: i32 = 0;
    pub const SPC_BT709: i32 = 1;
    pub const SPC_UNSPECIFIED: i32 = 2;
    pub const SPC_RESERVED: i32 = 3;
    pub const SPC_FCC: i32 = 4;
    pub const SPC_BT470BG: i32 = 5;
    pub const SPC_SMPTE170M: i32 = 6;
    pub const SPC_SMPTE240M: i32 = 7;
    pub const SPC_YCGCO: i32 = 8;
    pub const SPC_BT2020_NCL: i32 = 9;
    pub const SPC_BT2020_CL: i32 = 10;
    pub const SPC_SMPTE2085: i32 = 11;
    pub const SPC_CHROMA_DERIVED_NCL: i32 = 12;
    pub const SPC_CHROMA_DERIVED_CL: i32 = 13;
    pub const SPC_ICTCP: i32 = 14;
    // chroma location
    pub const CHROMA_LOC_UNSPECIFIED: i32 = 0;
    pub const CHROMA_LOC_LEFT: i32 = 1;
    pub const CHROMA_LOC_CENTER: i32 = 2;
    pub const CHROMA_LOC_TOPLEFT: i32 = 3;
    pub const CHROMA_LOC_TOP: i32 = 4;
    pub const CHROMA_LOC_BOTTOMLEFT: i32 = 5;
    pub const CHROMA_LOC_BOTTOM: i32 = 6;
}

/// Channel layout (mask view of `AVChannelLayout`; nb_channels derived).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChannelLayout {
    pub mask: u64,
    pub nb_channels: i32,
}

impl ChannelLayout {
    #[must_use]
    pub fn from_mask(mask: u64) -> Self {
        Self {
            mask,
            nb_channels: mask.count_ones() as i32,
        }
    }
}

/// `AVCodecParameters`.
#[derive(Debug, Clone, Default)]
pub struct AVCodecParameters {
    pub codec_type: i32,
    pub codec_id: i32,
    pub codec_tag: u32,
    /// Extra data (+ zero padding to the AV_INPUT_BUFFER_PADDING_SIZE=64
    /// convention is caller's concern; readers zero-fill past the end).
    pub extradata: Vec<u8>,
    /// C bitrate wording: bits_per_coded_sample (bits per raw sample).
    pub bits_per_coded_sample: i32,
    pub bits_per_raw_sample: i32,
    pub profile: i32,
    pub level: i32,
    // video
    pub width: i32,
    pub height: i32,
    pub sample_aspect_ratio: AVRational,
    pub framerate: AVRational,
    pub field_order: i32,
    pub color_range: i32,
    pub color_primaries: i32,
    pub color_trc: i32,
    pub color_space: i32,
    pub chroma_location: i32,
    pub video_delay: i32,
    // audio
    pub ch_layout: ChannelLayout,
    pub sample_rate: i32,
    pub block_align: i32,
    /// Declared frame size (samples per coded frame) when static; 0 if variable.
    pub frame_size: i32,
    /// Initial padding samples (priming) removed on decode.
    pub initial_padding: i32,
    /// Trailing padding samples removed by decoder gaps.
    pub trailing_padding: i32,
    /// Samples to seek past at stream start (frames to skip).
    pub seek_preroll: i32,
    /// AC-3 downmix mode (0 = not indicated).
    pub dmix_mode: i32,
    /// AC-3 mix levels in 1/32 units (LoRo/LtRt center/surround).
    pub ltrt_cmixlev: i32,
    pub ltrt_surmixlev: i32,
    pub loro_cmixlev: i32,
    pub loro_surmixlev: i32,
    // common
    /// `format`: AVPixelFormat (video) or AVSampleFormat (audio) integer.
    pub format: i32,
    pub bit_rate: i64,
}

impl AVCodecParameters {
    #[must_use]
    pub fn new(codec_type: i32, codec_id: i32) -> Self {
        Self {
            codec_type,
            codec_id,
            codec_tag: 0,
            extradata: Vec::new(),
            bits_per_coded_sample: 0,
            bits_per_raw_sample: 0,
            profile: -99, // AV_PROFILE_UNKNOWN
            level: -99,
            width: 0,
            height: 0,
            sample_aspect_ratio: AVRational::new(0, 1),
            framerate: AVRational::new(0, 1),
            field_order: field_order::UNKNOWN,
            color_range: color::RANGE_UNSPECIFIED,
            color_primaries: color::PRIM_UNSPECIFIED,
            color_trc: color::TRC_UNSPECIFIED,
            color_space: color::SPC_UNSPECIFIED,
            chroma_location: color::CHROMA_LOC_UNSPECIFIED,
            video_delay: 0,
            ch_layout: ChannelLayout::default(),
            sample_rate: 0,
            block_align: 0,
            frame_size: 0,
            initial_padding: 0,
            trailing_padding: 0,
            seek_preroll: 0,
            dmix_mode: 0,
            ltrt_cmixlev: 0,
            ltrt_surmixlev: 0,
            loro_cmixlev: 0,
            loro_surmixlev: 0,
            format: -1,
            bit_rate: 0,
        }
    }

    /// `avcodec_parameters_copy` analogue: deep copy (extradata cloned).
    #[must_use]
    pub fn clone_params(&self) -> Self {
        self.clone()
    }
}

/// `AV_PROFILE_UNKNOWN`.
pub const AV_PROFILE_UNKNOWN: i32 = -99;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (reader zero-fill allowance).
pub const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec_id::{AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};

    #[test]
    fn defaults_match_c_zeroed_alloc() {
        let p = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(p.codec_id, AV_CODEC_ID_H264);
        assert_eq!(p.profile, AV_PROFILE_UNKNOWN);
        assert_eq!(p.format, -1);
        assert_eq!(p.width, 0);
        let mut a = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        a.ch_layout = ChannelLayout::from_mask(0x3);
        assert_eq!(a.ch_layout.nb_channels, 2);
        a.sample_rate = 48000;
        a.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        assert_eq!(a.clone_params().sample_rate, 48000);
    }
}
