//! IAMF common helpers and structs: literal port of `libavformat/iamf.c`
//! (FFmpeg release/9.1) together with the structures and helpers of
//! `libavutil/iamf.c`/`iamf.h`.
//!
//! # Mapping onto the workspace model
//!
//! * `AVClass`/`AVOption` plumbing of `libavutil/iamf.c` is replaced by plain
//!   Rust `Default` implementations that reproduce the `av_opt_set_defaults()`
//!   defaults exactly (e.g. `subblock_duration` defaults to 1, a
//!   `AV_OPT_TYPE_RATIONAL` defaults to `{0, 1}`).
//! * The variable-sized `AVIAMFParamDefinition` (C: header followed by an
//!   array of typed subblocks) becomes a header plus
//!   `Vec<AVIAMFParamSubblock>`; `av_iamf_param_definition_get_subblock()`
//!   maps to indexing that vector.
//! * `extradata_size` fields are the length of the owned `extradata` vector
//!   (same convention as `AVCodecParameters` in this workspace).
//! * `nb_demixing_matrix` is `demixing_matrix.len()`.
//! * C's `celement`/`element` ownership split (a borrowed view plus the
//!   owned object) collapses to one owned value: the muxer clones the stream
//!   group's element where C aliases it.
//! * `const IAMFAudioElement *audio_element` in `IAMFParamDefinition` is an
//!   index into [`IAMFContext::audio_elements`].
//! * `AVStreamGroup`/`AVStreamGroupEntry` (`libavformat/avformat.h`) are
//!   modelled by [`StreamGroup`] because `AVFormatContext` in this workspace
//!   has no stream group field; entries reference streams by index.
//!
//! # Channel layout tables
//!
//! Upstream stores `AVChannelLayout` arrays. Every entry of
//! `ff_iamf_scalable_ch_layouts`, `ff_iamf_expanded_scalable_ch_layouts` and
//! `ff_iamf_sound_system_map` is a `NATIVE` layout, whose complete state is
//! its channel mask, so the tables are kept as masks (the C code only ever
//! copies them, compares them, or takes `av_channel_layout_subset`).

#![allow(non_upper_case_globals)]
// The port mirrors C integer conversions with explicit `as` casts.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_util::frame::{AVChannelLayout, AV_CHANNEL_ORDER_NATIVE};
use rustmpeg_util::opt::{AVDictionary, av_dict_iterate};
use rustmpeg_util::AVRational;

// ---------------------------------------------------------------------------
// OBU types (`iamf.h`, section 3.2)
// ---------------------------------------------------------------------------

pub const IAMF_OBU_IA_CODEC_CONFIG: u32 = 0;
pub const IAMF_OBU_IA_AUDIO_ELEMENT: u32 = 1;
pub const IAMF_OBU_IA_MIX_PRESENTATION: u32 = 2;
pub const IAMF_OBU_IA_PARAMETER_BLOCK: u32 = 3;
pub const IAMF_OBU_IA_TEMPORAL_DELIMITER: u32 = 4;
pub const IAMF_OBU_IA_AUDIO_FRAME: u32 = 5;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID0: u32 = 6;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID1: u32 = 7;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID2: u32 = 8;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID3: u32 = 9;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID4: u32 = 10;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID5: u32 = 11;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID6: u32 = 12;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID7: u32 = 13;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID8: u32 = 14;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID9: u32 = 15;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID10: u32 = 16;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID11: u32 = 17;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID12: u32 = 18;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID13: u32 = 19;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID14: u32 = 20;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID15: u32 = 21;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID16: u32 = 22;
pub const IAMF_OBU_IA_AUDIO_FRAME_ID17: u32 = 23;
pub const IAMF_OBU_IA_SEQUENCE_HEADER: u32 = 31;

/// `MAX_IAMF_OBU_HEADER_SIZE` (`1 + 8 * 3`).
pub const MAX_IAMF_OBU_HEADER_SIZE: usize = 1 + 8 * 3;

// ---------------------------------------------------------------------------
// IAMF enums (`libavutil/iamf.h`, `iamf.h`)
// ---------------------------------------------------------------------------

pub const AV_IAMF_ANIMATION_TYPE_STEP: u32 = 0;
pub const AV_IAMF_ANIMATION_TYPE_LINEAR: u32 = 1;
pub const AV_IAMF_ANIMATION_TYPE_BEZIER: u32 = 2;

pub const AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN: u32 = 0;
pub const AV_IAMF_PARAMETER_DEFINITION_DEMIXING: u32 = 1;
pub const AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN: u32 = 2;

pub const AV_IAMF_AMBISONICS_MODE_MONO: i32 = 0;
pub const AV_IAMF_AMBISONICS_MODE_PROJECTION: i32 = 1;

/// `AV_IAMF_LAYER_FLAG_RECON_GAIN` (`1 << 0`).
pub const AV_IAMF_LAYER_FLAG_RECON_GAIN: u32 = 1;

pub const AV_IAMF_AUDIO_ELEMENT_TYPE_CHANNEL: i32 = 0;
pub const AV_IAMF_AUDIO_ELEMENT_TYPE_SCENE: i32 = 1;

pub const AV_IAMF_HEADPHONES_MODE_STEREO: i32 = 0;
pub const AV_IAMF_HEADPHONES_MODE_BINAURAL: i32 = 1;

pub const AV_IAMF_SUBMIX_LAYOUT_TYPE_LOUDSPEAKERS: i32 = 2;
pub const AV_IAMF_SUBMIX_LAYOUT_TYPE_BINAURAL: i32 = 3;

pub const IAMF_ANCHOR_ELEMENT_UNKNWONW: u32 = 0;
pub const IAMF_ANCHOR_ELEMENT_DIALOGUE: u32 = 1;
pub const IAMF_ANCHOR_ELEMENT_ALBUM: u32 = 2;

// ---------------------------------------------------------------------------
// Stream group types (`libavformat/avformat.h`)
// ---------------------------------------------------------------------------

pub const AV_STREAM_GROUP_PARAMS_NONE: i32 = 0;
pub const AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT: i32 = 1;
pub const AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION: i32 = 2;
pub const AV_STREAM_GROUP_PARAMS_TILE_GRID: i32 = 3;
pub const AV_STREAM_GROUP_PARAMS_LCEVC: i32 = 4;
pub const AV_STREAM_GROUP_PARAMS_TREF: i32 = 5;
pub const AV_STREAM_GROUP_PARAMS_DOLBY_VISION: i32 = 6;
pub const AV_STREAM_GROUP_PARAMS_GAIN_MAP: i32 = 7;
pub const AV_STREAM_GROUP_PARAMS_ALPHA: i32 = 8;

pub const AV_STREAM_GROUP_ENTRY_STREAM: i32 = 0;
pub const AV_STREAM_GROUP_ENTRY_STREAM_GROUP: i32 = 1;

// ---------------------------------------------------------------------------
// Channel masks (literal `AV_CH_*` values from libavutil/channel_layout.h)
// ---------------------------------------------------------------------------

/// Channel ids (`enum AVChannel`) used by the IAMF tables.
pub mod chan {
    pub const FRONT_LEFT: i32 = 0;
    pub const FRONT_RIGHT: i32 = 1;
    pub const FRONT_CENTER: i32 = 2;
    pub const LOW_FREQUENCY: i32 = 3;
    pub const BACK_LEFT: i32 = 4;
    pub const BACK_RIGHT: i32 = 5;
    pub const FRONT_LEFT_OF_CENTER: i32 = 6;
    pub const FRONT_RIGHT_OF_CENTER: i32 = 7;
    pub const BACK_CENTER: i32 = 8;
    pub const SIDE_LEFT: i32 = 9;
    pub const SIDE_RIGHT: i32 = 10;
    pub const TOP_CENTER: i32 = 11;
    pub const TOP_FRONT_LEFT: i32 = 12;
    pub const TOP_FRONT_CENTER: i32 = 13;
    pub const TOP_FRONT_RIGHT: i32 = 14;
    pub const TOP_BACK_LEFT: i32 = 15;
    pub const TOP_BACK_CENTER: i32 = 16;
    pub const TOP_BACK_RIGHT: i32 = 17;
    pub const LOW_FREQUENCY_2: i32 = 35;
    pub const TOP_SIDE_LEFT: i32 = 36;
    pub const TOP_SIDE_RIGHT: i32 = 37;
    pub const BOTTOM_FRONT_CENTER: i32 = 38;
    pub const BOTTOM_FRONT_LEFT: i32 = 39;
    pub const BOTTOM_FRONT_RIGHT: i32 = 40;
    pub const BINAURAL_LEFT: i32 = 61;
    pub const BINAURAL_RIGHT: i32 = 62;
}

const fn ch(id: i32) -> u64 {
    1u64 << id
}

pub const AV_CH_FRONT_LEFT: u64 = ch(chan::FRONT_LEFT);
pub const AV_CH_FRONT_RIGHT: u64 = ch(chan::FRONT_RIGHT);
pub const AV_CH_FRONT_CENTER: u64 = ch(chan::FRONT_CENTER);
pub const AV_CH_LOW_FREQUENCY: u64 = ch(chan::LOW_FREQUENCY);
pub const AV_CH_BACK_LEFT: u64 = ch(chan::BACK_LEFT);
pub const AV_CH_BACK_RIGHT: u64 = ch(chan::BACK_RIGHT);
pub const AV_CH_FRONT_LEFT_OF_CENTER: u64 = ch(chan::FRONT_LEFT_OF_CENTER);
pub const AV_CH_FRONT_RIGHT_OF_CENTER: u64 = ch(chan::FRONT_RIGHT_OF_CENTER);
pub const AV_CH_BACK_CENTER: u64 = ch(chan::BACK_CENTER);
pub const AV_CH_SIDE_LEFT: u64 = ch(chan::SIDE_LEFT);
pub const AV_CH_SIDE_RIGHT: u64 = ch(chan::SIDE_RIGHT);
pub const AV_CH_TOP_CENTER: u64 = ch(chan::TOP_CENTER);
pub const AV_CH_TOP_FRONT_LEFT: u64 = ch(chan::TOP_FRONT_LEFT);
pub const AV_CH_TOP_FRONT_CENTER: u64 = ch(chan::TOP_FRONT_CENTER);
pub const AV_CH_TOP_FRONT_RIGHT: u64 = ch(chan::TOP_FRONT_RIGHT);
pub const AV_CH_TOP_BACK_LEFT: u64 = ch(chan::TOP_BACK_LEFT);
pub const AV_CH_TOP_BACK_CENTER: u64 = ch(chan::TOP_BACK_CENTER);
pub const AV_CH_TOP_BACK_RIGHT: u64 = ch(chan::TOP_BACK_RIGHT);
pub const AV_CH_LOW_FREQUENCY_2: u64 = ch(chan::LOW_FREQUENCY_2);
pub const AV_CH_TOP_SIDE_LEFT: u64 = ch(chan::TOP_SIDE_LEFT);
pub const AV_CH_TOP_SIDE_RIGHT: u64 = ch(chan::TOP_SIDE_RIGHT);
pub const AV_CH_BOTTOM_FRONT_CENTER: u64 = ch(chan::BOTTOM_FRONT_CENTER);
pub const AV_CH_BOTTOM_FRONT_LEFT: u64 = ch(chan::BOTTOM_FRONT_LEFT);
pub const AV_CH_BOTTOM_FRONT_RIGHT: u64 = ch(chan::BOTTOM_FRONT_RIGHT);
pub const AV_CH_BINAURAL_LEFT: u64 = ch(chan::BINAURAL_LEFT);
pub const AV_CH_BINAURAL_RIGHT: u64 = ch(chan::BINAURAL_RIGHT);

pub const AV_CH_LAYOUT_MONO: u64 = AV_CH_FRONT_CENTER;
pub const AV_CH_LAYOUT_STEREO: u64 = AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT;
pub const AV_CH_LAYOUT_SURROUND: u64 = AV_CH_LAYOUT_STEREO | AV_CH_FRONT_CENTER;
pub const AV_CH_LAYOUT_5POINT0: u64 =
    AV_CH_LAYOUT_SURROUND | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
pub const AV_CH_LAYOUT_5POINT1: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_5POINT1POINT2: u64 =
    AV_CH_LAYOUT_5POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT4: u64 =
    AV_CH_LAYOUT_5POINT1POINT2 | AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT1: u64 =
    AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT1POINT2: u64 =
    AV_CH_LAYOUT_7POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_7POINT1POINT4: u64 =
    AV_CH_LAYOUT_7POINT1POINT2 | AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_3POINT1POINT2: u64 = (AV_CH_LAYOUT_SURROUND | AV_CH_LOW_FREQUENCY)
    | AV_CH_TOP_FRONT_LEFT
    | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_BINAURAL: u64 = AV_CH_BINAURAL_LEFT | AV_CH_BINAURAL_RIGHT;
pub const AV_CH_LAYOUT_7POINT2POINT3: u64 =
    AV_CH_LAYOUT_7POINT1POINT2 | AV_CH_TOP_BACK_CENTER | AV_CH_LOW_FREQUENCY_2;
pub const AV_CH_LAYOUT_9POINT1POINT4: u64 = AV_CH_LAYOUT_7POINT1POINT4
    | AV_CH_FRONT_LEFT_OF_CENTER
    | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_9POINT1POINT6: u64 =
    AV_CH_LAYOUT_9POINT1POINT4 | AV_CH_TOP_SIDE_LEFT | AV_CH_TOP_SIDE_RIGHT;
pub const AV_CH_LAYOUT_22POINT2: u64 = AV_CH_LAYOUT_9POINT1POINT6
    | AV_CH_BACK_CENTER
    | AV_CH_LOW_FREQUENCY_2
    | AV_CH_TOP_FRONT_CENTER
    | AV_CH_TOP_CENTER
    | AV_CH_TOP_BACK_CENTER
    | AV_CH_BOTTOM_FRONT_CENTER
    | AV_CH_BOTTOM_FRONT_LEFT
    | AV_CH_BOTTOM_FRONT_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT4_BACK: u64 = AV_CH_LAYOUT_5POINT1POINT4;

/// `ff_iamf_scalable_ch_layouts[10]` as channel masks.
pub const FF_IAMF_SCALABLE_CH_LAYOUTS: [u64; 10] = [
    AV_CH_LAYOUT_MONO,
    AV_CH_LAYOUT_STEREO,
    // "Loudspeaker configuration for Sound System B"
    AV_CH_LAYOUT_5POINT1,
    // "Loudspeaker configuration for Sound System C"
    AV_CH_LAYOUT_5POINT1POINT2,
    // "Loudspeaker configuration for Sound System D"
    AV_CH_LAYOUT_5POINT1POINT4,
    // "Loudspeaker configuration for Sound System I"
    AV_CH_LAYOUT_7POINT1,
    // "Loudspeaker configuration for Sound System I" + Ltf + Rtf
    AV_CH_LAYOUT_7POINT1POINT2,
    // "Loudspeaker configuration for Sound System J"
    AV_CH_LAYOUT_7POINT1POINT4,
    // Front subset of "Loudspeaker configuration for Sound System J"
    AV_CH_LAYOUT_3POINT1POINT2,
    // Binaural
    AV_CH_LAYOUT_BINAURAL,
];

/// `ff_iamf_expanded_scalable_ch_layouts[13]` as channel masks.
pub const FF_IAMF_EXPANDED_SCALABLE_CH_LAYOUTS: [u64; 13] = [
    // The low-frequency effects subset (LFE) of "Loudspeaker configuration for Sound System J"
    AV_CH_LOW_FREQUENCY,
    // The surround subset (Ls/Rs) of "Loudspeaker configuration for Sound System I"
    AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT,
    // The side surround subset (Lss/Rss) of "Loudspeaker configuration for Sound System J"
    AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT,
    // The rear surround subset (Lrs/Rrs) of "Loudspeaker configuration for Sound System J"
    AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT,
    // The top front subset (Ltf/Rtf) of "Loudspeaker configuration for Sound System J"
    AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT,
    // The top back subset (Ltb/Rtb) of "Loudspeaker configuration for Sound System J"
    AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT,
    // The top 4 channels (Ltf/Rtf/Ltb/Rtb) of "Loudspeaker configuration for Sound System J"
    AV_CH_TOP_FRONT_LEFT
        | AV_CH_TOP_FRONT_RIGHT
        | AV_CH_TOP_BACK_LEFT
        | AV_CH_TOP_BACK_RIGHT,
    // The front 3 channels (L/C/R)  of "Loudspeaker configuration for Sound System J"
    AV_CH_LAYOUT_SURROUND,
    // Subset of "Loudspeaker configuration for Sound System H"
    AV_CH_LAYOUT_9POINT1POINT6,
    // Front subset of "Loudspeaker configuration for Sound System H"
    AV_CH_LAYOUT_STEREO,
    // The side subset (SiL/SiR) of "Loudspeaker configuration for Sound System H"
    AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT,
    // The top side subset (TpSiL/TpSiR) of "Loudspeaker configuration for Sound System H"
    AV_CH_TOP_SIDE_LEFT | AV_CH_TOP_SIDE_RIGHT,
    // The top 6 channels (TpFL/TpFR/TpSiL/TpSiR/TpBL/TpBR) of "Loudspeaker configuration for Sound System H"
    AV_CH_TOP_FRONT_LEFT
        | AV_CH_TOP_FRONT_RIGHT
        | AV_CH_TOP_BACK_LEFT
        | AV_CH_TOP_BACK_RIGHT
        | AV_CH_TOP_SIDE_LEFT
        | AV_CH_TOP_SIDE_RIGHT,
];

/// `enum IAMF_Sound_System` (`iamf.h`).
pub mod sound_system {
    pub const A_0_2_0: u32 = 0;
    pub const B_0_5_0: u32 = 1;
    pub const C_2_5_0: u32 = 2;
    pub const D_4_5_0: u32 = 3;
    pub const E_4_5_1: u32 = 4;
    pub const F_3_7_0: u32 = 5;
    pub const G_4_9_0: u32 = 6;
    pub const H_9_10_3: u32 = 7;
    pub const I_0_7_0: u32 = 8;
    pub const J_4_7_0: u32 = 9;
    pub const N10_2_7_0: u32 = 10;
    pub const N11_2_3_0: u32 = 11;
    pub const N12_0_1_0: u32 = 12;
    pub const N13_9_1_6: u32 = 13;
}

/// `struct IAMFSoundSystemMap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IAMFSoundSystemMap {
    pub id: u32,
    pub layout: u64,
}

/// `ff_iamf_sound_system_map[14]`.
pub const FF_IAMF_SOUND_SYSTEM_MAP: [IAMFSoundSystemMap; 14] = [
    IAMFSoundSystemMap {
        id: sound_system::A_0_2_0,
        layout: AV_CH_LAYOUT_STEREO,
    },
    IAMFSoundSystemMap {
        id: sound_system::B_0_5_0,
        layout: AV_CH_LAYOUT_5POINT1,
    },
    IAMFSoundSystemMap {
        id: sound_system::C_2_5_0,
        layout: AV_CH_LAYOUT_5POINT1POINT2,
    },
    IAMFSoundSystemMap {
        id: sound_system::D_4_5_0,
        layout: AV_CH_LAYOUT_5POINT1POINT4,
    },
    IAMFSoundSystemMap {
        id: sound_system::E_4_5_1,
        layout: AV_CH_LAYOUT_5POINT1POINT4_BACK | AV_CH_BOTTOM_FRONT_CENTER,
    },
    IAMFSoundSystemMap {
        id: sound_system::F_3_7_0,
        layout: AV_CH_LAYOUT_7POINT2POINT3,
    },
    IAMFSoundSystemMap {
        id: sound_system::G_4_9_0,
        layout: AV_CH_LAYOUT_9POINT1POINT4,
    },
    IAMFSoundSystemMap {
        id: sound_system::H_9_10_3,
        layout: AV_CH_LAYOUT_22POINT2,
    },
    IAMFSoundSystemMap {
        id: sound_system::I_0_7_0,
        layout: AV_CH_LAYOUT_7POINT1,
    },
    IAMFSoundSystemMap {
        id: sound_system::J_4_7_0,
        layout: AV_CH_LAYOUT_7POINT1POINT4,
    },
    IAMFSoundSystemMap {
        id: sound_system::N10_2_7_0,
        layout: AV_CH_LAYOUT_7POINT1POINT2,
    },
    IAMFSoundSystemMap {
        id: sound_system::N11_2_3_0,
        layout: AV_CH_LAYOUT_3POINT1POINT2,
    },
    IAMFSoundSystemMap {
        id: sound_system::N12_0_1_0,
        layout: AV_CH_LAYOUT_MONO,
    },
    IAMFSoundSystemMap {
        id: sound_system::N13_9_1_6,
        layout: AV_CH_LAYOUT_9POINT1POINT6,
    },
];

/// Build the `AVChannelLayout` for a channel mask (`av_channel_layout_from_mask`
/// restricted to the masks used by the IAMF tables).
#[must_use]
pub fn channel_layout_from_mask(mask: u64) -> AVChannelLayout {
    AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: mask.count_ones() as i32,
        mask,
        map: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// libavutil/iamf.h structures
// ---------------------------------------------------------------------------

/// `AVIAMFMixGain` (defaults from `mix_gain_options`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVIAMFMixGain {
    pub subblock_duration: u32,
    pub animation_type: i32,
    pub start_point_value: AVRational,
    pub end_point_value: AVRational,
    pub control_point_value: AVRational,
    pub control_point_relative_time: AVRational,
}

impl Default for AVIAMFMixGain {
    fn default() -> Self {
        Self {
            subblock_duration: 1,
            animation_type: AV_IAMF_ANIMATION_TYPE_STEP as i32,
            start_point_value: AVRational::new(0, 1),
            end_point_value: AVRational::new(0, 1),
            control_point_value: AVRational::new(0, 1),
            control_point_relative_time: AVRational::new(0, 1),
        }
    }
}

/// `AVIAMFDemixingInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVIAMFDemixingInfo {
    pub subblock_duration: u32,
    pub dmixp_mode: u32,
}

impl Default for AVIAMFDemixingInfo {
    fn default() -> Self {
        Self {
            subblock_duration: 1,
            dmixp_mode: 0,
        }
    }
}

/// `AVIAMFReconGain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVIAMFReconGain {
    pub subblock_duration: u32,
    pub recon_gain: [[u8; 12]; 6],
}

impl Default for AVIAMFReconGain {
    fn default() -> Self {
        Self {
            subblock_duration: 1,
            recon_gain: [[0; 12]; 6],
        }
    }
}

/// Typed subblock payload (`AVIAMFParamDefinition` tail in C).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AVIAMFParamSubblock {
    MixGain(AVIAMFMixGain),
    Demixing(AVIAMFDemixingInfo),
    ReconGain(AVIAMFReconGain),
}

impl AVIAMFParamSubblock {
    #[must_use]
    pub fn subblock_duration(&self) -> u32 {
        match self {
            Self::MixGain(m) => m.subblock_duration,
            Self::Demixing(d) => d.subblock_duration,
            Self::ReconGain(r) => r.subblock_duration,
        }
    }

    pub fn set_subblock_duration(&mut self, v: u32) {
        match self {
            Self::MixGain(m) => m.subblock_duration = v,
            Self::Demixing(d) => d.subblock_duration = v,
            Self::ReconGain(r) => r.subblock_duration = v,
        }
    }
}

/// `AVIAMFParamDefinition` (header + subblock array).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVIAMFParamDefinition {
    pub type_: u32,
    pub parameter_id: u32,
    pub parameter_rate: u32,
    pub duration: u32,
    pub constant_subblock_duration: u32,
    pub nb_subblocks: u32,
    pub subblocks: Vec<AVIAMFParamSubblock>,
}

impl Default for AVIAMFParamDefinition {
    fn default() -> Self {
        Self {
            type_: AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN,
            parameter_id: 0,
            parameter_rate: 0,
            duration: 0,
            constant_subblock_duration: 0,
            nb_subblocks: 0,
            subblocks: Vec::new(),
        }
    }
}

impl AVIAMFParamDefinition {
    /// `av_iamf_param_definition_get_subblock()`.
    #[must_use]
    pub fn get_subblock(&self, idx: u32) -> Option<&AVIAMFParamSubblock> {
        debug_assert!(idx < self.nb_subblocks);
        self.subblocks.get(idx as usize)
    }

    /// Mutable `av_iamf_param_definition_get_subblock()`.
    pub fn get_subblock_mut(&mut self, idx: u32) -> Option<&mut AVIAMFParamSubblock> {
        debug_assert!(idx < self.nb_subblocks);
        self.subblocks.get_mut(idx as usize)
    }

    /// The C `param_size`: `subblocks_offset + subblock_size * nb_subblocks`.
    /// In the Rust model the size is defined by the side-data serialization
    /// (see [`AVIAMFParamDefinition::to_side_data`]); this helper keeps the
    /// C comparison semantics available as `param_a == param_b`.
    #[must_use]
    pub fn param_size(&self) -> usize {
        self.to_side_data().len()
    }

    /// Serialize the definition into packet side data bytes.
    ///
    /// C stores the raw `AVIAMFParamDefinition` allocation (header fields
    /// included) in `AV_PKT_DATA_IAMF_*_PARAM` side data. The Rust model
    /// uses this documented little-endian layout instead (same field set,
    /// no ABI padding):
    ///
    /// `type u32, parameter_id u32, parameter_rate u32, duration u32,
    /// constant_subblock_duration u32, nb_subblocks u32`, then for each
    /// subblock its payload:
    /// * mix gain: `subblock_duration u32, animation_type u32,
    ///   start.num i32, start.den i32, end.num i32, end.den i32,
    ///   control.num i32, control.den i32, ctrl_time.num i32,
    ///   ctrl_time.den i32`
    /// * demixing: `subblock_duration u32, dmixp_mode u32`
    /// * recon gain: `subblock_duration u32`, then 6x12 gain bytes.
    #[must_use]
    pub fn to_side_data(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for v in [
            self.type_,
            self.parameter_id,
            self.parameter_rate,
            self.duration,
            self.constant_subblock_duration,
            self.nb_subblocks,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for sb in &self.subblocks {
            match sb {
                AVIAMFParamSubblock::MixGain(m) => {
                    out.extend_from_slice(&m.subblock_duration.to_le_bytes());
                    out.extend_from_slice(&(m.animation_type as u32).to_le_bytes());
                    for q in [
                        m.start_point_value,
                        m.end_point_value,
                        m.control_point_value,
                        m.control_point_relative_time,
                    ] {
                        out.extend_from_slice(&q.num.to_le_bytes());
                        out.extend_from_slice(&q.den.to_le_bytes());
                    }
                }
                AVIAMFParamSubblock::Demixing(d) => {
                    out.extend_from_slice(&d.subblock_duration.to_le_bytes());
                    out.extend_from_slice(&d.dmixp_mode.to_le_bytes());
                }
                AVIAMFParamSubblock::ReconGain(r) => {
                    out.extend_from_slice(&r.subblock_duration.to_le_bytes());
                    for layer in &r.recon_gain {
                        out.extend_from_slice(layer);
                    }
                }
            }
        }
        out
    }

    /// Inverse of [`AVIAMFParamDefinition::to_side_data`].
    pub fn from_side_data(data: &[u8]) -> Result<Self, i32> {
        use rustmpeg_util::AVERROR_INVALIDDATA;
        let mut r = SideDataReader { data, pos: 0 };
        let type_ = r.u32()?;
        let parameter_id = r.u32()?;
        let parameter_rate = r.u32()?;
        let duration = r.u32()?;
        let constant_subblock_duration = r.u32()?;
        let nb_subblocks = r.u32()?;
        if type_ > AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut subblocks = Vec::with_capacity(nb_subblocks.min(1024) as usize);
        for _ in 0..nb_subblocks {
            let subblock_duration = r.u32()?;
            let sb = match type_ {
                AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN => {
                    let animation_type = r.u32()? as i32;
                    let start_point_value = r.q()?;
                    let end_point_value = r.q()?;
                    let control_point_value = r.q()?;
                    let control_point_relative_time = r.q()?;
                    AVIAMFParamSubblock::MixGain(AVIAMFMixGain {
                        subblock_duration,
                        animation_type,
                        start_point_value,
                        end_point_value,
                        control_point_value,
                        control_point_relative_time,
                    })
                }
                AV_IAMF_PARAMETER_DEFINITION_DEMIXING => {
                    let dmixp_mode = r.u32()?;
                    AVIAMFParamSubblock::Demixing(AVIAMFDemixingInfo {
                        subblock_duration,
                        dmixp_mode,
                    })
                }
                _ => {
                    let mut recon_gain = [[0u8; 12]; 6];
                    for layer in &mut recon_gain {
                        let bytes = r.bytes(12)?;
                        layer.copy_from_slice(bytes);
                    }
                    AVIAMFParamSubblock::ReconGain(AVIAMFReconGain {
                        subblock_duration,
                        recon_gain,
                    })
                }
            };
            subblocks.push(sb);
        }
        if r.pos != data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(Self {
            type_,
            parameter_id,
            parameter_rate,
            duration,
            constant_subblock_duration,
            nb_subblocks,
            subblocks,
        })
    }
}

struct SideDataReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SideDataReader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], i32> {
        let end = self.pos.checked_add(n).ok_or(-22i32)?;
        let out = self.data.get(self.pos..end).ok_or(-22i32)?;
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, i32> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn q(&mut self) -> Result<AVRational, i32> {
        let num = self.u32()? as i32;
        let den = self.u32()? as i32;
        Ok(AVRational::new(num, den))
    }
}

/// `av_iamf_param_definition_alloc()`: header defaults plus `nb_subblocks`
/// default-initialized typed subblocks. `None` for an unknown type (C: NULL).
#[must_use]
pub fn av_iamf_param_definition_alloc(
    type_: u32,
    nb_subblocks: u32,
) -> Option<AVIAMFParamDefinition> {
    let mut subblocks = Vec::new();
    for _ in 0..nb_subblocks {
        subblocks.push(match type_ {
            AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN => {
                AVIAMFParamSubblock::MixGain(AVIAMFMixGain::default())
            }
            AV_IAMF_PARAMETER_DEFINITION_DEMIXING => {
                AVIAMFParamSubblock::Demixing(AVIAMFDemixingInfo::default())
            }
            AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN => {
                AVIAMFParamSubblock::ReconGain(AVIAMFReconGain::default())
            }
            _ => return None,
        });
    }
    Some(AVIAMFParamDefinition {
        type_,
        nb_subblocks,
        subblocks,
        ..Default::default()
    })
}

/// `AVIAMFLayer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVIAMFLayer {
    pub ch_layout: AVChannelLayout,
    pub flags: u32,
    pub output_gain_flags: u32,
    pub output_gain: AVRational,
    pub ambisonics_mode: i32,
    pub demixing_matrix: Vec<AVRational>,
}

impl Default for AVIAMFLayer {
    fn default() -> Self {
        Self {
            ch_layout: AVChannelLayout::default(),
            flags: 0,
            output_gain_flags: 0,
            output_gain: AVRational::new(0, 1),
            ambisonics_mode: AV_IAMF_AMBISONICS_MODE_MONO,
            demixing_matrix: Vec::new(),
        }
    }
}

impl AVIAMFLayer {
    /// `nb_demixing_matrix` (C field; derived from the array here).
    #[must_use]
    pub fn nb_demixing_matrix(&self) -> u32 {
        self.demixing_matrix.len() as u32
    }
}

/// `AVIAMFAudioElement`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVIAMFAudioElement {
    pub layers: Vec<AVIAMFLayer>,
    pub demixing_info: Option<AVIAMFParamDefinition>,
    pub recon_gain_info: Option<AVIAMFParamDefinition>,
    pub audio_element_type: i32,
    pub default_w: u32,
}

impl AVIAMFAudioElement {
    /// `av_iamf_audio_element_add_layer()`.
    pub fn add_layer(&mut self) -> &mut AVIAMFLayer {
        self.layers.push(AVIAMFLayer::default());
        self.layers.last_mut().unwrap()
    }

    /// `nb_layers` (C field).
    #[must_use]
    pub fn nb_layers(&self) -> u32 {
        self.layers.len() as u32
    }
}

/// `AVIAMFSubmixElement`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVIAMFSubmixElement {
    pub audio_element_id: u32,
    pub element_mix_config: Option<AVIAMFParamDefinition>,
    pub default_mix_gain: AVRational,
    pub headphones_rendering_mode: i32,
    pub annotations: Option<AVDictionary>,
}

/// `AVIAMFSubmixLayout`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVIAMFSubmixLayout {
    pub layout_type: i32,
    pub sound_system: AVChannelLayout,
    pub integrated_loudness: AVRational,
    pub digital_peak: AVRational,
    pub true_peak: AVRational,
    pub dialogue_anchored_loudness: AVRational,
    pub album_anchored_loudness: AVRational,
}

impl Default for AVIAMFSubmixLayout {
    fn default() -> Self {
        Self {
            layout_type: AV_IAMF_SUBMIX_LAYOUT_TYPE_LOUDSPEAKERS,
            sound_system: AVChannelLayout::default(),
            integrated_loudness: AVRational::new(0, 1),
            digital_peak: AVRational::new(0, 1),
            true_peak: AVRational::new(0, 1),
            dialogue_anchored_loudness: AVRational::new(0, 1),
            album_anchored_loudness: AVRational::new(0, 1),
        }
    }
}

/// `AVIAMFSubmix`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVIAMFSubmix {
    pub elements: Vec<AVIAMFSubmixElement>,
    pub layouts: Vec<AVIAMFSubmixLayout>,
    pub output_mix_config: Option<AVIAMFParamDefinition>,
    pub default_mix_gain: AVRational,
}

impl AVIAMFSubmix {
    /// `av_iamf_submix_add_element()`.
    pub fn add_element(&mut self) -> &mut AVIAMFSubmixElement {
        self.elements.push(AVIAMFSubmixElement::default());
        self.elements.last_mut().unwrap()
    }

    /// `av_iamf_submix_add_layout()`.
    pub fn add_layout(&mut self) -> &mut AVIAMFSubmixLayout {
        self.layouts.push(AVIAMFSubmixLayout::default());
        self.layouts.last_mut().unwrap()
    }

    /// `nb_elements` (C field).
    #[must_use]
    pub fn nb_elements(&self) -> u32 {
        self.elements.len() as u32
    }

    /// `nb_layouts` (C field).
    #[must_use]
    pub fn nb_layouts(&self) -> u32 {
        self.layouts.len() as u32
    }
}

/// `AVIAMFMixPresentation`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVIAMFMixPresentation {
    pub submixes: Vec<AVIAMFSubmix>,
    pub annotations: Option<AVDictionary>,
}

impl AVIAMFMixPresentation {
    /// `av_iamf_mix_presentation_add_submix()`.
    pub fn add_submix(&mut self) -> &mut AVIAMFSubmix {
        self.submixes.push(AVIAMFSubmix::default());
        self.submixes.last_mut().unwrap()
    }

    /// `nb_submixes` (C field).
    #[must_use]
    pub fn nb_submixes(&self) -> u32 {
        self.submixes.len() as u32
    }
}

// ---------------------------------------------------------------------------
// libavformat/iamf.h structures
// ---------------------------------------------------------------------------

/// `IAMFCodecConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IAMFCodecConfig {
    pub codec_config_id: u32,
    pub codec_id: i32,
    pub codec_tag: u32,
    pub nb_samples: u32,
    pub audio_roll_distance: i32,
    pub sample_rate: i32,
    pub extradata: Vec<u8>,
}

impl IAMFCodecConfig {
    /// `extradata_size` (C field).
    #[must_use]
    pub fn extradata_size(&self) -> usize {
        self.extradata.len()
    }
}

/// `IAMFLayer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IAMFLayer {
    pub substream_count: u32,
    pub coupled_substream_count: u32,
}

/// `IAMFSubStream`.
#[derive(Debug, Clone, Default)]
pub struct IAMFSubStream {
    pub audio_substream_id: u32,
    /// Demux side codec parameters.
    pub codecpar: rustmpeg_codec_core::codec_par::AVCodecParameters,
}

impl PartialEq for IAMFSubStream {
    fn eq(&self, other: &Self) -> bool {
        // `AVCodecParameters` in this workspace has no PartialEq; compare the
        // fields IAMF sets or consumes.
        self.audio_substream_id == other.audio_substream_id
            && self.codecpar.codec_type == other.codecpar.codec_type
            && self.codecpar.codec_id == other.codecpar.codec_id
            && self.codecpar.codec_tag == other.codecpar.codec_tag
            && self.codecpar.extradata == other.codecpar.extradata
            && self.codecpar.sample_rate == other.codecpar.sample_rate
            && self.codecpar.ch_layout == other.codecpar.ch_layout
            && self.codecpar.frame_size == other.codecpar.frame_size
            && self.codecpar.seek_preroll == other.codecpar.seek_preroll
    }
}

impl Eq for IAMFSubStream {}

/// `IAMFAudioElement`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IAMFAudioElement {
    pub element: AVIAMFAudioElement,
    pub audio_element_id: u32,
    pub substreams: Vec<IAMFSubStream>,
    pub codec_config_id: u32,
    pub layers: Vec<IAMFLayer>,
}

impl IAMFAudioElement {
    /// `nb_substreams` (C field).
    #[must_use]
    pub fn nb_substreams(&self) -> u32 {
        self.substreams.len() as u32
    }

    /// `nb_layers` (C field).
    #[must_use]
    pub fn nb_layers(&self) -> u32 {
        self.layers.len() as u32
    }
}

/// `IAMFMixPresentation`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IAMFMixPresentation {
    pub mix: AVIAMFMixPresentation,
    pub mix_presentation_id: u32,
    /// Demux side language labels.
    pub language_label: Vec<String>,
}

/// `IAMFParamDefinition`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IAMFParamDefinition {
    /// C `const IAMFAudioElement *audio_element`: index into
    /// [`IAMFContext::audio_elements`] (`None` = NULL).
    pub audio_element: Option<usize>,
    pub param: AVIAMFParamDefinition,
    pub mode: i32,
}

/// `IAMFContext`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IAMFContext {
    pub codec_configs: Vec<IAMFCodecConfig>,
    pub audio_elements: Vec<IAMFAudioElement>,
    pub mix_presentations: Vec<IAMFMixPresentation>,
    pub param_definitions: Vec<IAMFParamDefinition>,
}

impl IAMFContext {
    /// `ff_iamf_get_codec_config()`: last match wins (C keeps overwriting).
    #[must_use]
    pub fn get_codec_config(&self, codec_config_id: u32) -> Option<&IAMFCodecConfig> {
        self.codec_configs
            .iter()
            .rev()
            .find(|c| c.codec_config_id == codec_config_id)
    }

    /// `ff_iamf_get_param_definition()`: first match wins.
    #[must_use]
    pub fn get_param_definition(&self, parameter_id: u32) -> Option<&IAMFParamDefinition> {
        self.param_definitions
            .iter()
            .find(|p| p.param.parameter_id == parameter_id)
    }

    /// Mutable `ff_iamf_get_param_definition()`.
    pub fn get_param_definition_mut(
        &mut self,
        parameter_id: u32,
    ) -> Option<&mut IAMFParamDefinition> {
        self.param_definitions
            .iter_mut()
            .find(|p| p.param.parameter_id == parameter_id)
    }

    /// `ff_iamf_uninit_context()`: reset every list.
    pub fn uninit(&mut self) {
        *self = Self::default();
    }

    /// `ff_iamf_get_codec_config` where a missing id must not crash the
    /// parser: C dereferences the NULL result, which the Rust port turns
    /// into an `AVERROR_INVALIDDATA` error before use.
    pub fn require_codec_config(&self, id: u32) -> Result<&IAMFCodecConfig, i32> {
        self.get_codec_config(id)
            .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)
    }
}

// ---------------------------------------------------------------------------
// Stream groups (`AVStreamGroup` subset)
// ---------------------------------------------------------------------------

/// `AVStreamGroup.params` for the IAMF group types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamGroupParams {
    IamfAudioElement(AVIAMFAudioElement),
    IamfMixPresentation(AVIAMFMixPresentation),
}

/// `AVStreamGroup` (subset used by IAMF).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamGroup {
    pub index: i64,
    pub id: i64,
    pub type_: i32,
    /// `entries[].stream` as stream indices.
    pub stream_indexes: Vec<i32>,
    pub params: StreamGroupParams,
    /// `stg->metadata`.
    pub metadata: Option<AVDictionary>,
}

impl StreamGroup {
    #[must_use]
    pub fn new(index: i64, type_: i32, params: StreamGroupParams) -> Self {
        Self {
            index,
            id: 0,
            type_,
            stream_indexes: Vec::new(),
            params,
            metadata: None,
        }
    }

    /// `avformat_stream_group_add_stream()`: `AVERROR(EEXIST)` for a
    /// duplicate entry.
    pub fn add_stream(&mut self, stream_index: i32) -> Result<(), i32> {
        if self.stream_indexes.contains(&stream_index) {
            return Err(rustmpeg_util::error::averror(17)); // EEXIST
        }
        self.stream_indexes.push(stream_index);
        Ok(())
    }

    /// `nb_entries` (C field).
    #[must_use]
    pub fn nb_entries(&self) -> usize {
        self.stream_indexes.len()
    }
}

/// `av_dict_count()` helper for an optional dictionary.
#[must_use]
pub fn dict_count(dict: Option<&AVDictionary>) -> u32 {
    rustmpeg_util::opt::av_dict_count(dict) as u32
}

/// `av_dict_iterate()` first entry of an optional dictionary.
#[must_use]
pub fn dict_first(dict: Option<&AVDictionary>) -> Option<&rustmpeg_util::opt::AVDictionaryEntry> {
    av_dict_iterate(dict, None)
}

// ---------------------------------------------------------------------------
// Small libavutil helpers used by the ported code
// ---------------------------------------------------------------------------

/// `av_make_q()`.
#[must_use]
pub const fn av_make_q(num: i32, den: i32) -> AVRational {
    AVRational { num, den }
}

/// `sign_extend(x, bits)`.
#[must_use]
pub const fn sign_extend(x: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (x << shift) >> shift
}

/// `MKTAG(a,b,c,d)`.
#[must_use]
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `MKBETAG(a,b,c,d)`.
#[must_use]
pub const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
}

/// `AV_RL32`.
#[must_use]
pub fn av_rl32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

/// `AV_RB16`.
#[must_use]
pub fn av_rb16(p: &[u8]) -> u16 {
    u16::from_be_bytes([p[0], p[1]])
}

/// `AV_RB24`.
#[must_use]
pub fn av_rb24(p: &[u8]) -> u32 {
    ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32
}

/// `AV_RB32`.
#[must_use]
pub fn av_rb32(p: &[u8]) -> u32 {
    u32::from_be_bytes([p[0], p[1], p[2], p[3]])
}

/// `AV_WB32A`.
pub fn av_wb32(p: &mut [u8], v: u32) {
    p[..4].copy_from_slice(&v.to_be_bytes());
}

/// `AV_WL32A`.
pub fn av_wl32(p: &mut [u8], v: u32) {
    p[..4].copy_from_slice(&v.to_le_bytes());
}

/// `AV_WB16A`.
pub fn av_wb16(p: &mut [u8], v: u16) {
    p[..2].copy_from_slice(&v.to_be_bytes());
}

/// `AV_WL16A`.
pub fn av_wl16(p: &mut [u8], v: u16) {
    p[..2].copy_from_slice(&v.to_le_bytes());
}

/// `AV_WB8`.
pub fn av_wb8(p: &mut [u8], v: u8) {
    p[0] = v;
}

/// `AV_RL8`.
#[must_use]
pub fn av_rl8(p: &[u8]) -> u8 {
    p[0]
}

/// `AV_RL16A`.
#[must_use]
pub fn av_rl16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

/// `AV_RL32A`.
#[must_use]
pub fn av_rl32a(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

/// `AV_RB16A`.
#[must_use]
pub fn av_rb16a(p: &[u8]) -> u16 {
    u16::from_be_bytes([p[0], p[1]])
}

/// `AV_RB32A`.
#[must_use]
pub fn av_rb32a(p: &[u8]) -> u32 {
    u32::from_be_bytes([p[0], p[1], p[2], p[3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_layout_tables_match_header_macros() {
        // 5.1 = FL FR FC LFE SL SR
        assert_eq!(AV_CH_LAYOUT_5POINT1.count_ones(), 6);
        assert_eq!(AV_CH_LAYOUT_7POINT1.count_ones(), 8);
        assert_eq!(AV_CH_LAYOUT_7POINT1POINT4.count_ones(), 12);
        assert_eq!(AV_CH_LAYOUT_22POINT2.count_ones(), 24);
        assert_eq!(AV_CH_LAYOUT_BINAURAL, (1 << 61) | (1 << 62));
        assert_eq!(FF_IAMF_SCALABLE_CH_LAYOUTS.len(), 10);
        assert_eq!(FF_IAMF_EXPANDED_SCALABLE_CH_LAYOUTS.len(), 13);
        assert_eq!(FF_IAMF_SOUND_SYSTEM_MAP.len(), 14);
    }

    #[test]
    fn param_definition_alloc_defaults() {
        let p = av_iamf_param_definition_alloc(AV_IAMF_PARAMETER_DEFINITION_DEMIXING, 2).unwrap();
        assert_eq!(p.nb_subblocks, 2);
        assert_eq!(p.subblocks.len(), 2);
        match &p.subblocks[0] {
            AVIAMFParamSubblock::Demixing(d) => {
                assert_eq!(d.subblock_duration, 1);
                assert_eq!(d.dmixp_mode, 0);
            }
            _ => panic!("wrong subblock type"),
        }
        assert!(av_iamf_param_definition_alloc(3, 1).is_none());
    }

    #[test]
    fn param_side_data_roundtrip() {
        let mut p = av_iamf_param_definition_alloc(
            AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN,
            1,
        )
        .unwrap();
        if let AVIAMFParamSubblock::MixGain(m) = &mut p.subblocks[0] {
            m.animation_type = AV_IAMF_ANIMATION_TYPE_BEZIER as i32;
            m.start_point_value = AVRational::new(-3, 8);
            m.control_point_relative_time = AVRational::new(1, 2);
        }
        let bytes = p.to_side_data();
        let q = AVIAMFParamDefinition::from_side_data(&bytes).unwrap();
        assert_eq!(p, q);
        assert!(AVIAMFParamDefinition::from_side_data(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn sign_extend_matches_c_macro() {
        assert_eq!(sign_extend(0xffff, 16), -1);
        assert_eq!(sign_extend(0x7fff, 16), 32767);
        assert_eq!(sign_extend(0x8000, 16), -32768);
    }
}
