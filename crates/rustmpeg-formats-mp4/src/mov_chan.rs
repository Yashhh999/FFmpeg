//! `libavformat/mov_chan.c` (FFmpeg release/9.1) literal port: MOV `chan`
//! and ISO/IEC 23001-8 `chnl` channel-layout reading/writing.
//!
//! Workspace mappings (the C types do not exist verbatim here):
//! * `AVChannelLayout`/`AVChannelCustom`/`AV_CHAN_*` -> `rustmpeg_util::frame`.
//! * `AVIOContext` -> `rustmpeg_format_core::aviobuf::AVIOContext`.
//! * `AVFormatContext`/`AVStream` logging is dropped; the stream's
//!   `codecpar->ch_layout` is passed explicitly as `&mut AVChannelLayout`, and
//!   `s->strict_std_compliance >= FF_COMPLIANCE_STRICT` becomes a `strict`
//!   boolean argument of [`ff_mov_read_chan`].
//! * `ff_mov_get_channel_layout_tag()` takes `codec_id` + `&AVChannelLayout`
//!   instead of `AVCodecParameters` (the codec-core `ChannelLayout` is a mask
//!   view without order/map).
//!
//! Documented limits: `av_malloc` failure is not modeled (Rust allocation
//! aborts); `av_log` diagnostics are omitted.

#![allow(non_upper_case_globals, dead_code)]

use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_util::frame::{
    AVChannelCustom, AVChannelLayout, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL,
    AV_CHANNEL_ORDER_CUSTOM, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC,
    AV_CHAN_AMBISONIC_BASE, AV_CHAN_NONE, AV_CHAN_UNKNOWN, AV_CHAN_UNUSED,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

// `AVERROR(EINVAL)`, `AVERROR(ENOMEM)`, `AVERROR(ENOSYS)` (frame.rs style).
const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const ENOSYS: i32 = -38;

// ---------------------------------------------------------------------------
// `libavutil/channel_layout.h` AVChannel values (release/9.1)
// ---------------------------------------------------------------------------

const AV_CHAN_FRONT_LEFT: i32 = 0;
const AV_CHAN_FRONT_RIGHT: i32 = 1;
const AV_CHAN_FRONT_CENTER: i32 = 2;
const AV_CHAN_LOW_FREQUENCY: i32 = 3;
const AV_CHAN_BACK_LEFT: i32 = 4;
const AV_CHAN_BACK_RIGHT: i32 = 5;
const AV_CHAN_FRONT_LEFT_OF_CENTER: i32 = 6;
const AV_CHAN_FRONT_RIGHT_OF_CENTER: i32 = 7;
const AV_CHAN_BACK_CENTER: i32 = 8;
const AV_CHAN_SIDE_LEFT: i32 = 9;
const AV_CHAN_SIDE_RIGHT: i32 = 10;
const AV_CHAN_TOP_CENTER: i32 = 11;
const AV_CHAN_TOP_FRONT_LEFT: i32 = 12;
const AV_CHAN_TOP_FRONT_CENTER: i32 = 13;
const AV_CHAN_TOP_FRONT_RIGHT: i32 = 14;
const AV_CHAN_TOP_BACK_LEFT: i32 = 15;
const AV_CHAN_TOP_BACK_CENTER: i32 = 16;
const AV_CHAN_TOP_BACK_RIGHT: i32 = 17;
const AV_CHAN_STEREO_LEFT: i32 = 29;
const AV_CHAN_STEREO_RIGHT: i32 = 30;
const AV_CHAN_WIDE_LEFT: i32 = 31;
const AV_CHAN_WIDE_RIGHT: i32 = 32;
const AV_CHAN_SURROUND_DIRECT_LEFT: i32 = 33;
const AV_CHAN_SURROUND_DIRECT_RIGHT: i32 = 34;
const AV_CHAN_LOW_FREQUENCY_2: i32 = 35;
const AV_CHAN_TOP_SIDE_LEFT: i32 = 36;
const AV_CHAN_TOP_SIDE_RIGHT: i32 = 37;
const AV_CHAN_BOTTOM_FRONT_CENTER: i32 = 38;
const AV_CHAN_BOTTOM_FRONT_LEFT: i32 = 39;
const AV_CHAN_BOTTOM_FRONT_RIGHT: i32 = 40;
const AV_CHAN_SIDE_SURROUND_LEFT: i32 = 41;
const AV_CHAN_SIDE_SURROUND_RIGHT: i32 = 42;
const AV_CHAN_TOP_SURROUND_LEFT: i32 = 43;
const AV_CHAN_TOP_SURROUND_RIGHT: i32 = 44;

// ---------------------------------------------------------------------------
// `mov_chan.c` channel aliases
// ---------------------------------------------------------------------------

const c_L: i32 = AV_CHAN_FRONT_LEFT;
const c_R: i32 = AV_CHAN_FRONT_RIGHT;
const c_C: i32 = AV_CHAN_FRONT_CENTER;
const c_LFE: i32 = AV_CHAN_LOW_FREQUENCY;
const c_Rls: i32 = AV_CHAN_BACK_LEFT;
const c_Rrs: i32 = AV_CHAN_BACK_RIGHT;
const c_Lc: i32 = AV_CHAN_FRONT_LEFT_OF_CENTER;
const c_Rc: i32 = AV_CHAN_FRONT_RIGHT_OF_CENTER;
const c_Cs: i32 = AV_CHAN_BACK_CENTER;
const c_Ls: i32 = AV_CHAN_SIDE_LEFT;
const c_Rs: i32 = AV_CHAN_SIDE_RIGHT;
const c_Ts: i32 = AV_CHAN_TOP_CENTER;
const c_Vhl: i32 = AV_CHAN_TOP_FRONT_LEFT;
const c_Vhc: i32 = AV_CHAN_TOP_FRONT_CENTER;
const c_Vhr: i32 = AV_CHAN_TOP_FRONT_RIGHT;
const c_Rlt: i32 = AV_CHAN_TOP_BACK_LEFT;
const c_Rrt: i32 = AV_CHAN_TOP_BACK_RIGHT;
const c_Lt: i32 = AV_CHAN_STEREO_LEFT;
const c_Rt: i32 = AV_CHAN_STEREO_RIGHT;
const c_Lw: i32 = AV_CHAN_WIDE_LEFT;
const c_Rw: i32 = AV_CHAN_WIDE_RIGHT;
const c_Lsd: i32 = AV_CHAN_SURROUND_DIRECT_LEFT;
const c_Rsd: i32 = AV_CHAN_SURROUND_DIRECT_RIGHT;
const c_LFE2: i32 = AV_CHAN_LOW_FREQUENCY_2;
const c_W: i32 = AV_CHAN_AMBISONIC_BASE;
const c_Y: i32 = AV_CHAN_AMBISONIC_BASE + 1;
const c_Z: i32 = AV_CHAN_AMBISONIC_BASE + 2;
const c_X: i32 = AV_CHAN_AMBISONIC_BASE + 3;
/* The following have no exact counterparts */
const c_LFE1: i32 = AV_CHAN_LOW_FREQUENCY;
const c_Csd: i32 = AV_CHAN_NONE;
const c_HI: i32 = AV_CHAN_NONE;
const c_VI: i32 = AV_CHAN_NONE;
const c_Haptic: i32 = AV_CHAN_NONE;

// ---------------------------------------------------------------------------
// `mov_chan.c` ISO/IEC 23001-8 aliases
// ---------------------------------------------------------------------------

const iso_L: i32 = AV_CHAN_FRONT_LEFT;
const iso_R: i32 = AV_CHAN_FRONT_RIGHT;
const iso_C: i32 = AV_CHAN_FRONT_CENTER;
const iso_LFE: i32 = AV_CHAN_LOW_FREQUENCY;
const iso_Lsr: i32 = AV_CHAN_BACK_LEFT;
const iso_Rsr: i32 = AV_CHAN_BACK_RIGHT;
const iso_Lc: i32 = AV_CHAN_FRONT_LEFT_OF_CENTER;
const iso_Rc: i32 = AV_CHAN_FRONT_RIGHT_OF_CENTER;
const iso_Cs: i32 = AV_CHAN_BACK_CENTER;
const iso_Ls: i32 = AV_CHAN_SIDE_LEFT;
const iso_Rs: i32 = AV_CHAN_SIDE_RIGHT;
const iso_Ts: i32 = AV_CHAN_TOP_CENTER;
const iso_Lv: i32 = AV_CHAN_TOP_FRONT_LEFT;
const iso_Cv: i32 = AV_CHAN_TOP_FRONT_CENTER;
const iso_Rv: i32 = AV_CHAN_TOP_FRONT_RIGHT;
const iso_Lvr: i32 = AV_CHAN_TOP_BACK_LEFT;
const iso_Cvr: i32 = AV_CHAN_TOP_BACK_CENTER;
const iso_Rvr: i32 = AV_CHAN_TOP_BACK_RIGHT;
const iso_Lw: i32 = AV_CHAN_WIDE_LEFT;
const iso_Rw: i32 = AV_CHAN_WIDE_RIGHT;
const iso_Lsd: i32 = AV_CHAN_SURROUND_DIRECT_LEFT;
const iso_Rsd: i32 = AV_CHAN_SURROUND_DIRECT_RIGHT;
const iso_LFE2: i32 = AV_CHAN_LOW_FREQUENCY_2;
const iso_Lvss: i32 = AV_CHAN_TOP_SIDE_LEFT;
const iso_Rvss: i32 = AV_CHAN_TOP_SIDE_RIGHT;
const iso_Cb: i32 = AV_CHAN_BOTTOM_FRONT_CENTER;
const iso_Lb: i32 = AV_CHAN_BOTTOM_FRONT_LEFT;
const iso_Rb: i32 = AV_CHAN_BOTTOM_FRONT_RIGHT;
const iso_Lss: i32 = AV_CHAN_SIDE_SURROUND_LEFT;
const iso_Rss: i32 = AV_CHAN_SIDE_SURROUND_RIGHT;
/* The following have no exact counterparts */
const iso_Lvs: i32 = AV_CHAN_NONE;
const iso_Rvs: i32 = AV_CHAN_NONE;

// ---------------------------------------------------------------------------
// `mov_chan.h` MovChannelLayoutTag values
// ---------------------------------------------------------------------------

pub const MOV_CH_LAYOUT_UNKNOWN: u32 = 0xFFFF0000;
pub const MOV_CH_LAYOUT_USE_DESCRIPTIONS: u32 = (0 << 16) | 0;
pub const MOV_CH_LAYOUT_USE_BITMAP: u32 = (1 << 16) | 0;
pub const MOV_CH_LAYOUT_DISCRETEINORDER: u32 = (147 << 16) | 0;
pub const MOV_CH_LAYOUT_MONO: u32 = (100 << 16) | 1;
pub const MOV_CH_LAYOUT_STEREO: u32 = (101 << 16) | 2;
pub const MOV_CH_LAYOUT_STEREOHEADPHONES: u32 = (102 << 16) | 2;
pub const MOV_CH_LAYOUT_MATRIXSTEREO: u32 = (103 << 16) | 2;
pub const MOV_CH_LAYOUT_MIDSIDE: u32 = (104 << 16) | 2;
pub const MOV_CH_LAYOUT_XY: u32 = (105 << 16) | 2;
pub const MOV_CH_LAYOUT_BINAURAL: u32 = (106 << 16) | 2;
pub const MOV_CH_LAYOUT_AMBISONIC_B_FORMAT: u32 = (107 << 16) | 4;
pub const MOV_CH_LAYOUT_QUADRAPHONIC: u32 = (108 << 16) | 4;
pub const MOV_CH_LAYOUT_PENTAGONAL: u32 = (109 << 16) | 5;
pub const MOV_CH_LAYOUT_HEXAGONAL: u32 = (110 << 16) | 6;
pub const MOV_CH_LAYOUT_OCTAGONAL: u32 = (111 << 16) | 8;
pub const MOV_CH_LAYOUT_CUBE: u32 = (112 << 16) | 8;
pub const MOV_CH_LAYOUT_MPEG_3_0_A: u32 = (113 << 16) | 3;
pub const MOV_CH_LAYOUT_MPEG_3_0_B: u32 = (114 << 16) | 3;
pub const MOV_CH_LAYOUT_MPEG_4_0_A: u32 = (115 << 16) | 4;
pub const MOV_CH_LAYOUT_MPEG_4_0_B: u32 = (116 << 16) | 4;
pub const MOV_CH_LAYOUT_MPEG_5_0_A: u32 = (117 << 16) | 5;
pub const MOV_CH_LAYOUT_MPEG_5_0_B: u32 = (118 << 16) | 5;
pub const MOV_CH_LAYOUT_MPEG_5_0_C: u32 = (119 << 16) | 5;
pub const MOV_CH_LAYOUT_MPEG_5_0_D: u32 = (120 << 16) | 5;
pub const MOV_CH_LAYOUT_MPEG_5_1_A: u32 = (121 << 16) | 6;
pub const MOV_CH_LAYOUT_MPEG_5_1_B: u32 = (122 << 16) | 6;
pub const MOV_CH_LAYOUT_MPEG_5_1_C: u32 = (123 << 16) | 6;
pub const MOV_CH_LAYOUT_MPEG_5_1_D: u32 = (124 << 16) | 6;
pub const MOV_CH_LAYOUT_MPEG_6_1_A: u32 = (125 << 16) | 7;
pub const MOV_CH_LAYOUT_MPEG_7_1_A: u32 = (126 << 16) | 8;
pub const MOV_CH_LAYOUT_MPEG_7_1_B: u32 = (127 << 16) | 8;
pub const MOV_CH_LAYOUT_MPEG_7_1_C: u32 = (128 << 16) | 8;
pub const MOV_CH_LAYOUT_EMAGIC_DEFAULT_7_1: u32 = (129 << 16) | 8;
pub const MOV_CH_LAYOUT_SMPTE_DTV: u32 = (130 << 16) | 8;
pub const MOV_CH_LAYOUT_ITU_2_1: u32 = (131 << 16) | 3;
pub const MOV_CH_LAYOUT_ITU_2_2: u32 = (132 << 16) | 4;
pub const MOV_CH_LAYOUT_DVD_4: u32 = (133 << 16) | 3;
pub const MOV_CH_LAYOUT_DVD_5: u32 = (134 << 16) | 4;
pub const MOV_CH_LAYOUT_DVD_6: u32 = (135 << 16) | 5;
pub const MOV_CH_LAYOUT_DVD_10: u32 = (136 << 16) | 4;
pub const MOV_CH_LAYOUT_DVD_11: u32 = (137 << 16) | 5;
pub const MOV_CH_LAYOUT_DVD_18: u32 = (138 << 16) | 5;
pub const MOV_CH_LAYOUT_AUDIOUNIT_6_0: u32 = (139 << 16) | 6;
pub const MOV_CH_LAYOUT_AUDIOUNIT_7_0: u32 = (140 << 16) | 7;
pub const MOV_CH_LAYOUT_AUDIOUNIT_7_0_FRONT: u32 = (148 << 16) | 7;
pub const MOV_CH_LAYOUT_AAC_6_0: u32 = (141 << 16) | 6;
pub const MOV_CH_LAYOUT_AAC_6_1: u32 = (142 << 16) | 7;
pub const MOV_CH_LAYOUT_AAC_7_0: u32 = (143 << 16) | 7;
pub const MOV_CH_LAYOUT_AAC_OCTAGONAL: u32 = (144 << 16) | 8;
pub const MOV_CH_LAYOUT_TMH_10_2_STD: u32 = (145 << 16) | 16;
pub const MOV_CH_LAYOUT_TMH_10_2_FULL: u32 = (146 << 16) | 21;
pub const MOV_CH_LAYOUT_AC3_1_0_1: u32 = (149 << 16) | 2;
pub const MOV_CH_LAYOUT_AC3_3_0: u32 = (150 << 16) | 3;
pub const MOV_CH_LAYOUT_AC3_3_1: u32 = (151 << 16) | 4;
pub const MOV_CH_LAYOUT_AC3_3_0_1: u32 = (152 << 16) | 4;
pub const MOV_CH_LAYOUT_AC3_2_1_1: u32 = (153 << 16) | 4;
pub const MOV_CH_LAYOUT_AC3_3_1_1: u32 = (154 << 16) | 5;
pub const MOV_CH_LAYOUT_EAC3_6_0_A: u32 = (155 << 16) | 6;
pub const MOV_CH_LAYOUT_EAC3_7_0_A: u32 = (156 << 16) | 7;
pub const MOV_CH_LAYOUT_EAC3_6_1_A: u32 = (157 << 16) | 7;
pub const MOV_CH_LAYOUT_EAC3_6_1_B: u32 = (158 << 16) | 7;
pub const MOV_CH_LAYOUT_EAC3_6_1_C: u32 = (159 << 16) | 7;
pub const MOV_CH_LAYOUT_EAC3_7_1_A: u32 = (160 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_B: u32 = (161 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_C: u32 = (162 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_D: u32 = (163 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_E: u32 = (164 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_F: u32 = (165 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_G: u32 = (166 << 16) | 8;
pub const MOV_CH_LAYOUT_EAC3_7_1_H: u32 = (167 << 16) | 8;
pub const MOV_CH_LAYOUT_DTS_3_1: u32 = (168 << 16) | 4;
pub const MOV_CH_LAYOUT_DTS_4_1: u32 = (169 << 16) | 5;
pub const MOV_CH_LAYOUT_DTS_6_0_A: u32 = (170 << 16) | 6;
pub const MOV_CH_LAYOUT_DTS_6_0_B: u32 = (171 << 16) | 6;
pub const MOV_CH_LAYOUT_DTS_6_0_C: u32 = (172 << 16) | 6;
pub const MOV_CH_LAYOUT_DTS_6_1_A: u32 = (173 << 16) | 7;
pub const MOV_CH_LAYOUT_DTS_6_1_B: u32 = (174 << 16) | 7;
pub const MOV_CH_LAYOUT_DTS_6_1_C: u32 = (175 << 16) | 7;
pub const MOV_CH_LAYOUT_DTS_6_1_D: u32 = (182 << 16) | 7;
pub const MOV_CH_LAYOUT_DTS_7_0: u32 = (176 << 16) | 7;
pub const MOV_CH_LAYOUT_DTS_7_1: u32 = (177 << 16) | 8;
pub const MOV_CH_LAYOUT_DTS_8_0_A: u32 = (178 << 16) | 8;
pub const MOV_CH_LAYOUT_DTS_8_0_B: u32 = (179 << 16) | 8;
pub const MOV_CH_LAYOUT_DTS_8_1_A: u32 = (180 << 16) | 9;
pub const MOV_CH_LAYOUT_DTS_8_1_B: u32 = (181 << 16) | 9;

/// `struct MovChannelLayoutMap` (the C union: `tag` for layout entries,
/// `id` for channel entries; the flat array is walked with
/// `stride = 1 + (tag & 0xffff)`).
#[derive(Clone, Copy)]
struct MovChannelLayoutMap {
    tag: u32,
    id: i32,
}

/// `MOV_CH_LAYOUT_MAP` (macro-expanded, in table order).
const MOV_CH_LAYOUT_MAP: &[MovChannelLayoutMap] = &[
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MONO,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_STEREO,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_STEREOHEADPHONES,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_BINAURAL,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MIDSIDE,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_XY,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MATRIXSTEREO,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lt },
    MovChannelLayoutMap { tag: 0, id: c_Rt },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AC3_1_0_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_3_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_3_0_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AC3_3_0,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_ITU_2_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DVD_4,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AMBISONIC_B_FORMAT,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_W },
    MovChannelLayoutMap { tag: 0, id: c_X },
    MovChannelLayoutMap { tag: 0, id: c_Y },
    MovChannelLayoutMap { tag: 0, id: c_Z },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_QUADRAPHONIC,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_4_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_4_0_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AC3_3_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_ITU_2_2,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DVD_5,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AC3_2_1_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DVD_10,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AC3_3_0_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_3_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_PENTAGONAL,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_0_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_0_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_0_D,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DVD_6,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DVD_18,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DVD_11,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AC3_3_1_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_4_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_HEXAGONAL,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_0_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_1_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_1_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_5_1_D,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AUDIOUNIT_6_0,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AAC_6_0,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_6_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_0_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_Ts },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_6_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AAC_6_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_6_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_1_D,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AUDIOUNIT_7_0,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AAC_7_0,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AUDIOUNIT_7_0_FRONT,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_7_0,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_6_1_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ts },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_6_1_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Vhc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_1_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_Ts },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_6_1_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_OCTAGONAL,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_AAC_OCTAGONAL,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_CUBE,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_Vhl },
    MovChannelLayoutMap { tag: 0, id: c_Vhr },
    MovChannelLayoutMap { tag: 0, id: c_Rlt },
    MovChannelLayoutMap { tag: 0, id: c_Rrt },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_7_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_7_1_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EMAGIC_DEFAULT_7_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_7_1,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_MPEG_7_1_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_SMPTE_DTV,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Lt },
    MovChannelLayoutMap { tag: 0, id: c_Rt },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_C,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Lsd },
    MovChannelLayoutMap { tag: 0, id: c_Rsd },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_D,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Lw },
    MovChannelLayoutMap { tag: 0, id: c_Rw },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_E,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Vhl },
    MovChannelLayoutMap { tag: 0, id: c_Vhr },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_F,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_Ts },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_G,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_Vhc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_EAC3_7_1_H,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap { tag: 0, id: c_Ts },
    MovChannelLayoutMap { tag: 0, id: c_Vhc },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_8_0_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_8_0_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_8_1_A,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Rls },
    MovChannelLayoutMap { tag: 0, id: c_Rrs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_DTS_8_1_B,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_LFE },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_TMH_10_2_STD,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Vhc },
    MovChannelLayoutMap { tag: 0, id: c_Lsd },
    MovChannelLayoutMap { tag: 0, id: c_Rsd },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Vhl },
    MovChannelLayoutMap { tag: 0, id: c_Vhr },
    MovChannelLayoutMap { tag: 0, id: c_Lw },
    MovChannelLayoutMap { tag: 0, id: c_Rw },
    MovChannelLayoutMap { tag: 0, id: c_Csd },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_LFE1 },
    MovChannelLayoutMap { tag: 0, id: c_LFE2 },
    MovChannelLayoutMap {
        tag: MOV_CH_LAYOUT_TMH_10_2_FULL,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: c_L },
    MovChannelLayoutMap { tag: 0, id: c_R },
    MovChannelLayoutMap { tag: 0, id: c_C },
    MovChannelLayoutMap { tag: 0, id: c_Vhc },
    MovChannelLayoutMap { tag: 0, id: c_Lsd },
    MovChannelLayoutMap { tag: 0, id: c_Rsd },
    MovChannelLayoutMap { tag: 0, id: c_Ls },
    MovChannelLayoutMap { tag: 0, id: c_Rs },
    MovChannelLayoutMap { tag: 0, id: c_Vhl },
    MovChannelLayoutMap { tag: 0, id: c_Vhr },
    MovChannelLayoutMap { tag: 0, id: c_Lw },
    MovChannelLayoutMap { tag: 0, id: c_Rw },
    MovChannelLayoutMap { tag: 0, id: c_Csd },
    MovChannelLayoutMap { tag: 0, id: c_Cs },
    MovChannelLayoutMap { tag: 0, id: c_LFE1 },
    MovChannelLayoutMap { tag: 0, id: c_LFE2 },
    MovChannelLayoutMap { tag: 0, id: c_Lc },
    MovChannelLayoutMap { tag: 0, id: c_Rc },
    MovChannelLayoutMap { tag: 0, id: c_HI },
    MovChannelLayoutMap { tag: 0, id: c_VI },
    MovChannelLayoutMap {
        tag: 0,
        id: c_Haptic,
    },
    // Terminator `{ {0} }` (count 0 stops the stride walk).
    MovChannelLayoutMap { tag: 0, id: 0 },
];

/// `iso_ch_layout_map` (ISO/IEC 23001-8).
const ISO_CH_LAYOUT_MAP: &[MovChannelLayoutMap] = &[
    MovChannelLayoutMap {
        tag: 0x00010001,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap {
        tag: 0x00020002,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap {
        tag: 0x00030003,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap {
        tag: 0x00040004,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Cs },
    MovChannelLayoutMap {
        tag: 0x00050005,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap {
        tag: 0x00060006,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE,
    },
    MovChannelLayoutMap {
        tag: 0x00070008,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_Lc },
    MovChannelLayoutMap { tag: 0, id: iso_Rc },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE,
    },
    MovChannelLayoutMap {
        tag: 0x00090003,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Cs },
    MovChannelLayoutMap {
        tag: 0x000a0004,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap {
        tag: 0x000b0007,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap { tag: 0, id: iso_Cs },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE,
    },
    MovChannelLayoutMap {
        tag: 0x000c0008,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Lsr,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Rsr,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE,
    },
    MovChannelLayoutMap {
        tag: 0x000d0018,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_Lc },
    MovChannelLayoutMap { tag: 0, id: iso_Rc },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Lss,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Rss,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Lsr,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Rsr,
    },
    MovChannelLayoutMap { tag: 0, id: iso_Cs },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE2,
    },
    MovChannelLayoutMap { tag: 0, id: iso_Cv },
    MovChannelLayoutMap { tag: 0, id: iso_Lv },
    MovChannelLayoutMap { tag: 0, id: iso_Rv },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Lvss,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Rvss,
    },
    MovChannelLayoutMap { tag: 0, id: iso_Ts },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Lvr,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Rvr,
    },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_Cvr,
    },
    MovChannelLayoutMap { tag: 0, id: iso_Cb },
    MovChannelLayoutMap { tag: 0, id: iso_Lb },
    MovChannelLayoutMap { tag: 0, id: iso_Rb },
    MovChannelLayoutMap {
        tag: 0x000e0008,
        id: 0,
    },
    MovChannelLayoutMap { tag: 0, id: iso_C },
    MovChannelLayoutMap { tag: 0, id: iso_L },
    MovChannelLayoutMap { tag: 0, id: iso_R },
    MovChannelLayoutMap { tag: 0, id: iso_Ls },
    MovChannelLayoutMap { tag: 0, id: iso_Rs },
    MovChannelLayoutMap {
        tag: 0,
        id: iso_LFE,
    },
    MovChannelLayoutMap { tag: 0, id: iso_Lv },
    MovChannelLayoutMap { tag: 0, id: iso_Rv },
    // Terminator `{ {0} }` (count 0 stops the stride walk).
    MovChannelLayoutMap { tag: 0, id: 0 },
];

// ---------------------------------------------------------------------------
// codec -> candidate MOV layout tags (`mov_codec_ch_layouts`)
// ---------------------------------------------------------------------------

static MOV_CH_LAYOUTS_AAC: &[u32] = &[
    MOV_CH_LAYOUT_MONO,
    MOV_CH_LAYOUT_STEREO,
    MOV_CH_LAYOUT_AC3_1_0_1,
    MOV_CH_LAYOUT_MPEG_3_0_B,
    MOV_CH_LAYOUT_ITU_2_1,
    MOV_CH_LAYOUT_DVD_4,
    MOV_CH_LAYOUT_QUADRAPHONIC,
    MOV_CH_LAYOUT_MPEG_4_0_B,
    MOV_CH_LAYOUT_ITU_2_2,
    MOV_CH_LAYOUT_AC3_2_1_1,
    MOV_CH_LAYOUT_DTS_3_1,
    MOV_CH_LAYOUT_MPEG_5_0_D,
    MOV_CH_LAYOUT_DVD_18,
    MOV_CH_LAYOUT_DTS_4_1,
    MOV_CH_LAYOUT_MPEG_5_1_D,
    MOV_CH_LAYOUT_AAC_6_0,
    MOV_CH_LAYOUT_DTS_6_0_A,
    MOV_CH_LAYOUT_AAC_6_1,
    MOV_CH_LAYOUT_AAC_7_0,
    MOV_CH_LAYOUT_DTS_6_1_A,
    MOV_CH_LAYOUT_AAC_OCTAGONAL,
    MOV_CH_LAYOUT_MPEG_7_1_B,
    MOV_CH_LAYOUT_DTS_8_0_A,
];

static MOV_CH_LAYOUTS_AC3: &[u32] = &[
    MOV_CH_LAYOUT_MONO,
    MOV_CH_LAYOUT_STEREO,
    MOV_CH_LAYOUT_AC3_1_0_1,
    MOV_CH_LAYOUT_AC3_3_0,
    MOV_CH_LAYOUT_ITU_2_1,
    MOV_CH_LAYOUT_DVD_4,
    MOV_CH_LAYOUT_AC3_3_1,
    MOV_CH_LAYOUT_ITU_2_2,
    MOV_CH_LAYOUT_AC3_2_1_1,
    MOV_CH_LAYOUT_AC3_3_0_1,
    MOV_CH_LAYOUT_MPEG_5_0_C,
    MOV_CH_LAYOUT_DVD_18,
    MOV_CH_LAYOUT_AC3_3_1_1,
    MOV_CH_LAYOUT_MPEG_5_1_C,
];

static MOV_CH_LAYOUTS_ALAC: &[u32] = &[
    MOV_CH_LAYOUT_MONO,
    MOV_CH_LAYOUT_STEREO,
    MOV_CH_LAYOUT_MPEG_3_0_B,
    MOV_CH_LAYOUT_MPEG_4_0_B,
    MOV_CH_LAYOUT_MPEG_5_0_D,
    MOV_CH_LAYOUT_MPEG_5_1_D,
    MOV_CH_LAYOUT_AAC_6_1,
    MOV_CH_LAYOUT_MPEG_7_1_B,
];

static MOV_CH_LAYOUTS_WAV: &[u32] = &[
    MOV_CH_LAYOUT_MONO,
    MOV_CH_LAYOUT_STEREO,
    MOV_CH_LAYOUT_MATRIXSTEREO,
    MOV_CH_LAYOUT_MPEG_3_0_A,
    MOV_CH_LAYOUT_QUADRAPHONIC,
    MOV_CH_LAYOUT_MPEG_5_0_A,
    MOV_CH_LAYOUT_MPEG_5_1_A,
    MOV_CH_LAYOUT_MPEG_6_1_A,
    MOV_CH_LAYOUT_MPEG_7_1_A,
    MOV_CH_LAYOUT_MPEG_7_1_C,
    MOV_CH_LAYOUT_SMPTE_DTV,
];

use rustmpeg_codec_core::codec_id::*;

const MOV_CODEC_CH_LAYOUTS: &[(i32, &[u32])] = &[
    (AV_CODEC_ID_AAC, MOV_CH_LAYOUTS_AAC),
    (AV_CODEC_ID_AC3, MOV_CH_LAYOUTS_AC3),
    (AV_CODEC_ID_ADPCM_IMA_QT, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_ALAC, MOV_CH_LAYOUTS_ALAC),
    (AV_CODEC_ID_MACE3, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_MACE6, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_ALAW, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_F32BE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_F32LE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_F64BE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_F64LE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_MULAW, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S16BE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S16LE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S24BE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S24LE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S32BE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S32LE, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_S8, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_PCM_U8, MOV_CH_LAYOUTS_WAV),
    (AV_CODEC_ID_SPEEX, MOV_CH_LAYOUTS_WAV),
];

fn find_layout_map(tag: u32, map: &[MovChannelLayoutMap]) -> Option<usize> {
    let mut i = 0usize;
    while map[i].tag & 0xffff != 0 {
        if map[i].tag == tag {
            return Some(i + 1);
        }
        i += 1 + (map[i].tag & 0xffff) as usize;
    }
    None
}

/// `mov_get_channel_layout()`.
fn mov_get_channel_layout(
    ch_layout: &mut AVChannelLayout,
    tag: u32,
    mut omitted_channel_map: u64,
    map: &[MovChannelLayoutMap],
) -> i32 {
    let Some(first) = find_layout_map(tag, map) else {
        return 0;
    };

    /* Omitted channel bits must not exceed number of channels in map */
    let map_layout_nb_channels = (tag & 0xFFFF) as i32;
    if map_layout_nb_channels < 64 && omitted_channel_map >> map_layout_nb_channels != 0 {
        return AVERROR_INVALIDDATA;
    }

    let mut tmp = AVChannelLayout::default();
    let nb_channels = ch_layout.nb_channels;

    let ret = tmp.custom_init(nb_channels);
    if ret < 0 {
        return ret;
    }

    let mut idx = 0usize;
    for i in 0..map_layout_nb_channels {
        if idx >= nb_channels as usize {
            break;
        }
        if omitted_channel_map & 1 == 0 {
            let id = map[first + i as usize].id;
            tmp.map[idx].id = if id != AV_CHAN_NONE {
                id
            } else {
                AV_CHAN_UNKNOWN
            };
            idx += 1;
        }
        omitted_channel_map >>= 1;
    }

    let ret = tmp.retype(0, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL);
    if ret < 0 {
        return ret;
    }

    *ch_layout = tmp;
    0
}

/// `mov_get_channel_id()`.
fn mov_get_channel_id(label: u32) -> i32 {
    if label == 0 {
        return AV_CHAN_UNUSED;
    }
    if label <= 18 {
        return (label - 1) as i32;
    }
    if label == 35 {
        return AV_CHAN_WIDE_LEFT;
    }
    if label == 36 {
        return AV_CHAN_WIDE_RIGHT;
    }
    if label == 37 {
        return AV_CHAN_LOW_FREQUENCY_2;
    }
    if label == 38 {
        return AV_CHAN_STEREO_LEFT;
    }
    if label == 39 {
        return AV_CHAN_STEREO_RIGHT;
    }
    AV_CHAN_UNKNOWN
}

/// `mov_get_channel_label()`.
fn mov_get_channel_label(channel: i32) -> u32 {
    if channel < 0 {
        return 0;
    }
    if channel <= AV_CHAN_TOP_BACK_RIGHT {
        return (channel + 1) as u32;
    }
    if channel == AV_CHAN_WIDE_LEFT {
        return 35;
    }
    if channel == AV_CHAN_WIDE_RIGHT {
        return 36;
    }
    if channel == AV_CHAN_LOW_FREQUENCY_2 {
        return 37;
    }
    if channel == AV_CHAN_STEREO_LEFT {
        return 38;
    }
    if channel == AV_CHAN_STEREO_RIGHT {
        return 39;
    }
    0
}

/// `is_layout_valid_for_tag()`.
fn is_layout_valid_for_tag(
    ch_layout: &AVChannelLayout,
    tag: u32,
    map: &[MovChannelLayoutMap],
) -> bool {
    let channels = ch_layout.nb_channels;
    if (tag & 0xFFFF) as i32 != channels {
        return false;
    }
    if let Some(first) = find_layout_map(tag, map) {
        for i in 0..channels.max(0) as usize {
            if ch_layout.channel_from_index(i as u32) != map[first + i].id {
                return false;
            }
        }
        return true;
    }
    false
}

/// `ff_mov_get_channel_layout_tag()`.
///
/// `codec_id` + `ch_layout` replace `const AVCodecParameters *par`;
/// `pchannel_desc` replaces `uint32_t **` (NULL <-> `None`).
pub fn ff_mov_get_channel_layout_tag(
    codec_id: i32,
    ch_layout: &AVChannelLayout,
    layout: &mut u32,
    bitmap: &mut u32,
    pchannel_desc: &mut Option<Vec<u32>>,
) -> i32 {
    let mut tag = 0u32;
    let mut layouts: Option<&[u32]> = None;

    /* find the layout list for the specified codec */
    for (cid, defs) in MOV_CODEC_CH_LAYOUTS {
        if *cid == codec_id {
            layouts = Some(defs);
            break;
        }
    }

    if let Some(layouts) = layouts {
        /* find the layout tag for the specified channel layout */
        for &candidate in layouts {
            if is_layout_valid_for_tag(ch_layout, candidate, MOV_CH_LAYOUT_MAP) {
                tag = candidate;
                break;
            }
        }
    }

    *layout = tag;
    *bitmap = 0;
    *pchannel_desc = None;

    /* if no tag was found, use channel bitmap or description as a backup if possible */
    if tag == 0 {
        if ch_layout.order == AV_CHANNEL_ORDER_NATIVE {
            /* Parsers and encoders indicate the bitstream's channel
             * configuration using "standard" layouts; don't return a
             * conflicting bitmap/description for non-WAV codecs. */
            if !layouts.is_some_and(|l| std::ptr::eq(l, MOV_CH_LAYOUTS_WAV)) {
                *layout = MOV_CH_LAYOUT_UNKNOWN;
                return 0;
            }

            if ch_layout.mask < 0x40000 {
                *layout = MOV_CH_LAYOUT_USE_BITMAP;
                *bitmap = ch_layout.mask as u32;
                return 0;
            }
        } else if ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
            return ENOSYS;
        }

        let mut channel_desc: Vec<u32> = Vec::new();
        if channel_desc
            .try_reserve(ch_layout.nb_channels.max(0) as usize)
            .is_err()
        {
            return ENOMEM;
        }

        for i in 0..ch_layout.nb_channels.max(0) {
            let label = mov_get_channel_label(ch_layout.channel_from_index(i as u32));
            if label == 0 {
                return ENOSYS;
            }
            channel_desc.push(label);
        }

        *pchannel_desc = Some(channel_desc);
    }

    0
}

/// `ff_mov_read_chan()`.
///
/// `strict` replaces `s->strict_std_compliance >= FF_COMPLIANCE_STRICT`.
pub fn ff_mov_read_chan(
    pb: &mut AVIOContext,
    ch_layout: &mut AVChannelLayout,
    mut size: i64,
    strict: bool,
) -> i32 {
    if size < 12 {
        return AVERROR_INVALIDDATA;
    }

    let layout_tag = pb.avio_rb32();
    let bitmap = pb.avio_rb32();
    let mut num_descr = pb.avio_rb32();

    if size < 12i64.saturating_add(i64::from(num_descr) * 20) {
        return 0;
    }

    let mut ret = 0;

    if layout_tag == MOV_CH_LAYOUT_USE_DESCRIPTIONS {
        let mut tmp = AVChannelLayout {
            order: AV_CHANNEL_ORDER_CUSTOM,
            ..Default::default()
        };
        let nb_channels = ch_layout.nb_channels;

        if num_descr == 0 || i64::from(num_descr) < i64::from(nb_channels) {
            return AVERROR_INVALIDDATA;
        }

        if i64::from(num_descr) > i64::from(nb_channels) {
            if strict {
                return AVERROR_INVALIDDATA;
            }
            num_descr = nb_channels.max(0) as u32;
        }

        if nb_channels <= 0 {
            ret = EINVAL;
        } else {
            for _ in 0..num_descr {
                if pb.eof_reached {
                    return AVERROR_INVALIDDATA;
                }
                let label = pb.avio_rb32(); // mChannelLabel
                pb.avio_rb32(); // mChannelFlags
                pb.avio_rl32(); // mCoordinates[0]
                pb.avio_rl32(); // mCoordinates[1]
                pb.avio_rl32(); // mCoordinates[2]
                size -= 20;
                let ch = AVChannelCustom {
                    id: mov_get_channel_id(label),
                    name: String::new(),
                };
                tmp.map.push(ch);
                tmp.nb_channels += 1;
            }

            ret = tmp.retype(0, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL);
            if ret >= 0 {
                *ch_layout = tmp;
                ret = 0;
            }
        }
    } else if layout_tag == MOV_CH_LAYOUT_USE_BITMAP {
        if ch_layout.nb_channels == 0 || bitmap.count_ones() as i32 == ch_layout.nb_channels {
            if bitmap < 0x40000 {
                ch_layout.uninit();
                if let Ok(layout) = AVChannelLayout::from_mask(u64::from(bitmap)) {
                    *ch_layout = layout;
                }
            }
        }
    } else if layout_tag & 0xFFFF != 0 {
        let nb_channels = (layout_tag & 0xFFFF) as i32;
        if ch_layout.nb_channels == 0 {
            ch_layout.nb_channels = nb_channels;
        }
        if nb_channels == ch_layout.nb_channels {
            ret = mov_get_channel_layout(ch_layout, layout_tag, 0, MOV_CH_LAYOUT_MAP);
            if ret < 0 {
                return ret;
            }
        }
    }

    pb.avio_skip(size - 12);

    ret
}

/// `iso_channel_position[]` (ISO/IEC 23001-8, table 8): 43 entries.
const ISO_CHANNEL_POSITION: [i32; 43] = [
    AV_CHAN_FRONT_LEFT,            // 0 left front
    AV_CHAN_FRONT_RIGHT,           // 1 right front
    AV_CHAN_FRONT_CENTER,          // 2 centre front
    AV_CHAN_LOW_FREQUENCY,         // 3 low frequency enhancement
    AV_CHAN_SIDE_LEFT,             // 4 left surround
    AV_CHAN_SIDE_RIGHT,            // 5 right surround
    AV_CHAN_FRONT_LEFT_OF_CENTER,  // 6 left front centre
    AV_CHAN_FRONT_RIGHT_OF_CENTER, // 7 right front centre
    AV_CHAN_BACK_LEFT,             // 8 rear surround left
    AV_CHAN_BACK_RIGHT,            // 9 rear surround right
    AV_CHAN_BACK_CENTER,           // 10 rear centre
    AV_CHAN_SURROUND_DIRECT_LEFT,  // 11 left surround direct
    AV_CHAN_SURROUND_DIRECT_RIGHT, // 12 right surround direct
    AV_CHAN_SIDE_SURROUND_LEFT,    // 13 left side surround
    AV_CHAN_SIDE_SURROUND_RIGHT,   // 14 right side surround
    AV_CHAN_WIDE_LEFT,             // 15 left wide front
    AV_CHAN_WIDE_RIGHT,            // 16 right wide front
    AV_CHAN_TOP_FRONT_LEFT,        // 17 left front vertical height
    AV_CHAN_TOP_FRONT_RIGHT,       // 18 right front vertical height
    AV_CHAN_TOP_FRONT_CENTER,      // 19 centre front vertical height
    AV_CHAN_TOP_BACK_LEFT,         // 20 left surround vertical height rear
    AV_CHAN_TOP_BACK_RIGHT,        // 21 right surround vertical height rear
    AV_CHAN_TOP_BACK_CENTER,       // 22 centre vertical height rear
    AV_CHAN_TOP_SIDE_LEFT,         // 23 left vertical height side surround
    AV_CHAN_TOP_SIDE_RIGHT,        // 24 right vertical height side surround
    AV_CHAN_TOP_CENTER,            // 25 top centre surround
    AV_CHAN_LOW_FREQUENCY_2,       // 26 low frequency enhancement 2
    AV_CHAN_BOTTOM_FRONT_LEFT,     // 27 left front vertical bottom
    AV_CHAN_BOTTOM_FRONT_RIGHT,    // 28 right front vertical bottom
    AV_CHAN_BOTTOM_FRONT_CENTER,   // 29 centre front vertical bottom
    AV_CHAN_TOP_SURROUND_LEFT,     // 30 left vertical height surround
    AV_CHAN_TOP_SURROUND_RIGHT,    // 31 right vertical height surround
    AV_CHAN_NONE,                  // 32 reserved
    AV_CHAN_NONE,                  // 33 reserved
    AV_CHAN_NONE,                  // 34 reserved
    AV_CHAN_NONE,                  // 35 reserved
    AV_CHAN_NONE,                  // 36 low frequency enhancement 3
    AV_CHAN_NONE,                  // 37 left edge of screen
    AV_CHAN_NONE,                  // 38 right edge of screen
    AV_CHAN_NONE,                  // 39 half-way between centre and left edge
    AV_CHAN_NONE,                  // 40 half-way between centre and right edge
    AV_CHAN_NONE,                  // 41 left back surround
    AV_CHAN_NONE,                  // 42 right back surround
];

/// `ff_mov_get_channel_config_from_layout()`.
pub fn ff_mov_get_channel_config_from_layout(layout: &AVChannelLayout, config: &mut i32) -> i32 {
    // Set default value which means any setup in 23001-8
    *config = 0;
    let mut i = 0usize;
    while ISO_CH_LAYOUT_MAP[i].tag & 0xffff != 0 {
        if is_layout_valid_for_tag(layout, ISO_CH_LAYOUT_MAP[i].tag, &ISO_CH_LAYOUT_MAP[i..]) {
            *config = (ISO_CH_LAYOUT_MAP[i].tag >> 16) as i32;
            break;
        }
        i += 1 + (ISO_CH_LAYOUT_MAP[i].tag & 0xffff) as usize;
    }
    0
}

/// `mov_get_channel_layout_from_config()`.
fn mov_get_channel_layout_from_config(
    config: i32,
    layout: &mut AVChannelLayout,
    omitted_channel_map: u64,
) -> i32 {
    if config > 0 {
        let nb_omitted_channels = omitted_channel_map.count_ones() as i32;

        if layout.nb_channels <= 0 || layout.nb_channels > 0xFFFF - nb_omitted_channels {
            return AVERROR_INVALIDDATA;
        }

        let layout_tag =
            ((config as u32) << 16) | (layout.nb_channels + nb_omitted_channels) as u32;
        return mov_get_channel_layout(layout, layout_tag, omitted_channel_map, ISO_CH_LAYOUT_MAP);
    }
    1
}

/// `ff_mov_get_channel_positions_from_layout()`.
pub fn ff_mov_get_channel_positions_from_layout(
    layout: &AVChannelLayout,
    position: &mut [u8],
    position_num: i32,
) -> i32 {
    if position_num < layout.nb_channels {
        return EINVAL;
    }

    for i in 0..layout.nb_channels.max(0) as usize {
        position[i] = 127;
        let channel = layout.channel_from_index(i as u32);
        if channel == AV_CHAN_NONE {
            return EINVAL;
        }

        for (j, &pos) in ISO_CHANNEL_POSITION.iter().enumerate() {
            if pos == channel {
                position[i] = j as u8;
                break;
            }
        }
        if position[i] == 127 {
            return EINVAL;
        }
    }

    0
}

/// `ff_mov_read_chnl()` (ISO/IEC 23001-8 channel configuration).
pub fn ff_mov_read_chnl(
    pb: &mut AVIOContext,
    ch_layout: &mut AVChannelLayout,
    version: i32,
) -> i32 {
    let mut stream_structure = pb.avio_r8();
    let mut base_channel_count = 0;
    let mut obj_count = 0;

    if version == 1 {
        stream_structure >>= 4;
        base_channel_count = pb.avio_r8();
    }

    // stream carries channels
    if stream_structure & 1 != 0 {
        let layout = pb.avio_r8();

        if layout == 0 {
            let mut tmp = AVChannelLayout {
                order: AV_CHANNEL_ORDER_CUSTOM,
                ..Default::default()
            };
            let mut nb_channels = ch_layout.nb_channels;

            if version == 1 {
                nb_channels = pb.avio_r8();
                obj_count = base_channel_count - nb_channels;
                if obj_count < 0 {
                    return AVERROR_INVALIDDATA;
                }
            }

            if nb_channels <= 0 {
                return EINVAL;
            }

            for _ in 0..nb_channels {
                if pb.eof_reached {
                    return AVERROR_INVALIDDATA;
                }

                let speaker_pos = pb.avio_r8();
                if speaker_pos == 126 {
                    // explicit position: azimuth, elevation
                    pb.avio_skip(3);
                }

                let mut channel = if speaker_pos as usize >= ISO_CHANNEL_POSITION.len() {
                    AV_CHAN_NONE
                } else {
                    ISO_CHANNEL_POSITION[speaker_pos as usize]
                };

                if channel == AV_CHAN_NONE {
                    channel = AV_CHAN_UNKNOWN;
                }

                tmp.map.push(AVChannelCustom {
                    id: channel,
                    name: String::new(),
                });
                tmp.nb_channels += 1;
            }

            let ret = tmp.retype(0, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL);
            if ret < 0 {
                return ret;
            }
            *ch_layout = tmp;
        } else {
            let mut omitted_channel_map = 0u64;
            let mut omitted_channel_present = 1;
            let mut channel_order_definition = 0;

            if version == 1 {
                let byte = pb.avio_r8();
                omitted_channel_present = byte & 1;
                channel_order_definition = (byte >> 1) & 0x7;
            }

            if omitted_channel_present != 0 {
                omitted_channel_map = pb.avio_rb64();
            }
            if channel_order_definition == 0 {
                let ret =
                    mov_get_channel_layout_from_config(layout, ch_layout, omitted_channel_map);
                if ret < 0 {
                    return ret;
                }
            }

            if version == 1 {
                obj_count = base_channel_count - ch_layout.nb_channels;
            }
        }
    }

    // stream carries objects
    if stream_structure & 2 != 0 && version == 0 {
        obj_count = pb.avio_r8();
    }
    let _ = obj_count;

    0
}
