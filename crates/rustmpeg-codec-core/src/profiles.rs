//! `AVProfile` tables - literal port of libavcodec/profiles.c (FFmpeg 9.1).
//!
//! Each table is NULL-terminated upstream; the trailing sentinel entry
//! `{ AV_PROFILE_UNKNOWN }` is kept verbatim as `AVProfile { profile:
//! AV_PROFILE_UNKNOWN, name: None }` so iteration can stop exactly like the C loop.

/// `AVProfile` (libavcodec/codec.h). `name` is NULL only for the terminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVProfile {
    pub profile: i32,
    pub name: Option<&'static str>,
}

/// Terminator entry (C: `{ AV_PROFILE_UNKNOWN }`).
pub const AV_PROFILE_TERMINATOR: AVProfile = AVProfile {
    profile: AV_PROFILE_UNKNOWN,
    name: None,
};

// ---------------------------------------------------------------------------
// AV_PROFILE_* constants (libavcodec/defs.h, verbatim order/values)
// ---------------------------------------------------------------------------
pub const AV_PROFILE_UNKNOWN: i32 = -99;
pub const AV_PROFILE_RESERVED: i32 = -100;
pub const AV_PROFILE_AAC_MAIN: i32 = 0;
pub const AV_PROFILE_AAC_LOW: i32 = 1;
pub const AV_PROFILE_AAC_SSR: i32 = 2;
pub const AV_PROFILE_AAC_LTP: i32 = 3;
pub const AV_PROFILE_AAC_HE: i32 = 4;
pub const AV_PROFILE_AAC_HE_V2: i32 = 28;
pub const AV_PROFILE_AAC_LD: i32 = 22;
pub const AV_PROFILE_AAC_ELD: i32 = 38;
pub const AV_PROFILE_AAC_USAC: i32 = 41;
pub const AV_PROFILE_MPEG2_AAC_LOW: i32 = 128;
pub const AV_PROFILE_MPEG2_AAC_HE: i32 = 131;
pub const AV_PROFILE_ASTC_LDR_SRGB: i32 = 1;
pub const AV_PROFILE_ASTC_LDR: i32 = 2;
pub const AV_PROFILE_ASTC_HDR_RGB_LDR_A: i32 = 3;
pub const AV_PROFILE_ASTC_HDR: i32 = 4;
pub const AV_PROFILE_ASTC_LINEAR_ANY: i32 = 5;
pub const AV_PROFILE_DNXHD: i32 = 0;
pub const AV_PROFILE_DNXHR_LB: i32 = 1;
pub const AV_PROFILE_DNXHR_SQ: i32 = 2;
pub const AV_PROFILE_DNXHR_HQ: i32 = 3;
pub const AV_PROFILE_DNXHR_HQX: i32 = 4;
pub const AV_PROFILE_DNXHR_444: i32 = 5;
pub const AV_PROFILE_DTS: i32 = 20;
pub const AV_PROFILE_DTS_ES: i32 = 30;
pub const AV_PROFILE_DTS_96_24: i32 = 40;
pub const AV_PROFILE_DTS_HD_HRA: i32 = 50;
pub const AV_PROFILE_DTS_HD_MA: i32 = 60;
pub const AV_PROFILE_DTS_EXPRESS: i32 = 70;
pub const AV_PROFILE_DTS_HD_MA_X: i32 = 61;
pub const AV_PROFILE_DTS_HD_MA_X_IMAX: i32 = 62;
pub const AV_PROFILE_EAC3_DDP_ATMOS: i32 = 30;
pub const AV_PROFILE_TRUEHD_ATMOS: i32 = 30;
pub const AV_PROFILE_MPEGH_3DA_MAIN: i32 = 0;
pub const AV_PROFILE_MPEGH_3DA_HIGH: i32 = 1;
pub const AV_PROFILE_MPEGH_3DA_LC: i32 = 2;
pub const AV_PROFILE_MPEGH_3DA_BL: i32 = 3;
pub const AV_PROFILE_MPEG2_422: i32 = 0;
pub const AV_PROFILE_MPEG2_HIGH: i32 = 1;
pub const AV_PROFILE_MPEG2_SS: i32 = 2;
pub const AV_PROFILE_MPEG2_SNR_SCALABLE: i32 = 3;
pub const AV_PROFILE_MPEG2_MAIN: i32 = 4;
pub const AV_PROFILE_MPEG2_SIMPLE: i32 = 5;
pub const AV_PROFILE_H264_CONSTRAINED: i32 = 1 << 9;
pub const AV_PROFILE_H264_INTRA: i32 = 1 << 11;
pub const AV_PROFILE_H264_BASELINE: i32 = 66;
pub const AV_PROFILE_H264_CONSTRAINED_BASELINE: i32 = 66 | AV_PROFILE_H264_CONSTRAINED;
pub const AV_PROFILE_H264_MAIN: i32 = 77;
pub const AV_PROFILE_H264_EXTENDED: i32 = 88;
pub const AV_PROFILE_H264_HIGH: i32 = 100;
pub const AV_PROFILE_H264_HIGH_10: i32 = 110;
pub const AV_PROFILE_H264_HIGH_10_INTRA: i32 = 110 | AV_PROFILE_H264_INTRA;
pub const AV_PROFILE_H264_MULTIVIEW_HIGH: i32 = 118;
pub const AV_PROFILE_H264_HIGH_422: i32 = 122;
pub const AV_PROFILE_H264_HIGH_422_INTRA: i32 = 122 | AV_PROFILE_H264_INTRA;
pub const AV_PROFILE_H264_STEREO_HIGH: i32 = 128;
pub const AV_PROFILE_H264_HIGH_444: i32 = 144;
pub const AV_PROFILE_H264_HIGH_444_PREDICTIVE: i32 = 244;
pub const AV_PROFILE_H264_HIGH_444_INTRA: i32 = 244 | AV_PROFILE_H264_INTRA;
pub const AV_PROFILE_H264_CAVLC_444: i32 = 44;
pub const AV_PROFILE_VC1_SIMPLE: i32 = 0;
pub const AV_PROFILE_VC1_MAIN: i32 = 1;
pub const AV_PROFILE_VC1_COMPLEX: i32 = 2;
pub const AV_PROFILE_VC1_ADVANCED: i32 = 3;
pub const AV_PROFILE_MPEG4_SIMPLE: i32 = 0;
pub const AV_PROFILE_MPEG4_SIMPLE_SCALABLE: i32 = 1;
pub const AV_PROFILE_MPEG4_CORE: i32 = 2;
pub const AV_PROFILE_MPEG4_MAIN: i32 = 3;
pub const AV_PROFILE_MPEG4_N_BIT: i32 = 4;
pub const AV_PROFILE_MPEG4_SCALABLE_TEXTURE: i32 = 5;
pub const AV_PROFILE_MPEG4_SIMPLE_FACE_ANIMATION: i32 = 6;
pub const AV_PROFILE_MPEG4_BASIC_ANIMATED_TEXTURE: i32 = 7;
pub const AV_PROFILE_MPEG4_HYBRID: i32 = 8;
pub const AV_PROFILE_MPEG4_ADVANCED_REAL_TIME: i32 = 9;
pub const AV_PROFILE_MPEG4_CORE_SCALABLE: i32 = 10;
pub const AV_PROFILE_MPEG4_ADVANCED_CODING: i32 = 11;
pub const AV_PROFILE_MPEG4_ADVANCED_CORE: i32 = 12;
pub const AV_PROFILE_MPEG4_ADVANCED_SCALABLE_TEXTURE: i32 = 13;
pub const AV_PROFILE_MPEG4_SIMPLE_STUDIO: i32 = 14;
pub const AV_PROFILE_MPEG4_ADVANCED_SIMPLE: i32 = 15;
pub const AV_PROFILE_JPEG2000_CSTREAM_RESTRICTION_0: i32 = 1;
pub const AV_PROFILE_JPEG2000_CSTREAM_RESTRICTION_1: i32 = 2;
pub const AV_PROFILE_JPEG2000_CSTREAM_NO_RESTRICTION: i32 = 32768;
pub const AV_PROFILE_JPEG2000_DCINEMA_2K: i32 = 3;
pub const AV_PROFILE_JPEG2000_DCINEMA_4K: i32 = 4;
pub const AV_PROFILE_VP9_0: i32 = 0;
pub const AV_PROFILE_VP9_1: i32 = 1;
pub const AV_PROFILE_VP9_2: i32 = 2;
pub const AV_PROFILE_VP9_3: i32 = 3;
pub const AV_PROFILE_HEVC_MAIN: i32 = 1;
pub const AV_PROFILE_HEVC_MAIN_10: i32 = 2;
pub const AV_PROFILE_HEVC_MAIN_STILL_PICTURE: i32 = 3;
pub const AV_PROFILE_HEVC_REXT: i32 = 4;
pub const AV_PROFILE_HEVC_MULTIVIEW_MAIN: i32 = 6;
pub const AV_PROFILE_HEVC_SCC: i32 = 9;
pub const AV_PROFILE_VVC_MAIN_10: i32 = 1;
pub const AV_PROFILE_VVC_MAIN_10_444: i32 = 33;
pub const AV_PROFILE_AV1_MAIN: i32 = 0;
pub const AV_PROFILE_AV1_HIGH: i32 = 1;
pub const AV_PROFILE_AV1_PROFESSIONAL: i32 = 2;
pub const AV_PROFILE_MJPEG_HUFFMAN_BASELINE_DCT: i32 = 0xc0;
pub const AV_PROFILE_MJPEG_HUFFMAN_EXTENDED_SEQUENTIAL_DCT: i32 = 0xc1;
pub const AV_PROFILE_MJPEG_HUFFMAN_PROGRESSIVE_DCT: i32 = 0xc2;
pub const AV_PROFILE_MJPEG_HUFFMAN_LOSSLESS: i32 = 0xc3;
pub const AV_PROFILE_MJPEG_JPEG_LS: i32 = 0xf7;
pub const AV_PROFILE_SBC_MSBC: i32 = 1;
pub const AV_PROFILE_PRORES_PROXY: i32 = 0;
pub const AV_PROFILE_PRORES_LT: i32 = 1;
pub const AV_PROFILE_PRORES_STANDARD: i32 = 2;
pub const AV_PROFILE_PRORES_HQ: i32 = 3;
pub const AV_PROFILE_PRORES_4444: i32 = 4;
pub const AV_PROFILE_PRORES_XQ: i32 = 5;
pub const AV_PROFILE_PRORES_RAW: i32 = 0;
pub const AV_PROFILE_PRORES_RAW_HQ: i32 = 1;
pub const AV_PROFILE_ARIB_PROFILE_A: i32 = 0;
pub const AV_PROFILE_ARIB_PROFILE_C: i32 = 1;
pub const AV_PROFILE_KLVA_SYNC: i32 = 0;
pub const AV_PROFILE_KLVA_ASYNC: i32 = 1;
pub const AV_PROFILE_EVC_BASELINE: i32 = 0;
pub const AV_PROFILE_EVC_MAIN: i32 = 1;
pub const AV_PROFILE_APV_422_10: i32 = 33;
pub const AV_PROFILE_APV_422_12: i32 = 44;
pub const AV_PROFILE_APV_444_10: i32 = 55;
pub const AV_PROFILE_APV_444_12: i32 = 66;
pub const AV_PROFILE_APV_4444_10: i32 = 77;
pub const AV_PROFILE_APV_4444_12: i32 = 88;
pub const AV_PROFILE_APV_400_10: i32 = 99;

// ---------------------------------------------------------------------------
// Profile tables (libavcodec/profiles.c)
// ---------------------------------------------------------------------------

pub static FF_AAC_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_AAC_LOW,
        name: Some("LC"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_HE,
        name: Some("HE-AAC"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_HE_V2,
        name: Some("HE-AACv2"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_LD,
        name: Some("LD"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_ELD,
        name: Some("ELD"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_SSR,
        name: Some("SSR"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_LTP,
        name: Some("LTP"),
    },
    AVProfile {
        profile: AV_PROFILE_AAC_USAC,
        name: Some("xHE-AAC"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_DCA_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_DTS,
        name: Some("DTS"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_ES,
        name: Some("DTS-ES"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_96_24,
        name: Some("DTS 96/24"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_HD_HRA,
        name: Some("DTS-HD HRA"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_HD_MA,
        name: Some("DTS-HD MA"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_HD_MA_X,
        name: Some("DTS-HD MA + DTS:X"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_HD_MA_X_IMAX,
        name: Some("DTS-HD MA + DTS:X IMAX"),
    },
    AVProfile {
        profile: AV_PROFILE_DTS_EXPRESS,
        name: Some("DTS Express"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_EAC3_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_EAC3_DDP_ATMOS,
        name: Some("Dolby Digital Plus + Dolby Atmos"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_TRUEHD_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_TRUEHD_ATMOS,
        name: Some("Dolby TrueHD + Dolby Atmos"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_MPEGH_3DA_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_MPEGH_3DA_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEGH_3DA_HIGH,
        name: Some("High"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEGH_3DA_LC,
        name: Some("LC"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEGH_3DA_BL,
        name: Some("BL"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_DNXHD_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_DNXHD,
        name: Some("DNXHD"),
    },
    AVProfile {
        profile: AV_PROFILE_DNXHR_LB,
        name: Some("DNXHR LB"),
    },
    AVProfile {
        profile: AV_PROFILE_DNXHR_SQ,
        name: Some("DNXHR SQ"),
    },
    AVProfile {
        profile: AV_PROFILE_DNXHR_HQ,
        name: Some("DNXHR HQ"),
    },
    AVProfile {
        profile: AV_PROFILE_DNXHR_HQX,
        name: Some("DNXHR HQX"),
    },
    AVProfile {
        profile: AV_PROFILE_DNXHR_444,
        name: Some("DNXHR 444"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_H264_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_H264_BASELINE,
        name: Some("Baseline"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_CONSTRAINED_BASELINE,
        name: Some("Constrained Baseline"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_EXTENDED,
        name: Some("Extended"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH,
        name: Some("High"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_10,
        name: Some("High 10"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_10_INTRA,
        name: Some("High 10 Intra"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_422,
        name: Some("High 4:2:2"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_422_INTRA,
        name: Some("High 4:2:2 Intra"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_444,
        name: Some("High 4:4:4"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_444_PREDICTIVE,
        name: Some("High 4:4:4 Predictive"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_HIGH_444_INTRA,
        name: Some("High 4:4:4 Intra"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_CAVLC_444,
        name: Some("CAVLC 4:4:4"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_MULTIVIEW_HIGH,
        name: Some("Multiview High"),
    },
    AVProfile {
        profile: AV_PROFILE_H264_STEREO_HIGH,
        name: Some("Stereo High"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_VVC_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_VVC_MAIN_10,
        name: Some("Main 10"),
    },
    AVProfile {
        profile: AV_PROFILE_VVC_MAIN_10_444,
        name: Some("Main 10 4:4:4"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_HEVC_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_HEVC_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_HEVC_MAIN_10,
        name: Some("Main 10"),
    },
    AVProfile {
        profile: AV_PROFILE_HEVC_MAIN_STILL_PICTURE,
        name: Some("Main Still Picture"),
    },
    AVProfile {
        profile: AV_PROFILE_HEVC_REXT,
        name: Some("Rext"),
    },
    AVProfile {
        profile: AV_PROFILE_HEVC_MULTIVIEW_MAIN,
        name: Some("Multiview Main"),
    },
    AVProfile {
        profile: AV_PROFILE_HEVC_SCC,
        name: Some("Scc"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_JPEG2000_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_JPEG2000_CSTREAM_RESTRICTION_0,
        name: Some("JPEG 2000 codestream restriction 0"),
    },
    AVProfile {
        profile: AV_PROFILE_JPEG2000_CSTREAM_RESTRICTION_1,
        name: Some("JPEG 2000 codestream restriction 1"),
    },
    AVProfile {
        profile: AV_PROFILE_JPEG2000_CSTREAM_NO_RESTRICTION,
        name: Some("JPEG 2000 no codestream restrictions"),
    },
    AVProfile {
        profile: AV_PROFILE_JPEG2000_DCINEMA_2K,
        name: Some("JPEG 2000 digital cinema 2K"),
    },
    AVProfile {
        profile: AV_PROFILE_JPEG2000_DCINEMA_4K,
        name: Some("JPEG 2000 digital cinema 4K"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_MPEG2_VIDEO_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_MPEG2_422,
        name: Some("4:2:2"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG2_HIGH,
        name: Some("High"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG2_SS,
        name: Some("Spatially Scalable"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG2_SNR_SCALABLE,
        name: Some("SNR Scalable"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG2_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG2_SIMPLE,
        name: Some("Simple"),
    },
    AVProfile {
        profile: AV_PROFILE_RESERVED,
        name: Some("Reserved"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_MPEG4_VIDEO_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_MPEG4_SIMPLE,
        name: Some("Simple Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_SIMPLE_SCALABLE,
        name: Some("Simple Scalable Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_CORE,
        name: Some("Core Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_MAIN,
        name: Some("Main Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_N_BIT,
        name: Some("N-bit Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_SCALABLE_TEXTURE,
        name: Some("Scalable Texture Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_SIMPLE_FACE_ANIMATION,
        name: Some("Simple Face Animation Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_BASIC_ANIMATED_TEXTURE,
        name: Some("Basic Animated Texture Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_HYBRID,
        name: Some("Hybrid Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_ADVANCED_REAL_TIME,
        name: Some("Advanced Real Time Simple Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_CORE_SCALABLE,
        name: Some("Code Scalable Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_ADVANCED_CODING,
        name: Some("Advanced Coding Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_ADVANCED_CORE,
        name: Some("Advanced Core Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_ADVANCED_SCALABLE_TEXTURE,
        name: Some("Advanced Scalable Texture Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_SIMPLE_STUDIO,
        name: Some("Simple Studio Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_MPEG4_ADVANCED_SIMPLE,
        name: Some("Advanced Simple Profile"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_VC1_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_VC1_SIMPLE,
        name: Some("Simple"),
    },
    AVProfile {
        profile: AV_PROFILE_VC1_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_VC1_COMPLEX,
        name: Some("Complex"),
    },
    AVProfile {
        profile: AV_PROFILE_VC1_ADVANCED,
        name: Some("Advanced"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_VP9_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_VP9_0,
        name: Some("Profile 0"),
    },
    AVProfile {
        profile: AV_PROFILE_VP9_1,
        name: Some("Profile 1"),
    },
    AVProfile {
        profile: AV_PROFILE_VP9_2,
        name: Some("Profile 2"),
    },
    AVProfile {
        profile: AV_PROFILE_VP9_3,
        name: Some("Profile 3"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_AV1_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_AV1_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_AV1_HIGH,
        name: Some("High"),
    },
    AVProfile {
        profile: AV_PROFILE_AV1_PROFESSIONAL,
        name: Some("Professional"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_SBC_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_SBC_MSBC,
        name: Some("mSBC"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_PRORES_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_PRORES_PROXY,
        name: Some("Proxy"),
    },
    AVProfile {
        profile: AV_PROFILE_PRORES_LT,
        name: Some("LT"),
    },
    AVProfile {
        profile: AV_PROFILE_PRORES_STANDARD,
        name: Some("Standard"),
    },
    AVProfile {
        profile: AV_PROFILE_PRORES_HQ,
        name: Some("HQ"),
    },
    AVProfile {
        profile: AV_PROFILE_PRORES_4444,
        name: Some("4444"),
    },
    AVProfile {
        profile: AV_PROFILE_PRORES_XQ,
        name: Some("XQ"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_PRORES_RAW_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_PRORES_RAW,
        name: Some("RAW"),
    },
    AVProfile {
        profile: AV_PROFILE_PRORES_RAW_HQ,
        name: Some("RAW HQ"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_MJPEG_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_MJPEG_HUFFMAN_BASELINE_DCT,
        name: Some("Baseline"),
    },
    AVProfile {
        profile: AV_PROFILE_MJPEG_HUFFMAN_EXTENDED_SEQUENTIAL_DCT,
        name: Some("Sequential"),
    },
    AVProfile {
        profile: AV_PROFILE_MJPEG_HUFFMAN_PROGRESSIVE_DCT,
        name: Some("Progressive"),
    },
    AVProfile {
        profile: AV_PROFILE_MJPEG_HUFFMAN_LOSSLESS,
        name: Some("Lossless"),
    },
    AVProfile {
        profile: AV_PROFILE_MJPEG_JPEG_LS,
        name: Some("JPEG LS"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_ARIB_CAPTION_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_ARIB_PROFILE_A,
        name: Some("Profile A"),
    },
    AVProfile {
        profile: AV_PROFILE_ARIB_PROFILE_C,
        name: Some("Profile C"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_EVC_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_EVC_BASELINE,
        name: Some("Baseline"),
    },
    AVProfile {
        profile: AV_PROFILE_EVC_MAIN,
        name: Some("Main"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_APV_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_APV_422_10,
        name: Some("422-10"),
    },
    AVProfile {
        profile: AV_PROFILE_APV_422_12,
        name: Some("422-12"),
    },
    AVProfile {
        profile: AV_PROFILE_APV_444_10,
        name: Some("444-10"),
    },
    AVProfile {
        profile: AV_PROFILE_APV_444_12,
        name: Some("444-12"),
    },
    AVProfile {
        profile: AV_PROFILE_APV_4444_10,
        name: Some("4444-10"),
    },
    AVProfile {
        profile: AV_PROFILE_APV_4444_12,
        name: Some("4444-12"),
    },
    AVProfile {
        profile: AV_PROFILE_APV_400_10,
        name: Some("400-10"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];

pub static FF_ASTC_PROFILES: &[AVProfile] = &[
    AVProfile {
        profile: AV_PROFILE_ASTC_LDR_SRGB,
        name: Some("sRGB LDR"),
    },
    AVProfile {
        profile: AV_PROFILE_ASTC_LDR,
        name: Some("Linear LDR"),
    },
    AVProfile {
        profile: AV_PROFILE_ASTC_HDR_RGB_LDR_A,
        name: Some("HDR RGB, LDR alpha"),
    },
    AVProfile {
        profile: AV_PROFILE_ASTC_HDR,
        name: Some("HDR"),
    },
    AVProfile {
        profile: AV_PROFILE_ASTC_LINEAR_ANY,
        name: Some("Linear (any)"),
    },
    AVProfile {
        profile: AV_PROFILE_UNKNOWN,
        name: None,
    },
];
