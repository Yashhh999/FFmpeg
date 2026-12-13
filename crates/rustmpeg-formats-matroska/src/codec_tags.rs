//! Matroska CodecID strings - verbatim ff_mkv_codec_tags from libavformat/matroska.c @ 6f15ff6.

pub const MKV_CODEC_TAGS: &[(&str, i32)] = &[
    ("A_AAC", 396), // AV_CODEC_ID_AAC
    ("A_AC3", 397), // AV_CODEC_ID_AC3
    ("A_ALAC", 410), // AV_CODEC_ID_ALAC
    ("A_ATRAC/AT1", 440), // AV_CODEC_ID_ATRAC1
    ("A_DTS", 398), // AV_CODEC_ID_DTS
    ("A_EAC3", 434), // AV_CODEC_ID_EAC3
    ("A_FLAC", 406), // AV_CODEC_ID_FLAC
    ("A_MLP", 423), // AV_CODEC_ID_MLP
    ("A_MPEG/L2", 394), // AV_CODEC_ID_MP2
    ("A_MPEG/L1", 436), // AV_CODEC_ID_MP1
    ("A_MPEG/L3", 395), // AV_CODEC_ID_MP3
    ("A_OPUS", 454), // AV_CODEC_ID_OPUS
    ("A_OPUS/EXPERIMENTAL", 454), // AV_CODEC_ID_OPUS
    ("A_PCM/FLOAT/IEEE", 299), // AV_CODEC_ID_PCM_F32LE
    ("A_PCM/FLOAT/IEEE", 301), // AV_CODEC_ID_PCM_F64LE
    ("A_PCM/INT/BIG", 279), // AV_CODEC_ID_PCM_S16BE
    ("A_PCM/INT/BIG", 291), // AV_CODEC_ID_PCM_S24BE
    ("A_PCM/INT/BIG", 287), // AV_CODEC_ID_PCM_S32BE
    ("A_PCM/INT/LIT", 278), // AV_CODEC_ID_PCM_S16LE
    ("A_PCM/INT/LIT", 290), // AV_CODEC_ID_PCM_S24LE
    ("A_PCM/INT/LIT", 286), // AV_CODEC_ID_PCM_S32LE
    ("A_PCM/INT/LIT", 283), // AV_CODEC_ID_PCM_U8
    ("A_QUICKTIME/QDMC", 444), // AV_CODEC_ID_QDMC
    ("A_QUICKTIME/QDM2", 413), // AV_CODEC_ID_QDM2
    ("A_REAL/14_4", 383), // AV_CODEC_ID_RA_144
    ("A_REAL/28_8", 384), // AV_CODEC_ID_RA_288
    ("A_REAL/ATRC", 425), // AV_CODEC_ID_ATRAC3
    ("A_REAL/COOK", 414), // AV_CODEC_ID_COOK
    ("A_REAL/SIPR", 435), // AV_CODEC_ID_SIPR
    ("A_TRUEHD", 438), // AV_CODEC_ID_TRUEHD
    ("A_TTA1", 416), // AV_CODEC_ID_TTA
    ("A_VORBIS", 399), // AV_CODEC_ID_VORBIS
    ("A_WAVPACK4", 419), // AV_CODEC_ID_WAVPACK
    ("D_WEBVTT/SUBTITLES", 523), // AV_CODEC_ID_WEBVTT
    ("D_WEBVTT/CAPTIONS", 523), // AV_CODEC_ID_WEBVTT
    ("D_WEBVTT/DESCRIPTIONS", 523), // AV_CODEC_ID_WEBVTT
    ("D_WEBVTT/METADATA", 523), // AV_CODEC_ID_WEBVTT
    ("S_TEXT/UTF8", 522), // AV_CODEC_ID_SUBRIP
    ("S_TEXT/UTF8", 507), // AV_CODEC_ID_TEXT
    ("S_TEXT/ASCII", 507), // AV_CODEC_ID_TEXT
    ("S_TEXT/ASS", 527), // AV_CODEC_ID_ASS
    ("S_TEXT/SSA", 527), // AV_CODEC_ID_ASS
    ("S_ASS", 527), // AV_CODEC_ID_ASS
    ("S_SSA", 527), // AV_CODEC_ID_ASS
    ("S_VOBSUB", 505), // AV_CODEC_ID_DVD_SUBTITLE
    ("S_DVBSUB", 506), // AV_CODEC_ID_DVB_SUBTITLE
    ("S_HDMV/PGS", 511), // AV_CODEC_ID_HDMV_PGS_SUBTITLE
    ("S_HDMV/TEXTST", 528), // AV_CODEC_ID_HDMV_TEXT_SUBTITLE
    ("S_ARIBSUB", 530), // AV_CODEC_ID_ARIB_CAPTION
    ("V_AV1", 222), // AV_CODEC_ID_AV1
    ("V_AVS2", 191), // AV_CODEC_ID_AVS2
    ("V_AVS3", 193), // AV_CODEC_ID_AVS3
    ("V_DIRAC", 116), // AV_CODEC_ID_DIRAC
    ("V_FFV1", 33), // AV_CODEC_ID_FFV1
    ("V_JPEG2000", 88), // AV_CODEC_ID_JPEG2000
    ("V_MJPEG", 7), // AV_CODEC_ID_MJPEG
    ("V_MPEG1", 1), // AV_CODEC_ID_MPEG1VIDEO
    ("V_MPEG2", 2), // AV_CODEC_ID_MPEG2VIDEO
    ("V_MPEG4/ISO/ASP", 12), // AV_CODEC_ID_MPEG4
    ("V_MPEG4/ISO/AP", 12), // AV_CODEC_ID_MPEG4
    ("V_MPEG4/ISO/SP", 12), // AV_CODEC_ID_MPEG4
    ("V_MPEG4/ISO/AVC", 27), // AV_CODEC_ID_H264
    ("V_MPEGH/ISO/HEVC", 172), // AV_CODEC_ID_HEVC
    ("V_MPEGI/ISO/VVC", 195), // AV_CODEC_ID_VVC
    ("V_MPEG4/MS/V3", 16), // AV_CODEC_ID_MSMPEG4V3
    ("V_PRORES", 147), // AV_CODEC_ID_PRORES
    ("V_REAL/RV10", 5), // AV_CODEC_ID_RV10
    ("V_REAL/RV20", 6), // AV_CODEC_ID_RV20
    ("V_REAL/RV30", 68), // AV_CODEC_ID_RV30
    ("V_REAL/RV40", 69), // AV_CODEC_ID_RV40
    ("V_SNOW", 205), // AV_CODEC_ID_SNOW
    ("V_THEORA", 30), // AV_CODEC_ID_THEORA
    ("V_UNCOMPRESSED", 13), // AV_CODEC_ID_RAWVIDEO
    ("V_VP8", 139), // AV_CODEC_ID_VP8
    ("V_VP9", 166), // AV_CODEC_ID_VP9
];

/// `av_strstart` prefix match used by matroskadec (first match wins).
pub fn mkv_codec_id_from_string(s: &str) -> i32 {
    for (tag, id) in MKV_CODEC_TAGS {
        if s.starts_with(tag) {
            // PCM INT disambiguation by bit depth is done by caller (matroskadec checks track bits).
            return *id;
        }
    }
    0 // AV_CODEC_ID_NONE
}

/// Reverse lookup for muxing (first match).
pub fn mkv_string_for_codec(id: i32) -> Option<&'static str> {
    MKV_CODEC_TAGS.iter().find(|e| e.1 == id).map(|e| e.0)
}
