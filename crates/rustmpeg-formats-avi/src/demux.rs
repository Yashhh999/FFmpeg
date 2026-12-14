//! AVI demuxer — port of `avi_probe` / `avi_read_header` /
//! `avi_read_packet` / `avi_read_idx1` (avidec.c), plus the core paths of
//! `ff_get_bmp_header` and `ff_get_wav_header` (riffdec.c).
//!
//! Packet delivery uses the `idx1` index when present (offsets are
//! resolved against the several bases found in the wild by checking the
//! chunk tag at the candidate position); otherwise the `movi` list is
//! scanned sequentially. Timestamps follow upstream's per-stream
//! `frame_offset`/`get_duration` scheme: byte-accumulated when
//! `dwSampleSize != 0`, block-aligned sample counts when only the WAV
//! block align is known, and one tick per chunk otherwise (video).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::intreadwrite::av_rl32;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, mktag, pkt_flag};

/// `AVPROBE_SCORE_MAX` (avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;

const fn tg(a: u8, b: u8, c: u8, d: u8) -> u32 {
    mktag(a, b, c, d) as u32
}

/// Probe headers accepted by `get_riff`/`avi_probe` (avidec.c): the pair
/// (RIFF form tag, form type) as 4-byte strings.
const AVI_HEADERS: &[([u8; 4], [u8; 4])] = &[
    (*b"RIFF", *b"AVI "),
    (*b"RIFF", *b"AVIX"),
    (*b"RIFF", *b"AVI\x19"),
    (*b"ON2 ", *b"ON2f"),
    (*b"RIFF", *b"AMV "),
];

/// Video fourcc -> codec (`ff_codec_bmp_tags` subset, riff.c @ 6f15ff6).
/// Order matters for the reverse lookup (first match wins), mirroring
/// upstream. Obscure vendor fourccs are omitted; unknown tags map to
/// `AV_CODEC_ID_NONE` (packets are still delivered).
pub const BMP_TAGS: &[(i32, u32)] = &[
    // LCL
    (AV_CODEC_ID_MSZH, tg(b'M', b'S', b'Z', b'H')),
    (AV_CODEC_ID_ZLIB, tg(b'Z', b'L', b'I', b'B')),
    // Huffyuv
    (AV_CODEC_ID_HUFFYUV, tg(b'H', b'F', b'Y', b'U')),
    (AV_CODEC_ID_FFVHUFF, tg(b'F', b'F', b'V', b'H')),
    (AV_CODEC_ID_HYMT, tg(b'H', b'Y', b'M', b'T')),
    // Ut Video
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'Y', b'0')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'H', b'0')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'H', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'Y', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'H', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'Y', b'0')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'H', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'Y', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'H', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'R', b'A')),
    // H.264
    (AV_CODEC_ID_H264, tg(b'H', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'h', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'X', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'x', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'a', b'v', b'c', b'1')),
    (AV_CODEC_ID_H264, tg(b'D', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, tg(b'V', b'S', b'S', b'H')),
    // H.263 / H.261
    (AV_CODEC_ID_H263, tg(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'X', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'U', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263P, tg(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H261, tg(b'H', b'2', b'6', b'1')),
    // MPEG-4
    (AV_CODEC_ID_MPEG4, tg(b'F', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'I', b'V', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'X', b'5', b'0')),
    (AV_CODEC_ID_MPEG4, tg(b'X', b'V', b'I', b'D')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'P', b'4', b'S')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'4', b'S', b'2')),
    (AV_CODEC_ID_MPEG4, tg(4, 0, 0, 0)),
    (AV_CODEC_ID_MPEG4, tg(b'm', b'p', b'4', b'v')),
    (AV_CODEC_ID_MPEG4, tg(b'3', b'I', b'V', b'2')),
    (AV_CODEC_ID_MPEG4, tg(b'W', b'A', b'W', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'F', b'F', b'D', b'S')),
    (AV_CODEC_ID_MPEG4, tg(b'F', b'V', b'F', b'W')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'C', b'C', b'D')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'P', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'S', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'X', b'G', b'M')),
    // MS MPEG-4
    (AV_CODEC_ID_MSMPEG4V3, tg(b'M', b'P', b'4', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'M', b'P', b'G', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'5')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'4')),
    (AV_CODEC_ID_MSMPEG4V2, tg(b'M', b'P', b'4', b'2')),
    (AV_CODEC_ID_MSMPEG4V2, tg(b'D', b'I', b'V', b'2')),
    (AV_CODEC_ID_MSMPEG4V1, tg(b'M', b'P', b'G', b'4')),
    (AV_CODEC_ID_MSMPEG4V1, tg(b'M', b'P', b'4', b'1')),
    // WMV / VC-1
    (AV_CODEC_ID_WMV1, tg(b'W', b'M', b'V', b'1')),
    (AV_CODEC_ID_WMV2, tg(b'W', b'M', b'V', b'2')),
    (AV_CODEC_ID_WMV2, tg(b'G', b'X', b'V', b'E')),
    (AV_CODEC_ID_VC1, tg(b'W', b'M', b'V', b'3')),
    // DV
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b's', b'd')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'h', b'd')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b's', b'l')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'5', b'0')),
    (AV_CODEC_ID_DVVIDEO, tg(b'c', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, tg(b'C', b'D', b'V', b'H')),
    // MPEG-1/2
    (AV_CODEC_ID_MPEG1VIDEO, tg(b'm', b'p', b'g', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'm', b'p', b'g', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'P', b'E', b'G')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(b'P', b'I', b'M', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'P', b'I', b'M', b'2')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(1, 0, 0, 16)),
    (AV_CODEC_ID_MPEG2VIDEO, tg(2, 0, 0, 16)),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'm', b'p', b'g', b'v')),
    // MJPEG family (MJPG must precede the JPEG-LS duplicate, as upstream)
    (AV_CODEC_ID_MJPEG, tg(b'M', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'S', b'C', b'2')),
    (AV_CODEC_ID_MJPEG, tg(b'd', b'm', b'b', b'1')),
    (AV_CODEC_ID_MJPEG, tg(b'm', b'j', b'p', b'a')),
    (AV_CODEC_ID_LJPEG, tg(b'L', b'J', b'P', b'G')),
    (AV_CODEC_ID_JPEGLS, tg(b'M', b'J', b'L', b'S')),
    (AV_CODEC_ID_MJPEG, tg(b'j', b'p', b'e', b'g')),
    (AV_CODEC_ID_MJPEG, tg(b'A', b'C', b'D', b'V')),
    (AV_CODEC_ID_MJPEG, tg(b'Q', b'I', b'V', b'G')),
    (AV_CODEC_ID_AVRN, tg(b'A', b'V', b'R', b'n')),
    // HuffYUV / FFV1 / CYUV
    (AV_CODEC_ID_HUFFYUV, tg(b'H', b'F', b'Y', b'U')),
    (AV_CODEC_ID_FFVHUFF, tg(b'F', b'F', b'V', b'H')),
    (AV_CODEC_ID_FFV1, tg(b'F', b'F', b'V', b'1')),
    (AV_CODEC_ID_CYUV, tg(b'C', b'Y', b'U', b'V')),
    // Raw video fourccs (tag 0 first: the BI_RGB case)
    (AV_CODEC_ID_RAWVIDEO, tg(0, 0, 0, 0)),
    (AV_CODEC_ID_RAWVIDEO, tg(3, 0, 0, 0)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'Y', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'2', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'2', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'V', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'U', b'Y', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'U', b'Y', b'V', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'N', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'8', b'0', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'V', b'9')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'U', b'9')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'1', b'5')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'3', b'2')),
    // VP6/VP8/VP9, Flash, Theora, RealVideo, AV1, HEVC (unofficial list)
    (AV_CODEC_ID_VP6, tg(b'V', b'P', b'6', b'0')),
    (AV_CODEC_ID_VP6, tg(b'V', b'P', b'6', b'1')),
    (AV_CODEC_ID_VP6A, tg(b'V', b'P', b'6', b'A')),
    (AV_CODEC_ID_VP6F, tg(b'V', b'P', b'6', b'F')),
    (AV_CODEC_ID_VP8, tg(b'V', b'P', b'8', b'0')),
    (AV_CODEC_ID_VP9, tg(b'V', b'P', b'9', b'0')),
    (AV_CODEC_ID_MSVIDEO1, tg(b'M', b'S', b'V', b'C')),
    (AV_CODEC_ID_CINEPAK, tg(b'c', b'v', b'i', b'd')),
    (AV_CODEC_ID_FLASHSV, tg(b'F', b'S', b'V', b'1')),
    (AV_CODEC_ID_ULTI, tg(b'U', b'L', b'T', b'I')),
    (AV_CODEC_ID_THEORA, tg(b't', b'h', b'e', b'o')),
    (AV_CODEC_ID_ZMBV, tg(b'Z', b'M', b'B', b'V')),
    (AV_CODEC_ID_RV30, tg(b'R', b'V', b'3', b'0')),
    (AV_CODEC_ID_RV40, tg(b'R', b'V', b'4', b'0')),
    (AV_CODEC_ID_AV1, tg(b'A', b'V', b'0', b'1')),
    (AV_CODEC_ID_HEVC, tg(b'H', b'E', b'V', b'C')),
    (AV_CODEC_ID_HEVC, tg(b'H', b'2', b'6', b'5')),
    (AV_CODEC_ID_INDEO3, tg(b'I', b'V', b'3', b'1')),
    (AV_CODEC_ID_INDEO4, tg(b'I', b'V', b'4', b'1')),
    (AV_CODEC_ID_INDEO5, tg(b'I', b'V', b'5', b'0')),
];

/// `ff_codec_get_id(ff_codec_bmp_tags, tag)` — first match.
pub fn bmp_codec_get_id(tag: u32) -> i32 {
    BMP_TAGS
        .iter()
        .find(|e| e.1 == tag)
        .map(|e| e.0)
        .unwrap_or(AV_CODEC_ID_NONE)
}

/// `ff_codec_get_tag(ff_codec_bmp_tags, codec_id)` — first match.
pub fn bmp_codec_get_tag(codec_id: i32) -> u32 {
    BMP_TAGS
        .iter()
        .find(|e| e.0 == codec_id)
        .map(|e| e.1)
        .unwrap_or(0)
}

/// WAV codec-tag subset (first entries of `ff_codec_wav_tags`, riff.c).
/// Used for AVI audio `strf` (WAVEFORMATEX), whose tag space is the WAV
/// tag space. Order matters (PCM tag 1 refines by bits-per-sample).
pub const WAV_TAGS_SUBSET: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    (AV_CODEC_ID_PCM_U8, 0x0001),
    (AV_CODEC_ID_PCM_S24LE, 0x0001),
    (AV_CODEC_ID_PCM_S32LE, 0x0001),
    (AV_CODEC_ID_PCM_S64LE, 0x0001),
    (AV_CODEC_ID_ADPCM_MS, 0x0002),
    (AV_CODEC_ID_PCM_F32LE, 0x0003),
    (AV_CODEC_ID_PCM_F64LE, 0x0003),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    (AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_AAC, 0x00FF),
    (AV_CODEC_ID_WMAV1, 0x0160),
    (AV_CODEC_ID_WMAV2, 0x0161),
    (AV_CODEC_ID_WMAPRO, 0x0162),
    (AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (AV_CODEC_ID_XMA1, 0x0165),
    (AV_CODEC_ID_XMA2, 0x0166),
    (AV_CODEC_ID_DVAUDIO, 0x0215),
    (AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_AAC, 0x1600),
    (AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (AV_CODEC_ID_AC3, 0x2000),
    (AV_CODEC_ID_DTS, 0x2001),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    (AV_CODEC_ID_OPUS, 0x704F),
    (AV_CODEC_ID_DFPWM, 0xFFFE),
];

/// `ff_codec_get_id(wav_tags_subset, tag)` — first match.
pub fn wav_codec_get_id(tag: u32) -> i32 {
    WAV_TAGS_SUBSET
        .iter()
        .find(|e| e.1 == tag)
        .map(|e| e.0)
        .unwrap_or(AV_CODEC_ID_NONE)
}

/// `ff_codec_get_tag(wav_tags_subset, codec_id)` — first match.
pub fn wav_codec_get_tag(codec_id: i32) -> u32 {
    WAV_TAGS_SUBSET
        .iter()
        .find(|e| e.0 == codec_id)
        .map(|e| e.1)
        .unwrap_or(0)
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (little-endian callers).
pub fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be {
                    AV_CODEC_ID_PCM_F64BE
                } else {
                    AV_CODEC_ID_PCM_F64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    AV_CODEC_ID_NONE
}

/// `ff_wav_codec_get_id(tag, bps)` = subset lookup + PCM refinement.
pub fn ff_wav_codec_get_id(tag: u32, bps: i32) -> i32 {
    let id = wav_codec_get_id(tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        return ff_get_pcm_codec_id(bps, false, false, !1);
    }
    if id == AV_CODEC_ID_PCM_F32LE {
        return ff_get_pcm_codec_id(bps, true, false, 0);
    }
    if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        return AV_CODEC_ID_ADPCM_ZORK;
    }
    id
}

fn default_channel_mask(nb: i32) -> u64 {
    const BACK: [u64; 9] = [
        0,
        0x4,
        0x3,
        0x3 | 0x4,
        0x3 | 0x4 | 0x8,
        0x3 | 0x4 | 0x8 | 0x10,
        0x3 | 0x4 | 0x8 | 0x10 | 0x20,
        0x3 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200,
        0x3 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200 | 0x2000 | 0x1000,
    ];
    if nb >= 0 && (nb as usize) < BACK.len() {
        BACK[nb as usize]
    } else if nb > 0 && nb < 64 {
        (1u64 << nb) - 1
    } else {
        0
    }
}

fn pcm_sample_fmt(codec_id: i32) -> i32 {
    use rustmpeg_util::{
        AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16,
        AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_U8,
    };
    match codec_id {
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => AV_SAMPLE_FMT_S16,
        AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE => AV_SAMPLE_FMT_S32,
        AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE => AV_SAMPLE_FMT_S64,
        AV_CODEC_ID_PCM_U8 => AV_SAMPLE_FMT_U8,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => AV_SAMPLE_FMT_FLT,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => AV_SAMPLE_FMT_DBL,
        _ => AV_SAMPLE_FMT_NONE,
    }
}

/// `pix_fmt_bps_avi` (libavcodec/raw.c): pixel format chosen by the AVI
/// raw decoder from bits-per-sample when the fourcc is BI_RGB (0).
fn pix_fmt_for_bps_avi(bps: i32) -> i32 {
    match bps {
        1 | 2 | 4 | 8 => rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8,
        12 => 52,      // AV_PIX_FMT_RGB444LE (no exported const)
        15 | 16 => 39, // AV_PIX_FMT_RGB555LE
        24 => rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24,
        32 => rustmpeg_util::pixfmt::AV_PIX_FMT_BGRA,
        _ => rustmpeg_util::pixfmt::AV_PIX_FMT_NONE,
    }
}

/// Pixel format for a rawvideo fourcc (subset of `raw_pix_fmt_tags`).
fn pix_fmt_for_raw(tag: &[u8; 4], bps: i32) -> i32 {
    match tag {
        b"I420" | b"YV12" | b"IYUV" => rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P,
        b"YUY2" | b"YUYV" => 1, // AV_PIX_FMT_YUYV422
        b"UYVY" => 15,          // AV_PIX_FMT_UYVY422
        b"NV12" => rustmpeg_util::pixfmt::AV_PIX_FMT_NV12,
        _ => pix_fmt_for_bps_avi(bps),
    }
}

/// Per-stream demux state (`AVIStream` analogue).
#[derive(Debug, Clone)]
pub struct AviStreamState {
    pub fcc_type: [u8; 4],
    pub handler: u32,
    pub scale: u32,
    pub rate: u32,
    /// Effective sample size (0 for video; adjusted to the WAV block
    /// align for audio when they disagree, as upstream does in `strf`).
    pub sample_size: i64,
    /// Initial `frame_offset` (`dwStart * max(1, dwSampleSize)`).
    pub cum_len: i64,
    pub frame_offset: i64,
    /// Audio block align from WAVEFORMATEX (`dshow_block_align`).
    pub dshow_block_align: i32,
    pub dw_length: u32,
}

impl AviStreamState {
    /// `get_duration(ast, len)` (avidec.c).
    #[must_use]
    pub fn get_duration(&self, len: i64) -> i64 {
        if self.sample_size != 0 {
            len
        } else if self.dshow_block_align > 0 {
            (len + i64::from(self.dshow_block_align) - 1) / i64::from(self.dshow_block_align)
        } else {
            1
        }
    }

    /// Packet duration in stream time_base ticks for a `len`-byte slice.
    #[must_use]
    pub fn duration_units(&self, len: i64) -> i64 {
        let d = self.get_duration(len);
        if self.sample_size > 0 {
            d / self.sample_size
        } else {
            d
        }
    }

    /// DTS (stream ticks) for a cumulative `frame_offset` value.
    #[must_use]
    pub fn dts_of(&self, cum: i64) -> i64 {
        if self.sample_size > 0 {
            cum / self.sample_size
        } else {
            cum
        }
    }
}

/// One chunk in file order (`AVIndexEntry` + chunk tag analogue).
#[derive(Debug, Clone)]
pub struct AviIndexEntry {
    pub stream_index: usize,
    pub tag: [u8; 4],
    pub flags: u32,
    /// Absolute file offset of the chunk header.
    pub pos: i64,
    pub size: i64,
    /// Cumulative `frame_offset` before this chunk (set at header time).
    pub timestamp: i64,
}

#[derive(Debug, Clone)]
struct CurChunk {
    stream_index: usize,
    pos: i64,
    size: i64,
    remaining: i64,
    flags: u32,
}

struct RawIdx {
    tag: [u8; 4],
    flags: u32,
    pos: u32,
    len: u32,
}

/// AVI demuxer.
#[derive(Debug, Default)]
pub struct AviDemuxer {
    pub stream_states: Vec<AviStreamState>,
    pub entries: Vec<AviIndexEntry>,
    /// File offset of the `movi` fourcc (`avi->movi_list` upstream).
    pub movi_list: i64,
    pub movi_end: i64,
    pub riff_end: i64,
    pub index_loaded: bool,
    next_entry: usize,
    cur: Option<CurChunk>,
}

struct HeaderInfo {
    avih_width: i32,
    avih_height: i32,
    frame_period: u32,
    movi_list: i64,
    movi_end: i64,
    found_movi: bool,
    current_stream: Option<usize>,
    idx1_pos: Option<i64>,
    file_size: i64,
}

fn read_at(io: &mut dyn AvioRead, pos: i64, buf: &mut [u8]) -> Result<usize, i32> {
    io.avio_seek(pos, 0)?;
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = io.avio_read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

fn read_vec_at(io: &mut dyn AvioRead, pos: i64, len: usize) -> Result<Vec<u8>, i32> {
    let mut v = vec![0u8; len];
    let n = read_at(io, pos, &mut v)?;
    v.truncate(n);
    Ok(v)
}

fn tag_at(io: &mut dyn AvioRead, pos: i64) -> Option<[u8; 4]> {
    let mut b = [0u8; 4];
    if read_at(io, pos, &mut b).ok()? == 4 {
        Some(b)
    } else {
        None
    }
}

fn u32_at(io: &mut dyn AvioRead, pos: i64) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    if read_at(io, pos, &mut b)? < 4 {
        return Err(AVERROR_EOF);
    }
    Ok(av_rl32(&b))
}

fn p_u16(p: &[u8], off: usize) -> u16 {
    if off + 2 <= p.len() {
        u16::from_le_bytes([p[off], p[off + 1]])
    } else {
        0
    }
}

fn p_u32(p: &[u8], off: usize) -> u32 {
    if off + 4 <= p.len() {
        av_rl32(&p[off..off + 4])
    } else {
        0
    }
}

fn p_i32(p: &[u8], off: usize) -> i32 {
    p_u32(p, off) as i32
}

fn stream_index_of_tag(tag: &[u8; 4]) -> Option<usize> {
    if tag[0].is_ascii_digit() && tag[1].is_ascii_digit() {
        Some(((tag[0] - b'0') as usize) * 10 + (tag[1] - b'0') as usize)
    } else {
        None
    }
}

impl AviDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avi_probe`.
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 12 {
            return 0;
        }
        for (riff, form) in AVI_HEADERS {
            if &data[0..4] == riff && &data[8..12] == form {
                return AVPROBE_SCORE_MAX;
            }
        }
        0
    }

    fn parse_strh(&mut self, info: &HeaderInfo, ctx: &mut AVFormatContext, p: &[u8]) {
        let mut fcc = [0u8; 4];
        if p.len() >= 4 {
            fcc.copy_from_slice(&p[0..4]);
        }
        if &fcc == b"pads" {
            return;
        }
        let handler = p_u32(p, 4);
        let mut scale = p_u32(p, 20);
        let mut rate = p_u32(p, 24);
        if scale == 0 || rate == 0 {
            if info.frame_period != 0 {
                scale = info.frame_period;
                rate = 1_000_000;
            } else {
                scale = 1;
                rate = 25;
            }
        }
        let start_raw = p_u32(p, 28);
        let length = p_u32(p, 32);
        let sample_raw = p_u32(p, 44);
        let codec_type = match &fcc {
            b"vids" => AVMEDIA_TYPE_VIDEO,
            b"auds" => AVMEDIA_TYPE_AUDIO,
            b"txts" => AVMEDIA_TYPE_SUBTITLE,
            b"dats" => AVMEDIA_TYPE_DATA,
            _ => AVMEDIA_TYPE_DATA,
        };
        let idx = ctx.streams.len();
        let scale_i = i32::try_from(scale).unwrap_or(i32::MAX);
        let rate_i = i32::try_from(rate).unwrap_or(i32::MAX);
        {
            let st = ctx.new_stream();
            st.id = idx as i32;
            st.codecpar.codec_type = codec_type;
            st.time_base = AVRational::new(scale_i, rate_i);
            if codec_type == AVMEDIA_TYPE_VIDEO {
                st.avg_frame_rate = AVRational::new(rate_i, scale_i);
                st.r_frame_rate = AVRational::new(rate_i, scale_i);
            }
            st.start_time = 0;
            st.nb_frames = i64::from(length);
            if sample_raw == 0 {
                st.duration = i64::from(length);
            }
        }
        let effective_sample = if codec_type == AVMEDIA_TYPE_VIDEO {
            0
        } else {
            i64::from(sample_raw)
        };
        let cum_len = i64::from(start_raw) * i64::from(sample_raw.max(1));
        self.stream_states.push(AviStreamState {
            fcc_type: fcc,
            handler,
            scale,
            rate,
            sample_size: effective_sample,
            cum_len,
            frame_offset: cum_len,
            dshow_block_align: 0,
            dw_length: length,
        });
    }

    fn parse_strf(
        &mut self,
        info: &HeaderInfo,
        ctx: &mut AVFormatContext,
        p: &[u8],
    ) -> Result<(), i32> {
        let Some(si) = info.current_stream else {
            return Ok(());
        };
        if si >= ctx.streams.len() || si >= self.stream_states.len() {
            return Ok(());
        }
        match &self.stream_states[si].fcc_type {
            b"vids" => self.parse_bmp(info, ctx, si, p),
            b"auds" => self.parse_wave(ctx, si, p),
            _ => {
                let par = &mut ctx.streams[si].codecpar;
                par.codec_id = AV_CODEC_ID_NONE;
                par.codec_tag = 0;
                Ok(())
            }
        }
    }

    fn parse_bmp(
        &self,
        info: &HeaderInfo,
        ctx: &mut AVFormatContext,
        si: usize,
        p: &[u8],
    ) -> Result<(), i32> {
        let handler = self.stream_states[si].handler;
        let (width_raw, height_raw, bpp, comp, extradata) = if p.len() >= 40 {
            let bi_size = p_u32(p, 0);
            if bi_size == 12 {
                (
                    i32::from(p_u16(p, 4)),
                    i32::from(p_u16(p, 6)),
                    i32::from(p_u16(p, 10)),
                    0u32,
                    if p.len() > 12 {
                        p[12..].to_vec()
                    } else {
                        Vec::new()
                    },
                )
            } else {
                (
                    p_i32(p, 4),
                    p_i32(p, 8),
                    i32::from(p_u16(p, 14)),
                    p_u32(p, 16),
                    if p.len() > 40 {
                        p[40..].to_vec()
                    } else {
                        Vec::new()
                    },
                )
            }
        } else if p.len() >= 12 {
            // BITMAPCOREHEADER fallback
            (
                i32::from(p_u16(p, 4)),
                i32::from(p_u16(p, 6)),
                i32::from(p_u16(p, 10)),
                0u32,
                if p.len() > 12 {
                    p[12..].to_vec()
                } else {
                    Vec::new()
                },
            )
        } else {
            return Ok(());
        };
        if height_raw == i32::MIN {
            return Err(AVERROR_INVALIDDATA);
        }
        let par = &mut ctx.streams[si].codecpar;
        // DivX subtitle ([DXSB]/[DXSA] compression tag) — upstream sets
        // this before reading any extradata.
        if comp == tg(b'D', b'X', b'S', b'B') || comp == tg(b'D', b'X', b'S', b'A') {
            par.codec_type = AVMEDIA_TYPE_SUBTITLE;
            par.codec_tag = comp;
            par.codec_id = AV_CODEC_ID_XSUB;
            par.extradata = Vec::new();
            par.width = width_raw;
            par.height = height_raw.checked_abs().unwrap_or(0);
            par.bits_per_coded_sample = bpp;
            return Ok(());
        }
        let mut codec_id = bmp_codec_get_id(comp);
        if codec_id == AV_CODEC_ID_NONE {
            codec_id = bmp_codec_get_id(handler);
        }
        let mut codec_tag = comp;
        if codec_id == AV_CODEC_ID_MPEG4 && handler == tg(b'X', b'V', b'I', b'D') {
            codec_tag = handler;
        }
        // AVRN with non-1:1 extradata note is MJPEG upstream; the 31-byte
        // check needs the extradata, applied here for completeness.
        if codec_id == AV_CODEC_ID_AVRN
            && codec_tag == tg(b'A', b'V', b'R', b'n')
            && (extradata.len() < 31 || &extradata[28..31] != b"1:1")
        {
            codec_id = AV_CODEC_ID_MJPEG;
        }
        par.codec_type = AVMEDIA_TYPE_VIDEO;
        par.codec_tag = codec_tag;
        par.codec_id = codec_id;
        par.width = if width_raw == 0 {
            info.avih_width
        } else {
            width_raw
        };
        par.height = if height_raw == 0 {
            info.avih_height
        } else {
            height_raw.abs()
        };
        par.bits_per_coded_sample = bpp;
        par.extradata = extradata;
        par.format = if codec_id == AV_CODEC_ID_RAWVIDEO {
            let mut t = [0u8; 4];
            t.copy_from_slice(&comp.to_le_bytes());
            pix_fmt_for_raw(&t, bpp)
        } else {
            -1
        };
        // Upstream: a BI_RGB stream with positive height keeps frames
        // bottom-up, signalled by a "BottomUp" suffix on extradata.
        if comp == 0 && height_raw > 0 {
            par.extradata.extend_from_slice(b"BottomUp");
        }
        Ok(())
    }

    fn parse_wave(&mut self, ctx: &mut AVFormatContext, si: usize, p: &[u8]) -> Result<(), i32> {
        if p.len() < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        let handler = self.stream_states[si].handler;
        let id = u32::from(p_u16(p, 0));
        let (channels, sample_rate, bitrate, block_align) = if id != 0x0165 {
            (
                i32::from(p_u16(p, 2)),
                p_i32(p, 4),
                u64::from(p_u32(p, 8)) * 8,
                i32::from(p_u16(p, 12)),
            )
        } else {
            (0, 0, 0u64, 0)
        };
        let bits: i32 = if p.len() == 14 {
            8
        } else {
            i32::from(p_u16(p, 14))
        };
        let mut mask: u64 = 0;
        let mut extradata: Vec<u8> = Vec::new();
        let mut codec_tag;
        let mut codec_id;
        if id == 0xFFFE {
            codec_tag = 0;
            codec_id = AV_CODEC_ID_NONE;
        } else {
            codec_tag = id;
            codec_id = ff_wav_codec_get_id(id, bits);
        }
        let mut sample_rate = sample_rate;
        if p.len() >= 18 && id != 0x0165 {
            let cb_raw = i64::from(p_u16(p, 16));
            let mut pos = 18usize;
            let mut cb = cb_raw.min((p.len() - 18) as i64);
            if cb >= 22 && id == 0xFFFE {
                // WAVEFORMATEXTENSIBLE: validBits(2) + mask(4) + GUID(16)
                let m = p_u32(p, pos + 2);
                mask = u64::from(m);
                if pos + 6 + 16 <= p.len() {
                    let sub = av_rl32(&p[pos + 6..pos + 10]);
                    codec_tag = sub;
                    codec_id = ff_wav_codec_get_id(sub, bits);
                }
                pos += 22;
                cb -= 22;
            }
            if cb > 0 && pos + (cb as usize) <= p.len() {
                extradata = p[pos..pos + cb as usize].to_vec();
            }
        } else if id == 0x0165 && p.len() >= 32 {
            // XMA1: remainder is extradata; sample rate lives at +12.
            extradata = p[16..].to_vec();
            codec_id = AV_CODEC_ID_XMA1;
            if extradata.len() >= 16 {
                sample_rate = av_rl32(&extradata[12..16]) as i32;
            }
        }
        if handler == tg(b'A', b'x', b'a', b'n') {
            codec_id = AV_CODEC_ID_XAN_DPCM;
            codec_tag = 0;
        }
        if sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let par = &mut ctx.streams[si].codecpar;
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.sample_rate = sample_rate;
        par.block_align = block_align;
        par.bit_rate = bitrate as i64;
        par.bits_per_coded_sample = bits;
        par.codec_tag = codec_tag;
        par.codec_id = codec_id;
        par.extradata = extradata;
        par.ch_layout = ChannelLayout {
            mask,
            nb_channels: channels,
        };
        if par.ch_layout.mask == 0 && par.ch_layout.nb_channels > 0 {
            par.ch_layout.mask = default_channel_mask(par.ch_layout.nb_channels);
        }
        if par.ch_layout.mask != 0 && par.ch_layout.nb_channels == 0 {
            par.ch_layout.nb_channels = par.ch_layout.mask.count_ones() as i32;
        }
        par.format = pcm_sample_fmt(par.codec_id);
        // Stream-state adjustments (upstream `strf` audio case).
        self.stream_states[si].dshow_block_align = block_align;
        if self.stream_states[si].sample_size != 0
            && block_align != 0
            && self.stream_states[si].sample_size != i64::from(block_align)
        {
            self.stream_states[si].sample_size = i64::from(block_align);
        }
        Ok(())
    }

    fn parse_vprp(&self, _info: &HeaderInfo, ctx: &mut AVFormatContext, p: &[u8]) {
        let Some(si) = _info.current_stream else {
            return;
        };
        if si >= ctx.streams.len() || p.len() < 36 {
            return;
        }
        let aspect_den = i64::from(p_u16(p, 20));
        let aspect_num = i64::from(p_u16(p, 22));
        let active_num = i64::from(p_i32(p, 24));
        let active_den = i64::from(p_i32(p, 28));
        if aspect_num > 0 && aspect_den > 0 && active_num > 0 && active_den > 0 {
            let mut num = aspect_num * active_den;
            let mut den = aspect_den * active_num;
            let g = gcd_i64(num.abs(), den.abs());
            if g > 0 {
                num /= g;
                den /= g;
            }
            ctx.streams[si].sample_aspect_ratio = AVRational {
                num: i32::try_from(num).unwrap_or(i32::MAX),
                den: i32::try_from(den).unwrap_or(i32::MAX),
            };
            // upstream keeps codecpar SAR unset (dump.c guesses from stream)
        }
    }

    fn read_idx1_payload(io: &mut dyn AvioRead, idx_pos: i64) -> Result<Vec<RawIdx>, i32> {
        let size = i64::from(u32_at(io, idx_pos + 4)?);
        let payload = read_vec_at(io, idx_pos + 8, size.max(0) as usize)?;
        let mut out = Vec::new();
        let mut off = 0usize;
        while off + 16 <= payload.len() {
            let mut tag = [0u8; 4];
            tag.copy_from_slice(&payload[off..off + 4]);
            out.push(RawIdx {
                tag,
                flags: p_u32(&payload, off + 4),
                pos: p_u32(&payload, off + 8),
                len: p_u32(&payload, off + 12),
            });
            off += 16;
        }
        Ok(out)
    }

    fn find_idx1(io: &mut dyn AvioRead, start: i64, file_size: i64) -> Option<Vec<RawIdx>> {
        let mut pos = start;
        while pos + 8 <= file_size {
            let tag = tag_at(io, pos)?;
            let size = i64::from(u32_at(io, pos + 4).ok()?);
            let next = pos + 8 + size + (size & 1);
            if next <= pos {
                break;
            }
            if &tag == b"idx1" {
                return Self::read_idx1_payload(io, pos).ok();
            }
            pos = next;
        }
        None
    }

    fn convert_idx(&self, io: &mut dyn AvioRead, raw: Vec<RawIdx>) -> Vec<AviIndexEntry> {
        // Resolve the offset base by probing which candidate lands on
        // the entry's chunk tag (absolute, movi-relative, or
        // movi-data-relative as written by various muxers).
        let candidates: [i64; 3] = [0, self.movi_list, self.movi_list + 4];
        let mut best_base = self.movi_list;
        let mut best_score = 0usize;
        for base in candidates {
            let mut score = 0usize;
            for e in raw.iter().take(8) {
                if let Some(t) = tag_at(io, base + i64::from(e.pos)) {
                    if t == e.tag {
                        score += 1;
                    }
                }
            }
            if score > best_score {
                best_score = score;
                best_base = base;
            }
        }
        let mut cum: Vec<i64> = self.stream_states.iter().map(|s| s.cum_len).collect();
        let mut out = Vec::new();
        let mut last_pos: Option<i64> = None;
        for e in raw {
            let Some(si) = stream_index_of_tag(&e.tag) else {
                continue;
            };
            if si >= self.stream_states.len() {
                continue;
            }
            if &e.tag[2..4] == b"pc" {
                continue;
            }
            let pos = best_base + i64::from(e.pos);
            if last_pos == Some(pos) {
                // Duplicate position (upstream `last_idx` dedup): the
                // cumulative length still advances below.
                let st = &self.stream_states[si];
                cum[si] += st.get_duration(i64::from(e.len));
                continue;
            }
            last_pos = Some(pos);
            out.push(AviIndexEntry {
                stream_index: si,
                tag: e.tag,
                flags: e.flags,
                pos,
                size: i64::from(e.len),
                timestamp: cum[si],
            });
            let st = &self.stream_states[si];
            cum[si] += st.get_duration(i64::from(e.len));
        }
        out
    }

    fn scan_movi(&self, io: &mut dyn AvioRead, file_size: i64) -> Vec<AviIndexEntry> {
        let mut cum: Vec<i64> = self.stream_states.iter().map(|s| s.cum_len).collect();
        let mut out = Vec::new();
        let mut stack: Vec<i64> = Vec::new();
        let mut end = self.movi_end.min(file_size);
        let mut pos = self.movi_list + 4;
        while pos + 8 <= end {
            let Some(tag) = tag_at(io, pos) else {
                break;
            };
            let Ok(size) = u32_at(io, pos + 4) else {
                break;
            };
            let size = i64::from(size);
            let data_pos = pos + 8;
            let next = data_pos + size + (size & 1);
            if next <= pos {
                break;
            }
            if &tag == b"LIST" {
                if size >= 4 {
                    if let Some(typ) = tag_at(io, data_pos) {
                        if &typ[..3] == b"rec" {
                            stack.push(end);
                            end = (data_pos + size).min(file_size);
                            pos = data_pos + 4;
                            continue;
                        }
                    }
                }
                pos = next;
                continue;
            }
            if let Some(si) = stream_index_of_tag(&tag) {
                let kind = &tag[2..4];
                if si < self.stream_states.len()
                    && (kind == b"dc" || kind == b"db" || kind == b"wb" || kind == b"tx")
                {
                    let clamped = size.min((end - data_pos).max(0));
                    out.push(AviIndexEntry {
                        stream_index: si,
                        tag,
                        flags: 0x10,
                        pos,
                        size: clamped,
                        timestamp: cum[si],
                    });
                    let st = &self.stream_states[si];
                    cum[si] += st.get_duration(clamped);
                }
            }
            pos = next;
            while pos >= end {
                match stack.pop() {
                    Some(prev_end) => {
                        end = prev_end;
                        if pos < end {
                            break;
                        }
                    }
                    None => {
                        pos = end + 1;
                        break;
                    }
                }
            }
        }
        out
    }

    fn reset_to_entry(&mut self, idx: usize) {
        for s in &mut self.stream_states {
            s.frame_offset = s.cum_len;
        }
        let upto = idx.min(self.entries.len());
        for e in &self.entries[..upto] {
            let s = &mut self.stream_states[e.stream_index];
            s.frame_offset += s.get_duration(e.size);
        }
        self.next_entry = idx.min(self.entries.len());
        self.cur = None;
    }
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}

impl InputFormat for AviDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "avi"
    }

    fn long_name(&self) -> &'static str {
        "AVI (Audio Video Interleaved)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // get_riff: combined (form tag, form type) must match the table.
        let mut hdr = [0u8; 12];
        if read_at(io, 0, &mut hdr)? < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        if !AVI_HEADERS
            .iter()
            .any(|(r, f)| &hdr[0..4] == r && &hdr[8..12] == f)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let riff_size = i64::from(av_rl32(&hdr[4..8]));
        self.riff_end = riff_size + 8;
        let file_size = io.avio_size();
        let effective_end = if file_size > 0 {
            file_size.min(if self.riff_end > 8 {
                self.riff_end
            } else {
                file_size
            })
        } else {
            self.riff_end
        };
        let mut info = HeaderInfo {
            avih_width: 0,
            avih_height: 0,
            frame_period: 0,
            movi_list: -1,
            movi_end: -1,
            found_movi: false,
            current_stream: None,
            idx1_pos: None,
            file_size,
        };
        let mut walker = Walker {
            demux: self,
            info: &mut info,
        };
        walker.walk(ctx, io, 12, effective_end, 0)?;
        drop(walker);
        if !info.found_movi || ctx.streams.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.stream_states.len() != ctx.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.movi_list = info.movi_list;
        self.movi_end = info.movi_end;
        // Index: recorded idx1 (before movi, rare), else the idx1 after
        // movi_end, else a sequential movi scan.
        let raw_idx = match info.idx1_pos {
            Some(p) => Self::read_idx1_payload(io, p).ok(),
            None => Self::find_idx1(io, info.movi_end, file_size),
        };
        let (entries, from_idx) = match raw_idx {
            Some(raw) if !raw.is_empty() => (self.convert_idx(io, raw), true),
            _ => (self.scan_movi(io, file_size), false),
        };
        self.entries = entries;
        self.index_loaded = from_idx;
        // Stream durations from the entry list (upstream derives them
        // in find_stream_info from packet timestamps; the sums here
        // match ffprobe's duration_ts for well-formed files).
        for si in 0..ctx.streams.len() {
            let mut total: i64 = 0;
            let mut any = false;
            for e in &self.entries {
                if e.stream_index == si {
                    any = true;
                    total += self.stream_states[si].duration_units(e.size);
                }
            }
            if any {
                ctx.streams[si].duration = total;
            }
        }
        ctx.deduce_timing();
        ctx.format_name = "avi".to_string();
        ctx.format_long_name = "AVI (Audio Video Interleaved)".to_string();
        self.next_entry = 0;
        self.cur = None;
        for s in &mut self.stream_states {
            s.frame_offset = s.cum_len;
        }
        if let Some(first) = self.entries.first() {
            let _ = io.avio_seek(first.pos + 8, 0);
        } else {
            let _ = io.avio_seek(self.movi_list + 4, 0);
        }
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if self.cur.is_none() {
                let Some(entry) = self.entries.get(self.next_entry) else {
                    return Err(AVERROR_EOF);
                };
                let entry = entry.clone();
                self.cur = Some(CurChunk {
                    stream_index: entry.stream_index,
                    pos: entry.pos,
                    size: entry.size,
                    remaining: entry.size,
                    flags: entry.flags,
                });
                self.next_entry += 1;
            }
            let (si, chunk_pos, chunk_size, remaining, flags) = {
                let c = self.cur.as_ref().unwrap();
                (c.stream_index, c.pos, c.size, c.remaining, c.flags)
            };
            if si >= ctx.streams.len() || si >= self.stream_states.len() {
                self.cur = None;
                continue;
            }
            let sample_size = self.stream_states[si].sample_size;
            // Upstream resync split rule (avi_read_packet): whole chunk
            // unless a small nonzero sample size caps packet bytes.
            let want: i64 = if sample_size <= 1 {
                remaining
            } else if sample_size < 32 {
                remaining.min(1024 * sample_size)
            } else {
                remaining.min(sample_size)
            };
            let data_pos = chunk_pos + 8 + (chunk_size - remaining);
            let mut buf = vec![0u8; want.max(0) as usize];
            if want > 0 {
                io.avio_seek(data_pos, 0)?;
                let mut filled = 0usize;
                while filled < buf.len() {
                    let n = io.avio_read(&mut buf[filled..])?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled == 0 {
                    self.cur = None;
                    return Err(AVERROR_EOF);
                }
                buf.truncate(filled);
            }
            let read_len = buf.len() as i64;
            let (dts, duration) = {
                let st = &mut self.stream_states[si];
                let cur_cum = st.frame_offset;
                let d = st.dts_of(cur_cum);
                let dur = st.duration_units(read_len);
                st.frame_offset += st.get_duration(read_len);
                (d, dur)
            };
            let mut pkt = AVPacket::new(&buf);
            pkt.stream_index = si as i32;
            pkt.pos = data_pos;
            pkt.pts = dts;
            pkt.dts = dts;
            pkt.duration = duration;
            pkt.time_base = ctx.streams[si].time_base;
            pkt.flags =
                if flags & 0x10 != 0 || ctx.streams[si].codecpar.codec_type != AVMEDIA_TYPE_VIDEO {
                    pkt_flag::KEY
                } else {
                    0
                };
            if let Some(c) = self.cur.as_mut() {
                c.remaining -= read_len;
                if c.remaining <= 0 {
                    self.cur = None;
                }
            }
            if read_len == 0 && remaining > 0 {
                self.cur = None;
                return Err(AVERROR_EOF);
            }
            return Ok(pkt);
        }
    }

    /// Seek within the entry list. `by_bytes=false`: `ts` is a timestamp
    /// in stream 0's time_base (the convention of the WAV demuxer in
    /// this codebase); the cursor lands on stream 0's first entry at or
    /// after `ts`. `by_bytes=true`: `ts` is an absolute file offset and
    /// the cursor lands on the last entry starting at or before it.
    /// All streams' cumulative offsets are recomputed up to the cursor.
    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if self.entries.is_empty() {
            return Err(-22);
        }
        let target = if by_bytes {
            match self.entries.iter().rposition(|e| e.pos <= ts) {
                Some(i) => i,
                None => return Err(-22),
            }
        } else {
            if ts < 0 || self.stream_states.is_empty() {
                return Err(-22);
            }
            let state0 = &self.stream_states[0];
            let mut found = self.entries.len();
            for (i, e) in self.entries.iter().enumerate() {
                if e.stream_index == 0 && state0.dts_of(e.timestamp) >= ts {
                    found = i;
                    break;
                }
            }
            found
        };
        self.reset_to_entry(target);
        if target < self.entries.len() {
            let _ = io.avio_seek(self.entries[target].pos + 8, 0);
        }
        Ok(())
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        Ok(())
    }
}

/// Recursive header walker holding the borrowed demuxer + header info so
/// `strh` can set `current_stream` (which `parse_strh` alone cannot).
struct Walker<'a> {
    demux: &'a mut AviDemuxer,
    info: &'a mut HeaderInfo,
}

impl Walker<'_> {
    fn walk(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        start: i64,
        end: i64,
        depth: u32,
    ) -> Result<(), i32> {
        let mut pos = start;
        while pos + 8 <= end && !self.info.found_movi {
            let tag = match tag_at(io, pos) {
                Some(t) => t,
                None => break,
            };
            let size = match u32_at(io, pos + 4) {
                Ok(s) => i64::from(s),
                Err(_) => break,
            };
            let data_pos = pos + 8;
            let next = data_pos + size + (size & 1);
            if next <= pos {
                break;
            }
            match &tag {
                b"LIST" => {
                    if size >= 4 {
                        if let Some(typ) = tag_at(io, data_pos) {
                            if &typ == b"movi" {
                                self.info.movi_list = data_pos;
                                self.info.movi_end = if size != 0 {
                                    data_pos + size + (size & 1)
                                } else {
                                    self.info.file_size
                                };
                                self.info.found_movi = true;
                                return Ok(());
                            } else if &typ == b"INFO" {
                                // No format-metadata dict in this port's
                                // AVFormatContext; INFO is skipped.
                            } else if depth < 8 {
                                let sub_end = (data_pos + size).min(end);
                                self.walk(ctx, io, data_pos + 4, sub_end, depth + 1)?;
                            }
                        }
                    }
                }
                b"avih" => {
                    let payload = read_vec_at(io, data_pos, size.max(0) as usize)?;
                    self.info.frame_period = p_u32(&payload, 0);
                    self.info.avih_width = p_i32(&payload, 32);
                    self.info.avih_height = p_i32(&payload, 36);
                }
                b"strh" => {
                    let payload = read_vec_at(io, data_pos, size.max(0) as usize)?;
                    let before = self.demux.stream_states.len();
                    let info_ref: &HeaderInfo = self.info;
                    self.demux.parse_strh(info_ref, ctx, &payload);
                    if self.demux.stream_states.len() > before {
                        self.info.current_stream = Some(self.demux.stream_states.len() - 1);
                    }
                }
                b"strf" => {
                    if size > 0 {
                        let payload = read_vec_at(io, data_pos, size.max(0) as usize)?;
                        let info_ref: &HeaderInfo = self.info;
                        self.demux.parse_strf(info_ref, ctx, &payload)?;
                    }
                }
                b"strd" => {
                    if let Some(si) = self.info.current_stream {
                        if si < ctx.streams.len() && ctx.streams[si].codecpar.extradata.is_empty() {
                            let payload = read_vec_at(io, data_pos, size.max(0) as usize)?;
                            ctx.streams[si].codecpar.extradata = payload;
                        }
                    }
                }
                b"vprp" => {
                    let payload = read_vec_at(io, data_pos, size.max(0) as usize)?;
                    let info_ref: &HeaderInfo = self.info;
                    self.demux.parse_vprp(info_ref, ctx, &payload);
                }
                b"strn" | b"inam" | b"iart" | b"icop" | b"icmt" | b"ignr" | b"ipod" | b"isof"
                | b"isbj" => {
                    if let Some(si) = self.info.current_stream {
                        if si < ctx.streams.len() {
                            let payload = read_vec_at(io, data_pos, size.max(0) as usize)?;
                            let mut e = payload.len();
                            while e > 0 && payload[e - 1] == 0 {
                                e -= 1;
                            }
                            let value = String::from_utf8_lossy(&payload[..e]).into_owned();
                            let key = String::from_utf8_lossy(&tag).into_owned();
                            ctx.streams[si].metadata.push((key, value));
                        }
                    }
                }
                b"idx1" => {
                    self.info.idx1_pos = Some(pos);
                }
                _ => {}
            }
            pos = next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_scores() {
        let mut avi = Vec::new();
        avi.extend_from_slice(b"RIFF");
        avi.extend_from_slice(&0u32.to_le_bytes());
        avi.extend_from_slice(b"AVI ");
        assert_eq!(AviDemuxer::probe_bytes(&avi), 100);
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&0u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        assert_eq!(AviDemuxer::probe_bytes(&wav), 0);
        assert_eq!(AviDemuxer::probe_bytes(b"RIFF"), 0);
    }

    #[test]
    fn bmp_tag_mapping() {
        assert_eq!(bmp_codec_get_id(0), AV_CODEC_ID_RAWVIDEO);
        assert_eq!(
            bmp_codec_get_id(tg(b'X', b'V', b'I', b'D')),
            AV_CODEC_ID_MPEG4
        );
        assert_eq!(
            bmp_codec_get_id(tg(b'M', b'J', b'P', b'G')),
            AV_CODEC_ID_MJPEG
        );
        assert_eq!(
            bmp_codec_get_id(tg(b'H', b'2', b'6', b'4')),
            AV_CODEC_ID_H264
        );
        assert_eq!(
            bmp_codec_get_id(tg(b'Z', b'Z', b'Z', b'Z')),
            AV_CODEC_ID_NONE
        );
        assert_eq!(bmp_codec_get_tag(AV_CODEC_ID_RAWVIDEO), 0);
        assert_eq!(bmp_codec_get_tag(AV_CODEC_ID_MPEG4).to_le_bytes(), *b"FMP4");
    }

    #[test]
    fn wav_tag_refinement() {
        assert_eq!(ff_wav_codec_get_id(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ff_wav_codec_get_id(0x0001, 8), AV_CODEC_ID_NONE);
        assert_eq!(ff_wav_codec_get_id(0x0001, 24), AV_CODEC_ID_PCM_S24LE);
        assert_eq!(ff_wav_codec_get_id(0x0003, 32), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(ff_wav_codec_get_id(0x0055, 0), AV_CODEC_ID_MP3);
    }

    #[test]
    fn pix_fmt_avi_bps() {
        assert_eq!(
            pix_fmt_for_bps_avi(24),
            rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24
        );
        assert_eq!(
            pix_fmt_for_bps_avi(8),
            rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8
        );
        assert_eq!(
            pix_fmt_for_bps_avi(99),
            rustmpeg_util::pixfmt::AV_PIX_FMT_NONE
        );
    }
}
