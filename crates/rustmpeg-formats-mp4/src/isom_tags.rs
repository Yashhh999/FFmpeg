//! `libavformat/isom_tags.c` (`FFmpeg` release/9.1) literal port: the
//! `QuickTime` / ISO Media video and audio codec tag tables and their
//! accessors.
//!
//! Workspace mappings:
//! * `AVCodecTag` -> [`crate::isom::AVCodecTag`] (`libavformat/avformat.h`).
//! * `MKTAG(a,b,c,d)` -> [`crate::isom::mktag`] with byte literals.
//! * `avformat_get_mov_video_tags()` / `avformat_get_mov_audio_tags()` return
//!   the same tables as slices.
//!
//! Documented limits: none -- the file is pure data plus two accessors.

#![allow(non_upper_case_globals)]
// The upstream table references ~107 AV_CODEC_ID_* constants; the wildcard
// keeps the port a literal copy of the C initializers.
#![allow(clippy::wildcard_imports)]

use rustmpeg_codec_core::codec_id::*;

use crate::isom::{AVCodecTag, mktag};

/// `ff_codec_movvideo_tags`.
pub const ff_codec_movvideo_tags: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'r', b'a', b'w', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'y', b'u', b'v', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'2', b'v', b'u', b'y'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'y', b'u', b'v', b's'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'v', b'3', b'0', b'8'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'v', b'4', b'0', b'8'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'v', b'4', b'1', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'L', b'5', b'5', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'L', b'5', b'6', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'B', b'5', b'6', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'2', b'4', b'B', b'G'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'B', b'G', b'R', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'R', b'G', b'B', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'A', b'B', b'G', b'R'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'b', b'1', b'6', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'b', b'4', b'8', b'r'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'b', b'6', b'4', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'b', b'x', b'b', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'b', b'x', b'r', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'b', b'x', b'y', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'N', b'O', b'1', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'D', b'V', b'O', b'O'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'R', b'4', b'2', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'R', b'4', b'1', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_R10K,
        tag: mktag(b'R', b'1', b'0', b'k'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_R10K,
        tag: mktag(b'R', b'1', b'0', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_R210,
        tag: mktag(b'r', b'2', b'1', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AVUI,
        tag: mktag(b'A', b'V', b'U', b'I'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AVRP,
        tag: mktag(b'A', b'V', b'r', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AVRP,
        tag: mktag(b'S', b'U', b'D', b'S'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_V210,
        tag: mktag(b'v', b'2', b'1', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_V210,
        tag: mktag(b'b', b'x', b'y', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_Y41P,
        tag: mktag(b'Y', b'4', b'1', b'P'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_YUV4,
        tag: mktag(b'y', b'u', b'v', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_TARGA_Y216,
        tag: mktag(b'Y', b'2', b'1', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MJPEG,
        tag: mktag(b'j', b'p', b'e', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MJPEG,
        tag: mktag(b'm', b'j', b'p', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MJPEG,
        tag: mktag(b'A', b'V', b'D', b'J'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MJPEG,
        tag: mktag(b'A', b'V', b'R', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MJPEG,
        tag: mktag(b'd', b'm', b'b', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MJPEGB,
        tag: mktag(b'm', b'j', b'p', b'b'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SVQ1,
        tag: mktag(b'S', b'V', b'Q', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SVQ1,
        tag: mktag(b's', b'v', b'q', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SVQ1,
        tag: mktag(b's', b'v', b'q', b'i'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SVQ3,
        tag: mktag(b'S', b'V', b'Q', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4,
        tag: mktag(b'm', b'p', b'4', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4,
        tag: mktag(b'D', b'I', b'V', b'X'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4,
        tag: mktag(b'X', b'V', b'I', b'D'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4,
        tag: mktag(b'3', b'I', b'V', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H263,
        tag: mktag(b'h', b'2', b'6', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H263,
        tag: mktag(b's', b'2', b'6', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'c', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'c', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'l', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'l', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'p', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'5', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'5', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'A', b'V', b'd', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'A', b'V', b'd', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'q'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVVIDEO,
        tag: mktag(b'd', b'v', b'h', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_VP3,
        tag: mktag(b'V', b'P', b'3', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RPZA,
        tag: mktag(b'r', b'p', b'z', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_CINEPAK,
        tag: mktag(b'c', b'v', b'i', b'd'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_8BPS,
        tag: mktag(b'8', b'B', b'P', b'S'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SMC,
        tag: mktag(b's', b'm', b'c', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QTRLE,
        tag: mktag(b'r', b'l', b'e', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SGIRLE,
        tag: mktag(b'r', b'l', b'e', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MSRLE,
        tag: mktag(b'W', b'R', b'L', b'E'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QDRAW,
        tag: mktag(b'q', b'd', b'r', b'w'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_CDTOONS,
        tag: mktag(b'Q', b'k', b'B', b'k'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'W', b'R', b'A', b'W'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_VVC,
        tag: mktag(b'v', b'v', b'c', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_VVC,
        tag: mktag(b'v', b'v', b'i', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HEVC,
        tag: mktag(b'h', b'e', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HEVC,
        tag: mktag(b'h', b'v', b'c', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HEVC,
        tag: mktag(b'd', b'v', b'h', b'e'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'v', b'c', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'v', b'c', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'v', b'c', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'v', b'c', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'5', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'5', b'q'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'5', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'5', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'5', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'5', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'1', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'1', b'q'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'1', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'1', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'1', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'1', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'A', b'V', b'i', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'i', b'v', b'x'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'r', b'v', b'6', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'x', b'a', b'l', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'a', b'v', b'l', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'd', b'v', b'a', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: mktag(b'd', b'v', b'a', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_EVC,
        tag: mktag(b'e', b'v', b'c', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_VP8,
        tag: mktag(b'v', b'p', b'0', b'8'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_VP9,
        tag: mktag(b'v', b'p', b'0', b'9'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AV1,
        tag: mktag(b'a', b'v', b'0', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AV1,
        tag: mktag(b'd', b'a', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG1VIDEO,
        tag: mktag(b'm', b'1', b'v', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG1VIDEO,
        tag: mktag(b'm', b'1', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG1VIDEO,
        tag: mktag(b'm', b'p', b'e', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG1VIDEO,
        tag: mktag(b'm', b'p', b'1', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'2', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'7'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'8'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'9'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'h', b'd', b'v', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'x', b'5', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'x', b'5', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'x', b'4', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'x', b'4', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'x', b'3', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'x', b'3', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'9'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'b'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'd'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'e'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'5', b'f'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'7'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'8'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'9'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'b'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'd'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'e'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'v', b'f'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'h', b'd'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'x', b'd', b'h', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'A', b'V', b'm', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: mktag(b'm', b'p', b'2', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_JPEG2000,
        tag: mktag(b'm', b'j', b'p', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_TARGA,
        tag: mktag(b't', b'g', b'a', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_TIFF,
        tag: mktag(b't', b'i', b'f', b'f'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_GIF,
        tag: mktag(b'g', b'i', b'f', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PNG,
        tag: mktag(b'p', b'n', b'g', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PNG,
        tag: mktag(b'M', b'N', b'G', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_VC1,
        tag: mktag(b'v', b'c', b'-', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_CAVS,
        tag: mktag(b'a', b'v', b's', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DIRAC,
        tag: mktag(b'd', b'r', b'a', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DNXHD,
        tag: mktag(b'A', b'V', b'd', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DNXHD,
        tag: mktag(b'A', b'V', b'd', b'h'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_H263,
        tag: mktag(b'H', b'2', b'6', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MSMPEG4V3,
        tag: mktag(b'3', b'I', b'V', b'D'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'A', b'V', b'1', b'x'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'A', b'V', b'u', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SGI,
        tag: mktag(b's', b'g', b'i', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DPX,
        tag: mktag(b'd', b'p', b'x', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_EXR,
        tag: mktag(b'e', b'x', b'r', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES,
        tag: mktag(b'a', b'p', b'c', b'h'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES,
        tag: mktag(b'a', b'p', b'c', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES,
        tag: mktag(b'a', b'p', b'c', b's'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES,
        tag: mktag(b'a', b'p', b'c', b'o'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES,
        tag: mktag(b'a', b'p', b'4', b'h'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES,
        tag: mktag(b'a', b'p', b'4', b'x'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES_RAW,
        tag: mktag(b'a', b'p', b'r', b'n'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PRORES_RAW,
        tag: mktag(b'a', b'p', b'r', b'h'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_FLIC,
        tag: mktag(b'f', b'l', b'i', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AIC,
        tag: mktag(b'i', b'c', b'o', b'd'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HAP,
        tag: mktag(b'H', b'a', b'p', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HAP,
        tag: mktag(b'H', b'a', b'p', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HAP,
        tag: mktag(b'H', b'a', b'p', b'Y'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HAP,
        tag: mktag(b'H', b'a', b'p', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_HAP,
        tag: mktag(b'H', b'a', b'p', b'M'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DXV,
        tag: mktag(b'D', b'X', b'D', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DXV,
        tag: mktag(b'D', b'X', b'D', b'I'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'0', b'R', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'0', b'R', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'0', b'R', b'G'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'0', b'Y', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'0', b'Y', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'0', b'Y', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'R', b'G'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'R', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'G', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'Y', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'Y', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'Y', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'8', b'Y', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'2', b'R', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'2', b'R', b'G'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'4', b'R', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MAGICYUV,
        tag: mktag(b'M', b'4', b'R', b'G'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'0'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SHEERVIDEO,
        tag: mktag(b'S', b'h', b'r', b'7'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PIXLET,
        tag: mktag(b'p', b'x', b'l', b't'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NOTCHLC,
        tag: mktag(b'n', b'c', b'l', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_RAWVIDEO,
        tag: mktag(b'B', b'G', b'G', b'R'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MEDIA100,
        tag: mktag(b'6', b'0', b'1', b'N'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MEDIA100,
        tag: mktag(b'6', b'0', b'1', b'P'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MEDIA100,
        tag: mktag(b'd', b't', b'n', b't'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MEDIA100,
        tag: mktag(b'd', b't', b'N', b'T'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MEDIA100,
        tag: mktag(b'd', b't', b'p', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MEDIA100,
        tag: mktag(b'd', b't', b'P', b'A'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_CFHD,
        tag: mktag(b'C', b'F', b'H', b'D'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_LCEVC,
        tag: mktag(b'l', b'v', b'c', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AVS3,
        tag: mktag(b'a', b'v', b's', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_APV,
        tag: mktag(b'a', b'p', b'v', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: 0,
    },
];

/// `ff_codec_movaudio_tags`.
pub const ff_codec_movaudio_tags: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_AAC,
        tag: mktag(b'm', b'p', b'4', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_APPLE_APAC,
        tag: mktag(b'a', b'p', b'a', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AC3,
        tag: mktag(b'a', b'c', b'-', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AC3,
        tag: mktag(b's', b'a', b'c', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AC4,
        tag: mktag(b'a', b'c', b'-', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_ADPCM_IMA_QT,
        tag: mktag(b'i', b'm', b'a', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_ALAC,
        tag: mktag(b'a', b'l', b'a', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AMR_NB,
        tag: mktag(b's', b'a', b'm', b'r'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_AMR_WB,
        tag: mktag(b's', b'a', b'w', b'b'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DTS,
        tag: mktag(b'd', b't', b's', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DTS,
        tag: mktag(b'd', b't', b's', b'h'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DTS,
        tag: mktag(b'd', b't', b's', b'l'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DTS,
        tag: mktag(b'd', b't', b's', b'e'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DTS,
        tag: mktag(b'D', b'T', b'S', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_EAC3,
        tag: mktag(b'e', b'c', b'-', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVAUDIO,
        tag: mktag(b'v', b'd', b'v', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_DVAUDIO,
        tag: mktag(b'd', b'v', b'c', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_GSM,
        tag: mktag(b'a', b'g', b's', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_ILBC,
        tag: mktag(b'i', b'l', b'b', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MACE3,
        tag: mktag(b'M', b'A', b'C', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MACE6,
        tag: mktag(b'M', b'A', b'C', b'6'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MP1,
        tag: mktag(b'.', b'm', b'p', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MP2,
        tag: mktag(b'.', b'm', b'p', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MP3,
        tag: mktag(b'.', b'm', b'p', b'3'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MP3,
        tag: mktag(b'm', b'p', b'3', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MP3,
        tag: 0x6D73_0055,
    },
    AVCodecTag {
        id: AV_CODEC_ID_NELLYMOSER,
        tag: mktag(b'n', b'm', b'o', b's'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NELLYMOSER,
        tag: mktag(b'N', b'E', b'L', b'L'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_ALAW,
        tag: mktag(b'a', b'l', b'a', b'w'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_F32BE,
        tag: mktag(b'f', b'l', b'3', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_F32LE,
        tag: mktag(b'f', b'l', b'3', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_F64BE,
        tag: mktag(b'f', b'l', b'6', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_F64LE,
        tag: mktag(b'f', b'l', b'6', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_MULAW,
        tag: mktag(b'u', b'l', b'a', b'w'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S16BE,
        tag: mktag(b't', b'w', b'o', b's'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S16LE,
        tag: mktag(b's', b'o', b'w', b't'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S16BE,
        tag: mktag(b'l', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S16LE,
        tag: mktag(b'l', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S24BE,
        tag: mktag(b'i', b'n', b'2', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S24LE,
        tag: mktag(b'i', b'n', b'2', b'4'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S24LE,
        tag: mktag(b'4', b'2', b'n', b'i'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S32BE,
        tag: mktag(b'i', b'n', b'3', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S32LE,
        tag: mktag(b'i', b'n', b'3', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S32LE,
        tag: mktag(b'2', b'3', b'n', b'i'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S8,
        tag: mktag(b's', b'o', b'w', b't'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_U8,
        tag: mktag(b'r', b'a', b'w', b' '),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_U8,
        tag: mktag(b'N', b'O', b'N', b'E'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QCELP,
        tag: mktag(b'Q', b'c', b'l', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QCELP,
        tag: mktag(b'Q', b'c', b'l', b'q'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QCELP,
        tag: mktag(b's', b'q', b'c', b'p'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QDM2,
        tag: mktag(b'Q', b'D', b'M', b'2'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_QDMC,
        tag: mktag(b'Q', b'D', b'M', b'C'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SPEEX,
        tag: mktag(b's', b'p', b'e', b'x'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SPEEX,
        tag: mktag(b'S', b'P', b'X', b'N'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_EVRC,
        tag: mktag(b's', b'e', b'v', b'c'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_SMV,
        tag: mktag(b's', b's', b'm', b'v'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_FLAC,
        tag: mktag(b'f', b'L', b'a', b'C'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_TRUEHD,
        tag: mktag(b'm', b'l', b'p', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_OPUS,
        tag: mktag(b'O', b'p', b'u', b's'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEGH_3D_AUDIO,
        tag: mktag(b'm', b'h', b'm', b'1'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: 0,
    },
];

/// `avformat_get_mov_video_tags()`.
#[must_use]
pub fn avformat_get_mov_video_tags() -> &'static [AVCodecTag] {
    ff_codec_movvideo_tags
}

/// `avformat_get_mov_audio_tags()`.
#[must_use]
pub fn avformat_get_mov_audio_tags() -> &'static [AVCodecTag] {
    ff_codec_movaudio_tags
}
