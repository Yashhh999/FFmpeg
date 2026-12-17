//! RIFF helpers needed by ASF - literal ports of the ASF-relevant paths of
//! `libavformat/riffdec.c`, `riffenc.c`, `riff.c` and `libavcodec/utils.c`
//! (FFmpeg release/9.1): WAVEFORMATEX parsing/writing, BITMAPINFOHEADER
//! writing, codec-tag tables and audio frame-duration math.
//!
//! The tag tables are the upstream tables (WAV: complete; BMP: the subset of
//! codecs this workspace knows, in upstream order).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_util::av_gcd;

use crate::asf::MemWriter;
use crate::reader::AsfReader;

/// `mktag` over four bytes (upstream `MKTAG` for a tag table).
#[must_use]
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `AVCodecTag { id, tag }`.
pub type CodecTag = (i32, u32);

/// `AV_INPUT_BUFFER_PADDING_SIZE`.
pub const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `AVPALETTE_SIZE`.
pub const AVPALETTE_SIZE: usize = 1024;

/// `AV_PIX_FMT_*` values referenced by `ff_put_bmp_header`.
pub mod pix_fmt {
    pub const NONE: i32 = -1;
    pub const MONOWHITE: i32 = 9;
    pub const MONOBLACK: i32 = 10;
    pub const PAL8: i32 = 11;
}

/// `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX`.
pub const FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX: i32 = 0x0001;
/// `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK`.
pub const FF_PUT_WAV_HEADER_SKIP_CHANNELMASK: i32 = 0x0002;

/// `ff_codec_bmp_tags` subset (riff.c), upstream order preserved.
pub const BMP_TAGS: &[CodecTag] = &[
    (AV_CODEC_ID_H264, mktag(b'H', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'h', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'X', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'x', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'c', b'1')),
    (AV_CODEC_ID_H264, mktag(b'D', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, mktag(b'S', b'M', b'V', b'2')),
    (AV_CODEC_ID_H264, mktag(b'V', b'S', b'S', b'H')),
    (AV_CODEC_ID_H264, mktag(b'Q', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'V', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'G', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, mktag(b'U', b'M', b'S', b'V')),
    (AV_CODEC_ID_H264, mktag(b't', b's', b'h', b'd')),
    (AV_CODEC_ID_H264, mktag(b'I', b'N', b'M', b'C')),
    (AV_CODEC_ID_H263, mktag(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'X', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'T', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'L', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'V', b'X', b'1', b'K')),
    (AV_CODEC_ID_H263, mktag(b'Z', b'y', b'G', b'o')),
    (AV_CODEC_ID_H263, mktag(b'M', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'l', b's', b'v', b'm')),
    (AV_CODEC_ID_H263P, mktag(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263I, mktag(b'I', b'2', b'6', b'3')),
    (AV_CODEC_ID_H261, mktag(b'H', b'2', b'6', b'1')),
    (AV_CODEC_ID_H263, mktag(b'U', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'V', b'S', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'F', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'V', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'X', b'5', b'0')),
    (AV_CODEC_ID_MPEG4, mktag(b'X', b'V', b'I', b'D')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'P', b'4', b'S')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'4', b'S', b'2')),
    (AV_CODEC_ID_MPEG4, mktag(4, 0, 0, 0)),
    (AV_CODEC_ID_MPEG4, mktag(b'Z', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'V', b'1')),
    (AV_CODEC_ID_MPEG4, mktag(b'B', b'L', b'Z', b'0')),
    (AV_CODEC_ID_MPEG4, mktag(b'm', b'p', b'4', b'v')),
    (AV_CODEC_ID_MPEG4, mktag(b'U', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'W', b'V', b'1', b'F')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'E', b'D', b'G')),
    (AV_CODEC_ID_MPEG4, mktag(b'R', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'3', b'I', b'V', b'2')),
    (AV_CODEC_ID_MPEG4, mktag(b'W', b'A', b'W', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'F', b'F', b'D', b'S')),
    (AV_CODEC_ID_MPEG4, mktag(b'F', b'V', b'F', b'W')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'C', b'O', b'D')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'V', b'X', b'M')),
    (AV_CODEC_ID_MPEG4, mktag(b'P', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'X', b'G', b'M')),
    (AV_CODEC_ID_MPEG4, mktag(b'V', b'I', b'D', b'M')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'4', b'T', b'3')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'E', b'O', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'2', b'6', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'H', b'D', b'X', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'M', b'K', b'2')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'Y', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'G', b'I')),
    (AV_CODEC_ID_MPEG4, mktag(b'E', b'P', b'H', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'E', b'M', b'4', b'A')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'4', b'C', b'C')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'N', b'4', b'0')),
    (AV_CODEC_ID_MPEG4, mktag(b'V', b'S', b'P', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'U', b'L', b'D', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'E', b'O', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'I', b'P', b'P')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'X', b'V', b'I', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'r', b'e', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'Q', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'P', b'L', b'V', b'1')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'L', b'V', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'N', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'T', b'M', b'4')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'M', b'P', b'4', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'M', b'P', b'G', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'5')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'6')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'4')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'V', b'X', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'A', b'P', b'4', b'1')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'C', b'O', b'L', b'1')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'C', b'O', b'L', b'0')),
    (AV_CODEC_ID_MSMPEG4V2, mktag(b'M', b'P', b'4', b'2')),
    (AV_CODEC_ID_MSMPEG4V2, mktag(b'D', b'I', b'V', b'2')),
    (AV_CODEC_ID_MSMPEG4V1, mktag(b'M', b'P', b'G', b'4')),
    (AV_CODEC_ID_MSMPEG4V1, mktag(b'M', b'P', b'4', b'1')),
    (AV_CODEC_ID_WMV1, mktag(b'W', b'M', b'V', b'1')),
    (AV_CODEC_ID_WMV2, mktag(b'W', b'M', b'V', b'2')),
    (AV_CODEC_ID_WMV2, mktag(b'G', b'X', b'V', b'E')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b's', b'd')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'd')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'1')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b's', b'l')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'5', b'0')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'c', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'C', b'D', b'V', b'H')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'C', b'D', b'V', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'c', b' ')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'c', b's')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'i', b's')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'p', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'S', b'L', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'S', b'L', b'D', b'V')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'A', b'V', b'd', b'1')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'm', b'p', b'g', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'p', b'g', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'P', b'E', b'G')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'P', b'I', b'M', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'P', b'I', b'M', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'V', b'C', b'R', b'2')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(1, 0, 0, 16)),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(2, 0, 0, 16)),
    (AV_CODEC_ID_MPEG4, mktag(4, 0, 0, 16)),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'D', b'V', b'R', b' ')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'M', b'E', b'S')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'L', b'M', b'P', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b's', b'l', b'i', b'f')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'E', b'M', b'2', b'V')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'3')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'4')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'5')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'p', b'g', b'v')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'B', b'W', b'1', b'0')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'X', b'M', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'S', b'C', b'2')),
    (AV_CODEC_ID_MJPEG, mktag(b'L', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'd', b'm', b'b', b'1')),
    (AV_CODEC_ID_MJPEG, mktag(b'm', b'j', b'p', b'a')),
    (AV_CODEC_ID_MJPEG, mktag(b'J', b'R', b'2', b'4')),
    (AV_CODEC_ID_MJPEG, mktag(b'J', b'P', b'G', b'L')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'J', b'L', b'S')),
    (AV_CODEC_ID_MJPEG, mktag(b'j', b'p', b'e', b'g')),
    (AV_CODEC_ID_MJPEG, mktag(b'I', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'C', b'D', b'V')),
    (AV_CODEC_ID_MJPEG, mktag(b'Q', b'I', b'V', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'S', b'L', b'M', b'J')),
    (AV_CODEC_ID_MJPEG, mktag(b'C', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'I', b'J', b'L', b'V')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'V', b'J', b'P')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'V', b'I', b'1')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'V', b'I', b'2')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'T', b'S', b'J')),
    (AV_CODEC_ID_MJPEG, mktag(b'Z', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'M', b'J', b'P')),
    (AV_CODEC_ID_HUFFYUV, mktag(b'H', b'F', b'Y', b'U')),
    (AV_CODEC_ID_RAWVIDEO, mktag(0, 0, 0, 0)),
    (AV_CODEC_ID_RAWVIDEO, mktag(3, 0, 0, 0)),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'Y', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'2', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'2', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'V', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'N', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'u', b'y', b'v', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'2', b'V', b'u', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'2', b'v', b'u', b'y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'u', b'v', b's')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'P', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'V', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'V', b'Y', b'U', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'8', b'0', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'8', b' ', b' ')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'H', b'D', b'Y', b'C')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'U', b'9')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'V', b'D', b'T', b'Z')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'N', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'N', b'V', b'2', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'2', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'V', b'9')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'a', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'Y', b'U')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'Y', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'1', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'4', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'4', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'4', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'4', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'V', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'0', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'G', b'B', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'1', b'5')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'3', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'G', b'B', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'V', b'3', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'G', b'R', b'E', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'F', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'F', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'F', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'F', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'3', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'4', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'4', b'0', b'8')),
    (AV_CODEC_ID_INDEO3, mktag(b'I', b'V', b'3', b'1')),
    (AV_CODEC_ID_INDEO3, mktag(b'I', b'V', b'3', b'2')),
    (AV_CODEC_ID_INDEO5, mktag(b'I', b'V', b'5', b'0')),
    (AV_CODEC_ID_VP3, mktag(b'V', b'P', b'3', b'1')),
    (AV_CODEC_ID_VP3, mktag(b'V', b'P', b'3', b'0')),
    (AV_CODEC_ID_VP5, mktag(b'V', b'P', b'5', b'0')),
    (AV_CODEC_ID_VP6, mktag(b'V', b'P', b'6', b'0')),
    (AV_CODEC_ID_VP6, mktag(b'V', b'P', b'6', b'1')),
    (AV_CODEC_ID_VP6, mktag(b'V', b'P', b'6', b'2')),
    (AV_CODEC_ID_VP6F, mktag(b'V', b'P', b'6', b'F')),
    (AV_CODEC_ID_VP6F, mktag(b'F', b'L', b'V', b'4')),
    (AV_CODEC_ID_VP8, mktag(b'V', b'P', b'8', b'0')),
    (AV_CODEC_ID_VP9, mktag(b'V', b'P', b'9', b'0')),
    (AV_CODEC_ID_ASV1, mktag(b'A', b'S', b'V', b'1')),
    (AV_CODEC_ID_ASV2, mktag(b'A', b'S', b'V', b'2')),
    (AV_CODEC_ID_VCR1, mktag(b'V', b'C', b'R', b'1')),
    (AV_CODEC_ID_FFV1, mktag(b'F', b'F', b'V', b'1')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'M', b'S', b'V', b'C')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'm', b's', b'v', b'c')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'C', b'R', b'A', b'M')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'c', b'r', b'a', b'm')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'W', b'H', b'A', b'M')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'w', b'h', b'a', b'm')),
    (AV_CODEC_ID_CINEPAK, mktag(b'c', b'v', b'i', b'd')),
    (AV_CODEC_ID_FLV1, mktag(b'F', b'L', b'V', b'1')),
    (AV_CODEC_ID_FLV1, mktag(b'S', b'2', b'6', b'3')),
    (AV_CODEC_ID_FLASHSV, mktag(b'F', b'S', b'V', b'1')),
    (AV_CODEC_ID_SVQ1, mktag(b's', b'v', b'q', b'1')),
    (AV_CODEC_ID_TSCC, mktag(b't', b's', b'c', b'c')),
    (AV_CODEC_ID_QPEG, mktag(b'Q', b'P', b'E', b'G')),
    (AV_CODEC_ID_QPEG, mktag(b'Q', b'1', b'.', b'0')),
    (AV_CODEC_ID_QPEG, mktag(b'Q', b'1', b'.', b'1')),
    (AV_CODEC_ID_WMV3, mktag(b'W', b'M', b'V', b'3')),
    (AV_CODEC_ID_WMV3IMAGE, mktag(b'W', b'M', b'V', b'P')),
    (AV_CODEC_ID_VC1, mktag(b'W', b'V', b'C', b'1')),
    (AV_CODEC_ID_VC1, mktag(b'W', b'M', b'V', b'A')),
    (AV_CODEC_ID_VC1IMAGE, mktag(b'W', b'V', b'P', b'2')),
    (AV_CODEC_ID_THEORA, mktag(b't', b'h', b'e', b'o')),
    (AV_CODEC_ID_CSCD, mktag(b'C', b'S', b'C', b'D')),
    (AV_CODEC_ID_ZMBV, mktag(b'Z', b'M', b'B', b'V')),
    (AV_CODEC_ID_KMVC, mktag(b'K', b'M', b'V', b'C')),
    (AV_CODEC_ID_VMNC, mktag(b'V', b'M', b'n', b'c')),
    (AV_CODEC_ID_CLJR, mktag(b'C', b'L', b'J', b'R')),
    (AV_CODEC_ID_SVQ3, mktag(b'S', b'V', b'Q', b'3')),
    (AV_CODEC_ID_AV1, mktag(b'A', b'V', b'0', b'1')),
];

/// `ff_codec_bmp_tags_unofficial`.
pub const BMP_TAGS_UNOFFICIAL: &[CodecTag] = &[
    (AV_CODEC_ID_HEVC, mktag(b'H', b'E', b'V', b'C')),
    (AV_CODEC_ID_HEVC, mktag(b'H', b'2', b'6', b'5')),
];

/// `ff_codec_wav_tags` (riff.c) - complete, upstream order.
pub const WAV_TAGS: &[CodecTag] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    /* must come after s16le in this list */
    (AV_CODEC_ID_PCM_U8, 0x0001),
    (AV_CODEC_ID_PCM_S24LE, 0x0001),
    (AV_CODEC_ID_PCM_S32LE, 0x0001),
    (AV_CODEC_ID_PCM_S64LE, 0x0001),
    (AV_CODEC_ID_ADPCM_MS, 0x0002),
    (AV_CODEC_ID_PCM_F32LE, 0x0003),
    /* must come after f32le in this list */
    (AV_CODEC_ID_PCM_F64LE, 0x0003),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_WMAVOICE, 0x000A),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    /* must come after adpcm_ima_wav in this list */
    (AV_CODEC_ID_ADPCM_ZORK, 0x0011),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0017),
    (AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (AV_CODEC_ID_TRUESPEECH, 0x0022),
    (AV_CODEC_ID_GSM_MS, 0x0031),
    (AV_CODEC_ID_GSM_MS, 0x0032), /* msn audio */
    (AV_CODEC_ID_AMR_NB, 0x0038), /* rogue format number */
    (AV_CODEC_ID_G723_1, 0x0042),
    (AV_CODEC_ID_ADPCM_G726, 0x0045),
    (AV_CODEC_ID_ADPCM_G726, 0x0014), /* g723 Antex */
    (AV_CODEC_ID_ADPCM_G726, 0x0040), /* g721 Antex */
    (AV_CODEC_ID_G728, 0x0041),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_AMR_NB, 0x0057),
    (AV_CODEC_ID_AMR_WB, 0x0058),
    /* rogue format number */
    (AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    /* rogue format number */
    (AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_ADPCM_G726, 0x0064),
    (AV_CODEC_ID_ADPCM_IMA_XBOX, 0x0069),
    (AV_CODEC_ID_METASOUND, 0x0075),
    (AV_CODEC_ID_G729, 0x0083),
    (AV_CODEC_ID_AAC, 0x00ff),
    (AV_CODEC_ID_ADPCM_RHETOREX, 0x0100),
    (AV_CODEC_ID_G723_1, 0x0111),
    (AV_CODEC_ID_ADPCM_SANYO, 0x0125),
    (AV_CODEC_ID_SIPR, 0x0130),
    (AV_CODEC_ID_ACELP_KELVIN, 0x0135),
    (AV_CODEC_ID_WMAV1, 0x0160),
    (AV_CODEC_ID_WMAV2, 0x0161),
    (AV_CODEC_ID_WMAPRO, 0x0162),
    (AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (AV_CODEC_ID_XMA1, 0x0165),
    (AV_CODEC_ID_XMA2, 0x0166),
    (AV_CODEC_ID_FTR, 0x0180),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_DVAUDIO, 0x0215),
    (AV_CODEC_ID_DVAUDIO, 0x0216),
    (AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_MSNSIREN, 0x028E),
    (AV_CODEC_ID_ADPCM_G722, 0x028F),
    (AV_CODEC_ID_MISC4, 0x0350),
    (AV_CODEC_ID_ADPCM_IMA_CITRIX, 0x0400),
    (AV_CODEC_ID_IMC, 0x0401),
    (AV_CODEC_ID_IAC, 0x0402),
    (AV_CODEC_ID_ON2AVC, 0x0500),
    (AV_CODEC_ID_ON2AVC, 0x0501),
    (AV_CODEC_ID_GSM_MS, 0x1500),
    (AV_CODEC_ID_TRUESPEECH, 0x1501),
    /* ADTS AAC */
    (AV_CODEC_ID_AAC, 0x1600),
    (AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (AV_CODEC_ID_AC3, 0x2000),
    /* There is no Microsoft Format Tag for E-AC3, the GUID has to be used */
    (AV_CODEC_ID_EAC3, 0x2000),
    (AV_CODEC_ID_DTS, 0x2001),
    (AV_CODEC_ID_SONIC, 0x2048),
    (AV_CODEC_ID_SONIC_LS, 0x2048),
    (AV_CODEC_ID_G729, 0x2222),
    (AV_CODEC_ID_PCM_MULAW, 0x6c75),
    (AV_CODEC_ID_AAC, 0x706d),
    (AV_CODEC_ID_AAC, 0x4143),
    (AV_CODEC_ID_FTR, 0x4180),
    (AV_CODEC_ID_XAN_DPCM, 0x594a),
    (AV_CODEC_ID_G729, 0x729A),
    (AV_CODEC_ID_FTR, 0x8180),
    (AV_CODEC_ID_G723_1, 0xA100), /* Comverse Infosys Ltd. G723 1 */
    (AV_CODEC_ID_AAC, 0xA106),
    (AV_CODEC_ID_SPEEX, 0xA109),
    (AV_CODEC_ID_G728, 0xCD02),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    /* DFPWM does not have an assigned format tag; it uses a GUID in WAVEFORMATEX instead */
    (AV_CODEC_ID_DFPWM, 0xFFFE),
    (AV_CODEC_ID_ADPCM_SWF, (('S' as u32) << 8) + ('F' as u32)),
    /* HACK/FIXME: Does Vorbis in WAV/AVI have an (in)official ID? */
    (AV_CODEC_ID_VORBIS, (('V' as u32) << 8) + ('o' as u32)),
];

/// `ff_codec_wav_guids` (riff.c): WAVEFORMATEXTENSIBLE subformat GUIDs.
pub const WAV_GUIDS: &[(i32, [u8; 16])] = &[
    (
        AV_CODEC_ID_AC3,
        [
            0x2C, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ],
    ),
    (
        AV_CODEC_ID_ATRAC3P,
        [
            0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44, 0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4,
            0xCE, 0x62,
        ],
    ),
    (
        AV_CODEC_ID_ATRAC9,
        [
            0xD2, 0x42, 0xE1, 0x47, 0xBA, 0x36, 0x8D, 0x4D, 0x88, 0xFC, 0x61, 0x65, 0x4F, 0x8C,
            0x83, 0x6C,
        ],
    ),
    (
        AV_CODEC_ID_EAC3,
        [
            0xAF, 0x87, 0xFB, 0xA7, 0x02, 0x2D, 0xFB, 0x42, 0xA4, 0xD4, 0x05, 0xCD, 0x93, 0x84,
            0x3B, 0xDD,
        ],
    ),
    (
        AV_CODEC_ID_MP2,
        [
            0x2B, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ],
    ),
    (
        AV_CODEC_ID_ADPCM_AGM,
        [
            0x82, 0xEC, 0x1F, 0x6A, 0xCA, 0xDB, 0x19, 0x45, 0xBD, 0xE7, 0x56, 0xD3, 0xB3, 0xEF,
            0x98, 0x1D,
        ],
    ),
    (
        AV_CODEC_ID_DFPWM,
        [
            0x3A, 0xC1, 0xFA, 0x38, 0x81, 0x1D, 0x43, 0x61, 0xA4, 0x0D, 0xCE, 0x53, 0xCA, 0x60,
            0x7C, 0xD1,
        ],
    ),
];

/// `ff_toupper4`.
#[must_use]
pub fn toupper4(x: u32) -> u32 {
    let b = x.to_le_bytes();
    u32::from_le_bytes([
        b[0].to_ascii_uppercase(),
        b[1].to_ascii_uppercase(),
        b[2].to_ascii_uppercase(),
        b[3].to_ascii_uppercase(),
    ])
}

/// `ff_codec_get_tag`.
#[must_use]
pub fn codec_get_tag(tags: &[CodecTag], id: i32) -> u32 {
    for &(tid, tag) in tags {
        if tid == id {
            return tag;
        }
    }
    0
}

/// `ff_codec_get_id`: exact match first, then case-insensitive fourcc.
#[must_use]
pub fn codec_get_id(tags: &[CodecTag], tag: u32) -> i32 {
    for &(id, t) in tags {
        if tag == t {
            return id;
        }
    }
    for &(id, t) in tags {
        if toupper4(tag) == toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_guid_get_id`.
#[must_use]
pub fn codec_guid_get_id(guids: &[(i32, [u8; 16])], guid: [u8; 16]) -> i32 {
    for &(id, g) in guids {
        if g == guid {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_get_pcm_codec_id` (libavformat/utils.c).
#[must_use]
pub fn get_pcm_codec_id(bps_in: i32, flt: i32, be: i32, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt != 0 {
        return match bps_in {
            32 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be != 0 {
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
        match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    } else {
        match bps {
            1 => AV_CODEC_ID_PCM_U8,
            2 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_U16BE
                } else {
                    AV_CODEC_ID_PCM_U16LE
                }
            }
            3 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_U24BE
                } else {
                    AV_CODEC_ID_PCM_U24LE
                }
            }
            4 => {
                if be != 0 {
                    AV_CODEC_ID_PCM_U32BE
                } else {
                    AV_CODEC_ID_PCM_U32LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    }
}

/// `ff_wav_codec_get_id`.
#[must_use]
pub fn wav_codec_get_id(tag: u32, bps: i32) -> i32 {
    let mut id = codec_get_id(WAV_TAGS, tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        id = get_pcm_codec_id(bps, 0, 0, !1);
    } else if id == AV_CODEC_ID_PCM_F32LE {
        id = get_pcm_codec_id(bps, 1, 0, 0);
    }
    if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        id = AV_CODEC_ID_ADPCM_ZORK;
    }
    id
}

/// `av_get_exact_bits_per_sample` (libavcodec/utils.c), subset.
#[must_use]
pub fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_ADPCM_IMA_WAV
        | AV_CODEC_ID_ADPCM_MS
        | AV_CODEC_ID_ADPCM_IMA_OKI
        | AV_CODEC_ID_ADPCM_YAMAHA
        | AV_CODEC_ID_ADPCM_CT => 4,
        AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_U24LE => 24,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_U32LE | AV_CODEC_ID_PCM_F32LE => 32,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample`.
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_ADPCM_IMA_WAV | AV_CODEC_ID_ADPCM_MS => 4,
        _ => av_get_exact_bits_per_sample(codec_id),
    }
}

/// `get_audio_frame_duration` (libavcodec/utils.c), the subset of codecs
/// used by ASF streams.
#[must_use]
pub fn get_audio_frame_duration(
    id: i32,
    sr: i32,
    ch: i32,
    ba: i32,
    tag: u32,
    bits_per_coded_sample: i32,
    bitrate: i64,
    extradata: Option<&[u8]>,
    frame_size: i32,
    frame_bytes: i32,
) -> i32 {
    let bps_exact = av_get_exact_bits_per_sample(id);
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };

    /* codecs with an exact constant bits per sample */
    if bps_exact > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps_exact < 32768 {
        return (i64::from(frame_bytes) * 8 / (i64::from(bps_exact) * i64::from(ch))) as i32;
    }
    let bps = bits_per_coded_sample;

    /* codecs with a fixed packet duration */
    match id {
        AV_CODEC_ID_GSM_MS => return 320,
        AV_CODEC_ID_MP2 => return 1152,
        AV_CODEC_ID_AC3 => return 1536,
        AV_CODEC_ID_ATRAC3 => {
            if framecount > i32::MAX / 1024 {
                return 0;
            }
            return 1024 * framecount;
        }
        _ => {}
    }

    if sr > 0 && id == AV_CODEC_ID_MP3 {
        return if sr <= 24000 { 576 } else { 1152 };
    }

    if frame_bytes > 0 {
        if let Some(_ed) = extradata {
            if id == AV_CODEC_ID_ADPCM_THP {
                return (i64::from(frame_bytes) * 14 / (8 * i64::from(ch))) as i32;
            }
        }
        if ch > 0 && ch < i32::MAX / 16 {
            match id {
                AV_CODEC_ID_IAC | AV_CODEC_ID_IMC => {
                    return 4 * frame_bytes / ch;
                }
                AV_CODEC_ID_XAN_DPCM => {
                    return (frame_bytes - 2 * ch) / ch;
                }
                _ => {}
            }
            let _ = tag;
            if ba > 0 {
                let blocks = frame_bytes / ba;
                let tmp: i64 = match id {
                    AV_CODEC_ID_ADPCM_IMA_WAV => {
                        if bps < 2 || bps > 5 {
                            return 0;
                        }
                        i64::from(blocks)
                            * (1 + i64::from(ba - 4 * ch) / (i64::from(bps) * i64::from(ch)) * 8)
                    }
                    AV_CODEC_ID_ADPCM_MS => {
                        i64::from(blocks) * (2 + i64::from(ba - 7 * ch) * 2 / i64::from(ch))
                    }
                    _ => 0,
                };
                if tmp != 0 {
                    if tmp != i64::from(tmp as i32) {
                        return 0;
                    }
                    return tmp as i32;
                }
            }
        }
    }

    /* Fall back on using frame_size */
    if frame_size > 1 && frame_bytes != 0 {
        return frame_size;
    }

    // For WMA we currently have no other means to calculate duration thus we
    // do it here by assuming CBR, which is true for all known cases.
    if bitrate > 0
        && frame_bytes > 0
        && sr > 0
        && ba > 1
        && (id == AV_CODEC_ID_WMAV1 || id == AV_CODEC_ID_WMAV2)
    {
        return (i64::from(frame_bytes) * 8 * i64::from(sr) / bitrate) as i32;
    }

    0
}

/// `av_get_audio_frame_duration2`.
#[must_use]
pub fn av_get_audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let duration = get_audio_frame_duration(
        par.codec_id,
        par.sample_rate,
        par.ch_layout.nb_channels,
        par.block_align,
        par.codec_tag,
        par.bits_per_coded_sample,
        par.bit_rate,
        Some(&par.extradata),
        par.frame_size,
        frame_bytes,
    );
    duration.max(0)
}

/// `ff_codec_get_id` for the BMP tag table (asf's video path).
#[must_use]
pub fn bmp_codec_get_id(tag: u32) -> i32 {
    let id = codec_get_id(BMP_TAGS, tag);
    if id == AV_CODEC_ID_NONE {
        codec_get_id(BMP_TAGS_UNOFFICIAL, tag)
    } else {
        id
    }
}

/// `av_channel_layout_from_mask` view: our `ChannelLayout` keeps the mask.
fn ch_layout_from_mask(mask: u64) -> ChannelLayout {
    ChannelLayout::from_mask(mask)
}

/// `AV_CHANNEL_LAYOUT_MONO` / `AV_CHANNEL_LAYOUT_STEREO` masks.
const AV_CH_LAYOUT_MONO: u64 = 0x4;
const AV_CH_LAYOUT_STEREO: u64 = 0x3;

/// `av_channel_layout_compare` approximation on the mask+count view.
fn ch_layout_compare(a: &ChannelLayout, b: &ChannelLayout) -> bool {
    a.mask != b.mask || a.nb_channels != b.nb_channels
}

/// `ff_get_wav_header` (riffdec.c) for the ASF audio stream-properties path.
pub fn get_wav_header(
    r: &mut AsfReader,
    par: &mut AVCodecParameters,
    size: i32,
    big_endian: bool,
) -> Result<(), i32> {
    use rustmpeg_util::AVERROR_INVALIDDATA;

    if size < 14 {
        return Err(AVERROR_INVALIDDATA);
    }
    par.ch_layout = ChannelLayout::default();
    par.codec_type = AVMEDIA_TYPE_AUDIO;
    let mut channels: i32 = 0;
    let mut bitrate: u64 = 0;
    let id: i32;
    if !big_endian {
        id = i32::from(r.rl16());
        if id != 0x0165 {
            channels = i32::from(r.rl16());
            par.sample_rate = r.rl32() as i32;
            bitrate = u64::from(r.rl32()) * 8;
            par.block_align = i32::from(r.rl16());
        }
    } else {
        id = i32::from(r.rl16().swap_bytes());
        channels = i32::from(r.rl16().swap_bytes());
        par.sample_rate = r.rl32().swap_bytes() as i32;
        bitrate = u64::from(r.rl32().swap_bytes()) * 8;
        par.block_align = i32::from(r.rl16().swap_bytes());
    }
    let mut size = size;
    if size == 14 {
        par.bits_per_coded_sample = 8;
    } else if !big_endian {
        par.bits_per_coded_sample = i32::from(r.rl16());
    } else {
        par.bits_per_coded_sample = i32::from(r.rl16().swap_bytes());
    }
    if id == 0xFFFE {
        par.codec_tag = 0;
    } else {
        par.codec_tag = id as u32;
        par.codec_id = wav_codec_get_id(id as u32, par.bits_per_coded_sample);
    }
    if size >= 18 && id != 0x0165 {
        /* WAVEFORMATEX */
        let mut cb_size = i32::from(r.rl16());
        if big_endian {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        size -= 18;
        cb_size = cb_size.min(size);
        if cb_size >= 22 && id == 0xfffe {
            /* WAVEFORMATEXTENSIBLE */
            let bps = i32::from(r.rl16());
            if bps != 0 {
                par.bits_per_coded_sample = bps;
            }
            let mask = u64::from(r.rl32());
            par.ch_layout = ch_layout_from_mask(mask);
            let mut subformat = [0u8; 16];
            subformat.copy_from_slice(&r.guid_or_zero());
            const MEDIASUBTYPE_BASE: [u8; 12] = [
                0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
            ];
            const AMBISONIC_BASE: [u8; 12] = [
                0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
            ];
            const BROKEN_BASE: [u8; 12] = [
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA,
            ];
            if subformat[4..] == AMBISONIC_BASE
                || subformat[4..] == BROKEN_BASE
                || subformat[4..] == MEDIASUBTYPE_BASE
            {
                par.codec_tag =
                    u32::from_le_bytes([subformat[0], subformat[1], subformat[2], subformat[3]]);
                par.codec_id = wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
            } else {
                par.codec_id = codec_guid_get_id(WAV_GUIDS, subformat);
            }
            cb_size -= 22;
            size -= 22;
        } else if cb_size >= 12 && id == 0x1610 {
            /* HEAACWAVEFORMAT */
            let payload_type = i32::from(r.rl16());
            if payload_type == 3 {
                par.codec_id = AV_CODEC_ID_AAC_LATM;
            }
            r.rl16(); // wAudioProfileLevelIndication
            let struct_type = i32::from(r.rl16());
            if struct_type != 0 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            r.rl16(); // wReserved1
            r.rl32(); // dwReserved2
            cb_size -= 12;
            size -= 12;
        }
        if cb_size > 0 {
            par.extradata = vec![0u8; cb_size as usize];
            let ret = r.read_size(&mut par.extradata);
            if ret < 0 {
                par.extradata.clear();
                return Err(ret);
            }
            size -= cb_size;
        }
        /* It is possible for the chunk to contain garbage at the end */
        if size > 0 {
            r.skip(i64::from(size));
        }
    } else if id == 0x0165 && size >= 32 {
        size -= 4;
        par.extradata = vec![0u8; size as usize];
        let ret = r.read_size(&mut par.extradata);
        if ret < 0 {
            par.extradata.clear();
            return Err(ret);
        }
        let mut nb_streams = 0i32;
        if par.extradata.len() >= 6 {
            nb_streams = i32::from(u16::from_le_bytes([par.extradata[4], par.extradata[5]]));
            par.sample_rate = i32::from_le_bytes([
                par.extradata[12],
                par.extradata[13],
                par.extradata[14],
                par.extradata[15],
            ]);
        }
        channels = 0;
        bitrate = 0;
        if size < 8 + nb_streams * 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..nb_streams as usize {
            let idx = 8 + i * 20 + 17;
            if idx < par.extradata.len() {
                channels += i32::from(par.extradata[idx]);
            }
        }
    }
    par.bit_rate = bitrate as i64;

    if par.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if par.codec_id == AV_CODEC_ID_AAC_LATM {
        /* Channels and sample_rate values are those prior to applying SBR
         * and/or PS. */
        channels = 0;
        par.sample_rate = 0;
    }
    /* override bits_per_coded_sample for G.726 */
    if par.codec_id == AV_CODEC_ID_ADPCM_G726 && par.sample_rate != 0 {
        par.bits_per_coded_sample = (par.bit_rate / i64::from(par.sample_rate)) as i32;
    }

    if par.codec_id == AV_CODEC_ID_ADPCM_RHETOREX && par.bits_per_coded_sample == 3 {
        par.sample_rate = (i64::from(par.sample_rate) * 3 / 4) as i32;
    }

    /* ignore WAVEFORMATEXTENSIBLE layout if different from channel count */
    if channels != par.ch_layout.nb_channels {
        par.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
    }

    let expected_bitrate = compute_bitrate(par);
    if expected_bitrate != 0 && par.bit_rate / 8 != expected_bitrate / 8 {
        par.bit_rate = expected_bitrate;
    }

    Ok(())
}

/// `compute_bitrate` (riffdec.c).
fn compute_bitrate(par: &AVCodecParameters) -> i64 {
    if par.sample_rate <= 0 || par.block_align <= 0 || par.ch_layout.nb_channels <= 0 {
        return 0;
    }
    match par.codec_id {
        AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_U16LE
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S64LE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW => {
            let block_align = ((par.bits_per_coded_sample + 7) / 8) * par.ch_layout.nb_channels;
            if par.block_align != block_align {
                return 0;
            }
            i64::from(par.sample_rate) * i64::from(block_align) * 8
        }
        AV_CODEC_ID_ADPCM_MS | AV_CODEC_ID_ADPCM_IMA_WAV => {
            let frame_size = av_get_audio_frame_duration2(par, par.block_align);
            if frame_size <= 0 {
                return 0;
            }
            8 * i64::from(par.sample_rate) * i64::from(par.block_align) / i64::from(frame_size)
        }
        _ => 0,
    }
}

/// `ff_put_wav_header` (riffenc.c); returns the header size or a negative
/// error. `strict_std_compliance` is `AVFormatContext.strict_std_compliance`.
pub fn put_wav_header(
    out: &mut MemWriter,
    par: &AVCodecParameters,
    flags: i32,
    strict_std_compliance: i32,
) -> i32 {
    let hdrstart = out.tell();
    if par.codec_tag == 0 || par.codec_tag > 0xffff {
        return -1;
    }

    if par.codec_id == AV_CODEC_ID_ADPCM_SWF && par.block_align == 0 {
        return rustmpeg_util::averror(22);
    }

    /* We use the known constant frame size for the codec if known,
     * otherwise fall back on AVCodecParameters.frame_size. */
    let frame_size = av_get_audio_frame_duration2(par, par.block_align);

    let waveformatextensible = (par.ch_layout.mask != 0
        && ch_layout_compare(
            &par.ch_layout,
            &ChannelLayout {
                mask: AV_CH_LAYOUT_MONO,
                nb_channels: 1,
            },
        )
        && ch_layout_compare(
            &par.ch_layout,
            &ChannelLayout {
                mask: AV_CH_LAYOUT_STEREO,
                nb_channels: 2,
            },
        ))
        || par.sample_rate > 48000
        || par.codec_id == AV_CODEC_ID_EAC3
        || par.codec_id == AV_CODEC_ID_DFPWM
        || (av_get_bits_per_sample(par.codec_id) > 16 && par.codec_tag != 0x0003);

    if waveformatextensible {
        out.wl16(0xfffe);
    } else {
        out.wl16(par.codec_tag as u16);
    }

    out.wl16(par.ch_layout.nb_channels as u16);
    out.wl32(par.sample_rate as u32);
    let mut bps: i32;
    if matches!(
        par.codec_id,
        AV_CODEC_ID_ATRAC3
            | AV_CODEC_ID_G723_1
            | AV_CODEC_ID_G728
            | AV_CODEC_ID_MP2
            | AV_CODEC_ID_MP3
            | AV_CODEC_ID_GSM_MS
    ) {
        bps = 0;
    } else {
        bps = av_get_bits_per_sample(par.codec_id);
        if bps == 0 {
            if par.bits_per_coded_sample != 0 {
                bps = par.bits_per_coded_sample;
            } else {
                bps = 16; // default to 16
            }
        }
    }

    let blkalign: i32 = if par.codec_id == AV_CODEC_ID_MP2 {
        if par.sample_rate != 0 {
            ((144 * par.bit_rate - 1) / i64::from(par.sample_rate) + 1) as i32
        } else {
            0
        }
    } else if par.codec_id == AV_CODEC_ID_MP3 {
        576 * if par.sample_rate <= (24000 + 32000) / 2 {
            1
        } else {
            2
        }
    } else if par.codec_id == AV_CODEC_ID_AC3 {
        3840 /* maximum bytes per frame */
    } else if par.codec_id == AV_CODEC_ID_AAC {
        768 * par.ch_layout.nb_channels /* maximum bytes per frame */
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        24
    } else if par.block_align != 0 {
        /* specified by the codec */
        par.block_align
    } else {
        bps * par.ch_layout.nb_channels / av_gcd(8, i64::from(bps)) as i32
    };
    let bytespersec: i32 = if matches!(
        par.codec_id,
        AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_S16LE
    ) {
        par.sample_rate * blkalign
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        800
    } else if matches!(
        par.codec_id,
        AV_CODEC_ID_ADPCM_MS | AV_CODEC_ID_ADPCM_IMA_WAV
    ) {
        if frame_size <= 0 {
            return rustmpeg_util::averror(22);
        }
        (i64::from(par.sample_rate) * i64::from(blkalign) / i64::from(frame_size)) as i32
    } else {
        (par.bit_rate / 8) as i32
    };
    out.wl32(bytespersec as u32); // bytes per second
    out.wl16(blkalign as u16); // block align
    out.wl16(bps as u16); // bits per sample

    // riff_extradata (start..end): by default the codec's own extradata.
    let mut riff_extra: Vec<u8> = Vec::new();
    if par.codec_id == AV_CODEC_ID_MP3 {
        riff_extra.extend_from_slice(&1u16.to_le_bytes()); // wID
        riff_extra.extend_from_slice(&2u32.to_le_bytes()); // fdwFlags
        riff_extra.extend_from_slice(&1152u16.to_le_bytes()); // nBlockSize
        riff_extra.extend_from_slice(&1u16.to_le_bytes()); // nFramesPerBlock
        riff_extra.extend_from_slice(&1393u16.to_le_bytes()); // nCodecDelay
    } else if par.codec_id == AV_CODEC_ID_MP2 {
        riff_extra.extend_from_slice(&2u16.to_le_bytes()); // fwHeadLayer
        riff_extra.extend_from_slice(&(par.bit_rate as u32).to_le_bytes()); // dwHeadBitrate
        let mode: u16 = if par.ch_layout.nb_channels == 2 { 1 } else { 8 };
        riff_extra.extend_from_slice(&mode.to_le_bytes()); // fwHeadMode
        riff_extra.extend_from_slice(&0u16.to_le_bytes()); // fwHeadModeExt
        riff_extra.extend_from_slice(&1u16.to_le_bytes()); // wHeadEmphasis
        riff_extra.extend_from_slice(&16u16.to_le_bytes()); // fwHeadFlags
        riff_extra.extend_from_slice(&0u32.to_le_bytes()); // dwPTSLow
        riff_extra.extend_from_slice(&0u32.to_le_bytes()); // dwPTSHigh
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        riff_extra.extend_from_slice(&0x9ace_0002u32.to_le_bytes());
        riff_extra.extend_from_slice(&0xaea2_f732u32.to_le_bytes());
        riff_extra.extend_from_slice(&0xacdeu16.to_le_bytes());
    } else if par.codec_id == AV_CODEC_ID_GSM_MS || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV {
        riff_extra.extend_from_slice(&(frame_size as u16).to_le_bytes()); // wSamplesPerBlock
    } else if !par.extradata.is_empty() {
        riff_extra.extend_from_slice(&par.extradata);
    }

    if waveformatextensible {
        let write_channel_mask = flags & FF_PUT_WAV_HEADER_SKIP_CHANNELMASK == 0
            && (strict_std_compliance < 0 /* FF_COMPLIANCE_NORMAL */
                || par.ch_layout.mask < 0x40000);
        out.wl16((riff_extra.len() + 22) as u16); // cbSize
        out.wl16(bps as u16); // ValidBitsPerSample || SamplesPerBlock || Reserved
        out.wl32(if write_channel_mask {
            par.ch_layout.mask as u32
        } else {
            0
        }); // dwChannelMask
        // GUID + next 3
        if par.codec_id == AV_CODEC_ID_EAC3 || par.codec_id == AV_CODEC_ID_DFPWM {
            if let Some(g) = WAV_GUIDS.iter().find(|(id, _)| *id == par.codec_id) {
                out.write(&g.1);
            } else {
                out.write(&[0u8; 16]);
            }
        } else {
            out.wl32(par.codec_tag);
            out.wl32(0x0010_0000);
            out.wl32(0xAA00_0080);
            out.wl32(0x719B_3800);
        }
    } else if flags & FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX != 0
        || par.codec_tag != 0x0001 /* PCM */
        || !riff_extra.is_empty()
    {
        /* WAVEFORMATEX */
        if par.codec_tag == 0x1610 {
            /* HEAACWAVEFORMAT */
            out.wl16((par.extradata.len() + 12) as u16); // cbSize
            out.wl16(u16::from(par.extradata.is_empty())); // wPayloadType
            out.wl16(0xFE); // wAudioProfileLevelIndication
            out.wl16(0); // wStructType
            out.wl16(0); // wReserved1
            out.wl32(0); // dwReserved2
        } else if par.codec_tag == 0xFF && par.extradata.is_empty() {
            return rustmpeg_util::averror(22);
        } else {
            out.wl16(riff_extra.len() as u16); // cbSize
        }
    } /* else PCMWAVEFORMAT */
    out.write(&riff_extra);
    let mut hdrsize = (out.tell() - hdrstart) as i32;
    if hdrsize & 1 != 0 {
        hdrsize += 1;
        out.w8(0);
    }
    hdrsize
}

/// `ff_put_bmp_header` (riffenc.c).
pub fn put_bmp_header(
    out: &mut MemWriter,
    par: &AVCodecParameters,
    for_asf: bool,
    ignore_extradata: bool,
    rgb_frame_is_flipped: bool,
) {
    let flipped_extradata =
        par.extradata.len() >= 9 && &par.extradata[par.extradata.len() - 9..] == b"BottomUp";
    let keep_height = flipped_extradata || rgb_frame_is_flipped;
    let extradata_size = par.extradata.len() - 9 * usize::from(flipped_extradata);
    let mut pix_fmt = par.format;
    if pix_fmt == pix_fmt::NONE && par.bits_per_coded_sample == 1 {
        pix_fmt = pix_fmt::MONOWHITE;
    }
    let pal_avi = !for_asf
        && (pix_fmt == pix_fmt::PAL8
            || pix_fmt == pix_fmt::MONOWHITE
            || pix_fmt == pix_fmt::MONOBLACK);

    /* Size (not including the size of the color table or color masks) */
    out.wl32(
        (40 + if ignore_extradata || pal_avi {
            0
        } else {
            extradata_size
        }) as u32,
    );
    out.wl32(par.width as u32);
    // We always store RGB TopDown
    out.wl32(if par.codec_tag != 0 || keep_height {
        par.height as u32
    } else {
        (-par.height) as u32
    });
    /* planes */
    out.wl16(1);
    /* depth */
    out.wl16(if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample as u16
    } else {
        24
    });
    /* compression type */
    // MSRLE compatibility with Media Player 3.1 and Windows 95
    out.wl32(if par.codec_id == AV_CODEC_ID_MSRLE {
        1
    } else {
        par.codec_tag
    });
    let depth = if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample
    } else {
        24
    };
    out.wl32((par.width * par.height * depth + 7) as u32 / 8);
    out.wl32(0);
    out.wl32(0);
    /* Number of color indices in the color table that are used. */
    out.wl32(if pal_avi && par.codec_id != AV_CODEC_ID_MSRLE {
        1u32 << par.bits_per_coded_sample
    } else {
        0
    });
    out.wl32(0);

    if !ignore_extradata {
        if !par.extradata.is_empty() {
            out.write(&par.extradata[..extradata_size]);
            if !for_asf && extradata_size & 1 != 0 {
                out.w8(0);
            }
        } else if pal_avi {
            for i in 0..(1u32 << par.bits_per_coded_sample) {
                /* Initialize 1 bpp palette to black & white */
                if i == 0 && pix_fmt == pix_fmt::MONOWHITE {
                    out.wl32(0x00ff_ffff);
                } else if i == 1 && pix_fmt == pix_fmt::MONOBLACK {
                    out.wl32(0x00ff_ffff);
                } else {
                    out.wl32(0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_tag_lookup() {
        assert_eq!(codec_get_id(WAV_TAGS, 0x0161), AV_CODEC_ID_WMAV2);
        assert_eq!(codec_get_id(WAV_TAGS, 0x0055), AV_CODEC_ID_MP3);
        assert_eq!(
            codec_get_id(BMP_TAGS, mktag(b'W', b'M', b'V', b'2')),
            AV_CODEC_ID_WMV2
        );
        // case-insensitive fallback
        assert_eq!(
            codec_get_id(BMP_TAGS, mktag(b'w', b'm', b'v', b'2')),
            AV_CODEC_ID_WMV2
        );
        assert_eq!(
            codec_get_id(BMP_TAGS, mktag(b'z', b'z', b'z', b'z')),
            AV_CODEC_ID_NONE
        );
        assert_eq!(codec_get_tag(WAV_TAGS, AV_CODEC_ID_WMAV2), 0x0161);
        assert_eq!(codec_get_tag(WAV_TAGS, AV_CODEC_ID_PCM_S16LE), 0x0001);
        assert_eq!(codec_get_tag(WAV_TAGS, AV_CODEC_ID_PCM_U8), 0x0001);
        assert_eq!(codec_get_tag(WAV_TAGS, AV_CODEC_ID_NONE), 0);
    }

    #[test]
    fn wav_codec_id_pcm_and_flt() {
        assert_eq!(wav_codec_get_id(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(wav_codec_get_id(0x0001, 8), AV_CODEC_ID_PCM_U8);
        assert_eq!(wav_codec_get_id(0x0003, 32), AV_CODEC_ID_PCM_F32LE);
    }

    #[test]
    fn bits_per_sample_table() {
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S16LE), 16);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_ADPCM_MS), 4);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_WMAV2), 0);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_MP3), 0);
    }
}
