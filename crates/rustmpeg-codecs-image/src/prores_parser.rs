//! ProRes parser - literal port of `libavcodec/prores_parser.c`.
//!
//! The parser never splits frames: it always returns the input buffer as one
//! packet and only analyses the frame header to fill the parser-context
//! fields (key frame, picture type, dimensions, pixel format, field order and
//! picture structure). Those fields persist across calls exactly like the C
//! `AVCodecParserContext`.

// Little-endian native pixel-format ids and bounded 16-bit header fields
// cast to int, exactly like the C code.
#![allow(clippy::cast_possible_wrap, clippy::doc_markdown)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `AV_PICTURE_TYPE_I`.
pub const AV_PICTURE_TYPE_I: i32 = 1;

/// `AV_PICTURE_STRUCTURE_*` (`avcodec.h`).
pub const AV_PICTURE_STRUCTURE_UNKNOWN: i32 = 0;
pub const AV_PICTURE_STRUCTURE_TOP_FIELD: i32 = 1;
pub const AV_PICTURE_STRUCTURE_BOTTOM_FIELD: i32 = 2;
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;

/// `AV_FIELD_*` (`avcodec.h`).
pub const AV_FIELD_UNKNOWN: i32 = 0;
pub const AV_FIELD_PROGRESSIVE: i32 = 1;
pub const AV_FIELD_TT: i32 = 2;
pub const AV_FIELD_BB: i32 = 3;

/// Native-endian `AV_PIX_FMT_YUV422P10` and friends (`AV_PIX_FMT_NE`): the
/// little-endian values, matching the x86-64 dev host. `rustmpeg-util` only
/// declares a few of the LE names.
pub const AV_PIX_FMT_YUV422P10: i32 = 64;
pub const AV_PIX_FMT_YUV444P10: i32 = 68;
pub const AV_PIX_FMT_YUVA422P10: i32 = 89;
pub const AV_PIX_FMT_YUVA444P10: i32 = 91;
pub const AV_PIX_FMT_YUV422P12: i32 = 127;
pub const AV_PIX_FMT_YUV444P12: i32 = 131;
pub const AV_PIX_FMT_YUVA422P12: i32 = 185;
pub const AV_PIX_FMT_YUVA444P12: i32 = 187;

/// `MKTAG`.
#[inline]
const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

/// `FFALIGN`.
#[inline]
const fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

/// `GetByteContext`: reads clamp at the end of the buffer and return 0, like
/// `bytestream2_get_*`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 8) | u32::from(self.data.get(self.pos).copied().unwrap_or(0));
            self.pos += 1;
        }
        v
    }

    pub(crate) fn get_be32(&mut self) -> u32 {
        self.read(4)
    }

    pub(crate) fn get_le32(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..4 {
            v |= u32::from(self.data.get(self.pos).copied().unwrap_or(0)) << (8 * i);
            self.pos += 1;
        }
        v
    }

    pub(crate) fn get_be16(&mut self) -> u32 {
        self.read(2)
    }

    pub(crate) fn get_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    pub(crate) fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }
}

/// Parser-context fields `prores_parser.c` fills (`AVCodecParserContext`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProresParserParams {
    pub key_frame: i32,
    pub pict_type: i32,
    pub width: i32,
    pub height: i32,
    pub coded_width: i32,
    pub coded_height: i32,
    pub field_order: i32,
    pub picture_structure: i32,
    /// `AVPixelFormat` (-1 = none).
    pub format: i32,
}

impl Default for ProresParserParams {
    fn default() -> Self {
        Self {
            key_frame: 0,
            pict_type: 0,
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            field_order: AV_FIELD_UNKNOWN,
            picture_structure: AV_PICTURE_STRUCTURE_UNKNOWN,
            format: -1,
        }
    }
}

/// ProRes parser (`prores_parser.c`).
#[derive(Debug)]
pub struct ProresParser {
    /// `avctx->codec_tag` (mov fourcc), set by the demuxer.
    pub codec_tag: u32,
    /// Persistent parser-context fields.
    pub params: ProresParserParams,
}

impl Default for ProresParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ProresParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            codec_tag: 0,
            params: ProresParserParams::default(),
        }
    }

    #[must_use]
    pub fn with_codec_tag(mut self, tag: u32) -> Self {
        self.codec_tag = tag;
        self
    }

    /// Port of the static `parse()` (field updates only).
    fn analyze(&mut self, buf: &[u8]) {
        let buf_size = buf.len();
        if buf_size < 28 {
            return;
        }
        let mut gb = ByteCursor::new(buf);
        if gb.get_be32() as usize != buf_size {
            return;
        }
        if gb.get_le32() != mktag(b'i', b'c', b'p', b'f') {
            return;
        }
        if gb.get_be16() < 20 {
            return;
        }
        gb.skip(6);
        let p = &mut self.params;
        p.key_frame = 1;
        p.pict_type = AV_PICTURE_TYPE_I;
        p.width = gb.get_be16() as i32;
        p.height = gb.get_be16() as i32;
        p.coded_width = ffalign(p.width, 16);
        p.coded_height = ffalign(p.height, 16);
        let flags = gb.get_byte();
        match (flags >> 2) & 3 {
            0 => {
                p.field_order = AV_FIELD_PROGRESSIVE;
                p.picture_structure = AV_PICTURE_STRUCTURE_FRAME;
            }
            1 => {
                p.field_order = AV_FIELD_TT;
                p.picture_structure = AV_PICTURE_STRUCTURE_TOP_FIELD;
            }
            2 => {
                p.field_order = AV_FIELD_BB;
                p.picture_structure = AV_PICTURE_STRUCTURE_BOTTOM_FIELD;
            }
            _ => {}
        }
        gb.skip(4);
        let depth = match self.codec_tag {
            t if t == mktag(b'a', b'p', b'c', b'o')
                || t == mktag(b'a', b'p', b'c', b's')
                || t == mktag(b'a', b'p', b'c', b'n')
                || t == mktag(b'a', b'p', b'c', b'h') =>
            {
                10
            }
            t if t == mktag(b'a', b'p', b'4', b'h') || t == mktag(b'a', b'p', b'4', b'x') => 12,
            _ => return,
        };
        let chroma_format = (flags >> 6) & 3;
        if chroma_format < 2 {
            return;
        }
        let alpha_channel_type = gb.get_byte() & 0xf;
        let p = &mut self.params;
        match (depth, chroma_format, alpha_channel_type) {
            (10, 2, 0) => p.format = AV_PIX_FMT_YUV422P10,
            (10, 2, 1 | 2) => p.format = AV_PIX_FMT_YUVA422P10,
            (10, 3, 0) => p.format = AV_PIX_FMT_YUV444P10,
            (10, 3, 1 | 2) => p.format = AV_PIX_FMT_YUVA444P10,
            (12, 2, 0) => p.format = AV_PIX_FMT_YUV422P12,
            (12, 2, 1 | 2) => p.format = AV_PIX_FMT_YUVA422P12,
            (12, 3, 0) => p.format = AV_PIX_FMT_YUV444P12,
            (12, 3, 1 | 2) => p.format = AV_PIX_FMT_YUVA444P12,
            _ => {}
        }
    }
}

impl Parser for ProresParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        self.analyze(data);
        if data.is_empty() {
            Ok((0, None))
        } else {
            Ok((data.len(), Some(AVPacket::new(data))))
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PRORES
    }
}
