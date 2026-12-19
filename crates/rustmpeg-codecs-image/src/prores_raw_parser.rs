//! ProRes RAW parser - literal port of `libavcodec/prores_raw_parser.c`.
//!
//! Like the ProRes parser this is analysis-only: when the header is
//! recognised the input buffer is returned unchanged as one packet, while the
//! frame header fills the parser and codec-context fields (dimensions, Bayer
//! pixel format, profile, colour description, field order). Early returns emit
//! no packet, matching the C parser which only sets `*poutbuf` on the success
//! path. State persists across calls.

// Little-endian native pixel-format ids and bounded 16-bit header fields
// cast to int, exactly like the C code.
#![allow(clippy::cast_possible_wrap, clippy::doc_markdown)]

use crate::prores_parser::{
    ByteCursor, AV_FIELD_PROGRESSIVE, AV_PICTURE_STRUCTURE_FRAME, AV_PICTURE_TYPE_I,
};

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES_RAW;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `AV_PIX_FMT_BAYER_RGGB16` on a little-endian host.
pub const AV_PIX_FMT_BAYER_RGGB16: i32 = 145;

/// `AV_PROFILE_PRORES_RAW` / `AV_PROFILE_PRORES_RAW_HQ` (`defs.h`).
pub const AV_PROFILE_PRORES_RAW: i32 = 0;
pub const AV_PROFILE_PRORES_RAW_HQ: i32 = 1;
/// `AV_PROFILE_UNKNOWN`.
pub const AV_PROFILE_UNKNOWN: i32 = -99;

/// `AVColorSpace` / `AVColorPrimaries` / `AVColorTransferCharacteristic`
/// values the parser assigns.
pub const AVCOL_SPC_UNSPECIFIED: i32 = 2;
pub const AVCOL_PRI_UNSPECIFIED: i32 = 2;
pub const AVCOL_TRC_LINEAR: i32 = 8;

/// `MKBETAG`.
#[inline]
const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) << 24 | (b as u32) << 16 | (c as u32) << 8 | d as u32
}

/// `MKTAG`.
#[inline]
const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

/// Parser/codec-context fields `prores_raw_parser.c` fills.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProresRawParserParams {
    pub width: i32,
    pub height: i32,
    pub coded_width: i32,
    pub coded_height: i32,
    /// `AVPixelFormat` (-1 = none).
    pub format: i32,
    pub field_order: i32,
    pub picture_structure: i32,
    pub key_frame: i32,
    pub pict_type: i32,
    /// `avctx->profile` (persists; only updated for a recognised fourcc).
    pub profile: i32,
    pub colorspace: i32,
    pub color_primaries: i32,
    pub color_trc: i32,
}

impl Default for ProresRawParserParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            format: -1,
            field_order: 0,
            picture_structure: 0,
            key_frame: 0,
            pict_type: 0,
            profile: AV_PROFILE_UNKNOWN,
            colorspace: AVCOL_SPC_UNSPECIFIED,
            color_primaries: AVCOL_PRI_UNSPECIFIED,
            color_trc: 2, // AVCOL_TRC_UNSPECIFIED
        }
    }
}

/// ProRes RAW parser (`prores_raw_parser.c`).
#[derive(Debug)]
pub struct ProresRawParser {
    /// `avctx->codec_tag` (mov fourcc), set by the demuxer.
    pub codec_tag: u32,
    /// Persistent parser/codec-context fields.
    pub params: ProresRawParserParams,
}

impl Default for ProresRawParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ProresRawParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            codec_tag: 0,
            params: ProresRawParserParams::default(),
        }
    }

    #[must_use]
    pub fn with_codec_tag(mut self, tag: u32) -> Self {
        self.codec_tag = tag;
        self
    }

    /// Port of `prores_raw_parse()` (analysis only). Returns whether the
    /// success path was reached (`*poutbuf` set there only).
    fn analyze(&mut self, buf: &[u8]) -> bool {
        match self.codec_tag {
            0 => {}
            t if t == mktag(b'a', b'p', b'r', b'n') => self.params.profile = AV_PROFILE_PRORES_RAW,
            t if t == mktag(b'a', b'p', b'r', b'h') => {
                self.params.profile = AV_PROFILE_PRORES_RAW_HQ;
            }
            // avpriv_request_sample(avctx, "Profile %d", avctx->codec_tag)
            _ => return false,
        }

        let buf_size = buf.len();
        let mut gb = ByteCursor::new(buf);
        if gb.get_be32() as usize != buf_size {
            return false;
        }
        if gb.get_be32() != mkbetag(b'p', b'r', b'r', b'f') {
            return false;
        }
        let header_size = gb.get_be16();
        if header_size < 62 {
            return false;
        }
        gb.skip(1);
        let version = gb.get_byte();
        if version > 1 {
            return false;
        }
        gb.skip(4); // vendor header

        let p = &mut self.params;
        p.colorspace = AVCOL_SPC_UNSPECIFIED;
        p.color_primaries = AVCOL_PRI_UNSPECIFIED;
        p.color_trc = AVCOL_TRC_LINEAR;
        p.width = gb.get_be16() as i32;
        p.height = gb.get_be16() as i32;
        p.coded_width = (p.width + 15) & !15;
        p.coded_height = (p.height + 15) & !15;
        p.format = AV_PIX_FMT_BAYER_RGGB16;
        p.key_frame = 1;
        p.pict_type = AV_PICTURE_TYPE_I;
        p.field_order = AV_FIELD_PROGRESSIVE;
        p.picture_structure = AV_PICTURE_STRUCTURE_FRAME;
        true
    }
}

impl Parser for ProresRawParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.analyze(data) {
            Ok((data.len(), Some(AVPacket::new(data))))
        } else {
            Ok((data.len(), None))
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PRORES_RAW
    }
}
