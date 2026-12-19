//! Panasonic RW2 parser — port of `libavcodec/rw2_parser.c`.
//!
//! RW2 frames start with the little-endian magic `IIU\0`. The parser keeps a
//! 32-bit sliding state, cuts a packet right before the next magic (the last
//! 3 bytes of the previous frame are handed back through the overread
//! mechanism), and reads IFD0 of the first chunk to fill the
//! `AVCodecParserContext` width/height/format plus
//! `AVCodecContext.color_trc`/`bits_per_raw_sample` without decoding.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RW2;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AVCOL_TRC_LINEAR` (`libavutil/pixfmt.h`).
pub const AVCOL_TRC_LINEAR: i32 = 8;

// AV_PIX_FMT_BAYER_*16LE (`libavutil/pixfmt.h`).
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;
const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;

/// `MKTAG`/`MKBETAG` helpers (`libavutil/intreadwrite.h`).
const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) << 24 | (b as u32) << 16 | (c as u32) << 8 | d as u32
}

fn rl16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn rl32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Parameters the parser derives from IFD0 (`AVCodecParserContext` +
/// `AVCodecContext` fields the C parser writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rw2ParserParams {
    pub width: i32,
    pub height: i32,
    /// `AVCodecParserContext.format` (an `AVPixelFormat`, -1 = none).
    pub format: i32,
    /// `AVCodecContext.color_trc`.
    pub color_trc: i32,
    /// `AVCodecContext.bits_per_raw_sample`.
    pub bits_per_raw_sample: i32,
}

impl Default for Rw2ParserParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            format: -1,
            color_trc: 2, // AVCOL_TRC_UNSPECIFIED
            bits_per_raw_sample: 0,
        }
    }
}

/// RW2 parser (`rw2_parser.c`).
#[derive(Debug, Default)]
pub struct Rw2Parser {
    pc: ParseContext,
    /// `AVCodecParserContext.pict_type`.
    pub pict_type: i32,
    /// `AVCodecParserContext.key_frame`.
    pub key_frame: i32,
    /// Parser-context/decoder-context fields written by `rw2_set_params`.
    pub params: Rw2ParserParams,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Rw2Parser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// `rw2_set_params` (`rw2_parser.c`).
    fn set_params(&mut self, buf: &[u8]) {
        const CFA_FMTS: [i32; 4] = [
            AV_PIX_FMT_BAYER_RGGB16LE,
            AV_PIX_FMT_BAYER_GRBG16LE,
            AV_PIX_FMT_BAYER_GBRG16LE,
            AV_PIX_FMT_BAYER_BGGR16LE,
        ];

        if buf.len() < 8 || rl32(buf, 0) != mktag(b'I', b'I', b'U', 0) {
            return;
        }

        let ifd = rl32(buf, 4) as i64;
        if ifd < 8 || ifd + 2 > buf.len() as i64 {
            return;
        }
        let ifd = ifd as usize;

        let mut width = 0i32;
        let mut height = 0i32;
        let mut cfa = 0i32;
        let mut bpp = 0i32;
        let avail = (buf.len() - ifd - 2) / 12;
        let n = i32::from(rl16(buf, ifd)).min(avail.min(i32::MAX as usize) as i32);
        for i in 0..n {
            let e = ifd + 2 + 12 * i as usize;
            let tag = i32::from(rl16(buf, e));
            let ty = i32::from(rl16(buf, e + 2));
            let val = rl32(buf, e + 8);
            let v = if ty == 3 { (val & 0xFFFF) as i32 } else { val as i32 };

            match tag {
                0x02 => width = v,
                0x03 => height = v,
                0x09 => cfa = v,
                0x0A => bpp = v,
                _ => {}
            }
        }

        if width > 0 && height > 0 && (1..=4).contains(&cfa) {
            self.params.width = width;
            self.params.height = height;
            self.params.format = CFA_FMTS[(cfa - 1) as usize];
            self.params.color_trc = AVCOL_TRC_LINEAR;
            if (8..=16).contains(&bpp) {
                self.params.bits_per_raw_sample = bpp;
            }
        }
    }
}

impl Parser for Rw2Parser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut state = self.pc.state;
        let mut next = END_NOT_FOUND;

        self.key_frame = 1;
        self.pict_type = AV_PICTURE_TYPE_I;

        // The header lands in the first chunk, so the parameters are known
        // without waiting for, or decoding, the whole frame.
        if data.len() >= 8 && rl32(data, 0) == mktag(b'I', b'I', b'U', 0) {
            self.set_params(data);
        }

        if self.complete_frames {
            next = data.len() as i32;
        } else {
            for (i, &b) in data.iter().enumerate() {
                state = (state << 8) | u32::from(b);
                if state == mkbetag(b'I', b'I', b'U', 0) {
                    // The next frame's magic ends this one.
                    if self.pc.frame_start_found {
                        next = i as i32 - 3;
                        self.pc.frame_start_found = false;
                        break;
                    }
                    self.pc.frame_start_found = true;
                }
            }
            self.pc.state = state;
        }

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    Ok((consumed, None))
                } else {
                    Ok((consumed, Some(AVPacket::new(&frame))))
                }
            }
            // ff_combine_frame < 0: the C parser returns the input size.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RW2
    }
}
