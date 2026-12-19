//! CRI parser — port of `libavcodec/cri_parser.c`.
//!
//! CRI (Cintel RAW) files are a sequence of chunks. A chunk starts with the
//! 8-byte key `01 00 00 00 04 00 00 00` (little-endian chunk size 4, chunk
//! type 1); the following 4 bytes are the big-endian payload size and the
//! chunk type is the high 32 bits of the sliding state. A new frame starts
//! when a type-1 chunk header appears after the first chunk, so the parser
//! cuts `i - 7` bytes into the buffer (the key may straddle input chunks).
//!
//! The parser also fills the `AVCodecParserContext` fields
//! `pict_type`/`key_frame`/`duration` with `I`/1/1; they are exposed on the
//! struct here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CRI;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;

/// `KEY` (`cri_parser.c`): the 8-byte chunk key in MSB order.
const KEY: u64 = 0x0100_0000_0400_0000;

/// CRI parser (`cri_parser.c`).
#[derive(Debug)]
pub struct CriParser {
    pc: ParseContext,
    count: i32,
    chunk: i32,
    read_bytes: i32,
    skip_bytes: i32,
    /// `AVCodecParserContext.pict_type` set by the parser.
    pub pict_type: i32,
    /// `AVCodecParserContext.key_frame` set by the parser.
    pub key_frame: i32,
    /// `AVCodecParserContext.duration` set by the parser.
    pub duration: i32,
}

impl Default for CriParser {
    fn default() -> Self {
        Self::new()
    }
}

impl CriParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            count: 0,
            chunk: 0,
            read_bytes: 0,
            skip_bytes: 0,
            pict_type: 0,
            key_frame: 0,
            duration: 0,
        }
    }

    fn finish(&mut self, next: i32, data: &[u8]) -> (usize, Option<AVPacket>) {
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                // av_parser_parse2 returns FFMAX(index, 0).
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    (consumed, None)
                } else {
                    (consumed, Some(AVPacket::new(&frame)))
                }
            }
            // ff_combine_frame < 0: the C parser returns the input size.
            CombineResult::Buffered | CombineResult::Error(_) => (data.len(), None),
        }
    }
}

impl Parser for CriParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut state = self.pc.state64;
        let mut next = END_NOT_FOUND;

        self.pict_type = AV_PICTURE_TYPE_I;
        self.key_frame = 1;
        self.duration = 1;

        for (i, &b) in data.iter().enumerate() {
            state = (state << 8) | u64::from(b);
            self.read_bytes = self.read_bytes.wrapping_add(1);

            if self.skip_bytes > 0 {
                self.skip_bytes -= 1;
                if self.skip_bytes == 0 {
                    self.read_bytes = 0;
                }
            } else if state != KEY {
                continue;
            }

            if self.skip_bytes == 0 && self.read_bytes >= 8 {
                // av_bswap32(state & 0xFFFFFFFF) assigned to int: wrap.
                self.skip_bytes = (state as u32).swap_bytes() as i32;
                self.chunk = (state >> 32) as u32 as i32;
                self.read_bytes = 0;
                self.count = self.count.wrapping_add(1);
            }

            if self.chunk == 0x0100_0000
                && self.skip_bytes == 4
                && self.read_bytes == 0
                && self.count > 1
            {
                next = i as i32 - 7;
                break;
            }
        }

        self.pc.state64 = state;
        Ok(self.finish(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CRI
    }
}
