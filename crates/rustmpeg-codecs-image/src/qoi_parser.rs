//! QOI parser — port of `libavcodec/qoi_parser.c`.
//!
//! QOI files end with the 8-byte marker `00 00 00 00 00 00 00 01`. The parser
//! keeps the last 8 bytes in `state64` across calls and cuts the packet right
//! after the `0x01` byte. It is intentionally a plain scan: a marker-like
//! sequence inside the compressed payload also splits the stream (upstream
//! behaviour).

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QOI;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// QOI parser (`qoi_parser.c`).
#[derive(Debug)]
pub struct QoiParser {
    pc: ParseContext,
    /// `PARSER_FLAG_COMPLETE_FRAMES`: pass each input buffer through as one
    /// packet without scanning (the C parser honours this flag).
    complete_frames: bool,
}

impl Default for QoiParser {
    fn default() -> Self {
        Self::new()
    }
}

impl QoiParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    fn finish(&mut self, next: i32, data: &[u8]) -> (usize, Option<AVPacket>) {
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    (consumed, None)
                } else {
                    (consumed, Some(AVPacket::new(&frame)))
                }
            }
            CombineResult::Buffered | CombineResult::Error(_) => (data.len(), None),
        }
    }
}

impl Parser for QoiParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            let pkt = if data.is_empty() {
                None
            } else {
                Some(AVPacket::new(data))
            };
            return Ok((data.len(), pkt));
        }

        let mut state = self.pc.state64;
        let mut next = END_NOT_FOUND;
        for (i, &b) in data.iter().enumerate() {
            state = (state << 8) | u64::from(b);
            if state == 0x01 {
                next = i as i32 + 1;
                break;
            }
        }
        self.pc.state64 = state;

        Ok(self.finish(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_QOI
    }
}
