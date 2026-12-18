//! Radiance HDR parser - port of `libavcodec/hdr_parser.c`.
//!
//! Slides a 64-bit window over the input looking for the second occurrence of
//! the `ADIANCE\n` tail of the Radiance signature (`#?RADIANCE\n` /
//! `#?RGBE\n`). The frame boundary is 10 bytes before the end of the matched
//! window (`next = i - 10`), which can be negative when the marker completes
//! within the first 10 bytes of a buffer while data is already buffered;
//! [`ParseContext`] then hands the tail bytes back as overread. The returned
//! `next` is clamped to zero by `av_parser_parse2`, which is what the
//! `Parser` trait's `usize` consumed value mirrors.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RADIANCE_HDR;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `AV_RB64("ADIANCE\n")`.
const ADIANCE: u64 = 0x4144_4941_4e43_450a;

/// HDR parser (`hdr_parser.c`).
#[derive(Debug, Default)]
pub struct HdrParser {
    pc: ParseContext,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl HdrParser {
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
}

impl Parser for HdrParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            return Ok(if data.is_empty() {
                (0, None)
            } else {
                (data.len(), Some(AVPacket::new(data)))
            });
        }

        let mut state = self.pc.state64;
        let mut next = END_NOT_FOUND;
        for (i, &b) in data.iter().enumerate() {
            state = (state << 8) | u64::from(b);
            // i > 10 in int arithmetic against the loop counter.
            if state == ADIANCE && (i > 10 || self.pc.index() > 10) {
                next = i as i32 - 10;
                break;
            }
        }
        self.pc.state64 = state;

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    Ok((consumed, None))
                } else {
                    Ok((consumed, Some(AVPacket::new(&frame))))
                }
            }
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RADIANCE_HDR
    }
}
