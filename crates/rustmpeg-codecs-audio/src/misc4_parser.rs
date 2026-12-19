//! Micronas SC-4 parser - literal port of `libavcodec/misc4_parser.c`.
//!
//! Slides a 32-bit window over the input looking for the codec's sync marker
//! (rate dependent: `0x11b` for 8/11.025 kHz, `0x2b2` for 16/32 kHz), then
//! hands the frame to the shared [`crate::parse_context`] `ff_combine_frame`
//! port. The marker's first byte starts the next frame, so a frame is only
//! emitted once the following marker is seen (or at EOF flush).
//!
//! `PARSER_FLAG_COMPLETE_FRAMES` is modelled by [`Misc4Parser::with_complete_frames`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MISC4;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// Micronas SC-4 parser (`misc4_parser.c`).
#[derive(Debug)]
pub struct Misc4Parser {
    pc: ParseContext,
    /// `avctx->sample_rate` (selects the sync marker).
    sample_rate: i32,
    /// `s->flags & PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for Misc4Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Misc4Parser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            sample_rate: 0,
            complete_frames: false,
        }
    }

    /// Set `avctx->sample_rate` (8/11.025k -> `0x11b`, 16/32k -> `0x2b2`).
    #[must_use]
    pub fn with_sample_rate(mut self, sample_rate: i32) -> Self {
        self.sample_rate = sample_rate;
        self
    }

    /// Model `PARSER_FLAG_COMPLETE_FRAMES`: every input buffer is one frame.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }
}

impl Parser for Misc4Parser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            // The buffer is passed through untouched.
            if data.is_empty() {
                return Ok((0, None));
            }
            return Ok((data.len(), Some(AVPacket::new(data))));
        }

        let mut next = END_NOT_FOUND;
        let mut marker = 0u32;
        match self.sample_rate {
            8000 | 11025 => marker = 0x11b,
            16000 | 32000 => marker = 0x2b2,
            _ => {}
        }

        let mut state = self.pc.state;
        for (i, &b) in data.iter().enumerate() {
            state = (state << 8) | u32::from(b);
            if state == marker && i > 3 {
                next = i as i32 - 3;
                break;
            }
        }
        self.pc.state = state;

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if frame.is_empty() {
                    return Ok((0, None));
                }
                // C returns `next`, which is END_NOT_FOUND on an EOF
                // flush while the buffered frame is still output.
                Ok((next.max(0) as usize, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MISC4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drive(parser: &mut Misc4Parser, stream: &[u8], chunk: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < stream.len() {
            let n = chunk.min(stream.len() - pos);
            let (consumed, pkt) = parser.parse(&stream[pos..pos + n]).unwrap();
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            pos += consumed;
        }
        loop {
            let (consumed, pkt) = parser.parse(&[]).unwrap();
            let got = pkt.is_some();
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            if consumed == 0 && !got {
                break;
            }
        }
        out
    }

    #[test]
    fn splits_on_marker() {
        // marker 0x11b at the head of each frame.
        let frame = [0x00, 0x00, 0x01, 0x1b, 0xAA, 0xBB, 0xCC, 0xDD];
        let stream = [frame, frame, frame].concat();
        let mut p = Misc4Parser::new().with_sample_rate(8000);
        let got = drive(&mut p, &stream, usize::MAX);
        assert_eq!(got.len(), 3);
        for g in &got {
            assert_eq!(g, &frame);
        }
    }

    #[test]
    fn rate_selects_marker() {
        let frame = [0x00, 0x00, 0x02, 0xb2, 1, 2, 3, 4];
        let stream = [frame, frame].concat();
        let mut p = Misc4Parser::new().with_sample_rate(16000);
        // One whole buffer: the second marker ends frame 1, EOF flush
        // emits frame 2.
        let got = drive(&mut p, &stream, usize::MAX);
        assert_eq!(got.len(), 2);
        for g in &got {
            assert_eq!(g, &frame);
        }
    }

    #[test]
    fn complete_frames_passthrough() {
        let mut p = Misc4Parser::new()
            .with_sample_rate(8000)
            .with_complete_frames(true);
        let (n, pkt) = p.parse(&[1, 2, 3]).unwrap();
        assert_eq!(n, 3);
        assert_eq!(pkt.unwrap().data(), &[1, 2, 3]);
    }

    #[test]
    fn garbage_never_panics() {
        let mut p = Misc4Parser::new().with_sample_rate(8000);
        for chunk in [&[][..], &[0u8; 1], &[0xff; 7], &[0x11, 0xb0, 0, 0, 1, 0x1b]] {
            let _ = p.parse(chunk);
        }
    }
}
