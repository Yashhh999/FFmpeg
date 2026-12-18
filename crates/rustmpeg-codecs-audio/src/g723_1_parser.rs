//! G.723.1 parser — literal port of `libavcodec/g723_1_parser.c`.
//!
//! Frame lengths come from the first byte's low two bits
//! (`frame_size[4] = {24, 20, 4, 1}` in `g723_1.h`), scaled by the channel
//! count. The parser buffers arbitrary chunks through the shared
//! [`crate::parse_context`] `ff_combine_frame` port and reports a duration of
//! 240 samples per emitted frame.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G723_1;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `frame_size[4]` (`g723_1.h`).
const FRAME_SIZE: [usize; 4] = [24, 20, 4, 1];

/// `SUBFRAME_LEN * 4` (`g723_1.h`): 240 samples per frame.
const FRAME_LEN: i32 = 240;

/// G.723.1 parser (`g723_1_parser.c`).
#[derive(Debug)]
pub struct G7231Parser {
    pc: ParseContext,
    /// `avctx->ch_layout.nb_channels` (used only via `FFMAX(1, channels)`).
    channels: i32,
    /// `s1->duration` of the last emitted frame.
    pub duration: i32,
}

impl Default for G7231Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl G7231Parser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            channels: 1,
            duration: 0,
        }
    }

    /// Set the channel count the C parser reads from `AVCodecContext`.
    #[must_use]
    pub fn with_channels(mut self, channels: i32) -> Self {
        self.channels = channels;
        self
    }
}

impl Parser for G7231Parser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut next = END_NOT_FOUND;
        if !data.is_empty() {
            next = (FRAME_SIZE[(data[0] & 3) as usize] * self.channels.max(1) as usize) as i32;
        }

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if frame.is_empty() {
                    return Ok((0, None));
                }
                self.duration = FRAME_LEN;
                Ok((next.max(0) as usize, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_G723_1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_frames_by_first_byte() {
        // 0 & 3 = 0 -> 24-byte frames; 1 -> 20; 2 -> 4; 3 -> 1.
        for (marker, len) in [(0u8, 24usize), (1, 20), (2, 4), (3, 1)] {
            let mut p = G7231Parser::new();
            let mut frame = vec![0u8; len];
            frame[0] = marker;
            let stream = [frame.clone(), frame.clone(), frame.clone()].concat();
            let mut got = Vec::new();
            let mut pos = 0;
            while pos < stream.len() {
                let (consumed, pkt) = p.parse(&stream[pos..]).unwrap();
                if let Some(pkt) = pkt {
                    got.push(pkt.data().to_vec());
                }
                assert!(consumed > 0);
                pos += consumed;
            }
            while let Some(pkt) = p.parse(&[]).unwrap().1 {
                got.push(pkt.data().to_vec());
            }
            assert_eq!(got.len(), 3, "marker {marker}");
            for g in &got {
                assert_eq!(g, &frame);
            }
            assert_eq!(p.duration, FRAME_LEN);
        }
    }

    #[test]
    fn channel_count_scales_frame_size() {
        let mut p = G7231Parser::new().with_channels(2);
        let data = vec![0u8; 96];
        let (consumed, pkt) = p.parse(&data).unwrap();
        assert_eq!(consumed, 48);
        assert_eq!(pkt.unwrap().data().len(), 48);
        // Exactly one frame left: next == buf_size still emits it.
        let (consumed, pkt) = p.parse(&data[48..]).unwrap();
        assert_eq!(consumed, 48);
        assert_eq!(pkt.unwrap().data().len(), 48);
    }

    #[test]
    fn truncation_never_panics() {
        let mut p = G7231Parser::new();
        let mut s = 0x9e37_79b9u32;
        for len in 0..64usize {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            let _ = p.parse(&data).unwrap();
        }
        let _ = p.parse(&[]).unwrap();
        let _ = p.parse(&[]).unwrap();
    }
}
