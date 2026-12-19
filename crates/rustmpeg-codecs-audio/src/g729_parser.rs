//! G.729 parser - literal port of `libavcodec/g729_parser.c`.
//!
//! Splits a G.729 elementary stream into blocks of 10 bytes (8 kbit/s) or
//! 8 bytes (6.4 kbit/s), scaled by the channel count, buffering partial
//! chunks through the shared [`crate::parse_context`] `ff_combine_frame`
//! port. With more than two channels the C parser passes packets through
//! unchanged; that behaviour is kept verbatim (including the fact that
//! `block_size` stays 0, so the heuristic block runs on every call).
//!
//! `avctx->frame_size` is copied into `duration` on the same schedule as C.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ACELP_KELVIN, AV_CODEC_ID_G729};
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `G729_8K_BLOCK_SIZE` (`g729.h`).
const G729_8K_BLOCK_SIZE: i32 = 10;
/// `G729D_6K4_BLOCK_SIZE` (`g729.h`).
const G729D_6K4_BLOCK_SIZE: i32 = 8;

/// G.729 parser (`g729_parser.c`).
#[derive(Debug)]
pub struct G729Parser {
    pc: ParseContext,
    /// `s->block_size` (0 = passthrough / not yet derived).
    block_size: i32,
    /// `s->duration` of the last derived frame.
    duration: i32,
    /// `s->remaining` bytes of the current block.
    remaining: i32,
    /// `avctx->bit_rate`.
    bit_rate: i64,
    /// `avctx->codec_id`.
    codec_id: i32,
    /// `avctx->ch_layout.nb_channels`.
    channels: i32,
    /// `avctx->frame_size`.
    frame_size: i32,
}

impl Default for G729Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl G729Parser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            block_size: 0,
            duration: 0,
            remaining: 0,
            bit_rate: 0,
            codec_id: AV_CODEC_ID_G729,
            channels: 1,
            frame_size: 0,
        }
    }

    /// Set the `AVCodecContext` fields the C parser reads.
    #[must_use]
    pub fn with_stream_info(mut self, bit_rate: i64, channels: i32, frame_size: i32) -> Self {
        self.bit_rate = bit_rate;
        self.channels = channels;
        self.frame_size = frame_size;
        self
    }

    /// Override `avctx->codec_id` (G.729 vs ACELP.KELVIN).
    #[must_use]
    pub fn with_codec_id(mut self, codec_id: i32) -> Self {
        self.codec_id = codec_id;
        self
    }

    /// `s->duration` of the last derived frame.
    #[must_use]
    pub fn duration(&self) -> i32 {
        self.duration
    }
}

impl Parser for G729Parser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.block_size == 0 {
            // FIXME (upstream): replace this heuristic block_size with a
            // more precise estimate.
            self.block_size = if self.bit_rate < 8000 {
                G729D_6K4_BLOCK_SIZE
            } else {
                G729_8K_BLOCK_SIZE
            };
            if self.codec_id == AV_CODEC_ID_ACELP_KELVIN {
                self.block_size += 1;
            }
            // channels > 2 is invalid, we pass the packet on unchanged.
            if self.channels > 2 {
                self.block_size = 0;
            }
            self.block_size *= self.channels;
            self.duration = self.frame_size;
        }

        if self.block_size == 0 {
            // Pass the buffer through unchanged.
            if data.is_empty() {
                return Ok((0, None));
            }
            return Ok((data.len(), Some(AVPacket::new(data))));
        }

        let buf_size = data.len() as i32;
        let next;
        if self.remaining == 0 {
            self.remaining = self.block_size;
        }
        if self.remaining <= buf_size {
            next = self.remaining;
            self.remaining = 0;
        } else {
            next = END_NOT_FOUND;
            self.remaining -= buf_size;
        }

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if frame.is_empty() {
                    return Ok((0, None));
                }
                Ok((next.max(0) as usize, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_G729
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drive(parser: &mut G729Parser, stream: &[u8], chunk: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < stream.len() {
            let n = chunk.min(stream.len() - pos);
            let (consumed, pkt) = parser.parse(&stream[pos..pos + n]).unwrap();
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            assert!(consumed > 0, "parser must consume or buffer");
            pos += consumed;
        }
        while let Some(pkt) = parser.parse(&[]).unwrap().1 {
            out.push(pkt.data().to_vec());
        }
        out
    }

    #[test]
    fn splits_into_10_byte_blocks() {
        let stream: Vec<u8> = (0..95u8).collect();
        let mut p = G729Parser::new().with_stream_info(8000, 1, 80);
        let got = drive(&mut p, &stream, usize::MAX);
        // Nine whole blocks plus the 5-byte tail flushed at EOF.
        assert_eq!(got.len(), 10);
        assert!(got[..9].iter().all(|p| p.len() == 10));
        assert_eq!(got[9].len(), 5);
        assert_eq!(p.duration(), 80);
    }

    #[test]
    fn six_point_four_kbit_uses_8_byte_blocks() {
        let stream: Vec<u8> = (0..40u8).collect();
        let mut p = G729Parser::new().with_stream_info(6400, 1, 0);
        let got = drive(&mut p, &stream, 3);
        assert_eq!(got.len(), 5);
        assert!(got.iter().all(|p| p.len() == 8));
    }

    #[test]
    fn stereo_scales_block_size() {
        let stream: Vec<u8> = (0..80u8).collect();
        let mut p = G729Parser::new().with_stream_info(8000, 2, 0);
        let got = drive(&mut p, &stream, 7);
        assert_eq!(got.len(), 4);
        assert!(got.iter().all(|p| p.len() == 20));
    }

    #[test]
    fn more_than_two_channels_passes_through() {
        let stream: Vec<u8> = (0..37u8).collect();
        let mut p = G729Parser::new().with_stream_info(8000, 3, 0);
        let got = drive(&mut p, &stream, 5);
        // Every input chunk is passed through unchanged and concatenates
        // back to the stream.
        assert!(got.iter().all(|p| p.len() <= 5));
        assert_eq!(got.concat(), stream);
    }

    #[test]
    fn acelp_kelvin_adds_one_byte() {
        let stream: Vec<u8> = (0..33u8).collect();
        let mut p = G729Parser::new()
            .with_stream_info(8000, 1, 0)
            .with_codec_id(AV_CODEC_ID_ACELP_KELVIN);
        let got = drive(&mut p, &stream, usize::MAX);
        assert_eq!(got.len(), 3);
        assert!(got.iter().all(|p| p.len() == 11));
    }

    #[test]
    fn empty_input_never_panics() {
        let mut p = G729Parser::new();
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
    }
}
