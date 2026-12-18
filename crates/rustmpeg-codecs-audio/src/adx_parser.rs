//! ADX parser — literal port of `libavcodec/adx_parser.c`.
//!
//! The ADX header is found by sliding an 8-byte window over the input until
//! the fixed fields match (`0x8000`, encoding 3, block size 18, 4 bits); the
//! channel count is the low byte and the header size is the offset field
//! plus 4. The parser then splits the stream into whole 18-byte-per-channel
//! blocks, buffering through the shared [`crate::parse_context`]
//! `ff_combine_frame` port.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_ADX;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `BLOCK_SIZE` (`adx.h`): 18 bytes per channel per block.
const BLOCK_SIZE: i32 = 18;
/// `BLOCK_SAMPLES` (`adx.h`): 32 samples per block.
const BLOCK_SAMPLES: i32 = 32;

/// ADX parser (`adx_parser.c`).
#[derive(Debug)]
pub struct AdxParser {
    pc: ParseContext,
    header_size: i32,
    block_size: i32,
    remaining: i32,
    /// `avctx->ch_layout.nb_channels`.
    channels: i32,
    /// `s1->duration` of the last emitted packet.
    pub duration: i32,
}

impl Default for AdxParser {
    fn default() -> Self {
        Self::new()
    }
}

impl AdxParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            header_size: 0,
            block_size: 0,
            remaining: 0,
            channels: 0,
            duration: 0,
        }
    }

    /// Set the channel count the C parser reads from `AVCodecContext`
    /// (needed when the header is not part of the parsed stream).
    #[must_use]
    pub fn with_channels(mut self, channels: i32) -> Self {
        self.channels = channels;
        self
    }
}

impl Parser for AdxParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut next = END_NOT_FOUND;
        let mut state = self.pc.state64;

        if self.header_size == 0 {
            for (i, &b) in data.iter().enumerate() {
                state = (state << 8) | u64::from(b);
                // Check for fixed fields in the ADX header for a possible match.
                if (state & 0xFFFF_0000_FFFF_FF00) == 0x8000_0000_0312_0400 {
                    let channels = (state & 0xFF) as i32;
                    let header_size = (((state >> 32) & 0xFFFF) + 4) as i32;
                    if channels > 0 && header_size >= 8 {
                        self.header_size = header_size;
                        self.block_size = BLOCK_SIZE * channels;
                        self.remaining =
                            i as i32 - 7 + self.header_size + self.block_size;
                        break;
                    }
                }
            }
            self.pc.state64 = state;
        }

        if self.header_size != 0 {
            if self.remaining == 0 {
                self.remaining = self.block_size;
            }
            if self.remaining <= data.len() as i32 {
                next = self.remaining;
                self.remaining = 0;
            } else {
                self.remaining -= data.len() as i32;
            }
        } else if self.channels > 0 {
            if self.block_size == 0 {
                self.block_size = self.channels * BLOCK_SIZE;
            }
            if self.remaining == 0 {
                self.remaining = self.block_size;
            }
            if self.remaining <= data.len() as i32 {
                next = self.remaining;
                self.remaining = 0;
            } else {
                self.remaining -= data.len() as i32;
            }
        }

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if frame.is_empty() {
                    return Ok((0, None));
                }
                self.duration = BLOCK_SAMPLES;
                Ok((next.max(0) as usize, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ADPCM_ADX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 36-byte ADX header for `channels`: sync, offset 32, encoding 3,
    /// block size 18, 4 bits.
    fn header(channels: u8) -> Vec<u8> {
        let mut h = vec![0u8; 36];
        h[0] = 0x80;
        h[1] = 0x00;
        h[2] = 0x00;
        h[3] = 0x20;
        h[4] = 0x03;
        h[5] = 0x12;
        h[6] = 0x04;
        h[7] = channels;
        h
    }

    #[test]
    fn first_packet_is_header_plus_block() {
        let h = header(2);
        let mut stream = h.clone();
        stream.extend_from_slice(&[0u8; 36]); // one block
        stream.extend_from_slice(&[0u8; 36]); // one block
        let mut p = AdxParser::new();
        let (consumed, pkt) = p.parse(&stream).unwrap();
        assert_eq!(consumed, 72);
        let pkt = pkt.unwrap();
        assert_eq!(pkt.data().len(), 72);
        assert_eq!(&pkt.data()[..36], &h[..]);
        assert_eq!(p.duration, BLOCK_SAMPLES);
        // A partial block is buffered...
        let (consumed, pkt) = p.parse(&stream[72..80]).unwrap();
        assert_eq!(consumed, 8);
        assert!(pkt.is_none());
        // ...and completed by the next chunk (8 buffered + 28 new = 36).
        let (consumed, pkt) = p.parse(&stream[80..]).unwrap();
        assert_eq!(consumed, 28);
        assert_eq!(pkt.unwrap().data().len(), 36);
    }

    #[test]
    fn channels_from_context_skip_header_search() {
        let mut p = AdxParser::new().with_channels(1);
        let data = vec![0u8; 36];
        let (consumed, pkt) = p.parse(&data).unwrap();
        assert_eq!(consumed, 18);
        assert_eq!(pkt.unwrap().data().len(), 18);
    }

    #[test]
    fn truncation_never_panics() {
        let mut p = AdxParser::new();
        let mut s = 0xdead_beefu32;
        for len in 0..128usize {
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
    }
}
