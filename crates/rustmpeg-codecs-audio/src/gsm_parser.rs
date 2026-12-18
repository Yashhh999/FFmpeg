//! GSM parser — literal port of `libavcodec/gsm_parser.c`.
//!
//! Splits a GSM 06.10 (33-byte) or Microsoft GSM (65-byte, or
//! `block_align`) stream into individual blocks. The parser reports the
//! decoder frame duration: 160 samples for GSM, 320 for MS-GSM.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::match_same_arms
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_GSM, AV_CODEC_ID_GSM_MS};
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `GSM_BLOCK_SIZE` (`gsm.h`).
const GSM_BLOCK_SIZE: i32 = 33;
/// `GSM_MS_BLOCK_SIZE` (`gsm.h`).
const GSM_MS_BLOCK_SIZE: i32 = 65;
/// `GSM_FRAME_SIZE` (`gsm.h`): 160 samples.
const GSM_FRAME_SIZE: i32 = 160;

/// GSM parser (`gsm_parser.c`).
#[derive(Debug)]
pub struct GsmParser {
    pc: ParseContext,
    block_size: i32,
    duration: i32,
    remaining: i32,
    codec_id: i32,
    block_align: i32,
    /// `s1->duration` of the last emitted packet.
    pub last_duration: i32,
}

impl GsmParser {
    /// Create a parser for `codec_id` (`AV_CODEC_ID_GSM` or
    /// `AV_CODEC_ID_GSM_MS`).
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            pc: ParseContext::new(),
            block_size: 0,
            duration: 0,
            remaining: 0,
            codec_id,
            block_align: 0,
            last_duration: 0,
        }
    }

    /// Set `avctx->block_align` (MS-GSM uses it as the block size).
    #[must_use]
    pub fn with_block_align(mut self, block_align: i32) -> Self {
        self.block_align = block_align;
        self
    }
}

impl Parser for GsmParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.block_size == 0 {
            match self.codec_id {
                AV_CODEC_ID_GSM => {
                    self.block_size = GSM_BLOCK_SIZE;
                    self.duration = GSM_FRAME_SIZE;
                }
                AV_CODEC_ID_GSM_MS => {
                    self.block_size = if self.block_align != 0 {
                        self.block_align
                    } else {
                        GSM_MS_BLOCK_SIZE
                    };
                    self.duration = GSM_FRAME_SIZE * 2;
                }
                // C: av_assert0(0). Never panic in the safe layer.
                _ => {
                    self.block_size = GSM_BLOCK_SIZE;
                    self.duration = GSM_FRAME_SIZE;
                }
            }
        }

        let next;
        if self.remaining == 0 {
            self.remaining = self.block_size;
        }
        if self.remaining <= data.len() as i32 {
            next = self.remaining;
            self.remaining = 0;
        } else {
            next = END_NOT_FOUND;
            self.remaining -= data.len() as i32;
        }

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if frame.is_empty() {
                    return Ok((0, None));
                }
                self.last_duration = self.duration;
                Ok((next.max(0) as usize, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drive(p: &mut GsmParser, data: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < data.len() {
            let (consumed, pkt) = p.parse(&data[pos..]).unwrap();
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            assert!(consumed > 0);
            pos += consumed;
        }
        while let Some(pkt) = p.parse(&[]).unwrap().1 {
            out.push(pkt.data().to_vec());
        }
        out
    }

    #[test]
    fn splits_msgsm_into_65_byte_blocks() {
        let data: Vec<u8> = (0..(65 * 4)).map(|i| (i * 7) as u8).collect();
        let mut p = GsmParser::new(AV_CODEC_ID_GSM_MS);
        let pkts = drive(&mut p, &data);
        assert_eq!(pkts.len(), 4);
        assert!(pkts.iter().all(|p| p.len() == 65));
        assert_eq!(pkts.concat(), data);
        assert_eq!(p.last_duration, 320);
    }

    #[test]
    fn block_align_overrides_block_size() {
        let data: Vec<u8> = (0..41 * 3).map(|i| i as u8).collect();
        let mut p = GsmParser::new(AV_CODEC_ID_GSM_MS).with_block_align(41);
        let pkts = drive(&mut p, &data);
        assert_eq!(pkts.len(), 3);
        assert!(pkts.iter().all(|p| p.len() == 41));
    }

    #[test]
    fn plain_gsm_is_33_bytes() {
        let data: Vec<u8> = (0..33 * 2).map(|i| i as u8).collect();
        let mut p = GsmParser::new(AV_CODEC_ID_GSM);
        let pkts = drive(&mut p, &data);
        assert_eq!(pkts.len(), 2);
        assert_eq!(p.last_duration, 160);
    }

    #[test]
    fn truncation_never_panics() {
        for codec in [AV_CODEC_ID_GSM, AV_CODEC_ID_GSM_MS] {
            let mut p = GsmParser::new(codec);
            let mut s = 0x1234_5678u32;
            for len in 0..200usize {
                let junk: Vec<u8> = (0..len)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 17;
                        s ^= s << 5;
                        s as u8
                    })
                    .collect();
                let _ = p.parse(&junk).unwrap();
            }
            let _ = p.parse(&[]).unwrap();
        }
    }
}
