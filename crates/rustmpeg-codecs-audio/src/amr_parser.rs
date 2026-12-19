//! AMR parser - literal port of `libavcodec/amr_parser.c`.
//!
//! Splits an AMR-NB / AMR-WB byte stream into individual frame blocks using
//! the packed frame-size tables, tracking the channel interleave for
//! multi-channel streams. Buffering is the shared [`crate::parse_context`]
//! port of `ff_combine_frame`.
//!
//! The C code reads `buf[offset]` before checking `offset` against the buffer
//! size (the caller guarantees `AV_INPUT_BUFFER_PADDING_SIZE`); the Rust port
//! treats missing bytes as zero and never panics.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AMR_NB;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

const AMRNB_PACKED_SIZE: [u8; 16] =
    [13, 14, 16, 18, 20, 21, 27, 32, 6, 1, 1, 1, 1, 1, 1, 1];
const AMRWB_PACKED_SIZE: [u8; 16] =
    [18, 24, 33, 37, 41, 47, 51, 59, 61, 6, 1, 1, 1, 1, 1, 1];

/// Observable `AVCodecContext`/`AVCodecParserContext` side info.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AmrParserInfo {
    /// `avctx->bit_rate`.
    pub bit_rate: i64,
    /// `s1->duration` (160 for AMR-NB, 320 for AMR-WB).
    pub duration: i32,
}

/// AMR parser (`amr_parser.c`).
#[derive(Debug)]
pub struct AmrParser {
    pc: ParseContext,
    cumulated_size: u64,
    block_count: u64,
    current_channel: i32,
    remaining: i32,
    channels: i32,
    /// `AV_CODEC_ID_AMR_NB` or `AV_CODEC_ID_AMR_WB`.
    codec_id: i32,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
    /// Observable side info.
    pub info: AmrParserInfo,
}

impl AmrParser {
    /// `channels` is `avctx->ch_layout.nb_channels`; `codec_id` selects the
    /// packed-size table.
    #[must_use]
    pub fn new(codec_id: i32, channels: i32) -> Self {
        Self {
            pc: ParseContext::new(),
            cumulated_size: 0,
            block_count: 0,
            current_channel: 0,
            remaining: -1,
            channels,
            codec_id,
            complete_frames: false,
            info: AmrParserInfo::default(),
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    fn packed_size(&self, mode: usize) -> i32 {
        if self.codec_id == AV_CODEC_ID_AMR_NB {
            i32::from(AMRNB_PACKED_SIZE[mode & 0xF])
        } else {
            i32::from(AMRWB_PACKED_SIZE[mode & 0xF])
        }
    }
}

impl Parser for AmrParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let input_len = data.len();
        let channels = self.channels.max(1);
        let mut next = END_NOT_FOUND;

        if self.complete_frames {
            next = input_len as i32;
        } else {
            let mut offset = 0i32;
            let mut ch = self.current_channel;
            while ch < channels {
                if self.remaining >= 0 {
                    next = self.remaining;
                } else {
                    // C reads buf[offset] with caller-provided padding.
                    let byte = data.get(offset as usize).copied().unwrap_or(0);
                    let mode = usize::from((byte >> 3) & 0x0F);
                    next = self.packed_size(mode);
                }

                offset += next;
                if offset > input_len as i32
                    || (offset == input_len as i32 && ch + 1 < channels)
                {
                    self.remaining = offset - input_len as i32;
                    next = END_NOT_FOUND;
                    break;
                }
                self.remaining = -1;
                ch += 1;
            }

            self.current_channel = ch % channels;
            if self.remaining < 0 {
                next = offset;
            }

            match self.pc.combine_frame(next, data) {
                CombineResult::Frame(packet) => {
                    if next != END_NOT_FOUND && self.cumulated_size <= u64::MAX - packet.len() as u64
                    {
                        self.cumulated_size += packet.len() as u64;
                        self.block_count += 1;
                        self.info.bit_rate =
                            (self.cumulated_size / self.block_count) as i64 * 8 * 50;
                    }
                    self.info.duration =
                        if self.codec_id == AV_CODEC_ID_AMR_NB { 160 } else { 320 };
                    let consumed = next.max(0) as usize;
                    if packet.is_empty() {
                        return Ok((consumed, None));
                    }
                    return Ok((consumed, Some(AVPacket::new(&packet))));
                }
                CombineResult::Buffered | CombineResult::Error(_) => {
                    return Ok((input_len, None))
                }
            }
        }

        // PARSER_FLAG_COMPLETE_FRAMES path.
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(packet) => {
                self.info.duration =
                    if self.codec_id == AV_CODEC_ID_AMR_NB { 160 } else { 320 };
                if packet.is_empty() {
                    Ok((next.max(0) as usize, None))
                } else {
                    Ok((next.max(0) as usize, Some(AVPacket::new(&packet))))
                }
            }
            CombineResult::Buffered | CombineResult::Error(_) => Ok((input_len, None)),
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AMR_WB;

    #[test]
    fn splits_amr_wb_blocks() {
        // mode 8 (AMR-WB 23.85 kbit/s) is 61 bytes; 3 blocks.
        let mut stream = vec![0x08 << 3];
        stream.extend(std::iter::repeat(0xAA).take(60));
        stream.extend(vec![0x08 << 3]);
        stream.extend(std::iter::repeat(0xBB).take(60));
        stream.extend(vec![0x08 << 3]);
        stream.extend(std::iter::repeat(0xCC).take(60));

        let mut p = AmrParser::new(AV_CODEC_ID_AMR_WB, 1);
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < stream.len() {
            let (consumed, pkt) = p.parse(&stream[pos..]).unwrap();
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            assert!(consumed > 0);
            pos += consumed;
        }
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].len(), 61);
    }

    #[test]
    fn truncation_never_panics() {
        let mut p = AmrParser::new(AV_CODEC_ID_AMR_WB, 2);
        let mut s = 0x1234_5678u32;
        for len in 0..200usize {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            let _ = p.parse(&data);
        }
        let _ = p.parse(&[]);
    }
}
