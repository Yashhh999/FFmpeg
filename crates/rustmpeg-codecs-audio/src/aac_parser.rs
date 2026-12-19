//! AAC parser - literal port of `libavcodec/aac_parser.c` and the AAC half of
//! `libavcodec/aac_ac3_parser.c`.
//!
//! The parser searches the byte stream for a 7-byte ADTS header (the common
//! `AACAC3ParseContext` sync callback only handles AAC here), then emits whole
//! ADTS frames and updates the side info a demuxer would normally put in
//! `AVCodecContext` (profile, key frame, duration, average bit rate). The
//! buffering itself is the shared [`crate::parse_context`] port of
//! `ff_combine_frame`.
//!
//! No panic paths: the C code reads the ADTS header with implicit input
//! padding, so the Rust port treats missing bytes as zero.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use crate::adts::{ff_adts_header_parse_buf, AacAdtsHeaderInfo, AV_AAC_ADTS_HEADER_SIZE};
use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AAC;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// Divisible by every ADTS sampling rate (`aac_ac3_parser.c`).
const ADTS_RATES_LCM: i64 = 28_224_000;

/// `AV_PROFILE_UNKNOWN`.
pub const AV_PROFILE_UNKNOWN: i32 = -99;

/// The `AVCodecContext`/`AVCodecParserContext` side info the C parser writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AacParserInfo {
    /// `avctx->profile` (only set while it is `AV_PROFILE_UNKNOWN`).
    pub profile: i32,
    /// `s1->key_frame` (-1 = unknown, 1 = ADTS frame found).
    pub key_frame: i32,
    /// `s1->duration`.
    pub duration: i32,
    /// `avctx->bit_rate` after the running average update.
    pub bit_rate: i64,
}

impl Default for AacParserInfo {
    fn default() -> Self {
        Self { profile: AV_PROFILE_UNKNOWN, key_frame: -1, duration: 0, bit_rate: 0 }
    }
}

/// AAC parser (`aac_parser.c` with `ff_aac_ac3_parse`).
#[derive(Debug)]
pub struct AacParser {
    pc: ParseContext,
    /// `AACAC3ParseContext.state`.
    state: u64,
    /// `AACAC3ParseContext.remaining_size`.
    remaining_size: i32,
    /// `AACAC3ParseContext.need_next_header`.
    need_next_header: bool,
    /// `AACAC3ParseContext.header_size` (`AV_AAC_ADTS_HEADER_SIZE`).
    header_size: i32,
    /// `AACAC3ParseContext.frame_number`.
    frame_number: i32,
    /// `AACAC3ParseContext.duration_rem`.
    duration_rem: i64,
    /// `AACAC3ParseContext.spliced`.
    spliced: bool,
    /// `avctx->sample_rate` (used by `set_spliced_adts_duration`).
    sample_rate: i32,
    /// `avctx->frame_size` (used by `set_spliced_adts_duration`).
    frame_size: i32,
    /// `avctx->bit_rate` (running average).
    bit_rate: i64,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
    /// Observable side info.
    pub info: AacParserInfo,
}

impl Default for AacParser {
    fn default() -> Self {
        Self::new()
    }
}

impl AacParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            state: 0,
            remaining_size: 0,
            need_next_header: false,
            header_size: AV_AAC_ADTS_HEADER_SIZE as i32,
            frame_number: 0,
            duration_rem: 0,
            spliced: false,
            sample_rate: 0,
            frame_size: 0,
            bit_rate: 0,
            complete_frames: false,
            info: AacParserInfo { key_frame: -1, ..Default::default() },
        }
    }

    /// Configure the `AVCodecContext` fields the C parser reads.
    #[must_use]
    pub fn with_stream_info(mut self, sample_rate: i32, frame_size: i32) -> Self {
        self.sample_rate = sample_rate;
        self.frame_size = frame_size;
        self
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// `aac_sync`: recognise an ADTS header from the last 8 bytes (`state` in
    /// MSB order). Returns the frame size in bytes, 0 if there is no header.
    fn aac_sync(state: u64, need_next_header: &mut bool, new_frame_start: &mut bool) -> i32 {
        let tmp = state.to_be_bytes();
        let mut hdr = AacAdtsHeaderInfo::default();
        let size = ff_adts_header_parse_buf(&tmp[8 - AV_AAC_ADTS_HEADER_SIZE..], &mut hdr);
        if size < 0 {
            return 0;
        }
        // aac_parser.c hardcodes these for ADTS.
        *need_next_header = false;
        *new_frame_start = true;
        hdr.frame_length as i32
    }

    /// `set_spliced_adts_duration`.
    fn set_spliced_adts_duration(&mut self, hdr: &AacAdtsHeaderInfo) {
        if self.frame_size <= 0 || self.sample_rate <= 0 {
            return;
        }
        let mut num = i64::from(hdr.samples) * i64::from(self.sample_rate);
        let mismatch = num / i64::from(hdr.num_aac_frames.max(1))
            != i64::from(self.frame_size) * i64::from(hdr.sample_rate);
        if mismatch {
            num = num * (ADTS_RATES_LCM / i64::from(hdr.sample_rate)) + self.duration_rem;
            self.info.duration = (num / ADTS_RATES_LCM) as i32;
            self.duration_rem = num % ADTS_RATES_LCM;
        } else {
            self.info.duration = 0;
        }
        self.spliced = mismatch;
    }

    /// The AAC half of `ff_aac_ac3_parse`'s `got_frame` block.
    fn update_side_info(&mut self, buf: &[u8]) {
        if buf.len() < AV_AAC_ADTS_HEADER_SIZE {
            return;
        }
        let mut hdr = AacAdtsHeaderInfo::default();
        if ff_adts_header_parse_buf(buf, &mut hdr) < 0 {
            return;
        }
        if self.info.profile == AV_PROFILE_UNKNOWN {
            self.info.profile = i32::from(hdr.object_type) - 1;
        }
        self.info.key_frame = 1;
        self.set_spliced_adts_duration(&hdr);
        let bit_rate = i64::from(hdr.bit_rate);
        self.frame_number += 1;
        self.bit_rate += (bit_rate - self.bit_rate) / i64::from(self.frame_number);
        self.info.bit_rate = self.bit_rate;
    }
}

impl Parser for AacParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let input_len = data.len();
        let mut got_frame = false;
        let mut i: i32;

        self.info.key_frame = -1;

        if self.complete_frames {
            i = input_len as i32;
            got_frame = true;
        } else {
            'get_next: loop {
                i = END_NOT_FOUND;
                if self.remaining_size <= input_len as i32 {
                    if self.remaining_size != 0 && !self.need_next_header {
                        i = self.remaining_size;
                        self.remaining_size = 0;
                        got_frame = true;
                    } else {
                        let mut len = 0i32;
                        let mut new_frame_start = false;
                        i = self.remaining_size;
                        while i < input_len as i32 {
                            self.state = (self.state << 8).wrapping_add(u64::from(data[i as usize]));
                            let mut need_next_header = false;
                            len = Self::aac_sync(
                                self.state,
                                &mut need_next_header,
                                &mut new_frame_start,
                            );
                            if len != 0 {
                                self.need_next_header = need_next_header;
                                break;
                            }
                            i += 1;
                        }
                        if len <= 0 {
                            i = END_NOT_FOUND;
                        } else {
                            got_frame = true;
                            self.state = 0;
                            i -= self.header_size - 1;
                            self.remaining_size = len;
                            if !new_frame_start || self.pc.index() as i64 + i64::from(i) <= 0 {
                                self.remaining_size += i;
                                continue 'get_next;
                            } else if i < 0 {
                                self.remaining_size += i;
                            }
                        }
                    }
                }

                match self.pc.combine_frame(i, data) {
                    CombineResult::Frame(packet) => {
                        if got_frame {
                            self.update_side_info(&packet);
                        }
                        let consumed = i.max(0) as usize;
                        if packet.is_empty() {
                            return Ok((consumed, None));
                        }
                        return Ok((consumed, Some(AVPacket::new(&packet))));
                    }
                    CombineResult::Buffered | CombineResult::Error(_) => {
                        // C: s->remaining_size -= FFMIN(s->remaining_size, buf_size);
                        self.remaining_size -= self.remaining_size.min(input_len as i32);
                        return Ok((input_len, None));
                    }
                }
            }
        }

        match self.pc.combine_frame(i, data) {
            CombineResult::Frame(packet) => {
                if got_frame {
                    self.update_side_info(&packet);
                }
                let consumed = i.max(0) as usize;
                if packet.is_empty() {
                    Ok((consumed, None))
                } else {
                    Ok((consumed, Some(AVPacket::new(&packet))))
                }
            }
            CombineResult::Buffered | CombineResult::Error(_) => Ok((input_len, None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AAC
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adts_header(payload: usize, sr_index: u8, channels: u8) -> [u8; 7] {
        let len = payload + 7;
        [
            0xFF,
            0xF1,
            ((1 & 0x1) << 3) | (sr_index & 0xF) >> 1,
            ((sr_index & 0x1) << 7) | ((channels & 0x7) << 3) | ((len >> 11) & 0x3) as u8,
            (len >> 3) as u8,
            (((len & 0x7) as u8) << 5) | 0x1F,
            0xFC,
        ]
    }

    #[test]
    fn splits_two_adts_frames() {
        let mut f1 = adts_header(20, 4, 2).to_vec();
        f1.extend_from_slice(&[0xAA; 20]);
        let mut f2 = adts_header(10, 4, 2).to_vec();
        f2.extend_from_slice(&[0xBB; 10]);
        let stream = [f1.clone(), f2.clone()].concat();

        let mut p = AacParser::new();
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < stream.len() {
            let (consumed, pkt) = p.parse(&stream[pos..]).unwrap();
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            if consumed == 0 {
                break;
            }
            pos += consumed;
        }
        assert_eq!(out, vec![f1, f2]);
    }

    #[test]
    fn truncation_never_panics() {
        let hdr = adts_header(20, 4, 2);
        for n in 0..=hdr.len() {
            let mut p = AacParser::new();
            let _ = p.parse(&hdr[..n]).unwrap();
            let _ = p.parse(&[]).unwrap();
        }
        let mut p = AacParser::new();
        let mut s = 0x1234_5678u32;
        for len in 0..64usize {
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
    }
}
