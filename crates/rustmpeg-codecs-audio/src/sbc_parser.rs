//! SBC parser — literal port of `libavcodec/sbc_parser.c`.
//!
//! The parser derives the frame length from the 3-byte SBC header (or the
//! mSBC syncword) and re-frames an arbitrary byte stream into whole SBC
//! frames, updating the side info a demuxer would put in `AVCodecContext`
//! (sample rate, channel count, frame size, duration). The `ParseContext`
//! buffering is the shared [`crate::parse_context`] port of
//! `ff_combine_frame`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SBC;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `SBC_SYNCWORD` (`sbc.h`).
const SBC_SYNCWORD: u8 = 0x9C;
/// `MSBC_SYNCWORD` (`sbc.h`).
const MSBC_SYNCWORD: u8 = 0xAD;

/// `SBC_MODE_MONO` / `SBC_MODE_DUAL_CHANNEL` / `SBC_MODE_JOINT_STEREO`.
const SBC_MODE_MONO: i32 = 0x00;
const SBC_MODE_DUAL_CHANNEL: i32 = 0x01;
const SBC_MODE_JOINT_STEREO: i32 = 0x03;

/// `sample_rates[4]` in `sbc_parse_header`.
const SAMPLE_RATES: [i32; 4] = [16000, 32000, 44100, 48000];

/// The `AVCodecContext` fields `sbc_parse_header` writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SbcHeaderInfo {
    /// `avctx->sample_rate`.
    pub sample_rate: i32,
    /// `avctx->ch_layout.nb_channels`.
    pub channels: i32,
    /// `avctx->frame_size`.
    pub frame_size: i32,
    /// `s->duration`.
    pub duration: i32,
}

/// SBC parser (`sbc_parser.c`).
#[derive(Debug)]
pub struct SbcParser {
    pc: ParseContext,
    header: [u8; 3],
    header_size: usize,
    buffered_size: usize,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
    /// The `AVCodecContext` side info the C parser updates.
    pub info: SbcHeaderInfo,
}

impl Default for SbcParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SbcParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            header: [0; 3],
            header_size: 0,
            buffered_size: 0,
            complete_frames: false,
            info: SbcHeaderInfo::default(),
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// `sbc_parse_header`: returns the frame length, `-1` for short input or
    /// `-2` for a bad syncword (the mSBC branch returns the fixed 57).
    fn parse_header(&mut self, data: &[u8]) -> i32 {
        if data.len() < 3 {
            return -1;
        }

        if data[0] == MSBC_SYNCWORD && data[1] == 0 && data[2] == 0 {
            self.info.channels = 1;
            self.info.sample_rate = 16000;
            self.info.frame_size = 120;
            self.info.duration = 120;
            return 57;
        }

        if data[0] != SBC_SYNCWORD {
            return -2;
        }

        let sr = ((data[1] >> 6) & 0x03) as usize;
        let blocks = i32::from(((data[1] >> 4) & 0x03) + 1) << 2;
        let mode = i32::from((data[1] >> 2) & 0x03);
        let subbands = i32::from((data[1] & 0x01) + 1) << 2;
        let bitpool = i32::from(data[2]);

        let channels = if mode == SBC_MODE_MONO { 1 } else { 2 };
        let joint = i32::from(mode == SBC_MODE_JOINT_STEREO);

        let length = 4 + (subbands * channels) / 2
            + ((i32::from(mode == SBC_MODE_DUAL_CHANNEL) + 1) * blocks * bitpool
                + joint * subbands
                + 7)
                / 8;

        self.info.channels = channels;
        self.info.sample_rate = SAMPLE_RATES[sr];
        self.info.frame_size = subbands * blocks;
        self.info.duration = self.info.frame_size;
        length
    }
}

impl Parser for SbcParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            let pkt = if data.is_empty() {
                None
            } else {
                Some(AVPacket::new(data))
            };
            return Ok((data.len(), pkt));
        }

        let mut next;
        if self.header_size > 0 {
            // C: memcpy(pc->header + pc->header_size, buf,
            //          sizeof(pc->header) - pc->header_size);
            // av_parser input is zero padded; missing bytes are zero here.
            let want = 3 - self.header_size;
            let copy = data.len().min(want);
            self.header[self.header_size..self.header_size + copy]
                .copy_from_slice(&data[..copy]);
            for b in &mut self.header[self.header_size + copy..3] {
                *b = 0;
            }
            let header = self.header;
            next = self.parse_header(&header) - self.buffered_size as i32;
            self.header_size = 0;
        } else {
            next = self.parse_header(data);
            if next >= data.len() as i32 {
                next = -1;
            }
        }

        if next < 0 {
            self.header_size = 3.min(data.len());
            self.header[..self.header_size].copy_from_slice(&data[..self.header_size]);
            self.buffered_size = data.len();
            next = END_NOT_FOUND;
        }

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    Ok((consumed, None))
                } else {
                    Ok((consumed, Some(AVPacket::new(&frame))))
                }
            }
            // C returns buf_size (all input consumed into the parse buffer)
            // for both the buffered and the error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SBC
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msbc_header_is_57_bytes() {
        let mut p = SbcParser::new();
        assert_eq!(p.parse_header(&[MSBC_SYNCWORD, 0, 0]), 57);
        assert_eq!(p.info.sample_rate, 16000);
        assert_eq!(p.info.channels, 1);
        assert_eq!(p.info.frame_size, 120);
        assert_eq!(p.info.duration, 120);
    }

    #[test]
    fn plain_sbc_header_length() {
        // 44.1 kHz, 16 blocks, stereo, 8 subbands, bitpool 32:
        // 4 + 8 + ((1*16*32) + 0 + 7)/8 = 76.
        let hdr = [SBC_SYNCWORD, 0b10_11_10_01, 32];
        let mut p = SbcParser::new();
        assert_eq!(p.parse_header(&hdr), 76);
        assert_eq!(p.info.sample_rate, 44100);
        assert_eq!(p.info.channels, 2);
        assert_eq!(p.info.frame_size, 128);

        // Joint stereo adds subbands bits: (16*32 + 8 + 7)/8 = 65 -> 77.
        let hdr = [SBC_SYNCWORD, 0b10_11_11_01, 32];
        assert_eq!(p.parse_header(&hdr), 77);
    }

    #[test]
    fn bad_and_short_headers() {
        let mut p = SbcParser::new();
        assert_eq!(p.parse_header(&[]), -1);
        assert_eq!(p.parse_header(&[SBC_SYNCWORD, 0]), -1);
        assert_eq!(p.parse_header(&[0x00, 0, 0]), -2);
    }

    #[test]
    fn parse_stream_in_one_shot() {
        // Two identical 47-byte frames: 44.1 kHz, 4 blocks, stereo, 4
        // subbands? length = 4 + 4 + ((4*bitpool + 0) + 7)/8; pick bitpool 78
        // -> 4 + 4 + 39 = 47.
        let hdr = [SBC_SYNCWORD, 0b10_00_10_00, 78];
        let mut frame = vec![0u8; 47];
        frame[..3].copy_from_slice(&hdr);
        let mut stream = frame.clone();
        stream.extend_from_slice(&frame);

        let mut p = SbcParser::new();
        // 47 < 94: the frame end is inside the buffer, so a packet is emitted.
        let (consumed, pkt) = p.parse(&stream).unwrap();
        assert_eq!(consumed, 47);
        assert_eq!(pkt.unwrap().data(), &frame[..]);
        // The rest is buffered (next >= remaining input length).
        let (consumed, pkt) = p.parse(&stream[47..]).unwrap();
        assert_eq!(consumed, 47);
        assert!(pkt.is_none());
        // EOF flush emits the buffered frame.
        let (_, pkt) = p.parse(&[]).unwrap();
        assert_eq!(pkt.unwrap().data(), &frame[..]);
    }

    #[test]
    fn truncation_never_panics() {
        // Every prefix of a real frame, fed one byte at a time, must not
        // panic (the C memcpy relies on input padding; we zero-fill).
        let hdr = [SBC_SYNCWORD, 0b10_00_10_00, 78];
        let mut frame = vec![0u8; 47];
        frame[..3].copy_from_slice(&hdr);
        for prefix in 0..=frame.len() {
            let mut p = SbcParser::new();
            for &b in &frame[..prefix] {
                let _ = p.parse(&[b]).unwrap();
            }
            let _ = p.parse(&[]).unwrap();
        }
        // Random garbage of many lengths.
        let mut p = SbcParser::new();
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
