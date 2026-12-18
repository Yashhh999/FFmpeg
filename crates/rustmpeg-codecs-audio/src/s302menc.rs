//! SMPTE 302M encoder - literal port of `libavcodec/s302menc.c`.
//!
//! Pairs with the decoder in [`crate::s302m`]. Each frame becomes one AES3
//! packet: a 4-byte header (payload size, channel-pair count, sample depth)
//! followed by bit-reversed samples, two channels at a time. The VUCF bit of
//! the third byte marks every 192nd sample (framing index), so the encoder is
//! stateful across frames.
//!
//! Input is packed `s16` or `s32` (the latter carries 20 or 24 valid bits in
//! the high bits, selected by `bits_per_raw_sample` exactly like the C
//! `s302m_encode_init()`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_same_then_else
)]

use crate::s302m::FF_REVERSE;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_S302M;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AES3_HEADER_LEN`.
const AES3_HEADER_LEN: usize = 4;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `ff_s302m_encoder`.
pub struct S302mEncoder {
    /// `S302MEncContext.framing_index`: set for even channels on multiples of
    /// 192 samples.
    framing_index: u32,
    bits_per_raw_sample: i32,
    sample_fmt: i32,
    nb_channels: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for S302mEncoder {
    fn default() -> Self {
        Self {
            framing_index: 0,
            bits_per_raw_sample: 0,
            sample_fmt: -1,
            nb_channels: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl S302mEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `s302m_encode_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.nb_channels = par.ch_layout.nb_channels;
        if self.nb_channels & 1 != 0 || self.nb_channels > 8 {
            return Err(AVERROR_EINVAL);
        }
        self.sample_fmt = par.format;
        match par.format {
            AV_SAMPLE_FMT_S16 => self.bits_per_raw_sample = 16,
            AV_SAMPLE_FMT_S32 => {
                let mut b = par.bits_per_raw_sample;
                if b > 20 {
                    b = 24;
                } else if b == 0 {
                    b = 24;
                } else if b <= 20 {
                    b = 20;
                }
                self.bits_per_raw_sample = b;
            }
            // The C codec only advertises S16/S32; avcodec_open2 rejects the
            // rest before init runs.
            _ => return Err(AVERROR_EINVAL),
        }
        self.framing_index = 0;
        Ok(())
    }

    /// `s302m_encode2_frame()`.
    fn encode(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        let nb_channels = self.nb_channels as usize;
        let payload_bits = (frame.nb_samples.max(0) as u64)
            * nb_channels as u64
            * (self.bits_per_raw_sample as u64 + 4);
        let buf_size = AES3_HEADER_LEN as u64 + payload_bits / 8;

        if buf_size - AES3_HEADER_LEN as u64 > u64::from(u16::MAX) {
            return Err(AVERROR_EINVAL);
        }
        let buf_size = buf_size as usize;

        // Header: 16 bits payload size, 2 bits channel pairs, 8 bits channel
        // id, 2 bits sample depth, 4 bits alignment (then zero padding).
        let mut pb = PutBitContext::with_capacity(buf_size);
        pb.put_bits(16, (buf_size - AES3_HEADER_LEN) as u64);
        pb.put_bits(2, ((nb_channels as i32 - 2) >> 1) as u64);
        pb.put_bits(8, 0);
        pb.put_bits(2, ((self.bits_per_raw_sample - 16) / 4) as u64);
        pb.put_bits(4, 0);
        pb.flush_put_bits();
        let mut out = pb.output().to_vec();

        let src = frame.plane(0);
        let mut pos = 0usize;
        let read_u32 = |src: &[u8], pos: usize| -> u32 {
            let mut b = [0u8; 4];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = src.get(pos + i).copied().unwrap_or(0);
            }
            u32::from_ne_bytes(b)
        };

        match self.bits_per_raw_sample {
            24 => {
                for _ in 0..frame.nb_samples {
                    let vucf = if self.framing_index == 0 { 0x10 } else { 0 };
                    for _ in 0..(nb_channels / 2) {
                        let s0 = read_u32(src, pos);
                        let s1 = read_u32(src, pos + 4);
                        pos += 8;
                        out.push(FF_REVERSE[((s0 & 0x0000_FF00) >> 8) as usize]);
                        out.push(FF_REVERSE[((s0 & 0x00FF_0000) >> 16) as usize]);
                        out.push(FF_REVERSE[((s0 & 0xFF00_0000) >> 24) as usize]);
                        out.push(FF_REVERSE[((s1 & 0x0000_0F00) >> 4) as usize] | vucf);
                        out.push(FF_REVERSE[((s1 & 0x000F_F000) >> 12) as usize]);
                        out.push(FF_REVERSE[((s1 & 0x0FF0_0000) >> 20) as usize]);
                        out.push(FF_REVERSE[((s1 & 0xF000_0000) >> 28) as usize]);
                    }
                    self.framing_index += 1;
                    if self.framing_index >= 192 {
                        self.framing_index = 0;
                    }
                }
            }
            20 => {
                for _ in 0..frame.nb_samples {
                    let vucf: u32 = if self.framing_index == 0 { 0x80 } else { 0 };
                    for _ in 0..(nb_channels / 2) {
                        let s0 = read_u32(src, pos);
                        let s1 = read_u32(src, pos + 4);
                        pos += 8;
                        out.push(FF_REVERSE[((s0 & 0x000F_F000) >> 12) as usize]);
                        out.push(FF_REVERSE[((s0 & 0x0FF0_0000) >> 20) as usize]);
                        out.push(FF_REVERSE[(((s0 & 0xF000_0000) >> 28) | vucf) as usize]);
                        out.push(FF_REVERSE[((s1 & 0x000F_F000) >> 12) as usize]);
                        out.push(FF_REVERSE[((s1 & 0x0FF0_0000) >> 20) as usize]);
                        out.push(FF_REVERSE[((s1 & 0xF000_0000) >> 28) as usize]);
                    }
                    self.framing_index += 1;
                    if self.framing_index >= 192 {
                        self.framing_index = 0;
                    }
                }
            }
            16 => {
                let read_u16 = |src: &[u8], pos: usize| -> u16 {
                    let mut b = [0u8; 2];
                    for (i, slot) in b.iter_mut().enumerate() {
                        *slot = src.get(pos + i).copied().unwrap_or(0);
                    }
                    u16::from_ne_bytes(b)
                };
                for _ in 0..frame.nb_samples {
                    let vucf = if self.framing_index == 0 { 0x10 } else { 0 };
                    for _ in 0..(nb_channels / 2) {
                        let s0 = read_u16(src, pos);
                        let s1 = read_u16(src, pos + 2);
                        pos += 4;
                        out.push(FF_REVERSE[(s0 & 0xFF) as usize]);
                        out.push(FF_REVERSE[((s0 & 0xFF00) >> 8) as usize]);
                        out.push(FF_REVERSE[((s1 & 0x0F) << 4) as usize] | vucf);
                        out.push(FF_REVERSE[((s1 & 0x0FF0) >> 4) as usize]);
                        out.push(FF_REVERSE[((s1 & 0xF000) >> 12) as usize]);
                    }
                    self.framing_index += 1;
                    if self.framing_index >= 192 {
                        self.framing_index = 0;
                    }
                }
            }
            _ => {}
        }

        Ok(AVPacket::new(&out))
    }
}

impl Encoder for S302mEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode(f)?;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_S302M
    }

    fn name(&self) -> &'static str {
        "s302m"
    }
}
