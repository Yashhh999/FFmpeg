//! FTR Voice decoder - literal port of `libavcodec/ftr.c`.
//!
//! FTR is a thin wrapper around the AAC decoder: one packet carries a
//! concatenation of ADTS AAC subframes, one per channel group. Each subframe
//! is parsed with the shared ADTS header parser, optionally de-obfuscated
//! (when bit 0x20 of the ADTS header's fourth byte is set, five payload bytes
//! are bit-inverted - an involution shared with the encoder), decoded by an
//! independent AAC decoder context and copied into the output frame channel by
//! channel.
//!
//! The codec supports up to 64 channels (`AVCodecContext` limit); one AAC
//! context is kept per output channel, exactly like the C wrapper. Errors
//! mirror the C returns: a truncated packet yields `AVERROR_INVALIDDATA`, a
//! subframe that decodes to `EAGAIN` yields `AVERROR_INVALIDDATA`, and a
//! mismatched sample rate, sample count, sample format or channel overflow is
//! `AVERROR_INVALIDDATA` as well.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::collections::VecDeque;

use crate::aac::AacDecoder;
use crate::adts::{ff_adts_header_parse, AacAdtsHeaderInfo};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FTR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_FLTP,
};

/// `AVERROR(EINVAL)` on the platforms this project targets.
const AVERROR_EINVAL: i32 = -22;

/// `AV_NUM_DATA_POINTERS` (libavutil/frame.h).
const AV_NUM_DATA_POINTERS: usize = 8;

/// FTR Voice decoder (`ftr.c`).
pub struct FtrDecoder {
    /// `aac_avctx[64]` - one AAC decoder context per output channel.
    aac: Vec<AacDecoder>,
    /// `nb_context` / `avctx->ch_layout.nb_channels`.
    channels: i32,
    /// `avctx->sample_rate` (set from the first subframe).
    sample_rate: i32,
    /// Reused packet buffer (`s->packet`).
    packet: Vec<u8>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for FtrDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FtrDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            aac: Vec::new(),
            channels: 0,
            sample_rate: 0,
            packet: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// Write one output plane, routing channels past the first eight into
    /// `extended_buf` (libavutil `extended_data` layout).
    fn set_plane(frame: &mut AVFrame, channel: usize, bytes: &[u8]) {
        let plane = AVBuffer::from_bytes(bytes);
        if channel < AV_NUM_DATA_POINTERS {
            frame.linesize[channel] = bytes.len() as i32;
            frame.buf[channel] = Some(plane);
        } else {
            let ext = channel - AV_NUM_DATA_POINTERS;
            if frame.extended_buf.len() <= ext {
                frame.extended_buf.resize(ext + 1, AVBuffer::new(0));
                frame.extended_data_offset.resize(ext + 1, 0);
            }
            frame.extended_buf[ext] = plane;
        }
    }

    /// `ftr_decode_frame`: decode one FTR packet into a frame.
    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        let mut out = AVFrame::new();
        out.format = AV_SAMPLE_FMT_FLTP;
        out.nb_samples = 0;
        let mut ch_offset = 0usize;

        for i in 0..self.aac.len() {
            if gb.bits_left() < 64 {
                return Err(AVERROR_INVALIDDATA);
            }

            let mut gb2 = gb.clone_ctx();
            let mut hdr_info = AacAdtsHeaderInfo::default();
            let size = ff_adts_header_parse(&mut gb2, &mut hdr_info);
            if size <= 0 || i64::from(size) * 8 > i64::from(gb.bits_left()) {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = size as usize;

            // av_grow_packet + av_packet_make_writable + memcpy.
            if self.packet.len() < size {
                self.packet.resize(size, 0);
            }
            let start = (gb.get_bits_count() >> 3) as usize;
            let end = start.checked_add(size).ok_or(AVERROR_INVALIDDATA)?;
            if end > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.packet[..size].copy_from_slice(&data[start..end]);

            if size > 12 {
                let buf = &mut self.packet[..size];
                if buf[3] & 0x20 != 0 {
                    let tmp = buf[8];
                    buf[9] = !buf[9];
                    buf[11] = !buf[11];
                    buf[12] = !buf[12];
                    buf[8] = !buf[10];
                    buf[10] = !tmp;
                }
            }

            self.aac[i].send_packet(Some(&AVPacket::new(&self.packet[..size])))?;
            let sub = match self.aac[i].receive_frame() {
                Ok(f) => f,
                Err(e) if e == AVERROR_EAGAIN => return Err(AVERROR_INVALIDDATA),
                Err(e) => return Err(e),
            };

            if self.sample_rate == 0 {
                self.sample_rate = sub.sample_rate;
            } else if self.sample_rate != sub.sample_rate {
                return Err(AVERROR_INVALIDDATA);
            }
            out.sample_rate = self.sample_rate;

            let nb_samples = sub.nb_samples;
            if out.nb_samples == 0 {
                out.nb_samples = nb_samples;
            } else if out.nb_samples != nb_samples {
                return Err(AVERROR_INVALIDDATA);
            }

            gb.skip_bits_long((size as i32).wrapping_mul(8));

            let sub_channels = sub.channels.max(0) as usize;
            if ch_offset + sub_channels > self.channels as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            // avctx->sample_fmt == codec_avctx->sample_fmt (always FLTP here).
            if sub.format != out.format {
                return Err(AVERROR_INVALIDDATA);
            }
            for ch in 0..sub_channels {
                Self::set_plane(&mut out, ch_offset + ch, sub.plane(ch));
            }
            ch_offset += sub_channels;
            if ch_offset >= self.channels as usize {
                break;
            }
        }

        out.channels = self.channels;
        let nb_samples = out.nb_samples.max(0) as usize;
        for ch in 0..self.channels as usize {
            if !out.plane_exists(ch) {
                Self::set_plane(&mut out, ch, &vec![0u8; nb_samples * 4]);
            }
        }
        Ok(out)
    }
}

impl Decoder for FtrDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if !(1..=64).contains(&channels) {
            return Err(AVERROR_EINVAL);
        }
        self.channels = channels;
        self.aac = (0..channels).map(|_| AacDecoder::new()).collect();
        let sub_par = AVCodecParameters::new(1, rustmpeg_codec_core::codec_id::AV_CODEC_ID_AAC);
        for dec in &mut self.aac {
            dec.open(&sub_par)?;
        }
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                for dec in &mut self.aac {
                    dec.send_packet(None)?;
                }
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_packet(pkt.data())?;
                self.queue.push_back(frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        for dec in &mut self.aac {
            dec.flush();
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FTR
    }

    fn name(&self) -> &'static str {
        "ftr"
    }
}

/// The decoder is registered under `AV_CODEC_ID_FTR`.
pub const CODEC_ID: i32 = AV_CODEC_ID_FTR;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_channel_counts() {
        let mut d = FtrDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FTR);
        par.ch_layout.nb_channels = 0;
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_EINVAL);
        par.ch_layout.nb_channels = 65;
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn truncated_packet_is_invalid_data() {
        let mut d = FtrDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FTR);
        par.ch_layout.nb_channels = 1;
        d.open(&par).unwrap();
        for n in 0..8 {
            let bytes = vec![0xffu8; n];
            let pkt = AVPacket::new(&bytes);
            assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_INVALIDDATA);
        }
        // A header-only ADTS frame (size 7) has no AAC payload: the inner
        // decoder errors, but never panics.
        let hdr = [0xffu8, 0xf1, 0x50, 0x80, 0x01, 0x1f, 0xfc];
        let pkt = AVPacket::new(&hdr);
        assert!(d.send_packet(Some(&pkt)).is_err());
    }
}
