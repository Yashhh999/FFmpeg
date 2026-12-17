//! ADX encoder - literal port of `libavcodec/adxenc.c` (release/9.1).
//!
//! Pairs with the ADX decoder in [`crate::adx`]. The encoder writes the
//! 36-byte CRI ADX header (including the `(c)CRI` copyright signature at
//! the offset announced in the header) on the first packet and appends the
//! 18-byte end-of-stream marker on flush (`AV_CODEC_CAP_DELAY` /
//! `FF_CODEC_CAP_EOF_FLUSH`). The `adx` muxer later patches the total
//! sample count field (header offset 12) in its trailer; the encoder
//! itself writes 0 there, exactly like upstream.
//!
//! Input is `AV_SAMPLE_FMT_S16` interleaved PCM. Like the generic
//! `encode.c` audio FIFO, [`AdxEncoder::send_frame`] buffers input into
//! 32-sample blocks and pads the trailing partial block with silence on
//! flush (the upstream encoder has no `AV_CODEC_CAP_SMALL_LAST_FRAME`).

use crate::adx::calculate_coeffs;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_ADX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, AVRational,
};
use std::collections::VecDeque;

const COEFF_BITS: i32 = 12;
/// Bytes per (scale + 32 nibbles) block.
pub const ADX_BLOCK_SIZE: usize = 18;
/// Samples per channel per block.
pub const ADX_BLOCK_SAMPLES: usize = 32;
const HEADER_SIZE: usize = 36;
const MAX_CHANNELS: usize = 6;

/// `ROUNDED_DIV(a, b)`, `b > 0`.
#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    (if a >= 0 { a + (b >> 1) } else { a - (b >> 1) }) / b
}

/// `av_clip_intp2(a, p)`.
#[inline]
fn av_clip_intp2(a: i32, p: i32) -> i32 {
    if (a as u32).wrapping_add(1u32 << p) & !((2u32 << p) - 1) != 0 {
        (a >> 31) ^ ((1 << p) - 1)
    } else {
        a
    }
}

/// `adx_encode`: one 18-byte block for one channel.
fn adx_encode(coeff: &[i32; 2], adx: &mut [u8], wav: &[i16], prev: &mut [i32; 2], channels: usize) {
    let mut s1 = prev[0];
    let mut s2 = prev[1];
    let mut max = 0i32;
    let mut min = 0i32;

    let mut i = 0usize;
    for _j in 0..32 {
        let s0 = i32::from(wav[i]);
        let d = s0.wrapping_add(
            (-coeff[0])
                .wrapping_mul(s1)
                .wrapping_sub(coeff[1].wrapping_mul(s2))
                >> COEFF_BITS,
        );
        if max < d {
            max = d;
        }
        if min > d {
            min = d;
        }
        s2 = s1;
        s1 = s0;
        i += channels;
    }

    if max == 0 && min == 0 {
        prev[0] = s1;
        prev[1] = s2;
        adx[..ADX_BLOCK_SIZE].fill(0);
        return;
    }

    let mut scale = if max / 7 > -min / 8 {
        max / 7
    } else {
        -min / 8
    };
    if scale == 0 {
        scale = 1;
    }

    adx[0] = (scale >> 8) as u8; // AV_WB16
    adx[1] = scale as u8;

    let mut pb = PutBitContext::with_capacity(16);

    s1 = prev[0];
    s2 = prev[1];
    i = 0;
    for _j in 0..32 {
        let d = i32::from(wav[i]).wrapping_add(
            (-coeff[0])
                .wrapping_mul(s1)
                .wrapping_sub(coeff[1].wrapping_mul(s2))
                >> COEFF_BITS,
        );
        let d = av_clip_intp2(rounded_div(d, scale), 3);

        pb.put_bits(4, u64::from((d & 0xF) as u32)); // put_sbits

        let s0 = d.wrapping_mul(scale).wrapping_add(
            coeff[0]
                .wrapping_mul(s1)
                .wrapping_add(coeff[1].wrapping_mul(s2))
                >> COEFF_BITS,
        );
        s2 = s1;
        s1 = s0;
        i += channels;
    }
    prev[0] = s1;
    prev[1] = s2;

    pb.flush_put_bits();
    let written = pb.output();
    let n = written.len().min(16);
    adx[2..2 + n].copy_from_slice(&written[..n]);
}

/// Encoder options (`ADXContext` knobs; upstream has no AVOptions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdxEncoderOptions {
    /// Low-pass cutoff frequency used to derive the LPC coefficients
    /// (upstream hardcodes 500 in `adx_encode_init`).
    pub cutoff: i32,
}

impl Default for AdxEncoderOptions {
    fn default() -> Self {
        Self { cutoff: 500 }
    }
}

impl AdxEncoderOptions {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// ADX encoder (`ff_adpcm_adx_encoder`).
pub struct AdxEncoder {
    options: AdxEncoderOptions,
    channels: usize,
    sample_rate: i32,
    prev: [[i32; 2]; MAX_CHANNELS],
    header_parsed: bool,
    eof: bool,
    coeff: [i32; 2],
    fifo: Vec<i16>,
    emitted_samples: u64,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for AdxEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AdxEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(AdxEncoderOptions::default())
    }

    #[must_use]
    pub fn with_options(options: AdxEncoderOptions) -> Self {
        Self {
            options,
            channels: 0,
            sample_rate: 0,
            prev: [[0; 2]; MAX_CHANNELS],
            header_parsed: false,
            eof: false,
            coeff: [0; 2],
            fifo: Vec::new(),
            emitted_samples: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `adx_encode_header`: the 36-byte CRI ADX header.
    fn encode_header(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(HEADER_SIZE);
        buf.extend_from_slice(&0x8000u16.to_be_bytes()); // header signature
        buf.extend_from_slice(&((HEADER_SIZE - 4) as u16).to_be_bytes()); // copyright offset
        buf.push(3); // encoding
        buf.push(ADX_BLOCK_SIZE as u8); // block size
        buf.push(4); // sample size
        buf.push(self.channels as u8); // channels
        buf.extend_from_slice(&(self.sample_rate as u32).to_be_bytes()); // sample rate
        buf.extend_from_slice(&0u32.to_be_bytes()); // total sample count
        buf.extend_from_slice(&(self.options.cutoff as u16).to_be_bytes()); // cutoff frequency
        buf.push(3); // version
        buf.push(0); // flags
        buf.extend_from_slice(&0u32.to_be_bytes()); // unknown
        buf.extend_from_slice(&0u32.to_be_bytes()); // loop enabled
        buf.extend_from_slice(&0u16.to_be_bytes()); // padding
        buf.extend_from_slice(b"(c)CRI"); // copyright signature
        debug_assert_eq!(buf.len(), HEADER_SIZE);
        buf
    }

    /// `adx_encode_frame` for one 32-sample block.
    fn encode_frame(&mut self, samples: &[i16]) {
        let mut data = Vec::with_capacity(ADX_BLOCK_SIZE * self.channels);
        if !self.header_parsed {
            data.extend_from_slice(&self.encode_header());
            self.header_parsed = true;
        }
        for ch in 0..self.channels {
            let mut block = [0u8; ADX_BLOCK_SIZE];
            adx_encode(
                &self.coeff,
                &mut block,
                &samples[ch..],
                &mut self.prev[ch],
                self.channels,
            );
            data.extend_from_slice(&block);
        }
        let mut pkt = AVPacket::new(&data);
        pkt.pts = self.emitted_samples as i64;
        pkt.dts = pkt.pts;
        pkt.duration = ADX_BLOCK_SAMPLES as i64;
        pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
        self.emitted_samples += ADX_BLOCK_SAMPLES as u64;
        self.queue.push_back(pkt);
    }

    fn drain_blocks(&mut self) {
        let need = ADX_BLOCK_SAMPLES * self.channels;
        if need == 0 {
            return;
        }
        while self.fifo.len() >= need {
            let block: Vec<i16> = self.fifo.drain(..need).collect();
            self.encode_frame(&block);
        }
    }
}

impl Encoder for AdxEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if !(1..=2).contains(&channels) {
            return Err(-22);
        }
        if par.sample_rate <= 0 {
            return Err(-22);
        }
        if par.format >= 0 && par.format != AV_SAMPLE_FMT_S16 {
            return Err(-22);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.prev = [[0; 2]; MAX_CHANNELS];
        self.header_parsed = false;
        self.eof = false;
        calculate_coeffs(
            self.options.cutoff,
            par.sample_rate,
            COEFF_BITS,
            &mut self.coeff,
        );
        self.fifo.clear();
        self.queue.clear();
        self.emitted_samples = 0;
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.eof {
                    return Ok(());
                }
                // encode.c pads the trailing partial frame with silence.
                let need = ADX_BLOCK_SAMPLES * self.channels;
                if need > 0 && !self.fifo.is_empty() {
                    let rem = self.fifo.len() % need;
                    if rem != 0 {
                        self.fifo.resize(self.fifo.len() + (need - rem), 0);
                    }
                    self.drain_blocks();
                }
                // NULL frame: 18-byte end-of-stream marker.
                let mut data = [0u8; ADX_BLOCK_SIZE];
                data[0..2].copy_from_slice(&0x8001u16.to_be_bytes());
                data[2..4].copy_from_slice(&0x000Eu16.to_be_bytes());
                let mut pkt = AVPacket::new(&data);
                pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
                self.queue.push_back(pkt);
                self.eof = true;
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.eof {
                    return Err(AVERROR_EOF);
                }
                if f.format != AV_SAMPLE_FMT_S16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let plane = f.plane(0);
                self.fifo.extend(
                    plane
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]])),
                );
                self.drain_blocks();
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ADPCM_ADX
    }

    fn name(&self) -> &'static str {
        "adpcm_adx"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn par(channels: i32, sample_rate: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(1, AV_CODEC_ID_ADPCM_ADX);
        p.sample_rate = sample_rate;
        p.format = AV_SAMPLE_FMT_S16;
        p.ch_layout = ChannelLayout {
            mask: if channels == 2 { 0x3 } else { 0x4 },
            nb_channels: channels,
        };
        p
    }

    #[test]
    fn rejects_more_than_two_channels() {
        let mut e = AdxEncoder::new();
        let mut p = par(1, 44100);
        p.ch_layout = ChannelLayout {
            mask: 0x7,
            nb_channels: 3,
        };
        assert_eq!(e.open(&p).unwrap_err(), -22);
    }

    #[test]
    fn header_and_eof_marker() {
        let mut e = AdxEncoder::new();
        e.open(&par(1, 44100)).unwrap();
        // one full block
        let pcm = [0i16; 32];
        let bytes: Vec<u8> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
        e.send_frame(Some(&frame_from(&bytes, 1, 44100))).unwrap();
        let pkt = e.receive_packet().unwrap();
        assert_eq!(pkt.data().len(), HEADER_SIZE + ADX_BLOCK_SIZE);
        assert_eq!(&pkt.data()[30..36], b"(c)CRI");
        assert_eq!(
            u16::from_be_bytes([pkt.data()[2], pkt.data()[3]]) as usize + 4,
            HEADER_SIZE
        );
        // flush: 18-byte EOF marker
        e.send_frame(None).unwrap();
        let pkt = e.receive_packet().unwrap();
        assert_eq!(
            pkt.data(),
            &[
                0x80, 0x01, 0x00, 0x0E, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ]
        );
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    fn frame_from(pcm: &[u8], channels: i32, sample_rate: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.nb_samples = (pcm.len() / (2 * channels as usize)) as i32;
        f.channels = channels;
        f.sample_rate = sample_rate;
        f.linesize[0] = pcm.len() as i32;
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(pcm));
        f
    }
}
