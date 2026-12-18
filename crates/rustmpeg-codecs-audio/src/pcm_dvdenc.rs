//! PCM DVD encoder - literal port of `libavcodec/pcm-dvdenc.c`.
//!
//! Pairs with the decoder in [`crate::pcm_dvd`]. Each packet is a 3-byte
//! LPCM header (0x0c, packed quantisation/frequency/channel word, 0x80)
//! followed by big-endian samples. `s16` input is written verbatim; `s32`
//! input carries 24 valid bits and is written as groups of four samples
//! (four high half-words, then four low bytes), except for mono where two
//! pairs share one group.
//!
//! `pcm_dvd_encode_init()` is validated by `avcodec_open2()` against the
//! codec descriptors (sample formats, sample rates, channel layouts); this
//! port folds those checks into [`PcmDvdEncoder::open`] and reports
//! `AVERROR(EINVAL)` where upstream would have rejected the parameters before
//! `init()` ran.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unnecessary_wraps
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_DVD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// AV_CH_LAYOUT_* values accepted by the codec descriptor.
const LAYOUT_MONO: u64 = 0x4;
const LAYOUT_STEREO: u64 = 0x3;
const LAYOUT_5POINT1: u64 = 0x60F;
const LAYOUT_7POINT1: u64 = 0x63F;

/// Read a native-endian `u16` from a plane, zero past the end (the C reader
/// trusts the frame allocation; the safe layer zero-fills instead).
fn rd_u16(src: &[u8], pos: usize) -> u16 {
    let mut b = [0u8; 2];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = src.get(pos + i).copied().unwrap_or(0);
    }
    u16::from_ne_bytes(b)
}

/// Read a native-endian `i32` from a plane, zero past the end.
fn rd_i32(src: &[u8], pos: usize) -> i32 {
    let mut b = [0u8; 4];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = src.get(pos + i).copied().unwrap_or(0);
    }
    i32::from_ne_bytes(b)
}

/// `bytestream2_put_be16()`.
fn put_be16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

/// `ff_pcm_dvd_encoder`.
pub struct PcmDvdEncoder {
    /// `PCMDVDContext.header`.
    header: [u8; 3],
    block_size: i32,
    samples_per_block: i32,
    groups_per_block: i32,
    sample_fmt: i32,
    nb_channels: i32,
    frame_size: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for PcmDvdEncoder {
    fn default() -> Self {
        Self {
            header: [0; 3],
            block_size: 0,
            samples_per_block: 0,
            groups_per_block: 0,
            sample_fmt: -1,
            nb_channels: 0,
            frame_size: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PcmDvdEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Frame size the encoder wants per frame (`avctx->frame_size`).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// `pcm_dvd_encode_init()` plus the `avcodec_open2()` descriptor checks.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let freq = match par.sample_rate {
            48000 => 0,
            96000 => 1,
            _ => return Err(AVERROR_EINVAL),
        };
        let (quant, bits) = match par.format {
            AV_SAMPLE_FMT_S16 => (0, 16),
            AV_SAMPLE_FMT_S32 => (2, 24),
            _ => return Err(AVERROR_EINVAL),
        };
        let nb_channels = par.ch_layout.nb_channels;
        match par.ch_layout.mask {
            LAYOUT_MONO | LAYOUT_STEREO | LAYOUT_5POINT1 | LAYOUT_7POINT1 => {}
            _ => return Err(AVERROR_EINVAL),
        }
        if nb_channels <= 0 {
            return Err(AVERROR_EINVAL);
        }

        let block_align = nb_channels * bits / 8;
        let bit_rate = i64::from(block_align) * 8 * i64::from(par.sample_rate);
        if bit_rate > 9_800_000 {
            return Err(AVERROR_EINVAL);
        }

        let (block_size, samples_per_block, groups_per_block, frame_size);
        if par.format == AV_SAMPLE_FMT_S16 {
            samples_per_block = 1;
            block_size = nb_channels * 2;
            groups_per_block = 1;
            frame_size = 2008 / block_size;
        } else {
            match nb_channels {
                1 | 2 | 4 => {
                    // One group has all the samples needed.
                    block_size = 4 * bits / 8;
                    samples_per_block = 4 / nb_channels;
                    groups_per_block = 1;
                }
                8 => {
                    // Two groups have all the samples needed.
                    block_size = 8 * bits / 8;
                    samples_per_block = 1;
                    groups_per_block = 2;
                }
                _ => {
                    // Need one group per channel.
                    block_size = 4 * nb_channels * bits / 8;
                    samples_per_block = 4;
                    groups_per_block = nb_channels;
                }
            }
            frame_size = (2008 / block_size + samples_per_block - 1) / samples_per_block
                * samples_per_block;
        }

        self.header[0] = 0x0c;
        self.header[1] = ((quant << 6) | (freq << 4) | (nb_channels - 1)) as u8;
        self.header[2] = 0x80;
        self.block_size = block_size;
        self.samples_per_block = samples_per_block;
        self.groups_per_block = groups_per_block;
        self.sample_fmt = par.format;
        self.nb_channels = nb_channels;
        self.frame_size = frame_size;
        Ok(())
    }

    /// `pcm_dvd_encode_frame()`.
    fn encode(&mut self, frame: &AVFrame) -> Result<Option<AVPacket>, i32> {
        let nb_samples = frame.nb_samples.max(0);
        let samples = i64::from(nb_samples) * i64::from(self.nb_channels);
        let pkt_size =
            i64::from(nb_samples / self.samples_per_block) * i64::from(self.block_size) + 3;
        let blocks = (pkt_size - 3) / i64::from(self.block_size);
        if blocks == 0 {
            return Ok(None);
        }

        let mut out = Vec::with_capacity(pkt_size as usize);
        out.extend_from_slice(&self.header);

        let src = frame.plane(0);
        let mut pos = 0usize;

        if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            for _ in 0..samples {
                put_be16(&mut out, rd_u16(src, pos));
                pos += 2;
            }
        } else if self.nb_channels == 1 {
            for _ in 0..blocks {
                for _ in 0..2 {
                    let v0 = rd_i32(src, pos);
                    let v1 = rd_i32(src, pos + 4);
                    put_be16(&mut out, (v0 >> 16) as u16);
                    put_be16(&mut out, (v1 >> 16) as u16);
                    out.push((v0 >> 8) as u8);
                    out.push((v1 >> 8) as u8);
                    pos += 8;
                }
            }
        } else {
            for _ in 0..blocks {
                for _ in 0..self.groups_per_block {
                    let v = [
                        rd_i32(src, pos),
                        rd_i32(src, pos + 4),
                        rd_i32(src, pos + 8),
                        rd_i32(src, pos + 12),
                    ];
                    for s in v {
                        put_be16(&mut out, (s >> 16) as u16);
                    }
                    for s in v {
                        out.push((s >> 8) as u8);
                    }
                    pos += 16;
                }
            }
        }

        Ok(Some(AVPacket::new(&out)))
    }
}

impl Encoder for PcmDvdEncoder {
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
                if let Some(pkt) = self.encode(f)? {
                    self.queue.push_back(pkt);
                }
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
        AV_CODEC_ID_PCM_DVD
    }

    fn name(&self) -> &'static str {
        "pcm_dvd"
    }
}
