//! PCM Blu-ray encoder - literal port of `libavcodec/pcm-blurayenc.c`.
//!
//! Pairs with the decoder in [`crate::pcm_bluray`]. Every frame becomes one
//! packet: a 4-byte header (payload size, packed configuration word) followed
//! by big-endian samples, always coded for an even number of channels (odd
//! layouts get one silent padding channel). 16-bit input is packed as `s16`,
//! 32-bit input (`s32`) carries 24 bits: most branches drop the low 8 bits,
//! except the 7.1 remap, which writes the low 24 bits verbatim - an upstream
//! quirk kept here for bit-exactness.
//!
//! `pcm_bluray_encode_init()` is validated by `avcodec_open2()` against the
//! codec descriptors (sample formats, sample rates, channel layouts); this
//! port folds those checks into [`PcmBlurayEncoder::open`] and reports
//! `AVERROR(EINVAL)` where upstream would have rejected the parameters before
//! `init()` ever ran.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_BLURAY;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// AV_CH_LAYOUT_* values from libavutil/channel_layout.h, in the order the
// upstream switch tests them.
const LAYOUT_MONO: u64 = 0x4;
const LAYOUT_STEREO: u64 = 0x3;
const LAYOUT_SURROUND: u64 = 0x7;
const LAYOUT_2_1: u64 = 0x103;
const LAYOUT_4POINT0: u64 = 0x107;
const LAYOUT_2_2: u64 = 0x603;
const LAYOUT_5POINT0: u64 = 0x607;
const LAYOUT_5POINT1: u64 = 0x60F;
const LAYOUT_7POINT0: u64 = 0x637;
const LAYOUT_7POINT1: u64 = 0x63F;

/// `ff_pcm_bluray_encoder`.
pub struct PcmBlurayEncoder {
    /// `BlurayPCMEncContext.header`.
    header: u16,
    sample_fmt: i32,
    nb_channels: i32,
    mask: u64,
    frame_size: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for PcmBlurayEncoder {
    fn default() -> Self {
        Self {
            header: 0,
            sample_fmt: -1,
            nb_channels: 0,
            mask: 0,
            frame_size: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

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

/// `bytestream2_put_be24()` (low 24 bits, big endian).
fn put_be24(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
}

/// `bytestream2_put_ne16()` (native endian).
fn put_ne16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_ne_bytes());
}

/// `bytestream2_put_ne24()` (native endian, low 24 bits).
fn put_ne24(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_ne_bytes()[..3]);
}

impl PcmBlurayEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Frame size the encoder wants per frame (`avctx->frame_size`).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// `pcm_bluray_encode_init()` plus the `avcodec_open2()` descriptor
    /// checks (sample format / rate / channel layout).
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // (bits_per_coded_sample, frame_size, quant)
        let (_bits, frame_size, quant) = match par.format {
            AV_SAMPLE_FMT_S16 => (16, 240, 1u16),
            AV_SAMPLE_FMT_S32 => (24, 360, 3u16),
            _ => return Err(AVERROR_EINVAL),
        };
        let freq = match par.sample_rate {
            48000 => 1u16,
            96000 => 4,
            192_000 => 5,
            _ => return Err(AVERROR_EINVAL),
        };
        let ch_layout = match par.ch_layout.mask {
            LAYOUT_MONO => 1u16,
            LAYOUT_STEREO => 3,
            LAYOUT_SURROUND => 4,
            LAYOUT_2_1 => 5,
            LAYOUT_4POINT0 => 6,
            LAYOUT_2_2 => 7,
            LAYOUT_5POINT0 => 8,
            LAYOUT_5POINT1 => 9,
            LAYOUT_7POINT0 => 10,
            LAYOUT_7POINT1 => 11,
            _ => return Err(AVERROR_EINVAL),
        };
        self.header = (((ch_layout << 4) | freq) << 8) | (quant << 6);
        self.sample_fmt = par.format;
        self.nb_channels = par.ch_layout.nb_channels;
        self.mask = par.ch_layout.mask;
        self.frame_size = frame_size;
        Ok(())
    }

    /// `pcm_bluray_encode_frame()`.
    fn encode(&mut self, frame: &AVFrame) -> Result<Option<AVPacket>, i32> {
        let nb_samples = frame.nb_samples;
        // Upstream's do/while loops run once and then underflow on an empty
        // frame (the generic encode wrapper never sends one); the safe port
        // emits no packet instead.
        if nb_samples <= 0 {
            return Ok(None);
        }
        let s16 = self.sample_fmt == AV_SAMPLE_FMT_S16;
        let num_dest_channels = (self.nb_channels + 1) & !1;
        let sample_size = (num_dest_channels * if s16 { 16 } else { 24 }) >> 3;
        let samples = nb_samples;
        let pkt_size = sample_size * samples + 4;

        let mut out = Vec::with_capacity(pkt_size as usize);
        put_be16(&mut out, (pkt_size - 4) as u16);
        put_be16(&mut out, self.header);

        let src = frame.plane(0);
        let mut pos = 0usize;

        match self.mask {
            // Cases with the same number of source and coded channels.
            LAYOUT_STEREO | LAYOUT_4POINT0 | LAYOUT_2_2 => {
                let n = samples * num_dest_channels;
                if s16 {
                    for _ in 0..n {
                        put_be16(&mut out, rd_u16(src, pos));
                        pos += 2;
                    }
                } else {
                    for _ in 0..n {
                        put_be24(&mut out, (rd_i32(src, pos) >> 8) as u32);
                        pos += 4;
                    }
                }
            }
            // Cases where the number of source channels = coded channels + 1.
            LAYOUT_MONO | LAYOUT_SURROUND | LAYOUT_2_1 | LAYOUT_5POINT0 => {
                for _ in 0..samples {
                    for _ in 0..self.nb_channels {
                        if s16 {
                            put_be16(&mut out, rd_u16(src, pos));
                            pos += 2;
                        } else {
                            put_be24(&mut out, (rd_i32(src, pos) >> 8) as u32);
                            pos += 4;
                        }
                    }
                    if s16 {
                        put_ne16(&mut out, 0);
                    } else {
                        put_ne24(&mut out, 0);
                    }
                }
            }
            // Remapping: L, R, C, LBack, RBack, LF.
            LAYOUT_5POINT1 => {
                for _ in 0..samples {
                    if s16 {
                        let v = [0usize, 1, 2, 4, 5, 3].map(|i| rd_u16(src, pos + 2 * i));
                        for s in v {
                            put_be16(&mut out, s);
                        }
                        pos += 12;
                    } else {
                        let v = [0usize, 1, 2, 4, 5, 3].map(|i| rd_i32(src, pos + 4 * i) >> 8);
                        for s in v {
                            put_be24(&mut out, s as u32);
                        }
                        pos += 24;
                    }
                }
            }
            // Remapping: L, R, C, LSide, LBack, RBack, RSide, <unused>.
            LAYOUT_7POINT0 => {
                for _ in 0..samples {
                    if s16 {
                        let v = [0usize, 1, 2, 5, 3, 4, 6].map(|i| rd_u16(src, pos + 2 * i));
                        for s in v {
                            put_be16(&mut out, s);
                        }
                        pos += 14;
                        put_ne16(&mut out, 0);
                    } else {
                        let v = [0usize, 1, 2, 5, 3, 4, 6].map(|i| rd_i32(src, pos + 4 * i) >> 8);
                        for s in v {
                            put_be24(&mut out, s as u32);
                        }
                        pos += 28;
                        put_ne24(&mut out, 0);
                    }
                }
            }
            // Remapping: L, R, C, LSide, LBack, RBack, RSide, LF.
            LAYOUT_7POINT1 => {
                for _ in 0..samples {
                    if s16 {
                        let v = [0usize, 1, 2, 6, 4, 5, 7, 3].map(|i| rd_u16(src, pos + 2 * i));
                        for s in v {
                            put_be16(&mut out, s);
                        }
                        pos += 16;
                    } else {
                        // Upstream writes the low 24 bits here without the
                        // `>> 8` used everywhere else.
                        let v = [0usize, 1, 2, 6, 4, 5, 7, 3].map(|i| rd_i32(src, pos + 4 * i));
                        for s in v {
                            put_be24(&mut out, s as u32);
                        }
                        pos += 32;
                    }
                }
            }
            // Unreachable: open() only accepts the layouts above.
            _ => return Err(rustmpeg_util::AVERROR_BUG),
        }

        Ok(Some(AVPacket::new(&out)))
    }
}

impl Encoder for PcmBlurayEncoder {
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
        AV_CODEC_ID_PCM_BLURAY
    }

    fn name(&self) -> &'static str {
        "pcm_bluray"
    }
}
