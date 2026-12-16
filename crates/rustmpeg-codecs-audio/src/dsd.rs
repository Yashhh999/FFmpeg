//! DSD decoder + encoder - port of dsddec.c and dsdenc.c (release/9.1).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const AVERROR_EINVAL: i32 = -22;

fn reverse_byte(b: u8) -> u8 {
    b.reverse_bits()
}

#[derive(Debug, Default)]
pub struct DsdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    channels: i32,
}

impl DsdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let channels = self.channels.max(1);
        let nb_samples = (data.len() as i32) / channels;
        if nb_samples < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let n = nb_samples as usize;
        let ch = channels as usize;
        let mut dst = vec![0u8; n * ch];
        match self.codec_id {
            AV_CODEC_ID_DSD_MSBF => dst.copy_from_slice(&data[..n * ch]),
            AV_CODEC_ID_DSD_LSBF => {
                for i in 0..n * ch {
                    dst[i] = reverse_byte(data[i]);
                }
            }
            AV_CODEC_ID_DSD_MSBF_PLANAR => {
                for c in 0..ch {
                    for i in 0..n {
                        dst[i * ch + c] = data[c * n + i];
                    }
                }
            }
            AV_CODEC_ID_DSD_LSBF_PLANAR => {
                for c in 0..ch {
                    for i in 0..n {
                        dst[i * ch + c] = reverse_byte(data[c * n + i]);
                    }
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("dsd");
        frame.nb_samples = nb_samples;
        frame.buf[0] = Some(AVBuffer::from_bytes(&dst));
        frame.linesize[0] = dst.len() as i32;
        Ok(frame)
    }
}

impl Decoder for DsdDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.channels = par.ch_layout.nb_channels.max(1);
        self.codec_id = par.codec_id;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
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
        self.codec_id
    }
    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_DSD_LSBF => "dsd_lsbf",
            AV_CODEC_ID_DSD_MSBF_PLANAR => "dsd_msbf_planar",
            AV_CODEC_ID_DSD_LSBF_PLANAR => "dsd_lsbf_planar",
            _ => "dsd_msbf",
        }
    }
}

/// DSD encoder - port of dsdenc.c. `AV_SAMPLE_FMT_DSD` is already the
/// bitstream (interleaved bytes, MSB first within each byte), so upstream's
/// `dsd_msbf` encoder is a plain copy of `nb_samples * channels` bytes and has
/// `AV_CODEC_CAP_VARIABLE_FRAME_SIZE`.
///
/// Upstream 9.1 registers only `dsd_msbf`. The other three codec ids are the
/// exact inverse of the 9.1 DSD decoders' `repack()`: `dsd_lsbf` reverses the
/// bits of every byte, the `_planar` variants split/join per-channel planes,
/// and `dsd_lsbf_planar` does both. Round-tripping any of them through the
/// matching decoder returns the original bytes.
#[derive(Debug, Default)]
pub struct DsdEncoder {
    codec_id: i32,
    channels: i32,
    sample_rate: i32,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl DsdEncoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            channels: 1,
            sample_rate: 0,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `block_align` set by `dsd_encode_init`: one byte per channel.
    #[must_use]
    pub fn block_align(&self) -> i32 {
        self.channels.max(1)
    }

    /// `bit_rate` set by `dsd_encode_init`.
    #[must_use]
    pub fn bit_rate(&self) -> i64 {
        8 * self.block_align() as i64 * self.sample_rate as i64
    }

    fn encode(&self, frame: &AVFrame) -> Vec<u8> {
        let channels = self.channels.max(1) as usize;
        let n = frame.nb_samples.max(0) as usize;
        let total = n * channels;
        let src = frame.plane(0);
        let get = |i: usize| src.get(i).copied().unwrap_or(0);
        let mut dst = vec![0u8; total];
        match self.codec_id {
            AV_CODEC_ID_DSD_MSBF => {
                for i in 0..total {
                    dst[i] = get(i);
                }
            }
            AV_CODEC_ID_DSD_LSBF => {
                for i in 0..total {
                    dst[i] = get(i).reverse_bits();
                }
            }
            AV_CODEC_ID_DSD_MSBF_PLANAR => {
                for c in 0..channels {
                    for i in 0..n {
                        dst[c * n + i] = get(i * channels + c);
                    }
                }
            }
            AV_CODEC_ID_DSD_LSBF_PLANAR => {
                for c in 0..channels {
                    for i in 0..n {
                        dst[c * n + i] = get(i * channels + c).reverse_bits();
                    }
                }
            }
            _ => return Vec::new(),
        }
        dst
    }
}

impl Encoder for DsdEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format >= 0 && par.format != rustmpeg_util::AV_SAMPLE_FMT_DSD {
            return Err(AVERROR_EINVAL);
        }
        if !matches!(
            par.codec_id,
            AV_CODEC_ID_DSD_MSBF
                | AV_CODEC_ID_DSD_LSBF
                | AV_CODEC_ID_DSD_MSBF_PLANAR
                | AV_CODEC_ID_DSD_LSBF_PLANAR
        ) {
            return Err(AVERROR_EINVAL);
        }
        self.codec_id = par.codec_id;
        self.channels = channels;
        self.sample_rate = par.sample_rate;
        self.par = Some(par.clone());
        self.queue.clear();
        self.flushed = false;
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
                let data = self.encode(f);
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.nb_samples as i64;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_DSD_LSBF => "dsd_lsbf",
            AV_CODEC_ID_DSD_MSBF_PLANAR => "dsd_msbf_planar",
            AV_CODEC_ID_DSD_LSBF_PLANAR => "dsd_lsbf_planar",
            _ => "dsd_msbf",
        }
    }
}
