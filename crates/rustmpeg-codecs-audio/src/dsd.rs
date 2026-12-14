//! DSD decoder - port of dsddec.c (raw DSD passthrough formats only;
//! DSD->PCM via swresample is outside this decoder's raw output path).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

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
