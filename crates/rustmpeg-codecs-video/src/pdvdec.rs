//! PDV (PlayDate Video) decoder - port of pdvdec.c.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PDV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct PdvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    prev: Vec<u8>,
    have_prev: bool,
}

impl PdvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let is_key = pkt.flags & 1 != 0;
        let row_bytes = ((width + 7) >> 3) as usize;
        if (pkt.data().len() as i64) * 1032 < (row_bytes as i64) * height as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let inflated = inflate_zlib(pkt.data()).map_err(|_| AVERROR_INVALIDDATA)?;
        if inflated.len() < row_bytes * height as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = inflated[..row_bytes * height as usize].to_vec();
        if !is_key && self.have_prev {
            for i in 0..out.len() {
                out[i] ^= self.prev[i];
            }
        }
        self.prev = out.clone();
        self.have_prev = true;
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = rustmpeg_util::av_pix_fmt_from_name("monoblack").unwrap_or(-1);
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = row_bytes as i32;
        Ok(frame)
    }
}

impl Decoder for PdvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.have_prev = false;
                self.prev.clear();
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let f = self.decode(pkt)?;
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
        AV_CODEC_ID_PDV
    }
    fn name(&self) -> &'static str {
        "pdv"
    }
}
