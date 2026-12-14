//! Uncompressed 10-bit RGB decoders — port of `libavcodec/r210dec.c`
//! (R210, R10K and AVRP share one decode_frame).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP10;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// R210/R10K/AVRP decoder (pix_fmt GBRP10LE).
#[derive(Debug)]
pub struct R210Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    codec_tag: u32,
    width: i32,
    height: i32,
}

impl Default for R210Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: 0,
            codec_tag: 0,
            width: 0,
            height: 0,
        }
    }
}

impl R210Decoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut d = Self::default();
        d.codec_id = codec_id;
        d
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let align = if self.codec_id == AV_CODEC_ID_R10K { 1 } else { 64 };
        let aligned_width = (w + align - 1) / align * align;
        let r10 = (self.codec_tag & 0x00FF_FFFF) == mktag(b'r', b'1', b'0', 0);
        let le = self.codec_tag == mktag(b'R', b'1', b'0', b'k');
        if data.len() < 4 * aligned_width * h {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * 2]; 3];
        let mut src = 0usize;
        for row in 0..h {
            for col in 0..w {
                let raw = u32::from_le_bytes(data[src..src + 4].try_into().unwrap());
                let pixel = if self.codec_id == AV_CODEC_ID_AVRP || r10 || le {
                    raw
                } else {
                    raw.swap_bytes()
                };
                let (r, g, b) = if self.codec_id == AV_CODEC_ID_R210 {
                    ((pixel >> 20) & 0x3FF, (pixel >> 10) & 0x3FF, pixel & 0x3FF)
                } else if r10 {
                    (pixel & 0x3FF, (pixel >> 10) & 0x3FF, (pixel >> 20) & 0x3FF)
                } else {
                    ((pixel >> 22) & 0x3FF, (pixel >> 12) & 0x3FF, (pixel >> 2) & 0x3FF)
                };
                let o = (row * w + col) * 2;
                planes[0][o..o + 2].copy_from_slice(&(g as u16).to_le_bytes());
                planes[1][o..o + 2].copy_from_slice(&(b as u16).to_le_bytes());
                planes[2][o..o + 2].copy_from_slice(&(r as u16).to_le_bytes());
                src += 4;
            }
            src += (aligned_width - w) * 4;
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_GBRP10;
        frame.width = self.width;
        frame.height = self.height;
        for p in 0..3 {
            frame.linesize[p] = (w * 2) as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

impl Decoder for R210Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
        if self.codec_id == 0 {
            self.codec_id = par.codec_id;
        }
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
                let frame = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(frame);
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_R10K => "r10k",
            AV_CODEC_ID_AVRP => "avrp",
            _ => "r210",
        }
    }
}
