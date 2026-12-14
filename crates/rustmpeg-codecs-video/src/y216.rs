//! Pinnacle TARGA CineWave YUV16 decoder - port of targa_y216dec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TARGA_Y216;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct Y216Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Y216Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let aligned = (width + 3) / 4 * 4;
        if (data.len() as i64) < 4 * height as i64 * aligned as i64 {
            return Err(-22); // EINVAL
        }
        let cw = (width / 2) as usize;
        let mut y = vec![0u16; (width * height) as usize];
        let mut u = vec![0u16; cw * height as usize];
        let mut v = vec![0u16; cw * height as usize];
        let src16 = |idx: usize| -> u16 { u16::from_le_bytes([data[idx * 2], data[idx * 2 + 1]]) };
        for i in 0..height as usize {
            let row_src = i * (aligned as usize) * 2;
            for j in 0..(width / 2) as usize {
                let b = row_src + 4 * j;
                u[i * cw + j] = (src16(b) << 2) | (src16(b) >> 14);
                y[i * (width as usize) + 2 * j] = (src16(b + 1) << 2) | (src16(b + 1) >> 14);
                v[i * cw + j] = (src16(b + 2) << 2) | (src16(b + 2) >> 14);
                y[i * (width as usize) + 2 * j + 1] = (src16(b + 3) << 2) | (src16(b + 3) >> 14);
            }
        }
        let to_bytes = |p: &[u16]| -> Vec<u8> { p.iter().flat_map(|s| s.to_le_bytes()).collect() };
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 47; // YUV422P16LE
        frame.buf[0] = Some(AVBuffer::from_bytes(&to_bytes(&y)));
        frame.buf[1] = Some(AVBuffer::from_bytes(&to_bytes(&u)));
        frame.buf[2] = Some(AVBuffer::from_bytes(&to_bytes(&v)));
        frame.linesize[0] = width * 2;
        frame.linesize[1] = (width / 2) * 2;
        frame.linesize[2] = (width / 2) * 2;
        Ok(frame)
    }
}

impl Decoder for Y216Decoder {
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
        AV_CODEC_ID_TARGA_Y216
    }
    fn name(&self) -> &'static str {
        "targa_y216"
    }
}
