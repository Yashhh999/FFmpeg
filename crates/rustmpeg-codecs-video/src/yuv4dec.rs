//! Uncompressed packed 4:2:0 decoder - port of yuv4dec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_YUV4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct Yuv4Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Yuv4Decoder {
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
        let cw = ((width + 1) >> 1) as usize;
        let ch = ((height + 1) >> 1) as usize;
        if data.len() < 6 * cw * ch {
            return Err(-22);
        }
        let mut y = vec![0u8; (width * height) as usize];
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        let mut src = 0usize;
        for i in 0..ch {
            for j in 0..cw {
                u[i * cw + j] = data[src] ^ 0x80;
                src += 1;
                v[i * cw + j] = data[src] ^ 0x80;
                src += 1;
                let y0 = (2 * i) * width as usize + 2 * j;
                let y1 = (2 * i + 1) * width as usize + 2 * j;
                if y0 < y.len() {
                    y[y0] = data[src];
                }
                src += 1;
                if y0 + 1 < y.len() {
                    y[y0 + 1] = data[src];
                }
                src += 1;
                if y1 < y.len() {
                    y[y1] = data[src];
                }
                src += 1;
                if y1 + 1 < y.len() {
                    y[y1 + 1] = data[src];
                }
                src += 1;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 0;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.linesize[0] = width;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        Ok(frame)
    }
}

impl Decoder for Yuv4Decoder {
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
        AV_CODEC_ID_YUV4
    }
    fn name(&self) -> &'static str {
        "yuv4"
    }
}
