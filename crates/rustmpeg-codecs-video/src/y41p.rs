//! Uncompressed YUV 4:1:1 12-bit decoder - port of y41pdec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_Y41P;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct Y41pDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Y41pDecoder {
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
        let aligned = (width + 7) / 8 * 8;
        if (data.len() as i64) < 3 * height as i64 * aligned as i64 / 2 {
            return Err(-22);
        }
        let cw = (width / 4) as usize;
        let mut y = vec![0u8; (width * height) as usize];
        let mut u = vec![0u8; cw * height as usize];
        let mut v = vec![0u8; cw * height as usize];
        let mut src = 0usize;
        for i in (0..height).rev() {
            let iy = i as usize * width as usize;
            let ic = i as usize * cw;
            let mut ui = ic;
            let mut vi = ic;
            let mut yi = iy;
            let mut j = 0;
            while j < width {
                u[ui] = data[src];
                src += 1;
                ui += 1;
                y[yi] = data[src];
                src += 1;
                yi += 1;
                v[vi] = data[src];
                src += 1;
                vi += 1;
                y[yi] = data[src];
                src += 1;
                yi += 1;

                u[ui] = data[src];
                src += 1;
                ui += 1;
                y[yi] = data[src];
                src += 1;
                yi += 1;
                v[vi] = data[src];
                src += 1;
                vi += 1;
                y[yi] = data[src];
                src += 1;
                yi += 1;

                for _ in 0..4 {
                    y[yi] = data[src];
                    src += 1;
                    yi += 1;
                }
                j += 8;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 7; // YUV411P
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.linesize[0] = width;
        frame.linesize[1] = width / 4;
        frame.linesize[2] = width / 4;
        Ok(frame)
    }
}

impl Decoder for Y41pDecoder {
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
        AV_CODEC_ID_Y41P
    }
    fn name(&self) -> &'static str {
        "y41p"
    }
}
