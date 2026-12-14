//! Microsoft Paint (MSP) version 2 decoder - port of msp2dec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSP2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct Msp2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Msp2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 || data.len() <= 2 * height as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let row_bytes = ((width + 7) / 8) as usize;
        let mut out = vec![0u8; row_bytes * height as usize];
        let mut buf = &data[2 * height as usize..];
        for y in 0..height as usize {
            let pkt_size = u16::from_le_bytes([data[y * 2], data[y * 2 + 1]]) as usize;
            if pkt_size == 0 {
                for v in out[y * row_bytes..y * row_bytes + row_bytes].iter_mut() {
                    *v = 0xFF;
                }
                continue;
            }
            let pkt_size = pkt_size.min(buf.len());
            let pkt = &buf[..pkt_size];
            let mut p = 0usize;
            let mut x = 0usize;
            while p < pkt.len() && x < row_bytes {
                let size = pkt[p] as usize;
                p += 1;
                if size != 0 {
                    let n = size.min(pkt.len() - p).min(row_bytes - x);
                    out[y * row_bytes + x..y * row_bytes + x + n].copy_from_slice(&pkt[p..p + n]);
                    p += size;
                    x += size;
                } else {
                    if p + 1 >= pkt.len() {
                        break;
                    }
                    let run = pkt[p] as usize;
                    let value = pkt[p + 1];
                    p += 2;
                    let n = run.min(row_bytes - x);
                    for v in out[y * row_bytes + x..y * row_bytes + x + n].iter_mut() {
                        *v = value;
                    }
                    x += run;
                }
            }
            buf = &buf[pkt_size..];
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = rustmpeg_util::av_pix_fmt_from_name("monoblack").unwrap_or(-1);
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = row_bytes as i32;
        Ok(frame)
    }
}

impl Decoder for Msp2Decoder {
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
        AV_CODEC_ID_MSP2
    }
    fn name(&self) -> &'static str {
        "msp2"
    }
}
