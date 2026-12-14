//! Avid AVI Codec decoder - port of avrndec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVRN;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct AvrnDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    interlace: bool,
    tff: bool,
}

impl AvrnDecoder {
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
        let buf_size = data.len() as i32;
        let true_height = buf_size / (2 * width);
        if buf_size < 2 * width * height {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = vec![0u8; (2 * width * height) as usize];
        let w2 = (2 * width) as usize;
        if self.interlace {
            let mut buf_off = ((true_height - height) * width) as usize;
            let mut y = 0;
            while y < height - 1 {
                let d1 = ((y + self.tff as i32) as usize) * w2;
                out[d1..d1 + w2].copy_from_slice(&data[buf_off..buf_off + w2]);
                let s2 = buf_off + (width * true_height + 4) as usize;
                let d2 = ((y + (!self.tff) as i32) as usize) * w2;
                out[d2..d2 + w2].copy_from_slice(&data[s2..s2 + w2]);
                buf_off += w2;
                y += 2;
            }
        } else {
            let start = ((true_height - height) * width * 2) as usize;
            let n = out.len();
            out.copy_from_slice(&data[start..start + n]);
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 15; // UYVY422
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = 2 * width;
        Ok(frame)
    }
}

impl Decoder for AvrnDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        let ed = &par.extradata;
        if ed.len() >= 9 && (ed[4] as usize) + 28 < ed.len() {
            let ndx = ed[4] as usize + 4;
            self.interlace = &ed[ndx..ndx + 4] == b"1:1(";
            if self.interlace {
                self.tff = ed[ndx + 24] == 1;
            }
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
        AV_CODEC_ID_AVRN
    }
    fn name(&self) -> &'static str {
        "avrn"
    }
}
