//! Silicon Graphics RLE 8-bit video decoder - port of sgirledec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SGIRLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn rbg323_to_bgr8(x: u8) -> u8 {
    let x = x as u32;
    (((x << 3) & 0xC0) | ((x << 3) & 0x38) | ((x >> 5) & 7)) as u8
}

#[derive(Debug, Default)]
pub struct SgiRleDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl SgiRleDecoder {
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
        if (data.len() as i64) * 192 / 2 < width as i64 * height as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = width as usize;
        let mut dst = vec![0u8; (width * height) as usize];
        let mut src = 0usize;
        let mut x: i32 = 0;
        let mut y: i32 = 0;
        macro_rules! inc_xy {
            ($n:expr) => {{
                x += $n;
                if x >= width {
                    y += 1;
                    if y >= height {
                        // done
                        src = data.len();
                    }
                    x = 0;
                }
            }};
        }
        while data.len() - src >= 2 {
            let mut v = data[src] as i32;
            src += 1;
            if v > 0 && v < 0xC0 {
                loop {
                    let length = v.min(width - x);
                    if length <= 0 {
                        break;
                    }
                    let val = rbg323_to_bgr8(data[src]);
                    let off = (y as usize) * w + x as usize;
                    dst[off..off + length as usize].fill(val);
                    inc_xy!(length);
                    v -= length;
                    if v <= 0 {
                        break;
                    }
                }
                src += 1;
            } else if v >= 0xC1 {
                v -= 0xC0;
                loop {
                    let rem = (data.len() - src) as i32;
                    let length = v.min(width - x).min(rem);
                    if rem < length || length <= 0 {
                        break;
                    }
                    let off = (y as usize) * w + x as usize;
                    for k in 0..length as usize {
                        dst[off + k] = rbg323_to_bgr8(data[src + k]);
                    }
                    inc_xy!(length);
                    src += length as usize;
                    v -= length;
                    if v <= 0 {
                        break;
                    }
                }
            } else {
                return Err(-1105392692); // PATCHWELCOME
            }
            if y >= height {
                break;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 17; // BGR8
        frame.buf[0] = Some(AVBuffer::from_bytes(&dst));
        frame.linesize[0] = width;
        Ok(frame)
    }
}

impl Decoder for SgiRleDecoder {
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
        AV_CODEC_ID_SGIRLE
    }
    fn name(&self) -> &'static str {
        "sgirle"
    }
}
