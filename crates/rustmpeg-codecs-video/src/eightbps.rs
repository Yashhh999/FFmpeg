//! QuickTime 8BPS decoder — port of `libavcodec/8bps.c`
//! (planar PackBits per plane).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_8BPS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// 8BPS decoder.
#[derive(Debug)]
pub struct EightBpsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bits: i32,
    pal: [u32; 256],
}

impl Default for EightBpsDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            bits: 0,
            pal: [0; 256],
        }
    }
}

impl EightBpsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (planes, planemap, pix_fmt) = match self.bits {
            8 => (1usize, [0usize, 0, 0, 0], AV_PIX_FMT_PAL8),
            24 => (3, [2, 0, 1, 0], AV_PIX_FMT_GBRP),
            32 => (4, [2, 0, 1, 3], AV_PIX_FMT_GBRAP),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let w = self.width as usize;
        let h = self.height as usize;
        if data.len() < planes * h * (2 + 2 * ((w + 128) / 129)) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut plane_data: Vec<Vec<u8>> = vec![vec![0u8; w * h]; planes.max(1)];
        // output plane index per stream plane via planemap into GBRP(A) slots;
        // allocate in output order: collect by stream plane then reorder.
        let mut frames_planes: Vec<Vec<u8>> = vec![vec![0u8; w * h]; 4];
        let mut dp = planes * (h << 1);
        let ep = data.len();
        for p in 0..planes {
            let pi = planemap[p];
            let lp = p * (h << 1);
            for row in 0..h {
                if ep - lp < row * 2 + 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut dlen = u16::from_be_bytes([data[lp + row * 2], data[lp + row * 2 + 1]]) as usize;
                let mut pix = row * w;
                let pix_end = pix + w;
                while dlen > 0 {
                    if ep - dp <= 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let count = data[dp];
                    dp += 1;
                    if count <= 127 {
                        let count = count as usize + 1;
                        dlen = dlen.saturating_sub(count + 1);
                        if pix_end - pix < count {
                            break;
                        }
                        if ep - dp < count {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        frames_planes[pi][pix..pix + count].copy_from_slice(&data[dp..dp + count]);
                        pix += count;
                        dp += count;
                    } else {
                        let count = 257 - count as usize;
                        if pix_end - pix < count {
                            break;
                        }
                        let v = data[dp];
                        for i in 0..count {
                            frames_planes[pi][pix + i] = v;
                        }
                        pix += count;
                        dp += 1;
                        dlen = dlen.saturating_sub(2);
                    }
                }
            }
        }
        let _ = &mut plane_data;
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        let nout = match self.bits {
            8 => 1,
            24 => 3,
            _ => 4,
        };
        for p in 0..nout {
            frame.linesize[p] = w as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&frames_planes[p]));
        }
        if self.bits <= 8 {
            let mut pal = vec![0u8; 1024];
            for (i, v) in self.pal.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for EightBpsDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.bits = par.bits_per_coded_sample;
        match self.bits {
            8 | 24 | 32 => {}
            _ => return Err(AVERROR_INVALIDDATA),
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
        AV_CODEC_ID_8BPS
    }

    fn name(&self) -> &'static str {
        "8bps"
    }
}
