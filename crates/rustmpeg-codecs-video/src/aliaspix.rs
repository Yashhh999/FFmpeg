//! Alias/Wavefront PIX decoder — port of `libavcodec/aliaspixdec.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ALIAS_PIX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const ALIAS_HEADER_SIZE: usize = 10;

/// Alias PIX decoder.
#[derive(Debug)]
pub struct AliasPixDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for AliasPixDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl AliasPixDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < ALIAS_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let be16 = |o: usize| u16::from_be_bytes([data[o], data[o + 1]]) as i32;
        let width = be16(0);
        let height = be16(2);
        let bits_pixel = be16(8);
        let pix_fmt = if bits_pixel == 24 {
            AV_PIX_FMT_BGR24
        } else if bits_pixel == 8 {
            AV_PIX_FMT_GRAY8
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = width as usize;
        let h = height as usize;
        let bpp = if pix_fmt == AV_PIX_FMT_BGR24 { 3 } else { 1 };
        if data.len() - ALIAS_HEADER_SIZE < w * h / 255 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = w * bpp;
        let mut plane = vec![0u8; stride * h];

        let mut pos = ALIAS_HEADER_SIZE;
        let mut x: i32 = 0;
        let mut y: i32 = 1;
        let mut out_buf = 0usize; // offset into plane
        while pos < data.len() {
            if x == width {
                x = 0;
                // upstream: out_buf = data + linesize * y++ (use, then inc)
                out_buf = (y as usize) * stride;
                y += 1;
                if y > height {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            let count = data[pos] as i32;
            pos += 1;
            if count == 0 || x + count > width {
                return Err(AVERROR_INVALIDDATA);
            }
            if pix_fmt == AV_PIX_FMT_BGR24 {
                let pixel = [data[pos], data[pos + 1], data[pos + 2]];
                pos += 3;
                for _ in 0..count {
                    plane[out_buf..out_buf + 3].copy_from_slice(&pixel);
                    out_buf += 3;
                }
            } else {
                let pixel = data[pos];
                pos += 1;
                for _ in 0..count {
                    plane[out_buf] = pixel;
                    out_buf += 1;
                }
            }
            x += count;
        }
        if x != width || y != height {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = width;
        frame.height = height;
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for AliasPixDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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
        AV_CODEC_ID_ALIAS_PIX
    }

    fn name(&self) -> &'static str {
        "alias_pix"
    }
}
