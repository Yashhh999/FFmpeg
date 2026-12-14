//! Screenpresso decoder - port of screenpresso.c.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SCREENPRESSO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct ScreenpressoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    current: Vec<u8>,
    pix_fmt: i32,
    comp_size: usize,
}

impl ScreenpressoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let keyframe = data[0] & 1 != 0;
        self.comp_size = (((data[1] >> 2) & 0x03) + 1) as usize;
        self.pix_fmt = match self.comp_size {
            2 => rustmpeg_util::av_pix_fmt_from_name("rgb555le").unwrap_or(-1),
            3 => 2,
            4 => rustmpeg_util::av_pix_fmt_from_name("bgr0").unwrap_or(-1),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let width = self.width;
        let height = self.height;
        let src_stride = ((width as usize * self.comp_size) + 3) / 4 * 4;
        let inflated = inflate_zlib(&data[2..]).map_err(|_| -100)?;
        if inflated.len() < src_stride * height as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let row_bytes = width as usize * self.comp_size;
        if self.current.len() != row_bytes * height as usize {
            self.current = vec![0u8; row_bytes * height as usize];
        }
        if keyframe {
            for y in 0..height as usize {
                let src_off = y * src_stride;
                let dst_off = (height as usize - 1 - y) * row_bytes;
                self.current[dst_off..dst_off + row_bytes].copy_from_slice(&inflated[src_off..src_off + row_bytes]);
            }
        } else {
            for y in 0..height as usize {
                let src_off = y * src_stride;
                let dst_off = (height as usize - 1 - y) * row_bytes;
                for i in 0..row_bytes {
                    self.current[dst_off + i] = self.current[dst_off + i].wrapping_add(inflated[src_off + i]);
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = self.pix_fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.current));
        frame.linesize[0] = row_bytes as i32;
        Ok(frame)
    }
}

impl Decoder for ScreenpressoDecoder {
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
        AV_CODEC_ID_SCREENPRESSO
    }
    fn name(&self) -> &'static str {
        "screenpresso"
    }
}
