//! Uncompressed 10-bit RGB decoders — port of `libavcodec/r210dec.c`
//! (R210, R10K and AVRP share one decode_frame).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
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


/// R210 / R10K / AVRP encoder (`libavcodec/r210enc.c`).
#[derive(Debug)]
pub struct R210Encoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    width: i32,
    height: i32,
}

impl Default for R210Encoder {
    fn default() -> Self {
        Self::new(AV_CODEC_ID_R210)
    }
}

impl R210Encoder {
    /// Encoder for one of `R210`, `R10K` or `AVRP` (GBRP10 input).
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id,
            width: 0,
            height: 0,
        }
    }

    /// `FFALIGN(width, codec_id == AV_CODEC_ID_R10K ? 1 : 64)`.
    fn aligned_width(&self) -> usize {
        let w = self.width.max(0) as usize;
        if self.codec_id == AV_CODEC_ID_R10K {
            w
        } else {
            (w + 63) & !63
        }
    }

    /// `encode_frame` minus the packet allocation.
    fn encode(&self, f: &AVFrame) -> Result<Vec<u8>, i32> {
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if f.format != AV_PIX_FMT_GBRP10 {
            return Err(-22);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let aw = self.aligned_width();
        if f.linesize[0] < (w * 2) as i32
            || f.linesize[1] < (w * 2) as i32
            || f.linesize[2] < (w * 2) as i32
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let pad = (aw - w) * 4;
        let mut out = vec![0u8; 4 * aw * h];
        let g_plane = f.plane(0);
        let b_plane = f.plane(1);
        let r_plane = f.plane(2);
        let (g_ls, b_ls, r_ls) = (
            f.linesize[0] as usize,
            f.linesize[1] as usize,
            f.linesize[2] as usize,
        );
        let mut dst = 0usize;
        for y in 0..h {
            for x in 0..w {
                let o = y * g_ls + x * 2;
                let r = u16::from_le_bytes([r_plane[y * r_ls + x * 2], r_plane[y * r_ls + x * 2 + 1]]) as u32;
                let g = u16::from_le_bytes([g_plane[o], g_plane[o + 1]]) as u32;
                let b = u16::from_le_bytes([b_plane[y * b_ls + x * 2], b_plane[y * b_ls + x * 2 + 1]]) as u32;
                let pixel = if self.codec_id == AV_CODEC_ID_R210 {
                    (r << 20) | (g << 10) | b
                } else {
                    (r << 22) | (g << 12) | (b << 2)
                };
                let word = if self.codec_id == AV_CODEC_ID_AVRP {
                    pixel.to_le_bytes()
                } else {
                    pixel.to_be_bytes()
                };
                out[dst..dst + 4].copy_from_slice(&word);
                dst += 4;
            }
            dst += pad;
        }
        Ok(out)
    }
}

impl Encoder for R210Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format != AV_PIX_FMT_GBRP10 {
            return Err(-22);
        }
        if self.codec_id == 0 {
            self.codec_id = par.codec_id;
        }
        self.width = par.width;
        self.height = par.height;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
