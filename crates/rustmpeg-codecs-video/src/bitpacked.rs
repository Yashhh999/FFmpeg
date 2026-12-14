//! Bitpacked decoder — port of `libavcodec/bitpacked_dec.c`
//! (UYVY passthrough + YUV422P10 unpack kernel from
//! bitpacked_dec_init.h).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BITPACKED;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV422P10LE};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

fn unpack_yuv422p10_c(src: &[u8], y: &mut [u8], u: &mut [u8], v: &mut [u8], width: usize) {
    let mut s = 0usize;
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut i = 0usize;
    while i < width {
        let set16 = |dst: &mut [u8], idx: usize, val: u16| {
            dst[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
        };
        set16(u, ui * 2, ((src[s] as u16) << 2) | ((src[s + 1] as u16) >> 6));
        ui += 1;
        set16(v, vi * 2, (((src[s + 2] as u16) << 6) | ((src[s + 3] as u16) >> 2)) & 0x3FF);
        vi += 1;
        set16(y, yi * 2, (((src[s + 1] as u16) << 4) | ((src[s + 2] as u16) >> 4)) & 0x3FF);
        yi += 1;
        set16(y, yi * 2, (((src[s + 3] as u16) << 8) | (src[s + 4] as u16)) & 0x3FF);
        yi += 1;
        s += 5;
        i += 2;
    }
}

/// Bitpacked decoder.
#[derive(Debug)]
pub struct BitpackedDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    ten_bit: bool,
}

impl Default for BitpackedDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            ten_bit: false,
        }
    }
}

impl BitpackedDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        if !self.ten_bit {
            // UYVY422 passthrough: packet IS the packed plane
            let stride = w * 2;
            if data.len() < stride * h {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut frame = AVFrame::new();
            frame.format = AV_PIX_FMT_UYVY422;
            frame.width = self.width;
            frame.height = self.height;
            frame.linesize[0] = stride as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&data[..stride * h]));
            return Ok(frame);
        }
        let frame_size = w as u64 * h as u64 * 20;
        let packet_size = data.len() as u64 * 8;
        if frame_size > packet_size {
            return Err(AVERROR_INVALIDDATA);
        }
        if w % 2 != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let mut y = vec![0u8; w * h * 2];
        let mut u = vec![0u8; (w / 2) * h * 2];
        let mut v = vec![0u8; (w / 2) * h * 2];
        let mut src = 0usize;
        for row in 0..h {
            let wide = w & !7;
            let yrow = &mut y[row * w * 2..(row + 1) * w * 2];
            let urow = &mut u[row * (w / 2) * 2..(row + 1) * (w / 2) * 2];
            let vrow = &mut v[row * (w / 2) * 2..(row + 1) * (w / 2) * 2];
            if wide > 0 {
                unpack_yuv422p10_c(&data[src..], yrow, urow, vrow, wide);
                src += wide * 5 / 2;
            }
            let tail = w - wide;
            if tail > 0 {
                unpack_yuv422p10_c(
                    &data[src..],
                    &mut yrow[wide * 2..],
                    &mut urow[wide * 2..],
                    &mut vrow[wide * 2..],
                    tail,
                );
                src += tail * 5 / 2;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV422P10LE;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.linesize[1] = (w * 2) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.linesize[2] = (w * 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        Ok(frame)
    }
}

impl Decoder for BitpackedDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_tag == 0 || par.width == 0 || par.height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        if par.codec_tag == mktag(b'U', b'Y', b'V', b'Y') {
            if par.bits_per_coded_sample == 16 && par.format == AV_PIX_FMT_UYVY422 {
                self.ten_bit = false;
            } else if par.bits_per_coded_sample == 20 && par.format == AV_PIX_FMT_YUV422P10LE {
                self.ten_bit = true;
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            return Err(AVERROR_INVALIDDATA);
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
        AV_CODEC_ID_BITPACKED
    }

    fn name(&self) -> &'static str {
        "bitpacked"
    }
}
