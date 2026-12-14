//! Bitmap Brothers JV decoder — port of `libavcodec/jvdec.c`
//! (PAL8 output, persistent frame, ad-hoc palette update).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_JV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn decode2x2(gb: &mut GetBitContext, plane: &mut [u8], base: usize, stride: usize) {
    match gb.get_bits(2) {
        1 => {
            let v = gb.get_bits(8) as u8;
            for j in 0..2 {
                plane[base + j * stride] = v;
                plane[base + j * stride + 1] = v;
            }
        }
        2 => {
            let v0 = gb.get_bits(8) as u8;
            let v1 = gb.get_bits(8) as u8;
            for j in 0..2 {
                for i in 0..2 {
                    plane[base + j * stride + i] = if gb.get_bits(1) != 0 { v1 } else { v0 };
                }
            }
        }
        3 => {
            for j in 0..2 {
                for i in 0..2 {
                    plane[base + j * stride + i] = gb.get_bits(8) as u8;
                }
            }
        }
        _ => {}
    }
}

fn decode4x4(gb: &mut GetBitContext, plane: &mut [u8], base: usize, stride: usize) {
    match gb.get_bits(2) {
        1 => {
            let v = gb.get_bits(8) as u8;
            for j in 0..4 {
                for i in 0..4 {
                    plane[base + j * stride + i] = v;
                }
            }
        }
        2 => {
            let v0 = gb.get_bits(8) as u8;
            let v1 = gb.get_bits(8) as u8;
            let mut j = 2i32;
            while j >= 0 {
                for i in 0..4 {
                    plane[base + (j as usize) * stride + i] = if gb.get_bits(1) != 0 { v1 } else { v0 };
                }
                for i in 0..4 {
                    plane[base + (j as usize + 1) * stride + i] = if gb.get_bits(1) != 0 { v1 } else { v0 };
                }
                j -= 2;
            }
        }
        3 => {
            for j in (0..4).step_by(2) {
                for i in (0..4).step_by(2) {
                    decode2x2(gb, plane, base + j * stride + i, stride);
                }
            }
        }
        _ => {}
    }
}

fn decode8x8(gb: &mut GetBitContext, plane: &mut [u8], base: usize, stride: usize) {
    match gb.get_bits(2) {
        1 => {
            let v = gb.get_bits(8) as u8;
            for j in 0..8 {
                for i in 0..8 {
                    plane[base + j * stride + i] = v;
                }
            }
        }
        2 => {
            let v0 = gb.get_bits(8) as u8;
            let v1 = gb.get_bits(8) as u8;
            for j in (0..8).rev() {
                for i in 0..8 {
                    plane[base + j * stride + i] = if gb.get_bits(1) != 0 { v1 } else { v0 };
                }
            }
        }
        3 => {
            for j in (0..8).step_by(4) {
                for i in (0..8).step_by(4) {
                    decode4x4(gb, plane, base + j * stride + i, stride);
                }
            }
        }
        _ => {}
    }
}

/// JV decoder.
#[derive(Debug)]
pub struct JvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    plane: Vec<u8>,
    palette: [u32; 256],
}

impl Default for JvDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            plane: Vec::new(),
            palette: [0; 256],
        }
    }
}

impl JvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let video_size = i32::from_le_bytes(data[0..4].try_into().unwrap());
        let video_type = data[4];
        let mut buf = 5usize;
        let w = self.width as usize;
        let h = self.height as usize;
        let mut produced = false;
        if self.plane.len() != w * h {
            self.plane = vec![0u8; w * h];
        }
        if video_size != 0 {
            if video_size < 0 || video_size as usize > data.len() - 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            if video_type == 0 || video_type == 1 {
                if (h / 8) * (w / 8) > 4 * video_size as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut gb = GetBitContext::init_get_bits(&data[buf..buf + video_size as usize]);
                // work on a copy so borrowck allows in-place writes
                let mut plane = std::mem::take(&mut self.plane);
                for j in (0..h).step_by(8) {
                    for i in (0..w).step_by(8) {
                        decode8x8(&mut gb, &mut plane, j * w + i, w);
                    }
                }
                self.plane = plane;
                buf += video_size as usize;
                produced = true;
            } else if video_type == 2 {
                let v = data[buf];
                buf += 1;
                self.plane.fill(v);
                produced = true;
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if data.len() - buf >= 256 * 3 {
            for i in 0..256 {
                let pal = ((data[buf] as u32) << 16) | ((data[buf + 1] as u32) << 8) | data[buf + 2] as u32;
                self.palette[i] = 0xFF00_0000 | (pal << 2) | ((pal >> 4) & 0x0303_03);
                buf += 3;
            }
        }
        if !produced {
            return Ok(None);
        }
        let mut pal_bytes = vec![0u8; 1024];
        for (i, v) in self.palette.iter().enumerate() {
            pal_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal_bytes));
        Ok(Some(frame))
    }
}

impl Decoder for JvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || par.width % 8 != 0 || par.height % 8 != 0 {
            return Err(-22);
        }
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
                if let Some(f) = self.decode_frame_inner(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        self.plane.clear();
        self.palette = [0; 256];
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_JV
    }

    fn name(&self) -> &'static str {
        "jv"
    }
}
