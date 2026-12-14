//! IBM UltiMotion decoder — port of `libavcodec/ulti.c`
//! (YUV410P, 4x4 subblocks with gradient/pattern fills).

use crate::ulti_cb::ULTI_CODEBOOK;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ULTI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV410P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const LUMAS: [u8; 64] = [
    0x10, 0x13, 0x17, 0x1A, 0x1E, 0x21, 0x25, 0x28,
    0x2C, 0x2F, 0x33, 0x36, 0x3A, 0x3D, 0x41, 0x44,
    0x48, 0x4B, 0x4F, 0x52, 0x56, 0x59, 0x5C, 0x60,
    0x63, 0x67, 0x6A, 0x6E, 0x71, 0x75, 0x78, 0x7C,
    0x7F, 0x83, 0x86, 0x8A, 0x8D, 0x91, 0x94, 0x98,
    0x9B, 0x9F, 0xA2, 0xA5, 0xA9, 0xAC, 0xB0, 0xB3,
    0xB7, 0xBA, 0xBE, 0xC1, 0xC5, 0xC8, 0xCC, 0xCF,
    0xD3, 0xD6, 0xDA, 0xDD, 0xE1, 0xE4, 0xE8, 0xEB,
];
const CHROMAS: [u8; 16] = [
    0x60, 0x67, 0x6D, 0x73, 0x7A, 0x80, 0x86, 0x8D,
    0x93, 0x99, 0xA0, 0xA6, 0xAC, 0xB3, 0xB9, 0xC0,
];
const BLOCK_COORDS: [usize; 8] = [0, 0, 0, 4, 4, 4, 4, 0];
const ANGLE_BY_INDEX: [i32; 4] = [0, 2, 6, 12];

/// ULTI decoder.
#[derive(Debug)]
pub struct UltiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    plane_y: Vec<u8>,
    plane_u: Vec<u8>,
    plane_v: Vec<u8>,
}

impl Default for UltiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            plane_y: Vec::new(),
            plane_u: Vec::new(),
            plane_v: Vec::new(),
        }
    }
}

impl UltiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn convert_yuv(&mut self, x: usize, y: usize, luma: &[u8; 16], chroma: u8) {
        let w = self.width as usize;
        self.plane_u[(y / 4) * (w / 4) + x / 4] = CHROMAS[(chroma >> 4) as usize];
        self.plane_v[(y / 4) * (w / 4) + x / 4] = CHROMAS[(chroma & 0xF) as usize];
        for i in 0..16 {
            self.plane_y[(y + i / 4) * w + x + (i & 3)] = LUMAS[luma[i] as usize & 0x3F];
        }
    }

    fn pattern(&mut self, x: usize, y: usize, f0: u8, f1: u8, y0: u8, y1: u8, chroma: u8) {
        let mut luma = [0u8; 16];
        for i in 0..8 {
            luma[i] = if f0 & (0x80 >> i) != 0 { y1 } else { y0 };
        }
        for i in 0..8 {
            luma[8 + i] = if f1 & (0x80 >> i) != 0 { y1 } else { y0 };
        }
        self.convert_yuv(x, y, &luma, chroma);
    }

    fn grad(&mut self, x: usize, y: usize, yv_in: [u8; 4], chroma: u8, angle_in: i32) {
        let mut yv = yv_in;
        let mut angle = angle_in;
        if angle & 8 != 0 {
            angle &= 0x7;
            yv.swap(0, 3);
            yv.swap(1, 2);
        }
        let (a, b, c, d) = (yv[0], yv[1], yv[2], yv[3]);
        let luma: [u8; 16] = match angle {
            0 => [a, b, c, d, a, b, c, d, a, b, c, d, a, b, c, d],
            1 => [b, c, d, d, a, b, c, d, a, b, c, d, a, a, b, c],
            2 => [b, c, d, d, b, c, c, d, a, b, b, c, a, a, b, c],
            3 => [c, d, d, d, b, c, c, d, a, b, b, c, a, a, a, b],
            4 => [d, d, d, d, c, c, c, c, b, b, b, b, a, a, a, a],
            5 => [d, d, d, c, d, c, c, b, c, b, b, a, b, a, a, a],
            6 => [d, d, c, c, d, c, b, b, c, c, b, a, b, b, a, a],
            7 => [d, d, c, b, d, c, b, a, d, c, b, a, c, b, a, a],
            _ => [a, a, b, b, a, a, b, b, c, c, d, d, c, c, d, d],
        };
        self.convert_yuv(x, y, &luma, chroma);
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let blocks = (w / 8) * (h / 8);
        if blocks == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.plane_y.len() != w * h {
            self.plane_y = vec![0u8; w * h];
            self.plane_u = vec![0u8; (w / 4) * (h / 4)];
            self.plane_v = vec![0u8; (w / 4) * (h / 4)];
        }
        let mut pos = 0usize;
        let mut getb = |pos: &mut usize| -> u8 {
            let v = data.get(*pos).copied().unwrap_or(0);
            *pos += 1;
            v
        };
        let mut modifier = 0i32;
        let mut uniq = false;
        let mut mode = false;
        let mut done = false;
        let mut blk = 0usize;
        let mut x = 0usize;
        let mut y = 0usize;
        while !done {
            if blk >= blocks || y >= h {
                break;
            }
            if pos >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let idx = getb(&mut pos) as i32;
            if idx & 0xF8 == 0x70 {
                match idx {
                    0x70 => {
                        modifier = getb(&mut pos) as i32;
                    }
                    0x71 => uniq = true,
                    0x72 => mode = !mode,
                    0x73 => done = true,
                    0x74 => {
                        let skip = getb(&mut pos) as usize;
                        if blk + skip < blocks {
                            blk += skip;
                            x += skip * 8;
                            while x >= w {
                                x -= w;
                                y += 8;
                            }
                        }
                    }
                    _ => {}
                }
            } else {
                let mut chroma: u8 = 0;
                let cf: bool;
                if mode || uniq {
                    uniq = false;
                    cf = true;
                } else {
                    cf = false;
                    if idx != 0 {
                        chroma = getb(&mut pos);
                    }
                }
                for i in 0..4 {
                    let code = (idx >> (6 - i * 2)) & 3;
                    if code == 0 {
                        continue;
                    }
                    if cf {
                        chroma = getb(&mut pos);
                    }
                    let tx = x + BLOCK_COORDS[i * 2];
                    let ty = y + BLOCK_COORDS[i * 2 + 1];
                    let mut yv = [0u8; 4];
                    let mut angle = 0i32;
                    match code {
                        1 => {
                            let tmp = getb(&mut pos) as i32;
                            angle = ANGLE_BY_INDEX[((tmp >> 6) & 0x3) as usize];
                            yv[0] = (tmp & 0x3F) as u8;
                            yv[1] = yv[0];
                            if angle != 0 {
                                yv[2] = (yv[0] + 1).min(0x3F);
                                yv[3] = yv[2];
                            } else {
                                yv[2] = yv[0];
                                yv[3] = yv[0];
                            }
                        }
                        2 => {
                            if modifier != 0 {
                                let tmp = ((getb(&mut pos) as u32) << 16)
                                    | ((getb(&mut pos) as u32) << 8)
                                    | getb(&mut pos) as u32;
                                yv[0] = ((tmp >> 18) & 0x3F) as u8;
                                yv[1] = ((tmp >> 12) & 0x3F) as u8;
                                yv[2] = ((tmp >> 6) & 0x3F) as u8;
                                yv[3] = (tmp & 0x3F) as u8;
                                angle = 16;
                            } else {
                                let tmp = ((getb(&mut pos) as i32) << 8) | getb(&mut pos) as i32;
                                angle = (tmp >> 12) & 0xF;
                                let cb = ((tmp & 0xFFF) << 2) as usize;
                                yv[0] = ULTI_CODEBOOK[cb];
                                yv[1] = ULTI_CODEBOOK[cb + 1];
                                yv[2] = ULTI_CODEBOOK[cb + 2];
                                yv[3] = ULTI_CODEBOOK[cb + 3];
                            }
                        }
                        _ => {
                            // code 3
                            if modifier != 0 {
                                if data.len() - pos < 12 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let mut luma = [0u8; 16];
                                for half in 0..4 {
                                    let tmp = ((getb(&mut pos) as u32) << 16)
                                        | ((getb(&mut pos) as u32) << 8)
                                        | getb(&mut pos) as u32;
                                    luma[half * 4] = ((tmp >> 18) & 0x3F) as u8;
                                    luma[half * 4 + 1] = ((tmp >> 12) & 0x3F) as u8;
                                    luma[half * 4 + 2] = ((tmp >> 6) & 0x3F) as u8;
                                    luma[half * 4 + 3] = (tmp & 0x3F) as u8;
                                }
                                self.convert_yuv(tx, ty, &luma, chroma);
                            } else {
                                if data.len() - pos < 4 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let t0 = getb(&mut pos);
                                if t0 & 0x80 != 0 {
                                    angle = ((t0 >> 4) & 0x7) as i32;
                                    let tmp = ((t0 as i32) << 8) | getb(&mut pos) as i32;
                                    yv[0] = ((tmp >> 6) & 0x3F) as u8;
                                    yv[1] = (tmp & 0x3F) as u8;
                                    yv[2] = getb(&mut pos) & 0x3F;
                                    yv[3] = getb(&mut pos) & 0x3F;
                                    self.grad(tx, ty, yv, chroma, angle);
                                } else {
                                    let f0 = t0;
                                    let f1 = getb(&mut pos);
                                    let y0v = getb(&mut pos) & 0x3F;
                                    let y1v = getb(&mut pos) & 0x3F;
                                    self.pattern(tx, ty, f0, f1, y0v, y1v, chroma);
                                }
                            }
                        }
                    }
                    if code != 3 {
                        self.grad(tx, ty, yv, chroma, angle);
                    }
                }
                blk += 1;
                x += 8;
                if x >= w {
                    x = 0;
                    y += 8;
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV410P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane_y));
        frame.linesize[1] = (w / 4) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.plane_u));
        frame.linesize[2] = (w / 4) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&self.plane_v));
        Ok(frame)
    }
}

impl Decoder for UltiDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if ((par.width / 8) * (par.height / 8)) == 0 {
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
        self.plane_y.clear();
        self.plane_u.clear();
        self.plane_v.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ULTI
    }

    fn name(&self) -> &'static str {
        "ultimotion"
    }
}
