//! QuickTime RPZA decoder — port of `libavcodec/rpza.c`
//! (RGB555 native-endian output, persistent frame).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RPZA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// RPZA decoder.
#[derive(Debug)]
pub struct RpzaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    plane: Vec<u8>,
}

impl Default for RpzaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            plane: Vec::new(),
        }
    }
}

impl RpzaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        // stored stride in u16 samples == width
        let stride = w;
        let row_inc = stride as i64 - 4;
        if self.plane.len() != w * h * 2 {
            self.plane = vec![0u8; w * h * 2];
        }
        let mut pos = 0usize;
        let u8at = |pos: usize| data.get(pos).copied().unwrap_or(0);
        let be16at = |pos: usize| -> u16 {
            u16::from_be_bytes([u8at(pos), u8at(pos + 1)])
        };
        let mut total_blocks = (((w + 3) / 4) * ((h + 3) / 4)) as i64;
        pos += 4; // chunk size field (masked 24-bit length upstream)
        if total_blocks / 32 > (data.len() - pos.min(data.len())) as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut row_ptr: i64 = 0;
        let mut pixel_ptr: i64 = 0;
        let put16 = |plane: &mut [u8], base: i64, v: u16| {
            let o = base as usize * 2;
            if o + 1 < plane.len() {
                plane[o..o + 2].copy_from_slice(&v.to_le_bytes());
            }
        };
        while pos < data.len() {
            let mut opcode = data[pos] as i32;
            pos += 1;
            let mut n_blocks = (opcode & 0x1F) + 1;
            let mut color_a: u16 = 0;
            if opcode & 0x80 == 0 {
                color_a = (((opcode << 8) & 0xFFFF) | data.get(pos).copied().unwrap_or(0) as i32) as u16;
                pos += 1;
                opcode = 0;
                if data.get(pos).copied().unwrap_or(0) & 0x80 != 0 {
                    opcode = 0x20;
                    n_blocks = 1;
                }
            }
            n_blocks = n_blocks.min(total_blocks as i32);
            match opcode & 0xE0 {
                0x80 => {
                    while n_blocks > 0 {
                        if total_blocks < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        pixel_ptr += 4;
                        if pixel_ptr >= w as i64 {
                            pixel_ptr = 0;
                            row_ptr += stride as i64 * 4;
                        }
                        total_blocks -= 1;
                        n_blocks -= 1;
                    }
                }
                0xA0 => {
                    color_a = be16at(pos);
                    pos += 2;
                    while n_blocks > 0 {
                        if total_blocks < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut block_ptr = row_ptr + pixel_ptr;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                put16(&mut self.plane, block_ptr, color_a);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        pixel_ptr += 4;
                        if pixel_ptr >= w as i64 {
                            pixel_ptr = 0;
                            row_ptr += stride as i64 * 4;
                        }
                        total_blocks -= 1;
                        n_blocks -= 1;
                    }
                }
                0xC0 | 0x20 => {
                    if opcode & 0xE0 == 0xC0 {
                        color_a = be16at(pos);
                        pos += 2;
                    }
                    let color_b = be16at(pos);
                    pos += 2;
                    let mut color4 = [0u16; 4];
                    color4[0] = color_b;
                    color4[3] = color_a;
                    let blend = |a: u16, b: u16| -> u16 { ((a as u32 + 3 * b as u32) >> 2) as u16 };
                    let blend2 = |a: u16, b: u16| -> u16 { ((3 * a as u32 + b as u32) >> 2) as u16 };
                    color4[1] |= blend((color_a >> 10) & 0x1F, (color_b >> 10) & 0x1F) << 10;
                    color4[2] |= blend2((color_a >> 10) & 0x1F, (color_b >> 10) & 0x1F) << 10;
                    color4[1] |= blend((color_a >> 5) & 0x1F, (color_b >> 5) & 0x1F) << 5;
                    color4[2] |= blend2((color_a >> 5) & 0x1F, (color_b >> 5) & 0x1F) << 5;
                    color4[1] |= blend(color_a & 0x1F, color_b & 0x1F);
                    color4[2] |= blend2(color_a & 0x1F, color_b & 0x1F);
                    if ((data.len() - pos) as i64) < (n_blocks as i64) * 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    while n_blocks > 0 {
                        if total_blocks < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut block_ptr = row_ptr + pixel_ptr;
                        for _ in 0..4 {
                            let index = data[pos];
                            pos += 1;
                            for px in 0..4 {
                                let idx = ((index >> (2 * (3 - px))) & 0x03) as usize;
                                put16(&mut self.plane, block_ptr, color4[idx]);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        pixel_ptr += 4;
                        if pixel_ptr >= w as i64 {
                            pixel_ptr = 0;
                            row_ptr += stride as i64 * 4;
                        }
                        total_blocks -= 1;
                        n_blocks -= 1;
                    }
                }
                0x00 => {
                    if data.len() - pos < 30 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if total_blocks < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut block_ptr = row_ptr + pixel_ptr;
                    for py in 0..4 {
                        for px in 0..4 {
                            let mut ca = color_a;
                            if py != 0 || px != 0 {
                                ca = be16at(pos);
                                pos += 2;
                            }
                            put16(&mut self.plane, block_ptr, ca);
                            block_ptr += 1;
                        }
                        block_ptr += row_inc;
                    }
                    pixel_ptr += 4;
                    if pixel_ptr >= w as i64 {
                        pixel_ptr = 0;
                        row_ptr += stride as i64 * 4;
                    }
                    total_blocks -= 1;
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_RGB555;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        Ok(frame)
    }
}

impl Decoder for RpzaDecoder {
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
        self.plane.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RPZA
    }

    fn name(&self) -> &'static str {
        "rpza"
    }
}
