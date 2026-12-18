//! Renderware TXD image decoder — port of `libavcodec/txd.c` including the
//! `texturedsp.c` DXT1/DXT3 block decoders it calls.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TXD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const TXD_DXT1: u32 = 0x3154_5844;
const TXD_DXT3: u32 = 0x3354_5844;

/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;

/// `GetByteContext` subset (reads past the end yield 0, skips clamp).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn get_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    fn get_le16(&mut self) -> u16 {
        u16::from_le_bytes([self.get_byte(), self.get_byte()])
    }

    fn get_le32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    fn get_be32(&mut self) -> u32 {
        u32::from_be_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    fn skip(&mut self, n: usize) {
        self.pos += n.min(self.bytes_left());
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_into(&mut self, dst: &mut [u8]) {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        for b in &mut dst[n..] {
            *b = 0;
        }
        self.pos += n;
    }
}

/// `RGBA(r,g,b,a)` from texturedsp.c.
fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

fn extract_color(colors: &mut [u32; 4], color0: u16, color1: u16, dxtn: bool, alpha: u8) {
    let mut tmp = (color0 >> 11) as i32 * 255 + 16;
    let r0 = ((tmp / 32 + tmp) / 32) as u8;
    tmp = ((color0 & 0x07E0) >> 5) as i32 * 255 + 32;
    let g0 = ((tmp / 64 + tmp) / 64) as u8;
    tmp = (color0 & 0x001F) as i32 * 255 + 16;
    let b0 = ((tmp / 32 + tmp) / 32) as u8;

    let mut tmp = (color1 >> 11) as i32 * 255 + 16;
    let r1 = ((tmp / 32 + tmp) / 32) as u8;
    tmp = ((color1 & 0x07E0) >> 5) as i32 * 255 + 32;
    let g1 = ((tmp / 64 + tmp) / 64) as u8;
    tmp = (color1 & 0x001F) as i32 * 255 + 16;
    let b1 = ((tmp / 32 + tmp) / 32) as u8;

    let a = if dxtn { 0 } else { 255 };
    if dxtn || color0 > color1 {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba(
            ((2 * r0 as i32 + r1 as i32) / 3) as u8,
            ((2 * g0 as i32 + g1 as i32) / 3) as u8,
            ((2 * b0 as i32 + b1 as i32) / 3) as u8,
            a,
        );
        colors[3] = rgba(
            ((2 * r1 as i32 + r0 as i32) / 3) as u8,
            ((2 * g1 as i32 + g0 as i32) / 3) as u8,
            ((2 * b1 as i32 + b0 as i32) / 3) as u8,
            a,
        );
    } else {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba(
            ((r0 as i32 + r1 as i32) / 2) as u8,
            ((g0 as i32 + g1 as i32) / 2) as u8,
            ((b0 as i32 + b1 as i32) / 2) as u8,
            a,
        );
        colors[3] = rgba(0, 0, 0, alpha);
    }
}

/// Write one pixel of a 4x4 block, clamped to the visible frame area.
fn put_block_pixel(
    dst: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    x: usize,
    y: usize,
    pixel: u32,
) {
    let px = bx + x;
    let py = by + y;
    if px >= width || py >= height {
        return;
    }
    let off = py * stride + px * 4;
    if off + 4 <= dst.len() {
        dst[off..off + 4].copy_from_slice(&pixel.to_le_bytes());
    }
}

/// `dxt1_block()`: decompress one 4x4 DXT1 block (8 bytes consumed).
fn dxt1_block(
    dst: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    block: &[u8],
) -> usize {
    let color0 = u16::from_le_bytes([block[0], block[1]]);
    let color1 = u16::from_le_bytes([block[2], block[3]]);
    let mut code = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let mut colors = [0u32; 4];
    extract_color(&mut colors, color0, color1, false, 255);
    for y in 0..4 {
        for x in 0..4 {
            let pixel = colors[(code & 3) as usize];
            code >>= 2;
            put_block_pixel(dst, stride, width, height, bx, by, x, y, pixel);
        }
    }
    8
}

/// `dxt3_block()`: decompress one 4x4 DXT3 block (16 bytes consumed).
fn dxt3_block(
    dst: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    block: &[u8],
) -> usize {
    let color0 = u16::from_le_bytes([block[8], block[9]]);
    let color1 = u16::from_le_bytes([block[10], block[11]]);
    let mut code = u32::from_le_bytes([block[12], block[13], block[14], block[15]]);
    let mut colors = [0u32; 4];
    extract_color(&mut colors, color0, color1, true, 0);
    for y in 0..4 {
        let alpha_code = u16::from_le_bytes([block[2 * y], block[2 * y + 1]]);
        let alpha_values = [
            ((alpha_code >> 0) & 0x0F) as u8 * 17,
            ((alpha_code >> 4) & 0x0F) as u8 * 17,
            ((alpha_code >> 8) & 0x0F) as u8 * 17,
            ((alpha_code >> 12) & 0x0F) as u8 * 17,
        ];
        for x in 0..4 {
            let alpha = alpha_values[x];
            let pixel = colors[(code & 3) as usize] | ((alpha as u32) << 24);
            code >>= 2;
            put_block_pixel(dst, stride, width, height, bx, by, x, y, pixel);
        }
    }
    16
}

/// TXD decoder.
#[derive(Debug)]
pub struct TxdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for TxdDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl TxdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 88 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = ByteReader::new(data);
        let version = gb.get_le32();
        gb.skip(72);
        let d3d_format = gb.get_le32();
        let w = gb.get_le16() as usize;
        let h = gb.get_le16() as usize;
        let depth = gb.get_byte();
        gb.skip(2);
        let flags = gb.get_byte();

        if !(8..=9).contains(&version) {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        let pix_fmt: i32;
        if depth == 8 {
            pix_fmt = AV_PIX_FMT_PAL8;
            if gb.bytes_left() < w * h + 4 * 256 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if depth == 16 {
            pix_fmt = AV_PIX_FMT_RGBA;
            match d3d_format {
                0 if flags & 1 == 0 => {
                    return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                }
                0 | TXD_DXT1 => {
                    if gb.bytes_left() < ((w + 3) / 4) * ((h + 3) / 4) * 8 + 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                TXD_DXT3 => {
                    if gb.bytes_left() < ((w + 3) / 4) * ((h + 3) / 4) * 16 + 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
            }
        } else if depth == 32 {
            pix_fmt = AV_PIX_FMT_RGBA;
            if d3d_format != 0x15 && d3d_format != 0x16 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if gb.bytes_left() < h * w * 4 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let linesize = w * if pix_fmt == AV_PIX_FMT_PAL8 { 1 } else { 4 };
        let mut plane = {
            let mut v = Vec::new();
            if v.try_reserve_exact(linesize * h).is_err() {
                return Err(-12);
            }
            v.resize(linesize * h, 0);
            v
        };
        let mut pal = [0u8; AVPALETTE_SIZE];

        if depth == 8 {
            for y in 0..256 {
                let v = gb.get_be32();
                let p = (v >> 8).wrapping_add(v << 24);
                pal[y * 4..y * 4 + 4].copy_from_slice(&p.to_le_bytes());
            }
            gb.skip(4);
            for y in 0..h {
                gb.read_into(&mut plane[y * linesize..y * linesize + w]);
            }
        } else if depth == 16 {
            gb.skip(4);
            match d3d_format {
                0 | TXD_DXT1 => {
                    for j in (0..h).step_by(4) {
                        for i in (0..w).step_by(4) {
                            let mut block = [0u8; 8];
                            gb.read_into(&mut block);
                            let _step = dxt1_block(&mut plane, linesize, w, h, i, j, &block);
                        }
                    }
                }
                TXD_DXT3 => {
                    for j in (0..h).step_by(4) {
                        for i in (0..w).step_by(4) {
                            let mut block = [0u8; 16];
                            gb.read_into(&mut block);
                            let _step = dxt3_block(&mut plane, linesize, w, h, i, j, &block);
                        }
                    }
                }
                _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
            }
        } else if depth == 32 {
            match d3d_format {
                0x15 | 0x16 => {
                    for y in 0..h {
                        gb.read_into(&mut plane[y * linesize..y * linesize + w * 4]);
                    }
                }
                _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
            frame.linesize[1] = AVPALETTE_SIZE as i32;
        }
        frame.pict_type = rustmpeg_util::frame::picture_type::I;
        Ok(frame)
    }
}

impl Decoder for TxdDecoder {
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
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TXD
    }

    fn name(&self) -> &'static str {
        "txd"
    }
}
