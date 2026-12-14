//! Binary text / XBIN / IDF decoders - port of bintext.c.

use crate::cga_font::CGA_FONT;
use crate::vga16_font::VGA16_FONT;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

pub const CGA_PALETTE: [u32; 16] = [
    0xFF00_0000, 0xFF00_00AA, 0xFF00_AA00, 0xFF00_AAAA, 0xFFAA_0000, 0xFFAA_00AA, 0xFFAA_5500, 0xFFAA_AAAA,
    0xFF55_5555, 0xFF55_55FF, 0xFF55_FF55, 0xFF55_FFFF, 0xFFFF_5555, 0xFFFF_55FF, 0xFFFF_FF55, 0xFFFF_FFFF,
];

fn draw_char(frame: &mut [u8], stride: usize, x: usize, y: usize, font: &[u8], font_h: i32, c: u8, fg: u8, bg: u8) {
    let h = font_h as usize;
    for row in 0..h {
        let bits = font[(c as usize) * h + row];
        for col in 0..8 {
            let v = if (bits >> (7 - col)) & 1 == 1 { fg } else { bg };
            frame[(y + row) * stride + x + col] = v;
        }
    }
}

#[derive(Debug)]
pub struct BinTextDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    codec_id: i32,
    font: Vec<u8>,
    font_height: i32,
    palette: [u8; 64],
}

impl Default for BinTextDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            codec_id: AV_CODEC_ID_BINTEXT,
            font: CGA_FONT.to_vec(),
            font_height: 8,
            palette: [0; 64],
        }
    }
}

impl BinTextDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if (width / 8) * (height / self.font_height) / 256 > data.len() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut plane = vec![0u8; (width * height) as usize];
        let stride = width as usize;
        let (mut x, mut y) = (0usize, 0usize);
        let mut draw = |plane: &mut Vec<u8>, x: &mut usize, y: &mut usize, c: u8, a: u8, font: &[u8], fh: i32| {
            if *y > (height - fh) as usize {
                return;
            }
            draw_char(plane, stride, *x, *y, font, fh, c, a & 0x0F, a >> 4);
            *x += 8;
            if *x > (width - 8) as usize {
                *x = 0;
                *y += fh as usize;
            }
        };
        let font = self.font.clone();
        let fh = self.font_height;
        if self.codec_id == AV_CODEC_ID_XBIN {
            let mut pos = 0usize;
            while pos + 2 <= data.len() {
                let typ = data[pos] >> 6;
                let count = ((data[pos] & 0x3F) + 1) as usize;
                pos += 1;
                match typ {
                    0 => {
                        for _ in 0..count {
                            if pos + 1 >= data.len() {
                                break;
                            }
                            draw(&mut plane, &mut x, &mut y, data[pos], data[pos + 1], &font, fh);
                            pos += 2;
                        }
                    }
                    1 => {
                        if pos >= data.len() {
                            break;
                        }
                        let c = data[pos];
                        pos += 1;
                        for _ in 0..count {
                            if pos >= data.len() {
                                break;
                            }
                            draw(&mut plane, &mut x, &mut y, c, data[pos], &font, fh);
                            pos += 1;
                        }
                    }
                    2 => {
                        if pos >= data.len() {
                            break;
                        }
                        let a = data[pos];
                        pos += 1;
                        for _ in 0..count {
                            if pos >= data.len() {
                                break;
                            }
                            draw(&mut plane, &mut x, &mut y, data[pos], a, &font, fh);
                            pos += 1;
                        }
                    }
                    _ => {
                        if pos + 1 >= data.len() {
                            break;
                        }
                        let (c, a) = (data[pos], data[pos + 1]);
                        pos += 2;
                        for _ in 0..count {
                            draw(&mut plane, &mut x, &mut y, c, a, &font, fh);
                        }
                    }
                }
            }
        } else if self.codec_id == AV_CODEC_ID_IDF {
            let mut pos = 0usize;
            while pos + 2 <= data.len() {
                if u16::from_le_bytes([data[pos], data[pos + 1]]) == 1 {
                    if pos + 6 > data.len() {
                        break;
                    }
                    let n = data[pos + 2] as usize;
                    for _ in 0..n {
                        draw(&mut plane, &mut x, &mut y, data[pos + 4], data[pos + 5], &font, fh);
                    }
                    pos += 6;
                } else {
                    draw(&mut plane, &mut x, &mut y, data[pos], data[pos + 1], &font, fh);
                    pos += 2;
                }
            }
        } else {
            let mut pos = 0usize;
            while pos + 1 < data.len() {
                draw(&mut plane, &mut x, &mut y, data[pos], data[pos + 1], &font, fh);
                pos += 2;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 11; // PAL8
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
        frame.linesize[0] = width;
        frame.linesize[1] = 64;
        Ok(frame)
    }
}

impl Decoder for BinTextDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_id = par.codec_id;
        let ed = &par.extradata;
        let (mut font_height, mut flags) = if !ed.is_empty() {
            if ed.len() < 2 || ed[0] == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            (ed[0] as i32, ed[1])
        } else {
            (8, 0u8)
        };
        if ed.len() >= 2 {
            let need = 2 + (flags & 1 != 0) as usize * 48 + (flags & 2 != 0) as usize * font_height as usize * 256;
            if ed.len() < need {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut p = 2usize.min(ed.len());
        if flags & 1 != 0 {
            for i in 0..16 {
                let be24 = ((ed[p] as u32) << 16) | ((ed[p + 1] as u32) << 8) | ed[p + 2] as u32;
                p += 3;
                let v = 0xFF00_0000 | (be24 << 2) | ((be24 >> 4) & 0x30303);
                self.palette[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for i in 0..16 {
                self.palette[i * 4..i * 4 + 4].copy_from_slice(&CGA_PALETTE[i].to_le_bytes());
            }
        }
        if flags & 2 != 0 {
            let n = (font_height as usize * 256).min(ed.len().saturating_sub(p));
            self.font = ed[p..p + n].to_vec();
            self.font_height = font_height;
        } else if font_height == 16 {
            self.font = VGA16_FONT.to_vec();
            self.font_height = 16;
        } else {
            if font_height != 8 {
                font_height = 8;
            }
            self.font = CGA_FONT.to_vec();
            self.font_height = 8;
        }
        let _ = flags;
        if self.width < 8 || self.height < self.font_height {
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
        self.codec_id
    }
    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_XBIN => "xbin",
            AV_CODEC_ID_IDF => "idf",
            _ => "bintext",
        }
    }
}
