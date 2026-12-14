//! Commodore CDXL decoder — port of `libavcodec/cdxl.c`
//! (bit-planar/bit-line/chunky import, HAM6/HAM8).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CDXL;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const BIT_PLANAR: u8 = 0x00;
const CHUNKY: u8 = 0x20;
const BIT_LINE: u8 = 0x80;

fn be16(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}

/// CDXL decoder.
#[derive(Debug)]
pub struct CdxlDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for CdxlDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl CdxlDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn import_palette(&self, ty: u8, palette: &[u8], out: &mut [u32]) -> usize {
        if ty == 1 {
            let n = palette.len() / 2;
            for i in 0..n.min(256) {
                let rgb = u16::from_be_bytes([palette[i * 2], palette[i * 2 + 1]]) as u32;
                let r = ((rgb >> 8) & 0xF) * 0x11;
                let g = ((rgb >> 4) & 0xF) * 0x11;
                let b = (rgb & 0xF) * 0x11;
                out[i] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
            }
            n
        } else {
            let n = palette.len() / 3;
            for i in 0..n.min(256) {
                let rgb = ((palette[i * 3] as u32) << 16)
                    | ((palette[i * 3 + 1] as u32) << 8)
                    | palette[i * 3 + 2] as u32;
                out[i] = 0xFF00_0000 | rgb;
            }
            n
        }
    }

    fn import_format(&self, video: &[u8], format: u8, bpp: usize, padded_bits: usize, w: usize, h: usize, out: &mut [u8]) {
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = 0;
            }
        }
        match format {
            BIT_PLANAR => {
                let mut gb = GetBitContext::init_get_bits(video);
                for plane in 0..bpp {
                    for y in 0..h {
                        for x in 0..w {
                            if gb.get_bits1() != 0 {
                                out[y * w + x] |= 1 << plane;
                            }
                        }
                        gb.skip_bits(padded_bits as i32);
                    }
                }
            }
            BIT_LINE => {
                let mut gb = GetBitContext::init_get_bits(video);
                for y in 0..h {
                    for plane in 0..bpp {
                        for x in 0..w {
                            if gb.get_bits1() != 0 {
                                out[y * w + x] |= 1 << plane;
                            }
                        }
                        gb.skip_bits(padded_bits as i32);
                    }
                }
            }
            CHUNKY => {
                let mut pos = 0usize;
                for y in 0..h {
                    let n = (w * 3).min(video.len().saturating_sub(pos));
                    out[y * w * 3..y * w * 3 + n].copy_from_slice(&video[pos..pos + n]);
                    pos += w * 3;
                }
            }
            _ => {}
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ty = data[0];
        let encoding = data[1] & 7;
        let format = data[1] & 0xE0;
        let w = be16(data, 14) as usize;
        let h = be16(data, 16) as usize;
        let bpp = data[19] as i64;
        let palette_size = be16(data, 20) as usize;
        if ty > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ty == 1 && palette_size > 512 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ty == 0 && palette_size > 768 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < palette_size + 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bpp < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if format != BIT_PLANAR && format != BIT_LINE && format != CHUNKY {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let palette = &data[32..32 + palette_size.min(data.len() - 32)];
        let video = &data[32 + palette_size..];
        let aligned_width = if format == CHUNKY {
            w
        } else {
            (w + 15) / 16 * 16
        };
        let padded_bits = aligned_width - w;
        if (video.len() as i64) < (aligned_width as i64 * h as i64 * bpp) / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pix_fmt = if encoding == 0 && palette_size != 0 && bpp <= 8 && format != CHUNKY {
            AV_PIX_FMT_PAL8
        } else if encoding == 1 && (bpp == 6 || bpp == 8) && format != CHUNKY {
            if palette_size != (1usize << (bpp - 1)) {
                return Err(AVERROR_INVALIDDATA);
            }
            AV_PIX_FMT_BGR24
        } else if encoding == 0 && bpp == 24 && format == CHUNKY && palette_size == 0 {
            AV_PIX_FMT_RGB24
        } else {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        };

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        if pix_fmt == AV_PIX_FMT_PAL8 {
            let mut pal32 = [0u32; 256];
            self.import_palette(ty, palette, &mut pal32);
            let mut idxplane = vec![0u8; w * h];
            self.import_format(video, format, bpp as usize, padded_bits, w, h, &mut idxplane);
            frame.linesize[0] = w as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&idxplane));
            let mut pal = vec![0u8; 1024];
            for (i, v) in pal32.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        } else if pix_fmt == AV_PIX_FMT_BGR24 {
            // HAM6/HAM8 through an index buffer
            let mut new_palette = [0u32; 64];
            let nb_colors = self.import_palette(ty, palette, &mut new_palette);
            let mut idxplane = vec![0u8; w * h];
            self.import_format(video, format, bpp as usize, padded_bits, w, h, &mut idxplane);
            let mut out = vec![0u8; w * h * 3];
            for y in 0..h {
                let (mut r, mut g, mut b) = if nb_colors > 0 {
                    (
                        new_palette[0] & 0xFF0000,
                        new_palette[0] & 0xFF00,
                        new_palette[0] & 0xFF,
                    )
                } else {
                    (0, 0, 0)
                };
                for x in 0..w {
                    let index = idxplane[y * w + x];
                    if bpp == 8 {
                        let op = index >> 6;
                        let idx = (index & 63) as usize;
                        match op {
                            0 => {
                                if idx >= nb_colors {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                r = new_palette[idx] & 0xFF0000;
                                g = new_palette[idx] & 0xFF00;
                                b = new_palette[idx] & 0xFF;
                            }
                            1 => b = ((idx as u32) << 2) | (b & 3),
                            2 => r = ((idx as u32) << 18) | (r & (3 << 16)),
                            _ => g = ((idx as u32) << 10) | (g & (3 << 8)),
                        }
                    } else {
                        let op = index >> 4;
                        let idx = (index & 15) as usize;
                        match op {
                            0 => {
                                if idx >= nb_colors {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                r = new_palette[idx] & 0xFF0000;
                                g = new_palette[idx] & 0xFF00;
                                b = new_palette[idx] & 0xFF;
                            }
                            1 => b = idx as u32 * 0x11,
                            2 => r = (idx as u32 * 0x11) << 16,
                            _ => g = (idx as u32 * 0x11) << 8,
                        }
                    }
                    let o = (y * w + x) * 3;
                    out[o] = (b & 0xFF) as u8; // WL24: little-endian BGR
                    out[o + 1] = ((g >> 8) & 0xFF) as u8;
                    out[o + 2] = ((r >> 16) & 0xFF) as u8;
                }
            }
            frame.linesize[0] = (w * 3) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        } else {
            // RGB24 chunky raw
            let mut plane = vec![0u8; w * h * 3];
            self.import_format(video, format, bpp as usize, padded_bits, w, h, &mut plane);
            frame.linesize[0] = (w * 3) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        }
        Ok(frame)
    }
}

impl Decoder for CdxlDecoder {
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
        AV_CODEC_ID_CDXL
    }

    fn name(&self) -> &'static str {
        "cdxl"
    }
}
