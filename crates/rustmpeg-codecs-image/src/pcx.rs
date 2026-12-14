//! PCX decoder — port of `libavcodec/pcx.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn rle_decode(data: &[u8], pos: &mut usize, dst: &mut [u8], compressed: bool) -> Result<(), i32> {
    let bps = dst.len();
    if compressed {
        let mut i = 0usize;
        while i < bps && *pos < data.len() {
            let mut run = 1usize;
            let mut value = data[*pos];
            *pos += 1;
            if value >= 0xC0 && *pos < data.len() {
                run = (value & 0x3F) as usize;
                value = data[*pos];
                *pos += 1;
            }
            while i < bps && run > 0 {
                dst[i] = value;
                i += 1;
                run -= 1;
            }
        }
        for b in &mut dst[i..] {
            *b = 0;
        }
    } else {
        let n = bps.min(data.len() - *pos);
        dst[..n].copy_from_slice(&data[*pos..*pos + n]);
        *pos += n;
        for b in &mut dst[n..] {
            *b = 0;
        }
    }
    Ok(())
}

/// PCX decoder.
#[derive(Debug)]
pub struct PcxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PcxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PcxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 128 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data[0] != 0x0A || data[1] > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compressed = data[2] != 0;
        let bpp = data[3] as usize;
        let le16 = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]) as i32;
        let (xmin, ymin, xmax, ymax) = (le16(4), le16(6), le16(8), le16(10));
        if xmax < xmin || ymax < ymin {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = (xmax - xmin + 1) as usize;
        let h = (ymax - ymin + 1) as usize;
        let nplanes = data[65] as usize;
        let bytes_per_line = u16::from_le_bytes([data[66], data[67]]) as usize;
        let bytes_per_scanline = nplanes * bytes_per_line;
        if bytes_per_scanline < (w * bpp * nplanes + 7) / 8
            || (!compressed && bytes_per_scanline > (data.len() - 128) / h.max(1))
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let pix_fmt = match (nplanes << 8) + bpp {
            0x0308 => AV_PIX_FMT_RGB24,
            0x0108 | 0x0104 | 0x0102 | 0x0101 | 0x0401 | 0x0301 | 0x0201 => AV_PIX_FMT_PAL8,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let mut pos = 128usize;
        let bpp_bytes = if pix_fmt == AV_PIX_FMT_RGB24 { 3 } else { 1 };
        let mut plane = vec![0u8; w * h * bpp_bytes];
        let mut scanline = vec![0u8; bytes_per_scanline];
        if nplanes == 3 && bpp == 8 {
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                for x in 0..w {
                    plane[y * w * 3 + x * 3] = scanline[x];
                    plane[y * w * 3 + x * 3 + 1] = scanline[x + bytes_per_line];
                    plane[y * w * 3 + x * 3 + 2] = scanline[x + bytes_per_line * 2];
                }
            }
        } else if nplanes == 1 && bpp == 8 {
            if data.len() < 769 {
                return Err(AVERROR_INVALIDDATA);
            }
            let palstart = data.len() - 769;
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                plane[y * w..y * w + w].copy_from_slice(&scanline[..w]);
            }
            if pos != palstart {
                pos = palstart;
            }
            if data[pos] != 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += 1;
        } else if nplanes == 1 {
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                // unpack bpp-bit pixels MSB-first
                let mut bitpos = 0usize;
                for x in 0..w {
                    let mut v = 0u8;
                    for _ in 0..bpp {
                        let byte = scanline[bitpos / 8];
                        let bit = (byte >> (7 - (bitpos % 8))) & 1;
                        v = (v << 1) | bit;
                        bitpos += 1;
                    }
                    plane[y * w + x] = v;
                }
            }
        } else {
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                for x in 0..w {
                    let m = 0x80u8 >> (x & 7);
                    let mut v = 0u8;
                    for i in (0..nplanes).rev() {
                        v <<= 1;
                        v += (scanline[i * bytes_per_line + (x >> 3)] & m != 0) as u8;
                    }
                    plane[y * w + x] = v;
                }
            }
        }
        let mut pal = vec![0u8; 1024];
        if nplanes == 1 && bpp == 8 {
            for i in 0..256 {
                if pos + i * 3 + 2 < data.len() {
                    let v = 0xFF00_0000u32
                        | ((data[pos + i * 3] as u32) << 16)
                        | ((data[pos + i * 3 + 1] as u32) << 8)
                        | data[pos + i * 3 + 2] as u32;
                    pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        } else if bpp * nplanes == 1 {
            pal[0..4].copy_from_slice(&0xFF00_0000u32.to_le_bytes());
            pal[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        } else if bpp < 8 {
            for i in 0..16 {
                let o = 16 + i * 3;
                if o + 2 < data.len() {
                    let v = 0xFF00_0000u32
                        | ((data[o] as u32) << 16)
                        | ((data[o + 1] as u32) << 8)
                        | data[o + 2] as u32;
                    pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = (w * bpp_bytes) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for PcxDecoder {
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
        AV_CODEC_ID_PCX
    }

    fn name(&self) -> &'static str {
        "pcx"
    }
}
