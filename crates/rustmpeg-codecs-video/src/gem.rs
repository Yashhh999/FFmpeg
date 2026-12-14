//! GEM Raster decoder — port of `libavcodec/gemdec.c`
//! (bit-plane byte mode + byte mode, copy/run/pattern ops).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GEM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const GEM_COLOR_PALETTE: [u32; 16] = [
    0xFFFFFFFF, 0xFFFF0000, 0xFF00FF00, 0xFFFFFF00,
    0xFF0000FF, 0xFFFF00FF, 0xFF00FFFF, 0xFFAEAEAE,
    0xFF555555, 0xFFAE0000, 0xFF00AE00, 0xFFAEAE00,
    0xFF0000AE, 0xFFAE00AE, 0xFF00AEAE, 0xFF000000,
];

const GEM_GRAY: [u8; 256] = [
    0xFF, 0x7F, 0xBF, 0x3F, 0xDF, 0x5F, 0x9F, 0x1F, 0xEF, 0x6F, 0xAF, 0x2F, 0xCF, 0x4F, 0x8F, 0x0F,
    0xF7, 0x77, 0xB7, 0x37, 0xD7, 0x57, 0x97, 0x17, 0xE7, 0x67, 0xA7, 0x27, 0xC7, 0x47, 0x87, 0x07,
    0xFB, 0x7B, 0xBB, 0x3B, 0xDB, 0x5B, 0x9B, 0x1B, 0xEB, 0x6B, 0xAB, 0x2B, 0xCB, 0x4B, 0x8B, 0x0B,
    0xF3, 0x73, 0xB3, 0x33, 0xD3, 0x53, 0x93, 0x13, 0xE3, 0x63, 0xA3, 0x23, 0xC3, 0x43, 0x83, 0x03,
    0xFD, 0x7D, 0xBD, 0x3D, 0xDD, 0x5D, 0x9D, 0x1D, 0xED, 0x6D, 0xAD, 0x2D, 0xCD, 0x4D, 0x8D, 0x0D,
    0xF5, 0x75, 0xB5, 0x35, 0xD5, 0x55, 0x95, 0x15, 0xE5, 0x65, 0xA5, 0x25, 0xC5, 0x45, 0x85, 0x05,
    0xF9, 0x79, 0xB9, 0x39, 0xD9, 0x59, 0x99, 0x19, 0xE9, 0x69, 0xA9, 0x29, 0xC9, 0x49, 0x89, 0x09,
    0xF1, 0x71, 0xB1, 0x31, 0xD1, 0x51, 0x91, 0x11, 0xE1, 0x61, 0xA1, 0x21, 0xC1, 0x41, 0x81, 0x01,
    0xFE, 0x7E, 0xBE, 0x3E, 0xDE, 0x5E, 0x9E, 0x1E, 0xEE, 0x6E, 0xAE, 0x2E, 0xCE, 0x4E, 0x8E, 0x0E,
    0xF6, 0x76, 0xB6, 0x36, 0xD6, 0x56, 0x96, 0x16, 0xE6, 0x66, 0xA6, 0x26, 0xC6, 0x46, 0x86, 0x06,
    0xFA, 0x7A, 0xBA, 0x3A, 0xDA, 0x5A, 0x9A, 0x1A, 0xEA, 0x6A, 0xAA, 0x2A, 0xCA, 0x4A, 0x8A, 0x0A,
    0xF2, 0x72, 0xB2, 0x32, 0xD2, 0x52, 0x92, 0x12, 0xE2, 0x62, 0xA2, 0x22, 0xC2, 0x42, 0x82, 0x02,
    0xFC, 0x7C, 0xBC, 0x3C, 0xDC, 0x5C, 0x9C, 0x1C, 0xEC, 0x6C, 0xAC, 0x2C, 0xCC, 0x4C, 0x8C, 0x0C,
    0xF4, 0x74, 0xB4, 0x34, 0xD4, 0x54, 0x94, 0x14, 0xE4, 0x64, 0xA4, 0x24, 0xC4, 0x44, 0x84, 0x04,
    0xF8, 0x78, 0xB8, 0x38, 0xD8, 0x58, 0x98, 0x18, 0xE8, 0x68, 0xA8, 0x28, 0xC8, 0x48, 0x88, 0x08,
    0xF0, 0x70, 0xB0, 0x30, 0xD0, 0x50, 0x90, 0x10, 0xE0, 0x60, 0xA0, 0x20, 0xC0, 0x40, 0x80, 0x00,
];

fn be16(d: &[u8], o: usize) -> i32 {
    i16::from_be_bytes([d[o], d[o + 1]]) as i32
}

/// GEM decoder.
#[derive(Debug)]
pub struct GemDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for GemDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl GemDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gp = 2usize; // header starts after 2-byte magic/unknown
        let header_size = be16(data, gp) as usize;
        gp += 2;
        if header_size < 8 || data.len() <= header_size * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes = be16(data, gp);
        let pattern_size = be16(data, gp + 2) as usize;
        gp += 4;
        let _sar_num = be16(data, gp);
        let _sar_den = be16(data, gp + 2);
        gp += 4;
        let width = be16(data, gp) as usize;
        let height = be16(data, gp + 2) as usize;
        gp += 4;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut row_width = (width + 7) / 8;
        let mut byte_mode = false;
        let mut count_scalar = 1usize;
        let (pix_fmt, pixel_size) = if header_size == 9 {
            let cs = be16(data, gp);
            gp += 2;
            if cs != 3 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            count_scalar = 3;
            planes = 24;
            (AV_PIX_FMT_BGR24, 3usize)
        } else if planes == 15 {
            (39 + 1, 2usize) // BGR555LE = 40
        } else if planes == 16 {
            (46, 2usize) // RGB565BE? upstream: RGB565BE; LE host stores BE bytes
        } else if planes == 24 {
            (AV_PIX_FMT_RGB24, 3usize)
        } else if planes == 32 {
            (AV_PIX_FMT_0RGB, 4usize)
        } else {
            (AV_PIX_FMT_PAL8, 1usize)
        };
        let _ = pix_fmt;
        let tag: u32 = if header_size >= 11 && gp + 4 <= data.len() {
            u32::from_be_bytes(data[gp..gp + 4].try_into().unwrap())
        } else {
            0
        };
        const TAG_STTT: u32 = u32::from_be_bytes(*b"STTT");
        const TAG_TIMG: u32 = u32::from_be_bytes(*b"TIMG");
        const TAG_XIMG: u32 = u32::from_be_bytes(*b"XIMG");
        if tag == TAG_STTT && planes != 4 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if tag == TAG_TIMG && planes != 15 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if tag == TAG_XIMG && ![1, 2, 4, 8, 16, 24, 32].contains(&planes) {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if tag == 0 && ![1, 2, 3, 4, 8, 16, 24].contains(&planes) {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        let out_bpp = pixel_size;
        let mut plane = vec![0u8; width * height * out_bpp];
        let mut palette = [0u32; 256];

        // header-dependent palette / mode setup (upstream order)
        if tag == TAG_STTT {
            gp += 6;
            for i in 0..(1usize << planes) {
                let v = be16(data, gp);
                gp += 2;
                let r = ((v >> 8) & 0x7) << 5;
                let g = ((v >> 4) & 0x7) << 5;
                let b = (v & 0x7) << 5;
                palette[i] = 0xFF00_0000u32 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
            }
        } else if tag == TAG_TIMG {
            gp += 4;
        } else if tag == TAG_XIMG {
            gp += 6;
            if planes <= 8 {
                for i in 0..(1usize << planes) {
                    let r = (be16(data, gp) * 51 + 100) / 200;
                    gp += 2;
                    let g = (be16(data, gp) * 51 + 100) / 200;
                    gp += 2;
                    let b = (be16(data, gp) * 51 + 100) / 200;
                    gp += 2;
                    palette[i] = 0xFF00_0000u32 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                }
            } else if planes == 16 {
                planes = 1;
                row_width = ((width + 7) / 8) * 8 * pixel_size;
                byte_mode = true;
            } else if planes == 24 {
                planes = 1;
                row_width = ((width + 15) / 16) * 16 * pixel_size;
                byte_mode = true;
            } else if planes == 32 {
                planes = 1;
                row_width = width * pixel_size;
                byte_mode = true;
            }
        } else if planes == 1 {
            palette[0] = 0xFFFF_FFFF;
            palette[1] = 0xFF00_0000;
        } else if planes == 2 || planes == 3 || planes == 4 {
            if header_size == 9 + (1usize << planes) {
                gp += 2;
                for i in 0..(1usize << planes) {
                    let v = be16(data, gp);
                    gp += 2;
                    let r = ((v >> 8) & 0x7) << 5;
                    let g = ((v >> 4) & 0x7) << 5;
                    let b = (v & 0x7) << 5;
                    palette[i] = 0xFF00_0000u32 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                }
            } else {
                palette[..16].copy_from_slice(&GEM_COLOR_PALETTE);
            }
        } else if planes == 8 {
            for i in 0..256 {
                let g = GEM_GRAY[i] as u32;
                palette[i] = 0xFF00_0000u32 | ((g as u32) << 16) | ((g as u32) << 8) | (g as u32);
            }
        } else if planes == 16 || planes == 24 {
            planes = 1;
            row_width = width * pixel_size;
            byte_mode = true;
        }

        let nplanes = planes as usize;
        let mut rows = vec![0u8; nplanes * row_width.max(1)];
        let mut state_y = 0usize;
        let mut state_pl = 0usize;
        let mut vdup = 1usize;
        let mut x = 0usize;
        let mut b = header_size * 2;

        macro_rules! put_lines_bits {
            ($row_off:expr) => {{
                let pl_byte = state_pl / 8;
                let pl_bit = state_pl & 7;
                for yy in 0..vdup {
                    if state_y + yy >= height {
                        break;
                    }
                    for xx in 0..row_width {
                        let rowbyte = rows[$row_off + xx];
                        for i in (0..8).rev() {
                            let px = xx * 8 + (7 - i);
                            if px < width {
                                if rowbyte & (1 << i) != 0 {
                                    plane[(state_y + yy) * width * out_bpp + px * out_bpp + pl_byte] |= 1 << pl_bit;
                                }
                            }
                        }
                    }
                }
                state_pl += 1;
                if state_pl >= nplanes {
                    state_pl = 0;
                    state_y += vdup;
                    vdup = 1;
                }
            }};
        }
        macro_rules! put_lines_bytes {
            ($row_off:expr) => {{
                for yy in 0..vdup {
                    if state_y + yy >= height {
                        break;
                    }
                    plane[(state_y + yy) * width * out_bpp
                        ..(state_y + yy) * width * out_bpp + width * out_bpp]
                        .copy_from_slice(&rows[$row_off..$row_off + width * out_bpp]);
                }
                state_y += vdup;
                vdup = 1;
            }};
        }
        macro_rules! put_byte {
            ($v:expr) => {{
                rows[state_pl * row_width + x] = $v;
                x += 1;
                if x >= row_width {
                    if byte_mode {
                        put_lines_bytes!(state_pl * row_width);
                    } else {
                        put_lines_bits!(state_pl * row_width);
                    }
                    if state_y >= height {
                        return Ok(make_frame(self, pix_fmt, width, height, &plane, &palette));
                    }
                    x = 0;
                }
            }};
        }
        macro_rules! skip_byte {
            () => {{
                x += 1;
                if x >= row_width {
                    if byte_mode {
                        put_lines_bytes!(state_pl * row_width);
                    } else {
                        put_lines_bits!(state_pl * row_width);
                    }
                    if state_y >= height {
                        return Ok(make_frame(self, pix_fmt, width, height, &plane, &palette));
                    }
                    x = 0;
                }
            }};
        }

        while b < data.len() {
            let opcode = data[b];
            b += 1;
            if opcode == 0x80 {
                if b >= data.len() {
                    break;
                }
                let mut count = data[b] as usize;
                b += 1;
                if count == 0 {
                    count = 256;
                }
                count *= count_scalar;
                for _ in 0..count {
                    if b >= data.len() {
                        break;
                    }
                    let v = data[b];
                    b += 1;
                    put_byte!(v);
                }
            } else if opcode != 0 {
                let mut count = (opcode & 0x7F) as usize;
                if count == 0 {
                    count = 256;
                }
                count *= count_scalar;
                let v = if opcode & 0x80 != 0 { 0xFF } else { 0x00 };
                for _ in 0..count {
                    put_byte!(v);
                }
            } else {
                if b >= data.len() {
                    break;
                }
                let mut count = data[b] as usize;
                b += 1;
                if count != 0 {
                    if b + pattern_size > data.len() {
                        break;
                    }
                    count *= count_scalar;
                    let pat_start = b;
                    for _ in 0..count {
                        for k in 0..pattern_size {
                            let v = data[pat_start + k];
                            put_byte!(v);
                        }
                    }
                    b += pattern_size;
                } else {
                    if b >= data.len() {
                        break;
                    }
                    let c2 = data[b];
                    b += 1;
                    if c2 == 0xFF {
                        if b >= data.len() {
                            break;
                        }
                        vdup = data[b] as usize;
                        b += 1;
                        if vdup == 0 {
                            vdup = 256;
                        }
                    } else {
                        for _ in 0..(c2 as usize + 1) {
                            skip_byte!();
                        }
                    }
                }
            }
        }
        Ok(make_frame(self, pix_fmt, width, height, &plane, &palette))
    }
}

fn make_frame(
    _s: &GemDecoder,
    pix_fmt: i32,
    width: usize,
    height: usize,
    plane: &[u8],
    palette: &[u32; 256],
) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.format = pix_fmt;
    frame.width = width as i32;
    frame.height = height as i32;
    let bpp = match pix_fmt {
        AV_PIX_FMT_PAL8 => 1,
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => 3,
        AV_PIX_FMT_0RGB => 4,
        _ => 2,
    };
    frame.linesize[0] = (width * bpp) as i32;
    frame.buf[0] = Some(AVBuffer::from_bytes(plane));
    if pix_fmt == AV_PIX_FMT_PAL8 {
        let mut pal = vec![0u8; 1024];
        for (i, v) in palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
    }
    frame
}

impl Decoder for GemDecoder {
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
        AV_CODEC_ID_GEM
    }

    fn name(&self) -> &'static str {
        "gem"
    }
}
