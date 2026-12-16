//! XWD decoder — port of `libavcodec/xwddec.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XWD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const HDR: usize = 100;

/// XWD decoder.
#[derive(Debug)]
pub struct XwdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for XwdDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl XwdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < HDR {
            return Err(AVERROR_INVALIDDATA);
        }
        let be32 = |d: &[u8], o: usize| -> u32 {
            u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
        };
        let header_size = be32(data, 0) as usize;
        let version = be32(data, 4);
        if version != 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < header_size || header_size < HDR {
            return Err(AVERROR_INVALIDDATA);
        }
        let pixformat = be32(data, 8);
        let pixdepth = be32(data, 12);
        let width = be32(data, 16) as usize;
        let height = be32(data, 20) as usize;
        let xoffset = be32(data, 24);
        let be = be32(data, 28);
        let bunit = be32(data, 32);
        let bitorder = be32(data, 36);
        let bpad = be32(data, 40) as usize;
        let bpp = be32(data, 44) as usize;
        let lsize = be32(data, 48) as usize;
        let vclass = be32(data, 52);
        let rgb = [be32(data, 56), be32(data, 60), be32(data, 64)];
        let ncolors = be32(data, 76) as usize;
        if pixformat > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if pixdepth == 0 || pixdepth > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if xoffset != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if be > 1 || bitorder > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bunit != 8 && bunit != 16 && bunit != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bpad != 8 && bpad != 16 && bpad != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bpp == 0 || bpp > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ncolors > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rsize = (width * bpp + bpad - 1) / bpad * bpad / 8;
        if lsize < rsize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = header_size;
        if data.len() - pos < ncolors * 12 + height * lsize {
            return Err(AVERROR_INVALIDDATA);
        }
        if pixformat != 2 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let pix_fmt: i32 = match vclass {
            0 | 1 => {
                if bpp != 1 && bpp != 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if bpp == 1 && pixdepth == 1 {
                    9
                } else if bpp == 8 && pixdepth == 8 {
                    AV_PIX_FMT_GRAY8
                } else {
                    -1
                }
            }
            2 | 3 => {
                if bpp == 8 {
                    AV_PIX_FMT_PAL8
                } else {
                    -1
                }
            }
            4 | 5 => {
                if bpp != 16 && bpp != 24 && bpp != 32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut f = -1;
                if bpp == 16 && pixdepth == 15 {
                    if rgb == [0x7C00, 0x3E0, 0x1F] {
                        f = if be != 0 { 38 } else { 39 };
                    } else if rgb == [0x1F, 0x3E0, 0x7C00] {
                        f = if be != 0 { 42 } else { 43 };
                    }
                } else if bpp == 16 && pixdepth == 16 {
                    if rgb == [0xF800, 0x7E0, 0x1F] {
                        f = if be != 0 { 36 } else { AV_PIX_FMT_RGB565 };
                    } else if rgb == [0x1F, 0x7E0, 0xF800] {
                        f = if be != 0 { 40 } else { 41 };
                    }
                } else if bpp == 24 {
                    if rgb == [0xFF0000, 0xFF00, 0xFF] {
                        f = if be != 0 { AV_PIX_FMT_RGB24 } else { AV_PIX_FMT_BGR24 };
                    } else if rgb == [0xFF, 0xFF00, 0xFF0000] {
                        f = if be != 0 { AV_PIX_FMT_BGR24 } else { AV_PIX_FMT_RGB24 };
                    }
                } else if bpp == 32 {
                    if rgb == [0xFF0000, 0xFF00, 0xFF] {
                        f = if be != 0 { AV_PIX_FMT_ARGB } else { AV_PIX_FMT_BGRA };
                    } else if rgb == [0xFF, 0xFF00, 0xFF0000] {
                        f = if be != 0 { AV_PIX_FMT_ABGR } else { AV_PIX_FMT_RGBA };
                    }
                }
                pos += ncolors * 12;
                f
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if pix_fmt == -1 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let bpp_bytes = (bpp + 7) / 8;
        let mut plane = vec![0u8; width * height * bpp_bytes];
        if pix_fmt == AV_PIX_FMT_PAL8 {
            // palette entries consumed during header walk below via pos
            let mut pal = vec![0u8; 1024];
            for i in 0..ncolors {
                let o = pos + i * 12;
                let v = 0xFF00_0000u32
                    | ((data[o + 4] as u32) << 16)
                    | ((data[o + 6] as u32) << 8)
                    | data[o + 8] as u32;
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            pos += ncolors * 12;
            let mut frame = AVFrame::new();
            frame.format = pix_fmt;
            frame.width = width as i32;
            frame.height = height as i32;
            for row in 0..height {
                let s = pos + row * lsize;
                plane[row * width * bpp_bytes..row * width * bpp_bytes + rsize]
                    .copy_from_slice(&data[s..s + rsize]);
            }
            frame.linesize[0] = (width * bpp_bytes) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
            return Ok(frame);
        }
        for row in 0..height {
            let s = pos + row * lsize;
            plane[row * width * bpp_bytes..row * width * bpp_bytes + rsize]
                .copy_from_slice(&data[s..s + rsize]);
        }
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = (width * bpp_bytes) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for XwdDecoder {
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
        AV_CODEC_ID_XWD
    }

    fn name(&self) -> &'static str {
        "xwd"
    }
}

// ---------------------------------------------------------------------------
// XWD encoder (`libavcodec/xwdenc.c`)
// ---------------------------------------------------------------------------

use rustmpeg_codec_core::traits::Encoder;
use rustmpeg_util::pixfmt::{av_pix_fmt_flags, AV_PIX_FMT_FLAG_BE};

const XWD_VERSION: u32 = 7;
const XWD_HEADER_SIZE: u32 = 100;
const XWD_CMAP_SIZE: u32 = 12;
const XWD_Z_PIXMAP: u32 = 2;
const XWD_STATIC_GRAY: u32 = 0;
const XWD_PSEUDO_COLOR: u32 = 3;
const XWD_TRUE_COLOR: u32 = 4;
// WINDOW_NAME_SIZE is 11: the C code writes the NUL terminator too.
const WINDOW_NAME: &[u8; 11] = b"lavcxwdenc\0";

// Formats without exported constants in rustmpeg-util::pixfmt.
const AV_PIX_FMT_RGB8: i32 = 20;
const AV_PIX_FMT_BGR8: i32 = 17;
const AV_PIX_FMT_RGB4_BYTE: i32 = 22;
const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
const AV_PIX_FMT_RGB565BE: i32 = 36;
const AV_PIX_FMT_BGR565BE: i32 = 40;
const AV_PIX_FMT_RGB555BE: i32 = 38;
const AV_PIX_FMT_BGR555BE: i32 = 42;

/// `av_get_bits_per_pixel` for the formats the encoder accepts; 0 = unsupported.
/// Note this is the *depth* (5+5+5 = 15, 4-bit paletted = 4), which differs
/// from the container `bpp` chosen in the switch below.
fn xwd_bits_per_pixel(fmt: i32) -> u32 {
    match fmt {
        AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR | AV_PIX_FMT_BGRA | AV_PIX_FMT_RGBA => 32,
        AV_PIX_FMT_BGR24 | AV_PIX_FMT_RGB24 => 24,
        AV_PIX_FMT_RGB565LE | AV_PIX_FMT_RGB565BE | AV_PIX_FMT_BGR565LE
        | AV_PIX_FMT_BGR565BE => 16,
        AV_PIX_FMT_RGB555LE | AV_PIX_FMT_RGB555BE
        | AV_PIX_FMT_BGR555LE | AV_PIX_FMT_BGR555BE => 15,
        AV_PIX_FMT_RGB4_BYTE | AV_PIX_FMT_BGR4_BYTE => 4,
        AV_PIX_FMT_RGB8 | AV_PIX_FMT_BGR8 | AV_PIX_FMT_PAL8 | AV_PIX_FMT_GRAY8 => 8,
        AV_PIX_FMT_MONOWHITE => 1,
        _ => 0,
    }
}

/// `avpriv_set_systematic_pal2` for the formats the XWD encoder reaches.
/// `avpriv_set_systematic_pal2`: `pal[i] = b + (g << 8) + (r << 16) + (0xFFU << 24)`
/// in wrapping 32-bit arithmetic - BGR4_BYTE's blue overflows into green.
fn systematic_pal(fmt: i32) -> [u32; 256] {
    let mut pal = [0u32; 256];
    for i in 0..256u32 {
        let (r, g, b) = match fmt {
            AV_PIX_FMT_RGB8 => ((i >> 5) * 36, ((i >> 2) & 7) * 36, (i & 3) * 85),
            AV_PIX_FMT_BGR8 => ((i & 7) * 36, ((i >> 3) & 7) * 36, (i >> 6) * 85),
            AV_PIX_FMT_RGB4_BYTE => ((i >> 3) * 255, ((i >> 1) & 3) * 85, (i & 1) * 255),
            AV_PIX_FMT_BGR4_BYTE => ((i & 1) * 255, ((i >> 1) & 3) * 85, (i >> 3) * 255),
            AV_PIX_FMT_GRAY8 => (i, i, i),
            _ => (0, 0, 0),
        };
        pal[i as usize] = b
            .wrapping_add(g << 8)
            .wrapping_add(r << 16)
            .wrapping_add(0xFF00_0000);
    }
    pal
}

/// XWD (X Window Dump) encoder.
#[derive(Debug)]
pub struct XwdEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    format: i32,
}

impl Default for XwdEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl XwdEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            format: -1,
        }
    }

    fn encode(&self, f: &AVFrame) -> Result<Vec<u8>, i32> {
        let fmt = self.format;
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pixdepth = xwd_bits_per_pixel(fmt);
        if pixdepth == 0 {
            return Err(-22); // EINVAL
        }
        let mut be = u32::from(av_pix_fmt_flags(fmt) & AV_PIX_FMT_FLAG_BE != 0);
        let mut rgb = [0u32; 3];
        let mut bitorder = 0u32;
        let ncolors;
        let bpp;
        let bpad;
        let vclass;
        match fmt {
            AV_PIX_FMT_ARGB | AV_PIX_FMT_BGRA | AV_PIX_FMT_RGBA | AV_PIX_FMT_ABGR => {
                if fmt == AV_PIX_FMT_ARGB || fmt == AV_PIX_FMT_ABGR {
                    be = 1;
                }
                if fmt == AV_PIX_FMT_ABGR || fmt == AV_PIX_FMT_RGBA {
                    rgb = [0xFF, 0xFF00, 0xFF0000];
                } else {
                    rgb = [0xFF0000, 0xFF00, 0xFF];
                }
                bpp = 32;
                pixdepth = 24;
                vclass = XWD_TRUE_COLOR;
                bpad = 32;
                ncolors = 0;
            }
            AV_PIX_FMT_BGR24 | AV_PIX_FMT_RGB24 => {
                if fmt == AV_PIX_FMT_RGB24 {
                    be = 1;
                }
                bpp = 24;
                vclass = XWD_TRUE_COLOR;
                bpad = 32;
                rgb = [0xFF0000, 0xFF00, 0xFF];
                ncolors = 0;
            }
            AV_PIX_FMT_RGB565LE | AV_PIX_FMT_RGB565BE | AV_PIX_FMT_BGR565LE
            | AV_PIX_FMT_BGR565BE => {
                if fmt == AV_PIX_FMT_BGR565LE || fmt == AV_PIX_FMT_BGR565BE {
                    rgb = [0x1F, 0x7E0, 0xF800];
                } else {
                    rgb = [0xF800, 0x7E0, 0x1F];
                }
                bpp = 16;
                vclass = XWD_TRUE_COLOR;
                bpad = 16;
                ncolors = 0;
            }
            AV_PIX_FMT_RGB555LE | AV_PIX_FMT_RGB555BE | AV_PIX_FMT_BGR555LE
            | AV_PIX_FMT_BGR555BE => {
                if fmt == AV_PIX_FMT_BGR555LE || fmt == AV_PIX_FMT_BGR555BE {
                    rgb = [0x1F, 0x3E0, 0x7C00];
                } else {
                    rgb = [0x7C00, 0x3E0, 0x1F];
                }
                bpp = 16;
                vclass = XWD_TRUE_COLOR;
                bpad = 16;
                ncolors = 0;
            }
            AV_PIX_FMT_RGB8 | AV_PIX_FMT_BGR8 | AV_PIX_FMT_RGB4_BYTE | AV_PIX_FMT_BGR4_BYTE
            | AV_PIX_FMT_PAL8 => {
                bpp = 8;
                vclass = XWD_PSEUDO_COLOR;
                bpad = 8;
                ncolors = 256;
            }
            AV_PIX_FMT_GRAY8 => {
                bpp = 8;
                bpad = 8;
                vclass = XWD_STATIC_GRAY;
                ncolors = 0;
            }
            AV_PIX_FMT_MONOWHITE => {
                be = 1;
                bitorder = 1;
                bpp = 1;
                bpad = 8;
                vclass = XWD_STATIC_GRAY;
                ncolors = 0;
            }
            _ => return Err(-22),
        }
        let row_bytes = (bpp as usize * w + 7) / 8;
        let lsize = (((bpp as usize * w + bpad as usize - 1) / bpad as usize) * bpad as usize) / 8;
        let header_size = XWD_HEADER_SIZE + WINDOW_NAME.len() as u32;
        let out_size = header_size as usize + ncolors as usize * XWD_CMAP_SIZE as usize + h * lsize;
        let mut out = vec![0u8; out_size];
        let mut p = 0usize;
        let mut put32 = |v: u32, p: &mut usize, out: &mut Vec<u8>| {
            out[*p..*p + 4].copy_from_slice(&v.to_be_bytes());
            *p += 4;
        };
        put32(header_size, &mut p, &mut out);
        put32(XWD_VERSION, &mut p, &mut out);
        put32(XWD_Z_PIXMAP, &mut p, &mut out);
        put32(pixdepth, &mut p, &mut out);
        put32(w as u32, &mut p, &mut out);
        put32(h as u32, &mut p, &mut out);
        put32(0, &mut p, &mut out);
        put32(be, &mut p, &mut out);
        put32(32, &mut p, &mut out);
        put32(bitorder, &mut p, &mut out);
        put32(bpad, &mut p, &mut out);
        put32(bpp, &mut p, &mut out);
        put32(lsize as u32, &mut p, &mut out);
        put32(vclass, &mut p, &mut out);
        put32(rgb[0], &mut p, &mut out);
        put32(rgb[1], &mut p, &mut out);
        put32(rgb[2], &mut p, &mut out);
        put32(8, &mut p, &mut out);
        put32(ncolors, &mut p, &mut out);
        put32(ncolors, &mut p, &mut out);
        put32(w as u32, &mut p, &mut out);
        put32(h as u32, &mut p, &mut out);
        put32(0, &mut p, &mut out);
        put32(0, &mut p, &mut out);
        put32(0, &mut p, &mut out);
        out[p..p + WINDOW_NAME.len()].copy_from_slice(WINDOW_NAME);
        p += WINDOW_NAME.len();

        if ncolors != 0 {
            let pal: [u32; 256] = if fmt == AV_PIX_FMT_PAL8 {
                let src = f.plane(1);
                if src.len() < 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut tmp = [0u32; 256];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = u32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
                }
                tmp
            } else {
                systematic_pal(fmt)
            };
            for (i, &val) in pal.iter().enumerate() {
                let red = ((val >> 16) & 0xFF) as u8;
                let green = ((val >> 8) & 0xFF) as u8;
                let blue = (val & 0xFF) as u8;
                out[p..p + 4].copy_from_slice(&(i as u32).to_be_bytes());
                out[p + 4..p + 6].copy_from_slice(&((red as u16) << 8).to_be_bytes());
                out[p + 6..p + 8].copy_from_slice(&((green as u16) << 8).to_be_bytes());
                out[p + 8..p + 10].copy_from_slice(&((blue as u16) << 8).to_be_bytes());
                out[p + 10] = 0x7;
                out[p + 11] = 0;
                p += 12;
            }
        }

        let plane = f.plane(0);
        let ls = f.linesize[0];
        if ls <= 0 || (row_bytes > 0 && plane.len() < (h - 1) * ls as usize + row_bytes) {
            return Err(AVERROR_INVALIDDATA);
        }
        for y in 0..h {
            let src = y * ls as usize;
            out[p..p + row_bytes].copy_from_slice(&plane[src..src + row_bytes]);
            p += row_bytes;
            // lsize - row_bytes zero padding is already in the vector.
            p += lsize - row_bytes;
        }
        debug_assert_eq!(p, out_size);
        Ok(out)
    }
}

impl Encoder for XwdEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || xwd_bits_per_pixel(par.format) == 0 {
            return Err(-22);
        }
        self.width = par.width;
        self.height = par.height;
        self.format = par.format;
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
        AV_CODEC_ID_XWD
    }

    fn name(&self) -> &'static str {
        "xwd"
    }
}
