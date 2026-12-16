//! Sun Rasterfile codec — port of `libavcodec/sunrast.c` (decoder:
//! RT_OLD/RT_STANDARD raw and RT_BYTE_ENCODED RLE paths) and
//! `libavcodec/sunrastenc.c` (gray8/bgr24/pal8/monow, raw and RLE).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SUNRAST;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const RAS_MAGIC: u32 = 0x59a6_6a95;
const RMT_NONE: u32 = 0;
const RMT_EQUAL_RGB: u32 = 1;
const RMT_RAW: u32 = 2;
const RT_STANDARD: u32 = 1;
const RT_BYTE_ENCODED: u32 = 2;
const RT_FORMAT_RGB: u32 = 3;
const RLE_TRIGGER: u8 = 0x80;

fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(d[o..o + 4].try_into().unwrap())
}

/// Sun Rasterfile decoder.
#[derive(Debug)]
pub struct SunrastDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SunrastDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl SunrastDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if be32(data, 0) != RAS_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = be32(data, 4) as usize;
        let h = be32(data, 8) as usize;
        let depth = be32(data, 12) as usize;
        let ty = be32(data, 20);
        let maptype = be32(data, 24);
        let maplength = be32(data, 28) as usize;
        if ty == 0xFFFF || ty == 4 || ty == 5 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if ty > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        if maptype == RMT_RAW {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if maptype > RMT_RAW {
            return Err(AVERROR_INVALIDDATA);
        }
        if maplength > 768 {
            // upstream warns and continues
        }
        let pix_fmt = match depth {
            1 => {
                if maplength != 0 {
                    AV_PIX_FMT_PAL8
                } else {
                    9 // MONOWHITE
                }
            }
            4 => {
                if maplength != 0 {
                    AV_PIX_FMT_PAL8
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            8 => {
                if maplength != 0 {
                    AV_PIX_FMT_PAL8
                } else {
                    AV_PIX_FMT_GRAY8
                }
            }
            24 => {
                if ty == RT_FORMAT_RGB {
                    AV_PIX_FMT_RGB24
                } else {
                    AV_PIX_FMT_BGR24
                }
            }
            32 => {
                if ty == RT_FORMAT_RGB {
                    AV_PIX_FMT_0RGB
                } else {
                    119 // 0BGR (little-endian BGRA alias = name 0bgr)
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let len = (depth * w + 7) >> 3;
        let alen = len + (len & 1);
        let mut buf = 32usize;
        if data.len() - buf < maplength + len * h * 3 / 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bpp = match depth {
            24 => 3,
            32 => 4,
            _ => 1,
        };
        let mut plane = vec![0u8; w * h * bpp];
        let mut palette: Vec<u8> = Vec::new();
        if depth <= 8 && maplength != 0 {
            if maplength % 3 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = maplength / 3;
            palette = vec![0u8; 1024];
            for x in 0..n {
                let v: u32 = 0xFF00_0000
                    | ((data[buf + x] as u32) << 16)
                    | ((data[buf + n + x] as u32) << 8)
                    | (data[buf + 2 * n + x] as u32);
                palette[x * 4..x * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        buf += maplength;

        // Packed intermediate for depth<8 palette unpack (upstream stride
        // quirk: `(w + 15 >> 3) * depth` byte stride for the temp buffer,
        // rows of `len` used bytes; net effect identical bytes per row).
        let unpack_into_pal = pix_fmt == AV_PIX_FMT_PAL8 && depth < 8;
        let mut tmp: Vec<u8> = Vec::new();
        let stride: usize = if unpack_into_pal {
            let ts = (w + 15) / 8 * depth;
            tmp = vec![0u8; ts * h];
            ts
        } else {
            w * bpp
        };

        if ty == RT_BYTE_ENCODED {
            // RLE over packed rows (len bytes per row, alen stride source)
            let mut px = 0usize; // x within row (packed bytes)
            let mut row = 0usize;
            let mut pos = buf;
            while row < h && pos < data.len() {
                let mut run = 1usize;
                let mut value = data[pos];
                pos += 1;
                if value == RLE_TRIGGER {
                    if pos >= data.len() {
                        break;
                    }
                    run = data[pos] as usize + 1;
                    pos += 1;
                    if run != 1 {
                        if pos >= data.len() {
                            break;
                        }
                        value = data[pos];
                        pos += 1;
                    }
                }
                for _ in 0..run {
                    if unpack_into_pal {
                        if px < len {
                            tmp[row * stride + px] = value;
                        }
                    } else if px < len {
                        plane[row * w * bpp + px] = value;
                    }
                    px += 1;
                    if px >= alen {
                        px = 0;
                        row += 1;
                        if row >= h {
                            break;
                        }
                    }
                }
            }
            // remaining rows zero (plane/tmp already zero-initialized)
        } else {
            for row in 0..h {
                if buf + alen > data.len() && buf + len > data.len() {
                    break;
                }
                let n = len.min(data.len() - buf.min(data.len()));
                if unpack_into_pal {
                    tmp[row * stride..row * stride + n].copy_from_slice(&data[buf..buf + n]);
                } else {
                    plane[row * w * bpp..row * w * bpp + n].copy_from_slice(&data[buf..buf + n]);
                }
                buf += alen;
            }
        }

        if unpack_into_pal {
            for row in 0..h {
                let src_row = &tmp[row * stride..row * stride + len];
                let dst = &mut plane[row * w..(row + 1) * w];
                if depth == 1 {
                    for (x, &b) in src_row.iter().enumerate() {
                        for bit in 0..8 {
                            let idx = 8 * x + bit;
                            if idx < w {
                                dst[idx] = (b >> (7 - bit)) & 1;
                            }
                        }
                    }
                } else {
                    for (x, &b) in src_row.iter().enumerate() {
                        if 2 * x < w {
                            dst[2 * x] = b >> 4;
                        }
                        if 2 * x + 1 < w {
                            dst[2 * x + 1] = b & 0xF;
                        }
                    }
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = (w * bpp) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
        }
        Ok(frame)
    }
}

impl Decoder for SunrastDecoder {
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
        AV_CODEC_ID_SUNRAST
    }

    fn name(&self) -> &'static str {
        "sunrast"
    }
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/sunrastenc.c)
// ---------------------------------------------------------------------------

fn put_be32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

/// Sun Rasterfile encoder (`libavcodec/sunrastenc.c`).
#[derive(Debug)]
pub struct SunrastEncoder {
    /// `rle` AVOption (default 1; header type = rle + RT_STANDARD).
    pub rle: bool,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    depth: i32,
    length: i32,
    typ: u32,
    maptype: u32,
    maplength: u32,
    size: usize,
}

impl Default for SunrastEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SunrastEncoder {
    /// Encoder with upstream defaults (`rle = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_rle(true)
    }

    /// Encoder with an explicit `rle` option.
    #[must_use]
    pub fn with_rle(rle: bool) -> Self {
        Self {
            rle,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
            depth: 0,
            length: 0,
            typ: 0,
            maptype: 0,
            maplength: 0,
            size: 0,
        }
    }

    /// `sunrast_image_write_header`.
    fn write_header(&self, out: &mut Vec<u8>) {
        put_be32(out, RAS_MAGIC);
        put_be32(out, self.width as u32);
        put_be32(out, self.height as u32);
        put_be32(out, self.depth as u32);
        put_be32(out, self.length as u32);
        put_be32(out, self.typ);
        put_be32(out, self.maptype);
        put_be32(out, self.maplength);
    }

    /// `sunrast_image_write_image`; returns the RLE data length for the
    /// header update (raw mode keeps the init value).
    fn write_image(&mut self, f: &AVFrame, out: &mut Vec<u8>) -> Result<(), i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        if self.maplength != 0 {
            // palettized: 256 R bytes, then G, then B
            let pal = f.plane(1);
            if pal.len() < 1024 {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = self.maplength as usize / 3;
            let mut rgb = vec![0u8; self.maplength as usize];
            for x in 0..n {
                let pixel = u32::from_le_bytes(pal[4 * x..4 * x + 4].try_into().unwrap());
                rgb[x] = ((pixel >> 16) & 0xFF) as u8;
                rgb[n + x] = ((pixel >> 8) & 0xFF) as u8;
                rgb[2 * n + x] = (pixel & 0xFF) as u8;
            }
            out.extend_from_slice(&rgb);
        }

        let ls = f.linesize[0];
        if ls <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ls = ls as usize;
        let pixels = f.plane(0);
        let len = (self.depth as usize * w + 7) >> 3;
        let alen = len + (len & 1);
        if h > 0 && (h - 1).checked_mul(ls).and_then(|v| v.checked_add(len)).map_or(true, |e| e > pixels.len()) {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.typ == RT_BYTE_ENCODED {
            // GET_VALUE: y >= height ? 0 : x >= len ? ptr[len-1] : ptr[x],
            // with ptr = row base (advanced by linesize on each wrap).
            let get = |y: usize, x: usize| -> u8 {
                if y >= h {
                    0
                } else if x >= len {
                    pixels[y * ls + len - 1]
                } else {
                    pixels[y * ls + x]
                }
            };
            let mut x = 0usize;
            let mut y = 0usize;
            let mut value2 = get(0, 0);
            while y < h {
                let mut run = 1usize;
                let value = value2;
                x += 1;
                if x >= alen {
                    x = 0;
                    y += 1;
                }
                value2 = get(y, x);
                while value2 == value && run < 256 && y < h {
                    x += 1;
                    run += 1;
                    if x >= alen {
                        x = 0;
                        y += 1;
                    }
                    value2 = get(y, x);
                }
                if run > 2 || value == RLE_TRIGGER {
                    out.push(RLE_TRIGGER);
                    out.push((run - 1) as u8);
                    if run > 1 {
                        out.push(value);
                    }
                } else if run == 1 {
                    out.push(value);
                } else {
                    out.extend_from_slice(&(((value as u16) << 8) | value as u16).to_be_bytes());
                }
            }
            self.length = (out.len() - 32 - self.maplength as usize) as i32;
        } else {
            for y in 0..h {
                out.extend_from_slice(&pixels[y * ls..y * ls + len]);
                if len < alen {
                    out.push(0);
                }
            }
        }
        Ok(())
    }

    /// `sunrast_encode_frame`.
    fn encode(&mut self, f: &AVFrame) -> Result<Vec<u8>, i32> {
        let mut out = Vec::with_capacity(self.size);
        self.write_header(&mut out);
        self.write_image(f, &mut out)?;
        if self.typ == RT_BYTE_ENCODED {
            out[16..20].copy_from_slice(&(self.length as u32).to_be_bytes());
        }
        Ok(out)
    }
}

impl Encoder for SunrastEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // adjust boolean option to RT equivalent
        self.typ = u32::from(self.rle) + RT_STANDARD;
        self.maptype = RMT_NONE;
        self.maplength = 0;
        match par.format {
            AV_PIX_FMT_PAL8 => {
                self.maptype = RMT_EQUAL_RGB;
                self.maplength = 3 * 256;
                self.depth = 8;
            }
            AV_PIX_FMT_GRAY8 => self.depth = 8,
            AV_PIX_FMT_MONOWHITE => self.depth = 1,
            AV_PIX_FMT_BGR24 => self.depth = 24,
            _ => return Err(rustmpeg_util::AVERROR_BUG),
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = par.width as usize;
        let h = par.height as usize;
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.length = (h * ((w * self.depth as usize + 15) / 16 * 2)) as i32;
        self.size = 32 + self.maplength as usize + self.length as usize * self.typ as usize;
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
        AV_CODEC_ID_SUNRAST
    }

    fn name(&self) -> &'static str {
        "sunrast"
    }
}
