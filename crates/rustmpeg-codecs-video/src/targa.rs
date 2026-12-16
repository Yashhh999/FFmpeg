//! Targa image codec - port of targa.c / targaenc.c (release/9.1).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TARGA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_GRAY8, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555LE,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `TargaCompr` (targa.h).
const TGA_PAL: u8 = 1;
const TGA_RGB: u8 = 2;
const TGA_BW: u8 = 3;
const TGA_RLE: u8 = 8;

#[derive(Debug, Default)]
pub struct TargaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl TargaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 18 {
            return Err(AVERROR_INVALIDDATA);
        }
        let idlen = data[0] as usize;
        let pal = data[1];
        let compr = data[2];
        let mut first_clr = u16::from_le_bytes([data[3], data[4]]) as i32;
        let mut colors = u16::from_le_bytes([data[5], data[6]]) as i32;
        let mut csize = data[7] as i32;
        let w = u16::from_le_bytes([data[12], data[13]]) as i32;
        let h = u16::from_le_bytes([data[14], data[15]]) as i32;
        let bpp = data[16] as i32;
        let flags = data[17];
        if pal == 0 && (first_clr != 0 || colors != 0 || csize != 0) {
            first_clr = 0;
            colors = 0;
            csize = 0;
        }
        if data.len() < 18 + idlen + 2 * colors as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 18 + idlen;
        let fmt = match bpp {
            8 => if (compr & !8) == 3 { 8 } else { 11 },
            15 | 16 => rustmpeg_util::av_pix_fmt_from_name("rgb555le").unwrap_or(-1),
            24 => 2,
            32 => rustmpeg_util::av_pix_fmt_from_name("bgra").unwrap_or(-1),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if colors != 0 && (colors + first_clr) > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let depth = ((bpp + 1) >> 3) as usize;
        let img_row = w as usize * depth;
        let interleave: usize = if flags & 0x40 != 0 { 2 } else if flags & 0x80 != 0 { 4 } else { 1 };
        // row order mapping: physical line k in file -> storage row
        // advance_line cycles: line starts at dst base (top or bottom per flags)
        let top_to_bottom = flags & 0x20 != 0;
        let _ = interleave;
        let mut out = vec![0u8; img_row * h as usize];
        let mut palette = vec![0u8; 1024];
        if colors != 0 {
            let pal_sample = match csize {
                32 => 4,
                24 => 3,
                15 | 16 => 2,
                _ => return Err(AVERROR_INVALIDDATA),
            };
            let pal_size = colors as usize * pal_sample;
            if fmt != 11 {
                pos += pal_size;
            } else {
                if data.len() - pos < pal_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                for t in 0..colors as usize {
                    let idx = (first_clr as usize + t) * 4;
                    let v: u32 = match pal_sample {
                        4 => {
                            let v = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                            pos += 4;
                            v
                        }
                        3 => {
                            let v = 0xFF00_0000 | (data[pos] as u32) | ((data[pos + 1] as u32) << 8) | ((data[pos + 2] as u32) << 16);
                            pos += 3;
                            v
                        }
                        _ => {
                            let v0 = u16::from_le_bytes([data[pos], data[pos + 1]]) as u32;
                            pos += 2;
                            let mut v = ((v0 & 0x7C00) << 9) | ((v0 & 0x03E0) << 6) | ((v0 & 0x001F) << 3);
                            v |= (v & 0xE0E0E0) >> 5;
                            0xFF00_0000 | v
                        }
                    };
                    palette[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        // decode rows in file order into storage rows
        let row_of = |file_row: usize| -> usize {
            // C: dst starts bottom (unless TOPTOBOTTOM); advance steps by stride*interleave wrapping.
            let base = if top_to_bottom { 0 } else { h as usize - 1 };
            let mut rows: Vec<usize> = Vec::new();
            let mut cur = base as i64;
            let step = (if top_to_bottom { 1 } else { -1 }) * interleave as i64;
            for _ in 0..h as usize {
                let r = cur.rem_euclid(h as i64) as usize;
                rows.push(r);
                cur += step;
            }
            rows[file_row]
        };
        if compr & 8 != 0 {
            // RLE
            let total = (w * h) as usize;
            let mut filled = 0usize;
            let mut x = 0usize;
            let mut file_row = 0usize;
            while filled < total {
                if pos >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let typ = data[pos];
                pos += 1;
                let mut count = ((typ & 0x7F) + 1) as usize;
                let is_rle = typ & 0x80 != 0;
                if !is_rle {
                    while count > 0 {
                        let n = count.min(w as usize - x);
                        if data.len() - pos < n * depth {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let srow = row_of(file_row);
                        out[srow * img_row + x * depth..srow * img_row + x * depth + n * depth]
                            .copy_from_slice(&data[pos..pos + n * depth]);
                        pos += n * depth;
                        count -= n;
                        x += n;
                        filled += n;
                        if x == w as usize {
                            x = 0;
                            file_row += 1;
                        }
                    }
                } else {
                    if data.len() - pos < depth {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let pix = data[pos..pos + depth].to_vec();
                    pos += depth;
                    while count > 0 {
                        let n = count.min(w as usize - x);
                        let srow = row_of(file_row);
                        for k in 0..n {
                            out[srow * img_row + (x + k) * depth..srow * img_row + (x + k) * depth + depth].copy_from_slice(&pix);
                        }
                        count -= n;
                        x += n;
                        filled += n;
                        if x == w as usize {
                            x = 0;
                            file_row += 1;
                        }
                    }
                }
            }
        } else {
            if data.len() - pos < img_row * h as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            for file_row in 0..h as usize {
                let srow = row_of(file_row);
                out[srow * img_row..srow * img_row + img_row].copy_from_slice(&data[pos..pos + img_row]);
                pos += img_row;
            }
        }
        if flags & 0x10 != 0 {
            // TGA_RIGHTTOLEFT: horizontal flip per row
            for row in 0..h as usize {
                let base = row * img_row;
                for x in 0..(w as usize / 2) {
                    let a = base + x * depth;
                    let b = base + (w as usize - x - 1) * depth;
                    for k in 0..depth {
                        out.swap(a + k, b + k);
                    }
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        if fmt == 11 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
            frame.linesize[1] = 1024;
        }
        frame.linesize[0] = img_row as i32;
        Ok(frame)
    }
}

impl Decoder for TargaDecoder {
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
        AV_CODEC_ID_TARGA
    }
    fn name(&self) -> &'static str {
        "targa"
    }
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/targaenc.c)
// ---------------------------------------------------------------------------

/// `av_image_get_buffer_size(pix_fmt, w, h, 1)` for the accepted formats.
fn targa_picsize(pix: i32, w: usize, h: usize) -> Option<usize> {
    match pix {
        AV_PIX_FMT_BGR24 => Some(w * h * 3),
        AV_PIX_FMT_BGRA => Some(w * h * 4),
        AV_PIX_FMT_RGB555LE => Some(w * h * 2),
        AV_PIX_FMT_GRAY8 => Some(w * h),
        AV_PIX_FMT_PAL8 => Some(w * h + 1024),
        _ => None,
    }
}

/// `ff_rle_count_pixels` (libavcodec/rle.c).
fn rle_count_pixels(src: &[u8], len: usize, bpp: usize, same: bool) -> usize {
    let mut count = 1usize;
    let mut pos = bpp;
    while count < len.min(127) {
        let eq = src[pos - bpp..pos] == src[pos..pos + bpp];
        if same != eq {
            if !same {
                // if bpp == 1, 0 1 1 0 is better as one raw block
                if bpp == 1 && count + 1 < len.min(127) && src[pos] != src[pos + 1] {
                    pos += bpp;
                    count += 1;
                    continue;
                }
                // leave all identical pixels to the RLE block
                count -= 1;
            }
            break;
        }
        pos += bpp;
        count += 1;
    }
    count
}

/// `ff_rle_encode(out, out_size, src, bpp, w, 0x7f, 0, -1, 0)`; returns the
/// bytes written or None when the row does not fit the remaining budget.
fn rle_encode(out: &mut Vec<u8>, out_size: usize, src: &[u8], bpp: usize, w: usize) -> Option<usize> {
    let start = out.len();
    let mut x = 0usize;
    while x < w {
        let mut count = rle_count_pixels(&src[x * bpp..], w - x, bpp, true);
        if count > 1 {
            if out.len() - start + bpp + 1 > out_size {
                return None;
            }
            out.push((count as u8).wrapping_add(0x7f)); // (count ^ 0) + 0x7f
            out.extend_from_slice(&src[x * bpp..x * bpp + bpp]);
        } else {
            count = rle_count_pixels(&src[x * bpp..], w - x, bpp, false);
            if out.len() - start + bpp * count >= out_size {
                return None;
            }
            out.push((count as u8).wrapping_sub(1)); // (count ^ 0) + (-1)
            out.extend_from_slice(&src[x * bpp..x * bpp + bpp * count]);
        }
        x += count;
    }
    Some(out.len() - start)
}

/// Row slice of a plane (positive linesize required).
fn row<'a>(frame: &'a AVFrame, plane: usize, y: usize, need: usize) -> Result<&'a [u8], i32> {
    let ls = frame.linesize[plane];
    if ls <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
    let data = frame.plane(plane);
    if start.checked_add(need).map_or(true, |e| e > data.len()) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&data[start..start + need])
}

/// Targa encoder (`libavcodec/targaenc.c`).
#[derive(Debug)]
pub struct TargaEncoder {
    /// `rle` AVOption (default 1).
    pub rle: bool,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
}

impl Default for TargaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TargaEncoder {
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
        }
    }

    /// `targa_encode_frame`.
    fn encode(&self, f: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let pix = self.pix_fmt;
        let picsize = targa_picsize(pix, w, h).ok_or(AVERROR_INVALIDDATA)?;
        let mut out = vec![0u8; 18];
        out[12..14].copy_from_slice(&(self.width as u16).to_le_bytes());
        out[14..16].copy_from_slice(&(self.height as u16).to_le_bytes());
        // top-left origin; bits 0-3 are alpha for BGRA
        out[17] = 0x20 | if pix == AV_PIX_FMT_BGRA { 8 } else { 0 };

        match pix {
            AV_PIX_FMT_PAL8 => {
                let pal = f.plane(1);
                if pal.len() < 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut pal_bpp = 24u8;
                for i in 0..256usize {
                    let v = u32::from_le_bytes(pal[4 * i..4 * i + 4].try_into().unwrap());
                    if v >> 24 != 0xFF {
                        pal_bpp = 32;
                        break;
                    }
                }
                out[1] = 1; // palette present
                out[2] = TGA_PAL;
                out[6] = 1; // palette contains 256 entries
                out[7] = pal_bpp;
                out[16] = 8;
                for i in 0..256usize {
                    let v = &pal[4 * i..4 * i + 4];
                    if pal_bpp == 32 {
                        out.extend_from_slice(v);
                    } else {
                        out.extend_from_slice(&v[..3]);
                    }
                }
            }
            AV_PIX_FMT_GRAY8 => {
                out[2] = TGA_BW;
                out[16] = 8;
            }
            AV_PIX_FMT_RGB555LE => {
                out[2] = TGA_RGB;
                out[16] = 16;
            }
            AV_PIX_FMT_BGR24 => {
                out[2] = TGA_RGB;
                out[16] = 24;
            }
            AV_PIX_FMT_BGRA => {
                out[2] = TGA_RGB;
                out[16] = 32;
            }
            _ => return Err(-22),
        }
        let bpp = (out[16] >> 3) as usize;

        let mut data: Vec<u8> = Vec::new();
        let mut rle_ok = false;
        if self.rle {
            let mut remaining = picsize;
            rle_ok = true;
            for y in 0..h {
                let r = row(f, 0, y, w * bpp)?;
                match rle_encode(&mut data, remaining, r, bpp, w) {
                    Some(n) => remaining -= n,
                    None => {
                        rle_ok = false;
                        break;
                    }
                }
            }
        }
        if rle_ok {
            out[2] |= TGA_RLE;
        } else {
            data.clear();
            for y in 0..h {
                data.extend_from_slice(row(f, 0, y, w * bpp)?);
            }
        }
        out.extend_from_slice(&data);
        // The standard recommends this footer even when unused.
        out.extend_from_slice(b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0");
        Ok(out)
    }
}

impl Encoder for TargaEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width > 0xffff || par.height > 0xffff {
            return Err(-22);
        }
        if targa_picsize(par.format, par.width.max(0) as usize, par.height.max(0) as usize)
            .is_none()
        {
            return Err(-22);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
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
        AV_CODEC_ID_TARGA
    }

    fn name(&self) -> &'static str {
        "targa"
    }
}