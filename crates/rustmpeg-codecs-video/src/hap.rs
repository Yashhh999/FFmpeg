//! Vidvox Hap decoder - port of libavcodec/hapdec.c + snappy.c
//! (release/9.1). DXT1/DXT5/DXT5Y/RGTC1 textures, none/snappy/complex
//! chunk compression.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HAP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le16(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn le32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

struct Gbc<'a> { buf: &'a [u8], pos: usize }
impl<'a> Gbc<'a> {
    fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0 } }
    fn left(&self) -> i64 { self.buf.len() as i64 - self.pos as i64 }
    fn get_u8(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_le16(&mut self) -> u16 {
        let v = if self.pos + 2 <= self.buf.len() { le16(self.buf, self.pos) } else { 0 };
        self.pos += 2;
        v
    }
    fn get_le24(&mut self) -> u32 {
        let v = if self.pos + 3 <= self.buf.len() {
            (self.buf[self.pos] as u32) | ((self.buf[self.pos + 1] as u32) << 8) | ((self.buf[self.pos + 2] as u32) << 16)
        } else { 0 };
        self.pos += 3;
        v
    }
    fn get_le32(&mut self) -> u32 {
        let v = if self.pos + 4 <= self.buf.len() { le32(self.buf, self.pos) } else { 0 };
        self.pos += 4;
        v
    }
    fn get_be24(&mut self) -> u32 {
        let v = if self.pos + 3 <= self.buf.len() {
            ((self.buf[self.pos] as u32) << 16) | ((self.buf[self.pos + 1] as u32) << 8) | self.buf[self.pos + 2] as u32
        } else { 0 };
        self.pos += 3;
        v
    }
    fn seek(&mut self, p: usize) { self.pos = p; }
}

// Snappy (snappy.c)
fn snappy_uncompress(src: &[u8]) -> Result<Vec<u8>, i32> {
    let mut gb = Gbc::new(src);
    // varint length
    let mut length: u64 = 0;
    let mut shift = 0u32;
    loop {
        if gb.left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let b = gb.get_u8() as u64;
        length |= (b & 0x7F) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(length.min(1 << 26) as usize);
    while gb.left() > 0 && (out.len() as u64) < length {
        let tag = gb.get_u8();
        match tag & 3 {
            0 => {
                let mut len = (tag >> 2) as usize;
                if len < 60 {
                    len += 1;
                } else {
                    let nbytes = len - 59;
                    let mut v: usize = 0;
                    for i in 0..nbytes {
                        v |= (gb.get_u8() as usize) << (8 * i);
                    }
                    len = v + 1;
                }
                if gb.left() < len as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for _ in 0..len {
                    out.push(gb.get_u8());
                }
            }
            1 => {
                let len = ((tag >> 2) & 7) as usize + 4;
                let off = (((tag as usize) & 0xE0) << 3) | gb.get_u8() as usize;
                if off == 0 || off > out.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = out.len() - off;
                for i in 0..len {
                    let v = out[start + i];
                    out.push(v);
                }
            }
            2 => {
                let len = ((tag >> 2) & 0x3F) as usize + 1;
                let off = gb.get_le16() as usize;
                if off == 0 || off > out.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = out.len() - off;
                for i in 0..len {
                    let v = out[start + i];
                    out.push(v);
                }
            }
            _ => {
                let len = ((tag >> 2) & 0x3F) as usize + 1;
                let off = gb.get_le32() as usize;
                if off == 0 || off > out.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = out.len() - off;
                for i in 0..len {
                    let v = out[start + i];
                    out.push(v);
                }
            }
        }
    }
    out.truncate(length.min(out.len() as u64) as usize);
    Ok(out)
}

fn snappy_peek_length(src: &[u8]) -> Result<usize, i32> {
    let mut gb = Gbc::new(src);
    let mut length: u64 = 0;
    let mut shift = 0u32;
    loop {
        if gb.left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let b = gb.get_u8() as u64;
        length |= (b & 0x7F) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(length as usize)
}

// texturedsp subsets (from dxv's texturedsp port, extended)
fn expand565(c: u16) -> (u32, u32, u32) {
    let tmp = ((c >> 11) as u32) * 255 + 16;
    let r = (tmp / 32 + tmp) / 32;
    let tmp = (((c & 0x07E0) >> 5) as u32) * 255 + 32;
    let g = (tmp / 64 + tmp) / 64;
    let tmp = ((c & 0x001F) as u32) * 255 + 16;
    let b = (tmp / 32 + tmp) / 32;
    (r, g, b)
}

fn extract_color(colors: &mut [u32; 4], c0: u16, c1: u16, dxtn: bool, alpha: u32) {
    let (r0, g0, b0) = expand565(c0);
    let (r1, g1, b1) = expand565(c1);
    let a: u32 = if dxtn { 0 } else { 255 };
    let rgba = |r: u32, g: u32, b: u32, a: u32| -> u32 {
        (r & 0xFF) | ((g & 0xFF) << 8) | ((b & 0xFF) << 16) | ((a & 0xFF) << 24)
    };
    if dxtn || c0 > c1 {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba((2 * r0 + r1) / 3, (2 * g0 + g1) / 3, (2 * b0 + b1) / 3, a);
        colors[3] = rgba((2 * r1 + r0) / 3, (2 * g1 + g0) / 3, (2 * b1 + b0) / 3, a);
    } else {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba((r0 + r1) / 2, (g0 + g1) / 2, (b0 + b1) / 2, a);
        colors[3] = rgba(0, 0, 0, alpha);
    }
}

fn decompress_indices(block: &[u8], src_off: usize) -> [u8; 16] {
    let mut dst = [0u8; 16];
    for b in 0..2 {
        let o = src_off + b * 3;
        let tmp = (block[o] as u32) | ((block[o + 1] as u32) << 8) | ((block[o + 2] as u32) << 16);
        for i in 0..8 {
            dst[b * 8 + i] = ((tmp >> (i * 3)) & 7) as u8;
        }
    }
    dst
}

fn dxt1_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    let mut colors = [0u32; 4];
    extract_color(&mut colors, le16(block, 0), le16(block, 2), false, 255);
    let mut code = le32(block, 4);
    for y in 0..4 {
        for x in 0..4 {
            let p = colors[(code & 3) as usize];
            code >>= 2;
            dst[y * stride + x * 4..y * stride + x * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
    }
}

fn dxt5_internal(dst: &mut [u8], stride: usize, block: &[u8]) {
    let mut colors = [0u32; 4];
    extract_color(&mut colors, le16(block, 8), le16(block, 10), true, 0);
    let indices = decompress_indices(block, 2);
    let (a0, a1) = (block[0] as u32, block[1] as u32);
    let mut code = le32(block, 12);
    for y in 0..4 {
        for x in 0..4 {
            let ac = indices[x + y * 4] as u32;
            let alpha = if ac == 0 {
                a0
            } else if ac == 1 {
                a1
            } else if a0 > a1 {
                ((8 - ac) * a0 + (ac - 1) * a1) / 7
            } else if ac == 6 {
                0
            } else if ac == 7 {
                255
            } else {
                ((6 - ac) * a0 + (ac - 1) * a1) / 5
            };
            let pixel = (colors[(code & 3) as usize] & 0x00FFFFFF) | (alpha << 24);
            code >>= 2;
            dst[y * stride + x * 4..y * stride + x * 4 + 4].copy_from_slice(&pixel.to_le_bytes());
        }
    }
}

fn dxt5_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    dxt5_internal(dst, stride, block);
}

fn ycocg2rgba(p: &mut [u8], scaled: bool) {
    let (r, g, b, a) = (p[0] as i32, p[1] as i32, p[2] as i32, p[3] as i32);
    let s = if scaled { (b >> 3) + 1 } else { 1 };
    let y = a;
    let co = (r - 128) / s;
    let cg = (g - 128) / s;
    p[0] = (y + co - cg).clamp(0, 255) as u8;
    p[1] = (y + cg).clamp(0, 255) as u8;
    p[2] = (y - co - cg).clamp(0, 255) as u8;
}

fn dxt5y_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    dxt5_internal(dst, stride, block);
    for y in 0..4 {
        for x in 0..4 {
            let o = y * stride + x * 4;
            let mut px: [u8; 4] = dst[o..o + 4].try_into().unwrap();
            ycocg2rgba(&mut px, true);
            dst[o..o + 4].copy_from_slice(&px);
        }
    }
}

fn rgtc1_gray(dst: &mut [u8], stride: usize, block: &[u8]) {
    rgtc1_block(dst, stride, block, true, 0, 1);
}

fn rgtc1_alpha(dst: &mut [u8], stride: usize, block: &[u8]) {
    rgtc1_block(dst, stride, block, false, 3, 4);
}

fn rgtc1_block(dst: &mut [u8], stride: usize, block: &[u8], mono: bool, offset: usize, pix_size: usize) {
    let (r0, r1) = (block[0] as i32, block[1] as i32);
    let mut tab = [0i32; 8];
    tab[0] = r0;
    tab[1] = r1;
    if r0 > r1 {
        tab[2] = (6 * r0 + r1) / 7;
        tab[3] = (5 * r0 + 2 * r1) / 7;
        tab[4] = (4 * r0 + 3 * r1) / 7;
        tab[5] = (3 * r0 + 4 * r1) / 7;
        tab[6] = (2 * r0 + 5 * r1) / 7;
        tab[7] = (r0 + 6 * r1) / 7;
    } else {
        tab[2] = (4 * r0 + r1) / 5;
        tab[3] = (3 * r0 + 2 * r1) / 5;
        tab[4] = (2 * r0 + 3 * r1) / 5;
        tab[5] = (r0 + 4 * r1) / 5;
        tab[6] = 0;
        tab[7] = 255;
    }
    let indices = decompress_indices(block, 2);
    for y in 0..4 {
        for x in 0..4 {
            let c = tab[indices[x + y * 4] as usize] as u8;
            if mono {
                dst[y * stride + x * pix_size + offset] = c;
            } else {
                let o = y * stride + x * pix_size + offset;
                dst[o] = c;
            }
        }
    }
}

fn expand_into(tex: &[u8], tex_ratio: usize, raw_ratio: usize, w: usize, h: usize, plane: &mut [u8], stride: usize, kind: u8) {
    let wb = w / 4;
    let hb = h / 4;
    for by in 0..hb {
        for bx in 0..wb {
            let boff = (by * wb + bx) * tex_ratio;
            let poff = by * stride * 4 + bx * raw_ratio;
            if boff + tex_ratio > tex.len() {
                continue;
            }
            match kind {
                0 => dxt1_block(&mut plane[poff..], stride, &tex[boff..]),
                1 => dxt5_block(&mut plane[poff..], stride, &tex[boff..]),
                2 => dxt5y_block(&mut plane[poff..], stride, &tex[boff..]),
                3 => rgtc1_gray(&mut plane[poff..], stride, &tex[boff..]),
                _ => rgtc1_alpha(&mut plane[poff..], stride, &tex[boff..]),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Chunk {
    compressor: u8, // high nibble shifted: stored <<4 in C (values 0xA0/0xB0/0xC0)
    compressed_offset: usize,
    compressed_size: usize,
    uncompressed_offset: usize,
    uncompressed_size: usize,
}

const COMP_NONE: u8 = 0xA0;
const COMP_SNAPPY: u8 = 0xB0;
const COMP_COMPLEX: u8 = 0xC0;
const FMT_RGBDXT1: u8 = 0x0B;
const FMT_RGBADXT5: u8 = 0x0E;
const FMT_YCOCGDXT5: u8 = 0x0F;
const FMT_RGTC1: u8 = 0x01;

fn parse_section_header(gb: &mut Gbc) -> Result<(usize, u8), i32> {
    if gb.left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut section_size = gb.get_le24() as usize;
    let section_type = gb.get_u8();
    if section_size == 0 {
        if gb.left() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        section_size = gb.get_le32() as usize;
    }
    Ok((section_size, section_type))
}

#[derive(Debug)]
pub struct HapDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    codec_tag: u32,
    texture_count: usize,
    chunks: Vec<Chunk>,
    tex_buf: Vec<u8>,
    tex_size: usize,
    texture_section_size: usize,
}

impl Default for HapDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0, codec_tag: 0, texture_count: 1,
            chunks: Vec::new(), tex_buf: Vec::new(), tex_size: 0, texture_section_size: 0,
        }
    }
}

impl HapDecoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn set_chunk_count(&mut self, n: usize) {
        if self.chunks.is_empty() {
            self.chunks = vec![Chunk::default(); n.max(1)];
        } else if n > self.chunks.len() {
            self.chunks.resize(n, Chunk::default());
        }
    }

    fn parse_decode_instructions(&mut self, gb: &mut Gbc, mut size: usize) -> Result<(), i32> {
        let mut had_offsets = false;
        let mut had_compressors = false;
        let mut had_sizes = false;
        let mut first = self.chunks.is_empty();
        while size > 0 {
            let remaining = gb.left() as usize;
            let (section_size, section_type) = parse_section_header(gb)?;
            size = size.saturating_sub(remaining - gb.left() as usize);
            match section_type {
                0x02 => {
                    self.set_chunk_count(section_size);
                    for i in 0..section_size.min(self.chunks.len()) {
                        self.chunks[i].compressor = gb.get_u8() << 4;
                    }
                    had_compressors = true;
                    first = false;
                }
                0x03 => {
                    self.set_chunk_count(section_size / 4);
                    for i in 0..(section_size / 4).min(self.chunks.len()) {
                        self.chunks[i].compressed_size = gb.get_le32() as usize;
                    }
                    had_sizes = true;
                    first = false;
                }
                0x04 => {
                    self.set_chunk_count(section_size / 4);
                    for i in 0..(section_size / 4).min(self.chunks.len()) {
                        self.chunks[i].compressed_offset = gb.get_le32() as usize;
                    }
                    had_offsets = true;
                    first = false;
                }
                _ => {}
            }
            let _ = first;
            size = size.saturating_sub(section_size);
        }
        if !had_sizes || !had_compressors {
            return Err(AVERROR_INVALIDDATA);
        }
        if !had_offsets {
            let mut running: usize = 0;
            for i in 0..self.chunks.len() {
                self.chunks[i].compressed_offset = running;
                running += self.chunks[i].compressed_size;
            }
        }
        Ok(())
    }

    fn can_use_in_place(&self) -> bool {
        let mut running = 0usize;
        for c in &self.chunks {
            if c.compressed_offset != running || c.compressor != COMP_NONE {
                return false;
            }
            running += c.compressed_size;
        }
        true
    }

    fn parse_frame_header(&mut self, gb: &mut Gbc) -> Result<(), i32> {
        let (texture_section_size, section_type) = parse_section_header(gb)?;
        self.texture_section_size = texture_section_size;
        let fmt = section_type & 0x0F;
        let ok = match self.codec_tag {
            x if x == mktag(b'H', b'a', b'p', b'1') as u32 => fmt == FMT_RGBDXT1,
            x if x == mktag(b'H', b'a', b'p', b'5') as u32 => fmt == FMT_RGBADXT5,
            x if x == mktag(b'H', b'a', b'p', b'Y') as u32 => fmt == FMT_YCOCGDXT5,
            x if x == mktag(b'H', b'a', b'p', b'A') as u32 => fmt == FMT_RGTC1,
            x if x == mktag(b'H', b'a', b'p', b'M') as u32 => fmt == FMT_RGTC1 || fmt == FMT_YCOCGDXT5,
            _ => true,
        };
        if !ok {
            return Err(AVERROR_INVALIDDATA);
        }
        match section_type & 0xF0 {
            COMP_NONE | COMP_SNAPPY => {
                self.chunks = vec![Chunk::default()];
                self.chunks[0].compressor = section_type & 0xF0;
                self.chunks[0].compressed_offset = 0;
                self.chunks[0].compressed_size = texture_section_size;
            }
            COMP_COMPLEX => {
                let (section_size, st2) = parse_section_header(gb)?;
                if st2 != 0x01 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.parse_decode_instructions(gb, section_size)?;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        self.tex_size = 0;
        for i in 0..self.chunks.len() {
            let (coff, csize, comp) = {
                let c = &self.chunks[i];
                (c.compressed_offset, c.compressed_size, c.compressor)
            };
            if coff + csize > gb.left() as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            self.chunks[i].uncompressed_offset = self.tex_size;
            let unc = if comp == COMP_SNAPPY {
                snappy_peek_length(&gb.buf[gb.pos + coff..gb.pos + coff + csize])?
            } else if comp == COMP_NONE {
                csize
            } else {
                return Err(AVERROR_INVALIDDATA);
            };
            self.chunks[i].uncompressed_size = unc;
            self.tex_size += unc;
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let coded_w = ((self.width as usize + 3) / 4) * 4;
        let coded_h = ((self.height as usize + 3) / 4) * 4;
        let tag = self.codec_tag;
        let (kind0, ratio0, pix_fmt): (u8, usize, i32) = if tag == mktag(b'H', b'a', b'p', b'1') as u32 {
            (0, 8, 119)
        } else if tag == mktag(b'H', b'a', b'p', b'5') as u32 {
            (1, 16, 26)
        } else if tag == mktag(b'H', b'a', b'p', b'Y') as u32 {
            (2, 16, 119)
        } else if tag == mktag(b'H', b'a', b'p', b'A') as u32 {
            (3, 8, 8)
        } else {
            (2, 16, 26)
        };
        let mut gb = Gbc::new(data);
        let mut start_section = 0usize;
        if self.texture_count == 2 {
            let (_, st) = parse_section_header(&mut gb)?;
            if st & 0x0F != 0x0D {
                return Err(AVERROR_INVALIDDATA);
            }
            start_section = 4;
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = pix_fmt;
        let is_alpha_only = tag == mktag(b'H', b'a', b'p', b'A') as u32;
        let raw_ratio = if is_alpha_only { 4 } else { 16 };
        let mut plane = vec![0u8; coded_w * coded_h * if is_alpha_only { 1 } else { 4 }];
        for t in 0..self.texture_count {
            gb.seek(start_section);
            self.parse_frame_header(&mut gb)?;
            let tex_ratio = if t == 0 { ratio0 } else { 8 };
            let expected = (coded_w / 4) * (coded_h / 4) * tex_ratio;
            if self.tex_size != expected {
                return Err(AVERROR_INVALIDDATA);
            }
            start_section += self.texture_section_size + 4;
            let tex: Vec<u8> = if self.can_use_in_place() {
                let avail = gb.left().min(self.texture_section_size as i64) as usize;
                if avail < expected {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.buf[gb.pos..gb.pos + self.tex_size].to_vec()
            } else {
                let mut out = vec![0u8; self.tex_size];
                for i in 0..self.chunks.len() {
                    let c = self.chunks[i].clone();
                    let src = &gb.buf[gb.pos + c.compressed_offset..gb.pos + c.compressed_offset + c.compressed_size];
                    if c.compressor == COMP_SNAPPY {
                        let dec = snappy_uncompress(src)?;
                        out[c.uncompressed_offset..c.uncompressed_offset + dec.len()].copy_from_slice(&dec);
                    } else if c.compressor == COMP_NONE {
                        out[c.uncompressed_offset..c.uncompressed_offset + c.compressed_size]
                            .copy_from_slice(src);
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                out
            };
            let kind = if t == 1 { 4u8 } else { kind0 };
            expand_into(&tex, tex_ratio, if t == 1 { 16 } else { raw_ratio }, coded_w, coded_h, &mut plane, coded_w * if is_alpha_only { 1 } else { 4 }, kind);
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.linesize[0] = (coded_w * if is_alpha_only { 1 } else { 4 }) as i32;
        Ok(frame)
    }
}

impl Decoder for HapDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
        let known = [
            mktag(b'H', b'a', b'p', b'1') as u32,
            mktag(b'H', b'a', b'p', b'5') as u32,
            mktag(b'H', b'a', b'p', b'Y') as u32,
            mktag(b'H', b'a', b'p', b'A') as u32,
            mktag(b'H', b'a', b'p', b'M') as u32,
        ];
        if !known.contains(&par.codec_tag) {
            return Err(-1);
        }
        if par.codec_tag == mktag(b'H', b'a', b'p', b'M') as u32 {
            self.texture_count = 2;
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
                let f = self.decode_frame_inner(pkt.data())?;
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
        AV_CODEC_ID_HAP
    }
    fn name(&self) -> &'static str {
        "hap"
    }
}
