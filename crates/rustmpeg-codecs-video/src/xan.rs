//! Wing Commander III (Xan) decoder — port of `libavcodec/xan.c`
//! (release/9.1), PAL8 output with PALT gamma palettes.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XAN_WC3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le16(b: &[u8], o: usize) -> usize {
    (b[o] as usize) | ((b[o + 1] as usize) << 8)
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

pub const GAMMA_LOOKUP: [u8; 256] = [
    0x00, 0x09, 0x10, 0x16, 0x1C, 0x21, 0x27, 0x2C, 0x31, 0x35, 0x3A, 0x3F, 0x43, 0x48, 0x4C, 0x50,
    0x54, 0x59, 0x5D, 0x61, 0x65, 0x69, 0x6D, 0x71, 0x75, 0x79, 0x7D, 0x80, 0x84, 0x88, 0x8C, 0x8F,
    0x93, 0x97, 0x9A, 0x9E, 0xA2, 0xA5, 0xA9, 0xAC, 0xB0, 0xB3, 0xB7, 0xBA, 0xBE, 0xC1, 0xC5, 0xC8,
    0xCB, 0xCF, 0xD2, 0xD5, 0xD9, 0xDC, 0xDF, 0xE3, 0xE6, 0xE9, 0xED, 0xF0, 0xF3, 0xF6, 0xFA, 0xFD,
    0x03, 0x0B, 0x12, 0x18, 0x1D, 0x23, 0x28, 0x2D, 0x32, 0x36, 0x3B, 0x40, 0x44, 0x49, 0x4D, 0x51,
    0x56, 0x5A, 0x5E, 0x62, 0x66, 0x6A, 0x6E, 0x72, 0x76, 0x7A, 0x7D, 0x81, 0x85, 0x89, 0x8D, 0x90,
    0x94, 0x98, 0x9B, 0x9F, 0xA2, 0xA6, 0xAA, 0xAD, 0xB1, 0xB4, 0xB8, 0xBB, 0xBF, 0xC2, 0xC5, 0xC9,
    0xCC, 0xD0, 0xD3, 0xD6, 0xDA, 0xDD, 0xE0, 0xE4, 0xE7, 0xEA, 0xED, 0xF1, 0xF4, 0xF7, 0xFA, 0xFD,
    0x05, 0x0D, 0x13, 0x19, 0x1F, 0x24, 0x29, 0x2E, 0x33, 0x38, 0x3C, 0x41, 0x45, 0x4A, 0x4E, 0x52,
    0x57, 0x5B, 0x5F, 0x63, 0x67, 0x6B, 0x6F, 0x73, 0x77, 0x7B, 0x7E, 0x82, 0x86, 0x8A, 0x8D, 0x91,
    0x95, 0x99, 0x9C, 0xA0, 0xA3, 0xA7, 0xAA, 0xAE, 0xB2, 0xB5, 0xB9, 0xBC, 0xBF, 0xC3, 0xC6, 0xCA,
    0xCD, 0xD0, 0xD4, 0xD7, 0xDA, 0xDE, 0xE1, 0xE4, 0xE8, 0xEB, 0xEE, 0xF1, 0xF5, 0xF8, 0xFB, 0xFD,
    0x07, 0x0E, 0x15, 0x1A, 0x20, 0x25, 0x2A, 0x2F, 0x34, 0x39, 0x3D, 0x42, 0x46, 0x4B, 0x4F, 0x53,
    0x58, 0x5C, 0x60, 0x64, 0x68, 0x6C, 0x70, 0x74, 0x78, 0x7C, 0x7F, 0x83, 0x87, 0x8B, 0x8E, 0x92,
    0x96, 0x99, 0x9D, 0xA1, 0xA4, 0xA8, 0xAB, 0xAF, 0xB2, 0xB6, 0xB9, 0xBD, 0xC0, 0xC4, 0xC7, 0xCB,
    0xCE, 0xD1, 0xD5, 0xD8, 0xDB, 0xDF, 0xE2, 0xE5, 0xE9, 0xEC, 0xEF, 0xF2, 0xF6, 0xF9, 0xFC, 0xFD,
];

fn xan_huffman_decode(dest: &mut [u8], src: &[u8]) -> Result<usize, i32> {
    if src.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let byte = src[0] as usize;
    let ival = (byte + 0x16) as u8;
    let ptr_off = 1 + byte * 2;
    if ptr_off > src.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let table = &src[1..1 + byte * 2];
    let payload = &src[ptr_off..];
    let mut gb = GetBitContext::init_get_bits(payload);
    let mut val: u8 = ival;
    let mut d = 0usize;
    while val != 0x16 {
        if gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let idx = (val as usize).wrapping_sub(0x17) + gb.get_bits1() as usize * byte;
        if idx >= 2 * byte {
            return Err(AVERROR_INVALIDDATA);
        }
        val = table[idx];
        if val < 0x16 {
            if d >= dest.len() {
                return Ok(dest.len());
            }
            dest[d] = val;
            d += 1;
            val = ival;
        }
    }
    Ok(d)
}

fn xan_unpack(dest: &mut [u8], src: &[u8]) -> usize {
    let mut d = 0usize;
    let mut s = 0usize;
    while d < dest.len() && s < src.len() {
        let opcode = src[s];
        s += 1;
        if (opcode as usize) < 0xE0 {
            let (size, back, size2): (usize, usize, usize);
            if opcode & 0x80 == 0 {
                size = (opcode & 3) as usize;
                back = (((opcode & 0x60) as usize) << 3) + src.get(s).copied().unwrap_or(0) as usize + 1;
                s += 1;
                size2 = (((opcode & 0x1C) >> 2) as usize) + 3;
            } else if opcode & 0x40 == 0 {
                size = (src.get(s).copied().unwrap_or(0) >> 6) as usize;
                let be = ((src.get(s).copied().unwrap_or(0) as usize) << 8) | src.get(s + 1).copied().unwrap_or(0) as usize;
                back = (be & 0x3FFF) + 1;
                s += 2;
                size2 = (opcode & 0x3F) as usize + 4;
            } else {
                size = (opcode & 3) as usize;
                let be = ((src.get(s).copied().unwrap_or(0) as usize) << 8) | src.get(s + 1).copied().unwrap_or(0) as usize;
                back = (((opcode & 0x10) as usize) << 12) + be + 1;
                s += 2;
                size2 = (((opcode & 0x0C) as usize) << 6) + src.get(s).copied().unwrap_or(0) as usize + 5;
                s += 1;
            }
            if dest.len() - d < size + size2 || d + size < 1 || s + size > src.len() + size {
                if d + size > dest.len() || back > d {
                    break;
                }
            }
            if back > d || s + size > src.len() {
                break;
            }
            dest[d..d + size].copy_from_slice(&src[s..s + size]);
            s += size;
            d += size;
            for i in 0..size2 {
                dest[d] = dest[d - back];
                d += 1;
            }
        } else {
            let finish = opcode >= 0xFC;
            let size = if finish {
                (opcode & 3) as usize
            } else {
                (((opcode & 0x1F) as usize) << 2) + 4
            };
            if dest.len() - d < size || src.len() - s < size {
                break;
            }
            dest[d..d + size].copy_from_slice(&src[s..s + size]);
            s += size;
            d += size;
            if finish {
                break;
            }
        }
    }
    d
}

#[derive(Debug)]
pub struct XanDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    palettes: Vec<[u32; 256]>,
    cur_palette: usize,
    last_plane: Vec<u8>,
}

impl Default for XanDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0, palettes: Vec::new(), cur_palette: 0, last_plane: Vec::new() }
    }
}

impl XanDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn output_run(plane: &mut [u8], w: usize, h: usize, pix: &[u8], x: usize, y: usize, count: usize) {
        let (mut idx, mut cx) = (y * w + x, x);
        let mut pc = count;
        let mut src = 0usize;
        while pc > 0 && idx < w * h {
            let c = pc.min(w - cx);
            plane[idx..idx + c].copy_from_slice(&pix[src..src + c]);
            pc -= c;
            idx += c;
            src += c;
            cx += c;
            if cx >= w {
                cx = 0;
            }
        }
    }

    fn copy_run(cur: &mut [u8], prev: &[u8], w: usize, h: usize, x: i32, y: i32, count: usize, mx: i32, my: i32) {
        if y + my < 0 || y + my >= h as i32 || x + mx < 0 || x + mx >= w as i32 {
            return;
        }
        let mut pc = count;
        let mut ci = (y as usize) * w + x as usize;
        let mut cx = x as usize;
        let mut pi = ((y + my) as usize) * w + (x + mx) as usize;
        let mut px = (x + mx) as usize;
        while pc > 0 && ci < w * h && pi < w * h {
            let c = pc.min(w - cx).min(w - px);
            cur[ci..ci + c].copy_from_slice(&prev[pi..pi + c]);
            pc -= c;
            ci += c;
            pi += c;
            cx += c;
            px += c;
            if cx >= w {
                cx = 0;
            }
            if px >= w {
                px = 0;
            }
        }
    }

    fn sign_extend(v: u8, bits: u32) -> i32 {
        let shift = 32 - bits;
        (((v as u32) << shift) as i32) >> shift
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut pos = 0usize;
        let mut tag: u32 = 0;
        while data.len() - pos > 8 && tag != mktag(b'V', b'G', b'A', b' ') as u32 {
            tag = le32(data, pos);
            pos += 4;
            let mut size = be32(data, pos) as i64;
            pos += 4;
            if size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            size = size.min((data.len() - pos) as i64);
            let size = size as usize;
            match tag {
                x if x == mktag(b'P', b'A', b'L', b'T') as u32 => {
                    if size < 768 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if self.palettes.len() >= 256 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut pal = [0u32; 256];
                    for i in 0..256 {
                        let r = GAMMA_LOOKUP[data[pos + i * 3] as usize] as u32;
                        let g = GAMMA_LOOKUP[data[pos + i * 3 + 1] as usize] as u32;
                        let b = GAMMA_LOOKUP[data[pos + i * 3 + 2] as usize] as u32;
                        pal[i] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                    }
                    self.palettes.push(pal);
                    pos += 768;
                }
                x if x == mktag(b'S', b'H', b'O', b'T') as u32 => {
                    if size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let np = le32(data, pos) as usize;
                    pos += 4;
                    if np < self.palettes.len() {
                        self.cur_palette = np;
                    }
                }
                x if x == mktag(b'V', b'G', b'A', b' ') as u32 => {}
                _ => {
                    pos += size;
                }
            }
        }
        let buf = &data[pos..];
        if self.palettes.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf.len() < 9 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let total = w * h;
        let huffman_off = le16(buf, 0);
        let size_off = le16(buf, 2);
        let vector_off = le16(buf, 4);
        let image_off = le16(buf, 6);
        if huffman_off >= buf.len() || size_off >= buf.len() || vector_off >= buf.len() || image_off >= buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut opcode_buf = vec![0u8; total];
        let op_len = xan_huffman_decode(&mut opcode_buf, &buf[huffman_off..])?;
        let image_data_owned: Vec<u8>;
        let image_data: &[u8] = if buf[image_off] == 2 {
            let cap = total + 130;
            let mut tmp = vec![0u8; cap];
            let n = xan_unpack(&mut tmp, &buf[image_off + 1..]);
            tmp.truncate(n);
            image_data_owned = tmp;
            &image_data_owned[..]
        } else {
            &buf[image_off + 1..]
        };
        let size_seg = &buf[size_off..];
        let vector_seg = &buf[vector_off..];
        let (mut sp, mut vp) = (0usize, 0usize);
        let mut plane = self.last_plane.clone();
        if plane.len() != total {
            plane = vec![0u8; total];
        }
        let mut prev = if self.last_plane.len() == total && !self.last_plane.is_empty() {
            self.last_plane.clone()
        } else {
            plane.clone()
        };
        let _ = &mut prev;
        let mut flag: u8 = 0;
        let (mut x, mut y) = (0usize, 0usize);
        let mut remain = total as i64;
        let mut ip = 0usize;
        let mut op = 0usize;
        while remain > 0 && op < op_len {
            let opcode = opcode_buf[op] as usize;
            op += 1;
            let mut size: i64 = 0;
            match opcode {
                0 => {
                    flag ^= 1;
                    continue;
                }
                1..=8 => size = opcode as i64,
                12..=18 => size += (opcode - 10) as i64,
                9 | 19 => {
                    if sp >= size_seg.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    size = size_seg[sp] as i64;
                    sp += 1;
                }
                10 | 20 => {
                    if sp + 2 > size_seg.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    size = (((size_seg[sp] as i64) << 8) | size_seg[sp + 1] as i64);
                    sp += 2;
                }
                11 | 21 => {
                    if sp + 3 > size_seg.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    size = (((size_seg[sp] as i64) << 16) | ((size_seg[sp + 1] as i64) << 8) | size_seg[sp + 2] as i64);
                    sp += 3;
                }
                _ => {}
            }
            if size > remain {
                break;
            }
            if size_summary(opcode) {
                // motion copy
                if vp >= vector_seg.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let vector = vector_seg[vp];
                vp += 1;
                let mx = Self::sign_extend(vector >> 4, 4);
                let my = Self::sign_extend(vector & 0xF, 4);
                Self::copy_run(&mut plane, &prev, w, h, x as i32, y as i32, size as usize, mx, my);
                flag = 0;
            } else if opcode < 12 {
                flag ^= 1;
                if flag == 1 {
                    Self::copy_run(&mut plane, &prev, w, h, x as i32, y as i32, size as usize, 0, 0);
                } else {
                    if image_data.len() - ip < size as usize {
                        break;
                    }
                    Self::output_run(&mut plane, w, h, &image_data[ip..], x, y, size as usize);
                    ip += size as usize;
                }
            } else {
                // opcodes 12..21 handled above as motion; opcode 0/others no-op
            }
            remain -= size;
            y += (x + size as usize) / w.max(1);
            x = (x + size as usize) % w.max(1);
        }
        self.last_plane = plane.clone();
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 11;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.linesize[0] = w as i32;
        if let Some(pal) = self.palettes.get(self.cur_palette) {
            let mut pb = vec![0u8; 1024];
            for (i, v) in pal.iter().enumerate() {
                pb[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pb));
        }
        Ok(frame)
    }
}

fn size_summary(opcode: usize) -> bool {
    opcode >= 12
}

impl Decoder for XanDecoder {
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
        AV_CODEC_ID_XAN_WC3
    }
    fn name(&self) -> &'static str {
        "xan_wc3"
    }
}
