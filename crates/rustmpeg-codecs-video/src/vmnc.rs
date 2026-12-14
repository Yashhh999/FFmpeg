//! VMware Screen Codec (VMnc) decoder - port of vmnc.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VMNC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MAGIC_WMVD: u32 = 0x574D_5664;
const MAGIC_WMVE: u32 = 0x574D_5665;
const MAGIC_WMVF: u32 = 0x574D_5666;
const MAGIC_WMVG: u32 = 0x574D_5667;
const MAGIC_WMVH: u32 = 0x574D_5668;
const MAGIC_WMVI: u32 = 0x574D_5669;
const MAGIC_WMVJ: u32 = 0x574D_566A;

#[derive(Debug, Default)]
pub struct VmncDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bpp: i32,
    bigendian: bool,
    pic: Vec<u8>,
    cur_w: i32,
    cur_h: i32,
    cur_x: i32,
    cur_y: i32,
    cur_hx: i32,
    cur_hy: i32,
    curbits: Vec<u8>,
    curmask: Vec<u8>,
    screendta: Vec<u8>,
    cursor_painted: bool,
}

struct BR<'a> {
    d: &'a [u8],
    pos: usize,
}
impl<'a> BR<'a> {
    fn left(&self) -> i64 {
        self.d.len() as i64 - self.pos as i64
    }
    fn u8(&mut self) -> u8 {
        let v = self.d.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn be16(&mut self) -> i32 {
        let v = u16::from_be_bytes([self.u8(), self.u8()]) as i32;
        v
    }
    fn be32(&mut self) -> u32 {
        u32::from_be_bytes([self.u8(), self.u8(), self.u8(), self.u8()])
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.d.len());
    }
    fn pixel(&mut self, bpp: i32, be: bool) -> i32 {
        match bpp * 2 + be as i32 {
            2 | 3 => self.u8() as i32,
            4 => {
                let v = (self.u8() as u16) | ((self.u8() as u16) << 8);
                v as i32
            }
            5 => {
                let v = ((self.u8() as u16) << 8) | self.u8() as u16;
                v as i32
            }
            8 => {
                let v = (self.u8() as u32) | ((self.u8() as u32) << 8) | ((self.u8() as u32) << 16) | ((self.u8() as u32) << 24);
                v as i32
            }
            9 => {
                let v = ((self.u8() as u32) << 24) | ((self.u8() as u32) << 16) | ((self.u8() as u32) << 8) | self.u8() as u32;
                v as i32
            }
            _ => 0,
        }
    }
}

impl VmncDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn bpp2(&self) -> usize {
        (self.bpp / 8) as usize
    }

    fn put_pixel(&self, dst: &mut [u8], off: usize, val: i32) {
        match self.bpp2() {
            1 => dst[off] = val as u8,
            2 => dst[off..off + 2].copy_from_slice(&(val as u16).to_le_bytes()),
            4 => dst[off..off + 4].copy_from_slice(&(val as u32).to_le_bytes()),
            _ => {}
        }
    }

    fn paint_rect(&self, dst: &mut [u8], dx: i32, dy: i32, w: i32, h: i32, color: i32) {
        let stride = self.width as usize * self.bpp2();
        let base = (dy as usize) * stride + (dx as usize) * self.bpp2();
        for j in 0..h as usize {
            for i in 0..w as usize {
                self.put_pixel(dst, base + j * stride + i * self.bpp2(), color);
            }
        }
    }

    fn paint_raw(&self, dst: &mut [u8], dx: i32, dy: i32, w: i32, h: i32, gb: &mut BR) {
        let stride = self.width as usize * self.bpp2();
        let base = (dy as usize) * stride + (dx as usize) * self.bpp2();
        for j in 0..h as usize {
            for i in 0..w as usize {
                let p = gb.pixel(self.bpp2() as i32, self.bigendian);
                self.put_pixel(dst, base + j * stride + i * self.bpp2(), p);
            }
        }
    }

    fn decode_hextile(&mut self, gb: &mut BR, dx0: i32, dy0: i32, w: i32, h: i32) -> Result<(), i32> {
        let stride = self.width as usize * self.bpp2();
        let mut j = 0i32;
        while j < h {
            let bh = if j + 16 > h { h - j } else { 16 };
            let mut i = 0i32;
            while i < w {
                if gb.left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let bw = if i + 16 > w { w - i } else { 16 };
                let flags = gb.u8();
                if flags & 1 != 0 {
                    if gb.left() < (bw * bh) as i64 * self.bpp2() as i64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut dst = self.pic.clone();
                    self.paint_raw(&mut dst, dx0 + i, dy0 + j, bw, bh, gb);
                    self.pic = dst;
                } else {
                    let mut bg = 0i32;
                    let mut fg = 0i32;
                    if flags & 2 != 0 {
                        bg = gb.pixel(self.bpp2() as i32, self.bigendian);
                    }
                    if flags & 4 != 0 {
                        fg = gb.pixel(self.bpp2() as i32, self.bigendian);
                    }
                    let rects = if flags & 8 != 0 { gb.u8() as i32 } else { 0 };
                    let color = flags & 16 != 0;
                    let mut dst = self.pic.clone();
                    self.paint_rect(&mut dst, dx0 + i, dy0 + j, bw, bh, bg);
                    self.pic = dst;
                    if gb.left() < rects as i64 * ((color as i64) * self.bpp2() as i64 + 2) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..rects {
                        if color {
                            fg = gb.pixel(self.bpp2() as i32, self.bigendian);
                        }
                        let xy = gb.u8() as i32;
                        let wh = gb.u8() as i32;
                        let (rx, ry) = (xy >> 4, xy & 0xF);
                        let (rw, rh) = ((wh >> 4) + 1, (wh & 0xF) + 1);
                        if rx + rw > w - i || ry + rh > h - j {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut dst = self.pic.clone();
                        self.paint_rect(&mut dst, dx0 + i + rx, dy0 + j + ry, rw, rh, fg);
                        self.pic = dst;
                    }
                }
                i += 16;
                let _ = stride;
            }
            j += 16;
        }
        Ok(())
    }

    fn load_cursor(&mut self, gb: &mut BR) {
        let bpp = self.bpp2() as i32;
        let n = (self.cur_w * self.cur_h) as usize;
        let raw: Vec<i32> = (0..n * 2).map(|_| gb.pixel(bpp, self.bigendian)).collect();
        let mk = |vals: &[i32]| -> Vec<u8> {
            let mut out = Vec::new();
            match bpp {
                1 => out.extend(vals.iter().map(|&v| v as u8)),
                2 => out.extend(vals.iter().flat_map(|&v| (v as u16).to_le_bytes())),
                4 => out.extend(vals.iter().flat_map(|&v| (v as u32).to_le_bytes())),
                _ => {}
            }
            out
        };
        self.curbits = mk(&raw[..n]);
        self.curmask = mk(&raw[n..]);
    }

    fn put_cursor(&mut self) {
        let stride = self.width as usize * self.bpp2();
        let mut w = self.cur_w;
        if self.width < self.cur_x + w {
            w = self.width - self.cur_x;
        }
        let mut h = self.cur_h;
        if self.height < self.cur_y + h {
            h = self.height - self.cur_y;
        }
        let mut x = self.cur_x;
        let mut y = self.cur_y;
        if x < 0 {
            w += x;
            x = 0;
        }
        if y < 0 {
            h += y;
            y = 0;
        }
        if w < 1 || h < 1 {
            return;
        }
        let bpp2 = self.bpp2();
        for j in 0..h as usize {
            for i in 0..w as usize {
                let doff = (y as usize + j) * stride + (x as usize + i) * bpp2;
                let coff = (j * self.cur_w as usize + i) * bpp2;
                match bpp2 {
                    1 => {
                        let cd = self.curbits[coff];
                        let m = self.curmask[coff];
                        self.pic[doff] = (self.pic[doff] & cd) ^ m;
                    }
                    2 => {
                        let cd = u16::from_le_bytes([self.curbits[coff], self.curbits[coff + 1]]);
                        let m = u16::from_le_bytes([self.curmask[coff], self.curmask[coff + 1]]);
                        let cur = u16::from_le_bytes([self.pic[doff], self.pic[doff + 1]]);
                        self.pic[doff..doff + 2].copy_from_slice(&((cur & cd) ^ m).to_le_bytes());
                    }
                    4 => {
                        let cd = u32::from_le_bytes(self.curbits[coff..coff + 4].try_into().unwrap());
                        let m = u32::from_le_bytes(self.curmask[coff..coff + 4].try_into().unwrap());
                        let cur = u32::from_le_bytes(self.pic[doff..doff + 4].try_into().unwrap());
                        self.pic[doff..doff + 4].copy_from_slice(&((cur & cd) ^ m).to_le_bytes());
                    }
                    _ => {}
                }
            }
        }
    }

    fn restore_cursor_area(&mut self, save: bool) {
        if self.screendta.is_empty() {
            return;
        }
        let stride = self.width as usize * self.bpp2();
        let bpp2 = self.bpp2();
        let mut w = self.cur_w;
        if self.width < self.cur_x + w {
            w = self.width - self.cur_x;
        }
        let mut h = self.cur_h;
        if self.height < self.cur_y + h {
            h = self.height - self.cur_y;
        }
        let mut dx = self.cur_x;
        let mut dy = self.cur_y;
        if dx < 0 {
            w += dx;
            dx = 0;
        }
        if dy < 0 {
            h += dy;
            dy = 0;
        }
        if w <= 0 || h <= 0 {
            return;
        }
        for i in 0..h as usize {
            let doff = (dy as usize + i) * stride + dx as usize * bpp2;
            let soff = i * self.cur_w as usize * bpp2;
            if save {
                let src: Vec<u8> = self.pic[doff..doff + w as usize * bpp2].to_vec();
                self.screendta[soff..soff + w as usize * bpp2].copy_from_slice(&src);
            } else {
                let src: Vec<u8> = self.screendta[soff..soff + w as usize * bpp2].to_vec();
                self.pic[doff..doff + w as usize * bpp2].copy_from_slice(&src);
            }
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if self.pic.len() != (self.width * self.height) as usize * self.bpp2() {
            self.pic = vec![0u8; (self.width * self.height) as usize * self.bpp2()];
        }
        let mut gb = BR { d: data, pos: 0 };
        gb.skip(2);
        let mut chunks = gb.be16();
        if 12 * chunks > gb.left() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.cursor_painted {
            self.restore_cursor_area(false);
            self.cursor_painted = false;
        }
        while chunks > 0 {
            chunks -= 1;
            if gb.left() < 12 {
                return Err(-1);
            }
            let dx = gb.be16();
            let dy = gb.be16();
            let w = gb.be16();
            let h = gb.be16();
            let enc = gb.be32();
            if dx + w > self.width || dy + h > self.height {
                return Err(AVERROR_INVALIDDATA);
            }
            match enc {
                MAGIC_WMVD => {
                    if gb.left() < 2 + (w * h) as i64 * self.bpp2() as i64 * 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    gb.skip(2);
                    self.cur_w = w;
                    self.cur_h = h;
                    self.cur_hx = dx;
                    self.cur_hy = dy;
                    if self.cur_hx > self.cur_w || self.cur_hy > self.cur_h {
                        self.cur_hx = 0;
                        self.cur_hy = 0;
                    }
                    let sz = (w * h) as usize * self.bpp2();
                    self.curbits = vec![0u8; sz];
                    self.curmask = vec![0u8; sz];
                    self.screendta = vec![0u8; sz];
                    self.load_cursor(&mut gb);
                }
                MAGIC_WMVE => gb.skip(2),
                MAGIC_WMVF => {
                    self.cur_x = dx - self.cur_hx;
                    self.cur_y = dy - self.cur_hy;
                }
                MAGIC_WMVG => gb.skip(10),
                MAGIC_WMVH => gb.skip(4),
                MAGIC_WMVI => {
                    let _depth = gb.u8();
                    gb.skip(1);
                    self.bigendian = gb.u8() != 0;
                    if gb.d.get(gb.pos - 1).copied().unwrap_or(0) & !1 != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    gb.skip(13);
                }
                MAGIC_WMVJ => gb.skip(2),
                0 => {
                    if gb.left() < (w * h) as i64 * self.bpp2() as i64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut dst = std::mem::take(&mut self.pic);
                    self.paint_raw(&mut dst, dx, dy, w, h, &mut gb);
                    self.pic = dst;
                }
                5 => {
                    self.decode_hextile(&mut gb, dx, dy, w, h)?;
                }
                _ => {
                    chunks = 0;
                }
            }
        }
        if !self.screendta.is_empty() {
            self.restore_cursor_area(true);
            self.put_cursor();
            self.cursor_painted = true;
        }
        let fmt = match self.bpp {
            8 => 11,
            16 => rustmpeg_util::av_pix_fmt_from_name("rgb555le").unwrap_or(-1),
            _ => rustmpeg_util::av_pix_fmt_from_name("0rgb32").unwrap_or(-1),
        };
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.pic));
        frame.linesize[0] = self.width * self.bpp2() as i32;
        Ok(frame)
    }
}

impl Decoder for VmncDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.bpp = match par.bits_per_coded_sample {
            8 | 16 | 32 => par.bits_per_coded_sample,
            24 => 32,
            _ => return Err(AVERROR_INVALIDDATA),
        };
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
        AV_CODEC_ID_VMNC
    }
    fn name(&self) -> &'static str {
        "vmnc"
    }
}
