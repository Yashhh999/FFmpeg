//! DVB subtitles decoder - port of dvbsubdec.c (release/9.1).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVB_SUBTITLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn default_clut16() -> [u32; 16] {
    let mut t = [0u32; 16];
    t[0] = 0;
    for i in 1..16 {
        let (r, g, b) = if i < 8 {
            (((i & 1) != 0) as u32 * 255, (((i & 2) != 0) as u32) * 255, (((i & 4) != 0) as u32) * 255)
        } else {
            (((i & 1) != 0) as u32 * 127, (((i & 2) != 0) as u32) * 127, (((i & 4) != 0) as u32) * 127)
        };
        t[i] = (255u32 << 24) | (r << 16) | (g << 8) | b;
    }
    t
}
fn default_clut256() -> [u32; 256] {
    let mut t = [0u32; 256];
    t[0] = 0;
    for i in 1..256usize {
        let v = i as u32;
        let (r, g, b); let a: u32;
        if i < 8 {
            r = if v & 1 != 0 { 255 } else { 0 };
            g = if v & 2 != 0 { 255 } else { 0 };
            b = if v & 4 != 0 { 255 } else { 0 };
            a = 63;
        } else {
            match v & 0x88 {
                0x00 => { r = (if v & 1 != 0 { 85 } else { 0 }) + (if v & 0x10 != 0 { 170 } else { 0 }); g = (if v & 2 != 0 { 85 } else { 0 }) + (if v & 0x20 != 0 { 170 } else { 0 }); b = (if v & 4 != 0 { 85 } else { 0 }) + (if v & 0x40 != 0 { 170 } else { 0 }); a = 255; }
                0x08 => { r = (if v & 1 != 0 { 85 } else { 0 }) + (if v & 0x10 != 0 { 170 } else { 0 }); g = (if v & 2 != 0 { 85 } else { 0 }) + (if v & 0x20 != 0 { 170 } else { 0 }); b = (if v & 4 != 0 { 85 } else { 0 }) + (if v & 0x40 != 0 { 170 } else { 0 }); a = 127; }
                0x80 => { r = 127 + (if v & 1 != 0 { 43 } else { 0 }) + (if v & 0x10 != 0 { 85 } else { 0 }); g = 127 + (if v & 2 != 0 { 43 } else { 0 }) + (if v & 0x20 != 0 { 85 } else { 0 }); b = 127 + (if v & 4 != 0 { 43 } else { 0 }) + (if v & 0x40 != 0 { 85 } else { 0 }); a = 255; }
                _ => { r = (if v & 1 != 0 { 43 } else { 0 }) + (if v & 0x10 != 0 { 85 } else { 0 }); g = (if v & 2 != 0 { 43 } else { 0 }) + (if v & 0x20 != 0 { 85 } else { 0 }); b = (if v & 4 != 0 { 43 } else { 0 }) + (if v & 0x40 != 0 { 85 } else { 0 }); a = 255; }
            }
        }
        t[i] = (a << 24) | (r << 16) | (g << 8) | b;
    }
    t
}

#[derive(Clone)]
struct Clut {
    id: i32,
    version: i32,
    clut4: [u32; 4],
    clut16: [u32; 16],
    clut256: [u32; 256],
}
impl Clut {
    fn new_default(id: i32) -> Self {
        let mut c = Self { id, version: -1, clut4: [0; 4], clut16: default_clut16(), clut256: default_clut256() };
        c.clut4 = [0, 0xFFFFFFFF, 0xFF000000, 0xFF7F7F7F];
        c
    }
}

#[derive(Clone, Default)]
struct ObjDisp {
    object_id: i32,
    region_id: i32,
    x: i32,
    y: i32,
}
#[derive(Clone, Default)]
struct Region {
    id: i32,
    width: i32,
    height: i32,
    depth: i32,
    clut: i32,
    pbuf: Vec<u8>,
    dirty: bool,
    displays: Vec<ObjDisp>,
}
#[derive(Clone, Default)]
struct Object {
    id: i32,
    displays: Vec<ObjDisp>,
}

#[derive(Default)]
pub struct DvbSubDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    version: i32,
    cluts: Vec<Clut>,
    regions: Vec<Region>,
    objects: Vec<Object>,
    page_displays: Vec<(i32, i32, i32)>, // region_id, x, y
    dd_x: i32,
    dd_y: i32,
}

fn rb16(d: &[u8], o: usize) -> i32 {
    ((d[o] as i32) << 8) | d[o + 1] as i32
}

fn read_2bit(dst: &mut [u8], src: &[u8], non_mod: bool, map: Option<&[u8; 4]>, x_pos: i32) -> (i32, usize) {
    let mut gb = GetBitContext::init_get_bits(src);
    let dbuf_len = dst.len() as i32;
    let mut pixels_read = x_pos;
    let mut di = x_pos as usize;
    while gb.get_bits_count() < (src.len() * 8) as i32 && pixels_read < dbuf_len {
        let bits = gb.get_bits(2) as i32;
        if bits != 0 {
            if !non_mod || bits != 1 {
                if di < dst.len() {
                    dst[di] = map.map(|m| m[bits as usize]).unwrap_or(bits as u8);
                    di += 1;
                }
            }
            pixels_read += 1;
        } else {
            let b1 = gb.get_bits(1);
            if b1 == 1 {
                let run_length = gb.get_bits(3) as i32 + 3;
                let mut bits = gb.get_bits(2) as i32;
                if non_mod && bits == 1 {
                    pixels_read += run_length;
                } else {
                    if let Some(m) = map {
                        bits = m[bits as usize] as i32;
                    }
                    let mut rl = run_length;
                    while rl > 0 && pixels_read < dbuf_len {
                        if di < dst.len() {
                            dst[di] = bits as u8;
                            di += 1;
                        }
                        pixels_read += 1;
                        rl -= 1;
                    }
                }
            } else {
                let b2 = gb.get_bits(1);
                if b2 == 0 {
                    let bits2 = gb.get_bits(2) as i32;
                    if bits2 == 2 {
                        let run_length = gb.get_bits(4) as i32 + 12;
                        let mut bits = gb.get_bits(2) as i32;
                        if non_mod && bits == 1 {
                            pixels_read += run_length;
                        } else {
                            if let Some(m) = map {
                                bits = m[bits as usize] as i32;
                            }
                            let mut rl = run_length;
                            while rl > 0 && pixels_read < dbuf_len {
                                if di < dst.len() {
                                    dst[di] = bits as u8;
                                    di += 1;
                                }
                                pixels_read += 1;
                                rl -= 1;
                            }
                        }
                    } else if bits2 == 3 {
                        let run_length = gb.get_bits(8) as i32 + 29;
                        let mut bits = gb.get_bits(2) as i32;
                        if non_mod && bits == 1 {
                            pixels_read += run_length;
                        } else {
                            if let Some(m) = map {
                                bits = m[bits as usize] as i32;
                            }
                            let mut rl = run_length;
                            while rl > 0 && pixels_read < dbuf_len {
                                if di < dst.len() {
                                    dst[di] = bits as u8;
                                    di += 1;
                                }
                                pixels_read += 1;
                                rl -= 1;
                            }
                        }
                    } else if bits2 == 1 {
                        let bits0 = map.map(|m| m[0]).unwrap_or(0);
                        for _ in 0..2 {
                            if pixels_read < dbuf_len && di < dst.len() {
                                dst[di] = bits0;
                                di += 1;
                            }
                            pixels_read += 1;
                        }
                    } else {
                        let used = ((gb.get_bits_count() + 7) >> 3) as usize;
                        return (pixels_read, used);
                    }
                } else {
                    let bits0 = map.map(|m| m[0]).unwrap_or(0);
                    if di < dst.len() {
                        dst[di] = bits0;
                        di += 1;
                    }
                    pixels_read += 1;
                }
            }
        }
    }
    let used = ((gb.get_bits_count() + 7) >> 3) as usize;
    (pixels_read, used)
}

fn read_4bit(dst: &mut [u8], src: &[u8], non_mod: bool, map: Option<&[u8; 16]>, x_pos: i32) -> (i32, usize) {
    let mut gb = GetBitContext::init_get_bits(src);
    let dbuf_len = dst.len() as i32;
    let mut pixels_read = x_pos;
    let mut di = x_pos as usize;
    while gb.get_bits_count() < (src.len() * 8) as i32 && pixels_read < dbuf_len {
        let bits = gb.get_bits(4) as i32;
        if bits != 0 {
            if !non_mod || bits != 1 {
                if di < dst.len() {
                    dst[di] = map.map(|m| m[bits as usize]).unwrap_or(bits as u8);
                    di += 1;
                }
            }
            pixels_read += 1;
        } else {
            let b1 = gb.get_bits(1);
            if b1 == 0 {
                let mut run_length = gb.get_bits(3) as i32;
                if run_length == 0 {
                    let used = ((gb.get_bits_count() + 7) >> 3) as usize;
                    return (pixels_read, used);
                }
                run_length += 2;
                let bits0 = map.map(|m| m[0]).unwrap_or(0);
                let mut rl = run_length;
                while rl > 0 && pixels_read < dbuf_len {
                    if di < dst.len() {
                        dst[di] = bits0;
                        di += 1;
                    }
                    pixels_read += 1;
                    rl -= 1;
                }
            } else {
                let b2 = gb.get_bits(1);
                if b2 == 0 {
                    let run_length = gb.get_bits(2) as i32 + 4;
                    let mut bits = gb.get_bits(4) as i32;
                    if non_mod && bits == 1 {
                        pixels_read += run_length;
                    } else {
                        if let Some(m) = map {
                            bits = m[bits as usize] as i32;
                        }
                        let mut rl = run_length;
                        while rl > 0 && pixels_read < dbuf_len {
                            if di < dst.len() {
                                dst[di] = bits as u8;
                                di += 1;
                            }
                            pixels_read += 1;
                            rl -= 1;
                        }
                    }
                } else {
                    let bits2 = gb.get_bits(2) as i32;
                    if bits2 == 2 {
                        let run_length = gb.get_bits(4) as i32 + 9;
                        let mut bits = gb.get_bits(4) as i32;
                        if non_mod && bits == 1 {
                            pixels_read += run_length;
                        } else {
                            if let Some(m) = map {
                                bits = m[bits as usize] as i32;
                            }
                            let mut rl = run_length;
                            while rl > 0 && pixels_read < dbuf_len {
                                if di < dst.len() {
                                    dst[di] = bits as u8;
                                    di += 1;
                                }
                                pixels_read += 1;
                                rl -= 1;
                            }
                        }
                    } else if bits2 == 3 {
                        let run_length = gb.get_bits(8) as i32 + 25;
                        let mut bits = gb.get_bits(4) as i32;
                        if non_mod && bits == 1 {
                            pixels_read += run_length;
                        } else {
                            if let Some(m) = map {
                                bits = m[bits as usize] as i32;
                            }
                            let mut rl = run_length;
                            while rl > 0 && pixels_read < dbuf_len {
                                if di < dst.len() {
                                    dst[di] = bits as u8;
                                    di += 1;
                                }
                                pixels_read += 1;
                                rl -= 1;
                            }
                        }
                    } else if bits2 == 1 {
                        let bits0 = map.map(|m| m[0]).unwrap_or(0);
                        for _ in 0..2 {
                            if pixels_read < dbuf_len && di < dst.len() {
                                dst[di] = bits0;
                                di += 1;
                            }
                            pixels_read += 1;
                        }
                    } else {
                        let bits0 = map.map(|m| m[0]).unwrap_or(0);
                        if di < dst.len() {
                            dst[di] = bits0;
                            di += 1;
                        }
                        pixels_read += 1;
                    }
                }
            }
        }
    }
    let used = ((gb.get_bits_count() + 7) >> 3) as usize;
    (pixels_read, used)
}

fn read_8bit(dst: &mut [u8], src: &[u8], non_mod: bool, x_pos: i32) -> (i32, usize) {
    let mut pos = 0usize;
    let mut pixels_read = x_pos;
    let mut di = x_pos as usize;
    while pos < src.len() && pixels_read < dst.len() as i32 {
        let bits0 = src[pos];
        pos += 1;
        if bits0 != 0 {
            if !non_mod || bits0 != 1 {
                if di < dst.len() {
                    dst[di] = bits0;
                    di += 1;
                }
            }
            pixels_read += 1;
        } else {
            if pos >= src.len() {
                break;
            }
            let b2 = src[pos];
            pos += 1;
            let run_length = (b2 & 0x7F) as i32;
            if b2 & 0x80 == 0 {
                if run_length == 0 {
                    return (pixels_read, pos);
                }
                let mut rl = run_length;
                while rl > 0 && pixels_read < dst.len() as i32 {
                    if di < dst.len() {
                        dst[di] = 0;
                        di += 1;
                    }
                    pixels_read += 1;
                    rl -= 1;
                }
            } else {
                if pos >= src.len() {
                    break;
                }
                let bits = src[pos];
                pos += 1;
                if non_mod && bits == 1 {
                    pixels_read += run_length;
                } else {
                    let mut rl = run_length;
                    while rl > 0 && pixels_read < dst.len() as i32 {
                        if di < dst.len() {
                            dst[di] = bits;
                            di += 1;
                        }
                        pixels_read += 1;
                        rl -= 1;
                    }
                }
            }
        }
    }
    if pos < src.len() && src[pos] == 0 {
        pos += 1;
    }
    (pixels_read, pos)
}

impl DvbSubDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn region_index(&self, id: i32) -> Option<usize> {
        self.regions.iter().position(|r| r.id == id)
    }
    fn object_index(&mut self, id: i32, create: bool) -> Option<usize> {
        if let Some(i) = self.objects.iter().position(|o| o.id == id) {
            return Some(i);
        }
        if create {
            self.objects.push(Object { id, ..Default::default() });
            Some(self.objects.len() - 1)
        } else {
            None
        }
    }

    fn parse_pixel_block(&mut self, disp: &ObjDisp, buf: &[u8], top_bottom: i32, non_mod: bool) {
        let Some(ri) = self.region_index(disp.region_id) else { return };
        self.regions[ri].dirty = true;
        let (rw, rh, depth) = (self.regions[ri].width, self.regions[ri].height, self.regions[ri].depth);
        let mut x_pos = disp.x;
        let mut y_pos = disp.y + top_bottom;
        let mut map2to4: [u8; 4] = [0x0, 0x7, 0x8, 0xF];
        let mut map2to8: [u8; 4] = [0x00, 0x77, 0x88, 0xFF];
        let mut map4to8: [u8; 16] = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        let mut i = 0usize;
        while i < buf.len() {
            if buf[i] != 0xF0 && (x_pos >= rw || y_pos >= rh) {
                return;
            }
            let code = buf[i];
            i += 1;
            match code {
                0x10 => {
                    let map: Option<&[u8]> = if depth == 8 { Some(&map2to8) } else if depth == 4 { Some(&map2to4) } else { None };
                    let row_start = (y_pos.max(0) as usize) * (rw as usize);
                    let mut rowbuf = self.regions[ri].pbuf.clone();
                    let (nx, used) = if let Some(m) = map {
                        if depth == 8 {
                            let mut m4 = [0u8; 4];
                            m4.copy_from_slice(&m[..4]);
                            read_2bit(&mut rowbuf[row_start..], &buf[i..], non_mod, Some(&m4), x_pos)
                        } else {
                            let mut m4 = [0u8; 4];
                            m4.copy_from_slice(&m[..4]);
                            read_2bit(&mut rowbuf[row_start..], &buf[i..], non_mod, Some(&m4), x_pos)
                        }
                    } else {
                        read_2bit(&mut rowbuf[row_start..], &buf[i..], non_mod, None, x_pos)
                    };
                    self.regions[ri].pbuf = rowbuf;
                    x_pos = nx;
                    i += used;
                }
                0x11 => {
                    if depth < 4 {
                        return;
                    }
                    let row_start = (y_pos.max(0) as usize) * (rw as usize);
                    let mut rowbuf = self.regions[ri].pbuf.clone();
                    let (nx, used) = if depth == 8 {
                        read_4bit(&mut rowbuf[row_start..], &buf[i..], non_mod, Some(&map4to8), x_pos)
                    } else {
                        read_4bit(&mut rowbuf[row_start..], &buf[i..], non_mod, None, x_pos)
                    };
                    self.regions[ri].pbuf = rowbuf;
                    x_pos = nx;
                    i += used;
                }
                0x12 => {
                    if depth < 8 {
                        return;
                    }
                    let row_start = (y_pos.max(0) as usize) * (rw as usize);
                    let mut rowbuf = self.regions[ri].pbuf.clone();
                    let (nx, used) = read_8bit(&mut rowbuf[row_start..], &buf[i..], non_mod, x_pos);
                    self.regions[ri].pbuf = rowbuf;
                    x_pos = nx;
                    i += used;
                }
                0x20 => {
                    if i + 1 >= buf.len() {
                        return;
                    }
                    map2to4[0] = buf[i] >> 4;
                    map2to4[1] = buf[i] & 0xF;
                    map2to4[2] = buf[i + 1] >> 4;
                    map2to4[3] = buf[i + 1] & 0xF;
                    i += 2;
                }
                0x21 => {
                    if i + 3 >= buf.len() {
                        return;
                    }
                    map2to8.copy_from_slice(&buf[i..i + 4]);
                    i += 4;
                }
                0x22 => {
                    if i + 15 >= buf.len() {
                        return;
                    }
                    map4to8.copy_from_slice(&buf[i..i + 16]);
                    i += 16;
                }
                0xF0 => {
                    x_pos = disp.x;
                    y_pos += 2;
                }
                _ => {}
            }
        }
    }

    fn parse_object_segment(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let oid = rb16(buf, 0);
        let Some(oi) = self.object_index(oid, false) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let coding = (buf[2] >> 2) & 3;
        let non_mod = (buf[2] >> 1) & 1 != 0;
        if coding != 0 {
            return Err(-1105392692);
        }
        if buf.len() < 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let top_len = rb16(buf, 3) as usize;
        let bot_len = rb16(buf, 5) as usize;
        if 7 + top_len + bot_len > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let displays = self.objects[oi].displays.clone();
        for disp in &displays {
            self.parse_pixel_block(disp, &buf[7..7 + top_len], 0, non_mod);
            if bot_len > 0 {
                self.parse_pixel_block(disp, &buf[7 + top_len..7 + top_len + bot_len], 1, non_mod);
            } else {
                self.parse_pixel_block(disp, &buf[7..7 + top_len], 1, non_mod);
            }
        }
        Ok(())
    }

    fn parse_clut_segment(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let clut_id = buf[0] as i32;
        let version = ((buf[1] >> 4) & 15) as i32;
        let ci = match self.cluts.iter().position(|c| c.id == clut_id) {
            Some(i) => i,
            None => {
                self.cluts.push(Clut::new_default(clut_id));
                self.cluts.len() - 1
            }
        };
        if self.cluts[ci].version != version {
            self.cluts[ci].version = version;
            let mut p = 2usize;
            while p + 4 < buf.len() {
                let entry_id = buf[p] as usize;
                p += 1;
                let depth = buf[p];
                let full = buf[p] & 1 != 0;
                p += 1;
                let (y, cr, cb, mut alpha);
                if full {
                    y = buf[p] as i32;
                    cr = buf[p + 1] as i32;
                    cb = buf[p + 2] as i32;
                    alpha = buf[p + 3] as i32;
                    p += 4;
                } else {
                    y = (buf[p] & 0xFC) as i32;
                    cr = ((((buf[p] & 3) << 2) | ((buf[p + 1] >> 6) & 3)) << 4) as i32;
                    cb = ((buf[p + 1] << 2) & 0xF0) as i32;
                    alpha = ((buf[p + 1] << 6) & 0xC0) as i32;
                    p += 2;
                }
                if y == 0 {
                    alpha = 0xFF;
                }
                let (r, g, b) = yuv_to_rgb_bt601_pub(y, cb, cr);
                let rgba = (((255 - alpha) as u32) << 24) | (r << 16) | (g << 8) | b;
                if depth & 0x80 != 0 && entry_id < 4 {
                    self.cluts[ci].clut4[entry_id] = rgba;
                } else if depth & 0x40 != 0 && entry_id < 16 {
                    self.cluts[ci].clut16[entry_id] = rgba;
                } else if depth & 0x20 != 0 && entry_id < 256 {
                    self.cluts[ci].clut256[entry_id] = rgba;
                }
            }
        }
        Ok(())
    }

    fn parse_region_segment(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        let region_id = buf[0] as i32;
        let fill = (buf[1] >> 3) & 1 != 0;
        let ri = match self.region_index(region_id) {
            Some(i) => i,
            None => {
                self.regions.push(Region { id: region_id, ..Default::default() });
                self.regions.len() - 1
            }
        };
        let w = rb16(buf, 2);
        let h = rb16(buf, 4);
        self.regions[ri].width = w;
        self.regions[ri].height = h;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut fillnow = fill;
        if (w * h) as usize != self.regions[ri].pbuf.len() {
            self.regions[ri].pbuf = vec![0u8; (w * h) as usize];
            fillnow = true;
            self.regions[ri].dirty = false;
        }
        let depth_bits = (buf[6] >> 2) & 7;
        let mut depth = 1 << depth_bits;
        if depth < 2 || depth > 8 {
            depth = 4;
        }
        self.regions[ri].depth = depth;
        self.regions[ri].clut = buf[7] as i32;
        let bgcolor = if depth == 8 {
            let v = buf[8] as i32;
            buf.get(9).copied().unwrap_or(0);
            v
        } else if depth == 4 {
            ((buf.get(9).copied().unwrap_or(0) >> 4) & 15) as i32
        } else {
            ((buf.get(9).copied().unwrap_or(0) >> 2) & 3) as i32
        };
        if fillnow {
            for v in self.regions[ri].pbuf.iter_mut() {
                *v = bgcolor as u8;
            }
        }
        self.regions[ri].displays.clear();
        let mut p = 10usize;
        while p + 5 < buf.len() {
            let oid = rb16(buf, p);
            p += 2;
            let Some(oi) = self.object_index(oid, true) else { continue };
            let otype = buf[p] >> 6;
            let _ = otype;
            let x = rb16(buf, p) & 0xFFF;
            p += 2;
            let y = rb16(buf, p) & 0xFFF;
            p += 2;
            if x >= w || y >= h {
                return Err(AVERROR_INVALIDDATA);
            }
            let disp = ObjDisp { object_id: oid, region_id, x, y };
            self.regions[ri].displays.push(disp.clone());
            self.objects[oi].displays.push(disp);
        }
        Ok(())
    }

    fn parse_page_segment(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let version = ((buf[1] >> 4) & 15) as i32;
        let state = (buf[1] >> 2) & 3;
        if self.version == version {
            return Ok(());
        }
        self.version = version;
        if state == 1 || state == 2 {
            self.regions.clear();
            self.objects.clear();
            self.cluts.clear();
        }
        let mut p = 2usize;
        let mut displays: Vec<(i32, i32, i32)> = Vec::new();
        while p + 4 < buf.len() {
            let rid = buf[p] as i32;
            p += 2;
            let x = rb16(buf, p);
            p += 2;
            let y = rb16(buf, p);
            p += 2;
            displays.push((rid, x, y));
        }
        self.page_displays = displays;
        Ok(())
    }

    fn build_frame(&mut self) -> Option<AVFrame> {
        for (rid, dx, dy) in self.page_displays.clone() {
            let Some(ri) = self.region_index(rid) else { continue };
            if !self.regions[ri].dirty {
                continue;
            }
            let reg = self.regions[ri].clone();
            let clut = self.cluts.iter().find(|c| c.id == reg.clut).cloned();
            let mut palette = vec![0u8; 1024];
            match reg.depth {
                2 => {
                    let t = clut.as_ref().map(|c| c.clut4).unwrap_or([0, 0xFFFFFFFF, 0xFF000000, 0xFF7F7F7F]);
                    for i in 0..4 {
                        palette[i * 4..i * 4 + 4].copy_from_slice(&t[i].to_le_bytes());
                    }
                }
                8 => {
                    let t = clut.as_ref().map(|c| c.clut256).unwrap_or_else(default_clut256);
                    for i in 0..256 {
                        palette[i * 4..i * 4 + 4].copy_from_slice(&t[i].to_le_bytes());
                    }
                }
                _ => {
                    let t = clut.as_ref().map(|c| c.clut16).unwrap_or_else(default_clut16);
                    for i in 0..16 {
                        palette[i * 4..i * 4 + 4].copy_from_slice(&t[i].to_le_bytes());
                    }
                }
            }
            let mut frame = AVFrame::new();
            frame.format = 11;
            frame.width = reg.width;
            frame.height = reg.height;
            frame.buf[0] = Some(AVBuffer::from_bytes(&reg.pbuf));
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
            frame.linesize[0] = reg.width;
            frame.linesize[1] = 1024;
            let _ = (dx, dy, self.dd_x, self.dd_y);
            return Some(frame);
        }
        None
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() <= 6 || data[0] != 0x0F {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut p = 0usize;
        let mut got_page = false;
        let mut got_region = false;
        let mut got_object = false;
        let mut got_end = false;
        let mut result: Option<AVFrame> = None;
        while data.len() - p >= 6 && data[p] == 0x0F {
            p += 1;
            let seg_type = data[p];
            p += 1;
            let _page_id = rb16(data, p);
            p += 2;
            let seg_len = rb16(data, p) as usize;
            p += 2;
            if seg_len > data.len() - p {
                break;
            }
            let body = &data[p..p + seg_len];
            match seg_type {
                0x10 => {
                    self.parse_page_segment(body)?;
                    got_page = true;
                }
                0x11 => {
                    self.parse_region_segment(body)?;
                    got_region = true;
                }
                0x12 => {
                    self.parse_clut_segment(body)?;
                }
                0x13 => {
                    self.parse_object_segment(body)?;
                    got_object = true;
                }
                0x14 => {
                    if body.len() >= 5 {
                        let ver = body[0] >> 4;
                        let _ = ver;
                        self.width = rb16(body, 1) + 1;
                        self.height = rb16(body, 3) + 1;
                    }
                }
                0x80 => {
                    got_end = true;
                    result = self.build_frame();
                }
                _ => {}
            }
            p += seg_len;
        }
        if !got_page || !got_region || !got_object {
            return Ok(result);
        }
        if !got_end {
            result = self.build_frame();
        }
        Ok(result)
    }
}

fn yuv_to_rgb_bt601_pub(y: i32, cb: i32, cr: i32) -> (u32, u32, u32) {
    // YUV_TO_RGB1/2_CCIR integer macros (BT601 limited range)
    let yy = y as i32;
    let u = cb - 128;
    let v = cr - 128;
    // r_add = (v * 91881) >> 16 etc. per colorspace.h CCIR constants:
    let r = (yy + ((91881 * v + 32768) >> 16)).clamp(0, 255) as u32;
    let g = (yy + ((-22554 * u - 46802 * v + 32768) >> 16)).clamp(0, 255) as u32;
    let b = (yy + ((116130 * u + 32768) >> 16)).clamp(0, 255) as u32;
    (r, g, b)
}

impl Decoder for DvbSubDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.version = -1;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.regions.clear();
                self.objects.clear();
                self.cluts.clear();
                self.page_displays.clear();
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        AV_CODEC_ID_DVB_SUBTITLE
    }
    fn name(&self) -> &'static str {
        "dvbsub"
    }
}
