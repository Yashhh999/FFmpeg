//! MJPEG decoder (baseline DCT, Huffman) - port of mjpegdec.c core path.

use crate::jpeg_tables::*;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    dc_table: usize,
    ac_table: usize,
    dc_pred: i32,
    width_blocks: usize,
    height_blocks: usize,
    stride: usize,
}

#[derive(Debug, Clone)]
struct HuffSpec {
    bits: [u8; 17],
    vals: Vec<u8>,
}

/// JPEG entropy bit reader (0xFF00 unstuffing, RST handling, MSB-first).
#[derive(Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: i32,
    done: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0, done: false }
    }

    pub fn at_end(&self) -> bool { self.done && self.bit_cnt == 0 }

    fn refill(&mut self) {
        while self.bit_cnt <= 24 {
            if self.pos >= self.data.len() {
                self.bit_buf <<= 8;
                self.bit_cnt += 8;
                self.done = true;
                continue;
            }
            let b = self.data[self.pos];
            if b == 0xFF {
                if self.pos + 1 >= self.data.len() {
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_cnt += 8;
                    self.pos += 1;
                    continue;
                }
                let n = self.data[self.pos + 1];
                if n == 0x00 {
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_cnt += 8;
                    self.pos += 2;
                } else if (0xD0..=0xD7).contains(&n) {
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_cnt += 8;
                    self.pos += 1;
                    break;
                } else {
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_cnt += 8;
                    self.pos += 1;
                    self.done = true;
                }
            } else {
                self.bit_buf = (self.bit_buf << 8) | b as u32;
                self.bit_cnt += 8;
                self.pos += 1;
            }
        }
    }

    pub fn get_bit(&mut self) -> Result<i32, i32> {
        if self.bit_cnt < 1 {
            self.refill();
        }
        self.bit_cnt -= 1;
        Ok(((self.bit_buf >> self.bit_cnt) & 1) as i32)
    }

    pub fn get_bits(&mut self, n: i32) -> Result<u32, i32> {
        if n <= 0 { return Ok(0); }
        if self.bit_cnt < n {
            self.refill();
        }
        if self.bit_cnt < n {
            self.bit_buf = (self.bit_buf << (n - self.bit_cnt)) | ((1u32 << (n - self.bit_cnt)) - 1);
            self.bit_cnt = n;
        }
        self.bit_cnt -= n;
        Ok((self.bit_buf >> self.bit_cnt) & ((1u32 << n) - 1))
    }

    pub fn restart(&mut self) {
        self.bit_cnt = 0;
        self.bit_buf = 0;
        if self.pos + 1 < self.data.len() && self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
            self.pos += 2;
        }
        self.done = false;
    }
}

fn arr17(s: &[u8]) -> [u8; 17] {
    let mut a = [0u8; 17];
    a.copy_from_slice(&s[..17.min(s.len())]);
    a
}

fn decode_huff(br: &mut BitReader, spec: &HuffSpec) -> Result<u8, i32> {
    let mut code: i32 = 0;
    let mut idx: i32 = 0;
    for len in 1..=16 {
        code = (code << 1) | br.get_bit()?;
        let count = spec.bits[len] as i32;
        if count > 0 && code - idx < count {
            let mut pos = 0usize;
            for l in 1..len {
                pos += spec.bits[l] as usize;
            }
            pos += (code - idx) as usize;
            return Ok(*spec.vals.get(pos).ok_or(AVERROR_INVALIDDATA)?);
        }
        idx = (idx + count) << 1;
    }
    Err(AVERROR_INVALIDDATA)
}

#[inline]
fn extend_receive(v: u32, t: usize) -> i32 {
    if t == 0 { return 0; }
    let v = v as i32;
    if v < (1i32 << (t - 1)) {
        v - ((1i32 << t) - 1)
    } else {
        v
    }
}

#[inline]
fn clip8(v: i32) -> u8 { v.clamp(0, 255) as u8 }

/// 8x8 inverse DCT (direct float).
pub fn idct8x8(block: &[i16]) -> [i32; 64] {
    let mut tmp = [0f32; 64];
    let mut out = [0i32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0f32;
            for u in 0..8 {
                let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                s += cu * block[y * 8 + u] as f32 * (((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI) / 16.0).cos();
            }
            tmp[y * 8 + x] = s * 0.5;
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let mut s = 0f32;
            for v in 0..8 {
                let cv = if v == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                s += cv * tmp[v * 8 + x] * (((2 * y + 1) as f32 * v as f32 * std::f32::consts::PI) / 16.0).cos();
            }
            out[y * 8 + x] = (s * 0.5 + 0.5) as i32;
        }
    }
    out
}

#[derive(Debug)]
pub struct MjpegDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    qtab: Vec<[u16; 64]>,
    huff_dc: Vec<HuffSpec>,
    huff_ac: Vec<HuffSpec>,
    comps: Vec<Comp>,
    width: i32,
    height: i32,
    progress: bool,
    restart_interval: i32,
}

impl Default for MjpegDecoder {
    fn default() -> Self { Self::new() }
}

impl MjpegDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            qtab: vec![[16u16; 64]; 4],
            huff_dc: Vec::new(),
            huff_ac: Vec::new(),
            comps: Vec::new(),
            width: 0,
            height: 0,
            progress: false,
            restart_interval: 0,
        }
    }

    fn reset_pred(&mut self) {
        for c in self.comps.iter_mut() {
            c.dc_pred = 0;
        }
    }

    fn install_std_huff(&mut self) {
        self.huff_dc = vec![
            HuffSpec { bits: arr17(DC_LUM_BITS), vals: DC_VAL.to_vec() },
            HuffSpec { bits: arr17(DC_CHR_BITS), vals: DC_VAL.to_vec() },
        ];
        self.huff_ac = vec![
            HuffSpec { bits: arr17(AC_LUM_BITS), vals: AC_LUM_VAL.to_vec() },
            HuffSpec { bits: arr17(AC_CHR_BITS), vals: AC_CHR_VAL.to_vec() },
        ];
    }

    fn decode_block(&mut self, br: &mut BitReader, ci: usize, out: &mut [i16]) -> Result<(), i32> {
        let comp = self.comps[ci].clone();
        let dc_spec = &self.huff_dc[comp.dc_table.min(self.huff_dc.len().saturating_sub(1))];
        let t = decode_huff(br, dc_spec)? as usize;
        let diff = if t > 0 {
            let v = br.get_bits(t as i32)?;
            extend_receive(v, t)
        } else {
            0
        };
        self.comps[ci].dc_pred += diff;
        let dc_pred = self.comps[ci].dc_pred;
        let q = self.qtab[comp.tq.min(self.qtab.len() - 1)];
        let ac_spec = &self.huff_ac[comp.ac_table.min(self.huff_ac.len().saturating_sub(1))];
        let mut block = [0i16; 64];
        block[0] = (dc_pred * q[0] as i32) as i16;
        let mut k: usize = 1;
        while k < 64 {
            let rs = decode_huff(br, ac_spec)? as usize;
            let run = rs >> 4;
            let size = rs & 15;
            if size == 0 {
                if run != 15 {
                    break;
                }
                k += 16;
                continue;
            }
            k += run;
            if k >= 64 { break; }
            let v = br.get_bits(size as i32)?;
            let val = extend_receive(v, size);
            let zz = ZIGZAG[k];
            block[zz] = (val * q[k] as i32) as i16;
            k += 1;
        }
        out.copy_from_slice(&block);
        Ok(())
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.qtab = vec![[16u16; 64]; 4];
        self.huff_dc.clear();
        self.huff_ac.clear();
        self.comps.clear();
        self.progress = false;
        self.restart_interval = 0;
        let mut pos = 2usize;
        self.install_std_huff();
        let mut sof: Option<(i32, i32)> = None;
        let mut scan_data: &[u8] = &[];
        while pos + 4 <= data.len() {
            if data[pos] != 0xFF {
                match data[pos..].iter().position(|&b| b == 0xFF) {
                    Some(off) => pos += off,
                    None => break,
                }
                continue;
            }
            let mut marker = data[pos + 1];
            while marker == 0xFF && pos + 2 < data.len() {
                pos += 1;
                marker = data[pos + 1];
            }
            pos += 2;
            match marker {
                0xD9 => break,
                0x01 | 0xD0..=0xD7 => continue,
                _ => {}
            }
            if pos + 2 > data.len() { break; }
            let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            if len < 2 { break; }
            let seg_end = (pos + len).min(data.len());
            let seg = &data[pos + 2..seg_end];
            match marker {
                0xDB => {
                    let mut p = 0usize;
                    while p < seg.len() {
                        let pq = (seg[p] >> 4) as usize;
                        let tq = (seg[p] & 0x0F) as usize;
                        p += 1;
                        if tq >= self.qtab.len() { self.qtab.resize(tq + 1, [16u16; 64]); }
                        if pq == 0 {
                            if p + 64 > seg.len() { break; }
                            for i in 0..64 { self.qtab[tq][i] = seg[p + i] as u16; }
                            p += 64;
                        } else {
                            if p + 128 > seg.len() { break; }
                            for i in 0..64 { self.qtab[tq][i] = u16::from_be_bytes([seg[p + i * 2], seg[p + i * 2 + 1]]); }
                            p += 128;
                        }
                    }
                }
                0xC4 => {
                    let mut p = 0usize;
                    while p < seg.len() {
                        let cls = (seg[p] >> 4) as usize;
                        let id = (seg[p] & 0x0F) as usize;
                        p += 1;
                        if p + 16 > seg.len() { break; }
                        let mut bits = [0u8; 17];
                        bits[1..].copy_from_slice(&seg[p..p + 16]);
                        p += 16;
                        let total: usize = bits.iter().map(|&b| b as usize).sum();
                        if p + total > seg.len() { break; }
                        let vals = seg[p..p + total].to_vec();
                        p += total;
                        let spec = HuffSpec { bits, vals };
                        let table = if cls == 0 { &mut self.huff_dc } else { &mut self.huff_ac };
                        if id >= table.len() { table.resize(id + 1, HuffSpec { bits: [0; 17], vals: Vec::new() }); }
                        table[id] = spec;
                    }
                }
                0xDD => {
                    if seg.len() >= 2 {
                        self.restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as i32;
                    }
                }
                0xC0 | 0xC1 | 0xC2 => {
                    self.progress = marker == 0xC2;
                    if seg.len() >= 6 {
                        let h = u16::from_be_bytes([seg[1], seg[2]]) as i32;
                        let w = u16::from_be_bytes([seg[3], seg[4]]) as i32;
                        let ncomp = seg[5] as usize;
                        let mut maxh = 1usize;
                        let mut maxv = 1usize;
                        let mut raw = Vec::new();
                        for i in 0..ncomp {
                            let base = 6 + i * 3;
                            if base + 2 >= seg.len() { break; }
                            let hv = seg[base + 1];
                            let hh = (hv >> 4).max(1) as usize;
                            let vv = (hv & 0x0F).max(1) as usize;
                            maxh = maxh.max(hh);
                            maxv = maxv.max(vv);
                            raw.push((seg[base], hh, vv, seg[base + 2] as usize));
                        }
                        self.width = w;
                        self.height = h;
                        self.comps = raw
                            .iter()
                            .map(|&(id, hh, vv, tq)| Comp {
                                id,
                                h: hh,
                                v: vv,
                                tq,
                                dc_table: 0,
                                ac_table: 0,
                                dc_pred: 0,
                                width_blocks: (((w as usize) + maxh * 8 - 1) / (maxh * 8)) * hh,
                                height_blocks: (((h as usize) + maxv * 8 - 1) / (maxv * 8)) * vv,
                                stride: 0,
                            })
                            .collect();
                        for c in self.comps.iter_mut() {
                            c.stride = c.width_blocks * 8;
                        }
                        sof = Some((w, h));
                    }
                }
                0xDA => {
                    if seg.is_empty() { return Err(AVERROR_INVALIDDATA); }
                    let ncomp = seg[0] as usize;
                    for i in 0..ncomp {
                        let base = 1 + i * 2;
                        if base + 1 >= seg.len() { break; }
                        let id = seg[base];
                        let tt = seg[base + 1];
                        if let Some(c) = self.comps.iter_mut().find(|c| c.id == id) {
                            c.dc_table = (tt >> 4) as usize;
                            c.ac_table = (tt & 0x0F) as usize;
                        }
                    }
                    scan_data = &data[seg_end.min(data.len())..];
                    break;
                }
                _ => {}
            }
            pos += len;
        }
        let (w, h) = sof.ok_or(AVERROR_INVALIDDATA)?;
        if w <= 0 || h <= 0 || self.comps.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut br = BitReader::new(scan_data);
        self.reset_pred();
        let ncomp = self.comps.len();
        let mut planes: Vec<Vec<i16>> = self
            .comps
            .iter()
            .map(|c| vec![0i16; c.width_blocks * c.height_blocks * 64])
            .collect();
        let maxh = self.comps.iter().map(|c| c.h).max().unwrap_or(1);
        let maxv = self.comps.iter().map(|c| c.v).max().unwrap_or(1);
        let mcus_x = ((w as usize) + maxh * 8 - 1) / (maxh * 8);
        let mcus_y = ((h as usize) + maxv * 8 - 1) / (maxv * 8);
        let mut mcu_count = 0i32;
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                for ci in 0..ncomp {
                    let comp = self.comps[ci].clone();
                    for vy in 0..comp.v {
                        for hx in 0..comp.h {
                            if self.restart_interval > 0 && mcu_count > 0 && mcu_count % self.restart_interval == 0 && hx == 0 && vy == 0 && ci == 0 {
                                br.restart();
                                self.reset_pred();
                            }
                            let bx = mx * comp.h + hx;
                            let by = my * comp.v + vy;
                            let block_idx = by * comp.width_blocks + bx;
                            let _ = self.decode_block(&mut br, ci, &mut planes[ci][block_idx * 64..(block_idx + 1) * 64]);
                        }
                    }
                }
                mcu_count += 1;
            }
        }
        let mut comp_planes_u8: Vec<Vec<u8>> = Vec::new();
        for (ci, comp) in self.comps.iter().enumerate() {
            let mut out = vec![0u8; comp.width_blocks * 8 * comp.height_blocks * 8];
            for by in 0..comp.height_blocks {
                for bx in 0..comp.width_blocks {
                    let idx = (by * comp.width_blocks + bx) * 64;
                    let spatial = idct8x8(&planes[ci][idx..idx + 64]);
                    for y in 0..8 {
                        for x in 0..8 {
                            out[(by * 8 + y) * (comp.width_blocks * 8) + bx * 8 + x] = clip8(spatial[y * 8 + x] + 128);
                        }
                    }
                }
            }
            comp_planes_u8.push(out);
        }
        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        if ncomp == 1 {
            frame.format = AV_PIX_FMT_GRAY8;
            let cw = self.comps[0].width_blocks * 8;
            let mut data_out = vec![0u8; (w * h) as usize];
            for y in 0..h as usize {
                data_out[y * w as usize..(y + 1) * w as usize]
                    .copy_from_slice(&comp_planes_u8[0][y * cw..y * cw + w as usize]);
            }
            frame.buf[0] = Some(AVBuffer::from_bytes(&data_out));
            frame.linesize[0] = w;
        } else if ncomp >= 3 {
            frame.format = AV_PIX_FMT_YUVJ420P;
            let ycw = self.comps[0].width_blocks * 8;
            let mut ydata = vec![0u8; (w * h) as usize];
            for y in 0..h as usize {
                ydata[y * w as usize..(y + 1) * w as usize]
                    .copy_from_slice(&comp_planes_u8[0][y * ycw..y * ycw + w as usize]);
            }
            frame.buf[0] = Some(AVBuffer::from_bytes(&ydata));
            frame.linesize[0] = w;
            let c1 = &self.comps[1];
            let cw2 = (((w as usize) * c1.h + maxh - 1) / maxh.max(1)) as i32;
            let ch2 = (((h as usize) * c1.v + maxv - 1) / maxv.max(1)) as i32;
            for ci in 1..3.min(ncomp) {
                let comp = &self.comps[ci];
                let stride = comp.width_blocks * 8;
                let mut plane = vec![0u8; (cw2 * ch2) as usize];
                let step_x = (comp.width_blocks * 8).max(1) / (cw2.max(1) as usize);
                let step_y = (comp.height_blocks * 8).max(1) / (ch2.max(1) as usize);
                for y in 0..ch2.max(0) as usize {
                    for x in 0..cw2.max(0) as usize {
                        let sx = (x * step_x).min(comp.width_blocks * 8 - 1);
                        let sy = (y * step_y).min(comp.height_blocks * 8 - 1);
                        plane[y * cw2 as usize + x] = comp_planes_u8[ci][sy * stride + sx];
                    }
                }
                frame.buf[ci] = Some(AVBuffer::from_bytes(&plane));
                frame.linesize[ci] = cw2;
            }
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(frame)
    }
}

impl Decoder for MjpegDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let f = self.decode_frame(pkt.data())?;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MJPEG
    }

    fn name(&self) -> &'static str {
        "mjpeg"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idct_dc_only() {
        let mut b = [0i16; 64];
        b[0] = 64;
        let o = idct8x8(&b);
        assert!(o.iter().all(|&v| (v - 8).abs() <= 1), "{:?}", &o[..8]);
    }

    #[test]
    fn bitreader_unstuff() {
        let mut br = BitReader::new(&[0xFF, 0x00, 0x41]);
        assert_eq!(br.get_bits(8).unwrap(), 0xFF);
        assert_eq!(br.get_bits(8).unwrap(), 0x41);
    }
}
