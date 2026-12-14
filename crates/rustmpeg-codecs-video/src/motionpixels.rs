//! MotionPixels video decoder (motionpixels.c), clean-room port.
//! LE32 words byte-swapped then read MSB-first; RGB555 output via YUV
//! gradient reconstruction.

use crate::motionpixels_table::MP_RGB_YUV_TABLE;
use rustmpeg_bitstream::{GetBitContext, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MOTIONPIXELS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MAX_HUFF_CODES: usize = 16;

fn yuv_to_rgb(y: i32, v: i32, u: i32, clip: bool) -> i32 {
    let r = (1000 * y + 701 * v) / 1000;
    let g = (1000 * y - 357 * v - 172 * u) / 1000;
    let b = (1000 * y + 886 * u) / 1000;
    if clip {
        let cm = |x: i32| ((x * 8).clamp(0, 255) & 0xF8) as i32;
        return ((cm(r) & 0xF8) << 7) | ((cm(g) & 0xF8) << 2) | (((b * 8).clamp(0, 255)) >> 3);
    }
    if (0..32).contains(&r) && (0..32).contains(&g) && (0..32).contains(&b) {
        return (r << 10) | (g << 5) | b;
    }
    1 << 15
}

#[derive(Clone, Copy, Default)]
struct HuffCode {
    size: i32,
    delta: i32,
}

#[derive(Clone, Copy, Default)]
struct YuvPixel {
    y: i32,
    v: i32,
    u: i32,
}

pub struct MotionPixelsDecoder {
    width: usize,
    height: usize,
    extradata: Vec<u8>,
    frame_buf: Vec<u8>, // RGB555 persistent frame (linesize = width*2)
    changes_map: Vec<u8>,
    offset_bits_len: i32,
    codes_count: usize,
    current_codes_count: usize,
    max_codes_bits: i32,
    codes: [HuffCode; MAX_HUFF_CODES],
    vlc: Option<VlcTable>,
    vpt: Vec<YuvPixel>,
    hpt: Vec<YuvPixel>,
    gradient_scale: [i32; 3],
    opened: bool,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for MotionPixelsDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionPixelsDecoder {
    pub fn new() -> Self {
        MotionPixelsDecoder {
            width: 0,
            height: 0,
            extradata: Vec::new(),
            frame_buf: Vec::new(),
            changes_map: Vec::new(),
            offset_bits_len: 0,
            codes_count: 0,
            current_codes_count: 0,
            max_codes_bits: 0,
            codes: [HuffCode::default(); MAX_HUFF_CODES],
            vlc: None,
            vpt: Vec::new(),
            hpt: Vec::new(),
            gradient_scale: [0; 3],
            opened: false,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    fn px(&self, x: usize, y: usize) -> u16 {
        let off = y * self.width * 2 + x * 2;
        u16::from_le_bytes([self.frame_buf[off], self.frame_buf[off + 1]])
    }

    fn set_px(&mut self, x: usize, y: usize, c: u16) {
        let off = y * self.width * 2 + x * 2;
        self.frame_buf[off..off + 2].copy_from_slice(&c.to_le_bytes());
    }

    fn get_yuv(&self, x: usize, y: usize) -> YuvPixel {
        let c = (self.px(x, y) & 0x7FFF) as usize;
        let t = MP_RGB_YUV_TABLE[c];
        YuvPixel { y: t[0] as i32, v: t[1] as i32, u: t[2] as i32 }
    }

    fn set_rgb(&mut self, x: usize, y: usize, p: &YuvPixel) {
        let c = yuv_to_rgb(p.y, p.v, p.u, true) as u16;
        self.set_px(x, y, c);
    }

    fn gradient(&mut self, component: usize, v: i32) -> i32 {
        let delta = (v - 7) * self.gradient_scale[component];
        self.gradient_scale[component] = if v == 0 || v == 14 { 2 } else { 1 };
        delta
    }

    fn get_vlc(&self, gb: &mut GetBitContext) -> i32 {
        match &self.vlc {
            Some(t) => t.get_vlc2(gb, self.max_codes_bits),
            None => self.codes[0].delta,
        }
    }

    fn read_changes_map(&mut self, gb: &mut GetBitContext, mut count: usize, bits_len: i32, read_color: bool) {
        let mut color: u16 = 0;
        while count > 0 {
            count -= 1;
            let offset = gb.get_bits_long(self.offset_bits_len) as usize;
            let mut w = gb.get_bits(bits_len) as usize + 1;
            let mut h = gb.get_bits(bits_len) as usize + 1;
            if read_color {
                color = gb.get_bits(15) as u16;
            }
            let x = offset % self.width;
            let y = offset / self.width;
            if y >= self.height {
                continue;
            }
            w = w.min(self.width - x);
            h = h.min(self.height - y);
            let mut off = offset;
            while h > 0 {
                h -= 1;
                if off < self.changes_map.len() {
                    self.changes_map[off] = w as u8;
                }
                if read_color {
                    let yy = off / self.width;
                    let xx = off % self.width;
                    for i in 0..w {
                        self.set_px(xx + i, yy, color);
                    }
                }
                off += self.width;
            }
        }
    }

    fn get_code_rec(&mut self, gb: &mut GetBitContext, mut size: i32) -> Result<(), i32> {
        while gb.get_bits1() != 0 {
            size += 1;
            if size > self.max_codes_bits {
                return Err(AVERROR_INVALIDDATA);
            }
            self.get_code_rec(gb, size)?;
        }
        if self.current_codes_count >= self.codes_count {
            return Err(AVERROR_INVALIDDATA);
        }
        self.codes[self.current_codes_count].size = size;
        self.current_codes_count += 1;
        Ok(())
    }

    fn read_codes_table(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.codes_count == 1 {
            self.codes[0].delta = gb.get_bits(4) as i32;
        } else {
            self.max_codes_bits = gb.get_bits(4) as i32;
            for i in 0..self.codes_count {
                self.codes[i].delta = gb.get_bits(4) as i32;
            }
            self.current_codes_count = 0;
            self.get_code_rec(gb, 0)?;
            if self.current_codes_count < self.codes_count {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    fn decode_line(&mut self, gb: &mut GetBitContext, y: usize) {
        let w = self.width;
        let y0 = y * w;
        let mut p = self.vpt[y];
        let mut x = 0usize;
        if self.changes_map[y0 + x] == 0 {
            self.gradient_scale = [1; 3];
            x += 1;
        }
        while x < w {
            let cw = self.changes_map[y0 + x] as usize;
            if cw != 0 {
                if (y & 3) == 0 {
                    if self.changes_map[y0 + x + w] < cw as u8
                        || self.changes_map[y0 + x + w * 2] < cw as u8
                        || self.changes_map[y0 + x + w * 3] < cw as u8 {
                        let mut i = (x + 3) & !3;
                        while i < x + cw {
                            let idx = ((y / 4) * w + i) / 4;
                            self.hpt[idx] = self.get_yuv(i, y);
                            i += 4;
                        }
                    }
                }
                x += cw;
                self.gradient_scale = [1; 3];
                p = self.get_yuv(x - 1, y);
            } else {
                p.y += self.gradient(0, self.get_vlc(gb));
                p.y = p.y.clamp(0, 31);
                if (x & 3) == 0 {
                    if (y & 3) == 0 {
                        p.v += self.gradient(1, self.get_vlc(gb));
                        p.v = p.v.clamp(-32, 31);
                        p.u += self.gradient(2, self.get_vlc(gb));
                        p.u = p.u.clamp(-32, 31);
                        self.hpt[((y / 4) * w + x) / 4] = p;
                    } else {
                        let t = self.hpt[((y / 4) * w + x) / 4];
                        p.v = t.v;
                        p.u = t.u;
                    }
                }
                self.set_rgb(x, y, &p);
                x += 1;
            }
        }
    }

    fn decode_frame_helper(&mut self, gb: &mut GetBitContext) {
        let w = self.width;
        // C: `YuvPixel p` persists across iterations (not reloaded from vpt[y]
        // in the else branch); changes_map[0]=1 was set before this call, so
        // y=0 always takes the if branch and initializes p.
        let mut p = YuvPixel::default();
        for y in 0..self.height {
            if self.changes_map[y * w] != 0 {
                self.gradient_scale = [1; 3];
                p = self.get_yuv(0, y);
            } else {
                p.y += self.gradient(0, self.get_vlc(gb));
                p.y = p.y.clamp(0, 31);
                if (y & 3) == 0 {
                    p.v += self.gradient(1, self.get_vlc(gb));
                    p.v = p.v.clamp(-32, 31);
                    p.u += self.gradient(2, self.get_vlc(gb));
                    p.u = p.u.clamp(-32, 31);
                }
                self.vpt[y] = p;
                self.set_rgb(0, y, &p);
            }
        }
        for y0 in 0..2 {
            let mut y = y0;
            while y < self.height {
                self.decode_line(gb, y);
                y += 2;
            }
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<(), i32> {
        // byte-swap each 32-bit word (LE -> BE for MSB-first reader)
        let mut buf = data.to_vec();
        let nwords = buf.len() / 4;
        for i in 0..nwords {
            buf[i * 4..i * 4 + 4].reverse();
        }
        let mut gb = GetBitContext::init_get_bits(&buf);
        for v in self.changes_map.iter_mut() {
            *v = 0;
        }
        let start_i = if self.extradata.get(1).copied().unwrap_or(0) & 2 != 0 { 0 } else { 1 };
        let mut early_end = false;
        for i in start_i..2 {
            let count1 = gb.get_bits(12) as usize;
            let count2 = gb.get_bits(12) as usize;
            self.read_changes_map(&mut gb, count1, 8, i != 0);
            self.read_changes_map(&mut gb, count2, 4, i != 0);
        }
        self.codes_count = gb.get_bits(4) as usize;
        if self.codes_count == 0 {
            early_end = true;
        }
        if !early_end {
            if self.changes_map[0] == 0 {
                let c = gb.get_bits(15) as u16;
                self.set_px(0, 0, c);
                self.changes_map[0] = 1;
            }
            if self.read_codes_table(&mut gb).is_err() {
                early_end = true;
            }
        }
        if !early_end {
            let mut sz = gb.get_bits(18) as i64;
            if self.extradata.first() != Some(&5) {
                sz += gb.get_bits(18) as i64;
            }
            if sz == 0 {
                early_end = true;
            } else if self.codes_count > 1 {
                let mut lens = vec![0i8; self.codes_count];
                let mut syms = vec![0i32; self.codes_count];
                for i in 0..self.codes_count {
                    let src = self.codes_count - 1 - i;
                    lens[i] = self.codes[src].size as i8;
                    syms[i] = self.codes[src].delta;
                }
                match VlcTable::init_from_lengths(self.max_codes_bits, &lens, Some(&syms), 0) {
                    Ok(t) => {
                        self.vlc = Some(t);
                        self.decode_frame_helper(&mut gb);
                        self.vlc = None;
                    }
                    Err(_) => {}
                }
            } else {
                self.decode_frame_helper(&mut gb);
            }
        }
        let _ = early_end;
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_PIX_FMT_RGB555;
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.frame_buf));
        frame.linesize[0] = (self.width * 2) as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for MotionPixelsDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        self.extradata = par.extradata.clone();
        let w4 = (self.width + 3) & !3;
        let h4 = (self.height + 3) & !3;
        self.changes_map = vec![0u8; self.width * h4];
        self.offset_bits_len = (self.width * self.height).ilog2() as i32 + 1;
        self.vpt = vec![YuvPixel::default(); self.height];
        self.hpt = vec![YuvPixel::default(); (h4 / 4) * (w4 / 4)];
        self.frame_buf = vec![0u8; self.width * 2 * self.height];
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
                let data = pkt.data().to_vec();
                self.decode(&data)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MOTIONPIXELS
    }

    fn name(&self) -> &'static str {
        "motionpixels"
    }
}
