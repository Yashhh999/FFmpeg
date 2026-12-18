//! Dxtory screen-capture decoder — port of `libavcodec/dxtory.c`.
//!
//! Two bitstream generations are supported: v1 stores raw planes (RGB24,
//! BGR24, RGB555LE, RGB565LE, YUV444P, YUV420P, YUV410P); v2 is a
//! slice-based LRU-coded stream read with the little-endian bitstream
//! reader. A `0x20` bit in the frame type asks for a vertical flip, which
//! this port applies to the finished planes (equivalent to upstream's
//! negative-linesize `do_vflip` bracket around decoding).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXTORY;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555LE, AV_PIX_FMT_RGB565LE,
    AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

const AVERROR_ENOMEM: i32 = -12;

fn ceil_rshift(v: i32, n: i32) -> i32 {
    if v <= 0 { 0 } else { (v + (1 << n) - 1) >> n }
}

/// Little-endian bitstream reader (`BITSTREAM_READER_LE` get_bits.h).
struct LeBitReader<'a> {
    data: &'a [u8],
    index: usize,
    size_bits: usize,
}

impl<'a> LeBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            index: 0,
            size_bits: data.len().saturating_mul(8),
        }
    }

    fn bits_left(&self) -> i64 {
        self.size_bits as i64 - self.index as i64
    }

    fn get_bits1(&mut self) -> u32 {
        let bit = if self.index < self.size_bits {
            (self.data[self.index >> 3] >> (self.index & 7)) & 1
        } else {
            0
        };
        // The checked reader clamps the index at size_in_bits_plus8.
        self.index = (self.index + 1).min(self.size_bits + 8);
        u32::from(bit)
    }

    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for k in 0..n {
            v |= self.get_bits1() << k;
        }
        v
    }

    /// `get_unary(gb, stop, len)` (unary.h).
    fn get_unary(&mut self, stop: u32, len: u32) -> u32 {
        let mut i = 0;
        while i < len && self.get_bits1() != stop {
            i += 1;
        }
        i
    }
}

/// Decoded planes before they are wrapped into an `AVFrame`.
struct DxtFrame {
    format: i32,
    width: i32,
    height: i32,
    planes: [Vec<u8>; 3],
    linesize: [usize; 3],
}

fn alloc_zeroed(n: usize) -> Result<Vec<u8>, i32> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| AVERROR_ENOMEM)?;
    v.resize(n, 0);
    Ok(v)
}

impl DxtFrame {
    fn new(format: i32, width: i32, height: i32) -> Result<Self, i32> {
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = width as usize;
        let h = height as usize;
        // Upstream gets linesizes from av_frame_get_buffer (32/64-byte
        // aligned). Some v1 paths intentionally write a few bytes past the
        // visible row into that padding, so keep padding here too.
        let align = |v: usize| (v + 63) & !63;
        let (cw, ch, bpp) = if format == AV_PIX_FMT_YUV420P {
            (
                ceil_rshift(width, 1) as usize,
                ceil_rshift(height, 1) as usize,
                1,
            )
        } else if format == AV_PIX_FMT_YUV410P {
            (
                ceil_rshift(width, 2) as usize,
                ceil_rshift(height, 2) as usize,
                1,
            )
        } else if format == AV_PIX_FMT_YUV444P {
            (w, h, 1)
        } else if format == AV_PIX_FMT_RGB555LE || format == AV_PIX_FMT_RGB565LE {
            (0, 0, 2)
        } else {
            (0, 0, 3)
        };
        let ls0 = align(w * bpp);
        let (ls1, ls2) = if cw > 0 {
            (align(cw), align(cw))
        } else {
            (0, 0)
        };
        let n0 = ls0 * h;
        let n1 = ls1 * ch;
        Ok(Self {
            format,
            width,
            height,
            planes: [alloc_zeroed(n0)?, alloc_zeroed(n1)?, alloc_zeroed(n1)?],
            linesize: [ls0, ls1, ls2],
        })
    }

    fn w(&mut self, plane: usize, idx: usize, val: u8) {
        if let Some(p) = self.planes.get_mut(plane) {
            if let Some(d) = p.get_mut(idx) {
                *d = val;
            }
        }
    }

    fn copy(&mut self, plane: usize, idx: usize, src: &[u8]) {
        if let Some(p) = self.planes.get_mut(plane) {
            if let Some(d) = p.get_mut(idx..idx + src.len()) {
                d.copy_from_slice(src);
            }
        }
    }

    /// Vertical flip of every plane (upstream `do_vflip`).
    fn vflip(&mut self) {
        for p in 0..3 {
            let stride = self.linesize[p];
            if stride == 0 || self.planes[p].is_empty() {
                continue;
            }
            let plane_h = if p == 0 {
                self.height as usize
            } else {
                match self.format {
                    AV_PIX_FMT_YUV420P => ceil_rshift(self.height, 1) as usize,
                    AV_PIX_FMT_YUV410P => ceil_rshift(self.height, 2) as usize,
                    _ => self.height as usize,
                }
            };
            let rows = (self.planes[p].len() / stride).min(plane_h);
            for r in 0..rows / 2 {
                let a = r * stride;
                let b = (rows - 1 - r) * stride;
                for k in 0..stride {
                    self.planes[p].swap(a + k, b + k);
                }
            }
        }
    }

    fn into_frame(self) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = self.format;
        f.width = self.width;
        f.height = self.height;
        for p in 0..3 {
            f.linesize[p] = self.linesize[p] as i32;
            if !self.planes[p].is_empty() {
                f.buf[p] = Some(AVBuffer::from_bytes(&self.planes[p]));
            }
        }
        f.pict_type = rustmpeg_util::frame::picture_type::I;
        f
    }
}

/// Byte read with the C zero-padding convention: past the end of the packet
/// the input buffer is padded with zeros (`AV_INPUT_BUFFER_PADDING_SIZE`).
fn src_byte(src: &[u8], at: usize) -> u8 {
    src.get(at).copied().unwrap_or(0)
}

/// `N` bytes at `at`, zero-padded past the end.
fn src_n<const N: usize>(src: &[u8], at: usize) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, b) in out.iter_mut().enumerate() {
        *b = src_byte(src, at + i);
    }
    out
}

/// Four bytes at `at`, zero-padded past the end.
fn src4(src: &[u8], at: usize) -> [u8; 4] {
    src_n::<4>(src, at)
}

fn raw_size(fmt: i32, width: i32, height: i32) -> i64 {
    let w = i64::from(width);
    let h = i64::from(height);
    match fmt {
        AV_PIX_FMT_RGB555LE | AV_PIX_FMT_RGB565LE => w * h * 2,
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 | AV_PIX_FMT_YUV444P => w * h * 3,
        AV_PIX_FMT_YUV420P => {
            w * h + 2 * (i64::from(ceil_rshift(width, 1)) * i64::from(ceil_rshift(height, 1)))
        }
        AV_PIX_FMT_YUV410P => {
            w * h + 2 * (i64::from(ceil_rshift(width, 2)) * i64::from(ceil_rshift(height, 2)))
        }
        _ => 0,
    }
}

fn decode_v1_rgb(f: &mut DxtFrame, src: &[u8], bpp: usize) -> Result<(), i32> {
    let w = f.width as usize;
    let h = f.height as usize;
    if src.len() < raw_size(f.format, f.width, f.height) as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    for row in 0..h {
        let s = row * w * bpp;
        let bytes = src.get(s..s + w * bpp).ok_or(AVERROR_INVALIDDATA)?;
        f.copy(0, row * f.linesize[0], bytes);
    }
    Ok(())
}

fn decode_v1_410(f: &mut DxtFrame, src: &[u8]) -> Result<(), i32> {
    if src.len() < raw_size(AV_PIX_FMT_YUV410P, f.width, f.height) as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    let w = f.width as usize;
    let h = f.height as usize;
    let width = w & !3;
    let height = h & !3;
    let hmargin = w - width;
    let vmargin = h - height;
    let huvborder = ceil_rshift(f.width, 2) as usize - 1;
    let ys = f.linesize[0];
    let us = f.linesize[1];
    let vs = f.linesize[2];
    let mut pos = 0usize;
    let mut row = 0usize;
    while row < height {
        let mut col = 0usize;
        while col < width {
            for r in 0..4 {
                let chunk = src4(src, pos + r * 4);
                f.copy(0, (row + r) * ys + col, &chunk);
            }
            let u = src_byte(src, pos + 16);
            let v = src_byte(src, pos + 17);
            f.w(1, (row / 4) * us + (col >> 2), u.wrapping_add(0x80));
            f.w(2, (row / 4) * vs + (col >> 2), v.wrapping_add(0x80));
            pos += 18;
            col += 4;
        }
        if hmargin != 0 {
            for k in 0..hmargin {
                let y1 = src_byte(src, pos + k);
                let y2 = src_byte(src, pos + hmargin + k);
                let y3 = src_byte(src, pos + 2 * hmargin + k);
                let y4 = src_byte(src, pos + 3 * hmargin + k);
                f.w(0, row * ys + width + k, y1);
                f.w(0, (row + 1) * ys + width + k, y2);
                f.w(0, (row + 2) * ys + width + k, y3);
                f.w(0, (row + 3) * ys + width + k, y4);
            }
            pos += 4 * hmargin;
            let u = src_byte(src, pos);
            let v = src_byte(src, pos + 1);
            f.w(1, (row / 4) * us + huvborder, u.wrapping_add(0x80));
            f.w(2, (row / 4) * vs + huvborder, v.wrapping_add(0x80));
            pos += 2;
        }
        row += 4;
    }
    if vmargin != 0 {
        let mut col = 0usize;
        while col < width {
            let bytes = src4(src, pos);
            f.copy(0, row * ys + col, &bytes);
            if vmargin > 1 {
                let b = src4(src, pos + 4);
                f.copy(0, (row + 1) * ys + col, &b);
            }
            if vmargin > 2 {
                let b = src4(src, pos + 8);
                f.copy(0, (row + 2) * ys + col, &b);
            }
            pos += 4 * vmargin;
            let u = src_byte(src, pos);
            let v = src_byte(src, pos + 1);
            f.w(1, (row / 4) * us + (col >> 2), u.wrapping_add(0x80));
            f.w(2, (row / 4) * vs + (col >> 2), v.wrapping_add(0x80));
            pos += 2;
            col += 4;
        }
        if hmargin != 0 {
            for k in 0..hmargin {
                // Upstream writes `AV_COPY32U(Y1 + w, ...)` with w = k:
                // four overlapping bytes at the start of the row.
                let y1 = src4(src, pos);
                f.copy(0, row * ys + k, &y1);
                if vmargin > 1 {
                    let y2 = src4(src, pos + 4);
                    f.copy(0, (row + 1) * ys + k, &y2);
                }
                if vmargin > 2 {
                    let y3 = src4(src, pos + 8);
                    f.copy(0, (row + 2) * ys + k, &y3);
                }
                pos += 4 * vmargin;
            }
            let u = src_byte(src, pos);
            let v = src_byte(src, pos + 1);
            f.w(1, (row / 4) * us + huvborder, u.wrapping_add(0x80));
            f.w(2, (row / 4) * vs + huvborder, v.wrapping_add(0x80));
        }
    }
    Ok(())
}

fn decode_v1_420(f: &mut DxtFrame, src: &[u8]) -> Result<(), i32> {
    if src.len() < raw_size(AV_PIX_FMT_YUV420P, f.width, f.height) as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    let w = f.width as usize;
    let h = f.height as usize;
    let width = w & !1;
    let height = h & !1;
    let hmargin = w - width;
    let vmargin = h - height;
    let huvborder = ceil_rshift(f.width, 1) as usize - 1;
    let ys = f.linesize[0];
    let us = f.linesize[1];
    let vs = f.linesize[2];
    let mut pos = 0usize;
    let mut row = 0usize;
    while row < height {
        let mut x = 0usize;
        while x < width {
            let b = src_n::<6>(src, pos);
            f.copy(0, row * ys + x, &b[0..2]);
            f.copy(0, (row + 1) * ys + x, &b[2..4]);
            f.w(1, (row / 2) * us + (x >> 1), b[4].wrapping_add(0x80));
            f.w(2, (row / 2) * vs + (x >> 1), b[5].wrapping_add(0x80));
            pos += 6;
            x += 2;
        }
        if hmargin != 0 {
            let b = src4(src, pos);
            f.w(0, row * ys + width + 1, b[0]);
            f.w(0, (row + 1) * ys + width + 1, b[1]);
            f.w(1, (row / 2) * us + huvborder, b[2].wrapping_add(0x80));
            f.w(2, (row / 2) * vs + huvborder, b[3].wrapping_add(0x80));
            pos += 4;
        }
        row += 2;
    }
    if vmargin != 0 {
        let mut x = 0usize;
        while x < width {
            let b = src4(src, pos);
            f.w(0, row * ys + x, b[0]);
            f.w(0, row * ys + x + 1, b[1]);
            // Upstream reads src[0]/src[1] again for U/V here.
            f.w(1, (row / 2) * us + (x >> 1), b[0].wrapping_add(0x80));
            f.w(2, (row / 2) * vs + (x >> 1), b[1].wrapping_add(0x80));
            pos += 4;
            x += 2;
        }
        if hmargin != 0 {
            let b = src_n::<3>(src, pos);
            f.w(0, row * ys + x, b[0]);
            f.w(1, (row / 2) * us + huvborder, b[1].wrapping_add(0x80));
            f.w(2, (row / 2) * vs + huvborder, b[2].wrapping_add(0x80));
        }
    }
    Ok(())
}

fn decode_v1_444(f: &mut DxtFrame, src: &[u8]) -> Result<(), i32> {
    if src.len() < raw_size(AV_PIX_FMT_YUV444P, f.width, f.height) as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    let w = f.width as usize;
    let h = f.height as usize;
    let ys = f.linesize[0];
    let us = f.linesize[1];
    let vs = f.linesize[2];
    let mut pos = 0usize;
    for row in 0..h {
        for x in 0..w {
            let b = src_n::<3>(src, pos);
            f.w(0, row * ys + x, b[0]);
            f.w(1, row * us + x, b[1] ^ 0x80);
            f.w(2, row * vs + x, b[2] ^ 0x80);
            pos += 3;
        }
    }
    Ok(())
}

const DEF_LRU: [u8; 8] = [0x00, 0x20, 0x40, 0x60, 0x80, 0xA0, 0xC0, 0xFF];
const DEF_LRU_555: [u8; 8] = [0x00, 0x08, 0x10, 0x18, 0x1F, 0, 0, 0];
const DEF_LRU_565: [u8; 8] = [0x00, 0x08, 0x10, 0x20, 0x30, 0x3F, 0, 0];

fn decode_sym(gb: &mut LeBitReader, lru: &mut [u8; 8]) -> u8 {
    let c = gb.get_unary(0, 8) as usize;
    let val;
    if c == 0 {
        val = gb.get_bits(8) as u8;
        lru.copy_within(0..7, 1);
    } else {
        val = lru[c - 1];
        lru.copy_within(0..c - 1, 1);
    }
    lru[0] = val;
    val
}

fn decode_sym_565(gb: &mut LeBitReader, lru: &mut [u8; 8], bits: u32) -> u8 {
    let c = gb.get_unary(0, bits) as usize;
    let val;
    if c == 0 {
        val = gb.get_bits(bits) as u8;
        lru.copy_within(0..5, 1);
    } else {
        val = lru[c - 1];
        lru.copy_within(0..c - 1, 1);
    }
    lru[0] = val;
    val
}

fn decode_slice_5x5(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
    is_565: bool,
) -> usize {
    let width = f.width as usize;
    let stride = f.linesize[0];
    let mut y = 0usize;
    while y < left && gb.bits_left() >= 3 * width as i64 {
        for x in 0..width {
            let b = decode_sym_565(gb, &mut lru[0], 5);
            let g = decode_sym_565(gb, &mut lru[1], if is_565 { 6 } else { 5 });
            let r = decode_sym_565(gb, &mut lru[2], 5);
            let base = (line + y) * stride + x * 3;
            f.w(0, base, (r << 3) | (r >> 2));
            f.w(
                0,
                base + 1,
                if is_565 {
                    (g << 2) | (g >> 4)
                } else {
                    (g << 3) | (g >> 2)
                },
            );
            f.w(0, base + 2, (b << 3) | (b >> 2));
        }
        y += 1;
    }
    y
}

fn setup_lru_555(lru: &mut [[u8; 8]; 3]) {
    lru[0] = DEF_LRU_555;
    lru[1] = DEF_LRU_555;
    lru[2] = DEF_LRU_555;
}

fn setup_lru_565(lru: &mut [[u8; 8]; 3]) {
    lru[0] = DEF_LRU_555;
    lru[1] = DEF_LRU_565;
    lru[2] = DEF_LRU_555;
}

fn default_setup_lru(lru: &mut [[u8; 8]; 3]) {
    for l in lru.iter_mut() {
        *l = DEF_LRU;
    }
}

fn decode_slice_rgb(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
) -> usize {
    let width = f.width as usize;
    let stride = f.linesize[0];
    let mut y = 0usize;
    while y < left && gb.bits_left() >= 3 * width as i64 {
        for x in 0..width {
            // C writes the three symbols in order into a BGR24 row.
            let b = decode_sym(gb, &mut lru[0]);
            let g = decode_sym(gb, &mut lru[1]);
            let r = decode_sym(gb, &mut lru[2]);
            let base = (line + y) * stride + x * 3;
            f.w(0, base, b);
            f.w(0, base + 1, g);
            f.w(0, base + 2, r);
        }
        y += 1;
    }
    y
}

fn decode_slice_410(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
) -> usize {
    let width = f.width as usize;
    let h = f.height as usize;
    let ys = f.linesize[0];
    let us = f.linesize[1];
    let vs = f.linesize[2];
    let w = width & !3;
    let hh = h & !3;
    let hmargin = width - w;
    let vmargin = h - hh;
    let huvborder = ceil_rshift(f.width, 2) as usize - 1;
    let mut y = 0usize;
    while y + 3 < left
        && gb.bits_left() >= (18 * w / 4 + hmargin * 4 + usize::from(hmargin != 0) * 2) as i64
    {
        let mut x = 0usize;
        while x < w {
            for j in 0..4 {
                for i in 0..4 {
                    let v = decode_sym(gb, &mut lru[0]);
                    f.w(0, (line + y + j) * ys + x + i, v);
                }
            }
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 4) * us + (x >> 2), u ^ 0x80);
            f.w(2, ((line + y) / 4) * vs + (x >> 2), v ^ 0x80);
            x += 4;
        }
        if hmargin != 0 {
            for j in 0..4 {
                for i in 0..hmargin {
                    let v = decode_sym(gb, &mut lru[0]);
                    f.w(0, (line + y + j) * ys + x + i, v);
                }
            }
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 4) * us + huvborder, u ^ 0x80);
            f.w(2, ((line + y) / 4) * vs + huvborder, v ^ 0x80);
        }
        y += 4;
    }
    if vmargin != 0 && y + vmargin == left {
        let mut x = 0usize;
        while x < width {
            for j in 0..vmargin {
                for i in 0..4 {
                    let v = decode_sym(gb, &mut lru[0]);
                    f.w(0, (line + y + j) * ys + x + i, v);
                }
            }
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 4) * us + (x >> 2), u ^ 0x80);
            f.w(2, ((line + y) / 4) * vs + (x >> 2), v ^ 0x80);
            x += 4;
        }
        if hmargin != 0 {
            for j in 0..vmargin {
                for i in 0..hmargin {
                    let v = decode_sym(gb, &mut lru[0]);
                    f.w(0, (line + y + j) * ys + x + i, v);
                }
            }
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 4) * us + huvborder, u ^ 0x80);
            f.w(2, ((line + y) / 4) * vs + huvborder, v ^ 0x80);
        }
        y += vmargin;
    }
    y
}

fn decode_slice_420(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
) -> usize {
    let width = f.width as usize;
    let h = f.height as usize;
    let ys = f.linesize[0];
    let us = f.linesize[1];
    let vs = f.linesize[2];
    let w = width & !1;
    let hh = h & !1;
    let hmargin = width - w;
    let vmargin = h - hh;
    let huvborder = ceil_rshift(f.width, 1) as usize - 1;
    let mut y = 0usize;
    while y + 1 < left && gb.bits_left() >= (3 * w + hmargin * 4) as i64 {
        let mut x = 0usize;
        while x < w {
            f.w(0, (line + y) * ys + x, decode_sym(gb, &mut lru[0]));
            f.w(0, (line + y) * ys + x + 1, decode_sym(gb, &mut lru[0]));
            f.w(0, (line + y + 1) * ys + x, decode_sym(gb, &mut lru[0]));
            f.w(0, (line + y + 1) * ys + x + 1, decode_sym(gb, &mut lru[0]));
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 2) * us + (x >> 1), u ^ 0x80);
            f.w(2, ((line + y) / 2) * vs + (x >> 1), v ^ 0x80);
            x += 2;
        }
        if hmargin != 0 {
            f.w(0, (line + y) * ys + x, decode_sym(gb, &mut lru[0]));
            f.w(0, (line + y + 1) * ys + x, decode_sym(gb, &mut lru[0]));
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 2) * us + huvborder, u ^ 0x80);
            f.w(2, ((line + y) / 2) * vs + huvborder, v ^ 0x80);
        }
        y += 2;
    }
    if vmargin != 0 {
        let mut x = 0usize;
        while x < width {
            f.w(0, (line + y) * ys + x, decode_sym(gb, &mut lru[0]));
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 2) * us + (x >> 1), u ^ 0x80);
            f.w(2, ((line + y) / 2) * vs + (x >> 1), v ^ 0x80);
            x += 2;
        }
        if hmargin != 0 {
            f.w(0, (line + y) * ys + x, decode_sym(gb, &mut lru[0]));
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, ((line + y) / 2) * us + huvborder, u ^ 0x80);
            f.w(2, ((line + y) / 2) * vs + huvborder, v ^ 0x80);
        }
    }
    y
}

fn decode_slice_444(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
) -> usize {
    let width = f.width as usize;
    let ys = f.linesize[0];
    let us = f.linesize[1];
    let vs = f.linesize[2];
    let mut y = 0usize;
    while y < left && gb.bits_left() >= 3 * width as i64 {
        for x in 0..width {
            f.w(0, (line + y) * ys + x, decode_sym(gb, &mut lru[0]));
            let u = decode_sym(gb, &mut lru[1]);
            let v = decode_sym(gb, &mut lru[2]);
            f.w(1, (line + y) * us + x, u ^ 0x80);
            f.w(2, (line + y) * vs + x, v ^ 0x80);
        }
        y += 1;
    }
    y
}

fn decode_slice_565(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
) -> usize {
    decode_slice_5x5(gb, f, line, left, lru, true)
}

fn decode_slice_555(
    gb: &mut LeBitReader,
    f: &mut DxtFrame,
    line: usize,
    left: usize,
    lru: &mut [[u8; 8]; 3],
) -> usize {
    decode_slice_5x5(gb, f, line, left, lru, false)
}

type SliceFn = fn(&mut LeBitReader, &mut DxtFrame, usize, usize, &mut [[u8; 8]; 3]) -> usize;
type SetupFn = fn(&mut [[u8; 8]; 3]);

fn decode_v2(
    width: i32,
    height: i32,
    src: &[u8],
    slice_fn: SliceFn,
    setup: SetupFn,
    fmt: i32,
    discard_damaged_percentage: i32,
) -> Result<DxtFrame, i32> {
    if src.len() < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut gb = ByteStreamLe::new(src);
    let nslices = gb.get_le16() as usize;
    let off = ((nslices * 4 + 2) + 15) & !15;
    if src.len() < off {
        return Err(AVERROR_INVALIDDATA);
    }
    if nslices == 0 {
        return Err(AVERROR_PATCHWELCOME);
    }

    let mut off_check: u64 = off as u64;
    let mut gb_check = gb.clone();
    for _ in 0..nslices {
        let slice_size = gb_check.get_le32() as u64;
        if slice_size <= 16 + ((height.max(0) as u64 * width.max(0) as u64) / (8 * nslices as u64))
        {
            return Err(AVERROR_INVALIDDATA);
        }
        off_check = off_check.saturating_add(slice_size);
    }
    if off_check - (discard_damaged_percentage.max(0) as u64).saturating_mul(off_check) / 100
        > src.len() as u64
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut f = DxtFrame::new(fmt, width, height)?;
    let mut line = 0usize;
    let mut off = off;
    for _ in 0..nslices {
        let slice_size = gb.get_le32() as usize;
        let mut lru = [[0u8; 8]; 3];
        setup(&mut lru);

        let remaining = src.len().checked_sub(off).ok_or(AVERROR_INVALIDDATA)?;
        if slice_size > remaining {
            return Err(AVERROR_INVALIDDATA);
        }
        if slice_size <= 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        // check_slice_size: a mismatch between the stored inner size and
        // slice_size - 16 is only a warning upstream.
        let start = off + 16;
        let end = off + slice_size;
        let slice = src.get(start..end).ok_or(AVERROR_INVALIDDATA)?;
        let mut gb2 = LeBitReader::new(slice);
        let left = (height as usize).saturating_sub(line);
        line += slice_fn(&mut gb2, &mut f, line, left, &mut lru);
        off += slice_size;
    }
    Ok(f)
}

/// Little-endian byte reader for the v2 slice table.
#[derive(Clone)]
struct ByteStreamLe<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteStreamLe<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }
    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }
}

/// Dxtory decoder.
pub struct DxtoryDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    discard_damaged_percentage: i32,
}

impl std::fmt::Debug for DxtoryDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DxtoryDecoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Default for DxtoryDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            discard_damaged_percentage: 0,
        }
    }
}

impl DxtoryDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVCodecContext.discard_damaged_percentage` (default 0).
    pub fn set_discard_damaged_percentage(&mut self, p: i32) {
        self.discard_damaged_percentage = p;
    }

    fn decode_packet(&self, data: &[u8]) -> Result<DxtFrame, i32> {
        if data.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let type_ = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let vflipped = type_ & 0x20 != 0;
        let src = &data[16..];
        let (w, h) = (self.width, self.height);

        let mut f = match type_ {
            0x0100_0021 | 0x0100_0001 => {
                let mut f = DxtFrame::new(AV_PIX_FMT_BGR24, w, h)?;
                decode_v1_rgb(&mut f, src, 3)?;
                f
            }
            0x0100_0029 | 0x0100_0009 => decode_v2(
                w,
                h,
                src,
                decode_slice_rgb,
                default_setup_lru,
                AV_PIX_FMT_BGR24,
                self.discard_damaged_percentage,
            )?,
            0x0200_0021 | 0x0200_0001 => {
                let mut f = DxtFrame::new(AV_PIX_FMT_YUV420P, w, h)?;
                decode_v1_420(&mut f, src)?;
                f
            }
            0x0200_0029 | 0x0200_0009 => decode_v2(
                w,
                h,
                src,
                decode_slice_420,
                default_setup_lru,
                AV_PIX_FMT_YUV420P,
                self.discard_damaged_percentage,
            )?,
            0x0300_0021 | 0x0300_0001 => {
                let mut f = DxtFrame::new(AV_PIX_FMT_YUV410P, w, h)?;
                decode_v1_410(&mut f, src)?;
                f
            }
            0x0300_0029 | 0x0300_0009 => decode_v2(
                w,
                h,
                src,
                decode_slice_410,
                default_setup_lru,
                AV_PIX_FMT_YUV410P,
                self.discard_damaged_percentage,
            )?,
            0x0400_0021 | 0x0400_0001 => {
                let mut f = DxtFrame::new(AV_PIX_FMT_YUV444P, w, h)?;
                decode_v1_444(&mut f, src)?;
                f
            }
            0x0400_0029 | 0x0400_0009 => decode_v2(
                w,
                h,
                src,
                decode_slice_444,
                default_setup_lru,
                AV_PIX_FMT_YUV444P,
                self.discard_damaged_percentage,
            )?,
            0x1700_0021 | 0x1700_0001 => {
                let mut f = DxtFrame::new(AV_PIX_FMT_RGB565LE, w, h)?;
                decode_v1_rgb(&mut f, src, 2)?;
                f
            }
            0x1700_0029 | 0x1700_0009 => decode_v2(
                w,
                h,
                src,
                decode_slice_565,
                setup_lru_565,
                AV_PIX_FMT_RGB24,
                self.discard_damaged_percentage,
            )?,
            0x1800_0021 | 0x1900_0021 | 0x1800_0001 | 0x1900_0001 => {
                let mut f = DxtFrame::new(AV_PIX_FMT_RGB555LE, w, h)?;
                decode_v1_rgb(&mut f, src, 2)?;
                f
            }
            0x1800_0029 | 0x1900_0029 | 0x1800_0009 | 0x1900_0009 => decode_v2(
                w,
                h,
                src,
                decode_slice_555,
                setup_lru_555,
                AV_PIX_FMT_RGB24,
                self.discard_damaged_percentage,
            )?,
            _ => return Err(AVERROR_PATCHWELCOME),
        };
        if vflipped {
            f.vflip();
        }
        Ok(f)
    }
}

impl Decoder for DxtoryDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Bounded like upstream's av_malloc failure: at most 64 Mi pixels.
        if i64::from(par.width) * i64::from(par.height) > (1 << 26) {
            return Err(AVERROR_ENOMEM);
        }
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
                let f = self.decode_packet(pkt.data())?;
                self.queue.push_back(f.into_frame());
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DXTORY
    }

    fn name(&self) -> &'static str {
        "dxtory"
    }
}
