//! QuickTime Animation (RLE) codec — literal ports of
//! `libavcodec/qtrle.c` (decoder, modes 1/2/4/8/16/24/32 bpp) and
//! `libavcodec/qtrleenc.c` (encoder, GRAY8/RGB555BE/RGB24/ARGB).
//!
//! The decoder keeps upstream's persistent reference frame: unchanged
//! (duplicate) packets re-emit the previous picture, and each decoded
//! packet writes into a copy-on-write view of it, exactly like
//! `ff_reget_buffer`. Palette data comes from `AV_PKT_DATA_PALETTE`
//! packet side data when present (upstream `ff_copy_palette`).
//!
//! Host-endianness note: upstream stores pixels with native-endian
//! stores (`AV_WN*`, `get_ne*`). This port models a little-endian host,
//! which is the oracle platform (x86-64).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QTRLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_ARGB, AV_PIX_FMT_GRAY8, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555LE,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AV_PIX_FMT_RGB555BE` (adjacent to the exported RGB555LE in the enum).
const AV_PIX_FMT_RGB555BE: i32 = 38;

/// `AV_PKT_DATA_PALETTE` (first entry of `enum AVPacketSideDataType`).
const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;
/// `discard_damaged_percentage` AVOption default.
const DISCARD_DAMAGED_PERCENTAGE: i64 = 95;

/// `GetByteContext` subset with upstream clamping semantics.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    fn peek_byte(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }

    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }

    fn get_be16(&mut self) -> u16 {
        ((self.get_byte() as u16) << 8) | self.get_byte() as u16
    }

    fn get_be32(&mut self) -> u32 {
        ((self.get_be16() as u32) << 16) | self.get_be16() as u32
    }

    /// Native-endian 16-bit read; modelled as little-endian (oracle host).
    fn get_ne16(&mut self) -> u16 {
        u16::from_le_bytes([self.get_byte(), self.get_byte()])
    }

    /// Native-endian 32-bit read; modelled as little-endian (oracle host).
    fn get_ne32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    /// Native-endian 64-bit read; modelled as little-endian (oracle host).
    fn get_ne64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        for x in &mut b {
            *x = self.get_byte();
        }
        u64::from_le_bytes(b)
    }

    /// `bytestream2_get_buffer` into a plane at `offset`.
    fn get_buffer_into(&mut self, dst: &mut [u8], offset: i64, len: i64) {
        let n = self.bytes_left().min(len.max(0) as usize);
        if offset < 0 {
            self.skip(n);
            return;
        }
        let off = offset as usize;
        for k in 0..n {
            if let Some(d) = dst.get_mut(off + k) {
                *d = self.buf[self.pos + k];
            }
        }
        self.pos += n;
    }
}

#[inline]
fn check_ptr(pixel_ptr: i64, n: i64, pixel_limit: i64) -> bool {
    pixel_ptr + n <= pixel_limit && pixel_ptr + n >= 0
}

#[inline]
fn put(plane: &mut [u8], idx: i64, v: u8) {
    if idx >= 0 {
        if let Some(p) = plane.get_mut(idx as usize) {
            *p = v;
        }
    }
}

#[inline]
fn put_ne16(plane: &mut [u8], idx: i64, v: u16) {
    let b = v.to_le_bytes();
    put(plane, idx, b[0]);
    put(plane, idx + 1, b[1]);
}

#[inline]
fn put_ne32(plane: &mut [u8], idx: i64, v: u32) {
    let b = v.to_le_bytes();
    for (k, &x) in b.iter().enumerate() {
        put(plane, idx + k as i64, x);
    }
}

#[inline]
fn put_ne64(plane: &mut [u8], idx: i64, v: u64) {
    let b = v.to_le_bytes();
    for (k, &x) in b.iter().enumerate() {
        put(plane, idx + k as i64, x);
    }
}

/// `FFALIGN(x, 32)` stride used when allocating frame buffers.
#[inline]
fn stride(bytes: usize) -> usize {
    (bytes + 31) & !31
}

/// QuickTime Animation decoder.
#[derive(Debug)]
pub struct QtrleDecoder {
    width: i32,
    height: i32,
    bpc: i32,
    pal: [u8; AVPALETTE_SIZE],
    frame: Option<AVFrame>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for QtrleDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            bpc: 0,
            pal: [0; AVPALETTE_SIZE],
            frame: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl QtrleDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `qtrle_decode_init`: map bits_per_coded_sample to a pixel format.
    fn pix_fmt_for(bpc: i32) -> Option<i32> {
        match bpc {
            1 | 2 | 4 | 8 | 33 | 34 | 36 | 40 => Some(AV_PIX_FMT_PAL8),
            16 => Some(AV_PIX_FMT_RGB555LE),
            24 => Some(AV_PIX_FMT_RGB24),
            32 => Some(AV_PIX_FMT_ARGB),
            _ => None,
        }
    }

    fn alloc_frame(&self) -> AVFrame {
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        let mut f = AVFrame::new();
        f.width = self.width;
        f.height = self.height;
        match Self::pix_fmt_for(self.bpc) {
            Some(AV_PIX_FMT_PAL8) => {
                f.format = AV_PIX_FMT_PAL8;
                let ls = stride(w);
                f.linesize[0] = ls as i32;
                f.buf[0] = Some(AVBuffer::new(ls * h));
                f.buf[1] = Some(AVBuffer::from_bytes(&self.pal));
            }
            Some(fmt) if fmt == AV_PIX_FMT_RGB555LE => {
                f.format = fmt;
                let ls = stride(w * 2);
                f.linesize[0] = ls as i32;
                f.buf[0] = Some(AVBuffer::new(ls * h));
            }
            Some(fmt) if fmt == AV_PIX_FMT_RGB24 => {
                f.format = fmt;
                let ls = stride(w * 3);
                f.linesize[0] = ls as i32;
                f.buf[0] = Some(AVBuffer::new(ls * h));
            }
            Some(fmt) => {
                f.format = fmt;
                let ls = stride(w * 4);
                f.linesize[0] = ls as i32;
                f.buf[0] = Some(AVBuffer::new(ls * h));
            }
            None => {}
        }
        f
    }

    fn copy_palette(&mut self, pkt: &AVPacket) {
        if let Some((_, data)) = pkt.side_data.iter().find(|(t, _)| *t == AV_PKT_DATA_PALETTE) {
            if data.len() == AVPALETTE_SIZE {
                self.pal.copy_from_slice(data);
            }
        }
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        let mut g = ByteReader::new(data);
        let mut duplicate = false;
        let mut start_line: i32 = 0;
        let mut height: i32 = self.height;

        if data.len() < 8 {
            duplicate = true;
        } else {
            let size = (g.get_be32() & 0x3FFF_FFFF) as i64;
            if size - data.len() as i64 > size * DISCARD_DAMAGED_PERCENTAGE / 100 {
                return Err(AVERROR_INVALIDDATA);
            }
            let header = g.get_be16();
            if header & 0x0008 != 0 {
                if data.len() < 14 {
                    duplicate = true;
                } else {
                    start_line = g.get_be16() as i32;
                    g.skip(2);
                    height = g.get_be16() as i32;
                    g.skip(2);
                    if height > self.height - start_line {
                        duplicate = true;
                    }
                }
            }
        }

        if duplicate {
            let mut f = self.frame.clone().ok_or(AVERROR_INVALIDDATA)?;
            f.pts = pkt.pts;
            f.pkt_dts = pkt.dts;
            return Ok(f);
        }

        let mut frame = match self.frame.take() {
            Some(f) => f,
            None => self.alloc_frame(),
        };
        let linesize = frame.linesize[0].max(0) as i64;
        let row_ptr = linesize * start_line as i64;
        let pixel_limit = linesize * self.height as i64;

        match self.bpc {
            1 | 33 => {
                let plane = frame.plane_mut(0);
                Self::decode_1bpp(&mut g, plane, row_ptr, height, linesize, pixel_limit);
            }
            2 | 34 => {
                let plane = frame.plane_mut(0);
                Self::decode_2n4bpp(&mut g, plane, row_ptr, height, 2, linesize, pixel_limit);
            }
            4 | 36 => {
                let plane = frame.plane_mut(0);
                Self::decode_2n4bpp(&mut g, plane, row_ptr, height, 4, linesize, pixel_limit);
            }
            8 | 40 => {
                let plane = frame.plane_mut(0);
                Self::decode_8bpp(&mut g, plane, row_ptr, height, linesize, pixel_limit);
            }
            16 => {
                let plane = frame.plane_mut(0);
                Self::decode_16bpp(&mut g, plane, row_ptr, height, linesize, pixel_limit);
            }
            24 => {
                let plane = frame.plane_mut(0);
                Self::decode_24bpp(&mut g, plane, row_ptr, height, linesize, pixel_limit);
            }
            32 => {
                let plane = frame.plane_mut(0);
                Self::decode_32bpp(&mut g, plane, row_ptr, height, linesize, pixel_limit);
            }
            _ => {}
        }

        if Self::pix_fmt_for(self.bpc) == Some(AV_PIX_FMT_PAL8) {
            self.copy_palette(pkt);
            frame.buf[1] = Some(AVBuffer::from_bytes(&self.pal));
        }
        frame.pts = pkt.pts;
        frame.pkt_dts = pkt.dts;
        self.frame = Some(frame.clone());
        Ok(frame)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_1bpp(
        g: &mut ByteReader,
        plane: &mut [u8],
        mut row_ptr: i64,
        mut lines_to_change: i32,
        row_inc: i64,
        pixel_limit: i64,
    ) {
        row_ptr -= row_inc;
        let mut pixel_ptr = row_ptr;
        lines_to_change += 1;
        while lines_to_change != 0 {
            let skip = g.get_byte() as i32;
            let rle_code = g.get_byte() as i8 as i32;
            if rle_code == 0 {
                break;
            }
            if skip & 0x80 != 0 {
                lines_to_change -= 1;
                row_ptr += row_inc;
                pixel_ptr = row_ptr + 2 * 8 * i64::from(skip & 0x7f);
            } else {
                pixel_ptr += 2 * 8 * i64::from(skip);
            }
            if !check_ptr(pixel_ptr, 0, pixel_limit) {
                return;
            }
            if rle_code == -1 {
                continue;
            }
            if rle_code < 0 {
                let mut rle = -rle_code;
                let pi0 = g.get_byte();
                let pi1 = g.get_byte();
                if !check_ptr(pixel_ptr, i64::from(rle) * 2 * 8, pixel_limit) {
                    return;
                }
                while rle > 0 {
                    for k in 0..8 {
                        put(plane, pixel_ptr, (pi0 >> (7 - k)) & 0x01);
                        pixel_ptr += 1;
                    }
                    for k in 0..8 {
                        put(plane, pixel_ptr, (pi1 >> (7 - k)) & 0x01);
                        pixel_ptr += 1;
                    }
                    rle -= 1;
                }
            } else {
                let mut rle = rle_code * 2;
                if !check_ptr(pixel_ptr, i64::from(rle) * 8, pixel_limit) {
                    return;
                }
                while rle > 0 {
                    let x = g.get_byte();
                    for k in 0..8 {
                        put(plane, pixel_ptr, (x >> (7 - k)) & 0x01);
                        pixel_ptr += 1;
                    }
                    rle -= 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_2n4bpp(
        g: &mut ByteReader,
        plane: &mut [u8],
        mut row_ptr: i64,
        mut lines_to_change: i32,
        bpp: u32,
        row_inc: i64,
        pixel_limit: i64,
    ) {
        let num_pixels: usize = if bpp == 4 { 8 } else { 16 };
        while lines_to_change > 0 {
            lines_to_change -= 1;
            let mut pixel_ptr = row_ptr + num_pixels as i64 * (i64::from(g.get_byte()) - 1);
            if !check_ptr(pixel_ptr, 0, pixel_limit) {
                return;
            }
            loop {
                let rle = g.get_byte() as i8 as i32;
                if rle == -1 {
                    break;
                }
                if g.bytes_left() < 1 {
                    return;
                }
                if rle == 0 {
                    pixel_ptr += num_pixels as i64 * (i64::from(g.get_byte()) - 1);
                    if !check_ptr(pixel_ptr, 0, pixel_limit) {
                        return;
                    }
                } else if rle < 0 {
                    let mut rle = -rle;
                    let mut pi = [0u8; 16];
                    for i in (0..num_pixels).rev() {
                        pi[num_pixels - 1 - i] =
                            (g.peek_byte() >> ((i as u32 * bpp) & 0x07)) & ((1 << bpp) - 1) as u8;
                        if i & ((num_pixels >> 2) - 1) == 0 {
                            g.skip(1);
                        }
                    }
                    if !check_ptr(pixel_ptr, rle as i64 * num_pixels as i64, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        for k in 0..num_pixels {
                            put(plane, pixel_ptr, pi[k]);
                            pixel_ptr += 1;
                        }
                        rle -= 1;
                    }
                } else {
                    let mut rle = rle * 4;
                    if !check_ptr(pixel_ptr, rle as i64 * (num_pixels >> 2) as i64, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        let x = g.get_byte();
                        if bpp == 4 {
                            put(plane, pixel_ptr, (x >> 4) & 0x0f);
                            pixel_ptr += 1;
                            put(plane, pixel_ptr, x & 0x0f);
                            pixel_ptr += 1;
                        } else {
                            for sh in [6, 4, 2, 0] {
                                put(plane, pixel_ptr, (x >> sh) & 0x03);
                                pixel_ptr += 1;
                            }
                        }
                        rle -= 1;
                    }
                }
            }
            row_ptr += row_inc;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_8bpp(
        g: &mut ByteReader,
        plane: &mut [u8],
        mut row_ptr: i64,
        mut lines_to_change: i32,
        row_inc: i64,
        pixel_limit: i64,
    ) {
        while lines_to_change > 0 {
            lines_to_change -= 1;
            let mut pixel_ptr = row_ptr + 4 * (i64::from(g.get_byte()) - 1);
            if !check_ptr(pixel_ptr, 0, pixel_limit) {
                return;
            }
            loop {
                let rle = g.get_byte() as i8 as i32;
                if rle == -1 {
                    break;
                }
                if g.bytes_left() < 1 {
                    return;
                }
                if rle == 0 {
                    pixel_ptr += 4 * (i64::from(g.get_byte()) - 1);
                    if !check_ptr(pixel_ptr, 0, pixel_limit) {
                        return;
                    }
                } else if rle < 0 {
                    let mut rle = -rle;
                    let pi = [g.get_byte(), g.get_byte(), g.get_byte(), g.get_byte()];
                    if !check_ptr(pixel_ptr, rle as i64 * 4, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        for &p in &pi {
                            put(plane, pixel_ptr, p);
                            pixel_ptr += 1;
                        }
                        rle -= 1;
                    }
                } else {
                    let rle = rle * 4;
                    if !check_ptr(pixel_ptr, rle as i64, pixel_limit) {
                        return;
                    }
                    g.get_buffer_into(plane, pixel_ptr, rle as i64);
                    pixel_ptr += rle as i64;
                }
            }
            row_ptr += row_inc;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_16bpp(
        g: &mut ByteReader,
        plane: &mut [u8],
        mut row_ptr: i64,
        mut lines_to_change: i32,
        row_inc: i64,
        pixel_limit: i64,
    ) {
        while lines_to_change > 0 {
            lines_to_change -= 1;
            let mut pixel_ptr = row_ptr + (i64::from(g.get_byte()) - 1) * 2;
            if !check_ptr(pixel_ptr, 0, pixel_limit) {
                return;
            }
            loop {
                let rle = g.get_byte() as i8 as i32;
                if rle == -1 {
                    break;
                }
                if g.bytes_left() < 1 {
                    return;
                }
                if rle == 0 {
                    pixel_ptr += (i64::from(g.get_byte()) - 1) * 2;
                    if !check_ptr(pixel_ptr, 0, pixel_limit) {
                        return;
                    }
                } else if rle < 0 {
                    let mut rle = -rle;
                    let rgb16 = g.get_be16();
                    if !check_ptr(pixel_ptr, rle as i64 * 2, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        put_ne16(plane, pixel_ptr, rgb16);
                        pixel_ptr += 2;
                        rle -= 1;
                    }
                } else {
                    let mut rle = rle;
                    if !check_ptr(pixel_ptr, rle as i64 * 2, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        let rgb16 = g.get_be16();
                        put_ne16(plane, pixel_ptr, rgb16);
                        pixel_ptr += 2;
                        rle -= 1;
                    }
                }
            }
            row_ptr += row_inc;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_24bpp(
        g: &mut ByteReader,
        plane: &mut [u8],
        mut row_ptr: i64,
        mut lines_to_change: i32,
        row_inc: i64,
        pixel_limit: i64,
    ) {
        while lines_to_change > 0 {
            lines_to_change -= 1;
            let mut pixel_ptr = row_ptr + (i64::from(g.get_byte()) - 1) * 3;
            if !check_ptr(pixel_ptr, 0, pixel_limit) {
                return;
            }
            loop {
                let rle = g.get_byte() as i8 as i32;
                if rle == -1 {
                    break;
                }
                if g.bytes_left() < 1 {
                    return;
                }
                if rle == 0 {
                    pixel_ptr += (i64::from(g.get_byte()) - 1) * 3;
                    if !check_ptr(pixel_ptr, 0, pixel_limit) {
                        return;
                    }
                } else if rle < 0 {
                    let mut rle = -rle;
                    let rg = g.get_ne16();
                    let b = g.get_byte();
                    if !check_ptr(pixel_ptr, rle as i64 * 3, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        put_ne16(plane, pixel_ptr, rg);
                        put(plane, pixel_ptr + 2, b);
                        pixel_ptr += 3;
                        rle -= 1;
                    }
                } else {
                    let mut rle_half = rle / 2;
                    if !check_ptr(pixel_ptr, rle as i64 * 3, pixel_limit) {
                        return;
                    }
                    while rle_half > 0 {
                        let v32 = g.get_ne32();
                        put_ne32(plane, pixel_ptr, v32);
                        let v16 = g.get_ne16();
                        put_ne16(plane, pixel_ptr + 4, v16);
                        pixel_ptr += 6;
                        rle_half -= 1;
                    }
                    if rle % 2 != 0 {
                        let v16 = g.get_ne16();
                        put_ne16(plane, pixel_ptr, v16);
                        put(plane, pixel_ptr + 2, g.get_byte());
                        pixel_ptr += 3;
                    }
                }
            }
            row_ptr += row_inc;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_32bpp(
        g: &mut ByteReader,
        plane: &mut [u8],
        mut row_ptr: i64,
        mut lines_to_change: i32,
        row_inc: i64,
        pixel_limit: i64,
    ) {
        while lines_to_change > 0 {
            lines_to_change -= 1;
            let mut pixel_ptr = row_ptr + (i64::from(g.get_byte()) - 1) * 4;
            if !check_ptr(pixel_ptr, 0, pixel_limit) {
                return;
            }
            loop {
                let rle = g.get_byte() as i8 as i32;
                if rle == -1 {
                    break;
                }
                if g.bytes_left() < 1 {
                    return;
                }
                if rle == 0 {
                    pixel_ptr += (i64::from(g.get_byte()) - 1) * 4;
                    if !check_ptr(pixel_ptr, 0, pixel_limit) {
                        return;
                    }
                } else if rle < 0 {
                    let mut rle = -rle;
                    let argb = g.get_ne32();
                    if !check_ptr(pixel_ptr, rle as i64 * 4, pixel_limit) {
                        return;
                    }
                    while rle > 0 {
                        put_ne32(plane, pixel_ptr, argb);
                        pixel_ptr += 4;
                        rle -= 1;
                    }
                } else {
                    let mut rle_half = rle / 2;
                    if !check_ptr(pixel_ptr, rle as i64 * 4, pixel_limit) {
                        return;
                    }
                    while rle_half > 0 {
                        let v = g.get_ne64();
                        put_ne64(plane, pixel_ptr, v);
                        pixel_ptr += 8;
                        rle_half -= 1;
                    }
                    if rle % 2 != 0 {
                        let v = g.get_ne32();
                        put_ne32(plane, pixel_ptr, v);
                        pixel_ptr += 4;
                    }
                }
            }
            row_ptr += row_inc;
        }
    }
}

impl Decoder for QtrleDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if Self::pix_fmt_for(par.bits_per_coded_sample).is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.bpc = par.bits_per_coded_sample;
        self.frame = None;
        self.pal = [0; AVPALETTE_SIZE];
        self.queue.clear();
        self.flushed = false;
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
                let frame = self.decode_frame(pkt)?;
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
        self.frame = None;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_QTRLE
    }

    fn name(&self) -> &'static str {
        "qtrle"
    }
}

// ---------------------------------------------------------------------------
// Encoder - port of libavcodec/qtrleenc.c
// ---------------------------------------------------------------------------

const MAX_RLE_BULK: usize = 127;
const MAX_RLE_REPEAT: u32 = 128;
const MAX_RLE_SKIP: u32 = 254;

/// QuickTime Animation encoder (I/P frames with skip/repeat/bulk RLE).
#[derive(Debug)]
pub struct QtrleEncoder {
    pixel_size: usize,
    logical_width: usize,
    width: usize,
    height: usize,
    format: i32,
    previous_frame: Option<AVFrame>,
    key_frame: bool,
    frame_num: u64,
    gop_size: i32,
    rlecode_table: Vec<i8>,
    length_table: Vec<i32>,
    skip_table: Vec<u8>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for QtrleEncoder {
    fn default() -> Self {
        Self {
            pixel_size: 0,
            logical_width: 0,
            width: 0,
            height: 0,
            format: -1,
            previous_frame: None,
            key_frame: true,
            frame_num: 0,
            gop_size: 12,
            rlecode_table: Vec::new(),
            length_table: Vec::new(),
            skip_table: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl QtrleEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `gop_size` AVOption (default 12, as upstream).
    pub fn set_gop_size(&mut self, gop_size: i32) {
        self.gop_size = gop_size;
    }

    fn row(frame: &AVFrame, line: usize) -> &[u8] {
        let ls = frame.linesize[0].max(0) as usize;
        frame.plane(0).get(line * ls..).unwrap_or(&[])
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_line(&mut self, p: &AVFrame, line: usize, out: &mut Vec<u8>) {
        let width = self.logical_width;
        let ps = self.pixel_size;
        let this_row = Self::row(p, line);
        let prev_row = match &self.previous_frame {
            Some(f) if !self.key_frame => Self::row(f, line),
            _ => this_row,
        };
        let byte_at = |row: &[u8], i: usize| -> u8 { row.get(i).copied().unwrap_or(0) };
        let px_eq = |row: &[u8], i: usize, other: &[u8], j: usize| -> bool {
            (0..ps).all(|k| byte_at(row, i * ps + k) == byte_at(other, j * ps + k))
        };

        self.length_table[width] = 0;
        let mut skipcount: u32 = 0;
        let mut repeatcount: u32 = 0;
        let mut lowest_bulk_cost = i32::MAX / 2;
        let mut lowest_bulk_cost_index = width;
        let mut sec_lowest_bulk_cost = i32::MAX / 2;
        let mut sec_lowest_bulk_cost_index = width;
        let mut base_bulk_cost = 1 + ps as i32;

        for i in (0..width).rev() {
            if width.min(i + MAX_RLE_BULK) < lowest_bulk_cost_index {
                lowest_bulk_cost = sec_lowest_bulk_cost;
                lowest_bulk_cost_index = sec_lowest_bulk_cost_index;
                sec_lowest_bulk_cost = i32::MAX / 2;
                sec_lowest_bulk_cost_index = width;
            }

            if i == 0 {
                base_bulk_cost += 1;
                lowest_bulk_cost += 1;
                sec_lowest_bulk_cost += 1;
            }

            let prev_bulk_cost = self.length_table[i + 1] + base_bulk_cost;
            if prev_bulk_cost <= sec_lowest_bulk_cost {
                if prev_bulk_cost <= lowest_bulk_cost {
                    sec_lowest_bulk_cost = i32::MAX / 2;
                    lowest_bulk_cost = prev_bulk_cost;
                    lowest_bulk_cost_index = i + 1;
                } else {
                    sec_lowest_bulk_cost = prev_bulk_cost;
                    sec_lowest_bulk_cost_index = i + 1;
                }
            }

            if !self.key_frame && px_eq(this_row, i, prev_row, i) {
                skipcount = (skipcount + 1).min(MAX_RLE_SKIP);
            } else {
                skipcount = 0;
            }

            let mut total_skip_cost = self.length_table[i + skipcount as usize] + 2;
            self.skip_table[i] = skipcount as u8;

            if i < width - 1 && px_eq(this_row, i, this_row, i + 1) {
                repeatcount = (repeatcount + 1).min(MAX_RLE_REPEAT);
            } else {
                repeatcount = 1;
            }

            let mut total_repeat_cost =
                self.length_table[i + repeatcount as usize] + 1 + ps as i32;

            if i == 0 {
                total_skip_cost -= 1;
                total_repeat_cost += 1;
            }

            if repeatcount > 1 && (skipcount == 0 || total_repeat_cost < total_skip_cost) {
                self.length_table[i] = total_repeat_cost;
                self.rlecode_table[i] = (-(repeatcount as i32)) as i8;
            } else if skipcount > 0 {
                self.length_table[i] = total_skip_cost;
                self.rlecode_table[i] = 0;
            } else {
                self.length_table[i] = lowest_bulk_cost;
                self.rlecode_table[i] = (lowest_bulk_cost_index - i) as i8;
            }

            lowest_bulk_cost += ps as i32;
            sec_lowest_bulk_cost += ps as i32;
        }

        // Emit the chosen sequence.
        let mut i = 0usize;
        if self.rlecode_table[0] == 0 {
            out.push(self.skip_table[0].wrapping_add(1));
            i += self.skip_table[0] as usize;
        } else {
            out.push(1);
        }

        while i < width {
            let rlecode = self.rlecode_table[i];
            out.push(rlecode as u8);
            if rlecode == 0 {
                out.push(self.skip_table[i].wrapping_add(1));
                i += self.skip_table[i] as usize;
            } else if rlecode > 0 {
                let n = rlecode as usize;
                if self.format == AV_PIX_FMT_GRAY8 {
                    for j in 0..n {
                        for k in 0..ps {
                            out.push(byte_at(this_row, i * ps + j * ps + k) ^ 0xff);
                        }
                    }
                } else {
                    for j in 0..n * ps {
                        out.push(byte_at(this_row, i * ps + j));
                    }
                }
                i += n;
            } else {
                if self.format == AV_PIX_FMT_GRAY8 {
                    for k in 0..ps {
                        out.push(byte_at(this_row, i * ps + k) ^ 0xff);
                    }
                } else {
                    for k in 0..ps {
                        out.push(byte_at(this_row, i * ps + k));
                    }
                }
                i += (-(rlecode as i32)) as usize;
            }
        }
        out.push(0xff); // end RLE line
    }

    fn encode_frame(&mut self, p: &AVFrame) -> Vec<u8> {
        let mut start_line = 0usize;
        let mut end_line = self.height;

        if !self.key_frame {
            let line_size = self.logical_width * self.pixel_size;
            while start_line < self.height {
                let a = Self::row(p, start_line);
                let b = Self::row(self.previous_frame.as_ref().unwrap(), start_line);
                if a.get(..line_size) != b.get(..line_size) {
                    break;
                }
                start_line += 1;
            }
            end_line = self.height;
            while end_line > start_line {
                let a = Self::row(p, end_line - 1);
                let b = Self::row(self.previous_frame.as_ref().unwrap(), end_line - 1);
                if a.get(..line_size) != b.get(..line_size) {
                    break;
                }
                end_line -= 1;
            }
        }

        let mut out = Vec::new();
        out.extend_from_slice(&0u32.to_be_bytes()); // CHUNK SIZE, patched later
        if (start_line == 0 && end_line == self.height) || start_line == self.height {
            out.extend_from_slice(&0u16.to_be_bytes()); // header
        } else {
            out.extend_from_slice(&8u16.to_be_bytes()); // header
            out.extend_from_slice(&(start_line as u16).to_be_bytes());
            out.extend_from_slice(&0u16.to_be_bytes());
            out.extend_from_slice(&((end_line - start_line) as u16).to_be_bytes());
            out.extend_from_slice(&0u16.to_be_bytes());
        }
        for i in start_line..end_line {
            self.encode_line(p, i, &mut out);
        }
        out.push(0); // zero skip code = frame finished
        let size = out.len() as u32;
        out[0..4].copy_from_slice(&size.to_be_bytes());
        out
    }
}

impl Encoder for QtrleEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        self.format = par.format;
        self.logical_width = self.width;
        match par.format {
            AV_PIX_FMT_GRAY8 => {
                if self.width % 4 != 0 {
                    return Err(-22); // width must be a multiple of 4
                }
                self.logical_width = self.width / 4;
                self.pixel_size = 4;
            }
            AV_PIX_FMT_RGB555BE => self.pixel_size = 2,
            AV_PIX_FMT_RGB24 => self.pixel_size = 3,
            AV_PIX_FMT_ARGB => self.pixel_size = 4,
            _ => return Err(AVERROR_INVALIDDATA),
        }
        self.rlecode_table = vec![0; self.logical_width];
        self.skip_table = vec![0; self.logical_width];
        self.length_table = vec![0; self.logical_width + 1];
        self.previous_frame = None;
        self.key_frame = true;
        self.frame_num = 0;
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
            Some(p) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.key_frame = self.gop_size == 0
                    || self.previous_frame.is_none()
                    || (self.frame_num % self.gop_size as u64) == 0;
                let data = self.encode_frame(p);
                self.previous_frame = Some(p.clone());
                self.frame_num += 1;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = p.pts;
                pkt.dts = p.pts;
                pkt.duration = p.pkt_duration;
                pkt.time_base = p.time_base;
                if self.key_frame {
                    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                }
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
        AV_CODEC_ID_QTRLE
    }

    fn name(&self) -> &'static str {
        "qtrle"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptr_checks() {
        assert!(check_ptr(0, 0, 100));
        assert!(check_ptr(100, 0, 100));
        assert!(!check_ptr(101, 0, 100));
        assert!(!check_ptr(-1, 0, 100));
        assert!(check_ptr(90, 10, 100));
        assert!(!check_ptr(91, 10, 100));
    }

    #[test]
    fn stride_align() {
        assert_eq!(stride(1), 32);
        assert_eq!(stride(32), 32);
        assert_eq!(stride(33), 64);
    }

    #[test]
    fn reader_clamps() {
        let mut g = ByteReader::new(&[0x12, 0x34]);
        assert_eq!(g.get_be16(), 0x1234);
        assert_eq!(g.get_byte(), 0);
        assert_eq!(g.get_be32(), 0);
        assert_eq!(g.bytes_left(), 0);
    }
}
