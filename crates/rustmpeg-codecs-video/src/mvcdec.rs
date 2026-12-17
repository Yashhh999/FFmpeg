//! Silicon Graphics Motion Video Compressor 1 & 2 decoder - port of
//! `libavcodec/mvcdec.c` (release/9.1).
//!
//! MVC1 emits RGB555 (native-endian u16, mask 0x7FFF); MVC2 emits RGB32
//! (BGRA on little-endian hosts).  A `BottomUp` extradata trailer flips the
//! MVC2 output vertically (MVC1 ignores it, as upstream does).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MVC1, AV_CODEC_ID_MVC2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGRA, AV_PIX_FMT_RGB555};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// Bounds-checked big-endian byte reader; reads past the end yield 0
/// (upstream reads the zeroed packet padding there).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_be16(&mut self) -> u16 {
        u16::from_be_bytes([self.get_u8(), self.get_u8()])
    }
    fn get_le16(&mut self) -> u16 {
        u16::from_le_bytes([self.get_u8(), self.get_u8()])
    }
}

#[derive(Debug, Default)]
pub struct MvcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    vflip: bool,
    codec_id: i32,
}

impl MvcDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            ..Self::default()
        }
    }

    /// Write one 4x4 block of 32-bit pixels.
    fn put_block32(
        plane: &mut [u8],
        stride: usize,
        x: usize,
        row0: i32,
        row_step: i32,
        pixel: impl Fn(usize, usize) -> u32,
    ) {
        for j in 0..4 {
            let row = row0 + row_step * j as i32;
            if row < 0 {
                continue;
            }
            let base = row as usize * stride + x * 4;
            for i in 0..4 {
                let v = pixel(j, i);
                let o = base + i * 4;
                if o + 3 < plane.len() {
                    plane[o..o + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    fn decode_mvc1(&mut self, gb: &mut ByteReader, plane: &mut [u8]) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let stride = width * 2;
        let mut v = [0u16; 8];
        for y in (0..height).step_by(4) {
            for x in (0..width).step_by(4) {
                if gb.left() < 6 {
                    return Ok(());
                }
                let mask = gb.get_be16();
                v[0] = gb.get_be16();
                v[1] = gb.get_be16();
                if v[0] & 0x8000 != 0 {
                    if gb.left() < 12 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 2..8 {
                        v[i] = gb.get_be16();
                    }
                } else {
                    v[2] = v[0];
                    v[4] = v[0];
                    v[6] = v[0];
                    v[3] = v[1];
                    v[5] = v[1];
                    v[7] = v[1];
                }
                for row in 0..4usize {
                    let (a1, a0, b1, b0) = if row < 2 { (0, 1, 2, 3) } else { (4, 5, 6, 7) };
                    for col in 0..4usize {
                        let (t, f) = if col < 2 { (a1, a0) } else { (b1, b0) };
                        let idx = if mask & (1u16 << (row * 4 + col)) != 0 {
                            t
                        } else {
                            f
                        };
                        let px = v[idx] & 0x7FFF;
                        let o = (y + row) * stride + x * 2 + col * 2;
                        if o + 1 < plane.len() {
                            plane[o..o + 2].copy_from_slice(&px.to_le_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_mvc2(&mut self, gb: &mut ByteReader, plane: &mut [u8]) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let stride = width * 4;
        let vflip = self.vflip;

        if gb.left() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _w = gb.get_be16();
        let _h = gb.get_be16();
        if gb.get_u8() != 0 {
            // bitmap feature
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let nb_colors = gb.get_u8() as usize;
        let mut color = [0u32; 128];
        if gb.left() < nb_colors * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        for c in color.iter_mut().take(nb_colors.min(128)) {
            let r = gb.get_u8() as u32;
            let g = gb.get_u8() as u32;
            let b = gb.get_u8() as u32;
            *c = 0xFF00_0000 | (r << 16) | (g << 8) | b;
        }
        if nb_colors > 128 {
            for _ in 0..(nb_colors - 128) * 3 {
                let _ = gb.get_u8();
            }
        }

        let mut x = 0usize;
        let mut y = 0usize;
        while gb.left() >= 1 {
            let mut v = [0u32; 8];
            let p0 = gb.get_u8();
            if p0 & 0x80 != 0 {
                let mut p0 = p0;
                if p0 & 0x40 != 0 {
                    p0 &= 0x3F;
                    let p = ((p0 as u32) << 2 | (p0 as u32) >> 4) & 0xFF;
                    let pixel = 0xFF00_0000 | (p << 16) | (p << 8) | p;
                    self.write_block32(plane, stride, x, y, vflip, |_, _| pixel);
                } else {
                    p0 &= 0x3F;
                    let p = ((p0 as u32) << 2 | (p0 as u32) >> 4) & 0xFF;
                    if gb.left() < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let g = gb.get_u8() as u32;
                    let r = gb.get_u8() as u32;
                    let pixel = 0xFF00_0000 | (r << 16) | (g << 8) | p;
                    self.write_block32(plane, stride, x, y, vflip, |_, _| pixel);
                }
            } else {
                if gb.left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let p1 = gb.get_u8();
                if p1 & 0x80 != 0 {
                    if (p0 & 0x7F) == (p1 & 0x7F) {
                        let pixel = color[(p0 & 0x7F) as usize];
                        self.write_block32(plane, stride, x, y, vflip, |_, _| pixel);
                    } else {
                        if gb.left() < 2 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        v[0] = color[(p0 & 0x7F) as usize];
                        v[2] = v[0];
                        v[4] = v[0];
                        v[6] = v[0];
                        v[1] = color[(p1 & 0x7F) as usize];
                        v[3] = v[1];
                        v[5] = v[1];
                        v[7] = v[1];
                        let mask = gb.get_le16();
                        self.mvc2_block(plane, stride, x, y, vflip, &v, mask);
                    }
                } else {
                    if gb.left() < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    v[0] = color[(p0 & 0x7F) as usize];
                    v[1] = color[(p1 & 0x7F) as usize];
                    for i in 2..8 {
                        v[i] = color[(gb.get_u8() & 0x7F) as usize];
                    }
                    let mask = gb.get_le16();
                    self.mvc2_block(plane, stride, x, y, vflip, &v, mask);
                }
            }
            x += 4;
            if x >= width {
                y += 4;
                if y >= height {
                    break;
                }
                x = 0;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mvc2_block(
        &self,
        plane: &mut [u8],
        stride: usize,
        x: usize,
        y: usize,
        vflip: bool,
        v: &[u32; 8],
        mask: u16,
    ) {
        self.write_block32(plane, stride, x, y, vflip, |row, col| {
            let bit = row * 4 + col;
            let (t1, t0) = if row < 2 { (1, 0) } else { (5, 4) };
            let (b1, b0) = if row < 2 { (3, 2) } else { (7, 6) };
            let idx = match col {
                0 | 1 => {
                    if mask & (1 << bit) != 0 {
                        t1
                    } else {
                        t0
                    }
                }
                _ => {
                    if mask & (1 << bit) != 0 {
                        b1
                    } else {
                        b0
                    }
                }
            };
            v[idx]
        });
    }

    fn write_block32(
        &self,
        plane: &mut [u8],
        stride: usize,
        x: usize,
        y: usize,
        vflip: bool,
        pixel: impl Fn(usize, usize) -> u32,
    ) {
        let height = self.height;
        let (row0, step) = if vflip {
            (height - 1 - y as i32, -1)
        } else {
            (y as i32, 1)
        };
        Self::put_block32(plane, stride, x, row0, step, pixel);
    }

    fn decode(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        let bpp = if self.pix_fmt == AV_PIX_FMT_RGB555 { 2 } else { 4 };
        let stride = w * bpp;
        let mut plane = vec![0u8; stride * h];
        let data = pkt.data();
        let mut gb = ByteReader::new(data);
        if self.codec_id == AV_CODEC_ID_MVC1 {
            self.decode_mvc1(&mut gb, &mut plane)?;
        } else {
            self.decode_mvc2(&mut gb, &mut plane)?;
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for MvcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id == AV_CODEC_ID_MVC1 {
            self.codec_id = AV_CODEC_ID_MVC1;
            self.width = par.width + 3;
            self.height = par.height + 3;
        } else if par.codec_id == AV_CODEC_ID_MVC2 {
            self.codec_id = AV_CODEC_ID_MVC2;
            self.width = par.width;
            self.height = par.height;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width &= !3;
        self.height &= !3;
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pix_fmt = if self.codec_id == AV_CODEC_ID_MVC1 {
            AV_PIX_FMT_RGB555
        } else {
            AV_PIX_FMT_BGRA
        };
        self.vflip = par.extradata.len() >= 9 && par.extradata.ends_with(b"BottomUp\0");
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
                let f = self.decode(pkt)?;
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_MVC1 {
            "mvc1"
        } else {
            "mvc2"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn par(id: i32, w: i32, h: i32, extra: &[u8]) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, id);
        p.width = w;
        p.height = h;
        p.extradata = extra.to_vec();
        p
    }

    #[test]
    fn mvc1_aligns_dimensions_up() {
        let mut d = MvcDecoder::new(AV_CODEC_ID_MVC1);
        d.open(&par(AV_CODEC_ID_MVC1, 5, 6, &[])).unwrap();
        assert_eq!((d.width, d.height), (8, 8));
        let pkt = AVPacket::new(&[]);
        d.send_packet(Some(&pkt)).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (8, 8));
        assert_eq!(f.format, AV_PIX_FMT_RGB555);
    }

    #[test]
    fn mvc2_aligns_dimensions_down_and_detects_vflip() {
        let mut d = MvcDecoder::new(AV_CODEC_ID_MVC2);
        d.open(&par(AV_CODEC_ID_MVC2, 7, 9, b"xyzBottomUp\0")).unwrap();
        assert_eq!((d.width, d.height), (4, 8));
        assert!(d.vflip);
        let mut d2 = MvcDecoder::new(AV_CODEC_ID_MVC2);
        d2.open(&par(AV_CODEC_ID_MVC2, 8, 8, b"BottomUp")).unwrap();
        assert!(!d2.vflip, "needs the trailing NUL byte");
    }

    #[test]
    fn mvc_rejects_bad_params_and_truncation() {
        let mut d = MvcDecoder::new(AV_CODEC_ID_MVC2);
        assert!(d.open(&par(AV_CODEC_ID_MVC2, 0, 8, &[])).is_err());
        let mut d = MvcDecoder::new(AV_CODEC_ID_MVC2);
        d.open(&par(AV_CODEC_ID_MVC2, 16, 16, &[])).unwrap();
        // every truncation of a minimal color-block packet must not panic
        let pkt = [0x00u8, 0x10, 0x00, 0x20, 0x80, 0x11, 0x22, 0x33];
        for cut in 0..=pkt.len() {
            let p = AVPacket::new(&pkt[..cut]);
            let _ = d.send_packet(Some(&p));
            let _ = d.receive_frame();
        }
    }
}
