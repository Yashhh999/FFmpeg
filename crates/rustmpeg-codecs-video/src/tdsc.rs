//! TDSC decoder - port of tdsc.c (release/9.1).

use crate::mjpeg::MjpegDecoder;
use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TDSC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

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
    fn le16(&mut self) -> i32 {
        (self.u8() as i32) | ((self.u8() as i32) << 8)
    }
    fn le32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for i in 0..4 {
            b[i] = self.u8();
        }
        u32::from_le_bytes(b)
    }
    fn be32(&mut self) -> u32 {
        u32::from_be_bytes([self.u8(), self.u8(), self.u8(), self.u8()])
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.d.len());
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let end = (self.pos + n).min(self.d.len());
        let v = self.d[self.pos..end].to_vec();
        self.pos = end;
        v
    }
}

#[derive(Debug, Default)]
pub struct TdscDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    ref_frame: Vec<u8>,
    cursor: Vec<u8>,
    cursor_stride: i32,
    cursor_w: i32,
    cursor_h: i32,
    cursor_x: i32,
    cursor_y: i32,
    cursor_hot_x: i32,
    cursor_hot_y: i32,
}

impl TdscDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn yuv2rgb(y: i32, u: i32, v: i32) -> [u8; 3] {
        let r = y + ((91881 * v + 32768) >> 16);
        let g = y + ((-22554 * u - 46802 * v + 32768) >> 16);
        let b = y + ((116130 * u + 32768) >> 16);
        [r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8]
    }

    fn load_cursor(&mut self, gb: &mut BR) -> Result<(), i32> {
        let hot_x = gb.le16();
        let hot_y = gb.le16();
        let w = gb.le16();
        let h = gb.le16();
        let fmt = gb.le32();
        const MONO: u32 = 0x0101_0004;
        const BGRA: u32 = 0x2001_0004;
        const RGBA: u32 = 0x2001_0008;
        if fmt != MONO && fmt != BGRA && fmt != RGBA {
            return Err(-1105392692);
        }
        if w < 1 || w > 256 || h < 1 || h > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.cursor_w = w;
        self.cursor_h = h;
        self.cursor_stride = ((w + 31) / 32 * 32 * 4) as i32;
        self.cursor_hot_x = hot_x.min(w - 1).max(0);
        self.cursor_hot_y = hot_y.min(h - 1).max(0);
        let mut dst = vec![0u8; (self.cursor_stride * h) as usize];
        if fmt == MONO {
            let mut bits_plane = vec![0u8; (w * h) as usize];
            for j in 0..h as usize {
                for i in (0..w as usize).step_by(32) {
                    let mut bits = gb.be32();
                    for _ in 0..32 {
                        let idx = j * w as usize + i.min((w as usize).saturating_sub(1));
                        if idx < bits_plane.len() {
                            bits_plane[idx] = (bits >> 31) as u8;
                        }
                        bits <<= 1;
                    }
                }
            }
            for j in 0..h as usize {
                for i in (0..w as usize).step_by(32) {
                    let mut bits = gb.be32();
                    for k in 0..32 {
                        let ci = i + k;
                        if ci < w as usize {
                            let off = j * (self.cursor_stride as usize) + ci * 4;
                            let mbit = ((bits >> 31) & 1) as i32;
                            let db = bits_plane[j * w as usize + ci] as i32;
                            let (a, r_, g_, b_) = match db * 2 + mbit {
                                0 => (0xFF, 0, 0, 0),
                                1 => (0xFF, 0xFF, 0xFF, 0xFF),
                                _ => (0, 0, 0, 0),
                            };
                            dst[off] = a as u8;
                            dst[off + 1] = r_ as u8;
                            dst[off + 2] = g_ as u8;
                            dst[off + 3] = b_ as u8;
                        }
                        bits <<= 1;
                    }
                }
            }
        } else {
            gb.skip((h as usize) * (((w as usize + 31) / 32) * 4));
            let rgba = fmt & 8 != 0;
            for j in 0..h as usize {
                for i in 0..w as usize {
                    let val = gb.be32();
                    let off = j * (self.cursor_stride as usize) + i * 4;
                    if rgba {
                        dst[off] = (val >> 24) as u8;
                        dst[off + 1] = ((val >> 16) & 0xFF) as u8;
                        dst[off + 2] = ((val >> 8) & 0xFF) as u8;
                        dst[off + 3] = (val & 0xFF) as u8;
                    } else {
                        dst[off] = (val & 0xFF) as u8;
                        dst[off + 1] = ((val >> 24) & 0xFF) as u8;
                        dst[off + 2] = ((val >> 16) & 0xFF) as u8;
                        dst[off + 3] = ((val >> 8) & 0xFF) as u8;
                    }
                }
            }
        }
        self.cursor = dst;
        Ok(())
    }

    fn paint_cursor(&self, dst: &mut [u8]) {
        if self.cursor.is_empty() {
            return;
        }
        if (self.cursor_x as u32) >= (self.width as u32) || (self.cursor_y as u32) >= (self.height as u32) {
            return;
        }
        let mut x = self.cursor_x - self.cursor_hot_x;
        let mut y = self.cursor_y - self.cursor_hot_y;
        let mut w = self.cursor_w;
        let mut h = self.cursor_h;
        if x + w > self.width {
            w = self.width - x;
        }
        if y + h > self.height {
            h = self.height - y;
        }
        let mut coff = 0usize;
        let mut doff = 0usize;
        if x < 0 {
            w += x;
            coff += (-x * 4) as usize;
            x = 0;
        } else {
            doff += (x * 3) as usize;
        }
        if y < 0 {
            h += y;
            coff += (-y * self.cursor_stride) as usize;
            y = 0;
        } else {
            doff += (y as usize) * (self.width as usize * 3);
        }
        if w < 0 || h < 0 {
            return;
        }
        let stride = self.width as usize * 3;
        for j in 0..h as usize {
            for i in 0..w as usize {
                let alpha = self.cursor[coff + i * 4] as i32;
                for c in 0..3 {
                    let nv = self.cursor[coff + i * 4 + 1 + c] as i32;
                    let cur = dst[doff + i * 3 + c] as i32;
                    dst[doff + i * 3 + c] = ((cur * (256 - alpha) + nv * alpha) >> 8).clamp(0, 255) as u8;
                }
            }
            doff += stride;
            coff += self.cursor_stride as usize;
        }
    }

    fn decode_jpeg_tile(&mut self, tile: &[u8], x: i32, y: i32, w: i32, h: i32) -> Result<(), i32> {
        let mut dec = MjpegDecoder::new();
        let par = AVCodecParameters::new(0, 7);
        dec.open(&par).map_err(|_| AVERROR_INVALIDDATA)?;
        dec.send_packet(Some(&AVPacket::new(tile))).map_err(|_| AVERROR_INVALIDDATA)?;
        let jf = dec.receive_frame().map_err(|_| AVERROR_INVALIDDATA)?;
        if jf.format != 12 || w > jf.width || h > jf.height {
            return Ok(());
        }
        let cw = (jf.width / 2) as usize;
        let stride = jf.linesize[0] as usize;
        let uvstride = jf.linesize[1] as usize;
        let yw = jf.width as usize;
        for line in 0..h as usize {
            for col in 0..w as usize {
                let yv = jf.plane(0)[line * stride + col] as i32;
                let u_off = (line / 2) * uvstride + col / 2;
                let u = jf.plane(1)[u_off] as i32 - 128;
                let v = jf.plane(2)[u_off] as i32 - 128;
                let _ = (cw, yw);
                let px = Self::yuv2rgb(yv, u, v);
                let doff = ((y as usize + line) * (self.width as usize * 3)) + (x as usize + col) * 3;
                self.ref_frame[doff..doff + 3].copy_from_slice(&px);
            }
        }
        Ok(())
    }

    fn decode_tiles(&mut self, gb: &mut BR, number_tiles: i32) -> Result<(), i32> {
        for _ in 0..number_tiles {
            if gb.left() < 4 || gb.le32() != mktag(b'T', b'D', b'S', b'B') as u32 || gb.left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let tile_size = gb.le32() as usize;
            if gb.left() < tile_size as i64 + 24 {
                return Err(AVERROR_INVALIDDATA);
            }
            let tile_mode = gb.le32();
            gb.skip(4);
            let x = gb.le32() as i32;
            let y = gb.le32() as i32;
            let x2 = gb.le32() as i32;
            let y2 = gb.le32() as i32;
            if x < 0 || y < 0 || x2 <= x || y2 <= y || x2 > self.width || y2 > self.height {
                return Err(AVERROR_INVALIDDATA);
            }
            let (w, h) = (x2 - x, y2 - y);
            let tile = gb.bytes(tile_size);
            if tile_mode == mktag(b'G', b'E', b'P', b'J') as u32 {
                self.decode_jpeg_tile(&tile, x, y, w, h)?;
            } else if tile_mode == mktag(b' ', b'W', b'A', b'R') as u32 {
                if 3 * w * h > tile_size as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // raw rows in tile are w*3 apart from tile start? C uses av_image_copy_plane with tilebuffer stride w*3 (tight), so rows are contiguous w*3.
                for r in 0..h as usize {
                    let doff = ((y as usize + r) * (self.width as usize * 3)) + x as usize * 3;
                    self.ref_frame[doff..doff + w as usize * 3].copy_from_slice(&tile[r * w as usize * 3..(r + 1) * w as usize * 3]);
                }
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let inflated = inflate_zlib(data).map_err(|_| -100)?;
        let mut gb = BR { d: &inflated, pos: 0 };
        if gb.left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tag = gb.le32();
        let mut keyframe = false;
        if tag == mktag(b'T', b'D', b'S', b'F') as u32 {
            if gb.left() < 0x56 {
                return Err(AVERROR_INVALIDDATA);
            }
            let number_tiles = gb.le32() as i32;
            gb.skip(4);
            keyframe = gb.le32() == 0x30;
            // parse_tdsf: BITMAPINFOHEADER
            if gb.le32() != 0x28 {
                return Err(AVERROR_INVALIDDATA);
            }
            let w = gb.le32() as i32;
            let h = -(gb.le32() as i32);
            if gb.le16() != 1 || gb.le16() != 24 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip(24);
            let need_init = self.width != w || self.height != h || self.ref_frame.is_empty();
            self.width = w;
            self.height = h;
            if need_init {
                self.ref_frame = vec![0u8; (w * h * 3) as usize];
            }
            self.decode_tiles(&mut gb, number_tiles)?;
            if gb.left() >= 8 {
                tag = gb.le32();
            }
        }
        if tag == mktag(b'D', b'T', b'S', b'M') as u32 {
            let tag_size = gb.le32() as i64;
            if gb.left() < tag_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let action = gb.le32();
            gb.skip(4);
            if action == 2 || action == 3 {
                self.cursor_x = gb.le32() as i32;
                self.cursor_y = gb.le32() as i32;
                if action == 3 {
                    let _ = self.load_cursor(&mut gb);
                }
            }
        }
        let mut out = self.ref_frame.clone();
        self.paint_cursor(&mut out);
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 2;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = self.width * 3;
        Ok(frame)
    }
}

impl Decoder for TdscDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.ref_frame = vec![0u8; (par.width * par.height * 3) as usize];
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
        AV_CODEC_ID_TDSC
    }
    fn name(&self) -> &'static str {
        "tdsc"
    }
}
