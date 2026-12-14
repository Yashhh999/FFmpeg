//! LEAD Screen Capture (LSCR) decoder — port of
//! `libavcodec/lscrdec.c`: nil-blocks of zlib IDAT chunks with PNG
//! row filters written bottom-up into a persistent frame.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LSCR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn png_filter_row(dst: &mut [u8], filter_type: u8, src: &[u8], last: &[u8], bpp: usize) {
    match filter_type {
        0 => dst.copy_from_slice(&src[..dst.len()]),
        1 => {
            for i in 0..dst.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..dst.len() {
                dst[i] = src[i].wrapping_add(last.get(i).copied().unwrap_or(0));
            }
        }
        3 => {
            for i in 0..dst.len() {
                let left = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                let up = last.get(i).copied().unwrap_or(0) as u16;
                dst[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..dst.len() {
                let a = if i >= bpp { dst[i - bpp] as i32 } else { 0 };
                let b = last.get(i).copied().unwrap_or(0) as i32;
                let c = if i >= bpp { last.get(i - bpp).copied().unwrap_or(0) as i32 } else { 0 };
                dst[i] = src[i].wrapping_add(paeth(a, b, c) as u8);
            }
        }
        _ => {}
    }
}

fn le16(d: &[u8], o: usize) -> i32 {
    i16::from_le_bytes([d[o], d[o + 1]]) as i32
}
fn le32u(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}
fn be32u(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(d[o..o + 4].try_into().unwrap())
}

/// LSCR decoder.
#[derive(Debug)]
pub struct LscrDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    plane: Vec<u8>,
}

impl Default for LscrDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            plane: Vec::new(),
        }
    }
}

impl LscrDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        if self.plane.len() != w * h * 3 {
            self.plane = vec![0u8; w * h * 3];
        }
        if data.len() == 2 {
            return Ok(self.make_frame(false));
        }
        let nb_blocks = u16::from_le_bytes([data[0], data[1]]) as usize;
        if data.len() - 2 < nb_blocks * (12 + 8) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut key = false;
        let mut offset = 0usize;
        for b in 0..nb_blocks {
            let ho = 2 + b * 12;
            let x = le16(data, ho) as usize;
            let y = le16(data, ho + 2) as usize;
            let x2 = le16(data, ho + 4) as usize;
            let y2 = le16(data, ho + 6) as usize;
            let bw = x2 as i64 - x as i64;
            let bh = y2 as i64 - y as i64;
            let size = le32u(data, ho + 8) as i64;
            if bw <= 0
                || x >= w
                || bw as usize + x > w
                || bh <= 0
                || y >= h
                || bh as usize + y > h
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let (bw, bh) = (bw as usize, bh as usize);
            key = nb_blocks == 1 && bw == w && bh == h && x == 0 && y == 0;
            // collect IDAT payloads with upstream `left` accounting
            let mut pos = 2 + nb_blocks * 12 + offset;
            let mut left: i64 = size;
            let mut zdata: Vec<u8> = Vec::new();
            while left > 16 {
                if pos + 8 > data.len() {
                    break;
                }
                let csize = be32u(data, pos) as usize;
                if &data[pos + 4..pos + 8] != b"IDAT" {
                    return Err(AVERROR_INVALIDDATA);
                }
                let end = (pos + 8 + csize).min(data.len());
                zdata.extend_from_slice(&data[pos + 8..end]);
                left -= csize as i64 + 16;
                pos += 8 + csize + 4; // payload + CRC
                let _ = &pos;
            }
            offset += size as usize;
            let inflated = rustmpeg_bitstream::inflate::inflate_zlib(&zdata)
                .unwrap_or_default();
            // unfilter rows bottom-up into the persistent plane
            let row_bytes = bw * 3;
            let crow = row_bytes + 1;
            let mut last_row = vec![0u8; row_bytes];
            for r in 0..bh {
                let src_off = r * crow;
                if src_off >= inflated.len() {
                    break;
                }
                let ftype = inflated[src_off];
                let src_row = &inflated[src_off + 1..(src_off + crow).min(inflated.len())];
                let out_row = h - 1 - (y + r);
                let dst_off = out_row * w * 3 + x * 3;
                let mut rowbuf = vec![0u8; row_bytes];
                let sn = src_row.len().min(row_bytes);
                rowbuf[..sn].copy_from_slice(&src_row[..sn]);
                let raw_row = rowbuf.clone();
                png_filter_row(&mut rowbuf, ftype, &raw_row, &last_row, 3);
                self.plane[dst_off..dst_off + row_bytes].copy_from_slice(&rowbuf);
                last_row = rowbuf;
            }
        }
        Ok(self.make_frame(key))
    }

    fn make_frame(&self, key: bool) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_BGR24;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (self.width as usize * 3) as i32;
        if key {
            frame.flags |= 1; // AV_FRAME_FLAG_KEY
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame
    }
}

impl Decoder for LscrDecoder {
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
                let frame = self.decode_frame_inner(pkt.data())?;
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
        self.flushed = false;
        self.plane.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_LSCR
    }

    fn name(&self) -> &'static str {
        "lscr"
    }
}
