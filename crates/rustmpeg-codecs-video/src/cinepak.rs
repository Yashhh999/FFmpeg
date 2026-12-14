//! Cinepak decoder — port of `libavcodec/cinepak.c`
//! (codebook chunks, VQ vector chunks, strips, persistent frame).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CINEPAK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MAX_STRIPS: usize = 32;

impl Default for Strip {
    fn default() -> Self {
        Self {
            id: 0,
            y1: 0,
            y2: 0,
            x1: 0,
            x2: 0,
            v4: [[[0u8; 12]; 256]; 1],
            v1: [[[0u8; 12]; 256]; 1],
        }
    }
}

#[derive(Debug, Clone)]
struct Strip {
    id: u8,
    y1: i32,
    y2: i32,
    x1: i32,
    x2: i32,
    v4: [[[u8; 12]; 256]; 1],
    v1: [[[u8; 12]; 256]; 1],
}

/// Cinepak decoder.
#[derive(Debug)]
pub struct CinepakDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    palette_video: bool,
    strips: Vec<Strip>,
    sega_skip: i64,
    plane: Vec<u8>,
    pal: [u32; 256],
}

impl Default for CinepakDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            palette_video: false,
            strips: vec![Strip::default(); MAX_STRIPS],
            sega_skip: -1,
            plane: Vec::new(),
            pal: [0; 256],
        }
    }
}

impl CinepakDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn clip8(v: i32) -> u8 {
        v.clamp(0, 255) as u8
    }

    fn decode_codebook(&self, cb: &mut [[[u8; 12]; 256]; 1], chunk_id: u8, data: &[u8], size: usize) {
        let eod = size.min(data.len());
        let mut pos = 0usize;
        let n = if chunk_id & 0x04 != 0 { 4 } else { 6 };
        let mut flag: u32 = 0;
        let mut mask: u32 = 0;
        for i in 0..256 {
            if chunk_id & 0x01 != 0 && { mask >>= 1; mask == 0 } {
                if pos + 4 > eod {
                    break;
                }
                flag = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                mask = 0x8000_0000;
            }
            if chunk_id & 0x01 == 0 || (flag & mask) != 0 {
                if pos + n > eod {
                    break;
                }
                let mut p = [0u8; 12];
                for k in 0..4 {
                    let r = data[pos];
                    pos += 1;
                    for kk in 0..3 {
                        p[k * 3 + kk] = r;
                    }
                }
                if n == 6 {
                    let u = data[pos] as i8 as i32;
                    let v = data[pos + 1] as i8 as i32;
                    pos += 2;
                    for k in 0..4 {
                        let r = p[k * 3] as i32 + v * 2;
                        // NOTE: oracle (9.1) uses u/2 truncating division,
                        // master changed to u>>1; match oracle behavior.
                        let g = p[k * 3 + 1] as i32 - (u / 2) - v;
                        let b = p[k * 3 + 2] as i32 + u * 2;
                        p[k * 3] = Self::clip8(r);
                        p[k * 3 + 1] = Self::clip8(g);
                        p[k * 3 + 2] = Self::clip8(b);
                    }
                }
                cb[0][i] = p;
            }
        }
    }

    fn decode_vectors(&mut self, strip_idx: usize, chunk_id: u8, data: &[u8], size: usize) -> Result<(), i32> {
        let eod = size.min(data.len());
        let mut pos = 0usize;
        let mut flag: u32 = 0;
        let mut mask: u32 = 0u32;
        let strip = self.strips[strip_idx].clone();
        let (w, h) = (self.width as usize, self.height as usize);
        let xstride = if self.palette_video { 1 } else { 3 };
        let plane = &mut self.plane;
        let mut y = strip.y1;
        while y < strip.y2 {
            // rows ip0..ip3 (bottom-up fill for ragged bottom)
            let rows_avail = [
                (h as i32 - y) > 0,
                (h as i32 - y) > 1,
                (h as i32 - y) > 2,
                (h as i32 - y) > 3,
            ];
            let mut ips = [0usize; 4];
            for r in 0..4 {
                let rr = if rows_avail[r] { y as usize + r } else { y as usize + 3 };
                ips[r] = rr * w * xstride + strip.x1 as usize * xstride;
            }
            let mut x = strip.x1;
            while x < strip.x2 {
                if chunk_id & 0x01 != 0 && { mask >>= 1; mask == 0 } {
                    if pos + 4 > eod {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    flag = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
                    pos += 4;
                    mask = 0x8000_0000;
                }
                if chunk_id & 0x01 == 0 || (flag & mask) != 0 {
                    if chunk_id & 0x02 == 0 && { mask >>= 1; mask == 0 } {
                        if pos + 4 > eod {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        flag = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
                        pos += 4;
                        mask = 0x8000_0000;
                    }
                    if chunk_id & 0x02 != 0 || (flag & mask) == 0 {
                        // (!flag & mask) in upstream wording: second selector
                        // bit clear means use v1 codebook single vector
                        if pos >= eod {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let p = strip.v1[0][data[pos] as usize];
                        pos += 1;
                        if self.palette_video {
                            plane[ips[3]] = p[6];
                            plane[ips[3] + 1] = p[6];
                            plane[ips[2]] = p[6];
                            plane[ips[2] + 1] = p[6];
                            plane[ips[3] + 2] = p[9];
                            plane[ips[3] + 3] = p[9];
                            plane[ips[2] + 2] = p[9];
                            plane[ips[2] + 3] = p[9];
                            plane[ips[1]] = p[0];
                            plane[ips[1] + 1] = p[0];
                            plane[ips[0]] = p[0];
                            plane[ips[0] + 1] = p[0];
                            plane[ips[1] + 2] = p[3];
                            plane[ips[1] + 3] = p[3];
                            plane[ips[0] + 2] = p[3];
                            plane[ips[0] + 3] = p[3];
                        } else {
                            // rows: ip3 uses p[6..12] duplicated, ip2 same,
                            // ip1/ip0 use p[0..12] duplicated per 2x2
                            for (ri, src_off) in [(3usize, 6usize), (2, 6), (1, 0), (0, 0)] {
                                let base = ips[ri];
                                plane[base..base + 3].copy_from_slice(&p[src_off..src_off + 3]);
                                plane[base + 3..base + 6].copy_from_slice(&p[src_off..src_off + 3]);
                                plane[base + 6..base + 9].copy_from_slice(&p[src_off + 3..src_off + 6]);
                                plane[base + 9..base + 12].copy_from_slice(&p[src_off + 3..src_off + 6]);
                            }
                        }
                    } else {
                        if pos + 4 > eod {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let cb0 = strip.v4[0][data[pos] as usize];
                        let cb1 = strip.v4[0][data[pos + 1] as usize];
                        let cb2 = strip.v4[0][data[pos + 2] as usize];
                        let cb3 = strip.v4[0][data[pos + 3] as usize];
                        pos += 4;
                        if self.palette_video {
                            plane[ips[3]] = cb2[6];
                            plane[ips[3] + 1] = cb2[9];
                            plane[ips[3] + 2] = cb3[6];
                            plane[ips[3] + 3] = cb3[9];
                            plane[ips[2]] = cb2[0];
                            plane[ips[2] + 1] = cb2[3];
                            plane[ips[2] + 2] = cb3[0];
                            plane[ips[2] + 3] = cb3[3];
                            plane[ips[1]] = cb0[6];
                            plane[ips[1] + 1] = cb0[9];
                            plane[ips[1] + 2] = cb1[6];
                            plane[ips[1] + 3] = cb1[9];
                            plane[ips[0]] = cb0[0];
                            plane[ips[0] + 1] = cb0[3];
                            plane[ips[0] + 2] = cb1[0];
                            plane[ips[0] + 3] = cb1[3];
                        } else {
                            plane[ips[3]..ips[3] + 6].copy_from_slice(&cb2[6..12]);
                            plane[ips[3] + 6..ips[3] + 12].copy_from_slice(&cb3[6..12]);
                            plane[ips[2]..ips[2] + 6].copy_from_slice(&cb2[0..6]);
                            plane[ips[2] + 6..ips[2] + 12].copy_from_slice(&cb3[0..6]);
                            plane[ips[1]..ips[1] + 6].copy_from_slice(&cb0[6..12]);
                            plane[ips[1] + 6..ips[1] + 12].copy_from_slice(&cb1[6..12]);
                            plane[ips[0]..ips[0] + 6].copy_from_slice(&cb0[0..6]);
                            plane[ips[0] + 6..ips[0] + 12].copy_from_slice(&cb1[0..6]);
                        }
                    }
                }
                for r in ips.iter_mut() {
                    // palette: stride handled by plane index math? upstream
                    // advances by 4 (pal) or 12 (rgb) bytes per 4px step
                    *r += if self.palette_video { 4 } else { 12 };
                }
                x += 4;
            }
            y += 4;
        }
        Ok(())
    }

    fn decode_strip(&mut self, idx: usize, data: &[u8], size: usize) -> Result<(), i32> {
        let strip = self.strips[idx].clone();
        if strip.x2 > self.width || strip.y2 > self.height || strip.x1 >= strip.x2 || strip.y1 >= strip.y2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let eod = size.min(data.len());
        let mut pos = 0usize;
        while pos + 4 <= eod {
            let chunk_id = data[pos];
            let mut chunk_size = (((data[pos + 1] as usize) << 16)
                | ((data[pos + 2] as usize) << 8)
                | data[pos + 3] as usize)
                .saturating_sub(4);
            pos += 4;
            if pos + chunk_size > eod {
                chunk_size = eod - pos;
            }
            match chunk_id {
                0x20 | 0x21 | 0x24 | 0x25 => {
                    let mut cb = self.strips[idx].v4;
                    self.decode_codebook(&mut cb, chunk_id, &data[pos..], chunk_size);
                    self.strips[idx].v4 = cb;
                }
                0x22 | 0x23 | 0x26 | 0x27 => {
                    let mut cb = self.strips[idx].v1;
                    self.decode_codebook(&mut cb, chunk_id, &data[pos..], chunk_size);
                    self.strips[idx].v1 = cb;
                }
                0x30 | 0x31 | 0x32 => {
                    return self.decode_vectors(idx, chunk_id, &data[pos..], chunk_size);
                }
                _ => {}
            }
            pos += chunk_size;
        }
        Err(AVERROR_INVALIDDATA)
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        let num_strips_raw = u16::from_be_bytes([data[8], data[9]]) as usize;
        if num_strips_raw == 0 && !self.palette_video {
            // empty frame: upstream returns buf_size without frame
            return Err(AVERROR_EAGAIN);
        }
        let encoded_buf_size = ((data[1] as usize) << 16) | ((data[2] as usize) << 8) | data[3] as usize;
        if self.sega_skip < 0 {
            if encoded_buf_size == 0 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if encoded_buf_size != data.len() && (data.len() % encoded_buf_size) != 0 {
                if data.len() >= 16 && data[10] == 0xFE && data[11] == 0 && data[12] == 0
                    && data[13] == 0x06 && data[14] == 0 && data[15] == 0
                {
                    self.sega_skip = 6;
                } else {
                    self.sega_skip = 2;
                }
            } else {
                self.sega_skip = 0;
            }
        }
        let skip = self.sega_skip as usize;
        let num_strips = num_strips_raw.min(MAX_STRIPS);
        if data.len() < 10 + skip + num_strips * 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        if num_strips > 0 {
            let sdata = &data[10 + skip..];
            let strip_size = ((sdata[1] as usize) << 16) | ((sdata[2] as usize) << 8) | sdata[3] as usize;
            if strip_size < 12 || strip_size > encoded_buf_size {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let xstride = if self.palette_video { 1 } else { 3 };
        if self.plane.len() != w * h * xstride {
            self.plane = vec![0u8; w * h * xstride];
        }
        let frame_flags = data[0];
        let mut pos = 10 + skip;
        let mut y0 = 0i32;
        self.strips[0].y1 = 0;
        for i in 0..num_strips {
            if pos + 12 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let id = data[pos];
            let sy1 = i16::from_be_bytes([data[pos + 4], data[pos + 5]]) as i32;
            let (y1, y2) = if sy1 == 0 {
                let yy1 = y0;
                (yy1, yy1 + i16::from_be_bytes([data[pos + 8], data[pos + 9]]) as i32)
            } else {
                (sy1, i16::from_be_bytes([data[pos + 8], data[pos + 9]]) as i32)
            };
            let x1 = i16::from_be_bytes([data[pos + 6], data[pos + 7]]) as i32;
            let x2 = i16::from_be_bytes([data[pos + 10], data[pos + 11]]) as i32;
            self.strips[i].id = id;
            self.strips[i].y1 = y1;
            self.strips[i].y2 = y2;
            self.strips[i].x1 = x1;
            self.strips[i].x2 = x2;
            let strip_size = (((data[pos + 1] as usize) << 16)
                | ((data[pos + 2] as usize) << 8)
                | data[pos + 3] as usize)
                .saturating_sub(12);
            pos += 12;
            let avail = (data.len() - pos).min(strip_size);
            if i > 0 && frame_flags & 0x01 == 0 {
                self.strips[i].v4 = self.strips[i - 1].v4;
                self.strips[i].v1 = self.strips[i - 1].v1;
            }
            self.decode_strip(i, &data[pos..], avail)?;
            pos += avail;
            y0 = y2;
        }

        let mut frame = AVFrame::new();
        frame.format = if self.palette_video { AV_PIX_FMT_PAL8 } else { AV_PIX_FMT_RGB24 };
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * xstride) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        if self.palette_video {
            let mut pal = vec![0u8; 1024];
            for (i, v) in self.pal.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for CinepakDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = (par.width + 3) & !3;
        self.height = (par.height + 3) & !3;
        self.palette_video = par.bits_per_coded_sample == 8;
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
                match self.decode_frame_inner(pkt.data()) {
                    Ok(f) => {
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Err(e) if e == AVERROR_EAGAIN => Ok(()),
                    Err(e) => Err(e),
                }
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
        AV_CODEC_ID_CINEPAK
    }

    fn name(&self) -> &'static str {
        "cinepak"
    }
}
