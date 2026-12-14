//! Radiance HDR (RGBE) image decoder - port of hdrdec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RADIANCE_HDR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct HdrDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl HdrDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_line(data: &[u8], pos: &mut usize) -> Vec<u8> {
        let mut line = Vec::new();
        while *pos < data.len() {
            let c = data[*pos];
            *pos += 1;
            line.push(c);
            if c == b'\n' {
                break;
            }
        }
        line
    }

    fn convert(expo: i32, val: u8) -> f32 {
        if expo == -128 {
            0.0
        } else {
            let v = val as f32 / 256.0;
            v * (2.0f32).powi(expo)
        }
    }

    fn decompress(scanline: &mut [u8], start_off: usize, mut w: i32, data: &[u8], pos: &mut usize) -> Result<(), i32> {
        let mut rshift = 0;
        let mut idx = start_off;
        while w > 0 {
            if data.len() - *pos < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let s = [data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]];
            *pos += 4;
            if s[0] == 1 && s[1] == 1 && s[2] == 1 {
                let run = s[3] as i32;
                let n = run << rshift;
                for _ in 0..n {
                    if w <= 0 || idx < 4 {
                        break;
                    }
                    let prev = [scanline[idx - 4], scanline[idx - 3], scanline[idx - 2], scanline[idx - 1]];
                    scanline[idx..idx + 4].copy_from_slice(&prev);
                    idx += 4;
                    w -= 1;
                }
                rshift += 8;
                if rshift > 16 {
                    break;
                }
            } else {
                scanline[idx..idx + 4].copy_from_slice(&s);
                idx += 4;
                w -= 1;
                rshift = 0;
            }
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut pos = 0usize;
        let first = Self::get_line(data, &mut pos);
        if !(first.starts_with(b"#?RADIANCE\n") || first.starts_with(b"#?RGBE\n")) {
            return Err(AVERROR_INVALIDDATA);
        }
        loop {
            let line = Self::get_line(data, &mut pos);
            if line.first() == Some(&b'\n') || line.is_empty() {
                break;
            }
            if pos >= data.len() {
                break;
            }
        }
        let resline = Self::get_line(data, &mut pos);
        let res = String::from_utf8_lossy(&resline).into_owned();
        let (mut width, mut height) = (0i32, 0i32);
        let toks: Vec<&str> = res.split_whitespace().collect();
        if toks.len() >= 4 {
            if toks[0].contains('Y') && toks[2].contains('X') {
                height = toks[1].parse().unwrap_or(0);
                width = toks[3].parse().unwrap_or(0);
            } else if toks[0].contains('X') {
                width = toks[1].parse().unwrap_or(0);
                height = toks[3].parse().unwrap_or(0);
            }
        }
        if width <= 0 || height <= 0 || (data.len() - pos) < (height as usize) * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = width as usize;
        let mut scanlines = vec![0u8; w * height as usize * 4];
        for y in 0..height as usize {
            let base = y * w * 4;
            let use_rle = (w >= 8 && w <= 0x7FFF) && pos < data.len() && data[pos] == 2;
            if !use_rle {
                Self::decompress(&mut scanlines, base, width, data, &mut pos)?;
            } else {
                // new-style RLE header: 2,2,w_hi,w_lo
                if pos + 4 > data.len() {
                    // scanline[1]=data[pos+1] etc handled below with bounds
                }
                let b1 = if pos + 1 < data.len() { data[pos + 1] } else { 0 };
                let b2 = if pos + 2 < data.len() { data[pos + 2] } else { 0 };
                let b3 = if pos + 3 < data.len() { data[pos + 3] } else { 0 };
                pos += 4;
                if b1 != 2 || b2 & 128 != 0 {
                    scanlines[base] = 2;
                    scanlines[base + 1] = b1;
                    scanlines[base + 2] = b2;
                    scanlines[base + 3] = b3;
                    Self::decompress(&mut scanlines, base + 4, width - 1, data, &mut pos)?;
                } else {
                    for comp in 0..4 {
                        let mut j = 0usize;
                        while j < w * 4 && pos < data.len() {
                            let run = data[pos] as i32;
                            pos += 1;
                            if run > 128 {
                                if pos >= data.len() {
                                    break;
                                }
                                let val = data[pos];
                                pos += 1;
                                let mut remain = run & 127;
                                while remain > 0 && j < w * 4 {
                                    scanlines[base + j] = val;
                                    j += 4;
                                    remain -= 1;
                                }
                            } else if run > 0 {
                                let mut remain = run;
                                while remain > 0 && j < w * 4 {
                                    if pos >= data.len() {
                                        break;
                                    }
                                    scanlines[base + j] = data[pos];
                                    pos += 1;
                                    j += 4;
                                    remain -= 1;
                                }
                            }
                        }
                        let _ = comp;
                    }
                }
            }
        }
        let mut g = vec![0f32; w * height as usize];
        let mut b = vec![0f32; w * height as usize];
        let mut r = vec![0f32; w * height as usize];
        for y in 0..height as usize {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let rgbe = [
                    scanlines[off],
                    scanlines[off + 1],
                    scanlines[off + 2],
                    scanlines[off + 3],
                ];
                let expo = rgbe[3] as i32 - 128;
                r[y * w + x] = Self::convert(expo, rgbe[0]);
                b[y * w + x] = Self::convert(expo, rgbe[2]);
                g[y * w + x] = Self::convert(expo, rgbe[1]);
            }
        }
        let to_bytes = |p: &[f32]| -> Vec<u8> { p.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = rustmpeg_util::av_pix_fmt_from_name("gbrpf32le").unwrap_or(-1);
        frame.buf[0] = Some(AVBuffer::from_bytes(&to_bytes(&g)));
        frame.buf[1] = Some(AVBuffer::from_bytes(&to_bytes(&b)));
        frame.buf[2] = Some(AVBuffer::from_bytes(&to_bytes(&r)));
        frame.linesize[0] = (w * 4) as i32;
        frame.linesize[1] = (w * 4) as i32;
        frame.linesize[2] = (w * 4) as i32;
        Ok(frame)
    }
}

impl Decoder for HdrDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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
        AV_CODEC_ID_RADIANCE_HDR
    }
    fn name(&self) -> &'static str {
        "hdr"
    }
}
