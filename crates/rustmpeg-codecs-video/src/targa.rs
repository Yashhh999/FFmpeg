//! Targa image decoder - port of targa.c (release/9.1).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TARGA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct TargaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl TargaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 18 {
            return Err(AVERROR_INVALIDDATA);
        }
        let idlen = data[0] as usize;
        let pal = data[1];
        let compr = data[2];
        let mut first_clr = u16::from_le_bytes([data[3], data[4]]) as i32;
        let mut colors = u16::from_le_bytes([data[5], data[6]]) as i32;
        let mut csize = data[7] as i32;
        let w = u16::from_le_bytes([data[12], data[13]]) as i32;
        let h = u16::from_le_bytes([data[14], data[15]]) as i32;
        let bpp = data[16] as i32;
        let flags = data[17];
        if pal == 0 && (first_clr != 0 || colors != 0 || csize != 0) {
            first_clr = 0;
            colors = 0;
            csize = 0;
        }
        if data.len() < 18 + idlen + 2 * colors as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 18 + idlen;
        let fmt = match bpp {
            8 => if (compr & !8) == 3 { 8 } else { 11 },
            15 | 16 => rustmpeg_util::av_pix_fmt_from_name("rgb555le").unwrap_or(-1),
            24 => 2,
            32 => rustmpeg_util::av_pix_fmt_from_name("bgra").unwrap_or(-1),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if colors != 0 && (colors + first_clr) > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let depth = ((bpp + 1) >> 3) as usize;
        let img_row = w as usize * depth;
        let interleave: usize = if flags & 0x40 != 0 { 2 } else if flags & 0x80 != 0 { 4 } else { 1 };
        // row order mapping: physical line k in file -> storage row
        // advance_line cycles: line starts at dst base (top or bottom per flags)
        let top_to_bottom = flags & 0x20 != 0;
        let _ = interleave;
        let mut out = vec![0u8; img_row * h as usize];
        let mut palette = vec![0u8; 1024];
        if colors != 0 {
            let pal_sample = match csize {
                32 => 4,
                24 => 3,
                15 | 16 => 2,
                _ => return Err(AVERROR_INVALIDDATA),
            };
            let pal_size = colors as usize * pal_sample;
            if fmt != 11 {
                pos += pal_size;
            } else {
                if data.len() - pos < pal_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                for t in 0..colors as usize {
                    let idx = (first_clr as usize + t) * 4;
                    let v: u32 = match pal_sample {
                        4 => {
                            let v = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                            pos += 4;
                            v
                        }
                        3 => {
                            let v = 0xFF00_0000 | (data[pos] as u32) | ((data[pos + 1] as u32) << 8) | ((data[pos + 2] as u32) << 16);
                            pos += 3;
                            v
                        }
                        _ => {
                            let v0 = u16::from_le_bytes([data[pos], data[pos + 1]]) as u32;
                            pos += 2;
                            let mut v = ((v0 & 0x7C00) << 9) | ((v0 & 0x03E0) << 6) | ((v0 & 0x001F) << 3);
                            v |= (v & 0xE0E0E0) >> 5;
                            0xFF00_0000 | v
                        }
                    };
                    palette[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        // decode rows in file order into storage rows
        let row_of = |file_row: usize| -> usize {
            // C: dst starts bottom (unless TOPTOBOTTOM); advance steps by stride*interleave wrapping.
            let base = if top_to_bottom { 0 } else { h as usize - 1 };
            let mut rows: Vec<usize> = Vec::new();
            let mut cur = base as i64;
            let step = (if top_to_bottom { 1 } else { -1 }) * interleave as i64;
            for _ in 0..h as usize {
                let r = cur.rem_euclid(h as i64) as usize;
                rows.push(r);
                cur += step;
            }
            rows[file_row]
        };
        if compr & 8 != 0 {
            // RLE
            let total = (w * h) as usize;
            let mut filled = 0usize;
            let mut x = 0usize;
            let mut file_row = 0usize;
            while filled < total {
                if pos >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let typ = data[pos];
                pos += 1;
                let mut count = ((typ & 0x7F) + 1) as usize;
                let is_rle = typ & 0x80 != 0;
                if !is_rle {
                    while count > 0 {
                        let n = count.min(w as usize - x);
                        if data.len() - pos < n * depth {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let srow = row_of(file_row);
                        out[srow * img_row + x * depth..srow * img_row + x * depth + n * depth]
                            .copy_from_slice(&data[pos..pos + n * depth]);
                        pos += n * depth;
                        count -= n;
                        x += n;
                        filled += n;
                        if x == w as usize {
                            x = 0;
                            file_row += 1;
                        }
                    }
                } else {
                    if data.len() - pos < depth {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let pix = data[pos..pos + depth].to_vec();
                    pos += depth;
                    while count > 0 {
                        let n = count.min(w as usize - x);
                        let srow = row_of(file_row);
                        for k in 0..n {
                            out[srow * img_row + (x + k) * depth..srow * img_row + (x + k) * depth + depth].copy_from_slice(&pix);
                        }
                        count -= n;
                        x += n;
                        filled += n;
                        if x == w as usize {
                            x = 0;
                            file_row += 1;
                        }
                    }
                }
            }
        } else {
            if data.len() - pos < img_row * h as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            for file_row in 0..h as usize {
                let srow = row_of(file_row);
                out[srow * img_row..srow * img_row + img_row].copy_from_slice(&data[pos..pos + img_row]);
                pos += img_row;
            }
        }
        if flags & 0x10 != 0 {
            // TGA_RIGHTTOLEFT: horizontal flip per row
            for row in 0..h as usize {
                let base = row * img_row;
                for x in 0..(w as usize / 2) {
                    let a = base + x * depth;
                    let b = base + (w as usize - x - 1) * depth;
                    for k in 0..depth {
                        out.swap(a + k, b + k);
                    }
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        if fmt == 11 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
            frame.linesize[1] = 1024;
        }
        frame.linesize[0] = img_row as i32;
        Ok(frame)
    }
}

impl Decoder for TargaDecoder {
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
        AV_CODEC_ID_TARGA
    }
    fn name(&self) -> &'static str {
        "targa"
    }
}
