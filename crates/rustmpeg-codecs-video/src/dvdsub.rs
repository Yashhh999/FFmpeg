//! DVD subtitle decoder - port of dvdsubdec.c (release/9.1).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVD_SUBTITLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn rb16(d: &[u8], o: usize) -> i32 {
    ((d[o] as i32) << 8) | d[o + 1] as i32
}
fn rb32(d: &[u8], o: usize) -> i64 {
    ((d[o] as i64) << 24) | ((d[o + 1] as i64) << 16) | ((d[o + 2] as i64) << 8) | d[o + 3] as i64
}

fn decode_run_2bit(gb: &mut GetBitContext) -> (i32, i32) {
    let mut v: u32 = 0;
    let mut t: u32 = 1;
    while v < t && t <= 0x40 {
        v = (v << 4) | gb.get_bits(4);
        t <<= 2;
    }
    let color = (v & 3) as i32;
    if v < 4 {
        (i32::MAX, color)
    } else {
        ((v >> 2) as i32, color)
    }
}

fn decode_run_8bit(gb: &mut GetBitContext) -> (i32, i32) {
    let has_run = gb.get_bits(1) != 0;
    let nbits = 2 + 6 * gb.get_bits(1) as i32;
    let color = gb.get_bits(nbits) as i32;
    if has_run {
        if gb.get_bits(1) != 0 {
            let mut len = gb.get_bits(7) as i32;
            if len == 0 {
                len = i32::MAX;
            } else {
                len += 9;
            }
            (len, color)
        } else {
            (gb.get_bits(3) as i32 + 2, color)
        }
    } else {
        (1, color)
    }
}

fn decode_rle(bitmap: &mut [u8], linesize: usize, w: i32, h: i32, buf: &[u8], start: usize, is_8bit: bool) -> Result<(), i32> {
    if start >= buf.len() || w <= 0 || h <= 0 {
        return Err(-1);
    }
    let mut gb = GetBitContext::init_get_bits(&buf[start..]);
    let bit_len = ((buf.len() - start) * 8) as i32;
    let (mut x, mut y) = (0i32, 0i32);
    loop {
        if gb.get_bits_count() > bit_len {
            return Err(-1);
        }
        let (mut len, color) = if is_8bit {
            decode_run_8bit(&mut gb)
        } else {
            decode_run_2bit(&mut gb)
        };
        if len != i32::MAX && len > w - x {
            return Err(AVERROR_INVALIDDATA);
        }
        len = len.min(w - x);
        let row_off = (y as usize) * linesize + x as usize;
        for k in 0..len as usize {
            if row_off + k < bitmap.len() {
                bitmap[row_off + k] = color as u8;
            }
        }
        x += len;
        if x >= w {
            y += 1;
            if y >= h {
                break;
            }
            x = 0;
            gb.align_get_bits();
        }
    }
    Ok(())
}

#[derive(Debug)]
pub struct DvdSubDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    colormap: [u8; 4],
    alpha: [u8; 256],
}

impl Default for DvdSubDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            colormap: [0; 4],
            alpha: [0; 256],
        }
    }
}

impl DvdSubDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn guess_palette(&self, rgba: &mut [u32; 4]) {
        const LEVEL_MAP: [[u8; 4]; 4] = [
            [0xFF, 0, 0, 0],
            [0x00, 0xFF, 0, 0],
            [0x00, 0x80, 0xFF, 0],
            [0x00, 0x55, 0xAA, 0xFF],
        ];
        let mut color_used = [0u8; 16];
        let mut nb_opaque = 0;
        for i in 0..4 {
            if self.alpha[i] != 0 && color_used[self.colormap[i] as usize] == 0 {
                color_used[self.colormap[i] as usize] = 1;
                nb_opaque += 1;
            }
        }
        if nb_opaque == 0 {
            return;
        }
        color_used = [0; 16];
        let mut j = 0usize;
        for i in 0..4 {
            if self.alpha[i] != 0 {
                if color_used[self.colormap[i] as usize] == 0 {
                    let level = LEVEL_MAP[(nb_opaque - 1) as usize][j] as u32;
                    let r = (0xFFu32 * level) >> 8;
                    let g = (0xFFu32 * level) >> 8;
                    let b = (0xFFu32 * level) >> 8;
                    rgba[i] = b | (g << 8) | (r << 16) | (((self.alpha[i] as u32) * 17) << 24);
                    color_used[self.colormap[i] as usize] = (i + 1) as u8;
                    j += 1;
                } else {
                    let prev = rgba[(color_used[self.colormap[i] as usize] - 1) as usize];
                    rgba[i] = (prev & 0x00FF_FFFF) | (((self.alpha[i] as u32) * 17) << 24);
                }
            }
        }
    }

    fn crop_and_frame(&self, bitmap: &[u8], w: i32, h: i32, x1: i32, y1: i32, palette: &[u8]) -> AVFrame {
        // C find_smallest_bounding_rectangle trims fully transparent borders;
        // keep full rect here (pixels identical, dims may exceed C trimmed dims).
        let mut frame = AVFrame::new();
        frame.format = 11;
        frame.width = w;
        frame.height = h;
        frame.buf[0] = Some(AVBuffer::from_bytes(bitmap));
        frame.buf[1] = Some(AVBuffer::from_bytes(palette));
        frame.linesize[0] = w;
        frame.linesize[1] = 1024;
        let _ = (x1, y1);
        frame
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 10 {
            return Err(-1);
        }
        let (big_offsets, offset_size) = if rb16(data, 0) == 0 { (true, 4usize) } else { (false, 2usize) };
        let read_off = |o: usize| -> i64 {
            if big_offsets {
                rb32(data, o)
            } else {
                rb16(data, o) as i64
            }
        };
        let size = read_off(if big_offsets { 2 } else { 0 });
        let _ = size;
        let mut cmd_pos = read_off(if big_offsets { 6 } else { 2 }) as usize;
        if (cmd_pos as i64) > data.len() as i64 - 2 - offset_size as i64 {
            return Err(AVERROR_EAGAIN);
        }
        let mut result_frame: Option<AVFrame> = None;
        let mut is_8bit = false;
        let mut yuv_palette: Option<Vec<u8>> = None;
        let mut alpha256 = [0u8; 256];
        alpha256[..4].copy_from_slice(&self.alpha[..4]);
        while cmd_pos > 0 && cmd_pos < data.len().saturating_sub(2 + offset_size) {
            let date = rb16(data, cmd_pos);
            let next_cmd_pos = read_off(cmd_pos + 2) as usize;
            let mut pos = cmd_pos + 2 + offset_size;
            let (mut offset1, mut offset2) = (-1i64, -1i64);
            let (mut x1, mut y1, mut x2, mut y2) = (0i32, 0i32, 0i32, 0i32);
            let mut is_menu = false;
            let mut done_block = false;
            while pos < data.len() {
                let cmd = data[pos];
                pos += 1;
                match cmd {
                    0x00 => is_menu = true,
                    0x01 | 0x02 => {}
                    0x03 => {
                        if data.len() - pos < 2 {
                            return Err(-1);
                        }
                        self.colormap[3] = data[pos] >> 4;
                        self.colormap[2] = data[pos] & 0x0F;
                        self.colormap[1] = data[pos + 1] >> 4;
                        self.colormap[0] = data[pos + 1] & 0x0F;
                        pos += 2;
                    }
                    0x04 => {
                        if data.len() - pos < 2 {
                            return Err(-1);
                        }
                        self.alpha[3] = data[pos] >> 4;
                        self.alpha[2] = data[pos] & 0x0F;
                        self.alpha[1] = data[pos + 1] >> 4;
                        self.alpha[0] = data[pos + 1] & 0x0F;
                        pos += 2;
                    }
                    0x05 | 0x85 => {
                        if data.len() - pos < 6 {
                            return Err(-1);
                        }
                        x1 = ((data[pos] as i32) << 4) | (data[pos + 1] as i32 >> 4);
                        x2 = (((data[pos + 1] & 0x0F) as i32) << 8) | data[pos + 2] as i32;
                        y1 = ((data[pos + 3] as i32) << 4) | (data[pos + 4] as i32 >> 4);
                        y2 = (((data[pos + 4] & 0x0F) as i32) << 8) | data[pos + 5] as i32;
                        if cmd & 0x80 != 0 {
                            is_8bit = true;
                        }
                        pos += 6;
                    }
                    0x06 => {
                        if data.len() - pos < 4 {
                            return Err(-1);
                        }
                        offset1 = rb16(data, pos) as i64;
                        offset2 = rb16(data, pos + 2) as i64;
                        pos += 4;
                    }
                    0x86 => {
                        if data.len() - pos < 8 {
                            return Err(-1);
                        }
                        offset1 = rb32(data, pos);
                        offset2 = rb32(data, pos + 4);
                        pos += 8;
                    }
                    0x83 => {
                        if data.len() - pos < 768 {
                            return Err(-1);
                        }
                        yuv_palette = Some(data[pos..pos + 768].to_vec());
                        pos += 768;
                    }
                    0x84 => {
                        if data.len() - pos < 256 {
                            return Err(-1);
                        }
                        for i in 0..256 {
                            alpha256[i] = 0xFF - data[pos + i];
                        }
                        pos += 256;
                    }
                    0xFF => {
                        done_block = true;
                        break;
                    }
                    _ => {
                        done_block = true;
                        break;
                    }
                }
                let _ = is_menu;
                let _ = date;
                let _ = done_block;
            }
            if offset1 >= data.len() as i64 || offset2 >= data.len() as i64 {
                return Err(-1);
            }
            if offset1 >= 0 && offset2 >= 0 {
                let w = (x2 - x1 + 1).max(0);
                let h = (y2 - y1 + 1).max(0);
                if w > 0 && h > 1 {
                    let wu = w as usize;
                    let mut bitmap = vec![0u8; wu * h as usize];
                    decode_rle(&mut bitmap, wu * 2, w, (h + 1) / 2, data, offset1 as usize, is_8bit)?;
                    let mut second = vec![0u8; wu * h as usize];
                    decode_rle(&mut second, wu * 2, w, h / 2, data, offset2 as usize, is_8bit)?;
                    // interlace: even rows from first field into bitmap rows 0,2,..; odd rows from second
                    let mut merged = vec![0u8; wu * h as usize];
                    let hh = h as usize;
                    for row in 0..hh {
                        let src = if row % 2 == 0 { &bitmap } else { &second };
                        let srow = row / 2;
                        merged[row * wu..row * wu + wu].copy_from_slice(&src[srow * wu * 2..srow * wu * 2 + wu]);
                    }
                    let mut palette = vec![0u8; 1024];
                    if is_8bit {
                        let Some(yp) = &yuv_palette else {
                            return Err(-1);
                        };
                        for i in 0..256 {
                            let yv = yp[i * 3] as i32;
                            let cr = yp[i * 3 + 1] as i32 - 128;
                            let cb = yp[i * 3 + 2] as i32 - 128;
                            // YUV_TO_RGB CCIR BT601 limited
                            let r = ((yv as f32) + 1.596 * cr as f32).round().clamp(0.0, 255.0) as u32;
                            let g = ((yv as f32) - 0.813 * cr as f32 - 0.391 * cb as f32).round().clamp(0.0, 255.0) as u32;
                            let b = ((yv as f32) + 2.018 * cb as f32).round().clamp(0.0, 255.0) as u32;
                            let v = ((alpha256[i] as u32) << 24) | (r << 16) | (g << 8) | b;
                            palette[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    } else {
                        let mut rgba = [0u32; 4];
                        self.guess_palette(&mut rgba);
                        for i in 0..4 {
                            palette[i * 4..i * 4 + 4].copy_from_slice(&rgba[i].to_le_bytes());
                        }
                    }
                    result_frame = Some(self.crop_and_frame(&merged, w, h, x1, y1, &palette));
                }
            }
            if next_cmd_pos < cmd_pos {
                break;
            }
            if next_cmd_pos == cmd_pos {
                break;
            }
            cmd_pos = next_cmd_pos;
        }
        Ok(result_frame)
    }
}

impl Decoder for DvdSubDecoder {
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
                match self.decode(pkt.data()) {
                    Ok(Some(f)) => {
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(None) => Ok(()),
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DVD_SUBTITLE
    }
    fn name(&self) -> &'static str {
        "dvdsub"
    }
}
