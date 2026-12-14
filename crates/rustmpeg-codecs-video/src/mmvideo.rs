//! American Laser Games MM Video decoder - port of mmvideo.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MMVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug)]
pub struct MmVideoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    frame_data: Vec<u8>,
    palette: [u8; 1024],
}

impl Default for MmVideoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            
            palette: [0; 1024],
            frame_data: Vec::new(),
            
        }
    }
}

impl MmVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_intra(&mut self, data: &[u8], mut pos: usize, half_horiz: bool, half_vert: bool) -> Result<(), i32> {
        let width = self.width;
        let height = self.height;
        let (mut x, mut y) = (0i32, 0i32);
        while pos < data.len() {
            if y >= height {
                return Ok(());
            }
            let mut color = data[pos] as i32;
            pos += 1;
            let mut run_length: i32;
            if color & 0x80 != 0 {
                run_length = 1;
            } else {
                run_length = (color & 0x7F) + 2;
                if pos >= data.len() {
                    break;
                }
                color = data[pos] as i32;
                pos += 1;
            }
            if half_horiz {
                run_length *= 2;
            }
            if run_length > width - x {
                return Err(AVERROR_INVALIDDATA);
            }
            if color != 0 {
                let off = (y * width + x) as usize;
                self.frame_data[off..off + run_length as usize].fill(color as u8);
                if half_vert && y + half_vert as i32 + 1 < height + 1 && y + 1 < height {
                    let off2 = ((y + 1) * width + x) as usize;
                    self.frame_data[off2..off2 + run_length as usize].fill(color as u8);
                }
            }
            x += run_length;
            if x >= width {
                x = 0;
                y += 1 + half_vert as i32;
            }
        }
        Ok(())
    }

    fn decode_inter(&mut self, data: &[u8], half_horiz: bool, half_vert: bool) -> Result<(), i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let data_off = u16::from_le_bytes([data[0], data[1]]) as usize;
        if data.len() < data_off {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = self.width;
        let height = self.height;
        let mut pos = 2usize;
        let mut dpos = data_off;
        let mut y: i32 = 0;
        while pos < dpos {
            if pos + 1 >= data.len() {
                break;
            }
            let mut length = data[pos] as i32;
            pos += 1;
            let mut x = data[pos] as i32 + ((length & 0x80) << 1);
            pos += 1;
            length &= 0x7F;
            if length == 0 {
                y += x;
                continue;
            }
            if y + half_vert as i32 >= height {
                return Ok(());
            }
            for _ in 0..length {
                if pos >= data.len() {
                    break;
                }
                let replace_array = data[pos];
                pos += 1;
                for j in 0..8 {
                    let replace = (replace_array >> (7 - j)) & 1;
                    if x + half_horiz as i32 >= width {
                        break;
                    }
                    if replace != 0 {
                        if dpos >= data.len() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let color = data[dpos];
                        dpos += 1;
                        let off = (y * width + x) as usize;
                        self.frame_data[off] = color;
                        if half_horiz {
                            self.frame_data[off + 1] = color;
                        }
                        if half_vert {
                            let off2 = ((y + 1) * width + x) as usize;
                            self.frame_data[off2] = color;
                            if half_horiz {
                                self.frame_data[off2 + 1] = color;
                            }
                        }
                    }
                    x += 1 + half_horiz as i32;
                }
            }
            y += 1 + half_vert as i32;
        }
        Ok(())
    }

    fn decode(&mut self, pkt: &AVPacket) -> Result<Option<AVFrame>, i32> {
        let data = pkt.data();
        if data.len() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ty = u16::from_le_bytes([data[0], data[1]]);
        let body = &data[6..];
        if self.frame_data.len() != (self.width * self.height) as usize {
            self.frame_data = vec![0u8; (self.width * self.height) as usize];
        }
        match ty {
            0x2 => {
                // RAW
                if body.len() < (self.width * self.height) as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                let n = self.frame_data.len();
                self.frame_data.copy_from_slice(&body[..n]);
            }
            0x31 => {
                // PALETTE (no frame output)
                if body.len() >= 4 {
                    let start = u16::from_le_bytes([body[0], body[1]]) as usize;
                    let count = u16::from_le_bytes([body[2], body[3]]) as usize;
                    let mut p = 4usize;
                    for i in 0..count {
                        let be24 = ((body[p] as u32) << 16) | ((body[p + 1] as u32) << 8) | body[p + 2] as u32;
                        p += 3;
                        let v = 0xFF00_0000u32 | (be24 << 2);
                        let idx = (start + i) & 0xFF;
                        self.palette[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                return Ok(None);
            }
            0x8 => self.decode_intra(body, 0, false, false)?,
            0xC => self.decode_intra(body, 0, true, false)?,
            0xE => self.decode_intra(body, 0, true, true)?,
            0x5 => self.decode_inter(body, false, false)?,
            0xD => self.decode_inter(body, true, false)?,
            0xF => self.decode_inter(body, true, true)?,
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 11; // PAL8
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.frame_data));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
        frame.linesize[0] = self.width;
        frame.linesize[1] = 1024;
        Ok(Some(frame))
    }
}

impl Decoder for MmVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width == 0 || par.height == 0 || par.width & 1 != 0 || par.height & 1 != 0 {
            return Err(-22);
        }
        self.width = par.width;
        self.height = par.height;
        self.frame_data = vec![0u8; (par.width * par.height) as usize];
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
                if let Some(f) = self.decode(pkt)? {
                    self.queue.push_back(f);
                }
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
        AV_CODEC_ID_MMVIDEO
    }
    fn name(&self) -> &'static str {
        "mmvideo"
    }
}
