//! Bethesda VID video decoder - port of bethsoftvideo.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BETHSOFTVID;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug)]
pub struct BethsoftDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    frame_data: Vec<u8>,
    palette: [u8; 1024],
}

impl Default for BethsoftDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            frame_data: Vec::new(),
            palette: [0; 1024],
        }
    }
}

impl BethsoftDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn set_palette(&mut self, data: &[u8], pos: &mut usize) -> Result<(), i32> {
        if data.len() - *pos < 256 * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        for a in 0..256 {
            let be24 = ((data[*pos] as u32) << 16) | ((data[*pos + 1] as u32) << 8) | data[*pos + 2] as u32;
            *pos += 3;
            let mut v = 0xFF00_0000u32 | be24 * 4;
            v |= (v >> 6) & 0x30303;
            self.palette[a * 4..a * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    fn decode(&mut self, pkt: &AVPacket) -> Result<Option<AVFrame>, i32> {
        let data = pkt.data();
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let block_type = data[0] as i32;
        if !(1..=4).contains(&block_type) {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = self.width;
        let height = self.height;
        if self.frame_data.len() != (width * height) as usize {
            self.frame_data = vec![0u8; (width * height) as usize];
        }
        // packet palette side data (type 5) - AVPacket side_data not modeled
        // in this crate path; palette blocks carry it inline instead.
        let mut pos = 1usize;
        if block_type == 1 {
            // PALETTE_BLOCK
            self.set_palette(data, &mut pos)?;
            return Ok(None);
        }
        let mut dst_off: usize = 0;
        if block_type == 3 {
            // VIDEO_YOFF_P_FRAME
            if data.len() < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            let yoffset = u16::from_le_bytes([data[pos], data[pos + 1]]) as i32;
            pos += 2;
            if yoffset >= height {
                return Err(AVERROR_INVALIDDATA);
            }
            dst_off = (yoffset * width) as usize;
        }
        let frame_end = self.frame_data.len();
        let get_byte = |data: &[u8], pos: &mut usize| -> i32 {
            if *pos < data.len() {
                let v = data[*pos] as i32;
                *pos += 1;
                v
            } else {
                0
            }
        };
        let mut remaining = width as i64;
        let mut done = false;
        while !done {
            let code = get_byte(data, &mut pos);
            if code == 0 {
                break;
            }
            let mut length = (code & 0x7F) as i64;
            while length > remaining {
                if code < 0x80 {
                    for _ in 0..remaining {
                        if pos < data.len() && dst_off < frame_end {
                            self.frame_data[dst_off] = data[pos];
                            pos += 1;
                            dst_off += 1;
                        }
                    }
                } else if block_type == 4 {
                    let v = if pos < data.len() { data[pos] } else { 0 };
                    for _ in 0..remaining {
                        if dst_off < frame_end {
                            self.frame_data[dst_off] = v;
                            dst_off += 1;
                        }
                    }
                }
                length -= remaining;
                remaining = width as i64;
                if dst_off >= frame_end {
                    done = true;
                    break;
                }
                // wrap: dst_off already advanced by remaining bytes; C adds
                // remaining+wrap where wrap = linesize-width (0 for tight).
                // Tight buffers: next line start = dst_off (already there).
            }
            if done {
                break;
            }
            if code < 0x80 {
                for _ in 0..length {
                    if pos < data.len() && dst_off < frame_end {
                        self.frame_data[dst_off] = data[pos];
                        pos += 1;
                        dst_off += 1;
                    }
                }
            } else if block_type == 4 {
                let v = get_byte(data, &mut pos) as u8;
                for _ in 0..length {
                    if dst_off < frame_end {
                        self.frame_data[dst_off] = v;
                        dst_off += 1;
                    }
                }
            }
            remaining -= length;
            if remaining < 0 {
                remaining = 0;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 11; // PAL8
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.frame_data));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
        frame.linesize[0] = width;
        frame.linesize[1] = 1024;
        Ok(Some(frame))
    }
}

impl Decoder for BethsoftDecoder {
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
        AV_CODEC_ID_BETHSOFTVID
    }
    fn name(&self) -> &'static str {
        "bethsoftvid"
    }
}
