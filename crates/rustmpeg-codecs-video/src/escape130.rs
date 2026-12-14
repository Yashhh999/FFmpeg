//! Escape 130 video decoder (escape130.c), clean-room port.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ESCAPE130;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const OFFSET_TABLE: [i32; 4] = [2, 4, 10, 20];
const SIGN_TABLE: [[i32; 4]; 64] = [
    [0, 0, 0, 0],
    [-1, 1, 0, 0],
    [1, -1, 0, 0],
    [-1, 0, 1, 0],
    [-1, 1, 1, 0],
    [0, -1, 1, 0],
    [1, -1, 1, 0],
    [-1, -1, 1, 0],
    [1, 0, -1, 0],
    [0, 1, -1, 0],
    [1, 1, -1, 0],
    [-1, 1, -1, 0],
    [1, -1, -1, 0],
    [-1, 0, 0, 1],
    [-1, 1, 0, 1],
    [0, -1, 0, 1],
    [0, 0, 0, 0],
    [1, -1, 0, 1],
    [-1, -1, 0, 1],
    [-1, 0, 1, 1],
    [-1, 1, 1, 1],
    [0, -1, 1, 1],
    [1, -1, 1, 1],
    [-1, -1, 1, 1],
    [0, 0, -1, 1],
    [1, 0, -1, 1],
    [-1, 0, -1, 1],
    [0, 1, -1, 1],
    [1, 1, -1, 1],
    [-1, 1, -1, 1],
    [0, -1, -1, 1],
    [1, -1, -1, 1],
    [0, 0, 0, 0],
    [-1, -1, -1, 1],
    [1, 0, 0, -1],
    [0, 1, 0, -1],
    [1, 1, 0, -1],
    [-1, 1, 0, -1],
    [1, -1, 0, -1],
    [0, 0, 1, -1],
    [1, 0, 1, -1],
    [-1, 0, 1, -1],
    [0, 1, 1, -1],
    [1, 1, 1, -1],
    [-1, 1, 1, -1],
    [0, -1, 1, -1],
    [1, -1, 1, -1],
    [-1, -1, 1, -1],
    [0, 0, 0, 0],
    [1, 0, -1, -1],
    [0, 1, -1, -1],
    [1, 1, -1, -1],
    [-1, 1, -1, -1],
    [1, -1, -1, -1],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
];
const LUMA_ADJUST: [i32; 8] = [-4, -3, -2, -1, 1, 2, 3, 4];
const CHROMA_ADJUST: [[i32; 8]; 2] = [
    [1, 1, 0, -1, -1, -1, 0, 1],
    [0, 1, 1, 1, 0, -1, -1, -1],
];
const CHROMA_VALS: [u8; 32] = [
    20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100, 106, 112, 116, 120, 124,
    128, 132, 136, 140, 144, 150, 156, 164, 172, 180, 188, 196, 204, 212, 220, 228,
];

pub struct Escape130Decoder {
    width: usize,
    height: usize,
    old_y_avg: Vec<u8>,
    buf1: Vec<u8>,
    buf2: Vec<u8>,
    // plane offsets within buf: Y at 0, U at w*h, V at w*h + w*h/4
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Escape130Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Escape130Decoder {
    pub fn new() -> Self {
        Escape130Decoder {
            width: 0,
            height: 0,
            old_y_avg: Vec::new(),
            buf1: Vec::new(),
            buf2: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn decode_skip_count(gb: &mut GetBitContext) -> Result<i32, i32> {
        if gb.bits_left() < 1 + 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_bits_le(1) != 0 {
            return Ok(0);
        }
        let v = gb.get_bits_le(3) as i32;
        if v != 0 {
            return Ok(v);
        }
        let v = gb.get_bits_le(8) as i32;
        if v != 0 {
            return Ok(v + 7);
        }
        let v = gb.get_bits_le(15) as i32;
        if v != 0 {
            return Ok(v + 262);
        }
        Err(AVERROR_INVALIDDATA)
    }

    fn decode(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() <= 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width;
        let h = self.height;
        let ysize = w * h;
        let csize = ysize / 4;
        let linesize_y = w;
        let linesize_c = w / 2;
        // work on copies of pointers via indices into buf1 (new) / buf2 (old)
        let mut gb = GetBitContext::init_get_bits(data);
        gb.skip_bits(16 * 8);

        let total_blocks = w * h / 4;
        let mut y = [0u32; 4];
        let mut cb: u32 = 0x10;
        let mut cr: u32 = 0x10;
        let mut skip: i32 = -1;
        let mut y_avg: i32 = 0;

        let old_y_avg_snapshot = self.old_y_avg.clone();
        let mut ya_idx = 0usize;
        // offsets into old/new buffers
        let mut old_y_off = 0usize;
        let mut new_y_off = 0usize;
        let mut old_cb_off = ysize;
        let mut new_cb_off = ysize;
        let mut old_cr_off = ysize + csize;
        let mut new_cr_off = ysize + csize;
        let mut block_x = 0usize;

        for _ in 0..total_blocks {
            if skip == -1 {
                skip = Self::decode_skip_count(&mut gb)?;
            }
            if skip != 0 {
                y[0] = self.buf2[old_y_off] as u32;
                y[1] = self.buf2[old_y_off + 1] as u32;
                y[2] = self.buf2[old_y_off + linesize_y] as u32;
                y[3] = self.buf2[old_y_off + linesize_y + 1] as u32;
                y_avg = old_y_avg_snapshot[ya_idx] as i32;
                cb = self.buf2[old_cb_off] as u32;
                cr = self.buf2[old_cr_off] as u32;
            } else {
                if gb.get_bits_le(1) != 0 {
                    let sign_selector = gb.get_bits_le(6) as usize;
                    let difference_selector = gb.get_bits_le(2) as usize;
                    y_avg = 2 * gb.get_bits_le(5) as i32;
                    for i in 0..4 {
                        let v = y_avg + OFFSET_TABLE[difference_selector] * SIGN_TABLE[sign_selector][i];
                        y[i] = v.clamp(0, 63) as u32;
                    }
                } else if gb.get_bits_le(1) != 0 {
                    if gb.get_bits_le(1) != 0 {
                        y_avg = gb.get_bits_le(6) as i32;
                    } else {
                        let adjust_index = gb.get_bits_le(3) as usize;
                        y_avg = (y_avg + LUMA_ADJUST[adjust_index]) & 63;
                    }
                    for i in 0..4 {
                        y[i] = y_avg as u32;
                    }
                }
                if gb.get_bits_le(1) != 0 {
                    if gb.get_bits_le(1) != 0 {
                        cb = gb.get_bits_le(5);
                        cr = gb.get_bits_le(5);
                    } else {
                        let adjust_index = gb.get_bits_le(3) as usize;
                        cb = (cb as i32 + CHROMA_ADJUST[0][adjust_index]) as u32 & 31;
                        cr = (cr as i32 + CHROMA_ADJUST[1][adjust_index]) as u32 & 31;
                    }
                }
            }
            self.old_y_avg[ya_idx] = y_avg as u8;
            ya_idx += 1;

            self.buf1[new_y_off] = y[0] as u8;
            self.buf1[new_y_off + 1] = y[1] as u8;
            self.buf1[new_y_off + linesize_y] = y[2] as u8;
            self.buf1[new_y_off + linesize_y + 1] = y[3] as u8;
            self.buf1[new_cb_off] = cb as u8;
            self.buf1[new_cr_off] = cr as u8;

            old_y_off += 2;
            old_cb_off += 1;
            old_cr_off += 1;
            new_y_off += 2;
            new_cb_off += 1;
            new_cr_off += 1;
            block_x += 1;
            if block_x * 2 == w {
                block_x = 0;
                old_y_off += linesize_y * 2 - w;
                old_cb_off += linesize_c - w / 2;
                old_cr_off += linesize_c - w / 2;
                new_y_off += linesize_y * 2 - w;
                new_cb_off += linesize_c - w / 2;
                new_cr_off += linesize_c - w / 2;
            }
            skip -= 1;
        }

        // output planes
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        frame.width = w as i32;
        frame.height = h as i32;
        let mut plane_y = vec![0u8; ysize];
        for i in 0..ysize {
            plane_y[i] = ((self.buf1[i] as u32) << 2) as u8;
        }
        let mut plane_u = vec![0u8; csize];
        let mut plane_v = vec![0u8; csize];
        for i in 0..csize {
            plane_u[i] = CHROMA_VALS[(self.buf1[ysize + i] & 31) as usize];
            plane_v[i] = CHROMA_VALS[(self.buf1[ysize + csize + i] & 31) as usize];
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane_y));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&plane_u));
        frame.linesize[1] = (w / 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&plane_v));
        frame.linesize[2] = (w / 2) as i32;
        self.queue.push_back(frame);

        std::mem::swap(&mut self.buf1, &mut self.buf2);
        Ok(())
    }
}

impl Decoder for Escape130Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if (par.width & 1) != 0 || (par.height & 1) != 0 || par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        let ysize = self.width * self.height;
        let csize = ysize / 4;
        self.old_y_avg = vec![0u8; csize];
        self.buf1 = vec![0u8; ysize + 2 * csize];
        self.buf2 = vec![0u8; ysize + 2 * csize];
        for v in self.buf2[ysize..ysize + csize].iter_mut() {
            *v = 0x10;
        }
        for v in self.buf2[ysize + csize..].iter_mut() {
            *v = 0x10;
        }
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
                let data = pkt.data().to_vec();
                self.decode(&data)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ESCAPE130
    }

    fn name(&self) -> &'static str {
        "escape130"
    }
}
