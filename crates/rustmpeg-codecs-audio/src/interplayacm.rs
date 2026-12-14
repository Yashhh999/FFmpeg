//! Interplay ACM decoder (interplayacm.c), clean-room port.
//!
//! Little-endian bitstream; packets are buffered until a full block
//! (`max_framesize` bytes) is available, leftover bits carry over via `skip`.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INTERPLAY_ACM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MAP_1BIT: [i32; 2] = [-1, 1];
const MAP_2BIT_NEAR: [i32; 4] = [-2, -1, 1, 2];
const MAP_2BIT_FAR: [i32; 4] = [-3, -2, 2, 3];
const MAP_3BIT: [i32; 8] = [-4, -3, -2, -1, 1, 2, 3, 4];

fn mul_tables() -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut m3x3 = vec![0i32; 27];
    for x3 in 0..3 {
        for x2 in 0..3 {
            for x1 in 0..3 {
                m3x3[x1 + x2 * 3 + x3 * 9] = (x1 + (x2 << 4) + (x3 << 8)) as i32;
            }
        }
    }
    let mut m3x5 = vec![0i32; 125];
    for x3 in 0..5 {
        for x2 in 0..5 {
            for x1 in 0..5 {
                m3x5[x1 + x2 * 5 + x3 * 25] = (x1 + (x2 << 4) + (x3 << 8)) as i32;
            }
        }
    }
    let mut m2x11 = vec![0i32; 121];
    for x2 in 0..11 {
        for x1 in 0..11 {
            m2x11[x1 + x2 * 11] = (x1 + (x2 << 4)) as i32;
        }
    }
    (m3x3, m3x5, m2x11)
}

pub struct InterplayAcmDecoder {
    channels: usize,
    level: usize,
    rows: usize,
    cols: usize,
    block_len: usize,
    max_framesize: usize,
    max_samples: u64,
    bitstream: Vec<u8>,
    bitstream_size: usize,
    bitstream_index: usize,
    skip: i32,
    block: Vec<i32>,
    wrapbuf: Vec<i32>,
    midbuf: Vec<i32>, // 0x10000 entries, index biased by 0x8000 like C
    mul_3x3: Vec<i32>,
    mul_3x5: Vec<i32>,
    mul_2x11: Vec<i32>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    sample_rate: i32,
}

impl Default for InterplayAcmDecoder {
    fn default() -> Self {
        Self::new()
    }
}

const MID_OFF: i32 = 0x8000;

impl InterplayAcmDecoder {
    pub fn new() -> Self {
        InterplayAcmDecoder {
            channels: 0, level: 0, rows: 0, cols: 0, block_len: 0,
            max_framesize: 0, max_samples: 0,
            bitstream: Vec::new(), bitstream_size: 0, bitstream_index: 0, skip: 0,
            block: Vec::new(), wrapbuf: Vec::new(), midbuf: Vec::new(),
            mul_3x3: Vec::new(), mul_3x5: Vec::new(), mul_2x11: Vec::new(),
            queue: VecDeque::new(), flushed: false, opened: false, sample_rate: 0,
        }
    }

    fn set_pos(&mut self, r: usize, c: usize, idx: i32) {
        let pos = ((r << self.level) + c) as usize;
        self.block[pos] = self.midbuf[(idx + MID_OFF) as usize];
    }

    fn fill_zero(&mut self, col: usize) -> Result<(), i32> {
        for i in 0..self.rows {
            self.set_pos(i, col, 0);
        }
        Ok(())
    }

    fn fill_linear(&mut self, gb: &mut GetBitContext, ind: usize, col: usize) -> Result<(), i32> {
        let middle = 1i32 << (ind - 1);
        for i in 0..self.rows {
            let b = gb.get_bits_le(ind as i32) as i32;
            self.set_pos(i, col, b - middle);
        }
        Ok(())
    }

    fn fill_k13(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
                i += 1;
                if i >= self.rows {
                    break;
                }
                self.set_pos(i, col, 0);
            } else {
                let b2 = gb.get_bits_le(1);
                if b2 == 0 {
                    self.set_pos(i, col, 0);
                } else {
                    let b3 = gb.get_bits_le(1) as usize;
                    self.set_pos(i, col, MAP_1BIT[b3]);
                }
            }
            i += 1;
        }
        Ok(())
    }

    fn fill_k12(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        for i in 0..self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
            } else {
                let b2 = gb.get_bits_le(1) as usize;
                self.set_pos(i, col, MAP_1BIT[b2]);
            }
        }
        Ok(())
    }

    fn fill_pair(&mut self, gb: &mut GetBitContext, col: usize, mode: u8) -> Result<(), i32> {
        // k24 (mode 0), k23 (mode 1): first bit 0 -> two zeros (k24) or one (k23)
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
                if mode == 0 {
                    i += 1;
                    if i >= self.rows {
                        break;
                    }
                    self.set_pos(i, col, 0);
                }
            } else if mode == 0 {
                let b2 = gb.get_bits_le(1);
                if b2 == 0 {
                    self.set_pos(i, col, 0);
                } else {
                    let b3 = gb.get_bits_le(2) as usize;
                    self.set_pos(i, col, MAP_2BIT_NEAR[b3]);
                }
            } else {
                let b2 = gb.get_bits_le(2) as usize;
                self.set_pos(i, col, MAP_2BIT_NEAR[b2]);
            }
            i += 1;
        }
        Ok(())
    }

    fn fill_k35(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
                i += 1;
                if i >= self.rows {
                    break;
                }
                self.set_pos(i, col, 0);
            } else {
                let b2 = gb.get_bits_le(1);
                if b2 == 0 {
                    self.set_pos(i, col, 0);
                } else {
                    let b3 = gb.get_bits_le(1);
                    if b3 == 0 {
                        let b4 = gb.get_bits_le(1) as usize;
                        self.set_pos(i, col, MAP_1BIT[b4]);
                    } else {
                        let b4 = gb.get_bits_le(2) as usize;
                        self.set_pos(i, col, MAP_2BIT_FAR[b4]);
                    }
                }
            }
            i += 1;
        }
        Ok(())
    }

    fn fill_k34(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        for i in 0..self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
            } else {
                let b2 = gb.get_bits_le(1);
                if b2 == 0 {
                    let b3 = gb.get_bits_le(1) as usize;
                    self.set_pos(i, col, MAP_1BIT[b3]);
                } else {
                    let b3 = gb.get_bits_le(2) as usize;
                    self.set_pos(i, col, MAP_2BIT_FAR[b3]);
                }
            }
        }
        Ok(())
    }

    fn fill_k45(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
                i += 1;
                if i >= self.rows {
                    break;
                }
                self.set_pos(i, col, 0);
            } else {
                let b2 = gb.get_bits_le(1);
                if b2 == 0 {
                    self.set_pos(i, col, 0);
                } else {
                    let b3 = gb.get_bits_le(3) as usize;
                    self.set_pos(i, col, MAP_3BIT[b3]);
                }
            }
            i += 1;
        }
        Ok(())
    }

    fn fill_k44(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        for i in 0..self.rows {
            let b = gb.get_bits_le(1);
            if b == 0 {
                self.set_pos(i, col, 0);
            } else {
                let b2 = gb.get_bits_le(3) as usize;
                self.set_pos(i, col, MAP_3BIT[b2]);
            }
        }
        Ok(())
    }

    fn fill_t15(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(5) as usize;
            if b > 26 {
                return Err(AVERROR_INVALIDDATA);
            }
            let m = self.mul_3x3[b];
            let n1 = (m & 0xF) - 1;
            let n2 = ((m >> 4) & 0xF) - 1;
            let n3 = ((m >> 8) & 0xF) - 1;
            self.set_pos(i, col, n1);
            i += 1;
            if i >= self.rows {
                break;
            }
            self.set_pos(i, col, n2);
            i += 1;
            if i >= self.rows {
                break;
            }
            self.set_pos(i, col, n3);
            i += 1;
        }
        Ok(())
    }

    fn fill_t27(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(7) as usize;
            if b > 124 {
                return Err(AVERROR_INVALIDDATA);
            }
            let m = self.mul_3x5[b];
            let n1 = (m & 0xF) - 2;
            let n2 = ((m >> 4) & 0xF) - 2;
            let n3 = ((m >> 8) & 0xF) - 2;
            self.set_pos(i, col, n1);
            i += 1;
            if i >= self.rows {
                break;
            }
            self.set_pos(i, col, n2);
            i += 1;
            if i >= self.rows {
                break;
            }
            self.set_pos(i, col, n3);
            i += 1;
        }
        Ok(())
    }

    fn fill_t37(&mut self, gb: &mut GetBitContext, col: usize) -> Result<(), i32> {
        let mut i = 0usize;
        while i < self.rows {
            let b = gb.get_bits_le(7) as usize;
            if b > 120 {
                return Err(AVERROR_INVALIDDATA);
            }
            let m = self.mul_2x11[b];
            let n1 = (m & 0xF) - 5;
            let n2 = ((m >> 4) & 0xF) - 5;
            self.set_pos(i, col, n1);
            i += 1;
            if i >= self.rows {
                break;
            }
            self.set_pos(i, col, n2);
            i += 1;
        }
        Ok(())
    }

    fn fill_block(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.bits_left() < (self.cols * 5) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        for col in 0..self.cols {
            let ind = gb.get_bits_le(5) as usize;
            match ind {
                0 => self.fill_zero(col)?,
                1 | 2 | 28 | 30 | 31 => return Err(AVERROR_INVALIDDATA),
                3..=16 => self.fill_linear(gb, ind, col)?,
                17 => self.fill_k13(gb, col)?,
                18 => self.fill_k12(gb, col)?,
                19 => self.fill_t15(gb, col)?,
                20 => self.fill_pair(gb, col, 0)?,
                21 => self.fill_pair(gb, col, 1)?,
                22 => self.fill_t27(gb, col)?,
                23 => self.fill_k35(gb, col)?,
                24 => self.fill_k34(gb, col)?,
                25 => return Err(AVERROR_INVALIDDATA),
                26 => self.fill_k45(gb, col)?,
                27 => self.fill_k44(gb, col)?,
                29 => self.fill_t37(gb, col)?,
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        Ok(())
    }

    fn juggle(wrapbuf: &mut [i32], block: &mut [i32], sub_len: usize, sub_count: usize) {
        for i in 0..sub_len {
            let mut p = i;
            let mut r0 = wrapbuf[2 * i];
            let mut r1 = wrapbuf[2 * i + 1];
            for _ in 0..sub_count / 2 {
                let r2 = block[p];
                block[p] = r1.wrapping_mul(2).wrapping_add(r0.wrapping_add(r2));
                p += sub_len;
                let r3 = block[p];
                block[p] = r2.wrapping_mul(2).wrapping_sub(r1.wrapping_add(r3));
                p += sub_len;
                r0 = r2;
                r1 = r3;
            }
            wrapbuf[2 * i] = r0;
            wrapbuf[2 * i + 1] = r1;
        }
    }

    fn juggle_block(&mut self) {
        if self.level == 0 {
            return;
        }
        let step_subcount = if self.level > 9 { 1 } else { (2048 >> self.level) - 2 };
        let mut todo_count = self.rows;
        let mut block_off = 0usize;
        loop {
            let mut sub_count = step_subcount.min(todo_count);
            let mut sub_len = self.cols / 2;
            sub_count *= 2;
            // wrapbuf cursor starts at 0 each outer iteration
            let mut wrap_off = 0usize;
            Self::juggle(&mut self.wrapbuf[wrap_off..], &mut self.block[block_off..], sub_len, sub_count);
            wrap_off += sub_len * 2;
            for i in 0..sub_count {
                self.block[block_off + i * sub_len] = self.block[block_off + i * sub_len].wrapping_add(1);
            }
            while sub_len > 1 {
                sub_len /= 2;
                sub_count *= 2;
                Self::juggle(&mut self.wrapbuf[wrap_off..], &mut self.block[block_off..], sub_len, sub_count);
                wrap_off += sub_len * 2;
            }
            if todo_count <= step_subcount {
                break;
            }
            todo_count -= step_subcount;
            block_off += step_subcount << self.level;
        }
    }

    fn decode_block(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let pwr = gb.get_bits_le(4) as usize;
        let val = gb.get_bits_le(16) as i32;
        let count = 1usize << pwr;
        let mut x: i32 = 0;
        for i in 0..count {
            self.midbuf[(i as i32 + MID_OFF) as usize] = x;
            x = x.wrapping_add(val);
        }
        let mut x: i32 = -val;
        for i in 1..=count as i32 {
            self.midbuf[(-i + MID_OFF) as usize] = x;
            x = x.wrapping_sub(val as u32 as i32);
        }
        self.fill_block(gb)?;
        self.juggle_block();
        Ok(())
    }

    fn try_decode(&mut self, pkt_present: bool) -> Result<(), i32> {
        if self.bitstream_size == 0 && !pkt_present {
            return Ok(());
        }
        let start = self.bitstream_index;
        let total = self.bitstream_size;
        if total < self.max_framesize && pkt_present {
            return Ok(()); // wait for a full block
        }
        if total == 0 {
            return Ok(());
        }
        let buf = self.bitstream[start..start + total].to_vec();
        let mut gb = GetBitContext::init_get_bits(&buf);
        gb.skip_bits(self.skip);
        self.decode_block(&mut gb)?;
        let nb_samples = (self.block_len / self.channels).min(self.max_samples as usize);
        self.max_samples -= (nb_samples as u64).min(self.max_samples);
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("s16");
        frame.nb_samples = nb_samples as i32;
        frame.sample_rate = self.sample_rate;
        frame.channels = self.channels as i32;
        let mut bytes = Vec::with_capacity(nb_samples * self.channels * 2);
        for n in 0..nb_samples * self.channels {
            let v = (self.block[n] >> self.level) as i16;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        let count = gb.get_bits_count();
        self.skip = count - 8 * (count / 8);
        let n = (count / 8) as usize;
        if n > total && pkt_present {
            self.bitstream_size = 0;
            self.bitstream_index = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        self.bitstream_index += n;
        self.bitstream_size -= n.min(self.bitstream_size);
        Ok(())
    }
}

impl Decoder for InterplayAcmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.ch_layout.nb_channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = par.ch_layout.nb_channels as usize;
        self.sample_rate = par.sample_rate;
        let rl32 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64;
        let rl16 = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) as usize;
        self.max_samples = rl32(&ed[4..8]) / self.channels as u64;
        if self.max_samples == 0 {
            self.max_samples = u64::MAX;
        }
        let v = rl16(&ed[12..14]);
        self.level = v & 0xF;
        self.rows = v >> 4;
        self.cols = 1 << self.level;
        let wrapbuf_len = 2 * self.cols - 2;
        self.block_len = self.rows * self.cols;
        if self.block_len > 1024 * 1024 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.max_framesize = self.block_len;
        self.block = vec![0; self.block_len];
        self.wrapbuf = vec![0; wrapbuf_len];
        self.midbuf = vec![0; 0x10000];
        self.bitstream = vec![0u8; self.max_framesize + 65];
        let (a, b, c) = mul_tables();
        self.mul_3x3 = a;
        self.mul_3x5 = b;
        self.mul_2x11 = c;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                // decode any buffered remainder (C: empty packet still decodes)
                while self.bitstream_size > 0 {
                    let before = self.bitstream_size;
                    self.try_decode(false)?;
                    if self.bitstream_size == before {
                        break;
                    }
                }
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = pkt.data();
                if data.is_empty() && self.bitstream_size == 0 {
                    return Ok(());
                }
                let buf_offer = (self.max_framesize - self.bitstream_size).min(data.len());
                if self.bitstream_index + self.bitstream_size + buf_offer > self.max_framesize {
                    // compact buffered bytes to offset 0
                    let leftover: Vec<u8> = self.bitstream[self.bitstream_index..self.bitstream_index + self.bitstream_size].to_vec();
                    self.bitstream[..leftover.len()].copy_from_slice(&leftover);
                    self.bitstream_index = 0;
                }
                let at = self.bitstream_index + self.bitstream_size;
                self.bitstream[at..at + buf_offer].copy_from_slice(&data[..buf_offer]);
                self.bitstream_size += buf_offer;
                if self.bitstream_size < self.max_framesize {
                    return Ok(()); // need more input (C returns input_buf_size, no frame)
                }
                self.try_decode(true)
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
        AV_CODEC_ID_INTERPLAY_ACM
    }

    fn name(&self) -> &'static str {
        "interplayacm"
    }
}
