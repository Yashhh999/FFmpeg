//! RealAudio 1.0 (14.4K) decoder - port of ra144dec.c + ra144.c.

use crate::ra144_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RA_144;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const LPC_ORDER: usize = 10;
const NBLOCKS: usize = 4;
const BLOCKSIZE: usize = 40;
const BUFFERSIZE: usize = 146;
const FRAME_SIZE: usize = 20;

fn ff_sqrt(x: u32) -> u32 {
    // exact integer sqrt (libavutil ff_sqrt table is exact)
    let mut r = (x as f64).sqrt() as u32;
    while (r as u64 + 1) * (r as u64 + 1) <= x as u64 { r += 1; }
    while (r as u64) * (r as u64) > x as u64 { r -= 1; }
    r
}

fn t_sqrt(mut x: u32) -> i32 {
    let mut s = 2;
    while x > 0xFFF {
        s += 1;
        x >>= 2;
    }
    (ff_sqrt(x << 20) << s) as i32
}

fn eval_coefs(coefs: &mut [i32; LPC_ORDER], refl: &[i32; LPC_ORDER]) {
    let mut buffer = [0i32; LPC_ORDER];
    let mut b1_is_buffer = true;
    for i in 0..LPC_ORDER {
        if b1_is_buffer {
            buffer[i] = refl[i] * 16;
            for j in 0..i {
                buffer[j] = ((refl[i] as u32).wrapping_mul(coefs[i - j - 1] as u32) as i32 >> 12) + coefs[j];
            }
        } else {
            coefs[i] = refl[i] * 16;
            for j in 0..i {
                coefs[j] = ((refl[i] as u32).wrapping_mul(buffer[i - j - 1] as u32) as i32 >> 12) + buffer[j];
            }
        }
        b1_is_buffer = !b1_is_buffer;
    }
    for v in coefs.iter_mut() {
        *v >>= 4;
    }
}

fn eval_refl(refl: &mut [i32; LPC_ORDER], coefs: &[i16; LPC_ORDER]) -> bool {
    let mut buffer1 = [0i32; LPC_ORDER];
    let mut buffer2 = [0i32; LPC_ORDER];
    for i in 0..LPC_ORDER {
        buffer2[i] = coefs[i] as i32;
    }
    refl[LPC_ORDER - 1] = buffer2[LPC_ORDER - 1];
    if (buffer2[LPC_ORDER - 1] as u32).wrapping_add(0x1000) > 0x1FFF {
        return true;
    }
    let mut bp1 = &mut buffer1;
    let mut bp2 = &mut buffer2;
    for i in (0..LPC_ORDER - 1).rev() {
        let mut b = 0x1000 - ((bp2[i + 1] * bp2[i + 1]) >> 12);
        if b == 0 {
            b = -2;
        }
        b = 0x1000000 / b;
        for j in 0..=i {
            bp1[j] = ((bp2[j] - (((refl[i + 1] as u32).wrapping_mul(bp2[i - j] as u32) as i32) >> 12)) * b as u32 as i32) >> 12;
        }
        if (bp1[i] as u32).wrapping_add(0x1000) > 0x1FFF {
            return true;
        }
        refl[i] = bp1[i];
        std::mem::swap(&mut bp1, &mut bp2);
    }
    false
}

fn rms(data: &[i32; LPC_ORDER]) -> u32 {
    let mut res: u32 = 0x10000;
    let mut b = LPC_ORDER as i32;
    for i in 0..LPC_ORDER {
        res = (((0x1000000u32).wrapping_sub((data[i] * data[i]) as u32) >> 12) * res) >> 12;
        if res == 0 {
            return 0;
        }
        while res <= 0x3FFF {
            b += 1;
            res <<= 2;
        }
    }
    (t_sqrt(res) >> b) as u32
}

fn irms(data: &[i16]) -> i32 {
    let mut sum: u32 = 0;
    for &v in data.iter().take(BLOCKSIZE) {
        sum = sum.wrapping_add((v as i32 * v as i32) as u32);
    }
    if sum == 0 {
        return 0;
    }
    (0x2000_0000u32 / (((t_sqrt(sum) >> 8) as u32).max(1))) as i32
}

#[derive(Debug)]
pub struct Ra144Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    old_energy: u32,
    lpc_coef: [[i32; LPC_ORDER]; 2],
    lpc_refl_rms: [u32; 2],
    curr_sblock: [i16; 50],
    adapt_cb: [i16; 148],
}

impl Default for Ra144Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            old_energy: 0,
            lpc_coef: [[0; LPC_ORDER]; 2],
            lpc_refl_rms: [0; 2],
            curr_sblock: [0; 50],
            adapt_cb: [0; 148],
        }
    }
}

impl Ra144Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn interp(&self, out: &mut [i16; LPC_ORDER], a: i32, copyold: usize, energy: u32) -> u32 {
        let b = NBLOCKS as i32 - a;
        for i in 0..LPC_ORDER {
            out[i] = ((a * self.lpc_coef[0][i] + b * self.lpc_coef[1][i]) >> 2) as i16;
        }
        let mut work = [0i32; LPC_ORDER];
        if eval_refl(&mut work, out) {
            for i in 0..LPC_ORDER {
                out[i] = self.lpc_coef[copyold][i] as i16;
            }
            (self.lpc_refl_rms[copyold] * energy) >> 10
        } else {
            (rms(&work) * energy) >> 10
        }
    }

    fn copy_and_dup(&self, target: &mut [i16], source: &[i16], offset: usize) {
        let src = &source[BUFFERSIZE - offset..];
        let n = BLOCKSIZE.min(offset + 10);
        let _ = n;
        let take = BLOCKSIZE.min(offset);
        target[..take].copy_from_slice(&src[..take]);
        if offset < BLOCKSIZE {
            target[offset..BLOCKSIZE].copy_from_slice(&src[..BLOCKSIZE - offset]);
        }
    }

    fn add_wav(&self, dest: &mut [i16], n: usize, skip_first: bool, m: [i32; 3], s1: Option<&[i16]>, s2: &[i8; 40], s3: &[i8; 40]) {
        let mut v = [0i32; 3];
        for i in (if skip_first { 0 } else { 1 })..3 {
            v[i] = ((RA144_GAIN_VAL_TAB[n][i] as i32) * (m[i] as u32 as i32)) >> RA144_GAIN_EXP_TAB[n];
        }
        for i in 0..BLOCKSIZE {
            let a = s1.map(|s| s[i] as i32 * v[0]).unwrap_or(0);
            dest[i] = ((a + s2[i] as i32 * v[1] + s3[i] as i32 * v[2]) >> 12) as i16;
        }
    }

    fn subblock_synthesis(&mut self, lpc_coefs: &[i16; LPC_ORDER], cba_idx_in: i32, cb1_idx: usize, cb2_idx: usize, gval: i32, gain: usize) {
        let mut buf_a = [0i16; BLOCKSIZE];
        let mut m = [0i32; 3];
        let mut cba_idx = cba_idx_in;
        if cba_idx != 0 {
            cba_idx += (BLOCKSIZE / 2 - 1) as i32;
            self.copy_and_dup(&mut buf_a, &self.adapt_cb, cba_idx as usize);
            m[0] = (irms(&buf_a) as u32 * gval as u32) as i32 >> 12;
        }
        m[1] = ((RA144_CB1_BASE[cb1_idx] as i32) * gval) >> 8;
        m[2] = ((RA144_CB2_BASE[cb2_idx] as i32) * gval) >> 8;
        self.adapt_cb.copy_within(BLOCKSIZE..BLOCKSIZE + (BUFFERSIZE - BLOCKSIZE), 0);
        let block_off = BUFFERSIZE - BLOCKSIZE;
        let mut block = [0i16; BLOCKSIZE];
        let s1: Option<&[i16]> = if cba_idx != 0 { Some(&buf_a) } else { None };
        self.add_wav(&mut block, gain, cba_idx != 0, m, s1, &RA144_CB1_VECTS[cb1_idx], &RA144_CB2_VECTS[cb2_idx]);
        self.adapt_cb[block_off..block_off + BLOCKSIZE].copy_from_slice(&block);
        self.curr_sblock.copy_within(BLOCKSIZE..BLOCKSIZE + LPC_ORDER, 0);
        // celp lp synthesis filter with rounder 0xfff, shift 0, stop_on_overflow=1
        let mut overflow = false;
        for n in 0..BLOCKSIZE {
            let mut sum: i32 = 0xFFF;
            for i in 1..=LPC_ORDER {
                sum -= lpc_coefs[i - 1] as i32 * self.curr_sblock[LPC_ORDER + n - i] as i32;
            }
            let sum1 = ((sum >> 12) + block[n] as i32) >> 0;
            let clipped = sum1.clamp(i16::MIN as i32, i16::MAX as i32);
            if clipped != sum1 {
                overflow = true;
            }
            self.curr_sblock[LPC_ORDER + n] = clipped as i16;
        }
        if overflow {
            self.curr_sblock = [0; 50];
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < FRAME_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = GetBitContext::init_get_bits(&data[..FRAME_SIZE]);
        let sizes = [6i32, 5, 5, 4, 4, 3, 3, 3, 3, 2];
        let mut lpc_refl = [0i32; LPC_ORDER];
        for i in 0..LPC_ORDER {
            let idx = gb.get_bits(sizes[i]) as usize;
            lpc_refl[i] = match i {
                0 => RA144_LPC_REFL_CB1[idx] as i32,
                1 => RA144_LPC_REFL_CB2[idx] as i32,
                2 => RA144_LPC_REFL_CB3[idx] as i32,
                3 => RA144_LPC_REFL_CB4[idx] as i32,
                4 => RA144_LPC_REFL_CB5[idx] as i32,
                5 => RA144_LPC_REFL_CB6[idx] as i32,
                6 => RA144_LPC_REFL_CB7[idx] as i32,
                7 => RA144_LPC_REFL_CB8[idx] as i32,
                8 => RA144_LPC_REFL_CB9[idx] as i32,
                _ => RA144_LPC_REFL_CB10[idx] as i32,
            };
        }
        eval_coefs(&mut self.lpc_coef[0], &lpc_refl);
        self.lpc_refl_rms[0] = rms(&lpc_refl);
        let energy = RA144_ENERGY_TAB[gb.get_bits(5) as usize] as u32;
        let mut block_coefs: [[i16; LPC_ORDER]; NBLOCKS] = [[0; LPC_ORDER]; NBLOCKS];
        let mut refl_rms = [0u32; NBLOCKS];
        refl_rms[0] = self.interp(&mut block_coefs[0], 1, 1, self.old_energy);
        let mid = (t_sqrt(energy.wrapping_mul(self.old_energy)) >> 12) as u32;
        refl_rms[1] = self.interp(&mut block_coefs[1], 2, if energy <= self.old_energy { 1 } else { 0 }, mid);
        refl_rms[2] = self.interp(&mut block_coefs[2], 3, 0, energy);
        refl_rms[3] = (self.lpc_refl_rms[0] * energy) >> 10;
        for i in 0..LPC_ORDER {
            block_coefs[3][i] = self.lpc_coef[0][i] as i16;
        }
        let mut samples = vec![0i16; NBLOCKS * BLOCKSIZE];
        for i in 0..NBLOCKS {
            let cba_idx = gb.get_bits(7) as i32;
            let gain = gb.get_bits(8) as usize;
            let cb1_idx = gb.get_bits(7) as usize;
            let cb2_idx = gb.get_bits(7) as usize;
            self.subblock_synthesis(&block_coefs[i], cba_idx, cb1_idx, cb2_idx, refl_rms[i] as i32, gain);
            for j in 0..BLOCKSIZE {
                samples[i * BLOCKSIZE + j] = (self.curr_sblock[j + 10] as i32 * 4).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            }
        }
        self.old_energy = energy;
        self.lpc_refl_rms[1] = self.lpc_refl_rms[0];
        self.lpc_coef.swap(0, 1);
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = 1;
        frame.nb_samples = samples.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

trait IsqrtExt {
    fn isqrt(self) -> u64;
}
impl IsqrtExt for u64 {
    fn isqrt(self) -> u64 {
        (self as f64).sqrt() as u64
    }
}

impl Decoder for Ra144Decoder {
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
        AV_CODEC_ID_RA_144
    }
    fn name(&self) -> &'static str {
        "real_144"
    }
}
