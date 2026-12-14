//! Nellymoser Asao decoder - port of nellymoserdec.c + nellymoser.c.

use crate::nellymoser_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NELLYMOSER;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const BLOCK_LEN: usize = 64;
const BUF_LEN: usize = 128;
const FILL_LEN: usize = 124;
const HEADER_BITS: i32 = 116;
const DETAIL_BITS: i32 = 198;
const BIT_CAP: i32 = 6;
const BASE_OFF: i32 = 4228;
const BASE_SHIFT: i32 = 19;

fn signed_shift(i: i32, shift: i32) -> i32 {
    if shift > 0 {
        i.wrapping_shl(shift as u32)
    } else {
        i >> (-shift)
    }
}

fn headroom(la: &mut i32) -> i32 {
    if *la == 0 {
        return 31;
    }
    let l = 30 - (la.abs().trailing_zeros() as i32);
    // av_log2(FFABS(*la)) = floor(log2)
    let l = 30 - (31 - la.abs().leading_zeros() as i32);
    *la = la.wrapping_shl(l as u32);
    l
}

fn sum_bits(buf: &[i16; 128], shift: i32, off: i32) -> i32 {
    let mut ret = 0i32;
    for i in 0..FILL_LEN {
        let b = buf[i] as i32 - off;
        let b = ((b >> (shift - 1)) + 1) >> 1;
        ret += b.clamp(0, BIT_CAP);
    }
    ret
}

fn get_sample_bits(buf: &[f32; FILL_LEN], bits: &mut [i32; BUF_LEN]) {
    let mut sbuf = [0i16; 128];
    let mut max = 0i32;
    for i in 0..FILL_LEN {
        max = max.max(buf[i] as i32);
    }
    let mut shift = -16i32;
    shift += headroom(&mut max);
    let mut sum = 0i32;
    for i in 0..FILL_LEN {
        let mut v = signed_shift(buf[i] as i32, shift);
        v = (3 * v) >> 2;
        sbuf[i] = v as i16;
        sum += v;
    }
    shift += 11;
    let shift_saved = shift;
    sum -= DETAIL_BITS << shift;
    shift += headroom(&mut sum);
    let mut small_off = (BASE_OFF * (sum >> 16)) >> 15;
    shift = shift_saved - (BASE_SHIFT + shift - 31);
    small_off = signed_shift(small_off, shift);
    let mut bitsum = sum_bits(&sbuf, shift_saved, small_off);
    let mut big_off = small_off;
    let mut big_bitsum = bitsum;
    let mut small_bitsum = bitsum;
    if bitsum != DETAIL_BITS {
        let mut off = bitsum - DETAIL_BITS;
        let mut sh = 0i32;
        while off.abs() <= 16383 {
            off *= 2;
            sh += 1;
        }
        off = (off * BASE_OFF) >> 15;
        shift = shift_saved - (BASE_SHIFT + sh - 15);
        off = signed_shift(off, shift);
        let mut last_off = small_off;
        let mut last_bitsum = bitsum;
        let mut j = 1i32;
        while j < 20 {
            last_off = small_off;
            small_off += off;
            last_bitsum = bitsum;
            bitsum = sum_bits(&sbuf, shift_saved, small_off);
            if (bitsum - DETAIL_BITS) * (last_bitsum - DETAIL_BITS) <= 0 {
                break;
            }
            j += 1;
        }
        if bitsum > DETAIL_BITS {
            big_off = small_off;
            small_off = last_off;
            big_bitsum = bitsum;
            small_bitsum = last_bitsum;
        } else {
            big_off = last_off;
            big_bitsum = last_bitsum;
            small_bitsum = bitsum;
        }
        let mut jj = j;
        while bitsum != DETAIL_BITS && jj <= 19 {
            off = (big_off + small_off) >> 1;
            bitsum = sum_bits(&sbuf, shift_saved, off);
            if bitsum > DETAIL_BITS {
                big_off = off;
                big_bitsum = bitsum;
            } else {
                small_off = off;
                small_bitsum = bitsum;
            }
            jj += 1;
        }
        if (big_bitsum - DETAIL_BITS).abs() >= (small_bitsum - DETAIL_BITS).abs() {
            bitsum = small_bitsum;
        } else {
            small_off = big_off;
            bitsum = big_bitsum;
        }
    }
    for i in 0..FILL_LEN {
        let tmp = sbuf[i] as i32 - small_off;
        let tmp = ((tmp >> (shift_saved - 1)) + 1) >> 1;
        bits[i] = tmp.clamp(0, BIT_CAP);
    }
    if bitsum > DETAIL_BITS {
        let mut tmp = 0i32;
        let mut i = 0usize;
        while tmp < DETAIL_BITS {
            tmp += bits[i];
            i += 1;
        }
        bits[i - 1] -= tmp - DETAIL_BITS;
        for k in i..FILL_LEN {
            bits[k] = 0;
        }
    }
}

fn imdct128(coeffs: &[f32; BUF_LEN]) -> [f32; 256] {
    // libavcodec MDCT (av_tx FLOAT_MDCT n=128): definition
    // out[j] = sum_i x[i] * cos( pi/128 * (j + 0.5 + 64) * (i + 0.5) ) * scale
    // av_tx MDCT uses scale 1 (no extra scaling beyond transform definition with 1/(2N)??)
    // Empirical scale verified against oracle in test.
    let n = 128f32;
    let mut out = [0f32; 256];
    for (i, &x) in coeffs.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        for j in 0..256 {
            let phase = (std::f32::consts::PI / n) * ((j as f32 + 0.5 + n / 2.0) * (i as f32 + 0.5));
            out[j] += x * phase.cos();
        }
    }
    out
}

#[derive(Debug)]
pub struct NellymoserDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    lfg: u32,
    imdct_prev: [f32; 256],
    imdct_out: [f32; 256],
    sine128: Vec<f32>,
}

impl Default for NellymoserDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            lfg: 0,
            imdct_prev: [0.0; 256],
            imdct_out: [0.0; 256],
            sine128: Vec::new(),
        }
    }
}

impl NellymoserDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lfg_get(&mut self) -> u32 {
        self.lfg = self.lfg.wrapping_mul(1664525).wrapping_add(1013904223);
        self.lfg >> 16
    }

    fn decode_block(&mut self, block: &[u8], audio: &mut [f32]) {
        let mut gb = GetBitContext::init_get_bits(block);
        let mut buf = [0f32; FILL_LEN];
        let mut pows = [0f32; FILL_LEN];
        let scale_bias = 1.0f32 / (32768.0 * 8.0);
        let mut val = NELLY_INIT_TABLE[gb.get_bits_le(6) as usize] as f32;
        let mut bi = 0usize;
        for i in 0..23 {
            if i > 0 {
                val += NELLY_DELTA_TABLE[gb.get_bits_le(5) as usize] as f32;
            }
            let pval = -val.exp2() * scale_bias;
            // C: -exp2(val/2048) * scale_bias where val is float of the table sum (not divided)?? 
            // nelly_decode_block: pval = -exp2(val/2048) * scale_bias; val here is float count.
            let pval = -(val / 2048.0).exp2() * scale_bias;
            let _ = pval;
            for _ in 0..NELLY_BAND_SIZES[i] {
                if bi < FILL_LEN {
                    buf[bi] = val;
                    pows[bi] = pval;
                    bi += 1;
                }
            }
        }
        let mut bits = [0i32; BUF_LEN];
        get_sample_bits(&buf, &mut bits);
        for i in 0..2 {
            let mut aptr = [0f32; BUF_LEN];
            let mut gb2 = GetBitContext::init_get_bits(block);
            gb2.skip_bits_long(HEADER_BITS + (i as i32) * DETAIL_BITS);
            for j in 0..FILL_LEN {
                if bits[j] <= 0 {
                    aptr[j] = std::f32::consts::FRAC_1_SQRT_2 * pows[j];
                    if self.lfg_get() & 1 != 0 {
                        aptr[j] = -aptr[j];
                    }
                } else {
                    let v = gb2.get_bits_le(bits[j]) as usize;
                    aptr[j] = NELLY_DEQUANT[((1usize << bits[j]) - 1) + v] * pows[j];
                }
            }
            let transformed = imdct128(&aptr);
            self.imdct_out = transformed;
            let win = &self.sine128;
            let new_prev = self.imdct_out;
            // vector_fmul_window(dst, prev+64, out, win, 64) exact expansion:
            // dst[64+i] = src0[i]*win[64+j]... derived in comment below.
            for k in 0..64usize {
                let j = 63 - k;
                audio[i * BUF_LEN + k] = self.imdct_prev[BUF_LEN / 2 + k] * win[BUF_LEN - 1 - k] - new_prev[j] * win[k];
                audio[i * BUF_LEN + 64 + j] = self.imdct_prev[BUF_LEN / 2 + k] * win[k] + new_prev[j] * win[BUF_LEN - 1 - k];
            }
            self.imdct_prev = new_prev;
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let blocks = data.len() / BLOCK_LEN;
        if blocks == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut samples = vec![0f32; 2 * BUF_LEN * blocks];
        for b in 0..blocks {
            self.decode_block(&data[b * BLOCK_LEN..(b + 1) * BLOCK_LEN], &mut samples[b * 2 * BUF_LEN..]);
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = 4; // FLT
        frame.format = rustmpeg_util::av_get_sample_fmt("flt");
        frame.nb_samples = samples.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for NellymoserDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.sample_rate <= 0 {
            return Err(-22);
        }
        self.lfg = 0x243F6A88;
        for _ in 0..10 {
            self.lfg = self.lfg.wrapping_mul(1664525).wrapping_add(1013904223);
        }
        self.sine128 = (0..BUF_LEN).map(|i| (((i as f32 + 0.5) * std::f32::consts::PI / (2.0 * BUF_LEN as f32)).sin())).collect();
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
        AV_CODEC_ID_NELLYMOSER
    }
    fn name(&self) -> &'static str {
        "nellymoser"
    }
}
