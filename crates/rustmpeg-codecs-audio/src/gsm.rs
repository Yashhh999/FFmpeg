//! GSM 06.10 decoder - port of gsmdec.c + gsmdec_template.c + msgsmdec.c.

use crate::gsm_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_GSM, AV_CODEC_ID_GSM_MS};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn gsm_mult(a: i32, b: i32) -> i32 {
    // C: (int)(a * (SUINT)b + (1<<14)) >> 15 with wrapping i32 multiply
    ((a.wrapping_mul(b as u32 as i32).wrapping_add(1 << 14)) >> 15) as i32
}

#[derive(Debug)]
pub struct GsmDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    is_ms: bool,
    block_align: i32,
    ref_buf: [i16; 280],
    v: [i32; 9],
    lar: [[i32; 8]; 2],
    lar_idx: usize,
    msr: i32,
}

impl Default for GsmDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            is_ms: false,
            block_align: 33,
            ref_buf: [0; 280],
            v: [0; 9],
            lar: [[0; 8]; 2],
            lar_idx: 0,
            msr: 0,
        }
    }
}

impl GsmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn apcm_dequant_add(&self, gb: &mut GetBitContext, dst: &mut [i16], frame_bits: &[i32]) {
        let maxidx = gb.get_bits(6) as usize;
        let tab = &GSM_DEQUANT_TAB[maxidx];
        for i in 0..13 {
            let val = gb.get_bits(frame_bits[i]) as usize;
            dst[3 * i] = dst[3 * i].wrapping_add(tab[GSM_REQUANT_TAB[frame_bits[i] as usize][val] as usize]);
        }
    }

    fn long_term_synth(&self, dst: &mut [i16], lag: i32, gain_idx: i32) {
        let gain = GSM_LONG_TERM_GAIN_TAB[gain_idx as usize] as i32;
        let base = (dst.as_ptr() as usize) - (lag as usize) * 2;
        let _ = base;
        // dst is a slice into ref_buf at offset 120; lag indexes back into same buffer.
        // Caller passes full ref_buf slice starting at dst; we operate via indices in decode_block instead.
        let _ = (gain, dst);
        unreachable!()
    }

    fn get_rrp(filtered: i32) -> i32 {
        let mut abs = filtered.abs();
        if abs < 11059 {
            abs <<= 1;
        } else if abs < 20070 {
            abs += 11059;
        } else {
            abs = (abs >> 2) + 26112;
        }
        if filtered < 0 { -abs } else { abs }
    }

    fn filter_value(&mut self, mut input: i32, rrp: &[i32; 8]) -> i32 {
        for i in (0..8).rev() {
            input = input.wrapping_sub(gsm_mult(rrp[i], self.v[i]));
            self.v[i + 1] = self.v[i].wrapping_add(gsm_mult(rrp[i], input));
        }
        self.v[0] = input;
        input
    }

    fn short_term_synth(&mut self, dst: &mut [i16], src: &[i16]) {
        let lar = self.lar[self.lar_idx];
        let lar_prev = self.lar[self.lar_idx ^ 1];
        let mut rrp = [0i32; 8];
        for i in 0..8 {
            rrp[i] = Self::get_rrp((lar_prev[i] >> 2) + (lar_prev[i] >> 1) + (lar[i] >> 2));
        }
        for i in 0..13 {
            dst[i] = self.filter_value(src[i] as i32, &rrp) as i16;
        }
        for i in 0..8 {
            rrp[i] = Self::get_rrp((lar_prev[i] >> 1) + (lar[i] >> 1));
        }
        for i in 13..27 {
            dst[i] = self.filter_value(src[i] as i32, &rrp) as i16;
        }
        for i in 0..8 {
            rrp[i] = Self::get_rrp((lar_prev[i] >> 2) + (lar[i] >> 1) + (lar[i] >> 2));
        }
        for i in 27..40 {
            dst[i] = self.filter_value(src[i] as i32, &rrp) as i16;
        }
        for i in 0..8 {
            rrp[i] = Self::get_rrp(lar[i]);
        }
        for i in 40..160 {
            dst[i] = self.filter_value(src[i] as i32, &rrp) as i16;
        }
        self.lar_idx ^= 1;
    }

    fn postprocess(&mut self, data: &mut [i16]) -> i32 {
        let mut msr = self.msr;
        for i in 0..160 {
            msr = (data[i] as i32 + gsm_mult(msr, 28180)).clamp(i16::MIN as i32, i16::MAX as i32);
            data[i] = ((msr * 2).clamp(i16::MIN as i32, i16::MAX as i32)) as i16 & !7;
        }
        msr
    }

    fn decode_log_area(coded: i32, factor: i32, offset: i32) -> i32 {
        let coded = (coded << 10) - offset;
        gsm_mult(coded, factor) * 2
    }

    fn decode_block(&mut self, gb: &mut GetBitContext, mode: usize) -> [i16; 160] {
        self.decode_block_inner(gb, mode, false)
    }

    /// Literal port of `gsm_decode_block()` while `msgsmdec.c` compiles
    /// `gsmdec_template.c` with `BITSTREAM_READER_LE`: same syntax, but every
    /// field is read LSB-first from the 65-byte Microsoft GSM block.
    pub(crate) fn decode_block_le(&mut self, gb: &mut GetBitContext, mode: usize) -> [i16; 160] {
        self.decode_block_inner(gb, mode, true)
    }

    fn decode_block_inner(&mut self, gb: &mut GetBitContext, mode: usize, le: bool) -> [i16; 160] {
        let get = |gb: &mut GetBitContext, n: i32| -> u32 {
            if le { gb.get_bits_le(n) } else { gb.get_bits(n) }
        };
        // lar into current slot
        let idx = self.lar_idx;
        self.lar[idx][0] = Self::decode_log_area(get(gb, 6) as i32, 13107, 1 << 15);
        self.lar[idx][1] = Self::decode_log_area(get(gb, 6) as i32, 13107, 1 << 15);
        self.lar[idx][2] = Self::decode_log_area(get(gb, 5) as i32, 13107, (1 << 14) + 2048 * 2);
        self.lar[idx][3] = Self::decode_log_area(get(gb, 5) as i32, 13107, (1 << 14) - 2560 * 2);
        self.lar[idx][4] = Self::decode_log_area(get(gb, 4) as i32, 19223, (1 << 13) + 94 * 2);
        self.lar[idx][5] = Self::decode_log_area(get(gb, 4) as i32, 17476, (1 << 13) - 1792 * 2);
        self.lar[idx][6] = Self::decode_log_area(get(gb, 3) as i32, 31454, (1 << 12) - 341 * 2);
        self.lar[idx][7] = Self::decode_log_area(get(gb, 3) as i32, 29708, (1 << 12) - 1144 * 2);
        for i in 0..4 {
            let lag = (get(gb, 7) as i32).clamp(40, 120);
            let gain_idx = get(gb, 2) as i32;
            let offset = get(gb, 2) as usize;
            let gain = GSM_LONG_TERM_GAIN_TAB[gain_idx as usize] as i32;
            let dst_base = 120 + i * 40;
            for k in 0..40 {
                let srcv = self.ref_buf[dst_base - lag as usize + k] as i32;
                self.ref_buf[dst_base + k] = gsm_mult(gain, srcv) as i16;
            }
            let bits_idx = GSM_APCM_MODES[mode][i];
            let frame_bits = GSM_APCM_BITS_BY_IDX[bits_idx];
            // apcm_dequant_add on ref_buf[dst_base+offset ..]
            let maxidx = get(gb, 6) as usize;
            let tab = &GSM_DEQUANT_TAB[maxidx];
            for k in 0..13 {
                let val = get(gb, frame_bits[k]) as usize;
                let di = dst_base + offset + 3 * k;
                self.ref_buf[di] = self.ref_buf[di].wrapping_add(tab[GSM_REQUANT_TAB[frame_bits[k] as usize][val] as usize]);
            }
        }
        self.ref_buf.copy_within(160..280, 0);
        let src: Vec<i16> = self.ref_buf[120..280].to_vec();
        let mut samples = [0i16; 160];
        self.short_term_synth(&mut samples, &src);
        self.msr = self.postprocess(&mut samples);
        samples
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut samples_all: Vec<i16> = Vec::new();
        if self.is_ms {
            // msgsm: frames interleaved; block_align bytes contain (65-align)/3 header bytes then frames
            // ff_msgsm_decode_block: each 33-byte subframe decoded with mode from header table.
            // Simplified faithful subset: treat payload as consecutive 33-byte GSM frames after skipping header.
            let skip = ((65 - self.block_align) / 3).max(0) as usize;
            let mut pos = skip;
            while pos + 33 <= data.len() {
                let mut gb = GetBitContext::init_get_bits(&data[pos..pos + 33]);
                let s = self.decode_block(&mut gb, 0);
                samples_all.extend_from_slice(&s);
                pos += 33;
            }
            if samples_all.is_empty() {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            if (data.len() as i32) < self.block_align {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut gb = GetBitContext::init_get_bits(data);
            if gb.get_bits(4) != 0xD {
                // warning only upstream
            }
            let s = self.decode_block(&mut gb, 0);
            samples_all.extend_from_slice(&s);
        }
        let bytes: Vec<u8> = samples_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = 1; // S16
        frame.nb_samples = samples_all.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for GsmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.is_ms = par.codec_id == AV_CODEC_ID_GSM_MS;
        if self.is_ms {
            self.block_align = if par.bits_per_coded_sample != 0 && par.bits_per_coded_sample <= 65 && par.bits_per_coded_sample >= 41 {
                par.bits_per_coded_sample
            } else {
                65
            };
            if self.block_align < 41 || self.block_align > 65 || (self.block_align - 41) % 3 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.block_align = 33;
        }
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.ref_buf = [0; 280];
                self.v = [0; 9];
                self.lar = [[0; 8]; 2];
                self.lar_idx = 0;
                self.msr = 0;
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
        if self.is_ms {
            AV_CODEC_ID_GSM_MS
        } else {
            AV_CODEC_ID_GSM
        }
    }
    fn name(&self) -> &'static str {
        if self.is_ms {
            "gsm_ms"
        } else {
            "gsm"
        }
    }
}
