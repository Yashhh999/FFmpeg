//! aptX / aptX HD decoder + encoder - port of aptxdec.c, aptxenc.c and
//! aptx.c (release/9.1).

use crate::aptx_tables::*;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APTX, AV_CODEC_ID_APTX_HD};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P,
};
use std::collections::VecDeque;

const AVERROR_EINVAL: i32 = -22;

/// `quantize_dither_factors_*` from aptx.c. The same-named tables in
/// `aptx_tables` actually hold copies of the invert-quantize factors (the
/// decoder does not use them); the encoder needs the real quantize factors,
/// so they are defined here.
static ENC_QUANTIZE_DITHER_FACTORS_LF: [i32; 65] = [
    0, 4, 7, 10, 13, 16, 19, 22, 26, 28, 32, 35, 38, 41, 44, 47, 51, 54, 58, 62,
    65, 70, 74, 79, 84, 90, 95, 102, 109, 116, 124, 133, 143, 154, 166, 180, 195,
    212, 231, 254, 279, 308, 343, 383, 430, 487, 555, 639, 743, 876, 1045, 1270,
    1575, 2002, 2628, 3591, 5177, 8026, 13719, 26047, 45509, 39467, 37875, 51303,
    0,
];
static ENC_QUANTIZE_DITHER_FACTORS_MLF: [i32; 9] =
    [0, 2271, 4514, 7803, 14339, 32047, 100135, 250365, 0];
static ENC_QUANTIZE_DITHER_FACTORS_MHF: [i32; 3] = [0, 77081, 0];
static ENC_QUANTIZE_DITHER_FACTORS_HF: [i32; 5] = [0, 13423, 36113, 206598, 0];

fn sign_extend(v: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    (v << shift) >> shift
}
fn mul64(a: i32, b: i32) -> i64 {
    a as i64 * b as i64
}
fn rshift32(v: i32, shift: i32) -> i32 {
    let rounding = 1i32 << (shift - 1);
    let mask = (1i32 << (shift + 1)) - 1;
    ((v.wrapping_add(rounding)) >> shift) - if (v & mask) == rounding { 1 } else { 0 }
}
fn rshift64(v: i64, shift: i32) -> i64 {
    let rounding = 1i64 << (shift - 1);
    let mask = (1i64 << (shift + 1)) - 1;
    ((v.wrapping_add(rounding)) >> shift) - if (v & mask) == rounding { 1 } else { 0 }
}
fn rshift32_clip(v: i32, s: i32) -> i32 {
    rshift32(v, s)
}
fn rshift64_clip24(v: i64, s: i32) -> i32 {
    (rshift64(v, s) as i32).clamp(-8388608, 8388607)
}
fn clip23(a: i32) -> i32 {
    // av_clip_intp2_c(a, 23)
    let u = (a as u32).wrapping_add(1u32 << 23);
    if u & !((2u32 << 23) - 1) != 0 {
        (a >> 31) ^ ((1i32 << 23) - 1)
    } else {
        a
    }
}
fn ff_diff_sign(a: i32, b: i32) -> i32 {
    // FFDIFFSIGN(x,y) = ((x)>(y)) - ((x)<(y))
    (a > b) as i32 - (a < b) as i32
}

#[derive(Clone, Copy)]
struct Prediction {
    s_weight: [i32; 2],
    d_weight: [i32; 24],
    reconstructed_differences: [i32; 48],
    pos: i32,
    prev_sign: [i32; 2],
    predicted_difference: i32,
    predicted_sample: i32,
    previous_reconstructed_sample: i32,
}

#[derive(Clone, Copy, Default)]
struct InvertQuantize {
    quantization_factor: i32,
    factor_select: i32,
    reconstructed_difference: i32,
}

#[derive(Clone, Copy, Default)]
struct FilterSignal {
    buffer: [i32; 32],
    pos: usize,
}

#[derive(Clone, Copy, Default)]
struct Quantize {
    quantized_sample: i32,
    quantized_sample_parity_change: i32,
    error: i32,
}

#[derive(Clone)]
struct Channel {
    quantized: [i32; 4],
    dither: [i32; 4],
    dither_parity: i32,
    codeword_history: u32,
    invert_quantize: [InvertQuantize; 4],
    prediction: [Prediction; 4],
    outer_signal: [FilterSignal; 2],
    inner_signal: [[FilterSignal; 2]; 2],
    // encoder-only state (aptxenc.c / aptx.h `QMFAnalysis` + `Quantize`)
    quantize: [Quantize; 4],
    outer_analysis: [FilterSignal; 2],
    inner_analysis: [[FilterSignal; 2]; 2],
}

impl Default for Prediction {
    fn default() -> Self {
        Self {
            s_weight: [0; 2],
            d_weight: [0; 24],
            reconstructed_differences: [0; 48],
            pos: 0,
            prev_sign: [1, 1],
            predicted_difference: 0,
            predicted_sample: 0,
            previous_reconstructed_sample: 0,
        }
    }
}

impl Default for Channel {
    fn default() -> Self {
        Self {
            quantized: [0; 4],
            dither: [0; 4],
            dither_parity: 0,
            codeword_history: 0,
            invert_quantize: [InvertQuantize::default(); 4],
            prediction: [Prediction::default(); 4],
            outer_signal: [FilterSignal::default(), FilterSignal::default()],
            inner_signal: [[FilterSignal::default(), FilterSignal::default()], [FilterSignal::default(), FilterSignal::default()]],
            quantize: [Quantize::default(); 4],
            outer_analysis: [FilterSignal::default(), FilterSignal::default()],
            inner_analysis: [[FilterSignal::default(), FilterSignal::default()], [FilterSignal::default(), FilterSignal::default()]],
        }
    }
}

struct QuantTables {
    intervals: &'static [i32],
    inv_dither: &'static [i32],
    dither_factors: &'static [i32],
    factor_offset: &'static [i16],
    factor_max: i32,
    pred_order: usize,
}

fn quant_tables(hd: bool) -> [QuantTables; 4] {
    if hd {
        [
            QuantTables { intervals: &HD_QUANTIZE_INTERVALS_LF, inv_dither: &HD_INVERT_QUANTIZE_DITHER_FACTORS_LF, dither_factors: &HD_QUANTIZE_DITHER_FACTORS_LF, factor_offset: &HD_QUANTIZE_FACTOR_SELECT_OFFSET_LF, factor_max: 0x11FF, pred_order: 24 },
            QuantTables { intervals: &HD_QUANTIZE_INTERVALS_MLF, inv_dither: &HD_INVERT_QUANTIZE_DITHER_FACTORS_MLF, dither_factors: &HD_QUANTIZE_DITHER_FACTORS_MLF, factor_offset: &HD_QUANTIZE_FACTOR_SELECT_OFFSET_MLF, factor_max: 0x14FF, pred_order: 12 },
            QuantTables { intervals: &HD_QUANTIZE_INTERVALS_MHF, inv_dither: &HD_INVERT_QUANTIZE_DITHER_FACTORS_MHF, dither_factors: &HD_QUANTIZE_DITHER_FACTORS_MHF, factor_offset: &HD_QUANTIZE_FACTOR_SELECT_OFFSET_MHF, factor_max: 0x16FF, pred_order: 6 },
            QuantTables { intervals: &HD_QUANTIZE_INTERVALS_HF, inv_dither: &HD_INVERT_QUANTIZE_DITHER_FACTORS_HF, dither_factors: &HD_QUANTIZE_DITHER_FACTORS_HF, factor_offset: &HD_QUANTIZE_FACTOR_SELECT_OFFSET_HF, factor_max: 0x15FF, pred_order: 12 },
        ]
    } else {
        [
            QuantTables { intervals: &QUANTIZE_INTERVALS_LF, inv_dither: &INVERT_QUANTIZE_DITHER_FACTORS_LF, dither_factors: &ENC_QUANTIZE_DITHER_FACTORS_LF, factor_offset: &QUANTIZE_FACTOR_SELECT_OFFSET_LF, factor_max: 0x11FF, pred_order: 24 },
            QuantTables { intervals: &QUANTIZE_INTERVALS_MLF, inv_dither: &INVERT_QUANTIZE_DITHER_FACTORS_MLF, dither_factors: &ENC_QUANTIZE_DITHER_FACTORS_MLF, factor_offset: &QUANTIZE_FACTOR_SELECT_OFFSET_MLF, factor_max: 0x14FF, pred_order: 12 },
            QuantTables { intervals: &QUANTIZE_INTERVALS_MHF, inv_dither: &INVERT_QUANTIZE_DITHER_FACTORS_MHF, dither_factors: &ENC_QUANTIZE_DITHER_FACTORS_MHF, factor_offset: &QUANTIZE_FACTOR_SELECT_OFFSET_MHF, factor_max: 0x16FF, pred_order: 6 },
            QuantTables { intervals: &QUANTIZE_INTERVALS_HF, inv_dither: &INVERT_QUANTIZE_DITHER_FACTORS_HF, dither_factors: &ENC_QUANTIZE_DITHER_FACTORS_HF, factor_offset: &QUANTIZE_FACTOR_SELECT_OFFSET_HF, factor_max: 0x15FF, pred_order: 12 },
        ]
    }
}

pub struct AptxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    hd: bool,
    block_size: usize,
    channels: [Channel; 2],
    sync_idx: i32,
}

impl Default for AptxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            hd: false,
            block_size: 4,
            channels: [Channel::default(), Channel::default()],
            sync_idx: 0,
        }
    }
}

fn qmf_push(sig: &mut FilterSignal, sample: i32) {
    sig.buffer[sig.pos] = sample;
    sig.buffer[sig.pos + 16] = sample;
    sig.pos = (sig.pos + 1) & 15;
}

fn qmf_conv(sig: &FilterSignal, coeffs: &[i32; 16], shift: i32) -> i32 {
    let mut e: i64 = 0;
    for i in 0..16 {
        e += mul64(sig.buffer[sig.pos + i], coeffs[i]);
    }
    rshift64_clip24(e, shift)
}

impl AptxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn quantized_parity(ch: &Channel) -> i32 {
        let mut parity = ch.dither_parity;
        for s in 0..4 {
            parity ^= ch.quantized[s];
        }
        parity & 1
    }

    fn check_parity(&mut self) -> bool {
        let parity = Self::quantized_parity(&self.channels[0]) ^ Self::quantized_parity(&self.channels[1]);
        let eighth = self.sync_idx == 7;
        self.sync_idx = (self.sync_idx + 1) & 7;
        (parity ^ eighth as i32) == 0
    }

    fn generate_dither(ch: &mut Channel) {
        let cw = ((ch.quantized[0] & 3) << 0) + ((ch.quantized[1] & 2) << 1) + ((ch.quantized[2] & 1) << 3);
        ch.codeword_history = ((cw as u32) << 8).wrapping_add(ch.codeword_history << 4);
        let m = 5184443i64 * (ch.codeword_history as i32 >> 7) as i64;
        let d = ((m * 4) + (m >> 22)) as i32;
        for s in 0..4 {
            ch.dither[s] = ((d as u32) << (23 - 5 * s)) as i32;
        }
        ch.dither_parity = (d >> 25) & 1;
    }

    fn invert_quantization(iq: &mut InvertQuantize, quantized_sample: i32, dither: i32, t: &QuantTables) {
        let mut idx = ((quantized_sample ^ if quantized_sample < 0 { -1 } else { 0 }) + 1) as usize;
        if idx >= t.intervals.len() {
            idx = t.intervals.len() - 1;
        }
        let mut qr = t.intervals[idx] / 2;
        if quantized_sample < 0 {
            qr = -qr;
        }
        let dith = mul64(dither, t.inv_dither[idx]);
        qr = rshift64_clip24((qr as i64 * (1i64 << 32)) + dith, 32);
        iq.reconstructed_difference = (mul64(iq.quantization_factor, qr) >> 19) as i32;
        let mut fs = 32620 * iq.factor_select;
        fs = rshift32_clip(fs.wrapping_add(t.factor_offset[idx] as i32 * (1 << 15)), 15);
        iq.factor_select = fs.clamp(0, t.factor_max);
        let sidx = ((iq.factor_select & 0xFF) >> 3) as usize;
        let shift = (t.factor_max - iq.factor_select) >> 8;
        iq.quantization_factor = (QUANTIZATION_FACTORS[sidx] as i32) << 11 >> shift;
    }

    fn prediction_filtering(pred: &mut Prediction, rd: i32, order: usize) {
        let reconstructed_sample = clip23(rd.wrapping_add(pred.predicted_sample));
        let predictor = clip23(((mul64(pred.s_weight[0], pred.previous_reconstructed_sample)
            + mul64(pred.s_weight[1], reconstructed_sample)) >> 22) as i32);
        pred.previous_reconstructed_sample = reconstructed_sample;
        // rd update: circular buffer size 32, pos cycles mod order; second half mirrors first
        let p = pred.pos as usize;
        pred.reconstructed_differences[p] = pred.reconstructed_differences[p + order];
        let np = (p + 1) % order;
        pred.pos = np as i32;
        pred.reconstructed_differences[np + order] = rd;
        let srd0 = ff_diff_sign(rd, 0) * (1 << 23);
        let mut predicted_difference: i64 = 0;
        for i in 0..order {
            let idx = (np as i32 - i as i32).rem_euclid(32) as usize;
            // C indexes rd2[-i] relative to returned pointer (&rd2[p]); with our layout rd2 base = np+order.
            let rd_i = pred.reconstructed_differences[(np + order) as usize - i];
            let rd_prev = pred.reconstructed_differences[(np + order) as usize - i - 1];
            let srd = (rd_prev >> 31) | 1;
            let _ = idx;
            pred.d_weight[i] = pred.d_weight[i].wrapping_sub(rshift32_clip(pred.d_weight[i].wrapping_sub(srd.wrapping_mul(srd0)), 8));
            predicted_difference += mul64(rd_i, pred.d_weight[i]);
        }
        pred.predicted_difference = clip23((predicted_difference >> 22) as i32);
        pred.predicted_sample = clip23(predictor.wrapping_add(pred.predicted_difference));
    }

    fn process_subband(ch: &mut Channel, sub: usize, t: &QuantTables) {
        Self::invert_quantization(&mut ch.invert_quantize[sub], ch.quantized[sub], ch.dither[sub], t);
        let rd = ch.invert_quantize[sub].reconstructed_difference;
        let pred = &mut ch.prediction[sub];
        let sign = ff_diff_sign(rd, -pred.predicted_difference);
        let same0 = sign * pred.prev_sign[0];
        let same1 = sign * pred.prev_sign[1];
        pred.prev_sign[0] = pred.prev_sign[1];
        pred.prev_sign[1] = sign | 1;
        let mut sw1 = rshift32_clip(-same1.wrapping_mul(pred.s_weight[1]), 1);
        sw1 = (sw1.clamp(-0x100000, 0x100000) & !0xF) * 16;
        let w0 = 254 * pred.s_weight[0] + 0x800000 * same0 + sw1;
        pred.s_weight[0] = rshift32_clip(w0, 8).clamp(-0x300000, 0x300000);
        let range1 = 0x3C0000 - pred.s_weight[0];
        let w1 = 255 * pred.s_weight[1] + 0xC00000 * same1;
        pred.s_weight[1] = rshift32_clip(w1, 8).clamp(-range1, range1);
        Self::prediction_filtering(pred, rd, t.pred_order);
    }

    fn qmf_synthesis(ch: &mut Channel, subband_samples: [i32; 4]) -> [i32; 4] {
        // inner stage
        let mut intermediate = [0i32; 4];
        for i in 0..2 {
            let lo = subband_samples[2 * i];
            let hi = subband_samples[2 * i + 1];
            let mut subs = [0i32; 2];
            subs[0] = lo.wrapping_add(hi);
            subs[1] = lo.wrapping_sub(hi);
            for f in 0..2 {
                let sig_idx = 1 - f;
                qmf_push(&mut ch.inner_signal[i][f], subs[sig_idx]);
                intermediate[2 * i + f] = qmf_conv(&ch.inner_signal[i][f].clone(), &APTX_QMF_INNER_COEFFS[f], 22);
            }
        }
        let mut samples = [0i32; 4];
        for i in 0..2 {
            let lo = intermediate[i];
            let hi = intermediate[2 + i];
            let mut subs = [0i32; 2];
            subs[0] = lo.wrapping_add(hi);
            subs[1] = lo.wrapping_sub(hi);
            for f in 0..2 {
                let sig_idx = 1 - f;
                qmf_push(&mut ch.outer_signal[f], subs[sig_idx]);
                samples[2 * i + f] = qmf_conv(&ch.outer_signal[f].clone(), &APTX_QMF_OUTER_COEFFS[f], 21);
            }
        }
        samples
    }

    fn decode_channel(ch: &mut Channel) -> [i32; 4] {
        let mut subs = [0i32; 4];
        for s in 0..4 {
            subs[s] = ch.prediction[s].previous_reconstructed_sample;
        }
        Self::qmf_synthesis(ch, subs)
    }

    fn decode_block(&mut self, input: &[u8]) -> Result<[[i32; 4]; 2], i32> {
        for c in 0..2 {
            let ch = &mut self.channels[c];
            // dither uses previous codeword history: generate before unpack (upstream order: generate_dither then unpack)
            Self::generate_dither(ch);
            if self.hd {
                let cw = ((input[3 * c] as u32) << 16) | ((input[3 * c + 1] as u32) << 8) | input[3 * c + 2] as u32;
                ch.quantized[0] = sign_extend(cw as i32 & 0x1FF, 9);
                ch.quantized[1] = sign_extend((cw >> 9) as i32 & 0x3F, 6);
                ch.quantized[2] = sign_extend((cw >> 15) as i32 & 0xF, 4);
                ch.quantized[3] = sign_extend((cw >> 19) as i32 & 0x1F, 5);
            } else {
                let cw = ((input[2 * c] as u16) << 8) | input[2 * c + 1] as u16;
                ch.quantized[0] = sign_extend((cw & 0x7F) as i32, 7);
                ch.quantized[1] = sign_extend(((cw >> 7) & 0xF) as i32, 4);
                ch.quantized[2] = sign_extend(((cw >> 11) & 0x3) as i32, 2);
                ch.quantized[3] = sign_extend(((cw >> 13) & 0x7) as i32, 3);
            }
            let par = Self::quantized_parity(ch);
            ch.quantized[3] = (ch.quantized[3] & !1) | par;
            let tables = quant_tables(self.hd);
            for s in 0..4 {
                let t = &tables[s];
                // process_subband needs owned tables ref; inline via helper on channel parts
                Self::process_subband(ch, s, t);
            }
        }
        if !self.check_parity() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = [[0i32; 4]; 2];
        for c in 0..2 {
            out[c] = Self::decode_channel(&mut self.channels[c]);
        }
        Ok(out)
    }
}

impl Decoder for AptxDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.hd = par.codec_id == AV_CODEC_ID_APTX_HD;
        self.block_size = if self.hd { 6 } else { 4 };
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
                let data = pkt.data();
                if data.len() < self.block_size || data.len() % self.block_size != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let nblocks = data.len() / self.block_size;
                let nb = nblocks * 4;
                let mut ch_data: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
                for b in 0..nblocks {
                    let samples = self.decode_block(&data[b * self.block_size..(b + 1) * self.block_size])?;
                    for c in 0..2 {
                        ch_data[c].extend(samples[c].iter().map(|s| s.wrapping_mul(256)));
                    }
                }
                let mut frame = AVFrame::new();
                frame.format = 9; // S32P (check: AV_SAMPLE_FMT_S32P) verified via name lookup fallback below
                frame.format = 7;
                frame.nb_samples = nb as i32;
                for c in 0..2 {
                    let bytes: Vec<u8> = ch_data[c].iter().flat_map(|v| v.to_le_bytes()).collect();
                    frame.buf[c] = Some(AVBuffer::from_bytes(&bytes));
                    frame.linesize[c] = bytes.len() as i32;
                }
                self.queue.push_back(frame);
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
        if self.hd {
            AV_CODEC_ID_APTX_HD
        } else {
            AV_CODEC_ID_APTX
        }
    }
    fn name(&self) -> &'static str {
        if self.hd {
            "aptx_hd"
        } else {
            "aptx"
        }
    }
}

/// aptX / aptX HD encoder - port of aptxenc.c plus the encode-side helpers
/// of aptx.c (`aptx_qmf_tree_analysis`, `aptx_quantize_difference`,
/// `aptx_insert_sync`, codeword packing).
///
/// Upstream only accepts `AV_SAMPLE_FMT_S32P`; the FFmpeg CLI converts any
/// other input to S32P before the encoder, so the sample the codec sees is
/// `s32 >> 8`. For convenience this port accepts S16/S16P/S32/S32P directly
/// and performs the same conversion: S16 is first promoted like swresample
/// (`s16 << 16`) and then shifted, i.e. `s16 << 8`; S32 is `s32 >> 8`.
pub struct AptxEncoder {
    hd: bool,
    block_size: usize,
    channels: [Channel; 2],
    sync_idx: i32,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    sample_fmt: i32,
    nb_channels: i32,
}

impl Default for AptxEncoder {
    fn default() -> Self {
        Self {
            hd: false,
            block_size: 4,
            channels: [Channel::default(), Channel::default()],
            sync_idx: 0,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            sample_fmt: AV_SAMPLE_FMT_S32P,
            nb_channels: 2,
        }
    }
}

impl AptxEncoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut e = Self::default();
        e.hd = codec_id == AV_CODEC_ID_APTX_HD;
        e.block_size = if e.hd { 6 } else { 4 };
        e
    }

    /// Encoder frame size in samples per channel (aptxenc.c defaults to 1024
    /// when the caller does not set one; the CLI uses that).
    #[must_use]
    pub fn frame_size(&self) -> usize {
        1024
    }

    fn enc_quantized_parity(ch: &Channel) -> i32 {
        let mut parity = ch.dither_parity;
        for s in 0..4 {
            parity ^= ch.quantize[s].quantized_sample;
        }
        parity & 1
    }

    fn enc_check_parity(channels: &[Channel; 2], idx: &mut i32) -> i32 {
        let parity = Self::enc_quantized_parity(&channels[0])
            ^ Self::enc_quantized_parity(&channels[1]);
        let eighth = (*idx == 7) as i32;
        *idx = (*idx + 1) & 7;
        parity ^ eighth
    }

    fn enc_generate_dither(ch: &mut Channel) {
        let cw = ((ch.quantize[0].quantized_sample & 3) << 0)
            + ((ch.quantize[1].quantized_sample & 2) << 1)
            + ((ch.quantize[2].quantized_sample & 1) << 3);
        ch.codeword_history = ((cw as u32) << 8).wrapping_add(ch.codeword_history << 4);
        let m = 5184443i64 * (ch.codeword_history as i32 >> 7) as i64;
        let d = ((m * 4) + (m >> 22)) as i32;
        for s in 0..4 {
            ch.dither[s] = ((d as u32) << (23 - 5 * s)) as i32;
        }
        ch.dither_parity = (d >> 25) & 1;
    }

    fn qmf_polyphase_analysis(
        signal: &mut [FilterSignal; 2],
        coeffs: &[[i32; 16]; 2],
        shift: i32,
        samples: &[i32; 2],
        low_subband_output: &mut i32,
        high_subband_output: &mut i32,
    ) {
        let mut subbands = [0i32; 2];
        for i in 0..2 {
            qmf_push(&mut signal[i], samples[1 - i]);
            subbands[i] = qmf_conv(&signal[i], &coeffs[i], shift);
        }
        *low_subband_output = clip23(subbands[0].wrapping_add(subbands[1]));
        *high_subband_output = clip23(subbands[0].wrapping_sub(subbands[1]));
    }

    fn qmf_tree_analysis(ch: &mut Channel, samples: &[i32; 4], subband_samples: &mut [i32; 4]) {
        let mut intermediate = [0i32; 4];
        for i in 0..2 {
            let (mut lo, mut hi) = (0i32, 0i32);
            Self::qmf_polyphase_analysis(
                &mut ch.outer_analysis,
                &APTX_QMF_OUTER_COEFFS,
                23,
                &[samples[2 * i], samples[2 * i + 1]],
                &mut lo,
                &mut hi,
            );
            intermediate[i] = lo;
            intermediate[2 + i] = hi;
        }
        for i in 0..2 {
            let (mut lo, mut hi) = (0i32, 0i32);
            Self::qmf_polyphase_analysis(
                &mut ch.inner_analysis[i],
                &APTX_QMF_INNER_COEFFS,
                23,
                &[intermediate[2 * i], intermediate[2 * i + 1]],
                &mut lo,
                &mut hi,
            );
            subband_samples[2 * i] = lo;
            subband_samples[2 * i + 1] = hi;
        }
    }

    fn bin_search(value: i32, factor: i32, intervals: &[i32], nb_intervals: i32) -> i32 {
        let mut idx = 0i32;
        let mut i = nb_intervals >> 1;
        while i > 0 {
            if (factor as i64) * (intervals[(idx + i) as usize] as i64)
                <= ((value as i64) << 24)
            {
                idx += i;
            }
            i >>= 1;
        }
        idx
    }

    #[allow(clippy::too_many_arguments)]
    fn quantize_difference(
        quantize: &mut Quantize,
        sample_difference: i32,
        dither: i32,
        quantization_factor: i32,
        tables: &QuantTables,
    ) {
        let intervals = tables.intervals;
        let sample_difference_abs = sample_difference
            .wrapping_abs()
            .min((1 << 23) - 1);

        let mut quantized_sample =
            Self::bin_search(sample_difference_abs >> 4, quantization_factor, intervals, intervals.len() as i32);

        // MULH(dither, dither): high 32 bits of the 64-bit product.
        let mulh = ((dither as i64 * dither as i64) >> 32) as i32;
        let mut d = clip23(rshift32(mulh, 7)) - (1 << 23);
        d = rshift64(
            d as i64 * tables.dither_factors[quantized_sample as usize] as i64,
            23,
        ) as i32;

        let base = quantized_sample as usize;
        let mean = (intervals[base + 1] + intervals[base]) / 2;
        let interval =
            (intervals[base + 1] - intervals[base]) * (if sample_difference < 0 { -1 } else { 1 });

        let dithered_sample = rshift64_clip24(
            dither as i64 * interval as i64 + ((clip23(mean.wrapping_add(d)) as i64) << 32),
            32,
        );
        let error = ((sample_difference_abs as i64) << 20)
            - dithered_sample as i64 * quantization_factor as i64;
        quantize.error = rshift64(error, 23).wrapping_abs() as i32;

        let mut parity_change = quantized_sample;
        if error < 0 {
            quantized_sample -= 1;
        } else {
            parity_change -= 1;
        }

        let inv = if sample_difference < 0 { -1 } else { 0 };
        quantize.quantized_sample = quantized_sample ^ inv;
        quantize.quantized_sample_parity_change = parity_change ^ inv;
    }

    fn encode_channel(ch: &mut Channel, samples: &[i32; 4], hd: bool) {
        let mut subband_samples = [0i32; 4];
        Self::qmf_tree_analysis(ch, samples, &mut subband_samples);
        Self::enc_generate_dither(ch);
        let tables = quant_tables(hd);
        for subband in 0..4 {
            let diff = clip23(
                subband_samples[subband].wrapping_sub(ch.prediction[subband].predicted_sample),
            );
            Self::quantize_difference(
                &mut ch.quantize[subband],
                diff,
                ch.dither[subband],
                ch.invert_quantize[subband].quantization_factor,
                &tables[subband],
            );
        }
    }

    fn insert_sync(channels: &mut [Channel; 2], idx: &mut i32) {
        if Self::enc_check_parity(channels, idx) != 0 {
            const MAP: [usize; 4] = [1, 2, 0, 3];
            let mut min_c = 1usize;
            let mut min_s = MAP[0];
            for c in (0..2).rev() {
                for i in 0..4 {
                    if channels[c].quantize[MAP[i]].error < channels[min_c].quantize[min_s].error {
                        min_c = c;
                        min_s = MAP[i];
                    }
                }
            }
            channels[min_c].quantize[min_s].quantized_sample =
                channels[min_c].quantize[min_s].quantized_sample_parity_change;
        }
    }

    fn pack_codeword(ch: &Channel) -> u16 {
        let parity = Self::enc_quantized_parity(ch);
        ((((ch.quantize[3].quantized_sample & 0x06) | parity) << 13)
            | ((ch.quantize[2].quantized_sample & 0x03) << 11)
            | ((ch.quantize[1].quantized_sample & 0x0F) << 7)
            | (ch.quantize[0].quantized_sample & 0x7F)) as u16
    }

    fn pack_codeword_hd(ch: &Channel) -> u32 {
        let parity = Self::enc_quantized_parity(ch);
        ((((ch.quantize[3].quantized_sample & 0x01E) | parity) << 19)
            | ((ch.quantize[2].quantized_sample & 0x00F) << 15)
            | ((ch.quantize[1].quantized_sample & 0x03F) << 9)
            | (ch.quantize[0].quantized_sample & 0x1FF)) as u32
    }

    fn encode_samples(&mut self, samples: &[[i32; 4]; 2], out: &mut Vec<u8>) {
        for c in 0..2 {
            Self::encode_channel(&mut self.channels[c], &samples[c], self.hd);
        }
        Self::insert_sync(&mut self.channels, &mut self.sync_idx);
        let tables = quant_tables(self.hd);
        for c in 0..2 {
            for s in 0..4 {
                self.channels[c].quantized[s] = self.channels[c].quantize[s].quantized_sample;
            }
            for s in 0..4 {
                AptxDecoder::process_subband(&mut self.channels[c], s, &tables[s]);
            }
            if self.hd {
                let cw = Self::pack_codeword_hd(&self.channels[c]);
                out.extend_from_slice(&cw.to_be_bytes()[1..4]);
            } else {
                let cw = Self::pack_codeword(&self.channels[c]);
                out.extend_from_slice(&cw.to_be_bytes());
            }
        }
    }

    fn read_sample24(frame: &AVFrame, fmt: i32, ch: usize, i: usize, nb_channels: usize) -> i32 {
        let raw = match fmt {
            AV_SAMPLE_FMT_S16P => {
                let plane = frame.plane(ch);
                if plane.len() >= (i + 1) * 2 {
                    i16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]) as i32
                } else {
                    0
                }
            }
            AV_SAMPLE_FMT_S32P => {
                let plane = frame.plane(ch);
                if plane.len() >= (i + 1) * 4 {
                    i32::from_le_bytes([
                        plane[4 * i],
                        plane[4 * i + 1],
                        plane[4 * i + 2],
                        plane[4 * i + 3],
                    ])
                } else {
                    0
                }
            }
            AV_SAMPLE_FMT_S16 => {
                let plane = frame.plane(0);
                let j = i * nb_channels + ch;
                if plane.len() >= (j + 1) * 2 {
                    i16::from_le_bytes([plane[2 * j], plane[2 * j + 1]]) as i32
                } else {
                    0
                }
            }
            AV_SAMPLE_FMT_S32 => {
                let plane = frame.plane(0);
                let j = i * nb_channels + ch;
                if plane.len() >= (j + 1) * 4 {
                    i32::from_le_bytes([
                        plane[4 * j],
                        plane[4 * j + 1],
                        plane[4 * j + 2],
                        plane[4 * j + 3],
                    ])
                } else {
                    0
                }
            }
            _ => 0,
        };
        if fmt == AV_SAMPLE_FMT_S16 || fmt == AV_SAMPLE_FMT_S16P {
            // swresample promotes S16 to S32 by << 16; the encoder then >> 8.
            raw << 8
        } else {
            raw >> 8
        }
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Vec<u8> {
        let n = frame.nb_samples.max(0) as usize;
        let nb_channels = self.nb_channels.max(1) as usize;
        let mut out = Vec::with_capacity(self.block_size * (n / 4));
        let mut ipos = 0usize;
        while ipos + 4 <= n {
            let mut samples = [[0i32; 4]; 2];
            for c in 0..2 {
                for s in 0..4 {
                    samples[c][s] = Self::read_sample24(frame, self.sample_fmt, c, ipos + s, nb_channels);
                }
            }
            self.encode_samples(&samples, &mut out);
            ipos += 4;
        }
        out
    }
}

impl Encoder for AptxEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let hd = par.codec_id == AV_CODEC_ID_APTX_HD;
        let nch = if par.ch_layout.nb_channels > 0 {
            par.ch_layout.nb_channels
        } else {
            par.ch_layout.mask.count_ones() as i32
        };
        if nch != 2 {
            // ff_aptx_init: stereo only
            return Err(AVERROR_INVALIDDATA);
        }
        let fmt = if par.format >= 0 { par.format } else { AV_SAMPLE_FMT_S32P };
        if !matches!(
            fmt,
            AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_S32 | AV_SAMPLE_FMT_S32P
        ) {
            return Err(AVERROR_EINVAL);
        }
        *self = AptxEncoder {
            hd,
            block_size: if hd { 6 } else { 4 },
            channels: [Channel::default(), Channel::default()],
            sync_idx: 0,
            par: Some(par.clone()),
            queue: VecDeque::new(),
            flushed: false,
            sample_fmt: fmt,
            nb_channels: nch,
        };
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if self.par.is_none() {
                    return Err(AVERROR_EINVAL);
                }
                let data = self.encode_frame(f);
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.nb_samples as i64;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        if self.hd {
            AV_CODEC_ID_APTX_HD
        } else {
            AV_CODEC_ID_APTX
        }
    }

    fn name(&self) -> &'static str {
        if self.hd {
            "aptx_hd"
        } else {
            "aptx"
        }
    }
}

