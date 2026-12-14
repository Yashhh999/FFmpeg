//! EVRC (Enhanced Variable Rate Codec, SO3) decoder (evrcdec.c), clean-room port.
//! Float (FLT) mono 8 kHz, 160 samples/frame. Postfilter enabled (C default).

use crate::evrc_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EVRC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MIN_LSP_SEP: f32 = 0.05 / (2.0 * std::f32::consts::PI);
const MIN_DELAY: i32 = 20;
const MAX_DELAY: i32 = 120;
const NB_SUBFRAMES: usize = 3;
const SUBFRAME_SIZE: usize = 54;
const FILTER_ORDER: usize = 10;
const ACB_SIZE: usize = 128;
const PITCH_BUF: usize = ACB_SIZE + FILTER_ORDER + SUBFRAME_SIZE; // 192

// evrc_packet_rate
const RATE_ERRS: i32 = -1;
const SILENCE: i32 = 0;
const RATE_QUANT: i32 = 1;
const RATE_QUARTER: i32 = 2;
const RATE_HALF: i32 = 3;
const RATE_FULL: i32 = 4;

#[derive(Clone, Default)]
struct EvrcFrame {
    lpc_flag: u8,
    lsp: [u16; 4],
    pitch_delay: u8,
    delay_diff: u8,
    acb_gain: [u8; 3],
    fcb_shape: [[u16; 4]; 3],
    fcb_gain: [u8; 3],
    energy_gain: u8,
    tty: u8,
}

struct EvrcState {
    postfilter: bool,
    bitrate: i32,
    last_valid_bitrate: i32,
    frame: EvrcFrame,
    lspf: [f32; FILTER_ORDER],
    prev_lspf: [f32; FILTER_ORDER],
    synthesis: [f32; FILTER_ORDER],
    postfilter_fir: [f32; FILTER_ORDER],
    postfilter_iir: [f32; FILTER_ORDER],
    postfilter_residual: [f32; ACB_SIZE + SUBFRAME_SIZE],
    pitch_delay: f32,
    prev_pitch_delay: f32,
    avg_acb_gain: f32,
    avg_fcb_gain: f32,
    pitch: [f32; PITCH_BUF],
    pitch_back: [f32; ACB_SIZE],
    interpolation_coeffs: [f32; 136],
    energy_vector: [f32; NB_SUBFRAMES],
    fade_scale: f32,
    last: f32,
    prev_energy_gain: u8,
    prev_error_flag: bool,
    warned: bool,
}

fn buf_size2bitrate(buf_size: usize) -> i32 {
    match buf_size {
        23 => RATE_FULL,
        11 => RATE_HALF,
        6 => RATE_QUARTER,
        3 => RATE_QUANT,
        1 => SILENCE,
        _ => RATE_ERRS,
    }
}

fn determine_bitrate(st: &mut EvrcState, buf: &[u8]) -> (i32, usize) {
    // returns (bitrate, bytes_consumed_of_header)
    let mut bitrate = buf_size2bitrate(buf.len());
    if bitrate >= 0 {
        if bitrate > buf[0] as i32 {
            if !st.warned {
                st.warned = true;
            }
            bitrate = buf[0] as i32;
        } else if bitrate < buf[0] as i32 {
            return (RATE_ERRS, 0);
        }
        (bitrate, 1)
    } else if buf_size2bitrate(buf.len() + 1) >= 0 {
        (buf_size2bitrate(buf.len() + 1), 0)
    } else {
        (RATE_ERRS, 0)
    }
}

fn unpack_frame(gb: &mut GetBitContext, bitrate: i32, frame: &mut EvrcFrame) {
    match bitrate {
        RATE_FULL => {
            frame.lpc_flag = gb.get_bits1() as u8;
            frame.lsp[0] = gb.get_bits(6) as u16;
            frame.lsp[1] = gb.get_bits(6) as u16;
            frame.lsp[2] = gb.get_bits(9) as u16;
            frame.lsp[3] = gb.get_bits(7) as u16;
            frame.pitch_delay = gb.get_bits(7) as u8;
            frame.delay_diff = gb.get_bits(5) as u8;
            for i in 0..3 {
                frame.acb_gain[i] = gb.get_bits(3) as u8;
                frame.fcb_shape[i][0] = gb.get_bits(8) as u16;
                frame.fcb_shape[i][1] = gb.get_bits(8) as u16;
                frame.fcb_shape[i][2] = gb.get_bits(8) as u16;
                frame.fcb_shape[i][3] = gb.get_bits(11) as u16;
                frame.fcb_gain[i] = gb.get_bits(5) as u8;
            }
            frame.tty = gb.get_bits1() as u8;
        }
        RATE_HALF => {
            frame.lsp[0] = gb.get_bits(7) as u16;
            frame.lsp[1] = gb.get_bits(7) as u16;
            frame.lsp[2] = gb.get_bits(8) as u16;
            frame.pitch_delay = gb.get_bits(7) as u8;
            for i in 0..3 {
                frame.acb_gain[i] = gb.get_bits(3) as u8;
                frame.fcb_shape[i][0] = gb.get_bits(10) as u16;
                frame.fcb_gain[i] = gb.get_bits(4) as u8;
            }
        }
        RATE_QUANT => {
            frame.lsp[0] = gb.get_bits(4) as u16;
            frame.lsp[1] = gb.get_bits(4) as u16;
            frame.energy_gain = gb.get_bits(8) as u8;
        }
        _ => {}
    }
}

fn decode_lspf(st: &mut EvrcState) -> Result<(), ()> {
    let bitrate = st.bitrate;
    let mut k = 0usize;
    // (codebook flat data, row_size) per split, per bitrate.
    // Full: cb1[64][2], cb2[64][2], cb3[512][3], cb4[128][3]
    // Half: cb1[128][3], cb2[128][3], cb3[256][4]
    // Quant: cb1[16][5], cb2[16][5]
    macro_rules! fill {
        ($cb:expr, $idx:expr) => {{
            let row = &$cb[$idx as usize];
            for &v in row.iter() {
                st.lspf[k] = v;
                k += 1;
            }
        }};
    }
    match bitrate {
        RATE_FULL => {
            fill!(T::LSPQ_FULL_CB1, st.frame.lsp[0]);
            fill!(T::LSPQ_FULL_CB2, st.frame.lsp[1]);
            fill!(T::LSPQ_FULL_CB3, st.frame.lsp[2]);
            fill!(T::LSPQ_FULL_CB4, st.frame.lsp[3]);
        }
        RATE_HALF => {
            fill!(T::LSPQ_HALF_CB1, st.frame.lsp[0]);
            fill!(T::LSPQ_HALF_CB2, st.frame.lsp[1]);
            fill!(T::LSPQ_HALF_CB3, st.frame.lsp[2]);
        }
        RATE_QUANT => {
            fill!(T::LSPQ_QUANT_CB1, st.frame.lsp[0]);
            fill!(T::LSPQ_QUANT_CB2, st.frame.lsp[1]);
        }
        _ => return Err(()),
    }
    for i in 1..FILTER_ORDER {
        if st.lspf[i] <= st.lspf[i - 1] {
            return Err(());
        }
    }
    // min separation at splits
    let splits: &[usize] = match bitrate {
        RATE_FULL => &[2, 4, 7],
        RATE_HALF => &[3, 6],
        RATE_QUANT => &[5],
        _ => &[],
    };
    for &k in splits {
        if st.lspf[k] - st.lspf[k - 1] <= MIN_LSP_SEP {
            return Err(());
        }
    }
    Ok(())
}

const LSP_INTERP: [f32; 3] = [0.1667, 0.5, 0.8333];

fn interpolate_lsp(ilsp: &mut [f32; FILTER_ORDER], lsp: &[f32; FILTER_ORDER],
                   prev: &[f32; FILTER_ORDER], index: usize) {
    let f = LSP_INTERP[index];
    for i in 0..FILTER_ORDER {
        ilsp[i] = (1.0 - f) * prev[i] + f * lsp[i];
    }
}

const D_INTERP: [f32; 5] = [0.0, 0.3313, 0.6625, 1.0, 1.0];

fn interpolate_delay(dst: &mut [f32; 3], current: f32, prev: f32, index: usize) {
    for n in 0..3 {
        let f = D_INTERP[index + n];
        dst[n] = (1.0 - f) * prev + f * current;
    }
}

fn decode_predictor_coeffs(ilspf: &[f32; FILTER_ORDER], ilpc: &mut [f32; FILTER_ORDER]) {
    // ff_acelp_lsf2lspd: lsp[i] = cos(2*pi*lsf[i]) (double)
    let mut lsp = [0f64; FILTER_ORDER];
    for i in 0..FILTER_ORDER {
        lsp[i] = (2.0 * std::f64::consts::PI * ilspf[i] as f64).cos();
    }
    let mut a = [0f32; FILTER_ORDER / 2 + 1];
    let mut b = [0f32; FILTER_ORDER / 2 + 1];
    let mut a1 = [0f32; FILTER_ORDER / 2];
    let mut a2 = [0f32; FILTER_ORDER / 2];
    let mut b1 = [0f32; FILTER_ORDER / 2];
    let mut b2 = [0f32; FILTER_ORDER / 2];

    for k in 0..=FILTER_ORDER {
        a[0] = if k < 2 { 0.25 } else { 0.0 };
        b[0] = if k < 2 {
            if k < 1 { 0.25 } else { -0.25 }
        } else {
            0.0
        };
        for i in 0..FILTER_ORDER / 2 {
            a[i + 1] = a[i] - 2.0 * lsp[i * 2] as f32 * a1[i] + a2[i];
            b[i + 1] = b[i] - 2.0 * lsp[i * 2 + 1] as f32 * b1[i] + b2[i];
            a2[i] = a1[i];
            a1[i] = a[i];
            b2[i] = b1[i];
            b1[i] = b[i];
        }
        if k > 0 {
            ilpc[k - 1] = 2.0 * (a[FILTER_ORDER / 2] + b[FILTER_ORDER / 2]);
        }
    }
}

fn bl_intrp(coeffs: &[f32; 136], pitch: &[f32; PITCH_BUF], ex_pos: usize, delay: f32) -> f32 {
    let offset = delay.round() as i32; // lrintf
    let mut t = ((offset as f32 - delay + 0.5) * 8.0 + 0.5) as i16;
    let mut offset = offset;
    if t == 8 {
        t = 0;
        offset -= 1;
    }
    let f_start = ex_pos as i32 - offset - 8;
    let coef_idx = t as usize * 17;
    let mut sum = 0.0f32;
    for i in 0..17 {
        let idx = (f_start + i as i32) as usize;
        let v = if idx < pitch.len() { pitch[idx] } else { 0.0 };
        sum += coeffs[coef_idx + i] * v;
    }
    sum
}

fn acb_excitation(coeffs: &[f32; 136], pitch: &mut [f32; PITCH_BUF], base: usize, gain: f32,
                  delay: &[f32; 3], length: usize) {
    // C writes directly into the pitch buffer at `base` (incl. length+10 samples);
    // later reads in this call see those writes.
    let dpr = length as f32;
    let invl = 1.0 / length as f32;
    let denom0 = (delay[1] - delay[0]) * invl;
    for i in 0..length {
        let locdelay = delay[0] + i as f32 * denom0;
        pitch[base + i] = bl_intrp(coeffs, pitch, base + i, locdelay);
    }
    let denom1 = (delay[2] - delay[1]) * invl;
    for i in length..length + 10 {
        let locdelay = delay[1] + (i as f32 - dpr) * denom1;
        pitch[base + i] = bl_intrp(coeffs, pitch, base + i, locdelay);
    }
    for i in 0..length {
        pitch[base + i] *= gain;
    }
}

fn decode_8_pulses_35bits(fixed_index: &[u16; 4], cod: &mut [f32]) {
    let offset = ((fixed_index[3] >> 9) & 3) as usize;
    for i in 0..3 {
        let pos1 = ((fixed_index[i] & 0x7f) as usize / 11) * 5 + ((i + offset) % 5);
        let pos2 = ((fixed_index[i] & 0x7f) as usize % 11) * 5 + ((i + offset) % 5);
        cod[pos1] = if fixed_index[i] & 0x80 != 0 { -1.0 } else { 1.0 };
        if pos2 < pos1 {
            cod[pos2] = -cod[pos1];
        } else {
            cod[pos2] += cod[pos1];
        }
    }
    let pos1 = ((fixed_index[3] & 0x7f) as usize / 11) * 5 + ((3 + offset) % 5);
    let pos2 = ((fixed_index[3] & 0x7f) as usize % 11) * 5 + ((4 + offset) % 5);
    cod[pos1] = if fixed_index[3] & 0x100 != 0 { -1.0 } else { 1.0 };
    cod[pos2] = if fixed_index[3] & 0x80 != 0 { -1.0 } else { 1.0 };
}

fn decode_3_pulses_10bits(fixed_index: u16, cod: &mut [f32]) {
    let sign = if fixed_index & 0x200 != 0 { -1.0 } else { 1.0 };
    let pos = ((fixed_index & 0x7) as usize) * 7 + 4;
    cod[pos] += sign;
    let pos = (((fixed_index >> 3) & 0x7) as usize) * 7 + 2;
    cod[pos] -= sign;
    let pos = (((fixed_index >> 6) & 0x7) as usize) * 7;
    cod[pos] += sign;
}

fn fcb_excitation(bitrate: i32, codebook: &[u16; 4], excitation: &mut [f32],
                  pitch_gain: f32, pitch_lag: usize, subframe_size: usize) {
    if bitrate == RATE_FULL {
        decode_8_pulses_35bits(codebook, excitation);
    } else {
        decode_3_pulses_10bits(codebook[0], excitation);
    }
    let pitch_gain = pitch_gain.clamp(0.2, 0.9);
    // NOTE: C writes excitation[i] for i in pitch_lag..subframe using already-updated
    // values (in-place recurrence). excitation here is a scratch of SUBFRAME_SIZE+6.
    for i in pitch_lag..subframe_size {
        excitation[i] += pitch_gain * excitation[i - pitch_lag];
    }
}

fn synthesis_filter(input: &[f32], coeffs: &[f32; FILTER_ORDER], memory: &mut [f32; FILTER_ORDER],
                    samples: &mut [f32]) {
    let n = samples.len();
    for i in 0..n {
        let mut s = input[i];
        for j in (1..FILTER_ORDER).rev() {
            s -= coeffs[j] * memory[j];
            memory[j] = memory[j - 1];
        }
        s -= coeffs[0] * memory[0];
        memory[0] = s;
        samples[i] = s;
    }
}

fn bandwidth_expansion(coeff: &mut [f32; FILTER_ORDER], inbuf: &[f32; FILTER_ORDER], gamma: f32) {
    let mut fac = gamma;
    for i in 0..FILTER_ORDER {
        coeff[i] = inbuf[i] * fac;
        fac *= gamma;
    }
}

fn residual_filter(input: &[f32], coef: &[f32; FILTER_ORDER], memory: &mut [f32; FILTER_ORDER],
                   output: &mut [f32]) {
    let n = output.len();
    for i in 0..n {
        let mut sum = input[i];
        for j in (1..FILTER_ORDER).rev() {
            sum += coef[j] * memory[j];
            memory[j] = memory[j - 1];
        }
        sum += coef[0] * memory[0];
        memory[0] = input[i];
        output[i] = sum;
    }
}

struct PfCoeff {
    tilt: f32,
    ltgain: f32,
    p1: f32,
    p2: f32,
}

const POSTFILTER_COEFFS: [PfCoeff; 5] = [
    PfCoeff { tilt: 0.0, ltgain: 0.0, p1: 0.0, p2: 0.0 },
    PfCoeff { tilt: 0.0, ltgain: 0.0, p1: 0.57, p2: 0.57 },
    PfCoeff { tilt: 0.0, ltgain: 0.0, p1: 0.0, p2: 0.0 },
    PfCoeff { tilt: 0.35, ltgain: 0.50, p1: 0.50, p2: 0.75 },
    PfCoeff { tilt: 0.20, ltgain: 0.50, p1: 0.57, p2: 0.75 },
];

fn postfilter(st: &mut EvrcState, inp: &[f32], coeff: &[f32; FILTER_ORDER], out: &mut [f32],
              idx: usize, pfc: &PfCoeff, length: usize) {
    let mut wcoef1 = [0f32; FILTER_ORDER];
    let mut wcoef2 = [0f32; FILTER_ORDER];
    bandwidth_expansion(&mut wcoef1, coeff, pfc.p1);
    bandwidth_expansion(&mut wcoef2, coeff, pfc.p2);

    let mut tilt = pfc.tilt;
    let mut sum2 = 0.0f32;
    for i in 0..length - 1 {
        sum2 += inp[i] * inp[i + 1];
    }
    if sum2 < 0.0 {
        tilt = 0.0;
    }
    let mut scratch = vec![0f32; length];
    for i in 0..length {
        scratch[i] = inp[i] - tilt * st.last;
        st.last = inp[i];
    }

    // residual_filter into postfilter_residual[ACB_SIZE..]
    let resid_in = scratch.clone();
    let mut resid_out = vec![0f32; length];
    residual_filter(&resid_in, &wcoef1, &mut st.postfilter_fir, &mut resid_out);
    st.postfilter_residual[ACB_SIZE..ACB_SIZE + length].copy_from_slice(&resid_out);

    // long-term postfilter search
    let mut sum1 = 0.0f32;
    let mut best = idx;
    let lo = MIN_DELAY.min(idx.saturating_sub(3) as i32) as usize;
    let hi = MAX_DELAY.max((idx + 3) as i32) as usize;
    for i in lo..=hi {
        let mut s = 0.0f32;
        for n in ACB_SIZE..ACB_SIZE + length {
            s += st.postfilter_residual[n] * st.postfilter_residual[n - i];
        }
        if s > sum1 {
            sum1 = s;
            best = i;
        }
    }
    let mut s1 = 0.0f32;
    for i in ACB_SIZE..ACB_SIZE + length {
        s1 += st.postfilter_residual[i - best] * st.postfilter_residual[i - best];
    }
    let mut s2 = 0.0f32;
    for i in ACB_SIZE..ACB_SIZE + length {
        s2 += st.postfilter_residual[i] * st.postfilter_residual[i - best];
    }

    let mut temp = vec![0f32; length];
    if s2 * s1 == 0.0 || st.bitrate == RATE_QUANT {
        temp.copy_from_slice(&st.postfilter_residual[ACB_SIZE..ACB_SIZE + length]);
    } else {
        let mut gamma = s2 / s1;
        if gamma < 0.5 {
            temp.copy_from_slice(&st.postfilter_residual[ACB_SIZE..ACB_SIZE + length]);
        } else {
            gamma = gamma.min(1.0);
            for i in 0..length {
                temp[i] = st.postfilter_residual[ACB_SIZE + i]
                    + gamma * pfc.ltgain * st.postfilter_residual[ACB_SIZE + i - best];
            }
        }
    }

    scratch.copy_from_slice(&temp);
    let mut mem = st.postfilter_iir;
    let mut scratch2 = vec![0f32; length];
    synthesis_filter(&scratch.clone(), &wcoef2, &mut mem, &mut scratch2);

    let (mut sum1, mut sum2) = (0.0f32, 0.0f32);
    for i in 0..length {
        sum1 += inp[i] * inp[i];
        sum2 += scratch2[i] * scratch2[i];
    }
    let gain = if sum2 != 0.0 { (sum1 / sum2).sqrt() } else { 1.0 };
    for i in 0..length {
        temp[i] *= gain;
    }

    synthesis_filter(&temp.clone(), &wcoef2, &mut st.postfilter_iir, out);

    st.postfilter_residual.copy_within(length..length + ACB_SIZE, 0);
}

fn frame_erasure(st: &mut EvrcState, samples: &mut [f32]) {
    let mut ilspf = [0f32; FILTER_ORDER];
    let mut ilpc = [0f32; FILTER_ORDER];
    let mut idelay = [0f32; NB_SUBFRAMES];

    for i in 0..FILTER_ORDER {
        if st.bitrate != RATE_QUANT {
            st.lspf[i] = st.prev_lspf[i] * 0.875 + 0.125 * (i as f32 + 1.0) * 0.048;
        } else {
            st.lspf[i] = st.prev_lspf[i];
        }
    }
    if st.prev_error_flag {
        st.avg_acb_gain *= 0.75;
    }
    if st.bitrate == RATE_FULL {
        st.pitch_back.copy_from_slice(&st.pitch[..ACB_SIZE]);
    }
    if st.last_valid_bitrate == RATE_QUANT {
        st.bitrate = RATE_QUANT;
    } else {
        st.bitrate = RATE_FULL;
    }

    if st.bitrate == RATE_FULL || st.bitrate == RATE_HALF {
        st.pitch_delay = st.prev_pitch_delay;
    } else {
        let mut sum = 0.0f32;
        idelay = [MIN_DELAY as f32; NB_SUBFRAMES];
        for i in 0..NB_SUBFRAMES {
            sum += T::EVRC_ENERGY_QUANT[st.prev_energy_gain as usize][i];
        }
        sum /= NB_SUBFRAMES as f32;
        sum = 10f32.powf(sum);
        for i in 0..NB_SUBFRAMES {
            st.energy_vector[i] = sum;
        }
    }

    if (st.pitch_delay - st.prev_pitch_delay).abs() > 15.0 {
        st.prev_pitch_delay = st.pitch_delay;
    }

    let mut out_pos = 0usize;
    for i in 0..NB_SUBFRAMES {
        let subframe_size = T::SUBFRAME_SIZES[i];
        interpolate_lsp(&mut ilspf, &st.lspf, &st.prev_lspf, i);

        if st.bitrate != RATE_QUANT {
            if st.avg_acb_gain < 0.3 {
                idelay[0] = T::ESTIMATION_DELAY[i];
                idelay[1] = T::ESTIMATION_DELAY[i + 1];
                idelay[2] = T::ESTIMATION_DELAY[i + 2];
            } else {
                interpolate_delay(&mut idelay, st.pitch_delay, st.prev_pitch_delay, i);
            }
        }
        let pitch_lag = ((idelay[1] + idelay[0]) / 2.0).round() as usize;
        decode_predictor_coeffs(&ilspf, &mut ilpc);

        if st.bitrate != RATE_QUANT {
            acb_excitation(&st.interpolation_coeffs.clone(), &mut st.pitch, ACB_SIZE, st.avg_acb_gain, &idelay, subframe_size);
            for j in 0..subframe_size {
                st.pitch[ACB_SIZE + j] *= st.fade_scale;
            }
            st.fade_scale = (st.fade_scale - 0.05).max(0.0);
        } else {
            for j in 0..subframe_size {
                st.pitch[ACB_SIZE + j] = st.energy_vector[i];
            }
        }

        st.pitch.copy_within(subframe_size..subframe_size + ACB_SIZE, 0);

        if st.bitrate != RATE_QUANT && st.avg_acb_gain < 0.4 {
            let f = 0.1 * st.avg_fcb_gain;
            for j in 0..subframe_size {
                st.pitch[ACB_SIZE + j] += f;
            }
        } else if st.bitrate == RATE_QUANT {
            for j in 0..subframe_size {
                st.pitch[ACB_SIZE + j] = st.energy_vector[i];
            }
        }

        let mut tmp = [0f32; SUBFRAME_SIZE + 6];
        let inp: Vec<f32> = st.pitch[ACB_SIZE..ACB_SIZE + subframe_size].to_vec();
        synthesis_filter(&inp, &ilpc, &mut st.synthesis, &mut tmp[..subframe_size]);
        let pfc = &POSTFILTER_COEFFS[st.bitrate as usize];
        let tmpv: Vec<f32> = tmp[..subframe_size].to_vec();
        postfilter(st, &tmpv, &ilpc, &mut samples[out_pos..out_pos + subframe_size],
                   pitch_lag, pfc, subframe_size);
        out_pos += subframe_size;
    }
}

pub struct EvrcDecoder {
    st: Option<EvrcState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for EvrcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl EvrcDecoder {
    pub fn new() -> Self {
        EvrcDecoder { st: None, queue: VecDeque::new(), flushed: false }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<(), i32> {
        let st = self.st.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let mut samples = [0f32; 160];
        let mut error_flag = false;

        let (bitrate, hdr) = determine_bitrate(st, data);
        st.bitrate = bitrate;
        let mut erasure = false;
        if bitrate == RATE_ERRS {
            erasure = true;
        } else if bitrate <= SILENCE || bitrate == RATE_QUARTER {
            erasure = true;
        } else if bitrate == RATE_QUANT && st.last_valid_bitrate == RATE_FULL && !st.prev_error_flag {
            erasure = true;
        }

        if !erasure {
            let buf = &data[hdr..];
            let mut gb = GetBitContext::init_get_bits(buf);
            st.frame = EvrcFrame::default();
            unpack_frame(&mut gb, bitrate, &mut st.frame);

            if bitrate != RATE_QUANT {
                let f = &st.frame;
                let all_zero = f.lpc_flag == 0 && f.lsp.iter().all(|&x| x == 0)
                    && f.pitch_delay == 0 && f.delay_diff == 0
                    && f.acb_gain.iter().all(|&x| x == 0)
                    && f.fcb_shape.iter().all(|s| s.iter().all(|&x| x == 0))
                    && f.fcb_gain.iter().all(|&x| x == 0) && f.tty == 0;
                if all_zero {
                    erasure = true;
                }
            } else if st.frame.lsp[0] == 0xf && st.frame.lsp[1] == 0xf && st.frame.energy_gain == 0xff {
                erasure = true;
            }

            if !erasure && decode_lspf(st).is_err() {
                erasure = true;
            }

            if !erasure {
                let mut idelay = [0f32; NB_SUBFRAMES];
                if bitrate == RATE_FULL || bitrate == RATE_HALF {
                    if st.frame.pitch_delay as i32 > MAX_DELAY - MIN_DELAY {
                        erasure = true;
                    }
                    st.pitch_delay = st.frame.pitch_delay as f32 + MIN_DELAY as f32;
                    if st.frame.delay_diff != 0 {
                        let p = st.pitch_delay as i32 - st.frame.delay_diff as i32 + 16;
                        if p < MIN_DELAY || p > MAX_DELAY {
                            erasure = true;
                        }
                    }
                    if st.frame.delay_diff != 0 && bitrate == RATE_FULL && st.prev_error_flag && !erasure {
                        st.pitch[..ACB_SIZE].copy_from_slice(&st.pitch_back);
                        for v in st.pitch[ACB_SIZE..].iter_mut() { *v = 0.0; }
                        let delay = st.prev_pitch_delay;
                        st.prev_pitch_delay = delay - st.frame.delay_diff as f32 + 16.0;
                        let mut delay = delay;
                        if (st.pitch_delay - delay).abs() > 15.0 {
                            delay = st.pitch_delay;
                        }
                        for i in 0..NB_SUBFRAMES {
                            let subframe_size = T::SUBFRAME_SIZES[i];
                            interpolate_delay(&mut idelay, delay, st.prev_pitch_delay, i);
                            acb_excitation(&st.interpolation_coeffs.clone(), &mut st.pitch, ACB_SIZE, st.avg_acb_gain, &idelay, subframe_size);
                            st.pitch.copy_within(subframe_size..subframe_size + ACB_SIZE, 0);
                        }
                    }
                    if (st.pitch_delay - st.prev_pitch_delay).abs() > 15.0 {
                        st.prev_pitch_delay = st.pitch_delay;
                    }
                    st.avg_acb_gain = 0.0;
                    st.avg_fcb_gain = 0.0;
                } else {
                    idelay = [MIN_DELAY as f32; NB_SUBFRAMES];
                    for i in 0..NB_SUBFRAMES {
                        st.energy_vector[i] =
                            10f32.powf(T::EVRC_ENERGY_QUANT[st.frame.energy_gain as usize][i]);
                    }
                    st.prev_energy_gain = st.frame.energy_gain;
                }

                if !erasure {
                    let mut out_pos = 0usize;
                    for i in 0..NB_SUBFRAMES {
                        let subframe_size = T::SUBFRAME_SIZES[i];
                        let mut ilspf = [0f32; FILTER_ORDER];
                        let mut ilpc = [0f32; FILTER_ORDER];
                        interpolate_lsp(&mut ilspf, &st.lspf, &st.prev_lspf, i);
                        if bitrate != RATE_QUANT {
                            interpolate_delay(&mut idelay, st.pitch_delay, st.prev_pitch_delay, i);
                        }
                        let pitch_lag = ((idelay[1] + idelay[0]) / 2.0).round() as usize;
                        decode_predictor_coeffs(&ilspf, &mut ilpc);
                        if st.frame.lpc_flag != 0 && st.prev_error_flag {
                            let mut tmpc = ilpc;
                            bandwidth_expansion(&mut tmpc, &ilpc, 0.75);
                            ilpc = tmpc;
                        }
                        if bitrate != RATE_QUANT {
                            let mut tmp = [0f32; SUBFRAME_SIZE + 6];
                            let f = ((if bitrate == RATE_HALF { 0.5f32 } else { 0.25f32 })
                                * (st.frame.fcb_gain[i] as f32 + 1.0)).exp();
                            let acb_sum = T::PITCH_GAIN_VQ[st.frame.acb_gain[i] as usize];
                            st.avg_acb_gain += acb_sum / NB_SUBFRAMES as f32;
                            st.avg_fcb_gain += f / NB_SUBFRAMES as f32;
                            acb_excitation(&st.interpolation_coeffs.clone(), &mut st.pitch, ACB_SIZE, acb_sum, &idelay, subframe_size);
                            fcb_excitation(bitrate, &st.frame.fcb_shape[i], &mut tmp, acb_sum, pitch_lag, subframe_size);
                            for j in 0..subframe_size {
                                st.pitch[ACB_SIZE + j] += f * tmp[j];
                            }
                            st.fade_scale = (st.fade_scale + 0.2).min(1.0);
                        } else {
                            for j in 0..subframe_size {
                                st.pitch[ACB_SIZE + j] = st.energy_vector[i];
                            }
                        }
                        st.pitch.copy_within(subframe_size..subframe_size + ACB_SIZE, 0);
                        let inp: Vec<f32> = st.pitch[ACB_SIZE..ACB_SIZE + subframe_size].to_vec();
                        if st.postfilter {
                            let mut tmp = [0f32; SUBFRAME_SIZE + 6];
                            synthesis_filter(&inp, &ilpc, &mut st.synthesis, &mut tmp[..subframe_size]);
                            let tmpv: Vec<f32> = tmp[..subframe_size].to_vec();
                            let pfc = &POSTFILTER_COEFFS[bitrate as usize];
                            postfilter(st, &tmpv, &ilpc, &mut samples[out_pos..out_pos + subframe_size],
                                       pitch_lag, pfc, subframe_size);
                        } else {
                            synthesis_filter(&inp, &ilpc, &mut st.synthesis,
                                             &mut samples[out_pos..out_pos + subframe_size]);
                        }
                        out_pos += subframe_size;
                    }
                }
            }
        }

        if erasure {
            error_flag = true;
            frame_erasure(st, &mut samples);
        }

        st.prev_lspf = st.lspf;
        st.prev_error_flag = error_flag;
        st.last_valid_bitrate = st.bitrate;
        if st.bitrate != RATE_QUANT {
            st.prev_pitch_delay = st.pitch_delay;
        }
        for s in samples.iter_mut() {
            *s /= 32768.0;
        }

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("flt");
        frame.nb_samples = 160;
        frame.channels = 1;
        frame.sample_rate = 8000;
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for EvrcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let mut st = EvrcState {
            postfilter: true,
            bitrate: 0,
            last_valid_bitrate: RATE_QUANT,
            frame: EvrcFrame::default(),
            lspf: [0.0; FILTER_ORDER],
            prev_lspf: [0.0; FILTER_ORDER],
            synthesis: [0.0; FILTER_ORDER],
            postfilter_fir: [0.0; FILTER_ORDER],
            postfilter_iir: [0.0; FILTER_ORDER],
            postfilter_residual: [0.0; ACB_SIZE + SUBFRAME_SIZE],
            pitch_delay: 0.0,
            prev_pitch_delay: 40.0,
            avg_acb_gain: 0.0,
            avg_fcb_gain: 0.0,
            pitch: [0.0; PITCH_BUF],
            pitch_back: [0.0; ACB_SIZE],
            interpolation_coeffs: [0.0; 136],
            energy_vector: [0.0; NB_SUBFRAMES],
            fade_scale: 1.0,
            last: 0.0,
            prev_energy_gain: 0,
            prev_error_flag: false,
            warned: false,
        };
        for i in 0..FILTER_ORDER {
            st.prev_lspf[i] = (i as f32 + 1.0) * 0.048;
        }
        let denom = 2.0f32 / 17.0;
        let mut idx = 0usize;
        for i in 0..8 {
            let tt = (i as f32 - 4.0) / 8.0;
            for n in -8..=8 {
                let arg1 = std::f32::consts::PI * 0.9 * (tt - n as f32);
                let arg2 = std::f32::consts::PI * (tt - n as f32);
                let mut v = 0.9f32;
                if arg1 != 0.0 {
                    v *= (0.54 + 0.46 * (arg2 * denom).cos()) * arg1.sin() / arg1;
                }
                st.interpolation_coeffs[idx] = v;
                idx += 1;
            }
        }
        let _ = par;
        self.st = Some(st);
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.st.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = pkt.data().to_vec();
                self.decode_frame_inner(&data)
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
        AV_CODEC_ID_EVRC
    }

    fn name(&self) -> &'static str {
        "evrc"
    }
}
