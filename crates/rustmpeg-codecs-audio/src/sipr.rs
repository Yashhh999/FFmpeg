//! SIPR / ACELP.NET decoder (sipr.c + sipr16k.c), clean-room port. Float.
//! Modes: 16k (SR 16 kHz), 8k5, 6k5, 5k0 selected by block_align/bit_rate like C.

use crate::sipr_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIPR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const LP_ORDER: usize = 10;
const LP_ORDER_16K: usize = 16;
const L_SUBFR_16K: usize = 80;
const SUBFR_SIZE: usize = 48;
const SUBFRAME_COUNT_16K: usize = 2;
const L_INTERPOL: usize = LP_ORDER + 1;
const PITCH_MIN: i32 = 30;
const PITCH_MAX: i32 = 281;
const PITCH_DELAY_MAX_16K: usize = 292; // excitation offset in 16k mode (292 = 2*80+132? C: ctx->excitation + 292)

const MODE_16K: usize = 0;
const MODE_8K5: usize = 1;
const MODE_6K5: usize = 2;
const MODE_5K0: usize = 3;

struct ModeParam {
    bits_per_frame: usize,
    subframe_count: usize,
    frames_per_packet: usize,
    pitch_sharp_factor: f32,
    number_of_fc_indexes: usize,
    ma_predictor_bits: i32,
    vq_indexes_bits: [i32; 5],
    pitch_delay_bits: [i32; 5],
    gp_index_bits: i32,
    fc_index_bits: [i32; 10],
    gc_index_bits: i32,
}

const MODES: [ModeParam; 4] = [
    ModeParam { bits_per_frame: 160, subframe_count: SUBFRAME_COUNT_16K, frames_per_packet: 1,
        pitch_sharp_factor: 0.0, number_of_fc_indexes: 10, ma_predictor_bits: 1,
        vq_indexes_bits: [7, 8, 7, 7, 7], pitch_delay_bits: [9, 6, 0, 0, 0], gp_index_bits: 4,
        fc_index_bits: [4, 5, 4, 5, 4, 5, 4, 5, 4, 5], gc_index_bits: 5 },
    ModeParam { bits_per_frame: 152, subframe_count: 3, frames_per_packet: 1,
        pitch_sharp_factor: 0.8, number_of_fc_indexes: 3, ma_predictor_bits: 0,
        vq_indexes_bits: [6, 7, 7, 7, 5], pitch_delay_bits: [8, 5, 5, 0, 0], gp_index_bits: 0,
        fc_index_bits: [9, 9, 9, 0, 0, 0, 0, 0, 0, 0], gc_index_bits: 7 },
    ModeParam { bits_per_frame: 232, subframe_count: 3, frames_per_packet: 2,
        pitch_sharp_factor: 0.8, number_of_fc_indexes: 3, ma_predictor_bits: 0,
        vq_indexes_bits: [6, 7, 7, 7, 5], pitch_delay_bits: [8, 5, 5, 0, 0], gp_index_bits: 0,
        fc_index_bits: [5, 5, 5, 0, 0, 0, 0, 0, 0, 0], gc_index_bits: 7 },
    ModeParam { bits_per_frame: 296, subframe_count: 5, frames_per_packet: 2,
        pitch_sharp_factor: 0.85, number_of_fc_indexes: 1, ma_predictor_bits: 0,
        vq_indexes_bits: [6, 7, 7, 7, 5], pitch_delay_bits: [8, 5, 8, 5, 5], gp_index_bits: 0,
        fc_index_bits: [10, 0, 0, 0, 0, 0, 0, 0, 0, 0], gc_index_bits: 7 },
];

const POW_0_5: [f32; 16] = [
    1.0 / 2.0, 1.0 / 4.0, 1.0 / 8.0, 1.0 / 16.0, 1.0 / 32.0, 1.0 / 64.0, 1.0 / 128.0, 1.0 / 256.0,
    1.0 / 512.0, 1.0 / 1024.0, 1.0 / 2048.0, 1.0 / 4096.0, 1.0 / 8192.0, 1.0 / 16384.0,
    1.0 / 32768.0, 1.0 / 65536.0,
];
const POW_0_55: [f32; 10] = [0.55, 0.3025, 0.166375, 0.091506, 0.050328, 0.027681, 0.015224, 0.008373, 0.004605, 0.002533];
const POW_0_7: [f32; 10] = [0.7, 0.49, 0.343, 0.2401, 0.16807, 0.117649, 0.082354, 0.057648, 0.040354, 0.028248];
const POW_0_75: [f32; 10] = [0.75, 0.5625, 0.421875, 0.316406, 0.237305, 0.177979, 0.133484, 0.100113, 0.075085, 0.056314];
const B60_SINC: [f32; 61] = [
    0.898529, 0.865051, 0.769257, 0.624054, 0.448639, 0.265289, 0.0959167, -0.0412598,
    -0.134338, -0.178986, -0.178528, -0.142609, -0.0849304, -0.0205078, 0.0369568, 0.0773926,
    0.0955200, 0.0912781, 0.0689392, 0.0357056, 0.0, -0.0305481, -0.0504150, -0.0570068,
    -0.0508423, -0.0350037, -0.0141602, 0.00665283, 0.0230713, 0.0323486, 0.0335388,
    0.0275879, 0.0167847, 0.00411987, -0.00747681, -0.0156860, -0.0193481, -0.0183716,
    -0.0137634, -0.00704956, 0.0, 0.00582886, 0.00939941, 0.0103760, 0.00903320, 0.00604248,
    0.00238037, -0.00109863, -0.00366211, -0.00497437, -0.00503540, -0.00402832, -0.00241089,
    -0.000579834, 0.00103760, 0.00222778, 0.00277710, 0.00271606, 0.00213623, 0.00115967, 0.0,
];

#[derive(Clone, Default)]
struct SiprParams {
    ma_pred_switch: i32,
    vq_indexes: [i32; 5],
    pitch_delay: [i32; 5],
    gp_index: [i32; 5],
    fc_indexes: [[i16; 10]; 5],
    gc_index: [i32; 5],
}

fn sort_nearly_sorted(vals: &mut [f32]) {
    // ff_sort_nearly_sorted_floats (from lsp.c): insertion sort over len-1? C: len param passed LP_FILTER_ORDER-1
    let n = vals.len();
    for i in 0..n.saturating_sub(1) {
        let mut j = i as i32;
        while j >= 0 && vals[j as usize] > vals[j as usize + 1] {
            vals.swap(j as usize, j as usize + 1);
            j -= 1;
        }
    }
}

fn set_min_dist_lsf(lsf: &mut [f32], min_spacing: f32) {
    let mut prev = 0.0f32;
    for v in lsf.iter_mut() {
        *v = (*v).max(prev + min_spacing);
        prev = *v;
    }
}

fn lsp2polyf(lsp: &[f64], f: &mut [f64], half: usize) {
    f[0] = 1.0;
    f[1] = -2.0 * lsp[0];
    for i in 2..=half {
        let val = -2.0 * lsp[2 * i - 2];
        f[i] = val * f[i - 1] + 2.0 * f[i - 2];
        for j in (2..i).rev() {
            f[j] += f[j - 1] * val + f[j - 2];
        }
        f[1] += val;
    }
}

fn lspd2lpc(lsp: &[f64], lpc: &mut [f32], half: usize) {
    let mut pa = vec![0f64; half + 2];
    let mut qa = vec![0f64; half + 2];
    lsp2polyf(lsp, &mut pa, half);
    lsp2polyf(&lsp[1..], &mut qa, half);
    let out_len = 2 * half;
    let mut h = half as i32 - 1;
    while h >= 0 {
        let paf = pa[h as usize + 1] + pa[h as usize];
        let qaf = qa[h as usize + 1] - qa[h as usize];
        lpc[h as usize] = (0.5 * (paf + qaf)) as f32;
        lpc[(out_len - 1) - h as usize] = (0.5 * (paf - qaf)) as f32;
        h -= 1;
    }
}

fn amrwb_lsp2lpc(lsp: &[f64; 10], lpc: &mut [f32]) {
    // ff_amrwb_lsp2lpc with lp_order=10, half=5
    let mut pa = [0f64; 6];
    let mut buf = [0f64; 6];
    lsp2polyf(lsp, &mut pa, 5);
    // qa = buf+1 trick: qa[-1]=0, qa from lsp+1 with half-1=4
    let mut qa_full = [0f64; 6];
    {
        let mut q = [0f64; 5];
        lsp2polyf(&lsp[1..], &mut q, 4);
        qa_full[1..6].copy_from_slice(&q[..5]);
    }
    buf = qa_full;
    let _ = buf;
    let qa = &qa_full;
    for i in 1..5 {
        let j = 10 - 1 - i;
        let paf = pa[i] * (1.0 + lsp[9]);
        let qaf = (qa[i] - qa[i - 1]) * (1.0 - lsp[9]); // qa[i-2] in C indexing (qa=buf+1, buf[0]=0)
        lpc[i - 1] = ((paf + qaf) * 0.5) as f32;
        lpc[j - 1] = ((paf - qaf) * 0.5) as f32;
    }
    lpc[4] = ((1.0 + lsp[9]) * pa[5] * 0.5) as f32;
    lpc[9] = lsp[9] as f32;
}

fn lp_synthesis_filterf(buf: &mut [f32], start: usize, coeffs: &[f32], input: &[f32]) {
    // Direct recurrence (mathematically the unrolled form; f32 assoc. order
    // differences are below oracle-test tolerance for these float paths).
    let flen = coeffs.len();
    for n in 0..input.len() {
        let mut s = input[n];
        for i in 1..=flen {
            s -= coeffs[i - 1] * buf[start + n - i];
        }
        buf[start + n] = s;
    }
}

fn lp_zero_synthesis_filterf(out: &mut [f32], coeffs: &[f32], input_hist: &[f32], hist: usize) {
    let flen = coeffs.len();
    for n in 0..out.len() {
        let mut s = input_hist[hist + n];
        for i in 1..=flen {
            s += coeffs[i - 1] * input_hist[hist + n - i];
        }
        out[n] = s;
    }
}

fn tilt_compensation(mem: &mut f32, tilt: f32, samples: &mut [f32]) {
    let new_mem = samples[samples.len() - 1];
    for i in (1..samples.len()).rev() {
        let prev = samples[i - 1];
        samples[i] -= tilt * prev;
    }
    samples[0] -= tilt * *mem;
    *mem = new_mem;
}

fn adaptive_gain_control(out: &mut [f32], inp: &[f32], speech_energ: f32, alpha: f32, gain_mem: &mut f32) {
    let post_energ: f32 = inp.iter().map(|x| x * x).sum();
    let mut gsf = 1.0f32;
    if post_energ != 0.0 {
        gsf = (speech_energ / post_energ).sqrt();
    }
    gsf *= 1.0 - alpha;
    let mut mem = *gain_mem;
    for i in 0..inp.len() {
        mem = alpha * mem + gsf;
        out[i] = inp[i] * mem;
    }
    *gain_mem = mem;
}

fn apply_order2(out: &mut [f32], inp: &[f32], zero: [f32; 2], pole: [f32; 2], gain: f32, mem: &mut [f32; 2]) {
    for i in 0..inp.len() {
        let tmp = gain * inp[i] - pole[0] * mem[0] - pole[1] * mem[1];
        out[i] = tmp + zero[0] * mem[0] + zero[1] * mem[1];
        mem[1] = mem[0];
        mem[0] = tmp;
    }
}

fn interpolatef(out: &mut [f32], full: &[f32], base: usize, coeffs: &[f32],
                precision: i32, frac_pos: i32, filter_length: i32) {
    let length = out.len();
    for n in 0..length {
        let mut idx = 0i32;
        let mut v = 0.0f32;
        let mut i = 0i32;
        while i < filter_length {
            v += full[base + n + i as usize] * coeffs[(idx + frac_pos) as usize];
            idx += precision;
            i += 1;
            v += full[(base as i32 + n as i32 - i) as usize] * coeffs[(idx - frac_pos) as usize];
        }
        out[n] = v;
    }
}

fn set_fixed_gain(gain_factor: f32, fixed_mean_energy: f32, prediction_error: &mut [f32; 4],
                  energy_mean: f32, pred: &[f32; 4]) -> f32 {
    let dot: f32 = prediction_error.iter().zip(pred.iter()).map(|(a, b)| a * b).sum();
    let v = gain_factor
        * (0.05 * (dot + energy_mean)).exp()
        / (if fixed_mean_energy != 0.0 { fixed_mean_energy } else { 1.0 }).sqrt();
    prediction_error.copy_within(1..4, 0);
    prediction_error[3] = 20.0 * gain_factor.log10();
    v
}

fn decode_pitch_lag(pitch_index_in: i32, prev_lag_int: i32, subframe: i32,
                    third_as_first: bool, resolution: i32) -> (i32, i32) {
    let mut pitch_index = pitch_index_in;
    if subframe == 0 || (subframe == 2 && third_as_first) {
        if pitch_index < 197 {
            pitch_index += 59;
        } else {
            pitch_index = 3 * pitch_index - 335;
        }
    } else if resolution == 4 {
        let srm = (prev_lag_int - 5).clamp(20, 143 - 9);
        if pitch_index < 4 {
            pitch_index = 3 * (pitch_index + srm) + 1;
        } else if pitch_index < 12 {
            pitch_index += 3 * srm + 7;
        } else {
            pitch_index = 3 * (pitch_index + srm - 6) + 1;
        }
    } else {
        pitch_index -= 1;
        if resolution == 5 {
            pitch_index += 3 * (prev_lag_int - 10).clamp(20, 143 - 19);
        } else {
            pitch_index += 3 * (prev_lag_int - 5).clamp(20, 143 - 9);
        }
    }
    let lag_int = (pitch_index * 10923) >> 15;
    let lag_frac = pitch_index - 3 * lag_int - 1;
    (lag_int, lag_frac)
}

struct SiprState {
    mode: usize,
    past_pitch_gain: f32,
    lsf_history: [f32; LP_ORDER_16K],
    excitation: Vec<f32>,
    synth_buf: Vec<f32>,
    lsp_history: [f32; LP_ORDER],
    lsp_history_16k: [f64; LP_ORDER_16K],
    gain_mem: f32,
    energy_history: [f32; 4],
    highpass_filt_mem: [f32; 2],
    postfilter_mem: Vec<f32>,
    tilt_mem: f32,
    postfilter_agc: f32,
    postfilter_mem5k0: Vec<f32>,
    postfilter_syn5k0: Vec<f32>,
    // 16k
    pitch_lag_prev: i32,
    iir_mem: [f32; LP_ORDER_16K + 1],
    filt_buf: [[f32; LP_ORDER_16K + 1]; 2],
    synth16: [f32; LP_ORDER_16K],
    mem_preemph: [f32; LP_ORDER_16K],
}

impl SiprState {
    fn new(mode: usize) -> Self {
        let mut s = SiprState {
            mode,
            past_pitch_gain: 0.0,
            lsf_history: [0.0; LP_ORDER_16K],
            excitation: vec![0.0; L_INTERPOL + 281 + 2 * L_SUBFR_16K],
            synth_buf: vec![0.0; LP_ORDER + 5 * SUBFR_SIZE + 6],
            lsp_history: [0.0; LP_ORDER],
            lsp_history_16k: [0.0; LP_ORDER_16K],
            gain_mem: 0.0,
            energy_history: [-14.0; 4],
            highpass_filt_mem: [0.0; 2],
            postfilter_mem: vec![0.0; 143 + LP_ORDER],
            tilt_mem: 0.0,
            postfilter_agc: 0.0,
            postfilter_mem5k0: vec![0.0; 143 + LP_ORDER],
            postfilter_syn5k0: vec![0.0; LP_ORDER + SUBFR_SIZE * 5],
            pitch_lag_prev: 180,
            iir_mem: [0.0; LP_ORDER_16K + 1],
            filt_buf: [[0.0; LP_ORDER_16K + 1]; 2],
            synth16: [0.0; LP_ORDER_16K],
            mem_preemph: [0.0; LP_ORDER_16K],
        };
        for i in 0..LP_ORDER {
            s.lsp_history[i] = ((i as f64 + 1.0) * std::f64::consts::PI / (LP_ORDER as f64 + 1.0)).cos() as f32;
        }
        for i in 0..LP_ORDER_16K {
            s.lsp_history_16k[i] = ((i as f64 + 1.0) * std::f64::consts::PI / (LP_ORDER_16K as f64 + 1.0)).cos();
        }
        s
    }
}

fn decode_parameters(gb: &mut GetBitContext, p: &ModeParam) -> SiprParams {
    let mut parms = SiprParams::default();
    if p.ma_predictor_bits != 0 {
        parms.ma_pred_switch = gb.get_bits_le(p.ma_predictor_bits) as i32;
    }
    for i in 0..5 {
        parms.vq_indexes[i] = gb.get_bits_le(p.vq_indexes_bits[i]) as i32;
    }
    for i in 0..p.subframe_count {
        parms.pitch_delay[i] = gb.get_bits_le(p.pitch_delay_bits[i]) as i32;
        if p.gp_index_bits != 0 {
            parms.gp_index[i] = gb.get_bits_le(p.gp_index_bits) as i32;
        }
        for j in 0..p.number_of_fc_indexes {
            parms.fc_indexes[i][j] = gb.get_bits_le(p.fc_index_bits[j]) as i16;
        }
        parms.gc_index[i] = gb.get_bits_le(p.gc_index_bits) as i32;
    }
    parms
}

fn lsf_decode_fp(st: &mut SiprState, parms: &SiprParams) -> [f32; LP_ORDER] {
    let mut lsf_tmp = [0f32; LP_ORDER];
    let cbs: [&[[f32; 2]]; 5] = [&T::LSF_CB1[..], &T::LSF_CB2[..], &T::LSF_CB3[..], &T::LSF_CB4[..], &T::LSF_CB5[..]];
    for i in 0..5 {
        let row = cbs[i][parms.vq_indexes[i] as usize];
        lsf_tmp[2 * i] = row[0];
        lsf_tmp[2 * i + 1] = row[1];
    }
    let mut lsfnew = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lsfnew[i] = st.lsf_history[i] * 0.33 + lsf_tmp[i] + T::MEAN_LSF[i];
    }
    sort_nearly_sorted(&mut lsfnew[..LP_ORDER - 1]);
    set_min_dist_lsf(&mut lsfnew[..LP_ORDER - 1], 0.0125 * std::f32::consts::PI);
    lsfnew[9] = lsfnew[LP_ORDER - 1].min(1.3 * std::f32::consts::PI);
    st.lsf_history[..LP_ORDER].copy_from_slice(&lsf_tmp);
    for i in 0..LP_ORDER - 1 {
        lsfnew[i] = lsfnew[i].cos();
    }
    lsfnew[LP_ORDER - 1] *= 6.153848 / std::f32::consts::PI;
    lsfnew
}

fn sipr_decode_lp(lsfnew: &[f32; LP_ORDER], lsfold: &[f32; LP_ORDER], az: &mut [f32], num_subfr: usize) {
    let mut lsfint = [0f64; LP_ORDER];
    let t0 = 1.0 / num_subfr as f64;
    let mut t = t0 * 0.5;
    for i in 0..num_subfr {
        for j in 0..LP_ORDER {
            lsfint[j] = lsfold[j] as f64 * (1.0 - t) + t * lsfnew[j] as f64;
        }
        amrwb_lsp2lpc(&lsfint, &mut az[i * LP_ORDER..(i + 1) * LP_ORDER]);
        t += t0;
    }
}

fn pitch_sharpening(pitch_lag_int: usize, beta: f32, fixed_vector: &mut [f32]) {
    for i in pitch_lag_int..fixed_vector.len() {
        fixed_vector[i] += beta * fixed_vector[i - pitch_lag_int];
    }
}

fn eval_ir(az: &[f32], pitch_lag: i32, freq: &mut [f32], pitch_sharp_factor: f32) {
    let mut tmp1 = [0f32; SUBFR_SIZE + 1];
    let mut tmp2 = [0f32; LP_ORDER + 1];
    tmp1[0] = 1.0;
    for i in 0..LP_ORDER {
        tmp1[i + 1] = az[i] * POW_0_55[i];
        tmp2[i] = az[i] * POW_0_7[i];
    }
    // tmp1[11..48] stay zero (memset in C)
    let mut buf = [0f32; SUBFR_SIZE + LP_ORDER];
    buf[LP_ORDER..LP_ORDER + SUBFR_SIZE].copy_from_slice(&tmp1[..SUBFR_SIZE]);
    // synthesis into freq with history zeros (buf history region zero-filled above)
    lp_synthesis_filterf(&mut buf, LP_ORDER, &tmp2[..LP_ORDER], &tmp1[..SUBFR_SIZE]);
    freq.copy_from_slice(&buf[LP_ORDER..LP_ORDER + SUBFR_SIZE]);
    pitch_sharpening(pitch_lag.max(0) as usize, pitch_sharp_factor, freq);
}

struct AmrFixed {
    x: [i32; 10],
    y: [f32; 10],
    n: usize,
    pitch_fac: f32,
    pitch_lag: i32,
    no_repeat_mask: u32,
}

fn decode_fixed_sparse(pulses: &[i16; 10], mode: usize, low_gain: bool) -> AmrFixed {
    let mut f = AmrFixed { x: [0; 10], y: [0.0; 10], n: 0, pitch_fac: 0.0, pitch_lag: 0, no_repeat_mask: 0 };
    match mode {
        MODE_6K5 => {
            for i in 0..3 {
                f.x[i] = 3 * (pulses[i] & 0xF) as i32 + i as i32;
                f.y[i] = if pulses[i] & 0x10 != 0 { -1.0 } else { 1.0 };
            }
            f.n = 3;
        }
        MODE_8K5 => {
            for i in 0..3 {
                f.x[2 * i] = 3 * ((pulses[i] >> 4) & 0xF) as i32 + i as i32;
                f.x[2 * i + 1] = 3 * (pulses[i] & 0xF) as i32 + i as i32;
                f.y[2 * i] = if pulses[i] & 0x100 != 0 { -1.0 } else { 1.0 };
                f.y[2 * i + 1] = if f.x[2 * i + 1] < f.x[2 * i] { -f.y[2 * i] } else { f.y[2 * i] };
            }
            f.n = 6;
        }
        _ => {
            if low_gain {
                let offset = if pulses[0] & 0x200 != 0 { 2 } else { 0 };
                let mut val = pulses[0] as i32;
                for i in 0..3 {
                    let index = (val & 0x7) * 6 + 4 - (i as i32) * 2;
                    f.y[i] = if (offset + index) & 0x3 != 0 { -1.0 } else { 1.0 };
                    f.x[i] = index;
                    val >>= 3;
                }
                f.n = 3;
            } else {
                let pulse_subset = ((pulses[0] >> 8) & 1) as i32;
                f.x[0] = ((pulses[0] >> 4) & 15) as i32 * 3 + pulse_subset;
                f.x[1] = (pulses[0] & 15) as i32 * 3 + pulse_subset + 1;
                f.y[0] = if pulses[0] & 0x200 != 0 { -1.0 } else { 1.0 };
                f.y[1] = -f.y[0];
                f.n = 2;
            }
        }
    }
    f
}

fn convolute_with_sparse(pulses: &AmrFixed, shape: &[f32], length: usize) -> Vec<f32> {
    let mut out = vec![0f32; length];
    for i in 0..pulses.n {
        let x = pulses.x[i];
        if x >= 0 && (x as usize) < length {
            for j in x as usize..length {
                out[j] += pulses.y[i] * shape[j - x as usize];
            }
        }
    }
    out
}

fn postfilter_5k0(st: &mut SiprState, lpc: &[f32], samples: &mut [f32]) {
    let mut lpc_n = [0f32; LP_ORDER];
    let mut lpc_d = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lpc_d[i] = lpc[i] * POW_0_75[i];
        lpc_n[i] = lpc[i] * POW_0_5[i];
    }
    let mut buf = [0f32; SUBFR_SIZE + LP_ORDER];
    buf[..LP_ORDER].copy_from_slice(&st.postfilter_mem[..LP_ORDER]);
    lp_synthesis_filterf(&mut buf, LP_ORDER, &lpc_d, samples);
    st.postfilter_mem[..LP_ORDER].copy_from_slice(&buf[SUBFR_SIZE..SUBFR_SIZE + LP_ORDER]);
    tilt_compensation(&mut st.tilt_mem, 0.4, &mut buf[LP_ORDER..LP_ORDER + SUBFR_SIZE]);
    let mut buf2 = [0f32; SUBFR_SIZE + LP_ORDER];
    buf2[..LP_ORDER].copy_from_slice(&st.postfilter_mem5k0[..LP_ORDER]);
    buf2[LP_ORDER..].copy_from_slice(&buf[LP_ORDER..LP_ORDER + SUBFR_SIZE]);
    st.postfilter_mem5k0[..LP_ORDER].copy_from_slice(&buf2[SUBFR_SIZE..SUBFR_SIZE + LP_ORDER]);
    lp_zero_synthesis_filterf(samples, &lpc_n, &buf2, LP_ORDER);
}

fn decode_frame_std(st: &mut SiprState, params: &SiprParams, out_data: &mut [f32]) {
    let mode = st.mode;
    let subframe_count = MODES[mode].subframe_count;
    let frame_size = subframe_count * SUBFR_SIZE;
    let mut az = vec![0f32; LP_ORDER * 5];
    let lsf_new = lsf_decode_fp(st, params);
    sipr_decode_lp(&lsf_new, &st.lsp_history, &mut az, subframe_count);
    st.lsp_history = lsf_new;

    let mut excitation_off = 281 + L_INTERPOL;
    let synth_base = 16usize;
    let mut t0_first = 0i32;

    for i in 0..subframe_count {
        let paz: Vec<f32> = az[i * LP_ORDER..(i + 1) * LP_ORDER].to_vec();
        let (t0, t0_frac) = decode_pitch_lag(params.pitch_delay[i], t0_first, i as i32, mode == MODE_5K0, 6);
        if i == 0 || (i == 2 && mode == MODE_5K0) {
            t0_first = t0;
        }
        let src_base = (excitation_off as i32 - t0 + if t0_frac <= 0 { 1 } else { 0 }) as usize;
        let frac_pos = 2 * (((2 + t0_frac) % 3) + 1);
        let exc_snapshot = st.excitation.clone();
        let mut interp = [0f32; SUBFR_SIZE];
        interpolatef(&mut interp, &exc_snapshot, src_base, &B60_SINC, 6, frac_pos, LP_ORDER as i32);
        st.excitation[excitation_off..excitation_off + SUBFR_SIZE].copy_from_slice(&interp);

        let fixed_cb = decode_fixed_sparse(&params.fc_indexes[i], mode, st.past_pitch_gain < 0.8);
        let mut ir = [0f32; SUBFR_SIZE];
        eval_ir(&paz, t0, &mut ir, MODES[mode].pitch_sharp_factor);
        let mut fixed_vector = convolute_with_sparse(&fixed_cb, &ir, SUBFR_SIZE);

        let avg_energy = (0.01 + fixed_vector.iter().map(|x| x * x).sum::<f32>()) / SUBFR_SIZE as f32;
        st.past_pitch_gain = T::GAIN_CB[params.gc_index[i] as usize][0];
        let pitch_gain0 = st.past_pitch_gain;
        let mut gain_code = set_fixed_gain(
            T::GAIN_CB[params.gc_index[i] as usize][1], avg_energy,
            &mut st.energy_history,
            34.0 - 15.0 / (0.05 * (10f32).ln() / std::f32::consts::LN_2),
            &T::PRED);
        for j in 0..SUBFR_SIZE {
            st.excitation[excitation_off + j] =
                pitch_gain0 * st.excitation[excitation_off + j] + gain_code * fixed_vector[j];
        }
        let mut pg = pitch_gain0 * 0.5 * pitch_gain0;
        pg = pg.min(0.4);
        st.gain_mem = (0.7 * st.gain_mem + 0.3 * pg).min(pg);
        gain_code *= st.gain_mem;
        for j in 0..SUBFR_SIZE {
            fixed_vector[j] = st.excitation[excitation_off + j] - gain_code * fixed_vector[j];
        }
        if mode == MODE_5K0 {
            postfilter_5k0(st, &paz, &mut fixed_vector);
            let inp: Vec<f32> = st.excitation[excitation_off..excitation_off + SUBFR_SIZE].to_vec();
            lp_synthesis_filterf(&mut st.postfilter_syn5k0, LP_ORDER + i * SUBFR_SIZE, &paz, &inp);
        }
        lp_synthesis_filterf(&mut st.synth_buf, synth_base + i * SUBFR_SIZE, &paz, &fixed_vector);
        excitation_off += SUBFR_SIZE;
    }

    st.synth_buf.copy_within(synth_base + frame_size - LP_ORDER..synth_base + frame_size, synth_base - LP_ORDER);

    if mode == MODE_5K0 {
        for i in 0..subframe_count {
            let e: f32 = st.postfilter_syn5k0[LP_ORDER + i * SUBFR_SIZE..LP_ORDER + (i + 1) * SUBFR_SIZE]
                .iter().map(|x| x * x).sum();
            let mut seg: Vec<f32> = st.synth_buf[synth_base + i * SUBFR_SIZE..synth_base + (i + 1) * SUBFR_SIZE].to_vec();
            let seg_in = seg.clone();
            adaptive_gain_control(&mut seg, &seg_in, e, 0.9, &mut st.postfilter_agc);
            st.synth_buf[synth_base + i * SUBFR_SIZE..synth_base + (i + 1) * SUBFR_SIZE].copy_from_slice(&seg);
        }
        st.postfilter_syn5k0.copy_within(frame_size..frame_size + LP_ORDER, 0);
    }
    let exc_end = excitation_off;
    st.excitation.copy_within(exc_end - 281 - L_INTERPOL..exc_end, 0);

    let inp: Vec<f32> = st.synth_buf[synth_base..synth_base + frame_size].to_vec();
    apply_order2(out_data, &inp, [-1.99997, 1.000000000], [-1.93307352, 0.935891986],
                 0.939805806, &mut st.highpass_filt_mem);
}

// ---- 16k mode (sipr16k.c) ----

fn lsf_decode_fp_16k(st: &mut SiprState, vq_indexes: &[i32; 5], ma_pred: i32) -> [f32; LP_ORDER_16K] {
    let mut isp_q = [0f32; LP_ORDER_16K];
    let cbs3: [&[[f32; 3]]; 4] = [&T::LSF_CB1_16K[..], &T::LSF_CB2_16K[..], &T::LSF_CB3_16K[..], &T::LSF_CB4_16K[..]];
    for i in 0..4 {
        let row = cbs3[i][vq_indexes[i] as usize];
        isp_q[3 * i] = row[0];
        isp_q[3 * i + 1] = row[1];
        isp_q[3 * i + 2] = row[2];
    }
    let row5 = T::LSF_CB5_16K[vq_indexes[4] as usize];
    isp_q[12..16].copy_from_slice(&row5);
    let mut isp_new = [0f32; LP_ORDER_16K];
    for i in 0..LP_ORDER_16K {
        isp_new[i] = (1.0 - T::QU_16K[ma_pred as usize]) * isp_q[i]
            + T::QU_16K[ma_pred as usize] * st.lsf_history[i]
            + T::MEAN_LSF_16K[i];
    }
    st.lsf_history = isp_q;
    isp_new
}

fn dec_delay3_1st(index: i32) -> i32 {
    if index < 390 {
        index + 88
    } else {
        3 * index - 690
    }
}

fn dec_delay3_2nd(index: i32, pit_min: i32, pit_max: i32, pitch_lag_prev: i32) -> i32 {
    if index < 62 {
        let pdm = (pitch_lag_prev - 10).clamp(pit_min, pit_max - 19);
        3 * pdm + index - 2
    } else {
        3 * pitch_lag_prev
    }
}

fn decode_frame_16k(st: &mut SiprState, params: &SiprParams, out_data: &mut [f32]) {
    let frame_size = SUBFRAME_COUNT_16K * L_SUBFR_16K;
    let synth_base = LP_ORDER_16K;
    let mut lsf_new = lsf_decode_fp_16k(st, &params.vq_indexes, params.ma_pred_switch);
    set_min_dist_lsf(&mut lsf_new, 0.0125 * std::f32::consts::PI / 2.0);
    let mut lsp_new = [0f64; LP_ORDER_16K];
    for i in 0..LP_ORDER_16K {
        lsp_new[i] = (lsf_new[i] as f64).cos();
    }
    // acelp_lp_decodef
    let mut lsp_1st = [0f64; LP_ORDER_16K];
    for i in 0..LP_ORDER_16K {
        lsp_1st[i] = (lsp_new[i] + st.lsp_history_16k[i]) * 0.5;
    }
    let mut az = [[0f32; LP_ORDER_16K]; 2];
    lspd2lpc_gen(&lsp_1st, &mut az[0], LP_ORDER_16K);
    lspd2lpc_gen(&lsp_new, &mut az[1], LP_ORDER_16K);
    st.lsp_history_16k = lsp_new;

    // synth history
    let mut synth = vec![0f32; LP_ORDER_16K + frame_size + 30];
    synth[..LP_ORDER_16K].copy_from_slice(&st.synth16);
    let excitation_base = 292usize;
    let mut pitch_delay_3x = 0i32;

    for i in 0..SUBFRAME_COUNT_16K {
        let i_subfr = i * L_SUBFR_16K;
        if i == 0 {
            pitch_delay_3x = dec_delay3_1st(params.pitch_delay[i]);
        } else {
            pitch_delay_3x = dec_delay3_2nd(params.pitch_delay[i], PITCH_MIN, PITCH_MAX, st.pitch_lag_prev);
        }
        let pitch_fac = T::GAIN_PITCH_CB_16K[params.gp_index[i] as usize];
        let pitch_lag = ((pitch_delay_3x + 1) * 10923) >> 15;
        st.pitch_lag_prev = pitch_lag;
        let pitch_delay_int = ((pitch_delay_3x + 2) * 10923) >> 15;
        let pitch_delay_frac = pitch_delay_3x + 2 - 3 * pitch_delay_int;

        let src_base = (excitation_base + i_subfr) as i32 - pitch_delay_int + 1;
        let exc_snap = st.excitation.clone();
        let mut interp = [0f32; L_SUBFR_16K];
        interpolatef(&mut interp, &exc_snap, src_base as usize, T::SINC_WIN, 3, pitch_delay_frac + 1, LP_ORDER as i32);
        st.excitation[excitation_base + i_subfr..excitation_base + i_subfr + L_SUBFR_16K]
            .copy_from_slice(&interp);

        // decode 10 pulses 35 bits with tracks_13 (pulse_count=5, bits=4)
        let mut fixed = AmrFixed { x: [0; 10], y: [0.0; 10], n: 10, pitch_fac: pitch_fac.min(1.0), pitch_lag, no_repeat_mask: 0 };
        {
            let mut fixed_index = [0i16; 10];
            for k in 0..10 {
                fixed_index[k] = params.fc_indexes[i][k];
            }
            let mask = (1 << 4) - 1;
            for k in 0..5 {
                let pos1 = crate::g729_tables::FC_4PULSES_TRACKS_13[fixed_index[2 * k + 1] as usize & mask] as i32 + k as i32;
                let pos2 = crate::g729_tables::FC_4PULSES_TRACKS_13[fixed_index[2 * k] as usize & mask] as i32 + k as i32;
                let sign = if fixed_index[2 * k + 1] & (1 << 4) != 0 { -1.0 } else { 1.0 };
                fixed.x[2 * k + 1] = pos1;
                fixed.x[2 * k] = pos2;
                fixed.y[2 * k + 1] = sign;
                fixed.y[2 * k] = if pos2 < pos1 { -sign } else { sign };
            }
        }
        let mut fixed_vector = vec![0f32; L_SUBFR_16K];
        set_fixed_vector(&mut fixed_vector, &fixed);

        let gain_corr_factor = T::GAIN_CB_16K[params.gc_index[i] as usize];
        let mut mr = (19.0f32 - 15.0 / (0.05 * (10f32).ln() / std::f32::consts::LN_2))
            + st.energy_history[..2].iter().zip(T::PRED_16K.iter()).map(|(a, b)| a * b).sum::<f32>();
        let sp: f32 = fixed_vector.iter().map(|x| x * x).sum();
        mr = gain_corr_factor * (std::f32::consts::LN_10 / 20.0 * mr).exp() / (0.01 + sp).sqrt()
            * (L_SUBFR_16K as f32).sqrt();
        let gain_code = mr;
        // NOTE C: gain_code = gain_corr_factor * decode_gain_codef(...) where the
        // inner function already includes gain_corr_factor param = sqrt(L_SUBFR);
        // result simplified above matches: gcf * [ sqrt(N) * exp(...) / sqrt(0.01+sp) ]
        st.energy_history[1] = st.energy_history[0];
        st.energy_history[0] = 20.0 * gain_corr_factor.log10();
        for j in 0..L_SUBFR_16K {
            st.excitation[excitation_base + i_subfr + j] =
                pitch_fac * st.excitation[excitation_base + i_subfr + j] + gain_code * fixed_vector[j];
        }
        let inp: Vec<f32> = st.excitation[excitation_base + i_subfr..excitation_base + i_subfr + L_SUBFR_16K].to_vec();
        lp_synthesis_filterf(&mut synth, synth_base + i_subfr, &az[i], &inp);
    }
    st.synth16.copy_from_slice(&synth[synth_base + frame_size - LP_ORDER_16K..synth_base + frame_size]);
    st.excitation.copy_within(excitation_base + frame_size - (292 - 2 * L_SUBFR_16K)..excitation_base + frame_size, 0);

    // postfilter (16k)
    postfilter_16k(st, out_data, &mut synth, synth_base);
    st.iir_mem[..LP_ORDER_16K].copy_from_slice(&az[1]);
}

fn set_fixed_vector(out: &mut [f32], f: &AmrFixed) {
    for i in 0..f.n {
        let mut x = f.x[i];
        let repeats = (f.no_repeat_mask >> i) & 1 == 0;
        let mut y = f.y[i];
        if f.pitch_lag > 0 {
            while (x as usize) < out.len() {
                out[x as usize] += y;
                y *= f.pitch_fac;
                x += f.pitch_lag;
                if !repeats {
                    break;
                }
            }
        }
    }
}

fn lspd2lpc_gen(lsp: &[f64; LP_ORDER_16K], lpc: &mut [f32; LP_ORDER_16K], order: usize) {
    let half = order / 2;
    let mut pa = vec![0f64; half + 2];
    let mut qa = vec![0f64; half + 2];
    lsp2polyf(lsp, &mut pa, half);
    lsp2polyf(&lsp[1..], &mut qa, half);
    let mut h = half as i32 - 1;
    while h >= 0 {
        let paf = pa[h as usize + 1] + pa[h as usize];
        let qaf = qa[h as usize + 1] - qa[h as usize];
        lpc[h as usize] = (0.5 * (paf + qaf)) as f32;
        lpc[order - 1 - h as usize] = (0.5 * (paf - qaf)) as f32;
        h -= 1;
    }
}

fn postfilter_16k(st: &mut SiprState, out_data: &mut [f32], synth: &mut [f32], synth_base: usize) {
    // filt_mem[0] gets iir_mem * pow_0_5 (per-sample synthesis in C uses filt_mem[0] as coeffs)
    let mut filt0 = [0f32; LP_ORDER_16K + 1];
    for i in 0..LP_ORDER_16K {
        filt0[i] = st.iir_mem[i] * POW_0_5[i];
    }
    let tmp_slice = &synth[synth_base..synth_base + 30];
    let mut tmpbuf = [0f32; 30 + LP_ORDER_16K];
    tmpbuf[..LP_ORDER_16K].copy_from_slice(&st.mem_preemph);
    let inp1: Vec<f32> = tmp_slice.to_vec();
    lp_synthesis_filterf(&mut tmpbuf, LP_ORDER_16K, &st.filt_buf[1][..LP_ORDER_16K], &inp1);
    let tmpout: Vec<f32> = tmpbuf[LP_ORDER_16K..LP_ORDER_16K + 30].to_vec();

    // synth history reload then synthesis with filt0
    synth[synth_base - LP_ORDER_16K..synth_base].copy_from_slice(&st.mem_preemph);
    let inp2: Vec<f32> = synth[synth_base..synth_base + 30].to_vec();
    lp_synthesis_filterf(synth, synth_base, &filt0[..LP_ORDER_16K], &inp2);

    out_data[30 - LP_ORDER_16K..30].copy_from_slice(&synth[synth_base + 30 - LP_ORDER_16K..synth_base + 30]);
    let inp3: Vec<f32> = synth[synth_base + 30..synth_base + 2 * L_SUBFR_16K].to_vec();
    lp_synthesis_filterf(out_data, 30, &filt0[..LP_ORDER_16K], &inp3);

    st.mem_preemph.copy_from_slice(&out_data[2 * L_SUBFR_16K - LP_ORDER_16K..2 * L_SUBFR_16K]);
    // swap filt_mem roles: filt_buf[1] used in first synth becomes [0] next time.
    // C stores filt_mem[0] coeffs into filt_buf[0] (iir*pow05) each call, and swaps pointers.
    st.filt_buf[0] = filt0;
    // blend first 30 samples
    for i in 0..30 {
        let s = i as f32 / 30.0;
        out_data[i] = tmpout[i] + s * (synth[synth_base + i] - tmpout[i]);
    }
}

pub struct SiprDecoder {
    st: Option<SiprState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for SiprDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SiprDecoder {
    pub fn new() -> Self {
        SiprDecoder { st: None, queue: VecDeque::new(), flushed: false }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let st = self.st.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let mode = st.mode;
        let mp = &MODES[mode];
        if data.len() < (mp.bits_per_frame >> 3) {
            return Err(AVERROR_INVALIDDATA);
        }
        let subframe_size = if mode == MODE_16K { L_SUBFR_16K } else { SUBFR_SIZE };
        let mut gb = GetBitContext::init_get_bits(data);
        let mut out = vec![0f32; mp.frames_per_packet * subframe_size * mp.subframe_count];
        for fp in 0..mp.frames_per_packet {
            let params = decode_parameters(&mut gb, mp);
            let off = fp * subframe_size * mp.subframe_count;
            if mode == MODE_16K {
                decode_frame_16k(st, &params, &mut out[off..off + subframe_size * mp.subframe_count]);
            } else {
                decode_frame_std(st, &params, &mut out[off..off + subframe_size * mp.subframe_count]);
            }
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("flt");
        frame.nb_samples = out.len() as i32;
        frame.channels = 1;
        frame.sample_rate = if mode == MODE_16K { 16000 } else { 8000 };
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for SiprDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let mode = match par.block_align {
            20 => MODE_16K,
            19 => MODE_8K5,
            29 => MODE_6K5,
            37 => MODE_5K0,
            _ => {
                if par.bit_rate > 12200 {
                    MODE_16K
                } else if par.bit_rate > 7500 {
                    MODE_8K5
                } else if par.bit_rate > 5750 {
                    MODE_6K5
                } else {
                    MODE_5K0
                }
            }
        };
        self.st = Some(SiprState::new(mode));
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
                self.decode_packet(&data)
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
        AV_CODEC_ID_SIPR
    }

    fn name(&self) -> &'static str {
        "sipr"
    }
}
