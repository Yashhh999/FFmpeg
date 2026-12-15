//! AMR-WB decoder — port of libavcodec/amrwbdec.c (+ amrwbdata.h tables).

use crate::amrwb_tables as T;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AMR_WB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const LP_ORDER: usize = 16;
const LP_ORDER_16K: usize = 20;
const HB_FIR_SIZE: usize = 30;
const UPS_FIR_SIZE: usize = 12;
const UPS_MEM_SIZE: usize = 2 * UPS_FIR_SIZE;
const SFR_SIZE: usize = 64;
const SFR_SIZE_16K: usize = 80;
const P_DELAY_MAX: usize = 231;
const P_DELAY_MIN: i32 = 34;
const MIN_ISF_SPACING: f32 = 128.0 / 32768.0;
const PRED_FACTOR: f32 = 1.0 / 3.0;
const MIN_ENERGY: f32 = -14.0;
const ENERGY_MEAN: f32 = 30.0;
const PREEMPH_FAC: f32 = 0.68;
const DTX_HIST_SIZE: usize = 8;
const DTX_MAX_EMPTY_THRESH: i32 = 50;
const DTX_ELAPSED_FRAMES_THRESH: i32 = 30;
const DTX_HANG_CONST: i32 = 7;
const ISF_DITH_GAP: f32 = 448.0 / 32768.0;
const ISF_DITH_FAC_LOW: f32 = 256.0 / 32768.0;
const ISF_DITH_FAC_STEP: f32 = 2.0 / 32768.0;
const CN_DITH_GAIN_FAC: f32 = 150.0 / 512.0;
const CN_LOG_EN_INIT: f32 = 3500.0 / 512.0;
const CN_LOG_EN_HIST_INIT: f32 = ((3500 >> 3) as f32) / 128.0;
const CN_LOG_EN_MUTE_STEP: f32 = 1.0 / 8.0;
const CN_HF_GAIN_FAC: f32 = 0.25;

const MODE_6K60: i32 = 0;
const MODE_8K85: i32 = 1;
const MODE_12K65: i32 = 2;
const MODE_14K25: i32 = 3;
const MODE_15K85: i32 = 4;
const MODE_18K25: i32 = 5;
const MODE_19K85: i32 = 6;
const MODE_23K05: i32 = 7;
const MODE_23K85: i32 = 8;
const MODE_SID: i32 = 9;
const SP_LOST: i32 = 14;
const NO_DATA: i32 = 15;

const RX_SPEECH_GOOD: i32 = 0;
const RX_SPEECH_PROBABLY_DEGRADED: i32 = 1;
const RX_SPEECH_LOST: i32 = 2;
const RX_SPEECH_BAD: i32 = 3;
const RX_SID_FIRST: i32 = 4;
const RX_SID_UPDATE: i32 = 5;
const RX_SID_BAD: i32 = 6;
const RX_NO_DATA: i32 = 7;

const DTX_SPEECH: i32 = 0;
const DTX: i32 = 1;
const DTX_MUTE: i32 = 2;

#[derive(Clone)]
struct SubFrame {
    adap: u16,
    ltp: u16,
    vq_gain: u16,
    hb_gain: u16,
    pul_ih: [u16; 4],
    pul_il: [u16; 4],
}

impl Default for SubFrame {
    fn default() -> Self {
        SubFrame { adap: 0, ltp: 0, vq_gain: 0, hb_gain: 0, pul_ih: [0; 4], pul_il: [0; 4] }
    }
}

#[derive(Clone, Default)]
struct WbFrame {
    vad: u16,
    isp_id: [u16; 7],
    subframe: [SubFrame; 4],
}

impl WbFrame {
    fn get_field(&self, word: usize) -> u16 {
        match word {
            0 => self.vad,
            1..=7 => self.isp_id[word - 1],
            _ => {
                let s = (word - 8) / 12;
                let w = (word - 8) % 12;
                let sub = &self.subframe[s];
                match w {
                    0 => sub.adap,
                    1 => sub.ltp,
                    2 => sub.vq_gain,
                    3 => sub.hb_gain,
                    4..=7 => sub.pul_ih[w - 4],
                    _ => sub.pul_il[w - 8],
                }
            }
        }
    }
    fn set_field(&mut self, word: usize, val: u16) {
        match word {
            0 => self.vad = val,
            1..=7 => self.isp_id[word - 1] = val,
            _ => {
                let s = (word - 8) / 12;
                let w = (word - 8) % 12;
                let sub = &mut self.subframe[s];
                match w {
                    0 => sub.adap = val,
                    1 => sub.ltp = val,
                    2 => sub.vq_gain = val,
                    3 => sub.hb_gain = val,
                    4..=7 => sub.pul_ih[w - 4] = val,
                    _ => sub.pul_il[w - 8] = val,
                }
            }
        }
    }
}

/// ff_amr_bit_reorder: per field, field = (field<<1)|bit for each listed
/// global bit position (LSB-first within byte).
fn bit_reorder(frame: &mut WbFrame, src: &[u8], order: &[(u8, &[u16])]) {
    for &(word, bits) in order {
        let mut field: u16 = 0;
        for &bit in bits {
            let bit = bit as usize;
            let b = if bit / 8 < src.len() { (src[bit / 8] >> (bit & 7)) & 1 } else { 0 };
            field = (field << 1) | b as u16;
        }
        frame.set_field(word as usize, field);
    }
}

fn order_for_mode(mode: i32) -> &'static [(u8, &'static [u16])] {
    match mode {
        0 => T::ORDER_6K60,
        1 => T::ORDER_8K85,
        2 => T::ORDER_12K65,
        3 => T::ORDER_14K25,
        4 => T::ORDER_15K85,
        5 => T::ORDER_18K25,
        6 => T::ORDER_19K85,
        7 => T::ORDER_23K05,
        _ => T::ORDER_23K85,
    }
}

/// Lagged Fibonacci generator (libavutil/lfg, av_lfg_init seed=1).
#[derive(Clone)]
struct Lfg {
    state: [u32; 64],
    index: u32,
}

impl Lfg {
    fn new(seed: u32) -> Self {
        let mut c = Lfg { state: [0; 64], index: 0 };
        let mut tmp = [0u8; 16];
        for i in (8..64).step_by(4) {
            tmp[0..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let digest = rustmpeg_util::av_md5_digest(&tmp);
            tmp[..16].copy_from_slice(&digest);
            for k in 0..4 {
                c.state[i + k] = u32::from_le_bytes(tmp[k * 4..k * 4 + 4].try_into().unwrap());
            }
        }
        c
    }
    fn get(&mut self) -> u32 {
        let idx = self.index;
        let a = self.state[(idx.wrapping_sub(24) & 63) as usize]
            .wrapping_add(self.state[(idx.wrapping_sub(55) & 63) as usize]);
        self.state[(idx & 63) as usize] = a;
        self.index = idx.wrapping_add(1);
        a
    }
}

fn dot_productf(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn set_min_dist_lsf(lsf: &mut [f32], min_spacing: f32) {
    let mut prev = 0.0f32;
    for v in lsf.iter_mut() {
        prev = (*v).max(prev + min_spacing);
        *v = prev;
    }
}

fn lsf2lspd(lsp: &mut [f64], lsf: &[f32]) {
    for i in 0..lsf.len() {
        lsp[i] = (2.0 * std::f64::consts::PI * lsf[i] as f64).cos();
    }
}

fn lsp2polyf(lsp: &[f64], f: &mut [f64], half: usize) {
    f[0] = 1.0;
    if half == 0 {
        return;
    }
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

/// ff_amrwb_lsp2lpc (lsp.c float variant with the extra last coefficient).
fn amrwb_lsp2lpc(lsp: &[f64], lp: &mut [f32]) {
    let lp_order = lp.len();
    let half = lp_order >> 1;
    let mut pa = [0f64; 11];
    // qa2[k] = C qa[k-1] (buf trick: C qa[-1] = 0 stored at qa2[0]).
    let mut qa2 = [0f64; 12];
    lsp2polyf(lsp, &mut pa, half);
    lsp2polyf(&lsp[1..], &mut qa2[1..], half - 1);
    let mut j = lp_order - 1;
    for i in 1..half {
        let paf = pa[i] * (1.0 + lsp[lp_order - 1]);
        let qaf = (qa2[i + 1] - qa2[i - 1]) * (1.0 - lsp[lp_order - 1]);
        lp[i - 1] = ((paf + qaf) * 0.5) as f32;
        lp[j - 1] = ((paf - qaf) * 0.5) as f32;
        j -= 1;
    }
    lp[half - 1] = ((1.0 + lsp[lp_order - 1]) * pa[half] * 0.5) as f32;
    lp[lp_order - 1] = lsp[lp_order - 1] as f32;
}

fn set_fixed_gain(gain_factor: f32, fixed_mean_energy: f32, prediction_error: &mut [f32; 4],
                  energy_mean: f32, pred: &[f32]) -> f32 {
    let dot: f32 = prediction_error.iter().zip(pred.iter()).map(|(a, b)| a * b).sum();
    let v = gain_factor * 10f32.powf(0.05 * (dot + energy_mean))
        / (if fixed_mean_energy != 0.0 { fixed_mean_energy } else { 1.0 }).sqrt();
    prediction_error.copy_within(1..4, 0);
    prediction_error[3] = 20.0 * gain_factor.log10();
    v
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

fn circ_addf(out: &mut [f32], inp: &[f32], lagged: &[f32], lag: usize, fac: f32, n: usize) {
    for k in 0..n {
        out[k] = inp[k] + fac * lagged[n + k - lag];
    }
}

fn scale_vector_to_given_sum_of_squares(out: &mut [f32], inp: &[f32], sum_of_squares: f32) {
    let mut sum = 0.0f32;
    for &v in inp.iter() {
        sum += v * v;
    }
    let v = if sum == 0.0 { 0.0 } else { sum_of_squares / sum }.sqrt();
    for (d, &s) in out.iter_mut().zip(inp.iter()) {
        *d = s * v;
    }
}

/// ff_celp_lp_synthesis_filterf direct recurrence: buf[start+n] -= sum c*buf[start+n-k].
/// buf[..start] holds synthesis history (in-place, as in C).
fn lp_synthesis_filterf(buf: &mut [f32], start: usize, coeffs: &[f32], inp: &[f32]) {
    let order = coeffs.len();
    for n in 0..inp.len() {
        let mut v = inp[n];
        for k in 1..=order {
            v -= coeffs[k - 1] * buf[start + n - k];
        }
        buf[start + n] = v;
    }
}

fn apply_order_2_transfer(dst: &mut [f32], zeros: &[f32], poles: &[f32],
                          gain: f32, mem: &mut [f32; 2]) {
    for n in 0..dst.len() {
        let tmp = gain * dst[n] - poles[0] * mem[0] - poles[1] * mem[1];
        dst[n] = tmp + zeros[0] * mem[0] + zeros[1] * mem[1];
        mem[1] = mem[0];
        mem[0] = tmp;
    }
}

struct Ctx {
    frame: WbFrame,
    fr_cur_mode: i32,
    fr_quality: bool,
    isf_cur: [f32; LP_ORDER],
    isf_q_past: [f32; LP_ORDER],
    isf_past_final: [f32; LP_ORDER],
    isp: [[f64; LP_ORDER]; 4],
    isp_sub4_past: [f64; LP_ORDER],
    lp_coef: [[f32; LP_ORDER]; 4],
    base_pitch_lag: u8,
    pitch_lag_int: i32,
    excitation_buf: [f32; P_DELAY_MAX + LP_ORDER + 2 + SFR_SIZE],
    pitch_vector: [f32; SFR_SIZE],
    fixed_vector: [f32; SFR_SIZE],
    prediction_error: [f32; 4],
    pitch_gain: [f32; 6],
    fixed_gain: [f32; 2],
    tilt_coef: f32,
    prev_sparse_fixed_gain: f32,
    prev_ir_filter_nr: u8,
    prev_tr_gain: f32,
    samples_az: [f32; LP_ORDER + SFR_SIZE],
    samples_up: [f32; UPS_MEM_SIZE + SFR_SIZE],
    samples_hb: [f32; LP_ORDER_16K + SFR_SIZE_16K],
    hpf_31_mem: [f32; 2],
    hpf_400_mem: [f32; 2],
    demph_mem: f32,
    bpf_6_7_mem: [f32; HB_FIR_SIZE],
    lpf_7_mem: [f32; HB_FIR_SIZE],
    prng: Lfg,
    first_frame: bool,
    dtx_state: i32,
    since_last_sid: i32,
    sid_period_inv: f32,
    cn_log_en: f32,
    cn_log_en_old: f32,
    cn_isf: [f32; LP_ORDER],
    cn_isf_old: [f32; LP_ORDER],
    cn_seed: i16,
    cn_dither_seed: i16,
    cn_dith: bool,
    isf_hist: [[f32; LP_ORDER]; DTX_HIST_SIZE],
    log_en_hist: [f32; DTX_HIST_SIZE],
    hist_ptr: usize,
    hangover_count: i32,
    dec_ana_elapsed: i32,
    hangover_added: bool,
    sid_frame: bool,
    valid_data: bool,
    data_updated: bool,
    vad_hist: i32,
}

impl Ctx {
    fn new() -> Self {
        let mut c = Ctx {
            frame: WbFrame::default(),
            fr_cur_mode: 0,
            fr_quality: false,
            isf_cur: [0.0; LP_ORDER],
            isf_q_past: [0.0; LP_ORDER],
            isf_past_final: [0.0; LP_ORDER],
            isp: [[0.0; LP_ORDER]; 4],
            isp_sub4_past: [0.0; LP_ORDER],
            lp_coef: [[0.0; LP_ORDER]; 4],
            base_pitch_lag: 0,
            pitch_lag_int: 0,
            excitation_buf: [0.0; P_DELAY_MAX + LP_ORDER + 2 + SFR_SIZE],
            pitch_vector: [0.0; SFR_SIZE],
            fixed_vector: [0.0; SFR_SIZE],
            prediction_error: [0.0; 4],
            pitch_gain: [0.0; 6],
            fixed_gain: [0.0; 2],
            tilt_coef: 0.0,
            prev_sparse_fixed_gain: 0.0,
            prev_ir_filter_nr: 0,
            prev_tr_gain: 0.0,
            samples_az: [0.0; LP_ORDER + SFR_SIZE],
            samples_up: [0.0; UPS_MEM_SIZE + SFR_SIZE],
            samples_hb: [0.0; LP_ORDER_16K + SFR_SIZE_16K],
            hpf_31_mem: [0.0; 2],
            hpf_400_mem: [0.0; 2],
            demph_mem: 0.0,
            bpf_6_7_mem: [0.0; HB_FIR_SIZE],
            lpf_7_mem: [0.0; HB_FIR_SIZE],
            prng: Lfg::new(1),
            first_frame: true,
            dtx_state: DTX_SPEECH,
            since_last_sid: 0,
            sid_period_inv: 0.25,
            cn_log_en: CN_LOG_EN_INIT,
            cn_log_en_old: CN_LOG_EN_INIT,
            cn_isf: [0.0; LP_ORDER],
            cn_isf_old: [0.0; LP_ORDER],
            cn_seed: 21845,
            cn_dither_seed: 21845,
            cn_dith: false,
            isf_hist: [[0.0; LP_ORDER]; DTX_HIST_SIZE],
            log_en_hist: [0.0; DTX_HIST_SIZE],
            hist_ptr: 0,
            hangover_count: DTX_HANG_CONST,
            dec_ana_elapsed: 32767,
            hangover_added: false,
            sid_frame: false,
            valid_data: false,
            data_updated: false,
            vad_hist: 0,
        };
        for i in 0..LP_ORDER {
            let v = T::ISF_INIT[i] as f32 * (1.0 / 32768.0);
            c.isf_past_final[i] = v;
            c.cn_isf[i] = v;
            c.cn_isf_old[i] = v;
        }
        for i in 0..4 {
            c.prediction_error[i] = MIN_ENERGY;
        }
        for i in 0..DTX_HIST_SIZE {
            c.isf_hist[i] = c.cn_isf;
            c.log_en_hist[i] = CN_LOG_EN_HIST_INIT;
        }
        c
    }

    fn excitation(&mut self) -> &mut [f32] {
        let start = P_DELAY_MAX + LP_ORDER + 1;
        &mut self.excitation_buf[start..start + SFR_SIZE]
    }

    fn excitation_ref(&self) -> &[f32] {
        let start = P_DELAY_MAX + LP_ORDER + 1;
        &self.excitation_buf[start..start + SFR_SIZE]
    }
}

fn decode_isf_indices_36b(ind: &[u16; 7], isf_q: &mut [f32; LP_ORDER]) {
    for i in 0..9 {
        isf_q[i] = T::DICO1_ISF[ind[0] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..7 {
        isf_q[i + 9] = T::DICO2_ISF[ind[1] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..5 {
        isf_q[i] += T::DICO21_ISF_36B[ind[2] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..4 {
        isf_q[i + 5] += T::DICO22_ISF_36B[ind[3] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..7 {
        isf_q[i + 9] += T::DICO23_ISF_36B[ind[4] as usize][i] as f32 * (1.0 / 32768.0);
    }
}

fn decode_isf_indices_46b(ind: &[u16; 7], isf_q: &mut [f32; LP_ORDER]) {
    for i in 0..9 {
        isf_q[i] = T::DICO1_ISF[ind[0] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..7 {
        isf_q[i + 9] = T::DICO2_ISF[ind[1] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..3 {
        isf_q[i] += T::DICO21_ISF[ind[2] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..3 {
        isf_q[i + 3] += T::DICO22_ISF[ind[3] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..3 {
        isf_q[i + 6] += T::DICO23_ISF[ind[4] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..3 {
        isf_q[i + 9] += T::DICO24_ISF[ind[5] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..4 {
        isf_q[i + 12] += T::DICO25_ISF[ind[6] as usize][i] as f32 * (1.0 / 32768.0);
    }
}

fn isf_add_mean_and_past(isf_q: &mut [f32; LP_ORDER], isf_past: &mut [f32; LP_ORDER]) {
    for i in 0..LP_ORDER {
        let tmp = isf_q[i];
        isf_q[i] += T::ISF_MEAN[i] as f32 * (1.0 / 32768.0);
        isf_q[i] += PRED_FACTOR * isf_past[i];
        isf_past[i] = tmp;
    }
}

fn interpolate_isp(isp_q: &mut [[f64; LP_ORDER]; 4], isp4_past: &[f64; LP_ORDER]) {
    for k in 0..3 {
        let c = T::ISFP_INTER[k] as f64;
        for i in 0..LP_ORDER {
            isp_q[k][i] = (1.0 - c) * isp4_past[i] + c * isp_q[3][i];
        }
    }
}

fn decode_pitch_lag_high(pitch_index: i32, base_lag_int: &mut u8, subframe: i32) -> (i32, i32) {
    if subframe == 0 || subframe == 2 {
        let (lag_int, lag_frac) = if pitch_index < 376 {
            let li = (pitch_index + 137) >> 2;
            (li, pitch_index - (li << 2) + 136)
        } else if pitch_index < 440 {
            let li = (pitch_index + 257 - 376) >> 1;
            (li, (pitch_index - (li << 1) + 256 - 376) * 2)
        } else {
            (pitch_index - 280, 0)
        };
        *base_lag_int = (lag_int - 8 - (lag_frac < 0) as i32).clamp(P_DELAY_MIN, P_DELAY_MAX as i32 - 15) as u8;
        (lag_int, lag_frac)
    } else {
        let mut lag_int = (pitch_index + 1) >> 2;
        let lag_frac = pitch_index - (lag_int << 2);
        lag_int += *base_lag_int as i32;
        (lag_int, lag_frac)
    }
}

fn decode_pitch_lag_low(pitch_index: i32, base_lag_int: &mut u8, subframe: i32, mode: i32) -> (i32, i32) {
    if subframe == 0 || (subframe == 2 && mode != MODE_6K60) {
        let (lag_int, lag_frac) = if pitch_index < 116 {
            let li = (pitch_index + 69) >> 1;
            (li, (pitch_index - (li << 1) + 68) * 2)
        } else {
            (pitch_index - 24, 0)
        };
        *base_lag_int = (lag_int - 8 - (lag_frac < 0) as i32).clamp(P_DELAY_MIN, P_DELAY_MAX as i32 - 15) as u8;
        (lag_int, lag_frac)
    } else {
        let mut lag_int = (pitch_index + 1) >> 1;
        let lag_frac = (pitch_index - (lag_int << 1)) * 2;
        lag_int += *base_lag_int as i32;
        (lag_int, lag_frac)
    }
}

fn decode_pitch_vector(ctx: &mut Ctx, sub: &SubFrame, subframe: i32) {
    let mode = ctx.fr_cur_mode;
    let (mut pitch_lag_int, pitch_lag_frac) = if mode <= MODE_8K85 {
        decode_pitch_lag_low(sub.adap as i32, &mut ctx.base_pitch_lag, subframe, mode)
    } else {
        decode_pitch_lag_high(sub.adap as i32, &mut ctx.base_pitch_lag, subframe)
    };
    ctx.pitch_lag_int = pitch_lag_int;
    pitch_lag_int += (pitch_lag_frac > 0) as i32;
    let start = P_DELAY_MAX + LP_ORDER + 1;
    // In-place interpolation (C aliasing: out region overlaps in region):
    // acelp_interpolatef(exc, exc + 1 - lag_int, ac_inter, 4, frac_adj, LP_ORDER, SFR_SIZE+1)
    let base = (start as i32 + 1 - pitch_lag_int) as usize;
    let frac_pos = pitch_lag_frac + if pitch_lag_frac > 0 { 0 } else { 4 };
    for n in 0..SFR_SIZE + 1 {
        let mut idx = 0i32;
        let mut v = 0.0f32;
        let mut i = 0i32;
        while i < LP_ORDER as i32 {
            v += ctx.excitation_buf[base + n + i as usize] * T::AC_INTER[(idx + frac_pos) as usize];
            idx += 4;
            i += 1;
            v += ctx.excitation_buf[(base as i32 + n as i32 - i) as usize] * T::AC_INTER[(idx - frac_pos) as usize];
        }
        ctx.excitation_buf[start + n] = v;
    }
    if sub.ltp != 0 {
        ctx.pitch_vector.copy_from_slice(&ctx.excitation_buf[start..start + SFR_SIZE]);
    } else {
        let exc = ctx.excitation_buf;
        for i in 0..SFR_SIZE {
            ctx.pitch_vector[i] = 0.18 * exc[start + i - 1] + 0.64 * exc[start + i] + 0.18 * exc[start + i + 1];
        }
        let pv = ctx.pitch_vector;
        ctx.excitation_buf[start..start + SFR_SIZE].copy_from_slice(&pv);
    }
}

fn bit_str(x: u32, lsb: u32, len: u32) -> u32 {
    (x >> lsb) & ((1u32 << len) - 1)
}

fn decode_1p_track(out: &mut [i32], code: u32, m: i32, off: i32) {
    let pos = bit_str(code, 0, m as u32) as i32 + off;
    out[0] = if (code >> m) & 1 != 0 { -pos } else { pos };
}

fn decode_2p_track(out: &mut [i32], code: u32, m: i32, off: i32) {
    let pos0 = bit_str(code, m as u32, m as u32) as i32 + off;
    let pos1 = bit_str(code, 0, m as u32) as i32 + off;
    let sign = (code >> (2 * m)) & 1 != 0;
    out[0] = if sign { -pos0 } else { pos0 };
    out[1] = if sign { -pos1 } else { pos1 };
    out[1] = if pos0 > pos1 { -out[1] } else { out[1] };
}

fn decode_3p_track(out: &mut [i32], code: u32, m: i32, off: i32) {
    let half_2p = (((code >> (2 * m - 1)) & 1) as i32) << (m - 1);
    decode_2p_track(&mut out[0..2], bit_str(code, 0, (2 * m - 1) as u32), m - 1, off + half_2p);
    decode_1p_track(&mut out[2..3], bit_str(code, (2 * m) as u32, (m + 1) as u32), m, off);
}

fn decode_4p_track(out: &mut [i32], code: u32, m: i32, off: i32) {
    let b_offset = 1 << (m - 1);
    match bit_str(code, (4 * m - 2) as u32, 2) {
        0 => {
            let half_4p = (((code >> (4 * m - 3)) & 1) as i32) << (m - 1);
            let subhalf_2p = (((code >> (2 * m - 3)) & 1) as i32) << (m - 2);
            decode_2p_track(&mut out[0..2], bit_str(code, 0, (2 * m - 3) as u32), m - 2, off + half_4p + subhalf_2p);
            decode_2p_track(&mut out[2..4], bit_str(code, (2 * m - 2) as u32, (2 * m - 1) as u32), m - 1, off + half_4p);
        }
        1 => {
            decode_1p_track(&mut out[0..1], bit_str(code, (3 * m - 2) as u32, m as u32), m - 1, off);
            decode_3p_track(&mut out[1..4], bit_str(code, 0, (3 * m - 2) as u32), m - 1, off + b_offset);
        }
        2 => {
            decode_2p_track(&mut out[0..2], bit_str(code, (2 * m - 1) as u32, (2 * m - 1) as u32), m - 1, off);
            decode_2p_track(&mut out[2..4], bit_str(code, 0, (2 * m - 1) as u32), m - 1, off + b_offset);
        }
        _ => {
            decode_3p_track(&mut out[0..3], bit_str(code, m as u32, (3 * m - 2) as u32), m - 1, off);
            decode_1p_track(&mut out[3..4], bit_str(code, 0, m as u32), m - 1, off + b_offset);
        }
    }
}

fn decode_5p_track(out: &mut [i32], code: u32, m: i32, off: i32) {
    let half_3p = (((code >> (5 * m - 1)) & 1) as i32) << (m - 1);
    decode_3p_track(&mut out[0..3], bit_str(code, (2 * m + 1) as u32, (3 * m - 2) as u32), m - 1, off + half_3p);
    decode_2p_track(&mut out[3..5], bit_str(code, 0, (2 * m + 1) as u32), m, off);
}

fn decode_6p_track(out: &mut [i32], code: u32, m: i32, off: i32) {
    let b_offset = 1 << (m - 1);
    let half_more = (((code >> (6 * m - 5)) & 1) as i32) << (m - 1);
    let half_other = b_offset - half_more;
    match bit_str(code, (6 * m - 4) as u32, 2) {
        0 => {
            decode_1p_track(&mut out[0..1], bit_str(code, 0, m as u32), m - 1, off + half_more);
            decode_5p_track(&mut out[1..6], bit_str(code, m as u32, (5 * m - 5) as u32), m - 1, off + half_more);
        }
        1 => {
            decode_1p_track(&mut out[0..1], bit_str(code, 0, m as u32), m - 1, off + half_other);
            decode_5p_track(&mut out[1..6], bit_str(code, m as u32, (5 * m - 5) as u32), m - 1, off + half_more);
        }
        2 => {
            decode_2p_track(&mut out[0..2], bit_str(code, 0, (2 * m - 1) as u32), m - 1, off + half_other);
            decode_4p_track(&mut out[2..6], bit_str(code, (2 * m - 1) as u32, (4 * m - 4) as u32), m - 1, off + half_more);
        }
        _ => {
            decode_3p_track(&mut out[0..3], bit_str(code, (3 * m - 2) as u32, (3 * m - 2) as u32), m - 1, off);
            decode_3p_track(&mut out[3..6], bit_str(code, 0, (3 * m - 2) as u32), m - 1, off + b_offset);
        }
    }
}

fn decode_fixed_vector(fixed_vector: &mut [f32; SFR_SIZE], pulse_hi: &[u16; 4], pulse_lo: &[u16; 4], mode: i32) {
    let mut sig_pos = [[0i32; 6]; 4];
    let spacing = if mode == MODE_6K60 { 2 } else { 4 };
    match mode {
        0 => for i in 0..2 { decode_1p_track(&mut sig_pos[i][0..1], pulse_lo[i] as u32, 5, 1); },
        1 => for i in 0..4 { decode_1p_track(&mut sig_pos[i][0..1], pulse_lo[i] as u32, 4, 1); },
        2 => for i in 0..4 { decode_2p_track(&mut sig_pos[i][0..2], pulse_lo[i] as u32, 4, 1); },
        3 => {
            for i in 0..2 { decode_3p_track(&mut sig_pos[i][0..3], pulse_lo[i] as u32, 4, 1); }
            for i in 2..4 { decode_2p_track(&mut sig_pos[i][0..2], pulse_lo[i] as u32, 4, 1); }
        }
        4 => for i in 0..4 { decode_3p_track(&mut sig_pos[i][0..3], pulse_lo[i] as u32, 4, 1); },
        5 => for i in 0..4 { decode_4p_track(&mut sig_pos[i][0..4], pulse_lo[i] as u32 | (pulse_hi[i] as u32) << 14, 4, 1); },
        6 => {
            for i in 0..2 { decode_5p_track(&mut sig_pos[i][0..5], pulse_lo[i] as u32 | (pulse_hi[i] as u32) << 10, 4, 1); }
            for i in 2..4 { decode_4p_track(&mut sig_pos[i][0..4], pulse_lo[i] as u32 | (pulse_hi[i] as u32) << 14, 4, 1); }
        }
        _ => for i in 0..4 { decode_6p_track(&mut sig_pos[i][0..6], pulse_lo[i] as u32 | (pulse_hi[i] as u32) << 11, 4, 1); },
    }
    for v in fixed_vector.iter_mut() {
        *v = 0.0;
    }
    for i in 0..4 {
        for j in 0..T::PULSES_NB_PER_MODE_TR[mode as usize][i] as usize {
            let pos = ((sig_pos[i][j].abs() - 1) * spacing) as usize + i;
            fixed_vector[pos] += if sig_pos[i][j] < 0 { -1.0 } else { 1.0 };
        }
    }
}

fn decode_gains(vq_gain: u16, mode: i32) -> (f32, f32) {
    let g = if mode <= MODE_8K85 { T::QUA_GAIN_6B[vq_gain as usize] } else { T::QUA_GAIN_7B[vq_gain as usize] };
    (g[0] as f32 * (1.0 / 16384.0), g[1] as f32 * (1.0 / 2048.0))
}

fn pitch_sharpening(ctx: &mut Ctx, fixed_vector: &mut [f32; SFR_SIZE]) {
    for i in (1..SFR_SIZE).rev() {
        fixed_vector[i] -= fixed_vector[i - 1] * ctx.tilt_coef;
    }
    let lag = ctx.pitch_lag_int as usize;
    if lag > 0 {
        for i in lag..SFR_SIZE {
            fixed_vector[i] += fixed_vector[i - lag] * 0.85;
        }
    }
}

fn voice_factor(p_vector: &[f32], p_gain: f32, f_vector: &[f32], f_gain: f32) -> f32 {
    let p_ener = dot_productf(p_vector, p_vector) as f64 * p_gain as f64 * p_gain as f64;
    let f_ener = dot_productf(f_vector, f_vector) as f64 * f_gain as f64 * f_gain as f64;
    ((p_ener - f_ener) / (p_ener + f_ener + 0.01)) as f32
}

fn anti_sparseness<'a>(ctx: &'a mut Ctx, spare: &'a mut [f32; SFR_SIZE]) -> &'a [f32] {
    if ctx.fr_cur_mode > MODE_8K85 {
        return &ctx.fixed_vector;
    }
    let mut ir_nr: i32 = if ctx.pitch_gain[0] < 0.6 {
        0
    } else if ctx.pitch_gain[0] < 0.9 {
        1
    } else {
        2
    };
    if ctx.fixed_gain[0] > 3.0 * ctx.fixed_gain[1] {
        if ir_nr < 2 {
            ir_nr += 1;
        }
    } else {
        let mut count = 0;
        for i in 0..6 {
            if ctx.pitch_gain[i] < 0.6 {
                count += 1;
            }
        }
        if count > 2 {
            ir_nr = 0;
        }
        if ir_nr > ctx.prev_ir_filter_nr as i32 + 1 {
            ir_nr -= 1;
        }
    }
    ctx.prev_ir_filter_nr = ir_nr as u8;
    ir_nr += (ctx.fr_cur_mode == MODE_8K85) as i32;
    if ir_nr < 2 {
        let coef: &[f32] = if ir_nr == 0 { T::IR_FILTER_STR } else { T::IR_FILTER_MID };
        for v in spare.iter_mut() {
            *v = 0.0;
        }
        let fv = ctx.fixed_vector;
        // ff_celp_circ_addf(buf, buf, coef, i, fv[i], SFR_SIZE) accumulated:
        // buf[k] += fv[i] * coef[(k - i + SFR_SIZE) % SFR_SIZE]
        for i in 0..SFR_SIZE {
            if fv[i] != 0.0 {
                for k in 0..SFR_SIZE {
                    spare[k] += fv[i] * coef[(k + SFR_SIZE - i) % SFR_SIZE];
                }
            }
        }
        spare
    } else {
        &ctx.fixed_vector
    }
}

fn stability_factor(isf: &[f32; LP_ORDER], isf_past: &[f32; LP_ORDER]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..LP_ORDER - 1 {
        let d = isf[i] - isf_past[i];
        acc += d * d;
    }
    (1.25 - acc * 0.8 * 512.0).max(0.0)
}

fn noise_enhancer(ctx: &mut Ctx, fixed_gain: f32, voice_fac: f32, stab_fac: f32) -> f32 {
    let sm_fac = 0.5 * (1.0 - voice_fac) * stab_fac;
    let g0 = if fixed_gain < ctx.prev_tr_gain {
        ctx.prev_tr_gain.min(fixed_gain + fixed_gain * (6226.0 / 32768.0))
    } else {
        ctx.prev_tr_gain.max(fixed_gain * (27536.0 / 32768.0))
    };
    ctx.prev_tr_gain = g0;
    sm_fac * g0 + (1.0 - sm_fac) * fixed_gain
}

fn pitch_enhancer(fixed_vector: &mut [f32], voice_fac: f32) {
    let cpe = 0.125 * (1.0 + voice_fac);
    let mut last = fixed_vector[0];
    fixed_vector[0] -= cpe * fixed_vector[1];
    for i in 1..SFR_SIZE - 1 {
        let cur = fixed_vector[i];
        fixed_vector[i] -= cpe * (last + fixed_vector[i + 1]);
        last = cur;
    }
    fixed_vector[SFR_SIZE - 1] -= cpe * last;
}

fn synthesis(ctx: &mut Ctx, lpc: &[f32], excitation: &mut [f32; SFR_SIZE], fixed_gain: f32,
             fixed_vector: &[f32]) {
    for i in 0..SFR_SIZE {
        excitation[i] = ctx.pitch_gain[0] * ctx.pitch_vector[i] + fixed_gain * fixed_vector[i];
    }
    if ctx.pitch_gain[0] > 0.5 && ctx.fr_cur_mode <= MODE_8K85 {
        let energy = dot_productf(excitation, excitation);
        let pitch_factor = 0.25 * ctx.pitch_gain[0] * ctx.pitch_gain[0];
        let mut scaled = [0f32; SFR_SIZE];
        for i in 0..SFR_SIZE {
            scaled[i] = excitation[i] + pitch_factor * ctx.pitch_vector[i];
        }
        let mut tmp = [0f32; SFR_SIZE];
        scale_vector_to_given_sum_of_squares(&mut tmp, &scaled, energy);
        excitation.copy_from_slice(&tmp);
    }
    let exc: Vec<f32> = excitation.to_vec();
    lp_synthesis_filterf(&mut ctx.samples_az, LP_ORDER, lpc, &exc);
}

fn de_emphasis(ctx: &mut Ctx, in_samples: &[f32]) -> [f32; SFR_SIZE] {
    let mut out = [0f32; SFR_SIZE];
    out[0] = in_samples[0] + PREEMPH_FAC * ctx.demph_mem;
    for i in 1..SFR_SIZE {
        out[i] = in_samples[i] + out[i - 1] * PREEMPH_FAC;
    }
    ctx.demph_mem = out[SFR_SIZE - 1];
    out
}

fn upsample_5_4(samples_up: &[f32], o_size: usize) -> [f32; SFR_SIZE_16K] {
    // in points at samples_up[UPS_FIR_SIZE]; in0 = in - UPS_FIR_SIZE + 1
    let in_start = UPS_FIR_SIZE;
    let mut out = [0f32; SFR_SIZE_16K];
    let mut i = 0usize;
    let mut int_part = 0usize;
    for _j in 0..o_size / 5 {
        out[i] = samples_up[in_start + int_part];
        let mut frac_part = 4i32;
        i += 1;
        for _k in 1..5 {
            let base = in_start + int_part - UPS_FIR_SIZE + 1;
            let coef = T::UPSAMPLE_FIR[(4 - frac_part) as usize];
            out[i] = dot_productf(&samples_up[base..base + UPS_MEM_SIZE], &coef);
            int_part += 1;
            frac_part -= 1;
            i += 1;
        }
    }
    out
}

fn find_hb_gain(ctx: &Ctx, synth: &[f32], hb_idx: u16, vad: u16) -> f32 {
    let wsp = (vad > 0) as i32 as f32;
    if ctx.fr_cur_mode == MODE_23K85 {
        return T::QUA_HB_GAIN[hb_idx as usize] as f32 * (1.0 / 16384.0);
    }
    let tmp = dot_productf(&synth[..SFR_SIZE - 1], &synth[1..SFR_SIZE]);
    let tilt = if tmp > 0.0 {
        tmp / dot_productf(synth, synth)
    } else {
        0.0
    };
    ((1.0 - tilt) * (1.25 - 0.25 * wsp)).clamp(0.1, 1.0)
}

fn scaled_hb_excitation(ctx: &mut Ctx, hb_exc: &mut [f32; SFR_SIZE_16K], synth_exc: &[f32], hb_gain: f32) {
    let energy = dot_productf(synth_exc, synth_exc);
    for v in hb_exc.iter_mut() {
        *v = 32768.0 - ctx.prng.get() as u16 as f32;
    }
    let mut tmp = [0f32; SFR_SIZE_16K];
    scale_vector_to_given_sum_of_squares(&mut tmp, hb_exc, energy * hb_gain * hb_gain);
    hb_exc.copy_from_slice(&tmp);
}

fn auto_correlation(diff_isf: &[f32], mean: f32, lag: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 7..LP_ORDER - 2 {
        let prod = (diff_isf[i] - mean) * (diff_isf[i - lag] - mean);
        sum += prod * prod;
    }
    sum
}

fn extrapolate_isf(isf: &mut [f32; LP_ORDER_16K]) {
    let mut diff_isf = [0f32; LP_ORDER - 2];
    let mut corr_lag = [0f32; 3];
    isf[LP_ORDER_16K - 1] = isf[LP_ORDER - 1];
    for i in 0..LP_ORDER - 2 {
        diff_isf[i] = isf[i + 1] - isf[i];
    }
    let mut diff_mean = 0.0f32;
    for i in 2..LP_ORDER - 2 {
        diff_mean += diff_isf[i] * (1.0 / (LP_ORDER - 4) as f32);
    }
    let mut i_max_corr = 0usize;
    for i in 0..3 {
        corr_lag[i] = auto_correlation(&diff_isf, diff_mean, i + 2);
        if corr_lag[i] > corr_lag[i_max_corr] {
            i_max_corr = i;
        }
    }
    i_max_corr += 1;
    for i in LP_ORDER - 1..LP_ORDER_16K - 1 {
        isf[i] = isf[i - 1] + isf[i - 1 - i_max_corr] - isf[i - 2 - i_max_corr];
    }
    let est = 7965.0 + (isf[2] - isf[3] - isf[4]) / 6.0;
    let scale = 0.5 * (est.min(7600.0) - isf[LP_ORDER - 2]) / (isf[LP_ORDER_16K - 2] - isf[LP_ORDER - 2]);
    for (i, d) in (LP_ORDER - 1..LP_ORDER_16K - 1).zip(diff_isf.iter_mut()) {
        *d = scale * (isf[i] - isf[i - 1]);
    }
    for i in 1..LP_ORDER_16K - LP_ORDER {
        if diff_isf[i] + diff_isf[i - 1] < 5.0 {
            if diff_isf[i] > diff_isf[i - 1] {
                diff_isf[i - 1] = 5.0 - diff_isf[i];
            } else {
                diff_isf[i] = 5.0 - diff_isf[i - 1];
            }
        }
    }
    for (idx, i) in (LP_ORDER - 1..LP_ORDER_16K - 1).enumerate() {
        isf[i] = isf[i - 1] + diff_isf[idx] * (1.0 / 32768.0);
    }
    for i in 0..LP_ORDER_16K - 1 {
        isf[i] *= 0.8;
    }
}

fn lpc_weighting(out: &mut [f32], lpc: &[f32], gamma: f32) {
    let mut fac = gamma;
    for i in 0..lpc.len() {
        out[i] = lpc[i] * fac;
        fac *= gamma;
    }
}

fn hb_synthesis(mode: i32, lp_coef_sub: &[f32; LP_ORDER], subframe: usize, samples_buf: &mut [f32], start: usize, exc: &[f32],
                isf: &[f32; LP_ORDER], isf_past: &[f32; LP_ORDER]) {
    let mut hb_lpc = [0f32; LP_ORDER_16K];
    if mode == MODE_6K60 {
        let mut e_isf = [0f32; LP_ORDER_16K];
        let w = T::ISFP_INTER[subframe];
        for i in 0..LP_ORDER {
            e_isf[i] = w * isf_past[i] + (1.0 - w) * isf[i];
        }
        extrapolate_isf(&mut e_isf);
        e_isf[LP_ORDER_16K - 1] *= 2.0;
        let mut e_isp = [0f64; LP_ORDER_16K];
        lsf2lspd(&mut e_isp, &e_isf);
        amrwb_lsp2lpc(&e_isp, &mut hb_lpc);
        let hb_src = hb_lpc;
        lpc_weighting(&mut hb_lpc, &hb_src, 0.9);
        lp_synthesis_filterf(samples_buf, start, &hb_lpc, exc);
    } else {
        lpc_weighting(&mut hb_lpc, lp_coef_sub, 0.6);
        lp_synthesis_filterf(samples_buf, start, &hb_lpc[..LP_ORDER], exc);
    }
}

fn hb_fir_filter(out: &mut [f32], coef: &[f32], mem: &mut [f32; HB_FIR_SIZE], inp: &[f32]) {
    let mut data = [0f32; SFR_SIZE_16K + HB_FIR_SIZE];
    data[..HB_FIR_SIZE].copy_from_slice(mem);
    data[HB_FIR_SIZE..].copy_from_slice(&inp[..SFR_SIZE_16K]);
    for i in 0..SFR_SIZE_16K {
        let mut v = 0.0f32;
        for j in 0..=HB_FIR_SIZE {
            v += data[i + j] * coef[j];
        }
        out[i] = v;
    }
    mem.copy_from_slice(&data[SFR_SIZE_16K..]);
}

fn update_sub_state(ctx: &mut Ctx) {
    ctx.excitation_buf.copy_within(SFR_SIZE..SFR_SIZE + P_DELAY_MAX + LP_ORDER + 1, 0);
    ctx.pitch_gain.copy_within(0..5, 1);
    ctx.fixed_gain.copy_within(0..1, 1);
    ctx.samples_az.copy_within(SFR_SIZE..SFR_SIZE + LP_ORDER, 0);
    ctx.samples_up.copy_within(SFR_SIZE..SFR_SIZE + UPS_MEM_SIZE, 0);
    ctx.samples_hb.copy_within(SFR_SIZE_16K..SFR_SIZE_16K + LP_ORDER_16K, 0);
}

fn noise_gen_amrwb(seed: &mut i16) -> i16 {
    *seed = ((*seed as i32 * 31821 + 13849) as u16) as i16;
    *seed
}

fn decode_sid_frame(ctx: &mut Ctx, buf: &[u8], ind: &mut [i32; 5], en_idx: &mut i32) -> bool {
    let mut gb = rustmpeg_bitstream::GetBitContext::init_get_bits(buf);
    ind[0] = gb.get_bits(6) as i32;
    ind[1] = gb.get_bits(6) as i32;
    ind[2] = gb.get_bits(6) as i32;
    ind[3] = gb.get_bits(5) as i32;
    ind[4] = gb.get_bits(5) as i32;
    *en_idx = gb.get_bits(6) as i32;
    let dith = gb.get_bits(1) != 0;
    let sid_update = gb.get_bits(1) != 0;
    if sid_update {
        ctx.cn_dith = dith;
    }
    sid_update
}

fn decode_isf_noise(ind: &[i32; 5], isf_q: &mut [f32; LP_ORDER]) {
    isf_q[0] = T::DICO1_ISF_NOISE[ind[0] as usize][0] as f32 * (1.0 / 32768.0);
    isf_q[1] = T::DICO1_ISF_NOISE[ind[0] as usize][1] as f32 * (1.0 / 32768.0);
    for i in 0..3 {
        isf_q[i + 2] = T::DICO2_ISF_NOISE[ind[1] as usize][i] as f32 * (1.0 / 32768.0);
        isf_q[i + 5] = T::DICO3_ISF_NOISE[ind[2] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..4 {
        isf_q[i + 8] = T::DICO4_ISF_NOISE[ind[3] as usize][i] as f32 * (1.0 / 32768.0);
        isf_q[i + 12] = T::DICO5_ISF_NOISE[ind[4] as usize][i] as f32 * (1.0 / 32768.0);
    }
    for i in 0..LP_ORDER {
        isf_q[i] += T::MEAN_ISF_NOISE[i] as f32 * (1.0 / 32768.0);
    }
    set_min_dist_lsf(&mut isf_q[..LP_ORDER - 1], MIN_ISF_SPACING);
}

fn cn_dither_noise(ctx: &mut Ctx) -> f32 {
    ((noise_gen_amrwb(&mut ctx.cn_dither_seed) >> 1) as i32
        + (noise_gen_amrwb(&mut ctx.cn_dither_seed) >> 1) as i32) as f32
        * (1.0 / 32768.0)
}

fn cn_dithering(ctx: &mut Ctx, isf: &mut [f32; LP_ORDER], log_en: &mut f32) {
    *log_en = (*log_en + cn_dither_noise(ctx) * CN_DITH_GAIN_FAC).max(0.0);
    let mut fac = ISF_DITH_FAC_LOW;
    isf[0] = (isf[0] + cn_dither_noise(ctx) * fac).max(MIN_ISF_SPACING);
    for i in 1..LP_ORDER - 1 {
        fac += ISF_DITH_FAC_STEP;
        let cur = isf[i] + cn_dither_noise(ctx) * fac;
        isf[i] = cur.max(isf[i - 1] + ISF_DITH_GAP);
    }
    isf[LP_ORDER - 2] = isf[LP_ORDER - 2].min(0.5);
}

fn dtx_activity_update(ctx: &mut Ctx, isf: &[f32; LP_ORDER], exc_energy: f32) {
    ctx.hist_ptr = (ctx.hist_ptr + 1) & (DTX_HIST_SIZE - 1);
    ctx.isf_hist[ctx.hist_ptr] = *isf;
    ctx.log_en_hist[ctx.hist_ptr] =
        (exc_energy.max(1.0) / (4 * SFR_SIZE) as f32).log2();
}

fn dtx_dec(ctx: &mut Ctx, cn_exc: &mut [f32], new_state: i32, ind: &[i32; 5], en_idx: i32) {
    if ctx.hangover_added && ctx.sid_frame {
        let ptr = (ctx.hist_ptr + 1) & (DTX_HIST_SIZE - 1);
        ctx.isf_hist[ptr] = ctx.isf_hist[ctx.hist_ptr];
        ctx.log_en_hist[ptr] = ctx.log_en_hist[ctx.hist_ptr];
        let mut s = 0.0f32;
        for i in 0..DTX_HIST_SIZE {
            s += ctx.log_en_hist[i];
        }
        ctx.cn_log_en = (s / DTX_HIST_SIZE as f32 + 2.0).max(0.0);
        for j in 0..LP_ORDER {
            let mut acc = 0.0f32;
            for i in 0..DTX_HIST_SIZE {
                acc += ctx.isf_hist[i][j];
            }
            ctx.cn_isf[j] = acc / DTX_HIST_SIZE as f32;
        }
    }
    if ctx.sid_frame {
        ctx.cn_isf_old = ctx.cn_isf;
        ctx.cn_log_en_old = ctx.cn_log_en;
        if ctx.valid_data {
            let period = ctx.since_last_sid.min(32);
            ctx.sid_period_inv = if period >= 2 { 1.0 / period as f32 } else { 0.5 };
            decode_isf_noise(ind, &mut ctx.cn_isf);
            ctx.cn_log_en = en_idx as f32 * (1.0 / 2.625);
            if !ctx.data_updated || ctx.dtx_state == DTX_SPEECH {
                ctx.cn_isf_old = ctx.cn_isf;
                ctx.cn_log_en_old = ctx.cn_log_en;
            }
        }
    }
    if ctx.sid_frame && ctx.valid_data {
        ctx.since_last_sid = 0;
    }
    let int_fac = (ctx.since_last_sid as f32 * ctx.sid_period_inv).min(1.0);
    let mut log_en = int_fac * ctx.cn_log_en + (1.0 - int_fac) * ctx.cn_log_en_old;
    for j in 0..LP_ORDER {
        ctx.isf_cur[j] = int_fac * ctx.cn_isf[j] + (1.0 - int_fac) * ctx.cn_isf_old[j];
    }
    if ctx.cn_dith {
        let mut isf_tmp = ctx.isf_cur;
        cn_dithering(ctx, &mut isf_tmp, &mut log_en);
        ctx.isf_cur = isf_tmp;
    }
    for i in 0..4 * SFR_SIZE {
        cn_exc[i] = (noise_gen_amrwb(&mut ctx.cn_seed) >> 4) as f32;
    }
    let mut tmp = [0f32; 4 * SFR_SIZE];
    scale_vector_to_given_sum_of_squares(&mut tmp, cn_exc,
        (4 * SFR_SIZE) as f32 * (log_en - 2.0).exp2());
    cn_exc.copy_from_slice(&tmp);
    if new_state == DTX_MUTE {
        let mut period = ctx.since_last_sid;
        if period > 32 {
            period = 32;
        }
        if period <= 0 {
            period = 8;
        }
        ctx.sid_period_inv = 1.0 / period as f32;
        ctx.since_last_sid = 0;
        ctx.cn_log_en_old = ctx.cn_log_en;
        ctx.cn_log_en -= CN_LOG_EN_MUTE_STEP;
    }
    if ctx.sid_frame && (ctx.valid_data || (!ctx.valid_data && ctx.hangover_added)) {
        ctx.since_last_sid = 0;
        ctx.data_updated = true;
    }
}

fn dtx_handler(ctx: &mut Ctx, frame_type: i32) -> i32 {
    let in_dtx_inputs = frame_type == RX_SID_FIRST
        || frame_type == RX_SID_UPDATE
        || frame_type == RX_SID_BAD
        || ((ctx.dtx_state == DTX || ctx.dtx_state == DTX_MUTE)
            && (frame_type == RX_NO_DATA || frame_type == RX_SPEECH_BAD || frame_type == RX_SPEECH_LOST));
    let mut new_state;
    if in_dtx_inputs {
        new_state = DTX;
        if ctx.dtx_state == DTX_MUTE
            && (frame_type == RX_SID_BAD || frame_type == RX_SID_FIRST
                || frame_type == RX_SPEECH_LOST || frame_type == RX_NO_DATA)
        {
            new_state = DTX_MUTE;
        }
        ctx.since_last_sid = (ctx.since_last_sid + 1).min(32767);
        if frame_type != RX_SID_UPDATE && ctx.since_last_sid > DTX_MAX_EMPTY_THRESH {
            new_state = DTX_MUTE;
        }
    } else {
        new_state = DTX_SPEECH;
        ctx.since_last_sid = 0;
    }
    if !ctx.data_updated && frame_type == RX_SID_UPDATE {
        ctx.dec_ana_elapsed = 0;
    }
    ctx.dec_ana_elapsed = (ctx.dec_ana_elapsed + 1).min(32767);
    ctx.hangover_added = false;
    let enc_state = if frame_type == RX_SID_FIRST
        || frame_type == RX_SID_UPDATE
        || frame_type == RX_SID_BAD
        || (frame_type == RX_NO_DATA && (ctx.dtx_state != DTX_SPEECH || ctx.vad_hist >= DTX_HANG_CONST))
    {
        DTX
    } else {
        DTX_SPEECH
    };
    if enc_state == DTX_SPEECH {
        ctx.hangover_count = DTX_HANG_CONST;
    } else if ctx.dec_ana_elapsed > DTX_ELAPSED_FRAMES_THRESH {
        ctx.hangover_added = true;
        ctx.dec_ana_elapsed = 0;
        ctx.hangover_count = 0;
    } else if ctx.hangover_count == 0 {
        ctx.dec_ana_elapsed = 0;
    } else {
        ctx.hangover_count -= 1;
    }
    if new_state != DTX_SPEECH {
        ctx.sid_frame = false;
        ctx.valid_data = false;
        if frame_type == RX_SID_FIRST {
            ctx.sid_frame = true;
        } else if frame_type == RX_SID_UPDATE {
            ctx.sid_frame = true;
            ctx.valid_data = true;
        } else if frame_type == RX_SID_BAD {
            ctx.sid_frame = true;
            ctx.hangover_added = false;
        }
    }
    new_state
}

fn cn_reset_speech_state(ctx: &mut Ctx) {
    for v in ctx.excitation_buf.iter_mut() {
        *v = 0.0;
    }
    for v in ctx.isf_q_past.iter_mut() {
        *v = 0.0;
    }
    ctx.first_frame = true;
    ctx.prev_tr_gain = 0.0;
    ctx.prev_ir_filter_nr = 0;
    ctx.tilt_coef = 0.0;
    for v in ctx.pitch_gain.iter_mut() {
        *v = 0.0;
    }
    for v in ctx.fixed_gain.iter_mut() {
        *v = 0.0;
    }
    ctx.prev_sparse_fixed_gain = 0.0;
}

fn subframe_output(ctx: &mut Ctx, sub_buf: &mut [f32], synth_exc: &[f32], sub: usize,
                   hb_idx: u16, vad: u16, hf_gain: f32) {
    // de-emphasis into samples_up[UPS_MEM_SIZE..]
    let az = ctx.samples_az[LP_ORDER..LP_ORDER + SFR_SIZE].to_vec();
    let demph = de_emphasis(ctx, &az);
    ctx.samples_up[UPS_MEM_SIZE..UPS_MEM_SIZE + SFR_SIZE].copy_from_slice(&demph);
    // hpf 31 (in place on samples_up segment)
    {
        let seg: Vec<f32> = ctx.samples_up[UPS_MEM_SIZE..UPS_MEM_SIZE + SFR_SIZE].to_vec();
        let mut tmp = [0f32; SFR_SIZE];
        tmp.copy_from_slice(&seg);
        apply_order_2_transfer(&mut tmp, &T::HPF_ZEROS, &T::HPF_31_POLES, T::HPF_31_GAIN, &mut ctx.hpf_31_mem);
        ctx.samples_up[UPS_MEM_SIZE..UPS_MEM_SIZE + SFR_SIZE].copy_from_slice(&tmp);
    }
    let up = upsample_5_4(&ctx.samples_up, SFR_SIZE_16K);
    sub_buf[..SFR_SIZE_16K].copy_from_slice(&up);
    // high band from samples_up with 400Hz HPF
    let mut hb_samples = [0f32; SFR_SIZE_16K];
    {
        let seg: Vec<f32> = ctx.samples_up[UPS_MEM_SIZE..UPS_MEM_SIZE + SFR_SIZE].to_vec();
        let mut tmp = [0f32; SFR_SIZE];
        tmp.copy_from_slice(&seg);
        apply_order_2_transfer(&mut tmp, &T::HPF_ZEROS, &T::HPF_400_POLES, T::HPF_400_GAIN, &mut ctx.hpf_400_mem);
        hb_samples[..SFR_SIZE].copy_from_slice(&tmp);
    }
    let hb_gain = find_hb_gain(ctx, &hb_samples, hb_idx, vad);
    let mut hb_exc = [0f32; SFR_SIZE_16K];
    scaled_hb_excitation(ctx, &mut hb_exc, synth_exc, hb_gain * hf_gain);
    let isf_cur = ctx.isf_cur;
    let isf_past = ctx.isf_past_final;
    let hb_mode = ctx.fr_cur_mode;
    let lp_sub = ctx.lp_coef[sub];
    hb_synthesis(hb_mode, &lp_sub, sub, &mut ctx.samples_hb, LP_ORDER_16K, &hb_exc, &isf_cur, &isf_past);
    let hb_in: Vec<f32> = ctx.samples_hb[LP_ORDER_16K..LP_ORDER_16K + SFR_SIZE_16K].to_vec();
    let mut filtered = [0f32; SFR_SIZE_16K];
    hb_fir_filter(&mut filtered, T::BPF_6_7_COEF, &mut ctx.bpf_6_7_mem, &hb_in);
    if ctx.fr_cur_mode == MODE_23K85 {
        let inp = filtered;
        hb_fir_filter(&mut filtered, T::LPF_7_COEF, &mut ctx.lpf_7_mem, &inp);
    }
    for i in 0..SFR_SIZE_16K {
        sub_buf[i] = (sub_buf[i] + filtered[i]) * (1.0 / 32768.0);
    }
    update_sub_state(ctx);
}

fn cn_frame(ctx: &mut Ctx, new_state: i32, ind: &[i32; 5], en_idx: i32, buf_out: &mut [f32]) {
    let mut cn_exc = [0f32; 4 * SFR_SIZE];
    let mut synth_exc = [0f32; SFR_SIZE];
    dtx_dec(ctx, &mut cn_exc, new_state, ind, en_idx);
    set_min_dist_lsf(&mut ctx.isf_cur[..LP_ORDER - 1], MIN_ISF_SPACING);
    ctx.isf_cur[LP_ORDER - 1] *= 2.0;
    let mut isp3 = [0f64; LP_ORDER];
    lsf2lspd(&mut isp3, &ctx.isf_cur);
    ctx.isp[3] = isp3;
    amrwb_lsp2lpc(&isp3, &mut ctx.lp_coef[0]);
    for sub in 1..4 {
        ctx.lp_coef[sub] = ctx.lp_coef[0];
    }
    ctx.pitch_gain[0] = 0.0;
    let vad_arg = if ctx.vad_hist == 0 { 1 } else { 0 };
    for sub in 0..4 {
        ctx.fixed_vector.copy_from_slice(&cn_exc[sub * SFR_SIZE..(sub + 1) * SFR_SIZE]);
        let lpc = ctx.lp_coef[sub];
        let fv = ctx.fixed_vector;
        synthesis(ctx, &lpc, &mut synth_exc, 1.0, &fv);
        let sub_buf = &mut buf_out[sub * SFR_SIZE_16K..(sub + 1) * SFR_SIZE_16K];
        subframe_output(ctx, sub_buf, &synth_exc, sub, 0, vad_arg, CN_HF_GAIN_FAC);
    }
    ctx.isp_sub4_past = ctx.isp[3];
    ctx.isf_past_final = ctx.isf_cur;
    cn_reset_speech_state(ctx);
    ctx.dtx_state = new_state;
}

fn decode_frame_channel(ctx: &mut Ctx, buf: &[u8], expected_fr_size: usize,
                        buf_out: &mut [f32]) -> Result<(), i32> {
    // header
    ctx.fr_cur_mode = ((buf[0] >> 3) & 0x0F) as i32;
    ctx.fr_quality = (buf[0] & 0x4) == 0x4;
    let mode = ctx.fr_cur_mode;
    let mut sid_ind = [0i32; 5];
    let mut sid_en_idx = 0i32;
    let rx_type = if mode == MODE_SID {
        if ctx.fr_quality {
            if decode_sid_frame(ctx, &buf[1..6], &mut sid_ind, &mut sid_en_idx) {
                RX_SID_UPDATE
            } else {
                RX_SID_FIRST
            }
        } else {
            RX_SID_BAD
        }
    } else if mode == NO_DATA || (mode > MODE_SID && mode < SP_LOST) {
        RX_NO_DATA
    } else if mode == SP_LOST {
        RX_SPEECH_LOST
    } else if !ctx.fr_quality {
        RX_SPEECH_BAD
    } else {
        RX_SPEECH_GOOD
    };
    let new_state = dtx_handler(ctx, rx_type);
    if new_state != DTX_SPEECH {
        cn_frame(ctx, new_state, &sid_ind, sid_en_idx, buf_out);
        return Ok(());
    }
    if mode > MODE_SID || !ctx.fr_quality {
        for v in buf_out.iter_mut() {
            *v = 0.0;
        }
        return Ok(());
    }
    bit_reorder(&mut ctx.frame, &buf[1..expected_fr_size], order_for_mode(mode));
    let cf = ctx.frame.clone();
    if mode == MODE_6K60 {
        decode_isf_indices_36b(&cf.isp_id, &mut ctx.isf_cur);
    } else {
        decode_isf_indices_46b(&cf.isp_id, &mut ctx.isf_cur);
    }
    let mut isf_past = ctx.isf_q_past;
    isf_add_mean_and_past(&mut ctx.isf_cur, &mut isf_past);
    ctx.isf_q_past = isf_past;
    set_min_dist_lsf(&mut ctx.isf_cur[..LP_ORDER - 1], MIN_ISF_SPACING);
    let stab_fac = stability_factor(&ctx.isf_cur, &ctx.isf_past_final);
    ctx.isf_cur[LP_ORDER - 1] *= 2.0;
    let mut isp3 = [0f64; LP_ORDER];
    lsf2lspd(&mut isp3, &ctx.isf_cur);
    ctx.isp[3] = isp3;
    if ctx.first_frame {
        ctx.first_frame = false;
        ctx.isp_sub4_past = isp3;
    }
    let past4 = ctx.isp_sub4_past;
    interpolate_isp(&mut ctx.isp, &past4);
    for sub in 0..4 {
        let isp = ctx.isp[sub];
        amrwb_lsp2lpc(&isp, &mut ctx.lp_coef[sub]);
    }
    let mut frame_exc_energy = 0.0f32;
    let mut spare = [0f32; SFR_SIZE];
    for sub in 0..4 {
        let cur_subframe = cf.subframe[sub].clone();
        decode_pitch_vector(ctx, &cur_subframe, sub as i32);
        decode_fixed_vector(&mut ctx.fixed_vector, &cur_subframe.pul_ih, &cur_subframe.pul_il, mode);
        let mut fv_tmp = ctx.fixed_vector;
        pitch_sharpening(ctx, &mut fv_tmp);
        ctx.fixed_vector = fv_tmp;
        let (pitch_gain, fixed_gain_factor) = decode_gains(cur_subframe.vq_gain, mode);
        ctx.pitch_gain[0] = pitch_gain;
        let fv_energy = dot_productf(&ctx.fixed_vector, &ctx.fixed_vector) / SFR_SIZE as f32;
        ctx.fixed_gain[0] = set_fixed_gain(fixed_gain_factor, fv_energy, &mut ctx.prediction_error,
                                           ENERGY_MEAN, T::ENERGY_PRED_FAC);
        let voice_fac = voice_factor(&ctx.pitch_vector, ctx.pitch_gain[0],
                                     &ctx.fixed_vector, ctx.fixed_gain[0]);
        ctx.tilt_coef = voice_fac * 0.25 + 0.25;
        let start = P_DELAY_MAX + LP_ORDER + 1;
        for i in 0..SFR_SIZE {
            let v = ctx.excitation_buf[start + i] * ctx.pitch_gain[0]
                + ctx.fixed_gain[0] * ctx.fixed_vector[i];
            ctx.excitation_buf[start + i] = v.trunc();
        }
        frame_exc_energy += dot_productf(&ctx.excitation_buf[start..start + SFR_SIZE].to_vec(),
                                         &ctx.excitation_buf[start..start + SFR_SIZE].to_vec());
        let synth_fixed_gain = noise_enhancer(ctx, ctx.fixed_gain[0], voice_fac, stab_fac);
        // anti_sparseness may return spare buffer; clone the chosen vector.
        let synth_vec: Vec<f32> = {
            let r = anti_sparseness(ctx, &mut spare);
            r.to_vec()
        };
        let mut synth_fixed_vector = [0f32; SFR_SIZE];
        synth_fixed_vector.copy_from_slice(&synth_vec);
        pitch_enhancer(&mut synth_fixed_vector, voice_fac);
        let mut synth_exc = [0f32; SFR_SIZE];
        let lpc = ctx.lp_coef[sub];
        synthesis(ctx, &lpc, &mut synth_exc, synth_fixed_gain, &synth_fixed_vector);
        let sub_buf = &mut buf_out[sub * SFR_SIZE_16K..(sub + 1) * SFR_SIZE_16K];
        subframe_output(ctx, sub_buf, &synth_exc, sub, cur_subframe.hb_gain, cf.vad as u16, 1.0);
    }
    ctx.isp_sub4_past = ctx.isp[3];
    ctx.isf_past_final = ctx.isf_cur;
    ctx.isf_cur[LP_ORDER - 1] *= 0.5;
    let isf_now = ctx.isf_cur;
    dtx_activity_update(ctx, &isf_now, frame_exc_energy);
    ctx.isf_cur[LP_ORDER - 1] *= 2.0;
    if ctx.fr_quality {
        ctx.vad_hist = if cf.vad != 0 { 0 } else { (ctx.vad_hist + 1).min(32767) };
    } else if ctx.vad_hist > 0 {
        ctx.vad_hist = (ctx.vad_hist + 1).min(32767);
    }
    ctx.dtx_state = new_state;
    Ok(())
}

pub struct AmrWbDecoder {
    channels: usize,
    ctxs: Vec<Ctx>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl AmrWbDecoder {
    pub fn new() -> Self {
        AmrWbDecoder { channels: 0, ctxs: Vec::new(), queue: VecDeque::new(), flushed: false, opened: false }
    }
}

impl Default for AmrWbDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for AmrWbDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = if par.ch_layout.nb_channels == 0 { 1 } else { par.ch_layout.nb_channels as usize };
        self.ctxs = (0..self.channels).map(|_| Ctx::new()).collect();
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
                if data.is_empty() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mode0 = ((data[0] >> 3) & 0x0F) as i32;
                let expected = ((T::CF_SIZES_WB[mode0 as usize] as usize + 7) >> 3) + 1;
                if data.len() < expected * self.channels {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut frame = AVFrame::new();
                frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
                frame.nb_samples = (4 * SFR_SIZE_16K) as i32;
                frame.channels = self.channels as i32;
                frame.sample_rate = 16000;
                for ch in 0..self.channels {
                    let cdata = &data[ch * expected..(ch + 1) * expected];
                    let mut out = vec![0f32; 4 * SFR_SIZE_16K];
                    decode_frame_channel(&mut self.ctxs[ch], cdata, expected, &mut out)?;
                    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
                    frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    frame.linesize[ch] = bytes.len() as i32;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AMR_WB
    }

    fn name(&self) -> &'static str {
        "amrwb"
    }
}
