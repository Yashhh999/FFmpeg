//! AMR-NB decoder (amrnbdec.c), clean-room port. Float ACELP.
//! Speech path ported faithfully; DTX/comfort-noise state machine included.

use crate::amrnb_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AMR_NB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const LP_ORDER: usize = 10;
const AMR_SUBFRAME_SIZE: usize = 40;
const AMR_BLOCK_SIZE: usize = 160;
const PITCH_DELAY_MAX: usize = 143;
const AMR_SAMPLE_BOUND: f32 = 32768.0;
const AMR_SAMPLE_SCALE: f32 = 2.0 / 32768.0;
const PRED_FAC_12K2: f32 = 0.65;
const LSF_R_FAC: f32 = 8000.0 / 32768.0;
const MIN_LSF_SPACING: f32 = 50.0488 / 8000.0;
const PITCH_LAG_MIN_12K2: i32 = 18;
const LSF_ALPHA: f32 = 29491.0 / 32768.0;
const LSF_ONE_ALPHA: f32 = 3277.0 / 32768.0;
const LSF_ALPHA_5: f32 = 31128.0 / 32768.0;
const LSF_ONE_ALPHA_5: f32 = 1639.0 / 32768.0;
const MIN_ENERGY: f32 = -14.0;
const SHARP_MAX: f32 = 0.79449462890625;
const DTX_HIST_SIZE: usize = 8;

const MODE_4K75: i32 = 0;
const MODE_5K15: i32 = 1;
const MODE_5K9: i32 = 2;
const MODE_6K7: i32 = 3;
const MODE_7K4: i32 = 4;
const MODE_7K95: i32 = 5;
const MODE_10K2: i32 = 6;
const MODE_12K2: i32 = 7;
const MODE_DTX: i32 = 8;
const N_MODES: i32 = 9;
const NO_DATA: i32 = 15;

const RX_SPEECH_GOOD: i32 = 0;
const RX_SPEECH_DEGRADED: i32 = 1;
const RX_ONSET: i32 = 2;
const RX_SPEECH_BAD: i32 = 3;
const RX_SID_FIRST: i32 = 4;
const RX_SID_UPDATE: i32 = 5;
const RX_SID_BAD: i32 = 6;
const RX_NO_DATA: i32 = 7;

const DTX_SPEECH: i32 = 0;
const DTX: i32 = 1;
const DTX_MUTE: i32 = 2;

const POW_0_7: [f32; 10] = [0.7, 0.49, 0.343, 0.2401, 0.16807, 0.117649, 0.082354, 0.057648, 0.040354, 0.028248];
const POW_0_75: [f32; 10] = [0.75, 0.5625, 0.421875, 0.316406, 0.237305, 0.177979, 0.133484, 0.100113, 0.075085, 0.056314];
const POW_0_55: [f32; 10] = [0.55, 0.3025, 0.166375, 0.091506, 0.050328, 0.027681, 0.015224, 0.008373, 0.004605, 0.002533];
const POW_0_5: [f32; 10] = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.001953125, 0.0009765625];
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
const HIGHPASS_ZEROS: [f32; 2] = [-2.0, 1.0];
const HIGHPASS_POLES: [f32; 2] = [-1.933105469, 0.935913085];
const HIGHPASS_GAIN: f32 = 0.939819335;

#[derive(Clone, Default)]
struct AmrSubframe {
    p_lag: u16,
    p_gain: u16,
    fixed_gain: u16,
    pulses: [u16; 10],
}

#[derive(Clone, Default)]
struct AmrFrame {
    lsf: [u16; 5],
    subframe: [AmrSubframe; 4],
}

impl AmrFrame {
    // byte-offset field access for bit reorder (u16 fields, LE)
    fn get_field(&self, off: usize) -> u16 {
        let sf_size = 26usize;
        if off < 10 {
            self.lsf[off / 2]
        } else {
            let s = (off - 10) / sf_size;
            let within = (off - 10) % sf_size;
            let sub = &self.subframe[s];
            match within {
                0 => sub.p_lag,
                2 => sub.p_gain,
                4 => sub.fixed_gain,
                _ => sub.pulses[(within - 6) / 2],
            }
        }
    }
    fn set_field(&mut self, off: usize, val: u16) {
        let sf_size = 26usize;
        if off < 10 {
            self.lsf[off / 2] = val;
        } else {
            let s = (off - 10) / sf_size;
            let within = (off - 10) % sf_size;
            let sub = &mut self.subframe[s];
            match within {
                0 => sub.p_lag = val,
                2 => sub.p_gain = val,
                4 => sub.fixed_gain = val,
                _ => sub.pulses[(within - 6) / 2] = val,
            }
        }
    }
}

fn amr_bit_reorder(frame: &mut AmrFrame, src: &[u8], order: &[u8]) {
    // ff_amr_bit_reorder (amr.h): memset out 0; per field: field = 0;
    // for each listed bit position: field = (field<<1) | ((data[pos>>3] >> (pos&7)) & 1)
    let mut oi = 0usize;
    while oi < order.len() {
        let nbits = order[oi] as usize;
        if nbits == 0 {
            break;
        }
        oi += 1;
        let field_off = order[oi] as usize;
        oi += 1;
        let mut field: u16 = 0;
        for _ in 0..nbits {
            let bit = order[oi] as usize;
            oi += 1;
            let b = if bit / 8 < src.len() {
                (src[bit / 8] >> (bit & 7)) & 1
            } else {
                0
            };
            field = (field << 1) | b as u16;
        }
        frame.set_field(field_off, field);
    }
}

fn order_for_mode(mode: i32) -> &'static [u8] {
    match mode {
        MODE_4K75 => T::ORDER_4K75,
        MODE_5K15 => T::ORDER_5K15,
        MODE_5K9 => T::ORDER_5K9,
        MODE_6K7 => T::ORDER_6K7,
        MODE_7K4 => T::ORDER_7K4,
        MODE_7K95 => T::ORDER_7K95,
        MODE_10K2 => T::ORDER_10K2,
        _ => T::ORDER_12K2,
    }
}

#[derive(Clone)]
struct AmrCtx {
    frame: AmrFrame,
    bad_frame_indicator: bool,
    cur_frame_mode: i32,
    prev_lsf_r: [i16; LP_ORDER],
    lsp: [[f64; LP_ORDER]; 4],
    prev_lsp_sub4: [f64; LP_ORDER],
    lsf_q: [[f32; LP_ORDER]; 4],
    lsf_avg: [f32; LP_ORDER],
    lpc: [[f32; LP_ORDER]; 4],
    pitch_lag_int: u8,
    excitation_buf: Vec<f32>,
    pitch_vector: [f32; AMR_SUBFRAME_SIZE],
    fixed_vector: [f32; AMR_SUBFRAME_SIZE],
    prediction_error: [f32; 4],
    pitch_gain: [f32; 5],
    fixed_gain: [f32; 5],
    beta: f32,
    diff_count: u8,
    hang_count: u8,
    prev_sparse_fixed_gain: f32,
    prev_ir_filter_nr: u8,
    ir_filter_onset: u8,
    postfilter_mem: [f32; 10],
    tilt_mem: f32,
    postfilter_agc: f32,
    high_pass_mem: [f32; 2],
    samples_in: [f32; LP_ORDER + AMR_SUBFRAME_SIZE],
    // DTX/CN state
    dtx_state: i32,
    since_last_sid: i32,
    sid_period_inv: f32,
    cn_log_en: f32,
    cn_log_en_old: f32,
    cn_lsp: [f32; LP_ORDER],
    cn_lsp_old: [f32; LP_ORDER],
    cn_seed: u32,
    lsf_hist: [[f32; LP_ORDER]; DTX_HIST_SIZE],
    lsf_hist_mean: [[f32; LP_ORDER]; DTX_HIST_SIZE],
    log_en_hist: [f32; DTX_HIST_SIZE],
    lsf_hist_ptr: usize,
    log_en_hist_ptr: usize,
    log_en_adjust: f32,
    log_pg_mean: f32,
    hangover_count: i32,
    dec_ana_elapsed: i32,
    hangover_added: i32,
    sid_frame: i32,
    valid_data: i32,
    data_updated: i32,
    prev_bf: i32,
    bfh_state: i32,
    no_data_seed: u32,
    ec_gain_pbuf: [f32; 5],
    ec_gain_past_pit: f32,
    ec_gain_prev_pit: f32,
    ec_gain_gbuf: [f32; 5],
    ec_gain_past_code: f32,
    ec_gain_prev_code: f32,
}

const CN_PN_SEED_INIT: u32 = 0x7FFFFF01;

impl AmrCtx {
    fn new() -> Self {
        let mut c = AmrCtx {
            frame: AmrFrame::default(),
            bad_frame_indicator: false,
            cur_frame_mode: MODE_12K2,
            prev_lsf_r: [0; LP_ORDER],
            lsp: [[0.0; LP_ORDER]; 4],
            prev_lsp_sub4: [0.0; LP_ORDER],
            lsf_q: [[0.0; LP_ORDER]; 4],
            lsf_avg: [0.0; LP_ORDER],
            lpc: [[0.0; LP_ORDER]; 4],
            pitch_lag_int: 0,
            excitation_buf: vec![0.0; PITCH_DELAY_MAX + LP_ORDER + 1 + AMR_SUBFRAME_SIZE],
            pitch_vector: [0.0; AMR_SUBFRAME_SIZE],
            fixed_vector: [0.0; AMR_SUBFRAME_SIZE],
            prediction_error: [MIN_ENERGY; 4],
            pitch_gain: [0.0; 5],
            fixed_gain: [0.0; 5],
            beta: 0.0,
            diff_count: 0,
            hang_count: 0,
            prev_sparse_fixed_gain: 0.0,
            prev_ir_filter_nr: 0,
            ir_filter_onset: 0,
            postfilter_mem: [0.0; 10],
            tilt_mem: 0.0,
            postfilter_agc: 0.0,
            high_pass_mem: [0.0; 2],
            samples_in: [0.0; LP_ORDER + AMR_SUBFRAME_SIZE],
            dtx_state: DTX,
            since_last_sid: 0,
            sid_period_inv: 0.25,
            cn_log_en: 3500.0 / 2048.0,
            cn_log_en_old: 3500.0 / 2048.0,
            cn_lsp: [0.0; LP_ORDER],
            cn_lsp_old: [0.0; LP_ORDER],
            cn_seed: CN_PN_SEED_INIT,
            lsf_hist: [[0.0; LP_ORDER]; DTX_HIST_SIZE],
            lsf_hist_mean: [[0.0; LP_ORDER]; DTX_HIST_SIZE],
            log_en_hist: [0.0; DTX_HIST_SIZE],
            lsf_hist_ptr: 0,
            log_en_hist_ptr: 0,
            log_en_adjust: 0.0,
            log_pg_mean: 0.0,
            hangover_count: 7,
            dec_ana_elapsed: 32767,
            hangover_added: 0,
            sid_frame: 0,
            valid_data: 0,
            data_updated: 0,
            prev_bf: 0,
            bfh_state: 0,
            no_data_seed: 21845,
            ec_gain_pbuf: [1640.0 / 16384.0; 5],
            ec_gain_past_pit: 0.0,
            ec_gain_prev_pit: 1.0,
            ec_gain_gbuf: [1.0; 5],
            ec_gain_past_code: 0.0,
            ec_gain_prev_code: 1.0,
        };
        for i in 0..LP_ORDER {
            c.prev_lsp_sub4[i] = T::LSP_SUB4_INIT[i] as f64 * 1000.0 / 32768.0;
            c.lsf_avg[i] = T::LSP_AVG_INIT[i] as f32 / 32768.0;
            c.lsf_q[3][i] = c.lsf_avg[i];
            c.cn_lsp[i] = T::CN_LSP_INIT[i];
            c.cn_lsp_old[i] = T::CN_LSP_INIT[i];
        }
        for k in 0..DTX_HIST_SIZE {
            for j in 0..LP_ORDER {
                c.lsf_hist[k][j] = T::LSF_3_MEAN[j] * (1.0 / 8000.0);
            }
            c.log_en_hist[k] = c.cn_log_en;
        }
        c
    }

    fn excitation(&self) -> usize {
        PITCH_DELAY_MAX + LP_ORDER + 1
    }
}

fn set_min_dist_lsf(lsf: &mut [f32], min_spacing: f32) {
    let mut prev = 0.0f32;
    for v in lsf.iter_mut() {
        *v = (*v).max(prev + min_spacing);
        prev = *v;
    }
}

fn lsp2polyf(lsp: &[f64], f: &mut [f64; 6], half: usize) {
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

fn lspd2lpc(lsp: &[f64; LP_ORDER], lpc: &mut [f32; LP_ORDER]) {
    let mut pa = [0f64; 6];
    let mut qa = [0f64; 6];
    lsp2polyf(lsp, &mut pa, 5);
    lsp2polyf(&lsp[1..], &mut qa, 5);
    for h in (0..5i32).rev() {
        let hu = h as usize;
        let paf = pa[hu + 1] + pa[hu];
        let qaf = qa[hu + 1] - qa[hu];
        lpc[hu] = (0.5 * (paf + qaf)) as f32;
        lpc[9 - hu] = (0.5 * (paf - qaf)) as f32;
    }
}

fn weighted_sum_f(out: &mut [f32], a: &[f32], b: &[f32], wa: f32, wb: f32) {
    for i in 0..out.len() {
        out[i] = wa * a[i] + wb * b[i];
    }
}

fn interpolate_lsf(p: &mut AmrCtx, lsf_new: &[f32; LP_ORDER]) {
    let prev3 = p.lsf_q[3];
    for i in 0..4 {
        let (wa, wb) = (0.25 * (3 - i) as f32, 0.25 * (i + 1) as f32);
        for j in 0..LP_ORDER {
            p.lsf_q[i][j] = wa * prev3[j] + wb * lsf_new[j];
        }
    }
}

fn lsf2lspd(lsp: &mut [f64; LP_ORDER], lsf: &[f32; LP_ORDER]) {
    for i in 0..LP_ORDER {
        lsp[i] = (2.0 * std::f64::consts::PI * lsf[i] as f64).cos();
    }
}

fn ec_reset(p: &mut AmrCtx) {
    p.bfh_state = 0;
    p.no_data_seed = 21845;
    for i in 0..5 {
        p.ec_gain_pbuf[i] = 1640.0 / 16384.0;
        p.ec_gain_gbuf[i] = 1.0;
    }
    p.ec_gain_past_pit = 0.0;
    p.ec_gain_prev_pit = 1.0;
    p.ec_gain_past_code = 0.0;
    p.ec_gain_prev_code = 1.0;
}

fn lsf2lsp_for_mode12k2(p: &mut AmrCtx, lsp_out: &mut [f64; LP_ORDER],
                        lsf_no_r: &[f32; LP_ORDER], quantizer_offset: usize, sign: bool, update: bool) {
    let lp = p.frame.lsf;
    let table: [&[[i16; 4]]; 5] = [&T::LSF_5_1[..], &T::LSF_5_2[..], &T::LSF_5_3[..], &T::LSF_5_4[..], &T::LSF_5_5[..]];
    let idxs = [lp[0] as usize, lp[1] as usize, (lp[2] >> 1) as usize, lp[3] as usize, lp[4] as usize];
    let mut lsf_r = [0i16; LP_ORDER];
    for i in 0..5 {
        let row = table[i][idxs[i]];
        let off = quantizer_offset + (i % 2); // second vector uses offset 2 entries?? see C memcpy stride
        let _ = off;
        // C: memcpy(&lsf_r[i<<1], &lsf_quantizer[i][quantizer_offset], 2*sizeof)
        // quantizer_offset is 0 or 2 (elements), rows are [4] -> take elements [offset], [offset+1]
        lsf_r[i * 2] = row[quantizer_offset];
        lsf_r[i * 2 + 1] = row[quantizer_offset + 1];
    }
    if sign {
        lsf_r[4] = -lsf_r[4];
        lsf_r[5] = -lsf_r[5];
    }
    if update {
        p.prev_lsf_r = lsf_r;
    }
    let mut lsf_q = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lsf_q[i] = lsf_r[i] as f32 * (LSF_R_FAC / 8000.0) + lsf_no_r[i] * (1.0 / 8000.0);
    }
    set_min_dist_lsf(&mut lsf_q, MIN_LSF_SPACING);
    if update {
        interpolate_lsf(p, &lsf_q);
    }
    lsf2lspd(lsp_out, &lsf_q);
}

fn lsf2lsp_5(p: &mut AmrCtx, bfi: bool) {
    if bfi {
        let mut lsf_q = [0f32; LP_ORDER];
        for i in 0..LP_ORDER {
            lsf_q[i] = (LSF_ALPHA_5 * p.lsf_q[3][i] * 8000.0
                + LSF_ONE_ALPHA_5 * T::LSF_5_MEAN[i]) * (1.0 / 8000.0);
        }
        for i in 0..LP_ORDER {
            let v = (lsf_q[i] * 8000.0
                - (T::LSF_5_MEAN[i] + PRED_FAC_12K2 * p.prev_lsf_r[i] as f32 * LSF_R_FAC)) / LSF_R_FAC;
            p.prev_lsf_r[i] = v.round().clamp(-32768.0, 32767.0) as i16;
        }
        set_min_dist_lsf(&mut lsf_q, MIN_LSF_SPACING);
        interpolate_lsf(p, &lsf_q);
        let mut lsp3 = [0f64; LP_ORDER];
        lsf2lspd(&mut lsp3, &lsf_q);
        p.lsp[3] = lsp3;
        p.lsp[1] = p.lsp[3];
        for i in 0..LP_ORDER {
            p.lsp[0][i] = 0.5 * p.prev_lsp_sub4[i] + 0.5 * p.lsp[1][i];
            p.lsp[2][i] = 0.5 * p.lsp[1][i] + 0.5 * p.lsp[3][i];
        }
        return;
    }
    let mut lsf_no_r = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lsf_no_r[i] = p.prev_lsf_r[i] as f32 * LSF_R_FAC * PRED_FAC_12K2 + T::LSF_5_MEAN[i];
    }
    let sign = (p.frame.lsf[2] & 1) != 0;
    let mut lsp1 = [0f64; LP_ORDER];
    let mut lsp3 = [0f64; LP_ORDER];
    lsf2lsp_for_mode12k2(p, &mut lsp1, &lsf_no_r, 0, sign, false);
    lsf2lsp_for_mode12k2(p, &mut lsp3, &lsf_no_r, 2, sign, true);
    p.lsp[1] = lsp1;
    p.lsp[3] = lsp3;
    for i in 0..LP_ORDER {
        p.lsp[0][i] = 0.5 * p.prev_lsp_sub4[i] + 0.5 * p.lsp[1][i];
        p.lsp[2][i] = 0.5 * p.lsp[1][i] + 0.5 * p.lsp[3][i];
    }
}

fn lsf2lsp_3(p: &mut AmrCtx, bfi: bool) {
    if bfi {
        let mut lsf_q = [0f32; LP_ORDER];
        for i in 0..LP_ORDER {
            lsf_q[i] = (LSF_ALPHA * p.lsf_q[3][i] * 8000.0
                + LSF_ONE_ALPHA * T::LSF_3_MEAN[i]) * (1.0 / 8000.0);
        }
        for i in 0..LP_ORDER {
            let v = (lsf_q[i] * 8000.0
                - (T::LSF_3_MEAN[i] + T::PRED_FAC[i] * p.prev_lsf_r[i] as f32 * LSF_R_FAC)) / LSF_R_FAC;
            p.prev_lsf_r[i] = v.round().clamp(-32768.0, 32767.0) as i16;
        }
        set_min_dist_lsf(&mut lsf_q, MIN_LSF_SPACING);
        interpolate_lsf(p, &lsf_q);
        let mut lsp3 = [0f64; LP_ORDER];
        lsf2lspd(&mut lsp3, &lsf_q);
        p.lsp[3] = lsp3;
        for i in 1..=3usize {
            for j in 0..LP_ORDER {
                p.lsp[i - 1][j] = p.prev_lsp_sub4[j] + (p.lsp[3][j] - p.prev_lsp_sub4[j]) * 0.25 * i as f64;
            }
        }
        return;
    }
    let lp = p.frame.lsf;
    let mode = p.cur_frame_mode;
    let mut lsf_r = [0i16; LP_ORDER];
    let t1: &[[i16; 3]] = if mode == MODE_7K95 { &T::LSF_3_1_MODE_7K95[..] } else { &T::LSF_3_1[..] };
    lsf_r[0..3].copy_from_slice(&t1[lp[0] as usize]);
    let t2idx = (lp[1] as usize) << (if mode <= MODE_5K15 { 1 } else { 0 });
    lsf_r[3..6].copy_from_slice(&T::LSF_3_2[t2idx]);
    let t3: &[[i16; 4]] = if mode <= MODE_5K15 { &T::LSF_3_3_MODE_5K15[..] } else { &T::LSF_3_3[..] };
    lsf_r[6..10].copy_from_slice(&t3[lp[2] as usize]);

    let mut lsf_q = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lsf_q[i] = (lsf_r[i] as f32 + p.prev_lsf_r[i] as f32 * T::PRED_FAC[i]) * (LSF_R_FAC / 8000.0)
            + T::LSF_3_MEAN[i] * (1.0 / 8000.0);
    }
    set_min_dist_lsf(&mut lsf_q, MIN_LSF_SPACING);
    interpolate_lsf(p, &lsf_q);
    p.prev_lsf_r = lsf_r;
    let mut lsp3 = [0f64; LP_ORDER];
    lsf2lspd(&mut lsp3, &lsf_q);
    p.lsp[3] = lsp3;
    for i in 1..=3usize {
        for j in 0..LP_ORDER {
            p.lsp[i - 1][j] = p.prev_lsp_sub4[j] + (p.lsp[3][j] - p.prev_lsp_sub4[j]) * 0.25 * i as f64;
        }
    }
}

fn decode_pitch_lag_1_6(pitch_index: i32, prev_lag_int: i32, subframe: i32) -> (i32, i32) {
    if subframe == 0 || subframe == 2 {
        if pitch_index < 463 {
            let lag_int = ((pitch_index + 107) * 10923) >> 16;
            let lag_frac = pitch_index - lag_int * 6 + 105;
            (lag_int, lag_frac)
        } else {
            (pitch_index - 368, 0)
        }
    } else {
        let mut lag_int = (((pitch_index + 5) * 10923) >> 16) - 1;
        let lag_frac = pitch_index - lag_int * 6 - 3;
        lag_int += (prev_lag_int - 5).clamp(PITCH_LAG_MIN_12K2, 143 - 9);
        (lag_int, lag_frac)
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

fn decode_pitch_vector(p: &mut AmrCtx, sub: &AmrSubframe, subframe: usize, bfi: bool) {
    let mode = p.cur_frame_mode;
    let (mut pitch_lag_int, mut pitch_lag_frac);
    if bfi {
        if mode != MODE_12K2 {
            pitch_lag_int = ((p.pitch_lag_int as i32) + 1).min(143);
        } else {
            pitch_lag_int = p.pitch_lag_int as i32;
        }
        pitch_lag_frac = 0;
    } else if mode == MODE_12K2 {
        let (li, lf) = decode_pitch_lag_1_6(sub.p_lag as i32, p.pitch_lag_int as i32, subframe as i32);
        pitch_lag_int = li;
        pitch_lag_frac = lf;
    } else {
        let (li, lf) = decode_pitch_lag_std(sub.p_lag as i32, p.pitch_lag_int as i32, subframe as i32,
                                            mode != MODE_4K75 && mode != MODE_5K15,
                                            if mode <= MODE_6K7 { 4 } else if mode == MODE_7K95 { 5 } else { 6 });
        pitch_lag_int = li;
        pitch_lag_frac = lf * 2;
    }
    p.pitch_lag_int = pitch_lag_int as u8;
    if pitch_lag_frac > 0 {
        pitch_lag_int += 1;
    }
    let exc_off = p.excitation();
    // In-place interpolation (C aliasing: out region overlaps in region):
    // ff_acelp_interpolatef(excitation, excitation + 1 - lag, ...)
    let base = (exc_off as i32 + 1 - pitch_lag_int) as usize;
    let frac_pos = pitch_lag_frac + 6 - 6 * (if pitch_lag_frac > 0 { 1 } else { 0 });
    for n in 0..AMR_SUBFRAME_SIZE {
        let mut idx = 0i32;
        let mut v = 0.0f32;
        let mut i = 0i32;
        while i < LP_ORDER as i32 {
            v += p.excitation_buf[base + n + i as usize] * B60_SINC[(idx + frac_pos) as usize];
            idx += 6;
            i += 1;
            v += p.excitation_buf[(base as i32 + n as i32 - i) as usize] * B60_SINC[(idx - frac_pos) as usize];
        }
        p.excitation_buf[exc_off + n] = v;
    }
    p.pitch_vector.copy_from_slice(&p.excitation_buf[exc_off..exc_off + AMR_SUBFRAME_SIZE]);
}

fn decode_pitch_lag_std(pitch_index_in: i32, prev_lag_int: i32, subframe: i32,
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

#[derive(Clone, Default)]
struct AmrFixed {
    x: [i32; 10],
    y: [f32; 10],
    n: usize,
    pitch_fac: f32,
    pitch_lag: i32,
}

fn decode_10bit_pulse(code: i32, pulse_position: &mut [i32; 8], i1: usize, i2: usize, i3: usize) {
    let positions = T::BASE_FIVE_TABLE[(code >> 3) as usize & 0x7F];
    pulse_position[i1] = (positions[2] as i32) * 2 + (code & 1);
    pulse_position[i2] = (positions[1] as i32) * 2 + ((code >> 1) & 1);
    pulse_position[i3] = (positions[0] as i32) * 2 + ((code >> 2) & 1);
}

fn decode_8_pulses_31bits(fixed_index: &[u16; 10], fs: &mut AmrFixed) {
    let mut pulse_position = [0i32; 8];
    decode_10bit_pulse(fixed_index[4] as i32, &mut pulse_position, 0, 4, 1);
    decode_10bit_pulse(fixed_index[5] as i32, &mut pulse_position, 2, 6, 5);
    let mut temp = (((fixed_index[6] as i32) >> 2) * 25 + 12) >> 5;
    pulse_position[3] = temp % 5;
    pulse_position[7] = temp / 5;
    if pulse_position[7] & 1 != 0 {
        pulse_position[3] = 4 - pulse_position[3];
    }
    temp = temp; // silence
    pulse_position[3] = (pulse_position[3] << 1) + ((fixed_index[6] as i32) & 1);
    pulse_position[7] = (pulse_position[7] << 1) + (((fixed_index[6] as i32) >> 1) & 1);
    fs.n = 8;
    for i in 0..4 {
        let pos1 = (pulse_position[i] << 2) + i as i32;
        let pos2 = (pulse_position[i + 4] << 2) + i as i32;
        let sign = if fixed_index[i] != 0 { -1.0 } else { 1.0 };
        fs.x[i] = pos1;
        fs.x[i + 4] = pos2;
        fs.y[i] = sign;
        fs.y[i + 4] = if pos2 < pos1 { -sign } else { sign };
    }
}

fn decode_fixed_sparse(pulses: &[u16; 10], mode: i32, subframe: usize) -> AmrFixed {
    let mut fs = AmrFixed::default();
    if mode == MODE_12K2 {
        // ff_decode_10_pulses_35bits(pulses, fs, gray_decode, 5, 3)
        let mask = (1 << 3) - 1;
        fs.n = 10;
        for i in 0..5 {
            let pos1 = T::GRAY_DECODE[(pulses[2 * i + 1] as usize) & mask] as i32 + i as i32;
            let pos2 = T::GRAY_DECODE[(pulses[2 * i] as usize) & mask] as i32 + i as i32;
            let sign = if pulses[2 * i + 1] & (1 << 3) != 0 { -1.0 } else { 1.0 };
            fs.x[2 * i + 1] = pos1;
            fs.x[2 * i] = pos2;
            fs.y[2 * i + 1] = sign;
            fs.y[2 * i] = if pos2 < pos1 { -sign } else { sign };
        }
    } else if mode == MODE_10K2 {
        decode_8_pulses_31bits(pulses, &mut fs);
    } else {
        let fixed_index = pulses[0] as i32;
        if mode <= MODE_5K15 {
            let pulse_subset = (((fixed_index >> 3) & 8) as usize) + (subframe << 1);
            fs.x[0] = (fixed_index & 7) * 5 + T::TRACK_POSITION[pulse_subset] as i32;
            fs.x[1] = ((fixed_index >> 3) & 7) * 5 + T::TRACK_POSITION[pulse_subset + 1] as i32;
            fs.n = 2;
        } else if mode == MODE_5K9 {
            let pulse_subset = ((fixed_index & 1) << 1) + 1;
            fs.x[0] = ((fixed_index >> 1) & 7) * 5 + pulse_subset;
            let ps2 = (fixed_index >> 4) & 3;
            fs.x[1] = ((fixed_index >> 6) & 7) * 5 + ps2 + if ps2 == 3 { 1 } else { 0 };
            fs.n = if fs.x[0] == fs.x[1] { 1 } else { 2 };
        } else if mode == MODE_6K7 {
            fs.x[0] = (fixed_index & 7) * 5;
            let ps = (fixed_index >> 2) & 2;
            fs.x[1] = ((fixed_index >> 4) & 7) * 5 + ps + 1;
            let ps2 = (fixed_index >> 6) & 2;
            fs.x[2] = ((fixed_index >> 8) & 7) * 5 + ps2 + 2;
            fs.n = 3;
        } else {
            fs.x[0] = T::GRAY_DECODE[(fixed_index & 7) as usize] as i32;
            fs.x[1] = T::GRAY_DECODE[((fixed_index >> 3) & 7) as usize] as i32 + 1;
            fs.x[2] = T::GRAY_DECODE[((fixed_index >> 6) & 7) as usize] as i32 + 2;
            let ps = (fixed_index >> 9) & 1;
            fs.x[3] = T::GRAY_DECODE[((fixed_index >> 10) & 7) as usize] as i32 + ps + 3;
            fs.n = 4;
        }
        for i in 0..fs.n {
            fs.y[i] = if (pulses[1] >> i) & 1 != 0 { 1.0 } else { -1.0 };
        }
    }
    fs
}

fn pitch_sharpening(p: &mut AmrCtx, subframe: usize, mode: i32, fs: &mut AmrFixed) {
    if mode == MODE_12K2 {
        p.beta = p.pitch_gain[4].min(1.0);
    }
    fs.pitch_lag = p.pitch_lag_int as i32;
    fs.pitch_fac = p.beta;
    if mode != MODE_4K75 || (subframe & 1) != 0 {
        p.beta = p.pitch_gain[4].clamp(0.0, SHARP_MAX);
    }
}

fn fixed_gain_smooth(p: &mut AmrCtx, lsf: &[f32; LP_ORDER], lsf_avg: &[f32; LP_ORDER], mode: i32) -> f32 {
    let mut diff = 0.0f32;
    for i in 0..LP_ORDER {
        diff += (lsf_avg[i] - lsf[i]).abs() / lsf_avg[i];
    }
    p.diff_count = p.diff_count.wrapping_add(1);
    if diff <= 0.65 {
        p.diff_count = 0;
    }
    if p.diff_count > 10 {
        p.hang_count = 0;
        p.diff_count -= 1;
    }
    if p.hang_count < 40 {
        p.hang_count += 1;
    } else if mode < MODE_7K4 || mode == MODE_10K2 {
        let sf = (4.0 * diff - 1.6).clamp(0.0, 1.0);
        let mean = (p.fixed_gain[0] + p.fixed_gain[1] + p.fixed_gain[2] + p.fixed_gain[3] + p.fixed_gain[4]) * 0.2;
        return sf * p.fixed_gain[4] + (1.0 - sf) * mean;
    }
    p.fixed_gain[4]
}

fn decode_gains(p: &mut AmrCtx, sub: &AmrSubframe, mode: i32, subframe: usize) -> f32 {
    if mode == MODE_12K2 || mode == MODE_7K95 {
        p.pitch_gain[4] = T::QUA_GAIN_PIT[sub.p_gain as usize] as f32 * (1.0 / 16384.0);
        return T::QUA_GAIN_CODE[sub.fixed_gain as usize] as f32 * (1.0 / 2048.0);
    }
    let gains: [u16; 2] = if mode >= MODE_6K7 {
        T::GAINS_HIGH[sub.p_gain as usize & 0x7F]
    } else if mode >= MODE_5K15 {
        T::GAINS_LOW[sub.p_gain as usize & 0x3F]
    } else {
        let idx0 = p.frame.subframe[subframe & 2].p_gain as usize;
        T::GAINS_MODE_4K75[(idx0 << 1) + (subframe & 1)]
    };
    p.pitch_gain[4] = gains[0] as f32 * (1.0 / 16384.0);
    gains[1] as f32 * (1.0 / 4096.0)
}

fn ec_gain_median(buf: &[f32; 5]) -> f32 {
    let mut tmp = *buf;
    for i in 1..5 {
        let v = tmp[i];
        let mut j = i as i32 - 1;
        while j >= 0 && tmp[j as usize] > v {
            tmp[j as usize + 1] = tmp[j as usize];
            j -= 1;
        }
        tmp[(j + 1) as usize] = v;
    }
    tmp[2]
}

fn ec_gain_pitch(p: &mut AmrCtx, state: i32) {
    const PDOWN: [f32; 7] = [
        32767.0 / 32768.0, 32112.0 / 32768.0, 32112.0 / 32768.0,
        26214.0 / 32768.0, 9830.0 / 32768.0, 6553.0 / 32768.0, 6553.0 / 32768.0,
    ];
    let mut gain = ec_gain_median(&p.ec_gain_pbuf);
    if gain > p.ec_gain_past_pit {
        gain = p.ec_gain_past_pit;
    }
    p.pitch_gain[4] = gain * PDOWN[state as usize];
}

fn ec_gain_pitch_update(p: &mut AmrCtx, bfi: bool) {
    if !bfi {
        if p.prev_bf != 0 && p.pitch_gain[4] > p.ec_gain_prev_pit {
            p.pitch_gain[4] = p.ec_gain_prev_pit;
        }
        p.ec_gain_prev_pit = p.pitch_gain[4];
    }
    p.ec_gain_past_pit = p.pitch_gain[4].min(1.0);
    p.ec_gain_pbuf.copy_within(1..5, 0);
    p.ec_gain_pbuf[4] = p.ec_gain_past_pit;
}

fn ec_gain_code_predictor_update(p: &mut AmrCtx) {
    let avg: f32 = p.prediction_error.iter().sum::<f32>() * 0.25;
    let avg = avg.max(MIN_ENERGY);
    p.prediction_error.copy_within(1..4, 0);
    p.prediction_error[3] = avg;
}

fn ec_gain_code(p: &mut AmrCtx, state: i32) {
    const CDOWN: [f32; 7] = [
        32767.0 / 32768.0, 32112.0 / 32768.0, 32112.0 / 32768.0,
        32112.0 / 32768.0, 32112.0 / 32768.0, 32112.0 / 32768.0, 22937.0 / 32768.0,
    ];
    let mut gain = ec_gain_median(&p.ec_gain_gbuf);
    if gain > p.ec_gain_past_code {
        gain = p.ec_gain_past_code;
    }
    p.fixed_gain[4] = gain * CDOWN[state as usize];
}

fn ec_gain_code_update(p: &mut AmrCtx, bfi: bool) {
    if !bfi {
        if p.prev_bf != 0 && p.fixed_gain[4] > p.ec_gain_prev_code {
            p.fixed_gain[4] = p.ec_gain_prev_code;
        }
        p.ec_gain_prev_code = p.fixed_gain[4];
    }
    p.ec_gain_past_code = p.fixed_gain[4];
    p.ec_gain_gbuf.copy_within(1..5, 0);
    p.ec_gain_gbuf[4] = p.fixed_gain[4];
}

const PAST_RQ_INIT: [[i16; LP_ORDER]; 8] = [
    [-258, -318, -439, -634, -656, -773, -711, -502, -268, -193],
    [-2, 125, 122, -39, -9, 105, 129, 283, 372, 575],
    [-277, -324, -197, -487, -445, -362, -292, -27, 177, 543],
    [342, 517, 516, 130, 27, -104, -120, -140, -74, -56],
    [-564, -943, -1520, -965, -814, -526, -322, -2, 159, 657],
    [-312, -284, -386, -597, -493, -526, -418, -229, 105, 449],
    [-557, -870, -1075, -919, -950, -752, -709, -316, 62, 486],
    [-314, -191, -203, -330, -160, -103, -51, 131, 338, 515],
];
const LSF_HIST_MEAN_SCALE: [f32; LP_ORDER] = [
    0.610352, 0.610352, 0.610352, 0.610352, 0.610352, 0.549316, 0.5, 0.25, 0.0, 0.0,
];
const DTX_LOG_EN_ADJUST: [f32; 9] = [
    -0.499512, -0.428711, -0.357422, -0.286133, -0.214844, -0.143555, -0.072266, 0.0, 0.0,
];

fn lp_synthesis_filterf(buf: &mut [f32], start: usize, coeffs: &[f32], input: &[f32]) {
    // Unrolled form from celp_filters.c (assumes even filter_length >= 4).
    let flen = coeffs.len();
    let length = input.len();
    let mut a = coeffs[0];
    let mut b = coeffs[1];
    let mut c = coeffs[2];
    b -= coeffs[0] * coeffs[0];
    c -= coeffs[1] * coeffs[0];
    c -= coeffs[0] * b;
    let mut old0 = buf[start - 4];
    let mut old1 = buf[start - 3];
    let mut old2 = buf[start - 2];
    let mut old3 = buf[start - 1];
    let mut n = 0usize;
    while n + 4 <= length {
        let mut out0 = input[n];
        let mut out1 = input[n + 1];
        let mut out2 = input[n + 2];
        let mut out3 = input[n + 3];
        out0 -= coeffs[2] * old1;
        out1 -= coeffs[2] * old2;
        out2 -= coeffs[2] * old3;
        out0 -= coeffs[1] * old2;
        out1 -= coeffs[1] * old3;
        out0 -= coeffs[0] * old3;
        let mut val = coeffs[3];
        out0 -= val * old0;
        out1 -= val * old1;
        out2 -= val * old2;
        out3 -= val * old3;
        let mut i = 5usize;
        while i < flen {
            old3 = buf[start + n - i];
            val = coeffs[i - 1];
            out0 -= val * old3;
            out1 -= val * old0;
            out2 -= val * old1;
            out3 -= val * old2;
            old2 = buf[start + n - i - 1];
            val = coeffs[i];
            out0 -= val * old2;
            out1 -= val * old3;
            out2 -= val * old0;
            out3 -= val * old1;
            std::mem::swap(&mut old0, &mut old2);
            old1 = old3;
            i += 2;
        }
        let (tmp0, tmp1, tmp2) = (out0, out1, out2);
        out3 -= a * tmp2;
        out2 -= a * tmp1;
        out1 -= a * tmp0;
        out3 -= b * tmp1;
        out2 -= b * tmp0;
        out3 -= c * tmp0;
        buf[start + n] = out0;
        buf[start + n + 1] = out1;
        buf[start + n + 2] = out2;
        buf[start + n + 3] = out3;
        old0 = out0;
        old1 = out1;
        old2 = out2;
        old3 = out3;
        let _ = (&mut a, &mut b, &mut c);
        n += 4;
    }
    while n < length {
        let mut s = input[n];
        for i in 1..=flen {
            s -= coeffs[i - 1] * buf[start + n - i];
        }
        buf[start + n] = s;
        n += 1;
    }
}

fn lp_zero_synthesis_filterf(out: &mut [f32], coeffs: &[f32], input_hist: &[f32], hist: usize) {
    for n in 0..out.len() {
        let mut s = input_hist[hist + n];
        for i in 1..=coeffs.len() {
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

fn set_fixed_vector(out: &mut [f32], f: &AmrFixed, scale: f32) {
    for i in 0..f.n {
        let mut x = f.x[i];
        let mut y = f.y[i] * scale;
        if f.pitch_lag > 0 {
            while x >= 0 && (x as usize) < out.len() {
                out[x as usize] += y;
                y *= f.pitch_fac;
                x += f.pitch_lag;
            }
        }
    }
}

fn clear_fixed_vector(out: &mut [f32], f: &AmrFixed) {
    for i in 0..f.n {
        let mut x = f.x[i];
        if f.pitch_lag > 0 {
            while x >= 0 && (x as usize) < out.len() {
                out[x as usize] = 0.0;
                x += f.pitch_lag;
            }
        }
    }
}

fn circ_addf(out: &mut [f32], inp: &[f32], lagged: &[f32], lag: usize, fac: f32, n: usize) {
    for k in 0..lag.min(n) {
        out[k] = inp[k] + fac * lagged[n + k - lag];
    }
    for k in lag.min(n)..n {
        out[k] = inp[k] + fac * lagged[k - lag];
    }
}

fn apply_ir_filter(fixed_sparse: &AmrFixed, filter: &[f32]) -> [f32; AMR_SUBFRAME_SIZE] {
    let lag = fixed_sparse.pitch_lag.max(0) as usize;
    let fac = fixed_sparse.pitch_fac;
    let n = AMR_SUBFRAME_SIZE;
    let mut filter1 = vec![0f32; n];
    let mut filter2 = vec![0f32; n];
    if lag < n {
        circ_addf(&mut filter1, filter, filter, lag, fac, n);
        if lag < (n >> 1) {
            circ_addf(&mut filter2, filter, &filter1.clone(), lag, fac, n);
        } else {
            filter2 = filter1.clone();
        }
    }
    let mut out = [0f32; AMR_SUBFRAME_SIZE];
    for i in 0..fixed_sparse.n {
        let x = fixed_sparse.x[i];
        let y = fixed_sparse.y[i];
        if x < 0 || x as usize >= n {
            continue;
        }
        let filterp: &[f32] = if (x as usize) >= n - lag {
            filter
        } else if (x as usize) >= n - (lag << 1) {
            &filter1
        } else {
            &filter2
        };
        let mut tmp = [0f32; AMR_SUBFRAME_SIZE];
        circ_addf(&mut tmp, &out, filterp, x as usize, y, n);
        out = tmp;
    }
    out
}

fn anti_sparseness(p: &mut AmrCtx, fixed_sparse: &AmrFixed, fixed_vector: &mut [f32; AMR_SUBFRAME_SIZE],
                    fixed_gain: f32, spare: &mut [f32; AMR_SUBFRAME_SIZE]) -> bool {
    let mut ir_nr = if p.pitch_gain[4] < 0.6 {
        0
    } else if p.pitch_gain[4] < 0.9 {
        1
    } else {
        2
    };
    if fixed_gain > 2.0 * p.prev_sparse_fixed_gain {
        p.ir_filter_onset = 2;
    } else if p.ir_filter_onset > 0 {
        p.ir_filter_onset -= 1;
    }
    if p.ir_filter_onset == 0 {
        let mut count = 0;
        for i in 0..5 {
            if p.pitch_gain[i] < 0.6 {
                count += 1;
            }
        }
        if count > 2 {
            ir_nr = 0;
        }
        if ir_nr > p.prev_ir_filter_nr + 1 {
            ir_nr -= 1;
        }
    } else if ir_nr < 2 {
        ir_nr += 1;
    }
    if fixed_gain < 5.0 {
        ir_nr = 2;
    }
    let mut filtered = false;
    if p.cur_frame_mode != MODE_7K4 && p.cur_frame_mode < MODE_10K2 && ir_nr < 2 {
        let filt: &[f32] = if p.cur_frame_mode == MODE_7K95 {
            if ir_nr == 0 { T::IR_FILTER_STRONG_MODE_7K95 } else { T::IR_FILTER_MEDIUM }
        } else if ir_nr == 0 {
            T::IR_FILTER_STRONG
        } else {
            T::IR_FILTER_MEDIUM
        };
        let r = apply_ir_filter(fixed_sparse, filt);
        spare.copy_from_slice(&r);
        filtered = true;
    }
    p.prev_ir_filter_nr = ir_nr as u8;
    p.prev_sparse_fixed_gain = fixed_gain;
    filtered
}

fn synthesis(p: &mut AmrCtx, lpc: &[f32; LP_ORDER], fixed_gain: f32,
             fixed_vector: &[f32], samples: &mut [f32], samples_start: usize, overflow: bool) -> bool {
    if overflow {
        for v in p.pitch_vector.iter_mut() {
            *v *= 0.25;
        }
    }
    let mut exc = [0f32; AMR_SUBFRAME_SIZE];
    weighted_sum_f(&mut exc, &p.pitch_vector, fixed_vector, p.pitch_gain[4], fixed_gain);
    if p.pitch_gain[4] > 0.5 && !overflow {
        let energy: f32 = exc.iter().map(|x| x * x).sum();
        let pitch_factor = p.pitch_gain[4]
            * if p.cur_frame_mode == MODE_12K2 {
                0.25 * p.pitch_gain[4].min(1.0)
            } else {
                0.5 * p.pitch_gain[4].min(SHARP_MAX)
            };
        for i in 0..AMR_SUBFRAME_SIZE {
            exc[i] += pitch_factor * p.pitch_vector[i];
        }
        let ss: f32 = exc.iter().map(|x| x * x).sum();
        if ss != 0.0 {
            let s = (energy / ss).sqrt();
            for v in exc.iter_mut() {
                *v *= s;
            }
        }
    }
    lp_synthesis_filterf(samples, samples_start, lpc, &exc);
    samples[samples_start..samples_start + AMR_SUBFRAME_SIZE].iter().any(|&x| x.abs() > AMR_SAMPLE_BOUND)
}

fn tilt_factor(p: &AmrCtx, lpc_n: &[f32; LP_ORDER], lpc_d: &[f32; LP_ORDER]) -> f32 {
    let mut hf = [0f32; LP_ORDER + 22];
    hf[LP_ORDER] = 1.0;
    hf[LP_ORDER + 1..LP_ORDER + 1 + LP_ORDER].copy_from_slice(lpc_n);
    let hf_in: Vec<f32> = hf[LP_ORDER..LP_ORDER + 22].to_vec();
    lp_synthesis_filterf(&mut hf, LP_ORDER, lpc_d, &hf_in);
    let rh0: f32 = hf[LP_ORDER..LP_ORDER + 22].iter().map(|x| x * x).sum();
    let rh1: f32 = hf[LP_ORDER..LP_ORDER + 21].iter().zip(hf[LP_ORDER + 1..LP_ORDER + 22].iter()).map(|(a, b)| a * b).sum();
    let _ = p;
    if rh1 >= 0.0 {
        rh1 / rh0 * 0.8
    } else {
        0.0
    }
}

fn postfilter_pf(p: &mut AmrCtx, lpc: &[f32; LP_ORDER], samples_in: &[f32; AMR_SUBFRAME_SIZE], buf_out: &mut [f32]) {
    let speech_gain: f32 = samples_in.iter().map(|x| x * x).sum();
    let (gamma_n, gamma_d): (&[f32; 10], &[f32; 10]) = if p.cur_frame_mode == MODE_12K2 || p.cur_frame_mode == MODE_10K2 {
        (&POW_0_7, &POW_0_75)
    } else {
        (&POW_0_55, &POW_0_7)
    };
    let mut lpc_n = [0f32; LP_ORDER];
    let mut lpc_d = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lpc_n[i] = lpc[i] * gamma_n[i];
        lpc_d[i] = lpc[i] * gamma_d[i];
    }
    let mut pole_out = [0f32; AMR_SUBFRAME_SIZE + LP_ORDER];
    pole_out[..LP_ORDER].copy_from_slice(&p.postfilter_mem);
    lp_synthesis_filterf(&mut pole_out, LP_ORDER, &lpc_d, samples_in);
    p.postfilter_mem.copy_from_slice(&pole_out[AMR_SUBFRAME_SIZE..AMR_SUBFRAME_SIZE + LP_ORDER]);
    lp_zero_synthesis_filterf(buf_out, &lpc_n, &pole_out, LP_ORDER);
    let tf = tilt_factor(p, &lpc_n, &lpc_d);
    tilt_compensation(&mut p.tilt_mem, tf, &mut buf_out[..AMR_SUBFRAME_SIZE].to_vec());
    let inp: Vec<f32> = buf_out[..AMR_SUBFRAME_SIZE].to_vec();
    adaptive_gain_control(buf_out, &inp, speech_gain, 0.9, &mut p.postfilter_agc);
}

fn pseudonoise(shift_reg: &mut u32, no_bits: i32) -> i32 {
    let mut noise_bits = 0i32;
    for _ in 0..no_bits {
        let sn = (*shift_reg & 1) ^ ((*shift_reg >> 28) & 1);
        noise_bits = (noise_bits << 1) | (*shift_reg & 1) as i32;
        *shift_reg >>= 1;
        if sn != 0 {
            *shift_reg |= 0x4000_0000;
        }
    }
    noise_bits
}

fn build_cn_code(seed: &mut u32, cod: &mut [f32; AMR_SUBFRAME_SIZE]) {
    cod.fill(0.0);
    for k in 0..10i32 {
        let i = (pseudonoise(seed, 2) * 10 + k) as usize;
        cod[i] = if pseudonoise(seed, 1) > 0 { 1.0 } else { -1.0 };
    }
}

fn decode_sid_frame(buf: &[u8], ind: &mut [i32; 5]) -> (i32, i32) {
    let mut gb = GetBitContext::init_get_bits(buf);
    ind[0] = gb.get_bits(3) as i32;
    ind[1] = gb.get_bits(8) as i32;
    ind[2] = gb.get_bits(9) as i32;
    ind[3] = gb.get_bits(9) as i32;
    ind[4] = gb.get_bits(6) as i32;
    let sid_type = gb.get_bits1() as i32;
    let mut mode = gb.get_bits(3) as i32;
    mode = ((mode & 4) >> 2) | (mode & 2) | ((mode & 1) << 2);
    (sid_type, mode)
}

fn decode_lsf_noise(ind: &[i32; 5], lsf_q: &mut [f32; LP_ORDER]) {
    for i in 0..3 {
        lsf_q[i] = T::LSF_3_1[ind[1] as usize & 0xFF][i] as f32 * (LSF_R_FAC / 8000.0);
    }
    for i in 0..3 {
        lsf_q[i + 3] = T::LSF_3_2[ind[2] as usize & 0x1FF][i] as f32 * (LSF_R_FAC / 8000.0);
    }
    for i in 0..4 {
        lsf_q[i + 6] = T::LSF_3_3[ind[3] as usize & 0x1FF][i] as f32 * (LSF_R_FAC / 8000.0);
    }
    for i in 0..LP_ORDER {
        lsf_q[i] += PAST_RQ_INIT[ind[0] as usize & 7][i] as f32 * (LSF_R_FAC / 8000.0);
        lsf_q[i] += T::LSF_3_MEAN[i] * (1.0 / 8000.0);
    }
    set_min_dist_lsf(lsf_q, MIN_LSF_SPACING);
}

fn dtx_activity_update(p: &mut AmrCtx, synth: &[f32]) {
    p.lsf_hist_ptr = (p.lsf_hist_ptr + 1) % DTX_HIST_SIZE;
    p.lsf_hist[p.lsf_hist_ptr] = p.lsf_q[3];
    p.log_en_hist_ptr = (p.log_en_hist_ptr + 1) % DTX_HIST_SIZE;
    let energy: f32 = synth.iter().map(|x| x * x).sum();
    p.log_en_hist[p.log_en_hist_ptr] = 0.5 * (energy.max(1.0) / AMR_BLOCK_SIZE as f32).log2();
}

fn lpc2refl(lpc: &[f32; LP_ORDER], refl: &mut [f32; LP_ORDER]) {
    let mut a = [0f32; LP_ORDER + 1];
    let mut b = [0f32; LP_ORDER + 1];
    for i in 1..=LP_ORDER {
        a[i] = lpc[i - 1];
    }
    for m in (1..=LP_ORDER).rev() {
        let k = a[m];
        refl[m - 1] = k;
        for i in 1..m {
            b[i] = (a[i] - k * a[m - i]) / (1.0 - k * k);
        }
        for i in 1..m {
            a[i] = b[i];
        }
    }
}

fn pred_gain_log(lpc: &[f32; LP_ORDER]) -> f32 {
    let mut refl = [0f32; LP_ORDER];
    lpc2refl(lpc, &mut refl);
    let mut pred_err = 1.0f32;
    for i in 0..LP_ORDER {
        pred_err *= 1.0 - refl[i] * refl[i];
    }
    -0.5 * pred_err.max(1e-6).log2()
}

fn dtx_handler(p: &mut AmrCtx, frame_type: i32) -> i32 {
    let mut new_state;
    if frame_type == RX_SID_FIRST || frame_type == RX_SID_UPDATE || frame_type == RX_SID_BAD
        || ((p.dtx_state == DTX || p.dtx_state == DTX_MUTE)
            && (frame_type == RX_NO_DATA || frame_type == RX_SPEECH_BAD || frame_type == RX_ONSET)) {
        new_state = DTX;
        if p.dtx_state == DTX_MUTE
            && (frame_type == RX_SID_BAD || frame_type == RX_SID_FIRST
                || frame_type == RX_ONSET || frame_type == RX_NO_DATA) {
            new_state = DTX_MUTE;
        }
        p.since_last_sid = (p.since_last_sid + 1).min(32767);
        if frame_type != RX_SID_UPDATE && p.since_last_sid > 50 {
            new_state = DTX_MUTE;
        }
    } else {
        new_state = DTX_SPEECH;
        p.since_last_sid = 0;
    }
    if p.data_updated == 0 && frame_type == RX_SID_UPDATE {
        p.dec_ana_elapsed = 0;
    }
    p.dec_ana_elapsed = (p.dec_ana_elapsed + 1).min(32767);
    p.hangover_added = 0;
    let mut enc_state = if frame_type == RX_SID_FIRST || frame_type == RX_SID_UPDATE
        || frame_type == RX_SID_BAD || frame_type == RX_ONSET || frame_type == RX_NO_DATA {
        DTX
    } else {
        DTX_SPEECH
    };
    if frame_type == RX_NO_DATA && new_state == DTX_SPEECH {
        enc_state = DTX_SPEECH;
    }
    if enc_state == DTX_SPEECH {
        p.hangover_count = 7;
    } else if p.dec_ana_elapsed > 30 {
        p.hangover_added = 1;
        p.dec_ana_elapsed = 0;
        p.hangover_count = 0;
    } else if p.hangover_count == 0 {
        p.dec_ana_elapsed = 0;
    } else {
        p.hangover_count -= 1;
    }
    if new_state != DTX_SPEECH {
        p.sid_frame = 0;
        p.valid_data = 0;
        if frame_type == RX_SID_FIRST {
            p.sid_frame = 1;
        } else if frame_type == RX_SID_UPDATE {
            p.sid_frame = 1;
            p.valid_data = 1;
        } else if frame_type == RX_SID_BAD {
            p.sid_frame = 1;
            p.hangover_added = 0;
        }
    }
    new_state
}

fn cn_reuse_speech_history(p: &mut AmrCtx, mode: i32) {
    let mut ptr = (p.lsf_hist_ptr + 1) % DTX_HIST_SIZE;
    p.lsf_hist[ptr] = p.lsf_hist[p.lsf_hist_ptr];
    let mut ptr2 = (p.log_en_hist_ptr + 1) % DTX_HIST_SIZE;
    p.log_en_hist[ptr2] = p.log_en_hist[p.log_en_hist_ptr];
    let _ = ptr;
    p.log_en_adjust = DTX_LOG_EN_ADJUST[(mode as usize).min(8)];
    let mut lsf = [0f32; LP_ORDER];
    p.cn_log_en = 0.0;
    for i in 0..DTX_HIST_SIZE {
        p.cn_log_en += p.log_en_hist[i];
        for j in 0..LP_ORDER {
            lsf[j] += p.lsf_hist[i][j];
        }
    }
    p.cn_log_en /= DTX_HIST_SIZE as f32;
    for j in 0..LP_ORDER {
        lsf[j] /= DTX_HIST_SIZE as f32;
    }
    p.cn_log_en -= p.log_en_adjust;
    for j in 0..LP_ORDER {
        let mut mean = 0.0f32;
        for i in 0..DTX_HIST_SIZE {
            mean += p.lsf_hist[i][j];
        }
        mean /= DTX_HIST_SIZE as f32;
        for i in 0..DTX_HIST_SIZE {
            let mut dev = (p.lsf_hist[i][j] - mean) * LSF_HIST_MEAN_SCALE[j];
            let sign = if dev < 0.0 { -1.0 } else { 1.0 };
            dev = dev.abs();
            if dev > 655.0 / 32768.0 {
                dev = 655.0 / 32768.0 + (dev - 655.0 / 32768.0) * 0.25;
            }
            dev = dev.min(1310.0 / 32768.0);
            p.lsf_hist_mean[i][j] = dev * sign;
        }
    }
    set_min_dist_lsf(&mut lsf, MIN_LSF_SPACING);
    let mut lsp = [0f64; LP_ORDER];
    lsf2lspd(&mut lsp, &lsf);
    p.cn_lsp = lsp.iter().map(|&x| x as f32).collect::<Vec<_>>().try_into().unwrap();
}

fn cn_update_from_sid(p: &mut AmrCtx, ind: &[i32; 5]) {
    p.cn_lsp_old = p.cn_lsp;
    p.cn_log_en_old = p.cn_log_en;
    if p.valid_data != 0 {
        let mut period = p.since_last_sid;
        p.since_last_sid = 0;
        period = period.min(32);
        p.sid_period_inv = if period >= 2 { 1.0 / period as f32 } else { 0.5 };
        let mut lsf = [0f32; LP_ORDER];
        decode_lsf_noise(ind, &mut lsf);
        let mut lsp = [0f64; LP_ORDER];
        lsf2lspd(&mut lsp, &lsf);
        p.cn_lsp = lsp.iter().map(|&x| x as f32).collect::<Vec<_>>().try_into().unwrap();
        p.cn_log_en = if ind[4] != 0 { ind[4] as f32 / 4.0 - 2.5 } else { -16.0 };
        if p.data_updated == 0 || p.dtx_state == DTX_SPEECH {
            p.cn_lsp_old = p.cn_lsp;
            p.cn_log_en_old = p.cn_log_en;
        }
    }
    let mut pred_init = (p.cn_log_en - 9000.0 / 1024.0).min(0.0);
    pred_init = pred_init.max(MIN_ENERGY);
    for i in 0..4 {
        p.prediction_error[i] = pred_init;
    }
}

fn cn_synthesize(p: &mut AmrCtx, lpc_variab: &[f32; LP_ORDER], level: f32, new_state: i32, buf_out: &mut [f32; AMR_BLOCK_SIZE]) {
    let mut synth_mem = [0f32; LP_ORDER + AMR_BLOCK_SIZE];
    synth_mem[..LP_ORDER].copy_from_slice(&p.samples_in[..LP_ORDER]);
    let exc_off = p.excitation();
    for v in p.excitation_buf[..exc_off].iter_mut() {
        *v = 0.0;
    }
    p.prev_lsf_r = [0; LP_ORDER];
    p.beta = 0.0;
    p.pitch_lag_int = 40;
    ec_reset(p);
    p.prev_bf = if new_state == DTX_MUTE { 1 } else { 0 };
    p.fixed_gain = [0.0; 5];
    p.pitch_gain = [0.0; 5];
    p.diff_count = 10;
    p.hang_count = 0;
    p.prev_ir_filter_nr = 0;
    p.ir_filter_onset = 0;
    p.prev_sparse_fixed_gain = 0.0;
    let mut ex = [0f32; AMR_SUBFRAME_SIZE];
    for sub in 0..4 {
        build_cn_code(&mut p.cn_seed, &mut ex);
        for v in ex.iter_mut() {
            *v *= level;
        }
        lp_synthesis_filterf(&mut synth_mem, LP_ORDER + sub * AMR_SUBFRAME_SIZE, lpc_variab, &ex);
    }
    buf_out.copy_from_slice(&synth_mem[LP_ORDER..LP_ORDER + AMR_BLOCK_SIZE]);
    p.samples_in[..LP_ORDER].copy_from_slice(&synth_mem[AMR_BLOCK_SIZE..AMR_BLOCK_SIZE + LP_ORDER]);
}

fn cn_frame(p: &mut AmrCtx, new_state: i32, ind: &[i32; 5], mode: i32, buf_out: &mut [f32; AMR_BLOCK_SIZE]) {
    if p.hangover_added != 0 && p.sid_frame != 0 {
        cn_reuse_speech_history(p, mode);
    }
    if p.sid_frame != 0 {
        cn_update_from_sid(p, ind);
    }
    p.log_en_adjust = 0.9 * p.log_en_adjust + 0.1 * DTX_LOG_EN_ADJUST[(mode as usize).min(8)];
    let int_fac = (((1 + p.since_last_sid) as f32) * p.sid_period_inv).min(1.0);
    let log_en = int_fac * p.cn_log_en + (1.0 - int_fac) * p.cn_log_en_old;
    let mut lsp = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lsp[i] = int_fac * p.cn_lsp[i] + (1.0 - int_fac) * p.cn_lsp_old[i];
    }
    let mut lsf = [0f32; LP_ORDER];
    for i in 0..LP_ORDER {
        lsf[i] = (lsp[i] as f64).clamp(-1.0, 1.0).acos() as f32 / (2.0 * std::f32::consts::PI);
    }
    let mut variab_fac = 1.0 - (p.log_pg_mean - 0.6) * 0.3;
    variab_fac = variab_fac.clamp(0.0, 1.0);
    let mut variab_index = pseudonoise(&mut p.cn_seed, 3) as usize;
    variab_index = variab_index.min(DTX_HIST_SIZE - 1);
    let mut lsf_variab = lsf;
    for i in 0..LP_ORDER {
        lsf_variab[i] += variab_fac * p.lsf_hist_mean[variab_index][i];
    }
    set_min_dist_lsf(&mut lsf, MIN_LSF_SPACING);
    set_min_dist_lsf(&mut lsf_variab, MIN_LSF_SPACING);
    let mut lspd = [0f64; LP_ORDER];
    let mut lspd_v = [0f64; LP_ORDER];
    lsf2lspd(&mut lspd, &lsf);
    lsf2lspd(&mut lspd_v, &lsf_variab);
    p.lsf_q[3] = lsf;
    p.prev_lsp_sub4 = lspd;
    {
        let a = p.lsf_avg;
        let mut tmp = [0f32; LP_ORDER];
        weighted_sum_f(&mut tmp, &a, &lsf, 0.84, 0.16);
        p.lsf_avg = tmp;
    }
    let mut lpc = [0f32; LP_ORDER];
    let mut lpc_variab = [0f32; LP_ORDER];
    lspd2lpc(&lspd, &mut lpc);
    lspd2lpc(&lspd_v, &mut lpc_variab);
    for sub in 0..4 {
        p.lpc[sub] = lpc;
    }
    let log_pg = pred_gain_log(&lpc);
    p.log_pg_mean = 0.9 * p.log_pg_mean + 0.1 * log_pg;
    let level = ((log_en + 4.0 - log_pg + p.log_en_adjust) as f32).exp2() * (1.0 / 8.0);
    cn_synthesize(p, &lpc_variab, level, new_state, buf_out);
    if new_state == DTX_MUTE {
        let mut period = p.since_last_sid;
        if period > 32 {
            period = 32;
        }
        if period <= 0 {
            period = 8;
        }
        p.sid_period_inv = 1.0 / period as f32;
        p.since_last_sid = 0;
        p.cn_lsp_old = p.cn_lsp;
        p.cn_log_en_old = p.cn_log_en;
        p.cn_log_en -= 0.125;
    }
    if p.sid_frame != 0 && (p.valid_data != 0 || (p.valid_data == 0 && p.hangover_added != 0)) {
        p.since_last_sid = 0;
        p.data_updated = 1;
    }
    p.dtx_state = new_state;
}

fn build_bad_frame_params(p: &mut AmrCtx, mode: i32) {
    let ord = order_for_mode(mode);
    p.no_data_seed = (p.no_data_seed.wrapping_mul(31821) + 13849) & 0xFFFF;
    let mut win_idx = (p.no_data_seed & 0x7F) as usize;
    let mut oi = 0usize;
    while oi < ord.len() {
        let field_size = ord[oi] as usize;
        if field_size == 0 {
            break;
        }
        oi += 1;
        let field = ord[oi] as usize;
        oi += 1;
        let win = T::WINDOW_200_40[win_idx] as u32;
        win_idx += 1;
        let cur = p.frame.get_field(field);
        p.frame.set_field(field, cur | ((win & ((1u32 << field_size) - 1)) as u16));
        oi += field_size;
    }
}

pub struct AmrNbDecoder {
    channels: usize,
    ctxs: Vec<AmrCtx>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for AmrNbDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrNbDecoder {
    pub fn new() -> Self {
        AmrNbDecoder { channels: 0, ctxs: Vec::new(), queue: VecDeque::new(), flushed: false, opened: false }
    }

    fn decode_channel(&mut self, ch: usize, buf: &[u8]) -> Result<(), i32> {
        if buf.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let p = &mut self.ctxs[ch];
        let mode = ((buf[0] >> 3) & 0x0F) as i32;
        p.bad_frame_indicator = (buf[0] & 0x4) != 0x4;
        let channel_size = if mode == NO_DATA || (mode > MODE_DTX && mode < NO_DATA) {
            1
        } else if mode < N_MODES {
            T::FRAME_SIZES_NB[mode as usize] + 1
        } else {
            1
        };
        if channel_size > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut sid_ind = [0i32; 5];
        let mut sid_mode = 0i32;
        let rx_type;
        if mode == NO_DATA || (mode > MODE_DTX && mode < NO_DATA) {
            rx_type = RX_NO_DATA;
        } else if mode == MODE_DTX {
            let (sid_type, sm) = decode_sid_frame(&buf[1..], &mut sid_ind);
            sid_mode = sm;
            p.cur_frame_mode = sid_mode;
            if p.bad_frame_indicator {
                rx_type = RX_SID_BAD;
            } else if sid_type != 0 {
                rx_type = RX_SID_UPDATE;
            } else {
                rx_type = RX_SID_FIRST;
            }
        } else if p.bad_frame_indicator {
            rx_type = RX_SPEECH_BAD;
        } else {
            rx_type = RX_SPEECH_GOOD;
        }
        if rx_type == RX_SPEECH_GOOD || rx_type == RX_SPEECH_BAD {
            if mode >= N_MODES || buf.len() < T::FRAME_SIZES_NB[mode as usize] + 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            p.frame = AmrFrame::default();
            amr_bit_reorder(&mut p.frame.clone(), &buf[1..], order_for_mode(mode));
            let mut fr = AmrFrame::default();
            amr_bit_reorder(&mut fr, &buf[1..], order_for_mode(mode));
            p.frame = fr;
            p.cur_frame_mode = mode;
        }
        let prev_dtx_state = p.dtx_state;
        let new_state = dtx_handler(p, rx_type);
        let mut buf_out = [0f32; AMR_BLOCK_SIZE];
        if new_state != DTX_SPEECH {
            let mut synth = [0f32; AMR_BLOCK_SIZE];
            cn_frame(p, new_state, &sid_ind, p.cur_frame_mode, &mut synth);
            for subframe in 0..4 {
                p.samples_in[LP_ORDER..LP_ORDER + AMR_SUBFRAME_SIZE]
                    .copy_from_slice(&synth[subframe * AMR_SUBFRAME_SIZE..(subframe + 1) * AMR_SUBFRAME_SIZE]);
                let inp: [f32; AMR_SUBFRAME_SIZE] = p.samples_in[LP_ORDER..LP_ORDER + AMR_SUBFRAME_SIZE].try_into().unwrap();
                postfilter_pf(p, &p.lpc[subframe].clone(), &inp,
                              &mut buf_out[subframe * AMR_SUBFRAME_SIZE..(subframe + 1) * AMR_SUBFRAME_SIZE]);
            }
            let mut outv = [0f32; AMR_BLOCK_SIZE];
            apply_order2(&mut outv, &buf_out, HIGHPASS_ZEROS, HIGHPASS_POLES,
                         HIGHPASS_GAIN * AMR_SAMPLE_SCALE, &mut p.high_pass_mem);
            buf_out = outv;
            let mut frame = AVFrame::new();
            frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
            frame.nb_samples = AMR_BLOCK_SIZE as i32;
            frame.channels = 1;
            frame.sample_rate = 8000;
            let bytes: Vec<u8> = outv.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[0] = bytes.len() as i32;
            // queue handled by caller via channel planes - instead store into pending
            self.queue.push_back(frame);
            return Ok(());
        }
        let bfi = rx_type == RX_SPEECH_BAD || rx_type == RX_NO_DATA;
        if bfi {
            p.bfh_state = (p.bfh_state + 1).min(6);
        } else {
            p.bfh_state = if p.bfh_state == 6 { 5 } else { 0 };
        }
        if prev_dtx_state == DTX {
            p.bfh_state = 5;
            p.prev_bf = 0;
        } else if prev_dtx_state == DTX_MUTE {
            p.bfh_state = 5;
            p.prev_bf = 1;
        }
        if rx_type == RX_NO_DATA {
            let m = p.cur_frame_mode;
            build_bad_frame_params(p, m);
        }
        p.dtx_state = new_state;
        if p.cur_frame_mode == MODE_12K2 {
            lsf2lsp_5(p, bfi);
        } else {
            lsf2lsp_3(p, bfi);
        }
        for i in 0..4 {
            let lsp_i = p.lsp[i];
            lspd2lpc(&lsp_i, &mut p.lpc[i]);
        }
        let mut synth = [0f32; AMR_BLOCK_SIZE];
        let mut spare = [0f32; AMR_SUBFRAME_SIZE];
        for subframe in 0..4 {
            let sub = p.frame.subframe[subframe].clone();
            decode_pitch_vector(p, &sub, subframe, bfi);
            let mut fixed_sparse = decode_fixed_sparse(&sub.pulses, p.cur_frame_mode, subframe);
            let fixed_gain_factor;
            if bfi {
                let st = p.bfh_state;
                ec_gain_pitch(p, st);
                fixed_gain_factor = 0.0;
            } else {
                fixed_gain_factor = decode_gains(p, &sub, p.cur_frame_mode, subframe);
            }
            ec_gain_pitch_update(p, bfi);
            pitch_sharpening(p, subframe, p.cur_frame_mode, &mut fixed_sparse);
            if fixed_sparse.pitch_lag == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            for v in p.fixed_vector.iter_mut() {
                *v = 0.0;
            }
            set_fixed_vector(&mut p.fixed_vector, &fixed_sparse, 1.0);
            if bfi {
                let st = p.bfh_state;
                ec_gain_code(p, st);
                ec_gain_code_predictor_update(p);
            } else {
                let sp: f32 = p.fixed_vector.iter().map(|x| x * x).sum();
                p.fixed_gain[4] = set_fixed_gain(fixed_gain_factor, sp / AMR_SUBFRAME_SIZE as f32,
                                                 &mut p.prediction_error,
                                                 T::ENERGY_MEAN[p.cur_frame_mode as usize], &T::ENERGY_PRED_FAC);
            }
            ec_gain_code_update(p, bfi);
            let exc_off = p.excitation();
            for i in 0..AMR_SUBFRAME_SIZE {
                p.excitation_buf[exc_off + i] *= p.pitch_gain[4];
            }
            {
                let mut fv = [0f32; AMR_SUBFRAME_SIZE];
                set_fixed_vector(&mut fv, &fixed_sparse, p.fixed_gain[4]);
                for i in 0..AMR_SUBFRAME_SIZE {
                    p.excitation_buf[exc_off + i] += fv[i];
                }
            }
            for i in 0..AMR_SUBFRAME_SIZE {
                p.excitation_buf[exc_off + i] = p.excitation_buf[exc_off + i].trunc();
            }
            let lsf_q_sf = p.lsf_q[subframe];
            let lsf_avg_c = p.lsf_avg;
            let mode_c = p.cur_frame_mode;
            let synth_fixed_gain = fixed_gain_smooth(p, &lsf_q_sf, &lsf_avg_c, mode_c);
            let use_spare = anti_sparseness(p, &fixed_sparse, &mut p.fixed_vector.clone(),
                                            synth_fixed_gain, &mut spare);
            let fixed_vec: Vec<f32> = if use_spare {
                spare.to_vec()
            } else {
                p.fixed_vector.to_vec()
            };
            let ov = {
                let mut tmp = p.samples_in;
                let r = synthesis(p, &p.lpc[subframe].clone(), synth_fixed_gain, &fixed_vec, &mut tmp, LP_ORDER, false);
                p.samples_in = tmp;
                r
            };
            if ov {
                let mut sbuf = [0f32; LP_ORDER + AMR_SUBFRAME_SIZE];
                sbuf[LP_ORDER..].copy_from_slice(&p.samples_in[LP_ORDER..LP_ORDER + AMR_SUBFRAME_SIZE]);
                synthesis(p, &p.lpc[subframe].clone(), synth_fixed_gain, &fixed_vec,
                          &mut sbuf, LP_ORDER, true);
                p.samples_in[LP_ORDER..LP_ORDER + AMR_SUBFRAME_SIZE].copy_from_slice(&sbuf[LP_ORDER..]);
            }
            synth[subframe * AMR_SUBFRAME_SIZE..(subframe + 1) * AMR_SUBFRAME_SIZE]
                .copy_from_slice(&p.samples_in[LP_ORDER..LP_ORDER + AMR_SUBFRAME_SIZE]);
            let inp: [f32; AMR_SUBFRAME_SIZE] = p.samples_in[LP_ORDER..LP_ORDER + AMR_SUBFRAME_SIZE].try_into().unwrap();
            postfilter_pf(p, &p.lpc[subframe].clone(), &inp,
                          &mut buf_out[subframe * AMR_SUBFRAME_SIZE..(subframe + 1) * AMR_SUBFRAME_SIZE]);
            clear_fixed_vector(&mut p.fixed_vector, &fixed_sparse);
            update_state(p);
        }
        // highpass over whole frame (single application)
        {
            let inp2 = buf_out;
            let mut outv = [0f32; AMR_BLOCK_SIZE];
            apply_order2(&mut outv, &inp2, HIGHPASS_ZEROS, HIGHPASS_POLES,
                         HIGHPASS_GAIN * AMR_SAMPLE_SCALE, &mut p.high_pass_mem);
            buf_out = outv;
        }
        p.prev_bf = if bfi { 1 } else { 0 };
        dtx_activity_update(p, &synth);
        {
            let a = p.lsf_avg;
            let b = p.lsf_q[3];
            let mut tmp = [0f32; LP_ORDER];
            weighted_sum_f(&mut tmp, &a, &b, 0.84, 0.16);
            p.lsf_avg = tmp;
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
        frame.nb_samples = AMR_BLOCK_SIZE as i32;
        frame.channels = 1;
        frame.sample_rate = 8000;
        let bytes: Vec<u8> = buf_out.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

fn set_fixed_gain(gain_factor: f32, fixed_mean_energy: f32, prediction_error: &mut [f32; 4],
                  energy_mean: f32, pred: &[f32; 4]) -> f32 {
    let dot: f32 = prediction_error.iter().zip(pred.iter()).map(|(a, b)| a * b).sum();
    let v = gain_factor * 10f32.powf(0.05 * (dot + energy_mean))
        / (if fixed_mean_energy != 0.0 { fixed_mean_energy } else { 1.0 }).sqrt();
    prediction_error.copy_within(1..4, 0);
    prediction_error[3] = 20.0 * gain_factor.log10();
    v
}

fn update_state(p: &mut AmrCtx) {
    p.prev_lsp_sub4 = p.lsp[3];
    p.excitation_buf.copy_within(AMR_SUBFRAME_SIZE..AMR_SUBFRAME_SIZE + PITCH_DELAY_MAX + LP_ORDER + 1, 0);
    p.pitch_gain.copy_within(1..5, 0);
    p.fixed_gain.copy_within(1..5, 0);
    p.samples_in.copy_within(AMR_SUBFRAME_SIZE..AMR_SUBFRAME_SIZE + LP_ORDER, 0);
}

impl Decoder for AmrNbDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = if par.ch_layout.nb_channels == 0 { 1 } else { par.ch_layout.nb_channels as usize };
        self.ctxs = (0..self.channels).map(|_| AmrCtx::new()).collect();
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
                // AMR-NB packets: one frame per channel interleaved by mode size.
                // Determine channel packet size from TOC of first channel.
                let mode0 = ((data[0] >> 3) & 0x0F) as i32;
                let csize = if mode0 == NO_DATA || (mode0 > MODE_DTX && mode0 < NO_DATA) {
                    1
                } else if mode0 < N_MODES {
                    T::FRAME_SIZES_NB[mode0 as usize] + 1
                } else {
                    return Err(AVERROR_INVALIDDATA);
                };
                if self.channels == 1 {
                    self.decode_channel(0, &data)?;
                } else {
                    // stereo: two channel packets concatenated; decode each into its own frame then merge
                    let n0 = self.queue.len();
                    self.decode_channel(0, &data[..csize.min(data.len())])?;
                    let f0 = self.queue.pop_front();
                    let before = self.queue.len();
                    let _ = before;
                    self.decode_channel(1, &data[csize.min(data.len())..])?;
                    let f1 = self.queue.pop_front();
                    if let (Some(mut a), Some(b)) = (f0, f1) {
                        a.buf[1] = b.buf[0].clone();
                        a.linesize[1] = b.linesize[0];
                        a.channels = 2;
                        self.queue.push_front(a);
                    }
                    let _ = n0;
                }
                Ok(())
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
        AV_CODEC_ID_AMR_NB
    }

    fn name(&self) -> &'static str {
        "amr_nb"
    }
}
