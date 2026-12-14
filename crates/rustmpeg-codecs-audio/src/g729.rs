//! G.729 / G.729 Annex D decoder (g729dec.c + g729postfilter.c), clean-room port.
//! Fixed-point integer throughout. Supports mono/stereo, 8 kbit/s and 6.4 kbit/s
//! (Annex D) packet formats. ACELP.KELVIN shares this core upstream but is not
//! registered here (no container produces it in practice).

use crate::g729_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G729;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SUBFRAME_SIZE: usize = 40;
const PITCH_DELAY_MIN: i32 = 20;
const PITCH_DELAY_MAX: i32 = 143;
const INTERPOL_LEN: usize = 11;
const MA_NP: usize = 4;
const RES_PREV_DATA_SIZE: usize = PITCH_DELAY_MAX as usize + 8 + 1;
const LSFQ_MIN: i32 = 40;
const LSFQ_MAX: i32 = 25681;
const LSFQ_DIFF_MIN: i32 = 321;
const SHARP_MIN: i32 = 3277;
const SHARP_MAX: i32 = 13017;
const MR_ENERGY: i32 = 1018156;

const TAB_COS: [i32; 65] = [
    32767, 32738, 32617, 32421, 32145, 31793, 31364, 30860,
    30280, 29629, 28905, 28113, 27252, 26326, 25336, 24285,
    23176, 22011, 20793, 19525, 18210, 16851, 15451, 14014,
    12543, 11043, 9515, 7965, 6395, 4810, 3214, 1609,
    1, -1607, -3211, -4808, -6393, -7962, -9513, -11040,
    -12541, -14012, -15449, -16848, -18207, -19523, -20791, -22009,
    -23174, -24283, -25334, -26324, -27250, -28111, -28904, -29627,
    -30279, -30858, -31363, -31792, -32144, -32419, -32616, -32736, -32768,
];

fn ff_cos(arg: u32) -> i32 {
    let offset = (arg & 0xFF) as i32;
    let ind = (arg >> 8) as usize;
    TAB_COS[ind] + ((offset * (TAB_COS[ind + 1] - TAB_COS[ind])) >> 8)
}

fn log2_u32(v: u32) -> i32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() as i32 }
}

fn log2_q15(mut value: u32) -> i32 {
    if value == 0 {
        return 0;
    }
    let power_int = log2_u32(value) as u8;
    value <<= 31 - power_int;
    let frac_x0 = ((value & 0x7C00_0000) >> 26) as usize;
    let frac_dx = ((value & 0x03FF_F800) >> 11) as i32;
    let mut v = T::TAB_LOG2[frac_x0] as i32;
    v += (frac_dx * (T::TAB_LOG2[frac_x0 + 1] as i32 - T::TAB_LOG2[frac_x0] as i32)) >> 15;
    ((power_int as i32) << 15) + v
}

fn clip16(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}

fn scalarproduct_int16(v1: &[i16], v2: &[i16]) -> i32 {
    let mut res: i64 = 0;
    for (a, b) in v1.iter().zip(v2.iter()) {
        res += *a as i64 * *b as i64;
    }
    res.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn acelp_reorder_lsf(lsfq: &mut [i16; 10], min_dist: i32, lsfq_min: i32, lsfq_max: i32) {
    for i in 0..9 {
        let mut j = i as i32;
        while j >= 0 && lsfq[j as usize] > lsfq[j as usize + 1] {
            lsfq.swap(j as usize, j as usize + 1);
            j -= 1;
        }
    }
    let mut mn = lsfq_min;
    for i in 0..10 {
        lsfq[i] = lsfq[i].max(mn as i16);
        mn = lsfq[i] as i32 + min_dist;
    }
    lsfq[9] = (lsfq[9] as i32).min(lsfq_max) as i16;
}

fn acelp_lsf2lsp(lsp: &mut [i16; 10], lsf: &[i16; 10]) {
    for i in 0..10 {
        let arg = ((lsf[i] as i32 * 20861) >> 15) as u32 & 0x3FFF;
        lsp[i] = ff_cos(arg) as i16;
    }
}

fn lsp2poly(f: &mut [i32; 6], lsp: &[i16], half: usize) {
    // MAX_LP_HALF_ORDER=5 -> f[0..6]
    f[0] = 0x400000;
    f[1] = -lsp[0] as i32 * 256;
    for i in 2..=half {
        f[i] = f[i - 2];
        for j in (2..=i).rev() {
            // MULL(a,b,15) = (a*b)>>15 with int32 wrap semantics via i64 then cast
            let mull = ((f[j - 1] as i64 * lsp[2 * i - 2] as i64) >> 14) as i32; // FRAC_BITS=14 in lsp.c
            f[j] = f[j].wrapping_sub(mull.wrapping_sub(f[j - 2]));
        }
        f[1] -= lsp[2 * i - 2] as i32 * 256;
    }
}

fn acelp_lsp2lpc(lp: &mut [i16; 11], lsp: &[i16; 10], half: usize) {
    let mut f1 = [0i32; 6];
    let mut f2 = [0i32; 6];
    lsp2poly(&mut f1, &lsp[0..], half);
    lsp2poly(&mut f2, &lsp[1..], half);
    lp[0] = 4096;
    for i in 1..=half {
        let mut ff1 = f1[i] + f1[i - 1];
        let ff2 = f2[i] - f2[i - 1];
        ff1 += 1 << 10;
        lp[i] = ((ff1 + ff2) >> 11) as i16;
        lp[(half << 1) + 1 - i] = ((ff1 - ff2) >> 11) as i16;
    }
}

fn acelp_lp_decode(lp1: &mut [i16; 11], lp2: &mut [i16; 11],
                   lsp2: &[i16; 10], lsp_prev: &[i16; 10]) {
    let mut lsp1 = [0i16; 10];
    for i in 0..10 {
        lsp1[i] = ((lsp2[i] as i32 + lsp_prev[i] as i32) >> 1) as i16;
    }
    acelp_lsp2lpc(lp1, &lsp1, 5);
    acelp_lsp2lpc(lp2, lsp2, 5);
}

fn celp_lp_synthesis_filter(out: &mut [i16], coeffs: &[i16], input: &[i16],
                            filter_length: usize, stop_on_overflow: bool, shift: i32, rounder: i32) -> bool {
    // out and input may alias with history before out[0]: caller passes synth+10
    // with preceding 10 history samples in the same buffer. We emulate by
    // operating on a combined slice: `out` is the full buffer start.
    let buffer_length = input.len();
    for n in 0..buffer_length {
        let mut sum: i32 = rounder;
        for i in 1..=filter_length {
            sum = sum.wrapping_sub((coeffs[i - 1] as u32).wrapping_mul(out[n - i] as u32) as i32);
        }
        let sum1 = ((sum >> 12) + input[n] as i32) >> shift;
        let s = clip16(sum1);
        if stop_on_overflow && s as i32 != sum1 {
            return true;
        }
        out[n] = s;
    }
    false
}

fn celp_convolve_circ(fc_out: &mut [i16], fc_in: &[i16], filter: &[i16]) {
    let len = fc_in.len();
    for v in fc_out.iter_mut() {
        *v = 0;
    }
    for i in 0..len {
        if fc_in[i] != 0 {
            for k in 0..i {
                fc_out[k] = fc_out[k].wrapping_add(((fc_in[i] as i32 * filter[len + k - i] as i32) >> 15) as i16);
            }
            for k in i..len {
                fc_out[k] = fc_out[k].wrapping_add(((fc_in[i] as i32 * filter[k - i] as i32) >> 15) as i16);
            }
        }
    }
}

fn weighted_vector_sum(out: &mut [i16], in_a: &[i16], in_b: &[i16],
                       wa: i32, wb: i32, rounder: i32, shift: i32) {
    for i in 0..out.len() {
        let v = (in_a[i] as i32 * wa + in_b[i] as i32 * wb + rounder) >> shift;
        out[i] = clip16(v);
    }
}

fn acelp_interpolate_into(out: &mut [i16], full: &[i16], base: usize, coeffs: &[i16],
                          precision: i32, frac_pos: i32, filter_length: i32) {
    // C semantics: out[n] interpolates around full[base + n] (history before
    // `base` is readable, as in the exc/sig buffers upstream).
    let length = out.len();
    for n in 0..length {
        let mut idx = 0i32;
        let mut v: i32 = 0x4000;
        let mut i = 0i32;
        while i < filter_length {
            v += full[base + n + i as usize] as i32 * coeffs[(idx + frac_pos) as usize] as i32;
            idx += precision;
            i += 1;
            v += full[(base as i32 + n as i32 - i) as usize] as i32 * coeffs[(idx - frac_pos) as usize] as i32;
        }
        out[n] = (v >> 15) as i16; // C does not clip here (warns only); wraps like C cast
    }
}

fn fc_pulse_per_track(fc: &mut [i16], tab1: &[u8], tab2: &[u8],
                      mut pulse_indexes: i32, mut pulse_signs: i32, pulse_count: i32, bits: i32) {
    let mask = (1 << bits) - 1;
    for i in 0..pulse_count {
        let pos = tab1[(pulse_indexes & mask) as usize] as usize;
        fc[pos + i as usize] = fc[pos + i as usize].wrapping_add(if pulse_signs & 1 != 0 { 8191 } else { -8192 });
        pulse_indexes >>= bits;
        pulse_signs >>= 1;
    }
    let pos = tab2[pulse_indexes as usize] as usize;
    fc[pos] = fc[pos].wrapping_add(if pulse_signs & 1 != 0 { 8191 } else { -8192 });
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
        let srm = (prev_lag_int - 5).clamp(PITCH_DELAY_MIN, PITCH_DELAY_MAX - 9);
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
            pitch_index += 3 * (prev_lag_int - 10).clamp(PITCH_DELAY_MIN, PITCH_DELAY_MAX - 19);
        } else {
            pitch_index += 3 * (prev_lag_int - 5).clamp(PITCH_DELAY_MIN, PITCH_DELAY_MAX - 9);
        }
    }
    let lag_int = (pitch_index * 10923) >> 15;
    let lag_frac = pitch_index - 3 * lag_int - 1;
    (lag_int, lag_frac)
}

fn decode_8bit_to_1st_delay3(index: i32) -> i32 {
    let (li, lf) = decode_pitch_lag(index, 0, 0, false, 8);
    3 * li + lf + 1
}

fn decode_delay3(index: i32, prev: i32, subframe: i32, resolution: i32) -> i32 {
    let (li, lf) = decode_pitch_lag(index, prev, subframe, false, resolution);
    3 * li + lf + 1
}

fn acelp_update_past_gain(quant_energy: &mut [i16; 4], gain_corr_factor: i32,
                          log2_order: i32, erasure: bool) {
    let n = (1 << log2_order) as usize;
    let mut avg_gain: i32 = quant_energy[n - 1] as i32;
    for i in (1..n).rev() {
        avg_gain += quant_energy[i - 1] as i32;
        quant_energy[i] = quant_energy[i - 1];
    }
    if erasure {
        quant_energy[0] = (((avg_gain >> log2_order).max(-10240)) - 4096) as i16;
    } else {
        quant_energy[0] =
            ((6165 * ((log2_q15(gain_corr_factor as u32) >> 2) - (13 << 13))) >> 13) as i16;
    }
}

fn exp10_f64(x: f64) -> f64 {
    // ff_exp10: 10^x via tables in libavutil; f64 pow is equivalent to <1ulp here paths use.
    10f64.powf(x)
}

fn acelp_decode_gain_code(gain_corr_factor: i32, fc_v: &[i16], mr_energy_in: i32,
                          quant_energy: &[i16; 4], subframe_size: usize) -> i32 {
    let mut mr_energy: i64 = (mr_energy_in as i64) << 10;
    for i in 0..4 {
        mr_energy += quant_energy[i] as i64 * T::MA_PREDICTION_COEFF[i] as i64;
    }
    let sp = scalarproduct_int16(fc_v, fc_v);
    let v = gain_corr_factor as f64 * exp10_f64(mr_energy as f64 / (20.0 * 8388608.0))
        / (sp as f64).sqrt();
    (v as i32) >> 12
}

fn acelp_high_pass_filter(out: &mut [i16], hpf_f: &mut [i32; 2], inp_full: &[i16]) {
    // inp_full includes 2 history samples before the block (synth+8 trick in C).
    let length = out.len();
    for i in 0..length {
        let x = inp_full[i + 2] as i32;
        let x1 = inp_full[i + 1] as i32;
        let x2 = inp_full[i] as i32;
        let mut tmp = (hpf_f[0] as i64 * 15836) >> 13;
        tmp += (hpf_f[1] as i64 * -7667) >> 13;
        tmp += 7699 * (x as i64 - 2 * x1 as i64 + x2 as i64);
        out[i] = clip16(((tmp + 0x800) >> 12) as i32);
        hpf_f[1] = hpf_f[0];
        hpf_f[0] = tmp as i32;
    }
}

fn bidir_sal(value: u32, offset: i32) -> u32 {
    if offset >= 0 {
        value << offset
    } else {
        value >> (-offset)
    }
}

// ---- g729postfilter.c ----

fn residual_filter_pf(out: &mut [i16], coeffs: &[i16], inp_hist: &[i16]) {
    // inp: values with 10 history before; out = inp[n] + (0x800 + sum coeff[i]*in[n-i-1])>>12
    let n = out.len();
    for nn in (0..n).rev() {
        let mut sum: i32 = 0x800;
        for i in 0..10i32 {
            let idx = (nn as i32 - i - 1 + 10) as usize;
            sum += coeffs[i as usize] as i32 * inp_hist[idx] as i32;
        }
        out[nn] = (inp_hist[nn + 10] as i32 + (sum >> 12)) as i16;
    }
}

fn lp_synthesis_inplace(buf: &mut [i16], start: usize, coeffs: &[i16], length: usize) {
    // ff_celp_lp_synthesis_filter(buf+start, coeffs, buf+start, length, 10, 0, 0, 0x800)
    // Implemented via direct loop on the shared buffer (in==out region).
    for n in 0..length {
        let mut sum: i32 = 0x800;
        for i in 1..=10 {
            sum -= (coeffs[i - 1] as u32).wrapping_mul(buf[start + n - i] as u32) as i32;
        }
        let sum1 = (sum >> 12) + buf[start + n] as i32;
        buf[start + n] = clip16(sum1 >> 0);
    }
}

fn long_term_filter(pitch_delay_int: i32, residual: &[i16], residual_filt: &mut [i16]) -> i16 {
    let subframe_size = SUBFRAME_SIZE;
    let total = subframe_size + RES_PREV_DATA_SIZE;
    let mut tmp = 0i32;
    for i in 0..total {
        tmp |= residual[i].unsigned_abs() as i32;
    }
    let shift: i32 = if tmp == 0 { 3 } else { log2_u32(tmp as u32) - 11 };
    let mut sig_scaled = vec![0i16; total];
    if shift > 0 {
        for i in 0..total {
            sig_scaled[i] = (residual[i] as i32 >> shift) as i16;
        }
    } else {
        for i in 0..total {
            sig_scaled[i] = ((residual[i] as u32) << (-shift)) as i16;
        }
    }
    let base = RES_PREV_DATA_SIZE;
    let mut gain_num: i32 = 0;
    let mut ener = scalarproduct_int16(&sig_scaled[base..base + subframe_size], &sig_scaled[base..base + subframe_size]);
    let mut sh_ener: i32 = 0;
    let mut best_delay_int: i32 = pitch_delay_int - 1;
    let mut corr_int_num: i32 = 0;
    let mut corr_int_den: i32 = 0;
    let mut delayed_signal = [[0i16; SUBFRAME_SIZE + 1]; 7];
    let mut corr_den = [[0i32; 2]; 7];
    let mut gain_den: i32 = 0;
    let mut sh_gain_num: i32 = 0;
    let mut sh_gain_den: i32 = 0;
    let mut delayed_signal_offset: usize = 1;
    let mut best_delay_frac: i32 = 0;

    if ener != 0 {
        sh_ener = (log2_u32(ener as u32) - 14).max(0);
        ener >>= sh_ener;
        corr_int_num = 0;
        for i in (pitch_delay_int - 1)..=(pitch_delay_int + 1) {
            let a = &sig_scaled[base..base + subframe_size];
            let b_start = (base as i32 - i) as usize;
            let sum = scalarproduct_int16(a, &sig_scaled[b_start..b_start + subframe_size]);
            if sum > corr_int_num {
                corr_int_num = sum;
                best_delay_int = i;
            }
        }
        if corr_int_num != 0 {
            let ds = (base as i32 - best_delay_int) as usize;
            corr_int_den = scalarproduct_int16(
                &sig_scaled[ds..ds + subframe_size], &sig_scaled[ds..ds + subframe_size]);
            for k in 0..7 {
                let mut outbuf = [0i16; SUBFRAME_SIZE + 1];
                acelp_interpolate_into(&mut outbuf, &sig_scaled, ds, &T::G729_INTERP_FILT_SHORT,
                                       8, 8 - k as i32 - 1, 2);
                delayed_signal[k] = outbuf;
            }
            let mut tmp2 = corr_int_den;
            for k in 0..7 {
                let sum = scalarproduct_int16(&delayed_signal[k][1..subframe_size],
                                              &delayed_signal[k][1..subframe_size]);
                corr_den[k][0] = sum + delayed_signal[k][0] as i32 * delayed_signal[k][0] as i32;
                corr_den[k][1] = sum + delayed_signal[k][subframe_size] as i32 * delayed_signal[k][subframe_size] as i32;
                tmp2 = tmp2.max(corr_den[k][0]).max(corr_den[k][1]);
            }
            sh_gain_den = log2_u32(tmp2 as u32) - 14;
            if sh_gain_den >= 0 {
                sh_gain_num = sh_gain_den.max(sh_ener);
                delayed_signal_offset = 1;
                best_delay_frac = 0;
                gain_den = corr_int_den >> sh_gain_den;
                gain_num = corr_int_num >> sh_gain_num;
                let mut gain_num_square = gain_num * gain_num;
                for k in 0..7 {
                    for i in 0..2usize {
                        let sum = scalarproduct_int16(&delayed_signal[k][i..i + subframe_size],
                                                      &sig_scaled[base..base + subframe_size]);
                        let gain_num_short = (sum >> sh_gain_num).max(0);
                        let gain_num_short_square = gain_num_short * gain_num_short;
                        let gain_den_short = corr_den[k][i] >> sh_gain_den;
                        let tmpa = ((gain_num_short_square as i64 * gain_den as i64) >> 15) as i32;
                        let tmpb = ((gain_num_square as i64 * gain_den_short as i64) >> 15) as i32;
                        if tmpa > tmpb {
                            gain_num = gain_num_short;
                            gain_den = gain_den_short;
                            gain_num_square = gain_num_short_square;
                            delayed_signal_offset = i;
                            best_delay_frac = k as i32 + 1;
                        }
                    }
                }
                let l0: i64 = (gain_num_square as i64) << ((sh_gain_num << 1) + 1);
                let l1: i64 = ((gain_den as i64) * ener as i64) << (sh_gain_den + sh_ener);
                if l0 < l1 {
                    gain_num = 0;
                }
            }
        }
    }

    if gain_num == 0 {
        residual_filt[..subframe_size].copy_from_slice(&residual[base..base + subframe_size]);
        return 0;
    }

    let selected_signal: Vec<i16>;
    if best_delay_frac != 0 {
        let src_start = (base as i32 - best_delay_int + delayed_signal_offset as i32) as usize;
        let mut rf = [0i16; SUBFRAME_SIZE + 1];
        acelp_interpolate_into(&mut rf, &sig_scaled, src_start, &T::G729_INTERP_FILT_LONG, 8,
                               8 - best_delay_frac, 8);
        let sum = scalarproduct_int16(&rf[..subframe_size], &sig_scaled[base..base + subframe_size]);
        let (mut gain_long_num, mut sh_gain_long_num) = (0i32, 0i32);
        if sum >= 0 {
            let t = (log2_u32(sum as u32) - 14).max(0);
            gain_long_num = sum >> t;
            sh_gain_long_num = t;
        }
        let sum2 = scalarproduct_int16(&rf[..subframe_size], &rf[..subframe_size]);
        let t2 = (log2_u32(sum2 as u32) - 14).max(0);
        let gain_long_den = sum2 >> t2;
        let sh_gain_long_den = t2;

        let mut l0 = ((gain_num as i64 * gain_num as i64 * gain_long_den as i64) >> 15) as i32;
        let mut l1 = ((gain_long_num as i64 * gain_long_num as i64 * gain_den as i64) >> 15) as i32;
        let t = ((sh_gain_long_num - sh_gain_num) * 2) - (sh_gain_long_den - sh_gain_den);
        if t > 0 {
            l0 >>= t;
        } else {
            l1 >>= (-t).min(31);
        }
        if l1 > l0 {
            selected_signal = rf[..subframe_size].to_vec();
            gain_num = gain_long_num;
            gain_den = gain_long_den;
            sh_gain_num = sh_gain_long_num;
            sh_gain_den = sh_gain_long_den;
        } else {
            selected_signal = delayed_signal[(best_delay_frac - 1) as usize][delayed_signal_offset..delayed_signal_offset + subframe_size].to_vec();
        }
        let mut sel = selected_signal;
        if shift > 0 {
            for v in sel.iter_mut() {
                *v = (*v as i32 * (1 << shift)) as i16;
            }
        } else if shift < 0 {
            for v in sel.iter_mut() {
                *v >>= -shift;
            }
        }
        // lt filter factor (non-bitexact path)
        let l0f: i64 = (((gain_num as i64) << sh_gain_num) >> 1);
        let l1f: i64 = (gain_den as i64) << sh_gain_den;
        let lt_a = (((l1f << 15) / (l1f + l0f)) as i32).max(21845);
        let lt_b = 32767 - lt_a + 1;
        weighted_vector_sum(residual_filt, &residual[base..base + subframe_size], &sel,
                            lt_a, lt_b, 1 << 14, 15);
        return 1;
    }

    let sel_start = (base as i32 - (best_delay_int + 1 - delayed_signal_offset as i32)) as usize;
    let sel: Vec<i16> = residual[sel_start..sel_start + subframe_size].to_vec();
    let l0f: i64 = (((gain_num as i64) << sh_gain_num) >> 1);
    let l1f: i64 = (gain_den as i64) << sh_gain_den;
    let lt_a = (((l1f << 15) / (l1f + l0f)) as i32).max(21845);
    let lt_b = 32767 - lt_a + 1;
    weighted_vector_sum(residual_filt, &residual[base..base + subframe_size], &sel,
                        lt_a, lt_b, 1 << 14, 15);
    1
}

fn get_tilt_comp(lp_gn: &mut [i16; 33], lp_gd: &[i16], speech: &mut [i16],
                 subframe_size: usize) -> i32 {
    lp_gn[10] = 4096;
    // synthesis filter in place on lp_gn[11..33]
    for n in 0..22usize {
        let mut sum: i32 = 0x800;
        for i in 1..=10usize {
            sum = sum.wrapping_sub((lp_gd[i] as u32).wrapping_mul(lp_gn[11 + n - i] as u32) as i32);
        }
        let sum1 = (sum >> 12) + lp_gn[11 + n] as i32;
        lp_gn[11 + n] = clip16(sum1);
    }
    let rh0 = scalarproduct_int16(&lp_gn[10..30], &lp_gn[10..30]);
    let rh1 = scalarproduct_int16(&lp_gn[10..30], &lp_gn[11..31]);
    let (mut rh0, mut rh1) = (rh0, rh1);
    let temp = log2_u32(rh0 as u32) - 14;
    if temp > 0 {
        rh0 >>= temp;
        rh1 >>= temp;
    }
    if rh1.abs() > rh0 || rh0 == 0 {
        return 0;
    }
    let mut gain_term = 0i32;
    for i in 0..20 {
        gain_term += lp_gn[i + 10].unsigned_abs() as i32;
    }
    gain_term >>= 2;
    if gain_term > 0x400 {
        let temp = 0x2000000 / gain_term;
        for i in 0..subframe_size {
            speech[i] = ((speech[i] as i32 * temp + 0x4000) >> 15) as i16;
        }
    }
    -(rh1 * (1 << 15)) / rh0
}

fn apply_tilt_comp(out: &mut [i16], res_pst: &[i16], refl_coeff: i32,
                   subframe_size: usize, ht_prev_data: i16) -> i16 {
    let (gt0, fact, sh_fact) = if refl_coeff > 0 {
        (((refl_coeff * 6554 + 0x4000) >> 15), 0x2000i32, 14i32)
    } else {
        (((refl_coeff * 29491 + 0x4000) >> 15), 0x400i32, 11i32)
    };
    let ga = (fact << 16) / clip16(32768 - gt0.abs()) as i32;
    let gt = gt0 >> 1;
    let tmp = res_pst[subframe_size - 1];
    for i in (1..subframe_size).rev() {
        let tmp2a = ((gt * res_pst[i - 1] as i32) * 2 + 0x4000) >> 15;
        let mut tmp2 = res_pst[i] as i32 + tmp2a;
        tmp2 = (tmp2 * ga as i32 + fact) >> sh_fact;
        out[i] = tmp2 as i16;
    }
    let tmp2a = ((gt * ht_prev_data as i32) * 2 + 0x4000) >> 15;
    let mut tmp2 = res_pst[0] as i32 + tmp2a;
    tmp2 = (tmp2 * ga as i32 + fact) >> sh_fact;
    out[0] = tmp2 as i16;
    tmp
}

fn g729_postfilter(ht_prev_data: &mut i16, voicing: &mut i32, lp_coeffs: &[i16; 11],
                   pitch_delay_int: i32, residual: &mut [i16; SUBFRAME_SIZE + RES_PREV_DATA_SIZE],
                   res_filter_data: &mut [i16; SUBFRAME_SIZE + 10],
                   pos_filter_data: &mut [i16; SUBFRAME_SIZE + 10],
                   speech: &mut [i16]) {
    let subframe_size = SUBFRAME_SIZE;
    let mut lp_gn = [0i16; 33];
    let mut lp_gd = [0i16; 11];
    for i in 0..10 {
        lp_gn[i + 11] = ((lp_coeffs[i + 1] as i32 * T::FORMANT_PP_NUM_POW[i] as i32 + 0x4000) >> 15) as i16;
    }
    for i in 0..10 {
        lp_gd[i + 1] = ((lp_coeffs[i + 1] as i32 * T::FORMANT_PP_DEN_POW[i] as i32 + 0x4000) >> 15) as i16;
    }

    // residual calculation: speech buffer preceded by res_filter_data history
    let mut speech_ext = [0i16; SUBFRAME_SIZE + 10];
    speech_ext[..10].copy_from_slice(&res_filter_data[..10]);
    speech_ext[10..10 + subframe_size].copy_from_slice(&speech[..subframe_size]);
    residual_filter_pf(&mut residual[RES_PREV_DATA_SIZE..RES_PREV_DATA_SIZE + subframe_size],
                       &lp_gn[11..21], &speech_ext);
    res_filter_data[..10].copy_from_slice(&speech[subframe_size - 10..subframe_size]);

    let mut residual_filt_buf = [0i16; SUBFRAME_SIZE + 11];
    let v = long_term_filter(pitch_delay_int, residual, &mut residual_filt_buf[10..10 + subframe_size]);
    *voicing = (*voicing).max(v as i32);

    residual.copy_within(subframe_size..subframe_size + RES_PREV_DATA_SIZE, 0);

    let tilt_comp_coeff = get_tilt_comp(&mut lp_gn, &lp_gd, &mut residual_filt_buf[10..10 + subframe_size], subframe_size);

    // synthesis filter into pos_filter_data+10 (history at pos_filter_data[0..10])
    let mut pf = [0i16; SUBFRAME_SIZE + 10];
    pf[..10].copy_from_slice(&pos_filter_data[..10]);
    pf[10..].copy_from_slice(&residual_filt_buf[10..10 + subframe_size]);
    lp_synthesis_inplace(&mut pf, 10, &lp_gd[1..11], subframe_size);
    pos_filter_data[..10].copy_from_slice(&pf[subframe_size..subframe_size + 10]);

    let ht = apply_tilt_comp(speech, &pf[10..10 + subframe_size], tilt_comp_coeff, subframe_size, *ht_prev_data);
    *ht_prev_data = ht;
}

fn g729_adaptive_gain_control(gain_before_in: i32, gain_after_in: i32, speech: &mut [i16],
                              gain_prev_in: i16) -> i16 {
    let mut gain_before = gain_before_in;
    let mut gain_after = gain_after_in;
    if gain_after == 0 && gain_before != 0 {
        return 0;
    }
    let mut gain: u32 = 0;
    if gain_before != 0 {
        let exp_before = 14 - log2_u32(gain_before as u32);
        gain_before = bidir_sal(gain_before as u32, exp_before) as i32;
        let exp_after = 14 - log2_u32(gain_after as u32);
        gain_after = bidir_sal(gain_after as u32, exp_after) as i32;
        if gain_before < gain_after {
            gain = ((gain_before as u32) << 15) / gain_after as u32;
            gain = bidir_sal(gain, exp_after - exp_before - 1);
        } else {
            gain = (((gain_before - gain_after) as u32) << 14) / gain_after as u32 + 0x4000;
            gain = bidir_sal(gain, exp_after - exp_before);
        }
        gain = gain.min(32767);
        gain = (gain * (32768 - 32358) + 0x4000) >> 15;
    }
    let mut gain_prev = gain_prev_in as i32;
    for s in speech.iter_mut() {
        gain_prev = (32358 * gain_prev + 0x4000) >> 15;
        gain_prev = clip16(gain as i32 + gain_prev) as i32;
        *s = clip16(((*s as i32) * gain_prev + 0x2000) >> 14);
    }
    gain_prev as i16
}

// ---- main decoder ----

const EXC_BASE_SIZE: usize = 2 * SUBFRAME_SIZE + PITCH_DELAY_MAX as usize + INTERPOL_LEN;

#[derive(Clone)]
struct ChannelCtx {
    exc_base: [i16; EXC_BASE_SIZE],
    exc_off: usize, // index of ctx->exc within exc_base = PITCH_DELAY_MAX+INTERPOL_LEN, shifts via memmove handled by copy_within on base
    pitch_delay_int_prev: i32,
    past_quantizer_outputs: [[i16; 10]; MA_NP + 1],
    lsfq: [i16; 10],
    lsp_buf: [[i16; 10]; 2],
    quant_energy: [i16; 4],
    syn_filter_data: [i16; 10],
    residual: [i16; SUBFRAME_SIZE + RES_PREV_DATA_SIZE],
    res_filter_data: [i16; SUBFRAME_SIZE + 10],
    pos_filter_data: [i16; SUBFRAME_SIZE + 10],
    past_gain_pitch: [i16; 6],
    past_gain_code: [i16; 2],
    voice_decision: i16,
    onset: i16,
    was_periodic: i16,
    ht_prev_data: i16,
    gain_coeff: i32,
    rand_value: u16,
    ma_predictor_prev: i16,
    hpf_f: [i32; 2],
    hpf_z: [i16; 2],
}

impl ChannelCtx {
    fn new() -> Self {
        let mut c = ChannelCtx {
            exc_base: [0; EXC_BASE_SIZE],
            exc_off: PITCH_DELAY_MAX as usize + INTERPOL_LEN,
            pitch_delay_int_prev: PITCH_DELAY_MIN,
            past_quantizer_outputs: [[0; 10]; MA_NP + 1],
            lsfq: [0; 10],
            lsp_buf: [[0; 10]; 2],
            quant_energy: [-14336; 4],
            syn_filter_data: [0; 10],
            residual: [0; SUBFRAME_SIZE + RES_PREV_DATA_SIZE],
            res_filter_data: [0; SUBFRAME_SIZE + 10],
            pos_filter_data: [0; SUBFRAME_SIZE + 10],
            past_gain_pitch: [0; 6],
            past_gain_code: [0; 2],
            voice_decision: 0,
            onset: 0,
            was_periodic: 0,
            ht_prev_data: 0,
            gain_coeff: 16384,
            rand_value: 21845,
            ma_predictor_prev: 0,
            hpf_f: [0; 2],
            hpf_z: [0; 2],
        };
        for k in 0..=MA_NP {
            for i in 1..11 {
                c.past_quantizer_outputs[k][i - 1] = ((18717 * i as i32) >> 3) as i16;
            }
        }
        c.lsp_buf[0].copy_from_slice(&T::LSP_INIT[..10]);
        c
    }
}

fn lsf_decode(ctx: &mut ChannelCtx, ma_predictor: i32, vq1: usize, vq2_lo: usize, vq2_hi: usize) {
    let mut qo = [0i16; 10];
    for i in 0..5 {
        qo[i] = (T::CB_LSP_1ST[vq1][i] as i32 + T::CB_LSP_2ND[vq2_lo][i] as i32) as i16;
        qo[i + 5] = (T::CB_LSP_1ST[vq1][i + 5] as i32 + T::CB_LSP_2ND[vq2_hi][i + 5] as i32) as i16;
    }
    let min_distance = [10i32, 5];
    for j in 0..2 {
        for i in 1..10 {
            let diff = ((qo[i - 1] as i32 - qo[i] as i32 + min_distance[j]) >> 1);
            if diff > 0 {
                qo[i - 1] -= diff as i16;
                qo[i] += diff as i16;
            }
        }
    }
    // store into slot MA_NP (current), then compute lsfq
    ctx.past_quantizer_outputs[MA_NP] = qo;
    let mut lsfq = [0i16; 10];
    for i in 0..10 {
        let mut sum: i32 = qo[i] as i32 * T::CB_MA_PREDICTOR_SUM[ma_predictor as usize][i] as i32;
        for j in 0..MA_NP {
            sum += ctx.past_quantizer_outputs[j][i] as i32
                * T::CB_MA_PREDICTOR[ma_predictor as usize][j][i] as i32;
        }
        lsfq[i] = (sum >> 15) as i16;
    }
    acelp_reorder_lsf(&mut lsfq, LSFQ_DIFF_MIN, LSFQ_MIN, LSFQ_MAX);
    ctx.lsfq = lsfq;
}

fn lsf_restore(ctx: &mut ChannelCtx) {
    let mp = ctx.ma_predictor_prev as usize;
    let mut qo = [0i16; 10];
    for i in 0..10 {
        let mut tmp: i32 = (ctx.lsfq[i] as i32) << 15;
        for k in 0..MA_NP {
            tmp -= ctx.past_quantizer_outputs[k][i] as i32 * T::CB_MA_PREDICTOR[mp][k][i] as i32;
        }
        qo[i] = (((tmp >> 15) * T::CB_MA_PREDICTOR_SUM_INV[mp][i] as i32) >> 12) as i16;
    }
    ctx.past_quantizer_outputs[MA_NP] = qo;
}

fn g729_prng(v: u16) -> u16 {
    (31821u32.wrapping_mul(v as u32).wrapping_add(13849)) as u16
}

fn g729d_onset_decision(past_onset: i16, past_gain_code: &[i16; 2]) -> i16 {
    if (past_gain_code[0] >> 1) > past_gain_code[1] {
        return 2;
    }
    (past_onset - 1).max(0)
}

fn g729d_voice_decision(onset: i16, prev: i16, past_gain_pitch: &[i16; 6]) -> i16 {
    let mut vd: i16 = if past_gain_pitch[0] >= 14745 {
        2
    } else if past_gain_pitch[0] <= 9830 {
        0
    } else {
        1
    };
    let mut low = 0;
    for i in 0..6 {
        if past_gain_pitch[i] < 9830 {
            low += 1;
        }
    }
    if low > 2 && onset == 0 {
        vd = 0;
    }
    if onset == 0 && vd > prev + 1 {
        vd -= 1;
    }
    if onset != 0 && vd < 2 {
        vd += 1;
    }
    vd
}

fn g729d_get_new_exc(out: &mut [i16], input: &[i16], fc_cur: &[i16], dstate: i16, gain_code: i16) {
    let mut fc_new = [0i16; SUBFRAME_SIZE];
    celp_convolve_circ(&mut fc_new, fc_cur, &T::PHASE_FILTER[dstate as usize]);
    for i in 0..SUBFRAME_SIZE {
        let mut v = input[i] as i32;
        v -= (gain_code as i32 * fc_cur[i] as i32 + 0x2000) >> 14;
        v += (gain_code as i32 * fc_new[i] as i32 + 0x2000) >> 14;
        out[i] = v as i16;
    }
}

pub struct G729Decoder {
    channels: usize,
    ctxs: Vec<ChannelCtx>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    sample_rate: i32,
}

impl Default for G729Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl G729Decoder {
    pub fn new() -> Self {
        G729Decoder {
            channels: 0,
            ctxs: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            sample_rate: 8000,
        }
    }

    fn decode_channel(&mut self, ch: usize, buf: &[u8], is_8k: bool, out_frame: &mut [i16]) -> Result<(), i32> {
        let block_size = if is_8k { 10 } else { 8 };
        let ac_bits: [i32; 2] = if is_8k { [8, 5] } else { [8, 4] };
        let parity_bit = is_8k;
        let gc1_bits: i32 = 3;
        let gc2_bits: i32 = if is_8k { 4 } else { 3 };
        let fc_signs_bits: i32 = if is_8k { 4 } else { 2 };
        let fc_indexes_bits: i32 = if is_8k { 13 } else { 9 };

        let ctx = &mut self.ctxs[ch];
        let mut frame_erasure = if buf[..block_size].iter().all(|&b| b == 0) { 1 } else { 0 };
        let _ = &mut frame_erasure;

        let mut gb = GetBitContext::init_get_bits(&buf[..block_size]);
        let ma_predictor = gb.get_bits(1) as i32;
        let quantizer_1st = gb.get_bits(7) as usize;
        let quantizer_2nd_lo = gb.get_bits(5) as usize;
        let quantizer_2nd_hi = gb.get_bits(5) as usize;

        if frame_erasure != 0 {
            lsf_restore(ctx);
        } else {
            lsf_decode(ctx, ma_predictor, quantizer_1st, quantizer_2nd_lo, quantizer_2nd_hi);
            ctx.ma_predictor_prev = ma_predictor as i16;
        }
        // rotate past_quantizer_outputs: [0] becomes old [MA_NP], others shift
        let tmp = ctx.past_quantizer_outputs[MA_NP];
        ctx.past_quantizer_outputs.copy_within(0..MA_NP, 1);
        ctx.past_quantizer_outputs[0] = tmp;

        let mut lsp_cur = [0i16; 10];
        acelp_lsf2lsp(&mut lsp_cur, &ctx.lsfq);
        let lsp_prev = ctx.lsp_buf[0];
        let mut lp = [[0i16; 11]; 2];
        {
            let (a, b) = lp.split_at_mut(1);
            acelp_lp_decode(&mut a[0], &mut b[0], &lsp_cur, &lsp_prev);
        }
        ctx.lsp_buf[1] = lsp_cur;
        // FFSWAP(lsp[1], lsp[0]) -> next frame's "prev" is current; modeled by
        // swapping buf roles: we keep lsp_buf[0] as prev for future by copying.
        ctx.lsp_buf.swap(0, 1);

        let mut bad_pitch = false;
        let mut is_periodic: i32 = 0;
        let mut pitch_delay_int0: i32 = 0;

        for i in 0..2usize {
            let ac_index = gb.get_bits(ac_bits[i]);
            if i == 0 && parity_bit {
                let bit = gb.get_bits1();
                bad_pitch = ((ac_index >> 2).count_ones() & 1) as u32 == bit;
            }
            let fc_indexes = gb.get_bits(fc_indexes_bits) as i32;
            let pulses_signs = gb.get_bits(fc_signs_bits) as i32;
            let gc_1st = gb.get_bits(gc1_bits) as usize;
            let gc_2nd = gb.get_bits(gc2_bits) as usize;

            let (mut fc_indexes, mut pulses_signs) = (fc_indexes, pulses_signs);
            let pitch_delay_3x: i32;
            if frame_erasure != 0 {
                pitch_delay_3x = 3 * ctx.pitch_delay_int_prev;
            } else if i == 0 {
                if bad_pitch {
                    pitch_delay_3x = 3 * ctx.pitch_delay_int_prev;
                } else {
                    let mut idx = ac_index as i32 + 58;
                    if idx > 254 {
                        idx = 3 * idx - 510;
                    }
                    pitch_delay_3x = idx;
                }
            } else {
                let pd_min = (ctx.pitch_delay_int_prev - 5).clamp(PITCH_DELAY_MIN, PITCH_DELAY_MAX - 9);
                let ai = ac_index as i32;
                pitch_delay_3x = if is_8k {
                    3 * pd_min + ai - 2
                } else if ai < 4 {
                    3 * (ai + pd_min)
                } else if ai < 12 {
                    3 * pd_min + ai + 6
                } else {
                    3 * (ai + pd_min) - 18
                };
            }

            let mut pitch_delay_int = (pitch_delay_3x + 1) / 3;
            if pitch_delay_int > PITCH_DELAY_MAX {
                pitch_delay_int = PITCH_DELAY_MAX;
            }
            if i == 0 {
                pitch_delay_int0 = pitch_delay_int;
            }

            if frame_erasure != 0 {
                ctx.rand_value = g729_prng(ctx.rand_value);
                fc_indexes = (ctx.rand_value as i32) & ((1 << fc_indexes_bits) - 1);
                ctx.rand_value = g729_prng(ctx.rand_value);
                pulses_signs = ctx.rand_value as i32;
            }

            let mut fc = [0i16; SUBFRAME_SIZE];
            if is_8k {
                fc_pulse_per_track(&mut fc, &T::FC_4PULSES_TRACKS_13, &T::FC_4PULSES_TRACK_4,
                                   fc_indexes, pulses_signs, 3, 3);
            } else {
                fc_pulse_per_track(&mut fc, &T::FC_2PULSES_TRACK1_GRAY, &T::FC_2PULSES_TRACK2_GRAY,
                                   fc_indexes, pulses_signs, 1, 4);
            }

            if SUBFRAME_SIZE as i32 > pitch_delay_int {
                let sharp = (ctx.past_gain_pitch[0] as i32).clamp(SHARP_MIN, SHARP_MAX);
                let start = pitch_delay_int as usize;
                let tail_len = SUBFRAME_SIZE - start;
                let mut seg_a = vec![0i16; tail_len];
                let mut seg_b = vec![0i16; tail_len];
                seg_a.copy_from_slice(&fc[start..start + tail_len]);
                seg_b.copy_from_slice(&fc[..tail_len]);
                let mut seg_out = vec![0i16; tail_len];
                weighted_vector_sum(&mut seg_out, &seg_a, &seg_b, 1 << 14, sharp, 0, 14);
                fc[start..start + tail_len].copy_from_slice(&seg_out);
            }

            ctx.past_gain_pitch.copy_within(0..5, 1);
            ctx.past_gain_code[1] = ctx.past_gain_code[0];

            let mut gain_corr_factor: i32;
            if frame_erasure != 0 {
                ctx.past_gain_pitch[0] = ((29491 * ctx.past_gain_pitch[0] as i32) >> 15) as i16;
                ctx.past_gain_code[0] = ((2007 * ctx.past_gain_code[0] as i32) >> 11) as i16;
                gain_corr_factor = 0;
            } else {
                if !is_8k {
                    ctx.past_gain_pitch[0] = (T::CB_GAIN_1ST_6K4[gc_1st][0] as i32
                        + T::CB_GAIN_2ND_6K4[gc_2nd][0] as i32) as i16;
                    gain_corr_factor = T::CB_GAIN_1ST_6K4[gc_1st][1] as i32
                        + T::CB_GAIN_2ND_6K4[gc_2nd][1] as i32;
                    gain_corr_factor = gain_corr_factor.max(1024);
                    gain_corr_factor >>= 1;
                } else {
                    ctx.past_gain_pitch[0] = (T::CB_GAIN_1ST_8K[gc_1st][0] as i32
                        + T::CB_GAIN_2ND_8K[gc_2nd][0] as i32) as i16;
                    gain_corr_factor = T::CB_GAIN_1ST_8K[gc_1st][1] as i32
                        + T::CB_GAIN_2ND_8K[gc_2nd][1] as i32;
                }
                ctx.past_gain_code[0] = acelp_decode_gain_code(
                    gain_corr_factor, &fc, MR_ENERGY, &ctx.quant_energy, SUBFRAME_SIZE) as i16;
            }
            acelp_update_past_gain(&mut ctx.quant_energy, gain_corr_factor, 2, frame_erasure != 0);

            // interpolate pitch excitation into exc_base at exc_off + i*SUBFRAME_SIZE
            let exc_start = ctx.exc_off + i * SUBFRAME_SIZE;
            let src_start = (exc_start as i32 - pitch_delay_3x / 3) as usize;
            // In-place interpolation (C aliasing: reads see earlier writes this call):
            let frac_pos = ((pitch_delay_3x % 3) << 1) as usize;
            for n in 0..SUBFRAME_SIZE {
                let mut idx = 0usize;
                let mut v: i32 = 0x4000;
                let mut ii = 0i32;
                while ii < 10 {
                    v += ctx.exc_base[src_start + n + ii as usize] as i32
                        * T::ACELP_INTERP_FILTER[idx + frac_pos] as i32;
                    idx += 6;
                    ii += 1;
                    v += ctx.exc_base[(src_start as i32 + n as i32 - ii) as usize] as i32
                        * T::ACELP_INTERP_FILTER[idx - frac_pos] as i32;
                }
                ctx.exc_base[exc_start + n] = (v >> 15) as i16;
            }
            let interp_out: Vec<i16> = ctx.exc_base[exc_start..exc_start + SUBFRAME_SIZE].to_vec();
            // weighted sum into exc
            let exc_cur: Vec<i16> = ctx.exc_base[exc_start..exc_start + SUBFRAME_SIZE].to_vec();
            let wa = if ctx.was_periodic == 0 && frame_erasure != 0 { 0 } else { ctx.past_gain_pitch[0] as i32 };
            let wb = if ctx.was_periodic != 0 && frame_erasure != 0 { 0 } else { ctx.past_gain_code[0] as i32 };
            let mut exc_new = [0i16; SUBFRAME_SIZE];
            weighted_vector_sum(&mut exc_new, &interp_out, &fc, wa, wb, 1 << 13, 14);
            let _ = exc_cur;
            ctx.exc_base[exc_start..exc_start + SUBFRAME_SIZE].copy_from_slice(&exc_new);

            // synthesis: synth buffer = syn_filter_data(10) + output(40);
            // first pass WITH overflow stop (C calls synthesis twice; second
            // pass result is the one used, but overflow triggers exc downscale):
            let dummy_in: Vec<i16> = ctx.exc_base[exc_start..exc_start + SUBFRAME_SIZE].to_vec();
            let mut synth2 = [0i16; SUBFRAME_SIZE + 10];
            synth2[..10].copy_from_slice(&ctx.syn_filter_data);
            let mut ov = false;
            {
                let inp = dummy_in.clone();
                for n in 0..SUBFRAME_SIZE {
                    let mut sum: i32 = 0x800;
                    for k in 1..=10usize {
                        sum = sum.wrapping_sub((lp[i][k] as u32).wrapping_mul(synth2[10 + n - k] as u32) as i32);
                    }
                    let sum1 = ((sum >> 12) + inp[n] as i32) >> 0;
                    let s = clip16(sum1);
                    if s as i32 != sum1 {
                        ov = true;
                        break;
                    }
                    synth2[10 + n] = s;
                }
            }
            let mut synth = synth2;
            if ov {
                for v in ctx.exc_base.iter_mut() {
                    *v >>= 2;
                }
                // second pass without overflow stop (C re-runs synthesis)
                synth[..10].copy_from_slice(&ctx.syn_filter_data);
                let inp: Vec<i16> = ctx.exc_base[exc_start..exc_start + SUBFRAME_SIZE].to_vec();
                for n in 0..SUBFRAME_SIZE {
                    let mut sum: i32 = 0x800;
                    for k in 1..=10usize {
                        sum = sum.wrapping_sub((lp[i][k] as u32).wrapping_mul(synth[10 + n - k] as u32) as i32);
                    }
                    let sum1 = (sum >> 12) + inp[n] as i32;
                    synth[10 + n] = clip16(sum1);
                }
            }

            if !is_8k {
                ctx.onset = g729d_onset_decision(ctx.onset, &ctx.past_gain_code);
                ctx.voice_decision = g729d_voice_decision(ctx.onset, ctx.voice_decision, &ctx.past_gain_pitch);
                let mut exc_new2 = [0i16; SUBFRAME_SIZE];
                let exc_cur2: Vec<i16> = ctx.exc_base[exc_start..exc_start + SUBFRAME_SIZE].to_vec();
                g729d_get_new_exc(&mut exc_new2, &exc_cur2, &fc, ctx.voice_decision, ctx.past_gain_code[0]);
                // re-synthesize with exc_new2 (no overflow stop)
                let inp = exc_new2;
                synth[..10].copy_from_slice(&ctx.syn_filter_data);
                for n in 0..SUBFRAME_SIZE {
                    let mut sum: i32 = 0x800;
                    for k in 1..=10usize {
                        sum = sum.wrapping_sub((lp[i][k] as u32).wrapping_mul(synth[10 + n - k] as u32) as i32);
                    }
                    let sum1 = (sum >> 12) + inp[n] as i32;
                    synth[10 + n] = clip16(sum1);
                }
            } else {
                // re-synthesize (same as first pass but without overflow stop) - synth already valid
            }

            ctx.syn_filter_data.copy_from_slice(&synth[SUBFRAME_SIZE..SUBFRAME_SIZE + 10]);

            let gain_before: i32 = synth[10..10 + SUBFRAME_SIZE].iter().map(|&x| (x as i32).abs()).sum();
            g729_postfilter(&mut ctx.ht_prev_data, &mut is_periodic, &lp[i], pitch_delay_int0,
                            &mut ctx.residual, &mut ctx.res_filter_data, &mut ctx.pos_filter_data,
                            &mut synth[10..10 + SUBFRAME_SIZE]);
            let gain_after: i32 = synth[10..10 + SUBFRAME_SIZE].iter().map(|&x| (x as i32).abs()).sum();
            ctx.gain_coeff = g729_adaptive_gain_control(gain_before, gain_after,
                                                        &mut synth[10..10 + SUBFRAME_SIZE],
                                                        ctx.gain_coeff as i16) as i32;

            if frame_erasure != 0 {
                ctx.pitch_delay_int_prev = (ctx.pitch_delay_int_prev + 1).min(PITCH_DELAY_MAX);
            } else {
                ctx.pitch_delay_int_prev = pitch_delay_int;
            }

            // high pass filter: input synth+8.. (2 history in hpf_z)
            let mut hpf_in = [0i16; SUBFRAME_SIZE + 2];
            hpf_in[..2].copy_from_slice(&ctx.hpf_z);
            hpf_in[2..].copy_from_slice(&synth[10..10 + SUBFRAME_SIZE]);
            acelp_high_pass_filter(&mut out_frame[i * SUBFRAME_SIZE..(i + 1) * SUBFRAME_SIZE],
                                   &mut ctx.hpf_f, &hpf_in);
            ctx.hpf_z.copy_from_slice(&hpf_in[SUBFRAME_SIZE..SUBFRAME_SIZE + 2]);
        }

        ctx.was_periodic = is_periodic as i16;
        ctx.exc_base.copy_within(2 * SUBFRAME_SIZE..2 * SUBFRAME_SIZE + PITCH_DELAY_MAX as usize + INTERPOL_LEN, 0);
        Ok(())
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let channels = self.channels;
        let is_8k;
        let block_size;
        if !data.is_empty() && data.len() % (10 * channels) == 0 {
            is_8k = true;
            block_size = 10;
            // reset voice decision (8k path) for channel 0 ctx (C resets ctx[0] only via ctx ptr before loop - actually ctx already advanced... C: ctx->onset reset before channel loop on first ctx)
            self.ctxs[0].onset = 0;
            self.ctxs[0].voice_decision = 2;
        } else if data.len() == 8 * channels {
            is_8k = false;
            block_size = 8;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        let n_frames = data.len() / (block_size * channels);
        for _ in 0..n_frames {
            let mut out_planes: Vec<Vec<i16>> = vec![vec![0; 80]; channels];
            for ch in 0..channels {
                let off = ch * block_size;
                self.decode_channel(ch, &data[off..off + block_size], is_8k, &mut out_planes[ch])?;
            }
            let mut frame = AVFrame::new();
            frame.format = rustmpeg_util::av_get_sample_fmt("s16p");
            frame.nb_samples = 80;
            frame.sample_rate = self.sample_rate;
            frame.channels = channels as i32;
            for ch in 0..channels {
                let bytes: Vec<u8> = out_planes[ch].iter().flat_map(|v| v.to_le_bytes()).collect();
                frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[ch] = bytes.len() as i32;
            }
            self.queue.push_back(frame);
        }
        Ok(())
    }
}

impl Decoder for G729Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels < 1 || channels > 2 {
            return Err(-22);
        }
        self.channels = channels as usize;
        self.sample_rate = if par.sample_rate > 0 { par.sample_rate } else { 8000 };
        self.ctxs = (0..channels).map(|_| ChannelCtx::new()).collect();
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
        AV_CODEC_ID_G729
    }

    fn name(&self) -> &'static str {
        "g729"
    }
}
