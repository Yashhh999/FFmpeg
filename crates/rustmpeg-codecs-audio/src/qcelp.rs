//! QCELP decoder (qcelpdec.c), clean-room port. Float arithmetic throughout.

use crate::qcelp_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QCELP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// qcelp_packet_rate
const I_F_Q: i32 = -1;
const SILENCE: i32 = 0;
const RATE_OCTAVE: i32 = 1;
const RATE_QUARTER: i32 = 2;
const RATE_HALF: i32 = 3;
const RATE_FULL: i32 = 4;

const LSP_SPREAD: f32 = 0.02;
const LSP_OCTAVE_PRED: f32 = 29.0 / 32.0;
const RATE_FULL_RATIO: f32 = 0.01;
const RATE_HALF_RATIO: f32 = 0.5;
const SQRT1887: f32 = 1.373681186;
const BW_EXP: f64 = 0.9883;

#[derive(Clone, Default)]
struct QcelpFrame {
    cbsign: [u8; 16],
    cbgain: [u8; 16],
    cindex: [u8; 16],
    plag: [u8; 4],
    pfrac: [u8; 4],
    pgain: [u8; 4],
    lspv: [u8; 10],
    reserved: u8,
}

impl QcelpFrame {
    fn set_field(&mut self, fid: u8, bitpos: u8, val: u32) {
        let v = (val << bitpos) as u8;
        match fid {
            0..=15 => self.cbsign[fid as usize] |= v,
            16..=31 => self.cbgain[(fid - 16) as usize] |= v,
            32..=47 => self.cindex[(fid - 32) as usize] |= v,
            48..=51 => self.plag[(fid - 48) as usize] |= v,
            52..=55 => self.pfrac[(fid - 52) as usize] |= v,
            56..=59 => self.pgain[(fid - 56) as usize] |= v,
            60..=69 => self.lspv[(fid - 60) as usize] |= v,
            70 => self.reserved |= v,
            _ => {}
        }
    }
}

struct QcelpState {
    bitrate: i32,
    frame: QcelpFrame,
    erasure_count: u8,
    octave_count: u8,
    prev_lspf: [f32; 10],
    predictor_lspf: [f32; 10],
    pitch_synthesis_filter_mem: [f32; 303],
    pitch_pre_filter_mem: [f32; 303],
    rnd_fir_filter_mem: [f32; 180],
    formant_mem: [f32; 170],
    last_codebook_gain: f32,
    prev_g1: [i32; 2],
    prev_bitrate: i32,
    pitch_gain: [f32; 4],
    pitch_lag: [u8; 4],
    first16bits: u16,
    warned: bool,
    postfilter_synth_mem: [f32; 10],
    postfilter_agc_mem: f32,
    postfilter_tilt_mem: f32,
}

fn buf_size2bitrate(buf_size: usize) -> i32 {
    match buf_size {
        35 => RATE_FULL,
        17 => RATE_HALF,
        8 => RATE_QUARTER,
        4 => RATE_OCTAVE,
        1 => SILENCE,
        _ => I_F_Q,
    }
}

fn determine_bitrate(st: &mut QcelpState, buf: &[u8]) -> (i32, usize) {
    let mut bitrate = buf_size2bitrate(buf.len());
    if bitrate >= 0 {
        if bitrate > buf[0] as i32 {
            if !st.warned {
                st.warned = true;
            }
            bitrate = buf[0] as i32;
        } else if bitrate < buf[0] as i32 {
            return (I_F_Q, 0);
        }
        (bitrate, 1)
    } else if buf_size2bitrate(buf.len() + 1) >= 0 {
        (buf_size2bitrate(buf.len() + 1), 0)
    } else {
        (I_F_Q, 0)
    }
}

fn decode_lspf(st: &mut QcelpState, lspf: &mut [f32; 10]) -> Result<(), ()> {
    if st.bitrate == RATE_OCTAVE || st.bitrate == I_F_Q {
        let predictors: [f32; 10] = if st.prev_bitrate != RATE_OCTAVE && st.prev_bitrate != I_F_Q {
            st.prev_lspf
        } else {
            st.predictor_lspf
        };
        let smooth;
        if st.bitrate == RATE_OCTAVE {
            st.octave_count = st.octave_count.wrapping_add(1);
            for i in 0..10 {
                let sign = if st.frame.lspv[i] != 0 { LSP_SPREAD } else { -LSP_SPREAD };
                let v = sign + predictors[i] * LSP_OCTAVE_PRED
                    + (i as f32 + 1.0) * ((1.0 - LSP_OCTAVE_PRED) / 11.0);
                st.predictor_lspf[i] = v;
                lspf[i] = v;
            }
            smooth = if st.octave_count < 10 { 0.875 } else { 0.1 };
        } else {
            let mut erasure_coeff = LSP_OCTAVE_PRED;
            if st.erasure_count > 1 {
                erasure_coeff *= if st.erasure_count < 4 { 0.9 } else { 0.7 };
            }
            for i in 0..10 {
                let v = (i as f32 + 1.0) * (1.0 - erasure_coeff) / 11.0
                    + erasure_coeff * predictors[i];
                st.predictor_lspf[i] = v;
                lspf[i] = v;
            }
            smooth = 0.125;
        }
        lspf[0] = lspf[0].max(LSP_SPREAD);
        for i in 1..10 {
            lspf[i] = lspf[i].max(lspf[i - 1] + LSP_SPREAD);
        }
        lspf[9] = lspf[9].min(1.0 - LSP_SPREAD);
        for i in (0..9).rev() {
            lspf[i] = lspf[i].min(lspf[i + 1] - LSP_SPREAD);
        }
        for i in 0..10 {
            lspf[i] = smooth * lspf[i] + (1.0 - smooth) * st.prev_lspf[i];
        }
    } else {
        st.octave_count = 0;
        let mut tmp = 0.0f32;
        for i in 0..5 {
            let row = match i {
                0 => T::LSPVQ1[st.frame.lspv[i] as usize],
                1 => T::LSPVQ2[st.frame.lspv[i] as usize],
                2 => T::LSPVQ3[st.frame.lspv[i] as usize],
                3 => T::LSPVQ4[st.frame.lspv[i] as usize],
                _ => T::LSPVQ5[st.frame.lspv[i] as usize],
            };
            tmp += row[0] as f32 * 0.0001;
            lspf[2 * i] = tmp;
            tmp += row[1] as f32 * 0.0001;
            lspf[2 * i + 1] = tmp;
        }
        if st.bitrate == RATE_QUARTER {
            if lspf[9] <= 0.70 || lspf[9] >= 0.97 {
                return Err(());
            }
            for i in 3..10 {
                if (lspf[i] - lspf[i - 2]).abs() < 0.08 {
                    return Err(());
                }
            }
        } else {
            if lspf[9] <= 0.66 || lspf[9] >= 0.985 {
                return Err(());
            }
            for i in 4..10 {
                if (lspf[i] - lspf[i - 4]).abs() < 0.0931 {
                    return Err(());
                }
            }
        }
    }
    Ok(())
}

fn decode_gain_and_index(st: &mut QcelpState, gain: &mut [f32; 16]) {
    if st.bitrate >= RATE_QUARTER {
        let subframes_count = match st.bitrate {
            RATE_FULL => 16,
            RATE_HALF => 4,
            _ => 5,
        };
        let mut g1 = [0i32; 16];
        let mut i = 0usize;
        while i < subframes_count {
            g1[i] = 4 * st.frame.cbgain[i] as i32;
            if st.bitrate == RATE_FULL && ((i + 1) & 3) == 0 {
                let avg = (g1[i - 1] + g1[i - 2] + g1[i - 3]) / 3 - 6;
                g1[i] += avg.clamp(0, 32);
            }
            gain[i] = T::G12GA[g1[i] as usize];
            if st.frame.cbsign[i] != 0 {
                gain[i] = -gain[i];
                st.frame.cindex[i] = st.frame.cindex[i].wrapping_sub(89) & 127;
            }
            i += 1;
        }
        st.prev_g1[0] = g1[i - 2];
        st.prev_g1[1] = g1[i - 1];
        st.last_codebook_gain = T::G12GA[g1[i - 1] as usize];
        if st.bitrate == RATE_QUARTER {
            gain[7] = gain[4];
            gain[6] = 0.4 * gain[3] + 0.6 * gain[4];
            gain[5] = gain[3];
            gain[4] = 0.8 * gain[2] + 0.2 * gain[3];
            gain[3] = 0.2 * gain[1] + 0.8 * gain[2];
            gain[2] = gain[1];
            gain[1] = 0.6 * gain[0] + 0.4 * gain[1];
        }
    } else if st.bitrate != SILENCE {
        let (g10, subframes_count) = if st.bitrate == RATE_OCTAVE {
            let v = 2 * st.frame.cbgain[0] as i32
                + (((st.prev_g1[0] + st.prev_g1[1]) / 2 - 5).clamp(0, 54));
            (v, 8usize)
        } else {
            let mut v = st.prev_g1[1];
            match st.erasure_count {
                1 => {}
                2 => v -= 1,
                3 => v -= 2,
                _ => v -= 6,
            }
            if v < 0 {
                v = 0;
            }
            (v, 4usize)
        };
        let slope = 0.5 * (T::G12GA[g10 as usize] - st.last_codebook_gain) / subframes_count as f32;
        for i in 1..=subframes_count {
            gain[i - 1] = st.last_codebook_gain + slope * i as f32;
        }
        st.last_codebook_gain = gain[subframes_count - 1];
        st.prev_g1[0] = st.prev_g1[1];
        st.prev_g1[1] = g10;
    }
}

fn codebook_sanity_quarter(cbgain: &[u8; 16]) -> bool {
    let mut prev_diff = 0i32;
    for i in 1..5 {
        let diff = cbgain[i] as i32 - cbgain[i - 1] as i32;
        if diff.abs() > 10 {
            return true;
        } else if (diff - prev_diff).abs() > 12 {
            return true;
        }
        prev_diff = diff;
    }
    false
}

fn compute_svector(st: &mut QcelpState, gain: &[f32; 16], cdn: &mut [f32; 160]) {
    match st.bitrate {
        RATE_FULL => {
            let mut o = 0usize;
            for i in 0..16 {
                let tmp_gain = gain[i] * RATE_FULL_RATIO;
                let mut cindex = (-(st.frame.cindex[i] as i32)) as u16;
                for _ in 0..10 {
                    cdn[o] = tmp_gain * T::RATE_FULL_CODEBOOK[(cindex & 127) as usize] as f32;
                    o += 1;
                    cindex = cindex.wrapping_add(1);
                }
            }
        }
        RATE_HALF => {
            let mut o = 0usize;
            for i in 0..4 {
                let tmp_gain = gain[i] * RATE_HALF_RATIO;
                let mut cindex = (-(st.frame.cindex[i] as i32)) as u16;
                for _ in 0..40 {
                    cdn[o] = tmp_gain * T::RATE_HALF_CODEBOOK[(cindex & 127) as usize] as f32;
                    o += 1;
                    cindex = cindex.wrapping_add(1);
                }
            }
        }
        RATE_QUARTER => {
            let mut cbseed: u16 = ((0x0003 & st.frame.lspv[4]) as u16) << 14
                | ((0x003F & st.frame.lspv[3]) as u16) << 8
                | ((0x0060 & st.frame.lspv[2]) as u16) << 1
                | ((0x0007 & st.frame.lspv[1]) as u16) << 3
                | (((0x0038 & st.frame.lspv[0]) as u16) >> 3);
            let mut rnd_off = 20usize;
            let mut o = 0usize;
            for i in 0..8 {
                let tmp_gain = gain[i] * (SQRT1887 / 32768.0);
                for _ in 0..20 {
                    cbseed = (521u32 * cbseed as u32 + 259) as u16;
                    st.rnd_fir_filter_mem[rnd_off] = (cbseed as i16) as f32;
                    let mut fir = 0.0f32;
                    for j in 0..10 {
                        fir += T::RND_FIR_COEFS[j] as f32
                            * (st.rnd_fir_filter_mem[rnd_off - j]
                                + st.rnd_fir_filter_mem[rnd_off - 20 + j]);
                    }
                    fir += T::RND_FIR_COEFS[10] as f32 * st.rnd_fir_filter_mem[rnd_off - 10];
                    cdn[o] = tmp_gain * fir;
                    o += 1;
                    rnd_off += 1;
                }
            }
            st.rnd_fir_filter_mem.copy_within(160..180, 0);
        }
        RATE_OCTAVE => {
            let mut cbseed = st.first16bits;
            let mut o = 0usize;
            for i in 0..8 {
                let tmp_gain = gain[i] * (SQRT1887 / 32768.0);
                for _ in 0..20 {
                    cbseed = (521u32 * cbseed as u32 + 259) as u16;
                    cdn[o] = tmp_gain * (cbseed as i16) as f32;
                    o += 1;
                }
            }
        }
        I_F_Q => {
            let mut cbseed: i32 = -44;
            let mut o = 0usize;
            for i in 0..4 {
                let tmp_gain = gain[i] * RATE_FULL_RATIO;
                for _ in 0..40 {
                    cdn[o] = tmp_gain * T::RATE_FULL_CODEBOOK[(cbseed & 127) as usize] as f32;
                    o += 1;
                    cbseed += 1;
                }
            }
        }
        _ => {
            cdn.fill(0.0);
        }
    }
}

fn apply_gain_ctrl(v_out: &mut [f32; 160], v_ref: &[f32; 160], v_in: &[f32; 160]) {
    for i in (0..160).step_by(40) {
        let res: f32 = v_ref[i..i + 40].iter().map(|x| x * x).sum();
        let ss: f32 = v_in[i..i + 40].iter().map(|x| x * x).sum();
        let scale = if ss != 0.0 { (res / ss).sqrt() } else { 1.0 };
        for j in 0..40 {
            v_out[i + j] = v_in[i + j] * scale;
        }
    }
}

fn do_pitchfilter(memory: &mut [f32; 303], v_in: &[f32; 160], gain: &[f32; 4],
                  lag: &[u8; 4], pfrac: &[u8; 4]) -> [f32; 160] {
    let mut v_out_full = [0f32; 160];
    // memory layout: [143 history][160 out]; returns memory+143 after memmove at end
    let mut v_in_off = 0usize;
    for i in 0..4 {
        let out_off = 143 + 40 * i;
        if gain[i] != 0.0 {
            let mut v_lag = (143 + 40 * i) as i32 - lag[i] as i32;
            for n in 0..40 {
                let lagged = if pfrac[i] != 0 {
                    let mut s = 0.0f32;
                    for j in 0..4i32 {
                        s += T::HAMMSINC_TABLE[j as usize]
                            * (memory[(v_lag + j - 4) as usize] + memory[(v_lag + 3 - j) as usize]);
                    }
                    s
                } else {
                    memory[v_lag as usize]
                };
                memory[out_off + n] = v_in[v_in_off + n] + gain[i] * lagged;
                v_lag += 1;
            }
        } else {
            memory[out_off..out_off + 40].copy_from_slice(&v_in[v_in_off..v_in_off + 40]);
        }
        v_in_off += 40;
    }
    v_out_full.copy_from_slice(&memory[143..143 + 160]);
    memory.copy_within(160..160 + 143, 0);
    v_out_full
}

fn apply_pitch_filters(st: &mut QcelpState, cdn: &mut [f32; 160]) {
    if st.bitrate >= RATE_HALF || st.bitrate == SILENCE
        || (st.bitrate == I_F_Q && st.prev_bitrate >= RATE_HALF) {
        if st.bitrate >= RATE_HALF {
            for i in 0..4 {
                st.pitch_gain[i] = if st.frame.plag[i] != 0 {
                    (st.frame.pgain[i] as f32 + 1.0) * 0.25
                } else {
                    0.0
                };
                st.pitch_lag[i] = st.frame.plag[i] + 16;
            }
        } else {
            let max_pitch_gain;
            if st.bitrate == I_F_Q {
                max_pitch_gain = if st.erasure_count < 3 {
                    0.9 - 0.3 * (st.erasure_count as f32 - 1.0)
                } else {
                    0.0
                };
            } else {
                max_pitch_gain = 1.0;
            }
            for i in 0..4 {
                st.pitch_gain[i] = st.pitch_gain[i].min(max_pitch_gain);
            }
            st.frame.pfrac = [0; 4];
        }
        let v_synth = do_pitchfilter(&mut st.pitch_synthesis_filter_mem, cdn,
                                     &st.pitch_gain.clone(), &st.pitch_lag, &st.frame.pfrac);
        for i in 0..4 {
            st.pitch_gain[i] = 0.5 * st.pitch_gain[i].min(1.0);
        }
        let v_pre = do_pitchfilter(&mut st.pitch_pre_filter_mem, &v_synth,
                                   &st.pitch_gain.clone(), &st.pitch_lag, &st.frame.pfrac);
        apply_gain_ctrl(cdn, &v_synth, &v_pre);
    } else {
        st.pitch_synthesis_filter_mem[..143].copy_from_slice(&cdn[17..17 + 143]);
        st.pitch_pre_filter_mem[..143].copy_from_slice(&cdn[17..17 + 143]);
        st.pitch_gain = [0.0; 4];
        st.pitch_lag = [0; 4];
    }
}

fn lsp2polyf(lsp: &[f64], f: &mut [f64; 6], half: usize) {
    f[0] = 1.0;
    f[1] = -2.0 * lsp[0];
    // C: lsp -= 2 then indexes lsp[2i] -> original lsp[2i-2]
    for i in 2..=half {
        let val = -2.0 * lsp[2 * i - 2];
        f[i] = val * f[i - 1] + 2.0 * f[i - 2];
        for j in (2..i).rev() {
            f[j] += f[j - 1] * val + f[j - 2];
        }
        f[1] += val;
    }
}

fn lspd2lpc(lsp: &[f64; 10], lpc: &mut [f32; 10], half: usize) {
    let mut pa = [0f64; 6];
    let mut qa = [0f64; 6];
    lsp2polyf(lsp, &mut pa, half);
    lsp2polyf(&lsp[1..], &mut qa, half);
    // C: while (lp_half_order--) with body seeing half-1 ..= 0
    for h in (0..half as i32).rev() {
        let paf = pa[h as usize + 1] + pa[h as usize];
        let qaf = qa[h as usize + 1] - qa[h as usize];
        lpc[h as usize] = (0.5 * (paf + qaf)) as f32;
        // lpc2[-h] where lpc2 = lpc + (half<<1) - 1 = lpc + 9
        let idx = (9 - h) as usize;
        lpc[idx] = (0.5 * (paf - qaf)) as f32;
    }
}

fn lspf2lpc(lspf: &[f32; 10], lpc: &mut [f32; 10]) {
    let mut lsp = [0f64; 10];
    for i in 0..10 {
        lsp[i] = (std::f64::consts::PI * lspf[i] as f64).cos();
    }
    lspd2lpc(&lsp, lpc, 5);
    let mut coeff = BW_EXP;
    for i in 0..10 {
        lpc[i] = (lpc[i] as f64 * coeff) as f32;
        coeff *= BW_EXP;
    }
}

fn interpolate_lpc(st: &QcelpState, curr_lspf: &[f32; 10], lpc: &mut [f32; 10], subframe_num: usize) {
    let weight: f32;
    if st.bitrate >= RATE_QUARTER {
        weight = 0.25 * (subframe_num as f32 + 1.0);
    } else if st.bitrate == RATE_OCTAVE && subframe_num == 0 {
        weight = 0.625;
    } else {
        weight = 1.0;
    }
    if weight != 1.0 {
        let mut il = [0f32; 10];
        for i in 0..10 {
            il[i] = weight * curr_lspf[i] + (1.0 - weight) * st.prev_lspf[i];
        }
        lspf2lpc(&il, lpc);
    } else if st.bitrate >= RATE_QUARTER || (st.bitrate == I_F_Q && subframe_num == 0) {
        lspf2lpc(curr_lspf, lpc);
    } else if st.bitrate == SILENCE && subframe_num == 0 {
        lspf2lpc(&st.prev_lspf, lpc);
    }
    // else: lpc left unchanged (C leaves previous values) - caller passes reused buffer;
    // we must preserve: handled by caller initializing lpc to previous subframe values.
}

// ff_celp_lp_synthesis_filterf (unrolled #else path from celp_filters.c), in-place on buf[start..]
fn lp_synthesis_filterf(buf: &mut [f32], start: usize, coeffs: &[f32; 10], input: &[f32]) {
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
    while n <= length - 4 {
        let mut tmp0;
        let mut tmp1;
        let mut tmp2;
        let mut val;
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
        val = coeffs[3];
        out0 -= val * old0;
        out1 -= val * old1;
        out2 -= val * old2;
        out3 -= val * old3;
        let mut i = 5usize;
        while i < 10 {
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
        tmp0 = out0;
        tmp1 = out1;
        tmp2 = out2;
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
        n += 4;
        let _ = (&mut a, &mut b, &mut c);
    }
    while n < length {
        let mut s = input[n];
        for i in 1..=10 {
            s -= coeffs[i - 1] * buf[start + n - i];
        }
        buf[start + n] = s;
        n += 1;
    }
}

fn lp_zero_synthesis_filterf(out: &mut [f32; 160], coeffs: &[f32; 10], input_hist: &[f32]) {
    // input_hist has 10 history samples before the 160
    for n in 0..160 {
        let mut s = input_hist[n + 10];
        for i in 1..=10 {
            s += coeffs[i - 1] * input_hist[n + 10 - i];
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

fn postfilter(st: &mut QcelpState, samples: &mut [f32; 160], lpc: &[f32; 10]) {
    const POW775: [f32; 10] = [
        0.775000, 0.600625, 0.465484, 0.360750, 0.279582,
        0.216676, 0.167924, 0.130141, 0.100859, 0.078166,
    ];
    const POW625: [f32; 10] = [
        0.625000, 0.390625, 0.244141, 0.152588, 0.095367,
        0.059605, 0.037253, 0.023283, 0.014552, 0.009095,
    ];
    let mut lpc_s = [0f32; 10];
    let mut lpc_p = [0f32; 10];
    for n in 0..10 {
        lpc_s[n] = lpc[n] * POW625[n];
        lpc_p[n] = lpc[n] * POW775[n];
    }
    let mut zero_out = [0f32; 160];
    lp_zero_synthesis_filterf(&mut zero_out, &lpc_s, &st.formant_mem[..170].to_vec());
    let mut pole_out = [0f32; 170];
    pole_out[..10].copy_from_slice(&st.postfilter_synth_mem);
    lp_synthesis_filterf(&mut pole_out, 10, &lpc_p, &zero_out);
    st.postfilter_synth_mem.copy_from_slice(&pole_out[160..170]);
    tilt_compensation(&mut st.postfilter_tilt_mem, 0.3, &mut pole_out[10..170]);
    let energ: f32 = st.formant_mem[10..170].iter().map(|x| x * x).sum();
    let inp: Vec<f32> = pole_out[10..170].to_vec();
    adaptive_gain_control(samples, &inp, energ, 0.9375, &mut st.postfilter_agc_mem);
}

pub struct QcelpDecoder {
    st: Option<QcelpState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for QcelpDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl QcelpDecoder {
    pub fn new() -> Self {
        QcelpDecoder { st: None, queue: VecDeque::new(), flushed: false }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<(), i32> {
        let st = self.st.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let (bitrate, hdr) = determine_bitrate(st, data);
        st.bitrate = bitrate;
        let buf = &data[hdr..];
        let mut erasure = false;
        if bitrate == I_F_Q {
            erasure = true;
        }
        if bitrate == RATE_OCTAVE {
            let v = u16::from_be_bytes([buf[0], buf[1]]);
            st.first16bits = v;
            if v == 0xFFFF {
                erasure = true;
            }
        }
        if bitrate > SILENCE && !erasure {
            let bitmaps: &[(u8, u8, u8)] = match bitrate {
                RATE_FULL => T::BITMAP_FULL,
                RATE_HALF => T::BITMAP_HALF,
                RATE_QUARTER => T::BITMAP_QUARTER,
                _ => T::BITMAP_OCTAVE,
            };
            let mut gb = GetBitContext::init_get_bits(buf);
            st.frame = QcelpFrame::default();
            for &(fid, pos, ln) in bitmaps {
                let v = gb.get_bits(ln as i32);
                st.frame.set_field(fid, pos, v);
            }
            if st.frame.reserved != 0 {
                erasure = true;
            }
            if erasure == false && bitrate == RATE_QUARTER
                && codebook_sanity_quarter(&st.frame.cbgain) {
                erasure = true;
            }
            if !erasure && bitrate >= RATE_HALF {
                for i in 0..4 {
                    if st.frame.pfrac[i] != 0 && st.frame.plag[i] >= 124 {
                        erasure = true;
                    }
                }
            }
        }

        let mut gain = [0f32; 16];
        let mut cdn = [0f32; 160];
        let mut quantized_lspf = [0f32; 10];

        if !erasure {
            decode_gain_and_index(st, &mut gain);
            compute_svector(st, &gain, &mut cdn);
            if decode_lspf(st, &mut quantized_lspf).is_err() {
                erasure = true;
            }
            if !erasure {
                apply_pitch_filters(st, &mut cdn);
            }
        }
        if erasure {
            st.bitrate = I_F_Q;
            st.erasure_count = st.erasure_count.wrapping_add(1);
            decode_gain_and_index(st, &mut gain);
            compute_svector(st, &gain, &mut cdn);
            let _ = decode_lspf(st, &mut quantized_lspf);
            apply_pitch_filters(st, &mut cdn);
        } else {
            st.erasure_count = 0;
        }

        // formant synthesis with interpolated LPC
        let mut lpc = [0f32; 10];
        for i in 0..4 {
            interpolate_lpc(st, &quantized_lspf, &mut lpc, i);
            let inp: Vec<f32> = cdn[i * 40..i * 40 + 40].to_vec();
            lp_synthesis_filterf(&mut st.formant_mem, 10 + i * 40, &lpc, &inp);
        }

        postfilter(st, &mut cdn, &lpc);

        st.formant_mem.copy_within(160..170, 0);
        st.prev_lspf = quantized_lspf;
        st.prev_bitrate = st.bitrate;

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("flt");
        frame.nb_samples = 160;
        frame.channels = 1;
        frame.sample_rate = 8000;
        let bytes: Vec<u8> = cdn.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for QcelpDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let mut prev_lspf = [0f32; 10];
        for i in 0..10 {
            prev_lspf[i] = (i as f32 + 1.0) / 11.0;
        }
        self.st = Some(QcelpState {
            bitrate: 0,
            frame: QcelpFrame::default(),
            erasure_count: 0,
            octave_count: 0,
            prev_lspf,
            predictor_lspf: [0.0; 10],
            pitch_synthesis_filter_mem: [0.0; 303],
            pitch_pre_filter_mem: [0.0; 303],
            rnd_fir_filter_mem: [0.0; 180],
            formant_mem: [0.0; 170],
            last_codebook_gain: 0.0,
            prev_g1: [0; 2],
            prev_bitrate: 0,
            pitch_gain: [0.0; 4],
            pitch_lag: [0; 4],
            first16bits: 0,
            warned: false,
            postfilter_synth_mem: [0.0; 10],
            postfilter_agc_mem: 0.0,
            postfilter_tilt_mem: 0.0,
        });
        let _ = par;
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
        AV_CODEC_ID_QCELP
    }

    fn name(&self) -> &'static str {
        "qcelp"
    }
}
