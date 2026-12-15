//! G.723.1 decoder (g723_1dec.c + helpers from g723_1.c), clean-room port.
//! Fixed-point integer throughout; sample-exact expected.

use crate::g723_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G723_1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SUBFRAMES: usize = 4;
const SUBFRAME_LEN: usize = 60;
const FRAME_LEN: usize = 240;
const LPC_ORDER: usize = 10;
const PITCH_MIN: i32 = 18;
const PITCH_MAX: i32 = 145;
const PITCH_ORDER: usize = 5;
const GRID_SIZE: usize = 2;
const PULSE_MAX: usize = 6;
const GAIN_LEVELS: usize = 24;

const ACTIVE_FRAME: i32 = 0;
const SID_FRAME: i32 = 1;
const UNTRANSMITTED_FRAME: i32 = 2;
const RATE_6300: i32 = 0;
const RATE_5300: i32 = 1;

const PPF_GAIN_WEIGHT: [i32; 2] = [0x1800, 0x2000];
const CNG_ADAPTIVE_CB_LAG: [i32; 4] = [1, 0, 1, 3];
const CNG_FILT: [i32; 4] = [273, 998, 499, 333];
const CNG_BSEG: [i32; 3] = [2048, 18432, 231233];
const MAX_POS: [i32; 4] = [593775, 142506, 593775, 142506];
const PULSES_PER_SUBFRAME: [usize; 4] = [6, 5, 6, 5];
const POSTFILTER_TBL: [[i32; 10]; 2] = [
    [21299, 13844, 8999, 5849, 3802, 2471, 1606, 1044, 679, 441],
    [24576, 18432, 13824, 10368, 7776, 5832, 4374, 3281, 2460, 1845],
];
const FRAME_SIZE_TAB: [usize; 4] = [24, 20, 4, 1];

const PITCH_CONTRIB: [i16; 340] = [
    60, 0, 0, 2489, 60, 0, 0, 5217, 1, 6171, 0, 3953, 0, 10364, 1, 9357,
    -1, 8843, 1, 9396, 0, 5794, -1, 10816, 2, 11606, -2, 12072, 0, 8616, 1, 12170,
    0, 14440, 0, 7787, -1, 13721, 0, 18205, 0, 14471, 0, 15807, 1, 15275, 0, 13480,
    -1, 18375, -1, 0, 1, 11194, -1, 13010, 1, 18836, -2, 20354, 1, 16233, -1, 0,
    60, 0, 0, 12130, 0, 13385, 1, 17834, 1, 20875, 0, 21996, 1, 0, 1, 18277,
    -1, 21321, 1, 13738, -1, 19094, -1, 20387, -1, 0, 0, 21008, 60, 0, -2, 22807,
    0, 15900, 1, 0, 0, 17989, -1, 22259, 1, 24395, 1, 23138, 0, 23948, 1, 22997,
    2, 22604, -1, 25942, 0, 26246, 1, 25321, 0, 26423, 0, 24061, 0, 27247, 60, 0,
    -1, 25572, 1, 23918, 1, 25930, 2, 26408, -1, 19049, 1, 27357, -1, 24538, 60, 0,
    -1, 25093, 0, 28549, 1, 0, 0, 22793, -1, 25659, 0, 29377, 0, 30276, 0, 26198,
    1, 22521, -1, 28919, 0, 27384, 1, 30162, -1, 0, 0, 24237, -1, 30062, 0, 21763,
    1, 30917, 60, 0, 0, 31284, 0, 29433, 1, 26821, 1, 28655, 0, 31327, 2, 30799,
    1, 31389, 0, 32322, 1, 31760, -2, 31830, 0, 26936, -1, 31180, 1, 30875, 0, 27873,
    -1, 30429, 1, 31050, 0, 0, 0, 31912, 1, 31611, 0, 31565, 0, 25557, 0, 31357,
    60, 0, 1, 29536, 1, 28985, -1, 26984, -1, 31587, 2, 30836, -2, 31133, 0, 30243,
    -1, 30742, -1, 32090, 60, 0, 2, 30902, 60, 0, 0, 30027, 0, 29042, 60, 0,
    0, 31756, 0, 24553, 0, 25636, -2, 30501, 60, 0, -1, 29617, 0, 30649, 60, 0,
    0, 29274, 2, 30415, 0, 27480, 0, 31213, -1, 28147, 0, 30600, 1, 31652, 2, 29068,
    60, 0, 1, 28571, 1, 28730, 1, 31422, 0, 28257, 0, 24797, 60, 0, 0, 0,
    60, 0, 0, 22105, 0, 27852, 60, 0, 60, 0, -1, 24214, 0, 24642, 0, 23305,
    60, 0, 60, 0, 1, 22883, 0, 21601, 60, 0, 2, 25650, 60, 0, -2, 31253,
    -2, 25144, 0, 17998,
];

#[derive(Clone, Default)]
struct Subframe {
    ad_cb_lag: i32,
    ad_cb_gain: i32,
    dirac_train: i32,
    pulse_sign: i32,
    grid_index: i32,
    amp_index: i32,
    pulse_pos: i32,
}

#[derive(Clone, Copy, Default)]
struct PpfParam {
    index: i32,
    opt_gain: i16,
    sc_gain: i16,
}

#[derive(Clone)]
struct ChannelCtx {
    subframe: [Subframe; 4],
    cur_frame_type: i32,
    past_frame_type: i32,
    cur_rate: i32,
    lsp_index: [u8; 3],
    pitch_lag: [i32; 2],
    erased_frames: i32,
    prev_lsp: [i16; LPC_ORDER],
    sid_lsp: [i16; LPC_ORDER],
    prev_excitation: [i16; PITCH_MAX as usize],
    excitation: Vec<i16>,
    synth_mem: [i16; LPC_ORDER],
    fir_mem: [i16; LPC_ORDER],
    iir_mem: [i32; LPC_ORDER],
    random_seed: i32,
    cng_random_seed: i32,
    interp_index: i32,
    interp_gain: i32,
    sid_gain: i32,
    cur_gain: i32,
    reflection_coef: i32,
    pf_gain: i32,
    audio: Vec<i16>,
}

impl ChannelCtx {
    fn new() -> Self {
        let mut c = ChannelCtx {
            subframe: [Subframe::default(), Subframe::default(), Subframe::default(), Subframe::default()],
            cur_frame_type: ACTIVE_FRAME,
            past_frame_type: SID_FRAME,
            cur_rate: RATE_6300,
            lsp_index: [0; 3],
            pitch_lag: [0; 2],
            erased_frames: 0,
            prev_lsp: T::DC_LSP,
            sid_lsp: T::DC_LSP,
            prev_excitation: [0; PITCH_MAX as usize],
            excitation: vec![0; PITCH_MAX as usize + FRAME_LEN + 4],
            synth_mem: [0; LPC_ORDER],
            fir_mem: [0; LPC_ORDER],
            iir_mem: [0; LPC_ORDER],
            random_seed: 0,
            cng_random_seed: 12345,
            interp_index: 0,
            interp_gain: 0,
            sid_gain: 0,
            cur_gain: 0,
            reflection_coef: 0,
            pf_gain: 1 << 12,
            audio: vec![0; FRAME_LEN + LPC_ORDER + PITCH_MAX as usize + 4],
        };
        let _ = &mut c;
        c
    }
}

fn sat_add32(a: i32, b: i32) -> i32 {
    (a as i64 + b as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
fn sat_dadd32(a: i32, b: i32) -> i32 {
    sat_add32(a, b)
}
fn clipi16(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}
fn clipl32(v: i64) -> i32 {
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}
fn log2_u32(v: u32) -> i32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() as i32 }
}
fn isqrt64(v: u64) -> u64 {
    // ff_sqrt: integer square root (floor)
    if v == 0 {
        return 0;
    }
    let mut r = 1u64 << ((64 - v.leading_zeros()) / 2 + 1);
    loop {
        let y = (r + v / r) >> 1;
        if y >= r {
            break;
        }
        r = y;
    }
    while (r + 1) * (r + 1) <= v {
        r += 1;
    }
    while r * r > v {
        r -= 1;
    }
    r
}
fn square_root(val: u32) -> i16 {
    ((isqrt64((val as u64) << 1) >> 1) & !1) as i16
}
fn dot_product_i64(a: &[i16], b: &[i16]) -> i64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x as i64 * y as i64).sum()
}
fn g723_dot(a: &[i16], b: &[i16]) -> i32 {
    let s = dot_product_i64(a, b) as i32; // C: int sum = ff_dot_product (truncates i64->int)
    sat_add32(s, s)
}
fn mul16(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b)
}
fn mull2(a: i32, b: i32) -> i32 {
    // ((((a) >> 16) * (b) * 2) + (((a) & 0xffff) * (b) >> 15))
    (((a >> 16).wrapping_mul(b).wrapping_mul(2)).wrapping_add(((a & 0xFFFF).wrapping_mul(b)) >> 15))
}

fn scale_vector(dst: &mut [i16], vector: &[i16]) -> i32 {
    let mut max = 0i32;
    for &v in vector {
        max |= (v as i32).abs();
    }
    let mut bits = 14 - log2_u32(max as u32);
    if bits < 0 {
        bits = 0;
    }
    for i in 0..dst.len() {
        dst[i] = ((vector[i] as i32 * (1 << bits)) >> 3) as i16;
    }
    bits - 3
}

fn normalize_bits(num: i32, width: i32) -> i32 {
    width - log2_u32(num as u32) - 1
}

fn get_residual(out: &mut [i16], prev_excitation: &[i16], lag: i32) {
    let mut offset = (PITCH_MAX - 2 - lag) as usize;
    out[0] = prev_excitation[offset];
    out[1] = prev_excitation[offset + 1];
    offset += 2;
    for i in 2..(SUBFRAME_LEN + PITCH_ORDER - 1) {
        out[i] = prev_excitation[offset + (i - 2) % lag as usize];
    }
}

fn gen_dirac_train(buf: &mut [i16], pitch_lag: i32) {
    let vector: Vec<i16> = buf[..SUBFRAME_LEN].to_vec();
    let mut i = pitch_lag as usize;
    while i < SUBFRAME_LEN {
        for j in 0..(SUBFRAME_LEN - i) {
            buf[i + j] = buf[i + j].wrapping_add(vector[j]);
        }
        i += pitch_lag as usize;
    }
}

fn gen_acb_excitation(vector: &mut [i16], prev_excitation: &[i16], pitch_lag: i32, sub: &Subframe, cur_rate: i32) {
    let mut residual = [0i16; SUBFRAME_LEN + PITCH_ORDER - 1];
    let lag = pitch_lag + sub.ad_cb_lag - 1;
    get_residual(&mut residual, prev_excitation, lag);
    let cb: &[i16] = if cur_rate == RATE_6300 && pitch_lag < (SUBFRAME_LEN as i32 - 2) {
        &T::ACB_GAIN85
    } else {
        &T::ACB_GAIN170
    };
    let cb_off = sub.ad_cb_gain as usize * 20;
    for i in 0..SUBFRAME_LEN {
        let sum = dot_product_i64(&residual[i..i + PITCH_ORDER], &cb[cb_off..cb_off + PITCH_ORDER]);
        // Oracle variant: g723 dot (doubled) inside the generator.
        let s2 = sat_add32(sum as i32, sum as i32);
        let s = sat_dadd32(1 << 15, sat_add32(s2, s2));
        vector[i] = (s >> 16) as i16;
    }
}

fn weighted_vector_sum_i16(out: &mut [i16], in_a: &[i16], in_b: &[i16], wa: i32, wb: i32, rounder: i32, shift: i32) {
    for i in 0..out.len() {
        let v = (in_a[i] as i32 * wa + in_b[i] as i32 * wb + rounder) >> shift;
        out[i] = clipi16(v);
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

fn lsp2lpc_g723(lpc: &mut [i16; LPC_ORDER]) {
    // Integer lsp2lpc (g723_1.c). NOTE: oracle binary uses >>15 in the
    // negative-cosine loop (Q15), unlike the fetched sources which show
    // >>16; verified against oracle output (stable, 2x-Q12 scale).
    let mut f1 = [0i32; LPC_ORDER / 2 + 1];
    let mut f2 = [0i32; LPC_ORDER / 2 + 1];

    // Calculate negative cosine.
    for j in 0..LPC_ORDER {
        let index = ((lpc[j] >> 7) & 0x1FF) as usize;
        let offset = lpc[j] & 0x7f;
        let temp1 = T::COS_TAB[index] as i32 * (1 << 16);
        let temp2 = (T::COS_TAB[index + 1] as i32 - T::COS_TAB[index] as i32)
            * (((offset as i32) << 8) + 0x80) * 2;
        lpc[j] = (-(sat_dadd32(1 << 14, temp1.wrapping_add(temp2)) >> 15)) as i16;
    }

    // Initialize with values in Q28.
    f1[0] = 1 << 28;
    f1[1] = (lpc[0] as i32 + lpc[2] as i32) * (1 << 14);
    f1[2] = lpc[0] as i32 * lpc[2] as i32 + (2 << 28);
    f2[0] = 1 << 28;
    f2[1] = (lpc[1] as i32 + lpc[3] as i32) * (1 << 14);
    f2[2] = lpc[1] as i32 * lpc[3] as i32 + (2 << 28);

    // Calculate and scale the coefficients by 1/2 in each iteration for a
    // final scaling factor of Q25.
    for i in 2..(LPC_ORDER / 2) {
        f1[i + 1] = clipl32(f1[i - 1] as i64 + mull2(f1[i], lpc[2 * i] as i32) as i64);
        f2[i + 1] = clipl32(f2[i - 1] as i64 + mull2(f2[i], lpc[2 * i + 1] as i32) as i64);
        for j in (2..=i).rev() {
            f1[j] = mull2(f1[j - 1], lpc[2 * i] as i32) + (f1[j] >> 1) + (f1[j - 2] >> 1);
            f2[j] = mull2(f2[j - 1], lpc[2 * i + 1] as i32) + (f2[j] >> 1) + (f2[j - 2] >> 1);
        }
        f1[0] >>= 1;
        f2[0] >>= 1;
        f1[1] = ((lpc[2 * i] as i32 * 65536 >> i) + f1[1]) >> 1;
        f2[1] = ((lpc[2 * i + 1] as i32 * 65536 >> i) + f2[1]) >> 1;
    }

    // Convert polynomial coefficients to LPC coefficients.
    for i in 0..(LPC_ORDER / 2) {
        let ff1 = f1[i + 1] as i64 + f1[i] as i64;
        let ff2 = f2[i + 1] as i64 - f2[i] as i64;
        lpc[i] = (clipl32(((ff1 + ff2) * 8) + (1 << 15)) >> 16) as i16;
        lpc[LPC_ORDER - i - 1] = (clipl32(((ff1 - ff2) * 8) + (1 << 15)) >> 16) as i16;
    }
}
fn lsp_interpolate(lpc: &mut [i16], cur_lsp: &[i16; LPC_ORDER], prev_lsp: &[i16; LPC_ORDER]) {
    weighted_vector_sum_i16(&mut lpc[0..LPC_ORDER], cur_lsp, prev_lsp, 4096, 12288, 1 << 13, 14);
    weighted_vector_sum_i16(&mut lpc[LPC_ORDER..2 * LPC_ORDER], cur_lsp, prev_lsp, 8192, 8192, 1 << 13, 14);
    weighted_vector_sum_i16(&mut lpc[2 * LPC_ORDER..3 * LPC_ORDER], cur_lsp, prev_lsp, 12288, 4096, 1 << 13, 14);
    lpc[3 * LPC_ORDER..4 * LPC_ORDER].copy_from_slice(cur_lsp);
    for i in 0..SUBFRAMES {
        let mut block: [i16; LPC_ORDER] = lpc[i * LPC_ORDER..(i + 1) * LPC_ORDER].try_into().unwrap();
        lsp2lpc_g723(&mut block);
        lpc[i * LPC_ORDER..(i + 1) * LPC_ORDER].copy_from_slice(&block);
    }
}

fn inverse_quant(cur_lsp: &mut [i16; LPC_ORDER], prev_lsp: &[i16; LPC_ORDER], lsp_index: &mut [u8; 3], bad_frame: bool) {
    let (min_dist, pred) = if !bad_frame {
        (0x100i32, 12288i32)
    } else {
        lsp_index[0] = 0;
        lsp_index[1] = 0;
        lsp_index[2] = 0;
        (0x200, 23552)
    };
    cur_lsp[0] = T::LSP_BAND0[lsp_index[0] as usize][0];
    cur_lsp[1] = T::LSP_BAND0[lsp_index[0] as usize][1];
    cur_lsp[2] = T::LSP_BAND0[lsp_index[0] as usize][2];
    cur_lsp[3] = T::LSP_BAND1[lsp_index[1] as usize][0];
    cur_lsp[4] = T::LSP_BAND1[lsp_index[1] as usize][1];
    cur_lsp[5] = T::LSP_BAND1[lsp_index[1] as usize][2];
    cur_lsp[6] = T::LSP_BAND2[lsp_index[2] as usize][0];
    cur_lsp[7] = T::LSP_BAND2[lsp_index[2] as usize][1];
    cur_lsp[8] = T::LSP_BAND2[lsp_index[2] as usize][2];
    cur_lsp[9] = T::LSP_BAND2[lsp_index[2] as usize][3];
    for i in 0..LPC_ORDER {
        let temp = ((prev_lsp[i] as i32 - T::DC_LSP[i] as i32) * pred + (1 << 14)) >> 15;
        cur_lsp[i] = (cur_lsp[i] as i32 + T::DC_LSP[i] as i32 + temp) as i16;
    }
    let mut stable = false;
    for _ in 0..1000 {
        cur_lsp[0] = cur_lsp[0].max(0x180);
        cur_lsp[LPC_ORDER - 1] = cur_lsp[LPC_ORDER - 1].min(0x7E00);
        for j in 1..LPC_ORDER {
            let temp = min_dist + cur_lsp[j - 1] as i32 - cur_lsp[j] as i32;
            if temp > 0 {
                let t = temp >> 1;
                cur_lsp[j - 1] -= t as i16;
                cur_lsp[j] += t as i16;
            }
        }
        stable = true;
        for j in 1..LPC_ORDER {
            let temp = cur_lsp[j - 1] as i32 + min_dist - cur_lsp[j] as i32 - 4;
            if temp > 0 {
                stable = false;
                break;
            }
        }
        if stable {
            break;
        }
    }
    if !stable {
        *cur_lsp = *prev_lsp;
    }
}

fn unpack_bitstream(p: &mut ChannelCtx, buf: &[u8]) -> Result<(), i32> {
    let mut gb = GetBitContext::init_get_bits(buf);
    let info_bits = gb.get_bits_le(2) as i32;
    if info_bits == 3 {
        p.cur_frame_type = UNTRANSMITTED_FRAME;
        return Ok(());
    }
    p.lsp_index[2] = gb.get_bits_le(8) as u8;
    p.lsp_index[1] = gb.get_bits_le(8) as u8;
    p.lsp_index[0] = gb.get_bits_le(8) as u8;
    if info_bits == 2 {
        p.cur_frame_type = SID_FRAME;
        p.subframe[0].amp_index = gb.get_bits_le(6) as i32;
        return Ok(());
    }
    p.cur_rate = if info_bits != 0 { RATE_5300 } else { RATE_6300 };
    p.cur_frame_type = ACTIVE_FRAME;
    p.pitch_lag[0] = gb.get_bits_le(7) as i32;
    if p.pitch_lag[0] > 123 {
        return Err(AVERROR_INVALIDDATA);
    }
    p.pitch_lag[0] += PITCH_MIN;
    p.subframe[1].ad_cb_lag = gb.get_bits_le(2) as i32;
    p.pitch_lag[1] = gb.get_bits_le(7) as i32;
    if p.pitch_lag[1] > 123 {
        return Err(AVERROR_INVALIDDATA);
    }
    p.pitch_lag[1] += PITCH_MIN;
    p.subframe[3].ad_cb_lag = gb.get_bits_le(2) as i32;
    p.subframe[0].ad_cb_lag = 1;
    p.subframe[2].ad_cb_lag = 1;

    for i in 0..SUBFRAMES {
        let mut temp = gb.get_bits_le(12) as i32;
        let mut ad_cb_len = 170i32;
        p.subframe[i].dirac_train = 0;
        if p.cur_rate == RATE_6300 && p.pitch_lag[i >> 1] < SUBFRAME_LEN as i32 - 2 {
            p.subframe[i].dirac_train = (temp >> 11) & 1;
            temp &= 0x7FF;
            ad_cb_len = 85;
        }
        p.subframe[i].ad_cb_gain = temp / GAIN_LEVELS as i32;
        if p.subframe[i].ad_cb_gain < ad_cb_len {
            p.subframe[i].amp_index = temp - p.subframe[i].ad_cb_gain * GAIN_LEVELS as i32;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    for i in 0..SUBFRAMES {
        p.subframe[i].grid_index = gb.get_bits_le(1) as i32;
    }
    if p.cur_rate == RATE_6300 {
        gb.skip_bits(1);
        let mut temp = gb.get_bits_le(13) as i32;
        p.subframe[0].pulse_pos = temp / 810;
        temp -= p.subframe[0].pulse_pos * 810;
        p.subframe[1].pulse_pos = temp / 90;
        temp -= p.subframe[1].pulse_pos * 90;
        p.subframe[2].pulse_pos = temp / 9;
        p.subframe[3].pulse_pos = temp - p.subframe[2].pulse_pos * 9;
        p.subframe[0].pulse_pos = (p.subframe[0].pulse_pos << 16) + gb.get_bits_le(16) as i32;
        p.subframe[1].pulse_pos = (p.subframe[1].pulse_pos << 14) + gb.get_bits_le(14) as i32;
        p.subframe[2].pulse_pos = (p.subframe[2].pulse_pos << 16) + gb.get_bits_le(16) as i32;
        p.subframe[3].pulse_pos = (p.subframe[3].pulse_pos << 14) + gb.get_bits_le(14) as i32;
        p.subframe[0].pulse_sign = gb.get_bits_le(6) as i32;
        p.subframe[1].pulse_sign = gb.get_bits_le(5) as i32;
        p.subframe[2].pulse_sign = gb.get_bits_le(6) as i32;
        p.subframe[3].pulse_sign = gb.get_bits_le(5) as i32;
    } else {
        for i in 0..SUBFRAMES {
            p.subframe[i].pulse_pos = gb.get_bits_le(12) as i32;
        }
        for i in 0..SUBFRAMES {
            p.subframe[i].pulse_sign = gb.get_bits_le(4) as i32;
        }
    }
    Ok(())
}

fn gen_fcb_excitation(vector: &mut [i16], sub: &Subframe, cur_rate: i32, pitch_lag: i32, index: usize) {
    for v in vector.iter_mut() {
        *v = 0;
    }
    if cur_rate == RATE_6300 {
        if sub.pulse_pos >= MAX_POS[index] {
            return;
        }
        let mut j = PULSE_MAX - PULSES_PER_SUBFRAME[index];
        let mut temp = sub.pulse_pos;
        for i in 0..SUBFRAME_LEN / GRID_SIZE {
            temp -= T::COMBINATORIAL_TABLE[j][i];
            if temp >= 0 {
                continue;
            }
            temp += T::COMBINATORIAL_TABLE[j][i];
            j += 1; // C: j++ in table index, sign bit uses incremented j
            let pos = sub.grid_index as usize + GRID_SIZE * i;
            if sub.pulse_sign & (1 << (PULSE_MAX - j)) != 0 {
                vector[pos] = -T::FIXED_CB_GAIN[sub.amp_index as usize];
            } else {
                vector[pos] = T::FIXED_CB_GAIN[sub.amp_index as usize];
            }
            if j == PULSE_MAX {
                break;
            }
        }
        if sub.dirac_train == 1 {
            gen_dirac_train(vector, pitch_lag);
        }
    } else {
        let cb_gain = T::FIXED_CB_GAIN[sub.amp_index as usize] as i32;
        let cb_shift = sub.grid_index;
        let mut cb_sign = sub.pulse_sign;
        let mut cb_pos = sub.pulse_pos;
        let mut i = 0usize;
        while i < 8 {
            let offset = (((cb_pos & 7) << 3) + cb_shift) as usize + i;
            vector[offset] = if cb_sign & 1 != 0 { cb_gain as i16 } else { -(cb_gain as i16) };
            cb_pos >>= 3;
            cb_sign >>= 1;
            i += 2;
        }
        let lag = (PITCH_CONTRIB[(sub.ad_cb_gain as usize) << 1] as i32) + pitch_lag + sub.ad_cb_lag - 1;
        let beta = PITCH_CONTRIB[((sub.ad_cb_gain as usize) << 1) + 1] as i32;
        if lag < SUBFRAME_LEN as i32 - 2 && lag > 0 {
            for i in lag as usize..SUBFRAME_LEN {
                vector[i] = (vector[i] as i32 + ((beta * vector[i - lag as usize] as i32) >> 15)) as i16;
            }
        }
    }
}

fn autocorr_max(buf: &[i16], offset: i32, ccr_max: &mut i32, pitch_lag_in: i32, length: usize, dir: i32) -> i32 {
    // C: buf already advanced by LPC_ORDER; `offset` here is the C offset
    // (without LPC_ORDER) used only for the forward limit computation.
    let pitch_lag = pitch_lag_in.min(PITCH_MAX - 3);
    let limit = if dir > 0 {
        (FRAME_LEN as i32 + PITCH_MAX - offset - length as i32).min(pitch_lag + 3)
    } else {
        pitch_lag + 3
    };
    let base = (offset + LPC_ORDER as i32) as usize;
    let mut lag = 0i32;
    let mut i = pitch_lag - 3;
    while i <= limit {
        let idx = if dir > 0 { i } else { -i };
        let start = (base as i32 + idx) as usize;
        if start + length <= buf.len() && (base as i32 + idx) >= 0 {
            let a = &buf[base..base + length];
            let b = &buf[start..start + length];
            let ccr = g723_dot(a, b);
            if ccr > *ccr_max {
                *ccr_max = ccr;
                lag = i;
            }
        }
        i += 1;
    }
    lag
}

fn comp_ppf_gains(lag: i32, ppf: &mut PpfParam, cur_rate: i32, tgt_eng: i32, ccr: i32, res_eng: i32) {
    ppf.index = lag;
    let temp1 = tgt_eng.wrapping_mul(res_eng) >> 1;
    let temp2 = ccr.wrapping_mul(ccr) << 1;
    if temp2 > temp1 {
        if ccr >= res_eng {
            ppf.opt_gain = PPF_GAIN_WEIGHT[cur_rate as usize] as i16;
        } else {
            ppf.opt_gain = (((ccr << 15) / res_eng) * PPF_GAIN_WEIGHT[cur_rate as usize] >> 15) as i16;
        }
        let t1 = ((tgt_eng << 15) as i64 + (ccr as i64 * ppf.opt_gain as i64) * 2) as i32;
        let t2 = ((ppf.opt_gain as i32 * ppf.opt_gain as i32 >> 15).wrapping_mul(res_eng));
        let pf_residual = sat_add32(t1, t2 + (1 << 15)) >> 16;
        let temp1 = if tgt_eng >= pf_residual << 1 {
            0x7FFF
        } else {
            (tgt_eng << 14) / pf_residual
        };
        ppf.sc_gain = square_root((temp1 << 16) as u32);
    } else {
        ppf.opt_gain = 0;
        ppf.sc_gain = 0x7FFF;
    }
    ppf.opt_gain = clipi16((ppf.opt_gain as i32 * ppf.sc_gain as i32) >> 15);
}

fn comp_ppf_coeff(p: &ChannelCtx, offset: i32, pitch_lag: i32, ppf: &mut PpfParam, cur_rate: i32) {
    let buf_start = LPC_ORDER + offset as usize;
    let buf = &p.audio;
    let mut energy = [0i32; 5];
    let fwd_lag = autocorr_max(buf, offset, &mut energy[1], pitch_lag, SUBFRAME_LEN, 1);
    let back_lag = autocorr_max(buf, offset, &mut energy[3], pitch_lag, SUBFRAME_LEN, -1);
    ppf.index = 0;
    ppf.opt_gain = 0;
    ppf.sc_gain = 0x7FFF;
    if back_lag == 0 && fwd_lag == 0 {
        return;
    }
    energy[0] = g723_dot(&buf[buf_start..buf_start + SUBFRAME_LEN], &buf[buf_start..buf_start + SUBFRAME_LEN].to_vec());
    if fwd_lag != 0 {
        let s = buf_start + fwd_lag as usize;
        energy[2] = g723_dot(&buf[s..s + SUBFRAME_LEN], &buf[s..s + SUBFRAME_LEN].to_vec());
    }
    if back_lag != 0 {
        let s = (buf_start as i32 - back_lag) as usize;
        energy[4] = g723_dot(&buf[s..s + SUBFRAME_LEN], &buf[s..s + SUBFRAME_LEN].to_vec());
    }
    let mut temp1 = 0i32;
    for i in 0..5 {
        temp1 = temp1.max(energy[i]);
    }
    let scale = normalize_bits(temp1, 31);
    for i in 0..5 {
        energy[i] = (energy[i] << scale) >> 16;
    }
    if fwd_lag != 0 && back_lag == 0 {
        comp_ppf_gains(fwd_lag, ppf, cur_rate, energy[0], energy[1], energy[2]);
    } else if fwd_lag == 0 {
        comp_ppf_gains(-back_lag, ppf, cur_rate, energy[0], energy[3], energy[4]);
    } else {
        let t1 = energy[4].wrapping_mul(((energy[1].wrapping_mul(energy[1]) + (1 << 14)) >> 15));
        let t2 = energy[2].wrapping_mul(((energy[3].wrapping_mul(energy[3]) + (1 << 14)) >> 15));
        if t1 >= t2 {
            comp_ppf_gains(fwd_lag, ppf, cur_rate, energy[0], energy[1], energy[2]);
        } else {
            comp_ppf_gains(-back_lag, ppf, cur_rate, energy[0], energy[3], energy[4]);
        }
    }
}

fn comp_interp_index(p: &mut ChannelCtx, pitch_lag: i32) -> i32 {
    let offset = PITCH_MAX as usize + 2 * SUBFRAME_LEN;
    // C: scale_vector writes scaled excitation into p->audio + LPC_ORDER
    let scale = {
        let mut dst: Vec<i16> = p.audio[LPC_ORDER..LPC_ORDER + FRAME_LEN + PITCH_MAX as usize].to_vec();
        let src: Vec<i16> = p.excitation[..FRAME_LEN + PITCH_MAX as usize].to_vec();
        let sc = scale_vector(&mut dst, &src);
        p.audio[LPC_ORDER..LPC_ORDER + FRAME_LEN + PITCH_MAX as usize].copy_from_slice(&dst);
        sc
    };
    p.cur_gain = scale;
    // buf = audio + LPC_ORDER + offset (scaled excitation); autocorr_max
    // indexes into the full audio buffer with base LPC_ORDER+offset.
    let mut ccr = 0i32;
    let index = autocorr_max(&p.audio, offset as i32, &mut ccr, pitch_lag, SUBFRAME_LEN * 2, -1);
    ccr = sat_add32(ccr, 1 << 15) >> 16;
    let a0 = LPC_ORDER + offset;
    let tgt_eng = g723_dot(&p.audio[a0..a0 + SUBFRAME_LEN * 2], &p.audio[a0..a0 + SUBFRAME_LEN * 2].to_vec());
    let exc_eng = sat_add32(tgt_eng, 1 << 15) >> 16;
    p.sid_gain = exc_eng;
    if ccr <= 0 {
        return 0;
    }
    let start = (a0 as i32 - index) as usize;
    let best_eng = g723_dot(&p.audio[start..start + SUBFRAME_LEN * 2], &p.audio[start..start + SUBFRAME_LEN * 2].to_vec());
    let best_eng = sat_add32(best_eng, 1 << 15) >> 16;
    let temp = best_eng.wrapping_mul(exc_eng) >> 3;
    if temp < ccr.wrapping_mul(ccr) {
        index
    } else {
        0
    }
}

fn residual_interp(p: &mut ChannelCtx, lag: i32, gain: i32) {
    let exc_off = PITCH_MAX as usize;
    if lag != 0 {
        // buf = p->audio + LPC_ORDER (excitation copy lives there during erasure)
        let base = LPC_ORDER;
        for i in 0..lag as usize {
            let v = p.audio[base + PITCH_MAX as usize + i - lag as usize];
            p.audio[base + i] = (v as i32 * 3 >> 2) as i16;
        }
        // av_memcpy_backptr forward copy
        for i in lag..FRAME_LEN as i32 {
            let v = p.audio[base + (i - lag) as usize];
            p.audio[base + i as usize] = v;
        }
    } else {
        for i in 0..FRAME_LEN {
            p.random_seed = (p.random_seed * 521 + 259) as i16 as i32;
            p.audio[LPC_ORDER + i] = ((gain * p.random_seed) >> 15) as i16;
        }
        for v in p.excitation.iter_mut() {
            *v = 0;
        }
    }
    let _ = exc_off;
}

fn gain_scale(p: &mut ChannelCtx, buf: &mut [i16], energy: i32) {
    let mut num = energy;
    let mut denom = 0i32;
    for i in 0..SUBFRAME_LEN {
        let t = (buf[i] as i32) >> 2;
        denom = sat_add32(denom, t * t);
    }
    let gain: i32;
    if num != 0 && denom != 0 {
        let bits1 = normalize_bits(num, 31);
        let bits2 = normalize_bits(denom, 31);
        num <<= bits1;
        num >>= 1;
        denom <<= bits2;
        let mut bits2 = 5 + bits1 - bits2;
        bits2 = bits2.clamp(0, 31);
        let g = (num >> 1) / (denom >> 16);
        gain = square_root(((g << 16) >> bits2) as u32) as i32;
    } else {
        gain = 1 << 12;
    }
    for i in 0..SUBFRAME_LEN {
        p.pf_gain = (15 * p.pf_gain + gain + (1 << 3)) >> 4;
        buf[i] = clipi16((buf[i] as i32 * (p.pf_gain + (p.pf_gain >> 4)) + (1 << 10)) >> 11);
    }
}

fn iir_filter(fir: &[i32; LPC_ORDER], iir: &[i32; LPC_ORDER], src: &[i16], dest: &mut [i32], width32: bool) {
    // dest is int32 buffer (filter_signal); src int16 with history before
    let res_shift: i32 = if width32 { 0 } else { 16 };
    let in_shift: i32 = 16 - res_shift;
    for m in 0..SUBFRAME_LEN {
        let mut filter: i64 = 0;
        for n in 1..=LPC_ORDER {
            filter -= fir[n - 1] as i64 * src_index(src, m as i32 - n as i32) as i64
                - iir[n - 1] as i64 * ((dest_index(dest, m as i32 - n as i32)) >> in_shift) as i64;
        }
        let v = ((src[m] as i64 * 65536) + (filter * 8) + (1 << 15)) >> res_shift;
        dest[m] = clipl32(v);
    }
}

fn src_index(src: &[i16], idx: i32) -> i32 {
    if idx < 0 {
        0
    } else {
        src[idx as usize] as i32
    }
}
fn dest_index(dest: &[i32], idx: i32) -> i32 {
    if idx < 0 {
        0
    } else {
        dest[idx as usize]
    }
}

fn formant_postfilter(p: &mut ChannelCtx, lpc: &[i16], buf: &mut [i16], dst: &mut [i16], synth_start: usize) {
    // buf = p->audio++ with fir_mem history at [0..10]; dst = out
    buf[..LPC_ORDER].copy_from_slice(&p.fir_mem);
    let mut filter_signal = [0i32; LPC_ORDER + FRAME_LEN];
    for i in 0..LPC_ORDER {
        filter_signal[i] = p.iir_mem[i];
    }
    let mut lpc_off = 0usize;
    for j in 0..SUBFRAMES {
        let mut fc0 = [0i32; LPC_ORDER];
        let mut fc1 = [0i32; LPC_ORDER];
        for k in 0..LPC_ORDER {
            fc0[k] = (-lpc[lpc_off + k] as i32 * POSTFILTER_TBL[0][k] + (1 << 14)) >> 15;
            fc1[k] = (-lpc[lpc_off + k] as i32 * POSTFILTER_TBL[1][k] + (1 << 14)) >> 15;
        }
        // iir_filter on buf segment [10+j*60 ..] with dest filter_signal segment
        let src_seg: Vec<i16> = buf[LPC_ORDER + j * SUBFRAME_LEN..LPC_ORDER + (j + 1) * SUBFRAME_LEN].to_vec();
        let mut dest_seg = [0i32; SUBFRAME_LEN];
        // history: src history = buf[..LPC_ORDER+j*60], dest history = filter_signal[..LPC_ORDER+j*60]
        let src_full: Vec<i16> = buf[..LPC_ORDER + (j + 1) * SUBFRAME_LEN].to_vec();
        let mut dest_full: Vec<i32> = filter_signal[..LPC_ORDER + (j + 1) * SUBFRAME_LEN].to_vec();
        iir_filter_at(&fc0, &fc1, &src_full, &mut dest_full, LPC_ORDER + j * SUBFRAME_LEN);
        filter_signal[..dest_full.len()].copy_from_slice(&dest_full);
        let _ = (src_seg, dest_seg);
        lpc_off += LPC_ORDER;
    }
    p.fir_mem.copy_from_slice(&buf[LPC_ORDER + FRAME_LEN - LPC_ORDER..LPC_ORDER + FRAME_LEN]);
    p.iir_mem.copy_from_slice(&filter_signal[LPC_ORDER + FRAME_LEN - LPC_ORDER..LPC_ORDER + FRAME_LEN]);
    // second stage per subframe
    let mut buf_base = LPC_ORDER;
    let mut sig_base = LPC_ORDER;
    let mut dst_off = 0usize;
    for _ in 0..SUBFRAMES {
        let mut scaled = [0i16; SUBFRAME_LEN];
        let seg: Vec<i16> = buf[buf_base..buf_base + SUBFRAME_LEN].to_vec();
        let scale = scale_vector(&mut scaled, &seg);
        dst[dst_off..dst_off + SUBFRAME_LEN].copy_from_slice(&scaled);
        // Oracle-verified variant: plain (undoubled) dot products and
        // (auto0 >> 1) in the reflection update.
        let auto0 = dot_product_i64(&scaled[..SUBFRAME_LEN - 1], &scaled[1..SUBFRAME_LEN]) as i32;
        let auto1 = dot_product_i64(&scaled[..SUBFRAME_LEN], &scaled[..SUBFRAME_LEN]) as i32;
        let mut temp = auto1 >> 16;
        if temp != 0 {
            temp = (auto0 >> 1) / temp;
        }
        p.reflection_coef = (3 * p.reflection_coef + temp + 2) >> 2;
        let temp2 = -p.reflection_coef >> 1 & !3;
        let sigseg: Vec<i32> = filter_signal[sig_base..sig_base + SUBFRAME_LEN].to_vec();
        for j in 0..SUBFRAME_LEN {
            let prev = if j == 0 {
                filter_signal[sig_base - 1]
            } else {
                sigseg[j - 1] >> 16
            };
            let prev_term = if j == 0 {
                (filter_signal[sig_base - 1] >> 16) * temp2
            } else {
                (sigseg[j - 1] >> 16) * temp2
            };
            dst[dst_off + j] = clipi16(sat_dadd32(sigseg[j], prev_term) >> 16);
            let _ = prev;
        }
        let temp3 = 2 * scale + 4;
        let energy = if temp3 < 0 {
            clipl32((auto1 as i64) << (-temp3))
        } else {
            auto1 >> temp3
        };
        gain_scale(p, &mut dst[dst_off..dst_off + SUBFRAME_LEN], energy);
        buf_base += SUBFRAME_LEN;
        sig_base += SUBFRAME_LEN;
        dst_off += SUBFRAME_LEN;
    }
}

fn iir_filter_at(fir: &[i32; LPC_ORDER], iir: &[i32; LPC_ORDER], src: &[i16], dest: &mut [i32], start: usize) {
    for m in 0..SUBFRAME_LEN {
        let idx = start + m;
        let mut filter: i64 = 0;
        for n in 1..=LPC_ORDER {
            filter -= fir[n - 1] as i64 * src[idx - n] as i64
                - iir[n - 1] as i64 * (dest[idx - n] >> 16) as i64;
        }
        dest[idx] = clipl32(((src[idx] as i64 * 65536) + filter * 8 + (1 << 15)));
    }
}

fn sid_gain_to_lsp_index(gain: i32) -> i32 {
    if gain < 0x10 {
        gain << 6
    } else if gain < 0x20 {
        (gain - 8) << 7
    } else {
        (gain - 20) << 8
    }
}

fn cng_rand(state: &mut i32, base: i32) -> i32 {
    *state = (*state * 521 + 259) & 0xFFFF;
    ((*state & 0x7FFF) * base) >> 15
}

fn estimate_sid_gain(p: &ChannelCtx) -> i32 {
    let shift0 = 16 - p.cur_gain * 2;
    let t: i32;
    if shift0 > 0 {
        if p.sid_gain == 0 {
            t = 0;
        } else if shift0 >= 31 || (((p.sid_gain as u32) << shift0) as i32) >> shift0 != p.sid_gain {
            t = if p.sid_gain < 0 { i32::MIN } else { i32::MAX };
        } else {
            t = p.sid_gain * (1 << shift0);
        }
    } else if shift0 < -31 {
        t = if p.sid_gain < 0 { -1 } else { 0 };
    } else {
        t = p.sid_gain >> (-shift0);
    }
    let x = clipl32((t as i64 * CNG_FILT[0] as i64) >> 16);
    if x >= CNG_BSEG[2] {
        return 0x3F;
    }
    let (mut shift, mut seg) = if x >= CNG_BSEG[1] {
        (4i32, 3i32)
    } else {
        (3i32, if x >= CNG_BSEG[0] { 1 } else { 0 })
    };
    let seg2 = seg.min(3);
    let mut val = 1 << shift;
    let mut val_add = val >> 1;
    for _ in 0..shift {
        let tt = seg * 32 + (val << seg2);
        let tt = tt * tt;
        if x >= tt {
            val += val_add;
        } else {
            val -= val_add;
        }
        val_add >>= 1;
    }
    let _ = &mut shift;
    let tt = seg * 32 + (val << seg2);
    let y = tt * tt - x;
    if y <= 0 {
        let t2 = seg * 32 + ((val + 1) << seg2);
        let t2 = t2 * t2 - x;
        val = (seg2 - 1) * 16 + val;
        if t2 >= y {
            val += 1;
        }
    } else {
        let t2 = seg * 32 + ((val - 1) << seg2);
        let t2 = t2 * t2 - x;
        val = (seg2 - 1) * 16 + val;
        if t2 >= y {
            val -= 1;
        }
    }
    seg = seg; // silence
    val
}

fn generate_noise(p: &mut ChannelCtx) {
    p.pitch_lag[0] = cng_rand(&mut p.cng_random_seed, 21) + 123;
    p.pitch_lag[1] = cng_rand(&mut p.cng_random_seed, 19) + 123;
    for i in 0..SUBFRAMES {
        p.subframe[i].ad_cb_gain = cng_rand(&mut p.cng_random_seed, 50) + 1;
        p.subframe[i].ad_cb_lag = CNG_ADAPTIVE_CB_LAG[i];
    }
    let mut off = [0i32; SUBFRAMES];
    let mut signs = [0i32; SUBFRAMES / 2 * 11];
    let mut pos = [0i32; SUBFRAMES / 2 * 11];
    for i in 0..SUBFRAMES / 2 {
        let mut t = cng_rand(&mut p.cng_random_seed, 1 << 13);
        off[i * 2] = t & 1;
        off[i * 2 + 1] = ((t >> 1) & 1) + SUBFRAME_LEN as i32;
        t >>= 2;
        for j in 0..11 {
            signs[i * 11 + j] = ((t & 1) * 2 - 1) * (1 << 14);
            t >>= 1;
        }
    }
    let mut idx = 0usize;
    for i in 0..SUBFRAMES {
        let mut tmp: Vec<i32> = (0..SUBFRAME_LEN / 2).map(|x| x as i32).collect();
        let mut t = (SUBFRAME_LEN / 2) as i32;
        for _ in 0..PULSES_PER_SUBFRAME[i] {
            let idx2 = cng_rand(&mut p.cng_random_seed, t) as usize;
            pos[idx] = tmp[idx2] * 2 + off[i];
            t -= 1;
            tmp[idx2] = tmp[t as usize];
            idx += 1;
        }
    }
    // vector_ptr = audio + LPC_ORDER with prev_excitation history before it
    let base = LPC_ORDER;
    p.audio[base..base + PITCH_MAX as usize].copy_from_slice(&p.prev_excitation);
    let mut vp = base + PITCH_MAX as usize;
    for i in (0..SUBFRAMES).step_by(2) {
        let hist: Vec<i16> = p.audio[vp - PITCH_MAX as usize..vp].to_vec();
        let mut acb1 = [0i16; SUBFRAME_LEN];
        let mut acb2 = [0i16; SUBFRAME_LEN];
        gen_acb_excitation(&mut acb1, &hist, p.pitch_lag[i >> 1], &p.subframe[i].clone(), p.cur_rate);
        for j in 0..SUBFRAME_LEN {
            p.audio[vp + j] = acb1[j];
        }
        let hist2: Vec<i16> = p.audio[vp - PITCH_MAX as usize + SUBFRAME_LEN..vp + SUBFRAME_LEN].to_vec();
        gen_acb_excitation(&mut acb2, &hist2, p.pitch_lag[i >> 1], &p.subframe[i + 1].clone(), p.cur_rate);
        for j in 0..SUBFRAME_LEN {
            p.audio[vp + SUBFRAME_LEN + j] = acb2[j];
        }
        // energy normalization
        let mut tmax = 0i32;
        for j in 0..SUBFRAME_LEN * 2 {
            tmax |= (p.audio[vp + j] as i32).abs();
        }
        tmax = tmax.min(0x7FFF);
        let mut shift: i32 = if tmax == 0 {
            0
        } else {
            let s = -10 + log2_u32(tmax as u32);
            if s < -2 { -2 } else { s }
        };
        let mut tmp = [0i32; SUBFRAME_LEN * 2];
        let mut sum: i64 = 0;
        if shift < 0 {
            for j in 0..SUBFRAME_LEN * 2 {
                let t = p.audio[vp + j] as i32 * (1 << (-shift));
                sum += t as i64 * t as i64;
                tmp[j] = t;
            }
        } else {
            for j in 0..SUBFRAME_LEN * 2 {
                let t = p.audio[vp + j] as i32 >> shift;
                sum += t as i64 * t as i64;
                tmp[j] = t;
            }
        }
        let mut b0 = 0i64;
        for j in 0..11 {
            b0 += tmp[pos[(i / 2) * 11 + j] as usize] as i64 * signs[(i / 2) * 11 + j] as i64;
        }
        b0 = ((b0 * 2 * 2979) + (1 << 29)) >> 30;
        let mut c = p.cur_gain * ((p.cur_gain * SUBFRAME_LEN as i32) >> 5);
        if shift * 2 + 3 >= 0 {
            c >>= shift * 2 + 3;
        } else {
            c <<= -(shift * 2 + 3);
        }
        let sum32 = clipl32(sum << 1);
        c = (((sum32 as i64 - c as i64) * 2979) >> 15) as i32;
        let delta = b0 * b0 * 2 - c as i64;
        let mut x: i64;
        if delta <= 0 {
            x = -b0;
        } else {
            let delta_sq = square_root(delta as u32) as i64;
            x = delta_sq - b0;
            let t2 = delta_sq + b0;
            if t2.abs() < x.abs() {
                x = -t2;
            }
        }
        shift += 1;
        if shift < 0 {
            x >>= -shift;
        } else {
            x *= 1 << shift;
        }
        x = x.clamp(-10000, 10000);
        for j in 0..11 {
            let idx2 = (i / 2) * 11 + j;
            let pp = pos[idx2] as usize;
            p.audio[vp + pp] = clipi16(p.audio[vp + pp] as i32 + ((x * signs[idx2] as i64) >> 15) as i32);
        }
        // copy subframe pair into excitation history region (C: memcpy(vector_ptr+PITCH_MAX, vector_ptr, 2*SUB))
        // vector_ptr here points into audio buffer; emulate by copying frame region forward
        let mut tmp2 = [0i16; SUBFRAME_LEN * 2];
        tmp2.copy_from_slice(&p.audio[vp..vp + SUBFRAME_LEN * 2]);
        p.audio[vp + PITCH_MAX as usize..vp + PITCH_MAX as usize + SUBFRAME_LEN * 2].copy_from_slice(&tmp2);
        vp += SUBFRAME_LEN * 2;
    }
    p.prev_excitation.copy_from_slice(&p.audio[LPC_ORDER + FRAME_LEN..LPC_ORDER + FRAME_LEN + PITCH_MAX as usize]);
}

pub struct G723Decoder {
    channels: usize,
    chs: Vec<ChannelCtx>,
    postfilter: bool,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for G723Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl G723Decoder {
    pub fn new() -> Self {
        G723Decoder { channels: 0, chs: Vec::new(), postfilter: true, queue: VecDeque::new(), flushed: false, opened: false }
    }

    fn decode_channel(&mut self, ch: usize, buf: &[u8]) -> Result<(), i32> {
        let dec_mode = (buf[0] & 3) as usize;
        let channels = self.channels;
        if buf.len() < FRAME_SIZE_TAB[dec_mode] * channels {
            // C: skip packet, no frame
            return Ok(());
        }
        let p = &mut self.chs[ch];
        let mut bad_frame = false;
        if unpack_bitstream(p, buf).is_err() {
            bad_frame = true;
            p.cur_frame_type = if p.past_frame_type == ACTIVE_FRAME {
                ACTIVE_FRAME
            } else {
                UNTRANSMITTED_FRAME
            };
        }
        let mut lpc = [0i16; SUBFRAMES * LPC_ORDER];
        if p.cur_frame_type == ACTIVE_FRAME {
            if !bad_frame {
                p.erased_frames = 0;
            } else if p.erased_frames != 3 {
                p.erased_frames += 1;
            }
            let mut cur_lsp = [0i16; LPC_ORDER];
            inverse_quant(&mut cur_lsp, &p.prev_lsp.clone(), &mut p.lsp_index, bad_frame);
            lsp_interpolate(&mut lpc, &cur_lsp, &p.prev_lsp.clone());
            p.prev_lsp = cur_lsp;
            p.excitation[..PITCH_MAX as usize].copy_from_slice(&p.prev_excitation);
            if p.erased_frames == 0 {
                p.interp_gain = T::FIXED_CB_GAIN[((p.subframe[2].amp_index + p.subframe[3].amp_index) >> 1) as usize] as i32;
                let mut acb_vector = [0i16; SUBFRAME_LEN];
                for i in 0..SUBFRAMES {
                    let sub = p.subframe[i].clone();
                    let mut vec_ptr_region = [0i16; SUBFRAME_LEN];
                    gen_fcb_excitation(&mut vec_ptr_region, &sub, p.cur_rate, p.pitch_lag[i >> 1], i);
                    let exc_off = PITCH_MAX as usize + i * SUBFRAME_LEN;
                    gen_acb_excitation(&mut acb_vector, &p.excitation[exc_off - PITCH_MAX as usize..exc_off].to_vec(),
                                       p.pitch_lag[i >> 1], &sub, p.cur_rate);
                    for j in 0..SUBFRAME_LEN {
                        // Oracle-verified: ACB generator output is doubled
                        // (g723 dot inside); FCB is doubled at combine.
                        let v = ((vec_ptr_region[j] as i32) << 1).clamp(-32768, 32767);
                        p.excitation[exc_off + j] = clipi16(v + acb_vector[j] as i32);
                    }
                }
                // C: interp_index = comp_interp_index(p, pitch_lag[1], ...)
                // fills p->audio with scaled excitation (used by ppf below).
                p.interp_index = comp_interp_index(p, p.pitch_lag[1]);
                // pitch postfilter if enabled (audio buffer gets excitation via weighted sum; else audio = excitation - LPC_ORDER)
                let exc_base = PITCH_MAX as usize;
                if self.postfilter {
                    let mut ppf = [PpfParam::default(); SUBFRAMES];
                    // comp_ppf_coeff uses p->audio which C fills by weighted sum progressively:
                    for j in 0..SUBFRAMES {
                        let off = (PITCH_MAX as usize + j * SUBFRAME_LEN) as i32;
                        comp_ppf_coeff(p, off, p.pitch_lag[j >> 1], &mut ppf[j], p.cur_rate);
                    }
                    for j in 0..SUBFRAMES {
                        let i_off = j * SUBFRAME_LEN;
                        let mut outseg = [0i16; SUBFRAME_LEN];
                        let a: Vec<i16> = p.excitation[exc_base + i_off..exc_base + i_off + SUBFRAME_LEN].to_vec();
                        let bstart = (exc_base as i32 + i_off as i32 + ppf[j].index as i32) as usize;
                        let b: Vec<i16> = p.excitation[bstart..bstart + SUBFRAME_LEN].to_vec();
                        weighted_vector_sum_i16(&mut outseg, &a, &b, ppf[j].sc_gain as i32, ppf[j].opt_gain as i32, 1 << 14, 15);
                        p.audio[LPC_ORDER + i_off..LPC_ORDER + i_off + SUBFRAME_LEN].copy_from_slice(&outseg);
                    }
                }
                if !self.postfilter {
                    // audio = vector_ptr - LPC_ORDER: excitation region is read from audio+LPC_ORDER below
                    p.audio[LPC_ORDER..LPC_ORDER + FRAME_LEN]
                        .copy_from_slice(&p.excitation[exc_base..exc_base + FRAME_LEN]);
                }
                p.prev_excitation.copy_from_slice(&p.excitation[PITCH_MAX as usize + FRAME_LEN - PITCH_MAX as usize..PITCH_MAX as usize + FRAME_LEN]);
            } else {
                p.interp_gain = (p.interp_gain * 3 + 2) >> 2;
                if p.erased_frames == 3 {
                    for v in p.excitation.iter_mut() {
                        *v = 0;
                    }
                    p.prev_excitation = [0; PITCH_MAX as usize];
                    for v in p.audio[LPC_ORDER..LPC_ORDER + FRAME_LEN].iter_mut() {
                        *v = 0;
                    }
                } else {
                    // residual_interp works on p->audio+LPC_ORDER with p->excitation history
                    p.audio[..PITCH_MAX as usize].copy_from_slice(&p.excitation[..PITCH_MAX as usize]);
                    p.audio[LPC_ORDER..LPC_ORDER + FRAME_LEN]
                        .copy_from_slice(&p.excitation[PITCH_MAX as usize..PITCH_MAX as usize + FRAME_LEN]);
                    residual_interp(p, p.interp_index, p.interp_gain);
                    p.prev_excitation.copy_from_slice(&p.audio[LPC_ORDER + FRAME_LEN - PITCH_MAX as usize..LPC_ORDER + FRAME_LEN]);
                }
            }
            p.cng_random_seed = 12345;
        } else {
            if p.cur_frame_type == SID_FRAME {
                p.sid_gain = sid_gain_to_lsp_index(p.subframe[0].amp_index);
                let mut sid_lsp = [0i16; LPC_ORDER];
                inverse_quant(&mut sid_lsp, &p.prev_lsp.clone(), &mut p.lsp_index.clone(), false);
                p.sid_lsp = sid_lsp;
            } else if p.past_frame_type == ACTIVE_FRAME {
                p.sid_gain = estimate_sid_gain(p);
            }
            if p.past_frame_type == ACTIVE_FRAME {
                p.cur_gain = p.sid_gain;
            } else {
                p.cur_gain = (p.cur_gain * 7 + p.sid_gain) >> 3;
            }
            generate_noise(p);
            lsp_interpolate(&mut lpc, &p.sid_lsp.clone(), &p.prev_lsp.clone());
            p.prev_lsp = p.sid_lsp;
        }
        p.past_frame_type = p.cur_frame_type;
        p.audio[..LPC_ORDER].copy_from_slice(&p.synth_mem);
        for j in 0..SUBFRAMES {
            let coeffs: Vec<i16> = lpc[j * LPC_ORDER..(j + 1) * LPC_ORDER].to_vec();
            let mut outseg = [0i16; SUBFRAME_LEN];
            let inp: Vec<i16> = p.audio[LPC_ORDER + j * SUBFRAME_LEN..LPC_ORDER + (j + 1) * SUBFRAME_LEN].to_vec();
            // ff_celp_lp_synthesis_filter(audio+i, coeffs, audio+i, 60, 10, 0, 1, 1<<12)
            for n in 0..SUBFRAME_LEN {
                let mut sum: i32 = 1 << 12;
                for k in 1..=LPC_ORDER {
                    let prod = (coeffs[k - 1] as i32).wrapping_mul(p.audio[LPC_ORDER + j * SUBFRAME_LEN + n - k] as i32);
                    sum -= prod;
                }
                let v = ((sum >> 12) + inp[n] as i32) >> 1;
                p.audio[LPC_ORDER + j * SUBFRAME_LEN + n] = clipi16(v);
            }
            let _ = outseg;
        }
        p.synth_mem.copy_from_slice(&p.audio[LPC_ORDER + FRAME_LEN - LPC_ORDER..LPC_ORDER + FRAME_LEN]);
        let mut out = [0i16; FRAME_LEN];
        if self.postfilter {
            let mut audio_copy = p.audio.clone();
            formant_postfilter(p, &lpc, &mut audio_copy, &mut out, LPC_ORDER);
        } else {
            for i in 0..FRAME_LEN {
                out[i] = clipi16(2 * p.audio[LPC_ORDER + i] as i32);
            }
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("s16p");
        frame.nb_samples = FRAME_LEN as i32;
        frame.channels = 1;
        frame.sample_rate = 8000;
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for G723Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels < 1 || par.ch_layout.nb_channels > 2 {
            return Err(-22);
        }
        self.channels = par.ch_layout.nb_channels as usize;
        self.chs = (0..self.channels).map(|_| ChannelCtx::new()).collect();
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
                    self.flushed = true;
                    return Ok(());
                }
                let dec_mode = (data[0] & 3) as usize;
                let fsize = FRAME_SIZE_TAB[dec_mode];
                if data.len() < fsize * self.channels {
                    return Ok(()); // C: skip packet silently
                }
                if self.channels == 1 {
                    self.decode_channel(0, &data)?;
                } else {
                    for ch in 0..2 {
                        self.decode_channel(ch, &data[ch * (data.len() / 2)..(ch + 1) * (data.len() / 2)])?;
                    }
                    // merge last two queued frames into stereo frame
                    if let (Some(b), Some(a)) = (self.queue.pop_back(), self.queue.pop_back()) {
                        let mut fr = a;
                        fr.buf[1] = b.buf[0].clone();
                        fr.linesize[1] = b.linesize[0];
                        fr.channels = 2;
                        self.queue.push_back(fr);
                    }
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
        AV_CODEC_ID_G723_1
    }

    fn name(&self) -> &'static str {
        "g723_1"
    }
}
