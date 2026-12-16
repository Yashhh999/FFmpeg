//! G.723.1 decoder + encoder (g723_1dec.c, g723_1enc.c + helpers from
//! g723_1.c), clean-room port. Fixed-point integer throughout; sample-exact
//! expected.

use crate::g723_tables as T;
use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G723_1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

const AVERROR_EINVAL: i32 = -22;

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

// ===========================================================================
// G.723.1 encoder - port of g723_1enc.c (release/9.1), 6.3 kbit/s mode.
//
// Integer operation order follows the C exactly: int16_t temporaries are
// modelled with `as i16` truncation, 32-bit wrap-around with `wrapping_*`,
// and 64-bit accumulators (the C `int64_t temp`) with i64 locals.
// ===========================================================================

const LPC_FRAME: usize = HALF_FRAME_LEN + SUBFRAME_LEN; // 180
const HALF_FRAME_LEN: usize = 120;
const COS_TBL_SIZE: usize = 512;
const G723_1_COS_TAB_FIRST_ELEMENT: i32 = 16384;

/// Hamming window coefficients scaled by 2^15.
const HAMMING_WINDOW: [i16; LPC_FRAME] = [
    2621, 2631, 2659, 2705, 2770, 2853, 2955, 3074, 3212, 3367, 3541, 3731, 3939, 4164, 4405, 4663,
    4937, 5226, 5531, 5851, 6186, 6534, 6897, 7273, 7661, 8062, 8475, 8899, 9334, 9780, 10235,
    10699, 11172, 11653, 12141, 12636, 13138, 13645, 14157, 14673, 15193, 15716, 16242, 16769,
    17298, 17827, 18356, 18884, 19411, 19935, 20457, 20975, 21489, 21999, 22503, 23002, 23494,
    23978, 24455, 24924, 25384, 25834, 26274, 26704, 27122, 27529, 27924, 28306, 28675, 29031,
    29373, 29700, 30012, 30310, 30592, 30857, 31107, 31340, 31557, 31756, 31938, 32102, 32249,
    32377, 32488, 32580, 32654, 32710, 32747, 32766, 32766, 32747, 32710, 32654, 32580, 32488,
    32377, 32249, 32102, 31938, 31756, 31557, 31340, 31107, 30857, 30592, 30310, 30012, 29700,
    29373, 29031, 28675, 28306, 27924, 27529, 27122, 26704, 26274, 25834, 25384, 24924, 24455,
    23978, 23494, 23002, 22503, 21999, 21489, 20975, 20457, 19935, 19411, 18884, 18356, 17827,
    17298, 16769, 16242, 15716, 15193, 14673, 14157, 13645, 13138, 12636, 12141, 11653, 11172,
    10699, 10235, 9780, 9334, 8899, 8475, 8062, 7661, 7273, 6897, 6534, 6186, 5851, 5531, 5226,
    4937, 4663, 4405, 4164, 3939, 3731, 3541, 3367, 3212, 3074, 2955, 2853, 2770, 2705, 2659,
    2631, 2621,
];

/// Binomial window coefficients scaled by 2^15.
const BINOMIAL_WINDOW: [i16; LPC_ORDER] =
    [32749, 32695, 32604, 32477, 32315, 32118, 31887, 31622, 31324, 30995];

/// 0.994^i scaled by 2^15.
const BANDWIDTH_EXPAND: [i16; LPC_ORDER] =
    [32571, 32376, 32182, 31989, 31797, 31606, 31416, 31228, 31040, 30854];

/// 0.5^i scaled by 2^15 (zero and pole parts of the perceptual filter).
const PERCEPT_FLT_TBL: [[i16; LPC_ORDER]; 2] = [
    [29491, 26542, 23888, 21499, 19349, 17414, 15673, 14106, 12695, 11425],
    [16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 32],
];

#[derive(Clone, Copy, Default)]
struct HfParam {
    index: i32,
    gain: i32,
}

#[derive(Clone, Copy, Default)]
struct FcbParam {
    min_err: i64,
    amp_index: i32,
    grid_index: i32,
    dirac_train: i32,
    pulse_pos: [i32; PULSE_MAX],
    pulse_sign: [i32; PULSE_MAX],
}

/// Encoder half of `G723_1_ChannelContext` (the decoder keeps the other
/// fields in `ChannelCtx`).
struct G723EncCtx {
    subframe: [Subframe; 4],
    cur_rate: i32,
    lsp_index: [u8; 3],
    pitch_lag: [i32; 2],
    prev_lsp: [i16; LPC_ORDER],
    prev_excitation: [i16; PITCH_MAX as usize],
    prev_data: [i16; HALF_FRAME_LEN],
    prev_weight_sig: [i16; PITCH_MAX as usize],
    hpf_fir_mem: i16,
    hpf_iir_mem: i32,
    perf_fir_mem: [i16; LPC_ORDER],
    perf_iir_mem: [i16; LPC_ORDER],
    fir_mem: [i16; LPC_ORDER],
    iir_mem: [i16; LPC_ORDER],
    harmonic_mem: [i16; PITCH_MAX as usize],
}

impl Default for G723EncCtx {
    fn default() -> Self {
        Self {
            subframe: Default::default(),
            cur_rate: RATE_6300,
            lsp_index: [0; 3],
            pitch_lag: [0; 2],
            prev_lsp: T::DC_LSP,
            prev_excitation: [0; PITCH_MAX as usize],
            prev_data: [0; HALF_FRAME_LEN],
            prev_weight_sig: [0; PITCH_MAX as usize],
            hpf_fir_mem: 0,
            hpf_iir_mem: 0,
            perf_fir_mem: [0; LPC_ORDER],
            perf_iir_mem: [0; LPC_ORDER],
            fir_mem: [0; LPC_ORDER],
            iir_mem: [0; LPC_ORDER],
            harmonic_mem: [0; PITCH_MAX as usize],
        }
    }
}

/// Bounds-checked int16 read: negative/out-of-range indices read as zero.
/// The C encoder indexes before some arrays (e.g. `prev_excitation` when the
/// pitch lag exceeds `PITCH_MAX - 2`); those reads are undefined upstream and
/// zero is the safe model here.
fn at16(buf: &[i16], idx: isize) -> i16 {
    if idx < 0 {
        0
    } else {
        buf.get(idx as usize).copied().unwrap_or(0)
    }
}

fn highpass_filter(buf: &mut [i16], fir: &mut i16, iir: &mut i32) {
    for i in 0..FRAME_LEN {
        let diff = buf[i] as i32 - *fir as i32;
        *iir = diff.wrapping_mul(1 << 15).wrapping_add(mull2(*iir, 0x7f00));
        *fir = buf[i];
        buf[i] = (clipl32(*iir as i64 + (1 << 15)) >> 16) as i16;
    }
}

fn comp_autocorr(buf: &[i16], autocorr: &mut [i16]) {
    let mut vector = [0i16; LPC_FRAME];
    scale_vector(&mut vector, &buf[..LPC_FRAME]);
    for i in 0..LPC_FRAME {
        vector[i] = ((vector[i] as i32 * HAMMING_WINDOW[i] as i32 + (1 << 14)) >> 15) as i16;
    }
    let mut temp = dot_product_i64(&vector, &vector) as i32;
    temp = temp.wrapping_add(temp >> 10);
    let scale = normalize_bits(temp, 31);
    autocorr[0] =
        (clipl32(temp.wrapping_shl(scale as u32) as i64 + (1 << 15)) >> 16) as i16;
    if autocorr[0] == 0 {
        autocorr[1..=LPC_ORDER].fill(0);
    } else {
        for i in 1..=LPC_ORDER {
            temp = dot_product_i64(&vector[..LPC_FRAME - i], &vector[i..LPC_FRAME]) as i32;
            temp = mull2(temp.wrapping_mul(1 << scale), BINOMIAL_WINDOW[i - 1] as i32);
            autocorr[i] = (clipl32(temp as i64 + (1 << 15)) >> 16) as i16;
        }
    }
}

fn levinson_durbin(lpc: &mut [i16], autocorr: &[i16], error_in: i16) {
    let mut vector = [0i16; LPC_ORDER];
    let mut error = error_in;
    for i in 0..LPC_ORDER {
        let mut temp: i32 = 0;
        for j in 0..i {
            temp = temp.wrapping_sub(lpc[j] as i32 * autocorr[i - j - 1] as i32);
        }
        temp = (autocorr[i] as i32)
            .wrapping_mul(1 << 13) // autocorr[i] * (1 << 13) in C int
            .wrapping_add(temp)
            .wrapping_mul(1 << 3);
        if temp.wrapping_abs() >= (error as i32).wrapping_shl(16) {
            break;
        }
        let partial_corr = (temp / (error as i32).wrapping_shl(1)) as i16;
        lpc[i] = ((partial_corr as i32 + (1 << 1)) >> 2) as i16;
        temp = mull2(temp, partial_corr as i32);
        error = (clipl32(
            (error as i32).wrapping_shl(16) as i64 - temp as i64 + (1 << 15),
        ) >> 16) as i16;
        vector[..i].copy_from_slice(&lpc[..i]);
        for j in 0..i {
            temp = (partial_corr as i32)
                .wrapping_mul(vector[i - j - 1] as i32)
                .wrapping_mul(2);
            lpc[j] = (clipl32(
                (lpc[j] as i64).wrapping_mul(1 << 16) - temp as i64 + (1 << 15),
            ) >> 16) as i16;
        }
    }
}

fn comp_lpc_coeff(buf: &[i16], lpc: &mut [i16]) {
    let mut autocorr = [0i16; (LPC_ORDER + 1) * SUBFRAMES];
    let mut i = 0usize;
    for j in 0..SUBFRAMES {
        let base = j * (LPC_ORDER + 1);
        comp_autocorr(&buf[i..], &mut autocorr[base..base + LPC_ORDER + 1]);
        let mut row = [0i16; LPC_ORDER + 1];
        row.copy_from_slice(&autocorr[base..base + LPC_ORDER + 1]);
        levinson_durbin(
            &mut lpc[j * LPC_ORDER..(j + 1) * LPC_ORDER],
            &row[1..],
            row[0],
        );
        i += SUBFRAME_LEN;
    }
}

fn lpc2lsp(lpc: &[i16], prev_lsp: &[i16], lsp: &mut [i16]) {
    let mut f = [0i32; LPC_ORDER + 2];
    for i in 0..LPC_ORDER {
        lsp[i] = ((lpc[i] as i32 * BANDWIDTH_EXPAND[i] as i32 + (1 << 14)) >> 15) as i16;
    }
    f[0] = 1 << 25;
    f[1] = 1 << 25;
    for i in 0..LPC_ORDER / 2 {
        let sum = (lsp[i] as i32 + lsp[LPC_ORDER - 1 - i] as i32).wrapping_mul(1 << 12);
        let diff = (lsp[i] as i32 - lsp[LPC_ORDER - 1 - i] as i32).wrapping_mul(1 << 12);
        f[2 * i + 2] = (-f[2 * i]).wrapping_sub(sum);
        f[2 * i + 3] = f[2 * i + 1].wrapping_sub(diff);
    }
    f[LPC_ORDER] >>= 1;
    f[LPC_ORDER + 1] >>= 1;

    let mut max = 0i32;
    for &v in &f {
        max = max.max(v.wrapping_abs());
    }
    let shift = normalize_bits(max, 31);
    for v in f.iter_mut() {
        *v = clipl32((v.wrapping_shl(shift as u32)) as i64 + (1 << 15)) >> 16;
    }

    let mut p = 0usize;
    let mut temp: i32 = 0;
    for i in 0..=LPC_ORDER / 2 {
        temp = temp.wrapping_add(f[2 * i].wrapping_mul(G723_1_COS_TAB_FIRST_ELEMENT));
    }
    let mut prev_val = clipl32(temp.wrapping_shl(1) as i64);
    let mut count = 0usize;
    for i in 1..COS_TBL_SIZE / 2 {
        temp = 0;
        for j in 0..=LPC_ORDER / 2 {
            temp = temp.wrapping_add(
                f[LPC_ORDER - 2 * j + p].wrapping_mul(T::COS_TAB[i * j % COS_TBL_SIZE] as i32),
            );
        }
        let mut cur_val = clipl32(temp as i64 * 2); // C: av_clipl_int32(temp * 2) - int overflow is UB; gcc promotes to 64-bit
        if (cur_val ^ prev_val) < 0 {
            let abs_cur = cur_val.wrapping_abs();
            let abs_prev = prev_val.wrapping_abs();
            let mut sum = abs_cur.wrapping_add(abs_prev);
            let shift = normalize_bits(sum, 31);
            sum = sum.wrapping_shl(shift as u32);
            let abs_prev = abs_prev.wrapping_shl(shift as u32) >> 8;
            let denom = sum >> 16;
            let val = ((i as i32 - 1) << 7)
                + if denom != 0 { (abs_prev >> 1) / denom } else { 0 };
            lsp[count] = val as i16;
            count += 1;
            if count == LPC_ORDER {
                break;
            }
            p ^= 1;
            temp = 0;
            for j in 0..=LPC_ORDER / 2 {
                temp = temp.wrapping_add(
                    f[LPC_ORDER - 2 * j + p].wrapping_mul(T::COS_TAB[i * j % COS_TBL_SIZE] as i32),
                );
            }
            cur_val = clipl32(temp as i64 * 2);
        }
        prev_val = cur_val;
    }
    if count != LPC_ORDER {
        lsp[..LPC_ORDER].copy_from_slice(&prev_lsp[..LPC_ORDER]);
    }
}

fn lsp_band_row(num: usize, i: usize) -> &'static [i16] {
    match num {
        0 => &T::LSP_BAND0[i],
        1 => &T::LSP_BAND1[i],
        _ => &T::LSP_BAND2[i],
    }
}

fn lsp_quantize(lsp_index: &mut [u8; 3], lsp: &mut [i16], prev_lsp: &[i16]) {
    let mut weight = [0i16; LPC_ORDER];
    let d = lsp[1] as i32 - lsp[0] as i32;
    weight[0] = if d == 0 { i16::MAX } else { ((1 << 20) / d) as i16 };
    let d = lsp[LPC_ORDER - 1] as i32 - lsp[LPC_ORDER - 2] as i32;
    weight[LPC_ORDER - 1] = if d == 0 { i16::MAX } else { ((1 << 20) / d) as i16 };
    for i in 1..LPC_ORDER - 1 {
        let min = (lsp[i] as i32 - lsp[i - 1] as i32)
            .min(lsp[i + 1] as i32 - lsp[i] as i32) as i16;
        if min > 0x20 {
            weight[i] = ((1 << 20) / min as i32) as i16;
        } else {
            weight[i] = i16::MAX;
        }
    }
    let mut max = 0i16;
    for &w in &weight {
        max = max.max(w);
    }
    let shift = normalize_bits(max as i32, 15);
    for w in weight.iter_mut() {
        *w = (*w as i32).wrapping_shl(shift as u32) as i16;
    }

    for i in 0..LPC_ORDER {
        let pred = ((prev_lsp[i] as i32 - T::DC_LSP[i] as i32)
            .wrapping_mul(12288)
            .wrapping_add(1 << 14)
            >> 15) as i16;
        lsp[i] = lsp[i].wrapping_sub(T::DC_LSP[i].wrapping_add(pred));
    }

    macro_rules! get_index {
        ($num:expr, $offset:expr, $size:expr) => {{
            let mut max: i32 = -1;
            let mut temp = [0i16; 4];
            for i in 0..256usize {
                for j in 0..$size {
                    temp[j] = ((weight[j + $offset] as i32 * lsp_band_row($num, i)[j] as i32
                        + (1 << 14))
                        >> 15) as i16;
                }
                let mut error = g723_dot(&lsp[$offset..$offset + $size], &temp[..$size])
                    .wrapping_mul(2);
                error = error.wrapping_sub(g723_dot(lsp_band_row($num, i), &temp[..$size]));
                if error > max {
                    max = error;
                    lsp_index[$num] = i as u8;
                }
            }
        }};
    }
    get_index!(0, 0, 3);
    get_index!(1, 3, 3);
    get_index!(2, 6, 4);
}

/// Encoder-side `iir_filter` (g723_1enc.c): `src`/`dest` carry LPC_ORDER
/// samples of history before `start`.
fn iir_filter_enc(fir_coef: &[i16], iir_coef: &[i16], src: &[i16], dest: &mut [i16], start: usize) {
    for m in start..start + SUBFRAME_LEN {
        let mut filter: i64 = 0;
        for n in 1..=LPC_ORDER {
            let a = (fir_coef[n - 1] as i32).wrapping_mul(src[m - n] as i32);
            let b = (iir_coef[n - 1] as i32).wrapping_mul(dest[m - n] as i32);
            filter = filter.wrapping_sub(a.wrapping_sub(b) as i64);
        }
        let s = (src[m] as i32).wrapping_mul(1 << 16) as i64;
        dest[m] = (clipl32(s.wrapping_add(filter.wrapping_mul(1 << 3)).wrapping_add(1 << 15))
            >> 16) as i16;
    }
}

fn perceptual_filter(
    p: &mut G723EncCtx,
    flt_coef: &mut [i16],
    unq_lpc: &[i16],
    buf: &mut [i16],
) {
    let mut vector = [0i16; FRAME_LEN + LPC_ORDER];
    buf[..LPC_ORDER].copy_from_slice(&p.iir_mem);
    vector[..LPC_ORDER].copy_from_slice(&p.fir_mem);
    vector[LPC_ORDER..LPC_ORDER + FRAME_LEN]
        .copy_from_slice(&buf[LPC_ORDER..LPC_ORDER + FRAME_LEN]);

    let mut l = 0usize;
    let mut i = LPC_ORDER;
    for _j in 0..SUBFRAMES {
        for k in 0..LPC_ORDER {
            flt_coef[k + 2 * l] =
                ((unq_lpc[k + l] as i32 * PERCEPT_FLT_TBL[0][k] as i32 + (1 << 14)) >> 15)
                    as i16;
            flt_coef[k + 2 * l + LPC_ORDER] =
                ((unq_lpc[k + l] as i32 * PERCEPT_FLT_TBL[1][k] as i32 + (1 << 14)) >> 15)
                    as i16;
        }
        let mut fir = [0i16; LPC_ORDER];
        fir.copy_from_slice(&flt_coef[2 * l..2 * l + LPC_ORDER]);
        let mut iir = [0i16; LPC_ORDER];
        iir.copy_from_slice(&flt_coef[2 * l + LPC_ORDER..2 * l + 2 * LPC_ORDER]);
        iir_filter_enc(&fir, &iir, &vector, buf, i);
        l += LPC_ORDER;
        i += SUBFRAME_LEN;
    }
    p.iir_mem.copy_from_slice(&buf[FRAME_LEN..FRAME_LEN + LPC_ORDER]);
    p.fir_mem.copy_from_slice(&vector[FRAME_LEN..FRAME_LEN + LPC_ORDER]);
}

fn estimate_pitch(buf: &[i16], start: usize) -> i32 {
    let mut max_exp = 32i32;
    let mut max_ccr = 0x4000i32;
    let mut max_eng = 0x7fffi32;
    let mut index = PITCH_MIN;
    let mut offset = start as i32 - PITCH_MIN + 1;

    let mut orig_eng =
        dot_product_i64(&buf[offset as usize..offset as usize + HALF_FRAME_LEN],
                        &buf[offset as usize..offset as usize + HALF_FRAME_LEN]) as i32;

    for i in PITCH_MIN..=PITCH_MAX - 3 {
        offset -= 1;
        let o = offset as usize;
        orig_eng = orig_eng
            .wrapping_add((buf[o] as i32).wrapping_mul(buf[o] as i32))
            .wrapping_sub(
                (buf[o + HALF_FRAME_LEN] as i32).wrapping_mul(buf[o + HALF_FRAME_LEN] as i32),
            );
        let mut ccr = dot_product_i64(
            &buf[start..start + HALF_FRAME_LEN],
            &buf[o..o + HALF_FRAME_LEN],
        ) as i32;
        if ccr <= 0 {
            continue;
        }
        let mut exp = normalize_bits(ccr, 31);
        ccr = (clipl32(ccr.wrapping_shl(exp as u32) as i64 + (1 << 15)) >> 16) as i32;
        exp <<= 1;
        ccr = ccr.wrapping_mul(ccr);
        let temp = normalize_bits(ccr, 31);
        ccr = ccr.wrapping_shl(temp as u32) >> 16;
        exp += temp;
        let temp = normalize_bits(orig_eng, 31);
        let eng = (clipl32(orig_eng.wrapping_shl(temp as u32) as i64 + (1 << 15)) >> 16) as i32;
        exp -= temp;
        if ccr >= eng {
            exp -= 1;
            ccr >>= 1;
        }
        if exp > max_exp {
            continue;
        }
        let do_update = if exp + 1 < max_exp {
            true
        } else {
            let temp = if exp + 1 == max_exp { max_ccr >> 1 } else { max_ccr };
            let ccr_eng = ccr.wrapping_mul(max_eng);
            let diff = ccr_eng.wrapping_sub(eng.wrapping_mul(temp));
            diff > 0 && (i - index < PITCH_MIN || diff > ccr_eng >> 2)
        };
        if do_update {
            index = i;
            max_exp = exp;
            max_ccr = ccr;
            max_eng = eng;
        }
    }
    index
}

fn comp_harmonic_coeff(buf: &[i16], base: usize, pitch_lag: i32, hf: &mut HfParam) {
    let mut energy = [0i32; 15];
    let mut i = 0usize;
    let mut j = pitch_lag - 3;
    while j <= pitch_lag + 3 {
        let idx = (base as i32 - j) as usize;
        energy[i << 1] = dot_product_i64(
            &buf[idx..idx + SUBFRAME_LEN],
            &buf[idx..idx + SUBFRAME_LEN],
        ) as i32;
        energy[(i << 1) + 1] = dot_product_i64(
            &buf[base..base + SUBFRAME_LEN],
            &buf[idx..idx + SUBFRAME_LEN],
        ) as i32;
        i += 1;
        j += 1;
    }
    energy[14] = dot_product_i64(
        &buf[base..base + SUBFRAME_LEN],
        &buf[base..base + SUBFRAME_LEN],
    ) as i32;

    let mut max = 0i32;
    for &e in &energy {
        max = max.max(e.wrapping_abs());
    }
    let exp = normalize_bits(max, 31);
    for e in energy.iter_mut() {
        *e = (clipl32(e.wrapping_shl(exp as u32) as i64 + (1 << 15)) >> 16) as i32;
    }

    hf.index = -1;
    hf.gain = 0;
    let mut max_ccr = 1i32;
    let mut max_eng = 0x7fffi32;
    for i in 0..=6 {
        let eng = energy[i << 1];
        let mut ccr = energy[(i << 1) + 1];
        if ccr <= 0 {
            continue;
        }
        ccr = ccr.wrapping_mul(ccr).wrapping_add(1 << 14) >> 15;
        let diff = ccr.wrapping_mul(max_eng).wrapping_sub(eng.wrapping_mul(max_ccr));
        if diff > 0 {
            max_ccr = ccr;
            max_eng = eng;
            hf.index = i as i32;
        }
    }
    if hf.index == -1 {
        hf.index = pitch_lag;
        return;
    }
    let mut eng = energy[14].wrapping_mul(max_eng);
    eng = eng.wrapping_shr(2).wrapping_add(eng.wrapping_shr(3));
    let ccr = energy[(hf.index << 1) as usize + 1].wrapping_mul(energy[(hf.index << 1) as usize + 1]);
    if eng < ccr {
        eng = energy[(hf.index << 1) as usize + 1];
        if eng >= max_eng {
            hf.gain = 0x2800;
        } else {
            hf.gain = ((eng.wrapping_shl(15) / max_eng).wrapping_mul(0x2800).wrapping_add(1 << 14)) >> 15;
        }
    }
    hf.index += pitch_lag - 3;
}

fn harmonic_filter(hf: &HfParam, src: &[i16], base: usize, dest: &mut [i16]) {
    for i in 0..SUBFRAME_LEN {
        let s = at16(src, base as isize + i as isize - hf.index as isize);
        let temp = hf.gain.wrapping_mul(s as i32).wrapping_mul(2) as i64;
        dest[i] = (clipl32(
            (src[base + i] as i32).wrapping_mul(1 << 16) as i64 - temp + (1 << 15),
        ) >> 16) as i16;
    }
}

fn harmonic_noise_sub(hf: &HfParam, src: &[i16], base: usize, dest: &mut [i16]) {
    for i in 0..SUBFRAME_LEN {
        let s = at16(src, base as isize + i as isize - hf.index as isize);
        let temp = hf.gain.wrapping_mul(s as i32).wrapping_mul(2) as i64;
        let v = (dest[i] as i32)
            .wrapping_sub(src[base + i] as i32)
            .wrapping_mul(1 << 16) as i64;
        dest[i] = (clipl32(v.wrapping_add(temp).wrapping_add(1 << 15)) >> 16) as i16;
    }
}

#[allow(clippy::too_many_arguments)]
fn synth_percept_filter(
    qnt_lpc: &[i16],
    perf_lpc: &[i16],
    perf_fir: &mut [i16; LPC_ORDER],
    perf_iir: &mut [i16; LPC_ORDER],
    src: &[i16],
    dest: &mut [i16],
    start: usize,
    scale: i32,
) {
    let mut buf_16 = [0i16; SUBFRAME_LEN + LPC_ORDER];
    let mut buf = [0i64; SUBFRAME_LEN];
    let bptr = LPC_ORDER;
    buf_16[..LPC_ORDER].copy_from_slice(perf_fir);
    dest[start - LPC_ORDER..start].copy_from_slice(perf_iir);

    for i in 0..SUBFRAME_LEN {
        let mut temp: i64 = 0;
        for j in 1..=LPC_ORDER {
            let prod = (qnt_lpc[j - 1] as i32).wrapping_mul(buf_16[bptr + i - j] as i32);
            temp = temp.wrapping_sub(prod as i64);
        }
        buf[i] = (src[i] as i32).wrapping_mul(1 << 15) as i64
            + temp.wrapping_mul(1 << 3);
        buf_16[bptr + i] = (clipl32(buf[i] + (1 << 15)) >> 16) as i16;
    }
    for i in 0..SUBFRAME_LEN {
        let mut fir: i64 = 0;
        let mut iir: i64 = 0;
        for j in 1..=LPC_ORDER {
            fir = fir.wrapping_sub(
                (perf_lpc[j - 1] as i32).wrapping_mul(buf_16[bptr + i - j] as i32) as i64,
            );
            iir = iir.wrapping_add(
                (perf_lpc[j + LPC_ORDER - 1] as i32)
                    .wrapping_mul(dest[start + i - j] as i32) as i64,
            );
        }
        let v = buf[i]
            .wrapping_add(fir.wrapping_mul(1 << 3))
            .wrapping_mul(1i64.wrapping_shl(scale as u32))
            .wrapping_add(iir.wrapping_mul(1 << 3))
            .wrapping_add(1 << 15);
        dest[start + i] = (clipl32(v) >> 16) as i16;
    }
    perf_fir.copy_from_slice(&buf_16[SUBFRAME_LEN..SUBFRAME_LEN + LPC_ORDER]);
    perf_iir.copy_from_slice(&dest[start + SUBFRAME_LEN - LPC_ORDER..start + SUBFRAME_LEN]);
}

fn get_residual_enc(out: &mut [i16], prev_excitation: &[i16], lag: i32) {
    let mut offset = (PITCH_MAX - 2 - lag) as isize;
    out[0] = at16(prev_excitation, offset);
    out[1] = at16(prev_excitation, offset + 1);
    offset += 2;
    for i in 2..(SUBFRAME_LEN + PITCH_ORDER - 1) {
        out[i] = at16(prev_excitation, offset + ((i - 2) as i32 % lag) as isize);
    }
}

fn acb_search(
    p: &mut G723EncCtx,
    residual: &mut [i16],
    impulse_resp: &[i16],
    buf: &[i16],
    index: usize,
) {
    let mut flt_buf = [[0i16; SUBFRAME_LEN]; PITCH_ORDER];
    let mut cb_tbl: &[i16] = T::ACB_GAIN85;
    let mut ccr_buf = [0i32; PITCH_ORDER * SUBFRAMES << 2];
    let mut pitch_lag = p.pitch_lag[index >> 1];
    let mut acb_lag = 1i32;
    let mut acb_gain = 0i32;
    let odd_frame = (index & 1) as i32;
    let iter = 3 + odd_frame;
    let mut count = 0usize;
    let mut tbl_size = 85usize;

    if odd_frame == 0 {
        if pitch_lag == PITCH_MIN {
            pitch_lag += 1;
        } else {
            pitch_lag = pitch_lag.min(PITCH_MAX - 5);
        }
    }

    for i in 0..iter {
        get_residual_enc(residual, &p.prev_excitation, pitch_lag + i - 1);
        for j in 0..SUBFRAME_LEN {
            let mut temp: i64 = 0;
            for k in 0..=j {
                temp = temp.wrapping_add(
                    (residual[PITCH_ORDER - 1 + k] as i64) * (impulse_resp[j - k] as i64),
                );
            }
            flt_buf[PITCH_ORDER - 1][j] =
                (clipl32(temp.wrapping_mul(2).wrapping_add(1 << 15)) >> 16) as i16;
        }
        for j in (0..PITCH_ORDER - 1).rev() {
            flt_buf[j][0] = ((residual[j] as i32 + (1 << 1)) >> 2) as i16;
            for k in 1..SUBFRAME_LEN {
                let prod = (flt_buf[j + 1][k - 1] as i32)
                    .wrapping_mul(1 << 15)
                    .wrapping_add((residual[j] as i32).wrapping_mul(impulse_resp[k] as i32));
                flt_buf[j][k] =
                    (clipl32(prod as i64 * 2 + (1 << 15)) >> 16) as i16;
            }
        }
        for j in 0..PITCH_ORDER {
            let t = dot_product_i64(buf, &flt_buf[j]);
            ccr_buf[count] = clipl32(t * 2);
            count += 1;
        }
        for j in 0..PITCH_ORDER {
            ccr_buf[count] = g723_dot(&flt_buf[j], &flt_buf[j]);
            count += 1;
        }
        for j in 1..PITCH_ORDER {
            for k in 0..j {
                let t = dot_product_i64(&flt_buf[j], &flt_buf[k]);
                ccr_buf[count] = clipl32(t * 4);
                count += 1;
            }
        }
    }

    let mut max = 0i32;
    for &v in ccr_buf.iter().take(20 * iter as usize) {
        max = max.max(v.wrapping_abs());
    }
    let temp = normalize_bits(max, 31);
    for v in ccr_buf.iter_mut().take(20 * iter as usize) {
        *v = clipl32(v.wrapping_mul(1i32.wrapping_shl(temp as u32)) as i64 + (1 << 15)) >> 16;
    }

    max = 0;
    for i in 0..iter as usize {
        if (odd_frame == 0 && pitch_lag + i as i32 - 1 >= SUBFRAME_LEN as i32 - 2)
            || (odd_frame != 0 && pitch_lag >= SUBFRAME_LEN as i32 - 2)
        {
            cb_tbl = T::ACB_GAIN170;
            tbl_size = 170;
        }
        let mut k = 0usize;
        for j in 0..tbl_size {
            let mut t: i64 = 0;
            for l in 0..20 {
                t = t.wrapping_add(
                    ccr_buf[20 * i + l].wrapping_mul(cb_tbl[k + l] as i32) as i64,
                );
            }
            let t = clipl32(t);
            if t > max {
                max = t;
                acb_gain = j as i32;
                acb_lag = i as i32;
            }
            k += 20;
        }
    }

    if odd_frame == 0 {
        pitch_lag += acb_lag - 1;
        acb_lag = 1;
    }
    p.pitch_lag[index >> 1] = pitch_lag;
    p.subframe[index].ad_cb_lag = acb_lag;
    p.subframe[index].ad_cb_gain = acb_gain;
}

fn sub_acb_contrib(residual: &[i16], impulse_resp: &[i16], buf: &mut [i16]) {
    for i in 0..SUBFRAME_LEN {
        let mut temp: i64 = (buf[i] as i32).wrapping_mul(1 << 14) as i64;
        for j in 0..=i {
            temp = temp.wrapping_sub(residual[j] as i64 * impulse_resp[i - j] as i64);
        }
        buf[i] = (clipl32(temp.wrapping_mul(1 << 2).wrapping_add(1 << 15)) >> 16) as i16;
    }
}

fn get_fcb_param(
    optim: &mut FcbParam,
    impulse_resp: &[i16],
    buf: &[i16],
    pulse_cnt: usize,
    pitch_lag: i32,
) {
    let mut impulse_r = [0i16; SUBFRAME_LEN];
    let mut temp_corr = [0i16; SUBFRAME_LEN];
    let mut impulse_corr = [0i16; SUBFRAME_LEN];
    let mut ccr1 = [0i32; SUBFRAME_LEN];
    let mut ccr2 = [0i32; SUBFRAME_LEN];
    let mut param = FcbParam::default();

    impulse_r.copy_from_slice(&impulse_resp[..SUBFRAME_LEN]);
    param.dirac_train = 0;
    if pitch_lag < SUBFRAME_LEN as i32 - 2 {
        param.dirac_train = 1;
        gen_dirac_train(&mut impulse_r, pitch_lag);
    }
    for i in 0..SUBFRAME_LEN {
        temp_corr[i] = impulse_r[i] >> 1;
    }

    let mut temp: i64 = g723_dot(&temp_corr, &temp_corr) as i64;
    let mut scale = normalize_bits(temp as i32, 31);
    impulse_corr[0] = (clipl32((temp << scale) + (1 << 15)) >> 16) as i16;
    for i in 1..SUBFRAME_LEN {
        temp = g723_dot(&temp_corr[i..], &temp_corr[..SUBFRAME_LEN - i]) as i64;
        impulse_corr[i] =
            (clipl32(temp.wrapping_mul(1i32.wrapping_shl(scale as u32) as i64) + (1 << 15))
                >> 16) as i16;
    }

    scale -= 4;
    for i in 0..SUBFRAME_LEN {
        temp = g723_dot(&buf[i..], &impulse_r[..SUBFRAME_LEN - i]) as i64;
        if scale < 0 {
            ccr1[i] = (temp >> (-scale)) as i32;
        } else {
            ccr1[i] = clipl32(temp.wrapping_mul(1i32.wrapping_shl(scale as u32) as i64));
        }
    }

    for i in 0..GRID_SIZE {
        let mut max = 0i32;
        let mut j = i;
        while j < SUBFRAME_LEN {
            let t = ccr1[j].wrapping_abs() as i64;
            if t >= max as i64 {
                max = t as i32;
                param.pulse_pos[0] = j as i32;
            }
            j += GRID_SIZE;
        }

        let mut amp = max;
        let mut min = 1i32 << 30;
        let mut max_amp_index = GAIN_LEVELS as i32 - 2;
        let mut j = max_amp_index;
        while j >= 2 {
            let t = clipl32(((T::FIXED_CB_GAIN[j as usize] as i64) * impulse_corr[0] as i64) << 1) as i64;
            let t = t.wrapping_sub(amp as i64).wrapping_abs();
            if t < min as i64 {
                min = t as i32;
                max_amp_index = j;
            }
            j -= 1;
        }
        max_amp_index -= 1;

        for j in 1..5 {
            let mut k = i;
            while k < SUBFRAME_LEN {
                temp_corr[k] = 0;
                ccr2[k] = ccr1[k];
                k += GRID_SIZE;
            }
            param.amp_index = max_amp_index + j as i32 - 2;
            amp = T::FIXED_CB_GAIN[param.amp_index as usize] as i32;
            param.pulse_sign[0] = if ccr2[param.pulse_pos[0] as usize] < 0 {
                -amp
            } else {
                amp
            };
            temp_corr[param.pulse_pos[0] as usize] = 1;
            for k in 1..pulse_cnt {
                let mut max = i32::MIN;
                let mut l = i;
                while l < SUBFRAME_LEN {
                    if temp_corr[l] != 0 {
                        l += GRID_SIZE;
                        continue;
                    }
                    let pos = (l as i32 - param.pulse_pos[k - 1]).wrapping_abs() as usize;
                    let t = clipl32(impulse_corr[pos] as i64 * param.pulse_sign[k - 1] as i64 * 2);
                    ccr2[l] = (ccr2[l] as i64 - t as i64) as i32;
                    let t = ccr2[l].wrapping_abs();
                    if t > max {
                        max = t;
                        param.pulse_pos[k] = l as i32;
                    }
                    l += GRID_SIZE;
                }
                param.pulse_sign[k] = if ccr2[param.pulse_pos[k] as usize] < 0 {
                    -amp
                } else {
                    amp
                };
                temp_corr[param.pulse_pos[k] as usize] = 1;
            }

            temp_corr = [0i16; SUBFRAME_LEN];
            for k in 0..pulse_cnt {
                temp_corr[param.pulse_pos[k] as usize] = param.pulse_sign[k] as i16;
            }
            for k in (0..SUBFRAME_LEN).rev() {
                let mut t: i64 = 0;
                for l in 0..=k {
                    let prod = clipl32(temp_corr[l] as i64 * impulse_r[k - l] as i64 * 2);
                    t = clipl32(t + prod as i64) as i64;
                }
                temp_corr[k] = (t >> 14) as i16;
            }

            let mut err = 0i32;
            for k in 0..SUBFRAME_LEN {
                let prod = clipl32(buf[k] as i64 * temp_corr[k] as i64 * 2);
                err = clipl32(err as i64 - prod as i64);
                let prod = clipl32(temp_corr[k] as i64 * temp_corr[k] as i64);
                err = clipl32(err as i64 + prod as i64);
            }

            if (err as i64) < optim.min_err {
                optim.min_err = err as i64;
                optim.grid_index = i as i32;
                optim.amp_index = param.amp_index;
                optim.dirac_train = param.dirac_train;
                optim.pulse_sign = param.pulse_sign;
                optim.pulse_pos = param.pulse_pos;
            }
        }
    }
}

fn pack_fcb_param(subfrm: &mut Subframe, optim: &FcbParam, buf: &[i16], pulse_cnt: usize) {
    let mut j = (PULSE_MAX - pulse_cnt) as i32;
    subfrm.pulse_sign = 0;
    subfrm.pulse_pos = 0;
    for i in 0..SUBFRAME_LEN >> 1 {
        let val = buf[optim.grid_index as usize + (i << 1)] as i32;
        if val == 0 {
            subfrm.pulse_pos = subfrm
                .pulse_pos
                .wrapping_add(T::COMBINATORIAL_TABLE[j as usize][i]);
        } else {
            subfrm.pulse_sign <<= 1;
            if val < 0 {
                subfrm.pulse_sign += 1;
            }
            j += 1;
            if j == PULSE_MAX as i32 {
                break;
            }
        }
    }
    subfrm.amp_index = optim.amp_index;
    subfrm.grid_index = optim.grid_index;
    subfrm.dirac_train = optim.dirac_train;
}

fn fcb_search(p: &mut G723EncCtx, impulse_resp: &[i16], buf: &mut [i16], index: usize) {
    let pulse_cnt = PULSES_PER_SUBFRAME[index];
    let mut optim = FcbParam::default();
    optim.min_err = 1i64 << 31;
    get_fcb_param(&mut optim, impulse_resp, buf, pulse_cnt, SUBFRAME_LEN as i32);
    if p.pitch_lag[index >> 1] < SUBFRAME_LEN as i32 - 2 {
        let lag = p.pitch_lag[index >> 1];
        get_fcb_param(&mut optim, impulse_resp, buf, pulse_cnt, lag);
    }

    buf[..SUBFRAME_LEN].fill(0);
    for i in 0..pulse_cnt {
        buf[optim.pulse_pos[i] as usize] = optim.pulse_sign[i] as i16;
    }
    pack_fcb_param(&mut p.subframe[index], &optim, buf, pulse_cnt);
    if optim.dirac_train != 0 {
        gen_dirac_train(buf, p.pitch_lag[index >> 1]);
    }
}

fn pack_bitstream(p: &G723EncCtx, pb: &mut PutBitContext) {
    pb.put_bits_le(2, 0); // info_bits
    pb.put_bits_le(8, p.lsp_index[2] as u64);
    pb.put_bits_le(8, p.lsp_index[1] as u64);
    pb.put_bits_le(8, p.lsp_index[0] as u64);
    pb.put_bits_le(7, (p.pitch_lag[0] - PITCH_MIN) as u64);
    pb.put_bits_le(2, p.subframe[1].ad_cb_lag as u64);
    pb.put_bits_le(7, (p.pitch_lag[1] - PITCH_MIN) as u64);
    pb.put_bits_le(2, p.subframe[3].ad_cb_lag as u64);
    for i in 0..SUBFRAMES {
        let mut temp = p.subframe[i].ad_cb_gain * GAIN_LEVELS as i32 + p.subframe[i].amp_index;
        if p.cur_rate == RATE_6300 {
            temp += p.subframe[i].dirac_train << 11;
        }
        pb.put_bits_le(12, temp as u64);
    }
    for i in 0..SUBFRAMES {
        pb.put_bits_le(1, p.subframe[i].grid_index as u64);
    }
    if p.cur_rate == RATE_6300 {
        pb.put_bits_le(1, 0); // reserved bit
        let temp = (p.subframe[0].pulse_pos >> 16) * 810
            + (p.subframe[1].pulse_pos >> 14) * 90
            + (p.subframe[2].pulse_pos >> 16) * 9
            + (p.subframe[3].pulse_pos >> 14);
        pb.put_bits_le(13, temp as u64);
        pb.put_bits_le(16, (p.subframe[0].pulse_pos & 0xffff) as u64);
        pb.put_bits_le(14, (p.subframe[1].pulse_pos & 0x3fff) as u64);
        pb.put_bits_le(16, (p.subframe[2].pulse_pos & 0xffff) as u64);
        pb.put_bits_le(14, (p.subframe[3].pulse_pos & 0x3fff) as u64);
        pb.put_bits_le(6, p.subframe[0].pulse_sign as u64);
        pb.put_bits_le(5, p.subframe[1].pulse_sign as u64);
        pb.put_bits_le(6, p.subframe[2].pulse_sign as u64);
        pb.put_bits_le(5, p.subframe[3].pulse_sign as u64);
    }
}

/// G.723.1 encoder (g723_1enc.c). Upstream 9.1 only implements the 6.3 kbit/s
/// mode: `-b:a 5300` is rejected with AVERROR_PATCHWELCOME.
pub struct G723Encoder {
    ctx: G723EncCtx,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
}

impl Default for G723Encoder {
    fn default() -> Self {
        Self {
            ctx: G723EncCtx::default(),
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl G723Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->frame_size` set by `g723_1_encode_init`.
    #[must_use]
    pub fn frame_size(&self) -> usize {
        FRAME_LEN
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Vec<u8> {
        let p = &mut self.ctx;
        let mut unq_lpc = [0i16; LPC_ORDER * SUBFRAMES];
        let mut qnt_lpc = [0i16; LPC_ORDER * SUBFRAMES];
        let mut cur_lsp = [0i16; LPC_ORDER];
        let mut weighted_lpc = [0i16; LPC_ORDER * SUBFRAMES << 1];
        let mut vector = [0i16; FRAME_LEN + PITCH_MAX as usize];
        let mut hf = [HfParam::default(); 4];

        // av_memdup + highpass_filter: C always processes FRAME_LEN samples;
        // a short final frame is zero-extended here instead of reading past
        // the allocated input.
        let mut input = [0i16; FRAME_LEN];
        let n = frame.nb_samples.max(0) as usize;
        let plane = frame.plane(0);
        for i in 0..n.min(FRAME_LEN) {
            if 2 * i + 1 < plane.len() {
                input[i] = i16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]);
            }
        }
        highpass_filter(&mut input, &mut p.hpf_fir_mem, &mut p.hpf_iir_mem);

        vector[..HALF_FRAME_LEN].copy_from_slice(&p.prev_data);
        vector[HALF_FRAME_LEN..HALF_FRAME_LEN + FRAME_LEN].copy_from_slice(&input);
        comp_lpc_coeff(&vector, &mut unq_lpc);
        lpc2lsp(&unq_lpc[LPC_ORDER * 3..], &p.prev_lsp, &mut cur_lsp);
        lsp_quantize(&mut p.lsp_index, &mut cur_lsp, &p.prev_lsp);

        vector[LPC_ORDER..LPC_ORDER + SUBFRAME_LEN]
            .copy_from_slice(&p.prev_data[SUBFRAME_LEN..HALF_FRAME_LEN]);
        vector[LPC_ORDER + SUBFRAME_LEN..LPC_ORDER + SUBFRAME_LEN + HALF_FRAME_LEN + SUBFRAME_LEN]
            .copy_from_slice(&input[..HALF_FRAME_LEN + SUBFRAME_LEN]);
        p.prev_data.copy_from_slice(&input[HALF_FRAME_LEN..HALF_FRAME_LEN * 2]);
        input.copy_from_slice(&vector[LPC_ORDER..LPC_ORDER + FRAME_LEN]);

        perceptual_filter(p, &mut weighted_lpc, &unq_lpc, &mut vector);

        input.copy_from_slice(&vector[LPC_ORDER..LPC_ORDER + FRAME_LEN]);
        vector[..PITCH_MAX as usize].copy_from_slice(&p.prev_weight_sig);
        vector[PITCH_MAX as usize..PITCH_MAX as usize + FRAME_LEN].copy_from_slice(&input);
        let scaled = vector;
        scale_vector(&mut vector, &scaled);

        p.pitch_lag[0] = estimate_pitch(&vector, PITCH_MAX as usize);
        p.pitch_lag[1] = estimate_pitch(&vector, PITCH_MAX as usize + HALF_FRAME_LEN);

        let mut i = PITCH_MAX as usize;
        for j in 0..SUBFRAMES {
            let lag = p.pitch_lag[j >> 1];
            comp_harmonic_coeff(&vector, i, lag, &mut hf[j]);
            i += SUBFRAME_LEN;
        }

        vector[..PITCH_MAX as usize].copy_from_slice(&p.prev_weight_sig);
        vector[PITCH_MAX as usize..PITCH_MAX as usize + FRAME_LEN].copy_from_slice(&input);
        p.prev_weight_sig
            .copy_from_slice(&vector[FRAME_LEN..FRAME_LEN + PITCH_MAX as usize]);

        let mut i = 0usize;
        for j in 0..SUBFRAMES {
            let h = hf[j];
            harmonic_filter(&h, &vector, PITCH_MAX as usize + i, &mut input[i..i + SUBFRAME_LEN]);
            i += SUBFRAME_LEN;
        }

        inverse_quant(&mut cur_lsp, &p.prev_lsp, &mut p.lsp_index, false);
        lsp_interpolate(&mut qnt_lpc, &cur_lsp, &p.prev_lsp);
        p.prev_lsp.copy_from_slice(&cur_lsp);

        let mut offset = 0usize;
        for i in 0..SUBFRAMES {
            let mut impulse_resp = [0i16; SUBFRAME_LEN];
            let mut residual = [0i16; SUBFRAME_LEN + PITCH_ORDER - 1];
            let mut flt_in = [0i16; SUBFRAME_LEN];
            let mut zero_fir = [0i16; LPC_ORDER];
            let mut zero_iir = [0i16; LPC_ORDER];

            vector[..PITCH_MAX as usize].fill(0);
            flt_in[0] = 1 << 13;
            synth_percept_filter(
                &qnt_lpc[offset..offset + LPC_ORDER],
                &weighted_lpc[offset * 2..offset * 2 + 2 * LPC_ORDER],
                &mut zero_fir,
                &mut zero_iir,
                &flt_in,
                &mut vector,
                PITCH_MAX as usize,
                1,
            );

            let h = hf[i];
            harmonic_filter(&h, &vector, PITCH_MAX as usize, &mut impulse_resp);

            flt_in[0] = 0;
            let mut fir = p.perf_fir_mem;
            let mut iir = p.perf_iir_mem;
            synth_percept_filter(
                &qnt_lpc[offset..offset + LPC_ORDER],
                &weighted_lpc[offset * 2..offset * 2 + 2 * LPC_ORDER],
                &mut fir,
                &mut iir,
                &flt_in,
                &mut vector,
                PITCH_MAX as usize,
                0,
            );

            vector[..PITCH_MAX as usize].copy_from_slice(&p.harmonic_mem);
            harmonic_noise_sub(&h, &vector, PITCH_MAX as usize, &mut input[i * SUBFRAME_LEN..]);

            acb_search(p, &mut residual, &impulse_resp, &input[i * SUBFRAME_LEN..], i);
            let lag = p.pitch_lag[i >> 1];
            let sub = p.subframe[i].clone();
            gen_acb_excitation(&mut residual, &p.prev_excitation, lag, &sub, p.cur_rate);
            sub_acb_contrib(&residual, &impulse_resp, &mut input[i * SUBFRAME_LEN..]);

            fcb_search(p, &impulse_resp, &mut input[i * SUBFRAME_LEN..], i);

            gen_acb_excitation(&mut impulse_resp, &p.prev_excitation, lag, &sub, RATE_6300);

            p.prev_excitation.copy_within(SUBFRAME_LEN.., 0);
            for j in 0..SUBFRAME_LEN {
                let idx = i * SUBFRAME_LEN + j;
                input[idx] = clipi16(input[idx] as i32 * 2 + impulse_resp[j] as i32);
            }
            p.prev_excitation[PITCH_MAX as usize - SUBFRAME_LEN..]
                .copy_from_slice(&input[i * SUBFRAME_LEN..i * SUBFRAME_LEN + SUBFRAME_LEN]);

            synth_percept_filter(
                &qnt_lpc[offset..offset + LPC_ORDER],
                &weighted_lpc[offset * 2..offset * 2 + 2 * LPC_ORDER],
                &mut p.perf_fir_mem,
                &mut p.perf_iir_mem,
                &input[i * SUBFRAME_LEN..],
                &mut vector,
                PITCH_MAX as usize,
                0,
            );

            p.harmonic_mem.copy_within(SUBFRAME_LEN.., 0);
            p.harmonic_mem[PITCH_MAX as usize - SUBFRAME_LEN..].copy_from_slice(
                &vector[PITCH_MAX as usize..PITCH_MAX as usize + SUBFRAME_LEN],
            );

            offset += LPC_ORDER;
        }

        let mut pb = PutBitContext::with_capacity(FRAME_SIZE_TAB[0]);
        pack_bitstream(p, &mut pb);
        pb.flush_put_bits();
        pb.output().to_vec()
    }
}

impl Encoder for G723Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.sample_rate != 8000 {
            // g723_1_encode_init: only 8000 Hz
            return Err(AVERROR_EINVAL);
        }
        let bit_rate = if par.bit_rate > 0 { par.bit_rate } else { 6300 };
        match bit_rate {
            6300 => {}
            5300 => return Err(AVERROR_PATCHWELCOME),
            _ => return Err(AVERROR_EINVAL),
        }
        if par.format >= 0 && par.format != rustmpeg_util::AV_SAMPLE_FMT_S16 {
            return Err(AVERROR_EINVAL);
        }
        self.ctx = G723EncCtx::default();
        self.par = Some(par.clone());
        self.queue.clear();
        self.flushed = false;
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
                pkt.duration = FRAME_LEN as i64;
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
        AV_CODEC_ID_G723_1
    }

    fn name(&self) -> &'static str {
        "g723_1"
    }
}
