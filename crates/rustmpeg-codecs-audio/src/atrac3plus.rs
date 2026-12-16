//! ATRAC3+ decoder, clean-room port of FFmpeg release/9.1
//! `libavcodec/atrac3plus.c`, `atrac3plusdec.c`, `atrac3plusdsp.c` and the
//! common gain-compensation helper from `atrac.c`.
//!
//! Supported:
//! - mono and stereo channel units, plus the multichannel block layouts
//!   upstream supports (3, 4, 6, 7 and 8 channels; 5 is rejected by
//!   upstream too),
//! - 44.1 kHz and 48 kHz streams (the decoding path itself is
//!   sample-rate independent; the rate is container metadata),
//! - GHA tonal components, gain compensation, power compensation,
//!   joint-stereo channel swapping / coefficient negation,
//! - both IMDCT window shapes and the polyphase (IPQF) synthesis.
//!
//! Not supported (matching upstream limits or documented deviations):
//! - ATRAC3+ AL (Advanced Lossless) extension data: only the core
//!   lossy layer is decoded, the lossless residual is ignored,
//! - channel-unit extension (upstream returns `AVERROR_PATCHWELCOME`),
//! - GHA amplitude mode 0 (upstream returns `AVERROR_PATCHWELCOME`).
//!
//! Extradata: upstream `atrac3plusdec.c` does not read extradata at all;
//! block alignment, channel layout and sample rate come from the codec
//! parameters (Sony OpenMG / RIFF WAV containers). This port matches that
//! behaviour and ignores `par.extradata`.
//!
//! Notes:
//! - Frames carrying more than 48 GHA sine waves are rejected with
//!   `AVERROR_INVALIDDATA`, exactly like upstream's check in
//!   `decode_band_numwavs()`.
//!
//! Deviations forced by Rust safety (malformed input only, never
//! bitstream-conforming data): out-of-range table indices produced by a
//! corrupt VLC are clamped/ignored instead of performing the out-of-bounds
//! accesses the C code would do, and the few C envelope-window writes that
//! can run past their 128-sample buffer are bounds-checked.

#[path = "atrac3plus_tables.rs"]
mod tables;

use tables::{
    atrac3p_ct_cbs, atrac3p_ct_restricted_to_full, atrac3p_gain_cbs, atrac3p_gain_xlats,
    atrac3p_qu_num_to_seg, atrac3p_qu_to_subband, atrac3p_sf_cbs, atrac3p_sf_shapes,
    atrac3p_sf_weights, atrac3p_sf_xlats, atrac3p_spectra_cbs, atrac3p_spectra_tabs,
    atrac3p_spectra_xlats, atrac3p_subband_to_num_powgrps, atrac3p_tone_cbs, atrac3p_tone_xlats,
    atrac3p_wl_cbs, atrac3p_wl_ct_xlats, atrac3p_wl_shapes, atrac3p_wl_weights,
    ff_atrac3p_mant_tab, ff_atrac3p_qu_to_spec_pos, ff_atrac3p_sf_tab, ipqf_coeffs1, ipqf_coeffs2,
    noise_tab, pwc_levs, subband_to_qu,
};

use rustmpeg_bitstream::{sign_extend32, GetBitContext, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC3P;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

const ATRAC3P_SUBBANDS: usize = 16;
const ATRAC3P_SUBBAND_SAMPLES: usize = 128;
const ATRAC3P_FRAME_SAMPLES: usize = 2048;
const PQF_FIR_LEN: usize = 12;
const POWER_COMP_OFF: u8 = 15;

const CH_UNIT_MONO: usize = 0;
const CH_UNIT_STEREO: usize = 1;
const CH_UNIT_EXTENSION: usize = 2;
const CH_UNIT_TERMINATOR: usize = 3;

const CHANNEL_MAP: [[usize; 8]; 8] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 2, 0, 0, 0, 0, 0],
    [0, 1, 2, 3, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 2, 4, 5, 3, 0, 0],
    [0, 1, 2, 4, 5, 6, 3, 0],
    [0, 1, 2, 4, 5, 6, 7, 3],
];

/// `AtracGainInfo`.
#[derive(Clone, Copy)]
struct GainInfo {
    num_points: i32,
    lev_code: [i32; 7],
    loc_code: [i32; 7],
}

impl Default for GainInfo {
    fn default() -> Self {
        GainInfo {
            num_points: 0,
            lev_code: [0; 7],
            loc_code: [0; 7],
        }
    }
}

/// `Atrac3pWaveEnvelope`.
#[derive(Clone, Copy, Default)]
struct WaveEnvelope {
    has_start_point: bool,
    has_stop_point: bool,
    start_pos: i32,
    stop_pos: i32,
}

/// `Atrac3pWavesData`.
#[derive(Clone, Copy, Default)]
struct WavesData {
    pend_env: WaveEnvelope,
    curr_env: WaveEnvelope,
    num_wavs: i32,
    start_index: usize,
}

/// `Atrac3pWaveParam`.
#[derive(Clone, Copy, Default)]
struct WaveParam {
    freq_index: i32,
    amp_sf: i32,
    amp_index: i32,
    phase_index: i32,
}

/// `Atrac3pWaveSynthParams`.
#[derive(Clone, Copy)]
struct WaveSynthParams {
    tones_present: bool,
    amplitude_mode: bool,
    num_tone_bands: i32,
    tone_sharing: [u8; ATRAC3P_SUBBANDS],
    tone_master: [u8; ATRAC3P_SUBBANDS],
    invert_phase: [u8; ATRAC3P_SUBBANDS],
    tones_index: i32,
    waves: [WaveParam; 48],
}

impl Default for WaveSynthParams {
    fn default() -> Self {
        WaveSynthParams {
            tones_present: false,
            amplitude_mode: false,
            num_tone_bands: 0,
            tone_sharing: [0; ATRAC3P_SUBBANDS],
            tone_master: [0; ATRAC3P_SUBBANDS],
            invert_phase: [0; ATRAC3P_SUBBANDS],
            tones_index: 0,
            waves: [WaveParam::default(); 48],
        }
    }
}

/// `Atrac3pChanParams` (per-channel state, incl. two-frame histories).
struct ChanParams {
    ch_num: usize,
    num_coded_vals: usize,
    fill_mode: usize,
    split_point: i32,
    table_type: usize,
    qu_wordlen: [i32; 32],
    qu_sf_idx: [i32; 32],
    qu_tab_idx: [i32; 32],
    spectrum: [i16; 2048],
    power_levs: [u8; 5],

    wnd_shape: [u8; ATRAC3P_SUBBANDS],
    wnd_shape_prev: [u8; ATRAC3P_SUBBANDS],

    gain_data: [GainInfo; ATRAC3P_SUBBANDS],
    gain_data_prev: [GainInfo; ATRAC3P_SUBBANDS],
    num_gain_subbands: i32,

    tones_info: [WavesData; ATRAC3P_SUBBANDS],
    tones_info_prev: [WavesData; ATRAC3P_SUBBANDS],
}

impl ChanParams {
    fn new(ch_num: usize) -> Self {
        ChanParams {
            ch_num,
            num_coded_vals: 0,
            fill_mode: 0,
            split_point: 0,
            table_type: 0,
            qu_wordlen: [0; 32],
            qu_sf_idx: [0; 32],
            qu_tab_idx: [0; 32],
            spectrum: [0; 2048],
            power_levs: [POWER_COMP_OFF; 5],
            wnd_shape: [0; ATRAC3P_SUBBANDS],
            wnd_shape_prev: [0; ATRAC3P_SUBBANDS],
            gain_data: [GainInfo::default(); ATRAC3P_SUBBANDS],
            gain_data_prev: [GainInfo::default(); ATRAC3P_SUBBANDS],
            num_gain_subbands: 0,
            tones_info: [WavesData::default(); ATRAC3P_SUBBANDS],
            tones_info_prev: [WavesData::default(); ATRAC3P_SUBBANDS],
        }
    }
}

/// `Atrac3pIPQFChannelCtx`.
struct IpqfCtx {
    buf1: [[f32; 8]; PQF_FIR_LEN * 2],
    buf2: [[f32; 8]; PQF_FIR_LEN * 2],
    pos: usize,
}

impl IpqfCtx {
    fn new() -> Self {
        IpqfCtx {
            buf1: [[0.0; 8]; PQF_FIR_LEN * 2],
            buf2: [[0.0; 8]; PQF_FIR_LEN * 2],
            pos: 0,
        }
    }
}

/// `Atrac3pChanUnitCtx`.
struct ChanUnitCtx {
    unit_type: usize,
    num_quant_units: usize,
    num_subbands: usize,
    used_quant_units: usize,
    num_coded_subbands: usize,
    mute_flag: bool,
    use_full_table: bool,
    #[allow(dead_code)]
    noise_present: bool,
    #[allow(dead_code)]
    noise_level_index: i32,
    #[allow(dead_code)]
    noise_table_index: i32,
    swap_channels: [u8; ATRAC3P_SUBBANDS],
    negate_coeffs: [u8; ATRAC3P_SUBBANDS],
    channels: [ChanParams; 2],

    waves_info: WaveSynthParams,
    waves_info_prev: WaveSynthParams,

    ipqf_ctx: [IpqfCtx; 2],
    prev_buf: [[f32; ATRAC3P_FRAME_SAMPLES]; 2],
}

impl ChanUnitCtx {
    fn new() -> Self {
        ChanUnitCtx {
            unit_type: 0,
            num_quant_units: 0,
            num_subbands: 0,
            used_quant_units: 0,
            num_coded_subbands: 0,
            mute_flag: false,
            use_full_table: false,
            noise_present: false,
            noise_level_index: 0,
            noise_table_index: 0,
            swap_channels: [0; ATRAC3P_SUBBANDS],
            negate_coeffs: [0; ATRAC3P_SUBBANDS],
            channels: [ChanParams::new(0), ChanParams::new(1)],
            waves_info: WaveSynthParams::default(),
            waves_info_prev: WaveSynthParams::default(),
            ipqf_ctx: [IpqfCtx::new(), IpqfCtx::new()],
            prev_buf: [[0.0; ATRAC3P_FRAME_SAMPLES]; 2],
        }
    }
}

/// Static VLC tables (`ff_atrac3p_init_vlcs`).
struct At3pVlcs {
    wl: Vec<VlcTable>,
    sf: Vec<VlcTable>,
    ct: Vec<VlcTable>,
    spec: Vec<VlcTable>,
    gain: Vec<VlcTable>,
    tone: Vec<VlcTable>,
}

/// Precomputed DSP tables (`ff_atrac3p_init_dsp_static` + gain tables).
struct Dsp {
    sine_table: [f32; 2048],
    hann_window: [f32; 256],
    amp_sf_tab: [f32; 64],
    sine64: [f32; 64],
    sine128: [f32; 128],
    gain_tab1: [f32; 16],
    gain_tab2: [f32; 31],
}

impl Dsp {
    fn new() -> Self {
        let mut d = Dsp {
            sine_table: [0.0; 2048],
            hann_window: [0.0; 256],
            amp_sf_tab: [0.0; 64],
            sine64: [0.0; 64],
            sine128: [0.0; 128],
            gain_tab1: [0.0; 16],
            gain_tab2: [0.0; 31],
        };
        let twopi = 2.0 * std::f64::consts::PI;
        for i in 0..2048 {
            d.sine_table[i] = (twopi * i as f64 / 2048.0).sin() as f32;
        }
        for i in 0..256 {
            d.hann_window[i] = ((1.0 - (twopi * i as f64 / 256.0).cos()) * 0.5) as f32;
        }
        for i in 0..64 {
            d.amp_sf_tab[i] = ((i as f32 - 3.0) / 4.0).exp2();
        }
        for i in 0..64 {
            d.sine64[i] = ((i as f64 + 0.5) * (std::f64::consts::PI / 128.0)).sin() as f32;
        }
        for i in 0..128 {
            d.sine128[i] = ((i as f64 + 0.5) * (std::f64::consts::PI / 256.0)).sin() as f32;
        }
        // ff_atrac_init_gain_compensation(gctx, 6, 2)
        for i in 0..16 {
            d.gain_tab1[i] = (2.0f32).powf(6.0 - i as f32);
        }
        for i in -15..=15i32 {
            d.gain_tab2[(i + 15) as usize] = (-(i as f32) / 4.0).exp2();
        }
        d
    }
}

/// `av_log2` for the integer values used here (0 maps to 0 like C).
fn log2_i(v: i32) -> i32 {
    if v <= 0 {
        0
    } else {
        31 - (v as u32).leading_zeros() as i32
    }
}

fn get_vlc(vlc: &VlcTable, gb: &mut GetBitContext) -> i32 {
    vlc.get_vlc2(gb, 1)
}

fn build_canonical_huff(cb: &[i8], xlat: &[u8], xoff: &mut usize) -> Result<VlcTable, i32> {
    let mut lens: Vec<i8> = Vec::new();
    for b in 1..=12i8 {
        // Upstream build_canonical_huff takes `const uint8_t *cb` but is
        // called with the int8_t spectra codebooks: the counts are
        // reinterpreted as unsigned (e.g. 172, not -84).
        let cnt = cb.get((b - 1) as usize).copied().unwrap_or(0) as u8 as i32;
        for _ in 0..cnt {
            lens.push(b);
        }
    }
    let index = lens.len();
    let max_len = *lens.last().ok_or(AVERROR_INVALIDDATA)? as i32;
    if *xoff + index > xlat.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let syms: Vec<i32> = xlat[*xoff..*xoff + index]
        .iter()
        .map(|&v| v as i32)
        .collect();
    *xoff += index;
    VlcTable::init_from_lengths(max_len, &lens, Some(&syms), 0)
}

fn build_u8_vlc_set(cbs: &[[u8; 12]], xlats: &[u8]) -> Result<Vec<VlcTable>, i32> {
    let mut off = 0usize;
    let mut out = Vec::with_capacity(cbs.len());
    for cb in cbs {
        let cb_i: [i8; 12] = std::array::from_fn(|k| cb[k] as i8);
        out.push(build_canonical_huff(&cb_i, xlats, &mut off)?);
    }
    Ok(out)
}

impl At3pVlcs {
    fn new() -> Result<Self, i32> {
        // Word-length and code-table tables share one xlat array and are
        // built interleaved (atrac3plus.c: wl then ct for each i).
        let mut wl = Vec::with_capacity(4);
        let mut ct = Vec::with_capacity(4);
        let mut off = 0usize;
        for i in 0..4 {
            let wl_cb: [i8; 12] = std::array::from_fn(|k| atrac3p_wl_cbs[i][k] as i8);
            wl.push(build_canonical_huff(
                &wl_cb,
                &atrac3p_wl_ct_xlats,
                &mut off,
            )?);
            let ct_cb: [i8; 12] = std::array::from_fn(|k| atrac3p_ct_cbs[i][k] as i8);
            ct.push(build_canonical_huff(
                &ct_cb,
                &atrac3p_wl_ct_xlats,
                &mut off,
            )?);
        }

        let sf = build_u8_vlc_set(&atrac3p_sf_cbs, &atrac3p_sf_xlats)?;
        let gain = build_u8_vlc_set(&atrac3p_gain_cbs, &atrac3p_gain_xlats)?;
        let tone = build_u8_vlc_set(&atrac3p_tone_cbs, &atrac3p_tone_xlats)?;

        let mut spec: Vec<VlcTable> = Vec::with_capacity(112);
        let mut off = 0usize;
        for cb in atrac3p_spectra_cbs.iter() {
            if cb[0] >= 0 {
                spec.push(build_canonical_huff(cb, &atrac3p_spectra_xlats, &mut off)?);
            } else {
                let idx = (-cb[0]) as usize;
                let reused = spec.get(idx).ok_or(AVERROR_INVALIDDATA)?.clone();
                spec.push(reused);
            }
        }
        Ok(At3pVlcs {
            wl,
            sf,
            ct,
            spec,
            gain,
            tone,
        })
    }
}

// ---------------------------------------------------------------------------
// IMDCT / windowing / IPQF
// ---------------------------------------------------------------------------

/// Direct f64 half-IMDCT with the `av_tx` FLOAT MDCT layout (same formula as
/// the ATRAC1 port): n input coefficients produce n output samples.
fn imdct_half(inp: &[f32], out: &mut [f32], scale: f64) {
    let n = inp.len();
    let half = n / 2;
    let phase = std::f64::consts::PI / (4.0 * n as f64);
    for i in 0..half {
        let i_d = phase * (2.0 * n as f64 - 2.0 * i as f64 - 1.0);
        let i_u = phase * (3.0 * n as f64 + 2.0 * i as f64 + 1.0);
        let mut sd = 0.0f64;
        let mut su = 0.0f64;
        for (j, &x) in inp.iter().enumerate() {
            if x != 0.0 {
                let a = 2.0 * j as f64 + 1.0;
                sd += x as f64 * (a * i_d).cos();
                su += x as f64 * (a * i_u).cos();
            }
        }
        out[i] = (sd * scale) as f32;
        out[half + i] = (-su * scale) as f32;
    }
}

/// `AV_TX_FULL_IMDCT` of length 128 (output 256).
fn imdct_full_128(inp: &[f32; 128], out: &mut [f32; 256], scale: f64) {
    let mut half = [0f32; 128];
    imdct_half(inp, &mut half, scale);
    out[64..192].copy_from_slice(&half);
    for i in 0..64 {
        let lo = out[128 - i - 1];
        let hi = out[128 + i];
        out[i] = -lo;
        out[255 - i] = hi;
    }
}

/// `vector_fmul_reverse` for an in-place buffer.
fn fmul_reverse(buf: &mut [f32], win: &[f32], len: usize) {
    for i in 0..len {
        buf[i] *= win[len - 1 - i];
    }
}

/// `ff_atrac3p_imdct`.
fn atrac3p_imdct(
    dsp: &Dsp,
    p_in: &mut [f32; ATRAC3P_SUBBAND_SAMPLES],
    p_out: &mut [f32; 256],
    wind_id: usize,
    sb: usize,
) {
    if sb & 1 != 0 {
        for i in 0..ATRAC3P_SUBBAND_SAMPLES / 2 {
            p_in.swap(i, ATRAC3P_SUBBAND_SAMPLES - 1 - i);
        }
    }

    imdct_full_128(p_in, p_out, -1.0);

    if wind_id & 2 != 0 {
        p_out[0..32].fill(0.0);
        for i in 0..64 {
            p_out[32 + i] *= dsp.sine64[i];
        }
    } else {
        for i in 0..128 {
            p_out[i] *= dsp.sine128[i];
        }
    }

    if wind_id & 1 != 0 {
        fmul_reverse(&mut p_out[160..224], &dsp.sine64, 64);
        p_out[224..256].fill(0.0);
    } else {
        fmul_reverse(&mut p_out[128..], &dsp.sine128, 128);
    }
}

/// `ff_atrac3p_ipqf`.
fn atrac3p_ipqf(hist: &mut IpqfCtx, input: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    let mut idct_in = [0f32; ATRAC3P_SUBBANDS];
    let mut idct_out = [0f32; ATRAC3P_SUBBANDS];

    for s in 0..ATRAC3P_SUBBAND_SAMPLES {
        for sb in 0..ATRAC3P_SUBBANDS {
            idct_in[sb] = input[sb * ATRAC3P_SUBBAND_SAMPLES + s];
        }
        imdct_half(&idct_in, &mut idct_out, 32.0 / 32768.0);

        for i in 0..8 {
            hist.buf1[hist.pos][i] = idct_out[i + 8];
            hist.buf2[hist.pos][i] = idct_out[7 - i];
        }

        let mut pos_now = hist.pos;
        let mut pos_next = (pos_now + 1) % (PQF_FIR_LEN * 2);

        for t in 0..PQF_FIR_LEN {
            for i in 0..8 {
                out[s * 16 + i] += hist.buf1[pos_now][i] * ipqf_coeffs1[t][i]
                    + hist.buf2[pos_next][i] * ipqf_coeffs2[t][i];
                out[s * 16 + i + 8] += hist.buf1[pos_now][7 - i] * ipqf_coeffs1[t][i + 8]
                    + hist.buf2[pos_next][7 - i] * ipqf_coeffs2[t][i + 8];
            }
            pos_now = (pos_now + 2) % (PQF_FIR_LEN * 2);
            pos_next = (pos_now + 1) % (PQF_FIR_LEN * 2);
        }

        hist.pos = (hist.pos + PQF_FIR_LEN * 2 - 1) % (PQF_FIR_LEN * 2);
    }
}

// ---------------------------------------------------------------------------
// Gain compensation (atrac.c)
// ---------------------------------------------------------------------------

fn gain_compensation(
    dsp: &Dsp,
    input: &[f32],
    prev: &mut [f32],
    gc_now: &GainInfo,
    gc_next: &GainInfo,
    out: &mut [f32],
) {
    let num_samples = ATRAC3P_SUBBAND_SAMPLES;
    let gc_scale = if gc_next.num_points != 0 {
        let lev = gc_next.lev_code[0].clamp(0, 15) as usize;
        dsp.gain_tab1[lev]
    } else {
        1.0
    };

    if gc_now.num_points == 0 {
        for pos in 0..num_samples {
            out[pos] = input[pos] * gc_scale + prev[pos];
        }
    } else {
        let mut pos = 0usize;
        for i in 0..gc_now.num_points.max(0) as usize {
            let lastpos = (gc_now.loc_code[i].max(0) as usize) << 2;
            let lev_idx = gc_now.lev_code[i].clamp(0, 15) as usize;
            let mut lev = dsp.gain_tab1[lev_idx];
            let next_lev = if i + 1 < gc_now.num_points.max(0) as usize {
                gc_now.lev_code[i + 1]
            } else {
                6
            };
            let idx2 = (next_lev - gc_now.lev_code[i] + 15).clamp(0, 30) as usize;
            let gain_inc = dsp.gain_tab2[idx2];

            while pos < lastpos && pos < num_samples {
                out[pos] = (input[pos] * gc_scale + prev[pos]) * lev;
                pos += 1;
            }
            let end = (lastpos + 4).min(num_samples);
            while pos < end {
                out[pos] = (input[pos] * gc_scale + prev[pos]) * lev;
                lev *= gain_inc;
                pos += 1;
            }
        }
        for pos2 in pos..num_samples {
            out[pos2] = input[pos2] * gc_scale + prev[pos2];
        }
    }

    prev.copy_from_slice(&input[num_samples..2 * num_samples]);
}

// ---------------------------------------------------------------------------
// Power compensation
// ---------------------------------------------------------------------------

fn subband_to_powgrp(sb: usize) -> usize {
    // atrac3plusdsp.c: subband_to_powgrp[16]
    const SUBBAND_TO_POWGRP: [usize; ATRAC3P_SUBBANDS] =
        [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4];
    SUBBAND_TO_POWGRP[sb.min(ATRAC3P_SUBBANDS - 1)]
}

fn power_compensation(
    chan: &ChanParams,
    chan_swapped: &ChanParams,
    sp: &mut [f32],
    rng_index: usize,
    sb: usize,
) {
    let powgrp = subband_to_powgrp(sb);
    if chan_swapped.power_levs[powgrp] == POWER_COMP_OFF {
        return;
    }

    let mut pwcsp = [0f32; ATRAC3P_SUBBAND_SAMPLES];
    for i in 0..ATRAC3P_SUBBAND_SAMPLES {
        pwcsp[i] = noise_tab[(rng_index + i) & 0x3FF];
    }

    let g1 = &chan_swapped.gain_data[sb];
    let g2 = &chan_swapped.gain_data_prev[sb];

    let gain_lev = if g1.num_points > 0 {
        6 - g1.lev_code[0]
    } else {
        0
    };

    let mut gcv = 0i32;
    for i in 0..g2.num_points.max(0) as usize {
        gcv = gcv.max(gain_lev - (g2.lev_code[i] - 6));
    }
    for i in 0..g1.num_points.max(0) as usize {
        gcv = gcv.max(6 - g1.lev_code[i]);
    }

    let gcv_shift = gcv.clamp(0, 30) as u32;
    let grp_lev = pwc_levs[chan_swapped.power_levs[powgrp] as usize] / (1i32 << gcv_shift) as f32;

    let qu_start = subband_to_qu[sb] as usize + if sb == 0 { 2 } else { 0 };
    let qu_end = subband_to_qu[sb + 1] as usize;
    for qu in qu_start..qu_end {
        if chan.qu_wordlen[qu] <= 0 {
            continue;
        }
        let wl = (chan.qu_wordlen[qu] & 7) as usize;
        let sf = (chan.qu_sf_idx[qu] & 0x3F) as usize;
        let qu_lev =
            ff_atrac3p_sf_tab[sf] * ff_atrac3p_mant_tab[wl] / (1i32 << wl) as f32 * grp_lev;

        let dst_off = ff_atrac3p_qu_to_spec_pos[qu] as usize;
        let nsp = (ff_atrac3p_qu_to_spec_pos[qu + 1] - ff_atrac3p_qu_to_spec_pos[qu]) as usize;
        for i in 0..nsp {
            if dst_off + i < sp.len() {
                sp[dst_off + i] += pwcsp[i] * qu_lev;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tonal components (GHA)
// ---------------------------------------------------------------------------

fn dequant_phase(ph: i32) -> i32 {
    (ph & 0x1F) << 6
}

#[allow(clippy::too_many_arguments)]
fn waves_synth(
    dsp: &Dsp,
    synth_param: &WaveSynthParams,
    waves_info: &WavesData,
    envelope: &WaveEnvelope,
    invert_phase: bool,
    reg_offset: i32,
    out: &mut [f32; 128],
) {
    for wn in 0..waves_info.num_wavs.max(0) as usize {
        let idx = waves_info.start_index + wn;
        if idx >= synth_param.waves.len() {
            break;
        }
        let wp = &synth_param.waves[idx];

        let amp = dsp.amp_sf_tab[(wp.amp_sf & 0x3F) as usize]
            * if !synth_param.amplitude_mode {
                (wp.amp_index + 1) as f32 / 15.13
            } else {
                1.0
            };

        let inc = wp.freq_index & 0x7FF;
        let mut pos = (dequant_phase(wp.phase_index)
            .wrapping_sub((reg_offset ^ 128).wrapping_mul(inc)))
            & 2047;

        for i in 0..128 {
            out[i] += dsp.sine_table[pos as usize] * amp;
            pos = (pos + inc) & 2047;
        }
    }

    if invert_phase {
        for v in out.iter_mut() {
            *v *= -1.0;
        }
    }

    if envelope.has_start_point {
        let pos = (envelope.start_pos << 2) - reg_offset;
        if pos > 0 && pos <= 128 {
            let pos = pos as usize;
            out[..pos].fill(0.0);
            if !envelope.has_stop_point || envelope.start_pos != envelope.stop_pos {
                let taps = [(pos, 0usize), (pos + 1, 32), (pos + 2, 64), (pos + 3, 96)];
                for (p, w) in taps {
                    if p < 128 {
                        out[p] *= dsp.hann_window[w];
                    }
                }
            }
        }
    }

    if envelope.has_stop_point {
        let pos = ((envelope.stop_pos + 1) << 2) - reg_offset;
        if pos > 0 && pos <= 128 {
            let pos = pos as usize;
            let taps = [
                (pos, 4usize, 96usize),
                (pos, 3, 64),
                (pos, 2, 32),
                (pos, 1, 0),
            ];
            for (p, back, w) in taps {
                if p >= back {
                    out[p - back] *= dsp.hann_window[w];
                }
            }
            if pos < 128 {
                out[pos..].fill(0.0);
            }
        }
    }
}

fn generate_tones(
    dsp: &Dsp,
    ch: &mut ChanParams,
    sb: usize,
    waves_info: &WaveSynthParams,
    waves_info_prev: &WaveSynthParams,
    out: &mut [f32],
) {
    let mut wavreg1 = [0f32; 128];
    let mut wavreg2 = [0f32; 128];

    let ch_num = ch.ch_num as u8;
    let tones_now = ch.tones_info_prev[sb];
    let tones_next = &mut ch.tones_info[sb];

    // reconstruct full envelopes for both overlapping regions
    if tones_next.pend_env.has_start_point
        && tones_next.pend_env.start_pos < tones_next.pend_env.stop_pos
    {
        tones_next.curr_env.has_start_point = true;
        tones_next.curr_env.start_pos = tones_next.pend_env.start_pos + 32;
    } else if tones_now.pend_env.has_start_point {
        tones_next.curr_env.has_start_point = true;
        tones_next.curr_env.start_pos = tones_now.pend_env.start_pos;
    } else {
        tones_next.curr_env.has_start_point = false;
        tones_next.curr_env.start_pos = 0;
    }

    if tones_now.pend_env.has_stop_point
        && tones_now.pend_env.stop_pos >= tones_next.curr_env.start_pos
    {
        tones_next.curr_env.has_stop_point = true;
        tones_next.curr_env.stop_pos = tones_now.pend_env.stop_pos;
    } else if tones_next.pend_env.has_stop_point {
        tones_next.curr_env.has_stop_point = true;
        tones_next.curr_env.stop_pos = tones_next.pend_env.stop_pos + 32;
    } else {
        tones_next.curr_env.has_stop_point = false;
        tones_next.curr_env.stop_pos = 64;
    }

    let reg1_env_nonzero = tones_now.curr_env.stop_pos >= 32;
    let reg2_env_nonzero = tones_next.curr_env.start_pos < 32;

    if tones_now.num_wavs != 0 && reg1_env_nonzero {
        waves_synth(
            dsp,
            waves_info_prev,
            &tones_now,
            &tones_now.curr_env,
            (waves_info_prev.invert_phase[sb] & ch_num) != 0,
            128,
            &mut wavreg1,
        );
    }

    if tones_next.num_wavs != 0 && reg2_env_nonzero {
        waves_synth(
            dsp,
            waves_info,
            tones_next,
            &tones_next.curr_env,
            (waves_info.invert_phase[sb] & ch_num) != 0,
            0,
            &mut wavreg2,
        );
    }

    if tones_now.num_wavs != 0 && tones_next.num_wavs != 0 && reg1_env_nonzero && reg2_env_nonzero {
        for i in 0..128 {
            wavreg1[i] *= dsp.hann_window[128 + i];
            wavreg2[i] *= dsp.hann_window[i];
        }
    } else {
        if tones_now.num_wavs != 0 && !tones_now.curr_env.has_stop_point {
            for i in 0..128 {
                wavreg1[i] *= dsp.hann_window[128 + i];
            }
        }
        if tones_next.num_wavs != 0 && !tones_next.curr_env.has_start_point {
            for i in 0..128 {
                wavreg2[i] *= dsp.hann_window[i];
            }
        }
    }

    for i in 0..128 {
        if i < out.len() {
            out[i] += wavreg1[i] + wavreg2[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Bitstream parsing (atrac3plus.c)
// ---------------------------------------------------------------------------

fn num_coded_units(
    gb: &mut GetBitContext,
    chan: &mut ChanParams,
    num_quant_units: usize,
) -> Result<(), i32> {
    chan.fill_mode = gb.get_bits(2) as usize;
    if chan.fill_mode == 0 {
        chan.num_coded_vals = num_quant_units;
    } else {
        chan.num_coded_vals = gb.get_bits(5) as usize;
        if chan.num_coded_vals > num_quant_units {
            return Err(AVERROR_INVALIDDATA);
        }
        if chan.fill_mode == 3 {
            chan.split_point = gb.get_bits(2) as i32 + ((chan.ch_num as i32) << 1) + 1;
        }
    }
    Ok(())
}

fn add_wordlen_weights(
    chan: &mut ChanParams,
    num_quant_units: usize,
    wtab_idx: usize,
) -> Result<(), i32> {
    let tab_idx = chan.ch_num * 3 + wtab_idx - 1;
    if tab_idx >= atrac3p_wl_weights.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let weights_tab = &atrac3p_wl_weights[tab_idx];
    for i in 0..num_quant_units {
        chan.qu_wordlen[i] += weights_tab[i] as i32;
        if !(0..=7).contains(&chan.qu_wordlen[i]) {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(())
}

fn subtract_sf_weights(
    chan: &mut ChanParams,
    used_quant_units: usize,
    wtab_idx: usize,
) -> Result<(), i32> {
    if wtab_idx == 0 || wtab_idx - 1 >= atrac3p_sf_weights.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let weights_tab = &atrac3p_sf_weights[wtab_idx - 1];
    for i in 0..used_quant_units {
        chan.qu_sf_idx[i] -= weights_tab[i] as i32;
        if !(0..=63).contains(&chan.qu_sf_idx[i]) {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(())
}

fn unpack_vq_shape(start_val: i32, shape_vec: &[i8], dst: &mut [i32], num_values: usize) {
    let n = num_values.min(dst.len());
    if n == 0 {
        return;
    }
    for d in dst.iter_mut().take(n.min(3)) {
        *d = start_val;
    }
    for i in 3..n {
        let seg = atrac3p_qu_num_to_seg[i.min(31)] as usize;
        let shape = if seg >= 1 && seg - 1 < shape_vec.len() {
            shape_vec[seg - 1] as i32
        } else {
            0
        };
        dst[i] = start_val - shape;
    }
}

fn decode_channel_wordlen(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
) -> Result<(), i32> {
    let num_qu = ctx.num_quant_units;
    let mut weight_idx = 0usize;
    let ref_wl = ctx.channels[0].qu_wordlen;
    let chan = &mut ctx.channels[ch_num];
    chan.fill_mode = 0;

    match gb.get_bits(2) {
        0 => {
            for i in 0..num_qu {
                chan.qu_wordlen[i] = gb.get_bits(3) as i32;
            }
        }
        1 => {
            if ch_num == 1 {
                num_coded_units(gb, chan, num_qu)?;
                if chan.num_coded_vals > 0 {
                    let tab = &vlc.wl[(gb.get_bits(2) as usize) & 3];
                    for i in 0..chan.num_coded_vals.min(32) {
                        let delta = get_vlc(tab, gb);
                        chan.qu_wordlen[i] = ref_wl[i].wrapping_add(delta) & 7;
                    }
                }
            } else {
                weight_idx = gb.get_bits(2) as usize;
                num_coded_units(gb, chan, num_qu)?;
                if chan.num_coded_vals > 0 {
                    let pos = gb.get_bits(5) as usize;
                    if pos > chan.num_coded_vals {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let delta_bits = gb.get_bits(2) as i32;
                    let min_val = gb.get_bits(3) as i32;
                    for i in 0..pos.min(32) {
                        chan.qu_wordlen[i] = gb.get_bits(3) as i32;
                    }
                    for i in pos..chan.num_coded_vals.min(32) {
                        chan.qu_wordlen[i] = (min_val + gb.get_bitsz(delta_bits) as i32) & 7;
                    }
                }
            }
        }
        2 => {
            num_coded_units(gb, chan, num_qu)?;
            if ch_num == 1 && chan.num_coded_vals > 0 {
                let tab = &vlc.wl[(gb.get_bits(2) as usize) & 3];
                let delta = get_vlc(tab, gb);
                chan.qu_wordlen[0] = ref_wl[0].wrapping_add(delta) & 7;
                for i in 1..chan.num_coded_vals.min(32) {
                    let diff = ref_wl[i] - ref_wl[i - 1];
                    let delta = get_vlc(tab, gb);
                    chan.qu_wordlen[i] = chan.qu_wordlen[i - 1]
                        .wrapping_add(diff)
                        .wrapping_add(delta)
                        & 7;
                }
            } else if chan.num_coded_vals > 0 {
                let flag = gb.get_bits1();
                let tab = &vlc.wl[(gb.get_bits(1) as usize) & 1];
                let start_val = gb.get_bits(3) as usize;
                let shape_idx = (gb.get_bits(4) as usize) & 15;
                unpack_vq_shape(
                    start_val as i32,
                    &atrac3p_wl_shapes[start_val & 7][shape_idx],
                    &mut chan.qu_wordlen,
                    chan.num_coded_vals,
                );
                if flag == 0 {
                    for i in 0..chan.num_coded_vals.min(32) {
                        let delta = get_vlc(tab, gb);
                        chan.qu_wordlen[i] = chan.qu_wordlen[i].wrapping_add(delta) & 7;
                    }
                } else {
                    let mut i = 0usize;
                    while i + 1 < chan.num_coded_vals.min(32) {
                        if gb.get_bits1() == 0 {
                            let d0 = get_vlc(tab, gb);
                            chan.qu_wordlen[i] = chan.qu_wordlen[i].wrapping_add(d0) & 7;
                            let d1 = get_vlc(tab, gb);
                            chan.qu_wordlen[i + 1] = chan.qu_wordlen[i + 1].wrapping_add(d1) & 7;
                        }
                        i += 2;
                    }
                    if chan.num_coded_vals & 1 != 0 && i < 32 {
                        let d = get_vlc(tab, gb);
                        chan.qu_wordlen[i] = chan.qu_wordlen[i].wrapping_add(d) & 7;
                    }
                }
            }
        }
        _ => {
            weight_idx = gb.get_bits(2) as usize;
            num_coded_units(gb, chan, num_qu)?;
            if chan.num_coded_vals > 0 {
                let tab = &vlc.wl[(gb.get_bits(2) as usize) & 3];
                chan.qu_wordlen[0] = gb.get_bits(3) as i32;
                for i in 1..chan.num_coded_vals.min(32) {
                    let delta = get_vlc(tab, gb);
                    chan.qu_wordlen[i] = chan.qu_wordlen[i - 1].wrapping_add(delta) & 7;
                }
            }
        }
    }

    if chan.fill_mode == 2 {
        for i in chan.num_coded_vals..num_qu {
            if i < 32 {
                chan.qu_wordlen[i] = if ch_num == 1 {
                    gb.get_bits1() as i32
                } else {
                    1
                };
            }
        }
    } else if chan.fill_mode == 3 {
        let mut pos = if ch_num == 1 {
            chan.num_coded_vals as i32 + chan.split_point
        } else {
            num_qu as i32 - chan.split_point
        };
        pos = pos.clamp(0, 32);
        for i in chan.num_coded_vals..pos as usize {
            if i < 32 {
                chan.qu_wordlen[i] = 1;
            }
        }
    }

    if weight_idx != 0 {
        return add_wordlen_weights(chan, num_qu, weight_idx);
    }
    Ok(())
}

fn decode_quant_wordlen(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) -> Result<(), i32> {
    for ch_num in 0..num_channels {
        ctx.channels[ch_num].qu_wordlen = [0; 32];
        decode_channel_wordlen(gb, vlc, ctx, ch_num)?;
    }

    // scan for last non-zero coeff and set number of used quant units
    let mut used = 0usize;
    for i in (0..ctx.num_quant_units).rev() {
        if ctx.channels[0].qu_wordlen[i] != 0
            || (num_channels == 2 && ctx.channels[1].qu_wordlen[i] != 0)
        {
            used = i + 1;
            break;
        }
    }
    ctx.used_quant_units = used;
    Ok(())
}

fn decode_channel_sf_idx(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
) -> Result<(), i32> {
    let used_qu = ctx.used_quant_units;
    let mut weight_idx = 0usize;
    let ref_sf = ctx.channels[0].qu_sf_idx;
    let chan = &mut ctx.channels[ch_num];

    match gb.get_bits(2) {
        0 => {
            for i in 0..used_qu {
                chan.qu_sf_idx[i] = gb.get_bits(6) as i32;
            }
        }
        1 => {
            if ch_num == 1 {
                let tab = &vlc.sf[(gb.get_bits(2) as usize) & 3];
                for i in 0..used_qu {
                    let delta = get_vlc(tab, gb);
                    chan.qu_sf_idx[i] = ref_sf[i].wrapping_add(delta) & 0x3F;
                }
            } else {
                weight_idx = gb.get_bits(2) as usize;
                if weight_idx == 3 {
                    let start_val = gb.get_bits(6) as i32;
                    let shape = (gb.get_bits(6) as usize) & 63;
                    unpack_vq_shape(
                        start_val,
                        &atrac3p_sf_shapes[shape],
                        &mut chan.qu_sf_idx,
                        used_qu,
                    );
                    let num_long_vals = gb.get_bits(5) as usize;
                    let delta_bits = gb.get_bits(2) as i32;
                    let min_val = gb.get_bits(4) as i32 - 7;
                    for i in 0..num_long_vals.min(used_qu) {
                        chan.qu_sf_idx[i] = (chan.qu_sf_idx[i] + gb.get_bits(4) as i32 - 7) & 0x3F;
                    }
                    for i in num_long_vals..used_qu {
                        chan.qu_sf_idx[i] =
                            (chan.qu_sf_idx[i] + min_val + gb.get_bitsz(delta_bits) as i32) & 0x3F;
                    }
                } else {
                    let num_long_vals = gb.get_bits(5) as usize;
                    let delta_bits = gb.get_bits(3) as i32;
                    let min_val = gb.get_bits(6) as i32;
                    if num_long_vals > used_qu || delta_bits == 7 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 0..num_long_vals {
                        chan.qu_sf_idx[i] = gb.get_bits(6) as i32;
                    }
                    for i in num_long_vals..used_qu {
                        chan.qu_sf_idx[i] = (min_val + gb.get_bitsz(delta_bits) as i32) & 0x3F;
                    }
                }
            }
        }
        2 => {
            if ch_num == 1 {
                let tab = &vlc.sf[(gb.get_bits(2) as usize) & 3];
                let delta = get_vlc(tab, gb);
                chan.qu_sf_idx[0] = ref_sf[0].wrapping_add(delta) & 0x3F;
                for i in 1..used_qu {
                    let diff = ref_sf[i] - ref_sf[i - 1];
                    let delta = get_vlc(tab, gb);
                    chan.qu_sf_idx[i] =
                        chan.qu_sf_idx[i - 1].wrapping_add(diff).wrapping_add(delta) & 0x3F;
                }
            } else {
                let tab = &vlc.sf[((gb.get_bits(2) as usize) & 3) + 4];
                let start_val = gb.get_bits(6) as i32;
                let shape = (gb.get_bits(6) as usize) & 63;
                unpack_vq_shape(
                    start_val,
                    &atrac3p_sf_shapes[shape],
                    &mut chan.qu_sf_idx,
                    used_qu,
                );
                for i in 0..used_qu {
                    let delta = get_vlc(tab, gb);
                    chan.qu_sf_idx[i] = (chan.qu_sf_idx[i] + sign_extend32(delta as u32, 4)) & 0x3F;
                }
            }
        }
        _ => {
            if ch_num == 1 {
                for i in 0..used_qu {
                    chan.qu_sf_idx[i] = ref_sf[i];
                }
            } else {
                weight_idx = gb.get_bits(2) as usize;
                let vlc_sel = (gb.get_bits(2) as usize) & 3;
                let mut tab_idx = vlc_sel;
                if weight_idx == 3 {
                    tab_idx = vlc_sel + 4;
                    let start_val = gb.get_bits(6) as i32;
                    let shape = (gb.get_bits(6) as usize) & 63;
                    unpack_vq_shape(
                        start_val,
                        &atrac3p_sf_shapes[shape],
                        &mut chan.qu_sf_idx,
                        used_qu,
                    );
                    let mut diff = (gb.get_bits(4) as i32 + 56) & 0x3F;
                    chan.qu_sf_idx[0] = (chan.qu_sf_idx[0] + diff) & 0x3F;
                    for i in 1..used_qu {
                        let delta = get_vlc(&vlc.sf[tab_idx], gb);
                        diff = (diff + sign_extend32(delta as u32, 4)) & 0x3F;
                        chan.qu_sf_idx[i] = (diff + chan.qu_sf_idx[i]) & 0x3F;
                    }
                } else {
                    chan.qu_sf_idx[0] = gb.get_bits(6) as i32;
                    for i in 1..used_qu {
                        let delta = get_vlc(&vlc.sf[tab_idx], gb);
                        chan.qu_sf_idx[i] = chan.qu_sf_idx[i - 1].wrapping_add(delta) & 0x3F;
                    }
                }
            }
        }
    }

    if weight_idx != 0 && weight_idx < 3 {
        return subtract_sf_weights(chan, used_qu, weight_idx);
    }
    Ok(())
}

fn decode_scale_factors(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) -> Result<(), i32> {
    if ctx.used_quant_units == 0 {
        return Ok(());
    }
    for ch_num in 0..num_channels {
        ctx.channels[ch_num].qu_sf_idx = [0; 32];
        decode_channel_sf_idx(gb, vlc, ctx, ch_num)?;
    }
    Ok(())
}

fn get_num_ct_values(gb: &mut GetBitContext, used_quant_units: usize) -> Result<usize, i32> {
    if gb.get_bits1() != 0 {
        let num_coded_vals = gb.get_bits(5) as usize;
        if num_coded_vals > used_quant_units {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(num_coded_vals)
    } else {
        Ok(used_quant_units)
    }
}

fn decode_channel_code_tab(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
) -> Result<(), i32> {
    let mask = if ctx.use_full_table { 7 } else { 3 };
    let use_full_table = ctx.use_full_table;
    let used_qu = ctx.used_quant_units;
    let ref_wl = ctx.channels[0].qu_wordlen;
    let ref_tab = ctx.channels[0].qu_tab_idx;
    let chan = &mut ctx.channels[ch_num];

    chan.table_type = gb.get_bits1() as usize;

    let mode = gb.get_bits(2);
    match mode {
        0 => {
            let num_bits = use_full_table as i32 + 2;
            let num_vals = get_num_ct_values(gb, used_qu)?;
            for i in 0..num_vals {
                if chan.qu_wordlen[i] != 0 {
                    chan.qu_tab_idx[i] = gb.get_bits(num_bits) as i32;
                } else if ch_num == 1 && ref_wl[i] != 0 {
                    chan.qu_tab_idx[i] = gb.get_bits1() as i32;
                }
            }
        }
        1 => {
            let tab = if use_full_table {
                &vlc.ct[1]
            } else {
                &vlc.ct[0]
            };
            let num_vals = get_num_ct_values(gb, used_qu)?;
            for i in 0..num_vals {
                if chan.qu_wordlen[i] != 0 {
                    chan.qu_tab_idx[i] = get_vlc(tab, gb);
                } else if ch_num == 1 && ref_wl[i] != 0 {
                    chan.qu_tab_idx[i] = gb.get_bits1() as i32;
                }
            }
        }
        2 => {
            let (tab_idx, delta_idx) = if use_full_table { (1, 2) } else { (0, 0) };
            let mut pred = 0i32;
            let num_vals = get_num_ct_values(gb, used_qu)?;
            for i in 0..num_vals {
                if chan.qu_wordlen[i] != 0 {
                    let v = if i == 0 {
                        get_vlc(&vlc.ct[tab_idx], gb)
                    } else {
                        let dv = get_vlc(&vlc.ct[delta_idx], gb);
                        pred.wrapping_add(dv) & mask
                    };
                    chan.qu_tab_idx[i] = v;
                } else if ch_num == 1 && ref_wl[i] != 0 {
                    chan.qu_tab_idx[i] = gb.get_bits1() as i32;
                }
                pred = chan.qu_tab_idx[i];
            }
        }
        _ => {
            if ch_num == 1 {
                let tab = if use_full_table {
                    &vlc.ct[3]
                } else {
                    &vlc.ct[0]
                };
                let num_vals = get_num_ct_values(gb, used_qu)?;
                for i in 0..num_vals {
                    if chan.qu_wordlen[i] != 0 {
                        chan.qu_tab_idx[i] = ref_tab[i].wrapping_add(get_vlc(tab, gb)) & mask;
                    } else if ref_wl[i] != 0 {
                        chan.qu_tab_idx[i] = gb.get_bits1() as i32;
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_code_table_indexes(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) -> Result<(), i32> {
    if ctx.used_quant_units == 0 {
        return Ok(());
    }
    ctx.use_full_table = gb.get_bits1() != 0;
    for ch_num in 0..num_channels {
        ctx.channels[ch_num].qu_tab_idx = [0; 32];
        decode_channel_code_tab(gb, vlc, ctx, ch_num)?;
    }
    Ok(())
}

fn decode_qu_spectra(
    gb: &mut GetBitContext,
    tab: &tables::SpecCodeTab,
    vlc: &VlcTable,
    out: &mut [i16],
    num_specs: usize,
) {
    let group_size = tab.group_size as usize;
    let num_coeffs = tab.num_coeffs as usize;
    let bits = tab.bits as i32;
    let is_signed = tab.is_signed != 0;
    let mask: u32 = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };

    let mut pos = 0usize;
    while pos < num_specs {
        if group_size == 1 || gb.get_bits1() != 0 {
            for _ in 0..group_size {
                let mut val = get_vlc(vlc, gb) as u32;
                for _ in 0..num_coeffs {
                    let mut cf = (val & mask) as i32;
                    if is_signed {
                        cf = sign_extend32(cf as u32, bits);
                    } else if cf != 0 && gb.get_bits1() != 0 {
                        cf = -cf;
                    }
                    if pos < out.len() {
                        out[pos] = cf as i16;
                    }
                    pos += 1;
                    val >>= bits.min(31);
                }
            }
        } else {
            pos += group_size * num_coeffs;
        }
    }
}

fn decode_spectrum(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) {
    for ch_num in 0..num_channels {
        ctx.channels[ch_num].spectrum = [0; 2048];
        ctx.channels[ch_num].power_levs = [POWER_COMP_OFF; 5];
    }

    let use_full_table = ctx.use_full_table;
    let num_coded_subbands = ctx.num_coded_subbands;
    let used_qu = ctx.used_quant_units;

    for ch_num in 0..num_channels {
        let master_wl = ctx.channels[0].qu_wordlen;
        let master_spec = ctx.channels[0].spectrum;
        let chan = &mut ctx.channels[ch_num];

        for qu in 0..used_qu {
            let off = ff_atrac3p_qu_to_spec_pos[qu] as usize;
            let num_specs =
                (ff_atrac3p_qu_to_spec_pos[qu + 1] - ff_atrac3p_qu_to_spec_pos[qu]) as usize;
            let wordlen = chan.qu_wordlen[qu];
            let mut codetab = chan.qu_tab_idx[qu];
            if wordlen != 0 {
                if !use_full_table {
                    let wl_idx = ((wordlen - 1) & 7) as usize;
                    let ct_idx = (codetab & 3) as usize;
                    codetab = atrac3p_ct_restricted_to_full[chan.table_type & 1][wl_idx.min(6)]
                        [ct_idx] as i32;
                }
                let tab_index = (chan.table_type * 8 + codetab.clamp(0, 7) as usize) * 7
                    + ((wordlen - 1) & 7) as usize;
                if tab_index < atrac3p_spectra_tabs.len() && tab_index < vlc.spec.len() {
                    decode_qu_spectra(
                        gb,
                        &atrac3p_spectra_tabs[tab_index],
                        &vlc.spec[tab_index],
                        &mut chan.spectrum[off..],
                        num_specs,
                    );
                }
            } else if ch_num == 1 && master_wl[qu] != 0 && codetab == 0 {
                let end = off + num_specs;
                chan.spectrum[off..end].copy_from_slice(&master_spec[off..end]);
                chan.qu_wordlen[qu] = master_wl[qu];
            }
        }

        if used_qu > 2 {
            let num_specs = atrac3p_subband_to_num_powgrps
                [num_coded_subbands.saturating_sub(1).min(15)] as usize;
            for i in 0..num_specs.min(5) {
                chan.power_levs[i] = gb.get_bits(4) as u8;
            }
        }
    }
}

fn get_subband_flags(gb: &mut GetBitContext, out: &mut [u8], num_flags: usize) -> i32 {
    let n = num_flags.min(out.len());
    out[..n].fill(0);
    let result = gb.get_bits1() as i32;
    if result != 0 {
        if gb.get_bits1() != 0 {
            for o in out.iter_mut().take(n) {
                *o = gb.get_bits1() as u8;
            }
        } else {
            out[..n].fill(1);
        }
    }
    result
}

fn decode_window_shape(gb: &mut GetBitContext, ctx: &mut ChanUnitCtx, num_channels: usize) {
    for ch_num in 0..num_channels {
        let n = ctx.num_subbands;
        get_subband_flags(gb, &mut ctx.channels[ch_num].wnd_shape, n);
    }
}

fn decode_gainc_npoints(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    coded_subbands: usize,
) -> Result<(), i32> {
    let ref_gain = ctx.channels[0].gain_data;
    let chan = &mut ctx.channels[ch_num];
    let n = coded_subbands.min(ATRAC3P_SUBBANDS);

    match gb.get_bits(2) {
        0 => {
            for i in 0..n {
                chan.gain_data[i].num_points = gb.get_bits(3) as i32;
            }
        }
        1 => {
            for i in 0..n {
                chan.gain_data[i].num_points = get_vlc(&vlc.gain[0], gb);
            }
        }
        2 => {
            if ch_num == 1 {
                for i in 0..n {
                    let delta = get_vlc(&vlc.gain[1], gb);
                    chan.gain_data[i].num_points = (ref_gain[i].num_points + delta) & 7;
                }
            } else {
                chan.gain_data[0].num_points = get_vlc(&vlc.gain[0], gb);
                for i in 1..n {
                    let delta = get_vlc(&vlc.gain[1], gb);
                    chan.gain_data[i].num_points = (chan.gain_data[i - 1].num_points + delta) & 7;
                }
            }
        }
        _ => {
            if ch_num == 1 {
                for i in 0..n {
                    chan.gain_data[i].num_points = ref_gain[i].num_points;
                }
            } else {
                let delta_bits = gb.get_bits(2) as i32;
                let min_val = gb.get_bits(3) as i32;
                for i in 0..n {
                    chan.gain_data[i].num_points = min_val + gb.get_bitsz(delta_bits) as i32;
                    if chan.gain_data[i].num_points > 7 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        }
    }
    Ok(())
}

fn gainc_level_mode3s(dst: &mut GainInfo, reference: &GainInfo) {
    for i in 0..dst.num_points.max(0) as usize {
        dst.lev_code[i] = if i as i32 >= reference.num_points {
            7
        } else {
            reference.lev_code[i]
        };
    }
}

fn gainc_level_mode1m(gb: &mut GetBitContext, vlc: &At3pVlcs, dst: &mut GainInfo) {
    if dst.num_points > 0 {
        dst.lev_code[0] = get_vlc(&vlc.gain[2], gb);
    }
    for i in 1..dst.num_points.max(0) as usize {
        let delta = get_vlc(&vlc.gain[3], gb);
        dst.lev_code[i] = (dst.lev_code[i - 1] + delta) & 0xF;
    }
}

fn decode_gainc_levels(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    coded_subbands: usize,
) -> Result<(), i32> {
    let ref_gain = ctx.channels[0].gain_data;
    let chan = &mut ctx.channels[ch_num];
    let n = coded_subbands.min(ATRAC3P_SUBBANDS);

    match gb.get_bits(2) {
        0 => {
            for sb in 0..n {
                for i in 0..chan.gain_data[sb].num_points.max(0) as usize {
                    chan.gain_data[sb].lev_code[i] = gb.get_bits(4) as i32;
                }
            }
        }
        1 => {
            if ch_num == 1 {
                for sb in 0..n {
                    for i in 0..chan.gain_data[sb].num_points.max(0) as usize {
                        let delta = get_vlc(&vlc.gain[5], gb);
                        let pred = if i as i32 >= ref_gain[sb].num_points {
                            7
                        } else {
                            ref_gain[sb].lev_code[i]
                        };
                        chan.gain_data[sb].lev_code[i] = (pred + delta) & 0xF;
                    }
                }
            } else {
                for sb in 0..n {
                    gainc_level_mode1m(gb, vlc, &mut chan.gain_data[sb]);
                }
            }
        }
        2 => {
            if ch_num == 1 {
                for sb in 0..n {
                    if chan.gain_data[sb].num_points > 0 {
                        if gb.get_bits1() != 0 {
                            gainc_level_mode1m(gb, vlc, &mut chan.gain_data[sb]);
                        } else {
                            gainc_level_mode3s(&mut chan.gain_data[sb], &ref_gain[sb]);
                        }
                    }
                }
            } else {
                if chan.gain_data[0].num_points > 0 {
                    gainc_level_mode1m(gb, vlc, &mut chan.gain_data[0]);
                }
                for sb in 1..n {
                    let prev = chan.gain_data[sb - 1];
                    for i in 0..chan.gain_data[sb].num_points.max(0) as usize {
                        let delta = get_vlc(&vlc.gain[4], gb);
                        let pred = if i as i32 >= prev.num_points {
                            7
                        } else {
                            prev.lev_code[i]
                        };
                        chan.gain_data[sb].lev_code[i] = (pred + delta) & 0xF;
                    }
                }
            }
        }
        _ => {
            if ch_num == 1 {
                for sb in 0..n {
                    gainc_level_mode3s(&mut chan.gain_data[sb], &ref_gain[sb]);
                }
            } else {
                let delta_bits = gb.get_bits(2) as i32;
                let min_val = gb.get_bits(4) as i32;
                for sb in 0..n {
                    for i in 0..chan.gain_data[sb].num_points.max(0) as usize {
                        chan.gain_data[sb].lev_code[i] = min_val + gb.get_bitsz(delta_bits) as i32;
                        if chan.gain_data[sb].lev_code[i] > 15 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn gainc_loc_mode0(gb: &mut GetBitContext, dst: &mut GainInfo, pos: usize) {
    if pos == 0 || dst.loc_code[pos - 1] < 15 {
        dst.loc_code[pos] = gb.get_bits(5) as i32;
    } else if dst.loc_code[pos - 1] >= 30 {
        dst.loc_code[pos] = 31;
    } else {
        let delta_bits = log2_i(30 - dst.loc_code[pos - 1]) + 1;
        dst.loc_code[pos] = dst.loc_code[pos - 1] + gb.get_bits(delta_bits) as i32 + 1;
    }
}

fn gainc_loc_mode1(gb: &mut GetBitContext, vlc: &At3pVlcs, dst: &mut GainInfo) {
    if dst.num_points > 0 {
        dst.loc_code[0] = gb.get_bits(5) as i32;
        for i in 1..dst.num_points.max(0) as usize {
            let tab = if dst.lev_code[i] <= dst.lev_code[i - 1] {
                &vlc.gain[7]
            } else {
                &vlc.gain[9]
            };
            dst.loc_code[i] = dst.loc_code[i - 1] + get_vlc(tab, gb);
        }
    }
}

fn decode_gainc_loc_codes(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    coded_subbands: usize,
) -> Result<(), i32> {
    let ref_gain = ctx.channels[0].gain_data;
    let chan = &mut ctx.channels[ch_num];
    let n = coded_subbands.min(ATRAC3P_SUBBANDS);

    let mode = gb.get_bits(2);
    match mode {
        0 => {
            for sb in 0..n {
                for i in 0..chan.gain_data[sb].num_points.max(0) as usize {
                    gainc_loc_mode0(gb, &mut chan.gain_data[sb], i);
                }
            }
        }
        1 => {
            if ch_num == 1 {
                for sb in 0..n {
                    if chan.gain_data[sb].num_points <= 0 {
                        continue;
                    }
                    let ref_sb = ref_gain[sb];
                    let dst = &mut chan.gain_data[sb];
                    let delta = get_vlc(&vlc.gain[10], gb);
                    let pred = if ref_sb.num_points > 0 {
                        ref_sb.loc_code[0]
                    } else {
                        0
                    };
                    dst.loc_code[0] = (pred + delta) & 0x1F;
                    for i in 1..dst.num_points.max(0) as usize {
                        let more_than_ref = i as i32 >= ref_sb.num_points;
                        if dst.lev_code[i] > dst.lev_code[i - 1] {
                            if more_than_ref {
                                let delta = get_vlc(&vlc.gain[9], gb);
                                dst.loc_code[i] = dst.loc_code[i - 1] + delta;
                            } else if gb.get_bits1() != 0 {
                                gainc_loc_mode0(gb, dst, i);
                            } else {
                                dst.loc_code[i] = ref_sb.loc_code[i];
                            }
                        } else {
                            let tab = if more_than_ref {
                                &vlc.gain[7]
                            } else {
                                &vlc.gain[10]
                            };
                            let delta = get_vlc(tab, gb);
                            if more_than_ref {
                                dst.loc_code[i] = dst.loc_code[i - 1] + delta;
                            } else {
                                dst.loc_code[i] = (ref_sb.loc_code[i] + delta) & 0x1F;
                            }
                        }
                    }
                }
            } else {
                for sb in 0..n {
                    gainc_loc_mode1(gb, vlc, &mut chan.gain_data[sb]);
                }
            }
        }
        2 => {
            if ch_num == 1 {
                for sb in 0..n {
                    if chan.gain_data[sb].num_points <= 0 {
                        continue;
                    }
                    let ref_sb = ref_gain[sb];
                    let dst = &mut chan.gain_data[sb];
                    if dst.num_points > ref_sb.num_points || gb.get_bits1() != 0 {
                        gainc_loc_mode1(gb, vlc, dst);
                    } else {
                        for i in 0..dst.num_points.max(0) as usize {
                            dst.loc_code[i] = ref_sb.loc_code[i];
                        }
                    }
                }
            } else {
                for i in 0..chan.gain_data[0].num_points.max(0) as usize {
                    gainc_loc_mode0(gb, &mut chan.gain_data[0], i);
                }
                for sb in 1..n {
                    if chan.gain_data[sb].num_points <= 0 {
                        continue;
                    }
                    let prev = chan.gain_data[sb - 1];
                    let dst = &mut chan.gain_data[sb];
                    let delta = get_vlc(&vlc.gain[6], gb);
                    let pred = if prev.num_points > 0 {
                        prev.loc_code[0]
                    } else {
                        0
                    };
                    dst.loc_code[0] = (pred + delta) & 0x1F;
                    for i in 1..dst.num_points.max(0) as usize {
                        let more_than_ref = i as i32 >= prev.num_points;
                        let tab_idx = ((dst.lev_code[i] > dst.lev_code[i - 1]) as usize) * 2
                            + more_than_ref as usize
                            + 6;
                        let delta = get_vlc(&vlc.gain[tab_idx.min(10)], gb);
                        if more_than_ref {
                            dst.loc_code[i] = dst.loc_code[i - 1] + delta;
                        } else {
                            dst.loc_code[i] = (prev.loc_code[i] + delta) & 0x1F;
                        }
                    }
                }
            }
        }
        _ => {
            if ch_num == 1 {
                for sb in 0..n {
                    let ref_sb = ref_gain[sb];
                    let dst = &mut chan.gain_data[sb];
                    for i in 0..dst.num_points.max(0) as usize {
                        if i as i32 >= ref_sb.num_points {
                            gainc_loc_mode0(gb, dst, i);
                        } else {
                            dst.loc_code[i] = ref_sb.loc_code[i];
                        }
                    }
                }
            } else {
                let delta_bits = gb.get_bits(2) as i32 + 1;
                let min_val = gb.get_bits(5) as i32;
                for sb in 0..n {
                    for i in 0..chan.gain_data[sb].num_points.max(0) as usize {
                        chan.gain_data[sb].loc_code[i] =
                            min_val + i as i32 + gb.get_bits(delta_bits) as i32;
                    }
                }
            }
        }
    }

    // validate decoded information
    for sb in 0..n {
        let g = &chan.gain_data[sb];
        for i in 0..g.num_points.max(0) as usize {
            if g.loc_code[i] < 0
                || g.loc_code[i] > 31
                || (i > 0 && g.loc_code[i] <= g.loc_code[i - 1])
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    Ok(())
}

fn decode_gainc_data(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) -> Result<(), i32> {
    for ch_num in 0..num_channels {
        ctx.channels[ch_num].gain_data = [GainInfo::default(); ATRAC3P_SUBBANDS];

        if gb.get_bits1() != 0 {
            let coded_subbands = gb.get_bits(4) as usize + 1;
            ctx.channels[ch_num].num_gain_subbands = if gb.get_bits1() != 0 {
                gb.get_bits(4) as i32 + 1
            } else {
                coded_subbands as i32
            };

            decode_gainc_npoints(gb, vlc, ctx, ch_num, coded_subbands)?;
            decode_gainc_levels(gb, vlc, ctx, ch_num, coded_subbands)?;
            decode_gainc_loc_codes(gb, vlc, ctx, ch_num, coded_subbands)?;

            let num_gain = ctx.channels[ch_num].num_gain_subbands.clamp(0, 16) as usize;
            for sb in coded_subbands..num_gain {
                ctx.channels[ch_num].gain_data[sb] = ctx.channels[ch_num].gain_data[sb - 1];
            }
        } else {
            ctx.channels[ch_num].num_gain_subbands = 0;
        }
    }
    Ok(())
}

// ---- tones ----------------------------------------------------------------

fn decode_tones_envelope(
    gb: &mut GetBitContext,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    band_has_tones: &[bool; ATRAC3P_SUBBANDS],
) {
    let num_bands = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
    let ref_tones = ctx.channels[0].tones_info;
    let dst = &mut ctx.channels[ch_num].tones_info;

    let mode0 = if ch_num == 0 {
        true
    } else {
        gb.get_bits1() == 0
    };

    if mode0 {
        for sb in 0..num_bands {
            if !band_has_tones[sb] {
                continue;
            }
            dst[sb].pend_env.has_start_point = gb.get_bits1() != 0;
            dst[sb].pend_env.start_pos = if dst[sb].pend_env.has_start_point {
                gb.get_bits(5) as i32
            } else {
                -1
            };
            dst[sb].pend_env.has_stop_point = gb.get_bits1() != 0;
            dst[sb].pend_env.stop_pos = if dst[sb].pend_env.has_stop_point {
                gb.get_bits(5) as i32
            } else {
                32
            };
        }
    } else {
        for sb in 0..num_bands {
            if !band_has_tones[sb] {
                continue;
            }
            dst[sb].pend_env = ref_tones[sb].pend_env;
        }
    }
}

fn decode_band_numwavs(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    band_has_tones: &[bool; ATRAC3P_SUBBANDS],
) -> Result<(), i32> {
    let num_bands = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
    let ref_tones = ctx.channels[0].tones_info;
    let mode = gb.get_bits((ch_num + 1) as i32);

    {
        let dst = &mut ctx.channels[ch_num].tones_info;
        match mode {
            0 => {
                for sb in 0..num_bands {
                    if band_has_tones[sb] {
                        dst[sb].num_wavs = gb.get_bits(4) as i32;
                    }
                }
            }
            1 => {
                for sb in 0..num_bands {
                    if band_has_tones[sb] {
                        dst[sb].num_wavs = get_vlc(&vlc.tone[1], gb);
                    }
                }
            }
            2 => {
                for sb in 0..num_bands {
                    if band_has_tones[sb] {
                        let delta = get_vlc(&vlc.tone[2], gb);
                        let delta = sign_extend32(delta as u32, 3);
                        dst[sb].num_wavs = (ref_tones[sb].num_wavs + delta) & 0xF;
                    }
                }
            }
            _ => {
                for sb in 0..num_bands {
                    if band_has_tones[sb] {
                        dst[sb].num_wavs = ref_tones[sb].num_wavs;
                    }
                }
            }
        }

        // initialize start tone index for each subband
        for sb in 0..num_bands {
            if band_has_tones[sb] {
                if dst[sb].num_wavs < 0 {
                    dst[sb].num_wavs = 0;
                }
                if ctx.waves_info.tones_index + dst[sb].num_wavs > 48 {
                    return Err(AVERROR_INVALIDDATA);
                }
                dst[sb].start_index = ctx.waves_info.tones_index.max(0) as usize;
                ctx.waves_info.tones_index += dst[sb].num_wavs;
            }
        }
    }

    Ok(())
}

fn decode_tones_frequency(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    band_has_tones: &[bool; ATRAC3P_SUBBANDS],
) {
    let num_bands = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
    let ref_tones = ctx.channels[0].tones_info;

    let mode0 = if ch_num == 0 {
        true
    } else {
        gb.get_bits1() == 0
    };

    if mode0 {
        for sb in 0..num_bands {
            if !band_has_tones[sb] || ctx.channels[ch_num].tones_info[sb].num_wavs <= 0 {
                continue;
            }
            let start = ctx.channels[ch_num].tones_info[sb].start_index;
            let num = ctx.channels[ch_num].tones_info[sb].num_wavs as usize;
            let direction = if num > 1 { gb.get_bits1() } else { 0 };
            if direction != 0 {
                if start + num - 1 < 48 {
                    ctx.waves_info.waves[start + num - 1].freq_index = gb.get_bits(10) as i32;
                }
                for i in (0..num.saturating_sub(1)).rev() {
                    let prev = ctx.waves_info.waves[(start + i + 1).min(47)].freq_index;
                    let nbits = log2_i(prev) + 1;
                    if start + i < 48 {
                        ctx.waves_info.waves[start + i].freq_index = gb.get_bits(nbits) as i32;
                    }
                }
            } else {
                for i in 0..num {
                    let idx = (start + i).min(47);
                    let prev = if i == 0 {
                        0
                    } else {
                        ctx.waves_info.waves[(start + i - 1).min(47)].freq_index
                    };
                    if i == 0 || prev < 512 {
                        ctx.waves_info.waves[idx].freq_index = gb.get_bits(10) as i32;
                    } else {
                        let nbits = log2_i(1023 - prev) + 1;
                        ctx.waves_info.waves[idx].freq_index =
                            gb.get_bits(nbits) as i32 + 1024 - (1 << nbits);
                    }
                }
            }
        }
    } else {
        for sb in 0..num_bands {
            if !band_has_tones[sb] || ctx.channels[ch_num].tones_info[sb].num_wavs <= 0 {
                continue;
            }
            let ref_start = ref_tones[sb].start_index;
            let ref_num = ref_tones[sb].num_wavs.max(0) as usize;
            let ref_freq: Vec<i32> = (0..ref_num)
                .map(|i| ctx.waves_info.waves[(ref_start + i).min(47)].freq_index)
                .collect();
            let dst_start = ctx.channels[ch_num].tones_info[sb].start_index;
            let num = ctx.channels[ch_num].tones_info[sb].num_wavs as usize;
            for i in 0..num {
                let delta = get_vlc(&vlc.tone[6], gb);
                let delta = sign_extend32(delta as u32, 8);
                let pred = if i < ref_num {
                    ref_freq[i]
                } else if ref_num > 0 {
                    ref_freq[ref_num - 1]
                } else {
                    0
                };
                let idx = (dst_start + i).min(47);
                ctx.waves_info.waves[idx].freq_index = (pred + delta) & 0x3FF;
            }
        }
    }
}

fn decode_tones_amplitude(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    band_has_tones: &[bool; ATRAC3P_SUBBANDS],
) {
    let num_bands = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
    let ref_tones = ctx.channels[0].tones_info;
    let mut refwaves = [0i32; 48];

    if ch_num == 1 {
        for sb in 0..num_bands {
            if !band_has_tones[sb] || ctx.channels[ch_num].tones_info[sb].num_wavs <= 0 {
                continue;
            }
            let dst_start = ctx.channels[ch_num].tones_info[sb].start_index;
            let ref_start = ref_tones[sb].start_index;
            let ref_num = ref_tones[sb].num_wavs.max(0) as usize;
            let dst_num = ctx.channels[ch_num].tones_info[sb].num_wavs.max(0) as usize;
            for j in 0..dst_num {
                let mut maxdiff = 1024i32;
                let mut fi = 0usize;
                let wsrc_freq = ctx.waves_info.waves[(dst_start + j).min(47)].freq_index;
                for i in 0..ref_num {
                    let diff = (wsrc_freq
                        - ctx.waves_info.waves[(ref_start + i).min(47)].freq_index)
                        .abs();
                    if diff < maxdiff {
                        maxdiff = diff;
                        fi = i;
                    }
                }
                let idx = (dst_start + j).min(47);
                refwaves[idx] = if maxdiff < 8 {
                    (fi + ref_start) as i32
                } else if j < ref_num {
                    (j + ref_start) as i32
                } else {
                    -1
                };
            }
        }
    }

    let ref_amp: Vec<i32> = ctx.waves_info.waves.iter().map(|w| w.amp_sf).collect();

    let mode = gb.get_bits((ch_num + 1) as i32);
    let amplitude_mode = ctx.waves_info.amplitude_mode;

    match mode {
        0 => {
            for sb in 0..num_bands {
                if !band_has_tones[sb] || ctx.channels[ch_num].tones_info[sb].num_wavs <= 0 {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info[sb].start_index;
                let num = ctx.channels[ch_num].tones_info[sb].num_wavs.max(0) as usize;
                if amplitude_mode {
                    for i in 0..num {
                        let idx = (start + i).min(47);
                        ctx.waves_info.waves[idx].amp_sf = gb.get_bits(6) as i32;
                    }
                } else if start < 48 {
                    ctx.waves_info.waves[start].amp_sf = gb.get_bits(6) as i32;
                }
            }
        }
        1 => {
            for sb in 0..num_bands {
                if !band_has_tones[sb] || ctx.channels[ch_num].tones_info[sb].num_wavs <= 0 {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info[sb].start_index;
                let num = ctx.channels[ch_num].tones_info[sb].num_wavs.max(0) as usize;
                if amplitude_mode {
                    for i in 0..num {
                        let idx = (start + i).min(47);
                        ctx.waves_info.waves[idx].amp_sf = get_vlc(&vlc.tone[3], gb) + 20;
                    }
                } else if start < 48 {
                    ctx.waves_info.waves[start].amp_sf = get_vlc(&vlc.tone[4], gb) + 24;
                }
            }
        }
        2 => {
            for sb in 0..num_bands {
                if !band_has_tones[sb] || ctx.channels[ch_num].tones_info[sb].num_wavs <= 0 {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info[sb].start_index;
                let num = ctx.channels[ch_num].tones_info[sb].num_wavs.max(0) as usize;
                for i in 0..num {
                    let delta = get_vlc(&vlc.tone[5], gb);
                    let delta = sign_extend32(delta as u32, 5);
                    let idx = (start + i).min(47);
                    let rw = refwaves[idx];
                    let pred = if rw >= 0 { ref_amp[rw as usize] } else { 34 };
                    ctx.waves_info.waves[idx].amp_sf = (pred + delta) & 0x3F;
                }
            }
        }
        _ => {
            for sb in 0..num_bands {
                if !band_has_tones[sb] {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info[sb].start_index;
                let num = ctx.channels[ch_num].tones_info[sb].num_wavs.max(0) as usize;
                for i in 0..num {
                    let idx = (start + i).min(47);
                    let rw = refwaves[idx];
                    ctx.waves_info.waves[idx].amp_sf =
                        if rw >= 0 { ref_amp[rw as usize] } else { 32 };
                }
            }
        }
    }
}

fn decode_tones_phase(
    gb: &mut GetBitContext,
    ctx: &mut ChanUnitCtx,
    ch_num: usize,
    band_has_tones: &[bool; ATRAC3P_SUBBANDS],
) {
    let num_bands = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
    for sb in 0..num_bands {
        if !band_has_tones[sb] {
            continue;
        }
        let start = ctx.channels[ch_num].tones_info[sb].start_index;
        let num = ctx.channels[ch_num].tones_info[sb].num_wavs.max(0) as usize;
        for i in 0..num {
            let idx = (start + i).min(47);
            ctx.waves_info.waves[idx].phase_index = gb.get_bits(5) as i32;
        }
    }
}

fn decode_tones_info(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) -> Result<(), i32> {
    let mut band_has_tones = [false; ATRAC3P_SUBBANDS];

    for ch_num in 0..num_channels {
        ctx.channels[ch_num].tones_info = [WavesData::default(); ATRAC3P_SUBBANDS];
    }

    ctx.waves_info.tones_present = gb.get_bits1() != 0;
    if !ctx.waves_info.tones_present {
        return Ok(());
    }

    ctx.waves_info.waves = [WaveParam::default(); 48];

    ctx.waves_info.amplitude_mode = gb.get_bits1() != 0;
    if !ctx.waves_info.amplitude_mode {
        return Err(AVERROR_PATCHWELCOME);
    }

    ctx.waves_info.num_tone_bands = get_vlc(&vlc.tone[0], gb) + 1;

    if num_channels == 2 {
        let n = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
        get_subband_flags(gb, &mut ctx.waves_info.tone_sharing, n);
        get_subband_flags(gb, &mut ctx.waves_info.tone_master, n);
        get_subband_flags(gb, &mut ctx.waves_info.invert_phase, n);
    }

    ctx.waves_info.tones_index = 0;

    for ch_num in 0..num_channels {
        for i in 0..ATRAC3P_SUBBANDS {
            band_has_tones[i] = if ch_num == 0 {
                true
            } else {
                ctx.waves_info.tone_sharing[i] == 0
            };
        }
        decode_tones_envelope(gb, ctx, ch_num, &band_has_tones);
        decode_band_numwavs(gb, vlc, ctx, ch_num, &band_has_tones)?;
        decode_tones_frequency(gb, vlc, ctx, ch_num, &band_has_tones);
        decode_tones_amplitude(gb, vlc, ctx, ch_num, &band_has_tones);
        decode_tones_phase(gb, ctx, ch_num, &band_has_tones);
    }

    if num_channels == 2 {
        let num_bands = ctx.waves_info.num_tone_bands.clamp(0, 16) as usize;
        for i in 0..num_bands {
            if ctx.waves_info.tone_sharing[i] != 0 {
                ctx.channels[1].tones_info[i] = ctx.channels[0].tones_info[i];
            }
            if ctx.waves_info.tone_master[i] != 0 {
                let tmp = ctx.channels[0].tones_info[i];
                ctx.channels[0].tones_info[i] = ctx.channels[1].tones_info[i];
                ctx.channels[1].tones_info[i] = tmp;
            }
        }
    }

    Ok(())
}

fn decode_channel_unit(
    gb: &mut GetBitContext,
    vlc: &At3pVlcs,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
) -> Result<(), i32> {
    ctx.num_quant_units = gb.get_bits(5) as usize + 1;
    if ctx.num_quant_units > 28 && ctx.num_quant_units < 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    ctx.mute_flag = gb.get_bits1() != 0;

    decode_quant_wordlen(gb, vlc, ctx, num_channels)?;

    ctx.num_subbands = atrac3p_qu_to_subband[ctx.num_quant_units.min(32) - 1] as usize + 1;
    ctx.num_coded_subbands = if ctx.used_quant_units != 0 {
        atrac3p_qu_to_subband[ctx.used_quant_units.min(32) - 1] as usize + 1
    } else {
        0
    };

    decode_scale_factors(gb, vlc, ctx, num_channels)?;
    decode_code_table_indexes(gb, vlc, ctx, num_channels)?;
    decode_spectrum(gb, vlc, ctx, num_channels);

    if num_channels == 2 {
        let n = ctx.num_coded_subbands;
        get_subband_flags(gb, &mut ctx.swap_channels, n);
        get_subband_flags(gb, &mut ctx.negate_coeffs, n);
    }

    decode_window_shape(gb, ctx, num_channels);
    decode_gainc_data(gb, vlc, ctx, num_channels)?;
    decode_tones_info(gb, vlc, ctx, num_channels)?;

    ctx.noise_present = gb.get_bits1() != 0;
    if ctx.noise_present {
        ctx.noise_level_index = gb.get_bits(4) as i32;
        ctx.noise_table_index = gb.get_bits(4) as i32;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Residual spectrum + reconstruction
// ---------------------------------------------------------------------------

fn decode_residual_spectrum(
    ctx: &mut ChanUnitCtx,
    out: &mut [[f32; ATRAC3P_FRAME_SAMPLES]; 2],
    num_channels: usize,
) {
    if ctx.mute_flag {
        for o in out.iter_mut().take(num_channels) {
            o.fill(0.0);
        }
        return;
    }

    let mut sb_rng_index = [0usize; ATRAC3P_SUBBANDS];
    let mut rng_index = 0i32;
    for qu in 0..ctx.used_quant_units {
        rng_index += ctx.channels[0].qu_sf_idx[qu] + ctx.channels[1].qu_sf_idx[qu];
    }
    let mut rng = rng_index as usize;
    for sb in 0..ctx.num_coded_subbands.min(ATRAC3P_SUBBANDS) {
        sb_rng_index[sb] = rng & 0x3FC;
        rng = rng.wrapping_add(128);
    }

    let unit_type = ctx.unit_type;
    let swap = ctx.swap_channels;
    for ch in 0..num_channels {
        out[ch].fill(0.0);
        for qu in 0..ctx.used_quant_units {
            let off = ff_atrac3p_qu_to_spec_pos[qu] as usize;
            let nspeclines =
                (ff_atrac3p_qu_to_spec_pos[qu + 1] - ff_atrac3p_qu_to_spec_pos[qu]) as usize;
            let wordlen = ctx.channels[ch].qu_wordlen[qu];
            if wordlen > 0 {
                let wl = (wordlen & 7) as usize;
                let sf = (ctx.channels[ch].qu_sf_idx[qu] & 0x3F) as usize;
                let q = ff_atrac3p_sf_tab[sf] * ff_atrac3p_mant_tab[wl];
                for i in 0..nspeclines {
                    if off + i < ATRAC3P_FRAME_SAMPLES {
                        out[ch][off + i] = ctx.channels[ch].spectrum[off + i] as f32 * q;
                    }
                }
            }
        }

        for sb in 0..ctx.num_coded_subbands.min(ATRAC3P_SUBBANDS) {
            let swap_ch = unit_type == CH_UNIT_STEREO && swap[sb] != 0;
            let sw_idx = if swap_ch { ch ^ 1 } else { ch };
            power_compensation(
                &ctx.channels[ch],
                &ctx.channels[sw_idx],
                &mut out[ch],
                sb_rng_index[sb],
                sb,
            );
        }
    }

    if unit_type == CH_UNIT_STEREO {
        for sb in 0..ctx.num_coded_subbands.min(ATRAC3P_SUBBANDS) {
            if ctx.swap_channels[sb] != 0 {
                for i in 0..ATRAC3P_SUBBAND_SAMPLES {
                    let off = sb * ATRAC3P_SUBBAND_SAMPLES + i;
                    let tmp = out[0][off];
                    out[0][off] = out[1][off];
                    out[1][off] = tmp;
                }
            }
            if ctx.negate_coeffs[sb] != 0 {
                for i in 0..ATRAC3P_SUBBAND_SAMPLES {
                    let off = sb * ATRAC3P_SUBBAND_SAMPLES + i;
                    out[1][off] = -out[1][off];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_frame(
    dsp: &Dsp,
    ctx: &mut ChanUnitCtx,
    num_channels: usize,
    samples: &mut [[f32; ATRAC3P_FRAME_SAMPLES]; 2],
    mdct_tmp: &mut [f32; 256],
    time_buf: &mut [[f32; ATRAC3P_FRAME_SAMPLES]; 2],
    outp_buf: &mut [[f32; ATRAC3P_FRAME_SAMPLES]; 2],
) {
    for ch in 0..num_channels {
        let wnd_prev = ctx.channels[ch].wnd_shape_prev;
        let wnd = ctx.channels[ch].wnd_shape;
        let gain_prev = ctx.channels[ch].gain_data_prev;
        let gain_cur = ctx.channels[ch].gain_data;

        for sb in 0..ctx.num_subbands {
            let wind_id = ((wnd_prev[sb] as usize) << 1) + wnd[sb] as usize;
            let mut p_in = [0f32; ATRAC3P_SUBBAND_SAMPLES];
            p_in.copy_from_slice(&samples[ch][sb * 128..sb * 128 + 128]);
            atrac3p_imdct(dsp, &mut p_in, mdct_tmp, wind_id, sb);

            let off = sb * ATRAC3P_SUBBAND_SAMPLES;
            gain_compensation(
                dsp,
                mdct_tmp,
                &mut ctx.prev_buf[ch][off..off + 128],
                &gain_prev[sb],
                &gain_cur[sb],
                &mut time_buf[ch][off..off + 128],
            );
        }

        // zero unused subbands in both output and overlapping buffers
        for sb in ctx.num_subbands..ATRAC3P_SUBBANDS {
            let off = sb * ATRAC3P_SUBBAND_SAMPLES;
            ctx.prev_buf[ch][off..off + 128].fill(0.0);
            time_buf[ch][off..off + 128].fill(0.0);
        }

        // resynthesize and add tonal signal
        if ctx.waves_info.tones_present || ctx.waves_info_prev.tones_present {
            for sb in 0..ctx.num_subbands {
                if ctx.channels[ch].tones_info[sb].num_wavs != 0
                    || ctx.channels[ch].tones_info_prev[sb].num_wavs != 0
                {
                    let off = sb * 128;
                    let mut out_seg = [0f32; 128];
                    out_seg.copy_from_slice(&time_buf[ch][off..off + 128]);
                    generate_tones(
                        dsp,
                        &mut ctx.channels[ch],
                        sb,
                        &ctx.waves_info,
                        &ctx.waves_info_prev,
                        &mut out_seg,
                    );
                    time_buf[ch][off..off + 128].copy_from_slice(&out_seg);
                }
            }
        }

        atrac3p_ipqf(&mut ctx.ipqf_ctx[ch], &time_buf[ch], &mut outp_buf[ch]);
    }

    // swap window shape, gain control and tones buffers
    for ch in 0..num_channels {
        std::mem::swap(
            &mut ctx.channels[ch].wnd_shape,
            &mut ctx.channels[ch].wnd_shape_prev,
        );
        std::mem::swap(
            &mut ctx.channels[ch].gain_data,
            &mut ctx.channels[ch].gain_data_prev,
        );
        std::mem::swap(
            &mut ctx.channels[ch].tones_info,
            &mut ctx.channels[ch].tones_info_prev,
        );
    }
    std::mem::swap(&mut ctx.waves_info, &mut ctx.waves_info_prev);
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// ATRAC3+ decoder.
pub struct Atrac3PlusDecoder {
    channels: usize,
    sample_rate: i32,
    channel_blocks: Vec<usize>,
    channel_map: Vec<usize>,
    ch_units: Vec<ChanUnitCtx>,
    vlc: Option<At3pVlcs>,
    dsp: Dsp,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Atrac3PlusDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Atrac3PlusDecoder {
    #[must_use]
    pub fn new() -> Self {
        Atrac3PlusDecoder {
            channels: 0,
            sample_rate: 0,
            channel_blocks: Vec::new(),
            channel_map: Vec::new(),
            ch_units: Vec::new(),
            vlc: None,
            dsp: Dsp::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn set_channel_params(&mut self, channels: usize) -> Result<(), i32> {
        self.channel_blocks.clear();
        match channels {
            1 => self.channel_blocks.push(CH_UNIT_MONO),
            2 => self.channel_blocks.push(CH_UNIT_STEREO),
            3 => self.channel_blocks.extend([CH_UNIT_STEREO, CH_UNIT_MONO]),
            4 => self
                .channel_blocks
                .extend([CH_UNIT_STEREO, CH_UNIT_MONO, CH_UNIT_MONO]),
            6 => self.channel_blocks.extend([
                CH_UNIT_STEREO,
                CH_UNIT_MONO,
                CH_UNIT_STEREO,
                CH_UNIT_MONO,
            ]),
            7 => self.channel_blocks.extend([
                CH_UNIT_STEREO,
                CH_UNIT_MONO,
                CH_UNIT_STEREO,
                CH_UNIT_MONO,
                CH_UNIT_MONO,
            ]),
            8 => self.channel_blocks.extend([
                CH_UNIT_STEREO,
                CH_UNIT_MONO,
                CH_UNIT_STEREO,
                CH_UNIT_STEREO,
                CH_UNIT_MONO,
            ]),
            _ => return Err(AVERROR_INVALIDDATA),
        }
        self.channel_map = CHANNEL_MAP[channels - 1][..channels].to_vec();
        Ok(())
    }

    fn decode_packet(
        &mut self,
        data: &[u8],
        pts: i64,
        tb: rustmpeg_util::AVRational,
    ) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = self.channels;
        let mut gb = GetBitContext::init_get_bits(data);

        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut planes: Vec<Vec<f32>> = vec![vec![0.0f32; ATRAC3P_FRAME_SAMPLES]; channels];
        let mut ch_block = 0usize;
        let mut out_ch_index = 0usize;

        while gb.bits_left() >= 2 {
            let ch_unit_id = gb.get_bits(2) as usize;
            if ch_unit_id == CH_UNIT_TERMINATOR {
                break;
            }
            if ch_unit_id == CH_UNIT_EXTENSION {
                return Err(AVERROR_PATCHWELCOME);
            }
            if ch_block >= self.channel_blocks.len() || self.channel_blocks[ch_block] != ch_unit_id
            {
                return Err(AVERROR_INVALIDDATA);
            }

            let channels_to_process = ch_unit_id + 1;

            let mut samples = [[0f32; ATRAC3P_FRAME_SAMPLES]; 2];
            let mut mdct_tmp = [0f32; 256];
            let mut time_buf = [[0f32; ATRAC3P_FRAME_SAMPLES]; 2];
            let mut outp_buf = [[0f32; ATRAC3P_FRAME_SAMPLES]; 2];

            {
                let vlc = self.vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
                let unit = &mut self.ch_units[ch_block];
                unit.unit_type = ch_unit_id;
                decode_channel_unit(&mut gb, vlc, unit, channels_to_process)?;

                decode_residual_spectrum(unit, &mut samples, channels_to_process);
                reconstruct_frame(
                    &self.dsp,
                    unit,
                    channels_to_process,
                    &mut samples,
                    &mut mdct_tmp,
                    &mut time_buf,
                    &mut outp_buf,
                );
            }

            for i in 0..channels_to_process {
                let out_ch = self.channel_map[out_ch_index + i];
                if out_ch < channels {
                    planes[out_ch].copy_from_slice(&outp_buf[i]);
                }
            }
            ch_block += 1;
            out_ch_index += channels_to_process;
        }

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
        frame.nb_samples = ATRAC3P_FRAME_SAMPLES as i32;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.pts = pts;
        frame.time_base = tb;
        for (i, p) in planes.iter().enumerate() {
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[i] = bytes.len() as i32;
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for Atrac3PlusDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.block_align <= 0 {
            return Err(-22); // upstream: EINVAL when block_align is not set
        }
        let channels = par.ch_layout.nb_channels;
        if channels < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels as usize;
        // The decoder itself is sample-rate independent (the IPQF/QMF bank
        // has no rate-dependent constants); 44.1k and 48k both work.
        self.sample_rate = if par.sample_rate > 0 {
            par.sample_rate
        } else {
            44100
        };
        // Extradata is unused upstream (see module docs).
        let _ = &par.extradata;

        self.set_channel_params(self.channels)?;
        self.vlc = Some(At3pVlcs::new()?);
        self.ch_units = (0..self.channel_blocks.len())
            .map(|_| ChanUnitCtx::new())
            .collect();
        self.queue.clear();
        self.flushed = false;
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
                let data = pkt.data().to_vec();
                self.decode_packet(&data, pkt.pts, pkt.time_base)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(rustmpeg_util::AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ATRAC3P
    }

    fn name(&self) -> &'static str {
        "atrac3plus"
    }
}

// ---------------------------------------------------------------------------
// Small unit tests (parser-independent helpers)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_windows_match_definition() {
        let d = Dsp::new();
        for i in 0..128 {
            let want = ((i as f64 + 0.5) * (std::f64::consts::PI / 256.0)).sin() as f32;
            assert!((d.sine128[i] - want).abs() < 1e-7);
        }
        assert_eq!(d.gain_tab1[0], 64.0);
        assert_eq!(d.gain_tab1[6], 1.0);
        assert_eq!(d.gain_tab2[15], 1.0);
    }

    #[test]
    fn log2_helper() {
        assert_eq!(log2_i(0), 0);
        assert_eq!(log2_i(1), 0);
        assert_eq!(log2_i(2), 1);
        assert_eq!(log2_i(1023), 9);
        assert_eq!(log2_i(1024), 10);
    }

    #[test]
    fn vlc_tables_build() {
        // Every static codebook must build (the shared xlat arrays are
        // consumed exactly once across all table groups).
        let v = At3pVlcs::new().unwrap();
        assert_eq!(v.wl.len(), 4);
        assert_eq!(v.ct.len(), 4);
        assert_eq!(v.sf.len(), 8);
        assert_eq!(v.gain.len(), 11);
        assert_eq!(v.tone.len(), 7);
        assert_eq!(v.spec.len(), 112);
        assert_eq!(v.ct[2].bits(), 4);
    }
}
