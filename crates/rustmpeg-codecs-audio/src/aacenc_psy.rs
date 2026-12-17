//! AAC encoder psychoacoustic model - literal port of `libavcodec/aacpsy.c`
//! (release/9.1) plus the `FFPsy*` plumbing from `libavcodec/psymodel.c`.
//!
//! The active window decision is the LAME model (`psy_lame_window` /
//! `psy_lame_window_pair`); `psy_3gpp_window` is kept dead upstream
//! (`av_unused`) and is intentionally not ported. The 3GPP analysis
//! (`psy_3gpp_analyze_channel`) is ported in full, including the
//! rate-loop rewind state.
//!
//! Every float expression keeps the C source's evaluation order and
//! precision: mixed double/float expressions are computed in `f64` and
//! rounded to `f32` exactly where C assigns to a float.

use crate::aacenc::apsytrace;
use crate::aacenc::hexfloat;
use crate::aacenc_tables as tab;

pub const PSY_MAX_BANDS: usize = 128;
pub const PSY_MAX_CHANS: usize = 20;

pub const AAC_BLOCK_SIZE_LONG: usize = 1024;
pub const AAC_BLOCK_SIZE_SHORT: usize = 128;
pub const AAC_NUM_BLOCKS_SHORT: usize = 8;
pub const PSY_LAME_NUM_SUBBLOCKS: usize = 2;
const PSY_LAME_FIR_LEN: usize = 21;
const PSY_LAME_HIST: usize = 32;
const PSY_LAME_NOV_BACK: usize = 30;
const PSY_LAME_HFN_REL: f32 = 4.0;
const PSY_LAME_HFN_ABS: f32 = 2000.0;
const PSY_LAME_HFN_PRE: f32 = 8.0;
const PSY_LAME_GAP_DEPTH: f32 = 6.0;
const PSY_LAME_GAP_BACK: usize = 24;
const PSY_LAME_GAP_LEVEL: f32 = 0.4;
const PSY_LAME_GAP_FLOOR: f32 = 4000.0;
const PSY_LAME_GAP_TOWER: f32 = 4.0;
const PSY_LAME_GRP_RATIO: f32 = 2.5;
const PSY_LAME_GRP_MAX: usize = 4;
const PSY_LAME_PE_GAP: usize = 12;
const PSY_LAME_PE_QUIET: f32 = 0.4;
const PSY_LAME_PE_RED: f32 = 0.45;

/* ------------------------------------------------------------------ */
/* C arithmetic helpers (keep FFMIN/FFMAX NaN semantics, unlike f32::min) */
/* ------------------------------------------------------------------ */

#[inline]
pub fn ffmin(a: f32, b: f32) -> f32 {
    if a > b { b } else { a }
}
#[inline]
pub fn ffmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline]
pub fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffmin(ffmax(a, amin), amax)
}
#[inline]
pub fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin { amin } else if a > amax { amax } else { a }
}
#[inline]
pub fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin { amin } else if a > amax { amax } else { a }
}

/// `ff_exp10()` from libavutil/ffmath.h: exp2(M_LOG2_10 * x) in double.
#[inline]
fn ff_exp10(x: f32) -> f32 {
    ((std::f64::consts::LOG2_10) * x as f64).exp2() as f32
}

/// `ff_exp10f()`: exp2f(M_LOG2_10 * x) in float.
#[inline]
fn ff_exp10f(x: f32) -> f32 {
    (std::f64::consts::LOG2_10 as f32 * x).exp2()
}

/// `ff_fast_powf()`: expf(logf(x) * y).
#[inline]
fn ff_fast_powf(x: f32, y: f32) -> f32 {
    (x.ln() * y).exp()
}

/* Window sequences (aac.h enum WindowSequence). */
pub const ONLY_LONG_SEQUENCE: i32 = 0;
pub const LONG_START_SEQUENCE: i32 = 1;
pub const EIGHT_SHORT_SEQUENCE: i32 = 2;
pub const LONG_STOP_SEQUENCE: i32 = 3;

/// Encoder configuration bits the psy model reads from `AVCodecContext`.
#[derive(Clone, Copy, Default)]
pub struct EncConfig {
    pub sample_rate: i32,
    pub channels: i32,
    pub bit_rate: i64,
    pub bit_rate_tolerance: i32,
    pub flags_qscale: bool,
    pub global_quality: i32,
    pub cutoff: i32,
    pub frame_size: i32,
    pub frame_num: i64,
}

/* ------------------------------------------------------------------ */
/* FFPsy* structures (psymodel.h)                                      */
/* ------------------------------------------------------------------ */

#[derive(Clone, Copy, Default)]
pub struct FFPsyBand {
    pub bits: i32,
    pub energy: f32,
    pub threshold: f32,
    pub spread: f32,
}

#[derive(Clone, Copy)]
pub struct FFPsyChannel {
    pub psy_bands: [FFPsyBand; PSY_MAX_BANDS],
    pub entropy: f32,
}

impl Default for FFPsyChannel {
    fn default() -> Self {
        Self { psy_bands: [FFPsyBand::default(); PSY_MAX_BANDS], entropy: 0.0 }
    }
}

#[derive(Clone, Copy, Default)]
pub struct FFPsyWindowInfo {
    /// window type (short/long/transitional, etc.) - current, previous and next
    pub window_type: [i32; 3],
    pub window_shape: i32,
    pub num_windows: i32,
    pub grouping: [i32; 8],
    pub clipping: [f32; 8],
}

/* ------------------------------------------------------------------ */
/* 3GPP model structures (aacpsy.c)                                    */
/* ------------------------------------------------------------------ */

const PSY_3GPP_THR_SPREAD_HI: f32 = 1.5;
const PSY_3GPP_THR_SPREAD_LOW: f32 = 3.0;
const PSY_3GPP_EN_SPREAD_HI_L1: f32 = 2.0;
const PSY_3GPP_EN_SPREAD_HI_L2: f32 = 1.5;
const PSY_3GPP_EN_SPREAD_HI_S: f32 = 1.5;
const PSY_3GPP_EN_SPREAD_LOW_L: f32 = 3.0;
const PSY_3GPP_EN_SPREAD_LOW_S: f32 = 2.0;
const PSY_3GPP_RPEMIN: f32 = 0.01;
const PSY_3GPP_RPELEV: f32 = 2.0;
const PSY_3GPP_C1: f32 = 3.0;
const PSY_3GPP_C2: f32 = 1.3219281;
const PSY_3GPP_C3: f32 = 0.559_357_29;
const PSY_SNR_1DB: f32 = 7.943_282_1e-1;
const PSY_SNR_25DB: f32 = 3.162_277_6e-3;
const PSY_3GPP_SAVE_SLOPE_L: f32 = -0.466_666_67;
const PSY_3GPP_SAVE_SLOPE_S: f32 = -0.363_636_37;
const PSY_3GPP_SAVE_ADD_L: f32 = -0.842_857_12;
const PSY_3GPP_SAVE_ADD_S: f32 = -0.75;
const PSY_3GPP_SPEND_SLOPE_L: f32 = 0.666_666_69;
const PSY_3GPP_SPEND_SLOPE_S: f32 = 0.818_181_81;
const PSY_3GPP_SPEND_ADD_L: f32 = -0.35;
const PSY_3GPP_SPEND_ADD_S: f32 = -0.261_111_11;
const PSY_3GPP_CLIP_LO_L: f32 = 0.2;
const PSY_3GPP_CLIP_LO_S: f32 = 0.2;
const PSY_3GPP_CLIP_HI_L: f32 = 0.95;
const PSY_3GPP_CLIP_HI_S: f32 = 0.75;
const PSY_THRFL_QUALITY: f32 = 10.0;
const PSY_THRFL_CBR: f32 = 6.0;
const PSY_THRFL_CBR_KNEE: f32 = 8000.0;
const PSY_3GPP_DEMAND_SCALE: f32 = 2.5;
const PSY_3GPP_AH_THR_LONG: f32 = 0.5;
const PSY_3GPP_AH_THR_SHORT: f32 = 0.63;
const PSY_PE_FORGET_SLOPE: f32 = 511.0;

const PSY_3GPP_AH_NONE: i32 = 0;
const PSY_3GPP_AH_INACTIVE: i32 = 1;
const PSY_3GPP_AH_ACTIVE: i32 = 2;

#[inline]
fn bits_to_pe(bits: f32) -> f32 {
    bits * 1.18
}
#[inline]
fn pe_to_bits(bits: f32) -> f32 {
    bits / 1.18
}

#[derive(Clone, Copy, Default)]
pub struct AacPsyBand {
    pub energy: f32,
    pub thr: f32,
    pub thr_quiet: f32,
    pub nz_lines: f32,
    pub active_lines: f32,
    pub pe: f32,
    pub pe_const: f32,
    pub norm_fac: f32,
    pub avoid_holes: i32,
}

#[derive(Clone, Copy)]
pub struct AacPsyChannel {
    pub band: [AacPsyBand; 128],
    pub prev_band: [AacPsyBand; 128],
    pub win_energy: f32,
    pub iir_state: [f32; 2],
    pub next_grouping: u8,
    pub next_window_seq: i32,
    /* LAME psy model specific members */
    pub attack_threshold: f32,
    pub prev_energy_subshort: [f32; AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS],
    pub next_win_level: [f32; AAC_NUM_BLOCKS_SHORT],
    pub dif_env_hist: [f32; PSY_LAME_HIST],
    pub hp_env_hist: [f32; PSY_LAME_HIST],
    pub raw_env_hist: [f32; PSY_LAME_HIST],
    pub gap_wall: f32,
    pub gap_wall_hp: f32,
    pub prev_attack: i32,
    pub next_attack0_zero: i32,
    pub frames_since_short: i32,
    pub prev_frame_energy: f32,
    pub win_count: i64,
    pub last_att: i64,
    /* rate-loop re-analysis rewind state */
    pub rc_frame_num: i64,
    pub rc_prev_band: [AacPsyBand; 128],
}

impl Default for AacPsyChannel {
    fn default() -> Self {
        Self {
            band: [AacPsyBand::default(); 128],
            prev_band: [AacPsyBand::default(); 128],
            win_energy: 0.0,
            iir_state: [0.0; 2],
            next_grouping: 0,
            next_window_seq: 0,
            attack_threshold: 0.0,
            prev_energy_subshort: [0.0; AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS],
            next_win_level: [0.0; AAC_NUM_BLOCKS_SHORT],
            dif_env_hist: [0.0; PSY_LAME_HIST],
            hp_env_hist: [0.0; PSY_LAME_HIST],
            raw_env_hist: [0.0; PSY_LAME_HIST],
            gap_wall: 0.0,
            gap_wall_hp: 0.0,
            prev_attack: 0,
            next_attack0_zero: 0,
            frames_since_short: 0,
            prev_frame_energy: 0.0,
            win_count: 0,
            last_att: 0,
            rc_frame_num: 0,
            rc_prev_band: [AacPsyBand::default(); 128],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct AacPsyCoeffs {
    pub ath: f32,
    pub barks: f32,
    pub spread_low: [f32; 2],
    pub spread_hi: [f32; 2],
    pub min_snr: f32,
}

#[derive(Clone, Copy, Default)]
pub struct PeState {
    pub min: f32,
    pub max: f32,
    pub previous: f32,
    pub correction: f32,
}

/// 3GPP TS26.403-inspired psychoacoustic model specific data.
pub struct AacPsyContext {
    pub chan_bitrate: i32,
    pub frame_bits: i32,
    pub fill_level: i32,
    pub pe: PeState,
    pub psy_coef: [[AacPsyCoeffs; 64]; 2],
    pub ch: Vec<AacPsyChannel>,
    pub global_quality: f32,
    /* rate-loop re-analysis rewind state */
    pub rc_frame_num: i64,
    pub rc_first_ch: i32,
    pub rc_fill_level: i32,
    pub rc_pe_min: f32,
    pub rc_pe_max: f32,
    pub rc_pe_previous: f32,
}

impl Default for AacPsyContext {
    fn default() -> Self {
        Self {
            chan_bitrate: 0,
            frame_bits: 0,
            fill_level: 0,
            pe: PeState::default(),
            psy_coef: [[AacPsyCoeffs::default(); 64]; 2],
            ch: Vec::new(),
            global_quality: 0.0,
            rc_frame_num: 0,
            rc_first_ch: 0,
            rc_fill_level: 0,
            rc_pe_min: 0.0,
            rc_pe_max: 0.0,
            rc_pe_previous: 0.0,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct BitRes {
    pub size: i32,
    pub bits: i32,
    pub alloc: i32,
}

/// `FFPsyContext` (only the members the AAC encoder uses).
pub struct FFPsyContext {
    pub cfg: EncConfig,
    pub cutoff: i32,
    pub unbounded_pe: bool,
    /// scalefactor band sizes for long/short frames
    pub bands: [&'static [u8]; 2],
    pub num_bands: [i32; 2],
    pub bitres: BitRes,
    pub ch: Vec<FFPsyChannel>,
    /// number of channels in each channel group (`group[i].num_ch`)
    pub group_num_ch: Vec<usize>,
    pub pair_joint: [f32; 16],
    pub pair_decoupled: [bool; 16],
    pub model: AacPsyContext,
}

/* ------------------------------------------------------------------ */
/* aacpsy.c                                                            */
/* ------------------------------------------------------------------ */

/// `calc_bark()`.
fn calc_bark(f: f32) -> f32 {
    13.3f32 * (0.00076f32 * f).atan() + 3.5f32 * ((f / 7500.0f32) * (f / 7500.0f32)).atan()
}

const ATH_ADD: i32 = 4;

/// `ath()`: computes in double (`pow`/`exp` are double), returns float.
fn ath(f: f32, add: i32) -> f32 {
    let f = f / 1000.0f32;
    let f = f as f64;
    let add = add as f64;
    (3.64 * f.powf(-0.8) - 6.8 * (-0.6 * (f - 3.4) * (f - 3.4)).exp()
        + 6.0 * (-0.15 * (f - 8.7) * (f - 8.7)).exp()
        + (0.6 + 0.04 * add) * 0.001 * f * f * f * f) as f32
}

/// `lame_calc_attack_threshold()`.
fn lame_calc_attack_threshold(bitrate: i32) -> f32 {
    const QUALITY: [i32; 13] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160];
    const ST_LRM: [f32; 13] = [
        7.60, 7.60, 7.60, 7.60, 7.60, 7.60, 7.60, 7.40, 7.00, 6.60, 6.20, 6.20, 6.20,
    ];
    let mut lower_range = 12usize;
    let mut upper_range = 12usize;
    let mut lower_range_kbps = QUALITY[12];
    let mut upper_range_kbps = QUALITY[12];
    for i in 1..13 {
        if if bitrate > QUALITY[i] { bitrate } else { QUALITY[i] } != bitrate {
            upper_range = i;
            upper_range_kbps = QUALITY[i];
            lower_range = i - 1;
            lower_range_kbps = QUALITY[i - 1];
            break;
        }
    }
    if (upper_range_kbps - bitrate) > (bitrate - lower_range_kbps) {
        ST_LRM[lower_range]
    } else {
        ST_LRM[upper_range]
    }
}

/// IIR filter used in block switching decision.
fn iir_filter(input: f32, state: &mut [f32; 2]) -> f32 {
    let ret = 0.7548f32 * (input - state[0]) + 0.5095f32 * state[1];
    state[0] = input;
    state[1] = ret;
    ret
}

/// window grouping information stored as bits (0 - new group, 1 - group continues)
const WINDOW_GROUPING: [u8; 9] = [0xB6, 0x6C, 0xD8, 0xB2, 0x66, 0xC6, 0x96, 0x36, 0x36];

/// `calc_bit_demand()` - 5.6.1.2 "Calculation of Bit Demand".
fn calc_bit_demand(
    fill_level_state: &mut i32,
    frame_bits: i32,
    pe_state: &mut PeState,
    pe: f32,
    bits: i32,
    size: i32,
    short_window: bool,
) -> i32 {
    let bitsave_slope = if short_window { PSY_3GPP_SAVE_SLOPE_S } else { PSY_3GPP_SAVE_SLOPE_L };
    let bitsave_add = if short_window { PSY_3GPP_SAVE_ADD_S } else { PSY_3GPP_SAVE_ADD_L };
    let bitspend_slope = if short_window { PSY_3GPP_SPEND_SLOPE_S } else { PSY_3GPP_SPEND_SLOPE_L };
    let bitspend_add = if short_window { PSY_3GPP_SPEND_ADD_S } else { PSY_3GPP_SPEND_ADD_L };
    let clip_low = if short_window { PSY_3GPP_CLIP_LO_S } else { PSY_3GPP_CLIP_LO_L };
    let clip_high = if short_window { PSY_3GPP_CLIP_HI_S } else { PSY_3GPP_CLIP_HI_L };

    *fill_level_state += frame_bits - bits;
    *fill_level_state = av_clip(*fill_level_state, 0, size);
    let fill_level = av_clipf(*fill_level_state as f32 / size as f32, clip_low, clip_high);
    let clipped_pe = av_clipf(pe, pe_state.min, pe_state.max);
    let bit_save = (fill_level + bitsave_add) * bitsave_slope;
    let bit_spend = (fill_level + bitspend_add) * bitspend_slope;
    let mut bit_factor =
        1.0f32 - bit_save + ((bit_spend - bit_save) / (pe_state.max - pe_state.min)) * (clipped_pe - pe_state.min);
    bit_factor = 1.0f32 + (bit_factor - 1.0f32) * PSY_3GPP_DEMAND_SCALE;
    pe_state.max = ffmax(pe, pe_state.max);
    let forgetful_min_pe = ((pe_state.min * PSY_PE_FORGET_SLOPE)
        + ffmax(pe_state.min, pe * (pe / pe_state.max)))
        / (PSY_PE_FORGET_SLOPE + 1.0f32);
    pe_state.min = ffmin(pe, forgetful_min_pe);
    let a = (frame_bits as f32 * bit_factor) as i32;
    let b = std::cmp::max(frame_bits + size - bits, frame_bits / 8);
    std::cmp::min(a, b)
}

/// `calc_pe_3gpp()`.
fn calc_pe_3gpp(band: &mut AacPsyBand) -> f32 {
    band.pe = 0.0;
    band.pe_const = 0.0;
    band.active_lines = 0.0;
    if band.energy > band.thr {
        let mut a = band.energy.log2();
        let mut pe = a - band.thr.log2();
        band.active_lines = band.nz_lines;
        if pe < PSY_3GPP_C1 {
            pe = pe * PSY_3GPP_C3 + PSY_3GPP_C2;
            a = a * PSY_3GPP_C3 + PSY_3GPP_C2;
            band.active_lines *= PSY_3GPP_C3;
        }
        band.pe = pe * band.nz_lines;
        band.pe_const = a * band.nz_lines;
    }
    band.pe
}

/// `calc_reduction_3gpp()`.
fn calc_reduction_3gpp(a: f32, desired_pe: f32, pe: f32, active_lines: f32) -> f32 {
    if active_lines == 0.0 {
        return 0.0;
    }
    let thr_avg = ((a - pe) / (4.0f32 * active_lines)).exp2();
    let reduction = ((a - desired_pe) / (4.0f32 * active_lines)).exp2() - thr_avg;
    ffmax(reduction, 0.0)
}

/// `calc_reduced_thr_3gpp()`.
fn calc_reduced_thr_3gpp(band: &mut AacPsyBand, min_snr: f32, reduction: f32) -> f32 {
    let mut thr = band.thr;
    if band.energy > thr {
        thr = thr.sqrt();
        thr = thr.sqrt() + reduction;
        thr *= thr;
        thr *= thr;
        if thr > band.energy * min_snr && band.avoid_holes != PSY_3GPP_AH_NONE {
            thr = ffmax(band.thr, band.energy * min_snr);
            band.avoid_holes = PSY_3GPP_AH_ACTIVE;
        }
    }
    thr
}

/// `calc_thr_3gpp()`.
fn calc_thr_3gpp(
    wi: &FFPsyWindowInfo,
    num_bands: usize,
    pch: &mut AacPsyChannel,
    band_sizes: &[u8],
    coefs: &[f32],
    cutoff: i32,
) {
    let mut start = 0usize;
    for w in (0..wi.num_windows as usize * 16).step_by(16) {
        let mut wstart = 0i32;
        for g in 0..num_bands {
            let band = &mut pch.band[w + g];
            let mut form_factor = 0.0f32;
            band.energy = 0.0;
            if wstart < cutoff {
                for i in 0..band_sizes[g] as usize {
                    band.energy += coefs[start + i] * coefs[start + i];
                    form_factor += coefs[start + i].abs().sqrt();
                }
            }
            let temp = if band.energy > 0.0 {
                (band_sizes[g] as f32 / band.energy).sqrt()
            } else {
                0.0
            };
            band.thr = band.energy * 0.001_258_925;
            band.nz_lines = form_factor * temp.sqrt();
            start += band_sizes[g] as usize;
            wstart += band_sizes[g] as i32;
        }
    }
}

/// `psy_hp_filter()`.
fn psy_hp_filter(firbuf: &[f32], hpfsmpl: &mut [f32; AAC_BLOCK_SIZE_LONG], coeffs: &[f32; 10]) {
    for i in 0..AAC_BLOCK_SIZE_LONG {
        let mut sum1;
        let mut sum2;
        sum1 = firbuf[i + (PSY_LAME_FIR_LEN - 1) / 2];
        sum2 = 0.0;
        let mut j = 0usize;
        while j < ((PSY_LAME_FIR_LEN - 1) / 2) - 1 {
            sum1 += coeffs[j] * (firbuf[i + j] + firbuf[i + PSY_LAME_FIR_LEN - j]);
            sum2 += coeffs[j + 1] * (firbuf[i + j + 1] + firbuf[i + PSY_LAME_FIR_LEN - j - 1]);
            j += 2;
        }
        hpfsmpl[i] = (sum1 + sum2) * 32768.0;
    }
}

impl FFPsyContext {
    /// `ff_psy_init()` + `psy_3gpp_init()`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: EncConfig,
        bands_1024: &'static [u8],
        bands_128: &'static [u8],
        num_bands_1024: i32,
        num_bands_128: i32,
        group_map: &[u8],
        cutoff: i32,
    ) -> Self {
        let mut psy = Self {
            cfg,
            cutoff,
            unbounded_pe: false,
            bands: [bands_1024, bands_128],
            num_bands: [num_bands_1024, num_bands_128],
            bitres: BitRes::default(),
            ch: vec![FFPsyChannel::default(); cfg.channels as usize],
            group_num_ch: group_map.iter().map(|&g| g as usize + 1).collect(),
            pair_joint: [0.0; 16],
            pair_decoupled: [false; 16],
            model: AacPsyContext::default(),
        };
        psy.psy_3gpp_init();
        psy
    }

    /// `ff_psy_find_group()` index for a channel.
    pub fn find_group(&self, channel: i32) -> usize {
        let mut i = 0usize;
        let mut ch = 0i32;
        while ch <= channel {
            ch += self.group_num_ch[i] as i32;
            i += 1;
        }
        i - 1
    }

    /// `psy_3gpp_init()`.
    fn psy_3gpp_init(&mut self) {
        let avctx = self.cfg;
        if avctx.channels <= 0 || avctx.sample_rate <= 0 {
            // placeholder context (encoder not open yet); C only calls this
            // from ff_psy_init() with a fully configured AVCodecContext.
            return;
        }
        let mut chan_bitrate = (avctx.bit_rate
            / if avctx.flags_qscale { 2i64 } else { avctx.channels as i64 }) as i32;

        let bandwidth = if self.cutoff != 0 { self.cutoff } else { aac_cutoff(&avctx) };
        let num_bark = calc_bark(bandwidth as f32);
        if bandwidth <= 0 {
            return;
        }

        let pctx = &mut self.model;
        pctx.global_quality = (if avctx.global_quality != 0 { avctx.global_quality } else { 120 }) as f32 * 0.01;

        if avctx.flags_qscale {
            chan_bitrate = (chan_bitrate as f32 / 120.0
                * (if avctx.global_quality != 0 { avctx.global_quality } else { 120 }) as f32)
                as i32;
        }

        pctx.chan_bitrate = chan_bitrate;
        pctx.frame_bits = std::cmp::min(2560, chan_bitrate * AAC_BLOCK_SIZE_LONG as i32 / avctx.sample_rate);
        pctx.pe.min = 8.0f32 * AAC_BLOCK_SIZE_LONG as f32 * bandwidth as f32 / (avctx.sample_rate as f32 * 2.0f32);
        pctx.pe.max = 12.0f32 * AAC_BLOCK_SIZE_LONG as f32 * bandwidth as f32 / (avctx.sample_rate as f32 * 2.0f32);
        self.bitres.size = 6144 - pctx.frame_bits;
        self.bitres.size -= self.bitres.size % 8;
        pctx.fill_level = self.bitres.size;
        let minath = ath(3410.0f32 - 0.733f64 as f32 * ATH_ADD as f32, ATH_ADD);

        for j in 0..2usize {
            let band_sizes = self.bands[j];
            let line_to_frequency = avctx.sample_rate as f32 / if j != 0 { 256.0f32 } else { 2048.0f32 };
            let avg_chan_bits = chan_bitrate as f32 * if j != 0 { 128.0f32 } else { 1024.0f32 }
                / avctx.sample_rate as f32;
            /* reference encoder uses 2.4% here instead of 60% like the spec says */
            let bark_pe = 0.024f32 * bits_to_pe(avg_chan_bits) / num_bark;
            let en_spread_low = if j != 0 { PSY_3GPP_EN_SPREAD_LOW_S } else { PSY_3GPP_EN_SPREAD_LOW_L };
            /* High energy spreading for long blocks <= 22kbps/channel and short blocks are the same. */
            let en_spread_hi = if j != 0 || chan_bitrate as f32 <= 22.0f32 {
                PSY_3GPP_EN_SPREAD_HI_S
            } else {
                PSY_3GPP_EN_SPREAD_HI_L1
            };

            let mut i = 0usize;
            let mut prev = 0.0f32;
            for g in 0..self.num_bands[j] as usize {
                i += band_sizes[g] as usize;
                let bark = calc_bark((i - 1) as f32 * line_to_frequency);
                pctx.psy_coef[j][g].barks = ((bark + prev) / 2.0) as f32;
                prev = bark;
            }
            let _ = PSY_3GPP_EN_SPREAD_HI_L2;
            for g in 0..self.num_bands[j] as usize - 1 {
                let coeffs = &mut pctx.psy_coef[j];
                // NOTE: literal port - the C reads `coeffs->barks` (band 0),
                // not `coeff->barks`, so the width is always measured from
                // band 0. Kept to stay bit-exact.
                let bark_width = coeffs[g + 1].barks - coeffs[0].barks;
                coeffs[g].spread_low[0] = ff_exp10(-bark_width * PSY_3GPP_THR_SPREAD_LOW);
                coeffs[g].spread_hi[0] = ff_exp10(-bark_width * PSY_3GPP_THR_SPREAD_HI);
                coeffs[g].spread_low[1] = ff_exp10(-bark_width * en_spread_low);
                coeffs[g].spread_hi[1] = ff_exp10(-bark_width * en_spread_hi);
                let pe_min = bark_pe * bark_width;
                let minsnr: f32 =
                    (((pe_min / band_sizes[g] as f32) as f64).exp2() - 1.5f64) as f32;
                coeffs[g].min_snr = av_clipf(1.0f32 / minsnr, PSY_SNR_25DB, PSY_SNR_1DB);
            }
            let mut start = 0usize;
            for g in 0..self.num_bands[j] as usize {
                let mut minscale = ath(start as f32 * line_to_frequency, ATH_ADD);
                for i in 1..band_sizes[g] as usize {
                    minscale = ffmin(minscale, ath((start + i) as f32 * line_to_frequency, ATH_ADD));
                }
                pctx.psy_coef[j][g].ath = minscale - minath;
                start += band_sizes[g] as usize;
            }
        }

        apsytrace!(
            "PINIT {} {} {} {} {}\n",
            pctx.chan_bitrate, pctx.frame_bits, hexfloat(pctx.pe.min), hexfloat(pctx.pe.max),
            self.bitres.size
        );
        for j in 0..2usize {
            for g in 0..self.num_bands[j] as usize {
                let cf = pctx.psy_coef[j][g];
                apsytrace!(
                    "PCOEF {} {} {} {} {} {} {} {} {}\n",
                    j, g, hexfloat(cf.barks), hexfloat(cf.spread_low[0]), hexfloat(cf.spread_hi[0]),
                    hexfloat(cf.spread_low[1]), hexfloat(cf.spread_hi[1]), hexfloat(cf.min_snr),
                    hexfloat(cf.ath)
                );
            }
        }

        pctx.ch = vec![AacPsyChannel::default(); avctx.channels as usize];
        pctx.rc_frame_num = -1;
        for pch in pctx.ch.iter_mut() {
            pch.rc_frame_num = -1;
        }

        /* lame_window_init() */
        for i in 0..avctx.channels as usize {
            let pch = &mut pctx.ch[i];
            if avctx.flags_qscale || self.unbounded_pe {
                let q = av_clip(avctx.global_quality / 118, 0, 10) as usize;
                pch.attack_threshold = [4.20f32; 11][q];
            } else {
                pch.attack_threshold =
                    lame_calc_attack_threshold((avctx.bit_rate / avctx.channels as i64 / 1000) as i32);
            }
            for j in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
                pch.prev_energy_subshort[j] = 10.0;
            }
            for j in 0..PSY_LAME_HIST {
                pch.hp_env_hist[j] = 10.0;
                pch.raw_env_hist[j] = 10.0;
                pch.dif_env_hist[j] = 10.0;
            }
            pch.gap_wall = 0.0;
            pch.gap_wall_hp = 0.0;
        }
    }

    /* -------------------------------------------------------------- */
    /* LAME window decision                                           */
    /* -------------------------------------------------------------- */

    /// `psy_lame_detect()`: attack detection half.
    fn psy_lame_detect(&mut self, channel: usize, la: Option<&[f32]>, prev_type: i32, attacks: &mut [i32; AAC_NUM_BLOCKS_SHORT + 1]) -> i32 {
        let pctx = &mut self.model;
        let pch = &mut pctx.ch[channel];
        let mut uselongblock = 1;

        if let Some(la) = la {
            let mut hpfsmpl = [0.0f32; AAC_BLOCK_SIZE_LONG];
            let mut attack_intensity = [0.0f32; (AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS];
            let mut energy_subshort = [0.0f32; (AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS];
            let mut energy_short = [0.0f32; AAC_NUM_BLOCKS_SHORT + 1];
            let firbuf = &la[(AAC_BLOCK_SIZE_SHORT / 4 - PSY_LAME_FIR_LEN)..];
            let mut att_sum = 0i32;

            /* LAME comment: apply high pass filter of fs/4 */
            psy_hp_filter(firbuf, &mut hpfsmpl, &PSY_FIR_COEFFS);

            /* Calculate the energies of each sub-shortblock */
            for i in 0..PSY_LAME_NUM_SUBBLOCKS {
                energy_subshort[i] = pch.prev_energy_subshort[i + ((AAC_NUM_BLOCKS_SHORT - 1) * PSY_LAME_NUM_SUBBLOCKS)];
                attack_intensity[i] = energy_subshort[i]
                    / pch.prev_energy_subshort[i + ((AAC_NUM_BLOCKS_SHORT - 1) * PSY_LAME_NUM_SUBBLOCKS - 2)];
                energy_short[0] += energy_subshort[i];
            }

            let mut pf = 0usize;
            for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
                let pfe = pf + AAC_BLOCK_SIZE_LONG / (AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS);
                let mut p = 1.0f32;
                while pf < pfe {
                    p = ffmax(p, hpfsmpl[pf].abs());
                    pf += 1;
                }
                pch.prev_energy_subshort[i] = p;
                energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS] = p;
                energy_short[1 + i / PSY_LAME_NUM_SUBBLOCKS] += p;

                /* NOTE: The indexes below are [i + 3 - 2] in the LAME source. */
                let p2 = if p > energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS - 2] {
                    p / energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS - 2]
                } else if energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS - 2] > p * 10.0 {
                    energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS - 2] / (p * 10.0)
                } else {
                    0.0
                };
                attack_intensity[i + PSY_LAME_NUM_SUBBLOCKS] = p2;
            }
            for i in 0..AAC_NUM_BLOCKS_SHORT {
                pch.next_win_level[i] = energy_short[1 + i];
            }

            /* pre-echo-aware threshold relaxation + periodicity/novelty check */
            {
                let mut frame_peak = 1.0f32;
                let mut env = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
                let mut denv = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
                let nov_gate = 1.25f32;
                denv[..PSY_LAME_HIST].copy_from_slice(&pch.dif_env_hist);
                {
                    let sub = AAC_BLOCK_SIZE_LONG / (AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS);
                    for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
                        let mut p = 0.0f32;
                        for j2 in i * sub + 1..(i + 1) * sub {
                            p = ffmax(p, (la[j2] - la[j2 - 1]).abs());
                        }
                        denv[PSY_LAME_HIST + i] = ffmax(p * 32768.0, 1.0);
                    }
                }
                pch.dif_env_hist
                    .copy_from_slice(&denv[AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS
                        ..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS + PSY_LAME_HIST]);
                env[..PSY_LAME_HIST].copy_from_slice(&pch.hp_env_hist);
                env[PSY_LAME_HIST..PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS]
                    .copy_from_slice(&energy_subshort[PSY_LAME_NUM_SUBBLOCKS..]);
                for i in PSY_LAME_NUM_SUBBLOCKS..(AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS {
                    frame_peak = ffmax(frame_peak, energy_subshort[i]);
                }
                for i in 0..(AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS {
                    if attacks[i / PSY_LAME_NUM_SUBBLOCKS] == 0 {
                        let mut thr = pch.attack_threshold;
                        if i >= PSY_LAME_NUM_SUBBLOCKS
                            && pch.frames_since_short as usize >= PSY_LAME_PE_GAP
                            && energy_subshort[i - PSY_LAME_NUM_SUBBLOCKS] < PSY_LAME_PE_QUIET * frame_peak
                        {
                            thr *= PSY_LAME_PE_RED;
                        }
                        if attack_intensity[i] > thr {
                            if nov_gate > 0.0 && i >= PSY_LAME_NUM_SUBBLOCKS {
                                let pos = PSY_LAME_HIST + i - PSY_LAME_NUM_SUBBLOCKS;
                                let mut nearmax = 1.0f32;
                                let mut deepmax = 1.0f32;
                                for k in 3..=8 {
                                    nearmax = ffmax(nearmax, env[pos - k]);
                                }
                                for k in 3..=PSY_LAME_NOV_BACK {
                                    deepmax = ffmax(deepmax, env[pos - k]);
                                }
                                if energy_subshort[i] < nov_gate * nearmax
                                    || (energy_subshort[i] < nov_gate * deepmax
                                        && pch.frames_since_short as usize >= PSY_LAME_PE_GAP)
                                {
                                    continue; /* periodic, not an onset */
                                }
                            }
                            if i >= PSY_LAME_NUM_SUBBLOCKS {
                                let pos = PSY_LAME_HIST + i - PSY_LAME_NUM_SUBBLOCKS;
                                let mut dmax = 1.0f32;
                                let mut premin = 1e30f32;
                                for k in 1..=PSY_LAME_NOV_BACK {
                                    dmax = ffmax(dmax, denv[pos - k]);
                                }
                                for k in 1..=4 {
                                    premin = ffmin(premin, env[pos - k]);
                                }
                                if denv[pos] < PSY_LAME_HFN_REL * dmax
                                    && denv[pos] < PSY_LAME_HFN_ABS
                                    && premin * PSY_LAME_HFN_PRE > energy_subshort[i]
                                {
                                    continue;
                                }
                            }
                            attacks[i / PSY_LAME_NUM_SUBBLOCKS] = (i % PSY_LAME_NUM_SUBBLOCKS) as i32 + 1;
                        }
                    }
                }
            }

            /* should have energy change between short blocks, in order to avoid periodic signals */
            for i in 1..AAC_NUM_BLOCKS_SHORT + 1 {
                let u = energy_short[i - 1];
                let v = energy_short[i];
                let m = ffmax(u, v);
                if m < 40000.0 {
                    if u < 2.3f32 * v && v < 2.3f32 * u {
                        if i == 1 && attacks[0] < attacks[i] {
                            attacks[0] = 0;
                        }
                        attacks[i] = 0;
                    }
                }
                att_sum += attacks[i];
            }

            /* Gap-onset detection on the broadband envelope */
            {
                let mut renv = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
                let mut henv = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
                // walls[2] = { &pch->gap_wall, &pch->gap_wall_hp }
                renv[..PSY_LAME_HIST].copy_from_slice(&pch.raw_env_hist);
                for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
                    let mut p = 0.0f32;
                    for j2 in 0..64 {
                        p = ffmax(p, la[i * 64 + j2].abs());
                    }
                    renv[PSY_LAME_HIST + i] = ffmax(p * 32768.0, 1.0);
                }
                henv[..PSY_LAME_HIST].copy_from_slice(&pch.hp_env_hist);
                henv[PSY_LAME_HIST..PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS]
                    .copy_from_slice(&energy_subshort[PSY_LAME_NUM_SUBBLOCKS..]);
                for e in 0..2 {
                    let ev: &[f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS] =
                        if e == 0 { &renv } else { &henv };
                    let mut wall = if e == 0 { pch.gap_wall } else { pch.gap_wall_hp };
                    for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
                        let b = (i + PSY_LAME_NUM_SUBBLOCKS) / PSY_LAME_NUM_SUBBLOCKS;
                        let pos = PSY_LAME_HIST + i;
                        let cand = ev[pos];
                        let quiet = wall / PSY_LAME_GAP_DEPTH;
                        let mut run = 0;
                        let mut k0 = 0;
                        for k in 3..=8 {
                            if ev[pos - k] < quiet {
                                k0 = k;
                                break;
                            }
                        }
                        if k0 != 0 {
                            let mut k = k0;
                            while k <= PSY_LAME_GAP_BACK && ev[pos - k] < quiet {
                                run += 1;
                                k += 1;
                            }
                        }
                        if e == 1 && !(run >= 4) {
                            let mut dmax = 1.0f32;
                            for k in 3..=PSY_LAME_GAP_BACK {
                                dmax = ffmax(dmax, ev[pos - k]);
                            }
                            if cand > PSY_LAME_GAP_TOWER * dmax {
                                run = 4; /* qualify via the same fire path */
                            }
                        }
                        if attacks[b] == 0 && run >= 4 && cand > PSY_LAME_GAP_LEVEL * wall && cand > PSY_LAME_GAP_FLOOR
                        {
                            attacks[b] = ((i + PSY_LAME_NUM_SUBBLOCKS) % PSY_LAME_NUM_SUBBLOCKS) as i32 + 1;
                            att_sum += attacks[b];
                        }
                        wall = ffmax(wall * 0.996, cand);
                    }
                    if e == 0 {
                        pch.gap_wall = wall;
                    } else {
                        pch.gap_wall_hp = wall;
                    }
                }
                pch.raw_env_hist
                    .copy_from_slice(&renv[AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS
                        ..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS + PSY_LAME_HIST]);
            }

            /* roll the HP sub-block peak history */
            pch.hp_env_hist.copy_within(AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS.., 0);
            pch.hp_env_hist[PSY_LAME_HIST - AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS..]
                .copy_from_slice(&energy_subshort[PSY_LAME_NUM_SUBBLOCKS..PSY_LAME_NUM_SUBBLOCKS + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS]);

            if pch.next_attack0_zero != 0 {
                attacks[0] = 0;
            }
            pch.next_attack0_zero = (attacks[AAC_NUM_BLOCKS_SHORT] == 0) as i32;

            if attacks[0] <= pch.prev_attack {
                attacks[0] = 0;
            }

            att_sum += attacks[0];

            /* If the previous attack happened in the last sub-block of the previous
             * sequence, or if there's a new attack, use short window */
            if pch.prev_attack as usize == PSY_LAME_NUM_SUBBLOCKS || att_sum != 0 {
                uselongblock = 0;
                for i in 1..AAC_NUM_BLOCKS_SHORT + 1 {
                    if attacks[i] != 0 && attacks[i - 1] != 0 {
                        attacks[i] = 0;
                    }
                }
            }
        } else {
            /* We have no lookahead info, so just use same type as the previous sequence. */
            uselongblock = (prev_type != EIGHT_SHORT_SEQUENCE) as i32;
        }
        uselongblock
    }

    /// `lame_apply_block_type()`.
    fn lame_apply_block_type(pch: &mut AacPsyChannel, wi: &mut FFPsyWindowInfo, uselongblock: i32) {
        let mut blocktype = ONLY_LONG_SEQUENCE;
        if uselongblock != 0 {
            if pch.next_window_seq == EIGHT_SHORT_SEQUENCE {
                blocktype = LONG_STOP_SEQUENCE;
            }
        } else {
            blocktype = EIGHT_SHORT_SEQUENCE;
            if pch.next_window_seq == ONLY_LONG_SEQUENCE {
                pch.next_window_seq = LONG_START_SEQUENCE;
            }
            if pch.next_window_seq == LONG_STOP_SEQUENCE {
                pch.next_window_seq = EIGHT_SHORT_SEQUENCE;
            }
        }
        wi.window_type[0] = pch.next_window_seq;
        pch.next_window_seq = blocktype;
    }

    /// `psy_lame_apply()`: decision half.
    fn psy_lame_apply(
        &mut self,
        channel: usize,
        uselongblock: i32,
        attacks: &[i32; AAC_NUM_BLOCKS_SHORT + 1],
        prev_type: i32,
        have_la: bool,
    ) -> FFPsyWindowInfo {
        let pch = &mut self.model.ch[channel];
        let mut wi = FFPsyWindowInfo::default();
        if have_la {
            pch.frames_since_short = if uselongblock != 0 {
                pch.frames_since_short + 1
            } else {
                0
            };
        }
        Self::lame_apply_block_type(pch, &mut wi, uselongblock);
        wi.window_type[1] = prev_type;
        if wi.window_type[0] != EIGHT_SHORT_SEQUENCE {
            wi.num_windows = 1;
            wi.grouping[0] = 1;
            if wi.window_type[0] == LONG_START_SEQUENCE {
                wi.window_shape = 0;
            } else {
                wi.window_shape = 1;
            }
        } else {
            let mut lastgrp = 0usize;
            wi.num_windows = 8;
            wi.window_shape = 0;
            for i in 0..8 {
                if (pch.next_grouping >> i) & 1 == 0 {
                    lastgrp = i;
                }
                wi.grouping[lastgrp] += 1;
            }
        }

        /* Determine grouping, based on the location of the first attack, and save for
         * the next frame. */
        let mut grouping = 0usize;
        for i in 0..9 {
            if attacks[i] != 0 {
                grouping = i;
                break;
            }
        }
        pch.next_grouping = WINDOW_GROUPING[grouping];

        {
            /* energy-homogeneous grouping */
            let mut bits = 0u8;
            let mut glen = 1usize;
            for i in 1..AAC_NUM_BLOCKS_SHORT {
                let a = pch.next_win_level[i];
                let b = pch.next_win_level[i - 1];
                let hi = ffmax(a, b);
                let lo = ffmax(ffmin(a, b), 1.0);
                if hi <= lo * PSY_LAME_GRP_RATIO && glen < PSY_LAME_GRP_MAX {
                    bits |= 1 << i;
                    glen += 1;
                } else {
                    glen = 1;
                }
            }
            pch.next_grouping = bits;
        }
        pch.prev_attack = attacks[AAC_NUM_BLOCKS_SHORT - 1];
        wi
    }

    /// `psy_lame_window()`.
    pub fn window(&mut self, la: Option<&[f32]>, channel: usize, prev_type: i32) -> FFPsyWindowInfo {
        let mut attacks = [0i32; AAC_NUM_BLOCKS_SHORT + 1];
        let uselongblock = self.psy_lame_detect(channel, la, prev_type, &mut attacks);
        self.psy_lame_apply(channel, uselongblock, &attacks, prev_type, la.is_some())
    }

    /// `psy_lame_window_pair()`: pair-synced block switching.
    #[allow(clippy::too_many_arguments)]
    pub fn window_pair(
        &mut self,
        la0: Option<&[f32]>,
        la1: Option<&[f32]>,
        channel0: usize,
        channel1: usize,
        prev_type0: i32,
        prev_type1: i32,
        wi: &mut [FFPsyWindowInfo; 2],
    ) {
        let mut att0 = [0i32; AAC_NUM_BLOCKS_SHORT + 1];
        let mut att1 = [0i32; AAC_NUM_BLOCKS_SHORT + 1];
        let u0 = self.psy_lame_detect(channel0, la0, prev_type0, &mut att0);
        let u1 = self.psy_lame_detect(channel1, la1, prev_type1, &mut att1);
        let u = u0 & u1;

        if self.pair_decoupled[(channel0 >> 1) & 15] {
            wi[0] = self.psy_lame_apply(channel0, u0, &att0, prev_type0, la0.is_some());
            wi[1] = self.psy_lame_apply(channel1, u1, &att1, prev_type1, la1.is_some());
            return;
        }

        let mut merged = [0i32; AAC_NUM_BLOCKS_SHORT + 1];
        for i in 0..AAC_NUM_BLOCKS_SHORT + 1 {
            merged[i] = if att0[i] != 0 { att0[i] } else { att1[i] };
        }
        for i in 0..AAC_NUM_BLOCKS_SHORT {
            let m = ffmax(self.model.ch[channel0].next_win_level[i], self.model.ch[channel1].next_win_level[i]);
            self.model.ch[channel0].next_win_level[i] = m;
            self.model.ch[channel1].next_win_level[i] = m;
        }
        wi[0] = self.psy_lame_apply(channel0, u, &merged, prev_type0, la0.is_some());
        wi[1] = self.psy_lame_apply(channel1, u, &merged, prev_type1, la1.is_some());
    }

    /* -------------------------------------------------------------- */
    /* 3GPP analysis                                                  */
    /* -------------------------------------------------------------- */

    /// `psy_3gpp_analyze_channel()`.
    fn psy_3gpp_analyze_channel(
        &mut self,
        channel: usize,
        coefs: &[f32],
        wi: &FFPsyWindowInfo,
        cfg: EncConfig,
    ) {
        let pctx = &mut self.model;
        let is8 = wi.num_windows == 8;
        let num_bands = self.num_bands[is8 as usize] as usize;
        let band_sizes = self.bands[is8 as usize];

        // Handle rewind state for rate-loop re-analysis.
        {
            let pch = &mut pctx.ch[channel];
            if cfg.frame_num != pch.rc_frame_num {
                pch.rc_frame_num = cfg.frame_num;
                pch.rc_prev_band = pch.prev_band;
            } else {
                pch.prev_band = pch.rc_prev_band;
            }
        }

        let pch = &mut pctx.ch[channel];
        let mut spread_en = [0.0f32; 128];
        let mut a = 0.0f32;
        let mut active_lines = 0.0f32;
        let mut norm_fac = 0.0f32;
        let mut pe = if pctx.chan_bitrate > 32000 {
            0.0f32
        } else {
            ffmax(50.0f32, 100.0f32 - pctx.chan_bitrate as f32 * 100.0f32 / 32000.0f32)
        };
        let mut s2l = [0u8; 16];
        let start_after_long = is8 && wi.window_type[1] == LONG_START_SEQUENCE;
        if start_after_long {
            let ls = self.bands[0];
            let ln = self.num_bands[0] as usize;
            let ss = self.bands[1];
            let mut lacc = 0usize;
            let mut sacc = 0usize;
            let mut gl = 0usize;
            for gs in 0..num_bands.min(16) {
                let center8 = (sacc + ss[gs] as usize / 2) * 8;
                while gl < ln - 1 && lacc + ls[gl] as usize <= center8 {
                    lacc += ls[gl] as usize;
                    gl += 1;
                }
                s2l[gs] = gl as u8;
                sacc += ss[gs] as usize;
            }
        }

        let avoid_hole_thr = if is8 { PSY_3GPP_AH_THR_SHORT } else { PSY_3GPP_AH_THR_LONG };
        let bandwidth = if self.cutoff != 0 { self.cutoff } else { aac_cutoff(&cfg) };
        let cutoff = bandwidth * 2048 / wi.num_windows / cfg.sample_rate;

        //calculate energies, initial thresholds and related values - 5.4.2 "Threshold Calculation"
        calc_thr_3gpp(wi, num_bands, pch, band_sizes, coefs, cutoff);

        //modify thresholds and energies - spread, threshold in quiet, pre-echo control
        for w in (0..wi.num_windows as usize * 16).step_by(16) {
            let bands = &mut pch.band[w..];
            /* 5.4.2.3 "Spreading" & 5.4.3 "Spread Energy Calculation" */
            spread_en[w] = bands[0].energy;
            for g in 1..num_bands {
                bands[g].thr = ffmax(bands[g].thr, bands[g - 1].thr * pctx.psy_coef[is8 as usize][g].spread_hi[0]);
                spread_en[w + g] = ffmax(bands[g].energy, spread_en[w + g - 1] * pctx.psy_coef[is8 as usize][g].spread_hi[1]);
            }
            for g in (0..num_bands - 1).rev() {
                bands[g].thr = ffmax(bands[g].thr, bands[g + 1].thr * pctx.psy_coef[is8 as usize][g].spread_low[0]);
                spread_en[w + g] = ffmax(spread_en[w + g], spread_en[w + g + 1] * pctx.psy_coef[is8 as usize][g].spread_low[1]);
            }
            //5.4.2.4 "Threshold in quiet"
            for g in 0..num_bands {
                let band = &mut pch.band[w + g];
                band.thr_quiet = ffmax(band.thr, pctx.psy_coef[is8 as usize][g].ath);
                band.thr = band.thr_quiet;
                //5.4.2.5 "Pre-echo control"
                if !(wi.window_type[0] == LONG_STOP_SEQUENCE || (w == 0 && wi.window_type[1] == LONG_START_SEQUENCE)) {
                    band.thr = ffmax(PSY_3GPP_RPEMIN * band.thr, ffmin(band.thr, PSY_3GPP_RPELEV * pch.prev_band[w + g].thr_quiet));
                } else if w == 0 && start_after_long {
                    band.thr = ffmax(PSY_3GPP_RPEMIN * band.thr, ffmin(band.thr, PSY_3GPP_RPELEV * pch.prev_band[s2l[g.min(15)] as usize].thr / 8.0));
                }

                /* 5.6.1.3.1 "Preparatory steps of the perceptual entropy calculation" */
                pe += calc_pe_3gpp(band);
                a += band.pe_const;
                active_lines += band.active_lines;

                /* 5.6.1.3.3 "Selection of the bands for avoidance of holes" */
                if spread_en[w + g] * avoid_hole_thr > band.energy || pctx.psy_coef[is8 as usize][g].min_snr > 1.0 {
                    band.avoid_holes = PSY_3GPP_AH_NONE;
                } else {
                    band.avoid_holes = PSY_3GPP_AH_INACTIVE;
                }
            }
        }

        /* 5.6.1.3.2 "Calculation of the desired perceptual entropy" */
        self.ch[channel].entropy = pe;
        let desired_pe;
        let desired_bits;
        if self.unbounded_pe {
            let mut dpe = pe * 120.0f32 / (2.0f32 * 2.5f32 * 120.0f32);
            let mut dbits = std::cmp::min(2560, pe_to_bits(dpe) as i32);
            dpe = bits_to_pe(dbits as f32);
            let _ = &mut dbits;
            desired_pe = dpe;
            desired_bits = dbits;
            pctx.pe.max = ffmax(pe, pctx.pe.max);
            pctx.pe.min = ffmin(pe, pctx.pe.min);
        } else if cfg.flags_qscale {
            let mut dpe = pe * (if cfg.global_quality != 0 { cfg.global_quality } else { 120 }) as f32
                / (2.0f32 * 2.5f32 * 120.0f32);
            let mut dbits = std::cmp::min(2560, pe_to_bits(dpe) as i32);
            dpe = bits_to_pe(dbits as f32);
            /* PE slope smoothing */
            if self.bitres.bits > 0 {
                dbits = std::cmp::min(2560, pe_to_bits(dpe) as i32);
                dpe = bits_to_pe(dbits as f32);
            }
            desired_pe = dpe;
            desired_bits = dbits;
            pctx.pe.max = ffmax(pe, pctx.pe.max);
            pctx.pe.min = ffmin(pe, pctx.pe.min);
        } else {
            let dbits = calc_bit_demand(
                &mut pctx.fill_level,
                pctx.frame_bits,
                &mut pctx.pe,
                pe,
                self.bitres.bits,
                self.bitres.size,
                is8,
            );
            let mut dpe = bits_to_pe(dbits as f32);
            /* NOTE: PE correction is kept simple. */
            if self.bitres.bits > 0 {
                dpe *= av_clipf(
                    pctx.pe.previous / bits_to_pe(self.bitres.bits as f32),
                    1.0f32 / 1.15f32,
                    1.15f32,
                );
            }
            desired_pe = dpe;
            desired_bits = dbits;
        }
        pctx.pe.previous = bits_to_pe(desired_bits as f32);
        self.bitres.alloc = desired_bits;
        let mut pe = pe;
        let mut a = a;
        let mut active_lines = active_lines;
        let mut norm_fac = norm_fac;
        let mut delta_pe = 0.0f32;

        if desired_pe < pe {
            /* 5.6.1.3.4 "First Estimation of the reduction value" */
            let mut reduction = f32::NAN;
            for w in (0..wi.num_windows as usize * 16).step_by(16) {
                reduction = calc_reduction_3gpp(a, desired_pe, pe, active_lines);
                pe = 0.0;
                a = 0.0;
                active_lines = 0.0;
                for g in 0..num_bands {
                    let band = &mut pch.band[w + g];
                    band.thr = calc_reduced_thr_3gpp(band, pctx.psy_coef[is8 as usize][g].min_snr, reduction);
                    /* recalculate PE */
                    pe += calc_pe_3gpp(band);
                    a += band.pe_const;
                    active_lines += band.active_lines;
                }
            }

            /* 5.6.1.3.5 "Second Estimation of the reduction value" */
            for _i in 0..2 {
                let mut pe_no_ah = 0.0f32;
                let desired_pe_no_ah;
                active_lines = 0.0;
                a = 0.0;
                for w in (0..wi.num_windows as usize * 16).step_by(16) {
                    for g in 0..num_bands {
                        let band = &pch.band[w + g];
                        if band.avoid_holes != PSY_3GPP_AH_ACTIVE {
                            pe_no_ah += band.pe;
                            a += band.pe_const;
                            active_lines += band.active_lines;
                        }
                    }
                }
                desired_pe_no_ah = ffmax(desired_pe - (pe - pe_no_ah), 0.0);
                if active_lines > 0.0 {
                    reduction = calc_reduction_3gpp(a, desired_pe_no_ah, pe_no_ah, active_lines);
                }

                pe = 0.0;
                for w in (0..wi.num_windows as usize * 16).step_by(16) {
                    for g in 0..num_bands {
                        let band = &mut pch.band[w + g];
                        if active_lines > 0.0 {
                            band.thr = calc_reduced_thr_3gpp(band, pctx.psy_coef[is8 as usize][g].min_snr, reduction);
                        }
                        pe += calc_pe_3gpp(band);
                        if band.thr > 0.0 {
                            band.norm_fac = band.active_lines / band.thr;
                        } else {
                            band.norm_fac = 0.0;
                        }
                        norm_fac += band.norm_fac;
                    }
                }
                delta_pe = desired_pe - pe;
                if (delta_pe.abs()) > 0.05f32 * desired_pe {
                    break;
                }
            }

            if pe < 1.15f32 * desired_pe {
                /* 6.6.1.3.6 "Final threshold modification by linearization" */
                norm_fac = if norm_fac != 0.0 { 1.0f32 / norm_fac } else { 0.0 };
                for w in (0..wi.num_windows as usize * 16).step_by(16) {
                    for g in 0..num_bands {
                        let band = &mut pch.band[w + g];
                        if band.active_lines > 0.5 {
                            let delta_sfb_pe = band.norm_fac * norm_fac * delta_pe;
                            let mut thr = band.thr;
                            thr *= (delta_sfb_pe / band.active_lines).exp2();
                            if thr > pctx.psy_coef[is8 as usize][g].min_snr * band.energy
                                && band.avoid_holes == PSY_3GPP_AH_INACTIVE
                            {
                                thr = ffmax(band.thr, pctx.psy_coef[is8 as usize][g].min_snr * band.energy);
                            }
                            band.thr = thr;
                        }
                    }
                }
            } else {
                /* 5.6.1.3.7 "Further perceptual entropy reduction" */
                let mut g = num_bands as i32;
                while pe > desired_pe && g > 0 {
                    g -= 1;
                    for w in (0..wi.num_windows as usize * 16).step_by(16) {
                        let band = &mut pch.band[w + g as usize];
                        if band.avoid_holes != PSY_3GPP_AH_NONE
                            && pctx.psy_coef[is8 as usize][g as usize].min_snr < PSY_SNR_1DB
                        {
                            pctx.psy_coef[is8 as usize][g as usize].min_snr = PSY_SNR_1DB;
                            /* a reduction step: never lower a threshold */
                            band.thr = ffmax(band.thr, band.energy * PSY_SNR_1DB);
                            pe += band.active_lines * 1.5f32 - band.pe;
                        }
                    }
                }
            }
        }

        /* Signal-relative mask ceiling. */
        {
            let qmode = self.unbounded_pe || cfg.flags_qscale;
            let lim = if qmode { PSY_THRFL_QUALITY } else { PSY_THRFL_CBR };
            let knee = if qmode { 0.0f32 } else { PSY_THRFL_CBR_KNEE };
            let lo = ff_exp10f(-lim / 10.0f32);
            let l2f = cfg.sample_rate as f32 / 2.0f32 / if wi.num_windows == 1 { 1024.0f32 } else { 128.0f32 };
            for w in (0..wi.num_windows as usize * 16).step_by(16) {
                let mut start = 0i32;
                for g in 0..num_bands {
                    let band = &mut pch.band[w + g];
                    if start as f32 * l2f >= knee {
                        band.thr = ffmin(band.thr, ffmax(pctx.psy_coef[is8 as usize][g].ath, band.energy * lo));
                    }
                    start += band_sizes[g] as i32;
                }
            }
        }

        for w in (0..wi.num_windows as usize * 16).step_by(16) {
            for g in 0..num_bands {
                let band = &pch.band[w + g];
                let psy_band = &mut self.ch[channel].psy_bands[w + g];
                psy_band.threshold = band.thr;
                psy_band.energy = band.energy;
                psy_band.spread = band.active_lines * 2.0f32 / band_sizes[g] as f32;
                psy_band.bits = pe_to_bits(band.pe) as i32;
            }
        }

        pch.prev_band.copy_from_slice(&pch.band);
    }

    /// `psy_3gpp_analyze()`.
    pub fn analyze(&mut self, channel: usize, coefs: &[&[f32]; 2], wi: &[FFPsyWindowInfo; 2], cfg: EncConfig) {
        /* The encoder's rate-control loop may re-run the analysis for the same
         * frame; carried state must advance exactly once per frame. */
        {
            let pctx = &mut self.model;
            if cfg.frame_num != pctx.rc_frame_num {
                pctx.rc_frame_num = cfg.frame_num;
                pctx.rc_first_ch = channel as i32;
                pctx.rc_fill_level = pctx.fill_level;
                pctx.rc_pe_min = pctx.pe.min;
                pctx.rc_pe_max = pctx.pe.max;
                pctx.rc_pe_previous = pctx.pe.previous;
            } else if channel as i32 == pctx.rc_first_ch {
                pctx.fill_level = pctx.rc_fill_level;
                pctx.pe.min = pctx.rc_pe_min;
                pctx.pe.max = pctx.rc_pe_max;
                pctx.pe.previous = pctx.rc_pe_previous;
            }
        }
        let group = self.find_group(channel as i32);
        let num_ch = self.group_num_ch[group];
        for ch in 0..num_ch {
            self.psy_3gpp_analyze_channel(channel + ch, coefs[ch], &wi[ch], cfg);
        }
    }
}

/// `AAC_CUTOFF_FROM_BITRATE()` / `AAC_CUTOFF()`.
pub fn aac_cutoff_from_bitrate(bit_rate: i64, channels: i32, sample_rate: i32) -> i32 {
    if bit_rate != 0 {
        let br = bit_rate;
        let a = std::cmp::min(
            std::cmp::min(
                std::cmp::max(br / channels as i64 / 5, br / channels as i64 * 15 / 32 - 5500) as i32,
                3000 + (br / channels as i64 / 4) as i32,
            ),
            12000 + (br / channels as i64 / 16) as i32,
        );
        std::cmp::min(std::cmp::min(a, 22000), sample_rate / 2)
    } else {
        sample_rate / 2
    }
}

pub fn aac_cutoff(cfg: &EncConfig) -> i32 {
    if cfg.flags_qscale {
        cfg.sample_rate / 2
    } else {
        aac_cutoff_from_bitrate(cfg.bit_rate, cfg.channels, cfg.sample_rate)
    }
}

/// LAME psy model FIR coefficient table.
const PSY_FIR_COEFFS: [f32; 10] = [
    -8.65163e-18 * 2.0, -0.00851586 * 2.0, -6.74764e-18 * 2.0, 0.0209036 * 2.0,
    -3.36639e-17 * 2.0, -0.0438162 * 2.0, -1.54175e-17 * 2.0, 0.0931738 * 2.0,
    -5.52212e-17 * 2.0, -0.313819 * 2.0,
];
