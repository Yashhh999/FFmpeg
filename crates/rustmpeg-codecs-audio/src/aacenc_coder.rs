//! AAC encoder coefficient coder - literal port of `libavcodec/aaccoder.c`,
//! `libavcodec/aaccoder_nmr.h`, `libavcodec/aaccoder_trellis.h` and
//! `libavcodec/aacencdsp.c` (release/9.1), default NMR path.
//!
//! The NMR coder optimizes a noise-to-mask objective with a Viterbi search
//! over scalefactors; lambda is bisected against the frame bit budget. PNS is
//! integrated into the same objective after the lambda settle.

use crate::aacenc::*;
use crate::aacenc_psy::{
    av_clipd, av_clipf, ffmax, ffmin, AacPsyChannel, EncConfig, FFPsyBand, FFPsyContext,
};
use crate::aacenc_tables as tab;
use rustmpeg_bitstream::writer::PutBitContext;

/// `NMR_NCAND`: per-band scalefactor candidates above the finest codeable sf.
pub const NMR_NCAND: usize = 96;

/* NMR tuning constants (aaccoder_nmr.h). */
const NMR_ITERS: i32 = 14;
const NMR_IFINE: i32 = 9;
const NMR_CITERS: i32 = 7;
const NMR_CWARM: i32 = 5;
const NMR_COARSE: i32 = 8;
pub(crate) const NMR_STEP: i32 = 1;
const NMR_PNS_BITS: i32 = 9;
const NMR_PNS_HOLE_FRAC: f32 = 0.5;
const NMR_PNS_HOLE_SPREAD: f32 = 0.5;
const NMR_PNS_HOLE_LAM: f32 = 20.0;
const NMR_RC_K_CBR: f32 = 0.5;
const NMR_RC_ITERS: i32 = 8;
const NMR_RC_CORR: f32 = 1.5;
const NMR_RC_CAPK: f32 = 3.0;
const NMR_VBR_ANCHOR: f32 = -0.75;
const NMR_VBR_TMIN: f32 = -3.8;
const NMR_ABR_TMIN: f32 = -3.0;
const NMR_ABR_TMAX: f32 = 2.5;
const NMR_ABR_K: f32 = 0.003;
const NMR_ABR_EMA: f32 = 0.0023;
const NMR_ABR_STEP: f32 = 0.15;
const NMR_ABR_HOLD: i32 = 120;
const NMR_ABR_BOOT_GAIN: f32 = 1.2;
const NMR_ABR_TOL: f32 = 0.02;
const NMR_ABR_BOOTS: i32 = 6;
const NMR_ABR_SETTLE: i32 = 100;
const NMR_INFL_HF: f32 = 0.10;
const NMR_CBR_BUF: i32 = 1536;
const NMR_SLEW: f32 = 1.6;
const NMR_SLEW_RUN: f32 = 1.15;
const NMR_RC_CITERS: i32 = 3;
const NMR_TRANS_PM: f32 = 2.0;
const NMR_ZERO_STICKY: f32 = 0.5;
const NMR_GROUP_KEEP: f32 = 0.25;
const NMR_HF_TAPER: f32 = 0.08;
const NMR_HF_TAPER_KNEE: f32 = 8000.0;
const NMR_BURST_GAP: i32 = 10;
const NMR_BURST_GAIN: f32 = 8.0;
const NMR_SHORT_BOOST: f32 = 2.0;
const NMR_RC_FITERS: i32 = 4;
const NMR_RC_TRACK: f32 = 0.1;
const NMR_PNS_NDGATE: f32 = 4.0;
const NMR_PNS_MAX_ET: f32 = 8.0;
const NMR_PNS_LAM: f32 = 100.0;
const NMR_PNS_ENTER: f32 = 0.7;
const NMR_PNS_STAY: f32 = 1.4;
const NMR_PNS_ON: u8 = 8;
const NMR_PNS_OFF: u8 = 4;

const NOISE_SPREAD_THRESHOLD: f32 = 0.9;
const NOISE_LAMBDA_REPLACE: f32 = 1.948;
const NOISE_LOW_LIMIT: f32 = 4000.0;

/// `NMR_SFBITS(d)`.
#[inline]
fn nmr_sfbits(d: i32) -> i32 {
    tab::SCALEFACTOR_BITS[av_clip(d + SCALE_DIFF_ZERO, 0, 2 * SCALE_MAX_DIFF) as usize] as i32
}

/* ------------------------------------------------------------------ */
/* aacencdsp.c                                                         */
/* ------------------------------------------------------------------ */

/// `abs_pow34_v()`.
pub fn abs_pow34_v(out: &mut [f32], input: &[f32], size: usize) {
    for i in 0..size {
        let a = input[i].abs();
        out[i] = (a * a.sqrt()).sqrt();
    }
}

/// `quantize_bands()`.
pub fn quantize_bands(
    out: &mut [i32],
    input: &[f32],
    scaled: &[f32],
    size: usize,
    is_signed: bool,
    maxval: i32,
    q34: f32,
    rounding: f32,
) {
    for i in 0..size {
        let qc = scaled[i] * q34;
        let mut tmp = ffmin(qc + rounding, maxval as f32) as i32;
        if is_signed && input[i] < 0.0 {
            tmp = -tmp;
        }
        out[i] = tmp;
    }
}

/// `nmr_trellis_step_c()`.
#[allow(clippy::too_many_arguments)]
pub fn nmr_trellis_step(
    dp: &mut [f32],
    bp: &mut [u8],
    dpp: &[f32],
    node: &[f32],
    lamsf: &[f32],
    n_cur: usize,
    n_prev: usize,
    base: i32,
    step: i32,
    mdiff: i32,
) {
    let dlo = (mdiff - base).div_euclid(step);
    let dhi = (mdiff + base).div_euclid(step);
    for o in 0..n_cur {
        let op_end = std::cmp::min(n_prev as i32, o as i32 + dhi + 1);
        let edge = base + o as i32 * step + mdiff;
        let mut best: i32 = -1;
        let mut bestc = f32::MAX;
        let mut op = std::cmp::max(0, o as i32 - dlo);
        while op < op_end {
            let c = dpp[op as usize] + lamsf[(edge - op * step) as usize];
            if c < bestc {
                bestc = c;
                best = op;
            }
            op += 1;
        }
        bp[o] = if best < 0 { 0 } else { best as u8 };
        dp[o] = if best < 0 { f32::MAX } else { node[o] + bestc };
    }
}

/* ------------------------------------------------------------------ */
/* Utility functions (aacenc_utils.h)                                  */
/* ------------------------------------------------------------------ */

/// `find_max_val()`.
pub fn find_max_val(group_len: usize, swb_size: usize, scaled: &[f32]) -> f32 {
    let mut maxval = 0.0f32;
    for w2 in 0..group_len {
        for i in 0..swb_size {
            maxval = ffmax(maxval, scaled[w2 * 128 + i]);
        }
    }
    maxval
}

/// `find_min_book()`.
pub fn find_min_book(maxval: f32, sf: i32) -> u8 {
    let q34 = tab::pow34sf_tab()[(POW_SF2_ZERO - sf + SCALE_ONE_POS - SCALE_DIV_512) as usize];
    let qmaxval = (maxval * q34 + C_QUANT) as i32;
    if qmaxval as usize >= AAC_MAXVAL_CB.len() {
        11
    } else {
        AAC_MAXVAL_CB[qmaxval as usize]
    }
}

/// `find_form_factor()`.
pub fn find_form_factor(group_len: usize, swb_size: usize, thresh: f32, scaled: &[f32], nzslope: f32) -> f32 {
    let iswb_size = 1.0 / swb_size as f32;
    let iswb_sizem1 = 1.0 / (swb_size - 1) as f32;
    let ethresh = thresh;
    let mut form = 0.0f32;
    let mut weight = 0.0f32;
    for w2 in 0..group_len {
        let mut e = 0.0f32;
        let mut e2 = 0.0f32;
        let mut var = 0.0f32;
        let mut maxval = 0.0f32;
        let mut nzl = 0.0f32;
        for i in 0..swb_size {
            let mut s = scaled[w2 * 128 + i].abs();
            maxval = ffmax(maxval, s);
            e += s;
            s *= s;
            e2 += s;
            if s >= ethresh {
                nzl += 1.0;
            } else if nzslope == 2.0 {
                nzl += (s / ethresh) * (s / ethresh);
            } else {
                nzl += ((s / ethresh).ln() * nzslope).exp();
            }
        }
        if e2 > thresh {
            e *= iswb_size;
            for i in 0..swb_size {
                let d = scaled[w2 * 128 + i].abs() - e;
                var += d * d;
            }
            var = (var * iswb_sizem1).sqrt();
            e2 *= iswb_size;
            let frm = e / ffmin(e + 4.0 * var, maxval);
            form += e2 * frm.sqrt() / ffmax(0.5, nzl);
            weight += e2;
        }
    }
    if weight > 0.0 {
        form / weight
    } else {
        1.0
    }
}

/// `coef2minsf()`.
pub fn coef2minsf(coef: f32) -> u8 {
    av_clip_uint8((coef.log2() * 4.0 - 69.0 + SCALE_ONE_POS as f32 - SCALE_DIV_512 as f32) as i32)
}

/// `coef2maxsf()`.
pub fn coef2maxsf(coef: f32) -> u8 {
    av_clip_uint8((coef.log2() * 4.0 + 6.0 + SCALE_ONE_POS as f32 - SCALE_DIV_512 as f32) as i32)
}

/// `quant_array_idx()`.
pub fn quant_array_idx(val: f32, arr: &[f32], num: usize) -> usize {
    let mut index = 0usize;
    let mut quant_min_err = f32::INFINITY;
    for (i, &a) in arr.iter().enumerate().take(num) {
        let error = (val - a) * (val - a);
        if error < quant_min_err {
            quant_min_err = error;
            index = i;
        }
    }
    index
}

/// `ff_init_nextband_map()`.
pub fn ff_init_nextband_map(sce: &Sce, nextband: &mut [u8; 128]) {
    let mut prevband = 0usize;
    for g in 0..128 {
        nextband[g] = g as u8;
    }
    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        for g in 0..sce.ics.num_swb as usize {
            if sce.zeroes[w * 16 + g] == 0 && sce.band_type[w * 16 + g] < RESERVED_BT {
                prevband = w * 16 + g;
                nextband[prevband] = prevband as u8;
            }
        }
        w += sce.ics.group_len[w] as usize;
    }
    nextband[prevband] = prevband as u8; // terminate
}

/// `ff_nextband_remove()`.
pub fn ff_nextband_remove(nextband: &mut [u8; 128], prevband: usize, band: usize) {
    nextband[prevband] = nextband[band];
}

/// `ff_sfdelta_can_remove_band()`.
pub fn ff_sfdelta_can_remove_band(sce: &Sce, nextband: &[u8; 128], prev_sf: i32, band: usize) -> bool {
    prev_sf >= 0
        && sce.sf_idx[nextband[band] as usize] >= prev_sf - SCALE_MAX_DIFF
        && sce.sf_idx[nextband[band] as usize] <= prev_sf + SCALE_MAX_DIFF
}

/// `ff_sfdelta_can_replace()`.
pub fn ff_sfdelta_can_replace(sce: &Sce, nextband: &[u8; 128], prev_sf: i32, new_sf: i32, band: usize) -> bool {
    new_sf >= prev_sf - SCALE_MAX_DIFF
        && new_sf <= prev_sf + SCALE_MAX_DIFF
        && sce.sf_idx[nextband[band] as usize] >= new_sf - SCALE_MAX_DIFF
        && sce.sf_idx[nextband[band] as usize] <= new_sf + SCALE_MAX_DIFF
}

/// `lcg_random()`: union { unsigned u; int s; }.
#[inline]
pub fn lcg_random(previous_val: i32) -> i32 {
    (previous_val as u32).wrapping_mul(1664525).wrapping_add(1013904223) as i32
}

/* ------------------------------------------------------------------ */
/* Quantization (aaccoder.c quantize_and_encode_band_cost_template)     */
/* ------------------------------------------------------------------ */

/// Bit flags for the cost template variants.
#[derive(Clone, Copy)]
pub struct CostFlags {
    pub bt_zero: bool,
    pub bt_unsigned: bool,
    pub bt_pair: bool,
    pub bt_esc: bool,
    pub bt_noise: bool,
    pub bt_stereo: bool,
    pub rounding: f32,
}

pub const CB_FLAGS: [(bool, bool, bool, bool, bool, bool, f32); 16] = [
    /* ZERO */ (true, false, false, false, false, false, ROUND_STANDARD),
    /* SQUAD */ (false, false, false, false, false, false, ROUND_STANDARD),
    /* SQUAD */ (false, false, false, false, false, false, ROUND_STANDARD),
    /* UQUAD */ (false, true, false, false, false, false, ROUND_STANDARD),
    /* UQUAD */ (false, true, false, false, false, false, ROUND_STANDARD),
    /* SPAIR */ (false, false, true, false, false, false, ROUND_STANDARD),
    /* SPAIR */ (false, false, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* ESC */ (false, true, true, true, false, false, ROUND_STANDARD),
    /* NONE cb12 */
    (false, false, false, false, false, false, ROUND_STANDARD),
    /* NOISE */ (false, false, false, false, true, false, ROUND_STANDARD),
    /* STEREO */ (false, false, false, false, false, true, ROUND_STANDARD),
    /* STEREO */ (false, false, false, false, false, true, ROUND_STANDARD),
];

pub const CB_FLAGS_RTZ: [(bool, bool, bool, bool, bool, bool, f32); 16] = [
    /* ZERO */ (true, false, false, false, false, false, ROUND_STANDARD),
    /* SQUAD */ (false, false, false, false, false, false, ROUND_STANDARD),
    /* SQUAD */ (false, false, false, false, false, false, ROUND_STANDARD),
    /* UQUAD */ (false, true, false, false, false, false, ROUND_STANDARD),
    /* UQUAD */ (false, true, false, false, false, false, ROUND_STANDARD),
    /* SPAIR */ (false, false, true, false, false, false, ROUND_STANDARD),
    /* SPAIR */ (false, false, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* UPAIR */ (false, true, true, false, false, false, ROUND_STANDARD),
    /* ESC_RTZ */ (false, true, true, true, false, false, ROUND_TO_ZERO),
    /* NONE cb12 */
    (false, false, false, false, false, false, ROUND_STANDARD),
    /* NOISE */ (false, false, false, false, true, false, ROUND_STANDARD),
    /* STEREO */ (false, false, false, false, false, true, ROUND_STANDARD),
    /* STEREO */ (false, false, false, false, false, true, ROUND_STANDARD),
];

fn esc_pow43() -> &'static [f32; 1 << 13] {
    static T: std::sync::OnceLock<[f32; 1 << 13]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut a = [0f32; 1 << 13];
        for (c, v) in a.iter_mut().enumerate() {
            *v = c as f32 * (c as f32).cbrt();
        }
        a
    })
}

/// Borrowed pieces of `AACEncContext` used by the band-cost functions.
pub struct QuantCtx<'a> {
    pub scoefs: &'a mut [f32; 1024],
    pub qcoefs: &'a mut [i32; 96],
    pub cache: &'a mut [[QuantizeBandCostCacheEntry; 128]; 256],
    pub cache_gen: &'a mut u16,
}

impl QuantCtx<'_> {
    pub fn quantize_band_cost_cache_init(&mut self) {
        *self.cache_gen = self.cache_gen.wrapping_add(1);
        if *self.cache_gen == 0 {
            for row in self.cache.iter_mut() {
                for e in row.iter_mut() {
                    *e = QuantizeBandCostCacheEntry::default();
                }
            }
            *self.cache_gen = 1;
        }
    }
}

/// Encoder state used by the NMR trellis (plus the quantizer scratch).
pub struct CoderCtx<'a> {
    pub cfg: &'a EncConfig,
    pub options: &'a AacEncOptions,
    pub channels: i32,
    pub bandwidth: i32,
    pub psy: &'a mut FFPsyContext,
    pub nmr: &'a mut AacNmrCurves,
    pub quant: QuantCtx<'a>,
    pub lambda: f32,
    pub cur_channel: i32,
}

/// `quantize_and_encode_band_cost_template()`.
#[allow(clippy::too_many_arguments)]
fn quantize_and_encode_band_cost_template(
    mut pb: Option<&mut PutBitContext>,
    input: &[f32],
    out: Option<&mut [f32]>,
    scaled: &[f32],
    qcoefs: &mut [i32; 96],
    size: usize,
    scale_idx: i32,
    mut cb: usize,
    lambda: f32,
    uplim: f32,
    bits: Option<&mut i32>,
    energy: Option<&mut f32>,
    f: (bool, bool, bool, bool, bool, bool, f32),
) -> f32 {
    let (bt_zero, bt_unsigned, bt_pair, bt_esc, bt_noise, bt_stereo, rounding) = f;
    if bt_esc {
        cb = ESC_BT as usize;
    }
    let q_idx = (POW_SF2_ZERO - scale_idx + SCALE_ONE_POS - SCALE_DIV_512) as usize;
    let q = tab::pow2sf_tab()[q_idx];
    let q34 = tab::pow34sf_tab()[q_idx];
    let iq = tab::pow2sf_tab()[(POW_SF2_ZERO + scale_idx - SCALE_ONE_POS + SCALE_DIV_512) as usize];
    let clipped_escape = 165140.0f32 * iq;
    let mut cost = 0.0f32;
    let mut qenergy = 0.0f32;
    let dim = if bt_pair { 2 } else { 4 };
    let mut resbits = 0i32;

    if bt_zero || bt_noise || bt_stereo {
        for i in 0..size {
            cost += input[i] * input[i];
        }
        if let Some(b) = bits {
            *b = 0;
        }
        if let Some(e) = energy {
            *e = qenergy;
        }
        if let Some(out) = out {
            let mut i = 0;
            while i < size {
                for j in 0..dim {
                    out[i + j] = 0.0;
                }
                i += dim;
            }
        }
        return cost * lambda;
    }
    {
        let maxval = AAC_CB_MAXVAL[cb] as i32;
        let signed = !bt_unsigned;
        quantize_bands(qcoefs, input, scaled, size, signed, maxval, q34, rounding);
    }
    let off = if bt_unsigned { 0 } else { AAC_CB_MAXVAL[cb] as i32 };
    let mut out = out;
    let mut i = 0usize;
    while i < size {
        let quants = &qcoefs[i..];
        let mut curidx = 0usize;
        for j in 0..dim {
            curidx *= AAC_CB_RANGE[cb] as usize;
            curidx += (quants[j] + off) as usize;
        }
        let curbits_base = tab::SPECTRAL_BITS[cb - 1][curidx] as i32;
        let vec = &tab::CODEBOOK_VECTORS[cb - 1][curidx * dim..];
        let mut curbits = curbits_base;
        let mut rd = 0.0f32;
        if bt_unsigned {
            for j in 0..dim {
                let t = input[i + j].abs();
                let mut quantized;
                if bt_esc && vec[j] == 64.0 {
                    if t >= clipped_escape {
                        quantized = clipped_escape;
                        curbits += 21;
                    } else {
                        let c = av_clip_uintp2(quant(t, q, rounding), 13);
                        quantized = esc_pow43()[c as usize] * iq;
                        curbits += av_log2(c) * 2 - 4 + 1;
                    }
                } else {
                    quantized = vec[j] * iq;
                }
                let di = t - quantized;
                if let Some(o) = out.as_deref_mut() {
                    o[i + j] = if input[i + j] >= 0.0 { quantized } else { -quantized };
                }
                if vec[j] != 0.0 {
                    curbits += 1;
                }
                qenergy += quantized * quantized;
                rd += di * di;
                if DBG_BAND.load(std::sync::atomic::Ordering::Relaxed) {
                    atrace!(
                        "ESCQJ {} {} {} {} {} {} {}\n",
                        i, j, qcoefs[i + j], input[i + j], hexfloat(quantized), curbits,
                        hexfloat(rd)
                    );
                }
            }
        } else {
            for j in 0..dim {
                let quantized = vec[j] * iq;
                qenergy += quantized * quantized;
                if let Some(o) = out.as_deref_mut() {
                    o[i + j] = quantized;
                }
                rd += (input[i + j] - quantized) * (input[i + j] - quantized);
                if DBG_BAND.load(std::sync::atomic::Ordering::Relaxed) {
                    atrace!(
                        "ESCQJ {} {} {} {} {} {} {}\n",
                        i, j, qcoefs[i + j], input[i + j], hexfloat(quantized), curbits,
                        hexfloat(rd)
                    );
                }
            }
        }
        cost += rd * lambda + curbits as f32;
        resbits += curbits;
        if cost >= uplim {
            return uplim;
        }
        if let Some(pb) = pb.as_deref_mut() {
            pb.put_bits(curbits_base, tab::SPECTRAL_CODES[cb - 1][curidx] as u64);
            if bt_unsigned {
                for j in 0..dim {
                    if tab::CODEBOOK_VECTORS[cb - 1][curidx * dim + j] != 0.0 {
                        pb.put_bits(1, (input[i + j] < 0.0) as u64);
                    }
                }
            }
            if bt_esc {
                for j in 0..2 {
                    if tab::CODEBOOK_VECTORS[cb - 1][curidx * 2 + j] == 64.0 {
                        let coef = av_clip(quant(input[i + j].abs(), q, rounding), 16, (1 << 13) - 1);
                        let len = av_log2(coef);
                        pb.put_bits(len - 4 + 1, ((1 << (len - 4 + 1)) - 2) as u64);
                        put_sbits(pb, len, coef);
                    }
                }
            }
        }
        i += dim;
    }
    if let Some(b) = bits {
        *b = resbits;
    }
    if let Some(e) = energy {
        *e = qenergy;
    }
    cost
}

/// `quantize_band_cost()` (aacenc_quantization.h).
#[allow(clippy::too_many_arguments)]
pub fn quantize_band_cost(
    s: &mut QuantCtx,
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    uplim: f32,
    bits: Option<&mut i32>,
    energy: Option<&mut f32>,
) -> f32 {
    let f = CB_FLAGS[cb as usize];
    quantize_and_encode_band_cost_template(None, input, None, scaled, s.qcoefs, size, scale_idx, cb as usize, lambda, uplim, bits, energy, f)
}

/// `quantize_band_cost_bits()`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_band_cost_bits(
    s: &mut QuantCtx,
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    uplim: f32,
    bits: Option<&mut i32>,
    energy: Option<&mut f32>,
) -> i32 {
    let mut auxbits = 0i32;
    let f = CB_FLAGS[cb as usize];
    quantize_and_encode_band_cost_template(None, input, None, scaled, s.qcoefs, size, scale_idx, cb as usize, 0.0, uplim, Some(&mut auxbits), energy, f);
    if let Some(b) = bits {
        *b = auxbits;
    }
    auxbits
}

/// `quantize_band_cost_bits()` over raw scratch fields (borrow-friendly).
#[allow(clippy::too_many_arguments)]
pub fn quantize_band_cost_bits_parts(
    qcoefs: &mut [i32; 96],
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    uplim: f32,
) -> i32 {
    let mut auxbits = 0i32;
    let f = CB_FLAGS[cb as usize];
    quantize_and_encode_band_cost_template(
        None, input, None, scaled, qcoefs, size, scale_idx, cb as usize, 0.0, uplim,
        Some(&mut auxbits), None, f,
    );
    auxbits
}

static DBG_BAND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `quantize_band_cost_cached()` over raw scratch fields (borrow-friendly).
#[allow(clippy::too_many_arguments)]
fn quantize_band_cost_cached_parts(
    qcoefs: &mut [i32; 96],
    cache: &mut [[QuantizeBandCostCacheEntry; 128]; 256],
    cache_gen: &mut u16,
    w: usize,
    g: usize,
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    uplim: f32,
    bits: Option<&mut i32>,
    energy: Option<&mut f32>,
    rtz: u8,
) -> f32 {
    assert!((0..256).contains(&scale_idx));
    let generation = *cache_gen;
    let entry = cache[scale_idx as usize][w * 16 + g];
    if scale_idx == 145 && w == 0 && g == 0 {
        atrace!(
            "ESCCACHE pre gen={} egen={} cb={} ecb={} rtz={} erdz={} rd={} bits={}\n",
            generation, entry.generation, cb, entry.cb, rtz, entry.rtz,
            hexfloat(entry.rd), entry.bits
        );
    }
    let entry = if entry.generation != generation || entry.cb != cb || entry.rtz != rtz {
        let mut e = entry;
        let mut b = 0i32;
        let mut en = 0f32;
        DBG_BAND.store(
            scale_idx == 145 && w == 0 && g == 0,
            std::sync::atomic::Ordering::Relaxed,
        );
        e.rd = quantize_and_encode_band_cost_template(
            None, input, None, scaled, qcoefs, size, scale_idx, cb as usize, lambda, uplim,
            Some(&mut b), Some(&mut en), CB_FLAGS[cb as usize],
        );
        DBG_BAND.store(false, std::sync::atomic::Ordering::Relaxed);
        e.bits = b;
        e.energy = en;
        e.cb = cb;
        e.rtz = rtz;
        e.generation = generation;
        cache[scale_idx as usize][w * 16 + g] = e;
        e
    } else {
        entry
    };
    if scale_idx == 145 && w == 0 && g == 0 {
        atrace!(
            "ESCCACHE post rd={} bits={} cb={}\n",
            hexfloat(entry.rd), entry.bits, entry.cb
        );
    }
    if let Some(b) = bits {
        *b = entry.bits;
    }
    if let Some(e) = energy {
        *e = entry.energy;
    }
    entry.rd
}

/// `quantize_band_cost_cached()` (aacenc_quantization_misc.h).
#[allow(clippy::too_many_arguments)]
pub fn quantize_band_cost_cached(
    s: &mut QuantCtx,
    w: usize,
    g: usize,
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    uplim: f32,
    bits: Option<&mut i32>,
    energy: Option<&mut f32>,
    rtz: u8,
) -> f32 {
    quantize_band_cost_cached_parts(
        s.qcoefs, s.cache, s.cache_gen, w, g, input, scaled, size, scale_idx, cb, lambda, uplim,
        bits, energy, rtz,
    )
}

/// `quantize_and_encode_band()` (writes the spectral bits).
#[allow(clippy::too_many_arguments)]
pub fn quantize_and_encode_band(
    s: &mut QuantCtx,
    pb: &mut PutBitContext,
    input: &[f32],
    out: Option<&mut [f32]>,
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    rtz: bool,
) {
    let f = if rtz { CB_FLAGS_RTZ[cb as usize] } else { CB_FLAGS[cb as usize] };
    abs_pow34_v(s.scoefs, input, size);
    let scaled: &[f32] = &s.scoefs[..size];
    quantize_and_encode_band_cost_template(Some(pb), input, out, scaled, s.qcoefs, size, scale_idx, cb as usize, lambda, f32::INFINITY, None, None, f);
}

/* ------------------------------------------------------------------ */
/* NMR curves state                                                    */
/* ------------------------------------------------------------------ */

/// `NMRSlot`: per-channel trellis state for one solve.
#[derive(Clone)]
pub struct NmrSlot {
    /// encoder channel index (`cur_ch`); the SCE is passed separately.
    pub cur_ch: i32,
    pub si: usize,
    pub nbnd: usize,
    pub is8: bool,
    pub bidx: [i32; 128],
    pub bw: [usize; 128],
    pub bg: [usize; 128],
    pub bst: [usize; 128],
    pub blo: [i32; 128],
    pub bnc: [usize; 128],
    pub chosen: [usize; 128],
    pub act: [usize; 128],
    pub nact: usize,
    pub minsf: [i32; 128],
    pub maxvals: [f32; 128],
    pub thr: [f32; 128],
    pub thr_real: [f32; 128],
    pub tnsg: [f32; 128],
    pub pener: [f32; 128],
    pub pspread: [f32; 128],
    pub is_pns: [u8; 128],
    pub hftx: [u8; 128],
}

impl Default for NmrSlot {
    fn default() -> Self {
        Self {
            cur_ch: 0,
            si: 0,
            nbnd: 0,
            is8: false,
            bidx: [0; 128],
            bw: [0; 128],
            bg: [0; 128],
            bst: [0; 128],
            blo: [0; 128],
            bnc: [0; 128],
            chosen: [0; 128],
            act: [0; 128],
            nact: 0,
            minsf: [0; 128],
            maxvals: [0.0; 128],
            thr: [0.0; 128],
            thr_real: [0.0; 128],
            tnsg: [1.0; 128],
            pener: [0.0; 128],
            pspread: [0.0; 128],
            is_pns: [0; 128],
            hftx: [0; 128],
        }
    }
}

/// `AACNMRCurves`: per-frame candidate curves and rate-control carry-over.
pub struct AacNmrCurves {
    pub nd: Box<[[[f32; NMR_NCAND]; 128]; 2]>,
    pub nb: Box<[[[i32; NMR_NCAND]; 128]; 2]>,
    pub slot: [NmrSlot; 2],
    pub pair: bool,
    pub rc_gl: bool,
    pub rc_fill_seeded: bool,
    pub pending: bool,
    pub zero_prev: [[u8; 128]; 16],
    pub zero_nw: [i32; 16],
    pub thr_prev: [[f32; 64]; 16],
    pub thr_prev_ok: [u8; 16],
    pub pns_prev: [[u8; 128]; 16],
    pub pns_run_on: [[u8; 128]; 16],
    pub pns_run_off: [[u8; 128]; 16],
    pub smode: [[u8; 128]; 16],
    pub smode_band: [[u8; 128]; 8],
    pub tns8_prev: [u8; 16],
    pub sinit: [u8; 16],
    pub smode_nw: [i32; 8],
    pub sema_es: [[f32; 128]; 16],
    pub sema_em: [[f32; 128]; 16],
    pub sema_img: [[f32; 128]; 16],
    pub lam: [f32; 16],
    pub counted: [i32; 16],
    pub side_ema: f32,
    pub side_inited: bool,
    pub rc_frame_num: i64,
    pub lam_rc: f32,
    pub rc_fill: i32,
    pub rc_satrun: i32,
    pub rc_sat_frame: i32,
    pub frames_since_short: i32,
    pub prev_was_short: bool,
    pub win_frame_num: i64,
    pub run_burst: f32,
    pub lam_slew: f32,
    pub lam_slew_ch: [f32; 16],
    pub vbr_infl: [f32; 16],
    pub nd_ema: f32,
    pub press: f32,
    pub lam_short_ema: f32,
    pub lam_long_ema: f32,
    pub lam_floor: f32,
    pub abr_t: f32,
    pub abr_glide: f32,
    pub abr_ema: f32,
    pub abr_acc: f32,
    pub abr_hold: i32,
    pub abr_booted: i32,
    pub abr_boots: i32,
    pub abr_alloc_ema: f32,
    pub abr_longs: i32,
    pub abr_frame_num: i64,
}

impl Default for AacNmrCurves {
    fn default() -> Self {
        Self {
            nd: Box::new([[[0.0; NMR_NCAND]; 128]; 2]),
            nb: Box::new([[[0; NMR_NCAND]; 128]; 2]),
            slot: [NmrSlot::default(), NmrSlot::default()],
            pair: false,
            rc_gl: false,
            rc_fill_seeded: false,
            pending: false,
            zero_prev: [[0; 128]; 16],
            zero_nw: [0; 16],
            thr_prev: [[0.0; 64]; 16],
            thr_prev_ok: [0; 16],
            pns_prev: [[0; 128]; 16],
            pns_run_on: [[0; 128]; 16],
            pns_run_off: [[0; 128]; 16],
            smode: [[0; 128]; 16],
            smode_band: [[0; 128]; 8],
            tns8_prev: [0; 16],
            sinit: [0; 16],
            smode_nw: [0; 8],
            sema_es: [[0.0; 128]; 16],
            sema_em: [[0.0; 128]; 16],
            sema_img: [[0.0; 128]; 16],
            lam: [0.0; 16],
            counted: [0; 16],
            side_ema: 0.0,
            side_inited: false,
            rc_frame_num: 0,
            lam_rc: 0.0,
            rc_fill: 0,
            rc_satrun: 0,
            rc_sat_frame: 0,
            frames_since_short: 0,
            prev_was_short: false,
            win_frame_num: 0,
            run_burst: 1.0,
            lam_slew: 0.0,
            lam_slew_ch: [0.0; 16],
            vbr_infl: [0.0; 16],
            nd_ema: 0.0,
            press: 0.0,
            lam_short_ema: 0.0,
            lam_long_ema: 0.0,
            lam_floor: 0.0,
            abr_t: 0.0,
            abr_glide: 0.0,
            abr_ema: 0.0,
            abr_acc: 0.0,
            abr_hold: 0,
            abr_booted: 0,
            abr_boots: 0,
            abr_alloc_ema: 0.0,
            abr_longs: 0,
            abr_frame_num: 0,
        }
    }
}

/// `nmr_solve()`: Viterbi over the coding sequence with bisected lambda.
#[allow(clippy::too_many_arguments)]
fn nmr_solve(
    nd: &[[f32; NMR_NCAND]],
    nb: &[[i32; NMR_NCAND]],
    blo: &[i32],
    bnc: &[usize],
    step: i32,
    act: &[usize],
    nact: usize,
    destbits: i32,
    chosen: &mut [usize],
    mut lo_l: f32,
    mut hi_l: f32,
    iters: i32,
) -> f32 {
    let mut dp = [0f32; NMR_NCAND];
    let mut dpp = [0f32; NMR_NCAND];
    let mut node = [0f32; NMR_NCAND];
    let mut lamsf = [0f32; 2 * SCALE_MAX_DIFF as usize + 1];
    let mut bp = [[0u8; NMR_NCAND]; 128];
    let mut lam = 1.0f32;

    if nact == 0 {
        return lam;
    }

    for it in 0..iters {
        lam = (lo_l * hi_l).sqrt();
        for i in 0..=2 * SCALE_MAX_DIFF as usize {
            lamsf[i] = lam * tab::SCALEFACTOR_BITS[i] as f32;
        }

        let b0 = act[0];
        for o in 0..bnc[b0] {
            dp[o] = nd[b0][o] + lam * nb[b0][o] as f32;
        }

        for k in 1..nact {
            let b = act[k];
            let pb = act[k - 1];
            dpp[..NMR_NCAND].copy_from_slice(&dp);
            for o in 0..bnc[b] {
                node[o] = nd[b][o] + lam * nb[b][o] as f32;
            }
            nmr_trellis_step(
                &mut dp,
                &mut bp[k],
                &dpp,
                &node,
                &lamsf,
                bnc[b],
                bnc[pb],
                blo[b] - blo[pb],
                step,
                SCALE_MAX_DIFF,
            );
        }

        // backtrack
        let mut beo = 0usize;
        let b = act[nact - 1];
        let mut bec = f32::MAX;
        for o in 0..bnc[b] {
            if dp[o] < bec {
                bec = dp[o];
                beo = o;
            }
        }
        chosen[b] = beo;
        let mut k = nact - 1;
        while k > 0 {
            chosen[act[k - 1]] = bp[k][chosen[act[k]]] as usize;
            k -= 1;
        }

        // calc cost
        let mut total = 0i32;
        for k in 0..nact {
            total += nb[act[k]][chosen[act[k]]];
        }
        for k in 1..nact {
            total += nmr_sfbits(
                (blo[act[k]] + chosen[act[k]] as i32 * step)
                    - (blo[act[k - 1]] + chosen[act[k - 1]] as i32 * step),
            );
        }

        if it == iters - 1 {
            break;
        }

        // check if we went over budget, go coarser if we did
        if total > destbits {
            lo_l = lam;
        } else {
            hi_l = lam;
        }
    }
    lam
}

/// `nmr_band_curve()`: build one coded band's cost curve.
#[allow(clippy::too_many_arguments)]
fn nmr_band_curve(
    ctx: &mut CoderCtx,
    sce: &Sce,
    w: usize,
    g: usize,
    start: usize,
    lo: i32,
    step: i32,
    maxn: usize,
    invthr: f32,
    maxval: f32,
    si: usize,
    row: usize,
) -> usize {
    let QuantCtx { scoefs, qcoefs, cache, cache_gen } = &mut ctx.quant;
    let mut ndl = [0f32; NMR_NCAND];
    let mut nbl = [0i32; NMR_NCAND];
    let mut ncand = 0usize;
    let mut o = 0usize;
    static CURVE_CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let curve_call = CURVE_CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    while o < maxn && lo + o as i32 * step <= SCALE_MAX_POS {
        let sf = lo + o as i32 * step;
        let mut btot = 0i32;
        let cb = find_min_book(maxval, sf);
        let mut dist = 0.0f32;
        if cb == 0 {
            break;
        }
        for w2 in 0..sce.ics.group_len[w] as usize {
            let mut bb = 0i32;
            dist += quantize_band_cost_cached_parts(
                qcoefs,
                cache,
                cache_gen,
                w + w2,
                g,
                &sce.coeffs[start + w2 * 128..],
                &scoefs[start + w2 * 128..],
                sce.ics.swb_sizes[g] as usize,
                sf,
                cb,
                1.0,
                f32::INFINITY,
                Some(&mut bb),
                None,
                0,
            );
            btot += bb;
        }
        ndl[ncand] = (dist - btot as f32) * invthr;
        nbl[ncand] = btot;
        atrace!(
            "CURVE {} {} {} {} {} {} {} {} {} {} {}\n",
            curve_call, ctx.cfg.frame_num, o, sf, cb, btot, w * 16 + g,
            hexfloat(dist), hexfloat(invthr), hexfloat(maxval),
            hexfloat(dist - btot as f32)
        );
        ncand += 1;
        o += 1;
    }
    ctx.nmr.nd[si][row][..ncand].copy_from_slice(&ndl[..ncand]);
    ctx.nmr.nb[si][row][..ncand].copy_from_slice(&nbl[..ncand]);
    ncand
}

/// `nmr_bail_channel()`.
fn nmr_bail_channel(sce: &mut Sce) {
    for i in 0..128 {
        if sce.band_type[i] == INTENSITY_BT || sce.band_type[i] == INTENSITY_BT2 {
            continue;
        }
        sce.zeroes[i] = 1;
        sce.band_type[i] = 0;
    }
}

/// `nmr_setup_channel()`: per-channel setup into slot `t`.
fn nmr_setup_channel(ctx: &mut CoderCtx, sce: &mut Sce, si: usize) -> usize {
    let cstep = if NMR_COARSE > 0 { NMR_COARSE } else { NMR_STEP };
    let mut allz = false;
    let mut nbnd = 0usize;
    let cur_ch = ctx.cur_channel & 15;
    let mut cutoff;

    if ctx.nmr.zero_nw[cur_ch as usize] != sce.ics.num_windows {
        ctx.nmr.zero_prev[cur_ch as usize] = [1u8; 128];
        ctx.nmr.zero_nw[cur_ch as usize] = sce.ics.num_windows;
    }

    // slot fields: reset
    {
        let t = &mut ctx.nmr.slot[si];
        t.cur_ch = ctx.cur_channel;
        t.si = si;
        t.is8 = sce.ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE;
        t.nbnd = 0;
        t.nact = 0;
    }
    let is8 = ctx.nmr.slot[si].is8;

    // band cutoff index for this frame's window size
    cutoff = ctx.bandwidth * 2 * (1024 / sce.ics.num_windows) / ctx.cfg.sample_rate;

    // Short-block shaping: temporal premask + per-window threshold flatten.
    if sce.ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE {
        let (pm_p1, pm_p2, pm_p3) = (0.1f32, 2.0f32, 4.0f32);
        for g in 0..sce.ics.num_swb as usize {
            let mut t1 = f32::MAX;
            let mut t2 = f32::MAX;
            for w in 0..sce.ics.num_windows as usize {
                let b = &mut ctx.psy.ch[ctx.cur_channel as usize].psy_bands[w * 16 + g];
                let th = b.threshold;
                let c = ffmin(th, ffmin(t1 * pm_p2, t2 * pm_p3));
                b.threshold = ffmax(c, th * pm_p1);
                t2 = t1;
                t1 = th;
            }
        }
        for w in 0..sce.ics.num_windows as usize {
            let mut sum = 0.0f32;
            let mut esum = 0.0f32;
            let mut n = 0i32;
            for g in 0..sce.ics.num_swb as usize {
                let b = &ctx.psy.ch[ctx.cur_channel as usize].psy_bands[w * 16 + g];
                if b.energy > b.threshold && b.threshold > 0.0 {
                    sum += b.threshold;
                    esum += b.energy;
                    n += 1;
                }
            }
            if n > 0 {
                let mean = ffmin(
                    sum / n as f32,
                    (esum / n as f32) * ((-12.0f32 * std::f64::consts::LN_10 as f32) / 10.0f32).exp(),
                );
                for g in 0..sce.ics.num_swb as usize {
                    let b = &mut ctx.psy.ch[ctx.cur_channel as usize].psy_bands[w * 16 + g];
                    if b.energy > b.threshold && b.threshold > 0.0 {
                        b.threshold = ffmin(mean, b.threshold * 1e9);
                    }
                }
            }
        }
    }

    // Allocation law
    let mut a_ae = 0.50f32;
    let mut a_at = 0.18f32;
    if sce.ics.num_windows == 8 {
        a_ae += (0.35f32 - a_ae) * ctx.nmr.press;
        a_at += (0.3f32 - a_at) * ctx.nmr.press;
    }
    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        let gl = sce.ics.group_len[w] as usize;
        let mut start = 0usize;
        for g in 0..sce.ics.num_swb as usize {
            let mut uplim = 0.0f32;
            let mut ener = 0.0f32;
            let mut spread = 2.0f32;
            let mut nz = false;
            if sce.band_type[w * 16 + g] == INTENSITY_BT || sce.band_type[w * 16 + g] == INTENSITY_BT2 {
                // pre-decided intensity band (right channel): keep its signalling
                for w2 in 0..gl {
                    sce.zeroes[(w + w2) * 16 + g] = 0;
                }
                start += sce.ics.swb_sizes[g] as usize;
                continue;
            }
            let mut zthr_mul = if ctx.nmr.zero_prev[cur_ch as usize][w * 16 + g] != 0 {
                1.0
            } else {
                NMR_ZERO_STICKY
            };
            if (ctx.cur_channel & 1) != 0
                && ctx.nmr.pair
                && ctx.nmr.smode_band[(ctx.cur_channel >> 1) as usize & 7][w * 16 + g] == 1
            {
                let mb = ctx.psy.ch[ctx.cur_channel as usize - 1].psy_bands[w * 16 + g];
                let mut eside = 0.0f32;
                for w2 in 0..gl {
                    let bb = &ctx.psy.ch[ctx.cur_channel as usize].psy_bands[(w + w2) * 16 + g];
                    eside += bb.energy;
                }
                let ratio = eside / ffmax(mb.energy * gl as f32, 1e-9);
                zthr_mul *= 0.25 + 0.75 * av_clipf(ratio / 0.3, 0.0, 1.0);
            }
            // HF precision taper
            let hftdb;
            {
                let bfreq = start as f32
                    * (ctx.cfg.sample_rate as f32 * if sce.ics.num_windows == 8 { 4.0 } else { 0.5 })
                    / 1024.0;
                let k = ffmax(0.0, bfreq - NMR_HF_TAPER_KNEE) / 1000.0;
                hftdb = NMR_HF_TAPER * k * k;
            }
            ctx.nmr.slot[si].hftx[w * 16 + g] = 0;
            for w2 in 0..gl {
                let band = &ctx.psy.ch[ctx.cur_channel as usize].psy_bands[(w + w2) * 16 + g];
                ener += band.energy;
                spread = ffmin(spread, band.spread);
                if start >= cutoff as usize
                    || band.energy <= band.threshold * zthr_mul
                    || band.threshold == 0.0
                {
                    sce.zeroes[(w + w2) * 16 + g] = 1;
                    continue;
                }
                uplim += band.threshold;
                nz = true;
            }
            if nz && gl > 1 {
                for w2 in 0..gl {
                    let band = &ctx.psy.ch[ctx.cur_channel as usize].psy_bands[(w + w2) * 16 + g];
                    if sce.zeroes[(w + w2) * 16 + g] != 0
                        && start < cutoff as usize
                        && band.threshold > 0.0
                        && band.energy > band.threshold * zthr_mul * NMR_GROUP_KEEP
                    {
                        sce.zeroes[(w + w2) * 16 + g] = 0;
                        uplim += band.threshold;
                    }
                }
            }
            ctx.nmr.zero_prev[cur_ch as usize][w * 16 + g] = (!nz) as u8;
            sce.zeroes[w * 16 + g] = (!nz) as u8;
            ctx.nmr.slot[si].thr_real[w * 16 + g] = uplim;
            if nz && ener > 0.0 && uplim > 0.0 {
                uplim = (a_ae * ener.ln() + a_at * uplim.ln()).exp();
                if hftdb != 0.0 {
                    uplim *= 10.0f32.powf(hftdb * 0.1);
                    if hftdb > 2.0 {
                        ctx.nmr.slot[si].hftx[w * 16 + g] = 1;
                    }
                }
            }
            ctx.nmr.slot[si].thr[w * 16 + g] = uplim;
            ctx.nmr.slot[si].pener[w * 16 + g] = ener;
            ctx.nmr.slot[si].pspread[w * 16 + g] = spread;
            allz |= nz;
            start += sce.ics.swb_sizes[g] as usize;
        }
        w += gl;
    }
    if !allz {
        return 0;
    }

    // transition premask
    if sce.ics.num_windows == 1 {
        let ci = cur_ch as usize;
        if sce.ics.window_sequence[0] == LONG_START_SEQUENCE && ctx.nmr.thr_prev_ok[ci] != 0 {
            for g in 0..sce.ics.num_swb.min(64) as usize {
                if ctx.nmr.slot[si].thr[g] > 0.0 && ctx.nmr.thr_prev[ci][g] > 0.0 {
                    ctx.nmr.slot[si].thr[g] =
                        ffmin(ctx.nmr.slot[si].thr[g], ctx.nmr.thr_prev[ci][g] * NMR_TRANS_PM);
                }
            }
        }
        for g in 0..sce.ics.num_swb.min(64) as usize {
            ctx.nmr.thr_prev[ci][g] = ctx.nmr.slot[si].thr[g];
        }
        ctx.nmr.thr_prev_ok[ci] = 1;
    } else {
        ctx.nmr.thr_prev_ok[cur_ch as usize] = 0;
    }

    abs_pow34_v(ctx.quant.scoefs, &sce.coeffs, 1024);
    ctx.quant.quantize_band_cost_cache_init();
    if crate::aacenc::trace::enabled_coder() {
        for q in 0..1024 {
            crate::aacenc::trace::line_coder(&format!(
                "SC {} {} {}\n",
                ctx.cur_channel,
                q,
                crate::aacenc::trace::hexfloat(ctx.quant.scoefs[q])
            ));
        }
    }

    // TNS synthesis gain per band
    for i in 0..128 {
        ctx.nmr.slot[si].tnsg[i] = 1.0;
    }
    if sce.ics.num_windows == 8 && sce.tns.present != 0 {
        let mmm2 = std::cmp::min(
            sce.ics.tns_max_bands,
            if sce.ics.max_sfb != 0 { sce.ics.max_sfb as i32 } else { sce.ics.num_swb },
        );
        for w in 0..8usize {
            let mut bottom2 = sce.ics.num_swb;
            for filt in 0..sce.tns.n_filt[w] as usize {
                let top2 = bottom2;
                bottom2 = std::cmp::max(0, top2 - sce.tns.length[w][filt]);
                if sce.tns.order[w][filt] == 0 {
                    continue;
                }
                for g in std::cmp::min(bottom2, mmm2) as usize..std::cmp::min(top2, mmm2) as usize {
                    let s0 = sce.ics.swb_offset[g] as usize + w * 128;
                    let s1 = sce.ics.swb_offset[g + 1] as usize + w * 128;
                    let mut eres = 0.0f32;
                    let psy = &ctx.psy.ch[ctx.cur_channel as usize].psy_bands[w * 16 + g];
                    for k in s0..s1 {
                        eres += sce.coeffs[k] * sce.coeffs[k];
                    }
                    ctx.nmr.slot[si].tnsg[w * 16 + g] = av_clipf(psy.energy / ffmax(eres, 1e-12), 1.0, 64.0);
                }
            }
        }
    }

    // finest codeable scalefactor and max value per band
    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        let gl = sce.ics.group_len[w] as usize;
        let mut start = w * 128;
        for g in 0..sce.ics.num_swb as usize {
            let maxval = find_max_val(gl, sce.ics.swb_sizes[g] as usize, &ctx.quant.scoefs[start..]);
            ctx.nmr.slot[si].maxvals[w * 16 + g] = maxval;
            ctx.nmr.slot[si].minsf[w * 16 + g] = if maxval > 0.0 { coef2minsf(maxval) as i32 } else { 0 };
            start += sce.ics.swb_sizes[g] as usize;
        }
        w += gl;
    }

    // PASS 1: coarse candidate curves per coded band
    {
        let mut w = 0usize;
        while w < sce.ics.num_windows as usize {
            let gl = sce.ics.group_len[w] as usize;
            let mut start = w * 128;
            for g in 0..sce.ics.num_swb as usize {
                if sce.zeroes[w * 16 + g] == 0
                    && ctx.nmr.slot[si].maxvals[w * 16 + g] > 0.0
                    && nbnd < 128
                {
                    let lo = av_clip(ctx.nmr.slot[si].minsf[w * 16 + g], 0, SCALE_MAX_POS);
                    let invthr = 1.0 / ffmax(ctx.nmr.slot[si].thr[w * 16 + g], 1e-9);
                    let ncand = nmr_band_curve(
                        ctx,
                        sce,
                        w,
                        g,
                        start,
                        lo,
                        cstep,
                        NMR_NCAND,
                        invthr,
                        ctx.nmr.slot[si].maxvals[w * 16 + g],
                        si,
                        nbnd,
                    );
                    if ctx.nmr.slot[si].tnsg[w * 16 + g] > 1.0 {
                        for o in 0..ncand {
                            ctx.nmr.nd[si][nbnd][o] *= ctx.nmr.slot[si].tnsg[w * 16 + g];
                        }
                    }
                    if ncand == 0 {
                        for w2 in 0..gl {
                            sce.zeroes[(w + w2) * 16 + g] = 1;
                        }
                    } else {
                        let t = &mut ctx.nmr.slot[si];
                        t.bidx[nbnd] = (w * 16 + g) as i32;
                        t.bw[nbnd] = w;
                        t.bg[nbnd] = g;
                        t.bst[nbnd] = start;
                        t.blo[nbnd] = lo;
                        t.bnc[nbnd] = ncand;
                        nbnd += 1;
                    }
                }
                start += sce.ics.swb_sizes[g] as usize;
            }
            w += gl;
        }
    }
    {
        let t = &mut ctx.nmr.slot[si];
        t.nbnd = nbnd;
        for b in 0..nbnd {
            t.act[b] = b;
            t.is_pns[b] = 0;
        }
        t.nact = nbnd;
    }
    nbnd
}
/// `nmr_slot_bits()`: total bits of a slot's chosen[] on grid `step`.
fn nmr_slot_bits(nmr: &AacNmrCurves, k: usize, step: i32) -> i32 {
    let t = &nmr.slot[k];
    let nb = &nmr.nb[t.si];
    let mut tot = 0i32;
    for b_ in 0..t.nact {
        let b = t.act[b_];
        tot += nb[b][t.chosen[b]];
    }
    for b_ in 1..t.nact {
        let a = t.act[b_];
        let p = t.act[b_ - 1];
        tot += nmr_sfbits(
            (t.blo[a] + t.chosen[a] as i32 * step) - (t.blo[p] + t.chosen[p] as i32 * step),
        );
    }
    tot
}

impl CoderCtx<'_> {
    fn eval_slot(&mut self, k: usize, step: i32, lam: f32) {
        let t_si = self.nmr.slot[k].si;
        let nact = self.nmr.slot[k].nact;
        if nact == 0 {
            return;
        }
        let AacNmrCurves { nd, nb, slot, .. } = &mut *self.nmr;
        let t = &mut slot[k];
        nmr_solve(
            &nd[t_si], &nb[t_si], &t.blo, &t.bnc, step, &t.act, nact, 0, &mut t.chosen, lam, lam,
            1,
        );
    }
}

/// `nmr_eval_slots()`: run every slot's trellis at one fixed lambda.
fn nmr_eval_slots(ctx: &mut CoderCtx, sl: &[usize], step: i32, lam: f32) -> i32 {
    let mut total = 0i32;
    for &k in sl {
        if ctx.nmr.slot[k].nact == 0 {
            continue;
        }
        ctx.eval_slot(k, step, lam);
        total += nmr_slot_bits(ctx.nmr, k, step);
    }
    total
}

/// `nmr_solve_slots()`: bisect one shared lambda across the slots.
fn nmr_solve_slots(
    ctx: &mut CoderCtx,
    sl: &[usize],
    step: i32,
    destbits: i32,
    mut lo_l: f32,
    mut hi_l: f32,
    iters: i32,
) -> f32 {
    let mut lam = 1.0f32;
    for it in 0..iters {
        lam = (lo_l * hi_l).sqrt();
        let total = nmr_eval_slots(ctx, sl, step, lam);
        if it == iters - 1 {
            break;
        }
        if total > destbits {
            lo_l = lam;
        } else {
            hi_l = lam;
        }
    }
    lam
}

/// `nmr_nd_stat()`: mean log2 achieved dist/real-mask over active bands.
fn nmr_nd_stat(nmr: &AacNmrCurves, sl: &[usize]) -> f32 {
    let mut ndsum = 0.0f32;
    let mut n = 0i32;
    for &k in sl {
        let t = &nmr.slot[k];
        let ndk = &nmr.nd[t.si];
        for b_ in 0..t.nact {
            let b = t.act[b_];
            let bi = t.bidx[b] as usize;
            if t.thr_real[bi] > 0.0 && t.thr[bi] > 0.0 {
                ndsum += ffmax(
                    (ffmax(ndk[b][t.chosen[b]] * t.thr[bi] / t.thr_real[bi], 1e-6)).log2(),
                    -4.0,
                );
                n += 1;
            }
        }
    }
    if n != 0 { ndsum / n as f32 } else { f32::NAN }
}

/// `nmr_solve_slots_nd()`: bisect one shared lambda against the nd statistic.
fn nmr_solve_slots_nd(
    ctx: &mut CoderCtx,
    sl: &[usize],
    step: i32,
    target: f32,
    mut lo_l: f32,
    mut hi_l: f32,
    iters: i32,
) -> f32 {
    let mut lam = 1.0f32;
    for it in 0..iters {
        lam = (lo_l * hi_l).sqrt();
        nmr_eval_slots(ctx, sl, step, lam);
        let st = nmr_nd_stat(ctx.nmr, sl);
        if st.is_nan() || it == iters - 1 {
            break;
        }
        if st > target {
            hi_l = lam;
        } else {
            lo_l = lam;
        }
    }
    lam
}

/// `nmr_commit_channel()`: write a solved slot back into its channel.
fn nmr_commit_channel(ctx: &mut CoderCtx, sce: &mut Sce, k: usize) {
    let t_si = ctx.nmr.slot[k].si;
    let nbnd = ctx.nmr.slot[k].nbnd;

    for b in 0..nbnd {
        let bi = ctx.nmr.slot[k].bidx[b] as usize;
        if ctx.nmr.slot[k].is_pns[b] != 0 {
            sce.band_type[bi] = NOISE_BT;
            sce.zeroes[bi] = 0;
            let spread = ctx.nmr.slot[k].pspread[bi];
            sce.pns_ener[bi] = ctx.nmr.slot[k].pener[bi] * ffmin(1.0, spread * spread);
        } else {
            sce.sf_idx[bi] = av_clip(
                ctx.nmr.slot[k].blo[b] + ctx.nmr.slot[k].chosen[b] as i32 * NMR_STEP,
                0,
                SCALE_MAX_POS,
            );
        }
    }

    // record the bits this solve accounted for
    ctx.nmr.counted[ctx.nmr.slot[k].cur_ch as usize] = nmr_slot_bits(ctx.nmr, k, NMR_STEP);

    // SCALE_MAX_DIFF condition
    {
        let mut nextband = [0u8; 128];
        ff_init_nextband_map(sce, &mut nextband);
        let mut prev = -1i32;
        let mut w = 0usize;
        while w < sce.ics.num_windows as usize {
            for g in 0..sce.ics.num_swb as usize {
                let bt = sce.band_type[w * 16 + g];
                if bt == NOISE_BT || bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                    continue;
                }
                if sce.zeroes[w * 16 + g] != 0 {
                    sce.band_type[w * 16 + g] = 0;
                    continue;
                }
                if prev != -1 {
                    sce.sf_idx[w * 16 + g] =
                        av_clip(sce.sf_idx[w * 16 + g], prev - SCALE_MAX_DIFF, prev + SCALE_MAX_DIFF);
                }
                let maxv = ctx.nmr.slot[k].maxvals[w * 16 + g];
                sce.band_type[w * 16 + g] = find_min_book(maxv, sce.sf_idx[w * 16 + g]);
                if sce.band_type[w * 16 + g] == 0 {
                    if !ff_sfdelta_can_remove_band(sce, &nextband, prev, w * 16 + g) {
                        sce.band_type[w * 16 + g] = 1;
                    } else {
                        for w2 in 0..sce.ics.group_len[w] as usize {
                            sce.zeroes[(w + w2) * 16 + g] = 1;
                        }
                        sce.band_type[w * 16 + g] = 0;
                        continue;
                    }
                }
                if prev == -1 {
                    sce.sf_idx[0] = sce.sf_idx[w * 16 + g]; // global gain
                }
                prev = sce.sf_idx[w * 16 + g];
            }
            w += sce.ics.group_len[w] as usize;
        }

        if prev != -1 {
            let mut last = sce.sf_idx[0];
            let mut w = 0usize;
            while w < sce.ics.num_windows as usize {
                for g in 0..sce.ics.num_swb as usize {
                    let bt = sce.band_type[w * 16 + g];
                    if sce.zeroes[w * 16 + g] == 0 && bt != NOISE_BT && bt < RESERVED_BT {
                        last = sce.sf_idx[w * 16 + g];
                    } else if bt < RESERVED_BT && (w * 16 + g) > 0 {
                        sce.sf_idx[w * 16 + g] = last;
                    }
                }
                w += sce.ics.group_len[w] as usize;
            }
        }
    }
    let _ = nbnd;
}
#[inline]
fn slew_get(nmr: &AacNmrCurves, ch: Option<usize>) -> f32 {
    match ch {
        Some(i) => nmr.lam_slew_ch[i],
        None => nmr.lam_slew,
    }
}

#[inline]
fn slew_set_both(nmr: &mut AacNmrCurves, ch: Option<usize>, v: f32) {
    // C: `*vslew_st = s->nmr->lam_slew = lam;` writes both when vslew_st is a
    // per-channel entry.
    match ch {
        Some(i) => {
            nmr.lam_slew_ch[i] = v;
            nmr.lam_slew = v;
        }
        None => nmr.lam_slew = v,
    }
}

#[inline]
fn slew_set_one(nmr: &mut AacNmrCurves, ch: Option<usize>, v: f32) {
    match ch {
        Some(i) => nmr.lam_slew_ch[i] = v,
        None => nmr.lam_slew = v,
    }
}

/// `nmr_solve_group()`: solve one element group (solo channel or pooled CPE),
/// then PNS and commit.
#[allow(clippy::too_many_arguments)]
fn nmr_solve_group(
    ctx: &mut CoderCtx,
    lambda: f32,
    sl: &[usize],
    sces: &mut [&mut Sce],
    chans: i32,
    rc_eligible: bool,
    rc_global: bool,
    rc_rate_frame: i32,
    rc_bmax: i32,
) {
    let cfg = *ctx.cfg;
    let options = *ctx.options;
    let channels = ctx.channels;
    let cstep = if NMR_COARSE > 0 { NMR_COARSE } else { NMR_STEP };
    let bch: i32 = if cfg.flags_qscale { 2 } else { cfg.channels };
    let mut destbits = (cfg.bit_rate as f64 * 1024.0 / cfg.sample_rate as f64 / bch as f64
        * (lambda / 120.0) as f64
        * chans as f64) as i32;
    let mut is8_any = false;
    let mut lam: f32;
    let mut rc_off = 1.0f32;
    let mut lam_dem = 0.0f32;
    let lam_ref: f32 = if cfg.flags_qscale && cfg.global_quality > 0 {
        cfg.global_quality as f32
    } else {
        120.0
    };

    for &k in sl {
        is8_any |= ctx.nmr.slot[k].is8;
    }

    // decoupled solo solves keep per-channel slew state
    let slew_ch: Option<usize> = if sl.len() == 1 && channels > 1 {
        let i = (ctx.nmr.slot[sl[0]].cur_ch & 15) as usize;
        if ctx.nmr.lam_slew_ch[i] <= 0.0 {
            ctx.nmr.lam_slew_ch[i] = ctx.nmr.lam_slew;
        }
        Some(i)
    } else {
        None
    };

    if ctx.psy.bitres.alloc >= 0 {
        destbits = (ctx.psy.bitres.alloc as f32
            * (lambda / if cfg.global_quality != 0 { cfg.global_quality as f32 } else { 120.0 })
            * chans as f32) as i32;
    }
    if rc_global && ctx.psy.bitres.alloc >= 0 {
        // CBR target: nominal + repayment, bounded +-30%/frame
        let rr = cfg.bit_rate as f64 * 1024.0 / cfg.sample_rate as f64;
        destbits = ((rr + av_clipd(ctx.nmr.rc_fill as f64 / 2.0, -0.3 * rr, 0.3 * rr))
            * chans as f64
            / channels as f64) as i32;
    } else if rc_eligible && ctx.psy.bitres.alloc >= 0 {
        // pre-bootstrap CBR frames: target nominal
        destbits =
            (cfg.bit_rate as f64 * 1024.0 / cfg.sample_rate as f64 * chans as f64 / channels as f64) as i32;
    }
    destbits = std::cmp::min(destbits, 5800 * chans);
    if ctx.nmr.side_inited {
        destbits = av_clip(
            destbits - (ctx.nmr.side_ema * chans as f32 / channels as f32) as i32,
            64,
            5800 * chans,
        );
    }

    // Held transient burst
    if ctx.nmr.run_burst > 1.0 {
        let extra = (destbits as f32 * (ctx.nmr.run_burst - 1.0)) as i32;
        let avail = std::cmp::max(
            0,
            ((ctx.nmr.rc_fill + rc_bmax / 2) as i64 * chans as i64 / channels as i64) as i32,
        );
        destbits = av_clip(destbits + std::cmp::min(extra, avail), 64, 6800 * chans);
    }

    let mut vbr = cfg.flags_qscale;
    let mut abr = !vbr && options.rc == 1 && cfg.bit_rate > 0;
    let mut vbr_subst = true;
    let mut vbr_t = 0.0f32;
    if abr {
        vbr_t = ctx.nmr.abr_t;
        vbr = true;
    } else if vbr {
        vbr_t = ffmax(
            NMR_VBR_ANCHOR
                - 1.2
                    * (if cfg.global_quality > 0 {
                        cfg.global_quality as f32 / 118.0
                    } else {
                        1.0
                    })
                    .log2(),
            NMR_VBR_TMIN,
        );
    }

    if vbr && is8_any {
        let lam0 = if slew_get(ctx.nmr, slew_ch) > 0.0 {
            ffmin(slew_get(ctx.nmr, slew_ch), 1e4)
        } else {
            0.0
        };
        let infl_idx = (ctx.nmr.slot[sl[0]].cur_ch & 15) as usize;
        if lam0 > 0.0 {
            nmr_eval_slots(ctx, sl, cstep, lam0);
            let st0 = nmr_nd_stat(ctx.nmr, sl);
            let mut ehf = 0.0f32;
            let mut etot = 0.0f32;
            for &k in sl {
                for b_ in 0..ctx.nmr.slot[k].nact {
                    let b = ctx.nmr.slot[k].act[b_];
                    let bi = ctx.nmr.slot[k].bidx[b] as usize;
                    let en = ctx.nmr.slot[k].pener[bi];
                    let bin = ctx.nmr.slot[k].bst[b] as i32 - ctx.nmr.slot[k].bw[b] as i32 * 128;
                    etot += en;
                    if bin as f32 * (cfg.sample_rate as f32 * 4.0) / 1024.0 > 6000.0 {
                        ehf += en;
                    }
                }
            }
            let hfw = if etot > 0.0 {
                av_clipf(ehf / (etot * NMR_INFL_HF), 0.0, 1.0)
            } else {
                1.0
            };
            ctx.nmr.vbr_infl[infl_idx] = if st0.is_nan() {
                0.0
            } else {
                av_clipf(st0 - vbr_t, 0.0, 4.0) * hfw
            };
        }
        if lam0 > 0.0 {
            lam = nmr_solve_slots_nd(
                ctx,
                sl,
                cstep,
                vbr_t + ctx.nmr.vbr_infl[infl_idx],
                lam0 / 32.0,
                ffmin(lam0 * 32.0, 1e4),
                NMR_CWARM + 2,
            );
        } else {
            lam = nmr_solve_slots_nd(ctx, sl, cstep, vbr_t, 1e-9, 1e4, NMR_ITERS);
        }
        if lam0 > 0.0 {
            let kup = if ctx.nmr.prev_was_short { NMR_SLEW_RUN } else { NMR_SLEW };
            if lam > lam0 * kup || lam < lam0 / 4.0 {
                lam = av_clipf(lam, lam0 / 4.0, lam0 * kup);
                nmr_eval_slots(ctx, sl, cstep, lam);
            }
        }
        vbr_subst = false;
    } else if vbr {
        let mut lam0 = ctx.nmr.lam[ctx.nmr.slot[sl[0]].cur_ch as usize];
        lam = 1.0;
        if lam0 > 0.0 {
            lam0 = ffmin(lam0, 1e4);
            lam = nmr_solve_slots_nd(ctx, sl, cstep, vbr_t, lam0 / 32.0, ffmin(lam0 * 32.0, 1e4), NMR_CWARM + 2);
            if lam < lam0 / 16.0 || lam > lam0 * 16.0 {
                lam0 = 0.0;
            }
        }
        if lam0 <= 0.0 {
            lam = nmr_solve_slots_nd(ctx, sl, cstep, vbr_t, 1e-9, 1e4, NMR_ITERS);
        }
    } else if rc_global {
        let r = (cfg.bit_rate as f64 * 1024.0 / cfg.sample_rate as f64) as f32;
        rc_off = (-NMR_RC_K_CBR * ctx.nmr.rc_fill as f32 / r).exp2();
        let cen = ctx.nmr.lam_rc * rc_off;
        let mut lo = cen / NMR_RC_CORR;
        if is8_any && ctx.nmr.run_burst > 1.0 {
            lo /= ctx.nmr.run_burst;
        }
        lam = nmr_solve_slots(ctx, sl, cstep, destbits, lo, cen * NMR_RC_CORR, NMR_RC_CITERS);

        let mut tot: i32 = sl.iter().map(|&k| nmr_slot_bits(ctx.nmr, k, cstep)).sum();
        let hardcap = av_clip((5800.0 * ffmin(1.0, lambda / 120.0)) as i32, 256, 5800) * chans;
        let rc_cap = std::cmp::min(
            hardcap,
            (ctx.nmr.rc_fill + rc_rate_frame + rc_bmax) * chans / channels,
        );
        if tot > rc_cap {
            lam = nmr_solve_slots(ctx, sl, cstep, rc_cap, lam, lam * NMR_RC_CAPK, NMR_CITERS);
            tot = sl.iter().map(|&k| nmr_slot_bits(ctx.nmr, k, cstep)).sum();
            if tot > rc_cap && ctx.nmr.rc_fill <= -(rc_bmax * 9 / 10) {
                let ek = NMR_RC_CAPK * (1 + std::cmp::min(ctx.nmr.rc_satrun, 8)) as f32;
                lam = nmr_solve_slots(ctx, sl, cstep, rc_cap, lam, lam * ek, NMR_CITERS);
                ctx.nmr.rc_sat_frame = 1;
                tot = sl.iter().map(|&k| nmr_slot_bits(ctx.nmr, k, cstep)).sum();
            }
            if tot > hardcap {
                lam = nmr_solve_slots(ctx, sl, cstep, hardcap, lam, 1e4, NMR_CITERS);
            }
        }
    } else {
        let mut lam0 = ctx.nmr.lam[ctx.nmr.slot[sl[0]].cur_ch as usize];
        lam = 1.0;
        if NMR_COARSE > 0 && lam0 > 0.0 {
            lam = nmr_solve_slots(ctx, sl, cstep, destbits, lam0 / 32.0, lam0 * 32.0, NMR_CWARM);
            if lam < lam0 / 16.0 || lam > lam0 * 16.0 {
                lam0 = 0.0;
            }
        }
        if lam0 <= 0.0 {
            lam = nmr_solve_slots(
                ctx,
                sl,
                cstep,
                destbits,
                1e-9,
                1e4,
                if NMR_COARSE > 0 { NMR_CITERS } else { NMR_ITERS },
            );
        }
    }

    // PASS 2: refine each band at full granularity around the coarse pick
    if NMR_COARSE > 0 {
        let win = NMR_COARSE - av_clip(options.nmr_speed, 0, 4);
        for (kk, &k) in sl.iter().enumerate() {
            let nact = ctx.nmr.slot[k].nact;
            if nact == 0 {
                continue;
            }
            abs_pow34_v(ctx.quant.scoefs, &sces[kk].coeffs, 1024);
            ctx.quant.quantize_band_cost_cache_init();
            for b in 0..ctx.nmr.slot[k].nbnd {
                let bi = ctx.nmr.slot[k].bidx[b] as usize;
                let center = ctx.nmr.slot[k].blo[b] + ctx.nmr.slot[k].chosen[b] as i32 * cstep;
                let flo = av_clip(
                    center - win,
                    av_clip(ctx.nmr.slot[k].minsf[bi], 0, SCALE_MAX_POS),
                    SCALE_MAX_POS,
                );
                let maxn = std::cmp::min(NMR_NCAND as i32, 2 * win / NMR_STEP + 1) as usize;
                let invthr = 1.0 / ffmax(ctx.nmr.slot[k].thr[bi], 1e-9);
                let maxval = ctx.nmr.slot[k].maxvals[bi];
                let ncand = nmr_band_curve(ctx, sces[kk], ctx.nmr.slot[k].bw[b], ctx.nmr.slot[k].bg[b], ctx.nmr.slot[k].bst[b], flo, NMR_STEP, maxn, invthr, maxval, ctx.nmr.slot[k].si, b);
                if ctx.nmr.slot[k].tnsg[bi] > 1.0 {
                    for o in 0..ncand {
                        ctx.nmr.nd[ctx.nmr.slot[k].si][b][o] *= ctx.nmr.slot[k].tnsg[bi];
                    }
                }
                ctx.nmr.slot[k].blo[b] = flo;
                ctx.nmr.slot[k].bnc[b] = std::cmp::max(1, ncand);
            }
        }
        // fine pass: narrow corridor around the coarse solve
        if vbr && !vbr_subst {
            let infl2 = if is8_any {
                ctx.nmr.vbr_infl[(ctx.nmr.slot[sl[0]].cur_ch & 15) as usize]
            } else {
                0.0
            };
            lam = nmr_solve_slots_nd(ctx, sl, NMR_STEP, vbr_t + infl2, lam / 32.0, ffmin(lam * 32.0, 1e4), NMR_IFINE);
        } else if vbr {
            lam = nmr_solve_slots_nd(ctx, sl, NMR_STEP, vbr_t, lam / 32.0, ffmin(lam * 32.0, 1e4), NMR_IFINE);
        } else if rc_global {
            lam = nmr_solve_slots(ctx, sl, NMR_STEP, destbits, lam / 2.0, lam * 2.0, NMR_RC_FITERS);
        } else {
            lam = nmr_solve_slots(ctx, sl, NMR_STEP, destbits, lam / 16.0, lam * 16.0, NMR_IFINE);
        }
    }

    lam_dem = lam;

    if vbr {
        let mut subst = false;
        let st_fin = nmr_nd_stat(ctx.nmr, sl);
        let mut nact_sum = 0i32;
        for &k in sl {
            nact_sum += ctx.nmr.slot[k].nact as i32;
        }
        subst = vbr_subst
            && nact_sum >= 8
            && !st_fin.is_nan()
            && st_fin > vbr_t - 0.5
            && st_fin < vbr_t + 0.5;
        if subst {
            let sv = slew_get(ctx.nmr, slew_ch);
            if sv > 0.0 {
                if lam > sv * NMR_SLEW || lam < sv / NMR_SLEW {
                    lam = av_clipf(lam, sv / NMR_SLEW, sv * NMR_SLEW);
                    nmr_eval_slots(ctx, sl, NMR_STEP, lam);
                }
            }
            slew_set_both(ctx.nmr, slew_ch, lam);
        } else if is8_any {
            let sv = slew_get(ctx.nmr, slew_ch);
            if sv > 0.0 {
                let kup = if ctx.nmr.prev_was_short { NMR_SLEW_RUN } else { NMR_SLEW };
                let lam0 = ffmin(sv, 1e4);
                if lam > lam0 * kup || lam < lam0 / 4.0 {
                    lam = av_clipf(lam, lam0 / 4.0, lam0 * kup);
                    nmr_eval_slots(ctx, sl, NMR_STEP, lam);
                }
            }
        }
        vbr_subst = subst;
    }
    if vbr {
        // legality only: a frame may never exceed the bit reservoir bound
        let mut hardcap = av_clip((5800.0 * ffmin(1.0, lambda / lam_ref)) as i32, 256, 5800) * chans;
        let mut tot: i32 = 0;
        if ctx.nmr.side_inited {
            hardcap = std::cmp::max(hardcap - (ffmax(ctx.nmr.side_ema, 0.0) * chans as f32 / channels as f32) as i32, 256);
        }
        for &k in sl {
            tot += nmr_slot_bits(ctx.nmr, k, NMR_STEP);
        }
        if abr && ctx.nmr.abr_ema < rc_rate_frame as f32 {
            let mut dshape = 1.0f32;
            let fill;
            if ctx.psy.bitres.alloc > 0 {
                let a = &mut ctx.nmr.abr_alloc_ema;
                if *a <= 0.0 {
                    *a = ctx.psy.bitres.alloc as f32;
                } else {
                    *a += 0.01 * (ctx.psy.bitres.alloc as f32 - *a);
                }
                dshape = av_clipf(ctx.psy.bitres.alloc as f32 / *a, 0.6, 1.7);
            }
            fill = (((rc_rate_frame + (rc_rate_frame - ctx.nmr.abr_ema as i32)) as f32) * dshape) as i32
                * chans
                / channels;
            let fill = std::cmp::min(
                std::cmp::min(fill, 3 * rc_rate_frame * chans / channels / 2),
                hardcap,
            );
            if tot < fill {
                let mut flo = lam / 64.0;
                let sv = slew_get(ctx.nmr, slew_ch);
                if sv > 0.0 {
                    flo = ffmin(ffmax(flo, sv / NMR_SLEW), lam);
                }
                lam = nmr_solve_slots(ctx, sl, NMR_STEP, fill, flo, lam, NMR_RC_ITERS);
                if !is8_any {
                    slew_set_both(ctx.nmr, slew_ch, lam);
                }
                tot = 0;
                for &k in sl {
                    tot += nmr_slot_bits(ctx.nmr, k, NMR_STEP);
                }
            }
        }
        if tot > hardcap {
            lam = nmr_solve_slots(ctx, sl, NMR_STEP, hardcap, lam, 1e4, NMR_RC_ITERS);
            tot = 0;
            for &k in sl {
                tot += nmr_slot_bits(ctx.nmr, k, NMR_STEP);
            }
            while tot > hardcap {
                let mut dropped = false;
                for (kk, &k) in sl.iter().enumerate() {
                    if ctx.nmr.slot[k].nact <= 1 {
                        continue;
                    }
                    let mut hi = 1usize;
                    for b_ in 2..ctx.nmr.slot[k].nact {
                        if ctx.nmr.slot[k].bg[ctx.nmr.slot[k].act[b_]]
                            >= ctx.nmr.slot[k].bg[ctx.nmr.slot[k].act[hi]]
                        {
                            hi = b_;
                        }
                    }
                    let b = ctx.nmr.slot[k].act[hi];
                    let w0 = ctx.nmr.slot[k].bw[b];
                    let g = ctx.nmr.slot[k].bg[b];
                    for w2 in 0..sces[kk].ics.group_len[w0] as usize {
                        sces[kk].zeroes[(w0 + w2) * 16 + g] = 1;
                    }
                    let nact = ctx.nmr.slot[k].nact;
                    ctx.nmr.slot[k].act.copy_within(hi + 1..nact, hi);
                    ctx.nmr.slot[k].nact -= 1;
                    dropped = true;
                }
                if !dropped {
                    break;
                }
                tot = nmr_eval_slots(ctx, sl, NMR_STEP, lam);
            }
        }
    }

    if rc_global {
        // reservoir cap on the fine grid, then the quality slew limiter
        let hardcap = av_clip((5800.0 * ffmin(1.0, lambda / 120.0)) as i32, 256, 5800) * chans;
        let mut tot: i32 = 0;
        for &k in sl {
            tot += nmr_slot_bits(ctx.nmr, k, NMR_STEP);
        }
        let rc_cap = std::cmp::min(
            hardcap,
            (ctx.nmr.rc_fill + rc_rate_frame + rc_bmax) * chans / channels,
        );
        if tot > rc_cap {
            lam = nmr_solve_slots(ctx, sl, NMR_STEP, rc_cap, lam, 1e4, NMR_RC_ITERS);
        }
        {
            // bucket-full spend floor
            let headroom = rc_bmax - av_clip(ctx.nmr.rc_fill, -rc_bmax, rc_bmax);
            let fbits = (rc_rate_frame - headroom) * chans / channels;
            if tot < fbits {
                lam = nmr_solve_slots(ctx, sl, NMR_STEP, fbits, lam / 64.0, lam, NMR_RC_ITERS);
                tot = 0;
                for &k in sl {
                    tot += nmr_slot_bits(ctx.nmr, k, NMR_STEP);
                }
            }
        }
        let sv = ctx.nmr.lam_slew;
        if sv > 0.0 {
            let kup = if is8_any && ctx.nmr.prev_was_short { NMR_SLEW_RUN } else { NMR_SLEW };
            let kdn = if is8_any && ctx.nmr.run_burst > 1.0 {
                NMR_SLEW * ctx.nmr.run_burst
            } else if is8_any && ctx.nmr.prev_was_short {
                NMR_SLEW_RUN
            } else {
                NMR_SLEW
            };
            if lam > sv * kup || lam < sv / kdn {
                lam = av_clipf(lam, sv / kdn, sv * kup);
                tot = nmr_eval_slots(ctx, sl, NMR_STEP, lam);
                if tot > rc_cap {
                    lam = nmr_solve_slots(ctx, sl, NMR_STEP, rc_cap, lam, 1e4, NMR_RC_ITERS);
                }
            }
        }
        ctx.nmr.lam_slew = lam;
    } else if rc_eligible && !vbr {
        // corridor not yet bootstrapped
        let headroom = rc_bmax - av_clip(ctx.nmr.rc_fill, -rc_bmax, rc_bmax);
        let fbits = (rc_rate_frame - headroom) * chans / channels;
        let mut tot: i32 = 0;
        for &k in sl {
            tot += nmr_slot_bits(ctx.nmr, k, NMR_STEP);
        }
        if tot < fbits {
            lam = nmr_solve_slots(ctx, sl, NMR_STEP, fbits, lam / 64.0, lam, NMR_RC_ITERS);
        }
    }

    if !vbr || vbr_subst {
        for &k in sl {
            ctx.nmr.lam[ctx.nmr.slot[k].cur_ch as usize] = lam;
        }
    }
    {
        // nd: mean achieved dist/real-mask
        let mut ndsum = 0.0f32;
        let mut ndn = 0i32;
        for &k in sl {
            let si = ctx.nmr.slot[k].si;
            for b_ in 0..ctx.nmr.slot[k].nact {
                let b = ctx.nmr.slot[k].act[b_];
                let bi = ctx.nmr.slot[k].bidx[b] as usize;
                if ctx.nmr.slot[k].thr_real[bi] > 0.0
                    && ctx.nmr.slot[k].thr[bi] > 0.0
                    && ctx.nmr.slot[k].hftx[bi] == 0
                {
                    ndsum += ctx.nmr.nd[si][b][ctx.nmr.slot[k].chosen[b]] * ctx.nmr.slot[k].thr[bi]
                        / ctx.nmr.slot[k].thr_real[bi];
                    ndn += 1;
                }
            }
        }
        if ndn >= 8 && !is8_any {
            let nd = ndsum / ndn as f32;
            ctx.nmr.nd_ema = if ctx.nmr.nd_ema > 0.0 {
                0.95 * ctx.nmr.nd_ema + 0.05 * nd
            } else {
                nd
            };
        }
    }
    {
        // track short vs long operating lambda
        let is8 = is8_any;
        let ema = if is8 { &mut ctx.nmr.lam_short_ema } else { &mut ctx.nmr.lam_long_ema };
        *ema = if *ema > 0.0 { 0.9 * *ema + 0.1 * lam } else { lam };
        // careful: lam_floor update reads lam_short/long? no: separate
        let lf = ctx.nmr.lam_floor;
        ctx.nmr.lam_floor = if lf > 0.0 { ffmin(lf * 1.02, lam) } else { lam };
    }
    {
        // shared rate-pressure ramp
        let scale = 1.0 + av_clipf(ctx.nmr.nd_ema / 50.0, 0.0, 8.0);
        let mut ramp = if ctx.nmr.lam_long_ema > 0.0 {
            av_clipf((ctx.nmr.lam_long_ema - 120.0 * scale) / (350.0 * scale - 120.0 * scale), 0.0, 1.0)
        } else {
            0.0
        };
        if ctx.nmr.nd_ema > 0.0 {
            ramp *= av_clipf((ctx.nmr.lam_long_ema * ctx.nmr.nd_ema - 60.0) / (120.0 - 60.0), 0.0, 1.0);
        }
        ctx.nmr.press = ramp;
    }
    if rc_global {
        let lr = ctx.nmr.lam_rc;
        let c = lr * (lam_dem / rc_off / lr).powf(NMR_RC_TRACK);
        ctx.nmr.lam_rc = av_clipf(c, 1e-6, 1e4);
    } else if rc_eligible {
        let mut nbnd_max = 0usize;
        for &k in sl {
            nbnd_max = std::cmp::max(nbnd_max, ctx.nmr.slot[k].nbnd);
        }
        if nbnd_max >= 8 {
            ctx.nmr.lam_rc = av_clipf(lam, 1e-4, 1e4);
            ctx.nmr.lam_slew = ctx.nmr.lam_rc;
        }
    }

    {
        // PNS, per channel at the group's operating lambda
        let pns_lam = NMR_PNS_LAM;
        let mut pns_total = 0i32;
        for (kk, &k) in sl.iter().enumerate() {
            let nbnd = ctx.nmr.slot[k].nbnd;
            let mut pns_count = 0i32;
            for b in 1..nbnd {
                let bi = ctx.nmr.slot[k].bidx[b] as usize;
                let spread = ctx.nmr.slot[k].pspread[bi];
                if sces[kk].can_pns[bi] == 0 || sces[kk].zeroes[bi] != 0 {
                    continue;
                }
                let ch_idx = (ctx.nmr.slot[k].cur_ch & 15) as usize;
                let was = ctx.nmr.pns_prev[ch_idx][bi] != 0;
                let bias = if was { NMR_PNS_STAY } else { NMR_PNS_ENTER };
                let mut want = false;
                let mut force_exit = false;

                if ctx.nmr.slot[k].pener[bi] > NMR_PNS_MAX_ET * ctx.nmr.slot[k].thr_real[bi] {
                    force_exit = true; // loud-band guard
                } else if lam > NMR_PNS_HOLE_LAM
                    && (ctx.nmr.nd[ctx.nmr.slot[k].si][b][ctx.nmr.slot[k].chosen[b]]
                        * ctx.nmr.slot[k].thr[bi]
                        / ffmax(ctx.nmr.slot[k].pener[bi], 1e-9))
                        > NMR_PNS_HOLE_FRAC * if was { 0.7 } else { 1.0 }
                    && spread > NMR_PNS_HOLE_SPREAD
                {
                    want = true;
                } else if lam > pns_lam {
                    if ctx.nmr.nd[ctx.nmr.slot[k].si][b][ctx.nmr.slot[k].chosen[b]]
                        * ctx.nmr.slot[k].thr[bi]
                        > NMR_PNS_NDGATE * ctx.nmr.slot[k].thr_real[bi] * if was { 0.5 } else { 1.0 }
                    {
                        let nmr_pns = ffmax(0.0, ctx.nmr.slot[k].pener[bi] * (1.0 - spread * spread))
                            / ffmax(ctx.nmr.slot[k].thr[bi], 1e-9);
                        let cost_keep = ctx.nmr.nd[ctx.nmr.slot[k].si][b][ctx.nmr.slot[k].chosen[b]]
                            + lam * ctx.nmr.nb[ctx.nmr.slot[k].si][b][ctx.nmr.slot[k].chosen[b]] as f32;
                        let cost_pns = nmr_pns + lam * NMR_PNS_BITS as f32;
                        want = cost_pns < cost_keep * bias;
                    }
                }
                {
                    // debounce
                    let ron = &mut ctx.nmr.pns_run_on[ch_idx][bi];
                    let roff = &mut ctx.nmr.pns_run_off[ch_idx][bi];
                    let near = ctx.nmr.slot[k].pener[bi] < 2.0 * ctx.nmr.slot[k].thr_real[bi];
                    if want {
                        if *ron < 255 { *ron += 1; }
                        *roff = 0;
                    } else {
                        if *roff < 255 { *roff += 1; }
                        *ron = 0;
                    }
                    if force_exit {
                        want = was && *roff < 2;
                    } else if !was {
                        want = *ron >= if near { 2u8 } else { NMR_PNS_ON };
                    } else if near {
                        want = true;
                    } else {
                        want = !(*roff >= NMR_PNS_OFF);
                    }
                }
                if want {
                    ctx.nmr.slot[k].is_pns[b] = 1;
                    pns_count += 1;
                }
            }
            if pns_count != 0 {
                // filter the active list
                let nact = ctx.nmr.slot[k].nact;
                let mut n = 0usize;
                for b_ in 0..nact {
                    let a = ctx.nmr.slot[k].act[b_];
                    if ctx.nmr.slot[k].is_pns[a] == 0 {
                        ctx.nmr.slot[k].act[n] = a;
                        n += 1;
                    }
                }
                ctx.nmr.slot[k].nact = n;
            }
            pns_total += pns_count;
        }
        if pns_total != 0 {
            if rc_global || vbr {
                nmr_eval_slots(ctx, sl, NMR_STEP, lam);
            } else {
                nmr_solve_slots(ctx, sl, NMR_STEP, destbits - pns_total * NMR_PNS_BITS, 1e-9, 1e4, NMR_ITERS);
            }
        }
    }

    for &k in sl {
        let ch_idx = (ctx.nmr.slot[k].cur_ch & 15) as usize;
        let mut now = [0u8; 128];
        for b in 0..ctx.nmr.slot[k].nbnd {
            if ctx.nmr.slot[k].is_pns[b] != 0 {
                now[ctx.nmr.slot[k].bidx[b] as usize] = 1;
            }
        }
        ctx.nmr.pns_prev[ch_idx] = now;
    }
    for (kk, &k) in sl.iter().enumerate() {
        nmr_commit_channel(ctx, sces[kk], k);
    }
}
impl AacEncoder {
    /// `search_for_quantizers_nmr()`: one element group's solve.
    pub(crate) fn search_for_quantizers_nmr(&mut self, cpi: usize, ch: usize, lambda: f32) {
        let cfg = self.cfg;
        let options = self.options;

        // Global-lambda RC eligibility.
        let rc_eligible = !cfg.flags_qscale && cfg.bit_rate > 0 && cfg.bit_rate_tolerance != 0 && options.rc == 0;
        let rc_rate_frame = (cfg.bit_rate as f64 * 1024.0 / cfg.sample_rate as f64) as i32;
        let rc_bmax = std::cmp::min(
            std::cmp::max(6144 * self.channels - rc_rate_frame, 256),
            NMR_CBR_BUF * self.channels,
        );

        let mut nmr = self.nmr.take().unwrap();
        nmr.counted[self.cur_channel as usize] = 0;

        if options.rc == 1
            && !cfg.flags_qscale
            && cfg.bit_rate > 0
            && cfg.frame_num != nmr.abr_frame_num
        {
            // ABR servo (only reachable when aac_rc=abr; rejected at init).
            if nmr.abr_frame_num == 0 && nmr.abr_ema <= 0.0 {
                nmr.abr_t = av_clipf(
                    NMR_VBR_ANCHOR
                        - 2.5
                            * (cfg.bit_rate as f32 / (81500.0 * self.channels as f32)).log2(),
                    NMR_ABR_TMIN,
                    NMR_ABR_TMAX,
                );
                nmr.abr_ema = rc_rate_frame as f32;
            } else if self.last_frame_pb_count > 0 {
                if nmr.abr_ema <= 0.0 {
                    nmr.abr_ema = rc_rate_frame as f32;
                }
                nmr.abr_ema += (if nmr.abr_booted != 0 { NMR_ABR_EMA } else { 0.02 })
                    * (self.last_frame_pb_count as f32 - nmr.abr_ema);
                nmr.abr_hold += 1;
                if nmr.abr_booted == 0 {
                    if self.cpe[cpi].ch[ch].ics.window_sequence[0] != EIGHT_SHORT_SEQUENCE {
                        nmr.abr_longs += 1;
                    }
                    if (nmr.abr_hold >= 86 && nmr.abr_longs >= nmr.abr_hold / 2) || nmr.abr_hold >= 400 {
                        nmr.abr_glide = NMR_ABR_BOOT_GAIN
                            * (nmr.abr_ema / rc_rate_frame as f32).log2()
                            / 0.24;
                        nmr.abr_booted = 1;
                        nmr.abr_boots += 1;
                        nmr.abr_hold = 0;
                    }
                } else if nmr.abr_boots < NMR_ABR_BOOTS
                    && nmr.abr_glide == 0.0
                    && nmr.abr_hold >= NMR_ABR_SETTLE
                    && (nmr.abr_ema / rc_rate_frame as f32).log2().abs() > NMR_ABR_TOL
                {
                    nmr.abr_booted = 0;
                    nmr.abr_ema = rc_rate_frame as f32;
                    nmr.abr_acc = 0.0;
                    nmr.abr_hold = 0;
                    nmr.abr_longs = 0;
                } else {
                    nmr.abr_acc = av_clipf(
                        nmr.abr_acc + NMR_ABR_K * (nmr.abr_ema / rc_rate_frame as f32).log2(),
                        -4.0 * NMR_ABR_STEP,
                        4.0 * NMR_ABR_STEP,
                    );
                    if nmr.abr_acc.abs() >= NMR_ABR_STEP
                        && nmr.abr_hold >= NMR_ABR_HOLD
                        && (nmr.frames_since_short >= 12 || nmr.abr_hold >= 3 * NMR_ABR_HOLD)
                    {
                        let ms = NMR_ABR_STEP
                            * if nmr.abr_acc.abs() > 3.0 * NMR_ABR_STEP { 2.0 } else { 1.0 };
                        let step = av_clipf(nmr.abr_acc, -ms, ms);
                        nmr.abr_glide += step;
                        nmr.abr_acc -= step;
                        nmr.abr_hold = 0;
                    }
                }
                if nmr.abr_glide != 0.0 {
                    let d = av_clipf(nmr.abr_glide, -0.012, 0.012);
                    nmr.abr_t = av_clipf(nmr.abr_t + d, NMR_ABR_TMIN, NMR_ABR_TMAX);
                    nmr.abr_glide -= d;
                    if nmr.abr_glide.abs() < 1e-4 {
                        nmr.abr_glide = 0.0;
                    }
                }
            }
            nmr.abr_frame_num = cfg.frame_num;
        }
        if rc_eligible && !nmr.rc_fill_seeded {
            nmr.rc_fill = rc_bmax;
            nmr.rc_fill_seeded = true;
        }
        if rc_eligible && cfg.frame_num != nmr.rc_frame_num {
            if nmr.rc_frame_num > 0 && nmr.lam_rc > 0.0 {
                nmr.rc_fill = av_clip(
                    nmr.rc_fill + rc_rate_frame - self.last_frame_pb_count,
                    -rc_bmax,
                    rc_bmax,
                );
            }
            nmr.rc_frame_num = cfg.frame_num;
            nmr.pending = false;
            nmr.rc_satrun = if nmr.rc_sat_frame != 0 { nmr.rc_satrun + 1 } else { 0 };
            nmr.rc_sat_frame = 0;
            nmr.rc_gl = rc_eligible && nmr.lam_rc > 0.0;
        }
        if cfg.frame_num != nmr.win_frame_num {
            let is_short = self.cpe[cpi].ch[ch].ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE;
            nmr.win_frame_num = cfg.frame_num;
            if is_short {
                if !nmr.prev_was_short {
                    if nmr.frames_since_short >= NMR_BURST_GAP {
                        nmr.run_burst = NMR_BURST_GAIN;
                    } else {
                        let mut imb = 0.0f32;
                        if nmr.lam_long_ema > 0.0 && nmr.lam_short_ema > 0.0 {
                            imb = av_clipf(nmr.lam_short_ema / nmr.lam_long_ema - 1.0, 0.0, 1.0);
                        }
                        nmr.run_burst = 1.0
                            + (NMR_SHORT_BOOST - 1.0) * imb * nmr.frames_since_short as f32 / NMR_BURST_GAP as f32;
                    }
                }
                nmr.frames_since_short = 0;
            } else {
                nmr.run_burst = if nmr.prev_was_short { nmr.run_burst.sqrt() } else { 1.0 };
                nmr.frames_since_short += 1;
            }
            nmr.prev_was_short = is_short;
        }
        let rc_global = rc_eligible && nmr.rc_gl;
        let defer = nmr.pair && rc_global;
        let si = if defer && nmr.pending { 1 } else { 0 };

        let mut coder = CoderCtx {
            cfg: &self.cfg,
            options: &self.options,
            channels: self.channels,
            bandwidth: self.bandwidth,
            psy: &mut self.psy,
            nmr: &mut nmr,
            quant: QuantCtx {
                scoefs: &mut self.scoefs,
                qcoefs: &mut self.qcoefs,
                cache: &mut self.quantize_band_cost_cache,
                cache_gen: &mut self.quantize_band_cost_cache_generation,
            },
            lambda,
            cur_channel: self.cur_channel,
        };

        let nbnd = nmr_setup_channel(&mut coder, &mut self.cpe[cpi].ch[ch], si);
        if nbnd == 0 {
            nmr_bail_channel(&mut self.cpe[cpi].ch[ch]);
            coder.nmr.slot[si].nbnd = 0;
            coder.nmr.slot[si].nact = 0;
        }

        if defer && !coder.nmr.pending {
            coder.nmr.pending = true;
            drop(coder);
            self.nmr = Some(nmr);
            return;
        }

        {
            let mut sl: Vec<usize> = Vec::new();
            let mut chans = 1i32;
            if defer {
                coder.nmr.pending = false;
                chans = 2;
                if coder.nmr.slot[0].nact != 0 {
                    sl.push(0);
                }
                if coder.nmr.slot[1].nact != 0 {
                    sl.push(1);
                }
            } else if coder.nmr.slot[0].nact != 0 {
                sl.push(0);
            }
            if sl.is_empty() {
                drop(coder);
                self.nmr = Some(nmr);
                return;
            }
            let mut sces: Vec<&mut Sce> = Vec::new();
            if defer {
                let (a, b) = self.cpe[cpi].ch.split_at_mut(1);
                if coder.nmr.slot[0].nact != 0 {
                    sces.push(&mut a[0]);
                }
                if coder.nmr.slot[1].nact != 0 {
                    sces.push(&mut b[0]);
                }
            } else {
                sces.push(&mut self.cpe[cpi].ch[ch]);
            }
            nmr_solve_group(
                &mut coder,
                lambda,
                &sl,
                &mut sces,
                chans,
                rc_eligible,
                rc_global,
                rc_rate_frame,
                rc_bmax,
            );
        }
        drop(coder);
        self.nmr = Some(nmr);
    }
}
/// `mark_pns()`: flag noise-like bands (`sce->can_pns`), NMR PNS input.
#[allow(clippy::too_many_arguments)]
pub fn mark_pns(
    psy: &mut FFPsyContext,
    sce: &mut Sce,
    lambda: f32,
    bandwidth: i32,
    sample_rate: i32,
    cur_channel: i32,
) {
    let wlen = 1024 / sce.ics.num_windows;
    let freq_mult = sample_rate as f32 * 0.5 / wlen as f32;
    let spread_threshold = ffmin(0.75, NOISE_SPREAD_THRESHOLD * ffmax(0.5, lambda / 100.0));
    let pns_transient_energy_r = ffmin(0.7, lambda / 140.0);
    let cutoff = bandwidth * 2 * wlen / sample_rate;

    sce.band_alt.copy_from_slice(&sce.band_type);
    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        for g in 0..sce.ics.num_swb as usize {
            let mut sfb_energy = 0.0f32;
            let mut threshold = 0.0f32;
            let mut spread = 2.0f32;
            let mut min_energy = -1.0f32;
            let mut max_energy = 0.0f32;
            let start = sce.ics.swb_offset[g] as i32;
            let freq = start as f32 * freq_mult;
            let freq_boost = ffmax(0.88 * freq / NOISE_LOW_LIMIT, 1.0);
            if freq < NOISE_LOW_LIMIT || start >= cutoff {
                sce.can_pns[w * 16 + g] = 0;
                continue;
            }
            for w2 in 0..sce.ics.group_len[w] as usize {
                let band = &psy.ch[cur_channel as usize].psy_bands[(w + w2) * 16 + g];
                sfb_energy += band.energy;
                spread = ffmin(spread, band.spread);
                threshold += band.threshold;
                if w2 == 0 {
                    min_energy = band.energy;
                    max_energy = band.energy;
                } else {
                    min_energy = ffmin(min_energy, band.energy);
                    max_energy = ffmax(max_energy, band.energy);
                }
            }

            sce.pns_ener[w * 16 + g] = sfb_energy;
            {
                // near-mask PNS class: deletion candidates go to noise
                let near = sfb_energy < 2.0 * threshold && sfb_energy > threshold * 0.25;
                sce.can_pns[w * 16 + g] = if near {
                    (spread >= spread_threshold && min_energy >= 0.2 * max_energy) as u8
                } else if sfb_energy < threshold * (1.5f32 / freq_boost).sqrt()
                    || spread < spread_threshold
                    || min_energy < pns_transient_energy_r * max_energy
                {
                    0
                } else {
                    1
                };
            }
        }
        w += sce.ics.group_len[w] as usize;
    }
}

/// `set_special_band_scalefactors()`: I/S and PNS sf indices with legality clamp.
pub fn set_special_band_scalefactors(sce: &mut Sce) {
    let mut prevscaler_n = -255i32;
    let mut prevscaler_i = 0i32;
    let mut bands = 0i32;

    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        for g in 0..sce.ics.num_swb as usize {
            if sce.zeroes[w * 16 + g] != 0 {
                continue;
            }
            let bt = sce.band_type[w * 16 + g];
            if bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                sce.sf_idx[w * 16 + g] = av_clip(
                    (sce.is_ener[w * 16 + g].log2() * 2.0).round() as i32,
                    -155,
                    100,
                );
                bands += 1;
            } else if bt == NOISE_BT {
                sce.sf_idx[w * 16 + g] = av_clip(
                    3 + (sce.pns_ener[w * 16 + g].log2() * 2.0).ceil() as i32,
                    -100,
                    155,
                );
                if prevscaler_n == -255 {
                    prevscaler_n = sce.sf_idx[w * 16 + g];
                }
                bands += 1;
            }
        }
        w += sce.ics.group_len[w] as usize;
    }

    if bands == 0 {
        return;
    }

    // Clip the scalefactor indices
    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        for g in 0..sce.ics.num_swb as usize {
            if sce.zeroes[w * 16 + g] != 0 {
                continue;
            }
            let bt = sce.band_type[w * 16 + g];
            if bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                prevscaler_i = av_clip(
                    sce.sf_idx[w * 16 + g],
                    prevscaler_i - SCALE_MAX_DIFF,
                    prevscaler_i + SCALE_MAX_DIFF,
                );
                sce.sf_idx[w * 16 + g] = prevscaler_i;
            } else if bt == NOISE_BT {
                prevscaler_n = av_clip(
                    sce.sf_idx[w * 16 + g],
                    prevscaler_n - SCALE_MAX_DIFF,
                    prevscaler_n + SCALE_MAX_DIFF,
                );
                sce.sf_idx[w * 16 + g] = prevscaler_n;
            }
        }
        w += sce.ics.group_len[w] as usize;
    }
}

/// `codebook_trellis_rate()` (aaccoder_trellis.h): section data trellis.
pub fn codebook_trellis_rate(
    ctx: &mut QuantCtx,
    pb: &mut PutBitContext,
    sce: &mut Sce,
    win: usize,
    group_len: usize,
    _lambda: f32,
) {
    #[derive(Clone, Copy, Default)]
    struct Path {
        prev_idx: i32,
        cost: f32,
        run: i32,
    }
    let mut path = [[Path::default(); CB_TOT_ALL]; 121];
    let max_sfb = sce.ics.max_sfb as usize;
    let run_bits = if sce.ics.num_windows == 1 { 5 } else { 3 };
    let run_esc = (1 << run_bits) - 1;
    let mut next_minbits = f32::INFINITY;
    let mut next_mincb = 0usize;

    abs_pow34_v(ctx.scoefs, &sce.coeffs, 1024);
    let mut start = win * 128;
    for cb in 0..CB_TOT_ALL {
        path[0][cb].cost = (run_bits + 4) as f32;
        path[0][cb].prev_idx = -1;
        path[0][cb].run = 0;
    }
    for swb in 0..max_sfb {
        let size = sce.ics.swb_sizes[swb] as usize;
        if sce.zeroes[win * 16 + swb] != 0 {
            let mut cost_stay_here = path[swb][0].cost;
            let cost_get_here = next_minbits + (run_bits + 4) as f32;
            let rv: &[u8] = if sce.ics.num_windows == 8 { &RUN_VALUE_BITS_SHORT } else { &RUN_VALUE_BITS_LONG };
            if rv[path[swb][0].run as usize] != rv[path[swb][0].run as usize + 1] {
                cost_stay_here += run_bits as f32;
            }
            if cost_get_here < cost_stay_here {
                path[swb + 1][0].prev_idx = next_mincb as i32;
                path[swb + 1][0].cost = cost_get_here;
                path[swb + 1][0].run = 1;
            } else {
                path[swb + 1][0].prev_idx = 0;
                path[swb + 1][0].cost = cost_stay_here;
                path[swb + 1][0].run = path[swb][0].run + 1;
            }
            next_minbits = path[swb + 1][0].cost;
            next_mincb = 0;
            for cb in 1..CB_TOT_ALL {
                path[swb + 1][cb].cost = 61450.0;
                path[swb + 1][cb].prev_idx = -1;
                path[swb + 1][cb].run = 0;
            }
        } else {
            let minbits = next_minbits;
            let mincb = next_mincb;
            let startcb = AAC_CB_IN_MAP[sce.band_type[win * 16 + swb] as usize] as usize;
            next_minbits = f32::INFINITY;
            next_mincb = 0;
            for cb in 0..startcb {
                path[swb + 1][cb].cost = 61450.0;
                path[swb + 1][cb].prev_idx = -1;
                path[swb + 1][cb].run = 0;
            }
            for cb in startcb..CB_TOT_ALL {
                let mut bits = 0.0f32;
                if cb >= 12 && sce.band_type[win * 16 + swb] != AAC_CB_OUT_MAP[cb] {
                    path[swb + 1][cb].cost = 61450.0;
                    path[swb + 1][cb].prev_idx = -1;
                    path[swb + 1][cb].run = 0;
                    continue;
                }
                for w in 0..group_len {
                    bits += quantize_band_cost_bits_parts(
                        ctx.qcoefs,
                        &sce.coeffs[start + w * 128..],
                        &ctx.scoefs[start + w * 128..],
                        size,
                        sce.sf_idx[win * 16 + swb],
                        AAC_CB_OUT_MAP[cb],
                        f32::INFINITY,
                    ) as f32;
                }
                let mut cost_stay_here = path[swb][cb].cost + bits;
                let cost_get_here = minbits + bits + (run_bits + 4) as f32;
                let rv: &[u8] = if sce.ics.num_windows == 8 { &RUN_VALUE_BITS_SHORT } else { &RUN_VALUE_BITS_LONG };
                if rv[path[swb][cb].run as usize] != rv[path[swb][cb].run as usize + 1] {
                    cost_stay_here += run_bits as f32;
                }
                if cost_get_here < cost_stay_here {
                    path[swb + 1][cb].prev_idx = mincb as i32;
                    path[swb + 1][cb].cost = cost_get_here;
                    path[swb + 1][cb].run = 1;
                } else {
                    path[swb + 1][cb].prev_idx = cb as i32;
                    path[swb + 1][cb].cost = cost_stay_here;
                    path[swb + 1][cb].run = path[swb][cb].run + 1;
                }
                if path[swb + 1][cb].cost < next_minbits {
                    next_minbits = path[swb + 1][cb].cost;
                    next_mincb = cb;
                }
            }
        }
        start += sce.ics.swb_sizes[swb] as usize;
    }

    // convert resulting path from backward-linked list
    let mut stackrun = [0i32; 120];
    let mut stackcb = [0i32; 120];
    let mut stack_len = 0usize;
    let mut idx = 0usize;
    for cb in 1..CB_TOT_ALL {
        if path[max_sfb][cb].cost < path[max_sfb][idx].cost {
            idx = cb;
        }
    }
    let mut ppos = max_sfb;
    while ppos > 0 {
        let cb = idx;
        stackrun[stack_len] = path[ppos][cb].run;
        stackcb[stack_len] = cb as i32;
        idx = path[ppos - path[ppos][cb].run as usize + 1][cb].prev_idx as usize;
        ppos -= path[ppos][cb].run as usize;
        stack_len += 1;
    }
    // perform actual band info encoding
    let mut start = 0usize;
    for i in (0..stack_len).rev() {
        let cb = AAC_CB_OUT_MAP[stackcb[i] as usize];
        pb.put_bits(4, cb as u64);
        let mut count = stackrun[i];
        for j in 0..count {
            sce.zeroes[win * 16 + start + j as usize] = (cb == 0) as u8;
        }
        for _ in 0..count {
            sce.band_type[win * 16 + start] = cb;
            start += 1;
        }
        while count >= run_esc {
            pb.put_bits(run_bits, run_esc as u64);
            count -= run_esc;
        }
        pb.put_bits(run_bits, count as u64);
    }
}
