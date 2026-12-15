//! AC-3 encoder â€” port of `libavcodec/ac3enc.c` + `ac3enc_template.c`
//! (floating-point path), with the encoder-side tables of `ac3tab.c` /
//! `ac3dsp.c` (`ff_ac3_bap_tab`, bandwidth/coupling tables, exponent
//! grouping, `ff_ac3_bit_alloc_calc_bap`, ...). Shared static tables are
//! reused read-only from [`crate::ac3_tables`].
//!
//! Pipeline (matching upstream `ff_ac3_encode_frame`):
//! MDCT (KBD window) â†’ coupling strategy/coordinates â†’ stereo
//! rematrixing â†’ floatâ†’24-bit fixed conversion â†’ rematrixing of fixed
//! coefficients â†’ exponent extraction/strategy/encoding â†’ masking +
//! bit-allocation search â†’ exponent grouping â†’ mantissa quantization â†’
//! frame header / audio blocks / CRC1+CRC2 bitstream packing.
//!
//! Supported: 48 kHz / 44.1 kHz / 32 kHz, mono, stereo, 3.0, 2/1, 3/1,
//! 2/2, 3/2 (+ LFE), the upstream AC-3 bit rates (32â€“640 kbps) and input
//! sample formats S16, S16P, FLT, FLTP. The bit rate comes from
//! `AVCodecParameters::bit_rate` (or [`Ac3Encoder::set_bit_rate`]); when
//! unset the upstream per-channel defaults are used (96k mono, 192k
//! stereo, 320k 3.0, 384k 3/1, 448k 3/2). Coupling, stereo rematrixing and
//! the bandwidth/coupling start bands follow the upstream
//! `ac3_bandwidth_tab` / `ac3_coupling_start_tab` selection, so e.g.
//! 48 kHz stereo at 192 kb/s uses coupling while 384 kb/s does not.
//! The 256-sample MDCT delay is kept (upstream `initial_padding = 256`)
//! and the final frames are zero padded like upstream, so
//! `ceil((samples + 256) / 1536)` frames are produced; packet PTS is
//! expressed in 1/sample_rate ticks of consumed input samples.
//!
//! Deliberate limits: plain AC-3 only (no E-AC-3), no dynamic-range /
//! compression words, no delta bit allocation, no audio-production or
//! extended-BSI metadata options (the metadata fields are written with
//! the upstream defaults), no block switching (always long MDCT, like
//! upstream), and the MDCT is the naive O(NÂ²) definition from
//! `tx_template.c` (`ff_tx_mdct_naive_fwd`) instead of the FFT-backed
//! path, so output is not byte-identical to upstream (coefficients can
//! differ in the last bits) but is a spec-valid bitstream.

use crate::ac3::{
    AC3_BLOCK_SIZE, AC3_CRITICAL_BANDS, AC3_MAX_BLOCKS, AC3_MAX_CHANNELS, AC3_MAX_COEFS,
    AC3_MAX_CPL_BANDS, CPL_CH,
};
use crate::ac3_tables::*;
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::*;
use std::collections::VecDeque;

/// Samples per AC-3 frame (6 blocks Ã— 256).
pub const AC3_FRAME_SIZE: usize = AC3_BLOCK_SIZE * AC3_MAX_BLOCKS;

const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// AC-3 syntax constants (ac3defs.h / ac3.h)
// ---------------------------------------------------------------------------

const AC3_CHMODE_MONO: i32 = 1;
const AC3_CHMODE_STEREO: i32 = 2;
const AC3_CHMODE_3F: i32 = 3;
const AC3_CHMODE_2F1R: i32 = 4;
const AC3_CHMODE_3F1R: i32 = 5;
const AC3_CHMODE_2F2R: i32 = 6;
const AC3_CHMODE_3F2R: i32 = 7;

const EXP_REUSE: u8 = 0;
const EXP_D15: u8 = 1;
const EXP_D25: u8 = 2;
const EXP_D45: u8 = 3;

/// `AC3ENC_OPT_*` option sentinels.
const AC3ENC_OPT_NONE: i32 = -1;
const AC3ENC_OPT_AUTO: i32 = -1;
const AC3ENC_OPT_NOT_INDICATED: i32 = 0;

/// `LEVEL_MINUS_3DB`, `LEVEL_MINUS_4POINT5DB`, `LEVEL_MINUS_6DB`.
const LEVEL_MINUS_3DB: f32 = core::f32::consts::FRAC_1_SQRT_2;
const LEVEL_MINUS_4POINT5DB: f32 = 0.594_603_56;
const LEVEL_MINUS_6DB: f32 = 0.5;

const CMIXLEV_OPTIONS: [f32; 3] = [LEVEL_MINUS_3DB, LEVEL_MINUS_4POINT5DB, LEVEL_MINUS_6DB];
const SURMIXLEV_OPTIONS: [f32; 3] = [LEVEL_MINUS_3DB, LEVEL_MINUS_6DB, 0.0];

/// `ff_ac3_bap_bits` (ac3dsp.c): bits per mantissa for each bap value.
const AC3_BAP_BITS: [u8; 16] = [0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// `frame_bits_inc[]` from count_frame_bits_fixed().
const FRAME_BITS_INC: [i32; 8] = [0, 0, 2, 2, 2, 4, 2, 4];

/// `exp_strategy_reuse_tab[num_blks_code][reuse_blocks]`.
const EXP_STRATEGY_REUSE_TAB: [[u8; 6]; 4] = [
    [EXP_D15, EXP_D15, EXP_D15, EXP_D15, EXP_D15, EXP_D15],
    [EXP_D15, EXP_D15, EXP_D15, EXP_D15, EXP_D15, EXP_D15],
    [EXP_D25, EXP_D25, EXP_D15, EXP_D15, EXP_D15, EXP_D15],
    [EXP_D45, EXP_D25, EXP_D25, EXP_D15, EXP_D15, EXP_D15],
];

/// `ac3_enc_channel_map[channel_mode][lfe][ch]` (SMPTE input â†’ AC-3 order).
const AC3_ENC_CHANNEL_MAP: [[[usize; 6]; 2]; 8] = [
    [[0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]],
    [[0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0]],
    [[0, 2, 1, 0, 0, 0], [0, 2, 1, 3, 0, 0]],
    [[0, 1, 2, 0, 0, 0], [0, 1, 3, 2, 0, 0]],
    [[0, 2, 1, 3, 0, 0], [0, 2, 1, 4, 3, 0]],
    [[0, 1, 2, 3, 0, 0], [0, 1, 3, 4, 2, 0]],
    [[0, 2, 1, 3, 4, 0], [0, 2, 1, 4, 5, 3]],
];

/// `ac3_bandwidth_tab[fbw_channels-1][sample rate code][bit rate code]`.
const AC3_BANDWIDTH_TAB: [[[u8; 19]; 3]; 5] = [
    [
        [0, 0, 0, 12, 16, 32, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
        [0, 0, 0, 16, 20, 36, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56],
        [0, 0, 0, 32, 40, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 20, 24, 32, 48, 48, 48, 48, 48, 48, 48, 48, 48],
        [0, 0, 0, 0, 0, 0, 4, 24, 28, 36, 56, 56, 56, 56, 56, 56, 56, 56, 56],
        [0, 0, 0, 0, 0, 0, 20, 44, 52, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 24, 32, 40, 48, 48, 48, 48, 48, 48],
        [0, 0, 0, 0, 0, 0, 0, 0, 4, 20, 28, 36, 44, 56, 56, 56, 56, 56, 56],
        [0, 0, 0, 0, 0, 0, 0, 0, 20, 40, 48, 60, 60, 60, 60, 60, 60, 60, 60],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 24, 32, 48, 48, 48, 48, 48, 48],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 28, 36, 56, 56, 56, 56, 56, 56],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 48, 60, 60, 60, 60, 60, 60, 60],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 20, 32, 40, 48, 48, 48, 48],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 24, 36, 44, 56, 56, 56, 56],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 28, 44, 60, 60, 60, 60, 60, 60],
    ],
];

/// `ac3_coupling_start_tab[channel_mode-2][sample rate code][bit rate code]`.
const AC3_COUPLING_START_TAB: [[[i8; 19]; 3]; 6] = [
    // 2/0
    [
        [0, 0, 0, 0, 0, 0, 0, 1, 1, 7, 8, 11, 12, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, 1, 3, 5, 7, 10, 12, 13, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, 1, 2, 2, 9, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    // 3/0
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 6, 9, 11, 12, 13, -1, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 6, 9, 11, 12, 13, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    // 2/1 - untested
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 6, 9, 11, 12, 13, -1, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 6, 9, 11, 12, 13, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    // 3/1
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 10, 11, 11, 12, 12, 14, -1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 10, 11, 11, 12, 12, 14, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    // 2/2 - untested
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 10, 11, 11, 12, 12, 14, -1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 10, 11, 11, 12, 12, 14, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    // 3/2
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 6, 8, 11, 12, 12, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 6, 8, 11, 12, 12, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
];

/// Channel-layout masks (libavutil channel_layout.h).
const AV_CH_FRONT_LEFT: u64 = 0x1;
const AV_CH_FRONT_RIGHT: u64 = 0x2;
const AV_CH_FRONT_CENTER: u64 = 0x4;
const AV_CH_LOW_FREQUENCY: u64 = 0x8;
const AV_CH_BACK_LEFT: u64 = 0x10;
const AV_CH_BACK_RIGHT: u64 = 0x20;
const AV_CH_SIDE_LEFT: u64 = 0x200;
const AV_CH_SIDE_RIGHT: u64 = 0x400;
const AV_CH_BACK_CENTER: u64 = 0x100;
const AV_CH_LAYOUT_MONO: u64 = AV_CH_FRONT_CENTER;
const AV_CH_LAYOUT_STEREO: u64 = AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT;
const AV_CH_LAYOUT_SURROUND: u64 = AV_CH_LAYOUT_STEREO | AV_CH_FRONT_CENTER;
const AV_CH_LAYOUT_2_1: u64 = AV_CH_LAYOUT_STEREO | AV_CH_BACK_CENTER;
const AV_CH_LAYOUT_QUAD: u64 = AV_CH_LAYOUT_STEREO | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
const AV_CH_LAYOUT_2_2: u64 = AV_CH_LAYOUT_STEREO | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
const AV_CH_LAYOUT_4POINT0: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_BACK_CENTER;
const AV_CH_LAYOUT_5POINT0: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
const AV_CH_LAYOUT_5POINT0_BACK: u64 =
    AV_CH_LAYOUT_SURROUND | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
const AV_CH_LAYOUT_5POINT1: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_LOW_FREQUENCY;

/// CRC-16 polynomial used by AC-3 (`x^16 + x^15 + x^2 + 1`).
const CRC16_POLY: u32 = (1 << 0) | (1 << 2) | (1 << 15) | (1 << 16);

// ---------------------------------------------------------------------------
// Bit-allocation parameters (ac3.h AC3BitAllocParameters)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct BitAllocParams {
    sr_code: i32,
    sr_shift: i32,
    slow_gain: i32,
    slow_decay: i32,
    fast_decay: i32,
    db_per_bit: i32,
    floor: i32,
    cpl_fast_leak: i32,
    cpl_slow_leak: i32,
}

// ---------------------------------------------------------------------------
// Small helpers ported from libavutil / ac3dsp
// ---------------------------------------------------------------------------

/// `av_clip_uintp2(a, p)` (libavutil/common.h, release/9.1):
/// out-of-range values saturate to 0..(2^p - 1) (negative -> 0).
fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) & ((1i32 << p) - 1)
    } else {
        a
    }
}

/// `av_log2(v)` for a positive value (floor of log2).
fn av_log2_u32(v: u32) -> u32 {
    v.ilog2()
}

fn mul_poly(mut a: u32, mut b: u32, poly: u32) -> u32 {
    let mut c = 0u32;
    while a != 0 {
        if a & 1 != 0 {
            c ^= b;
        }
        a >>= 1;
        b <<= 1;
        if b & (1 << 16) != 0 {
            b ^= poly;
        }
    }
    c
}

fn pow_poly(mut a: u32, mut n: u32, poly: u32) -> u32 {
    let mut r = 1u32;
    while n != 0 {
        if n & 1 != 0 {
            r = mul_poly(r, a, poly);
        }
        a = mul_poly(a, a, poly);
        n >>= 1;
    }
    r
}

/// `av_bswap16(x)` on a u32 (only the low 16 bits are meaningful).
fn av_bswap16(x: u32) -> u32 {
    ((x & 0xff) << 8) | ((x >> 8) & 0xff)
}

/// KBD window (half of the 512-tap window), `ff_kbd_window_init(w, 5.0, 256)`.
fn kbd_window() -> [f32; AC3_BLOCK_SIZE] {
    let n = AC3_BLOCK_SIZE;
    let alpha2 = 4.0 * (5.0 * core::f64::consts::PI / n as f64).powi(2);
    let mut temp = [0f64; AC3_BLOCK_SIZE / 2 + 1];
    let mut scale = 0.0f64;
    for i in 0..=n / 2 {
        let tmp = i as f64 * (n - i) as f64 * alpha2;
        temp[i] = av_bessel_i0(tmp.sqrt());
        scale += temp[i] * (1.0 + if i != 0 && i < n / 2 { 1.0 } else { 0.0 });
    }
    scale = 1.0 / (scale + 1.0);
    let mut win = [0f32; AC3_BLOCK_SIZE];
    let mut sum = 0.0f64;
    for i in 0..=n / 2 {
        sum += temp[i];
        win[i] = (sum * scale).sqrt() as f32;
    }
    for i in (n / 2 + 1)..n {
        sum += temp[n - i];
        win[i] = (sum * scale).sqrt() as f32;
    }
    win
}

/// Forward MDCT as defined by `ff_tx_mdct_naive_fwd` (tx_template.c):
/// `dst[k] = scale * Î£_j src[j]Â·cos(Ï€/(4N)(2j+1+N)(2k+1))`, `scale = -2/512`.
fn mdct(input: &[f32; AC3_BLOCK_SIZE * 2], cos_tab: &[f32]) -> [f32; AC3_BLOCK_SIZE] {
    let mut out = [0f32; AC3_BLOCK_SIZE];
    let scale = -2.0f64 / (AC3_BLOCK_SIZE * 2) as f64;
    for (k, o) in out.iter_mut().enumerate() {
        let mut acc = 0f64;
        for (j, &x) in input.iter().enumerate() {
            acc += x as f64 * cos_tab[j * AC3_BLOCK_SIZE + k] as f64;
        }
        *o = (acc * scale) as f32;
    }
    out
}

/// `vector_clipf` (libavutil/float_dsp): clamp every element to [min, max].
fn vector_clipf(dst: &mut [f32], min: f32, max: f32) {
    for v in dst.iter_mut() {
        *v = if *v < min {
            min
        } else if *v > max {
            max
        } else {
            *v
        };
    }
}

fn sum_square_butterfly_float(coef0: &[f32], coef1: &[f32], len: usize) -> [f32; 4] {
    let mut sum = [0f32; 4];
    for i in 0..len {
        let lt = coef0[i];
        let rt = coef1[i];
        let md = lt + rt;
        let sd = lt - rt;
        sum[0] += lt * lt;
        sum[1] += rt * rt;
        sum[2] += md * md;
        sum[3] += sd * sd;
    }
    sum
}

/// `ac3_extract_exponents_c`.
fn extract_exponents(exp: &mut [u8], coef: &[i32]) {
    for (e, &c) in exp.iter_mut().zip(coef.iter()) {
        let v = c.unsigned_abs();
        *e = if v != 0 {
            (23 - av_log2_u32(v)) as u8
        } else {
            24
        };
    }
}

/// `ac3_exponent_min_c`: per-coefficient minimum across a run of reuse blocks.
fn ac3_exponent_min(blocks: &mut [Ac3Block], blk0: usize, num_reuse_blocks: usize, ch: usize) {
    if num_reuse_blocks == 0 {
        return;
    }
    for i in 0..AC3_MAX_COEFS {
        let mut min_exp = blocks[blk0].exp[ch][i];
        for b in 1..=num_reuse_blocks {
            let next = blocks[blk0 + b].exp[ch][i];
            if next < min_exp {
                min_exp = next;
            }
        }
        blocks[blk0].exp[ch][i] = min_exp;
    }
}

fn calc_lowcomp1(a: i32, b0: i32, b1: i32, c: i32) -> i32 {
    if (b0 + 256) == b1 {
        c
    } else if b0 > b1 {
        (a - 64).max(0)
    } else {
        a
    }
}

fn calc_lowcomp(a: i32, b0: i32, b1: i32, bin: i32) -> i32 {
    if bin < 7 {
        calc_lowcomp1(a, b0, b1, 384)
    } else if bin < 20 {
        calc_lowcomp1(a, b0, b1, 320)
    } else {
        (a - 128).max(0)
    }
}

/// `ff_ac3_bit_alloc_calc_psd`.
fn bit_alloc_calc_psd(
    exp: &[u8; AC3_MAX_COEFS],
    start: i32,
    end: i32,
    psd: &mut [i16; AC3_MAX_COEFS],
    band_psd: &mut [i16; 64],
) {
    for bin in start..end {
        psd[bin as usize] = (3072 - ((exp[bin as usize] as i32) << 7)) as i16;
    }
    let mut bin = start;
    while bin < end.min(28) {
        band_psd[bin as usize] = psd[bin as usize];
        bin += 1;
    }
    if bin >= end {
        return;
    }
    let mut band = BIN_TO_BAND_TAB[bin as usize] as usize;
    loop {
        let mut v = psd[bin as usize] as i32;
        bin += 1;
        let band_end = (BAND_START_TAB[band + 1] as i32).min(end);
        while bin < band_end {
            let p = psd[bin as usize] as i32;
            let max = v.max(p);
            let adr = (max - ((v + p + 1) >> 1)).min(255) as usize;
            v = max + LOG_ADD_TAB[adr] as i32;
            bin += 1;
        }
        band_psd[band] = v as i16;
        band += 1;
        if !(end > BAND_START_TAB[band] as i32) {
            break;
        }
    }
}

/// `ff_ac3_bit_alloc_calc_mask` for the encoder (dba_mode always DBA_NONE).
fn bit_alloc_calc_mask(
    s: &BitAllocParams,
    band_psd: &[i16; 64],
    start: i32,
    end: i32,
    fast_gain: i32,
    is_lfe: bool,
    mask: &mut [i16; 64],
) -> Result<(), i32> {
    let mut excite = [0i32; AC3_CRITICAL_BANDS];
    if end <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let band_start = BIN_TO_BAND_TAB[start as usize] as i32;
    let band_end = BIN_TO_BAND_TAB[(end - 1) as usize] as i32 + 1;
    let (mut fastleak, mut slowleak, mut begin): (i32, i32, i32);
    if band_start == 0 {
        let mut lowcomp = 0i32;
        lowcomp = calc_lowcomp1(lowcomp, band_psd[0] as i32, band_psd[1] as i32, 384);
        excite[0] = band_psd[0] as i32 - fast_gain - lowcomp;
        lowcomp = calc_lowcomp1(lowcomp, band_psd[1] as i32, band_psd[2] as i32, 384);
        excite[1] = band_psd[1] as i32 - fast_gain - lowcomp;
        begin = 7;
        fastleak = 0;
        slowleak = 0;
        for band in 2..7i32 {
            let b = band as usize;
            if !(is_lfe && band == 6) {
                lowcomp = calc_lowcomp1(lowcomp, band_psd[b] as i32, band_psd[b + 1] as i32, 384);
            }
            fastleak = band_psd[b] as i32 - fast_gain;
            slowleak = band_psd[b] as i32 - s.slow_gain;
            excite[b] = fastleak - lowcomp;
            if !(is_lfe && band == 6) && band_psd[b] <= band_psd[b + 1] {
                begin = band + 1;
                break;
            }
        }
        let end1 = band_end.min(22);
        for band in begin..end1 {
            let b = band as usize;
            if !(is_lfe && band == 6) {
                lowcomp = calc_lowcomp(lowcomp, band_psd[b] as i32, band_psd[b + 1] as i32, band);
            }
            fastleak = (fastleak - s.fast_decay).max(band_psd[b] as i32 - fast_gain);
            slowleak = (slowleak - s.slow_decay).max(band_psd[b] as i32 - s.slow_gain);
            excite[b] = (fastleak - lowcomp).max(slowleak);
        }
        begin = 22;
    } else {
        begin = band_start;
        fastleak = (s.cpl_fast_leak << 8) + 768;
        slowleak = (s.cpl_slow_leak << 8) + 768;
    }
    for band in begin..band_end {
        let b = band as usize;
        fastleak = (fastleak - s.fast_decay).max(band_psd[b] as i32 - fast_gain);
        slowleak = (slowleak - s.slow_decay).max(band_psd[b] as i32 - s.slow_gain);
        excite[b] = fastleak.max(slowleak);
    }
    for band in band_start..band_end {
        let b = band as usize;
        let tmp = s.db_per_bit - band_psd[b] as i32;
        if tmp > 0 {
            excite[b] += tmp >> 2;
        }
        let thr = HEARING_THRESHOLD_TAB[(band >> s.sr_shift) as usize][s.sr_code as usize] as i32;
        mask[b] = thr.max(excite[b]) as i16;
    }
    Ok(())
}

/// `ac3_bit_alloc_calc_bap_c`.
#[allow(clippy::too_many_arguments)]
fn bit_alloc_calc_bap(
    mask: &[i16; 64],
    psd: &[i16; AC3_MAX_COEFS],
    start: i32,
    end: i32,
    snr_offset: i32,
    floor: i32,
    bap_tab: &[u8; 64],
    bap: &mut [u8],
) {
    if snr_offset == -960 {
        for b in bap.iter_mut().take(AC3_MAX_COEFS) {
            *b = 0;
        }
        return;
    }
    let mut bin = start;
    while bin < end.min(28) {
        let m = ((mask[bin as usize] as i32 - snr_offset - floor).max(0) & 0x1FE0) + floor;
        let address = av_clip_uintp2((psd[bin as usize] as i32 - m) >> 5, 6);
        bap[bin as usize] = bap_tab[address as usize];
        bin += 1;
    }
    if bin >= end {
        return;
    }
    let mut band = BIN_TO_BAND_TAB[bin as usize] as usize;
    loop {
        let m = ((mask[band] as i32 - snr_offset - floor).max(0) & 0x1FE0) + floor;
        band += 1;
        let band_end = (BAND_START_TAB[band] as i32).min(end);
        while bin < band_end {
            let address = av_clip_uintp2((psd[bin as usize] as i32 - m) >> 5, 6);
            bap[bin as usize] = bap_tab[address as usize];
            bin += 1;
        }
        if !(end > band_end) {
            break;
        }
    }
}

/// `ac3_update_bap_counts_c`.
fn update_bap_counts(mant_cnt: &mut [u16; 16], bap: &[u8]) {
    for &b in bap {
        mant_cnt[b as usize] = mant_cnt[b as usize].wrapping_add(1);
    }
}

/// `ac3_compute_mantissa_size_c`.
fn compute_mantissa_size(mant_cnt: &[[u16; 16]; AC3_MAX_BLOCKS]) -> i32 {
    let mut bits = 0i32;
    for blk in 0..AC3_MAX_BLOCKS {
        let c = &mant_cnt[blk];
        // bap=1: 3 mantissas in 5 bits
        bits += (c[1] as i32 / 3) * 5;
        // bap=2: 3 mantissas in 7 bits, bap=4: 2 mantissas in 7 bits
        bits += ((c[2] as i32 / 3) + (c[4] as i32 >> 1)) * 7;
        // bap=3: 1 mantissa in 3 bits
        bits += c[3] as i32 * 3;
        // bap=5..15: bits per mantissa from the table
        for bap in 5..16 {
            bits += c[bap] as i32 * AC3_BAP_BITS[bap] as i32;
        }
    }
    bits
}

// ---------------------------------------------------------------------------
// Per-block state (AC3Block)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Ac3Block {
    mdct_coef: [[f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    fixed_coef: [[i32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    exp: [[u8; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    grouped_exp: [[u8; 128]; AC3_MAX_CHANNELS],
    psd: [[i16; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    band_psd: [[i16; 64]; AC3_MAX_CHANNELS],
    mask: [[i16; 64]; AC3_MAX_CHANNELS],
    qmant: [[i16; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    cpl_coord_exp: [[u8; 16]; AC3_MAX_CHANNELS],
    cpl_coord_mant: [[u8; 16]; AC3_MAX_CHANNELS],
    new_rematrixing_strategy: bool,
    num_rematrixing_bands: usize,
    rematrixing_flags: [u8; 4],
    new_cpl_strategy: bool,
    cpl_in_use: bool,
    channel_in_cpl: [bool; AC3_MAX_CHANNELS],
    num_cpl_channels: i32,
    new_cpl_coords: [u8; AC3_MAX_CHANNELS],
    cpl_master_exp: [u8; AC3_MAX_CHANNELS],
    new_snr_offsets: bool,
    new_cpl_leak: bool,
    end_freq: [i32; AC3_MAX_CHANNELS],
}

impl Ac3Block {
    fn new() -> Self {
        Self {
            mdct_coef: [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            fixed_coef: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            exp: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            grouped_exp: [[0; 128]; AC3_MAX_CHANNELS],
            psd: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            band_psd: [[0; 64]; AC3_MAX_CHANNELS],
            mask: [[0; 64]; AC3_MAX_CHANNELS],
            qmant: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            cpl_coord_exp: [[0; 16]; AC3_MAX_CHANNELS],
            cpl_coord_mant: [[0; 16]; AC3_MAX_CHANNELS],
            new_rematrixing_strategy: false,
            num_rematrixing_bands: 0,
            rematrixing_flags: [0; 4],
            new_cpl_strategy: false,
            cpl_in_use: false,
            channel_in_cpl: [false; AC3_MAX_CHANNELS],
            num_cpl_channels: 0,
            new_cpl_coords: [0; AC3_MAX_CHANNELS],
            cpl_master_exp: [0; AC3_MAX_CHANNELS],
            new_snr_offsets: false,
            new_cpl_leak: false,
            end_freq: [0; AC3_MAX_CHANNELS],
        }
    }
}

/// Mantissa grouping state (`AC3Mant`).
#[derive(Default, Clone, Copy)]
struct Ac3Mant {
    q1: usize,
    q2: usize,
    q4: usize,
    mant1_cnt: i32,
    mant2_cnt: i32,
    mant4_cnt: i32,
}

// ---------------------------------------------------------------------------
// Encoder options (subset of AC3EncOptions with upstream defaults)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct EncOptions {
    dialogue_level: i32,
    center_mix_level: f32,
    surround_mix_level: f32,
    dolby_surround_mode: i32,
    copyright: i32,
    original: i32,
    stereo_rematrixing: bool,
    /// -1 = auto (on), 0 = off, 1 = on (upstream `channel_coupling`).
    channel_coupling: i32,
    /// -1 = auto, 0..=15 (upstream `cpl_start`).
    cpl_start: i32,
    /// 0 = automatic per channel count.
    bit_rate: i32,
}

impl Default for EncOptions {
    fn default() -> Self {
        Self {
            dialogue_level: -31,
            center_mix_level: LEVEL_MINUS_4POINT5DB,
            surround_mix_level: LEVEL_MINUS_6DB,
            dolby_surround_mode: AC3ENC_OPT_NOT_INDICATED,
            copyright: 0,
            original: 1,
            stereo_rematrixing: true,
            channel_coupling: AC3ENC_OPT_AUTO,
            cpl_start: AC3ENC_OPT_AUTO,
            bit_rate: 0,
        }
    }
}

fn validate_float_option(v: f32, list: &[f32]) -> Option<usize> {
    const THRESHOLD: f32 = 0.01;
    list.iter()
        .position(|&x| v < x + THRESHOLD && v > x - THRESHOLD)
}

/// `validate_mix_level`: pick the closest valid level code, else the default.
fn validate_mix_level(v: f32, list: &[f32], default_value: usize, min_value: usize) -> (f32, i32) {
    let mut mixlev = validate_float_option(v, list).unwrap_or(list.len());
    if mixlev < min_value {
        mixlev = default_value;
    }
    (list[mixlev], mixlev as i32)
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// AC-3 encoder (see module docs).
pub struct Ac3Encoder {
    par: Option<AVCodecParameters>,
    opt: EncOptions,
    sample_fmt: i32,

    // validated configuration
    sample_rate: i32,
    bit_rate: i32,
    sr_code: i32,
    frame_size_code: i32,
    frame_size_min: i32,
    frame_size: i32,
    num_blks_code: i32,
    num_blocks: usize,
    crc_inv: [u32; 2],
    bits_written: i64,
    samples_written: i64,

    fbw_channels: usize,
    channels: usize,
    lfe_on: bool,
    lfe_channel: i32,
    has_center: bool,
    has_surround: bool,
    channel_mode: i32,
    channel_map: [usize; 6],

    center_mix_level: i32,
    surround_mix_level: i32,

    bandwidth_code: i32,
    start_freq: [i32; AC3_MAX_CHANNELS],
    cpl_end_freq: i32,
    cpl_on: bool,
    cpl_enabled: bool,
    phase_flags_in_use: bool,
    phase_flags: [u8; AC3_MAX_CPL_BANDS],
    num_cpl_subbands: i32,
    num_cpl_bands: usize,
    cpl_band_sizes: [u8; AC3_MAX_CPL_BANDS],
    rematrixing_enabled: bool,

    bit_alloc: BitAllocParams,
    slow_gain_code: i32,
    slow_decay_code: i32,
    fast_decay_code: i32,
    db_per_bit_code: i32,
    floor_code: i32,
    coarse_snr_offset: i32,
    fast_gain_code: [i32; AC3_MAX_CHANNELS],
    fine_snr_offset: [i32; AC3_MAX_CHANNELS],

    frame_bits_fixed: i32,
    frame_bits: i32,
    exponent_bits: i32,

    blocks: Vec<Ac3Block>,
    exp_strategy: [[u8; AC3_MAX_BLOCKS]; AC3_MAX_CHANNELS],
    exp_ref_block: [[u8; AC3_MAX_BLOCKS]; AC3_MAX_CHANNELS],
    bap: Vec<u8>,
    bap1: Vec<u8>,

    planar_samples: [Vec<f32>; AC3_MAX_CHANNELS],
    input_samples: [[f32; AC3_FRAME_SIZE]; AC3_MAX_CHANNELS],
    window: [f32; AC3_BLOCK_SIZE],
    mdct_tab: Vec<f32>,

    // input FIFO / output queue
    fifo: Vec<Vec<f32>>,
    total_samples: u64,
    frame_index: u64,
    queue: VecDeque<AVPacket>,
    flushed: bool,

    bitstream_id: i32,
    bitstream_mode: i32,
}

impl Default for Ac3Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            opt: EncOptions::default(),
            sample_fmt: AV_SAMPLE_FMT_FLTP,
            sample_rate: 0,
            bit_rate: 0,
            sr_code: 0,
            frame_size_code: 0,
            frame_size_min: 0,
            frame_size: 0,
            num_blks_code: 0,
            num_blocks: 0,
            crc_inv: [0; 2],
            bits_written: 0,
            samples_written: 0,
            fbw_channels: 0,
            channels: 0,
            lfe_on: false,
            lfe_channel: -1,
            has_center: false,
            has_surround: false,
            channel_mode: 0,
            channel_map: [0; 6],
            center_mix_level: 0,
            surround_mix_level: 0,
            bandwidth_code: 0,
            start_freq: [0; AC3_MAX_CHANNELS],
            cpl_end_freq: 0,
            cpl_on: false,
            cpl_enabled: false,
            phase_flags_in_use: false,
            phase_flags: [0; AC3_MAX_CPL_BANDS],
            num_cpl_subbands: 0,
            num_cpl_bands: 0,
            cpl_band_sizes: [0; AC3_MAX_CPL_BANDS],
            rematrixing_enabled: false,
            bit_alloc: BitAllocParams::default(),
            slow_gain_code: 0,
            slow_decay_code: 0,
            fast_decay_code: 0,
            db_per_bit_code: 0,
            floor_code: 0,
            coarse_snr_offset: 0,
            fast_gain_code: [0; AC3_MAX_CHANNELS],
            fine_snr_offset: [0; AC3_MAX_CHANNELS],
            frame_bits_fixed: 0,
            frame_bits: 0,
            exponent_bits: 0,
            blocks: Vec::new(),
            exp_strategy: [[0; AC3_MAX_BLOCKS]; AC3_MAX_CHANNELS],
            exp_ref_block: [[0; AC3_MAX_BLOCKS]; AC3_MAX_CHANNELS],
            bap: Vec::new(),
            bap1: Vec::new(),
            planar_samples: std::array::from_fn(|_| vec![0.0; AC3_BLOCK_SIZE]),
            input_samples: [[0.0; AC3_FRAME_SIZE]; AC3_MAX_CHANNELS],
            window: [0.0; AC3_BLOCK_SIZE],
            mdct_tab: Vec::new(),
            fifo: Vec::new(),
            total_samples: 0,
            frame_index: 0,
            queue: VecDeque::new(),
            flushed: false,
            bitstream_id: 8,
            bitstream_mode: 0,
        }
    }

    /// Frame size in bytes for the current configuration (0 before `open`).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// Samples per frame (1536 for AC-3, 0 before `open`).
    #[must_use]
    pub fn frame_samples(&self) -> usize {
        if self.num_blocks == 0 {
            0
        } else {
            AC3_BLOCK_SIZE * self.num_blocks
        }
    }

    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Set an explicit target bit rate (0 = automatic).
    pub fn set_bit_rate(&mut self, bit_rate: i32) {
        self.opt.bit_rate = bit_rate;
    }

    /// Whether the most recently encoded frame used channel coupling.
    #[must_use]
    pub fn last_frame_used_coupling(&self) -> bool {
        self.cpl_on
    }

    // -- initialization -----------------------------------------------------

    fn set_channel_info(&mut self, mask: u64) {
        let lfe = mask & AV_CH_LOW_FREQUENCY;
        self.lfe_on = lfe != 0;
        self.channels = mask.count_ones() as usize;
        self.fbw_channels = self.channels - usize::from(self.lfe_on);
        self.lfe_channel = if self.lfe_on {
            self.fbw_channels as i32 + 1
        } else {
            -1
        };
        self.channel_mode = match mask & !AV_CH_LOW_FREQUENCY {
            AV_CH_LAYOUT_MONO => AC3_CHMODE_MONO,
            AV_CH_LAYOUT_STEREO => AC3_CHMODE_STEREO,
            AV_CH_LAYOUT_SURROUND => AC3_CHMODE_3F,
            AV_CH_LAYOUT_2_1 => AC3_CHMODE_2F1R,
            AV_CH_LAYOUT_4POINT0 => AC3_CHMODE_3F1R,
            AV_CH_LAYOUT_QUAD | AV_CH_LAYOUT_2_2 => AC3_CHMODE_2F2R,
            AV_CH_LAYOUT_5POINT0 | AV_CH_LAYOUT_5POINT0_BACK => AC3_CHMODE_3F2R,
            _ => {
                // Fall back to the channel count (layout unspecified).
                match self.fbw_channels {
                    1 => AC3_CHMODE_MONO,
                    2 => AC3_CHMODE_STEREO,
                    3 => AC3_CHMODE_3F,
                    4 => AC3_CHMODE_2F2R,
                    _ => AC3_CHMODE_3F2R,
                }
            }
        };
        self.has_center = (self.channel_mode & 0x01) != 0 && self.channel_mode != AC3_CHMODE_MONO;
        self.has_surround = (self.channel_mode & 0x04) != 0;
        let map = &AC3_ENC_CHANNEL_MAP[self.channel_mode as usize][usize::from(self.lfe_on)];
        self.channel_map = [map[0], map[1], map[2], map[3], map[4], map[5]];
    }

    fn validate_metadata(&mut self) {
        let (cmix, cmix_code) = validate_mix_level(
            self.opt.center_mix_level,
            &CMIXLEV_OPTIONS,
            1,
            0,
        );
        let (surmix, surmix_code) = validate_mix_level(
            self.opt.surround_mix_level,
            &SURMIXLEV_OPTIONS,
            1,
            0,
        );
        self.opt.center_mix_level = cmix;
        self.opt.surround_mix_level = surmix;
        self.center_mix_level = cmix_code;
        self.surround_mix_level = surmix_code;
        // Defaults (ac3_validate_metadata): no audio production info, no
        // extended bsi; copyright off, original on, dsurmod not indicated.
        if self.opt.copyright == AC3ENC_OPT_NONE {
            self.opt.copyright = 0;
        }
        if self.opt.original == AC3ENC_OPT_NONE {
            self.opt.original = 1;
        }
        if self.opt.dolby_surround_mode == AC3ENC_OPT_NONE {
            self.opt.dolby_surround_mode = AC3ENC_OPT_NOT_INDICATED;
        }
    }

    fn set_bandwidth(&mut self) {
        self.bandwidth_code = AC3_BANDWIDTH_TAB[self.fbw_channels - 1][self.sr_code as usize]
            [self.frame_size_code as usize / 2] as i32;

        for ch in 1..=self.fbw_channels {
            self.start_freq[ch] = 0;
            for blk in 0..self.num_blocks {
                self.blocks[blk].end_freq[ch] = self.bandwidth_code * 3 + 73;
            }
        }
        if self.lfe_on {
            let ch = self.lfe_channel as usize;
            self.start_freq[ch] = 0;
            for blk in 0..self.num_blocks {
                self.blocks[blk].end_freq[ch] = 7;
            }
        }

        if self.cpl_enabled {
            let cpl_start = if self.opt.cpl_start != AC3ENC_OPT_AUTO {
                self.opt.cpl_start
            } else {
                let v = AC3_COUPLING_START_TAB[(self.channel_mode - 2) as usize]
                    [self.sr_code as usize][self.frame_size_code as usize / 2]
                    as i32;
                if v < 0 {
                    if self.opt.channel_coupling == AC3ENC_OPT_AUTO {
                        self.cpl_enabled = false;
                    }
                    15
                } else {
                    v
                }
            };
            if self.cpl_enabled {
                let cpl_end_band = self.bandwidth_code / 4 + 3;
                let cpl_start_band = cpl_start.clamp(0, (cpl_end_band - 1).min(15)) as usize;
                self.num_cpl_subbands = cpl_end_band - cpl_start_band as i32;
                self.num_cpl_bands = 1;
                self.cpl_band_sizes[0] = 12;
                for i in cpl_start_band + 1..cpl_end_band as usize {
                    if DEFAULT_CPL_BAND_STRUCT[i] != 0 {
                        self.cpl_band_sizes[self.num_cpl_bands - 1] += 12;
                    } else {
                        self.cpl_band_sizes[self.num_cpl_bands] = 12;
                        self.num_cpl_bands += 1;
                    }
                }
                self.start_freq[CPL_CH] = cpl_start_band as i32 * 12 + 37;
                self.cpl_end_freq = cpl_end_band * 12 + 37;
                for blk in 0..self.num_blocks {
                    self.blocks[blk].end_freq[CPL_CH] = self.cpl_end_freq;
                }
            }
        }
    }

    fn count_frame_bits_fixed(&mut self) {
        // assumptions: no dynamic range codes, constant bit allocation
        // parameters, no delta bit allocation, no skipped data, no aux data.
        let mut frame_bits = 16; // sync info
        frame_bits += 49;
        frame_bits += FRAME_BITS_INC[self.channel_mode as usize];
        for _blk in 0..self.num_blocks {
            // block switch flags + dither flags
            frame_bits += self.fbw_channels as i32;
            frame_bits += self.fbw_channels as i32;
            // dynamic range
            frame_bits += 1;
            // coupling strategy exists
            frame_bits += 1;
            // exponent strategy
            frame_bits += 2 * self.fbw_channels as i32;
            if self.lfe_on {
                frame_bits += 1;
            }
            // bit allocation params
            frame_bits += 1;
            if _blk == 0 {
                frame_bits += 2 + 2 + 2 + 2 + 3;
            }
            // snr offsets
            frame_bits += 1;
            // delta bit allocation + skipped data
            frame_bits += 1;
            frame_bits += 1;
        }
        // auxiliary data
        frame_bits += 1;
        // CRC
        frame_bits += 1 + 16;
        self.frame_bits_fixed = frame_bits;
    }

    fn bit_alloc_init(&mut self) {
        self.slow_decay_code = 2;
        self.fast_decay_code = 1;
        self.slow_gain_code = 1;
        self.db_per_bit_code = 3;
        self.floor_code = 7;
        for ch in 0..=self.channels {
            self.fast_gain_code[ch] = 4;
        }
        self.coarse_snr_offset = 40;
        self.bit_alloc.slow_decay = SLOW_DECAY_TAB[self.slow_decay_code as usize] as i32;
        self.bit_alloc.fast_decay = FAST_DECAY_TAB[self.fast_decay_code as usize] as i32;
        self.bit_alloc.slow_gain = SLOW_GAIN_TAB[self.slow_gain_code as usize] as i32;
        self.bit_alloc.db_per_bit = DB_PER_BIT_TAB[self.db_per_bit_code as usize] as i32;
        self.bit_alloc.floor = FLOOR_TAB[self.floor_code as usize] as i32;
        self.bit_alloc.cpl_fast_leak = 0;
        self.bit_alloc.cpl_slow_leak = 0;
        self.count_frame_bits_fixed();
    }

    fn allocate_buffers(&mut self) {
        self.blocks = (0..self.num_blocks).map(|_| Ac3Block::new()).collect();
        let total_coefs = AC3_MAX_CHANNELS * AC3_MAX_BLOCKS * AC3_MAX_COEFS;
        self.bap = vec![0u8; total_coefs];
        self.bap1 = vec![0u8; total_coefs];
        self.window = kbd_window();
        let mut tab = vec![0f32; 2 * AC3_BLOCK_SIZE * AC3_BLOCK_SIZE];
        let phase = core::f64::consts::PI / (4.0 * AC3_BLOCK_SIZE as f64);
        for j in 0..2 * AC3_BLOCK_SIZE {
            for k in 0..AC3_BLOCK_SIZE {
                let a = (2 * j + 1 + AC3_BLOCK_SIZE) as f64 * (2 * k + 1) as f64;
                tab[j * AC3_BLOCK_SIZE + k] = (a * phase).cos() as f32;
            }
        }
        self.mdct_tab = tab;
    }

    // -- per-frame encode ---------------------------------------------------

    fn apply_mdct(&mut self) {
        let num_blocks = self.num_blocks;
        for ch in 0..self.channels {
            let src = self.channel_map[ch];
            let mut delay = std::mem::take(&mut self.planar_samples[ch]);
            for blk in 0..num_blocks {
                let mut windowed = [0f32; AC3_BLOCK_SIZE * 2];
                for i in 0..AC3_BLOCK_SIZE {
                    windowed[i] = delay[i] * self.window[i];
                    windowed[AC3_BLOCK_SIZE + i] =
                        self.input_samples[src][blk * AC3_BLOCK_SIZE + i] * self.window[AC3_BLOCK_SIZE - 1 - i];
                }
                let coef = mdct(&windowed, &self.mdct_tab);
                self.blocks[blk].mdct_coef[ch + 1] = coef;
                for i in 0..AC3_BLOCK_SIZE {
                    delay[i] = self.input_samples[src][blk * AC3_BLOCK_SIZE + i];
                }
            }
            self.planar_samples[ch] = delay;
        }
    }

    fn compute_coupling_strategy(&mut self) {
        let cpl_on = self.cpl_on;
        for blk in 0..self.num_blocks {
            for ch in 1..=self.fbw_channels {
                self.blocks[blk].channel_in_cpl[ch] = cpl_on;
            }
        }
        let mut got_cpl_snr = false;
        let mut num_cpl_blocks = 0;
        for blk in 0..self.num_blocks {
            let mut num = 0;
            for ch in 1..=self.fbw_channels {
                num += i32::from(self.blocks[blk].channel_in_cpl[ch]);
            }
            self.blocks[blk].num_cpl_channels = num;
            self.blocks[blk].cpl_in_use = num > 1;
            if self.blocks[blk].cpl_in_use {
                num_cpl_blocks += 1;
            } else {
                self.blocks[blk].num_cpl_channels = 0;
                for ch in 1..=self.fbw_channels {
                    self.blocks[blk].channel_in_cpl[ch] = false;
                }
            }
            self.blocks[blk].new_cpl_strategy = blk == 0;
            if blk > 0 {
                for ch in 1..=self.fbw_channels {
                    if self.blocks[blk].channel_in_cpl[ch]
                        != self.blocks[blk - 1].channel_in_cpl[ch]
                    {
                        self.blocks[blk].new_cpl_strategy = true;
                        break;
                    }
                }
            }
            self.blocks[blk].new_cpl_leak = self.blocks[blk].new_cpl_strategy;
            if blk == 0 || (self.blocks[blk].cpl_in_use && !got_cpl_snr) {
                self.blocks[blk].new_snr_offsets = true;
                if self.blocks[blk].cpl_in_use {
                    got_cpl_snr = true;
                }
            } else {
                self.blocks[blk].new_snr_offsets = false;
            }
        }
        if num_cpl_blocks == 0 {
            self.cpl_on = false;
        }
        for blk in 0..self.num_blocks {
            for ch in 1..=self.fbw_channels {
                self.blocks[blk].end_freq[ch] = if self.blocks[blk].channel_in_cpl[ch] {
                    self.start_freq[CPL_CH]
                } else {
                    self.bandwidth_code * 3 + 73
                };
            }
        }
    }

    fn apply_channel_coupling(&mut self) {
        let num_blocks = self.num_blocks;
        let fbw = self.fbw_channels;
        let mut cpl_coords = vec![[[0f32; 16]; AC3_MAX_CHANNELS]; num_blocks];
        let mut energy = vec![[[0f32; 16]; AC3_MAX_CHANNELS]; num_blocks];

        self.phase_flags_in_use = false;

        // align start to 16-byte boundary, align length to a multiple of 32
        let mut cpl_start = self.start_freq[CPL_CH] - 1;
        let num_cpl_coefs = ((self.num_cpl_subbands * 12 + 1 + 31) & !31) as usize;
        cpl_start = AC3_MAX_COEFS.min((cpl_start + num_cpl_coefs as i32).max(0) as usize) as i32
            - num_cpl_coefs as i32;
        let cpl_start = cpl_start.max(0) as usize;

        if self.channel_mode == AC3_CHMODE_STEREO {
            let mut phase_flags = [1u8; AC3_MAX_CPL_BANDS];
            let mut cpl_blocks = 0;
            for blk in 0..num_blocks {
                if !self.blocks[blk].cpl_in_use {
                    continue;
                }
                cpl_blocks += 1;
                let start = self.start_freq[CPL_CH] as usize;
                let block_energy0 = sum_square_butterfly_float(
                    &self.blocks[blk].mdct_coef[1],
                    &self.blocks[blk].mdct_coef[2],
                    start,
                );
                let mut be = block_energy0;
                let mut i = start;
                for bnd in 0..self.num_cpl_bands {
                    let sz = self.cpl_band_sizes[bnd] as usize;
                    let sum = sum_square_butterfly_float(
                        &self.blocks[blk].mdct_coef[1][i..],
                        &self.blocks[blk].mdct_coef[2][i..],
                        sz,
                    );
                    energy[blk][1][bnd] = sum[0];
                    energy[blk][2][bnd] = sum[1];
                    be[0] += sum[0];
                    be[1] += sum[1];
                    i += sz;
                }
                let max_energy = be[0].max(be[1]);
                let mut i = start;
                for bnd in 0..self.num_cpl_bands {
                    let sz = self.cpl_band_sizes[bnd] as usize;
                    let sum = sum_square_butterfly_float(
                        &self.blocks[blk].mdct_coef[1][i..],
                        &self.blocks[blk].mdct_coef[2][i..],
                        sz,
                    );
                    let band_energy = sum[0].max(sum[1]);
                    let significant = band_energy > max_energy / (1 << 14) as f32;
                    phase_flags[bnd] &= u8::from(significant && sum[3] / 16.0 > sum[2]);
                    i += sz;
                }
            }
            for bnd in 0..self.num_cpl_bands {
                let phase = u8::from(phase_flags[bnd] != 0 && cpl_blocks > 0);
                self.phase_flags[bnd] = phase;
                self.phase_flags_in_use |= phase != 0;
            }
        }

        // calculate coupling channel from fbw channels
        for blk in 0..num_blocks {
            if !self.blocks[blk].cpl_in_use {
                continue;
            }
            let mut cpl_buf = [0f32; AC3_MAX_COEFS];
            for ch in 1..=fbw {
                if !self.blocks[blk].channel_in_cpl[ch] {
                    continue;
                }
                for i in 0..num_cpl_coefs {
                    cpl_buf[i] += self.blocks[blk].mdct_coef[ch][cpl_start + i];
                }
            }
            if self.channel_mode == AC3_CHMODE_STEREO {
                let mut i = self.start_freq[CPL_CH] as usize;
                for bnd in 0..self.num_cpl_bands {
                    if self.phase_flags[bnd] != 0 {
                        for j in 0..self.cpl_band_sizes[bnd] as usize {
                            cpl_buf[i + j] =
                                self.blocks[blk].mdct_coef[1][i + j] - self.blocks[blk].mdct_coef[2][i + j];
                        }
                    }
                    i += self.cpl_band_sizes[bnd] as usize;
                }
            }
            // coefficients must be clipped in order to be encoded
            vector_clipf(
                &mut cpl_buf[..num_cpl_coefs],
                -(16_777_215.0 / 16_777_216.0),
                16_777_215.0 / 16_777_216.0,
            );
            self.blocks[blk].mdct_coef[CPL_CH][cpl_start..cpl_start + num_cpl_coefs]
                .copy_from_slice(&cpl_buf[..num_cpl_coefs]);
        }

        // energy in each band of the coupling channel and each fbw channel
        let mut bnd = 0usize;
        let mut i = self.start_freq[CPL_CH] as usize;
        while i < self.cpl_end_freq as usize {
            let band_size = self.cpl_band_sizes[bnd] as usize;
            let last_ch = if self.channel_mode == AC3_CHMODE_STEREO {
                CPL_CH
            } else {
                fbw
            };
            for ch in CPL_CH..=last_ch {
                for blk in 0..num_blocks {
                    if !self.blocks[blk].cpl_in_use || (ch > CPL_CH && !self.blocks[blk].channel_in_cpl[ch])
                    {
                        continue;
                    }
                    for j in 0..band_size {
                        let v = self.blocks[blk].mdct_coef[ch][i + j];
                        energy[blk][ch][bnd] += v * v;
                    }
                }
            }
            i += band_size;
            bnd += 1;
        }

        // initial coupling coordinates
        for blk in 0..num_blocks {
            if !self.blocks[blk].cpl_in_use {
                continue;
            }
            for ch in 1..=fbw {
                if !self.blocks[blk].channel_in_cpl[ch] {
                    continue;
                }
                for bnd in 0..self.num_cpl_bands {
                    cpl_coords[blk][ch][bnd] = calc_cpl_coord(energy[blk][ch][bnd], energy[blk][CPL_CH][bnd]);
                }
            }
        }

        // determine which blocks send new coordinates
        for blk in 0..num_blocks {
            self.blocks[blk].new_cpl_coords = [0; AC3_MAX_CHANNELS];
            if !self.blocks[blk].cpl_in_use {
                continue;
            }
            if blk == 0 || !self.blocks[blk - 1].cpl_in_use {
                for ch in 1..=fbw {
                    self.blocks[blk].new_cpl_coords[ch] = 1;
                }
            } else {
                for ch in 1..=fbw {
                    if !self.blocks[blk].channel_in_cpl[ch] {
                        continue;
                    }
                    if !self.blocks[blk - 1].channel_in_cpl[ch] {
                        self.blocks[blk].new_cpl_coords[ch] = 1;
                    } else {
                        let mut coord_diff = 0f32;
                        for bnd in 0..self.num_cpl_bands {
                            coord_diff += (cpl_coords[blk - 1][ch][bnd] - cpl_coords[blk][ch][bnd]).abs();
                        }
                        coord_diff /= self.num_cpl_bands as f32;
                        if coord_diff > 0.03 {
                            self.blocks[blk].new_cpl_coords[ch] = 1;
                        }
                    }
                }
            }
        }

        // final coordinates taking coordinate reuse into account
        for bnd in 0..self.num_cpl_bands {
            let mut blk = 0usize;
            while blk < num_blocks {
                if !self.blocks[blk].cpl_in_use {
                    blk += 1;
                    continue;
                }
                let mut blk1 = blk;
                for ch in 1..=fbw {
                    if !self.blocks[blk].channel_in_cpl[ch] {
                        continue;
                    }
                    let mut energy_cpl = energy[blk][CPL_CH][bnd];
                    let mut energy_ch = energy[blk][ch][bnd];
                    blk1 = blk + 1;
                    while blk1 < num_blocks && self.blocks[blk1].new_cpl_coords[ch] == 0 {
                        if self.blocks[blk1].cpl_in_use {
                            energy_cpl += energy[blk1][CPL_CH][bnd];
                            energy_ch += energy[blk1][ch][bnd];
                        }
                        blk1 += 1;
                    }
                    cpl_coords[blk][ch][bnd] = calc_cpl_coord(energy_ch, energy_cpl);
                }
                blk = blk1;
            }
        }

        // exponents/mantissas for coupling coordinates
        for blk in 0..num_blocks {
            if !self.blocks[blk].cpl_in_use {
                continue;
            }
            let mut fixed_cpl = [[0i32; 16]; AC3_MAX_CHANNELS];
            for ch in 1..=fbw {
                for bnd in 0..16 {
                    fixed_cpl[ch][bnd] = (cpl_coords[blk][ch][bnd] * (1 << 24) as f32)
                        .round_ties_even() as i32;
                }
            }
            let mut flat = [0i32; 16 * AC3_MAX_CHANNELS];
            for ch in 1..=fbw {
                flat[ch * 16..ch * 16 + 16].copy_from_slice(&fixed_cpl[ch]);
            }
            let mut exps = [0u8; 16 * AC3_MAX_CHANNELS];
            extract_exponents(&mut exps, &flat);
            for ch in 1..=fbw {
                for bnd in 0..16 {
                    self.blocks[blk].cpl_coord_exp[ch][bnd] = exps[ch * 16 + bnd];
                }
            }
            for ch in 1..=fbw {
                if self.blocks[blk].new_cpl_coords[ch] == 0 {
                    continue;
                }
                let mut min_exp = self.blocks[blk].cpl_coord_exp[ch][0] as i32;
                let mut max_exp = min_exp;
                for bnd in 1..self.num_cpl_bands {
                    let exp = self.blocks[blk].cpl_coord_exp[ch][bnd] as i32;
                    min_exp = min_exp.min(exp);
                    max_exp = max_exp.max(exp);
                }
                let mut master_exp = ((max_exp - 15) + 2) / 3;
                master_exp = master_exp.max(0);
                while min_exp < master_exp * 3 {
                    master_exp -= 1;
                }
                for bnd in 0..self.num_cpl_bands {
                    self.blocks[blk].cpl_coord_exp[ch][bnd] = (self.blocks[blk].cpl_coord_exp[ch][bnd]
                        as i32
                        - master_exp * 3)
                        .clamp(0, 15)
                        as u8;
                }
                self.blocks[blk].cpl_master_exp[ch] = master_exp as u8;
                for bnd in 0..self.num_cpl_bands {
                    let cpl_exp = self.blocks[blk].cpl_coord_exp[ch][bnd] as i32;
                    let mut cpl_mant = fixed_cpl[ch][bnd]
                        .wrapping_shl((5 + cpl_exp + master_exp * 3) as u32)
                        >> 24;
                    if cpl_exp == 15 {
                        cpl_mant >>= 1;
                    } else {
                        cpl_mant -= 16;
                    }
                    self.blocks[blk].cpl_coord_mant[ch][bnd] = cpl_mant as u8;
                }
            }
        }
    }

    fn compute_rematrixing_strategy(&mut self) {
        if self.channel_mode != AC3_CHMODE_STEREO {
            return;
        }
        let mut prev_flags = [0u8; 4];
        let mut prev_bands = 0usize;
        for blk in 0..self.num_blocks {
            self.blocks[blk].new_rematrixing_strategy = blk == 0;
            self.blocks[blk].num_rematrixing_bands = 4;
            if self.blocks[blk].cpl_in_use {
                self.blocks[blk].num_rematrixing_bands -= usize::from(self.start_freq[CPL_CH] <= 61);
                self.blocks[blk].num_rematrixing_bands -= usize::from(self.start_freq[CPL_CH] == 37);
                if blk != 0 && self.blocks[blk].num_rematrixing_bands != prev_bands {
                    self.blocks[blk].new_rematrixing_strategy = true;
                }
            }
            let nb_coefs = self.blocks[blk].end_freq[1].min(self.blocks[blk].end_freq[2]) as usize;
            if !self.rematrixing_enabled {
                prev_flags = self.blocks[blk].rematrixing_flags;
                prev_bands = self.blocks[blk].num_rematrixing_bands;
                continue;
            }
            for bnd in 0..self.blocks[blk].num_rematrixing_bands {
                let start = REMATRIX_BAND_TAB[bnd] as usize;
                let end = nb_coefs.min(REMATRIX_BAND_TAB[bnd + 1] as usize);
                let sum = sum_square_butterfly_float(
                    &self.blocks[blk].mdct_coef[1][start..],
                    &self.blocks[blk].mdct_coef[2][start..],
                    end - start,
                );
                self.blocks[blk].rematrixing_flags[bnd] =
                    u8::from(sum[2].min(sum[3]) < sum[0].min(sum[1]));
                if blk != 0 && self.blocks[blk].rematrixing_flags[bnd] != prev_flags[bnd] {
                    self.blocks[blk].new_rematrixing_strategy = true;
                }
            }
            prev_flags = self.blocks[blk].rematrixing_flags;
            prev_bands = self.blocks[blk].num_rematrixing_bands;
        }
    }

    fn scale_coefficients(&mut self) {
        let first = if self.cpl_on { 0 } else { 1 };
        for ch in first..=self.channels {
            for blk in 0..self.num_blocks {
                for i in 0..AC3_MAX_COEFS {
                    self.blocks[blk].fixed_coef[ch][i] =
                        (self.blocks[blk].mdct_coef[ch][i] * (1 << 24) as f32).round_ties_even() as i32;
                }
            }
        }
    }

    fn apply_rematrixing(&mut self) {
        if !self.rematrixing_enabled {
            return;
        }
        let mut flags = [0u8; 4];
        for blk in 0..self.num_blocks {
            if self.blocks[blk].new_rematrixing_strategy {
                flags = self.blocks[blk].rematrixing_flags;
            }
            let nb_coefs = self.blocks[blk].end_freq[1].min(self.blocks[blk].end_freq[2]) as usize;
            for bnd in 0..self.blocks[blk].num_rematrixing_bands {
                if flags[bnd] == 0 {
                    continue;
                }
                let start = REMATRIX_BAND_TAB[bnd] as usize;
                let end = nb_coefs.min(REMATRIX_BAND_TAB[bnd + 1] as usize);
                for i in start..end {
                    let lt = self.blocks[blk].fixed_coef[1][i];
                    let rt = self.blocks[blk].fixed_coef[2][i];
                    self.blocks[blk].fixed_coef[1][i] = (lt + rt) >> 1;
                    self.blocks[blk].fixed_coef[2][i] = (lt - rt) >> 1;
                }
            }
        }
    }

    fn extract_exponents(&mut self) {
        let first = if self.cpl_on { 0 } else { 1 };
        for ch in first..=self.channels {
            for blk in 0..self.num_blocks {
                let coef = self.blocks[blk].fixed_coef[ch];
                extract_exponents(&mut self.blocks[blk].exp[ch], &coef);
            }
        }
    }

    fn compute_exp_strategy(&mut self) {
        let first = if self.cpl_on { 0 } else { 1 };
        for ch in first..=self.fbw_channels {
            self.exp_strategy[ch][0] = EXP_D15; // EXP_NEW (marker)
            for blk in 1..self.num_blocks {
                if ch == CPL_CH {
                    if !self.blocks[blk - 1].cpl_in_use {
                        self.exp_strategy[ch][blk] = EXP_D15;
                        continue;
                    } else if !self.blocks[blk].cpl_in_use {
                        self.exp_strategy[ch][blk] = EXP_REUSE;
                        continue;
                    }
                } else if self.blocks[blk].channel_in_cpl[ch]
                    != self.blocks[blk - 1].channel_in_cpl[ch]
                {
                    self.exp_strategy[ch][blk] = EXP_D15;
                    continue;
                }
                let mut diff = 0i32;
                for i in 0..AC3_MAX_COEFS {
                    diff += (self.blocks[blk].exp[ch][i] as i32
                        - self.blocks[blk - 1].exp[ch][i] as i32)
                        .abs();
                }
                self.exp_strategy[ch][blk] = EXP_REUSE;
                if ch == CPL_CH
                    && diff
                        > (500 * (self.blocks[blk].end_freq[ch] - self.start_freq[ch])
                            / AC3_MAX_COEFS as i32)
                {
                    self.exp_strategy[ch][blk] = EXP_D15;
                } else if ch > CPL_CH && diff > 500 {
                    self.exp_strategy[ch][blk] = EXP_D15;
                }
            }
            // select strategy type: coarse encoding when exponents are
            // recoded often
            let mut blk = 0usize;
            while blk < self.num_blocks {
                let mut blk1 = blk + 1;
                while blk1 < self.num_blocks && self.exp_strategy[ch][blk1] == EXP_REUSE {
                    blk1 += 1;
                }
                self.exp_strategy[ch][blk] =
                    EXP_STRATEGY_REUSE_TAB[self.num_blks_code as usize][blk1 - blk - 1];
                blk = blk1;
            }
        }
        if self.lfe_on {
            let ch = self.lfe_channel as usize;
            self.exp_strategy[ch][0] = EXP_D15;
            for blk in 1..self.num_blocks {
                self.exp_strategy[ch][blk] = EXP_REUSE;
            }
        }
    }

    fn encode_exponents(&mut self) {
        let first = if self.cpl_on { 0 } else { 1 };
        for ch in first..=self.channels {
            let cpl = ch == CPL_CH;
            let mut blk = 0usize;
            while blk < self.num_blocks {
                if cpl && !self.blocks[blk].cpl_in_use {
                    blk += 1;
                    continue;
                }
                let nb_coefs = (self.blocks[blk].end_freq[ch] - self.start_freq[ch]) as usize;
                let mut blk1 = blk + 1;
                self.exp_ref_block[ch][blk] = blk as u8;
                while blk1 < self.num_blocks && self.exp_strategy[ch][blk1] == EXP_REUSE {
                    self.exp_ref_block[ch][blk1] = blk as u8;
                    blk1 += 1;
                }
                let num_reuse_blocks = blk1 - blk - 1;
                ac3_exponent_min(&mut self.blocks, blk, num_reuse_blocks, ch);
                let start = self.start_freq[ch] as usize;
                let mut exp = self.blocks[blk].exp[ch];
                encode_exponents_blk_ch(&mut exp, start, nb_coefs, self.exp_strategy[ch][blk], cpl);
                self.blocks[blk].exp[ch] = exp;
                blk = blk1;
            }
        }
    }

    fn count_exponent_bits(&self) -> i32 {
        let mut bit_count = 0i32;
        for blk in 0..self.num_blocks {
            let first = if self.blocks[blk].cpl_in_use { 0 } else { 1 };
            for ch in first..=self.channels {
                let exp_strategy = self.exp_strategy[ch][blk];
                if exp_strategy == EXP_REUSE {
                    continue;
                }
                let cpl = ch == CPL_CH;
                let nb_coefs = (self.blocks[blk].end_freq[ch] - self.start_freq[ch]) as usize;
                let nb_groups = exponent_group(cpl, exp_strategy, nb_coefs);
                bit_count += 4 + (nb_groups as i32 * 7);
            }
        }
        bit_count
    }

    fn count_frame_bits(&mut self) {
        let mut frame_bits = 0i32;
        for blk in 0..self.num_blocks {
            // coupling strategy
            if self.blocks[blk].new_cpl_strategy {
                frame_bits += 1;
                if self.blocks[blk].cpl_in_use {
                    frame_bits += self.fbw_channels as i32;
                    if self.channel_mode == AC3_CHMODE_STEREO {
                        frame_bits += 1;
                    }
                    frame_bits += 4 + 4;
                    frame_bits += self.num_cpl_subbands - 1;
                }
            }
            // coupling coordinates
            if self.blocks[blk].cpl_in_use {
                let mut cpl_coords_exist = false;
                for ch in 1..=self.fbw_channels {
                    if self.blocks[blk].channel_in_cpl[ch] {
                        frame_bits += 1;
                        if self.blocks[blk].new_cpl_coords[ch] != 0 {
                            cpl_coords_exist = true;
                            frame_bits += 2;
                            frame_bits += (4 + 4) * self.num_cpl_bands as i32;
                        }
                    }
                }
                if self.channel_mode == AC3_CHMODE_STEREO
                    && self.phase_flags_in_use
                    && cpl_coords_exist
                {
                    frame_bits += self.num_cpl_bands as i32;
                }
            }
            // stereo rematrixing
            if self.channel_mode == AC3_CHMODE_STEREO {
                frame_bits += 1;
                if self.blocks[blk].new_rematrixing_strategy {
                    frame_bits += self.blocks[blk].num_rematrixing_bands as i32;
                }
            }
            // bandwidth codes & gain range
            for ch in 1..=self.fbw_channels {
                if self.exp_strategy[ch][blk] != EXP_REUSE {
                    if !self.blocks[blk].channel_in_cpl[ch] {
                        frame_bits += 6;
                    }
                    frame_bits += 2;
                }
            }
            // coupling exponent strategy
            if self.blocks[blk].cpl_in_use {
                frame_bits += 2;
            }
            // snr offsets and fast gain codes
            if self.blocks[blk].new_snr_offsets {
                frame_bits += 6
                    + (self.channels as i32 + i32::from(self.blocks[blk].cpl_in_use)) * (4 + 3);
            }
            // coupling leak info
            if self.blocks[blk].cpl_in_use {
                frame_bits += 1;
                if self.blocks[blk].new_cpl_leak {
                    frame_bits += 3 + 3;
                }
            }
        }
        self.frame_bits = self.frame_bits_fixed + frame_bits;
    }

    fn bit_alloc_masking(&mut self) {
        for blk in 0..self.num_blocks {
            let first = if self.blocks[blk].cpl_in_use { 0 } else { 1 };
            for ch in first..=self.channels {
                if self.exp_strategy[ch][blk] == EXP_REUSE {
                    continue;
                }
                let start = self.start_freq[ch];
                let end = self.blocks[blk].end_freq[ch];
                let mut psd = self.blocks[blk].psd[ch];
                let mut band_psd = self.blocks[blk].band_psd[ch];
                bit_alloc_calc_psd(&self.blocks[blk].exp[ch], start, end, &mut psd, &mut band_psd);
                self.blocks[blk].psd[ch] = psd;
                self.blocks[blk].band_psd[ch] = band_psd;
                let mut mask = self.blocks[blk].mask[ch];
                let fast_gain = FAST_GAIN_TAB[self.fast_gain_code[ch] as usize] as i32;
                let _ = bit_alloc_calc_mask(
                    &self.bit_alloc,
                    &band_psd,
                    start,
                    end,
                    fast_gain,
                    ch == self.lfe_channel as usize,
                    &mut mask,
                );
                self.blocks[blk].mask[ch] = mask;
            }
        }
    }

    #[inline]
    fn bap_index(&self, ch: usize, blk: usize) -> usize {
        ((ch * AC3_MAX_BLOCKS) + self.exp_ref_block[ch][blk] as usize) * AC3_MAX_COEFS
    }

    fn bit_alloc(&mut self, snr_offset: i32) -> i32 {
        let snr_offset = (snr_offset - 240) * 4;
        for blk in 0..self.num_blocks {
            let first = if self.blocks[blk].cpl_in_use { 0 } else { 1 };
            for ch in first..=self.channels {
                if self.exp_strategy[ch][blk] == EXP_REUSE {
                    continue;
                }
                let mask = self.blocks[blk].mask[ch];
                let psd = self.blocks[blk].psd[ch];
                let start = self.start_freq[ch];
                let end = self.blocks[blk].end_freq[ch];
                let base = (ch * AC3_MAX_BLOCKS + blk) * AC3_MAX_COEFS;
                let seg = &mut self.bap[base..base + AC3_MAX_COEFS];
                bit_alloc_calc_bap(
                    &mask,
                    &psd,
                    start,
                    end,
                    snr_offset,
                    self.bit_alloc.floor,
                    &BAP_TAB,
                    seg,
                );
            }
        }
        self.count_mantissa_bits()
    }

    fn count_mantissa_bits(&self) -> i32 {
        let mut mant_cnt = [[0u16; 16]; AC3_MAX_BLOCKS];
        for blk in 0..AC3_MAX_BLOCKS {
            mant_cnt[blk][1] = 2;
            mant_cnt[blk][2] = 2;
            mant_cnt[blk][4] = 1;
        }
        let max_end_freq = self.bandwidth_code * 3 + 73;
        let first = if self.cpl_enabled { 0 } else { 1 };
        for ch in first..=self.channels {
            for blk in 0..self.num_blocks {
                if ch == CPL_CH && !self.blocks[blk].cpl_in_use {
                    continue;
                }
                let start = self.start_freq[ch];
                let len = max_end_freq.min(self.blocks[blk].end_freq[ch]) - start;
                if len <= 0 {
                    continue;
                }
                let base = self.bap_index(ch, blk) + start as usize;
                update_bap_counts(
                    &mut mant_cnt[blk],
                    &self.bap[base..base + len as usize],
                );
            }
        }
        compute_mantissa_size(&mant_cnt)
    }

    fn cbr_bit_allocation(&mut self) -> Result<(), i32> {
        let bits_left = 8 * self.frame_size - (self.frame_bits + self.exponent_bits);
        if bits_left < 0 {
            return Err(AVERROR_EINVAL);
        }
        let mut snr_offset = self.coarse_snr_offset << 4;

        if (snr_offset | self.fine_snr_offset[1]) == 1023 && self.bit_alloc(1023) <= bits_left {
            return Ok(());
        }
        while snr_offset >= 0 && self.bit_alloc(snr_offset) > bits_left {
            snr_offset -= 64;
        }
        if snr_offset < 0 {
            return Err(AVERROR_EINVAL);
        }
        std::mem::swap(&mut self.bap, &mut self.bap1);
        let mut snr_incr = 64;
        while snr_incr > 0 {
            while snr_offset + snr_incr <= 1023
                && self.bit_alloc(snr_offset + snr_incr) <= bits_left
            {
                snr_offset += snr_incr;
                std::mem::swap(&mut self.bap, &mut self.bap1);
            }
            snr_incr >>= 2;
        }
        std::mem::swap(&mut self.bap, &mut self.bap1);

        self.coarse_snr_offset = snr_offset >> 4;
        let first = if self.cpl_on { 0 } else { 1 };
        for ch in first..=self.channels {
            self.fine_snr_offset[ch] = snr_offset & 0xF;
        }
        Ok(())
    }

    fn compute_bit_allocation(&mut self) -> Result<(), i32> {
        self.count_frame_bits();
        self.exponent_bits = self.count_exponent_bits();
        self.bit_alloc_masking();
        self.cbr_bit_allocation()
    }

    fn group_exponents(&mut self) {
        for blk in 0..self.num_blocks {
            let first = if self.blocks[blk].cpl_in_use { 0 } else { 1 };
            for ch in first..=self.channels {
                let exp_strategy = self.exp_strategy[ch][blk];
                if exp_strategy == EXP_REUSE {
                    continue;
                }
                let cpl = ch == CPL_CH;
                let group_size = (exp_strategy + u8::from(exp_strategy == EXP_D45)) as usize;
                let nb_groups = exponent_group(
                    cpl,
                    exp_strategy,
                    (self.blocks[blk].end_freq[ch] - self.start_freq[ch]) as usize,
                );
                let mut p = (self.start_freq[ch] as usize).wrapping_sub(usize::from(cpl));
                let exp = self.blocks[blk].exp[ch];
                let mut exp1 = exp[p];
                p += 1;
                self.blocks[blk].grouped_exp[ch][0] = exp1;
                for i in 1..=nb_groups {
                    let exp0 = exp1;
                    exp1 = exp[p];
                    p += group_size;
                    let delta0 = exp1 as i32 - exp0 as i32 + 2;
                    let exp0 = exp1;
                    exp1 = exp[p];
                    p += group_size;
                    let delta1 = exp1 as i32 - exp0 as i32 + 2;
                    let exp0 = exp1;
                    exp1 = exp[p];
                    p += group_size;
                    let delta2 = exp1 as i32 - exp0 as i32 + 2;
                    debug_assert!((0..=4).contains(&delta0));
                    debug_assert!((0..=4).contains(&delta1));
                    debug_assert!((0..=4).contains(&delta2));
                    self.blocks[blk].grouped_exp[ch][i] =
                        ((delta0 * 5 + delta1) * 5 + delta2) as u8;
                }
            }
        }
    }

    fn quantize_mantissas(&mut self) {
        for blk in 0..self.num_blocks {
            let mut m = Ac3Mant::default();
            let mut ch = 1usize;
            let mut ch0 = 0usize;
            let mut got_cpl = !self.blocks[blk].cpl_in_use;
            while ch <= self.channels {
                if !got_cpl && ch > 1 && self.blocks[blk].channel_in_cpl[ch - 1] {
                    ch0 = ch - 1;
                    ch = CPL_CH;
                    got_cpl = true;
                }
                let fixed = self.blocks[blk].fixed_coef[ch];
                let exp = self.blocks[self.exp_ref_block[ch][blk] as usize].exp[ch];
                let base = self.bap_index(ch, blk);
                let bap: [u8; AC3_MAX_COEFS] =
                    self.bap[base..base + AC3_MAX_COEFS].try_into().unwrap();
                let mut qmant = [0i16; AC3_MAX_COEFS];
                quantize_mantissas_blk_ch(
                    &mut m,
                    &fixed,
                    &exp,
                    &bap,
                    &mut qmant,
                    self.start_freq[ch] as usize,
                    self.blocks[blk].end_freq[ch] as usize,
                );
                self.blocks[blk].qmant[ch] = qmant;
                if ch == CPL_CH {
                    ch = ch0;
                }
                ch += 1;
            }
        }
    }

    // -- bitstream output ---------------------------------------------------

    fn output_frame_header(&self, pb: &mut PutBitContext) {
        pb.put_bits(16, 0x0b77);
        pb.put_bits(16, 0); // crc1 filled later
        pb.put_bits(2, self.sr_code as u64);
        pb.put_bits(
            6,
            (self.frame_size_code + (self.frame_size - self.frame_size_min) / 2) as u64,
        );
        pb.put_bits(5, self.bitstream_id as u64);
        pb.put_bits(3, self.bitstream_mode as u64);
        pb.put_bits(3, self.channel_mode as u64);
        if (self.channel_mode & 0x01) != 0 && self.channel_mode != AC3_CHMODE_MONO {
            pb.put_bits(2, self.center_mix_level as u64);
        }
        if (self.channel_mode & 0x04) != 0 {
            pb.put_bits(2, self.surround_mix_level as u64);
        }
        if self.channel_mode == AC3_CHMODE_STEREO {
            pb.put_bits(2, self.opt.dolby_surround_mode as u64);
        }
        pb.put_bits(1, u64::from(self.lfe_on));
        pb.put_bits(5, (-self.opt.dialogue_level) as u64);
        pb.put_bits(1, 0); // no compression control word
        pb.put_bits(1, 0); // no lang code
        pb.put_bits(1, 0); // no audio production info
        pb.put_bits(1, self.opt.copyright as u64);
        pb.put_bits(1, self.opt.original as u64);
        if self.bitstream_id == 6 {
            pb.put_bits(1, 0); // no extended bsi 1
            pb.put_bits(1, 0); // no extended bsi 2
        } else {
            pb.put_bits(1, 0); // no time code 1
            pb.put_bits(1, 0); // no time code 2
        }
        pb.put_bits(1, 0); // no additional bit stream info
    }

    fn output_audio_block(&self, pb: &mut PutBitContext, blk: usize) {
        let block = &self.blocks[blk];

        // block switching (always long blocks, like upstream)
        for _ch in 0..self.fbw_channels {
            pb.put_bits(1, 0);
        }
        // dither flags
        for _ch in 0..self.fbw_channels {
            pb.put_bits(1, 1);
        }
        // dynamic range codes
        pb.put_bits(1, 0);

        // channel coupling
        pb.put_bits(1, u64::from(block.new_cpl_strategy));
        if block.new_cpl_strategy {
            pb.put_bits(1, u64::from(block.cpl_in_use));
            if block.cpl_in_use {
                for ch in 1..=self.fbw_channels {
                    pb.put_bits(1, u64::from(block.channel_in_cpl[ch]));
                }
                if self.channel_mode == AC3_CHMODE_STEREO {
                    pb.put_bits(1, u64::from(self.phase_flags_in_use));
                }
                let start_sub = (self.start_freq[CPL_CH] - 37) / 12;
                let end_sub = (self.cpl_end_freq - 37) / 12;
                pb.put_bits(4, start_sub as u64);
                pb.put_bits(4, (end_sub - 3) as u64);
                // coupling band structure
                for bnd in (start_sub + 1) as usize..end_sub as usize {
                    pb.put_bits(1, DEFAULT_CPL_BAND_STRUCT[bnd] as u64);
                }
            }
        }

        // coupling coordinates
        if block.cpl_in_use {
            let mut cpl_coords_exist = false;
            for ch in 1..=self.fbw_channels {
                if block.channel_in_cpl[ch] {
                    pb.put_bits(1, block.new_cpl_coords[ch] as u64);
                    if block.new_cpl_coords[ch] != 0 {
                        cpl_coords_exist = true;
                        pb.put_bits(2, block.cpl_master_exp[ch] as u64);
                        for bnd in 0..self.num_cpl_bands {
                            pb.put_bits(4, block.cpl_coord_exp[ch][bnd] as u64);
                            pb.put_bits(4, block.cpl_coord_mant[ch][bnd] as u64);
                        }
                    }
                }
            }
            if self.channel_mode == AC3_CHMODE_STEREO && self.phase_flags_in_use && cpl_coords_exist
            {
                for bnd in 0..self.num_cpl_bands {
                    pb.put_bits(1, self.phase_flags[bnd] as u64);
                }
            }
        }

        // stereo rematrixing
        if self.channel_mode == AC3_CHMODE_STEREO {
            pb.put_bits(1, u64::from(block.new_rematrixing_strategy));
            if block.new_rematrixing_strategy {
                for bnd in 0..block.num_rematrixing_bands {
                    pb.put_bits(1, block.rematrixing_flags[bnd] as u64);
                }
            }
        }

        // exponent strategy
        let first = if block.cpl_in_use { 0 } else { 1 };
        for ch in first..=self.fbw_channels {
            pb.put_bits(2, self.exp_strategy[ch][blk] as u64);
        }
        if self.lfe_on {
            pb.put_bits(1, self.exp_strategy[self.lfe_channel as usize][blk] as u64);
        }

        // bandwidth
        for ch in 1..=self.fbw_channels {
            if self.exp_strategy[ch][blk] != EXP_REUSE && !block.channel_in_cpl[ch] {
                pb.put_bits(6, self.bandwidth_code as u64);
            }
        }

        // exponents
        for ch in first..=self.channels {
            if self.exp_strategy[ch][blk] == EXP_REUSE {
                continue;
            }
            let cpl = ch == CPL_CH;
            pb.put_bits(4, (block.grouped_exp[ch][0] >> u32::from(cpl)) as u64);
            let nb_groups = exponent_group(
                cpl,
                self.exp_strategy[ch][blk],
                (block.end_freq[ch] - self.start_freq[ch]) as usize,
            );
            for i in 1..=nb_groups {
                pb.put_bits(7, block.grouped_exp[ch][i] as u64);
            }
            if ch != self.lfe_channel as usize && !cpl {
                pb.put_bits(2, 0); // gain range info
            }
        }

        // bit allocation info
        let baie = blk == 0;
        pb.put_bits(1, u64::from(baie));
        if baie {
            pb.put_bits(2, self.slow_decay_code as u64);
            pb.put_bits(2, self.fast_decay_code as u64);
            pb.put_bits(2, self.slow_gain_code as u64);
            pb.put_bits(2, self.db_per_bit_code as u64);
            pb.put_bits(3, self.floor_code as u64);
        }

        // snr offset
        pb.put_bits(1, u64::from(block.new_snr_offsets));
        if block.new_snr_offsets {
            pb.put_bits(6, self.coarse_snr_offset as u64);
            for ch in first..=self.channels {
                pb.put_bits(4, self.fine_snr_offset[ch] as u64);
                pb.put_bits(3, self.fast_gain_code[ch] as u64);
            }
        }

        // coupling leak
        if block.cpl_in_use {
            pb.put_bits(1, u64::from(block.new_cpl_leak));
            if block.new_cpl_leak {
                pb.put_bits(3, self.bit_alloc.cpl_fast_leak as u64);
                pb.put_bits(3, self.bit_alloc.cpl_slow_leak as u64);
            }
        }

        pb.put_bits(1, 0); // no delta bit allocation
        pb.put_bits(1, 0); // no data to skip

        // mantissas
        let mut ch = 1usize;
        let mut ch0 = 0usize;
        let mut got_cpl = !block.cpl_in_use;
        while ch <= self.channels {
            if !got_cpl && ch > 1 && block.channel_in_cpl[ch - 1] {
                ch0 = ch - 1;
                ch = CPL_CH;
                got_cpl = true;
            }
            let base = self.bap_index(ch, blk) + self.start_freq[ch] as usize;
            let end = block.end_freq[ch] as usize;
            for i in self.start_freq[ch] as usize..end {
                let q = block.qmant[ch][i];
                let b = self.bap[base + i - self.start_freq[ch] as usize];
                match b {
                    0 => {}
                    1 => {
                        if q != 128 {
                            pb.put_bits(5, q as u32 as u64);
                        }
                    }
                    2 | 4 => {
                        if q != 128 {
                            pb.put_bits(7, q as u32 as u64);
                        }
                    }
                    _ => pb.put_bits(AC3_BAP_BITS[b as usize] as i32, q as u32 as u64),
                }
            }
            if ch == CPL_CH {
                ch = ch0;
            }
            ch += 1;
        }
    }

    fn output_frame_end(&self, mut pb: PutBitContext) -> Vec<u8> {
        let frame_size = self.frame_size as usize;
        let frame_size_58 = (((frame_size >> 2) + (frame_size >> 4)) << 1) as usize;
        // upstream asserts frame_size*8 - put_bits_count(pb) >= 18 here
        debug_assert!((frame_size * 8) as i32 - pb.put_bits_count() >= 18);
        pb.flush_put_bits();
        let mut frame = pb.output().to_vec();
        if frame.len() > frame_size {
            frame.truncate(frame_size);
        }
        frame.resize(frame_size, 0);

        let mut crc1 = av_bswap16(av_crc_with(AvCrcId::Crc16Ansi, 0, &frame[4..frame_size_58]));
        let crc_inv = self.crc_inv[usize::from(self.frame_size > self.frame_size_min)];
        crc1 = mul_poly(crc_inv, crc1, CRC16_POLY);
        frame[2..4].copy_from_slice(&(crc1 as u16).to_be_bytes());

        let mut crc2 = av_bswap16(av_crc_with(
            AvCrcId::Crc16Ansi,
            0,
            &frame[frame_size_58..frame_size - 2],
        ));
        if crc2 == 0x0B77 {
            frame[frame_size - 3] ^= 0x1;
            crc2 ^= 0x8005;
        }
        frame[frame_size - 2..].copy_from_slice(&(crc2 as u16).to_be_bytes());
        frame
    }

    fn output_frame(&self) -> Vec<u8> {
        let mut pb = PutBitContext::with_capacity(self.frame_size as usize);
        self.output_frame_header(&mut pb);
        for blk in 0..self.num_blocks {
            self.output_audio_block(&mut pb, blk);
        }
        self.output_frame_end(pb)
    }

    /// `ac3_adjust_frame_size` (only for 44.1 kHz / E-AC-3).
    fn adjust_frame_size(&mut self) {
        while self.bits_written >= self.bit_rate as i64 && self.samples_written >= self.sample_rate as i64
        {
            self.bits_written -= self.bit_rate as i64;
            self.samples_written -= self.sample_rate as i64;
        }
        let shorter =
            (self.bits_written * self.sample_rate as i64) < (self.samples_written * self.bit_rate as i64);
        self.frame_size = self.frame_size_min + 2 * i32::from(shorter);
        self.bits_written += self.frame_size as i64 * 8;
        self.samples_written += (AC3_BLOCK_SIZE * self.num_blocks) as i64;
    }

    /// Encode exactly one 1536-sample frame from the input samples.
    fn encode_frame(
        &mut self,
        samples: &[[f32; AC3_FRAME_SIZE]; AC3_MAX_CHANNELS],
    ) -> Result<Vec<u8>, i32> {
        if self.sr_code == 1 {
            self.adjust_frame_size();
        }
        self.input_samples[..self.channels].clone_from_slice(&samples[..self.channels]);
        self.apply_mdct();
        self.cpl_on = self.cpl_enabled;
        self.compute_coupling_strategy();
        if self.cpl_on {
            self.apply_channel_coupling();
        }
        self.compute_rematrixing_strategy();
        self.scale_coefficients();
        self.apply_rematrixing();
        // ac3_process_exponents
        self.extract_exponents();
        self.compute_exp_strategy();
        self.encode_exponents();
        self.compute_bit_allocation()?;
        self.group_exponents();
        self.quantize_mantissas();
        Ok(self.output_frame())
    }

    fn fifo_len(&self) -> usize {
        self.fifo.first().map_or(0, Vec::len)
    }

    fn push_packet_from_fifo(&mut self) -> Result<AVPacket, i32> {
        let mut samples = [[0f32; AC3_FRAME_SIZE]; AC3_MAX_CHANNELS];
        for (ch, f) in self.fifo.iter_mut().enumerate() {
            samples[ch][..AC3_FRAME_SIZE].copy_from_slice(&f[..AC3_FRAME_SIZE]);
            f.drain(..AC3_FRAME_SIZE);
        }
        let data = self.encode_frame(&samples)?;
        let mut pkt = AVPacket::new(&data);
        // The encoder has a 256-sample MDCT delay (upstream initial_padding);
        // pts counts input samples consumed so far in 1/sample_rate ticks.
        pkt.pts = self.frame_index as i64 * AC3_FRAME_SIZE as i64;
        pkt.duration = AC3_FRAME_SIZE as i64;
        pkt.time_base = AVRational::new(1, self.sample_rate);
        pkt.flags = pkt_flag::KEY;
        self.frame_index += 1;
        Ok(pkt)
    }

    fn read_frame_into_fifo(&mut self, frame: &AVFrame) -> Result<(), i32> {
        let n = frame.nb_samples.max(0) as usize;
        if n == 0 {
            return Ok(());
        }
        let fmt = if frame.format >= 0 {
            frame.format
        } else {
            self.sample_fmt
        };
        let ch = self.channels;
        match fmt {
            AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_S16P => {
                let bps = if fmt == AV_SAMPLE_FMT_FLTP { 4 } else { 2 };
                for c in 0..ch {
                    let plane = frame.plane(c);
                    let dst = &mut self.fifo[c];
                    for v in plane.chunks_exact(bps).take(n) {
                        dst.push(if bps == 4 {
                            f32::from_le_bytes([v[0], v[1], v[2], v[3]])
                        } else {
                            i16::from_le_bytes([v[0], v[1]]) as f32 / 32768.0
                        });
                    }
                }
            }
            AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_S16 => {
                let bps = if fmt == AV_SAMPLE_FMT_FLT { 4 } else { 2 };
                let plane = frame.plane(0);
                for i in 0..n {
                    for c in 0..ch {
                        let off = (i * ch + c) * bps;
                        if off + bps > plane.len() {
                            continue;
                        }
                        let v = if bps == 4 {
                            f32::from_le_bytes([plane[off], plane[off + 1], plane[off + 2], plane[off + 3]])
                        } else {
                            i16::from_le_bytes([plane[off], plane[off + 1]]) as f32 / 32768.0
                        };
                        self.fifo[c].push(v);
                    }
                }
            }
            _ => return Err(AVERROR_EINVAL),
        }
        self.total_samples += n as u64;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Exponent helpers
// ---------------------------------------------------------------------------

/// `exponent_group_tab[coupling][exponent strategy-1][number of coefficients]`
/// (generated by `exponent_init`, including the LFE special case).
fn exponent_group(cpl: bool, exp_strategy: u8, nb_coefs: usize) -> usize {
    if nb_coefs < 12 {
        if !cpl && exp_strategy == EXP_D15 && nb_coefs == 7 {
            return 2; // LFE
        }
        return 0;
    }
    let grpsize = 3usize << (exp_strategy as usize - 1);
    if cpl {
        nb_coefs / grpsize
    } else {
        (nb_coefs + grpsize - 4) / grpsize
    }
}

/// `encode_exponents_blk_ch`: rewrite one channel/block of exponents into the
/// form the decoder will see (grouping + delta limiting).
fn encode_exponents_blk_ch(
    exp: &mut [u8; AC3_MAX_COEFS],
    start: usize,
    nb_exps: usize,
    exp_strategy: u8,
    cpl: bool,
) {
    let cpl_off = usize::from(cpl);
    let nb_groups = exponent_group(cpl, exp_strategy, nb_exps) * 3;

    // for each group compute the minimum exponent
    match exp_strategy {
        EXP_D25 => {
            let mut k = start + 1 - cpl_off;
            for i in 1..=nb_groups {
                let mut exp_min = exp[k];
                if exp[k + 1] < exp_min {
                    exp_min = exp[k + 1];
                }
                exp[start + i - cpl_off] = exp_min;
                k += 2;
            }
        }
        EXP_D45 => {
            let mut k = start + 1 - cpl_off;
            for i in 1..=nb_groups {
                let mut exp_min = exp[k];
                if exp[k + 1] < exp_min {
                    exp_min = exp[k + 1];
                }
                if exp[k + 2] < exp_min {
                    exp_min = exp[k + 2];
                }
                if exp[k + 3] < exp_min {
                    exp_min = exp[k + 3];
                }
                exp[start + i - cpl_off] = exp_min;
                k += 4;
            }
        }
        _ => {}
    }

    // constraint for DC exponent
    let base = start - cpl_off;
    if !cpl && exp[base] > 15 {
        exp[base] = 15;
    }

    // decrease the delta between groups to within 2
    for i in 1..=nb_groups {
        exp[base + i] = exp[base + i].min(exp[base + i - 1] + 2);
    }
    let mut i = nb_groups;
    while i > 0 {
        i -= 1;
        exp[base + i] = exp[base + i].min(exp[base + i + 1] + 2);
    }

    if cpl {
        exp[base] = exp[base + 1] & !1;
    }

    // expand back to the values the decoder will see
    match exp_strategy {
        EXP_D25 => {
            // C uses a signed int index which goes to -1 on the last group.
            let mut k = start as isize + ((nb_groups * 2) - cpl_off) as isize;
            for i in (1..=nb_groups).rev() {
                let exp1 = exp[base + i];
                exp[k as usize] = exp1;
                k -= 1;
                exp[k as usize] = exp1;
                k -= 1;
            }
        }
        EXP_D45 => {
            let mut k = start as isize + ((nb_groups * 4) - cpl_off) as isize;
            for i in (1..=nb_groups).rev() {
                let exp1 = exp[base + i];
                exp[k as usize] = exp1;
                exp[(k - 1) as usize] = exp1;
                exp[(k - 2) as usize] = exp1;
                exp[(k - 3) as usize] = exp1;
                k -= 4;
            }
        }
        _ => {}
    }
}

/// `calc_cpl_coord` (float encoder): 0.125 * sqrt(energy_ch / energy_cpl).
fn calc_cpl_coord(energy_ch: f32, energy_cpl: f32) -> f32 {
    let mut coord = 0.125f32;
    if energy_cpl > 0.0 {
        coord *= (energy_ch / energy_cpl).sqrt();
    }
    coord.min(16_777_215.0 / 16_777_216.0)
}

/// `sym_quant`: symmetric quantization on `levels` levels.
fn sym_quant(c: i32, e: i32, levels: i32) -> i32 {
    (((levels * c) >> (24 - e)) + levels) >> 1
}

/// `asym_quant`: asymmetric quantization on 2^qbits levels.
fn asym_quant(c: i32, e: i32, qbits: i32) -> i32 {
    let mut c = (((c.wrapping_mul(1 << e)) >> (24 - qbits)) + 1) >> 1;
    let m = 1 << (qbits - 1);
    if c >= m {
        c = m - 1;
    }
    c
}

/// `quantize_mantissas_blk_ch`.
#[allow(clippy::too_many_arguments)]
fn quantize_mantissas_blk_ch(
    s: &mut Ac3Mant,
    fixed_coef: &[i32; AC3_MAX_COEFS],
    exp: &[u8; AC3_MAX_COEFS],
    bap: &[u8; AC3_MAX_COEFS],
    qmant: &mut [i16; AC3_MAX_COEFS],
    start_freq: usize,
    end_freq: usize,
) {
    for i in start_freq..end_freq {
        let c = fixed_coef[i];
        let e = exp[i] as i32;
        let v = bap[i];
        let mut out: i32 = 0;
        match v {
            0 => {}
            1 => {
                let mut vv = sym_quant(c, e, 3);
                match s.mant1_cnt {
                    0 => {
                        s.q1 = i;
                        vv = 9 * vv;
                        s.mant1_cnt = 1;
                    }
                    1 => {
                        qmant[s.q1] += (3 * vv) as i16;
                        s.mant1_cnt = 2;
                        vv = 128;
                    }
                    _ => {
                        qmant[s.q1] += vv as i16;
                        s.mant1_cnt = 0;
                        vv = 128;
                    }
                }
                out = vv;
            }
            2 => {
                let mut vv = sym_quant(c, e, 5);
                match s.mant2_cnt {
                    0 => {
                        s.q2 = i;
                        vv = 25 * vv;
                        s.mant2_cnt = 1;
                    }
                    1 => {
                        qmant[s.q2] += (5 * vv) as i16;
                        s.mant2_cnt = 2;
                        vv = 128;
                    }
                    _ => {
                        qmant[s.q2] += vv as i16;
                        s.mant2_cnt = 0;
                        vv = 128;
                    }
                }
                out = vv;
            }
            3 => out = sym_quant(c, e, 7),
            4 => {
                let mut vv = sym_quant(c, e, 11);
                if s.mant4_cnt == 0 {
                    s.q4 = i;
                    vv = 11 * vv;
                    s.mant4_cnt = 1;
                } else {
                    qmant[s.q4] += vv as i16;
                    s.mant4_cnt = 0;
                    vv = 128;
                }
                out = vv;
            }
            5 => out = sym_quant(c, e, 15),
            14 => out = asym_quant(c, e, 14),
            15 => out = asym_quant(c, e, 16),
            _ => out = asym_quant(c, e, v as i32 - 1),
        }
        qmant[i] = out as i16;
    }
}

// ---------------------------------------------------------------------------
// Encoder trait
// ---------------------------------------------------------------------------

impl Encoder for Ac3Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let sample_rate = if par.sample_rate > 0 {
            par.sample_rate
        } else {
            48000
        };
        let sr_code = match sample_rate {
            48000 => 0,
            44100 => 1,
            32000 => 2,
            _ => return Err(AVERROR_EINVAL),
        };
        let sample_fmt = if par.format >= 0 {
            par.format
        } else {
            AV_SAMPLE_FMT_FLTP
        };
        if !matches!(
            sample_fmt,
            AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P
        ) {
            return Err(AVERROR_EINVAL);
        }

        // Channel layout: use the mask if provided, else derive from count.
        let nb = par.ch_layout.nb_channels;
        let mask = if par.ch_layout.mask != 0 {
            par.ch_layout.mask
        } else {
            match nb {
                0 | 2 => AV_CH_LAYOUT_STEREO,
                1 => AV_CH_LAYOUT_MONO,
                3 => AV_CH_LAYOUT_SURROUND,
                4 => AV_CH_LAYOUT_QUAD,
                5 => AV_CH_LAYOUT_5POINT0,
                6 => AV_CH_LAYOUT_5POINT1,
                _ => return Err(AVERROR_EINVAL),
            }
        };
        let nch = if nb > 0 {
            nb as usize
        } else {
            mask.count_ones() as usize
        };
        if nch == 0 || nch > 6 || mask.count_ones() as usize != nch {
            return Err(AVERROR_EINVAL);
        }

        // reset state
        let opt = self.opt;
        let mut fresh = Ac3Encoder::new();
        fresh.opt = opt;
        *self = fresh;

        self.par = Some(par.clone());
        self.sample_fmt = sample_fmt;
        self.sample_rate = sample_rate;
        self.sr_code = sr_code;
        self.bitstream_id = 8;
        self.bitstream_mode = 0;
        self.num_blks_code = 0x3;
        self.num_blocks = AC3_MAX_BLOCKS;
        self.bit_alloc.sr_code = sr_code;
        self.bit_alloc.sr_shift = 0;

        self.set_channel_info(mask);
        // AC-3 supports 1..5 full-bandwidth channels plus an optional LFE.
        if self.fbw_channels == 0 || self.fbw_channels > 5 {
            return Err(AVERROR_EINVAL);
        }

        // bit rate: explicit parameter, option or upstream per-channel default
        if par.bit_rate > 0 {
            self.bit_rate = par.bit_rate as i32;
        } else if self.opt.bit_rate > 0 {
            self.bit_rate = self.opt.bit_rate;
        } else {
            self.bit_rate = match self.fbw_channels {
                1 => 96_000,
                2 => 192_000,
                3 => 320_000,
                4 => 384_000,
                _ => 448_000,
            };
        }

        let mut best_br = 0i32;
        let mut best_code = 0usize;
        let mut best_diff = i64::MAX;
        for (i, &br_kbps) in BITRATE_TAB.iter().enumerate() {
            let br = br_kbps * 1000;
            let diff = (br as i64 - self.bit_rate as i64).abs();
            if diff < best_diff {
                best_br = br;
                best_code = i;
                best_diff = diff;
            }
            if best_diff == 0 {
                break;
            }
        }
        self.bit_rate = best_br;
        self.frame_size_code = (best_code as i32) << 1;
        self.frame_size_min = 2 * FRAME_SIZE_TAB[self.frame_size_code as usize][sr_code as usize] as i32;
        self.frame_size = self.frame_size_min;

        self.validate_metadata();

        self.rematrixing_enabled = self.opt.stereo_rematrixing
            && self.channel_mode == AC3_CHMODE_STEREO;
        self.cpl_enabled =
            self.opt.channel_coupling != 0 && self.channel_mode >= AC3_CHMODE_STEREO;

        self.allocate_buffers();
        self.set_bandwidth();
        self.bit_alloc_init();

        // CRC inverse values for the two possible frame sizes
        let frame_size_58 = ((self.frame_size >> 2) + (self.frame_size >> 4)) << 1;
        self.crc_inv[0] = pow_poly(CRC16_POLY >> 1, (8 * frame_size_58 - 16) as u32, CRC16_POLY);
        if sr_code == 1 {
            let fs58 = (((self.frame_size + 2) >> 2) + ((self.frame_size + 2) >> 4)) << 1;
            self.crc_inv[1] = pow_poly(CRC16_POLY >> 1, (8 * fs58 - 16) as u32, CRC16_POLY);
        }

        self.fifo = vec![Vec::new(); self.channels];
        self.queue.clear();
        self.flushed = false;
        self.total_samples = 0;
        self.frame_index = 0;
        self.bits_written = 0;
        self.samples_written = 0;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(frame) => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                if self.channels == 0 {
                    return Err(AVERROR_EINVAL);
                }
                self.read_frame_into_fifo(frame)
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        let frame_samples = AC3_BLOCK_SIZE * self.num_blocks;
        if self.fifo_len() >= frame_samples {
            return self.push_packet_from_fifo();
        }
        if self.flushed {
            // Upstream (AudioFrameQueue with initial_padding = 256) emits
            // ceil((samples + 256) / frame_size) frames: the last frame(s)
            // carry the MDCT delay and are zero padded.
            let target = if self.total_samples == 0 {
                0
            } else {
                (self.total_samples + AC3_BLOCK_SIZE as u64 + frame_samples as u64 - 1)
                    / frame_samples as u64
            };
            if self.frame_index < target {
                for f in self.fifo.iter_mut() {
                    f.resize(frame_samples, 0.0);
                }
                return self.push_packet_from_fifo();
            }
            return Err(AVERROR_EOF);
        }
        Err(AVERROR_EAGAIN)
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AC3
    }

    fn name(&self) -> &'static str {
        "ac3"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponent_grouping_matches_upstream_init() {
        // exponent_group_tab[0][expstr][i] = (i + grpsize - 4) / grpsize
        assert_eq!(exponent_group(false, EXP_D15, 256), (256 + 3 - 4) / 3);
        assert_eq!(exponent_group(false, EXP_D25, 256), (256 + 6 - 4) / 6);
        assert_eq!(exponent_group(false, EXP_D45, 256), (256 + 12 - 4) / 12);
        assert_eq!(exponent_group(true, EXP_D15, 256), 256 / 3);
        // LFE special case
        assert_eq!(exponent_group(false, EXP_D15, 7), 2);
        assert_eq!(exponent_group(true, EXP_D15, 7), 0);
    }

    #[test]
    fn crc_poly_roundtrip() {
        // mul_poly by 1 is identity; pow_poly(a, 1) == a
        assert_eq!(mul_poly(1, 0x1234, CRC16_POLY), 0x1234);
        assert_eq!(pow_poly(CRC16_POLY >> 1, 1, CRC16_POLY), CRC16_POLY >> 1);
    }

    #[test]
    fn clip_uintp2_matches_c() {
        assert_eq!(av_clip_uintp2(63, 6), 63);
        assert_eq!(av_clip_uintp2(64, 6), 63);
        assert_eq!(av_clip_uintp2(1000, 6), 63);
        assert_eq!(av_clip_uintp2(-1, 6), 0);
        assert_eq!(av_clip_uintp2(-64, 6), 0);
    }
}

