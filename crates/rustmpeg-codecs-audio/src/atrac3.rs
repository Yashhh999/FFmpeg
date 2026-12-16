//! ATRAC3 decoder (`libavcodec/atrac3.c` + `libavcodec/atrac.c`), clean-room port.
//!
//! Scope: ATRAC3 (codec id 425) with 1..=8 channels, both `SINGLE` and
//! `JOINT_STEREO` coding modes and both extradata flavors (14-byte RIFF/WAV
//! form and 12/10-byte RealMedia form, including the RM byte descrambling for
//! 4-byte-aligned packets). The decoder is sample-rate independent: the QMF
//! bank and the MDCT have no rate-dependent constants, 44.1 kHz is the only
//! rate covered by the oracle fixtures. ATRAC3AL is a separate codec id
//! (`atrac3al_decode_frame` upstream) and is not handled by this module.
//!
//! One packet decodes to exactly one frame of 1024 samples per channel. C
//! returns `block_align` as consumed bytes and lets the framework re-feed the
//! remainder of a larger packet; this port instead decodes the first
//! `block_align` bytes of the packet and ignores the rest (the `Decoder`
//! trait has no consumed-bytes channel).
//!
//! Oracle coverage is limited to what exists in the public sample corpus:
//! `fate-suite.ffmpeg.org/atrac3` only ships 44.1 kHz stereo WAVs (all three
//! are used, covering joint stereo with block_align 192 and single-channel
//! mode with block_align 304/384). The mono and 4/6/8-channel layouts are
//! implemented after the C code but have no reference samples; there is no
//! ATRAC3 encoder to synthesize them.
//!
//! Bit-exactness: FFmpeg's ATRAC3 decoder is floating point (FLTP output,
//! `AV_TX_FLOAT_MDCT`). All stages here keep the C operation order in f32
//! (QMF accumulation, gain compensation, joint-stereo matrixing and
//! weighting, windowing); the 512-point IMDCT is the one stage evaluated as a
//! direct f64 cosine sum instead of the FFT-based `av_tx` transform, so the
//! output differs from the oracle by a small rounding error (max error
//! ~1.2e-7 on the FATE fixtures; `tests/oracle_atrac3.rs` asserts < 1e-6).

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const MIN_CHANNELS: usize = 1;
const MAX_CHANNELS: usize = 8;
const MAX_JS_PAIRS: usize = MAX_CHANNELS / 2;

/// `JOINT_STEREO` coding mode marker from extradata.
const JOINT_STEREO: i32 = 0x12;
/// `SINGLE` (independent channels) coding mode marker from extradata.
const SINGLE: i32 = 0x2;

const SAMPLES_PER_FRAME: usize = 1024;
const MDCT_SIZE: usize = 512;
const ATRAC3_VLC_BITS: usize = 8;

/// `AVERROR(EINVAL)` as used by `atrac3_decode_init`.
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// atrac3data.h
// ---------------------------------------------------------------------------

/// `atrac3_hufftabs`: pairs `{symbol, length}`; symbols carry a -31 offset.
const ATRAC3_HUFFTABS: [[i8; 2]; 139] = [
    // Spectral coefficient 1 - 9 entries
    [31, 1],
    [32, 3],
    [33, 3],
    [34, 4],
    [35, 4],
    [36, 5],
    [37, 5],
    [38, 5],
    [39, 5],
    // Spectral coefficient 2 - 5 entries
    [31, 1],
    [32, 3],
    [30, 3],
    [33, 3],
    [29, 3],
    // Spectral coefficient 3 - 7 entries
    [31, 1],
    [32, 3],
    [30, 3],
    [33, 4],
    [29, 4],
    [34, 4],
    [28, 4],
    // Spectral coefficient 4 - 9 entries
    [31, 1],
    [32, 3],
    [30, 3],
    [33, 4],
    [29, 4],
    [34, 5],
    [28, 5],
    [35, 5],
    [27, 5],
    // Spectral coefficient 5 - 15 entries
    [31, 2],
    [32, 3],
    [30, 3],
    [33, 4],
    [29, 4],
    [34, 4],
    [28, 4],
    [38, 4],
    [24, 4],
    [35, 5],
    [27, 5],
    [36, 6],
    [26, 6],
    [37, 6],
    [25, 6],
    // Spectral coefficient 6 - 31 entries
    [31, 3],
    [32, 4],
    [30, 4],
    [33, 4],
    [29, 4],
    [34, 4],
    [28, 4],
    [46, 4],
    [16, 4],
    [35, 5],
    [27, 5],
    [36, 5],
    [26, 5],
    [37, 5],
    [25, 5],
    [38, 6],
    [24, 6],
    [39, 6],
    [23, 6],
    [40, 6],
    [22, 6],
    [41, 6],
    [21, 6],
    [42, 7],
    [20, 7],
    [43, 7],
    [19, 7],
    [44, 7],
    [18, 7],
    [45, 7],
    [17, 7],
    // Spectral coefficient 7 - 63 entries
    [31, 3],
    [62, 4],
    [0, 4],
    [32, 5],
    [30, 5],
    [33, 5],
    [29, 5],
    [34, 5],
    [28, 5],
    [35, 5],
    [27, 5],
    [36, 5],
    [26, 5],
    [37, 6],
    [25, 6],
    [38, 6],
    [24, 6],
    [39, 6],
    [23, 6],
    [40, 6],
    [22, 6],
    [41, 6],
    [21, 6],
    [42, 6],
    [20, 6],
    [43, 6],
    [19, 6],
    [44, 6],
    [18, 6],
    [45, 7],
    [17, 7],
    [46, 7],
    [16, 7],
    [47, 7],
    [15, 7],
    [48, 7],
    [14, 7],
    [49, 7],
    [13, 7],
    [50, 7],
    [12, 7],
    [51, 7],
    [11, 7],
    [52, 8],
    [10, 8],
    [53, 8],
    [9, 8],
    [54, 8],
    [8, 8],
    [55, 8],
    [7, 8],
    [56, 8],
    [6, 8],
    [57, 8],
    [5, 8],
    [58, 8],
    [4, 8],
    [59, 8],
    [3, 8],
    [60, 8],
    [2, 8],
    [61, 8],
    [1, 8],
];

const HUFF_TAB_SIZES: [usize; 7] = [9, 5, 7, 9, 15, 31, 63];

const CLC_LENGTH_TAB: [i32; 8] = [0, 4, 3, 3, 4, 4, 5, 6];
const MANTISSA_CLC_TAB: [i32; 4] = [0, 1, -2, -1];
const MANTISSA_VLC_TAB: [i32; 18] = [0, 0, 0, 1, 0, -1, 1, 0, -1, 0, 1, 1, 1, -1, -1, 1, -1, -1];

/// `inv_max_quant` (double literals rounded to float, as the C initializer does).
const INV_MAX_QUANT: [f32; 8] = [
    0.0,
    (1.0f64 / 1.5) as f32,
    (1.0f64 / 2.5) as f32,
    (1.0f64 / 3.5) as f32,
    (1.0f64 / 4.5) as f32,
    (1.0f64 / 7.5) as f32,
    (1.0f64 / 15.5) as f32,
    (1.0f64 / 31.5) as f32,
];

const SUBBAND_TAB: [usize; 33] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 288, 320,
    352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 896, 1024,
];

const MATRIX_COEFFS: [f32; 8] = [0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0];

// ---------------------------------------------------------------------------
// atrac.c tables
// ---------------------------------------------------------------------------

/// `qmf_48tap_half`.
const QMF_48TAP_HALF: [f32; 24] = [
    -0.00001461907,
    -0.00009205479,
    -0.000056157569,
    0.00030117269,
    0.0002422519,
    -0.00085293897,
    -0.0005205574,
    0.0020340169,
    0.00078333891,
    -0.0042153862,
    -0.00075614988,
    0.0078402944,
    -0.000061169922,
    -0.01344162,
    0.0024626821,
    0.021736089,
    -0.007801671,
    -0.034090221,
    0.01880949,
    0.054326009,
    -0.043596379,
    -0.099384367,
    0.13207909,
    0.46424159,
];

// ---------------------------------------------------------------------------
// VLC
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct VlcEntry {
    symbol: i32,
    len: u8,
}

impl VlcEntry {
    const INVALID: VlcEntry = VlcEntry { symbol: 0, len: 0 };
}

/// One of the seven spectral-coefficient VLC tables, flattened into an 8-bit
/// lookup (upstream: `ff_vlc_init_from_lengths` + `get_vlc2` with
/// `ATRAC3_VLC_BITS`). All codes are at most 8 bits long, so the single-level
/// table is exact.
#[derive(Clone, Copy)]
struct AtracVlc {
    lut: [VlcEntry; 1 << ATRAC3_VLC_BITS],
}

impl AtracVlc {
    const EMPTY: AtracVlc = AtracVlc {
        lut: [VlcEntry::INVALID; 1 << ATRAC3_VLC_BITS],
    };

    /// Rebuild the canonical codes exactly like `ff_vlc_init_from_lengths`:
    /// codes are assigned in table order, MSB-first, `code += 1 << (32 - len)`.
    fn new(entries: &[[i8; 2]]) -> Self {
        let mut v = AtracVlc::EMPTY;
        let mut code: u64 = 0;
        for e in entries {
            let len = e[1];
            if len <= 0 {
                continue;
            }
            let len = len as usize;
            let symbol = i32::from(e[0]) - 31;
            let msb = (code >> (32 - len)) as usize;
            let step = 1usize << (ATRAC3_VLC_BITS - len);
            for k in 0..step {
                v.lut[(msb << (ATRAC3_VLC_BITS - len)) | k] = VlcEntry {
                    symbol,
                    len: len as u8,
                };
            }
            code += 1u64 << (32 - len);
        }
        v
    }

    /// `get_vlc2(gb, table, ATRAC3_VLC_BITS, 1)`.
    fn get_vlc2(&self, gb: &mut GetBitContext) -> i32 {
        let e = self.lut[gb.show_bits(ATRAC3_VLC_BITS as i32) as usize];
        if e.len == 0 {
            return -1;
        }
        gb.skip_bits(i32::from(e.len));
        e.symbol
    }
}

fn build_vlcs() -> [AtracVlc; 7] {
    let mut out = [AtracVlc::EMPTY; 7];
    let mut pos = 0usize;
    for (i, o) in out.iter_mut().enumerate() {
        let n = HUFF_TAB_SIZES[i];
        *o = AtracVlc::new(&ATRAC3_HUFFTABS[pos..pos + n]);
        pos += n;
    }
    out
}

// ---------------------------------------------------------------------------
// Gain control (atrac.h / atrac.c)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct GainInfo {
    num_points: usize,
    lev_code: [i32; 7],
    loc_code: [i32; 7],
}

#[derive(Clone, Copy, Default)]
struct GainBlock {
    g_block: [GainInfo; 4],
}

/// `AtracGCContext` for ATRAC3: `id2exp_offset = 4`, `loc_scale = 3`.
struct GainCtx {
    gain_tab1: [f32; 16],
    gain_tab2: [f32; 31],
    id2exp_offset: i32,
    loc_scale: i32,
    loc_size: usize,
}

impl GainCtx {
    fn new(id2exp_offset: i32, loc_scale: i32) -> Self {
        let mut gain_tab1 = [0f32; 16];
        let mut gain_tab2 = [0f32; 31];
        let loc_size = 1usize << loc_scale;
        for (i, g) in gain_tab1.iter_mut().enumerate() {
            *g = 2.0f64.powi(id2exp_offset - i as i32) as f32;
        }
        for (i, g) in gain_tab2.iter_mut().enumerate() {
            let idx = i as i32 - 15;
            *g = 2.0f64.powf(-1.0 / loc_size as f64 * idx as f64) as f32;
        }
        GainCtx {
            gain_tab1,
            gain_tab2,
            id2exp_offset,
            loc_scale,
            loc_size,
        }
    }
}

/// `ff_atrac_gain_compensation`: applies the gain envelope and overlaps with
/// the previous IMDCT half. `input` is the 512-sample IMDCT result, `prev` the
/// 256-sample overlap buffer (updated with the second half of `input`).
fn gain_compensation(
    gctx: &GainCtx,
    input: &[f32],
    prev: &mut [f32],
    gc_now: &GainInfo,
    gc_next: &GainInfo,
    num_samples: usize,
    out: &mut [f32],
) {
    let gc_scale = if gc_next.num_points != 0 {
        gctx.gain_tab1[gc_next.lev_code[0] as usize]
    } else {
        1.0
    };

    if gc_now.num_points == 0 {
        for pos in 0..num_samples {
            out[pos] = input[pos] * gc_scale + prev[pos];
        }
    } else {
        let mut pos = 0usize;
        for i in 0..gc_now.num_points {
            let lastpos = (gc_now.loc_code[i] as usize) << gctx.loc_scale;
            let mut lev = gctx.gain_tab1[gc_now.lev_code[i] as usize];
            let next_lev = if i + 1 < gc_now.num_points {
                gc_now.lev_code[i + 1]
            } else {
                gctx.id2exp_offset
            };
            let gain_inc = gctx.gain_tab2[(next_lev - gc_now.lev_code[i] + 15) as usize];

            // Constant gain level and overlap.
            let end = lastpos.min(num_samples);
            while pos < end {
                out[pos] = (input[pos] * gc_scale + prev[pos]) * lev;
                pos += 1;
            }
            // Interpolate between the two gain levels.
            let end = (lastpos + gctx.loc_size).min(num_samples);
            while pos < end {
                out[pos] = (input[pos] * gc_scale + prev[pos]) * lev;
                lev *= gain_inc;
                pos += 1;
            }
        }
        for pos in pos..num_samples {
            out[pos] = input[pos] * gc_scale + prev[pos];
        }
    }

    // Copy the overlapping part into the delay buffer.
    prev.copy_from_slice(&input[num_samples..2 * num_samples]);
}

// ---------------------------------------------------------------------------
// MDCT / IMDCT
// ---------------------------------------------------------------------------

/// `init_imdct_window`: the 512-point ATRAC3 window.
fn mdct_window() -> [f32; MDCT_SIZE] {
    let mut w = [0f32; MDCT_SIZE];
    let pi = std::f64::consts::PI;
    let mut j = 255usize;
    for i in 0..128usize {
        let wi = (((i as f64 + 0.5) / 256.0 - 0.5) * pi).sin() as f32 + 1.0;
        let wj = (((j as f64 + 0.5) / 256.0 - 0.5) * pi).sin() as f32 + 1.0;
        let sum = wi * wi + wj * wj;
        let ww = 0.5f32 * sum;
        w[i] = wi / ww;
        w[MDCT_SIZE - 1 - i] = wi / ww;
        w[j] = wj / ww;
        w[MDCT_SIZE - 1 - j] = wj / ww;
        j -= 1;
    }
    w
}

/// Direct f64 half-IMDCT with the `av_tx` FLOAT MDCT layout: `n` input
/// coefficients produce `n` output samples (`out[..n/2]` from the cosine
/// term, `out[n/2..]` from the negated sine term).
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
                sd += f64::from(x) * (a * i_d).cos();
                su += f64::from(x) * (a * i_u).cos();
            }
        }
        out[i] = (sd * scale) as f32;
        out[half + i] = (-su * scale) as f32;
    }
}

/// `AV_TX_FULL_IMDCT` for a 256-coefficient MDCT: the half transform fills the
/// middle and the outer quarters are mirrored (`ff_tx_mdct_inv_full`).
fn imdct_full_256(input: &[f32; 256], output: &mut [f32; MDCT_SIZE], scale: f64) {
    let mut half = [0f32; 256];
    imdct_half(input, &mut half, scale);
    output[128..384].copy_from_slice(&half);
    for i in 0..128 {
        output[i] = -output[256 - 1 - i];
        output[MDCT_SIZE - 1 - i] = output[256 + i];
    }
}

/// `imlt`: one 512-point IMDCT with the odd-band pre-reversal and windowing.
fn imlt(
    window: &[f32; MDCT_SIZE],
    input: &mut [f32],
    output: &mut [f32; MDCT_SIZE],
    odd_band: bool,
) {
    if odd_band {
        for i in 0..128 {
            input.swap(i, 255 - i);
        }
    }
    let mut spec = [0f32; 256];
    spec.copy_from_slice(&input[..256]);
    imdct_full_256(&spec, output, 1.0 / 32768.0);
    for (o, w) in output.iter_mut().zip(window.iter()) {
        *o *= w;
    }
}

// ---------------------------------------------------------------------------
// QMF synthesis (atrac.c)
// ---------------------------------------------------------------------------

/// `ff_atrac_iqmf`: 48-tap polyphase synthesis filter with a 46-sample delay
/// line. Ported with the C accumulation order (f32).
fn iqmf(
    inlo: &[f32],
    inhi: &[f32],
    n_in: usize,
    delay: &mut [f32; 46],
    qmf_window: &[f32; 48],
) -> Vec<f32> {
    let mut temp = vec![0f32; 46 + 2 * n_in];
    temp[..46].copy_from_slice(delay);

    let mut i = 0usize;
    while i < n_in {
        temp[46 + 2 * i] = inlo[i] + inhi[i];
        temp[46 + 2 * i + 1] = inlo[i] - inhi[i];
        temp[46 + 2 * i + 2] = inlo[i + 1] + inhi[i + 1];
        temp[46 + 2 * i + 3] = inlo[i + 1] - inhi[i + 1];
        i += 2;
    }

    let mut out = vec![0f32; 2 * n_in];
    let mut p1 = 0usize;
    let mut o = 0usize;
    for _ in 0..n_in {
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut k = 0usize;
        while k < 48 {
            s1 += temp[p1 + k] * qmf_window[k];
            s2 += temp[p1 + k + 1] * qmf_window[k + 1];
            k += 2;
        }
        out[o] = s2;
        out[o + 1] = s1;
        p1 += 2;
        o += 2;
    }

    delay.copy_from_slice(&temp[n_in * 2..n_in * 2 + 46]);
    out
}

// ---------------------------------------------------------------------------
// Spectral / tonal decoding
// ---------------------------------------------------------------------------

/// `read_quant_spectral_coeffs`.
fn read_quant_spectral_coeffs(
    gb: &mut GetBitContext,
    selector: usize,
    coding_flag: bool,
    mantissas: &mut [i32],
    num_codes: usize,
    vlcs: &[AtracVlc; 7],
) {
    let num_codes = if selector == 1 {
        num_codes / 2
    } else {
        num_codes
    };

    if coding_flag {
        // Constant length coding.
        let num_bits = CLC_LENGTH_TAB[selector];
        if selector > 1 {
            for m in mantissas.iter_mut().take(num_codes) {
                *m = if num_bits != 0 {
                    gb.get_sbits(num_bits)
                } else {
                    0
                };
            }
        } else {
            for i in 0..num_codes {
                let code = if num_bits != 0 {
                    gb.get_bits(num_bits) as usize
                } else {
                    0
                };
                mantissas[i * 2] = MANTISSA_CLC_TAB[code >> 2];
                mantissas[i * 2 + 1] = MANTISSA_CLC_TAB[code & 3];
            }
        }
    } else if selector != 1 {
        // Variable length coding.
        for m in mantissas.iter_mut().take(num_codes) {
            *m = vlcs[selector - 1].get_vlc2(gb);
        }
    } else {
        for i in 0..num_codes {
            let huff_symb = vlcs[0].get_vlc2(gb);
            // The C code indexes mantissa_vlc_tab with the signed symbol; the
            // table-0 alphabet is exactly 0..8, so a negative value can only
            // come from a broken bitstream (C would read out of bounds).
            let idx = huff_symb.clamp(0, 8) as usize * 2;
            mantissas[i * 2] = MANTISSA_VLC_TAB[idx];
            mantissas[i * 2 + 1] = MANTISSA_VLC_TAB[idx + 1];
        }
    }
}

/// `decode_spectrum`: restores the quantized band spectrum, returns the number
/// of coded subbands.
fn decode_spectrum(
    gb: &mut GetBitContext,
    output: &mut [f32; SAMPLES_PER_FRAME],
    vlcs: &[AtracVlc; 7],
    sf_table: &[f32; 64],
) -> usize {
    let num_subbands = gb.get_bits(5) as usize;
    let coding_mode = gb.get_bits1() != 0;

    let mut subband_vlc_index = [0usize; 32];
    let mut sf_index = [0usize; 32];
    for i in 0..=num_subbands {
        subband_vlc_index[i] = gb.get_bits(3) as usize;
    }
    for i in 0..=num_subbands {
        if subband_vlc_index[i] != 0 {
            sf_index[i] = gb.get_bits(6) as usize;
        }
    }

    let mut mantissas = [0i32; 128];
    for i in 0..=num_subbands {
        let first = SUBBAND_TAB[i];
        let last = SUBBAND_TAB[i + 1];
        if subband_vlc_index[i] != 0 {
            read_quant_spectral_coeffs(
                gb,
                subband_vlc_index[i],
                coding_mode,
                &mut mantissas,
                last - first,
                vlcs,
            );
            let scale_factor = sf_table[sf_index[i]] * INV_MAX_QUANT[subband_vlc_index[i]];
            for (j, out) in output[first..last].iter_mut().enumerate() {
                *out = mantissas[j] as f32 * scale_factor;
            }
        } else {
            output[first..last].fill(0.0);
        }
    }

    // Clear the subbands that were not coded.
    let first = SUBBAND_TAB[num_subbands + 1];
    output[first..].fill(0.0);
    num_subbands
}

#[derive(Clone, Copy, Default)]
struct TonalComponent {
    pos: usize,
    num_coefs: usize,
    coef: [f32; 8],
}

/// `decode_tonal_components`: restores the quantized tonal components.
fn decode_tonal_components(
    gb: &mut GetBitContext,
    components: &mut [TonalComponent; 64],
    num_bands: usize,
    vlcs: &[AtracVlc; 7],
    sf_table: &[f32; 64],
) -> Result<usize, i32> {
    let nb_components = gb.get_bits(5) as usize;
    if nb_components == 0 {
        return Ok(0);
    }

    let coding_mode_selector = gb.get_bits(2) as usize;
    if coding_mode_selector == 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut coding_mode = coding_mode_selector & 1 != 0;

    let mut component_count = 0usize;
    let mut band_flags = [0u32; 4];
    let mut mantissa = [0i32; 8];

    for _ in 0..nb_components {
        for b in 0..=num_bands {
            band_flags[b] = gb.get_bits1();
        }

        let coded_values_per_component = gb.get_bits(3) as usize;

        let quant_step_index = gb.get_bits(3) as usize;
        if quant_step_index <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        if coding_mode_selector == 3 {
            coding_mode = gb.get_bits1() != 0;
        }

        for b in 0..(num_bands + 1) * 4 {
            if band_flags[b >> 2] == 0 {
                continue;
            }

            let coded_components = gb.get_bits(3) as usize;
            for _ in 0..coded_components {
                let sf_index = gb.get_bits(6) as usize;
                if component_count >= 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pos = b * 64 + gb.get_bits(6) as usize;

                let max_coded_values = SAMPLES_PER_FRAME - pos;
                let coded_values = (coded_values_per_component + 1).min(max_coded_values);

                let scale_factor = sf_table[sf_index] * INV_MAX_QUANT[quant_step_index];

                read_quant_spectral_coeffs(
                    gb,
                    quant_step_index,
                    coding_mode,
                    &mut mantissa,
                    coded_values,
                    vlcs,
                );

                let cmp = &mut components[component_count];
                cmp.pos = pos;
                cmp.num_coefs = coded_values;
                for m in 0..coded_values {
                    cmp.coef[m] = mantissa[m] as f32 * scale_factor;
                }
                component_count += 1;
            }
        }
    }

    Ok(component_count)
}

/// `decode_gain_control`: decodes the gain envelope of the coded bands.
fn decode_gain_control(
    gb: &mut GetBitContext,
    block: &mut GainBlock,
    num_bands: usize,
) -> Result<(), i32> {
    let mut b = 0usize;
    while b <= num_bands {
        let gain = &mut block.g_block[b];
        gain.num_points = gb.get_bits(3) as usize;
        for j in 0..gain.num_points {
            gain.lev_code[j] = gb.get_bits(4) as i32;
            gain.loc_code[j] = gb.get_bits(5) as i32;
            if j > 0 && gain.loc_code[j] <= gain.loc_code[j - 1] {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        b += 1;
    }

    // Clear the unused blocks.
    for gain in block.g_block.iter_mut().skip(b) {
        gain.num_points = 0;
    }

    Ok(())
}

/// `add_tonal_components`: merges the tonal components into the spectrum and
/// returns the position after the last tonal coefficient (-1 if none).
fn add_tonal_components(
    spectrum: &mut [f32; SAMPLES_PER_FRAME],
    num_components: usize,
    components: &[TonalComponent; 64],
) -> i32 {
    let mut last_pos: i32 = -1;
    for cmp in components.iter().take(num_components) {
        last_pos = last_pos.max((cmp.pos + cmp.num_coefs) as i32);
        for j in 0..cmp.num_coefs {
            spectrum[cmp.pos + j] += cmp.coef[j];
        }
    }
    last_pos
}

// ---------------------------------------------------------------------------
// Joint stereo
// ---------------------------------------------------------------------------

/// `INTERPOLATE`: the C macro expands with a double 0.125, so the whole
/// expression is evaluated in double and rounded once on assignment.
fn interpolate(old: f32, new: f32, nsample: usize) -> f64 {
    f64::from(old) + nsample as f64 * 0.125 * (f64::from(new) - f64::from(old))
}

/// `reverse_matrixing`: mid/side and intensity-stereo reconstruction.
fn reverse_matrixing(su1: &mut [f32], su2: &mut [f32], prev_code: &[i32; 4], curr_code: &[i32; 4]) {
    for (i, band) in (0..4 * 256).step_by(256).enumerate() {
        let s1 = prev_code[i] as usize;
        let s2 = curr_code[i] as usize;
        let mut nsample = band;

        if s1 != s2 {
            // Selector changed: interpolate over the first eight samples.
            let mc1_l = MATRIX_COEFFS[s1 * 2];
            let mc1_r = MATRIX_COEFFS[s1 * 2 + 1];
            let mc2_l = MATRIX_COEFFS[s2 * 2];
            let mc2_r = MATRIX_COEFFS[s2 * 2 + 1];
            while nsample < band + 8 {
                let c1 = su1[nsample];
                let c2 = su2[nsample];
                let c2 = (f64::from(c1) * interpolate(mc1_l, mc2_l, nsample - band)
                    + f64::from(c2) * interpolate(mc1_r, mc2_r, nsample - band))
                    as f32;
                su1[nsample] = c2;
                su2[nsample] = (f64::from(c1) * 2.0 - f64::from(c2)) as f32;
                nsample += 1;
            }
        }

        match s2 {
            0 => {
                // M/S decoding
                while nsample < band + 256 {
                    let c1 = su1[nsample];
                    let c2 = su2[nsample];
                    su1[nsample] = c2 * 2.0;
                    su2[nsample] = (c1 - c2) * 2.0;
                    nsample += 1;
                }
            }
            1 => {
                while nsample < band + 256 {
                    let c1 = su1[nsample];
                    let c2 = su2[nsample];
                    su1[nsample] = (c1 + c2) * 2.0;
                    su2[nsample] = c2 * -2.0;
                    nsample += 1;
                }
            }
            _ => {
                // 2 and 3: plain sum/difference
                while nsample < band + 256 {
                    let c1 = su1[nsample];
                    let c2 = su2[nsample];
                    su1[nsample] = c1 + c2;
                    su2[nsample] = c1 - c2;
                    nsample += 1;
                }
            }
        }
    }
}

/// `get_channel_weights`.
fn get_channel_weights(index: i32, flag: bool, ch: &mut [f32; 2]) {
    if index == 7 {
        ch[0] = 1.0;
        ch[1] = 1.0;
    } else {
        let c0 = (f64::from(index & 7) / 7.0) as f32;
        ch[0] = c0;
        ch[1] = (2.0f64 - f64::from(c0 * c0)).sqrt() as f32;
        if flag {
            ch.swap(0, 1);
        }
    }
}

/// `channel_weighting`.
fn channel_weighting(su1: &mut [f32], su2: &mut [f32], p3: &[i32; 6]) {
    if p3[1] != 7 || p3[3] != 7 {
        let mut w = [[0f32; 2]; 2];
        get_channel_weights(p3[1], p3[0] != 0, &mut w[0]);
        get_channel_weights(p3[3], p3[2] != 0, &mut w[1]);

        for band in (256..4 * 256).step_by(256) {
            let mut nsample = band;
            while nsample < band + 8 {
                su1[nsample] = (f64::from(su1[nsample])
                    * interpolate(w[0][0], w[0][1], nsample - band))
                    as f32;
                su2[nsample] = (f64::from(su2[nsample])
                    * interpolate(w[1][0], w[1][1], nsample - band))
                    as f32;
                nsample += 1;
            }
            while nsample < band + 256 {
                su1[nsample] *= w[1][0];
                su2[nsample] *= w[1][1];
                nsample += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Channel units
// ---------------------------------------------------------------------------

struct ChannelUnit {
    bands_coded: usize,
    num_components: usize,
    prev_frame: [f32; SAMPLES_PER_FRAME],
    gc_blk_switch: usize,
    components: [TonalComponent; 64],
    gain_block: [GainBlock; 2],
    spectrum: [f32; SAMPLES_PER_FRAME],
    /// Upstream declares 1024 samples; only the first 512 are written by the
    /// IMDCT and read by the gain compensation / overlap stage.
    imdct_buf: [f32; MDCT_SIZE],
    delay_buf1: [f32; 46],
    delay_buf2: [f32; 46],
    delay_buf3: [f32; 46],
}

impl ChannelUnit {
    fn new() -> Self {
        ChannelUnit {
            bands_coded: 0,
            num_components: 0,
            prev_frame: [0.0; SAMPLES_PER_FRAME],
            gc_blk_switch: 0,
            components: [TonalComponent::default(); 64],
            gain_block: [GainBlock::default(); 2],
            spectrum: [0.0; SAMPLES_PER_FRAME],
            imdct_buf: [0.0; MDCT_SIZE],
            delay_buf1: [0.0; 46],
            delay_buf2: [0.0; 46],
            delay_buf3: [0.0; 46],
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// ATRAC3 decoder.
pub struct Atrac3Decoder {
    channels: usize,
    sample_rate: i32,
    block_align: usize,
    coding_mode: i32,
    scrambled_stream: bool,
    units: Vec<ChannelUnit>,
    matrix_coeff_index_prev: [[i32; 4]; MAX_JS_PAIRS],
    matrix_coeff_index_now: [[i32; 4]; MAX_JS_PAIRS],
    matrix_coeff_index_next: [[i32; 4]; MAX_JS_PAIRS],
    weighting_delay: [[i32; 6]; MAX_JS_PAIRS],
    mdct_window: [f32; MDCT_SIZE],
    qmf_window: [f32; 48],
    sf_table: [f32; 64],
    gainc_ctx: GainCtx,
    vlcs: [AtracVlc; 7],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Atrac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Atrac3Decoder {
    #[must_use]
    pub fn new() -> Self {
        // atrac.c: ff_atrac_generate_tables
        let mut sf_table = [0f32; 64];
        for (i, s) in sf_table.iter_mut().enumerate() {
            *s = 2.0f64.powf((i as f64 - 15.0) / 3.0) as f32;
        }
        let mut qmf_window = [0f32; 48];
        for i in 0..24 {
            let s = QMF_48TAP_HALF[i] * 2.0;
            qmf_window[i] = s;
            qmf_window[47 - i] = s;
        }
        Atrac3Decoder {
            channels: 0,
            sample_rate: 0,
            block_align: 0,
            coding_mode: 0,
            scrambled_stream: false,
            units: Vec::new(),
            matrix_coeff_index_prev: [[3; 4]; MAX_JS_PAIRS],
            matrix_coeff_index_now: [[3; 4]; MAX_JS_PAIRS],
            matrix_coeff_index_next: [[3; 4]; MAX_JS_PAIRS],
            weighting_delay: [[0, 7, 0, 7, 0, 7]; MAX_JS_PAIRS],
            mdct_window: mdct_window(),
            qmf_window,
            sf_table,
            gainc_ctx: GainCtx::new(4, 3),
            vlcs: build_vlcs(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn decode_channel_sound_unit(
        &mut self,
        gb: &mut GetBitContext,
        channel: usize,
        output: &mut [f32; SAMPLES_PER_FRAME],
        channel_num: usize,
        coding_mode: i32,
    ) -> Result<(), i32> {
        let Atrac3Decoder {
            units,
            mdct_window,
            sf_table,
            gainc_ctx,
            vlcs,
            ..
        } = self;
        let snd = &mut units[channel];

        if coding_mode == JOINT_STEREO && channel_num % 2 == 1 {
            if gb.get_bits(2) != 3 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if gb.get_bits(6) != 0x28 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Number of coded QMF bands.
        snd.bands_coded = gb.get_bits(2) as usize;

        let switch = snd.gc_blk_switch;
        decode_gain_control(gb, &mut snd.gain_block[1 - switch], snd.bands_coded)?;
        let gain1 = snd.gain_block[switch];
        let gain2 = snd.gain_block[1 - switch];

        snd.num_components =
            decode_tonal_components(gb, &mut snd.components, snd.bands_coded, vlcs, sf_table)?;

        let num_subbands = decode_spectrum(gb, &mut snd.spectrum, vlcs, sf_table);

        // Merge the decoded spectrum and tonal components.
        let last_tonal =
            add_tonal_components(&mut snd.spectrum, snd.num_components, &snd.components);

        // Number of used MLT/QMF bands from the amount of coded spectral lines.
        let mut num_bands = (SUBBAND_TAB[num_subbands + 1] - 1) >> 8;
        if last_tonal >= 0 {
            num_bands = num_bands.max((last_tonal as usize + 256) >> 8);
        }

        // Reconstruct time domain samples.
        for band in 0..4 {
            if band <= num_bands {
                imlt(
                    mdct_window,
                    &mut snd.spectrum[band * 256..(band + 1) * 256],
                    &mut snd.imdct_buf,
                    band & 1 != 0,
                );
            } else {
                snd.imdct_buf.fill(0.0);
            }

            gain_compensation(
                gainc_ctx,
                &snd.imdct_buf,
                &mut snd.prev_frame[band * 256..(band + 1) * 256],
                &gain1.g_block[band],
                &gain2.g_block[band],
                256,
                &mut output[band * 256..(band + 1) * 256],
            );
        }

        // Swap the gain control buffers for the next frame.
        snd.gc_blk_switch ^= 1;
        Ok(())
    }

    fn decode_frame(&mut self, databuf: &[u8]) -> Result<Vec<[f32; SAMPLES_PER_FRAME]>, i32> {
        let channels = self.channels;
        let mut out_samples = vec![[0f32; SAMPLES_PER_FRAME]; channels];

        if self.coding_mode == JOINT_STEREO {
            // Channel coupling: sound units come in pairs, multichannel
            // streams interleave the pairs (6ch: 2ch + 2ch + 2ch).
            let js_block_align = (self.block_align / channels) * 2;
            for ch in (0..channels).step_by(2) {
                let js_pair = ch / 2;
                let js_databuf = &databuf[js_pair * js_block_align..(js_pair + 1) * js_block_align];

                let mut gb = GetBitContext::init_get_bits(js_databuf);

                // Decode sound unit 1.
                self.decode_channel_sound_unit(
                    &mut gb,
                    ch,
                    &mut out_samples[ch],
                    ch,
                    JOINT_STEREO,
                )?;

                // The second sound unit is stored in reverse byte order.
                let mut rev = [0u8; 4096];
                let rev = &mut rev[..js_block_align];
                if self.scrambled_stream && js_pair == 0 {
                    // Upstream swaps the two halves in place when the data
                    // already lives in decoded_bytes_buffer.
                    let half = js_block_align / 2;
                    rev[..half].copy_from_slice(&js_databuf[half..]);
                    rev[half..].copy_from_slice(&js_databuf[..half]);
                } else {
                    for (i, r) in rev.iter_mut().enumerate() {
                        *r = js_databuf[js_block_align - 1 - i];
                    }
                }

                // Skip the sync codes (0xF8).
                let mut ptr1 = 0usize;
                let mut i = 4usize;
                while rev[ptr1] == 0xF8 {
                    i += 1;
                    ptr1 += 1;
                    if i >= js_block_align {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }

                // Bitstream reader at the start of the second sound unit.
                let mut gb = GetBitContext::init_get_bits(&rev[ptr1..js_block_align]);

                // Fill the weighting coefficient delay buffer.
                self.weighting_delay[js_pair].copy_within(2..6, 0);
                self.weighting_delay[js_pair][4] = gb.get_bits1() as i32;
                self.weighting_delay[js_pair][5] = gb.get_bits(3) as i32;

                for i in 0..4 {
                    self.matrix_coeff_index_prev[js_pair][i] =
                        self.matrix_coeff_index_now[js_pair][i];
                    self.matrix_coeff_index_now[js_pair][i] =
                        self.matrix_coeff_index_next[js_pair][i];
                    self.matrix_coeff_index_next[js_pair][i] = gb.get_bits(2) as i32;
                }

                // Decode sound unit 2.
                self.decode_channel_sound_unit(
                    &mut gb,
                    ch + 1,
                    &mut out_samples[ch + 1],
                    ch + 1,
                    JOINT_STEREO,
                )?;

                // Reconstruct the channel coefficients.
                let prev = self.matrix_coeff_index_prev[js_pair];
                let now = self.matrix_coeff_index_now[js_pair];
                let (first, rest) = out_samples.split_at_mut(ch + 1);
                reverse_matrixing(&mut first[ch], &mut rest[0], &prev, &now);
                channel_weighting(&mut first[ch], &mut rest[0], &self.weighting_delay[js_pair]);
            }
        } else {
            // Single channels.
            let per_channel = self.block_align / channels;
            for i in 0..channels {
                let mut gb =
                    GetBitContext::init_get_bits(&databuf[i * per_channel..(i + 1) * per_channel]);
                self.decode_channel_sound_unit(
                    &mut gb,
                    i,
                    &mut out_samples[i],
                    i,
                    self.coding_mode,
                )?;
            }
        }

        // Apply the iQMF synthesis filter.
        // Note: ff_atrac_iqmf produces 2*nIn samples, and the calls alias the
        // input/output buffers; the third call reads the full 512-sample
        // halves written by the first two.
        for (i, samples) in out_samples.iter_mut().enumerate() {
            let unit = &mut self.units[i];
            let t = iqmf(
                &samples[..256],
                &samples[256..512],
                256,
                &mut unit.delay_buf1,
                &self.qmf_window,
            );
            samples[..512].copy_from_slice(&t);

            let t = iqmf(
                &samples[768..1024],
                &samples[512..768],
                256,
                &mut unit.delay_buf2,
                &self.qmf_window,
            );
            samples[512..1024].copy_from_slice(&t);

            let t = iqmf(
                &samples[..512],
                &samples[512..1024],
                512,
                &mut unit.delay_buf3,
                &self.qmf_window,
            );
            samples[..1024].copy_from_slice(&t);
        }

        Ok(out_samples)
    }

    /// `decode_bytes`: descrambling of RealMedia ATRAC3 data.
    ///
    /// The C routine derives a rotation offset from the alignment of the input
    /// pointer; `AVPacket` payloads are at least 32-byte aligned inside
    /// FFmpeg, so that offset is always 0 in practice. Safe Rust cannot read
    /// the bytes in front of the slice which the unaligned C path consumes
    /// (technically an out-of-bounds read upstream), hence only the aligned
    /// case is reproduced here.
    fn decode_bytes(input: &[u8], bytes: usize) -> Vec<u8> {
        // av_be2ne32(0x537F6103) in memory order: 53 7f 61 03.
        const SCRAMBLE: [u8; 4] = [0x53, 0x7f, 0x61, 0x03];
        (0..bytes).map(|i| input[i] ^ SCRAMBLE[i & 3]).collect()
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
        if data.len() < self.block_align {
            return Err(AVERROR_INVALIDDATA);
        }
        let data = &data[..self.block_align];

        let descrambled = if self.scrambled_stream {
            Some(Self::decode_bytes(data, self.block_align))
        } else {
            None
        };
        let databuf: &[u8] = descrambled.as_deref().unwrap_or(data);

        let out_samples = self.decode_frame(databuf)?;

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
        frame.nb_samples = SAMPLES_PER_FRAME as i32;
        frame.channels = self.channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.pts = pts;
        frame.time_base = tb;
        for (i, plane) in out_samples.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[i] = bytes.len() as i32;
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for Atrac3Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels < MIN_CHANNELS as i32 || channels > MAX_CHANNELS as i32 {
            return Err(AVERROR_EINVAL);
        }
        let channels = channels as usize;

        let extradata = &par.extradata;
        let coding_mode;
        let scrambled_stream;
        let version;
        let samples_per_frame;
        let delay;

        match extradata.len() {
            14 => {
                // RIFF/WAV extradata.
                let le16 = |o: usize| u16::from_le_bytes([extradata[o], extradata[o + 1]]) as i32;
                let _unknown0 = le16(0); // always 1
                // [2..6]: samples per channel (skipped)
                let coding_mode_flag = le16(6);
                let _dupe = le16(8);
                let frame_factor = le16(10);
                let _unknown12 = le16(12);

                samples_per_frame = SAMPLES_PER_FRAME as i32 * channels as i32;
                version = 4;
                delay = 0x88E;
                coding_mode = if coding_mode_flag != 0 {
                    JOINT_STEREO
                } else {
                    SINGLE
                };
                scrambled_stream = false;

                let ba = par.block_align;
                if ba != 96 * channels as i32 * frame_factor
                    && ba != 152 * channels as i32 * frame_factor
                    && ba != 192 * channels as i32 * frame_factor
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            12 | 10 => {
                // RealMedia extradata.
                let be32 = |o: usize| {
                    u32::from_be_bytes([
                        extradata[o],
                        extradata[o + 1],
                        extradata[o + 2],
                        extradata[o + 3],
                    ]) as i32
                };
                let be16 = |o: usize| u16::from_be_bytes([extradata[o], extradata[o + 1]]) as i32;
                version = be32(0);
                samples_per_frame = be16(4);
                delay = be16(6);
                coding_mode = be16(8);
                scrambled_stream = true;
            }
            _ => return Err(AVERROR_EINVAL),
        }

        // Check the extradata.
        if version != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if samples_per_frame != SAMPLES_PER_FRAME as i32 * channels as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if delay != 0x88E {
            return Err(AVERROR_INVALIDDATA);
        }
        if coding_mode == JOINT_STEREO {
            // Joint stereo channels must be even.
            if channels % 2 == 1 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if coding_mode != SINGLE {
            return Err(AVERROR_INVALIDDATA);
        }

        if par.block_align > 4096 || par.block_align <= 0 {
            return Err(AVERROR_EINVAL);
        }

        self.channels = channels;
        self.sample_rate = if par.sample_rate > 0 {
            par.sample_rate
        } else {
            44100
        };
        self.block_align = par.block_align as usize;
        self.coding_mode = coding_mode;
        self.scrambled_stream = scrambled_stream;
        self.units = (0..channels).map(|_| ChannelUnit::new()).collect();

        // Joint-stereo state.
        for js_pair in 0..MAX_JS_PAIRS {
            self.weighting_delay[js_pair] = [0, 7, 0, 7, 0, 7];
            self.matrix_coeff_index_prev[js_pair] = [3; 4];
            self.matrix_coeff_index_now[js_pair] = [3; 4];
            self.matrix_coeff_index_next[js_pair] = [3; 4];
        }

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
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        // Upstream has no codec-specific flush callback: avcodec_flush_buffers
        // drops queued frames but keeps the decoder state (QMF delay, overlap,
        // joint-stereo history), so this stays a queue reset only.
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ATRAC3
    }

    fn name(&self) -> &'static str {
        "atrac3"
    }
}

// ---------------------------------------------------------------------------
// Small unit tests (parser-independent helpers)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlc_tables_are_complete() {
        let vlcs = build_vlcs();
        for v in &vlcs {
            assert!(v.lut.iter().all(|e| e.len != 0));
        }
        // Table 0 (used by selector 1) has the alphabet 0..=8.
        let mut syms: Vec<i32> = vlcs[0].lut.iter().map(|e| e.symbol).collect();
        syms.sort_unstable();
        syms.dedup();
        assert_eq!(syms, (0..=8).collect::<Vec<_>>());
    }

    #[test]
    fn mdct_window_is_symmetric() {
        let w = mdct_window();
        for i in 0..MDCT_SIZE / 2 {
            assert_eq!(w[i], w[MDCT_SIZE - 1 - i]);
        }
    }

    #[test]
    fn scale_factor_table_matches_definition() {
        let d = Atrac3Decoder::new();
        assert_eq!(d.sf_table[15], 1.0);
        assert!((d.sf_table[18] - 2.0).abs() < 1e-6);
        // Gain tables: id2exp_offset 4 means level code 4 maps to 1.0.
        assert_eq!(d.gainc_ctx.gain_tab1[4], 1.0);
        assert_eq!(d.gainc_ctx.gain_tab2[15], 1.0);
    }
}
