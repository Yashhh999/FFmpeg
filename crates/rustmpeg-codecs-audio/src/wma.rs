//! WMA v1/v2 ("Windows Media Audio") decoder - port of libavcodec
//! `wmadec.c`, `wma.c`, `wma_common.c`, `wma_freqs.c` and `wmadata.h`
//! (release/9.1).
//!
//! Output is `AV_SAMPLE_FMT_FLTP` (one f32 plane per channel), matching
//! upstream `wma_decode_init` (`avctx->sample_fmt = AV_SAMPLE_FMT_FLTP`).
//! The decoder has a delay of `2 * frame_len` samples (upstream
//! `avctx->delay` / `skip_samples`), which is not trimmed here - callers that
//! want the same view as the ffmpeg CLI drop the first `2 * frame_len`
//! samples.
//!
//! Supported: WMA v1 (0x160) and WMA v2 (0x161), 1-2 channels.
//! Unsupported (separate upstream decoders, not part of this module):
//! WMA Pro (`wmapro`), WMA Lossless (`wmalossless`), WMA Voice
//! (`wma_voice`), and more than two channels.

#[path = "wma_tables.rs"]
mod tables;

use tables::*;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_WMAV1, AV_CODEC_ID_WMAV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// wma.h constants
// ---------------------------------------------------------------------------

const BLOCK_MIN_BITS: i32 = 7;
const BLOCK_MAX_BITS: i32 = 11;
const BLOCK_MAX_SIZE: usize = 1 << BLOCK_MAX_BITS;
const BLOCK_NB_SIZES: usize = (BLOCK_MAX_BITS - BLOCK_MIN_BITS + 1) as usize;

const HIGH_BAND_MAX_SIZE: usize = 16;
const NB_LSP_COEFS: usize = 10;
const MAX_CODED_SUPERFRAME_SIZE: usize = 32768;
const MAX_CHANNELS: usize = 2;
const NOISE_TAB_SIZE: usize = 8192;
const LSP_POW_BITS: u32 = 7;

const VLCBITS: u32 = 9;

/// `MIN_CACHE_BITS` in libavcodec/get_bits.h (32-bit cache build).
const MIN_CACHE_BITS: i32 = 25;

/// `M_LOG2_10` from libavutil/mathematics.h.
const M_LOG2_10: f64 = 3.321_928_094_887_362_347_87;

// ---------------------------------------------------------------------------
// VLC decoding (libavcodec/vlc.c table build; get_vlc2 semantics preserved)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct VlcEntry {
    /// Decoded symbol, or subtable offset when `len == 0`.
    value: i32,
    /// Code length; 0 marks a subtable entry.
    len: u8,
    /// Width of the subtable when `len == 0`.
    sub_bits: u8,
}

struct Vlc {
    table: Vec<VlcEntry>,
    bits: u32,
}

impl Vlc {
    /// Build from left-aligned `(code, len, symbol)` triples (the layout
    /// used by `ff_vlc_init_sparse` after `code <<= 32 - len`).
    fn from_aligned(codes: &[(u32, u8, i32)], bits: u32) -> Self {
        // ff_vlc_init_sparse sorts codes before build_table; grouping by
        // prefix below relies on that order.
        let mut sorted: Vec<(u32, u8, i32)> = codes.to_vec();
        sorted.sort_by_key(|c| c.0);
        let mut table = Vec::new();
        build_vlc_table(&mut table, &sorted, bits);
        Self { table, bits }
    }

    /// Build from raw MSB-first codes + lengths (`vlc_init` with code table).
    fn from_raw(codes: &[(u32, u8, i32)], bits: u32) -> Self {
        let aligned: Vec<(u32, u8, i32)> = codes
            .iter()
            .filter(|c| c.1 > 0)
            .map(|&(c, l, s)| (c << (32 - l as u32), l, s))
            .collect();
        Self::from_aligned(&aligned, bits)
    }

    /// `ff_vlc_init_from_lengths`: canonical codes assigned in array order.
    fn from_lengths(lens: &[i8], symbols: &[i8], offset: i32, bits: u32) -> Self {
        let mut code: u64 = 0;
        let mut entries: Vec<(u32, u8, i32)> = Vec::new();
        for (i, &len) in lens.iter().enumerate() {
            let len = len as i32;
            if len > 0 {
                entries.push((
                    code as u32,
                    len as u8,
                    symbols.get(i).map_or(i as i32, |&s| s as i32 + offset),
                ));
            } else if len >= 0 {
                continue;
            }
            let l = len.unsigned_abs();
            code += 1u64 << (32 - l);
        }
        Self::from_aligned(&entries, bits)
    }

    /// `get_vlc2(gb, vlc->table, bits, max_depth)` - walks subtables.
    fn get(&self, gb: &mut GetBitContext) -> i32 {
        let mut offset = 0usize;
        let mut bits = self.bits;
        loop {
            let idx = gb.show_bits(bits as i32) as usize;
            let Some(entry) = self.table.get(offset + idx).copied() else {
                return -1;
            };
            if entry.len > 0 {
                gb.skip_bits(entry.len as i32);
                return entry.value;
            }
            gb.skip_bits(bits as i32);
            offset = entry.value as usize;
            bits = entry.sub_bits as u32;
        }
    }
}

/// Subtable width cap so a pathological tree cannot allocate huge tables;
/// deeper codes recurse into another level instead.
const VLC_SUB_BITS_MAX: u32 = 9;

fn build_vlc_table(
    entries: &mut Vec<VlcEntry>,
    codes: &[(u32, u8, i32)],
    nb_bits: u32,
) -> usize {
    let base = entries.len();
    entries.resize(
        base + (1usize << nb_bits),
        VlcEntry {
            value: -1,
            len: nb_bits as u8,
            sub_bits: 0,
        },
    );
    let mut i = 0;
    while i < codes.len() {
        let prefix = (codes[i].0 >> (32 - nb_bits)) as usize;
        let mut j = i + 1;
        while j < codes.len() && (codes[j].0 >> (32 - nb_bits)) as usize == prefix {
            j += 1;
        }
        let group = &codes[i..j];
        let min_len = group.iter().map(|c| c.1).min().unwrap_or(0);
        if min_len as u32 <= nb_bits {
            let Some(&(_, len, sym)) = group.iter().find(|c| c.1 == min_len) else {
                i = j;
                continue;
            };
            let n = 1usize << (nb_bits - len as u32);
            for k in 0..n {
                if let Some(e) = entries.get_mut(base + prefix + k) {
                    *e = VlcEntry {
                        value: sym,
                        len,
                        sub_bits: 0,
                    };
                }
            }
        } else {
            let sub_bits = group
                .iter()
                .map(|c| c.1 as u32 - nb_bits)
                .max()
                .unwrap_or(0)
                .min(VLC_SUB_BITS_MAX);
            let sub: Vec<(u32, u8, i32)> = group
                .iter()
                .map(|&(c, l, s)| (c << nb_bits, l - nb_bits as u8, s))
                .collect();
            let off = build_vlc_table(entries, &sub, sub_bits);
            entries[base + prefix] = VlcEntry {
                value: off as i32,
                len: 0,
                sub_bits: sub_bits as u8,
            };
        }
        i = j;
    }
    base
}

// ---------------------------------------------------------------------------
// Coefficient VLC tables (wma.c init_coef_vlc)
// ---------------------------------------------------------------------------

struct CoefVlc {
    vlc: Vlc,
    run: Vec<u16>,
    level: Vec<f32>,
}

fn init_coef_vlc(huffcodes: &[u32], huffbits: &[u8], levels: &[u16]) -> CoefVlc {
    let n = huffbits.len();
    let codes: Vec<(u32, u8, i32)> = huffbits
        .iter()
        .enumerate()
        .map(|(i, &b)| (huffcodes[i], b, i as i32))
        .collect();
    let vlc = Vlc::from_raw(&codes, VLCBITS);
    let mut run = vec![0u16; n];
    let mut level = vec![0f32; n];
    let mut i = 2usize;
    let mut lvl = 1i32;
    let mut k = 0usize;
    while i < n {
        let l = levels[k] as usize;
        k += 1;
        for j in 0..l {
            if i >= n {
                break;
            }
            run[i] = j as u16;
            level[i] = lvl as f32;
            i += 1;
        }
        lvl += 1;
    }
    CoefVlc { vlc, run, level }
}

fn coef_tables(idx: usize) -> (&'static [u32], &'static [u8], &'static [u16]) {
    match idx {
        0 => (&COEF0_HUFFCODES, &COEF0_HUFFBITS, &LEVELS0),
        1 => (&COEF1_HUFFCODES, &COEF1_HUFFBITS, &LEVELS1),
        2 => (&COEF2_HUFFCODES, &COEF2_HUFFBITS, &LEVELS2),
        3 => (&COEF3_HUFFCODES, &COEF3_HUFFBITS, &LEVELS3),
        4 => (&COEF4_HUFFCODES, &COEF4_HUFFBITS, &LEVELS4),
        _ => (&COEF5_HUFFCODES, &COEF5_HUFFBITS, &LEVELS5),
    }
}

// ---------------------------------------------------------------------------
// IMDCT (av_tx float MDCT, AV_TX_FULL_IMDCT, scale 1/32768)
// ---------------------------------------------------------------------------

/// Full inverse MDCT with the exact `ff_tx_mdct_naive_inv` +
/// `ff_tx_mdct_inv_full` math: `len` input coefficients -> `2*len` samples.
struct Mdct {
    n: usize,
    /// `cos(pi * a / (4 * n))` for `a` in `0..8*n` (period 8*n).
    cos_tab: Vec<f32>,
    scale: f32,
}

impl Mdct {
    fn new(n: usize) -> Self {
        let size = 8 * n;
        let mut cos_tab = vec![0f32; size];
        for (a, v) in cos_tab.iter_mut().enumerate() {
            *v = (std::f64::consts::PI * a as f64 / (4.0 * n as f64)).cos() as f32;
        }
        Self {
            n,
            cos_tab,
            scale: 1.0 / 32768.0,
        }
    }

    fn imdct_full(&self, out: &mut [f32], src: &[f32]) {
        let n = self.n;
        let half = n / 2;
        let mask = (8 * n - 1) as u64;
        let scale = self.scale as f64;
        for i in 0..half {
            let step_d = ((2 * (2 * n - 2 * i - 1)) as u64) & mask;
            let step_u = ((2 * (3 * n + 2 * i + 1)) as u64) & mask;
            let mut idx_d = ((2 * n - 2 * i - 1) as u64) & mask;
            let mut idx_u = ((3 * n + 2 * i + 1) as u64) & mask;
            let mut sum_d = 0f64;
            let mut sum_u = 0f64;
            for &x in src.iter().take(n) {
                sum_d += x as f64 * self.cos_tab[idx_d as usize] as f64;
                sum_u += x as f64 * self.cos_tab[idx_u as usize] as f64;
                idx_d = (idx_d + step_d) & mask;
                idx_u = (idx_u + step_u) & mask;
            }
            let sd = (sum_d * scale) as f32;
            let su = (sum_u * scale) as f32;
            out[half - 1 - i] = -sd;
            out[half + i] = sd;
            out[n + i] = -su;
            out[2 * n - 1 - i] = -su;
        }
    }
}

// ---------------------------------------------------------------------------
// LSP to curve (wmadec.c)
// ---------------------------------------------------------------------------

fn lsp_to_curve(
    out: &mut [f32],
    cos_table: &[f32],
    e_table: &[f32; 256],
    m_table1: &[f32; 1 << LSP_POW_BITS],
    m_table2: &[f32; 1 << LSP_POW_BITS],
    n: usize,
    lsp: &[f32; NB_LSP_COEFS],
) -> f32 {
    let mut val_max = 0f32;
    for i in 0..n.min(out.len()) {
        let mut p = 0.5f32;
        let mut q = 0.5f32;
        let w = cos_table[i];
        let mut j = 1;
        while j < NB_LSP_COEFS {
            q *= w - lsp[j - 1];
            p *= w - lsp[j];
            j += 2;
        }
        p *= p * (2.0 - w);
        q *= q * (2.0 + w);
        let v = p + q;
        let v = pow_m1_4(v, e_table, m_table1, m_table2);
        if v > val_max {
            val_max = v;
        }
        out[i] = v;
    }
    val_max
}

/// `pow_m1_4`: x^-0.25 via exponent/mantissa tables + linear interpolation.
fn pow_m1_4(
    x: f32,
    e_table: &[f32; 256],
    m_table1: &[f32; 1 << LSP_POW_BITS],
    m_table2: &[f32; 1 << LSP_POW_BITS],
) -> f32 {
    let u = x.to_bits();
    let e = u >> 23;
    let m = ((u >> (23 - LSP_POW_BITS)) & ((1 << LSP_POW_BITS) - 1)) as usize;
    let t = ((u << LSP_POW_BITS) & ((1 << 23) - 1)) | (127 << 23);
    let a = m_table1[m];
    let b = m_table2[m];
    e_table[e as usize] * (a + b * f32::from_bits(t))
}

type LspTables = ([f32; 256], [f32; 128], [f32; 128], Vec<f32>);

fn wma_lsp_to_curve_init(frame_len: usize) -> LspTables {
    let wdel = (std::f64::consts::PI / frame_len as f64) as f32;
    let cos_table: Vec<f32> = (0..frame_len)
        .map(|i| (2.0 * (wdel as f64 * i as f64).cos()) as f32)
        .collect();
    let mut e_table = [0f32; 256];
    for (i, v) in e_table.iter_mut().enumerate() {
        let e = i as i32 - 126;
        *v = ((e as f64 * -0.25) as f32).exp2();
    }
    let mut m_table1 = [0f32; 1 << LSP_POW_BITS];
    let mut m_table2 = [0f32; 1 << LSP_POW_BITS];
    let mut b = 1.0f64;
    for i in (0..(1usize << LSP_POW_BITS)).rev() {
        let m = (1usize << LSP_POW_BITS) + i;
        let a = m as f64 * (0.5 / (1usize << LSP_POW_BITS) as f64);
        let a = 1.0 / a.sqrt().sqrt();
        m_table1[i] = (2.0 * a - b) as f32;
        m_table2[i] = (b - a) as f32;
        b = a;
    }
    (e_table, m_table1, m_table2, cos_table)
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// `av_log2(x)`: floor(log2(x)) for x > 0, 0 otherwise.
fn av_log2(x: i32) -> i32 {
    if x <= 0 {
        0
    } else {
        31 - (x as u32).leading_zeros() as i32
    }
}

/// `ff_exp10(x)` = exp2(log2(10) * x) (double variant).
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
}

/// `ff_wma_get_frame_len_bits` (wma_common.c).
fn wma_get_frame_len_bits(sample_rate: i32, version: i32) -> i32 {
    if sample_rate <= 16000 {
        9
    } else if sample_rate <= 22050 || (sample_rate <= 32000 && version == 1) {
        10
    } else if sample_rate <= 48000 || version < 3 {
        11
    } else if sample_rate <= 96000 {
        12
    } else {
        13
    }
}

/// `ff_wma_total_gain_to_bits` (wma.c).
fn wma_total_gain_to_bits(total_gain: i32) -> i32 {
    if total_gain < 15 {
        13
    } else if total_gain < 32 {
        12
    } else if total_gain < 40 {
        11
    } else if total_gain < 45 {
        10
    } else {
        9
    }
}

/// C's `i << bsize >> esize` for non-negative `i`.
fn idx_shift(i: i32, bsize: usize, esize: i32) -> isize {
    ((i << bsize) >> esize) as isize
}

fn exp_at(tab: &[f32], i: i32, bsize: i32, esize: i32) -> f32 {
    let idx = (i << bsize) >> esize;
    tab.get(idx as usize).copied().unwrap_or(0.0)
}

fn exp_at_isize(tab: &[f32], idx: isize) -> f32 {
    if idx < 0 {
        0.0
    } else {
        tab.get(idx as usize).copied().unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------
// decoder state
// ---------------------------------------------------------------------------

struct WmaState {
    version: i32,
    channels: usize,
    sample_rate: i32,
    channel_mask: u64,
    block_align: i32,

    use_bit_reservoir: bool,
    use_variable_block_len: bool,
    use_exp_vlc: bool,
    use_noise_coding: bool,
    byte_offset_bits: i32,

    exp_vlc: Option<Vlc>,
    hgain_vlc: Option<Vlc>,
    coef_vlc: [CoefVlc; 2],

    exponent_bands: [[u16; 25]; BLOCK_NB_SIZES],
    high_band_start: [i32; BLOCK_NB_SIZES],
    coefs_start: i32,
    coefs_end: [i32; BLOCK_NB_SIZES],
    exponent_high_sizes: [usize; BLOCK_NB_SIZES],
    exponent_high_bands: [[i32; HIGH_BAND_MAX_SIZE]; BLOCK_NB_SIZES],

    high_band_coded: [[i32; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
    high_band_values: [[i32; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],

    frame_len: usize,
    frame_len_bits: i32,
    nb_block_sizes: usize,

    reset_block_lengths: bool,
    block_len_bits: i32,
    next_block_len_bits: i32,
    prev_block_len_bits: i32,
    block_len: usize,
    block_num: i32,
    block_pos: usize,
    ms_stereo: bool,
    channel_coded: [bool; MAX_CHANNELS],
    exponents_bsize: [i32; MAX_CHANNELS],
    exponents: [[f32; BLOCK_MAX_SIZE]; MAX_CHANNELS],
    max_exponent: [f32; MAX_CHANNELS],
    exponents_initialized: [bool; MAX_CHANNELS],
    coefs1: [[f32; BLOCK_MAX_SIZE]; MAX_CHANNELS],
    coefs: [[f32; BLOCK_MAX_SIZE]; MAX_CHANNELS],
    output: [f32; BLOCK_MAX_SIZE * 2],
    frame_out: [[f32; BLOCK_MAX_SIZE * 2]; MAX_CHANNELS],
    mdct: Vec<Mdct>,
    windows: Vec<Vec<f32>>,

    last_superframe: Vec<u8>,
    last_bitoffset: i32,
    last_superframe_len: i32,
    eof_done: bool,

    noise_table: [f32; NOISE_TAB_SIZE],
    noise_index: usize,
    noise_mult: f32,

    lsp_cos_table: Vec<f32>,
    lsp_pow_e_table: [f32; 256],
    lsp_pow_m_table1: [f32; 128],
    lsp_pow_m_table2: [f32; 128],
}

impl WmaState {
    fn init(par: &AVCodecParameters) -> Result<Self, i32> {
        if par.block_align <= 0 || par.block_align as usize > MAX_CODED_SUPERFRAME_SIZE {
            return Err(-22); // AVERROR(EINVAL)
        }
        let version = if par.codec_id == AV_CODEC_ID_WMAV1 { 1 } else { 2 };
        let channels = par.ch_layout.nb_channels;
        let sample_rate = par.sample_rate;
        if sample_rate > 50000
            || channels > 2
            || channels <= 0
            || sample_rate <= 0
            || par.bit_rate <= 0
        {
            return Err(-1); // ff_wma_init returns -1 for these
        }
        let channels = channels as usize;

        // wma_decode_init: flag info from extradata.
        let mut flags2 = 0i32;
        let ed = &par.extradata;
        if version == 1 && ed.len() >= 4 {
            flags2 = u16::from_le_bytes([ed[2], ed[3]]) as i32;
        } else if version == 2 && ed.len() >= 6 {
            flags2 = u16::from_le_bytes([ed[4], ed[5]]) as i32;
        }
        let use_exp_vlc = flags2 & 0x0001 != 0;
        let use_bit_reservoir = flags2 & 0x0002 != 0;
        let mut use_variable_block_len = flags2 & 0x0004 != 0;
        if version == 2
            && ed.len() >= 8
            && u16::from_le_bytes([ed[4], ed[5]]) == 0xd
            && use_variable_block_len
        {
            use_variable_block_len = false; // fixes upstream issue1503
        }

        // ---- ff_wma_init ----
        let frame_len_bits = wma_get_frame_len_bits(sample_rate, version);
        let frame_len = 1usize << frame_len_bits;
        let next_block_len_bits = frame_len_bits;
        let prev_block_len_bits = frame_len_bits;
        let block_len_bits = frame_len_bits;

        let nb_block_sizes = if use_variable_block_len {
            let mut nb = ((flags2 >> 3) & 3) + 1;
            if par.bit_rate / channels as i64 >= 32000 {
                nb += 2;
            }
            let nb_max = frame_len_bits - BLOCK_MIN_BITS;
            if nb > nb_max {
                nb = nb_max;
            }
            (nb + 1) as usize
        } else {
            1
        };

        let mut use_noise_coding = true;
        let mut high_freq = sample_rate as f32 * 0.5;
        let mut sample_rate1 = sample_rate;
        if version == 2 {
            if sample_rate1 >= 44100 {
                sample_rate1 = 44100;
            } else if sample_rate1 >= 22050 {
                sample_rate1 = 22050;
            } else if sample_rate1 >= 16000 {
                sample_rate1 = 16000;
            } else if sample_rate1 >= 11025 {
                sample_rate1 = 11025;
            } else if sample_rate1 >= 8000 {
                sample_rate1 = 8000;
            }
        }
        let bps = par.bit_rate as f32 / (channels as f32 * sample_rate as f32);
        let byte_offset_bits =
            av_log2(((bps as f64 * frame_len as f64) / 8.0 + 0.5) as i32) + 2;
        if byte_offset_bits + 3 > MIN_CACHE_BITS {
            return Err(AVERROR_PATCHWELCOME);
        }
        let mut bps1 = bps;
        if channels == 2 {
            bps1 = bps * 1.6;
        }
        if sample_rate1 == 44100 {
            if bps1 >= 0.61 {
                use_noise_coding = false;
            } else {
                high_freq *= 0.4;
            }
        } else if sample_rate1 == 22050 {
            if bps1 >= 1.16 {
                use_noise_coding = false;
            } else if bps1 >= 0.72 {
                high_freq *= 0.7;
            } else {
                high_freq *= 0.6;
            }
        } else if sample_rate1 == 16000 {
            if bps > 0.5 {
                high_freq *= 0.5;
            } else {
                high_freq *= 0.3;
            }
        } else if sample_rate1 == 11025 {
            high_freq *= 0.7;
        } else if sample_rate1 == 8000 {
            if bps <= 0.625 {
                high_freq *= 0.5;
            } else if bps > 0.75 {
                use_noise_coding = false;
            } else {
                high_freq *= 0.65;
            }
        } else if bps >= 0.8 {
            high_freq *= 0.75;
        } else if bps >= 0.6 {
            high_freq *= 0.6;
        } else {
            high_freq *= 0.5;
        }

        // Scale factor band sizes for each MDCT block size.
        let coefs_start = if version == 1 { 3 } else { 0 };
        let mut exponent_sizes = [0usize; BLOCK_NB_SIZES];
        let mut exponent_bands = [[0u16; 25]; BLOCK_NB_SIZES];
        let mut high_band_start = [0i32; BLOCK_NB_SIZES];
        let mut coefs_end = [0i32; BLOCK_NB_SIZES];
        let mut exponent_high_sizes = [0usize; BLOCK_NB_SIZES];
        let mut exponent_high_bands = [[0i32; HIGH_BAND_MAX_SIZE]; BLOCK_NB_SIZES];
        for k in 0..nb_block_sizes {
            let block_len = frame_len >> k;
            if version == 1 {
                let mut lpos = 0usize;
                let mut i = 0usize;
                while i < 25 {
                    let a = CRITICAL_FREQS[i] as i64;
                    let b = sample_rate as i64;
                    let mut pos = ((block_len as i64 * 2 * a) + (b >> 1)) / b;
                    if pos > block_len as i64 {
                        pos = block_len as i64;
                    }
                    exponent_bands[0][i] = (pos - lpos as i64) as u16;
                    if pos >= block_len as i64 {
                        i += 1;
                        break;
                    }
                    lpos = pos as usize;
                    i += 1;
                }
                exponent_sizes[0] = i;
            } else {
                let a = frame_len_bits - BLOCK_MIN_BITS - k as i32;
                let table: Option<&[u8]> = if (0..3).contains(&a) {
                    let base = a as usize * 25;
                    if sample_rate >= 44100 {
                        Some(&EXPONENT_BAND_44100[base..base + 25])
                    } else if sample_rate >= 32000 {
                        Some(&EXPONENT_BAND_32000[base..base + 25])
                    } else if sample_rate >= 22050 {
                        Some(&EXPONENT_BAND_22050[base..base + 25])
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(table) = table {
                    let n = table[0] as usize;
                    for i in 0..n {
                        exponent_bands[k][i] = table[i + 1] as u16;
                    }
                    exponent_sizes[k] = n;
                } else {
                    let mut j = 0usize;
                    let mut lpos = 0usize;
                    for i in 0..25 {
                        let a = CRITICAL_FREQS[i] as i64;
                        let b = sample_rate as i64;
                        let mut pos = ((block_len as i64 * 2 * a) + (b << 1)) / (4 * b);
                        pos <<= 2;
                        if pos > block_len as i64 {
                            pos = block_len as i64;
                        }
                        if pos > lpos as i64 {
                            exponent_bands[k][j] = (pos - lpos as i64) as u16;
                            j += 1;
                        }
                        if pos >= block_len as i64 {
                            break;
                        }
                        lpos = pos as usize;
                    }
                    exponent_sizes[k] = j;
                }
            }

            coefs_end[k] = ((frame_len - ((frame_len * 9) / 100)) >> k) as i32;
            let hbs =
                ((block_len as f64 * 2.0 * high_freq as f64) / sample_rate as f64 + 0.5) as i32;
            high_band_start[k] = hbs;
            let n = exponent_sizes[k];
            let mut j = 0usize;
            let mut pos = 0i32;
            for i in 0..n {
                let start0 = pos;
                pos += exponent_bands[k][i] as i32;
                let end0 = pos;
                let start = start0.max(high_band_start[k]);
                let end = end0.min(coefs_end[k]);
                if end > start && j < HIGH_BAND_MAX_SIZE {
                    exponent_high_bands[k][j] = end - start;
                    j += 1;
                }
            }
            exponent_high_sizes[k] = j;
        }

        let reset_block_lengths = true;

        // Noise generator.
        let mut noise_table = [0f32; NOISE_TAB_SIZE];
        let mut noise_mult = 0.0f32;
        if use_noise_coding {
            noise_mult = if use_exp_vlc { 0.02 } else { 0.04 };
            let mut seed: u32 = 1;
            let norm = ((1.0f64 / (1u64 << 31) as f64) * 3f64.sqrt() * noise_mult as f64) as f32;
            for v in noise_table.iter_mut() {
                seed = seed.wrapping_mul(314159).wrapping_add(1);
                *v = (seed as i32) as f32 * norm;
            }
        }

        // Coefficient VLC selection.
        let mut coef_vlc_table = 2usize;
        if sample_rate >= 32000 {
            if bps1 < 0.72 {
                coef_vlc_table = 0;
            } else if bps1 < 1.16 {
                coef_vlc_table = 1;
            }
        }
        let (hc0, hb0, lv0) = coef_tables(coef_vlc_table * 2);
        let (hc1, hb1, lv1) = coef_tables(coef_vlc_table * 2 + 1);
        let coef_vlc = [init_coef_vlc(hc0, hb0, lv0), init_coef_vlc(hc1, hb1, lv1)];

        // hgain VLC (built from lengths).
        let mut hgain_lens = [0i8; 37];
        let mut hgain_syms = [0i8; 37];
        for i in 0..37 {
            hgain_syms[i] = HGAIN_HUFFTAB[i * 2];
            hgain_lens[i] = HGAIN_HUFFTAB[i * 2 + 1];
        }
        let hgain_vlc = if use_noise_coding {
            Some(Vlc::from_lengths(&hgain_lens, &hgain_syms, -18, 9))
        } else {
            None
        };

        // Exponent VLC (AAC scalefactor codebook).
        let exp_vlc = if use_exp_vlc {
            let codes: Vec<(u32, u8, i32)> = AAC_SCALEFACTOR_BITS
                .iter()
                .enumerate()
                .map(|(i, &b)| (AAC_SCALEFACTOR_CODE[i], b, i as i32))
                .collect();
            Some(Vlc::from_raw(&codes, 8))
        } else {
            None
        };

        // MDCT + windows.
        let mdct: Vec<Mdct> = (0..nb_block_sizes).map(|i| Mdct::new(frame_len >> i)).collect();
        let windows: Vec<Vec<f32>> = (0..nb_block_sizes)
            .map(|i| {
                let n = frame_len >> i;
                (0..n)
                    .map(|x| {
                        let arg = (x as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64));
                        (arg as f32).sin()
                    })
                    .collect()
            })
            .collect();

        let (lsp_pow_e_table, lsp_pow_m_table1, lsp_pow_m_table2, lsp_cos_table) =
            if use_exp_vlc {
                (
                    [0f32; 256],
                    [0f32; 128],
                    [0f32; 128],
                    vec![0f32; frame_len],
                )
            } else {
                wma_lsp_to_curve_init(frame_len)
            };

        Ok(Self {
            version,
            channels,
            sample_rate,
            channel_mask: par.ch_layout.mask,
            block_align: par.block_align,
            use_bit_reservoir,
            use_variable_block_len,
            use_exp_vlc,
            use_noise_coding,
            byte_offset_bits,
            exp_vlc,
            hgain_vlc,
            coef_vlc,
            exponent_bands,
            high_band_start,
            coefs_start,
            coefs_end,
            exponent_high_sizes,
            exponent_high_bands,
            high_band_coded: [[0; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
            high_band_values: [[0; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
            frame_len,
            frame_len_bits,
            nb_block_sizes,
            reset_block_lengths,
            block_len_bits,
            next_block_len_bits,
            prev_block_len_bits,
            block_len: 0,
            block_num: 0,
            block_pos: 0,
            ms_stereo: false,
            channel_coded: [false; MAX_CHANNELS],
            exponents_bsize: [0; MAX_CHANNELS],
            exponents: [[0f32; BLOCK_MAX_SIZE]; MAX_CHANNELS],
            max_exponent: [1.0; MAX_CHANNELS],
            exponents_initialized: [false; MAX_CHANNELS],
            coefs1: [[0f32; BLOCK_MAX_SIZE]; MAX_CHANNELS],
            coefs: [[0f32; BLOCK_MAX_SIZE]; MAX_CHANNELS],
            output: [0f32; BLOCK_MAX_SIZE * 2],
            frame_out: [[0f32; BLOCK_MAX_SIZE * 2]; MAX_CHANNELS],
            mdct,
            windows,
            last_superframe: vec![0u8; MAX_CODED_SUPERFRAME_SIZE + 64],
            last_bitoffset: 0,
            last_superframe_len: 0,
            eof_done: false,
            noise_table,
            noise_index: 0,
            noise_mult,
            lsp_cos_table,
            lsp_pow_e_table,
            lsp_pow_m_table1,
            lsp_pow_m_table2,
        })
    }

    // -- exponent decoding ---------------------------------------------------

    /// C's `switch (n & 3) do { ... } while ((n -= 4) > 0)` fall-through
    /// fill. The first pass writes `n & 3` entries (4 when `n & 3 == 0`);
    /// every later pass starts at case 0 and writes 4, so for `n > 0` the
    /// total is exactly `n`, and a zero-length band still writes 4 entries.
    fn fill_band(&mut self, ch: usize, n: i32, iv: f32, pos: &mut usize) {
        let writes = if n > 0 { n } else { 4 };
        for _ in 0..writes {
            if *pos < self.exponents[ch].len() {
                self.exponents[ch][*pos] = iv;
            }
            *pos += 1;
        }
    }

    /// `decode_exp_vlc`.
    fn decode_exp_vlc(&mut self, gb: &mut GetBitContext, ch: usize) -> Result<(), i32> {
        let bsize = (self.frame_len_bits - self.block_len_bits) as usize;
        let mut band_idx = 0usize;
        let mut q = 0usize;
        let q_end = self.block_len;
        let mut max_scale = 0f32;
        let mut last_exp;
        if self.version == 1 {
            last_exp = gb.get_bits(5) as i32 + 10;
            let v = POW_TAB[(60 + last_exp) as usize];
            max_scale = v;
            let n = self.exponent_bands[bsize][band_idx] as i32;
            band_idx += 1;
            self.fill_band(ch, n, v, &mut q);
        } else {
            last_exp = 36;
        }
        while q < q_end {
            let code = match self.exp_vlc.as_ref() {
                Some(vlc) => vlc.get(gb),
                None => return Err(AVERROR_INVALIDDATA),
            };
            last_exp += code - 60;
            if last_exp + 60 < 0 || (last_exp + 60) as usize >= POW_TAB.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let v = POW_TAB[(last_exp + 60) as usize];
            if v > max_scale {
                max_scale = v;
            }
            let n = if band_idx < 25 {
                self.exponent_bands[bsize][band_idx] as i32
            } else {
                0
            };
            band_idx += 1;
            self.fill_band(ch, n, v, &mut q);
        }
        self.max_exponent[ch] = max_scale;
        Ok(())
    }

    /// `decode_exp_lsp`.
    fn decode_exp_lsp(&mut self, gb: &mut GetBitContext, ch: usize) {
        let mut lsp = [0f32; NB_LSP_COEFS];
        for i in 0..NB_LSP_COEFS {
            let val = if i == 0 || i >= 8 {
                gb.get_bits(3)
            } else {
                gb.get_bits(4)
            } as usize;
            lsp[i] = LSP_CODEBOOK[i * 16 + val.min(15)];
        }
        let n = self.block_len;
        let max = lsp_to_curve(
            &mut self.exponents[ch],
            &self.lsp_cos_table,
            &self.lsp_pow_e_table,
            &self.lsp_pow_m_table1,
            &self.lsp_pow_m_table2,
            n,
            &lsp,
        );
        self.max_exponent[ch] = max;
    }

    // -- block/frame decode --------------------------------------------------

    /// `wma_decode_block`. Returns Ok(1) for the last block of the frame.
    fn decode_block(&mut self, gb: &mut GetBitContext) -> Result<i32, i32> {
        let channels = self.channels;

        // Compute current block length.
        if self.use_variable_block_len {
            let n = av_log2(self.nb_block_sizes as i32 - 1) + 1;
            if self.reset_block_lengths {
                self.reset_block_lengths = false;
                let v = gb.get_bits(n) as i32;
                if v >= self.nb_block_sizes as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.prev_block_len_bits = self.frame_len_bits - v;
                let v = gb.get_bits(n) as i32;
                if v >= self.nb_block_sizes as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.block_len_bits = self.frame_len_bits - v;
            } else {
                self.prev_block_len_bits = self.block_len_bits;
                self.block_len_bits = self.next_block_len_bits;
            }
            let v = gb.get_bits(n) as i32;
            if v >= self.nb_block_sizes as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.next_block_len_bits = self.frame_len_bits - v;
        } else {
            self.next_block_len_bits = self.frame_len_bits;
            self.prev_block_len_bits = self.frame_len_bits;
            self.block_len_bits = self.frame_len_bits;
        }

        if self.frame_len_bits - self.block_len_bits >= self.nb_block_sizes as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.block_len = 1usize << self.block_len_bits;
        if self.block_pos + self.block_len > self.frame_len {
            return Err(AVERROR_INVALIDDATA);
        }

        if channels == 2 {
            self.ms_stereo = gb.get_bits1() != 0;
        }
        let mut v = false;
        for ch in 0..channels {
            let a = gb.get_bits1() != 0;
            self.channel_coded[ch] = a;
            v |= a;
        }

        let bsize = (self.frame_len_bits - self.block_len_bits) as usize;

        if v {
            // total gain / escape bit count
            let mut total_gain = 1i32;
            loop {
                if gb.bits_left() < 7 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let a = gb.get_bits(7) as i32;
                total_gain += a;
                if a != 127 {
                    break;
                }
            }
            let coef_nb_bits = wma_total_gain_to_bits(total_gain);

            let mut nb_coefs = [0usize; MAX_CHANNELS];
            let n = (self.coefs_end[bsize] - self.coefs_start) as usize;
            for c in nb_coefs.iter_mut().take(channels) {
                *c = n;
            }

            // complex (noise) coding
            if self.use_noise_coding {
                for ch in 0..channels {
                    if self.channel_coded[ch] {
                        let n = self.exponent_high_sizes[bsize];
                        for i in 0..n {
                            let a = gb.get_bits1() != 0;
                            self.high_band_coded[ch][i] = a as i32;
                            if a {
                                nb_coefs[ch] = nb_coefs[ch].saturating_sub(
                                    self.exponent_high_bands[bsize][i] as usize,
                                );
                            }
                        }
                    }
                }
                for ch in 0..channels {
                    if self.channel_coded[ch] {
                        let n = self.exponent_high_sizes[bsize];
                        let mut val = i32::MIN;
                        for i in 0..n {
                            if self.high_band_coded[ch][i] != 0 {
                                if val == i32::MIN {
                                    val = gb.get_bits(7) as i32 - 19;
                                } else {
                                    let hg = match self.hgain_vlc.as_ref() {
                                        Some(h) => h,
                                        None => return Err(AVERROR_INVALIDDATA),
                                    };
                                    val += hg.get(gb);
                                }
                                self.high_band_values[ch][i] = val;
                            }
                        }
                    }
                }
            }

            // exponents can be reused in short blocks
            if self.block_len_bits == self.frame_len_bits || gb.get_bits1() != 0 {
                for ch in 0..channels {
                    if self.channel_coded[ch] {
                        if self.use_exp_vlc {
                            self.decode_exp_vlc(gb, ch)?;
                        } else {
                            self.decode_exp_lsp(gb, ch);
                        }
                        self.exponents_bsize[ch] = bsize as i32;
                        self.exponents_initialized[ch] = true;
                    }
                }
            }
            for ch in 0..channels {
                if self.channel_coded[ch] && !self.exponents_initialized[ch] {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            // spectral coefficients (run/level RLE)
            for ch in 0..channels {
                if self.channel_coded[ch] {
                    let tindex = usize::from(ch == 1 && self.ms_stereo);
                    self.coefs1[ch][..self.block_len].fill(0.0);
                    let cv = &self.coef_vlc[tindex];
                    run_level_decode(
                        gb,
                        &cv.vlc,
                        &cv.run,
                        &cv.level,
                        &mut self.coefs1[ch],
                        0,
                        nb_coefs[ch] as i32,
                        self.block_len,
                        self.frame_len_bits,
                        coef_nb_bits,
                    )?;
                }
                if self.version == 1 && channels >= 2 {
                    gb.align_get_bits();
                }
            }

            // normalize
            let n4 = self.block_len / 2;
            let mut mdct_norm = 1.0f32 / n4 as f32;
            if self.version == 1 {
                mdct_norm = (mdct_norm as f64 * (n4 as f64).sqrt()) as f32;
            }

            // finally compute the MDCT coefficients
            for ch in 0..channels {
                if self.channel_coded[ch] {
                    self.scale_coefs(ch, bsize, total_gain, mdct_norm, nb_coefs[ch]);
                }
            }

            if self.ms_stereo && self.channel_coded[1] {
                if !self.channel_coded[0] {
                    self.coefs[0].fill(0.0);
                    self.channel_coded[0] = true;
                }
                for i in 0..self.block_len {
                    let t = self.coefs[0][i] - self.coefs[1][i];
                    self.coefs[0][i] += self.coefs[1][i];
                    self.coefs[1][i] = t;
                }
            }
        }

        // mdct + window + overlap add
        for ch in 0..channels {
            let n4 = self.block_len / 2;
            if self.channel_coded[ch] {
                let mdct = &self.mdct[bsize];
                mdct.imdct_full(&mut self.output, &self.coefs[ch]);
            } else if !(self.ms_stereo && ch == 1) {
                self.output.fill(0.0);
            }
            let index = (self.frame_len / 2 + self.block_pos) as i32 - n4 as i32;
            wma_window(
                &mut self.frame_out[ch][index.max(0) as usize..],
                &self.output,
                &self.windows,
                self.block_len,
                self.block_len_bits,
                self.prev_block_len_bits,
                self.next_block_len_bits,
                self.frame_len_bits,
            );
        }

        self.block_num += 1;
        self.block_pos += self.block_len;
        Ok(i32::from(self.block_pos >= self.frame_len))
    }

    /// The coefficient -> MDCT input scaling loop of `wma_decode_block`.
    fn scale_coefs(
        &mut self,
        ch: usize,
        bsize: usize,
        total_gain: i32,
        mdct_norm: f32,
        nb_coefs: usize,
    ) {
        let esize = self.exponents_bsize[ch];
        let max_exp = self.max_exponent[ch];
        let mut mult = (ff_exp10(total_gain as f64 * 0.05) / max_exp as f64) as f32;
        mult *= mdct_norm;
        let block_len = self.block_len;
        let coefs_start = self.coefs_start;
        let coefs_end = self.coefs_end[bsize];
        let mut ni = self.noise_index;

        if self.use_noise_coding {
            let mult1 = mult;
            for i in 0..coefs_start as usize {
                let e = exp_at(&self.exponents[ch], i as i32, bsize as i32, esize);
                self.coefs[ch][i] = self.noise_table[ni] * e * mult1;
                ni = (ni + 1) & (NOISE_TAB_SIZE - 1);
            }

            let n1 = self.exponent_high_sizes[bsize];
            let mut exp_power = [0f32; HIGH_BAND_MAX_SIZE];
            let mut last_high_band = 0usize;

            let mut epos = idx_shift(self.high_band_start[bsize], bsize, esize);
            for j in 0..n1 {
                let n = self.exponent_high_bands[bsize][j];
                if self.high_band_coded[ch][j] != 0 {
                    let mut e2 = 0f32;
                    for i in 0..n {
                        let e =
                            exp_at_isize(&self.exponents[ch], epos + idx_shift(i as i32, bsize, esize));
                        e2 += e * e;
                    }
                    exp_power[j] = e2 / n as f32;
                    last_high_band = j;
                }
                epos += idx_shift(n as i32, bsize, esize);
            }

            epos = idx_shift(coefs_start, bsize, esize);
            let mut cpos = coefs_start as usize;
            let mut c1pos = 0usize;
            for j in -1..n1 as i32 {
                let n = if j < 0 {
                    (self.high_band_start[bsize] - coefs_start) as usize
                } else {
                    self.exponent_high_bands[bsize][j as usize] as usize
                };
                if j >= 0 && self.high_band_coded[ch][j as usize] != 0 {
                    let ratio = exp_power[j as usize] / exp_power[last_high_band];
                    let mut m1 = (ratio as f64).sqrt() as f32;
                    m1 = (m1 as f64
                        * ff_exp10(self.high_band_values[ch][j as usize] as f64 * 0.05))
                        as f32;
                    m1 /= max_exp * self.noise_mult;
                    m1 *= mdct_norm;
                    for i in 0..n {
                        let noise = self.noise_table[ni];
                        ni = (ni + 1) & (NOISE_TAB_SIZE - 1);
                        let e =
                            exp_at_isize(&self.exponents[ch], epos + idx_shift(i as i32, bsize, esize));
                        if cpos < BLOCK_MAX_SIZE {
                            self.coefs[ch][cpos] = noise * e * m1;
                        }
                        cpos += 1;
                    }
                    epos += idx_shift(n as i32, bsize, esize);
                } else {
                    for i in 0..n {
                        let noise = self.noise_table[ni];
                        ni = (ni + 1) & (NOISE_TAB_SIZE - 1);
                        let e =
                            exp_at_isize(&self.exponents[ch], epos + idx_shift(i as i32, bsize, esize));
                        let c1 = self.coefs1[ch].get(c1pos).copied().unwrap_or(0.0);
                        if cpos < BLOCK_MAX_SIZE {
                            self.coefs[ch][cpos] = (c1 + noise) * e * mult;
                        }
                        cpos += 1;
                        c1pos += 1;
                    }
                    epos += idx_shift(n as i32, bsize, esize);
                }
            }

            // very high frequencies: noise
            let n = block_len as i32 - coefs_end;
            let idx = epos + (((-(1i32 << bsize)) >> esize) as isize);
            let m1 = mult * exp_at_isize(&self.exponents[ch], idx);
            for _ in 0..n.max(0) {
                let noise = self.noise_table[ni];
                ni = (ni + 1) & (NOISE_TAB_SIZE - 1);
                if cpos < BLOCK_MAX_SIZE {
                    self.coefs[ch][cpos] = noise * m1;
                }
                cpos += 1;
            }
        } else {
            let mut cpos = 0usize;
            for _ in 0..coefs_start {
                if cpos < BLOCK_MAX_SIZE {
                    self.coefs[ch][cpos] = 0.0;
                }
                cpos += 1;
            }
            for i in 0..nb_coefs {
                let e = exp_at(&self.exponents[ch], i as i32, bsize as i32, esize);
                if cpos < BLOCK_MAX_SIZE {
                    self.coefs[ch][cpos] = self.coefs1[ch][i] * e * mult;
                }
                cpos += 1;
            }
            let n = (block_len as i32 - coefs_end).max(0) as usize;
            for _ in 0..n {
                if cpos < BLOCK_MAX_SIZE {
                    self.coefs[ch][cpos] = 0.0;
                }
                cpos += 1;
            }
        }
        self.noise_index = ni;
    }

    /// `wma_decode_frame` into per-channel sample vectors.
    fn decode_frame(
        &mut self,
        gb: &mut GetBitContext,
        samples: &mut [Vec<f32>],
        offset: usize,
    ) -> Result<(), i32> {
        self.block_num = 0;
        self.block_pos = 0;
        loop {
            let ret = self.decode_block(gb)?;
            if ret == 1 {
                break;
            }
        }
        for ch in 0..self.channels {
            let n = self.frame_len;
            if offset + n <= samples[ch].len() {
                samples[ch][offset..offset + n].copy_from_slice(&self.frame_out[ch][..n]);
            }
            self.frame_out[ch].copy_within(n..2 * n, 0);
        }
        Ok(())
    }

    fn make_frame(&self, samples: &[Vec<f32>], nb_samples: usize, pts: i64) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = self.channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.width = nb_samples as i32;
        frame.height = nb_samples as i32;
        frame.pts = pts;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = self.channel_mask;
        for ch in 0..self.channels {
            let n = nb_samples.min(samples[ch].len());
            let bytes: Vec<u8> = samples[ch][..n].iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.linesize[ch] = bytes.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        frame
    }

    /// `wma_decode_superframe`. Empty `data` = EOF flush path.
    fn decode_superframe(&mut self, data: &[u8], pts: i64) -> Result<Option<AVFrame>, i32> {
        if data.is_empty() {
            if self.eof_done {
                return Ok(None);
            }
            let samples: Vec<Vec<f32>> = (0..self.channels)
                .map(|ch| self.frame_out[ch][..self.frame_len].to_vec())
                .collect();
            self.last_superframe_len = 0;
            self.eof_done = true;
            return Ok(Some(self.make_frame(&samples, self.frame_len, i64::MIN)));
        }
        if data.len() < self.block_align as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let buf_size = self.block_align as usize;
        let buf = &data[..buf_size];
        let mut gb = GetBitContext::init_get_bits(buf);

        let mut nb_frames: i32;
        if self.use_bit_reservoir {
            gb.skip_bits(4); // super frame index
            nb_frames = gb.get_bits(4) as i32 - i32::from(self.last_superframe_len <= 0);
            if nb_frames <= 0 {
                let is_error = nb_frames < 0 || gb.bits_left() <= 8;
                if is_error {
                    return Err(AVERROR_INVALIDDATA);
                }
                if (self.last_superframe_len as usize)
                    .saturating_add(buf_size - 1)
                    > MAX_CODED_SUPERFRAME_SIZE
                {
                    self.last_superframe_len = 0;
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut q = self.last_superframe_len as usize;
                let mut len = buf_size - 1;
                while len > 0 {
                    if q < self.last_superframe.len() {
                        self.last_superframe[q] = gb.get_bits(8) as u8;
                    }
                    q += 1;
                    len -= 1;
                }
                // C keeps this counter in bits here (upstream quirk); wrap
                // like the C int arithmetic.
                self.last_superframe_len = self
                    .last_superframe_len
                    .wrapping_add(8 * buf_size as i32 - 8);
                return Ok(None);
            }
        } else {
            nb_frames = 1;
        }

        let nb_samples = nb_frames as usize * self.frame_len;
        let mut samples: Vec<Vec<f32>> = vec![vec![0f32; nb_samples]; self.channels];
        let mut samples_offset = 0usize;

        let res = (|| -> Result<(), i32> {
            if self.use_bit_reservoir {
                let bit_offset = gb.get_bits(self.byte_offset_bits + 3) as i32;
                if bit_offset > gb.bits_left() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.last_superframe_len > 0 {
                    if (self.last_superframe_len as usize)
                        .saturating_add((bit_offset as usize + 7) >> 3)
                        > MAX_CODED_SUPERFRAME_SIZE
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut q = self.last_superframe_len as usize;
                    let mut len = bit_offset;
                    while len > 7 {
                        if q < self.last_superframe.len() {
                            self.last_superframe[q] = gb.get_bits(8) as u8;
                        }
                        q += 1;
                        len -= 8;
                    }
                    if len > 0 && q < self.last_superframe.len() {
                        self.last_superframe[q] = (gb.get_bits(len) << (8 - len)) as u8;
                    }
                    // C reads last_superframe_len*8 + bit_offset bits; our
                    // reader takes bytes, so round up (the extra bits are
                    // zero padding in last_superframe).
                    let total_bits = (self.last_superframe_len as usize)
                        .saturating_mul(8)
                        .saturating_add(bit_offset as usize);
                    let total_bytes = total_bits.div_ceil(8).min(self.last_superframe.len());
                    let last: Vec<u8> = self.last_superframe[..total_bytes].to_vec();
                    let mut gb2 = GetBitContext::init_get_bits(&last);
                    if self.last_bitoffset > 0 {
                        gb2.skip_bits(self.last_bitoffset);
                    }
                    self.decode_frame(&mut gb2, &mut samples, samples_offset)?;
                    samples_offset += self.frame_len;
                    nb_frames -= 1;
                }

                let pos = bit_offset + 4 + 4 + self.byte_offset_bits + 3;
                if pos >= (MAX_CODED_SUPERFRAME_SIZE * 8) as i32 || pos > buf_size as i32 * 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb = GetBitContext::init_get_bits(&buf[(pos >> 3) as usize..]);
                let len = pos & 7;
                if len > 0 {
                    gb.skip_bits(len);
                }

                self.reset_block_lengths = true;
                for _ in 0..nb_frames {
                    self.decode_frame(&mut gb, &mut samples, samples_offset)?;
                    samples_offset += self.frame_len;
                }

                let pos = gb.get_bits_count()
                    + ((bit_offset + 4 + 4 + self.byte_offset_bits + 3) & !7);
                self.last_bitoffset = pos & 7;
                let pos = (pos >> 3) as usize;
                let len = buf_size as i64 - pos as i64;
                if len > MAX_CODED_SUPERFRAME_SIZE as i64 || len < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.last_superframe_len = len as i32;
                let n = len as usize;
                self.last_superframe[pos..pos + n].copy_from_slice(&buf[pos..pos + n]);
            } else {
                self.decode_frame(&mut gb, &mut samples, samples_offset)?;
            }
            Ok(())
        })();

        if let Err(e) = res {
            self.last_superframe_len = 0;
            return Err(e);
        }
        Ok(Some(self.make_frame(&samples, nb_samples, pts)))
    }
}

/// `wma_window`: apply the MDCT window and add into the frame output.
#[allow(clippy::too_many_arguments)]
fn wma_window(
    out: &mut [f32],
    input: &[f32],
    windows: &[Vec<f32>],
    block_len: usize,
    block_len_bits: i32,
    prev_block_len_bits: i32,
    next_block_len_bits: i32,
    frame_len_bits: i32,
) {
    let mut out_pos = 0usize;
    let mut in_pos = 0usize;

    // left part
    if block_len_bits <= prev_block_len_bits {
        let bl = block_len;
        let bsize = (frame_len_bits - block_len_bits) as usize;
        let win = &windows[bsize];
        for i in 0..bl.min(win.len()).min(out.len()) {
            out[i] = input[i] * win[i] + out[i];
        }
    } else {
        let bl = 1usize << prev_block_len_bits;
        let n = (block_len - bl) / 2;
        let bsize = (frame_len_bits - prev_block_len_bits) as usize;
        let win = &windows[bsize];
        for i in 0..bl.min(win.len()) {
            if n + i < out.len() && n + i < input.len() {
                out[n + i] = input[n + i] * win[i] + out[n + i];
            }
        }
        let src_end = (n + bl + n).min(input.len());
        let dst_end = (n + bl + n).min(out.len());
        if src_end > n + bl && dst_end > n + bl {
            out[n + bl..dst_end].copy_from_slice(&input[n + bl..src_end]);
        }
    }
    out_pos += block_len;
    in_pos += block_len;

    // right part
    if block_len_bits <= next_block_len_bits {
        let bl = block_len;
        let bsize = (frame_len_bits - block_len_bits) as usize;
        let win = &windows[bsize];
        for i in 0..bl {
            if out_pos + i < out.len() && in_pos + i < input.len() && bl >= 1 + i && bl - 1 - i < win.len()
            {
                out[out_pos + i] = input[in_pos + i] * win[bl - 1 - i];
            }
        }
    } else {
        let bl = 1usize << next_block_len_bits;
        let n = (block_len - bl) / 2;
        let bsize = (frame_len_bits - next_block_len_bits) as usize;
        let win = &windows[bsize];
        let cp = n
            .min(out.len().saturating_sub(out_pos))
            .min(input.len().saturating_sub(in_pos));
        out[out_pos..out_pos + cp].copy_from_slice(&input[in_pos..in_pos + cp]);
        for i in 0..bl.min(win.len()) {
            if out_pos + n + i < out.len() && in_pos + n + i < input.len() {
                out[out_pos + n + i] = input[in_pos + n + i] * win[bl - 1 - i];
            }
        }
        let start = out_pos + n + bl;
        let end = (start + n).min(out.len());
        if start < end {
            out[start..end].fill(0.0);
        }
    }
}

/// `ff_wma_run_level_decode` (version 0 = WMA1/2 path).
#[allow(clippy::too_many_arguments)]
fn run_level_decode(
    gb: &mut GetBitContext,
    vlc: &Vlc,
    run_table: &[u16],
    level_table: &[f32],
    ptr: &mut [f32],
    offset0: i32,
    num_coefs: i32,
    block_len: usize,
    frame_len_bits: i32,
    coef_nb_bits: i32,
) -> Result<(), i32> {
    let coef_mask = block_len - 1;
    let mut offset = offset0;
    while offset < num_coefs {
        let code = vlc.get(gb);
        if code > 1 {
            let code = code as usize;
            offset += run_table.get(code).copied().unwrap_or(0) as i32;
            let sign = gb.get_bits1() as i32 - 1;
            let lv = level_table.get(code).copied().unwrap_or(0.0);
            let bits = lv.to_bits() ^ ((sign as u32) & 0x8000_0000);
            let idx = (offset as usize) & coef_mask;
            if idx < ptr.len() {
                ptr[idx] = f32::from_bits(bits);
            }
        } else if code == 1 {
            break; // EOB
        } else {
            // escape
            let level = gb.get_bits(coef_nb_bits) as i32;
            offset += gb.get_bits(frame_len_bits) as i32;
            let sign = gb.get_bits1() as i32 - 1;
            let val = (level ^ sign) - sign;
            let idx = (offset as usize) & coef_mask;
            if idx < ptr.len() {
                ptr[idx] = val as f32;
            }
        }
        offset += 1;
    }
    if offset > num_coefs {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// public decoder
// ---------------------------------------------------------------------------

/// WMA v1/v2 decoder (see module docs for supported/unsupported features).
pub struct WmaDecoder {
    par: Option<AVCodecParameters>,
    state: Option<WmaState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl WmaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            state: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl Default for WmaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for WmaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let state = WmaState::init(par)?;
        self.par = Some(par.clone());
        self.state = Some(state);
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let state = self.state.as_mut().ok_or(-22)?;
        match packet {
            None => {
                self.flushed = true;
                if let Some(frame) = state.decode_superframe(&[], i64::MIN)? {
                    self.queue.push_back(frame);
                }
                Ok(())
            }
            Some(pkt) => {
                let data = pkt.data();
                if data.is_empty() {
                    self.flushed = true;
                }
                if let Some(frame) = state.decode_superframe(data, pkt.pts)? {
                    self.queue.push_back(frame);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        if let Some(s) = self.state.as_mut() {
            s.last_bitoffset = 0;
            s.last_superframe_len = 0;
            s.eof_done = false;
        }
    }

    fn codec_id(&self) -> i32 {
        self.par.as_ref().map_or(AV_CODEC_ID_WMAV2, |p| p.codec_id)
    }

    fn name(&self) -> &'static str {
        if self.codec_id() == AV_CODEC_ID_WMAV1 {
            "wmav1"
        } else {
            "wmav2"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Full IMDCT layout check against a literal transcription of
    /// `ff_tx_mdct_naive_inv` + `ff_tx_mdct_inv_full`.
    #[test]
    fn mdct_full_matches_naive_imdct() {
        for n in [8usize, 16, 32, 64] {
            let mdct = Mdct::new(n);
            let src: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + 11) % 19) as f32) * 0.1 - 0.7)
                .collect();
            let mut got = vec![0f32; 2 * n];
            mdct.imdct_full(&mut got, &src);

            let scale = 1.0f64 / 32768.0;
            let half = n / 2;
            let phase = std::f64::consts::PI / (4.0 * n as f64);
            let mut y = vec![0f64; n];
            for i in 0..half {
                let mut sd = 0f64;
                let mut su = 0f64;
                for (j, &x) in src.iter().enumerate() {
                    let a = (2 * j + 1) as f64;
                    sd += x as f64 * (a * phase * (4 * half - 2 * i - 1) as f64).cos();
                    su += x as f64 * (a * phase * (3 * n + 2 * i + 1) as f64).cos();
                }
                y[i] = sd * scale;
                y[i + half] = -su * scale;
            }
            let mut want = vec![0f64; 2 * n];
            want[half..half + n].copy_from_slice(&y[..n]);
            for i in 0..half {
                want[i] = -want[n - 1 - i];
                want[2 * n - 1 - i] = want[n + i];
            }
            for i in 0..2 * n {
                let err = (got[i] as f64 - want[i]).abs();
                assert!(err < 1e-6, "n={n} i={i} got={} want={}", got[i], want[i]);
            }
        }
    }

    /// `pow_m1_4` is a table-interpolated x^-0.25; check it is close.
    #[test]
    fn pow_m1_4_accuracy() {
        let (e, m1, m2, _cos) = wma_lsp_to_curve_init(256);
        for x in [0.01f32, 0.25, 0.5, 1.0, 2.0, 10.0, 100.0] {
            let got = pow_m1_4(x, &e, &m1, &m2);
            let want = x.powf(-0.25);
            assert!(
                (got - want).abs() <= want.abs() * 5e-3,
                "x={x} got={got} want={want}"
            );
        }
    }
}
