//! WMA Pro ("Windows Media Audio 9 Professional") decoder - port of
//! libavcodec `wmaprodec.c` and `wmaprodata.h` (release/9.1).
//!
//! Output is `AV_SAMPLE_FMT_FLTP` (one f32 plane per channel), matching
//! upstream `decode_init` (`avctx->sample_fmt = AV_SAMPLE_FMT_FLTP`).
//!
//! The decoder is packet based: every packet is `block_align` bytes (the
//! last one may be shorter, which upstream treats as an error), contains a
//! 4-bit sequence number and a bit reservoir that lets frames span packet
//! boundaries. The first decoded frame is priming and is dropped
//! (`skip_frame = 1`), exactly like upstream.
//!
//! Supported:
//! - WMA Pro (WMA 9/10 Pro, `AV_CODEC_ID_WMAPRO`), 1-8 channels including
//!   LFE, channel coupling (sum/difference and explicit decorrelation
//!   matrices), scale factor reuse/resampling, variable subframe tiling,
//!   16/24/32-bit sample scaling.
//! - The container-provided extradata layout read by `decode_init`:
//!   bits per sample at 0, channel mask at 2, decode flags at 14.
//!
//! Unsupported / intentionally limited (documented, matching the port
//! scope):
//! - XMA1/XMA2 (`xma_decode_*`, multi-stream FIFO handling) - separate
//!   codecs, not part of this module.
//! - WMA Lossless is a different decoder (`wmalosslessdec.c`).
//! - Channel transforms for more than 6 coupled channels are rejected
//!   (`AVERROR_PATCHWELCOME` upstream).
//! - Explicit `AV_TX_FULL_IMDCT` is not used; this codec uses the plain
//!   half-output inverse MDCT.
//!
//! The bit-exactish IMDCT is implemented with the literal
//! `ff_tx_mdct_naive_inv` formula (cosine table, double accumulation),
//! so output matches upstream up to FFT rounding of the optimized
//! transform.
//!
//! No `unsafe`, no panics on malformed input: every table index that C
//! trusts the bitstream for is bounds-checked here.

#[path = "wmapro_tables.rs"]
mod tables;
use tables::*;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMAPRO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AV_SAMPLE_FMT_FLTP,
};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// wmaprodec.c constants
// ---------------------------------------------------------------------------

const WMAPRO_MAX_CHANNELS: usize = 8;
const MAX_SUBFRAMES: usize = 32;
const MAX_BANDS: usize = 29;
const MAX_FRAMESIZE: usize = 32768;

const WMAPRO_BLOCK_MIN_BITS: i32 = 6;
const WMAPRO_BLOCK_MAX_BITS: i32 = 13;
const WMAPRO_BLOCK_MIN_SIZE: usize = 1 << WMAPRO_BLOCK_MIN_BITS;
const WMAPRO_BLOCK_MAX_SIZE: usize = 1 << WMAPRO_BLOCK_MAX_BITS;
const WMAPRO_BLOCK_SIZES: usize = (WMAPRO_BLOCK_MAX_BITS - WMAPRO_BLOCK_MIN_BITS + 1) as usize;

const VLCBITS: u32 = 9;
const SCALEVLCBITS: u32 = 8;

/// `HUFF_VEC1_SIZE` (wmaprodata.h): the escaped vec1 symbol.
const HUFF_VEC1_SIZE: usize = 101;

/// `M_LOG2_10` from libavutil/mathematics.h.
const M_LOG2_10: f64 = 3.321_928_094_887_362_347_87;

// ---------------------------------------------------------------------------
// small helpers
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

/// `av_clip`.
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `ff_wma_get_large_val` (wma.c): decode an uncompressed coefficient.
fn ff_wma_get_large_val(gb: &mut GetBitContext) -> u32 {
    let mut n_bits = 8;
    if gb.get_bits1() != 0 {
        n_bits += 8;
        if gb.get_bits1() != 0 {
            n_bits += 8;
            if gb.get_bits1() != 0 {
                n_bits += 7;
            }
        }
    }
    gb.get_bits(n_bits)
}

/// `ff_wma_get_frame_len_bits` (wma_common.c), called with version 3.
fn wma_get_frame_len_bits(sample_rate: i32, version: i32, decode_flags: u32) -> i32 {
    let mut frame_len_bits = if sample_rate <= 16000 {
        9
    } else if sample_rate <= 22050 || (sample_rate <= 32000 && version == 1) {
        10
    } else if sample_rate <= 48000 || version < 3 {
        11
    } else if sample_rate <= 96000 {
        12
    } else {
        13
    };
    if version == 3 {
        let tmp = decode_flags & 0x6;
        if tmp == 0x2 {
            frame_len_bits += 1;
        } else if tmp == 0x4 {
            frame_len_bits -= 1;
        } else if tmp == 0x6 {
            frame_len_bits -= 2;
        }
    }
    frame_len_bits
}

/// `sin64[i] = sin(i * M_PI / 64)`, computed once per decoder init.
fn sin64_table() -> [f32; 33] {
    let mut t = [0f32; 33];
    for (i, v) in t.iter_mut().enumerate() {
        *v = (i as f64 * std::f64::consts::PI / 64.0).sin() as f32;
    }
    t
}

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
    /// `ff_vlc_init_from_lengths`: canonical codes assigned in array order,
    /// `offset` added to every symbol (upstream `symbols_size` is handled by
    /// the caller already widening the symbol array).
    fn from_lengths(lens: &[i8], syms: &[i32], offset: i32, bits: u32) -> Self {
        let mut code: u64 = 0;
        let mut entries: Vec<(u32, u8, i32)> = Vec::new();
        for (i, &len) in lens.iter().enumerate() {
            let len = len as i32;
            if len > 0 {
                entries.push((
                    code as u32,
                    len as u8,
                    syms.get(i).copied().unwrap_or(i as i32) + offset,
                ));
            } else if len >= 0 {
                continue;
            }
            let l = len.unsigned_abs();
            code += 1u64 << (32 - l);
        }
        let mut sorted = entries;
        sorted.sort_by_key(|c| c.0);
        let mut table = Vec::new();
        build_vlc_table(&mut table, &sorted, bits);
        Self { table, bits }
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

fn build_vlc_table(entries: &mut Vec<VlcEntry>, codes: &[(u32, u8, i32)], nb_bits: u32) -> usize {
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
// IMDCT (av_tx float MDCT, inverse, half output; ff_tx_mdct_naive_inv math)
// ---------------------------------------------------------------------------

/// Inverse MDCT with the exact `ff_tx_mdct_naive_inv` math: `n` input
/// coefficients -> `n` output samples (the plain half-output IMDCT used by
/// this codec, *not* `AV_TX_FULL_IMDCT`).
struct Mdct {
    n: usize,
    /// `cos(pi * a / (4 * n))` for `a` in `0..8*n` (period 8*n).
    cos_tab: Vec<f32>,
    scale: f64,
}

impl Mdct {
    fn new(n: usize, bits_per_sample: i32) -> Self {
        let size = 8 * n;
        let mut cos_tab = vec![0f32; size];
        for (a, v) in cos_tab.iter_mut().enumerate() {
            *v = (std::f64::consts::PI * a as f64 / (4.0 * n as f64)).cos() as f32;
        }
        // C: const float scale = 1.0 / (1 << (WMAPRO_BLOCK_MIN_BITS + i - 1))
        //                          / (1ll << (s->bits_per_sample - 1));
        // The double result is rounded to float when stored.
        let scale =
            (1.0f64 / ((n / 2) as f64) / ((1u64 << (bits_per_sample - 1)) as f64)) as f32 as f64;
        Self { n, cos_tab, scale }
    }

    fn imdct_half(&self, dst: &mut [f32], src: &[f32]) {
        let n = self.n;
        let half = n / 2;
        let mask = (8 * n - 1) as u64;
        if src.iter().take(n).all(|&x| x == 0.0) {
            let end = dst.len().min(n);
            dst[..end].fill(0.0);
            return;
        }
        for i in 0..half {
            // phase = pi / (4 * n); angle index cycles mod 8*n.
            let step_d = ((2 * (2 * n - 2 * i - 1)) as u64) & mask;
            let step_u = ((2 * (3 * n + 2 * i + 1)) as u64) & mask;
            let mut idx_d = ((2 * n - 2 * i - 1) as u64) & mask;
            let mut idx_u = ((3 * n + 2 * i + 1) as u64) & mask;
            let mut sum_d = 0f64;
            let mut sum_u = 0f64;
            for &x in src.iter().take(n) {
                if x != 0.0 {
                    sum_d += x as f64 * self.cos_tab[idx_d as usize] as f64;
                    sum_u += x as f64 * self.cos_tab[idx_u as usize] as f64;
                }
                idx_d = (idx_d + step_d) & mask;
                idx_u = (idx_u + step_u) & mask;
            }
            if let Some(d) = dst.get_mut(i) {
                *d = (sum_d * self.scale) as f32;
            }
            if let Some(d) = dst.get_mut(i + half) {
                *d = (-sum_u * self.scale) as f32;
            }
        }
    }
}

/// Sine windows `ff_sine_windows[6..=13]`: `sin((i + 0.5) * pi / (2 * n))`.
fn sine_windows() -> Vec<Vec<f32>> {
    (WMAPRO_BLOCK_MIN_BITS..=WMAPRO_BLOCK_MAX_BITS)
        .map(|bits| {
            let n = 1usize << bits;
            (0..n)
                .map(|i| {
                    ((i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64))).sin() as f32
                })
                .collect()
        })
        .collect()
}

/// `vector_fmul_window` (float_dsp.c) applied in place:
/// `dst = start`, `src0 = start`, `src1 = start + len`, `win` of 2*len.
fn vector_fmul_window_inplace(buf: &mut [f32], start: usize, len: usize, win: &[f32]) {
    if len == 0 {
        return;
    }
    for k in 0..len {
        let s0 = buf[start + k];
        let s1 = buf[start + 2 * len - 1 - k];
        let wi = win.get(k).copied().unwrap_or(0.0);
        let wj = win.get(2 * len - 1 - k).copied().unwrap_or(0.0);
        buf[start + k] = s0 * wj - s1 * wi;
        buf[start + 2 * len - 1 - k] = s0 * wi + s1 * wj;
    }
}

// ---------------------------------------------------------------------------
// decoder state (WMAProDecodeCtx)
// ---------------------------------------------------------------------------

const OUT_SIZE: usize = WMAPRO_BLOCK_MAX_SIZE + WMAPRO_BLOCK_MAX_SIZE / 2;

struct Channel {
    prev_block_len: i32,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [u16; MAX_SUBFRAMES],
    subframe_offset: [u16; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    grouped: bool,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// C `scale_factors` pointer: which saved buffer the current subframe
    /// quantizes with (set at the start of decode_scale_factors; it can
    /// differ from `scale_factor_idx` when no new factors were coded).
    sf_ptr: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    out: Box<[f32]>,
}

impl Channel {
    fn new() -> Self {
        Self {
            prev_block_len: 0,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            subframe_offset: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            grouped: false,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 0,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            sf_ptr: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            out: vec![0f32; OUT_SIZE].into_boxed_slice(),
        }
    }
}

struct ChannelGrp {
    num_channels: usize,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    decorrelation_matrix: [f32; WMAPRO_MAX_CHANNELS * WMAPRO_MAX_CHANNELS],
    /// Indexes into `channel[]` (C `channel_data` pointers).
    channel_data: [usize; WMAPRO_MAX_CHANNELS],
}

impl ChannelGrp {
    fn new() -> Self {
        Self {
            num_channels: 0,
            transform: false,
            transform_band: [false; MAX_BANDS],
            decorrelation_matrix: [0.0; WMAPRO_MAX_CHANNELS * WMAPRO_MAX_CHANNELS],
            channel_data: [0; WMAPRO_MAX_CHANNELS],
        }
    }
}

struct WmaProState {
    sample_rate: i32,
    block_align: i32,
    channel_mask: u32,

    // frame size dependent info (decode_init)
    #[allow(dead_code)]
    decode_flags: u32,
    len_prefix: bool,
    dynamic_range_compression: bool,
    bits_per_sample: i32,
    samples_per_frame: usize,
    trim_start: usize,
    trim_end: usize,
    log2_frame_size: i32,
    lfe_channel: i32,
    max_num_subframes: usize,
    subframe_len_bits: i32,
    max_subframe_len_bit: bool,
    min_samples_per_subframe: usize,
    num_sfb: [i32; WMAPRO_BLOCK_SIZES],
    sfb_offsets: [[i32; MAX_BANDS]; WMAPRO_BLOCK_SIZES],
    sf_offsets: [[[i32; MAX_BANDS]; WMAPRO_BLOCK_SIZES]; WMAPRO_BLOCK_SIZES],
    subwoofer_cutoffs: [i32; WMAPRO_BLOCK_SIZES],
    sin64: [f32; 33],

    // packet decode state
    frame_data: Vec<u8>,
    /// C `put_bits_count(&s->pb)` - writer position in the bit reservoir.
    pb_bits: usize,
    num_saved_bits: i32,
    frame_offset: i32,
    /// C `get_bits_count(&s->gb)` - position of the frame reader.
    gb_count: i32,
    next_packet_start: i32,
    packet_offset: i32,
    packet_sequence_number: u8,
    packet_loss: bool,
    packet_done: bool,
    eof_done: bool,

    // frame decode state
    frame_num: u32,
    buf_bit_size: i32,
    drc_gain: u8,
    skip_frame: bool,
    parsed_all_subframes: bool,

    // subframe/block decode state
    subframe_len: usize,
    nb_channels: usize,
    channels_for_cur_subframe: usize,
    channel_indexes_for_cur_subframe: [usize; WMAPRO_MAX_CHANNELS],
    num_bands: usize,
    transmit_num_vec_coeffs: bool,
    cur_sfb_offsets: [i32; MAX_BANDS],
    table_idx: usize,
    esc_len: i32,
    /// C `s->channel[c].coeffs = &out[offset]` (same offset for the subframe).
    coeffs_offset: usize,

    num_chgroups: usize,
    chgroup: [ChannelGrp; WMAPRO_MAX_CHANNELS],
    channel: [Channel; WMAPRO_MAX_CHANNELS],

    // dsp
    mdct: Vec<Mdct>,
    windows: Vec<Vec<f32>>,
    tmp: Box<[f32]>,

    // vlc tables
    sf_vlc: Vlc,
    sf_rl_vlc: Vlc,
    vec4_vlc: Vlc,
    vec2_vlc: Vlc,
    vec1_vlc: Vlc,
    coef_vlc: [Vlc; 2],
}

impl WmaProState {
    fn init(par: &AVCodecParameters) -> Result<Self, i32> {
        // wmapro_decode_init: block_align is mandatory.
        if par.block_align == 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        // The scale-factor band layout divides by the sample rate.
        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ed = &par.extradata;
        // WMAPRO extradata (>= 18): bits/sample @0, channel mask @2,
        // decode flags @14.
        if ed.len() < 18 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let decode_flags = u16::from_le_bytes([ed[14], ed[15]]) as u32;
        let channel_mask = u32::from_le_bytes([ed[2], ed[3], ed[4], ed[5]]);
        let bits_per_sample = u16::from_le_bytes([ed[0], ed[1]]) as i32;
        let nb_channels = if channel_mask != 0 {
            channel_mask.count_ones() as usize
        } else {
            par.ch_layout.nb_channels.max(0) as usize
        };
        if bits_per_sample > 32 || bits_per_sample < 1 {
            return Err(AVERROR_PATCHWELCOME);
        }

        let log2_frame_size = av_log2(par.block_align) + 4;
        if log2_frame_size > 25 {
            return Err(AVERROR_PATCHWELCOME);
        }

        let len_prefix = decode_flags & 0x40 != 0;

        let bits = wma_get_frame_len_bits(par.sample_rate, 3, decode_flags);
        if bits > WMAPRO_BLOCK_MAX_BITS {
            return Err(AVERROR_PATCHWELCOME);
        }
        let samples_per_frame = 1usize << bits;

        let log2_max_num_subframes = ((decode_flags & 0x38) >> 3) as i32;
        let max_num_subframes = 1usize << log2_max_num_subframes;
        let max_subframe_len_bit = max_num_subframes == 16 || max_num_subframes == 4;
        let subframe_len_bits = av_log2(log2_max_num_subframes) + 1;
        let num_possible_block_sizes = (log2_max_num_subframes + 1) as usize;
        let min_samples_per_subframe = samples_per_frame / max_num_subframes;
        let dynamic_range_compression = decode_flags & 0x80 != 0;

        if max_num_subframes > MAX_SUBFRAMES {
            return Err(AVERROR_INVALIDDATA);
        }
        if min_samples_per_subframe < WMAPRO_BLOCK_MIN_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if nb_channels > WMAPRO_MAX_CHANNELS
            || nb_channels > par.ch_layout.nb_channels.max(0) as usize
        {
            return Err(AVERROR_PATCHWELCOME);
        }

        // sfb offsets / num_sfb per possible block size
        let mut num_sfb = [0i32; WMAPRO_BLOCK_SIZES];
        let mut sfb_offsets = [[0i32; MAX_BANDS]; WMAPRO_BLOCK_SIZES];
        for i in 0..num_possible_block_sizes {
            let subframe_len = (samples_per_frame >> i) as i32;
            let mut band = 1usize;
            sfb_offsets[i][0] = 0;
            let mut x = 0usize;
            while x < MAX_BANDS - 1 && sfb_offsets[i][band - 1] < subframe_len {
                let mut offset = (subframe_len * 2 * CRITICAL_FREQ[x] as i32) / par.sample_rate + 2;
                offset &= !3;
                if offset > sfb_offsets[i][band - 1] {
                    sfb_offsets[i][band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
                x += 1;
            }
            sfb_offsets[i][band - 1] = subframe_len;
            num_sfb[i] = band as i32 - 1;
            if num_sfb[i] <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // sf_offsets resample matrix
        let mut sf_offsets = [[[0i32; MAX_BANDS]; WMAPRO_BLOCK_SIZES]; WMAPRO_BLOCK_SIZES];
        for i in 0..num_possible_block_sizes {
            for b in 0..num_sfb[i] as usize {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..num_possible_block_sizes {
                    let mut v = 0usize;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v as i32;
                }
            }
        }

        // MDCT per block size
        let mdct: Vec<Mdct> = (0..WMAPRO_BLOCK_SIZES)
            .map(|i| {
                Mdct::new(
                    1usize << (WMAPRO_BLOCK_MIN_BITS as usize + i),
                    bits_per_sample,
                )
            })
            .collect();
        let windows = sine_windows();

        // subwoofer cutoffs
        let mut subwoofer_cutoffs = [0i32; WMAPRO_BLOCK_SIZES];
        for (i, v) in subwoofer_cutoffs
            .iter_mut()
            .enumerate()
            .take(num_possible_block_sizes)
        {
            let block_size = (samples_per_frame >> i) as i32;
            let cutoff = (440 * block_size + 3 * (par.sample_rate >> 1) - 1) / par.sample_rate;
            *v = av_clip(cutoff, 4, block_size);
        }

        // lfe channel index
        let mut lfe_channel: i32 = -1;
        if channel_mask & 8 != 0 {
            let mut mask = 1u32;
            while mask < 16 {
                if channel_mask & mask != 0 {
                    lfe_channel += 1;
                }
                mask <<= 1;
            }
        }

        let mut channel: [Channel; WMAPRO_MAX_CHANNELS] = std::array::from_fn(|_| Channel::new());
        for ch in channel.iter_mut() {
            ch.prev_block_len = samples_per_frame as i32;
        }

        // VLC tables (decode_init_static)
        let sf_vlc = Vlc::from_lengths(&SCALE_LENS, &SCALE_SYMS, -60, SCALEVLCBITS);
        let sf_rl_vlc = Vlc::from_lengths(&SCALE_RL_LENS, &SCALE_RL_SYMS, 0, VLCBITS);
        let coef0_vlc = Vlc::from_lengths(&COEF0_LENS, &COEF0_SYMS_RAW, 0, VLCBITS);
        let coef1_vlc = Vlc::from_lengths(&COEF1_LENS, &COEF1_SYMS, 0, VLCBITS);
        let vec4_vlc = Vlc::from_lengths(&VEC4_LENS, &VEC4_SYMS_RAW, -1, VLCBITS);
        let vec2_vlc = Vlc::from_lengths(&VEC2_LENS, &VEC2_SYMS, -1, VLCBITS);
        let vec1_vlc = Vlc::from_lengths(&VEC1_LENS, &VEC1_SYMS, 0, VLCBITS);

        Ok(Self {
            sample_rate: par.sample_rate,
            block_align: par.block_align,
            channel_mask: if channel_mask != 0 {
                channel_mask
            } else {
                par.ch_layout.mask as u32
            },
            decode_flags,
            len_prefix,
            dynamic_range_compression,
            bits_per_sample,
            samples_per_frame,
            trim_start: 0,
            trim_end: 0,
            log2_frame_size,
            lfe_channel,
            max_num_subframes,
            subframe_len_bits,
            max_subframe_len_bit,
            min_samples_per_subframe,
            num_sfb,
            sfb_offsets,
            sf_offsets,
            subwoofer_cutoffs,
            sin64: sin64_table(),
            frame_data: vec![0u8; MAX_FRAMESIZE],
            pb_bits: 0,
            num_saved_bits: 0,
            frame_offset: 0,
            gb_count: 0,
            next_packet_start: 0,
            packet_offset: 0,
            packet_sequence_number: 0,
            packet_loss: true,
            packet_done: false,
            eof_done: false,
            frame_num: 0,
            buf_bit_size: 0,
            drc_gain: 0,
            skip_frame: true,
            parsed_all_subframes: false,
            subframe_len: 0,
            nb_channels,
            channels_for_cur_subframe: 0,
            channel_indexes_for_cur_subframe: [0; WMAPRO_MAX_CHANNELS],
            num_bands: 0,
            transmit_num_vec_coeffs: false,
            cur_sfb_offsets: [0; MAX_BANDS],
            table_idx: 0,
            esc_len: 0,
            coeffs_offset: 0,
            num_chgroups: 0,
            chgroup: std::array::from_fn(|_| ChannelGrp::new()),
            channel,
            mdct,
            windows,
            tmp: vec![0f32; WMAPRO_BLOCK_MAX_SIZE].into_boxed_slice(),
            sf_vlc,
            sf_rl_vlc,
            vec4_vlc,
            vec2_vlc,
            vec1_vlc,
            coef_vlc: [coef0_vlc, coef1_vlc],
        })
    }

    // -- bit reservoir (PutBitContext pb / GetBitContext gb) -----------------

    fn put_bit(&mut self, bit: u32) {
        let byte = self.pb_bits >> 3;
        if byte < self.frame_data.len() {
            let shift = 7 - (self.pb_bits & 7);
            if bit & 1 != 0 {
                self.frame_data[byte] |= 1 << shift;
            } else {
                self.frame_data[byte] &= !(1 << shift);
            }
        }
        self.pb_bits += 1;
    }

    fn put_bits(&mut self, n: i32, value: u32) {
        for k in (0..n).rev() {
            self.put_bit((value >> k) & 1);
        }
    }

    /// `ff_copy_bits`: copy `nbits` MSB-first from `src` starting at byte
    /// `start` (source may overread; missing bytes are zero).
    fn copy_bits_from(&mut self, src: &[u8], start: usize, nbits: usize) {
        for k in 0..nbits {
            let byte = src.get(start + (k >> 3)).copied().unwrap_or(0);
            let bit = (byte >> (7 - (k & 7))) & 1;
            self.put_bit(bit as u32);
        }
    }

    /// `flush_put_bits`: zero the padding of the last partial byte.
    fn flush_pb(&mut self) {
        let rem = self.pb_bits & 7;
        if rem != 0 {
            let byte = self.pb_bits >> 3;
            if byte < self.frame_data.len() {
                self.frame_data[byte] &= (0xFFu16 << (8 - rem)) as u8;
            }
        }
    }

    /// `save_bits`: append `len` bits of `gb` to the bit reservoir.
    fn save_bits(&mut self, gb: &mut GetBitContext, len: i32, append: bool) {
        let buflen;
        if !append {
            self.frame_offset = gb.get_bits_count() & 7;
            self.num_saved_bits = self.frame_offset;
            self.pb_bits = 0;
            buflen = (self.num_saved_bits as usize + len.max(0) as usize + 7) >> 3;
        } else {
            buflen = (self.pb_bits + len.max(0) as usize + 7) >> 3;
        }
        if len <= 0 || buflen > MAX_FRAMESIZE {
            self.packet_loss = true;
            return;
        }
        self.num_saved_bits += len;
        let mut skip = len;
        if !append {
            let start = gb.byte_position().max(0) as usize;
            let n = self.num_saved_bits as usize;
            self.copy_bits_from(gb.buffer(), start, n);
        } else {
            let mut align = 8 - (gb.get_bits_count() & 7);
            align = align.min(len);
            let v = gb.get_bits(align);
            self.put_bits(align, v);
            let rem = len - align;
            let start = gb.byte_position().max(0) as usize;
            self.copy_bits_from(gb.buffer(), start, rem as usize);
            skip = rem;
        }
        gb.skip_bits_long(skip);
        self.flush_pb();
        self.gb_count = self.frame_offset;
    }

    /// `remaining_bits`.
    fn remaining_bits(&self, gb: &GetBitContext) -> i32 {
        self.buf_bit_size - gb.get_bits_count()
    }

    /// Decode one frame out of the bit reservoir into `samples`.
    fn decode_frame_from_reservoir(
        &mut self,
        samples: &mut [Vec<f32>; WMAPRO_MAX_CHANNELS],
        got: &mut bool,
    ) -> i32 {
        let nbytes = (((self.num_saved_bits + 7) >> 3).max(0) as usize).min(self.frame_data.len());
        let buf = self.frame_data[..nbytes].to_vec();
        let mut gb = GetBitContext::init_get_bits(&buf);
        gb.skip_bits(self.gb_count.max(0));
        let more = self.decode_frame(&mut gb, samples, got);
        self.gb_count = gb.get_bits_count();
        more
    }

    // -- frame / subframe decoding ------------------------------------------

    /// `decode_subframe_length`.
    fn decode_subframe_length(
        &mut self,
        gb: &mut GetBitContext,
        offset: usize,
    ) -> Result<usize, ()> {
        let mut frame_len_shift = 0i32;
        if offset == self.samples_per_frame - self.min_samples_per_subframe {
            return Ok(self.min_samples_per_subframe);
        }
        if gb.bits_left() < 1 {
            return Err(());
        }
        if self.max_subframe_len_bit {
            if gb.get_bits1() != 0 {
                frame_len_shift = 1 + gb.get_bits(self.subframe_len_bits - 1) as i32;
            }
        } else {
            frame_len_shift = gb.get_bits(self.subframe_len_bits) as i32;
        }
        if frame_len_shift < 0 || frame_len_shift >= 32 {
            return Err(());
        }
        let subframe_len = self.samples_per_frame >> frame_len_shift;
        if subframe_len < self.min_samples_per_subframe || subframe_len > self.samples_per_frame {
            return Err(());
        }
        Ok(subframe_len)
    }

    /// `decode_tilehdr`.
    fn decode_tilehdr(&mut self, gb: &mut GetBitContext) -> Result<(), ()> {
        let mut num_samples = [0usize; WMAPRO_MAX_CHANNELS];
        let mut contains_subframe = [false; WMAPRO_MAX_CHANNELS];
        let mut channels_for_cur_subframe = self.nb_channels;
        let mut fixed_channel_layout = false;
        let mut min_channel_len = 0usize;

        for c in 0..self.nb_channels {
            self.channel[c].num_subframes = 0;
        }

        if self.max_num_subframes == 1 || gb.get_bits1() != 0 {
            fixed_channel_layout = true;
        }

        loop {
            for c in 0..self.nb_channels {
                if num_samples[c] == min_channel_len {
                    if fixed_channel_layout
                        || channels_for_cur_subframe == 1
                        || min_channel_len == self.samples_per_frame - self.min_samples_per_subframe
                    {
                        contains_subframe[c] = true;
                    } else {
                        contains_subframe[c] = gb.get_bits1() != 0;
                    }
                } else {
                    contains_subframe[c] = false;
                }
            }

            let subframe_len = self.decode_subframe_length(gb, min_channel_len)?;
            min_channel_len += subframe_len;

            for c in 0..self.nb_channels {
                if contains_subframe[c] {
                    let chan = &mut self.channel[c];
                    if chan.num_subframes >= MAX_SUBFRAMES {
                        return Err(());
                    }
                    chan.subframe_len[chan.num_subframes] = subframe_len as u16;
                    num_samples[c] += subframe_len;
                    chan.num_subframes += 1;
                    if num_samples[c] > self.samples_per_frame {
                        return Err(());
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }

            if min_channel_len >= self.samples_per_frame {
                break;
            }
        }

        for c in 0..self.nb_channels {
            let mut offset = 0usize;
            for i in 0..self.channel[c].num_subframes {
                self.channel[c].subframe_offset[i] = offset as u16;
                offset += self.channel[c].subframe_len[i] as usize;
            }
        }
        Ok(())
    }

    /// `decode_decorrelation_matrix`.
    fn decode_decorrelation_matrix(&mut self, gb: &mut GetBitContext, g: usize) -> Result<(), ()> {
        let mut rotation_offset = [0u8; WMAPRO_MAX_CHANNELS * WMAPRO_MAX_CHANNELS];
        for v in self.chgroup[g].decorrelation_matrix.iter_mut() {
            *v = 0.0;
        }
        let num_channels = self.chgroup[g].num_channels;
        for i in 0..(num_channels * (num_channels - 1)) >> 1 {
            rotation_offset[i] = gb.get_bits(6) as u8;
        }
        for i in 0..num_channels {
            self.chgroup[g].decorrelation_matrix[num_channels * i + i] =
                if gb.get_bits1() != 0 { 1.0 } else { -1.0 };
        }
        let mut off = 0usize;
        for i in 1..num_channels {
            for x in 0..i {
                for y in 0..i + 1 {
                    let v1 = self.chgroup[g].decorrelation_matrix[x * num_channels + y];
                    let v2 = self.chgroup[g].decorrelation_matrix[i * num_channels + y];
                    let n = rotation_offset[off + x] as usize;
                    let (sinv, cosv) = if n < 32 {
                        (self.sin64[n], self.sin64[32 - n])
                    } else {
                        (self.sin64[64 - n], -self.sin64[n - 32])
                    };
                    self.chgroup[g].decorrelation_matrix[y + x * num_channels] =
                        (v1 * sinv) - (v2 * cosv);
                    self.chgroup[g].decorrelation_matrix[y + i * num_channels] =
                        (v1 * cosv) + (v2 * sinv);
                }
            }
            off += i;
        }
        Ok(())
    }

    /// `decode_channel_transform`.
    fn decode_channel_transform(&mut self, gb: &mut GetBitContext) -> Result<(), ()> {
        self.num_chgroups = 0;
        if self.nb_channels > 1 {
            let mut remaining_channels = self.channels_for_cur_subframe;
            if gb.get_bits1() != 0 {
                // upstream: avpriv_request_sample("Channel transform bit")
                return Err(());
            }
            let mut g = 0usize;
            while remaining_channels > 0 && g < self.channels_for_cur_subframe {
                self.chgroup[g].num_channels = 0;
                self.chgroup[g].transform = false;

                if remaining_channels > 2 {
                    for i in 0..self.channels_for_cur_subframe {
                        let ci = self.channel_indexes_for_cur_subframe[i];
                        if !self.channel[ci].grouped && gb.get_bits1() != 0 {
                            let n = self.chgroup[g].num_channels;
                            self.chgroup[g].channel_data[n] = ci;
                            self.chgroup[g].num_channels += 1;
                            self.channel[ci].grouped = true;
                        }
                    }
                } else {
                    self.chgroup[g].num_channels = remaining_channels;
                    let mut cd = 0usize;
                    for i in 0..self.channels_for_cur_subframe {
                        let ci = self.channel_indexes_for_cur_subframe[i];
                        if !self.channel[ci].grouped {
                            self.chgroup[g].channel_data[cd] = ci;
                            cd += 1;
                        }
                        self.channel[ci].grouped = true;
                    }
                }

                let num_channels = self.chgroup[g].num_channels;
                if num_channels == 2 {
                    if gb.get_bits1() != 0 {
                        if gb.get_bits1() != 0 {
                            // upstream: "Unknown channel transform type"
                            return Err(());
                        }
                    } else {
                        self.chgroup[g].transform = true;
                        if self.nb_channels == 2 {
                            self.chgroup[g].decorrelation_matrix[0] = 1.0;
                            self.chgroup[g].decorrelation_matrix[1] = -1.0;
                            self.chgroup[g].decorrelation_matrix[2] = 1.0;
                            self.chgroup[g].decorrelation_matrix[3] = 1.0;
                        } else {
                            // cos(pi/4)
                            self.chgroup[g].decorrelation_matrix[0] = 0.70703125;
                            self.chgroup[g].decorrelation_matrix[1] = -0.70703125;
                            self.chgroup[g].decorrelation_matrix[2] = 0.70703125;
                            self.chgroup[g].decorrelation_matrix[3] = 0.70703125;
                        }
                    }
                } else if num_channels > 2 {
                    if gb.get_bits1() != 0 {
                        self.chgroup[g].transform = true;
                        if gb.get_bits1() != 0 {
                            self.decode_decorrelation_matrix(gb, g)?;
                        } else {
                            if num_channels > 6 {
                                // upstream logs "Coupled channels > 6" and
                                // continues with a stale matrix; reject.
                                return Err(());
                            }
                            let src = DEFAULT_DECORRELATION[num_channels];
                            let n = num_channels * num_channels;
                            self.chgroup[g].decorrelation_matrix[..n]
                                .copy_from_slice(&DEFAULT_DECORRELATION_MATRICES[src..src + n]);
                        }
                    }
                }

                if self.chgroup[g].transform {
                    if gb.get_bits1() == 0 {
                        for i in 0..self.num_bands {
                            self.chgroup[g].transform_band[i] = gb.get_bits1() != 0;
                        }
                    } else {
                        self.chgroup[g].transform_band[..self.num_bands].fill(true);
                    }
                }

                remaining_channels -= self.chgroup[g].num_channels;
                g += 1;
                self.num_chgroups = g;
            }
        }
        Ok(())
    }

    /// `decode_scale_factors`.
    fn decode_scale_factors(&mut self, gb: &mut GetBitContext) -> Result<(), ()> {
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            // C: s->channel[c].scale_factors = saved_scale_factors[!idx]
            let cur = 1 - self.channel[c].scale_factor_idx;
            self.channel[c].sf_ptr = cur;

            if self.channel[c].reuse_sf {
                let sf_offsets = self.sf_offsets[self.table_idx][self.channel[c].table_idx];
                for b in 0..self.num_bands {
                    let idx = sf_offsets[b];
                    if idx >= 0 && (idx as usize) < MAX_BANDS {
                        self.channel[c].saved_scale_factors[cur][b] =
                            self.channel[c].saved_scale_factors[1 - cur][idx as usize];
                    }
                }
            }

            if self.channel[c].cur_subframe == 0 || gb.get_bits1() != 0 {
                if !self.channel[c].reuse_sf {
                    self.channel[c].scale_factor_step = gb.get_bits(2) as i32 + 1;
                    let mut val = 45 / self.channel[c].scale_factor_step;
                    for b in 0..self.num_bands {
                        val += self.sf_vlc.get(gb);
                        self.channel[c].saved_scale_factors[cur][b] = val;
                    }
                } else {
                    let mut b = 0usize;
                    while b < self.num_bands {
                        let idx = self.sf_rl_vlc.get(gb);
                        let (skip, val, sign);
                        if idx == 0 {
                            let code = gb.get_bits(14);
                            val = (code >> 6) as i32;
                            sign = (code & 1) as i32 - 1;
                            skip = ((code & 0x3f) >> 1) as usize;
                        } else if idx == 1 {
                            break;
                        } else if idx > 1 {
                            let i = idx as usize;
                            skip = *SCALE_RL_RUN.get(i).unwrap_or(&0) as usize;
                            val = *SCALE_RL_LEVEL.get(i).unwrap_or(&0) as i32;
                            sign = gb.get_bits1() as i32 - 1;
                        } else {
                            return Err(());
                        }
                        b += skip;
                        if b >= self.num_bands {
                            return Err(());
                        }
                        self.channel[c].saved_scale_factors[cur][b] += (val ^ sign) - sign;
                        b += 1;
                    }
                }
                // swap buffers; `scale_factors` keeps pointing at `cur`.
                self.channel[c].scale_factor_idx = cur;
                self.channel[c].table_idx = self.table_idx;
                self.channel[c].reuse_sf = true;
            }

            let mut max = self.channel[c].saved_scale_factors[cur][0];
            for b in 1..self.num_bands {
                max = max.max(self.channel[c].saved_scale_factors[cur][b]);
            }
            self.channel[c].max_scale_factor = max;
        }
        Ok(())
    }

    /// `decode_coeffs`.
    fn decode_coeffs(&mut self, gb: &mut GetBitContext, c: usize) -> Result<(), i32> {
        let vlctable = gb.get_bits1() as usize;
        let (run, level): (&[u16], &[f32]) = if vlctable != 0 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let vlc = &self.coef_vlc[vlctable];
        let subframe_len = self.subframe_len;
        let esc_len = self.esc_len;
        let base = self.coeffs_offset;
        let num_vec_coeffs = self.channel[c].num_vec_coeffs;
        let transmit_num_vec_coeffs = self.transmit_num_vec_coeffs;
        let mut rl_mode = false;
        let mut cur_coeff = 0usize;
        let mut num_zeros = 0usize;

        // decode vector coefficients
        while (transmit_num_vec_coeffs || !rl_mode) && cur_coeff + 3 < num_vec_coeffs {
            let mut vals = [0u32; 4];
            let idx = self.vec4_vlc.get(gb);
            if idx < 0 {
                let mut i = 0usize;
                while i < 4 {
                    let idx2 = self.vec2_vlc.get(gb);
                    if idx2 < 0 {
                        let mut v0 = self.vec1_vlc.get(gb);
                        if v0 == HUFF_VEC1_SIZE as i32 - 1 {
                            v0 = v0.wrapping_add(ff_wma_get_large_val(gb) as i32);
                        }
                        let mut v1 = self.vec1_vlc.get(gb);
                        if v1 == HUFF_VEC1_SIZE as i32 - 1 {
                            v1 = v1.wrapping_add(ff_wma_get_large_val(gb) as i32);
                        }
                        // C: av_float2int(v) with v uint32_t - convert as
                        // unsigned, not as the wrapped i32.
                        vals[i] = ((v0 as u32) as f32).to_bits();
                        vals[i + 1] = ((v1 as u32) as f32).to_bits();
                    } else {
                        vals[i] = fval_tab((idx2 >> 4) as usize);
                        vals[i + 1] = fval_tab((idx2 & 0xF) as usize);
                    }
                    i += 2;
                }
            } else {
                vals[0] = fval_tab((idx >> 12) as usize);
                vals[1] = fval_tab(((idx >> 8) & 0xF) as usize);
                vals[2] = fval_tab(((idx >> 4) & 0xF) as usize);
                vals[3] = fval_tab((idx & 0xF) as usize);
            }
            for i in 0..4 {
                if vals[i] != 0 {
                    let sign = gb.get_bits1().wrapping_sub(1);
                    let pos = base + cur_coeff;
                    if pos < self.channel[c].out.len() {
                        self.channel[c].out[pos] = f32::from_bits(vals[i] ^ (sign << 31));
                    }
                    num_zeros = 0;
                } else {
                    let pos = base + cur_coeff;
                    if pos < self.channel[c].out.len() {
                        self.channel[c].out[pos] = 0.0;
                    }
                    num_zeros += 1;
                    rl_mode |= num_zeros > (subframe_len >> 8);
                }
                cur_coeff += 1;
            }
        }

        // decode run level coded coefficients
        if cur_coeff < subframe_len {
            let pos = base + cur_coeff;
            let end = (base + subframe_len).min(self.channel[c].out.len());
            if pos < end {
                self.channel[c].out[pos..end].fill(0.0);
            }
            let end = (base + subframe_len).min(self.channel[c].out.len());
            if end > base {
                let ptr = &mut self.channel[c].out[base..end];
                let num_coefs = ptr.len() as i32;
                run_level_decode(gb, vlc, level, run, ptr, cur_coeff, num_coefs, esc_len)?;
            }
        }
        Ok(())
    }

    /// `inverse_channel_transform`.
    fn inverse_channel_transform(&mut self) {
        for g in 0..self.num_chgroups {
            if !self.chgroup[g].transform {
                continue;
            }
            let num_channels = self.chgroup[g].num_channels;
            let base = self.coeffs_offset;
            let subframe_len = self.subframe_len;
            for b in 0..self.num_bands {
                let start = self.cur_sfb_offsets[b].max(0) as usize;
                let end = (self.cur_sfb_offsets[b + 1] as usize).min(subframe_len);
                let band_on = self.chgroup[g].transform_band[b];
                if end <= start {
                    continue;
                }
                if band_on {
                    for y in start..end {
                        let mut data = [0f32; WMAPRO_MAX_CHANNELS];
                        for (k, &ci) in self.chgroup[g].channel_data[..num_channels]
                            .iter()
                            .enumerate()
                        {
                            data[k] = self.channel[ci].out[base + y];
                        }
                        for ch in 0..num_channels {
                            let mut sum = 0f32;
                            for k in 0..num_channels {
                                sum += data[k]
                                    * self.chgroup[g].decorrelation_matrix[ch * num_channels + k];
                            }
                            let ci = self.chgroup[g].channel_data[ch];
                            self.channel[ci].out[base + y] = sum;
                        }
                    }
                } else if self.nb_channels == 2 {
                    for ci in 0..2 {
                        for y in start..end {
                            self.channel[ci].out[base + y] *= 181.0 / 128.0;
                        }
                    }
                }
            }
        }
    }

    /// `wmapro_window`.
    fn wmapro_window(&mut self) {
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            let mut winlen = self.channel[c].prev_block_len;
            let mut start = self.coeffs_offset as i32 - (winlen >> 1);

            if (self.subframe_len as i32) < winlen {
                start += (winlen - self.subframe_len as i32) >> 1;
                winlen = self.subframe_len as i32;
            }

            let bits = av_log2(winlen);
            let wi = (bits - WMAPRO_BLOCK_MIN_BITS) as usize;
            let window = self.windows.get(wi).map_or(&[][..], |w| &w[..]);
            let len = (winlen >> 1) as usize;
            let start = start.max(0) as usize;
            vector_fmul_window_inplace(&mut self.channel[c].out, start, len, window);
            self.channel[c].prev_block_len = self.subframe_len as i32;
        }
    }

    /// `decode_subframe`.
    fn decode_subframe(&mut self, gb: &mut GetBitContext) -> Result<(), ()> {
        let mut offset = self.samples_per_frame;
        let mut subframe_len = self.samples_per_frame;
        let mut total_samples = self.samples_per_frame * self.nb_channels;
        let mut transmit_coeffs = false;

        // reset channel context, find next block offset/size
        for i in 0..self.nb_channels {
            self.channel[i].grouped = false;
            if offset > self.channel[i].decoded_samples {
                offset = self.channel[i].decoded_samples;
                subframe_len = self.channel[i]
                    .subframe_len
                    .get(self.channel[i].cur_subframe)
                    .copied()
                    .unwrap_or(0) as usize;
            }
        }

        self.channels_for_cur_subframe = 0;
        for i in 0..self.nb_channels {
            let cur_subframe = self.channel[i].cur_subframe;
            total_samples -= self.channel[i].decoded_samples;
            let sl = self.channel[i]
                .subframe_len
                .get(cur_subframe)
                .copied()
                .unwrap_or(0) as usize;
            if offset == self.channel[i].decoded_samples && subframe_len == sl {
                total_samples -= sl;
                self.channel[i].decoded_samples += sl;
                self.channel_indexes_for_cur_subframe[self.channels_for_cur_subframe] = i;
                self.channels_for_cur_subframe += 1;
            }
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        if subframe_len == 0 {
            return Err(());
        }

        // number of scale factor bands and offsets
        self.table_idx = av_log2((self.samples_per_frame / subframe_len) as i32) as usize;
        self.num_bands = self.num_sfb[self.table_idx].max(0) as usize;
        self.cur_sfb_offsets = self.sfb_offsets[self.table_idx];
        let cur_subwoofer_cutoff = self.subwoofer_cutoffs[self.table_idx];

        offset += self.samples_per_frame >> 1;
        self.coeffs_offset = offset;
        self.subframe_len = subframe_len;
        self.esc_len = av_log2(subframe_len as i32 - 1) + 1;

        // skip extended header if any
        if gb.get_bits1() != 0 {
            let mut num_fill_bits = gb.get_bits(2) as i32;
            if num_fill_bits == 0 {
                let len = gb.get_bits(4) as i32;
                num_fill_bits = gb.get_bitsz(len) as i32 + 1;
            }
            if gb.get_bits_count() + num_fill_bits > self.num_saved_bits {
                return Err(());
            }
            gb.skip_bits_long(num_fill_bits);
        }

        // reserved bit
        if gb.get_bits1() != 0 {
            return Err(());
        }

        if self.decode_channel_transform(gb).is_err() {
            return Err(());
        }

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            self.channel[c].transmit_coefs = gb.get_bits1() != 0;
            if self.channel[c].transmit_coefs {
                transmit_coeffs = true;
            }
        }

        if transmit_coeffs {
            let mut quant_step = (90 * self.bits_per_sample) >> 4;

            self.transmit_num_vec_coeffs = gb.get_bits1() != 0;
            if self.transmit_num_vec_coeffs {
                let num_bits = av_log2(((self.subframe_len + 3) / 4) as i32) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes_for_cur_subframe[i];
                    let num_vec_coeffs = (gb.get_bits(num_bits) as usize) << 2;
                    if num_vec_coeffs > self.subframe_len {
                        return Err(());
                    }
                    self.channel[c].num_vec_coeffs = num_vec_coeffs;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes_for_cur_subframe[i];
                    self.channel[c].num_vec_coeffs = self.subframe_len;
                }
            }

            // quantization step
            let mut step = gb.get_sbits(6);
            quant_step += step;
            if step == -32 || step == 31 {
                let sign = (step == 31) as i32 - 1;
                let mut quant = 0i32;
                loop {
                    if gb.get_bits_count() + 5 >= self.num_saved_bits {
                        break;
                    }
                    step = gb.get_bits(5) as i32;
                    if step != 31 {
                        break;
                    }
                    quant += 31;
                }
                quant_step += ((quant + step) ^ sign) - sign;
            }

            // quantization step modifiers per channel
            if self.channels_for_cur_subframe == 1 {
                let c = self.channel_indexes_for_cur_subframe[0];
                self.channel[c].quant_step = quant_step;
            } else {
                let modifier_len = gb.get_bits(3) as i32;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes_for_cur_subframe[i];
                    self.channel[c].quant_step = quant_step;
                    if gb.get_bits1() != 0 {
                        if modifier_len > 0 {
                            self.channel[c].quant_step += gb.get_bits(modifier_len) as i32 + 1;
                        } else {
                            self.channel[c].quant_step += 1;
                        }
                    }
                }
            }

            self.decode_scale_factors(gb)?;
        }

        // parse coefficients
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            if self.channel[c].transmit_coefs && gb.get_bits_count() < self.num_saved_bits {
                self.decode_coeffs(gb, c).map_err(|_| ())?;
            } else {
                let base = self.coeffs_offset;
                let end = (base + subframe_len).min(self.channel[c].out.len());
                if base < end {
                    self.channel[c].out[base..end].fill(0.0);
                }
            }
        }

        if transmit_coeffs {
            let tx = (av_log2(subframe_len as i32) - WMAPRO_BLOCK_MIN_BITS) as usize;

            self.inverse_channel_transform();

            for i in 0..self.channels_for_cur_subframe {
                let c = self.channel_indexes_for_cur_subframe[i];

                if c as i32 == self.lfe_channel {
                    let cutoff = cur_subwoofer_cutoff.max(0) as usize;
                    if cutoff < subframe_len {
                        self.tmp[cutoff..subframe_len].fill(0.0);
                    }
                }

                // inverse quantization and rescaling
                let base = self.coeffs_offset;
                let sf_idx = self.channel[c].sf_ptr;
                for b in 0..self.num_bands {
                    let end = (self.cur_sfb_offsets[b + 1] as usize).min(subframe_len);
                    let sf = self.channel[c].saved_scale_factors[sf_idx][b];
                    let exp = self.channel[c].quant_step
                        - (self.channel[c].max_scale_factor - sf)
                            * self.channel[c].scale_factor_step;
                    let quant = ff_exp10(exp as f64 / 20.0) as f32;
                    let start = self.cur_sfb_offsets[b].max(0) as usize;
                    for k in start..end {
                        if base + k < self.channel[c].out.len() && k < self.tmp.len() {
                            self.tmp[k] = self.channel[c].out[base + k] * quant;
                        }
                    }
                }

                // apply imdct
                if let Some(m) = self.mdct.get(tx) {
                    let end = (base + subframe_len).min(self.channel[c].out.len());
                    m.imdct_half(
                        &mut self.channel[c].out[base..end],
                        &self.tmp[..subframe_len],
                    );
                }
            }
        }

        // window and overlap-add
        self.wmapro_window();

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            if self.channel[c].cur_subframe >= self.channel[c].num_subframes {
                return Err(());
            }
            self.channel[c].cur_subframe += 1;
        }
        Ok(())
    }

    /// `decode_frame`. Returns the trailer bit (more frames in this packet).
    fn decode_frame(
        &mut self,
        gb: &mut GetBitContext,
        samples: &mut [Vec<f32>; WMAPRO_MAX_CHANNELS],
        got: &mut bool,
    ) -> i32 {
        let mut len = 0i32;
        if self.len_prefix {
            len = gb.get_bits(self.log2_frame_size) as i32;
        }

        if self.decode_tilehdr(gb).is_err() {
            self.packet_loss = true;
            return 0;
        }

        // postproc transform
        if self.nb_channels > 1 && gb.get_bits1() != 0 {
            if gb.get_bits1() != 0 {
                for _ in 0..self.nb_channels * self.nb_channels {
                    gb.skip_bits(4);
                }
            }
        }

        // drc info
        if self.dynamic_range_compression {
            self.drc_gain = gb.get_bits(8) as u8;
        }

        if gb.get_bits1() != 0 {
            if gb.get_bits1() != 0 {
                self.trim_start =
                    gb.get_bits(av_log2((self.samples_per_frame * 2) as i32)) as usize;
            }
            if gb.get_bits1() != 0 {
                self.trim_end = gb.get_bits(av_log2((self.samples_per_frame * 2) as i32)) as usize;
            }
        } else {
            self.trim_start = 0;
            self.trim_end = 0;
        }

        // reset subframe states
        self.parsed_all_subframes = false;
        for i in 0..self.nb_channels {
            self.channel[i].decoded_samples = 0;
            self.channel[i].cur_subframe = 0;
            self.channel[i].reuse_sf = false;
        }

        // decode all subframes
        while !self.parsed_all_subframes {
            if self.decode_subframe(gb).is_err() {
                self.packet_loss = true;
                return 0;
            }
        }

        // copy samples to the output buffer
        for i in 0..self.nb_channels {
            let n = self.samples_per_frame.min(samples[i].len());
            samples[i][..n].copy_from_slice(&self.channel[i].out[..n]);
        }

        // reuse second half of the IMDCT output for the next frame
        let spf = self.samples_per_frame;
        for i in 0..self.nb_channels {
            self.channel[i].out.copy_within(spf..spf + spf / 2, 0);
        }

        if self.skip_frame {
            self.skip_frame = false;
            *got = false;
        } else {
            *got = true;
        }

        if self.len_prefix {
            if len != (gb.get_bits_count() - self.frame_offset) + 2 {
                self.packet_loss = true;
                return 0;
            }
            gb.skip_bits_long(len - (gb.get_bits_count() - self.frame_offset) - 1);
        } else {
            while gb.get_bits_count() < self.num_saved_bits && gb.get_bits1() == 0 {}
        }

        let more_frames = gb.get_bits1() as i32;
        self.frame_num += 1;
        more_frames
    }

    fn make_frame(&self, samples: &[Vec<f32>], nb_samples: usize, pts: i64) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = self.nb_channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.pts = pts;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = self.channel_mask as u64;
        for ch in 0..self.nb_channels {
            let n = nb_samples.min(samples[ch].len());
            let bytes: Vec<u8> = samples[ch][..n]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            frame.linesize[ch] = bytes.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        frame
    }

    /// `decode_packet` for the WMAPRO paths (XMA stream handling omitted).
    /// Returns `(bytes consumed, decoded frame)` like the C callback's
    /// `consumed` return plus `got_frame_ptr`; callers feed the remainder
    /// back in, mirroring `decode_simple_internal`.
    fn decode_packet(&mut self, data: &[u8], pts: i64) -> Result<(i32, Option<AVFrame>), i32> {
        let mut samples: [Vec<f32>; WMAPRO_MAX_CHANNELS] = std::array::from_fn(|_| Vec::new());
        let mut got = false;
        let spf = self.samples_per_frame;
        // ff_get_buffer allocates the output frame before decode_packet runs.
        for s in samples.iter_mut().take(self.nb_channels) {
            *s = vec![0f32; spf];
        }

        if data.is_empty() {
            self.packet_done = false;
            if self.eof_done {
                return Ok((0, None));
            }
            for i in 0..self.nb_channels {
                samples[i][..spf / 2].copy_from_slice(&self.channel[i].out[..spf / 2]);
            }
            self.eof_done = true;
            self.packet_done = true;
            got = true;
            return Ok((0, self.finish_frame(&mut samples, &mut got, spf, pts)));
        } else {
            let mut pgb;
            if self.packet_done || self.packet_loss {
                self.packet_done = false;

                if data.len() < self.block_align as usize {
                    self.packet_loss = true;
                    return Err(AVERROR_INVALIDDATA);
                }
                self.next_packet_start = data.len() as i32 - self.block_align;
                let buf_size = self.block_align as usize;
                self.buf_bit_size = (buf_size as i32) << 3;

                pgb = GetBitContext::init_get_bits(&data[..buf_size]);
                let packet_sequence_number = pgb.get_bits(4) as u8;
                pgb.skip_bits(2);
                let mut num_bits_prev_frame = pgb.get_bits(self.log2_frame_size) as i32;

                if !self.packet_loss
                    && (self.packet_sequence_number.wrapping_add(1) & 0xF) != packet_sequence_number
                {
                    self.packet_loss = true;
                }
                self.packet_sequence_number = packet_sequence_number;

                if num_bits_prev_frame > 0 {
                    let remaining_packet_bits = self.buf_bit_size - pgb.get_bits_count();
                    if num_bits_prev_frame >= remaining_packet_bits {
                        num_bits_prev_frame = remaining_packet_bits;
                        self.packet_done = true;
                    }
                    self.save_bits(&mut pgb, num_bits_prev_frame, true);
                    if !self.packet_loss {
                        self.decode_frame_from_reservoir(&mut samples, &mut got);
                    }
                } else if self.num_saved_bits - self.frame_offset > 0 {
                    // ignore previously saved bits
                }

                if self.packet_loss {
                    self.num_saved_bits = 0;
                    self.packet_loss = false;
                }
            } else {
                if (data.len() as i32) < self.next_packet_start {
                    self.packet_loss = true;
                    return Err(AVERROR_INVALIDDATA);
                }
                // C: init_get_bits8(gb, avpkt->data, avpkt->size - next_packet_start)
                // - the reader starts at the packet data, only its length is
                // reduced by next_packet_start.
                let size = data.len() - self.next_packet_start.max(0) as usize;
                self.buf_bit_size = (size as i32) << 3;
                pgb = GetBitContext::init_get_bits(&data[..size]);
                pgb.skip_bits(self.packet_offset);

                let mut handled = false;
                if self.len_prefix && self.remaining_bits(&pgb) > self.log2_frame_size {
                    let frame_size = pgb.show_bits(self.log2_frame_size) as i32;
                    if frame_size != 0 && frame_size <= self.remaining_bits(&pgb) {
                        self.save_bits(&mut pgb, frame_size, false);
                        if !self.packet_loss {
                            let more = self.decode_frame_from_reservoir(&mut samples, &mut got);
                            self.packet_done = more == 0;
                        }
                        handled = true;
                    }
                }
                if !handled {
                    if !self.len_prefix && self.num_saved_bits > self.gb_count {
                        let more = self.decode_frame_from_reservoir(&mut samples, &mut got);
                        self.packet_done = more == 0;
                    } else {
                        self.packet_done = true;
                    }
                }
            }

            if self.remaining_bits(&pgb) < 0 {
                self.packet_loss = true;
            }

            if self.packet_done && !self.packet_loss && self.remaining_bits(&pgb) > 0 {
                let rb = self.remaining_bits(&pgb);
                self.save_bits(&mut pgb, rb, false);
            }

            self.packet_offset = pgb.get_bits_count() & 7;

            if self.packet_loss {
                return Err(AVERROR_INVALIDDATA);
            }
            let consumed = pgb.get_bits_count() >> 3;
            return Ok((
                consumed,
                self.finish_frame(&mut samples, &mut got, spf, pts),
            ));
        }
    }

    /// Trimming and AVFrame construction tail of `decode_packet`.
    fn finish_frame(
        &mut self,
        samples: &mut [Vec<f32>; WMAPRO_MAX_CHANNELS],
        got: &mut bool,
        spf: usize,
        pts: i64,
    ) -> Option<AVFrame> {
        let mut start = 0usize;
        let mut nb = spf;
        if self.trim_start != 0 {
            if *got {
                if self.trim_start < nb {
                    start = self.trim_start;
                    nb -= self.trim_start;
                } else {
                    *got = false;
                }
            }
            self.trim_start = 0;
        }
        if self.trim_end != 0 {
            if *got {
                if self.trim_end < nb {
                    nb -= self.trim_end;
                } else {
                    *got = false;
                }
            }
            self.trim_end = 0;
        }
        if !*got {
            return None;
        }
        for ch in 0..self.nb_channels {
            let v = &samples[ch];
            let end = (start + nb).min(v.len());
            samples[ch] = v.get(start..end).unwrap_or(&[]).to_vec();
        }
        Some(self.make_frame(samples, nb, pts))
    }

    /// `flush`.
    fn flush_state(&mut self) {
        let spf = self.samples_per_frame;
        for i in 0..self.nb_channels {
            self.channel[i].out[..spf].fill(0.0);
        }
        self.packet_loss = true;
        self.eof_done = false;
        self.skip_frame = true;
        self.trim_start = 0;
        self.trim_end = 0;
    }
}

/// `fval_tab[i]`: bit pattern of `(float)i`.
fn fval_tab(i: usize) -> u32 {
    (i.min(15) as f32).to_bits()
}

/// `ff_wma_run_level_decode` version 1 (WMA Pro).
fn run_level_decode(
    gb: &mut GetBitContext,
    vlc: &Vlc,
    level_table: &[f32],
    run_table: &[u16],
    ptr: &mut [f32],
    offset0: usize,
    num_coefs: i32,
    frame_len_bits: i32,
) -> Result<(), i32> {
    let coef_mask = ptr.len().wrapping_sub(1);
    let mut offset = offset0;
    while offset < num_coefs as usize {
        let code = vlc.get(gb);
        if code > 1 {
            let code = code as usize;
            offset = offset.wrapping_add(run_table.get(code).copied().unwrap_or(0) as usize);
            let sign = gb.get_bits1() ^ 1;
            let lv = level_table.get(code).copied().unwrap_or(0.0);
            let idx = offset & coef_mask;
            if idx < ptr.len() {
                ptr[idx] = f32::from_bits(lv.to_bits() ^ (sign << 31));
            }
        } else if code == 1 {
            break; // EOB
        } else {
            // escape
            let level = ff_wma_get_large_val(gb) as i32;
            if gb.get_bits1() != 0 {
                if gb.get_bits1() != 0 {
                    if gb.get_bits1() != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    } else {
                        offset = offset
                            .wrapping_add(gb.get_bits(frame_len_bits) as usize)
                            .wrapping_add(4);
                    }
                } else {
                    offset = offset.wrapping_add(gb.get_bits(2) as usize).wrapping_add(1);
                }
            }
            let sign = gb.get_bits1() as i32 - 1;
            let val = (level ^ sign) - sign;
            let idx = offset & coef_mask;
            if idx < ptr.len() {
                ptr[idx] = val as f32;
            }
        }
        offset = offset.wrapping_add(1);
    }
    if offset > num_coefs as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// public decoder
// ---------------------------------------------------------------------------

/// WMA Pro decoder (see module docs for supported/unsupported features).
pub struct WmaProDecoder {
    par: Option<AVCodecParameters>,
    state: Option<Box<WmaProState>>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl WmaProDecoder {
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

impl Default for WmaProDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for WmaProDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let state = WmaProState::init(par)?;
        self.par = Some(par.clone());
        self.state = Some(Box::new(state));
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let state = self.state.as_mut().ok_or(-22)?;
        match packet {
            None => {
                let (_, frame) = state.decode_packet(&[], i64::MIN)?;
                if let Some(f) = frame {
                    self.queue.push_back(f);
                }
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let data = pkt.data();
                let mut pos = 0usize;
                let mut first = true;
                // decode.c re-invokes the decoder with the unconsumed tail
                // until the packet is exhausted (or nothing was consumed).
                while pos < data.len() {
                    let pts = if first { pkt.pts } else { i64::MIN };
                    first = false;
                    let (consumed, frame) = state.decode_packet(&data[pos..], pts)?;
                    if let Some(f) = frame {
                        self.queue.push_back(f);
                    }
                    if consumed <= 0 {
                        break;
                    }
                    pos += consumed as usize;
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
            s.flush_state();
        }
    }

    fn codec_id(&self) -> i32 {
        self.par.as_ref().map_or(AV_CODEC_ID_WMAPRO, |p| p.codec_id)
    }

    fn name(&self) -> &'static str {
        "wmapro"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn test_par() -> AVCodecParameters {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WMAPRO);
        par.extradata = vec![
            0x18, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0xe0, 0x00, 0x00, 0x00,
        ];
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout::from_mask(0x3);
        par.block_align = 16384;
        par.bit_rate = 287456;
        par
    }

    /// MDCT must equal the literal `ff_tx_mdct_naive_inv` formula.
    #[test]
    fn mdct_half_matches_naive_inv() {
        for &n in &[64usize, 128, 256] {
            let m = Mdct::new(n, 24);
            let src: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + 11) % 19) as f32) * 0.1 - 0.7)
                .collect();
            let mut got = vec![0f32; n];
            m.imdct_half(&mut got, &src);

            let half = n / 2;
            let phase = std::f64::consts::PI / (4.0 * n as f64);
            let scale = (1.0f64 / ((n / 2) as f64) / ((1u64 << 23) as f64)) as f32 as f64;
            for i in 0..half {
                let i_d = phase * (4.0 * half as f64 - 2.0 * i as f64 - 1.0);
                let i_u = phase * (3.0 * n as f64 + 2.0 * i as f64 + 1.0);
                let mut sum_d = 0f64;
                let mut sum_u = 0f64;
                for (j, &x) in src.iter().enumerate() {
                    let a = (2 * j + 1) as f64;
                    sum_d += (a * i_d).cos() * x as f64;
                    sum_u += (a * i_u).cos() * x as f64;
                }
                let want_d = (sum_d * scale) as f32;
                let want_u = (-sum_u * scale) as f32;
                assert!((got[i] - want_d).abs() < 1e-7, "n={n} i={i} d");
                assert!((got[i + half] - want_u).abs() < 1e-7, "n={n} i={i} u");
            }
        }
    }

    #[test]
    fn sine_windows_definition() {
        let w = sine_windows();
        assert_eq!(w.len(), WMAPRO_BLOCK_SIZES);
        for (k, win) in w.iter().enumerate() {
            let n = 1usize << (6 + k);
            assert_eq!(win.len(), n);
            for &i in &[0usize, 1, n / 2, n - 1] {
                let want =
                    ((i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64))).sin() as f32;
                assert!((win[i] - want).abs() < 1e-7);
            }
        }
    }

    fn test_par_with(mask: u32, channels: u64) -> AVCodecParameters {
        let mut par = test_par();
        par.extradata[2..6].copy_from_slice(&mask.to_le_bytes());
        par.ch_layout = ChannelLayout::from_mask(channels);
        par
    }

    #[test]
    fn header_parse() {
        let st = WmaProState::init(&test_par()).unwrap();
        assert_eq!(st.samples_per_frame, 2048);
        assert_eq!(st.max_num_subframes, 16);
        assert_eq!(st.min_samples_per_subframe, 128);
        assert_eq!(st.bits_per_sample, 24);
        assert_eq!(st.nb_channels, 2);
        assert_eq!(st.lfe_channel, -1);
        assert!(st.len_prefix);
        assert!(st.dynamic_range_compression);
        assert_eq!(st.log2_frame_size, 18);
        // 4 subframe sizes: sfb offsets monotonic, last == subframe length.
        for i in 0..5 {
            let n = st.num_sfb[i] as usize;
            assert!(n > 0);
            let mut last = 0;
            for b in 0..=n {
                assert!(st.sfb_offsets[i][b] >= last);
                last = st.sfb_offsets[i][b];
            }
            assert_eq!(st.sfb_offsets[i][n], (2048 >> i) as i32);
        }

        let st = WmaProState::init(&test_par_with(0x3f, 0x3f)).unwrap();
        assert_eq!(st.nb_channels, 6);
        assert_eq!(st.lfe_channel, 3);
    }

    #[test]
    fn header_errors() {
        let mut par = test_par();
        par.block_align = 0;
        assert_eq!(WmaProState::init(&par).err(), Some(-22));

        let mut par = test_par();
        par.extradata.truncate(10);
        assert_eq!(WmaProState::init(&par).err(), Some(AVERROR_PATCHWELCOME));

        let mut par = test_par();
        par.extradata[0..2].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(WmaProState::init(&par).err(), Some(AVERROR_PATCHWELCOME));
    }

    /// Canonical codes from lengths, written MSB-first and decoded back.
    struct BitVec {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl BitVec {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bits: 0,
            }
        }

        fn put(&mut self, v: u32, n: u32) {
            for k in (0..n).rev() {
                if self.bits & 7 == 0 {
                    self.bytes.push(0);
                }
                let byte = self.bits >> 3;
                let bit = (v >> k) & 1;
                self.bytes[byte] |= (bit as u8) << (7 - (self.bits & 7));
                self.bits += 1;
            }
        }
    }

    fn vlc_roundtrip(lens: &[i8], syms: &[i32], offset: i32, bits: u32) {
        let vlc = Vlc::from_lengths(lens, syms, offset, bits);
        let mut bv = BitVec::new();
        let mut want = Vec::new();
        let mut code: u64 = 0;
        for (i, &len) in lens.iter().enumerate() {
            let len = len as i32;
            if len > 0 {
                bv.put((code >> (32 - len)) as u32, len as u32);
                want.push(syms[i] + offset);
            }
            code += 1u64 << (32 - len.unsigned_abs());
        }
        let mut gb = GetBitContext::init_get_bits(&bv.bytes);
        for (k, &w) in want.iter().enumerate() {
            assert_eq!(vlc.get(&mut gb), w, "symbol {k}");
        }
    }

    #[test]
    fn vlc_tables_roundtrip() {
        vlc_roundtrip(&SCALE_LENS, &SCALE_SYMS, -60, SCALEVLCBITS);
        vlc_roundtrip(&SCALE_RL_LENS, &SCALE_RL_SYMS, 0, VLCBITS);
        vlc_roundtrip(&COEF0_LENS, &COEF0_SYMS_RAW, 0, VLCBITS);
        vlc_roundtrip(&COEF1_LENS, &COEF1_SYMS, 0, VLCBITS);
        vlc_roundtrip(&VEC4_LENS, &VEC4_SYMS_RAW, -1, VLCBITS);
        vlc_roundtrip(&VEC2_LENS, &VEC2_SYMS, -1, VLCBITS);
        vlc_roundtrip(&VEC1_LENS, &VEC1_SYMS, 0, VLCBITS);
    }

    /// Pseudo-random packets must never panic (fuzz guard).
    #[test]
    fn garbage_packets_do_not_panic() {
        let mut par = test_par();
        par.block_align = 2048; // small packets keep the test fast
        let mut d = WmaProDecoder::new();
        d.open(&par).unwrap();
        let mut seed = 0x1234_5678u32;
        for _ in 0..3 {
            let pkt: Vec<u8> = (0..par.block_align)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
            while d.receive_frame().is_ok() {}
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}
