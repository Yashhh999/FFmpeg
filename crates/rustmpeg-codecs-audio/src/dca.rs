//! DTS core decoder - literal port of FFmpeg release/9.1 `libavcodec/dca.c`
//! (core frame header + bitstream conversion), `dca_core.c` (core syntax,
//! ADPCM, joint subband, HF VQ, float and fixed QMF synthesis, downmix),
//! `dcadec.c` (channel layout, stereo downmix, frame entry), `dcaadpcm.h`
//! (prediction), `dcadct.c` (fixed-point inverse DCT), `dcadsp.c` and
//! `synth_filter.c` (float/fixed QMF), `dca_parser.c` (frame splitting) and
//! the `AV_TX_FLOAT_MDCT` inverse transform from `libavutil/tx_template.c`.
//! Tables from `dcadata.c`/`dcahuff.c`/`dca_sample_rate_tab.h` live in
//! `dca_tables.rs`.
//!
//! # Scope
//!
//! Backward-compatible DTS core only. The XCH/XXCH/X96 core extensions, the
//! extension sub-stream (EXSS) with its XBR/X96/XXCH/XLL/LBR assets, and the
//! XLL/LBR codecs are **not** decoded. In-core extensions are ignored
//! exactly like the C decoder with `core_only=1`; an EXSS-only packet (no
//! core frame) is rejected with `AVERROR_PATCHWELCOME`. Extension speaker
//! masks, 96 kHz upsampling and the ES downmix undo paths are therefore
//! absent. The 64-band fixed QMF (`imdct_half_64`) is omitted for the same
//! reason (it is only reachable through X96 synthesis).
//!
//! # API
//!
//! [`DcaDecoder`] implements the crate's `Decoder` trait. Two C options are
//! exposed as methods: [`DcaDecoder::set_downmix_layout`] (the `downmix`
//! AVOption) and [`DcaDecoder::set_bitexact`] (`AV_CODEC_FLAG_BITEXACT`).
//! [`DcaParser`] implements the `Parser` trait (dca_parser.c frame
//! splitting, including leading-padding trim and EXSS frame sizes) and keeps
//! the C parser's `duration` and `sample_rate` metadata accessible.
//!
//! # Output
//!
//! Two output paths, matching the C decoder:
//! - float path (C default): `AV_SAMPLE_FMT_FLTP`, `bits_per_raw_sample = 0`;
//! - fixed path (C: `AV_CODEC_FLAG_BITEXACT`, here
//!   [`DcaDecoder::set_bitexact`]): `AV_SAMPLE_FMT_S32P`.
//!
//! `AV_SAMPLE_FMT_S16P` is only produced by the C XLL decoder
//! (`dca_xll.c`), which is out of scope, so this decoder never emits it.
//! Channel order is the C default (`CHANNEL_ORDER_DEFAULT`): WAV order
//! derived from the DCA speaker mask; the `coded` order option is not
//! exposed. `nb_samples = npcmblocks * 32`.
//!
//! # Exactness
//!
//! Verified SAMPLE-EXACT (maximum absolute difference 0, every sample of
//! every frame) against system ffmpeg 9.1 with `-cpuflags 0` for:
//! pure-core FATE streams (5.1/48k, float and fixed), core-only decoding of
//! FATE X96/XCH/XXCH/XBR streams and a FATE DTS-ES stream, stereo downmix
//! (float and fixed), and native-encoder streams (mono, stereo 48k/44.1k/32k,
//! quad, 5.0, 5.1), plus streams with `filter_perfect` and the sum/difference
//! flags flipped. The float QMF uses the exact `AV_TX_FLOAT_MDCT` inverse
//! codelet (`ff_tx_mdct_inv` + split-radix FFT), not a naive transform.
//!
//! # Deliberate simplifications (documented)
//!
//! - `av_fast_malloc` growth semantics: the subband buffer is reallocated
//!   (and zeroed) whenever `npcmblocks` changes. Upstream keeps the old
//!   stride if the allocation still fits; `npcmblocks` is constant for a
//!   stream in practice.
//! - CRC checks are not performed (upstream skips them unless
//!   `err_recognition` has AV_EF_CRCCHECK/AV_EF_CAREFUL, which defaults off).
//! - The downmix matrix frame side data (`AV_FRAME_DATA_DOWNMIX_MATRIX`) is
//!   not exported because the libavutil downmix API is not ported here; the
//!   matrix-encoding side data is. Downmix coefficients are applied to the
//!   samples when a stereo downmix is requested.
//! - `AVFrame.bits_per_raw_sample` is not carried by this crate's `AVFrame`.
//! - The `profile` metadata of `dca_parse_params` is not exposed.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::unreadable_literal
)]

#[path = "dca_tables.rs"]
mod tables;

use tables::*;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser, AVERROR_EAGAIN};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::*;
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Constants (dca_core.h / dca.h)
// ---------------------------------------------------------------------------

const DCA_CHANNELS: usize = 7;
const DCA_SUBBANDS: usize = 32;
const DCA_SUBFRAMES: usize = 16;
const DCA_SUBBAND_SAMPLES: usize = 8;
const DCA_PCMBLOCK_SAMPLES: i32 = 32;
const DCA_LFE_HISTORY: usize = 8;
const DCA_ABITS_MAX: i32 = 26;
const DCA_CODE_BOOKS: usize = 10;
const DCA_ADPCM_COEFFS: usize = 4;

const DCA_SYNCWORD_CORE_BE: u32 = 0x7FFE_8001;
const DCA_SYNCWORD_CORE_LE: u32 = 0xFE7F_0180;
const DCA_SYNCWORD_CORE_14B_BE: u32 = 0x1FFF_E800;
const DCA_SYNCWORD_CORE_14B_LE: u32 = 0xFF1F_00E8;
const DCA_SYNCWORD_SUBSTREAM: u32 = 0x6458_2025;
const DCA_SYNCWORD_REV1AUX: u32 = 0x9A11_05A0;

const DCA_AMODE_COUNT: i32 = 10;

const DCA_LFE_FLAG_128: i32 = 1;
const DCA_LFE_FLAG_INVALID: i32 = 3;

const DCA_AMODE_MONO: i32 = 0;
const DCA_AMODE_STEREO_SUMDIFF: i32 = 3;
const DCA_AMODE_STEREO_TOTAL: i32 = 4;
const DCA_AMODE_2F2R: i32 = 8;

// DCADownMixType (dca.h).
const DCA_DMIX_TYPE_LORO: i32 = 1;
const DCA_DMIX_TYPE_LTRT: i32 = 2;

// DCA_FILTER_MODE_* (dca_core.h).
const DCA_FILTER_MODE_FIXED: i32 = 0x02;

// AVMatrixEncoding (channel_layout.h).
const AV_MATRIX_ENCODING_NONE: i32 = 0;
const AV_MATRIX_ENCODING_DOLBY: i32 = 1;

// Parse error codes (dca.h enum DCAParseError).
const DCA_PARSE_ERROR_SYNC_WORD: i32 = -1;
const DCA_PARSE_ERROR_DEFICIT_SAMPLES: i32 = -2;
const DCA_PARSE_ERROR_PCM_BLOCKS: i32 = -3;
const DCA_PARSE_ERROR_FRAME_SIZE: i32 = -4;
const DCA_PARSE_ERROR_AMODE: i32 = -5;
const DCA_PARSE_ERROR_SAMPLE_RATE: i32 = -6;
const DCA_PARSE_ERROR_RESERVED_BIT: i32 = -7;
const DCA_PARSE_ERROR_LFE_FLAG: i32 = -8;
const DCA_PARSE_ERROR_PCM_RES: i32 = -9;

// DCASpeaker indices (dca.h).
const DCA_SPEAKER_C: usize = 0;
const DCA_SPEAKER_L: usize = 1;
const DCA_SPEAKER_R: usize = 2;
#[allow(non_upper_case_globals)]
const DCA_SPEAKER_Ls: usize = 3;
#[allow(non_upper_case_globals)]
const DCA_SPEAKER_Rs: usize = 4;
const DCA_SPEAKER_LFE1: usize = 5;
#[allow(non_upper_case_globals)]
const DCA_SPEAKER_Cs: usize = 6;
const DCA_SPEAKER_RSV1: usize = 28;
const DCA_SPEAKER_COUNT: usize = 32;

const DCA_SPEAKER_MASK_C: u32 = 1 << DCA_SPEAKER_C;
const DCA_SPEAKER_MASK_L: u32 = 1 << DCA_SPEAKER_L;
const DCA_SPEAKER_MASK_R: u32 = 1 << DCA_SPEAKER_R;
const DCA_SPEAKER_MASK_LFE1: u32 = 1 << DCA_SPEAKER_LFE1;
#[allow(non_upper_case_globals)]
const DCA_SPEAKER_MASK_Cs: u32 = 1 << DCA_SPEAKER_Cs;
const DCA_SPEAKER_LAYOUT_MONO: u32 = DCA_SPEAKER_MASK_C;
const DCA_SPEAKER_LAYOUT_STEREO: u32 = DCA_SPEAKER_MASK_L | DCA_SPEAKER_MASK_R;
const DCA_SPEAKER_LAYOUT_5POINT0: u32 =
    DCA_SPEAKER_LAYOUT_STEREO | DCA_SPEAKER_MASK_C | (1 << DCA_SPEAKER_Ls) | (1 << DCA_SPEAKER_Rs);
const DCA_SPEAKER_LAYOUT_5POINT1: u32 = DCA_SPEAKER_LAYOUT_5POINT0 | DCA_SPEAKER_MASK_LFE1;

/// dca_core.c `prm_ch_to_spkr_map`.
const PRM_CH_TO_SPKR_MAP: [[i8; 5]; 10] = [
    [0, -1, -1, -1, -1],
    [1, 2, -1, -1, -1],
    [1, 2, -1, -1, -1],
    [1, 2, -1, -1, -1],
    [1, 2, -1, -1, -1],
    [0, 1, 2, -1, -1],
    [1, 2, 6, -1, -1],
    [0, 1, 2, 6, -1],
    [1, 2, 3, 4, -1],
    [0, 1, 2, 3, 4],
];

/// dca_core.c `audio_mode_ch_mask`.
const AUDIO_MODE_CH_MASK: [u32; 10] = [
    DCA_SPEAKER_LAYOUT_MONO,
    DCA_SPEAKER_LAYOUT_STEREO,
    DCA_SPEAKER_LAYOUT_STEREO,
    DCA_SPEAKER_LAYOUT_STEREO,
    DCA_SPEAKER_LAYOUT_STEREO,
    DCA_SPEAKER_LAYOUT_STEREO | DCA_SPEAKER_MASK_C,
    DCA_SPEAKER_LAYOUT_STEREO | DCA_SPEAKER_MASK_Cs,
    DCA_SPEAKER_LAYOUT_STEREO | DCA_SPEAKER_MASK_C | DCA_SPEAKER_MASK_Cs,
    DCA_SPEAKER_LAYOUT_STEREO | (1 << DCA_SPEAKER_Ls) | (1 << DCA_SPEAKER_Rs),
    DCA_SPEAKER_LAYOUT_STEREO | DCA_SPEAKER_MASK_C | (1 << DCA_SPEAKER_Ls) | (1 << DCA_SPEAKER_Rs),
];

const BLOCK_CODE_NBITS: [i32; 7] = [7, 10, 12, 13, 15, 17, 19];

/// dca.c `ff_dca_bits_per_sample`.
const BITS_PER_SAMPLE: [u8; 8] = [16, 16, 20, 20, 0, 24, 24, 0];

/// dcadec.c `dca2wav_norm`.
const DCA2WAV_NORM: [u8; 28] = [
    2, 0, 1, 9, 10, 3, 8, 4, 5, 9, 10, 6, 7, 12, 13, 14, 3, 6, 7, 11, 12, 14, 16, 15, 17, 8, 4, 5,
];

/// dcadec.c `dca2wav_wide`.
const DCA2WAV_WIDE: [u8; 28] = [
    2, 0, 1, 4, 5, 3, 8, 4, 5, 9, 10, 6, 7, 12, 13, 14, 3, 6, 7, 11, 12, 14, 16, 15, 17, 8, 4, 5,
];

const DCA_SPEAKER_LAYOUT_7POINT0_WIDE: u32 = AUDIO_MODE_CH_MASK[9] | (1 << 17) | (1 << 18);
const DCA_SPEAKER_LAYOUT_7POINT1_WIDE: u32 =
    DCA_SPEAKER_LAYOUT_7POINT0_WIDE | DCA_SPEAKER_MASK_LFE1;

// ---------------------------------------------------------------------------
// Integer helpers (dcamath.h)
// ---------------------------------------------------------------------------

#[inline]
fn norm_(a: i64, bits: i32) -> i32 {
    if bits > 0 {
        ((a + (1i64 << (bits - 1))) >> bits) as i32
    } else {
        a as i32
    }
}

#[inline]
fn norm13(a: i64) -> i32 {
    norm_(a, 13)
}

#[inline]
fn mul17(a: i32, b: i32) -> i32 {
    norm_(a as i64 * b as i64, 17)
}

#[inline]
fn mul15(a: i32, b: i32) -> i32 {
    norm_(a as i64 * b as i64, 15)
}

#[inline]
fn mul23(a: i32, b: i32) -> i32 {
    norm_(a as i64 * b as i64, 23)
}

#[inline]
fn clip23(a: i32) -> i32 {
    a.clamp(-(1 << 23), (1 << 23) - 1)
}

#[inline]
fn av_log2(v: i64) -> i32 {
    63 - v.leading_zeros() as i32
}

/// dca_core.h `ff_dca_core_dequantize`.
fn dequantize(
    output: &mut [i32],
    input: &[i32],
    step_size: i32,
    scale: i32,
    residual: bool,
    len: usize,
) {
    let mut step_scale = step_size as i64 * scale as i64;
    let mut shift = 0;
    if step_scale > (1 << 23) {
        shift = av_log2(step_scale >> 23) + 1;
        step_scale >>= shift;
    }
    if residual {
        for n in 0..len {
            output[n] =
                clip23(output[n].wrapping_add(norm_(input[n] as i64 * step_scale, 22 - shift)));
        }
    } else {
        for n in 0..len {
            output[n] = clip23(norm_(input[n] as i64 * step_scale, 22 - shift));
        }
    }
}

/// dcaadpcm.h `ff_dcaadpcm_predict`; `hist` holds the 4 previous samples
/// oldest-first (C: `input[DCA_ADPCM_COEFFS - 1 - i]`).
#[inline]
fn adpcm_predict(pred_vq_index: usize, hist: &[i32; DCA_ADPCM_COEFFS]) -> i32 {
    let coeff = &ADPCM_VB[pred_vq_index];
    let mut pred: i64 = 0;
    for i in 0..DCA_ADPCM_COEFFS {
        pred += hist[DCA_ADPCM_COEFFS - 1 - i] as i64 * coeff[i] as i64;
    }
    clip23(norm13(pred))
}

// ---------------------------------------------------------------------------
// VLC tables (dcahuff.c)
// ---------------------------------------------------------------------------

struct Vlcs {
    quant_index: Vec<Vec<VlcTable>>,
    bit_allocation: Vec<VlcTable>,
    scale_factor: Vec<VlcTable>,
    transition_mode: Vec<VlcTable>,
}

impl Vlcs {
    fn new() -> Self {
        let mut src_off = 0usize;
        let mk = |nb_bits: i32, n: usize, offset: i32, src_off: &mut usize| {
            let sl = &VLC_SRC_TABLES[*src_off..*src_off + n];
            let lens: Vec<i8> = sl.iter().map(|e| e[1] as i8).collect();
            let syms: Vec<i32> = sl.iter().map(|e| e[0] as i32).collect();
            *src_off += n;
            VlcTable::init_from_lengths(nb_bits, &lens, Some(&syms), offset)
                .expect("static DCA VLC tables are valid")
        };

        let mut quant_index = Vec::with_capacity(DCA_CODE_BOOKS);
        for i in 0..DCA_CODE_BOOKS {
            let mut row = Vec::new();
            for j in 0..QUANT_INDEX_GROUP_SIZE[i] as usize {
                row.push(mk(
                    BITALLOC_MAXBITS[i][j] as i32,
                    BITALLOC_SIZES[i] as usize,
                    BITALLOC_OFFSETS[i] as i32,
                    &mut src_off,
                ));
            }
            quant_index.push(row);
        }
        let mut bit_allocation = Vec::with_capacity(5);
        for i in 0..5 {
            bit_allocation.push(mk(BITALLOC_12_VLC_BITS[i] as i32, 12, 1, &mut src_off));
        }
        let mut scale_factor = Vec::with_capacity(5);
        for _ in 0..5 {
            scale_factor.push(mk(9, 129, -64, &mut src_off));
        }
        let mut transition_mode = Vec::with_capacity(4);
        for _ in 0..4 {
            transition_mode.push(mk(3, 4, 0, &mut src_off));
        }
        // The remaining source entries belong to the LBR tables, which are
        // not built here (no LBR decoding).
        debug_assert!(src_off <= VLC_SRC_TABLES.len());
        Self {
            quant_index,
            bit_allocation,
            scale_factor,
            transition_mode,
        }
    }
}

// ---------------------------------------------------------------------------
// QMF synthesis (synth_filter.c float path)
// ---------------------------------------------------------------------------

/// Inverse MDCT exactly as `av_tx_init(&imdct, &imdct_fn, AV_TX_FLOAT_MDCT,
/// inv=1, len, &scale, 0)` + `ff_tx_mdct_inv` on the portable C path
/// (`libavutil/tx_template.c`). With `-cpuflags 0` the codelet selection in
/// `ff_tx_init_subtx` picks `ff_tx_mdct_inv` (prio BASE + 64 inverse-only +
/// 16*2 factors) over `ff_tx_mdct_naive_inv` (prio MIN), backed by the
/// split-radix `ff_tx_fft*_ns` FFT of length `len/2`.
struct Mdct {
    n: usize,
    /// `s->map`, already doubled for the inverse transform.
    map: Vec<usize>,
    exp: Vec<Cpx>,
    /// Twiddle cosine tables indexed by log2(FFT length).
    tabs: Vec<Vec<f32>>,
    scratch: Vec<Cpx>,
}

impl Mdct {
    fn new(n: usize, scale_d: f64) -> Self {
        let fft_len = n >> 1;
        let inv = 1i32;
        let map: Vec<usize> = (0..fft_len)
            .map(|i| {
                let p = split_radix_permutation(i as i32, fft_len as i32, inv);
                ((-p) & (fft_len as i32 - 1)) as usize
            })
            .collect();

        // ff_tx_tab_<len>[i] = cos(i * 2*M_PI/len) as TXSample, i < len/4,
        // with a trailing zero.
        let max_log = fft_len.trailing_zeros() as usize;
        let mut tabs: Vec<Vec<f32>> = vec![Vec::new(); max_log + 1];
        for log in 3..=max_log {
            let len = 1usize << log;
            let freq = 2.0 * std::f64::consts::PI / len as f64;
            let mut t: Vec<f32> = (0..len / 4)
                .map(|i| (i as f64 * freq).cos() as f32)
                .collect();
            t.push(0.0);
            tabs[log] = t;
        }

        // ff_tx_mdct_gen_exp (scale > 0).
        let len4 = n >> 1;
        let theta = 1.0 / 8.0;
        let scale = scale_d.abs().sqrt();
        let mut exp = vec![Cpx::default(); 2 * len4];
        for i in 0..len4 {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + theta) / len4 as f64;
            exp[len4 + i] = Cpx {
                re: (alpha.cos() * scale) as f32,
                im: (alpha.sin() * scale) as f32,
            };
        }
        for i in 0..len4 {
            exp[i] = exp[len4 + map[i]];
        }

        let map = map.iter().map(|&k| k << 1).collect();

        Mdct {
            n,
            map,
            exp,
            tabs,
            scratch: vec![Cpx::default(); fft_len],
        }
    }

    /// `ff_tx_mdct_inv`: `src` is `n` coefficients, `dst` is `n` samples.
    fn imdct(&mut self, dst: &mut [f32], src: &[f32]) {
        let len2 = self.n >> 1;
        let len4 = self.n >> 2;
        let z = &mut self.scratch;
        for i in 0..len2 {
            let k = self.map[i];
            let tmp = Cpx {
                re: src[len2 * 2 - 1 - k],
                im: src[k],
            };
            let (re, im) = cmul(tmp.re, tmp.im, self.exp[i].re, self.exp[i].im);
            z[i] = Cpx { re, im };
        }

        fft_ns(z, &self.tabs);

        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let src1 = Cpx {
                re: z[i1].im,
                im: z[i1].re,
            };
            let src0 = Cpx {
                re: z[i0].im,
                im: z[i0].re,
            };
            let (re, im) = cmul(
                src1.re,
                src1.im,
                self.exp[len2 + i1].im,
                self.exp[len2 + i1].re,
            );
            z[i1].re = re;
            z[i0].im = im;
            let (re, im) = cmul(
                src0.re,
                src0.im,
                self.exp[len2 + i0].im,
                self.exp[len2 + i0].re,
            );
            z[i0].re = re;
            z[i1].im = im;
        }

        for i in 0..len2 {
            dst[2 * i] = z[i].re;
            dst[2 * i + 1] = z[i].im;
        }
    }
}

/// Float complex number used by the `av_tx` port.
#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f32,
    im: f32,
}

/// `CMUL(dre, dim, are, aim, bre, bim)`.
#[inline]
fn cmul(are: f32, aim: f32, bre: f32, bim: f32) -> (f32, f32) {
    (are * bre - aim * bim, are * bim + aim * bre)
}

/// `BF(x, y, a, b)` returns `(x, y) = (a - b, a + b)`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

fn fft2_ns(b: &mut [Cpx]) {
    let (tre, d0re) = bf(b[0].re, b[1].re);
    let (tim, d0im) = bf(b[0].im, b[1].im);
    b[0].re = d0re;
    b[0].im = d0im;
    b[1] = Cpx { re: tre, im: tim };
}

fn fft4_ns(b: &mut [Cpx]) {
    let (t3, t1) = bf(b[0].re, b[1].re);
    let (t8, t6) = bf(b[3].re, b[2].re);
    let (d2re, d0re) = bf(t1, t6);
    let (t4, t2) = bf(b[0].im, b[1].im);
    let (t7, t5) = bf(b[2].im, b[3].im);
    let (d3im, d1im) = bf(t4, t8);
    let (d3re, d1re) = bf(t3, t7);
    let (d2im, d0im) = bf(t2, t5);
    b[2].re = d2re;
    b[0].re = d0re;
    b[3].im = d3im;
    b[1].im = d1im;
    b[3].re = d3re;
    b[1].re = d1re;
    b[2].im = d2im;
    b[0].im = d0im;
}

/// `BUTTERFLIES(a0, a1, a2, a3)` from tx_template.c.
#[allow(clippy::too_many_arguments)]
fn fft_butterflies(
    z: &mut [Cpx],
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    t1: f32,
    t2: f32,
    t5_in: f32,
    t6_in: f32,
) {
    let r0 = z[a0].re;
    let i0 = z[a0].im;
    let r1 = z[a1].re;
    let i1 = z[a1].im;
    let (t3, t5) = bf(t5_in, t1);
    let (a2re, a0re) = bf(r0, t5);
    let (a3im, a1im) = bf(i1, t3);
    let (t4, t6) = bf(t2, t6_in);
    let (a3re, a1re) = bf(r1, t4);
    let (a2im, a0im) = bf(i0, t6);
    z[a2].re = a2re;
    z[a0].re = a0re;
    z[a3].im = a3im;
    z[a1].im = a1im;
    z[a3].re = a3re;
    z[a1].re = a1re;
    z[a2].im = a2im;
    z[a0].im = a0im;
}

/// `TRANSFORM(a0, a1, a2, a3, wre, wim)`.
#[allow(clippy::too_many_arguments)]
fn transform(z: &mut [Cpx], a0: usize, a1: usize, a2: usize, a3: usize, wre: f32, wim: f32) {
    let (t1, t2) = cmul(z[a2].re, z[a2].im, wre, -wim);
    let (t5, t6) = cmul(z[a3].re, z[a3].im, wre, wim);
    fft_butterflies(z, a0, a1, a2, a3, t1, t2, t5, t6);
}

fn fft8_ns(b: &mut [Cpx], tab8: &[f32]) {
    fft4_ns(&mut b[0..4]);
    let (t1, d5re) = bf(b[4].re, -b[5].re);
    let (t2, d5im) = bf(b[4].im, -b[5].im);
    let (t5, d7re) = bf(b[6].re, -b[7].re);
    let (t6, d7im) = bf(b[6].im, -b[7].im);
    b[5].re = d5re;
    b[5].im = d5im;
    b[7].re = d7re;
    b[7].im = d7im;
    fft_butterflies(b, 0, 2, 4, 6, t1, t2, t5, t6);
    transform(b, 1, 3, 5, 7, tab8[1], tab8[1]);
}

fn fft16_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let cos = &tabs[4];
    let (c1, c2, c3) = (cos[1], cos[2], cos[3]);
    fft8_ns(&mut b[0..8], &tabs[3]);
    fft4_ns(&mut b[8..12]);
    fft4_ns(&mut b[12..16]);
    let t1 = b[8].re;
    let t2 = b[8].im;
    let t5 = b[12].re;
    let t6 = b[12].im;
    fft_butterflies(b, 0, 4, 8, 12, t1, t2, t5, t6);
    transform(b, 2, 6, 10, 14, c2, c2);
    transform(b, 1, 5, 9, 13, c1, c3);
    transform(b, 3, 7, 11, 15, c3, c1);
}

/// `ff_tx_fft_sr_combine`.
fn sr_combine(z: &mut [Cpx], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut base = 0usize;
    let mut cbase = 0usize;
    let mut k = 0usize;
    while k < len {
        let w = o1 - 7 - 2 * k;
        transform(
            z,
            base,
            o1 + base,
            o2 + base,
            o3 + base,
            cos[cbase],
            cos[w + 7],
        );
        transform(
            z,
            base + 2,
            o1 + base + 2,
            o2 + base + 2,
            o3 + base + 2,
            cos[cbase + 2],
            cos[w + 5],
        );
        transform(
            z,
            base + 4,
            o1 + base + 4,
            o2 + base + 4,
            o3 + base + 4,
            cos[cbase + 4],
            cos[w + 3],
        );
        transform(
            z,
            base + 6,
            o1 + base + 6,
            o2 + base + 6,
            o3 + base + 6,
            cos[cbase + 6],
            cos[w + 1],
        );

        transform(
            z,
            base + 1,
            o1 + base + 1,
            o2 + base + 1,
            o3 + base + 1,
            cos[cbase + 1],
            cos[w + 6],
        );
        transform(
            z,
            base + 3,
            o1 + base + 3,
            o2 + base + 3,
            o3 + base + 3,
            cos[cbase + 3],
            cos[w + 4],
        );
        transform(
            z,
            base + 5,
            o1 + base + 5,
            o2 + base + 5,
            o3 + base + 5,
            cos[cbase + 5],
            cos[w + 2],
        );
        transform(
            z,
            base + 7,
            o1 + base + 7,
            o2 + base + 7,
            o3 + base + 7,
            cos[cbase + 7],
            cos[w],
        );

        base += 8;
        cbase += 8;
        k += 4;
    }
}

/// `ff_tx_fft##_ns` for any power-of-two length (split radix).
fn fft_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let n = b.len();
    match n {
        2 => fft2_ns(b),
        4 => fft4_ns(b),
        8 => fft8_ns(b, &tabs[3]),
        16 => fft16_ns(b, tabs),
        _ => {
            let n2 = n / 2;
            let n4 = n / 4;
            fft_ns(&mut b[..n2], tabs);
            fft_ns(&mut b[2 * n4..3 * n4], tabs);
            fft_ns(&mut b[3 * n4..4 * n4], tabs);
            let log = n.trailing_zeros() as usize;
            sr_combine(b, &tabs[log], n4 >> 1);
        }
    }
}

/// `split_radix_permutation` (libavutil/tx.c).
fn split_radix_permutation(i: i32, len: i32, inv: i32) -> i32 {
    let mut len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    len >>= 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
}

// ---------------------------------------------------------------------------
// Fixed-point inverse DCT (dcadct.c)
// ---------------------------------------------------------------------------

fn sum_a(input: &[i32], output: &mut [i32], len: usize) {
    for i in 0..len {
        output[i] = input[2 * i].wrapping_add(input[2 * i + 1]);
    }
}

fn sum_b(input: &[i32], output: &mut [i32], len: usize) {
    output[0] = input[0];
    for i in 1..len {
        output[i] = input[2 * i].wrapping_add(input[2 * i - 1]);
    }
}

fn sum_c(input: &[i32], output: &mut [i32], len: usize) {
    for i in 0..len {
        output[i] = input[2 * i];
    }
}

fn sum_d(input: &[i32], output: &mut [i32], len: usize) {
    output[0] = input[1];
    for i in 1..len {
        output[i] = input[2 * i - 1].wrapping_add(input[2 * i + 1]);
    }
}

const DCT_A_COS_MOD: [[i32; 8]; 8] = [
    [
        8348215, 8027397, 7398092, 6484482, 5321677, 3954362, 2435084, 822227,
    ],
    [
        8027397, 5321677, 822227, -3954362, -7398092, -8348215, -6484482, -2435084,
    ],
    [
        7398092, 822227, -6484482, -8027397, -2435084, 5321677, 8348215, 3954362,
    ],
    [
        6484482, -3954362, -8027397, 822227, 8348215, 2435084, -7398092, -5321677,
    ],
    [
        5321677, -7398092, -2435084, 8348215, -822227, -8027397, 3954362, 6484482,
    ],
    [
        3954362, -8348215, 5321677, 2435084, -8027397, 6484482, 822227, -7398092,
    ],
    [
        2435084, -6484482, 8348215, -7398092, 3954362, 822227, -5321677, 8027397,
    ],
    [
        822227, -2435084, 3954362, -5321677, 6484482, -7398092, 8027397, -8348215,
    ],
];

fn dct_a(input: &[i32], output: &mut [i32]) {
    for i in 0..8 {
        let mut res: i64 = 0;
        for j in 0..8 {
            res += DCT_A_COS_MOD[i][j] as i64 * input[j] as i64;
        }
        output[i] = norm_(res, 23);
    }
}

const DCT_B_COS_MOD: [[i32; 7]; 8] = [
    [
        8227423, 7750063, 6974873, 5931642, 4660461, 3210181, 1636536,
    ],
    [
        6974873, 3210181, -1636536, -5931642, -8227423, -7750063, -4660461,
    ],
    [
        4660461, -3210181, -8227423, -5931642, 1636536, 7750063, 6974873,
    ],
    [
        1636536, -7750063, -4660461, 5931642, 6974873, -3210181, -8227423,
    ],
    [
        -1636536, -7750063, 4660461, 5931642, -6974873, -3210181, 8227423,
    ],
    [
        -4660461, -3210181, 8227423, -5931642, -1636536, 7750063, -6974873,
    ],
    [
        -6974873, 3210181, 1636536, -5931642, 8227423, -7750063, 4660461,
    ],
    [
        -8227423, 7750063, -6974873, 5931642, -4660461, 3210181, -1636536,
    ],
];

fn dct_b(input: &[i32], output: &mut [i32]) {
    for i in 0..8 {
        let mut res: i64 = input[0] as i64 * (1i64 << 23);
        for j in 0..7 {
            res += DCT_B_COS_MOD[i][j] as i64 * input[1 + j] as i64;
        }
        output[i] = norm_(res, 23);
    }
}

const MOD_A_COS_MOD: [i32; 16] = [
    4199362, 4240198, 4323885, 4454708, 4639772, 4890013, 5221943, 5660703, -6245623, -7040975,
    -8158494, -9809974, -12450076, -17261920, -28585092, -85479984,
];

fn mod_a(input: &[i32], output: &mut [i32]) {
    for i in 0..8 {
        output[i] = mul23(MOD_A_COS_MOD[i], input[i].wrapping_add(input[8 + i]));
    }
    for (i, k) in (8..16).zip((0..8).rev()) {
        output[i] = mul23(MOD_A_COS_MOD[i], input[k].wrapping_sub(input[8 + k]));
    }
}

const MOD_B_COS_MOD: [i32; 8] = [
    4214598, 4383036, 4755871, 5425934, 6611520, 8897610, 14448934, 42791536,
];

fn mod_b(input: &mut [i32], output: &mut [i32]) {
    for i in 0..8 {
        input[8 + i] = mul23(MOD_B_COS_MOD[i], input[8 + i]);
    }
    for i in 0..8 {
        output[i] = input[i].wrapping_add(input[8 + i]);
    }
    for (i, k) in (8..16).zip((0..8).rev()) {
        output[i] = input[k].wrapping_sub(input[8 + k]);
    }
}

const MOD_C_COS_MOD: [i32; 32] = [
    1048892, 1051425, 1056522, 1064244, 1074689, 1087987, 1104313, 1123884, 1146975, 1173922,
    1205139, 1241133, 1282529, 1330095, 1384791, 1447815, -1520688, -1605358, -1704360, -1821051,
    -1959964, -2127368, -2332183, -2587535, -2913561, -3342802, -3931480, -4785806, -6133390,
    -8566050, -14253820, -42727120,
];

fn mod_c(input: &[i32], output: &mut [i32]) {
    for i in 0..16 {
        output[i] = mul23(MOD_C_COS_MOD[i], input[i].wrapping_add(input[16 + i]));
    }
    for (i, k) in (16..32).zip((0..16).rev()) {
        output[i] = mul23(MOD_C_COS_MOD[i], input[k].wrapping_sub(input[16 + k]));
    }
}

fn clp_v(input: &mut [i32], len: usize) {
    for v in input.iter_mut().take(len) {
        *v = clip23(*v);
    }
}

/// `imdct_half_32` (dcadct.c).
fn imdct_half_32(output: &mut [i32], input: &[i32]) {
    let mut buf_a = [0i32; 32];
    let mut buf_b = [0i32; 32];

    let mut mag: i32 = 0;
    for v in input.iter().take(32) {
        mag = mag.wrapping_add(v.wrapping_abs());
    }
    let shift = if mag > 0x400000 { 2 } else { 0 };
    let round = if shift > 0 { 1 << (shift - 1) } else { 0 };
    for i in 0..32 {
        buf_a[i] = (input[i].wrapping_add(round)) >> shift;
    }

    sum_a(&buf_a, &mut buf_b[0..], 16);
    sum_b(&buf_a, &mut buf_b[16..], 16);
    clp_v(&mut buf_b, 32);

    sum_a(&buf_b[0..], &mut buf_a[0..], 8);
    sum_b(&buf_b[0..], &mut buf_a[8..], 8);
    sum_c(&buf_b[16..], &mut buf_a[16..], 8);
    sum_d(&buf_b[16..], &mut buf_a[24..], 8);
    clp_v(&mut buf_a, 32);

    dct_a(&buf_a[0..], &mut buf_b[0..]);
    dct_b(&buf_a[8..], &mut buf_b[8..]);
    dct_b(&buf_a[16..], &mut buf_b[16..]);
    dct_b(&buf_a[24..], &mut buf_b[24..]);
    clp_v(&mut buf_b, 32);

    mod_a(&buf_b[0..], &mut buf_a[0..]);
    mod_b(&mut buf_b[16..], &mut buf_a[16..]);
    clp_v(&mut buf_a, 32);

    mod_c(&buf_a, &mut buf_b);

    for i in 0..32 {
        buf_b[i] = clip23(buf_b[i].wrapping_mul(1 << shift));
    }

    let mut k = 31;
    for i in 0..16 {
        output[i] = clip23(buf_b[i].wrapping_sub(buf_b[k]));
        output[16 + i] = clip23(buf_b[i].wrapping_add(buf_b[k]));
        k -= 1;
    }
}

/// Circular read from a QMF history buffer relative to `off`, wrapping once
/// at the 512-sample window (C indexes a 1024-sample buffer linearly; the
/// reachable indices never exceed one wrap, so both are equivalent).
#[inline]
fn hist_read<T: Copy>(buf: &[T; 512], off: usize, rel: i32) -> T {
    let k = off as i32 + rel;
    if k >= 512 {
        buf[(k - 512) as usize]
    } else {
        buf[k as usize]
    }
}

struct SynthState {
    /// dcadsp_data.u.flt.hist1: circular 512-sample buffer for 32 bands.
    hist1: [f32; 512],
    /// dcadsp_data.u.fix.hist1 (same C union storage, kept separately here).
    hist1_fixed: [i32; 512],
    offset: i32,
    /// dcadsp_data.u.flt.hist2.
    hist2: [f32; 32],
    /// dcadsp_data.u.fix.hist2.
    hist2_fixed: [i32; 32],
}

impl SynthState {
    fn new() -> Self {
        Self {
            hist1: [0.0; 512],
            hist1_fixed: [0; 512],
            offset: 0,
            hist2: [0.0; 32],
            hist2_fixed: [0; 32],
        }
    }

    fn reset(&mut self) {
        self.hist1 = [0.0; 512];
        self.hist1_fixed = [0; 512];
        self.offset = 0;
        self.hist2 = [0.0; 32];
        self.hist2_fixed = [0; 32];
    }

    /// synth_filter_float: 32-band float QMF.
    fn synth_filter_float(
        &mut self,
        imdct: &mut Mdct,
        window: &[f32; 512],
        out: &mut [f32; 32],
        input: &[f32; 32],
        scale: f32,
    ) {
        let off = self.offset as usize;
        imdct.imdct(&mut self.hist1[off..off + 32], input);

        for i in 0..16 {
            let mut a = self.hist2[i];
            let mut b = self.hist2[i + 16];
            let mut c = 0.0f32;
            let mut d = 0.0f32;
            let mut j = 0usize;
            while j < 512 - off {
                a += window[i + j] * -hist_read(&self.hist1, off, (15 - i) as i32 + j as i32);
                b += window[i + j + 16] * hist_read(&self.hist1, off, i as i32 + j as i32);
                c += window[i + j + 32] * hist_read(&self.hist1, off, (16 + i) as i32 + j as i32);
                d += window[i + j + 48] * hist_read(&self.hist1, off, (31 - i) as i32 + j as i32);
                j += 64;
            }
            while j < 512 {
                a += window[i + j] * -hist_read(&self.hist1, off, (15 - i) as i32 + j as i32 - 512);
                b += window[i + j + 16] * hist_read(&self.hist1, off, i as i32 + j as i32 - 512);
                c += window[i + j + 32]
                    * hist_read(&self.hist1, off, (16 + i) as i32 + j as i32 - 512);
                d += window[i + j + 48]
                    * hist_read(&self.hist1, off, (31 - i) as i32 + j as i32 - 512);
                j += 64;
            }
            out[i] = a * scale;
            out[i + 16] = b * scale;
            self.hist2[i] = c;
            self.hist2[i + 16] = d;
        }

        self.offset = (off as i32 - 32) & 511;
    }

    /// synth_filter_fixed (synth_filter.c).
    fn synth_filter_fixed(&mut self, window: &[i32; 512], out: &mut [i32; 32], input: &[i32; 32]) {
        let off = self.offset as usize;
        imdct_half_32(&mut self.hist1_fixed[off..off + 32], input);

        for i in 0..16 {
            let mut a = self.hist2_fixed[i] as i64 * (1i64 << 21);
            let mut b = self.hist2_fixed[i + 16] as i64 * (1i64 << 21);
            let mut c = 0i64;
            let mut d = 0i64;
            let mut j = 0usize;
            while j < 512 - off {
                a += window[i + j] as i64
                    * hist_read(&self.hist1_fixed, off, i as i32 + j as i32) as i64;
                b += window[i + j + 16] as i64
                    * hist_read(&self.hist1_fixed, off, (15 - i) as i32 + j as i32) as i64;
                c += window[i + j + 32] as i64
                    * hist_read(&self.hist1_fixed, off, (16 + i) as i32 + j as i32) as i64;
                d += window[i + j + 48] as i64
                    * hist_read(&self.hist1_fixed, off, (31 - i) as i32 + j as i32) as i64;
                j += 64;
            }
            while j < 512 {
                a += window[i + j] as i64
                    * hist_read(&self.hist1_fixed, off, i as i32 + j as i32 - 512) as i64;
                b += window[i + j + 16] as i64
                    * hist_read(&self.hist1_fixed, off, (15 - i) as i32 + j as i32 - 512) as i64;
                c += window[i + j + 32] as i64
                    * hist_read(&self.hist1_fixed, off, (16 + i) as i32 + j as i32 - 512) as i64;
                d += window[i + j + 48] as i64
                    * hist_read(&self.hist1_fixed, off, (31 - i) as i32 + j as i32 - 512) as i64;
                j += 64;
            }
            out[i] = clip23(norm_(a, 21));
            out[i + 16] = clip23(norm_(b, 21));
            self.hist2_fixed[i] = norm_(c, 21);
            self.hist2_fixed[i + 16] = norm_(d, 21);
        }

        self.offset = (off as i32 - 32) & 511;
    }
}

// ---------------------------------------------------------------------------
// Core frame header (dca.c)
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct DcaFrameHeader {
    normal_frame: bool,
    deficit_samples: i32,
    crc_present: bool,
    npcmblocks: i32,
    frame_size: i32,
    audio_mode: i32,
    sr_code: i32,
    br_code: i32,
    drc_present: bool,
    ts_present: bool,
    aux_present: bool,
    hdcd_master: bool,
    ext_audio_type: i32,
    ext_audio_present: bool,
    sync_ssf: bool,
    lfe_present: i32,
    predictor_history: bool,
    filter_perfect: bool,
    encoder_rev: i32,
    copy_hist: i32,
    pcmr_code: i32,
    sumdiff_front: bool,
    sumdiff_surround: bool,
    dn_code: i32,
}

/// `ff_dca_parse_core_frame_header`; returns a DCA_PARSE_ERROR_* code on
/// failure (fields parsed before the error stay filled in, as in C).
fn parse_core_frame_header(h: &mut DcaFrameHeader, gb: &mut GetBitContext) -> i32 {
    if gb.get_bits_long(32) != DCA_SYNCWORD_CORE_BE {
        return DCA_PARSE_ERROR_SYNC_WORD;
    }
    h.normal_frame = gb.get_bits1() != 0;
    h.deficit_samples = gb.get_bits(5) as i32 + 1;
    if h.deficit_samples != DCA_PCMBLOCK_SAMPLES {
        return DCA_PARSE_ERROR_DEFICIT_SAMPLES;
    }
    h.crc_present = gb.get_bits1() != 0;
    h.npcmblocks = gb.get_bits(7) as i32 + 1;
    if h.npcmblocks & (DCA_SUBBAND_SAMPLES as i32 - 1) != 0 {
        return DCA_PARSE_ERROR_PCM_BLOCKS;
    }
    h.frame_size = gb.get_bits(14) as i32 + 1;
    if h.frame_size < 96 {
        return DCA_PARSE_ERROR_FRAME_SIZE;
    }
    h.audio_mode = gb.get_bits(6) as i32;
    if h.audio_mode >= DCA_AMODE_COUNT {
        return DCA_PARSE_ERROR_AMODE;
    }
    h.sr_code = gb.get_bits(4) as i32;
    if SAMPLE_RATES[h.sr_code as usize] == 0 {
        return DCA_PARSE_ERROR_SAMPLE_RATE;
    }
    h.br_code = gb.get_bits(5) as i32;
    if gb.get_bits1() != 0 {
        return DCA_PARSE_ERROR_RESERVED_BIT;
    }
    h.drc_present = gb.get_bits1() != 0;
    h.ts_present = gb.get_bits1() != 0;
    h.aux_present = gb.get_bits1() != 0;
    h.hdcd_master = gb.get_bits1() != 0;
    h.ext_audio_type = gb.get_bits(3) as i32;
    h.ext_audio_present = gb.get_bits1() != 0;
    h.sync_ssf = gb.get_bits1() != 0;
    h.lfe_present = gb.get_bits(2) as i32;
    if h.lfe_present == DCA_LFE_FLAG_INVALID {
        return DCA_PARSE_ERROR_LFE_FLAG;
    }
    h.predictor_history = gb.get_bits1() != 0;
    if h.crc_present {
        gb.skip_bits(16);
    }
    h.filter_perfect = gb.get_bits1() != 0;
    h.encoder_rev = gb.get_bits(4) as i32;
    h.copy_hist = gb.get_bits(2) as i32;
    h.pcmr_code = gb.get_bits(3) as i32;
    if BITS_PER_SAMPLE[h.pcmr_code as usize] == 0 {
        return DCA_PARSE_ERROR_PCM_RES;
    }
    h.sumdiff_front = gb.get_bits1() != 0;
    h.sumdiff_surround = gb.get_bits1() != 0;
    h.dn_code = gb.get_bits(4) as i32;
    0
}

/// `avpriv_dca_convert_bitstream` (dca.c): normalize BE/LE/14-bit core
/// sync words to big-endian 16-bit core framing.
fn convert_bitstream(src: &[u8], max_size: usize) -> Result<Vec<u8>, i32> {
    use rustmpeg_bitstream::writer::PutBitContext;

    if src.len() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let src_size = src.len().min(max_size);
    let mrk = u32::from_be_bytes([src[0], src[1], src[2], src[3]]);
    match mrk {
        DCA_SYNCWORD_CORE_BE => Ok(src[..src_size].to_vec()),
        DCA_SYNCWORD_CORE_LE => {
            let mut dst = vec![0u8; src_size];
            let mut i = 0;
            while i < (src_size + 1) >> 1 {
                let lo = src.get(2 * i).copied().unwrap_or(0);
                let hi = src.get(2 * i + 1).copied().unwrap_or(0);
                dst[2 * i] = hi;
                if 2 * i + 1 < src_size {
                    dst[2 * i + 1] = lo;
                }
                i += 1;
            }
            Ok(dst)
        }
        DCA_SYNCWORD_CORE_14B_BE | DCA_SYNCWORD_CORE_14B_LE => {
            let mut pb = PutBitContext::new();
            let be = mrk == DCA_SYNCWORD_CORE_14B_BE;
            let mut i = 0;
            while i < (src_size + 1) >> 1 {
                let a = src.get(2 * i).copied().unwrap_or(0);
                let b = src.get(2 * i + 1).copied().unwrap_or(0);
                let w = if be {
                    u16::from_be_bytes([a, b])
                } else {
                    u16::from_le_bytes([a, b])
                };
                pb.put_bits(14, (w & 0x3FFF) as u64);
                i += 1;
            }
            pb.flush_put_bits();
            Ok(pb.output().to_vec())
        }
        _ => Err(AVERROR_INVALIDDATA),
    }
}

// ---------------------------------------------------------------------------
// Core decoder state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HeaderType {
    Core,
}

struct DcaCore {
    // Bit stream header (dca_core.h)
    crc_present: bool,
    npcmblocks: i32,
    frame_size: i32,
    audio_mode: i32,
    sample_rate: i32,
    bit_rate: i32,
    drc_present: bool,
    ts_present: bool,
    aux_present: bool,
    ext_audio_present: bool,
    sync_ssf: bool,
    lfe_present: i32,
    predictor_history: bool,
    filter_perfect: bool,
    es_format: bool,
    sumdiff_front: bool,
    sumdiff_surround: bool,

    // Primary audio coding header
    nsubframes: i32,
    nchannels: i32,
    ch_mask: u32,
    nsubbands: [i32; DCA_CHANNELS],
    subband_vq_start: [i32; DCA_CHANNELS],
    joint_intensity_index: [i32; DCA_CHANNELS],
    transition_mode_sel: [i32; DCA_CHANNELS],
    scale_factor_sel: [i32; DCA_CHANNELS],
    bit_allocation_sel: [i32; DCA_CHANNELS],
    quant_index_sel: [[i32; DCA_CODE_BOOKS]; DCA_CHANNELS],
    scale_factor_adj: [[i32; DCA_CODE_BOOKS]; DCA_CHANNELS],

    // Side information
    nsubsubframes: [i32; DCA_SUBFRAMES],
    prediction_mode: [[i32; DCA_SUBBANDS]; DCA_CHANNELS],
    prediction_vq_index: [[i32; DCA_SUBBANDS]; DCA_CHANNELS],
    bit_allocation: [[i32; DCA_SUBBANDS]; DCA_CHANNELS],
    transition_mode: [[[i32; DCA_SUBBANDS]; DCA_CHANNELS]; DCA_SUBFRAMES],
    scale_factors: [[[i32; 2]; DCA_SUBBANDS]; DCA_CHANNELS],
    joint_scale_sel: [i32; DCA_CHANNELS],
    joint_scale_factors: [[i32; DCA_SUBBANDS]; DCA_CHANNELS],

    // Auxiliary data
    prim_dmix_embedded: bool,
    prim_dmix_type: i32,
    prim_dmix_coeff: [i32; 32],

    // Requested channel layout for downmix (DCAContext.request_channel_layout)
    request_channel_layout: u32,
    request_mask: u32,

    // Sample buffers
    subband: Vec<Vec<Vec<i32>>>,
    subband_npcmblocks: i32,
    lfe_samples: Vec<i32>,

    // DSP
    synth: Vec<SynthState>,
    imdct: Mdct,
    filter_mode: i32,

    // Output
    output_rate: i32,
    npcmsamples: i32,

    vlcs: Vlcs,
}

impl DcaCore {
    fn new() -> Self {
        Self {
            crc_present: false,
            npcmblocks: 0,
            frame_size: 0,
            audio_mode: 0,
            sample_rate: 0,
            bit_rate: 0,
            drc_present: false,
            ts_present: false,
            aux_present: false,
            ext_audio_present: false,
            sync_ssf: false,
            lfe_present: 0,
            predictor_history: false,
            filter_perfect: false,
            es_format: false,
            sumdiff_front: false,
            sumdiff_surround: false,
            nsubframes: 0,
            nchannels: 0,
            ch_mask: 0,
            nsubbands: [0; DCA_CHANNELS],
            subband_vq_start: [0; DCA_CHANNELS],
            joint_intensity_index: [0; DCA_CHANNELS],
            transition_mode_sel: [0; DCA_CHANNELS],
            scale_factor_sel: [0; DCA_CHANNELS],
            bit_allocation_sel: [0; DCA_CHANNELS],
            quant_index_sel: [[0; DCA_CODE_BOOKS]; DCA_CHANNELS],
            scale_factor_adj: [[0; DCA_CODE_BOOKS]; DCA_CHANNELS],
            nsubsubframes: [0; DCA_SUBFRAMES],
            prediction_mode: [[0; DCA_SUBBANDS]; DCA_CHANNELS],
            prediction_vq_index: [[0; DCA_SUBBANDS]; DCA_CHANNELS],
            bit_allocation: [[0; DCA_SUBBANDS]; DCA_CHANNELS],
            transition_mode: [[[0; DCA_SUBBANDS]; DCA_CHANNELS]; DCA_SUBFRAMES],
            scale_factors: [[[0; 2]; DCA_SUBBANDS]; DCA_CHANNELS],
            joint_scale_sel: [0; DCA_CHANNELS],
            joint_scale_factors: [[0; DCA_SUBBANDS]; DCA_CHANNELS],
            prim_dmix_embedded: false,
            prim_dmix_type: 0,
            prim_dmix_coeff: [0; 32],
            request_channel_layout: 0,
            request_mask: 0,
            subband: Vec::new(),
            subband_npcmblocks: -1,
            lfe_samples: Vec::new(),
            synth: (0..DCA_CHANNELS).map(|_| SynthState::new()).collect(),
            imdct: Mdct::new(32, 1.0),
            filter_mode: 0,
            output_rate: 0,
            npcmsamples: 0,
            vlcs: Vlcs::new(),
        }
    }

    fn flush(&mut self) {
        for ch in self.subband.iter_mut() {
            for band in ch.iter_mut() {
                band.fill(0);
            }
        }
        for v in self.lfe_samples.iter_mut() {
            *v = 0;
        }
        for s in self.synth.iter_mut() {
            s.reset();
        }
    }

    fn erase_adpcm_history(&mut self) {
        for ch in 0..DCA_CHANNELS {
            for band in 0..DCA_SUBBANDS {
                if let Some(b) = self.subband.get_mut(ch).and_then(|c| c.get_mut(band)) {
                    b[..DCA_ADPCM_COEFFS].fill(0);
                }
            }
        }
    }

    fn alloc_sample_buffer(&mut self) -> Result<(), i32> {
        if self.subband_npcmblocks != self.npcmblocks {
            let n = DCA_ADPCM_COEFFS + self.npcmblocks as usize;
            self.subband = (0..DCA_CHANNELS)
                .map(|_| (0..DCA_SUBBANDS).map(|_| vec![0i32; n]).collect())
                .collect();
            self.lfe_samples = vec![0i32; DCA_LFE_HISTORY + self.npcmblocks as usize / 2];
            self.subband_npcmblocks = self.npcmblocks;
        }
        if !self.predictor_history {
            self.erase_adpcm_history();
        }
        Ok(())
    }

    // -- frame header -------------------------------------------------------

    fn parse_frame_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let mut h = DcaFrameHeader::default();
        let err = parse_core_frame_header(&mut h, gb);
        if err < 0 {
            return Err(match err {
                DCA_PARSE_ERROR_DEFICIT_SAMPLES => {
                    if h.normal_frame {
                        AVERROR_INVALIDDATA
                    } else {
                        rustmpeg_util::error::AVERROR_PATCHWELCOME
                    }
                }
                DCA_PARSE_ERROR_PCM_BLOCKS => {
                    if h.npcmblocks < 6 || h.normal_frame {
                        AVERROR_INVALIDDATA
                    } else {
                        rustmpeg_util::error::AVERROR_PATCHWELCOME
                    }
                }
                DCA_PARSE_ERROR_AMODE => rustmpeg_util::error::AVERROR_PATCHWELCOME,
                _ => AVERROR_INVALIDDATA,
            });
        }

        self.crc_present = h.crc_present;
        self.npcmblocks = h.npcmblocks;
        self.frame_size = h.frame_size;
        self.audio_mode = h.audio_mode;
        self.sample_rate = SAMPLE_RATES[h.sr_code as usize] as i32;
        self.bit_rate = BIT_RATES[h.br_code as usize] as i32;
        self.drc_present = h.drc_present;
        self.ts_present = h.ts_present;
        self.aux_present = h.aux_present;
        self.ext_audio_present = h.ext_audio_present;
        self.sync_ssf = h.sync_ssf;
        self.lfe_present = h.lfe_present;
        self.predictor_history = h.predictor_history;
        self.filter_perfect = h.filter_perfect;
        self.es_format = h.pcmr_code & 1 != 0;
        self.sumdiff_front = h.sumdiff_front;
        self.sumdiff_surround = h.sumdiff_surround;
        Ok(())
    }

    // -- coding header ------------------------------------------------------

    fn parse_coding_header(
        &mut self,
        gb: &mut GetBitContext,
        header: HeaderType,
    ) -> Result<(), i32> {
        debug_assert_eq!(header, HeaderType::Core);
        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.nsubframes = gb.get_bits(4) as i32 + 1;
        self.nchannels = gb.get_bits(3) as i32 + 1;
        if self.nchannels != CHANNELS[self.audio_mode as usize] as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ch_mask = AUDIO_MODE_CH_MASK[self.audio_mode as usize];
        if self.lfe_present != 0 {
            self.ch_mask |= DCA_SPEAKER_MASK_LFE1;
        }
        let nch = self.nchannels as usize;

        for ch in 0..nch {
            self.nsubbands[ch] = gb.get_bits(5) as i32 + 2;
            if self.nsubbands[ch] > DCA_SUBBANDS as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        for ch in 0..nch {
            self.subband_vq_start[ch] = gb.get_bits(5) as i32 + 1;
        }
        for ch in 0..nch {
            let n = gb.get_bits(3) as i32;
            if n > self.nchannels {
                return Err(AVERROR_INVALIDDATA);
            }
            self.joint_intensity_index[ch] = n;
        }
        for ch in 0..nch {
            self.transition_mode_sel[ch] = gb.get_bits(2) as i32;
        }
        for ch in 0..nch {
            self.scale_factor_sel[ch] = gb.get_bits(3) as i32;
            if self.scale_factor_sel[ch] == 7 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        for ch in 0..nch {
            self.bit_allocation_sel[ch] = gb.get_bits(3) as i32;
            if self.bit_allocation_sel[ch] == 7 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        for n in 0..DCA_CODE_BOOKS {
            for ch in 0..nch {
                self.quant_index_sel[ch][n] = gb.get_bits(QUANT_INDEX_SEL_NBITS[n] as i32) as i32;
            }
        }
        for n in 0..DCA_CODE_BOOKS {
            for ch in 0..nch {
                if self.quant_index_sel[ch][n] < QUANT_INDEX_GROUP_SIZE[n] as i32 {
                    self.scale_factor_adj[ch][n] = SCALE_FACTOR_ADJ[gb.get_bits(2) as usize] as i32;
                }
            }
        }
        if self.crc_present {
            gb.skip_bits(16);
        }
        Ok(())
    }

    fn parse_scale(
        &self,
        gb: &mut GetBitContext,
        scale_index: &mut i32,
        sel: i32,
    ) -> Result<i32, i32> {
        let (table, size): (&[u32], u32) = if sel > 5 {
            (&SCALE_FACTOR_QUANT7, SCALE_FACTOR_QUANT7.len() as u32)
        } else {
            (&SCALE_FACTOR_QUANT6, SCALE_FACTOR_QUANT6.len() as u32)
        };
        if sel < 5 {
            *scale_index += self.vlcs.scale_factor[sel as usize].get_vlc2(gb, 2);
        } else {
            *scale_index = gb.get_bits(sel + 1) as i32;
        }
        if (*scale_index as u32) >= size {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(table[*scale_index as usize] as i32)
    }

    fn parse_joint_scale(&self, gb: &mut GetBitContext, sel: i32) -> Result<i32, i32> {
        let mut scale_index = if sel < 5 {
            self.vlcs.scale_factor[sel as usize].get_vlc2(gb, 2)
        } else {
            gb.get_bits(sel + 1) as i32
        };
        scale_index += 64;
        if (scale_index as u32) >= JOINT_SCALE_FACTORS.len() as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(JOINT_SCALE_FACTORS[scale_index as usize] as i32)
    }

    // -- subframe header ----------------------------------------------------

    fn parse_subframe_header(&mut self, gb: &mut GetBitContext, sf: usize) -> Result<(), i32> {
        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nch = self.nchannels as usize;

        self.nsubsubframes[sf] = gb.get_bits(2) as i32 + 1;
        gb.skip_bits(3);

        for ch in 0..nch {
            for band in 0..self.nsubbands[ch] as usize {
                self.prediction_mode[ch][band] = gb.get_bits1() as i32;
            }
        }
        for ch in 0..nch {
            for band in 0..self.nsubbands[ch] as usize {
                if self.prediction_mode[ch][band] != 0 {
                    self.prediction_vq_index[ch][band] = gb.get_bits(12) as i32;
                }
            }
        }
        for ch in 0..nch {
            let sel = self.bit_allocation_sel[ch];
            for band in 0..self.subband_vq_start[ch] as usize {
                let abits = if sel < 5 {
                    self.vlcs.bit_allocation[sel as usize].get_vlc2(gb, 2)
                } else {
                    gb.get_bits(sel - 1) as i32
                };
                if abits > DCA_ABITS_MAX {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.bit_allocation[ch][band] = abits;
            }
        }
        for ch in 0..nch {
            self.transition_mode[sf][ch] = [0; DCA_SUBBANDS];
            if self.nsubsubframes[sf] > 1 {
                let sel = self.transition_mode_sel[ch] as usize;
                for band in 0..self.subband_vq_start[ch] as usize {
                    if self.bit_allocation[ch][band] != 0 {
                        self.transition_mode[sf][ch][band] =
                            self.vlcs.transition_mode[sel].get_vlc2(gb, 1);
                    }
                }
            }
        }
        for ch in 0..nch {
            let sel = self.scale_factor_sel[ch];
            let mut scale_index = 0i32;
            for band in 0..self.subband_vq_start[ch] as usize {
                if self.bit_allocation[ch][band] != 0 {
                    let s = self.parse_scale(gb, &mut scale_index, sel)?;
                    self.scale_factors[ch][band][0] = s;
                    if self.transition_mode[sf][ch][band] != 0 {
                        let s = self.parse_scale(gb, &mut scale_index, sel)?;
                        self.scale_factors[ch][band][1] = s;
                    }
                } else {
                    self.scale_factors[ch][band][0] = 0;
                }
            }
            for band in self.subband_vq_start[ch] as usize..self.nsubbands[ch] as usize {
                let s = self.parse_scale(gb, &mut scale_index, sel)?;
                self.scale_factors[ch][band][0] = s;
            }
        }
        for ch in 0..nch {
            if self.joint_intensity_index[ch] != 0 {
                self.joint_scale_sel[ch] = gb.get_bits(3) as i32;
                if self.joint_scale_sel[ch] == 7 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        for ch in 0..nch {
            let src_ch = self.joint_intensity_index[ch] - 1;
            if src_ch >= 0 {
                let sel = self.joint_scale_sel[ch];
                for band in self.nsubbands[ch] as usize..self.nsubbands[src_ch as usize] as usize {
                    let s = self.parse_joint_scale(gb, sel)?;
                    self.joint_scale_factors[ch][band] = s;
                }
            }
        }
        if self.drc_present {
            gb.skip_bits(8);
        }
        if self.crc_present {
            gb.skip_bits(16);
        }
        Ok(())
    }

    // -- subframe audio -----------------------------------------------------

    fn extract_audio(
        &self,
        gb: &mut GetBitContext,
        audio: &mut [i32; DCA_SUBBAND_SAMPLES],
        abits: i32,
        ch: usize,
    ) -> Result<i32, i32> {
        if abits == 0 {
            audio.fill(0);
            return Ok(0);
        }
        if abits <= DCA_CODE_BOOKS as i32 {
            let sel = self.quant_index_sel[ch][(abits - 1) as usize];
            if sel < QUANT_INDEX_GROUP_SIZE[(abits - 1) as usize] as i32 {
                let vlc = &self.vlcs.quant_index[(abits - 1) as usize][sel as usize];
                for a in audio.iter_mut() {
                    *a = vlc.get_vlc2(gb, 2);
                }
                return Ok(1);
            }
            if abits <= 7 {
                self.parse_block_codes(gb, audio, abits)?;
                return Ok(0);
            }
        }
        for a in audio.iter_mut() {
            *a = gb.get_sbits(abits - 3);
        }
        Ok(0)
    }

    fn parse_block_codes(
        &self,
        gb: &mut GetBitContext,
        audio: &mut [i32; DCA_SUBBAND_SAMPLES],
        abits: i32,
    ) -> Result<(), i32> {
        let nbits = BLOCK_CODE_NBITS[(abits - 1) as usize];
        let code1 = gb.get_bits(nbits) as i32;
        let code2 = gb.get_bits(nbits) as i32;
        let levels = QUANT_LEVELS[abits as usize] as i32;
        if decode_blockcodes(code1, code2, levels, audio) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn parse_subframe_audio(
        &mut self,
        gb: &mut GetBitContext,
        sf: usize,
        sub_pos: &mut i32,
        lfe_pos: &mut i32,
    ) -> Result<(), i32> {
        let nsamples = (self.nsubsubframes[sf] * DCA_SUBBAND_SAMPLES as i32) as usize;
        if *sub_pos + nsamples as i32 > self.npcmblocks {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nch = self.nchannels as usize;

        // VQ encoded subbands
        for ch in 0..nch {
            let mut vq_index = [0i32; DCA_SUBBANDS];
            for band in self.subband_vq_start[ch] as usize..self.nsubbands[ch] as usize {
                vq_index[band] = gb.get_bits(10) as i32;
            }
            if self.subband_vq_start[ch] < self.nsubbands[ch] {
                let (dst, scales) = (&mut self.subband[ch], &self.scale_factors[ch]);
                decode_hf(
                    dst,
                    &vq_index,
                    scales,
                    self.subband_vq_start[ch] as usize,
                    self.nsubbands[ch] as usize,
                    *sub_pos as usize,
                    nsamples,
                );
            }
        }

        // Low frequency effect data
        if self.lfe_present != 0 {
            let mut audio = [0i32; 16];
            let nlfesamples = (2 * self.lfe_present * self.nsubsubframes[sf]) as usize;
            for a in audio.iter_mut().take(nlfesamples) {
                *a = gb.get_sbits(8);
            }
            let index = gb.get_bits(8) as usize;
            if index >= SCALE_FACTOR_QUANT7.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut scale = SCALE_FACTOR_QUANT7[index] as i32;
            scale = mul23(4697620, scale);
            for n in 0..nlfesamples {
                self.lfe_samples[*lfe_pos as usize + n] = clip23(audio[n].wrapping_mul(scale) >> 4);
            }
            *lfe_pos += nlfesamples as i32;
        }

        // Audio data
        let mut ofs = *sub_pos as usize;
        for ssf in 0..self.nsubsubframes[sf] as usize {
            for ch in 0..nch {
                if gb.bits_left() < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for band in 0..self.subband_vq_start[ch] as usize {
                    let abits = self.bit_allocation[ch][band];
                    let mut audio = [0i32; DCA_SUBBAND_SAMPLES];
                    let ret = self.extract_audio(gb, &mut audio, abits, ch)?;
                    let step_size = if self.bit_rate == 3 {
                        LOSSLESS_QUANT[abits as usize] as i32
                    } else {
                        LOSSY_QUANT[abits as usize] as i32
                    };
                    let trans_ssf = self.transition_mode[sf][ch][band];
                    let mut scale = if trans_ssf == 0 || (ssf as i32) < trans_ssf {
                        self.scale_factors[ch][band][0]
                    } else {
                        self.scale_factors[ch][band][1]
                    };
                    if ret > 0 {
                        let adj = self.scale_factor_adj[ch][(abits - 1) as usize] as i64;
                        scale = clip23(((adj * scale as i64) >> 22) as i32);
                    }
                    let buf = &mut self.subband[ch][band];
                    dequantize(
                        &mut buf[DCA_ADPCM_COEFFS + ofs..],
                        &audio,
                        step_size,
                        scale,
                        false,
                        DCA_SUBBAND_SAMPLES,
                    );
                }
            }

            // DSYNC
            if (ssf == self.nsubsubframes[sf] as usize - 1 || self.sync_ssf)
                && gb.get_bits(16) != 0xffff
            {
                return Err(AVERROR_INVALIDDATA);
            }
            ofs += DCA_SUBBAND_SAMPLES;
        }

        // Inverse ADPCM
        for ch in 0..nch {
            inverse_adpcm(
                &mut self.subband[ch],
                &self.prediction_vq_index[ch],
                &self.prediction_mode[ch],
                0,
                self.nsubbands[ch] as usize,
                *sub_pos as usize,
                nsamples,
            );
        }

        // Joint subband coding
        for ch in 0..nch {
            let src_ch = self.joint_intensity_index[ch] - 1;
            if src_ch >= 0 {
                decode_joint(
                    &mut self.subband,
                    ch,
                    src_ch as usize,
                    &self.joint_scale_factors[ch],
                    self.nsubbands[ch] as usize,
                    self.nsubbands[src_ch as usize] as usize,
                    *sub_pos as usize,
                    nsamples,
                );
            }
        }

        *sub_pos = ofs as i32;
        Ok(())
    }

    fn parse_frame_data(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.parse_coding_header(gb, HeaderType::Core)?;
        let mut sub_pos = 0i32;
        let mut lfe_pos = DCA_LFE_HISTORY as i32;
        for sf in 0..self.nsubframes as usize {
            self.parse_subframe_header(gb, sf)?;
            self.parse_subframe_audio(gb, sf, &mut sub_pos, &mut lfe_pos)?;
        }
        for ch in 0..self.nchannels as usize {
            let mut nsubbands = self.nsubbands[ch];
            if self.joint_intensity_index[ch] != 0 {
                nsubbands =
                    nsubbands.max(self.nsubbands[self.joint_intensity_index[ch] as usize - 1]);
            }
            for band in 0..nsubbands as usize {
                let samples = &mut self.subband[ch][band];
                let n = self.npcmblocks as usize;
                let mut tmp = [0i32; DCA_ADPCM_COEFFS];
                tmp.copy_from_slice(
                    &samples[DCA_ADPCM_COEFFS + n - DCA_ADPCM_COEFFS..DCA_ADPCM_COEFFS + n],
                );
                samples[..DCA_ADPCM_COEFFS].copy_from_slice(&tmp);
            }
            for band in nsubbands as usize..DCA_SUBBANDS {
                self.subband[ch][band].fill(0);
            }
        }
        Ok(())
    }

    // -- optional info ------------------------------------------------------

    fn parse_aux_data(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits(6);
        gb.skip_bits_long(-gb.get_bits_count() & 31);
        if gb.get_bits_long(32) != DCA_SYNCWORD_REV1AUX {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_bits1() != 0 {
            gb.skip_bits_long(47);
        }
        self.prim_dmix_embedded = gb.get_bits1() != 0;
        if self.prim_dmix_embedded {
            self.prim_dmix_type = gb.get_bits(3) as i32;
            if self.prim_dmix_type >= 7 {
                return Err(AVERROR_INVALIDDATA);
            }
            let m = DMIX_PRIMARY_NCH[self.prim_dmix_type as usize] as i32;
            let n = CHANNELS[self.audio_mode as usize] as i32
                + if self.lfe_present != 0 { 1 } else { 0 };
            for i in 0..(m * n) as usize {
                let code = gb.get_bits(9) as i32;
                let sign = (code >> 8) - 1;
                let index = (code & 0xff) as usize;
                if index >= DMIXTABLE.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.prim_dmix_coeff[i] = (DMIXTABLE[index] as i32 ^ sign) - sign;
            }
        }
        gb.skip_bits(-gb.get_bits_count() & 7);
        gb.skip_bits(16);
        Ok(())
    }

    fn parse_optional_info(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.ts_present {
            gb.skip_bits_long(32);
        }
        let mut ret = -1;
        if self.aux_present {
            ret = self.parse_aux_data(gb).map_or_else(|e| e, |_| 0);
        }
        if ret < 0 {
            self.prim_dmix_embedded = false;
        }
        // Core extensions (XCH/XXCH/X96) are intentionally not parsed:
        // this decoder implements the core substream only.
        let _ = self.ext_audio_present;
        Ok(())
    }

    // -- frame entry --------------------------------------------------------

    fn parse(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        self.parse_frame_header(&mut gb)?;
        self.alloc_sample_buffer()?;
        self.parse_frame_data(&mut gb)?;
        self.parse_optional_info(&mut gb)?;
        // Workaround for DTS in WAV
        if self.frame_size > data.len() as i32 {
            self.frame_size = data.len() as i32;
        }
        // The remaining bits are extensions / padding; seeking past the end
        // is only fatal with AV_EF_EXPLODE, which we never set.
        Ok(())
    }

    // -- output -------------------------------------------------------------

    fn map_prm_ch_to_spkr(&self, ch: usize) -> i32 {
        let pos = CHANNELS[self.audio_mode as usize] as usize;
        if ch < pos {
            PRM_CH_TO_SPKR_MAP[self.audio_mode as usize][ch] as i32
        } else {
            -1
        }
    }

    fn set_channel_layout(&self, dca_mask: u32) -> (Vec<usize>, u64, usize) {
        let dca2wav: &[u8; 28] = if dca_mask == DCA_SPEAKER_LAYOUT_7POINT0_WIDE
            || dca_mask == DCA_SPEAKER_LAYOUT_7POINT1_WIDE
        {
            &DCA2WAV_WIDE
        } else {
            &DCA2WAV_NORM
        };
        let mut ch_remap = Vec::new();
        let mut wav_mask: u64 = 0;
        let mut wav_map = [0usize; 18];
        for dca_ch in 0..DCA_SPEAKER_RSV1 {
            if dca_mask & (1 << dca_ch) != 0 {
                let wav_ch = dca2wav[dca_ch] as usize;
                if wav_mask & (1 << wav_ch) == 0 {
                    wav_map[wav_ch] = dca_ch;
                    wav_mask |= 1 << wav_ch;
                }
            }
        }
        for wav_ch in 0..18usize {
            if wav_mask & (1 << wav_ch) != 0 {
                ch_remap.push(wav_map[wav_ch]);
            }
        }
        let n = ch_remap.len();
        (ch_remap, wav_mask, n)
    }

    fn filter_frame(&mut self, bitexact: bool) -> Result<AVFrame, i32> {
        // Handle downmixing to stereo request (ff_dca_core_filter_frame).
        if self.request_channel_layout == DCA_SPEAKER_LAYOUT_STEREO
            && self.audio_mode > DCA_AMODE_MONO
            && self.prim_dmix_embedded
            && (self.prim_dmix_type == DCA_DMIX_TYPE_LORO
                || self.prim_dmix_type == DCA_DMIX_TYPE_LTRT)
        {
            self.request_mask = DCA_SPEAKER_LAYOUT_STEREO;
        } else {
            self.request_mask = self.ch_mask;
        }
        let (ch_remap, wav_mask, nch_out) = self.set_channel_layout(self.request_mask);
        if nch_out == 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let nsamples = (self.npcmblocks * DCA_PCMBLOCK_SAMPLES) as usize;
        self.output_rate = self.sample_rate;
        self.npcmsamples = nsamples as i32;

        // C: filter_frame_fixed when AV_CODEC_FLAG_BITEXACT is set (or for
        // XLL residual), filter_frame_float otherwise.
        let mut frame = if bitexact {
            self.filter_frame_fixed(&ch_remap, wav_mask, nch_out, nsamples)?
        } else {
            self.filter_frame_float(&ch_remap, wav_mask, nch_out, nsamples)?
        };

        // Matrix encoding side data (ff_dca_core_filter_frame).
        let matrix_encoding = if self.audio_mode == DCA_AMODE_STEREO_TOTAL
            || (self.request_mask != self.ch_mask && self.prim_dmix_type == DCA_DMIX_TYPE_LTRT)
        {
            AV_MATRIX_ENCODING_DOLBY
        } else {
            AV_MATRIX_ENCODING_NONE
        };
        update_matrix_encoding(&mut frame, matrix_encoding)?;

        Ok(frame)
    }

    /// `filter_frame_float` (dca_core.c).
    fn filter_frame_float(
        &mut self,
        ch_remap: &[usize],
        wav_mask: u64,
        nch_out: usize,
        nsamples: usize,
    ) -> Result<AVFrame, i32> {
        // output_samples[]: one buffer per speaker in ch_mask (extra speakers
        // that are not part of the requested layout get internal buffers).
        let mut samples: Vec<Option<Vec<f32>>> = (0..DCA_SPEAKER_COUNT)
            .map(|spkr| {
                if self.ch_mask & (1u32 << spkr) != 0 {
                    Some(vec![0f32; nsamples])
                } else {
                    None
                }
            })
            .collect();

        // set_filter_mode(s, x96_synth = 0)
        if self.filter_mode != 0 {
            for s in &mut self.synth {
                s.reset();
            }
            self.filter_mode = 0;
        }
        let filter_coeff: &[f32; 512] = if self.filter_perfect {
            &FIR_32BANDS_PERFECT
        } else {
            &FIR_32BANDS_NONPERFECT
        };

        for ch in 0..self.nchannels as usize {
            let spkr = self.map_prm_ch_to_spkr(ch);
            if spkr < 0 {
                return Err(-22); // AVERROR(EINVAL)
            }
            let out = samples[spkr as usize].as_mut().ok_or(-22)?;
            for j in 0..self.npcmblocks as usize {
                let mut input = [0f32; 32];
                for i in 0..32 {
                    let v = self.subband[ch][i][DCA_ADPCM_COEFFS + j] as f32;
                    input[i] = if (i as i32 - 1) & 2 != 0 { -v } else { v };
                }
                let mut o = [0f32; 32];
                self.synth[ch].synth_filter_float(
                    &mut self.imdct,
                    filter_coeff,
                    &mut o,
                    &input,
                    1.0 / (1 << 17) as f32,
                );
                out[j * 32..j * 32 + 32].copy_from_slice(&o);
            }
        }

        // LFE
        if self.lfe_present != 0 {
            let dec_select = if self.lfe_present == DCA_LFE_FLAG_128 {
                1usize
            } else {
                0
            };
            let factor = 64usize << dec_select;
            let ncoeffs = 8usize >> dec_select;
            let nlfesamples = (self.npcmblocks >> (dec_select as i32 + 1)) as usize;
            let coeff: &[f32; 256] = if dec_select != 0 {
                &LFE_FIR_128
            } else {
                &LFE_FIR_64
            };
            let out = samples[DCA_SPEAKER_LFE1].as_mut().ok_or(-22)?;
            for i in 0..nlfesamples {
                for j in 0..factor / 2 {
                    let mut a = 0f32;
                    let mut b = 0f32;
                    for k in 0..ncoeffs {
                        let sample = self.lfe_samples[DCA_LFE_HISTORY + i - k] as f32;
                        a += coeff[j * ncoeffs + k] * sample;
                        b += coeff[255 - j * ncoeffs - k] * sample;
                    }
                    out[i * factor + j] = a;
                    out[i * factor + factor / 2 + j] = b;
                }
            }
            for n in (0..DCA_LFE_HISTORY).rev() {
                self.lfe_samples[n] = self.lfe_samples[nlfesamples + n];
            }
        }

        // Sum/difference steering (no extension channels in scope).
        if (self.sumdiff_front && self.audio_mode > DCA_AMODE_MONO)
            || self.audio_mode == DCA_AMODE_STEREO_SUMDIFF
        {
            butterflies(&mut samples, DCA_SPEAKER_L, DCA_SPEAKER_R, nsamples);
        }
        if self.sumdiff_surround && self.audio_mode >= DCA_AMODE_2F2R {
            butterflies(&mut samples, DCA_SPEAKER_Ls, DCA_SPEAKER_Rs, nsamples);
        }

        // Downmix primary channel set to stereo
        if self.request_mask != self.ch_mask {
            downmix_to_stereo_float(&mut samples, &self.prim_dmix_coeff, nsamples, self.ch_mask)?;
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = nch_out as i32;
        frame.sample_rate = self.output_rate;
        frame.nb_samples = nsamples as i32;
        frame.channel_layout = wav_mask;
        frame.time_base = AVRational::new(1, self.output_rate.max(1));
        for (i, &spkr) in ch_remap.iter().enumerate() {
            let p = samples[spkr].as_ref().ok_or(-22)?;
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(frame)
    }

    /// `filter_frame_fixed` (dca_core.c) + `ff_dca_core_filter_fixed`.
    fn filter_frame_fixed(
        &mut self,
        ch_remap: &[usize],
        wav_mask: u64,
        nch_out: usize,
        nsamples: usize,
    ) -> Result<AVFrame, i32> {
        let mut samples: Vec<Option<Vec<i32>>> = (0..DCA_SPEAKER_COUNT)
            .map(|spkr| {
                if self.ch_mask & (1u32 << spkr) != 0 {
                    Some(vec![0i32; nsamples])
                } else {
                    None
                }
            })
            .collect();

        // set_filter_mode(s, DCA_FILTER_MODE_FIXED)
        if self.filter_mode != DCA_FILTER_MODE_FIXED {
            for s in &mut self.synth {
                s.reset();
            }
            self.filter_mode = DCA_FILTER_MODE_FIXED;
        }
        let filter_coeff: &[i32; 512] = if self.filter_perfect {
            &FIR_32BANDS_PERFECT_FIXED
        } else {
            &FIR_32BANDS_NONPERFECT_FIXED
        };

        // Filter primary channels
        for ch in 0..self.nchannels as usize {
            let spkr = self.map_prm_ch_to_spkr(ch);
            if spkr < 0 {
                return Err(-22);
            }
            let out = samples[spkr as usize].as_mut().ok_or(-22)?;
            for j in 0..self.npcmblocks as usize {
                let mut input = [0i32; 32];
                for i in 0..32 {
                    input[i] = self.subband[ch][i][DCA_ADPCM_COEFFS + j];
                }
                let mut o = [0i32; 32];
                self.synth[ch].synth_filter_fixed(filter_coeff, &mut o, &input);
                out[j * 32..j * 32 + 32].copy_from_slice(&o);
            }
        }

        // Filter LFE channel
        if self.lfe_present != 0 {
            if self.lfe_present == DCA_LFE_FLAG_128 {
                return Err(-22); // C: "Fixed point mode doesn't support LFF=1"
            }
            let out = samples[DCA_SPEAKER_LFE1].as_mut().ok_or(-22)?;
            let nlfesamples = self.npcmblocks >> 1;
            for i in 0..nlfesamples as usize {
                for j in 0..32 {
                    let mut a: i64 = 0;
                    let mut b: i64 = 0;
                    for k in 0..8 {
                        let s = self.lfe_samples[DCA_LFE_HISTORY + i - k] as i64;
                        a += LFE_FIR_64_FIXED[j * 8 + k] as i64 * s;
                        b += LFE_FIR_64_FIXED[255 - j * 8 - k] as i64 * s;
                    }
                    out[i * 64 + j] = clip23(norm_(a, 23));
                    out[i * 64 + 32 + j] = clip23(norm_(b, 23));
                }
            }
            for n in (0..DCA_LFE_HISTORY).rev() {
                self.lfe_samples[n] = self.lfe_samples[nlfesamples as usize + n];
            }
        }

        // Sum/difference steering (no extension channels in scope).
        if (self.sumdiff_front && self.audio_mode > DCA_AMODE_MONO)
            || self.audio_mode == DCA_AMODE_STEREO_SUMDIFF
        {
            butterflies_fixed(&mut samples, DCA_SPEAKER_L, DCA_SPEAKER_R, nsamples);
        }
        if self.sumdiff_surround && self.audio_mode >= DCA_AMODE_2F2R {
            butterflies_fixed(&mut samples, DCA_SPEAKER_Ls, DCA_SPEAKER_Rs, nsamples);
        }

        // Downmix primary channel set to stereo
        if self.request_mask != self.ch_mask {
            downmix_to_stereo_fixed(&mut samples, &self.prim_dmix_coeff, nsamples, self.ch_mask)?;
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S32P;
        frame.channels = nch_out as i32;
        frame.sample_rate = self.output_rate;
        frame.nb_samples = nsamples as i32;
        frame.channel_layout = wav_mask;
        frame.time_base = AVRational::new(1, self.output_rate.max(1));
        for (i, &spkr) in ch_remap.iter().enumerate() {
            let p = samples[spkr].as_ref().ok_or(-22)?;
            let bytes: Vec<u8> = p
                .iter()
                .flat_map(|&v| (clip23(v) << 8).to_le_bytes())
                .collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(frame)
    }
}

/// dcadsp.c `decode_hf_c`.
fn decode_hf(
    dst: &mut [Vec<i32>],
    vq_index: &[i32; DCA_SUBBANDS],
    scale_factors: &[[i32; 2]; DCA_SUBBANDS],
    sb_start: usize,
    sb_end: usize,
    ofs: usize,
    len: usize,
) {
    for i in sb_start..sb_end {
        let coeff = &HIGH_FREQ_VQ[vq_index[i] as usize];
        let scale = scale_factors[i][0];
        for j in 0..len {
            // C: dst[i][j + ofs] with dst = subband_samples (post-history).
            dst[i][DCA_ADPCM_COEFFS + ofs + j] =
                clip23((coeff[j] as i32).wrapping_mul(scale).wrapping_add(1 << 3) >> 4);
        }
    }
}

/// dcadsp.c `decode_joint_c` (dst and src are distinct channels here, or
/// the same channel for a self-referencing joint index).
fn decode_joint(
    subband: &mut [Vec<Vec<i32>>],
    dst_ch: usize,
    src_ch: usize,
    scale_factors: &[i32; DCA_SUBBANDS],
    sb_start: usize,
    sb_end: usize,
    ofs: usize,
    len: usize,
) {
    if dst_ch == src_ch {
        for i in sb_start..sb_end {
            let scale = scale_factors[i];
            for j in 0..len {
                let v = subband[dst_ch][i][DCA_ADPCM_COEFFS + ofs + j];
                subband[dst_ch][i][DCA_ADPCM_COEFFS + ofs + j] = clip23(mul17(v, scale));
            }
        }
        return;
    }
    let (dst, src) = split_two_mut(subband, dst_ch, src_ch);
    for i in sb_start..sb_end {
        let scale = scale_factors[i];
        for j in 0..len {
            // C: dst[i][j + ofs] with dst = subband_samples (post-history).
            dst[i][DCA_ADPCM_COEFFS + ofs + j] =
                clip23(mul17(src[i][DCA_ADPCM_COEFFS + ofs + j], scale));
        }
    }
}

/// `(&mut v[a], &v[b])` for `a != b`.
fn split_two_mut<T>(v: &mut [T], a: usize, b: usize) -> (&mut T, &T) {
    debug_assert_ne!(a, b);
    if a < b {
        let (l, r) = v.split_at_mut(b);
        (&mut l[a], &r[0])
    } else {
        let (l, r) = v.split_at_mut(a);
        (&mut r[0], &l[b])
    }
}

/// dca_core.c `inverse_adpcm`.
fn inverse_adpcm(
    subband: &mut [Vec<i32>],
    vq_index: &[i32; DCA_SUBBANDS],
    prediction_mode: &[i32; DCA_SUBBANDS],
    sb_start: usize,
    sb_end: usize,
    ofs: usize,
    len: usize,
) {
    for i in sb_start..sb_end {
        if prediction_mode[i] != 0 {
            let pred_id = vq_index[i] as usize;
            let buf = &mut subband[i];
            for j in 0..len {
                let pos = DCA_ADPCM_COEFFS + ofs + j;
                let mut hist = [0i32; DCA_ADPCM_COEFFS];
                hist.copy_from_slice(&buf[pos - DCA_ADPCM_COEFFS..pos]);
                let x = adpcm_predict(pred_id, &hist);
                buf[pos] = clip23(buf[pos].wrapping_add(x));
            }
        }
    }
}

/// dca_core.c `decode_blockcodes`.
fn decode_blockcodes(
    code1: i32,
    code2: i32,
    levels: i32,
    audio: &mut [i32; DCA_SUBBAND_SAMPLES],
) -> i32 {
    let offset = (levels - 1) / 2;
    let mut code1 = code1;
    let mut code2 = code2;
    let mut n = 0;
    while n < DCA_SUBBAND_SAMPLES / 2 {
        let div = code1 / levels;
        audio[n] = code1 - div * levels - offset;
        code1 = div;
        n += 1;
    }
    while n < DCA_SUBBAND_SAMPLES {
        let div = code2 / levels;
        audio[n] = code2 - div * levels - offset;
        code2 = div;
        n += 1;
    }
    code1 | code2
}

/// `(&mut v[a], &mut v[b])` for `a != b`.
fn split_two_mut_both<T>(v: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    debug_assert_ne!(a, b);
    if a < b {
        let (l, r) = v.split_at_mut(b);
        (&mut l[a], &mut r[0])
    } else {
        let (l, r) = v.split_at_mut(a);
        (&mut r[0], &mut l[b])
    }
}

/// float_dsp.c `butterflies_float` on two speaker buffers.
fn butterflies(samples: &mut [Option<Vec<f32>>], spkr_a: usize, spkr_b: usize, len: usize) {
    if spkr_a == spkr_b {
        return;
    }
    let (sa, sb) = split_two_mut_both(samples, spkr_a, spkr_b);
    let (a, b) = match (sa.as_mut(), sb.as_mut()) {
        (Some(a), Some(b)) => (a, b),
        _ => return,
    };
    for i in 0..len {
        let t = a[i] - b[i];
        a[i] += b[i];
        b[i] = t;
    }
}

/// `ff_dca_downmix_to_stereo_float` (dcadec.c).
fn downmix_to_stereo_float(
    samples: &mut [Option<Vec<f32>>],
    coeff: &[i32],
    nsamples: usize,
    ch_mask: u32,
) -> Result<(), i32> {
    if ch_mask & DCA_SPEAKER_LAYOUT_STEREO != DCA_SPEAKER_LAYOUT_STEREO {
        return Err(-22); // AVERROR(EINVAL), C: av_assert0(DCA_HAS_STEREO)
    }
    let max_spkr = av_log2(ch_mask as i64) as usize;
    let ncoeff = ch_mask.count_ones() as usize;
    let scale = 1.0f32 / (1 << 15) as f32;
    let mut coeff_l = 0usize;
    let mut coeff_r = ncoeff;

    // Scale left and right channels
    let pos = if ch_mask & DCA_SPEAKER_MASK_C != 0 {
        1
    } else {
        0
    };
    {
        let l = samples[DCA_SPEAKER_L].as_mut().ok_or(-22)?;
        let m = coeff[coeff_l + pos] as f32 * scale;
        for v in l.iter_mut() {
            *v *= m;
        }
        let r = samples[DCA_SPEAKER_R].as_mut().ok_or(-22)?;
        let m = coeff[coeff_r + pos + 1] as f32 * scale;
        for v in r.iter_mut() {
            *v *= m;
        }
    }

    // Downmix remaining channels
    for spkr in 0..=max_spkr {
        if ch_mask & (1u32 << spkr) == 0 {
            continue;
        }
        if coeff[coeff_l] != 0 && spkr != DCA_SPEAKER_L {
            let (l, src) = split_two_mut(samples, DCA_SPEAKER_L, spkr);
            let (l, src) = (l.as_mut().ok_or(-22)?, src.as_ref().ok_or(-22)?);
            let m = coeff[coeff_l] as f32 * scale;
            for i in 0..nsamples {
                l[i] += src[i] * m;
            }
        }
        if coeff[coeff_r] != 0 && spkr != DCA_SPEAKER_R {
            let (r, src) = split_two_mut(samples, DCA_SPEAKER_R, spkr);
            let (r, src) = (r.as_mut().ok_or(-22)?, src.as_ref().ok_or(-22)?);
            let m = coeff[coeff_r] as f32 * scale;
            for i in 0..nsamples {
                r[i] += src[i] * m;
            }
        }
        coeff_l += 1;
        coeff_r += 1;
    }
    Ok(())
}

/// `fixed_dsp.c` `butterflies_fixed` on two speaker buffers.
fn butterflies_fixed(samples: &mut [Option<Vec<i32>>], spkr_a: usize, spkr_b: usize, len: usize) {
    if spkr_a == spkr_b {
        return;
    }
    let (sa, sb) = split_two_mut_both(samples, spkr_a, spkr_b);
    let (a, b) = match (sa.as_mut(), sb.as_mut()) {
        (Some(a), Some(b)) => (a, b),
        _ => return,
    };
    for i in 0..len {
        let t = a[i].wrapping_sub(b[i]);
        a[i] = a[i].wrapping_add(b[i]);
        b[i] = t;
    }
}

/// `dmix_scale_c` (dcadsp.c).
fn dmix_scale(dst: &mut [i32], scale: i32, len: usize) {
    for v in dst.iter_mut().take(len) {
        *v = mul15(*v, scale);
    }
}

/// `dmix_add_c` (dcadsp.c).
fn dmix_add(dst: &mut [i32], src: &[i32], coeff: i32, len: usize) {
    for i in 0..len {
        dst[i] = dst[i].wrapping_add(mul15(src[i], coeff) as u32 as i32);
    }
}

/// `ff_dca_downmix_to_stereo_fixed` (dcadec.c).
fn downmix_to_stereo_fixed(
    samples: &mut [Option<Vec<i32>>],
    coeff: &[i32],
    nsamples: usize,
    ch_mask: u32,
) -> Result<(), i32> {
    if ch_mask & DCA_SPEAKER_LAYOUT_STEREO != DCA_SPEAKER_LAYOUT_STEREO {
        return Err(-22); // AVERROR(EINVAL), C: av_assert0(DCA_HAS_STEREO)
    }
    let max_spkr = av_log2(ch_mask as i64) as usize;
    let ncoeff = ch_mask.count_ones() as usize;
    let mut coeff_l = 0usize;
    let mut coeff_r = ncoeff;

    // Scale left and right channels
    let pos = if ch_mask & DCA_SPEAKER_MASK_C != 0 {
        1
    } else {
        0
    };
    {
        let l = samples[DCA_SPEAKER_L].as_mut().ok_or(-22)?;
        dmix_scale(l, coeff[coeff_l + pos], nsamples);
        let r = samples[DCA_SPEAKER_R].as_mut().ok_or(-22)?;
        dmix_scale(r, coeff[coeff_r + pos + 1], nsamples);
    }

    // Downmix remaining channels
    for spkr in 0..=max_spkr {
        if ch_mask & (1u32 << spkr) == 0 {
            continue;
        }
        if coeff[coeff_l] != 0 && spkr != DCA_SPEAKER_L {
            let (l, src) = split_two_mut(samples, DCA_SPEAKER_L, spkr);
            let (l, src) = (l.as_mut().ok_or(-22)?, src.as_ref().ok_or(-22)?);
            dmix_add(l, src, coeff[coeff_l], nsamples);
        }
        if coeff[coeff_r] != 0 && spkr != DCA_SPEAKER_R {
            let (r, src) = split_two_mut(samples, DCA_SPEAKER_R, spkr);
            let (r, src) = (r.as_mut().ok_or(-22)?, src.as_ref().ok_or(-22)?);
            dmix_add(r, src, coeff[coeff_r], nsamples);
        }
        coeff_l += 1;
        coeff_r += 1;
    }
    Ok(())
}

/// `ff_side_data_update_matrix_encoding` (decode.c).
fn update_matrix_encoding(frame: &mut AVFrame, matrix_encoding: i32) -> Result<(), i32> {
    let bytes = matrix_encoding.to_le_bytes();
    if let Some(sd) = frame
        .side_data
        .iter_mut()
        .find(|sd| sd.type_ == frame_side_data::MATRIXENCODING)
    {
        if sd.size() < 4 {
            return Err(-22);
        }
        sd.buf.make_mut()[..4].copy_from_slice(&bytes);
    } else {
        let sd = av_frame_new_side_data(frame, frame_side_data::MATRIXENCODING, 4).ok_or(-12)?;
        sd.buf.make_mut()[..4].copy_from_slice(&bytes);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// DTS core decoder (`AV_CODEC_ID_DTS`).
///
/// Output follows the C decoder's float path (`AV_SAMPLE_FMT_FLTP`). The
/// fixed-point path (`AV_SAMPLE_FMT_S32P`, C: `AV_CODEC_FLAG_BITEXACT`) is
/// selected with [`DcaDecoder::set_bitexact`].
pub struct DcaDecoder {
    core: DcaCore,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    bitexact: bool,
}

impl DcaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            core: DcaCore::new(),
            queue: VecDeque::new(),
            flushed: false,
            bitexact: false,
        }
    }

    /// Request a downmix layout, equivalent to the C `downmix` AVOption.
    /// `wav_layout` is an AVChannelLayout mask: stereo (`0x3` or the
    /// stereo-downmix layout `0x60000000`), 5.0 (`0x607`) or 5.1 (`0x60F`).
    /// Other values are ignored, like the C decoder's warning path.
    pub fn set_downmix_layout(&mut self, wav_layout: u64) {
        self.core.request_channel_layout = match wav_layout {
            0x3 | 0x60000000 => DCA_SPEAKER_LAYOUT_STEREO,
            0x607 => DCA_SPEAKER_LAYOUT_5POINT0,
            0x60F => DCA_SPEAKER_LAYOUT_5POINT1,
            _ => 0,
        };
    }

    /// Force the fixed-point output path (`AV_SAMPLE_FMT_S32P`), equivalent
    /// to `AV_CODEC_FLAG_BITEXACT` in the C decoder.
    pub fn set_bitexact(&mut self, bitexact: bool) {
        self.bitexact = bitexact;
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 16 || data.len() > 0x104000 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Normalize to big-endian 16-bit core framing when needed.
        let converted;
        let buf: &[u8] = match u32::from_be_bytes([data[0], data[1], data[2], data[3]]) {
            DCA_SYNCWORD_CORE_BE => data,
            // Pure DTS-HD sub-stream (EXSS) without a core frame: EXSS
            // decoding is not implemented.
            DCA_SYNCWORD_SUBSTREAM => return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME),
            _ => {
                let mut found = None;
                for i in 0..data.len().saturating_sub(15) {
                    if let Ok(v) = convert_bitstream(&data[i..], data.len()) {
                        found = Some(v);
                        break;
                    }
                }
                converted = found.ok_or(AVERROR_INVALIDDATA)?;
                &converted
            }
        };
        if buf.len() < 4
            || u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) != DCA_SYNCWORD_CORE_BE
        {
            // EXSS / DTS-HD sub-stream without a core: not implemented.
            return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME);
        }
        self.core.parse(buf)?;
        self.core.filter_frame(self.bitexact)
    }
}

impl Default for DcaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for DcaDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                let mut frame = self.decode_packet(pkt.data())?;
                frame.pts = pkt.pts;
                if pkt.time_base.den > 0 {
                    frame.time_base = pkt.time_base;
                }
                self.queue.push_back(frame);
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
        self.core.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DTS
    }

    fn name(&self) -> &'static str {
        "dca"
    }
}

// ---------------------------------------------------------------------------
// Parser (dca_parser.c core parts)
// ---------------------------------------------------------------------------

/// `AV_INPUT_BUFFER_PADDING_SIZE` (defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `DCA_CORE_FRAME_HEADER_SIZE` (dca.h).
const DCA_CORE_FRAME_HEADER_SIZE: usize = 18;
/// `END_NOT_FOUND` (parser.h).
const END_NOT_FOUND: i32 = -100;

/// `ParseContext` (parser_internal.h), the subset `ff_combine_frame` uses.
#[derive(Default)]
struct ParseContext {
    buffer: Vec<u8>,
    index: usize,
    last_index: usize,
    overread_index: usize,
    overread: i32,
    state64: u64,
}

impl ParseContext {
    /// `pc->buffer[pos..] = bytes` with implicit growth (C reuses the buffer).
    fn write_at(&mut self, pos: usize, bytes: &[u8]) {
        if self.buffer.len() < pos + bytes.len() {
            self.buffer.resize(pos + bytes.len(), 0);
        }
        self.buffer[pos..pos + bytes.len()].copy_from_slice(bytes);
    }

    /// Port of `ff_combine_frame`: append `buf` to the parse buffer and, once
    /// `next` marks a frame boundary, return the completed frame.
    fn combine_frame(&mut self, next: i32, buf: &[u8]) -> Result<Option<Vec<u8>>, i32> {
        // Copy overread bytes from last frame into buffer.
        while self.overread > 0 {
            let b = self.buffer.get(self.overread_index).copied().unwrap_or(0);
            self.write_at(self.index, &[b]);
            self.index += 1;
            self.overread_index += 1;
            self.overread -= 1;
        }

        if next > buf.len() as i32 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut next = next;
        // flush remaining if EOF
        if buf.is_empty() && next == END_NOT_FOUND {
            next = 0;
        }
        self.last_index = self.index;

        if next == END_NOT_FOUND {
            // C: memcpy(buffer + index, buf, buf_size); index += buf_size.
            self.write_at(self.index, buf);
            self.index += buf.len();
            return Ok(None);
        }

        let frame_len = self.index as i64 + next as i64;
        self.overread_index = frame_len.max(0) as usize;

        let frame;
        if self.index != 0 {
            // C: memcpy(buffer + index, buf, next + padding) (zero padded).
            let need = (next + AV_INPUT_BUFFER_PADDING_SIZE as i32).max(0) as usize;
            let mut tail = vec![0u8; need];
            for (k, t) in tail.iter_mut().enumerate() {
                *t = buf.get(k).copied().unwrap_or(0);
            }
            self.write_at(self.index, &tail);
            self.index = 0;
            let n = frame_len.max(0) as usize;
            frame = Some(self.buffer.get(..n).unwrap_or(&self.buffer[..]).to_vec());
        } else {
            let n = next.max(0) as usize;
            frame = Some(buf.get(..n).unwrap_or(buf).to_vec());
        }

        // store overread bytes
        if next < -8 {
            self.overread += -8 - next;
            next = -8;
        }
        while next < 0 {
            let idx = self.last_index as i64 + next as i64;
            let b = if idx >= 0 {
                self.buffer.get(idx as usize).copied().unwrap_or(0)
            } else {
                0
            };
            self.state64 = (self.state64 << 8) | b as u64;
            self.overread += 1;
            next += 1;
        }
        Ok(frame)
    }
}

/// `IS_CORE_MARKER(state)` (dca_parser.c).
fn is_core_marker(state: u64) -> bool {
    (state & 0xFFFFFFFFF0FF) == (((DCA_SYNCWORD_CORE_14B_LE as u64) << 16) | 0xF007)
        || (state & 0xFFFFFFFFFFF0) == (((DCA_SYNCWORD_CORE_14B_BE as u64) << 16) | 0x07F0)
        || (state & 0xFFFFFFFF00FC) == (((DCA_SYNCWORD_CORE_LE as u64) << 16) | 0x00FC)
        || (state & 0xFFFFFFFFFC00) == (((DCA_SYNCWORD_CORE_BE as u64) << 16) | 0xFC00)
}

fn is_exss_marker(state: u64) -> bool {
    (state & 0xFFFFFFFF) == DCA_SYNCWORD_SUBSTREAM as u64
}

fn is_marker(state: u64) -> bool {
    is_core_marker(state) || is_exss_marker(state)
}

fn core_marker(state: u64) -> u32 {
    ((state >> 16) & 0xFFFFFFFF) as u32
}

fn exss_marker(state: u64) -> u32 {
    (state & 0xFFFFFFFF) as u32
}

fn state_le(state: u64) -> u64 {
    ((state & 0xFF00FF00) >> 8) | ((state & 0x00FF00FF) << 8)
}

fn state_14(state: u64) -> u64 {
    ((state & 0x3FFF0000) >> 8) | ((state & 0x00003FFF) >> 6)
}

fn core_framesize(state: u64) -> i32 {
    (((state >> 4) & 0x3FFF) + 1) as i32
}

fn exss_framesize(state: u64) -> i32 {
    if state & 0x2000000000 != 0 {
        (((state >> 5) & 0xFFFFF) + 1) as i32
    } else {
        (((state >> 13) & 0x0FFFF) + 1) as i32
    }
}

/// DCA elementary-stream parser (`dca_parser.c`): splits the stream into
/// core (and EXSS) frames. The metadata side of `dca_parse` (duration and
/// sample rate) is exposed via [`DcaParser::duration`] and
/// [`DcaParser::sample_rate`]; the `profile` field is not carried.
#[derive(Default)]
pub struct DcaParser {
    pc: ParseContext,
    lastmarker: u32,
    size: i32,
    framesize: i32,
    startpos: u32,
    frame_start_found: i32,
    /// `AVCodecParserContext.duration`, set from the core frame header.
    duration: i64,
    /// `avctx->sample_rate`, set from the first core frame header.
    sample_rate: i32,
}

impl DcaParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Last parsed packet duration in samples (C `s->duration`).
    #[must_use]
    pub fn duration(&self) -> i64 {
        self.duration
    }

    /// Sample rate from the first parsed core frame header.
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// `dca_find_frame_end` (dca_parser.c).
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut start_found = self.frame_start_found;
        let mut state = self.pc.state64;
        let mut size = self.size;
        let buf_size = buf.len();
        let mut i = 0usize;

        if start_found == 0 {
            while i < buf_size {
                size += 1;
                state = (state << 8) | buf[i] as u64;

                if is_marker(state)
                    && (self.lastmarker == 0
                        || self.lastmarker == core_marker(state)
                        || self.lastmarker == DCA_SYNCWORD_SUBSTREAM)
                {
                    if self.lastmarker == 0 {
                        self.startpos = if is_exss_marker(state) {
                            (size - 4) as u32
                        } else {
                            (size - 6) as u32
                        };
                    }
                    self.lastmarker = if is_exss_marker(state) {
                        exss_marker(state)
                    } else {
                        core_marker(state)
                    };
                    start_found = 1;
                    size = 0;
                    i += 1;
                    break;
                }
                i += 1;
            }
        }

        if start_found != 0 {
            while i < buf_size {
                size += 1;
                state = (state << 8) | buf[i] as u64;

                if start_found == 1 {
                    match self.lastmarker {
                        DCA_SYNCWORD_CORE_BE => {
                            if size == 2 {
                                self.framesize = core_framesize(state);
                                start_found = 2;
                            }
                        }
                        DCA_SYNCWORD_CORE_LE => {
                            if size == 2 {
                                self.framesize = core_framesize(state_le(state));
                                start_found = 4;
                            }
                        }
                        DCA_SYNCWORD_CORE_14B_BE => {
                            if size == 4 {
                                self.framesize = core_framesize(state_14(state));
                                start_found = 4;
                            }
                        }
                        DCA_SYNCWORD_CORE_14B_LE => {
                            if size == 4 {
                                self.framesize = core_framesize(state_14(state_le(state)));
                                start_found = 4;
                            }
                        }
                        DCA_SYNCWORD_SUBSTREAM => {
                            if size == 6 {
                                self.framesize = exss_framesize(state);
                                start_found = 4;
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                    continue;
                }

                if start_found == 2 && is_exss_marker(state) && self.framesize <= size + 2 {
                    self.framesize = size + 2;
                    start_found = 3;
                    i += 1;
                    continue;
                }

                if start_found == 3 {
                    if size == self.framesize + 4 {
                        self.framesize += exss_framesize(state);
                        start_found = 4;
                    }
                    i += 1;
                    continue;
                }

                if self.framesize > size {
                    i += 1;
                    continue;
                }

                if is_marker(state)
                    && (self.lastmarker == core_marker(state)
                        || self.lastmarker == DCA_SYNCWORD_SUBSTREAM)
                {
                    self.frame_start_found = 0;
                    self.pc.state64 = u64::MAX; // C: pc->state64 = -1
                    self.size = 0;
                    return if is_exss_marker(state) {
                        i as i32 - 3
                    } else {
                        i as i32 - 5
                    };
                }
                i += 1;
            }
        }

        self.frame_start_found = start_found;
        self.pc.state64 = state;
        self.size = size;
        END_NOT_FOUND
    }

    /// `dca_parse_params` (core branch): read duration and sample rate from
    /// the frame header. EXSS/LBR/XLL metadata is not parsed.
    fn parse_params(&mut self, buf: &[u8]) {
        if buf.len() < DCA_CORE_FRAME_HEADER_SIZE {
            self.duration = 0;
            return;
        }
        if buf.len() >= 4
            && u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) == DCA_SYNCWORD_SUBSTREAM
        {
            // EXSS: metadata requires the EXSS parser, which is out of scope.
            self.duration = 0;
            return;
        }
        let n = buf.len().min(DCA_CORE_FRAME_HEADER_SIZE);
        let hdr = match convert_bitstream(&buf[..n], DCA_CORE_FRAME_HEADER_SIZE) {
            Ok(h) => h,
            Err(_) => {
                self.duration = 0;
                return;
            }
        };
        let mut h = DcaFrameHeader::default();
        let mut gb = GetBitContext::init_get_bits(&hdr);
        if parse_core_frame_header(&mut h, &mut gb) < 0 {
            self.duration = 0;
            return;
        }
        let duration = h.npcmblocks * DCA_PCMBLOCK_SAMPLES;
        let sample_rate = SAMPLE_RATES[h.sr_code as usize] as i32;
        if self.sample_rate == 0 {
            self.sample_rate = sample_rate;
        }
        self.duration = if sample_rate != 0 {
            rustmpeg_util::mathematics::av_rescale(
                duration as i64,
                self.sample_rate as i64,
                sample_rate as i64,
            )
        } else {
            0
        };
    }
}

impl Parser for DcaParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let next = self.find_frame_end(data);
        let frame = self.pc.combine_frame(next, data)?;
        let consumed = if next == END_NOT_FOUND {
            data.len()
        } else {
            next.max(0) as usize
        };
        let mut bytes = match frame {
            Some(f) => f,
            None => return Ok((consumed, None)),
        };
        // Skip initial padding (dca_parse).
        if bytes.len() > self.startpos as usize {
            bytes.drain(..self.startpos as usize);
        }
        self.startpos = 0;
        self.parse_params(&bytes);
        if bytes.is_empty() {
            Ok((consumed, None))
        } else {
            Ok((consumed, Some(AVPacket::new(&bytes))))
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DTS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ff_tx_mdct_naive_inv` (tx_template.c), used as a mathematical
    /// reference for the fast split-radix implementation.
    fn naive_imdct(n: usize, scale: f64, src: &[f32]) -> Vec<f32> {
        let len = n >> 1;
        let len2 = len * 2;
        let phase = std::f64::consts::PI / (4.0 * len2 as f64);
        let mut dst = vec![0f32; n];
        for i in 0..len {
            let mut sum_d = 0f64;
            let mut sum_u = 0f64;
            let i_d = phase * (4 * len - 2 * i - 1) as f64;
            let i_u = phase * (3 * len2 + 2 * i + 1) as f64;
            for j in 0..len2 {
                let a = (2 * j + 1) as f64;
                let val = src[j] as f64;
                sum_d += (a * i_d).cos() * val;
                sum_u += (a * i_u).cos() * val;
            }
            dst[i] = (sum_d * scale) as f32;
            dst[i + len] = (-sum_u * scale) as f32;
        }
        dst
    }

    #[test]
    fn mdct_inv_matches_naive() {
        for n in [32usize, 64] {
            let mut m = Mdct::new(n, 1.0);
            let src: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.37).sin() * 1000.0) as f32)
                .collect();
            let want = naive_imdct(n, 1.0, &src);
            let mut got = vec![0f32; n];
            m.imdct(&mut got, &src);
            let maxerr = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(maxerr < 1e-2, "n={n} maxerr={maxerr}");
        }
    }

    #[test]
    fn channel_layout_stereo_and_51() {
        let core = DcaCore::new();
        let (remap, mask, n) = core.set_channel_layout(DCA_SPEAKER_LAYOUT_STEREO);
        assert_eq!(n, 2);
        assert_eq!(mask, 0x3);
        assert_eq!(remap, vec![DCA_SPEAKER_L, DCA_SPEAKER_R]);

        let mask51 = AUDIO_MODE_CH_MASK[9] | DCA_SPEAKER_MASK_LFE1;
        let (remap, wav, n) = core.set_channel_layout(mask51);
        assert_eq!(n, 6);
        assert_eq!(wav, 0x60F); // 5.1(side)
        assert_eq!(
            remap,
            vec![
                DCA_SPEAKER_L,
                DCA_SPEAKER_R,
                DCA_SPEAKER_C,
                DCA_SPEAKER_LFE1,
                DCA_SPEAKER_Ls,
                DCA_SPEAKER_Rs
            ]
        );
    }

    #[test]
    fn convert_bitstream_rejects() {
        assert_eq!(convert_bitstream(&[0, 0, 0], 3), Err(AVERROR_INVALIDDATA));
        assert_eq!(
            convert_bitstream(&[0x12, 0x34, 0x56, 0x78], 4),
            Err(AVERROR_INVALIDDATA)
        );
        let core = [0x7F, 0xFE, 0x80, 0x01, 1, 2, 3, 4];
        assert_eq!(convert_bitstream(&core, 8), Ok(core.to_vec()));
    }

    #[test]
    fn downmix_layout_option() {
        let mut d = DcaDecoder::new();
        d.set_downmix_layout(0x3);
        assert_eq!(d.core.request_channel_layout, DCA_SPEAKER_LAYOUT_STEREO);
        d.set_downmix_layout(0x60F);
        assert_eq!(d.core.request_channel_layout, DCA_SPEAKER_LAYOUT_5POINT1);
        d.set_downmix_layout(0x607);
        assert_eq!(d.core.request_channel_layout, DCA_SPEAKER_LAYOUT_5POINT0);
        d.set_downmix_layout(0x1234);
        assert_eq!(d.core.request_channel_layout, 0);
    }

    #[test]
    fn reject_garbage() {
        let mut dec = DcaDecoder::new();
        assert!(dec.decode_packet(&[0u8; 32]).is_err());
    }

    /// Deterministic garbage must never panic (malformed input is a normal
    /// error path), including packets with a valid core sync word.
    #[test]
    fn no_panic_on_garbage() {
        let mut dec = DcaDecoder::new();
        let mut seed = 0x1234_5678u32;
        for len in [16usize, 17, 63, 100, 1024, 4096] {
            for _ in 0..25 {
                let mut v = vec![0u8; len];
                for b in v.iter_mut() {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    *b = (seed >> 16) as u8;
                }
                if seed & 1 == 0 && len >= 4 {
                    v[..4].copy_from_slice(&DCA_SYNCWORD_CORE_BE.to_be_bytes());
                }
                let _ = dec.send_packet(Some(&AVPacket::new(&v)));
                let _ = dec.receive_frame();
            }
        }
    }
}
