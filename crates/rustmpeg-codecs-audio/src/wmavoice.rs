//! Windows Media Audio Voice decoder - literal port of
//! `libavcodec/wmavoice.c` (release/9.1).
//!
//! Bitstream: MSB-first (`GetBitContext`), one mono stream per packet with
//! `block_align`-sized packet units. Output is `AV_SAMPLE_FMT_FLT`.
//!
//! The postfilter (`do_apf`) is ported from the C code; its RDFT is the exact
//! `ff_tx_rdft_r2c/c2r` C codelet on top of `tx::Fft`, while the DCT-I/DST-I
//! pair (which needs the prime-factor FFT codelets for lengths 63/65) is
//! evaluated directly - see `wmavoice_tx` for the documented limit.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision
)]

use crate::acelp_filters::{
    ff_acelp_apply_order_2_transfer_function, ff_acelp_interpolatef, ff_tilt_compensation,
};
use crate::acelp_vectors::{ff_set_fixed_vector, ff_weighted_vector_sumf, AmrFixed};
use crate::celp_filters::{ff_celp_lp_synthesis_filterf, ff_celp_lp_zero_synthesis_filterf};
use crate::lsp::ff_acelp_lspd2lpc;
use crate::sinewin::ff_sine_window_init;
use crate::tx::{Cpx, Fft};
use crate::wmavoice_tables as T;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_bitstream::{ff_vlc_init_from_lengths, get_vlc2, GetBitContext, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMAVOICE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    av_clip_int16, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

const MAX_BLOCKS: usize = 8;
const MAX_LSPS: usize = 16;
const MAX_LSPS_ALIGN16: usize = 16;
const MAX_FRAMES: usize = 3;
const MAX_FRAMESIZE: usize = 160;
const MAX_SIGNAL_HISTORY: usize = 416;
const MAX_SFRAMESIZE: usize = MAX_FRAMESIZE * MAX_FRAMES;
const SFRAME_CACHE_MAXSIZE: usize = 256;
const VLC_NBITS: i32 = 6;

const ACB_TYPE_NONE: u8 = 0;
const ACB_TYPE_ASYMMETRIC: u8 = 1;
const ACB_TYPE_HAMMING: u8 = 2;

const FCB_TYPE_SILENCE: u8 = 0;
const FCB_TYPE_HARDCODED: u8 = 1;
const FCB_TYPE_AW_PULSES: u8 = 2;
const FCB_TYPE_EXC_PULSES: u8 = 3;

#[derive(Clone, Copy)]
struct FrameTypeDesc {
    n_blocks: u8,
    log_n_blocks: u8,
    acb_type: u8,
    fcb_type: u8,
    dbl_pulses: u8,
}

const FRAME_DESCS: [FrameTypeDesc; 17] = [
    FrameTypeDesc { n_blocks: 1, log_n_blocks: 0, acb_type: ACB_TYPE_NONE, fcb_type: FCB_TYPE_SILENCE, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_NONE, fcb_type: FCB_TYPE_HARDCODED, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_ASYMMETRIC, fcb_type: FCB_TYPE_AW_PULSES, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_ASYMMETRIC, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 2 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_ASYMMETRIC, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 5 },
    FrameTypeDesc { n_blocks: 4, log_n_blocks: 2, acb_type: ACB_TYPE_ASYMMETRIC, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 4, log_n_blocks: 2, acb_type: ACB_TYPE_ASYMMETRIC, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 2 },
    FrameTypeDesc { n_blocks: 4, log_n_blocks: 2, acb_type: ACB_TYPE_ASYMMETRIC, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 5 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 2 },
    FrameTypeDesc { n_blocks: 2, log_n_blocks: 1, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 5 },
    FrameTypeDesc { n_blocks: 4, log_n_blocks: 2, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 4, log_n_blocks: 2, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 2 },
    FrameTypeDesc { n_blocks: 4, log_n_blocks: 2, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 5 },
    FrameTypeDesc { n_blocks: 8, log_n_blocks: 3, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 0 },
    FrameTypeDesc { n_blocks: 8, log_n_blocks: 3, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 2 },
    FrameTypeDesc { n_blocks: 8, log_n_blocks: 3, acb_type: ACB_TYPE_HAMMING, fcb_type: FCB_TYPE_EXC_PULSES, dbl_pulses: 5 },
];

/// The frame-type VLC (22 codes, lengths below, symbols 0..21).
fn frame_type_vlc() -> &'static VlcTable {
    static TABLE: OnceLock<VlcTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        const BITS: [i8; 22] = [
            2, 2, 2, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 14,
        ];
        ff_vlc_init_from_lengths(VLC_NBITS, &BITS, None, 0)
            .expect("static frame_type_vlc")
    })
}

/// `av_ceil_log2`.
#[inline]
fn av_ceil_log2(x: i32) -> i32 {
    if x <= 1 {
        0
    } else {
        32 - ((x - 1) as u32).leading_zeros() as i32
    }
}

/// `av_log2_16bit`.
#[inline]
fn av_log2_16bit(v: u16) -> i32 {
    if v == 0 {
        0
    } else {
        15 - v.leading_zeros() as i32
    }
}

/// `MUL16`.
#[inline]
fn mul16(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b)
}

/// `MULH` - high 32 bits of a signed 32x32 product.
#[inline]
fn mulh(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

/// `UMULH` - high 32 bits of an unsigned 32x32 product.
#[inline]
fn umulh(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) >> 32) as u32
}

#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

#[inline]
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `ff_sine_windows[av_log2(n)]` for the window sizes used here.
#[inline]
fn sine_window(n: usize) -> &'static [f32] {
    crate::sinewin::ff_sine_windows(n.trailing_zeros() as usize)
}

// ---------------------------------------------------------------------------
// transforms used by the postfilter
// ---------------------------------------------------------------------------

/// The exact `ff_tx_rdft_r2c/c2r` C codelet for len 128 built on `tx::Fft`.
struct Rdft128 {
    fft: Fft,
    exp: Vec<f32>,
    len: usize,
    inverse: bool,
}

impl Rdft128 {
    fn new(inverse: bool) -> Self {
        let len = 128usize;
        let len4 = (len + 3) / 4;
        let scale = 1.0f64;
        let mut exp = vec![0f32; 8 + 2 * len4];
        let f = 2.0 * std::f64::consts::PI / len as f64;
        let m = if inverse { 2.0 * scale } else { scale };
        exp[0] = ((if inverse { 0.5 } else { 1.0 }) * m) as f32;
        exp[1] = (if inverse { 0.5 * m } else { 1.0 * m }) as f32;
        exp[2] = m as f32;
        exp[3] = (-m) as f32;
        exp[4] = ((0.5 - 0.0) * m) as f32;
        exp[5] = ((0.0 - 0.5) * m) as f32;
        exp[6] = ((0.5 - if inverse { 1.0 } else { 0.0 }) * m) as f32;
        exp[7] = (-(0.5 - if inverse { 1.0 } else { 0.0 }) * m) as f32;
        for i in 0..len4 {
            exp[8 + i] = (i as f64 * f).cos() as f32;
        }
        for i in 0..len4 {
            exp[8 + len4 + i] =
                ((len as f64 - i as f64 * 4.0) / 4.0 * f).cos() as f32
                    * if inverse { 1.0 } else { -1.0 };
        }
        Self {
            fft: Fft::new(len >> 1, inverse),
            exp,
            len,
            inverse,
        }
    }

    /// `ff_tx_rdft_r2c/c2r`; `buf` needs `len + 2` entries (the C code writes
    /// the two padding samples past `len`).
    fn run(&mut self, buf: &mut [f32]) {
        let len = self.len;
        let len2 = len >> 1;
        let len4 = len >> 2;
        let fact = &self.exp[..8];
        let tcos = &self.exp[8..8 + len4];
        let tsin = &self.exp[8 + len4..8 + 2 * len4];
        let inv = self.inverse;

        // data[] aliases buf[] as TXComplex.
        if inv {
            buf[1] = buf[2 * len2];
        } else {
            let src: Vec<Cpx> = (0..len2)
                .map(|i| Cpx { re: buf[2 * i], im: buf[2 * i + 1] })
                .collect();
            let mut dst = vec![Cpx::default(); len2];
            self.fft.run(&src, &mut dst);
            for i in 0..len2 {
                buf[2 * i] = dst[i].re;
                buf[2 * i + 1] = dst[i].im;
            }
        }

        let get = |buf: &[f32], i: usize| -> Cpx { Cpx { re: buf[2 * i], im: buf[2 * i + 1] } };
        let mut t0 = get(buf, 0);
        let dc_re = t0.re;
        buf[0] = dc_re + t0.im;
        buf[1] = dc_re - t0.im;
        buf[0] = fact[0] * buf[0];
        buf[1] = fact[1] * buf[1];
        buf[2 * len4] = fact[2] * buf[2 * len4];
        buf[2 * len4 + 1] = fact[3] * buf[2 * len4 + 1];

        let mut t = [Cpx::default(); 3];
        for i in 1..len4 {
            let d_i = get(buf, i);
            let d_li = get(buf, len2 - i);
            t[0].re = fact[4] * (d_i.re + d_li.re);
            t[0].im = fact[5] * (d_i.im - d_li.im);
            t[1].re = fact[6] * (d_i.im + d_li.im);
            t[1].im = fact[7] * (d_i.re - d_li.re);

            t[2].re = t[1].re * tcos[i] - t[1].im * tsin[i];
            t[2].im = t[1].re * tsin[i] + t[1].im * tcos[i];

            buf[2 * i] = t[0].re + t[2].re;
            buf[2 * i + 1] = t[2].im - t[0].im;
            buf[2 * (len2 - i)] = t[0].re - t[2].re;
            buf[2 * (len2 - i) + 1] = t[2].im + t[0].im;
        }

        if inv {
            let src: Vec<Cpx> = (0..len2)
                .map(|i| Cpx { re: buf[2 * i], im: buf[2 * i + 1] })
                .collect();
            let mut dst = vec![Cpx::default(); len2];
            self.fft.run(&src, &mut dst);
            for i in 0..len2 {
                buf[2 * i] = dst[i].re;
                buf[2 * i + 1] = dst[i].im;
            }
        } else {
            buf[2 * len2] = buf[1];
            buf[1] = 0.0;
            buf[2 * len2 + 1] = 0.0;
        }
    }
}

/// DCT-I as configured by wmavoice (`AV_TX_FLOAT_DCT_I`, len 64, scale 1/64).
///
/// Documented limit: the upstream C codelet evaluates this through a
/// `rdft_r2r_mod2` of length 126 whose sub-FFT is a prime-factor FFT (7x9).
/// This port evaluates the same cosine transform directly in `f64`; the
/// postfilter path is therefore numerically close but not bit-exact.
struct DctI64 {
    len: usize,
    scale: f32,
}

impl DctI64 {
    fn new(len: usize, scale: f32) -> Self {
        Self { len, scale }
    }

    fn run(&self, dst: &mut [f32], src: &[f32]) {
        // AV_TX_FLOAT_DCT_I (unnormalised DCT-I) with the av_tx scale applied.
        let n = self.len;
        for k in 0..n {
            let mut sum = f64::from(src[0]) + if k & 1 == 0 { f64::from(src[n - 1]) } else { -f64::from(src[n - 1]) };
            for j in 1..n - 1 {
                sum += 2.0
                    * f64::from(src[j])
                    * (std::f64::consts::PI * j as f64 * k as f64 / (n - 1) as f64).cos();
            }
            dst[k] = (sum * f64::from(self.scale)) as f32;
        }
    }
}

/// DST-I as configured by wmavoice (`AV_TX_FLOAT_DST_I`, len 64, scale 1/64).
///
/// Documented limit: same as [`DctI64`] (direct `f64` evaluation instead of
/// the upstream `rdft_r2i_mod2` + prime-factor FFT path).
struct DstI64 {
    len: usize,
    scale: f32,
}

impl DstI64 {
    fn new(len: usize, scale: f32) -> Self {
        Self { len, scale }
    }

    fn run(&self, dst: &mut [f32], src: &[f32]) {
        let n = self.len;
        for k in 0..n {
            let mut sum = 0.0f64;
            for j in 0..n {
                sum += f64::from(src[j])
                    * (std::f64::consts::PI * (j + 1) as f64 * (k + 1) as f64 / (n + 1) as f64)
                        .sin();
            }
            dst[k] = (sum * f64::from(self.scale)) as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// decoder state
// ---------------------------------------------------------------------------

struct WmaVoiceCtx {
    // global / init values
    vbm_tree: [i8; 25],
    spillover_bitsize: i32,
    history_nsamples: usize,
    do_apf: bool,
    denoise_strength: usize,
    denoise_tilt_corr: bool,
    dc_level: i32,
    lsps: usize,
    lsp_q_mode: bool,
    lsp_def_mode: bool,
    min_pitch_val: i32,
    max_pitch_val: i32,
    pitch_nbits: i32,
    block_pitch_nbits: i32,
    block_pitch_range: i32,
    block_delta_pitch_nbits: i32,
    block_delta_pitch_hrange: i32,
    block_conv_table: [u16; 4],

    // packet values
    spillover_nbits: i32,
    has_residual_lsps: bool,
    skip_bits_next: i32,
    sframe_cache: Vec<u8>,
    sframe_cache_size: i32,
    /// The C `s->pb` writer, kept across packets (the spillover path appends
    /// to the bits cached by the previous packet).
    pb: Option<PutBitContext>,

    // frame / superframe values
    prev_lsps: [f64; MAX_LSPS],
    last_pitch_val: i32,
    last_acb_type: u8,
    pitch_diff_sh16: i32,
    silence_gain: f32,
    aw_idx_is_ext: bool,
    aw_pulse_range: i32,
    aw_n_pulses: [i32; 2],
    aw_first_pulse_off: [i32; 2],
    aw_next_pulse_off_cache: i32,
    frame_cntr: i32,
    nb_superframes: i32,
    gain_pred_err: [f32; 6],
    excitation_history: [f32; MAX_SIGNAL_HISTORY],
    synth_history: [f32; MAX_LSPS],

    // postfilter
    rdft: Rdft128,
    irdft: Rdft128,
    dct: DctI64,
    dst: DstI64,
    sin: [f32; 511],
    cos: [f32; 511],
    postfilter_agc: f32,
    dcf_mem: [f32; 2],
    zero_exc_pf: Vec<f32>,
    denoise_filter_cache: [f32; MAX_FRAMESIZE],
    denoise_filter_cache_size: i32,
    tilted_lpcs_pf: [f32; 0x82],
    denoise_coeffs_pf: [f32; 0x82],
    synth_filter_out_buf: [f32; 0x80 + MAX_LSPS_ALIGN16],

    // stream parameters
    sample_rate: i32,
    block_align: i32,
    queue: VecDeque<AVFrame>,
}

impl WmaVoiceCtx {
    fn new() -> Self {
        Self {
            vbm_tree: [-1; 25],
            spillover_bitsize: 0,
            history_nsamples: 0,
            do_apf: false,
            denoise_strength: 0,
            denoise_tilt_corr: false,
            dc_level: 0,
            lsps: 0,
            lsp_q_mode: false,
            lsp_def_mode: false,
            min_pitch_val: 0,
            max_pitch_val: 0,
            pitch_nbits: 0,
            block_pitch_nbits: 0,
            block_pitch_range: 0,
            block_delta_pitch_nbits: 0,
            block_delta_pitch_hrange: 0,
            block_conv_table: [0; 4],
            spillover_nbits: 0,
            has_residual_lsps: false,
            skip_bits_next: 0,
            sframe_cache: vec![0u8; SFRAME_CACHE_MAXSIZE],
            sframe_cache_size: 0,
            pb: None,
            prev_lsps: [0.0; MAX_LSPS],
            last_pitch_val: 40,
            last_acb_type: ACB_TYPE_NONE,
            pitch_diff_sh16: 0,
            silence_gain: 0.0,
            aw_idx_is_ext: false,
            aw_pulse_range: 0,
            aw_n_pulses: [0; 2],
            aw_first_pulse_off: [0; 2],
            aw_next_pulse_off_cache: 0,
            frame_cntr: 0,
            nb_superframes: 0,
            gain_pred_err: [0.0; 6],
            excitation_history: [0.0; MAX_SIGNAL_HISTORY],
            synth_history: [0.0; MAX_LSPS],
            rdft: Rdft128::new(false),
            irdft: Rdft128::new(true),
            dct: DctI64::new(64, 1.0 / 64.0),
            dst: DstI64::new(64, 1.0 / 64.0),
            sin: [0.0; 511],
            cos: [0.0; 511],
            postfilter_agc: 0.0,
            dcf_mem: [0.0; 2],
            zero_exc_pf: vec![0.0; MAX_SIGNAL_HISTORY + MAX_SFRAMESIZE],
            denoise_filter_cache: [0.0; MAX_FRAMESIZE],
            denoise_filter_cache_size: 0,
            tilted_lpcs_pf: [0.0; 0x82],
            denoise_coeffs_pf: [0.0; 0x82],
            synth_filter_out_buf: [0.0; 0x80 + MAX_LSPS_ALIGN16],
            sample_rate: 0,
            block_align: 0,
            queue: VecDeque::new(),
        }
    }

    fn flush(&mut self) {
        self.postfilter_agc = 0.0;
        self.sframe_cache_size = 0;
        self.pb = None;
        self.skip_bits_next = 0;
        for n in 0..self.lsps {
            self.prev_lsps[n] =
                std::f64::consts::PI * (n as f64 + 1.0) / (self.lsps as f64 + 1.0);
        }
        self.excitation_history = [0.0; MAX_SIGNAL_HISTORY];
        self.synth_history = [0.0; MAX_LSPS];
        self.gain_pred_err = [0.0; 6];
        if self.do_apf {
            let lsps = self.lsps;
            let base = MAX_LSPS_ALIGN16 - lsps;
            for v in self.synth_filter_out_buf[base..base + lsps].iter_mut() {
                *v = 0.0;
            }
            self.dcf_mem = [0.0; 2];
            for v in self.zero_exc_pf[..self.history_nsamples].iter_mut() {
                *v = 0.0;
            }
            self.denoise_filter_cache = [0.0; MAX_FRAMESIZE];
        }
    }
}

// ---------------------------------------------------------------------------
// postfilter
// ---------------------------------------------------------------------------

fn tilt_factor(lpcs: &[f32], n_lpcs: usize) -> f32 {
    let rh0 = 1.0 + crate::celp_math::ff_scalarproduct_float_c(&lpcs[..n_lpcs], &lpcs[..n_lpcs]);
    let rh1 = lpcs[0]
        + crate::celp_math::ff_scalarproduct_float_c(&lpcs[..n_lpcs], &lpcs[1..n_lpcs]);
    rh1 / rh0
}

fn adaptive_gain_control(
    out: &mut [f32],
    input: &[f32],
    speech_synth: &[f32],
    size: usize,
    alpha: f32,
    gain_mem: &mut f32,
) {
    let mut speech_energy = 0.0f32;
    let mut postfilter_energy = 0.0f32;
    for i in 0..size {
        speech_energy += speech_synth[i].abs();
        postfilter_energy += input[i].abs();
    }
    let gain_scale_factor = if postfilter_energy == 0.0 {
        0.0
    } else {
        (1.0 - alpha) * speech_energy / postfilter_energy
    };
    let mut mem = *gain_mem;
    for i in 0..size {
        mem = alpha * mem + gain_scale_factor;
        out[i] = input[i] * mem;
    }
    *gain_mem = mem;
}

/// `kalman_smoothen`; `input` is the excitation buffer and `in_start` the
/// index of its first sample (history precedes it).
fn kalman_smoothen(
    s: &WmaVoiceCtx,
    pitch: i32,
    input: &[f32],
    in_start: usize,
    out: &mut [f32],
    size: usize,
) -> i32 {
    let first = -(s.min_pitch_val.max(pitch - 3)) as isize;
    let end = -(s.max_pitch_val.min(pitch + 3)) as isize;
    let base = in_start as isize;
    let sp = |a: isize, b: isize| {
        crate::celp_math::ff_scalarproduct_float_c(
            &input[(base + a) as usize..(base + a) as usize + size],
            &input[(base + b) as usize..(base + b) as usize + size],
        )
    };

    let mut optimal_gain = 0.0f32;
    let mut best_hist_ptr = isize::MIN;
    let mut ptr = first;
    loop {
        let dot = sp(0, ptr);
        if dot > optimal_gain {
            optimal_gain = dot;
            best_hist_ptr = ptr;
        }
        ptr -= 1;
        if ptr < end {
            break;
        }
    }

    if optimal_gain <= 0.0 {
        return -1;
    }
    let dot = sp(best_hist_ptr, best_hist_ptr);
    if dot <= 0.0 {
        return -1;
    }
    let dot = if optimal_gain <= dot {
        dot / (dot + 0.6 * optimal_gain)
    } else {
        0.625
    };
    for n in 0..size {
        let b = input[(base + best_hist_ptr) as usize + n];
        out[n] = b + dot * (input[in_start + n] - b);
    }
    0
}

fn calc_input_response(
    s: &mut WmaVoiceCtx,
    lpcs_src: &[f32],
    fcb_type: u8,
    coeffs_dst: &mut [f32],
    remainder: usize,
) {
    let mut min = 15.0f32;
    let mut max = -15.0f32;
    let mut coeffs: Vec<f32> = coeffs_dst[..0x82].to_vec();
    let mut lpcs = [0f32; 0x82];
    let mut lpcs_dct = [0f32; 0x82];

    // RDFT of the LPCs (r2c). Source and destination are distinct in C; the
    // port copies the source into the working buffer first.
    lpcs[..0x82].copy_from_slice(&lpcs_src[..0x82]);
    s.rdft.run(&mut lpcs);

    let mut last_coeff = 0f32;
    {
        let mut log_range = |assign: f32| -> f32 {
            let tmp = assign.max(1e-31f32).log10();
            max = max.max(tmp);
            min = min.min(tmp);
            tmp
        };
        last_coeff = log_range(lpcs[64] * lpcs[64]);
        for n in 1..64 {
            let v = lpcs[n * 2] * lpcs[n * 2] + lpcs[n * 2 + 1] * lpcs[n * 2 + 1];
            lpcs[n] = log_range(v);
        }
        lpcs[0] = log_range(lpcs[0] * lpcs[0]);
    }
    let range = max - min;
    lpcs[64] = last_coeff;

    let irange = if range > 0.0 { 64.0 / range } else { 0.0 };
    let gain_mul = range
        * if fcb_type == FCB_TYPE_HARDCODED {
            5.0 / 13.0
        } else {
            5.0 / 14.7
        };
    let angle_mul = (f64::from(gain_mul) * (8.0 * std::f64::consts::LN_10 / std::f64::consts::PI)) as f32;

    for n in 0..=64 {
        let mut idx = ((max - lpcs[n]) * irange - 1.0).round_ties_even() as i32;
        idx = idx.max(0);
        let pwr = T::WMAVOICE_DENOISE_POWER_TABLE[s.denoise_strength * 64 + idx as usize];
        lpcs[n] = angle_mul * pwr;

        // 70.57 =~ 1/log10(1.0331663)
        let idxd = av_clipd(
            (f64::from(pwr) * f64::from(gain_mul) - 0.0295) * 70.570526123,
            0.0,
            f64::from(i32::MAX / 2),
        );
        let idx = idxd as i32;
        coeffs[n] = if idx > 127 {
            T::WMAVOICE_ENERGY_TABLE[127] * 1.0331663f32.powf((idx - 127) as f32)
        } else {
            T::WMAVOICE_ENERGY_TABLE[idx.max(0) as usize]
        };
    }

    s.dct.run(&mut lpcs_dct[..64], &lpcs[..64]);
    s.dst.run(&mut lpcs[..64], &lpcs_dct[..64]);

    let clip255 = |v: f32| -> usize {
        let v = if v < -255.0 {
            -255.0
        } else if v > 255.0 {
            255.0
        } else {
            v
        };
        (255 + v as i32) as usize
    };

    let mut idx = clip255(lpcs[64]);
    coeffs[0] *= s.cos[idx];
    idx = clip255(lpcs[64] - 2.0 * lpcs[63]);
    let last_coeff = coeffs[64] * s.cos[idx];
    let mut n = 63usize;
    loop {
        idx = clip255(-lpcs[64] - 2.0 * lpcs[n - 1]);
        coeffs[n * 2 + 1] = coeffs[n] * s.sin[idx];
        coeffs[n * 2] = coeffs[n] * s.cos[idx];

        n -= 1;
        if n == 0 {
            break;
        }

        idx = clip255(lpcs[64] - 2.0 * lpcs[n - 1]);
        coeffs[n * 2 + 1] = coeffs[n] * s.sin[idx];
        coeffs[n * 2] = coeffs[n] * s.cos[idx];

        n -= 1;
    }
    coeffs[64] = last_coeff;

    // back into the real domain (c2r)
    coeffs_dst[..0x82].copy_from_slice(&coeffs[..0x82]);
    s.irdft.run(coeffs_dst);
    coeffs.copy_from_slice(&coeffs_dst[..0x82]);

    for v in coeffs_dst[remainder..128].iter_mut() {
        *v = 0.0;
    }
    if s.denoise_tilt_corr {
        let mut tilt_mem = 0f32;
        coeffs_dst[remainder - 1] = 0.0;
        let tf = tilt_factor(coeffs_dst, remainder - 1);
        ff_tilt_compensation(&mut tilt_mem, -1.8 * tf, coeffs_dst, remainder);
    }
    let sq = (1.0 / 64.0)
        * (1.0 / crate::celp_math::ff_scalarproduct_float_c(
            &coeffs_dst[..remainder],
            &coeffs_dst[..remainder],
        ))
        .sqrt();
    for v in coeffs_dst[..remainder].iter_mut() {
        *v *= sq;
    }
}

fn wiener_denoise(s: &mut WmaVoiceCtx, fcb_type: u8, size: usize, lpcs: &[f32]) {
    let mut synth_pf: Vec<f32> = s.synth_filter_out_buf[MAX_LSPS_ALIGN16..].to_vec();
    if fcb_type != FCB_TYPE_SILENCE {
        let mut coeffs_f = [0f32; 0x82];
        let mut synth_f = [0f32; 0x82];
        let mut tilt_mem = 0f32;

        s.tilted_lpcs_pf[0] = 1.0;
        s.tilted_lpcs_pf[1..1 + s.lsps].copy_from_slice(&lpcs[..s.lsps]);
        for v in s.tilted_lpcs_pf[s.lsps + 1..128].iter_mut() {
            *v = 0.0;
        }
        let tf = tilt_factor(lpcs, s.lsps);
        ff_tilt_compensation(&mut tilt_mem, 0.7 * tf, &mut s.tilted_lpcs_pf, s.lsps + 2);

        let remainder = (127 - size).min(size - 1);
        let tilted: Vec<f32> = s.tilted_lpcs_pf.to_vec();
        let mut coeffs: Vec<f32> = s.denoise_coeffs_pf.to_vec();
        calc_input_response(s, &tilted, fcb_type, &mut coeffs, remainder);
        s.denoise_coeffs_pf.copy_from_slice(&coeffs);

        for v in synth_pf[size..128].iter_mut() {
            *v = 0.0;
        }
        synth_f[..128].copy_from_slice(&synth_pf[..128]);
        s.rdft.run(&mut synth_f); // writes the two padding samples
        coeffs_f[..130].copy_from_slice(&s.denoise_coeffs_pf[..130]);
        s.rdft.run(&mut coeffs_f);

        synth_f[0] *= coeffs_f[0];
        synth_f[1] *= coeffs_f[1];
        for n in 1..=64 {
            let v1 = synth_f[n * 2];
            let v2 = synth_f[n * 2 + 1];
            synth_f[n * 2] = v1 * coeffs_f[n * 2] - v2 * coeffs_f[n * 2 + 1];
            synth_f[n * 2 + 1] = v2 * coeffs_f[n * 2] + v1 * coeffs_f[n * 2 + 1];
        }
        s.irdft.run(&mut synth_f);
        synth_pf[..128].copy_from_slice(&synth_f[..128]);
    }

    // merge filter output with the history of previous runs
    if s.denoise_filter_cache_size > 0 {
        let lim = (s.denoise_filter_cache_size as usize).min(size);
        for n in 0..lim {
            synth_pf[n] += s.denoise_filter_cache[n];
        }
        s.denoise_filter_cache_size -= lim as i32;
        let sz = s.denoise_filter_cache_size as usize;
        s.denoise_filter_cache.copy_within(size..size + sz, 0);
    }

    // move remainder of filter output into a cache for future runs
    let mut remainder = 0usize;
    if fcb_type != FCB_TYPE_SILENCE {
        remainder = (127 - size).min(size - 1);
        let lim = remainder.min(s.denoise_filter_cache_size.max(0) as usize);
        for n in 0..lim {
            s.denoise_filter_cache[n] += synth_pf[size + n];
        }
        if lim < remainder {
            for n in lim..remainder {
                s.denoise_filter_cache[n] = synth_pf[size + n];
            }
            s.denoise_filter_cache_size = remainder as i32;
        }
    }

    s.synth_filter_out_buf[MAX_LSPS_ALIGN16..MAX_LSPS_ALIGN16 + 128]
        .copy_from_slice(&synth_pf[..128]);
}

fn postfilter(
    s: &mut WmaVoiceCtx,
    synth: &[f32],
    synth_start: usize,
    samples: &mut [f32],
    size: usize,
    lpcs: &[f32],
    zero_off: usize,
    fcb_type: u8,
    pitch: i32,
) {
    let mut synth_filter_in_buf = [0f32; MAX_FRAMESIZE / 2];
    let lsps = s.lsps;

    // generate excitation from input signal
    {
        let exc = &mut s.zero_exc_pf[zero_off..zero_off + size];
        ff_celp_lp_zero_synthesis_filterf(exc, lpcs, synth, synth_start, size, lsps);
    }

    let use_smoothed = fcb_type >= FCB_TYPE_AW_PULSES
        && kalman_smoothen(s, pitch, &s.zero_exc_pf, zero_off, &mut synth_filter_in_buf, size) == 0;
    let synth_filter_in: Vec<f32> = if use_smoothed {
        synth_filter_in_buf[..size].to_vec()
    } else {
        s.zero_exc_pf[zero_off..zero_off + size].to_vec()
    };

    // re-synthesize speech after smoothening, and keep history
    ff_celp_lp_synthesis_filterf(
        &mut s.synth_filter_out_buf,
        MAX_LSPS_ALIGN16,
        lpcs,
        &synth_filter_in,
        size,
        lsps,
    );
    let syn = &mut s.synth_filter_out_buf;
    let src = MAX_LSPS_ALIGN16 + size - lsps;
    for n in 0..lsps {
        syn[MAX_LSPS_ALIGN16 - lsps + n] = syn[src + n];
    }

    wiener_denoise(s, fcb_type, size, lpcs);

    let synth_pf: Vec<f32> = s.synth_filter_out_buf[MAX_LSPS_ALIGN16..MAX_LSPS_ALIGN16 + size].to_vec();
    adaptive_gain_control(samples, &synth_pf, &synth[synth_start..], size, 0.99, &mut s.postfilter_agc);

    if s.dc_level > 8 {
        let input = samples.to_vec();
        ff_acelp_apply_order_2_transfer_function(
            samples,
            &input,
            &[-1.99997, 1.0],
            &[-1.9330735188, 0.93589198496],
            0.93980580475,
            &mut s.dcf_mem,
            size,
        );
    }
}

// ---------------------------------------------------------------------------
// LSP dequantisation
// ---------------------------------------------------------------------------

fn dequant_lsps_adv(
    lsps: &mut [f64],
    num: usize,
    values: &[u16],
    sizes: &[u16],
    n_stages: usize,
    table: &[u8],
    mul_q: &[f64],
    base_q: &[f64],
) {
    for v in lsps[..num].iter_mut() {
        *v = 0.0;
    }
    let mut tpos = 0usize;
    for n in 0..n_stages {
        let t_off = &table[tpos + values[n] as usize * num..];
        let base = base_q[n];
        let mul = mul_q[n];
        for m in 0..num {
            lsps[m] += base + mul * f64::from(t_off[m]);
        }
        tpos += sizes[n] as usize * num;
    }
}

const VEC_SIZES_10I: [u16; 4] = [256, 64, 32, 32];
const MUL_LSF_10I: [f64; 4] = [
    5.2187144800e-3,
    1.4626986422e-3,
    9.6179549166e-4,
    1.1325736225e-3,
];
const BASE_LSF_10I: [f64; 4] = [
    std::f64::consts::PI * -2.15522e-1,
    std::f64::consts::PI * -6.1646e-2,
    std::f64::consts::PI * -3.3486e-2,
    std::f64::consts::PI * -5.7408e-2,
];

fn dequant_lsp10i(gb: &mut GetBitContext, lsps: &mut [f64]) {
    let v = [
        gb.get_bits(8) as u16,
        gb.get_bits(6) as u16,
        gb.get_bits(5) as u16,
        gb.get_bits(5) as u16,
    ];
    dequant_lsps_adv(
        lsps,
        10,
        &v,
        &VEC_SIZES_10I,
        4,
        &T::WMAVOICE_DQ_LSP10I,
        &MUL_LSF_10I,
        &BASE_LSF_10I,
    );
}

const VEC_SIZES_10R: [u16; 3] = [128, 64, 64];
const MUL_LSF_10R: [f64; 3] = [2.5807601174e-3, 1.2354460219e-3, 1.1763821673e-3];
const BASE_LSF_10R: [f64; 3] = [
    std::f64::consts::PI * -1.07448e-1,
    std::f64::consts::PI * -5.2706e-2,
    std::f64::consts::PI * -5.1634e-2,
];

fn dequant_lsp10r(
    gb: &mut GetBitContext,
    i_lsps: &mut [f64],
    old: &[f64],
    a1: &mut [f64],
    a2: &mut [f64],
    q_mode: bool,
) {
    let ipol: &[f32] = if q_mode {
        &T::WMAVOICE_LSP10_INTERCOEFF_B
    } else {
        &T::WMAVOICE_LSP10_INTERCOEFF_A
    };
    dequant_lsp10i(gb, i_lsps);

    let interpol = gb.get_bits(5) as usize;
    let v = [
        gb.get_bits(7) as u16,
        gb.get_bits(6) as u16,
        gb.get_bits(6) as u16,
    ];

    for n in 0..10 {
        let delta = old[n] - i_lsps[n];
        a1[n] = f64::from(ipol[interpol * 20 + n]) * delta + i_lsps[n];
        a1[10 + n] = f64::from(ipol[interpol * 20 + 10 + n]) * delta + i_lsps[n];
    }

    dequant_lsps_adv(
        a2,
        20,
        &v,
        &VEC_SIZES_10R,
        3,
        &T::WMAVOICE_DQ_LSP10R,
        &MUL_LSF_10R,
        &BASE_LSF_10R,
    );
}

const VEC_SIZES_16I: [u16; 5] = [256, 64, 128, 64, 128];
const MUL_LSF_16I: [f64; 5] = [
    3.3439586280e-3,
    6.9908173703e-4,
    3.3216608306e-3,
    1.0334960326e-3,
    3.1899104283e-3,
];
const BASE_LSF_16I: [f64; 5] = [
    std::f64::consts::PI * -1.27576e-1,
    std::f64::consts::PI * -2.4292e-2,
    std::f64::consts::PI * -1.28094e-1,
    std::f64::consts::PI * -3.2128e-2,
    std::f64::consts::PI * -1.29816e-1,
];

fn dequant_lsp16i(gb: &mut GetBitContext, lsps: &mut [f64]) {
    let v = [
        gb.get_bits(8) as u16,
        gb.get_bits(6) as u16,
        gb.get_bits(7) as u16,
        gb.get_bits(6) as u16,
        gb.get_bits(7) as u16,
    ];

    dequant_lsps_adv(
        lsps,
        5,
        &v,
        &VEC_SIZES_16I[..2],
        2,
        &T::WMAVOICE_DQ_LSP16I1,
        &MUL_LSF_16I[..2],
        &BASE_LSF_16I[..2],
    );
    dequant_lsps_adv(
        &mut lsps[5..],
        5,
        &v[2..],
        &VEC_SIZES_16I[2..4],
        2,
        &T::WMAVOICE_DQ_LSP16I2,
        &MUL_LSF_16I[2..4],
        &BASE_LSF_16I[2..4],
    );
    dequant_lsps_adv(
        &mut lsps[10..],
        6,
        &v[4..],
        &VEC_SIZES_16I[4..],
        1,
        &T::WMAVOICE_DQ_LSP16I3,
        &MUL_LSF_16I[4..],
        &BASE_LSF_16I[4..],
    );
}

const VEC_SIZES_16R: [u16; 3] = [128, 128, 128];
const MUL_LSF_16R: [f64; 3] = [1.2232979501e-3, 1.4062241527e-3, 1.6114744851e-3];
const BASE_LSF_16R: [f64; 3] = [
    std::f64::consts::PI * -5.5830e-2,
    std::f64::consts::PI * -5.2908e-2,
    std::f64::consts::PI * -5.4776e-2,
];

fn dequant_lsp16r(
    gb: &mut GetBitContext,
    i_lsps: &mut [f64],
    old: &[f64],
    a1: &mut [f64],
    a2: &mut [f64],
    q_mode: bool,
) {
    let ipol: &[f32] = if q_mode {
        &T::WMAVOICE_LSP16_INTERCOEFF_B
    } else {
        &T::WMAVOICE_LSP16_INTERCOEFF_A
    };
    dequant_lsp16i(gb, i_lsps);

    let interpol = gb.get_bits(5) as usize;
    let v = [
        gb.get_bits(7) as u16,
        gb.get_bits(7) as u16,
        gb.get_bits(7) as u16,
    ];

    for n in 0..16 {
        let delta = old[n] - i_lsps[n];
        a1[n] = f64::from(ipol[interpol * 32 + n]) * delta + i_lsps[n];
        a1[16 + n] = f64::from(ipol[interpol * 32 + 16 + n]) * delta + i_lsps[n];
    }

    dequant_lsps_adv(
        a2,
        10,
        &v,
        &VEC_SIZES_16R,
        1,
        &T::WMAVOICE_DQ_LSP16R1,
        &MUL_LSF_16R,
        &BASE_LSF_16R,
    );
    dequant_lsps_adv(
        &mut a2[10..],
        10,
        &v[1..],
        &VEC_SIZES_16R[1..],
        1,
        &T::WMAVOICE_DQ_LSP16R2,
        &MUL_LSF_16R[1..],
        &BASE_LSF_16R[1..],
    );
    dequant_lsps_adv(
        &mut a2[20..],
        12,
        &v[2..],
        &VEC_SIZES_16R[2..],
        1,
        &T::WMAVOICE_DQ_LSP16R3,
        &MUL_LSF_16R[2..],
        &BASE_LSF_16R[2..],
    );
}

// ---------------------------------------------------------------------------
// pitch-adaptive window coding
// ---------------------------------------------------------------------------

const AW_START_OFFSET: [i16; 94] = [
    -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15, 18, 17, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63, 65,
    67, 69, 71, 73, 75, 77, 79, 81, 83, 85, 87, 89, 91, 93, 95, 97, 99, 101, 103, 105, 107, 109,
    111, 113, 115, 117, 119, 121, 123, 125, 127, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147,
    149, 151, 153, 155, 157, 159,
];

fn aw_parse_coords(s: &mut WmaVoiceCtx, gb: &mut GetBitContext, pitch: &[i32; MAX_BLOCKS]) {
    s.aw_idx_is_ext = false;
    let mut bits = gb.get_bits(6) as i32;
    if bits >= 54 {
        s.aw_idx_is_ext = true;
        bits += (bits - 54) * 3 + gb.get_bits(2) as i32;
    }

    s.aw_pulse_range = if pitch[0].min(pitch[1]) > 32 { 24 } else { 16 };
    let mut offset = AW_START_OFFSET[bits as usize] as i32;
    while offset < 0 {
        offset += pitch[0];
    }
    s.aw_n_pulses[0] = (pitch[0] - 1 + MAX_FRAMESIZE as i32 / 2 - offset) / pitch[0];
    s.aw_first_pulse_off[0] = offset - s.aw_pulse_range / 2;
    offset += s.aw_n_pulses[0] * pitch[0];
    s.aw_n_pulses[1] = (pitch[1] - 1 + MAX_FRAMESIZE as i32 - offset) / pitch[1];
    s.aw_first_pulse_off[1] = offset - (MAX_FRAMESIZE as i32 + s.aw_pulse_range) / 2;

    if AW_START_OFFSET[bits as usize] < MAX_FRAMESIZE as i16 / 2 {
        while s.aw_first_pulse_off[1] - pitch[1] + s.aw_pulse_range > 0 {
            s.aw_first_pulse_off[1] -= pitch[1];
        }
        if AW_START_OFFSET[bits as usize] < 0 {
            while s.aw_first_pulse_off[0] - pitch[0] + s.aw_pulse_range > 0 {
                s.aw_first_pulse_off[0] -= pitch[0];
            }
        }
    }
}

fn aw_pulse_set2(
    s: &mut WmaVoiceCtx,
    gb: &mut GetBitContext,
    block_idx: usize,
    fcb: &mut AmrFixed,
) -> i32 {
    let mut use_mask_mem = [0u16; 9];
    let mut pulse_off = s.aw_first_pulse_off[block_idx];
    let mut start_off = 0usize;

    if s.aw_n_pulses[block_idx] > 0 {
        while pulse_off + s.aw_pulse_range < 1 {
            pulse_off += fcb.pitch_lag;
        }
    }

    let range = if s.aw_n_pulses[0] > 0 {
        if block_idx == 0 {
            32
        } else {
            if s.aw_n_pulses[block_idx] > 0 {
                pulse_off = s.aw_next_pulse_off_cache;
            }
            8
        }
    } else {
        16
    };
    let mut pulse_start = if s.aw_n_pulses[block_idx] > 0 {
        pulse_off - range / 2
    } else {
        0
    };

    use_mask_mem[0] = 0;
    use_mask_mem[1] = 0;
    for v in use_mask_mem[2..7].iter_mut() {
        *v = 0xFFFF;
    }
    use_mask_mem[7] = 0;
    use_mask_mem[8] = 0;

    if s.aw_n_pulses[block_idx] > 0 {
        let mut idx = pulse_off;
        while idx < MAX_FRAMESIZE as i32 / 2 {
            let mut excl_range = s.aw_pulse_range;
            // C indexes use_mask[] (= mem + 2) with an arithmetic shift, so
            // a negative idx reaches mem[0]; keep the signed math.
            let mut ptr = ((idx >> 4) + 2) as usize;
            let first_sh = 16 - (idx & 15);
            use_mask_mem[ptr] &= ((0xFFFFu32 << first_sh) & 0xFFFF) as u16;
            ptr += 1;
            excl_range -= first_sh;
            if excl_range >= 16 {
                use_mask_mem[ptr] = 0;
                ptr += 1;
                use_mask_mem[ptr] &= (0xFFFFu32 >> (excl_range - 16)) as u16;
            } else {
                use_mask_mem[ptr] &= (0xFFFFu32 >> excl_range) as u16;
            }
            idx += fcb.pitch_lag;
        }
    }

    // find the 'aidx'th offset that is not excluded
    let aidx = gb.get_bits(if s.aw_n_pulses[0] > 0 { 5 - 2 * block_idx as i32 } else { 4 }) as i32;
    let mut n = 0i32;
    while n <= aidx {
        let mut idx = pulse_start;
        while idx < 0 {
            idx += fcb.pitch_lag;
        }
        if idx >= MAX_FRAMESIZE as i32 / 2 {
            if use_mask_mem[2] != 0 {
                idx = 0x0F;
            } else if use_mask_mem[3] != 0 {
                idx = 0x1F;
            } else if use_mask_mem[4] != 0 {
                idx = 0x2F;
            } else if use_mask_mem[5] != 0 {
                idx = 0x3F;
            } else if use_mask_mem[6] != 0 {
                idx = 0x4F;
            } else {
                return -1;
            }
            idx -= av_log2_16bit(use_mask_mem[(idx >> 4) as usize]);
        }
        let m = (idx >> 4) as usize + 2;
        let bit = 0x8000u16 >> (idx & 15);
        if use_mask_mem[m] & bit != 0 {
            use_mask_mem[m] &= !bit;
            n += 1;
            start_off = idx as usize;
        }
        pulse_start += 1;
    }

    fcb.x[fcb.n as usize] = start_off as i32;
    fcb.y[fcb.n as usize] = if gb.get_bits1() != 0 { -1.0 } else { 1.0 };
    fcb.n += 1;

    let n2 = (MAX_FRAMESIZE as i32 / 2 - start_off as i32) % fcb.pitch_lag;
    s.aw_next_pulse_off_cache = if n2 != 0 { fcb.pitch_lag - n2 } else { 0 };
    0
}

fn aw_pulse_set1(
    s: &mut WmaVoiceCtx,
    gb: &mut GetBitContext,
    block_idx: usize,
    fcb: &mut AmrFixed,
) {
    let mut val = gb.get_bits(12 - 2 * (s.aw_idx_is_ext as i32) * (block_idx == 0) as i32) as i32;

    if s.aw_n_pulses[block_idx] > 0 {
        let (n_pulses, v_mask, i_mask, sh) = if s.aw_pulse_range == 24 {
            (3i32, 8i32, 7i32, 4i32)
        } else {
            (4, 4, 3, 3)
        };
        let mut n = n_pulses - 1;
        while n >= 0 {
            let idx = fcb.n as usize;
            fcb.y[idx] = if val & v_mask != 0 { -1.0 } else { 1.0 };
            fcb.x[idx] = (val & i_mask) * n_pulses + n + s.aw_first_pulse_off[block_idx];
            while fcb.x[idx] < 0 {
                fcb.x[idx] += fcb.pitch_lag;
            }
            if fcb.x[idx] < MAX_FRAMESIZE as i32 / 2 {
                fcb.n += 1;
            }
            n -= 1;
            val >>= sh;
        }
    } else {
        let num2 = (val & 0x1FF) >> 1;
        let (delta, idx) = if num2 < 79 {
            (1, num2 + 1)
        } else if num2 < 2 * 78 {
            (3, num2 + 1 - 77)
        } else if num2 < 3 * 77 {
            (5, num2 + 1 - 2 * 76)
        } else {
            (7, num2 + 1 - 3 * 75)
        };
        let v = if val & 0x200 != 0 { -1.0 } else { 1.0 };
        let n = fcb.n as usize;
        fcb.no_repeat_mask |= 3 << fcb.n;
        fcb.x[n] = idx - delta;
        fcb.y[n] = v;
        fcb.x[n + 1] = idx;
        fcb.y[n + 1] = if val & 1 != 0 { -v } else { v };
        fcb.n += 2;
    }
}

// ---------------------------------------------------------------------------
// pseudo random generator (comfort noise)
// ---------------------------------------------------------------------------

const DIV_TBL: [[u32; 2]; 9] = [
    [8332, 3 * 715827883],
    [4545, 0 * 390451573],
    [3124, 11 * 268435456],
    [2380, 15 * 204522253],
    [1922, 23 * 165191050],
    [1612, 23 * 138547333],
    [1388, 27 * 119304648],
    [1219, 16 * 104755300],
    [1086, 39 * 93368855],
];

fn p_rng(frame_cntr: i32, block_num: i32, block_size: usize) -> usize {
    let mut x: u32 = (mul16(block_num, 1877) + frame_cntr) as u32;
    if x >= 0xFFFF {
        x -= 0xFFFF;
    }
    let y = x.wrapping_sub(9i32.wrapping_mul(mulh(477218589, x as i32)) as u32) as usize;
    let z = (x.wrapping_mul(DIV_TBL[y][0]).wrapping_add(umulh(x, DIV_TBL[y][1]))) as u16;
    z as usize % (1000 - block_size)
}

// ---------------------------------------------------------------------------
// frame synthesis
// ---------------------------------------------------------------------------

fn synth_block_hardcoded(
    s: &mut WmaVoiceCtx,
    gb: &mut GetBitContext,
    block_idx: usize,
    size: usize,
    fd: &FrameTypeDesc,
    excitation: &mut [f32],
    start: usize,
) {
    let (r_idx, gain) = if fd.fcb_type == FCB_TYPE_SILENCE {
        (p_rng(s.frame_cntr, block_idx as i32, size), s.silence_gain)
    } else {
        let r_idx = gb.get_bits(8) as usize;
        let gain = T::WMAVOICE_GAIN_UNIVERSAL[gb.get_bits(6) as usize];
        (r_idx, gain)
    };

    s.gain_pred_err = [0.0; 6];

    for n in 0..size {
        excitation[start + n] = T::WMAVOICE_STD_CODEBOOK[r_idx + n] * gain;
    }
}

fn synth_block_fcb_acb(
    s: &mut WmaVoiceCtx,
    gb: &mut GetBitContext,
    block_idx: usize,
    size: usize,
    block_pitch_sh2: i32,
    fd: &FrameTypeDesc,
    excitation: &mut [f32],
    start: usize,
) {
    const GAIN_COEFF: [f32; 6] = [0.8169, -0.06545, 0.1726, 0.0185, -0.0359, 0.0458];
    let mut pulses = [0f32; MAX_FRAMESIZE / 2];
    let mut fcb = AmrFixed::default();

    fcb.pitch_lag = block_pitch_sh2 >> 2;
    fcb.pitch_fac = 1.0;
    fcb.no_repeat_mask = 0;
    fcb.n = 0;

    if fd.fcb_type == FCB_TYPE_AW_PULSES {
        aw_pulse_set1(s, gb, block_idx, &mut fcb);
        if aw_pulse_set2(s, gb, block_idx, &mut fcb) != 0 {
            let r_idx = p_rng(s.frame_cntr, block_idx as i32, size);
            for n in 0..size {
                excitation[start + n] = T::WMAVOICE_STD_CODEBOOK[r_idx + n] * s.silence_gain;
            }
            gb.skip_bits(7 + 1);
            return;
        }
    } else {
        let offset_nbits = 5 - fd.log_n_blocks as i32;
        fcb.no_repeat_mask = -1;
        for n in 0..5 {
            let sign = if gb.get_bits1() != 0 { 1.0 } else { -1.0 };
            let pos1 = gb.get_bits(offset_nbits) as i32;
            let k = fcb.n as usize;
            fcb.x[k] = n + 5 * pos1;
            fcb.y[k] = sign;
            fcb.n += 1;
            if n < fd.dbl_pulses as i32 {
                let pos2 = gb.get_bits(offset_nbits) as i32;
                let k = fcb.n as usize;
                fcb.x[k] = n + 5 * pos2;
                fcb.y[k] = if pos1 < pos2 { -sign } else { sign };
                fcb.n += 1;
            }
        }
    }
    ff_set_fixed_vector(&mut pulses, &fcb, 1.0, size);

    let idx = gb.get_bits(7) as usize;
    // C: expf(float_expr - 5.2409161640 + float): the sum is evaluated in
    // double and rounded to float before expf.
    let dot = crate::celp_math::ff_scalarproduct_float_c(&s.gain_pred_err, &GAIN_COEFF);
    let fcb_gain_arg =
        (f64::from(dot) - 5.2409161640 + f64::from(T::WMAVOICE_GAIN_CODEBOOK_FCB[idx])) as f32;
    let fcb_gain = fcb_gain_arg.exp();
    let acb_gain = T::WMAVOICE_GAIN_CODEBOOK_ACB[idx];
    let pred_err = av_clipf(
        T::WMAVOICE_GAIN_CODEBOOK_FCB[idx],
        -2.9957322736,
        1.6094379124,
    );

    let gain_weight = (8 >> fd.log_n_blocks) as usize;
    let keep = 6 - gain_weight;
    s.gain_pred_err.copy_within(0..keep, gain_weight);
    for v in s.gain_pred_err[..gain_weight].iter_mut() {
        *v = pred_err;
    }

    if fd.acb_type == ACB_TYPE_ASYMMETRIC {
        let mut n = 0usize;
        while n < size {
            let abs_idx = (block_idx * size + n) as i32;
            let pitch_sh16 = (s.last_pitch_val << 16) + s.pitch_diff_sh16 * abs_idx;
            let pitch = (pitch_sh16 + 0x6FFF) >> 16;
            let idx_sh16 = ((pitch << 16) - pitch_sh16) * 8 + 0x58000;
            let idx = idx_sh16 >> 16;
            let len = if s.pitch_diff_sh16 != 0 {
                let next_idx_sh16 = if s.pitch_diff_sh16 > 0 {
                    idx_sh16 & !0xFFFF
                } else {
                    (idx_sh16 + 0x10000) & !0xFFFF
                };
                ((idx_sh16 - next_idx_sh16) / s.pitch_diff_sh16 / 8)
                    .clamp(1, (size - n) as i32) as usize
            } else {
                size - n
            };

            ff_acelp_interpolatef(
                excitation,
                start + n,
                (start + n) as isize - pitch as isize,
                &T::WMAVOICE_IPOL1_COEFFS,
                17,
                idx as usize,
                9,
                len,
            );
            n += len;
        }
    } else {
        let block_pitch = (block_pitch_sh2 >> 2) as usize;
        let idx = (block_pitch_sh2 & 3) as usize;
        if idx != 0 {
            ff_acelp_interpolatef(
                excitation,
                start,
                start as isize - block_pitch as isize,
                &T::WMAVOICE_IPOL2_COEFFS,
                4,
                idx,
                8,
                size,
            );
        } else {
            // av_memcpy_backptr over 4-byte elements == forward element copy.
            for i in 0..size {
                excitation[start + i] = excitation[start + i - block_pitch];
            }
        }
    }

    let acb: Vec<f32> = excitation[start..start + size].to_vec();
    ff_weighted_vector_sumf(&mut excitation[start..], &acb, &pulses, acb_gain, fcb_gain, size);
}

fn synth_block(
    s: &mut WmaVoiceCtx,
    gb: &mut GetBitContext,
    block_idx: usize,
    size: usize,
    block_pitch_sh2: i32,
    lsps: &[f64],
    prev_lsps: &[f64],
    fd: &FrameTypeDesc,
    excitation: &mut [f32],
    exc_start: usize,
    synth: &mut [f32],
    synth_start: usize,
) {
    let mut i_lsps = [0f64; MAX_LSPS];
    let mut lpcs = [0f32; MAX_LSPS];

    if fd.acb_type == ACB_TYPE_NONE {
        synth_block_hardcoded(s, gb, block_idx, size, fd, excitation, exc_start);
    } else {
        synth_block_fcb_acb(s, gb, block_idx, size, block_pitch_sh2, fd, excitation, exc_start);
    }

    // convert interpolated LSPs to LPCs
    let fac = (block_idx as f64 + 0.5) / f64::from(fd.n_blocks);
    for n in 0..s.lsps {
        // LSF -> LSP
        i_lsps[n] = (prev_lsps[n] + fac * (lsps[n] - prev_lsps[n])).cos();
    }
    ff_acelp_lspd2lpc(&i_lsps[..s.lsps], &mut lpcs, s.lsps >> 1);
    {
        use std::io::Write;
    }

    ff_celp_lp_synthesis_filterf(
        synth,
        synth_start,
        &lpcs,
        &excitation[exc_start..exc_start + size],
        size,
        s.lsps,
    );
}

fn synth_frame(
    s: &mut WmaVoiceCtx,
    gb: &mut GetBitContext,
    frame_idx: usize,
    samples: &mut [f32],
    lsps: &[f64],
    prev_lsps: &[f64],
    excitation: &mut [f32],
    synth: &mut [f32],
) -> Result<(), i32> {
    let mut pitch = [0i32; MAX_BLOCKS];
    pitch[0] = i32::MAX;
    let mut cur_pitch_val = 0i32;
    let mut last_block_pitch = 0i32;

    // Parse frame type ("frame header"), see frame_descs
    let sym = get_vlc2(frame_type_vlc(), gb, 3);
    let bd_idx = if sym < 0 {
        -1
    } else {
        s.vbm_tree[sym as usize] as i32
    };

    if bd_idx < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let fd = FRAME_DESCS[bd_idx as usize];
    let block_nsamples = MAX_FRAMESIZE / fd.n_blocks as usize;

    // Pitch calculation for ACB_TYPE_ASYMMETRIC ("pitch-per-frame")
    if fd.acb_type == ACB_TYPE_ASYMMETRIC {
        let n_blocks_x2 = (fd.n_blocks << 1) as i32;
        let log_n_blocks_x2 = fd.log_n_blocks + 1;
        cur_pitch_val = s.min_pitch_val + gb.get_bits(s.pitch_nbits) as i32;
        cur_pitch_val = cur_pitch_val.min(s.max_pitch_val - 1);
        if s.last_acb_type == ACB_TYPE_NONE
            || 20 * (cur_pitch_val - s.last_pitch_val).abs()
                > (cur_pitch_val + s.last_pitch_val)
        {
            s.last_pitch_val = cur_pitch_val;
        }

        for n in 0..fd.n_blocks as usize {
            let fac = (n * 2 + 1) as i32;
            pitch[n] = (mul16(fac, cur_pitch_val)
                + mul16(n_blocks_x2 - fac, s.last_pitch_val)
                + fd.n_blocks as i32)
                >> log_n_blocks_x2;
        }

        s.pitch_diff_sh16 =
            (cur_pitch_val - s.last_pitch_val) * (1 << 16) / MAX_FRAMESIZE as i32;
    }

    // Global gain (if silence) and pitch-adaptive window coordinates
    match fd.fcb_type {
        FCB_TYPE_SILENCE => {
            s.silence_gain = T::WMAVOICE_GAIN_SILENCE[gb.get_bits(8) as usize];
        }
        FCB_TYPE_AW_PULSES => {
            aw_parse_coords(s, gb, &pitch);
        }
        _ => {}
    }

    let synth_start = s.lsps + frame_idx * MAX_FRAMESIZE;
    let exc_start = s.history_nsamples + frame_idx * MAX_FRAMESIZE;

    for n in 0..fd.n_blocks as usize {
        // Pitch calculation for ACB_TYPE_HAMMING ("pitch-per-block")
        let bl_pitch_sh2 = match fd.acb_type {
            ACB_TYPE_HAMMING => {
                let t1 = (s.block_conv_table[1] as i32 - s.block_conv_table[0] as i32) << 2;
                let t2 = (s.block_conv_table[2] as i32 - s.block_conv_table[1] as i32) << 1;
                let t3 = s.block_conv_table[3] as i32 - s.block_conv_table[2] as i32 + 1;
                let mut block_pitch = if n == 0 {
                    gb.get_bits(s.block_pitch_nbits) as i32
                } else {
                    last_block_pitch - s.block_delta_pitch_hrange
                        + gb.get_bits(s.block_delta_pitch_nbits) as i32
                };
                last_block_pitch = block_pitch.clamp(
                    s.block_delta_pitch_hrange,
                    s.block_pitch_range - s.block_delta_pitch_hrange,
                );
                if block_pitch < t1 {
                    ((s.block_conv_table[0] as i32) << 2) + block_pitch
                } else {
                    block_pitch -= t1;
                    if block_pitch < t2 {
                        ((s.block_conv_table[1] as i32) << 2) + (block_pitch << 1)
                    } else {
                        block_pitch -= t2;
                        if block_pitch < t3 {
                            (s.block_conv_table[2] as i32 + block_pitch) << 2
                        } else {
                            (s.block_conv_table[3] as i32) << 2
                        }
                    }
                }
            }
            ACB_TYPE_ASYMMETRIC => pitch[n] << 2,
            _ => 0,
        };

        // Hamming branch also updates pitch[n] from bl_pitch_sh2.
        if fd.acb_type == ACB_TYPE_HAMMING {
            pitch[n] = bl_pitch_sh2 >> 2;
        }

        synth_block(
            s,
            gb,
            n,
            block_nsamples,
            bl_pitch_sh2,
            lsps,
            prev_lsps,
            &fd,
            excitation,
            exc_start + n * block_nsamples,
            synth,
            synth_start + n * block_nsamples,
        );
    }

    // Averaging projection filter, if applicable. Else, copy synthesis.
    let frame_samples = &mut samples[frame_idx * MAX_FRAMESIZE..frame_idx * MAX_FRAMESIZE + MAX_FRAMESIZE];
    if s.do_apf {
        let mut i_lsps = [0f64; MAX_LSPS];
        let mut lpcs = [0f32; MAX_LSPS];

        if fd.fcb_type >= FCB_TYPE_AW_PULSES && pitch[0] == i32::MAX {
            return Err(AVERROR_INVALIDDATA);
        }

        for n in 0..s.lsps {
            i_lsps[n] = (0.5 * (prev_lsps[n] + lsps[n])).cos();
        }
        ff_acelp_lspd2lpc(&i_lsps[..s.lsps], &mut lpcs, s.lsps >> 1);
        postfilter(
            s,
            synth,
            synth_start,
            &mut frame_samples[..80],
            80,
            &lpcs,
            s.history_nsamples + MAX_FRAMESIZE * frame_idx,
            fd.fcb_type,
            pitch[0],
        );

        for n in 0..s.lsps {
            i_lsps[n] = lsps[n].cos();
        }
        ff_acelp_lspd2lpc(&i_lsps[..s.lsps], &mut lpcs, s.lsps >> 1);
        postfilter(
            s,
            synth,
            synth_start + 80,
            &mut frame_samples[80..],
            80,
            &lpcs,
            s.history_nsamples + MAX_FRAMESIZE * frame_idx + 80,
            fd.fcb_type,
            pitch[0],
        );
    } else {
        frame_samples.copy_from_slice(&synth[synth_start..synth_start + MAX_FRAMESIZE]);
    }

    // Cache values for next frame
    s.frame_cntr += 1;
    if s.frame_cntr >= 0xFFFF {
        s.frame_cntr -= 0xFFFF;
    }
    s.last_acb_type = fd.acb_type;
    match fd.acb_type {
        ACB_TYPE_NONE => s.last_pitch_val = 0,
        ACB_TYPE_ASYMMETRIC => s.last_pitch_val = cur_pitch_val,
        _ => s.last_pitch_val = pitch[fd.n_blocks as usize - 1],
    }

    Ok(())
}

fn stabilize_lsps(lsps: &mut [f64], num: usize) {
    lsps[0] = lsps[0].max(0.0015 * std::f64::consts::PI);
    for n in 1..num {
        lsps[n] = lsps[n].max(lsps[n - 1] + 0.0125 * std::f64::consts::PI);
    }
    lsps[num - 1] = lsps[num - 1].min(0.9985 * std::f64::consts::PI);

    for n in 1..num {
        if lsps[n] < lsps[n - 1] {
            for m in 1..num {
                let tmp = lsps[m];
                let mut l = m as isize - 1;
                while l >= 0 {
                    if lsps[l as usize] <= tmp {
                        break;
                    }
                    lsps[l as usize + 1] = lsps[l as usize];
                    l -= 1;
                }
                lsps[(l + 1) as usize] = tmp;
            }
            break;
        }
    }
}

impl WmaVoiceCtx {
    fn synth_superframe(
        &mut self,
        gb: &mut GetBitContext,
    ) -> Result<(Option<AVFrame>, i32), i32> {
        if self.sframe_cache_size > 0 {
            // `sframe_cache_size` is a bit count (init_get_bits, not
            // init_get_bits8); our reader is byte-granular, so the cache is
            // handed over rounded up to whole bytes.
            let nbytes = (self.sframe_cache_size as usize + 7) / 8;
            let cache = self.sframe_cache[..nbytes].to_vec();
            self.sframe_cache_size = 0;
            let mut cache_gb = GetBitContext::init_get_bits(&cache);
            return self.synth_superframe_inner(&mut cache_gb);
        }
        self.synth_superframe_inner(gb)
    }

    fn synth_superframe_inner(
        &mut self,
        gb: &mut GetBitContext,
    ) -> Result<(Option<AVFrame>, i32), i32> {
        let mut n_samples = MAX_SFRAMESIZE;
        let mut lsps = [[0f64; MAX_LSPS]; MAX_FRAMES];
        let mean_lsf: &[f64] = if self.lsps == 16 {
            &T::WMAVOICE_MEAN_LSF16[self.lsp_def_mode as usize * 16..]
        } else {
            &T::WMAVOICE_MEAN_LSF10[self.lsp_def_mode as usize * 10..]
        };
        let mut excitation = [0f32; MAX_SIGNAL_HISTORY + MAX_SFRAMESIZE + 12];
        let mut synth = [0f32; MAX_LSPS + MAX_SFRAMESIZE];

        synth[..self.lsps].copy_from_slice(&self.synth_history[..self.lsps]);
        excitation[..self.history_nsamples]
            .copy_from_slice(&self.excitation_history[..self.history_nsamples]);

        // speech/music bit
        if gb.get_bits1() == 0 {
            return Err(AVERROR_PATCHWELCOME);
        }

        // (optional) nr. of samples in superframe
        if gb.get_bits1() != 0 {
            n_samples = gb.get_bits(12) as usize;
            if n_samples > MAX_SFRAMESIZE {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // Parse LSPs, if global for the superframe
        if self.has_residual_lsps {
            let mut prev_lsps = [0f64; MAX_LSPS];
            let mut a1 = [0f64; MAX_LSPS * 2];
            let mut a2 = [0f64; MAX_LSPS * 2];

            for n in 0..self.lsps {
                prev_lsps[n] = self.prev_lsps[n] - mean_lsf[n];
            }

            if self.lsps == 10 {
                dequant_lsp10r(gb, &mut lsps[2], &prev_lsps, &mut a1, &mut a2, self.lsp_q_mode);
            } else {
                dequant_lsp16r(gb, &mut lsps[2], &prev_lsps, &mut a1, &mut a2, self.lsp_q_mode);
            }

            for n in 0..self.lsps {
                lsps[0][n] = mean_lsf[n] + (a1[n] - a2[n * 2]);
                lsps[1][n] = mean_lsf[n] + (a1[self.lsps + n] - a2[n * 2 + 1]);
                lsps[2][n] += mean_lsf[n];
            }
            for n in 0..3 {
                stabilize_lsps(&mut lsps[n], self.lsps);
            }
        }

        let mut samples = [0f32; MAX_SFRAMESIZE];

        for n in 0..3 {
            if !self.has_residual_lsps {
                if self.lsps == 10 {
                    dequant_lsp10i(gb, &mut lsps[n]);
                } else {
                    dequant_lsp16i(gb, &mut lsps[n]);
                }
                for m in 0..self.lsps {
                    lsps[n][m] += mean_lsf[m];
                }
                stabilize_lsps(&mut lsps[n], self.lsps);
            }

            let prev: [f64; MAX_LSPS] = if n == 0 { self.prev_lsps } else { lsps[n - 1] };
            synth_frame(
                self,
                gb,
                n,
                &mut samples,
                &lsps[n],
                &prev,
                &mut excitation,
                &mut synth,
            )?;
        }

        // Statistics?
        if gb.get_bits1() != 0 {
            let res = gb.get_bits(4) as i32;
            gb.skip_bits(10 * (res + 1));
        }

        let bits_used = gb.get_bits_count();
        if gb.bits_left() < 0 {
            self.flush();
            return Err(AVERROR_INVALIDDATA);
        }

        // Update history
        self.prev_lsps[..self.lsps].copy_from_slice(&lsps[2][..self.lsps]);
        self.synth_history[..self.lsps].copy_from_slice(&synth[MAX_SFRAMESIZE..MAX_SFRAMESIZE + self.lsps]);
        self.excitation_history[..self.history_nsamples]
            .copy_from_slice(&excitation[MAX_SFRAMESIZE..MAX_SFRAMESIZE + self.history_nsamples]);
        if self.do_apf {
            self.zero_exc_pf.copy_within(MAX_SFRAMESIZE..MAX_SFRAMESIZE + self.history_nsamples, 0);
        }

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_FLT;
        frame.nb_samples = n_samples as i32;
        frame.sample_rate = self.sample_rate;
        frame.channels = 1;
        let bytes: Vec<u8> = samples[..n_samples].iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;

        Ok((Some(frame), bits_used))
    }
}

// ---------------------------------------------------------------------------
// packet decoding
// ---------------------------------------------------------------------------

fn parse_packet_header(s: &mut WmaVoiceCtx, gb: &mut GetBitContext) -> Result<i32, i32> {
    gb.skip_bits(4); // packet sequence number
    s.has_residual_lsps = gb.get_bits1() != 0;
    let mut n_superframes: u32 = 0;
    loop {
        if gb.bits_left() < 6 + s.spillover_bitsize {
            return Err(AVERROR_INVALIDDATA);
        }
        let res = gb.get_bits(6);
        n_superframes += res;
        if res != 0x3F {
            break;
        }
    }
    s.spillover_nbits = gb.get_bits(s.spillover_bitsize) as i32;
    if gb.bits_left() >= 0 {
        Ok(n_superframes as i32)
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

fn copy_bits(
    pb: &mut PutBitContext,
    data: &[u8],
    size: usize,
    gb: &mut GetBitContext,
    nbits: i32,
) {
    let rmn_bytes = gb.bits_left();
    let mut rmn_bits = rmn_bytes;
    if rmn_bits < nbits {
        return;
    }
    if nbits > pb.put_bits_left(SFRAME_CACHE_MAXSIZE) {
        return;
    }
    let mut rmn_bytes = rmn_bytes >> 3;
    rmn_bits &= 7;
    let rmn_bits2 = rmn_bits.min(nbits);
    if rmn_bits2 > 0 {
        let v = gb.get_bits(rmn_bits2);
        pb.put_bits(rmn_bits2, u64::from(v));
    }
    let n = (nbits - rmn_bits2).min(rmn_bytes << 3);
    if n > 0 {
        let src = &data[size - rmn_bytes as usize..];
        rustmpeg_bitstream::writer::ff_copy_bits(pb, src, n);
    }
}


fn decode_vbmtree(gb: &mut GetBitContext, vbm_tree: &mut [i8; 25]) -> Result<(), i32> {
    let mut cntr = [0i32; 8];
    vbm_tree.fill(-1);
    for n in 0..17 {
        let res = gb.get_bits(3) as usize;
        if cntr[res] > 3 {
            return Err(-1);
        }
        vbm_tree[res * 3 + cntr[res] as usize] = n as i8;
        cntr[res] += 1;
    }
    Ok(())
}

impl WmaVoiceCtx {
    fn decode_one(&mut self, data: &[u8]) -> Result<usize, i32> {
        let ba = self.block_align.max(1) as usize;
        let mut size = data.len();
        while size > ba {
            size -= ba;
        }
        let dummy = [0u8; 1];
        let buf: &[u8] = if size > 0 { &data[..size] } else { &dummy };
        let mut gb = GetBitContext::init_get_bits(buf);

        if size % ba == 0 {
            // new packet header
            if size == 0 {
                self.spillover_nbits = 0;
                self.nb_superframes = 0;
            } else {
                self.nb_superframes = parse_packet_header(self, &mut gb)?;
            }

            if self.sframe_cache_size > 0 {
                let mut cnt = gb.get_bits_count();
                if cnt + self.spillover_nbits > data.len() as i32 * 8 {
                    self.spillover_nbits = data.len() as i32 * 8 - cnt;
                }
                let pb = self.pb.as_mut().ok_or(AVERROR_INVALIDDATA)?;
                copy_bits(pb, buf, size, &mut gb, self.spillover_nbits);
                let cache_bits = pb.put_bits_count();
                pb.flush_put_bits();
                let out = pb.output().to_vec();
                self.sframe_cache[..out.len()].copy_from_slice(&out);
                self.sframe_cache_size = cache_bits;

                match self.synth_superframe(&mut gb) {
                    Ok((Some(frame), _bits)) => {
                        cnt += self.spillover_nbits;
                        self.skip_bits_next = cnt & 7;
                        self.queue.push_back(frame);
                        return Ok((cnt >> 3) as usize);
                    }
                    _ => {
                        let n = self.spillover_nbits - cnt + gb.get_bits_count();
                        gb.skip_bits_long_clamped(n);
                    }
                }
            } else if self.spillover_nbits != 0 {
                gb.skip_bits_long_clamped(self.spillover_nbits); // resync
            }
        } else if self.skip_bits_next != 0 {
            gb.skip_bits(self.skip_bits_next);
        }

        // Try parsing superframes in current packet
        self.sframe_cache_size = 0;
        self.skip_bits_next = 0;
        let pos = gb.bits_left();
        let ns = self.nb_superframes;
        self.nb_superframes = ns.wrapping_sub(1);
        if ns == 0 {
            Ok(size)
        } else if self.nb_superframes > 0 {
            let (frame, _bits) = self.synth_superframe(&mut gb)?;
            if let Some(frame) = frame {
                let cnt = gb.get_bits_count();
                self.skip_bits_next = cnt & 7;
                self.queue.push_back(frame);
                Ok((cnt >> 3) as usize)
            } else {
                Ok(size)
            }
        } else {
            if pos > 0 {
                let mut pb = PutBitContext::with_capacity(SFRAME_CACHE_MAXSIZE);
                copy_bits(&mut pb, buf, size, &mut gb, pos);
                let out = pb.output().to_vec();
                self.sframe_cache[..out.len()].copy_from_slice(&out);
                // NOTE: upstream does not flush here, so the trailing partial
                // byte is not in the cache; only whole bytes are copied.
                self.sframe_cache_size = pb.put_bits_count();
                self.pb = Some(pb);
            }
            Ok(size)
        }
    }
}

/// WMA Voice decoder.
pub struct WmaVoiceDecoder {
    ctx: WmaVoiceCtx,
    block_align: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    drain_done: bool,
    opened: bool,
}

impl Default for WmaVoiceDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl WmaVoiceDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: WmaVoiceCtx::new(),
            block_align: 0,
            queue: VecDeque::new(),
            flushed: false,
            drain_done: false,
            opened: false,
        }
    }
}

impl Decoder for WmaVoiceDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() != 46 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.block_align <= 0 || par.block_align > (1 << 22) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.block_align = par.block_align;
        let ctx = &mut self.ctx;
        ctx.block_align = par.block_align;
        ctx.sample_rate = par.sample_rate;

        let flags = u32::from_le_bytes([ed[18], ed[19], ed[20], ed[21]]) as i32;
        ctx.spillover_bitsize = 3 + av_ceil_log2(par.block_align);
        ctx.do_apf = flags & 1 != 0;
        if ctx.do_apf {
            let mut cos = [0f32; 511];
            ff_sine_window_init(&mut cos[..256], 256);
            let mut sin = [0f32; 511];
            sin[255..511].copy_from_slice(&cos[..256]);
            for n in 0..255 {
                sin[n] = -sin[510 - n];
                cos[510 - n] = cos[n];
            }
            ctx.cos = cos;
            ctx.sin = sin;
        }
        ctx.denoise_strength = ((flags >> 2) & 0xF) as usize;
        if ctx.denoise_strength >= 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.denoise_tilt_corr = flags & 0x40 != 0;
        ctx.dc_level = (flags >> 7) & 0xF;
        ctx.lsp_q_mode = flags & 0x2000 != 0;
        ctx.lsp_def_mode = flags & 0x4000 != 0;
        ctx.lsps = if flags & 0x1000 != 0 { 16 } else { 10 };
        for n in 0..ctx.lsps {
            ctx.prev_lsps[n] =
                std::f64::consts::PI * (n as f64 + 1.0) / (ctx.lsps as f64 + 1.0);
        }

        let mut gb = GetBitContext::init_get_bits(&ed[22..]);
        decode_vbmtree(&mut gb, &mut ctx.vbm_tree)?;

        let sr = par.sample_rate;
        if sr >= i32::MAX / (256 * 37) {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.min_pitch_val = ((sr << 8) / 400 + 50) >> 8;
        ctx.max_pitch_val = ((sr << 8) * 37 / 2000 + 50) >> 8;
        let pitch_range = ctx.max_pitch_val - ctx.min_pitch_val;
        if pitch_range <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.pitch_nbits = av_ceil_log2(pitch_range);
        ctx.last_pitch_val = 40;
        ctx.last_acb_type = ACB_TYPE_NONE;
        ctx.history_nsamples = (ctx.max_pitch_val + 8) as usize;

        if ctx.min_pitch_val < 1 || ctx.history_nsamples > MAX_SIGNAL_HISTORY {
            return Err(-38); // AVERROR(ENOSYS)
        }

        ctx.block_conv_table[0] = ctx.min_pitch_val as u16;
        ctx.block_conv_table[1] = ((pitch_range * 25) >> 6) as u16;
        ctx.block_conv_table[2] = ((pitch_range * 44) >> 6) as u16;
        ctx.block_conv_table[3] = (ctx.max_pitch_val - 1) as u16;
        ctx.block_delta_pitch_hrange = (pitch_range >> 3) & !0xF;
        if ctx.block_delta_pitch_hrange <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.block_delta_pitch_nbits = 1 + av_ceil_log2(ctx.block_delta_pitch_hrange);
        ctx.block_pitch_range = ctx.block_conv_table[2] as i32
            + ctx.block_conv_table[3] as i32
            + 1
            + 2 * (ctx.block_conv_table[1] as i32 - 2 * ctx.min_pitch_val);
        ctx.block_pitch_nbits = av_ceil_log2(ctx.block_pitch_range);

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
                let mut pos = 0;
                while pos < data.len() {
                    let consumed = self.ctx.decode_one(&data[pos..])?;
                    if consumed == 0 {
                        break;
                    }
                    pos += consumed;
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        loop {
            if let Some(f) = self.ctx.queue.pop_front() {
                return Ok(f);
            }
            if !self.flushed {
                return Err(AVERROR_EAGAIN);
            }
            if self.drain_done {
                return Err(AVERROR_EOF);
            }
            // The C decoder drains the final cached superframe when the API
            // feeds it an empty packet after EOF (one call per receive).
            self.drain_done = true;
            let _ = self.ctx.decode_one(&[]);
        }
    }

    fn flush(&mut self) {
        self.ctx.queue.clear();
        self.flushed = false;
        self.drain_done = false;
        self.ctx.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WMAVOICE
    }

    fn name(&self) -> &'static str {
        "wmavoice"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Extradata of the FATE sample `wmavoice/streaming_CBR-11K.wma`.
    const EXTRADATA: [u8; 46] = [
        0x10, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xcf, 0x88, 0x1a, 0x00, 0x05, 0xc9, 0x2d, 0x49, 0x90, 0x19, 0x40, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];

    fn params() -> AVCodecParameters {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WMAVOICE);
        par.extradata = EXTRADATA.to_vec();
        par.sample_rate = 8000;
        par.block_align = 300;
        par.ch_layout.nb_channels = 1;
        par
    }

    #[test]
    fn rejects_bad_extradata() {
        let mut d = WmaVoiceDecoder::new();
        let mut par = params();
        par.extradata.truncate(45);
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
        let mut par = params();
        par.extradata[18] = 0xff; // do_apf + huge denoise strength
        par.extradata[19] = 0xff;
        par.extradata[20] = 0xff;
        par.extradata[21] = 0xff;
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn rejects_bad_block_align() {
        let mut d = WmaVoiceDecoder::new();
        let mut par = params();
        par.block_align = 0;
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn opens_and_handles_garbage_packets_without_panic() {
        let mut d = WmaVoiceDecoder::new();
        d.open(&params()).unwrap();
        let mut seed = 0x1234_5678u32;
        for k in 0..30 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (seed as usize % 600) + 1;
            let bytes: Vec<u8> = (0..n)
                .map(|i| (seed >> (i % 24)) as u8 ^ (i as u8).wrapping_mul(37))
                .collect();
            let pkt = AVPacket::new(&bytes);
            let _ = d.send_packet(Some(&pkt));
            while d.receive_frame().is_ok() {}
            if k % 7 == 0 {
                // truncated prefixes too
                let pkt = AVPacket::new(&bytes[..bytes.len() / 2]);
                let _ = d.send_packet(Some(&pkt));
                while d.receive_frame().is_ok() {}
            }
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}
