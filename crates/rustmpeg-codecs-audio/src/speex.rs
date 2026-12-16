//! Speex decoder - literal port of `libavcodec/speexdec.c`
//! (FFmpeg release/9.1).
//!
//! The decoder covers all three Speex modes (narrowband, wideband,
//! ultra-wideband), the full narrowband submode set (vocoder, LBR, MED,
//! high bit-rate and the ultra-low-bit-rate mode), the wideband/ultra-wideband
//! folding paths, LSP dequantization, LSP interpolation and conversion to LPC,
//! excitation decoding, the enhancer comb filter, the QMF synthesis bank, the
//! high-pass filter and the in-band stereo handler.
//!
//! Output is `AV_SAMPLE_FMT_FLT` (packed, interleaved for stereo), exactly like
//! the C decoder (`avctx->sample_fmt = AV_SAMPLE_FMT_FLT`). All arithmetic is
//! `f32` in the same order as C; the only double-precision operations are the
//! ones C performs in double too (`exp()` in the stereo handler, `exp()` in
//! the lost-frame LSP damping and `M_SQRT2` scaling in the high band).
//!
//! Header parsing accepts the Speex identification header from extradata
//! (the Ogg demuxer stores the whole ident packet there) or falls back to
//! `AVCodecParameters` sample rate/channels like C. The `SPXN` (Speex in
//! MP4/other) codec tag path with its fixed packet-size table is included.

use crate::speex_tables as T;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SPEEX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AV_SAMPLE_FMT_FLT,
};
use std::collections::VecDeque;

const SPEEX_NB_MODES: usize = 3;
const SPEEX_INBAND_STEREO: u32 = 9;

const QMF_ORDER: usize = 64;
const NB_ORDER: usize = 10;
const NB_FRAME_SIZE: usize = 160;
const NB_SUBMODES: usize = 9;
const SB_SUBMODE_BITS: i32 = 3;

const NB_SUBFRAME_SIZE: usize = 40;
const NB_NB_SUBFRAMES: usize = 4;
const NB_PITCH_START: i32 = 17;
const NB_PITCH_END: i32 = 144;

const NB_DEC_BUFFER: usize = NB_FRAME_SIZE + 2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 12;
/// `st->exc = st->exc_buf + 2 * NB_PITCH_END + NB_SUBFRAME_SIZE + 6`.
const EXC_BASE: usize = 2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 6;

// ---------------------------------------------------------------------------
// Sub-mode description tables (speexdec.c + speexdata.h)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum LspUnquant {
    Lbr,
    Nb,
    High,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LtpUnquant {
    ForcedPitch,
    Pitch3Tap,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InnovationUnquant {
    Noise,
    SplitShapeSign,
}

#[derive(Clone, Copy)]
struct LtpParams {
    gain_cdbk: &'static [i8],
    gain_bits: i32,
    pitch_bits: i32,
}

static LTP_PARAMS_VLBR: LtpParams = LtpParams {
    gain_cdbk: &T::GAIN_CDBK_LBR,
    gain_bits: 5,
    pitch_bits: 0,
};
static LTP_PARAMS_LBR: LtpParams = LtpParams {
    gain_cdbk: &T::GAIN_CDBK_LBR,
    gain_bits: 5,
    pitch_bits: 7,
};
static LTP_PARAMS_MED: LtpParams = LtpParams {
    gain_cdbk: &T::GAIN_CDBK_LBR,
    gain_bits: 5,
    pitch_bits: 7,
};
static LTP_PARAMS_NB: LtpParams = LtpParams {
    gain_cdbk: &T::GAIN_CDBK_NB,
    gain_bits: 7,
    pitch_bits: 7,
};

#[derive(Clone, Copy)]
struct SplitCodebookParams {
    subvect_size: usize,
    nb_subvect: usize,
    shape_cb: &'static [i8],
    shape_bits: i32,
    have_sign: bool,
}

static SPLIT_CB_NB_ULBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 20,
    nb_subvect: 2,
    shape_cb: &T::EXC_20_32_TABLE,
    shape_bits: 5,
    have_sign: false,
};
static SPLIT_CB_NB_VLBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 10,
    nb_subvect: 4,
    shape_cb: &T::EXC_10_16_TABLE,
    shape_bits: 4,
    have_sign: false,
};
static SPLIT_CB_NB_LBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 10,
    nb_subvect: 4,
    shape_cb: &T::EXC_10_32_TABLE,
    shape_bits: 5,
    have_sign: false,
};
static SPLIT_CB_NB_MED: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 8,
    nb_subvect: 5,
    shape_cb: &T::EXC_8_128_TABLE,
    shape_bits: 7,
    have_sign: false,
};
static SPLIT_CB_NB: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 5,
    nb_subvect: 8,
    shape_cb: &T::EXC_5_64_TABLE,
    shape_bits: 6,
    have_sign: false,
};
static SPLIT_CB_SB: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 5,
    nb_subvect: 8,
    shape_cb: &T::EXC_5_256_TABLE,
    shape_bits: 8,
    have_sign: false,
};
static SPLIT_CB_HIGH: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 8,
    nb_subvect: 5,
    shape_cb: &T::HEXC_TABLE,
    shape_bits: 7,
    have_sign: true,
};
static SPLIT_CB_HIGH_LBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 10,
    nb_subvect: 4,
    shape_cb: &T::HEXC_10_32_TABLE,
    shape_bits: 5,
    have_sign: false,
};

#[derive(Clone, Copy)]
struct SpeexSubmode {
    lbr_pitch: i32,
    forced_pitch_gain: bool,
    have_subframe_gain: i32,
    double_codebook: bool,
    lsp_unquant: LspUnquant,
    ltp_unquant: Option<LtpUnquant>,
    ltp_param: Option<&'static LtpParams>,
    innovation_unquant: Option<InnovationUnquant>,
    innovation_params: Option<&'static SplitCodebookParams>,
    comb_gain: f32,
}

/// 2150 bps "vocoder-like" mode for comfort noise.
static NB_SUBMODE1: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: true,
    have_subframe_gain: 0,
    double_codebook: false,
    lsp_unquant: LspUnquant::Lbr,
    ltp_unquant: Some(LtpUnquant::ForcedPitch),
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::Noise),
    innovation_params: None,
    comb_gain: -1.0,
};

/// 5.95 kbps very low bit-rate mode.
static NB_SUBMODE2: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: false,
    have_subframe_gain: 0,
    double_codebook: false,
    lsp_unquant: LspUnquant::Lbr,
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(&LTP_PARAMS_VLBR),
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_NB_VLBR),
    comb_gain: 0.6,
};

/// 8 kbps low bit-rate mode.
static NB_SUBMODE3: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: false,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: LspUnquant::Lbr,
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(&LTP_PARAMS_LBR),
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_NB_LBR),
    comb_gain: 0.55,
};

/// 11 kbps medium bit-rate mode.
static NB_SUBMODE4: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: false,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: LspUnquant::Lbr,
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(&LTP_PARAMS_MED),
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_NB_MED),
    comb_gain: 0.45,
};

/// 15 kbps high bit-rate mode.
static NB_SUBMODE5: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: false,
    have_subframe_gain: 3,
    double_codebook: false,
    lsp_unquant: LspUnquant::Nb,
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(&LTP_PARAMS_NB),
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_NB),
    comb_gain: 0.25,
};

/// 18.2 kbps high bit-rate mode.
static NB_SUBMODE6: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: false,
    have_subframe_gain: 3,
    double_codebook: false,
    lsp_unquant: LspUnquant::Nb,
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(&LTP_PARAMS_NB),
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_SB),
    comb_gain: 0.15,
};

/// 24.6 kbps high bit-rate mode.
static NB_SUBMODE7: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: false,
    have_subframe_gain: 3,
    double_codebook: true,
    lsp_unquant: LspUnquant::Nb,
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(&LTP_PARAMS_NB),
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_NB),
    comb_gain: 0.05,
};

/// 3.95 kbps very low bit-rate mode.
static NB_SUBMODE8: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: true,
    have_subframe_gain: 0,
    double_codebook: false,
    lsp_unquant: LspUnquant::Lbr,
    ltp_unquant: Some(LtpUnquant::ForcedPitch),
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_NB_ULBR),
    comb_gain: 0.5,
};

static WB_SUBMODE1: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: false,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: LspUnquant::High,
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: None,
    innovation_params: None,
    comb_gain: -1.0,
};

static WB_SUBMODE2: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: false,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: LspUnquant::High,
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_HIGH_LBR),
    comb_gain: -1.0,
};

static WB_SUBMODE3: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: false,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: LspUnquant::High,
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_HIGH),
    comb_gain: -1.0,
};

static WB_SUBMODE4: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: false,
    have_subframe_gain: 1,
    double_codebook: true,
    lsp_unquant: LspUnquant::High,
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitShapeSign),
    innovation_params: Some(&SPLIT_CB_HIGH),
    comb_gain: -1.0,
};

struct SpeexMode {
    mode_id: i32,
    frame_size: usize,
    subframe_size: usize,
    lpc_size: usize,
    folding_gain: f32,
    submodes: [Option<&'static SpeexSubmode>; NB_SUBMODES],
    default_submode: usize,
}

static SPEEX_MODES: [SpeexMode; SPEEX_NB_MODES] = [
    SpeexMode {
        mode_id: 0,
        frame_size: NB_FRAME_SIZE,
        subframe_size: NB_SUBFRAME_SIZE,
        lpc_size: NB_ORDER,
        folding_gain: 0.0,
        submodes: [
            None,
            Some(&NB_SUBMODE1),
            Some(&NB_SUBMODE2),
            Some(&NB_SUBMODE3),
            Some(&NB_SUBMODE4),
            Some(&NB_SUBMODE5),
            Some(&NB_SUBMODE6),
            Some(&NB_SUBMODE7),
            Some(&NB_SUBMODE8),
        ],
        default_submode: 5,
    },
    SpeexMode {
        mode_id: 1,
        frame_size: NB_FRAME_SIZE,
        subframe_size: NB_SUBFRAME_SIZE,
        lpc_size: 8,
        folding_gain: 0.9,
        submodes: [
            None,
            Some(&WB_SUBMODE1),
            Some(&WB_SUBMODE2),
            Some(&WB_SUBMODE3),
            Some(&WB_SUBMODE4),
            None,
            None,
            None,
            None,
        ],
        default_submode: 3,
    },
    SpeexMode {
        mode_id: 2,
        frame_size: 320,
        subframe_size: 80,
        lpc_size: 8,
        folding_gain: 0.7,
        submodes: [
            None,
            Some(&WB_SUBMODE1),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        default_submode: 1,
    },
];

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct StereoState {
    balance: f32,
    e_ratio: f32,
    smooth_left: f32,
    smooth_right: f32,
}

impl Default for StereoState {
    fn default() -> Self {
        Self {
            balance: 0.0,
            e_ratio: 0.0,
            smooth_left: 0.0,
            smooth_right: 0.0,
        }
    }
}

struct DecoderState {
    mode_id: i32,
    first: bool,
    full_frame_size: usize,
    is_wideband: bool,
    count_lost: i32,
    frame_size: usize,
    subframe_size: usize,
    nb_subframes: usize,
    lpc_size: usize,
    last_ol_gain: f32,
    /// C `float *innov_save`: offset (in floats) into the output frame, or
    /// `None` for a NULL pointer.
    innov_save_offset: Option<usize>,
    last_pitch: i32,
    last_pitch_gain: f32,
    seed: u32,
    encode_submode: bool,
    submode_id: usize,
    lpc_enh_enabled: bool,
    voc_m1: f32,
    voc_m2: f32,
    voc_mean: f32,
    voc_offset: i32,
    dtx_enabled: bool,
    highpass_enabled: bool,
    exc_buf: [f32; NB_DEC_BUFFER],
    mem_hp: [f32; 2],
    old_qlsp: [f32; NB_ORDER],
    interp_qlpc: [f32; NB_ORDER],
    mem_sp: [f32; NB_ORDER],
    g0_mem: [f32; QMF_ORDER],
    g1_mem: [f32; QMF_ORDER],
    pi_gain: [f32; NB_NB_SUBFRAMES],
    exc_rms: [f32; NB_NB_SUBFRAMES],
}

impl Default for DecoderState {
    fn default() -> Self {
        Self {
            mode_id: 0,
            first: false,
            full_frame_size: 0,
            is_wideband: false,
            count_lost: 0,
            frame_size: 0,
            subframe_size: 0,
            nb_subframes: 0,
            lpc_size: 0,
            last_ol_gain: 0.0,
            innov_save_offset: None,
            last_pitch: 0,
            last_pitch_gain: 0.0,
            seed: 0,
            encode_submode: false,
            submode_id: 0,
            lpc_enh_enabled: false,
            voc_m1: 0.0,
            voc_m2: 0.0,
            voc_mean: 0.0,
            voc_offset: 0,
            dtx_enabled: false,
            highpass_enabled: false,
            exc_buf: [0.0; NB_DEC_BUFFER],
            mem_hp: [0.0; 2],
            old_qlsp: [0.0; NB_ORDER],
            interp_qlpc: [0.0; NB_ORDER],
            mem_sp: [0.0; NB_ORDER],
            g0_mem: [0.0; QMF_ORDER],
            g1_mem: [0.0; QMF_ORDER],
            pi_gain: [0.0; NB_NB_SUBFRAMES],
            exc_rms: [0.0; NB_NB_SUBFRAMES],
        }
    }
}

struct SpeexContext {
    version_id: i32,
    rate: i32,
    mode: i32,
    bitstream_version: i32,
    nb_channels: i32,
    bitrate: i32,
    frame_size: i32,
    vbr: i32,
    frames_per_packet: i32,
    extra_headers: i32,
    pkt_size: i32,
    stereo: StereoState,
    st: [DecoderState; SPEEX_NB_MODES],
}

impl Default for SpeexContext {
    fn default() -> Self {
        Self {
            version_id: 0,
            rate: 0,
            mode: 0,
            bitstream_version: 0,
            nb_channels: 0,
            bitrate: 0,
            frame_size: 0,
            vbr: 0,
            frames_per_packet: 0,
            extra_headers: 0,
            pkt_size: 0,
            stereo: StereoState::default(),
            st: std::array::from_fn(|_| DecoderState::default()),
        }
    }
}

// ---------------------------------------------------------------------------
// Small float/int helpers matching libavutil macros
// ---------------------------------------------------------------------------

#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    // av_clipf_c: FFMIN(FFMAX(a, amin), amax) - note the NaN result is amin.
    let v = if a > amin { a } else { amin };
    if v > amax {
        amax
    } else {
        v
    }
}

#[inline]
fn av_clip_int16(a: i32) -> i32 {
    if (a + 0x8000) & !0xFFFF != 0 {
        (a >> 31) ^ 0x7FFF
    } else {
        a
    }
}

/// `lrintf()` as compiled on the oracle platform (SSE `cvtss2si`): round to
/// nearest-even; NaN/Inf/out-of-range give `INT_MIN`.
#[inline]
fn lrintf_i32(x: f32) -> i32 {
    if !x.is_finite() {
        return i32::MIN;
    }
    let r = x.round_ties_even();
    if r >= 2147483648.0 || r < -2147483648.0 {
        i32::MIN
    } else {
        r as i32
    }
}

/// `av_clip_int16(lrintf(x * (1 << 15)))` - the libswresample FLT->S16
/// conversion used by `ffmpeg -f s16le`.
#[must_use]
pub fn flt_to_s16(x: f32) -> i16 {
    av_clip_int16(lrintf_i32(x * 32768.0)) as i16
}

// ---------------------------------------------------------------------------
// LSP dequantization
// ---------------------------------------------------------------------------

fn lsp_unquant_lbr(lsp: &mut [f32], order: usize, gb: &mut GetBitContext) {
    for i in 0..order {
        lsp[i] = 0.25 * i as f32 + 0.25;
    }

    let mut id = gb.get_bits(6) as usize;
    for i in 0..10 {
        lsp[i] += 0.003_906_25 * f32::from(T::CDBK_NB[id * 10 + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i] += 0.001_953_125 * f32::from(T::CDBK_NB_LOW1[id * 5 + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i + 5] += 0.001_953_125 * f32::from(T::CDBK_NB_HIGH1[id * 5 + i]);
    }
}

fn lsp_unquant_nb(lsp: &mut [f32], order: usize, gb: &mut GetBitContext) {
    for i in 0..order {
        lsp[i] = 0.25 * i as f32 + 0.25;
    }

    let mut id = gb.get_bits(6) as usize;
    for i in 0..10 {
        lsp[i] += 0.003_906_25 * f32::from(T::CDBK_NB[id * 10 + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i] += 0.001_953_125 * f32::from(T::CDBK_NB_LOW1[id * 5 + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i] += 0.000_976_562_5 * f32::from(T::CDBK_NB_LOW2[id * 5 + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i + 5] += 0.001_953_125 * f32::from(T::CDBK_NB_HIGH1[id * 5 + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i + 5] += 0.000_976_562_5 * f32::from(T::CDBK_NB_HIGH2[id * 5 + i]);
    }
}

fn lsp_unquant_high(lsp: &mut [f32], order: usize, gb: &mut GetBitContext) {
    for i in 0..order {
        lsp[i] = 0.3125 * i as f32 + 0.75;
    }

    let mut id = gb.get_bits(6) as usize;
    for i in 0..order {
        lsp[i] += 0.003_906_25 * f32::from(T::HIGH_LSP_CDBK[id * order + i]);
    }

    id = gb.get_bits(6) as usize;
    for i in 0..order {
        lsp[i] += 0.001_953_125 * f32::from(T::HIGH_LSP_CDBK2[id * order + i]);
    }
}

fn lsp_unquant(kind: LspUnquant, lsp: &mut [f32], order: usize, gb: &mut GetBitContext) {
    match kind {
        LspUnquant::Lbr => lsp_unquant_lbr(lsp, order, gb),
        LspUnquant::Nb => lsp_unquant_nb(lsp, order, gb),
        LspUnquant::High => lsp_unquant_high(lsp, order, gb),
    }
}

// ---------------------------------------------------------------------------
// Excitation codebooks
// ---------------------------------------------------------------------------

#[inline]
fn speex_rand(std: f32, seed: &mut u32) -> f32 {
    const JFLONE: u32 = 0x3f80_0000;
    const JFLMSK: u32 = 0x007f_ffff;
    *seed = 1_664_525u32.wrapping_mul(*seed).wrapping_add(1_013_904_223);
    let ran = JFLONE | (JFLMSK & *seed);
    let mut fran = f32::from_bits(ran);
    fran -= 1.5;
    fran * std
}

fn noise_codebook_unquant(exc: &mut [f32], nsf: usize, seed: &mut u32) {
    for e in exc.iter_mut().take(nsf) {
        *e = speex_rand(1.0, seed);
    }
}

fn split_cb_shape_sign_unquant(
    exc: &mut [f32],
    params: &SplitCodebookParams,
    nsf: usize,
    gb: &mut GetBitContext,
    _seed: &mut u32,
) {
    let subvect_size = params.subvect_size;
    let nb_subvect = params.nb_subvect;
    let shape_cb = params.shape_cb;
    let have_sign = params.have_sign;
    let shape_bits = params.shape_bits;
    let mut signs = [0u32; 10];
    let mut ind = [0u32; 10];

    for i in 0..nb_subvect {
        signs[i] = if have_sign { gb.get_bits1() } else { 0 };
        ind[i] = gb.get_bitsz(shape_bits);
    }
    for i in 0..nb_subvect {
        let s = if signs[i] != 0 { -1.0f32 } else { 1.0f32 };
        for j in 0..subvect_size {
            if subvect_size * i + j < nsf {
                exc[subvect_size * i + j] +=
                    s * 0.031_25 * f32::from(shape_cb[ind[i] as usize * subvect_size + j]);
            }
        }
    }
}

fn innovation_unquant(
    kind: InnovationUnquant,
    exc: &mut [f32],
    params: Option<&SplitCodebookParams>,
    nsf: usize,
    gb: &mut GetBitContext,
    seed: &mut u32,
) -> Result<(), i32> {
    match kind {
        InnovationUnquant::Noise => {
            noise_codebook_unquant(exc, nsf, seed);
            Ok(())
        }
        InnovationUnquant::SplitShapeSign => {
            let params = params.ok_or(AVERROR_INVALIDDATA)?;
            split_cb_shape_sign_unquant(exc, params, nsf, gb, seed);
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Long-term (pitch) prediction
// ---------------------------------------------------------------------------

#[inline]
fn gain_3tap_to_1tap(g: &[f32; 3]) -> f32 {
    g[1].abs()
        + if g[0] > 0.0 { g[0] } else { -0.5 * g[0] }
        + if g[2] > 0.0 { g[2] } else { -0.5 * g[2] }
}

fn forced_pitch_unquant(
    exc_buf: &mut [f32],
    base: usize,
    exc_out: &mut [f32],
    start: i32,
    _end: i32,
    pitch_coef: f32,
    nsf: usize,
    pitch_val: &mut i32,
    gain_val: &mut [f32],
) {
    let pitch_coef = pitch_coef.min(0.99);
    for i in 0..nsf {
        let v = exc_buf[(base as i32 + i as i32 - start) as usize] * pitch_coef;
        exc_out[i] = v;
        exc_buf[base + i] = v;
    }
    *pitch_val = start;
    gain_val[0] = 0.0;
    gain_val[2] = 0.0;
    gain_val[1] = pitch_coef;
}

#[allow(clippy::too_many_arguments)]
fn pitch_unquant_3tap(
    exc_buf: &mut [f32],
    base: usize,
    exc_out: &mut [f32],
    start: i32,
    _end: i32,
    _pitch_coef: f32,
    params: &LtpParams,
    nsf: usize,
    pitch_val: &mut i32,
    gain_val: &mut [f32],
    gb: &mut GetBitContext,
    count_lost: i32,
    subframe_offset: i32,
    last_pitch_gain: f32,
    cdbk_offset: usize,
) {
    let gain_cdbk_size = 1usize << params.gain_bits;
    let gain_cdbk = params.gain_cdbk;

    let mut pitch = gb.get_bitsz(params.pitch_bits) as i32;
    pitch += start;
    let gain_index = gb.get_bitsz(params.gain_bits) as usize;
    let cdbk = 4 * gain_cdbk_size * cdbk_offset + gain_index * 4;
    let mut gain = [0f32; 3];
    gain[0] = 0.015_625 * f32::from(gain_cdbk[cdbk]) + 0.5;
    gain[1] = 0.015_625 * f32::from(gain_cdbk[cdbk + 1]) + 0.5;
    gain[2] = 0.015_625 * f32::from(gain_cdbk[cdbk + 2]) + 0.5;

    if count_lost != 0 && pitch > subframe_offset {
        let mut tmp = if count_lost < 4 {
            last_pitch_gain
        } else {
            0.5 * last_pitch_gain
        };
        tmp = tmp.min(0.95);
        let gain_sum = gain_3tap_to_1tap(&gain);
        if gain_sum > tmp && gain_sum > 0.0 {
            let fact = tmp / gain_sum;
            for g in &mut gain {
                *g *= fact;
            }
        }
    }

    *pitch_val = pitch;
    gain_val[0] = gain[0];
    gain_val[1] = gain[1];
    gain_val[2] = gain[2];
    exc_out[..nsf].fill(0.0);

    for i in 0..3 {
        let pp = pitch + 1 - i as i32;
        let tmp1 = (nsf as i32).min(pp);
        for j in 0..tmp1.max(0) as usize {
            let idx = (base as i32 + j as i32 - pp) as usize;
            exc_out[j] += gain[2 - i] * exc_buf[idx];
        }
        let tmp3 = (nsf as i32).min(pp + pitch);
        for j in tmp1.max(0) as usize..tmp3.max(0) as usize {
            let idx = (base as i32 + j as i32 - pp - pitch) as usize;
            exc_out[j] += gain[2 - i] * exc_buf[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Filters and math helpers
// ---------------------------------------------------------------------------

fn compute_rms(x: &[f32], len: usize) -> f32 {
    debug_assert!(len > 0);
    let mut sum = 0f32;
    for &v in x.iter().take(len) {
        sum += v * v;
    }
    (0.1 + sum / len as f32).sqrt()
}

fn bw_lpc(gamma: f32, lpc_in: &[f32], lpc_out: &mut [f32], order: usize) {
    let mut tmp = gamma;
    for i in 0..order {
        lpc_out[i] = tmp * lpc_in[i];
        tmp *= gamma;
    }
}

fn iir_mem(x: &[f32], den: &[f32], y: &mut [f32], n: usize, ord: usize, mem: &mut [f32]) {
    for i in 0..n {
        let yi = x[i] + mem[0];
        let nyi = -yi;
        for j in 0..ord - 1 {
            mem[j] = mem[j + 1] + den[j] * nyi;
        }
        mem[ord - 1] = den[ord - 1] * nyi;
        y[i] = yi;
    }
}

fn iir_mem_inplace(y: &mut [f32], den: &[f32], mem: &mut [f32], n: usize, ord: usize) {
    for i in 0..n {
        let yi = y[i] + mem[0];
        let nyi = -yi;
        for j in 0..ord - 1 {
            mem[j] = mem[j + 1] + den[j] * nyi;
        }
        mem[ord - 1] = den[ord - 1] * nyi;
        y[i] = yi;
    }
}

fn highpass_inplace(y: &mut [f32], len: usize, mem: &mut [f32], wide: bool) {
    const PCOEF: [[f32; 3]; 2] = [[1.0, -1.926_83, 0.930_71], [1.0, -1.972_26, 0.973_32]];
    const ZCOEF: [[f32; 3]; 2] = [
        [0.964_46, -1.928_79, 0.964_46],
        [0.986_45, -1.972_77, 0.986_45],
    ];
    let w = usize::from(wide);
    let den = &PCOEF[w];
    let num = &ZCOEF[w];
    for i in 0..len {
        let xi = y[i];
        let yi = num[0] * xi + mem[0];
        mem[0] = mem[1] + num[1] * xi + -den[1] * yi;
        mem[1] = num[2] * xi + -den[2] * yi;
        y[i] = yi;
    }
}

fn sanitize_values(vec: &mut [f32], min_val: f32, max_val: f32, len: usize) {
    for v in vec.iter_mut().take(len) {
        if !v.is_normal() || v.abs() < 1e-8 {
            *v = 0.0;
        } else {
            *v = av_clipf(*v, min_val, max_val);
        }
    }
}

fn signal_mul(x: &mut [f32], scale: f32, len: usize) {
    for v in x.iter_mut().take(len) {
        *v = scale * *v;
    }
}

/// `inner_prod` from speexdec.c: eight multiply-adds accumulated into a
/// local `part`, then added to the running sum - the grouping matters for
/// bit-exact float output.
fn inner_prod(x: &[f32], y: &[f32], len: usize) -> f32 {
    let mut sum = 0f32;
    let mut i = 0usize;
    while i < len {
        let mut part = 0f32;
        part += x[i] * y[i];
        part += x[i + 1] * y[i + 1];
        part += x[i + 2] * y[i + 2];
        part += x[i + 3] * y[i + 3];
        part += x[i + 4] * y[i + 4];
        part += x[i + 5] * y[i + 5];
        part += x[i + 6] * y[i + 6];
        part += x[i + 7] * y[i + 7];
        sum += part;
        i += 8;
    }
    sum
}

fn interp_pitch(exc: &[f32], base: usize, interp: &mut [f32], pitch: i32, len: usize) -> i32 {
    let mut corr = [[0f32; 7]; 4];
    let mut maxcorr;
    let mut maxi;
    let mut maxj;

    for i in 0..7 {
        let off = (base as i32 - pitch - 3 + i as i32) as usize;
        corr[0][i] = inner_prod(&exc[base..], &exc[off..], len);
    }
    for i in 0..3 {
        for j in 0..7 {
            let mut tmp = 0f32;
            let i1 = (3 - j as i32).max(0) as usize;
            let i2 = (10 - j as i32).min(7) as usize;
            for k in i1..i2 {
                tmp += T::SHIFT_FILT[i][k] * corr[0][j + k - 3];
            }
            corr[i + 1][j] = tmp;
        }
    }
    maxi = 0;
    maxj = 0;
    maxcorr = corr[0][0];
    for (i, row) in corr.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            if c > maxcorr {
                maxcorr = c;
                maxi = i;
                maxj = j;
            }
        }
    }
    for i in 0..len {
        let mut tmp = 0f32;
        if maxi > 0 {
            for k in 0..7 {
                let idx =
                    (base as i32 + i as i32 - (pitch - maxj as i32 + 3) + k as i32 - 3) as usize;
                tmp += exc[idx] * T::SHIFT_FILT[maxi - 1][k];
            }
        } else {
            let idx = (base as i32 + i as i32 - (pitch - maxj as i32 + 3)) as usize;
            tmp = exc[idx];
        }
        interp[i] = tmp;
    }
    pitch - maxj as i32 + 3
}

#[allow(clippy::too_many_arguments)]
fn multicomb(
    exc_buf: &mut [f32],
    base: usize,
    new_exc: &mut [f32],
    out_off: usize,
    _ak: &[f32],
    _p: usize,
    nsf: usize,
    pitch: i32,
    max_pitch: i32,
    comb_gain: f32,
) {
    let mut iexc = [0f32; 4 * NB_SUBFRAME_SIZE];
    let corr_pitch = pitch;

    let _ = interp_pitch(exc_buf, base, &mut iexc[..80], corr_pitch, 80);
    if corr_pitch > max_pitch {
        interp_pitch(exc_buf, base, &mut iexc[80..160], 2 * corr_pitch, 80);
    } else {
        interp_pitch(exc_buf, base, &mut iexc[80..160], -corr_pitch, 80);
    }

    let exc = &exc_buf[base..];
    let iexc0_mag = (1000.0 + inner_prod(&iexc[..80], &iexc[..80], nsf)).sqrt();
    let iexc1_mag = (1000.0 + inner_prod(&iexc[80..], &iexc[80..], nsf)).sqrt();
    let exc_mag = (1.0 + inner_prod(exc, exc, nsf)).sqrt();
    let corr0 = inner_prod(&iexc[..80], exc, nsf);
    let corr1 = inner_prod(&iexc[80..], exc, nsf);
    let pgain1 = if corr0 > iexc0_mag * exc_mag {
        1.0
    } else {
        (corr0 / exc_mag) / iexc0_mag
    };
    let pgain2 = if corr1 > iexc1_mag * exc_mag {
        1.0
    } else {
        (corr1 / exc_mag) / iexc1_mag
    };
    let gg1 = exc_mag / iexc0_mag;
    let gg2 = exc_mag / iexc1_mag;
    let (c1, c2) = if comb_gain > 0.0 {
        let c1 = 0.4 * comb_gain + 0.07;
        (c1, 0.5 + 1.72 * (c1 - 0.07))
    } else {
        (0.0, 0.0)
    };
    let mut g1 = 1.0 - c2 * pgain1 * pgain1;
    let mut g2 = 1.0 - c2 * pgain2 * pgain2;
    g1 = g1.max(c1);
    g2 = g2.max(c1);
    g1 = c1 / g1;
    g2 = c1 / g2;

    let (gain0, gain1) = if corr_pitch > max_pitch {
        (0.7 * g1 * gg1, 0.3 * g2 * gg2)
    } else {
        (0.6 * g1 * gg1, 0.6 * g2 * gg2)
    };
    for (i, ne) in new_exc.iter_mut().enumerate().skip(out_off).take(nsf) {
        let k = i - out_off;
        *ne = exc[k] + (gain0 * iexc[k]) + (gain1 * iexc[k + nsf]);
    }
    let new_ener = compute_rms(&new_exc[out_off..out_off + nsf], nsf);
    let old_ener = compute_rms(exc, nsf);

    let old_ener = old_ener.max(1.0);
    let new_ener = new_ener.max(1.0);
    let old_ener = old_ener.min(new_ener);
    let ngain = old_ener / new_ener;

    for ne in new_exc.iter_mut().skip(out_off).take(nsf) {
        *ne *= ngain;
    }
}

fn lsp_interpolate(
    old_lsp: &[f32],
    new_lsp: &[f32],
    lsp: &mut [f32],
    len: usize,
    subframe: usize,
    nb_subframes: usize,
    margin: f32,
) {
    let tmp = (1.0 + subframe as f32) / nb_subframes as f32;
    // C: av_clipf(lsp[i], margin, M_PI - margin) with M_PI a double.
    let amax = (std::f64::consts::PI - f64::from(margin)) as f32;

    for i in 0..len {
        lsp[i] = (1.0 - tmp) * old_lsp[i] + tmp * new_lsp[i];
        lsp[i] = av_clipf(lsp[i], margin, amax);
    }
    for i in 1..len - 1 {
        lsp[i] = lsp[i].max(lsp[i - 1] + margin);
        if lsp[i] > lsp[i + 1] - margin {
            lsp[i] = 0.5 * (lsp[i] + lsp[i + 1] - margin);
        }
    }
}

fn lsp_to_lpc(freq: &[f32], ak: &mut [f32], lpcrdr: usize) {
    let m = lpcrdr >> 1;
    let mut wp = [0f32; 4 * NB_ORDER + 2];
    let mut x_freq = [0f32; NB_ORDER];

    let mut xin1 = 1.0f32;
    let mut xin2 = 1.0f32;

    for i in 0..lpcrdr {
        x_freq[i] = -freq[i].cos();
    }

    for j in 0..=lpcrdr {
        let mut n0_off = 0usize;
        let mut i2 = 0usize;
        for i in 0..m {
            n0_off = i * 4;
            let xout1 = xin1 + 2.0 * x_freq[i2] * wp[n0_off] + wp[n0_off + 1];
            let xout2 = xin2 + 2.0 * x_freq[i2 + 1] * wp[n0_off + 2] + wp[n0_off + 3];
            wp[n0_off + 1] = wp[n0_off];
            wp[n0_off + 3] = wp[n0_off + 2];
            wp[n0_off] = xin1;
            wp[n0_off + 2] = xin2;
            xin1 = xout1;
            xin2 = xout2;
            i2 += 2;
        }
        let xout1 = xin1 + wp[n0_off + 4];
        let xout2 = xin2 - wp[n0_off + 5];
        if j > 0 {
            ak[j - 1] = (xout1 + xout2) * 0.5;
        }
        wp[n0_off + 4] = xin1;
        wp[n0_off + 5] = xin2;

        xin1 = 0.0;
        xin2 = 0.0;
    }
}

fn qmf_synth(
    x1: &[f32],
    x2: &[f32],
    a: &[f32],
    y: &mut [f32],
    n: usize,
    m: usize,
    mem1: &mut [f32],
    mem2: &mut [f32],
) {
    let m2 = m >> 1;
    let n2 = n >> 1;
    let mut xx1 = [0f32; 352];
    let mut xx2 = [0f32; 352];

    for i in 0..n2 {
        xx1[i] = x1[n2 - 1 - i];
    }
    for i in 0..m2 {
        xx1[n2 + i] = mem1[2 * i + 1];
    }
    for i in 0..n2 {
        xx2[i] = x2[n2 - 1 - i];
    }
    for i in 0..m2 {
        xx2[n2 + i] = mem2[2 * i + 1];
    }

    let mut i = 0usize;
    while i < n2 {
        let mut y0 = 0f32;
        let mut y1 = 0f32;
        let mut y2 = 0f32;
        let mut y3 = 0f32;
        let mut x10 = xx1[n2 - 2 - i];
        let mut x20 = xx2[n2 - 2 - i];

        let mut j = 0usize;
        while j < m2 {
            let mut a0 = a[2 * j];
            let mut a1 = a[2 * j + 1];
            let x11 = xx1[n2 - 1 + j - i];
            let x21 = xx2[n2 - 1 + j - i];

            y0 += a0 * (x11 - x21);
            y1 += a1 * (x11 + x21);
            y2 += a0 * (x10 - x20);
            y3 += a1 * (x10 + x20);
            a0 = a[2 * j + 2];
            a1 = a[2 * j + 3];
            x10 = xx1[n2 + j - i];
            x20 = xx2[n2 + j - i];

            y0 += a0 * (x10 - x20);
            y1 += a1 * (x10 + x20);
            y2 += a0 * (x11 - x21);
            y3 += a1 * (x11 + x21);
            j += 2;
        }
        y[2 * i] = 2.0 * y0;
        y[2 * i + 1] = 2.0 * y1;
        y[2 * i + 2] = 2.0 * y2;
        y[2 * i + 3] = 2.0 * y3;
        i += 2;
    }

    for i in 0..m2 {
        mem1[2 * i + 1] = xx1[i];
    }
    for i in 0..m2 {
        mem2[2 * i + 1] = xx2[i];
    }
}

// ---------------------------------------------------------------------------
// In-band request handling
// ---------------------------------------------------------------------------

fn speex_default_user_handler(gb: &mut GetBitContext) {
    let req_size = gb.get_bits(4) as i32;
    gb.skip_bits_long(5 + 8 * req_size);
}

fn speex_std_stereo(gb: &mut GetBitContext, stereo: &mut StereoState) {
    let sign = if gb.get_bits1() != 0 { -1.0f32 } else { 1.0f32 };
    let arg = ((sign * 0.25) * gb.get_bits(5) as f32) as f64;
    stereo.balance = arg.exp() as f32;
    stereo.e_ratio = T::E_RATIO_QUANT[gb.get_bits(2) as usize];
}

fn speex_inband_handler(gb: &mut GetBitContext, stereo: &mut StereoState) -> Result<(), i32> {
    let id = gb.get_bits(4);
    if id == SPEEX_INBAND_STEREO {
        speex_std_stereo(gb, stereo);
    } else {
        let adv = if id < 2 {
            1
        } else if id < 8 {
            4
        } else if id < 10 {
            8
        } else if id < 12 {
            16
        } else if id < 14 {
            32
        } else {
            64
        };
        gb.skip_bits_long(adv);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Narrowband decoder
// ---------------------------------------------------------------------------

fn nb_decode(
    st: &mut DecoderState,
    stereo: &mut StereoState,
    gb: &mut GetBitContext,
    out: &mut [f32],
) -> Result<(), i32> {
    let mode = &SPEEX_MODES[0];
    let ol_gain: f32;
    let mut ol_pitch_coef = 0f32;
    let mut best_pitch_gain = 0f32;
    let mut pitch_average = 0f32;
    let mut ol_pitch: i32 = 0;
    let mut best_pitch: i32 = 40;
    let mut m: i32;
    let mut pitch: i32 = 0;
    let mut pitch_gain = [0f32; 3];

    if st.encode_submode {
        loop {
            if gb.bits_left() < 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut wideband = gb.get_bits1() != 0;
            if wideband {
                let mut submode = gb.get_bits(SB_SUBMODE_BITS) as usize;
                let mut advance = i32::from(T::WB_SKIP_TABLE[submode]) - (SB_SUBMODE_BITS + 1);
                if advance < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip_bits_long(advance);

                if gb.bits_left() < 5 {
                    return Err(AVERROR_INVALIDDATA);
                }
                wideband = gb.get_bits1() != 0;
                if wideband {
                    submode = gb.get_bits(SB_SUBMODE_BITS) as usize;
                    advance = i32::from(T::WB_SKIP_TABLE[submode]) - (SB_SUBMODE_BITS + 1);
                    if advance < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    gb.skip_bits_long(advance);
                    wideband = gb.get_bits1() != 0;
                    if wideband {
                        // "more than two wideband layers found"
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            if gb.bits_left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            m = gb.get_bits(4) as i32;
            if m == 15 {
                // terminator inside a frame
                return Err(AVERROR_INVALIDDATA);
            } else if m == 14 {
                speex_inband_handler(gb, stereo)?;
            } else if m == 13 {
                speex_default_user_handler(gb);
            } else if m > 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            if m <= 8 {
                break;
            }
        }
        st.submode_id = m as usize;
    }

    // Shift all buffers by one frame.
    st.exc_buf.copy_within(
        NB_FRAME_SIZE..NB_FRAME_SIZE + (2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 12),
        0,
    );

    let submode = mode.submodes[st.submode_id];
    let Some(sub) = submode else {
        // Null mode (no transmission): comfort-noise style concealment.
        let mut lpc = [0f32; NB_ORDER];
        bw_lpc(0.93, &st.interp_qlpc, &mut lpc, NB_ORDER);
        let innov_gain = compute_rms(
            &st.exc_buf[EXC_BASE..EXC_BASE + NB_FRAME_SIZE],
            NB_FRAME_SIZE,
        );
        for i in 0..NB_FRAME_SIZE {
            st.exc_buf[EXC_BASE + i] = speex_rand(innov_gain, &mut st.seed);
        }
        let exc: Vec<f32> = st.exc_buf[EXC_BASE..EXC_BASE + NB_FRAME_SIZE].to_vec();
        iir_mem(&exc, &lpc, out, NB_FRAME_SIZE, NB_ORDER, &mut st.mem_sp);
        st.count_lost = 0;
        return Ok(());
    };

    let mut qlsp = [0f32; NB_ORDER];
    let mut interp_qlsp = [0f32; NB_ORDER];
    let mut ak = [0f32; NB_ORDER];

    lsp_unquant(sub.lsp_unquant, &mut qlsp, NB_ORDER, gb);

    // Damp memory if a frame was lost and the LSP changed too much.
    if st.count_lost != 0 {
        let mut lsp_dist = 0f32;
        for i in 0..NB_ORDER {
            lsp_dist += (st.old_qlsp[i] - qlsp[i]).abs();
        }
        let fact = (f64::from(0.6f32) * f64::from(-0.2f32 * lsp_dist).exp()) as f32;
        for i in 0..NB_ORDER {
            st.mem_sp[i] = fact * st.mem_sp[i];
        }
    }

    // Handle first frame and lost-packet case.
    if st.first || st.count_lost != 0 {
        st.old_qlsp = qlsp;
    }

    // Open-loop pitch estimation for low bit-rate pitch coding.
    if sub.lbr_pitch != -1 {
        ol_pitch = NB_PITCH_START + gb.get_bits(7) as i32;
    }

    if sub.forced_pitch_gain {
        ol_pitch_coef = 0.066_667 * gb.get_bits(4) as f32;
    }

    // Global excitation gain.
    ol_gain = (gb.get_bits(5) as f32 / 3.5).exp();

    if st.submode_id == 1 {
        st.dtx_enabled = gb.get_bits(4) == 15;
    }
    if st.submode_id > 1 {
        st.dtx_enabled = false;
    }

    for sf in 0..NB_NB_SUBFRAMES {
        let offset = NB_SUBFRAME_SIZE * sf;
        let base = EXC_BASE + offset;
        let mut innov = [0f32; NB_SUBFRAME_SIZE];
        let mut exc32 = [0f32; NB_SUBFRAME_SIZE];

        st.exc_buf[base..base + NB_SUBFRAME_SIZE].fill(0.0);

        // Adaptive codebook contribution.
        let (pit_min, pit_max) = if sub.lbr_pitch != -1 {
            let margin = sub.lbr_pitch;
            if margin != 0 {
                let mut pit_min = ol_pitch - margin + 1;
                pit_min = pit_min.max(NB_PITCH_START);
                let mut pit_max = ol_pitch + margin;
                // Literal port: upstream clamps to NB_PITCH_START here.
                pit_max = pit_max.min(NB_PITCH_START);
                (pit_min, pit_max)
            } else {
                (ol_pitch, ol_pitch)
            }
        } else {
            (NB_PITCH_START, NB_PITCH_END)
        };

        match sub.ltp_unquant {
            Some(LtpUnquant::ForcedPitch) => forced_pitch_unquant(
                &mut st.exc_buf,
                base,
                &mut exc32,
                pit_min,
                pit_max,
                ol_pitch_coef,
                NB_SUBFRAME_SIZE,
                &mut pitch,
                &mut pitch_gain,
            ),
            Some(LtpUnquant::Pitch3Tap) => {
                let params = sub.ltp_param.ok_or(AVERROR_INVALIDDATA)?;
                pitch_unquant_3tap(
                    &mut st.exc_buf,
                    base,
                    &mut exc32,
                    pit_min,
                    pit_max,
                    ol_pitch_coef,
                    params,
                    NB_SUBFRAME_SIZE,
                    &mut pitch,
                    &mut pitch_gain,
                    gb,
                    st.count_lost,
                    offset as i32,
                    st.last_pitch_gain,
                    0,
                );
            }
            None => return Err(AVERROR_INVALIDDATA),
        }

        sanitize_values(&mut exc32, -32000.0, 32000.0, NB_SUBFRAME_SIZE);

        let tmp = gain_3tap_to_1tap(&pitch_gain);

        pitch_average += tmp;
        if (tmp > best_pitch_gain
            && (2 * best_pitch - pitch).abs() >= 3
            && (3 * best_pitch - pitch).abs() >= 4
            && (4 * best_pitch - pitch).abs() >= 5)
            || (tmp > 0.6 * best_pitch_gain
                && ((best_pitch - 2 * pitch).abs() < 3
                    || (best_pitch - 3 * pitch).abs() < 4
                    || (best_pitch - 4 * pitch).abs() < 5))
            || ((0.67 * tmp) > best_pitch_gain
                && ((2 * best_pitch - pitch).abs() < 3
                    || (3 * best_pitch - pitch).abs() < 4
                    || (4 * best_pitch - pitch).abs() < 5))
        {
            best_pitch = pitch;
            if tmp > best_pitch_gain {
                best_pitch_gain = tmp;
            }
        }

        // Sub-frame gain correction.
        let ener = if sub.have_subframe_gain == 3 {
            let q_energy = gb.get_bits(3) as usize;
            T::EXC_GAIN_QUANT_SCAL3[q_energy] * ol_gain
        } else if sub.have_subframe_gain == 1 {
            let q_energy = gb.get_bits1() as usize;
            T::EXC_GAIN_QUANT_SCAL1[q_energy] * ol_gain
        } else {
            ol_gain
        };

        // Fixed codebook contribution.
        match sub.innovation_unquant {
            Some(kind) => innovation_unquant(
                kind,
                &mut innov,
                sub.innovation_params,
                NB_SUBFRAME_SIZE,
                gb,
                &mut st.seed,
            )?,
            None => return Err(AVERROR_INVALIDDATA),
        }

        signal_mul(&mut innov, ener, NB_SUBFRAME_SIZE);

        if sub.double_codebook {
            let mut innov2 = [0f32; NB_SUBFRAME_SIZE];
            match sub.innovation_unquant {
                Some(kind) => innovation_unquant(
                    kind,
                    &mut innov2,
                    sub.innovation_params,
                    NB_SUBFRAME_SIZE,
                    gb,
                    &mut st.seed,
                )?,
                None => return Err(AVERROR_INVALIDDATA),
            }
            signal_mul(&mut innov2, 0.454_545 * ener, NB_SUBFRAME_SIZE);
            for i in 0..NB_SUBFRAME_SIZE {
                innov[i] += innov2[i];
            }
        }
        for i in 0..NB_SUBFRAME_SIZE {
            st.exc_buf[base + i] = exc32[i] + innov[i];
        }
        if let Some(off) = st.innov_save_offset {
            out[off + offset..off + offset + NB_SUBFRAME_SIZE].copy_from_slice(&innov);
        }

        // Vocoder mode.
        if st.submode_id == 1 {
            let mut g = ol_pitch_coef;
            g = av_clipf(1.5 * (g - 0.2), 0.0, 1.0);

            st.exc_buf[base..base + NB_SUBFRAME_SIZE].fill(0.0);
            while st.voc_offset < NB_SUBFRAME_SIZE as i32 {
                if st.voc_offset >= 0 {
                    st.exc_buf[base + st.voc_offset as usize] =
                        (2.0 * ol_pitch as f32).sqrt() * (g * ol_gain);
                }
                st.voc_offset += ol_pitch;
            }
            st.voc_offset -= NB_SUBFRAME_SIZE as i32;

            for i in 0..NB_SUBFRAME_SIZE {
                let exci = st.exc_buf[base + i];
                st.exc_buf[base + i] = (0.7 * st.exc_buf[base + i] + 0.3 * st.voc_m1)
                    + ((1.0 - 0.85 * g) * innov[i])
                    - 0.15 * g * st.voc_m2;
                st.voc_m1 = exci;
                st.voc_m2 = innov[i];
                st.voc_mean = 0.8 * st.voc_mean + 0.2 * st.exc_buf[base + i];
                st.exc_buf[base + i] -= st.voc_mean;
            }
        }
    }

    if st.lpc_enh_enabled && sub.comb_gain > 0.0 && st.count_lost == 0 {
        let ak = st.interp_qlpc;
        multicomb(
            &mut st.exc_buf,
            EXC_BASE - NB_SUBFRAME_SIZE,
            out,
            0,
            &ak,
            NB_ORDER,
            2 * NB_SUBFRAME_SIZE,
            best_pitch,
            40,
            sub.comb_gain,
        );
        multicomb(
            &mut st.exc_buf,
            EXC_BASE + NB_SUBFRAME_SIZE,
            out,
            2 * NB_SUBFRAME_SIZE,
            &ak,
            NB_ORDER,
            2 * NB_SUBFRAME_SIZE,
            best_pitch,
            40,
            sub.comb_gain,
        );
    } else {
        out[..NB_FRAME_SIZE].copy_from_slice(
            &st.exc_buf[EXC_BASE - NB_SUBFRAME_SIZE..EXC_BASE - NB_SUBFRAME_SIZE + NB_FRAME_SIZE],
        );
    }

    // If the last packet was lost, re-scale the excitation to obtain the
    // same energy as encoded in ol_gain.
    if st.count_lost != 0 {
        let exc_ener = compute_rms(
            &st.exc_buf[EXC_BASE..EXC_BASE + NB_FRAME_SIZE],
            NB_FRAME_SIZE,
        );
        let gain = (ol_gain / (exc_ener + 1.0)).min(2.0);
        for i in 0..NB_FRAME_SIZE {
            st.exc_buf[EXC_BASE + i] *= gain;
            out[i] = st.exc_buf[EXC_BASE + i - NB_SUBFRAME_SIZE];
        }
    }

    for sf in 0..NB_NB_SUBFRAMES {
        let offset = NB_SUBFRAME_SIZE * sf;
        let mut pi_g = 1.0f32;

        lsp_interpolate(
            &st.old_qlsp,
            &qlsp,
            &mut interp_qlsp,
            NB_ORDER,
            sf,
            NB_NB_SUBFRAMES,
            0.002,
        );
        lsp_to_lpc(&interp_qlsp, &mut ak, NB_ORDER);

        for i in (0..NB_ORDER).step_by(2) {
            pi_g += ak[i + 1] - ak[i];
        }
        st.pi_gain[sf] = pi_g;
        st.exc_rms[sf] = compute_rms(
            &st.exc_buf[EXC_BASE + offset..EXC_BASE + offset + NB_SUBFRAME_SIZE],
            NB_SUBFRAME_SIZE,
        );

        let den = st.interp_qlpc;
        iir_mem_inplace(
            &mut out[offset..offset + NB_SUBFRAME_SIZE],
            &den,
            &mut st.mem_sp,
            NB_SUBFRAME_SIZE,
            NB_ORDER,
        );

        st.interp_qlpc = ak;
    }

    if st.highpass_enabled {
        let wide = st.is_wideband;
        highpass_inplace(out, NB_FRAME_SIZE, &mut st.mem_hp, wide);
    }

    st.old_qlsp = qlsp;
    st.count_lost = 0;
    st.last_pitch = best_pitch;
    st.last_pitch_gain = 0.25 * pitch_average;
    st.last_ol_gain = ol_gain;
    st.first = false;

    Ok(())
}

// ---------------------------------------------------------------------------
// Wideband / ultra-wideband decoder
// ---------------------------------------------------------------------------

fn sb_decode_upper(
    st: &mut DecoderState,
    gb: &mut GetBitContext,
    out: &mut [f32],
    low_pi_gain: &[f32; NB_NB_SUBFRAMES],
    low_exc_rms: &[f32; NB_NB_SUBFRAMES],
) -> Result<(), i32> {
    let mode = &SPEEX_MODES[st.mode_id as usize];
    let frame_size = st.frame_size;

    if st.encode_submode {
        let mut wideband = if gb.bits_left() > 0 {
            gb.show_bits1() != 0
        } else {
            false
        };
        if wideband {
            wideband = gb.get_bits1() != 0;
            st.submode_id = gb.get_bits(SB_SUBMODE_BITS) as usize;
        } else {
            st.submode_id = 0;
        }
        let _ = wideband;
        if st.submode_id != 0 && mode.submodes[st.submode_id].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    let submode = mode.submodes[st.submode_id];
    let Some(sub) = submode else {
        for i in 0..frame_size {
            out[frame_size + i] = 1e-15;
        }
        st.first = true;

        let den = st.interp_qlpc;
        iir_mem_inplace(
            &mut out[frame_size..2 * frame_size],
            &den,
            &mut st.mem_sp,
            frame_size,
            st.lpc_size,
        );

        let n = st.full_frame_size;
        let n2 = n >> 1;
        let x1: Vec<f32> = out[..n2].to_vec();
        let x2: Vec<f32> = out[frame_size..frame_size + n2].to_vec();
        qmf_synth(
            &x1,
            &x2,
            &T::H0,
            out,
            n,
            QMF_ORDER,
            &mut st.g0_mem,
            &mut st.g1_mem,
        );

        return Ok(());
    };

    let mut qlsp = [0f32; NB_ORDER];
    lsp_unquant(sub.lsp_unquant, &mut qlsp, st.lpc_size, gb);

    if st.first {
        st.old_qlsp = qlsp;
    }

    for sf in 0..st.nb_subframes {
        let offset = st.subframe_size * sf;
        let mut exc = [0f32; 80];
        let mut interp_qlsp = [0f32; NB_ORDER];
        let mut ak = [0f32; NB_ORDER];

        if let Some(off) = st.innov_save_offset {
            let start = off + 2 * offset;
            for v in &mut out[start..start + 2 * st.subframe_size] {
                *v = 0.0;
            }
        }

        lsp_interpolate(
            &st.old_qlsp,
            &qlsp,
            &mut interp_qlsp,
            st.lpc_size,
            sf,
            st.nb_subframes,
            0.05,
        );
        lsp_to_lpc(&interp_qlsp, &mut ak, st.lpc_size);

        // Response ratio between the low and high filter in the middle of
        // the band (4000 Hz).
        let mut rh = 1.0f32;
        st.pi_gain[sf] = 1.0;
        let mut i = 0;
        while i < st.lpc_size {
            rh += ak[i + 1] - ak[i];
            st.pi_gain[sf] += ak[i] + ak[i + 1];
            i += 2;
        }

        let rl = low_pi_gain[sf];
        let filter_ratio = (rl + 0.01) / (rh + 0.01);

        exc[..st.subframe_size].fill(0.0);
        match sub.innovation_unquant {
            None => {
                let x = gb.get_bits(5) as i32;
                let g = (0.125 * (x - 10) as f32).exp() / filter_ratio;

                // `low_innov_alias = out + st->frame_size`: the lower band
                // innovation saved by the lower-mode decoder.
                let alias_off = st.frame_size;
                let mut i = 0;
                while i < st.subframe_size {
                    exc[i] = mode.folding_gain * out[alias_off + offset + i] * g;
                    exc[i + 1] = -mode.folding_gain * out[alias_off + offset + i + 1] * g;
                    i += 2;
                }
            }
            Some(kind) => {
                let el = low_exc_rms[sf];
                let mut gc = 0.873_60 * T::GC_QUANT_BOUND[gb.get_bits(4) as usize];

                if st.subframe_size == 80 {
                    gc = (f64::from(gc) * std::f64::consts::SQRT_2) as f32;
                }

                let scale = (gc * el) / filter_ratio;
                innovation_unquant(
                    kind,
                    &mut exc,
                    sub.innovation_params,
                    st.subframe_size,
                    gb,
                    &mut st.seed,
                )?;

                signal_mul(&mut exc, scale, st.subframe_size);
                if sub.double_codebook {
                    let mut innov2 = [0f32; 80];
                    innovation_unquant(
                        kind,
                        &mut innov2,
                        sub.innovation_params,
                        st.subframe_size,
                        gb,
                        &mut st.seed,
                    )?;
                    signal_mul(&mut innov2, 0.4 * scale, st.subframe_size);
                    for i in 0..st.subframe_size {
                        exc[i] += innov2[i];
                    }
                }
            }
        }

        if let Some(off) = st.innov_save_offset {
            let start = off + 2 * offset;
            for i in 0..st.subframe_size {
                out[start + 2 * i] = exc[i];
            }
        }

        let sp_off = frame_size + offset;
        {
            let den = st.interp_qlpc;
            let x: Vec<f32> = st.exc_buf[..st.subframe_size].to_vec();
            iir_mem(
                &x,
                &den,
                &mut out[sp_off..sp_off + st.subframe_size],
                st.subframe_size,
                st.lpc_size,
                &mut st.mem_sp,
            );
        }
        st.exc_buf[..80].copy_from_slice(&exc);
        st.interp_qlpc = ak;
        st.exc_rms[sf] = compute_rms(&st.exc_buf[..st.subframe_size], st.subframe_size);
    }

    let n = st.full_frame_size;
    let n2 = n >> 1;
    let x1: Vec<f32> = out[..n2].to_vec();
    let x2: Vec<f32> = out[frame_size..frame_size + n2].to_vec();
    qmf_synth(
        &x1,
        &x2,
        &T::H0,
        out,
        n,
        QMF_ORDER,
        &mut st.g0_mem,
        &mut st.g1_mem,
    );
    st.old_qlsp = qlsp;
    st.first = false;

    Ok(())
}

impl SpeexContext {
    fn decode_mode(
        &mut self,
        mode_id: usize,
        gb: &mut GetBitContext,
        out: &mut [f32],
        packets_left: i32,
    ) -> Result<(), i32> {
        if mode_id == 0 {
            return nb_decode(&mut self.st[0], &mut self.stereo, gb, out);
        }
        self.sb_decode(mode_id, gb, out, packets_left)
    }

    fn sb_decode(
        &mut self,
        mode_id: usize,
        gb: &mut GetBitContext,
        out: &mut [f32],
        packets_left: i32,
    ) -> Result<(), i32> {
        if self.st[mode_id].mode_id > 0 {
            if packets_left * self.frame_size < 2 * self.st[mode_id].frame_size as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let low_off = self.st[mode_id].frame_size;
            self.st[mode_id - 1].innov_save_offset = Some(low_off);
            self.decode_mode(mode_id - 1, gb, out, packets_left)?;
        }

        let low_pi_gain = self.st[mode_id - 1].pi_gain;
        let low_exc_rms = self.st[mode_id - 1].exc_rms;
        sb_decode_upper(&mut self.st[mode_id], gb, out, &low_pi_gain, &low_exc_rms)
    }
}

// ---------------------------------------------------------------------------
// Extradata parsing and context init
// ---------------------------------------------------------------------------

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_le32(buf: &[u8], pos: &mut usize) -> Result<i32, i32> {
    if *pos + 4 > buf.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let v = i32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

impl SpeexContext {
    fn parse_extradata(&mut self, extradata: &[u8]) -> Result<(), i32> {
        let Some(found) = find_subslice(extradata, b"Speex   ") else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut pos = found + 28;

        self.version_id = read_le32(extradata, &mut pos)?;
        let _header_size = read_le32(extradata, &mut pos)?;
        self.rate = read_le32(extradata, &mut pos)?;
        if self.rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mode = read_le32(extradata, &mut pos)?;
        if !(0..SPEEX_NB_MODES as i32).contains(&self.mode) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bitstream_version = read_le32(extradata, &mut pos)?;
        if self.bitstream_version != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.nb_channels = read_le32(extradata, &mut pos)?;
        if self.nb_channels <= 0 || self.nb_channels > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bitrate = read_le32(extradata, &mut pos)?;
        self.frame_size = read_le32(extradata, &mut pos)?;
        let wide = i32::from(self.mode > 1);
        if self.frame_size < (NB_FRAME_SIZE as i32) << wide || self.frame_size > i32::MAX >> wide {
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_size =
            ((self.frame_size << wide).min((NB_FRAME_SIZE as i32) << self.mode)) as i32;
        self.vbr = read_le32(extradata, &mut pos)?;
        self.frames_per_packet = read_le32(extradata, &mut pos)?;
        if self.frames_per_packet <= 0
            || self.frames_per_packet > 64
            || self.frames_per_packet >= i32::MAX / self.nb_channels / self.frame_size
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.extra_headers = read_le32(extradata, &mut pos)?;

        Ok(())
    }

    fn decoder_init(&mut self) -> Result<(), i32> {
        for m in 0..=self.mode as usize {
            let mode = &SPEEX_MODES[m];
            let st = &mut self.st[m];
            st.mode_id = mode.mode_id;
            st.first = true;
            st.encode_submode = true;
            st.is_wideband = mode.mode_id > 0;
            st.innov_save_offset = None;
            st.submode_id = mode.default_submode;
            st.subframe_size = mode.subframe_size;
            st.lpc_size = mode.lpc_size;
            st.full_frame_size = (1 + usize::from(mode.mode_id > 0)) * mode.frame_size;
            st.nb_subframes = mode.frame_size / mode.subframe_size;
            st.frame_size = mode.frame_size;
            st.lpc_enh_enabled = true;
            st.last_pitch = 40;
            st.count_lost = 0;
            st.seed = 1000;
            st.last_ol_gain = 0.0;
            st.voc_m1 = 0.0;
            st.voc_m2 = 0.0;
            st.voc_mean = 0.0;
            st.voc_offset = 0;
            st.dtx_enabled = false;
            st.highpass_enabled = mode.mode_id == 0;
        }
        self.stereo = StereoState {
            balance: 1.0,
            e_ratio: 0.5,
            smooth_left: 1.0,
            smooth_right: 1.0,
        };
        Ok(())
    }

    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !par.extradata.is_empty() && par.extradata.len() >= 80 {
            self.parse_extradata(&par.extradata)?;
        } else {
            self.rate = par.sample_rate;
            if self.rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.nb_channels = par.ch_layout.nb_channels;
            if self.nb_channels <= 0 || self.nb_channels > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.mode = match self.rate {
                8000 => 0,
                16000 => 1,
                32000 => 2,
                _ => 2,
            };
            self.frames_per_packet = 64;
            self.frame_size = (NB_FRAME_SIZE as i32) << self.mode;
        }

        if par.codec_tag == u32::from_le_bytes(*b"SPXN") {
            if par.extradata.is_empty() || par.extradata.len() < 47 {
                return Err(AVERROR_INVALIDDATA);
            }
            let quality = par.extradata[37] as usize;
            if quality > 10 {
                return Err(AVERROR_PATCHWELCOME);
            }
            self.pkt_size = [5, 10, 15, 20, 20, 28, 28, 38, 38, 46, 62][quality];
            self.mode = 0;
            self.nb_channels = 1;
            self.rate = par.sample_rate;
            if self.rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.frames_per_packet = 1;
            self.frame_size = NB_FRAME_SIZE as i32;
        }

        self.decoder_init()
    }
}

// ---------------------------------------------------------------------------
// Frame decode (speex_decode_frame)
// ---------------------------------------------------------------------------

fn speex_decode_stereo(data: &mut [f32], frame_size: usize, stereo: &mut StereoState) {
    let balance = stereo.balance;
    let e_ratio = stereo.e_ratio;

    let e_right = 1.0 / (e_ratio * (1.0 + balance)).sqrt();
    let e_left = balance.sqrt() * e_right;

    for i in (0..frame_size).rev() {
        let tmp = data[i];
        stereo.smooth_left = stereo.smooth_left * 0.98 + e_left * 0.02;
        stereo.smooth_right = stereo.smooth_right * 0.98 + e_right * 0.02;
        data[2 * i] = stereo.smooth_left * tmp;
        data[2 * i + 1] = stereo.smooth_right * tmp;
    }
}

impl SpeexContext {
    fn decode_packet(&mut self, data: &[u8], pts: i64) -> Result<AVFrame, i32> {
        let mut buf_size = data.len();
        if self.pkt_size != 0 && data.len() == 62 {
            // C trusts the (padded) packet to hold pkt_size bytes; clamp to
            // the real slice - the checked bit reader zero-fills the rest.
            buf_size = (self.pkt_size as usize).min(data.len());
        }
        let mut gb = GetBitContext::init_get_bits(&data[..buf_size]);

        let frame_size = self.frame_size;
        let channels = self.nb_channels.max(1) as usize;
        let total = (i64::from(frame_size) * i64::from(self.frames_per_packet) + 3) & !3;
        if total > i64::from(i32::MAX) || total < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let total = total as usize;
        let mut buf = vec![0f32; total * channels];
        let mut frames = self.frames_per_packet;

        let mut i = 0i32;
        while i < self.frames_per_packet {
            let off = i as usize * frame_size as usize;
            self.decode_mode(
                self.mode as usize,
                &mut gb,
                &mut buf[off..],
                self.frames_per_packet - i,
            )?;
            if channels == 2 {
                speex_decode_stereo(&mut buf[off..], frame_size as usize, &mut self.stereo);
            }
            if gb.bits_left() < 5 || gb.show_bits(5) == 15 {
                frames = i + 1;
                break;
            }
            i += 1;
        }

        // s->fdsp->vector_fmul_scalar(dst, dst, scale, aligned_nb_samples * channels)
        let scale = 1.0f32 / 32768.0;
        for v in buf.iter_mut().take(total * channels) {
            *v *= scale;
        }

        let nb_samples = frame_size * frames;
        let bytes: Vec<u8> = buf[..nb_samples as usize * channels]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLT;
        frame.nb_samples = nb_samples;
        frame.channels = self.nb_channels;
        frame.channel_layout = 0;
        frame.sample_rate = self.rate;
        frame.pts = pts;
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(frame)
    }
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// Speex decoder (`speexdec.c`).
pub struct SpeexDecoder {
    ctx: SpeexContext,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SpeexDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeexDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: SpeexContext::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// Sample rate the identification header selected.
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.ctx.rate
    }

    /// Number of channels (1 or 2).
    #[must_use]
    pub fn channels(&self) -> i32 {
        self.ctx.nb_channels
    }

    /// Samples per frame per channel.
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.ctx.frame_size
    }
}

impl Decoder for SpeexDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.ctx = SpeexContext::default();
        self.ctx.init(par)?;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let frame = self.ctx.decode_packet(pkt.data(), pkt.pts)?;
                self.queue.push_back(frame);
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SPEEX
    }

    fn name(&self) -> &'static str {
        "speex"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ident_header() -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(b"Speex   ");
        h.extend_from_slice(&[0u8; 20]);
        for v in [1i32, 80, 16000, 1, 4, 1, 27800, 320, 0, 1, 0, 0, 0] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h
    }

    #[test]
    fn extradata_parse_roundtrip() {
        let mut c = SpeexContext::default();
        c.parse_extradata(&ident_header()).unwrap();
        assert_eq!(c.rate, 16000);
        assert_eq!(c.mode, 1);
        assert_eq!(c.nb_channels, 1);
        assert_eq!(c.frame_size, 320);
        assert_eq!(c.frames_per_packet, 1);
    }

    #[test]
    fn extradata_parse_rejects_bad_fields() {
        let mut h = ident_header();
        h[44..48].copy_from_slice(&3i32.to_le_bytes()); // bitstream version
        let mut c = SpeexContext::default();
        assert_eq!(c.parse_extradata(&h).unwrap_err(), AVERROR_INVALIDDATA);

        let mut h = ident_header();
        h[48..52].copy_from_slice(&3i32.to_le_bytes()); // channels
        let mut c = SpeexContext::default();
        assert_eq!(c.parse_extradata(&h).unwrap_err(), AVERROR_INVALIDDATA);

        let mut h = ident_header();
        h[64..68].copy_from_slice(&65i32.to_le_bytes()); // frames per packet
        let mut c = SpeexContext::default();
        assert_eq!(c.parse_extradata(&h).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn short_extradata_after_magic_is_invalid_not_panic() {
        let mut c = SpeexContext::default();
        assert_eq!(
            c.parse_extradata(b"Speex   ").unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn flt_to_s16_conversion() {
        assert_eq!(flt_to_s16(0.0), 0);
        assert_eq!(flt_to_s16(1.0), 32767);
        assert_eq!(flt_to_s16(-1.0), -32768);
        assert_eq!(flt_to_s16(0.5), 16384);
        assert_eq!(flt_to_s16(2.0), 32767);
        assert_eq!(flt_to_s16(-2.0), -32768);
        assert_eq!(flt_to_s16(f32::NAN), -32768);
    }

    fn pack_bits(bits: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cur = 0u8;
        let mut n = 0;
        for ch in bits.chars().filter(|c| *c == '0' || *c == '1') {
            cur = (cur << 1) | u8::from(ch == '1');
            n += 1;
            if n == 8 {
                out.push(cur);
                cur = 0;
                n = 0;
            }
        }
        if n > 0 {
            out.push(cur << (8 - n));
        }
        out
    }

    fn fresh_stereo() -> StereoState {
        StereoState {
            balance: 1.0,
            e_ratio: 0.5,
            smooth_left: 1.0,
            smooth_right: 1.0,
        }
    }

    #[test]
    fn inband_stereo_request_updates_balance_and_ratio() {
        // id=9 (1001), sign=1 (-), 5-bit exponent=4, e_ratio index=2 (10)
        let bytes = pack_bits("1001 1 00100 10");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut stereo = fresh_stereo();
        speex_inband_handler(&mut gb, &mut stereo).unwrap();
        let want = ((-1.0f64).exp()) as f32;
        assert_eq!(stereo.balance.to_bits(), want.to_bits());
        assert_eq!(stereo.e_ratio, T::E_RATIO_QUANT[2]);
        assert_eq!(gb.get_bits_count(), 12);
    }

    #[test]
    fn inband_other_requests_advance_by_id_class() {
        // id=3 -> advance 4 bits
        let bytes = pack_bits("0011 1010");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut stereo = fresh_stereo();
        speex_inband_handler(&mut gb, &mut stereo).unwrap();
        assert_eq!(gb.get_bits_count(), 8);
        assert_eq!(stereo.balance, 1.0);

        // id=0 -> advance 1 bit; id=9 is stereo; id=15 -> advance 64 bits
        let bytes = pack_bits(&format!("{}0{}", "1111", "0".repeat(64)));
        let mut gb = GetBitContext::init_get_bits(&bytes);
        speex_inband_handler(&mut gb, &mut stereo).unwrap();
        assert_eq!(gb.get_bits_count(), 68);
    }

    #[test]
    fn user_handler_skips_requested_bytes() {
        // req_size=2 -> 4 + 5 + 16 bits consumed
        let bytes = pack_bits("0010 00000 0000000000000000");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        speex_default_user_handler(&mut gb);
        assert_eq!(gb.get_bits_count(), 25);
    }

    #[test]
    fn magic_can_appear_at_nonzero_offset() {
        let mut data = vec![0xAAu8; 13];
        data.extend_from_slice(&ident_header());
        let mut c = SpeexContext::default();
        c.parse_extradata(&data).unwrap();
        assert_eq!(c.rate, 16000);
    }

    #[test]
    fn spxn_tag_uses_fixed_packet_size_table() {
        let mut extra = vec![0u8; 60];
        extra[37] = 8; // quality
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
        par.codec_tag = u32::from_le_bytes(*b"SPXN");
        par.extradata = extra;
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 1;

        let mut c = SpeexContext::default();
        c.init(&par).unwrap();
        assert_eq!(c.pkt_size, 38);
        assert_eq!(c.mode, 0);
        assert_eq!(c.frame_size, 160);
        assert_eq!(c.frames_per_packet, 1);
        assert_eq!(c.nb_channels, 1);
    }

    #[test]
    fn spxn_tag_rejects_bad_quality_and_short_extradata() {
        let mut extra = vec![0u8; 60];
        extra[37] = 11;
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
        par.codec_tag = u32::from_le_bytes(*b"SPXN");
        par.extradata = extra;
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 1;
        let mut c = SpeexContext::default();
        assert_eq!(c.init(&par).unwrap_err(), AVERROR_PATCHWELCOME);

        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
        par.codec_tag = u32::from_le_bytes(*b"SPXN");
        par.extradata = vec![0u8; 46];
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 1;
        let mut c = SpeexContext::default();
        assert_eq!(c.init(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn null_mode_packet_produces_comfort_noise_frame() {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
        par.extradata = ident_header();
        par.sample_rate = 16000;
        par.ch_layout.nb_channels = 1;

        let mut d = SpeexDecoder::new();
        d.open(&par).unwrap();
        // First 5 bits all zero: narrowband null submode, then wideband null.
        d.send_packet(Some(&AVPacket::new(&[0u8; 40]))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 320);
        assert_eq!(f.channels, 1);
        let data = f.plane(0);
        assert!(data
            .chunks_exact(4)
            .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0x7fff_ffff != 0));
    }
}
