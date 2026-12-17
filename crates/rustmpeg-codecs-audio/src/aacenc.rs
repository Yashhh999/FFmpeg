//! Native AAC-LC encoder - literal port of FFmpeg release/9.1
//! `libavcodec/aacenc.c` (default low-complexity path with the NMR
//! scalefactor coder).
//!
//! Supported surface (mirrors the C):
//! * profiles: AAC-LC and MPEG-2 AAC-LC
//! * channel layouts: mono and stereo (without PCE); other layouts return
//!   `AVERROR(EINVAL)` like the C does for unknown layouts
//! * options: `aac_ms` (-1/0/1), `aac_is`, `aac_pns`, `aac_tns`,
//!   `aac_nmr_speed`; `aac_coder` other than the NMR trellis, `aac_rc=abr`
//!   and forced PCE are rejected with `AVERROR(ENOSYS)` (documented limits).
//!
//! Bitstream: raw AAC access units; [`adts_header`] produces the 7-byte ADTS
//! header exactly as `libavformat/adtsenc.c` does.

use crate::aacenc_coder::{
    codebook_trellis_rate, quantize_and_encode_band, set_special_band_scalefactors, QuantCtx,
};
use crate::aacenc_mdct::Mdct;
use crate::aacenc_psy::{EncConfig, FFPsyWindowInfo, FFPsyContext};
use crate::aacenc_tables as tab;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AV_NOPTS_VALUE};

pub type Result<T> = std::result::Result<T, i32>;

pub const AVERROR_EINVAL: i32 = -22;
pub const AVERROR_ENOMEM: i32 = -12;
pub const AVERROR_ENOSYS: i32 = -38;

pub const CLIP_AVOIDANCE_FACTOR: f32 = 0.95;

pub const TNS_MAX_ORDER: usize = 20;
pub const MAX_LPC_ORDER: usize = 32;
pub const SCALE_MAX_POS: i32 = 255;
pub const SCALE_MAX_DIFF: i32 = 60;
pub const SCALE_DIFF_ZERO: i32 = 60;
pub const SCALE_ONE_POS: i32 = 140;
pub const SCALE_DIV_512: i32 = 36;
pub const POW_SF2_ZERO: i32 = 200;
pub const NOISE_PRE: i32 = 256;
pub const NOISE_PRE_BITS: i32 = 9;
pub const NOISE_OFFSET: i32 = 90;
pub const AAC_MAX_CHANNELS: usize = 16;
pub const CB_TOT: usize = 12;
pub const CB_TOT_ALL: usize = 15;

/* Raw data block types (aac.h). */
pub const TYPE_SCE: i32 = 0;
pub const TYPE_CPE: i32 = 1;
pub const TYPE_CCE: i32 = 2;
pub const TYPE_LFE: i32 = 3;
pub const TYPE_DSE: i32 = 4;
pub const TYPE_PCE: i32 = 5;
pub const TYPE_FIL: i32 = 6;
pub const TYPE_END: i32 = 7;

/* Window sequences. */
pub const ONLY_LONG_SEQUENCE: i32 = 0;
pub const LONG_START_SEQUENCE: i32 = 1;
pub const EIGHT_SHORT_SEQUENCE: i32 = 2;
pub const LONG_STOP_SEQUENCE: i32 = 3;

/* Band types. */
pub const ZERO_BT: u8 = 0;
pub const FIRST_PAIR_BT: u8 = 5;
pub const ESC_BT: u8 = 11;
pub const RESERVED_BT: u8 = 12;
pub const NOISE_BT: u8 = 13;
pub const INTENSITY_BT2: u8 = 14;
pub const INTENSITY_BT: u8 = 15;

pub const AV_PROFILE_AAC_LOW: i32 = 1;
pub const AV_PROFILE_MPEG2_AAC_LOW: i32 = 128;

pub const ROUND_STANDARD: f32 = 0.4054;
pub const ROUND_TO_ZERO: f32 = 0.1054;
pub const C_QUANT: f32 = 0.4054;

pub const AAC_CODER_TWOLOOP: i32 = 0;
pub const AAC_CODER_FAST: i32 = 1;
pub const AAC_CODER_NMR: i32 = 2;

/// `LIBAVCODEC_IDENT` of the ported release (`Lavc` + version 63.24.100).
pub const LIBAVCODEC_IDENT: &str = "Lavc63.24.100";

/// `aac_cb_range[]` (aacenctab.h)
pub const AAC_CB_RANGE: [u8; 12] = [0, 3, 3, 3, 3, 9, 9, 8, 8, 13, 13, 17];
/// `aac_cb_maxval[]` (aacenctab.h)
pub const AAC_CB_MAXVAL: [u8; 12] = [0, 1, 1, 2, 2, 4, 4, 7, 7, 12, 12, 16];
/// `aac_maxval_cb[]` (aacenctab.h)
pub const AAC_MAXVAL_CB: [u8; 14] = [0, 1, 3, 5, 5, 7, 7, 7, 9, 9, 9, 9, 9, 11];
/// `aac_cb_out_map[]`
pub const AAC_CB_OUT_MAP: [u8; CB_TOT_ALL] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15];
/// `aac_cb_in_map[]`
pub const AAC_CB_IN_MAP: [u8; CB_TOT_ALL + 1] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 12, 13, 14];
/// `run_value_bits_long[]`
pub const RUN_VALUE_BITS_LONG: [u8; 64] = [
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 15,
];
/// `run_value_bits_short[]`
pub const RUN_VALUE_BITS_SHORT: [u8; 16] = [3, 3, 3, 3, 3, 3, 3, 6, 6, 6, 6, 6, 6, 6, 6, 9];
/// `tns_min_sfb_long[]`
pub const TNS_MIN_SFB_LONG: [u8; 16] = [12, 13, 15, 16, 17, 20, 25, 26, 24, 28, 30, 31, 31, 31, 31, 31];
/// `tns_min_sfb_short[]`
pub const TNS_MIN_SFB_SHORT: [u8; 16] = [2, 2, 2, 3, 3, 4, 6, 6, 8, 10, 10, 12, 12, 12, 12, 12];

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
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
#[inline]
pub fn av_clip_uint8(a: i32) -> u8 {
    if a < 0 { 0 } else if a > 255 { 255 } else { a as u8 }
}
#[inline]
pub fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    // C: if (a & ~((1 << p) - 1)) return -a >> 31 & ((1 << p) - 1); else return a;
    if a & !((1 << p) - 1) != 0 {
        (-a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}
#[inline]
pub fn av_log2(v: i32) -> i32 {
    // C av_log2(0) == 0 (no bits set); otherwise index of the highest set bit.
    if v != 0 {
        31 - (v as u32).leading_zeros() as i32
    } else {
        0
    }
}
/// `pos_pow34()`: sqrtf(a * sqrtf(a)).
#[inline]
pub fn pos_pow34(a: f32) -> f32 {
    (a * a.sqrt()).sqrt()
}
/// `quant()`: 3GPP TS26.403 5.6.2 scalefactor determination.
#[inline]
pub fn quant(coef: f32, q: f32, rounding: f32) -> i32 {
    let a = coef * q;
    ((a * a.sqrt()).sqrt() + rounding) as i32
}

/// `av_floor_log2`-free helper: `2^n` as float.
#[inline]
pub fn exp2f_like(n: i32) -> f32 {
    f32::from_bits(((127 + n) as u32) << 23)
}

/* ------------------------------------------------------------------ */
/* Structures                                                          */
/* ------------------------------------------------------------------ */

#[derive(Clone, Copy, Default)]
pub struct Pulse {
    pub num_pulse: i32,
    pub start: i32,
    pub pos: [i32; 4],
    pub amp: [i32; 4],
}

#[derive(Clone)]
pub struct Ics {
    pub max_sfb: u8,
    pub window_sequence: [i32; 2],
    pub use_kb_window: [u8; 2],
    pub group_len: [u8; 8],
    pub swb_offset: &'static [u16],
    pub swb_sizes: &'static [u8],
    pub num_swb: i32,
    pub num_windows: i32,
    pub tns_max_bands: i32,
    pub window_clipping: [u8; 8],
    pub clip_avoidance_factor: f32,
}

impl Default for Ics {
    fn default() -> Self {
        Self {
            max_sfb: 0,
            window_sequence: [0; 2],
            use_kb_window: [0; 2],
            group_len: [0; 8],
            swb_offset: &[],
            swb_sizes: &[],
            num_swb: 0,
            num_windows: 0,
            tns_max_bands: 0,
            window_clipping: [0; 8],
            clip_avoidance_factor: 0.0,
        }
    }
}

#[derive(Clone)]
pub struct Tns {
    pub present: i32,
    pub n_filt: [i32; 8],
    pub length: [[i32; 4]; 8],
    pub direction: [[i32; 4]; 8],
    pub order: [[i32; 4]; 8],
    pub coef_idx: [[[i32; TNS_MAX_ORDER]; 4]; 8],
    pub coef: [[[f32; TNS_MAX_ORDER]; 4]; 8],
}

impl Default for Tns {
    fn default() -> Self {
        Self {
            present: 0,
            n_filt: [0; 8],
            length: [[0; 4]; 8],
            direction: [[0; 4]; 8],
            order: [[0; 4]; 8],
            coef_idx: [[[0; TNS_MAX_ORDER]; 4]; 8],
            coef: [[[0.0; TNS_MAX_ORDER]; 4]; 8],
        }
    }
}

#[derive(Clone)]
pub struct Sce {
    pub ics: Ics,
    pub tns: Tns,
    pub pulse: Pulse,
    pub band_type: [u8; 128],
    pub band_alt: [u8; 128],
    pub sf_idx: [i32; 128],
    pub zeroes: [u8; 128],
    pub can_pns: [u8; 128],
    pub is_ener: [f32; 128],
    pub pns_ener: [f32; 128],
    pub pcoeffs: [f32; 1024],
    pub coeffs: [f32; 1024],
    pub ret_buf: [f32; 2048],
}

impl Default for Sce {
    fn default() -> Self {
        Self {
            ics: Ics::default(),
            tns: Tns::default(),
            pulse: Pulse::default(),
            band_type: [0; 128],
            band_alt: [0; 128],
            sf_idx: [0; 128],
            zeroes: [0; 128],
            can_pns: [0; 128],
            is_ener: [0.0; 128],
            pns_ener: [0.0; 128],
            pcoeffs: [0.0; 1024],
            coeffs: [0.0; 1024],
            ret_buf: [0.0; 2048],
        }
    }
}

#[derive(Clone)]
pub struct Cpe {
    pub common_window: i32,
    pub ms_mode: i32,
    pub is_mode: u8,
    pub ms_mask: [u8; 128],
    pub is_mask: [u8; 128],
    pub ch: [Sce; 2],
}

impl Default for Cpe {
    fn default() -> Self {
        Self {
            common_window: 0,
            ms_mode: 0,
            is_mode: 0,
            ms_mask: [0; 128],
            is_mask: [0; 128],
            ch: [Sce::default(), Sce::default()],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct AacEncOptions {
    pub coder: i32,
    pub pns: i32,
    pub tns: i32,
    pub pce: i32,
    pub mid_side: i32,
    pub intensity_stereo: i32,
    pub nmr_speed: i32,
    pub allow_71wide: i32,
    pub rc: i32,
}

impl AacEncOptions {
    pub fn defaults() -> Self {
        Self {
            coder: AAC_CODER_NMR,
            pns: 1,
            tns: 1,
            pce: 0,
            mid_side: -1,
            intensity_stereo: 1,
            nmr_speed: 0,
            allow_71wide: 0,
            rc: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct AudioFrame {
    pub duration: i32,
    pub pts: i64,
}

/// Port of `AudioFrameQueue` (libavcodec/audio_frame_queue.c).
#[derive(Default)]
pub struct AudioFrameQueue {
    pub frames: Vec<AudioFrame>,
    pub remaining_delay: i32,
    pub remaining_samples: i32,
    pub output_delay: i32,
}

impl AudioFrameQueue {
    pub fn init(&mut self, initial_padding: i32) {
        self.frames.clear();
        self.remaining_delay = initial_padding;
        self.remaining_samples = initial_padding;
        self.output_delay = initial_padding;
    }

    /// `ff_af_queue_add()`; skip-sample side data is not produced by the
    /// small-last-frame path (C only trims when the side data is present).
    pub fn add(&mut self, nb_samples: i32, pts: i64) {
        let mut duration = nb_samples;
        duration += self.remaining_delay;
        let pts = if pts != AV_NOPTS_VALUE {
            pts - self.remaining_delay as i64
        } else {
            AV_NOPTS_VALUE
        };
        self.remaining_delay = 0;
        self.remaining_samples += nb_samples;
        self.frames.push(AudioFrame { duration, pts });
    }

    /// `ff_af_queue_remove()`: returns (removed_samples, discard_padding).
    pub fn remove(&mut self, nb_samples: i32) -> (i32, i32) {
        let frame_size = nb_samples;
        let mut nb_samples = nb_samples;
        let mut removed_samples = 0;
        let mut i = 0usize;
        while nb_samples != 0 && i < self.frames.len() {
            let n = std::cmp::min(self.frames[i].duration, nb_samples);
            self.frames[i].duration -= n;
            nb_samples -= n;
            removed_samples += n;
            if self.frames[i].pts != AV_NOPTS_VALUE {
                self.frames[i].pts += n as i64;
            }
            i += 1;
        }
        self.remaining_samples -= removed_samples;
        if i != 0 && self.frames[i - 1].duration != 0 {
            i -= 1;
        }
        self.frames.drain(..i);
        let discard_padding = frame_size - removed_samples;
        if self.output_delay > 0 || discard_padding > 0 {
            if self.output_delay != 0 {
                self.output_delay -= removed_samples;
                self.output_delay = std::cmp::max(self.output_delay, 0);
            }
        }
        (removed_samples, discard_padding)
    }

    pub fn has_samples(&self) -> bool {
        self.remaining_samples != 0 || !self.frames.is_empty()
    }
}

/// Per-band quantize cost cache (`AACQuantizeBandCostCacheEntry`).
#[derive(Clone, Copy, Default)]
pub struct QuantizeBandCostCacheEntry {
    pub rd: f32,
    pub energy: f32,
    pub bits: i32,
    pub cb: u8,
    pub rtz: u8,
    pub generation: u16,
}

pub use crate::aacenc_coder::AacNmrCurves;

/// Port of `AACEncContext` (fields the encoder path uses).
pub struct AacEncoder {
    pub options: AacEncOptions,
    pub pb: PutBitContext,
    pub mdct1024: Mdct,
    pub mdct128: Mdct,
    pub samplerate_index: i32,
    pub channels: i32,
    pub bandwidth: i32,
    pub profile: i32,
    pub needs_pce: i32,
    pub reorder_map: [u8; AAC_MAX_CHANNELS],
    pub chan_map: [u8; 16],
    pub cpe: Vec<Cpe>,
    pub psy: FFPsyContext,
    pub cur_channel: i32,
    pub cur_type: i32,
    pub random_state: i32,
    pub lambda: f32,
    pub last_frame_pb_count: i32,
    pub lambda_sum: f32,
    pub lambda_count: i32,
    pub qcoefs: [i32; 96],
    pub scoefs: [f32; 1024],
    pub quantize_band_cost_cache_generation: u16,
    pub quantize_band_cost_cache: Box<[[QuantizeBandCostCacheEntry; 128]; 256]>,
    pub lpc: crate::aacenc_tns::LpcContext,
    pub nmr: Option<Box<AacNmrCurves>>,
    pub planar_samples: Vec<Vec<f32>>,
    pub cfg: EncConfig,
    pub afq: AudioFrameQueue,
    /// packets produced and not yet received
    pub pkt_queue: std::collections::VecDeque<AVPacket>,
    /// frames submitted and not yet encoded (send/receive model)
    pub frame_queue: std::collections::VecDeque<Vec<Vec<f32>>>,
    pub draining: bool,
    pub draining_done: bool,
    pub flushed_pkt: bool,
    pub last_pkt: Option<AVPacket>,
    pub opened: bool,
}

impl Default for AacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AacEncoder {
    pub fn new() -> Self {
        // Options are applied before open(); the MDCTs are built at open.
        Self {
            options: AacEncOptions::defaults(),
            pb: PutBitContext::new(),
            mdct1024: Mdct::new(1024, 32768.0),
            mdct128: Mdct::new(128, 32768.0),
            samplerate_index: 0,
            channels: 0,
            bandwidth: 0,
            profile: 0,
            needs_pce: 0,
            reorder_map: [0; AAC_MAX_CHANNELS],
            chan_map: [0; 16],
            cpe: Vec::new(),
            psy: FFPsyContext::new(
                EncConfig::default(),
                &[],
                &[],
                0,
                0,
                &[],
                0,
            ),
            cur_channel: 0,
            cur_type: 0,
            random_state: 0x1f2e_3d4c,
            lambda: 120.0,
            last_frame_pb_count: 0,
            lambda_sum: 0.0,
            lambda_count: 0,
            qcoefs: [0; 96],
            scoefs: [0.0; 1024],
            quantize_band_cost_cache_generation: 0,
            quantize_band_cost_cache: Box::new([[QuantizeBandCostCacheEntry::default(); 128]; 256]),
            lpc: crate::aacenc_tns::LpcContext::new(2048, TNS_MAX_ORDER),
            nmr: Some(Box::default()),
            planar_samples: Vec::new(),
            cfg: EncConfig::default(),
            afq: AudioFrameQueue::default(),
            pkt_queue: std::collections::VecDeque::new(),
            frame_queue: std::collections::VecDeque::new(),
            draining: false,
            draining_done: false,
            flushed_pkt: false,
            last_pkt: None,
            opened: false,
        }
    }

    /// Apply an encoder option by name (`av_opt_set` on the private class).
    pub fn set_option(&mut self, name: &str, value: &str) -> Result<()> {
        let v: i64 = value.parse().map_err(|_| AVERROR_EINVAL)?;
        match name {
            "aac_coder" => self.options.coder = v as i32,
            "aac_ms" => self.options.mid_side = v as i32,
            "aac_is" => self.options.intensity_stereo = v as i32,
            "aac_pns" => self.options.pns = v as i32,
            "aac_tns" => self.options.tns = v as i32,
            "aac_pce" => self.options.pce = v as i32,
            "aac_rc" => self.options.rc = v as i32,
            "aac_nmr_speed" => self.options.nmr_speed = v as i32,
            "aac_allow_71wide" => self.options.allow_71wide = v as i32,
            _ => return Err(AVERROR_EINVAL),
        }
        Ok(())
    }

    /// `aac_encode_init()`.
    pub fn init(&mut self, cfg: EncConfig, profile: i32) -> Result<()> {
        let options = self.options;

        // Coder limitations: only the NMR trellis is ported.
        if options.coder != AAC_CODER_NMR {
            return Err(AVERROR_ENOSYS);
        }
        if options.rc == 1 {
            return Err(AVERROR_ENOSYS);
        }
        if options.pce != 0 {
            return Err(AVERROR_ENOSYS);
        }

        self.cfg = cfg;
        let channels = cfg.channels;
        self.channels = channels;

        // Channel map (only the non-PCE mono/stereo entries are supported).
        let (chan_map, reorder_map): (&[u8], &[u8]) = match channels {
            1 => (&[1, TYPE_SCE as u8], &[0]),
            2 => (&[1, TYPE_CPE as u8], &[0, 1]),
            _ => return Err(AVERROR_EINVAL),
        };
        self.chan_map = [0; 16];
        self.chan_map[..chan_map.len()].copy_from_slice(chan_map);
        self.reorder_map = [0; AAC_MAX_CHANNELS];
        self.reorder_map[..reorder_map.len()].copy_from_slice(reorder_map);
        self.needs_pce = 0;

        let mut bit_rate = cfg.bit_rate;
        if bit_rate == 0 {
            for i in 1..=self.chan_map[0] as usize {
                bit_rate += match self.chan_map[i] as i32 {
                    TYPE_CPE => 128000,
                    TYPE_LFE => 16000,
                    _ => 69000,
                };
            }
        }

        // Samplerate
        let mut sri = None;
        for (i, &r) in tab::MPEG4_SAMPLE_RATES.iter().enumerate() {
            if cfg.sample_rate == r {
                sri = Some(i as i32);
                break;
            }
        }
        self.samplerate_index = sri.ok_or(AVERROR_EINVAL)?;

        // Bitrate limiting
        bit_rate = std::cmp::min(
            ((6144 * channels) as f64 / 1024.0 * cfg.sample_rate as f64) as i64,
            bit_rate,
        );
        self.cfg.bit_rate = bit_rate;

        // Profile and option setting
        self.profile = if profile == -99 /* AV_PROFILE_UNKNOWN */ {
            AV_PROFILE_AAC_LOW
        } else {
            profile
        };
        if self.profile != AV_PROFILE_AAC_LOW && self.profile != AV_PROFILE_MPEG2_AAC_LOW {
            return Err(AVERROR_EINVAL);
        }
        if self.profile == AV_PROFILE_MPEG2_AAC_LOW {
            self.profile = AV_PROFILE_AAC_LOW;
        }

        // M/S introduces horrible artifacts with multichannel files
        if channels > 3 {
            self.options.mid_side = 0;
        }

        // Coding bandwidth, fixed at init time
        let mut frame_br: i32 = if cfg.flags_qscale {
            if options.coder == AAC_CODER_NMR {
                // nd-target VBR: expected per-channel rate from the quality ladder
                let q = if cfg.global_quality > 0 {
                    cfg.global_quality as f32 / 118.0
                } else {
                    1.0
                };
                (66000.0 * q.powf(0.29)) as i32
            } else {
                (bit_rate as f32 / 2.0 * (self.lambda / 120.0) * 1.5) as i32
            }
        } else {
            (bit_rate / channels as i64) as i32
        };

        if options.coder == AAC_CODER_NMR && frame_br >= 24000 {
            const RATES: [i32; 6] = [24000, 32000, 48000, 64000, 96000, 192000];
            const BWS: [i32; 6] = [14000, 14000, 15000, 16000, 19500, 22000];
            let mut bw_i = 0usize;
            while bw_i < RATES.len() - 2 && frame_br > RATES[bw_i + 1] {
                bw_i += 1;
            }
            self.bandwidth = BWS[bw_i]
                + (BWS[bw_i + 1] - BWS[bw_i]) * (frame_br - RATES[bw_i]) / (RATES[bw_i + 1] - RATES[bw_i]);
            self.bandwidth = std::cmp::min(
                std::cmp::min(self.bandwidth, 22000),
                cfg.sample_rate / 2,
            );
        } else {
            if options.pns != 0 || options.intensity_stereo != 0 {
                frame_br = (frame_br as f32 * 1.15) as i32;
            }
            self.bandwidth = std::cmp::max(
                3000,
                crate::aacenc_psy::aac_cutoff_from_bitrate(frame_br as i64, 1, cfg.sample_rate),
            );
            self.bandwidth = std::cmp::min(std::cmp::max(self.bandwidth, 8000), cfg.sample_rate / 2);
        }

        atrace!(
            "INITBW {} {} {} {} {}\n",
            self.bandwidth, self.cfg.bit_rate as i32, cfg.sample_rate, channels,
            self.samplerate_index
        );

        // ff_psy_init + psy_3gpp_init
        let mut psy_cfg = self.cfg;
        psy_cfg.cutoff = 0;
        let long = tab::SWB_SIZE_1024[self.samplerate_index as usize];
        let short = tab::SWB_SIZE_128[self.samplerate_index as usize];
        let mut group_map = [0u8; 16];
        for i in 0..self.chan_map[0] as usize {
            group_map[i] = (self.chan_map[i + 1] as i32 == TYPE_CPE) as u8;
        }
        self.psy = FFPsyContext::new(
            psy_cfg,
            long,
            short,
            tab::NUM_SWB_1024[self.samplerate_index as usize] as i32,
            tab::NUM_SWB_128[self.samplerate_index as usize] as i32,
            &group_map[..self.chan_map[0] as usize],
            self.bandwidth,
        );
        self.psy.unbounded_pe = cfg.flags_qscale && options.coder == AAC_CODER_NMR;

        // alloc_buffers
        self.cpe = vec![Cpe::default(); self.chan_map[0] as usize];
        self.planar_samples = vec![vec![0.0f32; 3 * 1024]; channels as usize];
        if options.coder == AAC_CODER_NMR && self.nmr.is_none() {
            self.nmr = Some(Box::default());
        }

        self.random_state = 0x1f2e_3d4c;
        self.lambda = if cfg.global_quality > 0 { cfg.global_quality as f32 } else { 120.0 };
        self.last_frame_pb_count = 0;
        self.afq.init(1024);
        self.opened = true;
        Ok(())
    }
}

/* ------------------------------------------------------------------ */
/* Bitstream primitives                                                */
/* ------------------------------------------------------------------ */

#[inline]
pub fn put_sbits(pb: &mut PutBitContext, n: i32, value: i32) {
    pb.put_bits(n, (value as u32 & ((1u32 << n) - 1)) as u64);
}

/// `ff_put_string(pb, str, terminate_string)`.
pub fn put_string(pb: &mut PutBitContext, s: &str, terminate: bool) {
    for &b in s.as_bytes() {
        pb.put_bits(8, b as u64);
    }
    if terminate {
        pb.put_bits(8, 0);
    }
}

/// `put_ics_info()`.
pub fn put_ics_info(s: &mut AacEncoder, info: &Ics) {
    s.pb.put_bits(1, 0); // ics_reserved bit
    s.pb.put_bits(2, info.window_sequence[0] as u64);
    s.pb.put_bits(1, info.use_kb_window[0] as u64);
    if info.window_sequence[0] != EIGHT_SHORT_SEQUENCE {
        s.pb.put_bits(6, info.max_sfb as u64);
        s.pb.put_bits(1, 0); // No predictor present
    } else {
        s.pb.put_bits(4, info.max_sfb as u64);
        for w in 1..8 {
            s.pb.put_bits(1, (info.group_len[w] == 0) as u64);
        }
    }
}

/// `encode_ms_info()`: 4.6.8.1 Joint Coding - M/S Stereo.
pub fn encode_ms_info(pb: &mut PutBitContext, cpe: &Cpe) {
    pb.put_bits(2, cpe.ms_mode as u64);
    if cpe.ms_mode == 1 {
        let mut w = 0usize;
        while w < cpe.ch[0].ics.num_windows as usize {
            for i in 0..cpe.ch[0].ics.max_sfb as usize {
                pb.put_bits(1, cpe.ms_mask[w * 16 + i] as u64);
            }
            w += cpe.ch[0].ics.group_len[w] as usize;
        }
    }
}

/// `adjust_frame_information()`.
pub fn adjust_frame_information(cpe: &mut Cpe, chans: usize) {
    for ch in 0..chans {
        let ics = &cpe.ch[ch].ics;
        let mut maxsfb = 0i32;
        cpe.ch[ch].pulse.num_pulse = 0;
        let mut w = 0usize;
        while w < ics.num_windows as usize {
            let gl = ics.group_len[w] as usize;
            let mut cmaxsfb = ics.num_swb;
            while cmaxsfb > 0 && cpe.ch[ch].zeroes[w * 16 + cmaxsfb as usize - 1] != 0 {
                cmaxsfb -= 1;
            }
            maxsfb = std::cmp::max(maxsfb, cmaxsfb);
            w += gl;
        }
        let ics = &mut cpe.ch[ch].ics;
        ics.max_sfb = maxsfb as u8;

        // adjust zero bands for window groups
        let num_windows = ics.num_windows as usize;
        let group_len = ics.group_len;
        let max_sfb = ics.max_sfb as usize;
        let mut w = 0usize;
        while w < num_windows {
            for g in 0..max_sfb {
                let mut i = 1u8;
                for w2 in w..w + group_len[w] as usize {
                    if cpe.ch[ch].zeroes[w2 * 16 + g] == 0 {
                        i = 0;
                        break;
                    }
                }
                cpe.ch[ch].zeroes[w * 16 + g] = i;
            }
            w += group_len[w] as usize;
        }
    }

    if chans > 1 && cpe.common_window != 0 {
        let ics0_max = cpe.ch[0].ics.max_sfb;
        let ics1_max = cpe.ch[1].ics.max_sfb;
        cpe.ch[0].ics.max_sfb = std::cmp::max(ics0_max, ics1_max);
        cpe.ch[1].ics.max_sfb = cpe.ch[0].ics.max_sfb;
        let mut msc = 0;
        let max_sfb = cpe.ch[0].ics.max_sfb as usize;
        let num_windows = cpe.ch[0].ics.num_windows as usize;
        let mut w = 0usize;
        while w < num_windows * 16 {
            for i in 0..max_sfb {
                if cpe.ms_mask[w + i] != 0 {
                    msc += 1;
                }
            }
            w += 16;
        }
        if msc == 0 || cpe.ch[0].ics.max_sfb == 0 {
            cpe.ms_mode = 0;
        } else {
            cpe.ms_mode = if msc < cpe.ch[0].ics.max_sfb as i32 * cpe.ch[0].ics.num_windows {
                1
            } else {
                2
            };
        }
    }
}

/// `apply_intensity_stereo()`.
pub fn apply_intensity_stereo(cpe: &mut Cpe) {
    if cpe.common_window == 0 {
        return;
    }
    let ics = cpe.ch[0].ics.clone();
    let mut w = 0usize;
    while w < ics.num_windows as usize {
        for w2 in 0..ics.group_len[w] as usize {
            let mut start = (w + w2) * 128;
            for g in 0..ics.num_swb as usize {
                let p = -1 + 2 * (cpe.ch[1].band_type[w * 16 + g] as i32 - 14);
                let scale = cpe.ch[0].is_ener[w * 16 + g];
                if cpe.is_mask[w * 16 + g] == 0 {
                    start += ics.swb_sizes[g] as usize;
                    continue;
                }
                let p = if cpe.ms_mask[w * 16 + g] != 0 { -p } else { p };
                for i in 0..ics.swb_sizes[g] as usize {
                    let sum = (cpe.ch[0].coeffs[start + i] + p as f32 * cpe.ch[1].coeffs[start + i]) * scale;
                    cpe.ch[0].coeffs[start + i] = sum;
                    cpe.ch[1].coeffs[start + i] = 0.0;
                }
                start += ics.swb_sizes[g] as usize;
            }
        }
        w += ics.group_len[w] as usize;
    }
}

/// `apply_mid_side_stereo()`.
pub fn apply_mid_side_stereo(cpe: &mut Cpe) {
    if cpe.common_window == 0 {
        return;
    }
    let ics = cpe.ch[0].ics.clone();
    let mut w = 0usize;
    while w < ics.num_windows as usize {
        for w2 in 0..ics.group_len[w] as usize {
            let mut start = (w + w2) * 128;
            for g in 0..ics.num_swb as usize {
                if cpe.ms_mask[w * 16 + g] == 0
                    || cpe.is_mask[w * 16 + g] != 0
                    || cpe.ch[0].band_type[w * 16 + g] >= NOISE_BT
                    || cpe.ch[1].band_type[w * 16 + g] >= NOISE_BT
                {
                    start += ics.swb_sizes[g] as usize;
                    continue;
                }
                for i in 0..ics.swb_sizes[g] as usize {
                    let l = (cpe.ch[0].coeffs[start + i] + cpe.ch[1].coeffs[start + i]) * 0.5;
                    let r = l - cpe.ch[1].coeffs[start + i];
                    cpe.ch[0].coeffs[start + i] = l;
                    cpe.ch[1].coeffs[start + i] = r;
                }
                start += ics.swb_sizes[g] as usize;
            }
        }
        w += ics.group_len[w] as usize;
    }
}

/// `put_bitstream_info()`: auxiliary FIL element with the library ident.
pub fn put_bitstream_info(s: &mut AacEncoder, name: &str) {
    let namelen = name.len() + 2;
    let pb = &mut s.pb;
    pb.put_bits(3, TYPE_FIL as u64);
    pb.put_bits(4, std::cmp::min(namelen, 15) as u64);
    if namelen >= 15 {
        pb.put_bits(8, (namelen - 14) as u64);
    }
    pb.put_bits(4, 0); // extension type - filler
    let padbits = (-(pb.put_bits_count())) & 7;
    pb.align_put_bits();
    for &b in name.as_bytes() {
        pb.put_bits(8, b as u64);
    }
    pb.put_bits(12 - padbits, 0);
}

/// `encode_pulses()`.
pub fn encode_pulses(s: &mut AacEncoder, pulse: &Pulse) {
    s.pb.put_bits(1, (pulse.num_pulse != 0) as u64);
    if pulse.num_pulse == 0 {
        return;
    }
    s.pb.put_bits(2, (pulse.num_pulse - 1) as u64);
    s.pb.put_bits(6, pulse.start as u64);
    for i in 0..pulse.num_pulse as usize {
        s.pb.put_bits(5, pulse.pos[i] as u64);
        s.pb.put_bits(4, pulse.amp[i] as u64);
    }
}

/// `put_audio_specific_config()` (ASC extradata, exactly like the C).
pub fn audio_specific_config(profile: i32, samplerate_index: i32, chcfg: i32) -> Vec<u8> {
    let mut pb = PutBitContext::new();
    pb.put_bits(5, (profile + 1) as u64); // profile
    pb.put_bits(4, samplerate_index as u64); // sample rate index
    pb.put_bits(4, chcfg as u64);
    // GASpecificConfig
    pb.put_bits(1, 0); // frame length - 1024 samples
    pb.put_bits(1, 0); // does not depend on core coder
    pb.put_bits(1, 0); // is not extension
    // Explicitly Mark SBR absent
    pb.put_bits(11, 0x2b7); // sync extension
    pb.put_bits(5, 5); // AOT_SBR
    pb.put_bits(1, 0);
    pb.flush_put_bits();
    pb.output().to_vec()
}

/// ADTS header, byte-exact with `adts_write_frame_header()` in adtsenc.c.
/// `profile` is the Audio Object Type minus one (1 for AAC-LC).
pub fn adts_header(profile: i32, sample_rate_index: i32, channel_conf: i32, payload_size: usize) -> [u8; 7] {
    let full_frame_size = 7 + payload_size;
    let mut h = [0u8; 7];
    let mut pb = PutBitContext::with_capacity(7);
    pb.put_bits(12, 0xfff); // syncword
    pb.put_bits(1, 0); // ID (MPEG-4)
    pb.put_bits(2, 0); // layer
    pb.put_bits(1, 1); // protection_absent
    pb.put_bits(2, profile as u64); // profile_objecttype
    pb.put_bits(4, sample_rate_index as u64);
    pb.put_bits(1, 0); // private_bit
    pb.put_bits(3, channel_conf as u64); // channel_configuration
    pb.put_bits(1, 0); // original_copy
    pb.put_bits(1, 0); // home
    pb.put_bits(1, 0); // copyright_identification_bit
    pb.put_bits(1, 0); // copyright_identification_start
    pb.put_bits(13, full_frame_size as u64); // aac_frame_length
    pb.put_bits(11, 0x7ff); // adts_buffer_fullness
    pb.put_bits(2, 0); // number_of_raw_data_blocks_in_frame
    pb.flush_put_bits();
    h.copy_from_slice(&pb.output()[..7]);
    h
}

/* ------------------------------------------------------------------ */
/* Windowing + MDCT (aacenc.c)                                          */
/* ------------------------------------------------------------------ */

fn vector_fmul(dst: &mut [f32], src0: &[f32], src1: &[f32], len: usize) {
    for i in 0..len {
        dst[i] = src0[i] * src1[i];
    }
}

fn vector_fmul_reverse(dst: &mut [f32], src0: &[f32], src1: &[f32], len: usize) {
    for i in 0..len {
        dst[i] = src0[i] * src1[len - 1 - i];
    }
}

/// Windowing into `ret_buf` from `audio` (2048+ samples). `audio` must be at
/// least 2048 samples long.
fn apply_window_seq(sce: &mut Sce, audio: &[f32]) {
    let lwindow_kb = sce.ics.use_kb_window[0] != 0;
    let pwindow_kb = sce.ics.use_kb_window[1] != 0;
    let out = &mut sce.ret_buf;
    match sce.ics.window_sequence[0] {
        ONLY_LONG_SEQUENCE => {
            let lwindow: &[f32] = if lwindow_kb { tab::aac_kbd_long_1024() } else { tab::sine_1024() };
            let pwindow: &[f32] = if pwindow_kb { tab::aac_kbd_long_1024() } else { tab::sine_1024() };
            vector_fmul(&mut out[0..], &audio[0..], lwindow, 1024);
            vector_fmul_reverse(&mut out[1024..], &audio[1024..], pwindow, 1024);
        }
        LONG_START_SEQUENCE => {
            let lwindow: &[f32] = if pwindow_kb { tab::aac_kbd_long_1024() } else { tab::sine_1024() };
            let swindow: &[f32] = if lwindow_kb { tab::aac_kbd_short_128() } else { tab::sine_128() };
            vector_fmul(&mut out[0..], &audio[0..], lwindow, 1024);
            out[1024..1024 + 448].copy_from_slice(&audio[1024..1024 + 448]);
            vector_fmul_reverse(&mut out[1024 + 448..], &audio[1024 + 448..], swindow, 128);
            for v in out[1024 + 576..1024 + 576 + 448].iter_mut() {
                *v = 0.0;
            }
        }
        EIGHT_SHORT_SEQUENCE => {
            let swindow: &[f32] = if lwindow_kb { tab::aac_kbd_short_128() } else { tab::sine_128() };
            let pwindow: &[f32] = if pwindow_kb { tab::aac_kbd_short_128() } else { tab::sine_128() };
            let mut inpos = 448usize;
            let mut opos = 0usize;
            for w in 0..8 {
                vector_fmul(&mut out[opos..], &audio[inpos..], if w != 0 { pwindow } else { swindow }, 128);
                opos += 128;
                inpos += 128;
                vector_fmul_reverse(&mut out[opos..], &audio[inpos..], swindow, 128);
                opos += 128;
            }
        }
        LONG_STOP_SEQUENCE => {
            let lwindow: &[f32] = if lwindow_kb { tab::aac_kbd_long_1024() } else { tab::sine_1024() };
            let swindow: &[f32] = if pwindow_kb { tab::aac_kbd_short_128() } else { tab::sine_128() };
            for v in out[0..448].iter_mut() {
                *v = 0.0;
            }
            vector_fmul(&mut out[448..], &audio[448..], swindow, 128);
            out[576..576 + 448].copy_from_slice(&audio[576..576 + 448]);
            vector_fmul_reverse(&mut out[1024..], &audio[1024..], lwindow, 1024);
        }
        _ => {}
    }
}

/// `apply_window_and_mdct()`.
pub fn apply_window_and_mdct(mdct1024: &Mdct, mdct128: &Mdct, sce: &mut Sce, audio: &mut [f32]) {
    apply_window_seq(sce, audio);
    if sce.ics.window_sequence[0] != EIGHT_SHORT_SEQUENCE {
        mdct1024.calc(&mut sce.coeffs, &sce.ret_buf);
    } else {
        let mut i = 0usize;
        while i < 1024 {
            mdct128.calc(&mut sce.coeffs[i..i + 128], &sce.ret_buf[i * 2..i * 2 + 256]);
            i += 128;
        }
    }
    audio.copy_within(1024..2048, 0);
    sce.pcoeffs.copy_from_slice(&sce.coeffs);
}

/* ------------------------------------------------------------------ */
/* Per-channel bitstream writing (aacenc.c)                             */
/* ------------------------------------------------------------------ */

/// `encode_scale_factors()`.
pub fn encode_scale_factors(s: &mut AacEncoder, cpe: usize, ch: usize) {
    let sce = &mut s.cpe[cpe].ch[ch];
    let mut off_sf = sce.sf_idx[0];
    let mut off_pns = sce.sf_idx[0] - NOISE_OFFSET;
    let mut off_is = 0i32;
    let mut noise_flag = 1i32;

    let mut w = 0usize;
    while w < sce.ics.num_windows as usize {
        for i in 0..sce.ics.max_sfb as usize {
            if sce.zeroes[w * 16 + i] == 0 {
                let bt = sce.band_type[w * 16 + i];
                let diff;
                if bt == NOISE_BT {
                    diff = sce.sf_idx[w * 16 + i] - off_pns;
                    off_pns = sce.sf_idx[w * 16 + i];
                    if noise_flag > 0 {
                        noise_flag -= 1;
                        s.pb.put_bits(NOISE_PRE_BITS, (diff + NOISE_PRE) as u64);
                        continue;
                    }
                } else if bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                    diff = sce.sf_idx[w * 16 + i] - off_is;
                    off_is = sce.sf_idx[w * 16 + i];
                } else {
                    diff = sce.sf_idx[w * 16 + i] - off_sf;
                    off_sf = sce.sf_idx[w * 16 + i];
                }
                let diff = diff + SCALE_DIFF_ZERO;
                assert!((0..=120).contains(&diff));
                s.pb.put_bits(
                    tab::SCALEFACTOR_BITS[diff as usize] as i32,
                    tab::SCALEFACTOR_CODE[diff as usize] as u64,
                );
            }
        }
        w += sce.ics.group_len[w] as usize;
    }
}

/// `avoid_clipping()`.
pub fn avoid_clipping(sce: &mut Sce) {
    if sce.ics.clip_avoidance_factor < 1.0 {
        for w in 0..sce.ics.num_windows as usize {
            let mut start = 0usize;
            for i in 0..sce.ics.max_sfb as usize {
                let factor = sce.ics.clip_avoidance_factor;
                for j in 0..sce.ics.swb_sizes[i] as usize {
                    sce.coeffs[start + w * 128 + j] *= factor;
                }
                start += sce.ics.swb_sizes[i] as usize;
            }
        }
    }
}
/* ------------------------------------------------------------------ */
/* NMR pre-quantization stereo decision (aacenc.c)                      */
/* ------------------------------------------------------------------ */

const NMR_IS_IMG_GATE: f32 = 8000.0;
const NMR_IS_LOW_LIMIT: f32 = 6100.0;
const NMR_MS_EQUIV: f32 = 0.5;
const NMR_MS_MASK: f32 = 0.0;
const NMR_DECORR_LO: f32 = 0.20;
const NMR_STICKY: f32 = 2.0;
const NMR_SDEC_EMA: f32 = 0.75;
const NMR_PNS_STEREO_DECORR: f32 = 0.6;
const NMR_MS_BALANCE: f32 = 0.25;
const NMR_IS_PERC_FREQ: f32 = 8000.0;
const NMR_IS_PERC_CORR: f32 = 0.85;
const NMR_IS_PERC_GATE: f32 = 50.0;

/// Recode one band's window group as mid+side in place.
fn nmr_apply_ms_band(
    cpe: &mut Cpe,
    psy: &mut FFPsyContext,
    cur_channel: i32,
    w: usize,
    g: usize,
    start: usize,
    len: usize,
    gl: usize,
) {
    cpe.ms_mask[w * 16 + g] = 1;
    for w2 in 0..gl {
        let b0_i = (w + w2) * 16 + g;
        let b1_i = (w + w2) * 16 + g;
        let b0 = psy.ch[(cur_channel + 0) as usize].psy_bands[b0_i];
        let b1 = psy.ch[(cur_channel + 1) as usize].psy_bands[b1_i];
        let mut em = 0.0f32;
        let mut es = 0.0f32;
        for i in 0..len {
            let l = cpe.ch[0].coeffs[start + (w + w2) * 128 + i];
            let r = cpe.ch[1].coeffs[start + (w + w2) * 128 + i];
            let m = (l + r) * 0.5;
            cpe.ch[1].coeffs[start + (w + w2) * 128 + i] = m - r;
            cpe.ch[0].coeffs[start + (w + w2) * 128 + i] = m;
            em += m * m;
            es += (m - r) * (m - r);
        }
        let mut b0 = b0;
        let mut b1 = b1;
        b0.threshold = ffmin(b0.threshold, b1.threshold) * 0.5;
        b1.threshold = b0.threshold;
        b0.energy = em;
        b1.energy = es;
        psy.ch[(cur_channel + 0) as usize].psy_bands[b0_i] = b0;
        psy.ch[(cur_channel + 1) as usize].psy_bands[b1_i] = b1;
    }
}

/// I/S perceptual test: reconstruction image error vs the pair's masks.
#[allow(clippy::too_many_arguments)]
fn nmr_is_image_masked(
    cpe: &Cpe,
    w: usize,
    g: usize,
    start: usize,
    len: usize,
    gl: usize,
    ener0: f32,
    ener1: f32,
    dot: f32,
    minthr0: f32,
    minthr1: f32,
    ratio_out: &mut f32,
    scale_out: &mut f32,
    sr_out: &mut f32,
    p_out: &mut i32,
) -> bool {
    let p = if dot >= 0.0 { 1 } else { -1 } as f32;
    let ener01 = ener0 + ener1 + 2.0 * p * dot;
    *ratio_out = f32::MAX;
    if ener01 <= f32::MIN_POSITIVE {
        return false;
    }
    let scale = (ener0 / ener01).sqrt();
    let sr_ = (ener1 / ener0).sqrt();
    let mut img0 = 0.0f32;
    let mut img1 = 0.0f32;
    for w2 in 0..gl {
        for i in 0..len {
            let l = cpe.ch[0].coeffs[start + (w + w2) * 128 + i];
            let r = cpe.ch[1].coeffs[start + (w + w2) * 128 + i];
            let c = (l + p * r) * scale;
            let dl = l - c;
            let dr = r - p * sr_ * c;
            img0 += dl * dl;
            img1 += dr * dr;
        }
    }
    *ratio_out = ffmax(
        img0 / ffmax(minthr0 * gl as f32, f32::MIN_POSITIVE),
        img1 / ffmax(minthr1 * gl as f32, f32::MIN_POSITIVE),
    );
    *scale_out = scale;
    *sr_out = sr_;
    *p_out = p as i32;
    true
}

/// Recode one band's window group as intensity stereo in place.
#[allow(clippy::too_many_arguments)]
fn nmr_apply_is_band(
    cpe: &mut Cpe,
    psy: &mut FFPsyContext,
    cur_channel: i32,
    w: usize,
    g: usize,
    start: usize,
    len: usize,
    gl: usize,
    scale: f32,
    sr_: f32,
    p: i32,
    ener0: f32,
    ener1: f32,
) {
    cpe.is_mask[w * 16 + g] = 1;
    cpe.ch[0].is_ener[w * 16 + g] = scale;
    cpe.ch[1].is_ener[w * 16 + g] = ener0 / ener1;
    cpe.ch[1].band_type[w * 16 + g] = if p > 0 { INTENSITY_BT } else { INTENSITY_BT2 };
    for w2 in 0..gl {
        let b0_i = (w + w2) * 16 + g;
        let b1_i = (w + w2) * 16 + g;
        let mut b0 = psy.ch[(cur_channel + 0) as usize].psy_bands[b0_i];
        let mut b1 = psy.ch[(cur_channel + 1) as usize].psy_bands[b1_i];
        let mut ec = 0.0f32;
        for i in 0..len {
            let l = cpe.ch[0].coeffs[start + (w + w2) * 128 + i];
            let r = cpe.ch[1].coeffs[start + (w + w2) * 128 + i];
            let v = (l + p as f32 * r) * scale;
            cpe.ch[0].coeffs[start + (w + w2) * 128 + i] = v;
            cpe.ch[1].coeffs[start + (w + w2) * 128 + i] = 0.0;
            ec += v * v;
        }
        b0.threshold = ffmin(b0.threshold, b1.threshold / ffmax(sr_ * sr_, 1e-9));
        b0.energy = ec;
        b1.energy = 0.0;
        psy.ch[(cur_channel + 0) as usize].psy_bands[b0_i] = b0;
        psy.ch[(cur_channel + 1) as usize].psy_bands[b1_i] = b1;
    }
}

/// `nmr_decide_stereo()`: per-band stereo mode (L/R vs M/S vs I/S) before
/// quantization, from the psy model alone.
fn nmr_decide_stereo(s: &mut AacEncoder, cpi: usize) {
    let cfg = s.cfg;
    let options = s.options;
    let cur_channel = s.cur_channel;
    let ics = s.cpe[cpi].ch[0].ics.clone();
    let freq_mult = cfg.sample_rate as f32 / (1024.0 / ics.num_windows as f32) / 2.0;
    let mut is_count = 0i32;

    {
        let nr = s.nmr.as_mut().unwrap();
        let mut pi = ((cur_channel >> 1) & 7) as usize;
        pi = pi * 2 + (ics.num_windows == 8) as usize;
        if nr.sinit[pi] == 0 {
            nr.smode[pi] = [0; 128];
            for b in 0..128 {
                nr.sema_em[pi][b] = 0.0;
                nr.sema_img[pi][b] = -1.0;
            }
            nr.sinit[pi] = 1;
        }
    }

    let is_ramp = {
        let nr = s.nmr.as_ref().unwrap();
        nr.press * av_clipf((nr.lam_floor - 40.0) / (120.0 - 40.0), 0.0, 1.0)
    };
    let allow_is = options.intensity_stereo;
    let pidx = ((cur_channel >> 1) & 15) as usize;
    let decoupled = s.psy.pair_decoupled[pidx];
    let mut njoint = 0i32;
    let mut nbands = 0i32;

    let mut w = 0usize;
    while w < ics.num_windows as usize {
        let gl = ics.group_len[w] as usize;
        let mut start = 0usize;
        for g in 0..ics.num_swb as usize {
            let len = ics.swb_sizes[g] as usize;
            let mut ener0 = 0.0f32;
            let mut ener1 = 0.0f32;
            let mut dot = 0.0f32;
            let mut es_tot = 0.0f32;
            let mut em_tot = 0.0f32;
            let mut minthr0 = f32::MAX;
            let mut minthr1 = f32::MAX;

            s.cpe[cpi].is_mask[w * 16 + g] = 0;
            s.cpe[cpi].ms_mask[w * 16 + g] = 0;

            for w2 in 0..gl {
                let b0 = s.psy.ch[(cur_channel + 0) as usize].psy_bands[(w + w2) * 16 + g];
                let b1 = s.psy.ch[(cur_channel + 1) as usize].psy_bands[(w + w2) * 16 + g];
                let mut el = 0.0f32;
                let mut er = 0.0f32;
                let mut em = 0.0f32;
                let mut es = 0.0f32;
                let mut d = 0.0f32;
                for i in 0..len {
                    let l = s.cpe[cpi].ch[0].coeffs[start + (w + w2) * 128 + i];
                    let r = s.cpe[cpi].ch[1].coeffs[start + (w + w2) * 128 + i];
                    let m = (l + r) * 0.5;
                    let sv = m - r;
                    el += l * l;
                    er += r * r;
                    em += m * m;
                    es += sv * sv;
                    d += l * r;
                }
                ener0 += el;
                ener1 += er;
                dot += d;
                es_tot += es;
                em_tot += em;
                minthr0 = ffmin(minthr0, b0.threshold);
                minthr1 = ffmin(minthr1, b1.threshold);
            }
            let thr_g = ffmin(minthr0, minthr1) * gl as f32;

            // PNS-stereo reservation
            let sidx = w * 16 + g;
            {
                let mut es_w = es_tot;
                let mut em_w = em_tot;
                {
                    let nr = s.nmr.as_ref().unwrap();
                    let pi_ = ((cur_channel >> 1) & 7) as usize * 2 + (s.cpe[cpi].ch[0].ics.num_windows == 8) as usize;
                    let pe = nr.sema_es[pi_][sidx];
                    let pm = nr.sema_em[pi_][sidx];
                    if pm > 0.0 {
                        es_w = NMR_SDEC_EMA * pe + (1.0 - NMR_SDEC_EMA) * es_tot;
                        em_w = NMR_SDEC_EMA * pm + (1.0 - NMR_SDEC_EMA) * em_tot;
                    }
                }
                if s.cpe[cpi].ch[0].can_pns[sidx] != 0
                    && s.cpe[cpi].ch[1].can_pns[sidx] != 0
                    && es_w > NMR_PNS_STEREO_DECORR * em_w
                {
                    start += len;
                    continue;
                }
            }
            s.cpe[cpi].ch[0].can_pns[sidx] = 0;
            s.cpe[cpi].ch[1].can_pns[sidx] = 0;

            let pi = ((cur_channel >> 1) & 7) as usize * 2 + (s.cpe[cpi].ch[0].ics.num_windows == 8) as usize;
            let prev = s.nmr.as_ref().unwrap().smode[pi][sidx];
            let eqgate = NMR_MS_EQUIV * if prev == 1 { 1.5 } else { 1.0 };
            let mut imgate = NMR_IS_IMG_GATE * is_ramp * if prev == 2 { NMR_STICKY } else { 1.0 };
            if s.cpe[cpi].ch[0].ics.num_windows != 8 && ener0 > f32::MIN_POSITIVE && ener1 > f32::MIN_POSITIVE {
                let corr = dot / (ener0 * ener1).sqrt();
                if start as f32 * freq_mult > NMR_IS_PERC_FREQ
                    && corr.abs() > NMR_IS_PERC_CORR * if prev == 2 { 0.9 } else { 1.0 }
                {
                    imgate = ffmax(imgate, NMR_IS_PERC_GATE * if prev == 2 { NMR_STICKY } else { 1.0 });
                }
            }
            let mut es_d = es_tot;
            let mut em_d = em_tot;
            {
                let nr = s.nmr.as_mut().unwrap();
                let ees = &mut nr.sema_es[pi][sidx];
                let eem = &mut nr.sema_em[pi][sidx];
                if *eem <= 0.0 {
                    *ees = es_tot;
                    *eem = em_tot;
                } else {
                    *ees = NMR_SDEC_EMA * *ees + (1.0 - NMR_SDEC_EMA) * es_tot;
                    *eem = NMR_SDEC_EMA * *eem + (1.0 - NMR_SDEC_EMA) * em_tot;
                }
                es_d = *ees;
                em_d = *eem;
            }
            let bal_ok = ffmin(ener0, ener1) > NMR_MS_BALANCE * ffmax(ener0, ener1);
            let ms_would = options.mid_side != 0
                && (options.mid_side == 1
                    || ((es_d < eqgate * em_d || es_tot < NMR_MS_MASK * thr_g) && bal_ok));
            let ms_ok = ms_would && !decoupled;
            let mut scale = 0.0f32;
            let mut sr_ = 0.0f32;
            let mut imgratio = 0.0f32;
            let mut p = 0i32;
            let is_cand = start as f32 * freq_mult > NMR_IS_LOW_LIMIT
                && ener0 > f32::MIN_POSITIVE
                && ener1 > f32::MIN_POSITIVE
                && nmr_is_image_masked(
                    &s.cpe[cpi], w, g, start, len, gl, ener0, ener1, dot, minthr0, minthr1,
                    &mut imgratio, &mut scale, &mut sr_, &mut p,
                );
            let mut is_ok = is_cand;
            if start as f32 * freq_mult > NMR_IS_LOW_LIMIT {
                let nr = s.nmr.as_mut().unwrap();
                let eim = &mut nr.sema_img[pi][sidx];
                if is_cand {
                    if *eim < 0.0 {
                        *eim = imgratio;
                    } else {
                        *eim = NMR_SDEC_EMA * *eim
                            + (1.0 - NMR_SDEC_EMA) * ffmin(imgratio, 100.0 * NMR_IS_IMG_GATE);
                    }
                }
                is_ok = is_cand && *eim >= 0.0 && *eim < imgate;
            }

            njoint += (ms_would || is_ok) as i32;
            nbands += 1;
            {
                let nr = s.nmr.as_mut().unwrap();
                let m_ = if is_ok && allow_is != 0 {
                    2
                } else if ms_ok {
                    1
                } else if is_ok && options.mid_side != 0 {
                    1
                } else {
                    0
                };
                nr.smode[pi][sidx] = m_;
                nr.smode_band[(cur_channel >> 1) as usize & 7][w * 16 + g] = m_;
            }
            if is_ok && allow_is != 0 {
                nmr_apply_is_band(&mut s.cpe[cpi], &mut s.psy, cur_channel, w, g, start, len, gl, scale, sr_, p, ener0, ener1);
                is_count += 1;
            } else if ms_ok || (is_ok && options.mid_side != 0) {
                nmr_apply_ms_band(&mut s.cpe[cpi], &mut s.psy, cur_channel, w, g, start, len, gl);
            }

            start += len;
        }
        w += gl;
    }
    s.cpe[cpi].is_mode = (is_count != 0) as u8;

    if nbands > 0 {
        let r = njoint as f32 / nbands as f32;
        let pj = &mut s.psy.pair_joint[pidx];
        *pj = if *pj > 0.0 { 0.95 * *pj + 0.05 * r } else { r };
        let dec = s.psy.pair_decoupled[pidx];
        s.psy.pair_decoupled[pidx] = *pj < if dec { 1.3 * NMR_DECORR_LO } else { NMR_DECORR_LO };
    }
}
/* ------------------------------------------------------------------ */
/* Element encoding + frame loop                                       */
/* ------------------------------------------------------------------ */

impl AacEncoder {
    /// `mark_pns()` wrapper (aacenc.c call site).
    fn mark_pns(&mut self, cpi: usize, ch: usize) {
        let (lambda, bw, sr, cc) = (self.lambda, self.bandwidth, self.cfg.sample_rate, self.cur_channel);
        crate::aacenc_coder::mark_pns(&mut self.psy, &mut self.cpe[cpi].ch[ch], lambda, bw, sr, cc);
    }

    fn encode_band_info(&mut self, cpi: usize, ch: usize) {
        let is_nmr = self.options.coder == AAC_CODER_NMR;
        set_special_band_scalefactors(&mut self.cpe[cpi].ch[ch]);
        let mut w = 0usize;
        let nw = self.cpe[cpi].ch[ch].ics.num_windows as usize;
        while w < nw {
            let gl = self.cpe[cpi].ch[ch].ics.group_len[w] as usize;
            let mut slam = self.lambda;
            if is_nmr {
                if let Some(n) = self.nmr.as_ref() {
                    if n.lam_slew > 0.0 {
                        slam = n.lam_slew;
                    }
                }
            }
            {
                let mut quant = QuantCtx {
                    scoefs: &mut self.scoefs,
                    qcoefs: &mut self.qcoefs,
                    cache: &mut self.quantize_band_cost_cache,
                    cache_gen: &mut self.quantize_band_cost_cache_generation,
                };
                codebook_trellis_rate(
                    &mut quant,
                    &mut self.pb,
                    &mut self.cpe[cpi].ch[ch],
                    w,
                    gl,
                    slam,
                );
            }
            w += gl;
        }
    }

    fn encode_spectral_coeffs(&mut self, cpi: usize, ch: usize) {
        let mut w = 0usize;
        let nw = self.cpe[cpi].ch[ch].ics.num_windows as usize;
        let mut quant = QuantCtx {
            scoefs: &mut self.scoefs,
            qcoefs: &mut self.qcoefs,
            cache: &mut self.quantize_band_cost_cache,
            cache_gen: &mut self.quantize_band_cost_cache_generation,
        };
        while w < nw {
            let gl = self.cpe[cpi].ch[ch].ics.group_len[w] as usize;
            let mut start = 0usize;
            for i in 0..self.cpe[cpi].ch[ch].ics.max_sfb as usize {
                let size = self.cpe[cpi].ch[ch].ics.swb_sizes[i] as usize;
                if self.cpe[cpi].ch[ch].zeroes[w * 16 + i] != 0 {
                    start += size;
                    continue;
                }
                for w2 in w..w + gl {
                    let sf = self.cpe[cpi].ch[ch].sf_idx[w * 16 + i];
                    let bt = self.cpe[cpi].ch[ch].band_type[w * 16 + i];
                    let rtz = self.cpe[cpi].ch[ch].ics.window_clipping[w] != 0;
                    let lambda = self.lambda;
                    let coeffs = &self.cpe[cpi].ch[ch].coeffs[start + w2 * 128..];
                    quantize_and_encode_band(
                        &mut quant,
                        &mut self.pb,
                        coeffs,
                        None,
                        size,
                        sf,
                        bt,
                        lambda,
                        rtz,
                    );
                }
                start += size;
            }
            w += gl;
        }
    }

    fn encode_individual_channel(&mut self, cpi: usize, ch: usize, common_window: bool) -> Result<()> {
        let sf = self.cpe[cpi].ch[ch].sf_idx[0];
        self.pb.put_bits(8, sf as u64);
        if !common_window {
            let info = self.cpe[cpi].ch[ch].ics.clone();
            put_ics_info(self, &info);
        }
        self.encode_band_info(cpi, ch);
        encode_scale_factors(self, cpi, ch);
        let pulse = self.cpe[cpi].ch[ch].pulse;
        encode_pulses(self, &pulse);
        let present = self.cpe[cpi].ch[ch].tns.present;
        self.pb.put_bits(1, (present != 0) as u64);
        self.encode_tns_info(cpi, ch);
        self.pb.put_bits(1, 0); // ssr
        self.encode_spectral_coeffs(cpi, ch);
        Ok(())
    }

    /// `aac_encode_frame()`: encode one 1024-sample frame (or a flush frame).
    fn encode_frame(&mut self, frame: Option<&[Vec<f32>]>) -> Result<()> {
        if let Some(f) = frame {
            self.afq.add(f[0].len() as i32, AV_NOPTS_VALUE);
        } else if !self.afq.has_samples() {
            return Ok(());
        }

        // copy_input_samples()
        let nb_samples = frame.map(|f| f[0].len()).unwrap_or(0);
        let end = 2048 + nb_samples;
        for ch in 0..self.channels as usize {
            let map = self.reorder_map[ch] as usize;
            let dst = &mut self.planar_samples[ch];
            dst.copy_within(2048..3072, 1024);
            if let Some(f) = frame {
                dst[2048..2048 + nb_samples].copy_from_slice(&f[map][..nb_samples]);
            }
            for v in dst[end..3072].iter_mut() {
                *v = 0.0;
            }
        }

        if self.cfg.frame_num == 0 {
            return Ok(());
        }

        let mut windows = [FFPsyWindowInfo::default(); AAC_MAX_CHANNELS];
        let mut start_ch = 0usize;
        for i in 0..self.chan_map[0] as usize {
            let tag = self.chan_map[i + 1] as i32;
            let chans = if tag == TYPE_CPE { 2 } else { 1 };
            let mut wi_paired = false;
            if chans == 2 && tag != TYPE_LFE && frame.is_some() {
                let (first, second) = self.planar_samples.split_at_mut(start_ch + 1);
                let ov0 = &first[start_ch];
                let ov1 = &second[0];
                let la0 = &ov0[1024 + 448 + 64..];
                let la1 = &ov1[1024 + 448 + 64..];
                let prev0 = self.cpe[i].ch[0].ics.window_sequence[0];
                let prev1 = self.cpe[i].ch[1].ics.window_sequence[0];
                let mut wi_pair = [FFPsyWindowInfo::default(); 2];
                self.psy.window_pair(
                    Some(la0),
                    Some(la1),
                    start_ch,
                    start_ch + 1,
                    prev0,
                    prev1,
                    &mut wi_pair,
                );
                windows[start_ch] = wi_pair[0];
                windows[start_ch + 1] = wi_pair[1];
                wi_paired = true;
            }
            for ch in 0..chans {
                self.cur_channel = (start_ch + ch) as i32;
                if trace::enabled() {
                    for q in 0..3072 {
                        atrace!("AUD {} {} {} {}\n", i, ch, q, hexfloat(self.planar_samples[start_ch + ch][q]));
                    }
                }
                if tag == TYPE_LFE {
                    let wi = &mut windows[start_ch + ch];
                    wi.window_type[0] = ONLY_LONG_SEQUENCE;
                    wi.window_type[1] = ONLY_LONG_SEQUENCE;
                    wi.window_shape = 0;
                    wi.num_windows = 1;
                    wi.grouping[0] = 1;
                    wi.clipping[0] = 0.0;
                    let num_swb = if self.samplerate_index >= 8 { 1 } else { 3 };
                    self.cpe[i].ch[ch].ics.num_swb = num_swb;
                } else if !wi_paired {
                    let ov = &self.planar_samples[start_ch + ch];
                    let la = if frame.is_some() { Some(&ov[1024 + 448 + 64..]) } else { None };
                    let prev = self.cpe[i].ch[ch].ics.window_sequence[0];
                    windows[start_ch + ch] =
                        self.psy.window(la, start_ch + ch, prev);
                }
                let wi = windows[start_ch + ch];
                {
                    let sce = &mut self.cpe[i].ch[ch];
                    let ics = &mut sce.ics;
                    ics.window_sequence[1] = ics.window_sequence[0];
                    ics.window_sequence[0] = wi.window_type[0];
                    ics.use_kb_window[1] = ics.use_kb_window[0];
                    ics.use_kb_window[0] = wi.window_shape as u8;
                    ics.num_windows = wi.num_windows;
                    ics.swb_sizes = self.psy.bands[(ics.num_windows == 8) as usize];
                    ics.num_swb = if tag == TYPE_LFE {
                        ics.num_swb
                    } else {
                        self.psy.num_bands[(ics.num_windows == 8) as usize]
                    };
                    ics.max_sfb = std::cmp::min(ics.max_sfb as i32, ics.num_swb) as u8;
                    ics.swb_offset = if wi.window_type[0] == EIGHT_SHORT_SEQUENCE {
                        tab::SWB_OFFSET_128[self.samplerate_index as usize]
                    } else {
                        tab::SWB_OFFSET_1024[self.samplerate_index as usize]
                    };
                    ics.tns_max_bands = if wi.window_type[0] == EIGHT_SHORT_SEQUENCE {
                        tab::TNS_MAX_BANDS_128[self.samplerate_index as usize] as i32
                    } else {
                        tab::TNS_MAX_BANDS_1024[self.samplerate_index as usize] as i32
                    };
                    for w in 0..ics.num_windows as usize {
                        ics.group_len[w] = wi.grouping[w] as u8;
                    }
                }

                // Calculate input sample maximums and evaluate clipping risk
                let cur = start_ch + ch;
                let num_windows = self.cpe[i].ch[ch].ics.num_windows as usize;
                let mut clip_avoidance_factor = 0.0f32;
                for w in 0..num_windows {
                    let wlen = 2048 / num_windows;
                    let base = w * 128;
                    let mut maxv = 0.0f32;
                    for j in 0..wlen {
                        maxv = ffmax(maxv, self.planar_samples[cur][base + j].abs());
                    }
                    windows[cur].clipping[w] = maxv;
                }
                // NMR keeps levels exact
                if self.options.coder == AAC_CODER_NMR {
                    for w in 0..num_windows {
                        windows[cur].clipping[w] = 0.0;
                    }
                }
                for w in 0..num_windows {
                    if windows[cur].clipping[w] > CLIP_AVOIDANCE_FACTOR {
                        self.cpe[i].ch[ch].ics.window_clipping[w] = 1;
                        clip_avoidance_factor =
                            ffmax(clip_avoidance_factor, windows[cur].clipping[w]);
                    } else {
                        self.cpe[i].ch[ch].ics.window_clipping[w] = 0;
                    }
                }
                if clip_avoidance_factor > CLIP_AVOIDANCE_FACTOR {
                    self.cpe[i].ch[ch].ics.clip_avoidance_factor =
                        CLIP_AVOIDANCE_FACTOR / clip_avoidance_factor;
                } else {
                    self.cpe[i].ch[ch].ics.clip_avoidance_factor = 1.0;
                }

                {
                    let mdct1024 = &self.mdct1024;
                    let mdct128 = &self.mdct128;
                    let sce = &mut self.cpe[i].ch[ch];
                    let audio = &mut self.planar_samples[cur];
                    apply_window_and_mdct(mdct1024, mdct128, sce, audio);
                }
                if trace::enabled() {
                    let sce = &self.cpe[i].ch[ch];
                    atrace!(
                        "WIN {} {} {} {} {} {} {}\n",
                        i, ch, sce.ics.window_sequence[0], sce.ics.use_kb_window[0],
                        sce.ics.num_windows, sce.ics.num_swb, sce.ics.max_sfb
                    );
                    for k in 0..1024 {
                        atrace!("COEF {} {} {} {}\n", i, ch, k, hexfloat(sce.coeffs[k]));
                    }
                    for k in 0..2048 {
                        atrace!("RET {} {} {} {}\n", i, ch, k, hexfloat(sce.ret_buf[k]));
                    }
                }

                for k in 0..1024 {
                    let c = self.cpe[i].ch[ch].coeffs[k];
                    if !((c as f64).abs() < 1e16) {
                        return Err(AVERROR_EINVAL);
                    }
                }
                avoid_clipping(&mut self.cpe[i].ch[ch]);
            }
            start_ch += chans as usize;
        }

        let mut frame_bits;
        let mut its = 0i32;
        loop {
            self.pb = PutBitContext::with_capacity(8192 * self.channels as usize);
            atrace!(
                "ITER {} lambda={} frame_num={}\n",
                its, hexfloat(self.lambda), self.cfg.frame_num
            );
            if (self.cfg.frame_num & 0xFF) == 1 {
                put_bitstream_info(self, LIBAVCODEC_IDENT);
            }
            let mut start_ch = 0usize;
            let mut target_bits = 0i32;
            let mut chan_el_counter = [0i32; 4];
            let mut ms_mode = 0i32;
            let mut is_mode = 0i32;
            let mut tns_mode = 0i32;
            let pred_mode = 0i32;

            for i in 0..self.chan_map[0] as usize {
                let tag = self.chan_map[i + 1] as i32;
                let chans = if tag == TYPE_CPE { 2 } else { 1 };
                self.cpe[i].common_window = 0;
                self.cpe[i].is_mask = [0u8; 128];
                self.cpe[i].ms_mask = [0u8; 128];
                self.pb.put_bits(3, tag as u64);
                self.pb.put_bits(4, chan_el_counter[tag as usize] as u64);
                chan_el_counter[tag as usize] += 1;
                for ch in 0..chans as usize {
                    let sce = &mut self.cpe[i].ch[ch];
                    sce.tns = Tns::default();
                    for w in 0..128 {
                        if sce.band_type[w] > RESERVED_BT {
                            sce.band_type[w] = 0;
                        }
                    }
                }
                self.psy.bitres.alloc = -1;
                self.psy.bitres.bits = self.last_frame_pb_count / self.channels;
                {
                    let wi = [windows[start_ch], if chans == 2 { windows[start_ch + 1] } else { FFPsyWindowInfo::default() }];
                    let c0: &[f32] = &self.cpe[i].ch[0].coeffs;
                    let c1: &[f32] = &self.cpe[i].ch[1].coeffs;
                    let coeffs = [c0, c1];
                    self.psy.analyze(start_ch, &coeffs, &wi, self.cfg);
                }
                if trace::enabled() {
                    atrace!("ALLOC {} {} {} {}\n", i, self.psy.bitres.alloc, self.psy.bitres.bits, target_bits);
                    for cch in 0..chans as usize {
                        for k in 0..128 {
                            let b = self.psy.ch[start_ch + cch].psy_bands[k];
                            atrace!(
                                "PSY {} {} {} {} {} {} {}\n",
                                i, cch, k, hexfloat(b.threshold), hexfloat(b.energy),
                                hexfloat(b.spread), b.bits
                            );
                        }
                    }
                }
                if self.psy.bitres.alloc > 0 {
                    let gq = if self.cfg.global_quality != 0 { self.cfg.global_quality as f32 } else { 120.0 };
                    target_bits += (self.psy.bitres.alloc as f32 * (self.lambda / gq)) as i32;
                    self.psy.bitres.alloc /= chans;
                }
                self.cur_type = tag;
                if chans > 1
                    && windows[start_ch].window_type[0] == windows[start_ch + 1].window_type[0]
                    && windows[start_ch].window_shape == windows[start_ch + 1].window_shape
                {
                    self.cpe[i].common_window = 1;
                    for w in 0..windows[start_ch].num_windows as usize {
                        if windows[start_ch].grouping[w] != windows[start_ch + 1].grouping[w] {
                            self.cpe[i].common_window = 0;
                            break;
                        }
                    }
                }

                let use_tns = self.options.tns != 0;
                let tns_first = self.options.coder == AAC_CODER_NMR;
                if tns_first && use_tns {
                    for ch in 0..chans as usize {
                        self.cur_channel = (start_ch + ch) as i32;
                        if chans == 1 && self.options.pns != 0 {
                            self.mark_pns(i, ch);
                        }
                        self.search_for_tns(i, ch);
                        self.apply_tns_filt(i, ch);
                        if self.cpe[i].ch[ch].tns.present != 0 {
                            tns_mode = 1;
                        }
                    }
                }

                if chans == 2 && self.cpe[i].common_window != 0 && tns_first && self.options.pns != 0 {
                    self.cur_channel = start_ch as i32;
                    self.mark_pns(i, 0);
                    self.cur_channel = (start_ch + 1) as i32;
                    self.mark_pns(i, 1);
                    for b in 0..128 {
                        if self.cpe[i].ch[0].can_pns[b] == 0 || self.cpe[i].ch[1].can_pns[b] == 0 {
                            self.cpe[i].ch[0].can_pns[b] = 0;
                            self.cpe[i].ch[1].can_pns[b] = 0;
                        }
                    }
                }

                if chans == 2
                    && self.cpe[i].common_window != 0
                    && self.options.coder == AAC_CODER_NMR
                    && (self.options.mid_side != 0 || self.options.intensity_stereo != 0)
                {
                    self.cur_channel = start_ch as i32;
                    nmr_decide_stereo(self, i);
                }
                if trace::enabled() {
                    let mut l = format!("MSIS {}", i);
                    for b in 0..128 {
                        l.push_str(&format!(" {}", self.cpe[i].ms_mask[b]));
                    }
                    for b in 0..128 {
                        l.push_str(&format!(" {}", self.cpe[i].is_mask[b]));
                    }
                    l.push('\n');
                    trace::line(&l);
                }
                if self.options.coder == AAC_CODER_NMR {
                    if let Some(n) = self.nmr.as_mut() {
                        n.pair = chans == 2;
                    }
                }
                for ch in 0..chans as usize {
                    self.cur_channel = (start_ch + ch) as i32;
                    if self.options.pns != 0 && !tns_first {
                        self.mark_pns(i, ch);
                    }
                    let lambda = self.lambda;
                    self.search_for_quantizers_nmr(i, ch, lambda);
                    if trace::enabled() {
                        let sce = &self.cpe[i].ch[ch];
                        // NOTE: the C prints clip_avoidance_factor with %d (a
                        // float through varargs): reproduce the low 32 bits of
                        // the promoted double.
                        let caf = (f64::from(sce.ics.clip_avoidance_factor).to_bits() & 0xFFFF_FFFF) as u32 as i32;
                        atrace!(
                            "ICS {} {} {} {} {} {} {} {} {}\n",
                            i, ch, sce.ics.window_sequence[0], sce.ics.use_kb_window[0],
                            sce.ics.num_windows, sce.ics.num_swb, sce.ics.max_sfb,
                            sce.ics.group_len[0], caf
                        );
                        for b in 0..128 {
                            atrace!(
                                "BAND {} {} {} {} {} {} {} {} {}\n",
                                i, ch, b, sce.sf_idx[b], sce.band_type[b], sce.zeroes[b],
                                sce.can_pns[b], hexfloat(sce.is_ener[b]), hexfloat(sce.pns_ener[b])
                            );
                        }
                        if let Some(n) = self.nmr.as_ref() {
                            for si in 0..2 {
                                let t = &n.slot[si];
                                atrace!("NMR {} {} {} {}\n", i, si, t.nact, t.nbnd);
                                for b in 0..t.nbnd {
                                    let bi = t.bidx[b] as usize;
                                    atrace!(
                                        "NMRB {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
                                        i, si, b, t.bidx[b], t.blo[b], t.bnc[b], t.chosen[b],
                                        hexfloat(t.thr[bi]), hexfloat(t.thr_real[bi]),
                                        hexfloat(t.tnsg[bi]), hexfloat(t.pener[bi]),
                                        hexfloat(t.maxvals[bi]), t.minsf[bi]
                                    );
                                }
                                for b in 0..t.nbnd {
                                    for o in 0..t.bnc[b] {
                                        let cb = crate::aacenc_coder::find_min_book(
                                            t.maxvals[t.bidx[b] as usize],
                                            t.blo[b] + o as i32 * crate::aacenc_coder::NMR_STEP,
                                        );
                                        atrace!(
                                            "NDC {} {} {} {} {} {} {}\n",
                                            i, si, b, o, hexfloat(n.nd[si][b][o]), n.nb[si][b][o], cb
                                        );
                                    }
                                }
                            }
                            atrace!(
                                "NMRSTATE {} {} {} {} {} {} {}\n",
                                i, hexfloat(n.lam_slew), hexfloat(n.lam_rc), hexfloat(n.press),
                                n.rc_fill, hexfloat(n.side_ema), n.side_inited as i32
                            );
                        }
                    }
                }
                for ch in 0..chans as usize {
                    self.cur_channel = (start_ch + ch) as i32;
                    if !tns_first && use_tns {
                        self.search_for_tns(i, ch);
                        self.apply_tns_filt(i, ch);
                        if self.cpe[i].ch[ch].tns.present != 0 {
                            tns_mode = 1;
                        }
                    }
                }
                self.cur_channel = start_ch as i32;
                if self.options.intensity_stereo != 0 {
                    if self.options.coder != AAC_CODER_NMR {
                        // search_for_is + apply_intensity_stereo (non-default path)
                    }
                    if self.cpe[i].is_mode != 0 {
                        is_mode = 1;
                    }
                }
                if self.options.mid_side != 0 && self.options.coder != AAC_CODER_NMR {
                    // search_for_ms / forced ms + apply_mid_side_stereo (non-default)
                }
                adjust_frame_information(&mut self.cpe[i], chans as usize);
                atrace!(
                    "ADJ {} {} {} {}\n",
                    i, self.cpe[i].ms_mode, self.cpe[i].is_mode, self.cpe[i].common_window
                );
                if chans == 2 {
                    let cw = self.cpe[i].common_window != 0;
                    self.pb.put_bits(1, cw as u64);
                    if cw {
                        let info = self.cpe[i].ch[0].ics.clone();
                        put_ics_info(self, &info);
                        let c = &self.cpe[i];
                        encode_ms_info(&mut self.pb, c);
                        if self.cpe[i].ms_mode != 0 {
                            ms_mode = 1;
                        }
                    }
                }
                for ch in 0..chans as usize {
                    self.cur_channel = (start_ch + ch) as i32;
                    self.encode_individual_channel(i, ch, self.cpe[i].common_window != 0)?;
                }
                start_ch += chans as usize;
            }

            if self.cfg.flags_qscale {
                frame_bits = self.pb.put_bits_count();
                if frame_bits < 6144 * self.channels - 3 || its >= 16 {
                    break;
                }
                self.lambda *= ffmin(0.9, (6144.0 * self.channels as f32 - 3.0) / frame_bits as f32);
                for i in 0..self.chan_map[0] as usize {
                    let chans = if self.chan_map[i + 1] as i32 == TYPE_CPE { 2 } else { 1 };
                    for ch in 0..chans as usize {
                        let sce = &mut self.cpe[i].ch[ch];
                        sce.coeffs.copy_from_slice(&sce.pcoeffs);
                    }
                }
                its += 1;
                continue;
            }

            frame_bits = self.pb.put_bits_count();

            if self.options.coder == AAC_CODER_NMR
                && self.cfg.bit_rate_tolerance != 0
                && frame_bits < 6144 * self.channels - 3
            {
                break;
            }

            let mut rate_bits = (self.cfg.bit_rate * 1024 / self.cfg.sample_rate as i64) as i32;
            rate_bits = std::cmp::min(rate_bits, 6144 * self.channels - 3);
            let mut too_many_bits = std::cmp::max(target_bits, rate_bits);
            too_many_bits = std::cmp::min(too_many_bits, 6144 * self.channels - 3);
            let mut too_few_bits = std::cmp::min(std::cmp::max(rate_bits - rate_bits / 4, target_bits), too_many_bits);

            if self.cfg.bit_rate_tolerance == 0 {
                if rate_bits < frame_bits {
                    let ratio = rate_bits as f32 / frame_bits as f32;
                    self.lambda *= ffmin(0.9, ratio);
                    continue;
                }
                self.lambda = if self.cfg.global_quality > 0 { self.cfg.global_quality as f32 } else { 120.0 };
                break;
            }

            too_few_bits -= too_few_bits / 8;
            too_many_bits += too_many_bits / 2;

            if its == 0
                || (its < 5 && (frame_bits < too_few_bits || frame_bits > too_many_bits))
                || frame_bits >= 6144 * self.channels - 3
            {
                let mut ratio = rate_bits as f32 / frame_bits as f32;
                if frame_bits >= too_few_bits && frame_bits <= too_many_bits {
                    ratio = ratio.sqrt().sqrt();
                    ratio = av_clipf(ratio, 0.9, 1.1);
                } else {
                    ratio = ratio.sqrt();
                }
                self.lambda = av_clipf(self.lambda * ratio, f32::EPSILON, 65536.0);
                if ratio > 0.9 && ratio < 1.1 {
                    break;
                } else {
                    if is_mode != 0 || ms_mode != 0 || tns_mode != 0 || pred_mode != 0 {
                        let tag = self.chan_map[self.chan_map[0] as usize] as i32;
                        for i in 0..self.chan_map[0] as usize {
                            // NOTE: literal port - C reuses the stale `tag`
                            let chans = if tag == TYPE_CPE { 2 } else { 1 };
                            for ch in 0..chans as usize {
                                let sce = &mut self.cpe[i].ch[ch];
                                sce.coeffs.copy_from_slice(&sce.pcoeffs);
                            }
                        }
                    }
                    its += 1;
                }
            } else {
                break;
            }
        }

        if self.cfg.flags_qscale {
            self.lambda = if self.cfg.global_quality > 0 { self.cfg.global_quality as f32 } else { 120.0 };
        }

        self.pb.put_bits(3, TYPE_END as u64);
        self.pb.flush_put_bits();
        self.last_frame_pb_count = self.pb.put_bits_count();
        atrace!(
            "FINAL lambda={} its={} pbits={}\n",
            hexfloat(self.lambda), its, self.last_frame_pb_count
        );

        if let Some(nmr) = self.nmr.as_mut() {
            let mut counted = 0i32;
            for i in 0..self.channels as usize {
                counted += nmr.counted[i];
            }
            if counted > 0 {
                let side = (self.last_frame_pb_count - counted) as f32;
                if nmr.side_inited {
                    nmr.side_ema += 0.125 * (side - nmr.side_ema);
                } else {
                    nmr.side_ema = side;
                    nmr.side_inited = true;
                }
            }
        }
        let size = self.pb.put_bytes_output();

        // lambda reporting
        {
            let lam = {
                let nmr = self.nmr.as_ref();
                if let Some(n) = nmr {
                    if n.lam_slew > 0.0 && (self.cfg.flags_qscale || self.options.rc == 1) {
                        n.lam_slew
                    } else if n.lam_rc > 0.0 {
                        n.lam_rc
                    } else {
                        self.lambda
                    }
                } else {
                    self.lambda
                }
            };
            self.lambda_sum += lam;
            self.lambda_count += 1;
        }

        self.afq.remove(1024);

        let data = self.pb.output()[..size as usize].to_vec();
        let mut pkt = AVPacket::new(&data);
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        self.pkt_queue.push_back(pkt);
        let _ = frame_bits;
        Ok(())
    }

    /// MPEG-4 sample rate index (for ADTS/ASC framing).
    pub fn samplerate_index(&self) -> i32 {
        self.samplerate_index
    }

    /// ADTS `channel_configuration` (number of channels for mono/stereo layouts).
    pub fn channel_config(&self) -> i32 {
        self.channels
    }

    /// Feed one frame (or `None` to flush) - mirrors `avcodec_send_frame`.
    pub fn send_frame(&mut self, frame: Option<&[Vec<f32>]>) -> Result<()> {
        if self.draining {
            return Err(AVERROR_EOF);
        }
        if !self.pkt_queue.is_empty() {
            return Err(AVERROR_EAGAIN);
        }
        if frame.is_none() {
            self.draining = true;
        }
        self.encode_frame(frame)?;
        self.cfg.frame_num += 1;
        Ok(())
    }

    /// Pull one packet - mirrors `avcodec_receive_packet`.
    pub fn receive_packet(&mut self) -> Result<AVPacket> {
        if let Some(p) = self.pkt_queue.pop_front() {
            return Ok(p);
        }
        if self.draining_done {
            return Err(AVERROR_EOF);
        }
        if self.draining {
            if !self.afq.has_samples() {
                self.draining_done = true;
                return Err(AVERROR_EOF);
            }
            // The C encode loop keeps calling the encoder during draining; the
            // frame counter does not advance here (only avcodec_send_frame does).
            self.encode_frame(None)?;
            if let Some(p) = self.pkt_queue.pop_front() {
                return Ok(p);
            }
            self.draining_done = true;
            return Err(AVERROR_EOF);
        }
        Err(AVERROR_EAGAIN)
    }
}
/* ------------------------------------------------------------------ */
/* Development trace (mirrors the C reference instrumentation)          */
/* ------------------------------------------------------------------ */

pub(crate) mod trace {
    use std::cell::RefCell;
    use std::io::Write;

    thread_local! {
        static OUT: RefCell<Option<std::fs::File>> = const { RefCell::new(None) };
        static OUT_PSY: RefCell<Option<std::fs::File>> = const { RefCell::new(None) };
        static OUT_CODER: RefCell<Option<std::fs::File>> = const { RefCell::new(None) };
    }

    pub fn enabled() -> bool {
        std::env::var_os("AAC_TRACE").is_some()
    }

    pub fn enabled_psy() -> bool {
        std::env::var_os("AAC_TRACE_PSY").is_some()
    }

    pub fn enabled_coder() -> bool {
        std::env::var_os("AAC_TRACE_CODER").is_some()
    }

    pub fn line_coder(s: &str) {
        OUT_CODER.with(|o| {
            let mut o = o.borrow_mut();
            if o.is_none() {
                if let Some(p) = std::env::var_os("AAC_TRACE_CODER") {
                    *o = std::fs::File::create(p).ok();
                }
            }
            if let Some(f) = o.as_mut() {
                let _ = f.write_all(s.as_bytes());
            }
        });
    }

    pub fn line_psy(s: &str) {
        OUT_PSY.with(|o| {
            let mut o = o.borrow_mut();
            if o.is_none() {
                if let Some(p) = std::env::var_os("AAC_TRACE_PSY") {
                    *o = std::fs::File::create(p).ok();
                }
            }
            if let Some(f) = o.as_mut() {
                let _ = f.write_all(s.as_bytes());
            }
        });
    }

    pub fn line(s: &str) {
        OUT.with(|o| {
            let mut o = o.borrow_mut();
            if o.is_none() {
                if let Some(p) = std::env::var_os("AAC_TRACE") {
                    *o = std::fs::File::create(p).ok();
                }
            }
            if let Some(f) = o.as_mut() {
                let _ = f.write_all(s.as_bytes());
            }
        });
    }

    /// C `printf("%a")` for a float (promoted to double) - lowercase hex,
    /// trailing fraction zeros trimmed, signed binary exponent.
    pub fn hexfloat(x: f32) -> String {
        let bits = x.to_bits();
        let neg = bits >> 31 != 0;
        let mut s = String::new();
        if neg {
            s.push('-');
        }
        let e = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x7F_FFFF;
        if e == 0 && frac == 0 {
            s.push_str("0x0p+0");
            return s;
        }
        let (lead, exp) = if e == 0 { (0u32, -126i32) } else { (1u32, e - 127) };
        s.push_str(&format!("0x{lead}"));
        if frac != 0 {
            s.push('.');
            let ext = (frac as u64) << 1;
            let mut digits = String::new();
            for i in 0..6 {
                let nib = ((ext >> (24 - 4 * (i + 1))) & 0xF) as u32;
                digits.push(std::char::from_digit(nib, 16).unwrap());
            }
            s.push_str(digits.trim_end_matches('0'));
        }
        s.push('p');
        if exp >= 0 {
            s.push('+');
        } else {
            s.push('-');
        }
        s.push_str(&exp.abs().to_string());
        s
    }
}

macro_rules! actrace {
    ($($t:tt)*) => {
        if crate::aacenc::trace::enabled_coder() {
            crate::aacenc::trace::line_coder(&format!($($t)*));
        }
    };
}
pub(crate) use actrace;

macro_rules! apsytrace {
    ($($t:tt)*) => {
        if crate::aacenc::trace::enabled_psy() {
            crate::aacenc::trace::line_psy(&format!($($t)*));
        }
    };
}
pub(crate) use apsytrace;

macro_rules! atrace {
    ($($t:tt)*) => {
        if crate::aacenc::trace::enabled() {
            crate::aacenc::trace::line(&format!($($t)*));
        }
    };
}
pub(crate) use atrace;
pub(crate) use trace::hexfloat;