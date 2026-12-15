//! ALAC (Apple Lossless Audio Codec) decoder and encoder.
//!
//! Clean-room port of `libavcodec/alac.c` (decoder), `alacenc.c` (encoder),
//! `alac_data.c` (channel tables) and `alacdsp.c` (stereo decorrelation,
//! extra-bit append), plus the Levinson LPC analysis from `lpc.c` /
//! `lpc_functions.h` that the encoder uses for predictor selection.
//!
//! ## Bitstream shape
//!
//! Extradata (the QuickTime "magic cookie") is a 36-byte atom:
//! `size(32) "alac" version(32) frameLength(32) compatibleVersion(8)
//! bitDepth(8) pb(8) mb(8) kb(8) channels(8) maxRun(16) maxFrameBytes(32)
//! avgBitRate(32) sampleRate(32)`. A bare 24-byte `ALACSpecificConfig`
//! (CAF style, no atom header) is also accepted.
//!
//! Each packet is a sequence of elements: `tag(3)` then per-element payload,
//! terminated by `TYPE_END` (7). SCE/LFE carry one channel, CPE two. A CPE
//! may apply stereo interlacing (`shift`, `leftweight`) after the residual
//! decode, and every element may carry "extra bits" (the low bits of
//! 24-bit samples) separately from the rice-coded core.
//!
//! The residual coder is ALAC's adaptive rice variant (`decode_scalar`:
//! unary prefix capped at 9, then `k`-bit suffix with the `x*(2^k-1)`
//! remap), followed by an adaptive FIR predictor whose coefficients are
//! updated from the residual exactly like upstream.
//!
//! ## Supported
//!
//! * Decoder: 16/20/24/32-bit cookies, 1..8 channels, SCE/CPE/LFE elements,
//!   compressed and verbatim elements, adaptive FIR (prediction type 15
//!   double pass included), rice zero-block runs, stereo interlacing.
//!   Output is `s16p` for 16-bit and `s32p` otherwise (upstream format).
//! * Encoder: `s16p`/`s32p` input, 1..8 channels, Levinson LPC predictor
//!   selection (compression level 2, upstream default), fixed predictor
//!   (level 1) and verbatim (level 0) modes, automatic verbatim fallback
//!   when a frame would exceed the maximum coded size.
//!
//! ## Limits
//!
//! * Byte-for-byte encoder parity with upstream was verified for 16/24-bit
//!   mono/stereo and compression levels 0-2, but it is not guaranteed for
//!   every input: frames shorter than 8 samples are emitted verbatim (the
//!   upstream CLI never passes such frames), and the `min/max_prediction_order`
//!   options are not wired into the LPC analysis beyond clamping.
//! * Decoder `extra_bits_bug` (a non-standard Apple workaround option in
//!   upstream) is not exposed; the default (standard) path is implemented.
//! * 20- and 32-bit decode share the S32P path with 24-bit but are not
//!   oracle-covered (no encoder produces them in the oracle).

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::*;
use std::collections::VecDeque;

const ALAC_MAX_CHANNELS: usize = 8;
const ALAC_EXTRADATA_SIZE: usize = 36;

/// `enum AlacRawDataBlockType` (alac_data.h).
pub const TYPE_SCE: u32 = 0;
pub const TYPE_CPE: u32 = 1;
pub const TYPE_CCE: u32 = 2;
pub const TYPE_LFE: u32 = 3;
pub const TYPE_DSE: u32 = 4;
pub const TYPE_PCE: u32 = 5;
pub const TYPE_FIL: u32 = 6;
pub const TYPE_END: u32 = 7;

/// `ff_alac_channel_layout_offsets`: ALAC channel index -> plane index.
const CHANNEL_LAYOUT_OFFSETS: [[u8; ALAC_MAX_CHANNELS]; ALAC_MAX_CHANNELS] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [2, 0, 1, 0, 0, 0, 0, 0],
    [2, 0, 1, 3, 0, 0, 0, 0],
    [2, 0, 1, 3, 4, 0, 0, 0],
    [2, 0, 1, 4, 5, 3, 0, 0],
    [2, 0, 1, 4, 5, 6, 3, 0],
    [2, 6, 7, 0, 1, 4, 5, 3],
];

/// `ff_alac_ch_layouts` masks (channel_layout.h): mono, stereo, 3.0, 4.0,
/// 5.0(back), 5.1(back), 6.1(back), 7.1(wide, back).
const CHANNEL_LAYOUTS: [u64; ALAC_MAX_CHANNELS] = [
    0x4,   // MONO: FC
    0x3,   // STEREO: FL|FR
    0x7,   // SURROUND: FL|FR|FC
    0x107, // 4POINT0: FL|FR|FC|BC
    0x37,  // 5POINT0_BACK: +BL|BR
    0x3F,  // 5POINT1_BACK: +LFE
    0x13F, // 6POINT1_BACK: +BC
    0xFF,  // 7POINT1_WIDE_BACK: FL|FR|FC|LFE|BL|BR|FLC|FRC
];

/// `ff_alac_channel_elements`: per channel count, element sequence.
const CHANNEL_ELEMENTS: [[u32; 5]; ALAC_MAX_CHANNELS] = [
    [TYPE_SCE, 0, 0, 0, 0],
    [TYPE_CPE, 0, 0, 0, 0],
    [TYPE_SCE, TYPE_CPE, 0, 0, 0],
    [TYPE_SCE, TYPE_CPE, TYPE_SCE, 0, 0],
    [TYPE_SCE, TYPE_CPE, TYPE_CPE, 0, 0],
    [TYPE_SCE, TYPE_CPE, TYPE_CPE, TYPE_SCE, 0],
    [TYPE_SCE, TYPE_CPE, TYPE_CPE, TYPE_SCE, TYPE_SCE],
    [TYPE_SCE, TYPE_CPE, TYPE_CPE, TYPE_CPE, TYPE_SCE],
];

/// `AVERROR(ENOSYS)` (errno 38 on the platforms upstream supports).
const AVERROR_ENOSYS: i32 = -38;

/// Parsed ALAC magic cookie (`ALACSpecificConfig` + atom header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlacConfig {
    /// Samples per frame (cookie `frameLength`, upstream `max_samples_per_frame`).
    pub frame_length: u32,
    pub compatible_version: u8,
    /// Bits per sample: 16, 20, 24 or 32.
    pub bit_depth: u8,
    /// Rice history multiplier (`pb`, 40 by default).
    pub history_mult: u8,
    /// Rice initial history (`mb`, 10 by default).
    pub initial_history: u8,
    /// Rice parameter limit (`kb`, 14 by default).
    pub rice_limit: u8,
    pub channels: u8,
    pub max_run: u16,
    pub max_frame_bytes: u32,
    pub avg_bit_rate: u32,
    pub sample_rate: u32,
}

fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

impl AlacConfig {
    /// `alac_set_info`: parse the cookie. Upstream requires >= 36 bytes and
    /// skips the 12-byte atom header; a bare 24-byte config is tolerated
    /// too (CAF stores the `ALACSpecificConfig` without the atom).
    pub fn parse(extradata: &[u8]) -> Result<Self, i32> {
        let cfg: &[u8] = if extradata.len() >= ALAC_EXTRADATA_SIZE {
            &extradata[12..]
        } else if extradata.len() >= 24 {
            extradata
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        let frame_length = be32(&cfg[0..4]);
        if frame_length == 0 || frame_length > 4096 * 4096 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(Self {
            frame_length,
            compatible_version: cfg[4],
            bit_depth: cfg[5],
            history_mult: cfg[6],
            initial_history: cfg[7],
            rice_limit: cfg[8],
            channels: cfg[9],
            max_run: be16(&cfg[10..12]),
            max_frame_bytes: be32(&cfg[12..16]),
            avg_bit_rate: be32(&cfg[16..20]),
            sample_rate: be32(&cfg[20..24]),
        })
    }

    /// Serialize as the 36-byte QuickTime atom the decoder above expects.
    #[must_use]
    pub fn to_atom(self) -> Vec<u8> {
        let mut e = vec![0u8; ALAC_EXTRADATA_SIZE];
        e[0..4].copy_from_slice(&(ALAC_EXTRADATA_SIZE as u32).to_be_bytes());
        e[4..8].copy_from_slice(b"alac");
        e[8..12].copy_from_slice(&0u32.to_be_bytes()); // tag version
        e[12..16].copy_from_slice(&self.frame_length.to_be_bytes());
        e[16] = self.compatible_version;
        e[17] = self.bit_depth;
        e[18] = self.history_mult;
        e[19] = self.initial_history;
        e[20] = self.rice_limit;
        e[21] = self.channels;
        e[22..24].copy_from_slice(&self.max_run.to_be_bytes());
        e[24..28].copy_from_slice(&self.max_frame_bytes.to_be_bytes());
        e[28..32].copy_from_slice(&self.avg_bit_rate.to_be_bytes());
        e[32..36].copy_from_slice(&self.sample_rate.to_be_bytes());
        e
    }
}

// ---------------------------------------------------------------------------
// Shared bit-level helpers
// ---------------------------------------------------------------------------

/// `sign_extend(x, bits)` (mathops.h): two's-complement extract of `bits`.
#[inline]
fn sign_extend(x: i32, bits: i32) -> i32 {
    if bits >= 32 {
        x
    } else {
        (x.wrapping_shl((32 - bits) as u32)) >> (32 - bits)
    }
}

/// `FFDIFFSIGN(v, 0)` = (v > 0) - (v < 0).
#[inline]
fn sign_only(v: i32) -> i32 {
    i32::from(v > 0) - i32::from(v < 0)
}

/// `get_unary_0_9`: unary prefix of 1-bits terminated by a 0, max 9 bits.
#[inline]
fn get_unary_0_9(gb: &mut GetBitContext) -> u32 {
    let mut i = 0u32;
    while i < 9 {
        if gb.get_bits1() == 0 {
            break;
        }
        i += 1;
    }
    i
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// ALAC decoder (`libavcodec/alac.c`).
#[derive(Debug)]
pub struct AlacDecoder {
    config: Option<AlacConfig>,
    channels: usize,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for AlacDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AlacDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: None,
            channels: 0,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// Parsed magic cookie (after `open`).
    #[must_use]
    pub fn config(&self) -> Option<AlacConfig> {
        self.config
    }

    /// Decode one ALAC packet into a frame (upstream `alac_decode_frame`).
    fn decode_packet(&self, cfg: &AlacConfig, data: &[u8], pts: i64) -> Result<Option<AVFrame>, i32> {
        let channels = self.channels;
        let max_samples = cfg.frame_length as usize;
        let mut gb = GetBitContext::init_get_bits(data);

        // Upstream keeps per-channel scratch buffers on the context; they are
        // only live inside one packet, so allocate them here.
        let mut predict_error = [vec![0i32; max_samples], vec![0i32; max_samples]];
        let mut output = [vec![0i32; max_samples], vec![0i32; max_samples]];
        let mut extra_bits_buf = [vec![0i32; max_samples], vec![0i32; max_samples]];
        let mut planes: Vec<Vec<i32>> = vec![Vec::new(); channels];

        let mut nb_samples = 0usize;
        let mut got_end = false;
        let mut ch = 0usize;
        while gb.bits_left() >= 3 {
            let element = gb.get_bits(3);
            if element == TYPE_END {
                got_end = true;
                break;
            }
            if element > TYPE_CPE && element != TYPE_LFE {
                // avpriv_report_missing_feature + AVERROR_PATCHWELCOME
                return Err(AVERROR_PATCHWELCOME);
            }
            let el_channels = if element == TYPE_CPE { 2usize } else { 1 };
            if ch + el_channels > channels
                || CHANNEL_LAYOUT_OFFSETS[channels - 1][ch] as usize + el_channels > channels
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let ret = decode_element(
                cfg,
                &mut gb,
                &mut planes,
                CHANNEL_LAYOUT_OFFSETS[channels - 1][ch] as usize,
                el_channels,
                &mut nb_samples,
                &mut predict_error,
                &mut output,
                &mut extra_bits_buf,
            );
            if let Err(e) = ret {
                // upstream: `if (ret < 0 && get_bits_left(&alac->gb)) return ret;`
                if gb.bits_left() > 0 {
                    return Err(e);
                }
            }
            ch += el_channels;
        }
        if !got_end {
            return Err(AVERROR_INVALIDDATA);
        }
        // Upstream only logs when more than one byte is left; it still returns
        // the packet as consumed. Nothing to do here beyond that tolerance.

        if nb_samples == 0 || ch != channels {
            // "Failed to decode all channels" warning path: no frame.
            return Ok(None);
        }

        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples as i32;
        frame.sample_rate = cfg.sample_rate as i32;
        frame.channels = channels as i32;
        frame.channel_layout = CHANNEL_LAYOUTS[channels - 1];
        frame.format = if cfg.bit_depth == 16 {
            AV_SAMPLE_FMT_S16P
        } else {
            AV_SAMPLE_FMT_S32P
        };
        frame.pts = pts;
        frame.time_base = AVRational::new(1, cfg.sample_rate as i32);
        for (c, plane_samples) in planes.iter_mut().enumerate() {
            if plane_samples.len() < nb_samples {
                plane_samples.resize(nb_samples, 0);
            }
            let bytes: Vec<u8> = match cfg.bit_depth {
                // int32 -> int16 truncation into the s16p plane
                16 => plane_samples
                    .iter()
                    .flat_map(|v| (*v as i16).to_le_bytes())
                    .collect(),
                // 20/24-bit are left-justified in the 32-bit output
                20 => plane_samples
                    .iter()
                    .flat_map(|v| v.wrapping_mul(1 << 12).to_le_bytes())
                    .collect(),
                24 => plane_samples
                    .iter()
                    .flat_map(|v| v.wrapping_mul(1 << 8).to_le_bytes())
                    .collect(),
                _ => plane_samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            frame.linesize[c] = bytes.len() as i32;
            frame.buf[c] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(Some(frame))
    }
}

impl Decoder for AlacDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let cfg = AlacConfig::parse(&par.extradata)?;
        let mut channels = cfg.channels as usize;
        if channels == 0 {
            channels = par.ch_layout.nb_channels.max(0) as usize;
            if channels == 0 {
                return Err(averror(22)); // AVERROR(EINVAL)
            }
        }
        if channels > ALAC_MAX_CHANNELS {
            return Err(AVERROR_PATCHWELCOME);
        }
        match cfg.bit_depth {
            16 | 20 | 24 | 32 => {}
            _ => return Err(AVERROR_PATCHWELCOME),
        }
        if cfg.sample_rate == 0 || cfg.sample_rate > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.config = Some(cfg);
        self.channels = channels;
        self.par = Some(par.clone());
        self.queue.clear();
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let Some(pkt) = packet else {
            self.flushed = true;
            return Ok(());
        };
        let cfg = self.config.ok_or(AVERROR_INVALIDDATA)?;
        if let Some(frame) = self.decode_packet(&cfg, pkt.data(), pkt.pts)? {
            self.queue.push_back(frame);
        }
        Ok(())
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ALAC
    }

    fn name(&self) -> &'static str {
        "alac"
    }
}

/// `decode_scalar`: ALAC's rice-variant value decoder.
fn decode_scalar(gb: &mut GetBitContext, k: i32, bps: i32) -> u32 {
    let mut x = get_unary_0_9(gb);
    if x > 8 {
        // RICE THRESHOLD: alternative encoding, raw sample value
        x = gb.get_bits_long(bps);
    } else if k != 1 {
        let extrabits = gb.show_bits(k);
        // multiply x by 2^k - 1, as part of their strange algorithm
        x = (x << k) - x;
        if extrabits > 1 {
            x += extrabits - 1;
            gb.skip_bits(k);
        } else {
            gb.skip_bits(k - 1);
        }
    }
    x
}

/// `rice_decompress`: adaptive rice residuals with zero-block runs.
fn rice_decompress(
    gb: &mut GetBitContext,
    output: &mut [i32],
    bps: i32,
    history_mult: i32,
    initial_history: u32,
    rice_limit: i32,
) -> Result<(), i32> {
    let nb_samples = output.len();
    let mut history: u32 = initial_history;
    let mut sign_modifier: u32 = 0;
    let hm = history_mult as u32;
    let mut i = 0usize;
    while i < nb_samples {
        if gb.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // calculate rice param and decode next value
        let mut k = av_log2((history >> 9) + 3).min(rice_limit);
        let mut x = decode_scalar(gb, k, bps);
        x = x.wrapping_add(sign_modifier);
        sign_modifier = 0;
        output[i] = ((x >> 1) as i32) ^ -((x & 1) as i32);

        // update the history
        if x > 0xffff {
            history = 0xffff;
        } else {
            history = history
                .wrapping_add(x.wrapping_mul(hm))
                .wrapping_sub((history.wrapping_mul(hm)) >> 9);
        }

        // special case: there may be compressed blocks of 0
        if history < 128 && i + 1 < nb_samples {
            k = (7 - av_log2(history) + ((history + 16) >> 6) as i32).min(rice_limit);
            let mut block_size = decode_scalar(gb, k, 16) as i32;
            if block_size > 0 {
                if block_size >= (nb_samples - i) as i32 {
                    // upstream logs "invalid zero block size" and clamps
                    block_size = (nb_samples - i - 1) as i32;
                }
                for v in &mut output[i + 1..i + 1 + block_size as usize] {
                    *v = 0;
                }
                i += block_size as usize;
            }
            if block_size <= 0xffff {
                sign_modifier = 1;
            }
            history = 0;
        }
        i += 1;
    }
    Ok(())
}

/// `lpc_prediction`: adaptive FIR synthesis (coeffs are updated in place).
fn lpc_prediction(
    error: &[i32],
    out: &mut [i32],
    nb_samples: usize,
    bps: i32,
    lpc_coefs: &mut [i16],
    lpc_order: usize,
    lpc_quant: i32,
) {
    // first sample always copies
    out[0] = error[0];
    if nb_samples <= 1 {
        return;
    }
    if lpc_order == 0 {
        out[1..nb_samples].copy_from_slice(&error[1..nb_samples]);
        return;
    }
    if lpc_order == 31 {
        // simple 1st-order prediction
        for i in 1..nb_samples {
            out[i] = sign_extend(out[i - 1].wrapping_add(error[i]), bps);
        }
        return;
    }

    // read warm-up samples
    let mut i = 1usize;
    while i <= lpc_order && i < nb_samples {
        out[i] = sign_extend(out[i - 1].wrapping_add(error[i]), bps);
        i += 1;
    }

    let mut pred = 0usize;
    while i < nb_samples {
        let mut val: i32 = 0;
        let mut error_val: u32 = error[i] as u32;
        let d: i32 = out[pred];
        pred += 1;

        // LPC prediction (unsigned wrap arithmetic as in C)
        for j in 0..lpc_order {
            let diff = (out[pred + j] as u32).wrapping_sub(d as u32);
            val = val
                .wrapping_add(diff.wrapping_mul(lpc_coefs[j] as i32 as u32) as i32);
        }
        // val = (val + (1LL << (lpc_quant - 1))) >> lpc_quant;  (64-bit)
        val = (((val as i64) + (1i64 << (lpc_quant - 1))) >> lpc_quant) as i32;
        val = val.wrapping_add(d).wrapping_add(error_val as i32);
        out[i] = sign_extend(val, bps);

        // adapt LPC coefficients
        let error_sign = sign_only(error_val as i32);
        if error_sign != 0 {
            let mut j = 0usize;
            while j < lpc_order && (error_val.wrapping_mul(error_sign as u32) as i32) > 0 {
                let mut val = d.wrapping_sub(out[pred + j]);
                let sign = sign_only(val).wrapping_mul(error_sign);
                lpc_coefs[j] = lpc_coefs[j].wrapping_sub(sign as i16);
                val = (val as u32).wrapping_mul(sign as u32) as i32;
                error_val = error_val
                    .wrapping_sub(((val >> lpc_quant) as u32).wrapping_mul(j as u32 + 1));
                j += 1;
            }
        }
        i += 1;
    }
}

/// `decode_element` for one SCE/CPE/LFE element.
#[allow(clippy::too_many_arguments)]
fn decode_element(
    cfg: &AlacConfig,
    gb: &mut GetBitContext,
    planes: &mut [Vec<i32>],
    ch_index: usize,
    channels: usize,
    nb_samples: &mut usize,
    predict_error: &mut [Vec<i32>; 2],
    output: &mut [Vec<i32>; 2],
    extra_bits_buf: &mut [Vec<i32>; 2],
) -> Result<(), i32> {
    gb.skip_bits(4); // element instance tag
    gb.skip_bits(12); // unused header bits

    // the number of output samples is stored in the frame
    let has_size = gb.get_bits1() != 0;
    let mut extra_bits = (gb.get_bits(2) << 3) as i32;
    let bps = cfg.bit_depth as i32 - extra_bits + channels as i32 - 1;
    if bps > 32 {
        return Err(AVERROR_PATCHWELCOME);
    }
    if bps < 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    // whether the frame is compressed
    let is_compressed = gb.get_bits1() == 0;

    let out_samples = if has_size {
        gb.get_bits_long(32)
    } else {
        cfg.frame_length
    };
    if out_samples == 0 || out_samples > cfg.frame_length {
        return Err(AVERROR_INVALIDDATA);
    }
    if *nb_samples == 0 {
        *nb_samples = out_samples as usize;
    } else if out_samples as usize != *nb_samples {
        return Err(AVERROR_INVALIDDATA);
    }
    let n = *nb_samples;

    let mut decorr_shift = 0i32;
    let mut decorr_left_weight = 0i32;

    if is_compressed {
        let mut lpc_coefs = [[0i16; 32]; 2];
        let mut lpc_order = [0usize; 2];
        let mut prediction_type = [0i32; 2];
        let mut lpc_quant = [0i32; 2];
        let mut rice_history_mult = [0i32; 2];

        if cfg.rice_limit == 0 {
            // avpriv_request_sample "Compression with rice limit 0" + ENOSYS
            return Err(AVERROR_ENOSYS);
        }

        decorr_shift = gb.get_bits(8) as i32;
        decorr_left_weight = gb.get_bits(8) as i32;
        if channels == 2 && decorr_left_weight != 0 && decorr_shift > 31 {
            return Err(AVERROR_INVALIDDATA);
        }

        for ch in 0..channels {
            prediction_type[ch] = gb.get_bits(4) as i32;
            lpc_quant[ch] = gb.get_bits(4) as i32;
            rice_history_mult[ch] = gb.get_bits(3) as i32;
            lpc_order[ch] = gb.get_bits(5) as usize;

            if lpc_order[ch] >= cfg.frame_length as usize || lpc_quant[ch] == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            // read the predictor table (bitstream order is reversed)
            for i in (0..lpc_order[ch]).rev() {
                lpc_coefs[ch][i] = gb.get_sbits(16) as i16;
            }
        }

        if extra_bits != 0 {
            if (gb.bits_left() as i64) < (n as i64) * (channels as i64) * (extra_bits as i64) {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..n {
                for ch in 0..channels {
                    extra_bits_buf[ch][i] = gb.get_bits(extra_bits) as i32;
                }
            }
        }
        for ch in 0..channels {
            rice_decompress(
                gb,
                &mut predict_error[ch][..n],
                bps,
                rice_history_mult[ch] * cfg.history_mult as i32 / 4,
                cfg.initial_history as u32,
                cfg.rice_limit as i32,
            )?;

            // adaptive FIR filter
            if prediction_type[ch] == 15 {
                // Prediction type 15 runs the adaptive FIR twice: first with
                // the special-case coef_num = 31, then with the bitstream
                // coefficients. (Not used by the reference encoder.)
                let tmp: Vec<i32> = predict_error[ch][..n].to_vec();
                lpc_prediction(&tmp, &mut predict_error[ch][..n], n, bps, &mut [], 31, 0);
            } else if prediction_type[ch] > 0 {
                // upstream logs "unknown prediction type"
            }
            lpc_prediction(
                &predict_error[ch][..n].to_vec(),
                &mut output[ch][..n],
                n,
                bps,
                &mut lpc_coefs[ch][..lpc_order[ch]],
                lpc_order[ch],
                lpc_quant[ch],
            );
        }
    } else {
        // not compressed, easy case
        let sample_size = cfg.bit_depth as i32;
        if (gb.bits_left() as i64) < (n as i64) * (channels as i64) * (sample_size as i64) {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..n {
            for ch in 0..channels {
                output[ch][i] = gb.get_sbits(sample_size);
            }
        }
        extra_bits = 0;
    }

    // alacdsp: stereo decorrelation then extra-bit append (standard
    // `extra_bit_bug == 0` order; the non-standard pre-decorrelation order is
    // not exposed).
    if channels == 2 {
        if decorr_left_weight != 0 {
            let (first, second) = output.split_at_mut(1);
            decorrelate_stereo(
                &mut first[0][..n],
                &mut second[0][..n],
                decorr_shift,
                decorr_left_weight,
            );
        }
        if extra_bits != 0 {
            for i in 0..n {
                output[0][i] = ((output[0][i] as u32) << extra_bits
                    | extra_bits_buf[0][i] as u32) as i32;
                output[1][i] = ((output[1][i] as u32) << extra_bits
                    | extra_bits_buf[1][i] as u32) as i32;
            }
        }
    } else if extra_bits != 0 {
        for i in 0..n {
            output[0][i] = ((output[0][i] as u32) << extra_bits | extra_bits_buf[0][i] as u32) as i32;
        }
    }

    for ch in 0..channels {
        planes[ch_index + ch] = output[ch][..n].to_vec();
    }
    Ok(())
}

/// `alacdsp.decorrelate_stereo` (uint32 wrap semantics preserved).
fn decorrelate_stereo(a: &mut [i32], b: &mut [i32], decorr_shift: i32, decorr_left_weight: i32) {
    for i in 0..a.len() {
        let aa = a[i] as u32;
        let bb = b[i] as u32;
        // a -= (int)(b * decorr_left_weight) >> decorr_shift;
        let sub = ((bb.wrapping_mul(decorr_left_weight as u32)) as i32) >> decorr_shift;
        let aa2 = aa.wrapping_sub(sub as u32);
        // b += a;
        let bb2 = bb.wrapping_add(aa2);
        a[i] = bb2 as i32;
        b[i] = aa2 as i32;
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

const DEFAULT_FRAME_SIZE: usize = 4096;
const ALAC_ESCAPE_CODE: u32 = 0x1FF;
const ALAC_MAX_LPC_ORDER: usize = 30;
const DEFAULT_MAX_PRED_ORDER: i32 = 6;
const DEFAULT_MIN_PRED_ORDER: i32 = 4;
const ALAC_MAX_LPC_PRECISION: i32 = 9;
const ALAC_MIN_LPC_SHIFT: i32 = 0;
const ALAC_MAX_LPC_SHIFT: i32 = 9;
const MAX_LPC_ORDER: usize = 32;

const ALAC_CHMODE_LEFT_RIGHT: i32 = 0;
const ALAC_CHMODE_LEFT_SIDE: i32 = 1;
const ALAC_CHMODE_RIGHT_SIDE: i32 = 2;
const ALAC_CHMODE_MID_SIDE: i32 = 3;

#[derive(Debug, Clone, Copy)]
struct RiceContext {
    history_mult: i32,
    initial_history: i32,
    k_modifier: i32,
    rice_modifier: i32,
}

#[derive(Debug, Clone, Copy, Default)]
struct AlacLpcContext {
    lpc_order: usize,
    lpc_coeff: [i32; ALAC_MAX_LPC_ORDER + 1],
    lpc_quant: i32,
}

/// ALAC encoder (`libavcodec/alacenc.c`).
#[derive(Debug)]
pub struct AlacEncoder {
    par: Option<AVCodecParameters>,
    channels: usize,
    sample_rate: i32,
    sample_fmt: i32,
    bits_per_raw_sample: i32,
    compression_level: i32,
    min_prediction_order: i32,
    max_prediction_order: i32,
    max_coded_frame_size: usize,
    frame_size: usize,
    verbatim: bool,
    write_sample_size: i32,
    extra_bits: i32,
    sample_buf: [Vec<i32>; 2],
    predictor_buf: [Vec<i32>; 2],
    interlacing_shift: i32,
    interlacing_leftweight: i32,
    rc: RiceContext,
    lpc: [AlacLpcContext; 2],
    extradata: Vec<u8>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
}

impl Default for AlacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AlacEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            channels: 0,
            sample_rate: 0,
            sample_fmt: -1,
            bits_per_raw_sample: 16,
            compression_level: 2,
            min_prediction_order: DEFAULT_MIN_PRED_ORDER,
            max_prediction_order: DEFAULT_MAX_PRED_ORDER,
            max_coded_frame_size: 0,
            frame_size: DEFAULT_FRAME_SIZE,
            verbatim: false,
            write_sample_size: 0,
            extra_bits: 0,
            sample_buf: [vec![0; DEFAULT_FRAME_SIZE], vec![0; DEFAULT_FRAME_SIZE]],
            predictor_buf: [vec![0; DEFAULT_FRAME_SIZE], vec![0; DEFAULT_FRAME_SIZE]],
            interlacing_shift: 0,
            interlacing_leftweight: 0,
            rc: RiceContext {
                history_mult: 40,
                initial_history: 10,
                k_modifier: 14,
                rice_modifier: 4,
            },
            lpc: [AlacLpcContext::default(); 2],
            extradata: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// Upstream `-compression_level` (0 = verbatim, 1 = fixed predictor,
    /// 2 = LPC analysis; default 2).
    pub fn set_compression_level(&mut self, level: i32) {
        self.compression_level = level.clamp(0, 2);
    }

    /// Upstream `min_prediction_order` / `max_prediction_order` options.
    pub fn set_prediction_orders(&mut self, min: i32, max: i32) -> Result<(), i32> {
        if !(1..=ALAC_MAX_LPC_ORDER as i32).contains(&min)
            || !(1..=ALAC_MAX_LPC_ORDER as i32).contains(&max)
            || max < min
        {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        self.min_prediction_order = min;
        self.max_prediction_order = max;
        Ok(())
    }

    /// Magic cookie generated at `open` (36-byte QuickTime atom).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    fn build_extradata(&mut self) {
        let cfg = AlacConfig {
            frame_length: DEFAULT_FRAME_SIZE as u32,
            compatible_version: 0,
            bit_depth: self.bits_per_raw_sample as u8,
            history_mult: if self.compression_level > 0 { self.rc.history_mult as u8 } else { 0 },
            initial_history: if self.compression_level > 0 { self.rc.initial_history as u8 } else { 0 },
            rice_limit: if self.compression_level > 0 { self.rc.k_modifier as u8 } else { 0 },
            channels: self.channels as u8,
            max_run: 0,
            max_frame_bytes: self.max_coded_frame_size as u32,
            avg_bit_rate: (self.sample_rate as u32)
                .wrapping_mul(self.channels as u32)
                .wrapping_mul(self.bits_per_raw_sample as u32),
            sample_rate: self.sample_rate as u32,
        };
        self.extradata = cfg.to_atom();
    }

    /// Read one plane of a frame as i32 samples.
    fn read_plane(&self, frame: &AVFrame, ch: usize, n: usize) -> Vec<i32> {
        let plane = frame.plane(ch);
        match self.sample_fmt {
            AV_SAMPLE_FMT_S32P => (0..n)
                .map(|i| {
                    let o = i * 4;
                    if o + 4 <= plane.len() {
                        i32::from_le_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]])
                    } else {
                        0
                    }
                })
                .collect(),
            _ => (0..n)
                .map(|i| {
                    let o = i * 2;
                    if o + 2 <= plane.len() {
                        i16::from_le_bytes([plane[o], plane[o + 1]]) as i32
                    } else {
                        0
                    }
                })
                .collect(),
        }
    }

    fn encode_one_frame(&mut self, samples: &[&[i32]], frame_size: usize) -> Vec<u8> {
        self.frame_size = frame_size;
        // Tiny frames cannot carry an LPC warm-up; upstream never sees them
        // because the CLI pads/splits, so emit verbatim elements instead.
        self.verbatim = self.compression_level == 0 || frame_size < 8;
        self.extra_bits = if self.verbatim {
            0
        } else {
            self.bits_per_raw_sample - 16
        };
        let max_frame_size = get_max_frame_size(frame_size, self.channels, self.bits_per_raw_sample);
        let mut out = self.write_frame(samples);
        if out.len() > max_frame_size {
            // frame too large. use verbatim mode
            self.verbatim = true;
            self.extra_bits = 0;
            out = self.write_frame(samples);
        }
        out
    }

    fn write_frame(&mut self, samples: &[&[i32]]) -> Vec<u8> {
        let mut pb = PutBitContext::with_capacity(4 * self.max_coded_frame_size);
        let elements = CHANNEL_ELEMENTS[self.channels - 1];
        let map = CHANNEL_LAYOUT_OFFSETS[self.channels - 1];
        let mut ch = 0usize;
        let mut element = 0usize;
        let mut sce = 0usize;
        let mut cpe = 0usize;
        while ch < self.channels {
            if elements[element] == TYPE_CPE {
                let a = samples[map[ch] as usize];
                let b = samples[map[ch + 1] as usize];
                self.write_element(&mut pb, TYPE_CPE, cpe, Some(a), Some(b));
                cpe += 1;
                ch += 2;
            } else {
                let a = samples[map[ch] as usize];
                self.write_element(&mut pb, TYPE_SCE, sce, Some(a), None);
                sce += 1;
                ch += 1;
            }
            element += 1;
        }
        pb.put_bits(3, TYPE_END as u64);
        pb.flush_put_bits();
        pb.output().to_vec()
    }

    fn write_element_header(
        &mut self,
        pb: &mut PutBitContext,
        element: u32,
        instance: usize,
    ) {
        let encode_fs = self.frame_size < DEFAULT_FRAME_SIZE;
        pb.put_bits(3, element as u64); // element type
        pb.put_bits(4, instance as u64); // element instance
        pb.put_bits(12, 0); // unused header bits
        pb.put_bits(1, u64::from(encode_fs)); // sample count is in the header
        pb.put_bits(2, (self.extra_bits >> 3) as u64); // extra bytes (for 24-bit)
        pb.put_bits(1, u64::from(self.verbatim)); // audio block is verbatim
        if encode_fs {
            pb.put_bits32(self.frame_size as u32); // no. of samples in the frame
        }
    }

    fn write_element(
        &mut self,
        pb: &mut PutBitContext,
        element: u32,
        instance: usize,
        samples0: Option<&[i32]>,
        samples1: Option<&[i32]>,
    ) {
        let channels = if element == TYPE_CPE { 2 } else { 1 };
        let empty: &[i32] = &[];
        let samples = [samples0.unwrap_or(empty), samples1.unwrap_or(empty)];

        if self.verbatim {
            self.write_element_header(pb, element, instance);
            // samples are channel-interleaved in verbatim mode
            if self.sample_fmt == AV_SAMPLE_FMT_S32P {
                let shift = 32 - self.bits_per_raw_sample;
                for i in 0..self.frame_size {
                    for j in 0..channels {
                        pb.put_bits(
                            self.bits_per_raw_sample,
                            (samples[j][i] >> shift) as u32 as u64,
                        );
                    }
                }
            } else {
                for i in 0..self.frame_size {
                    for j in 0..channels {
                        pb.put_bits(self.bits_per_raw_sample, samples[j][i] as u32 as u64);
                    }
                }
            }
            return;
        }

        self.write_sample_size =
            self.bits_per_raw_sample - self.extra_bits + channels as i32 - 1;

        // init_sample_buffers
        let shift = if self.sample_fmt == AV_SAMPLE_FMT_S32P {
            32 - self.bits_per_raw_sample
        } else {
            0
        };
        for ch in 0..channels {
            for i in 0..self.frame_size {
                self.sample_buf[ch][i] = samples[ch][i] >> shift;
            }
        }

        self.write_element_header(pb, element, instance);

        // extract extra bits if needed
        if self.extra_bits != 0 {
            let mask = (1u32 << self.extra_bits) - 1;
            for j in 0..channels {
                for i in 0..self.frame_size {
                    self.predictor_buf[j][i] = self.sample_buf[j][i] & mask as i32;
                    self.sample_buf[j][i] >>= self.extra_bits;
                }
            }
        }

        if channels == 2 {
            self.alac_stereo_decorrelation();
        } else {
            self.interlacing_shift = 0;
            self.interlacing_leftweight = 0;
        }
        pb.put_bits(8, self.interlacing_shift as u64);
        pb.put_bits(8, self.interlacing_leftweight as u64);

        for i in 0..channels {
            self.calc_predictor_params(i);
            pb.put_bits(4, 0); // prediction type
            pb.put_bits(4, self.lpc[i].lpc_quant as u64);
            pb.put_bits(3, self.rc.rice_modifier as u64);
            pb.put_bits(5, self.lpc[i].lpc_order as u64);
            // predictor coeff. table
            for j in 0..self.lpc[i].lpc_order {
                pb.put_bits(16, self.lpc[i].lpc_coeff[j] as u32 as u64);
            }
        }

        // write extra bits if needed
        if self.extra_bits != 0 {
            for i in 0..self.frame_size {
                for j in 0..channels {
                    pb.put_bits(self.extra_bits, self.predictor_buf[j][i] as u32 as u64);
                }
            }
        }

        // apply lpc and entropy coding to audio samples
        for i in 0..channels {
            self.alac_linear_predictor(i);
            self.alac_entropy_coder(pb, i);
        }
    }

    fn calc_predictor_params(&mut self, ch: usize) {
        if self.compression_level == 1 {
            self.lpc[ch].lpc_order = 6;
            self.lpc[ch].lpc_quant = 6;
            self.lpc[ch].lpc_coeff[..6]
                .copy_from_slice(&[160, -190, 170, -130, 80, -25]);
        } else {
            let max_order = (self.max_prediction_order as usize).min(self.frame_size.saturating_sub(1)).max(1);
            let min_order = (self.min_prediction_order as usize).min(max_order).max(1);
            let (order, shift, coefs) = lpc_calc_coefs(
                &self.sample_buf[ch][..self.frame_size],
                min_order,
                max_order,
                ALAC_MAX_LPC_PRECISION,
                ALAC_MIN_LPC_SHIFT,
                ALAC_MAX_LPC_SHIFT,
                1,
            );
            // A zero quant is rejected by the decoder (`!lpc_quant`), so fall
            // back to a trivial first-order predictor if quantization ever
            // returns shift 0 (only possible for extreme coefficient values).
            if shift == 0 {
                self.lpc[ch].lpc_order = 1;
                self.lpc[ch].lpc_quant = 1;
                self.lpc[ch].lpc_coeff[0] = 0;
                self.lpc[ch].lpc_coeff[1..].fill(0);
                return;
            }
            self.lpc[ch].lpc_order = order;
            self.lpc[ch].lpc_quant = shift;
            for (dst, src) in self.lpc[ch].lpc_coeff[..order].iter_mut().zip(coefs.iter()) {
                *dst = *src;
            }
        }
    }

    fn alac_stereo_decorrelation(&mut self) {
        let mode = estimate_stereo_mode(
            &self.sample_buf[0][..self.frame_size],
            &self.sample_buf[1][..self.frame_size],
        );
        let n = self.frame_size;
        match mode {
            ALAC_CHMODE_LEFT_RIGHT => {
                self.interlacing_leftweight = 0;
                self.interlacing_shift = 0;
            }
            ALAC_CHMODE_LEFT_SIDE => {
                for i in 0..n {
                    self.sample_buf[1][i] = self.sample_buf[0][i].wrapping_sub(self.sample_buf[1][i]);
                }
                self.interlacing_leftweight = 1;
                self.interlacing_shift = 0;
            }
            ALAC_CHMODE_RIGHT_SIDE => {
                for i in 0..n {
                    let tmp = self.sample_buf[1][i];
                    self.sample_buf[1][i] = self.sample_buf[0][i].wrapping_sub(self.sample_buf[1][i]);
                    self.sample_buf[0][i] = tmp.wrapping_add(self.sample_buf[1][i] >> 31);
                }
                self.interlacing_leftweight = 1;
                self.interlacing_shift = 31;
            }
            ALAC_CHMODE_MID_SIDE => {
                for i in 0..n {
                    let tmp = self.sample_buf[0][i];
                    self.sample_buf[0][i] = (tmp.wrapping_add(self.sample_buf[1][i])) >> 1;
                    self.sample_buf[1][i] = tmp.wrapping_sub(self.sample_buf[1][i]);
                }
                self.interlacing_leftweight = 1;
                self.interlacing_shift = 1;
            }
            _ => {}
        }
    }

    fn alac_linear_predictor(&mut self, ch: usize) {
        let lpc = &mut self.lpc[ch];
        let residual = &mut self.predictor_buf[ch];
        let samples = &self.sample_buf[ch];

        if lpc.lpc_order == 31 {
            residual[0] = samples[0];
            for i in 1..self.frame_size {
                residual[i] = samples[i] - samples[i - 1];
            }
            return;
        }
        if lpc.lpc_order == 0 {
            return;
        }

        let order = lpc.lpc_order;
        let quant = lpc.lpc_quant;
        // warm-up samples
        residual[0] = samples[0];
        for i in 1..=order {
            residual[i] = sign_extend(samples[i].wrapping_sub(samples[i - 1]), self.write_sample_size);
        }
        // perform lpc on remaining samples; `pos` is the C `samples++`.
        for i in (order + 1)..self.frame_size {
            let pos = i - (order + 1);
            let mut sum: i32 = 1 << (quant - 1);
            for j in 0..order {
                sum = sum.wrapping_add(
                    samples[pos + order - j]
                        .wrapping_sub(samples[pos])
                        .wrapping_mul(lpc.lpc_coeff[j]),
                );
            }
            sum >>= quant;
            sum = sum.wrapping_add(samples[pos]);
            residual[i] = sign_extend(samples[pos + order + 1].wrapping_sub(sum), self.write_sample_size);
            let mut res_val = residual[i];
            if res_val != 0 {
                let mut index = order as i32 - 1;
                let neg = res_val < 0;
                while index >= 0 && (if neg { res_val < 0 } else { res_val > 0 }) {
                    let j = index as usize;
                    let val0 = samples[pos].wrapping_sub(samples[pos + order - j]);
                    let mut sign = sign_only(val0);
                    if neg {
                        sign = sign.wrapping_neg();
                    }
                    lpc.lpc_coeff[j] = lpc.lpc_coeff[j].wrapping_sub(sign);
                    let val = val0.wrapping_mul(sign);
                    res_val = res_val.wrapping_sub((val >> quant).wrapping_mul(order as i32 - index));
                    index -= 1;
                }
            }
        }
    }

    fn alac_entropy_coder(&mut self, pb: &mut PutBitContext, ch: usize) {
        let mut history: u32 = self.rc.initial_history as u32;
        let mut sign_modifier: i32 = 0;
        let samples = &self.predictor_buf[ch];
        let hm = self.rc.history_mult as u32;
        let k_mod = self.rc.k_modifier;
        let wss = self.write_sample_size;
        let mut i = 0usize;
        while i < self.frame_size {
            let mut k = av_log2((history >> 9) + 3);
            let s = samples[i];
            i += 1;
            let mut x: i32 = 0i32.wrapping_sub(2i32.wrapping_mul(s)).wrapping_sub(1);
            x ^= x >> 31;
            encode_scalar(pb, x.wrapping_sub(sign_modifier), k, wss, k_mod);
            history = history
                .wrapping_add((x as u32).wrapping_mul(hm))
                .wrapping_sub((history.wrapping_mul(hm)) >> 9);
            sign_modifier = 0;
            if x > 0xffff {
                history = 0xffff;
            }
            if history < 128 && i < self.frame_size {
                let mut block_size: u32 = 0;
                k = 7 - av_log2(history) + ((history + 16) >> 6) as i32;
                // C checks `*samples == 0` before the bound, but the stale read
                // is discarded when i == frame_size; the reordered test is
                // equivalent and cannot index out of bounds.
                while i < self.frame_size && samples[i] == 0 {
                    i += 1;
                    block_size += 1;
                }
                encode_scalar(pb, block_size as i32, k, 16, k_mod);
                sign_modifier = i32::from(block_size <= 0xffff);
                history = 0;
            }
        }
    }
}

/// `get_max_frame_size` (alacenc.c).
fn get_max_frame_size(frame_size: usize, ch: usize, bps: i32) -> usize {
    let header_bits = 23 + if frame_size < DEFAULT_FRAME_SIZE { 32 } else { 0 };
    (header_bits + bps as usize * ch * frame_size + 3).div_ceil(8)
}

/// `encode_scalar` (alacenc.c).
fn encode_scalar(pb: &mut PutBitContext, x: i32, k: i32, write_sample_size: i32, k_modifier: i32) {
    let k = k.min(k_modifier);
    let divisor = (1i32 << k) - 1;
    if divisor <= 0 {
        pb.put_bits(9, ALAC_ESCAPE_CODE as u64);
        pb.put_bits(write_sample_size, x as u32 as u64);
        return;
    }
    let q = x / divisor;
    let r = x % divisor;
    if q > 8 {
        // write escape code and sample value directly
        pb.put_bits(9, ALAC_ESCAPE_CODE as u64);
        pb.put_bits(write_sample_size, x as u32 as u64);
    } else {
        if q != 0 {
            pb.put_bits(q, (1u64 << q) - 1);
        }
        pb.put_bits(1, 0);
        if k != 1 {
            if r > 0 {
                pb.put_bits(k, (r + 1) as u32 as u64);
            } else {
                pb.put_bits(k - 1, 0);
            }
        }
    }
}

/// `estimate_stereo_mode` (alacenc.c): pick the cheapest decorrelation.
fn estimate_stereo_mode(left: &[i32], right: &[i32]) -> i32 {
    let n = left.len().min(right.len());
    let mut sum = [0u64; 4];
    // C `FFABS` is `v >= 0 ? v : -v` (wraps for INT_MIN) and the result is
    // added to a uint64_t, i.e. sign-extended first.
    let ffabs_add = |acc: u64, v: i32| -> u64 {
        let a = if v >= 0 { v } else { v.wrapping_neg() };
        acc.wrapping_add(a as i64 as u64)
    };
    for i in 2..n {
        let lt = left[i].wrapping_sub(2i32.wrapping_mul(left[i - 1])).wrapping_add(left[i - 2]);
        let rt = right[i].wrapping_sub(2i32.wrapping_mul(right[i - 1])).wrapping_add(right[i - 2]);
        sum[2] = ffabs_add(sum[2], lt.wrapping_add(rt) >> 1);
        sum[3] = ffabs_add(sum[3], lt.wrapping_sub(rt));
        sum[0] = ffabs_add(sum[0], lt);
        sum[1] = ffabs_add(sum[1], rt);
    }
    let mut score = [0u64; 4];
    score[0] = sum[0].wrapping_add(sum[1]);
    score[1] = sum[0].wrapping_add(sum[3]);
    score[2] = sum[1].wrapping_add(sum[3]);
    score[3] = sum[2].wrapping_add(sum[3]);
    let mut best = 0;
    for i in 1..4 {
        if score[i] < score[best] {
            best = i;
        }
    }
    best as i32
}

// ---------------------------------------------------------------------------
// LPC analysis (libavcodec/lpc.c + lpc_functions.h, Levinson path)
// ---------------------------------------------------------------------------

/// `lpc_apply_welch_window_c`.
fn lpc_apply_welch_window(data: &[i32], w_data: &mut [f64]) {
    let len = data.len();
    if len == 1 {
        w_data[0] = 0.0;
        return;
    }
    let n2 = len >> 1;
    let c = 2.0 / (len as f64 - 1.0);
    if len & 1 == 1 {
        for i in 0..n2 {
            let mut w = c - i as f64 - 1.0;
            w = 1.0 - w * w;
            w_data[i] = data[i] as f64 * w;
            w_data[len - 1 - i] = data[len - 1 - i] as f64 * w;
        }
        w_data[n2] = 0.0;
        return;
    }
    // even length: C centers both pointers at n2
    for i in 0..n2 {
        let mut w = c - n2 as f64 + i as f64;
        w = 1.0 - w * w;
        w_data[n2 - i - 1] = data[n2 - i - 1] as f64 * w;
        w_data[n2 + i] = data[n2 + i] as f64 * w;
    }
}

/// `lpc_compute_autocorr_c` with the C pointer-offset trick: `data[-1]` is a
/// zeroed scratch slot (windowed_samples is offset into a zeroed buffer).
fn lpc_compute_autocorr(data: &[f64], lag: usize, autoc: &mut [f64]) {
    let len = data.len();
    let at = |i: isize| -> f64 {
        if i < 0 {
            0.0
        } else {
            data.get(i as usize).copied().unwrap_or(0.0)
        }
    };
    let mut j = 0usize;
    while j < lag {
        let mut sum0 = 1.0f64;
        let mut sum1 = 1.0f64;
        for i in j..len {
            sum0 += data[i] * data[i - j];
            sum1 += data[i] * at(i as isize - j as isize - 1);
        }
        autoc[j] = sum0;
        autoc[j + 1] = sum1;
        j += 2;
    }
    if j == lag {
        let mut sum = 1.0f64;
        for i in (j - 1)..len {
            // i == j-1 reads data[-1] (the zeroed scratch slot in C).
            sum += data[i] * at(i as isize - j as isize);
        }
        autoc[j] = sum;
    }
}

/// `compute_lpc_coefs` (Levinson-Durbin) for the normalize/i==0/fail==0 path
/// used by `ff_lpc_calc_coefs`.
fn compute_lpc_coefs(autoc: &[f64], max_order: usize, lpc: &mut [[f64; MAX_LPC_ORDER]; MAX_LPC_ORDER]) {
    let mut err = autoc[0];
    for i in 0..max_order {
        // autoc pointer is offset by one inside compute_lpc_coefs.
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[i - 1][j] * autoc[i - j];
        }
        if err != 0.0 {
            r /= err;
        }
        err *= 1.0 - r * r;
        lpc[i][i] = r;
        for j in 0..(i + 1) >> 1 {
            let f = lpc[i - 1][j];
            let b = lpc[i - 1][i - 1 - j];
            lpc[i][j] = f + r * b;
            lpc[i][i - 1 - j] = b + r * f;
        }
    }
}

/// `quantize_lpc_coefs`.
fn quantize_lpc_coefs(
    lpc_in: &mut [f64],
    order: usize,
    precision: i32,
    lpc_out: &mut [i32],
    min_shift: i32,
    max_shift: i32,
    zero_shift: i32,
) -> i32 {
    let qmax: i32 = (1 << (precision - 1)) - 1;

    let mut cmax = 0.0f64;
    for v in lpc_in.iter().take(order) {
        cmax = cmax.max(v.abs());
    }
    // if maximum value quantizes to zero, return all zeros
    if cmax * f64::from(1 << max_shift) < 1.0 {
        for v in lpc_out.iter_mut().take(order) {
            *v = 0;
        }
        return zero_shift;
    }

    // calculate level shift which scales max coeff to available bits
    let mut sh = max_shift;
    while cmax * f64::from(1 << sh) > qmax as f64 && sh > min_shift {
        sh -= 1;
    }
    // since negative shift values are unsupported in decoder, scale down
    // coefficients instead
    if sh == 0 && cmax > qmax as f64 {
        let scale = qmax as f64 / cmax;
        for v in lpc_in.iter_mut().take(order) {
            *v *= scale;
        }
    }

    // output quantized coefficients and level shift (error is a sum of the
    // residual coefficient-rounding errors; lrintf rounds the f32 value,
    // ties to even)
    let mut error = 0.0f64;
    for i in 0..order {
        error -= lpc_in[i] * f64::from(1 << sh);
        let q = (error as f32).round_ties_even() as i32;
        lpc_out[i] = q.clamp(-qmax, qmax);
        error -= lpc_out[i] as f64;
    }
    sh
}

/// `estimate_best_order`.
fn estimate_best_order(ref_coefs: &[f64], min_order: usize, max_order: usize) -> usize {
    let mut est = min_order;
    let mut i = max_order - 1;
    loop {
        if ref_coefs[i] > 0.10 {
            est = i + 1;
            break;
        }
        if i == min_order - 1 {
            break;
        }
        i -= 1;
    }
    est
}

/// `ff_lpc_calc_coefs` for (LEVINSON, ORDER_METHOD_EST): returns
/// `(optimal_order, shift, quantized coefficients)`.
fn lpc_calc_coefs(
    samples: &[i32],
    min_order: usize,
    max_order: usize,
    precision: i32,
    min_shift: i32,
    max_shift: i32,
    zero_shift: i32,
) -> (usize, i32, [i32; MAX_LPC_ORDER]) {
    let mut windowed = vec![0.0f64; samples.len()];
    lpc_apply_welch_window(samples, &mut windowed);

    let mut autoc = [0.0f64; MAX_LPC_ORDER + 2];
    lpc_compute_autocorr(&windowed, max_order, &mut autoc);

    let mut lpc = [[0.0f64; MAX_LPC_ORDER]; MAX_LPC_ORDER];
    compute_lpc_coefs(&autoc, max_order, &mut lpc);

    let mut ref_coefs = [0.0f64; MAX_LPC_ORDER];
    for i in 0..max_order {
        ref_coefs[i] = lpc[i][i].abs();
    }

    let opt_order = estimate_best_order(&ref_coefs, min_order, max_order);
    let idx = opt_order - 1;
    let mut coefs = [0i32; MAX_LPC_ORDER];
    let shift = quantize_lpc_coefs(
        &mut lpc[idx][..opt_order],
        opt_order,
        precision,
        &mut coefs,
        min_shift,
        max_shift,
        zero_shift,
    );
    (opt_order, shift, coefs)
}

impl Encoder for AlacEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels.max(0) as usize;
        if channels == 0 || channels > ALAC_MAX_CHANNELS {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        if par.sample_rate <= 0 {
            return Err(averror(22));
        }
        self.sample_fmt = par.format;
        match par.format {
            AV_SAMPLE_FMT_S32P => {
                self.bits_per_raw_sample = 24;
            }
            AV_SAMPLE_FMT_S16P => {
                self.bits_per_raw_sample = 16;
            }
            -1 => {
                // Unset format: default to the smallest supported depth.
                self.sample_fmt = AV_SAMPLE_FMT_S16P;
                self.bits_per_raw_sample = 16;
            }
            _ => return Err(averror(22)),
        }
        self.channels = channels;
        self.sample_rate = par.sample_rate;
        self.frame_size = DEFAULT_FRAME_SIZE;
        self.max_coded_frame_size =
            get_max_frame_size(DEFAULT_FRAME_SIZE, channels, self.bits_per_raw_sample);
        self.build_extradata();
        self.par = Some(par.clone());
        self.queue.clear();
        self.flushed = false;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        let Some(frame) = frame else {
            self.flushed = true;
            return Ok(());
        };
        if self.par.is_none() {
            return Err(averror(22));
        }
        let n = frame.nb_samples.max(0) as usize;
        if n == 0 {
            return Ok(());
        }
        let planes: Vec<Vec<i32>> = (0..self.channels)
            .map(|ch| self.read_plane(frame, ch, n))
            .collect();
        let mut pos = 0usize;
        while pos < n {
            let len = (n - pos).min(DEFAULT_FRAME_SIZE);
            let chunk: Vec<&[i32]> = planes.iter().map(|p| &p[pos..pos + len]).collect();
            let out = self.encode_one_frame(&chunk, len);
            let mut pkt = AVPacket::new(&out);
            pkt.pts = if frame.pts == AV_NOPTS_VALUE {
                AV_NOPTS_VALUE
            } else {
                frame.pts + pos as i64
            };
            pkt.duration = len as i64;
            pkt.time_base = AVRational::new(1, self.sample_rate);
            pkt.flags = pkt_flag::KEY;
            self.queue.push_back(pkt);
            pos += len;
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ALAC
    }

    fn name(&self) -> &'static str {
        "alac"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_atom_roundtrip() {
        let cfg = AlacConfig {
            frame_length: 4096,
            compatible_version: 0,
            bit_depth: 16,
            history_mult: 40,
            initial_history: 10,
            rice_limit: 14,
            channels: 2,
            max_run: 255,
            max_frame_bytes: 16388,
            avg_bit_rate: 1411200,
            sample_rate: 44100,
        };
        let atom = cfg.to_atom();
        assert_eq!(atom.len(), 36);
        assert_eq!(&atom[4..8], b"alac");
        assert_eq!(AlacConfig::parse(&atom).unwrap(), cfg);
        // bare ALACSpecificConfig (no atom header) is accepted
        assert_eq!(AlacConfig::parse(&atom[12..]).unwrap(), cfg);
    }

    #[test]
    fn unary_prefix() {
        // bits: 1 1 0 -> prefix 2
        let mut gb = GetBitContext::init_get_bits(&[0b1100_0000]);
        assert_eq!(get_unary_0_9(&mut gb), 2);
        // nine 1-bits cap at 9 without consuming a tenth bit
        let mut gb = GetBitContext::init_get_bits(&[0xFF, 0x80]);
        assert_eq!(get_unary_0_9(&mut gb), 9);
        assert_eq!(gb.get_bits_count(), 9);
    }

    #[test]
    fn sign_extend_matches_c() {
        assert_eq!(sign_extend(0xFFFF, 16), -1);
        assert_eq!(sign_extend(0x7FFF, 16), 32767);
        assert_eq!(sign_extend(-1, 32), -1);
        assert_eq!(sign_extend(3, 3), 3);
        assert_eq!(sign_extend(4, 3), -4);
    }
}
