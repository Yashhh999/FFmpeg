//! DTS core decoder - port of FFmpeg release/9.1 `libavcodec/dca.c`
//! (frame header), `dca_core.c` (core syntax, ADPCM, joint subband, HF VQ,
//! float QMF synthesis) and `dca_sample_rate_tab.c`, with tables from
//! `dcadata.c`/`dcahuff.c` in `dca_tables.rs`.
//!
//! Scope: backward-compatible DTS core only. XCH/XXCH/X96 core extensions,
//! EXSS (DTS-HD HRA/MA), XLL and LBR are not decoded; they are skipped like
//! the upstream decoder with `core_only=1`. Output matches the upstream
//! float path: `AV_SAMPLE_FMT_FLTP`, one plane per channel, channel order =
//! upstream `CHANNEL_ORDER_DEFAULT` (WAV order derived from the DCA speaker
//! mask), `nb_samples = npcmblocks * 32`.
//!
//! Supported core features: 16/24-bit source PCM resolutions, any
//! `npcmblocks` multiple of 8 (512/1024 sample frames included), all core
//! sample rates (48k/44.1k/32k included), mono through 5.1 with LFE,
//! sum/difference steering, ADPCM prediction, joint intensity, high
//! frequency VQ, embedded downmix auxiliary data parsing (coefficients are
//! parsed but never applied because no downmix layout is requested).
//!
//! Deliberate simplifications vs. upstream, all documented:
//! - Only the float output path is implemented (upstream default). The
//!   fixed-point path is used by upstream only with `AV_CODEC_FLAG_BITEXACT`
//!   or when falling back from XLL.
//! - Extension sub-streams are ignored (`core_only` behaviour), so the
//!   extension speaker masks / 96 kHz upsampling / ES downmix undo paths
//!   are absent.
//! - `av_fast_malloc` growth semantics are simplified: the subband buffer
//!   is reallocated (zeroed) whenever `npcmblocks` changes. Upstream keeps
//!   the old stride if the allocation still fits; `npcmblocks` is constant
//!   for a stream in practice.
//! - CRC checks are not performed (upstream skips them unless
//!   `err_recognition` has AV_EF_CRCCHECK/AV_EF_CAREFUL, which defaults off).

#[path = "dca_tables.rs"]
mod tables;

use tables::*;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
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
const DCA_AMODE_2F2R: i32 = 8;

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

struct SynthState {
    /// dcadsp_data.u.flt.hist1: circular 512-sample buffer for 32 bands.
    hist1: [f32; 512],
    offset: i32,
    /// dcadsp_data.u.flt.hist2.
    hist2: [f32; 32],
}

impl SynthState {
    fn new() -> Self {
        Self {
            hist1: [0.0; 512],
            offset: 0,
            hist2: [0.0; 32],
        }
    }

    fn reset(&mut self) {
        self.hist1 = [0.0; 512];
        self.offset = 0;
        self.hist2 = [0.0; 32];
    }

    /// synth_filter_float: 32-band float QMF with a full 32-point inverse MDCT.
    fn synth_filter_float(&mut self, window: &[f32; 512], out: &mut [f32; 32], input: &[f32; 32]) {
        let imdct = imdct32(input);
        let off = self.offset as usize;
        self.hist1[off..off + 32].copy_from_slice(&imdct);

        // Reads are relative to hist1 + offset, wrapping once at 512.
        #[inline]
        fn read(buf: &[f32; 512], off: usize, rel: i32) -> f32 {
            let k = off as i32 + rel;
            if k >= 512 {
                buf[(k - 512) as usize]
            } else {
                buf[k as usize]
            }
        }

        for i in 0..16 {
            let mut a = self.hist2[i];
            let mut b = self.hist2[i + 16];
            let mut c = 0.0f32;
            let mut d = 0.0f32;
            let mut j = 0usize;
            while j < 512 - off {
                a += window[i + j] * -read(&self.hist1, off, (15 - i) as i32 + j as i32);
                b += window[i + j + 16] * read(&self.hist1, off, i as i32 + j as i32);
                c += window[i + j + 32] * read(&self.hist1, off, (16 + i) as i32 + j as i32);
                d += window[i + j + 48] * read(&self.hist1, off, (31 - i) as i32 + j as i32);
                j += 64;
            }
            while j < 512 {
                a += window[i + j] * -read(&self.hist1, off, (15 - i) as i32 + j as i32 - 512);
                b += window[i + j + 16] * read(&self.hist1, off, i as i32 + j as i32 - 512);
                c += window[i + j + 32] * read(&self.hist1, off, (16 + i) as i32 + j as i32 - 512);
                d += window[i + j + 48] * read(&self.hist1, off, (31 - i) as i32 + j as i32 - 512);
                j += 64;
            }
            out[i] = a * (1.0 / (1 << 17) as f32);
            out[i + 16] = b * (1.0 / (1 << 17) as f32);
            self.hist2[i] = c;
            self.hist2[i + 16] = d;
        }

        self.offset = (off as i32 - 32) & 511;
    }
}

/// Full inverse MDCT of length 32 (`AV_TX_FLOAT_MDCT`, inverse, len 32,
/// scale 1), the transform `synth_filter_float` consumes. Matches
/// `ff_tx_mdct_naive_inv` in `tx_template.c` exactly.
fn imdct32(input: &[f32; 32]) -> [f32; 32] {
    use std::sync::OnceLock;
    static COS: OnceLock<[[f64; 32]; 32]> = OnceLock::new();
    let cos = COS.get_or_init(|| {
        let phase = std::f64::consts::PI / 128.0;
        let mut m = [[0f64; 32]; 32];
        for n in 0..32usize {
            for j in 0..32usize {
                let a = (2 * j + 1) as f64;
                m[n][j] = if n < 16 {
                    (a * ((64 - 2 * n - 1) as f64) * phase).cos()
                } else {
                    -(a * ((96 + 2 * (n - 16) + 1) as f64) * phase).cos()
                };
            }
        }
        m
    });
    let mut out = [0f32; 32];
    for n in 0..32 {
        let mut sum = 0f64;
        for j in 0..32 {
            sum += cos[n][j] * input[j] as f64;
        }
        out[n] = sum as f32;
    }
    out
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

    // Sample buffers
    subband: Vec<Vec<Vec<i32>>>,
    subband_npcmblocks: i32,
    lfe_samples: Vec<i32>,

    // DSP
    synth: Vec<SynthState>,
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
            subband: Vec::new(),
            subband_npcmblocks: -1,
            lfe_samples: Vec::new(),
            synth: (0..DCA_CHANNELS).map(|_| SynthState::new()).collect(),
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
                        scale = clip23((adj * scale as i64 >> 22) as i32);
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

    fn filter_frame(&mut self) -> Result<AVFrame, i32> {
        let (ch_remap, wav_mask, nch_out) = self.set_channel_layout(self.ch_mask);
        let nsamples = (self.npcmblocks * DCA_PCMBLOCK_SAMPLES) as usize;
        self.output_rate = self.sample_rate;
        self.npcmsamples = nsamples as i32;

        let mut spkr_plane = [-1i32; DCA_SPEAKER_COUNT];
        for (i, &sp) in ch_remap.iter().enumerate() {
            spkr_plane[sp] = i as i32;
        }

        let mut planes: Vec<Vec<f32>> = vec![vec![0f32; nsamples]; nch_out];

        // set_filter_mode(): the mode is always 0 here, and the DSP history
        // starts zeroed, so there is nothing to erase.
        debug_assert_eq!(self.filter_mode, 0);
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
            let plane = spkr_plane[spkr as usize];
            if plane < 0 {
                return Err(-22);
            }
            for j in 0..self.npcmblocks as usize {
                let mut input = [0f32; 32];
                for i in 0..32 {
                    let v = self.subband[ch][i][DCA_ADPCM_COEFFS + j] as f32;
                    input[i] = if (i as i32 - 1) & 2 != 0 { -v } else { v };
                }
                let mut out = [0f32; 32];
                self.synth[ch].synth_filter_float(filter_coeff, &mut out, &input);
                planes[plane as usize][j * 32..j * 32 + 32].copy_from_slice(&out);
            }
        }

        // LFE
        if self.lfe_present != 0 {
            let dec_select = if self.lfe_present == DCA_LFE_FLAG_128 {
                1usize
            } else {
                0
            };
            let plane = spkr_plane[DCA_SPEAKER_LFE1];
            if plane < 0 {
                return Err(-22);
            }
            let factor = 64usize << dec_select;
            let ncoeffs = 8usize >> dec_select;
            let nlfesamples = (self.npcmblocks >> (dec_select as i32 + 1)) as usize;
            let coeff: &[f32; 256] = if dec_select != 0 {
                &LFE_FIR_128
            } else {
                &LFE_FIR_64
            };
            let out = &mut planes[plane as usize];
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
            butterflies(
                &mut planes,
                spkr_plane[DCA_SPEAKER_L],
                spkr_plane[DCA_SPEAKER_R],
                nsamples,
            );
        }
        if self.sumdiff_surround && self.audio_mode >= DCA_AMODE_2F2R {
            butterflies(
                &mut planes,
                spkr_plane[DCA_SPEAKER_Ls],
                spkr_plane[DCA_SPEAKER_Rs],
                nsamples,
            );
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = nch_out as i32;
        frame.sample_rate = self.output_rate;
        frame.nb_samples = nsamples as i32;
        frame.channel_layout = wav_mask;
        frame.time_base = AVRational::new(1, self.output_rate.max(1));
        for (i, p) in planes.iter().enumerate() {
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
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
            dst[i][ofs + j] =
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
                let v = subband[dst_ch][i][ofs + j];
                subband[dst_ch][i][ofs + j] = clip23(mul17(v, scale));
            }
        }
        return;
    }
    let (dst, src) = split_two_mut(subband, dst_ch, src_ch);
    for i in sb_start..sb_end {
        let scale = scale_factors[i];
        for j in 0..len {
            dst[i][ofs + j] = clip23(mul17(src[i][ofs + j], scale));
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

/// float_dsp.c `butterflies_float` on two output planes.
fn butterflies(planes: &mut [Vec<f32>], a: i32, b: i32, len: usize) {
    if a < 0 || b < 0 {
        return;
    }
    let (a, b) = (a as usize, b as usize);
    for i in 0..len {
        let t = planes[a][i] - planes[b][i];
        planes[a][i] += planes[b][i];
        planes[b][i] = t;
    }
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// DTS core decoder (`AV_CODEC_ID_DTS`), float output path.
pub struct DcaDecoder {
    core: DcaCore,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl DcaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            core: DcaCore::new(),
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Normalize to big-endian 16-bit core framing when needed.
        let converted;
        let buf: &[u8] = match u32::from_be_bytes([data[0], data[1], data[2], data[3]]) {
            DCA_SYNCWORD_CORE_BE => data,
            // Pure DTS-HD sub-stream (EXSS) without a core frame: out of scope.
            DCA_SYNCWORD_SUBSTREAM => return Err(AVERROR_INVALIDDATA),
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
        if u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) != DCA_SYNCWORD_CORE_BE {
            // EXSS / DTS-HD sub-stream without a core: out of scope.
            return Err(AVERROR_INVALIDDATA);
        }
        self.core.parse(buf)?;
        self.core.filter_frame()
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

#[cfg(test)]
mod tests {
    use super::*;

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
