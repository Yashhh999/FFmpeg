//! Dirac (VC-2) decoder.
//!
//! Clean-room 1:1 Rust port of FFmpeg release/9.1:
//!   libavcodec/diracdec.c       (frame/slice/picture parsing, arithmetic and
//!                                golomb coefficient decoding, motion
//!                                compensation with OBMC, reference frames)
//!   libavcodec/dirac.c         (sequence-header parsing)
//!   libavcodec/dirac_arith.c/.h (arithmetic decoder)
//!   libavcodec/dirac_vlc.c/.h   (interleaved-exp-Golomb byte LUT reader)
//!   libavcodec/dirac_dwt.c, dirac_dwt_template.c, dirac_dwt.h (inverse wavelet)
//!   libavcodec/diracdsp.c/.h   (pixel ops, hpel filter, OBMC, dequant)
//!   libavcodec/diractab.c/.h   (quantiser tables, see `dirac_tables.rs`)
//!   libavcodec/qpeldsp.c + qpel_template.c + hpel_template.c (put/avg
//!                                dirac pixel wrappers)
//!   libavcodec/videodsp_template.c (emulated_edge_mc)
//!   libavcodec/mpegvideoencdsp.c (draw_edges)
//!
//! Supported: the main (long-GOP) syntax and the low-delay / high-quality
//! (VC-2) syntax, 8, 10 and 12 bit, 4:2:0 / 4:2:2 / 4:4:4, all seven wavelets
//! (Deslauriers-Dubuc 9/7 and 13/7, LeGall 5/3, Haar with and without shift,
//! Fidelity, Daubechies 9/7), arithmetic and interleaved-Golomb coefficient
//! coding, custom quantisation matrices, codeblocks, global motion,
//! reference picture weights, B pictures and delayed output.
//!
//! Pixel-exact against FFmpeg 9.1's C reference on every frame of: the FATE
//! `vts.profile-main.drc` sample (arithmetic core syntax, inter/B pictures,
//! reference reordering), the FATE `vts.profile-vc2-low-delay.drc` sample
//! (VC-2 low-delay slices, DC prediction) and VC-2 encoder streams covering
//! 4:2:0/4:2:2/4:4:4 and 8/10/12 bit (see `tests/oracle_dirac.rs`).
//!
//! Limits (matching or exceeding upstream's own restrictions):
//!   * field/interlaced picture coding is rejected (sequence header),
//!     exactly like upstream `av_dirac_parse_sequence_header`;
//!   * at most 5 wavelet decompositions and 32-pixel motion blocks
//!     (`MAX_DWT_LEVELS`, `MAX_BLOCKSIZE`);
//!   * `avctx->max_pixels` is not enforced (the CLI's default is unlimited);
//!     dimensions are still validated against `av_image_check_size2`'s
//!     overflow limits.
//!
//! Single-threaded: FFmpeg's slice threading only reorders independent work,
//! so the output is bit-identical to the C reference.
//!
//! Note: FFmpeg 9.1's x86 SIMD build is not bit-identical to its own C code on
//! one 4:2:2 stream we tested (up to 12 off); this port follows the C
//! reference.
//!
//! Never panics on malformed input: all pixel/coefficient memory accesses go
//! through bounds-checked helpers that behave like a zero-filled address
//! space outside the allocated buffers (C would read unrelated memory; the
//! decoder's own bounds checks keep valid streams inside the allocations).

use rustmpeg_bitstream::{dirac_get_se_golomb, get_interleaved_ue_golomb, GetBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DIRAC;
use rustmpeg_codec_core::codec_par::{color, AVCodecParameters};
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{
    av_clip, av_clip_uint8, av_log2, AVBuffer, AVFrame, AVPacket, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational,
};

#[path = "dirac_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants (diracdec.c, dirac.h, dirac_arith.h)
// ============================================================================

const EDGE_WIDTH: i32 = 16;

/// The spec limits this to 3 for frame coding, but in practice can be as
/// high as 6.
const MAX_REFERENCE_FRAMES: usize = 8;
/// Limit for main profile for frame coding (TODO: field coding).
const MAX_DELAY: usize = 5;
const MAX_FRAMES: usize = MAX_REFERENCE_FRAMES + MAX_DELAY + 1;
const MAX_BLOCKSIZE: i32 = 32;
/// The spec limits the number of wavelet decompositions to 4 for both level
/// 1 (VC-2) and 128 (long-gop default); 5 is the maximum before >16-bit
/// buffers are needed (dirac.h MAX_DWT_LEVELS).
const MAX_DWT_LEVELS: usize = 5;
const MAX_DECOMPOSITIONS: usize = 8;
const DIRAC_MAX_QUANT_INDEX: i32 = 116;

/// `DiracBlock->ref` flags: if set then the block does MC from the given ref.
const DIRAC_REF_MASK_REF1: u8 = 1;
const DIRAC_REF_MASK_REF2: u8 = 2;
const DIRAC_REF_MASK_GLOBAL: u8 = 4;

/// Value of Picture.reference when Picture is not a reference picture, but
/// is held for delayed output.
const DELAYED_PIC_REF: i32 = 4;

/// `DATA_UNIT_HEADER_SIZE` (9.6 Parse Info Header Syntax).
const DATA_UNIT_HEADER_SIZE: usize = 13;

// Parse codes ([DIRAC_STD] Table 9.1 / VC-2 Table 10.1).
const DIRAC_PCODE_SEQ_HEADER: u8 = 0x00;
const DIRAC_PCODE_END_SEQ: u8 = 0x10;
const DIRAC_PCODE_AUX: u8 = 0x20;

/// `CALC_PADDING(size, depth)`.
#[inline]
const fn calc_padding(size: i32, depth: i32) -> i32 {
    ((size + (1 << depth) - 1) >> depth) << depth
}

/// `DIVRNDUP(a, b)`.
#[inline]
const fn divrndup(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// `FFMIN(a, b)`.
#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

/// `FFMAX(a, b)`.
#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// `av_clip_uintp2_c(a, p)`.
#[inline]
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        (((!a) >> 31) as u32) & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

/// `avpriv_mirror(x, w)` (libavutil/common.h) - mirror without the modulo.
#[inline]
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    while (x as u32) > (w as u32) {
        x = -x;
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

/// `mid_pred(a, b, c)` (mathops.h).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if b > a {
        if c > b {
            b
        } else if c > a {
            c
        } else {
            a
        }
    } else if c > a {
        a
    } else if c > b {
        c
    } else {
        b
    }
}

/// `FFSIGN(x)`.
#[inline]
fn ffsign(x: i32) -> i32 {
    if x > 0 {
        1
    } else if x < 0 {
        -1
    } else {
        0
    }
}

// ============================================================================
// Byte-addressable sample memory
//
// C walks raw pointers through wavelet, coefficient and frame buffers. The
// port keeps `Vec<u8>` storage plus signed byte offsets, and reads/writes
// through these helpers so every access is bounds checked (never a panic).
// ============================================================================

#[inline]
fn ld_i16(buf: &[u8], off: isize) -> i32 {
    if off < 0 {
        return 0;
    }
    let o = off as usize;
    match (buf.get(o), buf.get(o + 1)) {
        (Some(&a), Some(&b)) => i16::from_ne_bytes([a, b]) as i32,
        _ => 0,
    }
}

#[inline]
fn st_i16(buf: &mut [u8], off: isize, v: i32) {
    if off < 0 {
        return;
    }
    let o = off as usize;
    if o + 1 < buf.len() {
        buf[o..o + 2].copy_from_slice(&(v as i16).to_ne_bytes());
    } else if let Some(slot) = buf.get_mut(o) {
        *slot = (v as i16).to_ne_bytes()[0];
    }
}

#[inline]
fn ld_i32(buf: &[u8], off: isize) -> i32 {
    if off < 0 {
        return 0;
    }
    let o = off as usize;
    match (
        buf.get(o),
        buf.get(o + 1),
        buf.get(o + 2),
        buf.get(o + 3),
    ) {
        (Some(&a), Some(&b), Some(&c), Some(&d)) => i32::from_ne_bytes([a, b, c, d]),
        _ => 0,
    }
}

#[inline]
fn st_i32(buf: &mut [u8], off: isize, v: i32) {
    if off < 0 {
        return;
    }
    let o = off as usize;
    if o + 3 < buf.len() {
        buf[o..o + 4].copy_from_slice(&v.to_ne_bytes());
    } else if let Some(slot) = buf.get_mut(o) {
        *slot = v.to_ne_bytes()[0];
    }
}

/// `AV_WN16`/`AV_WN32` coefficient store selected by `pshift`.
#[inline]
fn st_coeff(buf: &mut [u8], off: isize, pshift: i32, v: i32) {
    if pshift != 0 {
        st_i32(buf, off, v);
    } else {
        st_i16(buf, off, v);
    }
}

/// `AV_RN16`/`AV_RN32` coefficient load selected by `pshift`.
#[inline]
fn ld_coeff(buf: &[u8], off: isize, pshift: i32) -> i32 {
    if pshift != 0 {
        ld_i32(buf, off)
    } else {
        ld_i16(buf, off)
    }
}

/// Bytes per coefficient sample (`1 << (pshift + 1)`).
#[inline]
fn coeff_size(pshift: i32) -> isize {
    (2i32 << pshift) as isize
}

// ============================================================================
// Sequence header (libavcodec/dirac.c)
// ============================================================================

const AVERROR_EINVAL: i32 = -22;

/// 12-bit planar YUV formats (AVPixelFormat values; the repo's `pixfmt`
/// module only exports the 10-bit ones).
const AV_PIX_FMT_YUV420P12: i32 = 123;
const AV_PIX_FMT_YUV422P12: i32 = 127;
const AV_PIX_FMT_YUV444P12: i32 = 131;

/// `ff_mpeg12_frame_rate_tab[16]` (mpeg12framerate.c).
static MPEG12_FRAME_RATE_TAB: [AVRational; 16] = [
    AVRational { num: 0, den: 0 },
    AVRational { num: 24000, den: 1001 },
    AVRational { num: 24, den: 1 },
    AVRational { num: 25, den: 1 },
    AVRational { num: 30000, den: 1001 },
    AVRational { num: 30, den: 1 },
    AVRational { num: 50, den: 1 },
    AVRational { num: 60000, den: 1001 },
    AVRational { num: 60, den: 1 },
    AVRational { num: 15, den: 1 },
    AVRational { num: 5, den: 1 },
    AVRational { num: 10, den: 1 },
    AVRational { num: 12, den: 1 },
    AVRational { num: 15, den: 1 },
    AVRational { num: 0, den: 0 },
    AVRational { num: 0, den: 0 },
];

/// `dirac_frame_rate[]` ([DIRAC_STD] Table 10.3 values 9-10).
static DIRAC_FRAME_RATE: [AVRational; 2] = [
    AVRational { num: 15000, den: 1001 },
    AVRational { num: 25, den: 2 },
];

/// `dirac_preset_aspect_ratios[]` ([DIRAC_STD] Table 10.4).
static DIRAC_PRESET_ASPECT_RATIOS: [AVRational; 6] = [
    AVRational { num: 1, den: 1 },
    AVRational { num: 10, den: 11 },
    AVRational { num: 12, den: 11 },
    AVRational { num: 40, den: 33 },
    AVRational { num: 16, den: 11 },
    AVRational { num: 4, den: 3 },
];

/// `pixel_range_presets[]` ([DIRAC_STD] Table 10.5): (bit depth, range).
static PIXEL_RANGE_PRESETS: [(u8, i32); 4] = [
    (8, color::RANGE_JPEG),
    (8, color::RANGE_MPEG),
    (10, color::RANGE_MPEG),
    (12, color::RANGE_MPEG),
];

/// `dirac_primaries[]`.
static DIRAC_PRIMARIES: [i32; 3] = [color::PRIM_BT709, color::PRIM_SMPTE170M, color::PRIM_BT470BG];

/// `dirac_color_presets[]`: (primaries, colorspace, transfer).
static DIRAC_COLOR_PRESETS: [(i32, i32, i32); 5] = [
    (color::PRIM_BT709, color::SPC_BT709, color::TRC_BT709),
    (color::PRIM_SMPTE170M, color::SPC_BT470BG, color::TRC_BT709),
    (color::PRIM_BT470BG, color::SPC_BT470BG, color::TRC_BT709),
    (color::PRIM_BT709, color::SPC_BT709, color::TRC_BT709),
    (color::PRIM_BT709, color::SPC_BT709, color::TRC_UNSPECIFIED), // DCinema
];

/// `dirac_pix_fmt[][3]` ([DIRAC_STD] Table 10.2): indexed by
/// `[chroma_format][pixel_range_index - 2]`.
static DIRAC_PIX_FMT: [[i32; 3]; 3] = [
    [AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV444P12],
    [AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV422P12],
    [AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P12],
];

/// `dirac_source_params` defaults per base video format (Table 10.1).
#[derive(Clone, Copy, Default)]
struct DiracSourceParams {
    width: u32,
    height: u32,
    chroma_format: u8,
    interlaced: u8,
    top_field_first: u8,
    frame_rate_index: u8,
    aspect_ratio_index: u8,
    clean_width: u16,
    clean_height: u16,
    clean_left_offset: u16,
    clean_right_offset: u16,
    pixel_range_index: u8,
    color_spec_index: u8,
}

const fn dsp(
    width: u32,
    height: u32,
    chroma_format: u8,
    interlaced: u8,
    top_field_first: u8,
    frame_rate_index: u8,
    aspect_ratio_index: u8,
    clean_width: u16,
    clean_height: u16,
    clean_left_offset: u16,
    clean_right_offset: u16,
    pixel_range_index: u8,
    color_spec_index: u8,
) -> DiracSourceParams {
    DiracSourceParams {
        width,
        height,
        chroma_format,
        interlaced,
        top_field_first,
        frame_rate_index,
        aspect_ratio_index,
        clean_width,
        clean_height,
        clean_left_offset,
        clean_right_offset,
        pixel_range_index,
        color_spec_index,
    }
}

/// `dirac_source_parameters_defaults[]` (21 entries, upstream order).
static DIRAC_SOURCE_PARAMETERS_DEFAULTS: [DiracSourceParams; 21] = [
    dsp(640, 480, 2, 0, 0, 1, 1, 640, 480, 0, 0, 1, 0),
    dsp(176, 120, 2, 0, 0, 9, 2, 176, 120, 0, 0, 1, 1),
    dsp(176, 144, 2, 0, 1, 10, 3, 176, 144, 0, 0, 1, 2),
    dsp(352, 240, 2, 0, 0, 9, 2, 352, 240, 0, 0, 1, 1),
    dsp(352, 288, 2, 0, 1, 10, 3, 352, 288, 0, 0, 1, 2),
    dsp(704, 480, 2, 0, 0, 9, 2, 704, 480, 0, 0, 1, 1),
    dsp(704, 576, 2, 0, 1, 10, 3, 704, 576, 0, 0, 1, 2),
    dsp(720, 480, 1, 1, 0, 4, 2, 704, 480, 8, 0, 3, 1),
    dsp(720, 576, 1, 1, 1, 3, 3, 704, 576, 8, 0, 3, 2),
    dsp(1280, 720, 1, 0, 1, 7, 1, 1280, 720, 0, 0, 3, 3),
    dsp(1280, 720, 1, 0, 1, 6, 1, 1280, 720, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 1, 1, 4, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 1, 1, 3, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 0, 1, 7, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 0, 1, 6, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(2048, 1080, 0, 0, 1, 2, 1, 2048, 1080, 0, 0, 4, 4),
    dsp(4096, 2160, 0, 0, 1, 2, 1, 4096, 2160, 0, 0, 4, 4),
    dsp(3840, 2160, 1, 0, 1, 7, 1, 3840, 2160, 0, 0, 3, 3),
    dsp(3840, 2160, 1, 0, 1, 6, 1, 3840, 2160, 0, 0, 3, 3),
    dsp(7680, 4320, 1, 0, 1, 7, 1, 3840, 2160, 0, 0, 3, 3),
    dsp(7680, 4320, 1, 0, 1, 6, 1, 3840, 2160, 0, 0, 3, 3),
];

/// `AVDiracSeqHeader` (fields this port observes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiracSeqHeader {
    pub width: u32,
    pub height: u32,
    pub chroma_format: u8,
    pub interlaced: u8,
    pub top_field_first: u8,
    pub frame_rate_index: u8,
    pub aspect_ratio_index: u8,
    pub clean_width: u16,
    pub clean_height: u16,
    pub clean_left_offset: u16,
    pub clean_right_offset: u16,
    pub pixel_range_index: u8,
    pub color_spec_index: u8,
    pub profile: i32,
    pub level: i32,
    pub framerate: AVRational,
    pub sample_aspect_ratio: AVRational,
    pub pix_fmt: i32,
    pub color_range: i32,
    pub color_primaries: i32,
    pub color_trc: i32,
    pub colorspace: i32,
    pub version_major: i32,
    pub version_minor: i32,
    pub bit_depth: i32,
}

impl Default for DiracSeqHeader {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            chroma_format: 0,
            interlaced: 0,
            top_field_first: 0,
            frame_rate_index: 0,
            aspect_ratio_index: 0,
            clean_width: 0,
            clean_height: 0,
            clean_left_offset: 0,
            clean_right_offset: 0,
            pixel_range_index: 0,
            color_spec_index: 0,
            profile: 0,
            level: 0,
            framerate: AVRational { num: 0, den: 0 },
            sample_aspect_ratio: AVRational { num: 0, den: 0 },
            pix_fmt: -1,
            color_range: color::RANGE_UNSPECIFIED,
            color_primaries: color::PRIM_UNSPECIFIED,
            color_trc: color::TRC_UNSPECIFIED,
            colorspace: color::SPC_UNSPECIFIED,
            version_major: 0,
            version_minor: 0,
            bit_depth: 0,
        }
    }
}

/// `av_pix_fmt_get_chroma_sub_sample(pix_fmt, &hshift, &vshift)` for the
/// planar YUV formats this decoder supports.
fn chroma_sub_sample(pix_fmt: i32) -> Option<(i32, i32)> {
    match pix_fmt {
        AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUV420P10LE | AV_PIX_FMT_YUV420P12 => Some((1, 1)),
        AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUV422P10LE | AV_PIX_FMT_YUV422P12 => Some((1, 0)),
        AV_PIX_FMT_YUV444P | AV_PIX_FMT_YUV444P10LE | AV_PIX_FMT_YUV444P12 => Some((0, 0)),
        _ => None,
    }
}

/// `parse_source_parameters` (dirac.c).
fn parse_source_parameters(dsh: &mut DiracSeqHeader, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
    let mut frame_rate = AVRational { num: 0, den: 0 };
    let mut luma_depth: u32 = 8;

    if gb.get_bits1() != 0 {
        dsh.width = get_interleaved_ue_golomb(gb);
        dsh.height = get_interleaved_ue_golomb(gb);
    }

    if gb.get_bits1() != 0 {
        dsh.chroma_format = get_interleaved_ue_golomb(gb) as u8;
    }
    if u32::from(dsh.chroma_format) > 2 {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits1() != 0 {
        dsh.interlaced = get_interleaved_ue_golomb(gb) as u8;
    }
    if u32::from(dsh.interlaced) > 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits1() != 0 {
        dsh.frame_rate_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.frame_rate_index) > 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dsh.frame_rate_index == 0 {
            frame_rate.num = get_interleaved_ue_golomb(gb) as i32;
            frame_rate.den = get_interleaved_ue_golomb(gb) as i32;
        }
    }
    if dsh.frame_rate_index > 0 {
        if dsh.frame_rate_index <= 8 {
            frame_rate = MPEG12_FRAME_RATE_TAB[dsh.frame_rate_index as usize];
        } else {
            frame_rate = DIRAC_FRAME_RATE[(dsh.frame_rate_index - 9) as usize];
        }
    }
    dsh.framerate = frame_rate;

    if gb.get_bits1() != 0 {
        dsh.aspect_ratio_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.aspect_ratio_index) > 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dsh.aspect_ratio_index == 0 {
            dsh.sample_aspect_ratio.num = get_interleaved_ue_golomb(gb) as i32;
            dsh.sample_aspect_ratio.den = get_interleaved_ue_golomb(gb) as i32;
        }
    }
    if dsh.aspect_ratio_index > 0 {
        dsh.sample_aspect_ratio = DIRAC_PRESET_ASPECT_RATIOS[(dsh.aspect_ratio_index - 1) as usize];
    }

    if gb.get_bits1() != 0 {
        dsh.clean_width = get_interleaved_ue_golomb(gb) as u16;
        dsh.clean_height = get_interleaved_ue_golomb(gb) as u16;
        dsh.clean_left_offset = get_interleaved_ue_golomb(gb) as u16;
        dsh.clean_right_offset = get_interleaved_ue_golomb(gb) as u16;
    }

    if gb.get_bits1() != 0 {
        dsh.pixel_range_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.pixel_range_index) > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dsh.pixel_range_index == 0 {
            let luma_offset = get_interleaved_ue_golomb(gb);
            luma_depth = (av_log2(get_interleaved_ue_golomb(gb)) + 1) as u32;
            let _chroma_offset = get_interleaved_ue_golomb(gb);
            let _chroma_excursion = get_interleaved_ue_golomb(gb);
            dsh.color_range = if luma_offset != 0 {
                color::RANGE_MPEG
            } else {
                color::RANGE_JPEG
            };
        }
    }
    if dsh.pixel_range_index > 0 {
        let idx = (dsh.pixel_range_index - 1) as usize;
        luma_depth = u32::from(PIXEL_RANGE_PRESETS[idx].0);
        dsh.color_range = PIXEL_RANGE_PRESETS[idx].1;
    }

    dsh.bit_depth = luma_depth as i32;

    // Full range 8 bits uses the same pix_fmts as limited range 8 bits.
    if dsh.pixel_range_index == 1 {
        dsh.pixel_range_index += 1;
    }

    if u32::from(dsh.pixel_range_index) < 2 {
        return Err(AVERROR_INVALIDDATA);
    }

    dsh.pix_fmt = DIRAC_PIX_FMT[dsh.chroma_format as usize][(dsh.pixel_range_index - 2) as usize];
    let (chroma_x_shift, chroma_y_shift) = chroma_sub_sample(dsh.pix_fmt).ok_or(AVERROR_EINVAL)?;
    if dsh.width % (1 << chroma_x_shift) != 0 || dsh.height % (1 << chroma_y_shift) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits1() != 0 {
        dsh.color_spec_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.color_spec_index) > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let idx = dsh.color_spec_index as usize;
        dsh.color_primaries = DIRAC_COLOR_PRESETS[idx].0;
        dsh.colorspace = DIRAC_COLOR_PRESETS[idx].1;
        dsh.color_trc = DIRAC_COLOR_PRESETS[idx].2;

        if dsh.color_spec_index == 0 {
            if gb.get_bits1() != 0 {
                let i = get_interleaved_ue_golomb(gb) as usize;
                if i < 3 {
                    dsh.color_primaries = DIRAC_PRIMARIES[i];
                }
            }
            if gb.get_bits1() != 0 {
                let i = get_interleaved_ue_golomb(gb);
                if i == 0 {
                    dsh.colorspace = color::SPC_BT709;
                } else if i == 1 {
                    dsh.colorspace = color::SPC_BT470BG;
                }
            }
            if gb.get_bits1() != 0 && get_interleaved_ue_golomb(gb) == 0 {
                dsh.color_trc = color::TRC_BT709;
            }
        }
    } else {
        let idx = dsh.color_spec_index as usize;
        dsh.color_primaries = DIRAC_COLOR_PRESETS[idx].0;
        dsh.colorspace = DIRAC_COLOR_PRESETS[idx].1;
        dsh.color_trc = DIRAC_COLOR_PRESETS[idx].2;
    }

    Ok(())
}

/// `av_dirac_parse_sequence_header` (libavcodec/dirac.c).
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an over-long buffer, `AVERROR_INVALIDDATA` for an
/// unsupported base video format, chroma format, scan format, frame rate,
/// aspect ratio, pixel range, colour specification, non-square-pixel
/// chroma-subsampled dimensions or a non-zero picture coding mode.
pub fn parse_sequence_header(buf: &[u8]) -> Result<DiracSeqHeader, i32> {
    // init_get_bits8 rejects byte_size < 0 or > INT_MAX / 8.
    if buf.len() > (i32::MAX / 8) as usize {
        return Err(AVERROR_EINVAL);
    }
    let mut gb = GetBitContext::init_get_bits(buf);
    let mut dsh = DiracSeqHeader::default();

    dsh.version_major = get_interleaved_ue_golomb(&mut gb) as i32;
    dsh.version_minor = get_interleaved_ue_golomb(&mut gb) as i32;
    dsh.profile = get_interleaved_ue_golomb(&mut gb) as i32;
    dsh.level = get_interleaved_ue_golomb(&mut gb) as i32;
    let video_format = get_interleaved_ue_golomb(&mut gb);
    if video_format > 20 {
        return Err(AVERROR_INVALIDDATA);
    }

    {
        let def = &DIRAC_SOURCE_PARAMETERS_DEFAULTS[video_format as usize];
        dsh.width = def.width;
        dsh.height = def.height;
        dsh.chroma_format = def.chroma_format;
        dsh.interlaced = def.interlaced;
        dsh.top_field_first = def.top_field_first;
        dsh.frame_rate_index = def.frame_rate_index;
        dsh.aspect_ratio_index = def.aspect_ratio_index;
        dsh.clean_width = def.clean_width;
        dsh.clean_height = def.clean_height;
        dsh.clean_left_offset = def.clean_left_offset;
        dsh.clean_right_offset = def.clean_right_offset;
        dsh.pixel_range_index = def.pixel_range_index;
        dsh.color_spec_index = def.color_spec_index;
    }

    parse_source_parameters(&mut dsh, &mut gb)?;

    // picture_coding_mode: 0 for fields, 1 for frames (only fields supported).
    let picture_coding_mode = get_interleaved_ue_golomb(&mut gb);
    if picture_coding_mode != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(dsh)
}

/// `DiracArith` (dirac_arith.h): adaptive binary arithmetic decoder over a
/// byte range of the packet. `pos`/`end` stand in for the C `bytestream` /
/// `bytestream_end` pointers (both are byte offsets into the packet).
#[derive(Clone)]
struct DiracArith {
    low: u32,
    range: u16,
    counter: i16,
    pos: usize,
    end: isize,
    contexts: [u16; DIRAC_CTX_COUNT],
    error: i32,
    overread: i32,
}

impl DiracArith {
    fn new() -> Self {
        Self {
            low: 0,
            range: 0,
            counter: 0,
            pos: 0,
            end: 0,
            contexts: [0; DIRAC_CTX_COUNT],
            error: 0,
            overread: 0,
        }
    }

    /// `ff_dirac_init_arith_decoder(c, gb, length)`.
    fn init(&mut self, gb: &mut GetBitContext<'_>, length: i32) {
        let data = gb.buffer();
        gb.align_get_bits();

        let length = ffmin(length, gb.bits_left() / 8);

        self.pos = (gb.get_bits_count() / 8) as usize;
        self.end = self.pos as isize + length as isize;
        gb.skip_bits_long(length * 8);

        self.low = 0;
        for _ in 0..4 {
            self.low <<= 8;
            if (self.pos as isize) < self.end {
                self.low |= data.get(self.pos).copied().unwrap_or(0) as u32;
                self.pos += 1;
            } else {
                self.low |= 0xff;
            }
        }

        self.counter = -16;
        self.range = 0xffff;
        self.error = 0;
        self.overread = 0;
        self.contexts = [0x8000; DIRAC_CTX_COUNT];
    }

    /// `renorm(c)` (HAVE_FAST_CLZ branch).
    #[inline]
    fn renorm(&mut self) {
        let r = self.range as i32;
        let shift = 14 - av_log2((r - 1) as u32) + ((r - 1) >> 15);
        let shift = shift.max(0);
        self.low = self.low.wrapping_shl(shift as u32);
        self.range = ((self.range as u32) << (shift as u32)) as u16;
        self.counter = self.counter.wrapping_add(shift as i16);
    }

    /// `bytestream_get_be16` with zero fill past the packet end.
    #[inline]
    fn read_be16(&mut self, data: &[u8]) -> u32 {
        let a = data.get(self.pos).copied().unwrap_or(0) as u32;
        let b = data.get(self.pos + 1).copied().unwrap_or(0) as u32;
        self.pos += 2;
        (a << 8) | b
    }

    /// `refill(c)`: the spec defines overread bits to be 1, and streams rely
    /// on this.
    #[inline]
    fn refill(&mut self, data: &[u8]) {
        let mut counter = self.counter as i32;

        if counter >= 0 {
            let mut new = self.read_be16(data);

            if (self.pos as isize) > self.end {
                new |= 0xff;
                if (self.pos as isize) > self.end + 1 {
                    new |= 0xff00;
                }

                self.pos = self.end.max(0) as usize;
                self.overread += 1;
                if self.overread > 4 {
                    self.error = AVERROR_INVALIDDATA;
                }
            }

            self.low = self.low.wrapping_add((new as u32) << counter);
            counter -= 16;
        }
        self.counter = counter as i16;
    }

    /// `dirac_get_arith_bit(c, ctx)`.
    fn get_bit(&mut self, ctx: usize, data: &[u8]) -> i32 {
        let prob_zero = self.contexts[ctx] as i32;
        let range = self.range as i32;
        let mut low = self.low;
        let mut range = range;

        let range_times_prob = (range * prob_zero) >> 16;

        let bit: i32;
        if (low >> 16) as i32 >= range_times_prob {
            bit = 1;
            low = low.wrapping_sub((range_times_prob as u32) << 16);
            range -= range_times_prob;
        } else {
            bit = 0;
            range = range_times_prob;
        }

        // ff_dirac_prob_branchless[prob_zero>>8][bit]:
        //   [i][0] = dirac_prob[255-i], [i][1] = -dirac_prob[i]
        let i = (prob_zero >> 8) as usize;
        let delta: i16 = if bit != 0 {
            -(DIRAC_PROB[i] as i32) as i16
        } else {
            DIRAC_PROB[255 - i] as i16
        };
        self.contexts[ctx] = self.contexts[ctx].wrapping_add(delta as u16);

        self.low = low;
        self.range = range as u16;

        self.renorm();
        self.refill(data);
        bit
    }

    /// `dirac_get_arith_uint(c, follow_ctx, data_ctx)`.
    fn get_uint(&mut self, follow_ctx: usize, data_ctx: usize, data: &[u8]) -> i32 {
        let mut ret = 1i32;
        let mut follow_ctx = follow_ctx;
        while self.get_bit(follow_ctx, data) == 0 {
            if ret >= 0x4000_0000 {
                self.error = AVERROR_INVALIDDATA;
                return -1;
            }
            ret <<= 1;
            ret += self.get_bit(data_ctx, data);
            follow_ctx = DIRAC_NEXT_CTX[follow_ctx] as usize;
        }
        ret - 1
    }

    /// `dirac_get_arith_int(c, follow_ctx, data_ctx)`.
    fn get_int(&mut self, follow_ctx: usize, data_ctx: usize, data: &[u8]) -> i32 {
        let ret = self.get_uint(follow_ctx, data_ctx, data);
        if ret != 0 && self.get_bit(data_ctx + 1, data) != 0 {
            -ret
        } else {
            ret
        }
    }
}

// ============================================================================
// Interleaved-exp-Golomb coefficient reader (libavcodec/dirac_vlc.c)
// ============================================================================

/// Accumulator semantics of the C reader: `uint16_t` for the 8-bit path and
/// `uint32_t` for the 10-bit path (each shift/or truncates to that width).
trait GolombAcc: Copy {
    fn zero() -> Self;
    fn from_u8(v: u8) -> Self;
    fn shl_or(self, bits: u8, add: i16) -> Self;
    fn finish(self, sign: i8) -> Self;
    fn flush_value(self) -> u32;
    fn as_u32(self) -> u32;
}

impl GolombAcc for u16 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn from_u8(v: u8) -> Self {
        u16::from(v)
    }
    #[inline]
    fn shl_or(self, bits: u8, add: i16) -> Self {
        self.wrapping_shl(u32::from(bits)) | (add as u16)
    }
    #[inline]
    fn finish(self, sign: i8) -> Self {
        // (val - 1) * sign in int arithmetic, truncated to the element size.
        let m = self.wrapping_sub(1);
        if sign == 0 {
            0
        } else if sign < 0 {
            0u16.wrapping_sub(m)
        } else {
            m
        }
    }
    #[inline]
    fn flush_value(self) -> u32 {
        (u32::from(self) << 1) | 1
    }
    #[inline]
    fn as_u32(self) -> u32 {
        u32::from(self)
    }
}

impl GolombAcc for u32 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn from_u8(v: u8) -> Self {
        u32::from(v)
    }
    #[inline]
    fn shl_or(self, bits: u8, add: i16) -> Self {
        self.wrapping_shl(u32::from(bits)) | (add as u32)
    }
    #[inline]
    fn finish(self, sign: i8) -> Self {
        let m = self.wrapping_sub(1);
        if sign == 0 {
            0
        } else if sign < 0 {
            0u32.wrapping_sub(m)
        } else {
            m
        }
    }
    #[inline]
    fn flush_value(self) -> u32 {
        self.wrapping_shl(1) | 1
    }
    #[inline]
    fn as_u32(self) -> u32 {
        self
    }
}

/// Output element type of the C reader (`int16_t` or `int32_t`).
trait GolombOut: Copy {
    type Acc: GolombAcc;
    fn from_acc(v: Self::Acc) -> Self;
    fn from_val(v: i16) -> Self;
    fn from_flush(v: u32) -> Self;
}

impl GolombOut for i16 {
    type Acc = u16;
    #[inline]
    fn from_acc(v: u16) -> Self {
        v as i16
    }
    #[inline]
    fn from_val(v: i16) -> Self {
        v
    }
    #[inline]
    fn from_flush(v: u32) -> Self {
        v as i16
    }
}

impl GolombOut for i32 {
    type Acc = u32;
    #[inline]
    fn from_acc(v: u32) -> Self {
        v as i32
    }
    #[inline]
    fn from_val(v: i16) -> Self {
        v as i32
    }
    #[inline]
    fn from_flush(v: u32) -> Self {
        v as i32
    }
}

/// `ff_dirac_golomb_read_16bit` / `ff_dirac_golomb_read_32bit` (dirac_vlc.c):
/// walk the byte LUT, expanding interleaved exp-Golomb coefficients.
fn golomb_read<T: GolombOut>(data: &[u8], bytes: usize, dst: &mut [T], coeffs: usize) -> usize
where
    T::Acc: GolombAcc,
{
    let mut lut = DIRAC_GOLOMB_LUT[data.first().copied().unwrap_or(0) as usize];
    let mut di: usize = 0;
    let mut val = T::Acc::zero();
    let mut pos: usize = 1;

    // One expansion of the C PROCESS_VALS macro; returns true where C would
    // `return coeffs` (destination full).
    let mut step = |lut: &mut LutState,
                    val: &mut T::Acc,
                    di: &mut usize,
                    pos: &mut usize|
     -> bool {
        *val = val.shl_or(lut.val0_bits, lut.val0);
        let v0 = val.finish(lut.sign);
        if let Some(slot) = dst.get_mut(*di) {
            *slot = T::from_acc(v0);
        }
        for (k, v) in [lut.val1, lut.val2, lut.val3, lut.val4].iter().enumerate() {
            if let Some(slot) = dst.get_mut(*di + 1 + k) {
                *slot = T::from_val(*v);
            }
        }
        for k in 5..8 {
            if let Some(slot) = dst.get_mut(*di + k) {
                *slot = T::from_val(0);
            }
        }
        if lut.num != 0 {
            *val = T::Acc::from_u8(lut.val);
        }
        *di += lut.num as usize;
        if *di >= coeffs {
            return true;
        }
        let byte = data.get(*pos).copied().unwrap_or(0) as usize;
        *pos += 1;
        *lut = DIRAC_GOLOMB_LUT[lut.state as usize + byte];
        false
    };

    let mut i = 1usize;
    while i < bytes {
        if step(&mut lut, &mut val, &mut di, &mut pos) {
            return coeffs;
        }
        i += 1;
    }

    // Reader needs to be flushed.
    if step(&mut lut, &mut val, &mut di, &mut pos) {
        return coeffs;
    }

    // Still short of coeffs - try to guess and at least output what we have.
    if lut.state != STATE_START {
        let v = if lut.state != STATE_SIGN {
            val.flush_value()
        } else {
            val.as_u32()
        };
        let out = 0u32.wrapping_sub(v.wrapping_sub(1));
        if let Some(slot) = dst.get_mut(di) {
            *slot = T::from_flush(out);
        }
        di += 1;
    }

    di
}

/// `ff_dirac_golomb_read_16bit`.
fn golomb_read_16(data: &[u8], bytes: usize, dst: &mut [i16], coeffs: usize) -> usize {
    golomb_read(data, bytes, dst, coeffs)
}

/// `ff_dirac_golomb_read_32bit`.
fn golomb_read_32(data: &[u8], bytes: usize, dst: &mut [i32], coeffs: usize) -> usize {
    golomb_read(data, bytes, dst, coeffs)
}

// ============================================================================
// Inverse wavelet transform (libavcodec/dirac_dwt.c + dirac_dwt_template.c)
// ============================================================================

/// Sample type of the DWT buffers: `int16_t` for 8-bit video, `int32_t` for
/// 10/12-bit (`TYPE` in dirac_dwt_template.c).
trait DwtSample: Copy {
    const SIZE: isize;
    fn load(buf: &[u8], off: isize) -> Self;
    fn store(buf: &mut [u8], off: isize, v: Self);
    fn as_i32(self) -> i32;
    fn wrap(v: i32) -> Self;
}

impl DwtSample for i16 {
    const SIZE: isize = 2;
    #[inline]
    fn load(buf: &[u8], off: isize) -> Self {
        ld_i16(buf, off) as i16
    }
    #[inline]
    fn store(buf: &mut [u8], off: isize, v: Self) {
        st_i16(buf, off, v as i32);
    }
    #[inline]
    fn as_i32(self) -> i32 {
        self as i32
    }
    #[inline]
    fn wrap(v: i32) -> Self {
        v as i16
    }
}

impl DwtSample for i32 {
    const SIZE: isize = 4;
    #[inline]
    fn load(buf: &[u8], off: isize) -> Self {
        ld_i32(buf, off)
    }
    #[inline]
    fn store(buf: &mut [u8], off: isize, v: Self) {
        st_i32(buf, off, v);
    }
    #[inline]
    fn as_i32(self) -> i32 {
        self
    }
    #[inline]
    fn wrap(v: i32) -> Self {
        v
    }
}

// --- lifting macros (dirac_dwt.h), computed in i32 with C's unsigned
// --- intermediate semantics and truncated at the TYPE store.

#[inline]
fn c53i_l0(b0: i32, b1: i32, b2: i32) -> i32 {
    b1.wrapping_sub(b0.wrapping_add(b2).wrapping_add(2) >> 2)
}

#[inline]
fn c53i_h0(b0: i32, b1: i32, b2: i32) -> i32 {
    b1.wrapping_add(b0.wrapping_add(b2).wrapping_add(1) >> 1)
}

#[inline]
fn cdd97i_h0(b0: i32, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
    let t = (b1 as u32)
        .wrapping_mul(9)
        .wrapping_add((b3 as u32).wrapping_mul(9))
        .wrapping_sub(b4 as u32)
        .wrapping_sub(b0 as u32)
        .wrapping_add(8) as i32
        >> 4;
    (b2 as u32).wrapping_add(t as u32) as i32
}

#[inline]
fn cdd137i_l0(b0: i32, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
    let t = (b1 as u32)
        .wrapping_mul(9)
        .wrapping_add((b3 as u32).wrapping_mul(9))
        .wrapping_sub(b4 as u32)
        .wrapping_sub(b0 as u32)
        .wrapping_add(16) as i32
        >> 5;
    (b2 as u32).wrapping_sub(t as u32) as i32
}

#[inline]
fn chaar_l0(b0: i32, b1: i32) -> i32 {
    b0.wrapping_sub((b1 as u32).wrapping_add(1) as i32 >> 1)
}

#[inline]
fn chaar_h0(b0: i32, b1: i32) -> i32 {
    b0.wrapping_add(b1)
}

#[inline]
fn cfid_h0(v: [i32; 8], b4: i32) -> i32 {
    let inner = (v[0] as u32)
        .wrapping_add(v[7] as u32)
        .wrapping_mul(-2i32 as u32)
        .wrapping_add((v[1] as u32).wrapping_add(v[6] as u32).wrapping_mul(10))
        .wrapping_add((v[2] as u32).wrapping_add(v[5] as u32).wrapping_mul(-25i32 as u32))
        .wrapping_add((v[3] as u32).wrapping_add(v[4] as u32).wrapping_mul(81))
        .wrapping_add(128);
    (b4 as u32).wrapping_add(((inner as i32) >> 8) as u32) as i32
}

#[inline]
fn cfid_l0(v: [i32; 8], b4: i32) -> i32 {
    let inner = (v[0] as u32)
        .wrapping_add(v[7] as u32)
        .wrapping_mul(-8i32 as u32)
        .wrapping_add((v[1] as u32).wrapping_add(v[6] as u32).wrapping_mul(21))
        .wrapping_add((v[2] as u32).wrapping_add(v[5] as u32).wrapping_mul(-46i32 as u32))
        .wrapping_add((v[3] as u32).wrapping_add(v[4] as u32).wrapping_mul(161))
        .wrapping_add(128);
    (b4 as u32).wrapping_sub(((inner as i32) >> 8) as u32) as i32
}

#[inline]
fn cdaub_l1(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(1817)
        .wrapping_add(2048) as i32
        >> 12;
    (b1 as u32).wrapping_sub(t as u32) as i32
}

#[inline]
fn cdaub_h1(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(113)
        .wrapping_add(64) as i32
        >> 7;
    (b1 as u32).wrapping_sub(t as u32) as i32
}

#[inline]
fn cdaub_l0(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(217)
        .wrapping_add(2048) as i32
        >> 12;
    (b1 as u32).wrapping_add(t as u32) as i32
}

#[inline]
fn cdaub_h0(b0: i32, b1: i32, b2: i32) -> i32 {
    let t = (b0 as u32)
        .wrapping_add(b2 as u32)
        .wrapping_mul(6497)
        .wrapping_add(2048) as i32
        >> 12;
    (b1 as u32).wrapping_add(t as u32) as i32
}

// --- vertical compose

fn vert_53i_l0<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, o2: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        S::store(buf, o1 + x, S::wrap(c53i_l0(b0, b1, b2)));
    }
}

fn vert_53i_h0<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, o2: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        S::store(buf, o1 + x, S::wrap(c53i_h0(b0, b1, b2)));
    }
}

fn vert_dd97i_h0<S: DwtSample>(
    buf: &mut [u8],
    o0: isize,
    o1: isize,
    o2: isize,
    o3: isize,
    o4: isize,
    width: i32,
) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        let b3 = S::load(buf, o3 + x).as_i32();
        let b4 = S::load(buf, o4 + x).as_i32();
        S::store(buf, o2 + x, S::wrap(cdd97i_h0(b0, b1, b2, b3, b4)));
    }
}

fn vert_dd137i_l0<S: DwtSample>(
    buf: &mut [u8],
    o0: isize,
    o1: isize,
    o2: isize,
    o3: isize,
    o4: isize,
    width: i32,
) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        let b3 = S::load(buf, o3 + x).as_i32();
        let b4 = S::load(buf, o4 + x).as_i32();
        S::store(buf, o2 + x, S::wrap(cdd137i_l0(b0, b1, b2, b3, b4)));
    }
}

fn vert_haar<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let n0 = chaar_l0(b0, b1);
        S::store(buf, o0 + x, S::wrap(n0));
        let n1 = chaar_h0(b1, n0);
        S::store(buf, o1 + x, S::wrap(n1));
    }
}

fn vert_fidelity_h0<S: DwtSample>(buf: &mut [u8], dst: isize, b: [isize; 8], width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let mut v = [0i32; 8];
        for (k, o) in b.iter().enumerate() {
            v[k] = S::load(buf, o + x).as_i32();
        }
        let d = S::load(buf, dst + x).as_i32();
        S::store(buf, dst + x, S::wrap(cfid_h0(v, d)));
    }
}

fn vert_fidelity_l0<S: DwtSample>(buf: &mut [u8], dst: isize, b: [isize; 8], width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let mut v = [0i32; 8];
        for (k, o) in b.iter().enumerate() {
            v[k] = S::load(buf, o + x).as_i32();
        }
        let d = S::load(buf, dst + x).as_i32();
        S::store(buf, dst + x, S::wrap(cfid_l0(v, d)));
    }
}

fn vert_daub_l0<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, o2: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        S::store(buf, o1 + x, S::wrap(cdaub_l0(b0, b1, b2)));
    }
}

fn vert_daub_h0<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, o2: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        S::store(buf, o1 + x, S::wrap(cdaub_h0(b0, b1, b2)));
    }
}

fn vert_daub_l1<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, o2: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        S::store(buf, o1 + x, S::wrap(cdaub_l1(b0, b1, b2)));
    }
}

fn vert_daub_h1<S: DwtSample>(buf: &mut [u8], o0: isize, o1: isize, o2: isize, width: i32) {
    for i in 0..width {
        let x = i as isize * S::SIZE;
        let b0 = S::load(buf, o0 + x).as_i32();
        let b1 = S::load(buf, o1 + x).as_i32();
        let b2 = S::load(buf, o2 + x).as_i32();
        S::store(buf, o1 + x, S::wrap(cdaub_h1(b0, b1, b2)));
    }
}

// --- horizontal compose

fn horiz_interleave<S: DwtSample>(
    b: &mut [u8],
    boff: isize,
    s0: isize,
    s1: isize,
    temp: &mut [u8],
    w2: i32,
    add: i32,
    shift: i32,
) {
    for i in 0..w2 {
        let x = i as isize * S::SIZE;
        let v0 = S::load(temp, s0 + x).as_i32().wrapping_add(add) >> shift;
        let v1 = S::load(temp, s1 + x).as_i32().wrapping_add(add) >> shift;
        S::store(b, boff + 2 * x, S::wrap(v0));
        S::store(b, boff + (2 * x + S::SIZE), S::wrap(v1));
    }
}

fn horiz_dirac53i<S: DwtSample>(b: &mut [u8], boff: isize, temp: &mut [u8], toff: isize, w: i32) {
    let w2 = w >> 1;
    let es = S::SIZE;
    let bl = |buf: &[u8], i: i32| S::load(buf, boff + i as isize * es).as_i32();
    let tl = |buf: &[u8], i: i32| S::load(buf, toff + i as isize * es).as_i32();
    S::store(temp, toff, S::wrap(c53i_l0(bl(b, w2), bl(b, 0), bl(b, w2))));
    for x in 1..w2 {
        let v = c53i_l0(bl(b, x + w2 - 1), bl(b, x), bl(b, x + w2));
        S::store(temp, toff + x as isize * es, S::wrap(v));
        let h = c53i_h0(tl(temp, x - 1), bl(b, x + w2 - 1), tl(temp, x));
        S::store(temp, toff + (x + w2 - 1) as isize * es, S::wrap(h));
    }
    let h = c53i_h0(tl(temp, w2 - 1), bl(b, w - 1), tl(temp, w2 - 1));
    S::store(temp, toff + (w - 1) as isize * es, S::wrap(h));

    horiz_interleave::<S>(b, boff, toff, toff + w2 as isize * es, temp, w2, 1, 1);
}

fn horiz_dd97i<S: DwtSample>(b: &mut [u8], boff: isize, tmp: &mut [u8], toff: isize, w: i32) {
    let w2 = w >> 1;
    let es = S::SIZE;
    let bl = |buf: &[u8], i: i32| S::load(buf, boff + i as isize * es).as_i32();
    let tl = |buf: &[u8], i: i32| S::load(buf, toff + i as isize * es).as_i32();
    S::store(tmp, toff, S::wrap(c53i_l0(bl(b, w2), bl(b, 0), bl(b, w2))));
    for x in 1..w2 {
        let v = c53i_l0(bl(b, x + w2 - 1), bl(b, x), bl(b, x + w2));
        S::store(tmp, toff + x as isize * es, S::wrap(v));
    }
    // extend the edges
    let t0 = tl(tmp, 0);
    S::store(tmp, toff - es, S::wrap(t0));
    let tm = tl(tmp, w2 - 1);
    S::store(tmp, toff + (w2 + 1) as isize * es, S::wrap(tm));
    S::store(tmp, toff + w2 as isize * es, S::wrap(tm));

    for x in 0..w2 {
        let h0 = (tl(tmp, x).wrapping_add(1)) >> 1;
        S::store(b, boff + 2 * x as isize * es, S::wrap(h0));
        let hh = cdd97i_h0(tl(tmp, x - 1), tl(tmp, x), bl(b, x + w2), tl(tmp, x + 1), tl(tmp, x + 2));
        S::store(b, boff + (2 * x + 1) as isize * es, S::wrap((hh.wrapping_add(1)) >> 1));
    }
}

fn horiz_dd137i<S: DwtSample>(b: &mut [u8], boff: isize, tmp: &mut [u8], toff: isize, w: i32) {
    let w2 = w >> 1;
    let es = S::SIZE;
    let bl = |buf: &[u8], i: i32| S::load(buf, boff + i as isize * es).as_i32();
    let tl = |buf: &[u8], i: i32| S::load(buf, toff + i as isize * es).as_i32();

    let v = cdd137i_l0(bl(b, w2), bl(b, w2), bl(b, 0), bl(b, w2), bl(b, w2 + 1));
    S::store(tmp, toff, S::wrap(v));
    let v = cdd137i_l0(bl(b, w2), bl(b, w2), bl(b, 1), bl(b, w2 + 1), bl(b, w2 + 2));
    S::store(tmp, toff + es, S::wrap(v));
    for x in 2..w2 - 1 {
        let v = cdd137i_l0(
            bl(b, x + w2 - 2),
            bl(b, x + w2 - 1),
            bl(b, x),
            bl(b, x + w2),
            bl(b, x + w2 + 1),
        );
        S::store(tmp, toff + x as isize * es, S::wrap(v));
    }
    let v = cdd137i_l0(bl(b, w - 3), bl(b, w - 2), bl(b, w2 - 1), bl(b, w - 1), bl(b, w - 1));
    S::store(tmp, toff + (w2 - 1) as isize * es, S::wrap(v));

    let t0 = tl(tmp, 0);
    S::store(tmp, toff - es, S::wrap(t0));
    let tm = tl(tmp, w2 - 1);
    S::store(tmp, toff + (w2 + 1) as isize * es, S::wrap(tm));
    S::store(tmp, toff + w2 as isize * es, S::wrap(tm));

    for x in 0..w2 {
        let h0 = (tl(tmp, x).wrapping_add(1)) >> 1;
        S::store(b, boff + 2 * x as isize * es, S::wrap(h0));
        let hh = cdd97i_h0(tl(tmp, x - 1), tl(tmp, x), bl(b, x + w2), tl(tmp, x + 1), tl(tmp, x + 2));
        S::store(b, boff + (2 * x + 1) as isize * es, S::wrap((hh.wrapping_add(1)) >> 1));
    }
}

fn horiz_haari<S: DwtSample>(
    b: &mut [u8],
    boff: isize,
    temp: &mut [u8],
    toff: isize,
    w: i32,
    shift: i32,
) {
    let w2 = w >> 1;
    let es = S::SIZE;
    for x in 0..w2 {
        let bx = S::load(b, boff + x as isize * es).as_i32();
        let bxw = S::load(b, boff + (x + w2) as isize * es).as_i32();
        let l0 = chaar_l0(bx, bxw);
        S::store(temp, toff + x as isize * es, S::wrap(l0));
        let h0 = chaar_h0(bxw, l0);
        S::store(temp, toff + (x + w2) as isize * es, S::wrap(h0));
    }
    horiz_interleave::<S>(b, boff, toff, toff + w2 as isize * es, temp, w2, shift, shift);
}

fn horiz_fidelityi<S: DwtSample>(b: &mut [u8], boff: isize, tmp: &mut [u8], toff: isize, w: i32) {
    let w2 = w >> 1;
    let es = S::SIZE;
    for x in 0..w2 {
        let mut v = [0i32; 8];
        for (i, vv) in v.iter_mut().enumerate() {
            let idx = av_clip(x - 3 + i as i32, 0, w2 - 1);
            *vv = S::load(b, boff + idx as isize * es).as_i32();
        }
        let b4 = S::load(b, boff + (x + w2) as isize * es).as_i32();
        let r = cfid_h0(v, b4);
        S::store(tmp, toff + x as isize * es, S::wrap(r));
    }

    for x in 0..w2 {
        let mut v = [0i32; 8];
        for (i, vv) in v.iter_mut().enumerate() {
            let idx = av_clip(x - 4 + i as i32, 0, w2 - 1);
            *vv = S::load(tmp, toff + idx as isize * es).as_i32();
        }
        let b4 = S::load(b, boff + x as isize * es).as_i32();
        let r = cfid_l0(v, b4);
        S::store(tmp, toff + (x + w2) as isize * es, S::wrap(r));
    }

    horiz_interleave::<S>(b, boff, toff + w2 as isize * es, toff, tmp, w2, 0, 0);
}

fn horiz_daub97i<S: DwtSample>(b: &mut [u8], boff: isize, temp: &mut [u8], toff: isize, w: i32) {
    let w2 = w >> 1;
    let es = S::SIZE;
    let bl = |buf: &[u8], i: i32| S::load(buf, boff + i as isize * es).as_i32();
    let tl = |buf: &[u8], i: i32| S::load(buf, toff + i as isize * es).as_i32();

    S::store(temp, toff, S::wrap(cdaub_l1(bl(b, w2), bl(b, 0), bl(b, w2))));
    for x in 1..w2 {
        let v = cdaub_l1(bl(b, x + w2 - 1), bl(b, x), bl(b, x + w2));
        S::store(temp, toff + x as isize * es, S::wrap(v));
        let h = cdaub_h1(tl(temp, x - 1), bl(b, x + w2 - 1), tl(temp, x));
        S::store(temp, toff + (x + w2 - 1) as isize * es, S::wrap(h));
    }
    let h = cdaub_h1(tl(temp, w2 - 1), bl(b, w - 1), tl(temp, w2 - 1));
    S::store(temp, toff + (w - 1) as isize * es, S::wrap(h));


    // second stage combined with interleave and shift
    let mut b0 = cdaub_l0(tl(temp, w2), tl(temp, 0), tl(temp, w2));
    let mut b2 = b0;
    S::store(b, boff, S::wrap(!((!b0) >> 1)));
    for x in 1..w2 {
        b2 = cdaub_l0(tl(temp, x + w2 - 1), tl(temp, x), tl(temp, x + w2));
        let b1 = cdaub_h0(b0, tl(temp, x + w2 - 1), b2);
        S::store(b, boff + (2 * x - 1) as isize * es, S::wrap(!((!b1) >> 1)));
        S::store(b, boff + (2 * x) as isize * es, S::wrap(!((!b2) >> 1)));
        b0 = b2;
    }
    // C: b[w-1] = ~((~COMPOSE_DAUB97iH0(b2, temp[w-1], b2)) >> 1);
    // COMPOSE_DAUB97iH0 yields unsigned, so the inner shift is logical.
    let v = cdaub_h0(b2, tl(temp, w - 1), b2) as u32;
    let last = !((!v) >> 1);
    S::store(b, boff + (w - 1) as isize * es, S::wrap(last as i32));
}

#[inline]
fn ult(a: i32, b: i32) -> bool {
    (a as u32) < (b as u32)
}

/// Wavelet type selected by `wavelet_idx + 2` (`enum dwt_type`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DwtKind {
    Dd97,
    Legall53,
    Dd137,
    Haar0,
    Haar1,
    Fidelity,
    Daub97,
}

/// `DWTCompose`.
#[derive(Clone, Copy)]
struct DwtCs {
    b: [isize; 8],
    y: i32,
}

impl Default for DwtCs {
    fn default() -> Self {
        Self { b: [0; 8], y: 0 }
    }
}

/// `DWTContext`.
struct DwtCtx {
    kind: DwtKind,
    buffer: isize,
    width: i32,
    height: i32,
    stride: i32,
    decomposition_count: i32,
    support: i32,
    cs: [DwtCs; MAX_DECOMPOSITIONS],
}

impl Default for DwtCtx {
    fn default() -> Self {
        Self {
            kind: DwtKind::Legall53,
            buffer: 0,
            width: 0,
            height: 0,
            stride: 0,
            decomposition_count: 0,
            support: 0,
            cs: [DwtCs::default(); MAX_DECOMPOSITIONS],
        }
    }
}

impl DwtCtx {
    /// `ff_spatial_idwt_init(d, p, type, decomposition_count, bit_depth)`.
    fn init<S: DwtSample>(
        &mut self,
        buffer: isize,
        width: i32,
        height: i32,
        stride: i32,
        decomposition_count: i32,
        kind: DwtKind,
    ) {
        self.kind = kind;
        self.buffer = buffer;
        self.width = width;
        self.height = height;
        self.stride = stride;
        self.decomposition_count = decomposition_count;

        for level in (0..decomposition_count).rev() {
            let hl = height >> level;
            let stride_l = (stride as isize) << level;
            let cs = &mut self.cs[level as usize];
            match kind {
                DwtKind::Dd97 => {
                    for k in 0..6 {
                        cs.b[k] = buffer + av_clip(-5 - 1 + k as i32, k as i32 & 1, hl - 2 + (k as i32 & 1)) as isize * stride_l;
                    }
                    cs.y = -5;
                }
                DwtKind::Legall53 => {
                    cs.b[0] = buffer + avpriv_mirror(-1 - 1, hl - 1) as isize * stride_l;
                    cs.b[1] = buffer + avpriv_mirror(-1, hl - 1) as isize * stride_l;
                    cs.y = -1;
                }
                DwtKind::Dd137 => {
                    for k in 0..8 {
                        cs.b[k] = buffer + av_clip(-5 - 1 + k as i32, k as i32 & 1, hl - 2 + (k as i32 & 1)) as isize * stride_l;
                    }
                    cs.y = -5;
                }
                DwtKind::Haar0 | DwtKind::Haar1 => {
                    cs.y = 1;
                }
                DwtKind::Daub97 => {
                    for k in 0..4 {
                        cs.b[k] = buffer + avpriv_mirror(-3 - 1 + k as i32, hl - 1) as isize * stride_l;
                    }
                    cs.y = -3;
                }
                DwtKind::Fidelity => {
                    cs.y = 0;
                }
            }
        }

        self.support = match kind {
            DwtKind::Dd97 => 7,
            DwtKind::Legall53 => 3,
            DwtKind::Dd137 => 7,
            DwtKind::Haar0 | DwtKind::Haar1 => 1,
            DwtKind::Fidelity => 0,
            DwtKind::Daub97 => 5,
        };
    }

    /// `ff_spatial_idwt_slice2(d, y)`.
    fn slice2<S: DwtSample>(&mut self, buf: &mut [u8], temp: &mut [u8], y: i32) {
        let support = self.support;
        for level in (0..self.decomposition_count).rev() {
            let wl = self.width >> level;
            let hl = self.height >> level;
            let stride_l = (self.stride as isize) << level;
            while self.cs[level as usize].y <= ffmin((y >> level) + support, hl) {
                self.spatial_compose::<S>(buf, temp, level as usize, wl, hl, stride_l);
            }
        }
    }

    fn spatial_compose<S: DwtSample>(
        &mut self,
        buf: &mut [u8],
        temp: &mut [u8],
        level: usize,
        width: i32,
        height: i32,
        stride: isize,
    ) {
        let toff = 8 * S::SIZE;
        match self.kind {
            DwtKind::Dd97 => {
                let cs = &mut self.cs[level];
                let mut b = [0isize; 8];
                b[..6].copy_from_slice(&cs.b[..6]);
                b[6] = self.buffer + av_clip(cs.y + 5, 0, height - 2) as isize * stride;
                b[7] = self.buffer + av_clip(cs.y + 6, 1, height - 1) as isize * stride;

                if ult(cs.y + 5, height) {
                    vert_53i_l0::<S>(buf, b[5], b[6], b[7], width);
                }
                if ult(cs.y + 1, height) {
                    vert_dd97i_h0::<S>(buf, b[0], b[2], b[3], b[4], b[6], width);
                }
                if ult(cs.y - 1, height) {
                    horiz_dd97i::<S>(buf, b[0], temp, toff, width);
                }
                if ult(cs.y, height) {
                    horiz_dd97i::<S>(buf, b[1], temp, toff, width);
                }

                for i in 0..6 {
                    cs.b[i] = b[i + 2];
                }
                cs.y += 2;
            }
            DwtKind::Legall53 => {
                let cs = &mut self.cs[level];
                let mut b = [0isize; 4];
                b[0] = cs.b[0];
                b[1] = cs.b[1];
                b[2] = self.buffer + avpriv_mirror(cs.y + 1, height - 1) as isize * stride;
                b[3] = self.buffer + avpriv_mirror(cs.y + 2, height - 1) as isize * stride;

                if ult(cs.y + 1, height) {
                    vert_53i_l0::<S>(buf, b[1], b[2], b[3], width);
                }
                if ult(cs.y, height) {
                    vert_53i_h0::<S>(buf, b[0], b[1], b[2], width);
                }
                if ult(cs.y - 1, height) {
                    horiz_dirac53i::<S>(buf, b[0], temp, toff, width);
                }
                if ult(cs.y, height) {
                    horiz_dirac53i::<S>(buf, b[1], temp, toff, width);
                }

                cs.b[0] = b[2];
                cs.b[1] = b[3];
                cs.y += 2;
            }
            DwtKind::Dd137 => {
                let cs = &mut self.cs[level];
                let mut b = [0isize; 10];
                b[..8].copy_from_slice(&cs.b[..8]);
                b[8] = self.buffer + av_clip(cs.y + 7, 0, height - 2) as isize * stride;
                b[9] = self.buffer + av_clip(cs.y + 8, 1, height - 1) as isize * stride;

                if ult(cs.y + 5, height) {
                    vert_dd137i_l0::<S>(buf, b[3], b[5], b[6], b[7], b[9], width);
                }
                if ult(cs.y + 1, height) {
                    vert_dd97i_h0::<S>(buf, b[0], b[2], b[3], b[4], b[6], width);
                }
                if ult(cs.y - 1, height) {
                    horiz_dd137i::<S>(buf, b[0], temp, toff, width);
                }
                if ult(cs.y, height) {
                    horiz_dd137i::<S>(buf, b[1], temp, toff, width);
                }

                for i in 0..8 {
                    cs.b[i] = b[i + 2];
                }
                cs.y += 2;
            }
            DwtKind::Haar0 | DwtKind::Haar1 => {
                let y = self.cs[level].y;
                let o0 = self.buffer + (y as isize - 1) * stride;
                let o1 = self.buffer + y as isize * stride;
                vert_haar::<S>(buf, o0, o1, width);
                let shift = if self.kind == DwtKind::Haar1 { 1 } else { 0 };
                horiz_haari::<S>(buf, o0, temp, toff, width, shift);
                horiz_haari::<S>(buf, o1, temp, toff, width, shift);
                self.cs[level].y += 2;
            }
            DwtKind::Fidelity => {
                let mut b = [0isize; 8];
                let mut y = 1;
                while y < height {
                    for (i, bi) in b.iter_mut().enumerate() {
                        *bi = self.buffer + av_clip(y - 7 + 2 * i as i32, 0, height - 2) as isize * stride;
                    }
                    let dst = self.buffer + y as isize * stride;
                    vert_fidelity_h0::<S>(buf, dst, b, width);
                    y += 2;
                }
                let mut y = 0;
                while y < height {
                    for (i, bi) in b.iter_mut().enumerate() {
                        *bi = self.buffer + av_clip(y - 7 + 2 * i as i32, 1, height - 1) as isize * stride;
                    }
                    let dst = self.buffer + y as isize * stride;
                    vert_fidelity_l0::<S>(buf, dst, b, width);
                    y += 2;
                }
                for y in 0..height {
                    let o = self.buffer + y as isize * stride;
                    horiz_fidelityi::<S>(buf, o, temp, toff, width);
                }
                self.cs[level].y = height + 1;
            }
            DwtKind::Daub97 => {
                let cs = &mut self.cs[level];
                let mut b = [0isize; 6];
                b[..4].copy_from_slice(&cs.b[..4]);
                b[4] = self.buffer + avpriv_mirror(cs.y + 3, height - 1) as isize * stride;
                b[5] = self.buffer + avpriv_mirror(cs.y + 4, height - 1) as isize * stride;

                if ult(cs.y + 3, height) {
                    vert_daub_l1::<S>(buf, b[3], b[4], b[5], width);
                }
                if ult(cs.y + 2, height) {
                    vert_daub_h1::<S>(buf, b[2], b[3], b[4], width);
                }
                if ult(cs.y + 1, height) {
                    vert_daub_l0::<S>(buf, b[1], b[2], b[3], width);
                }
                if ult(cs.y, height) {
                    vert_daub_h0::<S>(buf, b[0], b[1], b[2], width);
                }
                if ult(cs.y - 1, height) {
                    horiz_daub97i::<S>(buf, b[0], temp, toff, width);
                }
                if ult(cs.y, height) {
                    horiz_daub97i::<S>(buf, b[1], temp, toff, width);
                }

                for i in 0..4 {
                    cs.b[i] = b[i + 2];
                }
                cs.y += 2;
            }
        }
    }
}

// ============================================================================
// Pixel / coefficient DSP (libavcodec/diracdsp.c, qpeldsp.c wrappers,
// videodsp_template.c, mpegvideoencdsp.c)
// ============================================================================

/// `EDGE_TOP` / `EDGE_BOTTOM` (mpegvideoencdsp.h).
const EDGE_TOP: i32 = 1;
const EDGE_BOTTOM: i32 = 2;

#[inline]
fn rd(src: &[u8], off: isize) -> i32 {
    if off < 0 {
        return 0;
    }
    src.get(off as usize).copied().unwrap_or(0) as i32
}

#[inline]
fn wr(dst: &mut [u8], off: isize, v: u8) {
    if off < 0 {
        return;
    }
    if let Some(slot) = dst.get_mut(off as usize) {
        *slot = v;
    }
}

#[inline]
fn rd_u16(src: &[u16], off: isize) -> u16 {
    if off < 0 {
        return 0;
    }
    src.get(off as usize).copied().unwrap_or(0)
}

#[inline]
fn wr_u16(dst: &mut [u16], off: isize, v: u16) {
    if off < 0 {
        return;
    }
    if let Some(slot) = dst.get_mut(off as usize) {
        *slot = v;
    }
}

/// `draw_edges_lr` (mpegvideoencdsp.c): replicate `w` pixels left/right.
fn draw_edges_lr(buf: &mut [u8], base: isize, wrap: i32, width: i32, height: i32, w: i32) {
    for i in 0..height {
        let row = base + i as isize * wrap as isize;
        let first = rd(buf, row);
        let last = rd(buf, row + width as isize - 1);
        for k in 1..=w {
            wr(buf, row - k as isize, first as u8);
            wr(buf, row + width as isize - 1 + k as isize, last as u8);
        }
    }
}

/// `draw_edges_8_c` (mpegvideoencdsp.c, `ff_draw_edges`): draw the edges of
/// width `w` of an image of size width x height.
fn draw_edges(
    buf: &mut [u8],
    base: isize,
    wrap: i32,
    width: i32,
    height: i32,
    w: i32,
    h: i32,
    sides: i32,
) {
    // left and right
    draw_edges_lr(buf, base, wrap, width, height, w);

    // top and bottom + corners
    let buf_off = base - w as isize;
    let last_line = buf_off + (height - 1) as isize * wrap as isize;
    let rows = width + w + w;
    if sides & EDGE_TOP != 0 {
        for i in 0..h {
            let to = buf_off - (i + 1) as isize * wrap as isize;
            copy_row(buf, to, buf_off, rows);
        }
    }
    if sides & EDGE_BOTTOM != 0 {
        for i in 0..h {
            let to = last_line + (i + 1) as isize * wrap as isize;
            copy_row(buf, to, last_line, rows);
        }
    }
}

/// `memcpy` of `len` bytes inside `buf` (overlap-free in every call site).
fn copy_row(buf: &mut [u8], dst: isize, src_off: isize, len: i32) {
    for k in 0..len {
        let v = rd(buf, src_off + k as isize) as u8;
        wr(buf, dst + k as isize, v);
    }
}

/// `memcpy` of `len` bytes from one buffer into another.
fn copy_between(dst: &mut [u8], dst_off: isize, src: &[u8], src_off: isize, len: i32) {
    for k in 0..len {
        let v = rd(src, src_off + k as isize) as u8;
        wr(dst, dst_off + k as isize, v);
    }
}

/// `emulated_edge_mc` (videodsp_template.c, 8-bit).
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    dst: &mut [u8],
    dst_off: isize,
    dst_linesize: i32,
    src: &[u8],
    mut src_off: isize,
    src_linesize: i32,
    block_w: i32,
    block_h: i32,
    mut src_x: i32,
    mut src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }

    if src_y >= h {
        src_off -= src_y as isize * src_linesize as isize;
        src_off += (h - 1) as isize * src_linesize as isize;
        src_y = h - 1;
    } else if src_y <= -block_h {
        src_off -= src_y as isize * src_linesize as isize;
        src_off += (1 - block_h) as isize * src_linesize as isize;
        src_y = 1 - block_h;
    }
    if src_x >= w {
        src_off -= (1 + src_x - w) as isize;
        src_x = w - 1;
    } else if src_x <= -block_w {
        src_off += (1 - block_w - src_x) as isize;
        src_x = 1 - block_w;
    }

    let start_y = ffmax(0, -src_y);
    let start_x = ffmax(0, -src_x);
    let end_y = ffmin(block_h, h - src_y);
    let end_x = ffmin(block_w, w - src_x);

    let wcopy = end_x - start_x;
    src_off += start_y as isize * src_linesize as isize + start_x as isize;
    let mut doff = dst_off + start_x as isize;

    // top
    let mut y = 0;
    while y < start_y {
        copy_between(dst, doff, src, src_off, wcopy);
        doff += dst_linesize as isize;
        y += 1;
    }
    // copy existing part
    while y < end_y {
        copy_between(dst, doff, src, src_off, wcopy);
        src_off += src_linesize as isize;
        doff += dst_linesize as isize;
        y += 1;
    }
    // bottom
    src_off -= src_linesize as isize;
    while y < block_h {
        copy_between(dst, doff, src, src_off, wcopy);
        doff += dst_linesize as isize;
        y += 1;
    }

    doff -= block_h as isize * dst_linesize as isize + start_x as isize;
    for _ in 0..block_h {
        // left
        let v = rd(dst, doff + start_x as isize) as u8;
        for x in 0..start_x {
            wr(dst, doff + x as isize, v);
        }
        // right
        let v = rd(dst, doff + end_x as isize - 1) as u8;
        for x in end_x..block_w {
            wr(dst, doff + x as isize, v);
        }
        doff += dst_linesize as isize;
    }
}

/// `FILTER(src, stride)` of diracdsp.c (21, -7, 3, -1 taps).
#[inline]
fn hpel_filter_at(src: &[u8], off: isize, stride: isize) -> i32 {
    let p0 = rd(src, off);
    let p1 = rd(src, off + stride);
    let pm1 = rd(src, off - stride);
    let p2 = rd(src, off + 2 * stride);
    let pm2 = rd(src, off - 2 * stride);
    let p3 = rd(src, off + 3 * stride);
    let pm3 = rd(src, off - 3 * stride);
    let p4 = rd(src, off + 4 * stride);
    (21 * (p0 + p1) - 7 * (pm1 + p2) + 3 * (pm2 + p3) - (pm3 + p4) + 16) >> 5
}

/// `dirac_hpel_filter` (diracdsp.c): horizontal, vertical and diagonal half-pel
/// planes from the full-pel source.
#[allow(clippy::too_many_arguments)]
fn dirac_hpel_filter(
    dsth: &mut [u8],
    hoff: isize,
    dstv: &mut [u8],
    voff: isize,
    dstc: &mut [u8],
    coff: isize,
    src: &[u8],
    soff: isize,
    stride: i32,
    width: i32,
    height: i32,
) {
    for y in 0..height {
        let row = y as isize * stride as isize;
        for x in -3..width + 5 {
            let v = hpel_filter_at(src, soff + row + x as isize, stride as isize);
            wr(dstv, voff + row + x as isize, av_clip_uint8(v));
        }
        for x in 0..width {
            let v = hpel_filter_at(dstv, voff + row + x as isize, 1);
            wr(dstc, coff + row + x as isize, av_clip_uint8(v));
        }
        for x in 0..width {
            let v = hpel_filter_at(src, soff + row + x as isize, 1);
            wr(dsth, hoff + row + x as isize, av_clip_uint8(v));
        }
    }
}

/// Bilinear / averaged pixel value for the four `put_dirac_pixels` modes.
#[inline]
fn pix_val(src: &[Vec<u8>; 4], weights: &[u8; 4], i: usize, mode: i32) -> i32 {
    let g = |k: usize| src[k].get(i).copied().unwrap_or(0) as i32;
    match mode {
        0 => g(0),
        1 => (g(0) + g(1) + 1) >> 1,
        2 => (g(0) + g(1) + g(2) + g(3) + 2) >> 2,
        _ => (g(0) * weights[0] as i32
            + g(1) * weights[1] as i32
            + g(2) * weights[2] as i32
            + g(3) * weights[3] as i32
            + 8)
            >> 4,
    }
}

/// `ff_put_dirac_pixels{8,16,32}_{c,l2_c,l4_c,bilinear_c}`.
#[allow(clippy::too_many_arguments)]
fn put_dirac_pixels(
    dst: &mut [u8],
    dst_off: isize,
    stride: i32,
    h: i32,
    width: i32,
    mode: i32,
    src: &[Vec<u8>; 4],
    weights: &[u8; 4],
) {
    for y in 0..h {
        for x in 0..width {
            let v = pix_val(src, weights, (y * width + x) as usize, mode);
            wr(dst, dst_off + y as isize * stride as isize + x as isize, v as u8);
        }
    }
}

/// `ff_avg_dirac_pixels{8,16,32}_{c,l2_c,l4_c,bilinear_c}`.
#[allow(clippy::too_many_arguments)]
fn avg_dirac_pixels(
    dst: &mut [u8],
    dst_off: isize,
    stride: i32,
    h: i32,
    width: i32,
    mode: i32,
    src: &[Vec<u8>; 4],
    weights: &[u8; 4],
) {
    for y in 0..h {
        for x in 0..width {
            let o = dst_off + y as isize * stride as isize + x as isize;
            let v = pix_val(src, weights, (y * width + x) as usize, mode);
            let d = rd(dst, o);
            wr(dst, o, ((d + v + 1) >> 1) as u8);
        }
    }
}

/// `weight_dirac_pixels{W}_c` (diracdsp.c).
fn weight_dirac_pixels(
    block: &mut [u8],
    off: isize,
    stride: i32,
    log2_denom: i32,
    weight: i32,
    h: i32,
    width: i32,
) {
    for y in 0..h {
        for x in 0..width {
            let o = off + y as isize * stride as isize + x as isize;
            let v = rd(block, o);
            let nv = av_clip_uint8((v * weight + (1 << (log2_denom - 1))) >> log2_denom);
            wr(block, o, nv);
        }
    }
}

/// `biweight_dirac_pixels{W}_c` (diracdsp.c).
#[allow(clippy::too_many_arguments)]
fn biweight_dirac_pixels(
    dst: &mut [u8],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    stride: i32,
    log2_denom: i32,
    weightd: i32,
    weights: i32,
    h: i32,
    width: i32,
) {
    for y in 0..h {
        for x in 0..width {
            let o = dst_off + y as isize * stride as isize + x as isize;
            let so = src_off + y as isize * stride as isize + x as isize;
            let d = rd(dst, o);
            let s = rd(src, so);
            let nv = av_clip_uint8(
                (s * weights + d * weightd + (1 << (log2_denom - 1))) >> log2_denom,
            );
            wr(dst, o, nv);
        }
    }
}

/// `add_obmc{xblen}_c` (diracdsp.c).
#[allow(clippy::too_many_arguments)]
fn add_obmc(
    dst: &mut [u16],
    dst_off: isize,
    src: &[u8],
    src_off: isize,
    stride: i32,
    obmc_weight: &[u8],
    mut ow_off: isize,
    yblen: i32,
    xblen: i32,
) {
    for y in 0..yblen {
        for x in 0..xblen {
            let d = rd_u16(dst, dst_off + y as isize * stride as isize + x as isize);
            let s = rd(src, src_off + y as isize * stride as isize + x as isize);
            let w = rd(obmc_weight, ow_off + x as isize);
            wr_u16(
                dst,
                dst_off + y as isize * stride as isize + x as isize,
                d.wrapping_add((s * w) as u16),
            );
        }
        ow_off += MAX_BLOCKSIZE as isize;
    }
}

/// `add_dc` (diracdec.c).
#[allow(clippy::too_many_arguments)]
fn add_dc(
    dst: &mut [u16],
    dst_off: isize,
    dc: i32,
    stride: i32,
    obmc_weight: &[u8],
    mut ow_off: isize,
    xblen: i32,
    yblen: i32,
) {
    let dc = dc + 128;
    for y in 0..yblen {
        for x in 0..xblen {
            let d = rd_u16(dst, dst_off + y as isize * stride as isize + x as isize);
            let w = rd(obmc_weight, ow_off + x as isize) as u16;
            wr_u16(
                dst,
                dst_off + y as isize * stride as isize + x as isize,
                d.wrapping_add((dc as u16).wrapping_mul(w)),
            );
        }
        ow_off += MAX_BLOCKSIZE as isize;
    }
}

/// `put_signed_rect_clamped_{8,10,12}bit_c` (diracdsp.c). `idx` selects the
/// bit depth variant: 0 = 8-bit (int16 source), 1 = 10-bit, 2 = 12-bit
/// (int32 source).
#[allow(clippy::too_many_arguments)]
fn put_signed_rect_clamped(
    dst: &mut [u8],
    dst_off: isize,
    dst_stride: i32,
    src: &[u8],
    src_off: isize,
    src_stride: i32,
    width: i32,
    height: i32,
    idx: i32,
) {
    for y in 0..height {
        let drow = dst_off + y as isize * dst_stride as isize;
        let srow = src_off + y as isize * src_stride as isize;
        let mut x = 0;
        while x < width {
            for k in 0..4 {
                let (v, o) = if idx == 0 {
                    (ld_i16(src, srow + (x + k) as isize * 2), drow + (x + k) as isize)
                } else {
                    (ld_i32(src, srow + (x + k) as isize * 4), drow + (x + k) as isize * 2)
                };
                if idx == 0 {
                    wr(dst, o, av_clip_uint8(v + 128));
                } else {
                    let out = if idx == 1 {
                        av_clip_uintp2(v.wrapping_add(1 << 9), 10)
                    } else {
                        av_clip_uintp2(v.wrapping_add(1 << 11), 12)
                    };
                    if o >= 0 {
                        let o = o as usize;
                        if o + 1 < dst.len() {
                            dst[o..o + 2].copy_from_slice(&(out as u16).to_ne_bytes());
                        }
                    }
                }
            }
            x += 4;
        }
    }
}

/// `add_rect_clamped_c` (diracdsp.c): add the OBMC-weighted MC result (6-bit
/// fixed point) to the IDWT output.
#[allow(clippy::too_many_arguments)]
fn add_rect_clamped(
    dst: &mut [u8],
    dst_off: isize,
    stride: i32,
    src: &[u16],
    src_off: isize,
    idwt: &[u8],
    idwt_off: isize,
    idwt_stride: i32,
    width: i32,
    height: i32,
) {
    for y in 0..height {
        let drow = dst_off + y as isize * stride as isize;
        let srow = src_off + y as isize * stride as isize;
        let irow = idwt_off + y as isize * idwt_stride as isize;
        let mut x = 0;
        while x < width {
            for k in 0..2 {
                let s = rd_u16(src, srow + (x + k) as isize);
                let iw = ld_i16(idwt, irow + (x + k) as isize * 2);
                wr(dst, drow + (x + k) as isize, av_clip_uint8(((s as i32 + 32) >> 6) + iw));
            }
            x += 2;
        }
    }
}

/// `dequant_subband_int16_t_c` (diracdsp.c).
#[allow(clippy::too_many_arguments)]
fn dequant_subband_i16(
    src: &[i16],
    mut src_off: isize,
    dst: &mut [u8],
    mut dst_off: isize,
    stride: i32,
    qf: i32,
    qs: i32,
    tot_v: i32,
    tot_h: i32,
) {
    for _ in 0..tot_v {
        for i in 0..tot_h {
            let c = src.get(src_off as usize).copied().unwrap_or(0) as i32;
            src_off += 1;
            let out: i16;
            if c < 0 {
                let u = 0u32.wrapping_sub(c as u32);
                let t = u.wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2;
                out = 0u32.wrapping_sub(t) as i16;
            } else if c > 0 {
                out = ((c as u32).wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2) as i16;
            } else {
                out = 0;
            }
            st_i16(dst, dst_off + i as isize * 2, out as i32);
        }
        dst_off += stride as isize;
    }
}

/// `dequant_subband_int32_t_c` (diracdsp.c).
#[allow(clippy::too_many_arguments)]
fn dequant_subband_i32(
    src: &[i32],
    mut src_off: isize,
    dst: &mut [u8],
    mut dst_off: isize,
    stride: i32,
    qf: i32,
    qs: i32,
    tot_v: i32,
    tot_h: i32,
) {
    for _ in 0..tot_v {
        for i in 0..tot_h {
            let c = src.get(src_off as usize).copied().unwrap_or(0);
            src_off += 1;
            let out: i32;
            if c < 0 {
                let u = 0u32.wrapping_sub(c as u32);
                let t = u.wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2;
                out = 0u32.wrapping_sub(t) as i32;
            } else if c > 0 {
                out = ((c as u32).wrapping_mul(qf as u32).wrapping_add(qs as u32) >> 2) as i32;
            } else {
                out = 0;
            }
            st_i32(dst, dst_off + i as isize * 4, out);
        }
        dst_off += stride as isize;
    }
}

// ============================================================================
// Decoder data structures (diracdec.c)
// ============================================================================

/// `DiracBlock` (diracdec.c): the anonymous union `u` is split into both
/// views (`mv` and `dc`); only one is ever used for a given block.
#[derive(Clone, Copy, Default)]
struct DiracBlock {
    mv: [[i16; 2]; 2],
    dc: [i16; 3],
    ref_: u8,
}

/// `SubBand` (diracdec.c). `ibuf` is a byte offset into the owning plane's
/// IDWT buffer. `parent` is the flat band index `level * 4 + orientation` of
/// the parent band (dirac levels are indexed from 0 = LL upwards).
#[derive(Clone, Copy)]
struct SubBand {
    level: i32,
    orientation: i32,
    /// In bytes.
    stride: i32,
    width: i32,
    height: i32,
    pshift: i32,
    quant: i32,
    ibuf: isize,
    parent: Option<usize>,
    /// For low delay.
    length: u32,
    /// Byte offset into the current packet.
    coeff_data: usize,
}

impl Default for SubBand {
    fn default() -> Self {
        Self {
            level: 0,
            orientation: 0,
            stride: 0,
            width: 0,
            height: 0,
            pshift: 0,
            quant: 0,
            ibuf: 0,
            parent: None,
            length: 0,
            coeff_data: 0,
        }
    }
}

/// `DWTPlane` (dirac_dwt.h): the wavelet buffer and scratch row.
#[derive(Clone, Default)]
struct DwtPlane {
    width: i32,
    height: i32,
    /// In bytes.
    stride: i32,
    /// The whole allocation (`buf_base`).
    buf: Vec<u8>,
    /// Offset of the visible part (`buf` = `buf_base` + top padding).
    buf_off: isize,
    /// Scratch line (`tmp`).
    tmp: Vec<u8>,
}

/// `Plane` (diracdec.c).
#[derive(Clone, Default)]
struct Plane {
    idwt: DwtPlane,

    width: i32,
    height: i32,
    /// In bytes.
    stride: i32,

    // block length
    xblen: u8,
    yblen: u8,
    // block separation (block n+1 starts after this many pixels in block n)
    xbsep: u8,
    ybsep: u8,
    // amount of overspill on each edge (half of the overlap between blocks)
    xoffset: u8,
    yoffset: u8,

    band: [[SubBand; 4]; MAX_DWT_LEVELS],
}

/// `DiracFrame` (diracdec.c): an internal picture with padding and its
/// interpolated half-pel planes.
struct DiracFrame {
    /// Plane allocations (`avframe->data[plane]` points inside).
    planes: [Vec<u8>; 3],
    /// Offset of the visible picture origin within each plane.
    base: [isize; 3],
    linesize: [i32; 3],
    /// `avframe->data[0] != NULL`.
    has_data: bool,
    /// 1 if hpel[] is valid.
    interpolated: [bool; 3],
    hpel_base: [[Option<Vec<u8>>; 4]; 3],
    /// Byte offsets of hpel[plane][k] inside hpel_base or planes.
    hpel_off: [[isize; 4]; 3],
    reference: i32,
    picture_number: u32,
    width: i32,
    height: i32,
    format: i32,
    pts: i64,
}

impl DiracFrame {
    fn empty() -> Self {
        Self {
            planes: [Vec::new(), Vec::new(), Vec::new()],
            base: [0; 3],
            linesize: [0; 3],
            has_data: false,
            interpolated: [false; 3],
            hpel_base: [
                [None, None, None, None],
                [None, None, None, None],
                [None, None, None, None],
            ],
            hpel_off: [[0; 4]; 3],
            reference: 0,
            picture_number: 0,
            width: 0,
            height: 0,
            format: -1,
            pts: i64::MIN,
        }
    }

    /// `av_frame_unref(avframe)`: drop the picture data but keep the
    /// half-pel scratch allocations (they are only freed with the sequence
    /// buffers, exactly like the C decoder).
    fn unref(&mut self) {
        self.planes = [Vec::new(), Vec::new(), Vec::new()];
        self.base = [0; 3];
        self.linesize = [0; 3];
        self.has_data = false;
        self.interpolated = [false; 3];
        self.width = 0;
        self.height = 0;
        self.format = -1;
        self.pts = i64::MIN;
    }

    /// `get_buffer_with_edge(avctx, f, flags)`: allocate a padded picture
    /// (EDGE_WIDTH margins, data offset EDGE_WIDTH*linesize+32 like ff_get_buffer
    /// followed by the pointer adjustment).
    fn get_buffer_with_edge(
        &mut self,
        width: i32,
        height: i32,
        format: i32,
        chroma_x_shift: i32,
        chroma_y_shift: i32,
    ) -> Result<(), i32> {
        for i in 0..3 {
            let (sx, sy) = if i > 0 {
                (chroma_x_shift, chroma_y_shift)
            } else {
                (0, 0)
            };
            let w = width >> sx;
            let h = height >> sy;
            // Alignment is unobservable for correctness; keep a generous one
            // so every bilinear/hpel overhang stays inside the allocation.
            let linesize = ffalign(w + 2 * EDGE_WIDTH + 64, 32);
            let rows = h + 2 * EDGE_WIDTH + 2;
            self.linesize[i] = linesize;
            self.planes[i] = vec![0u8; (linesize as usize) * (rows as usize)];
            self.base[i] = ((EDGE_WIDTH >> sy) * linesize + 32) as isize;
        }
        self.width = width;
        self.height = height;
        self.format = format;
        self.has_data = true;
        self.interpolated = [false; 3];
        Ok(())
    }

    /// `ref->hpel[plane][k]` as (slice, offset).
    fn hpel_plane(&self, plane: usize, k: usize) -> (&[u8], isize) {
        if k == 0 {
            (&self.planes[plane], self.base[plane])
        } else {
            (
                self.hpel_base[plane][k].as_deref().unwrap_or(&[]),
                self.hpel_off[plane][k],
            )
        }
    }
}

/// `s->globalmc[ref]`.
#[derive(Clone, Copy, Default)]
struct GlobalMc {
    pan_tilt: [i32; 2],
    zrs: [[i32; 2]; 2],
    perspective: [i32; 2],
    zrs_exp: u32,
    perspective_exp: u32,
}

/// `DiracSlice` (diracdec.c) with the GetBitContext described by a
/// (start byte, bit size) pair into the current packet.
#[derive(Clone, Copy, Default)]
struct DiracSlice {
    start: usize,
    bits: i32,
    slice_x: i32,
    slice_y: i32,
    bytes: i32,
}

/// `SliceCoeffs` (diracdec.c).
#[derive(Clone, Copy, Default)]
struct SliceCoeffs {
    left: i32,
    top: i32,
    tot_h: i32,
    tot_v: i32,
    tot: i32,
}

/// `SubBand` metadata copied out for coefficient loops (avoids aliasing the
/// owning plane buffer while writing it).
#[derive(Clone, Copy, Default)]
struct BandInfo {
    ibuf: isize,
    stride: i32,
    width: i32,
    height: i32,
    pshift: i32,
}

/// The Dirac decoder (`DiracContext`).
pub struct DiracDecoder {
    // sequence
    seq: DiracSeqHeader,
    seen_sequence_header: bool,
    frame_number: i64,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    bit_depth: i32,
    /// Pixel shift = bit_depth > 8.
    pshift: i32,
    version_major: i32,
    version_minor: i32,

    plane: [Plane; 3],
    dwt: [DwtCtx; 3],

    // picture flags
    zero_res: bool,
    is_arith: bool,
    core_syntax: bool,
    low_delay: bool,
    hq_picture: bool,
    ld_picture: bool,
    dc_prediction: bool,
    globalmc_flag: bool,
    num_refs: i32,

    // wavelet
    wavelet_depth: u32,
    wavelet_idx: u32,
    old_delta_quant: u32,
    codeblock_mode: u32,
    num_x: u32,
    num_y: u32,
    codeblock: [(u32, u32); MAX_DWT_LEVELS + 1],

    // low delay / high quality
    lowdelay_bytes: AVRational,
    lowdelay_quant: [[u8; 4]; MAX_DWT_LEVELS],
    highquality_prefix_bytes: u32,
    highquality_size_scaler: u64,
    thread_buf16: Vec<i16>,
    thread_buf32: Vec<i32>,

    // global motion
    globalmc: [GlobalMc; 2],

    // motion compensation
    mv_precision: u8,
    weight: [i16; 2],
    weight_log2denom: u32,

    blwidth: i32,
    blheight: i32,
    sbwidth: i32,
    sbheight: i32,

    sbsplit: Vec<u8>,
    blmotion: Vec<DiracBlock>,

    /// OBMC weights per block row.
    obmc_weight: [[u8; (MAX_BLOCKSIZE * MAX_BLOCKSIZE) as usize]; 3],

    mctmp: Vec<u16>,
    mcscratch: Vec<u8>,
    buffer_stride: i32,

    current_picture: Option<usize>,
    ref_pics: [Option<usize>; 2],
    ref_frames: [Option<usize>; MAX_REFERENCE_FRAMES + 1],
    delay_frames: [Option<usize>; MAX_DELAY + 1],
    all_frames: Vec<DiracFrame>,

    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    /// PTS of the packet being decoded.
    pending_pts: i64,
}

impl DiracDecoder {
    /// Create a Dirac decoder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            seq: DiracSeqHeader::default(),
            seen_sequence_header: false,
            frame_number: -1,
            chroma_x_shift: 0,
            chroma_y_shift: 0,
            bit_depth: 0,
            pshift: 0,
            version_major: 0,
            version_minor: 0,
            plane: [Plane::default(), Plane::default(), Plane::default()],
            dwt: [DwtCtx::default(), DwtCtx::default(), DwtCtx::default()],
            zero_res: false,
            is_arith: false,
            core_syntax: false,
            low_delay: false,
            hq_picture: false,
            ld_picture: false,
            dc_prediction: false,
            globalmc_flag: false,
            num_refs: 0,
            wavelet_depth: 0,
            wavelet_idx: 0,
            old_delta_quant: 0,
            codeblock_mode: 0,
            num_x: 0,
            num_y: 0,
            codeblock: [(0, 0); MAX_DWT_LEVELS + 1],
            lowdelay_bytes: AVRational { num: 0, den: 0 },
            lowdelay_quant: [[0; 4]; MAX_DWT_LEVELS],
            highquality_prefix_bytes: 0,
            highquality_size_scaler: 0,
            thread_buf16: Vec::new(),
            thread_buf32: Vec::new(),
            globalmc: [GlobalMc::default(); 2],
            mv_precision: 0,
            weight: [0; 2],
            weight_log2denom: 0,
            blwidth: 0,
            blheight: 0,
            sbwidth: 0,
            sbheight: 0,
            sbsplit: Vec::new(),
            blmotion: Vec::new(),
            obmc_weight: [[0; (MAX_BLOCKSIZE * MAX_BLOCKSIZE) as usize]; 3],
            mctmp: Vec::new(),
            mcscratch: Vec::new(),
            buffer_stride: 0,
            current_picture: None,
            ref_pics: [None; 2],
            ref_frames: [None; MAX_REFERENCE_FRAMES + 1],
            delay_frames: [None; MAX_DELAY + 1],
            all_frames: (0..MAX_FRAMES).map(|_| DiracFrame::empty()).collect(),
            queue: std::collections::VecDeque::new(),
            flushed: false,
            pending_pts: i64::MIN,
        }
    }
}

impl Default for DiracDecoder {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Reference-plane interpolation and motion compensation (diracdec.c,
// diracdsp.c, qpeldsp.c)
// ============================================================================

/// `FFALIGN(x, a)`.
#[inline]
fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

impl DiracFrame {
    /// `interpolate_refplane(s, ref, plane, width, height)`.
    fn interpolate_refplane(
        &mut self,
        plane: usize,
        width: i32,
        height: i32,
        mv_precision: u8,
    ) {
        let edge = EDGE_WIDTH / 2;
        let ls = self.linesize[plane];

        // hpel[plane][0] is the picture data itself; draw its edges.
        draw_edges(
            &mut self.planes[plane],
            self.base[plane],
            ls,
            width,
            height,
            edge,
            edge,
            EDGE_TOP | EDGE_BOTTOM,
        );

        // No need for hpel if we only have fpel vectors.
        if mv_precision == 0 {
            return;
        }

        for i in 1..4 {
            let need = ((height + 2 * edge) * ls + 32) as usize;
            if self.hpel_base[plane][i]
                .as_ref()
                .is_none_or(|v| v.len() < need)
            {
                self.hpel_base[plane][i] = Some(vec![0u8; need]);
            }
            // We need to be 16-byte aligned even for chroma.
            self.hpel_off[plane][i] = (edge * ls + 16) as isize;
        }

        if !self.interpolated[plane] {
            let hoff = self.hpel_off[plane][1];
            let voff = self.hpel_off[plane][2];
            let coff = self.hpel_off[plane][3];
            let mut dh = self.hpel_base[plane][1].take().unwrap_or_default();
            let mut dv = self.hpel_base[plane][2].take().unwrap_or_default();
            let mut dc = self.hpel_base[plane][3].take().unwrap_or_default();
            dirac_hpel_filter(
                &mut dh,
                hoff,
                &mut dv,
                voff,
                &mut dc,
                coff,
                &self.planes[plane],
                self.base[plane],
                ls,
                width,
                height,
            );
            self.hpel_base[plane][1] = Some(dh);
            self.hpel_base[plane][2] = Some(dv);
            self.hpel_base[plane][3] = Some(dc);

            for i in 1..4 {
                if let Some(v) = self.hpel_base[plane][i].as_mut() {
                    draw_edges(
                        v,
                        self.hpel_off[plane][i],
                        ls,
                        width,
                        height,
                        edge,
                        edge,
                        EDGE_TOP | EDGE_BOTTOM,
                    );
                }
            }
        }
        self.interpolated[plane] = true;
    }
}

/// `weight(i, blen, offset)` (diracdec.c OBMC overlap roll-off).
fn obmc_weight_val(i: i32, blen: i32, offset: i32) -> i32 {
    let rolloff = |i: i32| {
        if offset == 1 {
            if i != 0 { 5 } else { 3 }
        } else {
            1 + (6 * i + offset - 1) / (2 * offset - 1)
        }
    };
    if i < 2 * offset {
        rolloff(i)
    } else if i > blen - 1 - 2 * offset {
        rolloff(blen - 1 - i)
    } else {
        8
    }
}

/// `init_obmc_weight_row(p, obmc_weight, stride, left, right, wy)`.
fn init_obmc_weight_row(
    p: &Plane,
    obmc_weight: &mut [u8],
    ow_off: isize,
    stride: i32,
    left: i32,
    right: i32,
    wy: i32,
) {
    let xblen = p.xblen as i32;
    let mut x = 0;
    if left != 0 {
        while x < xblen >> 1 {
            wr(obmc_weight, ow_off + x as isize, (wy * 8) as u8);
            x += 1;
        }
    }
    while x < xblen >> right {
        wr(
            obmc_weight,
            ow_off + x as isize,
            (wy * obmc_weight_val(x, xblen, p.xoffset as i32)) as u8,
        );
        x += 1;
    }
    while x < xblen {
        wr(obmc_weight, ow_off + x as isize, (wy * 8) as u8);
        x += 1;
    }
    while x < stride {
        wr(obmc_weight, ow_off + x as isize, 0);
        x += 1;
    }
}

/// `init_obmc_weight(p, obmc_weight, stride, left, right, top, bottom)`.
#[allow(clippy::too_many_arguments)]
fn init_obmc_weight(
    p: &Plane,
    obmc_weight: &mut [u8],
    mut ow_off: isize,
    stride: i32,
    left: i32,
    right: i32,
    top: i32,
    bottom: i32,
) {
    let yblen = p.yblen as i32;
    let mut y = 0;
    if top != 0 {
        while y < yblen >> 1 {
            init_obmc_weight_row(p, obmc_weight, ow_off, stride, left, right, 8);
            ow_off += stride as isize;
            y += 1;
        }
    }
    while y < yblen >> bottom {
        let wy = obmc_weight_val(y, yblen, p.yoffset as i32);
        init_obmc_weight_row(p, obmc_weight, ow_off, stride, left, right, wy);
        ow_off += stride as isize;
        y += 1;
    }
    while y < yblen {
        init_obmc_weight_row(p, obmc_weight, ow_off, stride, left, right, 8);
        ow_off += stride as isize;
        y += 1;
    }
}

/// `init_obmc_weights(s, p, by)`.
fn init_obmc_weights(
    p: &Plane,
    obmc_weight: &mut [[u8; (MAX_BLOCKSIZE * MAX_BLOCKSIZE) as usize]; 3],
    blheight: i32,
    by: i32,
) {
    let top = by == 0;
    let bottom = by == blheight - 1;

    // Don't bother re-initing for rows 2 to blheight-2, the weights don't
    // change.
    if top || bottom || by == 1 {
        init_obmc_weight(
            p,
            &mut obmc_weight[0],
            0,
            MAX_BLOCKSIZE,
            1,
            0,
            if top { 1 } else { 0 },
            if bottom { 1 } else { 0 },
        );
        init_obmc_weight(
            p,
            &mut obmc_weight[1],
            0,
            MAX_BLOCKSIZE,
            0,
            0,
            if top { 1 } else { 0 },
            if bottom { 1 } else { 0 },
        );
        init_obmc_weight(
            p,
            &mut obmc_weight[2],
            0,
            MAX_BLOCKSIZE,
            0,
            1,
            if top { 1 } else { 0 },
            if bottom { 1 } else { 0 },
        );
    }
}

/// Materialised source planes for one motion-compensation call: each plane is
/// a `width x h` window with stride `width`.
struct PixelSrc {
    planes: [Vec<u8>; 4],
    weights: [u8; 4],
}

/// Copy a `width x h` window out of `src` at `off` (row stride `stride`).
fn copy_window(src: &[u8], off: isize, stride: i32, dst: &mut Vec<u8>, width: i32, h: i32) {
    dst.clear();
    dst.reserve((width * h) as usize);
    for y in 0..h {
        let row = off + y as isize * stride as isize;
        for x in 0..width {
            dst.push(rd(src, row + x as isize) as u8);
        }
    }
}

/// `mc_subpel(s, block, src, x, y, ref, plane)`: determine which hpel planes
/// to interpolate from, gather the source windows, and return the
/// `put_dirac_pixels_tab` index.
#[allow(clippy::too_many_arguments)]
fn mc_subpel(
    ref_frame: &DiracFrame,
    block: &DiracBlock,
    ref_: usize,
    plane: usize,
    x0: i32,
    y0: i32,
    p: &Plane,
    mv_precision: u8,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
) -> (usize, PixelSrc) {
    let mut motion_x = block.mv[ref_][0] as i32;
    let mut motion_y = block.mv[ref_][1] as i32;

    if plane > 0 {
        motion_x >>= chroma_x_shift;
        motion_y >>= chroma_y_shift;
    }

    let prec = mv_precision as i32;
    let mask: i32 = if prec >= 32 { -1 } else { (1i32 << prec) - 1 };
    let mut mx = motion_x & mask;
    let mut my = motion_y & mask;
    motion_x >>= prec;
    motion_y >>= prec;
    // normalize subpel coordinates to epel
    mx <<= 3 - prec;
    my <<= 3 - prec;

    let mut x = x0 + motion_x;
    let mut y = y0 + motion_y;
    let epel = ((mx | my) & 1) as usize;

    let stride = p.stride as isize;
    let mut sel = [0usize; 5];
    let mut off = [0isize; 4];
    let nplanes;
    let mut weights = [0u8; 4];

    if (mx | my) & 3 == 0 {
        // hpel position
        sel[0] = (((my >> 1) + (mx >> 2)) as usize) & 3;
        off[0] = y as isize * stride + x as isize;
        nplanes = 1;
    } else {
        // qpel or epel
        let mut n = 4;
        for i in 0..4 {
            sel[i] = i;
            off[i] = y as isize * stride + x as isize;
        }

        // If we're interpolating in the right/bottom halves, adjust the
        // planes as needed: we increment x/y because the edge changes for
        // half of the pixels.
        if mx > 4 {
            off[0] += 1;
            off[2] += 1;
            x += 1;
        }
        if my > 4 {
            off[0] += stride;
            off[1] += stride;
            y += 1;
        }

        // hpel planes are: [0]: F  [1]: H  [2]: V  [3]: C
        if epel == 0 {
            // check if we really only need 2 planes since either mx or my is
            // a hpel position (epel weights of 0 handle this there)
            if mx & 3 == 0 {
                // mx == 0: average [0] and [2]
                // mx == 4: average [1] and [3]
                let dst = usize::from(mx == 0);
                let src = 2 + usize::from(mx != 0);
                sel[dst] = sel[src];
                n = 2;
            } else if my & 3 == 0 {
                sel[0] = sel[(my >> 1) as usize];
                sel[1] = sel[((my >> 1) + 1) as usize];
                n = 2;
            }
        } else {
            // adjust the ordering if needed so the weights work
            if mx > 4 {
                sel.swap(0, 1);
                sel.swap(2, 3);
            }
            if my > 4 {
                sel.swap(0, 2);
                sel.swap(1, 3);
            }
            weights = EPEL_WEIGHTS[(my & 3) as usize][(mx & 3) as usize];
        }
        nplanes = n;
    }

    // fixme: v/h _edge_pos
    let need_edge = x + p.xblen as i32 > p.width + EDGE_WIDTH / 2
        || y + p.yblen as i32 > p.height + EDGE_WIDTH / 2
        || x < 0
        || y < 0;

    let width = if p.xblen > 16 {
        32
    } else if p.xblen > 8 {
        16
    } else {
        8
    };

    let mut src = PixelSrc {
        planes: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        weights,
    };
    for k in 0..4 {
        let (slice, base) = ref_frame.hpel_plane(plane, sel[k]);
        let src_off = base + off[k];
        if need_edge {
            let mut edge = vec![0u8; (p.stride as usize) * (MAX_BLOCKSIZE as usize)];
            emulated_edge_mc(
                &mut edge,
                0,
                p.stride,
                slice,
                src_off,
                p.stride,
                p.xblen as i32,
                p.yblen as i32,
                x,
                y,
                p.width + EDGE_WIDTH / 2,
                p.height + EDGE_WIDTH / 2,
            );
            copy_window(&edge, 0, p.stride, &mut src.planes[k], width, p.yblen as i32);
        } else {
            copy_window(slice, src_off, p.stride, &mut src.planes[k], width, p.yblen as i32);
        }
    }

    (((nplanes >> 1) + epel as i32) as usize, src)
}

/// The `put_dirac_pixels_tab[idx]` family call, selected by width and mode.
#[allow(clippy::too_many_arguments)]
fn put_pixels_width(
    dst: &mut [u8],
    dst_off: isize,
    stride: i32,
    h: i32,
    width: i32,
    mode: usize,
    src: &[Vec<u8>; 4],
    weights: &[u8; 4],
) {
    put_dirac_pixels(dst, dst_off, stride, h, width, mode as i32, src, weights);
}

/// `block_mc(s, block, mctmp, obmc_weight, plane, dstx, dsty)`.
#[allow(clippy::too_many_arguments)]
fn block_mc(
    refs: &[&DiracFrame],
    block: &DiracBlock,
    mct: &mut [u16],
    mct_off: isize,
    obmc_weight: &[u8],
    ow_off: isize,
    plane: usize,
    dstx: i32,
    dsty: i32,
    p: &Plane,
    mcscratch: &mut [u8],
    mv_precision: u8,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    weight_log2denom: u32,
    weight: [i16; 2],
    weighted: bool,
) {
    let width = if p.xblen > 16 {
        32
    } else if p.xblen > 8 {
        16
    } else {
        8
    };
    match block.ref_ & 3 {
        0 => {
            // DC
            add_dc(
                mct,
                mct_off,
                block.dc[plane] as i32,
                p.stride,
                obmc_weight,
                ow_off,
                p.xblen as i32,
                p.yblen as i32,
            );
            return;
        }
        1 | 2 => {
            let r = ((block.ref_ & 3) - 1) as usize;
            let (idx, src) = mc_subpel(
                refs[r],
                block,
                r,
                plane,
                dstx,
                dsty,
                p,
                mv_precision,
                chroma_x_shift,
                chroma_y_shift,
            );
            put_pixels_width(
                mcscratch, 0, p.stride, p.yblen as i32, width, idx, &src.planes, &src.weights,
            );
            if weighted {
                weight_dirac_pixels(
                    mcscratch,
                    0,
                    p.stride,
                    weight_log2denom as i32,
                    weight[0] as i32 + weight[1] as i32,
                    p.yblen as i32,
                    width,
                );
            }
        }
        _ => {
            let (idx, src) = mc_subpel(
                refs[0],
                block,
                0,
                plane,
                dstx,
                dsty,
                p,
                mv_precision,
                chroma_x_shift,
                chroma_y_shift,
            );
            put_pixels_width(
                mcscratch, 0, p.stride, p.yblen as i32, width, idx, &src.planes, &src.weights,
            );
            let (idx, src) = mc_subpel(
                refs[1],
                block,
                1,
                plane,
                dstx,
                dsty,
                p,
                mv_precision,
                chroma_x_shift,
                chroma_y_shift,
            );
            if weighted {
                put_pixels_width(
                    mcscratch,
                    32,
                    p.stride,
                    p.yblen as i32,
                    width,
                    idx,
                    &src.planes,
                    &src.weights,
                );
                let h = p.yblen as i32;
                let mut src_copy = vec![0u8; (p.stride as usize) * (h as usize)];
                for yy in 0..h {
                    for x in 0..width {
                        let v = rd(mcscratch, 32 + yy as isize * p.stride as isize + x as isize) as u8;
                        wr(&mut src_copy, yy as isize * p.stride as isize + x as isize, v);
                    }
                }
                biweight_dirac_pixels(
                    mcscratch,
                    0,
                    &src_copy,
                    0,
                    p.stride,
                    weight_log2denom as i32,
                    weight[0] as i32,
                    weight[1] as i32,
                    h,
                    width,
                );
            } else {
                avg_dirac_pixels(
                    mcscratch,
                    0,
                    p.stride,
                    p.yblen as i32,
                    width,
                    idx as i32,
                    &src.planes,
                    &src.weights,
                );
            }
        }
    }
    add_obmc(
        mct,
        mct_off,
        mcscratch,
        0,
        p.stride,
        obmc_weight,
        ow_off,
        p.yblen as i32,
        p.xblen as i32,
    );
}

// ============================================================================
// Coefficient decoding (diracdec.c 13.x paths)
// ============================================================================

/// `divide3(x)` - magic number division by 3 from schroedinger.
#[inline]
fn divide3(x: i32) -> i32 {
    ((x as u32).wrapping_add(1).wrapping_mul(21845).wrapping_add(10922) >> 16) as i32
}

/// `SIGN_CTX(x)` = CTX_SIGN_ZERO + (x>0) - (x<0).
#[inline]
fn sign_ctx(x: i32) -> usize {
    (CTX_SIGN_ZERO as i32 + i32::from(x > 0) - i32::from(x < 0)) as usize
}

/// `coeff_unpack_golomb(gb, qfactor, qoffset)`.
fn coeff_unpack_golomb(gb: &mut GetBitContext<'_>, qfactor: i32, qoffset: i32) -> i32 {
    let coeff = dirac_get_se_golomb(gb);
    let sign = ffsign(coeff);
    if coeff != 0 {
        let t = sign
            .wrapping_mul(coeff)
            .wrapping_mul(qfactor)
            .wrapping_add(qoffset)
            >> 2;
        sign.wrapping_mul(t)
    } else {
        0
    }
}

/// Copy of the parts of a `SubBand` needed by the coefficient loops.
fn band_info(p: &Plane, level: usize, ori: usize) -> BandInfo {
    let b = &p.band[level][ori];
    BandInfo {
        ibuf: b.ibuf,
        stride: b.stride,
        width: b.width,
        height: b.height,
        pshift: b.pshift,
    }
}

/// `coeff_unpack_arith_{8,10}(c, qfactor, qoffset, b, buf, x, y)` - the two C
/// instantiations differ only in the coefficient element width, selected by
/// `b->pshift`.
#[allow(clippy::too_many_arguments)]
fn coeff_unpack_arith(
    c: &mut DiracArith,
    qfactor: i32,
    qoffset: i32,
    plane: &mut Plane,
    level: usize,
    ori: usize,
    x: i32,
    y: i32,
    data: &[u8],
) {
    let pshift = plane.band[level][ori].pshift;
    let es = coeff_size(pshift);
    let stride = plane.band[level][ori].stride;
    let mstride = -(stride >> (1 + pshift));
    let mstride_b = mstride as isize * es;

    let mut sign_pred = 0i32;
    let mut pred_ctx = CTX_ZPZN_F1 as i32;

    if let Some(par) = plane.band[level][ori].parent {
        let (pl, po) = (par / 4, par % 4);
        let (pibuf, pstride, ppshift) = {
            let pb = &plane.band[pl][po];
            (pb.ibuf, pb.stride, pb.pshift)
        };
        let poff = pibuf
            + pstride as isize * (y >> 1) as isize
            + (x >> 1) as isize * coeff_size(ppshift);
        if ld_coeff(&plane.idwt.buf, poff, ppshift) != 0 {
            pred_ctx += 2;
        }
    }

    let cur = plane.band[level][ori].ibuf
        + y as isize * stride as isize
        + x as isize * es;

    if ori == 1 {
        // subband_hl
        sign_pred = ld_coeff(&plane.idwt.buf, cur + mstride_b, pshift);
    }
    if x != 0 {
        let a = ld_coeff(&plane.idwt.buf, cur - es, pshift);
        let b = ld_coeff(&plane.idwt.buf, cur + mstride_b, pshift);
        let cc = ld_coeff(&plane.idwt.buf, cur - es + mstride_b, pshift);
        if a | b | cc == 0 {
            pred_ctx += 1;
        }
        if ori == 2 {
            // subband_lh
            sign_pred = a;
        }
    } else if ld_coeff(&plane.idwt.buf, cur + mstride_b, pshift) == 0 {
        pred_ctx += 1;
    }

    let coeff_u = c.get_uint(pred_ctx as usize, CTX_COEFF_DATA, data) as u32;
    if coeff_u != 0 {
        let coeff = coeff_u
            .wrapping_mul(qfactor as u32)
            .wrapping_add(qoffset as u32)
            >> 2;
        let sign = c.get_bit(sign_ctx(sign_pred), data);
        let coeff = (coeff ^ 0u32.wrapping_sub(sign as u32)).wrapping_add(sign as u32);
        st_coeff(&mut plane.idwt.buf, cur, pshift, coeff as i32);
    } else {
        st_coeff(&mut plane.idwt.buf, cur, pshift, 0);
    }
}

impl DiracDecoder {
    /// `codeblock(s, b, gb, c, left, right, top, bottom, blockcnt_one, is_arith)`.
    #[allow(clippy::too_many_arguments)]
    fn codeblock(
        &mut self,
        comp: usize,
        level: usize,
        ori: usize,
        gb: &mut GetBitContext<'_>,
        c: &mut DiracArith,
        left: i32,
        right: i32,
        top: i32,
        bottom: i32,
        blockcnt_one: bool,
        is_arith: bool,
        data: &[u8],
    ) -> Result<(), i32> {
        // check for any coded coefficients in this codeblock
        if !blockcnt_one {
            let zero_block = if is_arith {
                c.get_bit(CTX_ZERO_BLOCK, data)
            } else {
                gb.get_bits1() as i32
            };
            if zero_block != 0 {
                return Ok(());
            }
        }

        if self.codeblock_mode != 0 && !(self.old_delta_quant != 0 && blockcnt_one) {
            let quant = if is_arith {
                c.get_int(CTX_DELTA_Q_F, CTX_DELTA_Q_DATA, data)
            } else {
                dirac_get_se_golomb(gb)
            };
            let bq = self.plane[comp].band[level][ori].quant;
            if quant > i32::MAX - bq || bq.wrapping_add(quant) < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.plane[comp].band[level][ori].quant = bq + quant;
        }

        let bq = self.plane[comp].band[level][ori].quant;
        if bq > DIRAC_MAX_QUANT_INDEX - 1 {
            self.plane[comp].band[level][ori].quant = 0;
            return Err(AVERROR_INVALIDDATA);
        }

        let qfactor = DIRAC_QSCALE_TAB[bq as usize];
        let qoffset = if self.num_refs == 0 {
            DIRAC_QOFFSET_INTRA_TAB[bq as usize] + 2
        } else {
            DIRAC_QOFFSET_INTER_TAB[bq as usize] + 2
        };

        let stride = self.plane[comp].band[level][ori].stride;
        let ibuf = self.plane[comp].band[level][ori].ibuf;
        let pshift = self.plane[comp].band[level][ori].pshift;
        let es = coeff_size(pshift);

        if is_arith {
            for y in top..bottom {
                if c.error != 0 {
                    return Err(c.error);
                }
                for x in left..right {
                    coeff_unpack_arith(
                        c,
                        qfactor,
                        qoffset,
                        &mut self.plane[comp],
                        level,
                        ori,
                        x,
                        y,
                        data,
                    );
                }
            }
        } else {
            for y in top..bottom {
                if gb.bits_left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for x in left..right {
                    let val = coeff_unpack_golomb(gb, qfactor, qoffset);
                    let off = ibuf + y as isize * stride as isize + x as isize * es;
                    st_coeff(&mut self.plane[comp].idwt.buf, off, pshift, val);
                }
            }
        }
        Ok(())
    }

    /// `intra_dc_prediction_{8,10}(band)` ([DIRAC_STD] 13.3).
    fn intra_dc_prediction(&mut self, comp: usize, level: usize, ori: usize) {
        let (ibuf, stride, width, height, pshift) = {
            let b = &self.plane[comp].band[level][ori];
            (b.ibuf, b.stride, b.width, b.height, b.pshift)
        };
        let buf = &mut self.plane[comp].idwt.buf;
        let es = coeff_size(pshift);
        let row = stride as isize;

        for x in 1..width {
            let prev = ld_coeff(buf, ibuf + (x - 1) as isize * es, pshift);
            let cur = ld_coeff(buf, ibuf + x as isize * es, pshift);
            st_coeff(buf, ibuf + x as isize * es, pshift, cur.wrapping_add(prev));
        }

        let mut off = ibuf + row;
        for _y in 1..height {
            let above = off - row;
            let p = ld_coeff(buf, above, pshift);
            let cur = ld_coeff(buf, off, pshift);
            st_coeff(buf, off, pshift, cur.wrapping_add(p));

            for x in 1..width {
                let xo = x as isize * es;
                let pred = ld_coeff(buf, off - es + xo, pshift)
                    .wrapping_add(ld_coeff(buf, above + xo, pshift))
                    .wrapping_add(ld_coeff(buf, above + xo - es, pshift));
                let cur = ld_coeff(buf, off + xo, pshift);
                st_coeff(buf, off + xo, pshift, cur.wrapping_add(divide3(pred)));
            }
            off += row;
        }
    }

    /// `decode_subband_internal(s, b, is_arith)`.
    fn decode_subband_internal(
        &mut self,
        comp: usize,
        level: usize,
        ori: usize,
        is_arith: bool,
        data: &[u8],
    ) -> Result<(), i32> {
        let cb_index = level + usize::from(ori != 0);
        let cb_width = self.codeblock[cb_index].0 as i32;
        let cb_height = self.codeblock[cb_index].1 as i32;
        let blockcnt_one = cb_width + cb_height == 2;

        let (length, coeff_off, bw, bh) = {
            let b = &self.plane[comp].band[level][ori];
            (b.length, b.coeff_data, b.width, b.height)
        };
        if length == 0 {
            return Ok(());
        }

        let start = coeff_off.min(data.len());
        let end = coeff_off.saturating_add(length as usize).min(data.len());
        let cdata = &data[start..end];
        let mut gb = GetBitContext::init_get_bits(cdata);
        let mut c = DiracArith::new();
        if is_arith {
            c.init(&mut gb, end.wrapping_sub(start) as i32);
        }

        let mut top = 0;
        for cb_y in 0..cb_height {
            let bottom = (i64::from(bh) * i64::from(cb_y + 1) / i64::from(cb_height)) as i32;
            let mut left = 0;
            for cb_x in 0..cb_width {
                let right = (i64::from(bw) * i64::from(cb_x + 1) / i64::from(cb_width)) as i32;
                // The arithmetic decoder's byte position is relative to the
                // subband's coefficient data, so hand `codeblock` that slice.
                self.codeblock(
                    comp,
                    level,
                    ori,
                    &mut gb,
                    &mut c,
                    left,
                    right,
                    top,
                    bottom,
                    blockcnt_one,
                    is_arith,
                    cdata,
                )?;
                left = right;
            }
            top = bottom;
        }

        if ori == 0 && self.num_refs == 0 {
            self.intra_dc_prediction(comp, level, ori);
        }
        Ok(())
    }

    /// `decode_component(s, comp)` ([DIRAC_STD] 13.4.1 core_transform_data()).
    fn decode_component(
        &mut self,
        comp: usize,
        gb: &mut GetBitContext<'_>,
        data: &[u8],
    ) -> Result<(), i32> {
        let mut bands: Vec<(usize, usize)> = Vec::new();
        let mut ret = [0i32; 3 * MAX_DWT_LEVELS + 1];
        let mut damaged_count = 0i32;

        for level in 0..self.wavelet_depth as usize {
            for ori in (usize::from(level > 0))..4 {
                bands.push((level, ori));

                gb.align_get_bits();
                let length = get_interleaved_ue_golomb(gb);
                self.plane[comp].band[level][ori].length = length;
                if length != 0 {
                    let quant = get_interleaved_ue_golomb(gb);
                    self.plane[comp].band[level][ori].quant = quant as i32;
                    if quant > (DIRAC_MAX_QUANT_INDEX - 1) as u32 {
                        self.plane[comp].band[level][ori].quant = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    gb.align_get_bits();
                    self.plane[comp].band[level][ori].coeff_data = (gb.get_bits_count() / 8) as usize;
                    let left_bytes = ffmax(gb.bits_left() / 8, 0) as u32;
                    if length > left_bytes {
                        self.plane[comp].band[level][ori].length = left_bytes;
                        damaged_count += 1;
                    }
                    let skip = (self.plane[comp].band[level][ori].length as i32).wrapping_mul(8);
                    gb.skip_bits_long(skip);
                }
            }
            // arithmetic coding has inter-level dependencies, so we can only
            // execute one level at a time
            if self.is_arith {
                for ori in (usize::from(level > 0))..4 {
                    ret[3 * level + ori] = match self.decode_subband_internal(comp, level, ori, true, data) {
                        Ok(()) => 0,
                        Err(e) => e,
                    };
                }
            }
        }
        // golomb coding has no inter-level dependencies, so we can execute all
        // subbands in parallel
        if !self.is_arith {
            for (idx, (level, ori)) in bands.iter().enumerate() {
                ret[idx] = match self.decode_subband_internal(comp, *level, *ori, false, data) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
            }
        }

        for r in ret.iter().take(self.wavelet_depth as usize * 3 + 1) {
            if *r < 0 {
                damaged_count += 1;
            }
        }
        if damaged_count > (self.wavelet_depth as i32 * 3 + 1) / 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
}

// ============================================================================
// Low-delay / high-quality slice decoding (diracdec.c 13.5)
// ============================================================================

impl DiracDecoder {
    /// `decode_subband(s, gb, quant, slice_x, slice_y, bits_end, b1, b2)`.
    #[allow(clippy::too_many_arguments)]
    fn decode_subband(
        &mut self,
        gb: &mut GetBitContext<'_>,
        quant: i32,
        slice_x: i32,
        slice_y: i32,
        bits_end: i32,
        p1: usize,
        p2: Option<usize>,
        level: usize,
        ori: usize,
    ) {
        let b1 = band_info(&self.plane[p1], level, ori);
        let b2 = p2.map(|p| band_info(&self.plane[p], level, ori));

        let left = b1.width * slice_x / self.num_x as i32;
        let right = b1.width * (slice_x + 1) / self.num_x as i32;
        let top = b1.height * slice_y / self.num_y as i32;
        let bottom = b1.height * (slice_y + 1) / self.num_y as i32;

        if quant > DIRAC_MAX_QUANT_INDEX - 1 {
            return;
        }
        let qfactor = DIRAC_QSCALE_TAB[quant as usize];
        let qoffset = DIRAC_QOFFSET_INTRA_TAB[quant as usize] + 2;
        // We have to constantly check for overread since the spec explicitly
        // requires this, with the meaning that all remaining coeffs are set to 0.
        if gb.get_bits_count() >= bits_end {
            return;
        }

        let es1 = coeff_size(b1.pshift);
        let mut o1 = b1.ibuf + top as isize * b1.stride as isize;
        let mut o2 = b2.map(|b| b.ibuf + top as isize * b.stride as isize);

        // Split the plane buffers so both can be written at once.
        let (buf1, mut buf2): (&mut [u8], Option<(&mut [u8], BandInfo)>) = match (p2, p1) {
            (None, _) => (&mut self.plane[p1].idwt.buf, None),
            (Some(p2), _) => {
                let (lo, hi) = if p1 < p2 { (p1, p2) } else { (p2, p1) };
                let b2info = b2.expect("b2 info");
                let (a, b) = self.plane.split_at_mut(hi);
                let buf_lo = &mut a[lo].idwt.buf;
                let buf_hi = &mut b[0].idwt.buf;
                if p1 < p2 {
                    (buf_lo, Some((buf_hi, b2info)))
                } else {
                    (buf_hi, Some((buf_lo, b2info)))
                }
            }
        };
        for _y in top..bottom {
            for x in left..right {
                let v = coeff_unpack_golomb(gb, qfactor, qoffset);
                st_coeff(buf1, o1 + x as isize * es1, b1.pshift, v);
                if gb.get_bits_count() >= bits_end {
                    return;
                }
                if let Some((b2buf, b2i)) = buf2.as_mut() {
                    let v = coeff_unpack_golomb(gb, qfactor, qoffset);
                    st_coeff(
                        b2buf,
                        o2.unwrap() + x as isize * coeff_size(b2i.pshift),
                        b2i.pshift,
                        v,
                    );
                    if gb.get_bits_count() >= bits_end {
                        return;
                    }
                }
            }
            o1 += b1.stride as isize;
            if let Some(b2i) = b2 {
                o2 = Some(o2.unwrap() + b2i.stride as isize);
            }
        }
    }

    /// `decode_lowdelay_slice(avctx, arg)` ([DIRAC_STD] 13.5.2).
    fn decode_lowdelay_slice(&mut self, slice: &DiracSlice, data: &[u8]) {
        let start = slice.start.min(data.len());
        let end = (start + (slice.bits.max(0) as usize) / 8).min(data.len());
        let mut gb = GetBitContext::init_get_bits(&data[start..end]);

        let quant_base = gb.get_bits(7) as i32; // [DIRAC_STD] qindex
        let length_bits = av_log2(8i32.wrapping_mul(slice.bytes) as u32) + 1;
        let luma_bits = gb.get_bits_long(length_bits) as i32;
        let luma_end = gb
            .get_bits_count()
            .wrapping_add(ffmin(luma_bits, gb.bits_left()));

        // [DIRAC_STD] 13.5.5.2 luma_slice_band
        for level in 0..self.wavelet_depth as usize {
            for ori in (usize::from(level > 0))..4 {
                let quant = ffmax(quant_base - self.lowdelay_quant[level][ori] as i32, 0);
                self.decode_subband(
                    &mut gb,
                    quant,
                    slice.slice_x,
                    slice.slice_y,
                    luma_end,
                    0,
                    None,
                    level,
                    ori,
                );
            }
        }

        // consume any unused bits from luma
        gb.skip_bits_long(gb.get_bits_count().wrapping_sub(luma_end));

        let chroma_bits = 8i32
            .wrapping_mul(slice.bytes)
            .wrapping_sub(7)
            .wrapping_sub(length_bits)
            .wrapping_sub(luma_bits);
        let chroma_end = gb
            .get_bits_count()
            .wrapping_add(ffmin(chroma_bits, gb.bits_left()));
        // [DIRAC_STD] 13.5.5.3 chroma_slice_band
        for level in 0..self.wavelet_depth as usize {
            for ori in (usize::from(level > 0))..4 {
                let quant = ffmax(quant_base - self.lowdelay_quant[level][ori] as i32, 0);
                self.decode_subband(
                    &mut gb,
                    quant,
                    slice.slice_x,
                    slice.slice_y,
                    chroma_end,
                    1,
                    Some(2),
                    level,
                    ori,
                );
            }
        }
    }

    /// `subband_coeffs(s, x, y, p, c[MAX_DWT_LEVELS])`: number of coefficients
    /// in a slice for plane `p`.
    fn subband_coeffs(&self, x: i32, y: i32, p: usize) -> (i32, [SliceCoeffs; MAX_DWT_LEVELS]) {
        let mut coeffs = [SliceCoeffs::default(); MAX_DWT_LEVELS];
        let mut coef = 0i32;
        for level in 0..self.wavelet_depth as usize {
            let b = &self.plane[p].band[level][3]; // orientation doesn't matter
            let o = &mut coeffs[level];
            o.top = b.height * y / self.num_y as i32;
            o.left = b.width * x / self.num_x as i32;
            o.tot_h = (b.width * (x + 1) / self.num_x as i32) - o.left;
            o.tot_v = (b.height * (y + 1) / self.num_y as i32) - o.top;
            o.tot = o.tot_h.wrapping_mul(o.tot_v);
            coef = coef.wrapping_add(o.tot.wrapping_mul(if level > 0 { 3 } else { 4 }));
        }
        (coef, coeffs)
    }

    /// `decode_hq_slice(s, slice, tmp_buf)` (VC-2 13.5.3).
    fn decode_hq_slice(&mut self, slice: &DiracSlice, data: &[u8]) -> Result<(), i32> {
        let start = slice.start.min(data.len());
        let end = (start + (slice.bits.max(0) as usize) / 8).min(data.len());
        let mut gb = GetBitContext::init_get_bits(&data[start..end]);

        gb.skip_bits_long((8i64.wrapping_mul(i64::from(self.highquality_prefix_bytes))) as i32);
        let quant_idx = gb.get_bits(8) as i32;

        if quant_idx > DIRAC_MAX_QUANT_INDEX - 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut qfactor = [[0i32; 4]; MAX_DWT_LEVELS];
        let mut qoffset = [[0i32; 4]; MAX_DWT_LEVELS];

        // Slice quantization (slice_quantizers() in the specs)
        for level in 0..self.wavelet_depth as usize {
            for ori in (usize::from(level > 0))..4 {
                let quant = ffmax(quant_idx - self.lowdelay_quant[level][ori] as i32, 0);
                qfactor[level][ori] = DIRAC_QSCALE_TAB[quant as usize];
                qoffset[level][ori] = DIRAC_QOFFSET_INTRA_TAB[quant as usize] + 2;
            }
        }

        // Luma + 2 Chroma planes
        for i in 0..3 {
            let length = self
                .highquality_size_scaler
                .wrapping_mul(u64::from(gb.get_bits(8)))
                .min(i64::MAX as u64) as i64;
            let bits_end = i64::from(gb.get_bits_count()).wrapping_add(8i64.wrapping_mul(length));
            gb.align_get_bits();
            let addr = (gb.get_bits_count() / 8) as usize;

            if length.wrapping_mul(8) > i64::from(gb.bits_left()) {
                return Err(AVERROR_INVALIDDATA);
            }

            let (coef_num, coeffs) = self.subband_coeffs(slice.slice_x, slice.slice_y, i);
            let coef_num = coef_num.max(0) as usize;
            let bytes = length.min(data.len() as i64).max(0) as usize;
            let src = data.get(start + addr..).unwrap_or(&[]);
            let coef_par = if self.pshift != 0 {
                golomb_read_32(src, bytes, &mut self.thread_buf32, coef_num)
            } else {
                golomb_read_16(src, bytes, &mut self.thread_buf16, coef_num)
            };

            if coef_num > coef_par {
                if self.pshift != 0 {
                    for v in self.thread_buf32.iter_mut().take(coef_num).skip(coef_par) {
                        *v = 0;
                    }
                } else {
                    for v in self.thread_buf16.iter_mut().take(coef_num).skip(coef_par) {
                        *v = 0;
                    }
                }
            }

            let mut off = 0usize;
            for level in 0..self.wavelet_depth as usize {
                let c = coeffs[level];
                for ori in (usize::from(level > 0))..4 {
                    let bi = band_info(&self.plane[i], level, ori);
                    let boff = bi.ibuf
                        + c.top as isize * bi.stride as isize
                        + c.left as isize * coeff_size(self.pshift);

                    // Change to c->tot_h <= 4 for AVX2 dequantization; the C
                    // table maps 0/2 to the int16 and 1/3 to the int32 kernel,
                    // i.e. the element type only depends on pshift.
                    if self.pshift != 0 {
                        dequant_subband_i32(
                            &self.thread_buf32,
                            off as isize,
                            &mut self.plane[i].idwt.buf,
                            boff,
                            bi.stride,
                            qfactor[level][ori],
                            qoffset[level][ori],
                            c.tot_v,
                            c.tot_h,
                        );
                    } else {
                        dequant_subband_i16(
                            &self.thread_buf16,
                            off as isize,
                            &mut self.plane[i].idwt.buf,
                            boff,
                            bi.stride,
                            qfactor[level][ori],
                            qoffset[level][ori],
                            c.tot_v,
                            c.tot_h,
                        );
                    }
                    off = off.wrapping_add(c.tot.max(0) as usize);
                }
            }

            let skip = bits_end.wrapping_sub(i64::from(gb.get_bits_count())) as i32;
            gb.skip_bits_long(skip);
        }

        Ok(())
    }

    /// `decode_lowdelay(s)` ([DIRAC_STD] 13.5.1 low_delay_transform_data()).
    fn decode_lowdelay(&mut self, gb: &mut GetBitContext<'_>, data: &[u8]) -> Result<(), i32> {
        // 8 because that's how much the golomb reader could overread junk
        // data from another plane/slice at most, and 512 because SIMD.
        let (coef0, _) = self.subband_coeffs(
            self.num_x as i32 - 1,
            self.num_y as i32 - 1,
            0,
        );
        let elem = (coef0.max(0) as usize).wrapping_add(8).wrapping_add(256);
        if self.thread_buf16.len() < elem {
            self.thread_buf16 = vec![0i16; elem];
        }
        if self.thread_buf32.len() < elem {
            self.thread_buf32 = vec![0i32; elem];
        }

        gb.align_get_bits();
        // [DIRAC_STD] 13.5.2 Slices. slice(sx,sy)
        let mut buf_pos = (gb.get_bits_count() / 8) as usize;
        let mut bufsize = gb.bits_left();
        let mut slices: Vec<DiracSlice> = Vec::new();
        let mut slice_num = 0usize;

        let hq = self.hq_picture;
        let num_x = self.num_x as i32;
        let num_y = self.num_y as i32;

        if hq {
            let mut slice_y = 0;
            while bufsize > 0 && slice_y < num_y {
                let mut slice_x = 0;
                while bufsize > 0 && slice_x < num_x {
                    let mut bytes: i64 = i64::from(self.highquality_prefix_bytes) + 1;
                    for _ in 0..3 {
                        if bytes <= i64::from(bufsize / 8) {
                            let b = data.get(buf_pos.wrapping_add(bytes as usize)).copied().unwrap_or(0);
                            bytes = (bytes as u64)
                                .wrapping_add(
                                    (u64::from(b))
                                        .wrapping_mul(self.highquality_size_scaler)
                                        .wrapping_add(1),
                                ) as i64;
                        }
                    }
                    if bytes < 0 || bytes >= i64::from(i32::MAX) || bytes.wrapping_mul(8) > i64::from(bufsize) {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    slices.push(DiracSlice {
                        start: buf_pos,
                        bits: bufsize,
                        slice_x,
                        slice_y,
                        bytes: bytes as i32,
                    });
                    slice_num += 1;

                    buf_pos = buf_pos.wrapping_add(bytes as usize);
                    if i64::from(bufsize / 8) >= bytes {
                        bufsize -= (bytes * 8) as i32;
                    } else {
                        bufsize = 0;
                    }
                    slice_x += 1;
                }
                slice_y += 1;
            }

            if num_x.wrapping_mul(num_y) as usize != slice_num {
                return Err(AVERROR_INVALIDDATA);
            }

            for sl in &slices {
                // The C row callback discards per-slice errors (execute2's
                // return value is not checked), so mirror that.
                let _ = self.decode_hq_slice(sl, data);
            }
        } else {
            let mut slice_y = 0;
            while bufsize > 0 && slice_y < num_y {
                let mut slice_x = 0;
                while bufsize > 0 && slice_x < num_x {
                    let num = i64::from(self.lowdelay_bytes.num);
                    let den = i64::from(self.lowdelay_bytes.den);
                    let bytes = ((slice_num as i64 + 1) * num / den)
                        .wrapping_sub(slice_num as i64 * num / den);
                    if bytes < 0 || bytes >= i64::from(i32::MAX) || bytes.wrapping_mul(8) > i64::from(bufsize) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    slices.push(DiracSlice {
                        start: buf_pos,
                        bits: bufsize,
                        slice_x,
                        slice_y,
                        bytes: bytes as i32,
                    });
                    slice_num += 1;

                    buf_pos = buf_pos.wrapping_add(bytes as usize);
                    if i64::from(bufsize / 8) >= bytes {
                        bufsize -= (bytes * 8) as i32;
                    } else {
                        bufsize = 0;
                    }
                    slice_x += 1;
                }
                slice_y += 1;
            }
            for sl in &slices {
                self.decode_lowdelay_slice(sl, data);
            }
        }

        if self.dc_prediction {
            for p in 0..3 {
                self.intra_dc_prediction(p, 0, 0); // [DIRAC_STD] 13.3
            }
        }

        Ok(())
    }
}

// ============================================================================
// Picture parameters (diracdec.c 11.2/11.3 and 12)
// ============================================================================

impl DiracDecoder {
    /// `init_planes(s)`.
    fn init_planes(&mut self) {
        let depth = self.wavelet_depth as i32;
        for i in 0..3 {
            let (csx, csy) = if i > 0 {
                (self.chroma_x_shift, self.chroma_y_shift)
            } else {
                (0, 0)
            };
            let p = &mut self.plane[i];
            p.width = (self.seq.width as i32) >> csx;
            p.height = (self.seq.height as i32) >> csy;
            p.idwt.width = calc_padding(p.width, depth);
            p.idwt.height = calc_padding(p.height, depth);
            p.idwt.stride = ffalign(p.idwt.width, 8) << (1 + self.pshift);

            let mut w = p.idwt.width;
            let mut h = p.idwt.height;
            for level in (0..depth as usize).rev() {
                w >>= 1;
                h >>= 1;
                for ori in (usize::from(level > 0))..4 {
                    let b = &mut p.band[level][ori];
                    b.pshift = self.pshift;
                    b.ibuf = p.idwt.buf_off;
                    b.level = level as i32;
                    b.stride = p.idwt.stride << (depth as usize - level);
                    b.width = w;
                    b.height = h;
                    b.orientation = ori as i32;

                    if ori & 1 != 0 {
                        b.ibuf += (w << (1 + b.pshift)) as isize;
                    }
                    if ori > 1 {
                        b.ibuf += (b.stride >> 1) as isize;
                    }

                    if level > 0 {
                        b.parent = Some((level - 1) * 4 + ori);
                    }
                }
            }

            if i > 0 {
                let (xblen0, yblen0, xbsep0, ybsep0) = {
                    let p0 = &self.plane[0];
                    (p0.xblen, p0.yblen, p0.xbsep, p0.ybsep)
                };
                let p = &mut self.plane[i];
                p.xblen = xblen0 >> csx;
                p.yblen = yblen0 >> csy;
                p.xbsep = xbsep0 >> csx;
                p.ybsep = ybsep0 >> csy;
            }

            let p = &mut self.plane[i];
            p.xoffset = ((p.xblen as i32 - p.xbsep as i32) / 2) as u8;
            p.yoffset = ((p.yblen as i32 - p.ybsep as i32) / 2) as u8;
        }
    }

    /// `dirac_unpack_prediction_parameters(s)` ([DIRAC_STD] 11.2).
    fn unpack_prediction_parameters(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        static DEFAULT_BLEN: [u8; 4] = [4, 12, 16, 24];

        gb.align_get_bits();
        // [DIRAC_STD] 11.2.2 Block parameters. block_parameters()
        let idx = get_interleaved_ue_golomb(gb);
        if idx > 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        if idx == 0 {
            self.plane[0].xblen = get_interleaved_ue_golomb(gb) as u8;
            self.plane[0].yblen = get_interleaved_ue_golomb(gb) as u8;
            self.plane[0].xbsep = get_interleaved_ue_golomb(gb) as u8;
            self.plane[0].ybsep = get_interleaved_ue_golomb(gb) as u8;
        } else {
            // [DIRAC_STD] preset_block_params(index). Table 11.1
            self.plane[0].xblen = DEFAULT_BLEN[(idx - 1) as usize];
            self.plane[0].yblen = DEFAULT_BLEN[(idx - 1) as usize];
            self.plane[0].xbsep = (4 * idx) as u8;
            self.plane[0].ybsep = (4 * idx) as u8;
        }

        let (xblen, yblen, xbsep, ybsep) = {
            let p = &self.plane[0];
            (p.xblen as i32, p.yblen as i32, p.xbsep as i32, p.ybsep as i32)
        };
        if xblen % (1 << self.chroma_x_shift) != 0
            || yblen % (1 << self.chroma_y_shift) != 0
            || xblen == 0
            || yblen == 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if xbsep == 0 || ybsep == 0 || xbsep < xblen / 2 || ybsep < yblen / 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if xbsep > xblen || ybsep > yblen {
            return Err(AVERROR_INVALIDDATA);
        }
        if ffmax(xblen, yblen) > MAX_BLOCKSIZE {
            return Err(AVERROR_PATCHWELCOME);
        }

        // [DIRAC_STD] 11.2.5 Motion vector precision.
        self.mv_precision = get_interleaved_ue_golomb(gb) as u8;
        if self.mv_precision > 3 {
            return Err(AVERROR_INVALIDDATA);
        }

        // [DIRAC_STD] 11.2.6 Global motion. global_motion()
        self.globalmc_flag = gb.get_bits1() != 0;
        if self.globalmc_flag {
            self.globalmc = [GlobalMc::default(); 2];
            for r in 0..self.num_refs as usize {
                let g = &mut self.globalmc[r];
                if gb.get_bits1() != 0 {
                    g.pan_tilt[0] = dirac_get_se_golomb(gb);
                    g.pan_tilt[1] = dirac_get_se_golomb(gb);
                }
                if gb.get_bits1() != 0 {
                    g.zrs_exp = get_interleaved_ue_golomb(gb);
                    g.zrs[0][0] = dirac_get_se_golomb(gb);
                    g.zrs[0][1] = dirac_get_se_golomb(gb);
                    g.zrs[1][0] = dirac_get_se_golomb(gb);
                    g.zrs[1][1] = dirac_get_se_golomb(gb);
                } else {
                    g.zrs[0][0] = 1;
                    g.zrs[1][1] = 1;
                }
                if gb.get_bits1() != 0 {
                    g.perspective_exp = get_interleaved_ue_golomb(gb);
                    g.perspective[0] = dirac_get_se_golomb(gb);
                    g.perspective[1] = dirac_get_se_golomb(gb);
                }
                if u64::from(g.perspective_exp) + u64::from(g.zrs_exp) > 30 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        // [DIRAC_STD] 11.2.7 Picture prediction mode.
        if get_interleaved_ue_golomb(gb) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // [DIRAC_STD] 11.2.8 Reference picture weight.
        self.weight_log2denom = 1;
        self.weight = [1, 1];

        if gb.get_bits1() != 0 {
            self.weight_log2denom = get_interleaved_ue_golomb(gb);
            if !(1..=8).contains(&self.weight_log2denom) {
                self.weight_log2denom = 1;
                return Err(AVERROR_INVALIDDATA);
            }
            self.weight[0] = dirac_get_se_golomb(gb) as i16;
            if self.num_refs == 2 {
                self.weight[1] = dirac_get_se_golomb(gb) as i16;
            }
        }
        Ok(())
    }

    /// `dirac_unpack_idwt_params(s)` ([DIRAC_STD] 11.3).
    fn unpack_idwt_params(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        gb.align_get_bits();

        self.zero_res = if self.num_refs != 0 {
            gb.get_bits1() != 0
        } else {
            false
        };
        if self.zero_res {
            return Ok(());
        }

        // [DIRAC_STD] 11.3.1 Transform parameters.
        let tmp = get_interleaved_ue_golomb(gb);
        if tmp > 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.wavelet_idx = tmp;

        let tmp = get_interleaved_ue_golomb(gb);
        if tmp > MAX_DWT_LEVELS as u32 || tmp < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.wavelet_depth = tmp;

        if !self.low_delay {
            // Codeblock parameters (core syntax only)
            if gb.get_bits1() != 0 {
                let depth = self.wavelet_depth as i32;
                for i in 0..=self.wavelet_depth as usize {
                    let tmp = get_interleaved_ue_golomb(gb);
                    if tmp < 1 || tmp > (self.seq.width as i32 >> (depth - i as i32)) as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.codeblock[i].0 = tmp;
                    let tmp = get_interleaved_ue_golomb(gb);
                    if tmp < 1 || tmp > (self.seq.height as i32 >> (depth - i as i32)) as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.codeblock[i].1 = tmp;
                }
                let tmp = get_interleaved_ue_golomb(gb);
                if tmp > 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.codeblock_mode = tmp;
            } else {
                for i in 0..=self.wavelet_depth as usize {
                    self.codeblock[i] = (1, 1);
                }
            }
        } else {
            self.num_x = get_interleaved_ue_golomb(gb);
            self.num_y = get_interleaved_ue_golomb(gb);
            let width = self.seq.width as i32;
            let height = self.seq.height as i32;
            if self.num_x.wrapping_mul(self.num_y) == 0
                || u64::from(self.num_x) * u64::from(self.num_y) > i32::MAX as u64
                || u64::from(self.num_x) * width as u64 > i32::MAX as u64
                || u64::from(self.num_y) * height as u64 > i32::MAX as u64
                || self.num_x > width as u32
                || self.num_y > height as u32
            {
                self.num_x = 0;
                self.num_y = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            if self.ld_picture {
                self.lowdelay_bytes.num = get_interleaved_ue_golomb(gb) as i32;
                self.lowdelay_bytes.den = get_interleaved_ue_golomb(gb) as i32;
                if self.lowdelay_bytes.den <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else if self.hq_picture {
                self.highquality_prefix_bytes = get_interleaved_ue_golomb(gb);
                self.highquality_size_scaler = u64::from(get_interleaved_ue_golomb(gb));
                if self.highquality_prefix_bytes >= (i32::MAX / 8) as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            // [DIRAC_STD] 11.3.5 Quantisation matrices. quant_matrix()
            if gb.get_bits1() != 0 {
                for level in 0..self.wavelet_depth as usize {
                    for i in (usize::from(level > 0))..4 {
                        self.lowdelay_quant[level][i] = get_interleaved_ue_golomb(gb) as u8;
                    }
                }
            } else {
                if self.wavelet_depth > 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let widx = self.wavelet_idx as usize;
                let depth = self.wavelet_depth;
                for level in 0..depth as usize {
                    for i in 0..4 {
                        let mut q = DIRAC_DEFAULT_QMAT[widx][level][i];
                        // haar with no shift differs for different depths
                        if self.wavelet_idx == 3 {
                            q = q.wrapping_add((4 * (depth - 1 - level as u32)) as u8);
                        }
                        self.lowdelay_quant[level][i] = q;
                    }
                }
            }
        }
        Ok(())
    }
}

/// `pred_sbsplit(sbsplit, stride, x, y)` with a flat row-major index.
fn pred_sbsplit(sbsplit: &[u8], idx: isize, stride: isize, x: i32, y: i32) -> u8 {
    static AVGSPLIT: [u8; 7] = [0, 0, 1, 1, 1, 2, 2];
    let get = |i: isize| -> u8 {
        if i < 0 {
            0
        } else {
            sbsplit.get(i as usize).copied().unwrap_or(0)
        }
    };
    if x | y == 0 {
        0
    } else if y == 0 {
        get(idx - 1)
    } else if x == 0 {
        get(idx - stride)
    } else {
        AVGSPLIT[(get(idx - 1) as usize) + (get(idx - stride) as usize) + (get(idx - stride - 1) as usize)]
    }
}

impl DiracBlock {
    /// `pred_block_mode(block, stride, x, y, refmask)`.
    fn pred_mode(blocks: &[DiracBlock], idx: isize, stride: isize, x: i32, y: i32, refmask: u8) -> u8 {
        let get = |i: isize| -> u8 {
            if i < 0 {
                0
            } else {
                blocks.get(i as usize).map_or(0, |b| b.ref_ & refmask)
            }
        };
        if x | y == 0 {
            0
        } else if y == 0 {
            get(idx - 1)
        } else if x == 0 {
            get(idx - stride)
        } else {
            let pred = get(idx - 1) as i32 + get(idx - stride) as i32 + get(idx - stride - 1) as i32;
            ((pred >> 1) & refmask as i32) as u8
        }
    }

    /// `pred_block_dc(block, stride, x, y)`.
    fn pred_dc(blocks: &[DiracBlock], idx: isize, stride: isize, x: i32, y: i32, block: &mut DiracBlock) {
        let get = |i: isize| -> Option<DiracBlock> {
            if i < 0 {
                None
            } else {
                blocks.get(i as usize).copied()
            }
        };
        block.dc = [0; 3];
        let mut n = 0;
        if x != 0 {
            if let Some(nb) = get(idx - 1) {
                if nb.ref_ & 3 == 0 {
                    for i in 0..3 {
                        block.dc[i] = block.dc[i].wrapping_add(nb.dc[i]);
                    }
                    n += 1;
                }
            }
        }
        if y != 0 {
            if let Some(nb) = get(idx - stride) {
                if nb.ref_ & 3 == 0 {
                    for i in 0..3 {
                        block.dc[i] = block.dc[i].wrapping_add(nb.dc[i]);
                    }
                    n += 1;
                }
            }
        }
        if x != 0 && y != 0 {
            if let Some(nb) = get(idx - 1 - stride) {
                if nb.ref_ & 3 == 0 {
                    for i in 0..3 {
                        block.dc[i] = block.dc[i].wrapping_add(nb.dc[i]);
                    }
                    n += 1;
                }
            }
        }
        if n == 2 {
            for i in 0..3 {
                block.dc[i] = ((block.dc[i] as i32 + 1) >> 1) as i16;
            }
        } else if n == 3 {
            for i in 0..3 {
                block.dc[i] = divide3(block.dc[i] as i32) as i16;
            }
        }
    }

    /// `pred_mv(block, stride, x, y, ref)`.
    fn pred_mv(blocks: &[DiracBlock], idx: isize, stride: isize, x: i32, y: i32, r: usize, block: &mut DiracBlock) {
        let refmask = (r + 1) as u8;
        let mask = refmask | DIRAC_REF_MASK_GLOBAL;
        let mut pred: [(i16, i16); 3] = [(0, 0); 3];
        let mut n = 0;
        let consider = |i: isize, pred: &mut [(i16, i16); 3], n: &mut usize| {
            if i >= 0 {
                if let Some(nb) = blocks.get(i as usize) {
                    if nb.ref_ & mask == refmask {
                        pred[*n] = (nb.mv[r][0], nb.mv[r][1]);
                        *n += 1;
                    }
                }
            }
        };
        if x != 0 {
            consider(idx - 1, &mut pred, &mut n);
        }
        if y != 0 {
            consider(idx - stride, &mut pred, &mut n);
        }
        if x != 0 && y != 0 {
            consider(idx - stride - 1, &mut pred, &mut n);
        }
        match n {
            0 => {
                block.mv[r][0] = 0;
                block.mv[r][1] = 0;
            }
            1 => {
                block.mv[r][0] = pred[0].0;
                block.mv[r][1] = pred[0].1;
            }
            2 => {
                block.mv[r][0] = ((pred[0].0 as i32 + pred[1].0 as i32 + 1) >> 1) as i16;
                block.mv[r][1] = ((pred[0].1 as i32 + pred[1].1 as i32 + 1) >> 1) as i16;
            }
            _ => {
                block.mv[r][0] = mid_pred(pred[0].0 as i32, pred[1].0 as i32, pred[2].0 as i32) as i16;
                block.mv[r][1] = mid_pred(pred[0].1 as i32, pred[1].1 as i32, pred[2].1 as i32) as i16;
            }
        }
    }

    /// `global_mv(s, block, x, y, ref)`.
    fn global_mv(g: &GlobalMc, block: &mut DiracBlock, x: i32, y: i32, r: usize) {
        let ez = g.zrs_exp;
        let ep = g.perspective_exp;
        let a = g.zrs;
        let bb = g.pan_tilt;
        let cc = g.perspective;

        let m = (1i64 << ep) - (cc[0] as i64 * x as i64 + cc[1] as i64 * y as i64);
        let tx = a[0][0] as i64 * x as i64 + a[0][1] as i64 * y as i64 + (1i64 << ez) * bb[0] as i64;
        let ty = a[1][0] as i64 * x as i64 + a[1][1] as i64 * y as i64 + (1i64 << ez) * bb[1] as i64;
        let mx = m.wrapping_mul(tx);
        let my = m.wrapping_mul(ty);
        let shift = (ez + ep) as u32;
        block.mv[r][0] = ((mx + (1i64 << shift)) >> shift) as i16;
        block.mv[r][1] = ((my + (1i64 << shift)) >> shift) as i16;
    }
}

/// `propagate_block_data(block, stride, size)`.
fn propagate_block_data(blmotion: &mut [DiracBlock], idx: usize, stride: i32, size: i32) {
    let blk = match blmotion.get(idx) {
        Some(b) => *b,
        None => return,
    };
    let mut dst = idx;
    for x in 1..size as usize {
        if let Some(d) = blmotion.get_mut(dst + x) {
            *d = blk;
        }
    }
    for _y in 1..size {
        dst += stride as usize;
        for x in 0..size as usize {
            if let Some(d) = blmotion.get_mut(dst + x) {
                *d = blk;
            }
        }
    }
}

impl DiracDecoder {
    /// `decode_block_params(s, arith, block, stride, x, y)`.
    fn decode_block_params(
        &mut self,
        arith: &mut [DiracArith; 8],
        idx: usize,
        stride: i32,
        x: i32,
        y: i32,
        data: &[u8],
    ) {
        let mut block = self.blmotion.get(idx).copied().unwrap_or_default();
        block.ref_ = DiracBlock::pred_mode(
            &self.blmotion,
            idx as isize,
            stride as isize,
            x,
            y,
            DIRAC_REF_MASK_REF1,
        );
        block.ref_ ^= arith[0].get_bit(CTX_PMODE_REF1, data) as u8;

        if self.num_refs == 2 {
            block.ref_ |= DiracBlock::pred_mode(
                &self.blmotion,
                idx as isize,
                stride as isize,
                x,
                y,
                DIRAC_REF_MASK_REF2,
            );
            block.ref_ ^= (arith[0].get_bit(CTX_PMODE_REF2, data) as u8) << 1;
        }

        if block.ref_ == 0 {
            DiracBlock::pred_dc(&self.blmotion, idx as isize, stride as isize, x, y, &mut block);
            for i in 0..3 {
                let v = arith[1 + i].get_int(CTX_DC_F1, CTX_DC_DATA, data);
                block.dc[i] = (block.dc[i] as i32).wrapping_add(v) as i16;
            }
            self.blmotion[idx] = block;
            return;
        }

        if self.globalmc_flag {
            block.ref_ |= DiracBlock::pred_mode(
                &self.blmotion,
                idx as isize,
                stride as isize,
                x,
                y,
                DIRAC_REF_MASK_GLOBAL,
            );
            block.ref_ ^= (arith[0].get_bit(CTX_GLOBAL_BLOCK, data) as u8) << 2;
        }

        for i in 0..self.num_refs as usize {
            if block.ref_ & (1 << i) != 0 {
                if block.ref_ & DIRAC_REF_MASK_GLOBAL != 0 {
                    DiracBlock::global_mv(&self.globalmc[i], &mut block, x, y, i);
                } else {
                    DiracBlock::pred_mv(&self.blmotion, idx as isize, stride as isize, x, y, i, &mut block);
                    let vx = arith[4 + 2 * i].get_int(CTX_MV_F1, CTX_MV_DATA, data);
                    let vy = arith[5 + 2 * i].get_int(CTX_MV_F1, CTX_MV_DATA, data);
                    block.mv[i][0] = (block.mv[i][0] as i32).wrapping_add(vx) as i16;
                    block.mv[i][1] = (block.mv[i][1] as i32).wrapping_add(vy) as i16;
                }
            }
        }
        self.blmotion[idx] = block;
    }

    /// `dirac_unpack_block_motion_data(s)` ([DIRAC_STD] 12).
    fn unpack_block_motion_data(
        &mut self,
        gb: &mut GetBitContext<'_>,
        data: &[u8],
    ) -> Result<(), i32> {
        gb.align_get_bits();

        // [DIRAC_STD] 11.2.4 and 12.2.1 Number of blocks and superblocks
        self.sbwidth = divrndup(self.seq.width as i32, 4 * self.plane[0].xbsep as i32);
        self.sbheight = divrndup(self.seq.height as i32, 4 * self.plane[0].ybsep as i32);
        self.blwidth = 4 * self.sbwidth;
        self.blheight = 4 * self.sbheight;

        let mut arith: [DiracArith; 8] = std::array::from_fn(|_| DiracArith::new());

        // [DIRAC_STD] 12.3.1 Superblock splitting modes.
        let len = get_interleaved_ue_golomb(gb) as i32;
        arith[0].init(gb, len);
        for y in 0..self.sbheight {
            for x in 0..self.sbwidth {
                let split = arith[0].get_uint(CTX_SB_F1, CTX_SB_DATA, data);
                if split > 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let idx = (y * self.sbwidth + x) as isize;
                let pred = pred_sbsplit(&self.sbsplit, idx, self.sbwidth as isize, x, y);
                let slot = (idx as usize).min(self.sbsplit.len().saturating_sub(1));
                if let Some(v) = self.sbsplit.get_mut(slot) {
                    *v = ((split + pred as i32) % 3) as u8;
                }
            }
        }

        // setup arith decoding
        let len = get_interleaved_ue_golomb(gb) as i32;
        arith[0].init(gb, len);
        for i in 0..self.num_refs as usize {
            let l = get_interleaved_ue_golomb(gb) as i32;
            arith[4 + 2 * i].init(gb, l);
            let l = get_interleaved_ue_golomb(gb) as i32;
            arith[5 + 2 * i].init(gb, l);
        }
        for i in 0..3 {
            let l = get_interleaved_ue_golomb(gb) as i32;
            arith[1 + i].init(gb, l);
        }

        for y in 0..self.sbheight {
            for x in 0..self.sbwidth {
                let split = self
                    .sbsplit
                    .get((y * self.sbwidth + x) as usize)
                    .copied()
                    .unwrap_or(0);
                let blkcnt = 1 << split;
                let step = 4 >> split;
                for q in 0..blkcnt {
                    for pp in 0..blkcnt {
                        let bx = 4 * x + pp * step;
                        let by = 4 * y + q * step;
                        let idx = (by * self.blwidth + bx) as usize;
                        self.decode_block_params(&mut arith, idx, self.blwidth, bx, by, data);
                        propagate_block_data(&mut self.blmotion, idx, self.blwidth, step);
                    }
                }
            }
        }

        for i in 0..4 + 2 * self.num_refs as usize {
            if arith[i].error != 0 {
                return Err(arith[i].error);
            }
        }
        Ok(())
    }
}

// ============================================================================
// Picture decoding and frame output (diracdec.c)
// ============================================================================

impl DiracDecoder {
    /// `alloc_sequence_buffers(s)`.
    fn alloc_sequence_buffers(&mut self) -> Result<(), i32> {
        let sbwidth = divrndup(self.seq.width as i32, 4);
        let sbheight = divrndup(self.seq.height as i32, 4);

        for i in 0..3 {
            let (csx, csy) = if i > 0 {
                (self.chroma_x_shift, self.chroma_y_shift)
            } else {
                (0, 0)
            };
            let max_xblen = MAX_BLOCKSIZE >> csx;
            let max_yblen = MAX_BLOCKSIZE >> csy;
            let w = (self.seq.width as i32) >> csx;
            let h = (self.seq.height as i32) >> csy;

            // We allocate the max we support here since num decompositions
            // can change from frame to frame. Stride is aligned to 16 for
            // SIMD, and 1<<MAX_DWT_LEVELS top padding to avoid if(y>0) in
            // arith decoding. MAX_BLOCKSIZE padding for MC: blocks can spill
            // up to half of that on each side.
            let top_padding = ffmax(1 << MAX_DWT_LEVELS, max_yblen / 2);
            let w = ffalign(calc_padding(w, MAX_DWT_LEVELS as i32), 8);
            let h = top_padding
                .wrapping_add(calc_padding(h, MAX_DWT_LEVELS as i32))
                .wrapping_add(max_yblen / 2);
            let bps = 2 << self.pshift;

            let p = &mut self.plane[i];
            let size = (w.wrapping_add(max_xblen)).max(0) as usize
                * h.max(0) as usize
                * bps as usize;
            p.idwt.buf = vec![0u8; size];
            p.idwt.buf_off = top_padding.wrapping_mul(w).wrapping_mul(bps) as isize;
            p.idwt.tmp = vec![0u8; (w.max(0) as usize + 16) * bps as usize];
        }

        // fixme: allocate using real stride here
        self.sbsplit = vec![0u8; (sbwidth as usize).saturating_mul(sbheight as usize)];
        self.blmotion = vec![
            DiracBlock::default();
            (sbwidth as usize)
                .saturating_mul(sbheight as usize)
                .saturating_mul(16)
        ];
        Ok(())
    }

    /// `alloc_buffers(s, stride)`.
    fn alloc_buffers(&mut self, stride: i32) -> Result<(), i32> {
        let h = self.seq.height as i32;
        let stride = stride.max(self.seq.width as i32) + 64;

        if self.buffer_stride >= stride {
            return Ok(());
        }
        self.buffer_stride = 0;

        self.mctmp = vec![0u16; (stride + MAX_BLOCKSIZE).max(0) as usize * (h + 5 * MAX_BLOCKSIZE).max(0) as usize];
        self.mcscratch = vec![0u8; stride.max(0) as usize * MAX_BLOCKSIZE as usize];

        self.buffer_stride = stride;
        Ok(())
    }

    /// `free_sequence_buffers(s)`.
    fn free_sequence_buffers(&mut self) {
        for i in 0..MAX_FRAMES {
            if self.all_frames[i].has_data {
                self.all_frames[i].unref();
            }
            for j in 0..3 {
                for k in 1..4 {
                    self.all_frames[i].hpel_base[j][k] = None;
                }
            }
        }

        self.ref_frames = [None; MAX_REFERENCE_FRAMES + 1];
        self.delay_frames = [None; MAX_DELAY + 1];

        for i in 0..3 {
            self.plane[i].idwt.buf = Vec::new();
            self.plane[i].idwt.tmp = Vec::new();
            self.plane[i].idwt.buf_off = 0;
        }

        self.buffer_stride = 0;
        self.sbsplit = Vec::new();
        self.blmotion = Vec::new();
        self.mctmp = Vec::new();
        self.mcscratch = Vec::new();
    }

    /// `get_buffer_with_edge(avctx, f, flags)`.
    fn get_buffer_with_edge(&mut self, idx: usize) -> Result<(), i32> {
        let width = self.seq.width as i32;
        let height = self.seq.height as i32;
        let format = self.seq.pix_fmt;
        let (csx, csy) = (self.chroma_x_shift, self.chroma_y_shift);
        self.all_frames[idx].get_buffer_with_edge(width, height, format, csx, csy)
    }

    /// `remove_frame(framelist, picnum)`.
    fn remove_frame(list: &mut [Option<usize>], frames: &[DiracFrame], picnum: u32) -> Option<usize> {
        let mut remove_pic = None;
        let mut remove_idx = 0;
        let mut i = 0;
        while i < list.len() {
            match list[i] {
                Some(f) => {
                    if frames.get(f).is_some_and(|fr| fr.picture_number == picnum) {
                        remove_pic = Some(f);
                        remove_idx = i;
                    }
                }
                None => break,
            }
            i += 1;
        }
        if remove_pic.is_some() {
            let mut i = remove_idx;
            while i < list.len() && list[i].is_some() {
                list[i] = if i + 1 < list.len() { list[i + 1] } else { None };
                i += 1;
            }
        }
        remove_pic
    }

    /// `add_frame(framelist, maxframes, frame)`.
    fn add_frame(list: &mut [Option<usize>], maxframes: usize, frame: usize) -> Result<(), ()> {
        for slot in list.iter_mut().take(maxframes) {
            if slot.is_none() {
                *slot = Some(frame);
                return Ok(());
            }
        }
        Err(())
    }

    /// `dirac_decode_picture_header(s)` ([DIRAC_STD] 11.1.1).
    fn decode_picture_header(
        &mut self,
        gb: &mut GetBitContext<'_>,
        data: &[u8],
    ) -> Result<(), i32> {
        let cur = self.current_picture.ok_or(AVERROR_INVALIDDATA)?;

        // [DIRAC_STD] 11.1.1 Picture Header. picture_header() PICTURE_NUM
        let picnum = gb.get_bits_long(32);
        self.all_frames[cur].picture_number = picnum;

        // if this is the first keyframe after a sequence header, start our
        // reordering from here
        if self.frame_number < 0 {
            self.frame_number = i64::from(picnum);
        }

        self.ref_pics = [None; 2];
        for i in 0..self.num_refs as usize {
            let refnum = picnum.wrapping_add(dirac_get_se_golomb(gb) as u32);
            let mut refdist: i64 = i64::MAX;

            // find the closest reference to the one we want
            let mut j = 0;
            while j < MAX_REFERENCE_FRAMES && refdist != 0 {
                if let Some(f) = self.ref_frames[j] {
                    let diff = self.all_frames[f].picture_number.wrapping_sub(refnum) as i64;
                    if diff < refdist {
                        self.ref_pics[i] = Some(f);
                        refdist = diff;
                    }
                }
                j += 1;
            }

            // if there were no references at all, allocate one
            if self.ref_pics[i].is_none() {
                for j in 0..MAX_FRAMES {
                    if !self.all_frames[j].has_data {
                        self.ref_pics[i] = Some(j);
                        self.get_buffer_with_edge(j)?;
                        break;
                    }
                }
            }

            if self.ref_pics[i].is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // retire the reference frames that are not used anymore
        if self.all_frames[cur].reference != 0 {
            let retire = picnum.wrapping_add(dirac_get_se_golomb(gb) as u32);
            if retire != picnum {
                if let Some(rp) = Self::remove_frame(&mut self.ref_frames, &self.all_frames, retire) {
                    self.all_frames[rp].reference &= DELAYED_PIC_REF;
                }
            }

            // if reference array is full, remove the oldest as per the spec
            while Self::add_frame(&mut self.ref_frames, MAX_REFERENCE_FRAMES, cur).is_err() {
                let first = self.ref_frames[0].unwrap_or(cur);
                let pn = self.all_frames[first].picture_number;
                if let Some(rp) = Self::remove_frame(&mut self.ref_frames, &self.all_frames, pn) {
                    self.all_frames[rp].reference &= DELAYED_PIC_REF;
                }
            }
        }

        if self.num_refs != 0 {
            // [DIRAC_STD] 11.2 Picture Prediction Data. picture_prediction()
            self.unpack_prediction_parameters(gb)?;
            // [DIRAC_STD] 12. Block motion data syntax
            self.unpack_block_motion_data(gb, data)?;
        }
        // [DIRAC_STD] 11.3 Wavelet transform data
        self.unpack_idwt_params(gb)?;

        self.init_planes();
        Ok(())
    }

    /// Clear the visible part of a plane's IDWT buffer (`memset(p->idwt.buf,
    /// 0, p->idwt.stride * p->idwt.height)`).
    fn clear_plane_buf(&mut self, comp: usize) {
        let p = &mut self.plane[comp];
        let start = p.idwt.buf_off.max(0) as usize;
        let len = (i64::from(p.idwt.stride) * i64::from(p.idwt.height)).max(0) as usize;
        let end = start.saturating_add(len).min(p.idwt.buf.len());
        if let Some(s) = p.idwt.buf.get_mut(start..end) {
            s.fill(0);
        }
    }

    /// `dirac_decode_frame_internal(s)` ([DIRAC_STD] 13.0 transform_data()).
    fn decode_frame_internal(
        &mut self,
        gb: &mut GetBitContext<'_>,
        data: &[u8],
    ) -> Result<(), i32> {
        if self.low_delay {
            // [DIRAC_STD] 13.5.1 low_delay_transform_data()
            if !self.hq_picture {
                for comp in 0..3 {
                    self.clear_plane_buf(comp);
                }
            }
            if !self.zero_res {
                self.decode_lowdelay(gb, data)?;
            }
        }

        let cur_idx = self.current_picture.ok_or(AVERROR_INVALIDDATA)?;
        let mut cur = std::mem::replace(&mut self.all_frames[cur_idx], DiracFrame::empty());
        let res = if self.pshift != 0 {
            self.decode_frame_planes::<i32>(&mut cur, gb, data)
        } else {
            self.decode_frame_planes::<i16>(&mut cur, gb, data)
        };
        self.all_frames[cur_idx] = cur;
        res
    }

    /// The per-component body of `dirac_decode_frame_internal`.
    fn decode_frame_planes<S: DwtSample>(
        &mut self,
        cur: &mut DiracFrame,
        gb: &mut GetBitContext<'_>,
        data: &[u8],
    ) -> Result<(), i32> {
        let kind = match self.wavelet_idx {
            0 => DwtKind::Dd97,
            1 => DwtKind::Legall53,
            2 => DwtKind::Dd137,
            3 => DwtKind::Haar0,
            4 => DwtKind::Haar1,
            5 => DwtKind::Fidelity,
            _ => DwtKind::Daub97,
        };
        let depth = self.wavelet_depth as i32;

        for comp in 0..3 {
            let width = self.plane[comp].width;
            let height = self.plane[comp].height;
            let stride = self.plane[comp].stride;
            let idwt_stride = self.plane[comp].idwt.stride;

            if !self.zero_res && !self.low_delay {
                self.clear_plane_buf(comp);
                // [DIRAC_STD] 13.4.1 core_transform_data()
                self.decode_component(comp, gb, data)?;
            }

            {
                let (w, h, off) = {
                    let p = &self.plane[comp];
                    (p.idwt.width, p.idwt.height, p.idwt.buf_off)
                };
                self.dwt[comp].init::<S>(off, w, h, idwt_stride, depth, kind);
            }

            if self.num_refs == 0 {
                // intra
                for y in (0..height).step_by(16) {
                    let idx = (self.bit_depth - 8) >> 1;
                    {
                        let p = &mut self.plane[comp];
                        let DwtPlane { buf, tmp, .. } = &mut p.idwt;
                        self.dwt[comp].slice2::<S>(buf, tmp, y + 16);
                    }
                    put_signed_rect_clamped(
                        &mut cur.planes[comp],
                        cur.base[comp] + y as isize * stride as isize,
                        stride,
                        &self.plane[comp].idwt.buf,
                        self.plane[comp].idwt.buf_off + y as isize * idwt_stride as isize,
                        idwt_stride,
                        width,
                        16,
                        idx,
                    );
                }
            } else {
                // inter
                for i in 0..self.num_refs as usize {
                    let r = self.ref_pics[i].unwrap_or(0);
                    self.all_frames[r].interpolate_refplane(comp, width, height, self.mv_precision);
                }

                let weighted =
                    self.weight_log2denom > 1 || self.weight[0] != 1 || self.weight[1] != 1;
                let ybsep = self.plane[comp].ybsep as i32;
                let xoffset = self.plane[comp].xoffset as i32;
                let yoffset = self.plane[comp].yoffset as i32;
                let rowheight = ybsep.wrapping_mul(stride);
                let blheight = self.blheight;

                // memset(s->mctmp, 0, 4*p->yoffset*p->stride) - u16 elements
                let n = (2i64 * yoffset as i64 * stride as i64).max(0) as usize;
                for v in self.mctmp.iter_mut().take(n) {
                    *v = 0;
                }

                let mut dsty = -yoffset;
                let mut y = 0;
                while y < blheight {
                    let start = ffmax(dsty, 0);
                    init_obmc_weights(&self.plane[comp], &mut self.obmc_weight, blheight, y);

                    let h = if y == blheight - 1 || start + ybsep > height {
                        height - start
                    } else {
                        ybsep - (start - dsty)
                    };
                    if h <= 0 {
                        break;
                    }

                    let base = y as isize * rowheight as isize;
                    let zoff = base + 2 * yoffset as isize * stride as isize;
                    for k in 0..rowheight.max(0) {
                        if let Some(v) = self.mctmp.get_mut((zoff + k as isize).max(0) as usize) {
                            *v = 0;
                        }
                    }

                    self.mc_row(cur, y, comp, dsty, weighted);

                    let moff = base
                        + (start - dsty) as isize * stride as isize
                        + xoffset as isize;
                    {
                        let p = &mut self.plane[comp];
                        let DwtPlane { buf, tmp, .. } = &mut p.idwt;
                        self.dwt[comp].slice2::<S>(buf, tmp, start + h);
                    }
                    add_rect_clamped(
                        &mut cur.planes[comp],
                        cur.base[comp] + start as isize * stride as isize,
                        stride,
                        &self.mctmp,
                        moff,
                        &self.plane[comp].idwt.buf,
                        self.plane[comp].idwt.buf_off + start as isize * idwt_stride as isize,
                        idwt_stride,
                        width,
                        h,
                    );

                    dsty += ybsep;
                    y += 1;
                }
            }
        }
        Ok(())
    }

    /// `mc_row(s, block, mctmp, plane, dsty)`.
    fn mc_row(&mut self, _cur: &mut DiracFrame, y: i32, plane: usize, dsty: i32, weighted: bool) {
        let p = &self.plane[plane];
        let stride = p.stride;
        let xbsep = p.xbsep as i32;
        let xoffset = p.xoffset as i32;
        let rowheight = (p.ybsep as i32).wrapping_mul(stride);
        let mut moff = y as isize * rowheight as isize;
        let mut dstx = xbsep - xoffset;
        let blwidth = self.blwidth;
        let block_base = y as usize * blwidth.max(0) as usize;

        let refs: Vec<&DiracFrame> = (0..self.num_refs.max(0) as usize)
            .map(|i| &self.all_frames[self.ref_pics[i].unwrap_or(0)])
            .collect();
        let mv_precision = self.mv_precision;
        let (csx, csy) = (self.chroma_x_shift, self.chroma_y_shift);
        let wld = self.weight_log2denom;
        let w = self.weight;

        let get_block = |blmotion: &[DiracBlock], idx: usize| -> DiracBlock {
            blmotion.get(idx).copied().unwrap_or_default()
        };

        let block0 = get_block(&self.blmotion, block_base);
        block_mc(
            &refs,
            &block0,
            &mut self.mctmp,
            moff,
            &self.obmc_weight[0],
            0,
            plane,
            -xoffset,
            dsty,
            p,
            &mut self.mcscratch,
            mv_precision,
            csx,
            csy,
            wld,
            w,
            weighted,
        );
        moff += xbsep as isize;

        let mut x = 1;
        while x < blwidth - 1 {
            let block = get_block(&self.blmotion, block_base + x as usize);
            block_mc(
                &refs,
                &block,
                &mut self.mctmp,
                moff,
                &self.obmc_weight[1],
                0,
                plane,
                dstx,
                dsty,
                p,
                &mut self.mcscratch,
                mv_precision,
                csx,
                csy,
                wld,
                w,
                weighted,
            );
            dstx += xbsep;
            moff += xbsep as isize;
            x += 1;
        }
        let block = get_block(&self.blmotion, block_base + x as usize);
        block_mc(
            &refs,
            &block,
            &mut self.mctmp,
            moff,
            &self.obmc_weight[2],
            0,
            plane,
            dstx,
            dsty,
            p,
            &mut self.mcscratch,
            mv_precision,
            csx,
            csy,
            wld,
            w,
            weighted,
        );
    }

    /// `dirac_decode_data_unit(avctx, buf, size)` with the packet's
    /// `GetBitContext` built on `buf[13..]`.
    fn decode_data_unit(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < DATA_UNIT_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let parse_code = buf[4];
        let data = &buf[DATA_UNIT_HEADER_SIZE..];
        let mut gb = GetBitContext::init_get_bits(data);

        if parse_code == DIRAC_PCODE_SEQ_HEADER {
            if self.seen_sequence_header {
                return Ok(());
            }
            // [DIRAC_STD] 10. Sequence header
            let dsh = parse_sequence_header(data)?;
            // ff_set_dimensions: reject dimensions av_image_check_size2
            // would refuse (never panic / abort on a huge allocation).
            if dsh.width == 0
                || dsh.height == 0
                || dsh.width > 65535
                || dsh.height > 65535
                || (dsh.width as u64) * (dsh.height as u64) > (1u64 << 30)
            {
                return Err(AVERROR_EINVAL);
            }
            self.seq = dsh;
            self.bit_depth = self.seq.bit_depth;
            self.version_major = self.seq.version_major;
            self.version_minor = self.seq.version_minor;
            self.pshift = i32::from(self.bit_depth > 8);
            let (csx, csy) =
                chroma_sub_sample(self.seq.pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
            self.chroma_x_shift = csx;
            self.chroma_y_shift = csy;
            self.alloc_sequence_buffers()?;
            self.seen_sequence_header = true;
        } else if parse_code == DIRAC_PCODE_END_SEQ {
            // [DIRAC_STD] End of Sequence
            self.free_sequence_buffers();
            self.seen_sequence_header = false;
        } else if parse_code == DIRAC_PCODE_AUX {
            if data.first() == Some(&1) {
                // encoder implementation/version
                self.parse_aux_version(&data[1..]);
            }
        } else if parse_code & 0x8 != 0 {
            // picture data unit
            if !self.seen_sequence_header {
                return Err(AVERROR_INVALIDDATA);
            }

            // find an unused frame
            let mut pic = None;
            for i in 0..MAX_FRAMES {
                if !self.all_frames[i].has_data {
                    pic = Some(i);
                }
            }
            let pic = pic.ok_or(AVERROR_INVALIDDATA)?;
            self.all_frames[pic].unref();

            // [DIRAC_STD] Defined in 9.6.1 ...
            let tmp = parse_code & 0x03; // [DIRAC_STD] num_refs()
            if tmp > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.num_refs = i32::from(tmp);
            self.is_arith = (parse_code & 0x48) == 0x08; // using_ac()
            self.low_delay = (parse_code & 0x88) == 0x88; // is_low_delay()
            self.core_syntax = (parse_code & 0x88) == 0x08; // is_core_syntax()
            self.ld_picture = (parse_code & 0xF8) == 0xC8; // is_ld_picture()
            self.hq_picture = (parse_code & 0xF8) == 0xE8; // is_hq_picture()
            self.dc_prediction = (parse_code & 0x28) == 0x08; // using_dc_prediction()
            self.all_frames[pic].reference = if (parse_code & 0x0C) == 0x0C { 1 } else { 0 };

            // VC-2 Low Delay has a different parse code than the Dirac Low Delay
            if self.version_minor == 2 && parse_code == 0x88 {
                self.ld_picture = true;
            }

            if self.low_delay && !(self.ld_picture || self.hq_picture) {
                return Err(AVERROR_INVALIDDATA);
            }

            self.get_buffer_with_edge(pic)?;
            self.all_frames[pic].pts = self.pending_pts;
            self.current_picture = Some(pic);
            self.plane[0].stride = self.all_frames[pic].linesize[0];
            self.plane[1].stride = self.all_frames[pic].linesize[1];
            self.plane[2].stride = self.all_frames[pic].linesize[2];

            let max_stride = [
                self.plane[0].stride.unsigned_abs() as i32,
                self.plane[1].stride.unsigned_abs() as i32,
                self.plane[2].stride.unsigned_abs() as i32,
            ]
            .into_iter()
            .max()
            .unwrap_or(0);
            self.alloc_buffers(max_stride)?;

            // [DIRAC_STD] 11.1 Picture parse. picture_parse()
            self.decode_picture_header(&mut gb, data)?;
            // [DIRAC_STD] 13.0 Transform data syntax. transform_data()
            self.decode_frame_internal(&mut gb, data)?;
        }
        Ok(())
    }

    /// `sscanf(buf+14, "Schroedinger %d.%d.%d", ver, ver+1, ver+2) == 3`
    /// plus the old-schroedinger delta-quant quirk.
    fn parse_aux_version(&mut self, s: &[u8]) {
        const PREFIX: &[u8] = b"Schroedinger ";
        if !s.starts_with(PREFIX) {
            return;
        }
        let mut i = PREFIX.len();
        let mut nums = [0i32; 3];
        for (k, num) in nums.iter_mut().enumerate() {
            while i < s.len() && (s[i] == b' ' || s[i] == b'\t' || s[i] == b'\n' || s[i] == b'\r') {
                i += 1;
            }
            let mut sign = 1i32;
            if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
                if s[i] == b'-' {
                    sign = -1;
                }
                i += 1;
            }
            let mut any = false;
            let mut v = 0i32;
            while i < s.len() && s[i].is_ascii_digit() {
                v = v.wrapping_mul(10).wrapping_add(i32::from(s[i] - b'0'));
                i += 1;
                any = true;
            }
            if !any {
                return;
            }
            *num = sign.wrapping_mul(v);
            if k < 2 {
                if i < s.len() && s[i] == b'.' {
                    i += 1;
                } else {
                    return;
                }
            }
        }
        if nums[0] == 1 && nums[1] == 0 && nums[2] <= 7 {
            self.old_delta_quant = 1;
        }
    }

    /// Release frames that are neither referenced nor delayed
    /// (`dirac_decode_frame`'s opening loop).
    fn release_unused_frames(&mut self) {
        for i in 0..MAX_FRAMES {
            if self.all_frames[i].has_data && self.all_frames[i].reference == 0 {
                self.all_frames[i].unref();
            }
        }
    }

    /// `av_frame_ref(picture, frame->avframe)` for a decoded internal frame:
    /// copy the visible planes into a fresh `AVFrame`.
    fn output_frame(&self, idx: usize) -> AVFrame {
        let f = &self.all_frames[idx];
        let mut out = AVFrame::new();
        out.format = f.format;
        out.width = f.width;
        out.height = f.height;
        out.pts = f.pts;

        let (csx, csy) = if f.format >= 0 {
            chroma_sub_sample(f.format).unwrap_or((0, 0))
        } else {
            (0, 0)
        };

        // Bytes per sample: 1 for the 8-bit planar formats, 2 for the
        // 10/12-bit variants.
        let bps: usize = match f.format {
            AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUV444P => 1,
            _ => 2,
        };
        let bytes_of_pix = |pix: usize| pix * bps;
        for plane in 0..3 {
            let (sx, sy) = if plane > 0 { (csx, csy) } else { (0, 0) };
            let pw = (f.width >> sx).max(0) as usize;
            let ph = (f.height >> sy).max(0) as usize;
            let row = bytes_of_pix(pw);
            let ls = f.linesize[plane] as isize;
            let base = f.base[plane];
            let mut data = Vec::with_capacity(row.saturating_mul(ph));
            for yy in 0..ph {
                for xx in 0..row {
                    data.push(rd(
                        &f.planes[plane],
                        base + yy as isize * ls + xx as isize,
                    ) as u8);
                }
            }
            out.buf[plane] = Some(AVBuffer::from_bytes(&data));
            out.data_offset[plane] = 0;
            out.linesize[plane] = row as i32;
        }
        out
    }

    /// `get_delayed_pic(s, picture, got_frame)`: pop the delayed frame with
    /// the lowest picture number.
    fn get_delayed_pic(&mut self) -> Option<AVFrame> {
        let mut out = self.delay_frames[0]?;
        let mut out_idx = 0;
        let mut i = 1;
        while i < self.delay_frames.len() {
            match self.delay_frames[i] {
                Some(f) => {
                    if self.all_frames[f].picture_number < self.all_frames[out].picture_number {
                        out = f;
                        out_idx = i;
                    }
                }
                None => break,
            }
            i += 1;
        }

        let mut i = out_idx;
        while i < self.delay_frames.len() && self.delay_frames[i].is_some() {
            self.delay_frames[i] = if i + 1 < self.delay_frames.len() {
                self.delay_frames[i + 1]
            } else {
                None
            };
            i += 1;
        }

        self.all_frames[out].reference ^= DELAYED_PIC_REF;
        Some(self.output_frame(out))
    }

    /// `dirac_decode_frame(avctx, picture, got_frame, pkt)`: split a packet
    /// into data units and queue the output frame.
    fn decode_frame_data(&mut self, buf: &[u8]) -> Result<(), i32> {
        // release unused frames
        self.release_unused_frames();

        self.current_picture = None;

        // end of stream, so flush delayed pics (handled by send_packet)
        if buf.is_empty() {
            return Ok(());
        }

        let buf_size = buf.len();
        let mut buf_idx = 0usize;
        loop {
            // [DIRAC_STD] Here starts the code from parse_info() defined in
            // 9.6. PARSE_INFO_PREFIX = "BBCD".
            while buf_idx + DATA_UNIT_HEADER_SIZE < buf_size {
                if buf.get(buf_idx) == Some(&b'B')
                    && buf.get(buf_idx + 1) == Some(&b'B')
                    && buf.get(buf_idx + 2) == Some(&b'C')
                    && buf.get(buf_idx + 3) == Some(&b'D')
                {
                    break;
                }
                buf_idx += 1;
            }
            // BBCD found or end of data
            if buf_idx + DATA_UNIT_HEADER_SIZE >= buf_size {
                break;
            }

            let data_unit_size = u32::from_be_bytes([
                buf[buf_idx + 5],
                buf[buf_idx + 6],
                buf[buf_idx + 7],
                buf[buf_idx + 8],
            ]) as usize;
            if data_unit_size > buf_size - buf_idx || data_unit_size == 0 {
                buf_idx += 4;
                continue;
            }
            self.decode_data_unit(&buf[buf_idx..buf_idx + data_unit_size])?;
            buf_idx += data_unit_size;
        }

        let cur = match self.current_picture {
            Some(c) => c,
            None => return Ok(()),
        };

        if i64::from(self.all_frames[cur].picture_number) > self.frame_number {
            let mut delayed_frame = Self::remove_frame(
                &mut self.delay_frames,
                &self.all_frames,
                self.frame_number as u32,
            );

            self.all_frames[cur].reference |= DELAYED_PIC_REF;
            if Self::add_frame(&mut self.delay_frames, MAX_DELAY, cur).is_err() {
                // Too many delayed frames, so we display the frame with the
                // lowest pts.
                let mut min_num = self.delay_frames[0]
                    .map(|f| self.all_frames[f].picture_number)
                    .unwrap_or(0);
                for i in 1..self.delay_frames.len() {
                    match self.delay_frames[i] {
                        Some(f) => {
                            if self.all_frames[f].picture_number < min_num {
                                min_num = self.all_frames[f].picture_number;
                            }
                        }
                        None => break,
                    }
                }
                delayed_frame =
                    Self::remove_frame(&mut self.delay_frames, &self.all_frames, min_num);
                let _ = Self::add_frame(&mut self.delay_frames, MAX_DELAY, cur);
            }

            if let Some(d) = delayed_frame {
                self.all_frames[d].reference ^= DELAYED_PIC_REF;
                let out = self.output_frame(d);
                self.frame_number = i64::from(self.all_frames[d].picture_number) + 1;
                self.queue.push_back(out);
            }
        } else if i64::from(self.all_frames[cur].picture_number) == self.frame_number {
            // The right frame at the right time :-)
            let out = self.output_frame(cur);
            self.frame_number = i64::from(self.all_frames[cur].picture_number) + 1;
            self.queue.push_back(out);
        }

        Ok(())
    }
}

// ============================================================================
// Packet interface (avcodec Decoder trait)
// ============================================================================

impl Decoder for DiracDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.frame_number = -1;
        self.queue.clear();
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                // end of stream, so flush delayed pics
                self.release_unused_frames();
                while let Some(f) = self.get_delayed_pic() {
                    self.queue.push_back(f);
                }
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                self.pending_pts = pkt.pts;
                self.decode_frame_data(pkt.data())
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
        self.free_sequence_buffers();
        self.seen_sequence_header = false;
        self.frame_number = -1;
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DIRAC
    }

    fn name(&self) -> &'static str {
        "dirac"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal MSB-first bit writer used to build sequence headers.
    struct BitWriter {
        bits: Vec<u8>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn put_bit(&mut self, bit: u32) {
            self.bits.push(bit as u8);
        }

        fn put_bits(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                self.put_bit((value >> i) & 1);
            }
        }

        /// Interleaved exp-Golomb, the inverse of the decoder:
        /// binary digits of value+1, each preceded by a continuation 0,
        /// closed by a terminating 1 (MSB first).
        fn put_interleaved_ue(&mut self, value: u32) {
            let code = value + 1;
            let bits = 32 - code.leading_zeros();
            for i in (0..bits - 1).rev() {
                self.put_bit(0);
                self.put_bit((code >> i) & 1);
            }
            self.put_bit(1);
        }

        fn bytes(&self) -> Vec<u8> {
            let mut out = vec![0u8; self.bits.len().div_ceil(8)];
            for (i, &b) in self.bits.iter().enumerate() {
                out[i >> 3] |= b << (7 - (i & 7));
            }
            out
        }
    }

    /// A complete sequence header with custom dimensions 640x480, 4:2:0,
    /// progressive, 24000/1001 fps, 1:1 sar, 10-bit range, custom colour.
    fn sequence_header_bits() -> BitWriter {
        let mut w = BitWriter::new();
        w.put_interleaved_ue(2); // version major
        w.put_interleaved_ue(0); // version minor
        w.put_interleaved_ue(0); // profile
        w.put_interleaved_ue(0); // level
        w.put_interleaved_ue(0); // base video format 0 = 640x480
        w.put_bits(1, 1); // custom dimensions
        w.put_interleaved_ue(640);
        w.put_interleaved_ue(480);
        w.put_bits(1, 1); // custom chroma
        w.put_interleaved_ue(2); // 4:2:0
        w.put_bits(1, 1); // custom scan
        w.put_interleaved_ue(0); // progressive
        w.put_bits(1, 1); // custom frame rate
        w.put_interleaved_ue(1); // index 1 -> 24000/1001
        w.put_bits(1, 1); // custom aspect
        w.put_interleaved_ue(1); // preset 1 = 1/1
        w.put_bits(0, 1); // no custom clean area
        w.put_bits(1, 1); // custom signal range
        w.put_interleaved_ue(3); // preset index 3 -> 10-bit MPEG
        w.put_bits(1, 1); // custom colour spec
        w.put_interleaved_ue(0); // index 0: custom fields follow
        w.put_bits(0, 1); // no custom primaries
        w.put_bits(0, 1); // no custom matrix
        w.put_bits(0, 1); // no custom transfer
        w.put_interleaved_ue(0); // picture coding mode: frames
        w
    }

    #[test]
    fn sequence_header_parses_custom_fields() {
        let h = parse_sequence_header(&sequence_header_bits().bytes()).unwrap();
        assert_eq!(h.version_major, 2);
        assert_eq!(h.width, 640);
        assert_eq!(h.height, 480);
        assert_eq!(h.chroma_format, 2);
        assert_eq!(h.interlaced, 0);
        assert_eq!(h.framerate, AVRational { num: 24000, den: 1001 });
        assert_eq!(h.sample_aspect_ratio, AVRational { num: 1, den: 1 });
        assert_eq!(h.pix_fmt, AV_PIX_FMT_YUV420P10LE);
        assert_eq!(h.color_range, color::RANGE_MPEG);
        assert_eq!(h.bit_depth, 10);
        assert_eq!(h.profile, 0);
    }

    #[test]
    fn sequence_header_rejects_bad_video_format() {
        let mut w = BitWriter::new();
        w.put_interleaved_ue(2);
        w.put_interleaved_ue(0);
        w.put_interleaved_ue(0);
        w.put_interleaved_ue(0);
        w.put_interleaved_ue(21); // > 20
        assert_eq!(parse_sequence_header(&w.bytes()), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn sequence_header_rejects_field_coding() {
        let mut m = BitWriter::new();
        m.put_interleaved_ue(2);
        m.put_interleaved_ue(0);
        m.put_interleaved_ue(0);
        m.put_interleaved_ue(0);
        m.put_interleaved_ue(0);
        for _ in 0..8 {
            m.put_bits(0, 1); // no custom source parameters
        }
        m.put_interleaved_ue(1); // picture coding mode 1 -> fields
        assert_eq!(parse_sequence_header(&m.bytes()), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn chroma_subsampling_matches_formats() {
        assert_eq!(chroma_sub_sample(AV_PIX_FMT_YUV420P), Some((1, 1)));
        assert_eq!(chroma_sub_sample(AV_PIX_FMT_YUV422P), Some((1, 0)));
        assert_eq!(chroma_sub_sample(AV_PIX_FMT_YUV444P), Some((0, 0)));
        assert_eq!(chroma_sub_sample(AV_PIX_FMT_YUV420P10LE), Some((1, 1)));
        assert_eq!(chroma_sub_sample(AV_PIX_FMT_YUV444P10LE), Some((0, 0)));
    }

    // --- inverse DWT golden values, generated by the C reference ---------

    fn fnv1a(data: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in data {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    fn run_dwt<S: DwtSample>(
        w: i32,
        h: i32,
        stride: i32,
        depth: i32,
        kind: DwtKind,
        buf: &mut [u8],
        tmp: &mut [u8],
    ) {
        let mut d = DwtCtx::default();
        d.init::<S>(0, w, h, stride, depth, kind);
        let mut y = 0;
        while y <= h + 16 {
            d.slice2::<S>(buf, tmp, y);
            y += 16;
        }
    }

    fn lcg_fill(buf: &mut [u8], seed: u32, elemsz: usize) {
        let mut s = seed;
        for v in buf.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((s >> 16) & 0xff) as u8;
        }
        if elemsz == 2 {
            for i in 0..buf.len() / 2 {
                let v = ld_i16(buf, (i * 2) as isize);
                st_i16(buf, (i * 2) as isize, v % 512);
            }
        } else {
            for i in 0..buf.len() / 4 {
                let v = ld_i32(buf, (i * 4) as isize);
                st_i32(buf, (i * 4) as isize, v % 4096);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dwt_golden(
        type_id: i32,
        depth: i32,
        w: i32,
        h: i32,
        bitdepth: i32,
        seed: u32,
        want_hash: u64,
        want_first: [u8; 8],
    ) {
        let pshift = i32::from(bitdepth > 8);
        let stride = ((w + 7) & !7) << (1 + pshift);
        let elemsz = (2 << pshift) as usize;
        let rows = h + 64;
        let mut buf = vec![0u8; stride as usize * rows as usize];
        let mut tmp = vec![0u8; (w as usize + 16) * elemsz];
        lcg_fill(&mut buf, seed, elemsz);
        let kind = match type_id {
            2 => DwtKind::Dd97,
            3 => DwtKind::Legall53,
            4 => DwtKind::Dd137,
            5 => DwtKind::Haar0,
            6 => DwtKind::Haar1,
            7 => DwtKind::Fidelity,
            _ => DwtKind::Daub97,
        };
        if pshift != 0 {
            run_dwt::<i32>(w, h, stride, depth, kind, &mut buf, &mut tmp);
        } else {
            run_dwt::<i16>(w, h, stride, depth, kind, &mut buf, &mut tmp);
        }
        assert_eq!(&buf[..8], &want_first, "case {type_id}/{depth}/{w}x{h}/{bitdepth}/{seed} prefix");
        assert_eq!(fnv1a(&buf), want_hash, "case {type_id}/{depth}/{w}x{h}/{bitdepth}/{seed} hash");
    }

    #[test]
    fn dwt_matches_c_reference() {
        dwt_golden(2, 3, 64, 32, 8, 1, 0xb0a1_cd39_f4d3_fab1, [0x38, 0x00, 0x8c, 0xff, 0xca, 0xff, 0x6d, 0xff]);
        dwt_golden(2, 4, 64, 32, 10, 9, 0xc3b3_eba7_b2b2_77c1, [0x81, 0xfc, 0xff, 0xff, 0x30, 0xfe, 0xff, 0xff]);
        dwt_golden(8, 3, 64, 32, 8, 8, 0xe9d9_e4c8_41e0_1fdc, [0xc6, 0xfe, 0xc5, 0xff, 0x68, 0x00, 0xbb, 0xff]);
    }

    #[test]
    fn garbage_never_panics() {
        let mut s = 0x9e37_79b9u32;
        let mut lcg = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        for len in [0usize, 1, 12, 13, 40, 300] {
            let mut p = vec![0u8; len];
            for v in p.iter_mut() {
                *v = (lcg() >> 16) as u8;
            }
            if len >= 13 {
                p[0..4].copy_from_slice(b"BBCD");
                p[4] = 0x08;
                let size = (len - 4) as u32;
                p[5..9].copy_from_slice(&size.to_be_bytes());
            }
            let mut d = DiracDecoder::new();
            let par = AVCodecParameters::new(
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_DIRAC,
            );
            let _ = d.open(&par);
            let _ = d.send_packet(Some(&AVPacket::new(&p)));
            let _ = d.receive_frame();
            let _ = d.send_packet(None);
            let _ = d.receive_frame();
        }
    }
}
