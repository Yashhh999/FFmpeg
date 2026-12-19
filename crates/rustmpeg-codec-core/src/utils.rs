//! `libavcodec/utils.c` - literal port of the pure-CPU utility functions.
//!
//! Ported here: `av_fast_padded_malloc[z]`, `av_codec_is_encoder/decoder`,
//! `ff_set_sar`, `ff_side_data_update_matrix_encoding`,
//! `avcodec_align_dimensions[2]`, `av_get_profile_name`, `av_get_pcm_codec`,
//! `get_audio_frame_duration` (+ `av_get_audio_frame_duration[2]`),
//! `av_xiphlacing`, `ff_match_2uint16`, `avpriv_find_start_code`,
//! `av_cpb_properties_alloc`, `ff_alloc_timecode_sei`,
//! `ff_alloc_timecode_metadata_av1` and `ff_guess_coded_bitrate`.
//!
//! # Already ported elsewhere (not duplicated here)
//!
//! `ff_set_dimensions`, `av_get_exact_bits_per_sample` and
//! `av_get_bits_per_sample` live in `avcodec.rs`; `avcodec_get_name` and
//! `avcodec_profile_name` live in `codec_desc.rs`.
//!
//! # Documented skips
//!
//! * `ff_thread_*` no-thread fallbacks (`utils.c` bottom) are threading glue
//!   and are skipped; `ff_thread_can_start_frame` etc. are already modeled by
//!   the single-threaded local codec framework.
//! * `avcodec_get_hw_config` and the hardware branch of
//!   `avcodec_default_get_buffer2` (get_buffer.c) are hardware paths.
//! * `avcodec_fill_audio_frame` is not ported: it hands out raw pointers into
//!   an external buffer, which the safe `AVFrame` model (owned `AVBuffer`
//!   planes) cannot represent without copying - a copy would silently change
//!   the C aliasing contract.
//!
//! # Documented limits
//!
//! * `av_log()` calls are omitted (the local log facility needs an
//!   `OptObject` context); return values are unchanged.
//! * `av_get_profile_name` takes the `AVProfile` table directly, because the
//!   local `AVCodec` descriptor has no `profiles` pointer.
//! * C `int` overflow inside `get_audio_frame_duration` is undefined
//!   behavior; the port evaluates those expressions in `i64` and truncates to
//!   `i32` at the return, so all non-overflowing inputs are identical.
//! * `STRIDE_ALIGN` is the oracle x86-64 AVX-512 build value 64
//!   (`decode::STRIDE_ALIGN`), so alignment results are build-configuration
//!   dependent exactly like C.

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_util::{
    av_pix_fmt_desc_get, AVRational, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT,
    AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8P,
};

use crate::avcodec::{
    av_get_exact_bits_per_sample, av_image_check_sar, AVCodec, AVCodecContext, AVCodecKind,
};
#[allow(clippy::wildcard_imports)]
use crate::codec_id::*;
use crate::codec_par::AVCodecParameters;
use crate::decode::STRIDE_ALIGN;
use crate::profiles::{AVProfile, AV_PROFILE_UNKNOWN};

// ===========================================================================
// Memory helpers
// ===========================================================================

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `av_fast_padded_malloc()`: grow `p` to at least `min_size` plus the input
/// padding and zero the padding. `size` is the allocated size in bytes.
pub fn av_fast_padded_malloc(p: &mut Option<Vec<u8>>, size: &mut u32, min_size: usize) {
    if min_size > usize::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
        *p = None;
        *size = 0;
        return;
    }
    rustmpeg_util::av_fast_mallocz(p, size, min_size + AV_INPUT_BUFFER_PADDING_SIZE);
    if let Some(buf) = p {
        let end = min_size + AV_INPUT_BUFFER_PADDING_SIZE;
        buf[min_size..end].fill(0);
    }
}

/// `av_fast_padded_mallocz()`: like [`av_fast_padded_malloc`] but zeroes the
/// whole requested region (`av_fast_malloc` + `memset`).
pub fn av_fast_padded_mallocz(p: &mut Option<Vec<u8>>, size: &mut u32, min_size: usize) {
    if min_size > usize::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
        *p = None;
        *size = 0;
        return;
    }
    rustmpeg_util::av_fast_malloc(p, size, min_size + AV_INPUT_BUFFER_PADDING_SIZE);
    if let Some(buf) = p {
        let end = min_size + AV_INPUT_BUFFER_PADDING_SIZE;
        buf[..end].fill(0);
    }
}

// ===========================================================================
// Codec predicates
// ===========================================================================

/// `av_codec_is_encoder()`: 1 for an encoder, 0 otherwise (NULL codec = 0).
#[must_use]
pub fn av_codec_is_encoder(codec: Option<&AVCodec>) -> i32 {
    i32::from(codec.is_some_and(|c| c.kind == AVCodecKind::Encoder))
}

/// `av_codec_is_decoder()`: 1 for a decoder, 0 otherwise (NULL codec = 0).
#[must_use]
pub fn av_codec_is_decoder(codec: Option<&AVCodec>) -> i32 {
    i32::from(codec.is_some_and(|c| c.kind == AVCodecKind::Decoder))
}

// ===========================================================================
// ff_set_sar
// ===========================================================================

/// `ff_set_sar()`: validate and store a sample aspect ratio.
///
/// On an invalid SAR the C code resets it to 0/1 and returns the error.
pub fn ff_set_sar(ctx: &mut AVCodecContext, sar: AVRational) -> i32 {
    let ret = av_image_check_sar(ctx.width() as u32, ctx.height() as u32, sar);

    if ret < 0 {
        ctx.set_sample_aspect_ratio(AVRational::new(0, 1));
        ret
    } else {
        ctx.set_sample_aspect_ratio(sar);
        0
    }
}

// ===========================================================================
// ff_side_data_update_matrix_encoding
// ===========================================================================

/// `AVMatrixEncoding` (libavutil/frame.h).
pub mod matrix_encoding {
    pub const NONE: i32 = 0;
    pub const DOLBY: i32 = 1;
    pub const DPLII: i32 = 2;
    pub const DPLIIX: i32 = 3;
    pub const DPLIIZ: i32 = 4;
    pub const DOLBYEX: i32 = 5;
    pub const DOLBYHEADPHONE: i32 = 6;
    pub const NB: i32 = 7;
}

/// `ff_side_data_update_matrix_encoding()`: create or update the frame's
/// `AV_FRAME_DATA_MATRIXENCODING` side data (a single `enum`, 4 bytes).
///
/// Returns `AVERROR(ENOMEM)` when the side data cannot be allocated and
/// `AVERROR_BUG` when existing side data is smaller than the enum (C would
/// write out of bounds).
pub fn ff_side_data_update_matrix_encoding(frame: &mut rustmpeg_util::AVFrame, matrix_encoding: i32) -> i32 {
    use rustmpeg_util::frame::frame_side_data;

    let mut idx = frame
        .side_data
        .iter()
        .position(|sd| sd.type_ == frame_side_data::MATRIXENCODING);
    if idx.is_none() {
        if rustmpeg_util::av_frame_new_side_data(
            frame,
            frame_side_data::MATRIXENCODING,
            std::mem::size_of::<i32>(),
        )
        .is_some()
        {
            idx = Some(frame.side_data.len() - 1);
        }
    }
    let Some(idx) = idx else {
        return -12; // AVERROR(ENOMEM)
    };

    let Some(data) = frame.side_data[idx].buf.as_mut_slice().get_mut(..4) else {
        return rustmpeg_util::error::AVERROR_BUG;
    };
    data.copy_from_slice(&matrix_encoding.to_ne_bytes());

    0
}

// ===========================================================================
// avcodec_align_dimensions2 / avcodec_align_dimensions
// ===========================================================================

/// `AVPixelFormat` values referenced by `avcodec_align_dimensions2()`
/// (libavutil/pixfmt.h; values cross-checked against
/// `rustmpeg-util`'s descriptor table). Only formats the upstream switch
/// names are listed.
pub mod pix {
    pub const AV_PIX_FMT_YUV420P: i32 = 0;
    pub const AV_PIX_FMT_YUYV422: i32 = 1;
    pub const AV_PIX_FMT_RGB24: i32 = 2;
    pub const AV_PIX_FMT_BGR24: i32 = 3;
    pub const AV_PIX_FMT_YUV422P: i32 = 4;
    pub const AV_PIX_FMT_YUV444P: i32 = 5;
    pub const AV_PIX_FMT_YUV410P: i32 = 6;
    pub const AV_PIX_FMT_YUV411P: i32 = 7;
    pub const AV_PIX_FMT_GRAY8: i32 = 8;
    pub const AV_PIX_FMT_PAL8: i32 = 11;
    pub const AV_PIX_FMT_YUVJ420P: i32 = 12;
    pub const AV_PIX_FMT_YUVJ422P: i32 = 13;
    pub const AV_PIX_FMT_YUVJ444P: i32 = 14;
    pub const AV_PIX_FMT_UYVY422: i32 = 15;
    pub const AV_PIX_FMT_UYYVYY411: i32 = 16;
    pub const AV_PIX_FMT_BGR8: i32 = 17;
    pub const AV_PIX_FMT_RGB8: i32 = 20;
    pub const AV_PIX_FMT_GRAY16BE: i32 = 29;
    pub const AV_PIX_FMT_GRAY16LE: i32 = 30;
    pub const AV_PIX_FMT_YUV440P: i32 = 31;
    pub const AV_PIX_FMT_YUVJ440P: i32 = 32;
    pub const AV_PIX_FMT_YUVA420P: i32 = 33;
    pub const AV_PIX_FMT_YUV420P16LE: i32 = 45;
    pub const AV_PIX_FMT_YUV420P16BE: i32 = 46;
    pub const AV_PIX_FMT_YUV422P16LE: i32 = 47;
    pub const AV_PIX_FMT_YUV422P16BE: i32 = 48;
    pub const AV_PIX_FMT_YUV444P16LE: i32 = 49;
    pub const AV_PIX_FMT_YUV444P16BE: i32 = 50;
    pub const AV_PIX_FMT_YUV420P9BE: i32 = 59;
    pub const AV_PIX_FMT_YUV420P9LE: i32 = 60;
    pub const AV_PIX_FMT_YUV420P10BE: i32 = 61;
    pub const AV_PIX_FMT_YUV420P10LE: i32 = 62;
    pub const AV_PIX_FMT_YUV422P10BE: i32 = 63;
    pub const AV_PIX_FMT_YUV422P10LE: i32 = 64;
    pub const AV_PIX_FMT_YUV444P9BE: i32 = 65;
    pub const AV_PIX_FMT_YUV444P9LE: i32 = 66;
    pub const AV_PIX_FMT_YUV444P10BE: i32 = 67;
    pub const AV_PIX_FMT_YUV444P10LE: i32 = 68;
    pub const AV_PIX_FMT_YUV422P9BE: i32 = 69;
    pub const AV_PIX_FMT_YUV422P9LE: i32 = 70;
    pub const AV_PIX_FMT_GBRP: i32 = 71;
    pub const AV_PIX_FMT_GBRP9BE: i32 = 72;
    pub const AV_PIX_FMT_GBRP9LE: i32 = 73;
    pub const AV_PIX_FMT_GBRP10BE: i32 = 74;
    pub const AV_PIX_FMT_GBRP10LE: i32 = 75;
    pub const AV_PIX_FMT_GBRP16BE: i32 = 76;
    pub const AV_PIX_FMT_GBRP16LE: i32 = 77;
    pub const AV_PIX_FMT_YUVA422P: i32 = 78;
    pub const AV_PIX_FMT_YUVA444P: i32 = 79;
    pub const AV_PIX_FMT_YUVA420P9BE: i32 = 80;
    pub const AV_PIX_FMT_YUVA420P9LE: i32 = 81;
    pub const AV_PIX_FMT_YUVA422P9BE: i32 = 82;
    pub const AV_PIX_FMT_YUVA422P9LE: i32 = 83;
    pub const AV_PIX_FMT_YUVA444P9BE: i32 = 84;
    pub const AV_PIX_FMT_YUVA444P9LE: i32 = 85;
    pub const AV_PIX_FMT_YUVA420P10BE: i32 = 86;
    pub const AV_PIX_FMT_YUVA420P10LE: i32 = 87;
    pub const AV_PIX_FMT_YUVA422P10BE: i32 = 88;
    pub const AV_PIX_FMT_YUVA422P10LE: i32 = 89;
    pub const AV_PIX_FMT_YUVA444P10BE: i32 = 90;
    pub const AV_PIX_FMT_YUVA444P10LE: i32 = 91;
    pub const AV_PIX_FMT_YUVA420P16BE: i32 = 92;
    pub const AV_PIX_FMT_YUVA420P16LE: i32 = 93;
    pub const AV_PIX_FMT_YUVA422P16BE: i32 = 94;
    pub const AV_PIX_FMT_YUVA422P16LE: i32 = 95;
    pub const AV_PIX_FMT_YUVA444P16BE: i32 = 96;
    pub const AV_PIX_FMT_YUVA444P16LE: i32 = 97;
    pub const AV_PIX_FMT_GBRAP: i32 = 111;
    pub const AV_PIX_FMT_GBRAP16BE: i32 = 112;
    pub const AV_PIX_FMT_GBRAP16LE: i32 = 113;
    pub const AV_PIX_FMT_GBRAP12BE: i32 = 160;
    pub const AV_PIX_FMT_GBRAP12LE: i32 = 161;
    pub const AV_PIX_FMT_YUV420P12BE: i32 = 122;
    pub const AV_PIX_FMT_YUV420P12LE: i32 = 123;
    pub const AV_PIX_FMT_YUV420P14BE: i32 = 124;
    pub const AV_PIX_FMT_YUV420P14LE: i32 = 125;
    pub const AV_PIX_FMT_YUV422P12BE: i32 = 126;
    pub const AV_PIX_FMT_YUV422P12LE: i32 = 127;
    pub const AV_PIX_FMT_YUV422P14BE: i32 = 128;
    pub const AV_PIX_FMT_YUV422P14LE: i32 = 129;
    pub const AV_PIX_FMT_YUV444P12BE: i32 = 130;
    pub const AV_PIX_FMT_YUV444P12LE: i32 = 131;
    pub const AV_PIX_FMT_YUV444P14BE: i32 = 132;
    pub const AV_PIX_FMT_YUV444P14LE: i32 = 133;
    pub const AV_PIX_FMT_GBRP12BE: i32 = 134;
    pub const AV_PIX_FMT_GBRP12LE: i32 = 135;
    pub const AV_PIX_FMT_GBRP14BE: i32 = 136;
    pub const AV_PIX_FMT_GBRP14LE: i32 = 137;
    pub const AV_PIX_FMT_YUVJ411P: i32 = 138;
    pub const AV_PIX_FMT_BAYER_BGGR8: i32 = 139;
    pub const AV_PIX_FMT_BAYER_RGGB8: i32 = 140;
    pub const AV_PIX_FMT_BAYER_GBRG8: i32 = 141;
    pub const AV_PIX_FMT_BAYER_GRBG8: i32 = 142;
    pub const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
    pub const AV_PIX_FMT_BAYER_BGGR16BE: i32 = 144;
    pub const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
    pub const AV_PIX_FMT_BAYER_RGGB16BE: i32 = 146;
    pub const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
    pub const AV_PIX_FMT_BAYER_GBRG16BE: i32 = 148;
    pub const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;
    pub const AV_PIX_FMT_BAYER_GRBG16BE: i32 = 150;
    pub const AV_PIX_FMT_YUV440P10LE: i32 = 151;
    pub const AV_PIX_FMT_YUV440P10BE: i32 = 152;
    pub const AV_PIX_FMT_YUV440P12LE: i32 = 153;
    pub const AV_PIX_FMT_YUV440P12BE: i32 = 154;
    pub const AV_PIX_FMT_YUVA422P12BE: i32 = 184;
    pub const AV_PIX_FMT_YUVA422P12LE: i32 = 185;
    pub const AV_PIX_FMT_YUVA444P12BE: i32 = 186;
    pub const AV_PIX_FMT_YUVA444P12LE: i32 = 187;
    /// `AV_PIX_FMT_RGB555` is the native-endian alias: LE host -> RGB555LE.
    pub const AV_PIX_FMT_RGB555: i32 = 39;
    pub const AV_PIX_FMT_BGR0: i32 = 121;
    pub const AV_PIX_FMT_YVYU422: i32 = 108;
}

/// `FFALIGN()` for non-negative values.
#[inline]
fn ffalign_i32(x: i32, a: i32) -> i32 {
    if a <= 0 { x } else { x.wrapping_add(a - 1) / a * a }
}

/// `avcodec_align_dimensions2()`: align a codec's frame dimensions for the
/// pixel format and codec-specific read overhang.
pub fn avcodec_align_dimensions2(
    s: &AVCodecContext,
    width: &mut i32,
    height: &mut i32,
    linesize_align: &mut [i32; 8],
) {
    use pix::*;

    let mut w_align = 1;
    let mut h_align = 1;
    if let Some(desc) = av_pix_fmt_desc_get(s.pix_fmt()) {
        w_align = 1 << desc.log2_chroma_w;
        h_align = 1 << desc.log2_chroma_h;
    }

    match s.pix_fmt() {
        AV_PIX_FMT_YUV420P
        | AV_PIX_FMT_YUYV422
        | AV_PIX_FMT_YVYU422
        | AV_PIX_FMT_UYVY422
        | AV_PIX_FMT_YUV422P
        | AV_PIX_FMT_YUV440P
        | AV_PIX_FMT_YUV444P
        | AV_PIX_FMT_GBRP
        | AV_PIX_FMT_GBRAP
        | AV_PIX_FMT_GRAY8
        | AV_PIX_FMT_GRAY16BE
        | AV_PIX_FMT_GRAY16LE
        | AV_PIX_FMT_YUVJ420P
        | AV_PIX_FMT_YUVJ422P
        | AV_PIX_FMT_YUVJ440P
        | AV_PIX_FMT_YUVJ444P
        | AV_PIX_FMT_YUVA420P
        | AV_PIX_FMT_YUVA422P
        | AV_PIX_FMT_YUVA444P
        | AV_PIX_FMT_YUV420P9LE
        | AV_PIX_FMT_YUV420P9BE
        | AV_PIX_FMT_YUV420P10LE
        | AV_PIX_FMT_YUV420P10BE
        | AV_PIX_FMT_YUV420P12LE
        | AV_PIX_FMT_YUV420P12BE
        | AV_PIX_FMT_YUV420P14LE
        | AV_PIX_FMT_YUV420P14BE
        | AV_PIX_FMT_YUV420P16LE
        | AV_PIX_FMT_YUV420P16BE
        | AV_PIX_FMT_YUVA420P9LE
        | AV_PIX_FMT_YUVA420P9BE
        | AV_PIX_FMT_YUVA420P10LE
        | AV_PIX_FMT_YUVA420P10BE
        | AV_PIX_FMT_YUVA420P16LE
        | AV_PIX_FMT_YUVA420P16BE
        | AV_PIX_FMT_YUV422P9LE
        | AV_PIX_FMT_YUV422P9BE
        | AV_PIX_FMT_YUV422P10LE
        | AV_PIX_FMT_YUV422P10BE
        | AV_PIX_FMT_YUV422P12LE
        | AV_PIX_FMT_YUV422P12BE
        | AV_PIX_FMT_YUV422P14LE
        | AV_PIX_FMT_YUV422P14BE
        | AV_PIX_FMT_YUV422P16LE
        | AV_PIX_FMT_YUV422P16BE
        | AV_PIX_FMT_YUVA422P9LE
        | AV_PIX_FMT_YUVA422P9BE
        | AV_PIX_FMT_YUVA422P10LE
        | AV_PIX_FMT_YUVA422P10BE
        | AV_PIX_FMT_YUVA422P12LE
        | AV_PIX_FMT_YUVA422P12BE
        | AV_PIX_FMT_YUVA422P16LE
        | AV_PIX_FMT_YUVA422P16BE
        | AV_PIX_FMT_YUV440P10LE
        | AV_PIX_FMT_YUV440P10BE
        | AV_PIX_FMT_YUV440P12LE
        | AV_PIX_FMT_YUV440P12BE
        | AV_PIX_FMT_YUV444P9LE
        | AV_PIX_FMT_YUV444P9BE
        | AV_PIX_FMT_YUV444P10LE
        | AV_PIX_FMT_YUV444P10BE
        | AV_PIX_FMT_YUV444P12LE
        | AV_PIX_FMT_YUV444P12BE
        | AV_PIX_FMT_YUV444P14LE
        | AV_PIX_FMT_YUV444P14BE
        | AV_PIX_FMT_YUV444P16LE
        | AV_PIX_FMT_YUV444P16BE
        | AV_PIX_FMT_YUVA444P9LE
        | AV_PIX_FMT_YUVA444P9BE
        | AV_PIX_FMT_YUVA444P10LE
        | AV_PIX_FMT_YUVA444P10BE
        | AV_PIX_FMT_YUVA444P12LE
        | AV_PIX_FMT_YUVA444P12BE
        | AV_PIX_FMT_YUVA444P16LE
        | AV_PIX_FMT_YUVA444P16BE
        | AV_PIX_FMT_GBRP9LE
        | AV_PIX_FMT_GBRP9BE
        | AV_PIX_FMT_GBRP10LE
        | AV_PIX_FMT_GBRP10BE
        | AV_PIX_FMT_GBRP12LE
        | AV_PIX_FMT_GBRP12BE
        | AV_PIX_FMT_GBRP14LE
        | AV_PIX_FMT_GBRP14BE
        | AV_PIX_FMT_GBRP16LE
        | AV_PIX_FMT_GBRP16BE
        | AV_PIX_FMT_GBRAP12LE
        | AV_PIX_FMT_GBRAP12BE
        | AV_PIX_FMT_GBRAP16LE
        | AV_PIX_FMT_GBRAP16BE => {
            w_align = 16; // FIXME assume 16 pixel per macroblock
            h_align = 16 * 2; // interlaced needs 2 macroblocks height
            if s.codec_id == AV_CODEC_ID_BINKVIDEO {
                w_align = 16 * 2;
            }
        }
        AV_PIX_FMT_YUV411P | AV_PIX_FMT_YUVJ411P | AV_PIX_FMT_UYYVYY411 => {
            w_align = 32;
            h_align = 16 * 2;
        }
        AV_PIX_FMT_YUV410P => {
            if s.codec_id == AV_CODEC_ID_SVQ1 {
                w_align = 64;
                h_align = 64;
            } else if s.codec_id == AV_CODEC_ID_SNOW {
                w_align = 16;
                h_align = 16;
            }
        }
        AV_PIX_FMT_RGB555 => {
            if s.codec_id == AV_CODEC_ID_RPZA {
                w_align = 4;
                h_align = 4;
            }
            if s.codec_id == AV_CODEC_ID_INTERPLAY_VIDEO {
                w_align = 8;
                h_align = 8;
            }
        }
        AV_PIX_FMT_PAL8 | AV_PIX_FMT_BGR8 | AV_PIX_FMT_RGB8 => {
            if s.codec_id == AV_CODEC_ID_SMC || s.codec_id == AV_CODEC_ID_CINEPAK {
                w_align = 4;
                h_align = 4;
            }
            if s.codec_id == AV_CODEC_ID_JV
                || s.codec_id == AV_CODEC_ID_ARGO
                || s.codec_id == AV_CODEC_ID_INTERPLAY_VIDEO
            {
                w_align = 8;
                h_align = 8;
            }
            if s.codec_id == AV_CODEC_ID_MJPEG
                || s.codec_id == AV_CODEC_ID_MJPEGB
                || s.codec_id == AV_CODEC_ID_LJPEG
                || s.codec_id == AV_CODEC_ID_SMVJPEG
                || s.codec_id == AV_CODEC_ID_AMV
                || s.codec_id == AV_CODEC_ID_SP5X
                || s.codec_id == AV_CODEC_ID_JPEGLS
            {
                w_align = 8;
                h_align = 2 * 8;
            }
        }
        AV_PIX_FMT_BGR24 => {
            if s.codec_id == AV_CODEC_ID_MSZH || s.codec_id == AV_CODEC_ID_ZLIB {
                w_align = 4;
                h_align = 4;
            }
        }
        AV_PIX_FMT_RGB24 => {
            if s.codec_id == AV_CODEC_ID_CINEPAK {
                w_align = 4;
                h_align = 4;
            }
        }
        AV_PIX_FMT_BGR0 => {
            if s.codec_id == AV_CODEC_ID_ARGO {
                w_align = 8;
                h_align = 8;
            }
        }
        AV_PIX_FMT_BAYER_BGGR8
        | AV_PIX_FMT_BAYER_RGGB8
        | AV_PIX_FMT_BAYER_GBRG8
        | AV_PIX_FMT_BAYER_GRBG8
        | AV_PIX_FMT_BAYER_BGGR16LE
        | AV_PIX_FMT_BAYER_BGGR16BE
        | AV_PIX_FMT_BAYER_RGGB16LE
        | AV_PIX_FMT_BAYER_RGGB16BE
        | AV_PIX_FMT_BAYER_GBRG16LE
        | AV_PIX_FMT_BAYER_GBRG16BE
        | AV_PIX_FMT_BAYER_GRBG16LE
        | AV_PIX_FMT_BAYER_GRBG16BE => {
            w_align = w_align.max(2);
            h_align = h_align.max(2);
        }
        _ => {}
    }

    if s.codec_id == AV_CODEC_ID_IFF_ILBM {
        w_align = w_align.max(16);
    }

    *width = ffalign_i32(*width, w_align);
    *height = ffalign_i32(*height, h_align);
    if s.codec_id == AV_CODEC_ID_H264
        || s.lowres() != 0
        || s.codec_id == AV_CODEC_ID_VC1
        || s.codec_id == AV_CODEC_ID_WMV3
        || s.codec_id == AV_CODEC_ID_VP5
        || s.codec_id == AV_CODEC_ID_VP6
        || s.codec_id == AV_CODEC_ID_VP6F
        || s.codec_id == AV_CODEC_ID_VP6A
    {
        // some of the optimized chroma MC reads one line too much
        // which is also done in mpeg decoders with lowres > 0
        *height += 2;

        // H.264 uses edge emulation for out of frame motion vectors, for this
        // it requires a temporary area large enough to hold a 21x21 block,
        // increasing width ensure that the temporary area is large enough,
        // the next rounded up width is 32
        *width = (*width).max(32);
    }
    if s.codec_id == AV_CODEC_ID_SVQ3 {
        *width = (*width).max(32);
    }

    for i in 0..4 {
        linesize_align[i] = STRIDE_ALIGN;
    }
}

/// `avcodec_align_dimensions()`: align width to the largest required
/// linesize alignment (chroma shifts applied).
pub fn avcodec_align_dimensions(s: &AVCodecContext, width: &mut i32, height: &mut i32) {
    let Some(desc) = av_pix_fmt_desc_get(s.pix_fmt()) else {
        // C dereferences NULL here; the safe port does nothing.
        return;
    };
    let chroma_shift = desc.log2_chroma_w;
    let mut linesize_align = [0i32; 8];

    avcodec_align_dimensions2(s, width, height, &mut linesize_align);
    let mut align = linesize_align[0].max(linesize_align[3]);
    linesize_align[1] <<= chroma_shift;
    linesize_align[2] <<= chroma_shift;
    align = align.max(linesize_align[1]).max(linesize_align[2]);
    *width = ffalign_i32(*width, align);
}

// ===========================================================================
// Profile / PCM helpers
// ===========================================================================

/// `av_get_profile_name()`: the profile's name, or `None`.
///
/// The local `AVCodec` has no `profiles` pointer, so the table is passed
/// directly. The C loop stops at the `AV_PROFILE_UNKNOWN` sentinel, so a
/// profile of `AV_PROFILE_UNKNOWN` is never returned.
#[must_use]
pub fn av_get_profile_name(profiles: &[AVProfile], profile: i32) -> Option<&'static str> {
    if profile == AV_PROFILE_UNKNOWN {
        return None;
    }
    for p in profiles {
        if p.profile == AV_PROFILE_UNKNOWN {
            break;
        }
        if p.profile == profile {
            return p.name;
        }
    }
    None
}

/// `av_get_pcm_codec()`: the PCM codec matching a sample format and
/// endianness (`be` outside 0..=1 means native).
#[must_use]
pub fn av_get_pcm_codec(fmt: i32, be: i32) -> i32 {
    // C: static const enum AVCodecID map[][2] indexed by AVSampleFormat.
    let be = if (0..=1).contains(&be) {
        be
    } else if cfg!(target_endian = "big") {
        1
    } else {
        0
    };
    let row = |le: i32, be_id: i32| if be != 0 { be_id } else { le };
    match fmt {
        AV_SAMPLE_FMT_U8 | AV_SAMPLE_FMT_U8P => row(AV_CODEC_ID_PCM_U8, AV_CODEC_ID_PCM_U8),
        AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P => {
            row(AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S16BE)
        }
        AV_SAMPLE_FMT_S32 | AV_SAMPLE_FMT_S32P => {
            row(AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_S32BE)
        }
        AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_FLTP => {
            row(AV_CODEC_ID_PCM_F32LE, AV_CODEC_ID_PCM_F32BE)
        }
        AV_SAMPLE_FMT_DBL | AV_SAMPLE_FMT_DBLP => {
            row(AV_CODEC_ID_PCM_F64LE, AV_CODEC_ID_PCM_F64BE)
        }
        AV_SAMPLE_FMT_S64P => row(AV_CODEC_ID_PCM_S64LE, AV_CODEC_ID_PCM_S64BE),
        _ => AV_CODEC_ID_NONE,
    }
}

// ===========================================================================
// Audio frame duration
// ===========================================================================

/// `get_audio_frame_duration()`: samples per frame guessed from the codec
/// parameters. `has_extradata` models the C `extradata != NULL` test.
#[allow(clippy::too_many_arguments)]
fn get_audio_frame_duration(
    id: i32,
    sr: i32,
    ch: i32,
    ba: i32,
    tag: u32,
    bits_per_coded_sample: i32,
    bitrate: i64,
    has_extradata: bool,
    frame_size: i32,
    frame_bytes: i32,
) -> i32 {
    let mut bps = av_get_exact_bits_per_sample(id);
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };

    // codecs with an exact constant bits per sample
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((i64::from(frame_bytes) * 8) / (i64::from(bps) * i64::from(ch))) as i32;
    }
    bps = bits_per_coded_sample;

    // codecs with a fixed packet duration
    match id {
        AV_CODEC_ID_ADPCM_ADX => return 32,
        AV_CODEC_ID_ADPCM_IMA_QT => return 64,
        AV_CODEC_ID_ADPCM_EA_XAS => return 128,
        AV_CODEC_ID_AMR_NB | AV_CODEC_ID_EVRC | AV_CODEC_ID_GSM | AV_CODEC_ID_QCELP
        | AV_CODEC_ID_RA_288 => return 160,
        AV_CODEC_ID_AMR_WB | AV_CODEC_ID_GSM_MS => return 320,
        AV_CODEC_ID_MP1 => return 384,
        AV_CODEC_ID_ATRAC1 => return 512,
        AV_CODEC_ID_ATRAC9 | AV_CODEC_ID_ATRAC3 => {
            if framecount > i32::MAX / 1024 {
                return 0;
            }
            return 1024 * framecount;
        }
        AV_CODEC_ID_ATRAC3P => return 2048,
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MUSEPACK7 => return 1152,
        AV_CODEC_ID_AC3 => return 1536,
        AV_CODEC_ID_FTR => return 1024,
        _ => {}
    }

    if sr > 0 {
        // calc from sample rate
        if id == AV_CODEC_ID_TTA {
            return (256i64 * i64::from(sr) / 245) as i32;
        } else if id == AV_CODEC_ID_DST {
            return (588i64 * i64::from(sr) / 44100) as i32;
        } else if id == AV_CODEC_ID_BINKAUDIO_DCT {
            if sr / 22050 > 22 {
                return 0;
            }
            return 480i32.wrapping_shl((sr / 22050) as u32);
        }

        if id == AV_CODEC_ID_MP3 {
            return if sr <= 24000 { 576 } else { 1152 };
        }
    }

    if ba > 0 {
        // calc from block_align
        if id == AV_CODEC_ID_SIPR {
            match ba {
                20 => return 160,
                19 => return 144,
                29 => return 288,
                37 => return 480,
                _ => {}
            }
        } else if id == AV_CODEC_ID_ILBC {
            match ba {
                38 => return 160,
                50 => return 240,
                _ => {}
            }
        }
    }

    if frame_bytes > 0 {
        // calc from frame_bytes only
        let mut d = i64::MIN;
        match id {
            AV_CODEC_ID_TRUESPEECH => d = 240i64 * i64::from(frame_bytes / 32),
            AV_CODEC_ID_NELLYMOSER => d = 256i64 * i64::from(frame_bytes / 64),
            AV_CODEC_ID_RA_144 => d = 160i64 * i64::from(frame_bytes / 20),
            AV_CODEC_ID_APTX => d = 4i64 * i64::from(frame_bytes / 4),
            AV_CODEC_ID_APTX_HD => d = 4i64 * i64::from(frame_bytes / 6),
            _ => {}
        }
        if d > i64::MIN {
            return if (d as i32) as i64 == d && d > 0 { d as i32 } else { 0 };
        }

        if bps > 0 {
            // calc from frame_bytes and bits_per_coded_sample
            if id == AV_CODEC_ID_ADPCM_G726 || id == AV_CODEC_ID_ADPCM_G726LE {
                return (i64::from(frame_bytes) * 8 / i64::from(bps)) as i32;
            }
        }

        if ch > 0 && ch < i32::MAX / 16 {
            // calc from frame_bytes and channels
            let fb = i64::from(frame_bytes);
            let ch64 = i64::from(ch);
            match id {
                AV_CODEC_ID_FASTAUDIO => return (fb / (40 * ch64) * 256) as i32,
                AV_CODEC_ID_ADPCM_IMA_MOFLEX => {
                    return ((fb - 4 * ch64) / (128 * ch64) * 256) as i32;
                }
                AV_CODEC_ID_ADPCM_AFC => return (fb / (9 * ch64) * 16) as i32,
                AV_CODEC_ID_ADPCM_N64 => {
                    let fb = fb / (9 * ch64);
                    if fb > i64::from(i32::MAX / 16) {
                        return 0;
                    }
                    return (fb * 16) as i32;
                }
                AV_CODEC_ID_ADPCM_PSX | AV_CODEC_ID_ADPCM_DTK => {
                    let fb = fb / (16 * ch64);
                    if fb > i64::from(i32::MAX / 28) {
                        return 0;
                    }
                    return (fb * 28) as i32;
                }
                AV_CODEC_ID_ADPCM_PSXC => {
                    let fb = (fb - 1) / ch64;
                    if fb > i64::from(i32::MAX / 2) {
                        return 0;
                    }
                    return (fb * 2) as i32;
                }
                AV_CODEC_ID_ADPCM_4XM
                | AV_CODEC_ID_ADPCM_IMA_ACORN
                | AV_CODEC_ID_ADPCM_IMA_DAT4
                | AV_CODEC_ID_ADPCM_IMA_ISS
                | AV_CODEC_ID_ADPCM_IMA_PDA => return ((fb - 4 * ch64) * 2 / ch64) as i32,
                AV_CODEC_ID_ADPCM_IMA_SMJPEG => return ((fb - 4) * 2 / ch64) as i32,
                AV_CODEC_ID_ADPCM_IMA_AMV => return ((fb - 8) * 2) as i32,
                AV_CODEC_ID_ADPCM_THP | AV_CODEC_ID_ADPCM_THP_LE => {
                    if has_extradata {
                        return (fb * 14 / (8 * ch64)) as i32;
                    }
                }
                AV_CODEC_ID_ADPCM_XA => return ((fb / 128) * 224 / ch64) as i32,
                AV_CODEC_ID_INTERPLAY_DPCM => return ((fb - 6 - ch64) / ch64) as i32,
                AV_CODEC_ID_ROQ_DPCM => return ((fb - 8) / ch64) as i32,
                AV_CODEC_ID_XAN_DPCM => return ((fb - 2 * ch64) / ch64) as i32,
                AV_CODEC_ID_MACE3 => return (3 * fb / ch64) as i32,
                AV_CODEC_ID_MACE6 => return (6 * fb / ch64) as i32,
                AV_CODEC_ID_PCM_LXF => return (2 * (fb / (5 * ch64))) as i32,
                AV_CODEC_ID_IAC | AV_CODEC_ID_IMC => return (4 * fb / ch64) as i32,
                _ => {}
            }

            if tag != 0 {
                // calc from frame_bytes, channels, and codec_tag
                if id == AV_CODEC_ID_SOL_DPCM {
                    if tag == 3 {
                        return (fb / ch64) as i32;
                    } else {
                        return (fb * 2 / ch64) as i32;
                    }
                }
            }

            if ba > 0 {
                // calc from frame_bytes, channels, and block_align
                let blocks = i64::from(frame_bytes / ba);
                let mut tmp: i64 = 0;
                match id {
                    AV_CODEC_ID_ADPCM_IMA_XBOX => {
                        if bps != 4 {
                            return 0;
                        }
                        tmp = blocks
                            * ((i64::from(ba) - 4 * ch64) / (i64::from(bps) * ch64) * 8);
                    }
                    AV_CODEC_ID_ADPCM_IMA_WAV => {
                        if bps < 2 || bps > 5 {
                            return 0;
                        }
                        tmp = blocks
                            * (1 + (i64::from(ba) - 4 * ch64) / (i64::from(bps) * ch64) * 8);
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK3 => {
                        tmp = blocks * (((i64::from(ba) - 16) * 2 / 3 * 4) / ch64);
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK4 => {
                        tmp = blocks * (1 + (i64::from(ba) - 4 * ch64) * 2 / ch64);
                    }
                    AV_CODEC_ID_ADPCM_IMA_RAD => {
                        tmp = blocks * ((i64::from(ba) - 4 * ch64) * 2 / ch64);
                    }
                    AV_CODEC_ID_ADPCM_MS => {
                        tmp = blocks * (2 + (i64::from(ba) - 7 * ch64) * 2 / ch64);
                    }
                    AV_CODEC_ID_ADPCM_MTAF => {
                        tmp = blocks * (i64::from(ba) - 16) * 2 / ch64;
                    }
                    AV_CODEC_ID_ADPCM_XMD => {
                        tmp = blocks * 32;
                    }
                    AV_CODEC_ID_ADPCM_IMA_CITRIX => {
                        if bps != 2
                            || ch > 2
                            || ba < 4 * ch
                            || (ch == 2 && ba % 8 != 0)
                        {
                            return 0;
                        }
                        tmp = blocks * (1 + (i64::from(ba / ch) - 4) * 4);
                    }
                    _ => {}
                }
                if tmp != 0 {
                    if tmp != i64::from(tmp as i32) {
                        return 0;
                    }
                    return tmp as i32;
                }
            }

            if bps > 0 {
                // calc from frame_bytes, channels, and bits_per_coded_sample
                match id {
                    AV_CODEC_ID_PCM_DVD => {
                        if bps < 4 || frame_bytes < 3 {
                            return 0;
                        }
                        return (2 * ((fb - 3) / (i64::from(bps) * 2 / 8 * ch64))) as i32;
                    }
                    AV_CODEC_ID_PCM_BLURAY => {
                        if bps < 4 || frame_bytes < 4 {
                            return 0;
                        }
                        return ((fb - 4) / (i64::from(ffalign_i32(ch, 2)) * i64::from(bps) / 8))
                            as i32;
                    }
                    AV_CODEC_ID_S302M => {
                        return (2 * (fb / i64::from((bps + 4) / 4)) / ch64) as i32;
                    }
                    _ => {}
                }
            }
        }
    }

    // Fall back on using frame_size
    if frame_size > 1 && frame_bytes != 0 {
        return frame_size;
    }

    // For WMA we currently have no other means to calculate duration thus we
    // do it here by assuming CBR, which is true for all known cases.
    if bitrate > 0 && frame_bytes > 0 && sr > 0 && ba > 1 {
        if id == AV_CODEC_ID_WMAV1 || id == AV_CODEC_ID_WMAV2 {
            return ((i64::from(frame_bytes) * 8 * i64::from(sr)) / bitrate) as i32;
        }
    }

    0
}

/// `av_get_audio_frame_duration()`.
#[must_use]
pub fn av_get_audio_frame_duration(avctx: &AVCodecContext, frame_bytes: i32) -> i32 {
    let channels = avctx.ch_layout().nb_channels;
    let duration = get_audio_frame_duration(
        avctx.codec_id,
        avctx.sample_rate(),
        channels,
        avctx.block_align(),
        avctx.codec_tag(),
        avctx.bits_per_coded_sample(),
        avctx.bit_rate(),
        !avctx.extradata().is_empty(),
        avctx.frame_size(),
        frame_bytes,
    );
    duration.max(0)
}

/// `av_get_audio_frame_duration2()`.
#[must_use]
pub fn av_get_audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let channels = par.ch_layout.nb_channels;
    let duration = get_audio_frame_duration(
        par.codec_id,
        par.sample_rate,
        channels,
        par.block_align,
        par.codec_tag,
        par.bits_per_coded_sample,
        par.bit_rate,
        !par.extradata.is_empty(),
        par.frame_size,
        frame_bytes,
    );
    duration.max(0)
}

// ===========================================================================
// Small helpers
// ===========================================================================

/// `av_xiphlacing()`: write a big-endian-ish 255-chunked length into `s`.
/// Returns the number of bytes written.
pub fn av_xiphlacing(s: &mut [u8], v: u32) -> u32 {
    let mut n = 0;
    let mut v = v;
    while v >= 0xff {
        s[n as usize] = 0xff;
        v -= 0xff;
        n += 1;
    }
    s[n as usize] = v as u8;
    n + 1
}

/// `ff_match_2uint16()`: first index of `(a, b)` in `tab`, or `size`.
#[must_use]
pub fn ff_match_2uint16(tab: &[[u16; 2]], size: usize, a: i32, b: i32) -> i32 {
    let mut i = 0;
    while i < size && !(i32::from(tab[i][0]) == a && i32::from(tab[i][1]) == b) {
        i += 1;
    }
    i as i32
}

/// `avpriv_find_start_code()`: scan for the next `00 00 01` start code.
///
/// `state` carries the last 4 bytes across calls exactly like C. Returns the
/// index one past the start code (the C pointer offset into `buf`), or
/// `buf.len()` when the buffer is exhausted.
pub fn avpriv_find_start_code(buf: &[u8], state: &mut u32) -> usize {
    let end = buf.len();
    let mut p = 0usize;

    if p >= end {
        return end;
    }

    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        *state = tmp.wrapping_add(u32::from(buf[p]));
        p += 1;
        if tmp == 0x100 || p == end {
            return p;
        }
    }

    while p < end {
        if buf[p - 1] > 1 {
            p += 3;
        } else if buf[p - 2] != 0 {
            p += 2;
        } else if buf[p - 3] | buf[p - 1].wrapping_sub(1) != 0 {
            p += 1;
        } else {
            p += 1;
            break;
        }
    }

    p = p.min(end) - 4;
    *state = u32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);

    p + 4
}

// ===========================================================================
// CPB properties
// ===========================================================================

/// `AVCPBProperties` (libavcodec/defs.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVCPBProperties {
    /// Maximum bitrate of the stream, in bits per second.
    pub max_bitrate: i64,
    /// Minimum bitrate of the stream, in bits per second.
    pub min_bitrate: i64,
    /// Average bitrate of the stream, in bits per second.
    pub avg_bitrate: i64,
    /// The size of the buffer to which the ratecontrol is applied, in bits.
    pub buffer_size: i64,
    /// Delay between packet reception and decode, in 27MHz periods
    /// (`UINT64_MAX` when unknown).
    pub vbv_delay: u64,
}

impl Default for AVCPBProperties {
    fn default() -> Self {
        Self {
            max_bitrate: 0,
            min_bitrate: 0,
            avg_bitrate: 0,
            buffer_size: 0,
            vbv_delay: u64::MAX,
        }
    }
}

/// `av_cpb_properties_alloc()`: zeroed properties with `vbv_delay` set to
/// `UINT64_MAX`. `size`, when given, receives `sizeof(AVCPBProperties)`.
///
/// The C `NULL` on allocation failure cannot happen with a Rust value
/// return; the caller always gets a struct.
#[must_use]
pub fn av_cpb_properties_alloc(size: Option<&mut usize>) -> AVCPBProperties {
    let props = AVCPBProperties::default();
    if let Some(size) = size {
        *size = std::mem::size_of::<AVCPBProperties>();
    }
    props
}

// ===========================================================================
// Timecode SEI helpers
// ===========================================================================

/// `put_timecode_fields()`.
fn put_timecode_fields(pb: &mut PutBitContext, rate: AVRational, tc: u32) {
    let (drop, hours, minutes, seconds, frames) =
        rustmpeg_util::ff_timecode_set_smpte(rate, tc, false, false);

    pb.put_bits(5, 0); // counting_type
    pb.put_bits(1, 1); // full_timestamp_flag
    pb.put_bits(1, 0); // discontinuity_flag
    pb.put_bits(1, u64::from(drop)); // cnt_dropped_flag
    pb.put_bits(9, u64::from(frames));
    pb.put_bits(6, u64::from(seconds));
    pb.put_bits(6, u64::from(minutes));
    pb.put_bits(5, u64::from(hours));
}

/// Read `tc[j]` (native `uint32_t`) from the side data payload.
fn timecode_word(tc: &[u8], j: usize) -> u32 {
    let off = j * 4;
    u32::from_ne_bytes([tc[off], tc[off + 1], tc[off + 2], tc[off + 3]])
}

/// `ff_alloc_timecode_sei()`: build the H.264/H.265 timecode SEI payload
/// (16 bytes after `prefix_len` zero bytes), or `None` when the frame has no
/// `AV_FRAME_DATA_S12M_TIMECODE` side data.
///
/// The C `AVERROR(ENOMEM)` and `sei_size` out-parameter are not representable:
/// the returned vector length is the size.
#[must_use]
pub fn ff_alloc_timecode_sei(
    frame: Option<&rustmpeg_util::AVFrame>,
    rate: AVRational,
    prefix_len: usize,
) -> Option<Vec<u8>> {
    use rustmpeg_util::frame::frame_side_data;

    let sd = frame
        .and_then(|f| rustmpeg_util::av_frame_get_side_data(f, frame_side_data::S12M_TIMECODE))?;
    let tc = sd.data();
    if tc.len() < 16 {
        // C reads tc[0..m] unconditionally; malformed side data is UB there.
        return None;
    }
    let m = timecode_word(tc, 0) & 3;

    let mut pb = PutBitContext::with_capacity(16);
    pb.put_bits(2, u64::from(m)); // num_clock_ts

    for j in 1..=m {
        pb.put_bits(1, 1); // clock_timestamp_flag
        pb.put_bits(1, 1); // units_field_based_flag
        put_timecode_fields(&mut pb, rate, timecode_word(tc, j as usize));
        pb.put_bits(5, 0); // time_offset_length
    }
    pb.flush_put_bits();

    let mut out = vec![0u8; prefix_len + 16];
    let payload = pb.output();
    out[prefix_len..prefix_len + payload.len()].copy_from_slice(payload);
    Some(out)
}

/// `ff_alloc_timecode_metadata_av1()`: 5-byte AV1 timecode metadata, or
/// `None` when there is no timecode side data / no clock timestamp.
#[must_use]
pub fn ff_alloc_timecode_metadata_av1(
    frame: Option<&rustmpeg_util::AVFrame>,
    rate: AVRational,
) -> Option<Vec<u8>> {
    use rustmpeg_util::frame::frame_side_data;

    let sd = frame
        .and_then(|f| rustmpeg_util::av_frame_get_side_data(f, frame_side_data::S12M_TIMECODE))?;
    let tc = sd.data();
    if tc.len() < 8 {
        return None;
    }
    if timecode_word(tc, 0) & 3 == 0 {
        return None;
    }

    let mut pb = PutBitContext::with_capacity(5);
    put_timecode_fields(&mut pb, rate, timecode_word(tc, 1));
    pb.put_bits(5, 1); // time_offset_length
    pb.put_bits(1, 0); // time_offset_value
    pb.flush_put_bits();
    Some(pb.output().to_vec())
}

// ===========================================================================
// ff_guess_coded_bitrate
// ===========================================================================

/// `av_get_bits_per_pixel()` (libavutil/pixdesc.c): bits per pixel of a
/// descriptor, chroma subsampling accounted for.
#[must_use]
pub fn av_get_bits_per_pixel(desc: &rustmpeg_util::PixDesc) -> i32 {
    let mut bits = 0i32;
    let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
    for (c, comp) in desc.comp.iter().enumerate().take(desc.nb_components.max(0) as usize) {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += comp.depth << s;
    }
    bits >> log2_pixels
}

/// `ff_guess_coded_bitrate()`: bitrate from the frame size and framerate
/// (or bits per coded sample when set). Returns 0 when no rate is known.
#[must_use]
pub fn ff_guess_coded_bitrate(avctx: &AVCodecContext) -> i64 {
    let mut framerate = avctx.framerate();
    let mut bits_per_coded_sample = avctx.bits_per_coded_sample();

    if !(framerate.num != 0 && framerate.den != 0) {
        framerate = avctx.time_base().inv_q();
    }
    if !(framerate.num != 0 && framerate.den != 0) {
        return 0;
    }

    if bits_per_coded_sample == 0 {
        if let Some(desc) = av_pix_fmt_desc_get(avctx.pix_fmt()) {
            bits_per_coded_sample = av_get_bits_per_pixel(desc);
        }
    }
    i64::from(bits_per_coded_sample) * i64::from(avctx.width()) * i64::from(avctx.height())
        * i64::from(framerate.num)
        / i64::from(framerate.den)
}
