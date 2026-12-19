//! H.263 decoder — port of FFmpeg release/9.1 `libavcodec/h263dec.c`,
//! `libavcodec/ituh263dec.c`, `libavcodec/h263.c`, `libavcodec/h263dsp.c`,
//! `libavcodec/mpegvideo_unquantize.c` (H.263 dequantization),
//! `libavcodec/rl.c` (RL-VLC tables), `libavcodec/vlc.c` (`VLC_INIT_*` +
//! `GET_VLC`), `libavcodec/mpegvideo_dec.c` (`ff_mpv_reconstruct_mb`) and
//! `libavcodec/mpegvideo_motion.c` + `libavcodec/hpeldsp.c` +
//! `libavcodec/videodsp_template.c` (half-pel motion compensation with
//! FFmpeg's emulated-edge semantics).
//!
//! Differences from upstream that are deliberate and documented:
//! - `error_resilience.c` is not ported. When a slice fails mid-frame the
//!   frame is still output with the macroblocks decoded so far (FFmpeg's
//!   default concealment would fill the rest with MC/copies; clean
//!   streams are decoded bit-exactly).
//! - OBMC (`h263p -obmc`) is not applied (flag parsed, ignored).
//! - Only `AV_CODEC_ID_H263` / `AV_CODEC_ID_H263P` streams are handled
//!   (`AV_CODEC_ID_FLV1` uses its own `flvdec.c` header parser upstream).
//! - `AV_CODEC_FLAG_GRAY` / `AV_EF_*` err_recognition options are not
//!   exposed by the common `Decoder` trait; defaults (all colour planes,
//!   no explode) match FFmpeg's default invocation.
//!
//! The bit reader is an explicit port of `GetBitContext` compiled with
//! `UNCHECKED_BITSTREAM_READER 1` (the mode h263dec.c / ituh263dec.c
//! use): the index is never clamped, the packet buffer is zero-padded
//! and `get_bits_left()` can go negative.

use crate::h263_tables::*;
use crate::idct::{idct_add, idct_put};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H263;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

// (VLC / DSP helpers ported from FFmpeg release/9.1 are included below;
//  see the section headers for the upstream file each block mirrors.)

#[path = "h263_impl.rs"]
mod imp;

pub use imp::H263Decoder;
