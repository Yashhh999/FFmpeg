//! MobiClip Video decoder - literal port of `libavcodec/mobiclip.c`
//! (FFmpeg release/9.1).
//!
//! # Upstream scope notes
//!
//! - **Extradata / version**: `mobiclip.c` in release/9.1 reads no
//!   extradata and has no version field - the MOFLEX demuxer supplies
//!   width/height through `AVCodecContext`, and `extradata` is ignored.
//!   This port likewise ignores `AVCodecParameters::extradata`.
//! - **Palette**: MobiClip always outputs `AV_PIX_FMT_YUV420P`; there is
//!   no palette path in release/9.1.
//! - **Block types**: 4x4 and 8x8 DCT blocks (coefficient flag tables
//!   `block4x4_coefficients_tab` / `block8x8_coefficients_tab` and their
//!   P-frame variants), intra prediction modes 0..8, and P-frame motion
//!   compensation with recursive rectangular partitions.
//!
//! # Documented limits / never-panic deviations
//!
//! C integer arithmetic that wraps is ported with `wrapping_*`, and every
//! buffer access is bounds-checked, so malformed input returns an error
//! instead of panicking. Deliberate safe deviations from C, all
//! unreachable for valid streams:
//!
//! - A negative `get_ue_golomb` result used as the P-frame 8x8
//!   coefficient-table index is rejected with `AVERROR_INVALIDDATA`
//!   (C indexes the table out of bounds, which is undefined behaviour).
//! - Recursive motion-partition descent is capped at
//!   [`MAX_MOTION_DEPTH`] levels (`AVERROR_INVALIDDATA`); C recurses
//!   until the stack is exhausted on adversarial input.
//! - Planes are tightly packed (`linesize = width`, `width / 2` for
//!   chroma); the pixel arithmetic is stride-independent, and the
//!   upstream bounds checks keep every source read inside its plane, so
//!   the zero-fill fallback for out-of-range reads only triggers on
//!   invalid geometry.
//!
//! `get_vlc2` is ported with its literal `GET_VLC` macro semantics: with
//! `max_depth == 1` a partial table entry performs a *negative* bit skip
//! (`SKIP_COUNTER` clamps in unsigned arithmetic), which this port
//! reproduces exactly (see [`skip_bits_literal`]).

#![allow(clippy::too_many_arguments)]

use rustmpeg_bitstream::golomb::{get_ue_golomb, get_ue_golomb_31};
use rustmpeg_bitstream::golomb_tables::{FF_GOLOMB_VLC_LEN, FF_SE_GOLOMB_VLC_CODE};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MOBICLIP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MOBI_RL_VLC_BITS: i32 = 12;
const MOBI_MV_VLC_BITS: i32 = 6;

/// Recursion cap for [`MobiclipDecoder::predict_motion`] (see module docs).
/// Valid streams terminate within ~8 levels (each level halves one
/// dimension from 16); the cap only bounds adversarial input.
const MAX_MOTION_DEPTH: i32 = 16;

const MV_LEN: [u8; 16] = [10, 8, 8, 7, 8, 8, 8, 7, 8, 8, 8, 7, 7, 7, 7, 6];
const ZIGZAG4X4_TAB: [u8; 16] = [0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15];
const QUANT4X4_TAB: [[i32; 16]; 6] = [
    [10, 13, 13, 10, 16, 10, 13, 13, 13, 13, 16, 10, 16, 13, 13, 16],
    [11, 14, 14, 11, 18, 11, 14, 14, 14, 14, 18, 11, 18, 14, 14, 18],
    [13, 16, 16, 13, 20, 13, 16, 16, 16, 16, 20, 13, 20, 16, 16, 20],
    [14, 18, 18, 14, 23, 14, 18, 18, 18, 18, 23, 14, 23, 18, 18, 23],
    [16, 20, 20, 16, 25, 16, 20, 20, 20, 20, 25, 16, 25, 20, 20, 25],
    [18, 23, 23, 18, 29, 18, 23, 23, 23, 23, 29, 18, 29, 23, 23, 29],
];
const QUANT8X8_TAB: [[i32; 64]; 6] = [
    [20, 19, 19, 25, 18, 25, 19, 24, 24, 19, 20, 18, 32, 18, 20, 19, 19, 24, 24, 19, 19, 25, 18, 25, 18, 25, 18, 25, 19, 24, 24, 19, 19, 24, 24, 19, 18, 32, 18, 20, 18, 32, 18, 24, 24, 19, 19, 24, 24, 18, 25, 18, 25, 18, 19, 24, 24, 19, 18, 32, 18, 24, 24, 18],
    [22, 21, 21, 28, 19, 28, 21, 26, 26, 21, 22, 19, 35, 19, 22, 21, 21, 26, 26, 21, 21, 28, 19, 28, 19, 28, 19, 28, 21, 26, 26, 21, 21, 26, 26, 21, 19, 35, 19, 22, 19, 35, 19, 26, 26, 21, 21, 26, 26, 19, 28, 19, 28, 19, 21, 26, 26, 21, 19, 35, 19, 26, 26, 19],
    [26, 24, 24, 33, 23, 33, 24, 31, 31, 24, 26, 23, 42, 23, 26, 24, 24, 31, 31, 24, 24, 33, 23, 33, 23, 33, 23, 33, 24, 31, 31, 24, 24, 31, 31, 24, 23, 42, 23, 26, 23, 42, 23, 31, 31, 24, 24, 31, 31, 23, 33, 23, 33, 23, 24, 31, 31, 24, 23, 42, 23, 31, 31, 23],
    [28, 26, 26, 35, 25, 35, 26, 33, 33, 26, 28, 25, 45, 25, 28, 26, 26, 33, 33, 26, 26, 35, 25, 35, 25, 35, 25, 35, 26, 33, 33, 26, 26, 33, 33, 26, 25, 45, 25, 28, 25, 45, 25, 33, 33, 26, 26, 33, 33, 25, 35, 25, 35, 25, 26, 33, 33, 26, 25, 45, 25, 33, 33, 25],
    [32, 30, 30, 40, 28, 40, 30, 38, 38, 30, 32, 28, 51, 28, 32, 30, 30, 38, 38, 30, 30, 40, 28, 40, 28, 40, 28, 40, 30, 38, 38, 30, 30, 38, 38, 30, 28, 51, 28, 32, 28, 51, 28, 38, 38, 30, 30, 38, 38, 28, 40, 28, 40, 28, 30, 38, 38, 30, 28, 51, 28, 38, 38, 28],
    [36, 34, 34, 46, 32, 46, 34, 43, 43, 34, 36, 32, 58, 32, 36, 34, 34, 43, 43, 34, 34, 46, 32, 46, 32, 46, 32, 46, 34, 43, 43, 34, 34, 43, 43, 34, 32, 58, 32, 36, 32, 58, 32, 43, 43, 34, 34, 43, 43, 32, 46, 32, 46, 32, 34, 43, 43, 34, 32, 58, 32, 43, 43, 32],
];
const BLOCK4X4_COEFFICIENTS_TAB: [u8; 16] = [15, 0, 2, 1, 4, 8, 12, 3, 11, 13, 14, 7, 10, 5, 9, 6];
const PFRAME_BLOCK4X4_COEFFICIENTS_TAB: [u8; 16] = [0, 4, 1, 8, 2, 12, 3, 5, 10, 15, 7, 13, 14, 11, 9, 6];
const BLOCK8X8_COEFFICIENTS_TAB: [u8; 64] = [0, 31, 63, 15, 8, 4, 2, 1, 11, 14, 27, 13, 3, 7, 12, 23, 29, 10, 30, 5, 16, 47, 55, 59, 19, 61, 62, 9, 28, 6, 21, 26, 51, 17, 18, 20, 24, 32, 60, 53, 25, 22, 58, 48, 49, 50, 39, 52, 43, 45, 57, 56, 35, 54, 46, 33, 37, 34, 36, 44, 42, 40, 41, 38];
const PFRAME_BLOCK8X8_COEFFICIENTS_TAB: [u8; 64] = [0, 15, 4, 1, 8, 2, 12, 3, 5, 10, 13, 7, 14, 11, 31, 9, 6, 16, 63, 30, 23, 29, 27, 28, 19, 24, 26, 18, 17, 20, 21, 32, 47, 22, 25, 55, 61, 62, 59, 60, 51, 53, 33, 36, 34, 40, 35, 44, 48, 39, 45, 37, 58, 43, 46, 42, 49, 52, 56, 50, 41, 38, 57, 54];
const RUN_RESIDUE: [[u8; 256]; 2] = [
    [12, 6, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 27, 11, 7, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 41, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [27, 10, 5, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 15, 10, 8, 4, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 21, 7, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
];
const BITS0: [i8; 104] = [9, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 7, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 4, 2, 3, 4, 4];
const SYMS0: [i32; 104] = [0, 2082, 2051, 11, 10, 2945, 2913, 2881, 2849, 290, 258, 226, 194, 162, 99, 67, 36, 12, 37, 737, 769, 2977, 3009, 3041, 3073, 38, 68, 131, 163, 195, 322, 801, 833, 3105, 3137, 3169, 3201, 3233, 3265, 3297, 3329, 0, 9, 8, 2817, 2785, 2753, 2721, 2689, 2657, 2625, 2593, 2050, 705, 673, 641, 609, 577, 545, 513, 481, 130, 98, 7, 6, 2561, 2529, 2497, 2465, 2433, 2401, 2369, 2337, 449, 417, 66, 35, 5, 2305, 2273, 2241, 2209, 385, 353, 321, 4, 2177, 2145, 2113, 2081, 289, 257, 225, 193, 34, 3, 161, 129, 97, 2049, 1, 33, 65, 2];
const SYMS1: [i32; 104] = [0, 2055, 2054, 22, 21, 2114, 2083, 2053, 417, 163, 258, 131, 100, 68, 39, 20, 19, 23, 24, 40, 290, 2146, 2178, 2529, 2561, 25, 26, 27, 41, 195, 42, 69, 227, 449, 2056, 2210, 2242, 2593, 2625, 2657, 2689, 0, 18, 17, 2497, 2465, 2433, 2401, 2369, 2082, 2052, 385, 353, 226, 194, 162, 99, 67, 38, 37, 16, 130, 15, 14, 13, 2305, 2273, 2241, 2051, 321, 289, 257, 2337, 98, 36, 12, 11, 10, 2177, 2145, 193, 2209, 225, 66, 35, 9, 2050, 161, 2113, 2081, 129, 97, 8, 7, 34, 6, 65, 5, 4, 2049, 1, 2, 33, 3];
const MV_BITS: [[[i8; 10]; 16]; 2] = [
    [
        [2, 3, 3, 5, 5, 4, 4, 5, 5, 2],
        [2, 3, 4, 4, 3, 4, 4, 2, 0, 0],
        [3, 4, 4, 2, 4, 4, 3, 2, 0, 0],
        [1, 3, 4, 5, 5, 3, 3, 0, 0, 0],
        [2, 4, 4, 3, 3, 4, 4, 2, 0, 0],
        [2, 3, 4, 4, 4, 4, 3, 2, 0, 0],
        [2, 3, 4, 4, 4, 4, 3, 2, 0, 0],
        [2, 2, 3, 4, 5, 5, 2, 0, 0, 0],
        [2, 3, 4, 4, 3, 4, 4, 2, 0, 0],
        [2, 4, 4, 3, 4, 4, 3, 2, 0, 0],
        [2, 3, 3, 5, 5, 4, 3, 2, 0, 0],
        [2, 3, 4, 4, 3, 3, 2, 0, 0, 0],
        [1, 4, 4, 3, 3, 4, 4, 0, 0, 0],
        [2, 3, 4, 4, 3, 3, 2, 0, 0, 0],
        [2, 3, 4, 4, 3, 3, 2, 0, 0, 0],
        [3, 3, 2, 2, 3, 3, 0, 0, 0, 0],
    ],
    [
        [3, 4, 5, 5, 3, 5, 6, 6, 4, 1],
        [2, 3, 4, 5, 5, 2, 3, 3, 0, 0],
        [2, 4, 4, 3, 3, 4, 4, 2, 0, 0],
        [1, 4, 4, 3, 4, 4, 3, 0, 0, 0],
        [3, 3, 2, 4, 5, 5, 3, 2, 0, 0],
        [3, 4, 4, 3, 3, 3, 3, 2, 0, 0],
        [1, 3, 3, 4, 4, 4, 5, 5, 0, 0],
        [1, 4, 4, 3, 3, 4, 4, 0, 0, 0],
        [2, 4, 4, 3, 3, 4, 4, 2, 0, 0],
        [1, 3, 3, 4, 4, 4, 5, 5, 0, 0],
        [2, 3, 4, 4, 4, 4, 3, 2, 0, 0],
        [2, 3, 3, 4, 4, 3, 2, 0, 0, 0],
        [1, 4, 4, 3, 3, 4, 4, 0, 0, 0],
        [1, 4, 4, 3, 3, 4, 4, 0, 0, 0],
        [2, 3, 3, 4, 4, 3, 2, 0, 0, 0],
        [2, 3, 3, 3, 3, 2, 0, 0, 0, 0],
    ],
];
const MV_SYMS: [[[i32; 10]; 16]; 2] = [
    [
        [1, 8, 9, 4, 3, 2, 7, 5, 6, 0],
        [0, 9, 5, 4, 2, 3, 8, 1, 0, 0],
        [3, 9, 5, 0, 4, 8, 2, 1, 0, 0],
        [1, 3, 4, 8, 5, 2, 0, 0, 0, 0],
        [0, 5, 4, 8, 2, 3, 9, 1, 0, 0],
        [0, 3, 5, 9, 4, 8, 2, 1, 0, 0],
        [0, 3, 9, 5, 8, 4, 2, 1, 0, 0],
        [0, 2, 3, 4, 8, 5, 1, 0, 0, 0],
        [0, 3, 8, 4, 2, 5, 9, 1, 0, 0],
        [2, 8, 9, 3, 5, 4, 0, 1, 0, 0],
        [0, 4, 3, 8, 9, 5, 2, 1, 0, 0],
        [0, 4, 8, 5, 3, 2, 1, 0, 0, 0],
        [1, 9, 4, 2, 0, 5, 3, 0, 0, 0],
        [2, 4, 9, 5, 3, 0, 1, 0, 0, 0],
        [0, 4, 9, 5, 3, 2, 1, 0, 0, 0],
        [5, 4, 1, 0, 3, 2, 0, 0, 0, 0],
    ],
    [
        [8, 2, 3, 6, 1, 7, 5, 4, 9, 0],
        [9, 2, 3, 5, 4, 1, 8, 0, 0, 0],
        [0, 5, 4, 2, 9, 3, 8, 1, 0, 0],
        [1, 5, 4, 2, 8, 3, 0, 0, 0, 0],
        [2, 9, 8, 3, 5, 4, 0, 1, 0, 0],
        [3, 5, 4, 2, 9, 8, 0, 1, 0, 0],
        [1, 2, 0, 9, 8, 3, 5, 4, 0, 0],
        [1, 8, 5, 2, 0, 4, 3, 0, 0, 0],
        [0, 5, 4, 2, 8, 3, 9, 1, 0, 0],
        [1, 2, 0, 9, 8, 3, 5, 4, 0, 0],
        [0, 3, 9, 8, 5, 4, 2, 1, 0, 0],
        [0, 4, 3, 8, 5, 2, 1, 0, 0, 0],
        [1, 5, 4, 2, 0, 9, 3, 0, 0, 0],
        [1, 9, 5, 2, 0, 4, 3, 0, 0, 0],
        [0, 5, 3, 9, 4, 2, 1, 0, 0, 0],
        [0, 4, 5, 3, 2, 1, 0, 0, 0, 0],
    ],
];
const FF_ZIGZAG_DIRECT: [u8; 64] = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63];

// ---------------------------------------------------------------------------
// Small helpers (libavutil/common.h, mathops, intmath)
// ---------------------------------------------------------------------------

/// `av_clip` (libavutil/common.h).
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_uint8`.
#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    if !(0..=255).contains(&a) {
        if a < 0 { 0 } else { 255 }
    } else {
        a as u8
    }
}

/// `av_log2` (libavutil/intmath.h): floor(log2(v)); 0 for v == 0.
#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() as i32 }
}

/// `mid_pred` (libavutil/common.h) - median of three.
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mut b = b;
    if a > b {
        if c > b {
            if c > a { b = a; } else { b = c; }
        }
    } else if b > c {
        if c > a { b = c; } else { b = a; }
    }
    b
}

/// `FFALIGN(x, 2)`.
#[inline]
fn align2(x: usize) -> usize {
    (x + 1) & !1
}

/// `bswap16_buf` over `(len + 1) >> 1` words: swap each 16-bit pair; an
/// odd trailing byte is paired with a zero (C reads packet padding).
fn bswap16_padded(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; align2(data.len())];
    for i in 0..data.len().div_ceil(2) {
        let lo = data.get(2 * i).copied().unwrap_or(0);
        let hi = data.get(2 * i + 1).copied().unwrap_or(0);
        out[2 * i] = hi;
        out[2 * i + 1] = lo;
    }
    out
}

/// `get_index` from mobiclip.c.
#[inline]
fn get_index(x: i32) -> i32 {
    match x {
        16 => 0,
        8 => 1,
        4 => 2,
        2 => 3,
        _ => 0,
    }
}

/// `adjust` from mobiclip.c.
#[inline]
fn adjust(x: i32, size: i32) -> i32 {
    if size == 16 { (x + 1) >> 1 } else { x }
}

// ---------------------------------------------------------------------------
// Bitstream helpers with upstream-exact edge semantics
// ---------------------------------------------------------------------------

/// `SKIP_BITS`/`SKIP_COUNTER` (get_bits.h) including the negative `num`
/// case of the literal `GET_VLC` macro: `index = FFMIN(size_plus8,
/// index + num)` in *unsigned* arithmetic, so a negative skip can either
/// move backwards or (when it would underflow) jump to `size_plus8`.
fn skip_bits_literal(gb: &mut GetBitContext, n: i32) {
    if n >= 0 {
        gb.skip_bits(n);
        return;
    }
    let index = gb.get_bits_count();
    let size_plus8 = gb.bits_left() + index + 8;
    let target = (index as u32)
        .wrapping_add(n as u32)
        .min(size_plus8 as u32) as i32;
    gb.skip_bits_long(target - index);
}

/// `get_vlc2` with the literal `GET_VLC` macro from get_bits.h, built on
/// the flat `VLCElem` table of [`VlcTable`] (same layout as upstream).
fn get_vlc2_literal(gb: &mut GetBitContext, vlc: &VlcTable, bits: i32, max_depth: i32) -> i32 {
    let table = vlc.table();
    let mut idx = gb.show_bits(bits) as usize;
    let mut code = table.get(idx).map_or(-1, |e| e.sym);
    let mut n = table.get(idx).map_or(0, |e| e.len);
    if max_depth > 1 && n < 0 {
        gb.skip_bits(bits);
        let mut nb = -n;
        idx = gb.show_bits(nb) as usize + code as usize;
        code = table.get(idx).map_or(-1, |e| e.sym);
        n = table.get(idx).map_or(0, |e| e.len);
        if max_depth > 2 && n < 0 {
            gb.skip_bits(nb);
            nb = -n;
            idx = gb.show_bits(nb) as usize + code as usize;
            code = table.get(idx).map_or(-1, |e| e.sym);
            n = table.get(idx).map_or(0, |e| e.len);
        }
    }
    skip_bits_literal(gb, n);
    code
}

/// `get_se_golomb` for the non-cached reader (golomb.h): unlike
/// `get_ue_golomb` it never reports an error - short input simply decodes
/// with zero-filled cache bits. Literal port of the C arithmetic.
fn get_se_golomb_literal(gb: &mut GetBitContext) -> i32 {
    let buf0 = gb.show_bits(32);
    if buf0 >= (1 << 27) {
        let idx = (buf0 >> (32 - 9)) as usize;
        gb.skip_bits(FF_GOLOMB_VLC_LEN[idx] as i32);
        return FF_SE_GOLOMB_VLC_CODE[idx] as i32;
    }
    let log = av_log2(buf0);
    gb.skip_bits(31 - log);
    let mut buf = gb.show_bits(32);
    buf >>= log as u32;
    gb.skip_bits(32 - log);
    let sign = -((buf & 1) as i32);
    (((buf >> 1) as i32) ^ sign).wrapping_sub(sign)
}

// ---------------------------------------------------------------------------
// BlockXY / pixel prediction (mobiclip.c)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct BlockXY {
    w: i32,
    h: i32,
    ax: i32,
    ay: i32,
    x: i32,
    y: i32,
    size: i32,
}

type PickFn = fn(&BlockXY, &[u8], usize) -> u8;

/// `pget`: neighbour lookup with upstream clamping to the plane bounds
/// (out-of-range indices read 0 instead of faulting).
fn pget(b: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut ret = *b;
    if b.x == -1 && b.y >= b.size {
        ret.x = -1;
        ret.y = b.size - 1;
    } else if b.x >= -1 && b.y >= -1 {
        ret.x = b.x;
        ret.y = b.y;
    } else if b.x == -1 && b.y == -2 {
        ret.x = 0;
        ret.y = -1;
    } else if b.x == -2 && b.y == -1 {
        ret.x = -1;
        ret.y = 0;
    }
    let y = av_clip(ret.ay + ret.y, 0, ret.h - 1);
    let x = av_clip(ret.ax + ret.x, 0, ret.w - 1);
    let idx = y as usize * linesize + x as usize;
    plane.get(idx).copied().unwrap_or(0)
}

#[inline]
fn half(a: i32, b: i32) -> u8 {
    (((a + b) + 1) / 2) as u8
}

#[inline]
fn half3(a: i32, b: i32, c: i32) -> u8 {
    ((((a + b + b + c) * 2 / 4) + 1) / 2) as u8
}

fn pick_above(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut b = *bxy;
    b.y -= 1;
    pget(&b, plane, linesize)
}

fn pick_left(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut b = *bxy;
    b.x -= 1;
    pget(&b, plane, linesize)
}

fn half_horz(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut a = *bxy;
    let b = *bxy;
    let mut c = *bxy;
    a.x -= 1;
    c.x += 1;
    half3(
        pget(&a, plane, linesize) as i32,
        pget(&b, plane, linesize) as i32,
        pget(&c, plane, linesize) as i32,
    )
}

fn half_vert(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut a = *bxy;
    let b = *bxy;
    let mut c = *bxy;
    a.y -= 1;
    c.y += 1;
    half3(
        pget(&a, plane, linesize) as i32,
        pget(&b, plane, linesize) as i32,
        pget(&c, plane, linesize) as i32,
    )
}

fn pick_4(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    if bxy.x % 2 == 0 {
        let mut ba = *bxy;
        ba.x = -1;
        ba.y = bxy.y + bxy.x / 2;
        let a = pget(&ba, plane, linesize);
        let mut bb = *bxy;
        bb.x = -1;
        bb.y = bxy.y + bxy.x / 2 + 1;
        let b = pget(&bb, plane, linesize);
        half(a as i32, b as i32)
    } else {
        let mut ba = *bxy;
        ba.x = -1;
        ba.y = bxy.y + bxy.x / 2 + 1;
        half_vert(&ba, plane, linesize)
    }
}

fn pick_5(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    if bxy.x == 0 {
        let mut a = *bxy;
        let mut b = *bxy;
        a.x = -1;
        a.y -= 1;
        b.x = -1;
        half(pget(&a, plane, linesize) as i32, pget(&b, plane, linesize) as i32)
    } else if bxy.y == 0 {
        let mut a = *bxy;
        a.x -= 2;
        a.y -= 1;
        half_horz(&a, plane, linesize)
    } else if bxy.x == 1 {
        let mut a = *bxy;
        a.x -= 2;
        a.y -= 1;
        half_vert(&a, plane, linesize)
    } else {
        let mut a = *bxy;
        a.x -= 2;
        a.y -= 1;
        pget(&a, plane, linesize)
    }
}

fn pick_6(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    if bxy.y == 0 {
        let mut a = *bxy;
        let mut b = *bxy;
        a.x -= 1;
        a.y = -1;
        b.y = -1;
        half(pget(&a, plane, linesize) as i32, pget(&b, plane, linesize) as i32)
    } else if bxy.x == 0 {
        let mut a = *bxy;
        a.x -= 1;
        a.y -= 2;
        half_vert(&a, plane, linesize)
    } else if bxy.y == 1 {
        let mut a = *bxy;
        a.x -= 1;
        a.y -= 2;
        half_horz(&a, plane, linesize)
    } else {
        let mut a = *bxy;
        a.x -= 1;
        a.y -= 2;
        pget(&a, plane, linesize)
    }
}

fn pick_7(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut a = *bxy;
    a.x -= 1;
    a.y -= 1;
    let clr = pget(&a, plane, linesize);
    if bxy.x != 0 && bxy.y != 0 {
        return clr;
    }
    if bxy.x == 0 {
        a.x = -1;
        a.y = bxy.y;
    } else {
        a.x = bxy.x - 2;
        a.y = -1;
    }
    let acc1 = pget(&a, plane, linesize);
    if bxy.y == 0 {
        a.x = bxy.x;
        a.y = -1;
    } else {
        a.x = -1;
        a.y = bxy.y - 2;
    }
    let acc2 = pget(&a, plane, linesize);
    half3(acc1 as i32, clr as i32, acc2 as i32)
}

fn pick_8(bxy: &BlockXY, plane: &[u8], linesize: usize) -> u8 {
    let mut ba = *bxy;
    let mut bb = *bxy;
    if bxy.y == 0 {
        ba.y = -1;
        let a = pget(&ba, plane, linesize);
        bb.x += 1;
        bb.y = -1;
        let b = pget(&bb, plane, linesize);
        half(a as i32, b as i32)
    } else if bxy.y == 1 {
        ba.x += 1;
        ba.y -= 2;
        half_horz(&ba, plane, linesize)
    } else if bxy.x < bxy.size - 1 {
        ba.x += 1;
        ba.y -= 2;
        pget(&ba, plane, linesize)
    } else if bxy.y % 2 == 0 {
        ba.x = bxy.y / 2 + bxy.size - 1;
        ba.y = -1;
        let a = pget(&ba, plane, linesize);
        bb.x = bxy.y / 2 + bxy.size;
        bb.y = -1;
        let b = pget(&bb, plane, linesize);
        half(a as i32, b as i32)
    } else {
        ba.x = bxy.y / 2 + bxy.size;
        ba.y = -1;
        half_horz(&ba, plane, linesize)
    }
}

/// `block_fill_simple`: fill a size x size block at (ax, ay).
fn block_fill_simple(plane: &mut [u8], linesize: usize, size: i32, ax: i32, ay: i32, fill: u8) {
    for y in 0..size {
        let start = (ay + y) as usize * linesize + ax as usize;
        for x in 0..size {
            if let Some(p) = plane.get_mut(start + x as usize) {
                *p = fill;
            }
        }
    }
}

/// `block_fill`: predict a size x size block at (ax, ay) with `pick`.
fn block_fill(
    plane: &mut [u8],
    linesize: usize,
    size: i32,
    w: i32,
    h: i32,
    ax: i32,
    ay: i32,
    pick: PickFn,
) {
    let mut bxy = BlockXY { w, h, ax, ay, x: 0, y: 0, size };
    for y in 0..size {
        bxy.y = y;
        for x in 0..size {
            bxy.x = x;
            let val = pick(&bxy, plane, linesize);
            let idx = (ax + x) as usize + (ay + y) as usize * linesize;
            if let Some(p) = plane.get_mut(idx) {
                *p = val;
            }
        }
    }
}

/// `block_sum`.
fn block_sum(plane: &[u8], off: usize, w: i32, h: i32, linesize: usize) -> i32 {
    let mut sum = 0i32;
    for y in 0..h {
        for x in 0..w {
            sum += plane
                .get(off + y as usize * linesize + x as usize)
                .copied()
                .unwrap_or(0) as i32;
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// Inverse DCT (mobiclip.c, exact integer arithmetic)
// ---------------------------------------------------------------------------

fn inverse4(rs: &mut [u32; 4]) {
    let a = rs[0].wrapping_add(rs[2]);
    let b = rs[0].wrapping_sub(rs[2]);
    let c = rs[1].wrapping_add(((rs[3] as i32) >> 1) as u32);
    let d = (((rs[1] as i32) >> 1) as u32).wrapping_sub(rs[3]);
    rs[0] = a.wrapping_add(c);
    rs[1] = b.wrapping_add(d);
    rs[2] = b.wrapping_sub(d);
    rs[3] = a.wrapping_sub(c);
}

fn idct(arr: &mut [i32], size: i32) {
    if size == 4 {
        let mut rs = [arr[0] as u32, arr[1] as u32, arr[2] as u32, arr[3] as u32];
        inverse4(&mut rs);
        for (i, v) in rs.iter().enumerate() {
            arr[i] = *v as i32;
        }
        return;
    }
    let mut tmp = [arr[0], arr[2], arr[4], arr[6]];
    {
        let mut rs = [
            tmp[0] as u32,
            tmp[1] as u32,
            tmp[2] as u32,
            tmp[3] as u32,
        ];
        inverse4(&mut rs);
        for (i, v) in rs.iter().enumerate() {
            tmp[i] = *v as i32;
        }
    }
    let e = (arr[7] as u32)
        .wrapping_add(arr[1] as u32)
        .wrapping_sub(arr[3] as u32)
        .wrapping_sub((arr[3] >> 1) as u32) as i32;
    let f = (arr[7] as u32)
        .wrapping_sub(arr[1] as u32)
        .wrapping_add(arr[5] as u32)
        .wrapping_add((arr[5] >> 1) as u32) as i32;
    let g = (arr[5] as u32)
        .wrapping_sub(arr[3] as u32)
        .wrapping_sub(arr[7] as u32)
        .wrapping_sub((arr[7] >> 1) as u32) as i32;
    let h = (arr[5] as u32)
        .wrapping_add(arr[3] as u32)
        .wrapping_add(arr[1] as u32)
        .wrapping_add((arr[1] >> 1) as u32) as i32;
    let x3 = (g as u32).wrapping_add((h >> 2) as u32);
    let x2 = (e as u32).wrapping_add((f >> 2) as u32);
    let x1 = ((e >> 2) as u32).wrapping_sub(f as u32);
    let x0 = (h as u32).wrapping_sub((g >> 2) as u32);
    arr[0] = (tmp[0] as u32).wrapping_add(x0) as i32;
    arr[1] = (tmp[1] as u32).wrapping_add(x1) as i32;
    arr[2] = (tmp[2] as u32).wrapping_add(x2) as i32;
    arr[3] = (tmp[3] as u32).wrapping_add(x3) as i32;
    arr[4] = (tmp[3] as u32).wrapping_sub(x3) as i32;
    arr[5] = (tmp[2] as u32).wrapping_sub(x2) as i32;
    arr[6] = (tmp[1] as u32).wrapping_sub(x1) as i32;
    arr[7] = (tmp[0] as u32).wrapping_sub(x0) as i32;
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct MotionXY {
    x: i32,
    y: i32,
}

/// MobiClip video decoder (`ff_mobiclip_decoder`).
#[derive(Debug)]
pub struct MobiclipDecoder {
    width: i32,
    height: i32,
    pic: [AVFrame; 6],
    current_pic: i32,
    moflex: i32,
    dct_tab_idx: usize,
    quantizer: i32,
    qtab: [[i32; 64]; 2],
    pre: [u8; 32],
    motion: Vec<MotionXY>,
    rl_vlc: Vec<VlcTable>,
    mv_vlc: Vec<Vec<VlcTable>>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for MobiclipDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pic: std::array::from_fn(|_| AVFrame::new()),
            current_pic: 0,
            moflex: 0,
            dct_tab_idx: 0,
            quantizer: 0,
            qtab: [[0; 64]; 2],
            pre: [0; 32],
            motion: Vec::new(),
            rl_vlc: Vec::new(),
            mv_vlc: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl MobiclipDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `setup_qtables`.
    fn setup_qtables(&mut self, quantizer: i64) -> Result<(), i32> {
        if quantizer < 12 || quantizer > 161 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.quantizer = quantizer as i32;
        let qx = (quantizer % 6) as usize;
        let qy = (quantizer / 6) as i32;
        for i in 0..16 {
            self.qtab[0][i] = QUANT4X4_TAB[qx][i].wrapping_shl(qy as u32);
        }
        for i in 0..64 {
            self.qtab[1][i] = QUANT8X8_TAB[qx][i].wrapping_shl((qy - 2) as u32);
        }
        for i in 0..20 {
            self.pre[i] = 9;
        }
        Ok(())
    }

    /// `ff_reget_buffer` analogue: allocate YUV420P planes on first use,
    /// otherwise copy-on-write so the previous contents are preserved
    /// (they feed intra prediction at block edges).
    fn ensure_frame(&self, frame: &mut AVFrame) {
        if frame.buf[0].is_none() {
            let w = self.width as usize;
            let h = self.height as usize;
            let cw = (self.width / 2) as usize;
            let ch = (self.height / 2) as usize;
            frame.buf[0] = Some(AVBuffer::new(w * h));
            frame.linesize[0] = w as i32;
            frame.buf[1] = Some(AVBuffer::new(cw * ch));
            frame.linesize[1] = cw as i32;
            frame.buf[2] = Some(AVBuffer::new(cw * ch));
            frame.linesize[2] = cw as i32;
            frame.width = self.width;
            frame.height = self.height;
            frame.format = AV_PIX_FMT_YUV420P;
        } else {
            frame.make_writable();
        }
    }

    /// `decode_macroblock`.
    fn decode_macroblock(
        &mut self,
        frame: &mut AVFrame,
        gb: &mut GetBitContext,
        x: i32,
        y: i32,
        predict: bool,
    ) -> Result<(), i32> {
        let idx = get_ue_golomb(gb).unwrap_or(-1);
        if idx < 0 || idx >= BLOCK8X8_COEFFICIENTS_TAB.len() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut flags = BLOCK8X8_COEFFICIENTS_TAB[idx as usize];
        if predict {
            for (bx, by) in [(x, y), (x + 8, y), (x, y + 8), (x + 8, y + 8)] {
                self.process_block(frame, gb, bx, by, -1, flags & 1 != 0, 0)?;
                flags >>= 1;
            }
        } else {
            let mut pmode = gb.get_bits(3) as i32;
            if pmode == 2 {
                self.predict_intra(frame, gb, x, y, pmode, false, 16, 0)?;
                pmode = 9;
            }
            for (bx, by) in [(x, y), (x + 8, y), (x, y + 8), (x + 8, y + 8)] {
                self.process_block(frame, gb, bx, by, pmode, flags & 1 != 0, 0)?;
                flags >>= 1;
            }
        }
        let moflex0 = usize::from(self.moflex == 0);
        let mut pmode_uv = gb.get_bits(3) as i32;
        if pmode_uv == 2 {
            self.predict_intra(frame, gb, x >> 1, y >> 1, pmode_uv, false, 8, 1 + moflex0)?;
            self.predict_intra(frame, gb, x >> 1, y >> 1, pmode_uv, false, 8, 2 - moflex0)?;
            pmode_uv = 9;
        }
        self.process_block(frame, gb, x >> 1, y >> 1, pmode_uv, flags & 1 != 0, 1 + moflex0)?;
        flags >>= 1;
        self.process_block(frame, gb, x >> 1, y >> 1, pmode_uv, flags & 1 != 0, 2 - moflex0)?;
        Ok(())
    }

    /// `get_prediction` - intra prediction mode from context.
    fn get_prediction(&mut self, gb: &mut GetBitContext, x: i32, y: i32, size: i32) -> i32 {
        let index = ((y & 0xC) | (x / 4 % 4)) as usize;
        let mut val = self.pre[index].min(if index % 4 == 0 { 9 } else { self.pre[index + 3] });
        if val == 9 {
            val = 3;
        }
        if gb.get_bits1() == 0 {
            let xx = gb.get_bits(3) as i32;
            val = (xx + i32::from(xx >= val as i32)) as u8;
        }
        self.pre[index + 4] = val;
        if size == 8 {
            self.pre[index + 5] = val;
            self.pre[index + 8] = val;
            self.pre[index + 9] = val;
        }
        val as i32
    }

    /// `read_run_encoding` - decode one run/level/last triplet.
    fn read_run_encoding(&self, gb: &mut GetBitContext) -> (bool, i32, i32) {
        let n = get_vlc2_literal(
            gb,
            &self.rl_vlc[self.dct_tab_idx],
            MOBI_RL_VLC_BITS,
            1,
        );
        let last = (n >> 11) == 1;
        let run = (n >> 5) & 0x3F;
        let level = n & 0x1F;
        (last, run, level)
    }

    /// `add_coefficients` - dequantize + IDCT + add into the frame.
    fn add_coefficients(
        &mut self,
        frame: &mut AVFrame,
        gb: &mut GetBitContext,
        bx: i32,
        by: i32,
        size: i32,
        plane: usize,
    ) -> Result<(), i32> {
        let mut mat = [0i32; 64];
        let ztab: &[u8] = if size == 8 { &FF_ZIGZAG_DIRECT } else { &ZIGZAG4X4_TAB };
        let qtab = &self.qtab[usize::from(size == 8)];
        let linesize = frame.linesize[plane] as usize;
        let mut pos: i32 = 0;
        while gb.bits_left() > 0 {
            let (mut last, mut run, mut level) = self.read_run_encoding(gb);
            if level != 0 {
                if gb.get_bits1() != 0 {
                    level = -level;
                }
            } else if gb.get_bits1() == 0 {
                let (l2, r2, lv2) = self.read_run_encoding(gb);
                last = l2;
                run = r2;
                level = lv2 + RUN_RESIDUE[self.dct_tab_idx][(if last { 64 } else { 0 }) + run as usize] as i32;
                if gb.get_bits1() != 0 {
                    level = -level;
                }
            } else if gb.get_bits1() == 0 {
                let (l2, r2, lv2) = self.read_run_encoding(gb);
                last = l2;
                run = r2 + RUN_RESIDUE[self.dct_tab_idx][128 + (if last { 64 } else { 0 }) + lv2 as usize] as i32;
                level = lv2;
                if gb.get_bits1() != 0 {
                    level = -level;
                }
            } else {
                last = gb.get_bits1() != 0;
                run = gb.get_bits(6) as i32;
                level = gb.get_sbits(12);
            }
            pos += run;
            if pos >= size * size {
                return Err(AVERROR_INVALIDDATA);
            }
            let qval = qtab[pos as usize];
            mat[ztab[pos as usize] as usize] = (qval as u32).wrapping_mul(level as u32) as i32;
            if last {
                break;
            }
            pos += 1;
        }
        mat[0] = mat[0].wrapping_add(32);
        for y in 0..size as usize {
            let row = &mut mat[y * size as usize..][..size as usize];
            idct(row, size);
        }
        let plane_data = frame.plane_mut(plane);
        let mut dst_off = by as usize * linesize + bx as usize;
        for y in 0..size as usize {
            for x in y + 1..size as usize {
                let a = mat[x * size as usize + y];
                let b = mat[y * size as usize + x];
                mat[y * size as usize + x] = a;
                mat[x * size as usize + y] = b;
            }
            let row = &mut mat[y * size as usize..][..size as usize];
            idct(row, size);
            for x in 0..size as usize {
                let add = mat[y * size as usize + x] >> 6;
                if let Some(p) = plane_data.get_mut(dst_off + x) {
                    *p = av_clip_uint8(*p as i32 + add);
                }
            }
            dst_off += linesize;
        }
        Ok(())
    }

    /// `add_pframe_coefficients`.
    fn add_pframe_coefficients(
        &mut self,
        frame: &mut AVFrame,
        gb: &mut GetBitContext,
        bx: i32,
        by: i32,
        size: i32,
        plane: usize,
    ) -> Result<(), i32> {
        let idx = get_ue_golomb_31(gb);
        if idx == 0 {
            return self.add_coefficients(frame, gb, bx, by, size, plane);
        } else if (idx as u32) < PFRAME_BLOCK4X4_COEFFICIENTS_TAB.len() as u32 {
            let mut flags = PFRAME_BLOCK4X4_COEFFICIENTS_TAB[idx as usize];
            let mut y = by;
            while y < by + 8 {
                let mut x = bx;
                while x < bx + 8 {
                    if flags & 1 != 0 {
                        self.add_coefficients(frame, gb, x, y, 4, plane)?;
                    }
                    flags >>= 1;
                    x += 4;
                }
                y += 4;
            }
            Ok(())
        } else {
            Err(AVERROR_INVALIDDATA)
        }
    }

    /// `predict_intra`.
    fn predict_intra(
        &mut self,
        frame: &mut AVFrame,
        gb: &mut GetBitContext,
        ax: i32,
        ay: i32,
        pmode: i32,
        add_coeffs: bool,
        size: i32,
        plane: usize,
    ) -> Result<(), i32> {
        let w = self.width >> i32::from(plane != 0);
        let h = self.height >> i32::from(plane != 0);
        let linesize = frame.linesize[plane] as usize;
        match pmode {
            0 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_above),
            1 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_left),
            2 => {
                let shift = if adjust(size, size) == 8 { 3 } else { 2 };
                let mut arr1 = [0i32; 16];
                let mut arr2 = [0i32; 16];
                let plane_data = frame.plane_mut(plane);
                let top_off = (ay - 1).max(0) as usize * linesize + ax as usize;
                let left_base = ay as usize * linesize + (ax - 1).max(0) as usize;
                let bottommost =
                    plane_data[(ay + size - 1) as usize * linesize + (ax - 1).max(0) as usize] as i32;
                let rightmost =
                    plane_data[(ay - 1).max(0) as usize * linesize + (ax + size - 1) as usize]
                        as i32;
                let avg = (bottommost + rightmost + 1) / 2
                    + 2 * av_clip(get_se_golomb_literal(gb), -(1 << 16), 1 << 16);
                let r6 = adjust(avg - bottommost, size);
                let r9 = adjust(avg - rightmost, size);
                for x in 0..size as usize {
                    let val = plane_data[top_off + x] as i32;
                    arr1[x] = adjust(((bottommost - val) * (1 << shift)) + r6 * (x as i32 + 1), size);
                }
                for y in 0..size as usize {
                    let val = plane_data[left_base + y * linesize] as i32;
                    arr2[y] = adjust(((rightmost - val) * (1 << shift)) + r9 * (y as i32 + 1), size);
                }
                for y in 0..size as usize {
                    for x in 0..size as usize {
                        let top = plane_data[top_off + x] as i32;
                        let left = plane_data[left_base + y * linesize] as i32;
                        let inter = arr1[x]
                            .wrapping_mul(y as i32 + 1)
                            .wrapping_add(arr2[y].wrapping_mul(x as i32 + 1))
                            >> (2 * shift);
                        let v = ((top + left + inter + 1) / 2) & 0xFF;
                        let dst = (ay as usize + y) * linesize + ax as usize + x;
                        plane_data[dst] = v as u8;
                    }
                }
            }
            3 => {
                let plane_data = frame.plane_mut(plane);
                let fill: u8 = if ax == 0 && ay == 0 {
                    0x80
                } else if ax >= 1 && ay >= 1 {
                    let left = block_sum(
                        plane_data,
                        ay as usize * linesize + (ax - 1) as usize,
                        1,
                        size,
                        linesize,
                    );
                    let top = block_sum(
                        plane_data,
                        (ay - 1) as usize * linesize + ax as usize,
                        size,
                        1,
                        linesize,
                    );
                    (((left + top) * 2 / (2 * size) + 1) / 2) as u8
                } else if ax >= 1 {
                    ((block_sum(
                        plane_data,
                        ay as usize * linesize + (ax - 1) as usize,
                        1,
                        size,
                        linesize,
                    ) * 2
                        / size
                        + 1)
                        / 2) as u8
                } else if ay >= 1 {
                    ((block_sum(
                        plane_data,
                        (ay - 1) as usize * linesize + ax as usize,
                        size,
                        1,
                        linesize,
                    ) * 2
                        / size
                        + 1)
                        / 2) as u8
                } else {
                    return Err(-1);
                };
                block_fill_simple(plane_data, linesize, size, ax, ay, fill);
            }
            4 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_4),
            5 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_5),
            6 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_6),
            7 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_7),
            8 => block_fill(frame.plane_mut(plane), linesize, size, w, h, ax, ay, pick_8),
            _ => {}
        }
        if add_coeffs {
            return self.add_coefficients(frame, gb, ax, ay, size, plane);
        }
        Ok(())
    }

    /// `process_block`.
    fn process_block(
        &mut self,
        frame: &mut AVFrame,
        gb: &mut GetBitContext,
        x: i32,
        y: i32,
        pmode_in: i32,
        has_coeffs: bool,
        plane: usize,
    ) -> Result<(), i32> {
        let mut pmode = pmode_in;
        if !has_coeffs {
            if pmode < 0 {
                pmode = self.get_prediction(gb, x, y, 8);
            }
            return self.predict_intra(frame, gb, x, y, pmode, false, 8, plane);
        }
        let tmp = get_ue_golomb_31(gb);
        if tmp as u32 > BLOCK4X4_COEFFICIENTS_TAB.len() as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if tmp == 0 {
            if pmode < 0 {
                pmode = self.get_prediction(gb, x, y, 8);
            }
            self.predict_intra(frame, gb, x, y, pmode, true, 8, plane)
        } else {
            let mut flags = BLOCK4X4_COEFFICIENTS_TAB[(tmp - 1) as usize];
            let mut by = y;
            while by < y + 8 {
                let mut bx = x;
                while bx < x + 8 {
                    let mut new_pmode = pmode;
                    if new_pmode < 0 {
                        new_pmode = self.get_prediction(gb, bx, by, 4);
                    }
                    self.predict_intra(frame, gb, bx, by, new_pmode, flags & 1 != 0, 4, plane)?;
                    flags >>= 1;
                    bx += 4;
                }
                by += 4;
            }
            Ok(())
        }
    }

    /// `predict_motion` - recursive motion compensation into `frame`.
    fn predict_motion(
        &mut self,
        gb: &mut GetBitContext,
        frame: &mut AVFrame,
        width: i32,
        height: i32,
        index: i32,
        offsetm: usize,
        offsetx: i32,
        offsety: i32,
        depth: i32,
    ) -> Result<(), i32> {
        if depth > MAX_MOTION_DEPTH {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut fwidth = self.width;
        let mut fheight = self.height;
        if index <= 5 {
            let mut sidx = -i32::max(1, index) + self.current_pic;
            let mut mv = self.motion[0];
            if sidx < 0 {
                sidx += 6;
            }
            if index > 0 {
                mv.x = mv.x.wrapping_add(get_se_golomb_literal(gb));
                mv.y = mv.y.wrapping_add(get_se_golomb_literal(gb));
            }
            if mv.x >= i32::MAX || mv.y >= i32::MAX {
                return Err(AVERROR_INVALIDDATA);
            }
            self.motion[offsetm] = mv;

            let mut width = width;
            let mut height = height;
            let mut offsetx = offsetx;
            let mut offsety = offsety;
            for i in 0..3usize {
                if i == 1 {
                    offsetx >>= 1;
                    offsety >>= 1;
                    mv.x >>= 1;
                    mv.y >>= 1;
                    width >>= 1;
                    height >>= 1;
                    fwidth >>= 1;
                    fheight >>= 1;
                }
                if self.pic[sidx as usize].buf[i].is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let method = (mv.x & 1) | ((mv.y & 1) << 1);
                let src_linesize = self.pic[sidx as usize].linesize[i] as usize;
                let dst_linesize = frame.linesize[i] as usize;
                if offsetx + (mv.x >> 1) < 0
                    || offsety + (mv.y >> 1) < 0
                    || offsetx + width + ((mv.x + 1) >> 1) > fwidth
                    || offsety + height + ((mv.y + 1) >> 1) > fheight
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                let src_x = offsetx + (mv.x >> 1);
                let src_y = offsety + (mv.y >> 1);
                let dst_base = offsetx as usize + offsety as usize * dst_linesize;
                let src_plane = self.pic[sidx as usize].plane(i);
                let dst_plane = frame.plane_mut(i);
                for y in 0..height as usize {
                    for x in 0..width as usize {
                        let s_off = (src_y as usize + y) * src_linesize + src_x as usize + x;
                        let d_off = dst_base + y * dst_linesize + x;
                        let val = match method {
                            0 => src_plane.get(s_off).copied().unwrap_or(0),
                            1 => {
                                (src_plane.get(s_off).copied().unwrap_or(0) >> 1)
                                    + (src_plane.get(s_off + 1).copied().unwrap_or(0) >> 1)
                            }
                            2 => {
                                (src_plane.get(s_off).copied().unwrap_or(0) >> 1)
                                    + (src_plane
                                        .get(s_off + src_linesize)
                                        .copied()
                                        .unwrap_or(0)
                                        >> 1)
                            }
                            _ => {
                                (((src_plane.get(s_off).copied().unwrap_or(0) >> 1)
                                    + (src_plane.get(s_off + 1).copied().unwrap_or(0) >> 1))
                                    >> 1)
                                    + (((src_plane
                                        .get(s_off + src_linesize)
                                        .copied()
                                        .unwrap_or(0)
                                        >> 1)
                                        + (src_plane
                                            .get(s_off + 1 + src_linesize)
                                            .copied()
                                            .unwrap_or(0)
                                            >> 1))
                                        >> 1)
                            }
                        };
                        if let Some(p) = dst_plane.get_mut(d_off) {
                            *p = val;
                        }
                    }
                }
            }
        } else {
            let adjx = if index == 8 { 0 } else { width / 2 };
            let adjy = if index == 8 { height / 2 } else { 0 };
            let width = width - adjx;
            let height = height - adjy;
            let tidx = (get_index(height) * 4 + get_index(width)) as usize;
            let moflex = self.moflex as usize;
            for i in 0..2 {
                let idx2 = get_vlc2_literal(
                    gb,
                    &self.mv_vlc[moflex][tidx],
                    MOBI_MV_VLC_BITS,
                    1,
                );
                self.predict_motion(
                    gb,
                    frame,
                    width,
                    height,
                    idx2,
                    offsetm,
                    offsetx + i * adjx,
                    offsety + i * adjy,
                    depth + 1,
                )?;
            }
        }
        Ok(())
    }

    /// `mobiclip_decode` minus packet plumbing.
    fn decode_frame(
        &mut self,
        frame: &mut AVFrame,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        if gb.get_bits1() != 0 {
            self.moflex = gb.get_bits1() as i32;
            self.dct_tab_idx = gb.get_bits1() as usize;
            self.setup_qtables(gb.get_bits(6) as i64)?;
            let mut y = 0;
            while y < self.height {
                let mut x = 0;
                while x < self.width {
                    let predict = gb.get_bits1() != 0;
                    self.decode_macroblock(frame, gb, x, y, predict)?;
                    x += 16;
                }
                y += 16;
            }
        } else {
            self.motion.iter_mut().for_each(|m| *m = MotionXY::default());
            self.dct_tab_idx = 0;
            let q = self.quantizer as i64 + get_se_golomb_literal(gb) as i64;
            self.setup_qtables(q)?;
            let moflex = self.moflex as usize;
            let mut y = 0;
            while y < self.height {
                let mut x = 0;
                while x < self.width {
                    let xi = (x / 16) as usize;
                    let mx = mid_pred(
                        self.motion[xi + 1].x,
                        self.motion[xi + 2].x,
                        self.motion[xi + 3].x,
                    );
                    let my = mid_pred(
                        self.motion[xi + 1].y,
                        self.motion[xi + 2].y,
                        self.motion[xi + 3].y,
                    );
                    self.motion[0].x = mx;
                    self.motion[0].y = my;
                    self.motion[xi + 2].x = 0;
                    self.motion[xi + 2].y = 0;
                    let idx = get_vlc2_literal(gb, &self.mv_vlc[moflex][0], MOBI_MV_VLC_BITS, 1);
                    if idx == 6 || idx == 7 {
                        self.decode_macroblock(frame, gb, x, y, idx == 7)?;
                    } else {
                        self.predict_motion(gb, frame, 16, 16, idx, xi + 2, x, y, 0)?;
                        let idx2 = get_ue_golomb(gb).unwrap_or(-1);
                        if !(0..PFRAME_BLOCK8X8_COEFFICIENTS_TAB.len() as i32).contains(&idx2) {
                            // C only checks the upper bound; a negative index
                            // (golomb error) is an out-of-bounds read there.
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut flags = PFRAME_BLOCK8X8_COEFFICIENTS_TAB[idx2 as usize];
                        let mut sy = y;
                        while sy < y + 16 {
                            let mut sx = x;
                            while sx < x + 16 {
                                if flags & 1 != 0 {
                                    let _ = self.add_pframe_coefficients(frame, gb, sx, sy, 8, 0);
                                }
                                flags >>= 1;
                                sx += 8;
                            }
                            sy += 8;
                        }
                        let moflex0 = usize::from(self.moflex == 0);
                        if flags & 1 != 0 {
                            let _ = self.add_pframe_coefficients(
                                frame,
                                gb,
                                x >> 1,
                                y >> 1,
                                8,
                                1 + moflex0,
                            );
                        }
                        flags >>= 1;
                        if flags & 1 != 0 {
                            let _ = self.add_pframe_coefficients(
                                frame,
                                gb,
                                x >> 1,
                                y >> 1,
                                8,
                                2 - moflex0,
                            );
                        }
                    }
                    x += 16;
                }
                y += 16;
            }
        }
        Ok(())
    }

    /// Full packet decode: byte-swap pairs, bit-reader init, frame recycle.
    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let macs = self.height / 16 * (self.width / 16) * 2;
        if macs as i64 > 8i64 * align2(data.len()) as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bitstream = bswap16_padded(data);
        let mut gb = GetBitContext::init_get_bits(&bitstream);
        let cur = self.current_pic as usize;
        let mut frame = std::mem::replace(&mut self.pic[cur], AVFrame::new());
        self.ensure_frame(&mut frame);
        let res = self.decode_frame(&mut frame, &mut gb);
        self.pic[cur] = frame;
        res?;
        let out = self.pic[cur].clone();
        self.current_pic = (self.current_pic + 1) % 6;
        Ok(out)
    }
}

impl Decoder for MobiclipDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 15 != 0 || par.height & 15 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Upstream accepts 0x0 here but every decode then fails inside
        // ff_get_buffer; reject up front instead (documented).
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.motion = vec![MotionXY::default(); (par.width / 16 + 3) as usize];
        self.rl_vlc.clear();
        self.rl_vlc
            .push(VlcTable::init_from_lengths(MOBI_RL_VLC_BITS, &BITS0, Some(&SYMS0), 0)?);
        self.rl_vlc
            .push(VlcTable::init_from_lengths(MOBI_RL_VLC_BITS, &BITS0, Some(&SYMS1), 0)?);
        self.mv_vlc.clear();
        for i in 0..2 {
            let mut row = Vec::with_capacity(16);
            for j in 0..16 {
                let n = MV_LEN[j] as usize;
                row.push(VlcTable::init_from_lengths(
                    MOBI_MV_VLC_BITS,
                    &MV_BITS[i][j][..n],
                    Some(&MV_SYMS[i][j][..n]),
                    0,
                )?);
            }
            self.mv_vlc.push(row);
        }
        // avcodec_open2 fresh-context state.
        self.pic = std::array::from_fn(|_| AVFrame::new());
        self.current_pic = 0;
        self.moflex = 0;
        self.dct_tab_idx = 0;
        self.quantizer = 0;
        self.qtab = [[0; 64]; 2];
        self.pre = [0; 32];
        self.queue.clear();
        self.flushed = false;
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
                let frame = self.decode_packet(pkt.data())?;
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
        for f in &mut self.pic {
            *f = AVFrame::new();
        }
        self.queue.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MOBICLIP
    }

    fn name(&self) -> &'static str {
        "mobiclip"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;

    fn open_dec(w: i32, h: i32) -> MobiclipDecoder {
        let mut d = MobiclipDecoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MOBICLIP);
        par.width = w;
        par.height = h;
        d.open(&par).unwrap();
        d
    }

    #[test]
    fn bswap_pairs_and_odd_tail() {
        assert_eq!(bswap16_padded(&[]), Vec::<u8>::new());
        assert_eq!(bswap16_padded(&[0x11]), vec![0x00, 0x11]);
        assert_eq!(bswap16_padded(&[0x11, 0x22, 0x33]), vec![0x22, 0x11, 0x00, 0x33]);
        assert_eq!(
            bswap16_padded(&[0x11, 0x22, 0x33, 0x44]),
            vec![0x22, 0x11, 0x44, 0x33]
        );
    }

    #[test]
    fn idct4_dc_only() {
        // size == 4 is exactly inverse4: DC 32 spreads to all four taps.
        let mut arr = [32i32, 0, 0, 0];
        idct(&mut arr, 4);
        assert_eq!(arr, [32, 32, 32, 32]);
    }

    #[test]
    fn open_dimension_checks() {
        let mut d = MobiclipDecoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MOBICLIP);
        par.width = 17;
        par.height = 16;
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
        par.width = 16;
        par.height = 17;
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
        par.height = 16;
        par.width = 0;
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
        par.width = 16;
        assert_eq!(d.open(&par), Ok(()));
    }

    #[test]
    fn short_pframe_packet_errors() {
        let mut d = open_dec(16, 16);
        // 1 byte passes the size gate; all-zero payload is a P frame whose
        // quantizer resolves to 0 -> AVERROR_INVALIDDATA.
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0u8]))),
            Err(AVERROR_INVALIDDATA)
        );
        // Below the minimum packet size the decoder rejects up front.
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[]))),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn get_vlc_literal_negative_skip_matches_c() {
        // Root 2 bits, one 4-bit code 1010 -> root prefix '10' is partial
        // (subtable of 2 bits at flat offset 4, VLCElem len -2).
        let vlc = VlcTable::init_sparse(2, &[4], &[0b1010], Some(&[7])).unwrap();
        assert_eq!(vlc.table()[2].sym, 4);
        assert_eq!(vlc.table()[2].len, -2);

        // max_depth == 1 at index 0: SKIP_COUNTER in unsigned arithmetic:
        // 0 + (-2) wraps, FFMIN(size_plus8=16, huge) = 16.
        let buf = [0b1010_0000u8];
        let mut gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(get_vlc2_literal(&mut gb, &vlc, 2, 1), 4);
        assert_eq!(gb.get_bits_count(), 16);

        // max_depth == 1 at index 4 with next bits '10': 4 - 2 = 2.
        let buf2 = [0b0000_1000u8];
        let mut gb = GetBitContext::init_get_bits(&buf2);
        gb.skip_bits(4);
        assert_eq!(get_vlc2_literal(&mut gb, &vlc, 2, 1), 4);
        assert_eq!(gb.get_bits_count(), 2);

        // max_depth == 2 descends and decodes the real symbol.
        let mut gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(get_vlc2_literal(&mut gb, &vlc, 2, 2), 7);
        assert_eq!(gb.get_bits_count(), 4);
    }

    #[test]
    fn truncation_never_panics() {
        let mut d = open_dec(32, 32);
        let data: Vec<u8> = (0..160u32)
            .map(|i| (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8)
            .collect();
        for len in 0..=data.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&data[..len])));
            while d.receive_frame().is_ok() {}
        }
    }

    #[test]
    fn garbage_packets_never_panic() {
        for (w, h) in [(16, 16), (48, 32), (64, 64)] {
            let mut d = open_dec(w, h);
            let mut seed = 0x1234_5678u32 ^ (w as u32) ^ ((h as u32) << 8);
            for _ in 0..64 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let len = (seed % 400) as usize;
                let mut bytes = vec![0u8; len];
                for (i, b) in bytes.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *b = (seed >> 24) as u8 ^ i as u8;
                }
                let _ = d.send_packet(Some(&AVPacket::new(&bytes)));
                while d.receive_frame().is_ok() {}
            }
        }
    }

    #[test]
    fn flush_then_eof() {
        let mut d = open_dec(16, 16);
        d.send_packet(None).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
        d.flush();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    }
}
