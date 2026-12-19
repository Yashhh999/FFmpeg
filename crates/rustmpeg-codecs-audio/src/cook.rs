//! Cook / RealAudio G2 decoder - literal port of `libavcodec/cook.c`
//! (release/9.1), including `cookdata.h`.
//!
//! Bit-exactness notes:
//! * The inverse MLT is the literal `av_tx` path ([`crate::tx::FullImdct`] =
//!   `ff_tx_mdct_inv_full` over the split-radix FFT), so oracle references
//!   must be produced with `ffmpeg -cpuflags 0`.
//! * `init_pow2table` only produces exact powers of two; `gain_table` keeps
//!   upstream's double `pow()` and the float window keeps the double
//!   `sqrt(2/n)` product (`float *= double` rounds once, in double).
//! * `decode_bytes` is the alignment-independent equivalent of the upstream
//!   word-XOR: byte `j` of the payload is XORed with
//!   `{0x37, 0xc5, 0x11, 0xf2}[j & 3]` (upstream derives the same stream from
//!   the input pointer alignment and starts the bit reader at that offset).
//!
//! Limits: `MC_COOK` channel layouts are decoded for any mask; only the
//! FATE `ra_cook.rm` fixture (joint stereo, 44.1 kHz) is oracle-checked, so
//! the mono/stereo subpacket paths are literal ports without a sample.

#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_memcpy
)]

use crate::tx::FullImdct;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_COOK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::lfg::{AVLFG, av_lfg_get, av_lfg_init};
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};

const MONO: u32 = 0x1000001;
const STEREO: u32 = 0x1000002;
const JOINT_STEREO: u32 = 0x1000003;
const MC_COOK: u32 = 0x2000000;

const SUBBAND_SIZE: usize = 20;
const MAX_SUBPACKETS: usize = 5;

const QUANT_VLC_BITS: i32 = 9;
const COUPLING_VLC_BITS: i32 = 6;

const MAX_COOK_VLC_ENTRIES: usize = 520;

/// `av_clip_uintp2_c`.
#[inline]
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

/// `av_clipf_c` = `FFMIN(FFMAX(a, amin), amax)`.
#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    let t = if a > amin { a } else { amin };
    if t > amax { amax } else { t }
}

/// `vector_clipf_c` (`libavcodec/audiodsp.c`).
fn vector_clipf(dst: &mut [f32], src: &[f32], len: usize, min: f32, max: f32) {
    for i in 0..len {
        dst[i] = av_clipf(src[i], min, max);
    }
}

// ---------------------------------------------------------------------------
// cookdata.h
// ---------------------------------------------------------------------------

mod cookdata {
    #![allow(non_upper_case_globals)]

    pub const EXPBITS_TAB: [i32; 8] = [52, 47, 43, 37, 29, 22, 16, 0];

    pub const DITHER_TAB: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.176777, 0.25, 0.707107, 1.0];

    pub const QUANT_CENTROID_TAB: [[f32; 14]; 7] = [
        [
            0.000, 0.392, 0.761, 1.120, 1.477, 1.832, 2.183, 2.541, 2.893, 3.245, 3.598, 3.942,
            4.288, 4.724,
        ],
        [
            0.000, 0.544, 1.060, 1.563, 2.068, 2.571, 3.072, 3.562, 4.070, 4.620, 0.000, 0.000,
            0.000, 0.000,
        ],
        [
            0.000, 0.746, 1.464, 2.180, 2.882, 3.584, 4.316, 0.000, 0.000, 0.000, 0.000, 0.000,
            0.000, 0.000,
        ],
        [
            0.000, 1.006, 2.000, 2.993, 3.985, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
            0.000, 0.000,
        ],
        [
            0.000, 1.321, 2.703, 3.983, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
            0.000, 0.000,
        ],
        [
            0.000, 1.657, 3.491, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
            0.000, 0.000,
        ],
        [
            0.000, 1.964, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
            0.000, 0.000,
        ],
    ];

    pub const INVRADIX_TAB: [i32; 7] = [74899, 104858, 149797, 209716, 262144, 349526, 524288];

    pub const KMAX_TAB: [i32; 7] = [13, 9, 6, 4, 3, 2, 1];

    pub const VD_TAB: [i32; 7] = [2, 2, 2, 4, 4, 5, 5];

    pub const VPR_TAB: [i32; 7] = [10, 10, 10, 5, 5, 4, 4];

    pub const VHVCLSIZE_TAB: [i32; 7] = [8, 7, 7, 10, 9, 9, 6];

    pub const ENVELOPE_QUANT_INDEX_HUFFCOUNTS: [[u8; 16]; 13] = [
        [0, 0, 3, 8, 3, 1, 1, 1, 1, 0, 2, 4, 0, 0, 0, 0],
        [0, 0, 6, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 0, 3, 2],
        [0, 0, 3, 8, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0],
        [0, 0, 5, 4, 3, 0, 3, 0, 3, 1, 1, 0, 4, 0, 0, 0],
        [0, 0, 5, 3, 4, 3, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0],
        [0, 0, 5, 4, 3, 0, 2, 3, 1, 1, 1, 1, 1, 2, 0, 0],
        [0, 1, 4, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 4],
        [0, 1, 4, 2, 3, 0, 3, 0, 3, 1, 1, 1, 0, 3, 2, 0],
        [0, 0, 6, 2, 2, 2, 2, 2, 3, 1, 1, 1, 2, 0, 0, 0],
        [0, 0, 6, 2, 2, 3, 0, 3, 1, 1, 1, 1, 0, 4, 0, 0],
        [0, 1, 3, 4, 2, 3, 0, 2, 3, 1, 1, 1, 1, 2, 0, 0],
        [0, 1, 3, 4, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 4],
        [0, 1, 4, 2, 3, 0, 3, 1, 1, 1, 1, 0, 1, 6, 0, 0],
    ];

    pub const ENVELOPE_QUANT_INDEX_HUFFSYMS: [[u8; 24]; 13] = [
        [
            10, 11, 12, 0, 4, 5, 6, 7, 8, 9, 13, 2, 3, 14, 1, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        ],
        [
            6, 7, 8, 9, 10, 11, 5, 12, 3, 4, 13, 2, 14, 1, 15, 0, 16, 17, 18, 19, 20, 21, 22, 23,
        ],
        [
            11, 12, 13, 5, 6, 7, 8, 9, 10, 14, 15, 4, 16, 17, 3, 18, 2, 19, 1, 20, 0, 21, 22, 23,
        ],
        [
            9, 10, 11, 12, 13, 8, 14, 15, 16, 6, 7, 17, 4, 5, 18, 2, 3, 19, 1, 20, 0, 21, 22, 23,
        ],
        [
            10, 11, 12, 13, 14, 8, 9, 15, 6, 7, 16, 17, 4, 5, 18, 19, 3, 20, 2, 21, 0, 1, 22, 23,
        ],
        [
            9, 10, 11, 12, 13, 7, 8, 14, 15, 6, 16, 17, 5, 18, 3, 4, 19, 2, 20, 1, 0, 21, 22, 23,
        ],
        [
            12, 9, 10, 11, 13, 8, 14, 7, 15, 16, 6, 17, 5, 18, 4, 19, 3, 20, 0, 2, 1, 21, 22, 23,
        ],
        [
            12, 10, 11, 13, 14, 9, 15, 7, 8, 16, 5, 6, 17, 4, 18, 19, 3, 2, 20, 0, 1, 21, 22, 23,
        ],
        [
            8, 9, 10, 11, 12, 13, 7, 14, 6, 15, 5, 16, 4, 17, 3, 18, 0, 1, 2, 19, 20, 21, 22, 23,
        ],
        [
            8, 9, 10, 11, 12, 13, 7, 14, 6, 15, 4, 5, 16, 3, 17, 18, 19, 2, 20, 1, 0, 21, 22, 23,
        ],
        [
            12, 10, 11, 13, 7, 8, 9, 14, 6, 15, 4, 5, 16, 3, 17, 2, 18, 19, 1, 20, 21, 0, 22, 23,
        ],
        [
            12, 11, 13, 14, 8, 9, 10, 15, 6, 7, 16, 5, 17, 18, 4, 19, 3, 2, 1, 20, 0, 21, 22, 23,
        ],
        [
            12, 10, 11, 13, 14, 9, 15, 8, 16, 17, 6, 7, 18, 5, 19, 4, 20, 0, 1, 2, 3, 21, 22, 23,
        ],
    ];

    pub const CVH_HUFFCOUNTS: [[u8; 16]; 7] = [
        [1, 0, 0, 2, 2, 5, 8, 15, 31, 33, 28, 17, 15, 8, 8, 8],
        [1, 0, 0, 2, 4, 5, 7, 16, 18, 12, 11, 7, 3, 5, 1, 2],
        [1, 0, 1, 2, 4, 2, 5, 8, 7, 8, 2, 3, 1, 1, 1, 2],
        [0, 1, 0, 2, 5, 12, 7, 27, 22, 41, 32, 41, 55, 23, 32, 220],
        [0, 1, 0, 5, 7, 4, 8, 9, 17, 10, 13, 17, 12, 14, 92, 0],
        [0, 1, 0, 5, 6, 8, 8, 8, 4, 7, 11, 23, 21, 10, 80, 0],
        [1, 0, 0, 5, 0, 9, 1, 7, 4, 3, 2, 0, 0, 0, 0, 0],
    ];

    pub const CVH_HUFFSYMS0: [u8; 181] = [
        0, 1, 14, 15, 28, 2, 3, 16, 29, 42, 4, 5, 17, 18, 30, 43, 56, 57, 6, 7, 8, 19, 20, 31, 32,
        44, 58, 70, 71, 84, 85, 98, 99, 9, 10, 21, 22, 23, 24, 33, 34, 35, 36, 45, 46, 47, 48, 59,
        60, 61, 72, 73, 74, 86, 87, 100, 101, 112, 113, 114, 126, 127, 140, 141, 11, 25, 37, 38,
        39, 49, 50, 51, 52, 62, 63, 64, 65, 75, 76, 77, 78, 88, 89, 102, 103, 115, 116, 117, 128,
        129, 130, 131, 142, 143, 154, 155, 156, 12, 13, 26, 27, 40, 53, 66, 67, 79, 80, 90, 91, 92,
        104, 105, 106, 118, 119, 132, 144, 145, 157, 158, 168, 169, 170, 182, 183, 41, 54, 68, 81,
        93, 94, 107, 108, 120, 122, 133, 134, 146, 159, 160, 171, 184, 55, 69, 82, 95, 96, 109,
        121, 147, 148, 161, 172, 173, 174, 185, 186, 83, 110, 123, 135, 136, 149, 150, 187, 97,
        111, 124, 151, 162, 163, 175, 188, 125, 137, 138, 164, 176, 177, 189, 190,
    ];

    pub const CVH_HUFFSYMS1: [u8; 94] = [
        0, 1, 10, 2, 11, 20, 21, 3, 12, 22, 30, 31, 4, 13, 14, 23, 32, 40, 41, 5, 6, 15, 16, 24,
        25, 33, 34, 42, 43, 50, 51, 52, 60, 61, 62, 7, 17, 18, 26, 27, 35, 36, 44, 45, 53, 54, 63,
        70, 71, 72, 80, 81, 82, 8, 9, 28, 37, 46, 55, 56, 64, 73, 83, 90, 91, 19, 29, 38, 47, 48,
        57, 65, 66, 74, 84, 92, 39, 58, 67, 75, 76, 85, 93, 49, 68, 94, 59, 77, 78, 86, 95, 69, 87,
        96,
    ];

    pub const CVH_HUFFSYMS2: [u8; 48] = [
        0, 7, 1, 8, 2, 9, 14, 15, 16, 22, 3, 10, 17, 21, 23, 4, 11, 18, 24, 28, 29, 30, 35, 5, 12,
        25, 31, 36, 37, 42, 6, 13, 19, 20, 26, 32, 38, 43, 39, 44, 27, 33, 45, 46, 34, 40, 41, 47,
    ];

    pub const CVH_HUFFSYMS3: [u16; 520] = [
        0, 1, 125, 5, 6, 25, 30, 150, 2, 7, 26, 31, 126, 130, 131, 151, 155, 156, 250, 275, 10, 35,
        36, 50, 55, 175, 180, 3, 8, 11, 12, 27, 32, 37, 56, 127, 132, 136, 152, 157, 160, 161, 176,
        181, 251, 255, 256, 276, 280, 281, 300, 305, 375, 400, 15, 16, 40, 41, 51, 60, 61, 75, 80,
        135, 162, 177, 185, 186, 200, 205, 301, 306, 405, 425, 500, 525, 4, 9, 13, 17, 20, 28, 33,
        38, 42, 52, 57, 81, 85, 128, 133, 137, 140, 141, 158, 165, 166, 182, 187, 191, 206, 210,
        257, 261, 277, 282, 285, 286, 310, 311, 325, 330, 376, 380, 401, 406, 430, 21, 29, 46, 62,
        65, 66, 76, 86, 100, 105, 142, 153, 163, 190, 201, 211, 225, 230, 252, 260, 262, 287, 302,
        307, 381, 402, 426, 431, 450, 455, 505, 550, 14, 18, 34, 43, 45, 53, 58, 67, 70, 71, 77,
        87, 138, 146, 167, 168, 171, 178, 183, 192, 207, 216, 235, 258, 265, 283, 291, 312, 315,
        316, 326, 331, 332, 335, 336, 350, 407, 410, 411, 530, 555, 22, 39, 47, 59, 63, 82, 90, 91,
        101, 106, 110, 111, 129, 134, 145, 154, 159, 170, 172, 188, 195, 196, 202, 212, 215, 226,
        231, 236, 253, 263, 266, 267, 278, 288, 290, 292, 303, 317, 337, 355, 356, 377, 382, 385,
        386, 432, 436, 451, 456, 460, 501, 506, 526, 531, 551, 68, 72, 115, 147, 164, 184, 272,
        295, 296, 297, 309, 333, 340, 360, 387, 416, 427, 435, 437, 480, 510, 532, 556, 19, 44, 54,
        83, 97, 104, 107, 143, 173, 193, 208, 237, 268, 313, 320, 327, 341, 351, 352, 378, 403,
        412, 441, 442, 457, 475, 511, 515, 527, 528, 536, 552, 23, 24, 48, 49, 64, 69, 73, 78, 79,
        84, 88, 89, 92, 93, 94, 95, 96, 98, 102, 103, 108, 109, 112, 113, 116, 117, 118, 120, 121,
        139, 144, 148, 149, 169, 174, 179, 189, 194, 197, 198, 203, 204, 209, 213, 214, 217, 218,
        219, 220, 221, 222, 223, 227, 228, 229, 232, 233, 234, 238, 240, 241, 242, 243, 245, 246,
        254, 259, 264, 269, 270, 271, 273, 279, 284, 289, 293, 294, 298, 304, 308, 314, 318, 319,
        321, 322, 323, 328, 329, 334, 338, 339, 342, 343, 345, 346, 347, 353, 357, 358, 361, 362,
        363, 365, 366, 367, 379, 383, 384, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398,
        404, 408, 409, 413, 414, 415, 417, 418, 419, 420, 421, 422, 423, 428, 429, 433, 434, 438,
        439, 440, 443, 445, 446, 447, 452, 453, 454, 458, 459, 461, 462, 463, 465, 466, 467, 468,
        470, 471, 476, 477, 478, 481, 482, 483, 485, 486, 487, 490, 491, 502, 503, 504, 507, 508,
        509, 512, 513, 516, 517, 518, 520, 521, 529, 533, 534, 535, 537, 538, 540, 541, 542, 543,
        545, 546, 553, 557, 558, 560, 561, 562, 563, 565, 566, 567, 575, 576, 577, 578, 580, 581,
        582, 583, 585, 586, 587, 590, 591, 600, 601, 605, 606,
    ];

    pub const CVH_HUFFSYMS4: [u8; 209] = [
        0, 1, 4, 16, 64, 80, 5, 17, 20, 21, 65, 68, 84, 69, 81, 85, 128, 2, 6, 8, 25, 32, 96, 100,
        144, 9, 22, 24, 36, 37, 89, 101, 132, 148, 18, 33, 66, 70, 72, 73, 82, 86, 88, 97, 129,
        133, 145, 149, 160, 164, 192, 3, 7, 10, 26, 40, 41, 104, 105, 112, 208, 12, 13, 28, 29, 48,
        52, 74, 90, 102, 116, 152, 161, 165, 19, 23, 34, 38, 83, 93, 98, 113, 134, 136, 137, 150,
        153, 193, 196, 209, 212, 42, 49, 53, 67, 71, 77, 87, 92, 117, 130, 146, 197, 11, 44, 45,
        56, 76, 106, 108, 131, 168, 169, 176, 180, 213, 224, 14, 15, 27, 30, 31, 35, 39, 43, 46,
        50, 51, 54, 55, 57, 58, 60, 61, 75, 78, 79, 91, 94, 95, 99, 103, 107, 109, 110, 114, 115,
        118, 119, 120, 121, 122, 124, 125, 135, 138, 139, 140, 141, 142, 147, 151, 154, 155, 156,
        157, 158, 162, 163, 166, 167, 170, 172, 173, 177, 178, 181, 182, 184, 185, 194, 195, 198,
        199, 200, 201, 202, 204, 205, 210, 211, 214, 215, 216, 217, 218, 220, 221, 225, 226, 228,
        229, 230, 232, 233, 240, 241, 244, 245,
    ];

    pub const CVH_HUFFSYMS5: [u8; 192] = [
        0, 1, 3, 9, 27, 81, 4, 12, 36, 82, 84, 108, 10, 13, 28, 30, 39, 90, 109, 117, 31, 37, 40,
        85, 91, 93, 111, 120, 2, 54, 94, 112, 118, 121, 162, 189, 5, 6, 18, 135, 7, 15, 21, 45, 63,
        163, 171, 11, 16, 19, 48, 57, 83, 87, 99, 144, 165, 198, 14, 29, 32, 33, 34, 42, 46, 58,
        66, 86, 88, 96, 102, 114, 126, 127, 129, 138, 166, 172, 174, 190, 192, 22, 38, 41, 43, 49,
        55, 64, 92, 100, 103, 110, 130, 136, 139, 145, 147, 148, 175, 193, 199, 201, 8, 24, 95, 97,
        115, 119, 123, 153, 180, 216, 17, 20, 23, 25, 35, 44, 47, 50, 51, 52, 56, 59, 60, 61, 65,
        67, 68, 69, 70, 72, 73, 75, 76, 89, 98, 101, 104, 105, 106, 113, 116, 122, 124, 125, 128,
        131, 132, 133, 137, 140, 141, 142, 146, 149, 150, 151, 154, 156, 157, 164, 167, 168, 169,
        173, 176, 177, 178, 181, 183, 184, 191, 194, 195, 196, 200, 202, 203, 204, 205, 207, 208,
        210, 211, 217, 219, 220, 225, 226, 228, 229,
    ];

    pub const CVH_HUFFSYMS6: [u8; 32] = [
        0, 1, 2, 4, 8, 16, 3, 5, 6, 9, 10, 12, 17, 20, 24, 18, 7, 11, 14, 19, 22, 26, 28, 13, 21,
        25, 30, 15, 27, 29, 23, 31,
    ];

    pub const CCPL_HUFFSYMS2: [u8; 3] = [1, 0, 2];
    pub const CCPL_HUFFSYMS3: [u8; 7] = [3, 2, 4, 5, 1, 0, 6];
    pub const CCPL_HUFFSYMS4: [u8; 15] = [7, 6, 8, 5, 9, 4, 10, 3, 11, 2, 12, 0, 1, 13, 14];
    pub const CCPL_HUFFSYMS5: [u8; 31] = [
        15, 14, 16, 12, 13, 17, 18, 10, 11, 19, 20, 8, 9, 21, 22, 6, 7, 23, 24, 4, 5, 25, 26, 0, 1,
        2, 3, 27, 28, 29, 30,
    ];
    pub const CCPL_HUFFSYMS6: [u8; 63] = [
        31, 30, 32, 28, 29, 33, 34, 26, 27, 35, 36, 22, 23, 24, 25, 37, 38, 39, 40, 18, 19, 20, 21,
        41, 42, 43, 44, 13, 14, 15, 16, 17, 45, 46, 47, 48, 9, 10, 11, 12, 49, 50, 51, 52, 53, 5,
        6, 7, 8, 54, 55, 56, 57, 4, 58, 3, 59, 2, 60, 61, 1, 0, 62,
    ];

    pub const CCPL_HUFFCOUNTS: [[u8; 16]; 5] = [
        [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 2, 2, 2, 2, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 2, 0, 4, 4, 4, 4, 4, 8, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 1, 4, 4, 8, 8, 9, 9, 8, 2, 2, 3, 1, 2],
    ];

    pub const CPLBAND: [usize; 51] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 12, 12, 13, 13, 14, 14, 14, 15, 15, 15, 15, 16,
        16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19,
        19, 19, 19,
    ];

    pub const CPLSCALE2: [f32; 5] = [
        1.0,
        0.953020632266998,
        0.707106769084930,
        0.302905440330505,
        0.0,
    ];

    pub const CPLSCALE3: [f32; 9] = [
        1.0,
        0.981279790401459,
        0.936997592449188,
        0.875934481620789,
        0.707106769084930,
        0.482430040836334,
        0.349335819482803,
        0.192587479948997,
        0.0,
    ];

    pub const CPLSCALE4: [f32; 17] = [
        1.0,
        0.991486728191376,
        0.973249018192291,
        0.953020632266998,
        0.930133521556854,
        0.903453230857849,
        0.870746195316315,
        0.826180458068848,
        0.707106769084930,
        0.563405573368073,
        0.491732746362686,
        0.428686618804932,
        0.367221474647522,
        0.302905440330505,
        0.229752898216248,
        0.130207896232605,
        0.0,
    ];

    pub const CPLSCALE5: [f32; 33] = [
        1.0,
        0.995926380157471,
        0.987517595291138,
        0.978726446628571,
        0.969505727291107,
        0.959797799587250,
        0.949531257152557,
        0.938616216182709,
        0.926936149597168,
        0.914336204528809,
        0.900602877140045,
        0.885426938533783,
        0.868331849575043,
        0.848510861396790,
        0.824381768703461,
        0.791833400726318,
        0.707106769084930,
        0.610737144947052,
        0.566034197807312,
        0.529177963733673,
        0.495983630418777,
        0.464778542518616,
        0.434642940759659,
        0.404955863952637,
        0.375219136476517,
        0.344963222742081,
        0.313672333955765,
        0.280692428350449,
        0.245068684220314,
        0.205169528722763,
        0.157508864998817,
        0.090170010924339,
        0.0,
    ];

    pub const CPLSCALE6: [f32; 65] = [
        1.0,
        0.998005926609039,
        0.993956744670868,
        0.989822506904602,
        0.985598564147949,
        0.981279790401459,
        0.976860702037811,
        0.972335040569305,
        0.967696130275726,
        0.962936460971832,
        0.958047747612000,
        0.953020632266998,
        0.947844684123993,
        0.942508161067963,
        0.936997592449188,
        0.931297719478607,
        0.925390899181366,
        0.919256627559662,
        0.912870943546295,
        0.906205296516418,
        0.899225592613220,
        0.891890347003937,
        0.884148240089417,
        0.875934481620789,
        0.867165684700012,
        0.857730865478516,
        0.847477376461029,
        0.836184680461884,
        0.823513329029083,
        0.808890223503113,
        0.791194140911102,
        0.767520070075989,
        0.707106769084930,
        0.641024887561798,
        0.611565053462982,
        0.587959706783295,
        0.567296981811523,
        0.548448026180267,
        0.530831515789032,
        0.514098942279816,
        0.498019754886627,
        0.482430040836334,
        0.467206478118896,
        0.452251672744751,
        0.437485188245773,
        0.422837972640991,
        0.408248275518417,
        0.393658757209778,
        0.379014074802399,
        0.364258885383606,
        0.349335819482803,
        0.334183186292648,
        0.318732559680939,
        0.302905440330505,
        0.286608695983887,
        0.269728302955627,
        0.252119421958923,
        0.233590632677078,
        0.213876649737358,
        0.192587479948997,
        0.169101938605309,
        0.142307326197624,
        0.109772264957428,
        0.063119828701019,
        0.0,
    ];
}

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct CookGains {
    now: [i32; 9],
    previous: [i32; 9],
}

#[derive(Clone)]
struct CookSubpacket {
    ch_idx: usize,
    size: usize,
    num_channels: usize,
    cookversion: u32,
    subbands: usize,
    js_subband_start: usize,
    js_vlc_bits: i32,
    samples_per_channel: usize,
    log2_numvector_size: u32,
    channel_mask: u32,
    channel_coupling: Option<VlcTable>,
    joint_stereo: bool,
    bits_per_subpacket: usize,
    bits_per_subpdiv: u32,
    total_subbands: usize,
    numvector_size: usize,

    mono_previous_buffer1: [f32; 1024],
    mono_previous_buffer2: [f32; 1024],

    gains1: CookGains,
    gains2: CookGains,
}

impl Default for CookSubpacket {
    fn default() -> Self {
        Self {
            ch_idx: 0,
            size: 0,
            num_channels: 1,
            cookversion: 0,
            subbands: 0,
            js_subband_start: 0,
            js_vlc_bits: 0,
            samples_per_channel: 0,
            log2_numvector_size: 5,
            channel_mask: 0,
            channel_coupling: None,
            joint_stereo: false,
            bits_per_subpacket: 0,
            bits_per_subpdiv: 0,
            total_subbands: 0,
            numvector_size: 0,
            mono_previous_buffer1: [0.0; 1024],
            mono_previous_buffer2: [0.0; 1024],
            gains1: CookGains::default(),
            gains2: CookGains::default(),
        }
    }
}

/// Cook / RealAudio G2 decoder (`ff_cook_decoder`).
pub struct CookDecoder {
    num_vectors: usize,
    samples_per_channel: usize,
    random_state: AVLFG,
    discarded_packets: i32,

    mdct: FullImdct,
    mlt_window: Vec<f32>,

    envelope_quant_index: Vec<VlcTable>,
    sqvh: Vec<VlcTable>,

    gain_size_factor: usize,
    gain_table: [f32; 31],
    pow2tab: [f32; 127],
    rootpow2tab: [f32; 127],

    mono_mdct_output: [f32; 2048],
    decode_buffer_1: [f32; 1024],
    decode_buffer_2: [f32; 1024],
    decode_buffer_0: [f32; 1060],

    cplscales: [&'static [f32]; 5],
    num_subpackets: usize,
    subpacket: Vec<CookSubpacket>,

    channels: usize,
    out_channel_mask: u64,
    block_align: usize,
    sample_rate: i32,
    opened: bool,
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
}

/// `build_vlc()`: expand the per-length counts into a length array and let the
/// shared `ff_vlc_init_from_lengths` build the table.
fn build_vlc(nb_bits: i32, counts: &[u8], syms: &[i32], offset: i32) -> Result<VlcTable, i32> {
    let mut lens: Vec<i8> = Vec::new();
    for (i, &count) in counts.iter().enumerate() {
        for _ in 0..count {
            lens.push((i + 1) as i8);
        }
    }
    debug_assert!(lens.len() <= MAX_COOK_VLC_ENTRIES);
    VlcTable::init_from_lengths(nb_bits, &lens, Some(&syms[..lens.len()]), offset)
}

fn u8syms(s: &[u8]) -> Vec<i32> {
    s.iter().map(|&x| i32::from(x)).collect()
}

fn u16syms(s: &[u16]) -> Vec<i32> {
    s.iter().map(|&x| i32::from(x)).collect()
}

/// `decode_bytes()`: upstream XORs 32-bit words of the alignment-adjusted
/// input with an alignment-dependent constant; the byte stream handed to the
/// bit reader is exactly `in[j] ^ {0x37,0xc5,0x11,0xf2}[j & 3]` for every
/// alignment, so this port produces it directly (the C offset is 0 here).
fn decode_bytes(inbuffer: &[u8], out: &mut [u8], bytes: usize) {
    const PATTERN: [u8; 4] = [0x37, 0xc5, 0x11, 0xf2];
    for i in 0..bytes {
        out[i] = inbuffer.get(i).copied().unwrap_or(0) ^ PATTERN[i & 3];
    }
}

/// `decode_gain_info()` (`get_unary(gb, 0, get_bits_left(gb))`).
fn decode_gain_info(gb: &mut GetBitContext, gaininfo: &mut [i32; 9]) {
    let mut n = 0;
    let len = gb.bits_left();
    while n < len && gb.get_bits1() != 0 {
        n += 1;
    }

    let mut i = 0usize;
    for _ in 0..n {
        let index = gb.get_bits(3) as usize;
        let gain = if gb.get_bits1() != 0 {
            gb.get_bits(4) as i32 - 7
        } else {
            -1
        };
        while i <= index {
            gaininfo[i] = gain;
            i += 1;
        }
    }
    while i <= 8 {
        gaininfo[i] = 0;
        i += 1;
    }
}

impl CookDecoder {
    /// Create a decoder for `AV_CODEC_ID_COOK`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            num_vectors: 0,
            samples_per_channel: 0,
            random_state: AVLFG::default(),
            discarded_packets: 0,
            mdct: FullImdct::new(2, 1.0),
            mlt_window: Vec::new(),
            envelope_quant_index: Vec::new(),
            sqvh: Vec::new(),
            gain_size_factor: 0,
            gain_table: [0.0; 31],
            pow2tab: [0.0; 127],
            rootpow2tab: [0.0; 127],
            mono_mdct_output: [0.0; 2048],
            decode_buffer_1: [0.0; 1024],
            decode_buffer_2: [0.0; 1024],
            decode_buffer_0: [0.0; 1060],
            cplscales: [
                &cookdata::CPLSCALE2,
                &cookdata::CPLSCALE3,
                &cookdata::CPLSCALE4,
                &cookdata::CPLSCALE5,
                &cookdata::CPLSCALE6,
            ],
            num_subpackets: 0,
            subpacket: Vec::new(),
            channels: 0,
            out_channel_mask: 0,
            block_align: 0,
            sample_rate: 0,
            opened: false,
            queue: std::collections::VecDeque::new(),
            flushed: false,
        }
    }

    /// `init_pow2table()`: exact powers of two (kept in the instance instead
    /// of C statics, same values).
    fn init_pow2table(&mut self) {
        let exp2_tab = [1.0f32, std::f32::consts::SQRT_2];
        let mut exp2_val = 2.0f32.powf(-63.0);
        let mut root_val = 2.0f32.powf(-32.0);
        for i in -63i32..64 {
            if i & 1 == 0 {
                root_val *= 2.0;
            }
            self.pow2tab[(63 + i) as usize] = exp2_val;
            self.rootpow2tab[(63 + i) as usize] = root_val * exp2_tab[(i & 1) as usize];
            exp2_val *= 2.0;
        }
    }

    /// `init_gain_table()`.
    fn init_gain_table(&mut self) {
        self.gain_size_factor = self.samples_per_channel / 8;
        for i in 0..31 {
            self.gain_table[i] =
                (f64::from(self.pow2tab[i + 48])).powf(1.0 / self.gain_size_factor as f64) as f32;
        }
    }

    /// `init_cook_vlc_tables()` plus `build_vlc()`.
    fn init_cook_vlc_tables(&mut self, subpackets: usize) -> Result<(), i32> {
        self.envelope_quant_index.clear();
        for i in 0..13 {
            self.envelope_quant_index.push(build_vlc(
                QUANT_VLC_BITS,
                &cookdata::ENVELOPE_QUANT_INDEX_HUFFCOUNTS[i],
                &u8syms(&cookdata::ENVELOPE_QUANT_INDEX_HUFFSYMS[i]),
                -12,
            )?);
        }

        self.sqvh.clear();
        let cvh_syms: [&[u8]; 6] = [
            &cookdata::CVH_HUFFSYMS0,
            &cookdata::CVH_HUFFSYMS1,
            &cookdata::CVH_HUFFSYMS2,
            &cookdata::CVH_HUFFSYMS4,
            &cookdata::CVH_HUFFSYMS5,
            &cookdata::CVH_HUFFSYMS6,
        ];
        for i in 0..7 {
            let syms = if i == 3 {
                u16syms(&cookdata::CVH_HUFFSYMS3)
            } else {
                u8syms(cvh_syms[if i < 3 { i } else { i - 1 }])
            };
            self.sqvh.push(build_vlc(
                cookdata::VHVCLSIZE_TAB[i],
                &cookdata::CVH_HUFFCOUNTS[i],
                &syms,
                0,
            )?);
        }

        let ccpl_syms: [&[u8]; 5] = [
            &cookdata::CCPL_HUFFSYMS2,
            &cookdata::CCPL_HUFFSYMS3,
            &cookdata::CCPL_HUFFSYMS4,
            &cookdata::CCPL_HUFFSYMS5,
            &cookdata::CCPL_HUFFSYMS6,
        ];
        for p in self.subpacket[..subpackets].iter_mut() {
            if p.joint_stereo {
                let idx = (p.js_vlc_bits - 2) as usize;
                p.channel_coupling = Some(build_vlc(
                    COUPLING_VLC_BITS,
                    &cookdata::CCPL_HUFFCOUNTS[idx],
                    &u8syms(ccpl_syms[idx]),
                    0,
                )?);
            }
        }
        Ok(())
    }

    /// `init_cook_mlt()`.
    fn init_cook_mlt(&mut self) -> Result<(), i32> {
        let mlt_size = self.samples_per_channel;
        self.mlt_window = vec![0.0f32; mlt_size];
        // ff_sine_window_init: sinf((i + 0.5) * (M_PI / (2.0 * n))).
        for i in 0..mlt_size {
            let arg = ((i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * mlt_size as f64))) as f32;
            self.mlt_window[i] = arg.sin();
        }
        for j in 0..mlt_size {
            // C: window[j] *= sqrt(2.0 / n) with sqrt computed in double and
            // the product evaluated in double, then stored to float.
            self.mlt_window[j] =
                (f64::from(self.mlt_window[j]) * (2.0 / mlt_size as f64).sqrt()) as f32;
        }
        self.mdct = FullImdct::new(mlt_size, 1.0 / 32768.0);
        Ok(())
    }

    /// `cook_decode_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = par.ch_layout.nb_channels;
        if channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.block_align >= i32::MAX / 8 {
            return Err(-22);
        }

        av_lfg_init(&mut self.random_state, 0);

        let mut gb = GetBitContext::init_get_bits(&par.extradata);
        let mut s = 0usize;
        let mut channel_mask = 0u32;
        let mut total_channels = 0i32;
        self.subpacket = vec![CookSubpacket::default(); MAX_SUBPACKETS];

        while gb.bits_left() > 0 {
            if s >= MAX_SUBPACKETS.min(par.block_align.max(0) as usize) {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            let cookversion = gb.get_bits(32);
            let samples_per_frame = gb.get_bits(16) as i32;
            let subbands = gb.get_bits(16) as usize;
            let _unused = gb.get_bits(32);
            let js_subband_start = gb.get_bits(16) as usize;
            if js_subband_start >= 51 {
                return Err(AVERROR_INVALIDDATA);
            }
            let js_vlc_bits = gb.get_bits(16) as i32;

            {
                let p = &mut self.subpacket[s];
                p.cookversion = cookversion;
                p.subbands = subbands;
                p.js_subband_start = js_subband_start;
                p.js_vlc_bits = js_vlc_bits;
                p.samples_per_channel = (samples_per_frame / channels) as usize;
                p.bits_per_subpacket = par.block_align as usize * 8;
                p.log2_numvector_size = 5;
                p.total_subbands = subbands;
                p.num_channels = 1;
                p.joint_stereo = false;
            }

            let cookversion = self.subpacket[s].cookversion;
            match cookversion {
                MONO => {
                    if channels != 1 {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }
                }
                STEREO => {
                    if channels != 1 {
                        self.subpacket[s].bits_per_subpdiv = 1;
                        self.subpacket[s].num_channels = 2;
                    }
                }
                JOINT_STEREO => {
                    if channels != 2 {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }
                    if par.extradata.len() >= 16 {
                        self.subpacket[s].total_subbands =
                            self.subpacket[s].subbands + self.subpacket[s].js_subband_start;
                        self.subpacket[s].joint_stereo = true;
                        self.subpacket[s].num_channels = 2;
                    }
                    if self.subpacket[s].samples_per_channel > 256 {
                        self.subpacket[s].log2_numvector_size = 6;
                    }
                    if self.subpacket[s].samples_per_channel > 512 {
                        self.subpacket[s].log2_numvector_size = 7;
                    }
                }
                MC_COOK => {
                    channel_mask |= {
                        let m = gb.get_bits(32);
                        self.subpacket[s].channel_mask = m;
                        m
                    };
                    if channel_mask.count_ones() > 1 {
                        self.subpacket[s].total_subbands =
                            self.subpacket[s].subbands + self.subpacket[s].js_subband_start;
                        self.subpacket[s].joint_stereo = true;
                        self.subpacket[s].num_channels = 2;
                        self.subpacket[s].samples_per_channel = (samples_per_frame >> 1) as usize;
                        if self.subpacket[s].samples_per_channel > 256 {
                            self.subpacket[s].log2_numvector_size = 6;
                        }
                        if self.subpacket[s].samples_per_channel > 512 {
                            self.subpacket[s].log2_numvector_size = 7;
                        }
                    } else {
                        self.subpacket[s].samples_per_channel = samples_per_frame as usize;
                    }
                }
                _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
            }

            if s > 1 && self.subpacket[s].samples_per_channel != self.samples_per_channel {
                return Err(AVERROR_INVALIDDATA);
            } else {
                self.samples_per_channel = self.subpacket[0].samples_per_channel;
            }

            self.subpacket[s].numvector_size = 1usize << self.subpacket[s].log2_numvector_size;

            if self.subpacket[s].total_subbands > 53 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if self.subpacket[s].joint_stereo
                && self.subpacket[s].js_subband_start > self.subpacket[s].subbands
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.subpacket[s].js_vlc_bits > 6
                || self.subpacket[s].js_vlc_bits < 2 * i32::from(self.subpacket[s].joint_stereo)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.subpacket[s].subbands > 50 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if self.subpacket[s].subbands == 0 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }

            if total_channels + self.subpacket[s].num_channels as i32 > channels {
                return Err(AVERROR_INVALIDDATA);
            }
            total_channels += self.subpacket[s].num_channels as i32;

            self.num_subpackets += 1;
            s += 1;
        }

        if channel_mask != 0 && channel_mask.count_ones() as i32 != total_channels {
            return Err(AVERROR_INVALIDDATA);
        }
        self.out_channel_mask = u64::from(channel_mask);

        if self.samples_per_channel != 256
            && self.samples_per_channel != 512
            && self.samples_per_channel != 1024
        {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        self.init_pow2table();
        self.init_gain_table();
        let n = self.num_subpackets;
        self.init_cook_vlc_tables(n)?;
        self.init_cook_mlt()?;
        self.channels = channels as usize;
        Ok(())
    }

    /// `decode_envelope()`.
    fn decode_envelope(
        &self,
        gb: &mut GetBitContext,
        p: &CookSubpacket,
        quant_index_table: &mut [i32; 102],
    ) -> Result<(), i32> {
        quant_index_table[0] = gb.get_bits(6) as i32 - 6;
        for i in 1..p.total_subbands {
            let mut vlc_index = i as i32;
            if i >= p.js_subband_start * 2 {
                vlc_index -= p.js_subband_start as i32;
            } else {
                vlc_index /= 2;
                if vlc_index < 1 {
                    vlc_index = 1;
                }
            }
            if vlc_index > 13 {
                vlc_index = 13;
            }
            let j = self.envelope_quant_index[(vlc_index - 1) as usize].get_vlc2(gb, 2);
            quant_index_table[i] = quant_index_table[i - 1] + j;
            if quant_index_table[i] > 63 || quant_index_table[i] < -63 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    /// `categorize()`.
    fn categorize(
        &self,
        gb: &GetBitContext,
        p: &CookSubpacket,
        quant_index_table: &[i32; 102],
        category: &mut [i32; 128],
        category_index: &mut [i32; 128],
    ) {
        let mut exp_index2 = [0i32; 102];
        let mut exp_index1 = [0i32; 102];
        let mut tmp_categorize_array = [0i32; 128 * 2];
        let mut tmp_categorize_array1_idx = p.numvector_size;
        let mut tmp_categorize_array2_idx = p.numvector_size;

        let mut bits_left = p.bits_per_subpacket as i32 - gb.get_bits_count();
        if bits_left > self.samples_per_channel as i32 {
            bits_left = self.samples_per_channel as i32
                + ((bits_left - self.samples_per_channel as i32) * 5) / 8;
        }

        let mut bias = -32;

        /* Estimate bias. */
        let mut i = 32;
        while i > 0 {
            let mut num_bits = 0i32;
            let mut index = 0usize;
            for _ in (0..p.total_subbands).rev() {
                let exp_idx = av_clip_uintp2((i - quant_index_table[index] + bias) / 2, 3);
                index += 1;
                num_bits += cookdata::EXPBITS_TAB[exp_idx as usize];
            }
            if num_bits >= bits_left - 32 {
                bias += i;
            }
            i /= 2;
        }

        /* Calculate total number of bits. */
        let mut num_bits = 0i32;
        for i in 0..p.total_subbands {
            let exp_idx = av_clip_uintp2((bias - quant_index_table[i]) / 2, 3);
            num_bits += cookdata::EXPBITS_TAB[exp_idx as usize];
            exp_index1[i] = exp_idx as i32;
            exp_index2[i] = exp_idx as i32;
        }
        let mut tmpbias1 = num_bits;
        let mut tmpbias2 = num_bits;

        for _ in 1..p.numvector_size {
            if tmpbias1 + tmpbias2 > 2 * bits_left {
                let mut max = -999999;
                let mut index: i32 = -1;
                for i in 0..p.total_subbands {
                    if exp_index1[i] < 7 {
                        let v = (-2 * exp_index1[i]) - quant_index_table[i] + bias;
                        if v >= max {
                            max = v;
                            index = i as i32;
                        }
                    }
                }
                if index == -1 {
                    break;
                }
                tmp_categorize_array[tmp_categorize_array1_idx] = index;
                tmp_categorize_array1_idx += 1;
                tmpbias1 -= cookdata::EXPBITS_TAB[exp_index1[index as usize] as usize]
                    - cookdata::EXPBITS_TAB[exp_index1[index as usize] as usize + 1];
                exp_index1[index as usize] += 1;
            } else {
                let mut min = 999999;
                let mut index: i32 = -1;
                for i in 0..p.total_subbands {
                    if exp_index2[i] > 0 {
                        let v = (-2 * exp_index2[i]) - quant_index_table[i] + bias;
                        if v < min {
                            min = v;
                            index = i as i32;
                        }
                    }
                }
                if index == -1 {
                    break;
                }
                tmp_categorize_array2_idx -= 1;
                tmp_categorize_array[tmp_categorize_array2_idx] = index;
                tmpbias2 -= cookdata::EXPBITS_TAB[exp_index2[index as usize] as usize]
                    - cookdata::EXPBITS_TAB[exp_index2[index as usize] as usize - 1];
                exp_index2[index as usize] -= 1;
            }
        }

        for i in 0..p.total_subbands {
            category[i] = exp_index2[i];
        }

        for i in 0..p.numvector_size - 1 {
            category_index[i] = tmp_categorize_array[tmp_categorize_array2_idx];
            tmp_categorize_array2_idx += 1;
        }
    }

    /// `expand_category()`.
    fn expand_category(&self, category: &mut [i32; 128], category_index: &[i32; 128]) {
        for i in 0..self.num_vectors {
            let idx = category_index[i] as usize;
            category[idx] += 1;
            if category[idx] as usize >= cookdata::DITHER_TAB.len() {
                category[idx] -= 1;
            }
        }
    }

    /// `scalar_dequant_float()`.
    fn scalar_dequant(
        &mut self,
        index: usize,
        quant_index: i32,
        subband_coef_index: &[i32; SUBBAND_SIZE],
        subband_coef_sign: &[i32; SUBBAND_SIZE],
        mlt_p: &mut [f32],
    ) {
        for i in 0..SUBBAND_SIZE {
            let mut f1;
            if subband_coef_index[i] != 0 {
                f1 = cookdata::QUANT_CENTROID_TAB[index][subband_coef_index[i] as usize];
                if subband_coef_sign[i] != 0 {
                    f1 = -f1;
                }
            } else {
                /* noise coding if subband_coef_index[i] == 0 */
                f1 = cookdata::DITHER_TAB[index];
                if av_lfg_get(&mut self.random_state) < 0x80000000 {
                    f1 = -f1;
                }
            }
            mlt_p[i] = f1 * self.rootpow2tab[(quant_index + 63) as usize];
        }
    }

    /// `unpack_SQVH()`.
    fn unpack_sqvh(
        &self,
        gb: &mut GetBitContext,
        p: &CookSubpacket,
        category: usize,
        subband_coef_index: &mut [i32; SUBBAND_SIZE],
        subband_coef_sign: &mut [i32; SUBBAND_SIZE],
    ) -> i32 {
        let vd = cookdata::VD_TAB[category] as usize;
        let mut result = 0i32;
        for i in 0..cookdata::VPR_TAB[category] as usize {
            let mut vlc = self.sqvh[category].get_vlc2(gb, 3);
            if p.bits_per_subpacket < gb.get_bits_count() as usize {
                vlc = 0;
                result = 1;
            }
            for j in (0..vd).rev() {
                let tmp = (vlc * cookdata::INVRADIX_TAB[category]) / 0x100000;
                subband_coef_index[vd * i + j] = vlc - tmp * (cookdata::KMAX_TAB[category] + 1);
                vlc = tmp;
            }
            for j in 0..vd {
                if subband_coef_index[i * vd + j] != 0 {
                    if (gb.get_bits_count() as usize) < p.bits_per_subpacket {
                        subband_coef_sign[i * vd + j] = gb.get_bits1() as i32;
                    } else {
                        result = 1;
                        subband_coef_sign[i * vd + j] = 0;
                    }
                } else {
                    subband_coef_sign[i * vd + j] = 0;
                }
            }
        }
        result
    }

    /// `decode_vectors()`.
    fn decode_vectors(
        &mut self,
        gb: &mut GetBitContext,
        p: &CookSubpacket,
        category: &mut [i32; 128],
        quant_index_table: &[i32; 102],
        mlt_buffer: &mut [f32],
    ) {
        let mut subband_coef_index = [0i32; SUBBAND_SIZE];
        let mut subband_coef_sign = [0i32; SUBBAND_SIZE];

        for band in 0..p.total_subbands {
            let mut index = category[band];
            if category[band] < 7 {
                if self.unpack_sqvh(
                    gb,
                    p,
                    category[band] as usize,
                    &mut subband_coef_index,
                    &mut subband_coef_sign,
                ) != 0
                {
                    index = 7;
                    for j in 0..p.total_subbands {
                        category[band + j] = 7;
                    }
                }
            }
            if index >= 7 {
                subband_coef_index = [0i32; SUBBAND_SIZE];
                subband_coef_sign = [0i32; SUBBAND_SIZE];
            }
            let start = band * SUBBAND_SIZE;
            let idx = index as usize;
            self.scalar_dequant(
                idx,
                quant_index_table[band],
                &subband_coef_index,
                &subband_coef_sign,
                &mut mlt_buffer[start..start + SUBBAND_SIZE],
            );
        }
    }

    /// `mono_decode()`.
    fn mono_decode(
        &mut self,
        gb: &mut GetBitContext,
        p: &CookSubpacket,
        mlt_buffer: &mut [f32],
    ) -> Result<(), i32> {
        let mut category_index = [0i32; 128];
        let mut category = [0i32; 128];
        let mut quant_index_table = [0i32; 102];

        self.decode_envelope(gb, p, &mut quant_index_table)?;
        self.num_vectors = gb.get_bits(p.log2_numvector_size as i32) as usize;
        self.categorize(
            gb,
            p,
            &quant_index_table,
            &mut category,
            &mut category_index,
        );
        self.expand_category(&mut category, &category_index);
        for i in 0..p.total_subbands {
            if category[i] > 7 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.decode_vectors(gb, p, &mut category, &quant_index_table, mlt_buffer);
        Ok(())
    }

    /// `decouple_info()`.
    fn decouple_info(
        &self,
        gb: &mut GetBitContext,
        p: &CookSubpacket,
        decouple_tab: &mut [i32; SUBBAND_SIZE],
    ) -> Result<(), i32> {
        let vlc = gb.get_bits1();
        let start = cookdata::CPLBAND[p.js_subband_start];
        let end = cookdata::CPLBAND[p.subbands - 1];
        if start > end {
            return Ok(());
        }
        let length = end - start + 1;

        if vlc != 0 {
            let cc = p.channel_coupling.as_ref().ok_or(AVERROR_INVALIDDATA)?;
            for i in 0..length {
                decouple_tab[start + i] = cc.get_vlc2(gb, 3);
            }
        } else {
            for i in 0..length {
                let v = gb.get_bits(p.js_vlc_bits) as i32;
                if v == (1 << p.js_vlc_bits) - 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                decouple_tab[start + i] = v;
            }
        }
        Ok(())
    }

    /// `joint_decode()`.
    fn joint_decode(
        &mut self,
        gb: &mut GetBitContext,
        p: &CookSubpacket,
        mlt_buffer_left: &mut [f32],
        mlt_buffer_right: &mut [f32],
    ) -> Result<(), i32> {
        let mut decouple_tab = [0i32; SUBBAND_SIZE];

        self.decode_buffer_0 = [0.0; 1060];
        for v in mlt_buffer_left.iter_mut().take(1024) {
            *v = 0.0;
        }
        for v in mlt_buffer_right.iter_mut().take(1024) {
            *v = 0.0;
        }

        self.decouple_info(gb, p, &mut decouple_tab)?;

        // mono_decode writes into decode_buffer_0 (up to 53 subbands).
        let mut db0 = self.decode_buffer_0;
        self.mono_decode(gb, p, &mut db0)?;
        self.decode_buffer_0 = db0;
        let decode_buffer = &self.decode_buffer_0;

        for i in 0..p.js_subband_start {
            for j in 0..SUBBAND_SIZE {
                mlt_buffer_left[i * 20 + j] = decode_buffer[i * 40 + j];
                mlt_buffer_right[i * 20 + j] = decode_buffer[i * 40 + 20 + j];
            }
        }

        let mut idx = (1 << p.js_vlc_bits) - 1;
        for i in p.js_subband_start..p.subbands {
            let cpl_tmp = cookdata::CPLBAND[i];
            idx -= decouple_tab[cpl_tmp];
            let cplscale = self.cplscales[(p.js_vlc_bits - 2) as usize];
            let f1 = cplscale[(decouple_tab[cpl_tmp] + 1) as usize];
            let f2 = cplscale[idx as usize];
            // decouple_float
            for j in 0..SUBBAND_SIZE {
                let tmp_idx = ((p.js_subband_start + i) * SUBBAND_SIZE) + j;
                mlt_buffer_left[SUBBAND_SIZE * i + j] = f1 * decode_buffer[tmp_idx];
                mlt_buffer_right[SUBBAND_SIZE * i + j] = f2 * decode_buffer[tmp_idx];
            }
            idx = (1 << p.js_vlc_bits) - 1;
        }
        Ok(())
    }

    /// `imlt_window_float()`.
    fn imlt_window(&self, inbuffer: &mut [f32], gains_ptr: &CookGains, previous_buffer: &[f32]) {
        let fc = self.pow2tab[(gains_ptr.previous[0] + 63) as usize];
        let n = self.samples_per_channel;
        for i in 0..n {
            inbuffer[i] = inbuffer[i] * fc * self.mlt_window[i]
                - previous_buffer[i] * self.mlt_window[n - 1 - i];
        }
    }

    /// `interpolate_float()`.
    fn interpolate(&self, buffer: &mut [f32], gain_index: i32, gain_index_next: i32) {
        let mut fc1 = self.pow2tab[(gain_index + 63) as usize];
        if gain_index == gain_index_next {
            for i in 0..self.gain_size_factor {
                buffer[i] *= fc1;
            }
        } else {
            let fc2 = self.gain_table[(15 + (gain_index_next - gain_index)) as usize];
            for i in 0..self.gain_size_factor {
                buffer[i] *= fc1;
                fc1 *= fc2;
            }
        }
    }

    /// `imlt_gain()`.
    fn imlt_gain(
        &mut self,
        inbuffer: &mut [f32],
        gains_ptr: &CookGains,
        previous_buffer: &mut [f32],
    ) {
        let n = self.samples_per_channel;
        let mut out = [0f32; 2048];
        self.mdct.imdct(&mut out, inbuffer);

        {
            let (buffer0, buffer1) = out.split_at_mut(n);
            self.imlt_window(buffer1, gains_ptr, previous_buffer);

            for i in 0..8 {
                if gains_ptr.now[i] != 0 || gains_ptr.now[i + 1] != 0 {
                    let start = self.gain_size_factor * i;
                    self.interpolate(
                        &mut buffer1[start..],
                        gains_ptr.now[i],
                        gains_ptr.now[i + 1],
                    );
                }
            }

            previous_buffer[..n].copy_from_slice(&buffer0[..n]);
        }
        self.mono_mdct_output = out;
    }

    /// `saturate_output_float()`.
    fn saturate_output(&self, out: &mut [f32]) {
        let n = self.samples_per_channel;
        let len = (n + 7) & !7;
        vector_clipf(out, &self.mono_mdct_output[n..], len, -1.0f32, 1.0f32);
    }

    /// `decode_subpacket()`. Output planes are `outbuffer[ch_idx]`.
    ///
    /// The subpacket is moved into a local (the C code mutates
    /// `q->subpacket[i]` while reading `q->gb` and the shared tables) and
    /// written back afterwards.
    fn decode_subpacket(
        &mut self,
        p_idx: usize,
        inbuffer: &[u8],
        outbuffer: &mut [Vec<f32>],
        out_len: usize,
    ) -> Result<(), i32> {
        let mut p = self.subpacket[p_idx].clone();
        let sub_packet_size = p.size;
        self.decode_buffer_1 = [0.0; 1024];

        let bytes = p.bits_per_subpacket / 8;
        let mut decoded = vec![0u8; bytes + 8];
        decode_bytes(inbuffer, &mut decoded, bytes);
        let mut gb = GetBitContext::init_get_bits(&decoded[..bytes]);

        // decode_bytes_and_gain for gains1
        decode_gain_info(&mut gb, &mut p.gains1.now);
        std::mem::swap(&mut p.gains1.now, &mut p.gains1.previous);

        if p.joint_stereo {
            let mut left = self.decode_buffer_1;
            let mut right = self.decode_buffer_2;
            self.joint_decode(&mut gb, &p, &mut left, &mut right)?;
            self.decode_buffer_1 = left;
            self.decode_buffer_2 = right;
        } else {
            let mut buf = self.decode_buffer_1;
            self.mono_decode(&mut gb, &p, &mut buf)?;
            self.decode_buffer_1 = buf;

            if p.num_channels == 2 {
                let mut decoded2 = vec![0u8; bytes + 8];
                let second = inbuffer.get(sub_packet_size / 2..).unwrap_or(&[]);
                decode_bytes(second, &mut decoded2, bytes);
                gb = GetBitContext::init_get_bits(&decoded2[..bytes]);
                decode_gain_info(&mut gb, &mut p.gains2.now);
                std::mem::swap(&mut p.gains2.now, &mut p.gains2.previous);
                let mut buf2 = self.decode_buffer_2;
                self.mono_decode(&mut gb, &p, &mut buf2)?;
                self.decode_buffer_2 = buf2;
            }
        }
        self.subpacket[p_idx] = p;

        let ch_idx = self.subpacket[p_idx].ch_idx;
        {
            let gains = self.subpacket[p_idx].gains1;
            let mut prev = self.subpacket[p_idx].mono_previous_buffer1;
            let mut buf = self.decode_buffer_1;
            self.imlt_gain(&mut buf, &gains, &mut prev);
            self.subpacket[p_idx].mono_previous_buffer1 = prev;
            let mut out = std::mem::take(&mut outbuffer[ch_idx]);
            out.resize(out_len, 0.0);
            self.saturate_output(&mut out);
            outbuffer[ch_idx] = out;
        }

        if self.subpacket[p_idx].num_channels == 2 {
            let gains = if self.subpacket[p_idx].joint_stereo {
                self.subpacket[p_idx].gains1
            } else {
                self.subpacket[p_idx].gains2
            };
            let mut prev = self.subpacket[p_idx].mono_previous_buffer2;
            let mut buf = self.decode_buffer_2;
            self.imlt_gain(&mut buf, &gains, &mut prev);
            self.subpacket[p_idx].mono_previous_buffer2 = prev;
            let mut out = std::mem::take(&mut outbuffer[ch_idx + 1]);
            out.resize(out_len, 0.0);
            self.saturate_output(&mut out);
            outbuffer[ch_idx + 1] = out;
        }
        Ok(())
    }

    /// `cook_decode_frame()`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let block_align = self.block_align;
        if data.len() < block_align {
            return Ok(None);
        }

        self.subpacket[0].size = block_align;
        for i in 1..self.num_subpackets {
            self.subpacket[i].size = 2 * data[block_align - self.num_subpackets + i] as usize;
            let sz = self.subpacket[i].size + 1;
            if self.subpacket[0].size < sz {
                return Err(AVERROR_INVALIDDATA);
            }
            self.subpacket[0].size -= sz;
        }

        let channels = self.channels;
        let samples = self.samples_per_channel;
        let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
        let mut offset = 0usize;
        let mut chidx = 0usize;
        for i in 0..self.num_subpackets {
            self.subpacket[i].bits_per_subpacket =
                (self.subpacket[i].size * 8) >> self.subpacket[i].bits_per_subpdiv;
            self.subpacket[i].ch_idx = chidx;
            let end = (offset + self.subpacket[i].size).min(data.len());
            self.decode_subpacket(i, &data[offset..end], &mut planes, samples)?;
            offset += self.subpacket[i].size;
            chidx += self.subpacket[i].num_channels;
        }

        if self.discarded_packets < 2 {
            self.discarded_packets += 1;
            return Ok(None);
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = samples as i32;
        frame.channels = channels as i32;
        frame.time_base = rustmpeg_util::AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = if self.out_channel_mask != 0 {
            self.out_channel_mask
        } else if channels == 1 {
            0x4
        } else {
            0x3
        };
        for (i, plane) in planes.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|x| x.to_le_bytes()).collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(Some(frame))
    }
}

impl Default for CookDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for CookDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.block_align = par.block_align.max(0) as usize;
        self.sample_rate = par.sample_rate;
        self.init(par)?;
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
                let data = pkt.data();
                let ba = self.block_align;
                if ba == 0 {
                    return Ok(());
                }
                let mut off = 0usize;
                while off + ba <= data.len() {
                    if let Some(frame) = self.decode_frame(&data[off..off + ba])? {
                        self.queue.push_back(frame);
                    }
                    off += ba;
                }
                // A trailing short block is consumed without a frame in C.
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_COOK
    }

    fn name(&self) -> &'static str {
        "cook"
    }
}
