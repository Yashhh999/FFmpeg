//! DV (Digital Video) decoder - port of `libavcodec/dvdec.c` together with
//! the shared pieces of `dv.c`, `dv_profile.c` and `dvdata.c`
//! (release/9.1).
//!
//! Supported: the standard-definition profiles (DV 25 Mbps 4:1:1 NTSC,
//! 4:2:0/4:1:1 PAL, DVCPRO 50 4:2:2). The DVCPRO HD profiles (100 Mbps,
//! 720p/1080i) are detected but declined with [`AVERROR_PATCHWELCOME`]:
//! their last-row field reconstruction uses in-place 16-bit IDCT paths
//! that are not ported.
//!
//! Frame layout follows the C decoder exactly (video segment pass 1/2/3
//! with partial VLC bit buffers); the raster writes use a padded stride so
//! that the edge-block over-writes the C decoder performs into frame
//! padding never touch visible pixels.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

/// Clamped 8-bit result of `av_clip_uint8`.
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

const NB_DV_VLC: usize = 409;
const DV_PROFILE_BYTES: usize = 6 * 80;
const DV_IWEIGHT_BITS: i32 = 14;

// ---------------------------------------------------------------- tables
// Extracted verbatim from libavcodec/dvdata.c (release/9.1).

pub const DV_VLC_LEN: [u8; 409] = [
    2, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
    7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11,
    11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15,
];

pub const DV_VLC_RUN: [u8; 409] = [
    0, 0, 127, 1, 0, 0, 2, 1, 0, 0, 3, 4, 0, 0, 5, 6,
    2, 1, 1, 0, 0, 0, 7, 8, 9, 10, 3, 4, 2, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 11, 12, 13, 14, 5, 6, 3, 4, 2, 2,
    1, 0, 0, 0, 0, 0, 5, 3, 3, 2, 1, 1, 1, 0, 1, 6,
    4, 3, 1, 1, 1, 2, 3, 4, 5, 7, 8, 9, 10, 7, 8, 4,
    3, 2, 2, 2, 2, 2, 1, 1, 1, 0, 1, 2, 3, 4, 5, 6,
    7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0,
];

pub const DV_VLC_LEVEL: [u8; 409] = [
    1, 2, 0, 1, 3, 4, 1, 2, 5, 6, 1, 1, 7, 8, 1, 1,
    2, 3, 4, 9, 10, 11, 1, 1, 1, 1, 2, 2, 3, 5, 6, 7,
    12, 13, 14, 15, 16, 17, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5,
    8, 18, 19, 20, 21, 22, 3, 4, 5, 6, 9, 10, 11, 0, 0, 3,
    4, 6, 12, 13, 14, 0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 5,
    7, 7, 8, 9, 10, 11, 15, 16, 17, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6,
    7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70,
    71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86,
    87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
    103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134,
    135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150,
    151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166,
    167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182,
    183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198,
    199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214,
    215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230,
    231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246,
    247, 248, 249, 250, 251, 252, 253, 254, 255,
];

pub const DV_ZIGZAG248_DIRECT: [u8; 64] = [
    0, 8, 1, 9, 16, 24, 2, 10,
    17, 25, 32, 40, 48, 56, 33, 41,
    18, 26, 3, 11, 4, 12, 19, 27,
    34, 42, 49, 57, 50, 58, 35, 43,
    20, 28, 5, 13, 6, 14, 21, 29,
    36, 44, 51, 59, 52, 60, 37, 45,
    22, 30, 7, 15, 23, 31, 38, 46,
    53, 61, 54, 62, 39, 47, 55, 63,
];

pub const DV_QUANT_SHIFTS: [[u8; 4]; 22] = [
    [3, 3, 4, 4],
    [3, 3, 4, 4],
    [2, 3, 3, 4],
    [2, 3, 3, 4],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
    [1, 2, 2, 3],
    [1, 2, 2, 3],
    [1, 1, 2, 2],
    [1, 1, 2, 2],
    [0, 1, 1, 2],
    [0, 1, 1, 2],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
];

pub const DV_QUANT_OFFSET: [u8; 4] = [6, 3, 0, 1];

pub const FF_ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

// DV inverse weighting tables from dvdec.c.
const DV_IWEIGHT_88: [u16; 64] = [
    32768, 16705, 16705, 17734, 17032, 17734, 18205, 18081, 18081, 18205, 18725, 18562, 19195,
    18562, 18725, 19266, 19091, 19705, 19705, 19091, 19266, 21407, 19643, 20267, 20228, 20267,
    19643, 21407, 22725, 21826, 20853, 20806, 20806, 20853, 21826, 22725, 23170, 23170, 21407,
    21400, 21407, 23170, 23170, 24598, 23786, 22018, 22018, 23786, 24598, 25251, 24465, 22654,
    24465, 25251, 25972, 25172, 25172, 25972, 26722, 27969, 26722, 29692, 29692, 31521,
];
const DV_IWEIGHT_248: [u16; 64] = [
    32768, 16384, 16705, 16705, 17734, 17734, 17734, 17734, 18081, 18081, 18725, 18725, 21407,
    21407, 19091, 19091, 19195, 19195, 18205, 18205, 18725, 18725, 19705, 19705, 20267, 20267,
    21826, 21826, 23170, 23170, 20806, 20806, 20267, 20267, 19266, 19266, 21407, 21407, 20853,
    20853, 21400, 21400, 23786, 23786, 24465, 24465, 22018, 22018, 23170, 23170, 22725, 22725,
    24598, 24598, 24465, 24465, 25172, 25172, 27969, 27969, 25972, 25972, 29692, 29692,
];
const DV_IWEIGHT_1080_Y: [u16; 64] = [
    128, 16, 16, 17, 17, 17, 18, 18, 18, 18, 18, 18, 19, 18, 18, 19, 19, 19, 19, 19, 19, 42, 38,
    40, 40, 40, 38, 42, 44, 43, 41, 41, 41, 41, 43, 44, 45, 45, 42, 42, 42, 45, 45, 48, 46, 43,
    43, 46, 48, 49, 48, 44, 48, 49, 101, 98, 98, 101, 104, 109, 104, 116, 116, 123,
];
const DV_IWEIGHT_1080_C: [u16; 64] = [
    128, 16, 16, 17, 17, 17, 25, 25, 25, 25, 26, 25, 26, 25, 26, 26, 26, 27, 27, 26, 26, 42, 38,
    40, 40, 40, 38, 42, 44, 43, 41, 41, 41, 41, 43, 44, 91, 91, 84, 84, 84, 91, 91, 96, 93, 86,
    86, 93, 96, 197, 191, 177, 191, 197, 203, 197, 197, 203, 209, 219, 209, 232, 232, 246,
];
const DV_IWEIGHT_720_Y: [u16; 64] = [
    128, 16, 16, 17, 17, 17, 18, 18, 18, 18, 18, 18, 19, 18, 18, 19, 19, 19, 19, 19, 19, 42, 38,
    40, 40, 40, 38, 42, 44, 43, 41, 41, 41, 41, 43, 44, 68, 68, 63, 63, 63, 68, 68, 96, 92, 86,
    86, 92, 96, 98, 96, 88, 96, 98, 202, 196, 196, 202, 208, 218, 208, 232, 232, 246,
];
const DV_IWEIGHT_720_C: [u16; 64] = [
    128, 24, 24, 26, 26, 26, 36, 36, 36, 36, 36, 36, 38, 36, 36, 38, 38, 38, 38, 38, 38, 84, 76,
    80, 80, 80, 76, 84, 88, 86, 82, 82, 82, 82, 86, 88, 182, 182, 168, 168, 168, 182, 182, 192,
    186, 192, 172, 186, 192, 394, 382, 354, 382, 394, 406, 394, 394, 406, 418, 438, 418, 464,
    464, 492,
];

// -------------------------------------------------------------- profiles

/// `AVDVProfile` reduced to the video fields (the audio mapping fields
/// are unused by the video decoder).
#[derive(Clone, Copy)]
pub struct DvProfile {
    pub dsf: i32,
    pub video_stype: i32,
    pub frame_size: i32,
    pub difseg_size: i32,
    pub n_difchan: i32,
    pub height: i32,
    pub width: i32,
    pub pix_fmt: i32,
    pub bpm: i32,
    pub block_sizes: [u8; 8],
}

const BLOCK_SIZES_DV2550: [u8; 8] = [112, 112, 112, 112, 80, 80, 0, 0];
const BLOCK_SIZES_DV100: [u8; 8] = [80, 80, 80, 80, 80, 80, 64, 64];

const fn prof(
    dsf: i32,
    video_stype: i32,
    frame_size: i32,
    difseg_size: i32,
    n_difchan: i32,
    height: i32,
    width: i32,
    pix_fmt: i32,
    bpm: i32,
    block_sizes: [u8; 8],
) -> DvProfile {
    DvProfile {
        dsf,
        video_stype,
        frame_size,
        difseg_size,
        n_difchan,
        height,
        width,
        pix_fmt,
        bpm,
        block_sizes,
    }
}

/// `dv_profiles[]` (video fields), same order as upstream.
static DV_PROFILES: [DvProfile; 10] = [
    prof(0, 0x00, 120000, 10, 1, 480, 720, AV_PIX_FMT_YUV411P, 6, BLOCK_SIZES_DV2550),
    prof(1, 0x00, 144000, 12, 1, 576, 720, AV_PIX_FMT_YUV420P, 6, BLOCK_SIZES_DV2550),
    prof(1, 0x00, 144000, 12, 1, 576, 720, AV_PIX_FMT_YUV411P, 6, BLOCK_SIZES_DV2550),
    prof(0, 0x04, 240000, 10, 2, 480, 720, AV_PIX_FMT_YUV422P, 6, BLOCK_SIZES_DV2550),
    prof(1, 0x04, 288000, 12, 2, 576, 720, AV_PIX_FMT_YUV422P, 6, BLOCK_SIZES_DV2550),
    prof(0, 0x14, 480000, 10, 4, 1080, 1280, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(1, 0x14, 576000, 12, 4, 1080, 1440, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(0, 0x18, 240000, 10, 2, 720, 960, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(1, 0x18, 288000, 12, 2, 720, 960, AV_PIX_FMT_YUV422P, 8, BLOCK_SIZES_DV100),
    prof(1, 0x01, 144000, 12, 1, 576, 720, AV_PIX_FMT_YUV420P, 6, BLOCK_SIZES_DV2550),
];

impl DvProfile {
    fn is_hd(&self) -> bool {
        self.video_stype & 0x10 != 0
    }
    fn is_1080i50(&self) -> bool {
        self.video_stype == 0x14 && self.dsf == 1
    }
    fn is_720p50(&self) -> bool {
        self.video_stype == 0x18 && self.dsf == 1
    }
}

/// `ff_dv_frame_profile(codec, sys, frame, buf_size)`.
fn frame_profile(
    codec_tag: u32,
    coded_width: i32,
    coded_height: i32,
    sys: Option<&'static DvProfile>,
    frame: &[u8],
    buf_size: usize,
) -> Option<&'static DvProfile> {
    if buf_size < DV_PROFILE_BYTES {
        return None;
    }
    let dsf = i32::from((frame[3] & 0x80) >> 7);
    let stype = i32::from(frame[80 * 5 + 48 + 3] & 0x1f);
    let pal = i32::from((frame[80 * 5 + 48 + 3] & 0x20) != 0);

    // 576i50 25Mbps 4:1:1 is a special case
    if (dsf == 1 && stype == 0 && frame[4] & 0x07 != 0)
        || (stype == 31
            && codec_tag == u32::from_le_bytes(*b"SL25")
            && coded_width == 720
            && coded_height == 576)
    {
        return Some(&DV_PROFILES[2]);
    }

    // hack for trac issues #8333 and #2177, PAL DV files with dsf flag 0
    if dsf == 0 && pal == 1 && stype == DV_PROFILES[1].video_stype && buf_size == DV_PROFILES[1].frame_size as usize {
        return Some(&DV_PROFILES[1]);
    }

    for p in &DV_PROFILES {
        if dsf == p.dsf && stype == p.video_stype {
            return Some(p);
        }
    }

    // check if old sys matches and assumes corrupted input
    if let Some(s) = sys {
        if buf_size == s.frame_size as usize {
            return Some(s);
        }
    }

    // hack for trac issue #217, dv files created with QuickTime 3
    if (frame[3] & 0x7f) == 0x3f && frame[80 * 5 + 48 + 3] == 0xff {
        return Some(&DV_PROFILES[dsf as usize]);
    }

    None
}

// ------------------------------------------------------------- work chunks

#[derive(Clone, Copy, Default)]
struct WorkChunk {
    buf_offset: u16,
    mb_coordinates: [u16; 5],
}

fn calc_mb_coordinates(d: &DvProfile, chan: i32, seq: i32, slot: i32, tbl: &mut [u16; 5]) {
    const OFF: [u8; 5] = [2, 6, 8, 0, 4];
    const SHUF1: [u8; 5] = [36, 18, 54, 0, 72];
    const SHUF2: [u8; 5] = [24, 12, 36, 0, 48];
    const SHUF3: [u8; 5] = [18, 9, 27, 0, 36];
    const L_START: [u8; 10] = [0, 4, 9, 13, 18, 22, 27, 31, 36, 40];
    const L_START_SHUFFLED: [u8; 5] = [9, 4, 13, 0, 18];
    const SERPENT1: [u8; 27] = [
        0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2,
    ];
    const SERPENT2: [u8; 30] = [
        0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5,
    ];
    const REMAP: [[u8; 2]; 64] = [
        [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 2], [0, 3],
        [10, 0], [10, 1], [10, 2], [10, 3], [20, 0], [20, 1], [20, 2], [20, 3],
        [30, 0], [30, 1], [30, 2], [30, 3], [40, 0], [40, 1], [40, 2], [40, 3],
        [50, 0], [50, 1], [50, 2], [50, 3], [60, 0], [60, 1], [60, 2], [60, 3],
        [70, 0], [70, 1], [70, 2], [70, 3], [0, 64], [0, 65], [0, 66],
        [10, 64], [10, 65], [10, 66], [20, 64], [20, 65], [20, 66],
        [30, 64], [30, 65], [30, 66], [40, 64], [40, 65], [40, 66],
        [50, 64], [50, 65], [50, 66], [60, 64], [60, 65], [60, 66],
        [70, 64], [70, 65], [70, 66], [0, 67], [20, 67], [40, 67], [60, 67],
    ];

    for m in 0..5usize {
        let mut x: i32;
        let mut y: i32;
        match d.width {
            1440 => {
                let blk = (chan * 11 + seq) * 27 + slot;
                if chan == 0 && seq == 11 {
                    x = m as i32 * 27 + slot;
                    if x < 90 {
                        y = 0;
                    } else {
                        x = (x - 90) * 2;
                        y = 67;
                    }
                } else {
                    let i = (4 * chan + blk + i32::from(OFF[m])) % 11;
                    let k = (blk / 11) % 27;
                    x = i32::from(SHUF1[m]) + (chan & 1) * 9 + k % 9;
                    y = (i * 3 + k / 9) * 2 + (chan >> 1) + 1;
                }
                tbl[m] = ((x << 1) | (y << 9)) as u16;
            }
            1280 => {
                let blk = (chan * 10 + seq) * 27 + slot;
                let i = (4 * chan + (seq / 5) + 2 * blk + i32::from(OFF[m])) % 10;
                let k = (blk / 5) % 27;
                x = i32::from(SHUF1[m]) + (chan & 1) * 9 + k % 9;
                y = (i * 3 + k / 9) * 2 + (chan >> 1) + 4;
                if x >= 80 {
                    x = i32::from(REMAP[y as usize][0]) + ((x - 80) << i32::from(y > 59));
                    y = i32::from(REMAP[y as usize][1]);
                }
                tbl[m] = ((x << 1) | (y << 9)) as u16;
            }
            960 => {
                let blk = (chan * 10 + seq) * 27 + slot;
                let i = (4 * chan + (seq / 5) + 2 * blk + i32::from(OFF[m])) % 10;
                let k = (blk / 5) % 27 + (i & 1) * 3;
                x = i32::from(SHUF2[m]) + k % 6 + 6 * (chan & 1);
                y = i32::from(L_START[i as usize]) + k / 6 + 45 * (chan >> 1);
                tbl[m] = ((x << 1) | (y << 9)) as u16;
            }
            720 => {
                match d.pix_fmt {
                    AV_PIX_FMT_YUV422P => {
                        x = i32::from(SHUF3[m]) + slot / 3;
                        y = i32::from(SERPENT1[slot as usize])
                            + ((((seq + i32::from(OFF[m])) % d.difseg_size) << 1) + chan) * 3;
                        tbl[m] = ((x << 1) | (y << 8)) as u16;
                    }
                    AV_PIX_FMT_YUV420P => {
                        x = i32::from(SHUF3[m]) + slot / 3;
                        y = i32::from(SERPENT1[slot as usize])
                            + ((seq + i32::from(OFF[m])) % d.difseg_size) * 3;
                        tbl[m] = ((x << 1) | (y << 9)) as u16;
                    }
                    AV_PIX_FMT_YUV411P => {
                        let i = (seq + i32::from(OFF[m])) % d.difseg_size;
                        let k = slot + if m == 1 || m == 2 { 3 } else { 0 };
                        x = i32::from(L_START_SHUFFLED[m]) + k / 6;
                        y = i32::from(SERPENT2[k as usize]) + i * 6;
                        if x > 21 {
                            y = y * 2 - i * 6;
                        }
                        tbl[m] = ((x << 2) | (y << 8)) as u16;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

fn init_dynamic_tables(work_chunks: &mut Vec<WorkChunk>, d: &DvProfile) {
    let mut i = 0usize;
    let mut p = 0i32;
    for c in 0..d.n_difchan {
        for s in 0..d.difseg_size {
            p += 6;
            for j in 0..27 {
                p += i32::from(j % 3 == 0);
                if !(d.is_1080i50() && c != 0 && s == 11) && !(d.is_720p50() && s > 9) {
                    let mut coords = [0u16; 5];
                    calc_mb_coordinates(d, c, s, j, &mut coords);
                    if i < work_chunks.len() {
                        work_chunks[i].mb_coordinates = coords;
                        work_chunks[i].buf_offset = p as u16;
                    }
                    i += 1;
                }
                p += 5;
            }
        }
    }
}

fn work_pool_size(d: &DvProfile) -> usize {
    let mut size = d.n_difchan * d.difseg_size * 27;
    if d.is_1080i50() {
        size -= 3 * 27;
    }
    if d.is_720p50() {
        size -= 4 * 27;
    }
    size as usize
}

fn calculate_mb_xy(d: &DvProfile, buf: &[u8], wc: &WorkChunk, m: usize, mb_x: &mut i32, mb_y: &mut i32) {
    *mb_x = i32::from(wc.mb_coordinates[m] & 0xff);
    *mb_y = i32::from(wc.mb_coordinates[m] >> 8);
    // We work with 720p frames split in half.
    if d.height == 720 && (buf.get(1).copied().unwrap_or(0) & 0x0C) == 0 {
        *mb_y -= if *mb_y > 17 { 18 } else { -72 };
    }
}

// -------------------------------------------------------------- bit reader

/// Local `GetBitContext` (BE, checked): only what dvdec.c needs, with an
/// explicit size in *bits* (the C decoder initializes it that way for the
/// per-block bit budgets).
struct GetBits<'a> {
    buf: &'a [u8],
    index: i32,
    size_in_bits: i32,
}

impl<'a> GetBits<'a> {
    fn new(buf: &'a [u8], size_in_bits: i32) -> Self {
        Self { buf, index: 0, size_in_bits }
    }

    /// `UPDATE_CACHE`: `AV_RB32(buf + (idx >> 3)) << (idx & 7)` with the
    /// packet-padding zero fill.
    fn cache_at(&self, index: i32) -> u32 {
        let pos = (index >> 3).max(0) as usize;
        let shift = (index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= u64::from(self.buf.get(pos + k).copied().unwrap_or(0)) << (56 - 8 * k);
        }
        ((v << shift) >> 32) as u32
    }

    fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let cache = self.cache_at(self.index);
        if n >= 32 { cache } else { cache >> (32 - n) }
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        let v = self.show_bits(n);
        self.skip_bits(n);
        v
    }

    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    fn get_sbits(&mut self, n: i32) -> i32 {
        let v = self.get_bits(n) as i32;
        (v << (32 - n)) >> (32 - n)
    }

    /// `SKIP_COUNTER` in checked mode: clamp at `size_in_bits_plus8`.
    fn skip_bits(&mut self, n: i32) {
        if n <= 0 {
            return;
        }
        let next = self.index + n;
        let plus8 = self.size_in_bits + 8;
        self.index = if next < plus8 { next } else { plus8 };
    }

    fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }
}

// ------------------------------------------------------------ 248 IDCT

const CN_SHIFT: i32 = 12;
const C_SHIFT: i32 = 4 + 1 + 12;

const fn c_fix(x: f64) -> i32 {
    (x * (1i64 << CN_SHIFT) as f64 + 0.5) as i32
}

const C1: i32 = c_fix(0.653_281_482_4);
const C2: i32 = c_fix(0.270_598_050_1);

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

/// `idctRowCondDC_int16_8bit(row, 0)` from simple_idct_template.c.
/// The reference C build wraps on overflow; `wrapping_*` keeps garbage
/// input panic-free with the same compiled-code results.
fn idct_row_cond_dc(row: &mut [i16; 8]) {
    if row[1..8].iter().all(|&v| v == 0) {
        let temp = i32::from(row[0]).wrapping_mul(1 << DC_SHIFT) & 0xffff;
        let v = temp as u16 as i16;
        *row = [v; 8];
        return;
    }

    let mut a0 = W4.wrapping_mul(i32::from(row[0])).wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(i32::from(row[2])));
    a1 = a1.wrapping_add(W6.wrapping_mul(i32::from(row[2])));
    a2 = a2.wrapping_sub(W6.wrapping_mul(i32::from(row[2])));
    a3 = a3.wrapping_sub(W2.wrapping_mul(i32::from(row[2])));

    let mut b0 = W1.wrapping_mul(i32::from(row[1]));
    b0 = b0.wrapping_add(W3.wrapping_mul(i32::from(row[3])));
    let mut b1 = W3.wrapping_mul(i32::from(row[1]));
    b1 = b1.wrapping_sub(W7.wrapping_mul(i32::from(row[3])));
    let mut b2 = W5.wrapping_mul(i32::from(row[1]));
    b2 = b2.wrapping_sub(W1.wrapping_mul(i32::from(row[3])));
    let mut b3 = W7.wrapping_mul(i32::from(row[1]));
    b3 = b3.wrapping_sub(W5.wrapping_mul(i32::from(row[3])));

    if row[4..8].iter().any(|&v| v != 0) {
        a0 = a0
            .wrapping_add(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_add(W6.wrapping_mul(i32::from(row[6])));
        a1 = a1
            .wrapping_sub(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_sub(W2.wrapping_mul(i32::from(row[6])));
        a2 = a2
            .wrapping_sub(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_add(W2.wrapping_mul(i32::from(row[6])));
        a3 = a3
            .wrapping_add(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_sub(W6.wrapping_mul(i32::from(row[6])));

        b0 = b0.wrapping_add(W5.wrapping_mul(i32::from(row[5])));
        b0 = b0.wrapping_add(W7.wrapping_mul(i32::from(row[7])));
        b1 = b1.wrapping_sub(W1.wrapping_mul(i32::from(row[5])));
        b1 = b1.wrapping_sub(W5.wrapping_mul(i32::from(row[7])));
        b2 = b2.wrapping_add(W7.wrapping_mul(i32::from(row[5])));
        b2 = b2.wrapping_add(W3.wrapping_mul(i32::from(row[7])));
        b3 = b3.wrapping_add(W3.wrapping_mul(i32::from(row[5])));
        b3 = b3.wrapping_sub(W1.wrapping_mul(i32::from(row[7])));
    }

    row[0] = (a0.wrapping_add(b0) >> ROW_SHIFT) as i16;
    row[7] = (a0.wrapping_sub(b0) >> ROW_SHIFT) as i16;
    row[1] = (a1.wrapping_add(b1) >> ROW_SHIFT) as i16;
    row[6] = (a1.wrapping_sub(b1) >> ROW_SHIFT) as i16;
    row[2] = (a2.wrapping_add(b2) >> ROW_SHIFT) as i16;
    row[5] = (a2.wrapping_sub(b2) >> ROW_SHIFT) as i16;
    row[3] = (a3.wrapping_add(b3) >> ROW_SHIFT) as i16;
    row[4] = (a3.wrapping_sub(b3) >> ROW_SHIFT) as i16;
}

/// `idctRowCondDC` on an i32 row (the 8x8 simple IDCT input stage).
fn idct_row_i32(row: &mut [i32; 8]) {
    if row[1..8].iter().all(|&v| v == 0) {
        let temp = row[0].wrapping_mul(1 << DC_SHIFT) & 0xffff;
        let v = ((temp & 0xffff) as u16 as i16) as i32;
        *row = [v; 8];
        return;
    }

    let mut a0 = W4.wrapping_mul(row[0]).wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(row[2]));
    a1 = a1.wrapping_add(W6.wrapping_mul(row[2]));
    a2 = a2.wrapping_sub(W6.wrapping_mul(row[2]));
    a3 = a3.wrapping_sub(W2.wrapping_mul(row[2]));

    let mut b0 = W1.wrapping_mul(row[1]);
    b0 = b0.wrapping_add(W3.wrapping_mul(row[3]));
    let mut b1 = W3.wrapping_mul(row[1]);
    b1 = b1.wrapping_sub(W7.wrapping_mul(row[3]));
    let mut b2 = W5.wrapping_mul(row[1]);
    b2 = b2.wrapping_sub(W1.wrapping_mul(row[3]));
    let mut b3 = W7.wrapping_mul(row[1]);
    b3 = b3.wrapping_sub(W5.wrapping_mul(row[3]));

    if row[4..8].iter().any(|&v| v != 0) {
        a0 = a0.wrapping_add(W4.wrapping_mul(row[4])).wrapping_add(W6.wrapping_mul(row[6]));
        a1 = a1.wrapping_sub(W4.wrapping_mul(row[4])).wrapping_sub(W2.wrapping_mul(row[6]));
        a2 = a2.wrapping_sub(W4.wrapping_mul(row[4])).wrapping_add(W2.wrapping_mul(row[6]));
        a3 = a3.wrapping_add(W4.wrapping_mul(row[4])).wrapping_sub(W6.wrapping_mul(row[6]));

        b0 = b0.wrapping_add(W5.wrapping_mul(row[5]));
        b0 = b0.wrapping_add(W7.wrapping_mul(row[7]));
        b1 = b1.wrapping_sub(W1.wrapping_mul(row[5]));
        b1 = b1.wrapping_sub(W5.wrapping_mul(row[7]));
        b2 = b2.wrapping_add(W7.wrapping_mul(row[5]));
        b2 = b2.wrapping_add(W3.wrapping_mul(row[7]));
        b3 = b3.wrapping_add(W3.wrapping_mul(row[5]));
        b3 = b3.wrapping_sub(W1.wrapping_mul(row[7]));
    }

    row[0] = a0.wrapping_add(b0) >> ROW_SHIFT;
    row[7] = a0.wrapping_sub(b0) >> ROW_SHIFT;
    row[1] = a1.wrapping_add(b1) >> ROW_SHIFT;
    row[6] = a1.wrapping_sub(b1) >> ROW_SHIFT;
    row[2] = a2.wrapping_add(b2) >> ROW_SHIFT;
    row[5] = a2.wrapping_sub(b2) >> ROW_SHIFT;
    row[3] = a3.wrapping_add(b3) >> ROW_SHIFT;
    row[4] = a3.wrapping_sub(b3) >> ROW_SHIFT;
}

/// `idctSparseCol` core on i32 (returns the eight output samples).
fn idct_col_i32(block: &[i32; 64], c: usize) -> [i32; 8] {
    let col = |r: usize| block[r * 8 + c];
    let mut a0 = W4.wrapping_mul(col(0).wrapping_add((1 << (COL_SHIFT - 1)) / W4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 = a0.wrapping_add(W2.wrapping_mul(col(2)));
    a1 = a1.wrapping_add(W6.wrapping_mul(col(2)));
    a2 = a2.wrapping_sub(W6.wrapping_mul(col(2)));
    a3 = a3.wrapping_sub(W2.wrapping_mul(col(2)));

    let mut b0 = W1.wrapping_mul(col(1));
    let mut b1 = W3.wrapping_mul(col(1));
    let mut b2 = W5.wrapping_mul(col(1));
    let mut b3 = W7.wrapping_mul(col(1));
    b0 = b0.wrapping_add(W3.wrapping_mul(col(3)));
    b1 = b1.wrapping_sub(W7.wrapping_mul(col(3)));
    b2 = b2.wrapping_sub(W1.wrapping_mul(col(3)));
    b3 = b3.wrapping_sub(W5.wrapping_mul(col(3)));

    if col(4) != 0 {
        a0 = a0.wrapping_add(W4.wrapping_mul(col(4)));
        a1 = a1.wrapping_sub(W4.wrapping_mul(col(4)));
        a2 = a2.wrapping_sub(W4.wrapping_mul(col(4)));
        a3 = a3.wrapping_add(W4.wrapping_mul(col(4)));
    }
    if col(5) != 0 {
        b0 = b0.wrapping_add(W5.wrapping_mul(col(5)));
        b1 = b1.wrapping_sub(W1.wrapping_mul(col(5)));
        b2 = b2.wrapping_add(W7.wrapping_mul(col(5)));
        b3 = b3.wrapping_add(W3.wrapping_mul(col(5)));
    }
    if col(6) != 0 {
        a0 = a0.wrapping_add(W6.wrapping_mul(col(6)));
        a1 = a1.wrapping_sub(W2.wrapping_mul(col(6)));
        a2 = a2.wrapping_add(W2.wrapping_mul(col(6)));
        a3 = a3.wrapping_sub(W6.wrapping_mul(col(6)));
    }
    if col(7) != 0 {
        b0 = b0.wrapping_add(W7.wrapping_mul(col(7)));
        b1 = b1.wrapping_sub(W5.wrapping_mul(col(7)));
        b2 = b2.wrapping_add(W3.wrapping_mul(col(7)));
        b3 = b3.wrapping_sub(W1.wrapping_mul(col(7)));
    }
    [
        a0.wrapping_add(b0) >> COL_SHIFT,
        a1.wrapping_add(b1) >> COL_SHIFT,
        a2.wrapping_add(b2) >> COL_SHIFT,
        a3.wrapping_add(b3) >> COL_SHIFT,
        a3.wrapping_sub(b3) >> COL_SHIFT,
        a2.wrapping_sub(b2) >> COL_SHIFT,
        a1.wrapping_sub(b1) >> COL_SHIFT,
        a0.wrapping_sub(b0) >> COL_SHIFT,
    ]
}

/// `ff_simple_idct_int16_8bit` + `ff_simple_idct_put_int16_8bit`.
fn simple_idct_put(dst: &mut [u8], stride: usize, block: &[i16; 64]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = i32::from(block[i]);
    }
    for i in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&b[i * 8..i * 8 + 8]);
        idct_row_i32(&mut row);
        b[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        let s = idct_col_i32(&b, c);
        for r in 0..8 {
            out[r * 8 + c] = s[r];
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let o = y * stride + x;
            if o < dst.len() {
                dst[o] = clip_u8(out[y * 8 + x]);
            }
        }
    }
}

fn idct4col_put(dest: &mut [u8], line_size: usize, col: &[i16]) {
    let a0 = i32::from(col[0]);
    let a1 = i32::from(col[2 * 8]);
    let a2 = i32::from(col[4 * 8]);
    let a3 = i32::from(col[6 * 8]);
    let c0 = a0.wrapping_add(a2).wrapping_mul(1 << (CN_SHIFT - 1)).wrapping_add(1 << (C_SHIFT - 1));
    let c2 = a0.wrapping_sub(a2).wrapping_mul(1 << (CN_SHIFT - 1)).wrapping_add(1 << (C_SHIFT - 1));
    let c1 = a1.wrapping_mul(C1).wrapping_add(a3.wrapping_mul(C2));
    let c3 = a1.wrapping_mul(C2).wrapping_sub(a3.wrapping_mul(C1));
    let vals = [
        c0.wrapping_add(c1) >> C_SHIFT,
        c2.wrapping_add(c3) >> C_SHIFT,
        c2.wrapping_sub(c3) >> C_SHIFT,
        c0.wrapping_sub(c1) >> C_SHIFT,
    ];
    for (i, v) in vals.iter().enumerate() {
        if let Some(p) = dest.get_mut(i * line_size) {
            *p = clip_u8(*v);
        }
    }
}

/// `ff_simple_idct248_put` from simple_idct.c.
fn idct248_put(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    // butterfly
    for i in 0..4 {
        let base = i * 16;
        for k in 0..8 {
            let a0 = block[base + k];
            let a1 = block[base + 8 + k];
            block[base + k] = a0.wrapping_add(a1);
            block[base + 8 + k] = a0.wrapping_sub(a1);
        }
    }
    // IDCT8 on each line
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row_cond_dc(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    // IDCT4 and store
    for i in 0..8 {
        idct4col_put(&mut dest[i..], 2 * line_size, &block[i..]);
        idct4col_put(&mut dest[line_size + i..], 2 * line_size, &block[8 + i..]);
    }
}

// ------------------------------------------------------------ VLC tables

#[derive(Clone, Copy, Default)]
struct RlVlc {
    len8: i32,
    run: i32,
    level: i32,
}

#[derive(Clone, Copy, Default)]
struct BlockInfo {
    factor_off: usize,
    scan: usize,
    pos: u8,
    idct: u8,
    partial_bit_count: u8,
    partial_bit_buffer: u32,
}

/// Builds `dv_rl_vlc[1664]` exactly like `dv_init_static`.
fn init_dv_rl_vlc() -> Vec<RlVlc> {
    let mut tmp: Vec<RlVlc> = Vec::with_capacity(2 * NB_DV_VLC);
    for i in 0..NB_DV_VLC {
        let len = i32::from(DV_VLC_LEN[i]);
        let level = i32::from(DV_VLC_LEVEL[i]);
        if level != 0 {
            // The sign bit is folded into the VLC: both the positive and
            // the negative symbol get one extra bit.
            tmp.push(RlVlc { len8: len + 1, run: i32::from(DV_VLC_RUN[i]), level });
            tmp.push(RlVlc { len8: len + 1, run: i32::from(DV_VLC_RUN[i]), level: -level });
        } else {
            tmp.push(RlVlc { len8: len, run: i32::from(DV_VLC_RUN[i]), level });
        }
    }
    let lens: Vec<i8> = tmp.iter().map(|e| e.len8 as i8).collect();
    let vlc = rustmpeg_bitstream::vlc::VlcTable::init_from_lengths(10, &lens, None, 0)
        .expect("DV VLC table");
    let mut out = Vec::with_capacity(vlc.table().len());
    for e in vlc.table() {
        if e.len < 0 {
            out.push(RlVlc { len8: e.len, run: 0, level: e.sym });
        } else if e.len == 0 || e.sym < 0 {
            out.push(RlVlc::default());
        } else {
            let t = tmp[e.sym as usize];
            out.push(RlVlc { len8: e.len, run: t.run + 1, level: t.level });
        }
    }
    out
}

// ---------------------------------------------------------------- decoder

/// One decoded plane with padding rows/columns for edge over-writes.
struct Plane {
    data: Vec<u8>,
    stride: usize,
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        let stride = (width + 31) & !31;
        // Extra rows and one extra stride of slack: the C decoder writes
        // past the visible area into AVFrame padding for edge blocks.
        let data = vec![0u8; stride * (height + 16) + stride];
        Self { data, stride }
    }
}

struct DvFrame {
    planes: [Plane; 3],
    pix_fmt: i32,
    width: i32,
    height: i32,
}

/// DV video decoder.
pub struct DvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    sys: Option<&'static DvProfile>,
    work_chunks: Vec<WorkChunk>,
    idct_factor: Vec<u32>,
    dv_zigzag: [[u8; 64]; 2],
    dv_rl: Vec<RlVlc>,
    tag: u32,
    coded_width: i32,
    coded_height: i32,
}

impl Default for DvDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            sys: None,
            work_chunks: Vec::new(),
            idct_factor: vec![0; 2 * 4 * 16 * 64],
            dv_zigzag: [[0; 64]; 2],
            dv_rl: init_dv_rl_vlc(),
            tag: 0,
            coded_width: 0,
            coded_height: 0,
        }
    }
}

impl DvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn init_weight_tables(idct_factor: &mut [u32], d: &DvProfile) {
        let hd = d.is_hd();
        let split = if hd { 4096 } else { 2816 };
        let (factor1, factor2) = idct_factor.split_at_mut(split);
        if hd {
            const DV100_QSTEP: [u8; 16] =
                [1, 1, 2, 3, 4, 5, 6, 7, 8, 16, 18, 20, 22, 24, 28, 52];
            let (iweight1, iweight2): (&[u16; 64], &[u16; 64]) = if d.height == 720 {
                (&DV_IWEIGHT_720_Y, &DV_IWEIGHT_720_C)
            } else {
                (&DV_IWEIGHT_1080_Y, &DV_IWEIGHT_1080_C)
            };
            let mut f1 = 0usize;
            let mut f2 = 0usize;
            for c in 0..4 {
                for s in 0..16 {
                    for i in 0..64 {
                        let v = (u32::from(DV100_QSTEP[s]) << (c + 9)) * u32::from(iweight1[i]);
                        factor1[f1] = v;
                        f1 += 1;
                        let v = (u32::from(DV100_QSTEP[s]) << (c + 9)) * u32::from(iweight2[i]);
                        factor2[f2] = v;
                        f2 += 1;
                    }
                }
            }
        } else {
            const DV_QUANT_AREAS: [usize; 4] = [6, 21, 43, 64];
            let mut f1 = 0usize;
            let mut f2 = 0usize;
            let mut weight = 0;
            while weight < 2 {
                let iweight1: &[u16; 64] = if weight == 0 { &DV_IWEIGHT_88 } else { &DV_IWEIGHT_248 };
                for s in 0..22 {
                    let mut i = 0usize;
                    for c in 0..4 {
                        while i < DV_QUANT_AREAS[c] {
                            let v = u32::from(iweight1[i]) << (DV_QUANT_SHIFTS[s][c] + 1);
                            factor1[f1] = v;
                            f1 += 1;
                            factor2[f2] = v << 1;
                            f2 += 1;
                            i += 1;
                        }
                    }
                }
                weight += 1;
            }
        }
    }

    /// `dv_decode_ac`.
    fn decode_ac(&self, gb: &mut GetBits, mb: &mut BlockInfo, block: &mut [i16; 64]) {
        let last_index = gb.size_in_bits;
        let scan_table = &self.dv_zigzag[mb.scan];
        let factor_table = &self.idct_factor[mb.factor_off..mb.factor_off + 64];
        let mut pos = i32::from(mb.pos);
        let partial_bit_count = i32::from(mb.partial_bit_count);
        let mut re_index = gb.index;
        let mut re_cache = gb.cache_at(re_index);

        if partial_bit_count > 0 {
            // The C build shifts a 32-bit value, so x86 masks the count to
            // 5 bits; the count can exceed 31 on malformed input.
            re_cache = (re_cache >> ((partial_bit_count as u32) & 31)) | mb.partial_bit_buffer;
            re_index -= partial_bit_count;
            mb.partial_bit_count = 0;
        }

        loop {
            let mut index = (re_cache >> (32 - 10)) as usize;
            let mut vlc_len = self.dv_rl.get(index).map_or(0, |e| e.len8);
            if vlc_len < 0 {
                let sub = -vlc_len;
                let add = self.dv_rl[index].level as usize;
                index = ((re_cache << 10) >> (32 - sub)) as usize + add;
                vlc_len = 10 - vlc_len;
            }
            let entry = self.dv_rl.get(index).copied().unwrap_or_default();
            let level = entry.level;
            let run = entry.run;

            if re_index + vlc_len > last_index {
                // should be < 16 bits otherwise a codeword could have been parsed
                let count = (last_index - re_index) as u8;
                mb.partial_bit_count = count;
                mb.partial_bit_buffer = if count >= 32 {
                    0
                } else {
                    re_cache & !(u32::MAX >> count)
                };
                re_index = last_index;
                break;
            }
            re_index += vlc_len;

            pos += run;
            if pos >= 64 {
                break;
            }
            let level = (level * factor_table[pos as usize] as i32
                + (1 << (DV_IWEIGHT_BITS - 1)))
                >> DV_IWEIGHT_BITS;
            block[scan_table[pos as usize] as usize] = level as i16;
            re_cache = gb.cache_at(re_index);
        }
        gb.index = re_index;
        mb.pos = pos as u8;
    }

    fn decode_segment(&self, frame: &mut DvFrame, wc: &WorkChunk, buf: &[u8]) {
        let d = self.sys.expect("profile");
        let bpm = d.bpm as usize;
        let mut sblock = vec![[0i16; 64]; 5 * bpm];
        let mut mb_data = vec![BlockInfo::default(); 5 * bpm];
        let mut is_field_mode = [false; 5];
        let mut vs_damaged = false;
        let mut mb_damaged = [false; 5];
        let mut retried = false;

        loop {
            for b in &mut sblock {
                *b = [0i16; 64];
            }
            let mut vs_pb = PutBitContext::new();
            let mut buf_pos = usize::from(wc.buf_offset) * 80;
            let mut sta = 0u8;

            for mb_index in 0..5usize {
                let quant = (buf.get(buf_pos + 3).copied().unwrap_or(0) & 0x0f) as usize;
                let hdr = buf.get(buf_pos + 3).copied().unwrap_or(0);
                // error_concealment defaults to on (FF_EC_GUESS_MVS|DEBLOCK)
                if hdr >> 4 == 0x0E {
                    vs_damaged = true;
                }
                if mb_index == 0 {
                    sta = hdr >> 4;
                } else if sta != (hdr >> 4) {
                    vs_damaged = true;
                }
                buf_pos += 4;
                let mut pb = PutBitContext::new();
                is_field_mode[mb_index] = false;

                for j in 0..bpm {
                    let mi = mb_index * bpm + j;
                    let last_index = i32::from(d.block_sizes[j]);
                    let available = buf.get(buf_pos..).unwrap_or(&[]);
                    let mut gb = GetBits::new(available, last_index);

                    let dc = gb.get_sbits(9);
                    let dct_mode = gb.get_bits1() as usize;
                    let class1 = gb.get_bits(2) as usize;

                    let mb = &mut mb_data[mi];
                    // Standard-definition profiles only (HD is declined in send_packet).
                    mb.idct = u8::from(dct_mode != 0);
                    mb.scan = dct_mode;
                    mb.factor_off = (usize::from(class1 == 3) * 2 * 22 * 64)
                        + dct_mode * 22 * 64
                        + (quant + usize::from(DV_QUANT_OFFSET[class1])) * 64;
                    if j == 0 && dct_mode != 0 {
                        is_field_mode[mb_index] = true;
                    }

                    let dc = dc * 4 + 1024;
                    sblock[mi][0] = dc as i16;
                    buf_pos += (last_index >> 3) as usize;
                    mb.pos = 0;
                    mb.partial_bit_count = 0;

                    self.decode_ac(&mut gb, mb, &mut sblock[mi]);

                    if mb.pos >= 64 {
                        bit_copy(&mut pb, &mut gb);
                    }
                    if mb.pos >= 64 && mb.pos < 127 {
                        mb_damaged[mb_index] = true;
                    }
                }

                if mb_damaged[mb_index] {
                    continue;
                }

                // pass 2
                let nbits = pb.put_bits_count();
                pb.put_bits32(0);
                pb.flush_put_bits();
                let mut gb = GetBits::new(pb.output(), nbits);
                let mut j = 0usize;
                while j < bpm {
                    let mi = mb_index * bpm + j;
                    let mb = &mut mb_data[mi];
                    if mb.pos < 64 && gb.bits_left() > 0 {
                        self.decode_ac(&mut gb, mb, &mut sblock[mi]);
                        if mb.pos < 64 {
                            break;
                        }
                        if mb.pos < 127 {
                            vs_damaged = true;
                            mb_damaged[mb_index] = true;
                        }
                    }
                    j += 1;
                }
                // all blocks are finished, so the extra bytes can be used at
                // the video segment level
                if j >= bpm {
                    bit_copy(&mut vs_pb, &mut gb);
                }
            }

            // pass 3
            let nbits3 = vs_pb.put_bits_count();
            vs_pb.put_bits32(0);
            vs_pb.flush_put_bits();
            let mut gb = GetBits::new(vs_pb.output(), nbits3);
            let mut mi = 0usize;
            for _mb_index in 0..5 {
                for _j in 0..bpm {
                    let mb = &mut mb_data[mi];
                    if mb.pos < 64 && gb.bits_left() > 0 && !vs_damaged {
                        self.decode_ac(&mut gb, mb, &mut sblock[mi]);
                    }
                    if mb.pos >= 64 && mb.pos < 127 {
                        vs_damaged = true;
                    }
                    mi += 1;
                }
            }
            if vs_damaged && !retried {
                retried = true;
                continue;
            }
            break;
        }

        // compute idct and place blocks
        let log2_blocksize = 3usize;
        let stype4 = d.video_stype == 4;
        for mb_index in 0..5usize {
            let mut mb_x = 0;
            let mut mb_y = 0;
            calculate_mb_xy(d, buf, wc, mb_index, &mut mb_x, &mut mb_y);
            let base = mb_index * bpm;
            let field = is_field_mode[mb_index];
            let field_i = usize::from(field);

            let y_stride = if d.pix_fmt == AV_PIX_FMT_YUV420P
                || (d.pix_fmt == AV_PIX_FMT_YUV411P && mb_x >= 88)
                || (d.height >= 720 && mb_y != 134)
            {
                frame.planes[0].stride << (usize::from(!field) * log2_blocksize)
            } else {
                2 << log2_blocksize
            };
            let y_ptr = (mb_y as usize * frame.planes[0].stride + mb_x as usize) << log2_blocksize;
            let linesize = frame.planes[0].stride << field_i;
            let mut block = base;

            if mb_y == 134 && field {
                // DV100 HD path: declined by send_packet.
            } else {
                put_idct(&mut frame.planes[0], y_ptr, linesize, &sblock[block], mb_data[block].idct);
                if stype4 {
                    put_idct(&mut frame.planes[0], y_ptr + 8, linesize, &sblock[block + 2], mb_data[block + 2].idct);
                } else {
                    put_idct(&mut frame.planes[0], y_ptr + 8, linesize, &sblock[block + 1], mb_data[block + 1].idct);
                    put_idct(&mut frame.planes[0], y_ptr + y_stride, linesize, &sblock[block + 2], mb_data[block + 2].idct);
                    put_idct(&mut frame.planes[0], y_ptr + 8 + y_stride, linesize, &sblock[block + 3], mb_data[block + 3].idct);
                }
            }
            block += 4;

            let c_offset = (((mb_y >> usize::from(d.pix_fmt == AV_PIX_FMT_YUV420P)) as usize
                * frame.planes[1].stride)
                + ((mb_x as usize) >> if d.pix_fmt == AV_PIX_FMT_YUV411P { 2 } else { 1 }))
                << log2_blocksize;

            for j in [2usize, 1] {
                let stride = frame.planes[j].stride;
                let c_ptr = c_offset;
                if d.pix_fmt == AV_PIX_FMT_YUV411P && mb_x >= 88 {
                    let mut pixels = [0u8; 64];
                    simple_idct_put(&mut pixels, 8, &sblock[block]);
                    let mut row = c_ptr;
                    let mut prow = 0usize;
                    for _y in 0..8usize {
                        let ptr1 = prow + 4;
                        let c_ptr1 = row + (stride << log2_blocksize);
                        for x in 0..4usize {
                            if row + x < frame.planes[j].data.len() {
                                frame.planes[j].data[row + x] = pixels[prow + x];
                            }
                            if c_ptr1 + x < frame.planes[j].data.len() {
                                frame.planes[j].data[c_ptr1 + x] = pixels[ptr1 + x];
                            }
                        }
                        row += stride;
                        prow += 8;
                    }
                    block += 1;
                } else {
                    let y_stride = if mb_y == 134 {
                        1 << log2_blocksize
                    } else {
                        stride << (usize::from(!field) * log2_blocksize)
                    };
                    put_idct(&mut frame.planes[j], c_ptr, linesize_chroma(stride, field_i), &sblock[block], mb_data[block].idct);
                    block += 1;
                    if bpm == 8 {
                        put_idct(&mut frame.planes[j], c_ptr + y_stride, linesize_chroma(stride, field_i), &sblock[block], mb_data[block].idct);
                        block += 1;
                    }
                }
            }
        }
    }
}

fn linesize_chroma(stride: usize, field: usize) -> usize {
    stride << field
}

fn put_idct(plane: &mut Plane, off: usize, linesize: usize, block: &[i16; 64], idct: u8) {
    if idct == 0 {
        if off < plane.data.len() {
            simple_idct_put(&mut plane.data[off..], linesize, block);
        }
    } else {
        let mut b = *block;
        idct248_put(&mut plane.data[off..], linesize, &mut b);
    }
}

/// `bit_copy`.
fn bit_copy(pb: &mut PutBitContext, gb: &mut GetBits) {
    let mut bits_left = gb.bits_left();
    while bits_left >= 32 {
        let v = gb.get_bits(32);
        pb.put_bits32(v);
        bits_left -= 32;
    }
    if bits_left > 0 {
        let v = gb.get_bits(bits_left);
        pb.put_bits(bits_left, u64::from(v));
    }
}

impl Decoder for DvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.tag = par.codec_tag;
        self.coded_width = par.width;
        self.coded_height = par.height;
        self.dv_zigzag[0] = FF_ZIGZAG_DIRECT;
        self.dv_zigzag[1] = DV_ZIGZAG248_DIRECT;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let Some(pkt) = packet else {
            self.flushed = true;
            return Ok(());
        };
        if !self.opened {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let buf = pkt.data();
        let sys = frame_profile(
            self.tag,
            self.coded_width,
            self.coded_height,
            self.sys,
            buf,
            buf.len(),
        );
        let Some(sys) = sys else {
            return Err(-1);
        };
        if buf.len() < sys.frame_size as usize {
            return Err(-1);
        }
        if sys.is_hd() {
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.sys.map(|s| s as *const DvProfile) != Some(sys as *const DvProfile) {
            self.work_chunks = vec![WorkChunk::default(); work_pool_size(sys)];
            init_dynamic_tables(&mut self.work_chunks, sys);
            Self::init_weight_tables(&mut self.idct_factor, sys);
            self.sys = Some(sys);
        }

        self.coded_width = sys.width;
        self.coded_height = sys.height;

        let mut frame = DvFrame {
            planes: [
                Plane::new(sys.width as usize, sys.height as usize),
                Plane::new(
                    (sys.width / if sys.pix_fmt == AV_PIX_FMT_YUV411P { 4 } else { 2 }) as usize,
                    sys.height as usize,
                ),
                Plane::new(
                    (sys.width / if sys.pix_fmt == AV_PIX_FMT_YUV411P { 4 } else { 2 }) as usize,
                    sys.height as usize,
                ),
            ],
            pix_fmt: sys.pix_fmt,
            width: sys.width,
            height: sys.height,
        };
        // Chroma plane height for 4:2:0 profiles is half the luma height.
        if sys.pix_fmt == AV_PIX_FMT_YUV420P {
            // Plane::new above used full height for 420; the C frame is
            // half-height. Re-allocate with the correct geometry.
            frame.planes[1] = Plane::new((sys.width / 2) as usize, (sys.height / 2) as usize);
            frame.planes[2] = Plane::new((sys.width / 2) as usize, (sys.height / 2) as usize);
        }

        for wc in &self.work_chunks {
            self.decode_segment(&mut frame, wc, buf);
        }

        let mut out = AVFrame::new();
        out.format = frame.pix_fmt;
        out.width = frame.width;
        out.height = frame.height;
        for p in 0..3 {
            let pl = &frame.planes[p];
            let w = if p == 0 {
                frame.width as usize
            } else {
                (frame.width / if frame.pix_fmt == AV_PIX_FMT_YUV411P { 4 } else { 2 }) as usize
            };
            let h = if p != 0 && frame.pix_fmt == AV_PIX_FMT_YUV420P {
                frame.height as usize / 2
            } else {
                frame.height as usize
            };
            let mut packed = Vec::with_capacity(w * h);
            for row in 0..h {
                let o = row * pl.stride;
                packed.extend_from_slice(&pl.data[o..o + w]);
            }
            out.linesize[p] = w as i32;
            out.buf[p] = Some(AVBuffer::from_bytes(&packed));
        }
        self.queue.push_back(out);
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
        AV_CODEC_ID_DVVIDEO
    }

    fn name(&self) -> &'static str {
        "dvvideo"
    }
}


