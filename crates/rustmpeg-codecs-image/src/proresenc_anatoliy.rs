//! Apple ProRes encoder (Anatoliy Wasserman version) - port of
//! `libavcodec/proresenc_anatoliy.c`.
//!
//! Supported input pixel formats mirror upstream: `yuv422p10le`,
//! `yuv444p10le` and `yuva444p10le`. Profiles are the upstream
//! `AV_PROFILE_PRORES_*` values (proxy/lt/standard/hq/4444/xq); the
//! default is derived from the pixel format exactly like
//! `prores_encode_init`.
//!
//! The encoder uses the IJG integer FDCT (`jfdctint.c`, 10-bit variant),
//! the ProRes zig-zag scan orders and the rice/exp-Golomb codebooks from
//! `proresdata.c` (re-embedded here since this crate cannot depend on the
//! codec that delivered them).
//!
//! # Bit writer
//!
//! `put_bits()` is ported literally, including its release-build behaviour
//! for out-of-range values (the C `av_assert2` is disabled): the alpha
//! plane can pass a negative difference, and matching the C bit stream
//! byte for byte requires the same unmasked 64-bit OR. [`BitWriter`] does
//! exactly that and grows instead of overrunning a fixed buffer.

use crate::jfdctint::jpeg_fdct_islow_10;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AV_PIX_FMT_YUVA444P10LE` (not declared by `rustmpeg-util`).
const AV_PIX_FMT_YUVA444P10LE: i32 = 91;

// libavcodec/profiles.h
pub const AV_PROFILE_UNKNOWN: i32 = -99;
pub const AV_PROFILE_PRORES_PROXY: i32 = 0;
pub const AV_PROFILE_PRORES_LT: i32 = 1;
pub const AV_PROFILE_PRORES_STANDARD: i32 = 2;
pub const AV_PROFILE_PRORES_HQ: i32 = 3;
pub const AV_PROFILE_PRORES_4444: i32 = 4;
pub const AV_PROFILE_PRORES_XQ: i32 = 5;

const DEFAULT_SLICE_MB_WIDTH: usize = 8;
const FRAME_ID: u32 = 0x6963_7066; // MKBETAG('i','c','p','f')
const FIRST_DC_CB: u8 = 0xB8;
const FF_INPUT_BUFFER_MIN_SIZE: i64 = 16384;

const QP_START_TABLE: [i32; 6] = [8, 3, 2, 1, 1, 1];
const QP_END_TABLE: [i32; 6] = [13, 9, 6, 6, 5, 4];
const BITRATE_TABLE: [i32; 6] = [1000, 2100, 3500, 5400, 7000, 10000];

const QMAT_LUMA: [[u8; 64]; 6] = [
    [
        4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63, 63,
        11, 11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63,
        63, 13, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ],
    [
        4, 5, 6, 7, 9, 11, 13, 15, 5, 5, 7, 8, 11, 13, 15, 17, 6, 7, 9, 11, 13, 15, 15, 17, 7, 7,
        9, 11, 13, 15, 17, 19, 7, 9, 11, 13, 14, 16, 19, 23, 9, 11, 13, 14, 16, 19, 23, 29, 9, 11,
        13, 15, 17, 21, 28, 35, 11, 13, 16, 17, 21, 28, 35, 41,
    ],
    [
        4, 4, 5, 5, 6, 7, 7, 9, 4, 4, 5, 6, 7, 7, 9, 9, 5, 5, 6, 7, 7, 9, 9, 10, 5, 5, 6, 7, 7, 9,
        9, 10, 5, 6, 7, 7, 8, 9, 10, 12, 6, 7, 7, 8, 9, 10, 12, 15, 6, 7, 7, 9, 10, 11, 14, 17, 7,
        7, 9, 10, 11, 14, 17, 21,
    ],
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4,
        5, 6, 7, 7,
    ],
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4,
        5, 6, 7, 7,
    ],
    [
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 3, 2, 2, 2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3, 4, 2, 2, 2, 2,
        3, 3, 4, 4,
    ],
];

const QMAT_CHROMA: [[u8; 64]; 6] = [
    [
        4, 7, 9, 11, 13, 14, 63, 63, 7, 7, 11, 12, 14, 63, 63, 63, 9, 11, 13, 14, 63, 63, 63, 63,
        11, 11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63,
        63, 13, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ],
    [
        4, 5, 6, 7, 9, 11, 13, 15, 5, 5, 7, 8, 11, 13, 15, 17, 6, 7, 9, 11, 13, 15, 15, 17, 7, 7,
        9, 11, 13, 15, 17, 19, 7, 9, 11, 13, 14, 16, 19, 23, 9, 11, 13, 14, 16, 19, 23, 29, 9, 11,
        13, 15, 17, 21, 28, 35, 11, 13, 16, 17, 21, 28, 35, 41,
    ],
    [
        4, 4, 5, 5, 6, 7, 7, 9, 4, 4, 5, 6, 7, 7, 9, 9, 5, 5, 6, 7, 7, 9, 9, 10, 5, 5, 6, 7, 7, 9,
        9, 10, 5, 6, 7, 7, 8, 9, 10, 12, 6, 7, 7, 8, 9, 10, 12, 15, 6, 7, 7, 9, 10, 11, 14, 17, 7,
        7, 9, 10, 11, 14, 17, 21,
    ],
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4,
        5, 6, 7, 7,
    ],
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4,
        5, 6, 7, 7,
    ],
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4,
        5, 6, 7, 7,
    ],
];

const PROGRESSIVE_SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const INTERLACED_SCAN: [u8; 64] = [
    0, 8, 1, 9, 16, 24, 17, 25, 2, 10, 3, 11, 18, 26, 19, 27, 32, 40, 33, 34, 41, 48, 56, 49, 42,
    35, 43, 50, 57, 58, 51, 59, 4, 12, 5, 6, 13, 20, 28, 21, 14, 7, 15, 22, 29, 36, 44, 37, 30, 23,
    31, 38, 45, 52, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63,
];

const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
const LEVEL_TO_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

const VALID_PRIMARIES: [i32; 9] = [0, 1, 2, 5, 6, 9, 11, 12, i32::MAX];
const VALID_TRC: [i32; 6] = [0, 1, 2, 16, 18, i32::MAX];
const VALID_COLORSPACE: [i32; 5] = [1, 2, 6, 9, i32::MAX];

/// `av_log2` for a positive `u32`.
#[inline]
fn av_log2(v: u32) -> i32 {
    31 - v.leading_zeros() as i32
}

/// `av_zero_extend(value, bits)`.
#[inline]
fn av_zero_extend(value: i32, bits: i32) -> u32 {
    if bits <= 0 {
        0
    } else {
        (value as u32) & ((1u32 << bits) - 1)
    }
}

/// `GET_SIGN(x)`.
#[inline]
fn get_sign(x: i32) -> i32 {
    x >> 31
}

/// `MAKE_CODE(x)`.
#[inline]
fn make_code(x: i32) -> i32 {
    x.wrapping_mul(2) ^ get_sign(x)
}

/// Literal `put_bits.h` bit writer (BE, `BUF_BITS = 64`), growable.
struct BitWriter {
    bit_buf: u64,
    bit_left: i32,
    buf: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bit_buf: 0,
            bit_left: 64,
            buf: Vec::new(),
        }
    }

    /// `put_bits_no_assert` - no masking, no range check (the C release
    /// build has none either).
    fn put_bits(&mut self, n: i32, value: u64) {
        if n < 0 {
            return;
        }
        if n < self.bit_left {
            self.bit_buf = (self.bit_buf << n) | value;
            self.bit_left -= n;
        } else {
            self.bit_buf <<= self.bit_left;
            self.bit_buf |= value >> (n - self.bit_left);
            self.buf.extend_from_slice(&self.bit_buf.to_be_bytes());
            self.bit_left += 64 - n;
            self.bit_buf = value;
        }
    }

    /// `put_sbits`.
    fn put_sbits(&mut self, n: i32, value: i32) {
        if n <= 0 {
            return;
        }
        self.put_bits(n, av_zero_extend(value, n) as u64);
    }

    /// `flush_put_bits`.
    fn flush(&mut self) {
        if self.bit_left < 64 {
            self.bit_buf <<= self.bit_left;
        }
        while self.bit_left < 64 {
            self.buf.push((self.bit_buf >> 56) as u8);
            self.bit_buf <<= 8;
            self.bit_left += 8;
        }
        self.bit_left = 64;
        self.bit_buf = 0;
    }
}

/// `encode_vlc_codeword`.
fn encode_vlc_codeword(pb: &mut BitWriter, codebook: u8, val: i32) {
    let switch_bits = i32::from(codebook & 3) + 1;
    let rice_order = i32::from(codebook >> 5);
    let exp_order = i32::from((codebook >> 2) & 7);
    let switch_val = (switch_bits << rice_order) as u32;

    if (val as u32) >= switch_val {
        let val = val.wrapping_sub(switch_val as i32 - (1 << exp_order));
        let exponent = av_log2(val as u32);
        pb.put_bits(exponent - exp_order + switch_bits, 0);
        pb.put_bits(exponent + 1, val as u32 as u64);
    } else {
        let exponent = val >> rice_order;
        if exponent != 0 {
            pb.put_bits(exponent, 0);
        }
        pb.put_bits(1, 1);
        if rice_order != 0 {
            pb.put_sbits(rice_order, val);
        }
    }
}

fn encode_dcs(pb: &mut BitWriter, blocks: &[i16], blocks_per_slice: usize, scale: i32) {
    if blocks.is_empty() || scale == 0 {
        return;
    }
    let mut codebook = 5usize;
    let mut prev_dc = (i32::from(blocks[0]) - 0x4000) / scale;
    encode_vlc_codeword(pb, FIRST_DC_CB, make_code(prev_dc));
    let mut sign = 0i32;
    let mut blk = 64usize;
    for _ in 1..blocks_per_slice {
        let b = blocks.get(blk).copied().unwrap_or(0);
        let dc = (i32::from(b) - 0x4000) / scale;
        let mut delta = dc - prev_dc;
        let new_sign = get_sign(delta);
        delta = (delta ^ sign) - sign;
        let code = make_code(delta);
        encode_vlc_codeword(pb, DC_CODEBOOK[codebook], code);
        codebook = (code as usize).min(6);
        sign = new_sign;
        prev_dc = dc;
        blk += 64;
    }
}

fn encode_acs(
    pb: &mut BitWriter,
    blocks: &[i16],
    blocks_per_slice: usize,
    qmat: &[i32; 64],
    scan: &[u8; 64],
) {
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0i32;
    let max_coeffs = blocks_per_slice << 6;

    for i in 1..64 {
        let si = scan[i] as usize;
        let mut idx = si;
        while idx < max_coeffs {
            let b = blocks.get(idx).copied().unwrap_or(0);
            let q = qmat[si];
            let level = if q == 0 { 0 } else { i32::from(b) / q };
            if level != 0 {
                let abs_level = level.abs();
                encode_vlc_codeword(pb, RUN_TO_CB[prev_run], run);
                encode_vlc_codeword(pb, LEVEL_TO_CB[prev_level], abs_level - 1);
                pb.put_sbits(1, get_sign(level));
                prev_run = (run as usize).min(15);
                prev_level = (abs_level as usize).min(9);
                run = 0;
            } else {
                run += 1;
            }
            idx += 64;
        }
    }
}

/// `encode_slice_plane`; returns the encoded bytes.
fn encode_slice_plane(
    blocks: &[i16],
    mb_count: usize,
    qmat: &[i32; 64],
    sub_sample_chroma: i32,
    scan: &[u8; 64],
) -> Vec<u8> {
    let blocks_per_slice = mb_count << (2 - sub_sample_chroma as usize);
    let mut pb = BitWriter::new();
    encode_dcs(&mut pb, blocks, blocks_per_slice, qmat[0]);
    encode_acs(&mut pb, blocks, blocks_per_slice, qmat, scan);
    pb.flush();
    pb.buf
}

/// `encode_slice_data`; returns the three encoded plane bitstreams.
#[allow(clippy::too_many_arguments)]
fn encode_slice_data(
    blocks_y: &[i16],
    blocks_u: &[i16],
    blocks_v: &[i16],
    mb_count: usize,
    qmat_luma: &[i32; 64],
    qmat_chroma: &[i32; 64],
    is_422: bool,
    scan: &[u8; 64],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let y = encode_slice_plane(blocks_y, mb_count, qmat_luma, 0, scan);
    let u = encode_slice_plane(blocks_u, mb_count, qmat_chroma, is_422 as i32, scan);
    let v = encode_slice_plane(blocks_v, mb_count, qmat_chroma, is_422 as i32, scan);
    (y, u, v)
}

/// `put_alpha_diff`.
fn put_alpha_diff(pb: &mut BitWriter, cur: i32, prev: i32) {
    let abits = 16;
    let dbits = 7;
    let dsize = 1 << (dbits - 1);
    let mut diff = cur - prev;
    diff = av_zero_extend(diff, abits) as i32;
    if diff >= (1 << abits) - dsize {
        diff -= 1 << abits;
    }
    if diff < -dsize || diff > dsize || diff == 0 {
        pb.put_bits(1, 1);
        pb.put_bits(abits, diff as u64);
    } else {
        pb.put_bits(1, 0);
        pb.put_bits(dbits - 1, (diff.abs() - 1) as u64);
        pb.put_bits(1, u64::from(diff < 0));
    }
}

/// `put_alpha_run`.
fn put_alpha_run(pb: &mut BitWriter, run: i32) {
    if run != 0 {
        pb.put_bits(1, 0);
        if run < 0x10 {
            pb.put_bits(4, run as u64);
        } else {
            pb.put_bits(15, run as u64);
        }
    } else {
        pb.put_bits(1, 1);
    }
}

/// `encode_alpha_slice_data`; returns the encoded bytes.
fn encode_alpha_slice_data(fill_a: &[u8], mb_count: usize) -> Vec<u8> {
    let num_coeffs = mb_count * 256;
    let mut pb = BitWriter::new();
    let mut prev = 0xFFFFi32;
    let mut idx = 0usize;
    let mut run = 0i32;
    let mut cur = rd_u16(fill_a, idx) as i32;
    idx += 1;
    put_alpha_diff(&mut pb, cur, prev);
    prev = cur;
    loop {
        cur = rd_u16(fill_a, idx) as i32;
        idx += 1;
        if cur != prev {
            put_alpha_run(&mut pb, run);
            put_alpha_diff(&mut pb, cur, prev);
            prev = cur;
            run = 0;
        } else {
            run += 1;
        }
        if idx >= num_coeffs {
            break;
        }
    }
    put_alpha_run(&mut pb, run);
    pb.flush();
    pb.buf
}

// ---------------------------------------------------------------------------
// u16 access helpers over byte planes (native endianness, like AV_RN16).
// ---------------------------------------------------------------------------

#[inline]
fn rd_u16(b: &[u8], i: usize) -> u16 {
    let lo = b.get(2 * i).copied().unwrap_or(0);
    let hi = b.get(2 * i + 1).copied().unwrap_or(0);
    u16::from_ne_bytes([lo, hi])
}

#[inline]
fn wr_u16(b: &mut [u8], i: usize, v: u16) {
    let [lo, hi] = v.to_ne_bytes();
    if let Some(x) = b.get_mut(2 * i) {
        *x = lo;
    }
    if let Some(x) = b.get_mut(2 * i + 1) {
        *x = hi;
    }
}

// ---------------------------------------------------------------------------
// FDCT-driven block extraction
// ---------------------------------------------------------------------------

fn fdct_get(src: &[u8], off: usize, stride: usize, block: &mut [i16; 64]) {
    for i in 0..8 {
        let row = off + i * stride;
        for k in 0..8 {
            let p = row + 2 * k;
            block[i * 8 + k] = i16::from_ne_bytes([
                src.get(p).copied().unwrap_or(0),
                src.get(p + 1).copied().unwrap_or(0),
            ]);
        }
    }
    jpeg_fdct_islow_10(block);
}

fn calc_plane_dct(
    src: &[u8],
    src_stride: usize,
    blocks: &mut [i16],
    mb_count: usize,
    chroma: bool,
    is_422: bool,
) {
    let mut block_off = 0usize;
    let mut src_off = 0usize;
    let mut blk = [0i16; 64];
    if !chroma {
        for _ in 0..mb_count {
            for (k, (dx, dy)) in [(0usize, 0usize), (16, 0), (0, 8), (16, 8)]
                .iter()
                .enumerate()
            {
                fdct_get(src, src_off + dx + dy * src_stride, src_stride, &mut blk);
                let o = block_off + k * 64;
                if let Some(d) = blocks.get_mut(o..o + 64) {
                    d.copy_from_slice(&blk);
                }
            }
            block_off += 256;
            src_off += 32;
        }
    } else if is_422 {
        for _ in 0..mb_count {
            for (k, dy) in [0usize, 8].iter().enumerate() {
                fdct_get(src, src_off + dy * src_stride, src_stride, &mut blk);
                let o = block_off + k * 64;
                if let Some(d) = blocks.get_mut(o..o + 64) {
                    d.copy_from_slice(&blk);
                }
            }
            block_off += 128;
            src_off += 16;
        }
    } else {
        for _ in 0..mb_count {
            // Upstream 444 chroma order: top-left, bottom-left, top-right,
            // bottom-right (unlike the luma path).
            for (k, (dx, dy)) in [(0usize, 0usize), (0, 8), (16, 0), (16, 8)]
                .iter()
                .enumerate()
            {
                fdct_get(src, src_off + dx + dy * src_stride, src_stride, &mut blk);
                let o = block_off + k * 64;
                if let Some(d) = blocks.get_mut(o..o + 64) {
                    d.copy_from_slice(&blk);
                }
            }
            block_off += 256;
            src_off += 32;
        }
    }
}

/// `subimage_with_fill_template`: copies a 16-line region of a plane,
/// extending the last pixel to the right and the last line downward.
#[allow(clippy::too_many_arguments)]
fn subimage_with_fill(
    src: &[u8],
    x: usize,
    y: usize,
    stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    is_alpha: bool,
    is_interlaced: bool,
    is_top_field: bool,
) {
    let (src_stride_u16, mut src_pos, box_height) = if !is_interlaced {
        let s = stride >> 1;
        (s, y * s + x, height.saturating_sub(y).min(dst_height))
    } else {
        let s = stride; // u16 units: two lines
        let mut pos = y * s + x;
        let box_height = ((height + is_top_field as usize) / 2)
            .saturating_sub(y)
            .min(dst_height);
        if !is_top_field {
            pos += stride >> 1;
        }
        (s, pos, box_height)
    };
    let box_width = width.saturating_sub(x).min(dst_width);

    for i in 0..box_height {
        for j in 0..box_width {
            let v = rd_u16(src, src_pos + j);
            let v = if is_alpha { v << 6 } else { v };
            wr_u16(dst, i * dst_width + j, v);
        }
        let last = if box_width > 0 {
            rd_u16(dst, i * dst_width + box_width - 1)
        } else {
            0
        };
        for j in box_width..dst_width {
            wr_u16(dst, i * dst_width + j, last);
        }
        src_pos += src_stride_u16;
    }
    for i in box_height..dst_height {
        for j in 0..dst_width {
            let v = if box_height > 0 {
                rd_u16(dst, (box_height - 1) * dst_width + j)
            } else {
                0
            };
            wr_u16(dst, i * dst_width + j, v);
        }
    }
}

fn int_from_list_or_default(val: i32, list: &[i32], default: i32) -> i32 {
    for &v in list {
        if v == i32::MAX {
            break;
        }
        if val == v {
            return val;
        }
    }
    default
}

fn be16(buf: &mut [u8], pos: usize, v: u16) {
    let b = v.to_be_bytes();
    if let Some(s) = buf.get_mut(pos..pos + 2) {
        s.copy_from_slice(&b);
    }
}

fn be32(buf: &mut [u8], pos: usize, v: u32) {
    let b = v.to_be_bytes();
    if let Some(s) = buf.get_mut(pos..pos + 4) {
        s.copy_from_slice(&b);
    }
}

/// ProRes encoder (`ff_prores_encoder`, the "prores" / "prores_aw" codecs).
pub struct ProresEncoder {
    profile: i32,
    vendor: [u8; 4],
    is_422: bool,
    need_alpha: bool,
    is_interlaced: bool,
    qmat_luma: [[i32; 64]; 16],
    qmat_chroma: [[i32; 64]; 16],
    scantable: [u8; 64],
    width: i32,
    height: i32,
    format: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for ProresEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ProresEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            profile: AV_PROFILE_UNKNOWN,
            vendor: *b"fmpg",
            is_422: true,
            need_alpha: false,
            is_interlaced: false,
            qmat_luma: [[0; 64]; 16],
            qmat_chroma: [[0; 64]; 16],
            scantable: PROGRESSIVE_SCAN,
            width: 0,
            height: 0,
            format: -1,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `vendor` option (must be exactly 4 bytes).
    pub fn set_vendor(&mut self, vendor: &str) -> Result<(), i32> {
        let b = vendor.as_bytes();
        if b.len() != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.vendor.copy_from_slice(b);
        Ok(())
    }

    /// `AV_CODEC_FLAG_INTERLACED_DCT` (field-based encoding).
    pub fn set_interlaced(&mut self, v: bool) {
        self.is_interlaced = v;
    }

    /// Force a ProRes profile (otherwise derived from the pixel format).
    pub fn set_profile(&mut self, profile: i32) {
        self.profile = profile;
    }

    /// Encoded frame for one input frame.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let header_size = 148usize;
        let frame_size: i64 =
            (ffalign(self.width, 16) as i64) * (ffalign(self.height, 16) as i64) * 16
                + 500
                + FF_INPUT_BUFFER_MIN_SIZE;
        let pkt_size = (frame_size + FF_INPUT_BUFFER_MIN_SIZE) as usize;
        let mut out = vec![0u8; pkt_size];

        let mut pos = 0usize;
        let mut compress_frame_size = 8 + header_size;
        be32(&mut out, pos, 0); // updated later
        pos += 4;
        be32(&mut out, pos, FRAME_ID);
        pos += 4;
        be16(&mut out, pos, header_size as u16);
        pos += 2;
        let version = u16::from(self.format != AV_PIX_FMT_YUV422P10LE || self.need_alpha);
        be16(&mut out, pos, version);
        pos += 2;
        if let Some(s) = out.get_mut(pos..pos + 4) {
            s.copy_from_slice(&self.vendor);
        }
        pos += 4;
        be16(&mut out, pos, self.width as u16);
        pos += 2;
        be16(&mut out, pos, self.height as u16);
        pos += 2;

        let mut frame_flags: u8 = 0x80; // 422 not interlaced
        if self.profile >= AV_PROFILE_PRORES_4444 {
            frame_flags |= 0x40;
        }
        let mut is_top_field_first = false;
        if self.is_interlaced {
            if (frame.flags & rustmpeg_util::frame_flag::TOP_FIELD_FIRST) != 0
                || (frame.flags & rustmpeg_util::frame_flag::INTERLACED) == 0
            {
                frame_flags |= 0x04;
                is_top_field_first = true;
            } else {
                frame_flags |= 0x08;
            }
        }
        if let Some(b) = out.get_mut(pos) {
            *b = frame_flags;
        }
        pos += 1;
        if let Some(b) = out.get_mut(pos) {
            *b = 0;
        }
        pos += 1;
        let prim = int_from_list_or_default(frame.color_primaries, &VALID_PRIMARIES, 0);
        let trc = int_from_list_or_default(frame.color_trc, &VALID_TRC, 0);
        let spc = int_from_list_or_default(frame.colorspace, &VALID_COLORSPACE, 0);
        for v in [prim, trc, spc] {
            if let Some(b) = out.get_mut(pos) {
                *b = v as u8;
            }
            pos += 1;
        }
        if let Some(b) = out.get_mut(pos) {
            *b = if self.need_alpha { 0x2 } else { 0 };
        }
        pos += 1;
        if let Some(b) = out.get_mut(pos) {
            *b = 0;
        }
        pos += 1;
        if let Some(b) = out.get_mut(pos) {
            *b = 3;
        }
        pos += 1;
        if let Some(s) = out.get_mut(pos..pos + 64) {
            s.copy_from_slice(&QMAT_LUMA[self.profile as usize]);
        }
        pos += 64;
        if let Some(s) = out.get_mut(pos..pos + 64) {
            s.copy_from_slice(&QMAT_CHROMA[self.profile as usize]);
        }
        pos += 64;
        debug_assert_eq!(pos, compress_frame_size);

        let mut pic_size = self.encode_picture(
            frame,
            &mut out[compress_frame_size..],
            0,
            is_top_field_first,
        )?;
        compress_frame_size += pic_size;
        if self.is_interlaced {
            pic_size = self.encode_picture(
                frame,
                &mut out[compress_frame_size..],
                1,
                !is_top_field_first,
            )?;
            compress_frame_size += pic_size;
        }

        be32(&mut out, 0, compress_frame_size as u32);
        out.truncate(compress_frame_size);
        Ok(out)
    }

    /// `prores_encode_picture`.
    fn encode_picture(
        &self,
        frame: &AVFrame,
        buf: &mut [u8],
        picture_index: usize,
        is_top_field: bool,
    ) -> Result<usize, i32> {
        let _ = picture_index;
        let mb_width = (self.width as usize + 15) >> 4;
        let (picture_height, mb_height, unsafe_mb_height_limit) = if !self.is_interlaced {
            (
                self.height as usize,
                (self.height as usize + 15) >> 4,
                (self.height as usize + 15) >> 4,
            )
        } else if is_top_field {
            let ph = (self.height as usize + 1) / 2;
            (ph, (ph + 15) >> 4, (ph + 15) >> 4)
        } else {
            let ph = self.height as usize / 2;
            (ph, (ph + 15) >> 4, (ph + 15) >> 4)
        };

        let mut slice_per_line = 0usize;
        let mut rem = mb_width;
        for i in (0..=av_log2(DEFAULT_SLICE_MB_WIDTH as u32)).rev() {
            slice_per_line += rem >> i;
            rem &= (1 << i) - 1;
        }

        let hdr_size = 8usize;
        let sl_data_size = buf.len().saturating_sub(hdr_size);
        let mut sl_remaining = sl_data_size;
        let mut sl_sizes_pos = hdr_size;
        let mut sl_data_pos = hdr_size + slice_per_line * mb_height * 2;
        let mut qp = QP_START_TABLE[self.profile as usize];

        for mb_y in 0..mb_height {
            let mut mb_x = 0usize;
            let mut slice_mb_count = DEFAULT_SLICE_MB_WIDTH;
            while mb_x < mb_width {
                while mb_width - mb_x < slice_mb_count {
                    slice_mb_count >>= 1;
                }
                if slice_mb_count == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let unsafe_bot = (picture_height & 0xf) != 0 && mb_y == unsafe_mb_height_limit - 1;
                let unsafe_right =
                    (self.width as usize & 0xf) != 0 && mb_x + slice_mb_count == mb_width;

                let (sl_size, data) = self.encode_slice(
                    frame,
                    mb_x,
                    mb_y,
                    slice_mb_count,
                    sl_remaining,
                    unsafe_bot || unsafe_right,
                    &mut qp,
                    is_top_field,
                )?;
                be16(buf, sl_sizes_pos, sl_size as u16);
                sl_sizes_pos += 2;
                if let Some(s) = buf.get_mut(sl_data_pos..sl_data_pos + data.len()) {
                    s.copy_from_slice(&data);
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
                sl_data_pos += sl_size;
                sl_remaining = sl_remaining.saturating_sub(sl_size);
                mb_x += slice_mb_count;
            }
        }

        if let Some(b) = buf.get_mut(0) {
            *b = (hdr_size as u8) << 3;
        }
        be32(buf, 1, sl_data_pos as u32);
        be16(buf, 5, (slice_per_line * mb_height) as u16);
        if let Some(b) = buf.get_mut(7) {
            *b = (av_log2(DEFAULT_SLICE_MB_WIDTH as u32) << 4) as u8;
        }
        Ok(sl_data_pos)
    }

    /// `encode_slice`: returns the slice size and its bytes.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::similar_names)]
    fn encode_slice(
        &self,
        frame: &AVFrame,
        mb_x: usize,
        mb_y: usize,
        mb_count: usize,
        data_size: usize,
        unsafe_: bool,
        qp: &mut i32,
        is_top_field: bool,
    ) -> Result<(usize, Vec<u8>), i32> {
        let hdr_size = 6 + usize::from(self.need_alpha) * 2;
        let mut buf = vec![0u8; data_size.max(hdr_size)];

        let luma_stride = frame.linesize[0].max(0) as usize;
        let chroma_stride = frame.linesize[1].max(0) as usize;
        let alpha_stride = frame.linesize[3].max(0) as usize;

        let (dest_y, dest_u, dest_v) = if !self.is_interlaced {
            (
                (mb_y << 4) * luma_stride + (mb_x << 5),
                (mb_y << 4) * chroma_stride + (mb_x << (5 - usize::from(self.is_422))),
                (mb_y << 4) * chroma_stride + (mb_x << (5 - usize::from(self.is_422))),
            )
        } else {
            let mut y = (mb_y << 4) * luma_stride * 2 + (mb_x << 5);
            let mut u = (mb_y << 4) * chroma_stride * 2 + (mb_x << (5 - usize::from(self.is_422)));
            let mut v = u;
            if !is_top_field {
                y += luma_stride;
                u += chroma_stride;
                v += chroma_stride;
            }
            (y, u, v)
        };

        let plane0 = frame.plane(0);
        let plane1 = frame.plane(1);
        let plane2 = frame.plane(2);
        let plane3 = frame.plane(3);

        let mut blocks_y = vec![0i16; DEFAULT_SLICE_MB_WIDTH << 8];
        let mut blocks_u = vec![0i16; DEFAULT_SLICE_MB_WIDTH << 8];
        let mut blocks_v = vec![0i16; DEFAULT_SLICE_MB_WIDTH << 8];

        let tgt_bits = (mb_count as i32 * BITRATE_TABLE[self.profile as usize]) >> 2;
        let low_bytes = ((tgt_bits - (tgt_bits >> 3)) >> 3) as usize;
        let high_bytes = ((tgt_bits + (tgt_bits >> 3)) >> 3) as usize;

        let (mut total, mut y_size, mut u_size, mut v_size);
        let mut planes: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>;
        if unsafe_ {
            let mut fill_y = vec![0u8; (mb_count << 4) * 16 * 2];
            let mut fill_u = vec![0u8; (mb_count << (4 - usize::from(self.is_422))) * 16 * 2];
            let mut fill_v = vec![0u8; (mb_count << (4 - usize::from(self.is_422))) * 16 * 2];
            subimage_with_fill(
                plane0,
                mb_x << 4,
                mb_y << 4,
                luma_stride,
                self.width as usize,
                self.height as usize,
                &mut fill_y,
                mb_count << 4,
                16,
                false,
                self.is_interlaced,
                is_top_field,
            );
            subimage_with_fill(
                plane1,
                mb_x << (4 - usize::from(self.is_422)),
                mb_y << 4,
                chroma_stride,
                self.width as usize >> usize::from(self.is_422),
                self.height as usize,
                &mut fill_u,
                mb_count << (4 - usize::from(self.is_422)),
                16,
                false,
                self.is_interlaced,
                is_top_field,
            );
            subimage_with_fill(
                plane2,
                mb_x << (4 - usize::from(self.is_422)),
                mb_y << 4,
                chroma_stride,
                self.width as usize >> usize::from(self.is_422),
                self.height as usize,
                &mut fill_v,
                mb_count << (4 - usize::from(self.is_422)),
                16,
                false,
                self.is_interlaced,
                is_top_field,
            );

            calc_plane_dct(
                &fill_y,
                mb_count << 5,
                &mut blocks_y,
                mb_count,
                false,
                false,
            );
            calc_plane_dct(
                &fill_u,
                mb_count << (5 - usize::from(self.is_422)),
                &mut blocks_u,
                mb_count,
                true,
                self.is_422,
            );
            calc_plane_dct(
                &fill_v,
                mb_count << (5 - usize::from(self.is_422)),
                &mut blocks_v,
                mb_count,
                true,
                self.is_422,
            );
            {
                let (y, u, v) = encode_slice_data(
                    &blocks_y,
                    &blocks_u,
                    &blocks_v,
                    mb_count,
                    &self.qmat_luma[(*qp - 1) as usize],
                    &self.qmat_chroma[(*qp - 1) as usize],
                    self.is_422,
                    &self.scantable,
                );
                y_size = y.len();
                u_size = u.len();
                v_size = v.len();
                total = y_size + u_size + v_size;
                planes = Some((y, u, v));
            }
        } else {
            if !self.is_interlaced {
                calc_plane_dct(
                    plane0.get(dest_y..).unwrap_or(&[]),
                    luma_stride,
                    &mut blocks_y,
                    mb_count,
                    false,
                    false,
                );
                calc_plane_dct(
                    plane1.get(dest_u..).unwrap_or(&[]),
                    chroma_stride,
                    &mut blocks_u,
                    mb_count,
                    true,
                    self.is_422,
                );
                calc_plane_dct(
                    plane2.get(dest_v..).unwrap_or(&[]),
                    chroma_stride,
                    &mut blocks_v,
                    mb_count,
                    true,
                    self.is_422,
                );
            } else {
                calc_plane_dct(
                    plane0.get(dest_y..).unwrap_or(&[]),
                    luma_stride * 2,
                    &mut blocks_y,
                    mb_count,
                    false,
                    false,
                );
                calc_plane_dct(
                    plane1.get(dest_u..).unwrap_or(&[]),
                    chroma_stride * 2,
                    &mut blocks_u,
                    mb_count,
                    true,
                    self.is_422,
                );
                calc_plane_dct(
                    plane2.get(dest_v..).unwrap_or(&[]),
                    chroma_stride * 2,
                    &mut blocks_v,
                    mb_count,
                    true,
                    self.is_422,
                );
            }
            let (y, u, v) = encode_slice_data(
                &blocks_y,
                &blocks_u,
                &blocks_v,
                mb_count,
                &self.qmat_luma[(*qp - 1) as usize],
                &self.qmat_chroma[(*qp - 1) as usize],
                self.is_422,
                &self.scantable,
            );
            y_size = y.len();
            u_size = u.len();
            v_size = v.len();
            total = y_size + u_size + v_size;
            planes = Some((y, u, v));

            let qp_end = QP_END_TABLE[self.profile as usize];
            let qp_start = QP_START_TABLE[self.profile as usize];
            if total > high_bytes && *qp < qp_end {
                loop {
                    *qp += 1;
                    let (y, u, v) = encode_slice_data(
                        &blocks_y,
                        &blocks_u,
                        &blocks_v,
                        mb_count,
                        &self.qmat_luma[(*qp - 1) as usize],
                        &self.qmat_chroma[(*qp - 1) as usize],
                        self.is_422,
                        &self.scantable,
                    );
                    y_size = y.len();
                    u_size = u.len();
                    v_size = v.len();
                    total = y_size + u_size + v_size;
                    planes = Some((y, u, v));
                    if !(total > high_bytes && *qp < qp_end) {
                        break;
                    }
                }
            } else if total < low_bytes && *qp > qp_start {
                loop {
                    *qp -= 1;
                    let (y, u, v) = encode_slice_data(
                        &blocks_y,
                        &blocks_u,
                        &blocks_v,
                        mb_count,
                        &self.qmat_luma[(*qp - 1) as usize],
                        &self.qmat_chroma[(*qp - 1) as usize],
                        self.is_422,
                        &self.scantable,
                    );
                    y_size = y.len();
                    u_size = u.len();
                    v_size = v.len();
                    total = y_size + u_size + v_size;
                    planes = Some((y, u, v));
                    if !(total < low_bytes && *qp > qp_start) {
                        break;
                    }
                }
            }
        }

        if let Some((y, u, v)) = planes {
            let mut off = hdr_size;
            for plane in [y, u, v] {
                if let Some(s) = buf.get_mut(off..off + plane.len()) {
                    s.copy_from_slice(&plane);
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
                off += plane.len();
            }
        }

        let mut a_size = 0usize;
        if let Some(b) = buf.get_mut(0) {
            *b = (hdr_size as u8) << 3;
        }
        if let Some(b) = buf.get_mut(1) {
            *b = *qp as u8;
        }
        be16(&mut buf, 2, y_size as u16);
        be16(&mut buf, 4, u_size as u16);
        if self.need_alpha {
            be16(&mut buf, 6, v_size as u16);
            let mut fill_a = vec![0u8; (mb_count << 4) * 16 * 2];
            subimage_with_fill(
                plane3,
                mb_x << 4,
                mb_y << 4,
                alpha_stride,
                self.width as usize,
                self.height as usize,
                &mut fill_a,
                mb_count << 4,
                16,
                true,
                self.is_interlaced,
                is_top_field,
            );
            let alpha = encode_alpha_slice_data(&fill_a, mb_count);
            let off = hdr_size + total;
            if let Some(s) = buf.get_mut(off..off + alpha.len()) {
                s.copy_from_slice(&alpha);
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
            a_size = alpha.len();
        }

        let slice_size = hdr_size + total + a_size;
        if slice_size > data_size {
            return Err(AVERROR_INVALIDDATA);
        }
        buf.truncate(slice_size);
        Ok((slice_size, buf))
    }
}

fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

impl Encoder for ProresEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.format = par.format;
        self.need_alpha = false;
        self.is_422 = true;
        self.scantable = if self.is_interlaced {
            INTERLACED_SCAN
        } else {
            PROGRESSIVE_SCAN
        };

        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width & 1 != 0 {
            return Err(-22);
        }
        if self.width > 65534 || self.height > 65535 {
            return Err(-22);
        }
        if self.vendor.len() != 4 {
            return Err(-22);
        }

        let mut profile = if self.profile != AV_PROFILE_UNKNOWN {
            self.profile
        } else {
            par.profile
        };
        if profile == AV_PROFILE_UNKNOWN {
            profile = match self.format {
                f if f == AV_PIX_FMT_YUV422P10LE => AV_PROFILE_PRORES_STANDARD,
                f if f == AV_PIX_FMT_YUV444P10LE => AV_PROFILE_PRORES_4444,
                f if f == AV_PIX_FMT_YUVA444P10LE => AV_PROFILE_PRORES_4444,
                _ => return Err(AVERROR_INVALIDDATA),
            };
        } else if !(AV_PROFILE_PRORES_PROXY..=AV_PROFILE_PRORES_XQ).contains(&profile) {
            return Err(-22);
        } else if self.format == AV_PIX_FMT_YUV422P10LE && profile > AV_PROFILE_PRORES_HQ {
            return Err(-22);
        } else if (self.format == AV_PIX_FMT_YUV444P10LE || self.format == AV_PIX_FMT_YUVA444P10LE)
            && profile < AV_PROFILE_PRORES_4444
        {
            return Err(-22);
        } else if self.format != AV_PIX_FMT_YUV422P10LE
            && self.format != AV_PIX_FMT_YUV444P10LE
            && self.format != AV_PIX_FMT_YUVA444P10LE
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.profile = profile;

        if profile < AV_PROFILE_PRORES_4444 {
            self.is_422 = true;
        } else {
            self.is_422 = false;
            if self.format == AV_PIX_FMT_YUVA444P10LE {
                self.need_alpha = true;
            }
        }

        for i in 1..=16usize {
            for k in 0..64 {
                self.qmat_luma[i - 1][k] = i32::from(QMAT_LUMA[profile as usize][k]) * i as i32;
                self.qmat_chroma[i - 1][k] = i32::from(QMAT_CHROMA[profile as usize][k]) * i as i32;
            }
        }

        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if f.width != self.width || f.height != self.height {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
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
        AV_CODEC_ID_PRORES
    }

    fn name(&self) -> &'static str {
        "prores"
    }
}
