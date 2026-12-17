//! Apple Intermediate Codec decoder.
//!
//! Literal port of `libavcodec/aic.c` (FFmpeg release/9.1) together with the
//! parts of `libavcodec/simple_idct_template.c` and `libavcodec/idctdsp.c`
//! that AIC depends on.
//!
//! What the C decoder actually does (and what this port covers):
//!
//! * Frame header: version byte, header size byte, BE frame size, BE width /
//!   height (must equal the container dimensions), quantiser and interlace
//!   flag (`src[16] >> 4 == 3`).
//! * Slice table: `num_x_slices * mb_height` little-endian 16-bit sizes in
//!   units of 4 bytes, followed by the slice payloads.
//! * Per slice, four coefficient bands (luma, chroma, luma ext, chroma ext)
//!   coded either as fixed-width Exp-Golomb/unary values or as skip runs.
//! * `recombine_block` / `recombine_block_il` (interlaced), `unquant_block`,
//!   the 8x8 simple IDCT (`ff_simple_idct_int16_8bit`, `IN_IDCT_DEPTH == 16`,
//!   including the exact `int16_t` truncation between row and column passes)
//!   and `put_signed_pixels_clamped`.
//! * Output is always `AV_PIX_FMT_YUV420P`, exactly as `aic_decode_init`
//!   sets it.
//!
//! Notes: AIC has no extradata, no 4x4 IDCT, no intra prediction modes and no
//! qpel / skipped-block interpolation in `aic.c`; it is an intra-only
//! transform codec.  The IDCT permutation used upstream is
//! `FF_IDCT_PERM_NONE` (identity) for the default C IDCT, so the natural
//! coefficient order is used here as well.

// This is a literal port: C-style casts, single-letter names and long
// functions mirror libavcodec/aic.c and simple_idct_template.c on purpose.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::erasing_op,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::manual_div_ceil,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::nonminimal_bool,
    clippy::too_many_lines
)]

use rustmpeg_bitstream::golomb::get_ue_golomb;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AIC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::Arc;

const AIC_HDR_SIZE: usize = 24;
const AIC_BAND_COEFFS: usize = 64 + 32 + 192 + 96;

const NUM_BANDS: usize = 4;

const AIC_NUM_BAND_COEFFS: [usize; NUM_BANDS] = [64, 32, 192, 96];
const AIC_BAND_OFF: [usize; NUM_BANDS] = [0, 64, 96, 288];

#[rustfmt::skip]
const AIC_QUANT_MATRIX: [u8; 64] = [
    8, 16, 19, 22, 22, 26, 26, 27,
    16, 16, 22, 22, 26, 27, 27, 29,
    19, 22, 26, 26, 27, 29, 29, 35,
    22, 24, 27, 27, 29, 32, 34, 38,
    26, 27, 29, 29, 32, 35, 38, 46,
    27, 29, 34, 34, 35, 40, 46, 56,
    29, 34, 34, 37, 40, 48, 56, 69,
    34, 37, 38, 40, 48, 58, 69, 83,
];

#[rustfmt::skip]
const AIC_Y_SCAN: [u8; 64] = [
    0, 4, 1, 2, 5, 8, 12, 9,
    6, 3, 7, 10, 13, 14, 11, 15,
    47, 43, 46, 45, 42, 39, 35, 38,
    41, 44, 40, 37, 34, 33, 36, 32,
    16, 20, 17, 18, 21, 24, 28, 25,
    22, 19, 23, 26, 29, 30, 27, 31,
    63, 59, 62, 61, 58, 55, 51, 54,
    57, 60, 56, 53, 50, 49, 52, 48,
];

#[rustfmt::skip]
const AIC_Y_EXT_SCAN: [u8; 192] = [
    64, 72, 65, 66, 73, 80, 88, 81,
    74, 67, 75, 82, 89, 90, 83, 91,
    0, 4, 1, 2, 5, 8, 12, 9,
    6, 3, 7, 10, 13, 14, 11, 15,
    16, 20, 17, 18, 21, 24, 28, 25,
    22, 19, 23, 26, 29, 30, 27, 31,
    155, 147, 154, 153, 146, 139, 131, 138,
    145, 152, 144, 137, 130, 129, 136, 128,
    47, 43, 46, 45, 42, 39, 35, 38,
    41, 44, 40, 37, 34, 33, 36, 32,
    63, 59, 62, 61, 58, 55, 51, 54,
    57, 60, 56, 53, 50, 49, 52, 48,
    96, 104, 97, 98, 105, 112, 120, 113,
    106, 99, 107, 114, 121, 122, 115, 123,
    68, 76, 69, 70, 77, 84, 92, 85,
    78, 71, 79, 86, 93, 94, 87, 95,
    100, 108, 101, 102, 109, 116, 124, 117,
    110, 103, 111, 118, 125, 126, 119, 127,
    187, 179, 186, 185, 178, 171, 163, 170,
    177, 184, 176, 169, 162, 161, 168, 160,
    159, 151, 158, 157, 150, 143, 135, 142,
    149, 156, 148, 141, 134, 133, 140, 132,
    191, 183, 190, 189, 182, 175, 167, 174,
    181, 188, 180, 173, 166, 165, 172, 164,
];

#[rustfmt::skip]
const AIC_C_SCAN: [u8; 64] = [
    0, 4, 1, 2, 5, 8, 12, 9,
    6, 3, 7, 10, 13, 14, 11, 15,
    31, 27, 30, 29, 26, 23, 19, 22,
    25, 28, 24, 21, 18, 17, 20, 16,
    32, 36, 33, 34, 37, 40, 44, 41,
    38, 35, 39, 42, 45, 46, 43, 47,
    63, 59, 62, 61, 58, 55, 51, 54,
    57, 60, 56, 53, 50, 49, 52, 48,
];

#[rustfmt::skip]
const AIC_C_EXT_SCAN: [u8; 192] = [
    16, 24, 17, 18, 25, 32, 40, 33,
    26, 19, 27, 34, 41, 42, 35, 43,
    0, 4, 1, 2, 5, 8, 12, 9,
    6, 3, 7, 10, 13, 14, 11, 15,
    20, 28, 21, 22, 29, 36, 44, 37,
    30, 23, 31, 38, 45, 46, 39, 47,
    95, 87, 94, 93, 86, 79, 71, 78,
    85, 92, 84, 77, 70, 69, 76, 68,
    63, 59, 62, 61, 58, 55, 51, 54,
    57, 60, 56, 53, 50, 49, 52, 48,
    91, 83, 90, 89, 82, 75, 67, 74,
    81, 88, 80, 73, 66, 65, 72, 64,
    112, 120, 113, 114, 121, 128, 136, 129,
    122, 115, 123, 130, 137, 138, 131, 139,
    96, 100, 97, 98, 101, 104, 108, 105,
    102, 99, 103, 106, 109, 110, 107, 111,
    116, 124, 117, 118, 125, 132, 140, 133,
    126, 119, 127, 134, 141, 142, 135, 143,
    191, 183, 190, 189, 182, 175, 167, 174,
    181, 188, 180, 173, 166, 165, 172, 164,
    159, 155, 158, 157, 154, 151, 147, 150,
    153, 156, 152, 149, 146, 145, 148, 144,
    187, 179, 186, 185, 178, 171, 163, 170,
    177, 184, 176, 169, 162, 161, 168, 160,
];

/// `aic_scan[band | force_chroma]`.
fn aic_scan(band: usize, force_chroma: bool) -> &'static [u8] {
    match band | usize::from(force_chroma) {
        0 => &AIC_Y_SCAN,
        1 => &AIC_C_SCAN,
        2 => &AIC_Y_EXT_SCAN,
        _ => &AIC_C_EXT_SCAN,
    }
}

/// `get_unary(gb, stop, len)` from `libavcodec/unary.h`: read at most `len`
/// bits, returning how many were read before (and not including) `stop`.
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// `GET_CODE(val, type, add_bits)` macro from `aic.c`.
fn get_code(gb: &mut GetBitContext, golomb: bool, add_bits: u32) -> Result<u32, i32> {
    let mut val: u32 = if golomb {
        // Upstream assigns a negative error code to an `unsigned val`, which
        // then fails the `val >= 0x10000` test in the caller.  Propagating
        // the error directly is the same outcome.
        get_ue_golomb(gb)? as u32
    } else {
        get_unary(gb, 1, 31) as u32
    };
    if add_bits > 0 {
        val = (val << add_bits) + gb.get_bits(add_bits as i32);
    }
    Ok(val)
}

/// `aic_decode_coeffs`: decode one band for `slice_width` macroblocks into
/// `dst` (layout: `[mb][num_coeffs]`).
fn aic_decode_coeffs(
    gb: &mut GetBitContext,
    dst: &mut [i16],
    band: usize,
    slice_width: usize,
    force_chroma: bool,
) -> Result<(), i32> {
    let num_coeffs = AIC_NUM_BAND_COEFFS[band];
    let scan = aic_scan(band, force_chroma);

    if gb.bits_left() < 5 {
        return Err(AVERROR_INVALIDDATA);
    }

    let has_skips = gb.get_bits1();
    let coeff_type = gb.get_bits1();
    let coeff_bits = gb.get_bits(3);

    if has_skips != 0 {
        let skip_type = gb.get_bits1();
        let skip_bits = gb.get_bits(3);

        for mb in 0..slice_width {
            let block = &mut dst[mb * num_coeffs..(mb + 1) * num_coeffs];
            let mut idx: i32 = -1;
            loop {
                let val = get_code(gb, skip_type != 0, skip_bits)?;
                if val >= 0x10000 {
                    return Err(AVERROR_INVALIDDATA);
                }
                idx += val as i32 + 1;
                if idx >= num_coeffs as i32 {
                    break;
                }
                let mut val = get_code(gb, coeff_type != 0, coeff_bits)?;
                val = val.wrapping_add(1);
                if val >= 0x10000 {
                    return Err(AVERROR_INVALIDDATA);
                }
                block[scan[idx as usize] as usize] = val as i16;
                if idx >= num_coeffs as i32 - 1 {
                    break;
                }
            }
        }
    } else {
        for mb in 0..slice_width {
            let block = &mut dst[mb * num_coeffs..(mb + 1) * num_coeffs];
            for idx in 0..num_coeffs {
                let val = get_code(gb, coeff_type != 0, coeff_bits)?;
                if val >= 0x10000 {
                    return Err(AVERROR_INVALIDDATA);
                }
                block[scan[idx] as usize] = val as i16;
            }
        }
    }
    Ok(())
}

/// `recombine_block` with the identity IDCT permutation.
fn recombine_block(dst: &mut [i16; 64], base: &mut usize, ext: &mut usize, data: &[i16]) {
    for i in 0..4 {
        for j in 0..4 {
            dst[i * 8 + j] = data[*base + j];
        }
        for j in 0..4 {
            dst[i * 8 + j + 4] = data[*ext + j];
        }
        *base += 4;
        *ext += 4;
    }
    for i in 4..8 {
        for j in 0..8 {
            dst[i * 8 + j] = data[*ext + j];
        }
        *ext += 8;
    }
}

/// `recombine_block_il` (interlaced) with the identity IDCT permutation.
fn recombine_block_il(
    dst: &mut [i16; 64],
    base: &mut usize,
    ext: &mut usize,
    block_no: usize,
    data: &[i16],
) {
    if block_no < 2 {
        for i in 0..8 {
            for j in 0..4 {
                dst[i * 8 + j] = data[*base + j];
            }
            for j in 0..4 {
                dst[i * 8 + j + 4] = data[*ext + j];
            }
            *base += 4;
            *ext += 4;
        }
    } else {
        for i in 0..64 {
            dst[i] = data[*ext + i];
        }
        *ext += 64;
    }
}

/// `unquant_block`.
fn unquant_block(block: &mut [i16; 64], q: i32, quant_matrix: &[u8; 64]) {
    for i in 0..64 {
        let val = block[i] as u16 as i32;
        let sign = val & 1;
        block[i] = ((((val >> 1) ^ -sign)
            .wrapping_mul(q)
            .wrapping_mul(quant_matrix[i] as i32))
            >> 4)
            .wrapping_add(sign) as i16;
    }
}

// --- 8x8 simple IDCT (ff_simple_idct_int16_8bit, BIT_DEPTH 8) -------------
//
// Port of `simple_idct_template.c` with `IN_IDCT_DEPTH == 16`: the block is
// `int16_t[64]`, the row pass stores back into `int16_t` and the column pass
// reads the truncated values and stores `int16_t` again.  All intermediates
// are 32-bit; C's unsigned/signed wrap is modelled with `wrapping_*`.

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

fn idct_row_cond_dc(row: &mut [i16; 8]) {
    // DC-only fast path: upstream tests ((AV_RN64A(row) & ~ROW0_MASK) |
    // AV_RN64A(row+4)) == 0, i.e. row[1..8] are all zero, and replicates
    // (row[0] << DC_SHIFT) & 0xffff as a 16-bit pattern.
    if row[1..].iter().all(|&v| v == 0) {
        let temp = ((row[0] as i32) * (1 << DC_SHIFT)) & 0xffff;
        row.fill(temp as i16);
        return;
    }

    let mut a0 = W4
        .wrapping_mul(row[0] as i32)
        .wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(row[2] as i32));
    a1 = a1.wrapping_add(W6.wrapping_mul(row[2] as i32));
    a2 = a2.wrapping_sub(W6.wrapping_mul(row[2] as i32));
    a3 = a3.wrapping_sub(W2.wrapping_mul(row[2] as i32));

    let mut b0 = W1.wrapping_mul(row[1] as i32);
    let mut b1 = W3.wrapping_mul(row[1] as i32);
    let mut b2 = W5.wrapping_mul(row[1] as i32);
    let mut b3 = W7.wrapping_mul(row[1] as i32);

    b0 = b0.wrapping_add(W3.wrapping_mul(row[3] as i32));
    b1 = b1.wrapping_sub(W7.wrapping_mul(row[3] as i32));
    b2 = b2.wrapping_sub(W1.wrapping_mul(row[3] as i32));
    b3 = b3.wrapping_sub(W5.wrapping_mul(row[3] as i32));

    if row[4..].iter().any(|&v| v != 0) {
        a0 = a0
            .wrapping_add(W4.wrapping_mul(row[4] as i32))
            .wrapping_add(W6.wrapping_mul(row[6] as i32));
        a1 = a1
            .wrapping_sub(W4.wrapping_mul(row[4] as i32))
            .wrapping_sub(W2.wrapping_mul(row[6] as i32));
        a2 = a2
            .wrapping_sub(W4.wrapping_mul(row[4] as i32))
            .wrapping_add(W2.wrapping_mul(row[6] as i32));
        a3 = a3
            .wrapping_add(W4.wrapping_mul(row[4] as i32))
            .wrapping_sub(W6.wrapping_mul(row[6] as i32));

        b0 = b0
            .wrapping_add(W5.wrapping_mul(row[5] as i32))
            .wrapping_add(W7.wrapping_mul(row[7] as i32));
        b1 = b1
            .wrapping_sub(W1.wrapping_mul(row[5] as i32))
            .wrapping_sub(W5.wrapping_mul(row[7] as i32));
        b2 = b2
            .wrapping_add(W7.wrapping_mul(row[5] as i32))
            .wrapping_add(W3.wrapping_mul(row[7] as i32));
        b3 = b3
            .wrapping_add(W3.wrapping_mul(row[5] as i32))
            .wrapping_sub(W1.wrapping_mul(row[7] as i32));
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

fn idct_sparse_col(block: &mut [i16; 64], c: usize) {
    let col = |k: usize| block[k * 8 + c] as i32;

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

    block[0 * 8 + c] = (a0.wrapping_add(b0) >> COL_SHIFT) as i16;
    block[1 * 8 + c] = (a1.wrapping_add(b1) >> COL_SHIFT) as i16;
    block[2 * 8 + c] = (a2.wrapping_add(b2) >> COL_SHIFT) as i16;
    block[3 * 8 + c] = (a3.wrapping_add(b3) >> COL_SHIFT) as i16;
    block[4 * 8 + c] = (a3.wrapping_sub(b3) >> COL_SHIFT) as i16;
    block[5 * 8 + c] = (a2.wrapping_sub(b2) >> COL_SHIFT) as i16;
    block[6 * 8 + c] = (a1.wrapping_sub(b1) >> COL_SHIFT) as i16;
    block[7 * 8 + c] = (a0.wrapping_sub(b0) >> COL_SHIFT) as i16;
}

/// `ff_simple_idct_int16_8bit`: rows then columns, int16 storage throughout.
fn simple_idct_int16(block: &mut [i16; 64]) {
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row_cond_dc(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    for c in 0..8 {
        idct_sparse_col(block, c);
    }
}

/// `put_signed_pixels_clamped` (`libavcodec/idctdsp.c`).
fn put_signed_pixels_clamped(block: &[i16; 64], dst: &mut [u8], stride: usize) {
    for i in 0..8 {
        for j in 0..8 {
            let v = block[i * 8 + j];
            dst[i * stride + j] = if v < -128 {
                0
            } else if v > 127 {
                255
            } else {
                (v + 128) as u8
            };
        }
    }
}

/// Allocate a zeroed `Vec` without aborting on allocation failure.
fn try_zeroed_vec(len: usize) -> Result<Vec<u8>, i32> {
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| AVERROR_INVALIDDATA)?;
    v.resize(len, 0);
    Ok(v)
}

/// AIC decoder state (`AICContext`).
#[derive(Debug)]
pub struct AicDecoder {
    width: i32,
    height: i32,
    mb_width: usize,
    mb_height: usize,
    num_x_slices: usize,
    slice_width: usize,
    quant: i32,
    interlaced: bool,
    quant_matrix: [u8; 64],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for AicDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            num_x_slices: 0,
            slice_width: 0,
            quant: 0,
            interlaced: false,
            quant_matrix: [0; 64],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl AicDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `aic_decode_header`.
    fn decode_header(&mut self, src: &[u8], size: usize) -> Result<(), i32> {
        if src[0] != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if src[1] as usize != AIC_HDR_SIZE - 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_size = u32::from_be_bytes([src[2], src[3], src[4], src[5]]);
        let width = i32::from(u16::from_be_bytes([src[6], src[7]]));
        let height = i32::from(u16::from_be_bytes([src[8], src[9]]));
        if frame_size as u64 > size as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        if width != self.width || height != self.height {
            return Err(AVERROR_INVALIDDATA);
        }
        self.quant = src[15] as i32;
        self.interlaced = (src[16] >> 4) == 3;
        Ok(())
    }

    /// `aic_decode_slice`.
    fn decode_slice(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        src: &[u8],
        planes: &mut [Vec<u8>; 3],
        slice_data: &mut [i16],
    ) -> Result<(), i32> {
        let slice_width = self.slice_width.min(self.mb_width - mb_x);
        let last_row = mb_y != 0 && mb_y == self.mb_height - 1;

        let height = self.height as usize;
        let (y_pos, c_pos) = if last_row {
            (height - 16, (height + 1) / 2 - 8)
        } else {
            (mb_y * 16, mb_y * 8)
        };

        let ystride = self.mb_width * 16;
        let cstride = self.mb_width * 8;

        let mut gb = GetBitContext::init_get_bits(src);

        slice_data.fill(0);
        for band in 0..NUM_BANDS {
            let start = self.slice_width * AIC_BAND_OFF[band];
            let len = self.slice_width * AIC_NUM_BAND_COEFFS[band];
            aic_decode_coeffs(
                &mut gb,
                &mut slice_data[start..start + len],
                band,
                slice_width,
                !self.interlaced,
            )?;
        }

        let mut base_y = self.slice_width * AIC_BAND_OFF[0];
        let mut base_c = self.slice_width * AIC_BAND_OFF[1];
        let mut ext_y = self.slice_width * AIC_BAND_OFF[2];
        let mut ext_c = self.slice_width * AIC_BAND_OFF[3];

        let mut y_off = mb_x * 16 + y_pos * ystride;
        let mut c_off = [mb_x * 8 + c_pos * cstride, mb_x * 8 + c_pos * cstride];

        let mut block = [0i16; 64];

        for _mb in 0..slice_width {
            for blk in 0..4 {
                if !self.interlaced {
                    recombine_block(&mut block, &mut base_y, &mut ext_y, slice_data);
                } else {
                    recombine_block_il(&mut block, &mut base_y, &mut ext_y, blk, slice_data);
                }
                unquant_block(&mut block, self.quant, &self.quant_matrix);
                simple_idct_int16(&mut block);

                let (dst_off, put_stride) = if !self.interlaced {
                    (y_off + (blk >> 1) * 8 * ystride + (blk & 1) * 8, ystride)
                } else {
                    (y_off + (blk & 1) * 8 + (blk >> 1) * ystride, ystride * 2)
                };
                put_signed_pixels_clamped(&block, &mut planes[0][dst_off..], put_stride);
            }
            y_off += 16;

            for blk in 0..2 {
                recombine_block(&mut block, &mut base_c, &mut ext_c, slice_data);
                unquant_block(&mut block, self.quant, &self.quant_matrix);
                simple_idct_int16(&mut block);
                put_signed_pixels_clamped(&block, &mut planes[blk + 1][c_off[blk]..], cstride);
                c_off[blk] += 8;
            }
        }

        Ok(())
    }

    /// `aic_decode_frame`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let buf_size = data.len();
        if self.mb_width == 0 || self.mb_height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let slices = self
            .num_x_slices
            .checked_mul(self.mb_height)
            .ok_or(AVERROR_INVALIDDATA)?;
        let hdr_end = AIC_HDR_SIZE
            .checked_add(slices.checked_mul(2).ok_or(AVERROR_INVALIDDATA)?)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut off = (hdr_end + 3) & !3;

        if buf_size < off {
            return Err(AVERROR_INVALIDDATA);
        }

        self.decode_header(data, buf_size)?;

        let ystride = self.mb_width * 16;
        let cstride = self.mb_width * 8;
        let ysize = ystride
            .checked_mul(self.mb_height)
            .and_then(|v| v.checked_mul(16))
            .ok_or(AVERROR_INVALIDDATA)?;
        let csize = cstride
            .checked_mul(self.mb_height)
            .and_then(|v| v.checked_mul(8))
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut planes = [
            try_zeroed_vec(ysize)?,
            try_zeroed_vec(csize)?,
            try_zeroed_vec(csize)?,
        ];

        let table = &data[AIC_HDR_SIZE..hdr_end];

        let mut slice_data = vec![0i16; self.slice_width * AIC_BAND_COEFFS];

        for y in 0..self.mb_height {
            let mut x = 0;
            let mut tpos = y * self.num_x_slices * 2;
            while x < self.mb_width {
                let slice_size = u16::from_le_bytes([table[tpos], table[tpos + 1]]) as usize * 4;
                tpos += 2;
                if slice_size == 0 || slice_size + off > buf_size {
                    return Err(AVERROR_INVALIDDATA);
                }

                self.decode_slice(
                    x,
                    y,
                    &data[off..off + slice_size],
                    &mut planes,
                    &mut slice_data,
                )?;

                off += slice_size;
                x += self.slice_width;
            }
        }

        let [y, u, v] = planes;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = ystride as i32;
        frame.linesize[1] = cstride as i32;
        frame.linesize[2] = cstride as i32;
        frame.buf[0] = Some(AVBuffer::from_arc(Arc::new(y)));
        frame.buf[1] = Some(AVBuffer::from_arc(Arc::new(u)));
        frame.buf[2] = Some(AVBuffer::from_arc(Arc::new(v)));

        Ok(frame)
    }
}

impl Decoder for AicDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;

        // aic_decode_init: YUV420P, simple-IDCT permutation is identity.
        for i in 0..64 {
            self.quant_matrix[i] = AIC_QUANT_MATRIX[i];
        }

        self.mb_width = ((self.width as usize) + 15) >> 4;
        self.mb_height = ((self.height as usize) + 15) >> 4;

        self.num_x_slices = (self.mb_width + 15) >> 4;
        self.slice_width = 16;
        for i in 1..self.mb_width {
            if self.mb_width % i == 0 && self.mb_width / i <= 32 {
                self.slice_width = self.mb_width / i;
                self.num_x_slices = i;
                break;
            }
        }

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
                let mut frame = self.decode_frame(pkt.data())?;
                frame.pts = pkt.pts;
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AIC
    }

    fn name(&self) -> &'static str {
        "aic"
    }
}
