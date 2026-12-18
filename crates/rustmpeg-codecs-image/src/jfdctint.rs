//! Forward DCT - port of `libavcodec/jfdctint.c` (`jfdctint_template.c`,
//! the Independent JPEG Group's slow-but-accurate integer FDCT).
//!
//! Two instantiations exist upstream: `ff_jpeg_fdct_islow_8` (MJPEG and
//! friends) and `ff_jpeg_fdct_islow_10` (ProRes and other 9/10-bit codecs).
//! This module ports both from the same template; the only differences are
//! `PASS1_BITS` (4 vs 1) and `OUT_SHIFT` (4 vs 2), `CONST_BITS` is 13 in
//! both.
//!
//! All arithmetic is 32-bit two's complement with the C truncating casts;
//! the output block is `int16_t` exactly like the C template.

#![allow(clippy::similar_names)]

const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

const CONST_BITS: i32 = 13;

/// `MULTIPLY(var, const)` - the template's 32-bit unsigned product
/// truncated back to `int` for the high-bit-depth instantiations.
#[inline]
fn multiply(var: i32, c: i32) -> i32 {
    (var as u32).wrapping_mul(c as u32) as i32
}

/// `DESCALE(x, n)` - `RIGHT_SHIFT((int)(x) + (1 << ((n) - 1)), n)`.
#[inline]
fn descale(x: i32, n: i32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// `row_fdct`: pass 1 over the rows, results scaled by `2**PASS1_BITS`.
fn row_fdct(data: &mut [i16; 64], pass1_bits: i32) {
    let mut base = 0usize;
    for _ctr in (0..8).rev() {
        let d = |i: usize| data[base + i] as i32;
        let tmp0 = d(0) + d(7);
        let tmp7 = d(0) - d(7);
        let tmp1 = d(1) + d(6);
        let tmp6 = d(1) - d(6);
        let tmp2 = d(2) + d(5);
        let tmp5 = d(2) - d(5);
        let tmp3 = d(3) + d(4);
        let tmp4 = d(3) - d(4);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[base] = ((tmp10 + tmp11) * (1 << pass1_bits)) as i16;
        data[base + 4] = ((tmp10 - tmp11) * (1 << pass1_bits)) as i16;

        let mut z1 = multiply(tmp12 + tmp13, FIX_0_541196100);
        data[base + 2] = descale(
            z1 + multiply(tmp13, FIX_0_765366865),
            CONST_BITS - pass1_bits,
        ) as i16;
        data[base + 6] = descale(
            z1 + multiply(tmp12, -FIX_1_847759065),
            CONST_BITS - pass1_bits,
        ) as i16;

        z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = multiply(z3 + z4, FIX_1_175875602);

        let t4 = multiply(tmp4, FIX_0_298631336);
        let t5 = multiply(tmp5, FIX_2_053119869);
        let t6 = multiply(tmp6, FIX_3_072711026);
        let t7 = multiply(tmp7, FIX_1_501321110);
        z1 = multiply(z1, -FIX_0_899976223);
        z2 = multiply(z2, -FIX_2_562915447);
        z3 = multiply(z3, -FIX_1_961570560);
        z4 = multiply(z4, -FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        data[base + 7] = descale(
            t4.wrapping_add(z1).wrapping_add(z3),
            CONST_BITS - pass1_bits,
        ) as i16;
        data[base + 5] = descale(
            t5.wrapping_add(z2).wrapping_add(z4),
            CONST_BITS - pass1_bits,
        ) as i16;
        data[base + 3] = descale(
            t6.wrapping_add(z2).wrapping_add(z3),
            CONST_BITS - pass1_bits,
        ) as i16;
        data[base + 1] = descale(
            t7.wrapping_add(z1).wrapping_add(z4),
            CONST_BITS - pass1_bits,
        ) as i16;

        base += 8;
    }
}

/// `ff_jpeg_fdct_islow`: pass 2 over the columns (removes the PASS1_BITS
/// scaling, keeps the overall factor of 8).
fn col_fdct(data: &mut [i16; 64], out_shift: i32) {
    for base in 0..8usize {
        let d = |i: usize| data[base + 8 * i] as i32;
        let tmp0 = d(0) + d(7);
        let tmp7 = d(0) - d(7);
        let tmp1 = d(1) + d(6);
        let tmp6 = d(1) - d(6);
        let tmp2 = d(2) + d(5);
        let tmp5 = d(2) - d(5);
        let tmp3 = d(3) + d(4);
        let tmp4 = d(3) - d(4);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[base] = descale(tmp10 + tmp11, out_shift) as i16;
        data[base + 8 * 4] = descale(tmp10 - tmp11, out_shift) as i16;

        let mut z1 = multiply(tmp12 + tmp13, FIX_0_541196100);
        data[base + 8 * 2] = descale(
            z1 + multiply(tmp13, FIX_0_765366865),
            CONST_BITS + out_shift,
        ) as i16;
        data[base + 8 * 6] = descale(
            z1 + multiply(tmp12, -FIX_1_847759065),
            CONST_BITS + out_shift,
        ) as i16;

        z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = multiply(z3 + z4, FIX_1_175875602);

        let t4 = multiply(tmp4, FIX_0_298631336);
        let t5 = multiply(tmp5, FIX_2_053119869);
        let t6 = multiply(tmp6, FIX_3_072711026);
        let t7 = multiply(tmp7, FIX_1_501321110);
        z1 = multiply(z1, -FIX_0_899976223);
        z2 = multiply(z2, -FIX_2_562915447);
        z3 = multiply(z3, -FIX_1_961570560);
        z4 = multiply(z4, -FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        data[base + 8 * 7] =
            descale(t4.wrapping_add(z1).wrapping_add(z3), CONST_BITS + out_shift) as i16;
        data[base + 8 * 5] =
            descale(t5.wrapping_add(z2).wrapping_add(z4), CONST_BITS + out_shift) as i16;
        data[base + 8 * 3] =
            descale(t6.wrapping_add(z2).wrapping_add(z3), CONST_BITS + out_shift) as i16;
        data[base + 8 * 1] =
            descale(t7.wrapping_add(z1).wrapping_add(z4), CONST_BITS + out_shift) as i16;
    }
}

fn fdct_islow(data: &mut [i16; 64], pass1_bits: i32, out_shift: i32) {
    row_fdct(data, pass1_bits);
    col_fdct(data, out_shift);
}

/// `ff_jpeg_fdct_islow_8` (8-bit samples, `PASS1_BITS = 4`).
pub fn jpeg_fdct_islow_8(data: &mut [i16; 64]) {
    fdct_islow(data, 4, 4);
}

/// `ff_jpeg_fdct_islow_10` (9/10-bit samples, `PASS1_BITS = 1`).
pub fn jpeg_fdct_islow_10(data: &mut [i16; 64]) {
    fdct_islow(data, 1, 2);
}
