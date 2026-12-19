//! Floating-point AAN forward DCT.
//!
//! Literal port of `libavcodec/faandct.c` (FFmpeg release/9.1), the AAN
//! (Arai-Agui-Nakajima) forward DCT used by the MPEG-4 encoder.
//!
//! # Float-precision traps
//!
//! The C code is written in `float` but several constants are `double`
//! literals, so plain statements silently promote to double and round back:
//!
//! - `tmp12 *= A1;` multiplies a `float` by a `double`.
//! - `z2 = tmp4*(A2+A5) - tmp6*A5;` is a double expression assigned to a
//!   `float`.
//! - `postscale[]` is initialised from double products and stored as float.
//!
//! Each of those is reproduced here with explicit `f64` intermediate math and
//! a final `as f32` round, which is exactly what the C compiler does. All
//! integer additions (`data[a] + data[b]`) happen in `int` before the float
//! assignment, hence the `i32` sums.

// Numeric literals and local variable names mirror the C source verbatim
// (literal port); readability lints are not useful here.
#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::many_single_char_names)]
// The C implementation intentionally mixes signed/unsigned and float/int
// conversions; every cast below reproduces those exact semantics.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::identity_op)]

const B0: f64 = 1.000000000000000000000000000000000000;
const B1: f64 = 0.720959822006947913789091890943021267; // (cos(pi*1/16)sqrt(2))^-1
const B2: f64 = 0.765366864730179543456919968060797734; // (cos(pi*2/16)sqrt(2))^-1
const B3: f64 = 0.850430094767256448766702844371412325; // (cos(pi*3/16)sqrt(2))^-1
const B4: f64 = 1.000000000000000000000000000000000000; // (cos(pi*4/16)sqrt(2))^-1
const B5: f64 = 1.272758580572833938461007018281767032; // (cos(pi*5/16)sqrt(2))^-1
const B6: f64 = 1.847759065022573512256366378793576574; // (cos(pi*6/16)sqrt(2))^-1
const B7: f64 = 3.624509785411551372409941227504289587; // (cos(pi*7/16)sqrt(2))^-1

const A1: f64 = std::f64::consts::FRAC_1_SQRT_2; // cos(pi*4/16)
const A2: f64 = 0.54119610014619698435; // cos(pi*6/16)sqrt(2)
const A5: f64 = 0.38268343236508977170; // cos(pi*6/16)
const A4: f64 = 1.30656296487637652774; // cos(pi*2/16)sqrt(2)

/// `postscale[64]`: double products stored into `float`.
pub static POSTSCALE: [f32; 64] = [
    (B0 * B0) as f32,
    (B0 * B1) as f32,
    (B0 * B2) as f32,
    (B0 * B3) as f32,
    (B0 * B4) as f32,
    (B0 * B5) as f32,
    (B0 * B6) as f32,
    (B0 * B7) as f32,
    (B1 * B0) as f32,
    (B1 * B1) as f32,
    (B1 * B2) as f32,
    (B1 * B3) as f32,
    (B1 * B4) as f32,
    (B1 * B5) as f32,
    (B1 * B6) as f32,
    (B1 * B7) as f32,
    (B2 * B0) as f32,
    (B2 * B1) as f32,
    (B2 * B2) as f32,
    (B2 * B3) as f32,
    (B2 * B4) as f32,
    (B2 * B5) as f32,
    (B2 * B6) as f32,
    (B2 * B7) as f32,
    (B3 * B0) as f32,
    (B3 * B1) as f32,
    (B3 * B2) as f32,
    (B3 * B3) as f32,
    (B3 * B4) as f32,
    (B3 * B5) as f32,
    (B3 * B6) as f32,
    (B3 * B7) as f32,
    (B4 * B0) as f32,
    (B4 * B1) as f32,
    (B4 * B2) as f32,
    (B4 * B3) as f32,
    (B4 * B4) as f32,
    (B4 * B5) as f32,
    (B4 * B6) as f32,
    (B4 * B7) as f32,
    (B5 * B0) as f32,
    (B5 * B1) as f32,
    (B5 * B2) as f32,
    (B5 * B3) as f32,
    (B5 * B4) as f32,
    (B5 * B5) as f32,
    (B5 * B6) as f32,
    (B5 * B7) as f32,
    (B6 * B0) as f32,
    (B6 * B1) as f32,
    (B6 * B2) as f32,
    (B6 * B3) as f32,
    (B6 * B4) as f32,
    (B6 * B5) as f32,
    (B6 * B6) as f32,
    (B6 * B7) as f32,
    (B7 * B0) as f32,
    (B7 * B1) as f32,
    (B7 * B2) as f32,
    (B7 * B3) as f32,
    (B7 * B4) as f32,
    (B7 * B5) as f32,
    (B7 * B6) as f32,
    (B7 * B7) as f32,
];

/// C `lrintf()` followed by assignment to `int16_t`.
///
/// `lrintf` rounds to nearest with ties to even under the default rounding
/// mode and yields a `long`; storing it into `int16_t` truncates the low 16
/// bits.
#[inline]
fn lrintf_i16(x: f32) -> i16 {
    (x.round_ties_even() as i32) as i16
}

fn row_fdct(temp: &mut [f32; 64], data: &[i16; 64]) {
    for i in (0..64).step_by(8) {
        // int + int, then assigned to float
        let tmp0 = (i32::from(data[i]) + i32::from(data[7 + i])) as f32;
        let tmp7 = (i32::from(data[i]) - i32::from(data[7 + i])) as f32;
        let tmp1 = (i32::from(data[1 + i]) + i32::from(data[6 + i])) as f32;
        let tmp6 = (i32::from(data[1 + i]) - i32::from(data[6 + i])) as f32;
        let tmp2 = (i32::from(data[2 + i]) + i32::from(data[5 + i])) as f32;
        let tmp5 = (i32::from(data[2 + i]) - i32::from(data[5 + i])) as f32;
        let tmp3 = (i32::from(data[3 + i]) + i32::from(data[4 + i])) as f32;
        let tmp4 = (i32::from(data[3 + i]) - i32::from(data[4 + i])) as f32;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        temp[i] = tmp10 + tmp11;
        temp[4 + i] = tmp10 - tmp11;

        let tmp12 = (f64::from(tmp12 + tmp13) * A1) as f32;
        temp[2 + i] = tmp13 + tmp12;
        temp[6 + i] = tmp13 - tmp12;

        let tmp4 = tmp4 + tmp5;
        let tmp5 = tmp5 + tmp6;
        let tmp6 = tmp6 + tmp7;

        let z2 = (f64::from(tmp4) * (A2 + A5) - f64::from(tmp6) * A5) as f32;
        let z4 = (f64::from(tmp6) * (A4 - A5) + f64::from(tmp4) * A5) as f32;

        let tmp5 = (f64::from(tmp5) * A1) as f32;

        let z11 = tmp7 + tmp5;
        let z13 = tmp7 - tmp5;

        temp[5 + i] = z13 + z2;
        temp[3 + i] = z13 - z2;
        temp[1 + i] = z11 + z4;
        temp[7 + i] = z11 - z4;
    }
}

/// `ff_faandct`: AAN forward DCT on a 8x8 block of `int16_t`.
pub fn ff_faandct(data: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    row_fdct(&mut temp, data);

    for i in 0..8 {
        let tmp0 = temp[i] + temp[8 * 7 + i];
        let tmp7 = temp[i] - temp[8 * 7 + i];
        let tmp1 = temp[8 + i] + temp[8 * 6 + i];
        let tmp6 = temp[8 + i] - temp[8 * 6 + i];
        let tmp2 = temp[8 * 2 + i] + temp[8 * 5 + i];
        let tmp5 = temp[8 * 2 + i] - temp[8 * 5 + i];
        let tmp3 = temp[8 * 3 + i] + temp[8 * 4 + i];
        let tmp4 = temp[8 * 3 + i] - temp[8 * 4 + i];

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[i] = lrintf_i16(POSTSCALE[i] * (tmp10 + tmp11));
        data[8 * 4 + i] = lrintf_i16(POSTSCALE[8 * 4 + i] * (tmp10 - tmp11));

        let tmp12 = (f64::from(tmp12 + tmp13) * A1) as f32;
        data[8 * 2 + i] = lrintf_i16(POSTSCALE[8 * 2 + i] * (tmp13 + tmp12));
        data[8 * 6 + i] = lrintf_i16(POSTSCALE[8 * 6 + i] * (tmp13 - tmp12));

        let tmp4 = tmp4 + tmp5;
        let tmp5 = tmp5 + tmp6;
        let tmp6 = tmp6 + tmp7;

        let z2 = (f64::from(tmp4) * (A2 + A5) - f64::from(tmp6) * A5) as f32;
        let z4 = (f64::from(tmp6) * (A4 - A5) + f64::from(tmp4) * A5) as f32;

        let tmp5 = (f64::from(tmp5) * A1) as f32;

        let z11 = tmp7 + tmp5;
        let z13 = tmp7 - tmp5;

        data[8 * 5 + i] = lrintf_i16(POSTSCALE[8 * 5 + i] * (z13 + z2));
        data[8 * 3 + i] = lrintf_i16(POSTSCALE[8 * 3 + i] * (z13 - z2));
        data[8 * 1 + i] = lrintf_i16(POSTSCALE[8 * 1 + i] * (z11 + z4));
        data[8 * 7 + i] = lrintf_i16(POSTSCALE[8 * 7 + i] * (z11 - z4));
    }
}

/// `ff_faandct248`: AAN forward DCT laid out for 2/4/8 subsampled blocks.
pub fn ff_faandct248(data: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    row_fdct(&mut temp, data);

    for i in 0..8 {
        let tmp0 = temp[i] + temp[8 + i];
        let tmp1 = temp[8 * 2 + i] + temp[8 * 3 + i];
        let tmp2 = temp[8 * 4 + i] + temp[8 * 5 + i];
        let tmp3 = temp[8 * 6 + i] + temp[8 * 7 + i];
        let tmp4 = temp[i] - temp[8 + i];
        let tmp5 = temp[8 * 2 + i] - temp[8 * 3 + i];
        let tmp6 = temp[8 * 4 + i] - temp[8 * 5 + i];
        let tmp7 = temp[8 * 6 + i] - temp[8 * 7 + i];

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;

        data[i] = lrintf_i16(POSTSCALE[i] * (tmp10 + tmp11));
        data[8 * 4 + i] = lrintf_i16(POSTSCALE[8 * 4 + i] * (tmp10 - tmp11));

        let tmp12 = (f64::from(tmp12 + tmp13) * A1) as f32;
        data[8 * 2 + i] = lrintf_i16(POSTSCALE[8 * 2 + i] * (tmp13 + tmp12));
        data[8 * 6 + i] = lrintf_i16(POSTSCALE[8 * 6 + i] * (tmp13 - tmp12));

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;

        data[8 * 1 + i] = lrintf_i16(POSTSCALE[i] * (tmp10 + tmp11));
        data[8 * 5 + i] = lrintf_i16(POSTSCALE[8 * 4 + i] * (tmp10 - tmp11));

        let tmp12 = (f64::from(tmp12 + tmp13) * A1) as f32;
        data[8 * 3 + i] = lrintf_i16(POSTSCALE[8 * 2 + i] * (tmp13 + tmp12));
        data[8 * 7 + i] = lrintf_i16(POSTSCALE[8 * 6 + i] * (tmp13 - tmp12));
    }
}
