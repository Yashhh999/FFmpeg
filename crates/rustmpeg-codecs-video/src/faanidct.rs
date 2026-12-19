//! Floating-point AAN inverse IDCT.
//!
//! Literal port of `libavcodec/faanidct.c` (FFmpeg release/9.1).
//!
//! As in the C original, `FLOAT` is `float` but the constant tables are
//! initialised from `double` expressions, and expressions that mix a `float`
//! variable with a `double` constant are evaluated in double and rounded back
//! to float on assignment. Those spots use explicit `f64` math plus `as f32`
//! here. `lrintf()` results are converted to `int16_t` / `uint8_t` exactly as
//! C does (nearest-even rounding, then truncation / saturation).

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
#![allow(clippy::approx_constant)]

const B0: f64 = 1.0000000000000000000000;
const B1: f64 = 1.3870398453221474618216; // cos(pi*1/16)sqrt(2)
const B2: f64 = 1.3065629648763765278566; // cos(pi*2/16)sqrt(2)
const B3: f64 = 1.1758756024193587169745; // cos(pi*3/16)sqrt(2)
const B4: f64 = 1.0000000000000000000000; // cos(pi*4/16)sqrt(2)
const B5: f64 = 0.7856949583871021812779; // cos(pi*5/16)sqrt(2)
const B6: f64 = 0.5411961001461969843997; // cos(pi*6/16)sqrt(2)
const B7: f64 = 0.2758993792829430123360; // cos(pi*7/16)sqrt(2)

const A4: f64 = 0.70710678118654752438; // cos(pi*4/16)
const A2: f64 = 0.92387953251128675613; // cos(pi*2/16)

/// `prescale[64]`: double expressions stored into `float`.
pub static PRESCALE: [f32; 64] = [
    (B0 * B0 / 8.0) as f32,
    (B0 * B1 / 8.0) as f32,
    (B0 * B2 / 8.0) as f32,
    (B0 * B3 / 8.0) as f32,
    (B0 * B4 / 8.0) as f32,
    (B0 * B5 / 8.0) as f32,
    (B0 * B6 / 8.0) as f32,
    (B0 * B7 / 8.0) as f32,
    (B1 * B0 / 8.0) as f32,
    (B1 * B1 / 8.0) as f32,
    (B1 * B2 / 8.0) as f32,
    (B1 * B3 / 8.0) as f32,
    (B1 * B4 / 8.0) as f32,
    (B1 * B5 / 8.0) as f32,
    (B1 * B6 / 8.0) as f32,
    (B1 * B7 / 8.0) as f32,
    (B2 * B0 / 8.0) as f32,
    (B2 * B1 / 8.0) as f32,
    (B2 * B2 / 8.0) as f32,
    (B2 * B3 / 8.0) as f32,
    (B2 * B4 / 8.0) as f32,
    (B2 * B5 / 8.0) as f32,
    (B2 * B6 / 8.0) as f32,
    (B2 * B7 / 8.0) as f32,
    (B3 * B0 / 8.0) as f32,
    (B3 * B1 / 8.0) as f32,
    (B3 * B2 / 8.0) as f32,
    (B3 * B3 / 8.0) as f32,
    (B3 * B4 / 8.0) as f32,
    (B3 * B5 / 8.0) as f32,
    (B3 * B6 / 8.0) as f32,
    (B3 * B7 / 8.0) as f32,
    (B4 * B0 / 8.0) as f32,
    (B4 * B1 / 8.0) as f32,
    (B4 * B2 / 8.0) as f32,
    (B4 * B3 / 8.0) as f32,
    (B4 * B4 / 8.0) as f32,
    (B4 * B5 / 8.0) as f32,
    (B4 * B6 / 8.0) as f32,
    (B4 * B7 / 8.0) as f32,
    (B5 * B0 / 8.0) as f32,
    (B5 * B1 / 8.0) as f32,
    (B5 * B2 / 8.0) as f32,
    (B5 * B3 / 8.0) as f32,
    (B5 * B4 / 8.0) as f32,
    (B5 * B5 / 8.0) as f32,
    (B5 * B6 / 8.0) as f32,
    (B5 * B7 / 8.0) as f32,
    (B6 * B0 / 8.0) as f32,
    (B6 * B1 / 8.0) as f32,
    (B6 * B2 / 8.0) as f32,
    (B6 * B3 / 8.0) as f32,
    (B6 * B4 / 8.0) as f32,
    (B6 * B5 / 8.0) as f32,
    (B6 * B6 / 8.0) as f32,
    (B6 * B7 / 8.0) as f32,
    (B7 * B0 / 8.0) as f32,
    (B7 * B1 / 8.0) as f32,
    (B7 * B2 / 8.0) as f32,
    (B7 * B3 / 8.0) as f32,
    (B7 * B4 / 8.0) as f32,
    (B7 * B5 / 8.0) as f32,
    (B7 * B6 / 8.0) as f32,
    (B7 * B7 / 8.0) as f32,
];

#[inline]
fn lrintf_i16(x: f32) -> i16 {
    (x.round_ties_even() as i32) as i16
}

#[inline]
fn lrintf_i32(x: f32) -> i32 {
    x.round_ties_even() as i32
}

#[inline]
fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

#[allow(clippy::too_many_arguments)]
fn p8idct(
    data: &mut [i16; 64],
    temp: &mut [f32; 64],
    dest: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    ty: i32,
) {
    for i in (0..y * 8).step_by(y) {
        let s17 = temp[x + i] + temp[7 * x + i];
        let d17 = temp[x + i] - temp[7 * x + i];
        let s53 = temp[5 * x + i] + temp[3 * x + i];
        let d53 = temp[5 * x + i] - temp[3 * x + i];

        let od07 = s17 + s53;
        let od25 = (f64::from(s17 - s53) * (2.0 * A4)) as f32;

        let od34 = (f64::from(d17) * (2.0 * (B6 - A2)) - f64::from(d53) * (2.0 * A2)) as f32;
        let od16 = (f64::from(d53) * (2.0 * (A2 - B2)) + f64::from(d17) * (2.0 * A2)) as f32;

        let od16 = od16 - od07;
        let od25 = od25 - od16;
        let od34 = od34 + od25;

        let s26 = temp[2 * x + i] + temp[6 * x + i];
        let d26 = temp[2 * x + i] - temp[6 * x + i];
        let d26 = (f64::from(d26) * (2.0 * A4)) as f32;
        let d26 = d26 - s26;

        let s04 = temp[i] + temp[4 * x + i];
        let d04 = temp[i] - temp[4 * x + i];

        let os07 = s04 + s26;
        let os34 = s04 - s26;
        let os16 = d04 + d26;
        let os25 = d04 - d26;

        if ty == 0 {
            temp[i] = os07 + od07;
            temp[7 * x + i] = os07 - od07;
            temp[1 * x + i] = os16 + od16;
            temp[6 * x + i] = os16 - od16;
            temp[2 * x + i] = os25 + od25;
            temp[5 * x + i] = os25 - od25;
            temp[3 * x + i] = os34 - od34;
            temp[4 * x + i] = os34 + od34;
        } else if ty == 1 {
            data[i] = lrintf_i16(os07 + od07);
            data[7 * x + i] = lrintf_i16(os07 - od07);
            data[1 * x + i] = lrintf_i16(os16 + od16);
            data[6 * x + i] = lrintf_i16(os16 - od16);
            data[2 * x + i] = lrintf_i16(os25 + od25);
            data[5 * x + i] = lrintf_i16(os25 - od25);
            data[3 * x + i] = lrintf_i16(os34 - od34);
            data[4 * x + i] = lrintf_i16(os34 + od34);
        } else if ty == 2 {
            dest[i] = clip_uint8(i32::from(dest[i]) + lrintf_i32(os07 + od07));
            dest[7 * stride + i] =
                clip_uint8(i32::from(dest[7 * stride + i]) + lrintf_i32(os07 - od07));
            dest[1 * stride + i] =
                clip_uint8(i32::from(dest[1 * stride + i]) + lrintf_i32(os16 + od16));
            dest[6 * stride + i] =
                clip_uint8(i32::from(dest[6 * stride + i]) + lrintf_i32(os16 - od16));
            dest[2 * stride + i] =
                clip_uint8(i32::from(dest[2 * stride + i]) + lrintf_i32(os25 + od25));
            dest[5 * stride + i] =
                clip_uint8(i32::from(dest[5 * stride + i]) + lrintf_i32(os25 - od25));
            dest[3 * stride + i] =
                clip_uint8(i32::from(dest[3 * stride + i]) + lrintf_i32(os34 - od34));
            dest[4 * stride + i] =
                clip_uint8(i32::from(dest[4 * stride + i]) + lrintf_i32(os34 + od34));
        } else {
            dest[i] = clip_uint8(lrintf_i32(os07 + od07));
            dest[7 * stride + i] = clip_uint8(lrintf_i32(os07 - od07));
            dest[1 * stride + i] = clip_uint8(lrintf_i32(os16 + od16));
            dest[6 * stride + i] = clip_uint8(lrintf_i32(os16 - od16));
            dest[2 * stride + i] = clip_uint8(lrintf_i32(os25 + od25));
            dest[5 * stride + i] = clip_uint8(lrintf_i32(os25 - od25));
            dest[3 * stride + i] = clip_uint8(lrintf_i32(os34 - od34));
            dest[4 * stride + i] = clip_uint8(lrintf_i32(os34 + od34));
        }
    }
}

/// `ff_faanidct`: AAN inverse IDCT in place on an 8x8 block.
pub fn ff_faanidct(block: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    for i in 0..64 {
        temp[i] = f32::from(block[i]) * PRESCALE[i];
    }

    let mut data = *block;
    let mut dummy = [0u8; 64];
    p8idct(&mut data, &mut temp, &mut dummy, 0, 1, 8, 0);
    p8idct(&mut data, &mut temp, &mut dummy, 0, 8, 1, 1);
    *block = data;
}

/// `ff_faanidct_add`: AAN inverse IDCT added onto `dest`.
pub fn ff_faanidct_add(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    for i in 0..64 {
        temp[i] = f32::from(block[i]) * PRESCALE[i];
    }

    let mut data = *block;
    p8idct(&mut data, &mut temp, dest, 0, 1, 8, 0);
    p8idct(&mut data, &mut temp, dest, line_size, 8, 1, 2);
    *block = data;
}

/// `ff_faanidct_put`: AAN inverse IDCT stored to `dest`.
pub fn ff_faanidct_put(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    for i in 0..64 {
        temp[i] = f32::from(block[i]) * PRESCALE[i];
    }

    let mut data = *block;
    p8idct(&mut data, &mut temp, dest, 0, 1, 8, 0);
    p8idct(&mut data, &mut temp, dest, line_size, 8, 1, 3);
    *block = data;
}
