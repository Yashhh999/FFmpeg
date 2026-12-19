//! Reference double-precision DCT used by codec tests.
//!
//! Literal port of `libavcodec/dctref.c` (FFmpeg release/9.1). The C module
//! keeps the cosine coefficient table in a static array filled by
//! `ff_ref_dct_init()`; here it lives in a [`OnceLock`] and every entry point
//! initialises it on first use.
//!
//! The C code stores results back into `short` via an implicit
//! `double -> short` conversion. On the x86-64 oracle build that compiles to
//! `cvttsd2si` (double to 32-bit int, out-of-range gives `INT_MIN`) followed
//! by a 16-bit truncation, which is what [`c_double_to_i16`] reproduces.

// Numeric literals mirror the C source verbatim (literal port).
#![allow(clippy::unreadable_literal)]
// The C implementation intentionally mixes signed/unsigned and float/int
// conversions; every cast below reproduces those exact semantics.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::doc_markdown)]

use std::sync::OnceLock;

static COEFFICIENTS: OnceLock<[f64; 64]> = OnceLock::new();

/// The 8x8 DCT coefficient table (`coefficients` in `dctref.c`).
#[must_use]
pub fn coefficients() -> &'static [f64; 64] {
    COEFFICIENTS.get_or_init(|| {
        let mut coefficients = [0.0f64; 64];
        for j in 0..8usize {
            coefficients[j] = 0.125f64.sqrt();
            for i in (8..64).step_by(8) {
                coefficients[i + j] =
                    0.5 * ((i as f64) * (j as f64 + 0.5) * std::f64::consts::PI / 64.0).cos();
            }
        }
        coefficients
    })
}

/// Initialise the double precision discrete cosine transform functions.
pub fn ff_ref_dct_init() {
    let _ = coefficients();
}

/// C's `double -> short` conversion as compiled for the x86-64 oracle.
fn c_double_to_i16(v: f64) -> i16 {
    let i: i32 = if v.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&v) {
        i32::MIN
    } else {
        v as i32
    };
    i as i16
}

/// Transform an 8x8 block of data with the double precision forward DCT.
pub fn ff_ref_fdct(block: &mut [i16; 64]) {
    /* implement the equation: block = coefficients * block * coefficients' */
    let coefficients = coefficients();
    let mut out = [0.0f64; 64];

    /* out = coefficients * block */
    for i in (0..64).step_by(8) {
        for j in 0..8 {
            let mut tmp = 0.0f64;
            for k in 0..8 {
                tmp += coefficients[i + k] * f64::from(block[k * 8 + j]);
            }
            out[i + j] = tmp * 8.0;
        }
    }

    /* block = out * (coefficients') */
    for j in 0..8 {
        for i in (0..64).step_by(8) {
            let mut tmp = 0.0f64;
            for k in 0..8 {
                tmp += out[i + k] * coefficients[j * 8 + k];
            }
            block[i + j] = c_double_to_i16((tmp + 0.499999999999).floor());
        }
    }
}

/// Transform an 8x8 block of data with the double precision inverse DCT.
pub fn ff_ref_idct(block: &mut [i16; 64]) {
    /* implement the equation: block = (coefficients') * block * coefficients */
    let coefficients = coefficients();
    let mut out = [0.0f64; 64];

    /* out = block * coefficients */
    for i in (0..64).step_by(8) {
        for j in 0..8 {
            let mut tmp = 0.0f64;
            for k in 0..8 {
                tmp += f64::from(block[i + k]) * coefficients[k * 8 + j];
            }
            out[i + j] = tmp;
        }
    }

    /* block = (coefficients') * out */
    for i in 0..8 {
        for j in 0..8 {
            let mut tmp = 0.0f64;
            for k in (0..64).step_by(8) {
                tmp += coefficients[k + i] * out[k + j];
            }
            block[i * 8 + j] = c_double_to_i16((tmp + 0.5).floor());
        }
    }
}
