#![allow(clippy::many_single_char_names)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::doc_markdown)]
//! IJG inverse DCT used by the JPEG/MJPEG decoders.
//!
//! Literal port of `libavcodec/jrevdct.c` (FFmpeg release/9.1), itself derived
//! from the Independent JPEG Group's `jrevdct.c`.
//!
//! # Structure
//!
//! The C file repeats the even/odd butterfly verbatim in the row pass and the
//! column pass (only the final descale differs). The two copies were compared
//! line by line against the C source; the single textual difference
//! (`z3 = d7; z5 = MULTIPLY(z3 + z4, ...)` vs `z5 = MULTIPLY(d7 + z4, ...)`)
//! is semantically neutral because `z3` is overwritten before use. The port
//! therefore keeps one [`idct_8x8_1d`] helper and applies it to rows and
//! columns exactly like the C code.
//!
//! # Integer-overflow traps
//!
//! The C code relies on 32-bit two's-complement wrap-around (signed overflow
//! is UB in C, but every supported compiler wraps). Rust would panic in debug
//! builds, so every addition, subtraction, negation and multiplication uses
//! the `wrapping_*` form. `DESCALE()` is `(x + (1 << (n - 1))) >> n` with an
//! arithmetic shift, reproduced with `wrapping_add` and Rust's `i32 >>`
//! (arithmetic). Casts back to `int16_t` are Rust `as i16` (truncating).


/// `CONST_BITS`.
const CONST_BITS: u32 = 13;
/// `PASS1_BITS` (EIGHT_BIT_SAMPLES).
const PASS1_BITS: u32 = 2;
/// `CONST_SCALE` = `1 << CONST_BITS`.
const CONST_SCALE: i32 = 1 << CONST_BITS;

// The precomputed `FIX(...)` constants, verbatim from jrevdct.c.
const FIX_0_211164243: i32 = 1730;
const FIX_0_275899380: i32 = 2260;
const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_509795579: i32 = 4176;
const FIX_0_541196100: i32 = 4433;
const FIX_0_601344887: i32 = 4926;
const FIX_0_765366865: i32 = 6270;
const FIX_0_785694958: i32 = 6436;
const FIX_0_899976223: i32 = 7373;
const FIX_1_061594337: i32 = 8697;
const FIX_1_111140466: i32 = 9102;
const FIX_1_175875602: i32 = 9633;
const FIX_1_306562965: i32 = 10703;
const FIX_1_387039845: i32 = 11363;
const FIX_1_451774981: i32 = 11893;
const FIX_1_501321110: i32 = 12299;
const FIX_1_662939225: i32 = 13623;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_172734803: i32 = 17799;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

/// `MULTIPLY(var, const)` in wrapping 32-bit arithmetic.
#[inline]
fn multiply(var: i32, constant: i32) -> i32 {
    var.wrapping_mul(constant)
}

/// `DESCALE(x, n)` = `(x + (1 << (n - 1))) >> n`.
#[inline]
fn descale(x: i32, n: u32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// The odd part of the 8-point IDCT (figure 8 of the IJG comments), exactly
/// as written in `jrevdct.c`.
#[inline]
fn idct_odd(d1: i32, d3: i32, d5: i32, d7: i32) -> (i32, i32, i32, i32) {
    let (mut z1, mut z2, mut z3, mut z4, mut z5);
    let (mut tmp0, mut tmp1, mut tmp2, mut tmp3);

    if d7 != 0 {
        if d5 != 0 {
            if d3 != 0 {
                if d1 != 0 {
                    // d1 != 0, d3 != 0, d5 != 0, d7 != 0
                    z1 = d7.wrapping_add(d1);
                    z2 = d5.wrapping_add(d3);
                    z3 = d7.wrapping_add(d3);
                    z4 = d5.wrapping_add(d1);
                    z5 = multiply(z3.wrapping_add(z4), FIX_1_175875602);

                    tmp0 = multiply(d7, FIX_0_298631336);
                    tmp1 = multiply(d5, FIX_2_053119869);
                    tmp2 = multiply(d3, FIX_3_072711026);
                    tmp3 = multiply(d1, FIX_1_501321110);
                    z1 = multiply(z1.wrapping_neg(), FIX_0_899976223);
                    z2 = multiply(z2.wrapping_neg(), FIX_2_562915447);
                    z3 = multiply(z3.wrapping_neg(), FIX_1_961570560);
                    z4 = multiply(z4.wrapping_neg(), FIX_0_390180644);

                    z3 = z3.wrapping_add(z5);
                    z4 = z4.wrapping_add(z5);

                    tmp0 = tmp0.wrapping_add(z1.wrapping_add(z3));
                    tmp1 = tmp1.wrapping_add(z2.wrapping_add(z4));
                    tmp2 = tmp2.wrapping_add(z2.wrapping_add(z3));
                    tmp3 = tmp3.wrapping_add(z1.wrapping_add(z4));
                } else {
                    // d1 == 0, d3 != 0, d5 != 0, d7 != 0
                    z2 = d5.wrapping_add(d3);
                    z3 = d7.wrapping_add(d3);
                    z5 = multiply(z3.wrapping_add(d5), FIX_1_175875602);

                    tmp0 = multiply(d7, FIX_0_298631336);
                    tmp1 = multiply(d5, FIX_2_053119869);
                    tmp2 = multiply(d3, FIX_3_072711026);
                    z1 = multiply(d7.wrapping_neg(), FIX_0_899976223);
                    z2 = multiply(z2.wrapping_neg(), FIX_2_562915447);
                    z3 = multiply(z3.wrapping_neg(), FIX_1_961570560);
                    z4 = multiply(d5.wrapping_neg(), FIX_0_390180644);

                    z3 = z3.wrapping_add(z5);
                    z4 = z4.wrapping_add(z5);

                    tmp0 = tmp0.wrapping_add(z1.wrapping_add(z3));
                    tmp1 = tmp1.wrapping_add(z2.wrapping_add(z4));
                    tmp2 = tmp2.wrapping_add(z2.wrapping_add(z3));
                    tmp3 = z1.wrapping_add(z4);
                }
            } else {
                if d1 != 0 {
                    // d1 != 0, d3 == 0, d5 != 0, d7 != 0
                    z1 = d7.wrapping_add(d1);
                    z4 = d5.wrapping_add(d1);
                    z5 = multiply(d7.wrapping_add(z4), FIX_1_175875602);

                    tmp0 = multiply(d7, FIX_0_298631336);
                    tmp1 = multiply(d5, FIX_2_053119869);
                    tmp3 = multiply(d1, FIX_1_501321110);
                    z1 = multiply(z1.wrapping_neg(), FIX_0_899976223);
                    z2 = multiply(d5.wrapping_neg(), FIX_2_562915447);
                    z3 = multiply(d7.wrapping_neg(), FIX_1_961570560);
                    z4 = multiply(z4.wrapping_neg(), FIX_0_390180644);

                    z3 = z3.wrapping_add(z5);
                    z4 = z4.wrapping_add(z5);

                    tmp0 = tmp0.wrapping_add(z1.wrapping_add(z3));
                    tmp1 = tmp1.wrapping_add(z2.wrapping_add(z4));
                    tmp2 = z2.wrapping_add(z3);
                    tmp3 = tmp3.wrapping_add(z1.wrapping_add(z4));
                } else {
                    // d1 == 0, d3 == 0, d5 != 0, d7 != 0
                    tmp0 = multiply(d7.wrapping_neg(), FIX_0_601344887);
                    z1 = multiply(d7.wrapping_neg(), FIX_0_899976223);
                    z3 = multiply(d7.wrapping_neg(), FIX_1_961570560);
                    tmp1 = multiply(d5.wrapping_neg(), FIX_0_509795579);
                    z2 = multiply(d5.wrapping_neg(), FIX_2_562915447);
                    z4 = multiply(d5.wrapping_neg(), FIX_0_390180644);
                    z5 = multiply(d5.wrapping_add(d7), FIX_1_175875602);

                    z3 = z3.wrapping_add(z5);
                    z4 = z4.wrapping_add(z5);

                    tmp0 = tmp0.wrapping_add(z3);
                    tmp1 = tmp1.wrapping_add(z4);
                    tmp2 = z2.wrapping_add(z3);
                    tmp3 = z1.wrapping_add(z4);
                }
            }
        } else {
            if d3 != 0 {
                if d1 != 0 {
                    // d1 != 0, d3 != 0, d5 == 0, d7 != 0
                    z1 = d7.wrapping_add(d1);
                    z3 = d7.wrapping_add(d3);
                    z5 = multiply(z3.wrapping_add(d1), FIX_1_175875602);

                    tmp0 = multiply(d7, FIX_0_298631336);
                    tmp2 = multiply(d3, FIX_3_072711026);
                    tmp3 = multiply(d1, FIX_1_501321110);
                    z1 = multiply(z1.wrapping_neg(), FIX_0_899976223);
                    z2 = multiply(d3.wrapping_neg(), FIX_2_562915447);
                    z3 = multiply(z3.wrapping_neg(), FIX_1_961570560);
                    z4 = multiply(d1.wrapping_neg(), FIX_0_390180644);

                    z3 = z3.wrapping_add(z5);
                    z4 = z4.wrapping_add(z5);

                    tmp0 = tmp0.wrapping_add(z1.wrapping_add(z3));
                    tmp1 = z2.wrapping_add(z4);
                    tmp2 = tmp2.wrapping_add(z2.wrapping_add(z3));
                    tmp3 = tmp3.wrapping_add(z1.wrapping_add(z4));
                } else {
                    // d1 == 0, d3 != 0, d5 == 0, d7 != 0
                    z3 = d7.wrapping_add(d3);

                    tmp0 = multiply(d7.wrapping_neg(), FIX_0_601344887);
                    z1 = multiply(d7.wrapping_neg(), FIX_0_899976223);
                    tmp2 = multiply(d3, FIX_0_509795579);
                    z2 = multiply(d3.wrapping_neg(), FIX_2_562915447);
                    z5 = multiply(z3, FIX_1_175875602);
                    z3 = multiply(z3.wrapping_neg(), FIX_0_785694958);

                    tmp0 = tmp0.wrapping_add(z3);
                    tmp1 = z2.wrapping_add(z5);
                    tmp2 = tmp2.wrapping_add(z3);
                    tmp3 = z1.wrapping_add(z5);
                }
            } else {
                if d1 != 0 {
                    // d1 != 0, d3 == 0, d5 == 0, d7 != 0
                    z1 = d7.wrapping_add(d1);
                    z5 = multiply(z1, FIX_1_175875602);

                    z1 = multiply(z1, FIX_0_275899380);
                    z3 = multiply(d7.wrapping_neg(), FIX_1_961570560);
                    tmp0 = multiply(d7.wrapping_neg(), FIX_1_662939225);
                    z4 = multiply(d1.wrapping_neg(), FIX_0_390180644);
                    tmp3 = multiply(d1, FIX_1_111140466);

                    tmp0 = tmp0.wrapping_add(z1);
                    tmp1 = z4.wrapping_add(z5);
                    tmp2 = z3.wrapping_add(z5);
                    tmp3 = tmp3.wrapping_add(z1);
                } else {
                    // d1 == 0, d3 == 0, d5 == 0, d7 != 0
                    tmp0 = multiply(d7.wrapping_neg(), FIX_1_387039845);
                    tmp1 = multiply(d7, FIX_1_175875602);
                    tmp2 = multiply(d7.wrapping_neg(), FIX_0_785694958);
                    tmp3 = multiply(d7, FIX_0_275899380);
                }
            }
        }
    } else {
        if d5 != 0 {
            if d3 != 0 {
                if d1 != 0 {
                    // d1 != 0, d3 != 0, d5 != 0, d7 == 0
                    z2 = d5.wrapping_add(d3);
                    z4 = d5.wrapping_add(d1);
                    z5 = multiply(d3.wrapping_add(z4), FIX_1_175875602);

                    tmp1 = multiply(d5, FIX_2_053119869);
                    tmp2 = multiply(d3, FIX_3_072711026);
                    tmp3 = multiply(d1, FIX_1_501321110);
                    z1 = multiply(d1.wrapping_neg(), FIX_0_899976223);
                    z2 = multiply(z2.wrapping_neg(), FIX_2_562915447);
                    z3 = multiply(d3.wrapping_neg(), FIX_1_961570560);
                    z4 = multiply(z4.wrapping_neg(), FIX_0_390180644);

                    z3 = z3.wrapping_add(z5);
                    z4 = z4.wrapping_add(z5);

                    tmp0 = z1.wrapping_add(z3);
                    tmp1 = tmp1.wrapping_add(z2.wrapping_add(z4));
                    tmp2 = tmp2.wrapping_add(z2.wrapping_add(z3));
                    tmp3 = tmp3.wrapping_add(z1.wrapping_add(z4));
                } else {
                    // d1 == 0, d3 != 0, d5 != 0, d7 == 0
                    z2 = d5.wrapping_add(d3);

                    z5 = multiply(z2, FIX_1_175875602);
                    tmp1 = multiply(d5, FIX_1_662939225);
                    z4 = multiply(d5.wrapping_neg(), FIX_0_390180644);
                    z2 = multiply(z2.wrapping_neg(), FIX_1_387039845);
                    tmp2 = multiply(d3, FIX_1_111140466);
                    z3 = multiply(d3.wrapping_neg(), FIX_1_961570560);

                    tmp0 = z3.wrapping_add(z5);
                    tmp1 = tmp1.wrapping_add(z2);
                    tmp2 = tmp2.wrapping_add(z2);
                    tmp3 = z4.wrapping_add(z5);
                }
            } else {
                if d1 != 0 {
                    // d1 != 0, d3 == 0, d5 != 0, d7 == 0
                    z4 = d5.wrapping_add(d1);

                    z5 = multiply(z4, FIX_1_175875602);
                    z1 = multiply(d1.wrapping_neg(), FIX_0_899976223);
                    tmp3 = multiply(d1, FIX_0_601344887);
                    tmp1 = multiply(d5.wrapping_neg(), FIX_0_509795579);
                    z2 = multiply(d5.wrapping_neg(), FIX_2_562915447);
                    z4 = multiply(z4, FIX_0_785694958);

                    tmp0 = z1.wrapping_add(z5);
                    tmp1 = tmp1.wrapping_add(z4);
                    tmp2 = z2.wrapping_add(z5);
                    tmp3 = tmp3.wrapping_add(z4);
                } else {
                    // d1 == 0, d3 == 0, d5 != 0, d7 == 0
                    tmp0 = multiply(d5, FIX_1_175875602);
                    tmp1 = multiply(d5, FIX_0_275899380);
                    tmp2 = multiply(d5.wrapping_neg(), FIX_1_387039845);
                    tmp3 = multiply(d5, FIX_0_785694958);
                }
            }
        } else {
            if d3 != 0 {
                if d1 != 0 {
                    // d1 != 0, d3 != 0, d5 == 0, d7 == 0
                    z5 = d1.wrapping_add(d3);
                    tmp3 = multiply(d1, FIX_0_211164243);
                    tmp2 = multiply(d3.wrapping_neg(), FIX_1_451774981);
                    z1 = multiply(d1, FIX_1_061594337);
                    z2 = multiply(d3.wrapping_neg(), FIX_2_172734803);
                    z4 = multiply(z5, FIX_0_785694958);
                    z5 = multiply(z5, FIX_1_175875602);

                    tmp0 = z1.wrapping_sub(z4);
                    tmp1 = z2.wrapping_add(z4);
                    tmp2 = tmp2.wrapping_add(z5);
                    tmp3 = tmp3.wrapping_add(z5);
                } else {
                    // d1 == 0, d3 != 0, d5 == 0, d7 == 0
                    tmp0 = multiply(d3.wrapping_neg(), FIX_0_785694958);
                    tmp1 = multiply(d3.wrapping_neg(), FIX_1_387039845);
                    tmp2 = multiply(d3.wrapping_neg(), FIX_0_275899380);
                    tmp3 = multiply(d3, FIX_1_175875602);
                }
            } else {
                if d1 != 0 {
                    // d1 != 0, d3 == 0, d5 == 0, d7 == 0
                    tmp0 = multiply(d1, FIX_0_275899380);
                    tmp1 = multiply(d1, FIX_0_785694958);
                    tmp2 = multiply(d1, FIX_1_175875602);
                    tmp3 = multiply(d1, FIX_1_387039845);
                } else {
                    // d1 == 0, d3 == 0, d5 == 0, d7 == 0
                    tmp0 = 0;
                    tmp1 = 0;
                    tmp2 = 0;
                    tmp3 = 0;
                }
            }
        }
    }

    (tmp0, tmp1, tmp2, tmp3)
}

/// One 8-point IDCT pass (even + odd parts), returning the eight sums
/// `tmp10+tmp3`, `tmp10-tmp3`, `tmp11+tmp2`, `tmp11-tmp2`, `tmp12+tmp1`,
/// `tmp12-tmp1`, `tmp13+tmp0`, `tmp13-tmp0` in that order (the C final output
/// stage, before descaling and the output permutation).
#[inline]
fn idct_8x8_1d(src: &[i32; 8]) -> [i32; 8] {
    // C load order: d0 = [0], d2 = [1], d4 = [2], d6 = [3],
    //                d1 = [4], d3 = [5], d5 = [6], d7 = [7].
    let d0 = src[0];
    let d2 = src[1];
    let d4 = src[2];
    let d6 = src[3];
    let d1 = src[4];
    let d3 = src[5];
    let d5 = src[6];
    let d7 = src[7];

    let (tmp10, tmp11, tmp12, tmp13);
    if d6 != 0 {
        if d2 != 0 {
            // d0 != 0, d2 != 0, d4 != 0, d6 != 0
            let z1 = multiply(d2.wrapping_add(d6), FIX_0_541196100);
            let tmp2 = z1.wrapping_add(multiply(d6.wrapping_neg(), FIX_1_847759065));
            let tmp3 = z1.wrapping_add(multiply(d2, FIX_0_765366865));

            let tmp0 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
            let tmp1 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);

            tmp10 = tmp0.wrapping_add(tmp3);
            tmp13 = tmp0.wrapping_sub(tmp3);
            tmp11 = tmp1.wrapping_add(tmp2);
            tmp12 = tmp1.wrapping_sub(tmp2);
        } else {
            // d0 != 0, d2 == 0, d4 != 0, d6 != 0
            let tmp2 = multiply(d6.wrapping_neg(), FIX_1_306562965);
            let tmp3 = multiply(d6, FIX_0_541196100);

            let tmp0 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
            let tmp1 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);

            tmp10 = tmp0.wrapping_add(tmp3);
            tmp13 = tmp0.wrapping_sub(tmp3);
            tmp11 = tmp1.wrapping_add(tmp2);
            tmp12 = tmp1.wrapping_sub(tmp2);
        }
    } else if d2 != 0 {
        // d0 != 0, d2 != 0, d4 != 0, d6 == 0
        let tmp2 = multiply(d2, FIX_0_541196100);
        let tmp3 = multiply(d2, FIX_1_306562965);

        let tmp0 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
        let tmp1 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);

        tmp10 = tmp0.wrapping_add(tmp3);
        tmp13 = tmp0.wrapping_sub(tmp3);
        tmp11 = tmp1.wrapping_add(tmp2);
        tmp12 = tmp1.wrapping_sub(tmp2);
    } else {
        // d0 != 0, d2 == 0, d4 != 0, d6 == 0
        tmp10 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
        tmp13 = tmp10;
        tmp11 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);
        tmp12 = tmp11;
    }

    let (tmp0, tmp1, tmp2, tmp3) = idct_odd(d1, d3, d5, d7);

    [
        tmp10.wrapping_add(tmp3),
        tmp10.wrapping_sub(tmp3),
        tmp11.wrapping_add(tmp2),
        tmp11.wrapping_sub(tmp2),
        tmp12.wrapping_add(tmp1),
        tmp12.wrapping_sub(tmp1),
        tmp13.wrapping_add(tmp0),
        tmp13.wrapping_sub(tmp0),
    ]
}

/// Output permutation of the C final stage: `[0] -> 0, [1] -> 7, [2] -> 1,
/// [3] -> 6, [4] -> 2, [5] -> 5, [6] -> 3, [7] -> 4`.
const IDCT_PERM: [usize; 8] = [0, 7, 1, 6, 2, 5, 3, 4];

/// `ff_j_rev_dct()`: 8x8 inverse DCT, in place.
pub fn ff_j_rev_dct(data: &mut [i16; 64]) {
    // Pass 1: process rows.
    for row in 0..8 {
        let mut d = [0i32; 8];
        for (k, v) in d.iter_mut().enumerate() {
            *v = i32::from(data[row * 8 + k]);
        }
        let ac = d[1] | d[2] | d[3] | d[4] | d[5] | d[6] | d[7];
        if ac == 0 {
            if d[0] != 0 {
                let dcval = d[0].wrapping_mul(1 << PASS1_BITS) as i16;
                for k in 0..8 {
                    data[row * 8 + k] = dcval;
                }
            }
            continue;
        }
        let out = idct_8x8_1d(&d);
        for k in 0..8 {
            data[row * 8 + IDCT_PERM[k]] = descale(out[k], CONST_BITS - PASS1_BITS) as i16;
        }
    }

    // Pass 2: process columns.
    // Trap: unlike pass 1, the C column pass loads d0..d7 in natural order
    // (`d0 = dataptr[8*0]`, `d1 = dataptr[8*1]`, ...), while the shared
    // butterfly expects the pass-1 order [d0,d2,d4,d6,d1,d3,d5,d7].
    for col in 0..8 {
        let c = [
            i32::from(data[col]),
            i32::from(data[8 + col]),
            i32::from(data[2 * 8 + col]),
            i32::from(data[3 * 8 + col]),
            i32::from(data[4 * 8 + col]),
            i32::from(data[5 * 8 + col]),
            i32::from(data[6 * 8 + col]),
            i32::from(data[7 * 8 + col]),
        ];
        let d = [c[0], c[2], c[4], c[6], c[1], c[3], c[5], c[7]];
        let out = idct_8x8_1d(&d);
        for k in 0..8 {
            data[IDCT_PERM[k] * 8 + col] = descale(out[k], CONST_BITS + PASS1_BITS + 3) as i16;
        }
    }
}

/// Even part of the 4-point IDCT (`ff_j_rev_dct4`), returning
/// `tmp10, tmp11, tmp12, tmp13`.
#[inline]
fn idct4_even(d0: i32, d2: i32, d4: i32, d6: i32) -> (i32, i32, i32, i32) {
    let (tmp10, tmp11, tmp12, tmp13);
    if d6 != 0 {
        if d2 != 0 {
            let z1 = multiply(d2.wrapping_add(d6), FIX_0_541196100);
            let tmp2 = z1.wrapping_add(multiply(d6.wrapping_neg(), FIX_1_847759065));
            let tmp3 = z1.wrapping_add(multiply(d2, FIX_0_765366865));

            let tmp0 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
            let tmp1 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);

            tmp10 = tmp0.wrapping_add(tmp3);
            tmp13 = tmp0.wrapping_sub(tmp3);
            tmp11 = tmp1.wrapping_add(tmp2);
            tmp12 = tmp1.wrapping_sub(tmp2);
        } else {
            let tmp2 = multiply(d6.wrapping_neg(), FIX_1_306562965);
            let tmp3 = multiply(d6, FIX_0_541196100);

            let tmp0 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
            let tmp1 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);

            tmp10 = tmp0.wrapping_add(tmp3);
            tmp13 = tmp0.wrapping_sub(tmp3);
            tmp11 = tmp1.wrapping_add(tmp2);
            tmp12 = tmp1.wrapping_sub(tmp2);
        }
    } else if d2 != 0 {
        let tmp2 = multiply(d2, FIX_0_541196100);
        let tmp3 = multiply(d2, FIX_1_306562965);

        let tmp0 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
        let tmp1 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);

        tmp10 = tmp0.wrapping_add(tmp3);
        tmp13 = tmp0.wrapping_sub(tmp3);
        tmp11 = tmp1.wrapping_add(tmp2);
        tmp12 = tmp1.wrapping_sub(tmp2);
    } else {
        tmp10 = d0.wrapping_add(d4).wrapping_mul(CONST_SCALE);
        tmp13 = tmp10;
        tmp11 = d0.wrapping_sub(d4).wrapping_mul(CONST_SCALE);
        tmp12 = tmp11;
    }
    (tmp10, tmp11, tmp12, tmp13)
}

/// `ff_j_rev_dct4()`: 4x4 inverse DCT on a stride-8 block, in place.
pub fn ff_j_rev_dct4(data: &mut [i16; 64]) {
    const DCTSTRIDE: usize = 8;
    const DCTSIZE4: usize = 4;

    data[0] = data[0].wrapping_add(4);

    // Pass 1: rows.
    for row in 0..DCTSIZE4 {
        let base = row * DCTSTRIDE;
        let d0 = i32::from(data[base]);
        let d2 = i32::from(data[base + 1]);
        let d4 = i32::from(data[base + 2]);
        let d6 = i32::from(data[base + 3]);

        if (d2 | d4 | d6) == 0 {
            if d0 != 0 {
                let dcval = d0.wrapping_mul(1 << PASS1_BITS) as i16;
                for k in 0..4 {
                    data[base + k] = dcval;
                }
            }
            continue;
        }

        let (tmp10, tmp11, tmp12, tmp13) = idct4_even(d0, d2, d4, d6);
        data[base] = descale(tmp10, CONST_BITS - PASS1_BITS) as i16;
        data[base + 1] = descale(tmp11, CONST_BITS - PASS1_BITS) as i16;
        data[base + 2] = descale(tmp12, CONST_BITS - PASS1_BITS) as i16;
        data[base + 3] = descale(tmp13, CONST_BITS - PASS1_BITS) as i16;
    }

    // Pass 2: columns. Note: the C code uses a plain arithmetic shift here,
    // without the rounding term of DESCALE().
    for col in 0..DCTSIZE4 {
        let d0 = i32::from(data[col]);
        let d2 = i32::from(data[DCTSTRIDE + col]);
        let d4 = i32::from(data[2 * DCTSTRIDE + col]);
        let d6 = i32::from(data[3 * DCTSTRIDE + col]);

        let (tmp10, tmp11, tmp12, tmp13) = idct4_even(d0, d2, d4, d6);
        let shift = CONST_BITS + PASS1_BITS + 3;
        data[col] = (tmp10 >> shift) as i16;
        data[DCTSTRIDE + col] = (tmp11 >> shift) as i16;
        data[2 * DCTSTRIDE + col] = (tmp12 >> shift) as i16;
        data[3 * DCTSTRIDE + col] = (tmp13 >> shift) as i16;
    }
}

/// `ff_j_rev_dct2()`: 2x2 inverse DCT on a stride-8 block.
pub fn ff_j_rev_dct2(data: &mut [i16; 64]) {
    const DCTSTRIDE: usize = 8;

    data[0] = data[0].wrapping_add(4);
    let d00 = i32::from(data[0]) + i32::from(data[1]);
    let d01 = i32::from(data[0]) - i32::from(data[1]);
    let d10 = i32::from(data[DCTSTRIDE]) + i32::from(data[DCTSTRIDE + 1]);
    let d11 = i32::from(data[DCTSTRIDE]) - i32::from(data[DCTSTRIDE + 1]);

    data[0] = ((d00 + d10) >> 3) as i16;
    data[1] = ((d01 + d11) >> 3) as i16;
    data[DCTSTRIDE] = ((d00 - d10) >> 3) as i16;
    data[DCTSTRIDE + 1] = ((d01 - d11) >> 3) as i16;
}

/// `ff_j_rev_dct1()`: 1x1 inverse DCT.
pub fn ff_j_rev_dct1(data: &mut [i16; 64]) {
    data[0] = ((i32::from(data[0]) + 4) >> 3) as i16;
}

/// `ff_put_pixels_clamped_c()` (idctdsp.c) for an 8x8 block.
fn put_pixels_clamped(block: &[i16; 64], dest: &mut [u8], line_size: usize) {
    for y in 0..8 {
        for x in 0..8 {
            dest[y * line_size + x] = i32::from(block[y * 8 + x]).clamp(0, 255) as u8;
        }
    }
}

/// `ff_add_pixels_clamped_c()` (idctdsp.c) for an 8x8 block.
fn add_pixels_clamped(block: &[i16; 64], dest: &mut [u8], line_size: usize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = i32::from(dest[y * line_size + x]) + i32::from(block[y * 8 + x]);
            dest[y * line_size + x] = v.clamp(0, 255) as u8;
        }
    }
}

/// `ff_jref_idct_put()`: IDCT then clamp-store into `dest`.
pub fn ff_jref_idct_put(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    ff_j_rev_dct(block);
    put_pixels_clamped(block, dest, line_size);
}

/// `ff_jref_idct_add()`: IDCT then add into `dest`.
pub fn ff_jref_idct_add(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    ff_j_rev_dct(block);
    add_pixels_clamped(block, dest, line_size);
}


