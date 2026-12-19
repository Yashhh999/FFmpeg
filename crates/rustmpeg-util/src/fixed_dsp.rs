//! `libavutil/fixed_dsp.c` + `fixed_dsp.h` (release/9.1) port: the fixed-point
//! DSP kernels.
//!
//! [`AVFixedDSPContext`] mirrors the C function-pointer table; every field is
//! the corresponding `*_c` implementation (this crate has no SIMD dispatch,
//! and the x86 init would only replace the same reference functions with
//! bit-exact assembly). `fixed_sqrt`, a `static av_always_inline` in the
//! header, is ported too; it needs `ff_sqrt` from `libavcodec/mathops.h`,
//! reimplemented here as the exact floor square root the table approximates.
//!
//! Traps kept from C:
//! * `vector_fmul_window`/`_scaled` advance `dst`, `win` and `src0` by `len`
//!   before indexing with the negative loop variable `i`.
//! * `vector_fmul_window_scaled` shifts the 64-bit accumulator by `bits`
//!   *after* adding the rounding term, and clips through `int`.
//! * `butterflies_fixed` computes the difference from the old `v1[i]` and
//!   accumulates the sum as unsigned (wrapping) arithmetic.

use crate::char::av_clip_int16;

/// `AVFixedDSPContext` (fixed_dsp.h): the kernel table.
#[derive(Debug, Clone, Copy)]
pub struct AVFixedDSPContext {
    pub vector_fmul_window_scaled: fn(&mut [i16], &[i32], &[i32], &[i32], usize, u8),
    pub vector_fmul_window: fn(&mut [i32], &[i32], &[i32], &[i32], usize),
    pub vector_fmul: fn(&mut [i32], &[i32], &[i32], usize),
    pub vector_fmul_reverse: fn(&mut [i32], &[i32], &[i32], usize),
    pub vector_fmul_add: fn(&mut [i32], &[i32], &[i32], &[i32], usize),
    pub scalarproduct_fixed: fn(&[i32], &[i32], usize) -> i32,
    pub butterflies_fixed: fn(&mut [i32], &mut [i32], usize),
}

/// `vector_fmul_add_c()`: `dst[i] = src2[i] + ((src0[i]*src1[i] + 0x40000000) >> 31)`.
pub fn vector_fmul_add(dst: &mut [i32], src0: &[i32], src1: &[i32], src2: &[i32], len: usize) {
    for i in 0..len {
        let accu = i64::from(src0[i]) * i64::from(src1[i]);
        dst[i] = src2[i].wrapping_add(((accu + 0x4000_0000) >> 31) as i32);
    }
}

/// `vector_fmul_reverse_c()`: `dst[i] = (src0[i]*src1[len-1-i] + 0x40000000) >> 31`.
pub fn vector_fmul_reverse(dst: &mut [i32], src0: &[i32], src1: &[i32], len: usize) {
    for i in 0..len {
        let accu = i64::from(src0[i]) * i64::from(src1[len - 1 - i]);
        dst[i] = ((accu + 0x4000_0000) >> 31) as i32;
    }
}

/// `vector_fmul_window_scaled_c()`: windowed overlap/add, scaled by `bits`.
pub fn vector_fmul_window_scaled(
    dst: &mut [i16],
    src0: &[i32],
    src1: &[i32],
    win: &[i32],
    len: usize,
    bits: u8,
) {
    let round: i64 = if bits != 0 { 1i64 << (bits - 1) } else { 0 };

    for k in 0..len {
        let j = len - 1 - k;
        let s0 = i64::from(src0[k]);
        let s1 = i64::from(src1[j]);
        let wi = i64::from(win[k]);
        // win was advanced by len in C: win[j] is the upper half.
        let wj = i64::from(win[len + j]);
        // ((int64_t)s0*wj - (int64_t)s1*wi + 0x40000000) >> 31
        let a = (s0 * wj - s1 * wi + 0x4000_0000) >> 31;
        let b = (s0 * wi + s1 * wj + 0x4000_0000) >> 31;
        dst[k] = av_clip_int16(((a + round) >> bits) as i32);
        dst[len + j] = av_clip_int16(((b + round) >> bits) as i32);
    }
}

/// `vector_fmul_window_c()`: windowed overlap/add.
pub fn vector_fmul_window(dst: &mut [i32], src0: &[i32], src1: &[i32], win: &[i32], len: usize) {
    for k in 0..len {
        let j = len - 1 - k;
        let s0 = i64::from(src0[k]);
        let s1 = i64::from(src1[j]);
        let wi = i64::from(win[k]);
        // win was advanced by len in C: win[j] is the upper half.
        let wj = i64::from(win[len + j]);
        dst[k] = ((s0 * wj - s1 * wi + 0x4000_0000) >> 31) as i32;
        dst[len + j] = ((s0 * wi + s1 * wj + 0x4000_0000) >> 31) as i32;
    }
}

/// `vector_fmul_c()`: `dst[i] = (src0[i]*src1[i] + 0x40000000) >> 31`.
pub fn vector_fmul(dst: &mut [i32], src0: &[i32], src1: &[i32], len: usize) {
    for i in 0..len {
        let accu = i64::from(src0[i]) * i64::from(src1[i]);
        dst[i] = ((accu + 0x4000_0000) >> 31) as i32;
    }
}

/// `scalarproduct_fixed_c()`: rounded 64-bit accumulation of the products.
#[must_use]
pub fn scalarproduct_fixed(v1: &[i32], v2: &[i32], len: usize) -> i32 {
    // p is initialized with 0x40000000 so that the proper rounding occurs
    let mut p: i64 = 0x4000_0000;
    for i in 0..len {
        p += i64::from(v1[i]) * i64::from(v2[i]);
    }
    (p >> 31) as i32
}

/// `butterflies_fixed_c()`: `v1[i] = v1[i] + v2[i]`, `v2[i] = v1[i] - v2[i]`
/// with the difference computed from the original `v1[i]`.
pub fn butterflies_fixed(v1: &mut [i32], v2: &mut [i32], len: usize) {
    for i in 0..len {
        let t = v1[i].wrapping_sub(v2[i]);
        // C accumulates through an unsigned pointer: wrapping addition.
        v1[i] = v1[i].wrapping_add(v2[i]);
        v2[i] = t;
    }
}

/// `ff_sqrt()` (`libavcodec/mathops.h`) for this port: exact floor square
/// root. The C table approximation returns the same value for every input,
/// which the oracle test checks against the real C implementation.
fn ff_sqrt(a: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let mut r = (f64::from(a).sqrt()) as u32;
    while u64::from(r) * u64::from(r) > u64::from(a) {
        r -= 1;
    }
    while u64::from(r + 1) * u64::from(r + 1) <= u64::from(a) {
        r += 1;
    }
    r
}

/// `fixed_sqrt()` (fixed_dsp.h): square root of a fixed-point number.
///
/// `x` is normalized to (0, 1) fixed point with `bits` fractional bits.
#[must_use]
pub fn fixed_sqrt(x: i32, bits: i32) -> i32 {
    let shift1 = 30 - bits;
    let shift2 = bits - 15;

    let mut retval = if shift1 > 0 {
        ff_sqrt((x << shift1) as u32) as i32
    } else {
        ff_sqrt((x >> -shift1) as u32) as i32
    };

    if shift2 > 0 {
        retval = retval.wrapping_shl(shift2 as u32);
        let mut bit_mask: i32 = 1 << (shift2 - 1);

        for _ in 0..shift2 {
            let guess = retval.wrapping_add(bit_mask);
            let accu = i64::from(guess) * i64::from(guess);
            let square = ((accu + i64::from(bit_mask)) >> bits) as i32;
            if x >= square {
                retval = retval.wrapping_add(bit_mask);
            }
            bit_mask >>= 1;
        }
    } else {
        retval = retval.wrapping_shr((-shift2) as u32);
    }

    retval
}

/// `avpriv_alloc_fixed_dsp()`: the C reference table.
///
/// C returns `NULL` when the context allocation fails; the Rust table is a
/// plain value, so allocation is infallible here. `bit_exact` only affects
/// the PPC dispatch upstream and is unused.
#[must_use]
pub fn avpriv_alloc_fixed_dsp(_bit_exact: i32) -> AVFixedDSPContext {
    AVFixedDSPContext {
        vector_fmul_window_scaled,
        vector_fmul_window,
        vector_fmul,
        vector_fmul_reverse,
        vector_fmul_add,
        scalarproduct_fixed,
        butterflies_fixed,
    }
}
