//! `libavutil/float_dsp.c` (release/9.1) port: the C float DSP kernels.
//!
//! [`AVFloatDSPContext`] mirrors the C function-pointer table; every field is
//! the corresponding `*_c` implementation (this crate has no SIMD
//! dispatch). `vector_fmul_window` keeps the C pointer dance: `dst`, `win`
//! and `src0` advance by `len`, so `win` is read as `win[k]` and
//! `win[len + j]`.
//!
//! The context's `scalarproduct_float` member points at
//! [`ff_scalarproduct_float_c`], which upstream defines in
//! `libavutil/float_scalarproduct.c` (a separate registry entry); it is
//! included here so the context is complete.
//!
//! `avpriv_float_dsp_alloc()` ignores `bit_exact` on x86: only the PPC
//! init uses it. Sources and destinations must not partially overlap, as
//! documented in the C header; in-place calls must snapshot first.

/// `AVFloatDSPContext` (float_dsp.h): the kernel table.
#[derive(Debug, Clone, Copy)]
pub struct AVFloatDSPContext {
    pub vector_fmul: fn(&mut [f32], &[f32], &[f32], usize),
    pub vector_dmul: fn(&mut [f64], &[f64], &[f64], usize),
    pub vector_fmac_scalar: fn(&mut [f32], &[f32], f32, usize),
    pub vector_dmac_scalar: fn(&mut [f64], &[f64], f64, usize),
    pub vector_fmul_scalar: fn(&mut [f32], &[f32], f32, usize),
    pub vector_dmul_scalar: fn(&mut [f64], &[f64], f64, usize),
    pub vector_fmul_window: fn(&mut [f32], &[f32], &[f32], &[f32], usize),
    pub vector_fmul_add: fn(&mut [f32], &[f32], &[f32], &[f32], usize),
    pub vector_fmul_reverse: fn(&mut [f32], &[f32], &[f32], usize),
    pub butterflies_float: fn(&mut [f32], &mut [f32], usize),
    pub scalarproduct_float: fn(&[f32], &[f32], usize) -> f32,
    pub scalarproduct_double: fn(&[f64], &[f64], usize) -> f64,
}

/// `vector_fmul_c()`: `dst[i] = src0[i] * src1[i]`.
pub fn vector_fmul(dst: &mut [f32], src0: &[f32], src1: &[f32], len: usize) {
    for i in 0..len {
        dst[i] = src0[i] * src1[i];
    }
}

/// `vector_dmul_c()`: `dst[i] = src0[i] * src1[i]`.
pub fn vector_dmul(dst: &mut [f64], src0: &[f64], src1: &[f64], len: usize) {
    for i in 0..len {
        dst[i] = src0[i] * src1[i];
    }
}

/// `vector_fmac_scalar_c()`: `dst[i] += src[i] * mul`.
pub fn vector_fmac_scalar(dst: &mut [f32], src: &[f32], mul: f32, len: usize) {
    for i in 0..len {
        dst[i] += src[i] * mul;
    }
}

/// `vector_dmac_scalar_c()`: `dst[i] += src[i] * mul`.
pub fn vector_dmac_scalar(dst: &mut [f64], src: &[f64], mul: f64, len: usize) {
    for i in 0..len {
        dst[i] += src[i] * mul;
    }
}

/// `vector_fmul_scalar_c()`: `dst[i] = src[i] * mul`.
pub fn vector_fmul_scalar(dst: &mut [f32], src: &[f32], mul: f32, len: usize) {
    for i in 0..len {
        dst[i] = src[i] * mul;
    }
}

/// `vector_dmul_scalar_c()`: `dst[i] = src[i] * mul`.
pub fn vector_dmul_scalar(dst: &mut [f64], src: &[f64], mul: f64, len: usize) {
    for i in 0..len {
        dst[i] = src[i] * mul;
    }
}

/// `vector_fmul_window_c()`: overlap/add with a half-window.
///
/// C advances `dst`, `win` and `src0` by `len`; the loop index runs
/// `i = -len .. -1` with `j = len - 1 - i - len`, so with `k = len + i`:
/// `dst[k] = src0[k] * win[len + j] - src1[j] * win[k]` and
/// `dst[j] = src0[k] * win[k] + src1[j] * win[len + j]`.
pub fn vector_fmul_window(
    dst: &mut [f32],
    src0: &[f32],
    src1: &[f32],
    win: &[f32],
    len: usize,
) {
    for k in 0..len {
        let j = len - 1 - k;
        let s0 = src0[k];
        let s1 = src1[j];
        let wi = win[k];
        let wj = win[len + j];
        dst[k] = s0 * wj - s1 * wi;
        dst[len + j] = s0 * wi + s1 * wj;
    }
}

/// `vector_fmul_add_c()`: `dst[i] = src0[i] * src1[i] + src2[i]`.
pub fn vector_fmul_add(
    dst: &mut [f32],
    src0: &[f32],
    src1: &[f32],
    src2: &[f32],
    len: usize,
) {
    for i in 0..len {
        dst[i] = src0[i] * src1[i] + src2[i];
    }
}

/// `vector_fmul_reverse_c()`: `dst[i] = src0[i] * src1[len - 1 - i]`.
pub fn vector_fmul_reverse(dst: &mut [f32], src0: &[f32], src1: &[f32], len: usize) {
    let src1 = &src1[..len];
    for i in 0..len {
        dst[i] = src0[i] * src1[len - 1 - i];
    }
}

/// `butterflies_float_c()`: `v1[i] = v1[i] + v2[i]`, `v2[i] = v1[i] - v2[i]`
/// with the difference computed from the original `v1[i]`.
pub fn butterflies_float(v1: &mut [f32], v2: &mut [f32], len: usize) {
    for i in 0..len {
        let t = v1[i] - v2[i];
        v1[i] += v2[i];
        v2[i] = t;
    }
}

/// `ff_scalarproduct_float_c()` (float_scalarproduct.c): sequential
/// accumulation, `p = 0.0` start.
pub fn ff_scalarproduct_float_c(v1: &[f32], v2: &[f32], len: usize) -> f32 {
    let mut p = 0.0f32;
    for i in 0..len {
        p += v1[i] * v2[i];
    }
    p
}

/// `ff_scalarproduct_double_c()`: sequential accumulation in double.
pub fn ff_scalarproduct_double_c(v1: &[f64], v2: &[f64], len: usize) -> f64 {
    let mut p = 0.0f64;
    for i in 0..len {
        p += v1[i] * v2[i];
    }
    p
}

/// `avpriv_float_dsp_alloc()`: the C reference table. `bit_exact` only
/// affects the PPC dispatch upstream and is unused here.
#[must_use]
pub fn avpriv_float_dsp_alloc(_bit_exact: i32) -> AVFloatDSPContext {
    AVFloatDSPContext {
        vector_fmul,
        vector_dmul,
        vector_fmac_scalar,
        vector_dmac_scalar,
        vector_fmul_scalar,
        vector_dmul_scalar,
        vector_fmul_window,
        vector_fmul_add,
        vector_fmul_reverse,
        butterflies_float,
        scalarproduct_float: ff_scalarproduct_float_c,
        scalarproduct_double: ff_scalarproduct_double_c,
    }
}
