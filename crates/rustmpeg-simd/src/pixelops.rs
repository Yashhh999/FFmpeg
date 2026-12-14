//! Pixel-operation reduction kernels (scalar oracle + AVX2 dispatch).
//!
//! Semantics only, from `libavcodec/x86/me_cmp.asm`: the sum over all
//! `n` samples (`sad` = sum of absolute differences, `ssd` = sum of
//! squared differences). No asm is translated instruction-by-instruction.
//! - `sad_u16` ← `sad` over `u16` samples: `sum(abs(a[i] - b[i]))`,
//!   accumulated with wrapping `u64` arithmetic like the C code.
//! - `ssd_u8` ← `ssd` over `u8` samples: `sum((a[i] - b[i])^2)` in `u64`.
//! - `sum_u8` ← horizontal byte sum `sum(a[i])`, widened to `u64` lanes
//!   before accumulation (dispatched counterpart of
//!   `kernels::sum_abs_u8_scalar`, which is scalar-only).
//!
//! The rounded average (`avg_u8`) already lives in `kernels.rs` and is
//! deliberately not duplicated here.

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// Sum of absolute differences of `u16` samples with wrapping `u64`
/// accumulation (C/asm two's-complement semantics).
pub fn sad_u16_scalar(a: &[u16], b: &[u16]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0u64, |acc, (&x, &y)| acc.wrapping_add(x.abs_diff(y) as u64))
}

/// Sum of squared differences of `u8` samples in `u64`, wrapping.
pub fn ssd_u8_scalar(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).fold(0u64, |acc, (&x, &y)| {
        let d = x as i32 - y as i32;
        acc.wrapping_add((d * d) as u64)
    })
}

/// Horizontal sum of `u8` samples, widened to `u64`, wrapping.
pub fn sum_u8_scalar(a: &[u8]) -> u64 {
    a.iter().fold(0u64, |acc, &x| acc.wrapping_add(x as u64))
}

// ---------------------------------------------------------------- public dispatch

/// SAD of `u16` samples: AVX2 when available, else scalar.
pub fn sad_u16(a: &[u16], b: &[u16]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && a.len() >= 16 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so
            // a forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // slices are equal-length and valid for `a.len()` elements.
            return unsafe { sad_u16_avx2(a, b) };
        }
    }
    sad_u16_scalar(a, b)
}

/// SSD of `u8` samples: AVX2 when available, else scalar.
pub fn ssd_u8(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && a.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so
            // a forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // slices are equal-length and valid for `a.len()` bytes.
            return unsafe { ssd_u8_avx2(a, b) };
        }
    }
    ssd_u8_scalar(a, b)
}

/// Horizontal byte sum: AVX2 when available, else scalar.
pub fn sum_u8(a: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::is_x86_feature_detected!("avx2") && a.len() >= 32 {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so
            // a forced-on flag cannot dispatch AVX2 on a CPU lacking it;
            // the slice is valid for `a.len()` bytes.
            return unsafe { sum_u8_avx2(a) };
        }
    }
    sum_u8_scalar(a)
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_u16_avx2(a: &[u16], b: &[u16]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 (see dispatch checks) and equal-length,
    // valid `u16` slices; loads/stores stay within `a.len()` elements and
    // the scalar tail only indexes `i < a.len()`.
    unsafe {
        let n = a.len();
        let full = n & !15usize;
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // unsigned per-lane abs diff: max - min, exact in u16 lanes.
            let diff = _mm256_sub_epi16(_mm256_max_epu16(va, vb), _mm256_min_epu16(va, vb));
            // widen u16 -> u32 -> u64 lanes so accumulation cannot
            // overflow a narrower lane before the u64 reduction.
            let lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(diff));
            let hi32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(diff));
            acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(lo32)));
            acc = _mm256_add_epi64(
                acc,
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(lo32)),
            );
            acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(hi32)));
            acc = _mm256_add_epi64(
                acc,
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(hi32)),
            );
            i += 16;
        }
        // horizontal reduce of u64 lanes: fold 256->128, then shuffle-add.
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
        let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
        let mut total: u64 = _mm_cvtsi128_si64(s) as u64;
        while i < n {
            total = total.wrapping_add((*a.get_unchecked(i)).abs_diff(*b.get_unchecked(i)) as u64);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ssd_u8_avx2(a: &[u8], b: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 (see dispatch checks) and equal-length,
    // valid `u8` slices; loads stay within `a.len()` bytes and the scalar
    // tail only indexes `i < a.len()`.
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // Widen to i16 before subtracting: a u8 difference (-255..=255)
            // does not fit in i8 lanes. madd_epi16(d, d) then gives exact
            // pairwise sums of squares (<= 2 * 255^2) in i32 lanes.
            let d_lo = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va)),
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb)),
            );
            let p_lo = _mm256_madd_epi16(d_lo, d_lo);
            let d_hi = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(va)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(vb)),
            );
            let p_hi = _mm256_madd_epi16(d_hi, d_hi);
            // pair sums are non-negative, so unsigned widening to u64 is exact.
            acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(p_lo)));
            acc = _mm256_add_epi64(
                acc,
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(p_lo)),
            );
            acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(p_hi)));
            acc = _mm256_add_epi64(
                acc,
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(p_hi)),
            );
            i += 32;
        }
        // horizontal reduce of u64 lanes: fold 256->128, then shuffle-add.
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
        let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
        let mut total: u64 = _mm_cvtsi128_si64(s) as u64;
        while i < n {
            let d = *a.get_unchecked(i) as i32 - *b.get_unchecked(i) as i32;
            total = total.wrapping_add((d * d) as u64);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u8_avx2(a: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 (see dispatch checks) and a valid
    // `u8` slice; loads stay within `a.len()` bytes and the scalar tail
    // only indexes `i < a.len()`.
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let v = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            // psadbw against zero: widening per-8-byte-group byte sums
            // into u64 lanes.
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
            i += 32;
        }
        // horizontal reduce of u64 lanes: fold 256->128, then shuffle-add.
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
        let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
        let mut total: u64 = _mm_cvtsi128_si64(s) as u64;
        while i < n {
            total = total.wrapping_add(*a.get_unchecked(i) as u64);
            i += 1;
        }
        total
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTHS: [usize; 13] = [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256];

    // Deterministic LCG (Numerical Recipes constants), same recipe as
    // the pattern helper in kernels.rs tests.
    fn pattern_u8(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    fn pattern_u16(n: usize, seed: u32) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 16) as u16
            })
            .collect()
    }

    #[test]
    fn sad_u16_matches_scalar_all_lengths() {
        for &n in &LENGTHS {
            let a = pattern_u16(n, 7);
            let b = pattern_u16(n, 99);
            assert_eq!(sad_u16(&a, &b), sad_u16_scalar(&a, &b), "n={}", n);
        }
        assert_eq!(sad_u16(&[10, 0, 65535], &[1, 5, 0]), 9 + 5 + 65535);
        assert_eq!(sad_u16(&[u16::MAX; 64], &[0u16; 64]), 64 * u16::MAX as u64);
        assert_eq!(sad_u16(&[], &[]), 0);
    }

    #[test]
    fn ssd_u8_matches_scalar_all_lengths() {
        for &n in &LENGTHS {
            let a = pattern_u8(n, 11);
            let b = pattern_u8(n, 123);
            assert_eq!(ssd_u8(&a, &b), ssd_u8_scalar(&a, &b), "n={}", n);
        }
        // (10-1)^2 + (20-2)^2 + (30-3)^2 = 81 + 324 + 729
        assert_eq!(ssd_u8(&[10, 20, 30], &[1, 2, 3]), 1134);
        assert_eq!(ssd_u8(&[255u8; 64], &[0u8; 64]), 64 * 255 * 255);
        assert_eq!(ssd_u8(&[], &[]), 0);
    }

    #[test]
    fn sum_u8_matches_scalar_all_lengths() {
        for &n in &LENGTHS {
            let a = pattern_u8(n, 42);
            assert_eq!(sum_u8(&a), sum_u8_scalar(&a), "n={}", n);
        }
        assert_eq!(sum_u8(&[1, 2, 3, 250]), 256);
        assert_eq!(sum_u8(&[255u8; 256]), 256 * 255);
        assert_eq!(sum_u8(&[]), 0);
    }
}
