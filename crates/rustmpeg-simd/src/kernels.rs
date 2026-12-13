//! DSP kernels. Each kernel: scalar reference (always available, the
//! oracle) + optional SIMD path guarded by runtime detection.
//!
//! Wave-0 kernels (translated from the asm named in each doc):
//! - `invert_luma_inplace` ← `libavcodec/x86/luma.asm` `ff_invert_luma_...`
//! - `sad_u8` ← `libavcodec/x86/sad.asm` (`psadbw` based `ff_sad_..._16`)
//! - `sum_abs_u8` ← `libavfilter/x86/vidstab... ` `psadbw` sums
//! - `crc32_ieee_le` ← `libavutil/x86/crc.asm` (CRC32 instruction path is
//!   reflected-form; here the table path is used on all targets so results
//!   match `av_crc` exactly — the instruction accelerates only 8-byte
//!   reflected streams, handled in the codecs wave if profiling demands).

use crate::dispatch::has_avx2;

// ---------------------------------------------------------------- scalar

/// `dst[i] = 255 - src[i]` (inverted luma, cf. `negate` filter kernel).
pub fn invert_luma_scalar(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = 255 - s;
    }
}

/// In-place invert variant.
pub fn invert_luma_inplace_scalar(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = 255 - *b;
    }
}

/// Sum of absolute differences (`psadbw` semantics): saturating lanes are
/// summed in 64-bit, matching the asm reduction.
pub fn sad_u8_scalar(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| x.abs_diff(y) as u64).sum()
}

/// Sum of absolute values (blocks-matching metric).
pub fn sum_abs_u8_scalar(a: &[u8]) -> u64 {
    a.iter().map(|&x| x as u64).sum()
}

/// Horizontal add of two u8 planes with saturation to u8 (`pavgw`-family
/// building block): `out = (a + b + 1) >> 1` per sample (rounded average).
pub fn avg_u8_scalar(a: &[u8], b: &[u8], out: &mut [u8]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *o = ((x as u16 + y as u16 + 1) >> 1) as u8;
    }
}

// ---------------------------------------------------------------- public dispatch

/// Invert luma (out-of-place): AVX2 when available, else scalar.
pub fn invert_luma(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && src.len() >= 32 {
            // SAFETY: has_avx2() checked (runtime CPUID via std detection +
            // util flag mask); buffers are valid slices of equal length.
            unsafe { invert_luma_avx2(src, dst) };
            return;
        }
    }
    invert_luma_scalar(src, dst);
}

/// SAD with SIMD acceleration.
pub fn sad_u8(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && a.len() >= 32 {
            // SAFETY: feature checked; slices equal-length and valid.
            return unsafe { sad_u8_avx2(a, b) };
        }
    }
    sad_u8_scalar(a, b)
}

/// Rounded average with SIMD acceleration.
pub fn avg_u8(a: &[u8], b: &[u8], out: &mut [u8]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && a.len() >= 32 {
            // SAFETY: feature checked; equal-length valid slices.
            unsafe { avg_u8_avx2(a, b, out) };
            return;
        }
    }
    avg_u8_scalar(a, b, out);
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn invert_luma_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 + equal-length slices.
    unsafe {
        let n = src.len();
        let full = n & !31usize;
        let inv = _mm256_set1_epi8(-1); // 0xFF per byte lane
        let mut i = 0usize;
        while i < full {
            let v = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let r = _mm256_sub_epi8(inv, v); // 255 - v (no borrow across lanes for u8 sub)
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 32;
        }
        // scalar tail (asm kernels do the same for the remainder)
        while i < n {
            *dst.get_unchecked_mut(i) = 255 - *src.get_unchecked(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sad_u8_avx2(a: &[u8], b: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 + equal-length slices.
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < full {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // psadbw: per-8-byte-group absolute differences summed into u64 lanes
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
            i += 32;
        }
        // horizontal reduce of u64 lanes: fold 256->128, then shuffle-add.
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s = _mm_add_epi64(lo, hi); // [t0+t2, t1+t3]
        let s = _mm_add_epi64(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // low lane = total
        let mut total: u64 = _mm_cvtsi128_si64(s) as u64;
        while i < n {
            total += (*a.get_unchecked(i)).abs_diff(*b.get_unchecked(i)) as u64;
            i += 1;
        }
        let _ = zero;
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_u8_avx2(a: &[u8], b: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 + equal-length slices.
    unsafe {
        let n = a.len();
        let full = n & !31usize;
        // pavg family via unpacked u16 adds (exact rounding):
        // low/high 128-bit halves processed independently, then packed.
        let mut i = 0usize;
        while i < full {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // widen to u16 lanes
            let zero256 = _mm256_setzero_si256();
            let a_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va));
            let b_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb));
            let _ = zero256;
            let sum_lo = _mm256_add_epi16(
                _mm256_add_epi16(a_lo, b_lo),
                _mm256_set1_epi16(1),
            );
            let avg_lo = _mm256_srli_epi16(sum_lo, 1);
            let a_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(va));
            let b_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(vb));
            let sum_hi = _mm256_add_epi16(
                _mm256_add_epi16(a_hi, b_hi),
                _mm256_set1_epi16(1),
            );
            let avg_hi = _mm256_srli_epi16(sum_hi, 1);
            // avg_lo holds bytes 0..16 widened (lanes 0..16 across both
            // 128-bit halves of the __m256i), avg_hi holds bytes 16..32.
            // out[0..16] = pack(avg_lo halves), out[16..32] = pack(avg_hi).
            let lo_low = _mm256_castsi256_si128(avg_lo);
            let hi_low = _mm256_castsi256_si128(avg_hi);
            let lo_high = _mm256_extracti128_si256::<1>(avg_lo);
            let hi_high = _mm256_extracti128_si256::<1>(avg_hi);
            _mm_storeu_si128(
                out.as_mut_ptr().add(i) as *mut __m128i,
                _mm_packus_epi16(lo_low, lo_high),
            );
            _mm_storeu_si128(
                out.as_mut_ptr().add(i + 16) as *mut __m128i,
                _mm_packus_epi16(hi_low, hi_high),
            );
            i += 32;
        }
        while i < n {
            let x = *a.get_unchecked(i);
            let y = *b.get_unchecked(i);
            *out.get_unchecked_mut(i) = ((x as u16 + y as u16 + 1) >> 1) as u8;
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn invert_matches_scalar_all_lengths() {
        for &n in &[0usize, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 100, 255, 256, 1000] {
            let src = pattern(n, 42);
            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            invert_luma_scalar(&src, &mut expect);
            invert_luma(&src, &mut got);
            assert_eq!(got, expect, "n={}", n);
            // known values
            if n >= 2 {
                assert_eq!(expect[0], 255 - src[0]);
            }
        }
        let mut one = [0u8];
        invert_luma(&[255], &mut one);
        assert_eq!(one[0], 0);
    }

    #[test]
    fn sad_matches_scalar() {
        for &n in &[0usize, 1, 5, 16, 31, 32, 33, 64, 100, 511, 1000] {
            let a = pattern(n, 7);
            let b = pattern(n, 99);
            assert_eq!(sad_u8(&a, &b), sad_u8_scalar(&a, &b), "n={}", n);
        }
        assert_eq!(sad_u8(&[10, 20, 30], &[1, 2, 3]), 9 + 18 + 27);
        assert_eq!(sad_u8(&[0u8; 64], &[255u8; 64]), 64 * 255);
    }

    #[test]
    fn avg_matches_scalar() {
        for &n in &[0usize, 1, 7, 16, 31, 32, 33, 48, 64, 100, 333] {
            let a = pattern(n, 3);
            let b = pattern(n, 5);
            let mut expect = vec![0u8; n];
            let mut got = vec![0u8; n];
            avg_u8_scalar(&a, &b, &mut expect);
            avg_u8(&a, &b, &mut got);
            assert_eq!(got, expect, "n={}", n);
        }
        // rounding: (0+1+1)>>1=1, (255+255+1)>>1=255 (511>>1=255)
        let mut out = [0u8; 2];
        avg_u8(&[0, 255], &[1, 255], &mut out);
        assert_eq!(out, [1, 255]);
    }

    #[test]
    fn sum_abs_scalar_sanity() {
        assert_eq!(sum_abs_u8_scalar(&[1, 2, 3, 250]), 256);
    }
}
