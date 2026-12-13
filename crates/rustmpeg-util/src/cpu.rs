//! CPU feature detection — port of `libavutil/cpu.h` flag definitions and
//! the detection/masking contract of `av_get_cpu_flags` /
//! `av_force_cpu_flags` / `av_set_cpu_flags_mask` / `av_parse_cpu_caps` /
//! `av_cpu_count` / `av_cpu_force_count` / `av_cpu_max_align`.
//!
//! Detection uses `std::arch` feature macros (same CPUID source as C).
//! The returned *value* (flag bitmask) is bit-exact with upstream constants;
//! which features a given CPU reports depends on hardware, exactly as in C.

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

// --- x86 flags (cpu.h lower 16 bits + slow markers) ---
pub const AV_CPU_FLAG_MMX: i32 = 0x0001;
pub const AV_CPU_FLAG_MMXEXT: i32 = 0x0002;
pub const AV_CPU_FLAG_MMX2: i32 = 0x0002;
pub const AV_CPU_FLAG_3DNOW: i32 = 0x0004;
pub const AV_CPU_FLAG_SSE: i32 = 0x0008;
pub const AV_CPU_FLAG_SSE2: i32 = 0x0010;
pub const AV_CPU_FLAG_SSE2SLOW: i32 = 0x4000_0000;
pub const AV_CPU_FLAG_3DNOWEXT: i32 = 0x0020;
pub const AV_CPU_FLAG_SSE3: i32 = 0x0040;
pub const AV_CPU_FLAG_SSE3SLOW: i32 = 0x2000_0000;
pub const AV_CPU_FLAG_SSSE3: i32 = 0x0080;
pub const AV_CPU_FLAG_SSSE3SLOW: i32 = 0x0400_0000;
pub const AV_CPU_FLAG_ATOM: i32 = 0x1000_0000;
pub const AV_CPU_FLAG_SSE4: i32 = 0x0100;
pub const AV_CPU_FLAG_SSE42: i32 = 0x0200;
pub const AV_CPU_FLAG_AESNI: i32 = 0x80000;
pub const AV_CPU_FLAG_CLMUL: i32 = 0x400000;
pub const AV_CPU_FLAG_AVX: i32 = 0x4000;
pub const AV_CPU_FLAG_AVXSLOW: i32 = 0x8000000;
pub const AV_CPU_FLAG_XOP: i32 = 0x0400;
pub const AV_CPU_FLAG_FMA4: i32 = 0x0800;
pub const AV_CPU_FLAG_CMOV: i32 = 0x1000;
pub const AV_CPU_FLAG_AVX2: i32 = 0x8000;
pub const AV_CPU_FLAG_FMA3: i32 = 0x10000;
pub const AV_CPU_FLAG_BMI1: i32 = 0x20000;
pub const AV_CPU_FLAG_BMI2: i32 = 0x40000;
pub const AV_CPU_FLAG_AVX512: i32 = 0x100000;
pub const AV_CPU_FLAG_AVX512ICL: i32 = 0x200000;
pub const AV_CPU_FLAG_AVXVNNI: i32 = 0x800000;
pub const AV_CPU_FLAG_SLOW_GATHER: i32 = 0x2000000;

// --- ARM flags ---
pub const AV_CPU_FLAG_ARMV5TE: i32 = 1 << 0;
pub const AV_CPU_FLAG_ARMV6: i32 = 1 << 1;
pub const AV_CPU_FLAG_ARMV6T2: i32 = 1 << 2;
pub const AV_CPU_FLAG_VFP: i32 = 1 << 3;
pub const AV_CPU_FLAG_VFPV3: i32 = 1 << 4;
pub const AV_CPU_FLAG_NEON: i32 = 1 << 5;
pub const AV_CPU_FLAG_ARMV8: i32 = 1 << 6;
pub const AV_CPU_FLAG_VFP_VM: i32 = 1 << 7;
pub const AV_CPU_FLAG_DOTPROD: i32 = 1 << 8;
pub const AV_CPU_FLAG_I8MM: i32 = 1 << 9;
pub const AV_CPU_FLAG_SVE: i32 = 1 << 10;
pub const AV_CPU_FLAG_SVE2: i32 = 1 << 11;
pub const AV_CPU_FLAG_SME: i32 = 1 << 12;
pub const AV_CPU_FLAG_ARM_CRC: i32 = 1 << 13;
pub const AV_CPU_FLAG_SME2: i32 = 1 << 14;
pub const AV_CPU_FLAG_SME_I16I64: i32 = 1 << 15;
pub const AV_CPU_FLAG_SETEND: i32 = 1 << 16;
pub const AV_CPU_FLAG_PMULL: i32 = 1 << 17;
pub const AV_CPU_FLAG_EOR3: i32 = 1 << 18;
pub const AV_CPU_FLAG_ARM_AES: i32 = 1 << 19;

static FORCE_FLAGS: AtomicI32 = AtomicI32::new(-1); // -1 = no forcing (upstream)
static FLAGS_MASK: AtomicI32 = AtomicI32::new(i32::MAX);
static FORCE_COUNT: AtomicUsize = AtomicUsize::new(0); // 0 = no forcing

#[inline]
fn raw_detected_flags() -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut f: i32 = 0;
        if std::is_x86_feature_detected!("mmx") {
            f |= AV_CPU_FLAG_MMX;
        }
        if std::is_x86_feature_detected!("sse") {
            f |= AV_CPU_FLAG_SSE;
        }
        if std::is_x86_feature_detected!("sse2") {
            f |= AV_CPU_FLAG_SSE2;
            // SSE2SLOW microarch heuristics (Core1-era) are intentionally
            // not reproduced: modern CPUs never take that path, and FFmpeg
            // dropped the slow marks for all post-2015 cores.
        }
        if std::is_x86_feature_detected!("sse3") {
            f |= AV_CPU_FLAG_SSE3;
        }
        if std::is_x86_feature_detected!("ssse3") {
            f |= AV_CPU_FLAG_SSSE3;
        }
        if std::is_x86_feature_detected!("sse4.1") {
            f |= AV_CPU_FLAG_SSE4;
        }
        if std::is_x86_feature_detected!("sse4.2") {
            f |= AV_CPU_FLAG_SSE42;
        }
        // cmov is baseline on x86-64 (always present); report it directly.
        f |= AV_CPU_FLAG_CMOV;
        if std::is_x86_feature_detected!("aes") {
            f |= AV_CPU_FLAG_AESNI;
        }
        if std::is_x86_feature_detected!("pclmulqdq") {
            f |= AV_CPU_FLAG_CLMUL;
        }
        if std::is_x86_feature_detected!("avx") {
            f |= AV_CPU_FLAG_AVX;
        }
        if std::is_x86_feature_detected!("avx2") {
            f |= AV_CPU_FLAG_AVX2;
        }
        #[cfg(target_feature = "fma")]
        {
            f |= AV_CPU_FLAG_FMA3;
        }
        if std::is_x86_feature_detected!("fma") {
            f |= AV_CPU_FLAG_FMA3;
        }
        if std::is_x86_feature_detected!("bmi1") {
            f |= AV_CPU_FLAG_BMI1;
        }
        if std::is_x86_feature_detected!("bmi2") {
            f |= AV_CPU_FLAG_BMI2;
        }
        if std::is_x86_feature_detected!("avx512f") {
            f |= AV_CPU_FLAG_AVX512;
        }
        f
    }
    #[cfg(target_arch = "aarch64")]
    {
        let mut f: i32 = 0;
        if core::arch::is_aarch64_feature_detected!("neon") {
            f |= AV_CPU_FLAG_NEON;
        }
        if core::arch::is_aarch64_feature_detected!("vfpv3") {
            f |= AV_CPU_FLAG_VFPV3;
        }
        if core::arch::is_aarch64_feature_detected!("crc") {
            f |= AV_CPU_FLAG_ARM_CRC;
        }
        if core::arch::is_aarch64_feature_detected!("dotprod") {
            f |= AV_CPU_FLAG_DOTPROD;
        }
        if core::arch::is_aarch64_feature_detected!("aes") {
            f |= AV_CPU_FLAG_ARM_AES;
        }
        if core::arch::is_aarch64_feature_detected!("sve") {
            f |= AV_CPU_FLAG_SVE;
        }
        if core::arch::is_aarch64_feature_detected!("sve2") {
            f |= AV_CPU_FLAG_SVE2;
        }
        f
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

/// `av_get_cpu_flags()` — detected flags, honoring force/mask (upstream
/// semantics: `forced >= 0 ? forced & mask : detected & mask`).
pub fn av_get_cpu_flags() -> i32 {
    let mask = FLAGS_MASK.load(Ordering::Relaxed);
    let forced = FORCE_FLAGS.load(Ordering::Relaxed);
    let base = if forced >= 0 { forced } else { raw_detected_flags() };
    base & mask
}

/// `av_force_cpu_flags(flags)` — `-1` disables forcing.
pub fn av_force_cpu_flags(flags: i32) {
    FORCE_FLAGS.store(flags, Ordering::Relaxed);
}

/// `av_set_cpu_flags_mask(mask)` — restricts which flags may be reported.
pub fn av_set_cpu_flags_mask(mask: i32) {
    FLAGS_MASK.store(mask, Ordering::Relaxed);
}

/// `av_get_cpu_flags_mask()` (audience: tests/tools).
pub fn av_get_cpu_flags_mask() -> i32 {
    FLAGS_MASK.load(Ordering::Relaxed)
}

/// `av_parse_cpu_caps(flags, s)` — parse a whitespace/comma separated list
/// of flag names (`avx2`, `sse4.1`, `mmx`, ...) updating `*flags`.
/// Returns 0 on success, `AVERROR(EINVAL)` on unknown token (mirrors the
/// upstream parser's `-EINVAL`... upstream returns <0; exact code is
/// AVERROR(EINVAL) in current master for unknown caps).
pub fn av_parse_cpu_caps(flags: &mut i32, s: &str) -> Result<(), crate::error::AvError> {
    for tok in s.split(|c: char| c.is_whitespace() || c == ',' || c == '+') {
        if tok.is_empty() {
            continue;
        }
        let (name, set) = match tok.strip_prefix('-') {
            Some(rest) => (rest, false),
            None => (tok, true),
        };
        let bit = match name {
            "mmx" => AV_CPU_FLAG_MMX,
            "mmxext" | "mmx2" => AV_CPU_FLAG_MMXEXT,
            "3dnow" => AV_CPU_FLAG_3DNOW,
            "sse" => AV_CPU_FLAG_SSE,
            "sse2" => AV_CPU_FLAG_SSE2,
            "3dnowext" => AV_CPU_FLAG_3DNOWEXT,
            "sse3" => AV_CPU_FLAG_SSE3,
            "ssse3" => AV_CPU_FLAG_SSSE3,
            "sse4" | "sse4.1" => AV_CPU_FLAG_SSE4,
            "sse4.2" => AV_CPU_FLAG_SSE42,
            "aesni" | "aes" => AV_CPU_FLAG_AESNI,
            "clmul" | "pclmulqdq" => AV_CPU_FLAG_CLMUL,
            "avx" => AV_CPU_FLAG_AVX,
            "xop" => AV_CPU_FLAG_XOP,
            "fma4" => AV_CPU_FLAG_FMA4,
            "cmov" => AV_CPU_FLAG_CMOV,
            "avx2" => AV_CPU_FLAG_AVX2,
            "fma3" | "fma" => AV_CPU_FLAG_FMA3,
            "bmi1" => AV_CPU_FLAG_BMI1,
            "bmi2" => AV_CPU_FLAG_BMI2,
            "avx512" | "avx512f" => AV_CPU_FLAG_AVX512,
            "avx512icl" => AV_CPU_FLAG_AVX512ICL,
            "avxvnnI" => AV_CPU_FLAG_AVXVNNI,
            "avxvnn" => AV_CPU_FLAG_AVXVNNI,
            "neon" => AV_CPU_FLAG_NEON,
            _ => return Err(crate::error::AvError::from_errno(22)),
        };
        if set {
            *flags |= bit;
        } else {
            *flags &= !bit;
        }
    }
    Ok(())
}

/// `av_cpu_count()` — logical cores (forced override honored).
pub fn av_cpu_count() -> usize {
    let forced = FORCE_COUNT.load(Ordering::Relaxed);
    if forced >= 1 {
        return forced;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// `av_cpu_force_count(count)` — count < 1 disables forcing.
pub fn av_cpu_force_count(count: i32) {
    let v = if count < 1 { 0 } else { count as usize };
    FORCE_COUNT.store(v, Ordering::Relaxed);
}

/// `av_cpu_max_align()` — max alignment FFmpeg may require given enabled
/// flags: 64 with AVX-512, 32 with AVX/AVX2, else 16 (8 without SSE+).
pub fn av_cpu_max_align() -> usize {
    let f = av_get_cpu_flags();
    if f & AV_CPU_FLAG_AVX512 != 0 {
        64
    } else if f & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2) != 0 {
        32
    } else if f & (AV_CPU_FLAG_SSE | AV_CPU_FLAG_NEON) != 0 {
        16
    } else {
        8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_constants_match_upstream() {
        assert_eq!(AV_CPU_FLAG_MMX, 0x0001);
        assert_eq!(AV_CPU_FLAG_SSE2, 0x0010);
        assert_eq!(AV_CPU_FLAG_SSSE3, 0x0080);
        assert_eq!(AV_CPU_FLAG_AVX, 0x4000);
        assert_eq!(AV_CPU_FLAG_AVX2, 0x8000);
        assert_eq!(AV_CPU_FLAG_FMA3, 0x10000);
        assert_eq!(AV_CPU_FLAG_AVX512, 0x100000);
        assert_eq!(AV_CPU_FLAG_NEON, 1 << 5);
    }

    #[test]
    fn force_and_mask_semantics() {
        // save/restore global state (tests run in parallel within crate;
        // use a single test fn for all global mutations).
        let saved_mask = av_get_cpu_flags_mask();
        av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
        assert_eq!(av_get_cpu_flags(), AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
        av_set_cpu_flags_mask(AV_CPU_FLAG_AVX2);
        assert_eq!(av_get_cpu_flags(), AV_CPU_FLAG_AVX2);
        av_force_cpu_flags(-1);
        av_set_cpu_flags_mask(saved_mask);
        assert!(av_cpu_count() >= 1);
        assert!(matches!(av_cpu_max_align(), 8 | 16 | 32 | 64));
    }

    #[test]
    fn parse_cpu_caps_cases() {
        let mut f: i32 = 0;
        av_parse_cpu_caps(&mut f, "avx2 sse4.1").unwrap();
        assert_ne!(f & AV_CPU_FLAG_AVX2, 0);
        assert_ne!(f & AV_CPU_FLAG_SSE4, 0);
        av_parse_cpu_caps(&mut f, "-avx2").unwrap();
        assert_eq!(f & AV_CPU_FLAG_AVX2, 0);
        assert!(av_parse_cpu_caps(&mut f, "nonsenseflag").is_err());
        av_parse_cpu_caps(&mut f, "").unwrap();
    }

    #[test]
    fn force_count_override() {
        av_cpu_force_count(4);
        assert_eq!(av_cpu_count(), 4);
        av_cpu_force_count(0);
        assert!(av_cpu_count() >= 1);
    }
}
