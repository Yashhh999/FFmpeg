//! Runtime feature dispatch honoring the libavutil CPU-flag mask.

use rustmpeg_util::cpu::{
    av_get_cpu_flags, AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_AVX512, AV_CPU_FLAG_BMI2,
    AV_CPU_FLAG_FMA3, AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE4, AV_CPU_FLAG_SSSE3,
};
use std::sync::OnceLock;

/// Cached point-in-time flags (recomputed when force/mask changes are
/// applied by tests through the util atomics — `cpu_flags()` always reads
/// fresh values, this lock only caches the *detection* probe cost).
#[derive(Debug, Clone, Copy)]
pub struct CpuCaps {
    pub flags: i32,
}

static CAPS: OnceLock<CpuCaps> = OnceLock::new();

fn probe() -> CpuCaps {
    CpuCaps {
        flags: av_get_cpu_flags(),
    }
}

/// Current effective flags (force/mask applied).
#[inline]
pub fn cpu_flags() -> i32 {
    // Fast path: cached detection OR-ed with live force/mask semantics is
    // handled inside av_get_cpu_flags(); keep it simple and correct by
    // querying each time (atomic loads are cheap; kernels dispatch once
    // per call chain, not per byte).
    let _ = CAPS.get_or_init(probe);
    av_get_cpu_flags()
}

#[inline]
pub fn has(flag: i32) -> bool {
    cpu_flags() & flag != 0
}

pub fn has_avx2() -> bool {
    has(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_AVX)
}
pub fn has_sse41() -> bool {
    has(AV_CPU_FLAG_SSE4)
}
pub fn has_ssse3() -> bool {
    has(AV_CPU_FLAG_SSSE3)
}
pub fn has_sse2() -> bool {
    has(AV_CPU_FLAG_SSE2)
}
pub fn has_fma3() -> bool {
    has(AV_CPU_FLAG_FMA3)
}
pub fn has_bmi2() -> bool {
    has(AV_CPU_FLAG_BMI2)
}
pub fn has_avx512() -> bool {
    has(AV_CPU_FLAG_AVX512)
}

/// Generic capability query by upstream flag bit.
pub fn supports(flag: i32) -> bool {
    has(flag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::cpu::{av_force_cpu_flags, av_set_cpu_flags_mask};

    #[test]
    fn dispatch_respects_mask() {
        // Single test touching globals (serial by construction).
        let saved_mask = rustmpeg_util::cpu::av_get_cpu_flags_mask();
        av_force_cpu_flags(AV_CPU_FLAG_AVX2);
        assert!(has_avx2());
        av_set_cpu_flags_mask(0);
        assert!(!has_avx2());
        av_set_cpu_flags_mask(saved_mask);
        av_force_cpu_flags(-1);
        // detection sanity: at least SSE2 on any x86_64
        #[cfg(target_arch = "x86_64")]
        assert!(has_sse2());
    }
}
