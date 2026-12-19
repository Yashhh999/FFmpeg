//! C integer helpers from `libavutil/common.h` / `intmath.h` (scalar paths).
//!
//! These mirror the C macros bit-for-bit, including the `x|1` guard in
//! `ff_log2` (so `av_log2(0) == 0`) and wrapping arithmetic where C wraps.

/// `FFABS(a)` for i32 — note C's `FFABS(INT_MIN)` is UB; Rust saturating_abs
/// is the defined behavior we adopt (callers never pass INT_MIN per upstream
/// invariants).
#[inline]
pub const fn ff_abs(a: i32) -> i32 {
    if a < 0 { a.saturating_neg() } else { a }
}

/// `FFABS64U(a)` — absolute value widened to u64 without overflow.
#[inline]
pub const fn ff_abs64u(a: i64) -> u64 {
    if a <= 0 {
        (a as u64).wrapping_neg()
    } else {
        a as u64
    }
}

/// `FFMIN` / `FFMAX` (i64).
#[inline]
pub const fn ff_min(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}
#[inline]
pub const fn ff_max(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

/// `FFMIN` / `FFMAX` (i32).
#[inline]
pub const fn ff_min_i32(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}
#[inline]
pub const fn ff_max_i32(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// `av_clip64_c`: clamp into [amin, amax] (C asserts amin <= amax at level>=2).
#[inline]
pub const fn av_clip64(a: i64, amin: i64, amax: i64) -> i64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_c` (i32 clamp).
#[inline]
pub const fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_uint8_c`.
#[inline]
pub const fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        (!a >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_int8_c`.
#[inline]
pub const fn av_clip_int8(a: i32) -> i8 {
    if (a.wrapping_add(0x80) as u32) & !0xFF != 0 {
        ((a >> 31) ^ 0x7F) as i8
    } else {
        a as i8
    }
}

/// `av_clip_uint16_c`.
#[inline]
pub const fn av_clip_uint16(a: i32) -> u16 {
    if a & !0xFFFF != 0 {
        (!a >> 31) as u16
    } else {
        a as u16
    }
}

/// `av_clip_int16_c`.
#[inline]
pub const fn av_clip_int16(a: i32) -> i16 {
    if (a.wrapping_add(0x8000) as u32) & !0xFFFF != 0 {
        ((a >> 31) ^ 0x7FFF) as i16
    } else {
        a as i16
    }
}

/// `av_sat_add64_c`: saturating i64 addition.
#[inline]
pub const fn av_sat_add64(a: i64, b: i64) -> i64 {
    match a.checked_add(b) {
        Some(v) => v,
        None => {
            if a < 0 { i64::MIN } else { i64::MAX }
        }
    }
}

/// `av_sat_sub64_c`: saturating i64 subtraction.
#[inline]
pub const fn av_sat_sub64(a: i64, b: i64) -> i64 {
    match a.checked_sub(b) {
        Some(v) => v,
        None => {
            if a < 0 { i64::MIN } else { i64::MAX }
        }
    }
}

/// `av_log2(unsigned v)` = `ff_log2`: floor(log2(v)), with `av_log2(0) == 0`
/// (the `(v)|1` guard). C: `31 - __builtin_clz(v|1)`.
#[inline]
pub const fn av_log2(v: u32) -> i32 {
    31 - (v | 1).leading_zeros() as i32
}

/// `av_log2_16bit(unsigned v)` — same value, 16-bit-input fast path in C.
#[inline]
pub const fn av_log2_16bit(v: u32) -> i32 {
    av_log2(v)
}

/// `ceil_log2(x) = av_log2((x-1) << 1)` for x >= 1 (common.h helper).
#[inline]
pub const fn ceil_log2(x: u32) -> i32 {
    av_log2(x.wrapping_sub(1) << 1)
}

/// `ff_log2_tab[256]` (libavutil/log2_tab.c): `floor(log2(i))` per byte value,
/// with entry 0 unused by the fast path (`ff_log2` forces `v|1`).
pub static FF_LOG2_TAB: [u8; 256] = [
    0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

/// `ff_log2_c()` (intmath.h): table-based floor(log2(v)); `ff_log2_c(0) == 0`.
#[inline]
pub const fn ff_log2_c(v: u32) -> i32 {
    let mut v = v;
    let mut n = 0i32;
    if v & 0xffff_0000 != 0 {
        v >>= 16;
        n += 16;
    }
    if v & 0xff00 != 0 {
        v >>= 8;
        n += 8;
    }
    n + FF_LOG2_TAB[v as usize] as i32
}

/// `ff_log2_16bit_c()` (intmath.h): 16-bit-input fast path.
///
/// Trap: like C, this assumes `v <= 0xFFFF`; a larger value indexes past
/// `ff_log2_tab` (out-of-bounds read in C, bounds-check panic here).
#[inline]
pub const fn ff_log2_16bit_c(v: u32) -> i32 {
    let mut v = v;
    let mut n = 0i32;
    if v & 0xff00 != 0 {
        v >>= 8;
        n += 8;
    }
    n + FF_LOG2_TAB[v as usize] as i32
}

/// `ff_clz()`: count leading zero bits (32 for zero, as `ff_clz_c`).
#[inline]
pub const fn ff_clz(x: u32) -> u32 {
    x.leading_zeros()
}

/// `av_parity()`: parity (XOR of all bits) as 0 or 1.
#[inline]
pub const fn av_parity(v: u32) -> i32 {
    (v.count_ones() & 1) as i32
}

/// `ff_ctzll(v)`: count trailing zeros of a nonzero u64 (0 if v==0 per
/// `__builtin_ctzll` UB — Rust `trailing_zeros` returns 64; callers guard).
#[inline]
pub const fn ff_ctzll(v: i64) -> i32 {
    (v as u64).trailing_zeros() as i32
}

/// `ff_ctz(type v)`.
#[inline]
pub const fn ff_ctz(v: u32) -> i32 {
    v.trailing_zeros() as i32
}

/// `av_log2` for u64 (internal helper used by av_q2intfloat via 32-bit path).
#[inline]
pub const fn av_log2_u64(v: u64) -> i32 {
    if v == 0 {
        0
    } else {
        63 - v.leading_zeros() as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_matches_c() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(3), 1);
        assert_eq!(av_log2(4), 2);
        assert_eq!(av_log2(u32::MAX), 31);
        assert_eq!(av_log2(1 << 30), 30);
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(2), 1);
        assert_eq!(ceil_log2(3), 2);
        assert_eq!(ceil_log2(4), 2);
        assert_eq!(ceil_log2(5), 3);
    }

    #[test]
    fn clips_and_sat() {
        assert_eq!(av_clip_uint8(-1), 0);
        assert_eq!(av_clip_uint8(255), 255);
        assert_eq!(av_clip_uint8(256), 255);
        assert_eq!(av_clip_int8(-129), -128);
        assert_eq!(av_clip_int8(128), 127);
        assert_eq!(av_sat_add64(i64::MAX, 1), i64::MAX);
        assert_eq!(av_sat_add64(i64::MIN, -1), i64::MIN);
        assert_eq!(av_sat_sub64(i64::MIN, 1), i64::MIN);
        assert_eq!(av_sat_sub64(i64::MAX, -1), i64::MAX);
        assert_eq!(ff_abs64u(-5), 5);
        assert_eq!(ff_abs64u(i64::MIN), 1u64 << 63);
    }
}
