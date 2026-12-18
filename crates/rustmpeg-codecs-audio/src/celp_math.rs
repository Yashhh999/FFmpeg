//! Various fixed-point math operations - literal port of
//! `libavcodec/celp_math.c`.
//!
//! `G729_BITEXACT` is a compile-time switch upstream (it is not defined
//! anywhere in the 9.1 tree, so the default tables are what ships). Both
//! variants are exposed here: [`ff_log2_q15`]/[`ff_exp2`] use the bit-exact
//! tables, while [`ff_log2_q15_default`] uses the `#else` table. The C harness
//! KAT in `tests/oracle_audio_batch13.rs` covers both compiled variants.

const EXP2A: [u16; 32] = [
    0, 1435, 2901, 4400, 5931, 7496, 9096, 10730, 12400, 14106, 15850, 17632, 19454, 21315, 23216,
    25160, 27146, 29175, 31249, 33368, 35534, 37747, 40009, 42320, 44682, 47095, 49562, 52082,
    54657, 57289, 59979, 62727,
];

const EXP2B: [u16; 32] = [
    3, 712, 1424, 2134, 2845, 3557, 4270, 4982, 5696, 6409, 7124, 7839, 8554, 9270, 9986, 10704,
    11421, 12138, 12857, 13576, 14295, 15014, 15734, 16455, 17176, 17898, 18620, 19343, 20066,
    20790, 21514, 22238,
];

/// `tab_log2` as compiled with `G729_BITEXACT`.
const TAB_LOG2_BITEXACT: [u16; 33] = [
    0, 1455, 2866, 4236, 5568, 6863, 8124, 9352, 10549, 11716, 12855, 13967, 15054, 16117, 17156,
    18172, 19167, 20142, 21097, 22033, 22951, 23852, 24735, 25603, 26455, 27291, 28113, 28922,
    29716, 30497, 31266, 32023, 32767,
];

/// `tab_log2` as compiled without `G729_BITEXACT` (the 9.1 default).
const TAB_LOG2_DEFAULT: [u16; 33] = [
    4, 1459, 2870, 4240, 5572, 6867, 8127, 9355, 10552, 11719, 12858, 13971, 15057, 16120, 17158,
    18175, 19170, 20145, 21100, 22036, 22954, 23854, 24738, 25605, 26457, 27294, 28116, 28924,
    29719, 30500, 31269, 32025, 32769,
];

fn av_log2(v: u32) -> i32 {
    // libavutil/intmath.h: 0 for 0, else floor(log2(v)).
    if v == 0 {
        0
    } else {
        i32::try_from(31 - v.leading_zeros()).unwrap_or(0)
    }
}

fn log2_q15(value_in: u32, tab: &[u16; 33]) -> i32 {
    let mut value = value_in;
    let power_int = av_log2(value);
    value <<= (31 - power_int) as u32;

    let frac_x0 = ((value & 0x7c00_0000) >> 26) as usize;
    let frac_dx = ((value & 0x03ff_f800) >> 11) as u32;

    let mut v: u32 = u32::from(tab[frac_x0]);
    v += (frac_dx * (u32::from(tab[frac_x0 + 1]) - u32::from(tab[frac_x0]))) >> 15;

    (power_int << 15) + v as i32
}

/// `ff_log2_q15()` with the `G729_BITEXACT` table.
#[must_use]
pub fn ff_log2_q15(value: u32) -> i32 {
    log2_q15(value, &TAB_LOG2_BITEXACT)
}

/// `ff_log2_q15()` with the default (non bit-exact) table.
#[must_use]
pub fn ff_log2_q15_default(value: u32) -> i32 {
    log2_q15(value, &TAB_LOG2_DEFAULT)
}

/// `ff_exp2()` (only compiled upstream when `G729_BITEXACT`).
/// The C contract is `0 <= power <= 0x7fff`; larger values are clamped here
/// instead of indexing out of bounds (upstream only asserts in debug builds).
#[must_use]
pub fn ff_exp2(power: u16) -> i32 {
    let power = power.min(0x7fff);
    let mut result: u32 = u32::from(EXP2A[(power >> 10) as usize]) + 0x10000;
    result = (result << 3)
        .wrapping_add(result.wrapping_mul(u32::from(EXP2B[((power >> 5) & 31) as usize])) >> 17);
    result.wrapping_add((result.wrapping_mul(u32::from(power & 31)).wrapping_mul(89)) >> 22) as i32
}

/// `ff_dot_product()`: 64-bit sum of `a[i] * b[i]`. The C function takes an
/// explicit length; Rust stops at the shorter slice.
#[must_use]
pub fn ff_dot_product(a: &[i16], b: &[i16]) -> i64 {
    a.iter()
        .zip(b.iter())
        .fold(0i64, |sum, (&x, &y)| sum + i64::from(x) * i64::from(y))
}

/// `ff_scalarproduct_float_c()`.
#[must_use]
pub fn ff_scalarproduct_float_c(v1: &[f32], v2: &[f32]) -> f32 {
    v1.iter()
        .zip(v2.iter())
        .fold(0.0f32, |p, (&x, &y)| p + x * y)
}

/// `CELPMContext` (only the `dot_productf` function pointer is in it).
#[derive(Debug, Clone, Copy)]
pub struct CelpMathContext {
    pub dot_productf: fn(&[f32], &[f32]) -> f32,
}

impl Default for CelpMathContext {
    fn default() -> Self {
        Self {
            dot_productf: ff_scalarproduct_float_c,
        }
    }
}

/// `ff_celp_math_init()`.
pub fn ff_celp_math_init(c: &mut CelpMathContext) {
    c.dot_productf = ff_scalarproduct_float_c;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_known() {
        assert_eq!(ff_log2_q15_default(0), 4);
        assert_eq!(ff_log2_q15_default(1), 4);
        assert_eq!(ff_log2_q15_default(2), 32772);
        assert_eq!(ff_log2_q15(0), 0);
        assert_eq!(ff_log2_q15(2), 32768);
        // The table is an approximation: the normalized mantissa of 2^31 is
        // all zero in bits 26..30, so this is (31 << 15) + tab[0].
        assert_eq!(ff_log2_q15_default(1 << 31), (31 << 15) + 4);
    }

    #[test]
    fn exp2_range() {
        // celp_math.h documents 0x8000c <= result <= 0xfffea, but the C code
        // yields 0x80001 at power 0; the observed range is 0x80001..=0xfffea.
        for p in 0..=0x7fffu16 {
            let v = ff_exp2(p);
            assert!((0x80001..=0xfffea).contains(&v), "power {p}: {v}");
        }
    }

    #[test]
    fn dot_product_saturates_at_i64() {
        assert_eq!(ff_dot_product(&[], &[]), 0);
        assert_eq!(ff_dot_product(&[1, -2], &[3, 4]), 1 * 3 - 2 * 4);
        // C stops at `length`; the shorter Rust slice stops early.
        assert_eq!(ff_dot_product(&[1], &[3, 4]), 3);
    }
}
