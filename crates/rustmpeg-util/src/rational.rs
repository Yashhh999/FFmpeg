//! `AVRational` and the `av_*_q` family — literal port of
//! `libavutil/rational.h` + `rational.c` (upstream @ 6f15ff6).
//!
//! `av_reduce` is the continued-fraction algorithm with convergent bounding;
//! it is NOT `num/gcd(den)` with clamping — the boundary behavior differs and
//! demuxers/monitors depend on it bit-for-bit.

use crate::char::{av_log2_u64, ff_max_i32, ff_min};
use crate::mathematics::av_gcd;

/// Rational number (pair of numerator and denominator). `den == 0` with
/// `num != 0` represents ±infinity depending on the sign of `num`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct AVRational {
    pub num: i32,
    pub den: i32,
}

impl AVRational {
    #[inline]
    pub const fn new(num: i32, den: i32) -> Self {
        Self { num, den }
    }

    /// `av_make_q` — no reduction.
    #[inline]
    pub const fn make_q(num: i32, den: i32) -> Self {
        Self { num, den }
    }

    /// `av_q2d`.
    #[inline]
    pub fn q2d(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// `av_inv_q` — swap num/den (no normalization).
    #[inline]
    pub const fn inv_q(self) -> Self {
        Self {
            num: self.den,
            den: self.num,
        }
    }

    /// `av_reduce` as a method: reduces `num/den` bounded by `max`.
    /// Returns `(dst, exact)` where exact=1 iff the reduction was lossless.
    #[inline]
    pub fn reduce(num: i64, den: i64, max: i64) -> (Self, i32) {
        let (n, d, exact) = av_reduce(num, den, max);
        (AVRational::new(n, d), exact)
    }

    /// `av_mul_q`.
    #[inline]
    pub fn mul_q(self, c: AVRational) -> AVRational {
        av_mul_q(self, c)
    }

    /// `av_div_q`.
    #[inline]
    pub fn div_q(self, c: AVRational) -> AVRational {
        av_div_q(self, c)
    }

    /// `av_add_q`.
    #[inline]
    pub fn add_q(self, c: AVRational) -> AVRational {
        av_add_q(self, c)
    }

    /// `av_sub_q`.
    #[inline]
    pub fn sub_q(self, c: AVRational) -> AVRational {
        av_sub_q(self, c)
    }
}

impl core::fmt::Display for AVRational {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

/// `av_cmp_q`: 0 if equal, 1 if a>b, -1 if a<b, `i32::MIN` if either is 0/0.
#[inline]
pub fn av_cmp_q(a: AVRational, b: AVRational) -> i32 {
    let tmp: i64 = a.num as i64 * b.den as i64 - b.num as i64 * a.den as i64;
    if tmp != 0 {
        (((tmp ^ a.den as i64 ^ b.den as i64) >> 63) | 1) as i32
    } else if b.den != 0 && a.den != 0 {
        0
    } else if a.num != 0 && b.num != 0 {
        (a.num >> 31) - (b.num >> 31)
    } else {
        i32::MIN
    }
}

/// `av_reduce(dst_num, dst_den, num, den, max)` — exact port.
///
/// Returns `(dst_num, dst_den, exact)`.
pub fn av_reduce(num_in: i64, den_in: i64, max: i64) -> (i32, i32, i32) {
    let mut a0 = AVRational::new(0, 1);
    let mut a1 = AVRational::new(1, 0);
    let sign = (num_in < 0) != (den_in < 0);
    let gcd = av_gcd(ff_abs64(num_in), ff_abs64(den_in));

    let mut num = num_in;
    let mut den = den_in;
    if gcd != 0 {
        num = ff_abs64(num) / gcd;
        den = ff_abs64(den) / gcd;
    }
    if num <= max && den <= max {
        a1 = AVRational::new(num as i32, den as i32);
        den = 0;
    }

    while den != 0 {
        let x: i64 = num / den;
        let next_den: i64 = num - den * x;
        let a2n: i64 = x * a1.num as i64 + a0.num as i64;
        let a2d: i64 = x * a1.den as i64 + a0.den as i64;

        if a2n > max || a2d > max {
            let mut x = x;
            if a1.num != 0 {
                x = (max - a0.num as i64) / a1.num as i64;
            }
            if a1.den != 0 {
                x = ff_min(x, (max - a0.den as i64) / a1.den as i64);
            }
            if den * (2 * x * a1.den as i64 + a0.den as i64) > num * a1.den as i64 {
                a1 = AVRational::new(
                    (x * a1.num as i64 + a0.num as i64) as i32,
                    (x * a1.den as i64 + a0.den as i64) as i32,
                );
            }
            break;
        }

        a0 = a1;
        a1 = AVRational::new(a2n as i32, a2d as i32);
        num = den;
        den = next_den;
    }
    // av_assert2(av_gcd(a1.num, a1.den) <= 1) && bounds — debug_assert only.
    debug_assert!(av_gcd(a1.num as i64, a1.den as i64).unsigned_abs() <= 1);
    debug_assert!(a1.num as i64 <= max && a1.den as i64 <= max);

    let dst_num = if sign { -a1.num } else { a1.num };
    let dst_den = a1.den;
    let exact = if den == 0 { 1 } else { 0 };
    (dst_num, dst_den, exact)
}

#[inline]
const fn ff_abs64(a: i64) -> i64 {
    if a < 0 { a.saturating_neg() } else { a }
}

/// `av_mul_q(b, c)`.
pub fn av_mul_q(mut b: AVRational, c: AVRational) -> AVRational {
    let (n, d, _) = av_reduce(b.num as i64 * c.num as i64, b.den as i64 * c.den as i64, i32::MAX as i64);
    b.num = n;
    b.den = d;
    b
}

/// `av_div_q(b, c)`.
pub fn av_div_q(b: AVRational, c: AVRational) -> AVRational {
    av_mul_q(b, AVRational::new(c.den, c.num))
}

/// `av_add_q(b, c)`.
pub fn av_add_q(mut b: AVRational, c: AVRational) -> AVRational {
    let num = b.num as i64 * c.den as i64 + c.num as i64 * b.den as i64;
    let den = b.den as i64 * c.den as i64;
    let (n, d, _) = av_reduce(num, den, i32::MAX as i64);
    b.num = n;
    b.den = d;
    b
}

/// `av_sub_q(b, c)`.
pub fn av_sub_q(mut b: AVRational, c: AVRational) -> AVRational {
    let num = b.num as i64 * c.den as i64 - c.num as i64 * b.den as i64;
    let den = b.den as i64 * c.den as i64;
    let (n, d, _) = av_reduce(num, den, i32::MAX as i64);
    b.num = n;
    b.den = d;
    b
}

/// `av_d2q(d, max)`. NaN → {0,0}; |d| > INT_MAX+3 → {±1, 0}.
pub fn av_d2q(d: f64, max: i32) -> AVRational {
    if d.is_nan() {
        return AVRational::new(0, 0);
    }
    if d.abs() > (i32::MAX as f64) + 3.0 {
        return AVRational::new(if d < 0.0 { -1 } else { 1 }, 0);
    }
    // frexp exponent: d = m * 2^e, m in [0.5, 1). Extract from bits.
    let exponent = frexp_exponent(d);
    let exponent = ff_max_i32(exponent - 1, 0);
    // den = 1LL << (62 - exponent); exponent <= 31 here since |d| <= INT_MAX+3
    // after the early return, except tiny d where exponent is negative → clamped
    // to 0 via ff_max above; 62 - exponent fits i64 shift for exponent in [0, 62].
    let den: i64 = 1i64 << (62 - exponent);
    let num = (d * den as f64 + 0.5).floor() as i64;
    let (n, dn, _) = av_reduce(num, den, max as i64);
    AVRational::new(n, dn)
}

/// C `frexp` exponent recovery: for d != 0, d = frac * 2^exp, frac in [0.5,1).
fn frexp_exponent(d: f64) -> i32 {
    if d == 0.0 {
        return 0;
    }
    let bits = d.to_bits();
    let biased = ((bits >> 52) & 0x7FF) as i32;
    biased - 1022
}

/// `av_nearer_q(q, q1, q2)` — which of q1/q2 is nearer to q (sign convention
/// identical to upstream).
pub fn av_nearer_q(q: AVRational, q1: AVRational, q2: AVRational) -> i32 {
    use crate::mathematics::{AvRounding, av_rescale_rnd};
    let a: i64 = q1.num as i64 * q2.den as i64 + q2.num as i64 * q1.den as i64;
    let b: i64 = 2 * q1.den as i64 * q2.den as i64;
    let x_up = av_rescale_rnd(a, q.den as i64, b, AvRounding::Up);
    let x_down = av_rescale_rnd(a, q.den as i64, b, AvRounding::Down);
    ((x_up > q.num as i64) as i32 - (x_down < q.num as i64) as i32) * av_cmp_q(q2, q1)
}

/// `av_find_nearest_q_idx(q, q_list)` — q_list terminated by `{0, 0}`.
pub fn av_find_nearest_q_idx(q: AVRational, q_list: &[AVRational]) -> i32 {
    let mut nearest_q_idx: i32 = 0;
    let mut i = 0usize;
    while i < q_list.len() && q_list[i].den != 0 {
        if av_nearer_q(q, q_list[i], q_list[nearest_q_idx as usize]) > 0 {
            nearest_q_idx = i as i32;
        }
        i += 1;
    }
    nearest_q_idx
}

/// `av_q2intfloat(q)` — IEEE-754 float expressed as fixed-point u32 bits.
pub fn av_q2intfloat(q: AVRational) -> u32 {
    use crate::mathematics::av_rescale;
    let mut num: i64 = q.num as i64;
    let mut den: i64 = q.den as i64;
    let mut sign: u32 = 0;

    if den < 0 {
        den = -den;
        num = -num;
    }
    if num < 0 {
        num = -num;
        sign = 1u32 << 31;
    }

    if num == 0 && den == 0 {
        return 0xFFC0_0000;
    }
    if num == 0 {
        return 0;
    }
    if den == 0 {
        return sign | 0x7F80_0000;
    }

    let mut shift: i32 = 23 + av_log2_u64(den as u64) - av_log2_u64(num as u64);
    let mut n: i64 = if shift >= 0 {
        av_rescale(num, 1i64 << shift, den)
    } else {
        av_rescale(num, 1, den << ((-shift) as u32))
    };

    shift -= if n >= (1 << 24) { 1 } else { 0 };
    shift += if n < (1 << 23) { 1 } else { 0 };

    n = if shift >= 0 {
        av_rescale(num, 1i64 << shift, den)
    } else {
        av_rescale(num, 1, den << ((-shift) as u32))
    };

    debug_assert!(n < (1 << 24));
    debug_assert!(n >= (1 << 23));

    sign | (((150 - shift) as u32) << 23) | ((n - (1 << 23)) as u32)
}

/// `av_gcd_q(a, b, max_den, def)`.
pub fn av_gcd_q(a: AVRational, b: AVRational, max_den: i32, def: AVRational) -> AVRational {
    let gcd = av_gcd(a.den as i64, b.den as i64);
    let lcm = (a.den as i64 / gcd) * b.den as i64;
    if lcm < max_den as i64 {
        AVRational::make_q(av_gcd(a.num as i64, b.num as i64) as i32, lcm as i32)
    } else {
        def
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmp_q_cases() {
        assert_eq!(av_cmp_q(AVRational::new(1, 2), AVRational::new(2, 4)), 0);
        assert_eq!(av_cmp_q(AVRational::new(3, 4), AVRational::new(1, 2)), 1);
        assert_eq!(av_cmp_q(AVRational::new(1, 2), AVRational::new(3, 4)), -1);
        assert_eq!(av_cmp_q(AVRational::new(0, 0), AVRational::new(1, 2)), i32::MIN);
        assert_eq!(av_cmp_q(AVRational::new(1, 0), AVRational::new(0, 0)), i32::MIN);
        // both nums nonzero, dens zero: sign compare via (num>>31) difference
        assert_eq!(av_cmp_q(AVRational::new(1, 0), AVRational::new(-1, 0)), 1);
        assert_eq!(av_cmp_q(AVRational::new(-1, 0), AVRational::new(1, 0)), -1);
    }

    #[test]
    fn reduce_cases() {
        let (n, d, e) = av_reduce(2, 4, i32::MAX as i64);
        assert_eq!((n, d, e), (1, 2, 1));
        let (n, d, _) = av_reduce(-6, 8, i32::MAX as i64);
        assert_eq!((n, d), (-3, 4));
        let (n, d, _) = av_reduce(6, -8, i32::MAX as i64);
        assert_eq!((n, d), (-3, 4));
        let (n, d, _) = av_reduce(-6, -8, i32::MAX as i64);
        assert_eq!((n, d), (3, 4));
        let (n, d, e) = av_reduce(0, 5, i32::MAX as i64);
        assert_eq!((n, d, e), (0, 1, 1));
        // bounded: 355/113 (pi approx) with max 100 -> best convergent 22/7-ish path
        let (n, d, _) = av_reduce(355, 113, 100);
        assert!(n.abs() <= 100 && d <= 100);
        // known FATE-style: av_reduce(30000, 1001) stays exact
        let (n, d, e) = av_reduce(30000, 1001, i32::MAX as i64);
        assert_eq!((n, d, e), (30000, 1001, 1));
    }

    #[test]
    fn arithmetic_q() {
        assert_eq!(
            av_mul_q(AVRational::new(2, 3), AVRational::new(3, 4)),
            AVRational::new(1, 2)
        );
        assert_eq!(
            av_div_q(AVRational::new(1, 2), AVRational::new(1, 4)),
            AVRational::new(2, 1)
        );
        assert_eq!(
            av_add_q(AVRational::new(1, 2), AVRational::new(1, 3)),
            AVRational::new(5, 6)
        );
        assert_eq!(
            av_sub_q(AVRational::new(1, 2), AVRational::new(1, 3)),
            AVRational::new(1, 6)
        );
        assert_eq!(AVRational::new(3, 4).inv_q(), AVRational::new(4, 3));
        assert!((AVRational::new(1, 4).q2d() - 0.25).abs() < 1e-15);
    }

    #[test]
    fn d2q_cases() {
        assert_eq!(av_d2q(f64::NAN, 1000), AVRational::new(0, 0));
        assert_eq!(av_d2q(f64::INFINITY, 1000), AVRational::new(1, 0));
        assert_eq!(av_d2q(f64::NEG_INFINITY, 1000), AVRational::new(-1, 0));
        assert_eq!(av_d2q(0.5, 1000), AVRational::new(1, 2));
        assert_eq!(av_d2q(0.25, 1000), AVRational::new(1, 4));
        assert_eq!(av_d2q(-0.5, 1000), AVRational::new(-1, 2));
        assert_eq!(av_d2q(1.0, 1000), AVRational::new(1, 1));
        assert_eq!(av_d2q(0.0, 1000), AVRational::new(0, 1));
        // 29.97 approx: 2997/100
        let r = av_d2q(29.97, 100000);
        assert!((r.q2d() - 29.97).abs() < 1e-4, "{:?}", r);
    }

    #[test]
    fn nearer_and_gcd_q() {
        // q=1.0, q1=0.9 closer than q2=0.5 => av_nearer_q > 0 when q1 nearer
        let q = AVRational::new(1, 1);
        let near = AVRational::new(9, 10);
        let far = AVRational::new(1, 2);
        assert!(av_nearer_q(q, near, far) > 0);
        assert!(av_nearer_q(q, far, near) < 0);
        let list = [
            AVRational::new(1, 25),
            AVRational::new(1, 30),
            AVRational::new(0, 0),
        ];
        assert_eq!(av_find_nearest_q_idx(AVRational::new(1, 29), &list), 1);
        let def = AVRational::new(1, 1);
        // gcd(den)=gcd(6,9)=3, lcm=(6/3)*9=18 < 100 => {gcd(2,3)=1, 18}
        assert_eq!(
            av_gcd_q(AVRational::new(2, 6), AVRational::new(3, 9), 100, def),
            AVRational::new(1, 18)
        );
        assert_eq!(
            av_gcd_q(AVRational::new(1, 1000), AVRational::new(1, 999), 10, def),
            def
        );
    }

    #[test]
    fn q2intfloat_cases() {
        // 1.0 -> IEEE754 0x3F800000 ; 0.5 -> 0x3F000000 ; 2.0 -> 0x40000000
        assert_eq!(av_q2intfloat(AVRational::new(1, 1)), 0x3F80_0000);
        assert_eq!(av_q2intfloat(AVRational::new(1, 2)), 0x3F00_0000);
        assert_eq!(av_q2intfloat(AVRational::new(2, 1)), 0x4000_0000);
        assert_eq!(av_q2intfloat(AVRational::new(0, 1)), 0);
        assert_eq!(av_q2intfloat(AVRational::new(0, 0)), 0xFFC0_0000);
        assert_eq!(av_q2intfloat(AVRational::new(1, 0)), 0x7F80_0000);
        assert_eq!(av_q2intfloat(AVRational::new(-1, 0)), 0xFF80_0000);
        // cross-check bit patterns against f32::from_bits for a few values
        for &(n, d) in &[(3i32, 2i32), (22, 7), (355, 113), (-7, 3)] {
            let bits = av_q2intfloat(AVRational::new(n, d));
            let f = f32::from_bits(bits);
            let expect = n as f32 / d as f32;
            assert!((f - expect).abs() <= f32::EPSILON * expect.abs().max(1.0) * 4.0, "{} {} got {} expect {}", n, d, f, expect);
        }
        let _ = ff_min(0, 0);
    }
}
