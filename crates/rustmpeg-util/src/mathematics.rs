//! `av_gcd`, `av_rescale_rnd` family, `av_compare_ts/mod`, `av_rescale_delta`,
//! `av_add_stable`, `av_bessel_i0` — literal port of `libavutil/mathematics.c`.
//!
//! The C big-operand path (b or c > INT_MAX) uses a 64-iteration limb
//! division; below we reproduce it exactly rather than substituting i128,
//! because the overflow sentinel (`INT64_MIN`) boundary must match C for
//! every input, not just representable ones.

use crate::char::{av_sat_add64, av_clip64, ff_abs64u, ff_ctzll, ff_max, ff_min};
use crate::error::AV_NOPTS_VALUE;
use crate::rational::{AVRational, av_mul_q};

/// AVRounding modes (`enum AVRounding` in mathematics.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AvRounding {
    Zero = 0,
    Inf = 1,
    Down = 2,
    Up = 3,
    NearInf = 5,
}

impl AvRounding {
    /// Flag bitmask (not a standalone mode): pass INT64_MIN/MAX through.
    pub const PASS_MINMAX: i32 = 8192;

    #[inline]
    pub const fn from_i32(v: i32) -> Option<AvRounding> {
        match v {
            0 => Some(AvRounding::Zero),
            1 => Some(AvRounding::Inf),
            2 => Some(AvRounding::Down),
            3 => Some(AvRounding::Up),
            5 => Some(AvRounding::NearInf),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// `av_gcd(a, b)` — Stein's binary GCD (mathematics.c). Result sign follows
/// upstream: `u << k` where u is the (abs-reduced) odd part; for inputs of
/// mixed sign the C code returns positive gcd (llabs applied). Matches.
pub fn av_gcd(a_in: i64, b_in: i64) -> i64 {
    if a_in == 0 {
        return b_in;
    }
    if b_in == 0 {
        return a_in;
    }
    let za = ff_ctzll(a_in);
    let zb = ff_ctzll(b_in);
    let k = ff_min(za as i64, zb as i64) as i32;
    // llabs(a >> za): a>>za is arithmetic shift; llabs of INT64_MIN-shifted
    // stays INT64_MIN in C (UB-ish) — saturating_abs keeps 2^63 magnitude
    // unreachable here because |a>>za| < 2^63 unless a == INT64_MIN, za==0.
    let mut u: i64 = (a_in >> za).saturating_abs();
    let mut v: i64 = (b_in >> zb).saturating_abs();
    while u != v {
        if u > v {
            core::mem::swap(&mut u, &mut v);
        }
        v -= u;
        v >>= ff_ctzll(v);
    }
    ((u as u64) << k) as i64
}

/// `av_rescale_rnd(a, b, c, rnd)` — exact port including sentinels.
pub fn av_rescale_rnd(a: i64, b: i64, c: i64, rnd: AvRounding) -> i64 {
    av_rescale_rnd_raw(a, b, c, rnd.as_i32())
}

/// Raw-i32 rounding variant (PASS_MINMAX bit allowed), matching C signature.
pub fn av_rescale_rnd_raw(a: i64, b: i64, c: i64, rnd_in: i32) -> i64 {
    let mode = rnd_in & !AvRounding::PASS_MINMAX;
    if c <= 0 || b < 0 || !((mode as u32) <= 5 && mode != 4) {
        return i64::MIN;
    }

    let mut rnd = rnd_in;
    if rnd & AvRounding::PASS_MINMAX != 0 {
        if a == i64::MIN || a == i64::MAX {
            return a;
        }
        rnd -= AvRounding::PASS_MINMAX;
    }

    if a < 0 {
        // -(uint64)rescale(-max(a, -INT64_MAX), b, c, rnd ^ ((rnd>>1)&1))
        let pos_arg = -ff_max(a, -i64::MAX);
        let flipped = rnd ^ ((rnd >> 1) & 1);
        let r = av_rescale_rnd_raw(pos_arg, b, c, flipped);
        return (r as u64).wrapping_neg() as i64;
    }

    let mut r: i64 = 0;
    if rnd == AvRounding::NearInf.as_i32() {
        r = c / 2;
    } else if rnd & 1 != 0 {
        r = c - 1;
    }

    if b <= i32::MAX as i64 && c <= i32::MAX as i64 {
        if a <= i32::MAX as i64 {
            return (a * b + r) / c;
        } else {
            let ad = a / c;
            let a2 = (a % c * b + r) / c;
            if ad >= i32::MAX as i64 && b != 0 && ad > (i64::MAX - a2) / b {
                return i64::MIN;
            }
            return ad * b + a2;
        }
    }

    // Large-operand limb division (verbatim structure from mathematics.c).
    let mut a0: u64 = (a as u64) & 0xFFFF_FFFF;
    let mut a1: u64 = ((a as u64) >> 32) & 0xFFFF_FFFF;
    let b0: u64 = (b as u64) & 0xFFFF_FFFF;
    let b1: u64 = ((b as u64) >> 32) & 0xFFFF_FFFF;
    let mut t1: u64 = a0.wrapping_mul(b1).wrapping_add(a1.wrapping_mul(b0));
    let t1a: u64 = t1 << 32;

    a0 = a0.wrapping_mul(b0).wrapping_add(t1a);
    a1 = a1.wrapping_mul(b1)
        .wrapping_add(t1 >> 32)
        .wrapping_add(if a0 < t1a { 1 } else { 0 });
    a0 = a0.wrapping_add(r as u64);
    a1 = a1.wrapping_add(if a0 < r as u64 { 1 } else { 0 });

    let c_u = c as u64;
    let mut i = 63i32;
    while i >= 0 {
        a1 = a1.wrapping_add(a1).wrapping_add((a0 >> i) & 1);
        t1 = t1.wrapping_add(t1);
        if c_u <= a1 {
            a1 -= c_u;
            t1 = t1.wrapping_add(1);
        }
        i -= 1;
    }
    if t1 > i64::MAX as u64 {
        return i64::MIN;
    }
    t1 as i64
}

/// `av_rescale(a, b, c)` = rescale_rnd with NEAR_INF.
#[inline]
pub fn av_rescale(a: i64, b: i64, c: i64) -> i64 {
    av_rescale_rnd(a, b, c, AvRounding::NearInf)
}

/// `av_rescale_q_rnd(a, bq, cq, rnd)`.
pub fn av_rescale_q_rnd(a: i64, bq: AVRational, cq: AVRational, rnd: AvRounding) -> i64 {
    let b = bq.num as i64 * cq.den as i64;
    let c = cq.num as i64 * bq.den as i64;
    av_rescale_rnd(a, b, c, rnd)
}

/// `av_rescale_q(a, bq, cq)`.
#[inline]
pub fn av_rescale_q(a: i64, bq: AVRational, cq: AVRational) -> i64 {
    av_rescale_q_rnd(a, bq, cq, AvRounding::NearInf)
}

/// `av_compare_ts(ts_a, tb_a, ts_b, tb_b)`.
pub fn av_compare_ts(ts_a: i64, tb_a: AVRational, ts_b: i64, tb_b: AVRational) -> i32 {
    let a = tb_a.num as i64 * tb_b.den as i64;
    let b = tb_b.num as i64 * tb_a.den as i64;
    if (ff_abs64u(ts_a) | (a as u64) | ff_abs64u(ts_b) | (b as u64)) <= i32::MAX as u64 {
        return (ts_a * a > ts_b * b) as i32 - (ts_a * a < ts_b * b) as i32;
    }
    if av_rescale_rnd(ts_a, a, b, AvRounding::Down) < ts_b {
        return -1;
    }
    if av_rescale_rnd(ts_b, b, a, AvRounding::Down) < ts_a {
        return 1;
    }
    0
}

/// `av_compare_mod(a, b, mod)` — mod must be a power of 2.
pub fn av_compare_mod(a: u64, b: u64, modu: u64) -> i64 {
    let mut c = (a.wrapping_sub(b) & (modu.wrapping_sub(1))) as i64;
    if c > (modu >> 1) as i64 {
        c -= modu as i64;
    }
    c
}

/// `av_rescale_delta(in_tb, in_ts, fs_tb, duration, last, out_tb)` — `last`
/// is the persistent fs_tb-domain state (init to AV_NOPTS_VALUE).
pub fn av_rescale_delta(
    in_tb: AVRational,
    in_ts: i64,
    fs_tb: AVRational,
    duration: i32,
    last: &mut i64,
    out_tb: AVRational,
) -> i64 {
    debug_assert!(in_ts != AV_NOPTS_VALUE);
    debug_assert!(duration >= 0);

    if *last == AV_NOPTS_VALUE
        || duration == 0
        || in_tb.num as i64 * out_tb.den as i64 <= out_tb.num as i64 * in_tb.den as i64
    {
        return simple_round(in_tb, in_ts, fs_tb, duration, last, out_tb);
    }

    let a = av_rescale_q_rnd(2 * in_ts - 1, in_tb, fs_tb, AvRounding::Down) >> 1;
    let b = (av_rescale_q_rnd(2 * in_ts + 1, in_tb, fs_tb, AvRounding::Up) + 1) >> 1;
    if *last < 2 * a - b || *last > 2 * b - a {
        return simple_round(in_tb, in_ts, fs_tb, duration, last, out_tb);
    }

    let this = av_clip64(*last, a, b);
    *last = this + duration as i64;
    av_rescale_q(this, fs_tb, out_tb)
}

fn simple_round(
    in_tb: AVRational,
    in_ts: i64,
    fs_tb: AVRational,
    duration: i32,
    last: &mut i64,
    out_tb: AVRational,
) -> i64 {
    *last = av_rescale_q(in_ts, in_tb, fs_tb) + duration as i64;
    av_rescale_q(in_ts, in_tb, out_tb)
}

/// `av_add_stable(ts_tb, ts, inc_tb, inc)` — literal port.
pub fn av_add_stable(ts_tb: AVRational, ts: i64, inc_tb_in: AVRational, inc_in: i64) -> i64 {
    let mut inc_tb = inc_tb_in;
    let mut inc = inc_in;
    if inc != 1 {
        inc_tb = av_mul_q(inc_tb, AVRational::new(inc as i32, 1));
        let _ = inc;
    }

    let m = inc_tb.num as i64 * ts_tb.den as i64;
    let d = inc_tb.den as i64 * ts_tb.num as i64;

    if m % d == 0 && ts <= i64::MAX - m / d {
        return ts + m / d;
    }
    if m < d {
        return ts;
    }

    let old = av_rescale_q(ts, ts_tb, inc_tb);
    let old_ts = av_rescale_q(old, inc_tb, ts_tb);

    if old == i64::MAX || old == AV_NOPTS_VALUE || old_ts == AV_NOPTS_VALUE {
        return ts;
    }

    av_sat_add64(av_rescale_q(old + 1, inc_tb, ts_tb), ts - old_ts)
}

fn eval_poly(coeff: &[f64], size: usize, x: f64) -> f64 {
    let mut sum = coeff[size - 1];
    let mut i = size as i32 - 2;
    while i >= 0 {
        sum *= x;
        sum += coeff[i as usize];
        i -= 1;
    }
    sum
}

/// `av_bessel_i0(x)` — 0th order modified Bessel function; coefficients
/// verbatim from mathematics.c (Boost-derived minimax rationals).
pub fn av_bessel_i0(x_in: f64) -> f64 {
    const P1: [f64; 15] = [
        -2.2335582639474375249e+15,
        -5.5050369673018427753e+14,
        -3.2940087627407749166e+13,
        -8.4925101247114157499e+11,
        -1.1912746104985237192e+10,
        -1.0313066708737980747e+08,
        -5.9545626019847898221e+05,
        -2.4125195876041896775e+03,
        -7.0935347449210549190e+00,
        -1.5453977791786851041e-02,
        -2.5172644670688975051e-05,
        -3.0517226450451067446e-08,
        -2.6843448573468483278e-11,
        -1.5982226675653184646e-14,
        -5.2487866627945699800e-18,
    ];
    const Q1: [f64; 6] = [
        -2.2335582639474375245e+15,
        7.8858692566751002988e+12,
        -1.2207067397808979846e+10,
        1.0377081058062166144e+07,
        -4.8527560179962773045e+03,
        1.0,
    ];
    const P2: [f64; 7] = [
        -2.2210262233306573296e-04,
        1.3067392038106924055e-02,
        -4.4700805721174453923e-01,
        5.5674518371240761397e+00,
        -2.3517945679239481621e+01,
        3.1611322818701131207e+01,
        -9.6090021968656180000e+00,
    ];
    const Q2: [f64; 8] = [
        -5.5194330231005480228e-04,
        3.2547697594819615062e-02,
        -1.1151759188741312645e+00,
        1.3982595353892851542e+01,
        -6.0228002066743340583e+01,
        8.5539563258012929600e+01,
        -3.1446690275135491500e+01,
        1.0,
    ];
    let mut x = x_in;
    if x == 0.0 {
        return 1.0;
    }
    x = x.abs();
    if x <= 15.0 {
        let y = x * x;
        eval_poly(&P1, 15, y) / eval_poly(&Q1, 6, y)
    } else {
        let y = 1.0 / x - 1.0 / 15.0;
        let r = eval_poly(&P2, 7, y) / eval_poly(&Q2, 8, y);
        let factor = x.exp() / x.sqrt();
        factor * r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rational::AVRational;

    #[test]
    fn gcd_cases() {
        assert_eq!(av_gcd(0, 0), 0);
        assert_eq!(av_gcd(0, 5), 5);
        assert_eq!(av_gcd(5, 0), 5);
        assert_eq!(av_gcd(12, 18), 6);
        assert_eq!(av_gcd(-12, 18), 6);
        assert_eq!(av_gcd(12, -18), 6);
        assert_eq!(av_gcd(17, 5), 1);
        assert_eq!(av_gcd(1 << 62, 1 << 40), 1 << 40);
    }

    #[test]
    fn rescale_basics_and_rounding() {
        // (3,1,2): NEAR_INF=2, UP=2, DOWN=1, ZERO=1, INF=2
        assert_eq!(av_rescale(3, 1, 2), 2);
        assert_eq!(av_rescale_rnd(3, 1, 2, AvRounding::Up), 2);
        assert_eq!(av_rescale_rnd(3, 1, 2, AvRounding::Down), 1);
        assert_eq!(av_rescale_rnd(3, 1, 2, AvRounding::Zero), 1);
        assert_eq!(av_rescale_rnd(3, 1, 2, AvRounding::Inf), 2);
        // negative: (-3,1,2) NEAR_INF = -2, UP=-1, DOWN=-2
        assert_eq!(av_rescale(-3, 1, 2), -2);
        assert_eq!(av_rescale_rnd(-3, 1, 2, AvRounding::Up), -1);
        assert_eq!(av_rescale_rnd(-3, 1, 2, AvRounding::Down), -2);
        // invalid args -> INT64_MIN
        assert_eq!(av_rescale(1, 1, 0), i64::MIN);
        assert_eq!(av_rescale(1, -1, 2), i64::MIN);
        assert_eq!(av_rescale_rnd_raw(1, 1, 2, 4), i64::MIN);
        // PASS_MINMAX passthrough
        assert_eq!(
            av_rescale_rnd_raw(AV_NOPTS_VALUE, 1, 2, AvRounding::Up.as_i32() | AvRounding::PASS_MINMAX),
            AV_NOPTS_VALUE
        );
        assert_eq!(
            av_rescale_rnd_raw(i64::MAX, 1, 2, AvRounding::Up.as_i32() | AvRounding::PASS_MINMAX),
            i64::MAX
        );
        // cross-check random-ish small values against i128 reference rounding
        for a in [-100i64, -7, -1, 0, 1, 5, 99] {
            for b in [0i64, 1, 3, 7] {
                for c in [1i64, 2, 3, 11] {
                    let v = av_rescale(a, b, c);
                    let expect = ref_rescale_near(a, b, c);
                    assert_eq!(v, expect, "a={} b={} c={}", a, b, c);
                }
            }
        }
    }

    fn ref_rescale_near(a: i64, b: i64, c: i64) -> i64 {
        // C computes on |a*b|+(c/2) then negates (magnitude rounding).
        let num = (a as i128).abs() * b as i128;
        let r = (c as i128) / 2;
        let v = (num + r) / c as i128;
        (if a < 0 { -v } else { v }) as i64
    }

    #[test]
    fn rescale_large_operands() {
        // b > INT_MAX exercises the limb path; compare with i128 exact math.
        let cases: &[(i64, i64, i64)] = &[
            (1_000_000_000, 3_000_000_000, 7),
            (i32::MAX as i64 + 5, 2, 3),
            (123_456_789, 4_000_000_000, 999_983),
            (i64::MAX / 2, 2, 1), // result i64::MAX-ish: (MAX/2)*2 = MAX-1 fits
        ];
        for &(a, b, c) in cases {
            let v = av_rescale(a, b, c);
            let exact = (a as i128 * b as i128 + (c as i128) / 2) / c as i128;
            if exact > i64::MAX as i128 {
                assert_eq!(v, i64::MIN, "overflow sentinel a={} b={} c={}", a, b, c);
            } else {
                assert_eq!(v, exact as i64, "a={} b={} c={}", a, b, c);
            }
        }
        // guaranteed overflow -> INT64_MIN
        assert_eq!(av_rescale(i64::MAX, 2, 1), i64::MIN);
        assert_eq!(av_rescale(i64::MAX, i64::MAX, 1), i64::MIN);
    }

    #[test]
    fn rescale_q_and_compare() {
        let tb = AVRational::new(1, 90000);
        let tb2 = AVRational::new(1, 25);
        // 90000 ticks @1/90000 = 1s = 25 ticks @1/25
        assert_eq!(av_rescale_q(90000, tb, tb2), 25);
        assert_eq!(av_rescale_q(25, tb2, tb), 90000);
        assert_eq!(av_compare_ts(25, tb2, 90000, tb), 0);
        assert_eq!(av_compare_ts(24, tb2, 90000, tb), -1);
        assert_eq!(av_compare_ts(26, tb2, 90000, tb), 1);
        // mod compare (upstream doc examples)
        assert!(av_compare_mod(0x11, 0x02, 0x10) < 0);
        assert!(av_compare_mod(0x11, 0x02, 0x20) > 0);
        assert_eq!(av_compare_mod(5, 5, 16), 0);
    }

    #[test]
    fn rescale_delta_and_add_stable() {
        let in_tb = AVRational::new(1, 25);
        let fs_tb = AVRational::new(1, 44100);
        let out_tb = AVRational::new(1, 90000);
        let mut last = AV_NOPTS_VALUE;
        let mut prev = i64::MIN;
        for ts in 0..100i64 {
            let v = av_rescale_delta(in_tb, ts, fs_tb, 1764, &mut last, out_tb);
            assert!(v >= prev, "monotonic at ts={}", ts);
            prev = v;
        }
        // av_add_stable: repeatedly adding 1/25 in 1/90000 base accumulates
        // exactly (90000/25 per step).
        let ts_tb = AVRational::new(1, 90000);
        let inc_tb = AVRational::new(1, 25);
        let mut ts = 0i64;
        for _ in 0..25 {
            ts = av_add_stable(ts_tb, ts, inc_tb, 1);
        }
        assert_eq!(ts, 90000);
    }

    #[test]
    fn bessel_cases() {
        assert_eq!(av_bessel_i0(0.0), 1.0);
        // I0(1) = 1.2660658777520084...
        let v = av_bessel_i0(1.0);
        assert!((v - 1.266_065_877_752_008_4).abs() < 1e-12, "got {}", v);
        // I0 even function
        assert_eq!(av_bessel_i0(-1.0), av_bessel_i0(1.0));
        // large-x branch: series I0(20) = 43558282.55955353
        let w = av_bessel_i0(20.0);
        assert!((w - 43_558_282.559_553_53).abs() / 43_558_282.0 < 1e-9, "got {}", w);
    }
}
