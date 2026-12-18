//! Kaiser-Bessel derived window - literal port of `libavcodec/kbdwin.c`.
//!
//! The double-precision intermediate values are kept exactly as in C: `alpha`
//! is an `f32` promoted to `f64`, and the fixed-point variant rounds with C
//! `lrint()` (round to nearest, ties to even).
//!
//! The Bessel function is ported locally (same code as
//! `libavutil/mathematics.c`) because `rustmpeg-util`'s `av_bessel_i0` evaluates
//! the `q2` polynomial with 6 coefficients instead of the upstream 8, which
//! changes the result for `x > 15`.
//!
//! Limits: for odd `n` the upstream normalization is inconsistent (the second
//! accumulation loop re-adds the middle term), so `sqrt(sum * scale)` can
//! exceed 1 and `lrint(2147483647 * ...)` overflows `long` - unspecified C
//! behavior. The Rust fixed-point variant saturates at `i32::MAX` there; only
//! even `n` is oracle-comparable.

#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::similar_names
)]

use std::f64::consts::PI;

/// `FF_KBD_WINDOW_MAX`: maximum window size.
pub const FF_KBD_WINDOW_MAX: usize = 1024;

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

/// `av_bessel_i0()`: 0th order modified Bessel function of the first kind.
fn av_bessel_i0(x_in: f64) -> f64 {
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
    if x_in == 0.0 {
        return 1.0;
    }
    let x = x_in.abs();
    if x <= 15.0 {
        let y = x * x;
        eval_poly(&P1, P1.len(), y) / eval_poly(&Q1, Q1.len(), y)
    } else {
        let y = 1.0 / x - 1.0 / 15.0;
        let r = eval_poly(&P2, P2.len(), y) / eval_poly(&Q2, Q2.len(), y);
        let factor = x.exp() / x.sqrt();
        factor * r
    }
}

fn kbd_window_sqrt(alpha: f32, n: usize) -> Vec<f64> {
    // C: av_assert0(n <= FF_KBD_WINDOW_MAX); oversized requests are clamped
    // here instead of reading past the fixed temp table.
    let n = n.min(FF_KBD_WINDOW_MAX);

    let mut temp = vec![0f64; n / 2 + 1];
    let mut sum = 0.0f64;
    let mut scale = 0.0f64;
    let alpha2 = {
        let a = f64::from(alpha) * PI / n as f64;
        4.0 * a * a
    };

    for (i, t) in temp.iter_mut().enumerate() {
        let tmp = (i * (n - i)) as f64 * alpha2;
        *t = av_bessel_i0(tmp.sqrt());
        scale += *t * if i != 0 && i < n / 2 { 2.0 } else { 1.0 };
    }
    scale = 1.0 / (scale + 1.0);

    let mut out = vec![0f64; n.max(1)];
    for i in 0..=n / 2 {
        sum += temp[i];
        out[i] = (sum * scale).sqrt();
    }
    for i in n / 2 + 1..n {
        sum += temp[n - i];
        out[i] = (sum * scale).sqrt();
    }
    out
}

/// `ff_kbd_window_init()`: fill `window` with the first half of a
/// Kaiser-Bessel derived window of size `n` (at most [`FF_KBD_WINDOW_MAX`]).
pub fn ff_kbd_window_init(window: &mut [f32], alpha: f32, n: usize) {
    for (i, v) in kbd_window_sqrt(alpha, n).iter().enumerate() {
        if let Some(dst) = window.get_mut(i) {
            *dst = *v as f32;
        }
    }
}

/// `ff_kbd_window_init_fixed()`: Q31 fixed-point variant. `lrint()` on the
/// double value is round-half-to-even.
pub fn ff_kbd_window_init_fixed(window: &mut [i32], alpha: f32, n: usize) {
    for (i, v) in kbd_window_sqrt(alpha, n).iter().enumerate() {
        if let Some(dst) = window.get_mut(i) {
            *dst = (2_147_483_647.0 * *v).round_ties_even() as i32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_window() {
        let mut w = [0f32; 16];
        let mut wi = [0i32; 16];
        ff_kbd_window_init(&mut w, 2.0, 16);
        ff_kbd_window_init_fixed(&mut wi, 2.0, 16);
        // The derived window is monotonically increasing and ends near 1.
        for i in 1..16 {
            assert!(w[i] >= w[i - 1]);
        }
        assert!(w[15] > 0.99 && w[15] <= 1.0);
        // The Q31 window is monotonic and inside the positive int range.
        for i in 1..16 {
            assert!(wi[i] >= wi[i - 1]);
        }
        assert!(wi[15] > 0 && wi[15] <= 2_147_483_647);
    }

    #[test]
    fn oversized_and_empty_never_panic() {
        let mut w = [0f32; 4];
        ff_kbd_window_init(&mut w, 3.0, 4096); // clamped to FF_KBD_WINDOW_MAX
        ff_kbd_window_init(&mut [], 3.0, 1);
        let mut wi = [0i32; 1];
        ff_kbd_window_init_fixed(&mut wi, 3.0, 0); // C still writes index 0
                                                   // n == 0 divides by zero in C too: the float path stores NaN, and
                                                   // lrint(NaN) is unspecified upstream (Rust's cast saturates to 0).
        assert_eq!(wi[0], 0);
    }
}
