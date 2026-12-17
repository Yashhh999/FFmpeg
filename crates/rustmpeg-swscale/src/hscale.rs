//! Horizontal scaler kernels - literal ports of the scalar C functions in
//! `libswscale/swscale.c` (`hScale8To15_c`, `hScale8To19_c`,
//! `hScale16To15_c`, `hScale16To19_c`) and
//! `libswscale/hscale_fast_bilinear.c` (`ff_hyscale_fast_c`,
//! `ff_hcscale_fast_c`).

use crate::filter::Filter;

/// 15-bit saturated intermediate clamp (`FFMIN(val, (1<<15)-1)`).
#[inline]
pub fn sat15(v: i32) -> i32 {
    v.min((1 << 15) - 1)
}

/// 19-bit saturated intermediate clamp.
#[inline]
pub fn sat19(v: i32) -> i32 {
    v.min((1 << 19) - 1)
}

/// `hScale8To15_c`: 8-bit source, 15-bit output.
pub fn hscale8to15(dst: &mut [i32], src: &[u8], filter: &Filter) {
    let fs = filter.size as usize;
    for i in 0..dst.len() {
        let pos = filter.pos[i] as usize;
        let mut val: i32 = 0;
        for j in 0..fs {
            val += (src[pos + j] as i32) * (filter.coeff[i * fs + j] as i32);
        }
        dst[i] = sat15(val >> 7);
    }
}

/// `hScale8To19_c`: 8-bit source, 19-bit output.
pub fn hscale8to19(dst: &mut [i32], src: &[u8], filter: &Filter) {
    let fs = filter.size as usize;
    for i in 0..dst.len() {
        let pos = filter.pos[i] as usize;
        let mut val: i32 = 0;
        for j in 0..fs {
            val += (src[pos + j] as i32) * (filter.coeff[i * fs + j] as i32);
        }
        dst[i] = sat19(val >> 3);
    }
}

/// `hScale16To15_c`: native-depth source (uint16), 15-bit output.
/// `sh` follows the C rule: `depth-1`, overridden to 13 for any RGB (or
/// PAL8) source with depth < 16.
pub fn hscale16to15(dst: &mut [i32], src: &[u16], filter: &Filter, depth: i32, is_rgb: bool) {
    let fs = filter.size as usize;
    let mut sh = depth - 1;
    if sh < 15 {
        sh = if is_rgb { 13 } else { depth - 1 };
    }
    for i in 0..dst.len() {
        let pos = filter.pos[i] as usize;
        let mut val: i32 = 0;
        for j in 0..fs {
            val += (src[pos + j] as i32) * (filter.coeff[i * fs + j] as i32);
        }
        dst[i] = sat15(val >> sh);
    }
}

/// `hScale16To19_c`: native-depth source, 19-bit output.
pub fn hscale16to19(dst: &mut [i32], src: &[u16], filter: &Filter, depth: i32, is_rgb: bool) {
    let fs = filter.size as usize;
    let mut sh = depth - 1 - 4;
    if is_rgb && depth < 16 {
        sh = 9;
    }
    for i in 0..dst.len() {
        let pos = filter.pos[i] as usize;
        let mut val: i32 = 0;
        for j in 0..fs {
            val += (src[pos + j] as i32) * (filter.coeff[i * fs + j] as i32);
        }
        dst[i] = sat19(val >> sh);
    }
}

/// `ff_hyscale_fast_c`.
pub fn hyscale_fast(dst: &mut [i32], src: &[u8], src_w: i32, x_inc: i32) {
    let dst_width = dst.len();
    let mut xpos: u32 = 0;
    for i in 0..dst_width {
        let xx = (xpos >> 16) as usize;
        let xalpha = ((xpos & 0xFFFF) >> 9) as i32;
        let a = src[xx] as i32;
        let b = src[xx + 1] as i32;
        dst[i] = (a << 7) + (b - a) * xalpha;
        xpos = xpos.wrapping_add(x_inc as u32);
    }
    let mut i = dst_width as i64 - 1;
    while i >= 0 && ((i * x_inc as i64) >> 16) >= src_w as i64 - 1 {
        dst[i as usize] = src[(src_w - 1) as usize] as i32 * 128;
        i -= 1;
    }
}

/// `ff_hcscale_fast_c` - note the upstream `xalpha ^ 127` quirk.
pub fn hcscale_fast(dst1: &mut [i32], dst2: &mut [i32], src1: &[u8], src2: &[u8], src_w: i32, x_inc: i32) {
    let dst_width = dst1.len();
    let mut xpos: u32 = 0;
    for i in 0..dst_width {
        let xx = (xpos >> 16) as usize;
        let xalpha = ((xpos & 0xFFFF) >> 9) as i32;
        dst1[i] = src1[xx] as i32 * (xalpha ^ 127) + src1[xx + 1] as i32 * xalpha;
        dst2[i] = src2[xx] as i32 * (xalpha ^ 127) + src2[xx + 1] as i32 * xalpha;
        xpos = xpos.wrapping_add(x_inc as u32);
    }
    let mut i = dst_width as i64 - 1;
    while i >= 0 && ((i * x_inc as i64) >> 16) >= src_w as i64 - 1 {
        dst1[i as usize] = src1[(src_w - 1) as usize] as i32 * 128;
        dst2[i as usize] = src2[(src_w - 1) as usize] as i32 * 128;
        i -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::Filter;

    fn identity(n: usize) -> Filter {
        Filter {
            pos: (0..n as i32 + 3).collect(),
            coeff: vec![16384; n],
            size: 1,
        }
    }

    #[test]
    fn identity_is_left_shift_7() {
        let src: Vec<u8> = (0..16).map(|i| (i * 17) as u8).collect();
        let f = identity(16);
        let mut out = vec![0i32; 16];
        hscale8to15(&mut out, &src, &f);
        for i in 0..16 {
            assert_eq!(out[i], (src[i] as i32) << 7);
        }
    }

    #[test]
    fn two_tap_midpoint() {
        // taps [8192, 8192] from position 0: (a + b) * 8192 >> 7
        let src = [100u8, 200, 0, 0];
        let f = Filter {
            pos: vec![0, 0, 0],
            coeff: vec![8192, 8192, 8192, 8192],
            size: 2,
        };
        let mut out = vec![0i32; 2];
        hscale8to15(&mut out, &src, &f);
        assert_eq!(out[0], ((100 + 200) * 8192) >> 7);
        assert_eq!(out[1], ((100 + 200) * 8192) >> 7);
    }

    #[test]
    fn saturation_clamps_to_15_bits() {
        // positive overshoot is clamped, negative overshoot is not
        let src = [255u8, 255];
        let f = Filter {
            pos: vec![0, 0],
            coeff: vec![20000, 20000],
            size: 2,
        };
        let mut out = vec![0i32; 1];
        hscale8to15(&mut out, &src, &f);
        assert_eq!(out[0], 32767);
        let src = [0u8, 0];
        let f = Filter {
            pos: vec![0, 0],
            coeff: vec![-1000, -1000],
            size: 2,
        };
        hscale8to15(&mut out, &src, &f);
        assert_eq!(out[0], 0);
    }

    #[test]
    fn fast_bilinear_ramp() {
        // x_inc = 1.0 in 16.16: dst[i] = src[i] << 7 (xalpha = 0)
        let src: Vec<u8> = (0..10).collect();
        let mut out = vec![0i32; 6];
        hyscale_fast(&mut out, &src, 10, 65536);
        for i in 0..6 {
            assert_eq!(out[i], (src[i] as i32) << 7);
        }
        // halfway: x_inc = 0.5 -> alpha 64 between neighbours
        let mut out = vec![0i32; 6];
        hyscale_fast(&mut out, &src, 10, 32768);
        assert_eq!(out[0], 0);
        assert_eq!(out[1], (src[0] as i32) * 64 + (src[1] as i32) * 64);
        assert_eq!(out[2], (src[1] as i32) << 7);
    }

    #[test]
    fn fast_chroma_uses_xor_127() {
        let s1: Vec<u8> = (0..10).map(|x| 10 + x).collect();
        let s2: Vec<u8> = (0..10).map(|x| 100 + x).collect();
        let mut d1 = vec![0i32; 4];
        let mut d2 = vec![0i32; 4];
        hcscale_fast(&mut d1, &mut d2, &s1, &s2, 10, 32768);
        // alpha 0 for even xpos: value * 127 (not 128) - upstream quirk
        assert_eq!(d1[0], (s1[0] as i32) * 127);
        assert_eq!(d2[0], (s2[0] as i32) * 127);
    }

    #[test]
    fn shift_rules_16bit() {
        let f = identity(4);
        let src = [65535u16, 65535, 65535, 65535];
        let mut out = vec![0i32; 4];
        hscale16to15(&mut out, &src, &f, 16, false);
        assert_eq!(out[0], 32767);
        // depth 10: sh = 9
        let src = [1023u16, 1023, 1023, 1023];
        hscale16to15(&mut out, &src, &f, 10, false);
        assert_eq!(out[0], 1023 * 16384 >> 9);
        // 19-bit output, depth 16: sh = 11
        hscale16to19(&mut out, &src, &f, 16, false);
        assert_eq!(out[0], 1023 * 16384 >> 11);
    }
}
