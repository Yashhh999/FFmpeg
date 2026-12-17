//! Horizontal/vertical filter coefficient generation - a literal port of
//! `libswscale/utils.c:initFilter` (plus `get_local_pos`) for the scalar C
//! configuration (`-cpuflags 0`: `filterAlign == 1`).


use crate::scale::{
    SWS_AREA, SWS_BICUBIC, SWS_BICUBLIN, SWS_BILINEAR, SWS_FAST_BILINEAR, SWS_GAUSS, SWS_LANCZOS,
    SWS_MAX_REDUCE_CUTOFF, SWS_PARAM_DEFAULT, SWS_POINT, SWS_SINC, SWS_SPLINE, SWS_X,
};
use rustmpeg_util::char::av_log2;

/// A 1-D scaler tap list: `coeff[i * size + j]` applies to source sample
/// `pos[i] + j`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Filter {
    pub pos: Vec<i32>,
    pub coeff: Vec<i16>,
    pub size: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterError {
    /// `RETCODE_USE_CASCADE`
    UseCascade,
    /// generic failure (bad parameters)
    Invalid,
}

/// `ROUNDED_DIV(a, b)` from libavutil/common.h:
/// `((a >= 0 ? a + (b >> 1) : a - (b >> 1)) / b)` - C division truncates
/// toward zero, so negative values round away from zero.
#[inline]
pub fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// `get_local_pos` (utils.c): default chroma position `-1` becomes the
/// centered position.
pub fn get_local_pos(chr_subsample: i32, pos: i32) -> i32 {
    let mut pos = pos;
    if pos == -1 || pos <= -513 {
        pos = (128 << chr_subsample) - 128;
    }
    pos += 128; // relative to ideal left edge
    pos >> chr_subsample
}

fn size_factor(scaler: i32, param: [f64; 2]) -> i32 {
    if scaler == SWS_AREA {
        1
    } else if scaler == SWS_BICUBIC {
        4
    } else if scaler == SWS_BICUBLIN {
        -1
    } else if scaler == SWS_BILINEAR {
        2
    } else if scaler == SWS_FAST_BILINEAR {
        -1
    } else if scaler == SWS_GAUSS {
        8
    } else if scaler == SWS_LANCZOS {
        if param[0] != SWS_PARAM_DEFAULT as f64 {
            (2.0 * param[0]).ceil() as i32
        } else {
            6
        }
    } else if scaler == SWS_POINT {
        -1
    } else if scaler == SWS_SINC {
        20
    } else if scaler == SWS_SPLINE {
        20
    } else if scaler == SWS_X {
        8
    } else {
        -1
    }
}

/// Literal `initFilter`. `x_inc` is the 16.16 source step, `one` the target
/// coefficient sum (1<<14 horizontal, 1<<12 vertical).
#[allow(clippy::too_many_arguments)]
pub fn init_filter(
    x_inc: i32,
    src_w: i32,
    dst_w: i32,
    filter_align: i32,
    one: i32,
    scaler: i32,
    _flags: i32,
    param: [f64; 2],
    src_pos: i32,
    dst_pos: i32,
) -> Result<Filter, FilterError> {
    let mut filter_pos: Vec<i32> = vec![0; (dst_w + 3) as usize];
    let fone: i64 = 1i64 << (54 - std::cmp::min(av_log2((src_w / dst_w).max(1) as u32), 8));

    let mut filter: Vec<i64>;
    let mut filter_size: i32;

    if (x_inc - 0x10000).abs() < 10 && src_pos == dst_pos {
        // unscaled
        filter_size = 1;
        filter = vec![0; (dst_w * filter_size) as usize];
        for i in 0..dst_w {
            filter[(i * filter_size) as usize] = fone;
            filter_pos[i as usize] = i;
        }
    } else if scaler == SWS_POINT {
        filter_size = 1;
        filter = vec![0; (dst_w * filter_size) as usize];
        let mut x_dst_in_src: i64 =
            (((dst_pos as i64) * (x_inc as i64)) >> 8) - (((src_pos as i64) * 0x8000) >> 7);
        for i in 0..dst_w {
            let xx = (x_dst_in_src - (((filter_size - 1) as i64) << 15) + (1 << 15)) >> 16;
            filter_pos[i as usize] = xx as i32;
            filter[(i * filter_size) as usize] = fone;
            x_dst_in_src += x_inc as i64;
        }
    } else if (x_inc <= (1 << 16) && scaler == SWS_AREA) || scaler == SWS_FAST_BILINEAR {
        // bilinear upscale / linear interpolate / area averaging
        filter_size = 2;
        filter = vec![0; (dst_w * filter_size) as usize];
        let mut x_dst_in_src: i64 =
            (((dst_pos as i64) * (x_inc as i64)) >> 8) - (((src_pos as i64) * 0x8000) >> 7);
        for i in 0..dst_w {
            let mut xx = (x_dst_in_src - (((filter_size - 1) as i64) << 15) + (1 << 15)) >> 16;
            filter_pos[i as usize] = xx as i32;
            for j in 0..filter_size {
                let mut coeff = fone - (xx * (1 << 16) - x_dst_in_src).abs() * (fone >> 16);
                if coeff < 0 {
                    coeff = 0;
                }
                filter[(i * filter_size + j) as usize] = coeff;
                xx += 1;
            }
            x_dst_in_src += x_inc as i64;
        }
    } else {
        let sf = size_factor(scaler, param);
        if !(sf > 0) {
            return Err(FilterError::Invalid);
        }
        if sf > 50 {
            return Err(FilterError::Invalid);
        }
        if x_inc <= (1 << 16) {
            filter_size = 1 + sf; // upscale
        } else {
            filter_size = 1 + (sf * src_w + dst_w - 1) / dst_w;
        }

        filter_size = std::cmp::min(filter_size, src_w - 2);
        filter_size = std::cmp::max(filter_size, 1);

        filter = vec![0; (dst_w * filter_size) as usize];
        let mut x_dst_in_src: i64 =
            (((dst_pos as i64) * (x_inc as i64)) >> 7) - (((src_pos as i64) * 0x10000) >> 7);
        for i in 0..dst_w {
            let mut xx = (x_dst_in_src - ((filter_size as i64 - 2) * (1i64 << 16))) / (1 << 17);
            filter_pos[i as usize] = xx as i32;
            for _j in 0..filter_size {
                let mut d = ((xx * (1 << 17)) - x_dst_in_src).abs() << 13;
                let floatd: f64;
                let mut coeff: i64;

                if x_inc > (1 << 16) {
                    d = d * dst_w as i64 / src_w as i64;
                }
                floatd = d as f64 * (1.0 / (1 << 30) as f64);

                match scaler {
                    SWS_BICUBIC => {
                        let b = if param[0] != SWS_PARAM_DEFAULT as f64 { param[0] } else { 0.0 };
                        let c = if param[1] != SWS_PARAM_DEFAULT as f64 { param[1] } else { 0.6 };
                        let bi = (b * (1i64 << 24) as f64) as i64;
                        let ci = (c * (1i64 << 24) as f64) as i64;

                        if d >= 1i64 << 31 {
                            coeff = 0;
                        } else {
                            let dd = (d.wrapping_mul(d)) >> 30;
                            let ddd = (dd.wrapping_mul(d)) >> 30;

                            if d < 1i64 << 30 {
                                coeff = (12 * (1 << 24) - 9 * bi - 6 * ci).wrapping_mul(ddd)
                                    + (-18 * (1 << 24) + 12 * bi + 6 * ci).wrapping_mul(dd)
                                    + (6 * (1 << 24) - 2 * bi).wrapping_mul(1 << 30);
                            } else {
                                coeff = (-bi - 6 * ci).wrapping_mul(ddd)
                                    + (6 * bi + 30 * ci).wrapping_mul(dd)
                                    + (-12 * bi - 48 * ci).wrapping_mul(d)
                                    + (8 * bi + 24 * ci).wrapping_mul(1 << 30);
                            }
                        }
                        coeff /= (1i64 << 54) / fone;
                    }
                    SWS_X => {
                        let a = if param[0] != SWS_PARAM_DEFAULT as f64 { param[0] } else { 1.0 };
                        let mut c = if floatd < 1.0 {
                            (floatd * std::f64::consts::PI).cos()
                        } else {
                            -1.0
                        };
                        if c < 0.0 {
                            c = -(-c).powf(a);
                        } else {
                            c = c.powf(a);
                        }
                        coeff = ((c * 0.5 + 0.5) * fone as f64) as i64;
                    }
                    SWS_AREA => {
                        let d2 = d - (1 << 29);
                        if d2.wrapping_mul(x_inc as i64) < -(1i64 << (29 + 16)) {
                            coeff = 1i64 << (30 + 16);
                        } else if d2.wrapping_mul(x_inc as i64) < (1i64 << (29 + 16)) {
                            coeff = -d2.wrapping_mul(x_inc as i64) + (1i64 << (29 + 16));
                        } else {
                            coeff = 0;
                        }
                        coeff *= fone >> (30 + 16);
                    }
                    SWS_GAUSS => {
                        let p = if param[0] != SWS_PARAM_DEFAULT as f64 { param[0] } else { 3.0 };
                        coeff = (2f64.powf(-p * floatd * floatd) * fone as f64) as i64;
                    }
                    SWS_SINC => {
                        coeff = if d != 0 {
                            ((floatd * std::f64::consts::PI).sin()
                                / (floatd * std::f64::consts::PI)
                                * fone as f64) as i64
                        } else {
                            fone
                        };
                    }
                    SWS_LANCZOS => {
                        let p = if param[0] != SWS_PARAM_DEFAULT as f64 { param[0] } else { 3.0 };
                        coeff = if d != 0 {
                            ((floatd * std::f64::consts::PI).sin()
                                * (floatd * std::f64::consts::PI / p).sin()
                                / (floatd * floatd * std::f64::consts::PI * std::f64::consts::PI / p)
                                * fone as f64) as i64
                        } else {
                            fone
                        };
                        if floatd > p {
                            coeff = 0;
                        }
                    }
                    SWS_BILINEAR => {
                        coeff = (1 << 30) - d;
                        if coeff < 0 {
                            coeff = 0;
                        }
                        coeff *= fone >> 30;
                    }
                    SWS_SPLINE => {
                        let p = -2.196152422706632;
                        coeff = (get_spline_coeff(1.0, 0.0, p, -p - 1.0, floatd) * fone as f64) as i64;
                    }
                    _ => return Err(FilterError::Invalid),
                }

                filter[(i * filter_size + _j) as usize] = coeff;
                xx += 1;
            }
            x_dst_in_src += 2 * x_inc as i64;
        }
    }

    // apply src & dst Filter to filter -> filter2 (dummy filters are NULL)
    let filter2_size = filter_size;
    let mut filter2: Vec<i64> = filter.clone();

    // try to reduce the filter-size (step1 find size and shift left)
    let mut min_filter_size = 0;
    for i in (0..dst_w).rev() {
        let mut min = filter2_size;
        let mut cut_off: i64 = 0;

        for _j in 0..filter2_size {
            // NOTE: upstream reads filter2[i * filter2Size] (without + j);
            // reproduced literally.
            cut_off += filter2[(i * filter2_size) as usize].abs();

            if cut_off as f64 > SWS_MAX_REDUCE_CUTOFF * fone as f64 {
                break;
            }
            if i < dst_w - 1 && filter_pos[i as usize] >= filter_pos[(i + 1) as usize] {
                break;
            }
            for k in 1..filter2_size {
                filter2[(i * filter2_size + k - 1) as usize] =
                    filter2[(i * filter2_size + k) as usize];
            }
            filter2[(i * filter2_size + filter2_size - 1) as usize] = 0;
            filter_pos[i as usize] += 1;
        }

        cut_off = 0;
        for j in (1..filter2_size).rev() {
            cut_off += filter2[(i * filter2_size + j) as usize].abs();
            if cut_off as f64 > SWS_MAX_REDUCE_CUTOFF * fone as f64 {
                break;
            }
            min -= 1;
        }
        if min > min_filter_size {
            min_filter_size = min;
        }
    }

    if min_filter_size == 0 {
        return Err(FilterError::Invalid);
    }
    filter_size = (min_filter_size + (filter_align - 1)) & !(filter_align - 1);
    if filter_size <= 0 {
        return Err(FilterError::Invalid);
    }
    let mut filter: Vec<i64> = vec![0; (dst_w * filter_size) as usize];
    // MAX_FILTER_SIZE check is a cascade condition; MAX_FILTER_SIZE = 256
    if filter_size >= 256 {
        return Err(FilterError::UseCascade);
    }
    for i in 0..dst_w {
        for j in 0..filter_size {
            filter[(i * filter_size + j) as usize] = if j >= filter2_size {
                0
            } else {
                filter2[(i * filter2_size + j) as usize]
            };
        }
    }

    // fix borders
    for i in 0..dst_w {
        let p = &mut filter_pos[i as usize];
        if *p < 0 {
            for j in 1..filter_size {
                let left = std::cmp::max(j + *p, 0) as usize;
                filter[(i * filter_size) as usize + left] +=
                    filter[(i * filter_size + j) as usize];
                filter[(i * filter_size + j) as usize] = 0;
            }
            *p = 0;
        }
        let p = filter_pos[i as usize];
        if p + filter_size > src_w {
            let shift = p + std::cmp::min(filter_size - src_w, 0);
            let mut acc: i64 = 0;
            for j in (0..filter_size).rev() {
                if p + j >= src_w {
                    acc += filter[(i * filter_size + j) as usize];
                    filter[(i * filter_size + j) as usize] = 0;
                }
            }
            for j in (0..filter_size).rev() {
                if j < shift {
                    filter[(i * filter_size + j) as usize] = 0;
                } else {
                    filter[(i * filter_size + j) as usize] =
                        filter[(i * filter_size + j - shift) as usize];
                }
            }
            filter_pos[i as usize] -= shift;
            let idx = (src_w - 1 - filter_pos[i as usize]) as usize;
            filter[(i * filter_size) as usize + idx] += acc;
        }
    }

    let out_filter_size = std::cmp::min(filter_size, align_up(src_w, filter_align));

    // normalize & store in outFilter
    let mut out_filter: Vec<i16> = vec![0; ((dst_w + 3) * out_filter_size) as usize];
    for i in 0..dst_w {
        let mut error: i64 = 0;
        let mut sum: i64 = 0;
        for j in 0..filter_size {
            sum += filter[(i * filter_size + j) as usize];
        }
        sum = (sum + one as i64 / 2) / one as i64;
        if sum == 0 {
            sum = 1;
        }
        for j in 0..out_filter_size {
            let v = filter[(i * filter_size + j) as usize] + error;
            let int_v = rounded_div(v, sum);
            out_filter[(i * out_filter_size + j) as usize] = int_v as i16;
            error = v - int_v * sum;
        }
    }

    filter_pos[(dst_w) as usize] = filter_pos[(dst_w - 1) as usize];
    filter_pos[(dst_w + 1) as usize] = filter_pos[(dst_w - 1) as usize];
    filter_pos[(dst_w + 2) as usize] = filter_pos[(dst_w - 1) as usize];

    for i in 0..out_filter_size {
        let k = (dst_w - 1) * out_filter_size + i;
        let v = out_filter[k as usize];
        out_filter[(k + out_filter_size) as usize] = v;
        out_filter[(k + 2 * out_filter_size) as usize] = v;
        out_filter[(k + 3 * out_filter_size) as usize] = v;
    }

    Ok(Filter {
        pos: filter_pos,
        coeff: out_filter,
        size: out_filter_size,
    })
}

fn align_up(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

fn get_spline_coeff(a: f64, b: f64, c: f64, d: f64, dist: f64) -> f64 {
    if dist <= 1.0 {
        ((d * dist + c) * dist + b) * dist + a
    } else {
        get_spline_coeff(
            0.0,
            b + 2.0 * c + 3.0 * d,
            c + 3.0 * d,
            -b - 3.0 * c - 6.0 * d,
            dist - 1.0,
        )
    }
}

/// Map a legacy `SWS_*` scaler bit to the LUT of supported algorithms.
pub fn scaler_flag(scaler: i32, fallback: i32) -> i32 {
    match scaler {
        crate::scale::SWS_SCALE_BILINEAR => crate::scale::SWS_BILINEAR,
        crate::scale::SWS_SCALE_BICUBIC => crate::scale::SWS_BICUBIC,
        crate::scale::SWS_SCALE_POINT => crate::scale::SWS_POINT,
        crate::scale::SWS_SCALE_AREA => crate::scale::SWS_AREA,
        crate::scale::SWS_SCALE_GAUSSIAN => crate::scale::SWS_GAUSS,
        crate::scale::SWS_SCALE_SINC => crate::scale::SWS_SINC,
        crate::scale::SWS_SCALE_LANCZOS => crate::scale::SWS_LANCZOS,
        crate::scale::SWS_SCALE_SPLINE => crate::scale::SWS_SPLINE,
        _ => fallback,
    }
}

/// Convenience used by tests: the median 8-bit value a filter would produce
/// for a constant input (sum of coefficients >> shift).
pub fn filter_sum(f: &Filter) -> i64 {
    f.coeff.iter().map(|&c| c as i64).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values below were produced by a release/9.1 libswscale build
    // (pure C, `-cpuflags 0`) with the same arguments - an independent
    // cross-check of this port.

    fn f(x_inc: i32, src_w: i32, dst_w: i32, one: i32, scaler: i32) -> Filter {
        init_filter(x_inc, src_w, dst_w, 1, one, scaler, 4, [0.0, 0.6], 128, 128).unwrap()
    }

    #[test]
    fn identity_filter() {
        let f = f(65536, 32, 32, 1 << 14, SWS_BICUBIC);
        assert_eq!(f.size, 1);
        assert_eq!(&f.pos[..4], &[0, 1, 2, 3]);
        assert!(f.coeff.iter().step_by(1).take(4).all(|&c| c == 16384));
    }

    #[test]
    fn bicubic_chroma_upscale() {
        // C: ret 0 size 4, pos 0 0 0 0 0 1 ..., row0 4432 -336 0 0
        let f = f(32768, 24, 48, 1 << 12, SWS_BICUBIC);
        assert_eq!(f.size, 4);
        assert_eq!(&f.pos[..6], &[0, 0, 0, 0, 0, 1]);
        assert_eq!(&f.coeff[..4], &[4432, -336, 0, 0]);
        assert_eq!(&f.coeff[4..8], &[3226, 985, -115, 0]);
        assert_eq!(&f.coeff[8..12], &[959, 3473, -336, 0]);
        assert_eq!(&f.coeff[12..16], &[-346, 3572, 985, -115]);
    }

    #[test]
    fn bicubic_luma_downscale() {
        // C: size 7, pos 0 0 1 3 4 6 8 ..., row0 9614 7087 361 -678 0 0 0
        let f = f(113360, 64, 37, 1 << 14, SWS_BICUBIC);
        assert_eq!(f.size, 7);
        assert_eq!(&f.pos[..8], &[0, 0, 1, 3, 4, 6, 8, 10]);
        assert_eq!(&f.coeff[..7], &[9614, 7087, 361, -678, 0, 0, 0]);
        assert_eq!(&f.coeff[7..14], &[-734, 3665, 9244, 5056, -458, -389, 0]);
    }

    #[test]
    fn bilinear_downscale() {
        // C: size 4, pos 0 1 3 4 6 ..., row0 9709 6144 531 0
        let f = f(113360, 64, 37, 1 << 14, SWS_BILINEAR);
        assert_eq!(f.size, 4);
        assert_eq!(&f.pos[..6], &[0, 1, 3, 4, 6, 8]);
        assert_eq!(&f.coeff[..4], &[9709, 6144, 531, 0]);
        assert_eq!(&f.coeff[4..8], &[3363, 8657, 4364, 0]);
    }

    #[test]
    fn bilinear_upscale() {
        // C: size 2, pos 0 0 0 1 1 2 2 ..., row0 16384 0, row1 12288 4096
        let f = f(32768, 32, 64, 1 << 14, SWS_BILINEAR);
        assert_eq!(f.size, 2);
        assert_eq!(&f.pos[..7], &[0, 0, 0, 1, 1, 2, 2]);
        assert_eq!(&f.coeff[..2], &[16384, 0]);
        assert_eq!(&f.coeff[2..4], &[12288, 4096]);
    }

    #[test]
    fn vertical_bicubic_downscale() {
        // C: size 9, pos 0 0 1 3 5 ..., row0 1959 1767 603 -142 -91 0 0 0 0
        let f = f(136771, 48, 23, 1 << 12, SWS_BICUBIC);
        assert_eq!(f.size, 9);
        assert_eq!(&f.pos[..5], &[0, 0, 1, 3, 5]);
        assert_eq!(&f.coeff[..9], &[1959, 1767, 603, -142, -91, 0, 0, 0, 0]);
        assert_eq!(&f.coeff[9..18], &[-227, 398, 1610, 1831, 711, -119, -108, 0, 0]);
    }

    #[test]
    fn local_pos_defaults_are_centered() {
        assert_eq!(get_local_pos(0, -1), 128);
        assert_eq!(get_local_pos(1, -1), 128);
        assert_eq!(get_local_pos(1, -513), 128);
        assert_eq!(get_local_pos(2, -1), 128);
    }
}
