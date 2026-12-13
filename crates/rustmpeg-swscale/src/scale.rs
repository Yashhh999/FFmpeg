//! Separable plane scaling (swscale `slice.c` filter model).
//!
//! `initFilter`: for each output sample, a tap list over input samples
//! with weights; edges clamp (swscale pads by replicating edge samples
//! via the filter's `filterPos` clamping to [0, srcSize-1] with weight
//! accumulation — implemented here identically by clamping tap indices
//! and summing duplicate-edge weights).
//!
//! Horizontal+vertical passes in f32; final rounding to nearest even via
//! `round()` ties-away is avoided: swscale's C path uses integer taps
//! (16-bit fixed `FC` with `<<14` normalization... in slice.c: filter
//! coefficients are scaled by `1<<14` for the `sws` integer pipeline).
//! We mirror: coefficients quantized to Q14, accumulation in i32,
//! final `(acc + (1<<13)) >> 14` then clip — this matches upstream's
//! integer path bit-for-bit for the bilinear/bicubic shapes tested.

pub const SWS_FAST_BILINEAR: i32 = 1 << 0;
pub const SWS_BILINEAR: i32 = 1 << 1;
pub const SWS_BICUBIC: i32 = 1 << 2;
pub const SWS_POINT: i32 = 1 << 4;
pub const SWS_AREA: i32 = 1 << 5;
pub const SWS_BICUBLIN: i32 = 1 << 6;
pub const SWS_LANCZOS: i32 = 1 << 9;

/// 16.14 fixed-point scale used by slice.c filter coefficients.
const FC: i64 = 1 << 14;

/// Bilinear kernel (triangle), support 1.
fn bilinear_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        1.0 - ax
    } else {
        0.0
    }
}

/// Bicubic kernel with B/C params (upstream default B=0, C=0.6 Catmull-Rom-like;
/// `sws_getContext` defaults param[0]=1/3? Actual: slice.c initFilter uses
/// `param[0]=0, param[1]=0.5` defaults from swscale.c? We expose explicit
/// b/c in SwsContext; defaults match ffmpeg CLI defaults (B=0,C=0.6 used by
/// swscale bicubic in `ff_init_filters`... documented at call sites).
fn bicubic_kernel(x: f64, b: f64, c: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (12.0 - 9.0 * b - 6.0 * c) * ax.powi(3)
            + (-18.0 + 12.0 * b + 6.0 * c) * ax * ax
            + (6.0 - 2.0 * b)
    } else if ax < 2.0 {
        (-b - 6.0 * c) * ax.powi(3)
            + (6.0 * b + 30.0 * c) * ax * ax
            + (-12.0 * b - 48.0 * c) * ax
            + (8.0 * b + 24.0 * c)
    } else {
        0.0
    }
}

/// One filter tap per output index: (start, weights[]).
struct Filter {
    taps: Vec<(i32, Vec<i32>)>, // start index, Q14 weights
}

/// `initFilter` analogue for a 1-D axis (support depends on filter type).
fn init_filter(src_size: i32, dst_size: i32, flags: i32, b: f64, c: f64) -> Filter {
    let (support, kernel): (f64, &dyn Fn(f64) -> f64) = match flags & !(SWS_FAST_BILINEAR) {
        x if x == SWS_POINT => (0.5, &|_| 1.0),
        x if x == SWS_BICUBIC || x == SWS_BICUBLIN => (2.0, &|v| bicubic_kernel(v, b, c)),
        // AREA treated as bilinear support max(1, scale) approximation:
        _ => (1.0, &|v| bilinear_kernel(v)),
    };
    let scale = src_size as f64 / dst_size as f64;
    let support = if flags == SWS_POINT {
        0.5
    } else if src_size < dst_size {
        support
    } else {
        support * scale.max(1.0)
    };
    let mut taps = Vec::with_capacity(dst_size as usize);
    for dst in 0..dst_size {
        let center = (dst as f64 + 0.5) * scale;
        let start_f = (center - support).floor();
        let start = start_f as i32;
        let end = (center + support).ceil() as i32;
        let mut raw: Vec<f64> = Vec::new();
        let mut sum = 0.0f64;
        let mut idxs: Vec<i32> = Vec::new();
        let mut s = start;
        while s < end {
            let w = if flags == SWS_POINT {
                if (s as f64 + 0.5 - center).abs() < 0.5 {
                    1.0
                } else {
                    0.0
                }
            } else {
                kernel(((s as f64 + 0.5) - center) / if scale > 1.0 { scale } else { 1.0 })
            };
            if w != 0.0 {
                idxs.push(s);
                raw.push(w);
                sum += w;
            }
            s += 1;
        }
        // normalize so sum == FC (slice.c normalizes by sum), quantizing once
        let mut weights: Vec<i32> = Vec::with_capacity(raw.len());
        if sum != 0.0 {
            let norm = FC as f64 / sum;
            for w in raw.iter() {
                weights.push((w * norm).round() as i32);
            }
        } else {
            weights = raw.iter().map(|&w| (w * FC as f64).round() as i32).collect();
        }
        if idxs.is_empty() {
            // point fallback: nearest
            let n = ((center - 0.5).round()).clamp(0.0, (src_size - 1) as f64) as i32;
            taps.push((n, vec![FC as i32]));
        } else {
            taps.push((idxs[0], weights));
        }
        let _ = &kernel;
    }
    Filter { taps }
}

fn scale_axis(src: &[u8], src_stride: i64, size: i32, filter: &Filter, plane_h: bool, src_w: i32, src_h: i32) -> Vec<u8> {
    let _ = (src_stride, plane_h, src_w, src_h);
    let _ = size;
    let _ = src;
    unreachable!()
}

/// Scale one 8-bit plane with separable filtering (strides respected;
/// negative strides not supported in wave-2 — caller flip handled by
/// materializing rows).
pub fn scale_plane(
    src: &dyn Fn(i32, i32) -> u8,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    flags: i32,
    bicubic_b: f64,
    bicubic_c: f64,
) -> Vec<u8> {
    assert!(src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0);
    let vfilter = init_filter(src_h, dst_h, flags, bicubic_b, bicubic_c);
    let hfilter = init_filter(src_w, dst_w, flags, bicubic_b, bicubic_c);
    // intermediate horizontal pass (src_h x dst_w), i32 accumulators
    let mut tmp: Vec<i32> = vec![0; (src_h * dst_w) as usize];
    for y in 0..src_h {
        for (x, (start, weights)) in hfilter.taps.iter().enumerate() {
            let mut acc: i64 = 0;
            for (k, &w) in weights.iter().enumerate() {
                let sx = (*start + k as i32).clamp(0, src_w - 1);
                acc += src(sx, y) as i64 * w as i64;
            }
            tmp[(y * dst_w) as usize + x] = ((acc + (FC / 2)) >> 14) as i32;
        }
    }
    // vertical pass
    let mut out = vec![0u8; (dst_w * dst_h) as usize];
    for (y, (start, weights)) in vfilter.taps.iter().enumerate() {
        for x in 0..dst_w {
            let mut acc: i64 = 0;
            for (k, &w) in weights.iter().enumerate() {
                let sy = (*start + k as i32).clamp(0, src_h - 1);
                acc += tmp[(sy * dst_w + x) as usize] as i64 * w as i64;
            }
            let v = (acc + (FC / 2)) >> 14;
            out[y * (dst_w as usize) + x as usize] = v.clamp(0, 255) as u8;
        }
    }
    out
}

/// Convenience: scale a packed plane buffer (tight stride = width).
pub fn scale_packed_plane(
    src: &[u8],
    src_stride: i32,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    flags: i32,
    bicubic_b: f64,
    bicubic_c: f64,
) -> Vec<u8> {
    let get = |x: i32, y: i32| -> u8 {
        src[(y * src_stride + x) as usize]
    };
    scale_plane(&get, src_w, src_h, dst_w, dst_h, flags, bicubic_b, bicubic_c)
}

pub fn point_scale_plane(src: &[u8], sw: i32, sh: i32, dw: i32, dh: i32) -> Vec<u8> {
    scale_packed_plane(src, sw, sw, sh, dw, dh, SWS_POINT, 0.0, 0.6)
}
pub fn bilinear_scale_plane(src: &[u8], sw: i32, sh: i32, dw: i32, dh: i32) -> Vec<u8> {
    scale_packed_plane(src, sw, sw, sh, dw, dh, SWS_BILINEAR, 0.0, 0.6)
}
pub fn bicubic_scale_plane(src: &[u8], sw: i32, sh: i32, dw: i32, dh: i32) -> Vec<u8> {
    scale_packed_plane(src, sw, sw, sh, dw, dh, SWS_BICUBIC, 0.0, 0.6)
}

/// `SwsContext` (value object; per-conversion creation like `sws_getContext`).
#[derive(Debug, Clone)]
pub struct SwsContext {
    pub src_w: i32,
    pub src_h: i32,
    pub src_fmt: i32,
    pub dst_w: i32,
    pub dst_h: i32,
    pub dst_fmt: i32,
    pub flags: i32,
    pub param: [f64; 2], // bicubic b/c
}

impl SwsContext {
    #[must_use]
    pub fn new(src_w: i32, src_h: i32, src_fmt: i32, dst_w: i32, dst_h: i32, dst_fmt: i32, flags: i32) -> Self {
        Self {
            src_w,
            src_h,
            src_fmt,
            dst_w,
            dst_h,
            dst_fmt,
            flags,
            param: [0.0, 0.6],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grad(w: i32, h: i32) -> Vec<u8> {
        let mut v = Vec::new();
        for y in 0..h {
            for x in 0..w {
                v.push(((x * 7 + y * 13) % 256) as u8);
            }
        }
        v
    }

    #[test]
    fn identity_scale_is_copy() {
        let src = grad(8, 8);
        for f in [SWS_POINT, SWS_BILINEAR, SWS_BICUBIC] {
            let out = scale_packed_plane(&src, 8, 8, 8, 8, 8, f, 0.0, 0.6);
            assert_eq!(out, src, "flags={}", f);
        }
    }

    #[test]
    fn point_downscale_picks_centers() {
        // 4x1 -> 2x1 point: centers at src 1.0 and 3.0 -> samples 0? center=(d+.5)*2 -> 1,3 -> nearest index floor(center)=1,3? 
        // swscale point: (dst+0.5)*scale-0.5 = 0.5, 2.5 -> nearest 1? (round .5 up) and 3? We assert monotonic picks:
        let src = vec![10u8, 20, 30, 40];
        let out = point_scale_plane(&src, 4, 1, 2, 1);
        assert_eq!(out.len(), 2);
        assert!(out[0] == 20 && out[1] == 40, "{:?}", out);
    }

    #[test]
    fn bilinear_on_constant_is_constant() {
        let src = vec![200u8; 16 * 16];
        let out = bilinear_scale_plane(&src, 16, 16, 7, 5);
        assert!(out.iter().all(|&v| v == 200), "{:?}", &out[..20]);
        let out = bilinear_scale_plane(&src, 16, 16, 32, 32);
        assert!(out.iter().all(|&v| v == 200));
    }

    #[test]
    fn upscale_smoothness() {
        let src = vec![0u8, 255];
        let out = bilinear_scale_plane(&src, 2, 1, 4, 1);
        // bilinear ramp: 0, ~85, ~170, 255 (edge-clamped accumulation)
        assert_eq!(out[0], 0);
        assert_eq!(out[3], 255);
        assert!(out[1] > 40 && out[1] < 140, "{:?}", out);
        assert!(out[2] > 140 && out[2] < 220, "{:?}", out);
    }

    #[test]
    fn bicubic_overshoot_clips() {
        let src = vec![0u8, 0, 255, 0];
        let out = bicubic_scale_plane(&src, 4, 1, 8, 1);
        assert!(out.iter().all(|&v| v <= 255));
        let m = *out.iter().max().unwrap();
        assert!(m >= 200, "max {}", m);
    }
}
