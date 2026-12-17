//! Unscaled converters from `libswscale/swscale_unscaled.c` and
//! `libswscale/rgb2rgb.c` (+ `rgb2rgb_template.c`).
//!
//! Ported subset: planar/packed same-format copies, planar YUV <-> gray
//! copies, and the `bgr24ToYv12Wrapper` (`ff_rgb24toyv12_c`) path including
//! the `input_rgb2yuv_table` construction from `utils.c`.

use crate::fmt;
use crate::fmt::desc;



// Indexes into `input_rgb2yuv_table` (swscale_internal.h).
pub const RY_IDX: usize = 0;
pub const GY_IDX: usize = 1;
pub const BY_IDX: usize = 2;
pub const RU_IDX: usize = 3;
pub const GU_IDX: usize = 4;
pub const BU_IDX: usize = 5;
pub const RV_IDX: usize = 6;
pub const GV_IDX: usize = 7;
pub const BV_IDX: usize = 8;
pub const RGB2YUV_SHIFT: i32 = 15;

/// `input_rgb2yuv_table` (the scalar entries; the SIMD-shuffled mirror is a
/// pure re-layout of the same numbers).
pub type Rgb2YuvTable = [i32; 9];

/// `ROUNDED_DIV(a, b)` (libavutil/common.h): negative values round away
/// from zero because C division truncates toward zero.
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// Literal port of `fill_rgb2yuv_table` (utils.c) for the default
/// coefficients. `dst_range` follows the C function, which forces the
/// limited-range maths (`dstRange = 0`) in this path.
pub fn fill_rgb2yuv_table(table: [i32; 4]) -> Rgb2YuvTable {
    let mut out = [0i32; 9];
    let one: i64 = 65536;
    let mut vr = table[0] as i64;
    let mut ub = table[1] as i64;
    let mut ug = -(table[2] as i64);
    let mut vg = -(table[3] as i64);
    let mut cy = one;
    // dstRange == 0 branch
    cy = cy * 255 / 219;
    let _ = &mut vr;
    let _ = &mut ub;
    let _ = &mut ug;
    let _ = &mut vg;

    let w = rounded_div(one * one * ug, ub);
    let v = rounded_div(one * one * vg, vr);
    let z = one * one - w - v;

    let cy_ = rounded_div(cy * z, one);
    let cu = rounded_div(ub * z, one);
    let cv = rounded_div(vr * z, one);

    out[RY_IDX] = -rounded_div((1 << RGB2YUV_SHIFT) * v, cy_) as i32;
    out[GY_IDX] = rounded_div((1 << RGB2YUV_SHIFT) * one * one, cy_) as i32;
    out[BY_IDX] = -rounded_div((1 << RGB2YUV_SHIFT) * w, cy_) as i32;

    out[RU_IDX] = rounded_div((1 << RGB2YUV_SHIFT) * v, cu) as i32;
    out[GU_IDX] = -rounded_div((1 << RGB2YUV_SHIFT) * one * one, cu) as i32;
    out[BU_IDX] = rounded_div((1 << RGB2YUV_SHIFT) * (z + w), cu) as i32;

    out[RV_IDX] = rounded_div((1 << RGB2YUV_SHIFT) * (v + z), cv) as i32;
    out[GV_IDX] = -rounded_div((1 << RGB2YUV_SHIFT) * one * one, cv) as i32;
    out[BV_IDX] = rounded_div((1 << RGB2YUV_SHIFT) * w, cv) as i32;

    // utils.c: hardcoded override when the coefficient set is the default.
    if table == crate::fmt::YUV2RGB_COEFFS[crate::fmt::SWS_CS_DEFAULT as usize] {
        let one = (1 << RGB2YUV_SHIFT) as f64;
        out[BY_IDX] = (0.114 * 219.0 / 255.0 * one + 0.5) as i32;
        out[BV_IDX] = -((0.081 * 224.0 / 255.0 * one + 0.5) as i32);
        out[BU_IDX] = (0.500 * 224.0 / 255.0 * one + 0.5) as i32;
        out[GY_IDX] = (0.587 * 219.0 / 255.0 * one + 0.5) as i32;
        out[GV_IDX] = -((0.419 * 224.0 / 255.0 * one + 0.5) as i32);
        out[GU_IDX] = -((0.331 * 224.0 / 255.0 * one + 0.5) as i32);
        out[RY_IDX] = (0.299 * 219.0 / 255.0 * one + 0.5) as i32;
        out[RV_IDX] = (0.500 * 224.0 / 255.0 * one + 0.5) as i32;
        out[RU_IDX] = -((0.169 * 224.0 / 255.0 * one + 0.5) as i32);
    }
    out
}

/// `ff_rgb24toyv12_c`: bgr24 (the C function's byte order is B,G,R as read by
/// the unscaled wrapper) to yuv420p.
#[allow(clippy::too_many_arguments)]
pub fn rgb24_to_yv12(
    src: &[u8],
    src_stride: usize,
    ydst: &mut [u8],
    lum_stride: usize,
    udst: &mut [u8],
    vdst: &mut [u8],
    chrom_stride: usize,
    width: i32,
    height: i32,
    rgb2yuv: &Rgb2YuvTable,
) {
    let ry = rgb2yuv[RY_IDX];
    let gy = rgb2yuv[GY_IDX];
    let by = rgb2yuv[BY_IDX];
    let ru = rgb2yuv[RU_IDX];
    let gu = rgb2yuv[GU_IDX];
    let bu = rgb2yuv[BU_IDX];
    let rv = rgb2yuv[RV_IDX];
    let gv = rgb2yuv[GV_IDX];
    let bv = rgb2yuv[BV_IDX];

    let chrom_width = (width >> 1) as usize;
    let mut y = 0;
    while y < height {
        let last = y + 1 == height;
        let src1 = &src[(y as usize) * src_stride..];
        let src2 = &src[if last { y as usize } else { y as usize + 1 } * src_stride..];
        let row2 = if last { y as usize } else { y as usize + 1 };
        let cidx = (y as usize / 2) * chrom_stride;
        for i in 0..chrom_width {
            let b11 = src1[6 * i] as i32;
            let g11 = src1[6 * i + 1] as i32;
            let r11 = src1[6 * i + 2] as i32;
            let b12 = src1[6 * i + 3] as i32;
            let g12 = src1[6 * i + 4] as i32;
            let r12 = src1[6 * i + 5] as i32;
            let b21 = src2[6 * i] as i32;
            let g21 = src2[6 * i + 1] as i32;
            let r21 = src2[6 * i + 2] as i32;
            let b22 = src2[6 * i + 3] as i32;
            let g22 = src2[6 * i + 4] as i32;
            let r22 = src2[6 * i + 5] as i32;

            let y11 = ((ry * r11 + gy * g11 + by * b11) >> RGB2YUV_SHIFT) + 16;
            let y12 = ((ry * r12 + gy * g12 + by * b12) >> RGB2YUV_SHIFT) + 16;
            let y21 = ((ry * r21 + gy * g21 + by * b21) >> RGB2YUV_SHIFT) + 16;
            let y22 = ((ry * r22 + gy * g22 + by * b22) >> RGB2YUV_SHIFT) + 16;

            let bx = (b11 + b12 + b21 + b22) >> 2;
            let gx = (g11 + g12 + g21 + g22) >> 2;
            let rx = (r11 + r12 + r21 + r22) >> 2;

            let u = ((ru * rx + gu * gx + bu * bx) >> RGB2YUV_SHIFT) + 128;
            let v = ((rv * rx + gv * gx + bv * bx) >> RGB2YUV_SHIFT) + 128;

            let row1 = (y as usize) * lum_stride;
            ydst[row1 + 2 * i] = y11 as u8;
            ydst[row1 + 2 * i + 1] = y12 as u8;
            ydst[row2 * lum_stride + 2 * i] = y21 as u8;
            ydst[row2 * lum_stride + 2 * i + 1] = y22 as u8;
            udst[cidx + i] = u as u8;
            vdst[cidx + i] = v as u8;
        }
        y += 2;
    }
}

/// Fill a plane with a constant byte (`fillPlane`).
fn fill_plane(plane: &mut [u8], stride: usize, width: i32, height: i32, y: i32, val: u8) {
    let mut ptr = (y as usize) * stride;
    for _ in 0..height {
        plane[ptr..ptr + width as usize].fill(val);
        ptr += stride;
    }
}

fn fill_plane16(plane: &mut [u8], stride: usize, width: i32, height: i32, y: i32, val: u16, be: bool) {
    let mut ptr = (y as usize) * stride;
    for _ in 0..height {
        for x in 0..width as usize {
            let v = if be { val.to_be_bytes() } else { val.to_le_bytes() };
            plane[ptr + 2 * x..ptr + 2 * x + 2].copy_from_slice(&v);
        }
        ptr += stride;
    }
}

/// One source plane view (data + stride) as received by the unscaled
/// converters.
pub struct SrcPlane<'a> {
    pub data: &'a [u8],
    pub stride: i64,
}

/// `planarCopyWrapper` for equal-depth 8-bit and 16-bit conversions. Planes
/// missing from the source are filled with neutral chroma (128 / mid-value).
#[allow(clippy::too_many_arguments)]
pub fn planar_copy(
    src_fmt: i32,
    dst_fmt: i32,
    src_w: i32,
    src_planes: [Option<SrcPlane<'_>>; 4],
    src_stride: [i32; 4],
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    src_slice_y: i32,
    src_slice_h: i32,
    src_range: bool,
    dst_range: bool,
) {
    let desc_src = desc(src_fmt).expect("src desc");
    let desc_dst = desc(dst_fmt).expect("dst desc");
    let (chr_dst_h_sub, chr_dst_v_sub) = fmt::chroma_sub_sample(dst_fmt);
    for plane in 0..4 {
        if dst[plane].is_empty() {
            break;
        }
        let length = if plane == 0 || plane == 3 {
            src_w
        } else {
            (src_w + (1 << chr_dst_h_sub) - 1) >> chr_dst_h_sub
        };
        let y = if plane == 0 || plane == 3 {
            src_slice_y
        } else {
            (src_slice_y + (1 << chr_dst_v_sub) - 1) >> chr_dst_v_sub
        };
        let height = if plane == 0 || plane == 3 {
            src_slice_h
        } else {
            (src_slice_h + (1 << chr_dst_v_sub) - 1) >> chr_dst_v_sub
        };
        let dst_stride_p = dst_stride[plane] as usize;

        // ignore palette for GRAY8
        if plane == 1 && desc_dst.nb_components < 3 {
            continue;
        }
        let src_present = src_planes[plane].is_some()
            && !(plane == 1 && desc_src.nb_components < 3)
            && !(plane == 3 && desc_src.nb_components <= 3);
        if !src_present {
            if fmt::is_16bps(dst_fmt) || fmt::is_nbps(dst_fmt) {
                let depth = desc_dst.comp[plane.min(3)].depth;
                let val = if plane == 3 { (1 << depth) - 1 } else { 1 << (depth - 1) };
                fill_plane16(
                    dst[plane],
                    dst_stride_p,
                    length,
                    height,
                    y,
                    val as u16,
                    fmt::is_be(dst_fmt),
                );
            } else {
                fill_plane(
                    dst[plane],
                    dst_stride_p,
                    length,
                    height,
                    y,
                    if plane == 3 { 255 } else { 128 },
                );
            }
        } else {
            let sp = src_planes[plane].as_ref().unwrap();
            let src_stride_p = src_stride[plane] as usize;
            if fmt::is_16bps(src_fmt) && fmt::is_16bps(dst_fmt) && fmt::is_be(src_fmt) != fmt::is_be(dst_fmt) {
                for i in 0..height as usize {
                    for j in 0..length as usize {
                        let v = if fmt::is_be(src_fmt) {
                            u16::from_be_bytes([sp.data[i * src_stride_p + 2 * j], sp.data[i * src_stride_p + 2 * j + 1]])
                        } else {
                            u16::from_le_bytes([sp.data[i * src_stride_p + 2 * j], sp.data[i * src_stride_p + 2 * j + 1]])
                        };
                        let out = v.swap_bytes();
                        let bytes = if fmt::is_be(dst_fmt) { out.to_be_bytes() } else { out.to_le_bytes() };
                        dst[plane][(y as usize + i) * dst_stride_p + 2 * j..(y as usize + i) * dst_stride_p + 2 * j + 2]
                            .copy_from_slice(&bytes);
                    }
                }
            } else if (src_stride_p == dst_stride_p) && (src_stride_p as i32) == length {
                let n = height as usize * dst_stride_p;
                dst[plane][(y as usize) * dst_stride_p..(y as usize) * dst_stride_p + n]
                    .copy_from_slice(&sp.data[..n]);
            } else {
                let mut len = length as usize;
                if fmt::is_16bps(src_fmt) && fmt::is_16bps(dst_fmt) {
                    len *= 2;
                } else if desc_src.comp[0].depth == 1 {
                    len >>= 3;
                }
                for i in 0..height as usize {
                    let d = (y as usize + i) * dst_stride_p;
                    dst[plane][d..d + len].copy_from_slice(&sp.data[i * src_stride_p..i * src_stride_p + len]);
                }
            }
        }
        let _ = (&src_range, &dst_range);
    }
}

/// `packedCopyWrapper`: copy `av_image_get_linesize(src, src_w, 0)` bytes per
/// row from the single source plane.
pub fn packed_copy(
    _src_w: i32,
    src: SrcPlane<'_>,
    dst: &mut [u8],
    dst_stride: i32,
    src_slice_y: i32,
    src_slice_h: i32,
    linesize0: i32,
) {
    let len = linesize0 as usize;
    let src_stride = src.stride as usize;
    let dst_stride = dst_stride as usize;
    for i in 0..src_slice_h as usize {
        let s = (src_slice_y as usize + i) * src_stride;
        let d = (src_slice_y as usize + i) * dst_stride;
        dst[d..d + len].copy_from_slice(&src.data[s..s + len]);
    }
}

/// `ff_copyPlane` (used by the semi-planar wrappers).
pub fn copy_plane(
    src: &[u8],
    src_stride: i32,
    src_slice_y: i32,
    src_slice_h: i32,
    width: i32,
    dst: &mut [u8],
    dst_stride: i32,
) {
    if src_slice_h == 0 {
        return;
    }
    let mut d = (dst_stride * src_slice_y) as usize;
    if dst_stride == src_stride && src_stride > 0 {
        let n = ((src_slice_h - 1) * dst_stride + width) as usize;
        dst[d..d + n].copy_from_slice(&src[..n]);
        return;
    }
    let mut s = 0usize;
    for _ in 0..src_slice_h {
        dst[d..d + width as usize].copy_from_slice(&src[s..s + width as usize]);
        s += src_stride as usize;
        d += dst_stride as usize;
    }
}

/// `interleaveBytes` (rgb2rgb_template.c).
#[allow(clippy::too_many_arguments)]
pub fn interleave_bytes(
    src1: &[u8],
    src2: &[u8],
    dest: &mut [u8],
    width: i32,
    height: i32,
    src1_stride: i32,
    src2_stride: i32,
    dst_stride: i32,
) {
    let (mut s1, mut s2, mut d) = (0usize, 0usize, 0usize);
    for _ in 0..height {
        for i in 0..width as usize {
            dest[d + 2 * i] = src1[s1 + i];
            dest[d + 2 * i + 1] = src2[s2 + i];
        }
        s1 += src1_stride as usize;
        s2 += src2_stride as usize;
        d += dst_stride as usize;
    }
}

/// `deinterleaveBytes` (rgb2rgb_template.c).
#[allow(clippy::too_many_arguments)]
pub fn deinterleave_bytes(
    src: &[u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    width: i32,
    height: i32,
    src_stride: i32,
    dst1_stride: i32,
    dst2_stride: i32,
) {
    let (mut s, mut d1, mut d2) = (0usize, 0usize, 0usize);
    for _ in 0..height {
        for i in 0..width as usize {
            dst1[d1 + i] = src[s + 2 * i];
            dst2[d2 + i] = src[s + 2 * i + 1];
        }
        s += src_stride as usize;
        d1 += dst1_stride as usize;
        d2 += dst2_stride as usize;
    }
}


