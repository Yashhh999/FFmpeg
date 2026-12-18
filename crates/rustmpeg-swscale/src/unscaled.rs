//! Unscaled converters from `libswscale/swscale_unscaled.c` and
//! `libswscale/rgb2rgb.c` (+ `rgb2rgb_template.c`).
//!
//! Ported subset: planar/packed same-format copies, planar YUV <-> gray
//! copies (including bit-depth changes and endian swaps), the semi-planar
//! NV12/NV21 <-> planar and packed YUYV/UYVY conversions from
//! `swscale_unscaled.c` + `rgb2rgb_template.c`, and the `bgr24ToYv12Wrapper`
//! (`ff_rgb24toyv12_c`) path including the `input_rgb2yuv_table`
//! construction from `utils.c`.

use crate::fmt;
use crate::fmt::desc;

/// `dithers` (swscale_unscaled.c): per-bit-shift ordered dither tables used by
/// the bit-depth conversion in `planarCopyWrapper`.
const DITHERS: [[[u8; 8]; 8]; 8] = [
    [
        [0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0],
    ],
    [
        [1, 2, 1, 2, 1, 2, 1, 2],
        [3, 0, 3, 0, 3, 0, 3, 0],
        [1, 2, 1, 2, 1, 2, 1, 2],
        [3, 0, 3, 0, 3, 0, 3, 0],
        [1, 2, 1, 2, 1, 2, 1, 2],
        [3, 0, 3, 0, 3, 0, 3, 0],
        [1, 2, 1, 2, 1, 2, 1, 2],
        [3, 0, 3, 0, 3, 0, 3, 0],
    ],
    [
        [2, 4, 3, 5, 2, 4, 3, 5],
        [6, 0, 7, 1, 6, 0, 7, 1],
        [3, 5, 2, 4, 3, 5, 2, 4],
        [7, 1, 6, 0, 7, 1, 6, 0],
        [2, 4, 3, 5, 2, 4, 3, 5],
        [6, 0, 7, 1, 6, 0, 7, 1],
        [3, 5, 2, 4, 3, 5, 2, 4],
        [7, 1, 6, 0, 7, 1, 6, 0],
    ],
    [
        [4, 8, 7, 11, 4, 8, 7, 11],
        [12, 0, 15, 3, 12, 0, 15, 3],
        [6, 10, 5, 9, 6, 10, 5, 9],
        [14, 2, 13, 1, 14, 2, 13, 1],
        [4, 8, 7, 11, 4, 8, 7, 11],
        [12, 0, 15, 3, 12, 0, 15, 3],
        [6, 10, 5, 9, 6, 10, 5, 9],
        [14, 2, 13, 1, 14, 2, 13, 1],
    ],
    [
        [9, 17, 15, 23, 8, 16, 14, 22],
        [25, 1, 31, 7, 24, 0, 30, 6],
        [13, 21, 11, 19, 12, 20, 10, 18],
        [29, 5, 27, 3, 28, 4, 26, 2],
        [8, 16, 14, 22, 9, 17, 15, 23],
        [24, 0, 30, 6, 25, 1, 31, 7],
        [12, 20, 10, 18, 13, 21, 11, 19],
        [28, 4, 26, 2, 29, 5, 27, 3],
    ],
    [
        [18, 34, 30, 46, 17, 33, 29, 45],
        [50, 2, 62, 14, 49, 1, 61, 13],
        [26, 42, 22, 38, 25, 41, 21, 37],
        [58, 10, 54, 6, 57, 9, 53, 5],
        [16, 32, 28, 44, 19, 35, 31, 47],
        [48, 0, 60, 12, 51, 3, 63, 15],
        [24, 40, 20, 36, 27, 43, 23, 39],
        [56, 8, 52, 4, 59, 11, 55, 7],
    ],
    [
        [18, 34, 30, 46, 17, 33, 29, 45],
        [50, 2, 62, 14, 49, 1, 61, 13],
        [26, 42, 22, 38, 25, 41, 21, 37],
        [58, 10, 54, 6, 57, 9, 53, 5],
        [16, 32, 28, 44, 19, 35, 31, 47],
        [48, 0, 60, 12, 51, 3, 63, 15],
        [24, 40, 20, 36, 27, 43, 23, 39],
        [56, 8, 52, 4, 59, 11, 55, 7],
    ],
    [
        [36, 68, 60, 92, 34, 66, 58, 90],
        [100, 4, 124, 28, 98, 2, 122, 26],
        [52, 84, 44, 76, 50, 82, 42, 74],
        [116, 20, 108, 12, 114, 18, 106, 10],
        [32, 64, 56, 88, 38, 70, 62, 94],
        [96, 0, 120, 24, 102, 6, 126, 30],
        [48, 80, 40, 72, 54, 86, 46, 78],
        [112, 16, 104, 8, 118, 22, 110, 14],
    ],
];

/// Native-endian read of a 16-bit sample with the given byte order.
fn read_u16(data: &[u8], idx: usize, be: bool) -> u16 {
    if be {
        u16::from_be_bytes([data[2 * idx], data[2 * idx + 1]])
    } else {
        u16::from_le_bytes([data[2 * idx], data[2 * idx + 1]])
    }
}

/// Native-endian write of a 16-bit sample with the given byte order.
fn write_u16(data: &mut [u8], idx: usize, v: u16, be: bool) {
    let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
    data[2 * idx..2 * idx + 2].copy_from_slice(&b);
}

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

/// `DITHER_COPY` (swscale_unscaled.c): one row of a depth-changing planar
/// copy, including the upstream main-loop/tail-loop asymmetries.
#[allow(clippy::too_many_arguments)]
fn dither_copy_row(
    dst: &mut [u8],
    dst_16: bool,
    dst_be: bool,
    src: &[u8],
    src_be: bool,
    length: usize,
    row: usize,
    shift: u32,
    src_shift: i32,
    dst_shift: i32,
    dst_depth: i32,
    dither: bool,
    shiftonly: bool,
) {
    // The C macro handles 8 pixels per main-loop iteration (`j < length-7`)
    // and the remainder in a tail loop with slightly different expressions.
    let full = (length / 8) * 8;
    let drow = &DITHERS[(shift as usize - 1).min(7)][row & 7];
    let bias: u32 = 1 << (shift - 1);
    let write = |dst: &mut [u8], j: usize, val: u32| {
        if dst_16 {
            write_u16(dst, j, val as u16, dst_be);
        } else {
            dst[j] = val as u8;
        }
    };
    if dither {
        if shiftonly {
            for j in 0..full {
                let v = read_u16(src, j, src_be) as u32;
                let tmp = ((v >> src_shift) + drow[j & 7] as u32) >> shift;
                write(dst, j, (tmp - (tmp >> dst_depth)) << dst_shift);
            }
            for j in full..length {
                let v = read_u16(src, j, src_be) as u32;
                let tmp = (v + drow[j & 7] as u32) >> shift;
                write(dst, j, (tmp - (tmp >> dst_depth)) << dst_shift);
            }
        } else {
            for j in 0..full {
                let v = read_u16(src, j, src_be) as u32;
                let tmp = v >> src_shift;
                write(
                    dst,
                    j,
                    ((tmp - (tmp >> dst_depth) + drow[j & 7] as u32) >> shift) << dst_shift,
                );
            }
            for j in full..length {
                let v = read_u16(src, j, src_be) as u32;
                write(dst, j, (v - (v >> dst_depth) + drow[j & 7] as u32) >> shift);
            }
        }
    } else if shiftonly {
        for j in 0..full {
            let v = read_u16(src, j, src_be) as u32;
            let tmp = ((v >> src_shift) + bias) >> shift;
            write(dst, j, (tmp - (tmp >> dst_depth)) << dst_shift);
        }
        for j in full..length {
            let v = read_u16(src, j, src_be) as u32;
            let tmp = (v + bias) >> shift;
            write(dst, j, (tmp - (tmp >> dst_depth)) << dst_shift);
        }
    } else {
        for j in 0..full {
            let v = read_u16(src, j, src_be) as u32;
            let tmp = v >> src_shift;
            write(
                dst,
                j,
                ((tmp - (tmp >> dst_depth) + bias) >> shift) << dst_shift,
            );
        }
        for j in full..length {
            let v = read_u16(src, j, src_be) as u32;
            let tmp = (v + bias) >> shift;
            write(dst, j, (tmp - (tmp >> dst_depth)) << dst_shift);
        }
    }
}

/// `planarCopyWrapper` (swscale_unscaled.c) for the formats this crate
/// supports: planar YUV/gray copies, including bit-depth changes (with the
/// ordered dither tables) and 16-bit endianness swaps. Planes missing from
/// the source are filled with neutral chroma (128 / mid-value).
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
    dither: bool,
) {
    let desc_src = desc(src_fmt).expect("src desc");
    let desc_dst = desc(dst_fmt).expect("dst desc");
    let (chr_dst_h_sub, chr_dst_v_sub) = fmt::chroma_sub_sample(dst_fmt);
    let src_is_16 = fmt::is_16bps(src_fmt);
    let dst_is_16 = fmt::is_16bps(dst_fmt);
    let src_be = fmt::is_be(src_fmt);
    let dst_be = fmt::is_be(dst_fmt);
    for plane in 0..4 {
        if dst[plane].is_empty() {
            break;
        }
        let mut length = if plane == 0 || plane == 3 {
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
        // Chroma planes, and luma of limited-range sources, are shifted
        // without range expansion.
        let shiftonly = plane == 1 || plane == 2 || (!src_range && plane == 0);

        // plane 1 of a semi-planar destination is interleaved UV
        if plane == 1 && fmt::is_semi_planar_yuv(dst_fmt) {
            length *= 2;
        }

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
                    dst_be,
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
            let src_depth = desc_src.comp[plane.min(3)].depth;
            let dst_depth = desc_dst.comp[plane.min(3)].depth;
            let src_shift = desc_src.comp[plane.min(3)].shift;
            let dst_shift = desc_dst.comp[plane.min(3)].shift;
            if fmt::is_nbps(src_fmt) || fmt::is_nbps(dst_fmt) || (src_is_16 != dst_is_16) {
                if dst_depth == 8 {
                    // src_depth > 8
                    let shift = (src_depth - dst_depth) as u32;
                    for i in 0..height as usize {
                        let srow = &sp.data[i * src_stride_p..];
                        let drow = &mut dst[plane][(y as usize + i) * dst_stride_p..];
                        dither_copy_row(
                            drow, false, dst_be, srow, src_be, length as usize, i, shift,
                            src_shift, dst_shift, dst_depth, dither, shiftonly,
                        );
                    }
                } else if src_depth == 8 {
                    for i in 0..height as usize {
                        let srow = &sp.data[i * src_stride_p..];
                        let drow = &mut dst[plane][(y as usize + i) * dst_stride_p..];
                        for j in 0..length as usize {
                            let s = srow[j] as u32;
                            let v = if shiftonly {
                                (s << (dst_depth - 8)) << dst_shift
                            } else {
                                ((s << (dst_depth - 8)) | (s >> (16 - dst_depth))) << dst_shift
                            };
                            write_u16(drow, j, v as u16, dst_be);
                        }
                    }
                } else if src_depth <= dst_depth {
                    let shift = (dst_depth - src_depth) as u32;
                    for i in 0..height as usize {
                        let srow = &sp.data[i * src_stride_p..];
                        let drow = &mut dst[plane][(y as usize + i) * dst_stride_p..];
                        for j in 0..length as usize {
                            let v = (read_u16(srow, j, src_be) >> src_shift) as u32;
                            let out = if shiftonly {
                                (v << shift) << dst_shift
                            } else {
                                ((v << shift) | (v >> (2 * src_depth - dst_depth))) << dst_shift
                            };
                            write_u16(drow, j, out as u16, dst_be);
                        }
                    }
                } else {
                    // src_depth > dst_depth > 8
                    let shift = (src_depth - dst_depth) as u32;
                    for i in 0..height as usize {
                        let srow = &sp.data[i * src_stride_p..];
                        let drow = &mut dst[plane][(y as usize + i) * dst_stride_p..];
                        dither_copy_row(
                            drow, true, dst_be, srow, src_be, length as usize, i, shift,
                            src_shift, dst_shift, dst_depth, dither, shiftonly,
                        );
                    }
                }
            } else if src_is_16 && dst_is_16 && src_be != dst_be {
                for i in 0..height as usize {
                    for j in 0..length as usize {
                        let v = read_u16(&sp.data[i * src_stride_p..], j, src_be);
                        write_u16(&mut dst[plane][(y as usize + i) * dst_stride_p..], j, v, dst_be);
                    }
                }
            } else if (src_stride_p == dst_stride_p) && (src_stride_p as i32) == length {
                let n = height as usize * dst_stride_p;
                dst[plane][(y as usize) * dst_stride_p..(y as usize) * dst_stride_p + n]
                    .copy_from_slice(&sp.data[..n]);
            } else {
                let mut len = length as usize;
                if src_is_16 && dst_is_16 {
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
        let _ = dst_range;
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

/// `ff_pack_yuv422_line` (rgb2rgb.h): the odd-tail of the packed YUV writers.
#[allow(clippy::too_many_arguments)]
fn pack_yuv422_line(
    dst: &mut [u8],
    ysrc: &[u8],
    usrc: &[u8],
    vsrc: &[u8],
    from: usize,
    width: usize,
    luma_first: bool,
) {
    let lf = usize::from(luma_first);
    let mut i = from;
    while 2 * i < width {
        let y1 = if 2 * i + 1 < width { 2 * i + 1 } else { 2 * i };
        dst[4 * i + (1 - lf)] = ysrc[2 * i];
        dst[4 * i + 2 + (1 - lf)] = ysrc[y1];
        dst[4 * i + lf] = usrc[i];
        dst[4 * i + 2 + lf] = vsrc[i];
        i += 1;
    }
}

/// `yuvPlanartoyuy2_c` / `yuvPlanartouyvy_c` (rgb2rgb_template.c), used by
/// `planarToYuy2Wrapper`, `planarToUyvyWrapper`, `yuv422pToYuy2Wrapper` and
/// `yuv422pToUyvyWrapper` (swscale_unscaled.c).
#[allow(clippy::too_many_arguments)]
pub fn planar_to_packed_yuv(
    src_y: &[u8],
    src_u: &[u8],
    src_v: &[u8],
    lum_stride: i32,
    chrom_stride: i32,
    dst: &mut [u8],
    dst_stride: i32,
    width: i32,
    height: i32,
    uyvy: bool,
    vert_lum_per_chroma: i32,
) {
    let width = width as usize;
    let chrom_width = width >> 1;
    for y in 0..height as usize {
        let yrow = &src_y[y * lum_stride as usize..];
        let crow = (y / vert_lum_per_chroma as usize) * chrom_stride as usize;
        let urow = &src_u[crow..];
        let vrow = &src_v[crow..];
        let drow = &mut dst[y * dst_stride as usize..];
        for i in 0..chrom_width {
            if uyvy {
                drow[4 * i + 1] = yrow[2 * i];
                drow[4 * i] = urow[i];
                drow[4 * i + 3] = yrow[2 * i + 1];
                drow[4 * i + 2] = vrow[i];
            } else {
                drow[4 * i] = yrow[2 * i];
                drow[4 * i + 1] = urow[i];
                drow[4 * i + 2] = yrow[2 * i + 1];
                drow[4 * i + 3] = vrow[i];
            }
        }
        pack_yuv422_line(drow, yrow, urow, vrow, chrom_width, width, !uyvy);
    }
}

/// `yuyvtoyuv420/422_c`, `uyvytoyuv420/422_c` (rgb2rgb_template.c), used by
/// `yuyvToYuv420Wrapper`, `uyvyToYuv420Wrapper`, `yuyvToYuv422Wrapper` and
/// `uyvyToYuv422Wrapper` (swscale_unscaled.c).
#[allow(clippy::too_many_arguments)]
pub fn packed_yuv_to_planar(
    src: &[u8],
    src_stride: i32,
    dst_y: &mut [u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_a: Option<(&mut [u8], i32)>,
    lum_stride: i32,
    chrom_stride: i32,
    width: i32,
    height: i32,
    uyvy: bool,
    yuv420: bool,
) {
    let width = width as usize;
    let chrom_width = (width + 1) >> 1;
    let luma_phase = usize::from(uyvy);
    let chroma_phase = usize::from(!uyvy);
    for y in 0..height as usize {
        let s = y * src_stride as usize;
        let dy = y * lum_stride as usize;
        for x in 0..width {
            dst_y[dy + x] = src[s + 2 * x + luma_phase];
        }
        if yuv420 {
            if y & 1 == 1 {
                let s0 = (y - 1) * src_stride as usize;
                let c = (y / 2) * chrom_stride as usize;
                for x in 0..chrom_width {
                    dst_u[c + x] = ((src[s0 + 4 * x + chroma_phase] as u32
                        + src[s + 4 * x + chroma_phase] as u32
                        + 1)
                        >> 1) as u8;
                    dst_v[c + x] = ((src[s0 + 4 * x + 2 + chroma_phase] as u32
                        + src[s + 4 * x + 2 + chroma_phase] as u32
                        + 1)
                        >> 1) as u8;
                }
            }
        } else {
            let c = y * chrom_stride as usize;
            for x in 0..chrom_width {
                dst_u[c + x] = src[s + 4 * x + chroma_phase];
                dst_v[c + x] = src[s + 4 * x + 2 + chroma_phase];
            }
        }
    }
    if let Some((a, stride)) = dst_a {
        // fillPlane(dstParam[3], dstStride[3], src_w, srcSliceH, srcSliceY, 255)
        let stride = stride as usize;
        for y in 0..height as usize {
            let off = y * stride;
            a[off..off + width].fill(255);
        }
    }
}

/// `planarToNv12Wrapper` (swscale_unscaled.c): copy Y and interleave U/V into
/// the semi-planar chroma plane (NV12 order, or NV21 when `swap_chroma`).
#[allow(clippy::too_many_arguments)]
pub fn planar_to_nv12(
    src_y: &[u8],
    src_u: &[u8],
    src_v: &[u8],
    src_stride: [i32; 3],
    dst_y: &mut [u8],
    dst_uv: &mut [u8],
    dst_stride: [i32; 2],
    src_w: i32,
    src_h: i32,
    swap_chroma: bool,
) {
    copy_plane(src_y, src_stride[0], 0, src_h, src_w, dst_y, dst_stride[0]);
    let chr_w = (src_w + 1) >> 1;
    let chr_h = (src_h + 1) >> 1;
    if swap_chroma {
        interleave_bytes(
            src_v, src_u, dst_uv, chr_w, chr_h, src_stride[2], src_stride[1], dst_stride[1],
        );
    } else {
        interleave_bytes(
            src_u, src_v, dst_uv, chr_w, chr_h, src_stride[1], src_stride[2], dst_stride[1],
        );
    }
}

/// `nv12ToPlanarWrapper` (swscale_unscaled.c): copy Y and deinterleave the
/// semi-planar chroma plane into U/V (NV12 order, or NV21 when `swap_chroma`).
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_planar(
    src_y: &[u8],
    src_uv: &[u8],
    src_stride: [i32; 2],
    dst_y: &mut [u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: [i32; 3],
    src_w: i32,
    src_h: i32,
    swap_chroma: bool,
) {
    copy_plane(src_y, src_stride[0], 0, src_h, src_w, dst_y, dst_stride[0]);
    let chr_w = (src_w + 1) >> 1;
    let chr_h = (src_h + 1) >> 1;
    if swap_chroma {
        deinterleave_bytes(
            src_uv, dst_v, dst_u, chr_w, chr_h, src_stride[1], dst_stride[2], dst_stride[1],
        );
    } else {
        deinterleave_bytes(
            src_uv, dst_u, dst_v, chr_w, chr_h, src_stride[1], dst_stride[1], dst_stride[2],
        );
    }
}



