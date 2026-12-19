//! Packed <-> planar RGB unscaled converters from
//! `libswscale/swscale_unscaled.c` and `libswscale/rgb2rgb.c`:
//! `planarRgbToRgbWrapper`, `planarRgbaToRgbWrapper`,
//! `planarRgbToplanarRgbWrapper`, `Rgb16ToPlanarRgb16Wrapper`,
//! `planarRgb16ToRgb16Wrapper`, `rgbToPlanarRgbWrapper`,
//! `rgbToPlanarRgbaWrapper` and the `rgbToRgbWrapper` conversion kernels.

/// Source plane set (data + stride) for the RGB conversion wrappers.
pub struct PlaneSet<'a> {
    pub data: [&'a [u8]; 4],
    pub stride: [i32; 4],
}

/// `gbr24ptopacked24` (swscale_unscaled.c).
fn gbr24ptopacked24(
    src: [&[u8]; 3],
    src_stride: [i32; 3],
    dst: &mut [u8],
    dst_stride: i32,
    src_slice_h: i32,
    width: i32,
) {
    for h in 0..src_slice_h as usize {
        let d = &mut dst[h * dst_stride as usize..];
        for x in 0..width as usize {
            d[3 * x] = src[0][h * src_stride[0] as usize + x];
            d[3 * x + 1] = src[1][h * src_stride[1] as usize + x];
            d[3 * x + 2] = src[2][h * src_stride[2] as usize + x];
        }
    }
}

/// `gbr24ptopacked32` (swscale_unscaled.c): alpha is opaque 0xff.
fn gbr24ptopacked32(
    src: [&[u8]; 3],
    src_stride: [i32; 3],
    dst: &mut [u8],
    dst_stride: i32,
    src_slice_h: i32,
    alpha_first: bool,
    width: i32,
) {
    for h in 0..src_slice_h as usize {
        let d = &mut dst[h * dst_stride as usize..];
        for x in 0..width as usize {
            let px = [
                src[0][h * src_stride[0] as usize + x],
                src[1][h * src_stride[1] as usize + x],
                src[2][h * src_stride[2] as usize + x],
            ];
            let o = 4 * x;
            if alpha_first {
                d[o] = 0xff;
                d[o + 1..o + 4].copy_from_slice(&px);
            } else {
                d[o..o + 3].copy_from_slice(&px);
                d[o + 3] = 0xff;
            }
        }
    }
}

/// `gbraptopacked32` (swscale_unscaled.c): alpha comes from the source.
fn gbraptopacked32(
    src: [&[u8]; 4],
    src_stride: [i32; 4],
    dst: &mut [u8],
    dst_stride: i32,
    src_slice_h: i32,
    alpha_first: bool,
    width: i32,
) {
    for h in 0..src_slice_h as usize {
        let d = &mut dst[h * dst_stride as usize..];
        for x in 0..width as usize {
            let c0 = src[0][h * src_stride[0] as usize + x];
            let c1 = src[1][h * src_stride[1] as usize + x];
            let c2 = src[2][h * src_stride[2] as usize + x];
            let a = src[3][h * src_stride[3] as usize + x];
            let o = 4 * x;
            if alpha_first {
                d[o] = a;
                d[o + 1] = c0;
                d[o + 2] = c1;
                d[o + 3] = c2;
            } else {
                d[o] = c0;
                d[o + 1] = c1;
                d[o + 2] = c2;
                d[o + 3] = a;
            }
        }
    }
}

/// `planarRgbToRgbWrapper` (swscale_unscaled.c): GBRP -> byte RGB.
pub fn planar_rgb_to_rgb(
    src: &PlaneSet,
    dst: &mut [u8],
    dst_stride: i32,
    width: i32,
    src_slice_h: i32,
    dst_fmt: i32,
) {
    use rustmpeg_util::pixfmt::*;
    // C: src102 = {src[1], src[0], src[2]}; src201 = {src[2], src[0], src[1]}
    let s102 = [src.data[1], src.data[0], src.data[2]];
    let st102 = [src.stride[1], src.stride[0], src.stride[2]];
    let s201 = [src.data[2], src.data[0], src.data[1]];
    let st201 = [src.stride[2], src.stride[0], src.stride[1]];
    match dst_fmt {
        AV_PIX_FMT_BGR24 => gbr24ptopacked24(s102, st102, dst, dst_stride, src_slice_h, width),
        AV_PIX_FMT_RGB24 => gbr24ptopacked24(s201, st201, dst, dst_stride, src_slice_h, width),
        AV_PIX_FMT_ARGB => {
            gbr24ptopacked32(s201, st201, dst, dst_stride, src_slice_h, true, width)
        }
        AV_PIX_FMT_RGBA => {
            gbr24ptopacked32(s201, st201, dst, dst_stride, src_slice_h, false, width)
        }
        AV_PIX_FMT_ABGR => {
            gbr24ptopacked32(s102, st102, dst, dst_stride, src_slice_h, true, width)
        }
        AV_PIX_FMT_BGRA => {
            gbr24ptopacked32(s102, st102, dst, dst_stride, src_slice_h, false, width)
        }
        _ => {}
    }
}

/// `planarRgbaToRgbWrapper` (swscale_unscaled.c): GBRAP -> byte RGB.
pub fn planar_rgba_to_rgb(
    src: &PlaneSet,
    dst: &mut [u8],
    dst_stride: i32,
    width: i32,
    src_slice_h: i32,
    dst_fmt: i32,
) {
    use rustmpeg_util::pixfmt::*;
    let s102 = [src.data[1], src.data[0], src.data[2], src.data[3]];
    let st102 = [src.stride[1], src.stride[0], src.stride[2], src.stride[3]];
    let s201 = [src.data[2], src.data[0], src.data[1], src.data[3]];
    let st201 = [src.stride[2], src.stride[0], src.stride[1], src.stride[3]];
    match dst_fmt {
        AV_PIX_FMT_BGR24 => gbr24ptopacked24(
            [s102[0], s102[1], s102[2]],
            [st102[0], st102[1], st102[2]],
            dst,
            dst_stride,
            src_slice_h,
            width,
        ),
        AV_PIX_FMT_RGB24 => gbr24ptopacked24(
            [s201[0], s201[1], s201[2]],
            [st201[0], st201[1], st201[2]],
            dst,
            dst_stride,
            src_slice_h,
            width,
        ),
        AV_PIX_FMT_ARGB => {
            gbraptopacked32(s201, st201, dst, dst_stride, src_slice_h, true, width)
        }
        AV_PIX_FMT_RGBA => {
            gbraptopacked32(s201, st201, dst, dst_stride, src_slice_h, false, width)
        }
        AV_PIX_FMT_ABGR => {
            gbraptopacked32(s102, st102, dst, dst_stride, src_slice_h, true, width)
        }
        AV_PIX_FMT_BGRA => {
            gbraptopacked32(s102, st102, dst, dst_stride, src_slice_h, false, width)
        }
        _ => {}
    }
}

/// `planarRgbToplanarRgbWrapper` (swscale_unscaled.c): GBRP <-> GBRAP.
/// The alpha plane of a GBRAP destination is filled with the maximum value
/// (`fillPlane16(..., alpha=1, depth)` / `fillPlane(..., 255)`).
pub fn planar_rgb_to_planar_rgb(
    src: &PlaneSet,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    width: i32,
    src_slice_h: i32,
    dst_fmt: i32,
) {
    use crate::fmt;
    let [d0, d1, d2, d3] = dst;
    for (s, d, st, ds) in [
        (src.data[0], d0, src.stride[0], dst_stride[0]),
        (src.data[1], d1, src.stride[1], dst_stride[1]),
        (src.data[2], d2, src.stride[2], dst_stride[2]),
    ] {
        crate::unscaled::copy_plane(s, st, 0, src_slice_h, width, d, ds);
    }
    if !d3.is_empty() {
        let stride = dst_stride[3] as usize;
        if fmt::is_16bps(dst_fmt) || fmt::is_nbps(dst_fmt) {
            let depth = fmt::desc(dst_fmt).map_or(8, |d| d.comp[3].depth);
            let v = 0xffffu16 >> (16 - depth);
            crate::unscaled::fill_plane16(d3, stride, width, src_slice_h, 0, v, fmt::is_be(dst_fmt));
        } else {
            crate::unscaled::fill_plane(d3, stride, width, src_slice_h, 0, 255);
        }
    }
}

#[inline]
fn bswap16(v: u16) -> u16 {
    v.swap_bytes()
}

/// Native-endian read of one 16-bit sample (the host is little-endian, like
/// the C code assumes via its `uint16_t *` casts).
#[inline]
fn native_u16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

#[inline]
fn put_native_u16(data: &mut [u8], off: usize, v: u16) {
    data[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

/// `rgb24tobgr24_c` (rgb2rgb_template.c).
fn rgb24tobgr24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut i = 0;
    while i < src_size {
        let x = src[i + 2];
        dst[i + 1] = src[i + 1];
        dst[i + 2] = src[i];
        dst[i] = x;
        i += 3;
    }
}

/// `rgb24tobgr32_c` (rgb2rgb_template.c, little-endian).
fn rgb24tobgr32(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
        dst[d + 3] = 255;
        s += 3;
        d += 4;
    }
}

/// `rgb32tobgr24_c` (rgb2rgb_template.c, little-endian).
fn rgb32tobgr24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
        s += 4;
        d += 3;
    }
}

/// `rgb24to32` (rgb2rgb.c, little-endian).
fn rgb24to32(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut i = 0;
    while 3 * i < src_size {
        dst[4 * i] = src[3 * i + 2];
        dst[4 * i + 1] = src[3 * i + 1];
        dst[4 * i + 2] = src[3 * i];
        dst[4 * i + 3] = 255;
        i += 1;
    }
}

/// `rgb32to24` (rgb2rgb.c, little-endian).
fn rgb32to24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let num_pixels = src_size >> 2;
    for i in 0..num_pixels {
        dst[3 * i] = src[4 * i + 2];
        dst[3 * i + 1] = src[4 * i + 1];
        dst[3 * i + 2] = src[4 * i];
    }
}

/// `shuffle_bytes_2103_c` (rgb2rgb_template.c, little-endian).
fn shuffle_bytes_2103(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut k = 0;
    while k < src_size {
        let v = u32::from_le_bytes([src[k], src[k + 1], src[k + 2], src[k + 3]]);
        let g = v & 0xff00ff00;
        let v2 = v & 0xff00ff;
        let out = (v2 >> 16) + g + (v2 << 16);
        dst[k..k + 4].copy_from_slice(&out.to_le_bytes());
        k += 4;
    }
}

/// `shuffle_bytes_0321_c` (rgb2rgb_template.c, little-endian).
fn shuffle_bytes_0321(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut k = 0;
    while k < src_size {
        let v = u32::from_le_bytes([src[k], src[k + 1], src[k + 2], src[k + 3]]);
        let g = v & 0x00ff00ff;
        let v2 = v & 0xff00ff00;
        let out = (v2 >> 16) + g + (v2 << 16);
        dst[k..k + 4].copy_from_slice(&out.to_le_bytes());
        k += 4;
    }
}

/// `DEFINE_SHUFFLE_BYTES(name, a, b, c, d)` (rgb2rgb_template.c).
fn shuffle_bytes(src: &[u8], dst: &mut [u8], src_size: usize, order: [usize; 4]) {
    let mut i = 0;
    while i < src_size {
        for k in 0..4 {
            dst[i + k] = src[i + order[k]];
        }
        i += 4;
    }
}

/// `DEFINE_RGB48TOBGR48` (rgb2rgb.c).
fn rgb48tobgr48(src: &[u8], dst: &mut [u8], src_size: usize, swap: bool) {
    let n = src_size >> 1;
    let mut i = 0;
    while i < n {
        for (k, off) in [2usize, 1, 0].into_iter().enumerate() {
            let s = native_u16(src, 2 * (i + off));
            put_native_u16(dst, 2 * (i + k), if swap { bswap16(s) } else { s });
        }
        i += 3;
    }
}

/// `DEFINE_RGB64TOBGR48` (rgb2rgb.c).
fn rgb64tobgr48(src: &[u8], dst: &mut [u8], src_size: usize, swap: bool) {
    let n = src_size >> 3;
    for i in 0..n {
        for (k, off) in [2usize, 1, 0].into_iter().enumerate() {
            let s = native_u16(src, 2 * (4 * i + off));
            put_native_u16(dst, 2 * (3 * i + k), if swap { bswap16(s) } else { s });
        }
    }
}

/// `DEFINE_RGB64TO48` (rgb2rgb.c).
fn rgb64to48(src: &[u8], dst: &mut [u8], src_size: usize, swap: bool) {
    let n = src_size >> 3;
    for i in 0..n {
        for k in 0..3 {
            let s = native_u16(src, 2 * (4 * i + k));
            put_native_u16(dst, 2 * (3 * i + k), if swap { bswap16(s) } else { s });
        }
    }
}

/// `DEFINE_RGB48TOBGR64` (rgb2rgb.c).
fn rgb48tobgr64(src: &[u8], dst: &mut [u8], src_size: usize, swap: bool) {
    let n = src_size / 6;
    for i in 0..n {
        for (k, off) in [2usize, 1, 0].into_iter().enumerate() {
            let s = native_u16(src, 2 * (3 * i + off));
            put_native_u16(dst, 2 * (4 * i + k), if swap { bswap16(s) } else { s });
        }
        put_native_u16(dst, 2 * (4 * i + 3), 0xffff);
    }
}

/// `DEFINE_RGB48TO64` (rgb2rgb.c).
fn rgb48to64(src: &[u8], dst: &mut [u8], src_size: usize, swap: bool) {
    let n = src_size / 6;
    for i in 0..n {
        for k in 0..3 {
            let s = native_u16(src, 2 * (3 * i + k));
            put_native_u16(dst, 2 * (4 * i + k), if swap { bswap16(s) } else { s });
        }
        put_native_u16(dst, 2 * (4 * i + 3), 0xffff);
    }
}

#[inline]
fn native_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn put_native_u32(data: &mut [u8], off: usize, v: u32) {
    data[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// `rgb15to16_c` (rgb2rgb_template.c): 32-bit fast path plus 16-bit tail.
fn rgb15to16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    while s + 3 < src_size {
        let x = native_u32(src, s);
        put_native_u32(dst, s, (x & 0x7FFF7FFF).wrapping_add(x & 0x7FE07FE0));
        s += 4;
    }
    if s < src_size {
        let x = native_u16(src, s);
        put_native_u16(dst, s, (x & 0x7FFF).wrapping_add(x & 0x7FE0));
    }
}

/// `rgb16to15_c` (rgb2rgb_template.c).
fn rgb16to15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    while s + 3 < src_size {
        let x = native_u32(src, s);
        put_native_u32(dst, s, ((x >> 1) & 0x7FE07FE0) | (x & 0x001F001F));
        s += 4;
    }
    if s < src_size {
        let x = native_u16(src, s);
        put_native_u16(dst, s, ((x >> 1) & 0x7FE0) | (x & 0x001F));
    }
}

/// `rgb15to24` (rgb2rgb.c).
fn rgb15to24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let x = native_u16(src, 2 * i) as u32;
        let d = 3 * i;
        dst[d] = (((x & 0x7C00) >> 7) | ((x & 0x7C00) >> 12)) as u8;
        dst[d + 1] = (((x & 0x03E0) >> 2) | ((x & 0x03E0) >> 7)) as u8;
        dst[d + 2] = (((x & 0x001F) << 3) | ((x & 0x001F) >> 2)) as u8;
    }
}

/// `rgb16to24` (rgb2rgb.c).
fn rgb16to24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let x = native_u16(src, 2 * i) as u32;
        let d = 3 * i;
        dst[d] = (((x & 0xF800) >> 8) | ((x & 0xF800) >> 13)) as u8;
        dst[d + 1] = (((x & 0x07E0) >> 3) | ((x & 0x07E0) >> 9)) as u8;
        dst[d + 2] = (((x & 0x001F) << 3) | ((x & 0x001F) >> 2)) as u8;
    }
}

/// `rgb24to15_c` (rgb2rgb_template.c).
fn rgb24to15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut i = 0;
    while s < src_size {
        let r = src[s] as u16;
        let g = src[s + 1] as u16;
        let b = src[s + 2] as u16;
        put_native_u16(dst, 2 * i, (b >> 3) | ((g & 0xF8) << 2) | ((r & 0xF8) << 7));
        s += 3;
        i += 1;
    }
}

/// `rgb24to16_c` (rgb2rgb_template.c).
fn rgb24to16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut i = 0;
    while s < src_size {
        let r = src[s] as u16;
        let g = src[s + 1] as u16;
        let b = src[s + 2] as u16;
        put_native_u16(dst, 2 * i, (b >> 3) | ((g & 0xFC) << 3) | ((r & 0xF8) << 8));
        s += 3;
        i += 1;
    }
}

/// `packed30togbra10` (swscale_unscaled.c): X2RGB10/X2BGR10 packed pixels to
/// planar RGB(A) at `bpc` bits.
#[allow(clippy::too_many_arguments)]
fn packed30togbra10(
    src: &[u8],
    src_stride: i32,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    src_slice_h: i32,
    swap: i32,
    bpc: i32,
    shift: i32,
    width: i32,
) {
    let dst_alpha = !dst[3].is_empty();
    let scale_high = bpc - 10;
    let scale_low = 10 - scale_high;
    let alpha_val: u16 = ((1u32 << bpc) - 1) as u16;
    let conv = |component: u32| -> u16 {
        let v = ((component << scale_high) | (component >> scale_low)) << shift;
        match swap {
            3 | 2 => bswap16(v as u16),
            _ => v as u16,
        }
    };
    let d: [&mut [u8]; 4] = dst;
    for h in 0..src_slice_h as usize {
        let srow = &src[h * src_stride as usize..];
        for x in 0..width as usize {
            let p = native_u32(srow, 4 * x);
            let c0 = conv((p >> 20) & 0x3FF);
            let c1 = conv((p >> 10) & 0x3FF);
            let c2 = conv(p & 0x3FF);
            let o0 = h * dst_stride[0] as usize + 2 * x;
            let o1 = h * dst_stride[1] as usize + 2 * x;
            let o2 = h * dst_stride[2] as usize + 2 * x;
            put_native_u16(d[0], o0, c0);
            put_native_u16(d[1], o1, c1);
            put_native_u16(d[2], o2, c2);
            if dst_alpha {
                let o3 = h * dst_stride[3] as usize + 2 * x;
                let a = match swap {
                    3 | 2 => bswap16(alpha_val) << shift,
                    _ => alpha_val << shift,
                };
                put_native_u16(d[3], o3, a);
            }
        }
    }
}

/// `gbr16ptopacked30` (swscale_unscaled.c): planar RGB 16-bit to
/// X2RGB10/X2BGR10.
#[allow(clippy::too_many_arguments)]
fn gbr16ptopacked30(
    src: [&[u8]; 4],
    src_stride: [i32; 4],
    dst: &mut [u8],
    dst_stride: i32,
    src_slice_h: i32,
    swap: i32,
    shift: i32,
    width: i32,
) {
    assert!(shift >= 0);
    for h in 0..src_slice_h as usize {
        let d = h * dst_stride as usize;
        for x in 0..width as usize {
            let c = |v: u16| -> u32 {
                match swap {
                    3 | 1 => (bswap16(v) as u32) >> shift,
                    _ => (v as u32) >> shift,
                }
            };
            let c0 = c(native_u16(src[0], h * src_stride[0] as usize + 2 * x));
            let c1 = c(native_u16(src[1], h * src_stride[1] as usize + 2 * x));
            let c2 = c(native_u16(src[2], h * src_stride[2] as usize + 2 * x));
            put_native_u32(dst, d + 4 * x, (3u32 << 30) + (c0 << 20) + (c1 << 10) + c2);
        }
    }
}

/// `DEFINE_X2RGB10TO16` / `DEFINE_X2RGB10TOBGR16` (rgb2rgb.c): X2RGB10/X2BGR10
/// to 48/64-bit packed RGB(A).
fn x2rgb10to16(
    src: &[u8],
    dst: &mut [u8],
    src_size: usize,
    swap: bool,
    bgr: bool,
    alpha: bool,
) {
    let num_pixels = src_size >> 2;
    let comps = |p: u32| -> [u32; 3] {
        if bgr {
            [p & 0x3FF, (p >> 10) & 0x3FF, (p >> 20) & 0x3FF]
        } else {
            [(p >> 20) & 0x3FF, (p >> 10) & 0x3FF, p & 0x3FF]
        }
    };
    for i in 0..num_pixels {
        let p = native_u32(src, 4 * i);
        let c = comps(p);
        for k in 0..3 {
            let v = (c[k] << 6 | c[k] >> 4) as u16;
            let v = if swap { bswap16(v) } else { v };
            put_native_u16(dst, 2 * ((3 + usize::from(alpha)) * i + k), v);
        }
        if alpha {
            put_native_u16(dst, 2 * ((3 + 1) * i + 3), 0xffff);
        }
    }
}

/// `rgb32to16_c` (rgb2rgb_template.c).
fn rgb32to16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        let rgb = native_u32(src, s) as i32;
        s += 4;
        put_native_u16(
            dst,
            2 * d,
            (((rgb & 0xFF) >> 3) + ((rgb & 0xFC00) >> 5) + ((rgb & 0xF80000) >> 8)) as u16,
        );
        d += 1;
    }
}

/// `rgb32tobgr16_c` (rgb2rgb_template.c).
fn rgb32tobgr16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        let rgb = native_u32(src, s) as i32;
        s += 4;
        put_native_u16(
            dst,
            2 * d,
            (((rgb & 0xF8) << 8) + ((rgb & 0xFC00) >> 5) + ((rgb & 0xF80000) >> 19)) as u16,
        );
        d += 1;
    }
}

/// `rgb32to15_c` (rgb2rgb_template.c).
fn rgb32to15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        let rgb = native_u32(src, s) as i32;
        s += 4;
        put_native_u16(
            dst,
            2 * d,
            (((rgb & 0xFF) >> 3) + ((rgb & 0xF800) >> 6) + ((rgb & 0xF80000) >> 9)) as u16,
        );
        d += 1;
    }
}

/// `rgb32tobgr15_c` (rgb2rgb_template.c).
fn rgb32tobgr15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        let rgb = native_u32(src, s) as i32;
        s += 4;
        put_native_u16(
            dst,
            2 * d,
            (((rgb & 0xF8) << 7) + ((rgb & 0xF800) >> 6) + ((rgb & 0xF80000) >> 19)) as u16,
        );
        d += 1;
    }
}

/// `rgb24tobgr16_c` (rgb2rgb_template.c).
fn rgb24tobgr16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        let b = src[s] as i32;
        let g = src[s + 1] as i32;
        let r = src[s + 2] as i32;
        s += 3;
        put_native_u16(
            dst,
            2 * d,
            ((b >> 3) | ((g & 0xFC) << 3) | ((r & 0xF8) << 8)) as u16,
        );
        d += 1;
    }
}

/// `rgb24tobgr15_c` (rgb2rgb_template.c).
fn rgb24tobgr15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let mut s = 0;
    let mut d = 0;
    while s < src_size {
        let b = src[s] as i32;
        let g = src[s + 1] as i32;
        let r = src[s + 2] as i32;
        s += 3;
        put_native_u16(
            dst,
            2 * d,
            ((b >> 3) | ((g & 0xF8) << 2) | ((r & 0xF8) << 7)) as u16,
        );
        d += 1;
    }
}

/// `rgb15tobgr24_c` (rgb2rgb_template.c).
fn rgb15tobgr24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let bgr = native_u16(src, 2 * i);
        let d = 3 * i;
        dst[d] = (((bgr & 0x001F) << 3) | ((bgr & 0x001F) >> 2)) as u8;
        dst[d + 1] = (((bgr & 0x03E0) >> 2) | ((bgr & 0x03E0) >> 7)) as u8;
        dst[d + 2] = (((bgr & 0x7C00) >> 7) | ((bgr & 0x7C00) >> 12)) as u8;
    }
}

/// `rgb16tobgr24_c` (rgb2rgb_template.c).
fn rgb16tobgr24(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let bgr = native_u16(src, 2 * i);
        let d = 3 * i;
        dst[d] = (((bgr & 0x001F) << 3) | ((bgr & 0x001F) >> 2)) as u8;
        dst[d + 1] = (((bgr & 0x07E0) >> 3) | ((bgr & 0x07E0) >> 9)) as u8;
        dst[d + 2] = (((bgr & 0xF800) >> 8) | ((bgr & 0xF800) >> 13)) as u8;
    }
}

/// `rgb15to32_c` (rgb2rgb_template.c).
fn rgb15to32(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let bgr = native_u16(src, 2 * i);
        let d = 4 * i;
        dst[d] = (((bgr & 0x001F) << 3) | ((bgr & 0x001F) >> 2)) as u8;
        dst[d + 1] = (((bgr & 0x03E0) >> 2) | ((bgr & 0x03E0) >> 7)) as u8;
        dst[d + 2] = (((bgr & 0x7C00) >> 7) | ((bgr & 0x7C00) >> 12)) as u8;
        dst[d + 3] = 255;
    }
}

/// `rgb16to32_c` (rgb2rgb_template.c).
fn rgb16to32(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let bgr = native_u16(src, 2 * i);
        let d = 4 * i;
        dst[d] = (((bgr & 0x001F) << 3) | ((bgr & 0x001F) >> 2)) as u8;
        dst[d + 1] = (((bgr & 0x07E0) >> 3) | ((bgr & 0x07E0) >> 9)) as u8;
        dst[d + 2] = (((bgr & 0xF800) >> 8) | ((bgr & 0xF800) >> 13)) as u8;
        dst[d + 3] = 255;
    }
}

/// `rgb15tobgr16_c` (rgb2rgb.c).
fn rgb15tobgr16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size >> 1;
    for i in 0..n {
        let rgb = native_u16(src, 2 * i) as u32;
        put_native_u16(
            dst,
            2 * i,
            (((rgb & 0x7C00) >> 10) | ((rgb & 0x3E0) << 1) | (rgb << 11)) as u16,
        );
    }
}

/// `rgb15tobgr15_c` (rgb2rgb.c).
fn rgb15tobgr15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size >> 1;
    for i in 0..n {
        let rgb = native_u16(src, 2 * i) as u32;
        let br = rgb & 0x7C1F;
        put_native_u16(dst, 2 * i, ((br >> 10) | (rgb & 0x3E0) | (br << 10)) as u16);
    }
}

/// `rgb16tobgr15_c` (rgb2rgb.c).
fn rgb16tobgr15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size >> 1;
    for i in 0..n {
        let rgb = native_u16(src, 2 * i) as u32;
        put_native_u16(
            dst,
            2 * i,
            ((rgb >> 11) | ((rgb & 0x7C0) >> 1) | ((rgb & 0x1F) << 10)) as u16,
        );
    }
}

/// `rgb16tobgr16_c` (rgb2rgb.c).
fn rgb16tobgr16(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size >> 1;
    for i in 0..n {
        let rgb = native_u16(src, 2 * i) as u32;
        put_native_u16(dst, 2 * i, ((rgb >> 11) | (rgb & 0x7E0) | (rgb << 11)) as u16);
    }
}

/// `rgb12tobgr12_c` (rgb2rgb.c).
fn rgb12tobgr12(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size >> 1;
    for i in 0..n {
        let rgb = native_u16(src, 2 * i) as u32;
        put_native_u16(dst, 2 * i, ((rgb << 8 | rgb & 0xF0 | rgb >> 8) & 0xFFF) as u16);
    }
}

/// `rgb12to15` (rgb2rgb.c).
fn rgb12to15(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let rgb = native_u16(src, 2 * i) as u32;
        let mut r = rgb & 0xF00;
        let mut g = rgb & 0x0F0;
        let mut b = rgb & 0x00F;
        r = (r << 3) | ((r & 0x800) >> 1);
        g = (g << 2) | ((g & 0x080) >> 2);
        b = (b << 1) | (b >> 3);
        put_native_u16(dst, 2 * i, (r | g | b) as u16);
    }
}

/// `rgb15tobgr32_c` (rgb2rgb.c).
fn rgb15tobgr32(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let bgr = native_u16(src, 2 * i);
        let d = 4 * i;
        dst[d] = (((bgr & 0x7C00) >> 7) | ((bgr & 0x7C00) >> 12)) as u8;
        dst[d + 1] = (((bgr & 0x03E0) >> 2) | ((bgr & 0x03E0) >> 7)) as u8;
        dst[d + 2] = (((bgr & 0x001F) << 3) | ((bgr & 0x001F) >> 2)) as u8;
        dst[d + 3] = 255;
    }
}

/// `rgb16tobgr32` (rgb2rgb.c).
fn rgb16tobgr32(src: &[u8], dst: &mut [u8], src_size: usize) {
    let n = src_size / 2;
    for i in 0..n {
        let bgr = native_u16(src, 2 * i);
        let d = 4 * i;
        dst[d] = (((bgr & 0xF800) >> 8) | ((bgr & 0xF800) >> 13)) as u8;
        dst[d + 1] = (((bgr & 0x07E0) >> 3) | ((bgr & 0x07E0) >> 9)) as u8;
        dst[d + 2] = (((bgr & 0x001F) << 3) | ((bgr & 0x001F) >> 2)) as u8;
        dst[d + 3] = 255;
    }
}

/// One `rgbConvFn` from `findRgbConvFn` (swscale_unscaled.c).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RgbConv {
    Rgb24ToBgr24,
    Rgb24ToBgr32,
    Rgb32ToBgr24,
    Rgb24To32,
    Rgb32To24,
    Shuffle2103,
    Shuffle0321,
    Shuffle1230,
    Shuffle3012,
    Shuffle3210,
    Shuffle3102,
    Shuffle2013,
    Shuffle2130,
    Shuffle1203,
    Rgb48ToBgr48Nobswap,
    Rgb48ToBgr48Bswap,
    Rgb64ToBgr48Nobswap,
    Rgb64ToBgr48Bswap,
    Rgb64To48Nobswap,
    Rgb64To48Bswap,
    Rgb48ToBgr64Nobswap,
    Rgb48ToBgr64Bswap,
    Rgb48To64Nobswap,
    Rgb48To64Bswap,
    Rgb15To24,
    Rgb16To24,
    Rgb24To15,
    Rgb24To16,
    Rgb15To16,
    Rgb16To15,
    Rgb12To15,
    Rgb32To15,
    Rgb32To16,
    Rgb15To32,
    Rgb16To32,
    Rgb12ToBgr12,
    Rgb15ToBgr15,
    Rgb16ToBgr15,
    Rgb24ToBgr15,
    Rgb32ToBgr15,
    Rgb15ToBgr16,
    Rgb16ToBgr16,
    Rgb24ToBgr16,
    Rgb32ToBgr16,
    Rgb15ToBgr24,
    Rgb16ToBgr24,
    Rgb15ToBgr32,
    Rgb16ToBgr32,
    X2Rgb10To48Nobswap,
    X2Rgb10To48Bswap,
    X2Rgb10To64Nobswap,
    X2Rgb10To64Bswap,
    X2Rgb10ToBgr48Nobswap,
    X2Rgb10ToBgr48Bswap,
    X2Rgb10ToBgr64Nobswap,
    X2Rgb10ToBgr64Bswap,
}

impl RgbConv {
    /// Invoke the kernel on `src_size` source bytes.
    pub fn run(self, src: &[u8], dst: &mut [u8], src_size: usize) {
        match self {
            RgbConv::Rgb24ToBgr24 => rgb24tobgr24(src, dst, src_size),
            RgbConv::Rgb24ToBgr32 => rgb24tobgr32(src, dst, src_size),
            RgbConv::Rgb32ToBgr24 => rgb32tobgr24(src, dst, src_size),
            RgbConv::Rgb24To32 => rgb24to32(src, dst, src_size),
            RgbConv::Rgb32To24 => rgb32to24(src, dst, src_size),
            RgbConv::Shuffle2103 => shuffle_bytes_2103(src, dst, src_size),
            RgbConv::Shuffle0321 => shuffle_bytes_0321(src, dst, src_size),
            RgbConv::Shuffle1230 => shuffle_bytes(src, dst, src_size, [1, 2, 3, 0]),
            RgbConv::Shuffle3012 => shuffle_bytes(src, dst, src_size, [3, 0, 1, 2]),
            RgbConv::Shuffle3210 => shuffle_bytes(src, dst, src_size, [3, 2, 1, 0]),
            RgbConv::Shuffle3102 => shuffle_bytes(src, dst, src_size, [3, 1, 0, 2]),
            RgbConv::Shuffle2013 => shuffle_bytes(src, dst, src_size, [2, 0, 1, 3]),
            RgbConv::Shuffle2130 => shuffle_bytes(src, dst, src_size, [2, 1, 3, 0]),
            RgbConv::Shuffle1203 => shuffle_bytes(src, dst, src_size, [1, 2, 0, 3]),
            RgbConv::Rgb48ToBgr48Nobswap => rgb48tobgr48(src, dst, src_size, false),
            RgbConv::Rgb48ToBgr48Bswap => rgb48tobgr48(src, dst, src_size, true),
            RgbConv::Rgb64ToBgr48Nobswap => rgb64tobgr48(src, dst, src_size, false),
            RgbConv::Rgb64ToBgr48Bswap => rgb64tobgr48(src, dst, src_size, true),
            RgbConv::Rgb64To48Nobswap => rgb64to48(src, dst, src_size, false),
            RgbConv::Rgb64To48Bswap => rgb64to48(src, dst, src_size, true),
            RgbConv::Rgb48ToBgr64Nobswap => rgb48tobgr64(src, dst, src_size, false),
            RgbConv::Rgb48ToBgr64Bswap => rgb48tobgr64(src, dst, src_size, true),
            RgbConv::Rgb48To64Nobswap => rgb48to64(src, dst, src_size, false),
            RgbConv::Rgb48To64Bswap => rgb48to64(src, dst, src_size, true),
            RgbConv::Rgb15To24 => rgb15to24(src, dst, src_size),
            RgbConv::Rgb16To24 => rgb16to24(src, dst, src_size),
            RgbConv::Rgb24To15 => rgb24to15(src, dst, src_size),
            RgbConv::Rgb24To16 => rgb24to16(src, dst, src_size),
            RgbConv::Rgb15To16 => rgb15to16(src, dst, src_size),
            RgbConv::Rgb16To15 => rgb16to15(src, dst, src_size),
            RgbConv::Rgb12To15 => rgb12to15(src, dst, src_size),
            RgbConv::Rgb32To15 => rgb32to15(src, dst, src_size),
            RgbConv::Rgb32To16 => rgb32to16(src, dst, src_size),
            RgbConv::Rgb15To32 => rgb15to32(src, dst, src_size),
            RgbConv::Rgb16To32 => rgb16to32(src, dst, src_size),
            RgbConv::Rgb12ToBgr12 => rgb12tobgr12(src, dst, src_size),
            RgbConv::Rgb15ToBgr15 => rgb15tobgr15(src, dst, src_size),
            RgbConv::Rgb16ToBgr15 => rgb16tobgr15(src, dst, src_size),
            RgbConv::Rgb24ToBgr15 => rgb24tobgr15(src, dst, src_size),
            RgbConv::Rgb32ToBgr15 => rgb32tobgr15(src, dst, src_size),
            RgbConv::Rgb15ToBgr16 => rgb15tobgr16(src, dst, src_size),
            RgbConv::Rgb16ToBgr16 => rgb16tobgr16(src, dst, src_size),
            RgbConv::Rgb24ToBgr16 => rgb24tobgr16(src, dst, src_size),
            RgbConv::Rgb32ToBgr16 => rgb32tobgr16(src, dst, src_size),
            RgbConv::Rgb15ToBgr24 => rgb15tobgr24(src, dst, src_size),
            RgbConv::Rgb16ToBgr24 => rgb16tobgr24(src, dst, src_size),
            RgbConv::Rgb15ToBgr32 => rgb15tobgr32(src, dst, src_size),
            RgbConv::Rgb16ToBgr32 => rgb16tobgr32(src, dst, src_size),
            RgbConv::X2Rgb10To48Nobswap => x2rgb10to16(src, dst, src_size, false, false, false),
            RgbConv::X2Rgb10To48Bswap => x2rgb10to16(src, dst, src_size, true, false, false),
            RgbConv::X2Rgb10To64Nobswap => x2rgb10to16(src, dst, src_size, false, false, true),
            RgbConv::X2Rgb10To64Bswap => x2rgb10to16(src, dst, src_size, true, false, true),
            RgbConv::X2Rgb10ToBgr48Nobswap => x2rgb10to16(src, dst, src_size, false, true, false),
            RgbConv::X2Rgb10ToBgr48Bswap => x2rgb10to16(src, dst, src_size, true, true, false),
            RgbConv::X2Rgb10ToBgr64Nobswap => x2rgb10to16(src, dst, src_size, false, true, true),
            RgbConv::X2Rgb10ToBgr64Bswap => x2rgb10to16(src, dst, src_size, true, true, true),
        }
    }
}

/// `isX2RGB` (swscale_unscaled.c).
fn is_x2rgb(f: i32) -> bool {
    matches!(f, crate::fmt::AV_PIX_FMT_X2RGB10LE | crate::fmt::AV_PIX_FMT_X2BGR10LE)
}

/// `isRGBA32` (swscale_unscaled.c).
fn is_rgba32(f: i32) -> bool {
    use rustmpeg_util::pixfmt as pf;
    matches!(
        f,
        pf::AV_PIX_FMT_ARGB | pf::AV_PIX_FMT_RGBA | pf::AV_PIX_FMT_BGRA | pf::AV_PIX_FMT_ABGR
    )
}

/// `isRGB48` (swscale_unscaled.c).
fn is_rgb48(f: i32) -> bool {
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;
    matches!(
        f,
        pf::AV_PIX_FMT_RGB48LE | pf::AV_PIX_FMT_RGB48BE | f8::AV_PIX_FMT_BGR48LE
            | f8::AV_PIX_FMT_BGR48BE
    )
}

/// `isRGBA64` (swscale_unscaled.c).
fn is_rgba64(f: i32) -> bool {
    use crate::fmt as f8;
    matches!(
        f,
        f8::AV_PIX_FMT_RGBA64LE | f8::AV_PIX_FMT_RGBA64BE | f8::AV_PIX_FMT_BGRA64LE
            | f8::AV_PIX_FMT_BGRA64BE
    )
}

/// `isRGBinInt` (swscale_internal.h).
fn is_rgb_in_int(f: i32) -> bool {
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;
    matches!(
        f,
        pf::AV_PIX_FMT_RGB48BE
            | pf::AV_PIX_FMT_RGB48LE
            | f8::AV_PIX_FMT_RGB32
            | f8::AV_PIX_FMT_RGB32_1
            | pf::AV_PIX_FMT_RGB24
            | f8::AV_PIX_FMT_RGB565BE
            | pf::AV_PIX_FMT_RGB565LE
            | f8::AV_PIX_FMT_RGB555BE
            | pf::AV_PIX_FMT_RGB555LE
            | f8::AV_PIX_FMT_RGB444BE
            | f8::AV_PIX_FMT_RGB444LE
            | f8::AV_PIX_FMT_RGB8
            | f8::AV_PIX_FMT_RGB4
            | f8::AV_PIX_FMT_RGB4_BYTE
            | f8::AV_PIX_FMT_RGBA64BE
            | f8::AV_PIX_FMT_RGBA64LE
            | pf::AV_PIX_FMT_MONOBLACK
            | pf::AV_PIX_FMT_MONOWHITE
    )
}

/// `ALT32_CORR` (swscale_internal.h): host-endian dependent (1 on LE).
const ALT32_CORR: i32 = 1;

/// `findRgbConvFn` (swscale_unscaled.c). Returns `None` both when upstream
/// would return NULL and for kernels that are not ported (documented limits).
pub fn find_rgb_conv(src_fmt: i32, dst_fmt: i32, bitexact: bool) -> Option<RgbConv> {
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;

    let src_id = f8::bits_per_pixel(src_fmt);
    let dst_id = f8::bits_per_pixel(dst_fmt);

    let mut conv: Option<RgbConv> = None;

    if is_rgba32(src_fmt) && is_rgba32(dst_fmt) {
        conv = match (src_fmt, dst_fmt) {
            (pf::AV_PIX_FMT_ABGR, pf::AV_PIX_FMT_RGBA)
            | (pf::AV_PIX_FMT_ARGB, pf::AV_PIX_FMT_BGRA)
            | (pf::AV_PIX_FMT_BGRA, pf::AV_PIX_FMT_ARGB)
            | (pf::AV_PIX_FMT_RGBA, pf::AV_PIX_FMT_ABGR) => Some(RgbConv::Shuffle3210),
            (pf::AV_PIX_FMT_ABGR, pf::AV_PIX_FMT_ARGB)
            | (pf::AV_PIX_FMT_ARGB, pf::AV_PIX_FMT_ABGR) => Some(RgbConv::Shuffle0321),
            (pf::AV_PIX_FMT_ABGR, pf::AV_PIX_FMT_BGRA)
            | (pf::AV_PIX_FMT_ARGB, pf::AV_PIX_FMT_RGBA) => Some(RgbConv::Shuffle1230),
            (pf::AV_PIX_FMT_BGRA, pf::AV_PIX_FMT_RGBA)
            | (pf::AV_PIX_FMT_RGBA, pf::AV_PIX_FMT_BGRA) => Some(RgbConv::Shuffle2103),
            (pf::AV_PIX_FMT_BGRA, pf::AV_PIX_FMT_ABGR)
            | (pf::AV_PIX_FMT_RGBA, pf::AV_PIX_FMT_ARGB) => Some(RgbConv::Shuffle3012),
            _ => None,
        };
    } else if is_rgb48(src_fmt) && is_rgb48(dst_fmt) {
        conv = match (src_fmt, dst_fmt) {
            (pf::AV_PIX_FMT_RGB48LE, f8::AV_PIX_FMT_BGR48LE)
            | (f8::AV_PIX_FMT_BGR48LE, pf::AV_PIX_FMT_RGB48LE)
            | (pf::AV_PIX_FMT_RGB48BE, f8::AV_PIX_FMT_BGR48BE)
            | (f8::AV_PIX_FMT_BGR48BE, pf::AV_PIX_FMT_RGB48BE) => Some(RgbConv::Rgb48ToBgr48Nobswap),
            (pf::AV_PIX_FMT_RGB48LE, f8::AV_PIX_FMT_BGR48BE)
            | (f8::AV_PIX_FMT_BGR48LE, pf::AV_PIX_FMT_RGB48BE)
            | (pf::AV_PIX_FMT_RGB48BE, f8::AV_PIX_FMT_BGR48LE)
            | (f8::AV_PIX_FMT_BGR48BE, pf::AV_PIX_FMT_RGB48LE) => Some(RgbConv::Rgb48ToBgr48Bswap),
            _ => None,
        };
    } else if is_rgb48(src_fmt) && is_rgba64(dst_fmt) {
        conv = match (src_fmt, dst_fmt) {
            (pf::AV_PIX_FMT_RGB48LE, f8::AV_PIX_FMT_BGRA64LE)
            | (f8::AV_PIX_FMT_BGR48LE, f8::AV_PIX_FMT_RGBA64LE)
            | (pf::AV_PIX_FMT_RGB48BE, f8::AV_PIX_FMT_BGRA64BE)
            | (f8::AV_PIX_FMT_BGR48BE, f8::AV_PIX_FMT_RGBA64BE) => Some(RgbConv::Rgb48ToBgr64Nobswap),
            (pf::AV_PIX_FMT_RGB48LE, f8::AV_PIX_FMT_BGRA64BE)
            | (f8::AV_PIX_FMT_BGR48LE, f8::AV_PIX_FMT_RGBA64BE)
            | (pf::AV_PIX_FMT_RGB48BE, f8::AV_PIX_FMT_BGRA64LE)
            | (f8::AV_PIX_FMT_BGR48BE, f8::AV_PIX_FMT_RGBA64LE) => Some(RgbConv::Rgb48ToBgr64Bswap),
            (pf::AV_PIX_FMT_RGB48LE, f8::AV_PIX_FMT_RGBA64LE)
            | (f8::AV_PIX_FMT_BGR48LE, f8::AV_PIX_FMT_BGRA64LE)
            | (pf::AV_PIX_FMT_RGB48BE, f8::AV_PIX_FMT_RGBA64BE)
            | (f8::AV_PIX_FMT_BGR48BE, f8::AV_PIX_FMT_BGRA64BE) => Some(RgbConv::Rgb48To64Nobswap),
            (pf::AV_PIX_FMT_RGB48LE, f8::AV_PIX_FMT_RGBA64BE)
            | (f8::AV_PIX_FMT_BGR48LE, f8::AV_PIX_FMT_BGRA64BE)
            | (pf::AV_PIX_FMT_RGB48BE, f8::AV_PIX_FMT_RGBA64LE)
            | (f8::AV_PIX_FMT_BGR48BE, f8::AV_PIX_FMT_BGRA64LE) => Some(RgbConv::Rgb48To64Bswap),
            _ => None,
        };
    } else if is_rgba64(src_fmt) && is_rgb48(dst_fmt) {
        conv = match (src_fmt, dst_fmt) {
            (f8::AV_PIX_FMT_RGBA64LE, f8::AV_PIX_FMT_BGR48LE)
            | (f8::AV_PIX_FMT_BGRA64LE, pf::AV_PIX_FMT_RGB48LE)
            | (f8::AV_PIX_FMT_RGBA64BE, f8::AV_PIX_FMT_BGR48BE)
            | (f8::AV_PIX_FMT_BGRA64BE, pf::AV_PIX_FMT_RGB48BE) => Some(RgbConv::Rgb64ToBgr48Nobswap),
            (f8::AV_PIX_FMT_RGBA64LE, f8::AV_PIX_FMT_BGR48BE)
            | (f8::AV_PIX_FMT_BGRA64LE, pf::AV_PIX_FMT_RGB48BE)
            | (f8::AV_PIX_FMT_RGBA64BE, f8::AV_PIX_FMT_BGR48LE)
            | (f8::AV_PIX_FMT_BGRA64BE, pf::AV_PIX_FMT_RGB48LE) => Some(RgbConv::Rgb64ToBgr48Bswap),
            (f8::AV_PIX_FMT_RGBA64LE, pf::AV_PIX_FMT_RGB48LE)
            | (f8::AV_PIX_FMT_BGRA64LE, f8::AV_PIX_FMT_BGR48LE)
            | (f8::AV_PIX_FMT_RGBA64BE, pf::AV_PIX_FMT_RGB48BE)
            | (f8::AV_PIX_FMT_BGRA64BE, f8::AV_PIX_FMT_BGR48BE) => Some(RgbConv::Rgb64To48Nobswap),
            (f8::AV_PIX_FMT_RGBA64LE, pf::AV_PIX_FMT_RGB48BE)
            | (f8::AV_PIX_FMT_BGRA64LE, f8::AV_PIX_FMT_BGR48BE)
            | (f8::AV_PIX_FMT_RGBA64BE, pf::AV_PIX_FMT_RGB48LE)
            | (f8::AV_PIX_FMT_BGRA64BE, f8::AV_PIX_FMT_BGR48LE) => Some(RgbConv::Rgb64To48Bswap),
            _ => None,
        };
    } else if is_x2rgb(src_fmt) && is_rgb48(dst_fmt) {
        conv = match (src_fmt, dst_fmt) {
            (f8::AV_PIX_FMT_X2RGB10LE, pf::AV_PIX_FMT_RGB48LE)
            | (f8::AV_PIX_FMT_X2BGR10LE, f8::AV_PIX_FMT_BGR48LE) => Some(RgbConv::X2Rgb10To48Nobswap),
            (f8::AV_PIX_FMT_X2RGB10LE, pf::AV_PIX_FMT_RGB48BE)
            | (f8::AV_PIX_FMT_X2BGR10LE, f8::AV_PIX_FMT_BGR48BE) => Some(RgbConv::X2Rgb10To48Bswap),
            (f8::AV_PIX_FMT_X2RGB10LE, f8::AV_PIX_FMT_BGR48LE)
            | (f8::AV_PIX_FMT_X2BGR10LE, pf::AV_PIX_FMT_RGB48LE) => {
                Some(RgbConv::X2Rgb10ToBgr48Nobswap)
            }
            (f8::AV_PIX_FMT_X2RGB10LE, f8::AV_PIX_FMT_BGR48BE)
            | (f8::AV_PIX_FMT_X2BGR10LE, pf::AV_PIX_FMT_RGB48BE) => {
                Some(RgbConv::X2Rgb10ToBgr48Bswap)
            }
            _ => None,
        };
    } else if is_x2rgb(src_fmt) && is_rgba64(dst_fmt) {
        conv = match (src_fmt, dst_fmt) {
            (f8::AV_PIX_FMT_X2RGB10LE, f8::AV_PIX_FMT_RGBA64LE)
            | (f8::AV_PIX_FMT_X2BGR10LE, f8::AV_PIX_FMT_BGRA64LE) => Some(RgbConv::X2Rgb10To64Nobswap),
            (f8::AV_PIX_FMT_X2RGB10LE, f8::AV_PIX_FMT_RGBA64BE)
            | (f8::AV_PIX_FMT_X2BGR10LE, f8::AV_PIX_FMT_BGRA64BE) => Some(RgbConv::X2Rgb10To64Bswap),
            (f8::AV_PIX_FMT_X2RGB10LE, f8::AV_PIX_FMT_BGRA64LE)
            | (f8::AV_PIX_FMT_X2BGR10LE, f8::AV_PIX_FMT_RGBA64LE) => {
                Some(RgbConv::X2Rgb10ToBgr64Nobswap)
            }
            (f8::AV_PIX_FMT_X2RGB10LE, f8::AV_PIX_FMT_BGRA64BE)
            | (f8::AV_PIX_FMT_X2BGR10LE, f8::AV_PIX_FMT_RGBA64BE) => {
                Some(RgbConv::X2Rgb10ToBgr64Bswap)
            }
            _ => None,
        };
    } else if (is_bgr_in_int(src_fmt) && is_bgr_in_int(dst_fmt))
        || (is_rgb_in_int(src_fmt) && is_rgb_in_int(dst_fmt))
    {
        conv = match (src_id, dst_id) {
            (12, 15) => Some(RgbConv::Rgb12To15),
            (16, 15) => Some(RgbConv::Rgb16To15),
            (24, 15) => Some(RgbConv::Rgb24To15),
            (32, 15) => Some(RgbConv::Rgb32To15),
            (15, 16) => Some(RgbConv::Rgb15To16),
            (24, 16) => Some(RgbConv::Rgb24To16),
            (32, 16) => Some(RgbConv::Rgb32To16),
            (15, 24) => Some(RgbConv::Rgb15To24),
            (16, 24) => Some(RgbConv::Rgb16To24),
            (32, 24) => Some(RgbConv::Rgb32To24),
            (15, 32) => Some(RgbConv::Rgb15To32),
            (16, 32) => Some(RgbConv::Rgb16To32),
            (24, 32) => Some(RgbConv::Rgb24To32),
            _ => None,
        };
    } else if (is_bgr_in_int(src_fmt) && is_rgb_in_int(dst_fmt))
        || (is_rgb_in_int(src_fmt) && is_bgr_in_int(dst_fmt))
    {
        conv = match (src_id, dst_id) {
            (12, 12) => Some(RgbConv::Rgb12ToBgr12),
            (15, 15) => Some(RgbConv::Rgb15ToBgr15),
            (16, 15) => Some(RgbConv::Rgb16ToBgr15),
            (24, 15) => Some(RgbConv::Rgb24ToBgr15),
            (32, 15) => Some(RgbConv::Rgb32ToBgr15),
            (15, 16) => Some(RgbConv::Rgb15ToBgr16),
            (16, 16) => Some(RgbConv::Rgb16ToBgr16),
            (24, 16) => Some(RgbConv::Rgb24ToBgr16),
            (32, 16) => Some(RgbConv::Rgb32ToBgr16),
            (15, 24) => Some(RgbConv::Rgb15ToBgr24),
            (16, 24) => Some(RgbConv::Rgb16ToBgr24),
            (24, 24) => Some(RgbConv::Rgb24ToBgr24),
            (32, 24) => Some(RgbConv::Rgb32ToBgr24),
            (15, 32) => Some(RgbConv::Rgb15ToBgr32),
            (16, 32) => Some(RgbConv::Rgb16ToBgr32),
            (24, 32) => Some(RgbConv::Rgb24ToBgr32),
            _ => None,
        };
    }

    if (dst_fmt == f8::AV_PIX_FMT_RGB32_1 || dst_fmt == f8::AV_PIX_FMT_BGR32_1)
        && !is_rgba32(src_fmt)
        && ALT32_CORR < 0
    {
        return None;
    }
    if bitexact
        && (dst_fmt == f8::AV_PIX_FMT_RGB32 || dst_fmt == f8::AV_PIX_FMT_BGR32)
        && !is_rgba32(src_fmt)
        && ALT32_CORR > 0
    {
        return None;
    }
    conv
}

/// `isBGRinInt` (swscale_internal.h).
fn is_bgr_in_int(f: i32) -> bool {
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;
    matches!(
        f,
        f8::AV_PIX_FMT_BGR48BE
            | f8::AV_PIX_FMT_BGR48LE
            | f8::AV_PIX_FMT_BGR32
            | f8::AV_PIX_FMT_BGR32_1
            | pf::AV_PIX_FMT_BGR24
            | f8::AV_PIX_FMT_BGR565BE
            | f8::AV_PIX_FMT_BGR565LE
            | f8::AV_PIX_FMT_BGR555BE
            | f8::AV_PIX_FMT_BGR555LE
            | f8::AV_PIX_FMT_BGR444BE
            | f8::AV_PIX_FMT_BGR444LE
            | f8::AV_PIX_FMT_BGR8
            | f8::AV_PIX_FMT_BGR4
            | f8::AV_PIX_FMT_BGR4_BYTE
            | f8::AV_PIX_FMT_BGRA64BE
            | f8::AV_PIX_FMT_BGRA64LE
            | pf::AV_PIX_FMT_MONOBLACK
            | pf::AV_PIX_FMT_MONOWHITE
    )
}

/// `gbr16ptopacked16` (swscale_unscaled.c): planar 16-bit RGB(A) to packed
/// 16-bit RGB(A).
#[allow(clippy::too_many_arguments)]
fn gbr16ptopacked16(
    src: [&[u8]; 4],
    src_stride: [i32; 4],
    dst: &mut [u8],
    dst_stride: i32,
    src_slice_h: i32,
    alpha: bool,
    swap: i32,
    bpp: i32,
    width: i32,
) {
    let src_alpha = !src[3].is_empty();
    let scale_high = 16 - bpp;
    let scale_low = (bpp - 8) * 2;
    let conv = |v: u16| -> u16 {
        match swap {
            3 => {
                let c = bswap16(v) as u32;
                bswap16(((c << scale_high) | (c >> scale_low)) as u16)
            }
            2 => bswap16((((v as u32) << scale_high) | ((v as u32) >> scale_low)) as u16),
            1 => {
                let c = bswap16(v) as u32;
                ((c << scale_high) | (c >> scale_low)) as u16
            }
            _ => (((v as u32) << scale_high) | ((v as u32) >> scale_low)) as u16,
        }
    };
    for h in 0..src_slice_h as usize {
        let mut d = h * dst_stride as usize;
        for x in 0..width as usize {
            for p in 0..3 {
                let v = native_u16(src[p], h * src_stride[p] as usize + 2 * x);
                put_native_u16(dst, d, conv(v));
                d += 2;
            }
            if alpha && !src_alpha {
                put_native_u16(dst, d, 0xffff);
                d += 2;
            } else if alpha && src_alpha {
                let v = native_u16(src[3], h * src_stride[3] as usize + 2 * x);
                put_native_u16(dst, d, conv(v));
                d += 2;
            }
        }
    }
}

/// `packed16togbra16` (swscale_unscaled.c): packed 16-bit RGB(A) to planar
/// 16-bit RGB(A).
#[allow(clippy::too_many_arguments)]
fn packed16togbra16(
    src: &[u8],
    src_stride: i32,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    src_slice_h: i32,
    src_alpha: bool,
    swap: i32,
    shift: i32,
    width: i32,
) {
    let dst_alpha = !dst[3].is_empty();
    let conv = |v: u16| -> u16 {
        match swap {
            3 => bswap16(bswap16(v) >> shift),
            2 => bswap16(v >> shift),
            1 => bswap16(v) >> shift,
            _ => v >> shift,
        }
    };
    let alpha_fill = match swap {
        3 | 2 => bswap16(0xffff >> shift),
        _ => 0xffff >> shift,
    };
    for h in 0..src_slice_h as usize {
        let srow = &src[h * src_stride as usize..];
        let mut si = 0usize;
        for x in 0..width as usize {
            let v0 = native_u16(srow, 2 * si);
            let v1 = native_u16(srow, 2 * si + 2);
            let v2 = native_u16(srow, 2 * si + 4);
            si += 3;
            let v3 = if src_alpha {
                let t = native_u16(srow, 2 * si);
                si += 1;
                t
            } else {
                0
            };
            let d0 = h * dst_stride[0] as usize + 2 * x;
            let d1 = h * dst_stride[1] as usize + 2 * x;
            let d2 = h * dst_stride[2] as usize + 2 * x;
            put_native_u16(dst[0], d0, conv(v0));
            put_native_u16(dst[1], d1, conv(v1));
            put_native_u16(dst[2], d2, conv(v2));
            if dst_alpha {
                let d3 = h * dst_stride[3] as usize + 2 * x;
                let a = if src_alpha { conv(v3) } else { alpha_fill };
                put_native_u16(dst[3], d3, a);
            }
        }
    }
}

/// `packedtogbr24p` (swscale_unscaled.c).
#[allow(clippy::too_many_arguments)]
fn packedtogbr24p(
    src: &[u8],
    src_stride: i32,
    dst: [&mut [u8]; 3],
    dst_stride: [i32; 3],
    src_slice_h: i32,
    alpha_first: bool,
    inc_size: usize,
    width: i32,
) {
    let [d0, d1, d2] = dst;
    for h in 0..src_slice_h as usize {
        let base = h * src_stride as usize + usize::from(alpha_first);
        let o0 = h * dst_stride[0] as usize;
        let o1 = h * dst_stride[1] as usize;
        let o2 = h * dst_stride[2] as usize;
        for x in 0..width as usize {
            let o = base + x * inc_size;
            d0[o0 + x] = src[o];
            d1[o1 + x] = src[o + 1];
            d2[o2 + x] = src[o + 2];
        }
    }
}

/// `rgbToPlanarRgbWrapper` (swscale_unscaled.c): packed byte RGB -> GBRP.
pub fn rgb_to_planar_rgb(
    src: &PlaneSet,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    width: i32,
    src_slice_h: i32,
    src_fmt: i32,
) {
    use rustmpeg_util::pixfmt as pf;
    let [d0, d1, d2, _d3] = dst;
    match src_fmt {
        pf::AV_PIX_FMT_RGB24 => packedtogbr24p(
            src.data[0],
            src.stride[0],
            [&mut *d2, &mut *d0, &mut *d1],
            [dst_stride[2], dst_stride[0], dst_stride[1]],
            src_slice_h,
            false,
            3,
            width,
        ),
        pf::AV_PIX_FMT_BGR24 => packedtogbr24p(
            src.data[0],
            src.stride[0],
            [&mut *d1, &mut *d0, &mut *d2],
            [dst_stride[1], dst_stride[0], dst_stride[2]],
            src_slice_h,
            false,
            3,
            width,
        ),
        pf::AV_PIX_FMT_ARGB => packedtogbr24p(
            src.data[0],
            src.stride[0],
            [&mut *d2, &mut *d0, &mut *d1],
            [dst_stride[2], dst_stride[0], dst_stride[1]],
            src_slice_h,
            true,
            4,
            width,
        ),
        pf::AV_PIX_FMT_RGBA => packedtogbr24p(
            src.data[0],
            src.stride[0],
            [&mut *d2, &mut *d0, &mut *d1],
            [dst_stride[2], dst_stride[0], dst_stride[1]],
            src_slice_h,
            false,
            4,
            width,
        ),
        pf::AV_PIX_FMT_ABGR => packedtogbr24p(
            src.data[0],
            src.stride[0],
            [&mut *d1, &mut *d0, &mut *d2],
            [dst_stride[1], dst_stride[0], dst_stride[2]],
            src_slice_h,
            true,
            4,
            width,
        ),
        pf::AV_PIX_FMT_BGRA => packedtogbr24p(
            src.data[0],
            src.stride[0],
            [&mut *d1, &mut *d0, &mut *d2],
            [dst_stride[1], dst_stride[0], dst_stride[2]],
            src_slice_h,
            false,
            4,
            width,
        ),
        _ => {}
    }
}

/// `packed24togbrap` (swscale_unscaled.c).
fn packed24togbrap(
    src: &[u8],
    src_stride: i32,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    src_slice_h: i32,
    width: i32,
) {
    let [d0, d1, d2, d3] = dst;
    for h in 0..src_slice_h as usize {
        let s = h * src_stride as usize;
        let o0 = h * dst_stride[0] as usize;
        let o1 = h * dst_stride[1] as usize;
        let o2 = h * dst_stride[2] as usize;
        let o3 = h * dst_stride[3] as usize;
        for x in 0..width as usize {
            d0[o0 + x] = src[s + 3 * x];
            d1[o1 + x] = src[s + 3 * x + 1];
            d2[o2 + x] = src[s + 3 * x + 2];
            d3[o3 + x] = 0xff;
        }
    }
}

/// `packed32togbrap` (swscale_unscaled.c).
fn packed32togbrap(
    src: &[u8],
    src_stride: i32,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    src_slice_h: i32,
    alpha_first: bool,
    width: i32,
) {
    let [d0, d1, d2, d3] = dst;
    for h in 0..src_slice_h as usize {
        let s = h * src_stride as usize;
        let o0 = h * dst_stride[0] as usize;
        let o1 = h * dst_stride[1] as usize;
        let o2 = h * dst_stride[2] as usize;
        let o3 = h * dst_stride[3] as usize;
        for x in 0..width as usize {
            if alpha_first {
                d0[o0 + x] = src[s + 4 * x + 1];
                d1[o1 + x] = src[s + 4 * x + 2];
                d2[o2 + x] = src[s + 4 * x + 3];
                d3[o3 + x] = src[s + 4 * x];
            } else {
                d0[o0 + x] = src[s + 4 * x];
                d1[o1 + x] = src[s + 4 * x + 1];
                d2[o2 + x] = src[s + 4 * x + 2];
                d3[o3 + x] = src[s + 4 * x + 3];
            }
        }
    }
}

/// `rgbToRgbWrapper` (swscale_unscaled.c) for forward strides, including the
/// `ALT32_CORR` pointer adjustments and the first-pixel fixup of the `*_1`
/// RGB32 formats.
#[allow(clippy::too_many_arguments)]
pub fn rgb_to_rgb(
    src: &PlaneSet,
    dst0: &mut [u8],
    dst_stride0: i32,
    src_fmt: i32,
    dst_fmt: i32,
    src_w: i32,
    src_h: i32,
    conv: RgbConv,
) {
    use crate::fmt as f8;
    let src_bpp = crate::fmt::desc(src_fmt).map_or(1, |d| d.comp[0].step as usize);
    let dst_bpp = crate::fmt::desc(dst_fmt).map_or(1, |d| d.comp[0].step as usize);
    let src_bswap = src_bpp == 2 && crate::fmt::is_be(src_fmt);
    let dst_bswap = dst_bpp == 2 && crate::fmt::is_be(dst_fmt);
    let src_stride = src.stride[0];
    let alt32_corr = ALT32_CORR as usize;

    let alt32_src = (src_fmt == f8::AV_PIX_FMT_RGB32_1 || src_fmt == f8::AV_PIX_FMT_BGR32_1)
        && !is_rgba32(dst_fmt);
    let alt32_dst = (dst_fmt == f8::AV_PIX_FMT_RGB32_1 || dst_fmt == f8::AV_PIX_FMT_BGR32_1)
        && !is_rgba32(src_fmt);

    let src_off = if alt32_src { alt32_corr } else { 0 };
    let dst_off = if alt32_dst { alt32_corr } else { 0 };
    if alt32_dst {
        // First byte of each destination row is set to 255; the conversion
        // then writes one byte later.
        for i in 0..src_h as usize {
            dst0[dst_stride0 as usize * i] = 255;
        }
    }
    // Upstream: dstStride[0] > 0 ? src_h - 1 : 0 (forward strides only here).
    let row_ending_plane: i64 = if alt32_dst { src_h as i64 - 1 } else { -1 };

    let s = &src.data[0][src_off.min(src.data[0].len())..];
    let d0 = &mut dst0[dst_off..];

    if dst_stride0 as i64 * src_bpp as i64 == src_stride as i64 * dst_bpp as i64
        && src_stride > 0
        && src_stride as usize % src_bpp == 0
        && !dst_bswap
        && !src_bswap
    {
        let last_row = src_h as i64 - 1;
        let src_size = (src_h as usize - 1) * src_stride as usize + src_w as usize * src_bpp;
        let cut = if last_row == row_ending_plane { src_bpp } else { 0 };
        let padded = pad_to(s, src_size);
        conv.run(&padded, d0, src_size - cut);
        if cut > 0 {
            let dst_pos = last_row as usize * dst_stride0 as usize
                + (src_w as usize - 1) * 4
                - alt32_corr;
            rgb_pixel_to_alt32(conv, &padded[src_size - cut..], &mut d0[dst_pos..], src_bpp);
        }
    } else {
        for i in 0..src_h as usize {
            let srow = &s[i * src_stride as usize..];
            let drow = &mut d0[i * dst_stride0 as usize..];
            let conv_w = src_w - i32::from((i as i64) == row_ending_plane);
            let mut swapped: Vec<u8> = Vec::new();
            let row: &[u8] = if src_bswap {
                // Upstream only swaps src_w samples, not the whole row.
                swapped.resize(src_w as usize * 2, 0);
                for j in 0..src_w as usize {
                    put_native_u16(&mut swapped, 2 * j, bswap16(native_u16(srow, 2 * j)));
                }
                &swapped
            } else {
                srow
            };
            let row = pad_to(row, conv_w as usize * src_bpp);
            conv.run(&row, drow, conv_w as usize * src_bpp);
            if conv_w < src_w {
                let dst_pos = conv_w as usize * 4 - alt32_corr;
                rgb_pixel_to_alt32(
                    conv,
                    &row[conv_w as usize * src_bpp..],
                    &mut drow[dst_pos..],
                    src_bpp,
                );
            }
            if dst_bswap {
                for j in 0..src_w as usize {
                    put_native_u16(drow, 2 * j, bswap16(native_u16(drow, 2 * j)));
                }
            }
        }
    }
}

/// Upstream reads up to a pixel past the visible data through buffer padding.
/// Return a zero-padded copy when `data` is shorter than `needed` so the
/// kernels stay in bounds; the padded bytes are always masked out upstream.
fn pad_to(data: &[u8], needed: usize) -> std::borrow::Cow<'_, [u8]> {
    if data.len() >= needed {
        std::borrow::Cow::Borrowed(data)
    } else {
        let mut v = data.to_vec();
        v.resize(needed + 4, 0);
        std::borrow::Cow::Owned(v)
    }
}

/// `rgb_pixel_to_alt32` (swscale_unscaled.c).
fn rgb_pixel_to_alt32(conv: RgbConv, src: &[u8], dst: &mut [u8], src_bpp: usize) {
    let mut pixel = [0u8; 4];
    conv.run(src, &mut pixel, src_bpp);
    let v = u32::from_le_bytes(pixel);
    dst[..4].copy_from_slice(&((v << 8) | 0xFF).to_le_bytes());
}

/// `rgbToPlanarRgbaWrapper` (swscale_unscaled.c): packed byte RGB(A) -> GBRAP.
pub fn rgb_to_planar_rgba(
    src: &PlaneSet,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    width: i32,
    src_slice_h: i32,
    src_fmt: i32,
) {
    use rustmpeg_util::pixfmt as pf;
    let [d0, d1, d2, d3] = dst;
    match src_fmt {
        pf::AV_PIX_FMT_RGB24 => {
            packed24togbrap(src.data[0], src.stride[0], [&mut *d2, &mut *d0, &mut *d1, &mut *d3], [dst_stride[2], dst_stride[0], dst_stride[1], dst_stride[3]], src_slice_h, width)
        }
        pf::AV_PIX_FMT_BGR24 => {
            packed24togbrap(src.data[0], src.stride[0], [&mut *d1, &mut *d0, &mut *d2, &mut *d3], [dst_stride[1], dst_stride[0], dst_stride[2], dst_stride[3]], src_slice_h, width)
        }
        pf::AV_PIX_FMT_ARGB => packed32togbrap(
            src.data[0], src.stride[0], [&mut *d2, &mut *d0, &mut *d1, &mut *d3], [dst_stride[2], dst_stride[0], dst_stride[1], dst_stride[3]], src_slice_h, true, width,
        ),
        pf::AV_PIX_FMT_RGBA => packed32togbrap(
            src.data[0], src.stride[0], [&mut *d2, &mut *d0, &mut *d1, &mut *d3], [dst_stride[2], dst_stride[0], dst_stride[1], dst_stride[3]], src_slice_h, false, width,
        ),
        pf::AV_PIX_FMT_ABGR => packed32togbrap(
            src.data[0], src.stride[0], [&mut *d1, &mut *d0, &mut *d2, &mut *d3], [dst_stride[1], dst_stride[0], dst_stride[2], dst_stride[3]], src_slice_h, true, width,
        ),
        pf::AV_PIX_FMT_BGRA => packed32togbrap(
            src.data[0], src.stride[0], [&mut *d1, &mut *d0, &mut *d2, &mut *d3], [dst_stride[1], dst_stride[0], dst_stride[2], dst_stride[3]], src_slice_h, false, width,
        ),
        _ => {}
    }
}

/// `planarRgb16ToRgb16Wrapper` (swscale_unscaled.c): planar 16-bit RGB(A) to
/// packed 16-bit RGB(A).
pub fn planar_rgb16_to_rgb16(
    src: &PlaneSet,
    dst0: &mut [u8],
    dst_stride0: i32,
    width: i32,
    src_slice_h: i32,
    src_fmt: i32,
    dst_fmt: i32,
) {
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;
    let src_format = f8::desc(src_fmt).expect("src desc");
    let bps = src_format.comp[0].depth;
    let mut swap = 0;
    if f8::is_be(src_fmt) {
        swap += 1;
    }
    if f8::is_be(dst_fmt) {
        swap += 2;
    }
    let s102 = [src.data[1], src.data[0], src.data[2], src.data[3]];
    let st102 = [
        src.stride[1],
        src.stride[0],
        src.stride[2],
        src.stride[3],
    ];
    let s201 = [src.data[2], src.data[0], src.data[1], src.data[3]];
    let st201 = [
        src.stride[2],
        src.stride[0],
        src.stride[1],
        src.stride[3],
    ];
    match dst_fmt {
        f8::AV_PIX_FMT_BGR48LE | f8::AV_PIX_FMT_BGR48BE => gbr16ptopacked16(
            s102, st102, dst0, dst_stride0, src_slice_h, false, swap, bps, width,
        ),
        pf::AV_PIX_FMT_RGB48LE | pf::AV_PIX_FMT_RGB48BE => gbr16ptopacked16(
            s201, st201, dst0, dst_stride0, src_slice_h, false, swap, bps, width,
        ),
        f8::AV_PIX_FMT_RGBA64LE | f8::AV_PIX_FMT_RGBA64BE => gbr16ptopacked16(
            s201, st201, dst0, dst_stride0, src_slice_h, true, swap, bps, width,
        ),
        f8::AV_PIX_FMT_BGRA64LE | f8::AV_PIX_FMT_BGRA64BE => gbr16ptopacked16(
            s102, st102, dst0, dst_stride0, src_slice_h, true, swap, bps, width,
        ),
        f8::AV_PIX_FMT_X2RGB10LE => gbr16ptopacked30(
            s201,
            st201,
            dst0,
            dst_stride0,
            src_slice_h,
            swap,
            bps + src_format.comp[0].shift - 10,
            width,
        ),
        f8::AV_PIX_FMT_X2BGR10LE => gbr16ptopacked30(
            s102,
            st102,
            dst0,
            dst_stride0,
            src_slice_h,
            swap,
            bps + src_format.comp[0].shift - 10,
            width,
        ),
        _ => {}
    }
}

/// `Rgb16ToPlanarRgb16Wrapper` (swscale_unscaled.c): packed 16-bit RGB(A) to
/// planar 16-bit RGB(A).
pub fn rgb16_to_planar_rgb16(
    src: &PlaneSet,
    dst: [&mut [u8]; 4],
    dst_stride: [i32; 4],
    width: i32,
    src_slice_h: i32,
    src_fmt: i32,
    dst_fmt: i32,
) {
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;
    let src_format = f8::desc(src_fmt).expect("src desc");
    let dst_format = f8::desc(dst_fmt).expect("dst desc");
    let bpc = dst_format.comp[0].depth;
    let shift = dst_format.comp[0].shift;
    let alpha = src_format.flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_ALPHA != 0;
    let mut swap = 0;
    if f8::is_be(src_fmt) {
        swap += 1;
    }
    if f8::is_be(dst_fmt) {
        swap += 2;
    }
    let [d0, d1, d2, d3] = dst;
    match src_fmt {
        pf::AV_PIX_FMT_RGB48LE
        | pf::AV_PIX_FMT_RGB48BE
        | f8::AV_PIX_FMT_RGBA64LE
        | f8::AV_PIX_FMT_RGBA64BE => packed16togbra16(
            src.data[0],
            src.stride[0],
            [&mut *d2, &mut *d0, &mut *d1, &mut *d3],
            [dst_stride[2], dst_stride[0], dst_stride[1], dst_stride[3]],
            src_slice_h,
            alpha,
            swap,
            16 - bpc,
            width,
        ),
        f8::AV_PIX_FMT_BGR48LE
        | f8::AV_PIX_FMT_BGR48BE
        | f8::AV_PIX_FMT_BGRA64LE
        | f8::AV_PIX_FMT_BGRA64BE => packed16togbra16(
            src.data[0],
            src.stride[0],
            [&mut *d1, &mut *d0, &mut *d2, &mut *d3],
            [dst_stride[1], dst_stride[0], dst_stride[2], dst_stride[3]],
            src_slice_h,
            alpha,
            swap,
            16 - bpc,
            width,
        ),
        f8::AV_PIX_FMT_X2RGB10LE => packed30togbra10(
            src.data[0],
            src.stride[0],
            [&mut *d2, &mut *d0, &mut *d1, &mut *d3],
            [dst_stride[2], dst_stride[0], dst_stride[1], dst_stride[3]],
            src_slice_h,
            swap,
            bpc,
            shift,
            width,
        ),
        f8::AV_PIX_FMT_X2BGR10LE => packed30togbra10(
            src.data[0],
            src.stride[0],
            [&mut *d1, &mut *d0, &mut *d2, &mut *d3],
            [dst_stride[1], dst_stride[0], dst_stride[2], dst_stride[3]],
            src_slice_h,
            swap,
            bpc,
            shift,
            width,
        ),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fmt as f8;
    use rustmpeg_util::pixfmt as pf;

    const RGB555LE: i32 = 39; // AV_PIX_FMT_RGB555LE

    /// Every `(src, dst)` pair of upstream's `findRgbConvFn` switches maps to
    /// the ported kernel. Pairs the CLI oracle cannot reach (dithered
    /// 24/32 -> 15/16 conversions never run the unscaled wrapper) are still
    /// checked here.
    #[test]
    fn rgb_conv_dispatch_table() {
        let cases: &[(i32, i32, RgbConv)] = &[
            // same class (RGB -> RGB or BGR -> BGR)
            (f8::AV_PIX_FMT_RGB444LE, RGB555LE, RgbConv::Rgb12To15),
            (pf::AV_PIX_FMT_RGB565LE, RGB555LE, RgbConv::Rgb16To15),
            (pf::AV_PIX_FMT_RGB24, RGB555LE, RgbConv::Rgb24To15),
            (f8::AV_PIX_FMT_RGB32_1, RGB555LE, RgbConv::Rgb32To15),
            (RGB555LE, pf::AV_PIX_FMT_RGB565LE, RgbConv::Rgb15To16),
            (pf::AV_PIX_FMT_RGB24, pf::AV_PIX_FMT_RGB565LE, RgbConv::Rgb24To16),
            (f8::AV_PIX_FMT_RGB32_1, pf::AV_PIX_FMT_RGB565LE, RgbConv::Rgb32To16),
            (RGB555LE, pf::AV_PIX_FMT_RGB24, RgbConv::Rgb15To24),
            (pf::AV_PIX_FMT_RGB565LE, pf::AV_PIX_FMT_RGB24, RgbConv::Rgb16To24),
            (f8::AV_PIX_FMT_RGB32_1, pf::AV_PIX_FMT_RGB24, RgbConv::Rgb32To24),
            (RGB555LE, f8::AV_PIX_FMT_RGB32_1, RgbConv::Rgb15To32),
            (pf::AV_PIX_FMT_RGB565LE, f8::AV_PIX_FMT_RGB32_1, RgbConv::Rgb16To32),
            (pf::AV_PIX_FMT_RGB24, f8::AV_PIX_FMT_RGB32_1, RgbConv::Rgb24To32),
            // cross class (RGB <-> BGR)
            (f8::AV_PIX_FMT_RGB444LE, f8::AV_PIX_FMT_BGR444LE, RgbConv::Rgb12ToBgr12),
            (RGB555LE, f8::AV_PIX_FMT_BGR555LE, RgbConv::Rgb15ToBgr15),
            (pf::AV_PIX_FMT_RGB565LE, f8::AV_PIX_FMT_BGR555LE, RgbConv::Rgb16ToBgr15),
            (pf::AV_PIX_FMT_RGB24, f8::AV_PIX_FMT_BGR555LE, RgbConv::Rgb24ToBgr15),
            (f8::AV_PIX_FMT_RGB32_1, f8::AV_PIX_FMT_BGR555LE, RgbConv::Rgb32ToBgr15),
            (RGB555LE, pf::AV_PIX_FMT_BGR565LE, RgbConv::Rgb15ToBgr16),
            (pf::AV_PIX_FMT_RGB565LE, pf::AV_PIX_FMT_BGR565LE, RgbConv::Rgb16ToBgr16),
            (pf::AV_PIX_FMT_RGB24, pf::AV_PIX_FMT_BGR565LE, RgbConv::Rgb24ToBgr16),
            (f8::AV_PIX_FMT_RGB32_1, pf::AV_PIX_FMT_BGR565LE, RgbConv::Rgb32ToBgr16),
            (RGB555LE, pf::AV_PIX_FMT_BGR24, RgbConv::Rgb15ToBgr24),
            (pf::AV_PIX_FMT_RGB565LE, pf::AV_PIX_FMT_BGR24, RgbConv::Rgb16ToBgr24),
            (pf::AV_PIX_FMT_RGB24, pf::AV_PIX_FMT_BGR24, RgbConv::Rgb24ToBgr24),
            (f8::AV_PIX_FMT_RGB32_1, pf::AV_PIX_FMT_BGR24, RgbConv::Rgb32ToBgr24),
            (RGB555LE, f8::AV_PIX_FMT_RGB32, RgbConv::Rgb15To32),
            (pf::AV_PIX_FMT_RGB565LE, f8::AV_PIX_FMT_RGB32, RgbConv::Rgb16To32),
            (pf::AV_PIX_FMT_RGB24, f8::AV_PIX_FMT_RGB32, RgbConv::Rgb24To32),
            (RGB555LE, f8::AV_PIX_FMT_BGR32, RgbConv::Rgb15ToBgr32),
            (pf::AV_PIX_FMT_RGB565LE, f8::AV_PIX_FMT_BGR32, RgbConv::Rgb16ToBgr32),
            (pf::AV_PIX_FMT_RGB24, f8::AV_PIX_FMT_BGR32, RgbConv::Rgb24ToBgr32),
        ];
        for &(s, d, want) in cases {
            assert_eq!(find_rgb_conv(s, d, false), Some(want), "src {s} dst {d}");
        }
    }
}
