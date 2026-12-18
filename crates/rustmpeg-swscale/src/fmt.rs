//! Pixel-format predicates and local format constants.
//!
//! The predicates are literal ports of `libswscale/swscale_internal.h`
//! (`isYUV`, `isPlanarYUV`, `isGray`, `isAnyRGB`, `isALPHA`, `isPacked`,
//! `isPlanar`, `is16BPS`, `isNBPS`, ...) built on the upstream pixel-format
//! descriptors already present in `rustmpeg-util`.

use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::*;

// Format ids used by this crate that rustmpeg-util does not name.
pub const AV_PIX_FMT_YUV420P16LE: i32 = 45;
pub const AV_PIX_FMT_YUV422P16LE: i32 = 47;
pub const AV_PIX_FMT_YUV444P16LE: i32 = 49;
pub const AV_PIX_FMT_BGR48LE: i32 = 58;
pub const AV_PIX_FMT_BGR48BE: i32 = 57;
pub const AV_PIX_FMT_RGBA64LE: i32 = 105;
pub const AV_PIX_FMT_RGBA64BE: i32 = 104;
pub const AV_PIX_FMT_BGRA64LE: i32 = 107;
pub const AV_PIX_FMT_BGRA64BE: i32 = 106;
// Endian aliases (`AV_PIX_FMT_NE`) resolved for a little-endian host.
pub const AV_PIX_FMT_RGB32: i32 = AV_PIX_FMT_BGRA; // NE(ARGB, BGRA)
pub const AV_PIX_FMT_RGB32_1: i32 = AV_PIX_FMT_ABGR; // NE(RGBA, ABGR)
pub const AV_PIX_FMT_BGR32: i32 = AV_PIX_FMT_RGBA; // NE(ABGR, RGBA)
pub const AV_PIX_FMT_BGR32_1: i32 = AV_PIX_FMT_ARGB; // NE(BGRA, ARGB)

pub const AV_PIX_FMT_YUV420P12LE: i32 = 123;
pub const AV_PIX_FMT_YUV422P12LE: i32 = 127;
pub const AV_PIX_FMT_YUV444P12LE: i32 = 131;
pub const AV_PIX_FMT_YUV420P14LE: i32 = 125;
pub const AV_PIX_FMT_YUV422P14LE: i32 = 129;
pub const AV_PIX_FMT_YUV444P14LE: i32 = 133;

#[inline]
pub fn desc(fmt: i32) -> Option<&'static PixDesc> {
    av_pix_fmt_desc_get(fmt)
}

#[inline]
fn d(fmt: i32) -> &'static PixDesc {
    desc(fmt).unwrap_or_else(|| panic!("unknown pixel format {fmt}"))
}

#[inline]
pub fn depth(fmt: i32) -> i32 {
    d(fmt).comp[0].depth
}

#[inline]
pub fn is_be(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_BE != 0
}

#[inline]
pub fn is_16bps(fmt: i32) -> bool {
    depth(fmt) == 16
}

#[inline]
pub fn is_32bps(fmt: i32) -> bool {
    depth(fmt) == 32
}

#[inline]
pub fn is_nbps(fmt: i32) -> bool {
    (9..=14).contains(&depth(fmt))
}

#[inline]
pub fn is_yuv(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.flags & AV_PIX_FMT_FLAG_RGB == 0 && desc.nb_components >= 2
}

#[inline]
pub fn is_planar_yuv(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_PLANAR != 0 && is_yuv(fmt)
}

#[inline]
pub fn is_rgb(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_RGB != 0
}

#[inline]
pub fn is_gray(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.flags & AV_PIX_FMT_FLAG_PALETTE == 0
        && desc.flags & AV_PIX_FMT_FLAG_HWACCEL == 0
        && desc.nb_components <= 2
        && fmt != AV_PIX_FMT_MONOBLACK
        && fmt != AV_PIX_FMT_MONOWHITE
}

#[inline]
pub fn is_any_rgb(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_RGB != 0
        || fmt == AV_PIX_FMT_MONOBLACK
        || fmt == AV_PIX_FMT_MONOWHITE
}

#[inline]
pub fn is_alpha(fmt: i32) -> bool {
    if fmt == AV_PIX_FMT_PAL8 {
        return true;
    }
    d(fmt).flags & AV_PIX_FMT_FLAG_ALPHA != 0
}

#[inline]
pub fn is_packed(fmt: i32) -> bool {
    let desc = d(fmt);
    (desc.nb_components >= 2 && desc.flags & AV_PIX_FMT_FLAG_PLANAR == 0)
        || fmt == AV_PIX_FMT_PAL8
        || fmt == AV_PIX_FMT_MONOBLACK
        || fmt == AV_PIX_FMT_MONOWHITE
}

#[inline]
pub fn is_planar(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.nb_components >= 2 && desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0
}

/// `isSemiPlanarYUV` (swscale_internal.h): planar YUV whose chroma components
/// share one plane (NV12/NV21/NV24/NV42...).
#[inline]
pub fn is_semi_planar_yuv(fmt: i32) -> bool {
    let desc = d(fmt);
    is_planar_yuv(fmt) && desc.comp[1].plane == desc.comp[2].plane
}

/// `isSwappedChroma` (swscale_internal.h): identity formats with CrCb order.
#[inline]
pub fn is_swapped_chroma(fmt: i32) -> bool {
    let desc = d(fmt);
    if !is_yuv(fmt) {
        return false;
    }
    if (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0 && desc.nb_components < 4 {
        return false;
    }
    if desc.nb_components < 3 {
        return false;
    }
    if !is_planar_yuv(fmt) || is_semi_planar_yuv(fmt) {
        desc.comp[1].offset > desc.comp[2].offset
    } else {
        desc.comp[1].plane > desc.comp[2].plane
    }
}

#[inline]
pub fn is_float(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_FLOAT != 0
}

/// `av_pix_fmt_get_chroma_sub_sample`.
#[inline]
pub fn chroma_sub_sample(fmt: i32) -> (i32, i32) {
    let desc = d(fmt);
    (desc.log2_chroma_w, desc.log2_chroma_h)
}

/// `av_get_bits_per_pixel` (pixdesc.c).
pub fn bits_per_pixel(fmt: i32) -> i32 {
    let desc = d(fmt);
    let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
    let mut bits = 0;
    for c in 0..desc.nb_components as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += desc.comp[c].depth << s;
    }
    bits >> log2_pixels
}

/// `AV_PIX_FMT_NE`: choose the big- or little-endian variant (host is LE).
#[inline]
pub fn ne(_be: i32, le: i32) -> i32 {
    le
}

/// The 4 entries `{crv, cbu, cgu, cgv}` for a `SWS_CS_*` index
/// (`ff_yuv2rgb_coeffs` in yuv2rgb.c).
pub const SWS_CS_ITU709: i32 = 1;
pub const SWS_CS_FCC: i32 = 4;
pub const SWS_CS_ITU601: i32 = 5;
pub const SWS_CS_SMPTE240M: i32 = 7;
pub const SWS_CS_DEFAULT: i32 = 5;
pub const SWS_CS_BT2020: i32 = 9;

pub const YUV2RGB_COEFFS: [[i32; 4]; 11] = [
    [104597, 132201, 25675, 53279], // no sequence_display_extension
    [117489, 138438, 13975, 34925], // ITU-R Rec. 709 (1990)
    [104597, 132201, 25675, 53279], // unspecified
    [104597, 132201, 25675, 53279], // reserved
    [104448, 132798, 24759, 53109], // FCC
    [104597, 132201, 25675, 53279], // ITU-R Rec. 624-4 System B, G
    [104597, 132201, 25675, 53279], // SMPTE 170M
    [117579, 136230, 16907, 35559], // SMPTE 240M (1987)
    [0, 0, 0, 0],                  // YCgCo
    [110013, 140363, 12277, 42626], // Bt-2020-NCL
    [110013, 140363, 12277, 42626], // Bt-2020-CL
];

/// `sws_getCoefficients`.
pub fn get_coefficients(colorspace: i32) -> [i32; 4] {
    let mut cs = colorspace;
    if cs > 10 || cs < 0 || cs == 8 {
        cs = SWS_CS_DEFAULT;
    }
    YUV2RGB_COEFFS[cs as usize]
}
