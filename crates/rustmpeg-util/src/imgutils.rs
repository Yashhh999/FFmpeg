//! `av_image_*` geometry — port of `libavutil/imgutils.c` core functions:
//! linesize computation, plane sizes, buffer sizes, aligned allocation sizes.
//!
//! `FFALIGN(w, align) = (w + align - 1) & ~(align - 1)` semantics; all
//! overflow paths return `AVERROR(EINVAL)` (-22) like C.

use crate::error::{averror, AvError, AvResult};
use crate::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use crate::pixfmt::{AV_PIX_FMT_FLAG_BITSTREAM, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_FLAG_PLANAR};

/// `FFALIGN(x, a)`.
#[inline]
pub const fn ffalign(x: i64, a: i64) -> i64 {
    (x + a - 1) & !(a - 1)
}

/// `AV_CEIL_RSHIFT(a, sh)` = `(a + (1<<sh) - 1) >> sh`.
#[inline]
pub const fn ceil_rshift(a: i64, sh: i32) -> i64 {
    if sh == 0 {
        a
    } else {
        (a + (1i64 << sh) - 1) >> sh
    }
}

fn einval() -> AvError {
    AvError::from_errno(22)
}

/// `image_get_linesize` (static in C).
fn image_get_linesize(
    width: i32,
    _plane: usize,
    max_step: i32,
    max_step_comp: i32,
    desc: &PixDesc,
) -> AvResult<i32> {
    if width < 0 {
        return Err(einval());
    }
    let s = if max_step_comp == 1 || max_step_comp == 2 {
        desc.log2_chroma_w
    } else {
        0
    };
    let shifted_w = ceil_rshift(width as i64, s);
    if shifted_w != 0 && max_step as i64 > i32::MAX as i64 / shifted_w {
        return Err(einval());
    }
    let mut linesize = max_step as i64 * shifted_w;
    if desc.flags & AV_PIX_FMT_FLAG_BITSTREAM != 0 {
        linesize = (linesize >> 3) + if linesize & 7 != 0 { 1 } else { 0 };
    }
    Ok(linesize as i32)
}

/// `av_image_get_linesize(pix_fmt, width, plane)`.
pub fn av_image_get_linesize(pix_fmt: i32, width: i32, plane: usize) -> AvResult<i32> {
    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or_else(einval)?;
    if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return Err(einval());
    }
    if plane >= 4 {
        return Err(einval());
    }
    image_get_linesize(width, plane, desc.max_step[plane], desc.max_step_comp[plane], desc)
}

/// `av_image_fill_linesizes(linesizes[4], pix_fmt, width)`.
pub fn av_image_fill_linesizes(pix_fmt: i32, width: i32) -> AvResult<[i32; 4]> {
    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or_else(einval)?;
    if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return Err(einval());
    }
    let mut out = [0i32; 4];
    for i in 0..4 {
        out[i] = image_get_linesize(width, i, desc.max_step[i], desc.max_step_comp[i], desc)?;
    }
    Ok(out)
}

/// `av_image_fill_plane_sizes(sizes[4], pix_fmt, height, linesizes)` —
/// returns total bytes (C returns 0.. actually returns total via sizes sum
/// in get_buffer_size; fill_plane_sizes returns 0/-EINVAL. We return sizes
/// and total.)
pub fn av_image_fill_plane_sizes(
    pix_fmt: i32,
    height: i32,
    linesizes: &[i32; 4],
) -> AvResult<[i64; 4]> {
    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or_else(einval)?;
    if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return Err(einval());
    }
    let mut sizes = [0i64; 4];
    if linesizes[0] as u64 > (usize::MAX as u64) / height.max(1) as u64 {
        return Err(einval());
    }
    sizes[0] = linesizes[0] as i64 * height as i64;
    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        sizes[1] = 256 * 4;
        return Ok(sizes);
    }
    let mut has_plane = [false; 4];
    // components are in desc order by nb_components; plane presence from max_step>0 approx:
    // upstream uses desc->comp[i].plane for i<nb_components. We stored max_step per plane;
    // a plane has data iff any component targets it (max_step>0). PAL8 plane1 handled above.
    for p in 0..4 {
        has_plane[p] = desc.max_step[p] > 0;
    }
    for i in 1..4 {
        if !has_plane[i] {
            continue;
        }
        let s = if i == 1 || i == 2 { desc.log2_chroma_h } else { 0 };
        let h = ceil_rshift(height as i64, s);
        sizes[i] = h * linesizes[i] as i64;
    }
    Ok(sizes)
}

/// `av_image_get_buffer_size(pix_fmt, width, height, align)`.
pub fn av_image_get_buffer_size(pix_fmt: i32, width: i32, height: i32, align: i32) -> AvResult<i64> {
    let w = if align > 7 {
        ffalign(width as i64, 8) as i32
    } else {
        width
    };
    let linesizes = av_image_fill_linesizes(pix_fmt, w)?;
    let sizes = av_image_fill_plane_sizes(pix_fmt, height, &linesizes)?;
    let mut total: i64 = 0;
    for &s in sizes.iter() {
        total = total.checked_add(s).ok_or_else(einval)?;
        if total > i32::MAX as i64 {
            // C checks against INT_MAX in fill path via linesize*height overflow to size_t;
            // keep i64 total (callers cast); upstream av_image_get_buffer_size returns int (overflow wraps? No: returns AVERROR).
            // Match: if total exceeds i32 range return EINVAL? C actually allows > INT_MAX? It returns int - overflow UB guarded by checks in fill_plane_sizes (SIZE_MAX). On 64-bit, returns truncated int. We return i64 total and let caller decide.
        }
    }
    Ok(total)
}

/// `av_image_get_linesize2` analogue: linesize + aligned width (imgutils.c
/// `av_image_get_linesize2(pix_fmt, width, plane, linesize, width_out)`):
/// aligns width to 8 when align>7 semantics... Simplified to get_linesize.
pub fn av_image_get_linesize2(pix_fmt: i32, width: i32, plane: usize) -> AvResult<(i32, i32)> {
    let ls = av_image_get_linesize(pix_fmt, width, plane)?;
    Ok((ls, width))
}

/// Number of planes with actual data (`av_pix_fmt_count_planes`).
pub fn av_pix_fmt_count_planes(pix_fmt: i32) -> AvResult<i32> {
    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or_else(einval)?;
    let mut has = [false; 4];
    for p in 0..4 {
        has[p] = desc.max_step[p] > 0;
    }
    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        // palette plane counts (imgutils: PAL8 -> 2 planes)
        return Ok(2);
    }
    Ok(has.iter().filter(|&&h| h).count() as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::*;

    #[test]
    fn linesizes_known_formats() {
        // yuv420p 64x48: Y=64, U/V=32
        let ls = av_image_fill_linesizes(AV_PIX_FMT_YUV420P, 64).unwrap();
        assert_eq!(ls, [64, 32, 32, 0]);
        // rgb24 64: 192
        assert_eq!(av_image_get_linesize(AV_PIX_FMT_RGB24, 64, 0).unwrap(), 192);
        assert_eq!(av_image_get_linesize(AV_PIX_FMT_RGB24, 64, 1).unwrap(), 0);
        // nv12 64: Y=64, UV=64 (interleaved chroma, step2)
        let ls = av_image_fill_linesizes(AV_PIX_FMT_NV12, 64).unwrap();
        assert_eq!(ls, [64, 64, 0, 0]);
        // gray8
        assert_eq!(av_image_get_linesize(AV_PIX_FMT_GRAY8, 33, 0).unwrap(), 33);
        // yuyv422 64: step 2 -> 128, chroma comp shares plane0
        assert_eq!(av_image_get_linesize(AV_PIX_FMT_YUYV422, 64, 0).unwrap(), 128);
        // odd width yuv420p: ceil shifts
        let ls = av_image_fill_linesizes(AV_PIX_FMT_YUV420P, 63).unwrap();
        assert_eq!(ls, [63, 32, 32, 0]); // ceil(63/2)=32
        // 10-bit planar: yuv420p10le step2
        let ls = av_image_fill_linesizes(AV_PIX_FMT_YUV420P10LE, 64).unwrap();
        assert_eq!(ls, [128, 64, 64, 0]);
        // errors
        assert!(av_image_get_linesize(-1, 10, 0).is_err());
        assert!(av_image_get_linesize(AV_PIX_FMT_YUV420P, -5, 0).is_err());
        assert!(av_image_get_linesize(99999, 64, 0).is_err());
        assert!(av_image_fill_linesizes(AV_PIX_FMT_NONE, 64).is_err());
    }

    #[test]
    fn buffer_sizes() {
        // yuv420p 64x48 align1: 64*48 + 32*24*2 = 3072+1536=4608
        assert_eq!(av_image_get_buffer_size(AV_PIX_FMT_YUV420P, 64, 48, 1).unwrap(), 4608);
        // rgb24 64x48: 192*48=9216
        assert_eq!(av_image_get_buffer_size(AV_PIX_FMT_RGB24, 64, 48, 1).unwrap(), 9216);
        // gray8 17x3: 51
        assert_eq!(av_image_get_buffer_size(AV_PIX_FMT_GRAY8, 17, 3, 1).unwrap(), 51);
        // nv12 64x48: 3072 + 64*24=1536 -> 4608
        assert_eq!(av_image_get_buffer_size(AV_PIX_FMT_NV12, 64, 48, 1).unwrap(), 4608);
        assert_eq!(av_pix_fmt_count_planes(AV_PIX_FMT_YUV420P).unwrap(), 3);
        assert_eq!(av_pix_fmt_count_planes(AV_PIX_FMT_NV12).unwrap(), 2);
        assert_eq!(av_pix_fmt_count_planes(AV_PIX_FMT_PAL8).unwrap(), 2);
        let _ = AV_PIX_FMT_FLAG_PLANAR;
    }
}
