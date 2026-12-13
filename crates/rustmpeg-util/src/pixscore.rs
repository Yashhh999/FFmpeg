//! Pixel-format loss scoring — port of `get_pix_fmt_score` /
//! `av_find_best_pix_fmt_of_2` / `av_get_pix_fmt_loss` /
//! `av_get_padded_bits_per_pixel` (libavutil/pixdesc.c) and the
//! sample-format score from libavfilter/avfiltergraph.c.

use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::*;
use crate::samplefmt::*;

pub const FF_LOSS_RESOLUTION: u32 = 0x0001;
pub const FF_LOSS_DEPTH: u32 = 0x0002;
pub const FF_LOSS_COLORSPACE: u32 = 0x0004;
pub const FF_LOSS_ALPHA: u32 = 0x0008;
pub const FF_LOSS_COLORQUANT: u32 = 0x0010;
pub const FF_LOSS_CHROMA: u32 = 0x0020;
pub const FF_LOSS_EXCESS_RESOLUTION: u32 = 0x0040;
pub const FF_LOSS_EXCESS_DEPTH: u32 = 0x0080;

const COLOR_NA: i32 = -1;
const COLOR_RGB: i32 = 0;
const COLOR_GRAY: i32 = 1;
const COLOR_YUV: i32 = 2;
const COLOR_YUV_JPEG: i32 = 3;
const COLOR_XYZ: i32 = 4;

fn get_color_type(fmt: i32) -> i32 {
    let d = match av_pix_fmt_desc_get(fmt) {
        Some(d) => d,
        None => return COLOR_NA,
    };
    if d.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        return COLOR_RGB;
    }
    if d.nb_components == 1 || d.nb_components == 2 {
        return COLOR_GRAY;
    }
    if d.name.starts_with("yuvj") {
        return COLOR_YUV_JPEG;
    }
    if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
        return COLOR_RGB;
    }
    if d.flags & AV_PIX_FMT_FLAG_XYZ != 0 {
        return COLOR_XYZ;
    }
    if d.nb_components == 0 {
        return COLOR_NA;
    }
    COLOR_YUV
}

fn depths(fmt: i32) -> Result<(i32, i32), i32> {
    let d = av_pix_fmt_desc_get(fmt).ok_or(-22)?;
    if d.nb_components == 0 {
        return Err(-22);
    }
    let mut mn = i32::MAX;
    let mut mx = i32::MIN;
    for i in 0..d.nb_components as usize {
        mn = mn.min(d.comp[i].depth);
        mx = mx.max(d.comp[i].depth);
    }
    Ok((mn, mx))
}

/// `get_pix_fmt_score` (higher is better; INT_MAX-1 base, exact match INT_MAX, HWACCEL ±).
pub fn get_pix_fmt_score(dst_fmt: i32, src_fmt: i32, consider: u32) -> (i32, u32) {
    let (src_desc, dst_desc) = match (av_pix_fmt_desc_get(src_fmt), av_pix_fmt_desc_get(dst_fmt)) {
        (Some(s), Some(d)) => (s, d),
        _ => return (-4, 0),
    };
    if src_desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 || dst_desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return (if dst_fmt == src_fmt { -1 } else { -2 }, 0);
    }
    let mut loss: u32 = 0;
    let mut score: i32 = i32::MAX - 1;
    if dst_fmt == src_fmt {
        return (i32::MAX, 0);
    }
    let (src_min, src_max) = match depths(src_fmt) {
        Ok(v) => v,
        Err(_) => return (-3, 0),
    };
    let (dst_min, dst_max) = match depths(dst_fmt) {
        Ok(v) => v,
        Err(_) => return (-3, 0),
    };
    let _ = (src_min, src_max, dst_min, dst_max);
    let src_color = get_color_type(src_fmt);
    let dst_color = get_color_type(dst_fmt);
    let nb_components = if dst_fmt == AV_PIX_FMT_PAL8 {
        src_desc.nb_components.min(4)
    } else {
        src_desc.nb_components.min(dst_desc.nb_components)
    };
    for i in 0..nb_components as usize {
        let depth_minus1 = if dst_fmt == AV_PIX_FMT_PAL8 {
            7 / nb_components.max(1)
        } else {
            dst_desc.comp[i].depth - 1
        };
        let depth_delta = src_desc.comp[i].depth - 1 - depth_minus1;
        if depth_delta > 0 && consider & FF_LOSS_DEPTH != 0 {
            loss |= FF_LOSS_DEPTH;
            score -= 65536 >> depth_minus1;
        } else if depth_delta < 0 && consider & FF_LOSS_EXCESS_DEPTH != 0 {
            loss |= FF_LOSS_EXCESS_DEPTH;
            score += depth_delta;
        }
    }
    if consider & FF_LOSS_RESOLUTION != 0 {
        if dst_desc.log2_chroma_w > src_desc.log2_chroma_w {
            loss |= FF_LOSS_RESOLUTION;
            score -= 256 << dst_desc.log2_chroma_w;
        }
        if dst_desc.log2_chroma_h > src_desc.log2_chroma_h {
            loss |= FF_LOSS_RESOLUTION;
            score -= 256 << dst_desc.log2_chroma_h;
        }
        if dst_desc.log2_chroma_w == 1 && src_desc.log2_chroma_w == 0
            && dst_desc.log2_chroma_h == 1 && src_desc.log2_chroma_h == 0
        {
            score += 512;
        }
    }
    if consider & FF_LOSS_EXCESS_RESOLUTION != 0 {
        if dst_desc.log2_chroma_w < src_desc.log2_chroma_w {
            loss |= FF_LOSS_EXCESS_RESOLUTION;
            score -= 1 << (src_desc.log2_chroma_w - dst_desc.log2_chroma_w);
        }
        if dst_desc.log2_chroma_h < src_desc.log2_chroma_h {
            loss |= FF_LOSS_EXCESS_RESOLUTION;
            score -= 1 << (src_desc.log2_chroma_h - dst_desc.log2_chroma_h);
        }
        if dst_desc.log2_chroma_w == 1 && src_desc.log2_chroma_w == 2
            && dst_desc.log2_chroma_h == 1 && src_desc.log2_chroma_h == 2
        {
            score += 4;
        }
    }
    if consider & FF_LOSS_COLORSPACE != 0 {
        let is_loss = match dst_color {
            COLOR_RGB => src_color != COLOR_RGB && src_color != COLOR_GRAY,
            COLOR_GRAY => src_color != COLOR_GRAY,
            COLOR_YUV => src_color != COLOR_YUV,
            COLOR_YUV_JPEG => src_color != COLOR_YUV_JPEG && src_color != COLOR_YUV && src_color != COLOR_GRAY,
            _ => src_color != dst_color,
        };
        if is_loss {
            loss |= FF_LOSS_COLORSPACE;
        }
    }
    if loss & FF_LOSS_COLORSPACE != 0 {
        let denom = (dst_desc.comp[0].depth - 1).min(src_desc.comp[0].depth - 1);
        score -= (nb_components * 65536) >> denom;
    }
    if dst_color == COLOR_GRAY && src_color != COLOR_GRAY && consider & FF_LOSS_CHROMA != 0 {
        loss |= FF_LOSS_CHROMA;
        score -= 2 * 65536;
    }
    let dst_alpha = dst_desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
    let src_alpha = src_desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
    if !dst_alpha && src_alpha && consider & FF_LOSS_ALPHA != 0 {
        loss |= FF_LOSS_ALPHA;
        score -= 65536;
    }
    if dst_fmt == AV_PIX_FMT_PAL8
        && consider & FF_LOSS_COLORQUANT != 0
        && (src_fmt != AV_PIX_FMT_PAL8 && (src_color != COLOR_GRAY || (src_alpha && consider & FF_LOSS_ALPHA != 0)))
    {
        loss |= FF_LOSS_COLORQUANT;
        score -= 65536;
    }
    (score, loss)
}

/// `av_get_pix_fmt_loss(dst, src, has_alpha)`.
pub fn av_get_pix_fmt_loss(dst_fmt: i32, src_fmt: i32, has_alpha: bool) -> i32 {
    let consider = if has_alpha { !0u32 } else { !FF_LOSS_ALPHA };
    let (score, loss) = get_pix_fmt_score(dst_fmt, src_fmt, consider);
    if score < 0 {
        return score;
    }
    loss as i32
}

/// `av_get_padded_bits_per_pixel(desc)`.
pub fn av_get_padded_bits_per_pixel(fmt: i32) -> i32 {
    let d = match av_pix_fmt_desc_get(fmt) {
        Some(d) => d,
        None => return 0,
    };
    let log2_pixels = d.log2_chroma_w + d.log2_chroma_h;
    let mut steps = [0i32; 4];
    for c in 0..d.nb_components as usize {
        let comp = &d.comp[c];
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        steps[comp.plane as usize] = comp.step << s;
    }
    let sum: i32 = steps.iter().sum();
    let bits = if d.flags & AV_PIX_FMT_FLAG_BITSTREAM == 0 { sum * 8 } else { sum };
    bits >> log2_pixels
}

/// `av_find_best_pix_fmt_of_2(f1, f2, src, has_alpha, loss_ptr)`.
pub fn av_find_best_pix_fmt_of_2(f1: i32, f2: i32, src: i32, has_alpha: bool) -> i32 {
    let d1 = av_pix_fmt_desc_get(f1);
    let d2 = av_pix_fmt_desc_get(f2);
    let dst = match (d1, d2) {
        (None, _) => f2,
        (_, None) => f1,
        (Some(desc1), Some(desc2)) => {
            let mut loss_mask: u32 = !0;
            if !has_alpha {
                loss_mask &= !FF_LOSS_ALPHA;
            }
            let (s1, _) = get_pix_fmt_score(f1, src, loss_mask);
            let (s2, _) = get_pix_fmt_score(f2, src, loss_mask);
            if s1 == s2 {
                let b1 = av_get_padded_bits_per_pixel(f1);
                let b2 = av_get_padded_bits_per_pixel(f2);
                if b2 != b1 {
                    if b2 < b1 { f2 } else { f1 }
                } else if desc2.nb_components < desc1.nb_components {
                    f2
                } else {
                    f1
                }
            } else if s1 < s2 {
                f2
            } else {
                f1
            }
        }
    };
    dst
}

/// `get_fmt_score` (avfiltergraph.c sample scoring; lower is better).
pub fn get_sample_fmt_score(dst_fmt: i32, src_fmt: i32) -> i32 {
    let mut score: i32 = 0;
    if av_sample_fmt_is_planar(dst_fmt) != av_sample_fmt_is_planar(src_fmt) {
        score += 1;
    }
    let db = av_get_bytes_per_sample(dst_fmt);
    let sb = av_get_bytes_per_sample(src_fmt);
    if db < sb {
        score += 100 * (sb - db);
    } else {
        score += 10 * (db - sb);
    }
    if av_get_packed_sample_fmt(dst_fmt) == AV_SAMPLE_FMT_S32 && av_get_packed_sample_fmt(src_fmt) == AV_SAMPLE_FMT_FLT {
        score += 20;
    }
    if av_get_packed_sample_fmt(dst_fmt) == AV_SAMPLE_FMT_FLT && av_get_packed_sample_fmt(src_fmt) == AV_SAMPLE_FMT_S32 {
        score += 2;
    }
    score
}

/// `find_best_sample_fmt_of_2` (lower score wins; ties -> dst_fmt2 per C ternary).
pub fn find_best_sample_fmt_of_2(f1: i32, f2: i32, src: i32) -> i32 {
    let s1 = get_sample_fmt_score(f1, src);
    let s2 = get_sample_fmt_score(f2, src);
    if s1 < s2 { f1 } else { f2 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_wins() {
        assert_eq!(av_find_best_pix_fmt_of_2(AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, false), AV_PIX_FMT_YUV420P);
        assert_eq!(av_find_best_pix_fmt_of_2(AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB24, false), AV_PIX_FMT_RGB24);
        let (s, _) = get_pix_fmt_score(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, !0);
        assert_eq!(s, i32::MAX);
    }

    #[test]
    fn padded_bits() {
        assert_eq!(av_get_padded_bits_per_pixel(AV_PIX_FMT_YUV420P), 12);
        assert_eq!(av_get_padded_bits_per_pixel(AV_PIX_FMT_RGB24), 24);
        assert_eq!(av_get_padded_bits_per_pixel(AV_PIX_FMT_GRAY8), 8);
    }

    #[test]
    fn sample_scores() {
        // identical formats score 0; FLT src preferring S32 gets +20 penalty vs FLT 0
        assert_eq!(find_best_sample_fmt_of_2(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_FLT), AV_SAMPLE_FMT_FLT);
        assert_eq!(find_best_sample_fmt_of_2(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLTP), AV_SAMPLE_FMT_FLTP);
        assert_eq!(get_sample_fmt_score(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16), 0);
    }
}
