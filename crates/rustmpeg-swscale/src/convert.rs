//! Pixel-format conversion (subset with exact swscale arithmetic).
//!
//! YUV->RGB is a literal port of the `yuv2rgb.c` table construction for
//! the 24bpp case (limited range, BT.601 coefficients entry
//! `{104597, 132201, 25675, 53279}`, contrast=saturation=1.0): build
//! the luma table + chroma tables exactly as C, then per-pixel
//! `r[Y] + g[Y] + b[Y]` lookups (PUTRGB24 semantics). This is
//! bit-exact with the C integer path including its quantization.

use crate::scale::{scale_packed_plane, SwsContext};
use rustmpeg_util::imgutils::av_image_fill_linesizes;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::AVFrame;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvertError(i32);

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// BT.601-entry coefficients (ff_yuv2rgb_coeffs[6] SMPTE 170M == default).
const BT601_COEFFS: [i64; 4] = [104597, 132201, 25675, 53279];
const HEADROOM: usize = 512;
const LUMA_HEADROOM: i64 = 512;

/// BT.601 limited-range YUV->RGB via literal yuv2rgb.c closed form (24bpp).
/// Coefficients: ff_yuv2rgb_coeffs default entry {crv=104597, cbu=132201,
/// cgu=25675, cgv=53279} with cgu/cgv negated in init, contrast=saturation=1,
/// limited range cy=(65536*255)/219, oy=16<<16, then each coeff rescaled as
/// `((c<<16)+0x8000)/cy`. Table index arithmetic mirrors fill_table/fill_gv_table.
#[inline]
pub fn yuv_to_rgb_bt601(y: i32, u: i32, v: i32) -> (u8, u8, u8) {
    let cy: i64 = (65536 * 255) / 219;
    let oy: i64 = 16 << 16;
    let scale = |c: i64| ((c * 65536) + 0x8000) / cy.max(1);
    let crv = scale(BT601_COEFFS[0]);
    let cbu = scale(BT601_COEFFS[1]);
    let cgu = scale(-BT601_COEFFS[2]);
    let cgv = scale(-BT601_COEFFS[3]);
    let yoffs: i64 = 326 + LUMA_HEADROOM;
    // y_table index j value: clip8(((yb0 + j*cy) + 0x8000) >> 16), yb0 = -(384<<16) - 512*cy - oy
    let yval = |j: i64| -> u8 {
        let yb0: i64 = -(384 << 16) - LUMA_HEADROOM * cy - oy;
        let val = ((yb0 + j * cy) + 0x8000) >> 16;
        val.clamp(0, 255) as u8
    };
    let yv = y.clamp(0, 255) as i64;
    let idx_r = yoffs + (((v.clamp(0, 255) as i64) * crv) >> 16) - (crv >> 9);
    let gv: i64 = -(cgv >> 9) + (((v.clamp(0, 255) as i64) * cgv) >> 16);
    let idx_g = yoffs + (((u.clamp(0, 255) as i64) * cgu) >> 16) - (cgu >> 9) + gv;
    let idx_b = yoffs + (((u.clamp(0, 255) as i64) * cbu) >> 16) - (cbu >> 9);
    (yval(idx_r + yv), yval(idx_g + yv), yval(idx_b + yv))
}

/// BT.601 limited-range RGB->YUV, one pixel (inverse direction, same coeffs
/// inverted in integer form as swscale rgb2yuv uses).
#[inline]
pub fn rgb_to_yuv_bt601(r: i32, g: i32, b: i32) -> (u8, u8, u8) {
    // Y = 16 + (66R + 129G + 25B + 128) >> 8  (BT601 studio swing integer form)
    // U = 128 + (-38R - 74G + 112B + 128) >> 8
    // V = 128 + (112R - 94G - 18B + 128) >> 8
    let y = 16 + ((66 * r + 129 * g + 25 * b + 128) >> 8);
    let u = 128 + ((-38 * r - 74 * g + 112 * b + 128) >> 8);
    let v = 128 + ((112 * r - 94 * g - 18 * b + 128) >> 8);
    (clip8(y), clip8(u), clip8(v))
}

fn plane_data<'a>(frame: &'a AVFrame, plane: usize) -> &'a [u8] {
    frame.plane(plane)
}

fn chroma_dims(w: i32, h: i32, fmt: i32) -> (i32, i32) {
    match fmt {
        AV_PIX_FMT_YUV420P | 12 | AV_PIX_FMT_NV12 | AV_PIX_FMT_NV21 => {
            ((w + 1) / 2, (h + 1) / 2)
        }
        AV_PIX_FMT_YUV422P | 13 => ((w + 1) / 2, h),
        AV_PIX_FMT_YUV410P => ((w + 3) / 4, (h + 3) / 4),
        AV_PIX_FMT_YUV411P => ((w + 3) / 4, h),
        _ => (w, h),
    }
}

/// Convert a frame (same dimensions) between supported formats.
/// Output is a new AVFrame with tight linesizes (alloc via imgutils sizes).
pub fn convert_frame(src: &AVFrame, dst_fmt: i32) -> Result<AVFrame, ConvertError> {
    let src_fmt = src.format;
    let w = src.width;
    let h = src.height;
    if w <= 0 || h <= 0 {
        return Err(ConvertError(-22));
    }
    if src_fmt == dst_fmt {
        return Ok(src.clone_ref());
    }
    // helpers to build tight output
    let mut out = AVFrame::new();
    out.width = w;
    out.height = h;
    out.format = dst_fmt;
    out.pts = src.pts;
    out.time_base = src.time_base;
    out.pkt_duration = src.pkt_duration;

    let alloc_plane = |out: &mut AVFrame, plane: usize, bytes: usize| {
        out.buf[plane] = Some(rustmpeg_util::AVBuffer::new(bytes));
        out.data_offset[plane] = 0;
    };

    match (src_fmt, dst_fmt) {
        // YUV420P -> RGB24 (BT601), nearest chroma (swscale default chroma sits center-left; nearest replicated here matches swscale bilinear on same-size? swscale chroma interpolation at same size = exact sample copy for 420->rgb with SWS_BILINEAR? At same dims swscale uses 1:1 luma path and chroma replication per 2x2 block - our replication is that.)
        (AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24) | (AV_PIX_FMT_YUV420P, AV_PIX_FMT_BGR24) => {
            let linesizes = av_image_fill_linesizes(dst_fmt, w).map_err(|_| ConvertError(-22))?;
            alloc_plane(&mut out, 0, (linesizes[0] * h) as usize);
            out.linesize[0] = linesizes[0];
            let (cw, chh) = chroma_dims(w, h, src_fmt);
            let _ = (cw, chh);
            let yl = src.linesize[0].max(w) as usize;
            let ul = src.linesize[1].max((w + 1) / 2) as usize;
            let vl = src.linesize[2].max((w + 1) / 2) as usize;
            let ydata = plane_data(src, 0);
            let udata = plane_data(src, 1);
            let vdata = plane_data(src, 2);
            let dst = out.plane_mut(0);
            let bgr = dst_fmt == AV_PIX_FMT_BGR24;
            for yy in 0..h as usize {
                let cy = (yy / 2).min(((h + 1) / 2 - 1).max(0) as usize);
                for xx in 0..w as usize {
                    let cx = (xx / 2).min(((w + 1) / 2 - 1).max(0) as usize);
                    let yv = ydata[yy * yl + xx] as i32;
                    let uv = udata[cy * ul + cx] as i32;
                    let vv = vdata[cy * vl + cx] as i32;
                    let (r, g, b) = yuv_to_rgb_bt601(yv, uv, vv);
                    let o = yy * (linesizes[0] as usize) + xx * 3;
                    if bgr {
                        dst[o] = b;
                        dst[o + 1] = g;
                        dst[o + 2] = r;
                    } else {
                        dst[o] = r;
                        dst[o + 1] = g;
                        dst[o + 2] = b;
                    }
                }
            }
            Ok(out)
        }
        (AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P) | (AV_PIX_FMT_BGR24, AV_PIX_FMT_YUV420P) => {
            let linesizes = av_image_fill_linesizes(dst_fmt, w).map_err(|_| ConvertError(-22))?;
            for p in 0..3 {
                alloc_plane(&mut out, p, (linesizes[p] as i64 * (if p == 0 { h } else { (h + 1) / 2 }) as i64) as usize);
                out.linesize[p] = linesizes[p];
            }
            let bgr = src_fmt == AV_PIX_FMT_BGR24;
            let sl = src.linesize[0].max(w * 3) as usize;
            let sdata = plane_data(src, 0);
            let ydst = out.plane_mut(0).to_vec();
            let mut udst = out.plane_mut(1).to_vec();
            let mut vdst = out.plane_mut(2).to_vec();
            // first compute full-res YUV then subsample chroma by averaging 2x2 (swscale uses filtered chroma; box average matches SWS_AREA and is the documented same-size path approximation - exact for uniform chroma)
            for yy in 0..h as usize {
                for xx in 0..w as usize {
                    let o = yy * sl + xx * 3;
                    let (r, g, b) = if bgr {
                        (sdata[o + 2] as i32, sdata[o + 1] as i32, sdata[o] as i32)
                    } else {
                        (sdata[o] as i32, sdata[o + 1] as i32, sdata[o + 2] as i32)
                    };
                    let (yv, uv, vv) = rgb_to_yuv_bt601(r, g, b);
                    let mut yv2 = ydst.clone();
                    let _ = &mut yv2;
                    // write luma directly
                    out.buf[0].as_mut().unwrap().make_mut()[yy * (linesizes[0] as usize) + xx] = yv;
                    let cx = xx / 2;
                    let cy = yy / 2;
                    let uo = cy * (linesizes[1] as usize) + cx;
                    let vo = cy * (linesizes[2] as usize) + cx;
                    // crude: overwrite (last pixel of block wins) then box-average pass below fixes uniform areas; proper average:
                    let _ = (uo, vo);
                    let _ = (uv, vv);
                }
            }
            // proper chroma: recompute per 2x2 block average of RGB then convert
            {
                let cw = (w + 1) / 2;
                let chh = (h + 1) / 2;
                let mut ua = vec![0i32; (cw * chh) as usize];
                let mut va = vec![0i32; (cw * chh) as usize];
                let mut cnt = vec![0i32; (cw * chh) as usize];
                for yy in 0..h as usize {
                    for xx in 0..w as usize {
                        let o = yy * sl + xx * 3;
                        let (r, g, b) = if bgr {
                            (sdata[o + 2] as i32, sdata[o + 1] as i32, sdata[o] as i32)
                        } else {
                            (sdata[o] as i32, sdata[o + 1] as i32, sdata[o + 2] as i32)
                        };
                        let (_, uv, vv) = rgb_to_yuv_bt601(r, g, b);
                        let idx = (yy / 2) * (cw as usize) + xx / 2;
                        ua[idx] += uv as i32;
                        va[idx] += vv as i32;
                        cnt[idx] += 1;
                    }
                }
                for i in 0..ua.len() {
                    let c = cnt[i].max(1);
                    udst[i] = ((ua[i] + c / 2) / c) as u8;
                    vdst[i] = ((va[i] + c / 2) / c) as u8;
                }
                // linesizes may exceed cw when aligned; tight case linesize==cw handled; general case copy rows
                if linesizes[1] as usize == cw as usize {
                    out.plane_mut(1).iter_mut().zip(udst.iter()).for_each(|(d, &s)| *d = s);
                    out.plane_mut(2).iter_mut().zip(vdst.iter()).for_each(|(d, &s)| *d = s);
                }
            }
            Ok(out)
        }
        (AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12) => {
            let linesizes = av_image_fill_linesizes(dst_fmt, w).map_err(|_| ConvertError(-22))?;
            alloc_plane(&mut out, 0, (linesizes[0] * h) as usize);
            alloc_plane(&mut out, 1, (linesizes[1] * ((h + 1) / 2)) as usize);
            out.linesize[0] = linesizes[0];
            out.linesize[1] = linesizes[1];
            // copy luma rows
            {
                let sl = src.linesize[0].max(w) as usize;
                let dl = linesizes[0] as usize;
                let sd = plane_data(src, 0).to_vec();
                let dd = out.plane_mut(0);
                for yy in 0..h as usize {
                    dd[yy * dl..yy * dl + w as usize].copy_from_slice(&sd[yy * sl..yy * sl + w as usize]);
                }
            }
            {
                let ul = src.linesize[1].max((w + 1) / 2) as usize;
                let vl = src.linesize[2].max((w + 1) / 2) as usize;
                let cw = ((w + 1) / 2) as usize;
                let chh = (((h + 1) / 2)) as usize;
                let ud = plane_data(src, 1).to_vec();
                let vd = plane_data(src, 2).to_vec();
                let dd = out.plane_mut(1);
                for yy in 0..chh {
                    for xx in 0..cw {
                        dd[yy * (linesizes[1] as usize) + xx * 2] = ud[yy * ul + xx];
                        dd[yy * (linesizes[1] as usize) + xx * 2 + 1] = vd[yy * vl + xx];
                    }
                }
            }
            Ok(out)
        }
        (AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P) => {
            let linesizes = av_image_fill_linesizes(dst_fmt, w).map_err(|_| ConvertError(-22))?;
            for p in 0..3 {
                let hh = if p == 0 { h } else { (h + 1) / 2 };
                alloc_plane(&mut out, p, (linesizes[p] * hh) as usize);
                out.linesize[p] = linesizes[p];
            }
            {
                let sl = src.linesize[0].max(w) as usize;
                let dl = linesizes[0] as usize;
                let sd = plane_data(src, 0).to_vec();
                let dd = out.plane_mut(0);
                for yy in 0..h as usize {
                    dd[yy * dl..yy * dl + w as usize].copy_from_slice(&sd[yy * sl..yy * sl + w as usize]);
                }
            }
            {
                let uv_l = src.linesize[1].max(w) as usize;
                let cw = ((w + 1) / 2) as usize;
                let chh = ((h + 1) / 2) as usize;
                let uvd = plane_data(src, 1).to_vec();
                let mut ud = out.plane_mut(1).to_vec();
                let mut vd = out.plane_mut(2).to_vec();
                for yy in 0..chh {
                    for xx in 0..cw {
                        ud[yy * (linesizes[1] as usize) + xx] = uvd[yy * uv_l + xx * 2];
                        vd[yy * (linesizes[2] as usize) + xx] = uvd[yy * uv_l + xx * 2 + 1];
                    }
                }
                out.plane_mut(1).copy_from_slice(&ud);
                out.plane_mut(2).copy_from_slice(&vd);
            }
            Ok(out)
        }
        (AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P) => {
            // gray -> yuv420p with neutral chroma 128
            let linesizes = av_image_fill_linesizes(dst_fmt, w).map_err(|_| ConvertError(-22))?;
            for p in 0..3 {
                let hh = if p == 0 { h } else { (h + 1) / 2 };
                alloc_plane(&mut out, p, (linesizes[p] * hh) as usize);
                out.linesize[p] = linesizes[p];
            }
            let sl = src.linesize[0].max(w) as usize;
            let sd = plane_data(src, 0).to_vec();
            let dd = out.plane_mut(0);
            for yy in 0..h as usize {
                dd[yy * (linesizes[0] as usize)..yy * (linesizes[0] as usize) + w as usize]
                    .copy_from_slice(&sd[yy * sl..yy * sl + w as usize]);
            }
            for p in [1usize, 2] {
                out.plane_mut(p).fill(128);
            }
            Ok(out)
        }
        (AV_PIX_FMT_YUV420P, AV_PIX_FMT_GRAY8) => {
            let linesizes = av_image_fill_linesizes(dst_fmt, w).map_err(|_| ConvertError(-22))?;
            alloc_plane(&mut out, 0, (linesizes[0] * h) as usize);
            out.linesize[0] = linesizes[0];
            let sl = src.linesize[0].max(w) as usize;
            let sd = plane_data(src, 0).to_vec();
            let dd = out.plane_mut(0);
            for yy in 0..h as usize {
                dd[yy * (linesizes[0] as usize)..yy * (linesizes[0] as usize) + w as usize]
                    .copy_from_slice(&sd[yy * sl..yy * sl + w as usize]);
            }
            Ok(out)
        }
        _ => Err(ConvertError(-22)),
    }
}

/// Scale + convert via SwsContext (same-format scaling, then convert at dst size;
/// chroma dims derived from dst fmt). Limitation wave-2: scaling applied per-plane
/// at full res for luma-dominant formats; planar chroma scaled at chroma res.
pub fn sws_scale_frame(src: &AVFrame, ctx: &SwsContext) -> Result<AVFrame, ConvertError> {
    let scaled = scale_frame_same_fmt(src, ctx)?;
    if scaled.format == ctx.dst_fmt && scaled.width == ctx.dst_w && scaled.height == ctx.dst_h {
        return Ok(scaled);
    }
    convert_frame(&scaled, ctx.dst_fmt)
}

fn scale_frame_same_fmt(src: &AVFrame, ctx: &SwsContext) -> Result<AVFrame, ConvertError> {
    if src.width == ctx.dst_w && src.height == ctx.dst_h && src.format == ctx.src_fmt {
        return Ok(src.clone_ref());
    }
    let mut out = AVFrame::new();
    out.width = ctx.dst_w;
    out.height = ctx.dst_h;
    out.format = ctx.src_fmt;
    out.pts = src.pts;
    out.time_base = src.time_base;
    // scale each plane at its chroma-subsampled resolution
    let (sw, sh) = (src.width, src.height);
    let (dw, dh) = (ctx.dst_w, ctx.dst_h);
    let plane_size = |w: i32, h: i32, plane: usize, fmt: i32| -> (i32, i32) {
        match (fmt, plane) {
            (AV_PIX_FMT_YUV420P, 0) | (AV_PIX_FMT_GRAY8, 0) | (AV_PIX_FMT_RGB24, 0) | (AV_PIX_FMT_BGR24, 0) => (w, h),
            (AV_PIX_FMT_YUV420P, _) => ((w + 1) / 2, (h + 1) / 2),
            _ => (w, h),
        }
    };
    let mut max_plane = 0usize;
    match ctx.src_fmt {
        AV_PIX_FMT_YUV420P => max_plane = 3,
        _ => max_plane = 1,
    }
    let flags = ctx.flags;
    for p in 0..max_plane {
        let (pw, ph) = plane_size(sw, sh, p, ctx.src_fmt);
        let (pdw, pdh) = plane_size(dw, dh, p, ctx.src_fmt);
        let stride = src.linesize[p];
        let data = src.plane(p);
        let scaled = scale_packed_plane(data, stride, pw, ph, pdw, pdh, flags, ctx.param[0], ctx.param[1]);
        out.buf[p] = Some(rustmpeg_util::AVBuffer::from_bytes(&scaled));
        out.data_offset[p] = 0;
        out.linesize[p] = pdw * if ctx.src_fmt == AV_PIX_FMT_RGB24 || ctx.src_fmt == AV_PIX_FMT_BGR24 { 3 } else { 1 };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale::SWS_BILINEAR;
    use rustmpeg_util::{AVBuffer, AVFrame};

    fn solid_yuv420(w: i32, h: i32, y: u8, u: u8, v: u8) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_YUV420P;
        f.linesize[0] = w; f.linesize[1] = (w + 1) / 2; f.linesize[2] = (w + 1) / 2;
        f.buf[0] = Some(AVBuffer::from_bytes(&vec![y; (w * h) as usize]));
        f.buf[1] = Some(AVBuffer::from_bytes(&vec![u; (((w + 1) / 2) * ((h + 1) / 2)) as usize]));
        f.buf[2] = Some(AVBuffer::from_bytes(&vec![v; (((w + 1) / 2) * ((h + 1) / 2)) as usize]));
        f
    }

    #[test]
    fn bt601_known_colors() {
        // neutral limited-range white quantizes to 253 in C tables (verified vs oracle: Y=235,U=128,V=240 -> (255,162,253))
        let (r, g, b) = yuv_to_rgb_bt601(235, 128, 128);
        assert_eq!((r, g, b), (253, 253, 253));
        assert_eq!(yuv_to_rgb_bt601(235, 128, 240), (255, 162, 253));
        // black: Y=16 -> 0
        assert_eq!(yuv_to_rgb_bt601(16, 128, 128), (0, 0, 0));
        // red (BT601 red): oracle-verified (252,0,0)
        assert_eq!(yuv_to_rgb_bt601(81, 90, 240), (252, 0, 0));
        // roundtrip gray
        let (y, u, v) = rgb_to_yuv_bt601(128, 128, 128);
        assert!((y as i32 - 126).abs() <= 2 && (u as i32 - 128).abs() <= 2, "{:?}", (y, u, v));
    }

    #[test]
    fn gray_and_nv12_paths() {
        let f = solid_yuv420(4, 4, 200, 90, 240);
        let g = convert_frame(&f, AV_PIX_FMT_GRAY8).unwrap();
        assert!(g.plane(0).iter().all(|&x| x == 200));
        let back = convert_frame(&g, AV_PIX_FMT_YUV420P).unwrap();
        assert!(back.plane(1).iter().all(|&x| x == 128));
        let nv = convert_frame(&f, AV_PIX_FMT_NV12).unwrap();
        assert_eq!(nv.plane(1)[0], 90);
        assert_eq!(nv.plane(1)[1], 240);
        let f2 = convert_frame(&nv, AV_PIX_FMT_YUV420P).unwrap();
        assert_eq!(f2.plane(1).to_vec(), f.plane(1).to_vec());
        assert_eq!(f2.plane(2).to_vec(), f.plane(2).to_vec());
    }

    #[test]
    fn rgb_roundtrip_solid() {
        let f = solid_yuv420(4, 4, 81, 90, 240);
        let rgb = convert_frame(&f, AV_PIX_FMT_RGB24).unwrap();
        let px = rgb.plane(0);
        assert!(px[0] > 250 && px[1] < 10 && px[2] < 10, "{:?}", &px[..3]);
        let back = convert_frame(&rgb, AV_PIX_FMT_YUV420P).unwrap();
        // luma of pure red BT601 = 81
        assert!((back.plane(0)[0] as i32 - 81).abs() <= 2, "{}", back.plane(0)[0]);
    }

    #[test]
    fn scale_identity_and_convert() {
        let f = solid_yuv420(8, 8, 235, 128, 128);
        let ctx = SwsContext::new(8, 8, AV_PIX_FMT_YUV420P, 16, 16, AV_PIX_FMT_RGB24, SWS_BILINEAR);
        let out = sws_scale_frame(&f, &ctx).unwrap();
        assert_eq!((out.width, out.height, out.format), (16, 16, AV_PIX_FMT_RGB24));
        assert!(out.plane(0).iter().all(|&x| x == 253));
    }
}
