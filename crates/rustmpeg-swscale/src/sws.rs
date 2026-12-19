//! Context initialisation and conversion dispatch - the scalar core of
//! `libswscale/swscale.c` + `utils.c` (`sws_init_context`), restricted to the
//! formats this crate implements.
//!
//! The dispatch order mirrors `ff_sws_init_single_context`:
//! 1. unscaled direct converters (`ff_get_unscaled_swscale`, yuv2rgb.c),
//! 2. otherwise the general scaler graph (hscale -> vscale -> output).

use crate::fmt;
use crate::fmt::desc;
use crate::scale::{SwsContext, SWS_ACCURATE_RND, SWS_BICUBIC};
use crate::unscaled::{self, SrcPlane};
use crate::yuv2rgb::{self, Yuv2RgbTables};
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwsError(pub i32);

/// Dither selection (subset of `SwsDither`; the CLI default is AUTO).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dither {
    None,
    Auto,
    Bayer,
}

/// Output plane storage used by the converters.
pub struct PlaneBufs {
    pub data: [Vec<u8>; 4],
    pub stride: [i32; 4],
}

impl PlaneBufs {
    pub fn new(w: i32, h: i32, fmt: i32) -> Result<Self, SwsError> {
        let stride = av_image_fill_linesizes(fmt, w).map_err(|_| SwsError(-22))?;
        let sizes = av_image_fill_plane_sizes(fmt, h, &stride).map_err(|_| SwsError(-22))?;
        let mut data: [Vec<u8>; 4] = Default::default();
        for p in 0..4 {
            if sizes[p] > 0 {
                data[p] = vec![0u8; sizes[p] as usize];
            }
        }
        Ok(Self { data, stride })
    }

    pub fn into_frame(self, w: i32, h: i32, fmt: i32) -> AVFrame {
        let mut out = AVFrame::new();
        out.width = w;
        out.height = h;
        out.format = fmt;
        for p in 0..4 {
            out.linesize[p] = self.stride[p];
            if !self.data[p].is_empty() {
                out.buf[p] = Some(AVBuffer::from_bytes(&self.data[p]));
                out.data_offset[p] = 0;
            }
        }
        out
    }
}

/// Internal negotiated conversion state.
#[derive(Debug, Clone)]
pub struct Sws {
    pub src_w: i32,
    pub src_h: i32,
    pub dst_w: i32,
    pub dst_h: i32,
    pub src_fmt: i32,
    pub dst_fmt: i32,
    pub flags: i32,
    pub param: [f64; 2],
    pub src_range: bool,
    pub dst_range: bool,
    pub dither: Dither,
    pub chr_src_h_sub: i32,
    pub chr_src_v_sub: i32,
    pub chr_dst_h_sub: i32,
    pub chr_dst_v_sub: i32,
    pub chr_src_w: i32,
    pub chr_src_h: i32,
    pub chr_dst_w: i32,
    pub chr_dst_h: i32,
    pub src_bpc: i32,
    pub dst_bpc: i32,
    pub need_alpha: bool,
    pub full_chr_h_int: bool,
    pub lum_x_inc: i64,
    pub lum_y_inc: i64,
    pub chr_x_inc: i64,
    pub chr_y_inc: i64,
    pub op: Op,
}

/// Which unscaled YUV -> packed RGB converter family `ff_yuv2rgb_get_func_ptr`
/// selects for the destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectConv {
    /// 24/32-bit RGB (`yuv2rgb_c_24_*`, `yuv2rgb_c_32`, `yuva2*`).
    Byte,
    /// 15/16/12-bit ordered dither converters.
    Dither(crate::yuv2rgb::DitherTarget),
}

#[derive(Debug, Clone)]
pub enum Op {
    /// `planarCopyWrapper`
    CopyPlanar,
    /// `packedCopyWrapper`
    CopyPacked,
    /// unscaled direct YUV -> packed RGB (`ff_yuv2rgb_get_func_ptr`)
    Yuv2Rgb {
        tables: Yuv2RgbTables,
        yuv420: bool,
        conv: DirectConv,
    },
    /// `bgr24ToYv12Wrapper`
    Bgr24ToYv12 { rgb2yuv: unscaled::Rgb2YuvTable },
    /// `planarToNv12Wrapper`
    PlanarToNv12 { swap_chroma: bool },
    /// `nv12ToPlanarWrapper`
    Nv12ToPlanar { swap_chroma: bool },
    /// `planarToYuy2Wrapper` / `planarToUyvyWrapper` /
    /// `yuv422pToYuy2Wrapper` / `yuv422pToUyvyWrapper`
    PlanarToPackedYuv { uyvy: bool, vert_lum_per_chroma: i32 },
    /// `yuyvToYuv420Wrapper` / `uyvyToYuv420Wrapper` /
    /// `yuyvToYuv422Wrapper` / `uyvyToYuv422Wrapper`
    PackedYuvToPlanar { uyvy: bool, yuv420: bool },
    /// `planarToNv24Wrapper`
    PlanarToNv24 { swap_chroma: bool },
    /// `nv24ToPlanarWrapper`
    Nv24ToPlanar { swap_chroma: bool },
    /// `nv24ToYuv420Wrapper`
    Nv24ToYuv420 { swap_chroma: bool },
    /// `yvu9ToYv12Wrapper` (YUV410P -> YUV420P/YUVA420P)
    Yvu9,
    /// `bswap_16bpc` / `bswap_32bpc` (byte swap, `bytes` per sample)
    Bswap { bytes: usize },
    /// `planarToP01xWrapper` / `planar8ToP01xleWrapper`
    P01x { eight_bit: bool },
    /// `rgbToRgbWrapper`
    RgbToRgb { conv: crate::rgbconv::RgbConv },
    /// `planarRgbToRgbWrapper`
    PlanarRgbToRgb,
    /// `planarRgbaToRgbWrapper`
    PlanarRgbaToRgb,
    /// `planarRgbToplanarRgbWrapper`
    PlanarRgbToPlanarRgb,
    /// `planarRgb16ToRgb16Wrapper`
    PlanarRgb16ToRgb16,
    /// `Rgb16ToPlanarRgb16Wrapper`
    Rgb16ToPlanarRgb16,
    /// `rgbToPlanarRgbWrapper`
    RgbToPlanarRgb,
    /// `rgbToPlanarRgbaWrapper`
    RgbToPlanarRgba,
    /// `palToRgbWrapper`
    PalToRgb,
    /// `palToGbrpWrapper`
    PalToGbrp,
    /// `bayer_to_rgb24_wrapper`
    BayerToRgb24 { pat: crate::bayer::BayerPattern, depth: crate::bayer::BayerDepth },
    /// `bayer_to_rgb48_wrapper`
    BayerToRgb48 { pat: crate::bayer::BayerPattern, depth: crate::bayer::BayerDepth },
    /// `bayer_to_yv12_wrapper`
    BayerToYv12 {
        pat: crate::bayer::BayerPattern,
        depth: crate::bayer::BayerDepth,
        rgb2yuv: unscaled::Rgb2YuvTable,
    },
    /// general scaler graph
    General(Box<crate::general::GeneralCtx>),
}

fn is_planar_gray(fmt: i32) -> bool {
    fmt::is_gray(fmt) && !fmt::is_alpha(fmt)
}

/// `handle_jpeg`: gray formats (and YUVJ) are full range.
fn is_jpeg_range(fmt: i32) -> bool {
    fmt::is_gray(fmt)
        || matches!(
            fmt,
            AV_PIX_FMT_YUVJ420P | AV_PIX_FMT_YUVJ444P
        )
}

fn even(v: i32) -> bool {
    v & 1 == 0
}

impl Sws {
    /// `sws_init_context` subset. Returns the negotiated converter.
    pub fn init(
        src_w: i32,
        src_h: i32,
        src_fmt: i32,
        dst_w: i32,
        dst_h: i32,
        dst_fmt: i32,
        flags_in: i32,
        param: [f64; 2],
    ) -> Result<Self, SwsError> {
        if src_w < 1 || src_h < 1 || dst_w < 1 || dst_h < 1 {
            return Err(SwsError(-22));
        }
        desc(src_fmt).ok_or(SwsError(-22))?;
        desc(dst_fmt).ok_or(SwsError(-22))?;

        let mut flags = flags_in;
        // default scaler when none selected
        let scaler_mask = crate::scale::SWS_SCALER_MASK;
        if flags & scaler_mask == 0 {
            flags |= SWS_BICUBIC;
        } else if (flags & scaler_mask).count_ones() > 1 {
            return Err(SwsError(-22));
        }
        let unscaled = src_w == dst_w && src_h == dst_h;

        let (mut chr_src_h_sub, chr_src_v_sub) = fmt::chroma_sub_sample(src_fmt);
        let (mut chr_dst_h_sub, chr_dst_v_sub) = fmt::chroma_sub_sample(dst_fmt);

        // For any RGB destination with odd width (or non-subsampled input
        // chroma), swscale forces full chroma interpolation.
        let mut full_chr_h_int = flags & crate::scale::SWS_FULL_CHR_H_INT != 0;
        if fmt::is_any_rgb(dst_fmt) && !full_chr_h_int {
            if dst_w & 1 != 0 {
                full_chr_h_int = true;
                flags |= crate::scale::SWS_FULL_CHR_H_INT;
            }
            if chr_src_h_sub == 0 && chr_src_v_sub == 0 {
                full_chr_h_int = true;
                flags |= crate::scale::SWS_FULL_CHR_H_INT;
            }
        }
        // Reuse chroma for 2 pixels RGB/BGR unless the user wants full chroma
        // interpolation *and* the destination has a full-chroma writer
        // (utils.c). The formats with one are listed by upstream; everything
        // else (15/16/12-bit RGB, YA8, ...) silently loses the flag.
        if flags & crate::scale::SWS_FULL_CHR_H_INT != 0
            && fmt::is_any_rgb(dst_fmt)
            && !fmt::is_planar_rgb(dst_fmt)
            && !matches!(
                dst_fmt,
                AV_PIX_FMT_RGBA
                    | AV_PIX_FMT_ARGB
                    | AV_PIX_FMT_BGRA
                    | AV_PIX_FMT_ABGR
                    | AV_PIX_FMT_RGB24
                    | AV_PIX_FMT_BGR24
                    | crate::fmt::AV_PIX_FMT_RGBA64LE
                    | crate::fmt::AV_PIX_FMT_RGBA64BE
                    | crate::fmt::AV_PIX_FMT_BGRA64LE
                    | crate::fmt::AV_PIX_FMT_BGRA64BE
                    | AV_PIX_FMT_RGB48LE
                    | AV_PIX_FMT_RGB48BE
                    | crate::fmt::AV_PIX_FMT_BGR48LE
                    | crate::fmt::AV_PIX_FMT_BGR48BE
                    | crate::fmt::AV_PIX_FMT_BGR4_BYTE
                    | crate::fmt::AV_PIX_FMT_RGB4_BYTE
                    | crate::fmt::AV_PIX_FMT_BGR8
                    | crate::fmt::AV_PIX_FMT_RGB8
                    | crate::fmt::AV_PIX_FMT_X2RGB10LE
                    | crate::fmt::AV_PIX_FMT_X2BGR10LE
            )
        {
            flags &= !crate::scale::SWS_FULL_CHR_H_INT;
            full_chr_h_int = false;
        }
        if fmt::is_any_rgb(dst_fmt) && !full_chr_h_int {
            chr_dst_h_sub = 1;
        }
        // TEMP probe: force non-full for 15/16-bit RGB
        if matches!(dst_fmt, 36|37|38|39|40|41|42|43|52|53|54|55) { full_chr_h_int = false; chr_dst_h_sub = 1; }

        // Drop every other pixel for chroma calculation unless the user wants
        // full chroma input (utils.c).
        if fmt::is_any_rgb(src_fmt)
            && src_w & 1 == 0
            && flags & crate::scale::SWS_FULL_CHR_H_INP == 0
            && ((dst_w >> chr_dst_h_sub) <= (src_w >> 1)
                || flags & crate::scale::SWS_FAST_BILINEAR != 0)
        {
            chr_src_h_sub = 1;
        }

        let chr_src_w = (src_w + (1 << chr_src_h_sub) - 1) >> chr_src_h_sub;
        let chr_src_h = (src_h + (1 << chr_src_v_sub) - 1) >> chr_src_v_sub;
        let chr_dst_w = (dst_w + (1 << chr_dst_h_sub) - 1) >> chr_dst_h_sub;
        let chr_dst_h = (dst_h + (1 << chr_dst_v_sub) - 1) >> chr_dst_v_sub;

        let src_bpc = fmt::depth(src_fmt).max(8);
        let dst_bpc = fmt::depth(dst_fmt).max(8);
        let need_alpha = fmt::is_alpha(src_fmt) && fmt::is_alpha(dst_fmt);

        // `sws_init_context`: sws->src_range |= handle_jpeg(src_format) and
        // the same for the destination (gray formats are JPEG/full range by
        // convention). RGB formats then have their range forced to limited
        // by `range_override_needed()` in sws_setColorspaceDetails.
        let mut src_range = is_jpeg_range(src_fmt);
        let mut dst_range = is_jpeg_range(dst_fmt);
        if !fmt::is_yuv(src_fmt) && !fmt::is_gray(src_fmt) {
            src_range = false;
        }
        if !fmt::is_yuv(dst_fmt) && !fmt::is_gray(dst_fmt) {
            dst_range = false;
        }

        let lum_x_inc = (((src_w as i64) << 16) + (dst_w >> 1) as i64) / dst_w as i64;
        let lum_y_inc = (((src_h as i64) << 16) + (dst_h >> 1) as i64) / dst_h as i64;
        let chr_x_inc = (((chr_src_w as i64) << 16) + (chr_dst_w >> 1) as i64) / chr_dst_w as i64;
        let chr_y_inc = (((chr_src_h as i64) << 16) + (chr_dst_h >> 1) as i64) / chr_dst_h as i64;

        let mut ctx = Self {
            src_w,
            src_h,
            dst_w,
            dst_h,
            src_fmt,
            dst_fmt,
            flags,
            param,
            src_range,
            dst_range,
            dither: Dither::Auto,
            chr_src_h_sub,
            chr_src_v_sub,
            chr_dst_h_sub,
            chr_dst_v_sub,
            chr_src_w,
            chr_src_h,
            chr_dst_w,
            chr_dst_h,
            src_bpc,
            dst_bpc,
            need_alpha,
            full_chr_h_int,
            lum_x_inc,
            lum_y_inc,
            chr_x_inc,
            chr_y_inc,
            op: Op::CopyPlanar,
        };

        if let Some(op) = ctx.try_unscaled(unscaled) {
            ctx.op = op;
            return Ok(ctx);
        }
        let general = crate::general::GeneralCtx::init(&ctx)?;
        ctx.op = Op::General(Box::new(general));
        Ok(ctx)
    }

    /// `ff_get_unscaled_swscale` for the formats this crate supports.
    fn try_unscaled(&mut self, unscaled: bool) -> Option<Op> {
        let src_fmt = self.src_fmt;
        let dst_fmt = self.dst_fmt;
        let flags = self.flags;

        // The unscaled converters are only eligible when the ranges match or
        // the destination is RGB (`ff_sws_init_single_context`); float and
        // Bayer sources are exempt too.
        if !(self.src_range == self.dst_range
            || fmt::is_any_rgb(dst_fmt)
            || fmt::is_float(src_fmt)
            || fmt::is_float(dst_fmt)
            || fmt::is_bayer(src_fmt))
        {
            return None;
        }

        if !unscaled {
            return None;
        }

        // yv12_to_nv12 / yv12_to_nv21
        if (src_fmt == AV_PIX_FMT_YUV420P || src_fmt == AV_PIX_FMT_YUVA420P)
            && (dst_fmt == AV_PIX_FMT_NV12 || dst_fmt == AV_PIX_FMT_NV21)
        {
            return Some(Op::PlanarToNv12 {
                swap_chroma: dst_fmt == AV_PIX_FMT_NV21,
            });
        }

        // yv24_to_nv24 / yv24_to_nv42
        if (src_fmt == AV_PIX_FMT_YUV444P || src_fmt == AV_PIX_FMT_YUVA444P)
            && (dst_fmt == fmt::AV_PIX_FMT_NV24 || dst_fmt == fmt::AV_PIX_FMT_NV42)
        {
            return Some(Op::PlanarToNv24 {
                swap_chroma: dst_fmt == fmt::AV_PIX_FMT_NV42,
            });
        }

        // nv12_to_yv12 / nv21_to_yv12
        if dst_fmt == AV_PIX_FMT_YUV420P
            && (src_fmt == AV_PIX_FMT_NV12 || src_fmt == AV_PIX_FMT_NV21)
        {
            return Some(Op::Nv12ToPlanar {
                swap_chroma: src_fmt == AV_PIX_FMT_NV21,
            });
        }

        // nv24_to_yv24 / nv42_to_yv24
        if dst_fmt == AV_PIX_FMT_YUV444P
            && (src_fmt == fmt::AV_PIX_FMT_NV24 || src_fmt == fmt::AV_PIX_FMT_NV42)
        {
            return Some(Op::Nv24ToPlanar {
                swap_chroma: src_fmt == fmt::AV_PIX_FMT_NV42,
            });
        }

        // yuv2bgr: YUV420P/YUV422P/YUVA420P -> any RGB (even dst height, no
        // accurate rounding, AUTO/BAYER dither). With an alpha source the
        // selected C converter is the `yuva2*` variant.
        if (src_fmt == AV_PIX_FMT_YUV420P
            || src_fmt == AV_PIX_FMT_YUV422P
            || src_fmt == AV_PIX_FMT_YUVA420P)
            && fmt::is_any_rgb(dst_fmt)
            && flags & SWS_ACCURATE_RND == 0
            && matches!(self.dither, Dither::Bayer | Dither::Auto)
            && even(self.dst_h)
        {
            if let Some((tables, conv)) = self.try_yuv2rgb_tables() {
                return Some(Op::Yuv2Rgb {
                    tables,
                    yuv420: src_fmt == AV_PIX_FMT_YUV420P || src_fmt == AV_PIX_FMT_YUVA420P,
                    conv,
                });
            }
        }

        // yuv420p1x_to_p01x / yuv420p_to_p01xle
        if (src_fmt == AV_PIX_FMT_YUV420P10LE
            || src_fmt == fmt::AV_PIX_FMT_YUVA420P10LE
            || src_fmt == fmt::AV_PIX_FMT_YUV420P12LE
            || src_fmt == fmt::AV_PIX_FMT_YUV420P14LE
            || src_fmt == fmt::AV_PIX_FMT_YUV420P16LE
            || src_fmt == fmt::AV_PIX_FMT_YUVA420P16LE)
            && (dst_fmt == AV_PIX_FMT_P010LE || dst_fmt == fmt::AV_PIX_FMT_P016LE)
        {
            return Some(Op::P01x { eight_bit: false });
        }
        if (src_fmt == AV_PIX_FMT_YUV420P || src_fmt == AV_PIX_FMT_YUVA420P)
            && (dst_fmt == AV_PIX_FMT_P010LE || dst_fmt == fmt::AV_PIX_FMT_P016LE)
        {
            return Some(Op::P01x { eight_bit: true });
        }

        // yvu9ToYv12Wrapper
        if src_fmt == AV_PIX_FMT_YUV410P
            && self.dst_h & 3 == 0
            && (dst_fmt == AV_PIX_FMT_YUV420P || dst_fmt == AV_PIX_FMT_YUVA420P)
            && flags & crate::scale::SWS_BITEXACT == 0
        {
            return Some(Op::Yvu9);
        }

        // bgr24toYV12
        if src_fmt == AV_PIX_FMT_BGR24
            && dst_fmt == AV_PIX_FMT_YUV420P
            && flags & SWS_ACCURATE_RND == 0
            && even(self.dst_w)
        {
            let rgb2yuv = unscaled::fill_rgb2yuv_table(fmt::get_coefficients(fmt::SWS_CS_DEFAULT));
            return Some(Op::Bgr24ToYv12 { rgb2yuv });
        }

        // RGB/BGR -> RGB/BGR (no dither needed forms) via rgbToRgbWrapper
        let needs_dither = fmt::is_any_rgb(dst_fmt)
            && fmt::bits_per_pixel(dst_fmt) < 24
            && (fmt::bits_per_pixel(dst_fmt) < fmt::bits_per_pixel(src_fmt)
                || !fmt::is_any_rgb(src_fmt));
        if fmt::is_any_rgb(src_fmt)
            && fmt::is_any_rgb(dst_fmt)
            && (!needs_dither
                || flags & (crate::scale::SWS_FAST_BILINEAR | crate::scale::SWS_POINT) != 0)
        {
            if let Some(conv) = crate::rgbconv::find_rgb_conv(
                src_fmt,
                dst_fmt,
                flags & crate::scale::SWS_BITEXACT != 0,
            ) {
                return Some(Op::RgbToRgb { conv });
            }
        }

        // RGB to planar RGB: GBRP <-> GBRAP (planarRgbToplanarRgbWrapper)
        if fmt::is_gbrp_gbrap_pair(src_fmt, dst_fmt) {
            return Some(Op::PlanarRgbToPlanarRgb);
        }
        // GBRP -> byte RGB (planarRgbToRgbWrapper)
        if src_fmt == AV_PIX_FMT_GBRP && fmt::is_byte_rgb(dst_fmt) {
            return Some(Op::PlanarRgbToRgb);
        }
        // GBRAP -> byte RGB (planarRgbaToRgbWrapper)
        if src_fmt == AV_PIX_FMT_GBRAP && fmt::is_byte_rgb(dst_fmt) {
            return Some(Op::PlanarRgbaToRgb);
        }
        // RGB48/64 -> planar RGB16 (Rgb16ToPlanarRgb16Wrapper)
        if fmt::is_rgb16_packed(src_fmt) && fmt::is_planar_rgb16(dst_fmt) {
            return Some(Op::Rgb16ToPlanarRgb16);
        }
        // X2RGB10 -> planar RGB16 (Rgb16ToPlanarRgb16Wrapper,
        // packed30togbra10)
        if fmt::depth(src_fmt) >= 10
            && fmt::is_planar_rgb(dst_fmt)
            && !fmt::is_float(dst_fmt)
            && matches!(src_fmt, fmt::AV_PIX_FMT_X2RGB10LE | fmt::AV_PIX_FMT_X2BGR10LE)
        {
            return Some(Op::Rgb16ToPlanarRgb16);
        }
        // planar RGB16 -> RGB48/64 (planarRgb16ToRgb16Wrapper)
        if fmt::is_planar_rgb16(src_fmt) && fmt::is_rgb16_packed(dst_fmt) {
            return Some(Op::PlanarRgb16ToRgb16);
        }
        // planar RGB16 -> X2RGB10 (planarRgb16ToRgb16Wrapper, gbr16ptopacked30)
        if fmt::depth(dst_fmt) >= 10
            && fmt::is_planar_rgb(src_fmt)
            && !fmt::is_float(src_fmt)
            && matches!(dst_fmt, fmt::AV_PIX_FMT_X2RGB10LE | fmt::AV_PIX_FMT_X2BGR10LE)
        {
            return Some(Op::PlanarRgb16ToRgb16);
        }
        // packed 8-bit RGB -> GBRP / GBRAP
        if fmt::depth(src_fmt) == 8 && fmt::is_packed_rgb(src_fmt) && dst_fmt == AV_PIX_FMT_GBRP
        {
            return Some(Op::RgbToPlanarRgb);
        }
        if fmt::depth(src_fmt) == 8 && fmt::is_packed_rgb(src_fmt) && dst_fmt == AV_PIX_FMT_GBRAP
        {
            return Some(Op::RgbToPlanarRgba);
        }

        // paletted / pseudo-paletted sources
        if fmt::use_pal(src_fmt) {
            match dst_fmt {
                AV_PIX_FMT_GBRP | AV_PIX_FMT_GBRAP => return Some(Op::PalToGbrp),
                _ => {
                    if fmt::is_byte_rgb(dst_fmt) {
                        return Some(Op::PalToRgb);
                    }
                }
            }
        }

        // Bayer sources
        if let Some((pat, depth)) = bayer_kind(src_fmt) {
            if dst_fmt == AV_PIX_FMT_RGB24 {
                return Some(Op::BayerToRgb24 { pat, depth });
            } else if dst_fmt == AV_PIX_FMT_RGB48LE {
                return Some(Op::BayerToRgb48 { pat, depth });
            } else if dst_fmt == AV_PIX_FMT_YUV420P {
                let rgb2yuv =
                    unscaled::fill_rgb2yuv_table(fmt::get_coefficients(fmt::SWS_CS_DEFAULT));
                return Some(Op::BayerToYv12 { pat, depth, rgb2yuv });
            }
        }

        // yuv422p_to_yuy2 / yuv422p_to_uyvy
        if src_fmt == AV_PIX_FMT_YUV422P {
            if dst_fmt == AV_PIX_FMT_YUYV422 {
                return Some(Op::PlanarToPackedYuv {
                    uyvy: false,
                    vert_lum_per_chroma: 1,
                });
            } else if dst_fmt == AV_PIX_FMT_UYVY422 {
                return Some(Op::PlanarToPackedYuv {
                    uyvy: true,
                    vert_lum_per_chroma: 1,
                });
            }
        }

        // LQ converters if -sws 0 or -sws 4
        if flags & (crate::scale::SWS_FAST_BILINEAR | crate::scale::SWS_POINT) != 0
            && (src_fmt == AV_PIX_FMT_YUV420P || src_fmt == AV_PIX_FMT_YUVA420P)
        {
            if dst_fmt == AV_PIX_FMT_YUYV422 {
                return Some(Op::PlanarToPackedYuv {
                    uyvy: false,
                    vert_lum_per_chroma: 2,
                });
            } else if dst_fmt == AV_PIX_FMT_UYVY422 {
                return Some(Op::PlanarToPackedYuv {
                    uyvy: true,
                    vert_lum_per_chroma: 2,
                });
            }
        }

        // yuyv_to_yuv420 / uyvy_to_yuv420 / yuyv_to_yuv422 / uyvy_to_yuv422
        if (src_fmt == AV_PIX_FMT_YUYV422 || src_fmt == AV_PIX_FMT_UYVY422)
            && (dst_fmt == AV_PIX_FMT_YUV420P
                || dst_fmt == AV_PIX_FMT_YUVA420P
                || dst_fmt == AV_PIX_FMT_YUV422P)
        {
            return Some(Op::PackedYuvToPlanar {
                uyvy: src_fmt == AV_PIX_FMT_UYVY422,
                yuv420: dst_fmt != AV_PIX_FMT_YUV422P,
            });
        }

        // nv24_to_yuv420p / nv42_to_yuv420p
        if dst_fmt == AV_PIX_FMT_YUV420P
            && (src_fmt == fmt::AV_PIX_FMT_NV24 || src_fmt == fmt::AV_PIX_FMT_NV42)
        {
            return Some(Op::Nv24ToYuv420 {
                swap_chroma: src_fmt == fmt::AV_PIX_FMT_NV42,
            });
        }

        // simple copy
        let same_sub = self.chr_dst_h_sub == self.chr_src_h_sub
            && self.chr_dst_v_sub == self.chr_src_v_sub;
        if src_fmt == dst_fmt
            || (fmt::is_planar_yuv(src_fmt) && is_planar_gray(dst_fmt))
            || (fmt::is_planar_yuv(dst_fmt) && is_planar_gray(src_fmt))
            || (is_planar_gray(dst_fmt) && is_planar_gray(src_fmt))
            || (fmt::is_planar_yuv(src_fmt)
                && fmt::is_planar_yuv(dst_fmt)
                && same_sub
                && fmt::is_semi_planar_yuv(src_fmt) == fmt::is_semi_planar_yuv(dst_fmt)
                && fmt::is_swapped_chroma(src_fmt) == fmt::is_swapped_chroma(dst_fmt))
        {
            if fmt::is_packed(src_fmt) {
                return Some(Op::CopyPacked);
            }
            return Some(Op::CopyPlanar);
        }

        // bswap 16 bits per pixel/component packed formats
        if fmt::is_endian_swap(fmt::BSWAP16_PAIRS, src_fmt, dst_fmt) {
            return Some(Op::Bswap { bytes: 2 });
        }

        // bswap 32 bits per pixel/component formats
        if fmt::is_endian_swap(fmt::BSWAP32_PAIRS, src_fmt, dst_fmt) {
            return Some(Op::Bswap { bytes: 4 });
        }
        None
    }

    fn try_yuv2rgb_tables(&self) -> Option<(Yuv2RgbTables, DirectConv)> {
        let bpp = fmt::bits_per_pixel(self.dst_fmt);
        let conv = match bpp {
            24 | 32 => DirectConv::Byte,
            12 => DirectConv::Dither(yuv2rgb::DitherTarget::Rgb444),
            15 => DirectConv::Dither(yuv2rgb::DitherTarget::Rgb555),
            16 => DirectConv::Dither(yuv2rgb::DitherTarget::Rgb565),
            _ => return None,
        };
        Some((
            yuv2rgb::yuv2rgb_c_init_tables(
                self.dst_fmt,
                self.src_fmt,
                fmt::get_coefficients(fmt::SWS_CS_DEFAULT),
                self.src_range,
                0,
                1 << 16,
                1 << 16,
            ),
            conv,
        ))
    }

    /// Convert a whole frame.
    pub fn convert(&self, src: &AVFrame) -> Result<AVFrame, SwsError> {
        let mut planes = PlaneBufs::new(self.dst_w, self.dst_h, self.dst_fmt)?;
        match &self.op {
            Op::CopyPlanar => self.run_planar_copy(src, &mut planes)?,
            Op::CopyPacked => self.run_packed_copy(src, &mut planes)?,
            Op::Yuv2Rgb { tables, yuv420, conv } => {
                self.run_yuv2rgb(src, &mut planes, tables, *yuv420, *conv)?
            }
            Op::Bgr24ToYv12 { rgb2yuv } => self.run_bgr24_to_yv12(src, &mut planes, rgb2yuv)?,
            Op::PlanarToNv12 { swap_chroma } => {
                self.run_planar_to_nv12(src, &mut planes, *swap_chroma)
            }
            Op::Nv12ToPlanar { swap_chroma } => {
                self.run_nv12_to_planar(src, &mut planes, *swap_chroma)
            }
            Op::PlanarToPackedYuv {
                uyvy,
                vert_lum_per_chroma,
            } => self.run_planar_to_packed_yuv(src, &mut planes, *uyvy, *vert_lum_per_chroma),
            Op::PackedYuvToPlanar { uyvy, yuv420 } => {
                self.run_packed_yuv_to_planar(src, &mut planes, *uyvy, *yuv420)
            }
            Op::PlanarToNv24 { swap_chroma } => {
                self.run_planar_to_nv24(src, &mut planes, *swap_chroma)
            }
            Op::Nv24ToPlanar { swap_chroma } => {
                self.run_nv24_to_planar(src, &mut planes, *swap_chroma)
            }
            Op::Nv24ToYuv420 { swap_chroma } => {
                self.run_nv24_to_yuv420(src, &mut planes, *swap_chroma)
            }
            Op::Yvu9 => self.run_yvu9(src, &mut planes),
            Op::Bswap { bytes } => self.run_bswap(src, &mut planes, *bytes),
            Op::P01x { eight_bit } => self.run_p01x(src, &mut planes, *eight_bit),
            Op::RgbToRgb { conv } => self.run_rgb_to_rgb(src, &mut planes, *conv),
            Op::PlanarRgbToRgb => self.run_planar_rgb_to_rgb(src, &mut planes),
            Op::PlanarRgbaToRgb => self.run_planar_rgba_to_rgb(src, &mut planes),
            Op::PlanarRgbToPlanarRgb => self.run_planar_rgb_to_planar_rgb(src, &mut planes),
            Op::PlanarRgb16ToRgb16 => self.run_planar_rgb16_to_rgb16(src, &mut planes),
            Op::Rgb16ToPlanarRgb16 => self.run_rgb16_to_planar_rgb16(src, &mut planes),
            Op::RgbToPlanarRgb => self.run_rgb_to_planar_rgb(src, &mut planes),
            Op::RgbToPlanarRgba => self.run_rgb_to_planar_rgba(src, &mut planes),
            Op::PalToRgb => self.run_pal_to_rgb(src, &mut planes),
            Op::PalToGbrp => self.run_pal_to_gbrp(src, &mut planes),
            Op::BayerToRgb24 { pat, depth } => {
                self.run_bayer_to_rgb24(src, &mut planes, *pat, *depth)
            }
            Op::BayerToRgb48 { pat, depth } => {
                self.run_bayer_to_rgb48(src, &mut planes, *pat, *depth)
            }
            Op::BayerToYv12 {
                pat,
                depth,
                rgb2yuv,
            } => self.run_bayer_to_yv12(src, &mut planes, *pat, *depth, rgb2yuv),
            Op::General(ctx) => ctx.run(src, &mut planes)?,
        }
        let mut dst = planes.into_frame(self.dst_w, self.dst_h, self.dst_fmt);
        dst.pts = src.pts;
        dst.time_base = src.time_base;
        dst.pkt_duration = src.pkt_duration;
        Ok(dst)
    }

    fn run_planar_copy(&self, src: &AVFrame, dst: &mut PlaneBufs) -> Result<(), SwsError> {
        let mut src_planes: [Option<SrcPlane<'_>>; 4] = [None, None, None, None];
        let mut src_stride = [0i32; 4];
        for p in 0..4 {
            if src.buf[p].is_some() {
                let data = src.plane(p);
                if !data.is_empty() {
                    src_planes[p] = Some(SrcPlane {
                        data,
                        stride: src.linesize[p] as i64,
                    });
                    src_stride[p] = src.linesize[p];
                }
            }
        }
        let [d0, d1, d2, d3] = &mut dst.data;
        unscaled::planar_copy(
            self.src_fmt,
            self.dst_fmt,
            self.src_w,
            src_planes,
            src_stride,
            [d0, d1, d2, d3],
            dst.stride,
            0,
            self.src_h,
            self.src_range,
            self.dst_range,
            self.dither != Dither::None,
        );
        Ok(())
    }

    fn run_packed_copy(&self, src: &AVFrame, dst: &mut PlaneBufs) -> Result<(), SwsError> {
        let sp = SrcPlane {
            data: src.plane(0),
            stride: src.linesize[0] as i64,
        };
        let linesize0 = av_image_fill_linesizes(self.src_fmt, self.src_w)
            .map_err(|_| SwsError(-22))?[0];
        unscaled::packed_copy(
            self.src_w,
            sp,
            &mut dst.data[0],
            dst.stride[0],
            0,
            self.src_h,
            linesize0,
        );
        Ok(())
    }

    fn run_yuv2rgb(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        tables: &Yuv2RgbTables,
        yuv420: bool,
        conv: DirectConv,
    ) -> Result<(), SwsError> {
        let src_rows = [
            yuv2rgb::PlaneRow {
                data: src.plane(0),
                stride: src.linesize[0] as i64,
            },
            yuv2rgb::PlaneRow {
                data: src.plane(1),
                stride: src.linesize[1] as i64,
            },
            yuv2rgb::PlaneRow {
                data: src.plane(2),
                stride: src.linesize[2] as i64,
            },
        ];
        match conv {
            DirectConv::Byte => {
                let alpha = if src.buf[3].is_some() {
                    Some(yuv2rgb::PlaneRow {
                        data: src.plane(3),
                        stride: src.linesize[3] as i64,
                    })
                } else {
                    None
                };
                yuv2rgb::yuv2rgb_direct(
                    tables,
                    src_rows,
                    alpha,
                    &mut dst.data[0],
                    dst.stride[0] as usize,
                    self.dst_w,
                    self.dst_h,
                    yuv420,
                    self.dst_fmt,
                );
            }
            DirectConv::Dither(target) => {
                yuv2rgb::yuv2rgb_direct_dither(
                    tables,
                    src_rows,
                    &mut dst.data[0],
                    dst.stride[0] as usize,
                    self.dst_w,
                    self.dst_h,
                    yuv420,
                    target,
                );
            }
        }
        Ok(())
    }

    fn run_bgr24_to_yv12(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        rgb2yuv: &unscaled::Rgb2YuvTable,
    ) -> Result<(), SwsError> {
        let src_stride = src.linesize[0] as usize;
        let lum_stride = dst.stride[0] as usize;
        let chrom_stride = dst.stride[1] as usize;
        let src_data = src.plane(0);
        let [y, u, v, _a] = &mut dst.data;
        unscaled::rgb24_to_yv12(
            src_data,
            src_stride,
            y,
            lum_stride,
            u,
            v,
            chrom_stride,
            self.src_w,
            self.src_h,
            rgb2yuv,
        );
        Ok(())
    }

    fn run_planar_to_nv12(&self, src: &AVFrame, dst: &mut PlaneBufs, swap_chroma: bool) {
        let [d0, d1, _d2, _d3] = &mut dst.data;
        unscaled::planar_to_nv12(
            src.plane(0),
            src.plane(1),
            src.plane(2),
            [src.linesize[0], src.linesize[1], src.linesize[2]],
            d0,
            d1,
            [dst.stride[0], dst.stride[1]],
            self.src_w,
            self.src_h,
            swap_chroma,
        );
    }

    fn run_nv12_to_planar(&self, src: &AVFrame, dst: &mut PlaneBufs, swap_chroma: bool) {
        let [d0, d1, d2, _d3] = &mut dst.data;
        unscaled::nv12_to_planar(
            src.plane(0),
            src.plane(1),
            [src.linesize[0], src.linesize[1]],
            d0,
            d1,
            d2,
            [dst.stride[0], dst.stride[1], dst.stride[2]],
            self.src_w,
            self.src_h,
            swap_chroma,
        );
    }

    fn run_planar_to_packed_yuv(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        uyvy: bool,
        vert_lum_per_chroma: i32,
    ) {
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        unscaled::planar_to_packed_yuv(
            src.plane(0),
            src.plane(1),
            src.plane(2),
            src.linesize[0],
            src.linesize[1],
            d0,
            dst.stride[0],
            self.src_w,
            self.src_h,
            uyvy,
            vert_lum_per_chroma,
        );
    }

    fn run_packed_yuv_to_planar(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        uyvy: bool,
        yuv420: bool,
    ) {
        let [d0, d1, d2, d3] = &mut dst.data;
        let alpha = if d3.is_empty() {
            None
        } else {
            Some((&mut d3[..], dst.stride[3]))
        };
        unscaled::packed_yuv_to_planar(
            src.plane(0),
            src.linesize[0],
            d0,
            d1,
            d2,
            alpha,
            dst.stride[0],
            dst.stride[1],
            self.src_w,
            self.src_h,
            uyvy,
            yuv420,
        );
    }

    fn run_planar_to_nv24(&self, src: &AVFrame, dst: &mut PlaneBufs, swap_chroma: bool) {
        let [d0, d1, _d2, _d3] = &mut dst.data;
        unscaled::planar_to_nv24(
            src.plane(0),
            src.plane(1),
            src.plane(2),
            [src.linesize[0], src.linesize[1], src.linesize[2]],
            d0,
            d1,
            [dst.stride[0], dst.stride[1]],
            self.src_w,
            self.src_h,
            self.chr_src_w,
            swap_chroma,
        );
    }

    fn run_nv24_to_planar(&self, src: &AVFrame, dst: &mut PlaneBufs, swap_chroma: bool) {
        let [d0, d1, d2, _d3] = &mut dst.data;
        unscaled::nv24_to_planar(
            src.plane(0),
            src.plane(1),
            [src.linesize[0], src.linesize[1]],
            d0,
            d1,
            d2,
            [dst.stride[0], dst.stride[1], dst.stride[2]],
            self.src_w,
            self.src_h,
            self.chr_src_w,
            swap_chroma,
        );
    }

    fn run_nv24_to_yuv420(&self, src: &AVFrame, dst: &mut PlaneBufs, swap_chroma: bool) {
        let [d0, d1, d2, _d3] = &mut dst.data;
        unscaled::nv24_to_yuv420(
            src.plane(0),
            src.plane(1),
            [src.linesize[0], src.linesize[1]],
            d0,
            d1,
            d2,
            [dst.stride[0], dst.stride[1], dst.stride[2]],
            self.src_w,
            self.src_h,
            swap_chroma,
        );
    }

    fn run_yvu9(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let [d0, d1, d2, _d3] = &mut dst.data;
        unscaled::copy_plane(
            src.plane(0),
            src.linesize[0],
            0,
            self.src_h,
            self.src_w,
            d0,
            dst.stride[0],
        );
        let chr_h = self.src_h >> 2;
        unscaled::planar2x(
            src.plane(1),
            d1,
            self.chr_src_w,
            chr_h,
            src.linesize[1],
            dst.stride[1],
        );
        unscaled::planar2x(
            src.plane(2),
            d2,
            self.chr_src_w,
            chr_h,
            src.linesize[2],
            dst.stride[2],
        );
    }

    fn run_bswap(&self, src: &AVFrame, dst: &mut PlaneBufs, bytes: usize) {
        let mut src_planes: [Option<SrcPlane<'_>>; 4] = [None, None, None, None];
        for p in 0..4 {
            if src.buf[p].is_some() {
                let data = src.plane(p);
                if !data.is_empty() {
                    src_planes[p] = Some(SrcPlane {
                        data,
                        stride: src.linesize[p] as i64,
                    });
                }
            }
        }
        let [d0, d1, d2, d3] = &mut dst.data;
        unscaled::bswap_planes(
            &src_planes,
            [d0, d1, d2, d3],
            dst.stride,
            bytes,
            self.chr_dst_v_sub,
            0,
            self.src_h,
        );
    }

    fn plane_set(src: &AVFrame) -> crate::rgbconv::PlaneSet<'_> {
        crate::rgbconv::PlaneSet {
            data: [src.plane(0), src.plane(1), src.plane(2), src.plane(3)],
            stride: [
                src.linesize[0],
                src.linesize[1],
                src.linesize[2],
                src.linesize[3],
            ],
        }
    }

    fn run_p01x(&self, src: &AVFrame, dst: &mut PlaneBufs, eight_bit: bool) {
        let [d0, d1, _d2, _d3] = &mut dst.data;
        if eight_bit {
            unscaled::planar8_to_p01xle(
                src.plane(0),
                src.plane(1),
                src.plane(2),
                [src.linesize[0], src.linesize[1], src.linesize[2]],
                d0,
                d1,
                [dst.stride[0], dst.stride[1]],
                self.src_w,
                self.src_h,
            );
        } else {
            unscaled::planar_to_p01x(
                src.plane(0),
                src.plane(1),
                src.plane(2),
                [src.linesize[0], src.linesize[1], src.linesize[2]],
                d0,
                d1,
                [dst.stride[0], dst.stride[1]],
                self.src_w,
                self.src_h,
                self.src_fmt,
                self.dst_fmt,
            );
        }
    }

    fn run_rgb_to_rgb(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        conv: crate::rgbconv::RgbConv,
    ) {
        let ps = Self::plane_set(src);
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        crate::rgbconv::rgb_to_rgb(
            &ps, d0, dst.stride[0], self.src_fmt, self.dst_fmt, self.src_w, self.src_h, conv,
        );
    }

    fn run_planar_rgb_to_rgb(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        crate::rgbconv::planar_rgb_to_rgb(
            &ps, d0, dst.stride[0], self.src_w, self.src_h, self.dst_fmt,
        );
    }

    fn run_planar_rgba_to_rgb(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        crate::rgbconv::planar_rgba_to_rgb(
            &ps, d0, dst.stride[0], self.src_w, self.src_h, self.dst_fmt,
        );
    }

    fn run_planar_rgb_to_planar_rgb(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, d1, d2, d3] = &mut dst.data;
        crate::rgbconv::planar_rgb_to_planar_rgb(
            &ps,
            [d0, d1, d2, d3],
            dst.stride,
            self.src_w,
            self.src_h,
            self.dst_fmt,
        );
    }

    fn run_planar_rgb16_to_rgb16(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        crate::rgbconv::planar_rgb16_to_rgb16(
            &ps, d0, dst.stride[0], self.src_w, self.src_h, self.src_fmt, self.dst_fmt,
        );
    }

    fn run_rgb16_to_planar_rgb16(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, d1, d2, d3] = &mut dst.data;
        crate::rgbconv::rgb16_to_planar_rgb16(
            &ps,
            [d0, d1, d2, d3],
            dst.stride,
            self.src_w,
            self.src_h,
            self.src_fmt,
            self.dst_fmt,
        );
    }

    fn run_rgb_to_planar_rgb(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, d1, d2, d3] = &mut dst.data;
        crate::rgbconv::rgb_to_planar_rgb(
            &ps,
            [d0, d1, d2, d3],
            dst.stride,
            self.src_w,
            self.src_h,
            self.src_fmt,
        );
    }

    fn run_rgb_to_planar_rgba(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let ps = Self::plane_set(src);
        let [d0, d1, d2, d3] = &mut dst.data;
        crate::rgbconv::rgb_to_planar_rgba(
            &ps,
            [d0, d1, d2, d3],
            dst.stride,
            self.src_w,
            self.src_h,
            self.src_fmt,
        );
    }

    fn run_pal_to_rgb(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let pal_src = if self.src_fmt == AV_PIX_FMT_PAL8 {
            Some(src.plane(1))
        } else {
            None
        };
        let pal = unscaled::update_palette(self.src_fmt, self.dst_fmt, pal_src);
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        unscaled::pal_to_rgb(
            self.src_fmt,
            self.dst_fmt,
            src.plane(0),
            d0,
            dst.stride[0],
            src.linesize[0],
            self.src_w,
            self.src_h,
            &pal,
        );
    }

    fn run_pal_to_gbrp(&self, src: &AVFrame, dst: &mut PlaneBufs) {
        let pal_src = if self.src_fmt == AV_PIX_FMT_PAL8 {
            Some(src.plane(1))
        } else {
            None
        };
        let pal = unscaled::update_palette(self.src_fmt, self.dst_fmt, pal_src);
        let [d0, d1, d2, d3] = &mut dst.data;
        unscaled::pal_to_gbrp(
            self.src_fmt,
            src.plane(0),
            src.linesize[0],
            d0,
            d1,
            d2,
            d3,
            dst.stride,
            self.src_w,
            self.src_h,
            &pal,
        );
    }

    fn run_bayer_to_rgb24(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        pat: crate::bayer::BayerPattern,
        depth: crate::bayer::BayerDepth,
    ) {
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        crate::bayer::bayer_to_rgb24(
            pat,
            depth,
            src.plane(0),
            src.linesize[0] as i64,
            d0,
            dst.stride[0] as i64,
            self.src_w,
            self.src_h,
        );
    }

    fn run_bayer_to_rgb48(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        pat: crate::bayer::BayerPattern,
        depth: crate::bayer::BayerDepth,
    ) {
        let [d0, _d1, _d2, _d3] = &mut dst.data;
        crate::bayer::bayer_to_rgb48(
            pat,
            depth,
            src.plane(0),
            src.linesize[0] as i64,
            d0,
            dst.stride[0] as i64,
            self.src_w,
            self.src_h,
        );
    }

    fn run_bayer_to_yv12(
        &self,
        src: &AVFrame,
        dst: &mut PlaneBufs,
        pat: crate::bayer::BayerPattern,
        depth: crate::bayer::BayerDepth,
        rgb2yuv: &unscaled::Rgb2YuvTable,
    ) {
        let [d0, d1, d2, _d3] = &mut dst.data;
        crate::bayer::bayer_to_yv12(
            pat,
            depth,
            src.plane(0),
            src.linesize[0] as i64,
            d0,
            d1,
            d2,
            [
                dst.stride[0] as i64,
                dst.stride[1] as i64,
                dst.stride[2] as i64,
            ],
            self.src_w,
            self.src_h,
            rgb2yuv,
        );
    }
}

/// Map a Bayer source format to its pattern and sample depth.
fn bayer_kind(fmt: i32) -> Option<(crate::bayer::BayerPattern, crate::bayer::BayerDepth)> {
    use crate::bayer::{BayerDepth, BayerPattern};
    use crate::fmt as f8;
    Some(match fmt {
        f8::AV_PIX_FMT_BAYER_BGGR8 => (BayerPattern::Bggr, BayerDepth::B8),
        f8::AV_PIX_FMT_BAYER_BGGR16LE => (BayerPattern::Bggr, BayerDepth::B16Le),
        f8::AV_PIX_FMT_BAYER_BGGR16BE => (BayerPattern::Bggr, BayerDepth::B16Be),
        f8::AV_PIX_FMT_BAYER_RGGB8 => (BayerPattern::Rggb, BayerDepth::B8),
        f8::AV_PIX_FMT_BAYER_RGGB16LE => (BayerPattern::Rggb, BayerDepth::B16Le),
        f8::AV_PIX_FMT_BAYER_RGGB16BE => (BayerPattern::Rggb, BayerDepth::B16Be),
        f8::AV_PIX_FMT_BAYER_GBRG8 => (BayerPattern::Gbrg, BayerDepth::B8),
        f8::AV_PIX_FMT_BAYER_GBRG16LE => (BayerPattern::Gbrg, BayerDepth::B16Le),
        f8::AV_PIX_FMT_BAYER_GBRG16BE => (BayerPattern::Gbrg, BayerDepth::B16Be),
        f8::AV_PIX_FMT_BAYER_GRBG8 => (BayerPattern::Grbg, BayerDepth::B8),
        f8::AV_PIX_FMT_BAYER_GRBG16LE => (BayerPattern::Grbg, BayerDepth::B16Le),
        f8::AV_PIX_FMT_BAYER_GRBG16BE => (BayerPattern::Grbg, BayerDepth::B16Be),
        _ => return None,
    })
}

impl From<SwsContext> for Sws {
    fn from(ctx: SwsContext) -> Self {
        Sws::init(
            ctx.src_w,
            ctx.src_h,
            ctx.src_fmt,
            ctx.dst_w,
            ctx.dst_h,
            ctx.dst_fmt,
            ctx.flags,
            ctx.param,
        )
        .unwrap_or_else(|e| panic!("invalid swscale context: {}", e.0))
    }
}
