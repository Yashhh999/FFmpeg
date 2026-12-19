//! General scaler graph: the scalar C core of `libswscale/{swscale,slice,
//! hscale,vscale,input,output}.c` wired in the same order as upstream's
//! filter descriptors.
//!
//! Functional model of the C graph (single full-frame slice, no threading):
//! 1. input conversion (`lum_convert`/`chr_convert`) to 15/19-bit lines,
//! 2. horizontal scaling (`hScale*_c` / fast bilinear),
//! 3. vertical scaling fused with output conversion (`yuv2plane*`,
//!    `yuv2packed*`), applying range conversion where configured.

use crate::filter::{get_local_pos, init_filter, Filter};
use crate::fmt;
use crate::fmt::desc;
use crate::hscale;
use crate::scale::{SWS_BICUBIC, SWS_FAST_BILINEAR};
use crate::sws::{PlaneBufs, Sws, SwsError};
use crate::unscaled::{
    Rgb2YuvTable, BU_IDX, BV_IDX, GU_IDX, GV_IDX, RU_IDX, RV_IDX, RGB2YUV_SHIFT, RY_IDX, GY_IDX,
    BY_IDX,
};
use crate::yuv2rgb::{Yuv2RgbTables, DITHER_2X2_4, DITHER_2X2_8, DITHER_4X4_16, YUVRGB_TABLE_HEADROOM};
use rustmpeg_util::char::{av_clip_int16, av_clip_uint8};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::AVFrame;

/// `ff_dither_8x8_128` (swscale.c).
pub const DITHER_8X8_128: [[u8; 8]; 9] = [
    [36, 68, 60, 92, 34, 66, 58, 90],
    [100, 4, 124, 28, 98, 2, 122, 26],
    [52, 84, 44, 76, 50, 82, 42, 74],
    [116, 20, 108, 12, 114, 18, 106, 10],
    [32, 64, 56, 88, 38, 70, 62, 94],
    [96, 0, 120, 24, 102, 6, 126, 30],
    [48, 80, 40, 72, 54, 86, 46, 78],
    [112, 16, 104, 8, 118, 22, 110, 14],
    [36, 68, 60, 92, 34, 66, 58, 90],
];

/// `sws_pb_64` (neutral dither for 8-bit sources).
pub const PB_64: [u8; 8] = [64; 8];

/// Read the `i`-th pair of a line, clamping the second sample for odd widths
/// (upstream reads uninitialized padding there).
fn pair_at(line: &[i32], i: usize) -> (i32, i32) {
    let a = line[2 * i];
    let b = line.get(2 * i + 1).copied().unwrap_or(a);
    (a, b)
}

#[derive(Debug, Clone, Copy)]
pub struct RangeConv {
    pub coeff: u32,
    pub offset: i64,
}

/// `solve_range_convert` + `init_range_convert_constants`.
fn init_range_convert(src_range: bool, dst_range: bool, dst_bpc: i32) -> (RangeConv, RangeConv) {
    let _ = dst_range;
    let bit_depth = if dst_bpc != 0 { dst_bpc.min(16) } else { 8 };
    let src_bits = if bit_depth <= 14 { 15 } else { 19 };
    let src_shift = src_bits - bit_depth;
    let mult_shift = if bit_depth <= 14 { 14 } else { 18 };
    let mpeg_min = 16u16 << (bit_depth - 8);
    let mpeg_max_lum = 235u16 << (bit_depth - 8);
    let mpeg_max_chr = 240u16 << (bit_depth - 8);
    let jpeg_max = ((1u32 << bit_depth) - 1) as u16;
    let (src_min, src_max_lum, src_max_chr, dst_min, dst_max_lum, dst_max_chr);
    if src_range {
        src_min = 0;
        src_max_lum = jpeg_max;
        src_max_chr = jpeg_max;
        dst_min = mpeg_min;
        dst_max_lum = mpeg_max_lum;
        dst_max_chr = mpeg_max_chr;
    } else {
        src_min = mpeg_min;
        src_max_lum = mpeg_max_lum;
        src_max_chr = mpeg_max_chr;
        dst_min = 0;
        dst_max_lum = jpeg_max;
        dst_max_chr = jpeg_max;
    }
    let solve = |src_max: u16, dst_max: u16| -> RangeConv {
        let src_r = (src_max - src_min) as u16;
        let dst_r = (dst_max - dst_min) as u16;
        let total_shift = mult_shift + src_shift;
        let coeff = ((((dst_r as u64) << total_shift) / src_r as u64) + (1 << src_shift) - 1)
            >> src_shift;
        let offset = ((dst_max as i64) << total_shift)
            - ((src_max as i64) << src_shift) * coeff as i64
            + (1u32 << (mult_shift - 1)) as i64;
        RangeConv {
            coeff: coeff as u32,
            offset,
        }
    };
    (solve(src_max_lum, dst_max_lum), solve(src_max_chr, dst_max_chr))
}

/// Luma/alpha input conversion functions.
#[derive(Debug, Clone, Copy)]
pub enum LumIn {
    /// Planar YUV or gray: read native-depth samples directly.
    Passthrough,
    Rgb24,
    Bgr24,
    Rgb32(Rgb32Params),
    /// Packed YUYV422: Y at even bytes of plane 0.
    Yuyv422,
    /// Packed UYVY422: Y at odd bytes of plane 0.
    Uyvy422,
    /// Packed VYU444: Y at bytes 1,4,7,...
    Vyu444,
    /// 16-bit packed RGB (`rgb48`/`bgr48`/`rgba64`/`bgra64`): components are
    /// read as u16 (`rgb48ToY_c` / `rgb64ToY_c` templates).
    Rgb64 {
        bgr: bool,
        components: usize,
        be: bool,
    },
    /// Semi-planar 16-bit luma (P010/P016): `p010LEToY_c` / `p016LEToY_c`.
    P01x { shift: i32, be: bool },
}

/// Chroma input conversion functions.
#[derive(Debug, Clone, Copy)]
pub enum ChrIn {
    /// Planar YUV: read native-depth samples directly.
    Passthrough,
    Rgb24Half,
    Rgb24Full,
    Rgb32Half(Rgb32Params),
    Rgb32Full(Rgb32Params),
    /// No chroma source (gray): upstream's ring buffer stays filled with
    /// ones (`1 << 14`, or `1 << 18` for 19-bit intermediates).
    Ones,
    /// Packed YUYV422: U at bytes 1,5,..., V at bytes 3,7,...
    Yuyv422,
    /// Packed YVYU422: V at bytes 1,5,..., U at bytes 3,7,...
    Yvyu422,
    /// Packed VYU444: V at bytes 0,3,..., U at bytes 2,5,...
    Vyu444,
    /// Packed UYVY422: U at bytes 0,4,..., V at bytes 2,6,...
    Uyvy422,
    /// Semi-planar NV12: interleaved UV in plane 1.
    Nv12,
    /// Semi-planar NV21: interleaved VU in plane 1.
    Nv21,
    /// 16-bit packed RGB, full-resolution chroma (`rgb48ToUV_c` /
    /// `rgb64ToUV_c` templates).
    Rgb64Full {
        bgr: bool,
        components: usize,
        be: bool,
    },
    /// 16-bit packed RGB, half-resolution chroma (`rgb48ToUV_half_c` /
    /// `rgb64ToUV_half_c` templates): averages two source pixels.
    Rgb64Half {
        bgr: bool,
        components: usize,
        be: bool,
    },
    /// Semi-planar 16-bit chroma (P010/P016): interleaved U/V samples, each
    /// shifted into the intermediate range (`p010LEToUV_c` / `p016LEToUV_c`).
    P01x {
        shift: i32,
        be: bool,
    },
    /// Semi-planar 8-bit chroma at full resolution (NV24/NV42:
    /// `nv12ToUV_c` / `nv21ToUV_c`).
    Nv24 { swap: bool },
}

#[derive(Debug, Clone, Copy)]
pub struct Rgb32Params {
    pub shr: i32,
    pub shg: i32,
    pub shb: i32,
    pub shp: i32,
    pub maskr: i32,
    pub maskg: i32,
    pub maskb: i32,
    pub rsh: i32,
    pub gsh: i32,
    pub bsh: i32,
    pub s: i32,
    /// Bytes per packed pixel (4 for RGB32/X2RGB10, 2 for RGB565 & co).
    pub step: usize,
    /// Big-endian samples (only meaningful for `step == 2`).
    pub be: bool,
    /// `origin` is RGB565/BGR565: `rgb16_32ToUV_half` shifts green
    /// directly instead of masking.
    pub origin_565: bool,
}

/// Read one packed pixel of the `rgb16_32` input templates.
fn read_packed(data: &[u8], i: usize, p: Rgb32Params) -> u32 {    if p.step == 4 {
        u32::from_le_bytes([data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]])
    } else if p.be {
        u16::from_be_bytes([data[2 * i], data[2 * i + 1]]) as u32
    } else {
        u16::from_le_bytes([data[2 * i], data[2 * i + 1]]) as u32
    }
}

/// Read the `idx`-th 16-bit sample with the given byte order.
fn read_u16_at(data: &[u8], idx: usize, be: bool) -> u16 {
    if be {
        u16::from_be_bytes([data[2 * idx], data[2 * idx + 1]])
    } else {
        u16::from_le_bytes([data[2 * idx], data[2 * idx + 1]])
    }
}

// Parameter blocks for the 32-bit RGB input templates. Note the upstream
// naming: `rgb32ToY` is applied to AV_PIX_FMT_BGR32 (RGBA on LE) and
// `bgr32ToY` to AV_PIX_FMT_RGB32 (BGRA on LE).
const RGB32_PARAMS_RGBA: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 16,
    shp: 0,
    maskr: 0x00FF,
    maskg: 0xFF00,
    maskb: 0xFF0000,
    rsh: 8,
    gsh: 0,
    bsh: 8,
    s: 23,
    step: 4,
    be: false,
    origin_565: false,
};
const RGB32_PARAMS_BGRA: Rgb32Params = Rgb32Params {
    shr: 16,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0xFF0000,
    maskg: 0xFF00,
    maskb: 0x00FF,
    rsh: 8,
    gsh: 0,
    bsh: 8,
    s: 23,
    step: 4,
    be: false,
    origin_565: false,
};
// `rgb30le` / `bgr30le` (input.c RGB16_32FUNCS for X2RGB10/X2BGR10).
const RGB32_PARAMS_X2RGB10: Rgb32Params = Rgb32Params {
    shr: 16,
    shg: 6,
    shb: 0,
    shp: 0,
    maskr: 0x3FF00000,
    maskg: 0xFFC00,
    maskb: 0x3FF,
    rsh: 0,
    gsh: 0,
    bsh: 4,
    s: 21,
    step: 4,
    be: false,
    origin_565: false,
};
const RGB32_PARAMS_X2BGR10: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 6,
    shb: 16,
    shp: 0,
    maskr: 0x3FF,
    maskg: 0xFFC00,
    maskb: 0x3FF00000,
    rsh: 4,
    gsh: 0,
    bsh: 0,
    s: 21,
    step: 4,
    be: false,
    origin_565: false,
};
// 15/16/12-bit packed RGB (input.c RGB16_32FUNCS). Little-endian variants.
const RGB16_PARAMS_RGB565: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0xF800,
    maskg: 0x07E0,
    maskb: 0x001F,
    rsh: 0,
    gsh: 5,
    bsh: 11,
    s: 23,
    step: 2,
    be: false,
    origin_565: true,
};
const RGB16_PARAMS_BGR565: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x001F,
    maskg: 0x07E0,
    maskb: 0xF800,
    rsh: 11,
    gsh: 5,
    bsh: 0,
    s: 23,
    step: 2,
    be: false,
    origin_565: true,
};
const RGB16_PARAMS_RGB555: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x7C00,
    maskg: 0x03E0,
    maskb: 0x001F,
    rsh: 0,
    gsh: 5,
    bsh: 10,
    s: 22,
    step: 2,
    be: false,
    origin_565: false,
};
const RGB16_PARAMS_BGR555: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x001F,
    maskg: 0x03E0,
    maskb: 0x7C00,
    rsh: 10,
    gsh: 5,
    bsh: 0,
    s: 22,
    step: 2,
    be: false,
    origin_565: false,
};
const RGB16_PARAMS_RGB444: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x0F00,
    maskg: 0x00F0,
    maskb: 0x000F,
    rsh: 0,
    gsh: 4,
    bsh: 8,
    s: 19,
    step: 2,
    be: false,
    origin_565: false,
};
const RGB16_PARAMS_BGR444: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x000F,
    maskg: 0x00F0,
    maskb: 0x0F00,
    rsh: 8,
    gsh: 4,
    bsh: 0,
    s: 19,
    step: 2,
    be: false,
    origin_565: false,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed8 {
    Rgb24,
    Bgr24,
    Rgba,
    Bgra,
    X2Rgb10,
    X2Bgr10,
    Rgb565,
    Bgr565,
    Rgb555,
    Bgr555,
    Rgb444,
    Bgr444,
}

/// Classify a 16-bit packed RGB format: `(bgr component order, components)`.
fn rgb64_kind(fmt: i32) -> Option<(bool, usize)> {
    match fmt {
        AV_PIX_FMT_RGB48LE | AV_PIX_FMT_RGB48BE => Some((false, 3)),
        fmt::AV_PIX_FMT_BGR48LE | fmt::AV_PIX_FMT_BGR48BE => Some((true, 3)),
        fmt::AV_PIX_FMT_RGBA64LE | fmt::AV_PIX_FMT_RGBA64BE => Some((false, 4)),
        fmt::AV_PIX_FMT_BGRA64LE | fmt::AV_PIX_FMT_BGRA64BE => Some((true, 4)),
        _ => None,
    }
}

impl Packed8 {
    pub fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            AV_PIX_FMT_RGB24 => Some(Self::Rgb24),
            AV_PIX_FMT_BGR24 => Some(Self::Bgr24),
            AV_PIX_FMT_RGBA => Some(Self::Rgba),
            AV_PIX_FMT_BGRA => Some(Self::Bgra),
            crate::fmt::AV_PIX_FMT_X2RGB10LE => Some(Self::X2Rgb10),
            crate::fmt::AV_PIX_FMT_X2BGR10LE => Some(Self::X2Bgr10),
            AV_PIX_FMT_RGB565LE => Some(Self::Rgb565),
            AV_PIX_FMT_BGR565LE => Some(Self::Bgr565),
            AV_PIX_FMT_RGB555LE => Some(Self::Rgb555),
            AV_PIX_FMT_BGR555LE => Some(Self::Bgr555),
            crate::fmt::AV_PIX_FMT_RGB444LE => Some(Self::Rgb444),
            crate::fmt::AV_PIX_FMT_BGR444LE => Some(Self::Bgr444),
            _ => None,
        }
    }
    pub fn step(self) -> usize {
        match self {
            Self::Rgb24 | Self::Bgr24 => 3,
            Self::Rgba | Self::Bgra => 4,
            Self::X2Rgb10 | Self::X2Bgr10 => 4,
            Self::Rgb565 | Self::Bgr565 | Self::Rgb555 | Self::Bgr555 | Self::Rgb444
            | Self::Bgr444 => 2,
        }
    }
    /// Whether upstream has a `SWS_FULL_CHR_H_INT` writer for this target.
    pub fn supports_full(self) -> bool {
        matches!(self, Self::Rgb24 | Self::Bgr24 | Self::Rgba | Self::Bgra | Self::X2Rgb10 | Self::X2Bgr10)
    }
}

/// Packed YUV422 targets of the `yuv2422_*_c_template` writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedYuv {
    Yuyv422,
    Yvyu422,
    Uyvy422,
    Vyu444,
}

impl PackedYuv {
    pub fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            AV_PIX_FMT_YUYV422 => Some(Self::Yuyv422),
            fmt::AV_PIX_FMT_YVYU422 => Some(Self::Yvyu422),
            AV_PIX_FMT_UYVY422 => Some(Self::Uyvy422),
            fmt::AV_PIX_FMT_VYU444 => Some(Self::Vyu444),
            _ => None,
        }
    }
    fn step(self) -> usize {
        match self {
            Self::Vyu444 => 3,
            _ => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Out {
    /// Planar YUV / gray destination at the given bit depth.
    Planar { depth: i32 },
    /// Packed 8-bit RGB destination.
    Packed8 { target: Packed8, full: bool },
    /// Packed YUV422 destination (`yuv2422` writers; never "full").
    PackedYuv { target: PackedYuv },
    /// Packed gray+alpha destination (`yuv2ya8` writers).
    Ya8,
}

#[derive(Debug, Clone)]
pub struct GeneralCtx {
    pub src_w: i32,
    pub src_h: i32,
    pub dst_w: i32,
    pub dst_h: i32,
    pub src_fmt: i32,
    pub dst_fmt: i32,
    pub flags: i32,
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
    pub full_chr_h_int: bool,
    pub h_lum: Filter,
    pub h_chr: Filter,
    pub v_lum: Filter,
    pub v_chr: Filter,
    pub h_lum_x_inc: i32,
    pub h_chr_x_inc: i32,
    pub lum_in: LumIn,
    pub chr_in: ChrIn,
    pub out: Out,
    pub yuv2rgb: Option<Yuv2RgbTables>,
    pub rgb2yuv: Rgb2YuvTable,
    pub lum_range: Option<RangeConv>,
    pub chr_range: Option<RangeConv>,
    pub src_depth: i32,
    pub src_is_rgb: bool,
    /// `needAlpha`: alpha source and alpha destination.
    pub has_alpha: bool,
}

impl GeneralCtx {
    pub fn init(sws: &Sws) -> Result<Self, SwsError> {
        let src_fmt = sws.src_fmt;
        let dst_fmt = sws.dst_fmt;
        desc(src_fmt).ok_or(SwsError(-22))?;
        desc(dst_fmt).ok_or(SwsError(-22))?;

        // ---- input functions -------------------------------------------
        let lum_in = if let Some((bgr, components)) = rgb64_kind(src_fmt) {
            LumIn::Rgb64 {
                bgr,
                components,
                be: fmt::is_be(src_fmt),
            }
        } else {
            match src_fmt {
                AV_PIX_FMT_RGB24 => LumIn::Rgb24,
                AV_PIX_FMT_BGR24 => LumIn::Bgr24,
                AV_PIX_FMT_RGBA => LumIn::Rgb32(RGB32_PARAMS_RGBA),
                AV_PIX_FMT_BGRA => LumIn::Rgb32(RGB32_PARAMS_BGRA),
                fmt::AV_PIX_FMT_X2RGB10LE => LumIn::Rgb32(RGB32_PARAMS_X2RGB10),
                fmt::AV_PIX_FMT_X2BGR10LE => LumIn::Rgb32(RGB32_PARAMS_X2BGR10),
                AV_PIX_FMT_RGB565LE => LumIn::Rgb32(RGB16_PARAMS_RGB565),
                AV_PIX_FMT_BGR565LE => LumIn::Rgb32(RGB16_PARAMS_BGR565),
                AV_PIX_FMT_RGB555LE => LumIn::Rgb32(RGB16_PARAMS_RGB555),
                AV_PIX_FMT_BGR555LE => LumIn::Rgb32(RGB16_PARAMS_BGR555),
                fmt::AV_PIX_FMT_RGB444LE => LumIn::Rgb32(RGB16_PARAMS_RGB444),
                fmt::AV_PIX_FMT_BGR444LE => LumIn::Rgb32(RGB16_PARAMS_BGR444),
                AV_PIX_FMT_YUYV422 => LumIn::Yuyv422,
                fmt::AV_PIX_FMT_YVYU422 => LumIn::Yuyv422,
                AV_PIX_FMT_UYVY422 => LumIn::Uyvy422,
                fmt::AV_PIX_FMT_VYU444 => LumIn::Vyu444,
                fmt::AV_PIX_FMT_YA8 => LumIn::Yuyv422,
                AV_PIX_FMT_P010LE => LumIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P016LE => LumIn::P01x { shift: 0, be: false },
                _ if fmt::is_yuv(src_fmt) || fmt::is_gray(src_fmt) => LumIn::Passthrough,
                _ => return Err(SwsError(-22)),
            }
        };
        let chr_in = if fmt::is_gray(src_fmt) {
            ChrIn::Ones
        } else if let Some((bgr, components)) = rgb64_kind(src_fmt) {
            let be = fmt::is_be(src_fmt);
            if sws.chr_src_h_sub > 0 {
                ChrIn::Rgb64Half {
                    bgr,
                    components,
                    be,
                }
            } else {
                ChrIn::Rgb64Full {
                    bgr,
                    components,
                    be,
                }
            }
        } else {
            match src_fmt {
                AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb24Half
                    } else {
                        ChrIn::Rgb24Full
                    }
                }
                AV_PIX_FMT_RGBA => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_RGBA)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_RGBA)
                    }
                }
                AV_PIX_FMT_BGRA => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_BGRA)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_BGRA)
                    }
                }
                fmt::AV_PIX_FMT_X2RGB10LE => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_X2RGB10)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_X2RGB10)
                    }
                }
                fmt::AV_PIX_FMT_X2BGR10LE => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_X2BGR10)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_X2BGR10)
                    }
                }
                AV_PIX_FMT_RGB565LE | AV_PIX_FMT_BGR565LE | AV_PIX_FMT_RGB555LE
                | AV_PIX_FMT_BGR555LE | fmt::AV_PIX_FMT_RGB444LE | fmt::AV_PIX_FMT_BGR444LE => {
                    let p = match src_fmt {
                        AV_PIX_FMT_RGB565LE => RGB16_PARAMS_RGB565,
                        AV_PIX_FMT_BGR565LE => RGB16_PARAMS_BGR565,
                        AV_PIX_FMT_RGB555LE => RGB16_PARAMS_RGB555,
                        AV_PIX_FMT_BGR555LE => RGB16_PARAMS_BGR555,
                        fmt::AV_PIX_FMT_RGB444LE => RGB16_PARAMS_RGB444,
                        _ => RGB16_PARAMS_BGR444,
                    };
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(p)
                    } else {
                        ChrIn::Rgb32Full(p)
                    }
                }
                AV_PIX_FMT_YUYV422 => ChrIn::Yuyv422,
                fmt::AV_PIX_FMT_YVYU422 => ChrIn::Yvyu422,
                AV_PIX_FMT_UYVY422 => ChrIn::Uyvy422,
                fmt::AV_PIX_FMT_VYU444 => ChrIn::Vyu444,
                AV_PIX_FMT_NV12 => ChrIn::Nv12,
                AV_PIX_FMT_NV21 => ChrIn::Nv21,
                AV_PIX_FMT_P010LE => ChrIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P016LE => ChrIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_NV24 => ChrIn::Nv24 { swap: false },
                fmt::AV_PIX_FMT_NV42 => ChrIn::Nv24 { swap: true },
                _ if fmt::is_yuv(src_fmt) => ChrIn::Passthrough,
                _ => return Err(SwsError(-22)),
            }
        };

        // Packed and semi-planar YUV sources the chroma reader cannot
        // deinterleave are rejected instead of reading missing planes.
        if fmt::is_yuv(src_fmt)
            && !fmt::is_planar(src_fmt)
            && !matches!(
                src_fmt,
                AV_PIX_FMT_YUYV422
                    | AV_PIX_FMT_UYVY422
                    | fmt::AV_PIX_FMT_YVYU422
                    | fmt::AV_PIX_FMT_VYU444
                    | fmt::AV_PIX_FMT_YA8
            )
        {
            return Err(SwsError(-22));
        }
        if fmt::is_semi_planar_yuv(src_fmt)
            && !matches!(
                src_fmt,
                AV_PIX_FMT_NV12
                    | AV_PIX_FMT_NV21
                    | fmt::AV_PIX_FMT_NV24
                    | fmt::AV_PIX_FMT_NV42
                    | AV_PIX_FMT_P010LE
                    | fmt::AV_PIX_FMT_P016LE
            )
        {
            return Err(SwsError(-22));
        }

        // Packed RGB alpha input is not ported: upstream reads it through
        // the unscaled rgb2rgb wrappers rather than the general graph.
        if sws.need_alpha
            && matches!(
                src_fmt,
                AV_PIX_FMT_RGBA
                    | AV_PIX_FMT_BGRA
                    | fmt::AV_PIX_FMT_RGBA64LE
                    | fmt::AV_PIX_FMT_RGBA64BE
                    | fmt::AV_PIX_FMT_BGRA64LE
                    | fmt::AV_PIX_FMT_BGRA64BE
            )
        {
            return Err(SwsError(-22));
        }

        // ---- output functions ------------------------------------------
        let out = if let Some(target) = PackedYuv::from_fmt(dst_fmt) {
            Out::PackedYuv { target }
        } else if dst_fmt == fmt::AV_PIX_FMT_YA8 {
            Out::Ya8
        } else if fmt::is_any_rgb(dst_fmt) {
            let target = Packed8::from_fmt(dst_fmt).ok_or(SwsError(-22))?;
            Out::Packed8 {
                target,
                full: sws.full_chr_h_int,
            }
        } else {
            Out::Planar {
                depth: fmt::depth(dst_fmt),
            }
        };

        // ---- colour conversion tables ----------------------------------
        let yuv2rgb = match out {
            Out::Packed8 { .. } => Some(crate::yuv2rgb::yuv2rgb_c_init_tables(
                dst_fmt,
                src_fmt,
                fmt::get_coefficients(fmt::SWS_CS_DEFAULT),
                sws.src_range,
                0,
                1 << 16,
                1 << 16,
            )),
            Out::Planar { .. } => None,
            Out::PackedYuv { .. } => None,
            Out::Ya8 => None,
        };
        let rgb2yuv =
            crate::unscaled::fill_rgb2yuv_table(fmt::get_coefficients(fmt::SWS_CS_DEFAULT));

        // ---- range conversion ------------------------------------------
        let (lum_range, chr_range) =
            if sws.src_range != sws.dst_range && !fmt::is_any_rgb(dst_fmt) {
                let (l, c) = init_range_convert(sws.src_range, sws.dst_range, sws.dst_bpc);
                (Some(l), Some(c))
            } else {
                (None, None)
            };

        // ---- filters ---------------------------------------------------
        let scaler = sws.flags & crate::scale::SWS_SCALER_MASK;
        // The public `SwsContext` carries only the legacy `SWS_*` bits, so the
        // new-style `scaler` enum is AUTO and the legacy bits decide.
        let lum_scaler = if scaler == 0 { SWS_BICUBIC } else { scaler };
        let chr_scaler = lum_scaler;
        let h_lum_x_inc = sws.lum_x_inc as i32;
        let h_chr_x_inc = sws.chr_x_inc as i32;

        let h_lum = init_filter(
            h_lum_x_inc,
            sws.src_w,
            sws.dst_w,
            1,
            1 << 14,
            lum_scaler,
            sws.flags,
            sws.param,
            get_local_pos(0, 0),
            get_local_pos(0, 0),
        )
        .map_err(|_| SwsError(-22))?;
        let h_chr = init_filter(
            h_chr_x_inc,
            sws.chr_src_w,
            sws.chr_dst_w,
            1,
            1 << 14,
            chr_scaler,
            sws.flags,
            sws.param,
            get_local_pos(sws.chr_src_h_sub, -1),
            get_local_pos(sws.chr_dst_h_sub, -1),
        )
        .map_err(|_| SwsError(-22))?;
        let v_lum = init_filter(
            sws.lum_y_inc as i32,
            sws.src_h,
            sws.dst_h,
            1,
            1 << 12,
            lum_scaler,
            sws.flags,
            sws.param,
            get_local_pos(0, -1),
            get_local_pos(0, -1),
        )
        .map_err(|_| SwsError(-22))?;
        let v_chr = init_filter(
            sws.chr_y_inc as i32,
            sws.chr_src_h,
            sws.chr_dst_h,
            1,
            1 << 12,
            chr_scaler,
            sws.flags,
            sws.param,
            get_local_pos(sws.chr_src_v_sub, -1),
            get_local_pos(sws.chr_dst_v_sub, -1),
        )
        .map_err(|_| SwsError(-22))?;

        Ok(Self {
            src_w: sws.src_w,
            src_h: sws.src_h,
            dst_w: sws.dst_w,
            dst_h: sws.dst_h,
            src_fmt,
            dst_fmt,
            flags: sws.flags,
            chr_src_h_sub: sws.chr_src_h_sub,
            chr_src_v_sub: sws.chr_src_v_sub,
            chr_dst_h_sub: sws.chr_dst_h_sub,
            chr_dst_v_sub: sws.chr_dst_v_sub,
            chr_src_w: sws.chr_src_w,
            chr_src_h: sws.chr_src_h,
            chr_dst_w: sws.chr_dst_w,
            chr_dst_h: sws.chr_dst_h,
            src_bpc: sws.src_bpc,
            dst_bpc: sws.dst_bpc,
            full_chr_h_int: sws.full_chr_h_int,
            h_lum,
            h_chr,
            v_lum,
            v_chr,
            h_lum_x_inc,
            h_chr_x_inc,
            lum_in,
            chr_in,
            out,
            yuv2rgb,
            rgb2yuv,
            lum_range,
            chr_range,
            src_depth: fmt::depth(src_fmt),
            src_is_rgb: fmt::is_any_rgb(src_fmt),
            has_alpha: sws.need_alpha,
        })
    }

    // ------------------------------------------------------------------
    // input conversion
    // ------------------------------------------------------------------

    fn src_row<'a>(&self, src: &'a AVFrame, plane: usize, row: i32) -> &'a [u8] {
        let stride = src.linesize[plane] as usize;
        &src.plane(plane)[row as usize * stride..]
    }

    fn read_u16(&self, data: &[u8], idx: usize) -> u16 {
        if fmt::is_be(self.src_fmt) {
            u16::from_be_bytes([data[2 * idx], data[2 * idx + 1]])
        } else {
            u16::from_le_bytes([data[2 * idx], data[2 * idx + 1]])
        }
    }

    /// `rgb24ToY_c` / `bgr24ToY_c`.
    fn rgb24_to_y(&self, data: &[u8], width: i32, bgr: bool) -> Vec<i16> {
        let mut dst = vec![0i16; width as usize];
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        for i in 0..width as usize {
            let (r, g, b) = if bgr {
                (data[i * 3 + 2] as i32, data[i * 3 + 1] as i32, data[i * 3] as i32)
            } else {
                (data[i * 3] as i32, data[i * 3 + 1] as i32, data[i * 3 + 2] as i32)
            };
            dst[i] = ((ry * r + gy * g + by * b
                + (32 << (RGB2YUV_SHIFT - 1))
                + (1 << (RGB2YUV_SHIFT - 7)))
                >> (RGB2YUV_SHIFT - 6)) as i16;
        }
        dst
    }

    /// `rgb16_32ToY_c_template` for 32-bit RGB sources.
    fn rgb32_to_y(&self, data: &[u8], width: i32, p: Rgb32Params) -> Vec<i16> {
        let mut dst = vec![0i16; width as usize];
        let ry = self.rgb2yuv[RY_IDX] << p.rsh;
        let gy = self.rgb2yuv[GY_IDX] << p.gsh;
        let by = self.rgb2yuv[BY_IDX] << p.bsh;
        let rnd: u32 = (32u32 << (p.s - 1)) + (1 << (p.s - 7));
        for i in 0..width as usize {
            let px = (read_packed(data, i, p) >> p.shp) as i32;
            let b = (px & p.maskb) >> p.shb;
            let g = (px & p.maskg) >> p.shg;
            let r = (px & p.maskr) >> p.shr;
            // C mixes int products with an unsigned `rnd`, so the addition and
            // shift are performed in unsigned arithmetic.
            let acc = (ry.wrapping_mul(r)
                .wrapping_add(gy.wrapping_mul(g))
                .wrapping_add(by.wrapping_mul(b)) as u32)
                .wrapping_add(rnd);
            dst[i] = (acc >> (p.s - 6)) as i16;
        }
        dst
    }

    /// `rgb24ToUV_c` / `rgb24ToUV_half_c`.
    fn rgb24_to_uv(&self, data: &[u8], width: i32, half: bool) -> (Vec<i16>, Vec<i16>) {
        let mut u = vec![0i16; width as usize];
        let mut v = vec![0i16; width as usize];
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        for i in 0..width as usize {
            let (r, g, b) = if half {
                (
                    data[6 * i] as i32 + data[6 * i + 3] as i32,
                    data[6 * i + 1] as i32 + data[6 * i + 4] as i32,
                    data[6 * i + 2] as i32 + data[6 * i + 5] as i32,
                )
            } else {
                (
                    data[3 * i] as i32,
                    data[3 * i + 1] as i32,
                    data[3 * i + 2] as i32,
                )
            };
            if half {
                u[i] = ((ru * r + gu * g + bu * b
                    + (256 << RGB2YUV_SHIFT)
                    + (1 << (RGB2YUV_SHIFT - 6)))
                    >> (RGB2YUV_SHIFT - 5)) as i16;
                v[i] = ((rv * r + gv * g + bv * b
                    + (256 << RGB2YUV_SHIFT)
                    + (1 << (RGB2YUV_SHIFT - 6)))
                    >> (RGB2YUV_SHIFT - 5)) as i16;
            } else {
                u[i] = ((ru * r + gu * g + bu * b
                    + (256 << (RGB2YUV_SHIFT - 1))
                    + (1 << (RGB2YUV_SHIFT - 7)))
                    >> (RGB2YUV_SHIFT - 6)) as i16;
                v[i] = ((rv * r + gv * g + bv * b
                    + (256 << (RGB2YUV_SHIFT - 1))
                    + (1 << (RGB2YUV_SHIFT - 7)))
                    >> (RGB2YUV_SHIFT - 6)) as i16;
            }
        }
        (u, v)
    }

    /// `rgb16_32ToUV_c_template` / `..._half_c_template`.
    fn rgb32_to_uv(
        &self,
        data: &[u8],
        width: i32,
        half: bool,
        p: Rgb32Params,
    ) -> (Vec<i16>, Vec<i16>) {
        let mut u = vec![0i16; width as usize];
        let mut v = vec![0i16; width as usize];
        let ru = self.rgb2yuv[RU_IDX] * (1 << p.rsh);
        let gu = self.rgb2yuv[GU_IDX] * (1 << p.gsh);
        let bu = self.rgb2yuv[BU_IDX] * (1 << p.bsh);
        let rv = self.rgb2yuv[RV_IDX] * (1 << p.rsh);
        let gv = self.rgb2yuv[GV_IDX] * (1 << p.gsh);
        let bv = self.rgb2yuv[BV_IDX] * (1 << p.bsh);
        let read = |i: usize| -> u32 { read_packed(data, i, p) };
        if !half {
            let rnd: u32 = (256u32 << (p.s - 1)) + (1 << (p.s - 7));
            for i in 0..width as usize {
                let px = (read(i) >> p.shp) as i32;
                let b = (px & p.maskb) >> p.shb;
                let g = (px & p.maskg) >> p.shg;
                let r = (px & p.maskr) >> p.shr;
                let acc_u = (ru.wrapping_mul(r)
                    .wrapping_add(gu.wrapping_mul(g))
                    .wrapping_add(bu.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6);
                let acc_v = (rv.wrapping_mul(r)
                    .wrapping_add(gv.wrapping_mul(g))
                    .wrapping_add(bv.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6);
                u[i] = acc_u as i16;
                v[i] = acc_v as i16;
            }
        } else {
            let rnd: u32 = (256u32 << p.s) + (1 << (p.s - 6));
            let maskgx = !(p.maskr | p.maskb);
            let maskr2 = p.maskr | (p.maskr << 1);
            let maskb2 = p.maskb | (p.maskb << 1);
            let maskg2 = p.maskg | (p.maskg << 1);
            for i in 0..width as usize {
                let px0 = (read(2 * i) >> p.shp) as i32;
                let px1 = (read(2 * i + 1) >> p.shp) as i32;
                let mut g = (px0 & maskgx) + (px1 & maskgx);
                let rb = px0 + px1 - g;
                let b = (rb & maskb2) >> p.shb;
                if p.shp != 0 || p.origin_565 {
                    g >>= p.shg;
                } else {
                    g = (g & maskg2) >> p.shg;
                }
                let r = (rb & maskr2) >> p.shr;
                let acc_u = (ru.wrapping_mul(r)
                    .wrapping_add(gu.wrapping_mul(g))
                    .wrapping_add(bu.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6 + 1);
                let acc_v = (rv.wrapping_mul(r)
                    .wrapping_add(gv.wrapping_mul(g))
                    .wrapping_add(bv.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6 + 1);
                u[i] = acc_u as i16;
                v[i] = acc_v as i16;
            }
        }
        (u, v)
    }

    /// Read one 16-bit component of a packed RGB pixel.
    fn rgb64_component(data: &[u8], idx: usize, be: bool) -> u32 {
        let off = 2 * idx;
        if be {
            u16::from_be_bytes([data[off], data[off + 1]]) as u32
        } else {
            u16::from_le_bytes([data[off], data[off + 1]]) as u32
        }
    }

    /// `rgb48ToY_c` / `rgb64ToY_c` (input.c).
    fn rgb64_to_y(
        &self,
        data: &[u8],
        width: i32,
        bgr: bool,
        components: usize,
        be: bool,
    ) -> Vec<u16> {
        let mut dst = vec![0u16; width as usize];
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        for i in 0..width as usize {
            let c0 = Self::rgb64_component(data, components * i, be) as i32;
            let g = Self::rgb64_component(data, components * i + 1, be) as i32;
            let c2 = Self::rgb64_component(data, components * i + 2, be) as i32;
            let (r, b) = if bgr { (c2, c0) } else { (c0, c2) };
            let v = ry
                .wrapping_mul(r)
                .wrapping_add(gy.wrapping_mul(g))
                .wrapping_add(by.wrapping_mul(b))
                .wrapping_add(0x2001 << (RGB2YUV_SHIFT - 1));
            dst[i] = (v >> RGB2YUV_SHIFT) as u16;
        }
        dst
    }

    /// `rgb48ToUV_c` / `rgb48ToUV_half_c` / `rgb64ToUV_c` /
    /// `rgb64ToUV_half_c` (input.c).
    #[allow(clippy::too_many_arguments)]
    fn rgb64_to_uv(
        &self,
        data: &[u8],
        width: i32,
        half: bool,
        bgr: bool,
        components: usize,
        be: bool,
    ) -> (Vec<u16>, Vec<u16>) {
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        for i in 0..width as usize {
            let (c0, g, c2) = if half {
                let b0 = components * 2 * i;
                let b1 = b0 + components;
                (
                    (Self::rgb64_component(data, b0, be)
                        + Self::rgb64_component(data, b1, be)
                        + 1)
                        >> 1,
                    (Self::rgb64_component(data, b0 + 1, be)
                        + Self::rgb64_component(data, b1 + 1, be)
                        + 1)
                        >> 1,
                    (Self::rgb64_component(data, b0 + 2, be)
                        + Self::rgb64_component(data, b1 + 2, be)
                        + 1)
                        >> 1,
                )
            } else {
                (
                    Self::rgb64_component(data, components * i, be),
                    Self::rgb64_component(data, components * i + 1, be),
                    Self::rgb64_component(data, components * i + 2, be),
                )
            };
            let (r, b) = if bgr { (c2, c0) } else { (c0, c2) };
            let acc_u = ru
                .wrapping_mul(r as i32)
                .wrapping_add(gu.wrapping_mul(g as i32))
                .wrapping_add(bu.wrapping_mul(b as i32))
                .wrapping_add(0x10001 << (RGB2YUV_SHIFT - 1));
            let acc_v = rv
                .wrapping_mul(r as i32)
                .wrapping_add(gv.wrapping_mul(g as i32))
                .wrapping_add(bv.wrapping_mul(b as i32))
                .wrapping_add(0x10001 << (RGB2YUV_SHIFT - 1));
            u[i] = (acc_u >> RGB2YUV_SHIFT) as u16;
            v[i] = (acc_v >> RGB2YUV_SHIFT) as u16;
        }
        (u, v)
    }

    /// Convert a native-depth planar row into `u16` samples.
    fn planar_u16_row(&self, src: &AVFrame, plane: usize, row: i32, width: i32) -> Vec<u16> {
        let data = self.src_row(src, plane, row);
        if self.src_depth <= 8 {
            data[..width as usize].iter().map(|&b| b as u16).collect()
        } else {
            (0..width as usize).map(|i| self.read_u16(data, i)).collect()
        }
    }

    // ------------------------------------------------------------------
    // horizontal scaling
    // ------------------------------------------------------------------

    fn hscale_from_i16(&self, out: &mut [i32], src: &[i16]) {
        let u16s: Vec<u16> = src.iter().map(|&v| v as u16).collect();
        if self.dst_bpc <= 14 {
            hscale::hscale16to15(out, &u16s, &self.h_lum, 8, true);
        } else {
            hscale::hscale16to19(out, &u16s, &self.h_lum, 8, true);
        }
    }

    fn hscale_luma_line(&self, src: &AVFrame, y: i32) -> Vec<i32> {
        let mut out = vec![0i32; self.dst_w as usize];
        match self.lum_in {
            LumIn::Passthrough => {
                let data = self.src_row(src, 0, y);
                if self.src_depth <= 8 {
                    if self.dst_bpc <= 14 {
                        if self.flags & SWS_FAST_BILINEAR != 0 {
                            hscale::hyscale_fast(&mut out, data, self.src_w, self.h_lum_x_inc);
                        } else {
                            hscale::hscale8to15(&mut out, data, &self.h_lum);
                        }
                    } else {
                        hscale::hscale8to19(&mut out, data, &self.h_lum);
                    }
                } else {
                    let u16s = self.planar_u16_row(src, 0, y, self.src_w);
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(
                            &mut out,
                            &u16s,
                            &self.h_lum,
                            self.src_depth,
                            self.src_is_rgb,
                        );
                    } else {
                        hscale::hscale16to19(
                            &mut out,
                            &u16s,
                            &self.h_lum,
                            self.src_depth,
                            self.src_is_rgb,
                        );
                    }
                }
            }
            LumIn::Rgb24 => {
                let data = self.src_row(src, 0, y);
                let conv = self.rgb24_to_y(data, self.src_w, false);
                self.hscale_from_i16(&mut out, &conv);
            }
            LumIn::Bgr24 => {
                let data = self.src_row(src, 0, y);
                let conv = self.rgb24_to_y(data, self.src_w, true);
                self.hscale_from_i16(&mut out, &conv);
            }
            LumIn::Rgb32(p) => {
                let data = self.src_row(src, 0, y);
                let conv = self.rgb32_to_y(data, self.src_w, p);
                self.hscale_from_i16(&mut out, &conv);
            }
            LumIn::Yuyv422 | LumIn::Uyvy422 => {
                // `yuy2ToY_c` / `uyvyToY_c`: pick the luma byte of each
                // packed pair, then the configured hscale kernel.
                let data = self.src_row(src, 0, y);
                let phase = if matches!(self.lum_in, LumIn::Yuyv422) { 0 } else { 1 };
                let mut line: Vec<u8> = (0..self.src_w as usize)
                    .map(|i| data[2 * i + phase])
                    .collect();
                if self.dst_bpc <= 14 {
                    if self.flags & SWS_FAST_BILINEAR != 0 {
                        // hyscale_fast reads src[xx + 1]; upstream's buffer has
                        // padding, ours needs an explicit tail sample.
                        line.push(*line.last().unwrap());
                        hscale::hyscale_fast(&mut out, &line, self.src_w, self.h_lum_x_inc);
                    } else {
                        hscale::hscale8to15(&mut out, &line, &self.h_lum);
                    }
                } else {
                    hscale::hscale8to19(&mut out, &line, &self.h_lum);
                }
            }
            LumIn::Vyu444 => {
                // `vyuToY_c`: luma is byte 1 of each V,Y,U triple.
                let data = self.src_row(src, 0, y);
                let mut line: Vec<u8> = (0..self.src_w as usize)
                    .map(|i| data[3 * i + 1])
                    .collect();
                if self.dst_bpc <= 14 {
                    if self.flags & SWS_FAST_BILINEAR != 0 {
                        line.push(*line.last().unwrap());
                        hscale::hyscale_fast(&mut out, &line, self.src_w, self.h_lum_x_inc);
                    } else {
                        hscale::hscale8to15(&mut out, &line, &self.h_lum);
                    }
                } else {
                    hscale::hscale8to19(&mut out, &line, &self.h_lum);
                }
            }
            LumIn::Rgb64 {
                bgr,
                components,
                be,
            } => {
                // `rgb48ToY_c` / `rgb64ToY_c` produce u16 samples.
                let data = self.src_row(src, 0, y);
                let conv = self.rgb64_to_y(data, self.src_w, bgr, components, be);
                if self.dst_bpc <= 14 {
                    hscale::hscale16to15(&mut out, &conv, &self.h_lum, 16, true);
                } else {
                    hscale::hscale16to19(&mut out, &conv, &self.h_lum, 16, true);
                }
            }
            LumIn::P01x { shift, be } => {
                // `p010LEToY_c` / `p016LEToY_c`: value >> shift, then the
                // 16-bit hscale with the source depth.
                let data = self.src_row(src, 0, y);
                let n = self.src_w as usize;
                let conv: Vec<u16> =
                    (0..n).map(|i| read_u16_at(data, i, be) >> shift).collect();
                if self.dst_bpc <= 14 {
                    hscale::hscale16to15(&mut out, &conv, &self.h_lum, self.src_depth, false);
                } else {
                    hscale::hscale16to19(&mut out, &conv, &self.h_lum, self.src_depth, false);
                }
            }
        }
        if let Some(rc) = &self.lum_range {
            if self.dst_bpc <= 14 {
                for v in out.iter_mut() {
                    let y = ((*v as i64 * rc.coeff as i64) + rc.offset) >> 14;
                    *v = (y as i32).min((1 << 15) - 1);
                }
            } else {
                // `lumRangeToJpeg16_c` / `lumRangeFromJpeg16_c`
                for v in out.iter_mut() {
                    let y = ((*v as i64 * rc.coeff as i64) + rc.offset) >> 18;
                    *v = (y as i32).min((1 << 19) - 1);
                }
            }
        }
        out
    }

    /// Horizontally scaled alpha lines: plane 3 goes through the luma
    /// filter (`hLumFilter`) exactly like plane 0.
    fn hscale_alpha_line(&self, src: &AVFrame, y: i32) -> Vec<i32> {
        let mut out = vec![0i32; self.dst_w as usize];
        if self.src_fmt == crate::fmt::AV_PIX_FMT_YA8 {
            // `alpToYV12 = uyvyToY_c` for YA8: alpha is the odd byte of the
            // interleaved Y/A plane.
            let data = self.src_row(src, 0, y);
            let line: Vec<u8> = (0..self.src_w as usize).map(|i| data[2 * i + 1]).collect();
            if self.dst_bpc <= 14 {
                hscale::hscale8to15(&mut out, &line, &self.h_lum);
            } else {
                hscale::hscale8to19(&mut out, &line, &self.h_lum);
            }
            return out;
        }
        let data = self.src_row(src, 3, y);
        if self.src_depth <= 8 {
            if self.dst_bpc <= 14 {
                hscale::hscale8to15(&mut out, data, &self.h_lum);
            } else {
                hscale::hscale8to19(&mut out, data, &self.h_lum);
            }
        } else {
            let u16s = self.planar_u16_row(src, 3, y, self.src_w);
            if self.dst_bpc <= 14 {
                hscale::hscale16to15(&mut out, &u16s, &self.h_lum, self.src_depth, self.src_is_rgb);
            } else {
                hscale::hscale16to19(&mut out, &u16s, &self.h_lum, self.src_depth, self.src_is_rgb);
            }
        }
        out
    }

    /// Horizontally scaled chroma lines indexed by source chroma row.
    fn hscale_chroma_lines(&self, src: &AVFrame) -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
        let n = self.chr_src_h as usize;
        if matches!(self.chr_in, ChrIn::Ones) {
            let ones = if self.dst_bpc <= 14 { 1 << 14 } else { 1 << 18 };
            let line = vec![ones; self.chr_dst_w as usize];
            return (vec![line.clone(); n], vec![line; n]);
        }
        let mut us = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        for row in 0..self.chr_src_h {
            let mut u = vec![0i32; self.chr_dst_w as usize];
            let mut v = vec![0i32; self.chr_dst_w as usize];
            match self.chr_in {
                ChrIn::Passthrough => {
                    if self.src_depth <= 8 {
                        if self.dst_bpc <= 14 {
                            if self.flags & SWS_FAST_BILINEAR != 0 {
                                hscale::hcscale_fast(
                                    &mut u,
                                    &mut v,
                                    self.src_row(src, 1, row),
                                    self.src_row(src, 2, row),
                                    self.chr_src_w,
                                    self.h_chr_x_inc,
                                );
                            } else {
                                hscale::hscale8to15(
                                    &mut u,
                                    self.src_row(src, 1, row),
                                    &self.h_chr,
                                );
                                hscale::hscale8to15(
                                    &mut v,
                                    self.src_row(src, 2, row),
                                    &self.h_chr,
                                );
                            }
                        } else {
                            hscale::hscale8to19(&mut u, self.src_row(src, 1, row), &self.h_chr);
                            hscale::hscale8to19(&mut v, self.src_row(src, 2, row), &self.h_chr);
                        }
                    } else {
                        let uu = self.planar_u16_row(src, 1, row, self.chr_src_w);
                        let vv = self.planar_u16_row(src, 2, row, self.chr_src_w);
                        if self.dst_bpc <= 14 {
                            hscale::hscale16to15(
                                &mut u, &uu, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                            hscale::hscale16to15(
                                &mut v, &vv, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                        } else {
                            hscale::hscale16to19(
                                &mut u, &uu, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                            hscale::hscale16to19(
                                &mut v, &vv, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                        }
                    }
                }
                ChrIn::Rgb24Half | ChrIn::Rgb24Full => {
                    let data = self.src_row(src, 0, row);
                    let half = matches!(self.chr_in, ChrIn::Rgb24Half);
                    let (cu, cv) = self.rgb24_to_uv(data, self.chr_src_w, half);
                    let cu: Vec<u16> = cu.iter().map(|&x| x as u16).collect();
                    let cv: Vec<u16> = cv.iter().map(|&x| x as u16).collect();
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 8, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 8, true);
                    }
                }
                ChrIn::Rgb32Half(p) | ChrIn::Rgb32Full(p) => {
                    let data = self.src_row(src, 0, row);
                    let half = matches!(self.chr_in, ChrIn::Rgb32Half(_));
                    let (cu, cv) = self.rgb32_to_uv(data, self.chr_src_w, half, p);
                    let cu: Vec<u16> = cu.iter().map(|&x| x as u16).collect();
                    let cv: Vec<u16> = cv.iter().map(|&x| x as u16).collect();
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 8, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 8, true);
                    }
                }
                ChrIn::Ones => {
                    // handled above
                }
                ChrIn::Yuyv422 | ChrIn::Uyvy422 | ChrIn::Yvyu422 | ChrIn::Vyu444 | ChrIn::Nv12 | ChrIn::Nv21 | ChrIn::Nv24 { .. } => {
                    // `yuy2ToUV_c` / `uyvyToUV_c` / `nv12ToUV_c` /
                    // `nv21ToUV_c` (NV24/NV42 reuse the semi-planar reader).
                    let data = match self.chr_in {
                        ChrIn::Nv12 | ChrIn::Nv21 | ChrIn::Nv24 { .. } => self.src_row(src, 1, row),
                        _ => self.src_row(src, 0, row),
                    };
                    let mut cu = vec![0u8; self.chr_src_w as usize];
                    let mut cv = vec![0u8; self.chr_src_w as usize];
                    match self.chr_in {
                        ChrIn::Yuyv422 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[4 * i + 1];
                                cv[i] = data[4 * i + 3];
                            }
                        }
                        ChrIn::Uyvy422 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[4 * i];
                                cv[i] = data[4 * i + 2];
                            }
                        }
                        ChrIn::Yvyu422 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[4 * i + 3];
                                cv[i] = data[4 * i + 1];
                            }
                        }
                        ChrIn::Vyu444 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[3 * i + 2];
                                cv[i] = data[3 * i];
                            }
                        }
                        ChrIn::Nv12 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[2 * i];
                                cv[i] = data[2 * i + 1];
                            }
                        }
                        ChrIn::Nv21 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[2 * i + 1];
                                cv[i] = data[2 * i];
                            }
                        }
                        ChrIn::Nv24 { swap } => {
                            for i in 0..self.chr_src_w as usize {
                                if swap {
                                    cu[i] = data[2 * i + 1];
                                    cv[i] = data[2 * i];
                                } else {
                                    cu[i] = data[2 * i];
                                    cv[i] = data[2 * i + 1];
                                }
                            }
                        }
                        _ => {}
                    }
                    if self.dst_bpc <= 14 {
                        if self.flags & SWS_FAST_BILINEAR != 0 {
                            // hcscale_fast reads src[xx + 1]; add the tail sample.
                            cu.push(*cu.last().unwrap());
                            cv.push(*cv.last().unwrap());
                            hscale::hcscale_fast(
                                &mut u,
                                &mut v,
                                &cu,
                                &cv,
                                self.chr_src_w,
                                self.h_chr_x_inc,
                            );
                        } else {
                            hscale::hscale8to15(&mut u, &cu, &self.h_chr);
                            hscale::hscale8to15(&mut v, &cv, &self.h_chr);
                        }
                    } else {
                        hscale::hscale8to19(&mut u, &cu, &self.h_chr);
                        hscale::hscale8to19(&mut v, &cv, &self.h_chr);
                    }
                }
                ChrIn::Rgb64Half {
                    bgr,
                    components,
                    be,
                }
                | ChrIn::Rgb64Full {
                    bgr,
                    components,
                    be,
                } => {
                    // `rgb48ToUV_c` / `rgb48ToUV_half_c` / `rgb64ToUV_c` /
                    // `rgb64ToUV_half_c`.
                    let data = self.src_row(src, 0, row);
                    let half = matches!(self.chr_in, ChrIn::Rgb64Half { .. });
                    let (cu, cv) =
                        self.rgb64_to_uv(data, self.chr_src_w, half, bgr, components, be);
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 16, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 16, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 16, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 16, true);
                    }
                }
                ChrIn::P01x { shift, be } => {
                    // `p010LEToUV_c` / `p016LEToUV_c`: the interleaved UV
                    // plane, each sample shifted into the intermediate range.
                    let data = self.src_row(src, 1, row);
                    let n = self.chr_src_w as usize;
                    let mut cu = vec![0u16; n];
                    let mut cv = vec![0u16; n];
                    for i in 0..n {
                        cu[i] = read_u16_at(data, 2 * i, be) >> shift;
                        cv[i] = read_u16_at(data, 2 * i + 1, be) >> shift;
                    }
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, self.src_depth, false);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, self.src_depth, false);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, self.src_depth, false);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, self.src_depth, false);
                    }
                }
            }
            if let Some(rc) = &self.chr_range {
                if self.dst_bpc <= 14 {
                    for buf in [&mut u, &mut v] {
                        for x in buf.iter_mut() {
                            let y = ((*x as i64 * rc.coeff as i64) + rc.offset) >> 14;
                            *x = (y as i32).min((1 << 15) - 1);
                        }
                    }
                } else {
                    // `chrRangeToJpeg16_c` / `chrRangeFromJpeg16_c`
                    for buf in [&mut u, &mut v] {
                        for x in buf.iter_mut() {
                            let y = ((*x as i64 * rc.coeff as i64) + rc.offset) >> 18;
                            *x = (y as i32).min((1 << 19) - 1);
                        }
                    }
                }
            }
            us.push(u);
            vs.push(v);
        }
        (us, vs)
    }

    // ------------------------------------------------------------------
    // output
    // ------------------------------------------------------------------

    fn dither_row(&self, y: i32) -> &'static [u8; 8] {
        if self.src_depth > 8 {
            &DITHER_8X8_128[(y & 7) as usize]
        } else {
            &PB_64
        }
    }

    pub fn run(&self, src: &AVFrame, dst: &mut PlaneBufs) -> Result<(), SwsError> {
        let mut lum_lines: Vec<Vec<i32>> = Vec::with_capacity(self.src_h as usize);
        for y in 0..self.src_h {
            lum_lines.push(self.hscale_luma_line(src, y));
        }
        let (chr_u, chr_v) = self.hscale_chroma_lines(src);
        let alpha_lines: Vec<Vec<i32>> = if self.has_alpha {
            (0..self.src_h).map(|y| self.hscale_alpha_line(src, y)).collect()
        } else {
            Vec::new()
        };

        match self.out {
            Out::Planar { depth } => {
                self.run_planar(&lum_lines, &chr_u, &chr_v, &alpha_lines, dst, depth)
            }
            Out::Packed8 { target, full } => {
                self.run_packed(&lum_lines, &chr_u, &chr_v, &alpha_lines, dst, target, full)
            }
            Out::PackedYuv { target } => {
                self.run_packed_yuv(&lum_lines, &chr_u, &chr_v, dst, target)
            }
            Out::Ya8 => self.run_ya8(&lum_lines, &alpha_lines, dst),
        }
    }

    fn run_planar(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        depth: i32,
    ) -> Result<(), SwsError> {
        if !self.has_alpha && !dst.data[3].is_empty() {
            // `ff_swscale`: an alpha destination without an alpha source is
            // filled with the maximum value.
            if depth > 8 {
                let val: u16 = (0xFFFFu32 >> (16 - depth)) as u16;
                let bytes = if fmt::is_be(self.dst_fmt) {
                    val.to_be_bytes()
                } else {
                    val.to_le_bytes()
                };
                for c in dst.data[3].chunks_exact_mut(2) {
                    c.copy_from_slice(&bytes);
                }
            } else {
                dst.data[3].fill(255);
            }
        }
        for y in 0..self.dst_h {
            let first = self.v_lum.pos[y as usize] as usize;
            let fsize = self.v_lum.size as usize;
            let filter = &self.v_lum.coeff[y as usize * fsize..(y as usize + 1) * fsize];
            let dither = self.dither_row(y);
            let row_stride = dst.stride[0] as usize;
            let bytes_per_sample = if depth > 8 { 2 } else { 1 };
            let row_len = self.dst_w as usize * bytes_per_sample;
            {
                let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
                if fsize == 1 {
                    write_plane1(&lum_lines[first], dest, depth, dither, 0);
                } else {
                    let lines: Vec<&[i32]> =
                        (0..fsize).map(|j| lum_lines[first + j].as_slice()).collect();
                    write_plane_x(filter, &lines, dest, depth, dither, 0);
                }
            }
            if self.has_alpha && !dst.data[3].is_empty() {
                // `lum_planar_vscale` alpha block: same vLum filter and
                // luma dither, written to plane 3.
                let row_stride = dst.stride[3] as usize;
                let dest = &mut dst.data[3][y as usize * row_stride..][..row_len];
                if fsize == 1 {
                    write_plane1(&alpha_lines[first], dest, depth, dither, 0);
                } else {
                    let lines: Vec<&[i32]> =
                        (0..fsize).map(|j| alpha_lines[first + j].as_slice()).collect();
                    write_plane_x(filter, &lines, dest, depth, dither, 0);
                }
            }

            if y & ((1 << self.chr_dst_v_sub) - 1) != 0 {
                continue;
            }
            if dst.data[1].is_empty() {
                // gray destination: upstream creates no chroma vscale descriptor
                continue;
            }
            let cy = y >> self.chr_dst_v_sub;
            let first = self.v_chr.pos[cy as usize] as usize;
            let fsize = self.v_chr.size as usize;
            let filter = &self.v_chr.coeff[cy as usize * fsize..(cy as usize + 1) * fsize];
            let dither = self.dither_row(cy);
            if fmt::is_semi_planar_yuv(self.dst_fmt) {
                // `yuv2nv12cX_c`: interleave U/V into plane 1 with the
                // chroma dither (U at i&7, V at (i+3)&7).
                let swapped = fmt::is_swapped_chroma(self.dst_fmt);
                let row_stride = dst.stride[1] as usize;
                let row_len = 2 * self.chr_dst_w as usize;
                let dest = &mut dst.data[1][cy as usize * row_stride..][..row_len];
                for i in 0..self.chr_dst_w as usize {
                    let mut u: i32 = (dither[i & 7] as i32) << 12;
                    let mut v: i32 = (dither[(i + 3) & 7] as i32) << 12;
                    for j in 0..fsize {
                        u = u.wrapping_add(
                            chr_u[first + j][i].wrapping_mul(filter[j] as i32),
                        );
                        v = v.wrapping_add(
                            chr_v[first + j][i].wrapping_mul(filter[j] as i32),
                        );
                    }
                    let (ub, vb) = (av_clip_uint8(u >> 19), av_clip_uint8(v >> 19));
                    if swapped {
                        dest[2 * i] = vb;
                        dest[2 * i + 1] = ub;
                    } else {
                        dest[2 * i] = ub;
                        dest[2 * i + 1] = vb;
                    }
                }
                continue;
            }
            for (plane, lines) in [(1usize, chr_u), (2usize, chr_v)] {
                let off = if plane == 1 { 0 } else { 3 };
                let row_stride = dst.stride[plane] as usize;
                let row_len = self.chr_dst_w as usize * bytes_per_sample;
                let dest = &mut dst.data[plane][cy as usize * row_stride..][..row_len];
                if fsize == 1 {
                    write_plane1(&lines[first], dest, depth, dither, off);
                } else {
                    let ls: Vec<&[i32]> =
                        (0..fsize).map(|j| lines[first + j].as_slice()).collect();
                    write_plane_x(filter, &ls, dest, depth, dither, off);
                }
            }
        }
        Ok(())
    }

    fn run_packed(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        target: Packed8,
        full: bool,
    ) -> Result<(), SwsError> {
        let step = target.step();
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfirst = self.v_chr.pos[cy] as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = self.dst_w as usize * step;
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let u_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_u[cfirst + j].as_slice()).collect();
            let v_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_v[cfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            if full && target.supports_full() {
                self.packed_full(dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src, y);
            } else if lfsize == 1 && cfsize == 1 {
                self.packed1(
                    dest,
                    target,
                    &lum_src[0],
                    &u_src[0],
                    &v_src[0],
                    None,
                    None,
                    0,
                    a_src.first().map(|s| *s),
                    y,
                );
            } else if lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                let uvalpha = cfilter[1] as i32;
                self.packed1(
                    dest,
                    target,
                    &lum_src[0],
                    &u_src[0],
                    &v_src[0],
                    Some(&u_src[1]),
                    Some(&v_src[1]),
                    uvalpha,
                    a_src.first().map(|s| *s),
                    y,
                );
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                let yalpha = lfilter[1] as i32;
                let uvalpha = cfilter[1] as i32;
                self.packed2(
                    dest,
                    target,
                    &lum_src[0],
                    &lum_src[1],
                    &u_src[0],
                    &u_src[1],
                    &v_src[0],
                    &v_src[1],
                    yalpha,
                    uvalpha,
                    a_src.first().map(|s| *s),
                    a_src.get(1).map(|s| *s),
                    y,
                );
            } else {
                self.packed_x(dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src, y);
            }
        }
        Ok(())
    }

    /// `yuv2vyu444_1_c`: one luma line, up to two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn vyu444_1(
        &self,
        dest: &mut [u8],
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
    ) {
        for i in 0..self.dst_w as usize {
            let mut y = (lum0[i] + 64) >> 7;
            let (mut u, mut v) = if uvalpha < 2048 {
                ((u0[i] + 64) >> 7, (v0[i] + 64) >> 7)
            } else {
                let uu1 = u1.expect("second chroma line");
                let vv1 = v1.expect("second chroma line");
                ((u0[i] + uu1[i] + 128) >> 8, (v0[i] + vv1[i] + 128) >> 8)
            };
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if u & 0x100 != 0 {
                u = av_clip_uint8(u) as i32;
            }
            if v & 0x100 != 0 {
                v = av_clip_uint8(v) as i32;
            }
            dest[3 * i] = v as u8;
            dest[3 * i + 1] = y as u8;
            dest[3 * i + 2] = u as u8;
        }
    }

    /// `yuv2vyu444_2_c`.
    #[allow(clippy::too_many_arguments)]
    fn vyu444_2(
        &self,
        dest: &mut [u8],
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
    ) {
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..self.dst_w as usize {
            let mut y = (lum0[i].wrapping_mul(yalpha1).wrapping_add(lum1[i].wrapping_mul(yalpha))) >> 19;
            let mut u = (u0[i].wrapping_mul(uvalpha1).wrapping_add(u1[i].wrapping_mul(uvalpha))) >> 19;
            let mut v = (v0[i].wrapping_mul(uvalpha1).wrapping_add(v1[i].wrapping_mul(uvalpha))) >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if u & 0x100 != 0 {
                u = av_clip_uint8(u) as i32;
            }
            if v & 0x100 != 0 {
                v = av_clip_uint8(v) as i32;
            }
            dest[3 * i] = v as u8;
            dest[3 * i + 1] = y as u8;
            dest[3 * i + 2] = u as u8;
        }
    }

    /// `yuv2vyu444_X_c`.
    fn vyu444_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
    ) {
        for i in 0..self.dst_w as usize {
            let mut y: i32 = 1 << 18;
            let mut uu: i32 = 1 << 18;
            let mut vv: i32 = 1 << 18;
            for j in 0..lum.len() {
                y = y.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let mut y = y >> 19;
            let mut uu = uu >> 19;
            let mut vv = vv >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if uu & 0x100 != 0 {
                uu = av_clip_uint8(uu) as i32;
            }
            if vv & 0x100 != 0 {
                vv = av_clip_uint8(vv) as i32;
            }
            dest[3 * i] = vv as u8;
            dest[3 * i + 1] = y as u8;
            dest[3 * i + 2] = uu as u8;
        }
    }

    // ---- packed YUV422 output (yuv2422 templates) ---------------------

    /// `yuv2ya8_{1,2,X}_c`: packed gray+alpha output. Chroma is ignored; the
    /// 1/2/X dispatch follows `packed_vscale` (which still looks at the
    /// chroma filter size).
    fn run_ya8(
        &self,
        lum_lines: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
    ) -> Result<(), SwsError> {
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = self.dst_w as usize * 2;
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            if lfsize == 1 && cfsize == 1 {
                self.ya8_1(dest, lum_src[0], a_src.first().copied());
            } else if lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.ya8_1(dest, lum_src[0], a_src.first().copied());
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.ya8_2(
                    dest,
                    lum_src[0],
                    lum_src[1],
                    a_src.first().copied(),
                    a_src.get(1).copied(),
                    lfilter[1] as i32,
                );
            } else {
                self.ya8_x(dest, &lum_src, lfilter, &a_src);
            }
        }
        Ok(())
    }

    fn ya8_1(&self, dest: &mut [u8], buf0: &[i32], abuf0: Option<&[i32]>) {
        for i in 0..self.dst_w as usize {
            let y = av_clip_uint8((buf0[i] + 64) >> 7);
            let a = match abuf0 {
                Some(ab) => {
                    let a = (ab[i] + 64) >> 7;
                    if a & 0x100 != 0 {
                        av_clip_uint8(a)
                    } else {
                        a as u8
                    }
                }
                None => 255,
            };
            dest[2 * i] = y;
            dest[2 * i + 1] = a;
        }
    }

    fn ya8_2(
        &self,
        dest: &mut [u8],
        buf0: &[i32],
        buf1: &[i32],
        abuf0: Option<&[i32]>,
        abuf1: Option<&[i32]>,
        yalpha: i32,
    ) {
        let yalpha1 = 4096 - yalpha;
        for i in 0..self.dst_w as usize {
            let y = av_clip_uint8((buf0[i] * yalpha1 + buf1[i] * yalpha) >> 19);
            let a = match (abuf0, abuf1) {
                (Some(a0), Some(a1)) => av_clip_uint8((a0[i] * yalpha1 + a1[i] * yalpha) >> 19),
                _ => 255,
            };
            dest[2 * i] = y;
            dest[2 * i + 1] = a;
        }
    }

    fn ya8_x(&self, dest: &mut [u8], lum: &[&[i32]], lum_filter: &[i16], alpha: &[&[i32]]) {
        for i in 0..self.dst_w as usize {
            let mut yy: i32 = 1 << 18;
            let mut aa: i32 = 1 << 18;
            for j in 0..lum.len() {
                yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
                if j < alpha.len() {
                    aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                }
            }
            let mut y = yy >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            let a = if alpha.is_empty() {
                255
            } else {
                let mut a = aa >> 19;
                if a & 0x100 != 0 {
                    a = av_clip_uint8(a) as i32;
                }
                a as u8
            };
            dest[2 * i] = y as u8;
            dest[2 * i + 1] = a;
        }
    }

    /// `packed_vscale` for the `yuv2422` writers: the same 1/2/X dispatch as
    /// RGB packed output, but with no "full" variant (upstream has none for
    /// packed YUV).
    fn run_packed_yuv(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        dst: &mut PlaneBufs,
        target: PackedYuv,
    ) -> Result<(), SwsError> {
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfirst = self.v_chr.pos[cy] as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = self.dst_w as usize * target.step();
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let u_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_u[cfirst + j].as_slice()).collect();
            let v_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_v[cfirst + j].as_slice()).collect();

            if target == PackedYuv::Vyu444 {
                // `yuv2vyu444_{1,2,X}_c`: one triple per output pixel.
                if lfsize == 1 && cfsize == 1 {
                    self.vyu444_1(dest, lum_src[0], u_src[0], v_src[0], None, None, 0);
                } else if lfsize == 1
                    && cfsize == 2
                    && cfilter[1] + cfilter[0] == 4096
                    && cfilter[1] <= 4096
                {
                    self.vyu444_1(
                        dest,
                        lum_src[0],
                        u_src[0],
                        v_src[0],
                        Some(u_src[1]),
                        Some(v_src[1]),
                        cfilter[1] as i32,
                    );
                } else if lfsize == 2
                    && cfsize == 2
                    && lfilter[1] + lfilter[0] == 4096
                    && lfilter[1] <= 4096
                    && cfilter[1] + cfilter[0] == 4096
                    && cfilter[1] <= 4096
                {
                    self.vyu444_2(
                        dest,
                        lum_src[0],
                        lum_src[1],
                        u_src[0],
                        u_src[1],
                        v_src[0],
                        v_src[1],
                        lfilter[1] as i32,
                        cfilter[1] as i32,
                    );
                } else {
                    self.vyu444_x(dest, &lum_src, lfilter, &u_src, &v_src, cfilter);
                }
                continue;
            }

            if lfsize == 1 && cfsize == 1 {
                self.packed_yuv1(dest, target, lum_src[0], u_src[0], v_src[0], None, None, 0);
            } else if lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                let uvalpha = cfilter[1] as i32;
                self.packed_yuv1(
                    dest,
                    target,
                    lum_src[0],
                    u_src[0],
                    v_src[0],
                    Some(u_src[1]),
                    Some(v_src[1]),
                    uvalpha,
                );
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.packed_yuv2(
                    dest,
                    target,
                    lum_src[0],
                    lum_src[1],
                    u_src[0],
                    u_src[1],
                    v_src[0],
                    v_src[1],
                    lfilter[1] as i32,
                    cfilter[1] as i32,
                );
            } else {
                self.packed_yuv_x(dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter);
            }
        }
        Ok(())
    }

    /// `yuv2422_1_c_template`: one luma line, up to two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv1(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        if uvalpha < 2048 {
            for i in 0..pairs {
                let (l1, l2) = pair_at(lum0, i);
                let y1 = (l1 + 64) >> 7;
                let y2 = (l2 + 64) >> 7;
                let u = (u0[i] + 64) >> 7;
                let v = (v0[i] + 64) >> 7;
                let (y1, y2, u, v) = clip_yuv4(y1, y2, u, v);
                write_yuv422(dest, 4 * i, target, y1, u, y2, v);
            }
        } else {
            let uu1 = u1.expect("second chroma line");
            let vv1 = v1.expect("second chroma line");
            for i in 0..pairs {
                let (l1, l2) = pair_at(lum0, i);
                let y1 = (l1 + 64) >> 7;
                let y2 = (l2 + 64) >> 7;
                let u = (u0[i] + uu1[i] + 128) >> 8;
                let v = (v0[i] + vv1[i] + 128) >> 8;
                let (y1, y2, u, v) = clip_yuv4(y1, y2, u, v);
                write_yuv422(dest, 4 * i, target, y1, u, y2, v);
            }
        }
    }

    /// `yuv2422_2_c_template`: two luma and two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv2(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..pairs {
            let (a1l, a2l) = pair_at(lum0, i);
            let (b1l, b2l) = pair_at(lum1, i);
            let y1 = (a1l.wrapping_mul(yalpha1).wrapping_add(b1l.wrapping_mul(yalpha))) >> 19;
            let y2 = (a2l.wrapping_mul(yalpha1).wrapping_add(b2l.wrapping_mul(yalpha))) >> 19;
            let u = (u0[i].wrapping_mul(uvalpha1).wrapping_add(u1[i].wrapping_mul(uvalpha))) >> 19;
            let v = (v0[i].wrapping_mul(uvalpha1).wrapping_add(v1[i].wrapping_mul(uvalpha))) >> 19;
            let (y1, y2, u, v) = clip_yuv4(y1, y2, u, v);
            write_yuv422(dest, 4 * i, target, y1, u, y2, v);
        }
    }

    /// `yuv2422_X_c_template`: general filter sizes.
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv_x(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        for i in 0..pairs {
            let mut y1: i32 = 1 << 18;
            let mut y2: i32 = 1 << 18;
            let mut uu: i32 = 1 << 18;
            let mut vv: i32 = 1 << 18;
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i);
                y1 = y1.wrapping_add(l1.wrapping_mul(lum_filter[j] as i32));
                y2 = y2.wrapping_add(l2.wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let y1 = y1 >> 19;
            let y2 = y2 >> 19;
            let uu = uu >> 19;
            let vv = vv >> 19;
            let (y1, y2, uu, vv) = clip_yuv4(y1, y2, uu, vv);
            write_yuv422(dest, 4 * i, target, y1, uu, y2, vv);
        }
    }

    // ---- packed output helpers ----------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn pair_rgb(
        &self,
        target: Packed8,
        y1: i32,
        y2: i32,
        u: i32,
        v: i32,
        a1: i32,
        a2: i32,
        dest: &mut [u8],
        y: i32,
    ) {
        let t = self.yuv2rgb.as_ref().expect("yuv2rgb tables");
        let (r_off, g_off, b_off) = (
            t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize],
            t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
                + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize],
            t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize],
        );
        let get = |off: i32, y: i32| t.y_table[(off + y) as usize];
        match target {
            Packed8::Rgb24 | Packed8::Bgr24 => {
                let (r1, g1, b1) = (
                    get(r_off, y1) as u8,
                    get(g_off, y1) as u8,
                    get(b_off, y1) as u8,
                );
                let (r2, g2, b2) = (
                    get(r_off, y2) as u8,
                    get(g_off, y2) as u8,
                    get(b_off, y2) as u8,
                );
                if target == Packed8::Rgb24 {
                    dest[0] = r1;
                    dest[1] = g1;
                    dest[2] = b1;
                    dest[3] = r2;
                    dest[4] = g2;
                    dest[5] = b2;
                } else {
                    dest[0] = b1;
                    dest[1] = g1;
                    dest[2] = r1;
                    dest[3] = b2;
                    dest[4] = g2;
                    dest[5] = r2;
                }
            }
            Packed8::Rgba | Packed8::Bgra => {
                let mut p1 =
                    get(r_off, y1).wrapping_add(get(g_off, y1)).wrapping_add(get(b_off, y1));
                let mut p2 =
                    get(r_off, y2).wrapping_add(get(g_off, y2)).wrapping_add(get(b_off, y2));
                if self.has_alpha {
                    // `PUTRGBA` with abase 24 on little-endian hosts.
                    p1 = p1.wrapping_add((a1 as u32) << 24);
                    p2 = p2.wrapping_add((a2 as u32) << 24);
                }
                dest[0..4].copy_from_slice(&p1.to_le_bytes());
                dest[4..8].copy_from_slice(&p2.to_le_bytes());
            }
            Packed8::X2Rgb10 | Packed8::X2Bgr10 => {
                // `yuv2rgb_write` X2RGB10/X2BGR10: no dither, both pixels.
                let p1 =
                    get(r_off, y1).wrapping_add(get(g_off, y1)).wrapping_add(get(b_off, y1));
                dest[0..4].copy_from_slice(&p1.to_le_bytes());
                if dest.len() >= 8 {
                    let p2 = get(r_off, y2)
                        .wrapping_add(get(g_off, y2))
                        .wrapping_add(get(b_off, y2));
                    dest[4..8].copy_from_slice(&p2.to_le_bytes());
                }
            }
            Packed8::Rgb565
            | Packed8::Bgr565
            | Packed8::Rgb555
            | Packed8::Bgr555
            | Packed8::Rgb444
            | Packed8::Bgr444 => {
                // `yuv2rgb_write` 15/16/12-bit branch with the 2x2 / 4x4
                // ordered dithers.
                let (dr1, dg1, db1, dr2, dg2, db2): (i32, i32, i32, i32, i32, i32) = match target {
                    Packed8::Rgb565 | Packed8::Bgr565 => (
                        DITHER_2X2_8[(y & 1) as usize][0] as i32,
                        DITHER_2X2_4[(y & 1) as usize][0] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][0] as i32,
                        DITHER_2X2_8[(y & 1) as usize][1] as i32,
                        DITHER_2X2_4[(y & 1) as usize][1] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][1] as i32,
                    ),
                    Packed8::Rgb555 | Packed8::Bgr555 => (
                        DITHER_2X2_8[(y & 1) as usize][0] as i32,
                        DITHER_2X2_8[(y & 1) as usize][1] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][0] as i32,
                        DITHER_2X2_8[(y & 1) as usize][1] as i32,
                        DITHER_2X2_8[(y & 1) as usize][0] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][1] as i32,
                    ),
                    _ => (
                        DITHER_4X4_16[(y & 3) as usize][0] as i32,
                        DITHER_4X4_16[(y & 3) as usize][1] as i32,
                        DITHER_4X4_16[((y & 3) ^ 3) as usize][0] as i32,
                        DITHER_4X4_16[(y & 3) as usize][1] as i32,
                        DITHER_4X4_16[(y & 3) as usize][0] as i32,
                        DITHER_4X4_16[((y & 3) ^ 3) as usize][1] as i32,
                    ),
                };
                let p1 = (get(r_off, y1 + dr1) as u16)
                    .wrapping_add(get(g_off, y1 + dg1) as u16)
                    .wrapping_add(get(b_off, y1 + db1) as u16);
                dest[0..2].copy_from_slice(&p1.to_le_bytes());
                if dest.len() >= 4 {
                    let p2 = (get(r_off, y2 + dr2) as u16)
                        .wrapping_add(get(g_off, y2 + dg2) as u16)
                        .wrapping_add(get(b_off, y2 + db2) as u16);
                    dest[2..4].copy_from_slice(&p2.to_le_bytes());
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed1(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
        y: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        for i in 0..pairs {
            let (l1, l2) = pair_at(lum0, i);
            let y1 = (l1 + 64) >> 7;
            let y2 = (l2 + 64) >> 7;
            let (u, v) = if uvalpha == 0 {
                ((u0[i] + 64) >> 7, (v0[i] + 64) >> 7)
            } else {
                let uvalpha1 = 4096 - uvalpha;
                let uu1 = u1.expect("second chroma line");
                let vv1 = v1.expect("second chroma line");
                (
                    (u0[i] * uvalpha1 + uu1[i] * uvalpha + (128 << 11)) >> 19,
                    (v0[i] * uvalpha1 + vv1[i] * uvalpha + (128 << 11)) >> 19,
                )
            };
            let (a1, a2) = match alpha0 {
                Some(al) if uvalpha == 0 => {
                    let (x1, x2) = pair_at(al, i);
                    (
                        av_clip_uint8((x1 * 255 + 16384) >> 15) as i32,
                        av_clip_uint8((x2 * 255 + 16384) >> 15) as i32,
                    )
                }
                Some(al) => {
                    let (x1, x2) = pair_at(al, i);
                    (
                        av_clip_uint8((x1 + 64) >> 7) as i32,
                        av_clip_uint8((x2 + 64) >> 7) as i32,
                    )
                }
                None => (0, 0),
            };
            self.pair_rgb(target, y1, y2, u, v, a1, a2, &mut dest[i * 2 * step..], y);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed2(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
        alpha1: Option<&[i32]>,
        y: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..pairs {
            let (a1l, a2l) = pair_at(lum0, i);
            let (b1l, b2l) = pair_at(lum1, i);
            let y1 = (a1l * yalpha1 + b1l * yalpha) >> 19;
            let y2 = (a2l * yalpha1 + b2l * yalpha) >> 19;
            let u = (u0[i] * uvalpha1 + u1[i] * uvalpha) >> 19;
            let v = (v0[i] * uvalpha1 + v1[i] * uvalpha) >> 19;
            let (a1, a2) = match (alpha0, alpha1) {
                (Some(a0), Some(a1)) => {
                    let (x1, x2) = pair_at(a0, i);
                    let (z1, z2) = pair_at(a1, i);
                    (
                        av_clip_uint8((x1 * yalpha1 + z1 * yalpha) >> 19) as i32,
                        av_clip_uint8((x2 * yalpha1 + z2 * yalpha) >> 19) as i32,
                    )
                }
                _ => (0, 0),
            };
            self.pair_rgb(target, y1, y2, u, v, a1, a2, &mut dest[i * 2 * step..], y);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_x(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
        y: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        for i in 0..pairs {
            let mut yy1 = 1 << 18;
            let mut yy2 = 1 << 18;
            let mut uu = 1 << 18;
            let mut vv = 1 << 18;
            let mut aa1 = 1 << 18;
            let mut aa2 = 1 << 18;
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i);
                yy1 += l1 * lum_filter[j] as i32;
                yy2 += l2 * lum_filter[j] as i32;
            }
            for j in 0..u.len() {
                uu += u[j][i] * chr_filter[j] as i32;
                vv += v[j][i] * chr_filter[j] as i32;
            }
            for j in 0..alpha.len() {
                let (x1, x2) = pair_at(alpha[j], i);
                aa1 += x1 * lum_filter[j] as i32;
                aa2 += x2 * lum_filter[j] as i32;
            }
            let (mut a1, mut a2) = (aa1 >> 19, aa2 >> 19);
            if (a1 | a2) & 0x100 != 0 {
                a1 = av_clip_uint8(a1) as i32;
                a2 = av_clip_uint8(a2) as i32;
            }
            self.pair_rgb(
                target,
                yy1 >> 19,
                yy2 >> 19,
                uu >> 19,
                vv >> 19,
                a1,
                a2,
                &mut dest[i * 2 * step..],
                y,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_full(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
        _y: i32,
    ) {
        let step = target.step();
        for i in 0..self.dst_w as usize {
            let mut yy = 1 << 9;
            let mut uu = (1 << 9) - (128 << 19);
            let mut vv = (1 << 9) - (128 << 19);
            let mut aa = 1 << 18;
            for j in 0..lum.len() {
                yy += lum[j][i] * lum_filter[j] as i32;
            }
            for j in 0..u.len() {
                uu += u[j][i] * chr_filter[j] as i32;
                vv += v[j][i] * chr_filter[j] as i32;
            }
            for j in 0..alpha.len() {
                aa += alpha[j][i] * lum_filter[j] as i32;
            }
            let mut a = aa >> 19;
            if a & 0x100 != 0 {
                a = av_clip_uint8(a) as i32;
            }
            self.write_full(target, yy >> 10, uu >> 10, vv >> 10, a, &mut dest[i * step..]);
        }
    }

    fn write_full(&self, target: Packed8, y: i32, u: i32, v: i32, a: i32, dest: &mut [u8]) {
        let t = self.yuv2rgb.as_ref().expect("tables");
        let mut y = y.wrapping_sub(t.yuv2rgb_y_offset);
        y = y.wrapping_mul(t.yuv2rgb_y_coeff);
        y = y.wrapping_add(1 << 21);
        let mut r = (y as u32)
            .wrapping_add((v as u32).wrapping_mul(t.yuv2rgb_v2r_coeff as u32)) as i32;
        let mut g = (y as u32)
            .wrapping_add((v as u32).wrapping_mul(t.yuv2rgb_v2g_coeff as u32))
            .wrapping_add((u as u32).wrapping_mul(t.yuv2rgb_u2g_coeff as u32)) as i32;
        let mut b = (y as u32)
            .wrapping_add((u as u32).wrapping_mul(t.yuv2rgb_u2b_coeff as u32)) as i32;
        if ((r | g | b) as u32) & 0xC000_0000 != 0 {
            r = clip_uintp2(r, 30);
            g = clip_uintp2(g, 30);
            b = clip_uintp2(b, 30);
        }
        match target {
            Packed8::Rgb24 => {
                dest[0] = (r >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (b >> 22) as u8;
            }
            Packed8::Bgr24 => {
                dest[0] = (b >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (r >> 22) as u8;
            }
            Packed8::Rgba => {
                dest[0] = (r >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (b >> 22) as u8;
                dest[3] = if self.has_alpha { a as u8 } else { 255 };
            }
            Packed8::Bgra => {
                dest[0] = (b >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (r >> 22) as u8;
                dest[3] = if self.has_alpha { a as u8 } else { 255 };
            }
            Packed8::X2Rgb10 => {
                // `yuv2rgb_write_full` X2RGB10LE.
                let r = (r >> 20) as u32;
                let g = (g >> 20) as u32;
                let b = (b >> 20) as u32;
                let v = (3u32 << 30) + (r << 20) + (g << 10) + b;
                dest[0..4].copy_from_slice(&v.to_le_bytes());
            }
            Packed8::X2Bgr10 => {
                // `yuv2rgb_write_full` X2BGR10LE.
                let r = (r >> 20) as u32;
                let g = (g >> 20) as u32;
                let b = (b >> 20) as u32;
                let v = (3u32 << 30) + (b << 20) + (g << 10) + r;
                dest[0..4].copy_from_slice(&v.to_le_bytes());
            }
            Packed8::Rgb565
            | Packed8::Bgr565
            | Packed8::Rgb555
            | Packed8::Bgr555
            | Packed8::Rgb444
            | Packed8::Bgr444 => {
                // Upstream has no full-chroma writer for the 15/16-bit RGB
                // targets; run_packed never selects this path for them.
                debug_assert!(false, "no full-chroma writer for 15/16-bit RGB output");
            }
        }
    }
}

fn clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// The shared `if ((Y1 | Y2 | U | V) & 0x100)` clip of the packed writers.
fn clip_yuv4(y1: i32, y2: i32, u: i32, v: i32) -> (i32, i32, i32, i32) {
    if (y1 | y2 | u | v) & 0x100 != 0 {
        (
            av_clip_uint8(y1) as i32,
            av_clip_uint8(y2) as i32,
            av_clip_uint8(u) as i32,
            av_clip_uint8(v) as i32,
        )
    } else {
        (y1, y2, u, v)
    }
}

/// `output_pixels` of `yuv2422_*_c_template`. Writes past the row end (odd
/// width) are dropped: upstream's last pair reads padding that is not part
/// of the visible frame.
fn write_yuv422(dest: &mut [u8], pos: usize, target: PackedYuv, y1: i32, u: i32, y2: i32, v: i32) {
    let vals = match target {
        PackedYuv::Yuyv422 => [y1, u, y2, v],
        PackedYuv::Yvyu422 => [y1, v, y2, u],
        PackedYuv::Uyvy422 => [u, y1, v, y2],
        PackedYuv::Vyu444 => unreachable!("VYU444 has its own writers"),
    };
    for (k, val) in vals.into_iter().enumerate() {
        if pos + k < dest.len() {
            dest[pos + k] = val as u8;
        }
    }
}

/// `yuv2plane1_8_c` / `yuv2plane1_16_c`.
pub fn write_plane1(src: &[i32], dest: &mut [u8], depth: i32, dither: &[u8; 8], offset: usize) {
    if depth <= 8 {
        for i in 0..dest.len() {
            let val = (src[i] + dither[(i + offset) & 7] as i32) >> 7;
            dest[i] = val.clamp(0, 255) as u8;
        }
    } else if depth == 16 {
        for i in 0..dest.len() / 2 {
            let val = src[i] + (1 << 2);
            let out = (val >> 3) as u16;
            dest[2 * i..2 * i + 2].copy_from_slice(&out.to_le_bytes());
        }
    } else {
        panic!("unsupported planar output depth {depth}");
    }
}

/// `yuv2planeX_8_c` / `yuv2planeX_16_c`.
pub fn write_plane_x(
    filter: &[i16],
    src: &[&[i32]],
    dest: &mut [u8],
    depth: i32,
    dither: &[u8; 8],
    offset: usize,
) {
    if depth <= 8 {
        for i in 0..dest.len() {
            let mut val = (dither[(i + offset) & 7] as i32) << 12;
            for (j, line) in src.iter().enumerate() {
                val = val.wrapping_add(line[i].wrapping_mul(filter[j] as i32) as u32 as i32);
            }
            dest[i] = (val >> 19).clamp(0, 255) as u8;
        }
    } else if depth == 16 {
        for i in 0..dest.len() / 2 {
            let mut val: i32 = (1 << 14) - 0x4000_0000;
            for (j, line) in src.iter().enumerate() {
                val = val.wrapping_add(line[i].wrapping_mul(filter[j] as i32));
            }
            let out = (0x8000i32.wrapping_add(av_clip_int16(val >> 15) as i32)) as u16;
            dest[2 * i..2 * i + 2].copy_from_slice(&out.to_le_bytes());
        }
    } else {
        panic!("unsupported planar output depth {depth}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_convert_8bit_limited_to_full() {
        let (lum, chr) = init_range_convert(false, true, 8);
        // solve_range_convert(src 16..235 -> 0..255)
        assert_eq!(lum.coeff, 19078);
        assert_eq!(lum.offset, -39084288);
        // chroma 16..240 -> 0..255
        assert_eq!(chr.coeff, 18652);
        assert_eq!(chr.offset, -38207488);
    }

    #[test]
    fn range_convert_8bit_full_to_limited() {
        let (lum, chr) = init_range_convert(true, false, 8);
        // 0..255 -> 16..235
        assert_eq!(lum.coeff, 14071);
        assert_eq!(lum.offset, 33561472);
        // 0..255 -> 16..240
        assert_eq!(chr.coeff, 14393);
        assert_eq!(chr.offset, 33537152);
    }

    #[test]
    fn dither_table_matches_upstream() {
        assert_eq!(DITHER_8X8_128[0], [36, 68, 60, 92, 34, 66, 58, 90]);
        assert_eq!(DITHER_8X8_128[1], [100, 4, 124, 28, 98, 2, 122, 26]);
        assert_eq!(DITHER_8X8_128[7], [112, 16, 104, 8, 118, 22, 110, 14]);
        assert_eq!(DITHER_8X8_128[8], DITHER_8X8_128[0]);
        assert_eq!(PB_64, [64; 8]);
    }

    #[test]
    fn plane1_rounding() {
        let src = [0i32, 63, 64, 127, 128, 16383, 16384];
        let mut dst = [0u8; 7];
        write_plane1(&src, &mut dst, 8, &PB_64, 0);
        assert_eq!(dst, [0, 0, 1, 1, 1, 128, 128]);
    }

    #[test]
    fn plane1_16bit_rounding() {
        // yuv2plane1_16: (src + 4) >> 3
        let src = [0i32, 4, 8, 12, 131068, 131072];
        let mut dst = [0u8; 12];
        write_plane1(&src, &mut dst, 16, &PB_64, 0);
        let vals: Vec<u16> = (0..6)
            .map(|i| u16::from_le_bytes([dst[2 * i], dst[2 * i + 1]]))
            .collect();
        assert_eq!(vals, [0, 1, 1, 2, 16384, 16384]);
    }
}
