//! Bayer -> RGB24/RGB48/YUV420P unscaled converters
//! (`swscale_unscaled.c` `bayer_to_*_wrapper` + `bayer_template.c`).
//!
//! The wrappers process a whole slice; the 2x2 block macros are shared
//! between all twelve source formats through `BayerPattern` (R/G/B phase)
//! and `BayerDepth` (`BAYER_8`/`BAYER_16LE`/`BAYER_16BE`).

use crate::unscaled::{rgb24_to_yv12, Rgb2YuvTable};

/// Bayer layout of the source format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BayerPattern {
    Bggr,
    Rggb,
    Gbrg,
    Grbg,
}

impl BayerPattern {
    /// Macro variant selector: `#if defined(BAYER_BGGR) || defined(BAYER_RGGB)`.
    fn variant1(self) -> bool {
        matches!(self, BayerPattern::Bggr | BayerPattern::Rggb)
    }
    /// Component positions: `#if defined(BAYER_BGGR) || defined(BAYER_GBRG)`
    /// gives `BAYER_R == 0`, otherwise `BAYER_R == 2`.
    fn r_pos(self) -> usize {
        if matches!(self, BayerPattern::Bggr | BayerPattern::Gbrg) {
            0
        } else {
            2
        }
    }
    fn b_pos(self) -> usize {
        if matches!(self, BayerPattern::Bggr | BayerPattern::Gbrg) {
            2
        } else {
            0
        }
    }
}

/// Sample layout of the source format (`BAYER_8`, `BAYER_16LE`, `BAYER_16BE`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BayerDepth {
    B8,
    B16Le,
    B16Be,
}

impl BayerDepth {
    fn size(self) -> i64 {
        if self == BayerDepth::B8 {
            1
        } else {
            2
        }
    }
    fn shift(self) -> u32 {
        if self == BayerDepth::B8 {
            0
        } else {
            8
        }
    }
    fn read(self, data: &[u8], off: usize) -> u32 {
        match self {
            BayerDepth::B8 => data[off] as u32,
            BayerDepth::B16Le => u16::from_le_bytes([data[off], data[off + 1]]) as u32,
            BayerDepth::B16Be => u16::from_be_bytes([data[off], data[off + 1]]) as u32,
        }
    }
}

/// `S(y, x)` / `T(y, x)` view of the source, anchored at a 2x2 block.
struct BayerSrc<'a> {
    data: &'a [u8],
    stride: i64,
    depth: BayerDepth,
    base_row: i64,
    base_col: i64,
}

impl BayerSrc<'_> {
    fn s(&self, y: i64, x: i64) -> u32 {
        let row = self.base_row + y;
        let col = self.base_col + x;
        let off = row * self.stride + col * self.depth.size();
        assert!(off >= 0, "bayer source read before the plane");
        self.depth.read(self.data, off as usize)
    }
}

/// Destination view (`R(y,x)`, `G(y,x)`, `B(y,x)` in the template).
struct BayerDst<'a> {
    data: &'a mut [u8],
    base: i64,
    stride: i64,
    bps16: bool,
    r: usize,
    g: usize,
    b: usize,
}

impl BayerDst<'_> {
    fn set(&mut self, y: i64, x: i64, comp: usize, v: u32) {
        let step = if self.bps16 { 2i64 } else { 1 };
        let off = self.base + y * self.stride + (x * 3 + comp as i64) * step;
        let off = off as usize;
        if self.bps16 {
            self.data[off..off + 2].copy_from_slice(&(v as u16).to_le_bytes());
        } else {
            self.data[off] = v as u8;
        }
    }
    fn r(&mut self, y: i64, x: i64, v: u32) {
        let c = self.r;
        self.set(y, x, c, v);
    }
    fn g(&mut self, y: i64, x: i64, v: u32) {
        let c = self.g;
        self.set(y, x, c, v);
    }
    fn b(&mut self, y: i64, x: i64, v: u32) {
        let c = self.b;
        self.set(y, x, c, v);
    }
}

/// One 2x2 block: the `BAYER_TO_RGB24_COPY/INTERPOLATE` (or RGB48) macros.
fn rgb_block(src: &BayerSrc, dst: &mut BayerDst, interpolate: bool, sh: u32, variant1: bool) {
    if variant1 {
        if !interpolate {
            let v = src.s(1, 1) >> sh;
            dst.r(0, 0, v);
            dst.r(0, 1, v);
            dst.r(1, 1, v);
            dst.r(1, 0, v);
            dst.g(0, 1, src.s(0, 1) >> sh);
            let v = (src.s(0, 1) + src.s(1, 0)) >> (1 + sh);
            dst.g(0, 0, v);
            dst.g(1, 1, v);
            dst.g(1, 0, src.s(1, 0) >> sh);
            let v = src.s(0, 0) >> sh;
            dst.b(1, 1, v);
            dst.b(0, 0, v);
            dst.b(0, 1, v);
            dst.b(1, 0, v);
        } else {
            dst.r(0, 0, (src.s(-1, -1) + src.s(-1, 1) + src.s(1, -1) + src.s(1, 1)) >> (2 + sh));
            dst.g(0, 0, (src.s(-1, 0) + src.s(0, -1) + src.s(0, 1) + src.s(1, 0)) >> (2 + sh));
            dst.b(0, 0, src.s(0, 0) >> sh);
            dst.r(0, 1, (src.s(-1, 1) + src.s(1, 1)) >> (1 + sh));
            dst.g(0, 1, src.s(0, 1) >> sh);
            dst.b(0, 1, (src.s(0, 0) + src.s(0, 2)) >> (1 + sh));
            dst.r(1, 0, (src.s(1, -1) + src.s(1, 1)) >> (1 + sh));
            dst.g(1, 0, src.s(1, 0) >> sh);
            dst.b(1, 0, (src.s(0, 0) + src.s(2, 0)) >> (1 + sh));
            dst.r(1, 1, src.s(1, 1) >> sh);
            dst.g(1, 1, (src.s(0, 1) + src.s(1, 0) + src.s(1, 2) + src.s(2, 1)) >> (2 + sh));
            dst.b(1, 1, (src.s(0, 0) + src.s(0, 2) + src.s(2, 0) + src.s(2, 2)) >> (2 + sh));
        }
    } else if !interpolate {
        let v = src.s(1, 0) >> sh;
        dst.r(0, 0, v);
        dst.r(0, 1, v);
        dst.r(1, 1, v);
        dst.r(1, 0, v);
        dst.g(0, 0, src.s(0, 0) >> sh);
        dst.g(1, 1, src.s(1, 1) >> sh);
        let v = (src.s(0, 0) + src.s(1, 1)) >> (1 + sh);
        dst.g(0, 1, v);
        dst.g(1, 0, v);
        let v = src.s(0, 1) >> sh;
        dst.b(1, 1, v);
        dst.b(0, 0, v);
        dst.b(0, 1, v);
        dst.b(1, 0, v);
    } else {
        dst.r(0, 0, (src.s(-1, 0) + src.s(1, 0)) >> (1 + sh));
        dst.g(0, 0, src.s(0, 0) >> sh);
        dst.b(0, 0, (src.s(0, -1) + src.s(0, 1)) >> (1 + sh));
        dst.r(0, 1, (src.s(-1, 0) + src.s(-1, 2) + src.s(1, 0) + src.s(1, 2)) >> (2 + sh));
        dst.g(0, 1, (src.s(-1, 1) + src.s(0, 0) + src.s(0, 2) + src.s(1, 1)) >> (2 + sh));
        dst.b(0, 1, src.s(0, 1) >> sh);
        dst.r(1, 0, src.s(1, 0) >> sh);
        dst.g(1, 0, (src.s(0, 0) + src.s(1, -1) + src.s(1, 1) + src.s(2, 0)) >> (2 + sh));
        dst.b(1, 0, (src.s(0, -1) + src.s(0, 1) + src.s(2, -1) + src.s(2, 1)) >> (2 + sh));
        dst.r(1, 1, (src.s(1, 0) + src.s(1, 2)) >> (1 + sh));
        dst.g(1, 1, src.s(1, 1) >> sh);
        dst.b(1, 1, (src.s(0, 1) + src.s(2, 1)) >> (1 + sh));
    }
}


/// One block row of `bayer_*_to_rgb24_*` (8-bit destination).
#[allow(clippy::too_many_arguments)]
fn rgb24_row(
    pat: BayerPattern,
    depth: BayerDepth,
    src: &[u8],
    src_stride: i64,
    src_row: i64,
    dst: &mut [u8],
    dst_base: i64,
    dst_stride: i64,
    width: i32,
    interpolate: bool,
) {
    let mut d = BayerDst {
        data: dst,
        base: dst_base,
        stride: dst_stride,
        bps16: false,
        r: pat.r_pos(),
        g: 1,
        b: pat.b_pos(),
    };
    let mut x = 0i32;
    while x < width {
        let s = BayerSrc {
            data: src,
            stride: src_stride,
            depth,
            base_row: src_row,
            base_col: x as i64,
        };
        d.base = dst_base + (x as i64) * 3;
        rgb_block(&s, &mut d, interpolate && x >= 2 && x < width - 2, depth.shift(), pat.variant1());
        x += 2;
    }
}

/// One block row of `bayer_*_to_rgb48_*` (16-bit destination).
#[allow(clippy::too_many_arguments)]
fn rgb48_row(
    pat: BayerPattern,
    depth: BayerDepth,
    src: &[u8],
    src_stride: i64,
    src_row: i64,
    dst: &mut [u8],
    dst_base: i64,
    dst_stride: i64,
    width: i32,
    interpolate: bool,
) {
    let mut d = BayerDst {
        data: dst,
        base: dst_base,
        stride: dst_stride,
        bps16: true,
        r: pat.r_pos(),
        g: 1,
        b: pat.b_pos(),
    };
    let mut x = 0i32;
    while x < width {
        let s = BayerSrc {
            data: src,
            stride: src_stride,
            depth,
            base_row: src_row,
            base_col: x as i64,
        };
        d.base = dst_base + (x as i64) * 6;
        rgb_block(&s, &mut d, interpolate && x >= 2 && x < width - 2, 0, pat.variant1());
        x += 2;
    }
}

/// One block row of `bayer_*_to_yv12_*`.
#[allow(clippy::too_many_arguments)]
fn yv12_row(
    pat: BayerPattern,
    depth: BayerDepth,
    src: &[u8],
    src_stride: i64,
    src_row: i64,
    dst_y: &mut [u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    luma_stride: i64,
    y_row: i64,
    c_row: i64,
    width: i32,
    rgb2yuv: &Rgb2YuvTable,
    interpolate: bool,
) {
    let mut tmp = [0u8; 12];
    let mut x = 0i32;
    let mut dx = 0usize;
    let mut dc = 0usize;
    while x < width {
        {
            let mut d = BayerDst {
                data: &mut tmp,
                base: 0,
                stride: 6,
                bps16: false,
                r: pat.r_pos(),
                g: 1,
                b: pat.b_pos(),
            };
            let s = BayerSrc {
                data: src,
                stride: src_stride,
                depth,
                base_row: src_row,
                base_col: x as i64,
            };
            rgb_block(&s, &mut d, interpolate && x >= 2 && x < width - 2, depth.shift(), pat.variant1());
        }
        if luma_stride >= 0 {
            // rgb24toyv12_2x2: ff_rgb24toyv12(src, dstY, dstV, dstU, 2, 2,
            //                               luma_stride, 0, 6, rgb2yuv)
            rgb24_to_yv12(
                &tmp,
                6,
                &mut dst_y[(y_row + dx as i64) as usize..],
                luma_stride as usize,
                &mut dst_v[(c_row + dc as i64) as usize..],
                &mut dst_u[(c_row + dc as i64) as usize..],
                0,
                2,
                2,
                rgb2yuv,
            );
        } else {
            // Negative luma stride: the block is written bottom-up.
            let mut y2 = [0u8; 2];
            let mut u1 = [0u8; 1];
            let mut v1 = [0u8; 1];
            rgb24_to_yv12(&tmp, 6, &mut y2, 1, &mut v1, &mut u1, 0, 2, 2, rgb2yuv);
            let row = (y_row + dx as i64) as usize;
            dst_y[row] = y2[0];
            dst_y[row - (-luma_stride) as usize] = y2[1];
            dst_u[(c_row + dc as i64) as usize] = u1[0];
            dst_v[(c_row + dc as i64) as usize] = v1[0];
        }
        x += 2;
        dx += 2;
        dc += 1;
    }
}

/// `bayer_to_rgb24_wrapper` (swscale_unscaled.c) for one whole slice.
#[allow(clippy::too_many_arguments)]
pub fn bayer_to_rgb24(
    pat: BayerPattern,
    depth: BayerDepth,
    src: &[u8],
    src_stride: i64,
    dst: &mut [u8],
    dst_stride: i64,
    width: i32,
    height: i32,
) {
    let mut srow = 0i64;
    let mut drow = 0i64;
    rgb24_row(pat, depth, src, src_stride, srow, dst, drow * dst_stride, dst_stride, width, false);
    srow += 2;
    drow += 2;
    let mut i = 2;
    while i < height - 2 {
        rgb24_row(pat, depth, src, src_stride, srow, dst, drow * dst_stride, dst_stride, width, true);
        srow += 2;
        drow += 2;
        i += 2;
    }
    if i + 1 == height {
        rgb24_row(pat, depth, src, -src_stride, srow, dst, drow * dst_stride, -dst_stride, width, false);
    } else if i < height {
        rgb24_row(pat, depth, src, src_stride, srow, dst, drow * dst_stride, dst_stride, width, false);
    }
}

/// `bayer_to_rgb48_wrapper` (swscale_unscaled.c) for one whole slice.
#[allow(clippy::too_many_arguments)]
pub fn bayer_to_rgb48(
    pat: BayerPattern,
    depth: BayerDepth,
    src: &[u8],
    src_stride: i64,
    dst: &mut [u8],
    dst_stride: i64,
    width: i32,
    height: i32,
) {
    let mut srow = 0i64;
    let mut drow = 0i64;
    rgb48_row(pat, depth, src, src_stride, srow, dst, drow * dst_stride, dst_stride, width, false);
    srow += 2;
    drow += 2;
    let mut i = 2;
    while i < height - 2 {
        rgb48_row(pat, depth, src, src_stride, srow, dst, drow * dst_stride, dst_stride, width, true);
        srow += 2;
        drow += 2;
        i += 2;
    }
    if i + 1 == height {
        rgb48_row(pat, depth, src, -src_stride, srow, dst, drow * dst_stride, -dst_stride, width, false);
    } else if i < height {
        rgb48_row(pat, depth, src, src_stride, srow, dst, drow * dst_stride, dst_stride, width, false);
    }
}

/// `bayer_to_yv12_wrapper` (swscale_unscaled.c) for one whole slice.
#[allow(clippy::too_many_arguments)]
pub fn bayer_to_yv12(
    pat: BayerPattern,
    depth: BayerDepth,
    src: &[u8],
    src_stride: i64,
    dst_y: &mut [u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: [i64; 3],
    width: i32,
    height: i32,
    rgb2yuv: &Rgb2YuvTable,
) {
    let mut srow = 0i64;
    let mut yrow = 0i64;
    let mut crow = 0i64;
    yv12_row(pat, depth, src, src_stride, srow, dst_y, dst_u, dst_v, dst_stride[0], yrow * dst_stride[0], crow * dst_stride[1], width, rgb2yuv, false);
    srow += 2;
    yrow += 2;
    crow += 1;
    let mut i = 2;
    while i < height - 2 {
        yv12_row(pat, depth, src, src_stride, srow, dst_y, dst_u, dst_v, dst_stride[0], yrow * dst_stride[0], crow * dst_stride[1], width, rgb2yuv, true);
        srow += 2;
        yrow += 2;
        crow += 1;
        i += 2;
    }
    if i + 1 == height {
        // Negative strides: the block is anchored at the last row.
        yv12_row(pat, depth, src, -src_stride, srow, dst_y, dst_u, dst_v, -dst_stride[0], yrow * dst_stride[0], crow * dst_stride[1], width, rgb2yuv, false);
    } else if i < height {
        yv12_row(pat, depth, src, src_stride, srow, dst_y, dst_u, dst_v, dst_stride[0], yrow * dst_stride[0], crow * dst_stride[1], width, rgb2yuv, false);
    }
}
