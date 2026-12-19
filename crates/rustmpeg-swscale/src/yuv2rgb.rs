//! `libswscale/yuv2rgb.c` (+ the `YUV420FUNC`/`YUV422FUNC` converters it
//! registers): YUV -> packed RGB lookup tables and the byte-exact direct
//! converters used when no scaling is required.
//!
//! The table construction is a literal port of `ff_yuv2rgb_c_init_tables`
//! for the packed depths this crate targets (12, 15, 16, 24, 30 and 32
//! bits). Pointer-based C tables are modelled as element offsets into a
//! flat `y_table`, keeping the exact integer arithmetic of the original.

use crate::fmt;
use rustmpeg_util::char::av_clip_uint8;
use rustmpeg_util::pixfmt::*;

pub const YUVRGB_TABLE_HEADROOM: i32 = 512;
pub const YUVRGB_TABLE_LUMA_HEADROOM: i32 = 512;

const TABLE_SIZE: usize = (256 + 2 * YUVRGB_TABLE_HEADROOM as usize) as usize;

/// Lookup tables equivalent to `SwsInternal::{table_rV, table_gU,
/// table_bU, table_gV}` plus the flat luma table(s) they point into.
#[derive(Debug, Clone, Default)]
pub struct Yuv2RgbTables {
    /// Flat table storage (8/16/32-bit entries widened to u32).
    pub y_table: Vec<u32>,
    pub table_rv: Vec<i32>,
    pub table_gu: Vec<i32>,
    pub table_bu: Vec<i32>,
    pub table_gv: Vec<i32>,
    pub yuv2rgb_y_offset: i32,
    pub yuv2rgb_y_coeff: i32,
    pub yuv2rgb_v2r_coeff: i32,
    pub yuv2rgb_v2g_coeff: i32,
    pub yuv2rgb_u2g_coeff: i32,
    pub yuv2rgb_u2b_coeff: i32,
}

#[inline]
fn clip8(v: i32) -> i32 {
    av_clip_uint8(v) as i32
}

fn round_to_int16(f: i64) -> i32 {
    let r = ((f + (1 << 15)) >> 16) as i32;
    if r < -0x7FFF {
        0x8000
    } else if r > 0x7FFF {
        0x7FFF
    } else {
        r
    }
}

/// `fill_table`: table[i] = base + (clip8(i-headroom)*inc >> 16) - (inc >> 9).
fn fill_table(table: &mut [i32], inc: i64) {
    for i in 0..TABLE_SIZE {
        let cb = clip8(i as i32 - YUVRGB_TABLE_HEADROOM) as i64 * inc;
        table[i] = ((cb >> 16) as i32) - ((inc >> 9) as i32);
    }
}

/// `fill_gv_table`: table[i] = -(inc >> 9) + (clip8(i-headroom)*inc >> 16).
fn fill_gv_table(table: &mut [i32], inc: i64) {
    let off = -((inc >> 9) as i32);
    for i in 0..TABLE_SIZE {
        let cb = clip8(i as i32 - YUVRGB_TABLE_HEADROOM) as i64 * inc;
        table[i] = off + ((cb >> 16) as i32);
    }
}

/// `isRgb` predicate of `ff_yuv2rgb_c_init_tables`, restricted to the
/// packed formats this crate supports.
fn is_rgb(dst_format: i32) -> bool {
    dst_format == fmt::AV_PIX_FMT_RGB32
        || dst_format == fmt::AV_PIX_FMT_RGB32_1
        || dst_format == AV_PIX_FMT_BGR24
        || dst_format == fmt::AV_PIX_FMT_X2RGB10LE
        || dst_format == fmt::AV_PIX_FMT_RGB565BE
        || dst_format == AV_PIX_FMT_RGB565LE
        || dst_format == fmt::AV_PIX_FMT_RGB555BE
        || dst_format == AV_PIX_FMT_RGB555LE
        || dst_format == fmt::AV_PIX_FMT_RGB444BE
        || dst_format == fmt::AV_PIX_FMT_RGB444LE
}

/// `AV_PIX_FMT_NE(be, le)` on this little-endian host resolves to the second
/// argument. Upstream calls it as `AV_PIX_FMT_NE(RGB565LE, RGB565BE)` (the
/// native id first), so `isNotNe` is true for the *big-endian* variants.
fn is_not_ne(dst_format: i32) -> bool {
    matches!(
        dst_format,
        fmt::AV_PIX_FMT_X2RGB10BE
            | fmt::AV_PIX_FMT_X2BGR10BE
            | fmt::AV_PIX_FMT_RGB565BE
            | fmt::AV_PIX_FMT_BGR565BE
            | fmt::AV_PIX_FMT_RGB555BE
            | fmt::AV_PIX_FMT_BGR555BE
            | fmt::AV_PIX_FMT_RGB444BE
            | fmt::AV_PIX_FMT_BGR444BE
    )
}

/// `av_clip_uintp2_c`.
fn clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// Literal port of `ff_yuv2rgb_c_init_tables` for a packed RGB destination.
///
/// `inv_table` is the `{crv, cbu, cgu, cgv}` coefficient set, `full_range`
/// is the *source* range flag (`srcRange` in `sws_setColorspaceDetails`).
pub fn yuv2rgb_c_init_tables(
    dst_format: i32,
    src_format: i32,
    inv_table: [i32; 4],
    full_range: bool,
    brightness: i32,
    contrast: i32,
    saturation: i32,
) -> Yuv2RgbTables {
    let is_rgb = is_rgb(dst_format);

    let yoffs = (if full_range { 384 } else { 326 }) + YUVRGB_TABLE_LUMA_HEADROOM;
    let table_plane_size = 1024 + 2 * YUVRGB_TABLE_LUMA_HEADROOM;

    let mut crv = inv_table[0] as i64;
    let mut cbu = inv_table[1] as i64;
    let mut cgu = -(inv_table[2] as i64);
    let mut cgv = -(inv_table[3] as i64);
    let mut cy: i64 = 1 << 16;
    let mut oy: i64 = 0;

    if !full_range {
        cy = (cy * 255) / 219;
        oy = 16 << 16;
    } else {
        crv = (crv * 224) / 255;
        cbu = (cbu * 224) / 255;
        cgu = (cgu * 224) / 255;
        cgv = (cgv * 224) / 255;
    }

    let (contrast64, saturation64) = (contrast as i64, saturation as i64);
    cy = (cy * contrast64) >> 16;
    crv = (crv * contrast64 * saturation64) >> 32;
    cbu = (cbu * contrast64 * saturation64) >> 32;
    cgu = (cgu * contrast64 * saturation64) >> 32;
    cgv = (cgv * contrast64 * saturation64) >> 32;
    oy -= 256 * brightness as i64;

    let mut out = Yuv2RgbTables {
        y_table: Vec::new(),
        table_rv: vec![0; TABLE_SIZE],
        table_gu: vec![0; TABLE_SIZE],
        table_bu: vec![0; TABLE_SIZE],
        table_gv: vec![0; TABLE_SIZE],
        yuv2rgb_y_coeff: round_to_int16(cy * (1 << 13)),
        yuv2rgb_y_offset: round_to_int16(oy * (1 << 9)) as i16 as i32,
        yuv2rgb_v2r_coeff: round_to_int16(crv * (1 << 13)),
        yuv2rgb_v2g_coeff: round_to_int16(cgv * (1 << 13)),
        yuv2rgb_u2g_coeff: round_to_int16(cgu * (1 << 13)),
        yuv2rgb_u2b_coeff: round_to_int16(cbu * (1 << 13)),
    };

    // scale coefficients by cy
    crv = ((crv * (1 << 16)) + 0x8000) / cy.max(1);
    cbu = ((cbu * (1 << 16)) + 0x8000) / cy.max(1);
    cgu = ((cgu * (1 << 16)) + 0x8000) / cy.max(1);
    cgv = ((cgv * (1 << 16)) + 0x8000) / cy.max(1);

    let plane = table_plane_size as usize;
    let yoffs = yoffs as usize;

    match fmt::bits_per_pixel(dst_format) {
        24 | 48 => {
            let mut y_table = vec![0u32; plane];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane {
                y_table[i] = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                yb += cy;
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32;
                out.table_bu[i] += yoffs as i32;
            }
            out.y_table = y_table;
        }
        12 => {
            let rbase = if is_rgb { 8 } else { 0 };
            let gbase = 4;
            let bbase = if is_rgb { 0 } else { 8 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - (YUVRGB_TABLE_LUMA_HEADROOM as i64) * cy - oy;
            for i in 0..plane {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i] = (yval >> 4) << rbase;
                y_table[i + plane] = (yval >> 4) << gbase;
                y_table[i + 2 * plane] = (yval >> 4) << bbase;
                yb += cy;
            }
            if is_not_ne(dst_format) {
                for v in y_table.iter_mut() {
                    *v = (*v as u16).swap_bytes() as u32;
                }
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        15 | 16 => {
            let bpp = fmt::bits_per_pixel(dst_format);
            let rbase = if is_rgb { bpp - 5 } else { 0 };
            let gbase = 5;
            let bbase = if is_rgb { 0 } else { bpp - 5 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - (YUVRGB_TABLE_LUMA_HEADROOM as i64) * cy - oy;
            for i in 0..plane {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i] = (yval >> 3) << rbase;
                y_table[i + plane] = (yval >> (18 - bpp)) << gbase;
                y_table[i + 2 * plane] = (yval >> 3) << bbase;
                yb += cy;
            }
            if is_not_ne(dst_format) {
                for v in y_table.iter_mut() {
                    *v = (*v as u16).swap_bytes() as u32;
                }
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        30 => {
            let rbase = if is_rgb { 20 } else { 0 };
            let gbase = 10;
            let bbase = if is_rgb { 0 } else { 20 };
            let need_alpha = fmt::is_alpha(src_format);
            let abase = if need_alpha { 0 } else { 30 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - (YUVRGB_TABLE_LUMA_HEADROOM as i64) * cy - oy;
            for i in 0..plane {
                let yval = clip_uintp2(((yb + 0x8000) >> 14) as i32, 10) as u32;
                y_table[i] = (yval << rbase)
                    + if need_alpha { 0 } else { 255u32 << abase };
                y_table[i + plane] = yval << gbase;
                y_table[i + 2 * plane] = yval << bbase;
                yb += cy;
            }
            if is_not_ne(dst_format) {
                for v in y_table.iter_mut() {
                    *v = v.swap_bytes();
                }
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        32 | 64 => {
            let base = if dst_format == fmt::AV_PIX_FMT_RGB32_1
                || dst_format == fmt::AV_PIX_FMT_BGR32_1
            {
                8
            } else {
                0
            };
            let rbase = base + if is_rgb { 16 } else { 0 };
            let gbase = base + 8;
            let bbase = base + if is_rgb { 0 } else { 16 };
            let need_alpha = fmt::is_alpha(src_format);
            let abase = if need_alpha { 0 } else { (base + 24) & 31 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i] = (yval << rbase) + if need_alpha { 0 } else { 255u32 << abase };
                y_table[i + plane] = yval << gbase;
                y_table[i + 2 * plane] = yval << bbase;
                yb += cy;
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        bpp => panic!("yuv2rgb table depth not ported: {bpp} bpp"),
    }
    out
}

/// `ff_dither_2x2_4` (output.c).
pub const DITHER_2X2_4: [[u8; 8]; 3] = [
    [1, 3, 1, 3, 1, 3, 1, 3],
    [2, 0, 2, 0, 2, 0, 2, 0],
    [1, 3, 1, 3, 1, 3, 1, 3],
];

/// `ff_dither_2x2_8` (output.c).
pub const DITHER_2X2_8: [[u8; 8]; 3] = [
    [6, 2, 6, 2, 6, 2, 6, 2],
    [0, 4, 0, 4, 0, 4, 0, 4],
    [6, 2, 6, 2, 6, 2, 6, 2],
];

/// `ff_dither_4x4_16` (output.c).
pub const DITHER_4X4_16: [[u8; 8]; 5] = [
    [8, 4, 11, 7, 8, 4, 11, 7],
    [2, 14, 1, 13, 2, 14, 1, 13],
    [10, 6, 9, 5, 10, 6, 9, 5],
    [0, 12, 3, 15, 0, 12, 3, 15],
    [8, 4, 11, 7, 8, 4, 11, 7],
];

/// One `AVPixFmtDescriptor`-driven dither row read: C indexes a row pointer as
/// `row[idx]`, which for `idx >= 8` continues into the next row of the flat
/// array.
#[inline]
fn dither_at(table: &[[u8; 8]], row: usize, idx: usize) -> i32 {
    let flat = row * 8 + idx;
    table[flat / 8][flat % 8] as i32
}

/// 15/16/12-bit packed RGB targets of the direct dither converters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DitherTarget {
    Rgb565,
    Rgb555,
    Rgb444,
}

/// Write one pixel pair of the ordered-dither converters at `pair`-th pair of
/// the row starting at `dst[base..]`.
#[allow(clippy::too_many_arguments)]
fn put_dither_pair(
    t: &Yuv2RgbTables,
    target: DitherTarget,
    dst: &mut [u8],
    base: usize,
    lum: &[u8],
    lum_off: usize,
    u: i32,
    v: i32,
    o: usize,
    yrow: usize,
) {
    let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
        + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
    let y1 = lum[lum_off] as i32;
    let y2 = lum[lum_off + 1] as i32;
    let (p1, p2) = match target {
        DitherTarget::Rgb565 => {
            let dr1 = dither_at(&DITHER_2X2_8, yrow & 1, o);
            let dg1 = dither_at(&DITHER_2X2_4, yrow & 1, o);
            let db1 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
            let dr2 = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
            let dg2 = dither_at(&DITHER_2X2_4, yrow & 1, o + 1);
            let db2 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o + 1);
            (
                (t.y_table[(r_off + y1 + dr1) as usize] as u16)
                    .wrapping_add(t.y_table[(g_off + y1 + dg1) as usize] as u16)
                    .wrapping_add(t.y_table[(b_off + y1 + db1) as usize] as u16),
                (t.y_table[(r_off + y2 + dr2) as usize] as u16)
                    .wrapping_add(t.y_table[(g_off + y2 + dg2) as usize] as u16)
                    .wrapping_add(t.y_table[(b_off + y2 + db2) as usize] as u16),
            )
        }
        DitherTarget::Rgb555 => {
            let dr1 = dither_at(&DITHER_2X2_8, yrow & 1, o);
            let dg1 = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
            let db1 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
            let dr2 = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
            let dg2 = dither_at(&DITHER_2X2_8, yrow & 1, o);
            let db2 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o + 1);
            (
                (t.y_table[(r_off + y1 + dr1) as usize] as u16)
                    .wrapping_add(t.y_table[(g_off + y1 + dg1) as usize] as u16)
                    .wrapping_add(t.y_table[(b_off + y1 + db1) as usize] as u16),
                (t.y_table[(r_off + y2 + dr2) as usize] as u16)
                    .wrapping_add(t.y_table[(g_off + y2 + dg2) as usize] as u16)
                    .wrapping_add(t.y_table[(b_off + y2 + db2) as usize] as u16),
            )
        }
        DitherTarget::Rgb444 => {
            let dr1 = dither_at(&DITHER_4X4_16, yrow & 3, o);
            let dr2 = dither_at(&DITHER_4X4_16, yrow & 3, o + 1);
            (
                (t.y_table[(r_off + y1 + dr1) as usize] as u16)
                    .wrapping_add(t.y_table[(g_off + y1 + dr1) as usize] as u16)
                    .wrapping_add(t.y_table[(b_off + y1 + dr1) as usize] as u16),
                (t.y_table[(r_off + y2 + dr2) as usize] as u16)
                    .wrapping_add(t.y_table[(g_off + y2 + dr2) as usize] as u16)
                    .wrapping_add(t.y_table[(b_off + y2 + dr2) as usize] as u16),
            )
        }
    };
    let off = base + 2 * lum_off;
    if off + 2 <= dst.len() {
        dst[off..off + 2].copy_from_slice(&p1.to_le_bytes());
    }
    if off + 4 <= dst.len() {
        dst[off + 2..off + 4].copy_from_slice(&p2.to_le_bytes());
    }
}

/// One source plane with an arbitrary stride.
#[derive(Clone, Copy)]
pub struct PlaneRow<'a> {
    pub data: &'a [u8],
    pub stride: i64,
}

/// Direct YUV -> 15/16/12-bit packed RGB converters
/// (`YUV420FUNC_DITHER` / `YUV422FUNC_DITHER` bodies): the ordered-dither
/// kernels with their 8-pixel unrolled groups and partial-width tails.
#[allow(clippy::too_many_arguments)]
pub fn yuv2rgb_direct_dither(
    t: &Yuv2RgbTables,
    src: [PlaneRow<'_>; 3],
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: i32,
    dst_h: i32,
    yuv420: bool,
    target: DitherTarget,
) {
    let w = dst_w as usize;
    let h = dst_h as usize;
    let s0 = src[0].stride as usize;
    let s1 = src[1].stride as usize;
    let s2 = src[2].stride as usize;
    let mut y = 0usize;
    while y < h {
        // Upstream assumes an even height here (the wrapper requires it);
        // clamp so odd heights cannot read past the frame.
        let y2row = (y + 1).min(h - 1);
        let row_y1 = src[0].data;
        let row_y2 = src[0].data;
        let cy = if yuv420 { y / 2 } else { y };
        let row_u1 = src[1].data;
        let row_v1 = src[2].data;
        let (row_u2, row_v2) = if yuv420 {
            (row_u1, row_v1)
        } else {
            (row_u1, row_v1)
        };
        let y1base = y * s0;
        let y2base = y2row * s0;
        let c1base = cy * s1;
        let c2base = if yuv420 { c1base } else { (cy + 1) * s1 };
        let cv2base = if yuv420 { cy * s2 } else { (cy + 1) * s2 };

        let out1 = y * dst_stride;
        let out2 = y2row * dst_stride;
        let mut py1 = 0usize;
        let mut py2 = 0usize;
        let mut ci1 = 0usize;
        let mut ci2 = 0usize;

        let groups = w >> 3;
        for _ in 0..groups {
            for i in 0..4 {
                let o = 2 * i;
                put_dither_pair(
                    t, target, dst, out1, &row_y1[y1base..], py1 + 2 * i,
                    row_u1[c1base + ci1 + i] as i32, row_v1[c1base + ci1 + i] as i32,
                    o, y,
                );
                put_dither_pair(
                    t, target, dst, out2, &row_y2[y2base..], py2 + 2 * i,
                    row_u2[c2base + ci2 + i] as i32, row_v2[cv2base + ci2 + i] as i32,
                    o + 8, y,
                );
            }
            py1 += 8;
            py2 += 8;
            ci1 += 4;
            ci2 += 4;
        }
        // The three partial tails of ENDYUV2RGBLINE: 4, 2 and 1 pixels.
        if w & 4 != 0 {
            put_dither_pair(
                t, target, dst, out1, &row_y1[y1base..], py1,
                row_u1[c1base + ci1] as i32, row_v1[c1base + ci1] as i32, 0, y,
            );
            put_dither_pair(
                t, target, dst, out2, &row_y2[y2base..], py2,
                row_u2[c2base + ci2] as i32, row_v2[cv2base + ci2] as i32, 8, y,
            );
            py1 += 4;
            py2 += 4;
            ci1 += 2;
            ci2 += 2;
        }
        if w & 2 != 0 {
            put_dither_pair(
                t, target, dst, out1, &row_y1[y1base..], py1,
                row_u1[c1base + ci1] as i32, row_v1[c1base + ci1] as i32, 0, y,
            );
            put_dither_pair(
                t, target, dst, out2, &row_y2[y2base..], py2,
                row_u2[c2base + ci2] as i32, row_v2[cv2base + ci2] as i32, 8, y,
            );
            py1 += 2;
            py2 += 2;
            ci1 += 1;
            ci2 += 1;
        }
        if w & 1 != 0 {
            let o = (dst_w & 6) as usize;
            put_dither_single(
                t, target, dst, out1, &row_y1[y1base..], py1,
                row_u1[c1base + ci1] as i32, row_v1[c1base + ci1] as i32, o, y,
            );
            put_dither_single(
                t, target, dst, out2, &row_y2[y2base..], py2,
                row_u2[c2base + ci2] as i32, row_v2[cv2base + ci2] as i32, o + 8, y,
            );
        }
        y += 2;
    }
}

/// `PUTFUNC##_ODD`: one pixel of the ordered-dither converters.
#[allow(clippy::too_many_arguments)]
fn put_dither_single(
    t: &Yuv2RgbTables,
    target: DitherTarget,
    dst: &mut [u8],
    base: usize,
    lum: &[u8],
    lum_off: usize,
    u: i32,
    v: i32,
    o: usize,
    yrow: usize,
) {
    let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
        + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
    let yy = lum[lum_off] as i32;
    let p = match target {
        DitherTarget::Rgb565 => {
            let dr = dither_at(&DITHER_2X2_8, yrow & 1, o);
            let dg = dither_at(&DITHER_2X2_4, yrow & 1, o);
            let db = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
            (t.y_table[(r_off + yy + dr) as usize] as u16)
                .wrapping_add(t.y_table[(g_off + yy + dg) as usize] as u16)
                .wrapping_add(t.y_table[(b_off + yy + db) as usize] as u16)
        }
        DitherTarget::Rgb555 => {
            let dr = dither_at(&DITHER_2X2_8, yrow & 1, o);
            let dg = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
            let db = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
            (t.y_table[(r_off + yy + dr) as usize] as u16)
                .wrapping_add(t.y_table[(g_off + yy + dg) as usize] as u16)
                .wrapping_add(t.y_table[(b_off + yy + db) as usize] as u16)
        }
        DitherTarget::Rgb444 => {
            let dd = dither_at(&DITHER_4X4_16, yrow & 3, o);
            (t.y_table[(r_off + yy + dd) as usize] as u16)
                .wrapping_add(t.y_table[(g_off + yy + dd) as usize] as u16)
                .wrapping_add(t.y_table[(b_off + yy + dd) as usize] as u16)
        }
    };
    let off = base + 2 * lum_off;
    if off + 2 <= dst.len() {
        dst[off..off + 2].copy_from_slice(&p.to_le_bytes());
    }
}

impl PlaneRow<'_> {
    #[inline]
    pub fn byte(&self, i: i64) -> u8 {
        self.data[i as usize]
    }
}

#[inline]
fn table_get(t: &Yuv2RgbTables, off: i32, y: i32) -> u32 {
    t.y_table[(off + y) as usize]
}

/// Direct YUV -> packed RGB converter (`YUV420FUNC`/`YUV422FUNC` bodies) for
/// 24/32-bit packed destinations.
///
/// `yuv420` selects the 2x2 chroma sharing of the 420 macros; otherwise the
/// 422 macros (chroma shared by two horizontal pixels on each line).
#[allow(clippy::too_many_arguments)]
pub fn yuv2rgb_direct(
    t: &Yuv2RgbTables,
    src: [PlaneRow<'_>; 3],
    alpha: Option<PlaneRow<'_>>,
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: i32,
    dst_h: i32,
    yuv420: bool,
    target: i32,
) {
    let bpp = fmt::bits_per_pixel(target) / 8;
    let pairs = (dst_w + 1) >> 1;
    for y in 0..dst_h {
        let py = y as i64;
        let cy = if yuv420 { (y >> 1) as i64 } else { y as i64 };
        let row = &mut dst[y as usize * dst_stride..];
        for i in 0..pairs {
            let x1 = 2 * i;
            let x2 = 2 * i + 1;
            let y1 = src[0].byte(py * src[0].stride + x1 as i64) as i32;
            let y2 = if x2 < dst_w {
                src[0].byte(py * src[0].stride + x2 as i64) as i32
            } else {
                0
            };
            let u = src[1].byte(cy * src[1].stride + i as i64) as i32;
            let v = src[2].byte(cy * src[2].stride + i as i64) as i32;
            let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
            let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
                + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
            let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
            if bpp == 3 {
                let base = i as usize * 6;
                let (r1, g1, b1) = (
                    table_get(t, r_off, y1) as u8,
                    table_get(t, g_off, y1) as u8,
                    table_get(t, b_off, y1) as u8,
                );
                if target == AV_PIX_FMT_RGB24 {
                    row[base] = r1;
                    row[base + 1] = g1;
                    row[base + 2] = b1;
                } else {
                    row[base] = b1;
                    row[base + 1] = g1;
                    row[base + 2] = r1;
                }
                if x2 < dst_w {
                    let (r2, g2, b2) = (
                        table_get(t, r_off, y2) as u8,
                        table_get(t, g_off, y2) as u8,
                        table_get(t, b_off, y2) as u8,
                    );
                    if target == AV_PIX_FMT_RGB24 {
                        row[base + 3] = r2;
                        row[base + 4] = g2;
                        row[base + 5] = b2;
                    } else {
                        row[base + 3] = b2;
                        row[base + 4] = g2;
                        row[base + 5] = r2;
                    }
                }
            } else {
                let base = i as usize * 8;
                let mut p1 =
                    table_get(t, r_off, y1) + table_get(t, g_off, y1) + table_get(t, b_off, y1);
                if let Some(a) = &alpha {
                    // `PUTRGBA`: alpha sits at bit 24 for the 32-bit targets.
                    p1 += (a.byte(py * a.stride + x1 as i64) as u32) << 24;
                }
                row[base..base + 4].copy_from_slice(&p1.to_le_bytes());
                if x2 < dst_w {
                    let mut p2 = table_get(t, r_off, y2)
                        + table_get(t, g_off, y2)
                        + table_get(t, b_off, y2);
                    if let Some(a) = &alpha {
                        p2 += (a.byte(py * a.stride + x2 as i64) as u32) << 24;
                    }
                    row[base + 4..base + 8].copy_from_slice(&p2.to_le_bytes());
                }
            }
        }
    }
}

/// `AV_PIX_FMT_RGB32` etc. are endian aliases; the test set only uses the
/// 24/32-bit packed formats, so only their LE identities matter here.
pub use crate::fmt::{AV_PIX_FMT_BGR32, AV_PIX_FMT_BGR32_1, AV_PIX_FMT_RGB32, AV_PIX_FMT_RGB32_1};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bt601_limited_coefficients() {
        let t = yuv2rgb_c_init_tables(
            AV_PIX_FMT_RGB24,
            AV_PIX_FMT_YUV420P,
            crate::fmt::get_coefficients(crate::fmt::SWS_CS_DEFAULT),
            false,
            0,
            1 << 16,
            1 << 16,
        );
        assert_eq!(t.yuv2rgb_y_coeff, 9539);
        assert_eq!(t.yuv2rgb_y_offset, 8192);
        assert_eq!(t.yuv2rgb_v2r_coeff, 13075);
        assert_eq!(t.yuv2rgb_v2g_coeff, -6660);
        assert_eq!(t.yuv2rgb_u2g_coeff, -3209);
        assert_eq!(t.yuv2rgb_u2b_coeff, 16525);
        assert_eq!(t.y_table.len(), 2048);
        // table_rV[512 + 0] points before the luma table headroom
        assert_eq!(t.table_rv[512], 838 - (89830 >> 9));
        // Y=74, U=221, V=166 (the first testsrc2 pixel) -> R=126
        let r_off = t.table_rv[(166 + YUVRGB_TABLE_HEADROOM) as usize];
        assert_eq!(t.y_table[(r_off + 74) as usize], 126);
    }

    #[test]
    fn rgba_table_layout() {
        // RGBA on LE is BGR32: R at byte 0, G at 8, B at 16, A at 24.
        let t = yuv2rgb_c_init_tables(
            AV_PIX_FMT_RGBA,
            AV_PIX_FMT_YUV420P,
            crate::fmt::get_coefficients(crate::fmt::SWS_CS_DEFAULT),
            false,
            0,
            1 << 16,
            1 << 16,
        );
        let g_off = t.table_gu[(128 + YUVRGB_TABLE_HEADROOM) as usize]
            + t.table_gv[(128 + YUVRGB_TABLE_HEADROOM) as usize];
        let r_off = t.table_rv[(128 + YUVRGB_TABLE_HEADROOM) as usize];
        let b_off = t.table_bu[(128 + YUVRGB_TABLE_HEADROOM) as usize];
        let y = 128;
        let rv = t.y_table[(r_off + y) as usize];
        let gv = t.y_table[(g_off + y) as usize];
        let bv = t.y_table[(b_off + y) as usize];
        // RGBA bytes: R at 0, G at 8, B at 16, A at 24
        assert_eq!(rv & 0xFF, gv >> 8);
        assert_eq!(rv & 0xFF, bv >> 16);
        assert_eq!(rv >> 24, 255);
        assert_eq!(gv & 0xFF, 0);
        assert_eq!(bv & 0xFF00, 0);
    }
}

