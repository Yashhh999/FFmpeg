//! `libswscale/yuv2rgb.c` (+ the `YUV420FUNC`/`YUV422FUNC` converters it
//! registers): YUV -> packed RGB lookup tables and the byte-exact direct
//! converters used when no scaling is required.
//!
//! The table construction is a literal port of `ff_yuv2rgb_c_init_tables`
//! for the packed depths this crate targets (24 and 32 bits). Pointer-based
//! C tables are modelled as element offsets into a flat `y_table`, keeping
//! the exact integer arithmetic of the original.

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
/// packed formats this crate supports (24/32-bit) - the full upstream list
/// additionally names 16/15/12/8/4-bit formats that are not ported here.
fn is_rgb(dst_format: i32) -> bool {
    dst_format == fmt::AV_PIX_FMT_RGB32
        || dst_format == fmt::AV_PIX_FMT_RGB32_1
        || dst_format == AV_PIX_FMT_BGR24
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

/// One source plane with an arbitrary stride.
#[derive(Clone, Copy)]
pub struct PlaneRow<'a> {
    pub data: &'a [u8],
    pub stride: i64,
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

