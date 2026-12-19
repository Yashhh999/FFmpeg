//! DVB subtitle encoder - port of `libavcodec/dvbsubenc.c`.
//!
//! Produces one display set per subtitle: display definition (optional),
//! page composition, CLUT definition, region composition, object data and
//! end-of-display-set segments. Bitmaps are run-length coded at 2, 4 or 8 bits
//! per pixel depending on the palette size.
//!
//! The C encoder writes through a `uint8_t *q` while tracking a `buf_size`
//! budget; this port keeps the same budget arithmetic and writes through a
//! bounds-checked cursor, so a short output buffer returns
//! `AVERROR_BUFFER_TOO_SMALL` instead of writing out of bounds.

/// Every display set uses this single page (composition == ancillary == 1).
pub const DVB_SUB_PAGE_ID: u16 = 1;

/// `AVERROR(EINVAL)` on the reference platform.
pub const AVERROR_EINVAL: i32 = -22;
/// `AVERROR_BUFFER_TOO_SMALL` = `FFERRTAG('B','U','F','S')` = -0x53465542.
pub const AVERROR_BUFFER_TOO_SMALL: i32 = -1_397_118_274;

/// `AVSubtitleRect` fields read by the encoder.
#[derive(Debug, Clone, Default)]
pub struct DvbSubtitleRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    /// `nb_colors` (0..=256).
    pub nb_colors: i32,
    /// `data[0]`: `w * h` palette indices.
    pub bitmap: Vec<u8>,
    /// `data[1]`: `nb_colors` 0xAARRGGBB entries.
    pub palette: Vec<u32>,
}

/// `AVSubtitle` reduced to the rectangles.
#[derive(Debug, Clone, Default)]
pub struct DvbSubtitle {
    pub rects: Vec<DvbSubtitleRect>,
}

/// `DVBSubtitleContext`.
#[derive(Debug, Clone)]
pub struct DvbSubtitleContext {
    pub object_version: i32,
    pub min_bpp: i32,
}

impl Default for DvbSubtitleContext {
    fn default() -> Self {
        // AVOption default of `min_bpp` is 4.
        Self {
            object_version: 0,
            min_bpp: 4,
        }
    }
}

// colorspace.h constants: SCALEBITS 10, ONE_HALF 512, FIX(x) as a compile-time
// double. Values below are FIX() applied to the coefficients in
// RGB_TO_{Y,U,V}_CCIR.
const SCALEBITS: u32 = 10;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);
const FIX_Y_R: i32 = 263; // FIX(0.29900*219.0/255.0)
const FIX_Y_G: i32 = 516; // FIX(0.58700*219.0/255.0)
const FIX_Y_B: i32 = 100; // FIX(0.11400*219.0/255.0)
const FIX_U_R: i32 = 152; // FIX(0.16874*224.0/255.0)
const FIX_U_G: i32 = 298; // FIX(0.33126*224.0/255.0)
const FIX_U_B: i32 = 450; // FIX(0.50000*224.0/255.0)
const FIX_V_R: i32 = 450; // FIX(0.50000*224.0/255.0)
const FIX_V_G: i32 = 377; // FIX(0.41869*224.0/255.0)
const FIX_V_B: i32 = 73; // FIX(0.08131*224.0/255.0)

/// `RGB_TO_Y_CCIR(r, g, b)`.
fn rgb_to_y_ccir(r: i32, g: i32, b: i32) -> i32 {
    (FIX_Y_R * r + FIX_Y_G * g + FIX_Y_B * b + (ONE_HALF + (16 << SCALEBITS))) >> SCALEBITS
}

/// `RGB_TO_U_CCIR(r, g, b, shift)`.
fn rgb_to_u_ccir(r: i32, g: i32, b: i32, shift: u32) -> i32 {
    ((-FIX_U_R * r - FIX_U_G * g + FIX_U_B * b + (ONE_HALF << shift) - 1) >> (SCALEBITS + shift))
        + 128
}

/// `RGB_TO_V_CCIR(r, g, b, shift)`.
fn rgb_to_v_ccir(r: i32, g: i32, b: i32, shift: u32) -> i32 {
    ((FIX_V_R * r - FIX_V_G * g - FIX_V_B * b + (ONE_HALF << shift) - 1) >> (SCALEBITS + shift))
        + 128
}

/// Bounds-checked byte cursor replacing the C `uint8_t *q`.
struct Writer<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl Writer<'_> {
    #[inline]
    fn put(&mut self, b: u8) {
        if let Some(s) = self.buf.get_mut(self.pos) {
            *s = b;
        }
        self.pos += 1;
    }

    #[inline]
    fn put_be16(&mut self, v: u16) {
        self.put((v >> 8) as u8);
        self.put(v as u8);
    }

    /// Reserve `n` bytes without writing (the C `q += n`).
    #[inline]
    fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    /// `bytestream_put_be16(&pseg_len, value)` after the fact.
    #[inline]
    fn patch_be16(&mut self, at: usize, v: u16) {
        if let Some(s) = self.buf.get_mut(at) {
            *s = (v >> 8) as u8;
        }
        if let Some(s) = self.buf.get_mut(at + 1) {
            *s = v as u8;
        }
    }
}

#[inline]
fn bitmap_at(bitmap: &[u8], i: usize) -> u8 {
    bitmap.get(i).copied().unwrap_or(0)
}

/// `dvb_encode_rle2`.
fn dvb_encode_rle2(
    w: &mut Writer<'_>,
    mut buf_size: i32,
    bitmap: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
) -> i32 {
    let start = w.pos;
    for y in 0..height {
        // Worst case line is 3 bits per value + 4 bytes overhead.
        if i64::from(buf_size) * 8 < i64::from(width) * 3 + 32 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        let line_begin = w.pos;
        w.put(0x10);
        let mut bitbuf: u32 = 0;
        let mut bitcnt: i32 = 6;

        macro_rules! putbits2 {
            ($val:expr) => {{
                bitbuf |= (($val) as u32) << bitcnt;
                bitcnt -= 2;
                if bitcnt < 0 {
                    bitcnt = 6;
                    w.put(bitbuf as u8);
                    bitbuf = 0;
                }
            }};
        }

        let mut x = 0i32;
        while x < width {
            let mut x1 = x;
            let color = bitmap_at(bitmap, y as usize * linesize + x1 as usize);
            x1 += 1;
            while x1 < width
                && bitmap_at(bitmap, y as usize * linesize + x1 as usize) == color
            {
                x1 += 1;
            }
            let mut len = x1 - x;
            if color == 0 && len == 2 {
                putbits2!(0);
                putbits2!(0);
                putbits2!(1);
            } else if (3..=10).contains(&len) {
                let v = len - 3;
                putbits2!(0);
                putbits2!((v >> 2) | 2);
                putbits2!(v & 3);
                putbits2!(color);
            } else if (12..=27).contains(&len) {
                let v = len - 12;
                putbits2!(0);
                putbits2!(0);
                putbits2!(2);
                putbits2!(v >> 2);
                putbits2!(v & 3);
                putbits2!(color);
            } else if len >= 29 {
                // length = 29 ... 284
                if len > 284 {
                    len = 284;
                }
                let v = len - 29;
                putbits2!(0);
                putbits2!(0);
                putbits2!(3);
                putbits2!(v >> 6);
                putbits2!((v >> 4) & 3);
                putbits2!((v >> 2) & 3);
                putbits2!(v & 3);
                putbits2!(color);
            } else {
                putbits2!(color);
                if color == 0 {
                    putbits2!(1);
                }
                len = 1;
            }
            x += len;
        }
        // End of line.
        putbits2!(0);
        putbits2!(0);
        putbits2!(0);
        if bitcnt != 6 {
            w.put(bitbuf as u8);
        }
        w.put(0xf0);
        buf_size -= (w.pos - line_begin) as i32;
    }
    (w.pos - start) as i32
}

/// `dvb_encode_rle4`.
fn dvb_encode_rle4(
    w: &mut Writer<'_>,
    mut buf_size: i32,
    bitmap: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
) -> i32 {
    let start = w.pos;
    for y in 0..height {
        // Worst case line is 6 bits per value, + 4 bytes overhead.
        if i64::from(buf_size) * 8 < i64::from(width) * 6 + 32 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        let line_begin = w.pos;
        w.put(0x11);
        let mut bitbuf: u32 = 0;
        let mut bitcnt: i32 = 4;

        macro_rules! putbits4 {
            ($val:expr) => {{
                bitbuf |= (($val) as u32) << bitcnt;
                bitcnt -= 4;
                if bitcnt < 0 {
                    bitcnt = 4;
                    w.put(bitbuf as u8);
                    bitbuf = 0;
                }
            }};
        }

        let mut x = 0i32;
        while x < width {
            let mut x1 = x;
            let color = bitmap_at(bitmap, y as usize * linesize + x1 as usize);
            x1 += 1;
            while x1 < width
                && bitmap_at(bitmap, y as usize * linesize + x1 as usize) == color
            {
                x1 += 1;
            }
            let mut len = x1 - x;
            if color == 0 && len == 2 {
                putbits4!(0);
                putbits4!(0xd);
            } else if color == 0 && (3..=9).contains(&len) {
                putbits4!(0);
                putbits4!(len - 2);
            } else if (4..=7).contains(&len) {
                putbits4!(0);
                putbits4!(8 + len - 4);
                putbits4!(color);
            } else if (9..=24).contains(&len) {
                putbits4!(0);
                putbits4!(0xe);
                putbits4!(len - 9);
                putbits4!(color);
            } else if len >= 25 {
                if len > 280 {
                    len = 280;
                }
                let v = len - 25;
                putbits4!(0);
                putbits4!(0xf);
                putbits4!(v >> 4);
                putbits4!(v & 0xf);
                putbits4!(color);
            } else {
                putbits4!(color);
                if color == 0 {
                    putbits4!(0xc);
                }
                len = 1;
            }
            x += len;
        }
        // End of line.
        putbits4!(0);
        putbits4!(0);
        if bitcnt != 4 {
            w.put(bitbuf as u8);
        }
        w.put(0xf0);
        buf_size -= (w.pos - line_begin) as i32;
    }
    (w.pos - start) as i32
}

/// `dvb_encode_rle8`.
fn dvb_encode_rle8(
    w: &mut Writer<'_>,
    mut buf_size: i32,
    bitmap: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
) -> i32 {
    let start = w.pos;
    for y in 0..height {
        // Worst case line is 12 bits per value, + 4 bytes overhead.
        if i64::from(buf_size) * 8 < i64::from(width) * 12 + 32 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        let line_begin = w.pos;
        w.put(0x12);

        let mut x = 0i32;
        while x < width {
            let mut x1 = x;
            let color = bitmap_at(bitmap, y as usize * linesize + x1 as usize);
            x1 += 1;
            while x1 < width
                && bitmap_at(bitmap, y as usize * linesize + x1 as usize) == color
            {
                x1 += 1;
            }
            let mut len = x1 - x;
            if len == 1 && color != 0 {
                // 00000001 to 11111111: 1 pixel in colour x
                w.put(color);
            } else if color == 0x00 {
                // 00000000 0LLLLLLL: L pixels (1-127) in colour 0 (L > 0)
                len = len.min(127);
                w.put(0x00);
                w.put(len as u8);
            } else if len > 2 {
                // 00000000 1LLLLLLL CCCCCCCC: L pixels (3-127) in colour C
                len = len.min(127);
                w.put(0x00);
                w.put((0x80 + len) as u8);
                w.put(color);
            } else if len == 2 {
                w.put(color);
                w.put(color);
            } else {
                w.put(color);
                len = 1;
            }
            x += len;
        }
        // End of line: 00000000 00000000 end of 8-bit/pixel_code_string
        w.put(0x00);
        w.put(0x00);
        w.put(0xf0);
        buf_size -= (w.pos - line_begin) as i32;
    }
    (w.pos - start) as i32
}

impl DvbSubtitleContext {
    /// `dvbsub_encode(avctx, outbuf, buf_size, h)`: returns the number of
    /// bytes written or a negative `AVERROR`.
    pub fn encode(
        &mut self,
        h: &DvbSubtitle,
        out: &mut [u8],
        buf_size: usize,
        width: i32,
        height: i32,
    ) -> i32 {
        let mut w = Writer { buf: out, pos: 0 };
        let mut buf_size = buf_size as i32;
        let page_id = DVB_SUB_PAGE_ID;

        let min_colors = match self.min_bpp {
            2 | 4 | 8 => 1i32 << self.min_bpp,
            _ => return AVERROR_EINVAL,
        };

        // The C code rejects a NULL rect array and asserts on bad geometry;
        // the port reports the same error without ever aborting.
        if h.rects.len() >= 256 {
            return AVERROR_EINVAL;
        }
        for r in &h.rects {
            if r.w < 0 || r.h < 0 || !(0..=256).contains(&r.nb_colors) {
                return AVERROR_EINVAL;
            }
            if r.w > 0xFFFF || r.h > 0xFFFF {
                return AVERROR_EINVAL;
            }
        }
        let num_rects = h.rects.len();

        if width > 0 && height > 0 {
            if buf_size < 11 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
            // Display definition segment.
            w.put(0x0f); // sync_byte
            w.put(0x14); // segment_type
            w.put_be16(page_id);
            let pseg_len = w.pos;
            w.skip(2); // segment length
            w.put(0x00); // dds version number & display window flag
            w.put_be16((width - 1) as u16); // display width
            w.put_be16((height - 1) as u16); // display height
            let len = w.pos - pseg_len - 2;
            w.patch_be16(pseg_len, len as u16);
            buf_size -= 11;
        }

        // Page composition segment.
        if buf_size < 8 + num_rects as i32 * 6 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        w.put(0x0f); // sync_byte
        w.put(0x10); // segment_type
        w.put_be16(page_id);
        let pseg_len = w.pos;
        w.skip(2); // segment length
        w.put(30); // page_timeout (seconds)
        let page_state = 2; // mode change
        // page_version = 0 + page_state
        w.put(((self.object_version << 4) | (page_state << 2) | 3) as u8);
        for (region_id, r) in h.rects.iter().enumerate() {
            w.put(region_id as u8);
            w.put(0xff); // reserved
            w.put_be16(r.x as u16); // left pos
            w.put_be16(r.y as u16); // top pos
        }
        let len = w.pos - pseg_len - 2;
        w.patch_be16(pseg_len, len as u16);
        buf_size -= 8 + num_rects as i32 * 6;

        if num_rects > 0 {
            for clut_id in 0..num_rects {
                // CLUT segment.
                let nb_colors = min_colors.max(h.rects[clut_id].nb_colors);

                let bpp_index = if nb_colors <= 4 {
                    // 2 bpp, some decoders do not support it correctly
                    0
                } else if nb_colors <= 16 {
                    // 4 bpp, standard encoding
                    1
                } else if nb_colors <= 256 {
                    // 8 bpp, standard encoding
                    2
                } else {
                    return AVERROR_EINVAL;
                };

                if buf_size < 8 + h.rects[clut_id].nb_colors * 6 {
                    return AVERROR_BUFFER_TOO_SMALL;
                }

                w.put(0x0f); // sync byte
                w.put(0x12); // CLUT definition segment
                w.put_be16(page_id);
                let pseg_len = w.pos;
                w.skip(2); // segment length
                w.put(clut_id as u8);
                w.put((0 << 4) | 0xf); // version = 0

                for i in 0..h.rects[clut_id].nb_colors {
                    w.put(i as u8); // clut_entry_id
                    w.put(((1 << (7 - bpp_index)) | (0xf << 1) | 1) as u8); // 2 bits/pixel full range
                    let x = h.rects[clut_id]
                        .palette
                        .get(i as usize)
                        .copied()
                        .unwrap_or(0);
                    let a = (x >> 24) & 0xff;
                    let r = ((x >> 16) & 0xff) as i32;
                    let g = ((x >> 8) & 0xff) as i32;
                    let b = (x & 0xff) as i32;

                    w.put(rgb_to_y_ccir(r, g, b) as u8);
                    w.put(rgb_to_v_ccir(r, g, b, 0) as u8);
                    w.put(rgb_to_u_ccir(r, g, b, 0) as u8);
                    w.put((255 - a) as u8);
                }

                let len = w.pos - pseg_len - 2;
                w.patch_be16(pseg_len, len as u16);
                buf_size -= 8 + h.rects[clut_id].nb_colors * 6;
            }

            if buf_size < num_rects as i32 * 22 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
            for (region_id, r) in h.rects.iter().enumerate() {
                // Region composition segment.
                let nb_colors = min_colors.max(r.nb_colors);

                let bpp_index = if nb_colors <= 4 {
                    0
                } else if nb_colors <= 16 {
                    1
                } else if nb_colors <= 256 {
                    2
                } else {
                    return AVERROR_EINVAL;
                };

                w.put(0x0f); // sync_byte
                w.put(0x11); // segment_type
                w.put_be16(page_id);
                let pseg_len = w.pos;
                w.skip(2); // segment length
                w.put(region_id as u8);
                w.put(((self.object_version << 4) | 0x07) as u8); // version, no fill
                w.put_be16(r.w as u16); // region width
                w.put_be16(r.h as u16); // region height
                w.put((((1 + bpp_index) << 5) | ((1 + bpp_index) << 2) | 0x03) as u8);
                w.put(region_id as u8); // clut_id == region_id
                w.put(0); // 8 bit fill colors
                w.put(0x03); // 4 bit and 2 bit fill colors

                w.put_be16(region_id as u16); // object_id == region_id
                w.put((0 << 6) | (0 << 4));
                w.put(0);
                w.put(0xf0);
                w.put(0);

                let len = w.pos - pseg_len - 2;
                w.patch_be16(pseg_len, len as u16);
            }
            buf_size -= num_rects as i32 * 22;

            for (object_id, r) in h.rects.iter().enumerate() {
                let nb_colors = min_colors.max(r.nb_colors);

                if buf_size < 13 {
                    return AVERROR_BUFFER_TOO_SMALL;
                }

                // bpp_index maths
                let rle: fn(&mut Writer<'_>, i32, &[u8], usize, i32, i32) -> i32 =
                    if nb_colors <= 4 {
                        dvb_encode_rle2
                    } else if nb_colors <= 16 {
                        dvb_encode_rle4
                    } else if nb_colors <= 256 {
                        dvb_encode_rle8
                    } else {
                        return AVERROR_EINVAL;
                    };

                // Object Data segment.
                w.put(0x0f); // sync byte
                w.put(0x13);
                w.put_be16(page_id);
                let pseg_len = w.pos;
                w.skip(2); // segment length

                w.put_be16(object_id as u16);
                w.put(((self.object_version << 4) | 1) as u8); // version = 0,
                                                              // object_coding_method,
                                                              // non_modifying_color_flag
                let ptop_field_len = w.pos;
                w.skip(2);
                let pbottom_field_len = w.pos;
                w.skip(2);
                buf_size -= 13;

                let top_ptr = w.pos;
                let linesize = (r.w * 2) as usize;
                let mut ret = rle(&mut w, buf_size, &r.bitmap, linesize, r.w, r.h >> 1);
                if ret < 0 {
                    return ret;
                }
                buf_size -= ret;
                let bottom_ptr = w.pos;
                let bottom = r.bitmap.get(r.w as usize..).unwrap_or(&[]);
                ret = rle(&mut w, buf_size, bottom, linesize, r.w, r.h >> 1);
                if ret < 0 {
                    return ret;
                }
                buf_size -= ret;

                let top_len = (bottom_ptr - top_ptr) as u16;
                w.patch_be16(ptop_field_len, top_len);
                let bottom_len = (w.pos - bottom_ptr) as u16;
                w.patch_be16(pbottom_field_len, bottom_len);

                let len = w.pos - pseg_len - 2;
                w.patch_be16(pseg_len, len as u16);
            }
        }

        // End of display set segment.
        if buf_size < 6 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        w.put(0x0f); // sync_byte
        w.put(0x80); // segment_type
        w.put_be16(page_id);
        let pseg_len = w.pos;
        w.skip(2); // segment length
        let len = w.pos - pseg_len - 2;
        w.patch_be16(pseg_len, len as u16);
        buf_size -= 6;

        self.object_version = (self.object_version + 1) & 0xf;
        let _ = buf_size;
        w.pos as i32
    }
}
