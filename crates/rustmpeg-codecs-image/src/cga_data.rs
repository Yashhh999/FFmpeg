//! CGA/EGA/VGA ROM data and PC font drawing — port of
//! `libavcodec/cga_data.c`.
//!
//! The palettes are the exact `uint32_t` ARGB values from the C file (the
//! alpha byte is 0xFF, the layout is 0xAARRGGBB). `ff_draw_pc_font` expands an
//! 8-pixel-wide bitmap font glyph into an 8-bit pixel buffer, one palette
//! index per pixel, advancing by `linesize` between rows.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

/// `ff_cga_palette[16]` (`cga_data.c`).
pub const FF_CGA_PALETTE: [u32; 16] = [
    0xFF00_0000,
    0xFF00_00AA,
    0xFF00_AA00,
    0xFF00_AAAA,
    0xFFAA_0000,
    0xFFAA_00AA,
    0xFFAA_5500,
    0xFFAA_AAAA,
    0xFF55_5555,
    0xFF55_55FF,
    0xFF55_FF55,
    0xFF55_FFFF,
    0xFFFF_5555,
    0xFFFF_55FF,
    0xFFFF_FF55,
    0xFFFF_FFFF,
];

/// `ff_ega_palette[64]` (`cga_data.c`).
pub const FF_EGA_PALETTE: [u32; 64] = [
    0xFF00_0000,
    0xFF00_00AA,
    0xFF00_AA00,
    0xFF00_AAAA,
    0xFFAA_0000,
    0xFFAA_00AA,
    0xFFAA_AA00,
    0xFFAA_AAAA,
    0xFF00_0055,
    0xFF00_00FF,
    0xFF00_AA55,
    0xFF00_AAFF,
    0xFFAA_0055,
    0xFFAA_00FF,
    0xFFAA_AA55,
    0xFFAA_AAFF,
    0xFF00_5500,
    0xFF00_55AA,
    0xFF00_FF00,
    0xFF00_FFAA,
    0xFFAA_5500,
    0xFFAA_55AA,
    0xFFAA_FF00,
    0xFFAA_FFAA,
    0xFF00_5555,
    0xFF00_55FF,
    0xFF00_FF55,
    0xFF00_FFFF,
    0xFFAA_5555,
    0xFFAA_55FF,
    0xFFAA_FF55,
    0xFFAA_FFFF,
    0xFF55_0000,
    0xFF55_00AA,
    0xFF55_AA00,
    0xFF55_AAAA,
    0xFFFF_0000,
    0xFFFF_00AA,
    0xFFFF_AA00,
    0xFFFF_AAAA,
    0xFF55_0055,
    0xFF55_00FF,
    0xFF55_AA55,
    0xFF55_AAFF,
    0xFFFF_0055,
    0xFFFF_00FF,
    0xFFFF_AA55,
    0xFFFF_AAFF,
    0xFF55_5500,
    0xFF55_55AA,
    0xFF55_FF00,
    0xFF55_FFAA,
    0xFFFF_5500,
    0xFFFF_55AA,
    0xFFFF_FF00,
    0xFFFF_FFAA,
    0xFF55_5555,
    0xFF55_55FF,
    0xFF55_FF55,
    0xFF55_FFFF,
    0xFFFF_5555,
    0xFFFF_55FF,
    0xFFFF_FF55,
    0xFFFF_FFFF,
];

/// `ff_draw_pc_font` (`cga_data.c`): draw glyph `ch` of an 8-pixel-wide
/// `font` into `dst` at `dst_off`, `linesize` bytes per row.
///
/// The C function indexes `font[ch * font_height + char_y]` without bounds
/// checks; this port stops writing when either the font or the destination
/// would be read/written out of bounds (truncated input never panics).
/// Returns the number of bytes written.
pub fn ff_draw_pc_font(
    dst: &mut [u8],
    dst_off: usize,
    linesize: i32,
    font: &[u8],
    font_height: i32,
    ch: i32,
    fg: i32,
    bg: i32,
) -> usize {
    if font_height <= 0 {
        return 0;
    }
    let fg = fg as u8;
    let bg = bg as u8;
    let mut written = 0usize;
    let mut pos = dst_off as i64;

    for char_y in 0..font_height as i64 {
        let glyph_idx = (ch as i64) * (font_height as i64) + char_y;
        let Some(&glyph) = usize::try_from(glyph_idx)
            .ok()
            .and_then(|i| font.get(i))
        else {
            break;
        };
        for mask in [0x80u8, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01] {
            let px = if glyph & mask != 0 { fg } else { bg };
            match usize::try_from(pos).ok().and_then(|p| dst.get_mut(p)) {
                Some(slot) => {
                    *slot = px;
                    written += 1;
                }
                // Past the end of the destination: the C code would write
                // out of bounds; stop instead.
                None => return written,
            }
            pos += 1;
        }
        pos += (linesize as i64) - 8;
    }
    written
}
