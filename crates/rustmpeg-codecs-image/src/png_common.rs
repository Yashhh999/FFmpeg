//! PNG common helpers.
//!
//! Literal port of `libavcodec/png.c` (plus the `png.h` constants it uses):
//! Adam7 pass geometry and the colour-type channel count.

/// `NB_PASSES` (`libavcodec/png.h`).
pub const NB_PASSES: usize = 7;

/// `PNG_COLOR_MASK_PALETTE`.
pub const PNG_COLOR_MASK_PALETTE: i32 = 1;
/// `PNG_COLOR_MASK_COLOR`.
pub const PNG_COLOR_MASK_COLOR: i32 = 2;
/// `PNG_COLOR_MASK_ALPHA`.
pub const PNG_COLOR_MASK_ALPHA: i32 = 4;

/// `ff_png_pass_ymask`: mask to determine which y pixels are valid in a pass.
pub const FF_PNG_PASS_YMASK: [u8; NB_PASSES] = [0x80, 0x80, 0x08, 0x88, 0x22, 0xaa, 0x55];

/// `ff_png_pass_xmin` (static in C): minimum x value.
const FF_PNG_PASS_XMIN: [u8; NB_PASSES] = [0, 4, 0, 2, 0, 1, 0];

/// `ff_png_pass_xshift` (static in C): x shift to get row width.
const FF_PNG_PASS_XSHIFT: [u8; NB_PASSES] = [3, 3, 2, 2, 1, 1, 0];

/// `ff_png_get_nb_channels`: number of channels for a PNG colour type.
#[must_use]
pub fn ff_png_get_nb_channels(color_type: i32) -> i32 {
    let mut channels = 1;
    if (color_type & (PNG_COLOR_MASK_COLOR | PNG_COLOR_MASK_PALETTE)) == PNG_COLOR_MASK_COLOR {
        channels = 3;
    }
    if color_type & PNG_COLOR_MASK_ALPHA != 0 {
        channels += 1;
    }
    channels
}

/// `ff_png_pass_row_size`: row size of an interleaved pass, in bytes.
///
/// C indexes the pass tables directly (undefined for `pass` outside
/// `0..NB_PASSES`); the safe port returns 0 for such a pass instead of
/// reading out of bounds.
#[must_use]
pub fn ff_png_pass_row_size(pass: i32, bits_per_pixel: i32, width: i32) -> i32 {
    let Ok(pass) = usize::try_from(pass) else {
        return 0;
    };
    let (Some(&xmin), Some(&shift)) = (
        FF_PNG_PASS_XMIN.get(pass),
        FF_PNG_PASS_XSHIFT.get(pass),
    ) else {
        return 0;
    };
    let xmin = i32::from(xmin);
    if width <= xmin {
        return 0;
    }
    let shift = i32::from(shift);
    let pass_width = (width - xmin + (1 << shift) - 1) >> shift;
    (pass_width * bits_per_pixel + 7) >> 3
}
