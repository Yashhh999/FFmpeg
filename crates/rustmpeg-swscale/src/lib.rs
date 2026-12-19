//! `rustmpeg-swscale` - libswscale core: scaling and pixel-format conversion.
//!
//! Implemented paths (all scalar and oracle verified in
//! `tests/oracle_swscale.rs`):
//! - Direct unscaled YUV -> packed RGB converters (`yuv2rgb.c`
//!   `YUV420FUNC`/`YUV422FUNC` + `ff_yuv2rgb_c_init_tables`) for
//!   yuv420p/yuv422p/yuva420p -> rgb24/bgr24/rgba/bgra (alpha written for
//!   the `yuva2*` variants).
//! - Unscaled same-format / planar / gray / bit-depth copy converters
//!   (`swscale_unscaled.c` `planarCopyWrapper`, `packedCopyWrapper`),
//!   including the ordered-dither depth conversion tables.
//! - Semi-planar, packed YUV and 16-bit planar unscaled converters
//!   (`swscale_unscaled.c`): `planarToNv12Wrapper`, `nv12ToPlanarWrapper`,
//!   `planarToNv24Wrapper`, `nv24ToPlanarWrapper`, `nv24ToYuv420Wrapper`,
//!   `planarToYuy2/UyvyWrapper`, `yuv422pToYuy2/UyvyWrapper`,
//!   `yuyv/uyvyToYuv420/422Wrapper`, `yvu9ToYv12Wrapper`,
//!   `planarToP01xWrapper`/`planar8ToP01xleWrapper`, `bswap_16bpc`/
//!   `bswap_32bpc` and the palette wrappers (`palToRgbWrapper`,
//!   `palToGbrpWrapper`).
//! - Planar RGB wrappers (`swscale_unscaled.c`): `planarRgbToRgbWrapper`,
//!   `planarRgbaToRgbWrapper`, `planarRgbToplanarRgbWrapper`,
//!   `Rgb16ToPlanarRgb16Wrapper`, `planarRgb16ToRgb16Wrapper`,
//!   `rgbToPlanarRgbWrapper`, `rgbToPlanarRgbaWrapper` and the
//!   `rgbToRgbWrapper` byte-RGB conversion kernels (a subset of
//!   `rgb2rgb_template.c`/`rgb2rgb.c`).
//! - Bayer -> RGB24/RGB48/YUV420P (`bayer_to_rgb24_wrapper`,
//!   `bayer_to_rgb48_wrapper`, `bayer_to_yv12_wrapper` +
//!   `bayer_template.c`).
//! - `bgr24ToYv12Wrapper` (`rgb2rgb.c` `ff_rgb24toyv12_c`) including the
//!   `input_rgb2yuv_table` construction from `utils.c`.
//! - The general scaler graph (`slice.c` `initFilter`, `hscale.c` and
//!   `vscale.c` scalar kernels, `output.c`/`input.c` conversion plumbing) for
//!   8-bit planar YUV <-> packed RGB, packed YUV inputs and outputs
//!   (yuyv422/yvyu422/uyvy422/vyu444/ya8), semi-planar inputs and outputs
//!   (nv12/nv21/nv24/nv42/p010le/p016le), 8/15/16/12/30-bit packed RGB
//!   inputs and outputs (including the ordered-dither writers), 16-bit
//!   packed RGB inputs (rgb48/bgr48/rgba64/bgra64), gray, alpha sources
//!   (yuva420p -> rgba/bgra), and 9-16 bit little/big-endian planar sources,
//!   with bilinear/bicubic/point filters, including full-chroma-interpolation
//!   outputs and range conversion.
//!
//! Not ported: the direct YUV -> packed RGB converters for 8/4-bit and
//! 48-bit RGB destinations, planar RGB (GBRP/GBRAP) as a general-graph
//! *output*, packed-RGB alpha input to an alpha destination, 16-bit packed
//! RGB big-endian sources in the general graph, and the YA8 palette cases
//! (unreachable upstream: `usePal` does not list YA8 - YA8 is handled by the
//! general graph instead).
//!
//! See `tests/convert/README.md` for the oracle fixture matrix.

#![forbid(unsafe_code)]

pub mod convert;
pub mod filter;
pub mod fmt;
pub mod general;
pub mod hscale;
pub mod rgbconv;
pub mod bayer;
pub mod scale;
pub mod sws;
pub mod unscaled;
pub mod yuv2rgb;

pub use convert::{convert_frame, sws_scale_frame, ConvertError};
pub use scale::{
    SwsContext, SWS_ACCURATE_RND, SWS_AREA, SWS_BICUBIC, SWS_BICUBLIN, SWS_BILINEAR,
    SWS_FAST_BILINEAR, SWS_FULL_CHR_H_INT, SWS_LANCZOS, SWS_POINT,
};
