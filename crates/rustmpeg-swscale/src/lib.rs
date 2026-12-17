//! `rustmpeg-swscale` - libswscale core: scaling and pixel-format conversion.
//!
//! Implemented paths (all scalar and oracle verified in
//! `tests/oracle_swscale.rs`):
//! - Direct unscaled YUV -> packed RGB converters (`yuv2rgb.c`
//!   `YUV420FUNC`/`YUV422FUNC` + `ff_yuv2rgb_c_init_tables`) for
//!   yuv420p/yuv422p -> rgb24/bgr24/rgba/bgra.
//! - Unscaled same-format / planar / gray copy converters
//!   (`swscale_unscaled.c` `planarCopyWrapper`, `packedCopyWrapper`).
//! - `bgr24ToYv12Wrapper` (`rgb2rgb.c` `ff_rgb24toyv12_c`) including the
//!   `input_rgb2yuv_table` construction from `utils.c`.
//! - The general scaler graph (`slice.c` `initFilter`, `hscale.c` and
//!   `vscale.c` scalar kernels, `output.c`/`input.c` conversion plumbing) for
//!   8-bit planar YUV <-> packed RGB, gray, and 16-bit gray sources with
//!   bilinear/bicubic/point filters, including full-chroma-interpolation
//!   outputs and range conversion.
//!
//! See `tests/convert/README.md` for the oracle fixture matrix.

#![forbid(unsafe_code)]

pub mod convert;
pub mod filter;
pub mod fmt;
pub mod general;
pub mod hscale;
pub mod scale;
pub mod sws;
pub mod unscaled;
pub mod yuv2rgb;

pub use convert::{convert_frame, sws_scale_frame, ConvertError};
pub use scale::{
    SwsContext, SWS_ACCURATE_RND, SWS_AREA, SWS_BICUBIC, SWS_BICUBLIN, SWS_BILINEAR,
    SWS_FAST_BILINEAR, SWS_FULL_CHR_H_INT, SWS_LANCZOS, SWS_POINT,
};
