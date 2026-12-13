//! `rustmpeg-swscale` — libswscale core.
//!
//! Implemented paths (wave-2, all scalar-oracle verified in tests):
//! - Plane scaling: point (nearest), bilinear, bicubic (Catmull-Rom /
//!   B-spline selectable via param B/C like upstream `sws_init_scale`
//!   filter init), with swscale's center-aligned sampling convention
//!   (`src = (dst + 0.5) * src_size/dst_size - 0.5` with filter support
//!   clamping). Filter coefficient generation mirrors
//!   `libswscale/slice.c initFilter` for BILINEAR/BICUBIC/POINT.
//! - Format conversion for the graph-critical set: yuv420p/yuv422p/
//!   yuv444p/gray8 ↔ rgb24/bgr24/graya, yuv420p ↔ nv12, same-format copy.
//!   YUV→RGB uses BT.601 limited-range coefficients from
//!   `ff_yuv2rgb_coeffs[AVCOL_SPC_BT601]` (fixed-point MMX-style table
//!   semantics documented per-function).

#![forbid(unsafe_code)]

pub mod convert;
pub mod scale;

pub use convert::{convert_frame, sws_scale_frame, ConvertError};
pub use scale::{bilinear_scale_plane, bicubic_scale_plane, point_scale_plane, SwsContext, SWS_AREA, SWS_BICUBIC, SWS_BILINEAR, SWS_FAST_BILINEAR, SWS_LANCZOS, SWS_POINT};
