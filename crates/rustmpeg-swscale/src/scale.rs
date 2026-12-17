//! `libswscale/swscale.h` public surface: `SWS_*` flag constants and the
//! `SwsContext` value object (the user-facing option set of `SwsContext` in
//! 9.1, kept as plain data for the rustmpeg filter graph).

pub const SWS_FAST_BILINEAR: i32 = 1 << 0;
pub const SWS_BILINEAR: i32 = 1 << 1;
pub const SWS_BICUBIC: i32 = 1 << 2;
pub const SWS_X: i32 = 1 << 3;
pub const SWS_POINT: i32 = 1 << 4;
pub const SWS_AREA: i32 = 1 << 5;
pub const SWS_BICUBLIN: i32 = 1 << 6;
pub const SWS_GAUSS: i32 = 1 << 7;
pub const SWS_SINC: i32 = 1 << 8;
pub const SWS_LANCZOS: i32 = 1 << 9;
pub const SWS_SPLINE: i32 = 1 << 10;
pub const SWS_STRICT: i32 = 1 << 11;
pub const SWS_PRINT_INFO: i32 = 1 << 12;
pub const SWS_FULL_CHR_H_INT: i32 = 1 << 13;
pub const SWS_FULL_CHR_H_INP: i32 = 1 << 14;
pub const SWS_DIRECT_BGR: i32 = 1 << 15;
pub const SWS_ACCURATE_RND: i32 = 1 << 18;
pub const SWS_BITEXACT: i32 = 1 << 19;
pub const SWS_UNSTABLE: i32 = 1 << 20;
pub const SWS_ERROR_DIFFUSION: i32 = 1 << 23;

/// Mask of mutually exclusive scaler algorithm bits.
pub const SWS_SCALER_MASK: i32 = SWS_POINT
    | SWS_AREA
    | SWS_BILINEAR
    | SWS_FAST_BILINEAR
    | SWS_BICUBIC
    | SWS_X
    | SWS_GAUSS
    | SWS_LANCZOS
    | SWS_SINC
    | SWS_SPLINE
    | SWS_BICUBLIN;

/// `SwsScaler` values (swscale.h `SWS_SCALE_*`); AUTO defers to `flags`.
pub const SWS_SCALE_AUTO: i32 = 0;
pub const SWS_SCALE_BILINEAR: i32 = 1;
pub const SWS_SCALE_BICUBIC: i32 = 2;
pub const SWS_SCALE_POINT: i32 = 3;
pub const SWS_SCALE_AREA: i32 = 4;
pub const SWS_SCALE_GAUSSIAN: i32 = 5;
pub const SWS_SCALE_SINC: i32 = 6;
pub const SWS_SCALE_LANCZOS: i32 = 7;
pub const SWS_SCALE_SPLINE: i32 = 8;

/// `SWS_MAX_REDUCE_CUTOFF` (swscale.h): filters whose tail is below this
/// fraction of the total weight are trimmed.
pub const SWS_MAX_REDUCE_CUTOFF: f64 = 0.002;

/// `SWS_PARAM_DEFAULT`: sentinel for "use the algorithm default".
pub const SWS_PARAM_DEFAULT: i32 = 123456;

/// `SWS_CS_*` colour space indexes.
pub const SWS_CS_ITU709: i32 = 1;
pub const SWS_CS_FCC: i32 = 4;
pub const SWS_CS_ITU601: i32 = 5;
pub const SWS_CS_ITU624: i32 = 5;
pub const SWS_CS_SMPTE170M: i32 = 5;
pub const SWS_CS_SMPTE240M: i32 = 7;
pub const SWS_CS_DEFAULT: i32 = 5;
pub const SWS_CS_BT2020: i32 = 9;

/// `SwsContext` (value object; per-conversion creation like
/// `sws_getContext`). `param` carries the scaler parameters
/// (`scaler_params` upstream; bicubic B/C).
#[derive(Debug, Clone)]
pub struct SwsContext {
    pub src_w: i32,
    pub src_h: i32,
    pub src_fmt: i32,
    pub dst_w: i32,
    pub dst_h: i32,
    pub dst_fmt: i32,
    pub flags: i32,
    pub param: [f64; 2], // bicubic b/c
}

impl SwsContext {
    #[must_use]
    pub fn new(
        src_w: i32,
        src_h: i32,
        src_fmt: i32,
        dst_w: i32,
        dst_h: i32,
        dst_fmt: i32,
        flags: i32,
    ) -> Self {
        Self {
            src_w,
            src_h,
            src_fmt,
            dst_w,
            dst_h,
            dst_fmt,
            flags,
            param: [0.0, 0.6],
        }
    }
}
