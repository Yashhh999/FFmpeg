//! Public conversion API: `convert_frame` (same-size format conversion) and
//! `sws_scale_frame` (scale + convert), mirroring `libswscale/swscale.c`'s
//! `sws_scale_frame` entry point.

use crate::scale::SwsContext;
use crate::sws::Sws;
use rustmpeg_util::AVFrame;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvertError(pub i32);

impl ConvertError {
    #[must_use]
    pub fn code(&self) -> i32 {
        self.0
    }
}

impl From<crate::sws::SwsError> for ConvertError {
    fn from(e: crate::sws::SwsError) -> Self {
        ConvertError(e.0)
    }
}

/// Convert a frame to `dst_fmt` at the same dimensions.
pub fn convert_frame(src: &AVFrame, dst_fmt: i32) -> Result<AVFrame, ConvertError> {
    let ctx = SwsContext::new(
        src.width,
        src.height,
        src.format,
        src.width,
        src.height,
        dst_fmt,
        crate::scale::SWS_BICUBIC,
    );
    sws_scale_frame(src, &ctx)
}

/// Scale (and convert) a frame according to `ctx`.
pub fn sws_scale_frame(src: &AVFrame, ctx: &SwsContext) -> Result<AVFrame, ConvertError> {
    let sws = Sws::init(
        ctx.src_w,
        ctx.src_h,
        ctx.src_fmt,
        ctx.dst_w,
        ctx.dst_h,
        ctx.dst_fmt,
        ctx.flags,
        ctx.param,
    )?;
    Ok(sws.convert(src)?)
}
