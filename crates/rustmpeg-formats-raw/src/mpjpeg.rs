//! Multipart JPEG muxer - port of `libavformat/mpjpeg.c` (`ff_mpjpeg_muxer`,
//! FFmpeg release/9.1).
//!
//! Writes a `multipart/x-mixed-replace` body with the default `ffmpeg`
//! boundary:
//!
//! ```text
//! --ffmpeg\r\n
//! Content-type: image/jpeg\r\n
//! Content-length: <size>\r\n
//! \r\n
//! <packet payload>\r\n--ffmpeg\r\n
//! ```
//!
//! The output is deterministic, so it is checked byte-for-byte against
//! `ffmpeg -f mjpeg -i in.mjpg -c copy -f mpjpeg`.

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::AVPacket;

/// Default boundary tag (`BOUNDARY_TAG` / the `boundary_tag` option default).
pub const DEFAULT_BOUNDARY_TAG: &str = "ffmpeg";

/// Multipart JPEG muxer (`ff_mpjpeg_muxer`).
#[derive(Debug)]
pub struct MpjpegMuxer {
    boundary_tag: String,
}

impl Default for MpjpegMuxer {
    fn default() -> Self {
        Self {
            boundary_tag: DEFAULT_BOUNDARY_TAG.to_string(),
        }
    }
}

impl MpjpegMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `boundary_tag` option (the C default is `BOUNDARY_TAG`).
    pub fn set_boundary_tag(&mut self, tag: &str) {
        self.boundary_tag = tag.to_string();
    }
}

/// `avio_printf` into an AVIOContext.
fn write_str(io: &mut dyn AvioWrite, s: &str) -> Result<(), i32> {
    let n = io.avio_write(s.as_bytes())?;
    if n == s.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

impl OutputFormat for MpjpegMuxer {
    fn name(&self) -> &'static str {
        "mpjpeg"
    }

    fn long_name(&self) -> &'static str {
        "MIME multipart JPEG"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        write_str(io, &format!("--{}\r\n", self.boundary_tag))?;
        ctx.format_name = "mpjpeg".to_string();
        ctx.format_long_name = "MIME multipart JPEG".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        write_str(io, "Content-type: image/jpeg\r\n")?;
        write_str(io, &format!("Content-length: {}\r\n\r\n", pkt.size()))?;
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5); // AVERROR(EIO)
        }
        write_str(io, &format!("\r\n--{}\r\n", self.boundary_tag))?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()
    }
}
