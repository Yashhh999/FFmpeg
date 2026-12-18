//! Adobe Filmstrip demuxer and muxer - port of
//! `libavformat/filmstripdec.c` (`ff_filmstrip_demuxer`) and
//! `libavformat/filmstripenc.c` (`ff_filmstrip_muxer`), FFmpeg release/9.1.
//!
//! `.flm` files are raw RGBA frames followed by a 36-byte footer:
//!
//! ```text
//! [0..end-36) frames: width * (height + leading) * 4 bytes each
//! footer (big endian):
//!   u32 "Rand"
//!   u32 frame count
//!   u16 packing method (0 only)
//!   u16 reserved
//!   u16 width
//!   u16 height
//!   u16 leading (padding rows per frame)
//!   u16 frame rate (time base 1/rate)
//!  16 bytes reserved
//! ```
//!
//! The demuxer seeks to the footer, fills one video stream (rawvideo/RGBA)
//! and then reads frames from the start; `leading` rows are skipped after
//! every frame. The muxer only appends the footer (`nb_frames` from the mux
//! core) and writes the packets raw.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
use rustmpeg_util::{
    mktag, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

use crate::muxio::{fill_zero, wb16, wb32};

/// `RAND_TAG` = MKBETAG('R','a','n','d').
const RAND_TAG: u32 = mktag(b'd', b'n', b'a', b'R') as u32;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avpriv_set_pts_info` (avformat.c): keep the old time base when the
/// reduction is invalid.
fn set_pts_info(current: AVRational, num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = rustmpeg_util::av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `av_image_check_size`'s pix_fmt = NONE path (max_pixels = INT64_MAX).
fn image_check_size(w: u32, h: u32) -> i32 {
    let stride = 8i64 * i64::from(w) + 128 * 8;
    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride * (i64::from(h) + 128) >= i64::from(i32::MAX)
    {
        return -22; // AVERROR(EINVAL)
    }
    0
}

/// Adobe Filmstrip demuxer (`ff_filmstrip_demuxer`).
#[derive(Debug, Default)]
pub struct FilmstripDemuxer {
    /// `FilmstripDemuxContext.leading`.
    leading: i32,
}

impl FilmstripDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for FilmstripDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // filmstripdec.c has no read_probe: upstream detects the format via
        // the .flm extension fallback (AVPROBE_SCORE_EXTENSION), which the
        // local probe interface does not model.
        0
    }

    fn name(&self) -> &'static str {
        "filmstrip"
    }

    fn long_name(&self) -> &'static str {
        "Adobe Filmstrip"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Upstream requires a seekable AVIO. Every AvioRead in this
        // workspace is seekable; a failed seek is ignored exactly like C
        // (the return value of avio_seek is not checked).
        let _ = io.avio_seek(io.avio_size() - 36, 0);
        if avio_rb32(io) != RAND_TAG {
            // "magic number not found"
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 90000); // avformat_new_stream default

        st.nb_frames = i64::from(avio_rb32(io));
        if avio_rb16(io) != 0 {
            // avpriv_request_sample(s, "Unsupported packing method")
            return Err(AVERROR_PATCHWELCOME);
        }

        avio_skip(io, 2);
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.format = AV_PIX_FMT_RGBA;
        st.codecpar.codec_tag = 0; // no fourcc
        st.codecpar.width = avio_rb16(io) as i32;
        st.codecpar.height = avio_rb16(io) as i32;
        self.leading = avio_rb16(io) as i32;

        if image_check_size(st.codecpar.width as u32, st.codecpar.height as u32) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let rate = avio_rb16(io);
        let tb = set_pts_info(st.time_base, 1, i64::from(rate));
        st.time_base = tb;

        let _ = io.avio_seek(0, 0);

        ctx.format_name = "filmstrip".to_string();
        ctx.format_long_name = "Adobe Filmstrip".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let width = i64::from(st.codecpar.width);
        let height = i64::from(st.codecpar.height);
        let leading = i64::from(self.leading);
        let frame_bytes = width
            .wrapping_mul(height.wrapping_add(leading))
            .wrapping_mul(4);
        // C divides by width * (height + leading) * 4: width is validated
        // non-zero in read_header.
        if frame_bytes == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let dts = io.avio_tell() / frame_bytes;

        let mut pkt = crate::pcm::av_get_packet(io, (width * height * 4) as i32)?;
        pkt.dts = dts;
        avio_skip(io, width * leading * 4);
        pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-1);
        };
        let target = ts
            .max(0)
            .wrapping_mul(i64::from(st.codecpar.width))
            .wrapping_mul(i64::from(st.codecpar.height))
            .wrapping_mul(4);
        match io.avio_seek(target, 0) {
            Ok(_) => Ok(()),
            Err(_) => Err(-1),
        }
    }
}

/// Adobe Filmstrip muxer (`ff_filmstrip_muxer`).
#[derive(Debug, Default)]
pub struct FilmstripMuxer {
    /// `s->streams[0]->nb_frames`: packets written so far.
    frames: i64,
}

impl FilmstripMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for FilmstripMuxer {
    fn name(&self) -> &'static str {
        "filmstrip"
    }

    fn long_name(&self) -> &'static str {
        "Adobe Filmstrip"
    }

    /// Upstream `init`: only AV_PIX_FMT_RGBA is supported (the C muxer has
    /// no write_header, so the check lives here).
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        if st.codecpar.format != AV_PIX_FMT_RGBA {
            // "only AV_PIX_FMT_RGBA is supported"
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet.
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5);
        }
        self.frames += 1;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        wb32(io, RAND_TAG)?;
        wb32(io, self.frames as u32)?;
        wb16(io, 0)?; // packing method
        wb16(io, 0)?; // reserved
        wb16(io, st.codecpar.width as u32)?;
        wb16(io, st.codecpar.height as u32)?;
        wb16(io, 0)?; // leading
                      // TODO upstream: should be avg_frame_rate. C divides by
                      // time_base.num (UB when 0); the port writes 0 instead.
        let rate = if st.time_base.num > 0 {
            st.time_base.den / st.time_base.num
        } else {
            0
        };
        wb16(io, rate as u32)?;
        fill_zero(io, 16)?;
        Ok(())
    }
}
