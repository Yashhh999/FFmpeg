//! ATRAC3-in-AA3 demuxer - the `.aa3` subset of Sony's OpenMG container.
//!
//! There is no `libavformat/aa3.c` in FFmpeg (release/9.1 or any other
//! revision): `.aa3` is one of the extensions of the OMA demuxer
//! (`ff_oma_demuxer` in `libavformat/omadec.c`, common data in
//! `libavformat/oma.c`). This module is therefore not a port of a separate
//! C file; it is the ATRAC3 branch of `oma_read_header` exposed as its own
//! registered demuxer, built on [`OmaDemuxer`]:
//!
//! * probe: the OMA `EA3` probe, but only when the codec id byte is
//!   `OMA_CODECID_ATRAC3` (0);
//! * header: the OMA header parser (ATRAC3 extradata, stereo, rate from
//!   `codec_params`, bit rate, block align, 1/rate time base), rejecting a
//!   stream that is not ATRAC3;
//! * packets/seek: delegated unchanged (fixed-size reads with
//!   position-derived pts/dts).
//!
//! `read_header` leaves the context format name as `"oma"` because that is
//! the demuxer FFmpeg actually selects for `.aa3` files; only the local
//! registration name ([`Aa3Demuxer::name`]) says `"aa3"`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ATRAC3, AV_CODEC_ID_NONE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

use crate::oma::{self, codecid, OmaDemuxer};

/// ATRAC3-in-AA3 demuxer (OMA header parser restricted to ATRAC3).
#[derive(Debug, Default)]
pub struct Aa3Demuxer {
    inner: OmaDemuxer,
}

impl Aa3Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The underlying OMA demuxer state (`content_start`, read mode, seek
    /// cursor).
    #[must_use]
    pub fn oma(&self) -> &OmaDemuxer {
        &self.inner
    }
}

impl InputFormat for Aa3Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        oma::probe_bytes_with_codec(data, Some(codecid::ATRAC3))
    }

    fn name(&self) -> &'static str {
        "aa3"
    }

    fn long_name(&self) -> &'static str {
        "Sony OpenMG AA3 (ATRAC3)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.inner.read_header(ctx, io)?;
        let codec_id = ctx
            .streams
            .first()
            .map_or(AV_CODEC_ID_NONE, |st| st.codecpar.codec_id);
        if codec_id != AV_CODEC_ID_ATRAC3 {
            // Not the ATRAC3 subset this demuxer advertises in its probe.
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.inner.read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        self.inner.read_seek(ctx, io, ts, by_bytes)
    }
}
