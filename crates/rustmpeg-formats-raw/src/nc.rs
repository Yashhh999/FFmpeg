//! NC camera feed demuxer - port of `libavformat/ncdec.c` (`ff_nc_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! No header: one MPEG-4 video stream (time base 1/100) and a packet scan for
//! the big-endian magic `0x000001A5`. Each packet is:
//!
//! ```text
//! [0..4)   00 00 01 A5   magic
//! [4]      skipped byte
//! [5..7)   payload size (little-endian)
//! [7..16)  skipped
//! [16..)   payload
//! ```
//!
//! `need_parsing = AVSTREAM_PARSE_FULL` is a `demux.c` consumer concern and is
//! not part of the local `InputFormat` model.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

/// `NC_VIDEO_FLAG` (big-endian 0x000001A5 on disk).
const NC_VIDEO_FLAG: u32 = 0x1A5;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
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

/// `nc_probe`: magic plus a consistency check on the next packet magic.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        u32::from(b(off)).wrapping_shl(24)
            | u32::from(b(off + 1)).wrapping_shl(16)
            | u32::from(b(off + 2)).wrapping_shl(8)
            | u32::from(b(off + 3))
    };
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);

    if rb32(0) != NC_VIDEO_FLAG {
        return 0;
    }
    let size = rl16(5);
    if size.wrapping_add(20) > data.len() as u32 {
        return probe_score::MAX / 4;
    }
    if rb32(16 + size as usize) == NC_VIDEO_FLAG {
        return probe_score::MAX;
    }
    0
}

/// NC camera feed demuxer.
#[derive(Debug, Default)]
pub struct NcDemuxer;

impl NcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for NcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "nc"
    }

    fn long_name(&self) -> &'static str {
        "NC camera feed"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MPEG4;
        // avpriv_set_pts_info(st, 64, 1, 100)
        st.time_base = AVRational::new(1, 100);

        ctx.format_name = "nc".to_string();
        ctx.format_long_name = "NC camera feed".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // uint32_t state = -1; state = (state << 8) + avio_r8(pb);
        let mut state: u32 = u32::MAX;
        while state != NC_VIDEO_FLAG {
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            state = state.wrapping_shl(8).wrapping_add(avio_r8(io));
        }

        let _ = avio_r8(io);
        let size = avio_rl16(io) as i32;
        avio_skip(io, 9);

        if size == 0 {
            return Err(AVERROR_EAGAIN);
        }

        // ret = av_get_packet(pb, pkt, size); if (ret != size) INVALIDDATA
        let mut pkt = match av_get_packet(io, size) {
            Ok(p) => p,
            Err(_) => return Err(AVERROR_INVALIDDATA),
        };
        if pkt.size() != size as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
