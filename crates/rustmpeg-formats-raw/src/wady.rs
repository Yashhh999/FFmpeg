//! WADY demuxer - port of `libavformat/wady.c` (`ff_wady_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header (little-endian), 0x30 bytes before the payload:
//!
//! ```text
//! [0..4)   "WADY"
//! [4]      0 (checked by the probe)
//! [5]      extradata byte (must be non-zero for the probe)
//! [6..8)   channels (u16, probe accepts 1..2)
//! [8..12)  sample rate (s32, must be > 0)
//! [12..16) skipped
//! [16..20) duration in samples (st->duration)
//! [0x30)   payload: raw WADY DPCM
//! ```
//!
//! The payload is read through `ff_pcm_read_packet`, so packet boundaries
//! come from `ff_pcm_default_packet_size` (8 bits per sample for
//! `WADY_DPCM`). There is no WADY muxer/encoder in FFmpeg 9.1: fixtures are
//! crafted from the header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag,
};

use crate::pcm::{PcmState, pcm_read_packet, pcm_read_seek};
use crate::xmd::channel_layout_default;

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

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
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

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `wady_probe`: magic, reserved byte, extradata byte, channels (1..2) and a
/// positive sample rate.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = |i: usize| u16::from(b(i)) | (u16::from(b(i + 1)) << 8);
    let rl32 = |i: usize| {
        u32::from(b(i))
            | (u32::from(b(i + 1)) << 8)
            | (u32::from(b(i + 2)) << 16)
            | (u32::from(b(i + 3)) << 24)
    };
    if rl32(0) != mktag(b'W', b'A', b'D', b'Y') as u32 {
        return 0;
    }
    if b(4) != 0 || b(5) == 0 || rl16(6) == 0 || rl16(6) > 2 || (rl32(8) as i32) <= 0 {
        return 0;
    }
    // AVPROBE_SCORE_MAX / 3 * 2
    100 / 3 * 2
}

/// WADY demuxer (`ff_wady_demuxer`).
#[derive(Debug, Default)]
pub struct WadyDemuxer {
    state: PcmState,
}

impl WadyDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for WadyDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wady"
    }

    fn long_name(&self) -> &'static str {
        "Marble WADY"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4 + 1);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_WADY_DPCM;
        st.codecpar.format = AV_SAMPLE_FMT_S16;

        // ff_get_extradata(s, par, pb, 1): a short read frees the buffer and
        // returns AVERROR_INVALIDDATA (ffio_read_size).
        let mut extra = [0u8; 1];
        match io.avio_read(&mut extra) {
            Ok(1) => st.codecpar.extradata = extra.to_vec(),
            Ok(_) => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }

        let channels = avio_rl16(io) as i32;
        if channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(channels);
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4);
        st.duration = i64::from(avio_rl32(io));
        st.codecpar.block_align = channels;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        // avio_seek(pb, 0x30, SEEK_SET); demux.c then records data_offset.
        let _ = io.avio_seek(0x30, 0);
        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "wady".to_string();
        ctx.format_long_name = "Marble WADY".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}
