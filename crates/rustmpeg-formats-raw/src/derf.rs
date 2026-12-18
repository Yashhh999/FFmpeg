//! Xilam DERF demuxer - port of `libavformat/derf.c` (`ff_derf_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header (little-endian, 12 bytes):
//!
//! ```text
//! [0..4)   "DERF"
//! [4..8)   channels (u32, must be 1 or 2; the probe only checks 1/2 too)
//! [8..12)  data size (u32)
//! [12..)   raw DERF DPCM payload
//! ```
//!
//! The stream is `DERF_DPCM`, `AV_SAMPLE_FMT_S16`, 22050 Hz, `block_align` 1
//! and `duration = data_size / channels` (unsigned division). Packets come
//! from `ff_pcm_read_packet` / `ff_pcm_read_seek` (2048 * channels bytes per
//! packet because the codec has no bitrate and 8 bits per sample).
//!
//! There is no DERF muxer/encoder in FFmpeg 9.1, so the fixtures are crafted
//! from the header logic and checked against ffprobe 9.1.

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

/// `derf_probe`: "DERF" magic and channels 1 or 2.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |i: usize| {
        u32::from(b(i))
            | (u32::from(b(i + 1)) << 8)
            | (u32::from(b(i + 2)) << 16)
            | (u32::from(b(i + 3)) << 24)
    };
    if rl32(0) != mktag(b'D', b'E', b'R', b'F') as u32 {
        return 0;
    }
    let channels = rl32(4);
    if channels != 1 && channels != 2 {
        return 0;
    }
    // AVPROBE_SCORE_MAX / 3 * 2
    100 / 3 * 2
}

/// DERF demuxer (`ff_derf_demuxer`).
#[derive(Debug, Default)]
pub struct DerfDemuxer {
    state: PcmState,
}

impl DerfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DerfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "derf"
    }

    fn long_name(&self) -> &'static str {
        "Xilam DERF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_DERF_DPCM;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        let channels = avio_rl32(io);
        if channels != 1 && channels != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(channels as i32);
        let data_size = avio_rl32(io);
        // unsigned data_size / int channels: the int is converted to unsigned.
        st.duration = i64::from(data_size / channels);
        st.codecpar.sample_rate = 22050;
        st.codecpar.block_align = 1;

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "derf".to_string();
        ctx.format_long_name = "Xilam DERF".to_string();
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
