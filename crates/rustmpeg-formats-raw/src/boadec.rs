//! Boa demuxer - port of `libavformat/boadec.c` (`ff_boa_demuxer`, FFmpeg
//! release/9.1).
//!
//! Header layout (little-endian, only the fields the demuxer reads):
//!
//! ```text
//! [0..4)   magic 1
//! [8..12)  sample rate          (probe: <= 100000)
//! [12..16) channels            (probe: <= 8; header: 1..=512)
//! [16..20) data offset         (probe: == 2096)
//! [20]     skipped byte
//! [21..25) block align         (unaligned; probe: nonzero, divides [48])
//! [25..27) u16 == 2096         (unaligned)
//! [48..52) size divisible by block align
//! ```
//!
//! `block_align` is multiplied by the channel count; packets are plain
//! `av_get_packet` reads of that size after seeking to the data offset.
//!
//! There is no Boa muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

/// `AVERROR(ENOSYS)` (POSIX errno).
const AVERROR_ENOSYS: i32 = -38;
/// `AVPROBE_SCORE_EXTENSION`.
const PROBE_SCORE_EXTENSION: i32 = probe_score::DEFAULT;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

/// `ff_boa_demuxer` probe: `AV_RL32`/`AV_RL16` on the zero-padded probe buffer.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 2096 {
        return 0;
    }
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);

    if rl32(0) != 1
        || rl32(8) > 100_000
        || rl32(12) > 8
        || rl32(16) != 2096
        || rl32(21) == 0
        || rl16(25) != 2096
        || rl32(48) % rl32(21) != 0
    {
        return 0;
    }
    PROBE_SCORE_EXTENSION
}

/// `FF_SANE_NB_CHANNELS` (libavcodec/internal.h).
const FF_SANE_NB_CHANNELS: i32 = 512;

/// Boa demuxer (`ff_boa_demuxer`).
#[derive(Debug, Default)]
pub struct BoaDemuxer {
    block_align: i32,
    time_base: AVRational,
}

impl BoaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for BoaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "boa"
    }

    fn long_name(&self) -> &'static str {
        "Black Ops Audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_MS;

        avio_rl32(io);
        avio_rl32(io);
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
        if st.codecpar.ch_layout.nb_channels > FF_SANE_NB_CHANNELS
            || st.codecpar.ch_layout.nb_channels <= 0
        {
            return Err(AVERROR_ENOSYS);
        }
        let channels = st.codecpar.ch_layout.nb_channels;
        let data_offset = avio_rl32(io);
        avio_r8(io);
        st.codecpar.block_align = avio_rl32(io) as i32;
        if st.codecpar.block_align > i32::MAX / FF_SANE_NB_CHANNELS || st.codecpar.block_align <= 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align *= channels;

        // avio_seek return is ignored upstream.
        let _ = io.avio_seek(i64::from(data_offset), 0);

        self.block_align = st.codecpar.block_align;
        self.time_base = st.time_base;

        ctx.format_name = "boa".to_string();
        ctx.format_long_name = "Black Ops Audio".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, self.block_align)?;
        pkt.time_base = self.time_base;
        Ok(pkt)
    }
}
