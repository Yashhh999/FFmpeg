//! CRYO APC audio demuxer - port of `libavformat/apc.c` (`ff_apc_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header (little-endian words):
//!
//! ```text
//! [0..4)   "CRYO"
//! [4..8)   "_APC"
//! [8..12)  "1.20" (read and discarded, never validated)
//! [12..16) number of samples (discarded)
//! [16..20) sample rate
//! [20..28) initial ADPCM predictors (8 bytes of extradata)
//! [28..32) channels flag: 0 = mono, non-zero = stereo
//! [32..)   ADPCM IMA APC payload
//! ```
//!
//! The demuxer sets no timestamps and no stream duration; packets are plain
//! `av_get_packet()` reads of at most 4096 bytes. There is no APC muxer in
//! FFmpeg 9.1, so fixtures are crafted from the header logic and checked
//! against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

use crate::pcm::av_get_packet;

/// `MAX_READ_SIZE` (apc.c).
const MAX_READ_SIZE: i32 = 4096;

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

/// `avio_read` (aviobuf.c): fill `buf` unless EOF/error, return the count.
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ffio_read_size` (aviobuf.c): exact read, else `AVERROR_INVALIDDATA`
/// (a short read and `AVERROR_EOF` are both folded into it).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match avio_read(io, buf)? {
        n if n == buf.len() => Ok(()),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `apc_probe`: the 8-byte magic, compared like `strncmp` against a
/// zero-padded C probe buffer.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let magic = b"CRYO_APC";
    let matches = magic
        .iter()
        .enumerate()
        .all(|(i, &m)| data.get(i).copied().unwrap_or(0) == m);
    if matches {
        rustmpeg_format_core::context::probe_score::MAX
    } else {
        0
    }
}

/// CRYO APC demuxer (`ff_apc_demuxer`).
#[derive(Debug, Default)]
pub struct ApcDemuxer;

impl ApcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for ApcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "apc"
    }

    fn long_name(&self) -> &'static str {
        "CRYO APC"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // avio_rl32(pb); /* CRYO */
        // avio_rl32(pb); /* _APC */
        // avio_rl32(pb); /* 1.20 */
        avio_rl32(io);
        avio_rl32(io);
        avio_rl32(io);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_APC;

        // avio_rl32(pb); /* number of samples */
        avio_rl32(io);
        st.codecpar.sample_rate = avio_rl32(io) as i32;

        // ff_get_extradata(s, st->codecpar, pb, 2 * 4): exact 8-byte read,
        // a short read fails with AVERROR_INVALIDDATA and frees the buffer.
        let mut extradata = [0u8; 8];
        ffio_read_size(io, &mut extradata)?;
        st.codecpar.extradata = extradata.to_vec();

        let channels = if avio_rl32(io) != 0 { 2 } else { 1 };
        // av_channel_layout_default(&st->codecpar->ch_layout, channels)
        st.codecpar.ch_layout = match channels {
            1 => ChannelLayout::from_mask(0x4), // AV_CH_LAYOUT_MONO
            _ => ChannelLayout::from_mask(0x3), // AV_CH_LAYOUT_STEREO
        };

        st.codecpar.bits_per_coded_sample = 4;
        st.codecpar.bit_rate = i64::from(st.codecpar.bits_per_coded_sample)
            * i64::from(channels)
            * i64::from(st.codecpar.sample_rate);
        st.codecpar.block_align = 1;

        ctx.format_name = "apc".to_string();
        ctx.format_long_name = "CRYO APC".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, MAX_READ_SIZE)?;
        if pkt.size() == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(rustmpeg_util::AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
