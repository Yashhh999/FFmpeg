//! ADS/SS2 demuxer - port of `libavformat/ads.c` (`ff_ads_demuxer`), FFmpeg
//! release/9.1.
//!
//! Header (32 bytes):
//!
//! ```text
//! [0..4)   "SShd"
//! [4..8)   skipped
//! [8..12)  codec: 1 = PCM S16LE planar, anything else = ADPCM PSX
//! [12..16) sample rate
//! [16..20) channels
//! [20..24) alignment (block_align = channels * align)
//! [24..32) skipped
//! [32..36) "SSbd" (probe only)
//! [36..40) data size (PSX duration estimate)
//! ```
//!
//! Packets are `av_get_packet` reads of `block_align` bytes.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX / 3 * 2`.
const AVPROBE_SCORE_ADS: i32 = 100 / 3 * 2;

/// `avpriv_set_pts_info(st, 64, 1, sample_rate)`: reduced time base, kept at
/// the stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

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

/// `ads_probe`: "SShd" at 0 and "SSbd" at 32.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) != b'S'
        || b(1) != b'S'
        || b(2) != b'h'
        || b(3) != b'd'
        || b(32) != b'S'
        || b(33) != b'S'
        || b(34) != b'b'
        || b(35) != b'd'
    {
        return 0;
    }
    AVPROBE_SCORE_ADS
}

/// ADS/SS2 demuxer (`ff_ads_demuxer`).
#[derive(Debug, Default)]
pub struct AdsDemuxer;

impl AdsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for AdsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ads"
    }

    fn long_name(&self) -> &'static str {
        "Sony PS2 ADS"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();

        avio_skip(io, 8);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let codec = avio_rl32(io);
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
        if st.codecpar.ch_layout.nb_channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let align = avio_rl32(io) as i32;
        if align <= 0 || align > i32::MAX / st.codecpar.ch_layout.nb_channels {
            return Err(AVERROR_INVALIDDATA);
        }

        if codec == 1 {
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE_PLANAR;
        } else {
            st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        }

        st.codecpar.block_align = st.codecpar.ch_layout.nb_channels * align;
        avio_skip(io, 12);
        let size = i64::from(avio_rl32(io));
        if st.codecpar.codec_id == AV_CODEC_ID_ADPCM_PSX && size >= 0x40 {
            st.duration = (size - 0x40) / 16 / i64::from(st.codecpar.ch_layout.nb_channels) * 28;
        }
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "ads".to_string();
        ctx.format_long_name = "Sony PS2 ADS".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let block_align = st.codecpar.block_align;
        let mut pkt = av_get_packet(io, block_align)?;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
