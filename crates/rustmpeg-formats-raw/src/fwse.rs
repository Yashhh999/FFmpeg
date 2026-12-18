//! FWSE demuxer - port of `libavformat/fwse.c` (`ff_fwse_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Capcom MT Framework sound container. Header layout (little-endian):
//!
//! ```text
//! [0..4)   "FWSE"
//! [4..8)   version (2 or 3)
//! [8..12)  unknown (skipped)
//! [12..16) start offset of the audio payload
//! [16..20) channel count (1 or 2)
//! [20..24) stream duration in samples
//! [24..28) sample rate
//! ```
//!
//! The payload is ADPCM IMA MTF with `block_align = 1`; packets are the
//! generic `ff_pcm_read_packet` reads (4096-byte fallback size because the
//! codec has no `av_get_bits_per_sample` entry and the demuxer sets no
//! bit rate). There is no FWSE muxer in `FFmpeg` 9.1, so fixtures are crafted
//! from the header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::pcm_read_packet;

/// `av_channel_layout_default()` for the only counts FWSE can produce.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        }, // AV_CH_LAYOUT_MONO
        2 => ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        }, // AV_CH_LAYOUT_STEREO
        n => ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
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

/// `fwse_probe`: magic, version 2/3 and the channel count at offset 16.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| u32::from_le_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if rl32(0) != u32::from_le_bytes(*b"FWSE") {
        return 0;
    }
    if rl32(4) != 2 && rl32(4) != 3 {
        return 0;
    }
    if rl32(16) != 1 && rl32(16) != 2 {
        return 0;
    }
    100 / 4 * 3 // AVPROBE_SCORE_MAX / 4 * 3
}

/// FWSE demuxer.
#[derive(Debug, Default)]
pub struct FwseDemuxer {}

impl FwseDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl InputFormat for FwseDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "fwse"
    }

    fn long_name(&self) -> &'static str {
        "Capcom's MT Framework sound"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);
        let version = avio_rl32(io);
        if version != 2 && version != 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4);
        let start_offset = avio_rl32(io);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_MTF;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        let channels = avio_rl32(io) as i32;
        if channels != 1 && channels != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(channels);
        st.duration = i64::from(avio_rl32(io));
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = 1;
        let pos = io.avio_tell();
        avio_skip(io, i64::from(start_offset) - pos);

        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        ctx.format_name = "fwse".to_string();
        ctx.format_long_name = "Capcom's MT Framework sound".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }
}
