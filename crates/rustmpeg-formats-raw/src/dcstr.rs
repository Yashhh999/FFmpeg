//! Sega DC STR demuxer - port of `libavformat/dcstr.c` (`ff_dcstr_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header (little-endian, payload starts at 0x800):
//!
//! ```text
//! [0..4)    channels (multiplied by the last field below)
//! [4..8)    sample rate (s32, must be > 0)
//! [8..12)   codec: 4 = ADPCM_AICA, 16 = PCM_S16LE_PLANAR
//! [12..16)  block align (per channel)
//! [16..20)  skipped
//! [20..24)  duration (st->duration)
//! [24..28)  channel multiplier
//! [213..224) "Sega Stream" (only the probe looks at it)
//! ```
//!
//! `block_align = align * channels` and packets are plain
//! `av_get_packet(block_align)` reads. There is no DC STR muxer in FFmpeg
//! 9.1: fixtures are crafted from the header logic and checked against
//! ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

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

/// `dcstr_probe`: the "Sega Stream" marker at offset 213 (needs >= 224
/// bytes of probe data).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 224 || data.get(213..224) != Some(b"Sega Stream") {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// Sega DC STR demuxer (`ff_dcstr_demuxer`).
#[derive(Debug, Default)]
pub struct DcstrDemuxer {}

impl DcstrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl InputFormat for DcstrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dcstr"
    }

    fn long_name(&self) -> &'static str {
        "Sega DC STR"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec = avio_rl32(io);
        let align = avio_rl32(io);
        avio_skip(io, 4);
        st.duration = i64::from(avio_rl32(io));
        let mult = avio_rl32(io) as i32;
        if st.codecpar.ch_layout.nb_channels <= 0
            || mult <= 0
            || mult > i32::MAX / st.codecpar.ch_layout.nb_channels
        {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout.nb_channels *= mult;
        if align == 0 || align > (i32::MAX / st.codecpar.ch_layout.nb_channels) as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = (align * st.codecpar.ch_layout.nb_channels as u32) as i32;

        match codec {
            4 => st.codecpar.codec_id = AV_CODEC_ID_ADPCM_AICA,
            16 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE_PLANAR,
            _ => {
                // avpriv_request_sample() logs only.
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        let skip = 0x800 - io.avio_tell();
        avio_skip(io, skip);
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "dcstr".to_string();
        ctx.format_long_name = "Sega DC STR".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let block_align = ctx.streams.first().map_or(0, |st| st.codecpar.block_align);
        av_get_packet(io, block_align)
    }
}
