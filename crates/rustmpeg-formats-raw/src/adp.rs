//! ADP demuxer - port of `libavformat/adp.c` (`ff_adp_demuxer`, FFmpeg
//! release/9.1).
//!
//! ADP (a.k.a. DTK) has no header: the format is a bare stream of
//! Nintendo GameCube ADPCM blocks (16 bytes per channel encode 28 samples).
//! The demuxer always reports stereo 48 kHz ADPCM_DTK and reads 1024-byte
//! packets with `av_get_packet`; a short final packet keeps the CORRUPT flag
//! that `av_get_packet` sets (upstream does not clear it here, unlike the
//! shared PCM demuxer).
//!
//! There is no ADP muxer in FFmpeg 9.1, so fixtures are crafted from the
//! probe/header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVPacket, AVRational, AVERROR_EOF};

use crate::pcm::{av_get_packet, exact_bits_per_sample};

/// `adp_probe`: every 32-byte block repeats its first two bytes twice and at
/// least two blocks start with a different byte. Short files (< 260 bytes)
/// only score 1.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if data.len() < 32 {
        return 0;
    }
    let mut changes = 0u32;
    let mut last = 0u8;
    let mut i = 0usize;
    while i + 3 < data.len() {
        if b(i) != b(i + 2) || b(i + 1) != b(i + 3) {
            return 0;
        }
        if b(i) != last {
            changes += 1;
        }
        last = b(i);
        i += 32;
    }
    if changes <= 1 {
        return 0;
    }
    if data.len() < 260 {
        1
    } else {
        100 / 4 // AVPROBE_SCORE_MAX / 4
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n as i32, d as i32)
    } else {
        AVRational::new(0, 1)
    }
}

/// `av_get_audio_frame_duration2` (libavcodec/utils.c) restricted to the one
/// codec ADP can produce, ADPCM_DTK: the exact-bits fast path (not taken),
/// then `frame_bytes / (16 * channels) * 28`.
fn audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((i64::from(frame_bytes) * 8) / (i64::from(bps) * i64::from(ch))) as i32;
    }
    if frame_bytes > 0 && ch > 0 && ch < i32::MAX / 16 {
        if par.codec_id == AV_CODEC_ID_ADPCM_DTK {
            let blocks = frame_bytes / (16 * ch);
            if blocks > i32::MAX / 28 {
                return 0;
            }
            return blocks.wrapping_mul(28);
        }
    }
    if par.frame_size > 1 && frame_bytes != 0 {
        return par.frame_size;
    }
    0
}

/// ADP demuxer (`ff_adp_demuxer`).
#[derive(Debug, Default)]
pub struct AdpDemuxer;

impl AdpDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for AdpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "adp"
    }

    fn long_name(&self) -> &'static str {
        "ADP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_DTK;
        st.codecpar.ch_layout = crate::xmd::channel_layout_default(2); // AV_CHANNEL_LAYOUT_STEREO
        st.codecpar.sample_rate = 48000;
        st.start_time = 0;
        // The local AVIO is file-like/seekable in the oracle harness; a
        // non-seekable source reports size -1 like avio_size().
        if io.avio_size() >= 0 {
            st.duration = i64::from(audio_frame_duration2(&st.codecpar, io.avio_size() as i32));
        }
        st.time_base = set_pts_info(1, i64::from(st.codecpar.sample_rate));
        ctx.format_name = "adp".to_string();
        ctx.format_long_name = "ADP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = av_get_packet(io, 1024)?;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
