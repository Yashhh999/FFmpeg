//! Square SVS demuxer - port of `libavformat/svs.c` (`ff_svs_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header (32 bytes):
//!
//! ```text
//! [0..4)   "SVS\0" (probe only)
//! [4..16)  unused
//! [16..20) pitch (little-endian); sample rate = pitch * 48000 / 4096,
//!          rounded away from zero
//! [20..32) unused
//! ```
//!
//! The payload is ADPCM PSX (stereo, block align 32) read in 8192-byte
//! packets. The stream duration is estimated from the file size via
//! `av_get_audio_frame_duration2()` when the input is seekable. A short final
//! packet has its CORRUPT flag cleared. There is no SVS muxer in FFmpeg 9.1,
//! so fixtures are crafted from the header logic and checked against
//! ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVPacket, AVRational, AvRounding, av_reduce, av_rescale_rnd, pkt_flag,
};

use crate::pcm::{av_get_packet, exact_bits_per_sample};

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

/// `avio_skip`: seek forward when possible, else read and discard.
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

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, left at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `av_get_audio_frame_duration2` (libavcodec/utils.c) restricted to ADPCM
/// PSX: the exact-bits fast path, then `frame_bytes / (16 * ch) * 28`.
fn audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((i64::from(frame_bytes) * 8) / (i64::from(bps) * i64::from(ch))) as i32;
    }
    if frame_bytes > 0 && ch > 0 && ch < i32::MAX / 16 {
        if par.codec_id == AV_CODEC_ID_ADPCM_PSX {
            let fb = frame_bytes / (16 * ch);
            if fb > i32::MAX / 28 {
                return 0;
            }
            return fb.wrapping_mul(28);
        }
    }
    if par.frame_size > 1 && frame_bytes != 0 {
        return par.frame_size;
    }
    0
}

/// `svs_probe`: "SVS\0", at least 32 bytes and a non-zero pitch word.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 32 {
        return 0;
    }
    if data[..4] != *b"SVS\0" {
        return 0;
    }
    let pitch = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
    if pitch == 0 {
        return 0;
    }
    rustmpeg_format_core::context::probe_score::MAX / 3
}

/// Square SVS demuxer (`ff_svs_demuxer`).
#[derive(Debug, Default)]
pub struct SvsDemuxer;

impl SvsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for SvsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "svs"
    }

    fn long_name(&self) -> &'static str {
        "Square SVS"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 16);
        let pitch = avio_rl32(io);
        avio_skip(io, 12);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x3); // AV_CH_LAYOUT_STEREO
        st.codecpar.sample_rate =
            av_rescale_rnd(i64::from(pitch), 48000, 4096, AvRounding::Inf) as i32;
        st.codecpar.block_align = 32;
        st.start_time = 0;
        // The local AVIO is always file-like/seekable: avio_size() >= 0.
        if io.avio_size() >= 0 {
            st.duration = i64::from(audio_frame_duration2(
                &st.codecpar,
                (io.avio_size() - 32) as i32,
            ));
        }

        st.time_base = set_pts_info(1, i64::from(st.codecpar.sample_rate));

        ctx.format_name = "svs".to_string();
        ctx.format_long_name = "Square SVS".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = av_get_packet(io, 32 * 256)?;
        if pkt.size() != 32 * 256 {
            pkt.flags &= !pkt_flag::CORRUPT;
        }
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
