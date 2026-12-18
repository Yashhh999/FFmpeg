//! Ensoniq Paris Audio File demuxer - port of `libavformat/epafdec.c`
//! (`ff_epaf_demuxer`, FFmpeg release/9.1).
//!
//! Header (little-endian words, data starts at 2048):
//!
//! ```text
//! [0..4)   "fap " (LE mode) or " paf" (BE mode) - probe only
//! [4..8)   must be zero
//! [8..12)  endianness flag: 1 = little-endian fields, 0 = big-endian
//! [12..16) sample rate
//! [16..20) codec: 0 = 16-bit PCM, 2 = 8-bit PCM, 1 = unsupported 24-bit
//! [20..24) channels (1..=512)
//! [24..2048) padding
//! ```
//!
//! The payload is read by `ff_pcm_read_packet`. There is no EPAF muxer in
//! FFmpeg 9.1, so fixtures are crafted from the header logic and checked
//! against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::pcm::{bits_per_sample, pcm_read_packet};

/// `AVPROBE_SCORE_MAX / 4 * 3`.
const EPAF_PROBE_SCORE: i32 = 100 / 4 * 3;

/// `FF_SANE_NB_CHANNELS` (libavutil/avutil.h / libavcodec).
const FF_SANE_NB_CHANNELS: i32 = 512;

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

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip` returning the error like C's `avio_seek(SEEK_CUR)`.
///
/// AVIO only uses the protocol seek when the target is far away; for short
/// forward skips it reads and discards, which fails at EOF even though a
/// file protocol could seek past the end. The local `AvioRead` has no
/// buffer, so the AVIO buffer is modelled as the first 32 KiB of the file
/// (`s->pos`/`buffer_size` of a freshly opened, sequentially read input).
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> Result<(), i32> {
    const SHORT_SEEK_THRESHOLD: i64 = 32768;
    let size = io.avio_size().max(0);
    let buffered = size.min(SHORT_SEEK_THRESHOLD);
    let target = io.avio_tell().checked_add(offset).ok_or(-22)?;
    let offset1 = target - buffered;
    if offset1 < 0 || offset1 > buffered + SHORT_SEEK_THRESHOLD {
        // Protocol seek path: the file protocol allows seeking past EOF.
        return io.avio_seek(offset, 1).map(|_| ());
    }
    // Short-seek path: read and discard.
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) => return Err(rustmpeg_util::AVERROR_EOF),
            Err(e) => return Err(e),
            Ok(read) => left -= read as i64,
        }
    }
    Ok(())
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

/// `epaf_probe`: magic/endianness pair, zero word at 4 and non-zero sample
/// rate and channel fields.
///
/// `AV_RN32` is a native-endian read; the C probe buffer is zero-padded.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let rn32 = |off: usize| u32::from_ne_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if ((rl32(0) == mktag(b'f', b'a', b'p', b' ') as u32 && rl32(8) == 1)
        || (rl32(0) == mktag(b' ', b'p', b'a', b'f') as u32 && rn32(8) == 0))
        && rn32(4) == 0
        && rn32(12) != 0
        && rn32(20) != 0
    {
        return EPAF_PROBE_SCORE;
    }
    0
}

/// Ensoniq Paris Audio File demuxer (`ff_epaf_demuxer`).
#[derive(Debug, Default)]
pub struct EpafDemuxer;

impl EpafDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for EpafDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "epaf"
    }

    fn long_name(&self) -> &'static str {
        "Ensoniq Paris Audio File"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // avio_skip(s->pb, 4); -- the return value is ignored upstream.
        let _ = avio_skip(io, 4);
        if avio_rl32(io) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let le = avio_rl32(io);
        if le != 0 && le != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let (sample_rate, codec, channels) = if le != 0 {
            (avio_rl32(io), avio_rl32(io), avio_rl32(io))
        } else {
            (avio_rb32(io), avio_rb32(io), avio_rb32(io))
        };

        let sample_rate = sample_rate as i32;
        let channels = channels as i32;
        if channels <= 0 || channels > FF_SANE_NB_CHANNELS || sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.sample_rate = sample_rate;
        match codec {
            0 => {
                st.codecpar.codec_id = if le != 0 {
                    AV_CODEC_ID_PCM_S16LE
                } else {
                    AV_CODEC_ID_PCM_S16BE
                };
            }
            2 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S8,
            1 => {
                // avpriv_request_sample(s, "24-bit Paris PCM format");
                // fallthrough to default
                return Err(AVERROR_INVALIDDATA);
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        st.codecpar.bits_per_coded_sample = bits_per_sample(st.codecpar.codec_id);
        st.codecpar.block_align =
            st.codecpar.bits_per_coded_sample * st.codecpar.ch_layout.nb_channels / 8;

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        if avio_skip(io, 2024).is_err() {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.format_name = "epaf".to_string();
        ctx.format_long_name = "Ensoniq Paris Audio File".to_string();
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
