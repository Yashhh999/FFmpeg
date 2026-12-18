//! AVR (Audio Visual Research) demuxer - port of `libavformat/avr.c`
//! (`ff_avr_demuxer`, FFmpeg release/9.1).
//!
//! Header (128 bytes, big-endian fields):
//!
//! ```text
//! [0..4)    "2BIT" (probe only)
//! [4..12)   sample name
//! [12..14)  channels: 0 = mono, 0xFFFF = stereo, anything else is rejected
//! [14..16)  bits per coded sample
//! [16..18)  sign flag (non-zero = signed samples)
//! [18..20)  loop
//! [20..22)  midi note
//! [22]      replay speed
//! [23..26)  sample rate (must be non-zero)
//! [26..128) padding (12 + 6 + 20 + 64 bytes skipped)
//! ```
//!
//! The codec id comes from `ff_get_pcm_codec_id(bps, 0, 1, sign)` (always
//! big-endian) and `block_align = bps * channels / 8`. Packets are the
//! generic `ff_pcm_read_packet` reads.
//!
//! There is no AVR muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce, mktag,
};

use crate::pcm::pcm_read_packet;

/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `AVPROBE_SCORE_EXTENSION / 2`.
const AVPROBE_SCORE_EXTENSION_HALF: i32 = AVPROBE_SCORE_EXTENSION / 2;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb24`.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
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

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat/pcm.c).
///
/// `bps <= 0` returns NONE; upstream then shifts by a negative amount (UB),
/// which can never produce a valid codec id anyway.
fn get_pcm_codec_id(bps: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps <= 0 || bps > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps {
            32 if be => AV_CODEC_ID_PCM_F32BE,
            32 => AV_CODEC_ID_PCM_F32LE,
            64 if be => AV_CODEC_ID_PCM_F64BE,
            64 => AV_CODEC_ID_PCM_F64LE,
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 if be => AV_CODEC_ID_PCM_S16BE,
            2 => AV_CODEC_ID_PCM_S16LE,
            3 if be => AV_CODEC_ID_PCM_S24BE,
            3 => AV_CODEC_ID_PCM_S24LE,
            4 if be => AV_CODEC_ID_PCM_S32BE,
            4 => AV_CODEC_ID_PCM_S32LE,
            8 if be => AV_CODEC_ID_PCM_S64BE,
            8 => AV_CODEC_ID_PCM_S64LE,
            _ => AV_CODEC_ID_NONE,
        }
    } else {
        match bps {
            1 => AV_CODEC_ID_PCM_U8,
            2 if be => AV_CODEC_ID_PCM_U16BE,
            2 => AV_CODEC_ID_PCM_U16LE,
            3 if be => AV_CODEC_ID_PCM_U24BE,
            3 => AV_CODEC_ID_PCM_U24LE,
            4 if be => AV_CODEC_ID_PCM_U32BE,
            4 => AV_CODEC_ID_PCM_U32LE,
            _ => AV_CODEC_ID_NONE,
        }
    }
}

/// `avr_probe`: "2BIT" magic; a channel count outside 1..=256 or a bps above
/// 256 only halves the score.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let rb16 = |off: usize| (u32::from(b(off)) << 8) | u32::from(b(off + 1));
    if rl32(0) != mktag(b'2', b'B', b'I', b'T') as u32 {
        return 0;
    }
    if rb16(12) == 0 || rb16(12) > 256 {
        return AVPROBE_SCORE_EXTENSION_HALF;
    }
    if rb16(14) > 256 {
        return AVPROBE_SCORE_EXTENSION_HALF;
    }
    AVPROBE_SCORE_EXTENSION
}

/// AVR demuxer (`ff_avr_demuxer`).
#[derive(Debug, Default)]
pub struct AvrDemuxer;

impl AvrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for AvrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "avr"
    }

    fn long_name(&self) -> &'static str {
        "AVR (Audio Visual Research)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        avio_skip(io, 4 /* magic */ + 8 /* sample_name */);

        let chan = avio_rb16(io);
        if chan == 0 {
            st.codecpar.ch_layout.nb_channels = 1;
        } else if chan == 0xFFFF {
            st.codecpar.ch_layout.nb_channels = 2;
        } else {
            // avpriv_request_sample(s, "chan %d", chan);
            return Err(AVERROR_PATCHWELCOME);
        }

        let bps = avio_rb16(io);
        st.codecpar.bits_per_coded_sample = bps as i32;

        let sign = avio_rb16(io);

        avio_skip(io, 2 /* loop */ + 2 /* midi */ + 1 /* replay speed */);

        st.codecpar.sample_rate = avio_rb24(io) as i32;
        if st.codecpar.sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 4 * 3 + 2 * 3 + 20 + 64);

        st.codecpar.codec_id = get_pcm_codec_id(bps as i32, false, true, sign as i32);
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            // avpriv_request_sample(s, "Bps %d and sign %d", bps, sign);
            return Err(AVERROR_PATCHWELCOME);
        }

        st.codecpar.block_align = bps as i32 * st.codecpar.ch_layout.nb_channels / 8;

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "avr".to_string();
        ctx.format_long_name = "AVR (Audio Visual Research)".to_string();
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
