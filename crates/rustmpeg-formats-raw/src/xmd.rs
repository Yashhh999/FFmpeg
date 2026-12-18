//! Konami XMD demuxer - port of `libavformat/xmd.c` (`ff_xmd_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Header (little-endian):
//!
//! ```text
//! [0..3)   "xmd"
//! [3]      channels (1 or 2 for the probe; any non-zero value in the demuxer)
//! [4..6)   sample rate
//! [6..10)  data size in bytes (stream duration = size / (21 * channels) * 32)
//! [10..17) padding
//! ```
//!
//! The payload is raw `ADPCM_XMD` (21 bytes per 32-sample block per channel)
//! read through `ff_pcm_read_packet`, so packet boundaries come from
//! `ff_pcm_default_packet_size`.
//!
//! There is no XMD muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{probe_score, AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, mktag, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::pcm_read_packet;

/// `MKTAG('x','m','d',0)`.
const XMD_TAG: u32 = mktag(b'x', b'm', b'd', 0) as u32;

/// `av_channel_layout_default()` mask view: the first entry of
/// `channel_layout_map` (`channel_layout.c`) with a matching channel count,
/// else `AV_CHANNEL_ORDER_UNSPEC` (mask 0).
///
/// Every count that appears in the upstream table is listed; the gaps are
/// unspecified layouts.
#[must_use]
pub fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    let mask = match nb_channels {
        1 => 0x4,                    // mono
        2 => 0x3,                    // stereo
        3 => 0xB,                    // 2.1
        4 => 0x107,                  // 4.0
        5 => 0x37,                   // 5.0
        6 => 0x3F,                   // 5.1
        7 => 0x70F,                  // 6.1
        8 => 0x63F,                  // 7.1
        10 => 0x2D_60F,              // 5.1.4
        12 => 0x2F_E0F,              // 5.1.6
        14 => 0x2F_E3F,              // 7.1.6
        16 => 0x30_0002_D6FF,        // 9.1.6
        24 => 0x01F8_0003_FFFF,      // 22.2
        _ => 0,
    };
    if mask != 0 {
        ChannelLayout::from_mask(mask)
    } else {
        ChannelLayout {
            mask: 0,
            nb_channels,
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

/// `xmd_probe`: "xmd" magic with a 1/2 channel byte, non-zero rate and size.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    if (rl32(0) & 0xFF_FFFF) != XMD_TAG
        || b(3) == 0
        || b(3) > 2
        || rl16(4) == 0
        || rl32(6) == 0
    {
        return 0;
    }
    probe_score::MAX / 3
}

/// Konami XMD demuxer.
#[derive(Debug, Default)]
pub struct XmdDemuxer;

impl XmdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for XmdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "xmd"
    }

    fn long_name(&self) -> &'static str {
        "Konami XMD"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 3);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_XMD;

        let channels = avio_r8(io) as i32;
        if channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(channels);
        st.codecpar.sample_rate = avio_rl16(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = 21 * channels;
        // (avio_rl32(pb) / par->block_align) * 32LL in unsigned arithmetic.
        let size = avio_rl32(io);
        st.duration = i64::from(size / st.codecpar.block_align as u32) * 32;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);
        avio_skip(io, 7);

        ctx.format_name = "xmd".to_string();
        ctx.format_long_name = "Konami XMD".to_string();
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
