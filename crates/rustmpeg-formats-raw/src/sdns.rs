//! Xbox SDNS demuxer - port of `libavformat/sdns.c` (`ff_sdns_demuxer`),
//! FFmpeg release/9.1.
//!
//! Header (16 bytes, big-endian fields):
//!
//! ```text
//! [0..4)   "SDNS"
//! [4..8)   skipped
//! [8..12)  sample rate
//! [12..16) channel count (1..=128)
//! ```
//!
//! The demuxer builds XMA1 extradata (`8 + 20 * ((channels + 1) / 2)` bytes:
//! channel-pair count at [4], per-pair channel counts at [8 + 20*i + 17]),
//! seeks to 0x1000 and emits 2048-byte packets (`block_align`).
//!
//! There is no SDNS muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX / 3` (integer division).
const AVPROBE_SCORE_MAX_DIV_3: i32 = 100 / 3;
/// `avio_seek(pb, 0x1000, SEEK_SET)`.
pub const SDNS_DATA_OFFSET: i64 = 0x1000;
/// `par->block_align`.
pub const SDNS_BLOCK_ALIGN: i32 = 2048;

// libavutil/channel_layout.c standard layout table (masks as 1 << AVChannel).
// Only the first table entry for a given channel count is reachable through
// av_channel_layout_default().
/// `enum AVChannel` values used by swresample.
pub const AV_CHAN_NONE: i32 = -1;
pub const AV_CHAN_FRONT_LEFT: i32 = 0;
pub const AV_CHAN_FRONT_RIGHT: i32 = 1;
pub const AV_CHAN_FRONT_CENTER: i32 = 2;
pub const AV_CHAN_LOW_FREQUENCY: i32 = 3;
pub const AV_CHAN_BACK_LEFT: i32 = 4;
pub const AV_CHAN_BACK_RIGHT: i32 = 5;
pub const AV_CHAN_FRONT_LEFT_OF_CENTER: i32 = 6;
pub const AV_CHAN_FRONT_RIGHT_OF_CENTER: i32 = 7;
pub const AV_CHAN_BACK_CENTER: i32 = 8;
pub const AV_CHAN_SIDE_LEFT: i32 = 9;
pub const AV_CHAN_SIDE_RIGHT: i32 = 10;
pub const AV_CHAN_TOP_CENTER: i32 = 11;
pub const AV_CHAN_TOP_FRONT_LEFT: i32 = 12;
pub const AV_CHAN_TOP_FRONT_CENTER: i32 = 13;
pub const AV_CHAN_TOP_FRONT_RIGHT: i32 = 14;
pub const AV_CHAN_TOP_BACK_LEFT: i32 = 15;
pub const AV_CHAN_TOP_BACK_CENTER: i32 = 16;
pub const AV_CHAN_TOP_BACK_RIGHT: i32 = 17;
pub const AV_CHAN_STEREO_LEFT: i32 = 29;
pub const AV_CHAN_STEREO_RIGHT: i32 = 30;
pub const AV_CHAN_WIDE_LEFT: i32 = 31;
pub const AV_CHAN_WIDE_RIGHT: i32 = 32;
pub const AV_CHAN_SURROUND_DIRECT_LEFT: i32 = 33;
pub const AV_CHAN_SURROUND_DIRECT_RIGHT: i32 = 34;
pub const AV_CHAN_LOW_FREQUENCY_2: i32 = 35;
pub const AV_CHAN_TOP_SIDE_LEFT: i32 = 36;
pub const AV_CHAN_TOP_SIDE_RIGHT: i32 = 37;
pub const AV_CHAN_BOTTOM_FRONT_CENTER: i32 = 38;
pub const AV_CHAN_BOTTOM_FRONT_LEFT: i32 = 39;
pub const AV_CHAN_BOTTOM_FRONT_RIGHT: i32 = 40;
pub const AV_CHAN_UNUSED: i32 = 0x200;
pub const AV_CHAN_UNKNOWN: i32 = 0x300;

/// Native channel masks (channel_layout.h `AV_CH_*`).
pub const AV_CH_FRONT_LEFT: u64 = 1 << AV_CHAN_FRONT_LEFT;
pub const AV_CH_FRONT_RIGHT: u64 = 1 << AV_CHAN_FRONT_RIGHT;
pub const AV_CH_FRONT_CENTER: u64 = 1 << AV_CHAN_FRONT_CENTER;
pub const AV_CH_LOW_FREQUENCY: u64 = 1 << AV_CHAN_LOW_FREQUENCY;
pub const AV_CH_BACK_LEFT: u64 = 1 << AV_CHAN_BACK_LEFT;
pub const AV_CH_BACK_RIGHT: u64 = 1 << AV_CHAN_BACK_RIGHT;
pub const AV_CH_FRONT_LEFT_OF_CENTER: u64 = 1 << AV_CHAN_FRONT_LEFT_OF_CENTER;
pub const AV_CH_FRONT_RIGHT_OF_CENTER: u64 = 1 << AV_CHAN_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_BACK_CENTER: u64 = 1 << AV_CHAN_BACK_CENTER;
pub const AV_CH_SIDE_LEFT: u64 = 1 << AV_CHAN_SIDE_LEFT;
pub const AV_CH_SIDE_RIGHT: u64 = 1 << AV_CHAN_SIDE_RIGHT;
pub const AV_CH_TOP_CENTER: u64 = 1 << AV_CHAN_TOP_CENTER;
pub const AV_CH_TOP_FRONT_LEFT: u64 = 1 << AV_CHAN_TOP_FRONT_LEFT;
pub const AV_CH_TOP_FRONT_CENTER: u64 = 1 << AV_CHAN_TOP_FRONT_CENTER;
pub const AV_CH_TOP_FRONT_RIGHT: u64 = 1 << AV_CHAN_TOP_FRONT_RIGHT;
pub const AV_CH_TOP_BACK_LEFT: u64 = 1 << AV_CHAN_TOP_BACK_LEFT;
pub const AV_CH_TOP_BACK_CENTER: u64 = 1 << AV_CHAN_TOP_BACK_CENTER;
pub const AV_CH_TOP_BACK_RIGHT: u64 = 1 << AV_CHAN_TOP_BACK_RIGHT;
pub const AV_CH_STEREO_LEFT: u64 = 1 << AV_CHAN_STEREO_LEFT;
pub const AV_CH_STEREO_RIGHT: u64 = 1 << AV_CHAN_STEREO_RIGHT;
pub const AV_CH_WIDE_LEFT: u64 = 1 << AV_CHAN_WIDE_LEFT;
pub const AV_CH_WIDE_RIGHT: u64 = 1 << AV_CHAN_WIDE_RIGHT;
pub const AV_CH_LOW_FREQUENCY_2: u64 = 1 << AV_CHAN_LOW_FREQUENCY_2;
pub const AV_CH_TOP_SIDE_LEFT: u64 = 1 << AV_CHAN_TOP_SIDE_LEFT;
pub const AV_CH_TOP_SIDE_RIGHT: u64 = 1 << AV_CHAN_TOP_SIDE_RIGHT;
pub const AV_CH_BOTTOM_FRONT_CENTER: u64 = 1 << AV_CHAN_BOTTOM_FRONT_CENTER;
pub const AV_CH_BOTTOM_FRONT_LEFT: u64 = 1 << AV_CHAN_BOTTOM_FRONT_LEFT;
pub const AV_CH_BOTTOM_FRONT_RIGHT: u64 = 1 << AV_CHAN_BOTTOM_FRONT_RIGHT;

pub const AV_CH_LAYOUT_MONO: u64 = AV_CH_FRONT_CENTER;
pub const AV_CH_LAYOUT_STEREO: u64 = AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT;
pub const AV_CH_LAYOUT_2POINT1: u64 = AV_CH_LAYOUT_STEREO | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_2_1: u64 = AV_CH_LAYOUT_STEREO | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_SURROUND: u64 = AV_CH_LAYOUT_STEREO | AV_CH_FRONT_CENTER;
pub const AV_CH_LAYOUT_3POINT1: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_4POINT0: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_4POINT1: u64 = AV_CH_LAYOUT_4POINT0 | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_2_2: u64 = AV_CH_LAYOUT_STEREO | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
pub const AV_CH_LAYOUT_QUAD: u64 = AV_CH_LAYOUT_STEREO | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT0: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
pub const AV_CH_LAYOUT_5POINT1: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_5POINT0_BACK: u64 =
    AV_CH_LAYOUT_SURROUND | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT1_BACK: u64 = AV_CH_LAYOUT_5POINT0_BACK | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_6POINT0: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_6POINT0_FRONT: u64 =
    AV_CH_LAYOUT_2_2 | AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_HEXAGONAL: u64 = AV_CH_LAYOUT_5POINT0_BACK | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_3POINT1POINT2: u64 =
    AV_CH_LAYOUT_3POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_6POINT1: u64 = AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_6POINT1_BACK: u64 = AV_CH_LAYOUT_5POINT1_BACK | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_6POINT1_FRONT: u64 = AV_CH_LAYOUT_6POINT0_FRONT | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_7POINT0: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT0_FRONT: u64 =
    AV_CH_LAYOUT_5POINT0 | AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_7POINT1: u64 = AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT1_WIDE: u64 =
    AV_CH_LAYOUT_5POINT1 | AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_7POINT1_WIDE_BACK: u64 =
    AV_CH_LAYOUT_5POINT1_BACK | AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_5POINT1POINT2: u64 =
    AV_CH_LAYOUT_5POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT2_BACK: u64 =
    AV_CH_LAYOUT_5POINT1_BACK | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_OCTAGONAL: u64 =
    AV_CH_LAYOUT_5POINT0 | AV_CH_BACK_LEFT | AV_CH_BACK_CENTER | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_CUBE: u64 = AV_CH_LAYOUT_QUAD
    | AV_CH_TOP_FRONT_LEFT
    | AV_CH_TOP_FRONT_RIGHT
    | AV_CH_TOP_BACK_LEFT
    | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT4: u64 =
    AV_CH_LAYOUT_5POINT1POINT2 | AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT6: u64 =
    AV_CH_LAYOUT_5POINT1POINT4 | AV_CH_TOP_FRONT_CENTER | AV_CH_TOP_CENTER;
pub const AV_CH_LAYOUT_7POINT1POINT2: u64 =
    AV_CH_LAYOUT_7POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_7POINT1POINT4: u64 =
    AV_CH_LAYOUT_7POINT1POINT2 | AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT1POINT6: u64 =
    AV_CH_LAYOUT_7POINT1POINT4 | AV_CH_TOP_FRONT_CENTER | AV_CH_TOP_CENTER;
pub const AV_CH_LAYOUT_7POINT2POINT3: u64 =
    AV_CH_LAYOUT_7POINT1POINT2 | AV_CH_TOP_BACK_CENTER | AV_CH_LOW_FREQUENCY_2;
pub const AV_CH_LAYOUT_9POINT1POINT4: u64 =
    AV_CH_LAYOUT_7POINT1POINT4 | AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_9POINT1POINT6: u64 =
    AV_CH_LAYOUT_9POINT1POINT4 | AV_CH_TOP_SIDE_LEFT | AV_CH_TOP_SIDE_RIGHT;
pub const AV_CH_LAYOUT_HEXADECAGONAL: u64 = AV_CH_LAYOUT_OCTAGONAL
    | AV_CH_WIDE_LEFT
    | AV_CH_WIDE_RIGHT
    | AV_CH_TOP_BACK_LEFT
    | AV_CH_TOP_BACK_RIGHT
    | AV_CH_TOP_BACK_CENTER
    | AV_CH_TOP_FRONT_CENTER
    | AV_CH_TOP_FRONT_LEFT
    | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_BINAURAL: u64 = 1 << 61 | 1 << 62;
pub const AV_CH_LAYOUT_STEREO_DOWNMIX: u64 = AV_CH_STEREO_LEFT | AV_CH_STEREO_RIGHT;
pub const AV_CH_LAYOUT_22POINT2: u64 = AV_CH_LAYOUT_9POINT1POINT6
    | AV_CH_BACK_CENTER
    | AV_CH_LOW_FREQUENCY_2
    | AV_CH_TOP_FRONT_CENTER
    | AV_CH_TOP_CENTER
    | AV_CH_TOP_BACK_CENTER
    | AV_CH_BOTTOM_FRONT_CENTER
    | AV_CH_BOTTOM_FRONT_LEFT
    | AV_CH_BOTTOM_FRONT_RIGHT;

const DEFAULT_TABLE: &[(i32, u64)] = &[
    (1, AV_CH_LAYOUT_MONO),
    (2, AV_CH_LAYOUT_STEREO),
    (3, AV_CH_LAYOUT_2POINT1),
    (3, AV_CH_LAYOUT_SURROUND),
    (3, AV_CH_LAYOUT_2_1),
    (4, AV_CH_LAYOUT_4POINT0),
    (4, AV_CH_LAYOUT_QUAD),
    (4, AV_CH_LAYOUT_2_2),
    (4, AV_CH_LAYOUT_3POINT1),
    (5, AV_CH_LAYOUT_5POINT0_BACK),
    (5, AV_CH_LAYOUT_5POINT0),
    (5, AV_CH_LAYOUT_4POINT1),
    (6, AV_CH_LAYOUT_5POINT1_BACK),
    (6, AV_CH_LAYOUT_5POINT1),
    (6, AV_CH_LAYOUT_6POINT0),
    (6, AV_CH_LAYOUT_6POINT0_FRONT),
    (6, AV_CH_LAYOUT_3POINT1POINT2),
    (6, AV_CH_LAYOUT_HEXAGONAL),
    (7, AV_CH_LAYOUT_6POINT1),
    (7, AV_CH_LAYOUT_6POINT1_BACK),
    (7, AV_CH_LAYOUT_6POINT1_FRONT),
    (7, AV_CH_LAYOUT_7POINT0),
    (7, AV_CH_LAYOUT_7POINT0_FRONT),
    (8, AV_CH_LAYOUT_7POINT1),
    (8, AV_CH_LAYOUT_7POINT1_WIDE_BACK),
    (8, AV_CH_LAYOUT_7POINT1_WIDE),
    (8, AV_CH_LAYOUT_5POINT1POINT2),
    (8, AV_CH_LAYOUT_5POINT1POINT2_BACK),
    (8, AV_CH_LAYOUT_OCTAGONAL),
    (8, AV_CH_LAYOUT_CUBE),
    (10, AV_CH_LAYOUT_5POINT1POINT4),
    (12, AV_CH_LAYOUT_5POINT1POINT6),
    (10, AV_CH_LAYOUT_7POINT1POINT2),
    (12, AV_CH_LAYOUT_7POINT1POINT4),
    (14, AV_CH_LAYOUT_7POINT1POINT6),
    (12, AV_CH_LAYOUT_7POINT2POINT3),
    (14, AV_CH_LAYOUT_9POINT1POINT4),
    (16, AV_CH_LAYOUT_9POINT1POINT6),
    (16, AV_CH_LAYOUT_HEXADECAGONAL),
    (2, AV_CH_LAYOUT_BINAURAL),
    (2, AV_CH_LAYOUT_STEREO_DOWNMIX),
    (24, AV_CH_LAYOUT_22POINT2),
];

/// `av_channel_layout_default()` mask view: the first matching entry of the
/// standard layout table, else UNSPEC with mask 0.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    for &(n, mask) in DEFAULT_TABLE {
        if n == nb_channels {
            return ChannelLayout { mask, nb_channels };
        }
    }
    ChannelLayout {
        mask: 0,
        nb_channels,
    }
}

/// `avpriv_set_pts_info(st, 64, 1, sample_rate)`.
fn set_pts_info(sample_rate: i32) -> AVRational {
    let (num, den, _exact) =
        rustmpeg_util::av_reduce(1, i64::from(sample_rate), i64::from(i32::MAX));
    if num > 0 && den > 0 {
        AVRational::new(num, den)
    } else {
        AVRational::new(0, 1)
    }
}

fn padded(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

fn rb32(data: &[u8], off: usize) -> u32 {
    (u32::from(padded(data, off)) << 24)
        | (u32::from(padded(data, off + 1)) << 16)
        | (u32::from(padded(data, off + 2)) << 8)
        | u32::from(padded(data, off + 3))
}

fn rl32(data: &[u8], off: usize) -> u32 {
    u32::from(padded(data, off))
        | (u32::from(padded(data, off + 1)) << 8)
        | (u32::from(padded(data, off + 2)) << 16)
        | (u32::from(padded(data, off + 3)) << 24)
}

/// `sdns_probe`: magic, a positive sample rate and 1..=128 channels.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != u32::from_le_bytes(*b"SDNS") {
        return 0;
    }
    if rb32(data, 8) == 0 {
        return 0;
    }
    let channels = rb32(data, 12);
    if channels == 0 || channels > 128 {
        return 0;
    }
    AVPROBE_SCORE_MAX_DIV_3
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let b0 = u32::from(avio_r8(io));
    let b1 = u32::from(avio_r8(io));
    let b2 = u32::from(avio_r8(io));
    let b3 = u32::from(avio_r8(io));
    (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
}

/// Xbox SDNS demuxer (`ff_sdns_demuxer`).
#[derive(Debug, Default)]
pub struct SdnsDemuxer;

impl SdnsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for SdnsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sdns"
    }

    fn long_name(&self) -> &'static str {
        "Xbox SDNS"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // avio_skip(pb, 8)
        let _ = io.avio_seek(8, 0);
        let st = ctx.new_stream();

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_XMA1;
        st.codecpar.sample_rate = avio_rb32(io) as i32;
        let channels = avio_rb32(io) as i32;
        if channels <= 0 || channels > 128 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(channels);
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = SDNS_BLOCK_ALIGN;

        // ff_alloc_extradata(): zero-filled, then the C fill loop.
        let extradata_size = 8 + 20 * ((channels + 1) / 2) as usize;
        let mut extradata = vec![0u8; extradata_size];
        // memset(par->extradata, 0, 28) is already covered by the zero fill.
        extradata[4] = ((channels + 1) / 2) as u8;
        let pairs = i32::from(extradata[4]);
        for i in 0..pairs {
            let idx = 8 + 20 * i as usize + 17;
            extradata[idx] = 2.min(channels - i * 2) as u8;
        }
        st.codecpar.extradata = extradata;

        st.time_base = set_pts_info(st.codecpar.sample_rate);
        let _ = io.avio_seek(SDNS_DATA_OFFSET, 0);

        ctx.format_name = "sdns".to_string();
        ctx.format_long_name = "Xbox SDNS".to_string();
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
        let mut pkt = av_get_packet(io, SDNS_BLOCK_ALIGN)?;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
