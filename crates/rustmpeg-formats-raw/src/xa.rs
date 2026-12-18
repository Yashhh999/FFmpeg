//! Maxis XA (.xa) demuxer - port of `libavformat/xa.c` (`ff_xa_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header (little-endian):
//!
//! ```text
//! [0..4)   "XA\0\0" / "XAI\0" / "XAJ\0"
//! [4..8)   output data size in bytes (packet-count limit, not a byte limit)
//! [8..10)  tag
//! [10..12) channel count
//! [12..16) sample rate
//! [16..20) average byte rate
//! [20..22) block align
//! [22..24) bits per sample
//! ```
//!
//! Packets are `15 * channels` bytes of `ADPCM_EA_MAXIS_XA` with a fixed
//! `duration` of 28 samples. There is no XA muxer in FFmpeg 9.1, so fixtures
//! are crafted from the header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `MKTAG('X','A',0,0)`.
const XA00_TAG: u32 = u32::from_le_bytes([b'X', b'A', 0, 0]);
/// `MKTAG('X','A','I',0)`.
const XAI0_TAG: u32 = u32::from_le_bytes([b'X', b'A', b'I', 0]);
/// `MKTAG('X','A','J',0)`.
const XAJ0_TAG: u32 = u32::from_le_bytes([b'X', b'A', b'J', 0]);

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

/// `av_clip` for the `[0, INT_MAX]` range.
fn clip_int_max(v: i64) -> i32 {
    v.clamp(0, i64::from(i32::MAX)) as i32
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 1/90000 (`avformat_new_stream`) when the reduction is not a
/// valid rational. `den` is an unsigned int in the C prototype.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: i32, den: i32) {
    st.time_base = AVRational::new(1, 90000);
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den as u32), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `xa_probe`: known tag, 1..=8 channels, 1..=192000 Hz, 4..=32 bits.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 24 {
        return 0;
    }
    let rl16 = |off: usize| u32::from(data[off]) | (u32::from(data[off + 1]) << 8);
    let rl32 = |off: usize| {
        u32::from(data[off])
            | (u32::from(data[off + 1]) << 8)
            | (u32::from(data[off + 2]) << 16)
            | (u32::from(data[off + 3]) << 24)
    };
    match rl32(0) {
        XA00_TAG | XAI0_TAG | XAJ0_TAG => {}
        _ => return 0,
    }
    let channels = rl16(10);
    let srate = rl32(12);
    let bits_per_sample = rl16(22);
    if channels == 0
        || channels > 8
        || srate == 0
        || srate > 192000
        || bits_per_sample < 4
        || bits_per_sample > 32
    {
        return 0;
    }
    50 // AVPROBE_SCORE_EXTENSION
}

/// Maxis XA demuxer.
#[derive(Debug, Default)]
pub struct XaDemuxer {
    out_size: u32,
    sent_bytes: u32,
}

impl XaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for XaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "xa"
    }

    fn long_name(&self) -> &'static str {
        "Maxis XA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_EA_MAXIS_XA;

        avio_skip(io, 4); // XA ID
        self.out_size = avio_rl32(io);
        avio_skip(io, 2); // tag
        st.codecpar.ch_layout.nb_channels = avio_rl16(io) as i32;
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        avio_skip(io, 4); // average byte rate
        avio_skip(io, 2); // block align
        avio_skip(io, 2); // bits per sample

        if st.codecpar.ch_layout.nb_channels == 0 || st.codecpar.sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.bit_rate = i64::from(clip_int_max(
            15 * i64::from(st.codecpar.ch_layout.nb_channels)
                * 8
                * i64::from(st.codecpar.sample_rate)
                / 28,
        ));
        set_pts_info(st, 1, st.codecpar.sample_rate);
        st.start_time = 0;

        ctx.format_name = "xa".to_string();
        ctx.format_long_name = "Maxis XA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.sent_bytes >= self.out_size {
            return Err(AVERROR_EOF);
        }
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        let packet_size = 15u32 * channels as u32;

        let mut pkt = av_get_packet(io, packet_size as i32)?;
        pkt.stream_index = 0;
        self.sent_bytes = self.sent_bytes.wrapping_add(packet_size);
        pkt.duration = 28;
        pkt.time_base = st.time_base;
        Ok(pkt)
    }
}
