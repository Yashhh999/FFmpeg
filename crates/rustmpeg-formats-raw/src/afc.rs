//! AFC demuxer - port of `libavformat/afc.c` (`ff_afc_demuxer`), FFmpeg
//! release/9.1.
//!
//! Header (32 bytes):
//!
//! ```text
//! [0..4)   data end offset (relative to byte 32)
//! [4..8)   stream duration in samples
//! [8..10)  sample rate
//! [10..32) skipped
//! ```
//!
//! One stereo stream of ADPCM_AFC with a one-byte extradata value
//! `8 * channels`. Packets are `av_get_packet` reads of at most 18 * 128
//! bytes, limited by the data end offset.
//!
//! There is no `read_probe` in upstream (detection is by extension), so
//! [`AfcDemuxer::probe`] scores 0.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `AV_CHANNEL_LAYOUT_STEREO` mask (FL|FR).
pub const CH_LAYOUT_STEREO: u64 = 0x3;

/// `afc_read_header`'s fixed extradata byte: `8 * channels`.
pub const AFC_EXTRADATA: u8 = 8 * 2;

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

/// AFC demuxer (`ff_afc_demuxer`).
#[derive(Debug, Default)]
pub struct AfcDemuxer {
    /// `AFCDemuxContext.data_end`.
    data_end: i64,
}

impl AfcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for AfcDemuxer {
    /// Upstream has no `read_probe` for afc.
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "afc"
    }

    fn long_name(&self) -> &'static str {
        "AFC"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_AFC;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.ch_layout.mask = CH_LAYOUT_STEREO;

        st.codecpar.extradata = vec![AFC_EXTRADATA];

        self.data_end = i64::from(avio_rb32(io)) + 32;
        st.duration = i64::from(avio_rb32(io));
        st.codecpar.sample_rate = avio_rb16(io) as i32;
        avio_skip(io, 22);
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "afc".to_string();
        ctx.format_long_name = "AFC".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut size = self.data_end - io.avio_tell();
        size = size.min(18 * 128);
        if size <= 0 {
            return Err(AVERROR_EOF);
        }
        let mut pkt = av_get_packet(io, size as i32)?;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
