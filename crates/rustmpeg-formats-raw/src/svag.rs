//! Konami PS2 SVAG demuxer - port of `libavformat/svag.c`
//! (`ff_svag_demuxer`, FFmpeg release/9.1).
//!
//! Header layout (little-endian words):
//!
//! ```text
//! [0..4)   "Svag"
//! [4..8)   size       total data size (drives duration)
//! [8..12)  sample rate
//! [12..16) channels   (1..=8 accepted)
//! [16..20) align      per-channel block size
//! [20..0x800) padding, skipped
//! ```
//!
//! `duration = size / (16 * channels) * 28` (samples, unsigned 32-bit
//! arithmetic upstream) and packets are plain `av_get_packet` reads of
//! `align * channels` bytes starting at 0x800. The demuxer sets no packet
//! timestamps or durations; pts/duration in ffprobe output come from
//! `compute_pkt_fields()` in demux.c.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVPacket, AVRational, AVERROR_INVALIDDATA};

use crate::pcm::av_get_packet;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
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

/// `svag_probe`: the first four bytes are `"Svag"`.
///
/// The probe buffer is zero-padded upstream, so short inputs read as 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == b'S' && b(1) == b'v' && b(2) == b'a' && b(3) == b'g' {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// Konami PS2 SVAG demuxer (`ff_svag_demuxer`).
#[derive(Debug, Default)]
pub struct SvagDemuxer {
    /// `AVCodecParameters.block_align` of stream 0, cached for packets.
    block_align: i32,
}

impl SvagDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for SvagDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "svag"
    }

    fn long_name(&self) -> &'static str {
        "Konami PS2 SVAG"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);

        // Upstream creates the stream before parsing anything.
        let st = ctx.new_stream();

        let size = avio_rl32(io);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
        let channels = st.codecpar.ch_layout.nb_channels;
        if channels <= 0 || channels > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        // unsigned size / (16 * channels) * 28, then widened to int64_t.
        st.duration = i64::from(size / (16 * channels as u32) * 28);
        let align = avio_rl32(io);
        // `align` is unsigned upstream: align <= 0 only catches 0, and the
        // upper bound is compared after converting INT_MAX/channels to
        // unsigned.
        if align == 0 || align > (i32::MAX / channels) as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = (align * channels as u32) as i32;
        let skip = 0x800 - io.avio_tell();
        avio_skip(io, skip);
        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        self.block_align = st.codecpar.block_align;

        ctx.format_name = "svag".to_string();
        ctx.format_long_name = "Konami PS2 SVAG".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, self.block_align)?;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
