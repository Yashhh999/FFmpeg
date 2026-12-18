//! Sony PS3 XVAG demuxer - port of `libavformat/xvag.c`
//! (`ff_xvag_demuxer`, FFmpeg release/9.1).
//!
//! Header layout (endianness detected from the first offset word):
//!
//! ```text
//! [0..4)   "XVAG"
//! [4..8)   offset to the audio data (LE word; if the BE reading is
//!          smaller, the whole header is big-endian and the word is
//!          byte-swapped)
//! [8..32)  reserved
//! [32..36) "fmat"          (probe marker)
//! [36..40) codec id        0x1c = PSX ADPCM (else AVERROR_PATCHWELCOME)
//! [40..44) channels
//! [44..48) reserved
//! [48..52) duration        (samples)
//! [52..60) reserved
//! [60..64) sample rate
//! ...
//! [offset) audio data; a big-endian 0xFFFB marker switches the stream to MP3
//! ```
//!
//! Packets are plain `av_get_packet` reads of `block_align` bytes (16 *
//! channels for PSX ADPCM, 0x1000 for the MP3 branch). The demuxer sets no
//! packet timestamps or durations.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `FF_SANE_NB_CHANNELS` (libavcodec/internal.h).
const FF_SANE_NB_CHANNELS: i32 = 512;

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

/// `xvag_probe`: `"XVAG"` at 0 and `"fmat"` at 32.
///
/// The probe buffer is zero-padded upstream, so short inputs read as 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == b'X'
        && b(1) == b'V'
        && b(2) == b'A'
        && b(3) == b'G'
        && b(32) == b'f'
        && b(33) == b'm'
        && b(34) == b'a'
        && b(35) == b't'
    {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// Sony PS3 XVAG demuxer (`ff_xvag_demuxer`).
#[derive(Debug, Default)]
pub struct XvagDemuxer {
    /// `AVCodecParameters.block_align` of stream 0, cached for packets.
    block_align: i32,
}

impl XvagDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for XvagDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "xvag"
    }

    fn long_name(&self) -> &'static str {
        "Sony PS3 XVAG"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);

        // Upstream creates the stream before parsing anything.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        let mut offset = avio_rl32(io);
        let big_endian = offset > offset.swap_bytes();
        let codec;
        if big_endian {
            offset = offset.swap_bytes();
            avio_skip(io, 28);
            codec = avio_rb32(io);
            st.codecpar.ch_layout.nb_channels = avio_rb32(io) as i32;
            avio_skip(io, 4);
            st.duration = i64::from(avio_rb32(io));
            avio_skip(io, 8);
            st.codecpar.sample_rate = avio_rb32(io) as i32;
        } else {
            avio_skip(io, 28);
            codec = avio_rl32(io);
            st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
            avio_skip(io, 4);
            st.duration = i64::from(avio_rl32(io));
            avio_skip(io, 8);
            st.codecpar.sample_rate = avio_rl32(io) as i32;
        }
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if st.codecpar.ch_layout.nb_channels <= 0
            || st.codecpar.ch_layout.nb_channels > FF_SANE_NB_CHANNELS
        {
            return Err(AVERROR_INVALIDDATA);
        }

        match codec {
            0x1c => {
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
                st.codecpar.block_align = 16 * st.codecpar.ch_layout.nb_channels;
            }
            _ => {
                // avpriv_request_sample(s, "codec %X", codec);
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        let skip = i64::from(offset) - io.avio_tell();
        avio_skip(io, skip);

        if avio_rb16(io) == 0xFFFB {
            st.codecpar.codec_id = AV_CODEC_ID_MP3;
            st.codecpar.block_align = 0x1000;
            // Upstream sets ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL_RAW
            // here; this crate has no parser stage, so read_packet keeps
            // returning raw 0x1000-byte blocks (documented limit).
        }

        avio_skip(io, -2);
        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        self.block_align = st.codecpar.block_align;

        ctx.format_name = "xvag".to_string();
        ctx.format_long_name = "Sony PS3 XVAG".to_string();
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
