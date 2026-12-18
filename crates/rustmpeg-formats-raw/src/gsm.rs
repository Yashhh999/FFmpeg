//! Raw GSM demuxer — port of `libavformat/gsmdec.c` (`ff_gsm_demuxer`).
//!
//! Frames are a fixed 33 bytes (GSM_BLOCK_SIZE) carrying 160 samples
//! (GSM_BLOCK_SAMPLES) at 8000 Hz, so the stream time base is
//! 160/8000 = 1/50. Each packet is exactly one frame:
//! `pos` = byte offset, `pts` = pos / 33, `duration` = 1.
//!
//! The `sample_rate` AVOption (default 8000, range 1..INT_MAX/33) only
//! feeds `codecpar->sample_rate` / `codecpar->bit_rate`; `avpriv_set_pts_info`
//! uses the hard-coded GSM_SAMPLE_RATE, so the time base stays 1/50.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

/// `GSM_BLOCK_SIZE` (bytes per frame).
const GSM_BLOCK_SIZE: usize = 33;
/// `GSM_BLOCK_SAMPLES` (samples per frame).
const GSM_BLOCK_SAMPLES: i64 = 160;
/// `GSM_SAMPLE_RATE` (Hz, also used for the time base).
const GSM_SAMPLE_RATE: i32 = 8000;
/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `gsm_probe`: count frames whose first nibble is 0xd0 (`MS GSM` LARc
/// prefix); win only when `valid >> 5 > invalid`.
///
/// Note the pointer loop is `b < p->buf + p->buf_size - 32`, i.e. a block is
/// checked only when 33 bytes fit (`i + 32 < len`).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut valid = 0i32;
    let mut invalid = 0i32;
    let mut i = 0usize;
    while i + 32 < data.len() {
        if data[i] & 0xf0 == 0xd0 {
            valid += 1;
        } else {
            invalid += 1;
        }
        i += GSM_BLOCK_SIZE;
    }
    if valid >> 5 > invalid {
        AVPROBE_SCORE_EXTENSION + 1
    } else {
        0
    }
}

/// Raw GSM demuxer (`ff_gsm_demuxer`).
#[derive(Debug)]
pub struct GsmDemuxer {
    /// `sample_rate` AVOption; does not change the stream time base.
    pub sample_rate: i32,
}

impl GsmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sample_rate: GSM_SAMPLE_RATE,
        }
    }

    /// Set the `sample_rate` option, clamped to the upstream AVOption range
    /// `1..INT_MAX / GSM_BLOCK_SIZE`.
    #[must_use]
    pub fn with_sample_rate(sample_rate: i32) -> Self {
        Self {
            sample_rate: sample_rate.clamp(1, i32::MAX / GSM_BLOCK_SIZE as i32),
        }
    }
}

impl Default for GsmDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for GsmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "gsm"
    }

    fn long_name(&self) -> &'static str {
        "raw GSM"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_GSM;
        // AV_CHANNEL_LAYOUT_MONO
        st.codecpar.ch_layout = ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        };
        st.codecpar.sample_rate = self.sample_rate;
        // int arithmetic upstream: ((33 * 8) * sample_rate) / 160, wrapping
        // like C for sample rates near the option maximum.
        let bit_rate = (GSM_BLOCK_SIZE as i32)
            .wrapping_mul(8)
            .wrapping_mul(self.sample_rate)
            / GSM_BLOCK_SAMPLES as i32;
        st.codecpar.bit_rate = i64::from(bit_rate);
        // avpriv_set_pts_info(st, 64, GSM_BLOCK_SAMPLES, GSM_SAMPLE_RATE)
        let (num, den, _exact) = av_reduce(
            GSM_BLOCK_SAMPLES,
            i64::from(GSM_SAMPLE_RATE),
            i64::from(i32::MAX),
        );
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }
        ctx.format_name = "gsm".to_string();
        ctx.format_long_name = "raw GSM".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        let mut data = [0u8; GSM_BLOCK_SIZE];
        let mut size = 0usize;
        while size < GSM_BLOCK_SIZE {
            match io.avio_read(&mut data[size..]) {
                Ok(0) => break,
                Ok(n) => size += n,
                Err(e) => return Err(e),
            }
        }
        if size < GSM_BLOCK_SIZE {
            // av_get_packet() returns AVERROR_EOF when nothing was read and
            // the partial size otherwise; gsm_read_packet maps both.
            return Err(if size == 0 {
                AVERROR_EOF
            } else {
                AVERROR_INVALIDDATA
            });
        }
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.duration = 1;
        pkt.pts = pos / GSM_BLOCK_SIZE as i64;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
