//! DFPWM1a raw demuxer - port of `libavformat/dfpwmdec.c`
//! (`ff_dfpwm_demuxer`, FFmpeg release/9.1).
//!
//! Raw 1-bit DFPWM audio with no file header. The demuxer exposes a single
//! mono 48 kHz stream by default (the `sample_rate` / `ch_layout` options)
//! and reads packets through the shared PCM demuxer helpers.
//!
//! There is no DFPWM muxer in FFmpeg 9.1, so fixtures are crafted by hand
//! and checked against ffprobe 9.1 with `-f dfpwm`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVPacket, AVRational};

use crate::pcm::{pcm_read_packet, pcm_read_seek, PcmState};

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n as i32, d as i32)
    } else {
        AVRational::new(0, 1)
    }
}

/// DFPWM demuxer (`ff_dfpwm_demuxer`).
///
/// The two fields mirror the upstream AVOptions (`sample_rate` defaults to
/// 48000, `ch_layout` to mono).
#[derive(Debug)]
pub struct DfpwmDemuxer {
    pub sample_rate: i32,
    pub ch_layout: ChannelLayout,
    state: PcmState,
}

impl DfpwmDemuxer {
    #[must_use]
    pub fn new(sample_rate: i32, ch_layout: ChannelLayout) -> Self {
        Self {
            sample_rate,
            ch_layout,
            state: PcmState::default(),
        }
    }
}

impl Default for DfpwmDemuxer {
    fn default() -> Self {
        Self::new(
            48000,
            ChannelLayout {
                mask: 0x4, // AV_CH_LAYOUT_MONO
                nb_channels: 1,
            },
        )
    }
}

impl InputFormat for DfpwmDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0 // raw demuxer: no read_probe
    }

    fn name(&self) -> &'static str {
        "dfpwm"
    }

    fn long_name(&self) -> &'static str {
        "raw DFPWM1a"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_DFPWM;
        st.codecpar.sample_rate = self.sample_rate;
        st.codecpar.ch_layout = self.ch_layout;
        st.codecpar.bits_per_coded_sample = 1;
        st.codecpar.block_align = 1;
        st.time_base = set_pts_info(1, i64::from(self.sample_rate));
        self.state = PcmState::default();
        ctx.format_name = "dfpwm".to_string();
        ctx.format_long_name = "raw DFPWM1a".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}
