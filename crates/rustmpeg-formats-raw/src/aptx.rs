//! Raw aptX / aptX HD demuxers and muxers - port of
//! `libavformat/aptxdec.c` (`ff_aptx_demuxer`, `ff_aptx_hd_demuxer`) and the
//! passthrough muxers from `libavformat/rawenc.c` (`ff_aptx_muxer`,
//! `ff_aptx_hd_muxer`), FFmpeg release/9.1.
//!
//! Both demuxers are headerless: one audio stream is created with
//! `sample_rate` (AVOption, default 48000), stereo, `AV_SAMPLE_FMT_S32P`,
//! `start_time` 0 and the codec-specific block size (4 bytes for aptX,
//! 6 for aptX HD). Upstream does not call `avpriv_set_pts_info`, so the
//! stream keeps the 1/90000 default of `avformat_new_stream`.
//!
//! Packets are 1024-byte (aptX) / 1536-byte (aptX HD) chunks read with
//! `av_get_packet`. A packet whose size is a multiple of the block size has
//! its corrupt flag cleared; a short tail keeps it. The muxers write the
//! packet payloads verbatim (no header, no trailer).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AV_SAMPLE_FMT_S32P, AVPacket, AVRational, pkt_flag};

use crate::pcm::av_get_packet;

/// `APTX_BLOCK_SIZE`.
pub const APTX_BLOCK_SIZE: i32 = 4;
/// `APTX_PACKET_SIZE` (256 * block size).
pub const APTX_PACKET_SIZE: i32 = 256 * APTX_BLOCK_SIZE;
/// `APTX_HD_BLOCK_SIZE`.
pub const APTX_HD_BLOCK_SIZE: i32 = 6;
/// `APTX_HD_PACKET_SIZE` (256 * block size).
pub const APTX_HD_PACKET_SIZE: i32 = 256 * APTX_HD_BLOCK_SIZE;
/// `sample_rate` AVOption default (aptxdec.c).
pub const APTX_DEFAULT_SAMPLE_RATE: i32 = 48000;
/// `1/90000`: the time base every new input stream gets upstream.
const DEFAULT_TIME_BASE: AVRational = AVRational { num: 1, den: 90000 };

/// Which of the two raw codecs a demuxer/muxer instance handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AptxKind {
    Aptx,
    AptxHd,
}

/// Raw aptX / aptX HD demuxer (`ff_aptx_demuxer` / `ff_aptx_hd_demuxer`).
#[derive(Debug, Clone, Copy)]
pub struct AptxDemuxer {
    kind: AptxKind,
    /// `sample_rate` AVOption (default 48000, range 0..INT_MAX).
    pub sample_rate: i32,
}

impl AptxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            kind: AptxKind::Aptx,
            sample_rate: APTX_DEFAULT_SAMPLE_RATE,
        }
    }

    #[must_use]
    pub fn hd() -> Self {
        Self {
            kind: AptxKind::AptxHd,
            sample_rate: APTX_DEFAULT_SAMPLE_RATE,
        }
    }

    /// Set the `sample_rate` option, clamped to the upstream AVOption range
    /// `0..INT_MAX`.
    #[must_use]
    pub fn with_sample_rate(mut self, sample_rate: i32) -> Self {
        self.sample_rate = sample_rate.clamp(0, i32::MAX);
        self
    }

    #[must_use]
    pub fn kind(&self) -> AptxKind {
        self.kind
    }

    fn block_size(&self) -> i32 {
        match self.kind {
            AptxKind::Aptx => APTX_BLOCK_SIZE,
            AptxKind::AptxHd => APTX_HD_BLOCK_SIZE,
        }
    }

    fn packet_size(&self) -> i32 {
        match self.kind {
            AptxKind::Aptx => APTX_PACKET_SIZE,
            AptxKind::AptxHd => APTX_HD_PACKET_SIZE,
        }
    }

    fn codec_id(&self) -> i32 {
        match self.kind {
            AptxKind::Aptx => AV_CODEC_ID_APTX,
            AptxKind::AptxHd => AV_CODEC_ID_APTX_HD,
        }
    }

    fn bits_per_coded_sample(&self) -> i32 {
        match self.kind {
            AptxKind::Aptx => 4,
            AptxKind::AptxHd => 6,
        }
    }

    fn fmt_name(&self) -> &'static str {
        match self.kind {
            AptxKind::Aptx => "aptx",
            AptxKind::AptxHd => "aptx_hd",
        }
    }

    fn fmt_long_name(&self) -> &'static str {
        match self.kind {
            AptxKind::Aptx => "raw aptX",
            AptxKind::AptxHd => "raw aptX HD",
        }
    }
}

impl Default for AptxDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for AptxDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0 // raw aptx never probes (upstream has no read_probe)
    }

    fn name(&self) -> &'static str {
        self.fmt_name()
    }

    fn long_name(&self) -> &'static str {
        self.fmt_long_name()
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // aptx_read_header_common
        {
            let st = ctx.new_stream();
            st.time_base = DEFAULT_TIME_BASE;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.format = AV_SAMPLE_FMT_S32P;
            st.codecpar.ch_layout.nb_channels = 2;
            st.codecpar.sample_rate = self.sample_rate;
            st.start_time = 0;
            st.codecpar.codec_id = self.codec_id();
            st.codecpar.bits_per_coded_sample = self.bits_per_coded_sample();
            st.codecpar.block_align = self.block_size();
        }
        ctx.format_name = self.fmt_name().to_string();
        ctx.format_long_name = self.fmt_long_name().to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, self.packet_size())?;
        if pkt.size() as i32 % self.block_size() == 0 {
            pkt.flags &= !pkt_flag::CORRUPT;
        }
        // Local harness convention: packets carry the stream time base.
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

/// Raw aptX / aptX HD muxer (`ff_aptx_muxer` / `ff_aptx_hd_muxer`): packets
/// are written verbatim.
#[derive(Debug, Clone, Copy)]
pub struct AptxMuxer {
    kind: AptxKind,
}

impl AptxMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            kind: AptxKind::Aptx,
        }
    }

    #[must_use]
    pub fn hd() -> Self {
        Self {
            kind: AptxKind::AptxHd,
        }
    }

    #[must_use]
    pub fn kind(&self) -> AptxKind {
        self.kind
    }

    fn fmt_name(&self) -> &'static str {
        match self.kind {
            AptxKind::Aptx => "aptx",
            AptxKind::AptxHd => "aptx_hd",
        }
    }

    fn fmt_long_name(&self) -> &'static str {
        match self.kind {
            AptxKind::Aptx => "raw aptX (Audio Processing Technology for Bluetooth)",
            AptxKind::AptxHd => "raw aptX HD (Audio Processing Technology for Bluetooth)",
        }
    }
}

impl Default for AptxMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputFormat for AptxMuxer {
    fn name(&self) -> &'static str {
        self.fmt_name()
    }

    fn long_name(&self) -> &'static str {
        self.fmt_long_name()
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        ctx.format_name = self.fmt_name().to_string();
        ctx.format_long_name = self.fmt_long_name().to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}
