//! iLBC storage demuxer and muxer - port of `libavformat/ilbc.c`
//! (`ff_ilbc_demuxer` / `ff_ilbc_muxer`), FFmpeg release/9.1.
//!
//! The file is a 9-byte ASCII header followed by raw iLBC frames:
//!
//! ```text
//! "#!iLBC20\n"  mode 20: block_align 38, bit_rate 15200, 160 samples/frame
//! "#!iLBC30\n"  mode 30: block_align 50, bit_rate 13333, 240 samples/frame
//! ```
//!
//! The stream is mono 8000 Hz `ILBC`, `start_time = 0`, time base 1/8000.
//! Packets are `av_get_packet(block_align)`; a short final frame is reported
//! as `AVERROR_INVALIDDATA` (the demuxer drops it). The muxer writes the
//! header selected by `block_align` and then the raw packet bytes.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `mode20_header` ("#!iLBC20\n").
pub const MODE20_HEADER: &[u8; 9] = b"#!iLBC20\n";
/// `mode30_header` ("#!iLBC30\n").
pub const MODE30_HEADER: &[u8; 9] = b"#!iLBC30\n";

/// `AV_CHANNEL_LAYOUT_MONO` mask.
const CH_LAYOUT_MONO: u64 = 0x4;

/// `ffio_read_size`: fill the buffer completely or fail with INVALIDDATA.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// iLBC storage demuxer (`ff_ilbc_demuxer`).
#[derive(Debug, Default)]
pub struct IlbcDemuxer;

impl IlbcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for IlbcDemuxer {
    /// `ilbc_probe`: only the first six bytes ("#!iLBC") are checked.
    fn probe(&self, data: &[u8]) -> i32 {
        let hdr = &MODE20_HEADER[..6];
        for (i, &want) in hdr.iter().enumerate() {
            if data.get(i).copied().unwrap_or(0) != want {
                return 0;
            }
        }
        100
    }

    fn name(&self) -> &'static str {
        "ilbc"
    }

    fn long_name(&self) -> &'static str {
        "iLBC storage"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut header = [0u8; 9];
        ffio_read_size(io, &mut header)?;

        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_ILBC;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.ch_layout.mask = CH_LAYOUT_MONO;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.start_time = 0;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);
        if header == *MODE20_HEADER {
            st.codecpar.block_align = 38;
            st.codecpar.bit_rate = 15200;
        } else if header == *MODE30_HEADER {
            st.codecpar.block_align = 50;
            st.codecpar.bit_rate = 13333;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.format_name = "ilbc".to_string();
        ctx.format_long_name = "iLBC storage".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22); // AVERROR(EINVAL)
        };
        let block_align = st.codecpar.block_align;
        let mut pkt = av_get_packet(io, block_align)?;
        if pkt.size() != block_align as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt.stream_index = 0;
        pkt.duration = if block_align == 38 { 160 } else { 240 };
        pkt.time_base = st.time_base;
        Ok(pkt)
    }
}

/// iLBC storage muxer (`ff_ilbc_muxer`).
#[derive(Debug, Default)]
pub struct IlbcMuxer;

impl IlbcMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for IlbcMuxer {
    fn name(&self) -> &'static str {
        "ilbc"
    }

    fn long_name(&self) -> &'static str {
        "iLBC storage"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22); // AVERROR(EINVAL)
        };
        let header: &[u8] = match st.codecpar.block_align {
            50 => MODE30_HEADER,
            38 => MODE20_HEADER,
            _ => return Err(-22), // AVERROR(EINVAL): "Unsupported mode"
        };
        let n = io.avio_write(header)?;
        if n == header.len() {
            Ok(())
        } else {
            Err(-5)
        }
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet.
        let n = io.avio_write(pkt.data())?;
        if n == pkt.data().len() {
            Ok(())
        } else {
            Err(-5)
        }
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}
