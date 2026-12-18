//! Raw G.722 demuxer — port of `libavformat/g722.c`:
//! fixed 16 kHz mono, bits_per_coded_sample=4, packets are raw
//! 1024-byte chunks (`ff_raw_read_partial_packet` default size).
//! Stream time_base ends up 1/16000 via pts info (64,1,16000).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

const RAW_PACKET_SIZE: usize = 1024;

#[derive(Debug, Default)]
pub struct G722Demuxer {
    data: Vec<u8>,
    pos: usize,
    next_pts: i64,
    started: bool,
}

impl G722Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.data.extend_from_slice(&buf[..n]);
                    if n < buf.len() {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl InputFormat for G722Demuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "g722"
    }

    fn long_name(&self) -> &'static str {
        "raw G.722"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let total_samples = (self.data.len() as i64) * 2;
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_ADPCM_G722;
            st.codecpar.sample_rate = 16000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.ch_layout.mask = 0x4;
            st.codecpar.bits_per_coded_sample = 4;
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.codecpar.bit_rate = 64000;
            st.time_base = AVRational::new(1, 16000);
            st.start_time = AV_NOPTS_VALUE;
            st.duration = total_samples;
        }
        ctx.format_name = "g722".to_string();
        ctx.format_long_name = "raw G.722".to_string();
        ctx.start_time = AV_NOPTS_VALUE;
        ctx.duration = (total_samples as i128 * 1_000_000 / 16000) as i64;
        ctx.bit_rate = 64000;
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<rustmpeg_util::AVPacket, i32> {
        if !self.started || self.pos >= self.data.len() {
            return Err(AVERROR_EOF);
        }
        let end = (self.pos + RAW_PACKET_SIZE).min(self.data.len());
        let mut pkt =
            rustmpeg_util::AVPacket::new(&self.data[self.pos..self.pos + (end - self.pos)]);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = ((end - self.pos) * 2) as i64;
        pkt.pos = self.pos as i64;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        self.next_pts += pkt.duration;
        self.pos = end;
        Ok(pkt)
    }
}

#[derive(Debug, Default)]
pub struct G722Muxer {
    started: bool,
}

impl G722Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for G722Muxer {
    fn name(&self) -> &'static str {
        "g722"
    }

    fn long_name(&self) -> &'static str {
        "raw G.722"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        if st.codecpar.codec_id != AV_CODEC_ID_ADPCM_G722 {
            return Err(-22);
        }
        self.started = true;
        ctx.format_name = "g722".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &rustmpeg_util::AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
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
