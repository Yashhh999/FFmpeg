//! Raw G.726 demuxer — port of `libavformat/g726.c` (`ff_g726_demuxer`
//! / `ff_g726le_demuxer`): options `code_size` (default 4) and
//! `sample_rate` (default 8000); packets are 1020-byte chunks
//! (`av_get_packet` size). Upstream leaves stream time_base unset;
//! find_stream_info ends up reporting 1/90000 — mirrored here.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

const PACKET_SIZE: usize = 1020;

#[derive(Debug)]
pub struct G726Demuxer {
    pub code_size: i32,
    pub sample_rate: i32,
    pub little_endian: bool,
    data: Vec<u8>,
    pos: usize,
    next_pts: i64,
    started: bool,
}

impl G726Demuxer {
    #[must_use]
    pub fn new(code_size: i32, sample_rate: i32, little_endian: bool) -> Self {
        Self {
            code_size: if (2..=5).contains(&code_size) {
                code_size
            } else {
                4
            },
            sample_rate: if sample_rate > 0 { sample_rate } else { 8000 },
            little_endian,
            data: Vec::new(),
            pos: 0,
            next_pts: 0,
            started: false,
        }
    }

    fn codec_id(&self) -> i32 {
        if self.little_endian {
            AV_CODEC_ID_ADPCM_G726LE
        } else {
            AV_CODEC_ID_ADPCM_G726
        }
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

impl Default for G726Demuxer {
    fn default() -> Self {
        Self::new(4, 8000, false)
    }
}

impl InputFormat for G726Demuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0 // raw g726 never probes (upstream: no read_probe)
    }

    fn name(&self) -> &'static str {
        if self.little_endian { "g726le" } else { "g726" }
    }

    fn long_name(&self) -> &'static str {
        if self.little_endian {
            "raw little-endian G.726 (\"right aligned\")"
        } else {
            "raw big-endian G.726 (\"left aligned\")"
        }
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let bit_rate = [16000i64, 24000, 32000, 40000][(self.code_size - 2) as usize];
        let total_samples = (self.data.len() as i64 * 8) / self.code_size as i64;
        let dur_tb = total_samples * 90000 / self.sample_rate.max(1) as i64;
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = self.codec_id();
            st.codecpar.sample_rate = self.sample_rate;
            st.codecpar.bits_per_coded_sample = self.code_size;
            st.codecpar.bit_rate = bit_rate;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.ch_layout.mask = 0x4;
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.time_base = AVRational::new(1, 90000);
            st.start_time = AV_NOPTS_VALUE;
            st.duration = dur_tb;
        }
        ctx.format_name = if self.little_endian {
            "g726le".to_string()
        } else {
            "g726".to_string()
        };
        ctx.format_long_name = self.long_name().to_string();
        ctx.start_time = AV_NOPTS_VALUE;
        ctx.duration = (total_samples as i128 * 1_000_000 / self.sample_rate.max(1) as i128) as i64;
        ctx.bit_rate = bit_rate;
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
        let end = (self.pos + PACKET_SIZE).min(self.data.len());
        let mut pkt = rustmpeg_util::AVPacket::new(&self.data[self.pos..end]);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        let samples = ((end - self.pos) as i64 * 8) / self.code_size as i64;
        pkt.duration = samples * 90000 / self.sample_rate.max(1) as i64;
        pkt.pos = self.pos as i64;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        if end >= self.data.len() && end - self.pos < PACKET_SIZE {
            // upstream marks the trailing short packet corrupt
            pkt.flags |= rustmpeg_util::pkt_flag::CORRUPT;
        }
        pkt.time_base = AVRational::new(1, 90000);
        let _ = ctx;
        self.next_pts += pkt.duration;
        self.pos = end;
        Ok(pkt)
    }
}

/// Raw G.726 muxer (passthrough, upstream `rawenc.c` ff_g726_muxer).
#[derive(Debug, Default)]
pub struct G726Muxer {
    started: bool,
    little_endian: bool,
}

impl G726Muxer {
    #[must_use]
    pub fn new(little_endian: bool) -> Self {
        Self {
            started: false,
            little_endian,
        }
    }
}

impl OutputFormat for G726Muxer {
    fn name(&self) -> &'static str {
        if self.little_endian { "g726le" } else { "g726" }
    }

    fn long_name(&self) -> &'static str {
        if self.little_endian {
            "raw little-endian G.726 (\"right-justified\")"
        } else {
            "raw big-endian G.726 (\"left-justified\")"
        }
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        let want = if self.little_endian {
            AV_CODEC_ID_ADPCM_G726LE
        } else {
            AV_CODEC_ID_ADPCM_G726
        };
        if st.codecpar.codec_id != want {
            return Err(-22);
        }
        self.started = true;
        ctx.format_name = self.name().to_string();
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
