//! Raw Shorten demuxer — port of `libavformat/shortendec.c`:
//! probe parses "ajkg" + version + ftype/channels/blocksize via
//! shorten Golomb codes; packets are raw 1024-byte chunks
//! (`ff_raw_read_partial_packet`).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

fn get_ur_golomb_shorten(gb: &mut GetBitContext, k: i32) -> u32 {
    let mut i = 0u32;
    while gb.bits_left() > 0 && gb.get_bits1() == 0 {
        i += 1;
    }
    let buf = if k > 0 { gb.get_bits(k) } else { 0 };
    buf.wrapping_add(i << k)
}

/// Probe mirroring `shn_probe` (score = AVPROBE_SCORE_EXTENSION + 1 = 51).
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 5 || &data[0..4] != b"ajkg" {
        return 0;
    }
    let version = data[4];
    let mut gb = GetBitContext::init_get_bits(&data[5..]);
    let (internal_ftype, channels, blocksize) = if version == 0 {
        let ft = get_ur_golomb_shorten(&mut gb, 4);
        let ch = get_ur_golomb_shorten(&mut gb, 0);
        (ft, ch, 256u32)
    } else {
        let k = get_ur_golomb_shorten(&mut gb, 2);
        if k > 31 {
            return 0;
        }
        let ft = get_ur_golomb_shorten(&mut gb, k as i32);
        let k2 = get_ur_golomb_shorten(&mut gb, 2);
        if k2 > 31 {
            return 0;
        }
        let ch = get_ur_golomb_shorten(&mut gb, k2 as i32);
        let k3 = get_ur_golomb_shorten(&mut gb, 2);
        if k3 > 31 {
            return 0;
        }
        let bs = get_ur_golomb_shorten(&mut gb, k3 as i32);
        (ft, ch, bs)
    };
    if internal_ftype != 2 && internal_ftype != 3 && internal_ftype != 5 {
        return 0;
    }
    if !(1..=8).contains(&channels) {
        return 0;
    }
    if blocksize == 0 || blocksize > 65535 {
        return 0;
    }
    51
}

#[derive(Debug, Default)]
pub struct ShortenDemuxer {
    data: Vec<u8>,
    pos: usize,
    started: bool,
}

impl ShortenDemuxer {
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

impl InputFormat for ShortenDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "shn"
    }

    fn long_name(&self) -> &'static str {
        "raw Shorten"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.len() < 5 || &self.data[0..4] != b"ajkg" {
            return Err(AVERROR_INVALIDDATA);
        }
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_SHORTEN;
        st.time_base = rustmpeg_util::AVRational::new(1, 90000);
        st.start_time = 0;
        ctx.format_name = "shn".to_string();
        ctx.format_long_name = "raw Shorten".to_string();
        ctx.start_time = 0;
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started || self.pos >= self.data.len() {
            return Err(AVERROR_EOF);
        }
        let end = (self.pos + 1024).min(self.data.len());
        let mut pkt = AVPacket::new(&self.data[self.pos..end]);
        pkt.stream_index = 0;
        pkt.pts = rustmpeg_util::AV_NOPTS_VALUE;
        pkt.dts = rustmpeg_util::AV_NOPTS_VALUE;
        pkt.duration = rustmpeg_util::AV_NOPTS_VALUE;
        pkt.pos = self.pos as i64;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        self.pos = end;
        Ok(pkt)
    }
}

#[derive(Debug, Default)]
pub struct ShortenMuxer {
    started: bool,
}

impl ShortenMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for ShortenMuxer {
    fn name(&self) -> &'static str {
        "shn"
    }

    fn long_name(&self) -> &'static str {
        "raw Shorten"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        if st.codecpar.codec_id != AV_CODEC_ID_SHORTEN {
            return Err(-22);
        }
        self.started = true;
        ctx.format_name = "shn".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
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
