//! FLAC container — port of `libavformat/flacdec.c` (demux) and the
//! `fLaC` header emission of `flacenc.c` used by the muxer.
//!
//! The muxer is a passthrough: `write_header` emits `fLaC` + a
//! STREAMINFO block built from the stream's codecpar (or the bare
//! 34-byte body in `extradata` when present), and packets are written
//! verbatim. Re-encoding (rather than copy) goes through
//! `rustmpeg-codecs-audio::FlacEncoder`, which writes its own header;
//! the CLI uses that path for `-c:a flac`.

#![forbid(unsafe_code)]

pub mod demux;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::AVPacket;

pub use demux::{frame_len, parse_streaminfo_body, FlacDemuxer, FlacStreamInfo};

#[derive(Debug, Default)]
pub struct FlacMuxer {
    started: bool,
}

impl FlacMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn streaminfo_body(par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Vec<u8> {
    if par.extradata.len() >= 34 {
        // strip optional "fLaC"+block header (42-byte upstream form)
        if par.extradata.len() >= 42 && &par.extradata[0..4] == b"fLaC" {
            return par.extradata[8..42].to_vec();
        }
        return par.extradata[..34].to_vec();
    }
    // synthesize from codecpar (min/max blocksize 4096, framesize 0, md5 0)
    let mut b = vec![0u8; 34];
    b[0..2].copy_from_slice(&4096u16.to_be_bytes());
    b[2..4].copy_from_slice(&4096u16.to_be_bytes());
    let sr = par.sample_rate.max(0) as u32;
    b[10] = (sr >> 12) as u8;
    b[11] = ((sr >> 4) & 0xFF) as u8;
    let chm1 = ((par.ch_layout.nb_channels.max(1) - 1) & 0x7) as u8;
    let bpsm1 = ((par.bits_per_raw_sample.max(1) - 1) & 0x1F) as u8;
    b[12] = (((sr & 0xF) as u8) << 4) | (chm1 << 1) | (bpsm1 >> 4);
    b[13] = (bpsm1 & 0xF) << 4;
    b
}

impl OutputFormat for FlacMuxer {
    fn name(&self) -> &'static str {
        "flac"
    }
    fn long_name(&self) -> &'static str {
        "raw FLAC"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        if st.codecpar.codec_id != AV_CODEC_ID_FLAC {
            return Err(-22);
        }
        let body = streaminfo_body(&st.codecpar);
        let mut head: Vec<u8> = Vec::with_capacity(42);
        head.extend_from_slice(b"fLaC");
        head.push(0x80); // last block | STREAMINFO
        head.extend_from_slice(&[0, 0, 34]);
        head.extend_from_slice(&body);
        io.avio_write(&head)?;
        self.started = true;
        ctx.format_name = "flac".to_string();
        Ok(())
    }

    fn write_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_SAMPLE_FMT_S16P;

    #[test]
    fn mux_header_roundtrip_probe() {
        let mut ctx = AVFormatContext::new("t.flac");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.bits_per_raw_sample = 16;
        st.codecpar.format = AV_SAMPLE_FMT_S16P;
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..4], b"fLaC");
        assert_eq!(FlacDemuxer::probe_bytes(b), 100);
        let info = parse_streaminfo_body(&b[8..42]).unwrap();
        assert_eq!((info.sample_rate, info.channels, info.bps), (44100, 2, 16));
    }
}
