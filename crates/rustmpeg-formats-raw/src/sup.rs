//! HDMV PGS subtitle SUP demuxer and muxer - port of
//! `libavformat/supdec.c` (`ff_sup_demuxer`) and `libavformat/supenc.c`
//! (`ff_sup_muxer`), FFmpeg release/9.1.
//!
//! Every PGS segment is stored as a 13-byte header plus payload:
//!
//! ```text
//! "PG"        magic (0x5047, big endian)
//! u32be       pts (90 kHz)
//! u32be       dts (0 = unset -> AV_NOPTS_VALUE on demux)
//! u8          segment type
//! u16be       payload length
//! payload
//! ```
//!
//! The demuxer returns one packet per segment (type + length + payload); the
//! muxer splits a packet holding several concatenated segments (the mkvmerge
//! layout) and writes one header per segment.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
};

use crate::muxio::{wb16, wb32};
use crate::pcm::{av_append_packet, av_get_packet};

/// `SUP_PGS_MAGIC` ("PG", big endian).
pub const SUP_PGS_MAGIC: u16 = 0x5047;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    (avio_rb16(io) << 16) | avio_rb16(io)
}

/// `AV_RB16`.
fn rb16(data: &[u8], off: usize) -> u16 {
    (u16::from(data.get(off).copied().unwrap_or(0)) << 8)
        | u16::from(data.get(off + 1).copied().unwrap_or(0))
}

/// `sup_probe` (supdec.c).
///
/// `AVPROBE_SCORE_RETRY = AVPROBE_SCORE_MAX / 4 = 25`,
/// `AVPROBE_SCORE_EXTENSION = 50`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut off = 0usize;
    let mut nb_packets = 0;
    while nb_packets < 10 {
        if data.len() - off < 13 {
            break;
        }
        if rb16(data, off) != SUP_PGS_MAGIC {
            return 0;
        }
        let full_packet_size = usize::from(rb16(data, off + 11)) + 13;
        if data.len() - off < full_packet_size {
            break;
        }
        off += full_packet_size;
        nb_packets += 1;
    }
    if nb_packets == 0 {
        return 0;
    }
    if nb_packets < 2 {
        return 25 / 2; // AVPROBE_SCORE_RETRY / 2
    }
    if nb_packets < 4 {
        return 25; // AVPROBE_SCORE_RETRY
    }
    if nb_packets < 10 {
        return 50; // AVPROBE_SCORE_EXTENSION
    }
    100 // AVPROBE_SCORE_MAX
}

/// SUP demuxer (`ff_sup_demuxer`).
#[derive(Debug, Default)]
pub struct SupDemuxer;

impl SupDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for SupDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sup"
    }

    fn long_name(&self) -> &'static str {
        "raw HDMV Presentation Graphic Stream subtitles"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_HDMV_PGS_SUBTITLE;
        st.time_base = AVRational::new(1, 90000);
        ctx.format_name = "sup".to_string();
        ctx.format_long_name = "raw HDMV Presentation Graphic Stream subtitles".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();

        if avio_rb16(io) != u32::from(SUP_PGS_MAGIC) {
            return Err(if io.avio_eof() {
                AVERROR_EOF
            } else {
                AVERROR_INVALIDDATA
            });
        }
        let pts = i64::from(avio_rb32(io));
        let dts = i64::from(avio_rb32(io));

        let mut pkt = av_get_packet(io, 3)?;

        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        pkt.pos = pos;
        pkt.pts = pts;
        // Many files have DTS set to 0 for all packets, so assume 0 means unset.
        pkt.dts = if dts != 0 { dts } else { AV_NOPTS_VALUE };

        if pkt.size() >= 3 {
            // The full packet size is stored as part of the packet.
            let len = i32::from(rb16(pkt.data(), 1));
            av_append_packet(io, &mut pkt, len)?;
        }

        Ok(pkt)
    }
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

/// SUP muxer (`ff_sup_muxer`).
#[derive(Debug, Default)]
pub struct SupMuxer;

impl SupMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for SupMuxer {
    fn name(&self) -> &'static str {
        "sup"
    }

    fn long_name(&self) -> &'static str {
        "raw HDMV Presentation Graphic Stream subtitles"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // sup_init: avpriv_set_pts_info(streams[0], 32, 1, 90000).
        let Some(st) = ctx.streams.first_mut() else {
            // Upstream dereferences streams[0]; mux_init fails first.
            return Err(AVERROR_INVALIDDATA);
        };
        let (num, den, _exact) = rustmpeg_util::av_reduce(1, 90000, i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let data = pkt.data();
        let mut off = 0usize;
        let mut size = data.len();
        // uint32_t pts = pkt->pts; truncates AV_NOPTS_VALUE to 0 anyway, but
        // the C code checks explicitly.
        let pts = if pkt.pts != AV_NOPTS_VALUE {
            pkt.pts as u32
        } else {
            0
        };
        let dts = if pkt.dts != AV_NOPTS_VALUE {
            pkt.dts as u32
        } else {
            0
        };

        // Split frame to segments (mkvmerge stores several in one frame).
        while size > 2 {
            let len = usize::from(rb16(data, off + 1)) + 3;
            if len > size {
                return Err(AVERROR_INVALIDDATA);
            }
            wb16(io, u32::from(SUP_PGS_MAGIC))?;
            wb32(io, pts)?;
            wb32(io, dts)?;
            write_all(io, &data[off..off + len])?;
            off += len;
            size -= len;
        }

        if size > 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()
    }
}
