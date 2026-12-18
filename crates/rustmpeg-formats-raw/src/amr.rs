//! AMR (3GPP Adaptive Multi-Rate) demuxer and muxer - port of
//! `libavformat/amr.c` (`ff_amr_demuxer` + `ff_amr_muxer`), FFmpeg release/9.1.
//!
//! File layout (RFC 3267):
//!
//! ```text
//! "#!AMR\n"            AMR-NB, mono, 8000 Hz
//! "#!AMR-WB\n"         AMR-WB, mono, 16000 Hz
//! "#!AMR_MC1.0\n"      AMR-NB multichannel, followed by u32le channels
//! "#!AMR-WB_MC1.0\n"    AMR-WB multichannel, followed by u32le channels
//! frames               one TOC byte + payload per speech frame
//! ```
//!
//! The demuxer only parses the magic (the speech frames are split by the
//! AMR parser in `demux.c`, a consumer concern here): packets are raw
//! `raw_packet_size` (default 1024) chunks via `ff_raw_read_partial_packet`.
//! The muxer writes the magic for the stream codec and the packets verbatim.
//!
//! The raw AMR-NB/AMR-WB demuxers that live in the same C file
//! (`ff_amrnb_demuxer` / `ff_amrwb_demuxer`) are separate components and are
//! not part of this port.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AMR_NB, AV_CODEC_ID_AMR_WB, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, probe_score};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

/// `AMR_header` ("#!AMR\x0a").
pub const AMR_HEADER: &[u8; 6] = b"#!AMR\x0a";
/// `AMRMC_header` ("#!AMR_MC1.0\x0a").
pub const AMRMC_HEADER: &[u8; 12] = b"#!AMR_MC1.0\x0a";
/// `AMRWB_header` ("#!AMR-WB\x0a").
pub const AMRWB_HEADER: &[u8; 9] = b"#!AMR-WB\x0a";
/// `AMRWBMC_header` ("#!AMR-WB_MC1.0\x0a").
pub const AMRWBMC_HEADER: &[u8; 15] = b"#!AMR-WB_MC1.0\x0a";

/// `RAW_PACKET_SIZE` (rawdec.c): `raw_packet_size` option default.
pub const RAW_PACKET_SIZE: i32 = 1024;

/// `amr_probe`: only the first five bytes ("#!AMR") are checked, which also
/// matches the multichannel magics.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= 5 && data[..5] == AMR_HEADER[..5] {
        probe_score::MAX
    } else {
        0
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// 3GPP AMR demuxer (`ff_amr_demuxer`).
#[derive(Debug)]
pub struct AmrDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl Default for AmrDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl AmrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `avio_read` for the header: short reads return the byte count (clean EOF
/// reads return 0 in C, not AVERROR_EOF).
fn read_header_bytes(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

impl InputFormat for AmrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "amr"
    }

    fn long_name(&self) -> &'static str {
        "3GPP AMR"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // uint8_t header[19] = { 0 };
        let mut header = [0u8; 19];
        let read = read_header_bytes(io, &mut header)? as i32;

        // The stream is created before any validation (upstream order).
        let st = ctx.new_stream();
        let (codec_tag, codec_id, sample_rate, channels, mask, back) =
            if header[..6] == AMR_HEADER[..] {
                (u32::from_le_bytes(*b"samr"), AV_CODEC_ID_AMR_NB, 8000, 1, 0x4u64, read - 6)
            } else if header[..9] == AMRWB_HEADER[..] {
                (u32::from_le_bytes(*b"sawb"), AV_CODEC_ID_AMR_WB, 16000, 1, 0x4, read - 9)
            } else if header[..12] == AMRMC_HEADER[..] {
                // AV_RL32(header + 12); the layout stays unspecified (mask 0).
                (
                    u32::from_le_bytes(*b"samr"),
                    AV_CODEC_ID_AMR_NB,
                    8000,
                    i32::from_le_bytes(header[12..16].try_into().unwrap()),
                    0,
                    read - 4 - 12,
                )
            } else if header[..15] == AMRWBMC_HEADER[..] {
                (
                    u32::from_le_bytes(*b"sawb"),
                    AV_CODEC_ID_AMR_WB,
                    16000,
                    i32::from_le_bytes(header[15..19].try_into().unwrap()),
                    0,
                    read - 4 - 15,
                )
            } else {
                return Err(AVERROR_INVALIDDATA);
            };

        st.codecpar.codec_tag = codec_tag;
        st.codecpar.codec_id = codec_id;
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.ch_layout.mask = mask;

        if st.codecpar.ch_layout.nb_channels < 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        if back > 0 {
            io.avio_seek(i64::from(-back), 1)?;
        }

        ctx.format_name = "amr".to_string();
        ctx.format_long_name = "3GPP AMR".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet: av_new_packet(size), pos = avio_tell,
        // avio_read_partial (AVERROR_EOF at end of file), shrink.
        let size = self.raw_packet_size;
        if size < 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let ret = io.avio_read(&mut data)?;
        if ret == 0 {
            // avio_read_partial() reports AVERROR_EOF when no byte is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(ret);

        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

/// 3GPP AMR muxer (`ff_amr_muxer`).
#[derive(Debug, Default)]
pub struct AmrMuxer {
    started: bool,
}

impl AmrMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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

impl OutputFormat for AmrMuxer {
    fn name(&self) -> &'static str {
        "amr"
    }

    fn long_name(&self) -> &'static str {
        "3GPP AMR"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // amr_write_header dereferences s->streams[0].
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        match st.codecpar.codec_id {
            AV_CODEC_ID_AMR_NB => write_all(io, AMR_HEADER)?,
            AV_CODEC_ID_AMR_WB => write_all(io, AMRWB_HEADER)?,
            _ => return Err(-1), // C: return -1 (AVERROR(EPERM))
        }
        ctx.format_name = "amr".to_string();
        ctx.format_long_name = "3GPP AMR".to_string();
        self.started = true;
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
        // ff_raw_write_packet
        write_all(io, pkt.data())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}
