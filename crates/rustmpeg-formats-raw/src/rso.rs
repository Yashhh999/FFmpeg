//! Lego Mindstorms RSO demuxer and muxer - port of `libavformat/rsodec.c`
//! (`ff_rso_demuxer`), `libavformat/rso.c` (codec tag table) and
//! `libavformat/rsoenc.c` (`ff_rso_muxer`), FFmpeg release/9.1.
//!
//! Header (big-endian, 8 bytes = `RSO_HEADER_SIZE`):
//!
//! ```text
//! u16 codec id   0x0100 = PCM U8, 0x0101 = ADPCM IMA WAV
//! u16 data size  (written at trailer time by the muxer)
//! u16 sample rate
//! u16 play mode  (0x0000 = don't loop)
//! ```
//!
//! The demuxer has no probe function upstream (the format is selected by
//! extension), so [`RsoDemuxer::probe`] always returns 0. Packets come from
//! `ff_pcm_read_packet`.
//!
//! The muxer writes the header with a zero size field and patches it in
//! `write_trailer`. `AvioWrite` is write-only, so the seek-back is exposed as
//! [`RsoMuxer::write_trailer_seekable`] (like the FLAC muxer) and
//! [`RsoMuxer::patch_header`] for callers owning the finished buffer.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce};

use crate::muxio::{AvioWriteSeek, wb16};
use crate::pcm::{PcmState, bits_per_sample, pcm_read_packet, pcm_read_seek};

/// `RSO_HEADER_SIZE` (rso.h).
pub const RSO_HEADER_SIZE: i64 = 8;

/// `ff_codec_rso_tags` (rso.c).
pub const RSO_CODEC_TAGS: [(i32, u32); 2] = [
    (AV_CODEC_ID_PCM_U8, 0x0100),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0101),
];

/// `ff_codec_get_id` for the RSO tag table (exact match, then the
/// case-insensitive pass; both are identity for these numeric tags).
#[must_use]
pub fn codec_get_id(tag: u32) -> i32 {
    for (id, t) in RSO_CODEC_TAGS {
        if tag == t {
            return id;
        }
    }
    for (id, t) in RSO_CODEC_TAGS {
        if toupper4(tag) == toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `av_codec_get_tag` for the RSO tag table (used by the muxer/CLI).
#[must_use]
pub fn codec_get_tag(id: i32) -> u32 {
    for (tag_id, tag) in RSO_CODEC_TAGS {
        if tag_id == id {
            return tag;
        }
    }
    0
}

/// `ff_toupper4` (riff.c): ASCII uppercase of the four tag bytes.
fn toupper4(tag: u32) -> u32 {
    let up = |b: u32| {
        if (b'a' as u32..=b'z' as u32).contains(&b) {
            b - 32
        } else {
            b
        }
    };
    up(tag & 0xff)
        | (up((tag >> 8) & 0xff) << 8)
        | (up((tag >> 16) & 0xff) << 16)
        | (up(tag >> 24) << 24)
}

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

/// RSO demuxer (`ff_rso_demuxer`).
#[derive(Debug, Default)]
pub struct RsoDemuxer {
    state: PcmState,
}

impl RsoDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for RsoDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // No read_probe upstream: RSO is only identified by extension.
        0
    }

    fn name(&self) -> &'static str {
        "rso"
    }

    fn long_name(&self) -> &'static str {
        "Lego Mindstorms RSO"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let id = avio_rb16(io);
        let size = avio_rb16(io);
        let rate = avio_rb16(io);
        avio_rb16(io); // play mode ? (0x0000 = don't loop)

        let codec = codec_get_id(id);
        if codec == AV_CODEC_ID_ADPCM_IMA_WAV {
            // avpriv_report_missing_feature(s, "ADPCM in RSO");
            return Err(AVERROR_PATCHWELCOME);
        }
        let bps = bits_per_sample(codec);
        if bps == 0 {
            // avpriv_request_sample(s, "Unknown bits per sample");
            return Err(AVERROR_PATCHWELCOME);
        }

        let st = ctx.new_stream();
        // st->duration = (size * 8) / bps -- unsigned int arithmetic.
        st.duration = i64::from((size.wrapping_mul(8)) / (bps as u32));
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = id;
        st.codecpar.codec_id = codec;
        // (AVChannelLayout)AV_CHANNEL_LAYOUT_MONO
        st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        };
        st.codecpar.sample_rate = rate as i32;
        st.codecpar.block_align = 1;

        let (num, den, _exact) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "rso".to_string();
        ctx.format_long_name = "Lego Mindstorms RSO".to_string();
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

/// RSO muxer (`ff_rso_muxer`).
#[derive(Debug, Default)]
pub struct RsoMuxer {}

impl RsoMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `rso_write_trailer`'s seek-back for a finished buffer: patch the
    /// big-endian 16-bit data size at offset 2 from the final file size.
    pub fn patch_header(&self, buf: &mut [u8]) {
        let file_size = buf.len() as i64;
        let coded_file_size: u16 = if file_size > 0xffff + RSO_HEADER_SIZE {
            0xffff
        } else {
            (file_size - RSO_HEADER_SIZE) as u16
        };
        if buf.len() >= 4 {
            buf[2..4].copy_from_slice(&coded_file_size.to_be_bytes());
        }
    }

    /// `rso_write_trailer` with a seekable sink (`AvioWriteSeek`).
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        let file_size = io.avio_tell();
        if file_size < 0 {
            return Err(file_size as i32);
        }
        let coded_file_size: u16 = if file_size > 0xffff + RSO_HEADER_SIZE {
            0xffff
        } else {
            (file_size - RSO_HEADER_SIZE) as u16
        };
        io.avio_seek(2, 0)?;
        wb16(io, u32::from(coded_file_size))?;
        io.avio_seek(file_size, 0)?;
        Ok(())
    }
}

impl OutputFormat for RsoMuxer {
    fn name(&self) -> &'static str {
        "rso"
    }

    fn long_name(&self) -> &'static str {
        "Lego Mindstorms RSO"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let par = &st.codecpar;
        if par.codec_tag == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.ch_layout.nb_channels != 1 {
            // "RSO only supports mono"
            return Err(AVERROR_INVALIDDATA);
        }
        // Seekability is a property of the sink; the local AvioWrite trait
        // does not expose it. Callers that cannot seek must not use the
        // trailer (upstream rejects non-seekable output here).
        if (par.sample_rate as u32) >= 1u32 << 16 {
            // "Sample rate must be < 65536"
            return Err(AVERROR_INVALIDDATA);
        }
        if par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV {
            // avpriv_report_missing_feature(s, "ADPCM in RSO");
            return Err(AVERROR_PATCHWELCOME);
        }

        wb16(io, par.codec_tag)?; // codec ID
        wb16(io, 0)?; // data size, written at EOF
        wb16(io, par.sample_rate as u32)?;
        wb16(io, 0x0000)?; // play mode (0x0000 = don't loop)
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet: avio_write(pb, pkt->data, pkt->size)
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
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream patches the size field here. Use
        // write_trailer_seekable / patch_header with a seekable sink.
        io.avio_flush()
    }
}
