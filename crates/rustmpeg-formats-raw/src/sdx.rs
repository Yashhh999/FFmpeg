//! SDX demuxer - port of `libavformat/sdxdec.c` (`ff_sdx_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Sample Dump eXchange: an IFF-style container whose header is scanned for
//! a 0x1a marker followed by `0x01`, a length byte, the sample rate and the
//! bit depth. Header layout as consumed by the demuxer:
//!
//! ```text
//! [0..4)   "SDX:" (probe only; the header skips it)
//! ...      arbitrary bytes until 0x1a
//!          u8 0x1a, u8 0x01, u8 length, length bytes, 4 bytes skipped
//!          u8 depth (8/16/24/32), u32le sample rate, 16 bytes skipped
//! ```
//!
//! One mono PCM stream is created with `block_align = depth / 8`; packets and
//! seeking are the generic `ff_pcm_read_packet` / `ff_pcm_read_seek`. There is
//! no SDX muxer in `FFmpeg` 9.1, so fixtures are crafted from the header logic
//! and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::{pcm_read_packet, pcm_read_seek, PcmState};

/// `sdx_probe`: the "SDX:" magic only.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if [b(0), b(1), b(2), b(3)] == *b"SDX:" {
        50 // AVPROBE_SCORE_EXTENSION
    } else {
        0
    }
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// SDX demuxer.
#[derive(Debug, Default)]
pub struct SdxDemuxer {
    pcm: PcmState,
}

impl SdxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for SdxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sdx"
    }

    fn long_name(&self) -> &'static str {
        "Sample Dump eXchange"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);
        while !io.avio_eof() {
            if avio_r8(io) == 0x1a {
                break;
            }
        }
        if avio_r8(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let length = avio_r8(io);
        avio_skip(io, i64::from(length));
        avio_skip(io, 4);
        let depth = avio_r8(io);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        match depth {
            8 => st.codecpar.codec_id = AV_CODEC_ID_PCM_U8,
            16 => st.codecpar.codec_id = AV_CODEC_ID_PCM_U16LE,
            24 => st.codecpar.codec_id = AV_CODEC_ID_PCM_U24LE,
            32 => st.codecpar.codec_id = AV_CODEC_ID_PCM_U32LE,
            _ => return Err(AVERROR_INVALIDDATA),
        }
        avio_skip(io, 16);
        st.codecpar.block_align = (depth / 8) as i32;
        // sdxdec.c never calls avpriv_set_pts_info: the stream keeps the
        // MPEG-like default avformat_new_stream installs for inputs.
        st.time_base = AVRational::new(1, 90000);

        // demux.c: data_offset = avio_tell() after read_header (used by
        // ff_pcm_read_seek).
        self.pcm.data_offset = io.avio_tell();

        ctx.format_name = "sdx".to_string();
        ctx.format_long_name = "Sample Dump eXchange".to_string();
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
        pcm_read_seek(&mut self.pcm, ctx, io, ts, by_bytes)
    }
}
