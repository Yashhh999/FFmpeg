//! WVE demuxer - port of `libavformat/wvedec.c` (`ff_wve_demuxer`,
//! FFmpeg release/9.1).
//!
//! Psion 3 audio. Layout:
//!
//! ```text
//! [0..18)  "ALawSoundFile**\0\x0f\x10"   (probed)
//! [18..22) duration in samples (big-endian u32)
//! [22..32) 00 00 00 01 00 00 00 00 00 00 (probed)
//! [32..)   A-law PCM payload, 8 kHz mono
//! ```
//!
//! The payload is read through `ff_pcm_read_packet` (8 bits per sample,
//! `block_align` 1, 8 kHz mono -> 512-byte packets). There is no WVE muxer in
//! FFmpeg 9.1, so fixtures are crafted from the header logic and checked
//! against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, av_reduce};

use crate::pcm::{PcmState, pcm_read_packet, pcm_read_seek};

/// First 18 magic bytes checked by `wve_probe`.
const WVE_MAGIC: [u8; 18] = *b"ALawSoundFile**\0\x0f\x10";
/// Bytes 22..32 checked by `wve_probe`.
const WVE_CHECK: [u8; 10] = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0];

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
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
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

/// `wve_probe`: the 18-byte magic plus the 10 fixed bytes at offset 22.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    for (i, &m) in WVE_MAGIC.iter().enumerate() {
        if b(i) != m {
            return 0;
        }
    }
    for (i, &m) in WVE_CHECK.iter().enumerate() {
        if b(22 + i) != m {
            return 0;
        }
    }
    100 // AVPROBE_SCORE_MAX
}

/// WVE demuxer (`ff_wve_demuxer`).
#[derive(Debug, Default)]
pub struct WveDemuxer {
    state: PcmState,
}

impl WveDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for WveDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wve"
    }

    fn long_name(&self) -> &'static str {
        "Psion 3 audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 18);
        let duration = avio_rb32(io);

        let st = ctx.new_stream();
        st.duration = i64::from(duration);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_ALAW;
        st.codecpar.sample_rate = 8000;
        st.codecpar.bits_per_coded_sample = 8;
        // Upstream assigns nb_channels directly (no av_channel_layout_default),
        // so the mask stays 0 and ffprobe reports "unknown".
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.block_align =
            st.codecpar.bits_per_coded_sample * st.codecpar.ch_layout.nb_channels / 8;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);
        avio_skip(io, 10);

        // demux.c records data_offset = avio_tell() after read_header; the PCM
        // seek helper needs it. cur_dts starts at 0.
        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "wve".to_string();
        ctx.format_long_name = "Psion 3 audio".to_string();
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
