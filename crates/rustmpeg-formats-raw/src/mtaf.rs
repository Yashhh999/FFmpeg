//! Konami PS2 MTAF demuxer - port of `libavformat/mtaf.c`
//! (`ff_mtaf_demuxer`, FFmpeg release/9.1).
//!
//! Header: `"MTAF"`, then at 0x40 `"HEAD"`; at 0x5c a little-endian duration,
//! one skipped byte and a stream count byte. The single stream is stereo
//! MTAF ADPCM per stream count (channels = 2 * count), 48 kHz, block align
//! `0x110 * channels / 2`, time base 1/48000. Payload starts at 0x800 and is
//! read in `block_align` chunks.
//!
//! Harness limit: the local `AvioRead` seek is the simplified AVIO used by
//! this workspace and can move past EOF, while buffered `avio_seek` would fail
//! and leave the read position where it was. In-range offsets (all oracle
//! fixtures) behave identically.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, mktag, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `avpriv_set_pts_info(st, wrap, num, den)`.
fn set_pts_info(current: AVRational, num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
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

/// `avio_skip`: seek forward when possible, else read and discard.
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

/// `mtaf_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 0x44 {
        return 0;
    }
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    if rl32(0) != mktag(b'M', b'T', b'A', b'F') as u32
        || rl32(0x40) != mktag(b'H', b'E', b'A', b'D') as u32
    {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// MTAF demuxer (`ff_mtaf_demuxer`).
#[derive(Debug, Default)]
pub struct MtafDemuxer {
    block_align: i32,
    started: bool,
}

impl MtafDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for MtafDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mtaf"
    }

    fn long_name(&self) -> &'static str {
        "Konami PS2 MTAF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 90000);

        avio_skip(io, 0x5c);
        st.duration = i64::from(avio_rl32(io));
        avio_skip(io, 1);
        let stream_count = avio_r8(io);
        if stream_count == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_MTAF;
        st.codecpar.ch_layout.nb_channels = 2 * stream_count as i32;
        st.codecpar.sample_rate = 48000;
        st.codecpar.block_align =
            0x110 * st.codecpar.ch_layout.nb_channels / 2;
        st.time_base = set_pts_info(st.time_base, 1, i64::from(st.codecpar.sample_rate));

        // Seek result ignored upstream.
        let _ = io.avio_seek(0x800, 0);

        ctx.format_name = "mtaf".to_string();
        ctx.format_long_name = "Konami PS2 MTAF".to_string();
        self.block_align = ctx.streams[0].codecpar.block_align;
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(-22);
        }
        let mut pkt = av_get_packet(io, self.block_align)?;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
