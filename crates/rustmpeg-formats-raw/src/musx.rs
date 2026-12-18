//! Eurocom MUSX demuxer - port of `libavformat/musx.c` (`ff_musx_demuxer`,
//! FFmpeg release/9.1).
//!
//! Common header: `"MUSX"`, u32 unknown, then a little-endian version word
//! (4, 5, 6, 10 or 201), u32 unknown.
//!
//! * version 201: 8 bytes skipped, then a little-endian data offset;
//!   PSX ADPCM stereo at 32 kHz, block align 0x80 * channels.
//! * version 10: a little-endian type tag at 16, data offset fixed to 0x800:
//!   - `PS3_`/`WII_`: 44 bytes skipped, a coding tag (`DAT4`/`DAT8`), then
//!     channel count and sample rate (`PS3_` only when the coding tag
//!     matches; `WII_` rejects other codings) - IMA DAT4, block 0x20 * ch.
//!   - `XE__`: IMA DAT4 stereo 32 kHz; `PSP_`: PSX stereo 32768 Hz;
//!     `PS2_`: PSX stereo 32 kHz.
//! * versions 4/5/6: a little-endian type tag at 16, 20 bytes skipped, then
//!   `GC__` (IMA DAT4, big-endian offset), `PS2_` (PSX, little-endian
//!   offset) or `XB__` (IMA DAT4 44.1 kHz, little-endian offset).
//!
//! The header then seeks to the data offset (the seek result is ignored
//! upstream) and sets the stream time base to 1/sample_rate. Packets are
//! `block_align` bytes.
//!
//! Harness limit: the local `AvioRead` seek is the simplified AVIO used by
//! this workspace and can move past EOF, while buffered `avio_seek` would fail
//! and leave the read position where it was. In-range offsets (all oracle
//! fixtures) behave identically.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, mktag, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX / 5 * 2`.
const PROBE_SCORE: i32 = 40;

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

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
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

/// `musx_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };
    if rb32(0) != u32::from_be_bytes(*b"MUSX") {
        return 0;
    }
    let version = rl32(8);
    if version != 10 && version != 6 && version != 5 && version != 4 && version != 201 {
        return 0;
    }
    PROBE_SCORE
}

/// MUSX demuxer (`ff_musx_demuxer`).
#[derive(Debug, Default)]
pub struct MusxDemuxer {
    block_align: i32,
    started: bool,
}

impl MusxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for MusxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "musx"
    }

    fn long_name(&self) -> &'static str {
        "Eurocom MUSX"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 8);
        let version = avio_rl32(io);
        if version != 10 && version != 6 && version != 5 && version != 4 && version != 201 {
            // avpriv_request_sample(s, "Unsupported version: %d", version)
            return Err(AVERROR_PATCHWELCOME);
        }
        avio_skip(io, 4);

        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 90000);

        let offset: u32;
        if version == 201 {
            avio_skip(io, 8);
            offset = avio_rl32(io);
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
            st.codecpar.ch_layout.nb_channels = 2;
            st.codecpar.sample_rate = 32000;
            st.codecpar.block_align = 0x80 * st.codecpar.ch_layout.nb_channels;
        } else if version == 10 {
            let type_tag = avio_rl32(io);
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            offset = 0x800;
            match type_tag {
                t if t == mktag(b'P', b'S', b'3', b'_') as u32 => {
                    st.codecpar.ch_layout.nb_channels = 2;
                    st.codecpar.sample_rate = 44100;
                    avio_skip(io, 44);
                    let coding = avio_rl32(io);
                    if coding == mktag(b'D', b'A', b'T', b'4') as u32
                        || coding == mktag(b'D', b'A', b'T', b'8') as u32
                    {
                        avio_skip(io, 4);
                        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
                        if st.codecpar.ch_layout.nb_channels <= 0
                            || st.codecpar.ch_layout.nb_channels > i32::MAX / 0x20
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        st.codecpar.sample_rate = avio_rl32(io) as i32;
                    }
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_DAT4;
                    st.codecpar.block_align =
                        0x20 * st.codecpar.ch_layout.nb_channels;
                }
                t if t == mktag(b'W', b'I', b'I', b'_') as u32 => {
                    avio_skip(io, 44);
                    let coding = avio_rl32(io);
                    if coding != mktag(b'D', b'A', b'T', b'4') as u32
                        && coding != mktag(b'D', b'A', b'T', b'8') as u32
                    {
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    avio_skip(io, 4);
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_DAT4;
                    st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
                    if st.codecpar.ch_layout.nb_channels <= 0
                        || st.codecpar.ch_layout.nb_channels > i32::MAX / 0x20
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    st.codecpar.sample_rate = avio_rl32(io) as i32;
                    st.codecpar.block_align =
                        0x20 * st.codecpar.ch_layout.nb_channels;
                }
                t if t == mktag(b'X', b'E', b'_', b'_') as u32 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_DAT4;
                    st.codecpar.ch_layout.nb_channels = 2;
                    st.codecpar.sample_rate = 32000;
                    st.codecpar.block_align = 0x20 * st.codecpar.ch_layout.nb_channels;
                }
                t if t == mktag(b'P', b'S', b'P', b'_') as u32 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
                    st.codecpar.ch_layout.nb_channels = 2;
                    st.codecpar.sample_rate = 32768;
                    st.codecpar.block_align = 0x80 * st.codecpar.ch_layout.nb_channels;
                }
                t if t == mktag(b'P', b'S', b'2', b'_') as u32 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
                    st.codecpar.ch_layout.nb_channels = 2;
                    st.codecpar.sample_rate = 32000;
                    st.codecpar.block_align = 0x80 * st.codecpar.ch_layout.nb_channels;
                }
                _ => return Err(AVERROR_PATCHWELCOME),
            }
        } else {
            let type_tag = avio_rl32(io);
            avio_skip(io, 20);
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.ch_layout.nb_channels = 2;
            match type_tag {
                t if t == mktag(b'G', b'C', b'_', b'_') as u32 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_DAT4;
                    st.codecpar.block_align = 0x20 * st.codecpar.ch_layout.nb_channels;
                    st.codecpar.sample_rate = 32000;
                    offset = avio_rb32(io);
                }
                t if t == mktag(b'P', b'S', b'2', b'_') as u32 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
                    st.codecpar.block_align = 0x80 * st.codecpar.ch_layout.nb_channels;
                    st.codecpar.sample_rate = 32000;
                    offset = avio_rl32(io);
                }
                t if t == mktag(b'X', b'B', b'_', b'_') as u32 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_DAT4;
                    st.codecpar.block_align = 0x20 * st.codecpar.ch_layout.nb_channels;
                    st.codecpar.sample_rate = 44100;
                    offset = avio_rl32(io);
                }
                _ => return Err(AVERROR_PATCHWELCOME),
            }
        }

        // The seek result is ignored upstream (a bad offset surfaces as EOF
        // while reading packets).
        let _ = io.avio_seek(i64::from(offset), 0);

        st.time_base = set_pts_info(st.time_base, 1, i64::from(st.codecpar.sample_rate));

        ctx.format_name = "musx".to_string();
        ctx.format_long_name = "Eurocom MUSX".to_string();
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
