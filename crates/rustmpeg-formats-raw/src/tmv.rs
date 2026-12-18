//! 8088flex TMV demuxer - port of `libavformat/tmv.c` (`ff_tmv_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! 12-byte header (little-endian):
//!
//! ```text
//! [0..4)   "TMAV"
//! [4..6)   audio sample rate
//! [6..8)   audio chunk size (bytes per audio packet)
//! [8]      compression method (only 0 supported)
//! [9]      character columns (video width = cols * 8)
//! [10]     character rows    (video height = rows * 8)
//! [11]     features: 0x01 padding to 512-byte chunks, 0x02 stereo
//! ```
//!
//! Packets alternate video (cols*rows*2 bytes) and audio (audio chunk size
//! bytes, followed by the padding when the feature bit is set), both flagged
//! key frames. Stream time bases come from the reduced fps / sample rate.
//! There is no TMV muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag, pkt_flag,
};

use crate::pcm::av_get_packet;

/// `TMV_TAG`.
const TMV_TAG: u32 = mktag(b'T', b'M', b'A', b'V') as u32;
/// `TMV_PADDING` feature bit.
const TMV_PADDING: u32 = 0x01;
/// `TMV_STEREO` feature bit.
const TMV_STEREO: u32 = 0x02;
/// `TMV_HEADER_SIZE`.
const TMV_HEADER_SIZE: i64 = 12;
/// `PROBE_MIN_SAMPLE_RATE`.
const PROBE_MIN_SAMPLE_RATE: u32 = 5000;
/// `PROBE_MAX_FPS`.
const PROBE_MAX_FPS: u32 = 120;

/// `av_channel_layout_default()` for the only counts TMV can produce.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        }, // AV_CH_LAYOUT_MONO
        2 => ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        }, // AV_CH_LAYOUT_STEREO
        n => ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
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

/// `avpriv_set_pts_info(st, wrap, num, den)`: time base = reduced num/den,
/// unchanged when the reduction does not fit in `INT_MAX`.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `tmv_probe`: tag, plausible rate/chunk size, compression 0 and non-zero
/// character grid; full score only for the classic 40x25 terminal.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    if rl32(0) == TMV_TAG
        && rl16(4) >= PROBE_MIN_SAMPLE_RATE
        && rl16(6) >= PROBE_MIN_SAMPLE_RATE / PROBE_MAX_FPS
        && b(8) == 0 // compression method
        && b(9) != 0 // char cols
        && b(10) != 0
    // char rows
    {
        return 100 / (if b(9) == 40 && b(10) == 25 { 1 } else { 4 });
    }
    0
}

/// TMV demuxer.
#[derive(Debug, Default)]
pub struct TmvDemuxer {
    audio_chunk_size: u32,
    video_chunk_size: u32,
    padding: u32,
    stream_index: u32,
}

impl TmvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for TmvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "tmv"
    }

    fn long_name(&self) -> &'static str {
        "8088flex TMV"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if avio_rl32(io) != TMV_TAG {
            // tmv.c returns -1 (AVERROR(EPERM)) for a bad tag.
            return Err(-1);
        }

        // avformat_new_stream() twice, video first: the C code keeps
        // pointers to both streams and fills the audio header fields first,
        // exactly in file order.
        ctx.new_stream();
        ctx.new_stream();

        let audio = &mut ctx.streams[1];
        audio.codecpar.sample_rate = avio_rl16(io) as i32;
        if audio.codecpar.sample_rate == 0 {
            return Err(-1);
        }
        self.audio_chunk_size = avio_rl16(io);
        if self.audio_chunk_size == 0 {
            return Err(-1);
        }
        let comp_method = avio_r8(io);
        if comp_method != 0 {
            return Err(-1);
        }
        let char_cols = avio_r8(io);
        let char_rows = avio_r8(io);
        self.video_chunk_size = char_cols.wrapping_mul(char_rows).wrapping_mul(2);
        if self.video_chunk_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let features = avio_r8(io);
        if features & !(TMV_PADDING | TMV_STEREO) != 0 {
            return Err(-1);
        }

        let audio = &mut ctx.streams[1];
        audio.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        audio.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
        audio.codecpar.ch_layout =
            channel_layout_default(i32::from(features & TMV_STEREO != 0) + 1);
        audio.codecpar.bits_per_coded_sample = 8;
        audio.codecpar.bit_rate =
            i64::from(audio.codecpar.sample_rate) * i64::from(audio.codecpar.bits_per_coded_sample);
        audio.time_base = set_pts_info(1, audio.codecpar.sample_rate);

        let fps_num = audio
            .codecpar
            .sample_rate
            .wrapping_mul(audio.codecpar.ch_layout.nb_channels);
        let fps_den = self.audio_chunk_size as i32;
        let (fps_num, fps_den, _exact) =
            av_reduce(i64::from(fps_num), i64::from(fps_den), 0xFFFF_FFFF);

        let video = &mut ctx.streams[0];
        video.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        video.codecpar.codec_id = AV_CODEC_ID_TMV;
        video.codecpar.format = AV_PIX_FMT_PAL8;
        video.codecpar.width = (char_cols * 8) as i32;
        video.codecpar.height = (char_rows * 8) as i32;
        video.time_base = set_pts_info(fps_den, fps_num);

        if features & TMV_PADDING != 0 {
            self.padding = ((self.video_chunk_size + self.audio_chunk_size + 511) & !511)
                .wrapping_sub(self.video_chunk_size + self.audio_chunk_size);
        }

        // ((video_chunk_size + padding) * fps.num * 8) / fps.den in unsigned
        // int arithmetic, then stored in the 64-bit bit_rate.
        let bit_rate = (self.video_chunk_size.wrapping_add(self.padding))
            .wrapping_mul(fps_num as u32)
            .wrapping_mul(8)
            / (fps_den as u32);
        ctx.streams[0].codecpar.bit_rate = i64::from(bit_rate);

        ctx.format_name = "tmv".to_string();
        ctx.format_long_name = "8088flex TMV".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pkt_size = if self.stream_index != 0 {
            self.audio_chunk_size as i32
        } else {
            self.video_chunk_size as i32
        };

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let mut pkt = av_get_packet(io, pkt_size)?;

        if self.stream_index != 0 {
            avio_skip(io, i64::from(self.padding));
        }

        pkt.stream_index = self.stream_index as i32;
        self.stream_index ^= 1;
        pkt.flags |= pkt_flag::KEY;
        pkt.time_base = ctx
            .streams
            .get(pkt.stream_index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // tmv_read_seek only supports the video stream (stream_index 0); the
        // local trait has no stream_index argument, so this always behaves
        // like a video seek.
        let pos = ts.wrapping_mul(i64::from(
            self.audio_chunk_size
                .wrapping_add(self.video_chunk_size)
                .wrapping_add(self.padding),
        ));
        if io.avio_seek(pos.wrapping_add(TMV_HEADER_SIZE), 0).is_err() {
            return Err(-1);
        }
        self.stream_index = 0;
        Ok(())
    }
}
