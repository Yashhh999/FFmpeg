//! Psygnosis YOP demuxer - port of `libavformat/yop.c` (`ff_yop_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Header (little-endian fields mixed with raw bytes):
//!
//! ```text
//! [0..2)   "YO"
//! [2..6)   unknown (probe only checks [2], [3])
//! [6]      frame rate (video time base = 1/frame_rate)
//! [7]      frame size / 2048
//! [8..10)  width
//! [10..12) height
//! [12..20) extradata: [0] palette colors, [1..3) first colors per odd frame,
//!          [6..8) audio block length
//! ```
//!
//! Frames start at offset 2048 and are `frame_size` bytes: palette, 920-byte
//! audio packet (ADPCM IMA APC), audio padding up to `audio_block_length`,
//! then the video payload. The demuxer returns the audio packet first and
//! the matching video packet (palette + payload) on the next call.
//!
//! There is no YOP muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::pcm::av_get_packet;

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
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

/// `avio_read`: loop until the buffer is full or EOF (errors propagate).
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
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

/// `ffio_read_size` (aviobuf.c): read exactly `size` bytes, else the error
/// (a short read or EOF becomes `AVERROR_INVALIDDATA`).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let n = avio_read(io, buf)?;
    if n == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_get_extradata`: read exactly `size` bytes into freshly allocated
/// extradata; on failure the extradata stays empty and the error propagates.
fn get_extradata(io: &mut dyn AvioRead, size: usize) -> Result<Vec<u8>, i32> {
    let mut data = vec![0u8; size];
    ffio_read_size(io, &mut data)?;
    Ok(data)
}

/// `yop_probe`: "YO" magic plus a header consistency check.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);
    let rb16 = |off: usize| (u32::from(b(off)) << 8) | u32::from(b(off + 1));
    if rb16(0) == ((u32::from(b'Y')) << 8 | u32::from(b'O'))
        && b(2) < 10
        && b(3) < 10
        && b(6) != 0
        && b(7) != 0
        && b(8) & 1 == 0
        && b(10) & 1 == 0
        && rl16(18) >= 920
        && rl16(18) < u32::from(b(12)) * 3 + 4 + u32::from(b(7)) * 2048
    {
        75 // AVPROBE_SCORE_MAX * 3 / 4
    } else {
        0
    }
}

/// Psygnosis YOP demuxer.
#[derive(Debug, Default)]
pub struct YopDemuxer {
    /// `YopDecContext.video_packet`: the video packet matching the audio
    /// packet returned last, delivered on the next call.
    video_packet: Option<AVPacket>,
    odd_frame: i32,
    frame_size: i32,
    audio_block_length: i32,
    palette_size: i32,
}

impl YopDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for YopDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "yop"
    }

    fn long_name(&self) -> &'static str {
        "Psygnosis YOP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let audio = ctx.new_stream();
        audio.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        audio.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_APC;
        audio.codecpar.ch_layout = ChannelLayout {
            mask: 0x4, // AV_CHANNEL_LAYOUT_MONO
            nb_channels: 1,
        };
        audio.codecpar.sample_rate = 22050;

        let video = ctx.new_stream();
        video.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        video.codecpar.codec_id = AV_CODEC_ID_YOP;

        avio_skip(io, 6);
        let frame_rate = avio_r8(io) as i32;
        self.frame_size = (avio_r8(io) as i32).wrapping_mul(2048);
        let width = avio_rl16(io) as i32;
        let height = avio_rl16(io) as i32;

        let extradata = get_extradata(io, 8)?;

        self.palette_size = i32::from(extradata[0]).wrapping_mul(3).wrapping_add(4);
        self.audio_block_length = i32::from(u16::from_le_bytes([extradata[6], extradata[7]]));

        {
            let video = &mut ctx.streams[1];
            video.codecpar.width = width;
            video.codecpar.height = height;
            video.sample_aspect_ratio = AVRational::new(1, 2);
            video.codecpar.extradata = extradata;
            video.codecpar.bit_rate = i64::from(
                8i32.wrapping_mul(self.frame_size.wrapping_sub(self.audio_block_length))
                    .wrapping_mul(frame_rate),
            );
        }

        // 1840 samples per frame, 1 nibble per sample; hence 1840/2 = 920.
        if self.audio_block_length < 920
            || self
                .audio_block_length
                .wrapping_add(self.palette_size)
                >= self.frame_size
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let _ = io.avio_seek(2048, 0);

        ctx.streams[1].time_base = set_pts_info(1, i64::from(frame_rate));

        ctx.format_name = "yop".to_string();
        ctx.format_long_name = "Psygnosis YOP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let video_tb = ctx
            .streams
            .get(1)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        let audio_tb = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);

        // A previously buffered video packet is delivered now.
        if let Some(mut pkt) = self.video_packet.take() {
            {
                let data = pkt.make_writable();
                if !data.is_empty() {
                    data[0] = self.odd_frame as u8;
                }
            }
            pkt.flags |= pkt_flag::KEY;
            self.odd_frame ^= 1;
            pkt.time_base = video_tb;
            return Ok(pkt);
        }

        let actual_video_data_size = self
            .frame_size
            .wrapping_sub(self.audio_block_length)
            .wrapping_sub(self.palette_size);
        let packet_size = self.frame_size.wrapping_sub(self.audio_block_length);
        if packet_size < 0 {
            // av_new_packet(): AVERROR(EINVAL) for negative sizes.
            return Err(-22);
        }

        let pos = io.avio_tell();
        let mut data = vec![0u8; packet_size as usize];

        let n = avio_read(io, &mut data[..self.palette_size as usize])?;
        if n < self.palette_size as usize {
            return Err(AVERROR_EOF);
        }

        let mut audio = av_get_packet(io, 920)?;
        audio.pos = pos;

        avio_skip(io, i64::from(self.audio_block_length) - audio.size() as i64);

        let n = avio_read(
            io,
            &mut data[self.palette_size as usize
                ..self.palette_size as usize + actual_video_data_size as usize],
        )?;
        data.truncate(self.palette_size as usize + n);

        let mut video = AVPacket::new(&data);
        video.pos = pos;
        video.stream_index = 1;
        self.video_packet = Some(video);

        audio.time_base = audio_tb;
        Ok(audio)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // yop_read_seek only supports the video stream (stream_index != 0)
        // and ignores the flags; the local trait has no stream_index, so this
        // always behaves like a video seek. The upstream data_offset is 0 for
        // a file opened at position 0.
        // C would divide by a zero frame size (UB before read_header); the
        // port reports an error instead.
        if self.frame_size <= 0 {
            return Err(-1);
        }
        let pos_min = 0i64;
        let pos_max = io.avio_size().wrapping_sub(i64::from(self.frame_size));
        let frame_count = pos_max.wrapping_sub(pos_min).wrapping_div(i64::from(self.frame_size));
        // FFMAX(0, FFMIN(frame_count, ts))
        let timestamp = ts.min(frame_count).max(0);
        let frame_pos = timestamp.wrapping_mul(i64::from(self.frame_size)).wrapping_add(pos_min);
        if io.avio_seek(frame_pos, 0).is_err() {
            return Err(-1);
        }
        self.video_packet = None;
        self.odd_frame = (timestamp & 1) as i32;
        Ok(())
    }
}
