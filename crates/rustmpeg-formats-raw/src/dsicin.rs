//! Delphine Software International CIN demuxer - port of
//! `libavformat/dsicin.c` (`ff_dsicin_demuxer`, FFmpeg release/9.1).
//!
//! File header (little-endian):
//!
//! ```text
//! 0   u32 0x55AA0000
//! 4   u32 video frame size
//! 8   u16 width
//! 10  u16 height
//! 12  u32 audio frequency (22050 required)
//! 16  u8  audio bits (16 required)
//! 17  u8  audio stereo (0 required)
//! 18  u16 audio frame size
//! ```
//!
//! Each frame starts with a 12-byte frame header (`video_type`, `audio_type`,
//! `pal_colors_count`, `video_size`, `audio_size`) followed by the
//! `0xAA55AA55` marker, then palette + video data and the audio data. The
//! demuxer emits a video packet (4-byte prefix with the palette type/count
//! and the video type) and then the audio packet of the same frame.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::{av_get_packet, ffio_limit};

/// `CinFileHeader`.
#[derive(Debug, Default, Clone, Copy)]
struct CinFileHeader {
    video_frame_size: i32,
    video_frame_width: i32,
    video_frame_height: i32,
    audio_frequency: i32,
    audio_bits: i32,
    audio_stereo: i32,
    audio_frame_size: i32,
}

/// `CinFrameHeader`.
#[derive(Debug, Default, Clone, Copy)]
struct CinFrameHeader {
    audio_frame_type: i32,
    video_frame_type: i32,
    pal_colors_count: i32,
    audio_frame_size: i32,
    video_frame_size: i32,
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

/// `avio_read`: fill the buffer when possible, returning the byte count or a
/// negative error when nothing could be read.
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let mut total = 0usize;
    while total < buf.len() {
        match io.avio_read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) => {
                if total == 0 {
                    return e;
                }
                break;
            }
        }
    }
    if total == 0 && !buf.is_empty() {
        return rustmpeg_util::AVERROR_EOF;
    }
    total as i32
}

/// `AVIOContext` wrapper reproducing C's sticky `eof_reached` flag.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let r = self.io.avio_read(buf);
        if matches!(r, Ok(0) | Err(_)) {
            *self.eof = true;
        }
        r
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let r = self.io.avio_read_line(buf);
        if matches!(r, Ok(0) | Err(_)) {
            *self.eof = true;
        }
        r
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let r = self.io.avio_seek(offset, whence);
        if r.is_ok() {
            *self.eof = false;
        }
        r
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// Delphine Software International CIN demuxer.
#[derive(Debug, Default)]
pub struct DsicinDemuxer {
    audio_stream_index: i32,
    video_stream_index: i32,
    file_header: CinFileHeader,
    audio_stream_pts: i64,
    video_stream_pts: i64,
    frame_header: CinFrameHeader,
    audio_buffer_size: i32,
    eof: bool,
}

impl DsicinDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `cin_read_file_header`.
    fn read_file_header(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let hdr = &mut self.file_header;
        if avio_rl32(io) != 0x55AA_0000 {
            return Err(AVERROR_INVALIDDATA);
        }
        hdr.video_frame_size = avio_rl32(io) as i32;
        hdr.video_frame_width = avio_rl16(io) as i32;
        hdr.video_frame_height = avio_rl16(io) as i32;
        hdr.audio_frequency = avio_rl32(io) as i32;
        hdr.audio_bits = avio_r8(io) as i32;
        hdr.audio_stereo = avio_r8(io) as i32;
        hdr.audio_frame_size = avio_rl16(io) as i32;

        if hdr.audio_frequency != 22050 || hdr.audio_bits != 16 || hdr.audio_stereo != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `cin_read_frame_header`.
    fn read_frame_header(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let hdr = &mut self.frame_header;
        hdr.video_frame_type = avio_r8(io) as i32;
        hdr.audio_frame_type = avio_r8(io) as i32;
        hdr.pal_colors_count = avio_rl16(io) as i32;
        hdr.video_frame_size = avio_rl32(io) as i32;
        hdr.audio_frame_size = avio_rl32(io) as i32;

        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }
        if avio_rl32(io) != 0xAA55_AA55 {
            return Err(AVERROR_INVALIDDATA);
        }
        if hdr.video_frame_size < 0 || hdr.audio_frame_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
}

impl InputFormat for DsicinDemuxer {
    /// `cin_probe`.
    fn probe(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        let rl32 = |i: usize| {
            u32::from(b(i))
                | (u32::from(b(i + 1)) << 8)
                | (u32::from(b(i + 2)) << 16)
                | (u32::from(b(i + 3)) << 24)
        };
        if rl32(0) != 0x55AA_0000 {
            return 0;
        }
        if rl32(12) != 22050 || b(16) != 16 || b(17) != 0 {
            return 0;
        }
        100 // AVPROBE_SCORE_MAX
    }

    fn name(&self) -> &'static str {
        "dsicin"
    }

    fn long_name(&self) -> &'static str {
        "Delphine Software International CIN"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_file_header(io)?;

        self.video_stream_pts = 0;
        self.audio_stream_pts = 0;
        self.audio_buffer_size = 0;

        // initialize the video decoder stream
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 12);
        self.video_stream_index = st.index;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_DSICINVIDEO;
        st.codecpar.codec_tag = 0; // no fourcc
        st.codecpar.width = self.file_header.video_frame_width;
        st.codecpar.height = self.file_header.video_frame_height;

        // initialize the audio decoder stream
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 22050);
        self.audio_stream_index = st.index;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_DSICINAUDIO;
        st.codecpar.codec_tag = 0; // no tag
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.ch_layout.mask = 0x4; // AV_CHANNEL_LAYOUT_MONO
        st.codecpar.sample_rate = 22050;
        st.codecpar.bits_per_coded_sample = 8;
        st.codecpar.bit_rate = i64::from(st.codecpar.sample_rate)
            * i64::from(st.codecpar.bits_per_coded_sample)
            * i64::from(st.codecpar.ch_layout.nb_channels);

        ctx.format_name = "dsicin".to_string();
        ctx.format_long_name = "Delphine Software International CIN".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut eof = self.eof;
        let mut io = EofTracked { io, eof: &mut eof };
        let result = self.read_packet_inner(ctx, &mut io);
        self.eof = eof;
        result
    }
}

impl DsicinDemuxer {
    fn read_packet_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.audio_buffer_size == 0 {
            self.read_frame_header(io)?;

            let palette_type;
            if (self.frame_header.pal_colors_count as u16 as i16) < 0 {
                self.frame_header.pal_colors_count =
                    -i32::from(self.frame_header.pal_colors_count as u16 as i16);
                palette_type = 1;
            } else {
                palette_type = 0;
            }

            // palette and video packet
            let mut pkt_size = i64::from(palette_type + 3)
                * i64::from(self.frame_header.pal_colors_count)
                + i64::from(self.frame_header.video_frame_size);
            if pkt_size + 4 > i64::from(i32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }

            pkt_size = i64::from(ffio_limit(io, pkt_size as i32));
            // av_new_packet(pkt, 4 + pkt_size) with an int size.
            let alloc = (4i64 + pkt_size) as i32;
            if alloc < 0 {
                return Err(-22); // AVERROR(EINVAL)
            }
            // C sets the packet fields before avio_read; the pts counter is
            // consumed even if the read fails.
            let video_pts = self.video_stream_pts;
            self.video_stream_pts += 1;
            let video_tb = ctx.streams[self.video_stream_index as usize].time_base;
            let mut payload = vec![0u8; pkt_size.max(0) as usize];
            let ret = avio_read_full(io, &mut payload);

            let mut data = Vec::new();
            data.push(palette_type as u8);
            data.push((self.frame_header.pal_colors_count & 0xff) as u8);
            data.push((self.frame_header.pal_colors_count >> 8) as u8);
            data.push(self.frame_header.video_frame_type as u8);
            if ret < 0 {
                return Err(ret);
            }
            data.extend_from_slice(&payload[..ret as usize]);

            let mut pkt = AVPacket::new(&data);
            pkt.stream_index = self.video_stream_index;
            pkt.pts = video_pts;
            pkt.time_base = video_tb;

            // sound buffer will be processed on the next read_packet() call
            self.audio_buffer_size = self.frame_header.audio_frame_size;
            Ok(pkt)
        } else {
            // audio packet
            let mut pkt = av_get_packet(io, self.audio_buffer_size)?;
            pkt.stream_index = self.audio_stream_index;
            pkt.pts = self.audio_stream_pts;
            pkt.duration = i64::from(self.audio_buffer_size) - i64::from(pkt.pts == 0);
            self.audio_stream_pts += pkt.duration;
            self.audio_buffer_size = 0;
            pkt.time_base = ctx.streams[self.audio_stream_index as usize].time_base;
            Ok(pkt)
        }
    }
}
