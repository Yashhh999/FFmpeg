//! MTV demuxer - port of `libavformat/mtv.c` (`ff_mtv_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Header (512 bytes, little-endian fields):
//!
//! ```text
//! [0..3)   "AMV"
//! [3..7)   file size (unreliable)
//! [7..11)  segment count
//! [11..43) unused
//! [43..46) audio identifier ("MP3")
//! [46..48) audio bitrate
//! [48..51) image color format
//! [51]     image bpp (assumed 16)
//! [52..54) image width
//! [54..56) image height
//! [56..58) image segment size
//! [58..62) unused
//! [62..64) audio subsegments
//! ```
//!
//! Each segment is `img_segment_size` video bytes or
//! `12 + 500` bytes of audio (12 bytes padding, 500 bytes MP3). The video
//! stream is raw RGB565BE ("BottomUp" extradata), the audio stream is MP3
//! (`need_parsing = AVSTREAM_PARSE_FULL`, a `demux.c` consumer concern not
//! modelled by the local `InputFormat` trait).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `MTV_ASUBCHUNK_DATA_SIZE`.
const MTV_ASUBCHUNK_DATA_SIZE: i32 = 500;
/// `MTV_HEADER_SIZE`.
const MTV_HEADER_SIZE: i64 = 512;
/// `MTV_AUDIO_PADDING_SIZE`.
const MTV_AUDIO_PADDING_SIZE: i64 = 12;
/// `MTV_IMAGE_DEFAULT_BPP`.
const MTV_IMAGE_DEFAULT_BPP: u32 = 16;
/// `MTV_AUDIO_SAMPLING_RATE`.
const MTV_AUDIO_SAMPLING_RATE: i32 = 44100;
/// `AV_PIX_FMT_RGB565BE` (libavutil/pixfmt.h).
const AV_PIX_FMT_RGB565BE: i32 = 36;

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

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_r8(io);
    lo | (hi << 16)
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

/// `avpriv_set_pts_info`: reduced time base (0/1 when invalid).
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `mtv_probe`.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);

    if data.len() < 57 {
        return 0;
    }
    if b(0) != b'A' || b(1) != b'M' || b(2) != b'V' {
        return 0;
    }
    if b(43) != b'M' || b(44) != b'P' || b(45) != b'3' {
        return 0;
    }
    // !(p->buf[51] && AV_RL16(52) | AV_RL16(54))
    if !((b(51) != 0 && rl16(52) != 0) || rl16(54) != 0) {
        return 0;
    }
    if rl16(52) == 0 || rl16(54) == 0 {
        if rl16(56) != 0 {
            return AVPROBE_SCORE_EXTENSION;
        }
        return 0;
    }
    if u32::from(b(51)) != MTV_IMAGE_DEFAULT_BPP {
        return AVPROBE_SCORE_EXTENSION / 2;
    }
    if data.len() < MTV_HEADER_SIZE as usize {
        return AVPROBE_SCORE_EXTENSION;
    }
    AVPROBE_SCORE_MAX
}

/// MTV demuxer.
#[derive(Debug, Default)]
pub struct MtvDemuxer {
    file_size: u32,
    segments: u32,
    audio_identifier: u32,
    audio_br: u32,
    img_colorfmt: u32,
    img_bpp: u32,
    img_width: u32,
    img_height: u32,
    img_segment_size: u32,
    video_fps: u32,
    full_segment_size: u32,
    /// `AVFormatContext.data_offset`: recorded after `read_header` by
    /// `avformat_find_stream_info` (the local context has no such field).
    data_offset: i64,
}

impl MtvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for MtvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mtv"
    }

    fn long_name(&self) -> &'static str {
        "MTV"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 3);
        self.file_size = avio_rl32(io);
        self.segments = avio_rl32(io);
        avio_skip(io, 32);
        self.audio_identifier = avio_rl24(io);
        self.audio_br = avio_rl16(io);
        self.img_colorfmt = avio_rl24(io);
        self.img_bpp = avio_r8(io);
        self.img_width = avio_rl16(io);
        self.img_height = avio_rl16(io);
        self.img_segment_size = avio_rl16(io);

        // Assume 16bpp even if claimed otherwise: always RGB565/555.
        if self.img_bpp != MTV_IMAGE_DEFAULT_BPP {
            self.img_bpp = MTV_IMAGE_DEFAULT_BPP;
        }

        // Calculate width/height if missing from the header (unsigned math).
        if self.img_width == 0 && self.img_height > 0 && self.img_bpp >= 8 {
            self.img_width = self
                .img_segment_size
                .wrapping_div(self.img_bpp >> 3)
                .wrapping_div(self.img_height);
        }
        if self.img_height == 0 && self.img_width > 0 && self.img_bpp >= 8 {
            self.img_height = self
                .img_segment_size
                .wrapping_div(self.img_bpp >> 3)
                .wrapping_div(self.img_width);
        }

        if self.img_height == 0 || self.img_width == 0 || self.img_segment_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 4);
        let audio_subsegments = avio_rl16(io);

        if audio_subsegments == 0 {
            return Err(AVERROR_PATCHWELCOME);
        }

        self.full_segment_size = audio_subsegments
            .wrapping_mul((MTV_AUDIO_PADDING_SIZE as u32) + MTV_ASUBCHUNK_DATA_SIZE as u32)
            .wrapping_add(self.img_segment_size);
        self.video_fps = (self.audio_br / 4) / audio_subsegments;
        if self.video_fps == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // video - raw RGB565
        let video = ctx.new_stream();
        video.time_base = set_pts_info(1, i64::from(self.video_fps));
        video.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        video.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        video.codecpar.format = AV_PIX_FMT_RGB565BE;
        video.codecpar.width = self.img_width as i32;
        video.codecpar.height = self.img_height as i32;
        // av_strdup("BottomUp") with extradata_size = 9 (NUL included).
        video.codecpar.extradata = b"BottomUp\0".to_vec();

        // audio - mp3
        let audio = ctx.new_stream();
        audio.time_base = set_pts_info(1, i64::from(MTV_AUDIO_SAMPLING_RATE));
        audio.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        audio.codecpar.codec_id = AV_CODEC_ID_MP3;
        audio.codecpar.bit_rate = i64::from(self.audio_br);

        io.avio_seek(MTV_HEADER_SIZE, 0)?;
        // avformat_find_stream_info records data_offset = avio_tell() after
        // read_header (here 512); the local context has no data_offset field,
        // so the demuxer keeps it.
        self.data_offset = io.avio_tell();

        ctx.format_name = "mtv".to_string();
        ctx.format_long_name = "MTV".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt;
        if (io.avio_tell() - self.data_offset + i64::from(self.img_segment_size))
            % i64::from(self.full_segment_size)
            != 0
        {
            avio_skip(io, MTV_AUDIO_PADDING_SIZE);
            pkt = av_get_packet(io, MTV_ASUBCHUNK_DATA_SIZE)?;
            pkt.pos -= MTV_AUDIO_PADDING_SIZE;
            pkt.stream_index = 1;
        } else {
            pkt = av_get_packet(io, self.img_segment_size as i32)?;
            pkt.stream_index = 0;
        }
        pkt.time_base = ctx
            .streams
            .get(pkt.stream_index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
