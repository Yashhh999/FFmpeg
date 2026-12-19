//! SER demuxer - port of `libavformat/serdec.c` (`ff_ser_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! SER ("Simple uncompressed video format for astronomical capturing") is a
//! 178-byte header followed by fixed-size raw video frames:
//!
//! ```text
//! [0..14)    "LUCAM-RECORDER"
//! [14..18)   u32le lu_id          (skipped)
//! [18..22)   u32le color_id       (pixel format selector)
//! [22..26)   u32le endian         (0 = little, non-zero = big endian 16-bit)
//! [26..30)   u32le width
//! [30..34)   u32le height
//! [34..38)   u32le depth
//! [38..42)   u32le frame count    (stored in both nb_frames and duration)
//! [42..162)  observer[40] + instrument[40] + telescope[40]
//! [162..170) datetime
//! [170..178) datetime UTC
//! ```
//!
//! One `rawvideo` stream is created with `time_base = 1/framerate`
//! (framerate AVOption, default 25). The packet size is
//! `av_image_get_buffer_size(pix_fmt, width, height, 1)` and the stream bit
//! rate is that size rescaled from bits to the stream time base. Every packet
//! is one frame with `pts = dts = (pos - data_offset) / packet_size`.
//!
//! No `FFmpeg` muxer writes SER, so fixtures are crafted from the header
//! logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, AVStream};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY16BE, AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB48BE, AV_PIX_FMT_RGB48LE,
};
use rustmpeg_util::{
    av_image_get_buffer_size, av_reduce, av_rescale_q, AVERROR_EOF, AVERROR_PATCHWELCOME,
    AVPacket, AVRational,
};

use crate::pcm::av_get_packet;

// AVPixelFormat values not declared as constants in rustmpeg-util's pixfmt
// module (they are listed in its name table with these exact numbers).
const AV_PIX_FMT_BGR48BE: i32 = 57;
const AV_PIX_FMT_BGR48LE: i32 = 58;
const AV_PIX_FMT_BAYER_BGGR8: i32 = 139;
const AV_PIX_FMT_BAYER_RGGB8: i32 = 140;
const AV_PIX_FMT_BAYER_GBRG8: i32 = 141;
const AV_PIX_FMT_BAYER_GRBG8: i32 = 142;
const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
const AV_PIX_FMT_BAYER_BGGR16BE: i32 = 144;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_BAYER_RGGB16BE: i32 = 146;
const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
const AV_PIX_FMT_BAYER_GBRG16BE: i32 = 148;
const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;
const AV_PIX_FMT_BAYER_GRBG16BE: i32 = 150;

/// `SER_MAGIC`.
pub const SER_MAGIC: &[u8] = b"LUCAM-RECORDER";

/// `ser_probe`: the 14-byte magic only (`AVPROBE_SCORE_MAX`).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.starts_with(SER_MAGIC) { 100 } else { 0 }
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

/// `av_image_check_size(w, h, 0, NULL)` (imgutils.c): both dimensions must
/// fit a positive int and `(w+128)*(h+128) < INT_MAX/8`.
///
/// `rustmpeg-util`'s `av_image_get_buffer_size` does not perform this guard,
/// so the demuxer applies it itself to keep the C error behaviour.
fn image_check_size(w: u32, h: u32) -> bool {
    (w as i32) > 0
        && (h as i32) > 0
        && (u64::from(w) + 128) * (u64::from(h) + 128) < (i32::MAX / 8) as u64
}

/// `avpriv_set_pts_info(st, 64, num, den)`: `av_reduce` bounded by INT_MAX,
/// ignoring invalid time bases (the stream keeps its 1/90000 default).
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (tb_num, tb_den, _exact) =
        av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if tb_num <= 0 || tb_den <= 0 {
        return;
    }
    st.time_base = AVRational::new(tb_num, tb_den);
}

/// Pixel format selected by `color_id`/`depth`/`endian` (serdec.c switch).
fn pix_fmt_from_color(color_id: i32, depth: i32, endian: i32) -> Option<i32> {
    let deep = depth > 8;
    let be = endian != 0;
    Some(match color_id {
        0 => match (deep, be) {
            (false, _) => AV_PIX_FMT_GRAY8,
            (true, false) => AV_PIX_FMT_GRAY16LE,
            (true, true) => AV_PIX_FMT_GRAY16BE,
        },
        8 => match (deep, be) {
            (false, _) => AV_PIX_FMT_BAYER_RGGB8,
            (true, false) => AV_PIX_FMT_BAYER_RGGB16LE,
            (true, true) => AV_PIX_FMT_BAYER_RGGB16BE,
        },
        9 => match (deep, be) {
            (false, _) => AV_PIX_FMT_BAYER_GRBG8,
            (true, false) => AV_PIX_FMT_BAYER_GRBG16LE,
            (true, true) => AV_PIX_FMT_BAYER_GRBG16BE,
        },
        10 => match (deep, be) {
            (false, _) => AV_PIX_FMT_BAYER_GBRG8,
            (true, false) => AV_PIX_FMT_BAYER_GBRG16LE,
            (true, true) => AV_PIX_FMT_BAYER_GBRG16BE,
        },
        11 => match (deep, be) {
            (false, _) => AV_PIX_FMT_BAYER_BGGR8,
            (true, false) => AV_PIX_FMT_BAYER_BGGR16LE,
            (true, true) => AV_PIX_FMT_BAYER_BGGR16BE,
        },
        100 => match (deep, be) {
            (false, _) => AV_PIX_FMT_RGB24,
            (true, false) => AV_PIX_FMT_RGB48LE,
            (true, true) => AV_PIX_FMT_RGB48BE,
        },
        101 => match (deep, be) {
            (false, _) => AV_PIX_FMT_BGR24,
            (true, false) => AV_PIX_FMT_BGR48LE,
            (true, true) => AV_PIX_FMT_BGR48BE,
        },
        _ => return None,
    })
}

/// SER demuxer (`ff_ser_demuxer`).
#[derive(Debug)]
pub struct SerDemuxer {
    /// `SERDemuxerContext.framerate` AVOption (default 25/1).
    framerate: AVRational,
    /// `SERDemuxerContext.end`.
    end: i64,
    /// `AVFormatContext.packet_size` (per-stream fixed packet size).
    packet_size: i32,
    /// `AVFormatContext.data_offset` (set by demux.c after read_header).
    data_offset: i64,
}

impl Default for SerDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
            end: 0,
            packet_size: 0,
            data_offset: 0,
        }
    }
}

impl SerDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `framerate` AVOption (upstream default 25/1).
    pub fn set_framerate(&mut self, framerate: AVRational) {
        self.framerate = framerate;
    }

    /// `SERDemuxerContext.end`: file offset of the last declared frame.
    #[must_use]
    pub fn end(&self) -> i64 {
        self.end
    }

    /// `AVFormatContext.packet_size`.
    #[must_use]
    pub fn packet_size(&self) -> i32 {
        self.packet_size
    }
}

impl InputFormat for SerDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ser"
    }

    fn long_name(&self) -> &'static str {
        "SER (Simple uncompressed video format for astronomical capturing)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        // avformat_new_stream() installs a default MPEG-like time base for
        // inputs; avpriv_set_pts_info may leave it untouched.
        st.time_base = AVRational::new(1, 90000);

        avio_skip(io, 14);
        avio_skip(io, 4);
        let color_id = avio_rl32(io) as i32;
        let endian = avio_rl32(io) as i32;
        let width = avio_rl32(io) as i32;
        let height = avio_rl32(io) as i32;
        let depth = avio_rl32(io) as i32;
        st.nb_frames = i64::from(avio_rl32(io));
        st.duration = st.nb_frames;
        avio_skip(io, 120); // observer + instrument + telescope
        avio_skip(io, 8); // datetime
        avio_skip(io, 8); // datetime UTC

        let Some(pix_fmt) = pix_fmt_from_color(color_id, depth, endian) else {
            return Err(AVERROR_PATCHWELCOME);
        };

        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;

        set_pts_info(st, self.framerate.den as u32, self.framerate.num as u32);

        st.codecpar.width = width;
        st.codecpar.height = height;
        st.codecpar.format = pix_fmt;
        if !image_check_size(width as u32, height as u32) {
            return Err(-22); // AVERROR(EINVAL)
        }
        let packet_size = match av_image_get_buffer_size(pix_fmt, width, height, 1) {
            Ok(size) => size as i32,
            Err(e) => return Err(e.code()),
        };
        if packet_size < 0 {
            return Err(packet_size);
        }
        self.end = 178 + st.nb_frames * i64::from(packet_size);
        self.packet_size = packet_size;
        st.codecpar.bit_rate =
            av_rescale_q(i64::from(packet_size), AVRational::new(8, 1), st.time_base);

        // demux.c: data_offset = avio_tell() after read_header.
        self.data_offset = io.avio_tell();

        ctx.format_name = "ser".to_string();
        ctx.format_long_name =
            "SER (Simple uncompressed video format for astronomical capturing)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        if pos >= self.end {
            return Err(AVERROR_EOF);
        }
        let mut pkt = av_get_packet(io, self.packet_size)?;
        pkt.pts = (pkt.pos - self.data_offset) / i64::from(self.packet_size);
        pkt.dts = pkt.pts;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
