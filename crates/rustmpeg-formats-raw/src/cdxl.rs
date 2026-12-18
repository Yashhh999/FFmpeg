//! CDXL demuxer - port of `libavformat/cdxl.c` (`ff_cdxl_demuxer`,
//! FFmpeg release/9.1).
//!
//! Commodore CDXL video: 32-byte chunk headers carry the video geometry, a
//! palette size and an optional audio size. Streams are created lazily
//! (`AVFMTCTX_NOHEADER`): the first chunk yields a video packet (header +
//! palette + image), and when the chunk carries audio the next call yields the
//! audio packet before the next header is read.
//!
//! Options default to `sample_rate=11025` and `frame_rate=15`. There is no
//! CDXL muxer in FFmpeg 9.1, so fixtures are crafted from the header logic and
//! checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag,
};

use crate::pcm::av_get_packet;

/// `CDXL_HEADER_SIZE`.
const CDXL_HEADER_SIZE: usize = 32;

/// `av_channel_layout_default()` for the channel counts CDXL can produce.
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

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(current: AVRational, num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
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

/// `avio_read` (aviobuf.c): fill the buffer, returning `AVERROR_EOF` when
/// nothing at all could be read.
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if buf.is_empty() || filled > 0 {
        Ok(filled)
    } else {
        Err(AVERROR_EOF)
    }
}

/// `FFALIGN(x, 16)` for the u16 widths CDXL reads.
fn align16(x: u32) -> u32 {
    (x + 15) & !15
}

/// `cdxl_read_probe`.
///
/// Native-endian reads (`AV_RN16`/`AV_RN32`) are little-endian on the x86
/// oracle host and are ported that way.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut score = 60; // AVPROBE_SCORE_EXTENSION + 10
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    // AV_RN16/AV_RN32 are native-endian; from_ne_bytes mirrors them exactly.
    let rn16 = |i: usize| u16::from_ne_bytes([b(i), b(i + 1)]);
    let rn32 = |i: usize| u32::from_ne_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    let rl24 = |i: usize| u32::from(b(i)) | (u32::from(b(i + 1)) << 8) | (u32::from(b(i + 2)) << 16);
    let rb16 = |i: usize| (u16::from(b(i)) << 8) | u16::from(b(i + 1));
    let rb32 = |i: usize| {
        (u32::from(b(i)) << 24)
            | (u32::from(b(i + 1)) << 16)
            | (u32::from(b(i + 2)) << 8)
            | u32::from(b(i + 3))
    };

    if data.len() < CDXL_HEADER_SIZE {
        return 0;
    }
    // check type
    if b(0) > 1 {
        return 0;
    }
    // reserved bytes should always be set to 0
    if rl24(29) != 0 {
        return 0;
    }
    // check palette size (native-endian u16 read)
    if rn16(20) == 0 {
        return 0;
    }
    if b(0) == 1 && rb16(20) > 512 {
        return 0;
    }
    if b(0) == 0 && rb16(20) > 768 {
        return 0;
    }
    if rn16(22) == 0 && rn16(24) != 0 {
        return 0;
    }
    if b(0) == 0 && (b(26) == 0 || rb16(24) == 0) {
        return 0;
    }
    // check number of planes
    if b(19) != 6 && b(19) != 8 && b(19) != 24 {
        return 0;
    }
    if b(18) != 0 {
        return 0;
    }
    // check width and height
    if rb16(14) > 640 || rb16(16) > 480 || rb16(14) == 0 || rb16(16) == 0 {
        return 0;
    }
    // chunk size
    if rb32(2)
        <= u32::from(rb16(20))
            + u32::from(rb16(22)) * (1 + u32::from((b(1) & 0x10) != 0))
            + CDXL_HEADER_SIZE as u32
    {
        return 0;
    }
    // previous chunk size
    if rn32(6) != 0 {
        score /= 2;
    }
    // current frame number, usually starts from 1
    if rb32(10) != 1 {
        score /= 2;
    }
    score
}

/// CDXL demuxer (`ff_cdxl_demuxer`).
#[derive(Debug)]
pub struct CdxlDemuxer {
    /// `read_chunk`: pending audio size after a video packet.
    read_chunk: i32,
    /// Running frame rate derived from the header byte / audio size.
    frate: AVRational,
    /// `sample_rate` option (default 11025).
    sample_rate: i32,
    /// Sample rate of the current chunk (`cdxl->srate`).
    srate: i32,
    /// `frame_rate` option (default 15/1).
    frame_rate: AVRational,
    video_stream_index: i32,
    audio_stream_index: i32,
    filesize: i64,
    pos: i64,
    header: [u8; CDXL_HEADER_SIZE],
}

impl Default for CdxlDemuxer {
    fn default() -> Self {
        Self {
            read_chunk: 0,
            frate: AVRational::new(0, 1),
            sample_rate: 11025,
            srate: 0,
            frame_rate: AVRational::new(15, 1),
            video_stream_index: -1,
            audio_stream_index: -1,
            filesize: 0,
            pos: 0,
            header: [0; CDXL_HEADER_SIZE],
        }
    }
}

impl CdxlDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `sample_rate` demuxer option (AV_OPT setter analogue).
    pub fn set_sample_rate(&mut self, rate: i32) {
        self.sample_rate = rate;
    }

    /// `frame_rate` demuxer option (AV_OPT setter analogue).
    pub fn set_frame_rate(&mut self, num: i32, den: i32) {
        self.frame_rate = AVRational::new(num, den);
    }
}

impl InputFormat for CdxlDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "cdxl"
    }

    fn long_name(&self) -> &'static str {
        "Commodore CDXL video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_chunk = 0;
        self.video_stream_index = -1;
        self.audio_stream_index = -1;
        self.filesize = io.avio_size();
        // Upstream sets AVFMTCTX_NOHEADER here: streams are created lazily in
        // cdxl_read_packet.
        ctx.format_name = "cdxl".to_string();
        ctx.format_long_name = "Commodore CDXL video".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        if self.read_chunk == 0 {
            self.pos = io.avio_tell();
            let mut n = 0usize;
            while n < CDXL_HEADER_SIZE {
                match io.avio_read(&mut self.header[n..]) {
                    Ok(0) => break,
                    Ok(k) => n += k,
                    Err(e) => return Err(e),
                }
            }
            if n != CDXL_HEADER_SIZE {
                return Err(AVERROR_EOF);
            }
        }
        if self.header[0] > 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let type_ = i32::from(self.header[0]);
        let channels = 1 + i32::from((self.header[1] & 0x10) != 0);
        let format = i32::from(self.header[1] & 0xE0);
        let current_size = u32::from_be_bytes([
            self.header[2],
            self.header[3],
            self.header[4],
            self.header[5],
        ]);
        let width = i32::from(u16::from_be_bytes([self.header[14], self.header[15]]));
        let height = i32::from(u16::from_be_bytes([self.header[16], self.header[17]]));
        let palette_size = u32::from(u16::from_be_bytes([self.header[20], self.header[21]]));
        // uint16_t audio_size = AV_RB16(...) * channels; -> 16-bit truncation.
        let audio_size: u16 = u16::from_be_bytes([self.header[22], self.header[23]])
            .wrapping_mul(channels as u16);
        self.srate = i32::from(u16::from_be_bytes([self.header[24], self.header[25]]));
        if self.srate == 0 && audio_size != 0 {
            self.srate = self.sample_rate;
        }
        self.frate.num = i32::from(self.header[26]);
        self.frate.den = 1;

        let planes = i32::from(self.header[19]);
        if planes == 0
            || u64::from(align16(width as u32)) * height as u64 * planes as u64 > i64::from(i32::MAX)
                as u64
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let image_size: u32 = if format == 0x20 {
            (width as u32 * height as u32 * planes as u32) / 8
        } else {
            (align16(width as u32) * height as u32 * planes as u32) / 8
        };
        let video_size = palette_size.wrapping_add(image_size);

        if (type_ == 1 && palette_size > 512) || (type_ == 0 && palette_size > 768) {
            return Err(AVERROR_INVALIDDATA);
        }
        if u64::from(current_size)
            < u64::from(audio_size) + u64::from(video_size) + CDXL_HEADER_SIZE as u64
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.frate.num == 0 && audio_size != 0 && self.srate > 0 {
            self.frate = AVRational::new(self.srate, i32::from(audio_size));
        } else if self.frate.num == 0 {
            self.frate = self.frame_rate;
        }

        if self.read_chunk != 0 && audio_size != 0 {
            if self.audio_stream_index == -1 {
                let st = ctx.new_stream();
                st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                st.codecpar.codec_tag = 0;
                st.codecpar.codec_id = AV_CODEC_ID_PCM_S8_PLANAR;
                st.codecpar.ch_layout = channel_layout_default(channels);
                st.codecpar.sample_rate = self.srate;
                st.start_time = 0;
                self.audio_stream_index = st.index;
                st.time_base = set_pts_info(st.time_base, 1, self.srate);
                if current_size != 0 && self.filesize > 0 && audio_size > 0 {
                    st.duration = (self.filesize / i64::from(current_size))
                        * i64::from(audio_size)
                        / i64::from(channels);
                }
            }

            let mut pkt = av_get_packet(io, i32::from(audio_size))?;
            pkt.stream_index = self.audio_stream_index;
            pkt.pos = self.pos;
            pkt.duration = i64::from(audio_size) / i64::from(channels);
            self.read_chunk = 0;
            if self.read_chunk == 0 {
                let skip = u64::from(current_size)
                    - u64::from(audio_size)
                    - u64::from(video_size)
                    - CDXL_HEADER_SIZE as u64;
                avio_skip(io, skip as i64);
            }
            return Ok(pkt);
        }

        if self.video_stream_index == -1 {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_tag = 0;
            st.codecpar.codec_id = AV_CODEC_ID_CDXL;
            st.codecpar.width = width;
            st.codecpar.height = height;
            if current_size != 0 && self.filesize > 0 {
                st.nb_frames = self.filesize / i64::from(current_size);
            }
            st.start_time = 0;
            self.video_stream_index = st.index;
            st.time_base = set_pts_info(st.time_base, self.frate.den, self.frate.num);
        }

        let mut data = self.header.to_vec();
        let payload_at = data.len();
        data.resize(payload_at + video_size as usize, 0);
        let n = avio_read(io, &mut data[payload_at..])?;
        data.truncate(payload_at + n);

        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = self.video_stream_index;
        pkt.flags |= pkt_flag::KEY;
        pkt.pos = self.pos;
        pkt.duration = 1;
        self.read_chunk = i32::from(audio_size);
        if self.read_chunk == 0 {
            let skip = u64::from(current_size)
                - u64::from(audio_size)
                - u64::from(video_size)
                - CDXL_HEADER_SIZE as u64;
            avio_skip(io, skip as i64);
        }
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        self.read_chunk = 0;
        Err(-1)
    }
}
