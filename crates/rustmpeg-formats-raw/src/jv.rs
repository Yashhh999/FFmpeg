//! Bitmap Brothers JV demuxer - port of `libavformat/jvdec.c` (`ff_jv_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! The file starts with `"JV"` followed by a fixed copyright banner
//! (`MAGIC`), then 80 bytes into the file a little-endian header:
//!
//! ```text
//! [80..82)  width
//! [82..84)  height
//! [84..86)  frame count (also the number of index entries)
//! [86..88)  video time base numerator (denominator is 1000)
//! [88..92)  skipped
//! [92..94)  audio sample rate
//! [94..104) skipped
//! [0x68..)  frame index, 16 bytes per frame:
//!             u32 total frame size (audio + video + palette + padding)
//!             u32 audio size
//!             u32 video size
//!             u8  palette present (nonzero = 768 bytes)
//!             u8  audio codec (nonzero = unsupported warning)
//!             u8  video compression type
//!             u8  skipped
//! ```
//!
//! Frame payloads follow the index table in order. For each frame the
//! demuxer first emits the audio packet (if any), then a video packet made of
//! a 5-byte preamble (u32le video size + video type) followed by
//! `video_size` bytes and the optional 768-byte palette, then skips the
//! padding. Position/timestamp bookkeeping comes from the index entries.
//!
//! There is no JV muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag,
};

use crate::pcm::av_get_packet;

/// `MAGIC` (jvdec.c), including the leading space.
const MAGIC: &[u8] = b" Compression by John M Phillips Copyright (C) 1995 The Bitmap Brothers Ltd.";
/// `JV_PREAMBLE_SIZE`.
const JV_PREAMBLE_SIZE: usize = 5;
/// `AVINDEX_KEYFRAME`.
const AVINDEX_KEYFRAME: i32 = 0x0001;
/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = -38;
// `AV_EF_EXPLODE` is not set by default (`error_recognition` defaults to
// `AV_EF_CRCCHECK`), so invalid index entries are zeroed, not fatal.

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

/// `avpriv_set_pts_info(st, wrap, num, den)`.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `jv_read_probe`: "JV" followed by the banner.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let at = |i: usize| data.get(i).copied().unwrap_or(0);
    if at(0) == b'J' && at(1) == b'V' && MAGIC.len() + 4 <= data.len() {
        let mut ok = true;
        for (i, &m) in MAGIC.iter().enumerate() {
            if at(4 + i) != m {
                ok = false;
                break;
            }
        }
        if ok {
            return 100; // AVPROBE_SCORE_MAX
        }
    }
    0
}

/// `JVFrame`.
#[derive(Debug, Default, Clone, Copy)]
struct JvFrame {
    audio_size: i32,
    video_size: i32,
    palette_size: u16,
    video_type: u8,
}

/// `AVIndexEntry`.
#[derive(Debug, Default, Clone, Copy)]
struct IndexEntry {
    pos: i64,
    timestamp: i64,
    flags: i32,
    size: i32,
}

/// `JVDemuxContext` state enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum JvState {
    #[default]
    Audio,
    Video,
    Padding,
}

/// `AVIOContext` wrapper reproducing C's `eof_reached` semantics: `avio_feof`
/// is false until a read actually returns EOF (the local `MemoryIo::avio_eof`
/// instead reports `pos >= size`, which would return EOF one iteration early
/// at an exact end of file). The flag persists across `read_packet` calls like
/// the `AVIOContext` field, and a successful seek clears it, like `avio_seek`.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        // C's fill_buffer sets eof_reached on a short read as well.
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        // `avio_feof()`: C's sticky eof_reached flag.
        *self.eof
    }
}

/// Bitmap Brothers JV demuxer.
#[derive(Debug, Default)]
pub struct JvDemuxer {
    frames: Vec<JvFrame>,
    index: Vec<IndexEntry>,
    state: JvState,
    pts: i64,
    eof_reached: bool,
}

impl JvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `ff_index_search_timestamp` (libavformat/seek.c), literal port for the
/// flags JV can pass. The local trait has no flags argument, so `backward`
/// selects `AVSEEK_FLAG_BACKWARD`; `AVSEEK_FLAG_ANY` is never set.
fn index_search_timestamp(entries: &[IndexEntry], wanted_timestamp: i64, backward: bool) -> i32 {
    let nb_entries = entries.len() as i32;
    let mut a = -1i32;
    let mut b = nb_entries;

    // Optimize appending index entries at the end.
    if b != 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
        a = b - 1;
    }

    while b - a > 1 {
        let m = (a + b) >> 1;
        // AVINDEX_DISCARD_FRAME is never set by the JV demuxer.
        let timestamp = entries[m as usize].timestamp;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let mut m = if backward { a } else { b };

    // if (!(flags & AVSEEK_FLAG_ANY)) skip non-keyframes in the seek direction
    while m >= 0 && m < nb_entries && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
        m += if backward { -1 } else { 1 };
    }

    if m == nb_entries { -1 } else { m }
}

impl InputFormat for JvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "jv"
    }

    fn long_name(&self) -> &'static str {
        "Bitmap Brothers JV"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 80);

        // ast = avformat_new_stream(); vst = avformat_new_stream();
        ctx.new_stream();
        ctx.new_stream();

        let width = avio_rl16(io);
        let height = avio_rl16(io);
        let nb_index_entries = avio_rl16(io);
        let vst_tb_num = avio_rl16(io);
        {
            let vst = &mut ctx.streams[1];
            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = AV_CODEC_ID_JV;
            vst.codecpar.codec_tag = 0; // no fourcc
            vst.codecpar.width = width as i32;
            vst.codecpar.height = height as i32;
            vst.duration = i64::from(nb_index_entries);
            vst.nb_frames = i64::from(nb_index_entries);
            set_pts_info(vst, vst_tb_num, 1000);
        }

        avio_skip(io, 4);

        let sample_rate = avio_rl16(io);
        {
            let ast = &mut ctx.streams[0];
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            ast.codecpar.codec_tag = 0; // no fourcc
            ast.codecpar.sample_rate = sample_rate as i32;
            ast.codecpar.ch_layout = ChannelLayout {
                mask: 0x4, // AV_CH_LAYOUT_MONO
                nb_channels: 1,
            };
            set_pts_info(ast, 1, sample_rate);
        }

        avio_skip(io, 10);

        let n = nb_index_entries as usize;
        self.index = vec![IndexEntry::default(); n];
        self.frames = vec![JvFrame::default(); n];
        let mut offset: i64 = 0x68 + (n as i64) * 16;
        let mut audio_pts: i64 = 0;
        for i in 0..n {
            let size = avio_rl32(io) as i32;
            self.index[i].size = size;
            self.index[i].timestamp = i as i64;
            self.index[i].pos = offset;
            offset = offset.wrapping_add(i64::from(size));

            let audio_size = avio_rl32(io) as i32;
            let video_size = avio_rl32(io) as i32;
            let palette_size = if avio_r8(io) != 0 { 768u16 } else { 0 };
            self.frames[i].audio_size = audio_size;
            self.frames[i].video_size = video_size;
            self.frames[i].palette_size = palette_size;

            if ((video_size | audio_size) & !0xFF_FFFF) != 0
                || size
                    .wrapping_sub(audio_size)
                    .wrapping_sub(video_size)
                    .wrapping_sub(i32::from(palette_size))
                    < 0
            {
                // s->error_recognition & AV_EF_EXPLODE is not set by default.
                self.frames[i].audio_size = 0;
                self.frames[i].video_size = 0;
                self.frames[i].palette_size = 0;
            }

            let _audio_codec = avio_r8(io); // nonzero: "unsupported audio codec"
            self.frames[i].video_type = avio_r8(io) as u8;
            avio_skip(io, 1);

            self.index[i].timestamp = if self.frames[i].audio_size != 0 {
                audio_pts
            } else {
                AV_NOPTS_VALUE
            };
            audio_pts = audio_pts.wrapping_add(i64::from(self.frames[i].audio_size));

            self.index[i].flags = if self.frames[i].video_type != 1 {
                AVINDEX_KEYFRAME
            } else {
                0
            };
        }

        self.state = JvState::Audio;
        ctx.format_name = "jv".to_string();
        ctx.format_long_name = "Bitmap Brothers JV".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut eof = self.eof_reached;
        let r = {
            let mut tracked = EofTracked { io, eof: &mut eof };
            self.read_packet_impl(&mut tracked)
        };
        self.eof_reached = eof;
        r.map(|mut pkt| {
            pkt.time_base = ctx
                .streams
                .get(pkt.stream_index.max(0) as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            pkt
        })
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // jvdec.c rejects AVSEEK_FLAG_BYTE | AVSEEK_FLAG_FRAME.
        if by_bytes {
            return Err(AVERROR_ENOSYS);
        }
        // The local trait has no stream_index: implement the stream 0 (audio,
        // the stream that owns the index) branch with default seek flags.
        let i = index_search_timestamp(&self.index, ts, false);
        if i < 0 || i as usize >= self.index.len() {
            return Ok(());
        }
        if io.avio_seek(self.index[i as usize].pos, 0).is_err() {
            return Err(-1);
        }
        self.state = JvState::Audio;
        self.pts = i64::from(i);
        Ok(())
    }
}

impl JvDemuxer {
    fn read_packet_impl(&mut self, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let n = self.index.len() as i64;
        while !io.avio_eof() && self.pts < n {
            let e = self.index[self.pts as usize];
            let jvf = self.frames[self.pts as usize];

            // case JV_AUDIO: jv->state++; ... av_fallthrough
            if self.state == JvState::Audio {
                self.state = JvState::Video;
                if jvf.audio_size != 0 {
                    let mut pkt = av_get_packet(io, jvf.audio_size)?;
                    pkt.stream_index = 0;
                    pkt.pts = e.timestamp;
                    pkt.flags |= pkt_flag::KEY;
                    return Ok(pkt);
                }
            }
            // case JV_VIDEO: jv->state++; ... av_fallthrough
            if self.state == JvState::Video {
                self.state = JvState::Padding;
                if jvf.video_size != 0 || jvf.palette_size != 0 {
                    let size = jvf.video_size as usize + jvf.palette_size as usize;
                    let mut data = vec![0u8; size + JV_PREAMBLE_SIZE];
                    data[0..4].copy_from_slice(&(jvf.video_size as u32).to_le_bytes());
                    data[4] = jvf.video_type;
                    let ret = io.avio_read(&mut data[JV_PREAMBLE_SIZE..])?;
                    // The C code zeroes AV_INPUT_BUFFER_PADDING_SIZE bytes past
                    // the packet size; the local AVPacket keeps exact data.
                    let mut pkt = AVPacket::new(&data[..JV_PREAMBLE_SIZE + ret]);
                    if ret < size {
                        pkt.flags |= pkt_flag::CORRUPT;
                    }
                    pkt.stream_index = 1;
                    pkt.pts = self.pts;
                    if jvf.video_type != 1 {
                        pkt.flags |= pkt_flag::KEY;
                    }
                    return Ok(pkt);
                }
            }
            // case JV_PADDING: skip the frame padding and advance.
            if self.state == JvState::Padding {
                let pad = i64::from(e.size)
                    - i64::from(jvf.audio_size)
                    - i64::from(jvf.video_size)
                    - i64::from(jvf.palette_size);
                avio_skip(io, pad.max(0));
                self.state = JvState::Audio;
                self.pts += 1;
            }
        }

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        Err(AVERROR_INVALIDDATA)
    }
}
