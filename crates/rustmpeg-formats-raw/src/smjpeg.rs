//! SMJPEG demuxer and muxer - port of `libavformat/smjpegdec.c`
//! (`ff_smjpeg_demuxer`), `libavformat/smjpegenc.c` (`ff_smjpeg_muxer`) and
//! `libavformat/smjpeg.c` (codec tag tables), FFmpeg release/9.1.
//!
//! Container layout (Loki SDL MJPEG), 32-bit fields big-endian unless the
//! tag is little-endian:
//!
//! ```text
//! magic  "\x00\x0aSMJPEG"
//! u32be  version (0)
//! u32be  duration in ms (patched by the muxer trailer)
//! chunks: u32le type + payload
//!   _TXT  u32be len, "key = value" metadata (len <= 512, len != 0)
//!   _SND  u32be len (>= 8), u16be rate, u8 bits, u8 channels, u32le tag
//!   _VID  u32be len (>= 12), u32be nb_frames, u16be width, u16be height,
//!         u32le tag
//!   HEND  end of header
//! packets: u32le type + payload
//!   sndD  u32be pts (ms), u32be size, data
//!   vidD  u32be pts (ms), u32be size, data
//!   DONE  end of stream
//! ```
//!
//! Codec tags: video `JFIF` = MJPEG; audio `APCM` = ADPCM IMA SMJPEG,
//! `NONE` = PCM S16LE.
//!
//! The local `AVFormatContext` has no metadata dictionary, so the demuxer
//! exposes the format metadata on [`SmjpegDemuxer::metadata`] and the muxer
//! takes it from [`SmjpegMuxer::metadata`]. `AvioWrite` is write-only, so the
//! trailer's duration seek-back is exposed as
//! [`SmjpegMuxer::write_trailer_seekable`] (same pattern as the RSO muxer).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, mktag,
};

use crate::muxio::{AvioWriteSeek, wb16, wb32, wl32};
use crate::pcm::av_get_packet;

/// `SMJPEG_MAGIC` (smjpeg.h).
pub const SMJPEG_MAGIC: [u8; 8] = [0x00, 0x0a, b'S', b'M', b'J', b'P', b'E', b'G'];
/// `SMJPEG_DONE`.
pub const SMJPEG_DONE: u32 = mktag(b'D', b'O', b'N', b'E') as u32;
/// `SMJPEG_HEND`.
pub const SMJPEG_HEND: u32 = mktag(b'H', b'E', b'N', b'D') as u32;
/// `SMJPEG_SND`.
pub const SMJPEG_SND: u32 = mktag(b'_', b'S', b'N', b'D') as u32;
/// `SMJPEG_SNDD`.
pub const SMJPEG_SNDD: u32 = mktag(b's', b'n', b'd', b'D') as u32;
/// `SMJPEG_TXT`.
pub const SMJPEG_TXT: u32 = mktag(b'_', b'T', b'X', b'T') as u32;
/// `SMJPEG_VID`.
pub const SMJPEG_VID: u32 = mktag(b'_', b'V', b'I', b'D') as u32;
/// `SMJPEG_VIDD`.
pub const SMJPEG_VIDD: u32 = mktag(b'v', b'i', b'd', b'D') as u32;

/// `ff_codec_smjpeg_video_tags` (smjpeg.c).
pub const SMJPEG_VIDEO_TAGS: [(i32, u32); 2] = [
    (AV_CODEC_ID_MJPEG, mktag(b'J', b'F', b'I', b'F') as u32),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_smjpeg_audio_tags` (smjpeg.c).
pub const SMJPEG_AUDIO_TAGS: [(i32, u32); 3] = [
    (
        AV_CODEC_ID_ADPCM_IMA_SMJPEG,
        mktag(b'A', b'P', b'C', b'M') as u32,
    ),
    (AV_CODEC_ID_PCM_S16LE, mktag(b'N', b'O', b'N', b'E') as u32),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_toupper4` (riff.c): ASCII uppercase of the four tag bytes.
fn toupper4(tag: u32) -> u32 {
    let up = |b: u32| {
        if (b'a' as u32..=b'z' as u32).contains(&b) {
            b - 32
        } else {
            b
        }
    };
    up(tag & 0xff)
        | (up((tag >> 8) & 0xff) << 8)
        | (up((tag >> 16) & 0xff) << 16)
        | (up(tag >> 24) << 24)
}

/// `ff_codec_get_id`.
#[must_use]
pub fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if tag == t {
            return id;
        }
    }
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if toupper4(tag) == toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag`.
#[must_use]
pub fn codec_get_tag(tags: &[(i32, u32)], id: i32) -> u32 {
    for &(tid, tag) in tags {
        if tid == AV_CODEC_ID_NONE {
            break;
        }
        if tid == id {
            return tag;
        }
    }
    0
}

/// `av_dict_set` on a `Vec`-backed dictionary.
fn dict_set(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(entry) = dict.iter_mut().find(|(k, _)| k == key) {
        entry.1 = value.to_string();
    } else {
        dict.push((key.to_string(), value.to_string()));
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

/// `avio_read` (which loops until the buffer is full or EOF/error).
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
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

/// SMJPEG demuxer (`ff_smjpeg_demuxer`).
#[derive(Debug, Default)]
pub struct SmjpegDemuxer {
    audio_stream_index: i32,
    video_stream_index: i32,
    /// Format metadata (`_TXT` chunks, read into `s->metadata` upstream).
    pub metadata: Vec<(String, String)>,
}

impl SmjpegDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            audio_stream_index: 0,
            video_stream_index: 0,
            metadata: Vec::new(),
        }
    }
}

/// `smjpeg_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    // memcmp against the zero-padded probe buffer.
    let matches =
        (0..SMJPEG_MAGIC.len()).all(|i| data.get(i).copied().unwrap_or(0) == SMJPEG_MAGIC[i]);
    if matches {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

impl InputFormat for SmjpegDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "smjpeg"
    }

    fn long_name(&self) -> &'static str {
        "Loki SDL MJPEG"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.audio_stream_index = -1;
        self.video_stream_index = -1;
        let mut have_audio = false;
        let mut have_video = false;

        avio_skip(io, 8); // magic
        let _version = avio_rb32(io);
        let duration = avio_rb32(io); // in msec

        while !io.avio_eof() {
            let htype = avio_rl32(io);
            match htype {
                SMJPEG_TXT => {
                    let hlength = avio_rb32(io);
                    if hlength == 0 || hlength > 512 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut comment = vec![0u8; hlength as usize];
                    let n = avio_read_full(io, &mut comment)?;
                    if n != hlength as usize {
                        // "error when reading comment"
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let value = c_string(&comment);
                    dict_set(&mut self.metadata, "comment", &value);
                }
                SMJPEG_SND => {
                    if have_audio {
                        // avpriv_request_sample(s, "Multiple audio streams")
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    let hlength = avio_rb32(io);
                    if hlength < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    have_audio = true;
                    let st = ctx.new_stream();
                    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    st.codecpar.sample_rate = avio_rb16(io) as i32;
                    st.codecpar.bits_per_coded_sample = avio_r8(io) as i32;
                    st.codecpar.ch_layout.nb_channels = avio_r8(io) as i32;
                    st.codecpar.codec_tag = avio_rl32(io);
                    st.codecpar.codec_id = codec_get_id(&SMJPEG_AUDIO_TAGS, st.codecpar.codec_tag);
                    st.duration = i64::from(duration);
                    self.audio_stream_index = st.index;
                    st.time_base = AVRational::new(1, 1000);
                    avio_skip(io, i64::from(hlength - 8));
                }
                SMJPEG_VID => {
                    if have_video {
                        // avpriv_request_sample(s, "Multiple video streams")
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let hlength = avio_rb32(io);
                    if hlength < 12 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    have_video = true;
                    let st = ctx.new_stream();
                    st.nb_frames = i64::from(avio_rb32(io));
                    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                    st.codecpar.width = avio_rb16(io) as i32;
                    st.codecpar.height = avio_rb16(io) as i32;
                    st.codecpar.codec_tag = avio_rl32(io);
                    st.codecpar.codec_id = codec_get_id(&SMJPEG_VIDEO_TAGS, st.codecpar.codec_tag);
                    st.duration = i64::from(duration);
                    self.video_stream_index = st.index;
                    st.time_base = AVRational::new(1, 1000);
                    avio_skip(io, i64::from(hlength - 12));
                }
                SMJPEG_HEND => {
                    ctx.format_name = "smjpeg".to_string();
                    ctx.format_long_name = "Loki SDL MJPEG".to_string();
                    return Ok(());
                }
                _ => {
                    // "unknown header"
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        Err(AVERROR_EOF)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let pos = io.avio_tell();
        let dtype = avio_rl32(io);
        match dtype {
            SMJPEG_SNDD => {
                if self.audio_stream_index < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let timestamp = avio_rb32(io);
                let size = avio_rb32(io) as i32;
                let mut pkt = av_get_packet(io, size)?;
                pkt.stream_index = self.audio_stream_index;
                pkt.pts = i64::from(timestamp);
                pkt.pos = pos;
                pkt.time_base = ctx
                    .streams
                    .get(self.audio_stream_index as usize)
                    .map_or(AVRational::new(0, 1), |st| st.time_base);
                Ok(pkt)
            }
            SMJPEG_VIDD => {
                if self.video_stream_index < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let timestamp = avio_rb32(io);
                let size = avio_rb32(io) as i32;
                let mut pkt = av_get_packet(io, size)?;
                pkt.stream_index = self.video_stream_index;
                pkt.pts = i64::from(timestamp);
                pkt.pos = pos;
                pkt.time_base = ctx
                    .streams
                    .get(self.video_stream_index as usize)
                    .map_or(AVRational::new(0, 1), |st| st.time_base);
                Ok(pkt)
            }
            SMJPEG_DONE => Err(AVERROR_EOF),
            _ => {
                // "unknown chunk"
                Err(AVERROR_INVALIDDATA)
            }
        }
    }
}

/// C string view of a byte buffer (stops at the first NUL).
fn c_string(buf: &[u8]) -> String {
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

/// SMJPEG muxer (`ff_smjpeg_muxer`).
#[derive(Debug, Default)]
pub struct SmjpegMuxer {
    duration: u32,
    /// Format metadata; written in vector order (upstream iterates an
    /// AVDictionary whose order is unspecified).
    pub metadata: Vec<(String, String)>,
}

impl SmjpegMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_metadata(metadata: Vec<(String, String)>) -> Self {
        Self {
            duration: 0,
            metadata,
        }
    }

    /// `smjpeg_write_trailer` for a seekable sink: patch the duration at
    /// offset 12, seek back, then write `DONE`.
    ///
    /// # Errors
    /// Propagates seek/write errors from the sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        let currentpos = io.avio_tell();
        io.avio_seek(12, 0)?;
        wb32(io, self.duration)?;
        io.avio_seek(currentpos, 0)?;
        wl32(io, SMJPEG_DONE)?;
        io.avio_flush()
    }
}

impl OutputFormat for SmjpegMuxer {
    fn name(&self) -> &'static str {
        "smjpeg"
    }

    fn long_name(&self) -> &'static str {
        "Loki SDL MJPEG"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        write_all(io, &SMJPEG_MAGIC)?;
        wb32(io, 0)?;
        wb32(io, 0)?;

        standardize_creation_time(&mut self.metadata);
        for (key, value) in &self.metadata {
            wl32(io, SMJPEG_TXT)?;
            wb32(io, (key.len() + value.len() + 3) as u32)?;
            write_all(io, key.as_bytes())?;
            write_all(io, b" = ")?;
            write_all(io, value.as_bytes())?;
        }

        for n in 0..ctx.streams.len() {
            let st = &mut ctx.streams[n];
            let par = &st.codecpar;
            if par.codec_type == AVMEDIA_TYPE_AUDIO {
                let tag = codec_get_tag(&SMJPEG_AUDIO_TAGS, par.codec_id);
                if tag == 0 {
                    // "unsupported audio codec"
                    return Err(-22); // AVERROR(EINVAL)
                }
                wl32(io, SMJPEG_SND)?;
                wb32(io, 8)?;
                wb16(io, par.sample_rate as u32)?;
                write_all(io, &[par.bits_per_coded_sample as u8])?;
                write_all(io, &[par.ch_layout.nb_channels as u8])?;
                wl32(io, tag)?;
                st.time_base = AVRational::new(1, 1000);
            } else if par.codec_type == AVMEDIA_TYPE_VIDEO {
                let tag = codec_get_tag(&SMJPEG_VIDEO_TAGS, par.codec_id);
                if tag == 0 {
                    // "unsupported video codec"
                    return Err(-22);
                }
                wl32(io, SMJPEG_VID)?;
                wb32(io, 12)?;
                wb32(io, 0)?;
                wb16(io, par.width as u32)?;
                wb16(io, par.height as u32)?;
                wl32(io, tag)?;
                st.time_base = AVRational::new(1, 1000);
            }
        }

        wl32(io, SMJPEG_HEND)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.get(pkt.stream_index.max(0) as usize) else {
            // Upstream would dereference a missing stream.
            return Err(AVERROR_INVALIDDATA);
        };
        if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
            wl32(io, SMJPEG_SNDD)?;
        } else if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            wl32(io, SMJPEG_VIDD)?;
        } else {
            return Ok(());
        }
        wb32(io, pkt.pts as u32)?;
        wb32(io, pkt.size() as u32)?;
        write_all(io, pkt.data())?;
        // smc->duration = FFMAX(smc->duration, pkt->pts + pkt->duration);
        // (compared as int64, then truncated back to uint32_t)
        let d = i64::max(i64::from(self.duration), pkt.pts.wrapping_add(pkt.duration));
        self.duration = d as u32;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable sink: the duration patch is skipped upstream.
        wl32(io, SMJPEG_DONE)?;
        io.avio_flush()
    }
}

// ---------------------------------------------------------------------------
// Metadata standardization (ff_standardize_creation_time)
//
// The av_parse_time subset is the same one ported for the ID3v2 muxer
// (rustmpeg-formats-mp3/src/id3v2enc.rs): absolute timestamps only. The
// "today"-relative, "now" and local-time forms are a documented limit; a
// timestamp without a zone is treated as UTC.
// ---------------------------------------------------------------------------

fn parse_num(b: &[u8], i: &mut usize, max_digits: usize, max_val: i64) -> Option<i64> {
    let start = *i;
    let mut v: i64 = 0;
    while *i < b.len() && b[*i].is_ascii_digit() && *i - start < max_digits {
        v = v * 10 + i64::from(b[*i] - b'0');
        *i += 1;
        if v > max_val {
            return None;
        }
    }
    if *i == start { None } else { Some(v) }
}

/// Literal part of `av_small_strptime`: whitespace in the format matches any
/// amount (including none) of input whitespace, other characters must match.
fn expect(b: &[u8], i: &mut usize, lit: &[u8]) -> bool {
    for &c in lit {
        if matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
                *i += 1;
            }
        } else if *i < b.len() && b[*i] == c {
            *i += 1;
        } else {
            return false;
        }
    }
    true
}

/// `av_timegm`.
fn av_timegm(y: i32, mon0: i32, mday: i32, hour: i32, min: i32, sec: i32) -> i64 {
    let mut y = i64::from(y);
    let mut m = i64::from(mon0) + 1;
    let d = i64::from(mday);
    if m < 3 {
        m += 12;
        y -= 1;
    }
    let mut t = 86400 * (d + (153 * m - 457) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 719_469);
    t += 3600 * i64::from(hour) + 60 * i64::from(min) + i64::from(sec);
    t
}

/// `av_parse_time(timestr, duration = 0)`: absolute timestamps.
#[allow(clippy::too_many_lines)] // mirrors the upstream strptime sequence
#[allow(clippy::many_single_char_names)] // strptime-style locals
fn parse_time(timestr: &str) -> Option<i64> {
    let b = timestr.as_bytes();
    let mut i = 0usize;

    let save = i;
    let mut date = None;
    if let Some(y) = parse_num(b, &mut i, 4, 9999) {
        if expect(b, &mut i, b" - ") {
            if let Some(m) = parse_num(b, &mut i, 2, 12) {
                if expect(b, &mut i, b" - ") {
                    if let Some(d) = parse_num(b, &mut i, 2, 31) {
                        date = Some((y, m, d));
                    }
                }
            }
        }
    }
    let (year, mon, day) = if let Some(v) = date {
        v
    } else {
        i = save;
        let y = parse_num(b, &mut i, 4, 9999)?;
        let m = parse_num(b, &mut i, 2, 12)?;
        let d = parse_num(b, &mut i, 2, 31)?;
        (y, m, d)
    };

    if i < b.len() && (b[i] == b'T' || b[i] == b't') {
        i += 1;
    } else {
        while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            i += 1;
        }
    }

    let save = i;
    let mut hms = None;
    if let Some(h) = parse_num(b, &mut i, 2, 23) {
        if expect(b, &mut i, b":") {
            if let Some(m) = parse_num(b, &mut i, 2, 59) {
                if expect(b, &mut i, b":") {
                    if let Some(s) = parse_num(b, &mut i, 2, 59) {
                        hms = Some((h, m, s));
                    }
                }
            }
        }
    }
    if hms.is_none() {
        i = save;
        if let (Some(h), Some(m), Some(s)) = (
            parse_num(b, &mut i, 2, 23),
            parse_num(b, &mut i, 2, 59),
            parse_num(b, &mut i, 2, 59),
        ) {
            hms = Some((h, m, s));
        }
    }
    let (hour, min, sec) = hms?;

    let mut microseconds = 0i64;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let mut n = 100_000i64;
        while n >= 1 {
            if i >= b.len() || !b[i].is_ascii_digit() {
                break;
            }
            microseconds += n * i64::from(b[i] - b'0');
            n /= 10;
            i += 1;
        }
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }

    let is_utc = i < b.len() && (b[i] == b'Z' || b[i] == b'z');
    if is_utc {
        i += 1;
    }
    let mut tzoffset = 0i64;
    if !is_utc && i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        let sign = if b[i] == b'+' { -1 } else { 1 };
        i += 1;
        let save = i;
        let mut tz = None;
        if let Some(h) = parse_num(b, &mut i, 2, 23) {
            if expect(b, &mut i, b":") {
                if let Some(m) = parse_num(b, &mut i, 2, 59) {
                    tz = Some((h, m));
                }
            }
        }
        if tz.is_none() {
            i = save;
            if let Some(h) = parse_num(b, &mut i, 2, 23) {
                tz = Some((h, parse_num(b, &mut i, 2, 59).unwrap_or(0)));
            }
        }
        let (h, m) = tz?;
        tzoffset = sign * (h * 60 + m) * 60;
    }

    if i != b.len() {
        return None;
    }

    let t = av_timegm(
        year as i32,
        mon as i32 - 1,
        day as i32,
        hour as i32,
        min as i32,
        sec as i32,
    ) + tzoffset;
    Some(t * 1_000_000 + microseconds)
}

/// `gmtime_r` inverse (Howard Hinnant's `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `ff_dict_set_timestamp`: `%Y-%m-%dT%H:%M:%S.%06dZ` in UTC.
fn dict_set_timestamp(dict: &mut Vec<(String, String)>, key: &str, timestamp: i64) {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let days = seconds.div_euclid(86400);
    let sod = seconds.rem_euclid(86400);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, se) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let micro = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let buf = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}.{micro:06}Z");
    dict_set(dict, key, &buf);
}

/// `ff_standardize_creation_time` (mux_utils.c): rewrite a parseable
/// `creation_time` metadata value in the canonical form.
pub fn standardize_creation_time(dict: &mut Vec<(String, String)>) {
    let Some(entry) = dict.iter().find(|(k, _)| k == "creation_time") else {
        return;
    };
    let value = entry.1.clone();
    if let Some(timestamp) = parse_time(&value) {
        dict_set_timestamp(dict, "creation_time", timestamp);
    }
    // On parse failure the C muxer only logs a warning.
}
