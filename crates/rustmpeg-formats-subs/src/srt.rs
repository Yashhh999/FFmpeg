//! libavformat/srtdec.c + srtenc.c - SubRip.
//!
//! This module also hosts the shared `libavformat/subtitles.c` primitives
//! (`FFTextReader`, `FFDemuxSubtitlesQueue`) used by the WebVTT and ASS ports
//! in this crate. The crate root is fixed by the task, so the shared code
//! lives in the first format module instead of a new `subtitles.rs`.
//!
//! Scope notes:
//! - The SRT demuxer's `AV_PKT_DATA_SUBTITLE_POSITION` side data is emitted
//!   exactly like C (little-endian x1, y1, x2, y2) and the muxer writes the
//!   `X1:... X2:... Y1:... Y2:...` suffix back.
//! - SRT has no `read_seek2` upstream (`ff_subtitles_read_seek` is only wired
//!   for webvtt/ass), but the generic queue seek is still exposed here and
//!   reused by the other two demuxers because the `InputFormat` trait has a
//!   `read_seek` slot for every format.
//! - `st->start_time` is not set by `srt_read_header` in C: the generic
//!   `libavformat` packet path fills it from the first (queue-sorted) packet.
//!   This port has no generic packet layer, so `read_header` assigns it after
//!   `ff_subtitles_queue_finalize`, matching the ffprobe-visible value.
//! - The container-level `AVFormatContext.start_time` stays `AV_NOPTS_VALUE`:
//!   upstream `update_stream_timings()` runs inside
//!   `avformat_find_stream_info()` before packets go through
//!   `av_read_frame()`, so the stream start time is still unknown then and
//!   ffprobe reports `start_time=N/A` for subtitle-only inputs.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

/// Shared ports of `libavformat/subtitles.c` / `subtitles.h`.
pub(crate) mod subtitles {
    use rustmpeg_util::frame::pkt_flag;
    use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

    /// `AV_PKT_DATA_SUBTITLE_POSITION` (libavcodec/packet.h).
    pub(crate) const AV_PKT_DATA_SUBTITLE_POSITION: i32 = 14;
    /// `AV_PKT_DATA_WEBVTT_IDENTIFIER`.
    pub(crate) const AV_PKT_DATA_WEBVTT_IDENTIFIER: i32 = 16;
    /// `AV_PKT_DATA_WEBVTT_SETTINGS`.
    pub(crate) const AV_PKT_DATA_WEBVTT_SETTINGS: i32 = 17;

    /// `AVSEEK_FLAG_*` (libavformat/avio.h).
    pub(crate) const AVSEEK_FLAG_BYTE: i32 = 2;
    pub(crate) const AVSEEK_FLAG_FRAME: i32 = 8;

    /// `AVERROR(ENOSYS)` / `AVERROR(ERANGE)` with POSIX errno values.
    pub(crate) const AVERROR_ENOSYS: i32 = -38;
    pub(crate) const AVERROR_ERANGE: i32 = -34;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TextKind {
        Utf8,
        Utf16Le,
        Utf16Be,
    }

    /// `FFTextReader` - byte reader with BOM detection and UTF-16 to UTF-8
    /// conversion. `eof` mirrors `avio_feof()` for AVIO implementations that
    /// cannot report it themselves (the port's `FileIo`).
    pub(crate) struct TextReader<'a> {
        io: &'a mut dyn rustmpeg_format_core::avio::AvioRead,
        kind: TextKind,
        buf: [u8; 8],
        buf_pos: usize,
        buf_len: usize,
        eof: bool,
    }

    impl<'a> TextReader<'a> {
        /// `ff_text_init_avio`: sniff a UTF-16/UTF-8 BOM.
        pub(crate) fn new(io: &'a mut dyn rustmpeg_format_core::avio::AvioRead) -> Self {
            let mut r = Self::raw(io);
            r.buf[0] = r.avio_r8();
            r.buf[1] = r.avio_r8();
            r.buf_len = 2;
            if r.buf[0] == 0xFF && r.buf[1] == 0xFE {
                r.kind = TextKind::Utf16Le;
                r.buf_pos = 2;
            } else if r.buf[0] == 0xFE && r.buf[1] == 0xFF {
                r.kind = TextKind::Utf16Be;
                r.buf_pos = 2;
            } else {
                r.buf[2] = r.avio_r8();
                r.buf_len = 3;
                if r.buf[0] == 0xEF && r.buf[1] == 0xBB && r.buf[2] == 0xBF {
                    r.buf_pos = 3;
                }
            }
            r
        }

        /// Fresh reader state as used by `ff_subtitles_read_chunk`: no BOM
        /// detection, empty buffer.
        pub(crate) fn raw(io: &'a mut dyn rustmpeg_format_core::avio::AvioRead) -> Self {
            Self {
                io,
                kind: TextKind::Utf8,
                buf: [0; 8],
                buf_pos: 0,
                buf_len: 0,
                eof: false,
            }
        }

        /// `avio_r8`: 0 at EOF (the byte is not consumed).
        fn avio_r8(&mut self) -> u8 {
            let mut b = [0u8; 1];
            match self.io.avio_read(&mut b) {
                Ok(1) => b[0],
                _ => {
                    self.eof = true;
                    0
                }
            }
        }

        fn avio_rl16(&mut self) -> u32 {
            let mut b = [0u8; 2];
            match self.io.avio_read(&mut b) {
                Ok(2) => u32::from(b[0]) | (u32::from(b[1]) << 8),
                _ => {
                    self.eof = true;
                    0
                }
            }
        }

        fn avio_rb16(&mut self) -> u32 {
            let mut b = [0u8; 2];
            match self.io.avio_read(&mut b) {
                Ok(2) => (u32::from(b[0]) << 8) | u32::from(b[1]),
                _ => {
                    self.eof = true;
                    0
                }
            }
        }

        /// `GET_UTF16`: surrogate pair combination; invalid input yields 0.
        fn get_utf16(&mut self, big_endian: bool) -> u32 {
            let mut val = if big_endian {
                self.avio_rb16()
            } else {
                self.avio_rl16()
            };
            let hi = val.wrapping_sub(0xD800);
            if hi < 0x800 {
                let lo = if big_endian {
                    self.avio_rb16()
                } else {
                    self.avio_rl16()
                }
                .wrapping_sub(0xDC00);
                if lo > 0x3FF || hi > 0x3FF {
                    return 0;
                }
                val = (hi << 10) + lo + 0x10000;
            }
            val
        }

        /// `ff_text_r8`.
        pub(crate) fn r8(&mut self) -> u8 {
            if self.buf_pos < self.buf_len {
                let c = self.buf[self.buf_pos];
                self.buf_pos += 1;
                return c;
            }
            if self.kind == TextKind::Utf8 {
                return self.avio_r8();
            }
            let val = self.get_utf16(self.kind == TextKind::Utf16Be);
            if val == 0 {
                return 0;
            }
            // PUT_UTF8
            let mut tmp = [0u8; 4];
            let mut n = 1usize;
            if val < 0x80 {
                tmp[0] = val as u8;
            } else {
                let bytes = ((32 - val.leading_zeros()) as usize + 4) / 5;
                let mut shift = (bytes - 1) * 6;
                tmp[0] = (256 - (256u32 >> bytes)) as u8 | (val >> shift) as u8;
                while shift >= 6 {
                    shift -= 6;
                    tmp[n] = 0x80 | ((val >> shift) & 0x3F) as u8;
                    n += 1;
                }
            }
            self.buf[..n].copy_from_slice(&tmp[..n]);
            self.buf_pos = 1;
            self.buf_len = n;
            self.buf[0]
        }

        /// `ff_text_eof`.
        pub(crate) fn eof(&self) -> bool {
            self.buf_pos >= self.buf_len && self.eof
        }

        /// `ff_text_pos`.
        pub(crate) fn pos(&mut self) -> i64 {
            self.io.avio_tell() - (self.buf_len - self.buf_pos) as i64
        }

        /// `ff_text_peek_r8`.
        pub(crate) fn peek_r8(&mut self) -> u8 {
            if self.buf_pos < self.buf_len {
                return self.buf[self.buf_pos];
            }
            let c = self.r8();
            if !self.eof {
                self.buf_pos = 0;
                self.buf_len = 1;
                self.buf[0] = c;
            }
            c
        }

        /// `ff_text_read`.
        pub(crate) fn read_into(&mut self, out: &mut [u8]) {
            for b in out {
                *b = self.r8();
            }
        }

        /// `ff_subtitles_read_line`: returns the line without its terminator.
        /// `Err(AVERROR_INVALIDDATA)` on an embedded NUL byte.
        pub(crate) fn read_line(&mut self, size: usize) -> Result<Vec<u8>, i32> {
            let mut buf = Vec::new();
            if size == 0 {
                return Ok(buf);
            }
            while buf.len() + 1 < size {
                let c = self.r8();
                if c == 0 {
                    return if self.eof() {
                        Ok(buf)
                    } else {
                        Err(AVERROR_INVALIDDATA)
                    };
                }
                if c == b'\r' || c == b'\n' {
                    break;
                }
                buf.push(c);
            }
            while self.peek_r8() == b'\r' {
                self.r8();
            }
            if self.peek_r8() == b'\n' {
                self.r8();
            }
            Ok(buf)
        }

        /// `ff_subtitles_read_text_chunk`: one "event" (a run of lines) up to
        /// the second line break, trailing line breaks trimmed.
        pub(crate) fn read_chunk(&mut self) -> Vec<u8> {
            let mut out = Vec::new();
            let mut eol_buf = [0u8; 5];
            let mut last_was_cr = false;
            let mut n = 0usize;
            let mut i = 0usize;
            let mut nb_eol = 0usize;
            loop {
                let c = self.r8();
                if c == 0 {
                    break;
                }
                let is_eol = c == b'\r' || c == b'\n';
                if n == 0 && is_eol {
                    continue;
                }
                if is_eol {
                    nb_eol += usize::from(c == b'\n' || last_was_cr);
                    if nb_eol == 2 {
                        break;
                    }
                    eol_buf[i] = c;
                    i += 1;
                    if i == eol_buf.len() - 1 {
                        break;
                    }
                    last_was_cr = c == b'\r';
                    continue;
                }
                if i > 0 {
                    out.extend_from_slice(&eol_buf[..i]);
                    i = 0;
                    nb_eol = 0;
                }
                out.push(c);
                n += 1;
            }
            out
        }
    }

    /// Sort order for `ff_subtitles_queue_finalize` (`enum sub_sort`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub(crate) enum SubSort {
        /// `SUB_SORT_TS_POS` (zero-initialised default): timestamps, then pos.
        #[default]
        TsPos,
        /// `SUB_SORT_POS_TS`: file position, then timestamps. No current
        /// demuxer selects it, but the queue keeps the upstream option.
        #[allow(dead_code)]
        PosTs,
    }

    /// `FFDemuxSubtitlesQueue`.
    #[derive(Debug, Default)]
    pub(crate) struct SubQueue {
        pub(crate) subs: Vec<AVPacket>,
        current: usize,
        pub(crate) sort: SubSort,
        pub(crate) keep_duplicates: bool,
    }

    impl SubQueue {
        /// `ff_subtitles_queue_insert` (non-NULL event). Returns the index of
        /// the inserted/merged packet.
        pub(crate) fn insert(&mut self, event: &[u8], merge: bool) -> usize {
            if merge && !self.subs.is_empty() {
                let idx = self.subs.len() - 1;
                let sub = &mut self.subs[idx];
                let mut joined = sub.data().to_vec();
                joined.extend_from_slice(event);
                sub.buf = Some(AVBuffer::from_bytes(&joined));
                sub.offset = 0;
                idx
            } else {
                let mut pkt = AVPacket::new(event);
                pkt.flags |= pkt_flag::KEY;
                pkt.pts = 0;
                pkt.dts = 0;
                self.subs.push(pkt);
                self.subs.len() - 1
            }
        }

        /// `ff_subtitles_queue_finalize`.
        pub(crate) fn finalize(&mut self) {
            if self.subs.is_empty() {
                return;
            }
            match self.sort {
                SubSort::TsPos => self
                    .subs
                    .sort_by(|a, b| a.pts.cmp(&b.pts).then(a.pos.cmp(&b.pos))),
                SubSort::PosTs => self
                    .subs
                    .sort_by(|a, b| a.pos.cmp(&b.pos).then(a.pts.cmp(&b.pts))),
            }
            let n = self.subs.len();
            for i in 0..n.saturating_sub(1) {
                if self.subs[i].duration < 0 {
                    // C: next->pts - (uint64_t)cur->pts <= INT64_MAX
                    let diff = self.subs[i + 1].pts.wrapping_sub(self.subs[i].pts);
                    if diff >= 0 {
                        self.subs[i].duration = diff;
                    }
                }
            }
            if !self.keep_duplicates {
                self.drop_dups();
            }
        }

        /// `drop_dups`: the C string compare is byte equality for these
        /// formats because subtitle payloads never contain NUL.
        fn drop_dups(&mut self) {
            let mut kept: Vec<AVPacket> = Vec::with_capacity(self.subs.len());
            for p in self.subs.drain(..) {
                let dup = kept.last().is_some_and(|last| {
                    last.pts == p.pts
                        && last.duration == p.duration
                        && last.stream_index == p.stream_index
                        && last.data() == p.data()
                });
                if !dup {
                    kept.push(p);
                }
            }
            self.subs = kept;
        }

        /// `ff_subtitles_queue_read_packet`.
        pub(crate) fn read_packet(&mut self) -> Result<AVPacket, i32> {
            if self.current == self.subs.len() {
                return Err(AVERROR_EOF);
            }
            let mut pkt = self.subs[self.current].clone();
            pkt.dts = pkt.pts;
            self.current += 1;
            Ok(pkt)
        }

        /// `search_sub_ts`.
        fn search_ts(&self, ts: i64) -> Option<usize> {
            if self.subs.is_empty() {
                return None;
            }
            let mut s1 = 0usize;
            let mut s2 = self.subs.len() - 1;
            loop {
                if s1 == s2 {
                    return Some(s1);
                }
                if s1 == s2 - 1 {
                    return Some(if self.subs[s1].pts <= self.subs[s2].pts {
                        s1
                    } else {
                        s2
                    });
                }
                let mid = (s1 + s2) / 2;
                if self.subs[mid].pts <= ts {
                    s1 = mid;
                } else {
                    s2 = mid;
                }
            }
        }

        /// `ff_subtitles_queue_seek`.
        pub(crate) fn seek(
            &mut self,
            stream_index: i32,
            min_ts: i64,
            ts: i64,
            max_ts: i64,
            flags: i32,
        ) -> Result<(), i32> {
            if flags & AVSEEK_FLAG_BYTE != 0 {
                return Err(AVERROR_ENOSYS);
            }
            if flags & AVSEEK_FLAG_FRAME != 0 {
                if ts < 0 || ts >= self.subs.len() as i64 {
                    return Err(AVERROR_ERANGE);
                }
                self.current = ts as usize;
                return Ok(());
            }
            let Some(mut idx) = self.search_ts(ts) else {
                return Err(AVERROR_ERANGE);
            };
            let mut i = idx;
            while i < self.subs.len() && self.subs[i].pts < min_ts {
                if stream_index == -1 || self.subs[i].stream_index == stream_index {
                    idx = i;
                }
                i += 1;
            }
            let mut i = idx;
            while i > 0 && self.subs[i].pts > max_ts {
                if stream_index == -1 || self.subs[i].stream_index == stream_index {
                    idx = i;
                }
                i -= 1;
            }
            let ts_selected = self.subs[idx].pts;
            if ts_selected < min_ts || ts_selected > max_ts {
                return Err(AVERROR_ERANGE);
            }
            // Look back for overlapping subtitles.
            let mut i = idx as i64 - 1;
            while i >= 0 {
                let j = i as usize;
                let pts = self.subs[j].pts;
                if self.subs[j].duration <= 0
                    || (stream_index != -1 && self.subs[j].stream_index != stream_index)
                {
                    i -= 1;
                    continue;
                }
                if pts >= min_ts && pts > ts_selected - self.subs[j].duration {
                    idx = j;
                } else {
                    break;
                }
                i -= 1;
            }
            if stream_index == -1 {
                while idx > 0 && self.subs[idx - 1].pts == self.subs[idx].pts {
                    idx -= 1;
                }
            }
            self.current = idx;
            Ok(())
        }
    }
}

use subtitles::{AV_PKT_DATA_SUBTITLE_POSITION, SubQueue, TextReader};

/// One parsed SRT timing line (`struct event_info` in srtdec.c).
#[derive(Clone, Copy)]
struct EventInfo {
    x1: i32,
    x2: i32,
    y1: i32,
    y2: i32,
    duration: i64,
    pts: i64,
    pos: i64,
}

impl EventInfo {
    fn new() -> Self {
        Self {
            x1: -1,
            x2: -1,
            y1: -1,
            y2: -1,
            duration: -1,
            pts: AV_NOPTS_VALUE,
            pos: -1,
        }
    }
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// Minimal `sscanf`-style scanner (whitespace-skipping integers, literals).
struct Scan<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, i: 0 }
    }

    fn at(&self) -> u8 {
        self.s.get(self.i).copied().unwrap_or(0)
    }

    fn ws(&mut self) {
        while self.i < self.s.len() && is_space(self.s[self.i]) {
            self.i += 1;
        }
    }

    fn ch(&mut self, c: u8) -> bool {
        if self.at() == c {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn lit(&mut self, pat: &[u8]) -> bool {
        for &c in pat {
            if !self.ch(c) {
                return false;
            }
        }
        true
    }

    /// `%d`: optional whitespace, sign, decimal digits.
    fn int(&mut self) -> Option<i64> {
        self.ws();
        let mut sign = 1i64;
        if self.at() == b'+' {
            self.i += 1;
        } else if self.at() == b'-' {
            sign = -1;
            self.i += 1;
        }
        let start = self.i;
        let mut v: i64 = 0;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            v = v
                .saturating_mul(10)
                .saturating_add(i64::from(self.s[self.i] - b'0'));
            self.i += 1;
        }
        if self.i == start {
            return None;
        }
        Some(sign * v)
    }

    /// `%*1[,.]`: exactly one comma or dot.
    fn sep(&mut self) -> bool {
        if matches!(self.at(), b',' | b'.') {
            self.i += 1;
            true
        } else {
            false
        }
    }

    /// `%*[ ]`: one or more literal spaces.
    fn space_run(&mut self) -> bool {
        if self.at() != b' ' {
            return false;
        }
        while self.at() == b' ' {
            self.i += 1;
        }
        true
    }
}

/// `%d:%d:%d%*1[,.]%d`.
fn scan_ts(sc: &mut Scan<'_>) -> Option<[i64; 4]> {
    let hh = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let mm = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let ss = sc.int()?;
    if !sc.sep() {
        return None;
    }
    let ms = sc.int()?;
    Some([hh, mm, ss, ms])
}

/// `" --> "` in a scanf format: spaces match any amount of whitespace.
fn scan_arrow(sc: &mut Scan<'_>) -> bool {
    sc.ws();
    if !sc.ch(b'-') || !sc.ch(b'-') || !sc.ch(b'>') {
        return false;
    }
    sc.ws();
    true
}

/// `get_event_info`: 8 timestamps plus the optional X1/X2/Y1/Y2 suffix.
fn parse_event_info(line: &[u8]) -> Option<EventInfo> {
    let mut sc = Scan::new(line);
    let t1 = scan_ts(&mut sc)?;
    if !scan_arrow(&mut sc) {
        return None;
    }
    let t2 = scan_ts(&mut sc)?;
    let start = (t1[0] * 3600 + t1[1] * 60 + t1[2]) * 1000 + t1[3];
    let end = (t2[0] * 3600 + t2[1] * 60 + t2[2]) * 1000 + t2[3];
    let mut ei = EventInfo::new();
    ei.duration = end - start;
    ei.pts = start;
    // %*[ ]X1:%d X2:%d Y1:%d Y2:%d - assignments happen strictly in order.
    if sc.space_run() && sc.lit(b"X1:") {
        if let Some(v) = sc.int() {
            ei.x1 = v as i32;
            sc.ws();
            if sc.lit(b"X2:") {
                if let Some(v) = sc.int() {
                    ei.x2 = v as i32;
                    sc.ws();
                    if sc.lit(b"Y1:") {
                        if let Some(v) = sc.int() {
                            ei.y1 = v as i32;
                            sc.ws();
                            if sc.lit(b"Y2:") {
                                if let Some(v) = sc.int() {
                                    ei.y2 = v as i32;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Some(ei)
}

/// C `strtol(s, &end, 10)` for the checks srtdec.c performs. Returns
/// `(value, end_offset)`; `end_offset == 0` means no conversion happened.
fn strtol10(s: &[u8]) -> (i64, usize) {
    let mut i = 0usize;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut sign = 1i64;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        if s[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let start = i;
    let mut v: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        let d = i64::from(s[i] - b'0');
        v = if sign > 0 {
            v.saturating_mul(10).saturating_add(d)
        } else {
            v.saturating_mul(10).saturating_sub(d)
        };
        i += 1;
    }
    if i == start { (0, 0) } else { (v, i) }
}

/// `standalone_number`: the cached line is just a (non-negative) number.
fn is_standalone_number(line: &[u8]) -> bool {
    let (v, end) = strtol10(line);
    v >= 0 && end == line.len()
}

/// `add_event`.
fn add_event(
    q: &mut SubQueue,
    buf: &mut Vec<u8>,
    line_cache: &mut Vec<u8>,
    ei: &EventInfo,
    append_cache: bool,
) {
    if append_cache && !line_cache.is_empty() {
        buf.extend_from_slice(line_cache);
        buf.push(b'\n');
    }
    line_cache.clear();
    while buf.last() == Some(&b'\n') {
        buf.pop();
    }
    if !buf.is_empty() {
        let idx = q.insert(buf, false);
        let sub = &mut q.subs[idx];
        sub.pos = ei.pos;
        sub.pts = ei.pts;
        sub.duration = ei.duration;
        if ei.x1 != -1 {
            let mut sd = Vec::with_capacity(16);
            for v in [ei.x1, ei.y1, ei.x2, ei.y2] {
                sd.extend_from_slice(&(v as u32).to_le_bytes());
            }
            sub.side_data.push((AV_PKT_DATA_SUBTITLE_POSITION, sd));
        }
        buf.clear();
    }
}

/// SubRip demuxer (`srt_read_header` + the shared subtitle queue).
#[derive(Debug, Default)]
pub struct SrtDemuxer {
    q: SubQueue,
}

impl SrtDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `srt_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut tr = TextReader::new(&mut io);
        while tr.peek_r8() == b'\r' || tr.peek_r8() == b'\n' {
            tr.r8();
        }
        let Ok(line) = tr.read_line(64) else {
            return 0;
        };
        let (v, end) = strtol10(&line);
        if v < 0 || end == 0 {
            return 0;
        }
        let Ok(line2) = tr.read_line(64) else {
            return 0;
        };
        let mut start = 0usize;
        if line2.first() == Some(&b'-') {
            start = 1;
        }
        let first_digit = line2.get(start).is_some_and(|c| c.is_ascii_digit());
        if first_digit
            && find_bytes(&line2, b" --> ").is_some()
            && parse_event_info(&line2).is_some()
        {
            return 100;
        }
        0
    }
}

/// `strstr` over a byte slice.
pub(crate) fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

impl InputFormat for SrtDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "srt"
    }

    fn long_name(&self) -> &'static str {
        "SubRip subtitle"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tr = TextReader::new(io);
        ctx.new_stream();
        {
            let st = &mut ctx.streams[0];
            st.time_base = AVRational::new(1, 1000);
            st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            st.codecpar.codec_id = AV_CODEC_ID_SUBRIP;
        }

        let mut buf: Vec<u8> = Vec::new();
        let mut line_cache: Vec<u8> = Vec::new();
        let mut has_event_info = false;
        let mut ei = EventInfo::new();

        while !tr.eof() {
            let pos = tr.pos();
            let Ok(line) = tr.read_line(4096) else {
                break;
            };
            if line.is_empty() {
                continue;
            }
            match parse_event_info(&line) {
                None => {
                    if !has_event_info {
                        continue;
                    }
                    if !line_cache.is_empty() {
                        // Cached line was actually part of the payload.
                        buf.extend_from_slice(&line_cache);
                        buf.push(b'\n');
                        line_cache.clear();
                    }
                    let (v, end) = strtol10(&line);
                    if v < 0 || end == 0 {
                        buf.extend_from_slice(&line);
                        buf.push(b'\n');
                    } else {
                        // Might be the next event index; cache it.
                        line_cache = line;
                    }
                }
                Some(tmp) => {
                    if has_event_info {
                        let standalone = is_standalone_number(&line_cache);
                        let append = buf.is_empty() && !standalone;
                        add_event(&mut self.q, &mut buf, &mut line_cache, &ei, append);
                    } else {
                        has_event_info = true;
                    }
                    ei = tmp;
                    ei.pos = pos;
                }
            }
        }
        if has_event_info {
            // Flush the cache: a trailing number is more likely genuine text.
            add_event(&mut self.q, &mut buf, &mut line_cache, &ei, true);
        }
        self.q.finalize();
        if let Some(first) = self.q.subs.first() {
            // compute_pkt_fields() sets st->start_time from the first packet.
            ctx.streams[0].start_time = first.pts;
        }
        ctx.format_name = "srt".to_string();
        ctx.format_long_name = "SubRip subtitle".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // AVPacket.time_base is left at its 0/1 default: no subtitle demuxer
        // in libavformat sets it (av_packet_ref only copies it).
        self.q.read_packet()
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes {
            subtitles::AVSEEK_FLAG_BYTE
        } else {
            0
        };
        self.q.seek(-1, i64::MIN, ts, i64::MAX, flags)
    }
}

/// SubRip muxer (`srt_write_header` / `srt_write_packet`).
#[derive(Debug, Default)]
pub struct SrtMuxer {
    index: u32,
}

impl SrtMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for SrtMuxer {
    fn name(&self) -> &'static str {
        "srt"
    }

    fn long_name(&self) -> &'static str {
        "SubRip subtitle"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        if st.codecpar.codec_id != AV_CODEC_ID_TEXT && st.codecpar.codec_id != AV_CODEC_ID_SUBRIP {
            return Err(-22);
        }
        ctx.streams[0].time_base = AVRational::new(1, 1000);
        self.index = 1;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let s = pkt.pts;
        let d = pkt.duration;
        let mut x1 = -1i32;
        let mut y1 = -1i32;
        let mut x2 = -1i32;
        let mut y2 = -1i32;
        let position = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_SUBTITLE_POSITION);
        if let Some((_, sd)) = position {
            if sd.len() == 16 {
                x1 = i32::from_le_bytes(sd[0..4].try_into().unwrap());
                y1 = i32::from_le_bytes(sd[4..8].try_into().unwrap());
                x2 = i32::from_le_bytes(sd[8..12].try_into().unwrap());
                y2 = i32::from_le_bytes(sd[12..16].try_into().unwrap());
            }
        }
        if s == AV_NOPTS_VALUE || d < 0 {
            return Ok(());
        }
        let e = s.wrapping_add(d);
        let line = format!(
            "{}\n{:02}:{:02}:{:02},{:03} --> {:02}:{:02}:{:02},{:03}",
            self.index as i32,
            (s / 3_600_000) as i32,
            ((s / 60_000) % 60) as i32,
            ((s / 1_000) % 60) as i32,
            (s % 1_000) as i32,
            (e / 3_600_000) as i32,
            ((e / 60_000) % 60) as i32,
            ((e / 1_000) % 60) as i32,
            (e % 1_000) as i32,
        );
        io.avio_write(line.as_bytes())?;
        if position.is_some() {
            let suffix = format!("  X1:{x1:03} X2:{x2:03} Y1:{y1:03} Y2:{y2:03}");
            io.avio_write(suffix.as_bytes())?;
        }
        io.avio_write(b"\n")?;
        io.avio_write(pkt.data())?;
        io.avio_write(b"\n\n")?;
        self.index = self.index.wrapping_add(1);
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}
