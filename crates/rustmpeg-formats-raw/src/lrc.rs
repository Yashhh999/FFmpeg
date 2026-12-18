//! LRC lyrics demuxer + muxer - port of `libavformat/lrc.c`,
//! `libavformat/lrcdec.c` (`ff_lrc_demuxer`) and `libavformat/lrcenc.c`
//! (`ff_lrc_muxer`), `FFmpeg` release/9.1.
//!
//! The demuxer scans text lines: `[key:value]` lines become format metadata
//! (with `ff_lrc_metadata_conv` applied afterwards: `ti` -> `title`, ...),
//! `[offset:N]` shifts every timestamp by N milliseconds, and any line with
//! `[mm:ss.xx]` timestamps (several may prefix one line) becomes one queued
//! subtitle packet per timestamp. The payload is the text after the timestamp
//! prefix, including its trailing newline. Packets are sorted by PTS then file
//! position, missing durations are filled from the next PTS and duplicates are
//! dropped (`ff_subtitles_queue_finalize`).
//!
//! Traps documented from the C sources:
//! * `read_line()` appends the NUL byte returned by `avio_r8()` at EOF, so a
//!   file without a trailing newline inserts a payload with an embedded NUL
//!   (`ffprobe` reports size+1);
//! * `read_ts()` checks `p[offset] == '['` after skipping spaces but then calls
//!   `av_sscanf(p, ...)` on the *original* pointer, so a timestamp preceded by
//!   spaces is never parsed;
//! * `drop_dups()` compares payloads with `strcmp`, i.e. only up to the first
//!   NUL;
//! * the `offset` metadata value is clipped to `INT64_MIN/4 .. INT64_MAX/4`;
//! * the muxer's `ve` metadata is the libavformat version (the
//!   `AVFormatContext` here has no metadata dictionary, so the muxer keeps
//!   one itself and conversion follows `ff_metadata_conv()`'s rebuild order).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_parse_time, av_rescale_q, pkt_flag,
};

const AV_TIME_BASE: i64 = 1_000_000;

/// `AVERROR(ENOSYS)` / `AVERROR(ERANGE)` with POSIX errno values.
const AVERROR_ENOSYS: i32 = -38;
const AVERROR_ERANGE: i32 = -34;

/// `LIBAVFORMAT_VERSION` of `FFmpeg` 9.1, used by `lrcenc.c` for the `ve` tag.
pub const LIBAVFORMAT_VERSION: &str = "63.16.100";

/// `ff_lrc_metadata_conv` (lrc.c): (native, generic).
pub const LRC_METADATA_CONV: &[(&str, &str)] = &[
    ("ti", "title"),
    ("al", "album"),
    ("ar", "artist"),
    ("au", "author"),
    ("by", "creator"),
    ("re", "encoder"),
    ("ve", "encoder_version"),
];

/// `AVSEEK_FLAG_BYTE`.
const AVSEEK_FLAG_BYTE: i32 = 2;
/// `AVSEEK_FLAG_FRAME`.
const AVSEEK_FLAG_FRAME: i32 = 8;

// ---------------------------------------------------------------------------
// AVDictionary subset (libavutil/dict.c)
// ---------------------------------------------------------------------------

/// `AVDictionary` element list with the exact `av_dict_set()` ordering
/// semantics (an overwrite moves the last element into the old slot and
/// appends the new entry at the end).
#[derive(Debug, Default, Clone)]
struct Dict {
    elems: Vec<(Vec<u8>, Vec<u8>)>,
}

fn ascii_eq_ignore_case(a: &[u8], b: &[u8]) -> bool {
    a.eq_ignore_ascii_case(b)
}

impl Dict {
    /// `av_dict_get()` with `flags == 0` (case-insensitive key match).
    fn get(&self, key: &[u8]) -> Option<usize> {
        self.elems
            .iter()
            .position(|(k, _)| ascii_eq_ignore_case(k, key))
    }

    /// `av_dict_set()`; `multikey`/`dedup` mirror `AV_DICT_MULTIKEY` /
    /// `AV_DICT_DEDUP`. `None` removes the entry.
    fn set(&mut self, key: &[u8], value: Option<&[u8]>, multikey: bool, dedup: bool) {
        // av_dict_set() duplicates the strings with av_strdup(): NUL ends them.
        let key = c_str(key);
        let value = value.map(c_str);
        let mut tag: Option<usize> = None;
        if !multikey {
            tag = self.get(key);
        } else if dedup {
            for (k, v) in &self.elems {
                if ascii_eq_ignore_case(k, key) && Some(v.as_slice()) == value {
                    return;
                }
            }
        }
        match (tag, value) {
            (Some(idx), Some(v)) => {
                // *tag = m->elems[--m->count]; then append the new entry.
                let last = self.elems.pop().unwrap();
                if idx < self.elems.len() {
                    self.elems[idx] = last;
                }
                self.elems.push((key.to_vec(), v.to_vec()));
            }
            (Some(idx), None) => {
                let last = self.elems.pop().unwrap();
                if idx < self.elems.len() {
                    self.elems[idx] = last;
                }
            }
            (None, Some(v)) => self.elems.push((key.to_vec(), v.to_vec())),
            (None, None) => {}
        }
    }
}

/// `ff_metadata_conv()`: rebuild the dictionary mapping `s_conv` native ->
/// generic and `d_conv` generic -> native (case-insensitive), with
/// `AV_DICT_MULTIKEY | AV_DICT_DEDUP`.
fn metadata_conv(
    entries: Vec<(Vec<u8>, Vec<u8>)>,
    d_conv: Option<&[(&str, &str)]>,
    s_conv: Option<&[(&str, &str)]>,
) -> Dict {
    let mut dst = Dict::default();
    for (k, v) in entries {
        let mut key: Vec<u8> = k;
        if let Some(sc) = s_conv {
            for (native, generic) in sc {
                if ascii_eq_ignore_case(&key, native.as_bytes()) {
                    key = generic.as_bytes().to_vec();
                    break;
                }
            }
        }
        if let Some(dc) = d_conv {
            for (native, generic) in dc {
                if ascii_eq_ignore_case(&key, generic.as_bytes()) {
                    key = native.as_bytes().to_vec();
                    break;
                }
            }
        }
        dst.set(&key, Some(&v), true, true);
    }
    dst
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// Length of the C string in `data` (up to the first NUL, else all bytes).
fn c_str(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(i) => &data[..i],
        None => data,
    }
}

/// `av_clip64`.
fn clip64(a: i64, amin: i64, amax: i64) -> i64 {
    a.clamp(amin, amax)
}

/// `av_isspace`.
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `avio_feof`-tracking wrapper: C's `eof_reached` is sticky until a
//  successful seek and is only set by a read that actually hits EOF.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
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
        *self.eof
    }
}

// ---------------------------------------------------------------------------
// av_sscanf subset (libavutil/avsscanf.c)
// ---------------------------------------------------------------------------

/// `ffintscan()` for base 10, returning the `unsigned long long` result.
/// `None` means the conversion failed (no digits).
#[allow(clippy::many_single_char_names)] // literal port of avsscanf.c
fn scan_uint(s: &[u8], pos: &mut usize) -> Option<u64> {
    let mut i = *pos;
    while i < s.len() && c_isspace(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    if i >= s.len() || !s[i].is_ascii_digit() {
        return None;
    }
    let mut overflow = false;
    let mut y: u64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        let d = u64::from(s[i] - b'0');
        if let Some(v) = y.checked_mul(10).and_then(|v| v.checked_add(d)) {
            y = v;
        } else {
            overflow = true;
            y = u64::MAX;
        }
        i += 1;
    }
    if overflow {
        // errno = ERANGE; y = lim; if (lim & 1) neg = 0;
        neg = false;
    }
    *pos = i;
    if neg {
        Some((y ^ u64::MAX).wrapping_add(1))
    } else {
        Some(y)
    }
}

/// `%u` stored into `uint32_t` (`store_int(SIZE_def)` truncates).
#[allow(clippy::cast_possible_truncation)]
fn scan_u32(s: &[u8], pos: &mut usize) -> Option<u32> {
    scan_uint(s, pos).map(|x| x as u32)
}

/// `%lld` stored into `int64_t` (two's-complement reinterpretation).
#[allow(clippy::cast_possible_wrap)]
fn scan_i64(s: &[u8], pos: &mut usize) -> Option<i64> {
    scan_uint(s, pos).map(|x| x as i64)
}

/// `%llu` stored into `uint64_t`.
fn scan_u64(s: &[u8], pos: &mut usize) -> Option<u64> {
    scan_uint(s, pos)
}

/// `ffloatscan()` for the decimal/inf/nan subset: returns (value, consumed).
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)] // literal port of avsscanf.c
fn scan_f64(s: &[u8], pos: &mut usize) -> Option<f64> {
    let mut i = *pos;
    while i < s.len() && c_isspace(s[i]) {
        i += 1;
    }
    let mut sign = 1.0f64;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        if s[i] == b'-' {
            sign = -1.0;
        }
        i += 1;
    }
    // infinity
    let rest = &s[i..];
    if rest.len() >= 3 && rest[..3].eq_ignore_ascii_case(b"inf") {
        i += 3;
        if s.len() >= i + 5 && s[i..i + 5].eq_ignore_ascii_case(b"inity") {
            i += 5;
        }
        *pos = i;
        return Some(sign * f64::INFINITY);
    }
    if rest.len() >= 3 && rest[..3].eq_ignore_ascii_case(b"nan") {
        i += 3;
        if i < s.len() && s[i] == b'(' {
            let mut j = i + 1;
            while j < s.len() && s[j] != b')' && (s[j].is_ascii_alphanumeric() || s[j] == b'_') {
                j += 1;
            }
            if j < s.len() && s[j] == b')' {
                i = j + 1;
            }
        }
        *pos = i;
        return Some(f64::NAN.copysign(sign));
    }
    // hex float
    if rest.len() >= 2 && rest[0] == b'0' && (rest[1] | 32) == b'x' {
        let mut j = i + 2;
        let mut mant: f64 = 0.0;
        let mut any = false;
        let mut exp2: i64 = 0;
        let mut frac_digits: i64 = 0;
        let mut seen_dot = false;
        while j < s.len() {
            if s[j] == b'.' && !seen_dot {
                seen_dot = true;
                j += 1;
            } else if s[j].is_ascii_hexdigit() {
                mant = mant * 16.0 + f64::from(char::from(s[j]).to_digit(16).unwrap());
                any = true;
                if seen_dot {
                    frac_digits += 1;
                }
                j += 1;
            } else {
                break;
            }
        }
        if !any {
            return None;
        }
        if j < s.len() && (s[j] | 32) == b'p' {
            let mut k = j + 1;
            let mut esign = 1i64;
            if k < s.len() && (s[k] == b'+' || s[k] == b'-') {
                if s[k] == b'-' {
                    esign = -1;
                }
                k += 1;
            }
            let mut e: i64 = 0;
            let mut anyd = false;
            while k < s.len() && s[k].is_ascii_digit() {
                e = e.saturating_mul(10).saturating_add(i64::from(s[k] - b'0'));
                anyd = true;
                k += 1;
            }
            if anyd {
                exp2 = esign * e;
                j = k;
            }
        }
        exp2 -= 4 * frac_digits;
        *pos = j;
        return Some(sign * mant * 2f64.powi(exp2 as i32));
    }
    // decimal
    let mut j = i;
    let mut any = false;
    while j < s.len() && s[j].is_ascii_digit() {
        any = true;
        j += 1;
    }
    if j < s.len() && s[j] == b'.' {
        j += 1;
        while j < s.len() && s[j].is_ascii_digit() {
            any = true;
            j += 1;
        }
    }
    if !any {
        return None;
    }
    let mut end = j;
    if j < s.len() && (s[j] | 32) == b'e' {
        let mut k = j + 1;
        if k < s.len() && (s[k] == b'+' || s[k] == b'-') {
            k += 1;
        }
        if k < s.len() && s[k].is_ascii_digit() {
            while k < s.len() && s[k].is_ascii_digit() {
                k += 1;
            }
            end = k;
        }
    }
    let text = std::str::from_utf8(&s[i..end]).ok()?;
    let v: f64 = text.parse().ok()?;
    *pos = end;
    Some(sign * v)
}

// ---------------------------------------------------------------------------
// LRC line parsing (lrcdec.c)
// ---------------------------------------------------------------------------

/// `find_header()`: leading spaces/tabs, then `[a-z`.
#[allow(clippy::cast_possible_wrap)] // line lengths are far below i64::MAX
fn find_header(p: &[u8]) -> i64 {
    let at = |i: usize| p.get(i).copied().unwrap_or(0);
    let mut offset = 0usize;
    while at(offset) == b' ' || at(offset) == b'\t' {
        offset += 1;
    }
    if at(offset) == b'[' && at(offset + 1) >= b'a' && at(offset + 1) <= b'z' {
        offset as i64
    } else {
        -1
    }
}

/// `count_ts()`: length of the leading timestamp-ish prefix.
#[allow(clippy::cast_possible_wrap)] // line lengths are far below i64::MAX
fn count_ts(p: &[u8]) -> i64 {
    let at = |i: usize| p.get(i).copied().unwrap_or(0);
    let mut offset = 0usize;
    let mut in_brackets = 0i32;
    loop {
        let c = at(offset);
        if c == b' ' || c == b'\t' {
            offset += 1;
        } else if c == b'[' {
            offset += 1;
            in_brackets += 1;
        } else if c == b']' && in_brackets > 0 {
            offset += 1;
            in_brackets -= 1;
        } else if in_brackets > 0 && (c == b':' || c == b'.' || c == b'-' || c.is_ascii_digit()) {
            offset += 1;
        } else {
            break;
        }
    }
    offset as i64
}

/// `read_ts()`: parse one `[mm:ss.xx]` prefix at `p`, writing the PTS in
/// `AV_TIME_BASE` units to `start`. Returns the number of chars to advance.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)] // C casts
fn read_ts(p: &[u8], start: &mut i64) -> i64 {
    let at = |i: usize| p.get(i).copied().unwrap_or(0);
    let mut offset = 0usize;
    while at(offset) == b' ' || at(offset) == b'\t' {
        offset += 1;
    }
    if at(offset) != b'[' {
        return 0;
    }

    // av_sscanf(p, "%2[[-]%u:%lf]", prefix, &mm, &ss) - note: p, not p+offset.
    let mut pos = 0usize;
    let mut prefix = [0u8; 3];
    // %2[[-]
    let mut n = 0usize;
    while n < 2 && pos < p.len() && (p[pos] == b'[' || p[pos] == b'-') {
        prefix[n] = p[pos];
        n += 1;
        pos += 1;
    }
    if n == 0 {
        return 0;
    }
    // %u
    let Some(mm) = scan_u32(p, &mut pos) else {
        return 0;
    };
    // literal ':'
    if pos >= p.len() || p[pos] != b':' {
        return 0;
    }
    pos += 1;
    // %lf
    let Some(ss) = scan_f64(p, &mut pos) else {
        return 0;
    };

    if prefix[0] != b'[' || ss < 0.0 || ss > 60.0 || !ss.is_finite() {
        return 0;
    }
    // llrint((mm * 60 + ss) * AV_TIME_BASE); mm * 60 wraps as unsigned int.
    let v = (f64::from(mm.wrapping_mul(60)) + ss) * AV_TIME_BASE as f64;
    *start = v.round_ties_even() as i64;
    if prefix[1] == b'-' {
        *start = start.wrapping_neg();
    }
    // do offset++ while (p[offset] && p[offset-1] != ']');
    loop {
        offset += 1;
        if at(offset) == 0 || at(offset - 1) == b']' {
            break;
        }
    }
    offset as i64
}

/// `read_line()`: read one line (including '\n'), dropping '\r'. Returns the
/// position before the line. At EOF `avio_r8` yields 0, which is appended.
fn read_line(io: &mut dyn AvioRead, line: &mut Vec<u8>) -> i64 {
    let pos = io.avio_tell();
    line.clear();
    while !io.avio_eof() {
        let c = avio_r8(io);
        if c != u32::from(b'\r') {
            line.push(c as u8);
        }
        if c == u32::from(b'\n') {
            break;
        }
    }
    pos
}

// ---------------------------------------------------------------------------
// Subtitle queue (libavformat/subtitles.c)
// ---------------------------------------------------------------------------

/// `FFDemuxSubtitlesQueue` with the fields LRC uses.
#[derive(Debug, Default)]
struct SubQueue {
    subs: Vec<AVPacket>,
    current: usize,
    keep_duplicates: bool,
}

impl SubQueue {
    /// `ff_subtitles_queue_insert` (non-NULL event, no merge).
    fn insert(&mut self, event: &[u8]) -> usize {
        let mut pkt = AVPacket::new(event);
        pkt.flags |= pkt_flag::KEY;
        pkt.pts = 0;
        pkt.dts = 0;
        self.subs.push(pkt);
        self.subs.len() - 1
    }

    /// `ff_subtitles_queue_finalize` (`SUB_SORT_TS_POS`, the LRC default).
    fn finalize(&mut self) {
        if self.subs.is_empty() {
            return;
        }
        self.subs
            .sort_by(|a, b| a.pts.cmp(&b.pts).then(a.pos.cmp(&b.pos)));
        let n = self.subs.len();
        for i in 0..n.saturating_sub(1) {
            if self.subs[i].duration < 0 {
                // C: next->pts - (uint64_t)cur->pts <= INT64_MAX
                let diff = (self.subs[i + 1].pts as u64).wrapping_sub(self.subs[i].pts as u64);
                if diff <= i64::MAX as u64 {
                    self.subs[i].duration = diff as i64;
                }
            }
        }
        if !self.keep_duplicates {
            self.drop_dups();
        }
    }

    /// `drop_dups`: `strcmp` compares up to the first NUL.
    fn drop_dups(&mut self) {
        let mut kept: Vec<AVPacket> = Vec::with_capacity(self.subs.len());
        for p in self.subs.drain(..) {
            let dup = kept.last().is_some_and(|last| {
                last.pts == p.pts
                    && last.duration == p.duration
                    && last.stream_index == p.stream_index
                    && c_str(last.data()) == c_str(p.data())
            });
            if !dup {
                kept.push(p);
            }
        }
        self.subs = kept;
    }

    /// `ff_subtitles_queue_read_packet`.
    fn read_packet(&mut self) -> Result<AVPacket, i32> {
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
    fn seek(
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

// ---------------------------------------------------------------------------
// LRC demuxer
// ---------------------------------------------------------------------------

/// `lrc_probe()`: 0/5/40/50 depending on the first line's shape.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let at = |i: usize| data.get(i).copied().unwrap_or(0);
    let mut offset = 0usize;
    if at(0) == 0xef && at(1) == 0xbb && at(2) == 0xbf {
        offset += 3; // UTF-8 BOM
    }
    while at(offset) == b'\n' || at(offset) == b'\r' {
        offset += 1;
    }
    if at(offset) != b'[' {
        return 0;
    }
    offset += 1;
    if at(offset) == b'o'
        && at(offset + 1) == b'f'
        && at(offset + 2) == b'f'
        && at(offset + 3) == b's'
        && at(offset + 4) == b'e'
        && at(offset + 5) == b't'
        && at(offset + 6) == b':'
    {
        return 40;
    }
    // sscanf(p, "%lld:%llu.%llu]", &mm, &ss, &cs) == 3
    {
        let mut pos = offset;
        let mut ok = true;
        ok &= scan_i64(data, &mut pos).is_some();
        if pos >= data.len() || at(pos) != b':' {
            ok = false;
        }
        pos += 1;
        ok &= scan_u64(data, &mut pos).is_some();
        if pos >= data.len() || at(pos) != b'.' {
            ok = false;
        }
        pos += 1;
        ok &= scan_u64(data, &mut pos).is_some();
        if ok {
            return 50;
        }
    }
    for (native, _) in LRC_METADATA_CONV {
        let len = native.len();
        if at(offset + len) == b':' && data.get(offset..offset + len) == Some(native.as_bytes()) {
            return 40;
        }
    }
    5 // starts with '[' anyway
}

/// LRC lyrics demuxer (`ff_lrc_demuxer`).
#[derive(Debug, Default)]
pub struct LrcDemuxer {
    queue: SubQueue,
    ts_offset: i64,
    metadata: Dict,
}

impl LrcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Format metadata after `ff_lrc_metadata_conv` (native -> generic).
    #[must_use]
    pub fn metadata(&self) -> Vec<(String, String)> {
        self.metadata
            .elems
            .iter()
            .map(|(k, v)| {
                (
                    String::from_utf8_lossy(k).into_owned(),
                    String::from_utf8_lossy(v).into_owned(),
                )
            })
            .collect()
    }

    /// The `offset` metadata accumulate value (milliseconds).
    #[must_use]
    pub fn ts_offset(&self) -> i64 {
        self.ts_offset
    }

    /// Number of queued subtitle events after `read_header`.
    #[must_use]
    pub fn queued(&self) -> usize {
        self.queue.subs.len()
    }
}

impl InputFormat for LrcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "lrc"
    }

    fn long_name(&self) -> &'static str {
        "LRC lyrics"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        // avpriv_set_pts_info(st, 64, 1, AV_TIME_BASE)
        st.time_base = AVRational::new(1, AV_TIME_BASE as i32);
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_TEXT;

        self.ts_offset = 0;
        let mut eof = false;
        let mut line: Vec<u8> = Vec::new();
        loop {
            let pos = {
                let mut tracked = EofTracked { io, eof: &mut eof };
                if tracked.avio_eof() {
                    break;
                }
                read_line(&mut tracked, &mut line)
            };

            let header_offset = find_header(&line);
            if header_offset >= 0 {
                let clen = c_str(&line).len();
                let comma = line[..clen].iter().position(|&c| c == b':');
                let bracket = line[..clen].iter().position(|&c| c == b']');
                if let (Some(comma), Some(bracket)) = (comma, bracket) {
                    // C writes NUL over both delimiters and keeps using the
                    // original pointers: key is line.str+1, value comma+1.
                    let mut tmp = line.clone();
                    tmp[comma] = 0;
                    tmp[bracket] = 0;
                    let key = c_str(&tmp[1..]).to_vec();
                    let value = c_str(&tmp[comma + 1..]).to_vec();
                    let mut parsed: i64 = 0;
                    let mut parse_pos = 0usize;
                    let offset_ok = key == b"offset"
                        && scan_i64(&value, &mut parse_pos).is_some_and(|v| {
                            parsed = v;
                            true
                        });
                    if offset_ok {
                        self.ts_offset = parsed;
                    } else {
                        self.metadata.set(&key, Some(&value), false, false);
                    }
                    self.ts_offset = clip64(self.ts_offset, i64::MIN / 4, i64::MAX / 4);
                }
            } else {
                let ts_strlength = count_ts(&line);
                let mut ts_stroffset: i64 = 0;
                let mut ts_start: i64 = i64::MIN; // AV_NOPTS_VALUE
                loop {
                    let from = ts_stroffset.max(0) as usize;
                    let sub_p = line.get(from..).unwrap_or(&[]);
                    let incr = read_ts(sub_p, &mut ts_start);
                    if incr == 0 {
                        break;
                    }
                    ts_start = clip64(ts_start, i64::MIN / 4, i64::MAX / 4);
                    ts_stroffset += incr;
                    let payload_start = (ts_strlength.max(0) as usize).min(line.len());
                    let idx = self.queue.insert(&line[payload_start..]);
                    let sub = &mut self.queue.subs[idx];
                    sub.pos = pos;
                    sub.pts = ts_start.wrapping_sub(self.ts_offset);
                    sub.duration = -1;
                }
            }
        }

        self.queue.finalize();
        self.metadata = metadata_conv(
            std::mem::take(&mut self.metadata.elems),
            None,
            Some(LRC_METADATA_CONV),
        );

        ctx.format_name = "lrc".to_string();
        ctx.format_long_name = "LRC lyrics".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.queue.read_packet()
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.queue.seek(-1, i64::MIN, ts, i64::MAX, flags)
    }
}

// ---------------------------------------------------------------------------
// LRC muxer
// ---------------------------------------------------------------------------

/// `gmtime_r` + `strftime("%Y-%m-%dT%H:%M:%S")` for a UTC timestamp.
fn utc_datetime(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // civil_from_days (Howard Hinnant)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

/// `ff_dict_set_timestamp()`.
fn dict_set_timestamp(dict: &mut Dict, key: &[u8], timestamp: i64) -> Result<(), i32> {
    if timestamp < 0 {
        return Err(-22);
    }
    let mut text = utc_datetime(timestamp / AV_TIME_BASE);
    if timestamp % AV_TIME_BASE != 0 {
        text.push_str(&format!(".{:06}", timestamp % AV_TIME_BASE));
    }
    text.push('Z');
    dict.set(key, Some(text.as_bytes()), false, false);
    Ok(())
}

/// `ff_standardize_creation_time()`.
fn standardize_creation_time(dict: &mut Dict) -> Result<(), i32> {
    let Some(idx) = dict.get(b"creation_time") else {
        return Ok(());
    };
    let value = String::from_utf8_lossy(&dict.elems[idx].1).into_owned();
    let mut timestamp: i64 = 0;
    let ret = av_parse_time(&mut timestamp, &value, false);
    if ret >= 0 {
        dict_set_timestamp(dict, b"creation_time", timestamp)
    } else {
        Ok(())
    }
}

/// LRC lyrics muxer (`ff_lrc_muxer`).
#[derive(Debug)]
pub struct LrcMuxer {
    precision: i32,
    metadata: Dict,
}

impl Default for LrcMuxer {
    fn default() -> Self {
        Self {
            precision: 2,
            metadata: Dict::default(),
        }
    }
}

impl LrcMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `precision` AVOption (fractional timestamp digits, default 2).
    pub fn set_precision(&mut self, precision: i32) -> Result<(), i32> {
        if !(1..=6).contains(&precision) {
            return Err(-22);
        }
        self.precision = precision;
        Ok(())
    }

    /// Replace the metadata dictionary (AVFormatContext carries none here).
    pub fn set_metadata(&mut self, entries: &[(String, String)]) {
        self.metadata = Dict::default();
        for (k, v) in entries {
            self.metadata
                .set(k.as_bytes(), Some(v.as_bytes()), false, false);
        }
    }

    /// The metadata actually written, in dictionary order (after conversion
    /// and the `ve` tag handling).
    #[must_use]
    pub fn metadata(&self) -> Vec<(String, String)> {
        self.metadata
            .elems
            .iter()
            .map(|(k, v)| {
                (
                    String::from_utf8_lossy(k).into_owned(),
                    String::from_utf8_lossy(v).into_owned(),
                )
            })
            .collect()
    }
}

impl OutputFormat for LrcMuxer {
    fn name(&self) -> &'static str {
        "lrc"
    }

    fn long_name(&self) -> &'static str {
        "LRC lyrics"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first_mut() else {
            return Err(AVERROR_INVALIDDATA);
        };
        if st.codecpar.codec_id != AV_CODEC_ID_SUBRIP && st.codecpar.codec_id != AV_CODEC_ID_TEXT {
            // "Unsupported subtitle codec"
            return Err(-22);
        }
        // avpriv_set_pts_info(s->streams[0], 64, 1, AV_TIME_BASE)
        st.time_base = AVRational::new(1, AV_TIME_BASE as i32);

        // lrcenc.c ignores the return value of ff_standardize_creation_time().
        let _ = standardize_creation_time(&mut self.metadata);
        self.metadata = metadata_conv(
            std::mem::take(&mut self.metadata.elems),
            Some(LRC_METADATA_CONV),
            None,
        );
        if ctx.flags & rustmpeg_format_core::context::flags::BITEXACT == 0 {
            self.metadata
                .set(b"ve", Some(LIBAVFORMAT_VERSION.as_bytes()), false, false);
        } else {
            self.metadata.set(b"ve", None, false, false);
        }

        // The C loop rewrites '\n'/'\r' inside the dictionary values in place.
        for (_, value) in &mut self.metadata.elems {
            for c in value.iter_mut() {
                if *c == b'\n' || *c == b'\r' {
                    *c = b' ';
                }
            }
        }
        for (key, value) in &self.metadata.elems {
            if value.is_empty() {
                continue;
            }
            let mut out = Vec::with_capacity(key.len() + value.len() + 4);
            out.push(b'[');
            out.extend_from_slice(key);
            out.push(b':');
            out.extend_from_slice(value);
            out.extend_from_slice(b"]\n");
            let n = io.avio_write(&out)?;
            if n != out.len() {
                return Err(-5);
            }
        }
        io.avio_write(b"\n")?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.pts == i64::MIN {
            return Ok(());
        }
        let data = pkt.data();
        let mut end = data.len();
        while end > 0 && (data[end - 1] == b'\n' || data[end - 1] == b'\r') {
            end -= 1;
        }
        let mut line_start = 0usize;
        if line_start != end {
            while line_start < data.len()
                && (data[line_start] == b'\n' || data[line_start] == b'\r')
            {
                line_start += 1;
            }
        }

        let frac_mult: i64 = 10i64.pow(self.precision as u32);
        let mut line: Option<usize> = Some(line_start);
        while let Some(ls) = line {
            let region = &data[ls.min(end)..end];
            let next_line = region.iter().position(|&c| c == b'\n').map(|i| ls + i);
            let mut size = end.saturating_sub(ls);
            let next = if let Some(nl) = next_line {
                size = nl - ls;
                if nl > ls && data[nl - 1] == b'\r' {
                    size -= 1;
                }
                Some(nl + 1)
            } else {
                None
            };
            if size > 0 && data[ls] == b'[' {
                // "Subtitle starts with '[', may cause problems with LRC format."
            }

            // uint64_t abs_pts = FFABS64U(pkt->pts);
            let abs_pts: u64 = if pkt.pts < 0 {
                pkt.pts.unsigned_abs()
            } else {
                pkt.pts as u64
            };
            let minutes = abs_pts / (60 * AV_TIME_BASE as u64);
            let seconds = (abs_pts / AV_TIME_BASE as u64) % 60;
            let fraction = abs_pts % AV_TIME_BASE as u64;
            let rescaled = av_rescale_q(
                fraction as i64,
                AVRational::new(1, AV_TIME_BASE as i32),
                AVRational::new(1, frac_mult as i32),
            ) as u64;

            let mut out = Vec::new();
            out.extend_from_slice(if pkt.pts < 0 { b"[-" } else { b"[" });
            out.extend_from_slice(
                format!(
                    "{minutes:02}:{seconds:02}.{rescaled:0width$}",
                    width = self.precision as usize
                )
                .as_bytes(),
            );
            out.push(b']');
            out.extend_from_slice(&data[ls..ls + size]);
            out.push(b'\n');
            let n = io.avio_write(&out)?;
            if n != out.len() {
                return Err(-5);
            }
            line = next;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // lrcenc.c defines no write_trailer.
        Ok(())
    }
}
