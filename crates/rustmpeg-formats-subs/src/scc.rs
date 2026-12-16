//! Scenarist SCC closed-caption demuxer and muxer - ports of
//! `libavformat/sccdec.c` and `libavformat/sccenc.c`.
//!
//! The demuxer reads `HH:MM:SS[:;]FF` timecodes (frame field * 33 ms in a
//! 1/1000 time base), converts each space-separated pair of hex words into
//! the EIA-608 packet payload `0xfc hi lo`, splits a caption when a
//! `9420` control code is followed by `942c`, and records packet position
//! and duration exactly like C (including the 12-byte prefix assumption
//! and `av_strtok` quirks).
//!
//! The muxer writes the `Scenarist_SCC V1.0` header and re-frames EIA-608
//! packet payloads (`0xfc hi lo` triples) into timecode lines, skipping
//! padding pairs (`0x80 0x80`) and packets without any real caption pair.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_EIA_608};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// Maximum subtitle line size in scc_read_header (`line[4096]`).
const MAX_LINE: usize = 4096;

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

fn read_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

fn read_r16le(io: &mut dyn AvioRead) -> u32 {
    let lo = u32::from(read_r8(io));
    let hi = u32::from(read_r8(io));
    lo | (hi << 8)
}

fn read_r16be(io: &mut dyn AvioRead) -> u32 {
    let hi = u32::from(read_r8(io));
    let lo = u32::from(read_r8(io));
    (hi << 8) | lo
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UtfType {
    Utf8,
    Utf16Le,
    Utf16Be,
}

/// `FFTextReader` (libavformat/subtitles.c): BOM sniffing, UTF-16 to
/// UTF-8 conversion, exact byte positions. SCC is ASCII in practice, but
/// the reader is shared with SAMI upstream, so the same semantics apply.
struct TextReader<'a> {
    pb: &'a mut dyn AvioRead,
    buf: [u8; 8],
    buf_pos: usize,
    buf_len: usize,
    utf: UtfType,
}

impl<'a> TextReader<'a> {
    /// `ff_text_init_avio`.
    fn new(pb: &'a mut dyn AvioRead) -> Self {
        let mut r = Self {
            pb,
            buf: [0; 8],
            buf_pos: 0,
            buf_len: 0,
            utf: UtfType::Utf8,
        };
        for _ in 0..2 {
            r.buf[r.buf_len] = read_r8(r.pb);
            r.buf_len += 1;
        }
        if r.buf[0] == 0xFF && r.buf[1] == 0xFE {
            r.utf = UtfType::Utf16Le;
            r.buf_pos += 2;
        } else if r.buf[0] == 0xFE && r.buf[1] == 0xFF {
            r.utf = UtfType::Utf16Be;
            r.buf_pos += 2;
        } else {
            r.buf[r.buf_len] = read_r8(r.pb);
            r.buf_len += 1;
            if r.buf[0] == 0xEF && r.buf[1] == 0xBB && r.buf[2] == 0xBF {
                r.buf_pos += 3;
            }
        }
        r
    }

    /// `ff_text_pos`.
    fn pos(&mut self) -> i64 {
        self.pb.avio_tell() - self.buf_len as i64 + self.buf_pos as i64
    }

    fn eof(&self) -> bool {
        self.buf_pos >= self.buf_len && self.pb.avio_eof()
    }

    fn read_utf16(&mut self) -> u32 {
        let be = self.utf == UtfType::Utf16Be;
        let next = |pb: &mut dyn AvioRead| if be { read_r16be(pb) } else { read_r16le(pb) };
        let mut val = next(self.pb);
        if (0xD800..=0xDBFF).contains(&val) {
            let hi = val - 0xD800;
            val = next(self.pb);
            if !(0xDC00..=0xDFFF).contains(&val) {
                return 0;
            }
            val = ((hi << 10) | (val - 0xDC00)) + 0x10000;
        } else if (0xDC00..=0xDFFF).contains(&val) {
            return 0;
        }
        val
    }

    /// `ff_text_r8`.
    fn r8(&mut self) -> u8 {
        if self.buf_pos < self.buf_len {
            let c = self.buf[self.buf_pos];
            self.buf_pos += 1;
            return c;
        }
        let val = match self.utf {
            UtfType::Utf8 => return read_r8(self.pb),
            UtfType::Utf16Le | UtfType::Utf16Be => self.read_utf16(),
        };
        if val == 0 {
            return 0;
        }
        self.buf_pos = 0;
        self.buf_len = 0;
        let mut tmp = [0u8; 4];
        let n = if val < 0x80 {
            tmp[0] = val as u8;
            1
        } else if val < 0x800 {
            tmp[0] = 0xC0 | (val >> 6) as u8;
            tmp[1] = 0x80 | (val & 0x3F) as u8;
            2
        } else if val < 0x10000 {
            tmp[0] = 0xE0 | (val >> 12) as u8;
            tmp[1] = 0x80 | ((val >> 6) & 0x3F) as u8;
            tmp[2] = 0x80 | (val & 0x3F) as u8;
            3
        } else {
            tmp[0] = 0xF0 | (val >> 18) as u8;
            tmp[1] = 0x80 | ((val >> 12) & 0x3F) as u8;
            tmp[2] = 0x80 | ((val >> 6) & 0x3F) as u8;
            tmp[3] = 0x80 | (val & 0x3F) as u8;
            4
        };
        for (k, &b) in tmp[..n].iter().enumerate() {
            self.buf[k] = b;
            self.buf_len = k + 1;
        }
        self.buf_pos = 1;
        self.buf[0]
    }

    /// `ff_text_peek_r8`.
    fn peek_r8(&mut self) -> u8 {
        if self.buf_pos < self.buf_len {
            return self.buf[self.buf_pos];
        }
        let c = self.r8();
        if !self.pb.avio_eof() {
            self.buf_pos = 0;
            self.buf_len = 1;
            self.buf[0] = c;
        }
        c
    }
}

/// `ff_subtitles_read_line`: reads one line without its line terminator,
/// consuming CR/LF. Returns the length, or AVERROR_INVALIDDATA on an
/// embedded NUL before EOF.
fn read_line(tr: &mut TextReader<'_>, buf: &mut Vec<u8>, size: usize) -> i64 {
    if size == 0 {
        return 0;
    }
    buf.clear();
    let mut cur = 0usize;
    while cur + 1 < size {
        let c = tr.r8();
        if c == 0 {
            return if tr.eof() {
                cur as i64
            } else {
                i64::from(AVERROR_INVALIDDATA)
            };
        }
        if c == b'\r' || c == b'\n' {
            break;
        }
        buf.push(c);
        cur += 1;
    }
    while tr.peek_r8() == b'\r' {
        tr.r8();
    }
    if tr.peek_r8() == b'\n' {
        tr.r8();
    }
    cur as i64
}

/// `av_strtok`: returns the start offset of the next token and updates
/// `saveptr` to the byte after the delimiter that terminated it.
fn av_strtok(line: &[u8], s: usize, saveptr: &mut Option<usize>) -> Option<usize> {
    let mut p = s;
    while p < line.len() && line[p] == b' ' {
        p += 1;
    }
    if p >= line.len() {
        *saveptr = Some(p);
        return None;
    }
    let tok = p;
    while p < line.len() && line[p] != b' ' {
        p += 1;
    }
    if p < line.len() {
        p += 1;
    }
    *saveptr = Some(p);
    Some(tok)
}

/// `av_strncasecmp` on the C string starting at `p` (NUL-terminated at the
/// next space in our un-mutated line copy).
fn prefix_eq_ci(line: &[u8], p: usize, pat: &[u8]) -> bool {
    let end = line[p.min(line.len())..]
        .iter()
        .position(|&b| b == b' ')
        .map_or(line.len(), |o| p + o);
    let tok = &line[p.min(line.len())..end];
    if tok.len() < pat.len() {
        return false;
    }
    tok[..pat.len()].eq_ignore_ascii_case(pat)
}

/// `convert(uint8_t x)` - note the uint8_t arithmetic wraps.
fn convert(x: u8) -> u8 {
    if x >= b'a' {
        x.wrapping_sub(b'a' - 10)
    } else if x >= b'A' {
        x.wrapping_sub(b'A' - 10)
    } else {
        x.wrapping_sub(b'0')
    }
}

/// `av_sscanf(line, "%d:%d:%d%*[:;]%d", ...) == 4`.
fn scan_timecode(line: &[u8]) -> Option<(i32, i32, i32, i32)> {
    let mut i = 0usize;
    let int = |i: &mut usize| -> Option<i32> {
        while *i < line.len() && is_space(line[*i]) {
            *i += 1;
        }
        let start = *i;
        let mut neg = false;
        if *i < line.len() && (line[*i] == b'+' || line[*i] == b'-') {
            neg = line[*i] == b'-';
            *i += 1;
        }
        let digits = *i;
        while *i < line.len() && line[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == digits {
            *i = start;
            return None;
        }
        let mut v: i64 = 0;
        for &c in &line[digits..*i] {
            v = v.saturating_mul(10).saturating_add(i64::from(c - b'0'));
        }
        Some(if neg { -v } else { v }.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    };
    let hh = int(&mut i)?;
    if line.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let mm = int(&mut i)?;
    if line.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let ss = int(&mut i)?;
    // %*[:;]
    match line.get(i) {
        Some(b':' | b';') => i += 1,
        _ => return None,
    }
    let fs = int(&mut i)?;
    Some((hh, mm, ss, fs))
}

// ---------------------------------------------------------------------------
// FFDemuxSubtitlesQueue
// ---------------------------------------------------------------------------

/// Port of `FFDemuxSubtitlesQueue` for a single stream.
#[derive(Debug, Default)]
struct SubQueue {
    subs: Vec<AVPacket>,
    current: usize,
}

impl SubQueue {
    /// `ff_subtitles_queue_insert(..., merge = 0)`.
    fn insert(&mut self, event: &[u8]) -> usize {
        let mut p = AVPacket::new(event);
        p.flags |= pkt_flag::KEY;
        p.pts = 0;
        p.dts = 0;
        self.subs.push(p);
        self.subs.len() - 1
    }

    fn drop_dups(&mut self) {
        let mut kept: Vec<AVPacket> = Vec::with_capacity(self.subs.len());
        for p in self.subs.drain(..) {
            if let Some(last) = kept.last() {
                if p.pts == last.pts
                    && p.duration == last.duration
                    && p.stream_index == last.stream_index
                    && c_str_eq(p.data(), last.data())
                {
                    continue;
                }
            }
            kept.push(p);
        }
        self.subs = kept;
    }

    /// `ff_subtitles_queue_finalize`.
    fn finalize(&mut self) {
        if self.subs.is_empty() {
            return;
        }
        self.subs.sort_by(|a, b| {
            if a.pts == b.pts {
                a.pos.cmp(&b.pos)
            } else {
                a.pts.cmp(&b.pts)
            }
        });
        let n = self.subs.len();
        for i in 0..n {
            if self.subs[i].duration < 0 && i < n - 1 {
                let diff = self.subs[i + 1].pts.wrapping_sub(self.subs[i].pts) as u64;
                if diff <= i64::MAX as u64 {
                    self.subs[i].duration = self.subs[i + 1].pts.wrapping_sub(self.subs[i].pts);
                }
            }
        }
        self.drop_dups();
    }

    fn read_packet(&mut self) -> Result<AVPacket, i32> {
        if self.current == self.subs.len() {
            return Err(AVERROR_EOF);
        }
        let mut p = self.subs[self.current].clone();
        p.dts = p.pts;
        self.current += 1;
        Ok(p)
    }

    /// `ff_subtitles_queue_seek`.
    fn seek(&mut self, ts: i64, by_bytes: bool) -> Result<(), i32> {
        const AVSEEK_FLAG_BYTE: i32 = 2;
        const AVSEEK_FLAG_FRAME: i32 = 8;
        const ERANGE: i32 = -34;
        const ENOSYS: i32 = -38;
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        let (min_ts, max_ts) = (ts, ts);
        if flags & AVSEEK_FLAG_BYTE != 0 {
            return Err(ENOSYS);
        }
        if flags & AVSEEK_FLAG_FRAME != 0 {
            if ts < 0 || ts >= self.subs.len() as i64 {
                return Err(ERANGE);
            }
            self.current = ts as usize;
            return Ok(());
        }
        if self.subs.is_empty() {
            return Err(ERANGE);
        }
        let (mut s1, mut s2) = (0usize, self.subs.len() - 1);
        let mut idx = loop {
            if s1 == s2 {
                break s1;
            }
            if s1 == s2 - 1 {
                break if self.subs[s1].pts <= self.subs[s2].pts { s1 } else { s2 };
            }
            let mid = (s1 + s2) / 2;
            if self.subs[mid].pts <= ts {
                s1 = mid;
            } else {
                s2 = mid;
            }
        };
        let mut i = idx;
        while i < self.subs.len() && self.subs[i].pts < min_ts {
            idx = i;
            i += 1;
        }
        let mut i = idx as i64;
        while i > 0 && self.subs[i as usize].pts > max_ts {
            idx = i as usize;
            i -= 1;
        }
        let ts_selected = self.subs[idx].pts;
        if ts_selected < min_ts || ts_selected > max_ts {
            return Err(ERANGE);
        }
        let mut i = idx as i64 - 1;
        while i >= 0 {
            let sub = &self.subs[i as usize];
            if sub.duration <= 0 {
                i -= 1;
                continue;
            }
            if sub.pts >= min_ts && sub.pts > ts_selected - sub.duration {
                idx = i as usize;
                i -= 1;
            } else {
                break;
            }
        }
        self.current = idx;
        Ok(())
    }
}

fn c_str_eq(a: &[u8], b: &[u8]) -> bool {
    let ae = a.iter().position(|&x| x == 0).unwrap_or(a.len());
    let be = b.iter().position(|&x| x == 0).unwrap_or(b.len());
    a[..ae] == b[..be]
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

/// SCC demuxer.
#[derive(Debug, Default)]
pub struct SccDemuxer {
    q: SubQueue,
}

impl SccDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `scc_probe`: skip leading CR/LF, then the 18 bytes
    /// `Scenarist_SCC V1.0` -> 100.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut tr = TextReader::new(&mut io);
        while tr.peek_r8() == b'\r' || tr.peek_r8() == b'\n' {
            tr.r8();
        }
        let mut buf = [0u8; 18];
        for b in &mut buf {
            *b = tr.r8();
        }
        if buf == *b"Scenarist_SCC V1.0" {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }
}

impl InputFormat for SccDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "scc"
    }

    fn long_name(&self) -> &'static str {
        "Scenarist Closed Captions"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tr = TextReader::new(io);
        ctx.new_stream();
        // avpriv_set_pts_info(st, 64, 1, 1000)
        ctx.streams[0].time_base = AVRational::new(1, 1000);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_EIA_608;

        let mut sub_idx: Option<usize> = None;
        let mut out = [0u8; 4096];

        loop {
            let mut pos = tr.pos();
            let mut line: Vec<u8> = Vec::new();
            let len = read_line(&mut tr, &mut line, MAX_LINE);
            if len <= 13 {
                if tr.eof() {
                    break;
                }
                continue;
            }
            let Some((hh, mm, ss, fs)) = scan_timecode(&line) else {
                continue;
            };
            let mut ts: i64 =
                (i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss)) * 1000
                    + i64::from(fs) * 33;
            if let Some(idx) = sub_idx {
                self.q.subs[idx].duration = ts - self.q.subs[idx].pts;
            }

            let mut lline: Option<usize> = Some(12);
            let mut saveptr: Option<usize> = None;
            let mut i = 0usize;
            while i < 4095 {
                let tok = match lline {
                    Some(s) => av_strtok(&line, s, &mut saveptr),
                    None => match saveptr {
                        Some(s) => av_strtok(&line, s, &mut saveptr),
                        None => None,
                    },
                };
                let Some(tok_start) = tok else {
                    break;
                };
                let tok_end = line[tok_start..]
                    .iter()
                    .position(|&b| b == b' ')
                    .map_or(line.len(), |o| tok_start + o);
                if tok_end - tok_start < 4 {
                    break;
                }
                let c1 = line[tok_start];
                let c2 = line[tok_start + 1];
                let c3 = line[tok_start + 2];
                let c4 = line[tok_start + 3];
                let o1 = convert(c2) | (convert(c1) << 4);
                let o2 = convert(c4) | (convert(c3) << 4);
                lline = None;
                if i > 12
                    && o1 == 0x94
                    && o2 == 0x20
                    && saveptr.is_some()
                    && !prefix_eq_ci(&line, saveptr.unwrap(), b"942f")
                    && prefix_eq_ci(&line, saveptr.unwrap(), b"942c")
                {
                    let idx = self.q.insert(&out[..i]);
                    {
                        let sub = &mut self.q.subs[idx];
                        sub.pos = pos;
                        pos += i as i64;
                        sub.pts = ts;
                        sub.duration = i as i64 * 11;
                        ts += sub.duration;
                    }
                    // C's `sub` pointer is overwritten by the insert after
                    // the token loop, so it is deliberately not stored here.
                    i = 0;
                }
                out[i] = 0xfc;
                out[i + 1] = o1;
                out[i + 2] = o2;
                i += 3;
            }

            let idx = self.q.insert(&out[..i]);
            {
                let sub = &mut self.q.subs[idx];
                sub.pos = pos;
                sub.pts = ts;
            }
            sub_idx = Some(idx);
        }

        self.q.finalize();
        ctx.format_name = "scc".to_string();
        ctx.format_long_name = "Scenarist Closed Captions".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut p = self.q.read_packet()?;
        p.time_base = ctx.streams[0].time_base;
        Ok(p)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        self.q.seek(ts, by_bytes)
    }
}

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

/// SCC muxer.
#[derive(Debug, Default)]
pub struct SccMuxer {
    prev: (i32, i32, i32, i32),
    inside: bool,
    n: i32,
}

impl SccMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn write_timecode(io: &mut dyn AvioWrite, h: i32, m: i32, s: i32, f: i32) {
        let _ = io.avio_write(format!("\n{h:02}:{m:02}:{s:02}:{f:02}\t").as_bytes());
    }
}

impl OutputFormat for SccMuxer {
    fn name(&self) -> &'static str {
        "scc"
    }

    fn long_name(&self) -> &'static str {
        "Scenarist Closed Captions"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        // avpriv_set_pts_info(avf->streams[0], 64, 1, 1000)
        ctx.streams[0].time_base = AVRational::new(1, 1000);
        let _ = io.avio_write(b"Scenarist_SCC V1.0\n");
        self.prev = (-1, -1, -1, -1);
        self.inside = false;
        self.n = 0;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let pts = pkt.pts;
        if pts == AV_NOPTS_VALUE {
            return Ok(());
        }
        let data = pkt.data();
        let size = data.len() as i64;
        let h = (pts / 3_600_000) as i32;
        let m = (pts / 60_000 % 60) as i32;
        let s = (pts / 1000 % 60) as i32;
        let f = ((pts % 1000) as i32) / 33;

        let mut i: i64 = 0;
        while i < size - 2 {
            let k = i as usize;
            if data[k] == 0xfc && (data[k + 1] != 0x80 || data[k + 2] != 0x80) {
                break;
            }
            i += 3;
        }
        if i >= size - 2 {
            return Ok(());
        }

        let (ph, pm, ps, pf) = self.prev;
        if !self.inside && (ph != h || pm != m || ps != s || pf != f) {
            Self::write_timecode(io, h, m, s, f);
            self.inside = true;
        }
        let mut i: i64 = 0;
        while i < size {
            if i + 3 > size {
                break;
            }
            let k = i as usize;
            if data[k] != 0xfc || (data[k + 1] == 0x80 && data[k + 2] == 0x80) {
                i += 3;
                continue;
            }
            if !self.inside {
                Self::write_timecode(io, h, m, s, f);
                self.inside = true;
            }
            if self.n > 0 {
                let _ = io.avio_write(b" ");
            }
            let _ = io.avio_write(format!("{:02x}{:02x}", data[k + 1], data[k + 2]).as_bytes());
            self.n += 1;
            i += 3;
        }
        if self.inside && (ph != h || pm != m || ps != s || pf != f) {
            let _ = io.avio_write(b"\n");
            self.n = 0;
            self.inside = false;
        }
        self.prev = (h, m, s, f);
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

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    const BASIC: &[u8] = b"Scenarist_SCC V1.0\n\n00:00:01:00\t9420 9420 94ae 94ae 9470 9470 91d0 91d0 97a1 97a1 c8e5 e86c ef20 942c 942c\n\n00:00:04:00\t942c 942c\n";

    #[test]
    fn probe_scores() {
        assert_eq!(SccDemuxer::probe_bytes(BASIC), 100);
        assert_eq!(SccDemuxer::probe_bytes(b"\r\n\r\nScenarist_SCC V1.0\n"), 100);
        assert_eq!(SccDemuxer::probe_bytes(b"Scenarist_SCC V2.0\n"), 0);
        assert_eq!(SccDemuxer::probe_bytes(b"short"), 0);
    }

    #[test]
    fn packets_and_positions() {
        let mut d = SccDemuxer::new();
        let mut ctx = AVFormatContext::new("t.scc");
        let mut io = MemoryIo::from_slice(BASIC);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_EIA_608);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1000);
        assert_eq!(p.dts, 1000);
        assert_eq!(p.duration, 3000);
        assert_eq!(p.pos, 20);
        assert_eq!(p.data().len(), 45);
        assert_eq!(&p.data()[..6], &[0xfc, 0x94, 0x20, 0xfc, 0x94, 0x20]);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 4000);
        assert_eq!(p.duration, 0);
        assert_eq!(p.pos, 108);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn split_on_9420_then_942c() {
        let input = b"Scenarist_SCC V1.0\n\n00:00:01:00\t9420 9420 94ae 94ae 9470 9420 942c 942c\n\n00:00:05:00\t942c 942c\n";
        let mut d = SccDemuxer::new();
        let mut ctx = AVFormatContext::new("t.scc");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos, p.data().len()), (1000, 165, 20, 15));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos, p.data().len()), (1165, 3835, 35, 9));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.pos), (5000, 73));
    }

    #[test]
    fn mux_roundtrip() {
        let mut d = SccDemuxer::new();
        let mut ctx = AVFormatContext::new("t.scc");
        let mut io = MemoryIo::from_slice(BASIC);
        d.read_header(&mut ctx, &mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(p) = d.read_packet(&mut ctx, &mut io) {
            packets.push(p);
        }
        let mut mux = SccMuxer::new();
        let mut mctx = AVFormatContext::new("out.scc");
        mctx.new_stream();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut mctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), BASIC);
    }

    #[test]
    fn short_token_stops_pair_loop() {
        // av_strtok NUL-terminates tokens, so "%c%c%c%c" on a 2-char token
        // fails and the pair loop stops (the remainder is dropped).
        let input = b"Scenarist_SCC V1.0\n\n00:00:01:00\t9420 94\n\n00:00:02:00\t942c 942c\n";
        let mut d = SccDemuxer::new();
        let mut ctx = AVFormatContext::new("t.scc");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1000);
        assert_eq!(p.duration, 1000);
        assert_eq!(p.data(), b"\xfc\x94\x20");
    }

    #[test]
    fn mux_padding_only_packet_writes_nothing() {
        let mut mux = SccMuxer::new();
        let mut mctx = AVFormatContext::new("out.scc");
        mctx.new_stream();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        let mut p = AVPacket::new(&[0xfc, 0x80, 0x80, 0xfc, 0x80, 0x80]);
        p.pts = 1000;
        mux.write_packet(&mut mctx, &mut out, &p).unwrap();
        assert_eq!(out.into_bytes(), b"Scenarist_SCC V1.0\n");
    }

    #[test]
    fn mux_same_timecode_appends_to_open_line() {
        let mut mux = SccMuxer::new();
        let mut mctx = AVFormatContext::new("out.scc");
        mctx.new_stream();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        for pts in [1000i64, 1000, 2000] {
            let mut p = AVPacket::new(&[0xfc, 0x94, 0x20]);
            p.pts = pts;
            mux.write_packet(&mut mctx, &mut out, &p).unwrap();
        }
        let text = String::from_utf8(out.into_bytes()).unwrap();
        assert_eq!(
            text,
            "Scenarist_SCC V1.0\n\n00:00:01:00\t9420\n\n00:00:01:00\t9420 9420\n"
        );
    }
}
