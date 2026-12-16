//! MicroDVD subtitle demuxer and muxer - ports of
//! `libavformat/microdvddec.c` and `libavformat/microdvdenc.c`.
//!
//! The demuxer reads `{start_frame}{end_frame}text` events, derives the
//! stream time base from an optional leading frame-rate line
//! (`{1}{1}23.976`, default 23.976 fps = 2997/125), stores a
//! `{DEFAULT}{}` style line as codecpar extradata, and keeps each event's
//! byte position, frame-number PTS and frame-span duration in the shared
//! subtitles queue (sorted by PTS then position, missing durations filled
//! from the next event, duplicates dropped).
//!
//! The muxer writes the `{DEFAULT}{}` extradata line when present,
//! re-derives the stream time base from `avg_frame_rate` exactly like
//! `avpriv_set_pts_info(st, 64, framerate.num, framerate.den)`, and writes
//! `{pts}{pts+duration}payload\n` (or `{pts}{}payload\n` for a negative
//! duration).
//!
//! The `{y:i}` / `{Y:i}` / `{f:...}` tag interpretation lives in the
//! MicroDVD *decoder* (`libavcodec/microdvddec.c`), not in the format
//! layer ported here; the demuxer/muxer pass tags through verbatim, as C
//! does.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_MICRODVD};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    av_d2q, av_reduce, pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `MAX_LINESIZE` in microdvddec.c.
const MAX_LINESIZE: usize = 2048;

/// UTF-8 BOM skipped by probe/read_header.
const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

// ---------------------------------------------------------------------------
// Small C-runtime helpers (AVIO, sscanf subset, strcspn)
// ---------------------------------------------------------------------------

fn read_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `ff_get_line` (libavformat/aviobuf.c): reads up to `maxlen - 1` bytes,
/// keeping the line terminator, stopping after CR/LF/NUL. A consumed CR
/// that is not followed by LF is pushed back.
fn get_line(io: &mut dyn AvioRead, maxlen: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut c;
    loop {
        c = read_r8(io);
        if c != 0 && out.len() < maxlen - 1 {
            out.push(c);
        }
        if c == b'\n' || c == b'\r' || c == 0 {
            break;
        }
    }
    if c == b'\r' {
        let c2 = read_r8(io);
        if c2 != b'\n' && !io.avio_eof() {
            let _ = io.avio_seek(-1, 1);
        }
    }
    out
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// Minimal `sscanf` engine for the exact conversions microdvddec.c uses
/// (`%d`, `%*d`, `%c`, `%6lf`, literals). The input is a C string: a NUL
/// byte terminates it like it would in C.
struct Scan<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, i: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied().filter(|&b| b != 0)
    }

    fn lit(&mut self, b: u8) -> bool {
        if self.peek() == Some(b) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if is_space(c) {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    /// `%d`: optional sign and decimal digits.
    fn int(&mut self) -> Option<i32> {
        self.skip_ws();
        let start = self.i;
        let mut i = self.i;
        let mut neg = false;
        if let Some(c) = self.s.get(i).copied() {
            if c == b'+' || c == b'-' {
                neg = c == b'-';
                i += 1;
            }
        }
        let digits = i;
        while let Some(c) = self.s.get(i).copied() {
            if c.is_ascii_digit() {
                i += 1;
            } else {
                break;
            }
        }
        if i == digits {
            self.i = start;
            return None;
        }
        let mut v: i64 = 0;
        for &c in &self.s[digits..i] {
            v = v.saturating_mul(10).saturating_add(i64::from(c - b'0'));
        }
        if neg {
            v = -v;
        }
        self.i = i;
        // C `long` is 32-bit on the oracle platform: strtol clamps first.
        Some(v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    }

    /// `%c`: exactly one character, no whitespace skip.
    fn ch(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.i += 1;
        Some(c)
    }

    /// `%6lf`: whitespace skip, then at most six characters of a C float.
    fn float6(&mut self) -> Option<f64> {
        self.skip_ws();
        let field = self.s.get(self.i..(self.i + 6).min(self.s.len()))?;
        let mut end = 0usize;
        let mut i = 0usize;
        if field.get(i) == Some(&b'+') || field.get(i) == Some(&b'-') {
            i += 1;
        }
        let mut digits = 0usize;
        while field.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
            digits += 1;
        }
        if field.get(i) == Some(&b'.') {
            i += 1;
            while field.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
                digits += 1;
            }
        }
        if digits > 0 {
            if matches!(field.get(i), Some(b'e' | b'E')) {
                let e = i;
                i += 1;
                if matches!(field.get(i), Some(b'+' | b'-')) {
                    i += 1;
                }
                let mut ed = 0;
                while field.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                    ed += 1;
                }
                if ed == 0 {
                    i = e;
                }
            }
            end = i;
        }
        if end == 0 {
            return None;
        }
        let text = std::str::from_utf8(&field[..end]).ok()?;
        let v: f64 = text.parse().ok()?;
        self.i += end;
        Some(v)
    }
}

/// `ff_subtitles_next_line`: bytes to skip to reach the next line.
fn next_line(data: &[u8], start: usize) -> usize {
    let mut n = 0usize;
    while start + n < data.len() {
        let c = data[start + n];
        if c == b'\r' || c == b'\n' || c == 0 {
            break;
        }
        n += 1;
    }
    let mut p = start + n;
    while p < data.len() && data[p] == b'\r' {
        p += 1;
        n += 1;
    }
    if p < data.len() && data[p] == b'\n' {
        n += 1;
    }
    n
}

/// `sscanf(line, "{%d}{}%6lf", &frame, &fps)` or
/// `sscanf(line, "{%d}{%*d}%6lf", &frame, &fps)`: both must assign two
/// conversions.
fn scan_fps_line(line: &[u8]) -> Option<(i32, f64)> {
    let mut sc = Scan::new(line);
    if sc.lit(b'{') {
        if let Some(frame) = sc.int() {
            if sc.lit(b'}') && sc.lit(b'{') && sc.lit(b'}') {
                if let Some(fps) = sc.float6() {
                    return Some((frame, fps));
                }
            }
        }
    }
    let mut sc = Scan::new(line);
    if sc.lit(b'{') {
        if let Some(frame) = sc.int() {
            if sc.lit(b'}') && sc.lit(b'{') && sc.int().is_some() && sc.lit(b'}') {
                if let Some(fps) = sc.float6() {
                    return Some((frame, fps));
                }
            }
        }
    }
    None
}

/// `sscanf(line, "{DEFAULT}{}%c", &c) == 1`.
fn scan_default_line(line: &[u8]) -> bool {
    let mut sc = Scan::new(line);
    for &b in b"{DEFAULT}{}" {
        if !sc.lit(b) {
            return false;
        }
    }
    sc.ch().is_some()
}

/// `get_pts`: `sscanf(buf, "{%d}{%c", &frame, &c) == 2`.
fn get_pts(buf: &[u8]) -> i64 {
    let mut sc = Scan::new(buf);
    if sc.lit(b'{') {
        if let Some(frame) = sc.int() {
            if sc.lit(b'}') && sc.lit(b'{') && sc.ch().is_some() {
                return i64::from(frame);
            }
        }
    }
    AV_NOPTS_VALUE
}

/// `get_duration`: `sscanf(buf, "{%d}{%d}", &start, &end) == 2`.
fn get_duration(buf: &[u8]) -> i64 {
    let mut sc = Scan::new(buf);
    if sc.lit(b'{') {
        if let Some(start) = sc.int() {
            if sc.lit(b'}') && sc.lit(b'{') {
                if let Some(end) = sc.int() {
                    if sc.lit(b'}') {
                        return i64::from(end) - i64::from(start);
                    }
                }
            }
        }
    }
    -1
}

// ---------------------------------------------------------------------------
// FFDemuxSubtitlesQueue (libavformat/subtitles.c)
// ---------------------------------------------------------------------------

/// Port of `FFDemuxSubtitlesQueue` for a single stream (`SUB_SORT_TS_POS`,
/// duplicates dropped), plus `ff_subtitles_queue_seek`.
#[derive(Debug, Default)]
struct SubQueue {
    subs: Vec<AVPacket>,
    current: usize,
}

impl SubQueue {
    /// `ff_subtitles_queue_insert(..., merge = 0)`.
    fn insert(&mut self, data: &[u8]) -> &mut AVPacket {
        let mut p = AVPacket::new(data);
        p.flags |= pkt_flag::KEY;
        p.pts = 0;
        p.dts = 0;
        self.subs.push(p);
        self.subs.last_mut().unwrap()
    }

    /// `drop_dups`: same pts/duration/stream and equal C strings.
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
                    self.subs[i].duration =
                        self.subs[i + 1].pts.wrapping_sub(self.subs[i].pts);
                }
            }
        }
        self.drop_dups();
    }

    /// `ff_subtitles_queue_read_packet`.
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
        // search_sub_ts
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
        // Look back for overlapping subtitles.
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

/// `strcmp` on packet payloads (C strings, so stop at the first NUL).
fn c_str_eq(a: &[u8], b: &[u8]) -> bool {
    let ae = a.iter().position(|&x| x == 0).unwrap_or(a.len());
    let be = b.iter().position(|&x| x == 0).unwrap_or(b.len());
    a[..ae] == b[..be]
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

/// MicroDVD demuxer (`microdvd_read_header` + queue callbacks).
#[derive(Debug, Default)]
pub struct MicroDvdDemuxer {
    q: SubQueue,
    /// `MicroDVDContext.frame_rate` (user fallback, never set here).
    frame_rate: AVRational,
}

impl MicroDvdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `microdvd_probe`: three consecutive lines must look like MicroDVD
    /// events -> 100, else 0.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut ptr = 0usize;
        if data.len() >= 3 && data[..3] == BOM {
            ptr = 3;
        }
        for _ in 0..3 {
            if ptr > data.len() {
                return 0;
            }
            let line = &data[ptr..];
            if !scan_probe_line(line) {
                return 0;
            }
            ptr += next_line(data, ptr);
        }
        AVPROBE_SCORE_MAX
    }
}

/// The three probe `sscanf` alternatives (each requires the trailing `%c`).
fn scan_probe_line(line: &[u8]) -> bool {
    let mut sc = Scan::new(line);
    if sc.lit(b'{') && sc.int().is_some() && sc.lit(b'}') && sc.lit(b'{') && sc.lit(b'}')
        && sc.ch().is_some()
    {
        return true;
    }
    let mut sc = Scan::new(line);
    if sc.lit(b'{') && sc.int().is_some() && sc.lit(b'}') && sc.lit(b'{')
        && sc.int().is_some() && sc.lit(b'}') && sc.ch().is_some()
    {
        return true;
    }
    scan_default_line(line)
}

impl InputFormat for MicroDvdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "microdvd"
    }

    fn long_name(&self) -> &'static str {
        "MicroDVD subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Default 23.976 fps.
        let mut pts_info = AVRational::new(2997, 125);
        ctx.new_stream();
        let mut i = 0i32;
        let mut has_real_fps = false;

        while !io.avio_eof() {
            let pos = io.avio_tell();
            let line = get_line(io, MAX_LINESIZE);
            if line.is_empty() {
                break;
            }
            let start = if line.starts_with(&BOM) { 3 } else { 0 };
            // line[strcspn(line, "\r\n")] = 0;
            let end = line[start..]
                .iter()
                .position(|&b| b == b'\r' || b == b'\n')
                .map_or(line.len(), |p| p + start);
            let text = &line[start..end];
            if text.is_empty() {
                continue;
            }
            let first_lines = i < 3;
            i += 1;
            if first_lines {
                if let Some((frame, fps)) = scan_fps_line(text) {
                    if frame <= 1 && fps > 3.0 && fps < 100.0 {
                        pts_info = av_d2q(fps, 100_000);
                        has_real_fps = true;
                        continue;
                    }
                }
                if ctx.streams[0].codecpar.extradata.is_empty() && scan_default_line(text) {
                    ctx.streams[0].codecpar.extradata =
                        text.get(11..).map(<[u8]>::to_vec).unwrap_or_default();
                    continue;
                }
            }
            // SKIP_FRAME_ID twice.
            let mut p = 0usize;
            let mut ok = true;
            for _ in 0..2 {
                match text[p..].iter().position(|&b| b == b'}') {
                    Some(off) => p += off + 1,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            if p >= text.len() {
                continue;
            }
            let pts = get_pts(text);
            if pts == AV_NOPTS_VALUE {
                continue;
            }
            let duration = get_duration(text);
            let sub = self.q.insert(&text[p..]);
            sub.pos = pos;
            sub.pts = pts;
            sub.duration = duration;
        }

        self.q.finalize();
        if has_real_fps {
            self.frame_rate = pts_info;
        } else if self.frame_rate.num != 0 {
            pts_info = self.frame_rate;
        }
        // avpriv_set_pts_info(st, 64, pts_info.den, pts_info.num)
        set_pts_info(
            &mut ctx.streams[0].time_base,
            pts_info.den as u32,
            pts_info.num as u32,
        );
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_MICRODVD;
        ctx.format_name = "microdvd".to_string();
        ctx.format_long_name = "MicroDVD subtitle format".to_string();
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

/// `avpriv_set_pts_info` subset: `av_reduce` with `INT_MAX`, keeping the
/// old time base when reduction is inexact.
fn set_pts_info(tb: &mut AVRational, pts_num: u32, pts_den: u32) {
    let (num, den, exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if exact != 0 {
        *tb = AVRational::new(num, den);
    }
}

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

/// MicroDVD muxer (`microdvd_write_header` / `microdvd_write_packet`).
#[derive(Debug, Default)]
pub struct MicroDvdMuxer;

impl MicroDvdMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for MicroDvdMuxer {
    fn name(&self) -> &'static str {
        "microdvd"
    }

    fn long_name(&self) -> &'static str {
        "MicroDVD subtitle format"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let par = &ctx.streams[0].codecpar;
        let framerate = ctx.streams[0].avg_frame_rate;
        if !par.extradata.is_empty() {
            let _ = io.avio_write(b"{DEFAULT}{}");
            let _ = io.avio_write(&par.extradata);
            let _ = io.avio_write(b"\n");
        }
        // avpriv_set_pts_info(s->streams[0], 64, framerate.num, framerate.den)
        set_pts_info(
            &mut ctx.streams[0].time_base,
            framerate.num as u32,
            framerate.den as u32,
        );
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let _ = io.avio_write(format!("{{{}}}", pkt.pts).as_bytes());
        if pkt.duration < 0 {
            let _ = io.avio_write(b"{}");
        } else {
            let _ = io.avio_write(format!("{{{}}}", pkt.pts + pkt.duration).as_bytes());
        }
        let _ = io.avio_write(pkt.data());
        let _ = io.avio_write(b"\n");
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

    const SAMPLE: &[u8] =
        b"{1}{1}23.976\n{100}{200}Hello world\n{300}{400}Second line|with pipe\n{50}{80}Earlier event\n{500}{500}Same frame\n";

    #[test]
    fn probe_scores() {
        assert_eq!(MicroDvdDemuxer::probe_bytes(SAMPLE), 100);
        assert_eq!(MicroDvdDemuxer::probe_bytes(b"\xEF\xBB\xBF{1}{2}A\n{1}{2}B\n{1}{2}C\n"), 100);
        assert_eq!(MicroDvdDemuxer::probe_bytes(b"{1}{2}A\n{1}{2}B\n"), 0);
        assert_eq!(MicroDvdDemuxer::probe_bytes(b"not a microdvd file\n"), 0);
        // A DEFAULT line counts as an event for probing.
        assert_eq!(
            MicroDvdDemuxer::probe_bytes(b"{DEFAULT}{}Arial\n{1}{2}A\n{3}{4}B\n"),
            100
        );
    }

    #[test]
    fn header_packets_timebase() {
        let mut d = MicroDvdDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(SAMPLE);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MICRODVD);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
        assert_eq!(st.time_base, AVRational::new(125, 2997));
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 50);
        assert_eq!(p.dts, 50);
        assert_eq!(p.duration, 30);
        assert_eq!(p.pos, 67);
        assert_eq!(p.data(), b"Earlier event");
        assert!(p.is_key());
        assert_eq!(p.time_base, AVRational::new(125, 2997));
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 100);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 300);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 500);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn default_extradata_and_mux_roundtrip() {
        let input = b"{DEFAULT}{}Arial,20,0xFFFFFF\n{10}{20}Styled\n{30}{40}Second\n";
        let mut d = MicroDvdDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.extradata, b"Arial,20,0xFFFFFF");
        let mut packets = Vec::new();
        while let Ok(p) = d.read_packet(&mut ctx, &mut io) {
            packets.push(p);
        }
        let mut mux = MicroDvdMuxer::new();
        let mut mctx = AVFormatContext::new("out.sub");
        {
            let st = mctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_MICRODVD;
            st.codecpar.extradata = ctx.streams[0].codecpar.extradata.clone();
        }
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut mctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), input);
    }

    #[test]
    fn negative_duration_writes_empty_braces() {
        let input = b"{0}{10}A\n{20}{30}B\n{40}{}C\n";
        let mut d = MicroDvdDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(p) = d.read_packet(&mut ctx, &mut io) {
            packets.push(p);
        }
        assert_eq!(packets[2].duration, -1);
        let mut mux = MicroDvdMuxer::new();
        let mut mctx = AVFormatContext::new("out.sub");
        mctx.new_stream();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        assert_eq!(out.into_bytes(), input);
    }

    #[test]
    fn seek_to_pts() {
        let mut d = MicroDvdDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(SAMPLE);
        d.read_header(&mut ctx, &mut io).unwrap();
        d.read_seek(&mut ctx, &mut io, 300, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 300);
        d.read_seek(&mut ctx, &mut io, 100, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 100);
        assert_eq!(
            d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(),
            -38 // AVERROR(ENOSYS) for AVSEEK_FLAG_BYTE
        );
    }
}
