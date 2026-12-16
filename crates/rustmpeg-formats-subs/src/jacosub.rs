//! JACOsub subtitle demuxer and muxer - ports of
//! `libavformat/jacosubdec.c` and `libavformat/jacosubenc.c`.
//!
//! The demuxer collects `#SHIFT` / `#TIMERES` compiler directives into
//! codecpar extradata (`#S ...` / `#T ...` lines, in file order), queues
//! timed lines (`H:MM:SS.ff H:MM:SS.ff text` and `@start @end text`,
//! including `\`-continued lines merged onto the previous event), and only
//! after the whole script has been read resolves each packet's PTS and
//! duration from its payload text using the final SHIFT and TIMERES
//! values (time base 1/100).
//!
//! The muxer writes the extradata verbatim followed by every packet
//! payload (`ff_raw_write_packet`).
//!
//! P[ALETTE] and the other directives are parsed but have no effect, as in
//! C; only SHIFT and TIMERES are retained in the header.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_JACOSUB};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AVERROR_EOF};

/// `AVPROBE_SCORE_EXTENSION + 1`.
pub const AVPROBE_SCORE_EXTENSION_PLUS1: i32 = 51;

/// `JSS_MAX_LINESIZE`.
const JSS_MAX_LINESIZE: usize = 512;

/// Max header (extradata) size: `av_bprint_init(&header, ..., 4096)`.
const HEADER_MAX: usize = 4096;

const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

/// `cmds[]` from jacosubdec.c.
const CMDS: [&str; 10] = [
    "CLOCKPAUSE",
    "DIRECTIVE",
    "FONT",
    "HRES",
    "INCLUDE",
    "PALETTE",
    "QUANTIZE",
    "RAMP",
    "SHIFT",
    "TIMERES",
];

// ---------------------------------------------------------------------------
// C-runtime helpers
// ---------------------------------------------------------------------------

fn read_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `ff_get_line`: keeps the line terminator, stops after CR/LF/NUL, at most
/// `maxlen - 1` stored bytes; a lone CR is pushed back.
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

/// `jss_whitespace`: ' ' or '\t'..'\r'.
fn jss_whitespace(c: u8) -> bool {
    c == b' ' || (b'\t'..=b'\r').contains(&c)
}

fn skip_ws_at(s: &[u8], mut p: usize) -> usize {
    while p < s.len() && jss_whitespace(s[p]) {
        p += 1;
    }
    p
}

/// `av_toupper` for ASCII.
fn toupper(c: u8) -> u8 {
    c.to_ascii_uppercase()
}

/// `av_strncasecmp(a, b, n) == 0`, with C string semantics.
fn strncasecmp_eq(a: &[u8], b: &[u8], n: usize) -> bool {
    for k in 0..n {
        let ca = a.get(k).copied().unwrap_or(0).to_ascii_lowercase();
        let cb = b.get(k).copied().unwrap_or(0).to_ascii_lowercase();
        if ca != cb {
            return false;
        }
        if ca == 0 {
            return true;
        }
    }
    true
}

/// `ff_subtitles_next_line`.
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

/// `strtol(p, NULL, 10)` as on the oracle platform (Windows/MinGW: `long`
/// is 32-bit, so values clamp to LONG_MIN/LONG_MAX).
fn strtol10(s: &[u8]) -> i64 {
    let mut i = 0usize;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    let mut any = false;
    while i < s.len() && s[i].is_ascii_digit() {
        any = true;
        v = v.saturating_mul(10).saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if !any {
        return 0;
    }
    let v = if neg { -v } else { v };
    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX))
}

/// Minimal `sscanf` engine for the conversions jacosubdec.c uses: `%u`
/// (and suppressed `%*u`), `%d`, `%c`, `%n`, literal characters, the
/// whitespace directive and a one-character scanset `%*1[.:]`.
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

    /// The scanf whitespace directive: consume zero or more whitespace.
    fn space(&mut self) {
        while let Some(c) = self.peek() {
            if is_space(c) {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    /// `%d` / `%u` numeric conversion (shared: optional sign + digits).
    /// Returns the value with C `strtol`/`strtoul` semantics.
    fn integer(&mut self) -> Option<i64> {
        self.space();
        let mut i = self.i;
        let mut neg = false;
        if let Some(&c) = self.s.get(i) {
            if c == b'+' || c == b'-' {
                neg = c == b'-';
                i += 1;
            }
        }
        let digits = i;
        while self.s.get(i).is_some_and(|c| c.is_ascii_digit()) {
            i += 1;
        }
        if i == digits {
            return None;
        }
        let mut v: i64 = 0;
        for &c in &self.s[digits..i] {
            v = v.saturating_mul(10).saturating_add(i64::from(c - b'0'));
        }
        self.i = i;
        Some(if neg { -v } else { v })
    }

    fn int(&mut self) -> Option<i32> {
        // C `long` is 32-bit on the oracle platform: strtol clamps before
        // the assignment to int.
        self.integer()
            .map(|v| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    }

    fn uint(&mut self) -> Option<u32> {
        // strtoul semantics with a 32-bit unsigned long.
        self.integer().map(|v| {
            if v >= 0 {
                v.min(i64::from(u32::MAX)) as u32
            } else {
                let mag = v.unsigned_abs().min(u64::from(u32::MAX)) as u32;
                mag.wrapping_neg()
            }
        })
    }

    /// `%c`: one character, no whitespace skipping.
    fn ch(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.i += 1;
        Some(c)
    }

    /// `%*1[.:]`: one character from the set, suppressed.
    fn scanset_dot_colon(&mut self) -> bool {
        match self.peek() {
            Some(b'.' | b':') => {
                self.i += 1;
                true
            }
            _ => false,
        }
    }
}

/// `timed_line(ptr)`.
fn timed_line(ptr: &[u8]) -> bool {
    // "%*u:%*u:%*u.%*u %*u:%*u:%*u.%*u %c"
    let mut sc = Scan::new(ptr);
    let mut ok = true;
    'groups: for _ in 0..2 {
        for sep in [b':', b':', b'.'] {
            if sc.uint().is_none() || !sc.lit(sep) {
                ok = false;
                break 'groups;
            }
        }
        if sc.uint().is_none() {
            ok = false;
            break;
        }
    }
    if ok {
        sc.space();
        if sc.ch().is_some() {
            return true;
        }
    }
    // "@%u @%u %c" with fs < fe
    let mut sc = Scan::new(ptr);
    if sc.lit(b'@') {
        if let Some(fs) = sc.uint() {
            sc.space();
            if sc.lit(b'@') {
                if let Some(fe) = sc.uint() {
                    sc.space();
                    if sc.ch().is_some() && fs < fe {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// `get_jss_cmd(k)`: index into CMDS by upper-cased first letter.
fn get_jss_cmd(k: u8) -> Option<usize> {
    let k = toupper(k);
    CMDS.iter().position(|cmd| k == cmd.as_bytes()[0])
}

/// `get_shift(timeres, buf)`.
fn get_shift(timeres: u32, buf: &[u8]) -> i32 {
    let mut sc = Scan::new(buf);
    let mut vals = [0i32; 4];
    let mut n = 0usize;
    for (k, slot) in vals.iter_mut().enumerate() {
        if k > 0 && !sc.scanset_dot_colon() {
            break;
        }
        match sc.int() {
            Some(v) => {
                *slot = v;
                n += 1;
            }
            None => break,
        }
    }
    let mut h = i64::from(vals[0]);
    let mut m = i64::from(vals[1]);
    let mut s = i64::from(vals[2]);
    let mut d = i64::from(vals[3]);
    if h == i64::from(i32::MIN) {
        return 0;
    }
    let mut sign = 1i64;
    if buf.first() == Some(&b'-') || h < 0 {
        sign = -1;
        h = h.abs();
    }
    if n == 1 {
        h = 0;
    }
    if n <= 2 {
        s = m;
        m = h;
        h = 0;
    }
    if n <= 3 {
        d = s;
        s = m;
        m = h;
        h = 0;
    }
    let ret = h * 3600 + m * 60 + s;
    if ret.abs() > (i64::MAX - d.abs()) / i64::from(timeres) {
        return 0;
    }
    let ret = sign * (ret * i64::from(timeres) + d);
    if i64::from(ret as i32) != ret {
        return 0;
    }
    ret as i32
}

/// `read_ts`: parse the timestamp prefix of a queued payload and return
/// `(pts, duration)` in the 1/100 stream time base.
fn read_ts(timeres: u32, shift: i32, buf: &[u8]) -> Option<(i64, i64)> {
    let mut sc = Scan::new(buf);
    let (ts_start, ts_end) = 'parsed: {
        let mut vals = [0u32; 8];
        let mut full = true;
        for group in 0..2 {
            for (k, sep) in [b':', b':', b'.'].into_iter().enumerate() {
                match sc.uint() {
                    Some(v) => vals[group * 4 + k] = v,
                    None => {
                        full = false;
                        break;
                    }
                }
                if !sc.lit(sep) {
                    full = false;
                    break;
                }
            }
            if !full {
                break;
            }
            match sc.uint() {
                Some(v) => vals[group * 4 + 3] = v,
                None => {
                    full = false;
                    break;
                }
            }
        }
        if full {
            sc.space(); // " %n" (the space is a directive, %n always succeeds)
            let base_s = vals[0]
                .wrapping_mul(3600)
                .wrapping_add(vals[1].wrapping_mul(60))
                .wrapping_add(vals[2]);
            let ts_start = base_s.wrapping_mul(timeres).wrapping_add(vals[3]) as i32;
            let base_e = vals[4]
                .wrapping_mul(3600)
                .wrapping_add(vals[5].wrapping_mul(60))
                .wrapping_add(vals[6]);
            let ts_end = base_e.wrapping_mul(timeres).wrapping_add(vals[7]) as i32;
            break 'parsed (ts_start, ts_end);
        }
        // "@%u @%u %n"
        let mut sc = Scan::new(buf);
        if sc.lit(b'@') {
            if let Some(a) = sc.uint() {
                sc.space();
                if sc.lit(b'@') {
                    if let Some(b) = sc.uint() {
                        sc.space();
                        break 'parsed (a as i32, b as i32);
                    }
                }
            }
        }
        return None;
    };
    let start = (i64::from(ts_start) + i64::from(shift)) * 100 / i64::from(timeres);
    let end = (i64::from(ts_end) + i64::from(shift)) * 100 / i64::from(timeres);
    Some((start, end - start))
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
    /// `ff_subtitles_queue_insert(q, event, len, merge)`.
    fn insert(&mut self, event: &[u8], merge: bool) -> &mut AVPacket {
        if merge && !self.subs.is_empty() {
            let last = self.subs.last_mut().unwrap();
            let mut data = last.data().to_vec();
            data.extend_from_slice(event);
            last.buf = Some(rustmpeg_util::AVBuffer::from_bytes(&data));
            last.offset = 0;
            return last;
        }
        let mut p = AVPacket::new(event);
        p.flags |= pkt_flag::KEY;
        p.pts = 0;
        p.dts = 0;
        self.subs.push(p);
        self.subs.last_mut().unwrap()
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

    /// `ff_subtitles_queue_finalize` (SUB_SORT_TS_POS, no duplicate keep).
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

/// JACOsub demuxer.
#[derive(Debug)]
pub struct JacoSubDemuxer {
    q: SubQueue,
    shift: i32,
    timeres: u32,
}

impl Default for JacoSubDemuxer {
    fn default() -> Self {
        Self {
            q: SubQueue::default(),
            shift: 0,
            timeres: 30,
        }
    }
}

impl JacoSubDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `jacosub_probe`: first non-comment, non-blank line must be timed
    /// -> 51 (AVPROBE_SCORE_EXTENSION + 1).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut ptr = 0usize;
        if data.len() >= 3 && data[..3] == BOM {
            ptr = 3;
        }
        while ptr < data.len() {
            ptr = skip_ws_at(data, ptr);
            if ptr >= data.len() {
                return 0;
            }
            if data[ptr] != b'#' && data[ptr] != b'\n' {
                return if timed_line(&data[ptr..]) {
                    AVPROBE_SCORE_EXTENSION_PLUS1
                } else {
                    0
                };
            }
            ptr += next_line(data, ptr);
        }
        0
    }
}

impl InputFormat for JacoSubDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "jacosub"
    }

    fn long_name(&self) -> &'static str {
        "JACOsub subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        // avpriv_set_pts_info(st, 64, 1, 100)
        ctx.streams[0].time_base = AVRational::new(1, 100);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_JACOSUB;

        self.timeres = 30;
        self.shift = 0;
        let mut header: Vec<u8> = Vec::new();
        let mut header_overflow = false;
        let mut shift_set = false;
        let mut merge_line = false;

        // AVBPrint with max_size 4096 (including the terminating NUL).
        let push_header = |header: &mut Vec<u8>, overflow: &mut bool, data: &[u8]| {
            let room = HEADER_MAX - 1 - header.len();
            if data.len() > room {
                header.extend_from_slice(&data[..room]);
                *overflow = true;
            } else {
                header.extend_from_slice(data);
            }
        };

        while !io.avio_eof() {
            let pos = io.avio_tell();
            let line = get_line(io, JSS_MAX_LINESIZE);
            let len = line.len();
            let p_start = skip_ws_at(&line, 0);
            if merge_line || timed_line(&line[p_start.min(len)..]) {
                let merge = merge_line;
                let sub = self.q.insert(&line, merge);
                sub.pos = pos;
                merge_line = len > 1 && line[len - 2] == b'\\' && line[len - 1] == b'\n';
                continue;
            }
            if line.get(p_start) != Some(&b'#') {
                continue;
            }
            let mut p = p_start + 1;
            let Some(i) = line.get(p).copied().and_then(get_jss_cmd) else {
                continue;
            };
            let cmd = CMDS[i];
            if strncasecmp_eq(&line[p..], cmd.as_bytes(), cmd.len()) {
                p += cmd.len();
            } else {
                p += 1;
            }
            p = skip_ws_at(&line, p);
            let rest = line.get(p..).unwrap_or(&[]);
            match cmd.as_bytes()[0] {
                b'S' => {
                    if !shift_set {
                        self.shift = get_shift(self.timeres, rest);
                        shift_set = true;
                    }
                    push_header(&mut header, &mut header_overflow, b"#S ");
                    push_header(&mut header, &mut header_overflow, rest);
                }
                b'T' => {
                    let timeres = strtol10(rest);
                    if timeres <= 0 || timeres > i64::from(u32::MAX) {
                        self.timeres = 30;
                    } else {
                        self.timeres = timeres as u32;
                        push_header(&mut header, &mut header_overflow, b"#T ");
                        push_header(&mut header, &mut header_overflow, rest);
                    }
                }
                _ => {}
            }
        }

        // ff_bprint_to_codecpar_extradata: an incomplete AVBPrint is ENOMEM.
        if header_overflow {
            return Err(-12);
        }
        ctx.streams[0].codecpar.extradata = header;

        // Second pass: SHIFT and TIMERES affect the whole script.
        let (timeres, shift) = (self.timeres, self.shift);
        for sub in &mut self.q.subs {
            if let Some((pts, duration)) = read_ts(timeres, shift, sub.data()) {
                sub.pts = pts;
                sub.duration = duration;
            }
        }
        self.q.finalize();
        ctx.format_name = "jacosub".to_string();
        ctx.format_long_name = "JACOsub subtitle format".to_string();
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

/// JACOsub muxer: extradata then raw packet payloads.
#[derive(Debug, Default)]
pub struct JacoSubMuxer;

impl JacoSubMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for JacoSubMuxer {
    fn name(&self) -> &'static str {
        "jacosub"
    }

    fn long_name(&self) -> &'static str {
        "JACOsub subtitle format"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let par = &ctx.streams[0].codecpar;
        if !par.extradata.is_empty() {
            let _ = io.avio_write(&par.extradata);
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let _ = io.avio_write(pkt.data());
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

    const MIXED: &[u8] = b"#TIMERES 100\n#SHIFT 0:00:01.00\n0:00:01.00 0:00:02.00 Hello\n@30 @60 Timestamp style\n# a comment\n0:00:03.00 0:00:04.00 \\\nmerged continuation\n";

    #[test]
    fn probe_scores() {
        assert_eq!(JacoSubDemuxer::probe_bytes(MIXED), 51);
        assert_eq!(JacoSubDemuxer::probe_bytes(b"#comment\n0:00:01.00 0:00:02.00 X\n"), 51);
        assert_eq!(JacoSubDemuxer::probe_bytes(b"plain text\n"), 0);
        assert_eq!(JacoSubDemuxer::probe_bytes(b"\xEF\xBB\xBF@1 @2 Hi\n"), 51);
        // @start @end with start >= end is not a timed line.
        assert_eq!(JacoSubDemuxer::probe_bytes(b"@60 @30 Hi\n"), 0);
    }

    #[test]
    fn shift_and_timeres() {
        let mut d = JacoSubDemuxer::new();
        let mut ctx = AVFormatContext::new("t.jss");
        let mut io = MemoryIo::from_slice(MIXED);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_JACOSUB);
        assert_eq!(st.time_base, AVRational::new(1, 100));
        assert_eq!(st.codecpar.extradata, b"#T 100\n#S 0:00:01.00\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.dts, p.duration, p.pos), (130, 130, 30, 59));
        assert_eq!(p.data(), b"@30 @60 Timestamp style\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (200, 100, 31));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (400, 100, 119));
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn shift_uses_timeres_in_effect_at_that_line() {
        // SHIFT before TIMERES: shift is computed with timeres 30, the
        // timestamps with timeres 100.
        let input = b"#SHIFT 0:00:01.00\n#TIMERES 100\n0:00:02.00 0:00:03.00 Late\n";
        let mut d = JacoSubDemuxer::new();
        let mut ctx = AVFormatContext::new("t.jss");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.extradata, b"#S 0:00:01.00\n#T 100\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 230);
        assert_eq!(p.duration, 100);
    }

    #[test]
    fn default_timeres_and_mux_roundtrip() {
        let input = b"# comment\n0:00:01.00 0:00:02.00 Hello\n@45 @90 Ts\n";
        let mut d = JacoSubDemuxer::new();
        let mut ctx = AVFormatContext::new("t.jss");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(ctx.streams[0].codecpar.extradata.is_empty());
        let mut packets = Vec::new();
        while let Ok(p) = d.read_packet(&mut ctx, &mut io) {
            packets.push(p);
        }
        assert_eq!(packets[0].pts, 100);
        assert_eq!(packets[1].pts, 150);
        assert_eq!(packets[1].duration, 150);

        let mut mux = JacoSubMuxer::new();
        let mut mctx = AVFormatContext::new("out.jss");
        mctx.new_stream();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut mctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), b"0:00:01.00 0:00:02.00 Hello\n@45 @90 Ts\n");
    }

    #[test]
    fn merge_continuation_line() {
        let input = b"0:00:01.00 0:00:02.00 First \\\nmerged\n";
        let mut d = JacoSubDemuxer::new();
        let mut ctx = AVFormatContext::new("t.jss");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), b"0:00:01.00 0:00:02.00 First \\\nmerged\n");
        assert_eq!(p.pts, 100);
        assert_eq!(p.duration, 100);
    }
}
