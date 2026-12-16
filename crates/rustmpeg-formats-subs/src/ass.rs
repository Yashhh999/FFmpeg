//! libavformat/assdec.c + assenc.c - ASS/SSA.
//!
//! Scope notes:
//! - The `ignore_readorder` muxer option is not modelled (no option system
//!   here); the upstream default (0) is used, so out-of-order Dialogue
//!   events are cached and emitted in ReadOrder order.
//! - Extradata is exactly the C `AVBPrint header`: every line that is not a
//!   Dialogue packet (including `[Script Info]`, style sections, comments,
//!   zero-duration Dialogue lines and the `[Events] Format:` line).
//! - Dialogue packet payloads are `ReadOrder,Layer,<fields after the end
//!   timestamp>` (the C `"%u,%d,%s"`), with trailing CR/LF stripped.
//! - `st->start_time` is assigned from the first queue-sorted packet in
//!   `read_header` (see srt.rs module docs for why).

use crate::srt::subtitles::{SubQueue, TextReader};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVPacket, AVRational};

use crate::srt::find_bytes;

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// `sscanf`-style scanner for the Dialogue format string.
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
        pat.iter().all(|&c| self.ch(c))
    }

    /// `%*c`: any single character.
    fn any(&mut self) -> Option<u8> {
        if self.i < self.s.len() {
            let c = self.s[self.i];
            self.i += 1;
            Some(c)
        } else {
            None
        }
    }

    /// `%d`.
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
}

/// C `strtol(s + from, &end, 10)`; `end == from` when no conversion happened.
fn strtol_long(s: &[u8], from: usize) -> (i64, usize) {
    let mut i = from;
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
    if i == start { (0, from) } else { (v, i) }
}

fn atoi(s: &[u8]) -> i64 {
    strtol_long(s, 0).0
}

/// `get_line`: reads through the newline (or EOF); NUL terminates.
fn get_line(tr: &mut TextReader<'_>) -> Vec<u8> {
    let mut buf = Vec::new();
    loop {
        let c = tr.r8();
        if c == 0 {
            break;
        }
        buf.push(c);
        if c == b'\n' {
            break;
        }
    }
    buf
}

/// ASS/SSA demuxer (`ass_read_header` + shared subtitle queue).
#[derive(Debug, Default)]
pub struct AssDemuxer {
    q: SubQueue,
    readorder: u32,
}

impl AssDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ass_probe`: the first non-empty line starts with `[Script Info]`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut tr = TextReader::new(&mut io);
        while tr.peek_r8() == b'\r' || tr.peek_r8() == b'\n' {
            tr.r8();
        }
        let mut buf = [0u8; 13];
        tr.read_into(&mut buf);
        if &buf == b"[Script Info]" { 100 } else { 0 }
    }

    /// `read_dialogue`: returns `(pts, duration, payload)` for a valid
    /// Dialogue line, `None` when the line belongs to the header.
    fn read_dialogue(&mut self, line: &[u8]) -> Option<(i64, i64, Vec<u8>)> {
        let mut sc = Scan::new(line);
        if !sc.lit(b"Dialogue:") {
            return None;
        }
        sc.ws();
        // %*[^,]
        let start = sc.i;
        while sc.i < line.len() && line[sc.i] != b',' {
            sc.i += 1;
        }
        if sc.i == start {
            return None;
        }
        if !sc.ch(b',') {
            return None;
        }
        let hh1 = sc.int()?;
        if !sc.ch(b':') {
            return None;
        }
        let mm1 = sc.int()?;
        if !sc.ch(b':') {
            return None;
        }
        let ss1 = sc.int()?;
        sc.any()?;
        let ms1 = sc.int()?;
        if !sc.ch(b',') {
            return None;
        }
        let hh2 = sc.int()?;
        if !sc.ch(b':') {
            return None;
        }
        let mm2 = sc.int()?;
        if !sc.ch(b':') {
            return None;
        }
        let ss2 = sc.int()?;
        sc.any()?;
        let ms2 = sc.int()?;
        if !sc.ch(b',') {
            return None;
        }
        let pos = sc.i;

        // Not part of the sscanf: handles a real number (Layer) or the old
        // "Marked=N" SSA field (atoi -> 0).
        let layer = atoi(line.get(10..).unwrap_or(&[]));

        let end = (hh2 * 3600 + mm2 * 60 + ss2) * 100 + ms2;
        let start_ts = (hh1 * 3600 + mm1 * 60 + ss1) * 100 + ms1;
        // C stores into an `int`.
        let duration = (end - start_ts) as i32;
        // Non-positive events are treated as header lines.
        if duration <= 0 {
            return None;
        }

        let mut payload = Vec::new();
        payload.extend_from_slice(format!("{},{}", self.readorder, layer as i32).as_bytes());
        payload.push(b',');
        payload.extend_from_slice(line.get(pos..).unwrap_or(&[]));
        // Right strip (C's precedence makes it "last is CR or LF").
        while matches!(payload.last(), Some(b'\r' | b'\n')) {
            payload.pop();
        }
        self.readorder = self.readorder.wrapping_add(1);
        Some((start_ts, i64::from(duration), payload))
    }
}

impl InputFormat for AssDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ass"
    }

    fn long_name(&self) -> &'static str {
        "SSA (SubStation Alpha) subtitle"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tr = TextReader::new(io);
        ctx.new_stream();
        {
            let st = &mut ctx.streams[0];
            st.time_base = AVRational::new(1, 100);
            st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            st.codecpar.codec_id = AV_CODEC_ID_ASS;
        }
        self.q.keep_duplicates = true;

        let mut header: Vec<u8> = Vec::new();
        loop {
            let pos = tr.pos();
            let line = get_line(&mut tr);
            if line.is_empty() {
                break; // EOF
            }
            match self.read_dialogue(&line) {
                None => header.extend_from_slice(&line),
                Some((pts, duration, payload)) => {
                    let idx = self.q.insert(&payload, false);
                    let sub = &mut self.q.subs[idx];
                    sub.pos = pos;
                    sub.pts = pts;
                    sub.duration = duration;
                }
            }
        }
        ctx.streams[0].codecpar.extradata = header;
        self.q.finalize();
        if let Some(first) = self.q.subs.first() {
            ctx.streams[0].start_time = first.pts;
        }
        ctx.format_name = "ass".to_string();
        ctx.format_long_name = "SSA (SubStation Alpha) subtitle".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // AVPacket.time_base stays at its 0/1 default (see srt.rs).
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
            crate::srt::subtitles::AVSEEK_FLAG_BYTE
        } else {
            0
        };
        self.q.seek(-1, i64::MIN, ts, i64::MAX, flags)
    }
}

/// `ffio_write_lines`: one `\n`-terminated line per source line.
fn write_lines(io: &mut dyn AvioWrite, buf: &[u8]) -> Result<(), i32> {
    let mut pos = 0usize;
    let mut size: i64 = buf.len() as i64;
    while size > 0 {
        let mut len = 0usize;
        let mut last = 0u8;
        while (len as i64) < size {
            last = buf[pos + len];
            if last == b'\r' || last == b'\n' {
                break;
            }
            len += 1;
        }
        io.avio_write(&buf[pos..pos + len])?;
        io.avio_write(b"\n")?;
        pos += len + 1;
        size -= len as i64 + 1;
        if size > 0 && last == b'\r' && buf.get(pos) == Some(&b'\n') {
            pos += 1;
            size -= 1;
        }
    }
    Ok(())
}

#[derive(Debug)]
struct DialogueLine {
    readorder: i32,
    line: Vec<u8>,
}

/// ASS/SSA muxer (`write_header` / `write_packet` / `write_trailer`).
#[derive(Debug, Default)]
pub struct AssMuxer {
    expected_readorder: i32,
    cache: Vec<DialogueLine>,
    ssa_mode: bool,
    trailer: Option<Vec<u8>>,
}

impl AssMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `purge_dialogues`.
    fn purge(&mut self, io: &mut dyn AvioWrite, force: bool) -> Result<(), i32> {
        while let Some(front) = self.cache.first() {
            if !force && front.readorder != self.expected_readorder {
                break;
            }
            let d = self.cache.remove(0);
            if d.readorder != self.expected_readorder {
                self.expected_readorder = d.readorder;
            }
            io.avio_write(b"Dialogue: ")?;
            io.avio_write(&d.line)?;
            io.avio_write(b"\n")?;
            self.expected_readorder = self.expected_readorder.wrapping_add(1);
        }
        Ok(())
    }
}

impl OutputFormat for AssMuxer {
    fn name(&self) -> &'static str {
        "ass"
    }

    fn long_name(&self) -> &'static str {
        "SSA (SubStation Alpha) subtitle"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let extradata = st.codecpar.extradata.clone();
        ctx.streams[0].time_base = AVRational::new(1, 100);
        self.ssa_mode = false;
        self.trailer = None;
        if !extradata.is_empty() {
            let mut header_size = extradata.len();
            let mut trailer: Option<Vec<u8>> = None;
            if let Some(events) = find_bytes(&extradata, b"\n[Events]") {
                if let Some(fmt_rel) = find_bytes(&extradata[events..], b"Format:") {
                    let fmt = events + fmt_rel;
                    if let Some(nl_rel) = find_bytes(&extradata[fmt..], b"\n") {
                        let nl = fmt + nl_rel;
                        header_size = nl + 1;
                        let t = &extradata[header_size..];
                        if !t.is_empty() {
                            trailer = Some(t.to_vec());
                        }
                    }
                }
            }
            write_lines(io, &extradata[..header_size])?;
            self.ssa_mode = find_bytes(&extradata, b"\n[V4+ Styles]").is_none();
            if find_bytes(&extradata, b"\n[Events]").is_none() {
                let def = if self.ssa_mode { "Marked" } else { "Layer" };
                io.avio_write(format!(
                    "[Events]\nFormat: {def}, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                )
                .as_bytes())?;
            }
            self.trailer = trailer;
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let text = pkt.data();
        let (readorder, mut p) = strtol_long(text, 0);
        if text.get(p) == Some(&b',') {
            p += 1;
        }
        if self.ssa_mode && text.get(p..).is_some_and(|r| r.starts_with(b"Marked=")) {
            p += 7;
        }
        let (layer, np) = strtol_long(text, p);
        p = np;
        if text.get(p) == Some(&b',') {
            p += 1;
        }

        let start = pkt.pts;
        let end = start.wrapping_add(pkt.duration);
        let (mut hh1, mut mm1, mut ss1, mut ms1) = (
            (start / 360_000) as i32,
            ((start / 6_000) % 60) as i32,
            ((start / 100) % 60) as i32,
            (start % 100) as i32,
        );
        let (mut hh2, mut mm2, mut ss2, mut ms2) = (
            (end / 360_000) as i32,
            ((end / 6_000) % 60) as i32,
            ((end / 100) % 60) as i32,
            (end % 100) as i32,
        );
        if hh1 > 9 {
            hh1 = 9;
            mm1 = 59;
            ss1 = 59;
            ms1 = 99;
        }
        if hh2 > 9 {
            hh2 = 9;
            mm2 = 59;
            ss2 = 59;
            ms2 = 99;
        }

        let rest = text.get(p..).unwrap_or(&[]);
        let text_len = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        let mut keep = text_len;
        while keep > 0 && (rest[keep - 1] == b'\r' || rest[keep - 1] == b'\n') {
            keep -= 1;
        }

        let mut line = Vec::new();
        if self.ssa_mode {
            line.extend_from_slice(b"Marked=");
        }
        line.extend_from_slice(
            format!("{layer},{hh1}:{mm1:02}:{ss1:02}.{ms1:02},{hh2}:{mm2:02}:{ss2:02}.{ms2:02},")
                .as_bytes(),
        );
        line.extend_from_slice(&rest[..keep]);

        let dialogue = DialogueLine {
            readorder: readorder as i32,
            line,
        };
        let idx = self
            .cache
            .partition_point(|d| d.readorder <= dialogue.readorder);
        self.cache.insert(idx, dialogue);
        self.purge(io, false)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.purge(io, true)?;
        if let Some(t) = self.trailer.take() {
            write_lines(io, &t)?;
        }
        Ok(())
    }
}
