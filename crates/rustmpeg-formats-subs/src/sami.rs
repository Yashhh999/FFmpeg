//! SAMI subtitle demuxer - port of `libavformat/samidec.c`.
//!
//! The demuxer reads the HTML-like SAMI document through the same
//! `FFTextReader` abstraction as C (BOM sniffing incl. UTF-16LE/BE to
//! UTF-8 conversion, exact byte positions), splits it into alternating
//! tag / text chunks (`ff_smil_extract_next_text_chunk`), keeps everything
//! before the first `<SYNC` as codecpar extradata, and turns each `<SYNC>`
//! chunk - merged with the following non-SYNC chunks - into a queued
//! subtitle packet with `Start=` as PTS in a 1/1000 time base. Packet
//! positions are the text-reader positions of the `<SYNC>` tag.
//!
//! SAMI is demux-only upstream: there is no `samienc.c`.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SAMI};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AVERROR_EOF, AVERROR_PATCHWELCOME};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// `av_strncasecmp(a, b, n) == 0` with C string semantics.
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

/// `FFTextReader`: buffered text reader with BOM detection and UTF-16 to
/// UTF-8 conversion (`libavformat/subtitles.c`).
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
        // PUT_UTF8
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

    /// `ff_text_read`.
    fn read(&mut self, buf: &mut [u8]) {
        for b in buf {
            *b = self.r8();
        }
    }

    /// `ff_text_peek_r8` is used by the SCC reader; SAMI only reads.
    #[allow(dead_code)]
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

/// `ff_smil_extract_next_text_chunk`: appends the next chunk (tag or
/// untagged text) to `buf`; returns the chunk length or an AVERROR.
fn extract_next_text_chunk(tr: &mut TextReader<'_>, buf: &mut Vec<u8>, c: &mut u8) -> i32 {
    if *c == 0 {
        *c = tr.r8();
    }
    if *c == 0 {
        return 0;
    }
    let end_chr = if *c == b'<' { b'>' } else { b'<' };
    let mut i: i32 = 0;
    loop {
        buf.push(*c);
        *c = tr.r8();
        i = i.saturating_add(1);
        if !(*c != end_chr && *c != 0) {
            break;
        }
    }
    if end_chr == b'>' {
        buf.push(b'>');
        *c = 0;
    }
    i
}

/// `ff_smil_get_attr_ptr`: returns the byte offset of the attribute value.
fn smil_attr_ptr(s: &[u8], attr: &[u8]) -> Option<usize> {
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < s.len() && s[i] != 0 {
        while i < s.len() && s[i] != 0 {
            if !in_quotes && is_space(s[i]) {
                break;
            }
            in_quotes ^= s[i] == b'"';
            i += 1;
        }
        while i < s.len() && is_space(s[i]) {
            i += 1;
        }
        if strncasecmp_eq(&s[i.min(s.len())..], attr, attr.len())
            && s.get(i + attr.len()) == Some(&b'=')
        {
            let quoted = s.get(i + attr.len() + 1) == Some(&b'"');
            return Some(i + attr.len() + 1 + usize::from(quoted));
        }
    }
    None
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
    /// `ff_subtitles_queue_insert` / `_bprint`.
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

/// SAMI demuxer.
#[derive(Debug, Default)]
pub struct SamiDemuxer {
    q: SubQueue,
}

impl SamiDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `sami_probe`: first six bytes are exactly `<SAMI>` (after BOM
    /// sniffing) -> 100, else 0.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut tr = TextReader::new(&mut io);
        let mut buf = [0u8; 6];
        tr.read(&mut buf);
        if buf == *b"<SAMI>" {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }
}

impl InputFormat for SamiDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sami"
    }

    fn long_name(&self) -> &'static str {
        "SAMI subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tr = TextReader::new(io);
        ctx.new_stream();
        // avpriv_set_pts_info(st, 64, 1, 1000)
        ctx.streams[0].time_base = AVRational::new(1, 1000);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_SAMI;

        let mut buf: Vec<u8> = Vec::new();
        let mut hdr_buf: Vec<u8> = Vec::new();
        let mut c: u8 = 0;
        let mut got_first_sync_point = false;

        while !tr.eof() {
            let pos = tr.pos() - i64::from(c != 0);
            let n = extract_next_text_chunk(&mut tr, &mut buf, &mut c);
            if n < 0 {
                return Err(n);
            }
            if n == 0 {
                break;
            }
            let is_body = strncasecmp_eq(&buf, b"</BODY", 6);
            if is_body {
                buf.clear();
                break;
            }
            let is_sync = strncasecmp_eq(&buf, b"<SYNC", 5);
            if is_sync {
                got_first_sync_point = true;
            }
            if !got_first_sync_point {
                hdr_buf.extend_from_slice(&buf);
            } else {
                let merge = !is_sync;
                let sub = self.q.insert(&buf, merge);
                if is_sync {
                    let p = smil_attr_ptr(&buf, b"Start");
                    sub.pos = pos;
                    sub.pts = p.map_or(0, |off| strtol10(&buf[off.min(buf.len())..]));
                    if sub.pts <= i64::MIN / 2 || sub.pts >= i64::MAX / 2 {
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    sub.duration = -1;
                }
            }
            buf.clear();
        }

        ctx.streams[0].codecpar.extradata = hdr_buf;
        self.q.finalize();
        ctx.format_name = "sami".to_string();
        ctx.format_long_name = "SAMI subtitle format".to_string();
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

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    const BASIC: &[u8] = b"<SAMI>\n<HEAD>\n<STYLE TYPE=\"text/css\">\n<!--\nP { margin-left: 8pt; }\n-->\n</STYLE>\n</HEAD>\n<BODY>\n<SYNC Start=1000><P>Hello\n<SYNC Start=2000><P>World\n<SYNC Start=3000><P>Bye\n</BODY>\n</SAMI>\n";

    #[test]
    fn probe_scores() {
        assert_eq!(SamiDemuxer::probe_bytes(BASIC), 100);
        assert_eq!(SamiDemuxer::probe_bytes(b"<SAMI>"), 100);
        assert_eq!(SamiDemuxer::probe_bytes(b"<sami>"), 0);
        assert_eq!(SamiDemuxer::probe_bytes(b"<SAMI"), 0);
        assert_eq!(SamiDemuxer::probe_bytes(b"\xEF\xBB\xBF<SAMI><BODY>"), 100);
        assert_eq!(SamiDemuxer::probe_bytes(b"junk"), 0);
    }

    #[test]
    fn header_and_packets() {
        let mut d = SamiDemuxer::new();
        let mut ctx = AVFormatContext::new("t.smi");
        let mut io = MemoryIo::from_slice(BASIC);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SAMI);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        assert_eq!(st.start_time, rustmpeg_util::AV_NOPTS_VALUE);
        assert!(st.codecpar.extradata.ends_with(b"<BODY>\n"));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1000);
        assert_eq!(p.dts, 1000);
        assert_eq!(p.duration, 1000);
        assert_eq!(p.pos, 95);
        assert_eq!(p.data(), b"<SYNC Start=1000><P>Hello\n");
        assert!(p.is_key());
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (2000, 1000, 121));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration), (3000, -1));
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn quoted_attr_and_merging() {
        let input = b"<SAMI><BODY>\n<SYNC START=\"1500\"><P CLASS=\"SUBTT\">First\n<STYLE TYPE=\"text/css\">P { color: red; }</STYLE>\n<sync start=2500><P>Second\n</BODY></SAMI>\n";
        let mut d = SamiDemuxer::new();
        let mut ctx = AVFormatContext::new("t.smi");
        let mut io = MemoryIo::from_slice(input);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.extradata, b"<SAMI><BODY>\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1500);
        assert_eq!(p.pos, 13);
        assert_eq!(
            p.data(),
            b"<SYNC START=\"1500\"><P CLASS=\"SUBTT\">First\n<STYLE TYPE=\"text/css\">P { color: red; }</STYLE>\n"
        );
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 2500);
        assert_eq!(p.pos, 104);
        assert_eq!(p.duration, -1);
        assert_eq!(p.data(), b"<sync start=2500><P>Second\n");
    }

    #[test]
    fn utf16le_conversion() {
        // UTF-16LE BOM + "<SAMI>" encoded as UTF-16LE.
        let mut data = vec![0xFF, 0xFE];
        for c in b"<SAMI>".iter() {
            data.push(*c);
            data.push(0);
        }
        assert_eq!(SamiDemuxer::probe_bytes(&data), 100);
    }
}
