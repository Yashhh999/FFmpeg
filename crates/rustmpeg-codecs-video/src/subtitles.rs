//! Text subtitle decoders - ports of assdec/srtdec/microdvddec/mpl2dec/
//! jacosubdec/subviewerdec/realtextdec/webvttdec/samidec (release/9.1).
//! Output is ASS text carried in AVFrame plane 0 (our frame-centric model).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn subtitle_text(data: &[u8]) -> String {
    // ff_decode_subtitle_text analogue: packet bytes as NUL-terminated text.
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    String::from_utf8_lossy(&data[..end]).into_owned()
}

fn ass_frame(text: String) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = -1;
    f.buf[0] = Some(AVBuffer::from_bytes(text.as_bytes()));
    f.linesize[0] = text.len() as i32;
    f
}

macro_rules! subtitle_decoder {
    ($name:ident, $id:expr, $dec_name:expr, $convert:expr) => {
        #[derive(Debug, Default)]
        pub struct $name {
            queue: VecDeque<AVFrame>,
            flushed: bool,
            opened: bool,
        }
        impl $name {
            #[must_use]
            pub fn new() -> Self {
                Self::default()
            }
        }
        impl Decoder for $name {
            fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
                self.opened = true;
                Ok(())
            }
            fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
                match packet {
                    None => {
                        self.flushed = true;
                        Ok(())
                    }
                    Some(pkt) => {
                        if !self.opened {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if pkt.data().is_empty() {
                            return Ok(());
                        }
                        let text = subtitle_text(pkt.data());
                        let convert: fn(&str) -> String = $convert;
                        let out = convert(&text);
                        self.queue.push_back(ass_frame(out));
                        Ok(())
                    }
                }
            }
            fn receive_frame(&mut self) -> Result<AVFrame, i32> {
                match self.queue.pop_front() {
                    Some(f) => Ok(f),
                    None => {
                        if self.flushed {
                            Err(AVERROR_EOF)
                        } else {
                            Err(AVERROR_EAGAIN)
                        }
                    }
                }
            }
            fn codec_id(&self) -> i32 {
                $id
            }
            fn name(&self) -> &'static str {
                $dec_name
            }
        }
    };
}

fn ass_identity(s: &str) -> String {
    s.to_string()
}
fn subviewer_to_ass(p: &str) -> String {
    let mut out = String::new();
    let bytes: Vec<char> = p.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(&['[', 'b', 'r', ']']) {
            out.push_str("\\N");
            i += 4;
        } else {
            if bytes[i] == '\n' && i + 1 < bytes.len() {
                out.push_str("\\N");
            } else if bytes[i] != '\n' && bytes[i] != '\r' {
                out.push(bytes[i]);
            }
            i += 1;
        }
    }
    out
}
fn realtext_to_ass(p: &str) -> String {
    let mut out = String::new();
    let mut prev_space = true;
    let chars: Vec<char> = p.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '<' {
            let c = chars[i];
            if !c.is_whitespace() {
                out.push(c);
            } else if !prev_space {
                out.push(' ');
            }
            prev_space = c.is_whitespace();
            i += 1;
        } else {
            let mut j = i;
            while j < chars.len() && chars[j] != '>' {
                j += 1;
            }
            if j >= chars.len() {
                break;
            }
            let tag: String = chars[i..=j].iter().collect::<String>().to_lowercase();
            if tag.starts_with("<br/>") || tag.starts_with("<br>") {
                out.push_str("\\N");
            }
            i = j + 1;
        }
    }
    out
}
fn mpl2_to_ass(p: &str) -> String {
    let mut out = String::new();
    let mut chars: Vec<char> = p.chars().collect();
    if !chars.is_empty() && chars[0] == ' ' {
        chars.remove(0);
    }
    let mut i = 0;
    while i < chars.len() {
        let mut got_style = false;
        while i < chars.len() && (chars[i] == '/' || chars[i] == '\\' || chars[i] == '_') {
            match chars[i] {
                '/' => out.push_str("{\\i1}"),
                '\\' => out.push_str("{\\b1}"),
                _ => out.push_str("{\\u1}"),
            }
            got_style = true;
            i += 1;
        }
        while i < chars.len() && chars[i] != '|' {
            if chars[i] != '\r' && chars[i] != '\n' {
                out.push(chars[i]);
            }
            i += 1;
        }
        if i < chars.len() && chars[i] == '|' {
            if got_style {
                out.push_str("{\\r}");
            }
            out.push_str("\\N");
            i += 1;
        }
    }
    out
}

subtitle_decoder!(AssSubtitleDecoder, AV_CODEC_ID_ASS, "ass", ass_identity);
subtitle_decoder!(SubViewerDecoder, AV_CODEC_ID_SUBVIEWER, "subviewer", subviewer_to_ass);
subtitle_decoder!(RealTextDecoder, AV_CODEC_ID_REALTEXT, "realtext", realtext_to_ass);
subtitle_decoder!(Mpl2Decoder, AV_CODEC_ID_MPL2, "mpl2", mpl2_to_ass);

fn html_color_rgb(s: &str) -> Option<u32> {
    let t = s.trim_start_matches('#');
    // minimal named-color subset + #rrggbb
    let lower = t.to_lowercase();
    let named: &[(&str, u32)] = &[
        ("red", 0xFF0000), ("green", 0x008000), ("blue", 0x0000FF), ("white", 0xFFFFFF),
        ("black", 0x000000), ("yellow", 0xFFFF00), ("cyan", 0x00FFFF), ("magenta", 0xFF00FF),
    ];
    for &(n, v) in named {
        if lower.starts_with(n) {
            return Some(v);
        }
    }
    if t.len() >= 6 {
        if let Ok(v) = u32::from_str_radix(&t[..6], 16) {
            return Some(v);
        }
    }
    None
}

#[derive(Clone, Default)]
struct FontTag {
    face: String,
    size: u32,
    color: u32,
}

pub fn htmlmarkup_to_ass(input: &str) -> String {
    let mut dst = String::new();
    let chars: Vec<char> = input.chars().collect();
    let mut stack: Vec<FontTag> = vec![FontTag::default()];
    let mut line_start = true;
    let mut i = 0usize;
    let mut end = false;
    while i < chars.len() && !end {
        let c = chars[i];
        match c {
            '\r' => {}
            '\n' => {
                if line_start {
                    end = true;
                    break;
                }
                while dst.ends_with(' ') {
                    dst.pop();
                }
                dst.push_str("\\N");
                line_start = true;
            }
            ' ' => {
                if !line_start {
                    dst.push(' ');
                }
            }
            '{' => {
                // keep {\anN}; skip other {\...} blocks (handle_open_brace)
                let rest: String = chars[i..].iter().collect();
                let is_an = rest.starts_with("{\\an")
                    && rest.chars().nth(4).map(|c| c.is_ascii_digit()).unwrap_or(false)
                    && rest.chars().nth(5) == Some('}');
                if is_an {
                    dst.push('{');
                } else if rest.chars().nth(1) == Some('\\')
                    || (rest.chars().nth(1).map(|c| "CcFfoPSsYy".contains(c)).unwrap_or(false)
                        && rest.chars().nth(2) == Some(':'))
                {
                    if let Some(close) = rest.find('}') {
                        i += close;
                    } else {
                        dst.push('{');
                    }
                } else {
                    dst.push('{');
                }
            }
            '<' => {
                let mut likely = true;
                while chars.get(i + 1) == Some(&'<') {
                    dst.push('<');
                    likely = false;
                    i += 1;
                }
                let tag_close = chars.get(i + 1) == Some(&'/');
                if tag_close {
                    likely = true;
                }
                // scan tag body
                let start = i + 1 + tag_close as usize;
                let mut j = start;
                let mut tagname = String::new();
                let mut param = String::new();
                let mut found = false;
                while j < chars.len() && j - start < 128 {
                    let ch = chars[j];
                    if ch == '>' {
                        found = true;
                        break;
                    }
                    if ch == '<' {
                        break;
                    }
                    if param.is_empty() && ch == ' ' {
                        // tagname ends
                    } else if !param.is_empty() || ch != ' ' {
                        if tagname.is_empty() && ch == ' ' {
                            // leading space: not likely a tag
                            likely = false;
                        } else if param_started(&tagname, ch) {
                            param.push(ch);
                        } else {
                            tagname.push(ch);
                        }
                    }
                    j += 1;
                }
                fn param_started(tagname: &str, _ch: char) -> bool {
                    !tagname.is_empty()
                }
                // simpler: re-split buffer at first space
                let buffer: String = chars[start..j.min(chars.len())].iter().collect();
                let (tn, prm) = match buffer.find(' ') {
                    Some(k) => {
                        let before = &buffer[..k];
                        let after = buffer[k + 1..].trim_start();
                        (before.to_string(), Some(after.to_string()))
                    }
                    None => (buffer.clone(), None),
                };
                let _ = (tagname, param);
                if found && !tn.is_empty() {
                    for ch in tn.chars() {
                        if !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '/') {
                            likely = false;
                        }
                    }
                    let skip = j - i + 1;
                    let lower = tn.to_lowercase();
                    if lower == "font" {
                        if tag_close && stack.len() > 1 {
                            let cur = stack.pop().unwrap();
                            let last = stack.last().cloned().unwrap_or_default();
                            if cur.size != 0 {
                                if last.size == 0 {
                                    dst.push_str("{\\fs}");
                                } else if last.size != cur.size {
                                    dst.push_str(&format!("{{\\fs{}}}", last.size));
                                }
                            }
                            if cur.color & 0xFF00_0000 != 0 {
                                if last.color & 0xFF00_0000 == 0 {
                                    dst.push_str("{\\c}");
                                } else if last.color != cur.color {
                                    dst.push_str(&format!("{{\\c&H{:X}&}}", last.color & 0xFFFFFF));
                                }
                            }
                            if !cur.face.is_empty() {
                                if last.face.is_empty() {
                                    dst.push_str("{\\fn}");
                                } else if last.face != cur.face {
                                    dst.push_str(&format!("{{\\fn{}}}", last.face));
                                }
                            }
                        } else if !tag_close && stack.len() < 16 {
                            let mut new_tag = stack.last().cloned().unwrap_or_default();
                            if let Some(p) = &prm {
                                let mut rest = p.clone();
                                loop {
                                    let low = rest.to_lowercase();
                                    if low.starts_with("size=") {
                                        let v: String = rest[5..].trim_start_matches('"').chars().take_while(|c| c.is_ascii_digit()).collect();
                                        if let Ok(n) = v.parse::<u32>() {
                                            new_tag.size = n;
                                            dst.push_str(&format!("{{\\fs{}}}", n));
                                        }
                                    } else if low.starts_with("color=") {
                                        let v = &rest[6..];
                                        if let Some(col) = html_color_rgb(v) {
                                            new_tag.color = 0xFF00_0000 | col;
                                            dst.push_str(&format!("{{\\c&H{:X}&}}", col));
                                        }
                                    } else if low.starts_with("face=") {
                                        let v = rest[5..].trim_start_matches('"');
                                        let face: String = v.chars().take_while(|&c| c != '"' && c != ' ').collect();
                                        new_tag.face = face.clone();
                                        dst.push_str(&format!("{{\\fn{}}}", face));
                                    }
                                    match rest.find(' ') {
                                        Some(k) => rest = rest[k + 1..].to_string(),
                                        None => break,
                                    }
                                    if rest.is_empty() {
                                        break;
                                    }
                                }
                            }
                            stack.push(new_tag);
                        }
                        i += skip;
                    } else if tn.len() == 1 && "bisu".contains(tn.to_lowercase().as_str()) {
                        dst.push_str(&format!("{{\\{}{}}}", tn.to_lowercase(), if tag_close { 0 } else { 1 }));
                        i += skip;
                    } else if lower == "br" || lower == "br/" {
                        dst.push_str("\\N");
                        i += skip;
                    } else if likely {
                        i += skip;
                    } else {
                        dst.push('<');
                        i += 1;
                    }
                } else {
                    dst.push(c);
                    i += 1;
                }
            }
            _ => {
                dst.push(c);
                i += 1;
            }
        }
        if c != ' ' && c != '\r' && c != '\n' {
            line_start = false;
        }
        if c == '<' || c == '{' {
            // loop already advanced i in those arms; for '{' arm we may not have
        }
        // advance for arms that push single char and did not move i past it:
        // '\r','\n',' ','default' push handled above without i increment except default.
        // To keep single-pass semantics, increment here only when the arm did not.
        if c == '\r' || c == '\n' || c == ' ' {
            i += 1;
        }
    }
    while dst.ends_with("\\N") {
        dst.truncate(dst.len() - 2);
    }
    while dst.ends_with(' ') {
        dst.pop();
    }
    dst
}

fn srt_to_ass(p: &str) -> String {
    htmlmarkup_to_ass(p)
}
subtitle_decoder!(SrtSubtitleDecoder, AV_CODEC_ID_SUBRIP, "srt", srt_to_ass);

// ---- MicroDVD ----
#[derive(Clone, Copy, Default)]
struct MdTag {
    key: u8,
    persistent: i32, // 0 off, 1 on, 2 opened
    data1: u32,
    data2: u32,
    dstart: usize,
    dlen: usize,
}
const MD_TAGS: &[u8] = b"cfshyYpo";
const MD_STYLES: &[u8] = b"ibus";

fn md_index(s: &[u8], c: u8) -> Option<usize> {
    s.iter().position(|&x| x == c)
}

fn md_load_tags(tags: &mut [MdTag; 8], text: &str, mut pos: usize) -> usize {
    let b = text.as_bytes();
    // italic slash marker
    if pos < b.len() && b[pos] == b'/' {
        if let Some(yi) = md_index(MD_TAGS, b'y') {
            let mut t = tags[yi];
            t.key = b'y';
            t.data1 |= 1 << 0;
            tags[yi] = t;
        }
        pos += 1;
    }
    while pos + 2 < b.len() && b[pos] == b'{' {
        let start = pos;
        let tag_char = b[pos + 1];
        if tag_char == 0 || b[pos + 2] != b':' {
            break;
        }
        pos += 3;
        let mut tag = MdTag::default();
        let mut ok = true;
        match tag_char {
            b'Y' => {
                tag.persistent = 1;
                while pos < b.len() && b[pos] != b'}' && pos - start < 256 {
                    if let Some(si) = md_index(MD_STYLES, b[pos]) {
                        tag.data1 |= 1 << si;
                    }
                    pos += 1;
                }
                if pos >= b.len() || b[pos] != b'}' {
                    ok = false;
                }
                tag.key = b'Y';
            }
            b'y' => {
                while pos < b.len() && b[pos] != b'}' && pos - start < 256 {
                    if let Some(si) = md_index(MD_STYLES, b[pos]) {
                        tag.data1 |= 1 << si;
                    }
                    pos += 1;
                }
                if pos >= b.len() || b[pos] != b'}' {
                    ok = false;
                }
                tag.key = b'y';
            }
            b'C' | b'c' => {
                if tag_char == b'C' {
                    tag.persistent = 1;
                }
                while pos < b.len() && (b[pos] == b'$' || b[pos] == b'#') {
                    pos += 1;
                }
                let s0 = pos;
                while pos < b.len() && (b[pos] as char).is_ascii_hexdigit() {
                    pos += 1;
                }
                tag.data1 = u32::from_str_radix(&text[s0..pos], 16).unwrap_or(0) & 0xFF_FFFF;
                if pos >= b.len() || b[pos] != b'}' {
                    ok = false;
                }
                tag.key = b'c';
            }
            b'F' | b'f' => {
                if tag_char == b'F' {
                    tag.persistent = 1;
                }
                match b[pos..].iter().position(|&x| x == b'}') {
                    Some(len) => {
                        tag.dstart = pos;
                        tag.dlen = len;
                        pos += len;
                    }
                    None => ok = false,
                }
                tag.key = b'f';
            }
            b'S' | b's' => {
                if tag_char == b'S' {
                    tag.persistent = 1;
                }
                let s0 = pos;
                while pos < b.len() && (b[pos] as char).is_ascii_digit() {
                    pos += 1;
                }
                tag.data1 = text[s0..pos].parse().unwrap_or(0);
                if pos >= b.len() || b[pos] != b'}' {
                    ok = false;
                }
                tag.key = b's';
            }
            b'H' => {
                match b[pos..].iter().position(|&x| x == b'}') {
                    Some(len) => {
                        tag.dstart = pos;
                        tag.dlen = len;
                        pos += len;
                    }
                    None => ok = false,
                }
                tag.key = b'h';
            }
            b'P' => {
                if pos >= b.len() {
                    ok = false;
                } else {
                    tag.persistent = 1;
                    tag.data1 = (b[pos] == b'1') as u32;
                    pos += 1;
                    if pos >= b.len() || b[pos] != b'}' {
                        ok = false;
                    }
                }
                tag.key = b'p';
            }
            b'o' => {
                tag.persistent = 1;
                let s0 = pos;
                while pos < b.len() && (b[pos] as char).is_ascii_digit() {
                    pos += 1;
                }
                tag.data1 = text[s0..pos].parse().unwrap_or(0);
                if pos >= b.len() || b[pos] != b',' {
                    ok = false;
                } else {
                    pos += 1;
                    let s1 = pos;
                    while pos < b.len() && (b[pos] as char).is_ascii_digit() {
                        pos += 1;
                    }
                    tag.data2 = text[s1..pos].parse().unwrap_or(0);
                    if pos >= b.len() || b[pos] != b'}' {
                        ok = false;
                    }
                }
                tag.key = b'o';
            }
            _ => ok = false,
        }
        if !ok || tag.key == 0 {
            return start;
        }
        if let Some(ti) = md_index(MD_TAGS, tag.key) {
            tags[ti] = tag;
        }
        pos += 1; // skip '}'
    }
    pos
}

fn md_open_tags(out: &mut String, text: &str, tags: &mut [MdTag; 8]) {
    for i in 0..8 {
        if tags[i].persistent == 2 {
            continue;
        }
        match tags[i].key {
            b'Y' | b'y' => {
                for sidx in 0..4 {
                    if tags[i].data1 & (1 << sidx) != 0 {
                        out.push_str(&format!("{{\\{}1}}", MD_STYLES[sidx] as char));
                    }
                }
            }
            b'c' => out.push_str(&format!("{{\\c&H{:06X}&}}", tags[i].data1)),
            b'f' => {
                let s = &text[tags[i].dstart..tags[i].dstart + tags[i].dlen];
                out.push_str(&format!("{{\\fn{}}}", s));
            }
            b's' => out.push_str(&format!("{{\\fs{}}}", tags[i].data1 as i32)),
            b'p' => {
                if tags[i].data1 == 0 {
                    out.push_str("{\\an8}");
                }
            }
            b'o' => out.push_str(&format!("{{\\pos({},{})}}", tags[i].data1 as i32, tags[i].data2 as i32)),
            _ => {}
        }
        if tags[i].persistent == 1 {
            tags[i].persistent = 2;
        }
    }
}

fn md_close_tags(out: &mut String, tags: &mut [MdTag; 8]) {
    for i in (0..8).rev() {
        if tags[i].persistent != 0 {
            continue;
        }
        match tags[i].key {
            b'y' => {
                for sidx in (0..4).rev() {
                    if tags[i].data1 & (1 << sidx) != 0 {
                        out.push_str(&format!("{{\\{}0}}", MD_STYLES[sidx] as char));
                    }
                }
            }
            b'c' => out.push_str("{\\c}"),
            b'f' => out.push_str("{\\fn}"),
            b's' => out.push_str("{\\fs}"),
            _ => {}
        }
        tags[i].key = 0;
    }
}

fn microdvd_to_ass(text: &str) -> String {
    let mut tags = [MdTag::default(); 8];
    let mut out = String::new();
    let mut pos = 0usize;
    let b = text.as_bytes();
    while pos < b.len() {
        pos = md_load_tags(&mut tags, text, pos);
        md_open_tags(&mut out, text, &mut tags);
        while pos < b.len() && b[pos] != b'|' {
            out.push(b[pos] as char);
            pos += 1;
        }
        if pos < b.len() && b[pos] == b'|' {
            md_close_tags(&mut out, &mut tags);
            out.push_str("\\N");
            pos += 1;
        }
    }
    out
}
subtitle_decoder!(MicroDvdDecoder, AV_CODEC_ID_MICRODVD, "microdvd", microdvd_to_ass);

// ---- WebVTT ----
fn parse_vtt_ts(buf: &str) -> Option<i64> {
    let parts: Vec<&str> = buf.split(':').collect();
    let parse3 = |s: &str| -> Option<i64> {
        let (a, b) = s.split_once('.')?;
        Some(b.parse::<i64>().ok()? * 1 + a.parse::<i64>().ok()? * 1000)
    };
    let _ = parse3;
    if parts.len() == 4 {
        let h: i64 = parts[0].parse().ok()?;
        let m: i64 = parts[1].parse().ok()?;
        if m > 59 {
            return None;
        }
        let sec: Vec<&str> = parts[2].split('.').collect();
        if sec.len() != 2 {
            return None;
        }
        let s: i64 = sec[0].parse().ok()?;
        let ms: i64 = sec[1].parse().ok()?;
        if s > 59 {
            return None;
        }
        return Some(h * 3_600_000 + m * 60_000 + s * 1000 + ms);
    }
    if parts.len() == 3 {
        let m: i64 = parts[0].parse().ok()?;
        if m > 59 {
            return None;
        }
        let sec: Vec<&str> = parts[1].split('.').collect();
        if sec.len() != 2 {
            return None;
        }
        let s: i64 = sec[0].parse().ok()?;
        let ms: i64 = sec[1].parse().ok()?;
        if s > 59 {
            return None;
        }
        return Some(m * 60_000 + s * 1000 + ms);
    }
    None
}

fn webvtt_to_ass(p: &str) -> String {
    // pkt timing unknown in this model (0,0): inline timestamps never validate,
    // matching upstream when pts/duration are AV_NOPTS.
    webvtt_convert(p, 0, 0)
}

fn webvtt_convert(p: &str, cue_start_ms: i64, cue_end_ms: i64) -> String {
    let mut buf = String::new();
    let mut seg = String::new();
    let mut prev_ts: i64 = -1;
    let mut start_cs: i64 = 0;
    let chars: Vec<char> = p.chars().collect();
    let mut i = 0usize;
    let mut flush = |buf: &mut String, seg: &mut String, dur_cs: i64| {
        if dur_cs > 0 {
            buf.push_str(&format!("{{\\kf{}}}", dur_cs));
        }
        buf.push_str(seg);
        seg.clear();
    };
    while i < chars.len() {
        if chars[i] == '<' {
            let mut j = i;
            while j < chars.len() && chars[j] != '>' {
                j += 1;
            }
            if j >= chars.len() {
                break;
            }
            let len = j - i + 1;
            let body: String = chars[i + 1..j].iter().collect();
            // cue timestamp?
            let mut ts_ok = false;
            if len > 2 && body.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)
                && body.chars().all(|c| c.is_ascii_digit() || c == ':' || c == '.')
            {
                if let Some(ts) = parse_vtt_ts(&body) {
                    if ts > cue_start_ms && ts < cue_end_ms && (prev_ts < 0 || ts > prev_ts) {
                        let end_cs = (ts - cue_start_ms + 5) / 10;
                        flush(&mut buf, &mut seg, end_cs - start_cs);
                        start_cs = end_cs;
                        prev_ts = ts;
                        ts_ok = true;
                    }
                }
            }
            if ts_ok {
                i = j + 1;
                continue;
            }
            let valid: &[(&str, &str)] = &[
                ("i", "{\\i1}"), ("/i", "{\\i0}"), ("b", "{\\b1}"), ("/b", "{\\b0}"), ("u", "{\\u1}"), ("/u", "{\\u0}"),
            ];
            for &(from, to) in valid {
                if body.starts_with(from) {
                    seg.push_str(to);
                    break;
                }
            }
            i = j + 1;
            continue;
        }
        let rest: String = chars[i..].iter().collect();
        let reps: &[(&str, &str)] = &[
            ("{", "\\{{}"), ("\\", "\u{2060}"), ("&gt;", ">"), ("&lt;", "<"),
            ("&lrm;", "\u{200e}"), ("&rlm;", "\u{200f}"), ("&amp;", "&"), ("&nbsp;", "\\h"),
        ];
        let mut matched = false;
        for &(from, to) in reps {
            if rest.starts_with(from) {
                seg.push_str(to);
                i += from.chars().count();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        if chars[i] == '\n' && i + 1 < chars.len() {
            seg.push_str("\\N");
        } else if chars[i] != '\r' {
            seg.push(chars[i]);
        }
        i += 1;
    }
    let dur = if prev_ts < 0 { 0 } else { (cue_end_ms - cue_start_ms + 5) / 10 - start_cs };
    flush(&mut buf, &mut seg, dur);
    buf
}
subtitle_decoder!(WebVttDecoder, AV_CODEC_ID_WEBVTT, "webvtt", webvtt_to_ass);

// ---- JacoSub ----
fn jss_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\r' | '\n' | '\x0B' | '\x0C')
}

fn jacosub_to_ass(src_in: &str) -> String {
    let mut dst = String::new();
    let bytes: Vec<char> = src_in.chars().collect();
    let mut pos = 0usize;
    let mut directives = String::new();
    if pos < bytes.len() {
        let c = bytes[pos].to_ascii_uppercase();
        if (c >= 'A' && c <= 'Z') || c == '[' {
            while pos < bytes.len() && directives.len() < 127 {
                directives.push(bytes[pos].to_ascii_uppercase());
                pos += 1;
                if pos >= bytes.len() || jss_whitespace(bytes[pos]) {
                    break;
                }
            }
            while pos < bytes.len() && jss_whitespace(bytes[pos]) {
                pos += 1;
            }
        }
    }
    let has = |s: &str| directives.contains(s);
    let valign = if has("VB") { 1 } else if has("VM") { 2 } else if has("VT") { 4 } else { 0 };
    let halign = if has("JC") { 8 } else if has("JL") { 16 } else if has("JR") { 32 } else { 0 };
    if valign != 0 || halign != 0 {
        let v = if valign == 0 { 1 } else { valign };
        let h = if halign == 0 { 8 } else { halign };
        let an = match (v, h) {
            (1, 16) => 1, (1, 8) => 2, (1, 32) => 3,
            (2, 16) => 4, (2, 8) => 5, (2, 32) => 6,
            (4, 16) => 7, (4, 8) => 8, (4, 32) => 9,
            _ => 2,
        };
        dst.push_str(&format!("{{\\an{}}}", an));
    }
    let codes: &[(&str, &str)] = &[
        ("\\~", "~"), ("~", "{\\h}"), ("\\n", "\\N"), ("\\N", "{\\r}"),
        ("\\I", "{\\i1}"), ("\\i", "{\\i0}"), ("\\B", "{\\b1}"), ("\\b", "{\\b0}"),
        ("\\U", "{\\u1}"), ("\\u", "{\\u0}"), ("\\C", ""), ("\\F", ""),
    ];
    while pos < bytes.len() && bytes[pos] != '\n' {
        if bytes[pos] == '\\' && pos + 1 < bytes.len() && bytes[pos + 1] == '\n' {
            pos += 2;
            while pos < bytes.len() && jss_whitespace(bytes[pos]) {
                pos += 1;
            }
            continue;
        }
        let rest: String = bytes[pos..].iter().collect();
        let mut matched = false;
        for &(from, to) in codes {
            if rest.starts_with(from) {
                dst.push_str(to);
                pos += from.chars().count();
                if from == "\\C" || from == "\\F" {
                    // insert_color/font return !!*in (skip id up to whitespace in C via strchr? upstream: func returns bool of *in after code; here approximate: skip following token chars up to whitespace)
                    // C insert_color returns !!*in where in points after code; jacosub_to_ass adds that to src: skips 1 char if non-empty. Approximate with upstream: skip 1 char.
                    if pos < bytes.len() && bytes[pos] != '\n' {
                        pos += 1;
                    }
                }
                matched = true;
                break;
            }
        }
        if !matched {
            dst.push(bytes[pos]);
            pos += 1;
        }
    }
    dst
}

fn jacosub_decode_text(p: &str) -> String {
    let mut s = p;
    while !s.is_empty() && jss_whitespace(s.chars().next().unwrap()) {
        s = &s[1..];
    }
    let Some(k1) = s.find(' ') else { return String::new() };
    let s2 = &s[k1 + 1..];
    let Some(_k2) = s2.find(' ') else { return String::new() };
    let body = &s2[_k2 + 1..];
    jacosub_to_ass(body)
}
subtitle_decoder!(JacoSubDecoder, AV_CODEC_ID_JACOSUB, "jacosub", jacosub_decode_text);

// ---- SAMI ----
fn sami_to_ass(src: &str) -> String {
    let mut source = String::new();
    let mut content = String::new();
    let lower = src.to_lowercase();
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    let mut first = true;
    let mut ret_err = false;
    loop {
        // find <P
        let mut found = None;
        let mut i = pos;
        while i + 1 < bytes.len() {
            if lower.as_bytes()[i] == b'<' && lower.as_bytes()[i + 1] == b'p' {
                let c2 = bytes.get(i + 2).copied().unwrap_or(0);
                if c2 == b'>' || (c2 as char).is_whitespace() {
                    found = Some(i);
                    break;
                }
            }
            i += 1;
        }
        let Some(p) = found else { break };
        let mut dst_is_source = false;
        // tag up to '>'
        let gt = src[p..].find('>').map(|k| p + k);
        let Some(gt) = gt else { break };
        let tag = &lower[p..gt];
        if tag.contains("id=source") || tag.contains("id=\"source\"") {
            dst_is_source = true;
            source.clear();
        }
        if !first && dst_is_source == false {
            // separator before non-source paragraph handled below via content len
        }
        let target_len = if dst_is_source { source.clone() } else { content.clone() };
        if !target_len.is_empty() {
            if dst_is_source {
                source.push_str("\\N");
            } else {
                content.push_str("\\N");
            }
        }
        first = false;
        pos = gt + 1;
        // skip whitespace; &nbsp; => empty event
        let mut q = pos;
        while q < bytes.len() && (bytes[q] as char).is_whitespace() {
            q += 1;
        }
        if src[q..].starts_with("&nbsp;") {
            ret_err = true;
            break;
        }
        let mut prev_space = false;
        while q < bytes.len() {
            if bytes[q] == b'<' {
                let rest = &lower[q..];
                if rest.starts_with("<p") {
                    let c2 = bytes.get(q + 2).copied().unwrap_or(0);
                    if c2 == b'>' || (c2 as char).is_whitespace() {
                        break;
                    }
                }
                if rest.starts_with("<br") {
                    if dst_is_source {
                        source.push_str("\\N");
                    } else {
                        content.push_str("\\N");
                    }
                    while q < bytes.len() && bytes[q] != b'>' {
                        q += 1;
                    }
                    if q < bytes.len() {
                        q += 1;
                    }
                    continue;
                }
            }
            let c = bytes[q] as char;
            if !c.is_whitespace() {
                if dst_is_source {
                    source.push(c);
                } else {
                    content.push(c);
                }
            } else if !prev_space {
                if dst_is_source {
                    source.push(' ');
                } else {
                    content.push(' ');
                }
            }
            prev_space = c.is_whitespace();
            q += 1;
        }
        pos = q;
    }
    if ret_err {
        return String::new();
    }
    let mut full = String::new();
    if !source.is_empty() {
        full.push_str(&format!("{{\\i1}}{}{{\\i0}}\\N", htmlmarkup_to_ass(&source)));
    }
    full.push_str(&htmlmarkup_to_ass(&content));
    full
}
subtitle_decoder!(SamiDecoder, AV_CODEC_ID_SAMI, "sami", sami_to_ass);

// ---- raw text family (text/vplayer/stl/pjs/subviewer1) ----
fn ass_bprint_text_event(text: &[u8], linebreaks: Option<&str>, keep_ass_markup: bool) -> String {
    let mut out = String::new();
    let s = String::from_utf8_lossy(text).into_owned();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\0' {
            break;
        }
        if let Some(lb) = linebreaks {
            if lb.contains(c) {
                out.push_str("\\N");
                i += 1;
                continue;
            }
        }
        if !keep_ass_markup && c == '{' {
            out.push_str("\\{{}");
        } else if !keep_ass_markup && c == '\\' {
            out.push('\\');
            out.push('\u{2060}');
        } else if c == '\n' {
            if i < chars.len() - 1 {
                out.push_str("\\N");
            }
        } else if c == '\r' && i + 1 < chars.len() && chars[i + 1] == '\n' {
            i += 1;
            continue;
        } else {
            out.push(c);
        }
        i += 1;
    }
    out
}

#[derive(Debug, Default)]
pub struct TextFamilyDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
}

impl TextFamilyDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    #[must_use]
    pub fn with_id(id: i32) -> Self {
        Self { codec_id: id, ..Self::default() }
    }
    fn linebreaks(&self) -> Option<&'static str> {
        match self.codec_id {
            AV_CODEC_ID_VPLAYER | AV_CODEC_ID_STL | AV_CODEC_ID_PJS | AV_CODEC_ID_SUBVIEWER1 => Some("|"),
            _ => None,
        }
    }
}

impl Decoder for TextFamilyDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if pkt.data().is_empty() {
                    return Ok(());
                }
                let text = ass_bprint_text_event(pkt.data(), self.linebreaks(), false);
                self.queue.push_back(ass_frame(text));
                Ok(())
            }
        }
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }
    fn codec_id(&self) -> i32 {
        self.codec_id
    }
    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_VPLAYER => "vplayer",
            AV_CODEC_ID_STL => "stl",
            AV_CODEC_ID_PJS => "pjs",
            AV_CODEC_ID_SUBVIEWER1 => "subviewer1",
            _ => "text",
        }
    }
}
// Closed Captions (EIA-608) decoder - port of ccaption_dec.c (buffered mode).
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EIA_608;

const ROWS: usize = 15;
const COLS: usize = 32;

const CHARSET_OVERRIDES: [[&str; 128]; 4] = {
    let mut t = [[""; 128]; 4];
    // CCSET_BASIC_AMERICAN
    t[0][0x27] = "\u{2019}";
    t[0][0x2A] = "\u{00E1}";
    t[0][0x5C] = "\u{00E9}";
    t[0][0x5E] = "\u{00ED}";
    t[0][0x5F] = "\u{00F3}";
    t[0][0x60] = "\u{00FA}";
    t[0][0x7B] = "\u{00E7}";
    t[0][0x7C] = "\u{00F7}";
    t[0][0x7D] = "\u{00D1}";
    t[0][0x7E] = "\u{00F1}";
    t[0][0x7F] = "\u{2588}";
    // CCSET_SPECIAL_AMERICAN
    t[1][0x30] = "\u{00AE}";
    t[1][0x31] = "\u{00B0}";
    t[1][0x32] = "\u{00BD}";
    t[1][0x33] = "\u{00BF}";
    t[1][0x34] = "\u{2122}";
    t[1][0x35] = "\u{00A2}";
    t[1][0x36] = "\u{00A3}";
    t[1][0x37] = "\u{266A}";
    t[1][0x38] = "\u{00E0}";
    t[1][0x39] = "\u{00A0}";
    t[1][0x3A] = "\u{00E8}";
    t[1][0x3B] = "\u{00E2}";
    t[1][0x3C] = "\u{00EA}";
    t[1][0x3D] = "\u{00EE}";
    t[1][0x3E] = "\u{00F4}";
    t[1][0x3F] = "\u{00FB}";
    // CCSET_EXTENDED_SPANISH_FRENCH_MISC
    t[2][0x20] = "\u{00C1}";
    t[2][0x21] = "\u{00C9}";
    t[2][0x22] = "\u{00D3}";
    t[2][0x23] = "\u{00DA}";
    t[2][0x24] = "\u{00DC}";
    t[2][0x25] = "\u{00FC}";
    t[2][0x26] = "\u{00B4}";
    t[2][0x27] = "\u{00A1}";
    t[2][0x28] = "*";
    t[2][0x29] = "\u{2018}";
    t[2][0x2A] = "-";
    t[2][0x2B] = "\u{00A9}";
    t[2][0x2C] = "\u{2120}";
    t[2][0x2D] = "\u{00B7}";
    t[2][0x2E] = "\u{201C}";
    t[2][0x2F] = "\u{201D}";
    t[2][0x30] = "\u{00C0}";
    t[2][0x31] = "\u{00C2}";
    t[2][0x32] = "\u{00C7}";
    t[2][0x33] = "\u{00C8}";
    t[2][0x34] = "\u{00CA}";
    t[2][0x35] = "\u{00CB}";
    t[2][0x36] = "\u{00EB}";
    t[2][0x37] = "\u{00CE}";
    t[2][0x38] = "\u{00CF}";
    t[2][0x39] = "\u{00EF}";
    t[2][0x3A] = "\u{00D4}";
    t[2][0x3B] = "\u{00D9}";
    t[2][0x3C] = "\u{00F9}";
    t[2][0x3D] = "\u{00DB}";
    t[2][0x3E] = "\u{00AB}";
    t[2][0x3F] = "\u{00BB}";
    // CCSET_EXTENDED_PORTUGUESE_GERMAN_DANISH
    t[3][0x20] = "\u{00C3}";
    t[3][0x21] = "\u{00E3}";
    t[3][0x22] = "\u{00CD}";
    t[3][0x23] = "\u{00CC}";
    t[3][0x24] = "\u{00EC}";
    t[3][0x25] = "\u{00D2}";
    t[3][0x26] = "\u{00F2}";
    t[3][0x27] = "\u{00D5}";
    t[3][0x28] = "\u{00F5}";
    t[3][0x29] = "{";
    t[3][0x2A] = "}";
    t[3][0x2B] = "\\";
    t[3][0x2C] = "^";
    t[3][0x2D] = "_";
    t[3][0x2E] = "|";
    t[3][0x2F] = "~";
    t[3][0x30] = "\u{00C4}";
    t[3][0x31] = "\u{00E4}";
    t[3][0x32] = "\u{00D6}";
    t[3][0x33] = "\u{00F6}";
    t[3][0x34] = "\u{00DF}";
    t[3][0x35] = "\u{00A5}";
    t[3][0x36] = "\u{00A4}";
    t[3][0x37] = "\u{00A6}";
    t[3][0x38] = "\u{00C5}";
    t[3][0x39] = "\u{00E5}";
    t[3][0x3A] = "\u{00D8}";
    t[3][0x3B] = "\u{00F8}";
    t[3][0x3C] = "\u{250C}";
    t[3][0x3D] = "\u{2510}";
    t[3][0x3E] = "\u{2514}";
    t[3][0x3F] = "\u{2518}";
    t
};

const BG_ATTRIBS: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 8]; // CCCOL_*
const PAC2: [[u8; 3]; 32] = [
    [0, 0, 0], [0, 2, 0], [1, 0, 0], [1, 2, 0], [2, 0, 0], [2, 2, 0], [3, 0, 0], [3, 2, 0],
    [4, 0, 0], [4, 2, 0], [5, 0, 0], [5, 2, 0], [6, 0, 0], [6, 2, 0], [0, 1, 0], [0, 3, 0],
    [0, 0, 0], [0, 2, 0], [0, 0, 4], [0, 2, 4], [0, 0, 8], [0, 2, 8], [0, 0, 12], [0, 2, 12],
    [0, 0, 16], [0, 2, 16], [0, 0, 20], [0, 2, 20], [0, 0, 24], [0, 2, 24], [0, 0, 28], [0, 2, 28],
];

#[derive(Clone)]
struct Screen {
    chars: [[u8; COLS + 1]; ROWS + 1],
    charsets: [[u8; COLS + 1]; ROWS + 1],
    colors: [[u8; COLS + 1]; ROWS + 1],
    bgs: [[u8; COLS + 1]; ROWS + 1],
    fonts: [[u8; COLS + 1]; ROWS + 1],
    row_used: i16,
}

impl Default for Screen {
    fn default() -> Self {
        Self {
            chars: [[0; COLS + 1]; ROWS + 1],
            charsets: [[0; COLS + 1]; ROWS + 1],
            colors: [[0; COLS + 1]; ROWS + 1],
            bgs: [[0; COLS + 1]; ROWS + 1],
            fonts: [[0; COLS + 1]; ROWS + 1],
            row_used: 0,
        }
    }
}

pub struct CcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    screen: [Screen; 2],
    active: usize,
    cursor_row: u8,
    cursor_col: u8,
    cursor_color: u8,
    bg_color: u8,
    cursor_font: u8,
    cursor_charset: u8,
    mode: i32, // 0 popon 1 painton 2 rollup 3 text
    rollup: i32,
    prev_cmd: [u8; 2],
    data_field: i32,
    buffer_changed: bool,
    pub buffers: [String; 2],
    buffer_index: usize,
}

impl Default for CcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            screen: [Screen::default(), Screen::default()],
            active: 0,
            cursor_row: 10,
            cursor_col: 0,
            cursor_color: 0,
            bg_color: 8,
            cursor_font: 0,
            cursor_charset: 0,
            mode: 2,
            rollup: 2,
            prev_cmd: [0, 0],
            data_field: -1,
            buffer_changed: false,
            buffers: [String::new(), String::new()],
            buffer_index: 0,
        }
    }
}

fn parity_even(b: u8) -> bool {
    b.count_ones() % 2 == 0
}

impl CcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn writing_screen(&self) -> usize {
        if self.mode == 0 {
            1 - self.active
        } else {
            self.active
        }
    }

    fn write_char(&mut self, si: usize, ch: u8) {
        let col = self.cursor_col as usize;
        let row = self.cursor_row as usize;
        if col < COLS {
            self.screen[si].chars[row][col] = ch;
            self.screen[si].fonts[row][col] = self.cursor_font;
            self.screen[si].colors[row][col] = self.cursor_color;
            self.screen[si].bgs[row][col] = self.bg_color;
            self.screen[si].charsets[row][col] = self.cursor_charset;
            self.cursor_charset = 0;
            if ch != 0 {
                self.cursor_col += 1;
            }
        }
    }

    fn capture_screen(&mut self) -> String {
        let si = self.active;
        let screen = self.screen[si].clone();
        let mut out = String::new();
        if screen.row_used == 0 {
            self.buffers[self.buffer_index] = out;
            self.buffer_changed = true;
            return String::new();
        }
        let mut tab = usize::MAX;
        for i in 0..ROWS {
            if screen.row_used & (1 << i) != 0 {
                let mut j = 0;
                while j < COLS && screen.chars[i][j] == b' ' && screen.charsets[i][j] == 0 {
                    j += 1;
                }
                if j < tab {
                    tab = j;
                }
            }
        }
        let mut prev_font: i32 = 0;
        let mut prev_color: i32 = 0;
        let mut prev_bg: i32 = 8;
        for i in 0..ROWS {
            if screen.row_used & (1 << i) == 0 {
                continue;
            }
            let mut j = 0usize;
            while j < COLS && screen.chars[i][j] == b' ' && screen.charsets[i][j] == 0 && j < tab {
                j += 1;
            }
            let x = (384.0 * (0.1 + 0.0250 * j as f64)) as i32;
            let y = (288.0 * (0.1 + 0.0533 * i as f64)) as i32;
            out.push_str(&format!("{{\\an7}}{{\\pos({},{})}}", x, y));
            let mut seen_char = false;
            while j < COLS {
                let ch = screen.chars[i][j];
                if ch == 0 {
                    break;
                }
                let font = screen.fonts[i][j] as i32;
                let color = screen.colors[i][j] as i32;
                let bg = screen.bgs[i][j] as i32;
                if prev_font != font {
                    let e = match prev_font {
                        1 => "{\\i0}",
                        2 => "{\\u0}",
                        3 => "{\\u0}{\\i0}",
                        _ => "",
                    };
                    let s = match font {
                        1 => "{\\i1}",
                        2 => "{\\u1}",
                        3 => "{\\u1}{\\i1}",
                        _ => "",
                    };
                    out.push_str(e);
                    out.push_str(s);
                }
                if prev_color != color {
                    out.push_str(match color {
                        1 => "{\\c&H00FF00&}",
                        2 => "{\\c&HFF0000&}",
                        3 => "{\\c&HFFFF00&}",
                        4 => "{\\c&H0000FF&}",
                        5 => "{\\c&H00FFFF&}",
                        6 => "{\\c&HFF00FF&}",
                        _ => "{\\c&HFFFFFF&}",
                    });
                }
                if prev_bg != bg {
                    out.push_str(match bg {
                        0 => "{\\3c&HFFFFFF&}",
                        1 => "{\\3c&H00FF00&}",
                        2 => "{\\3c&HFF0000&}",
                        3 => "{\\3c&HFFFF00&}",
                        4 => "{\\3c&H0000FF&}",
                        5 => "{\\3c&H00FFFF&}",
                        6 => "{\\3c&HFF00FF&}",
                        8 => "{\\3c&H000000&}",
                        _ => "{\\3c&H000000&}",
                    });
                }
                prev_font = font;
                prev_color = color;
                prev_bg = bg;
                let ov = CHARSET_OVERRIDES[screen.charsets[i][j] as usize][ch as usize];
                if !ov.is_empty() {
                    out.push_str(ov);
                    seen_char = true;
                } else if ch == b' ' && !seen_char {
                    out.push_str("\\h");
                } else {
                    out.push(ch as char);
                    seen_char = true;
                }
                j += 1;
            }
            out.push_str("\\N");
        }
        if out.ends_with("\\N") {
            out.truncate(out.len() - 2);
        }
        self.buffers[self.buffer_index] = out.clone();
        self.buffer_changed = true;
        out
    }

    fn roll_up(&mut self) {
        if self.mode == 3 {
            return;
        }
        let si = self.writing_screen();
        let keep = ((self.cursor_row as i32 + 1).min(self.rollup)).max(0) as usize;
        for i in 0..ROWS {
            if (i as i32) > self.cursor_row as i32 - keep as i32 && (i as i32) <= self.cursor_row as i32 {
                continue;
            }
            self.screen[si].row_used &= !(1 << i);
        }
        if self.screen[si].row_used != 0 {
            for k in 0..keep {
                let i_row = self.cursor_row as usize - keep + k + 1;
                if i_row + 1 > ROWS {
                    continue;
                }
                self.screen[si].chars[i_row] = self.screen[si].chars[i_row + 1];
                self.screen[si].colors[i_row] = self.screen[si].colors[i_row + 1];
                self.screen[si].bgs[i_row] = self.screen[si].bgs[i_row + 1];
                self.screen[si].fonts[i_row] = self.screen[si].fonts[i_row + 1];
                self.screen[si].charsets[i_row] = self.screen[si].charsets[i_row + 1];
                if self.screen[si].row_used & (1 << (i_row + 1)) != 0 {
                    self.screen[si].row_used |= 1 << i_row;
                }
            }
        }
        self.screen[si].row_used &= !(1 << self.cursor_row);
    }

    fn handle_edm(&mut self) {
        let _ = self.capture_screen();
        self.screen[self.active].row_used = 0;
        self.bg_color = 8;
    }

    fn handle_eoc(&mut self) {
        self.active = 1 - self.active;
        self.handle_edm();
        self.cursor_col = 0;
    }

    fn handle_pac(&mut self, hi: u8, lo: u8) {
        const ROW_MAP: [i32; 16] = [11, -1, 1, 2, 3, 4, 12, 13, 14, 15, 5, 6, 7, 8, 9, 10];
        let index = (((hi as usize) << 1) & 0x0E) | (((lo as usize) >> 5) & 0x01);
        if ROW_MAP[index] <= 0 {
            return;
        }
        let lo5 = (lo & 0x1F) as usize;
        self.cursor_row = (ROW_MAP[index] - 1) as u8;
        self.cursor_color = PAC2[lo5][0];
        self.cursor_font = PAC2[lo5][1];
        self.cursor_charset = 0;
        self.cursor_col = 0;
        let si = self.writing_screen();
        for _ in 0..PAC2[lo5][2] {
            self.write_char(si, b' ');
        }
    }

    fn handle_char(&mut self, hi: u8, lo: u8) {
        let si = self.writing_screen();
        self.screen[si].row_used |= 1 << self.cursor_row;
        match hi {
            0x11 => self.cursor_charset = 1,
            0x12 => {
                if self.cursor_col > 0 {
                    self.cursor_col -= 1;
                }
                self.cursor_charset = 2;
            }
            0x13 => {
                if self.cursor_col > 0 {
                    self.cursor_col -= 1;
                }
                self.cursor_charset = 3;
            }
            _ => {
                self.cursor_charset = 0;
                self.write_char(si, hi);
            }
        }
        if lo != 0 {
            self.write_char(si, lo);
        }
        self.write_char(si, 0);
    }

    fn process(&mut self, hi: u8, lo: u8) {
        if hi == self.prev_cmd[0] && lo == self.prev_cmd[1] {
            return;
        }
        self.prev_cmd = [hi, lo];
        if (hi == 0x10 && (0x40..=0x5F).contains(&lo)) || ((0x11..=0x17).contains(&hi) && (0x40..=0x7F).contains(&lo)) {
            self.handle_pac(hi, lo);
        } else if (hi == 0x11 && (0x20..=0x2F).contains(&lo)) || (hi == 0x17 && (0x2E..=0x2F).contains(&lo)) {
            let i = (lo - 0x20) as usize;
            if i < 32 {
                self.cursor_color = PAC2[i][0];
                self.cursor_font = PAC2[i][1];
                let si = self.writing_screen();
                self.screen[si].row_used |= 1 << self.cursor_row;
                self.write_char(si, b' ');
            }
        } else if hi == 0x10 && (0x20..=0x2F).contains(&lo) {
            self.bg_color = BG_ATTRIBS[((lo & 0xF) >> 1) as usize];
        } else if hi == 0x14 || hi == 0x15 || hi == 0x1C {
            match lo {
                0x20 => self.mode = 0,
                0x24 => {
                    let si = self.writing_screen();
                    self.write_char(si, 0);
                }
                0x25 | 0x26 | 0x27 => {
                    self.rollup = (lo - 0x23) as i32;
                    self.mode = 2;
                }
                0x29 => self.mode = 1,
                0x2B => self.mode = 3,
                0x2C => self.handle_edm(),
                0x2D => {
                    let _ = self.capture_screen();
                    self.roll_up();
                    self.cursor_col = 0;
                }
                0x2E => {}
                0x2F => self.handle_eoc(),
                _ => {}
            }
        } else if (0x11..=0x13).contains(&hi) {
            self.handle_char(hi, lo);
        } else if hi >= 0x20 {
            self.handle_char(hi, lo);
            self.prev_cmd = [0, 0];
        } else if hi == 0x17 && (0x21..=0x23).contains(&lo) {
            for _ in 0..(lo - 0x20) {
                self.handle_char(b' ', 0);
            }
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut emitted: Option<String> = None;
        let mut i = 0usize;
        while i + 2 < data.len() {
            let cc_valid = (data[i] & 4) >> 2;
            let cc_type = data[i] & 3;
            let mut hi = data[i + 1];
            if cc_valid == 0 {
                i += 3;
                continue;
            }
            if cc_type == 0 || cc_type == 1 {
                if !parity_even(data[i + 2]) {
                    i += 3;
                    continue;
                }
                if !parity_even(data[i + 1]) {
                    hi = 0x7F;
                }
            }
            if (data[i] == 0xFA || data[i] == 0xFC || data[i] == 0xFD) && (data[i + 1] & 0x7F) == 0 && (data[i + 2] & 0x7F) == 0 {
                i += 3;
                continue;
            }
            if cc_type == 2 || cc_type == 3 {
                i += 3;
                continue;
            }
            if self.data_field < 0 {
                self.data_field = cc_type as i32;
            }
            if cc_type as i32 != self.data_field {
                i += 3;
                continue;
            }
            self.process(hi & 0x7F, data[i + 2] & 0x7F);
            if self.buffer_changed {
                self.buffer_changed = false;
                if self.mode == 0 {
                    self.buffer_index = 1 - self.buffer_index;
                }
                let txt = self.buffers[self.buffer_index].clone();
                if !txt.trim_matches(|c: char| c == '{' || c == '}' || c == '\\' || c == 'N' || c.is_whitespace()).is_empty() || !txt.is_empty() {
                    emitted = Some(txt);
                }
            }
            i += 3;
        }
        match emitted {
            Some(t) => {
                let mut frame = AVFrame::new();
                frame.format = -1;
                frame.buf[0] = Some(AVBuffer::from_bytes(t.as_bytes()));
                frame.linesize[0] = t.len() as i32;
                Ok(Some(frame))
            }
            None => Ok(None),
        }
    }
}

impl Decoder for CcDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.mode = 2;
        self.rollup = 2;
        self.cursor_row = 10;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.screen = [Screen::default(), Screen::default()];
                self.prev_cmd = [0, 0];
                self.mode = 2;
                self.rollup = 2;
                self.cursor_row = 10;
                self.cursor_col = 0;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
                Ok(())
            }
        }
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_EIA_608
    }
    fn name(&self) -> &'static str {
        "cc_dec"
    }
}
