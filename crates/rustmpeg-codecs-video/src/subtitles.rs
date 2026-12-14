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
