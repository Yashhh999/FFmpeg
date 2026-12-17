//! `libavutil/avstring.c` + `avstring.h` string helpers.
//!
//! Literal ports over Rust slices/strings with C-string (NUL-terminated)
//! semantics preserved:
//!
//! * search/prefix helpers return the byte offset of the match
//!   (`Option<usize>`) where C returns a pointer, and `av_strstart`/
//!   `av_stristart` return the offset *past* the prefix (C's `*ptr`);
//! * `av_strlcpy`/`av_strlcat` operate on raw `&[u8]` buffers and keep the
//!   exact return value (the length `strlcpy` would have written);
//! * `av_strtok` works on `&[u8]` like the C `char *` API;
//! * `av_utf8_decode` takes `(buf, pos)` instead of `(bufp, buf_end)` and
//!   keeps the exact pointer updates of the C code on every error path.
//!
//! Already delivered by the `opt.c` port and re-exported here (single
//! definition, Rust-idiomatic signatures): `av_strcasecmp`, `av_strncasecmp`
//! (`i32`), `av_match_name` (`bool`), `av_get_token` (`(&str, &mut usize)`).

use std::fmt;

pub use crate::opt::{av_get_token, av_match_name, av_strcasecmp, av_strncasecmp};

/// `av_isspace` (avstring.h): `" \f\n\r\t\v"`.
#[inline]
pub fn av_isspace(c: u8) -> bool {
    matches!(c, b' ' | 0x0c | b'\n' | b'\r' | b'\t' | 0x0b)
}

/// `av_toupper` (ASCII only).
#[inline]
fn av_toupper(c: u8) -> u8 {
    if c.is_ascii_lowercase() { c ^ 0x20 } else { c }
}

// `av_match_name` (opt.rs) uses this same `av_isspace` set via its own table.

/// `int av_strstart(const char *str, const char *pfx, const char **ptr)`.
///
/// Returns `Some(pfx.len())` (the C `*ptr`) when `pfx` is a prefix of `str`.
#[must_use]
pub fn av_strstart(s: &str, pfx: &str) -> Option<usize> {
    if s.as_bytes().starts_with(pfx.as_bytes()) {
        Some(pfx.len())
    } else {
        None
    }
}

/// `int av_stristart(const char *str, const char *pfx, const char **ptr)`.
#[must_use]
pub fn av_stristart(s: &str, pfx: &str) -> Option<usize> {
    stristart_bytes(s.as_bytes(), pfx.as_bytes()).then_some(pfx.len())
}

/// Byte-level `av_stristart` (C strings: a missing byte is the NUL terminator).
fn stristart_bytes(s: &[u8], pfx: &[u8]) -> bool {
    for (i, &p) in pfx.iter().enumerate() {
        let c = s.get(i).copied().unwrap_or(0);
        if av_toupper(p) != av_toupper(c) {
            return false;
        }
    }
    true
}

/// `char *av_stristr(const char *s1, const char *s2)`.
///
/// Returns the byte offset of the first case-insensitive occurrence (an
/// empty needle matches at 0). Like C the offset is a byte position, so for
/// valid UTF-8 needles it always lands on a character boundary.
#[must_use]
pub fn av_stristr(s1: &str, s2: &str) -> Option<usize> {
    if s2.is_empty() {
        return Some(0);
    }
    let hay = s1.as_bytes();
    let ndl = s2.as_bytes();
    (0..=hay.len()).find(|&i| stristart_bytes(&hay[i..], ndl))
}

/// `char *av_strnstr(const char *haystack, const char *needle,
///                   size_t hay_length)`.
#[must_use]
pub fn av_strnstr(haystack: &str, needle: &str, hay_length: usize) -> Option<usize> {
    let needle_len = needle.len();
    if needle_len == 0 {
        return Some(0);
    }
    let hay = haystack.as_bytes();
    let ndl = needle.as_bytes();
    let mut remaining = hay_length;
    let mut pos = 0usize;
    while remaining >= needle_len {
        remaining -= 1;
        if hay.get(pos..pos + needle_len) == Some(ndl) {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

/// C `strlen` capped at the slice length.
fn c_strlen(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b == 0).unwrap_or(buf.len())
}

/// `size_t av_strlcpy(char *dst, const char *src, size_t size)`.
///
/// `dst.len()` is the C `size`. Returns `len + strlen(src) - 1` exactly like
/// upstream (the length the copy would need).
pub fn av_strlcpy(dst: &mut [u8], src: &[u8]) -> usize {
    let size = dst.len();
    let mut len = 0usize;
    let mut si = 0usize;
    loop {
        len += 1;
        if !(len < size && si < src.len() && src[si] != 0) {
            break;
        }
        dst[len - 1] = src[si];
        si += 1;
    }
    if len <= size {
        dst[len - 1] = 0;
    }
    let rest = src[si..].iter().take_while(|&&b| b != 0).count();
    len + rest - 1
}

/// `size_t av_strlcat(char *dst, const char *src, size_t size)`.
pub fn av_strlcat(dst: &mut [u8], src: &[u8]) -> usize {
    let len = c_strlen(dst);
    if dst.len() <= len + 1 {
        return len + src.iter().take_while(|&&b| b != 0).count();
    }
    len + av_strlcpy(&mut dst[len..], src)
}

/// `size_t av_strlcatf(char *dst, size_t size, const char *fmt, ...)`.
///
/// Rust has no variadics: `args` is the already-formatted argument list
/// (`format_args!(...)`), which is what `vsnprintf` consumes.
pub fn av_strlcatf(dst: &mut [u8], args: fmt::Arguments<'_>) -> usize {
    let len = c_strlen(dst);
    let text = format!("{args}");
    let avail = if dst.len() > len { dst.len() - len } else { 0 };
    if avail > 0 {
        let n = text.len().min(avail - 1);
        dst[len..len + n].copy_from_slice(&text.as_bytes()[..n]);
        dst[len + n] = 0;
    }
    len + text.len()
}

/// `char *av_asprintf(const char *fmt, ...)`.
///
/// Returns `None` when formatting fails (C returns NULL when `vsnprintf`
/// reports a negative length).
#[must_use]
pub fn av_asprintf(args: fmt::Arguments<'_>) -> Option<String> {
    let mut out = String::new();
    fmt::write(&mut out, args).ok()?;
    Some(out)
}

/// `char *av_strtok(char *s, const char *delim, char **saveptr)`.
///
/// Byte-slice model of the in-place C tokenizer: the returned token and
/// `saveptr` are slices of the input; the delimiter bytes are not zeroed in
/// the source (Rust cannot mutate a shared slice), which is the only
/// observable difference.
pub fn av_strtok<'a>(
    s: Option<&'a [u8]>,
    delim: &[u8],
    saveptr: &mut Option<&'a [u8]>,
) -> Option<&'a [u8]> {
    let s = match s {
        Some(s) => s,
        None => (*saveptr)?,
    };
    let mut i = 0usize;
    while i < s.len() && delim.contains(&s[i]) {
        i += 1;
    }
    if i >= s.len() {
        *saveptr = None;
        return None;
    }
    let mut j = i + 1;
    while j < s.len() && !delim.contains(&s[j]) {
        j += 1;
    }
    if j < s.len() {
        *saveptr = Some(&s[j + 1..]);
    } else {
        *saveptr = None;
    }
    Some(&s[i..j])
}

/// `char *av_strireplace(const char *str, const char *from, const char *to)`.
#[must_use]
pub fn av_strireplace(s: &str, from: &str, to: &str) -> Option<String> {
    if from.is_empty() {
        return Some(s.to_owned());
    }
    let mut out = String::new();
    let mut p = s;
    while let Some(idx) = av_stristr(p, from) {
        out.push_str(&p[..idx]);
        p = &p[idx + from.len()..];
        out.push_str(to);
    }
    out.push_str(p);
    Some(out)
}

/// `FFMAX3` on optional indexes.
fn max3(a: Option<usize>, b: Option<usize>, c: Option<usize>) -> Option<usize> {
    match (a, b, c) {
        (None, None, None) => None,
        (x, y, z) => Some([x, y, z].into_iter().flatten().max().unwrap_or(0)),
    }
}

/// `const char *av_basename(const char *path)`.
///
/// On Windows (`HAVE_DOS_PATHS`) `\\` and `:` also separate, like upstream.
#[must_use]
pub fn av_basename(path: Option<&str>) -> &str {
    let Some(path) = path else {
        return ".";
    };
    if path.is_empty() {
        return ".";
    }
    let mut p = path.rfind('/');
    if cfg!(windows) {
        let q = path.rfind('\\');
        let d = path.find(':');
        p = max3(p, q, d);
    }
    match p {
        None => path,
        Some(i) => &path[i + 1..],
    }
}

/// `const char *av_dirname(char *path)`.
///
/// Truncates `path` at the last separator and returns the prefix; returns
/// `"."` (leaving `path` untouched) when there is no separator.
pub fn av_dirname(path: Option<&mut String>) -> String {
    let Some(path) = path else {
        return ".".to_owned();
    };
    let mut p = path.rfind('/');
    if cfg!(windows) {
        let q = path.rfind('\\');
        let d = path.find(':').map(|i| i + 1);
        p = max3(p, q, d);
    }
    match p {
        None => ".".to_owned(),
        Some(i) => {
            path.truncate(i);
            path.clone()
        }
    }
}

/// `char *av_append_path_component(const char *path, const char *component)`.
#[must_use]
pub fn av_append_path_component(path: Option<&str>, component: Option<&str>) -> Option<String> {
    let path = match path {
        None => return av_strdup_owned(component),
        Some(p) => p,
    };
    let component = match component {
        None => return Some(path.to_owned()),
        Some(c) => c,
    };

    let p_len = path.len();
    let c_len = component.len();
    if p_len > usize::MAX - c_len || p_len + c_len > usize::MAX - 2 {
        return None;
    }
    let mut fullpath = vec![0u8; p_len + c_len + 2];
    let mut plen = p_len;
    if p_len > 0 {
        av_strlcpy(&mut fullpath[..p_len + 1], path.as_bytes());
        if c_len > 0 {
            if fullpath[plen - 1] != b'/' && component.as_bytes()[0] != b'/' {
                fullpath[plen] = b'/';
                plen += 1;
            } else if fullpath[plen - 1] == b'/' && component.as_bytes()[0] == b'/' {
                plen -= 1;
            }
        }
    }
    av_strlcpy(&mut fullpath[plen..plen + c_len + 1], component.as_bytes());
    fullpath[plen + c_len] = 0;
    Some(String::from_utf8_lossy(&fullpath[..plen + c_len]).into_owned())
}

fn av_strdup_owned(s: Option<&str>) -> Option<String> {
    s.map(ToOwned::to_owned)
}

/// `enum AVEscapeMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AVEscapeMode {
    /// `AV_ESCAPE_MODE_AUTO`
    Auto,
    /// `AV_ESCAPE_MODE_BACKSLASH`
    Backslash,
    /// `AV_ESCAPE_MODE_QUOTE`
    Quote,
    /// `AV_ESCAPE_MODE_XML`
    Xml,
}

/// `AV_ESCAPE_FLAG_WHITESPACE`.
pub const AV_ESCAPE_FLAG_WHITESPACE: i32 = 1 << 0;
/// `AV_ESCAPE_FLAG_STRICT`.
pub const AV_ESCAPE_FLAG_STRICT: i32 = 1 << 1;
/// `AV_ESCAPE_FLAG_XML_SINGLE_QUOTES`.
pub const AV_ESCAPE_FLAG_XML_SINGLE_QUOTES: i32 = 1 << 2;
/// `AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES`.
pub const AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES: i32 = 1 << 3;

/// `av_bprint_escape` (bprint.c) as used by `av_escape`, with an unbounded
/// output buffer. Kept private: `bprint.c` is a separate tracked entry.
fn bprint_escape(src: &str, special_chars: Option<&str>, mode: AVEscapeMode, flags: i32) -> String {
    let mode = if mode == AVEscapeMode::Auto {
        AVEscapeMode::Backslash
    } else {
        mode
    };
    let mut out = String::new();
    match mode {
        AVEscapeMode::Quote => {
            out.push('\'');
            for c in src.chars() {
                if c == '\'' {
                    out.push_str("'\\''");
                } else {
                    out.push(c);
                }
            }
            out.push('\'');
        }
        AVEscapeMode::Xml => {
            for c in src.chars() {
                match c {
                    '&' => out.push_str("&amp;"),
                    '<' => out.push_str("&lt;"),
                    '>' => out.push_str("&gt;"),
                    '\'' if flags & AV_ESCAPE_FLAG_XML_SINGLE_QUOTES != 0 => out.push_str("&apos;"),
                    '"' if flags & AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES != 0 => out.push_str("&quot;"),
                    _ => out.push(c),
                }
            }
        }
        // AV_ESCAPE_MODE_BACKSLASH or unknown
        _ => {
            let chars: Vec<char> = src.chars().collect();
            for (i, &c) in chars.iter().enumerate() {
                let is_first_last = i == 0 || i + 1 == chars.len();
                let is_ws = matches!(c, ' ' | '\n' | '\t' | '\r');
                let is_strictly_special = special_chars.is_some_and(|s| s.contains(c));
                let is_special = is_strictly_special
                    || matches!(c, '\'' | '\\')
                    || (is_ws && flags & AV_ESCAPE_FLAG_WHITESPACE != 0);
                if is_strictly_special
                    || (flags & AV_ESCAPE_FLAG_STRICT == 0
                        && (is_special || (is_ws && is_first_last)))
                {
                    out.push('\\');
                }
                out.push(c);
            }
        }
    }
    out
}

/// `int av_escape(char **dst, const char *src, const char *special_chars,
///                enum AVEscapeMode mode, int flags)`.
///
/// Returns the escaped string (the C function's `*dst`); the C return value
/// is the string length on success.
#[must_use]
pub fn av_escape(
    src: &str,
    special_chars: Option<&str>,
    mode: AVEscapeMode,
    flags: i32,
) -> String {
    bprint_escape(src, special_chars, mode, flags)
}

/// `AV_UTF8_FLAG_ACCEPT_INVALID_BIG_CODES`.
pub const AV_UTF8_FLAG_ACCEPT_INVALID_BIG_CODES: u32 = 1;
/// `AV_UTF8_FLAG_ACCEPT_NON_CHARACTERS`.
pub const AV_UTF8_FLAG_ACCEPT_NON_CHARACTERS: u32 = 2;
/// `AV_UTF8_FLAG_ACCEPT_SURROGATES`.
pub const AV_UTF8_FLAG_ACCEPT_SURROGATES: u32 = 4;
/// `AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES`.
pub const AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES: u32 = 8;
/// `AV_UTF8_FLAG_ACCEPT_ALL`.
pub const AV_UTF8_FLAG_ACCEPT_ALL: u32 = AV_UTF8_FLAG_ACCEPT_INVALID_BIG_CODES
    | AV_UTF8_FLAG_ACCEPT_NON_CHARACTERS
    | AV_UTF8_FLAG_ACCEPT_SURROGATES;

/// `int av_utf8_decode(int32_t *codep, const uint8_t **bufp,
///                     const uint8_t *buf_end, unsigned int flags)`.
///
/// `pos` is the C `*bufp`; `buf` is the whole addressable range and
/// `buf.len()` is `buf_end`. Returns 0 or `AVERROR(EILSEQ)`.
pub fn av_utf8_decode(codep: &mut i32, buf: &[u8], pos: &mut usize, flags: u32) -> i32 {
    // EILSEQ differs between the C runtimes FFmpeg builds on.
    #[cfg(windows)]
    const EILSEQ: i32 = 42; // MSVC / MinGW errno
    #[cfg(not(windows))]
    const EILSEQ: i32 = 84; // POSIX
    let eilseq = crate::error::averror(EILSEQ);
    let mut p = *pos;
    let end = buf.len();
    if p >= end {
        return 0;
    }
    let mut code = u64::from(buf[p]);
    p += 1;
    // 10xxxxxx continuation or 1111111x lead: not admitted.
    if (code & 0xc0) == 0x80 || code >= 0xFE {
        *pos = p;
        return eilseq;
    }
    let mut top = ((code & 128) >> 1) as u32;
    let mut tail_len = 0usize;
    while code & u64::from(top) != 0 {
        tail_len += 1;
        if p >= end {
            *pos += 1;
            return eilseq; // incomplete sequence
        }
        let tmp = i32::from(buf[p]) - 128;
        p += 1;
        if tmp >> 6 != 0 {
            *pos += 1;
            return eilseq;
        }
        code = (code << 6) + tmp as u64;
        top <<= 5;
    }
    code &= (u64::from(top) << 1).wrapping_sub(1);
    // overlong encodings
    const OVERLONG_MINS: [u64; 6] = [
        0x0000_0000,
        0x0000_0080,
        0x0000_0800,
        0x0001_0000,
        0x0020_0000,
        0x0400_0000,
    ];
    if code < OVERLONG_MINS[tail_len] {
        *pos = p;
        return eilseq;
    }
    if code >= 1u64 << 31 {
        *pos = p;
        return eilseq;
    }
    *codep = code as i32;
    let mut ret = 0;
    if code > 0x10FFFF && flags & AV_UTF8_FLAG_ACCEPT_INVALID_BIG_CODES == 0 {
        ret = eilseq;
    }
    if code < 0x20
        && code != 0x9
        && code != 0xA
        && code != 0xD
        && flags & AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES != 0
    {
        ret = eilseq;
    }
    if (0xD800..=0xDFFF).contains(&code) && flags & AV_UTF8_FLAG_ACCEPT_SURROGATES == 0 {
        ret = eilseq;
    }
    if (code == 0xFFFE || code == 0xFFFF) && flags & AV_UTF8_FLAG_ACCEPT_NON_CHARACTERS == 0 {
        ret = eilseq;
    }
    *pos = p;
    ret
}

/// `int av_match_list(const char *name, const char *list, char separator)`.
#[must_use]
pub fn av_match_list(name: &str, list: &str, separator: u8) -> bool {
    let nb = name.as_bytes();
    let lb = list.as_bytes();
    let mut pi = 0usize;
    while pi < nb.len() && nb[pi] != 0 {
        let mut qi = 0usize;
        while qi < lb.len() && lb[qi] != 0 {
            let mut k = 0usize;
            loop {
                let pk = i32::from(*nb.get(pi + k).unwrap_or(&0));
                let qk = i32::from(*lb.get(qi + k).unwrap_or(&0));
                if !(pk == qk || (pk * qk == 0 && pk + qk == i32::from(separator))) {
                    break;
                }
                if k > 0 && (pk == 0 || pk == i32::from(separator)) {
                    return true;
                }
                k += 1;
            }
            match lb[qi..].iter().position(|&b| b == separator) {
                Some(i) => qi += i + 1,
                None => qi = lb.len(),
            }
        }
        match nb[pi..].iter().position(|&b| b == separator) {
            Some(i) => pi += i + 1,
            None => pi = nb.len(),
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_and_search() {
        assert_eq!(av_strstart("hello world", "hello"), Some(5));
        assert_eq!(av_strstart("hello", "hellO"), None);
        assert_eq!(av_stristart("HeLLo", "hello"), Some(5));
        assert_eq!(av_stristr("xxAbCyy", "abc"), Some(2));
        assert_eq!(av_stristr("abc", ""), Some(0));
        assert_eq!(av_stristr("abc", "z"), None);
        assert_eq!(av_strnstr("abcabc", "abc", 6), Some(0));
        assert_eq!(av_strnstr("xxabc", "abc", 5), Some(2));
        assert_eq!(av_strnstr("xxabc", "abc", 4), None);
        assert_eq!(av_strnstr("abc", "", 0), Some(0));
    }

    #[test]
    fn strlcpy_strlcat() {
        let mut buf = [0xAAu8; 6];
        assert_eq!(av_strlcpy(&mut buf, b"hello"), 5);
        assert_eq!(&buf[..6], b"hello\0");
        let mut small = [0xAAu8; 3];
        assert_eq!(av_strlcpy(&mut small, b"hello"), 5);
        assert_eq!(&small, b"he\0");
        let mut zero: [u8; 0] = [];
        assert_eq!(av_strlcpy(&mut zero, b"hello"), 5);
        let mut cat = [0u8; 8];
        av_strlcpy(&mut cat, b"ab");
        assert_eq!(av_strlcat(&mut cat, b"cd"), 4);
        assert_eq!(&cat[..5], b"abcd\0");
        assert_eq!(av_strlcat(&mut cat, b"efgh"), 8);
    }

    #[test]
    fn strlcatf_and_asprintf() {
        let mut buf = [0u8; 16];
        av_strlcpy(&mut buf, b"x=");
        let n = av_strlcatf(&mut buf, format_args!("{}-{}", 12, 34));
        assert_eq!(n, 7);
        assert_eq!(&buf[..8], b"x=12-34\0");
        assert_eq!(av_asprintf(format_args!("a{}b", 5)), Some("a5b".to_string()));
    }

    #[test]
    fn tokenize() {
        let data = b"  a,b,,c ";
        let mut save = None;
        let mut toks = Vec::new();
        let mut s = Some(&data[..]);
        loop {
            let t = av_strtok(s, b",", &mut save);
            s = None;
            match t {
                Some(t) => toks.push(String::from_utf8_lossy(t).into_owned()),
                None => break,
            }
        }
        assert_eq!(toks, ["  a", "b", "c "]);
    }

    #[test]
    fn strireplace_and_paths() {
        assert_eq!(av_strireplace("AbCabc", "abc", "x"), Some("xx".to_string()));
        assert_eq!(av_strireplace("abc", "", "-"), Some("abc".to_string()));
        assert_eq!(av_basename(Some("/a/b/c.txt")), "c.txt");
        assert_eq!(av_basename(Some("")), ".");
        assert_eq!(av_basename(None), ".");
        let mut p = "/a/b/c.txt".to_string();
        assert_eq!(av_dirname(Some(&mut p)), "/a/b");
        assert_eq!(p, "/a/b");
        let mut none = "plain".to_string();
        assert_eq!(av_dirname(Some(&mut none)), ".");
        assert_eq!(none, "plain");
        assert_eq!(av_dirname(None), ".");
        assert_eq!(
            av_append_path_component(Some("/a/b"), Some("c")),
            Some("/a/b/c".to_string())
        );
        assert_eq!(
            av_append_path_component(Some("/a/b/"), Some("/c")),
            Some("/a/b/c".to_string())
        );
        assert_eq!(
            av_append_path_component(None, Some("c")),
            Some("c".to_string())
        );
        assert_eq!(av_append_path_component(Some("a"), None), Some("a".to_string()));
    }

    #[test]
    fn escape_modes() {
        assert_eq!(av_escape("a b", None, AVEscapeMode::Backslash, 0), "a b");
        assert_eq!(av_escape(" ab", None, AVEscapeMode::Backslash, 0), "\\ ab");
        assert_eq!(
            av_escape("a b", None, AVEscapeMode::Backslash, AV_ESCAPE_FLAG_WHITESPACE),
            "a\\ b"
        );
        assert_eq!(av_escape("ab", None, AVEscapeMode::Backslash, 0), "ab");
        assert_eq!(
            av_escape("a'b", None, AVEscapeMode::Quote, 0),
            "'a'\\''b'"
        );
        assert_eq!(av_escape("a<b&c", None, AVEscapeMode::Xml, 0), "a&lt;b&amp;c");
        assert_eq!(
            av_escape("'\"", None, AVEscapeMode::Xml, AV_ESCAPE_FLAG_XML_SINGLE_QUOTES | AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES),
            "&apos;&quot;"
        );
    }

    #[test]
    fn utf8_decode_sequences() {
        let mut code = 0i32;
        let mut pos = 0usize;
        let buf = "aé€".as_bytes();
        assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
        assert_eq!((code, pos), (b'a' as i32, 1));
        assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
        assert_eq!((code, pos), (0xE9, 3));
        assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
        assert_eq!((code, pos), (0x20AC, 6));
        assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
        assert_eq!(pos, 6);

        // invalid: lone continuation byte
        let mut pos = 0;
        assert!(av_utf8_decode(&mut code, &[0x80], &mut pos, 0) < 0);
        // overlong encoding of '/' (0xC0 0xAF)
        let mut pos = 0;
        assert!(av_utf8_decode(&mut code, &[0xC0, 0xAF], &mut pos, 0) < 0);
        // surrogate, rejected unless ACCEPT_SURROGATES
        let mut pos = 0;
        assert!(av_utf8_decode(&mut code, &[0xED, 0xA0, 0x80], &mut pos, 0) < 0);
        let mut pos = 0;
        assert_eq!(
            av_utf8_decode(&mut code, &[0xED, 0xA0, 0x80], &mut pos, AV_UTF8_FLAG_ACCEPT_SURROGATES),
            0
        );
        assert_eq!(code, 0xD800);
    }

    #[test]
    fn match_list_matches_c() {
        assert!(av_match_list("foo", "foo,bar", b','));
        assert!(av_match_list("bar", "foo,bar", b','));
        assert!(!av_match_list("ba", "foo,bar", b','));
        assert!(!av_match_list("baz", "foo,bar", b','));
        assert!(av_match_list("a,b", "a,b", b','));
        assert!(av_match_list("x,y", "q,x,y,z", b','));
    }
}
