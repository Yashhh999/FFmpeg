//! `ID3v2` tag writer - literal port of `libavformat/id3v2enc.c`
//! (upstream release/9.1).
//!
//! Frames are assembled in memory, mirroring the dynamic-buffer path the mp3
//! muxer uses for non-seekable output (`mp3->id3_pb`); the resulting byte
//! stream is identical to the seekable path, which patches the tag size by
//! seeking back to the reserved header field. The `AVIOContext` arguments of
//! the C functions are `Vec<u8>` here and `AVDictionary` is
//! [`Metadata`](crate::id3v2::Metadata).

// Bit-exact C port: the integer casts mirror the C conversions.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_util::{av_clip, av_rescale_q, AVRational};

use crate::id3v2::{
    dict_get, dict_set, is_iso639_2_lang, metadata_conv, Id3v2Encoding, Metadata,
    ID3V2_34_METADATA_CONV, ID3V2_3_TAGS, ID3V2_4_METADATA_CONV, ID3V2_4_TAGS, ID3V2_HEADER_SIZE,
    ID3V2_MIME_TAGS, ID3V2_PICTURE_TYPES, ID3V2_PRIV_METADATA_PREFIX, ID3V2_TAGS,
};

/// `ID3v2EncContext`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Id3v2EncContext {
    /// `ID3v2` minor version, either 3 or 4.
    pub version: i32,
    /// Offset of the tag total size field.
    pub size_pos: i64,
    /// Size of the tag written so far.
    pub len: i32,
}

/// A chapter as the muxer sees it (`AVChapter`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Id3v2ChapterInput {
    pub start: i64,
    pub end: i64,
    pub time_base: AVRational,
    pub metadata: Metadata,
}

// ---------------------------------------------------------------------------
// AVIO write helpers (avio.h / aviobuf.c)
// ---------------------------------------------------------------------------

fn w8(pb: &mut Vec<u8>, v: u32) {
    pb.push(v as u8);
}

fn wl16(pb: &mut Vec<u8>, v: u32) {
    w8(pb, v);
    w8(pb, v >> 8);
}

fn wb16(pb: &mut Vec<u8>, v: u32) {
    w8(pb, v >> 8);
    w8(pb, v);
}

fn wb32(pb: &mut Vec<u8>, v: u32) {
    w8(pb, v >> 24);
    w8(pb, v >> 16);
    w8(pb, v >> 8);
    w8(pb, v);
}

/// `avio_put_str`: returns the number of bytes written including the NUL.
fn put_str(pb: &mut Vec<u8>, s: &str) -> i32 {
    let len = s.len() + 1;
    pb.extend_from_slice(s.as_bytes());
    pb.push(0);
    len as i32
}

/// `avio_put_str16le` (valid UTF-8 subset of `GET_UTF8` + `PUT_UTF16`).
fn put_str16le(pb: &mut Vec<u8>, s: &str) -> i32 {
    let mut ret = 0i32;
    for ch in s.chars() {
        let cp = ch as u32;
        if cp < 0x10000 {
            wl16(pb, cp);
            ret += 2;
        } else {
            let v = cp - 0x10000;
            wl16(pb, 0xD800 | (v >> 10));
            ret += 2;
            wl16(pb, 0xDC00 | (v & 0x3FF));
            ret += 2;
        }
    }
    wl16(pb, 0);
    ret + 2
}

fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) << 24 | (b as u32) << 16 | (c as u32) << 8 | d as u32
}

fn tag32(s: &str) -> u32 {
    let b = s.as_bytes();
    mkbetag(b[0], b[1], b[2], b[3])
}

// ---------------------------------------------------------------------------
// Metadata standardization (mux_utils.c / utils.c)
// ---------------------------------------------------------------------------

fn parse_num(b: &[u8], i: &mut usize, max_digits: usize, max_val: i64) -> Option<i64> {
    let start = *i;
    let mut v: i64 = 0;
    while *i < b.len() && b[*i].is_ascii_digit() && *i - start < max_digits {
        v = v * 10 + i64::from(b[*i] - b'0');
        *i += 1;
        if v > max_val {
            return None;
        }
    }
    if *i == start {
        None
    } else {
        Some(v)
    }
}

/// Literal part of `av_small_strptime`: whitespace in the format matches any
/// amount (including none) of input whitespace, other characters must match.
fn expect(b: &[u8], i: &mut usize, lit: &[u8]) -> bool {
    for &c in lit {
        if matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
                *i += 1;
            }
        } else if *i < b.len() && b[*i] == c {
            *i += 1;
        } else {
            return false;
        }
    }
    true
}

/// `av_timegm`.
fn av_timegm(y: i32, mon0: i32, mday: i32, hour: i32, min: i32, sec: i32) -> i64 {
    let mut y = i64::from(y);
    let mut m = i64::from(mon0) + 1;
    let d = i64::from(mday);
    if m < 3 {
        m += 12;
        y -= 1;
    }
    let mut t = 86400
        * (d + (153 * m - 457) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 719_469);
    t += 3600 * i64::from(hour) + 60 * i64::from(min) + i64::from(sec);
    t
}

/// Subset of `av_parse_time(timestr, duration = 0)` covering absolute
/// timestamps: `YYYY-MM-DD` / `YYYYMMDD`, optional `T` or spaces, `HH:MM:SS`
/// / `HHMMSS`, optional `.fraction`, optional `Z` or `+-HH[:MM]` offset.
/// The "today"-relative, `now` and local-time forms are not ported
/// (documented limit); a timestamp without a zone is treated as UTC.
#[allow(clippy::too_many_lines)] // mirrors the upstream strptime sequence
#[allow(clippy::many_single_char_names)] // strptime-style locals
fn parse_time(timestr: &str) -> Option<i64> {
    let b = timestr.as_bytes();
    let mut i = 0usize;

    // date: "%Y - %m - %d" then "%Y%m%d"
    let save = i;
    let mut date = None;
    if let Some(y) = parse_num(b, &mut i, 4, 9999) {
        if expect(b, &mut i, b" - ") {
            if let Some(m) = parse_num(b, &mut i, 2, 12) {
                if expect(b, &mut i, b" - ") {
                    if let Some(d) = parse_num(b, &mut i, 2, 31) {
                        date = Some((y, m, d));
                    }
                }
            }
        }
    }
    let (year, mon, day) = if let Some(v) = date {
        v
    } else {
        i = save;
        let y = parse_num(b, &mut i, 4, 9999)?;
        let m = parse_num(b, &mut i, 2, 12)?;
        let d = parse_num(b, &mut i, 2, 31)?;
        (y, m, d)
    };

    if i < b.len() && (b[i] == b'T' || b[i] == b't') {
        i += 1;
    } else {
        while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            i += 1;
        }
    }

    // "%H:%M:%S" then "%H%M%S"
    let save = i;
    let mut hms = None;
    if let Some(h) = parse_num(b, &mut i, 2, 23) {
        if expect(b, &mut i, b":") {
            if let Some(m) = parse_num(b, &mut i, 2, 59) {
                if expect(b, &mut i, b":") {
                    if let Some(s) = parse_num(b, &mut i, 2, 59) {
                        hms = Some((h, m, s));
                    }
                }
            }
        }
    }
    if hms.is_none() {
        i = save;
        if let (Some(h), Some(m), Some(s)) = (
            parse_num(b, &mut i, 2, 23),
            parse_num(b, &mut i, 2, 59),
            parse_num(b, &mut i, 2, 59),
        ) {
            hms = Some((h, m, s));
        }
    }
    let (hour, min, sec) = hms?;

    // parse the .m... part
    let mut microseconds = 0i64;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let mut n = 100_000i64;
        while n >= 1 {
            if i >= b.len() || !b[i].is_ascii_digit() {
                break;
            }
            microseconds += n * i64::from(b[i] - b'0');
            n /= 10;
            i += 1;
        }
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }

    let is_utc = i < b.len() && (b[i] == b'Z' || b[i] == b'z');
    if is_utc {
        i += 1;
    }
    let mut tzoffset = 0i64;
    if !is_utc && i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        let sign = if b[i] == b'+' { -1 } else { 1 };
        i += 1;
        // tz "%H:%M", "%H%M", "%H"
        let save = i;
        let mut tz = None;
        if let Some(h) = parse_num(b, &mut i, 2, 23) {
            if expect(b, &mut i, b":") {
                if let Some(m) = parse_num(b, &mut i, 2, 59) {
                    tz = Some((h, m));
                }
            }
        }
        if tz.is_none() {
            i = save;
            if let Some(h) = parse_num(b, &mut i, 2, 23) {
                tz = Some((h, parse_num(b, &mut i, 2, 59).unwrap_or(0)));
            }
        }
        let (h, m) = tz?;
        tzoffset = sign * (h * 60 + m) * 60;
    }

    // Check that we are at the end of the string
    if i != b.len() {
        return None;
    }

    let t = av_timegm(year as i32, mon as i32 - 1, day as i32, hour as i32, min as i32, sec as i32)
        + tzoffset;
    Some(t * 1_000_000 + microseconds)
}

/// `gmtime_r` inverse (Howard Hinnant's `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `ff_dict_set_timestamp`: `%Y-%m-%dT%H:%M:%S.%06dZ` in UTC.
fn dict_set_timestamp(metadata: &mut Metadata, key: &str, timestamp: i64) {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let days = seconds.div_euclid(86400);
    let sod = seconds.rem_euclid(86400);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, se) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let micro = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let buf = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}.{micro:06}Z");
    dict_set(metadata, key, Some(&buf), 0);
}

/// `ff_standardize_creation_time`.
fn standardize_creation_time(metadata: &mut Metadata) {
    let Some(i) = dict_get(metadata, "creation_time", None, 0) else {
        return;
    };
    let value = metadata[i].1.clone();
    if let Some(timestamp) = parse_time(&value) {
        dict_set_timestamp(metadata, "creation_time", timestamp);
    }
}

// ---------------------------------------------------------------------------
// Frame writers
// ---------------------------------------------------------------------------

fn id3v2_put_size(pb: &mut Vec<u8>, size: i32) {
    w8(pb, (size >> 21 & 0x7f) as u32);
    w8(pb, (size >> 14 & 0x7f) as u32);
    w8(pb, (size >> 7 & 0x7f) as u32);
    w8(pb, (size & 0x7f) as u32);
}

fn string_is_ascii(s: &str) -> bool {
    s.bytes().all(|b| b < 128)
}

fn id3v2_encode_string(pb: &mut Vec<u8>, s: &str, enc: Id3v2Encoding) {
    if enc == Id3v2Encoding::Utf16Bom {
        wl16(pb, 0xFEFF); /* BOM */
        put_str16le(pb, s);
    } else {
        put_str(pb, s);
    }
}

/// `id3v2_put_frame_header`: v2.3 frame sizes are plain, v2.4 syncsafe.
fn id3v2_put_frame_header(id3: &Id3v2EncContext, pb: &mut Vec<u8>, tag: u32, len: i32, flags: i32) {
    wb32(pb, tag);
    if id3.version == 3 {
        wb32(pb, len as u32);
    } else {
        id3v2_put_size(pb, len);
    }
    wb16(pb, flags as u32);
}

#[allow(clippy::unnecessary_wraps)] // C returns int (always 1 on success)
fn id3v2_put_frame(
    id3: &mut Id3v2EncContext,
    out: &mut Vec<u8>,
    frame: Vec<u8>,
    tag: u32,
    flags: u8,
) -> i32 {
    let len = frame.len() as i32;
    id3v2_put_frame_header(id3, out, tag, len, i32::from(flags));
    out.extend_from_slice(&frame);
    id3.len = id3.len.wrapping_add(len + ID3V2_HEADER_SIZE);
    1
}

#[allow(clippy::too_many_arguments)] // mirrors the upstream signature
fn id3v2_put_lang_descr_tag(
    id3: &mut Id3v2EncContext,
    out: &mut Vec<u8>,
    tag: u32,
    flags: u8,
    lang: &str,
    descr: Option<&str>,
    comment: &str,
    enc: Id3v2Encoding,
) -> i32 {
    let mut dyn_buf = Vec::new();
    // check if the strings are ASCII-only and use UTF16 only if they're not
    let mut enc = enc;
    if enc == Id3v2Encoding::Utf16Bom
        && string_is_ascii(comment)
        && descr.is_none_or(string_is_ascii)
    {
        enc = Id3v2Encoding::Iso8859;
    }
    w8(&mut dyn_buf, enc as u32);
    dyn_buf.extend_from_slice(lang.as_bytes());
    id3v2_encode_string(&mut dyn_buf, descr.unwrap_or(""), enc);
    id3v2_encode_string(&mut dyn_buf, comment, enc);
    id3v2_put_frame(id3, out, dyn_buf, tag, flags)
}

fn id3v2_put_text_tag(
    id3: &mut Id3v2EncContext,
    out: &mut Vec<u8>,
    tag: u32,
    flags: u8,
    strings: &[&str],
    enc: Id3v2Encoding,
) -> i32 {
    let mut dyn_buf = Vec::new();
    // check if the strings are ASCII-only and use UTF16 only if they're not
    let mut enc = enc;
    if enc == Id3v2Encoding::Utf16Bom {
        enc = Id3v2Encoding::Iso8859;
        for s in strings {
            if !string_is_ascii(s) {
                enc = Id3v2Encoding::Utf16Bom;
                break;
            }
        }
    }
    w8(&mut dyn_buf, enc as u32);
    for s in strings {
        id3v2_encode_string(&mut dyn_buf, s, enc);
    }
    id3v2_put_frame(id3, out, dyn_buf, tag, flags)
}

fn is_xdigit(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

/// `id3v2_put_priv`: returns 0 when the key is not a PRIV key, 1 when a frame
/// was written, or `AVERROR(EINVAL)` for a malformed `\x` escape.
fn id3v2_put_priv(
    id3: &mut Id3v2EncContext,
    out: &mut Vec<u8>,
    flags: u8,
    key: &str,
    data: &str,
) -> Result<i32, i32> {
    let Some(owner) = key.strip_prefix(ID3V2_PRIV_METADATA_PREFIX) else {
        return Ok(0);
    };
    let mut dyn_buf = Vec::new();
    // owner + null byte
    dyn_buf.extend_from_slice(owner.as_bytes());
    dyn_buf.push(0);

    let d = data.as_bytes();
    let mut i = 0usize;
    while i < d.len() {
        if d[i..].starts_with(b"\\x") {
            i += 2;
            if i + 1 < d.len() && is_xdigit(d[i]) && is_xdigit(d[i + 1]) {
                let hi = (d[i] as char).to_digit(16).unwrap() as u8;
                let lo = (d[i + 1] as char).to_digit(16).unwrap() as u8;
                dyn_buf.push(hi << 4 | lo);
                i += 2;
            } else {
                // AVERROR(EINVAL)
                return Err(-22);
            }
        } else {
            dyn_buf.push(d[i]);
            i += 1;
        }
    }

    Ok(id3v2_put_frame(
        id3,
        out,
        dyn_buf,
        mkbetag(b'P', b'R', b'I', b'V'),
        flags,
    ))
}

fn is_valid_lang(s: &str) -> bool {
    s.len() == 3 && is_iso639_2_lang(s)
}

fn id3v2_check_write_lang_descr_tag(
    id3: &mut Id3v2EncContext,
    out: &mut Vec<u8>,
    tkey: &str,
    tvalue: &str,
    enc: Id3v2Encoding,
) -> bool {
    let mut ff_tag = 0u32;
    let mut lang = String::from("und");

    // Raw 4CC key (e.g. "COMM"): only exact match, no suffix modifiers.
    if tkey.len() == 4 {
        ff_tag = tag32(tkey);
    }

    for (key, tag) in [
        ("comment", mkbetag(b'C', b'O', b'M', b'M')),
        ("lyrics", mkbetag(b'U', b'S', b'L', b'T')),
    ] {
        let key_len = key.len();

        if ff_tag == tag {
            id3v2_put_lang_descr_tag(id3, out, tag, 0, &lang, None, tvalue, enc);
            return true;
        }

        // Generic key (e.g. "comment"): require exact match or '-' separator.
        if !tkey.starts_with(key)
            || (tkey.len() > key_len && tkey.as_bytes()[key_len] != b'-')
        {
            continue;
        }

        if tkey.len() == key_len {
            id3v2_put_lang_descr_tag(id3, out, tag, 0, &lang, None, tvalue, enc);
            return true;
        }

        // Has suffix(es) after '-'.
        let after_dash = &tkey[key_len + 1..];
        let last_dash = after_dash.rfind('-');

        if let Some(last) = last_dash {
            let middle = after_dash;
            let suffix = &after_dash[last + 1..];
            if is_valid_lang(suffix) || suffix.is_empty() {
                // Valid lang suffix or trailing dash (explicit empty lang):
                // descriptor = everything before the last '-'.
                let descr = &middle[..last];
                if !suffix.is_empty() {
                    lang = suffix.to_string();
                }
                id3v2_put_lang_descr_tag(id3, out, tag, 0, &lang, Some(descr), tvalue, enc);
                return true;
            }
            id3v2_put_lang_descr_tag(id3, out, tag, 0, &lang, Some(after_dash), tvalue, enc);
            return true;
        }

        // <tag>-<suffix>: valid lang -> lang only; otherwise descriptor only.
        let suffix = after_dash;
        if is_valid_lang(suffix) {
            id3v2_put_lang_descr_tag(id3, out, tag, 0, suffix, None, tvalue, enc);
        } else {
            id3v2_put_lang_descr_tag(id3, out, tag, 0, &lang, Some(suffix), tvalue, enc);
        }
        return true;
    }

    false
}

fn id3v2_check_write_tag(
    id3: &mut Id3v2EncContext,
    out: &mut Vec<u8>,
    tkey: &str,
    tvalue: &str,
    table: &[&str],
    enc: Id3v2Encoding,
) -> bool {
    if !tkey.starts_with('T') || tkey.len() != 4 {
        return false;
    }
    let tag = tag32(tkey);
    for name in table {
        if tag == tag32(name) {
            id3v2_put_text_tag(id3, out, tag, 0, &[tvalue], enc);
            return true;
        }
    }
    false
}

/// `id3v2_3_metadata_split_date`: "YYYY-MM-DD" becomes TYER + TDAT.
fn id3v2_3_metadata_split_date(pm: &mut Metadata) {
    let mut dst: Metadata = Vec::new();
    let src = std::mem::take(pm);
    for (key, value) in &src {
        if key.eq_ignore_ascii_case("date") {
            let v = value.as_bytes();
            let byte = |idx: usize| v.get(idx).copied().unwrap_or(0);
            let mut i = 0usize;
            while i < v.len() && v[i].is_ascii_digit() {
                i += 1;
            }
            if byte(i) == 0 || byte(i) == b'-' {
                let year = &value[..4.min(value.len())];
                dict_set(&mut dst, "TYER", Some(year), 0);
                if byte(i) == b'-'
                    && (b'0'..=b'1').contains(&byte(i + 1))
                    && byte(i + 2).is_ascii_digit()
                    && byte(i + 3) == b'-'
                    && (b'0'..=b'3').contains(&byte(i + 4))
                    && byte(i + 5).is_ascii_digit()
                    && (byte(i + 6) == 0 || byte(i + 6) == b' ')
                {
                    let mut day_month = String::new();
                    for idx in [i + 4, i + 5, i + 1, i + 2] {
                        if let Some(&c) = v.get(idx) {
                            day_month.push(c as char);
                        }
                    }
                    dict_set(&mut dst, "TDAT", Some(&day_month), 0);
                }
            } else {
                dict_set(&mut dst, key, Some(value), 0);
            }
        } else {
            dict_set(&mut dst, key, Some(value), 0);
        }
    }
    *pm = dst;
}

fn write_metadata(
    out: &mut Vec<u8>,
    metadata: &mut Metadata,
    id3: &mut Id3v2EncContext,
    enc: Id3v2Encoding,
) -> Result<(), i32> {
    metadata_conv(metadata, Some(ID3V2_34_METADATA_CONV), None);
    if id3.version == 3 {
        id3v2_3_metadata_split_date(metadata);
    } else if id3.version == 4 {
        metadata_conv(metadata, Some(ID3V2_4_METADATA_CONV), None);
    }

    let entries = metadata.clone();
    for (key, value) in &entries {
        if id3v2_check_write_lang_descr_tag(id3, out, key, value, enc) {
            continue;
        }
        if id3v2_check_write_tag(id3, out, key, value, ID3V2_TAGS, enc) {
            continue;
        }
        if id3v2_check_write_tag(
            id3,
            out,
            key,
            value,
            if id3.version == 3 {
                ID3V2_3_TAGS
            } else {
                ID3V2_4_TAGS
            },
            enc,
        ) {
            continue;
        }
        if id3v2_put_priv(id3, out, 0, key, value)? > 0 {
            continue;
        }
        // unknown tag, write as TXXX frame
        id3v2_put_text_tag(
            id3,
            out,
            mkbetag(b'T', b'X', b'X', b'X'),
            0,
            &[key, value],
            enc,
        );
    }
    Ok(())
}

#[allow(clippy::unnecessary_wraps)] // C returns int for the shared error path
fn write_ctoc(
    chapters: &[Id3v2ChapterInput],
    out: &mut Vec<u8>,
    id3: &mut Id3v2EncContext,
) -> Result<(), i32> {
    if chapters.is_empty() {
        return Ok(());
    }
    let mut dyn_buf = Vec::new();
    put_str(&mut dyn_buf, "toc");
    w8(&mut dyn_buf, 0x03);
    w8(&mut dyn_buf, chapters.len() as u32);
    for i in 0..chapters.len() {
        put_str(&mut dyn_buf, &format!("ch{i}"));
    }
    id3v2_put_frame(id3, out, dyn_buf, mkbetag(b'C', b'T', b'O', b'C'), 0);
    Ok(())
}

fn write_chapter(
    chapters: &mut [Id3v2ChapterInput],
    out: &mut Vec<u8>,
    id3: &mut Id3v2EncContext,
    id: usize,
    enc: Id3v2Encoding,
) -> Result<(), i32> {
    let time_base = AVRational { num: 1, den: 1000 };
    let (start, end) = {
        let ch = &chapters[id];
        (
            av_rescale_q(ch.start, ch.time_base, time_base),
            av_rescale_q(ch.end, ch.time_base, time_base),
        )
    };

    let mut dyn_buf = Vec::new();
    let name = format!("ch{id}");
    id3.len = id3.len.wrapping_add(put_str(&mut dyn_buf, &name));
    wb32(&mut dyn_buf, start as u32);
    wb32(&mut dyn_buf, end as u32);
    wb32(&mut dyn_buf, 0xFFFF_FFFF);
    wb32(&mut dyn_buf, 0xFFFF_FFFF);

    write_metadata(&mut dyn_buf, &mut chapters[id].metadata, id3, enc)?;

    let len = dyn_buf.len() as i32;
    id3.len = id3.len.wrapping_add(16 + ID3V2_HEADER_SIZE);
    // Nested frames already updated id3->len, so this header is written
    // directly instead of through id3v2_put_frame().
    id3v2_put_frame_header(id3, out, mkbetag(b'C', b'H', b'A', b'P'), len, 0);
    out.extend_from_slice(&dyn_buf);
    Ok(())
}

/// `ID3v2` tag writer (`ID3v2EncContext` + the `AVIOContext` it writes to).
#[derive(Debug, Clone)]
pub struct Id3v2Writer {
    pub id3: Id3v2EncContext,
    buf: Vec<u8>,
}

impl Id3v2Writer {
    /// `ff_id3v2_start`.
    #[must_use]
    pub fn start(id3v2_version: i32, magic: &[u8]) -> Self {
        let mut buf = Vec::new();
        wb32(
            &mut buf,
            mkbetag(magic[0], magic[1], magic[2], id3v2_version as u8),
        );
        w8(&mut buf, 0);
        w8(&mut buf, 0); /* flags */
        let size_pos = buf.len() as i64;
        // reserve space for size
        wb32(&mut buf, 0);
        Self {
            id3: Id3v2EncContext {
                version: id3v2_version,
                size_pos,
                len: 0,
            },
            buf,
        }
    }

    /// `ff_id3v2_write_metadata` (global metadata + `CTOC`/`CHAP` chapters).
    ///
    /// # Errors
    /// Returns a negative `AVERROR` when a `PRIV` metadata value contains a
    /// malformed `\x` escape (`AVERROR(EINVAL)`).
    pub fn write_metadata(
        &mut self,
        metadata: &mut Metadata,
        chapters: &mut [Id3v2ChapterInput],
    ) -> Result<(), i32> {
        let enc = if self.id3.version == 3 {
            Id3v2Encoding::Utf16Bom
        } else {
            Id3v2Encoding::Utf8
        };
        standardize_creation_time(metadata);
        write_metadata(&mut self.buf, metadata, &mut self.id3, enc)?;
        write_ctoc(chapters, &mut self.buf, &mut self.id3)?;
        for i in 0..chapters.len() {
            write_chapter(chapters, &mut self.buf, &mut self.id3, i, enc)?;
        }
        Ok(())
    }

    /// `ff_id3v2_write_apic`: write one attached picture. `codec_id` and
    /// `stream_metadata` stand in for `AVStream`.
    ///
    /// # Errors
    /// Returns `AVERROR(EINVAL)` when no MIME type is known for `codec_id`.
    pub fn write_apic(
        &mut self,
        codec_id: i32,
        stream_metadata: &Metadata,
        data: &[u8],
    ) -> Result<(), i32> {
        let Some(mimetype) = ID3V2_MIME_TAGS
            .iter()
            .find(|(_, id)| *id == codec_id)
            .map(|(m, _)| *m)
        else {
            // AVERROR(EINVAL): no mimetype is known for this stream.
            return Err(-22);
        };
        let mut enc = if self.id3.version == 3 {
            Id3v2Encoding::Utf16Bom
        } else {
            Id3v2Encoding::Utf8
        };

        // get the picture type
        let mut pic_type = 0usize;
        if let Some(e) = dict_get(stream_metadata, "comment", None, 0) {
            if let Some(i) = ID3V2_PICTURE_TYPES
                .iter()
                .position(|t| t.eq_ignore_ascii_case(&stream_metadata[e].1))
            {
                pic_type = i;
            }
        }

        // get the description
        let desc = dict_get(stream_metadata, "title", None, 0)
            .map_or("", |i| stream_metadata[i].1.as_str());

        // use UTF16 only for non-ASCII strings
        if enc == Id3v2Encoding::Utf16Bom && string_is_ascii(desc) {
            enc = Id3v2Encoding::Iso8859;
        }

        let mut dyn_buf = Vec::new();
        w8(&mut dyn_buf, enc as u32);
        put_str(&mut dyn_buf, mimetype);
        w8(&mut dyn_buf, pic_type as u32);
        id3v2_encode_string(&mut dyn_buf, desc, enc);
        dyn_buf.extend_from_slice(data);

        id3v2_put_frame(
            &mut self.id3,
            &mut self.buf,
            dyn_buf,
            mkbetag(b'A', b'P', b'I', b'C'),
            0,
        );
        Ok(())
    }

    /// `ff_id3v2_finish`: append (at least 10 bytes of) padding and patch the
    /// syncsafe tag size in the reserved header field.
    pub fn finish(&mut self, padding_bytes: i32) {
        let mut padding = padding_bytes;
        if padding < 0 {
            padding = 10;
        }
        // The ID3v2.3 specification states that 28 bits are used to represent
        // the size of the whole tag; clip to the upper limit minus the current
        // size. The minimum of 10 is an arbitrary amount of padding at the end
        // of the tag to fix cover art display with some software.
        padding = av_clip(padding, 10, 268_435_455i32.wrapping_sub(self.id3.len));
        if padding > 0 {
            self.buf.resize(self.buf.len() + padding as usize, 0);
        }
        self.id3.len = self.id3.len.wrapping_add(padding);

        let pos = self.id3.size_pos as usize;
        let size = self.id3.len;
        let encoded = [
            (size >> 21) as u8 & 0x7f,
            (size >> 14) as u8 & 0x7f,
            (size >> 7) as u8 & 0x7f,
            size as u8 & 0x7f,
        ];
        self.buf[pos..pos + 4].copy_from_slice(&encoded);
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

/// `ff_id3v2_write_simple`.
///
/// # Errors
/// Propagates the errors of [`Id3v2Writer::write_metadata`].
pub fn id3v2_write_simple(
    metadata: &mut Metadata,
    id3v2_version: i32,
    magic: &[u8],
    padding: i32,
) -> Result<Vec<u8>, i32> {
    let mut w = Id3v2Writer::start(id3v2_version, magic);
    w.write_metadata(metadata, &mut [])?;
    w.finish(padding);
    Ok(w.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id3v2::{AV_DICT_DONT_OVERWRITE, ID3V2_DEFAULT_MAGIC};

    #[test]
    fn syncsafe_size_field() {
        let mut v = Vec::new();
        id3v2_put_size(&mut v, 0);
        assert_eq!(v, [0, 0, 0, 0]);
        v.clear();
        id3v2_put_size(&mut v, 0x0fff_ffff);
        assert_eq!(v, [0x7f, 0x7f, 0x7f, 0x7f]);
        v.clear();
        id3v2_put_size(&mut v, 200);
        assert_eq!(v, [0x00, 0x00, 0x01, 0x48]);
    }

    #[test]
    fn finish_pads_at_least_ten_bytes_and_patches_size() {
        let mut w = Id3v2Writer::start(4, b"ID3");
        w.finish(-1);
        assert_eq!(w.as_bytes(), b"ID3\x04\x00\x00\x00\x00\x00\x0a\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        // explicit padding below 10 is clipped to 10
        let mut w = Id3v2Writer::start(4, b"ID3");
        w.finish(5);
        assert_eq!(w.as_bytes()[6..10], [0, 0, 0, 10]);
        // explicit padding above 10 is honoured
        let mut w = Id3v2Writer::start(4, b"ID3");
        w.finish(100);
        assert_eq!(w.as_bytes().len(), 110);
        assert_eq!(w.as_bytes()[6..10], [0, 0, 0, 100]);
    }

    #[test]
    fn split_date_v33() {
        let mut m: Metadata = vec![
            ("date".into(), "2004-05-06".into()),
            ("title".into(), "T".into()),
        ];
        id3v2_3_metadata_split_date(&mut m);
        assert_eq!(
            m,
            vec![
                ("TYER".to_string(), "2004".to_string()),
                ("TDAT".to_string(), "0605".to_string()),
                ("title".to_string(), "T".to_string()),
            ]
        );
        // year only
        let mut m: Metadata = vec![("DATE".into(), "2004".into())];
        id3v2_3_metadata_split_date(&mut m);
        assert_eq!(m, vec![("TYER".to_string(), "2004".to_string())]);
        // not a date -> kept
        let mut m: Metadata = vec![("date".into(), "x2004".into())];
        id3v2_3_metadata_split_date(&mut m);
        assert_eq!(m, vec![("date".to_string(), "x2004".to_string())]);
        // invalid month/day range -> only TYER
        let mut m: Metadata = vec![("date".into(), "2004-25-06".into())];
        id3v2_3_metadata_split_date(&mut m);
        assert_eq!(m, vec![("TYER".to_string(), "2004".to_string())]);
    }

    #[test]
    fn str16le_encodes_surrogates() {
        let mut v = Vec::new();
        let n = put_str16le(&mut v, "A\u{1F600}");
        assert_eq!(n, 8);
        assert_eq!(v, [0x41, 0x00, 0x3d, 0xd8, 0x00, 0xde, 0x00, 0x00]);
    }

    #[test]
    fn apic_requires_known_mime() {
        let mut w = Id3v2Writer::start(4, b"ID3");
        assert_eq!(w.write_apic(999_999, &Metadata::new(), b"x"), Err(-22));
        assert_eq!(
            w.write_apic(rustmpeg_codec_core::codec_id::AV_CODEC_ID_PNG, &Metadata::new(), b"x"),
            Ok(())
        );
        let bytes = w.into_bytes();
        assert_eq!(&bytes[10..14], b"APIC");
        // enc(UTF-8) mime "image/png\0" type 0 desc "" data
        assert_eq!(&bytes[20..31], b"\x03image/png\0");
    }

    #[test]
    fn frame_tag_checks() {
        let mut w = Id3v2Writer::start(4, b"ID3");
        let mut out = Vec::new();
        assert!(id3v2_check_write_tag(&mut w.id3, &mut out, "TIT2", "x", ID3V2_TAGS, Id3v2Encoding::Utf8));
        assert!(!id3v2_check_write_tag(&mut w.id3, &mut out, "tit2", "x", ID3V2_TAGS, Id3v2Encoding::Utf8));
        assert!(!id3v2_check_write_tag(&mut w.id3, &mut out, "TXYZ", "x", ID3V2_TAGS, Id3v2Encoding::Utf8));
        assert!(id3v2_check_write_tag(&mut w.id3, &mut out, "TYER", "x", ID3V2_3_TAGS, Id3v2Encoding::Utf8));
    }

    #[test]
    fn lang_descr_keys() {
        // (key, expected frame tag, expected lang, expected descriptor)
        let cases = [
            ("comment", b"COMM", "und", None),
            ("COMM", b"COMM", "und", None),
            ("comment-eng", b"COMM", "eng", None),
            ("comment-desc-ger", b"COMM", "ger", Some("desc")),
            ("comment-desc", b"COMM", "und", Some("desc")),
            ("comment-", b"COMM", "und", Some("")),
            ("lyrics", b"USLT", "und", None),
            ("lyrics-x", b"USLT", "und", Some("x")),
        ];
        for (key, want_tag, want_lang, want_descr) in cases {
            let mut w = Id3v2Writer::start(4, b"ID3");
            let mut out = Vec::new();
            let written = id3v2_check_write_lang_descr_tag(
                &mut w.id3,
                &mut out,
                key,
                "value",
                Id3v2Encoding::Utf8,
            );
            assert!(written, "{key}");
            assert_eq!(&out[..4], want_tag, "{key}");
            assert_eq!(&out[10], &3, "{key}");
            assert_eq!(&out[11..14], want_lang.as_bytes(), "{key}");
            let mut pos = 14;
            if let Some(d) = want_descr {
                assert_eq!(&out[pos..pos + d.len()], d.as_bytes(), "{key}");
                pos += d.len();
            }
            assert_eq!(out[pos], 0, "{key}");
            pos += 1;
            assert_eq!(&out[pos..pos + 5], b"value", "{key}");
            pos += 5;
            assert_eq!(out[pos], 0, "{key}");
        }
    }

    #[test]
    fn txxx_for_unknown_keys() {
        let mut m: Metadata = vec![("custom".into(), "value".into())];
        let tag = id3v2_write_simple(&mut m, 4, b"ID3", -1).unwrap();
        assert_eq!(&tag[10..14], b"TXXX");
        // enc + "custom\0" + "value\0"
        assert_eq!(&tag[20..34], b"\x03custom\0value\0");
    }

    #[test]
    fn raw_fourcc_and_priv_keys() {
        let mut m: Metadata = vec![
            ("TIT2".into(), "raw".into()),
            ("id3v2_priv.own".into(), "a\\x00b".into()),
        ];
        let tag = id3v2_write_simple(&mut m, 4, b"ID3", -1).unwrap();
        assert_eq!(&tag[10..14], b"TIT2");
        let pos = tag.windows(4).position(|w| w == b"PRIV").unwrap();
        assert_eq!(&tag[pos + 10..pos + 17], b"own\0a\0b");
    }

    #[test]
    fn dict_dont_overwrite_flag_is_used() {
        // The tag writer relies on AV_DICT_DONT_OVERWRITE for duplicate keys.
        let mut m: Metadata = vec![("dup".into(), "1".into())];
        dict_set(&mut m, "DUP", Some("2"), AV_DICT_DONT_OVERWRITE);
        assert_eq!(m, vec![("dup".to_string(), "1".to_string())]);
    }
    #[test]
    fn writer_chapter_large_nested_frame_roundtrips() {
        use crate::id3v2::{id3v2_parse_chapters, id3v2_read_dict};
        use rustmpeg_format_core::avio::MemoryIo;

        let mut md: Metadata = vec![("TPE1".into(), "A".into())];
        let mut chapters = vec![Id3v2ChapterInput {
            start: 1000,
            end: 2000,
            time_base: AVRational { num: 1, den: 1000 },
            metadata: vec![("title".into(), "X".repeat(200))],
        }];
        let mut w = Id3v2Writer::start(4, ID3V2_DEFAULT_MAGIC);
        w.write_metadata(&mut md, &mut chapters).unwrap();
        w.finish(-1);
        let bytes = w.into_bytes();
        // The CHAP frame is > 127 bytes, so both its size and the nested
        // TIT2 size must be syncsafe (re-parsed by the v2.4 reader).
        let res = {
            let mut io = MemoryIo::from_slice(&bytes);
            id3v2_read_dict(&mut io, ID3V2_DEFAULT_MAGIC)
        };
        assert_eq!(res.metadata, vec![("artist".to_string(), "A".to_string())]);
        let parsed = id3v2_parse_chapters(&res.extra_meta);
        assert_eq!(parsed.len(), 1);
        assert_eq!((parsed[0].start, parsed[0].end), (1000, 2000));
        assert_eq!(
            parsed[0].metadata,
            vec![("title".to_string(), "X".repeat(200))]
        );
        assert_eq!(parsed[0].time_base, AVRational { num: 1, den: 1000 });
    }

}
