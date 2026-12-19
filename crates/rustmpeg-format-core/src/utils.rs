//! `libavformat/utils.c` -- pure helpers (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`av_url_split`] (with the C fixed-size buffer truncation semantics)
//! - [`av_get_frame_filename2`], [`av_get_frame_filename`],
//!   [`ff_bprint_get_frame_filename`], [`av_filename_number_test`]
//! - [`ff_hex_to_data`]
//! - [`ff_get_formatted_ntp_time`], [`ff_parse_ntp_time`]
//! - [`ff_is_http_proto`]
//!
//! # Documented skips
//!
//! * `ff_parse_key_value` is callback-ABI based (`char **dest`/`int *dest_len`
//!   out-parameters); its storage-owning model does not map onto safe Rust
//!   without inventing a new callback contract.
//! * `ff_mkdir_p` (filesystem), `av_get_packet`/`av_append_packet`
//!   (AVIO+packet refcounting), `ff_alloc_extradata`, codec-tag table
//!   helpers, `ff_bprint_to_codecpar_extradata`, `ff_dict_set_timestamp`,
//!   `ff_parse_opts_from_query_string` and `ff_bprint_finalize_as_fam`
//!   depend on codec/AVDictionary/AVOption state outside this module's
//!   domain.
//! * `ff_ntp_time()` reads the wall clock; the pure encoding/decoding pair
//!   is ported instead.

use crate::url::UrlProtocolRegistry;
use rustmpeg_util::bprint::AVBPrint;

/// `AV_FRAME_FILENAME_FLAGS_MULTIPLE`.
pub const AV_FRAME_FILENAME_FLAGS_MULTIPLE: i32 = 1;
/// `AV_FRAME_FILENAME_FLAGS_IGNORE_TRUNCATION`.
pub const AV_FRAME_FILENAME_FLAGS_IGNORE_TRUNCATION: i32 = 2;

fn av_isdigit(c: u8) -> bool {
    c.is_ascii_digit()
}

fn av_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

fn av_toupper(c: u8) -> u8 {
    c.to_ascii_uppercase()
}

/// `av_strlcpy` into a fixed-size C buffer, modelled as a `String` of at
/// most `dst_size - 1` bytes (`dst_size == 0` writes nothing).
fn strlcpy_string(dst_size: usize, src: &str) -> String {
    if dst_size == 0 {
        return String::new();
    }
    let n = (dst_size - 1).min(src.len());
    src[..n].to_string()
}

/// C `atoi`: optional whitespace/sign, decimal digits, 0 when none.
fn c_atoi(s: &str) -> i32 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && av_isspace(b[i]) {
        i += 1;
    }
    let mut sign = 1i32;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        if b[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let mut v: i32 = 0;
    while i < b.len() && av_isdigit(b[i]) {
        v = v.wrapping_mul(10).wrapping_add(i32::from(b[i] - b'0'));
        i += 1;
    }
    sign.wrapping_mul(v)
}

/// `av_url_split()` result (the C function writes five out parameters).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrlSplit {
    pub proto: String,
    pub authorization: String,
    pub hostname: String,
    pub port: i32,
    pub path: String,
}

/// `av_url_split()`: split `url` into protocol, authorization, hostname,
/// port and path. Buffer sizes mirror the C `*_size` arguments (0 means the
/// destination is not written); `port` is -1 when absent.
#[must_use]
pub fn av_url_split(
    url: &str,
    proto_size: usize,
    authorization_size: usize,
    hostname_size: usize,
    path_size: usize,
) -> UrlSplit {
    let mut out = UrlSplit {
        proto: String::new(),
        authorization: String::new(),
        hostname: String::new(),
        port: -1,
        path: String::new(),
    };

    // parse protocol
    let Some(colon) = url.find(':') else {
        // no protocol means plain filename
        out.path = strlcpy_string(path_size, url);
        return out;
    };
    out.proto = strlcpy_string(proto_size.min(colon + 1), url);
    let mut rest = &url[colon + 1..];
    if rest.starts_with('/') {
        rest = &rest[1..];
    }
    if rest.starts_with('/') {
        rest = &rest[1..];
    }

    // separate path from hostname
    let ls = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    out.path = strlcpy_string(path_size, &rest[ls..]);

    // the rest is hostname, use that to parse auth/port
    let mut p_off = 0usize; // offset of p within `rest`
    if ls != p_off {
        let mut at2 = 0usize; // offset of at2 within `rest`
        loop {
            let Some(at_rel) = rest[p_off..].find('@') else {
                break;
            };
            let at = p_off + at_rel;
            if at >= ls {
                break;
            }
            out.authorization =
                strlcpy_string(authorization_size.min(at + 1 - at2), &rest[at2..at]);
            p_off = at + 1;
            at2 = p_off;
        }
        let p = &rest[p_off..];

        if p.starts_with('[') {
            if let Some(brk) = p.find(']') {
                if brk < ls - p_off {
                    out.hostname = strlcpy_string(hostname_size.min(brk), &p[1..]);
                    if p.as_bytes().get(brk + 1) == Some(&b':') {
                        out.port = c_atoi(&p[brk + 2..]);
                    }
                    return out;
                }
            }
        }
        if let Some(col) = p.find(':') {
            if col < ls - p_off {
                out.hostname = strlcpy_string(hostname_size.min(col + 1), p);
                out.port = c_atoi(&p[col + 1..]);
                return out;
            }
        }
        out.hostname = strlcpy_string(hostname_size.min(ls - p_off + 1), p);
    }
    out
}

/// `ff_bprint_get_frame_filename()`: expand `%d` (and `%%`) of `path` into
/// `buf`; `number` may be negative. Returns 0 or `AVERROR(EINVAL)`.
pub fn ff_bprint_get_frame_filename(
    buf: &mut AVBPrint,
    path: &str,
    number: i64,
    flags: i32,
) -> i32 {
    let bytes = path.as_bytes();
    let mut i = 0usize;
    let mut percentd_found = false;

    loop {
        let Some(&c) = bytes.get(i) else { break };
        i += 1;
        if c == b'%' {
            let mut nd: i64 = 0;
            while bytes.get(i).is_some_and(|&b| av_isdigit(b)) {
                if nd >= i64::from(i32::MAX) / 10 - 255 {
                    return rustmpeg_util::error::averror(22); // EINVAL
                }
                nd = nd * 10 + i64::from(bytes[i] - b'0');
                i += 1;
            }
            let Some(&nc) = bytes.get(i) else {
                return rustmpeg_util::error::averror(22);
            };
            i += 1;
            // C's do/while re-tests `av_isdigit(c)`; after consuming the digit
            // run above the next char cannot be a digit, so it runs once.
            match nc {
                b'%' => {
                    buf.av_bprint_chars(b'%', 1);
                }
                b'd' => {
                    if flags & AV_FRAME_FILENAME_FLAGS_MULTIPLE == 0 && percentd_found {
                        return rustmpeg_util::error::averror(22);
                    }
                    percentd_found = true;
                    let mut width = nd;
                    if number < 0 {
                        width += 1;
                    }
                    buf.av_bprintf(format_args!(
                        "{:0width$}",
                        number,
                        width = width.max(0) as usize
                    ));
                }
                _ => return rustmpeg_util::error::averror(22),
            }
        } else {
            buf.av_bprint_chars(c, 1);
        }
    }
    if !percentd_found {
        return rustmpeg_util::error::averror(22);
    }
    if flags & AV_FRAME_FILENAME_FLAGS_IGNORE_TRUNCATION == 0 && !buf.av_bprint_is_complete() {
        return rustmpeg_util::error::averror(12); // ENOMEM
    }
    0
}

/// `av_get_frame_filename2()`: expand `path` into a fixed C buffer `buf`.
/// Returns 0 on success, -1 on failure.
pub fn av_get_frame_filename2(buf: &mut [u8], path: &str, number: i32, flags: i32) -> i32 {
    let mut bp = AVBPrint::default();
    bp.av_bprint_init_for_buffer(buf.len() as u32);
    let ret = ff_bprint_get_frame_filename(&mut bp, path, i64::from(number), flags);
    let produced = bp.as_bytes();
    let n = produced.len().min(buf.len());
    buf[..n].copy_from_slice(&produced[..n]);
    if n < buf.len() {
        buf[n] = 0;
    }
    if ret < 0 { -1 } else { 0 }
}

/// `av_get_frame_filename()` (flags = 0).
pub fn av_get_frame_filename(buf: &mut [u8], path: &str, number: i32) -> i32 {
    av_get_frame_filename2(buf, path, number, 0)
}

/// `av_filename_number_test()`: does `filename` contain one `%d`?
#[must_use]
pub fn av_filename_number_test(filename: Option<&str>) -> i32 {
    let Some(filename) = filename else { return 0 };
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, rustmpeg_util::bprint::AV_BPRINT_SIZE_COUNT_ONLY);
    i32::from(
        ff_bprint_get_frame_filename(
            &mut bp,
            filename,
            1,
            AV_FRAME_FILENAME_FLAGS_IGNORE_TRUNCATION,
        ) >= 0,
    )
}

/// `ff_hex_to_data()`: decode hex bytes from `p` into `data`; returns the
/// number of bytes. `None` counts only (C passes a NULL pointer).
pub fn ff_hex_to_data(data: Option<&mut [u8]>, p: &str) -> i32 {
    let bytes = p.as_bytes();
    let mut data = data;
    let mut len = 0usize;
    let mut v: i32 = 1;
    let mut i = 0usize;

    loop {
        while i < bytes.len() && av_isspace(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let c = av_toupper(bytes[i]);
        i += 1;
        let c = if c.is_ascii_digit() {
            i32::from(c - b'0')
        } else if (b'A'..=b'F').contains(&c) {
            i32::from(c - b'A') + 10
        } else {
            break;
        };
        v = (v << 4) | c;
        if v & 0x100 != 0 {
            if let Some(dst) = data.as_deref_mut() {
                if len < dst.len() {
                    dst[len] = v as u8;
                }
            }
            len += 1;
            v = 1;
        }
    }
    len as i32
}

/// `ff_get_formatted_ntp_time()`: microseconds since the NTP epoch to a
/// 64-bit NTP timestamp (seconds << 32 | fraction).
#[must_use]
pub fn ff_get_formatted_ntp_time(ntp_time_us: u64) -> u64 {
    let sec = ntp_time_us / 1_000_000;
    let usec = ntp_time_us % 1_000_000;

    let mut frac_part = usec.wrapping_mul(0xFFFF_FFFF);
    frac_part /= 1_000_000;

    let mut ntp_ts = sec << 32;
    ntp_ts |= frac_part;
    ntp_ts
}

/// `ff_parse_ntp_time()`: 64-bit NTP timestamp to microseconds.
#[must_use]
pub fn ff_parse_ntp_time(ntp_ts: u64) -> u64 {
    let sec = ntp_ts >> 32;
    let frac_part = ntp_ts & 0xFFFF_FFFF;
    let usec = frac_part.wrapping_mul(1_000_000) / 0xFFFF_FFFF;
    sec * 1_000_000 + usec
}

/// `ff_is_http_proto()`: true when `filename`'s protocol is http(s).
#[must_use]
pub fn ff_is_http_proto(filename: &str, registry: &UrlProtocolRegistry) -> bool {
    match crate::url::avio_find_protocol_name(filename, registry) {
        Some(proto) => {
            rustmpeg_util::opt::av_strcasecmp(proto, "http") == 0
                || rustmpeg_util::opt::av_strcasecmp(proto, "https") == 0
        }
        None => false,
    }
}
