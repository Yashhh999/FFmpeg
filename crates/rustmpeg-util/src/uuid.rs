//! `libavutil/uuid.c` (release/9.1) port: UUID parsing and serialization.
//!
//! `AVUUID` is the C `uint8_t[16]`; the inline helpers of `uuid.h`
//! (`av_uuid_equal`, `av_uuid_copy`, `av_uuid_nil`) are ported too.
//!
//! API mapping vs the C header:
//! * `const char *in` becomes `&str` for [`av_uuid_parse`] /
//!   [`av_uuid_urn_parse`]; C string semantics (stop at the first NUL) are
//!   emulated where `strlen`/`av_stristr` matter.
//! * `av_uuid_parse_range(in_start, in_end, uu)` becomes
//!   [`av_uuid_parse_range`] over the exact byte slice `in_end - in_start`
//!   (the C code only ever reads 36 bytes from `in_start`).
//! * `av_uuid_unparse(uu, out)` writes the 37-byte C buffer; the Rust port
//!   returns the 36-character `String` instead.
//!
//! Return values stay C-style `int`: 0 or `AVERROR(EINVAL)`.

use crate::error::averror;

/// `AV_UUID_LEN` (uuid.h).
pub const AV_UUID_LEN: usize = 16;

/// `AVUUID`: binary representation of a UUID.
pub type AVUUID = [u8; AV_UUID_LEN];

/// EINVAL on Windows/msvc and POSIX alike.
const EINVAL: i32 = 22;

/// The bytes of `s` up to (excluding) the first NUL, i.e. what C functions
/// taking `const char *` actually see.
fn c_str(s: &str) -> &[u8] {
    let b = s.as_bytes();
    match b.iter().position(|&c| c == 0) {
        Some(n) => &b[..n],
        None => b,
    }
}

/// `av_tolower()` (avstring.h) for one byte.
#[inline]
fn av_tolower(c: u8) -> u8 {
    if c.is_ascii_uppercase() {
        c + (b'a' - b'A')
    } else {
        c
    }
}

/// `xdigit_to_int()`: -1 for a non-hex digit.
fn xdigit_to_int(c: u8) -> i32 {
    let c = av_tolower(c);

    if c.is_ascii_digit() {
        (c - b'0') as i32
    } else if (b'a'..=b'f').contains(&c) {
        (c - b'a') as i32 + 10
    } else {
        -1
    }
}

/// `av_uuid_parse()`: parse the 36-character RFC 4122 string form.
pub fn av_uuid_parse(in_: &str, uu: &mut AVUUID) -> i32 {
    let b = c_str(in_);
    if b.len() != 36 {
        return averror(EINVAL);
    }

    av_uuid_parse_range(b, uu)
}

/// `av_uuid_parse_range()`: parse exactly 36 bytes, case-insensitively.
pub fn av_uuid_parse_range(input: &[u8], uu: &mut AVUUID) -> i32 {
    if input.len() != 36 {
        return averror(EINVAL);
    }

    let mut cp = 0usize;
    for i in 0..16 {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            cp += 1;
        }

        let hi = xdigit_to_int(input[cp]);
        cp += 1;
        let lo = xdigit_to_int(input[cp]);
        cp += 1;

        if hi == -1 || lo == -1 {
            return averror(EINVAL);
        }

        uu[i] = ((hi << 4) + lo) as u8;
    }

    0
}

/// `av_uuid_unparse()`: serialize as lowercase RFC 4122 form. The C version
/// writes 37 bytes (36 characters plus NUL) into `out`; here it returns the
/// 36-character string.
pub fn av_uuid_unparse(uuid: &AVUUID) -> String {
    const HEXDIGITS_LOWER: [u8; 16] = *b"0123456789abcdef";

    let mut out = String::with_capacity(36);

    for i in 0..16 {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            out.push('-');
        }

        let tmp = uuid[i];
        out.push(HEXDIGITS_LOWER[(tmp >> 4) as usize] as char);
        out.push(HEXDIGITS_LOWER[(tmp & 15) as usize] as char);
    }

    out
}

/// `av_uuid_urn_parse()`: parse `urn:uuid:<uuid>` (prefix case-insensitive).
pub fn av_uuid_urn_parse(in_: &str, uu: &mut AVUUID) -> i32 {
    let b = c_str(in_);
    let prefix = b"urn:uuid:";

    if b.len() < prefix.len() || !b[..prefix.len()].eq_ignore_ascii_case(prefix) {
        return averror(EINVAL);
    }

    // The first 9 bytes are ASCII, so this is a char boundary.
    av_uuid_parse(&in_[prefix.len()..], uu)
}

/// `av_uuid_equal()` (uuid.h inline): nonzero if identical.
pub fn av_uuid_equal(uu1: &AVUUID, uu2: &AVUUID) -> bool {
    uu1 == uu2
}

/// `av_uuid_copy()` (uuid.h inline).
pub fn av_uuid_copy(dest: &mut AVUUID, src: &AVUUID) {
    *dest = *src;
}

/// `av_uuid_nil()` (uuid.h inline): set the all-zero UUID.
pub fn av_uuid_nil(uu: &mut AVUUID) {
    *uu = [0; AV_UUID_LEN];
}
