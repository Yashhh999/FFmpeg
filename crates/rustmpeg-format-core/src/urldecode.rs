//! `libavformat/urldecode.c` -- percent-decoding (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `urldecode()` (the static helper)
//! - [`ff_urldecode`]
//! - [`ff_urldecode_len`]
//!
//! # Documented limits
//!
//! * [`ff_urldecode`] returns the decoded bytes including the terminating NUL
//!   byte: upstream decodes `strlen(url) + 1` characters, so the NUL is copied
//!   like any other byte. The `av_malloc`ed buffer is modelled as a `Vec<u8>`.
//! * [`ff_urldecode_len`] takes the destination as a slice, so the separate C
//!   `dest_len` argument is `dest.len()` (the same convention as
//!   `av_get_frame_filename2` in [`crate::utils`]).
//! * An embedded NUL in the input stops the C `strlen`; the port truncates
//!   there too.

use crate::errno::EINVAL;
use rustmpeg_util::error::averror;

fn av_isxdigit(c: u8) -> bool {
    c.is_ascii_hexdigit()
}

fn av_tolower(c: u8) -> u8 {
    c.to_ascii_lowercase()
}

/// `urldecode()`: decode `url[..url_len]` into `dest`; returns the number of
/// bytes written. `dest` must hold at least `url_len` bytes (as upstream's
/// two callers guarantee).
fn urldecode(dest: &mut [u8], url: &[u8], url_len: usize, decode_plus_sign: bool) -> usize {
    let mut s = 0usize;
    let mut d = 0usize;

    while s < url_len {
        let c = url[s];
        s += 1;

        if c == b'%' && s + 1 < url_len {
            let mut c2 = url[s];
            s += 1;
            let mut c3 = url[s];
            s += 1;
            if av_isxdigit(c2) && av_isxdigit(c3) {
                c2 = av_tolower(c2);
                c3 = av_tolower(c3);

                let c2 = if c2 <= b'9' {
                    c2 - b'0'
                } else {
                    c2 - b'a' + 10
                };
                let c3 = if c3 <= b'9' {
                    c3 - b'0'
                } else {
                    c3 - b'a' + 10
                };

                dest[d] = 16 * c2 + c3;
                d += 1;
            } else {
                /* %zz or something other invalid */
                dest[d] = c;
                d += 1;
                dest[d] = c2;
                d += 1;
                dest[d] = c3;
                d += 1;
            }
        } else if c == b'+' && decode_plus_sign {
            dest[d] = b' ';
            d += 1;
        } else {
            dest[d] = c;
            d += 1;
        }
    }

    d
}

/// `strlen()` for a Rust string: the byte index of the first NUL.
fn c_strlen(s: &str) -> usize {
    s.as_bytes().iter().position(|&b| b == 0).unwrap_or(s.len())
}

/// `ff_urldecode()`: decode `url`, treating `+` as space when
/// `decode_plus_sign` is nonzero. Returns `None` for a NULL url.
#[must_use]
pub fn ff_urldecode(url: Option<&str>, decode_plus_sign: i32) -> Option<Vec<u8>> {
    let url = url?;
    let url_len = c_strlen(url) + 1;
    // The C buffer is NUL-terminated and strlen(url) + 1 bytes are decoded,
    // so the terminator is part of the input.
    let mut input = url.as_bytes().to_vec();
    input.truncate(url_len - 1);
    input.push(0);
    let mut dest = vec![0u8; url_len];
    let written = urldecode(&mut dest, &input, url_len, decode_plus_sign != 0);
    dest.truncate(written);
    Some(dest)
}

/// `ff_urldecode_len()`: decode at most `url_max_len` characters of `url`
/// into `dest`. Returns the number of bytes written (excluding the NUL) or
/// `AVERROR(EINVAL)` when `dest` is not larger than the decoded input.
pub fn ff_urldecode_len(
    dest: &mut [u8],
    url: &str,
    url_max_len: usize,
    decode_plus_sign: i32,
) -> i32 {
    let url_len = c_strlen(url).min(url_max_len);

    if dest.len() <= url_len {
        return averror(EINVAL);
    }

    let written = urldecode(dest, url.as_bytes(), url_len, decode_plus_sign != 0);
    dest[written] = 0;

    written as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_and_keeps_terminator() {
        assert_eq!(ff_urldecode(Some("a%20b+c"), 1), Some(b"a b c\0".to_vec()));
        assert_eq!(ff_urldecode(Some("a%20b+c"), 0), Some(b"a b+c\0".to_vec()));
        assert_eq!(ff_urldecode(None, 0), None);
    }

    #[test]
    fn invalid_escapes_are_copied() {
        assert_eq!(ff_urldecode(Some("%zz"), 0), Some(b"%zz\0".to_vec()));
        assert_eq!(ff_urldecode(Some("x%4"), 0), Some(b"x%4\0".to_vec()));
    }

    #[test]
    fn len_variant_errors_when_dest_not_bigger() {
        let mut dest = [0u8; 3];
        assert_eq!(ff_urldecode_len(&mut dest, "abc", 3, 0), averror(EINVAL));
        let mut dest = [0u8; 4];
        assert_eq!(ff_urldecode_len(&mut dest, "abc", 3, 0), 3);
        assert_eq!(&dest, b"abc\0");
    }
}
