//! APE tag reader — port of `libavformat/apetag.c` (release/9.1).
//!
//! Scope: footer/header detection and text-field parsing. Binary fields
//! (cover art etc.) are skipped instead of creating attached-picture
//! streams, and text fields are returned to the caller because the
//! rustmpeg `AVFormatContext` has no format-level metadata dictionary
//! (`AVStream::metadata` is per stream).

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::bytes::ByteReader;

pub const APE_TAG_PREAMBLE: &[u8; 8] = b"APETAGEX";
pub const APE_TAG_VERSION: u32 = 2000;
pub const APE_TAG_FOOTER_BYTES: i64 = 32;
pub const APE_TAG_HEADER_BYTES: i64 = 32;

const APE_TAG_FLAG_CONTAINS_HEADER: u32 = 1 << 31;
const APE_TAG_FLAG_IS_HEADER: u32 = 1 << 29;
const APE_TAG_FLAG_IS_BINARY: u32 = 1 << 1;

const APE_TAG_MAX_SIZE: u32 = 1024 * 1024 * 16;
const APE_TAG_MAX_FIELDS: u32 = 65536;
const APE_TAG_KEY_MAX: usize = 1024;

/// Port of `ape_tag_read_field`. Text fields are stored in `tags`
/// (`av_dict_set` semantics: an existing key is replaced in place); binary
/// fields are skipped. Returns a negative AVERROR on the same conditions as
/// upstream.
fn ape_tag_read_field(r: &mut ByteReader<'_>, tags: &mut Vec<(String, String)>) -> i32 {
    let size = r.rl32(); // field size
    let flags = r.rl32(); // field flags
    let mut key = String::new();
    let mut c = 0u8;
    for _ in 0..APE_TAG_KEY_MAX - 1 {
        c = r.r8();
        if !(0x20..=0x7e).contains(&c) {
            break;
        }
        key.push(c as char);
    }
    if c != 0 {
        return -1;
    }
    if size > i32::MAX as u32 - 64 {
        return AVERROR_INVALIDDATA;
    }
    if flags & APE_TAG_FLAG_IS_BINARY != 0 {
        // Upstream reads a NUL-terminated filename and either attaches the
        // picture or stores the remainder as stream extradata. We do not
        // create attachment streams: consume the whole field and move on.
        let mut left = size;
        let mut tmp = [0u8; 1024];
        while left > 0 {
            let chunk = (left as usize).min(tmp.len());
            let got = r.read(&mut tmp[..chunk]) as u32;
            left -= got;
            if got == 0 {
                break;
            }
        }
    } else {
        let mut value = Vec::new();
        if value.try_reserve_exact(size as usize).is_err() {
            return -12; // AVERROR(ENOMEM)
        }
        value.resize(size as usize, 0);
        let n = r.read(&mut value);
        let end = value[..n].iter().position(|&b| b == 0).unwrap_or(n);
        let value = String::from_utf8_lossy(&value[..end]).into_owned();
        if let Some(entry) = tags.iter_mut().find(|(k, _)| *k == key) {
            entry.1 = value;
        } else {
            tags.push((key, value));
        }
    }
    0
}

/// Port of `ff_ape_parse_tag`: returns the offset of the tag start in the
/// file (0 when no tag was found or the tag was rejected).
pub fn ape_parse_tag(io: &mut dyn AvioRead, tags: &mut Vec<(String, String)>) -> i64 {
    let file_size = io.avio_size();
    if file_size < APE_TAG_FOOTER_BYTES {
        return 0;
    }
    let mut r = ByteReader::new(io);
    if r.seek(file_size - APE_TAG_FOOTER_BYTES, 0).is_err() {
        return 0;
    }
    let mut buf = [0u8; 8];
    if r.read(&mut buf) != 8 {
        return 0;
    }
    if &buf != APE_TAG_PREAMBLE {
        return 0;
    }
    let val = r.rl32(); // APE tag version
    if val > APE_TAG_VERSION {
        return 0;
    }
    let mut tag_bytes = r.rl32(); // tag size
    // C: tag_bytes - APE_TAG_FOOTER_BYTES is unsigned arithmetic.
    if tag_bytes.wrapping_sub(APE_TAG_FOOTER_BYTES as u32) > APE_TAG_MAX_SIZE {
        return 0;
    }
    if i64::from(tag_bytes) > file_size - APE_TAG_FOOTER_BYTES {
        return 0;
    }
    let fields = r.rl32(); // number of fields
    if fields > APE_TAG_MAX_FIELDS {
        return 0;
    }
    let val = r.rl32(); // flags
    if val & APE_TAG_FLAG_IS_HEADER != 0 {
        return 0;
    }
    if r.seek(file_size - i64::from(tag_bytes), 0).is_err() {
        return 0;
    }
    if val & APE_TAG_FLAG_CONTAINS_HEADER != 0 {
        tag_bytes = tag_bytes.wrapping_add(APE_TAG_HEADER_BYTES as u32);
    }
    let tag_start = file_size - i64::from(tag_bytes);
    for _ in 0..fields {
        if ape_tag_read_field(&mut r, tags) < 0 {
            break;
        }
    }
    tag_start
}
