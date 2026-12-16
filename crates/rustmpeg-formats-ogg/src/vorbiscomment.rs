//! Vorbis comment parsing (`libavformat/vorbiscomment.c` read path +
//! `ff_vorbis_comment` in `oggparsevorbis.c`) and writing
//! (`ff_vorbiscomment_write`).

use rustmpeg_util::AVERROR_INVALIDDATA;

/// `ff_vorbiscomment_metadata_conv`.
const METADATA_CONV: &[(&str, &str)] = &[
    ("ALBUMARTIST", "album_artist"),
    ("TRACKNUMBER", "track"),
    ("DISCNUMBER", "disc"),
    ("DISCSUBTITLE", "disc_subtitle"),
    ("DESCRIPTION", "comment"),
];

fn convert_key(key: &str) -> String {
    METADATA_CONV
        .iter()
        .find(|(from, _)| from.eq_ignore_ascii_case(key))
        .map_or_else(|| key.to_string(), |(_, to)| (*to).to_string())
}

/// Write-direction `ff_metadata_conv` with the VorbisComment table: the
/// generic key becomes the native Ogg spelling (`album_artist` ->
/// `ALBUMARTIST`, ...). `av_dict_get` matches case-insensitively unless
/// `AV_DICT_MATCH_CASE` is set, which the mux path does not.
fn convert_key_to_native(key: &str) -> &str {
    METADATA_CONV
        .iter()
        .find(|(_, generic)| generic.eq_ignore_ascii_case(key))
        .map_or(key, |(native, _)| *native)
}

/// Length of the VorbisComment payload `ff_vorbiscomment_length` computes.
///
/// Chapters are not modelled by the core context (`AVChapter` absent), so
/// the chapter trailer of the C function contributes nothing.
#[must_use]
pub fn comment_length(meta: &[(String, String)], vendor: &str) -> usize {
    let mut len = 4 + vendor.len() + 4;
    for (key, value) in meta {
        len += 4 + convert_key_to_native(key).len() + 1 + value.len();
    }
    len
}

/// `ff_vorbiscomment_write`: vendor string, comment count, then each
/// `key=value` entry as `le32(len) key '=' value`.
pub fn write_comment(out: &mut Vec<u8>, meta: &[(String, String)], vendor: &str) {
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor.as_bytes());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    for (key, value) in meta {
        let key = convert_key_to_native(key);
        out.extend_from_slice(&((key.len() + 1 + value.len()) as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.push(b'=');
        out.extend_from_slice(value.as_bytes());
    }
}

/// `ff_vorbis_comment`: parse a Vorbis comment block into `meta`.
///
/// Returns the number of metadata updates, or a negative AVERROR.
pub fn parse_comment(buf: &[u8], meta: &mut Vec<(String, String)>) -> Result<i32, i32> {
    if buf.len() < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut p = 0usize;
    let vendor_len = i32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
    p += 4;
    if vendor_len < 0 || (buf.len() - p) as i64 - 4 < i64::from(vendor_len) {
        return Err(AVERROR_INVALIDDATA);
    }
    p += vendor_len as usize;
    let mut n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
    p += 4;

    let mut updates = 0i32;
    while buf.len().saturating_sub(p) >= 4 && n > 0 {
        let s = i32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
        p += 4;
        if s < 0 || (buf.len() - p) < s as usize {
            break;
        }
        let entry = &buf[p..p + s as usize];
        if let Some(eq) = entry.iter().position(|&b| b == b'=') {
            if eq > 0 && eq + 1 < entry.len() {
                let key = String::from_utf8_lossy(&entry[..eq]).to_string();
                let value = String::from_utf8_lossy(&entry[eq + 1..]).to_string();
                // Cover art (METADATA_BLOCK_PICTURE) is not attached here;
                // the metadata key itself is still exposed like a plain tag.
                let key = convert_key(&key);
                if let Some(existing) = meta.iter_mut().find(|(k, _)| *k == key) {
                    existing.1.push(';');
                    existing.1.push_str(&value);
                } else {
                    meta.push((key, value));
                }
                updates += 1;
            }
        }
        p += s as usize;
        n -= 1;
    }
    Ok(updates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_comment_roundtrips_through_parser() {
        let meta = vec![
            ("album_artist".to_string(), "Artist".to_string()),
            ("title".to_string(), "T".to_string()),
        ];
        let mut out = Vec::new();
        write_comment(&mut out, &meta, "vendor");
        assert_eq!(out.len(), comment_length(&meta, "vendor"));

        // Vendor and count as written by ff_vorbiscomment_write.
        assert_eq!(&out[0..4], &6u32.to_le_bytes());
        assert_eq!(&out[4..10], b"vendor");
        assert_eq!(&out[10..14], &2u32.to_le_bytes());
        // The generic key was converted to its native spelling.
        assert_eq!(&out[14..18], &(18u32).to_le_bytes());
        assert_eq!(&out[18..36], b"ALBUMARTIST=Artist");

        // The read path converts back to the generic key.
        let mut parsed = Vec::new();
        parse_comment(&out, &mut parsed).unwrap();
        assert_eq!(
            parsed,
            vec![
                ("album_artist".to_string(), "Artist".to_string()),
                ("title".to_string(), "T".to_string())
            ]
        );
    }

    #[test]
    fn write_comment_without_metadata_is_vendor_and_zero_count() {
        let mut out = Vec::new();
        write_comment(&mut out, &[], "ffmpeg");
        assert_eq!(out, b"\x06\x00\x00\x00ffmpeg\x00\x00\x00\x00");
    }
}
