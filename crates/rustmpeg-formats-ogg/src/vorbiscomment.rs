//! Vorbis comment parsing (`libavformat/vorbiscomment.c` read path +
//! `ff_vorbis_comment` in `oggparsevorbis.c`).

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
