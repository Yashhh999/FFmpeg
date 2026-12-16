//! `AVDictionary` analogue over `Vec<(String, String)>` with the exact
//! ordering/overwrite semantics of `libavutil/dict.c`. The core context has
//! no metadata dictionary type, so FLAC metadata is held as this vector and
//! manipulated through these helpers.

/// `av_dict_get`: first entry whose key matches, case-insensitively unless
/// `match_case` (no `AV_DICT_IGNORE_SUFFIX` support; unused here).
pub(crate) fn get(m: &[(String, String)], key: &str, prev: Option<usize>, match_case: bool) -> Option<usize> {
    let start = prev.map_or(0, |p| p + 1);
    (start..m.len()).find(|&i| {
        if match_case {
            m[i].0 == key
        } else {
            m[i].0.eq_ignore_ascii_case(key)
        }
    })
}

/// `av_dict_set` with flags 0: an existing key is removed (swap with the
/// last element, exactly like `*tag = m->elems[--m->count]`) and the new
/// entry is appended at the end; a NULL value deletes.
pub(crate) fn set(m: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    let tag = get(m, key, None, false);
    if let Some(i) = tag {
        m.swap_remove(i);
    }
    if let Some(v) = value {
        m.push((key.to_string(), v.to_string()));
    }
}

/// `av_dict_set` with `AV_DICT_MULTIKEY | AV_DICT_DEDUP`: append unless an
/// entry with the same key (case-insensitive) and identical value exists.
fn set_multi_dedup(m: &mut Vec<(String, String)>, key: &str, value: &str) {
    let mut prev = None;
    loop {
        match get(m, key, prev, false) {
            Some(i) => {
                if m[i].1 == value {
                    return;
                }
                prev = Some(i);
            }
            None => break,
        }
    }
    m.push((key.to_string(), value.to_string()));
}

/// `ff_metadata_conv(m, conv, NULL)`: rebuild the dictionary mapping generic
/// keys to their native spelling (`album_artist` -> `ALBUMARTIST`, ...).
/// Entries keep their order; exact key+value duplicates are dropped by the
/// `AV_DICT_DEDUP` flag upstream.
pub(crate) fn metadata_conv(m: &mut Vec<(String, String)>, conv: &[(&str, &str)]) {
    let src = std::mem::take(m);
    let mut dst: Vec<(String, String)> = Vec::with_capacity(src.len());
    for (key, value) in &src {
        let mut k = key.as_str();
        for (native, generic) in conv {
            if k.eq_ignore_ascii_case(generic) {
                k = native;
                break;
            }
        }
        set_multi_dedup(&mut dst, k, value);
    }
    *m = dst;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(entries: &[(&str, &str)]) -> Vec<(String, String)> {
        entries.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
    }

    #[test]
    fn set_replaces_and_moves_to_end() {
        let mut m = d(&[("a", "1"), ("b", "2"), ("c", "3")]);
        set(&mut m, "a", Some("9"));
        assert_eq!(m, d(&[("c", "3"), ("b", "2"), ("a", "9")]));
        set(&mut m, "b", None);
        assert_eq!(m, d(&[("c", "3"), ("a", "9")]));
    }

    #[test]
    fn conv_maps_generic_and_dedups() {
        let conv = &[("ALBUMARTIST", "album_artist"), ("TRACKNUMBER", "track")];
        let mut m = d(&[("track", "7"), ("title", "T"), ("album_artist", "A")]);
        metadata_conv(&mut m, conv);
        assert_eq!(m, d(&[("TRACKNUMBER", "7"), ("title", "T"), ("ALBUMARTIST", "A")]));
        // Native keys are untouched; duplicates are not appended twice.
        m.push(("ALBUMARTIST".to_string(), "A".to_string()));
        metadata_conv(&mut m, conv);
        assert_eq!(m, d(&[("TRACKNUMBER", "7"), ("title", "T"), ("ALBUMARTIST", "A")]));
    }
}
