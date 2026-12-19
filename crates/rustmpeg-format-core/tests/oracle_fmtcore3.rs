//! Oracle tests for the third wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `metadata.c`, `replaygain.c`, `urldecode.c` and
//! `avlanguage.c`.
//!
//! Expected values were produced by compiling the unmodified release/9.1 C
//! sources (with stub headers for the libavutil pieces they touch) and
//! running the same inputs through them; the `oracle_cli_*` tests additionally
//! observe the installed FFmpeg 9.1 when it is on PATH.

#![allow(clippy::unreadable_literal)]

use std::process::Command;

use rustmpeg_format_core::avlanguage::{
    AV_LANG_ISO639_1, AV_LANG_ISO639_2_BIBL, AV_LANG_ISO639_2_TERM, ff_convert_lang_to,
};
use rustmpeg_format_core::metadata::{AVMetadataConv, ff_metadata_conv};
use rustmpeg_format_core::replaygain::{
    AVReplayGain, ff_replaygain_export, ff_replaygain_export_raw, parse_value,
};
use rustmpeg_format_core::urldecode::{ff_urldecode, ff_urldecode_len};

use rustmpeg_util::opt::{AVDictionary, av_dict_set};

// ===========================================================================
// helpers
// ===========================================================================

/// Decode a hex string into bytes (expected buffers below are hex dumps).
fn hex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert!(b.len() % 2 == 0, "odd hex length");
    (0..b.len() / 2)
        .map(|i| {
            let hi = (b[2 * i] as char).to_digit(16).expect("hex digit");
            let lo = (b[2 * i + 1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

/// Build an `AVDictionary` from string pairs (`av_dict_set` per pair).
fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d = None;
    for &(k, v) in pairs {
        assert_eq!(av_dict_set(&mut d, Some(k), Some(v), 0), 0);
    }
    d
}

/// `(key, value)` pairs of a dictionary in insertion order.
fn pairs(d: &Option<AVDictionary>) -> Vec<(String, Option<String>)> {
    d.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// Locate a system tool, skipping this workspace's own CLI shims.
fn system_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

// ===========================================================================
// urldecode.c
// ===========================================================================

#[test]
fn urldecode_matches_c() {
    // (url, decode_plus_sign, expected buffer incl. terminating NUL as hex)
    let cases: &[(&str, i32, &str)] = &[
        ("", 0, "00"),
        ("", 1, "00"),
        ("a", 0, "6100"),
        ("abc", 0, "61626300"),
        ("%41", 0, "4100"),
        ("a%41b", 0, "61416200"),
        ("%", 0, "2500"),
        ("%4", 0, "253400"),
        ("%41x", 0, "417800"),
        ("%zz", 0, "257a7a00"),
        ("%2B", 0, "2b00"),
        ("a+b", 0, "612b6200"),
        ("a+b", 1, "61206200"),
        ("a%20b+c", 0, "6120622b6300"),
        ("a%20b+c", 1, "612062206300"),
        ("100%25", 0, "3130302500"),
        ("%00abc", 0, "0061626300"),
        ("a%00b", 0, "61006200"),
        ("a%00", 0, "610000"),
        ("%ff", 0, "ff00"),
        ("%FF", 0, "ff00"),
        ("%a", 0, "256100"),
        ("%ag", 0, "25616700"),
        ("x%", 0, "782500"),
        ("x%4", 0, "78253400"),
        ("x%41", 0, "784100"),
        (
            "http://user:pass@host:81/p?a=b%26c+d#f",
            0,
            "687474703a2f2f757365723a7061737340686f73743a38312f703f613d6226632b64236600",
        ),
        (
            "http://user:pass@host:81/p?a=b%26c+d#f",
            1,
            "687474703a2f2f757365723a7061737340686f73743a38312f703f613d6226632064236600",
        ),
    ];
    for &(url, plus, expected) in cases {
        assert_eq!(
            ff_urldecode(Some(url), plus),
            Some(hex(expected)),
            "ff_urldecode({url:?}, {plus})"
        );
    }
    assert_eq!(ff_urldecode(None, 0), None);
}

#[test]
fn urldecode_len_matches_c() {
    // (url, url_max_len, dest_len, decode_plus_sign, expected return,
    //  expected buffer [0..=ret] as hex when ret >= 0)
    let cases: &[(&str, usize, usize, i32, i32, &str)] = &[
        ("abc", 3, 4, 0, 3, "61626300"),
        ("abc", 3, 3, 0, -22, ""),
        ("abc", 2, 3, 0, 2, "616200"),
        ("abc", 2, 4, 0, 2, "616200"),
        ("%41%42", 6, 1, 0, -22, ""),
        ("%41%42", 6, 2, 0, -22, ""),
        ("%41%42", 6, 3, 0, -22, ""),
        ("a+b", 3, 4, 1, 3, "61206200"),
        ("a+b", 3, 4, 0, 3, "612b6200"),
        ("x%4", 3, 4, 0, 3, "78253400"),
        ("x%41", 4, 3, 0, -22, ""),
        ("x%41", 4, 4, 0, -22, ""),
        ("x%41", 4, 5, 0, 2, "784100"),
        ("a%00b", 5, 6, 0, 3, "61006200"),
        ("a%00", 4, 6, 0, 2, "610000"),
    ];
    for &(url, max_len, dest_len, plus, expected_ret, expected) in cases {
        let mut dest = vec![0xAAu8; dest_len];
        let ret = ff_urldecode_len(&mut dest, url, max_len, plus);
        assert_eq!(
            ret, expected_ret,
            "ff_urldecode_len({url:?}, {max_len}, {dest_len}, {plus})"
        );
        if ret >= 0 {
            assert_eq!(
                &dest[..=ret as usize],
                &hex(expected)[..],
                "buffer for ff_urldecode_len({url:?}, {max_len}, {dest_len}, {plus})"
            );
        }
    }
}

// ===========================================================================
// replaygain.c
// ===========================================================================

#[test]
fn parse_value_matches_c() {
    let min = i32::MIN;
    // (value, min, expected)
    let cases: &[(Option<&str>, i32, i32)] = &[
        (None, min, min),
        (None, 0, 0),
        (Some(""), min, 0),
        (Some("0"), min, 0),
        (Some("1"), min, 100000),
        (Some("-1"), min, -100000),
        (Some("+1"), min, 100000),
        (Some("7"), min, 700000),
        (Some("-7"), min, -700000),
        (Some("7.5"), min, 750000),
        (Some("-7.5"), min, -750000),
        (Some("0.5"), min, 50000),
        (Some(".5"), min, 50000),
        // strtol() consumes no digits after "-.", so no fraction is parsed.
        (Some("-.5"), min, 0),
        (Some("  -7.5"), min, -750000),
        (Some("\t-7.5"), min, -750000),
        // strspn() only skips space/tab: the sign check misses "\n", but
        // strtol() itself skips it, so the fraction keeps a positive sign.
        (Some("\n-7.5"), min, -650000),
        (Some(" \t 12.345"), min, 1234500),
        (Some("12.3456789"), min, 1234567),
        (Some("12.34567"), min, 1234567),
        (Some("1.000005"), min, 100000),
        (Some("1.999999"), min, 199999),
        (Some("0x10"), min, 1600000),
        (Some("0X1f"), min, 3100000),
        (Some("010"), min, 800000),
        (Some("08"), min, 0),
        (Some("-0"), min, 0),
        (Some("-0.25"), min, -25000),
        (Some("21474"), min, 2147400000),
        (Some("-21474"), min, -2147400000),
        (Some("21473.648"), min, 2147364800),
        (Some("-21474.0"), min, -2147400000),
        (Some("21474836"), min, min),
        (Some("21474836"), 0, 0),
        (Some("21474837"), min, min),
        (Some("-21474836"), min, min),
        (Some("-21474837"), min, min),
        (Some("1e5"), min, 100000),
        (Some("12dB"), min, 1200000),
        (Some("-3.2 dB"), min, -320000),
        (Some("  42"), min, 4200000),
        (Some(" +42"), min, 4200000),
        (Some(" +-42"), min, 0),
        (Some("0.00001"), min, 1),
        (Some("0.000001"), min, 0),
    ];
    for &(value, min, expected) in cases {
        assert_eq!(
            parse_value(value, min),
            expected,
            "parse_value({value:?}, {min})"
        );
    }
}

#[test]
fn replaygain_export_matches_c() {
    assert_eq!(ff_replaygain_export_raw(i32::MIN, 0, i32::MIN, 0), None);
    assert_eq!(
        ff_replaygain_export_raw(1, 2, 3, 4),
        Some(AVReplayGain {
            track_gain: 1,
            track_peak: 2,
            album_gain: 3,
            album_peak: 4,
        })
    );

    let md = dict(&[
        ("REPLAYGAIN_TRACK_GAIN", "-7.5 dB"),
        ("REPLAYGAIN_TRACK_PEAK", "0.98765"),
        ("REPLAYGAIN_ALBUM_GAIN", "-3.2 dB"),
        ("REPLAYGAIN_ALBUM_PEAK", "1.0"),
    ]);
    assert_eq!(
        ff_replaygain_export(md.as_ref()),
        Some(AVReplayGain {
            track_gain: -750000,
            track_peak: 98765,
            album_gain: -320000,
            album_peak: 100000,
        })
    );

    // av_dict_get() is case-insensitive without AV_DICT_MATCH_CASE.
    let md = dict(&[("replaygain_track_gain", "1.5")]);
    assert_eq!(
        ff_replaygain_export(md.as_ref()),
        Some(AVReplayGain {
            track_gain: 150000,
            track_peak: 0,
            album_gain: i32::MIN,
            album_peak: 0,
        })
    );

    // Only peaks: both gains are INT32_MIN, so no side data is exported.
    let md = dict(&[("REPLAYGAIN_TRACK_PEAK", "1.0")]);
    assert_eq!(ff_replaygain_export(md.as_ref()), None);
    assert_eq!(ff_replaygain_export(None), None);

    // A negative peak wraps into uint32_t exactly like the C conversion.
    let md = dict(&[
        ("REPLAYGAIN_TRACK_GAIN", "0"),
        ("REPLAYGAIN_TRACK_PEAK", "-1.0"),
    ]);
    assert_eq!(
        ff_replaygain_export(md.as_ref()),
        Some(AVReplayGain {
            track_gain: 0,
            track_peak: (-100000i32) as u32,
            album_gain: i32::MIN,
            album_peak: 0,
        })
    );
}

// ===========================================================================
// metadata.c
// ===========================================================================

/// `ff_riff_info_conv` (riff.c release/9.1).
const RIFF_INFO_CONV: &[AVMetadataConv] = &[
    AVMetadataConv {
        native: "IART",
        generic: "artist",
    },
    AVMetadataConv {
        native: "ICMT",
        generic: "comment",
    },
    AVMetadataConv {
        native: "ICOP",
        generic: "copyright",
    },
    AVMetadataConv {
        native: "ICRD",
        generic: "date",
    },
    AVMetadataConv {
        native: "IGNR",
        generic: "genre",
    },
    AVMetadataConv {
        native: "ILNG",
        generic: "language",
    },
    AVMetadataConv {
        native: "INAM",
        generic: "title",
    },
    AVMetadataConv {
        native: "IPRD",
        generic: "album",
    },
    AVMetadataConv {
        native: "IPRT",
        generic: "track",
    },
    AVMetadataConv {
        native: "ITRK",
        generic: "track",
    },
    AVMetadataConv {
        native: "ISFT",
        generic: "encoder",
    },
    AVMetadataConv {
        native: "ISMP",
        generic: "timecode",
    },
    AVMetadataConv {
        native: "ITCH",
        generic: "encoded_by",
    },
];

/// Vorbis-comment-style upper-case natives.
const VORBIS_CONV: &[AVMetadataConv] = &[
    AVMetadataConv {
        native: "TITLE",
        generic: "title",
    },
    AVMetadataConv {
        native: "ARTIST",
        generic: "artist",
    },
    AVMetadataConv {
        native: "ALBUM",
        generic: "album",
    },
];

fn pair_vec(v: &[(&str, &str)]) -> Vec<(String, Option<String>)> {
    v.iter()
        .map(|&(k, val)| (k.to_string(), Some(val.to_string())))
        .collect()
}

#[test]
fn metadata_conv_matches_c() {
    // s_conv only: native -> generic.
    let mut md = dict(&[("INAM", "My Title"), ("IART", "An Artist")]);
    ff_metadata_conv(&mut md, None, Some(RIFF_INFO_CONV));
    assert_eq!(
        pairs(&md),
        pair_vec(&[("title", "My Title"), ("artist", "An Artist")])
    );

    // d_conv only: generic -> native.
    let mut md = dict(&[("title", "T"), ("artist", "A")]);
    ff_metadata_conv(&mut md, Some(RIFF_INFO_CONV), None);
    assert_eq!(pairs(&md), pair_vec(&[("INAM", "T"), ("IART", "A")]));

    // Both: source conversion first, then destination conversion.
    let mut md = dict(&[("TITLE", "T"), ("INAM", "X")]);
    ff_metadata_conv(&mut md, Some(RIFF_INFO_CONV), Some(VORBIS_CONV));
    assert_eq!(pairs(&md), pair_vec(&[("INAM", "T"), ("INAM", "X")]));

    // Matching is case-insensitive (av_strcasecmp).
    let mut md = dict(&[("inam", "lower")]);
    ff_metadata_conv(&mut md, None, Some(RIFF_INFO_CONV));
    assert_eq!(pairs(&md), pair_vec(&[("title", "lower")]));

    // MULTIKEY | DEDUP: equal key/value pairs collapse, differing values stay.
    let dedup_conv: &[AVMetadataConv] = &[
        AVMetadataConv {
            native: "A",
            generic: "title",
        },
        AVMetadataConv {
            native: "B",
            generic: "title",
        },
        AVMetadataConv {
            native: "C",
            generic: "title",
        },
    ];
    let mut md = dict(&[("A", "X"), ("B", "X"), ("C", "Y")]);
    ff_metadata_conv(&mut md, None, Some(dedup_conv));
    assert_eq!(pairs(&md), pair_vec(&[("title", "X"), ("title", "Y")]));

    // d_conv == s_conv (same table pointer): untouched.
    let mut md = dict(&[("TITLE", "T")]);
    ff_metadata_conv(&mut md, Some(VORBIS_CONV), Some(VORBIS_CONV));
    assert_eq!(pairs(&md), pair_vec(&[("TITLE", "T")]));

    // NULL dictionary: no-op.
    let mut md: Option<AVDictionary> = None;
    ff_metadata_conv(&mut md, Some(RIFF_INFO_CONV), None);
    assert!(md.is_none());

    // Empty dictionary: rebuilt into NULL.
    let mut md = Some(AVDictionary::default());
    ff_metadata_conv(&mut md, Some(RIFF_INFO_CONV), Some(VORBIS_CONV));
    assert!(md.is_none());
}

/// Craft a PCM WAV with a `LIST`/`INFO` chunk and compare ffprobe's converted
/// tags against [`ff_metadata_conv`] on the native dictionary.
#[test]
fn oracle_cli_wav_info_metadata() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping CLI oracle");
        return;
    };

    fn chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(tag);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 != 0 {
            out.push(0);
        }
        out
    }

    let fmt = {
        let mut v = Vec::new();
        v.extend_from_slice(&1u16.to_le_bytes()); // PCM
        v.extend_from_slice(&1u16.to_le_bytes()); // mono
        v.extend_from_slice(&8000u32.to_le_bytes()); // sample rate
        v.extend_from_slice(&16000u32.to_le_bytes()); // byte rate
        v.extend_from_slice(&2u16.to_le_bytes()); // block align
        v.extend_from_slice(&16u16.to_le_bytes()); // bits
        v
    };

    let mut info = b"INFO".to_vec();
    for (tag, val) in [
        (b"INAM", "My Title"),
        (b"IART", "An Artist"),
        (b"IPRD", "An Album"),
    ] {
        let mut data = val.as_bytes().to_vec();
        data.push(0);
        info.extend_from_slice(&chunk(tag, &data));
    }

    let mut body = b"WAVE".to_vec();
    body.extend_from_slice(&chunk(b"fmt ", &fmt));
    body.extend_from_slice(&chunk(b"LIST", &info));
    body.extend_from_slice(&chunk(b"data", &[]));
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&(body.len() as u32).to_le_bytes());
    wav.extend_from_slice(&body);

    let path = std::env::temp_dir().join("rustmpeg_fmtcore3_tags.wav");
    std::fs::write(&path, &wav).expect("write wav");

    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "format_tags",
            "-of",
            "default",
        ])
        .arg(&path)
        .output()
        .expect("run ffprobe");
    let text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let mut cli_tags: Vec<(String, String)> = text
        .lines()
        .filter_map(|l| l.strip_prefix("TAG:"))
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    cli_tags.sort();

    let mut md = dict(&[
        ("INAM", "My Title"),
        ("IART", "An Artist"),
        ("IPRD", "An Album"),
    ]);
    ff_metadata_conv(&mut md, None, Some(RIFF_INFO_CONV));
    let mut rust_tags: Vec<(String, String)> = pairs(&md)
        .into_iter()
        .map(|(k, v)| (k, v.unwrap_or_default()))
        .collect();
    rust_tags.sort();

    assert_eq!(cli_tags, rust_tags);
    assert_eq!(
        rust_tags,
        vec![
            ("album".to_string(), "An Album".to_string()),
            ("artist".to_string(), "An Artist".to_string()),
            ("title".to_string(), "My Title".to_string()),
        ]
    );
}

// ===========================================================================
// avlanguage.c
// ===========================================================================

#[test]
fn avlanguage_matches_c() {
    // (lang, target, expected) -- captured from the compiled C table.
    let cases: &[(&str, i32, Option<&str>)] = &[
        ("eng", AV_LANG_ISO639_2_BIBL, Some("eng")),
        ("eng", AV_LANG_ISO639_2_TERM, Some("eng")),
        ("eng", AV_LANG_ISO639_1, Some("en")),
        ("en", AV_LANG_ISO639_2_BIBL, Some("eng")),
        ("en", AV_LANG_ISO639_1, Some("en")),
        ("ger", AV_LANG_ISO639_2_BIBL, Some("ger")),
        ("ger", AV_LANG_ISO639_2_TERM, Some("deu")),
        ("ger", AV_LANG_ISO639_1, Some("de")),
        ("deu", AV_LANG_ISO639_2_BIBL, Some("ger")),
        ("deu", AV_LANG_ISO639_2_TERM, Some("deu")),
        ("deu", AV_LANG_ISO639_1, Some("de")),
        ("de", AV_LANG_ISO639_2_BIBL, Some("ger")),
        ("de", AV_LANG_ISO639_2_TERM, Some("deu")),
        ("de", AV_LANG_ISO639_1, Some("de")),
        ("fre", AV_LANG_ISO639_2_TERM, Some("fra")),
        ("fra", AV_LANG_ISO639_2_BIBL, Some("fre")),
        ("fr", AV_LANG_ISO639_1, Some("fr")),
        ("chi", AV_LANG_ISO639_2_TERM, Some("zho")),
        ("zho", AV_LANG_ISO639_2_BIBL, Some("chi")),
        ("chi", AV_LANG_ISO639_1, Some("zh")),
        // The deprecated ISO 639-1 tail is unsorted, so bsearch() misses
        // these keys (and even "zh"/"zu" in the sorted prefix).
        ("zh", AV_LANG_ISO639_1, None),
        ("zu", AV_LANG_ISO639_1, None),
        ("iw", AV_LANG_ISO639_1, None),
        ("in", AV_LANG_ISO639_2_BIBL, None),
        ("ji", AV_LANG_ISO639_2_TERM, None),
        ("jw", AV_LANG_ISO639_1, None),
        ("mo", AV_LANG_ISO639_1, None),
        ("sh", AV_LANG_ISO639_1, None),
        // "yi" is the one key where glibc's exclusive-bounds bsearch would
        // differ from the inclusive-bounds search this port reproduces.
        ("yi", AV_LANG_ISO639_1, None),
        // Non-deprecated equivalents still resolve.
        ("he", AV_LANG_ISO639_2_BIBL, Some("heb")),
        ("he", AV_LANG_ISO639_1, Some("he")),
        ("id", AV_LANG_ISO639_2_BIBL, Some("ind")),
        ("jv", AV_LANG_ISO639_2_BIBL, Some("jav")),
        ("ro", AV_LANG_ISO639_2_BIBL, Some("rum")),
        ("ro", AV_LANG_ISO639_2_TERM, Some("ron")),
        ("ro", AV_LANG_ISO639_1, Some("ro")),
        ("sr", AV_LANG_ISO639_2_BIBL, Some("srp")),
        ("aa", AV_LANG_ISO639_2_BIBL, Some("aar")),
        ("xx", AV_LANG_ISO639_2_BIBL, None),
        ("", AV_LANG_ISO639_2_BIBL, None),
        // Exact, case-sensitive strcmp() matching.
        ("EN", AV_LANG_ISO639_1, None),
        ("eng ", AV_LANG_ISO639_2_BIBL, None),
        // Out-of-range target.
        ("eng", 3, None),
    ];
    for &(lang, target, expected) in cases {
        assert_eq!(
            ff_convert_lang_to(lang, target),
            expected,
            "ff_convert_lang_to({lang:?}, {target})"
        );
    }
}
