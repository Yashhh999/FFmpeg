//! Oracle batch 2 for the `libavutil/bprint.c`, `dict.c`, `log.c` and
//! `channel_layout.c` ports (release/9.1), differential against system
//! ffmpeg 9.1 (9.1-full_build-www.gyan.dev) where the CLI exposes the value,
//! plus known-answer vectors derived from the C sources (and the upstream
//! `libavutil/tests/{bprint,dict,channel_layout,log}.c` programs).
//!
//! CLI oracles used:
//! * `ffmpeg -layouts` - the `channel_names[]` and `channel_layout_map[]`
//!   tables verbatim.
//! * `ffmpeg -f lavfi -i anullsrc=channel_layout=<str>` - parses with
//!   `av_channel_layout_from_string()` and prints the result of
//!   `av_channel_layout_describe()` in the stream banner.
//! * `ffmpeg -loglevel level+<lvl>` - the `[<level>]` prefixes come from
//!   `av_log_format_line2()` + `get_level_str()`.
//! * `ffmpeg ... -f ffmetadata -` - `key=value` lines escaped with
//!   `av_bprint_escape()`; parsed back with `av_dict_parse_string()`.

use rustmpeg_util::avstring::AVEscapeMode;
use rustmpeg_util::bprint::*;
use rustmpeg_util::frame::*;
use rustmpeg_util::log::*;
use rustmpeg_util::opt::*;
use rustmpeg_util::parseutils::Tm;

use std::process::Command;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Locate the system ffmpeg oracle.
///
/// The workspace's own `target/debug/ffmpeg.exe` (the Rust port) can appear on
/// the test process' PATH, so candidates are probed and the first one whose
/// `-version` does not say "rustmpeg" wins. `ORACLE_FFMPEG` overrides.
fn oracle_ffmpeg() -> std::path::PathBuf {
    use std::sync::OnceLock;
    static ORACLE: OnceLock<std::path::PathBuf> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
                return p.into();
            }
            let exe = if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            };
            let path = std::env::var_os("PATH").unwrap_or_default();
            for dir in std::env::split_paths(&path) {
                let candidate = dir.join(exe);
                if !candidate.is_file() {
                    continue;
                }
                if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                    let text = String::from_utf8_lossy(&out.stdout);
                    if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                        return candidate;
                    }
                }
            }
            panic!("no system ffmpeg 9.1 oracle found on PATH (set ORACLE_FFMPEG)");
        })
        .clone()
}

fn ffmpeg_output(args: &[&str]) -> String {
    let out = Command::new(oracle_ffmpeg())
        .args(args)
        .output()
        .expect("spawn oracle ffmpeg");
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    s
}

/// The `AVERROR(EINVAL)` value used by the C code.
const EINVAL: i32 = -22;
/// The `AVERROR(ENOSYS)` value used by the C code.
const ENOSYS: i32 = -38;

// ---------------------------------------------------------------------------
// bprint.c
// ---------------------------------------------------------------------------

/// `bprint_pascal()` from `libavutil/tests/bprint.c`.
fn pascal(b: &mut AVBPrint, size: u32) {
    let mut p = [0u32; 42];
    p[0] = 1;
    b.av_bprintf(format_args!("{:8}\n", 1));
    for i in 1..=size {
        p[i as usize] = 1;
        for j in (1..i).rev() {
            p[j as usize] += p[(j - 1) as usize];
        }
        for j in 0..=i {
            b.av_bprintf(format_args!("{:8}", p[j as usize]));
        }
        b.av_bprintf(format_args!("\n"));
    }
}

#[test]
fn bprint_limits_match_upstream_test() {
    // Expected lengths from the C test: Pascal(5) = 174 bytes,
    // Pascal(25) = 2834 bytes.
    let mut b = AVBPrint::default();

    b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    pascal(&mut b, 5);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (174, 174));
    assert!(b.av_bprint_is_complete());

    b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    pascal(&mut b, 25);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (2834, 2834));

    b.av_bprint_init(0, 2048);
    pascal(&mut b, 25);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (2047, 2834));
    assert!(!b.av_bprint_is_complete());

    b.av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
    pascal(&mut b, 5);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (174, 174));

    b.av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
    pascal(&mut b, 25);
    // The automatic storage is sizeof(AVBPrint) - 20 = 1004 bytes.
    assert_eq!(AV_BPRINT_AUTOMATIC_SIZE, 1004);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (1003, 2834));

    b.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
    pascal(&mut b, 25);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (0, 2834));

    b.av_bprint_init_for_buffer(256);
    pascal(&mut b, 25);
    assert_eq!((b.as_bytes().len() as u32, b.len()), (255, 2834));
}

#[test]
fn bprint_finalize_and_clear() {
    let mut b = AVBPrint::default();
    b.av_bprint_init(0, 8);
    b.av_bprint_append_data(b"0123456789");
    assert_eq!(b.len(), 10);
    let mut out = None;
    assert_eq!(b.av_bprint_finalize(Some(&mut out)), 0);
    assert_eq!(out.as_deref(), Some(&b"0123456"[..]));
    assert_eq!(b.size(), 8);

    let mut b = AVBPrint::default();
    b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    b.av_bprint_append_data(b"hello");
    let size_before = b.size();
    let (mem, actual) = b.av_bprint_get_buffer(4);
    assert_eq!(actual, size_before - 5);
    assert_eq!(mem.len(), actual as usize);
    mem[..5].copy_from_slice(b"world");
    b.av_bprint_clear();
    assert_eq!((b.len(), b.as_bytes()), (0, &b""[..]));
    // after clear the buffer keeps its allocation
    assert!(b.size() >= 8);
}

#[test]
fn bprint_escape_known_answers() {
    // Same vectors as av_bprint_escape()/av_escape() in the C source.
    let esc = |src: &str, special: Option<&str>, mode: AVEscapeMode, flags: i32| {
        let mut b = AVBPrint::default();
        b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        b.av_bprint_escape(src, special, mode, flags);
        b.to_string_lossy()
    };
    assert_eq!(esc("a b", None, AVEscapeMode::Backslash, 0), "a b");
    assert_eq!(esc(" ab", None, AVEscapeMode::Backslash, 0), "\\ ab");
    assert_eq!(
        esc(
            "a b",
            None,
            AVEscapeMode::Backslash,
            1 /* WHITESPACE */
        ),
        "a\\ b"
    );
    assert_eq!(esc("a'b", None, AVEscapeMode::Quote, 0), "'a'\\''b'");
    assert_eq!(esc("a<b&c", None, AVEscapeMode::Xml, 0), "a&lt;b&amp;c");
    // AUTO selects BACKSLASH
    assert_eq!(
        esc("a", None, AVEscapeMode::Auto, 0),
        esc("a", None, AVEscapeMode::Backslash, 0)
    );
}

#[test]
fn bprint_strftime_known_answers() {
    // libavutil/tests/bprint.c: struct tm testtime = {.tm_year = 100,
    // .tm_mon = 11, .tm_mday = 20} -> 2000-12-20.
    let tm = Tm {
        tm_year: 100,
        tm_mon: 11,
        tm_mday: 20,
        ..Tm::default()
    };
    let mut b = AVBPrint::default();
    b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    b.av_bprint_strftime("%Y-%m-%d", &tm);
    assert_eq!((b.to_string_lossy().as_str(), b.len()), ("2000-12-20", 10));

    // size_max = 8: the string is truncated to 7 bytes but the length is 10.
    let mut b = AVBPrint::default();
    b.av_bprint_init(0, 8);
    b.av_bprint_strftime("%Y-%m-%d", &tm);
    assert_eq!((b.to_string_lossy().as_str(), b.len()), ("2000-12", 10));
}

// ---------------------------------------------------------------------------
// dict.c
// ---------------------------------------------------------------------------

#[test]
fn dict_set_get_overwrite_append() {
    // libavutil/tests/dict.c "Testing av_dict_set()" sequence.
    let mut d: Option<AVDictionary> = None;
    assert_eq!(av_dict_set(&mut d, Some("a"), Some("a"), 0), 0);
    assert_eq!(av_dict_set(&mut d, Some("b"), Some("b"), 0), 0);
    assert_eq!(av_dict_set(&mut d, Some("c"), Some("c"), 0), 0);
    assert_eq!(av_dict_set(&mut d, Some("d"), Some("d"), 0), 0);
    assert_eq!(
        av_dict_set(&mut d, Some("e"), Some("e"), AV_DICT_DONT_OVERWRITE),
        0
    );
    assert_eq!(
        av_dict_set(&mut d, Some("e"), Some("f"), AV_DICT_DONT_OVERWRITE),
        0
    );
    assert_eq!(av_dict_set(&mut d, Some("f"), Some("f"), 0), 0);
    assert_eq!(av_dict_set(&mut d, Some("f"), None, 0), 0); // removes f
    assert_eq!(av_dict_set(&mut d, Some("ff"), Some("f"), 0), 0);
    assert_eq!(
        av_dict_set(&mut d, Some("ff"), Some("f"), AV_DICT_APPEND),
        0
    );
    assert!(
        d.as_ref()
            .unwrap()
            .get("", None, AV_DICT_IGNORE_SUFFIX)
            .is_some()
    );

    let entries: Vec<String> = d
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .map(|e| format!("{} {}", e.key, e.value.as_deref().unwrap_or("")))
        .collect();
    assert_eq!(entries, ["a a", "b b", "c c", "d d", "e e", "ff ff"]);

    // NULL key: the C code returns AVERROR(EINVAL) and never creates a dict.
    let mut n: Option<AVDictionary> = None;
    assert_eq!(av_dict_set(&mut n, None, Some("a"), 0), EINVAL);
    assert_eq!(
        av_dict_set(&mut n, None, None, AV_DICT_DONT_STRDUP_KEY),
        EINVAL
    );
    assert_eq!(av_dict_count(n.as_ref()), 0);
    assert!(n.is_none());
}

#[test]
fn dict_set_int_and_existing_entry_key() {
    // libavutil/tests/dict.c "Testing av_dict_set_int()".
    let mut d: Option<AVDictionary> = None;
    av_dict_set_int(&mut d, Some("1"), 1, AV_DICT_DONT_STRDUP_VAL);
    av_dict_set_int(&mut d, Some("2"), 2, AV_DICT_DONT_STRDUP_KEY);
    av_dict_set_int(
        &mut d,
        Some("3"),
        3,
        AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL,
    );
    av_dict_set_int(&mut d, Some("4"), 4, 0);
    av_dict_set_int(&mut d, Some("5"), 5, AV_DICT_DONT_OVERWRITE);
    av_dict_set_int(&mut d, Some("5"), 6, AV_DICT_DONT_OVERWRITE);
    av_dict_set_int(&mut d, Some("12"), 1, 0);
    av_dict_set_int(&mut d, Some("12"), 2, AV_DICT_APPEND);
    let entries: Vec<String> = d
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .map(|e| format!("{} {}", e.key, e.value.as_deref().unwrap_or("")))
        .collect();
    assert_eq!(entries, ["1 1", "2 2", "3 3", "4 4", "5 5", "12 12"]);

    // Passing an existing entry's key/value back into av_dict_set().
    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("key"), Some("old"), 0);
    let key = d.as_ref().unwrap().get("key", None, 0).unwrap().key.clone();
    av_dict_set(&mut d, Some(&key), Some("new val OK"), 0);
    assert_eq!(
        d.as_ref()
            .unwrap()
            .get("key", None, 0)
            .unwrap()
            .value
            .as_deref(),
        Some("new val OK")
    );
    let value = d
        .as_ref()
        .unwrap()
        .get("key", None, 0)
        .unwrap()
        .value
        .clone();
    av_dict_set(&mut d, Some(&key), value.as_deref(), 0);
    assert_eq!(
        d.as_ref()
            .unwrap()
            .get("key", None, 0)
            .unwrap()
            .value
            .as_deref(),
        Some("new val OK")
    );
}

#[test]
fn dict_multikey_dedup_and_copy() {
    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("k"), Some("v1"), AV_DICT_MULTIKEY);
    av_dict_set(&mut d, Some("k"), Some("v2"), AV_DICT_MULTIKEY);
    // DEDUP finds the identical pair and does not insert a third entry.
    av_dict_set(
        &mut d,
        Some("k"),
        Some("v2"),
        AV_DICT_MULTIKEY | AV_DICT_DEDUP,
    );
    assert_eq!(av_dict_count(d.as_ref()), 2);

    // av_dict_copy() without MULTIKEY collapses the duplicate keys through
    // av_dict_set() (the fast path is disabled by duplicate_keys).
    let mut c: Option<AVDictionary> = None;
    assert_eq!(av_dict_copy(&mut c, d.as_ref(), 0), 0);
    let entries: Vec<(&str, Option<&str>)> = c
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .map(|e| (e.key.as_str(), e.value.as_deref()))
        .collect();
    assert_eq!(entries, [("k", Some("v2"))]);
    // Copy onto a non-empty destination also goes through av_dict_set().
    assert_eq!(av_dict_copy(&mut c, d.as_ref(), AV_DICT_IGNORE_SUFFIX), 0);
    assert_eq!(av_dict_count(c.as_ref()), 1);
    av_dict_free(&mut c);
    assert!(c.is_none());
}

#[test]
fn dict_serialize_parse_roundtrip() {
    // libavutil/tests/dict.c: keys/values containing the separators.
    let mut d: Option<AVDictionary> = None;
    for (k, v) in [
        ("aaa", "aaa"),
        ("b,b", "bbb"),
        ("c=c", "ccc"),
        ("ddd", "d,d"),
        ("eee", "e=e"),
        ("f,f", "f=f"),
        ("g=g", "g,g"),
    ] {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    let s = av_dict_get_string(d.as_ref(), '=', ',').unwrap();
    assert_eq!(
        s,
        "aaa=aaa,b\\,b=bbb,c\\=c=ccc,ddd=d\\,d,eee=e\\=e,f\\,f=f\\=f,g\\=g=g\\,g"
    );
    let mut p: Option<AVDictionary> = None;
    assert_eq!(av_dict_parse_string(&mut p, Some(&s), "=", ",", 0), 0);
    assert_eq!(p, d);

    // Every legal separator pair round-trips, including the quoted ones from
    // the C test (values/keys contain \, =, ' and ").
    let mut q: Option<AVDictionary> = None;
    for (k, v) in [
        ("aaa", "aaa"),
        ("bbb", "bbb"),
        ("ccc", "ccc"),
        ("\\,='\"", "\\,='\""),
    ] {
        av_dict_set(&mut q, Some(k), Some(v), 0);
    }
    for (pair, val) in [
        ('"', '='),
        ('\'', '='),
        (',', '"'),
        (',', '\''),
        ('\'', '"'),
        ('"', '\''),
    ] {
        let s = av_dict_get_string(q.as_ref(), val, pair).unwrap();
        let mut r: Option<AVDictionary> = None;
        let ret = av_dict_parse_string(&mut r, Some(&s), &val.to_string(), &pair.to_string(), 0);
        assert_eq!(ret, 0, "pair {pair:?} val {val:?}: {s}");
        assert_eq!(r, q, "pair {pair:?} val {val:?}");
    }

    // Invalid separators (from the C source).
    assert_eq!(av_dict_get_string(d.as_ref(), '\0', ','), Err(EINVAL));
    assert_eq!(av_dict_get_string(d.as_ref(), '=', '='), Err(EINVAL));
    assert_eq!(av_dict_get_string(d.as_ref(), '\\', ','), Err(EINVAL));
    // "bad" has no separator -> EINVAL.
    let mut bad: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_parse_string(&mut bad, Some("bad"), "=", ":", 0),
        EINVAL
    );
}

#[test]
fn dict_metadata_cli() {
    // ffmpeg escapes dictionary values with av_bprint_escape() when writing
    // the ffmetadata muxer output; parse it back with our dict code.
    let out = ffmpeg_output(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "anullsrc",
        "-t",
        "0.01",
        "-metadata",
        "artist=Some One",
        "-metadata",
        "title=a=b:c",
        "-metadata",
        "comment=x,y=z",
        "-f",
        "ffmetadata",
        "-",
    ]);
    assert!(out.contains(";FFMETADATA1"), "{out}");
    let mut d: Option<AVDictionary> = None;
    for line in out.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with(';') || line.starts_with("encoder=") {
            continue;
        }
        assert_eq!(
            av_dict_parse_string(&mut d, Some(line), "=", "\n", 0),
            0,
            "line {line:?}"
        );
    }
    let get = |k: &str| {
        d.as_ref()
            .unwrap()
            .get(k, None, 0)
            .unwrap()
            .value
            .clone()
            .unwrap()
    };
    assert_eq!(get("artist"), "Some One");
    assert_eq!(get("title"), "a=b:c");
    assert_eq!(get("comment"), "x,y=z");
}

// ---------------------------------------------------------------------------
// channel_layout.c
// ---------------------------------------------------------------------------

/// One `NAME  rest-of-line` row of `ffmpeg -layouts`.
type LayoutRow = (String, String);

/// Parse `ffmpeg -layouts` into (channel rows, layout rows).
fn ffmpeg_layouts() -> (Vec<LayoutRow>, Vec<LayoutRow>) {
    let out = ffmpeg_output(&["-hide_banner", "-layouts"]);
    let mut channels = Vec::new();
    let mut layouts = Vec::new();
    let mut section = 0;
    for line in out.lines() {
        let line = line.trim_end();
        if line.starts_with("Individual channels:") {
            section = 1;
            continue;
        }
        if line.starts_with("Standard channel layouts:") {
            section = 2;
            continue;
        }
        if line.is_empty() || line.starts_with("NAME") {
            continue;
        }
        let mut it = line.split_whitespace();
        let Some(name) = it.next() else { continue };
        let rest = it.collect::<Vec<_>>().join(" ");
        match section {
            1 => channels.push((name.to_string(), rest)),
            2 => layouts.push((name.to_string(), rest)),
            _ => {}
        }
    }
    (channels, layouts)
}

#[test]
fn channel_names_and_layouts_cli() {
    let (channels, layouts) = ffmpeg_layouts();
    assert!(channels.len() >= 30, "{}", channels.len());
    assert!(layouts.len() >= 40, "{}", layouts.len());

    // channel_names[]: name, description and av_channel_from_string().
    for (name, descr) in &channels {
        let id = av_channel_from_string(name);
        assert_ne!(id, AV_CHAN_NONE, "{name}");
        assert_eq!(AVChannelLayout::channel_name(id), *name);
        let mut buf = [0xAAu8; 16];
        let n = av_channel_name(Some(&mut buf), id);
        assert_eq!(n as usize, name.len() + 1, "{name}");
        assert_eq!(&buf[..name.len()], name.as_bytes());
        let mut buf = [0xAAu8; 32];
        let n = av_channel_description(Some(&mut buf), id);
        assert_eq!(n as usize, descr.len() + 1, "{name}");
        assert_eq!(&buf[..descr.len()], descr.as_bytes());
    }

    // channel_layout_map[]: name <-> mask <-> decomposition, in table order.
    let mut opaque = 0usize;
    let mut iterated = Vec::new();
    while let Some(layout) = AVChannelLayout::standard(&mut opaque) {
        iterated.push(layout.describe());
    }
    let names: Vec<String> = layouts.iter().map(|(n, _)| n.clone()).collect();
    assert_eq!(iterated, names);

    for (name, decomposition) in &layouts {
        let layout = AVChannelLayout::from_string(name).expect(name);
        assert_eq!(&layout.describe(), name);
        let channel_list = (0..layout.nb_channels.max(0) as u32)
            .map(|i| AVChannelLayout::channel_name(layout.channel_from_index(i)))
            .collect::<Vec<_>>()
            .join("+");
        assert_eq!(&channel_list, decomposition, "{name}");
    }
}

#[test]
fn channel_layout_parse_describe_cli() {
    // ffmpeg -f lavfi -i anullsrc=channel_layout=<str> -t 0.02 -f null -
    // prints av_channel_layout_describe() of the parsed layout in the stream
    // banner. ("6 channels"/"6C" parse to UNSPEC and are canonicalized by the
    // audio pipeline afterwards, so they are checked separately below.)
    let cases = [
        "stereo",
        "2 channels (FR+FL)",
        "FL+FR+FC+BL+BR+LFE",
        "FL+UNK+USR20",
        "ambisonic 1+FR+FL",
        "ambisonic 2+FC@Foo",
        "FL@Foo+FR@Bar",
        "FR+FL@Foo+USR63@Foo",
        "6c",
        "hexagonal",
        "22.2",
        "3.0(back)",
        "ambisonic 1",
        "ambisonic 2+stereo",
    ];
    for case in cases {
        let out = ffmpeg_output(&[
            "-hide_banner",
            "-f",
            "lavfi",
            "-i",
            &format!("anullsrc=channel_layout={case}:sample_rate=8000"),
            "-t",
            "0.02",
            "-f",
            "null",
            "-",
        ]);
        // "Stream #0:0: Audio: pcm_u8, 8000 Hz, <layout>, u8, ..."
        let descriptions: Vec<&str> = out
            .lines()
            .filter(|l| l.contains(" Hz, "))
            .filter_map(|l| {
                let after = l.split_once(" Hz, ")?.1;
                after.split(',').next()
            })
            .collect();
        assert!(!descriptions.is_empty(), "{case}: {out}");
        let layout = AVChannelLayout::from_string(case).expect(case);
        assert_eq!(layout.describe().as_str(), descriptions[0], "{case}");
        assert!(descriptions.iter().all(|d| *d == descriptions[0]), "{case}");
    }

    // UNSPEC layouts: av_channel_layout_from_string() keeps the channel count
    // unordered (the CLI defaults 6 channels to 5.1 downstream).
    let unspec = AVChannelLayout::from_string("6 channels").unwrap();
    assert_eq!(unspec.order, AV_CHANNEL_ORDER_UNSPEC);
    assert_eq!(unspec.describe(), "6 channels");
    let unspec = AVChannelLayout::from_string("6C").unwrap();
    assert_eq!(unspec.order, AV_CHANNEL_ORDER_UNSPEC);
    assert_eq!(unspec.describe(), "6 channels");
}

#[test]
fn strtoull_and_large_masks() {
    // strtoull must not go through the host `long` (32-bit on Windows).
    assert_eq!(c_strtoull("0x1F80003FFFF", 0), (0x1F80003FFFF, 13));
    assert_eq!(c_strtoull_checked("0xFFFFFFFFFFFFFFFF", 0), (u64::MAX, 18, false));
    assert_eq!(c_strtoull_checked("0x10000000000000000", 0), (u64::MAX, 19, true));
    assert_eq!(c_strtoull_checked("-1", 0), (u64::MAX, 2, false));
    assert_eq!(c_strtoull_checked("123abc", 10), (123, 3, false));
    assert_eq!(c_strtoull_checked("abc", 10), (0, 0, false));

    // Masks above INT_MAX still round-trip through from_string/describe.
    let binaural = AVChannelLayout::from_string("0x6000000000000000").unwrap();
    assert_eq!(binaural.mask, 0x6000_0000_0000_0000);
    assert_eq!(binaural.describe(), "binaural");
    let big = AVChannelLayout::from_string("0x1F80003FFFF").unwrap();
    assert_eq!(big.describe(), "22.2");
    // Overflowing mask -> strtoull sets ERANGE, so the C code falls through.
    assert_eq!(AVChannelLayout::from_string("0x10000000000000000"), Err(EINVAL));
}

#[test]
fn channel_layout_index_and_subset_known_answers() {
    let stereo = AVChannelLayout::from_string("stereo").unwrap();
    assert_eq!(stereo.index_from_channel(0), 0); // FL
    assert_eq!(stereo.index_from_channel(1), 1); // FR
    assert_eq!(stereo.index_from_channel(2), EINVAL); // FC
    assert_eq!(stereo.index_from_channel(AV_CHAN_NONE), EINVAL);
    assert_eq!(stereo.index_from_string("FL"), 0);
    assert_eq!(stereo.index_from_string("FR"), 1);
    assert_eq!(stereo.index_from_string("BC"), EINVAL);
    assert_eq!(stereo.channel_from_string("FR"), 1);
    assert_eq!(stereo.channel_from_string("nope"), AV_CHAN_NONE);
    assert_eq!(stereo.subset(3), 3);
    assert_eq!(stereo.subset(1), 1);
    assert_eq!(stereo.subset(0x100), 0);

    // Custom layout with names: matching is by name (and optional id).
    let custom = AVChannelLayout::from_string("FR+FL@Foo+USR63@Foo").unwrap();
    assert_eq!(custom.order, AV_CHANNEL_ORDER_CUSTOM);
    assert_eq!(custom.index_from_channel(1), 0); // FR
    assert_eq!(custom.index_from_channel(0), 1); // FL
    assert_eq!(custom.index_from_channel(63), 2); // USR63
    assert_eq!(custom.index_from_channel(8), EINVAL); // BC
    assert_eq!(custom.index_from_string("FR"), 0);
    // ch=FR but the only "Foo"-named entries are FL and USR63 -> no match,
    // then "FR@Foo" is not a channel name -> EINVAL (the C fallthrough).
    assert_eq!(custom.index_from_string("FR@Foo"), EINVAL);
    assert_eq!(custom.index_from_string("FL@Foo"), 1);
    assert_eq!(custom.index_from_string("USR63@Foo"), 2);
    assert_eq!(custom.index_from_string("@Foo"), 1); // first entry named "Foo"
    assert_eq!(custom.index_from_string("Foo"), EINVAL);
    assert_eq!(custom.channel_from_string("FL@Foo"), 0);
    assert_eq!(custom.subset(3), 3); // FL+FR present
    assert_eq!(custom.subset(1u64 << 63), 1u64 << 63); // USR63 present

    // Ambisonic + extra channels.
    let ambi = AVChannelLayout::from_string("ambisonic 2+stereo").unwrap();
    assert_eq!(ambi.order, AV_CHANNEL_ORDER_AMBISONIC);
    assert_eq!(ambi.nb_channels, 11);
    assert_eq!(ambi.mask, 3);
    assert_eq!(ambi.index_from_channel(AV_CHAN_AMBISONIC_BASE), 0);
    assert_eq!(ambi.index_from_channel(AV_CHAN_AMBISONIC_BASE + 8), 8);
    assert_eq!(ambi.index_from_channel(0), 9); // FL
    assert_eq!(ambi.index_from_channel(1), 10); // FR
    assert_eq!(ambi.index_from_channel(AV_CHAN_AMBISONIC_BASE + 9), EINVAL);
    assert_eq!(ambi.channel_from_index(9), 0);
    assert_eq!(ambi.channel_from_index(10), 1);
    assert_eq!(ambi.subset(3), 3);
}

#[test]
fn channel_layout_retype_known_answers() {
    // NATIVE -> CUSTOM -> NATIVE.
    let mut layout = AVChannelLayout::from_string("stereo").unwrap();
    assert_eq!(layout.retype(AV_CHANNEL_ORDER_CUSTOM, 0), 0);
    assert_eq!(layout.order, AV_CHANNEL_ORDER_CUSTOM);
    // describe() converts a mask-like custom layout back to its native name.
    assert_eq!(layout.describe(), "stereo");
    assert_eq!(
        layout.retype(
            AV_CHANNEL_ORDER_NATIVE,
            AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS
        ),
        0
    );
    assert_eq!(layout.describe(), "stereo");

    // Named custom layout: lossless conversion is refused, lossy succeeds.
    let mut layout = AVChannelLayout::from_string("FL@Boo").unwrap();
    assert_eq!(
        layout.retype(
            AV_CHANNEL_ORDER_NATIVE,
            AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS
        ),
        ENOSYS
    );
    assert_eq!(layout.order, AV_CHANNEL_ORDER_CUSTOM);
    assert_eq!(layout.retype(AV_CHANNEL_ORDER_NATIVE, 0), 1); // lossy
    assert_eq!(layout.order, AV_CHANNEL_ORDER_NATIVE);
    assert_eq!(layout.mask, 1);
    // mask 1 (FL) has no standard name -> the channel-list fallback.
    assert_eq!(layout.describe(), "1 channels (FL)");

    // UNSPEC only retypes to CUSTOM.
    let mut layout = AVChannelLayout::from_string("2C").unwrap();
    assert_eq!(layout.retype(AV_CHANNEL_ORDER_NATIVE, 0), ENOSYS);
    assert_eq!(layout.retype(AV_CHANNEL_ORDER_CUSTOM, 0), 0);
    assert_eq!(layout.map.len(), 2);
    assert!(layout.map.iter().all(|c| c.id == AV_CHAN_UNKNOWN));
    // All-unknown, unnamed map -> UNSPEC without loss.
    assert_eq!(
        layout.retype(
            AV_CHANNEL_ORDER_UNSPEC,
            AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS
        ),
        0
    );
    assert_eq!(layout.order, AV_CHANNEL_ORDER_UNSPEC);

    // Ambisonic round-trip through CUSTOM.
    let mut layout = AVChannelLayout::from_string("ambisonic 2+stereo").unwrap();
    assert_eq!(layout.retype(AV_CHANNEL_ORDER_CUSTOM, 0), 0);
    assert_eq!(layout.describe(), "ambisonic 2+stereo");
    assert_eq!(
        layout.retype(
            AV_CHANNEL_ORDER_AMBISONIC,
            AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS
        ),
        0
    );
    assert_eq!(layout.order, AV_CHANNEL_ORDER_AMBISONIC);
    assert_eq!(layout.describe(), "ambisonic 2+stereo");

    // Invalid target order / invalid layout.
    let mut layout = AVChannelLayout::from_string("stereo").unwrap();
    assert_eq!(layout.retype(99, 0), EINVAL);
    let mut invalid = AVChannelLayout {
        order: AV_CHANNEL_ORDER_NATIVE,
        nb_channels: 3,
        mask: 3,
        map: Vec::new(),
    };
    assert_eq!(invalid.retype(AV_CHANNEL_ORDER_CUSTOM, 0), EINVAL);
}

#[test]
fn channel_name_description_known_answers() {
    assert_eq!(AVChannelLayout::channel_name(0), "FL");
    assert_eq!(AVChannelLayout::channel_name(AV_CHAN_NONE), "NONE");
    assert_eq!(AVChannelLayout::channel_name(AV_CHAN_UNKNOWN), "UNK");
    assert_eq!(AVChannelLayout::channel_name(AV_CHAN_UNUSED), "UNSD");
    assert_eq!(AVChannelLayout::channel_name(18), "USR18"); // hole in the table
    assert_eq!(AVChannelLayout::channel_name(45), "USR45");
    assert_eq!(AVChannelLayout::channel_name(63), "USR63");
    assert_eq!(AVChannelLayout::channel_name(-2), "USR-2");
    assert_eq!(
        AVChannelLayout::channel_name(AV_CHAN_AMBISONIC_BASE),
        "AMBI0"
    );
    assert_eq!(
        AVChannelLayout::channel_name(AV_CHAN_AMBISONIC_END),
        "AMBI1023"
    );

    // av_channel_name() buffer semantics: needed size is always len + 1.
    let mut buf = [0xAAu8; 4];
    assert_eq!(av_channel_name(Some(&mut buf), 0), 3);
    assert_eq!(&buf, b"FL\0\xAA");
    let mut one = [0xAAu8; 1];
    assert_eq!(av_channel_name(Some(&mut one), 0), 3);
    assert_eq!(&one, b"\0");
    assert_eq!(av_channel_name(None, 0), 3);

    let mut buf = [0xAAu8; 12];
    assert_eq!(av_channel_description(Some(&mut buf), 0), 11);
    assert_eq!(&buf[..11], b"front left\0");

    // av_channel_from_string(): strtol base 0 for AMBI/USR.
    assert_eq!(av_channel_from_string("FL"), 0);
    assert_eq!(av_channel_from_string("UNK"), AV_CHAN_UNKNOWN);
    assert_eq!(av_channel_from_string("UNSD"), AV_CHAN_UNUSED);
    assert_eq!(av_channel_from_string("AMBI0"), AV_CHAN_AMBISONIC_BASE);
    assert_eq!(av_channel_from_string("AMBI"), AV_CHAN_AMBISONIC_BASE);
    assert_eq!(av_channel_from_string("AMBI1023"), AV_CHAN_AMBISONIC_END);
    assert_eq!(av_channel_from_string("AMBI1024"), AV_CHAN_NONE);
    assert_eq!(av_channel_from_string("USR63"), 63);
    assert_eq!(av_channel_from_string("USR0x10"), 16);
    assert_eq!(av_channel_from_string("USR63x"), AV_CHAN_NONE);
    assert_eq!(av_channel_from_string("Dummy"), AV_CHAN_NONE);
    assert_eq!(av_channel_from_string("NONE"), AV_CHAN_NONE);
}

// ---------------------------------------------------------------------------
// log.c
// ---------------------------------------------------------------------------

static LOG_LOCK: Mutex<()> = Mutex::new(());

fn named_item(_obj: &OptObject) -> String {
    "MyObj".to_string()
}

#[test]
fn log_format_line_known_answers() {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let orig_flags = av_log_get_flags();
    av_log_set_flags(AV_LOG_PRINT_LEVEL);

    let mut class = AVClass::new("TestCtx");
    class.item_name = Some(named_item);
    let obj = OptObject::new(Arc::new(class));

    let mut pp = 1;
    let mut buf = [0u8; 128];
    let n = av_log_format_line2(Some(&obj), AV_LOG_INFO, "message", Some(&mut buf), &mut pp);
    let line = std::str::from_utf8(&buf[..n as usize]).unwrap();
    assert!(line.starts_with("[MyObj @ 0x"), "{line}");
    assert!(line.ends_with(" [info] message"), "{line}");
    assert_eq!(pp, 0); // no trailing newline

    pp = 1; // the previous line left print_prefix at 0
    let n = av_log_format_line2(
        Some(&obj),
        AV_LOG_WARNING,
        "next\n",
        Some(&mut buf),
        &mut pp,
    );
    let line = std::str::from_utf8(&buf[..n as usize]).unwrap();
    assert!(line.ends_with(" [warning] next\n"), "{line}");
    assert_eq!(pp, 1);

    // snprintf truncation semantics (libavutil/tests/log.c).
    av_log_set_flags(0);
    let mut pp = 1;
    assert_eq!(
        av_log_format_line2(None, AV_LOG_INFO, "foo", None, &mut pp),
        3
    );
    let mut small = [0xAAu8; 2];
    assert_eq!(
        av_log_format_line2(None, AV_LOG_INFO, "foo", Some(&mut small), &mut pp),
        3
    );
    assert_eq!(&small, b"f\0");
    let mut big = [0xAAu8; 4];
    assert_eq!(
        av_log_format_line2(None, AV_LOG_INFO, "foo", Some(&mut big), &mut pp),
        3
    );
    assert_eq!(&big, b"foo\0");
    av_log_set_flags(orig_flags);
}

static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

fn capture_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    CAPTURE.lock().unwrap().push((level, msg.to_string()));
}

#[test]
fn log_callback_and_once() {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    CAPTURE.lock().unwrap().clear();
    av_log_set_callback(Some(capture_callback));
    let mut state = 0;
    av_log_once(None, AV_LOG_WARNING, AV_LOG_DEBUG, &mut state, "one");
    av_log_once(None, AV_LOG_WARNING, AV_LOG_DEBUG, &mut state, "two");
    assert_eq!(state, 1);
    assert_eq!(
        *CAPTURE.lock().unwrap(),
        vec![
            (AV_LOG_WARNING, "one".to_string()),
            (AV_LOG_DEBUG, "two".to_string())
        ]
    );
    av_log_set_callback(Some(av_log_default_callback));
}

#[test]
fn log_levels_cli() {
    // ffmpeg -loglevel level+debug ... prints "[debug]"/"[info]" prefixes from
    // get_level_str(); every observed name must be one of our level strings.
    let known: Vec<&str> = [
        AV_LOG_QUIET,
        AV_LOG_PANIC,
        AV_LOG_FATAL,
        AV_LOG_ERROR,
        AV_LOG_WARNING,
        AV_LOG_INFO,
        AV_LOG_VERBOSE,
        AV_LOG_DEBUG,
        AV_LOG_TRACE,
    ]
    .iter()
    .map(|l| get_level_str(*l))
    .collect();

    let out = ffmpeg_output(&[
        "-hide_banner",
        "-loglevel",
        "level+debug",
        "-f",
        "lavfi",
        "-i",
        "testsrc=d=0.04",
        "-f",
        "null",
        "-",
    ]);
    let mut seen: Vec<String> = Vec::new();
    for line in out.lines() {
        let Some(rest) = line.trim_start().strip_prefix('[') else {
            continue;
        };
        let Some((name, _)) = rest.split_once(']') else {
            continue;
        };
        if known.contains(&name) && !seen.iter().any(|s| s == name) {
            seen.push(name.to_string());
        }
    }
    assert!(seen.iter().any(|s| s == "debug"), "{seen:?}");
    assert!(seen.iter().any(|s| s == "info"), "{seen:?}");

    let out = ffmpeg_output(&[
        "-hide_banner",
        "-loglevel",
        "level+error",
        "-i",
        "definitely-not-a-file.xyz",
    ]);
    for line in out.lines() {
        let Some(rest) = line.trim_start().strip_prefix('[') else {
            continue;
        };
        let Some((name, _)) = rest.split_once(']') else {
            continue;
        };
        if known.contains(&name) {
            assert!(
                ["error", "fatal", "panic"].contains(&name),
                "unexpected level {name}"
            );
        }
    }
    assert!(out.contains("[error]"), "{out}");
}

#[test]
fn log_sanitize_and_category() {
    // sanitize() replaces control characters but keeps CR/LF/TAB and text.
    let mut line = b"a\x01b\x08c\x0ed\x1fe\x7ff\0tail".to_vec();
    sanitize(&mut line);
    assert_eq!(&line, b"a?b\x08c?d?e\x7ff\0tail");
}
