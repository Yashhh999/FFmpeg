//! Oracle tests for the second wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `seek.c`, `options.c` (+ `options_table.h`) and
//! `protocols.c`.
//!
//! Every expected value is traced from the release/9.1 C control flow; the
//! `oracle_cli_*` tests additionally observe the installed FFmpeg 9.1 when it
//! is on PATH (`ffmpeg -h full`, `ffmpeg -version`).

use std::process::Command;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::demux::RELATIVE_TS_BASE;
use rustmpeg_format_core::options::{
    AVFormatContextOptFields, av_disposition_from_string, av_disposition_to_string,
    avformat_alloc_context, avformat_get_class, avformat_options, format_to_name, get_category,
    stream_options,
};
use rustmpeg_format_core::protocols::{avio_enum_protocols, ffurl_get_protocols};
use rustmpeg_format_core::seek::{
    AVINDEX_DISCARD_FRAME, AVINDEX_KEYFRAME, AVIndexEntry, SeekCaps, SeekContext, SeekFormat,
    SeekIo, SeekStream, av_add_index_entry, av_find_default_stream_index,
    av_index_search_timestamp, av_seek_frame, avformat_flush, avformat_index_get_entries_count,
    avformat_index_get_entry, avformat_index_get_entry_from_timestamp, avformat_seek_file,
    avpriv_update_cur_dts, ff_add_index_entry, ff_configure_buffers_for_index, ff_find_last_ts,
    ff_gen_search, ff_index_search_timestamp, ff_reduce_index, ff_rescale_interval,
    ff_seek_frame_binary, seek_frame_byte,
};
use rustmpeg_format_core::url::{FILE_PROTOCOL, MEM_PROTOCOL, UrlProtocolRegistry};

use rustmpeg_util::opt::av_opt_show2;
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

const NOPTS: i64 = AV_NOPTS_VALUE;

// ===========================================================================
// helpers
// ===========================================================================

/// Locate a system tool. Cargo prepends the workspace `target/debug`
/// directory (which contains this project's own `ffmpeg`/`ffprobe` CLI
/// shims) to PATH, so the first match is not the reference implementation:
/// scan PATH and keep the first candidate whose `-version` output is not the
/// rustmpeg build.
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

fn have_ffmpeg() -> bool {
    system_tool("ffmpeg").is_some()
}

/// Run `ffmpeg -h full` and return the named AVOptions section (header line
/// plus option lines), with CRLF normalised to LF.
fn ffmpeg_help_section(name: &str) -> Option<String> {
    let ffmpeg = system_tool("ffmpeg")?;
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-h", "full"])
        .output()
        .ok()?;
    // ffmpeg -h writes to stdout; accept stderr as well for odd builds.
    let text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let text = if text.trim().is_empty() {
        String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n")
    } else {
        text
    };
    let header = format!("{name} AVOptions:");
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().position(|l| *l == header)?;
    let mut end = start + 1;
    while end < lines.len() && lines[end].starts_with(' ') {
        end += 1;
    }
    let mut s = lines[start..end].join("\n");
    s.push('\n');
    Some(s)
}

// ===========================================================================
// options.c / options_table.h
// ===========================================================================

/// The `AVFormatContext AVOptions:` section of `ffmpeg -h full` is rendered
/// by `av_opt_show2()` over this table. Byte-exact oracle.
#[test]
fn oracle_cli_avformat_context_options_help() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not on PATH; skipping CLI oracle");
        return;
    }
    let Some(expected) = ffmpeg_help_section("AVFormatContext") else {
        eprintln!("AVFormatContext section not found; skipping");
        return;
    };
    let obj = avformat_alloc_context();
    let mut ours = String::new();
    // ffmpeg -h full: show_help_children(avformat_get_class(),
    // AV_OPT_FLAG_DECODING_PARAM | AV_OPT_FLAG_ENCODING_PARAM)
    av_opt_show2(&obj, &mut ours, 3, 0);
    if ours != expected {
        let o: Vec<&str> = ours.lines().collect();
        let e: Vec<&str> = expected.lines().collect();
        for i in 0..o.len().max(e.len()) {
            let a = o.get(i).copied().unwrap_or("<missing>");
            let b = e.get(i).copied().unwrap_or("<missing>");
            if a != b {
                panic!("first difference at line {i}:\n ours: {a:?}\n  sys: {b:?}");
            }
        }
    }
    assert_eq!(ours, expected);
}

#[test]
fn options_table_shape() {
    let opts = avformat_options();
    assert_eq!(opts.len(), 73);
    assert_eq!(opts[0].name, "avioflags");
    assert_eq!(opts[opts.len() - 1].name, "recursion_limit");

    // Named-constant units and their member counts.
    let unit_count = |unit: &str| {
        opts.iter()
            .filter(|o| {
                o.unit.as_deref() == Some(unit)
                    && o.type_ == rustmpeg_util::opt::AVOptionType::CONST
            })
            .count()
    };
    assert_eq!(unit_count("avioflags"), 1);
    assert_eq!(unit_count("fflags"), 13);
    assert_eq!(unit_count("fdebug"), 2);
    assert_eq!(unit_count("err_detect"), 8);
    assert_eq!(unit_count("strict"), 5);
    assert_eq!(unit_count("avoid_negative_ts"), 4);
}

#[test]
fn options_aliased_offsets() {
    let opts = avformat_options();
    let off = |name: &str| {
        opts.iter()
            .find(|o| o.name == name)
            .map(|o| o.offset)
            .unwrap()
    };
    // C shares offsetof(AVFormatContext, error_recognition) and
    // offsetof(AVFormatContext, strict_std_compliance).
    assert_eq!(off("f_err_detect"), off("err_detect"));
    assert_eq!(off("f_strict"), off("strict"));
    assert_eq!(
        off("f_err_detect"),
        std::mem::offset_of!(AVFormatContextOptFields, error_recognition)
    );
    assert_eq!(
        off("f_strict"),
        std::mem::offset_of!(AVFormatContextOptFields, strict_std_compliance)
    );
}

#[test]
fn options_defaults() {
    use rustmpeg_util::opt::{AV_OPT_FLAG_DECODING_PARAM, av_opt_get_int};

    let obj = avformat_alloc_context();
    let get = |name: &str| av_opt_get_int(&obj, name, 0).unwrap();

    assert_eq!(get("probesize"), 5_000_000);
    assert_eq!(get("formatprobesize"), 1 << 20);
    assert_eq!(get("packetsize"), 0);
    assert_eq!(get("fflags"), 0x200000); // AVFMT_FLAG_AUTO_BSF
    assert_eq!(get("seek2any"), 0);
    assert_eq!(get("analyzeduration"), 0);
    assert_eq!(get("indexmem"), 1 << 20);
    assert_eq!(get("rtbufsize"), 3_041_280);
    assert_eq!(get("max_delay"), -1);
    assert_eq!(get("start_time_realtime"), NOPTS);
    assert_eq!(get("fpsprobesize"), -1);
    assert_eq!(get("max_interleave_delta"), 10_000_000);
    assert_eq!(get("avoid_negative_ts"), -1);
    assert_eq!(get("max_streams"), 1000);
    assert_eq!(get("max_probe_packets"), 2500);
    assert_eq!(get("recursion_limit"), 10);
    assert_eq!(get("correct_ts_overflow"), 1);
    assert_eq!(get("flush_packets"), -1);
    assert_eq!(get("metadata_header_padding"), -1);
    assert_eq!(get("duration_probesize"), 0);
    assert_eq!(get("skip_estimate_duration_from_pts"), 0);

    // Flags sharing the fflags unit: the option is readable with the same
    // offset as the decoding-only named constant.
    assert_ne!(get("fflags") & i64::from(AVFMT_FLAG_AUTO_BSF_LOCAL), 0);
    let _ = AV_OPT_FLAG_DECODING_PARAM;

    // String default.
    let mut sep: Option<String> = None;
    assert_eq!(
        rustmpeg_util::opt::av_opt_get(&obj, "dump_separator", 0, &mut sep),
        0
    );
    assert_eq!(sep.as_deref(), Some(", "));
}

const AVFMT_FLAG_AUTO_BSF_LOCAL: i32 = rustmpeg_format_core::context::flags::AUTO_BSF;

#[test]
fn options_stream_table() {
    use rustmpeg_format_core::options::disposition as P;
    use rustmpeg_util::opt::{AVOptionType, av_opt_get_int, av_opt_set};

    let opts = stream_options();
    let names: Vec<&str> = opts.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(&names[..3], &["disposition", "default", "dub"]);
    assert_eq!(names[names.len() - 3..], ["nointra", "nokey", "all"]);
    // disposition constants and avdiscard constants share no unit.
    assert!(opts.iter().any(|o| o.name == "discard"
        && o.type_ == AVOptionType::INT
        && o.unit.as_deref() == Some("avdiscard")
        && o.default_val.as_i64() == 0));

    // All disposition constants carry the encoding flag and the upstream
    // 1 << n values.
    let disp_vals: Vec<i64> = opts
        .iter()
        .filter(|o| o.type_ == AVOptionType::CONST && o.unit.as_deref() == Some("disposition"))
        .map(|o| o.default_val.as_i64())
        .collect();
    assert_eq!(
        disp_vals,
        [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
            4096,
            1 << 16,
            1 << 17,
            1 << 18,
            1 << 19,
            1 << 20,
            1 << 21
        ]
    );
    // avdiscard constants.
    let disc_vals: Vec<i64> = opts
        .iter()
        .filter(|o| o.type_ == AVOptionType::CONST && o.unit.as_deref() == Some("avdiscard"))
        .map(|o| o.default_val.as_i64())
        .collect();
    assert_eq!(disc_vals, [-16, 0, 8, 16, 24, 32, 48]);

    let mut obj = rustmpeg_format_core::options::avformat_alloc_stream();
    assert_eq!(av_opt_get_int(&obj, "disposition", 0).unwrap(), 0);
    assert_eq!(av_opt_get_int(&obj, "discard", 0).unwrap(), 0);

    // Named constants resolve through their unit.
    assert_eq!(
        av_opt_set(&mut obj, "disposition", Some("attached_pic+forced"), 0),
        0
    );
    assert_eq!(
        av_opt_get_int(&obj, "disposition", 0).unwrap(),
        i64::from(P::ATTACHED_PIC | P::FORCED)
    );
    assert_eq!(av_opt_set(&mut obj, "discard", Some("nokey"), 0), 0);
    assert_eq!(av_opt_get_int(&obj, "discard", 0).unwrap(), 32);
}

#[test]
fn options_disposition_strings() {
    use rustmpeg_format_core::options::disposition as D;

    let cases = [
        ("default", D::DEFAULT),
        ("dub", D::DUB),
        ("original", D::ORIGINAL),
        ("comment", D::COMMENT),
        ("lyrics", D::LYRICS),
        ("karaoke", D::KARAOKE),
        ("forced", D::FORCED),
        ("hearing_impaired", D::HEARING_IMPAIRED),
        ("visual_impaired", D::VISUAL_IMPAIRED),
        ("clean_effects", D::CLEAN_EFFECTS),
        ("attached_pic", D::ATTACHED_PIC),
        ("timed_thumbnails", D::TIMED_THUMBNAILS),
        ("non_diegetic", D::NON_DIEGETIC),
        ("captions", D::CAPTIONS),
        ("descriptions", D::DESCRIPTIONS),
        ("metadata", D::METADATA),
        ("dependent", D::DEPENDENT),
        ("still_image", D::STILL_IMAGE),
        ("multilayer", D::MULTILAYER),
    ];
    for (name, value) in cases {
        assert_eq!(av_disposition_from_string(name), value, "{name}");
        assert_eq!(
            av_disposition_to_string(value).as_deref(),
            Some(name),
            "{name}"
        );
    }
    // Upstream 9.1 values (avformat.h).
    assert_eq!(D::TIMED_THUMBNAILS, 0x800);
    assert_eq!(D::MULTILAYER, 0x200000);
    assert_eq!(D::NON_DIEGETIC, 0x1000);

    assert_eq!(av_disposition_from_string("bogus"), -22);
    assert_eq!(av_disposition_to_string(0), None);
    assert_eq!(av_disposition_to_string(-1), None);
    // Lowest set bit wins.
    assert_eq!(
        av_disposition_to_string(D::DEFAULT | D::DUB).as_deref(),
        Some("default")
    );
    assert_eq!(
        av_disposition_to_string(D::DUB | D::LYRICS).as_deref(),
        Some("dub")
    );
    // Unknown bit.
    assert_eq!(av_disposition_to_string(1 << 13), None);
}

#[test]
fn options_format_to_name_and_category() {
    use rustmpeg_util::opt::class_category;
    assert_eq!(
        format_to_name(Some("x"), Some("i"), Some("o"), "AVFormatContext"),
        "x"
    );
    assert_eq!(
        format_to_name(None, Some("i"), Some("o"), "AVFormatContext"),
        "i"
    );
    assert_eq!(
        format_to_name(None, None, Some("o"), "AVFormatContext"),
        "o"
    );
    assert_eq!(
        format_to_name(None, None, None, "AVFormatContext"),
        "AVFormatContext"
    );

    assert_eq!(get_category(Some("wav")), class_category::DEMUXER);
    assert_eq!(get_category(None), class_category::MUXER);
    assert_eq!(avformat_get_class().class_name, "AVFormatContext");
}

// ===========================================================================
// protocols.c
// ===========================================================================

fn registry() -> UrlProtocolRegistry {
    UrlProtocolRegistry::with_default_protocols()
}

#[test]
fn protocols_enum() {
    let reg = registry();
    let mut opaque = None;
    assert_eq!(avio_enum_protocols(&mut opaque, false, &reg), Some("file"));
    assert_eq!(opaque, Some(1));
    assert_eq!(avio_enum_protocols(&mut opaque, false, &reg), Some("mem"));
    assert_eq!(opaque, Some(2));
    assert_eq!(avio_enum_protocols(&mut opaque, false, &reg), None);
    assert_eq!(opaque, None);
    // Enumeration restarts after exhaustion.
    assert_eq!(avio_enum_protocols(&mut opaque, false, &reg), Some("file"));

    let mut opaque = None;
    assert_eq!(avio_enum_protocols(&mut opaque, true, &reg), Some("file"));
    assert_eq!(avio_enum_protocols(&mut opaque, true, &reg), Some("mem"));
    assert_eq!(avio_enum_protocols(&mut opaque, true, &reg), None);
}

#[test]
fn protocols_get_filtered() {
    let reg = registry();
    let names = |v: &[&rustmpeg_format_core::url::URLProtocol]| -> Vec<&'static str> {
        v.iter().map(|p| p.name).collect()
    };

    assert_eq!(
        names(&ffurl_get_protocols(None, None, &reg)),
        ["file", "mem"]
    );
    assert_eq!(
        names(&ffurl_get_protocols(Some(""), Some(""), &reg)),
        ["file", "mem"]
    );
    assert_eq!(
        names(&ffurl_get_protocols(Some("file"), None, &reg)),
        ["file"]
    );
    assert_eq!(
        names(&ffurl_get_protocols(None, Some("mem"), &reg)),
        ["file"]
    );
    assert_eq!(
        names(&ffurl_get_protocols(Some("file,mem"), Some("mem"), &reg)),
        ["file"]
    );
    assert_eq!(
        names(&ffurl_get_protocols(Some("bogus"), None, &reg)),
        Vec::<&str>::new()
    );
    // Case-insensitive comma list matching (av_match_name).
    assert_eq!(
        names(&ffurl_get_protocols(Some("FILE"), None, &reg)),
        ["file"]
    );
    let _ = (&FILE_PROTOCOL, &MEM_PROTOCOL);
}

// ===========================================================================
// seek.c
// ===========================================================================

fn idx_entry(pos: i64, ts: i64, flags: i32, size: i32, min_distance: i32) -> AVIndexEntry {
    let mut e = AVIndexEntry {
        pos,
        timestamp: ts,
        flags: 0,
        size: 0,
        min_distance,
    };
    e.set_flags(flags);
    e.set_size(size);
    e
}

#[test]
fn seek_index_search_timestamp() {
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD};

    let entries = [
        idx_entry(0, 0, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(10, 10, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(20, 20, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(30, 30, AVINDEX_KEYFRAME, 0, 0),
    ];
    let n = 4;
    // first entry >= wanted (forward) / last <= wanted (backward)
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 15, AVSEEK_FLAG_ANY),
        2
    );
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 15, AVSEEK_FLAG_ANY | AVSEEK_FLAG_BACKWARD),
        1
    );
    assert_eq!(ff_index_search_timestamp(&entries, n, 20, 0), 2);
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 20, AVSEEK_FLAG_BACKWARD),
        2
    );
    // beyond the end
    assert_eq!(ff_index_search_timestamp(&entries, n, 35, 0), -1);
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 35, AVSEEK_FLAG_BACKWARD),
        3
    );
    // before the start
    assert_eq!(ff_index_search_timestamp(&entries, n, -5, 0), 0);
    assert_eq!(
        ff_index_search_timestamp(&entries, n, -5, AVSEEK_FLAG_BACKWARD),
        -1
    );
    // empty index
    assert_eq!(ff_index_search_timestamp(&[], 0, 0, 0), -1);
    assert_eq!(
        ff_index_search_timestamp(&[], 0, 0, AVSEEK_FLAG_BACKWARD),
        -1
    );
}

#[test]
fn seek_index_search_skips_discard() {
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD};

    // Entry 2 is marked discard-only, entry 3 is a keyframe.
    let entries = [
        idx_entry(0, 0, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(10, 10, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(20, 20, AVINDEX_DISCARD_FRAME, 0, 0),
        idx_entry(30, 30, AVINDEX_KEYFRAME, 0, 0),
    ];
    let n = 4;
    // The discard entry is stepped over for the search but AVSEEK_FLAG_ANY
    // returns it as the found index.
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 20, AVSEEK_FLAG_ANY),
        2
    );
    // Without ANY the keyframe walk moves forward from 2 to 3.
    assert_eq!(ff_index_search_timestamp(&entries, n, 20, 0), 3);
    // Backward walk from the discard entry to the previous keyframe.
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 20, AVSEEK_FLAG_BACKWARD),
        1
    );
    assert_eq!(
        ff_index_search_timestamp(&entries, n, 20, AVSEEK_FLAG_BACKWARD | AVSEEK_FLAG_ANY),
        2
    );
}

#[test]
fn seek_add_index_entry_insert_and_grow() {
    let mut entries: Vec<AVIndexEntry> = Vec::new();
    let mut nb = 0;
    let mut alloc = 0u32;

    assert_eq!(
        ff_add_index_entry(
            &mut entries,
            &mut nb,
            &mut alloc,
            100,
            0,
            10,
            0,
            AVINDEX_KEYFRAME
        ),
        0
    );
    assert_eq!((nb, alloc), (1, 57)); // 24 + 24/16 + 32
    assert_eq!(
        ff_add_index_entry(
            &mut entries,
            &mut nb,
            &mut alloc,
            200,
            10,
            10,
            0,
            AVINDEX_KEYFRAME
        ),
        1
    );
    assert_eq!((nb, alloc), (2, 57)); // 48 <= 57: no realloc
    // insertion in the middle: memmove shifts entries [index, nb) right
    assert_eq!(
        ff_add_index_entry(
            &mut entries,
            &mut nb,
            &mut alloc,
            150,
            5,
            10,
            0,
            AVINDEX_KEYFRAME
        ),
        1
    );
    assert_eq!((nb, alloc), (3, 108)); // 72 + 4 + 32
    let ts: Vec<i64> = entries[..3].iter().map(|e| e.timestamp).collect();
    let pos: Vec<i64> = entries[..3].iter().map(|e| e.pos).collect();
    assert_eq!(ts, [0, 5, 10]);
    assert_eq!(pos, [100, 150, 200]);

    // Same timestamp: a different position overwrites, and a smaller
    // distance does not reduce the stored min_distance.
    assert_eq!(
        ff_add_index_entry(&mut entries, &mut nb, &mut alloc, 250, 10, 10, 5, 0),
        2
    );
    assert_eq!(entries[2].pos, 250);
    assert_eq!(entries[2].min_distance, 5);
    assert_eq!(
        ff_add_index_entry(&mut entries, &mut nb, &mut alloc, 250, 10, 10, 3, 0),
        2
    );
    assert_eq!(entries[2].min_distance, 5);
    assert_eq!(nb, 3);
}

#[test]
fn seek_add_index_entry_bitfields_and_errors() {
    use rustmpeg_format_core::seek::AV_INDEX_ENTRY_SIZE;
    assert_eq!(AV_INDEX_ENTRY_SIZE, 24);

    let mut entries: Vec<AVIndexEntry> = Vec::new();
    let mut nb = 0;
    let mut alloc = 0u32;

    // errors leave the index untouched
    assert_eq!(
        ff_add_index_entry(&mut entries, &mut nb, &mut alloc, 0, NOPTS, 0, 0, 0),
        -22
    );
    assert_eq!(
        ff_add_index_entry(&mut entries, &mut nb, &mut alloc, 0, 0, -1, 0, 0),
        -22
    );
    assert_eq!(
        ff_add_index_entry(&mut entries, &mut nb, &mut alloc, 0, 0, 0x40000000, 0, 0),
        -22
    );
    assert_eq!(nb, 0);

    // size is a signed 30-bit bitfield: 0x3FFFFFFF reads back as -1.
    // flags is a signed 2-bit bitfield: 3 reads back as -1.
    assert_eq!(
        ff_add_index_entry(&mut entries, &mut nb, &mut alloc, 0, 0, 0x3FFFFFFF, 0, 3),
        0
    );
    assert_eq!(entries[0].size, -1);
    assert_eq!(entries[0].flags, -1);
    assert_ne!(entries[0].flags & AVINDEX_KEYFRAME, 0);
    assert_ne!(entries[0].flags & AVINDEX_DISCARD_FRAME, 0);
}

#[test]
fn seek_add_index_entry_relative_and_wrap() {
    use rustmpeg_format_core::seek::ff_wrap_timestamp;

    let mut entries: Vec<AVIndexEntry> = Vec::new();
    let mut nb = 0;
    let mut alloc = 0u32;
    // Relative timestamps are shifted by RELATIVE_TS_BASE before storing.
    assert_eq!(
        ff_add_index_entry(
            &mut entries,
            &mut nb,
            &mut alloc,
            0,
            RELATIVE_TS_BASE + 5,
            0,
            0,
            0
        ),
        0
    );
    assert_eq!(entries[0].timestamp, 5);

    // av_add_index_entry() wraps the timestamp using the stream state.
    let mut st = SeekStream::new(0);
    st.pts_wrap_reference = 0;
    st.pts_wrap_behavior = rustmpeg_format_core::demux::pts_wrap_behavior::ADD_OFFSET;
    st.pts_wrap_bits = 33;
    assert_eq!(ff_wrap_timestamp(&st, -1), -1 + (1i64 << 33));
    assert_eq!(
        av_add_index_entry(&mut st, 42, -1, 7, 0, AVINDEX_KEYFRAME),
        0
    );
    assert_eq!(st.index_entries[0].timestamp, (1i64 << 33) - 1);
    assert_eq!(st.index_entries[0].pos, 42);
    assert_eq!(st.nb_index_entries, 1);
}

#[test]
fn seek_reduce_index() {
    let mut ctx = SeekContext::new();
    ctx.max_index_size = 24 * 4;
    let st = ctx.new_stream();
    for i in 0..4 {
        st.index_entries.push(idx_entry(i, i, 0, 0, 0));
    }
    st.nb_index_entries = 4;
    ff_reduce_index(&mut ctx, 0);
    assert_eq!(ctx.streams[0].nb_index_entries, 2);
    let ts: Vec<i64> = ctx.streams[0].index_entries[..2]
        .iter()
        .map(|e| e.timestamp)
        .collect();
    assert_eq!(ts, [0, 2]);

    // Below the limit nothing changes.
    ctx.streams[0].nb_index_entries = 3;
    ff_reduce_index(&mut ctx, 0);
    assert_eq!(ctx.streams[0].nb_index_entries, 3);
}

#[test]
fn seek_update_cur_dts() {
    let mut ctx = SeekContext::new();
    ctx.new_stream().time_base = AVRational::new(1, 1000);
    ctx.new_stream().time_base = AVRational::new(1, 48000);
    avpriv_update_cur_dts(&mut ctx, 0, 500);
    assert_eq!(ctx.streams[0].cur_dts, 500);
    assert_eq!(ctx.streams[1].cur_dts, 24000);
}

#[test]
fn seek_index_accessors() {
    let mut st = SeekStream::new(0);
    st.index_entries
        .push(idx_entry(10, 1, AVINDEX_KEYFRAME, 0, 0));
    st.index_entries
        .push(idx_entry(20, 2, AVINDEX_KEYFRAME, 0, 0));
    st.nb_index_entries = 2;

    assert_eq!(avformat_index_get_entries_count(&st), 2);
    assert_eq!(avformat_index_get_entry(&st, 0).unwrap().pos, 10);
    assert_eq!(avformat_index_get_entry(&st, 1).unwrap().timestamp, 2);
    assert!(avformat_index_get_entry(&st, -1).is_none());
    assert!(avformat_index_get_entry(&st, 2).is_none());

    let e = avformat_index_get_entry_from_timestamp(&st, 2, 0).unwrap();
    assert_eq!((e.pos, e.timestamp), (20, 2));
    assert!(avformat_index_get_entry_from_timestamp(&st, 3, 0).is_none());
    let e = avformat_index_get_entry_from_timestamp(
        &st,
        3,
        rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
    )
    .unwrap();
    assert_eq!((e.pos, e.timestamp), (20, 2));

    assert_eq!(av_index_search_timestamp(&st, 1, 0), 0);
}

#[test]
fn seek_rescale_interval() {
    use rustmpeg_format_core::context::AV_TIME_BASE_Q;

    let tb_in = AVRational::new(1, 1000);
    let tb_out = AVRational::new(1, 90000);
    let (mut min_ts, mut ts, mut max_ts) = (-1i64, 100i64, 101i64);
    ff_rescale_interval(tb_in, tb_out, &mut min_ts, &mut ts, &mut max_ts);
    assert_eq!((min_ts, ts, max_ts), (-90, 9000, 9090));

    // PASS_MINMAX keeps INT64_MIN/MAX untouched; ts is clamped into the
    // rescaled interval.
    let (mut min_ts, mut ts, mut max_ts) = (NOPTS, 0i64, i64::MAX);
    ff_rescale_interval(
        AV_TIME_BASE_Q,
        AVRational::new(1, 1000),
        &mut min_ts,
        &mut ts,
        &mut max_ts,
    );
    assert_eq!((min_ts, ts, max_ts), (NOPTS, 0, i64::MAX));
}

/// Synthetic demuxer: records every `step` bytes, timestamp `i * ts_step`.
struct LinearFormat {
    records: i64,
    step: i64,
    ts_step: i64,
}

impl SeekFormat for LinearFormat {
    fn read_timestamp(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        _stream_index: i32,
        pos: &mut i64,
        _pos_limit: i64,
    ) -> i64 {
        let p = *pos;
        let i = if p <= 0 {
            0
        } else {
            (p + self.step - 1) / self.step
        };
        if i >= self.records {
            return NOPTS;
        }
        *pos = i * self.step;
        i * self.ts_step
    }
}

fn linear_format() -> LinearFormat {
    LinearFormat {
        records: 10,
        step: 100,
        ts_step: 10,
    }
}

#[test]
fn seek_gen_search_binary() {
    let mut ctx = SeekContext::new();
    ctx.new_stream();
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = linear_format();

    // Traced from the C loop: 45 interpolates to 450, read_timestamp
    // aligns to 500 (ts 50), then the interval tightens to [400, 500].
    let (pos, ts) = ff_gen_search(
        &mut ctx, 0, 45, 0, 0, -1, NOPTS, NOPTS, 0, &mut io, &mut fmt,
    );
    assert_eq!((pos, ts), (500, 50));

    // Backward returns the low side of the final bracket.
    let (pos, ts) = ff_gen_search(
        &mut ctx,
        0,
        45,
        0,
        0,
        -1,
        NOPTS,
        NOPTS,
        rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
        &mut io,
        &mut fmt,
    );
    assert_eq!((pos, ts), (400, 40));

    // Target before the first timestamp: ts_min >= target short-circuits.
    let (pos, ts) = ff_gen_search(
        &mut ctx, 0, -5, 0, 0, -1, NOPTS, NOPTS, 0, &mut io, &mut fmt,
    );
    assert_eq!((pos, ts), (0, 0));

    // Target after the last timestamp: ts_max <= target short-circuits
    // (even with BACKWARD).
    let (pos, ts) = ff_gen_search(
        &mut ctx, 0, 95, 0, 0, -1, NOPTS, NOPTS, 0, &mut io, &mut fmt,
    );
    assert_eq!((pos, ts), (900, 90));
    let (pos, ts) = ff_gen_search(
        &mut ctx,
        0,
        95,
        0,
        0,
        -1,
        NOPTS,
        NOPTS,
        rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
        &mut io,
        &mut fmt,
    );
    assert_eq!((pos, ts), (900, 90));
}

#[test]
fn seek_find_last_ts() {
    let mut ctx = SeekContext::new();
    ctx.new_stream();
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = linear_format();

    let (mut ts, mut pos) = (0i64, 0i64);
    assert_eq!(
        ff_find_last_ts(&mut ctx, 0, &mut io, &mut fmt, &mut ts, &mut pos),
        0
    );
    assert_eq!((ts, pos), (90, 900));
}

#[test]
fn seek_frame_binary() {
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, AvioRead};

    let mut ctx = SeekContext::new();
    ctx.new_stream().time_base = AVRational::new(1, 1000);
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = linear_format();

    assert_eq!(
        ff_seek_frame_binary(&mut ctx, 0, 45, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 500);
    assert_eq!(ctx.streams[0].cur_dts, 50);

    assert_eq!(
        ff_seek_frame_binary(&mut ctx, 0, 45, AVSEEK_FLAG_BACKWARD, &mut io, &mut fmt),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 400);
    assert_eq!(ctx.streams[0].cur_dts, 40);

    // data_offset only seeds pos_min; read_timestamp moves it.
    ctx.data_offset = 7;
    assert_eq!(
        ff_seek_frame_binary(&mut ctx, 0, -5, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 100);
    assert_eq!(ctx.streams[0].cur_dts, 10);

    // Invalid stream index.
    assert_eq!(
        ff_seek_frame_binary(&mut ctx, -1, 0, 0, &mut io, &mut fmt),
        -1
    );
}

#[test]
fn seek_frame_byte_clamps() {
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_BYTE, AvioRead};

    let mut ctx = SeekContext::new();
    ctx.data_offset = 10;
    let mut io = MemoryIo::from_slice(&[0u8; 100]);

    assert_eq!(
        seek_frame_byte(&mut ctx, 0, 5, AVSEEK_FLAG_BYTE, &mut io),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 10);
    assert!(ctx.io_repositioned);
    ctx.io_repositioned = false;
    assert_eq!(
        seek_frame_byte(&mut ctx, 0, 50, AVSEEK_FLAG_BYTE, &mut io),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 50);
    assert_eq!(
        seek_frame_byte(&mut ctx, 0, 200, AVSEEK_FLAG_BYTE, &mut io),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 99);
}

#[test]
fn seek_read_frame_flush() {
    let mut ctx = SeekContext::new();
    ctx.max_probe_packets = 77;
    {
        let st = ctx.new_stream();
        st.first_dts = 1234;
        st.cur_dts = 5678;
        st.parser = true;
        st.skip_samples = 9;
        st.pts_buffer[0] = 1;
        st.last_IP_pts = 1;
        st.last_dts_for_order_check = 1;
        st.probe_packets = 0;
    }
    ctx.new_stream(); // first_dts stays AV_NOPTS_VALUE
    ctx.packet_buffer.push_back(AVPacket::new(b"x"));
    ctx.parse_queue.push_back(AVPacket::new(b"y"));
    ctx.raw_packet_buffer.push_back(AVPacket::new(b"z"));
    ctx.raw_packet_buffer_size = 3;

    assert_eq!(avformat_flush(&mut ctx), 0);

    assert!(ctx.packet_buffer.is_empty());
    assert!(ctx.parse_queue.is_empty());
    assert!(ctx.raw_packet_buffer.is_empty());
    assert_eq!(ctx.raw_packet_buffer_size, 0);
    let st = &ctx.streams[0];
    assert!(!st.parser);
    assert_eq!(st.last_IP_pts, NOPTS);
    assert_eq!(st.last_dts_for_order_check, NOPTS);
    // first_dts was known: cur_dts becomes an unspecified origin.
    assert_eq!(st.cur_dts, NOPTS);
    assert_eq!(st.probe_packets, 77);
    assert!(st.pts_buffer.iter().all(|&t| t == NOPTS));
    assert_eq!(st.skip_samples, 0);
    // first_dts unknown: cur_dts is RELATIVE_TS_BASE.
    assert_eq!(ctx.streams[1].cur_dts, RELATIVE_TS_BASE);
}

#[test]
fn seek_default_stream_index() {
    use rustmpeg_format_core::format::media_type;

    let mut ctx = SeekContext::new();
    assert_eq!(av_find_default_stream_index(&ctx), -1);

    {
        let st = ctx.new_stream();
        st.codec_type = media_type::AUDIO;
        st.sample_rate = 44100;
    }
    {
        let st = ctx.new_stream();
        st.codec_type = media_type::VIDEO;
        st.width = 640;
        st.height = 480;
    }
    // audio: 50 + 200 = 250, video: 25 + 50 + 200 = 275
    assert_eq!(av_find_default_stream_index(&ctx), 1);

    // A discarded stream loses the 200 points.
    ctx.streams[1].discard = 48; // AVDISCARD_ALL
    assert_eq!(av_find_default_stream_index(&ctx), 0);

    // Attached-picture video streams are penalised by 400.
    ctx.streams[1].discard = 0;
    ctx.streams[1].disposition = rustmpeg_format_core::options::disposition::ATTACHED_PIC;
    assert_eq!(av_find_default_stream_index(&ctx), 0);
}

#[test]
fn seek_configure_buffers_for_index() {
    use rustmpeg_format_core::aviobuf::AVIOContext;

    let mut ctx = SeekContext::new();
    ctx.url = "mem:".to_string();
    {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 1000);
        st.index_entries = vec![
            idx_entry(1000, 0, 0, 500, 0),
            idx_entry(2000, 1000, 0, 0, 0),
        ];
        st.nb_index_entries = 2;
    }
    {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 1000);
        st.index_entries = vec![idx_entry(1500, 0, 0, 0, 0), idx_entry(3000, 1000, 0, 0, 0)];
        st.nb_index_entries = 2;
    }

    let mut pb: AVIOContext<()> =
        AVIOContext::ffio_init_context(vec![0; 1024], 1024, false, (), None, None, None);
    pb.short_seek_threshold = 0;
    let reg = registry();
    ff_configure_buffers_for_index(&ctx, &mut pb, &reg, 100);

    // pos_delta = max |pos1 - pos2| = 2000, doubled = 4000 > 1024.
    assert_eq!(pb.buffer_size, 4000);
    assert_eq!(pb.short_seek_threshold, 2000);

    // The file protocol returns immediately.
    let mut ctx2 = SeekContext::new();
    ctx2.url = "file:test.bin".to_string();
    let mut pb2: AVIOContext<()> =
        AVIOContext::ffio_init_context(vec![0; 1024], 1024, false, (), None, None, None);
    pb2.short_seek_threshold = 0;
    ff_configure_buffers_for_index(&ctx2, &mut pb2, &reg, 100);
    assert_eq!(pb2.buffer_size, 1024);
    assert_eq!(pb2.short_seek_threshold, 0);
}

/// Records the seek callbacks the way the C demuxer vtable would be called.
#[derive(Default)]
struct RecordingFormat {
    caps: SeekCaps,
    iformat_flags: i32,
    seek_calls: Vec<(i32, i64, i32)>,
    seek2_calls: Vec<(i32, i64, i64, i64, i32)>,
}

impl SeekFormat for RecordingFormat {
    fn caps(&self) -> SeekCaps {
        self.caps
    }

    fn iformat_flags(&self) -> i32 {
        self.iformat_flags
    }

    fn read_seek(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        self.seek_calls.push((stream_index, timestamp, flags));
        // First attempt (ts 8, BACKWARD) fails; ts 10 and the final
        // non-backward ts 8 succeed.
        if timestamp == 10 || flags & rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD == 0 {
            0
        } else {
            -1
        }
    }

    fn read_seek2(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> i32 {
        self.seek2_calls
            .push((stream_index, min_ts, ts, max_ts, flags));
        0
    }
}

#[test]
fn seek_av_seek_frame_read_seek2_rescales() {
    use rustmpeg_format_core::avio::AvioRead;

    let mut ctx = SeekContext::new();
    ctx.new_stream().time_base = AVRational::new(1, 1000);
    let mut io = MemoryIo::from_slice(&[0u8; 100]);
    let mut fmt = RecordingFormat {
        caps: SeekCaps {
            read_seek2: true,
            ..SeekCaps::default()
        },
        ..RecordingFormat::default()
    };

    // av_seek_frame(-1) -> avformat_seek_file(-1) -> ff_rescale_interval
    // from AV_TIME_BASE_Q to the single stream's time base.
    assert_eq!(
        av_seek_frame(&mut ctx, -1, 500_000, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(fmt.seek2_calls, [(0, 500, 500, i64::MAX, 0)]);
    let _ = AvioRead::avio_tell(&mut io);

    // Invalid stream indexes.
    assert_eq!(av_seek_frame(&mut ctx, 2, 0, 0, &mut io, &mut fmt), -22);
    assert_eq!(
        avformat_seek_file(&mut ctx, 2, 0, 0, 0, 0, &mut io, &mut fmt),
        -22
    );
    // min_ts > ts is rejected before anything else.
    assert_eq!(
        avformat_seek_file(&mut ctx, 0, 10, 5, 20, 0, &mut io, &mut fmt),
        -1
    );
}

#[test]
fn seek_avformat_seek_file_fallback() {
    use rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD;
    use rustmpeg_format_core::format::{AVFMT_NOBINSEARCH, AVFMT_NOGENSEARCH};

    let mut ctx = SeekContext::new();
    ctx.new_stream();
    let mut io = MemoryIo::from_slice(&[0u8; 100]);
    let mut fmt = RecordingFormat {
        caps: SeekCaps {
            read_seek: true,
            ..SeekCaps::default()
        },
        iformat_flags: AVFMT_NOBINSEARCH | AVFMT_NOGENSEARCH,
        ..RecordingFormat::default()
    };

    // dir = (ts - min > max - ts) ? BACKWARD : 0  -> 8-0 > 10-8.
    assert_eq!(
        avformat_seek_file(&mut ctx, 0, 0, 8, 10, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(
        fmt.seek_calls,
        [
            (0, 8, AVSEEK_FLAG_BACKWARD),
            (0, 10, AVSEEK_FLAG_BACKWARD),
            (0, 8, 0)
        ]
    );

    // First attempt succeeds: no retries.
    fmt.seek_calls.clear();
    assert_eq!(
        avformat_seek_file(&mut ctx, 0, 0, 2, 10, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(fmt.seek_calls, [(0, 2, 0)]);
}

#[test]
fn seek_byte_flag_and_attached_pictures() {
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_BYTE, AvioRead};
    use rustmpeg_format_core::format::AVFMT_NO_BYTE_SEEK;
    use rustmpeg_format_core::options::disposition;

    let mut ctx = SeekContext::new();
    let st = ctx.new_stream();
    st.disposition = disposition::ATTACHED_PIC;
    st.attached_pic = AVPacket::new(&[1, 2, 3]);
    let mut io = MemoryIo::from_slice(&[0u8; 100]);
    let mut fmt = RecordingFormat {
        caps: SeekCaps {
            read_seek: true,
            ..SeekCaps::default()
        },
        ..RecordingFormat::default()
    };

    // AVSEEK_FLAG_BYTE goes through seek_frame_byte after a flush.
    assert_eq!(
        av_seek_frame(&mut ctx, 0, 42, AVSEEK_FLAG_BYTE, &mut io, &mut fmt),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 42);
    assert!(ctx.io_repositioned);
    assert!(fmt.seek_calls.is_empty());

    // A successful seek queues the attached picture (av_packet_ref clone).
    assert_eq!(av_seek_frame(&mut ctx, 0, 0, 0, &mut io, &mut fmt), 0);
    assert_eq!(fmt.seek_calls, [(0, 0, 0)]);
    assert_eq!(ctx.raw_packet_buffer.len(), 1);
    assert_eq!(ctx.raw_packet_buffer[0].data(), &[1, 2, 3]);

    // ... unless the stream is discarded.
    ctx.raw_packet_buffer.clear();
    ctx.streams[0].discard = 48; // AVDISCARD_ALL
    assert_eq!(av_seek_frame(&mut ctx, 0, 0, 0, &mut io, &mut fmt), 0);
    assert!(ctx.raw_packet_buffer.is_empty());

    // AVFMT_NO_BYTE_SEEK refuses the byte path before touching the IO.
    ctx.streams[0].discard = 0;
    let mut fmt2 = RecordingFormat {
        iformat_flags: AVFMT_NO_BYTE_SEEK,
        ..RecordingFormat::default()
    };
    assert_eq!(
        av_seek_frame(&mut ctx, 0, 42, AVSEEK_FLAG_BYTE, &mut io, &mut fmt2),
        -1
    );
}

/// A demuxer that hands out prepared packets; a keyframe can add an index
/// entry, like a real demuxer parsing a keyframe header.
struct PacketFormat {
    packets: Vec<AVPacket>,
    add_on_key: Option<(i64, i64)>,
    reads: i32,
}

impl SeekFormat for PacketFormat {
    fn caps(&self) -> SeekCaps {
        SeekCaps {
            read_packet: true,
            ..SeekCaps::default()
        }
    }

    fn read_packet(
        &mut self,
        s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        pkt: &mut AVPacket,
    ) -> i32 {
        self.reads += 1;
        if self.packets.is_empty() {
            return rustmpeg_util::error::AVERROR_EOF;
        }
        let p = self.packets.remove(0);
        if p.flags & rustmpeg_util::frame::pkt_flag::KEY != 0 {
            if let Some((pos, ts)) = self.add_on_key {
                av_add_index_entry(
                    &mut s.streams[p.stream_index as usize],
                    pos,
                    ts,
                    10,
                    0,
                    AVINDEX_KEYFRAME,
                );
            }
        }
        *pkt = p;
        pkt.size() as i32
    }
}

fn pkt(stream: i32, dts: i64, flags: i32) -> AVPacket {
    let mut p = AVPacket::new(b"pkt");
    p.stream_index = stream;
    p.dts = dts;
    p.pts = dts;
    p.flags = flags;
    p
}

#[test]
fn seek_frame_generic_reads_to_keyframe() {
    use rustmpeg_format_core::avio::AvioRead;

    let mut ctx = SeekContext::new();
    {
        let st = ctx.new_stream();
        av_add_index_entry(st, 100, 0, 10, 0, AVINDEX_KEYFRAME);
    }
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = PacketFormat {
        packets: vec![
            pkt(0, 1, 0),
            pkt(0, 3, 0),
            pkt(0, 6, rustmpeg_util::frame::pkt_flag::KEY),
        ],
        add_on_key: Some((400, 6)),
        reads: 0,
    };

    assert_eq!(
        rustmpeg_format_core::seek::seek_frame_generic(&mut ctx, 0, 5, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(fmt.reads, 3);
    assert_eq!(AvioRead::avio_tell(&mut io), 400);
    assert_eq!(ctx.streams[0].cur_dts, 6);
}

#[test]
fn seek_frame_generic_nonkey_limit() {
    let mut ctx = SeekContext::new();
    ctx.new_stream();
    let mut io = MemoryIo::from_slice(&[0u8; 100]);
    let mut packets = Vec::new();
    for i in 0..1100 {
        packets.push(pkt(0, 10 + i, 0));
    }
    let mut fmt = PacketFormat {
        packets,
        add_on_key: None,
        reads: 0,
    };

    // nonkey++ > 1000 at the 1002nd non-key packet; the index stays empty,
    // so the re-search returns -1.
    assert_eq!(
        rustmpeg_format_core::seek::seek_frame_generic(&mut ctx, 0, 5, 0, &mut io, &mut fmt),
        -1
    );
    assert_eq!(fmt.reads, 1002);
}

#[test]
fn seek_av_seek_frame_generic_path() {
    use rustmpeg_format_core::avio::AvioRead;

    let mut ctx = SeekContext::new();
    ctx.new_stream();
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = PacketFormat {
        packets: vec![pkt(0, 12, rustmpeg_util::frame::pkt_flag::KEY)],
        add_on_key: Some((300, 12)),
        reads: 0,
    };

    // No read_seek / read_timestamp: av_seek_frame falls into the generic
    // path; success queues attached pictures (none here) and returns 0.
    assert_eq!(av_seek_frame(&mut ctx, 0, 5, 0, &mut io, &mut fmt), 0);
    assert_eq!(AvioRead::avio_tell(&mut io), 300);
}

#[test]
fn seek_gen_search_linear_fallback() {
    use rustmpeg_format_core::avio::AvioRead;

    /// Returns (pos 0, ts 0) for a read starting at 0, (900, 50) otherwise
    /// except past the end; records every requested position.
    struct StuckFormat {
        reads: Vec<i64>,
    }
    impl SeekFormat for StuckFormat {
        fn read_timestamp(
            &mut self,
            _s: &mut SeekContext,
            _io: &mut dyn SeekIo,
            _stream_index: i32,
            pos: &mut i64,
            _pos_limit: i64,
        ) -> i64 {
            self.reads.push(*pos);
            if *pos == 0 {
                *pos = 0;
                0
            } else if *pos > 900 {
                NOPTS
            } else {
                *pos = 900;
                50
            }
        }
    }

    let mut ctx = SeekContext::new();
    ctx.new_stream();
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = StuckFormat { reads: Vec::new() };

    let (pos, ts) = ff_gen_search(
        &mut ctx, 0, 45, 0, 0, -1, NOPTS, NOPTS, 0, &mut io, &mut fmt,
    );
    assert_eq!((pos, ts), (900, 50));
    // Sequence traced from the C loop: initial 0; find_last probes 0 (pos_max
    // clamped to 0) then scans forward 1 and 901; interpolation 810,
    // bisection 404, then the linear fallback reads 1.
    assert_eq!(fmt.reads, [0, 0, 1, 901, 810, 404, 1]);
    let _ = AvioRead::avio_tell(&mut io);
}

#[test]
fn seek_frame_binary_with_index_entries() {
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, AvioRead};

    let mut ctx = SeekContext::new();
    {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 1000);
        for (pos, ts) in [(100, 0), (200, 10), (300, 20)] {
            av_add_index_entry(st, pos, ts, 10, 50, AVINDEX_KEYFRAME);
        }
    }
    let mut io = MemoryIo::from_slice(&[0u8; 1000]);
    let mut fmt = linear_format();

    assert_eq!(
        ff_seek_frame_binary(&mut ctx, 0, 15, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 300);
    // The linear read_timestamp returns ts 30 at pos 300, which becomes the
    // final ts_max of the bracket.
    assert_eq!(ctx.streams[0].cur_dts, 30);

    assert_eq!(
        ff_seek_frame_binary(&mut ctx, 0, 15, AVSEEK_FLAG_BACKWARD, &mut io, &mut fmt),
        0
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 200);
    assert_eq!(ctx.streams[0].cur_dts, 10);
}

#[test]
fn seek_av_seek_frame_prefers_read_seek() {
    let mut ctx = SeekContext::new();
    ctx.new_stream().time_base = AVRational::new(1, 1000);
    let mut io = MemoryIo::from_slice(&[0u8; 100]);
    // Both callbacks present: av_seek_frame uses seek_frame_internal
    // (read_seek), never the avformat_seek_file read_seek2 shortcut.
    let mut fmt = RecordingFormat {
        caps: SeekCaps {
            read_seek: true,
            read_seek2: true,
            ..SeekCaps::default()
        },
        ..RecordingFormat::default()
    };
    assert_eq!(av_seek_frame(&mut ctx, 0, 2, 0, &mut io, &mut fmt), 0);
    assert_eq!(fmt.seek_calls, [(0, 2, 0)]);
    assert!(fmt.seek2_calls.is_empty());
}

#[test]
fn seek_index_search_uses_nb_entries_only() {
    use rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD;

    let entries = [
        idx_entry(0, 0, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(10, 10, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(20, 20, AVINDEX_KEYFRAME, 0, 0),
        idx_entry(30, 30, AVINDEX_KEYFRAME, 0, 0),
    ];
    // Only the first two entries are part of the index.
    assert_eq!(ff_index_search_timestamp(&entries, 2, 25, 0), -1);
    assert_eq!(
        ff_index_search_timestamp(&entries, 2, 25, AVSEEK_FLAG_BACKWARD),
        1
    );
    assert_eq!(ff_index_search_timestamp(&entries, 2, 5, 0), 1);
}

#[test]
fn seek_avformat_seek_file_seek2_flags() {
    use rustmpeg_format_core::avio::AVSEEK_FLAG_ANY;

    let mut ctx = SeekContext::new();
    ctx.new_stream();
    ctx.new_stream();
    ctx.seek2any = 1;
    let mut io = MemoryIo::from_slice(&[0u8; 100]);
    let mut fmt = RecordingFormat {
        caps: SeekCaps {
            read_seek2: true,
            ..SeekCaps::default()
        },
        ..RecordingFormat::default()
    };

    // seek2any forces AVSEEK_FLAG_ANY; two streams means no interval rescale
    // and stream_index stays -1.
    assert_eq!(
        avformat_seek_file(&mut ctx, -1, 0, 10, 20, 0, &mut io, &mut fmt),
        0
    );
    assert_eq!(fmt.seek2_calls, [(-1, 0, 10, 20, AVSEEK_FLAG_ANY)]);
}

/// ffprobe-observable oracle for the disposition values: the numeric
/// disposition we hand to `ffmpeg -disposition` must come back as the same
/// named flags in `ffprobe -show_streams` (Matroska preserves default, dub,
/// comment, forced, hearing_impaired and visual_impaired).
#[test]
fn oracle_cli_disposition_roundtrip() {
    let (Some(ffmpeg), Some(ffprobe)) = (system_tool("ffmpeg"), system_tool("ffprobe")) else {
        eprintln!("ffmpeg/ffprobe not on PATH; skipping CLI oracle");
        return;
    };
    let preserved = [
        "default",
        "dub",
        "comment",
        "forced",
        "hearing_impaired",
        "visual_impaired",
    ];
    let numeric: i32 = preserved
        .iter()
        .fold(0, |acc, n| acc | av_disposition_from_string(n));

    let dir = std::env::temp_dir().join("rustmpeg_w178_fmtcore");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("disposition.mkv");

    let status = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=0.01",
            "-c:a",
            "pcm_s16le",
            "-disposition:a:0",
        ])
        .arg(numeric.to_string())
        .arg("-y")
        .arg(&file)
        .status();
    if !status.is_ok_and(|s| s.success()) {
        eprintln!("ffmpeg could not write the Matroska test file; skipping");
        return;
    }

    let out = Command::new(ffprobe)
        .args(["-v", "error", "-show_streams"])
        .arg(&file)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let mut seen = 0;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("DISPOSITION:") else {
            continue;
        };
        let (name, value) = rest.split_once('=').unwrap();
        let on = value.trim() == "1";
        let ours = av_disposition_from_string(name);
        assert!(
            ours > 0,
            "ffprobe disposition {name} missing from our table"
        );
        assert_eq!(
            av_disposition_to_string(ours).as_deref(),
            Some(name),
            "roundtrip of {name}"
        );
        assert_eq!(on, preserved.contains(&name), "disposition {name} = {on}");
        seen += 1;
    }
    assert_eq!(seen, 19, "expected all disposition flags from ffprobe");
}
