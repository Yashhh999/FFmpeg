//! Oracle batch for the `libavutil/mem.c`, `avstring.c`, `parseutils.c` and
//! `timecode.c` ports (release/9.1), differential against system ffmpeg 9.1
//! (9.1-full_build-www.gyan.dev).
//!
//! The expected values were captured from real CLI invocations; the exact
//! command is quoted above every block. Where the CLI cannot expose a value
//! (e.g. the RGBA of a parsed color: the `color` source always converts
//! through YUV) the vector comes from the C code and the CLI is only used to
//! confirm accept/reject.

use rustmpeg_util::avstring::*;
use rustmpeg_util::mem::*;
use rustmpeg_util::parseutils::*;
use rustmpeg_util::timecode::*;
use rustmpeg_util::AVRational;

// ---------------------------------------------------------------------------
// parseutils.c
// ---------------------------------------------------------------------------

#[test]
fn video_size_cli() {
    // ffprobe -v error -f lavfi -i "testsrc=s=<spec>:d=0.1" \
    //         -show_entries stream=width,height -of csv=p=0
    assert_eq!(av_parse_video_size("ntsc"), Ok((720, 480)));
    assert_eq!(av_parse_video_size("pal"), Ok((720, 576)));
    assert_eq!(av_parse_video_size("qcif"), Ok((176, 144)));
    assert_eq!(av_parse_video_size("100x100"), Ok((100, 100)));
    // strtol stops at 'X', the separator is skipped unconditionally
    assert_eq!(av_parse_video_size("100X100"), Ok((100, 100)));
    assert_eq!(av_parse_video_size("123x345"), Ok((123, 345)));
    // ffprobe errors: "Unable to parse ... as image size"
    assert!(av_parse_video_size("123x345foobar").is_err());
    assert!(av_parse_video_size("0x0").is_err());
    assert!(av_parse_video_size("").is_err());
}

#[test]
fn video_rate_cli() {
    // ffprobe -v error -f lavfi -i "testsrc=r=<rate>:d=0.1" \
    //         -show_entries stream=r_frame_rate,avg_frame_rate -of csv=p=0
    assert_eq!(av_parse_video_rate("ntsc"), Ok(AVRational::new(30000, 1001)));
    assert_eq!(av_parse_video_rate("pal"), Ok(AVRational::new(25, 1)));
    assert_eq!(av_parse_video_rate("ntsc-film"), Ok(AVRational::new(24000, 1001)));
    assert_eq!(av_parse_video_rate("30000/1001"), Ok(AVRational::new(30000, 1001)));
    assert_eq!(av_parse_video_rate("24"), Ok(AVRational::new(24, 1)));
    // ffprobe errors: "Unable to parse ... as video rate"
    assert!(av_parse_video_rate("0").is_err());
    assert!(av_parse_video_rate("bogus").is_err());
}

#[test]
fn duration_cli() {
    // ffmpeg -f lavfi -i testsrc=r=25:d=10:s=10x10 -t <dur> -pix_fmt gray \
    //        -f rawvideo out.raw
    // frame counts (bytes / (10*10), the source runs at 25 fps):
    //   00:00:01.5 -> 38 frames = ceil(1.5 * 25)
    //   1.5        -> 38
    //   1500ms     -> 38
    //   1.5s       -> 38
    //   0.1        -> 3  = ceil(0.1 * 25)
    //   00:00:00.04 -> 1 = ceil(0.04 * 25)
    // (-ss 00:01:02.5 uses the same grammar: 62_500_000 us.)
    for (text, expected_us) in [
        ("00:00:01.5", 1_500_000i64),
        ("1.5", 1_500_000),
        ("1500ms", 1_500_000),
        ("1.5s", 1_500_000),
        ("0.1", 100_000),
        ("00:00:00.04", 40_000),
        ("00:01:02.5", 62_500_000),
        ("-1.5", -1_500_000),
    ] {
        let mut v = 0i64;
        assert_eq!(av_parse_time(&mut v, text, true), 0, "{text}");
        assert_eq!(v, expected_us, "{text}");
    }
}

#[test]
fn color_known_answers() {
    // av_parse_color() from the C table. The color source normalizes through
    // YUV (e.g. red -> 0xfc0000), so the CLI only confirms that each string
    // is accepted:
    //   ffmpeg -f lavfi -i "color=<c>:s=2x2" -frames:v 1 -f null -
    assert_eq!(av_parse_color("red"), Ok([0xFF, 0x00, 0x00, 0xFF]));
    assert_eq!(av_parse_color("Red"), Ok([0xFF, 0x00, 0x00, 0xFF]));
    assert_eq!(av_parse_color("yellow"), Ok([0xFF, 0xFF, 0x00, 0xFF]));
    assert_eq!(av_parse_color("darkorange"), Ok([0xFF, 0x8C, 0x00, 0xFF]));
    assert_eq!(av_parse_color("#102030"), Ok([0x10, 0x20, 0x30, 0xFF]));
    assert_eq!(av_parse_color("0x102030"), Ok([0x10, 0x20, 0x30, 0xFF]));
    assert_eq!(av_parse_color("10203040"), Ok([0x10, 0x20, 0x30, 0x40]));
    assert_eq!(av_parse_color("red@0x80"), Ok([0xFF, 0x00, 0x00, 0x80]));
    assert_eq!(av_parse_color("red@0.5"), Ok([0xFF, 0x00, 0x00, 0x7F]));
    // ffmpeg rejects these ("Cannot find color ...")
    assert!(av_parse_color("notacolor").is_err());
    assert!(av_parse_color("12345").is_err());
    // av_get_known_color_name() indexes the same table
    assert_eq!(av_get_known_color_name(0), Some(("AliceBlue", [0xF0, 0xF8, 0xFF])));
    assert_eq!(av_get_known_color_name(7), Some(("Black", [0x00, 0x00, 0x00])));
    assert_eq!(av_get_known_color_name(140), None);
}

#[test]
fn small_strptime_and_timegm() {
    // Known answers derived from the C source (no CLI path: these feed
    // -timestamp / -ss datetime parsing).
    let mut dt = Tm::default();
    assert_eq!(av_small_strptime("2024-02-29T12:34:56", "%Y-%m-%dT%H:%M:%S", &mut dt), Some(""));
    assert_eq!((dt.tm_year, dt.tm_mon, dt.tm_mday), (124, 1, 29));
    assert_eq!((dt.tm_hour, dt.tm_min, dt.tm_sec), (12, 34, 56));

    let mut dt = Tm::default();
    assert_eq!(av_small_strptime("12:34:56", "%T", &mut dt), Some(""));
    assert_eq!((dt.tm_hour, dt.tm_min, dt.tm_sec), (12, 34, 56));

    let mut dt = Tm::default();
    assert_eq!(av_small_strptime("Feb 29", "%b %d", &mut dt), Some(""));
    assert_eq!((dt.tm_mon, dt.tm_mday), (1, 29));

    // %J reads at most 4 digits, leaving the rest
    let mut dt = Tm::default();
    assert_eq!(av_small_strptime("12345", "%J", &mut dt), Some("5"));
    assert_eq!(dt.tm_hour, 1234);

    let epoch = Tm { tm_year: 70, tm_mday: 1, ..Tm::default() };
    assert_eq!(av_timegm(&epoch), 0);
    let tm = Tm {
        tm_year: 100, tm_mon: 1, tm_mday: 29, tm_hour: 12, ..Tm::default()
    };
    assert_eq!(av_timegm(&tm), 951_825_600); // 2000-02-29T12:00:00Z

    // absolute av_parse_time on the UTC path (the localtime path falls back
    // to UTC in this safe port: no localtime in std)
    let mut v = 0i64;
    assert_eq!(av_parse_time(&mut v, "2024-02-29T12:34:56Z", false), 0);
    assert_eq!(v, 1_709_210_096 * 1_000_000);
    assert_eq!(av_parse_time(&mut v, "1970-01-01T00:00:00+01:00", false), 0);
    assert_eq!(v, -3600 * 1_000_000);
    assert_eq!(av_parse_time(&mut v, "1970-01-01T00:00:00.5Z", false), 0);
    assert_eq!(v, 500_000);
}

#[test]
fn info_tag_known_answers() {
    // From the C code: "?foo=bar&baz=qu+x".
    let mut arg = String::new();
    assert!(av_find_info_tag(&mut arg, "foo", "?foo=bar&baz=qu+x"));
    assert_eq!(arg, "bar");
    assert!(av_find_info_tag(&mut arg, "baz", "?foo=bar&baz=qu+x"));
    assert_eq!(arg, "qu x");
    assert!(!av_find_info_tag(&mut arg, "nope", "?foo=bar"));
    assert_eq!(arg, "bar"); // last value is still written on the C miss path
}

// ---------------------------------------------------------------------------
// avstring.c
// ---------------------------------------------------------------------------

#[test]
fn prefix_search_known_answers() {
    assert_eq!(av_strstart("hello world", "hello"), Some(5));
    assert_eq!(av_strstart("hello", "hellO"), None);
    assert_eq!(av_stristart("HeLLo", "hello"), Some(5));
    assert_eq!(av_stristr("xxAbCyy", "abc"), Some(2));
    assert_eq!(av_stristr("abc", ""), Some(0));
    assert_eq!(av_stristr("abc", "z"), None);
    assert_eq!(av_strnstr("xxabc", "abc", 5), Some(2));
    assert_eq!(av_strnstr("xxabc", "abc", 4), None);
}

#[test]
fn strlcpy_strlcat_known_answers() {
    // vsnprintf-style semantics from the C source.
    let mut buf = [0xAAu8; 6];
    assert_eq!(av_strlcpy(&mut buf, b"hello"), 5);
    assert_eq!(&buf, b"hello\0");
    let mut small = [0xAAu8; 3];
    assert_eq!(av_strlcpy(&mut small, b"hello"), 5);
    assert_eq!(&small, b"he\0");
    let mut zero: [u8; 0] = [];
    assert_eq!(av_strlcpy(&mut zero, b"hello"), 5);

    let mut cat = [0u8; 8];
    av_strlcpy(&mut cat, b"ab");
    assert_eq!(av_strlcat(&mut cat, b"cd"), 4);
    assert_eq!(&cat[..5], b"abcd\0");
    assert_eq!(av_strlcat(&mut cat, b"efgh"), 8); // truncated, returns needed length
    assert_eq!(&cat[..], b"abcdefg\0");

    let mut f = [0u8; 16];
    av_strlcpy(&mut f, b"x=");
    assert_eq!(av_strlcatf(&mut f, format_args!("{}-{}", 12, 34)), 7);
    assert_eq!(&f[..8], b"x=12-34\0");
}

#[test]
fn tokenizer_known_answers() {
    // The C example: av_strtok(NULL, ...) keeps scanning through saveptr.
    let data = b"  a,b,,c ";
    let mut save = None;
    let mut s = Some(&data[..]);
    let mut toks = Vec::new();
    while let Some(t) = av_strtok(s, b",", &mut save) {
        toks.push(String::from_utf8_lossy(t).into_owned());
        s = None;
    }
    assert_eq!(toks, ["  a", "b", "c "]);
}

#[test]
fn replace_and_paths_known_answers() {
    assert_eq!(av_strireplace("AbCabc", "abc", "x"), Some("xx".to_string()));
    assert_eq!(av_strireplace("abc", "", "-"), Some("abc".to_string()));
    assert_eq!(av_basename(Some("/a/b/c.txt")), "c.txt");
    assert_eq!(av_basename(Some("")), ".");
    assert_eq!(av_basename(None), ".");
    let mut p = "/a/b/c.txt".to_string();
    assert_eq!(av_dirname(Some(&mut p)), "/a/b");
    assert_eq!(p, "/a/b");
    let mut plain = "plain".to_string();
    assert_eq!(av_dirname(Some(&mut plain)), ".");
    assert_eq!(plain, "plain");
    assert_eq!(av_append_path_component(Some("/a/b"), Some("c")), Some("/a/b/c".into()));
    assert_eq!(av_append_path_component(Some("/a/b/"), Some("/c")), Some("/a/b/c".into()));
    assert_eq!(av_append_path_component(None, Some("c")), Some("c".into()));
    assert_eq!(av_append_path_component(Some("a"), None), Some("a".into()));
}

#[test]
fn escape_known_answers() {
    // From av_bprint_escape(): only first/last whitespace is escaped unless
    // AV_ESCAPE_FLAG_WHITESPACE is given.
    assert_eq!(av_escape("a b", None, AVEscapeMode::Backslash, 0), "a b");
    assert_eq!(av_escape(" ab", None, AVEscapeMode::Backslash, 0), "\\ ab");
    assert_eq!(
        av_escape("a b", None, AVEscapeMode::Backslash, AV_ESCAPE_FLAG_WHITESPACE),
        "a\\ b"
    );
    assert_eq!(av_escape("a'b", None, AVEscapeMode::Quote, 0), "'a'\\''b'");
    assert_eq!(av_escape("a<b&c", None, AVEscapeMode::Xml, 0), "a&lt;b&amp;c");
    assert_eq!(
        av_escape(
            "'\"",
            None,
            AVEscapeMode::Xml,
            AV_ESCAPE_FLAG_XML_SINGLE_QUOTES | AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES
        ),
        "&apos;&quot;"
    );
    // AUTO selects BACKSLASH
    assert_eq!(
        av_escape("a", None, AVEscapeMode::Auto, 0),
        av_escape("a", None, AVEscapeMode::Backslash, 0)
    );
}

#[test]
fn utf8_decode_known_answers() {
    let mut code = 0i32;
    let buf = "aé€".as_bytes();
    let mut pos = 0usize;
    assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
    assert_eq!((code, pos), (i32::from(b'a'), 1));
    assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
    assert_eq!((code, pos), (0xE9, 3));
    assert_eq!(av_utf8_decode(&mut code, buf, &mut pos, 0), 0);
    assert_eq!((code, pos), (0x20AC, 6));

    let mut pos = 0;
    assert!(av_utf8_decode(&mut code, &[0x80], &mut pos, 0) < 0); // lone continuation
    let mut pos = 0;
    assert!(av_utf8_decode(&mut code, &[0xC0, 0xAF], &mut pos, 0) < 0); // overlong
    let mut pos = 0;
    assert!(av_utf8_decode(&mut code, &[0xED, 0xA0, 0x80], &mut pos, 0) < 0); // surrogate
    let mut pos = 0;
    assert_eq!(
        av_utf8_decode(&mut code, &[0xED, 0xA0, 0x80], &mut pos, AV_UTF8_FLAG_ACCEPT_SURROGATES),
        0
    );
    assert_eq!(code, 0xD800);

    // error paths advance *bufp by exactly one on incomplete/invalid tails
    let mut pos = 0;
    assert!(av_utf8_decode(&mut code, &[0xE2, 0x82], &mut pos, 0) < 0); // incomplete
    assert_eq!(pos, 1);
    let mut pos = 0;
    assert!(av_utf8_decode(&mut code, &[0xE2, 0x28, 0xA1], &mut pos, 0) < 0); // bad tail
    assert_eq!(pos, 1);
    // ... and to just past the lead byte for an invalid lead
    let mut pos = 0;
    assert!(av_utf8_decode(&mut code, &[0xFE], &mut pos, 0) < 0);
    assert_eq!(pos, 1);
    // an empty range is a no-op returning 0
    let mut pos = 5;
    assert_eq!(av_utf8_decode(&mut code, &[1, 2], &mut pos, 0), 0);
    assert_eq!(pos, 5);
}

#[test]
fn match_name_and_list() {
    // av_match_name() (delivered by opt.rs) and av_match_list().
    assert!(av_match_name("yes", "true,y,yes,on"));
    assert!(!av_match_name("ye", "true,y,yes,on"));
    assert!(av_match_name("anything", "ALL"));
    assert!(!av_match_name("x", "-x,y"));
    assert!(av_match_list("foo", "foo,bar", b','));
    assert!(av_match_list("bar", "foo,bar", b','));
    assert!(!av_match_list("ba", "foo,bar", b','));
    assert!(!av_match_list("baz", "foo,bar", b','));
    assert!(av_match_list("a;b", "x;a;b", b';'));
}

// ---------------------------------------------------------------------------
// mem.c
// ---------------------------------------------------------------------------

#[test]
fn size_mult_known_answers() {
    let mut r = 0usize;
    assert_eq!(av_size_mult(6, 7, &mut r), 0);
    assert_eq!(r, 42);
    assert_eq!(av_size_mult(usize::MAX, 2, &mut r), -22); // AVERROR(EINVAL)
    assert_eq!(av_size_mult(0, usize::MAX, &mut r), 0);
    assert_eq!(r, 0);
}

#[test]
fn memcpy_backptr_known_answers() {
    // av_memcpy_backptr(dst, back=3, cnt=6) over "abcdef" continues the
    // 3-byte period: defdef.
    let mut buf = b"abcdef\0\0\0\0\0\0".to_vec();
    av_memcpy_backptr(&mut buf, 6, 3, 6);
    assert_eq!(&buf, b"abcdefdefdef");

    // back=1 is memset of the previous byte; back=2/4 continue the period.
    let mut buf = b"xy\0\0\0\0\0".to_vec();
    av_memcpy_backptr(&mut buf, 2, 1, 5);
    assert_eq!(&buf, b"xyyyyyy");

    // Long cnt exercises the exponential block copy.
    let mut buf = vec![0u8; 4 + 100];
    buf[..4].copy_from_slice(b"abcd");
    av_memcpy_backptr(&mut buf, 4, 4, 100);
    for i in 0..100 {
        assert_eq!(buf[4 + i], b"abcd"[i % 4]);
    }
}

#[test]
fn string_duplication_and_dynarray() {
    assert_eq!(av_strdup(None), None);
    assert_eq!(av_strdup(Some("abc")), Some("abc".to_string()));
    assert_eq!(av_strndup(Some("abcdef"), 3), Some("abc".to_string()));
    assert_eq!(av_strndup(Some("ab\0cd"), 10), Some("ab".to_string()));

    let mut tab: Option<Vec<u32>> = None;
    for i in 0..10u32 {
        assert_eq!(av_dynarray_add_nofree(&mut tab, i), 0);
    }
    assert_eq!(tab.as_deref(), Some(&[0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9][..]));

    let mut bytes: Option<Vec<u8>> = None;
    let mut nb = 0i32;
    assert_eq!(av_dynarray2_add(&mut bytes, &mut nb, 3, Some(b"abc")), Some(0));
    assert_eq!(av_dynarray2_add(&mut bytes, &mut nb, 3, Some(b"def")), Some(3));
    assert_eq!(av_dynarray2_add(&mut bytes, &mut nb, 3, None), Some(6));
    assert_eq!(bytes.unwrap(), b"abcdef\x2a\x2a\x2a");
}

#[test]
fn fast_buffer_growth_known_answers() {
    // av_fast_realloc: min_size + min_size/16 + 32
    let mut size = 0u32;
    let buf = av_fast_realloc(None, &mut size, 10);
    assert_eq!(buf.as_ref().unwrap().len(), 42);
    assert_eq!(size, 42);
    let buf = av_fast_realloc(buf, &mut size, 43);
    assert_eq!(buf.unwrap().len(), 77);
    assert_eq!(size, 77);

    let mut size = 0u32;
    let mut buf = None;
    av_fast_malloc(&mut buf, &mut size, 10);
    assert_eq!(size, 42);
    av_fast_mallocz(&mut buf, &mut size, 100);
    assert_eq!(size, 100 + 6 + 32);
    assert!(buf.unwrap().iter().all(|&b| b == 0));
}

// ---------------------------------------------------------------------------
// timecode.c
// ---------------------------------------------------------------------------

#[test]
fn timecode_cli() {
    // ffmpeg -f lavfi -i testsrc=r=30:d=0.5 -timecode 01:02:03;04 \
    //        -c:v rawvideo out.mov
    // ffprobe -show_entries stream_tags=timecode out.mov -> 01:02:03;04
    let mut tc = AVTimecode::default();
    assert_eq!(av_timecode_init_from_string(&mut tc, AVRational::new(30, 1), "01:02:03;04"), 0);
    assert_eq!(tc.start, 111_582);
    assert_eq!(av_timecode_make_string(&tc, 0), "01:02:03;04");
    let smpte = av_timecode_get_smpte_from_framenum(&tc, 0);
    assert_eq!(av_timecode_make_smpte_tc_string(smpte, false), "01:02:03;04");

    // same file without drop frame -> 01:02:03:04
    let mut tc = AVTimecode::default();
    assert_eq!(av_timecode_init_from_string(&mut tc, AVRational::new(30, 1), "01:02:03:04"), 0);
    assert_eq!(tc.start, 111_694);
    assert_eq!(av_timecode_make_string(&tc, 0), "01:02:03:04");

    // ffmpeg at 25 fps: "Drop frame is only allowed with multiples of
    // 30000/1001 FPS" -> AVERROR(EINVAL)
    let mut tc = AVTimecode::default();
    assert_eq!(
        av_timecode_init(&mut tc, AVRational::new(25, 1), AV_TIMECODE_FLAG_DROPFRAME as i32, 0),
        -22
    );
    assert_eq!(av_timecode_init(&mut tc, AVRational::new(0, 0), 0, 0), -22);
    assert_eq!(av_timecode_check_frame_rate(AVRational::new(25, 1)), 0);
    assert_eq!(av_timecode_check_frame_rate(AVRational::new(26000, 1000)), -1);
}

#[test]
fn timecode_known_answers() {
    // NTSC drop-frame adjustment (frame 1800 is the first skipped one).
    assert_eq!(av_timecode_adjust_ntsc_framenum2(1799, 30), 1799);
    assert_eq!(av_timecode_adjust_ntsc_framenum2(1800, 30), 1802);
    assert_eq!(av_timecode_adjust_ntsc_framenum2(17982, 30), 18000);

    // BCD packing: hh=01 mm=02 ss=03 ff=04 drop.
    assert_eq!(av_timecode_get_smpte(AVRational::new(30, 1), 1, 1, 2, 3, 4), 0x4403_0201);
    assert_eq!(av_timecode_make_smpte_tc_string(0x4403_0201, false), "01:02:03;04");
    assert_eq!(av_timecode_make_smpte_tc_string(0x4403_0201, true), "01:02:03:04");

    // 25-bit MPEG GOP timecode: hh=1 mm=2 ss=3 ff=4, drop bit 24.
    let tc = (1 << 19) | (2 << 13) | (3 << 6) | 4 | (1 << 24);
    assert_eq!(av_timecode_make_mpeg_tc_string(tc), "01:02:03;04");

    // 50 fps: the field bit carries the odd frame, round-trip through the
    // SMPTE binary representation.
    let tc50 = AVTimecode { start: 0, flags: 0, rate: AVRational::new(50, 1), fps: 50 };
    let smpte = av_timecode_get_smpte_from_framenum(&tc50, 1);
    assert_eq!(smpte, 1 << 7);
    assert_eq!(av_timecode_make_smpte_tc_string2(AVRational::new(50, 1), smpte, false, false), "00:00:00:01");
    // skip_field ignores the field bit
    assert_eq!(av_timecode_make_smpte_tc_string2(AVRational::new(50, 1), smpte, false, true), "00:00:00:00");

    // 24h wrap is opt-in.
    let tc = AVTimecode { start: 0, flags: 0, rate: AVRational::new(25, 1), fps: 25 };
    assert_eq!(av_timecode_make_string(&tc, 25 * 3600), "01:00:00:00");
    let tc24 = AVTimecode { flags: AV_TIMECODE_FLAG_24HOURSMAX, ..tc };
    assert_eq!(av_timecode_make_string(&tc24, 25 * 3600 * 25), "01:00:00:00");

    // negative timecodes are only honored with ALLOWNEGATIVE.
    let tc = AVTimecode { start: 0, flags: 0, rate: AVRational::new(25, 1), fps: 25 };
    assert_eq!(av_timecode_make_string(&tc, -25), "00:00:01:00");
    let tcneg = AVTimecode { flags: AV_TIMECODE_FLAG_ALLOWNEGATIVE, ..tc };
    assert_eq!(av_timecode_make_string(&tcneg, -25), "-00:00:01:00");
}
