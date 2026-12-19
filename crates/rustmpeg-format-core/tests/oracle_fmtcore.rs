//! Oracle tests for the `libavformat` core ports in
//! `rustmpeg-format-core`: `format.c` (probe/lookup), `utils.c` (URL split,
//! frame filenames, hex, NTP), `demux.c` (compute_pkt_fields, rfps) and
//! `mux.c` (frac, interleaving, muxer packet fields).
//!
//! Every expected value is traced from the release/9.1 C control flow; the
//! `oracle_cli_*` tests additionally observe the installed ffmpeg 9.1 when
//! it is on PATH.

use std::path::Path;
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::demux::{
    DemuxContext, DemuxStream, MAX_REORDER_DELAY, MAX_STD_TIMEBASES, ParserContext,
    RELATIVE_TS_BASE, RfpsInfo, compute_frame_duration, compute_pkt_fields, ff_rfps_add_frame,
    ff_rfps_calculate, ff_wrap_timestamp, get_std_framerate, need_parsing, pts_wrap_behavior,
    select_from_pts_buffer, tb_unreliable,
};
use rustmpeg_format_core::format::{
    AVERROR_EAGAIN, AVFMT_EXPERIMENTAL, AVFMT_NOFILE, AVPROBE_SCORE_EXTENSION,
    AVPROBE_SCORE_MIME_BONUS, OutputFormatDesc, ProbeData, ProbeInputFormat, av_guess_codec,
    av_guess_format, av_match_ext, av_probe_input_buffer2, av_probe_input_format,
    av_probe_input_format2, av_probe_input_format3, ff_id3v2_match, ff_id3v2_tag_len, media_type,
};
use rustmpeg_format_core::mux::{
    AVFMT_AVOID_NEG_TS_DISABLED, AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE, AVFMT_TS_NONSTRICT,
    CHUNK_START, FFFrac, MuxContext, avoid_negative_ts_status, check_packet,
    compute_muxer_pkt_fields, ff_get_muxer_ts_offset, ff_interleave_add_packet,
    ff_interleave_packet_passthrough, ff_interleave_packet_per_dts, ff_interleaved_peek, frac_add,
    frac_init, guess_pkt_duration, handle_avoid_negative_ts, init_pts, interleave_compare_dts,
    prepare_input_packet,
};
use rustmpeg_format_core::url::{URLProtocol, UrlProtocolRegistry};
use rustmpeg_format_core::utils::{
    AV_FRAME_FILENAME_FLAGS_IGNORE_TRUNCATION, AV_FRAME_FILENAME_FLAGS_MULTIPLE, UrlSplit,
    av_filename_number_test, av_get_frame_filename, av_get_frame_filename2, av_url_split,
    ff_get_formatted_ntp_time, ff_hex_to_data, ff_is_http_proto, ff_parse_ntp_time,
};
use rustmpeg_util::frame::pkt_flag;

use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

const NOPTS: i64 = AV_NOPTS_VALUE;
const EINVAL: i32 = -22;

// ===========================================================================
// format.c
// ===========================================================================

#[test]
fn format_match_ext() {
    assert_eq!(av_match_ext(Some("a.tar.gz"), "gz"), 1);
    assert_eq!(av_match_ext(Some("a.wav"), "wav,aiff"), 1);
    assert_eq!(av_match_ext(Some("a.WAV"), "wav"), 1); // av_match_name is case-insensitive
    assert_eq!(av_match_ext(Some("noext"), "wav"), 0);
    assert_eq!(av_match_ext(None, "wav"), 0);
    assert_eq!(av_match_ext(Some("a.wav"), "-wav"), 0); // negated list entry
}

fn fmt(
    name: &'static str,
    ext: Option<&'static str>,
    mime: Option<&'static str>,
    flags: i32,
) -> OutputFormatDesc {
    OutputFormatDesc {
        name,
        extensions: ext,
        mime_type: mime,
        flags,
        video_codec: 0,
        audio_codec: 0,
        subtitle_codec: 0,
    }
}

#[test]
fn format_guess_format_scoring() {
    let muxers = [
        fmt("matroska", Some("mkv"), Some("video/x-matroska"), 0),
        fmt("mp4", Some("mp4,m4v"), Some("video/mp4"), 0),
        fmt("wav", Some("wav"), Some("audio/x-wav"), 0),
    ];

    // short_name match: +100
    assert_eq!(av_guess_format(Some("mp4"), None, None, &muxers), Some(1));
    // extension match: +5
    assert_eq!(av_guess_format(None, Some("x.mkv"), None, &muxers), Some(0));
    // mime match: +10
    assert_eq!(
        av_guess_format(None, None, Some("video/mp4"), &muxers),
        Some(1)
    );
    // all three: 100 + 10 + 5
    assert_eq!(
        av_guess_format(Some("wav"), Some("x.wav"), Some("audio/x-wav"), &muxers),
        Some(2)
    );
    // no signal at all: score 0 never beats score_max 0
    assert_eq!(
        av_guess_format(None, Some("x.unknown"), None, &muxers),
        None
    );

    // tie keeps the first registration (score > score_max is strict)
    let tied = [
        fmt("a", Some("bin"), None, 0),
        fmt("b", Some("bin"), None, 0),
    ];
    assert_eq!(av_guess_format(None, Some("x.bin"), None, &tied), Some(0));

    // experimental formats only participate when short_name is given
    let exp = [fmt("exp", Some("exp"), None, AVFMT_EXPERIMENTAL)];
    assert_eq!(av_guess_format(None, Some("x.exp"), None, &exp), None);
    assert_eq!(av_guess_format(Some("exp"), None, None, &exp), Some(0));
}

#[test]
fn format_guess_codec_and_segment_redirect() {
    let mut wav = fmt("wav", Some("wav"), None, 0);
    wav.audio_codec = AV_CODEC_ID_PCM_S16LE;
    wav.video_codec = 0;
    let muxers = [
        fmt("segment", None, None, 0),
        fmt("mpegts", Some("ts"), None, 0),
    ];
    let mut mpegts = muxers[1];
    mpegts.audio_codec = AV_CODEC_ID_MP2;

    assert_eq!(
        av_guess_codec(&wav, None, Some("x.wav"), None, media_type::AUDIO, &[wav]),
        AV_CODEC_ID_PCM_S16LE
    );
    assert_eq!(
        av_guess_codec(&wav, None, Some("x.wav"), None, media_type::VIDEO, &[wav]),
        0
    );
    // segment muxer redirects through av_guess_format(NULL, filename)
    assert_eq!(
        av_guess_codec(
            &muxers[0],
            None,
            Some("x.ts"),
            None,
            media_type::AUDIO,
            &[muxers[0], mpegts]
        ),
        AV_CODEC_ID_MP2
    );
}

fn probe_aaa(pd: &ProbeData<'_>) -> i32 {
    if pd.buf.starts_with(b"AAA") { 100 } else { 0 }
}

fn probe_bbb(pd: &ProbeData<'_>) -> i32 {
    if pd.buf.starts_with(b"BBB") { 100 } else { 0 }
}

fn probe_retry_until(pd: &ProbeData<'_>) -> i32 {
    if pd.buf.len() < 3000 {
        AVERROR_EAGAIN
    } else {
        80
    }
}

fn input(
    name: &'static str,
    ext: Option<&'static str>,
    mime: Option<&'static str>,
    flags: i32,
    probe: Option<fn(&ProbeData<'_>) -> i32>,
) -> ProbeInputFormat {
    ProbeInputFormat {
        name,
        extensions: ext,
        mime_type: mime,
        flags,
        read_probe: probe,
    }
}

#[test]
fn format_probe_basic_and_ties() {
    let formats = [
        input("a", Some("aaa"), None, 0, Some(probe_aaa)),
        input("b", Some("bbb"), None, 0, Some(probe_bbb)),
    ];
    let pd = ProbeData {
        filename: "x.aaa",
        buf: b"AAA....",
        mime_type: None,
    };
    assert_eq!(av_probe_input_format(&pd, true, &formats), Some(0));

    // equal scores: the C code sets fmt = NULL on score == score_max
    let tie = [
        input("a", None, None, 0, Some(probe_aaa)),
        input("b", None, None, 0, Some(probe_aaa)),
    ];
    let (winner, score) = av_probe_input_format3(&pd, true, &tie);
    assert_eq!(winner, None);
    assert_eq!(score, 100);

    // av_probe_input_format2 only accepts a strictly better score
    let mut score_max = 100;
    assert_eq!(
        av_probe_input_format2(&pd, true, &mut score_max, &formats),
        None
    );
    assert_eq!(score_max, 100);
    let mut score_max = 99;
    assert_eq!(
        av_probe_input_format2(&pd, true, &mut score_max, &formats),
        Some(0)
    );
    assert_eq!(score_max, 100);
}

#[test]
fn format_probe_extension_and_mime_bonus() {
    // read_probe present but 0 + extension match -> max(score, 1)
    let formats = [input(
        "a",
        Some("aaa"),
        Some("x/aaa"),
        0,
        Some(|_: &ProbeData<'_>| 0),
    )];
    let pd = ProbeData {
        filename: "x.aaa",
        buf: b"whatever",
        mime_type: Some("x/aaa"),
    };
    let (winner, score) = av_probe_input_format3(&pd, true, &formats);
    assert_eq!(winner, Some(0));
    assert_eq!(score, 1 + AVPROBE_SCORE_MIME_BONUS);

    // no read_probe: extension alone gives AVPROBE_SCORE_EXTENSION
    let formats = [input("a", Some("aaa"), None, 0, None)];
    let (winner, score) = av_probe_input_format3(&pd, true, &formats);
    assert_eq!(winner, Some(0));
    assert_eq!(score, AVPROBE_SCORE_EXTENSION);
    // ...but an ordinary file format is skipped when the input is not opened
    assert_eq!(av_probe_input_format3(&pd, false, &formats).0, None);

    // MIME bonus caps at AVPROBE_SCORE_MAX
    let pd = ProbeData {
        filename: "x.aaa",
        buf: b"AAA",
        mime_type: Some("x/aaa"),
    };
    let formats = [input("a", Some("aaa"), Some("x/aaa"), 0, Some(probe_aaa))];
    assert_eq!(av_probe_input_format3(&pd, true, &formats).1, 100);
}

#[test]
fn format_probe_is_opened_nofile_filter() {
    let formats = [
        input("mem", None, None, AVFMT_NOFILE, Some(probe_aaa)),
        input("file", None, None, 0, Some(probe_aaa)),
    ];
    let pd = ProbeData {
        filename: "",
        buf: b"AAA",
        mime_type: None,
    };
    // !is_opened == !(flags & NOFILE): opened -> NOFILE format skipped
    assert_eq!(av_probe_input_format(&pd, true, &formats), Some(1));
    // not opened -> the ordinary file format is skipped
    assert_eq!(av_probe_input_format(&pd, false, &formats), Some(0));
}

fn id3v2_header(tag_size: u32, footer: bool) -> Vec<u8> {
    let mut h = vec![b'I', b'D', b'3', 4, 0, u8::from(footer), 0, 0, 0, 0];
    h[6] = ((tag_size >> 21) & 0x7f) as u8;
    h[7] = ((tag_size >> 14) & 0x7f) as u8;
    h[8] = ((tag_size >> 7) & 0x7f) as u8;
    h[9] = (tag_size & 0x7f) as u8;
    h
}

#[test]
fn format_probe_id3v2_strip_and_caps() {
    // ff_id3v2_match/tag_len: 100-byte tag + 10-byte header
    let mut data = id3v2_header(100, false);
    assert!(ff_id3v2_match(&data, b"ID3\0"));
    assert_eq!(ff_id3v2_tag_len(&data), 110);
    data.extend_from_slice(&[0u8; 100]);
    data.extend_from_slice(b"AAA");
    data.resize(300, 0);

    let formats = [input("a", None, None, 0, Some(probe_aaa))];
    let (winner, score) = av_probe_input_format3(
        &ProbeData {
            filename: "",
            buf: &data,
            mime_type: None,
        },
        true,
        &formats,
    );
    assert_eq!(winner, Some(0));
    assert_eq!(score, 100);

    // ID3 tag almost larger than the probe buffer: extension score halves
    let mut data = id3v2_header(100, false);
    data.extend_from_slice(&[0u8; 100]);
    data.extend_from_slice(b"AAA");
    data.resize(150, 0);
    let formats = [input(
        "a",
        Some("aaa"),
        None,
        0,
        Some(|_: &ProbeData<'_>| 0),
    )];
    let (winner, score) = av_probe_input_format3(
        &ProbeData {
            filename: "x.aaa",
            buf: &data,
            mime_type: None,
        },
        true,
        &formats,
    );
    assert_eq!(winner, Some(0));
    assert_eq!(score, AVPROBE_SCORE_EXTENSION / 2 - 1);

    // ID3 tag bigger than PROBE_BUF_MAX: extension score is not halved but
    // the overall max is capped only for ID3_GREATER_PROBE
    let mut data = id3v2_header(0x0fff_ffff, false);
    data.extend_from_slice(b"AAA");
    let formats = [input(
        "a",
        Some("aaa"),
        None,
        0,
        Some(|_: &ProbeData<'_>| 0),
    )];
    let (_, score) = av_probe_input_format3(
        &ProbeData {
            filename: "x.aaa",
            buf: &data,
            mime_type: None,
        },
        true,
        &formats,
    );
    assert_eq!(score, AVPROBE_SCORE_EXTENSION);
}

#[test]
fn format_probe_buffer_retries_undecided_and_rewinds() {
    let data: Vec<u8> = (0..10000u32).map(|i| (i & 0xff) as u8).collect();
    let mut io = AVIOContext::ffio_init_read_context(data.clone(), data.len() as i32);
    let formats = [input("retry", None, None, 0, Some(probe_retry_until))];
    let mut fmt = None;
    // probe sizes double from 2048; at 4096 the callback scores 80 > RETRY
    let score = av_probe_input_buffer2(&mut io, &mut fmt, None, 0, 0, &formats);
    assert_eq!(fmt, Some(0));
    assert_eq!(score, 80);
    // ffio_rewind_with_probe_data leaves the probed bytes readable
    assert_eq!(io.avio_tell(), 0);
    let mut out = vec![0u8; data.len()];
    assert_eq!(io.avio_read(&mut out), data.len() as i32);
    assert_eq!(out, data);
}

#[test]
fn format_probe_buffer_no_format_is_invalid_data() {
    let data = vec![0u8; 4096];
    let mut io = AVIOContext::ffio_init_read_context(data.clone(), data.len() as i32);
    let formats = [input("none", None, None, 0, Some(|_: &ProbeData<'_>| 0))];
    let mut fmt = None;
    let ret = av_probe_input_buffer2(&mut io, &mut fmt, None, 0, 0, &formats);
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(fmt, None);
}

// ===========================================================================
// utils.c
// ===========================================================================

fn split(url: &str) -> UrlSplit {
    av_url_split(url, 64, 64, 64, 64)
}

#[test]
fn utils_url_split() {
    assert_eq!(
        split("http://user:pass@example.com:8080/path?q=1#frag"),
        UrlSplit {
            proto: "http".into(),
            authorization: "user:pass".into(),
            hostname: "example.com".into(),
            port: 8080,
            path: "/path?q=1#frag".into(),
        }
    );
    assert_eq!(
        split("https://[::1]:9000/x"),
        UrlSplit {
            proto: "https".into(),
            authorization: String::new(),
            hostname: "::1".into(),
            port: 9000,
            path: "/x".into(),
        }
    );
    // no protocol: plain filename goes to path, port stays -1
    assert_eq!(
        split("file.wav"),
        UrlSplit {
            proto: String::new(),
            authorization: String::new(),
            hostname: String::new(),
            port: -1,
            path: "file.wav".into(),
        }
    );
    assert_eq!(
        split("file:///C:/x.wav"),
        UrlSplit {
            proto: "file".into(),
            authorization: String::new(),
            hostname: String::new(),
            port: -1,
            path: "/C:/x.wav".into(),
        }
    );
    // multiple '@': each round overwrites authorization with the segment
    assert_eq!(
        split("http://a@b@c/d"),
        UrlSplit {
            proto: "http".into(),
            authorization: "b".into(),
            hostname: "c".into(),
            port: -1,
            path: "/d".into(),
        }
    );
    // fixed-size truncation mirrors av_strlcpy
    assert_eq!(
        av_url_split("http://example.com/path", 3, 0, 4, 2),
        UrlSplit {
            proto: "ht".into(),
            authorization: String::new(),
            hostname: "exa".into(),
            port: -1,
            path: "/".into(),
        }
    );
}

#[test]
fn utils_frame_filename() {
    fn cstr(buf: &[u8]) -> &str {
        let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        std::str::from_utf8(&buf[..n]).unwrap()
    }
    let mut buf = [0u8; 32];
    assert_eq!(av_get_frame_filename2(&mut buf, "out%03d.wav", 7, 0), 0);
    assert_eq!(cstr(&buf), "out007.wav");

    assert_eq!(av_get_frame_filename(&mut buf, "x%dy", 1), 0);
    assert_eq!(cstr(&buf), "x1y");

    // negative numbers get one extra column (C: nd += 1 before printf)
    assert_eq!(av_get_frame_filename2(&mut buf, "%05d", -3, 0), 0);
    assert_eq!(cstr(&buf), "-00003");

    // %% does not count as a %d
    assert_eq!(av_get_frame_filename2(&mut buf, "%%d", 1, 0), -1);
    // two %d only with the MULTIPLE flag
    assert_eq!(av_get_frame_filename2(&mut buf, "%d%d", 1, 0), -1);
    assert_eq!(
        av_get_frame_filename2(&mut buf, "%d%d", 1, AV_FRAME_FILENAME_FLAGS_MULTIPLE),
        0
    );
    // unknown conversion
    assert_eq!(av_get_frame_filename2(&mut buf, "%x", 1, 0), -1);
    // no %d at all
    assert_eq!(av_get_frame_filename2(&mut buf, "plain", 1, 0), -1);

    // truncation fails unless IGNORE_TRUNCATION
    let mut small = [0u8; 8];
    assert_eq!(av_get_frame_filename2(&mut small, "abcdefgh%d", 1, 0), -1);
    assert_eq!(
        av_get_frame_filename2(
            &mut small,
            "abcdefgh%d",
            1,
            AV_FRAME_FILENAME_FLAGS_IGNORE_TRUNCATION
        ),
        0
    );
    assert_eq!(std::str::from_utf8(&small[..7]).unwrap(), "abcdefg");
}

#[test]
fn utils_filename_number_test() {
    assert_eq!(av_filename_number_test(Some("x%d")), 1);
    assert_eq!(av_filename_number_test(Some("x%03d")), 1);
    assert_eq!(av_filename_number_test(Some("x")), 0);
    assert_eq!(av_filename_number_test(Some("x%d%d")), 0);
    assert_eq!(av_filename_number_test(Some("x%x")), 0);
    assert_eq!(av_filename_number_test(None), 0);
}

#[test]
fn utils_hex_to_data() {
    let mut data = [0u8; 8];
    assert_eq!(ff_hex_to_data(Some(&mut data), "0A ff 10"), 3);
    assert_eq!(&data[..3], &[0x0a, 0xff, 0x10]);

    let mut data = [0u8; 8];
    assert_eq!(ff_hex_to_data(Some(&mut data), "abc"), 1); // odd nibble dropped
    assert_eq!(data[0], 0xab);

    let mut data = [0u8; 8];
    assert_eq!(ff_hex_to_data(Some(&mut data), "zz"), 0);

    assert_eq!(ff_hex_to_data(None, "deadbeef"), 4);
}

#[test]
fn utils_ntp_time() {
    assert_eq!(ff_get_formatted_ntp_time(1_000_000), 1 << 32);
    assert_eq!(ff_parse_ntp_time(1 << 32), 1_000_000);
    // 0.5 s: 500000*0xFFFFFFFF/1000000 = 2147483647 (truncated)
    assert_eq!(ff_get_formatted_ntp_time(500_000), 2_147_483_647);
    assert_eq!(ff_parse_ntp_time(2_147_483_647), 499_999);
    // 1.5 s
    assert_eq!(
        ff_get_formatted_ntp_time(1_500_000),
        (1 << 32) | 2_147_483_647
    );
    assert_eq!(ff_parse_ntp_time((1 << 32) | 2_147_483_647), 1_499_999);
}

static HTTP_PROTOCOL: URLProtocol = URLProtocol {
    name: "http",
    flags: 0,
    default_whitelist: None,
    url_open: None,
    url_read: None,
    url_write: None,
    url_seek: None,
    url_close: None,
    url_read_pause: None,
    url_read_seek: None,
    url_get_file_handle: None,
    url_check: None,
    url_get_short_seek: None,
};

#[test]
fn utils_is_http_proto() {
    let mut registry = UrlProtocolRegistry::with_default_protocols();
    registry.register(&HTTP_PROTOCOL);
    assert!(ff_is_http_proto("http://example.com/x", &registry));
    assert!(!ff_is_http_proto("file:///x", &registry));
    assert!(!ff_is_http_proto("x.wav", &registry)); // falls back to the file protocol
    let empty = UrlProtocolRegistry::new();
    assert!(!ff_is_http_proto("http://example.com/x", &empty));
}

// ===========================================================================
// demux.c
// ===========================================================================

fn video_stream(codec_id: i32) -> DemuxStream {
    let mut st = DemuxStream::new(0);
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = codec_id;
    st.time_base = AVRational::new(1, 90000);
    st
}

#[test]
fn demux_wrap_timestamp() {
    let mut st = video_stream(0);
    st.pts_wrap_bits = 33;
    st.pts_wrap_reference = 1000;
    st.pts_wrap_behavior = pts_wrap_behavior::ADD_OFFSET;
    assert_eq!(ff_wrap_timestamp(&st, 500), 500 + (1i64 << 33));
    assert_eq!(ff_wrap_timestamp(&st, 1500), 1500);
    assert_eq!(ff_wrap_timestamp(&st, NOPTS), NOPTS);

    st.pts_wrap_behavior = pts_wrap_behavior::SUB_OFFSET;
    assert_eq!(ff_wrap_timestamp(&st, 1000), 1000 - (1i64 << 33));
    assert_eq!(ff_wrap_timestamp(&st, 999), 999);

    st.pts_wrap_behavior = pts_wrap_behavior::IGNORE;
    assert_eq!(ff_wrap_timestamp(&st, 500), 500);
}

#[test]
fn demux_std_framerate_table() {
    assert_eq!(get_std_framerate(0), 1001);
    assert_eq!(get_std_framerate(359), 360 * 1001);
    assert_eq!(get_std_framerate(360), 31 * 1001 * 12);
    assert_eq!(get_std_framerate(389), 60 * 1001 * 12);
    assert_eq!(get_std_framerate(390), 80 * 1001 * 12);
    assert_eq!(get_std_framerate(392), 240 * 1001 * 12);
    assert_eq!(get_std_framerate(393), 24 * 1000 * 12);
    assert_eq!(
        get_std_framerate(MAX_STD_TIMEBASES as i32 - 1),
        48 * 1000 * 12
    );
}

#[test]
fn demux_tb_unreliable() {
    let mut st = video_stream(AV_CODEC_ID_MPEG4);
    st.time_base = AVRational::new(1, 90000);
    assert_eq!(tb_unreliable(0, &st), 1); // den >= 101*num

    st.time_base = AVRational::new(1001, 30000);
    assert_eq!(tb_unreliable(0, &st), 0);

    st.time_base = AVRational::new(1, 4);
    assert_eq!(tb_unreliable(0, &st), 1); // den < 5*num

    st.time_base = AVRational::new(1, 25);
    assert_eq!(tb_unreliable(0, &st), 0);

    // audio (or NOHEADER) uses {0,1}
    st.codecpar.codec_type = media_type::AUDIO;
    st.time_base = AVRational::new(1, 48000);
    assert_eq!(tb_unreliable(0, &st), 1);

    // H264 is always unreliable
    let mut st = video_stream(AV_CODEC_ID_H264);
    st.time_base = AVRational::new(1001, 30000);
    assert_eq!(tb_unreliable(0, &st), 1);

    // codec framerate takes precedence over time_base
    let mut st = video_stream(AV_CODEC_ID_MPEG4);
    st.time_base = AVRational::new(1, 90000);
    st.avctx.framerate = AVRational::new(25, 1);
    assert_eq!(tb_unreliable(0, &st), 0);
}

#[test]
fn demux_select_from_pts_buffer() {
    // one-in-one-out codec: no reorder logic, fallback to pts_buffer[0]
    let mut st = video_stream(AV_CODEC_ID_MPEG2VIDEO);
    let mut buf = [NOPTS; MAX_REORDER_DELAY + 1];
    buf[0] = 42;
    assert_eq!(select_from_pts_buffer(&mut st, &mut buf, NOPTS), 42);
    assert_eq!(select_from_pts_buffer(&mut st, &mut buf, 7), 7);

    // H264 with decode delay: score-based pick when dts is unknown
    let mut st = video_stream(AV_CODEC_ID_H264);
    st.avctx.has_b_frames = 2;
    let mut buf = [NOPTS; MAX_REORDER_DELAY + 1];
    buf[0] = 30;
    buf[1] = 20;
    st.pts_reorder_error[0] = 10;
    st.pts_reorder_error_count[0] = 2; // score 5
    st.pts_reorder_error[1] = 2;
    st.pts_reorder_error_count[1] = 1; // score 2 -> best
    assert_eq!(select_from_pts_buffer(&mut st, &mut buf, NOPTS), 20);

    // known dts: error accumulators update on every valid buffer entry
    let mut st = video_stream(AV_CODEC_ID_H264);
    st.avctx.has_b_frames = 2;
    let mut buf = [NOPTS; MAX_REORDER_DELAY + 1];
    buf[0] = 30;
    buf[1] = 20;
    assert_eq!(select_from_pts_buffer(&mut st, &mut buf, 25), 25);
    assert_eq!(st.pts_reorder_error[0], 5);
    assert_eq!(st.pts_reorder_error_count[0], 1);
    assert_eq!(st.pts_reorder_error[1], 5);
    assert_eq!(st.pts_reorder_error_count[1], 1);

    // second pass accumulates: |31-26|+5 = 10
    buf[0] = 31;
    buf[1] = 21;
    assert_eq!(select_from_pts_buffer(&mut st, &mut buf, 26), 26);
    assert_eq!(st.pts_reorder_error[0], 10);
    assert_eq!(st.pts_reorder_error_count[0], 2);
}

#[test]
fn demux_compute_frame_duration_video() {
    let mut st = video_stream(AV_CODEC_ID_MPEG4);
    st.r_frame_rate = AVRational::new(25, 1);
    let pkt = AVPacket::new(b"");
    assert_eq!(compute_frame_duration(&st, None, &pkt, false), (1, 25));

    // a parser disables the r_frame_rate shortcut only when the codec
    // framerate is known
    let pc = ParserContext::default();
    st.avctx.framerate = AVRational::new(30, 1);
    assert_eq!(compute_frame_duration(&st, Some(&pc), &pkt, false), (1, 30));

    // time base finer than 1/1000 but no codec framerate: the framerate
    // branch runs with {0,1} and av_reduce(1, 0) yields {1,0}
    st.r_frame_rate = AVRational::new(0, 0);
    st.avctx.framerate = AVRational::new(0, 1);
    st.time_base = AVRational::new(1, 2000);
    assert_eq!(compute_frame_duration(&st, None, &pkt, false), (1, 0));

    // with a known codec framerate the time base itself is used when it is
    // coarser than 1/1000
    st.time_base = AVRational::new(1, 500);
    st.avctx.framerate = AVRational::new(1000, 1);
    assert_eq!(compute_frame_duration(&st, None, &pkt, false), (1, 500));

    // MPEG-2 fields: 1001/30000 framerate, ticks_per_frame 2, repeat_pict 1
    let mut st = video_stream(AV_CODEC_ID_MPEG2VIDEO);
    st.avctx.framerate = AVRational::new(30000, 1001);
    let pc = ParserContext {
        repeat_pict: 1,
        ..ParserContext::default()
    };
    assert_eq!(
        compute_frame_duration(&st, Some(&pc), &pkt, false),
        (1001, 30000)
    );

    // without a parser, interlaced-capable codecs leave it undefined
    assert_eq!(compute_frame_duration(&st, None, &pkt, false), (0, 0));
}

#[test]
fn demux_compute_frame_duration_audio() {
    let mut st = DemuxStream::new(0);
    st.codecpar.codec_type = media_type::AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
    st.codecpar.sample_rate = 48000;
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.block_align = 4;
    st.time_base = AVRational::new(1, 48000);
    let pkt = AVPacket::new(&[0u8; 4096]);
    assert_eq!(
        compute_frame_duration(&st, None, &pkt, false),
        (1024, 48000)
    );

    // avctx_inited uses the opened context's parameters instead
    st.avctx_inited = true;
    st.avctx.par = st.codecpar.clone();
    st.avctx.par.sample_rate = 44100;
    assert_eq!(
        compute_frame_duration(&st, None, &pkt, false),
        (1024, 44100)
    );
}

#[test]
fn demux_compute_pkt_fields_nofillin() {
    let mut ctx = DemuxContext::new();
    ctx.new_stream();
    ctx.flags = rustmpeg_format_core::context::flags::NOFILLIN;
    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 5;
    pkt.dts = 3;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);
    assert_eq!(pkt.pts, 5);
    assert_eq!(pkt.dts, 3);
}

#[test]
fn demux_compute_pkt_fields_audio_simple() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
    st.codecpar.sample_rate = 48000;
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.block_align = 4;
    st.time_base = AVRational::new(1, 48000);

    let mut pkt = AVPacket::new(&[0u8; 4096]);
    pkt.pts = 0;
    pkt.dts = 0;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);

    assert_eq!(pkt.pts, 0);
    assert_eq!(pkt.dts, 0);
    assert_eq!(pkt.duration, 1024);
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY); // PCM is intra-only
    let st = &ctx.streams[0];
    assert_eq!(st.cur_dts, 1024);
    assert_eq!(st.first_dts, 0);
    assert_eq!(st.start_time, 0);
}

#[test]
fn demux_compute_pkt_fields_video_delayed() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    st.time_base = AVRational::new(1, 90000);
    st.avctx.has_b_frames = 1;
    st.avctx.framerate = AVRational::new(30, 1);

    let pc = ParserContext {
        pict_type: rustmpeg_util::frame::picture_type::P,
        ..ParserContext::default()
    };
    let mut pkt = AVPacket::new(b"frame");
    let next_dts = RELATIVE_TS_BASE + 1500;
    let next_pts = 4000;
    compute_pkt_fields(&mut ctx, 0, Some(&pc), &mut pkt, next_dts, next_pts);

    assert_eq!(pkt.duration, 1500); // 1/60 in 1/90000
    assert_eq!(pkt.pts, next_dts);
    assert_eq!(pkt.dts, RELATIVE_TS_BASE);
    let st = &ctx.streams[0];
    assert_eq!(st.cur_dts, RELATIVE_TS_BASE + 1500);
    assert_eq!(st.last_IP_duration, 1500);
    assert_eq!(st.last_IP_pts, next_dts);
    assert_eq!(st.pts_buffer[0], NOPTS);
    assert_eq!(st.pts_buffer[1], next_dts);
}

#[test]
fn demux_compute_pkt_fields_mpegps_discards_equal_dts_pts() {
    let mut ctx = DemuxContext::new();
    ctx.iformat_name = "mpeg".into();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    st.time_base = AVRational::new(1, 90000);
    st.avctx.has_b_frames = 1;

    let pc = ParserContext {
        pict_type: rustmpeg_util::frame::picture_type::P,
        ..ParserContext::default()
    };
    let mut pkt = AVPacket::new(b"frame");
    pkt.pts = 1000;
    pkt.dts = 1000;
    pkt.duration = 3000;
    compute_pkt_fields(&mut ctx, 0, Some(&pc), &mut pkt, NOPTS, NOPTS);

    // equal dts/pts with presentation delay: dts is dropped, then the
    // delayed path rebuilds it from cur_dts (RELATIVE_TS_BASE)
    assert_eq!(pkt.pts, 1000);
    assert_eq!(pkt.dts, RELATIVE_TS_BASE);
    let st = &ctx.streams[0];
    assert_eq!(st.cur_dts, RELATIVE_TS_BASE + 3000);
    assert_eq!(st.first_dts, NOPTS);
    assert_eq!(st.start_time, NOPTS);

    // mov/mp4 keeps the dts instead
    let mut ctx = DemuxContext::new();
    ctx.iformat_name = "mov,mp4,m4a,3gp,3g2,mj2".into();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    st.time_base = AVRational::new(1, 90000);
    st.avctx.has_b_frames = 1;
    let mut pkt = AVPacket::new(b"frame");
    pkt.pts = 1000;
    pkt.dts = 1000;
    pkt.duration = 3000;
    compute_pkt_fields(&mut ctx, 0, Some(&pc), &mut pkt, NOPTS, NOPTS);
    assert_eq!(pkt.dts, 1000);
}

#[test]
fn demux_compute_pkt_fields_pts_wrap() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::DATA;
    st.time_base = AVRational::new(1, 90000);
    st.pts_wrap_bits = 33;

    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 100;
    pkt.dts = (1i64 << 32) + 200;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);
    // cur_dts is relative -> dts is wrapped down by 2^33
    assert_eq!(pkt.dts, (1i64 << 32) + 200 - (1i64 << 33));
    assert_eq!(pkt.pts, 100);
    assert_eq!(ctx.streams[0].cur_dts, pkt.dts);
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY); // DATA is always key

    // non-relative cur_dts: pts is bumped instead when dts is not beyond it
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::DATA;
    st.time_base = AVRational::new(1, 90000);
    st.pts_wrap_bits = 33;
    st.cur_dts = 1000;
    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 100;
    pkt.dts = (1i64 << 32) + 200;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);
    assert_eq!(pkt.pts, 100 + (1i64 << 33));
}

#[test]
fn demux_compute_pkt_fields_dts_order_check() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG4;
    st.time_base = AVRational::new(1, 1000);
    st.avctx.framerate = AVRational::new(25, 1);
    st.pts_wrap_bits = 64;

    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 10;
    pkt.dts = 10;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);
    assert_eq!(ctx.streams[0].last_dts_for_order_check, 10);
    assert_eq!(ctx.streams[0].dts_misordered, 0);

    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 5;
    pkt.dts = 5;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);
    assert_eq!(ctx.streams[0].dts_misordered, 1);
}

#[test]
fn demux_compute_pkt_fields_ign_dts() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::DATA;
    st.time_base = AVRational::new(1, 1000);
    st.pts_wrap_bits = 64;
    ctx.flags = rustmpeg_format_core::context::flags::IGNDTS;

    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 10;
    pkt.dts = 5;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);
    // dts dropped by IGNDTS, then rebuilt from pts in the interpolation path
    assert_eq!(pkt.dts, 10);
}

#[test]
fn demux_compute_pkt_fields_parse_timestamps_offset() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    st.time_base = AVRational::new(1, 1000);
    st.avctx.framerate = AVRational::new(25, 1);
    st.need_parsing = need_parsing::TIMESTAMPS;

    let pc = ParserContext {
        offset: 1000,
        ..ParserContext::default()
    };
    let mut pkt = AVPacket::new(&[0u8; 1000]);
    pkt.pts = 2000;
    pkt.dts = 1000;
    pkt.duration = 500;
    compute_pkt_fields(&mut ctx, 0, Some(&pc), &mut pkt, NOPTS, NOPTS);
    // offset = av_rescale(1000, 500, 1000) = 500
    assert_eq!(pkt.pts, 2500);
    assert_eq!(pkt.dts, 1500);
    assert_eq!(ctx.streams[0].cur_dts, 2000);
    assert_eq!(ctx.streams[0].start_time, 2500);
}

#[test]
fn demux_compute_pkt_fields_initial_durations() {
    let mut ctx = DemuxContext::new();
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type::AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_MP3;
    st.time_base = AVRational::new(1, 1000);
    st.first_dts = 0;

    // first queued packet has no timestamps, second carries first_dts
    ctx.queue_packet(AVPacket::new(b"a"));
    let mut second = AVPacket::new(b"b");
    second.dts = 0;
    second.pts = 0;
    ctx.queue_packet(second);

    let mut pkt = AVPacket::new(b"c");
    pkt.duration = 100;
    compute_pkt_fields(&mut ctx, 0, None, &mut pkt, NOPTS, NOPTS);

    let st = &ctx.streams[0];
    assert!(st.update_initial_durations_done);
    assert_eq!(st.first_dts, -100);
    let first = &ctx.packet_buffer[0];
    assert_eq!(first.pkt.dts, -100);
    assert_eq!(first.pkt.pts, -100);
    assert_eq!(first.pkt.duration, 100);
    let second = &ctx.packet_buffer[1];
    assert_eq!(second.pkt.dts, 0);
    assert_eq!(second.pkt.duration, 0);
}

#[test]
fn demux_rfps_25fps_roundtrip() {
    let mut st = video_stream(AV_CODEC_ID_MPEG4);
    st.time_base = AVRational::new(1, 1000);
    let mut info = RfpsInfo::default();

    for i in 0..=10 {
        assert_eq!(ff_rfps_add_frame(&mut st, &mut info, i * 40), 0);
    }
    assert_eq!(info.duration_count, 10);
    assert_eq!(info.rfps_duration_sum, 400);
    assert_eq!(info.duration_gcd, 40);
    // index 299 is 25 fps (300*1001 / (12*1001)); the accumulated error is
    // float-rounding noise, not an exact zero
    let errors = info.duration_error.as_ref().unwrap();
    assert!(errors[0][1][299].abs() < 1e-20, "{}", errors[0][1][299]);

    let mut ctx = DemuxContext::new();
    ctx.streams.push(st);
    let mut infos = [info];
    ff_rfps_calculate(&mut ctx, &mut infos);
    assert_eq!(ctx.streams[0].r_frame_rate, AVRational::new(25, 1));
    assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(25, 1));
    assert_eq!(infos[0].duration_count, 0);
    assert_eq!(infos[0].rfps_duration_sum, 0);
    assert_eq!(infos[0].last_dts, NOPTS);
}

// ===========================================================================
// mux.c
// ===========================================================================

#[test]
fn mux_frac() {
    let mut f = FFFrac::default();
    frac_init(&mut f, 0, 0, 10); // 0 + 0.5
    assert_eq!(
        f,
        FFFrac {
            val: 0,
            num: 5,
            den: 10
        }
    );
    frac_init(&mut f, 0, 6, 10); // 1.1 -> val 1, num 1
    assert_eq!(
        f,
        FFFrac {
            val: 1,
            num: 1,
            den: 10
        }
    );
    frac_add(&mut f, 7); // num 8 -> val 1, num 8
    assert_eq!(
        f,
        FFFrac {
            val: 1,
            num: 8,
            den: 10
        }
    );
    frac_add(&mut f, 5); // num 13 -> val 2, num 3
    assert_eq!(
        f,
        FFFrac {
            val: 2,
            num: 3,
            den: 10
        }
    );
    frac_add(&mut f, -5); // num -2 -> val 1, num 8
    assert_eq!(
        f,
        FFFrac {
            val: 1,
            num: 8,
            den: 10
        }
    );
}

#[test]
fn mux_init_pts() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 48000));
    st.codecpar.codec_type = media_type::AUDIO;
    st.codecpar.sample_rate = 48000;
    assert_eq!(init_pts(&mut ctx), 0);
    // frac_init(0, 0, 48000): num += 24000
    assert_eq!(
        ctx.streams[0].priv_pts,
        FFFrac {
            val: 0,
            num: 24000,
            den: 48000
        }
    );
    assert_eq!(ctx.avoid_negative_ts, AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE);
    assert_eq!(
        ctx.avoid_negative_ts_status,
        avoid_negative_ts_status::UNKNOWN
    );

    // AVFMT_TS_NEGATIVE disables the shifting
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    ctx.oformat_flags = rustmpeg_format_core::mux::AVFMT_TS_NEGATIVE;
    assert_eq!(init_pts(&mut ctx), 0);
    assert_eq!(ctx.avoid_negative_ts, AVFMT_AVOID_NEG_TS_DISABLED);
    assert_eq!(
        ctx.avoid_negative_ts_status,
        avoid_negative_ts_status::DISABLED
    );

    // audio without sample rate: den 0 -> AVERROR_INVALIDDATA
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::AUDIO;
    assert_eq!(
        init_pts(&mut ctx),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
}

#[test]
fn mux_interleave_compare() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    let st = ctx.new_stream(AVRational::new(1, 48000));
    st.codecpar.codec_type = media_type::AUDIO;

    let mut video = AVPacket::new(b"v");
    video.stream_index = 0;
    video.dts = 1000; // 1 s
    let mut audio = AVPacket::new(b"a");
    audio.stream_index = 1;
    audio.dts = 48000; // 1 s

    // equal times: lower stream index first -> video (0) before audio (1)
    assert!(interleave_compare_dts(&ctx.streams, 0, &audio, &video));
    assert!(!interleave_compare_dts(&ctx.streams, 0, &video, &audio));

    // 2 s vs 1 s: audio is earlier -> compare(video, audio) is true
    video.dts = 2000;
    assert!(interleave_compare_dts(&ctx.streams, 0, &video, &audio));
    assert!(!interleave_compare_dts(&ctx.streams, 0, &audio, &video));
}

#[test]
fn mux_interleave_add_orders_by_dts() {
    let mut ctx = MuxContext::new();
    ctx.new_stream(AVRational::new(1, 100));
    ctx.new_stream(AVRational::new(1, 1000));

    let mut v1 = AVPacket::new(b"v1");
    v1.stream_index = 0;
    v1.dts = 100; // 1 s
    ff_interleave_add_packet(&mut ctx, &mut v1).unwrap();
    assert_eq!(v1.size(), 0); // moved out

    let mut a1 = AVPacket::new(b"a1");
    a1.stream_index = 1;
    a1.dts = 500; // 0.5 s
    ff_interleave_add_packet(&mut ctx, &mut a1).unwrap();

    let mut v2 = AVPacket::new(b"v2");
    v2.stream_index = 0;
    v2.dts = 200; // 2 s
    ff_interleave_add_packet(&mut ctx, &mut v2).unwrap();

    let mut a2 = AVPacket::new(b"a2");
    a2.stream_index = 1;
    a2.dts = 1500; // 1.5 s
    ff_interleave_add_packet(&mut ctx, &mut a2).unwrap();

    // C inserts after the stream's own last packet but before later packets:
    // [a1, v1, a2, v2]
    let order: Vec<i32> = ctx
        .packet_buffer
        .iter()
        .map(|e| e.pkt.stream_index)
        .collect();
    assert_eq!(order, vec![1, 0, 1, 0]);
    let data: Vec<Vec<u8>> = ctx
        .packet_buffer
        .iter()
        .map(|e| e.pkt.data().to_vec())
        .collect();
    assert_eq!(
        data,
        vec![
            b"a1".to_vec(),
            b"v1".to_vec(),
            b"a2".to_vec(),
            b"v2".to_vec()
        ]
    );
}

#[test]
fn mux_interleave_chunking() {
    let mut ctx = MuxContext::new();
    ctx.max_chunk_size = 100;
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;

    let mut p1 = AVPacket::new(&[0u8; 60]);
    p1.stream_index = 0;
    p1.dts = 0;
    ff_interleave_add_packet(&mut ctx, &mut p1).unwrap();
    assert_eq!(ctx.streams[0].interleaver_chunk_size, 60);
    assert_eq!(ctx.packet_buffer[0].pkt.flags & CHUNK_START, 0);

    let mut p2 = AVPacket::new(&[0u8; 60]);
    p2.stream_index = 0;
    p2.dts = 10;
    ff_interleave_add_packet(&mut ctx, &mut p2).unwrap();
    assert_eq!(ctx.streams[0].interleaver_chunk_size, 0);
    assert_eq!(ctx.packet_buffer[1].pkt.flags & CHUNK_START, CHUNK_START);

    let mut p3 = AVPacket::new(&[0u8; 50]);
    p3.stream_index = 0;
    p3.dts = 20;
    ff_interleave_add_packet(&mut ctx, &mut p3).unwrap();
    assert_eq!(ctx.streams[0].interleaver_chunk_size, 50);
}

#[test]
fn mux_interleave_compare_audio_preload() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    let st = ctx.new_stream(AVRational::new(1, 48000));
    st.codecpar.codec_type = media_type::AUDIO;

    let mut video = AVPacket::new(b"v");
    video.stream_index = 0;
    video.dts = 1000; // 1 s
    let mut audio = AVPacket::new(b"a");
    audio.stream_index = 1;
    audio.dts = 48000; // 1 s

    // equal timestamps: tie-break by stream index (audio 1 is not < video 0)
    assert!(!interleave_compare_dts(&ctx.streams, 0, &video, &audio));
    // audio preload shifts audio 0.5 s earlier -> compare(video, audio) true
    assert!(interleave_compare_dts(
        &ctx.streams,
        500_000,
        &video,
        &audio
    ));
    assert!(!interleave_compare_dts(
        &ctx.streams,
        500_000,
        &audio,
        &video
    ));
}

#[test]
fn mux_interleave_chunked_inserts_after_stream_tail() {
    let mut ctx = MuxContext::new();
    ctx.max_chunk_size = 100;
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::AUDIO;

    let mut p1 = AVPacket::new(&[0u8; 60]);
    p1.stream_index = 0;
    p1.dts = 0;
    ff_interleave_add_packet(&mut ctx, &mut p1).unwrap();

    let mut a1 = AVPacket::new(b"a1");
    a1.stream_index = 1;
    a1.dts = -100;
    ff_interleave_add_packet(&mut ctx, &mut a1).unwrap();
    let mut a2 = AVPacket::new(b"a2");
    a2.stream_index = 1;
    a2.dts = -50;
    ff_interleave_add_packet(&mut ctx, &mut a2).unwrap();
    let mut a3 = AVPacket::new(b"a3");
    a3.stream_index = 1;
    a3.dts = 1000;
    ff_interleave_add_packet(&mut ctx, &mut a3).unwrap();
    // this one exceeds max_chunk_size and gets CHUNK_START, so it goes
    // through the compare path and lands after p1
    let mut a4 = AVPacket::new(&[0u8; 100]);
    a4.stream_index = 1;
    a4.dts = 2000;
    ff_interleave_add_packet(&mut ctx, &mut a4).unwrap();

    // p1 is no longer the tail; a fresh non-CHUNK_START packet of stream 0
    // is inserted directly after it without reordering.
    let mut p2 = AVPacket::new(b"p2");
    p2.stream_index = 0;
    p2.dts = 5;
    ff_interleave_add_packet(&mut ctx, &mut p2).unwrap();

    let data: Vec<Vec<u8>> = ctx
        .packet_buffer
        .iter()
        .map(|e| e.pkt.data().to_vec())
        .collect();
    assert_eq!(
        data,
        vec![
            b"a1".to_vec(),
            b"a2".to_vec(),
            b"a3".to_vec(),
            vec![0u8; 60],
            b"p2".to_vec(),
            vec![0u8; 100],
        ]
    );
}

#[test]
fn mux_interleave_per_dts_flush() {
    let mut ctx = MuxContext::new();
    ctx.nb_interleaved_streams = 1;
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;

    let mut pkt = AVPacket::new(b"p");
    pkt.stream_index = 0;
    pkt.dts = 7;
    assert_eq!(ff_interleave_packet_per_dts(&mut ctx, &mut pkt, 0, 1), 1);
    assert_eq!(pkt.dts, 7);
    assert!(ctx.packet_buffer.is_empty());
    assert_eq!(ctx.streams[0].last_in_packet_buffer, None);

    // with no queued packet and flush=1 nothing is output
    assert_eq!(ff_interleave_packet_per_dts(&mut ctx, &mut pkt, 1, 0), 0);
    assert_eq!(
        ff_interleave_packet_passthrough(&mut ctx, &mut pkt, 0, 1),
        1
    );
}

#[test]
fn mux_interleave_max_delta_forces_output() {
    let mut ctx = MuxContext::new();
    ctx.nb_interleaved_streams = 2;
    ctx.max_interleave_delta = 10_000_000;
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    ctx.new_stream(AVRational::new(1, 1000));

    let mut p1 = AVPacket::new(b"p1");
    p1.stream_index = 0;
    p1.dts = 0;
    assert_eq!(ff_interleave_packet_per_dts(&mut ctx, &mut p1, 0, 1), 0);

    let mut p2 = AVPacket::new(b"p2");
    p2.stream_index = 0;
    p2.dts = 10_000_001; // 10.000001 s in AV_TIME_BASE
    assert_eq!(ff_interleave_packet_per_dts(&mut ctx, &mut p2, 0, 1), 1);
    // the flush returns the head of the queue into the output packet
    assert_eq!(p2.dts, 0);
    assert_eq!(p2.data(), b"p1");
    assert_eq!(ctx.packet_buffer.len(), 1);
}

#[test]
fn mux_compute_pkt_fields_audio_and_video() {
    // audio: PCM S16LE, 48 kHz, 2 ch -> 1024 samples for 4096 bytes
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 48000));
    st.codecpar.codec_type = media_type::AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
    st.codecpar.sample_rate = 48000;
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.block_align = 4;
    assert_eq!(init_pts(&mut ctx), 0);

    let mut pkt = AVPacket::new(&[0u8; 4096]);
    pkt.stream_index = 0;
    pkt.dts = 0;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), 0);
    assert_eq!(pkt.pts, 0);
    assert!(ctx.missing_ts_warning);
    assert_eq!(
        ctx.streams[0].priv_pts,
        FFFrac {
            val: 1024,
            num: 24000,
            den: 48000
        }
    );

    // video: frac advances by one tick
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 90000));
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    assert_eq!(init_pts(&mut ctx), 0);
    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    pkt.dts = 0;
    pkt.pts = 0;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), 0);
    assert_eq!(
        ctx.streams[0].priv_pts,
        FFFrac {
            val: 1,
            num: 45000,
            den: 90000
        }
    );
}

#[test]
fn mux_compute_pkt_fields_errors() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    assert_eq!(init_pts(&mut ctx), 0);

    // pts < dts
    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    pkt.pts = 5;
    pkt.dts = 10;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), EINVAL);

    // non-monotonic dts once cur_dts is non-zero
    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    pkt.pts = 10;
    pkt.dts = 10;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), 0);
    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    pkt.pts = 5;
    pkt.dts = 5;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), EINVAL);

    // AVFMT_TS_NONSTRICT allows equal dts but not decreasing
    ctx.oformat_flags = AVFMT_TS_NONSTRICT;
    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    pkt.pts = 10;
    pkt.dts = 10;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), 0);
}

#[test]
fn mux_compute_pkt_fields_pts_buffer() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    st.codecpar.video_delay = 2;
    assert_eq!(init_pts(&mut ctx), 0);

    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    pkt.pts = 100;
    pkt.duration = 10;
    assert_eq!(compute_muxer_pkt_fields(&mut ctx, 0, &mut pkt), 0);
    assert_eq!(pkt.dts, 80);
    assert_eq!(&ctx.streams[0].pts_buffer[..3], &[80, 90, 100]);
}

#[test]
fn mux_guess_pkt_duration() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    st.avg_frame_rate = AVRational::new(25, 1);
    let mut pkt = AVPacket::new(b"f");
    pkt.stream_index = 0;
    guess_pkt_duration(&mut ctx, 0, &mut pkt);
    assert_eq!(pkt.duration, 40);

    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 48000));
    st.codecpar.codec_type = media_type::AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
    st.codecpar.sample_rate = 48000;
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.block_align = 4;
    let mut pkt = AVPacket::new(&[0u8; 4096]);
    pkt.stream_index = 0;
    guess_pkt_duration(&mut ctx, 0, &mut pkt);
    assert_eq!(pkt.duration, 1024);
}

#[test]
fn mux_avoid_negative_ts_make_non_negative() {
    let mut ctx = MuxContext::new();
    ctx.new_stream(AVRational::new(1, 1000));
    ctx.new_stream(AVRational::new(1, 48000));
    ctx.avoid_negative_ts = AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE;
    ctx.avoid_negative_ts_status = avoid_negative_ts_status::UNKNOWN;

    // a queued packet with a much smaller timestamp wins the estimate
    let mut queued = AVPacket::new(b"q");
    queued.stream_index = 1;
    queued.dts = -4800; // -100 ms
    ctx.packet_buffer
        .push_back(rustmpeg_format_core::mux::MuxPacketEntry {
            seq: 0,
            pkt: queued,
        });

    let mut pkt = AVPacket::new(b"p");
    pkt.stream_index = 0;
    pkt.dts = -50; // -50 ms
    pkt.pts = -40;
    handle_avoid_negative_ts(&mut ctx, 0, &mut pkt);

    // ts = -4800 in 1/48000 -> offsets: stream0 100, stream1 4800
    assert_eq!(ctx.streams[0].mux_ts_offset, 100);
    assert_eq!(ctx.streams[1].mux_ts_offset, 4800);
    assert_eq!(pkt.dts, 50);
    assert_eq!(pkt.pts, 60);
    assert_eq!(
        ctx.avoid_negative_ts_status,
        avoid_negative_ts_status::KNOWN
    );

    // disabled status leaves packets untouched
    let mut ctx = MuxContext::new();
    ctx.new_stream(AVRational::new(1, 1000));
    ctx.avoid_negative_ts_status = avoid_negative_ts_status::DISABLED;
    let mut pkt = AVPacket::new(b"p");
    pkt.stream_index = 0;
    pkt.dts = -50;
    handle_avoid_negative_ts(&mut ctx, 0, &mut pkt);
    assert_eq!(pkt.dts, -50);
}

#[test]
fn mux_stream_helpers() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.codecpar.codec_type = media_type::VIDEO;
    st.cur_dts = NOPTS;

    let mut pkt = AVPacket::new(b"x");
    pkt.stream_index = 0;
    pkt.pts = NOPTS;
    pkt.dts = 5;
    assert_eq!(prepare_input_packet(&mut ctx, 0, &mut pkt), 0);
    assert_eq!(pkt.pts, 5);

    let mut pkt = AVPacket::new(b"x");
    pkt.stream_index = 0;
    assert_eq!(prepare_input_packet(&mut ctx, 0, &mut pkt), EINVAL);

    ctx.streams[0].cur_dts = 10;
    let mut pkt = AVPacket::new(b"x");
    pkt.stream_index = 0;
    pkt.pts = 10;
    pkt.dts = 10; // cur_dts >= dts
    assert_eq!(prepare_input_packet(&mut ctx, 0, &mut pkt), EINVAL);

    ctx.oformat_flags = AVFMT_TS_NONSTRICT;
    assert_eq!(prepare_input_packet(&mut ctx, 0, &mut pkt), 0);

    let mut pkt = AVPacket::new(b"x");
    pkt.stream_index = 0;
    pkt.pts = 5;
    pkt.dts = 10;
    assert_eq!(prepare_input_packet(&mut ctx, 0, &mut pkt), EINVAL);

    // check_packet rejects out-of-range and attachment streams
    let mut pkt = AVPacket::new(b"x");
    pkt.stream_index = 2;
    assert_eq!(check_packet(&ctx, &pkt), EINVAL);
    ctx.streams[0].codecpar.codec_type = media_type::ATTACHMENT;
    pkt.stream_index = 0;
    assert_eq!(check_packet(&ctx, &pkt), EINVAL);

    // key flag for intra-only streams
    ctx.streams[0].codecpar.codec_type = media_type::VIDEO;
    ctx.streams[0].is_intra_only = 1;
    let mut pkt = AVPacket::new(b"x");
    pkt.stream_index = 0;
    pkt.pts = 20;
    pkt.dts = 20;
    ctx.streams[0].cur_dts = NOPTS;
    assert_eq!(prepare_input_packet(&mut ctx, 0, &mut pkt), 0);
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
}

#[test]
fn mux_ts_offset_and_peek() {
    let mut ctx = MuxContext::new();
    let st = ctx.new_stream(AVRational::new(1, 1000));
    st.mux_ts_offset = 5;
    ctx.output_ts_offset = 1000; // 1 ms

    let mut offset = 0;
    assert_eq!(ff_get_muxer_ts_offset(&ctx, 0, &mut offset), 0);
    assert_eq!(offset, 6);
    assert_eq!(ff_get_muxer_ts_offset(&ctx, 1, &mut offset), EINVAL);

    let mut p = AVPacket::new(b"p0");
    p.stream_index = 0;
    ff_interleave_add_packet(&mut ctx, &mut p).unwrap();
    let mut p = AVPacket::new(b"p1");
    p.stream_index = 0;
    ff_interleave_add_packet(&mut ctx, &mut p).unwrap();
    assert_eq!(ff_interleaved_peek(&ctx, 0).unwrap().data(), b"p0");
    assert!(ff_interleaved_peek(&ctx, 1).is_none());
}

// ===========================================================================
// CLI oracle (skipped when ffmpeg is not installed)
// ===========================================================================

fn tool_available(tool: &str, version_flag: &str) -> bool {
    Command::new(tool)
        .arg(version_flag)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_fmtcore_{}_{}", name, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn oracle_cli_probe_wav() {
    if !tool_available("ffprobe", "-version") || !tool_available("ffmpeg", "-version") {
        eprintln!("ffmpeg/ffprobe not on PATH; skipping CLI oracle");
        return;
    }
    let dir = temp_dir("probe");
    let path = dir.join("tone.wav");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1",
            "-ar",
            "8000",
            "-ac",
            "1",
        ])
        .arg(&path)
        .status()
        .unwrap();
    if !status.success() {
        eprintln!("ffmpeg could not generate the wav; skipping");
        return;
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=format_name",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(&path)
        .output()
        .unwrap();
    let format_name = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(format_name, "wav");

    let data = std::fs::read(&path).unwrap();
    let formats = [input(
        "wav",
        Some("wav"),
        Some("audio/x-wav"),
        0,
        Some(|pd: &ProbeData<'_>| {
            if pd.buf.len() >= 12 && &pd.buf[..4] == b"RIFF" && &pd.buf[8..12] == b"WAVE" {
                60
            } else {
                0
            }
        }),
    )];
    let pd = ProbeData {
        filename: path.to_str().unwrap(),
        buf: &data,
        mime_type: None,
    };
    assert_eq!(av_probe_input_format(&pd, true, &formats), Some(0));
}

#[test]
fn oracle_cli_frame_filename() {
    if !tool_available("ffmpeg", "-version") {
        eprintln!("ffmpeg not on PATH; skipping CLI oracle");
        return;
    }
    let dir = temp_dir("frame");
    let pattern = dir.join("img%03d.rgb");
    let pattern_str = pattern.to_str().unwrap().to_string();
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=16x16:rate=25:duration=0.04",
            "-frames:v",
            "1",
            "-c:v",
            "rawvideo",
            "-f",
            "image2",
        ])
        .arg(&pattern_str)
        .status()
        .unwrap();
    if !status.success() {
        eprintln!("ffmpeg could not write the image2 sequence; skipping");
        return;
    }
    let mut buf = [0u8; 512];
    assert_eq!(av_get_frame_filename2(&mut buf, &pattern_str, 1, 0), 0);
    let n = buf.iter().position(|&b| b == 0).unwrap();
    let produced = String::from_utf8(buf[..n].to_vec()).unwrap();
    assert!(Path::new(&produced).exists(), "{produced} should exist");
}
