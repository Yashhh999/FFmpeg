//! Differential oracle tests for the text subtitle formats against FFmpeg
//! 9.1 (Gyan full build).
//!
//! Fixtures were produced at dev time with:
//!
//! ```text
//! ffmpeg -i in.srt -c copy -f srt out.srt              (srt canonicalisation)
//! ffmpeg -i in.srt -c:s webvtt -f webvtt out.vtt       (srt -> webvtt)
//! ffmpeg -i in.vtt -c copy -f webvtt out.vtt           (webvtt canonicalisation)
//! ffmpeg -i in.ass -c copy -f ass out.ass              (ass canonicalisation)
//! ```
//!
//! Each canonical file is a fixed point of its own remux, so the mux
//! assertions compare our output against the embedded oracle bytes directly.
//! Stream and packet fields below are the ffprobe 9.1 output
//! (`-show_streams -show_packets -show_data`) for the input fixtures.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_subs::ass::{AssDemuxer, AssMuxer};
use rustmpeg_formats_subs::srt::{SrtDemuxer, SrtMuxer};
use rustmpeg_formats_subs::webvtt::{WebVttDemuxer, WebVttMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Srt,
    WebVtt,
    Ass,
}

/// One expected packet: payload hex, timestamps, position and side data
/// `(AV_PKT_DATA_* type, bytes hex)`.
struct Pkt {
    data_hex: &'static str,
    pts: i64,
    duration: i64,
    pos: i64,
    side_data: &'static [(i32, &'static str)],
}

struct Fixture {
    name: &'static str,
    input_hex: &'static str,
    /// Expected muxer output (the demuxed packets re-muxed).
    mux_hex: &'static str,
    kind: Kind,
    codec_id: i32,
    time_base: (i32, i32),
    start_time: i64,
    extradata_hex: Option<&'static str>,
    packets: &'static [Pkt],
}

// BEGIN GENERATED FIXTURES
const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic_srt",
        input_hex: "tests/fixtures/basic_srt.hex",
        mux_hex: "tests/fixtures/basic_srt.hex",
        kind: Kind::Srt,
        codec_id: AV_CODEC_ID_SUBRIP,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a5365636f6e64206c696e65",
                pts: 1000,
                duration: 2500,
                pos: 2,
                side_data: &[],
            },
            Pkt {
                data_hex: "3c623e426f6c643c2f623e20616e6420706c61696e",
                pts: 4000,
                duration: 2000,
                pos: 66,
                side_data: &[],
            },
            Pkt {
                data_hex: "4c61737420637565",
                pts: 65250,
                duration: 1750,
                pos: 121,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "overlap_srt",
        input_hex: "tests/fixtures/overlap_srt.hex",
        mux_hex: "tests/fixtures/overlap_srt.hex",
        kind: Kind::Srt,
        codec_id: AV_CODEC_ID_SUBRIP,
        time_base: (1, 1000),
        start_time: 2000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "4669727374",
                pts: 2000,
                duration: 3000,
                pos: 2,
                side_data: &[],
            },
            Pkt {
                data_hex: "5365636f6e64206f7665726c617070696e67",
                pts: 3000,
                duration: 1000,
                pos: 41,
                side_data: &[],
            },
            Pkt {
                data_hex: "496e766572746564",
                pts: 6000,
                duration: 2000,
                pos: 93,
                side_data: &[],
            },
            Pkt {
                data_hex: "466f75727468",
                pts: 8000,
                duration: 1000,
                pos: 135,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "numbered_srt",
        input_hex: "tests/fixtures/numbered_srt.hex",
        mux_hex: "tests/fixtures/numbered_srt.hex",
        kind: Kind::Srt,
        codec_id: AV_CODEC_ID_SUBRIP,
        time_base: (1, 1000),
        start_time: 500,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "2020313939300a776173206120676f6f642079656172",
                pts: 500,
                duration: 1500,
                pos: 2,
                side_data: &[(14, "6400000032000000c80000003c000000")],
            },
            Pkt {
                data_hex: "54657874207769746820747261696c696e67206e756d6265720a3432",
                pts: 2500,
                duration: 1500,
                pos: 87,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "utf8bom_srt",
        input_hex: "tests/fixtures/utf8bom_srt.hex",
        mux_hex: "tests/fixtures/utf8bom_srt_mux.hex",
        kind: Kind::Srt,
        codec_id: AV_CODEC_ID_SUBRIP,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a5365636f6e64206c696e65",
                pts: 1000,
                duration: 2500,
                pos: 6,
                side_data: &[],
            },
            Pkt {
                data_hex: "3c623e426f6c643c2f623e20616e6420706c61696e",
                pts: 4000,
                duration: 2000,
                pos: 75,
                side_data: &[],
            },
            Pkt {
                data_hex: "4c61737420637565",
                pts: 65250,
                duration: 1750,
                pos: 134,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "utf16le_srt",
        input_hex: "tests/fixtures/utf16le_srt.hex",
        mux_hex: "tests/fixtures/utf16le_srt_mux.hex",
        kind: Kind::Srt,
        codec_id: AV_CODEC_ID_SUBRIP,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a5365636f6e64206c696e65",
                pts: 1000,
                duration: 2500,
                pos: 8,
                side_data: &[],
            },
            Pkt {
                data_hex: "3c623e426f6c643c2f623e20616e6420706c61696e",
                pts: 4000,
                duration: 2000,
                pos: 146,
                side_data: &[],
            },
            Pkt {
                data_hex: "4c61737420637565",
                pts: 65250,
                duration: 1750,
                pos: 264,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "utf16be_srt",
        input_hex: "tests/fixtures/utf16be_srt.hex",
        mux_hex: "tests/fixtures/utf16be_srt_mux.hex",
        kind: Kind::Srt,
        codec_id: AV_CODEC_ID_SUBRIP,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a5365636f6e64206c696e65",
                pts: 1000,
                duration: 2500,
                pos: 8,
                side_data: &[],
            },
            Pkt {
                data_hex: "3c623e426f6c643c2f623e20616e6420706c61696e",
                pts: 4000,
                duration: 2000,
                pos: 146,
                side_data: &[],
            },
            Pkt {
                data_hex: "4c61737420637565",
                pts: 65250,
                duration: 1750,
                pos: 264,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "basic_vtt",
        input_hex: "tests/fixtures/basic_vtt.hex",
        mux_hex: "tests/fixtures/basic_vtt.hex",
        kind: Kind::WebVtt,
        codec_id: AV_CODEC_ID_WEBVTT,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a5365636f6e64206c696e65",
                pts: 1000,
                duration: 2500,
                pos: 64,
                side_data: &[],
            },
            Pkt {
                data_hex: "3c623e426f6c643c2f623e20616e6420706c61696e",
                pts: 4000,
                duration: 2000,
                pos: 111,
                side_data: &[],
            },
            Pkt {
                data_hex: "4c61737420637565",
                pts: 65250,
                duration: 1750,
                pos: 144,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "notes_vtt",
        input_hex: "tests/fixtures/notes_vtt.hex",
        mux_hex: "tests/fixtures/notes_vtt.hex",
        kind: Kind::WebVtt,
        codec_id: AV_CODEC_ID_WEBVTT,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a7365636f6e64206c696e65",
                pts: 1000,
                duration: 1500,
                pos: 98,
                side_data: &[
                    (16, "6375652d69642d31"),
                    (17, "616c69676e3a737461727420706f736974696f6e3a313025"),
                ],
            },
            Pkt {
                data_hex: "4e6f20696420637565",
                pts: 3000,
                duration: 1000,
                pos: 133,
                side_data: &[],
            },
            Pkt {
                data_hex: "4e756d6265726564206964",
                pts: 60000,
                duration: 1000,
                pos: 179,
                side_data: &[(16, "3432"), (17, "6c696e653a30")],
            },
        ],
    },
    Fixture {
        name: "utf8bom_vtt",
        input_hex: "tests/fixtures/utf8bom_vtt.hex",
        mux_hex: "tests/fixtures/utf8bom_vtt_mux.hex",
        kind: Kind::WebVtt,
        codec_id: AV_CODEC_ID_WEBVTT,
        time_base: (1, 1000),
        start_time: 1000,
        extradata_hex: None,
        packets: &[
            Pkt {
                data_hex: "48656c6c6f203c693e776f726c643c2f693e0a5365636f6e64206c696e65",
                pts: 1000,
                duration: 2500,
                pos: 67,
                side_data: &[],
            },
            Pkt {
                data_hex: "3c623e426f6c643c2f623e20616e6420706c61696e",
                pts: 4000,
                duration: 2000,
                pos: 114,
                side_data: &[],
            },
            Pkt {
                data_hex: "4c61737420637565",
                pts: 65250,
                duration: 1750,
                pos: 147,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "ass_v4plus",
        input_hex: "tests/fixtures/ass_v4plus.hex",
        mux_hex: "tests/fixtures/ass_v4plus.hex",
        kind: Kind::Ass,
        codec_id: AV_CODEC_ID_ASS,
        time_base: (1, 100),
        start_time: 100,
        extradata_hex: Some("tests/fixtures/ass_v4plus_extradata.hex"),
        packets: &[
            Pkt {
                data_hex: "302c302c44656661756c742c2c302c302c302c2c48656c6c6f2c7b5c69317d776f726c647b5c69307d",
                pts: 100,
                duration: 250,
                pos: 696,
                side_data: &[],
            },
            Pkt {
                data_hex: "312c302c546f702c416c6963652c302c302c302c2c5365636f6e64206c696e65",
                pts: 400,
                duration: 200,
                pos: 768,
                side_data: &[],
            },
            Pkt {
                data_hex: "322c302c44656661756c742c2c302c302c302c2c4f7665726c6170",
                pts: 500,
                duration: 200,
                pos: 831,
                side_data: &[],
            },
            Pkt {
                data_hex: "332c302c44656661756c742c426f622c302c302c302c66782c46696e616c",
                pts: 6234,
                duration: 111,
                pos: 889,
                side_data: &[],
            },
        ],
    },
    Fixture {
        name: "ssa_v4",
        input_hex: "tests/fixtures/ssa_v4.hex",
        mux_hex: "tests/fixtures/ssa_v4.hex",
        kind: Kind::Ass,
        codec_id: AV_CODEC_ID_ASS,
        time_base: (1, 100),
        start_time: 100,
        extradata_hex: Some("tests/fixtures/ssa_v4_extradata.hex"),
        packets: &[
            Pkt {
                data_hex: "302c302c44656661756c742c2c302c302c302c2c535341207374796c65",
                pts: 100,
                duration: 100,
                pos: 415,
                side_data: &[],
            },
            Pkt {
                data_hex: "312c302c44656661756c742c2c302c302c302c2c5365636f6e64",
                pts: 300,
                duration: 200,
                pos: 482,
                side_data: &[],
            },
        ],
    },
];
// END GENERATED FIXTURES

fn fixture(name: &str) -> &'static Fixture {
    FIXTURES
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

fn from_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        for chunk in tok.as_bytes().chunks(2) {
            let t = std::str::from_utf8(chunk).unwrap();
            out.push(u8::from_str_radix(t, 16).unwrap_or_else(|e| panic!("{t:?}: {e}")));
        }
    }
    out
}

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    from_hex(&text)
}

fn diff_report(name: &str, ours: &[u8], oracle: &[u8]) -> String {
    let at = ours
        .iter()
        .zip(oracle)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(oracle.len()));
    format!(
        "{name} mux mismatch: len {} vs {}, first diff at {}: ours {:02x?} oracle {:02x?}",
        ours.len(),
        oracle.len(),
        at,
        &ours[at.saturating_sub(8)..(at + 8).min(ours.len())],
        &oracle[at.saturating_sub(8)..(at + 8).min(oracle.len())]
    )
}

enum Demux {
    Srt(SrtDemuxer),
    WebVtt(WebVttDemuxer),
    Ass(AssDemuxer),
}

impl Demux {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::Srt => Demux::Srt(SrtDemuxer::new()),
            Kind::WebVtt => Demux::WebVtt(WebVttDemuxer::new()),
            Kind::Ass => Demux::Ass(AssDemuxer::new()),
        }
    }

    fn inner(&mut self) -> &mut dyn InputFormat {
        match self {
            Demux::Srt(d) => d,
            Demux::WebVtt(d) => d,
            Demux::Ass(d) => d,
        }
    }
}

fn check(f: &Fixture) {
    let data = load_hex(f.input_hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut d = Demux::new(f.kind);
    let demux = d.inner();

    assert_eq!(demux.probe(&data), 100, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.streams.len(), 1, "{} stream count", f.name);
    {
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE,
            "{} type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{} tag", f.name);
        assert_eq!(st.disposition, 0, "{} disposition", f.name);
        assert_eq!(
            st.time_base,
            AVRational::new(f.time_base.0, f.time_base.1),
            "{} time_base",
            f.name
        );
        assert_eq!(st.start_time, f.start_time, "{} start_time", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{} duration", f.name);
        assert_eq!(st.nb_frames, 0, "{} nb_frames", f.name);
        match f.extradata_hex {
            Some(path) => assert_eq!(
                st.codecpar.extradata,
                load_hex(path),
                "{} extradata",
                f.name
            ),
            None => assert!(st.codecpar.extradata.is_empty(), "{} extradata", f.name),
        }
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{} container start", f.name);
        assert_eq!(
            ctx.duration, AV_NOPTS_VALUE,
            "{} container duration",
            f.name
        );
        assert_eq!(
            ctx.format_name,
            match f.kind {
                Kind::Srt => "srt",
                Kind::WebVtt => "webvtt",
                Kind::Ass => "ass",
            },
            "{} format name",
            f.name
        );
    }

    let mut packets: Vec<AVPacket> = Vec::new();
    for (i, exp) in f.packets.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        let exp_data = from_hex(exp.data_hex);
        assert_eq!(p.data(), &exp_data[..], "{} pkt {i} data", f.name);
        assert_eq!(p.size(), exp_data.len(), "{} pkt {i} size", f.name);
        assert_eq!(p.pts, exp.pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, exp.pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, exp.duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.pos, exp.pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(
            p.time_base,
            AVRational::new(0, 1),
            "{} pkt {i} time_base (never set by subtitle demuxers)",
            f.name
        );
        let exp_sd: Vec<(i32, Vec<u8>)> = exp
            .side_data
            .iter()
            .map(|(t, h)| (*t, from_hex(h)))
            .collect();
        assert_eq!(p.side_data, exp_sd, "{} pkt {i} side_data", f.name);
        packets.push(p);
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Re-mux the demuxed packets and require byte-identical output.
    let expected = load_hex(f.mux_hex);
    let mut out = MemoryIo::new_writable();
    match f.kind {
        Kind::Srt => {
            let mut mux = SrtMuxer::new();
            let mut mctx = AVFormatContext::new("out.srt");
            {
                let st = mctx.new_stream();
                st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, f.codec_id);
            }
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, p).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
        }
        Kind::WebVtt => {
            let mut mux = WebVttMuxer::new();
            let mut mctx = AVFormatContext::new("out.vtt");
            {
                let st = mctx.new_stream();
                st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, f.codec_id);
            }
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, p).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
        }
        Kind::Ass => {
            let mut mux = AssMuxer::new();
            let mut mctx = AVFormatContext::new("out.ass");
            {
                let st = mctx.new_stream();
                st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, f.codec_id);
                st.codecpar.extradata = load_hex(f.extradata_hex.unwrap());
            }
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, p).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
        }
    }
    let bytes = out.into_bytes();
    assert_eq!(
        bytes,
        expected,
        "{}",
        diff_report(f.name, &bytes, &expected)
    );
}

#[test]
fn oracle_srt_basic() {
    check(fixture("basic_srt"));
}

#[test]
fn oracle_srt_overlapping_and_filled_duration() {
    check(fixture("overlap_srt"));
}

#[test]
fn oracle_srt_position_side_data_and_number_cache() {
    check(fixture("numbered_srt"));
}

#[test]
fn oracle_srt_utf16le() {
    check(fixture("utf16le_srt"));
}

#[test]
fn oracle_srt_utf16be() {
    check(fixture("utf16be_srt"));
}

#[test]
fn oracle_srt_utf8_bom() {
    check(fixture("utf8bom_srt"));
}

#[test]
fn oracle_webvtt_from_srt() {
    check(fixture("basic_vtt"));
}

#[test]
fn oracle_webvtt_utf8_bom() {
    check(fixture("utf8bom_vtt"));
}

#[test]
fn oracle_webvtt_header_blocks_ids_settings() {
    check(fixture("notes_vtt"));
}

#[test]
fn oracle_ass_v4plus() {
    check(fixture("ass_v4plus"));
}

#[test]
fn oracle_ssa_v4() {
    check(fixture("ssa_v4"));
}

/// Probe scores and the cross-format 0 scores.
#[test]
fn probe_matrix() {
    for f in FIXTURES {
        let data = load_hex(f.input_hex);
        let scores = [
            SrtDemuxer::probe_bytes(&data),
            WebVttDemuxer::probe_bytes(&data),
            AssDemuxer::probe_bytes(&data),
        ];
        let expected_index = match f.kind {
            Kind::Srt => 0,
            Kind::WebVtt => 1,
            Kind::Ass => 2,
        };
        for (i, score) in scores.iter().enumerate() {
            let expected = if i == expected_index { 100 } else { 0 };
            assert_eq!(*score, expected, "{} probe {}", f.name, i);
        }
    }

    // SRT timestamp line variants.
    assert_eq!(
        SrtDemuxer::probe_bytes(b"1\n00:00:01,000 --> 00:00:02,000\nHi\n"),
        100
    );
    assert_eq!(
        SrtDemuxer::probe_bytes(b"1\n00:00:01.000 --> 00:00:02.500\nHi\n"),
        100
    );
    assert_eq!(
        SrtDemuxer::probe_bytes(b"\r\n1\n00:00:01,000 --> 00:00:02,000\n"),
        100
    );
    assert_eq!(
        SrtDemuxer::probe_bytes(b"hello\n00:00:01,000 --> 00:00:02,000\n"),
        0
    );
    assert_eq!(
        SrtDemuxer::probe_bytes(b"-1\n00:00:01,000 --> 00:00:02,000\n"),
        0
    );
    assert_eq!(SrtDemuxer::probe_bytes(b"1\nnot a timestamp\n"), 0);
    // WebVTT magic requires a delimiter after "WEBVTT".
    assert_eq!(
        WebVttDemuxer::probe_bytes(b"WEBVTT\n\n00:00.000 --> 00:01.000\nx\n"),
        100
    );
    assert_eq!(WebVttDemuxer::probe_bytes(b"\xEF\xBB\xBFWEBVTT\nx"), 100);
    assert_eq!(WebVttDemuxer::probe_bytes(b"WEBVTTX"), 0);
    // ASS requires [Script Info] as the first non-empty line.
    assert_eq!(AssDemuxer::probe_bytes(b"\n[Script Info]\nTitle: x\n"), 100);
    assert_eq!(AssDemuxer::probe_bytes(b"[Events]\n"), 0);
}

/// ff_subtitles_queue_seek on a non-overlapping file: seeking to a packet
/// timestamp lands on that packet; AVSEEK_FLAG_BYTE is unimplemented
/// (AVERROR(ENOSYS)).
#[test]
fn seek_queue() {
    let f = fixture("basic_srt"); // no overlapping cues
    let data = load_hex(f.input_hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = SrtDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();

    demux.read_seek(&mut ctx, &mut io, 4000, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 4000);
    assert_eq!(p.data(), &from_hex(f.packets[1].data_hex)[..]);

    // Seek back to the start.
    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 1000);

    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 0, true),
        Err(-38),
        "AVSEEK_FLAG_BYTE -> AVERROR(ENOSYS)"
    );
}

/// Muxer edge cases: rejected codec, missing timestamps.
#[test]
fn muxer_edges() {
    let mut out = MemoryIo::new_writable();
    let mut mux = SrtMuxer::new();
    let mut ctx = AVFormatContext::new("x.srt");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_WEBVTT);
    }
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-22));

    // A packet without pts or with negative duration is silently skipped.
    let mut out = MemoryIo::new_writable();
    let mut mux = SrtMuxer::new();
    let mut ctx = AVFormatContext::new("x.srt");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SUBRIP);
    }
    mux.write_header(&mut ctx, &mut out).unwrap();
    let mut pkt = AVPacket::new(b"hi");
    pkt.pts = AV_NOPTS_VALUE;
    pkt.duration = 10;
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    let mut pkt = AVPacket::new(b"hi");
    pkt.pts = 0;
    pkt.duration = -1;
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert!(out.into_bytes().is_empty());
}

/// The ASS muxer caches Dialogue lines and emits them in ReadOrder order,
/// even when packets arrive reversed (assenc.c insert_dialogue/purge).
#[test]
fn ass_muxer_reorders_by_readorder() {
    let f = fixture("ass_v4plus");
    let data = load_hex(f.input_hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = AssDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    while let Ok(p) = demux.read_packet(&mut ctx, &mut io) {
        packets.push(p);
    }
    let extradata = ctx.streams[0].codecpar.extradata.clone();

    let mut out = MemoryIo::new_writable();
    let mut mux = AssMuxer::new();
    let mut mctx = AVFormatContext::new("out.ass");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, f.codec_id);
        st.codecpar.extradata = extradata;
    }
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in packets.iter().rev() {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), load_hex(f.mux_hex));
}

/// Without an [Events] section the ASS muxer synthesises one using the
/// Format line matching the style flavour (Marked for SSA, Layer for ASS).
#[test]
fn ass_muxer_synthesises_events_header() {
    let cases = [
        (
            "[Script Info]\nTitle: x\n",
            "[Events]\nFormat: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        ),
        (
            "[Script Info]\n\n[V4+ Styles]\nFormat: Name\nStyle: Default\n",
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        ),
    ];
    for (extra, expected) in cases {
        let mut out = MemoryIo::new_writable();
        let mut mux = AssMuxer::new();
        let mut ctx = AVFormatContext::new("x.ass");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_ASS);
            st.codecpar.extradata = extra.as_bytes().to_vec();
        }
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        let mut want = extra.as_bytes().to_vec();
        want.extend_from_slice(expected.as_bytes());
        assert_eq!(out.into_bytes(), want);
    }
}
