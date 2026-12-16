//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for the MicroDVD / JACOsub / SAMI / SCC subtitle formats.
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were
//! produced at dev time from hand-written inputs:
//!
//! ```text
//! ffprobe -v error -show_streams -show_packets -show_data -of json in.<ext>
//! ffmpeg  -y -i in.<ext> -map 0:s:0 -c copy -f <fmt> out.<ext>
//! ```
//!
//! `<fmt>` is `microdvd`, `jacosub` or `scc` (SAMI is demux-only upstream:
//! there is no `samienc.c`). Every `*.mux.*` fixture is the byte-exact
//! output of that ffmpeg remux, so the mux assertions below are
//! byte-identical comparisons against ffmpeg 9.1.
//!
//! Packet expectations (size/pts/dts/duration/pos/data) are the ffprobe
//! 9.1 `-show_packets -show_data` values. `start_time` is asserted to be
//! `AV_NOPTS_VALUE` because none of these four demuxers sets
//! `AVStream.start_time`; ffprobe's `start_time` is derived later by
//! `avformat_find_stream_info` from the first packet and is quoted in the
//! per-fixture comments for reference.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_subs::{
    jacosub::{JacoSubDemuxer, JacoSubMuxer},
    microdvd::{MicroDvdDemuxer, MicroDvdMuxer},
    sami::SamiDemuxer,
    scc::{SccDemuxer, SccMuxer},
};
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AVERROR_EOF, AV_NOPTS_VALUE};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    MicroDvd,
    JacoSub,
    Sami,
    Scc,
}

/// One expected ffprobe packet.
struct Pkt {
    pts: i64,
    duration: i64,
    pos: i64,
    data: &'static [u8],
}

struct Fixture {
    name: &'static str,
    kind: Kind,
    hex: &'static str,
    probe: i32,
    codec_id: i32,
    time_base: AVRational,
    extradata: &'static [u8],
    packets: &'static [Pkt],
    /// Expected byte-identical ffmpeg remux, when a muxer exists.
    mux_hex: Option<&'static str>,
}

const fn pkt(pts: i64, duration: i64, pos: i64, data: &'static [u8]) -> Pkt {
    Pkt {
        pts,
        duration,
        pos,
        data,
    }
}

// ---------------------------------------------------------------------------
// MicroDVD (time base 125/2997 unless a real FPS line is present)
// ---------------------------------------------------------------------------

const MICRODVD: &[Fixture] = &[
    // {1}{1}23.976 sets the FPS; events are sorted by pts (50 first) even
    // though they appear last-but-one in the file. ffprobe start_time:
    // 2.085419 (start_pts 50).
    Fixture {
        name: "microdvd_fps.sub",
        kind: Kind::MicroDvd,
        hex: "tests/fixtures/microdvd_fps.sub.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_MICRODVD,
        time_base: AVRational { num: 125, den: 2997 },
        extradata: b"",
        packets: &[
            pkt(50, 30, 67, b"Earlier event"),
            pkt(100, 100, 13, b"Hello world"),
            pkt(300, 100, 35, b"Second line|with pipe"),
            pkt(500, 0, 89, b"Same frame"),
        ],
        mux_hex: Some("tests/fixtures/microdvd_fps.mux.sub.hex"),
    },
    // {DEFAULT}{} line becomes codecpar extradata (and is re-written by
    // the muxer). ffprobe start_time: 0.417084 (start_pts 10).
    Fixture {
        name: "microdvd_style.sub",
        kind: Kind::MicroDvd,
        hex: "tests/fixtures/microdvd_style.sub.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_MICRODVD,
        time_base: AVRational { num: 125, den: 2997 },
        extradata: b"Arial,20,0xFFFFFF",
        packets: &[
            pkt(10, 10, 29, b"Styled"),
            pkt(30, 10, 44, b"Second"),
        ],
        mux_hex: Some("tests/fixtures/microdvd_style.mux.sub.hex"),
    },
    // Last event has no end frame -> duration -1 -> the muxer writes {}.
    Fixture {
        name: "microdvd_plain.sub",
        kind: Kind::MicroDvd,
        hex: "tests/fixtures/microdvd_plain.sub.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_MICRODVD,
        time_base: AVRational { num: 125, den: 2997 },
        extradata: b"",
        packets: &[
            pkt(0, 10, 0, b"First"),
            pkt(20, 10, 13, b"Second"),
            pkt(40, -1, 28, b"Open ended"),
        ],
        mux_hex: Some("tests/fixtures/microdvd_plain.mux.sub.hex"),
    },
    // Three identical {10}{20}A events collapse to one (drop_dups); the
    // same-pts C event survives because the payload differs.
    Fixture {
        name: "microdvd_dups.sub",
        kind: Kind::MicroDvd,
        hex: "tests/fixtures/microdvd_dups.sub.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_MICRODVD,
        time_base: AVRational { num: 125, den: 2997 },
        extradata: b"",
        packets: &[
            pkt(5, 10, 20, b"B"),
            pkt(10, 10, 0, b"A"),
            pkt(10, 10, 39, b"C"),
        ],
        mux_hex: Some("tests/fixtures/microdvd_dups.mux.sub.hex"),
    },
];

// ---------------------------------------------------------------------------
// JACOsub (time base 1/100)
// ---------------------------------------------------------------------------

const JACOSUB: &[Fixture] = &[
    // TIMERES 100 + SHIFT 1s; a `\`-continued line merges onto the
    // previous packet. Extradata keeps `#T`/`#S` in file order.
    // ffprobe start_time: 1.300000 (start_pts 130).
    Fixture {
        name: "jacosub_mixed.jss",
        kind: Kind::JacoSub,
        hex: "tests/fixtures/jacosub_mixed.jss.hex",
        probe: 51,
        codec_id: AV_CODEC_ID_JACOSUB,
        time_base: AVRational { num: 1, den: 100 },
        extradata: b"#T 100\n#S 0:00:01.00\n",
        packets: &[
            pkt(130, 30, 59, b"@30 @60 Timestamp style\n"),
            pkt(200, 100, 31, b"0:00:01.00 0:00:02.00 Hello\n"),
            pkt(
                400,
                100,
                119,
                b"0:00:03.00 0:00:04.00 \\\nmerged continuation\n",
            ),
        ],
        mux_hex: Some("tests/fixtures/jacosub_mixed.mux.jss.hex"),
    },
    // SHIFT appears before TIMERES: the shift value is computed with the
    // timeres in effect at that line (30), while timestamps use 100.
    Fixture {
        name: "jacosub_order.jss",
        kind: Kind::JacoSub,
        hex: "tests/fixtures/jacosub_order.jss.hex",
        probe: 51,
        codec_id: AV_CODEC_ID_JACOSUB,
        time_base: AVRational { num: 1, den: 100 },
        extradata: b"#S 0:00:01.00\n#T 100\n",
        packets: &[pkt(230, 100, 31, b"0:00:02.00 0:00:03.00 Late\n")],
        mux_hex: Some("tests/fixtures/jacosub_order.mux.jss.hex"),
    },
    // Default TIMERES is 30: 1s -> (0*30+0)*100/30 = 100; @45 -> 150.
    Fixture {
        name: "jacosub_default.jss",
        kind: Kind::JacoSub,
        hex: "tests/fixtures/jacosub_default.jss.hex",
        probe: 51,
        codec_id: AV_CODEC_ID_JACOSUB,
        time_base: AVRational { num: 1, den: 100 },
        extradata: b"",
        packets: &[
            pkt(100, 100, 10, b"0:00:01.00 0:00:02.00 Hello\n"),
            pkt(150, 150, 38, b"@45 @90 Ts\n"),
        ],
        mux_hex: Some("tests/fixtures/jacosub_default.mux.jss.hex"),
    },
];

// ---------------------------------------------------------------------------
// SAMI (demux only, time base 1/1000)
// ---------------------------------------------------------------------------

const SAMI: &[Fixture] = &[
    // Everything before the first <SYNC> is extradata. The text chunk
    // after each <SYNC> tag merges into that packet. Last duration stays
    // -1. ffprobe start_time: 1.000000 (start_pts 1000).
    Fixture {
        name: "sami_basic.smi",
        kind: Kind::Sami,
        hex: "tests/fixtures/sami_basic.smi.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_SAMI,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"<SAMI>\n<HEAD>\n<STYLE TYPE=\"text/css\">\n<!--\nP { margin-left: 8pt; }\n-->\n</STYLE>\n</HEAD>\n<BODY>\n",
        packets: &[
            pkt(1000, 1000, 95, b"<SYNC Start=1000><P>Hello\n"),
            pkt(2000, 1000, 121, b"<SYNC Start=2000><P>World\n"),
            pkt(3000, -1, 147, b"<SYNC Start=3000><P>Bye\n"),
        ],
        mux_hex: None,
    },
    // Quoted attribute, lower-case tag/attribute, CSS chunk between
    // SYNCs merged into the previous packet.
    Fixture {
        name: "sami_quoted.smi",
        kind: Kind::Sami,
        hex: "tests/fixtures/sami_quoted.smi.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_SAMI,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"<SAMI><BODY>\n",
        packets: &[
            pkt(
                1500,
                1000,
                13,
                b"<SYNC START=\"1500\"><P CLASS=\"SUBTT\">First\n<STYLE TYPE=\"text/css\">P { color: red; }</STYLE>\n",
            ),
            pkt(2500, -1, 104, b"<sync start=2500><P>Second\n"),
        ],
        mux_hex: None,
    },
];

// ---------------------------------------------------------------------------
// SCC (time base 1/1000, EIA-608 payloads)
// ---------------------------------------------------------------------------

const SCC: &[Fixture] = &[
    // One packet per caption block; duration is filled from the next
    // line's timecode. ffprobe start_time: 1.000000 (start_pts 1000).
    Fixture {
        name: "scc_basic.scc",
        kind: Kind::Scc,
        hex: "tests/fixtures/scc_basic.scc.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_EIA_608,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"",
        packets: &[
            pkt(
                1000,
                3000,
                20,
                b"\xfc\x94\x20\xfc\x94\x20\xfc\x94\xae\xfc\x94\xae\xfc\x94\x70\xfc\x94\x70\xfc\x91\xd0\xfc\x91\xd0\xfc\x97\xa1\xfc\x97\xa1\xfc\xc8\xe5\xfc\xe8\x6c\xfc\xef\x20\xfc\x94\x2c\xfc\x94\x2c",
            ),
            pkt(4000, 0, 108, b"\xfc\x94\x2c\xfc\x94\x2c"),
        ],
        mux_hex: Some("tests/fixtures/scc_basic.mux.scc.hex"),
    },
    // 9420 followed by 942c splits the caption: the second packet starts
    // at pts 1165 (= 1000 + 15 bytes * 11) and gets duration 3835.
    Fixture {
        name: "scc_split.scc",
        kind: Kind::Scc,
        hex: "tests/fixtures/scc_split.scc.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_EIA_608,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"",
        packets: &[
            pkt(
                1000,
                165,
                20,
                b"\xfc\x94\x20\xfc\x94\x20\xfc\x94\xae\xfc\x94\xae\xfc\x94\x70",
            ),
            pkt(1165, 3835, 35, b"\xfc\x94\x20\xfc\x94\x2c\xfc\x94\x2c"),
            pkt(5000, 0, 73, b"\xfc\x94\x2c\xfc\x94\x2c"),
        ],
        mux_hex: Some("tests/fixtures/scc_split.mux.scc.hex"),
    },
    // Two lines share a timecode: the first packet gets duration 0 from
    // the equal next pts, the second gets 1000 from the following line.
    Fixture {
        name: "scc_sametime.scc",
        kind: Kind::Scc,
        hex: "tests/fixtures/scc_sametime.scc.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_EIA_608,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"",
        packets: &[
            pkt(1000, 0, 20, b"\xfc\x94\x20\xfc\x94\x20"),
            pkt(1000, 1000, 43, b"\xfc\x94\x2c\xfc\x94\x2c"),
            pkt(2000, 0, 66, b"\xfc\x94\x2c\xfc\x94\x2c"),
        ],
        mux_hex: Some("tests/fixtures/scc_sametime.mux.scc.hex"),
    },
];

const ALL: &[&[Fixture]] = &[MICRODVD, JACOSUB, SAMI, SCC];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

enum Demux {
    Micro(MicroDvdDemuxer),
    Jaco(JacoSubDemuxer),
    Sami(SamiDemuxer),
    Scc(SccDemuxer),
}

impl Demux {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::MicroDvd => Demux::Micro(MicroDvdDemuxer::new()),
            Kind::JacoSub => Demux::Jaco(JacoSubDemuxer::new()),
            Kind::Sami => Demux::Sami(SamiDemuxer::new()),
            Kind::Scc => Demux::Scc(SccDemuxer::new()),
        }
    }

    fn inner(&mut self) -> &mut dyn InputFormat {
        match self {
            Demux::Micro(d) => d,
            Demux::Jaco(d) => d,
            Demux::Sami(d) => d,
            Demux::Scc(d) => d,
        }
    }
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

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut d = Demux::new(f.kind);
    let demux = d.inner();

    assert_eq!(demux.probe(&data), f.probe, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE, "{} type", f.name);
    assert_eq!(st.time_base, f.time_base, "{} tb", f.name);
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
    assert_eq!(st.codecpar.extradata, f.extradata, "{} extradata", f.name);

    // Packet-by-packet parity with ffprobe (dts == pts for the queue).
    let mut packets: Vec<AVPacket> = Vec::new();
    for (i, exp) in f.packets.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.size(), exp.data.len(), "{} pkt {i} size", f.name);
        assert_eq!(p.data(), exp.data, "{} pkt {i} data", f.name);
        assert_eq!(p.pts, exp.pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, exp.pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, exp.duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, exp.pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.time_base, f.time_base, "{} pkt {i} tb", f.name);
        packets.push(p);
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Seek checks (ff_subtitles_queue_seek).
    if f.packets.len() > 1 {
        // Equal-PTS events are indistinguishable to a PTS seek; payload
        // equality is only deterministic when every PTS is unique.
        let unique_pts = f.packets.windows(2).all(|w| w[0].pts < w[1].pts);
        // Seeking to the first packet's PTS always lands on it.
        let first = &f.packets[0];
        demux
            .read_seek(&mut ctx, &mut io, first.pts, false)
            .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, first.pts, "{} seek pts", f.name);
        if unique_pts {
            assert_eq!(p.data(), first.data, "{} seek data", f.name);
        }

        // A seek to the last packet's exact PTS can be refused with
        // AVERROR(ERANGE): upstream search_sub_ts() returns the entry
        // *before* ts when the two are adjacent, and the min/max window
        // check then rejects it. Both outcomes are upstream-exact.
        let target = f.packets.last().unwrap();
        match demux.read_seek(&mut ctx, &mut io, target.pts, false) {
            Ok(()) => {
                let p = demux.read_packet(&mut ctx, &mut io).unwrap();
                assert_eq!(p.pts, target.pts, "{} last-seek pts", f.name);
                if unique_pts {
                    assert_eq!(p.data(), target.data, "{} last-seek data", f.name);
                }
            }
            Err(e) => assert_eq!(e, -34, "{} last-seek error", f.name),
        }

        // AVSEEK_FLAG_BYTE -> AVERROR(ENOSYS).
        assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }

    // Byte-identical remux where a muxer exists upstream.
    let Some(mux_hex) = f.mux_hex else {
        return;
    };
    let oracle = load_hex(mux_hex);
    let mut mctx = AVFormatContext::new("out");
    mctx.new_stream();
    mctx.streams[0].codecpar.extradata = ctx.streams[0].codecpar.extradata.clone();
    let mut out = MemoryIo::new_writable();
    match f.kind {
        Kind::MicroDvd => {
            let mut mux = MicroDvdMuxer::new();
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, p).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
        }
        Kind::JacoSub => {
            let mut mux = JacoSubMuxer::new();
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, p).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
        }
        Kind::Scc => {
            let mut mux = SccMuxer::new();
            mux.write_header(&mut mctx, &mut out).unwrap();
            assert_eq!(mctx.streams[0].time_base, AVRational { num: 1, den: 1000 });
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, p).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
        }
        Kind::Sami => unreachable!("SAMI is demux-only"),
    }
    let bytes = out.into_bytes();
    assert_eq!(bytes, oracle, "{}", diff_report(f.name, &bytes, &oracle));
}

#[test]
fn oracle_microdvd_fps() {
    check(&MICRODVD[0]);
}

#[test]
fn oracle_microdvd_style_extradata() {
    check(&MICRODVD[1]);
}

#[test]
fn oracle_microdvd_open_ended() {
    check(&MICRODVD[2]);
}

#[test]
fn oracle_microdvd_duplicates() {
    check(&MICRODVD[3]);
}

#[test]
fn oracle_jacosub_mixed() {
    check(&JACOSUB[0]);
}

#[test]
fn oracle_jacosub_shift_before_timeres() {
    check(&JACOSUB[1]);
}

#[test]
fn oracle_jacosub_default_timeres() {
    check(&JACOSUB[2]);
}

#[test]
fn oracle_sami_basic() {
    check(&SAMI[0]);
}

#[test]
fn oracle_sami_quoted_and_merged() {
    check(&SAMI[1]);
}

#[test]
fn oracle_scc_basic() {
    check(&SCC[0]);
}

#[test]
fn oracle_scc_split() {
    check(&SCC[1]);
}

#[test]
fn oracle_scc_same_timecode() {
    check(&SCC[2]);
}

/// The whole embedded matrix must be reachable through the tables.
#[test]
fn fixture_matrix_complete() {
    assert_eq!(ALL.iter().map(|g| g.len()).sum::<usize>(), 12);
    for group in ALL {
        for f in *group {
            assert!(!load_hex(f.hex).is_empty(), "{}", f.name);
            if let Some(m) = f.mux_hex {
                assert!(!load_hex(m).is_empty(), "{} mux", f.name);
            }
        }
    }
}
