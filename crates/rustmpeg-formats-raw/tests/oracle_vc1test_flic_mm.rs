//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1: VC-1 test bitstream (demux + mux),
//! FLI/FLC/FLX animation (demux) and American Laser Games MM (demux).
//!
//! Fixture bytes are embedded as hex under `tests/vc1test`, `tests/flic` and
//! `tests/mm`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time by each directory's `gen_fixtures.py`
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! with `-f <fmt>` when the probe cannot identify the file). Every fixture is
//! demuxed by the Rust port and compared field by field against that
//! reference: stream fields, packet list, packet positions, flags and payload
//! md5.
//!
//! What the demuxer owns vs. what demux.c adds (documented per packet below):
//! * `pts`/`dts`/`duration` and the KEY flag on audio packets are often
//!   interpolated by `compute_pkt_fields()` after the demuxer returns. The
//!   demuxer-owned values are asserted exactly and the reference is compared
//!   only where the demuxer sets them.
//! * FLIC sets `pts` (frame number), KEY and pos itself; TFTD audio packets
//!   get KEY from the demuxer but no pts.
//! * MM sets `duration` (1 for video except palette chunks, payload length
//!   for audio) and KEY on RAW/INTRA video chunks; it never sets pts/dts.
//! * vc1test copies the frame pts only when the time base is 1/1000 and sets
//!   KEY from the frame header; it never sets dts/duration.
//!
//! vc1test also has a muxer: `gen_fixtures.py` captures
//! `ffmpeg -f vc1test -i <file> -c copy -f vc1test` output and the Rust muxer
//! must reproduce those bytes exactly (including the trailer patch of the
//! 24-bit frame count).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_FLIC, AV_CODEC_ID_MMVIDEO, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_WMV3,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{FlicDemuxer, MmDemuxer, Vc1tDemuxer, Vc1tMuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

/// `codec_name` as ffprobe prints it, for the codecs these demuxers create.
fn codec_name(codec_id: i32) -> &'static str {
    match codec_id {
        AV_CODEC_ID_WMV3 => "wmv3",
        AV_CODEC_ID_FLIC => "flic",
        AV_CODEC_ID_MMVIDEO => "mmvideo",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        other => panic!("unmapped codec id {other}"),
    }
}

/// `channel_layout` name -> mask for the layouts these demuxers can produce.
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "unknown" => 0,
        "mono" => 0x4,
        other => panic!("unmapped channel layout {other}"),
    }
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    size: usize,
    pos: Option<i64>,
    pts: Option<i64>,
    duration: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(path: &str) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "pts" => pkt.pts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string);
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Common harness
// ---------------------------------------------------------------------------

/// Result of running one demuxer over one fixture.
struct DemuxRun {
    /// Error of read_header (None = success).
    header: Option<i32>,
    ctx: Option<AVFormatContext>,
    packets: Vec<rustmpeg_util::AVPacket>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
}

fn run_demux<D: InputFormat>(demux: &mut D, name: &str, data: &[u8]) -> DemuxRun {
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(data);
    match demux.read_header(&mut ctx, &mut io) {
        Err(e) => DemuxRun {
            header: Some(e),
            ctx: None,
            packets: Vec::new(),
            end: 0,
        },
        Ok(()) => {
            let mut packets = Vec::new();
            let end = loop {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(p) => packets.push(p),
                    Err(e) => break e,
                }
            };
            DemuxRun {
                header: None,
                ctx: Some(ctx),
                packets,
                end,
            }
        }
    }
}

/// Assertions shared by every fixture: probe score, header result, format
/// name/long name (context and ffprobe) and the probe score ffprobe reported.
fn check_open(
    name: &str,
    probe: i32,
    expected_probe: i32,
    forced: bool,
    run: &DemuxRun,
    expected_header: Option<i32>,
    r: &Reference,
    format_name: &str,
    format_long_name: &str,
) {
    assert_eq!(probe, expected_probe, "{name}: probe");
    assert_eq!(run.header, expected_header, "{name}: header result");
    if expected_header.is_some() {
        assert_eq!(r.rc, 1, "{name}: ffprobe should fail too");
        return;
    }
    let ctx = run.ctx.as_ref().unwrap_or_else(|| panic!("{name}: ctx"));
    assert_eq!(r.rc, 0, "{name}: ffprobe rc");
    assert_eq!(ctx.format_name, format_name, "{name}: format name");
    assert_eq!(
        ctx.format_long_name, format_long_name,
        "{name}: format long name"
    );
    assert_eq!(
        r.format_field("format_name"),
        Some(format_name),
        "{name}: ffprobe format name"
    );
    assert_eq!(
        r.format_field("format_long_name"),
        Some(format_long_name),
        "{name}: ffprobe format long name"
    );
    assert_eq!(
        r.format_field("nb_streams")
            .map(|v| v.parse::<usize>().unwrap()),
        Some(ctx.streams.len()),
        "{name}: ffprobe stream count"
    );
    if !forced && probe > 0 {
        assert_eq!(
            r.format_field("probe_score")
                .map(|v| v.parse::<i32>().unwrap()),
            Some(probe),
            "{name}: ffprobe probe score"
        );
    }
}

/// Packet fields every demuxer owns: stream index, size, position, corrupt
/// flag and payload md5.
fn check_packet_common(name: &str, idx: usize, p: &rustmpeg_util::AVPacket, rp: &RefPacket) {
    assert_eq!(
        p.stream_index, rp.stream_index,
        "{name}: pkt {idx} stream index"
    );
    assert_eq!(p.size(), rp.size, "{name}: pkt {idx} size");
    match rp.pos {
        Some(pos) => assert_eq!(p.pos, pos, "{name}: pkt {idx} pos"),
        None => assert_eq!(p.pos, -1, "{name}: pkt {idx} pos (ffprobe N/A)"),
    }
    assert_eq!(
        p.flags & pkt_flag::CORRUPT != 0,
        rp.flags.contains('C'),
        "{name}: pkt {idx} corrupt flag"
    );
    if let Some(hash) = &rp.data_hash {
        assert_eq!(md5_hex(p.data()), *hash, "{name}: pkt {idx} md5");
    }
}

// ---------------------------------------------------------------------------
// vc1test
// ---------------------------------------------------------------------------

struct Vc1StreamExpect {
    width: i32,
    height: i32,
    time_base: AVRational,
    /// st.duration from the header (frame count), None for NOPTS.
    duration_ts: Option<i64>,
}

struct Vc1Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
    stream: Option<Vc1StreamExpect>,
    /// Remuxed bytes captured from the system vc1test muxer.
    remux: Option<&'static str>,
}

const VC1_FIXTURES: &[Vc1Fixture] = &[
    Vc1Fixture {
        name: "vc1test_fps25",
        input: "tests/vc1test/vc1test_fps25.rcv.hex",
        reference: "tests/vc1test/vc1test_fps25.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 25),
            duration_ts: Some(2),
        }),
        remux: Some("tests/vc1test/vc1test_fps25.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_vfr",
        input: "tests/vc1test/vc1test_vfr.rcv.hex",
        reference: "tests/vc1test/vc1test_vfr.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 1000),
            duration_ts: None,
        }),
        remux: Some("tests/vc1test/vc1test_vfr.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_fps0",
        input: "tests/vc1test/vc1test_fps0.rcv.hex",
        reference: "tests/vc1test/vc1test_fps0.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 1),
            duration_ts: Some(1),
        }),
        remux: Some("tests/vc1test/vc1test_fps0.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_fps30",
        input: "tests/vc1test/vc1test_fps30.rcv.hex",
        reference: "tests/vc1test/vc1test_fps30.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 30),
            duration_ts: Some(1),
        }),
        remux: Some("tests/vc1test/vc1test_fps30.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_frames0",
        input: "tests/vc1test/vc1test_frames0.rcv.hex",
        reference: "tests/vc1test/vc1test_frames0.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 12),
            duration_ts: Some(0),
        }),
        remux: Some("tests/vc1test/vc1test_frames0.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_hdr_only",
        input: "tests/vc1test/vc1test_hdr_only.rcv.hex",
        reference: "tests/vc1test/vc1test_hdr_only.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 25),
            duration_ts: Some(0),
        }),
        remux: Some("tests/vc1test/vc1test_hdr_only.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_short_frame",
        input: "tests/vc1test/vc1test_short_frame.rcv.hex",
        reference: "tests/vc1test/vc1test_short_frame.rcv.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 25),
            duration_ts: Some(1),
        }),
        remux: Some("tests/vc1test/vc1test_short_frame.remux.rcv.hex"),
    },
    Vc1Fixture {
        name: "vc1test_bad_marker",
        input: "tests/vc1test/vc1test_bad_marker.rcv.hex",
        reference: "tests/vc1test/vc1test_bad_marker.rcv.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
        remux: None,
    },
    Vc1Fixture {
        name: "vc1test_bad_magic",
        input: "tests/vc1test/vc1test_bad_magic.rcv.hex",
        reference: "tests/vc1test/vc1test_bad_magic.rcv.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
        remux: None,
    },
    Vc1Fixture {
        name: "vc1test_short_extra",
        input: "tests/vc1test/vc1test_short_extra.rcv.hex",
        reference: "tests/vc1test/vc1test_short_extra.rcv.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
        remux: None,
    },
    Vc1Fixture {
        name: "vc1test_probe_short",
        input: "tests/vc1test/vc1test_probe_short.rcv.hex",
        reference: "tests/vc1test/vc1test_probe_short.rcv.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        // Short reads return 0: fps 0 defaults to 1 and the marker half-word
        // still reads as 0xC.
        stream: Some(Vc1StreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 1),
            duration_ts: Some(1),
        }),
        remux: None,
    },
];

#[test]
fn vc1test_demux_oracle() {
    for f in VC1_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = Vc1tDemuxer::new();
        let probe = demux.probe(&data);
        let run = run_demux(&mut demux, f.name, &data);
        check_open(
            f.name,
            probe,
            f.probe,
            f.forced,
            &run,
            f.header_error,
            &r,
            "vc1test",
            "VC-1 test bitstream",
        );
        let Some(expect) = &f.stream else { continue };
        let ctx = run.ctx.as_ref().unwrap();
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: type",
            f.name
        );
        assert_eq!(r.stream_field(0, "codec_type"), Some("video"));
        assert_eq!(
            codec_name(st.codecpar.codec_id),
            "wmv3",
            "{}: codec",
            f.name
        );
        assert_eq!(r.stream_field(0, "codec_name"), Some("wmv3"));
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.width, expect.width, "{}: width", f.name);
        assert_eq!(st.codecpar.height, expect.height, "{}: height", f.name);
        assert_eq!(
            r.stream_field_i64(0, "width"),
            Some(i64::from(expect.width))
        );
        assert_eq!(
            r.stream_field_i64(0, "height"),
            Some(i64::from(expect.height))
        );
        assert_eq!(st.time_base, expect.time_base, "{}: time base", f.name);
        assert_eq!(
            parse_rational(r.stream_field(0, "time_base").unwrap()),
            expect.time_base,
            "{}: ffprobe time base",
            f.name
        );
        match expect.duration_ts {
            Some(d) => {
                assert_eq!(st.duration, d, "{}: stream duration", f.name);
                assert_eq!(r.stream_field_i64(0, "duration_ts"), Some(d));
            }
            None => {
                assert_eq!(
                    st.duration, AV_NOPTS_VALUE,
                    "{}: duration untouched",
                    f.name
                );
                assert_eq!(r.stream_field_i64(0, "duration_ts"), None);
            }
        }
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start untouched", f.name);
        assert_eq!(st.codecpar.extradata.len(), 4, "{}: extradata", f.name);
        assert_eq!(
            r.stream_field_i64(0, "extradata_size"),
            Some(4),
            "{}: ffprobe extradata size",
            f.name
        );
        assert_eq!(
            Some(md5_hex(&st.codecpar.extradata)),
            r.stream_field(0, "extradata_hash")
                .and_then(|v| v.strip_prefix("MD5:"))
                .map(str::to_string),
            "{}: extradata hash",
            f.name
        );

        assert_eq!(
            run.packets.len(),
            r.packets.len(),
            "{}: packet count",
            f.name
        );
        for (idx, (p, rp)) in run.packets.iter().zip(&r.packets).enumerate() {
            check_packet_common(f.name, idx, p, rp);
            // pts is demuxer-owned only for the 1/1000 time base.
            if expect.time_base.den == 1000 {
                assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            } else {
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts default", f.name);
                assert_eq!(rp.pts, None, "{}: pkt {idx} ffprobe pts N/A", f.name);
            }
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key flag",
                f.name
            );
        }
        assert_eq!(run.end, f.end, "{}: end of stream", f.name);
    }
}

#[test]
fn vc1test_mux_oracle() {
    for f in VC1_FIXTURES {
        let Some(remux) = f.remux else { continue };
        let data = load_hex(f.input);
        let expected = load_hex(remux);
        let mut demux = Vc1tDemuxer::new();
        let run = run_demux(&mut demux, f.name, &data);
        assert_eq!(run.header, None, "{}: header", f.name);
        let mut ctx = run.ctx.unwrap();
        // The CLI passes the demuxed stream state through and the packets it
        // demuxed, so the muxer sees the same context.
        let mut mux = Vc1tMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: write_header {e}", f.name));
        for p in &run.packets {
            mux.write_packet(&mut ctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: write_packet {e}", f.name));
        }
        mux.write_trailer_seekable(&mut out)
            .unwrap_or_else(|e| panic!("{}: write_trailer {e}", f.name));
        assert_eq!(
            out.into_bytes(),
            expected,
            "{}: muxed bytes differ from the system muxer",
            f.name
        );
    }
}

// ---------------------------------------------------------------------------
// FLIC
// ---------------------------------------------------------------------------

struct FlicAudioExpect {
    sample_rate: i32,
    time_base: AVRational,
    block_align: i32,
}

struct FlicStreamExpect {
    width: i32,
    height: i32,
    time_base: AVRational,
    extradata_len: usize,
    audio: Option<FlicAudioExpect>,
}

struct FlicFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
    stream: Option<FlicStreamExpect>,
}

const FLIC_FIXTURES: &[FlicFixture] = &[
    FlicFixture {
        name: "flic_fli",
        input: "tests/flic/flic_fli.fli.hex",
        reference: "tests/flic/flic_fli.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_fli_speed0",
        input: "tests/flic/flic_fli_speed0.fli.hex",
        reference: "tests/flic/flic_fli_speed0.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 64,
            height: 48,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_flc",
        input: "tests/flic/flic_flc.fli.hex",
        reference: "tests/flic/flic_flc.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 160,
            height: 120,
            time_base: AVRational::new(7, 1000),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_flx",
        input: "tests/flic/flic_flx.fli.hex",
        reference: "tests/flic/flic_flx.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 10,
            height: 20,
            time_base: AVRational::new(1, 100),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_wh0",
        input: "tests/flic/flic_wh0.fli.hex",
        reference: "tests/flic/flic_wh0.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 640,
            height: 480,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_w0",
        input: "tests/flic/flic_w0.fli.hex",
        reference: "tests/flic/flic_w0.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 640,
            height: 480,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_magicarp",
        input: "tests/flic/flic_magicarp.fli.hex",
        reference: "tests/flic/flic_magicarp.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 80,
            height: 60,
            time_base: AVRational::new(1, 14),
            extradata_len: 12,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_tftd",
        input: "tests/flic/flic_tftd.fli.hex",
        reference: "tests/flic/flic_tftd.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(2, 2205),
            extradata_len: 128,
            audio: Some(FlicAudioExpect {
                sample_rate: 22050,
                time_base: AVRational::new(1, 22050),
                block_align: 20,
            }),
        }),
    },
    FlicFixture {
        name: "flic_tftd_short",
        input: "tests/flic/flic_tftd_short.fli.hex",
        reference: "tests/flic/flic_tftd_short.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(4, 2205),
            extradata_len: 128,
            audio: Some(FlicAudioExpect {
                sample_rate: 22050,
                time_base: AVRational::new(1, 22050),
                block_align: 40,
            }),
        }),
    },
    FlicFixture {
        name: "flic_bad_magic",
        input: "tests/flic/flic_bad_magic.fli.hex",
        reference: "tests/flic/flic_bad_magic.fli.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    FlicFixture {
        name: "flic_short_header",
        input: "tests/flic/flic_short_header.fli.hex",
        reference: "tests/flic/flic_short_header.fli.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    FlicFixture {
        name: "flic_hdr_only",
        input: "tests/flic/flic_hdr_only.fli.hex",
        reference: "tests/flic/flic_hdr_only.fli.ffprobe.txt",
        probe: 99,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    FlicFixture {
        name: "flic_preamble_only",
        input: "tests/flic/flic_preamble_only.fli.hex",
        reference: "tests/flic/flic_preamble_only.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_trunc_video",
        input: "tests/flic/flic_trunc_video.fli.hex",
        reference: "tests/flic/flic_trunc_video.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_size_small",
        input: "tests/flic/flic_size_small.fli.hex",
        reference: "tests/flic/flic_size_small.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_skip_then_video",
        input: "tests/flic/flic_skip_then_video.fli.hex",
        reference: "tests/flic/flic_skip_then_video.fli.ffprobe.txt",
        probe: 99,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 320,
            height: 200,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_speed_big",
        input: "tests/flic/flic_speed_big.fli.hex",
        reference: "tests/flic/flic_speed_big.fli.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 32,
            height: 24,
            time_base: AVRational::new(3, 1),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_width_big",
        input: "tests/flic/flic_width_big.fli.hex",
        reference: "tests/flic/flic_width_big.fli.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(FlicStreamExpect {
            width: 5000,
            height: 100,
            time_base: AVRational::new(1, 14),
            extradata_len: 128,
            audio: None,
        }),
    },
    FlicFixture {
        name: "flic_probe_short",
        input: "tests/flic/flic_probe_short.fli.hex",
        reference: "tests/flic/flic_probe_short.fli.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
];

#[test]
fn flic_demux_oracle() {
    for f in FLIC_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = FlicDemuxer::new();
        let probe = demux.probe(&data);
        let run = run_demux(&mut demux, f.name, &data);
        check_open(
            f.name,
            probe,
            f.probe,
            f.forced,
            &run,
            f.header_error,
            &r,
            "flic",
            "FLI/FLC/FLX animation",
        );
        let Some(expect) = &f.stream else { continue };
        let ctx = run.ctx.as_ref().unwrap();
        let nb_streams = if expect.audio.is_some() { 2 } else { 1 };
        assert_eq!(ctx.streams.len(), nb_streams, "{}: stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: type",
            f.name
        );
        assert_eq!(r.stream_field(0, "codec_type"), Some("video"));
        assert_eq!(
            codec_name(st.codecpar.codec_id),
            "flic",
            "{}: codec",
            f.name
        );
        assert_eq!(r.stream_field(0, "codec_name"), Some("flic"));
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.width, expect.width, "{}: width", f.name);
        assert_eq!(st.codecpar.height, expect.height, "{}: height", f.name);
        assert_eq!(
            r.stream_field_i64(0, "width"),
            Some(i64::from(expect.width))
        );
        assert_eq!(
            r.stream_field_i64(0, "height"),
            Some(i64::from(expect.height))
        );
        assert_eq!(st.time_base, expect.time_base, "{}: time base", f.name);
        assert_eq!(
            parse_rational(r.stream_field(0, "time_base").unwrap()),
            expect.time_base,
            "{}: ffprobe time base",
            f.name
        );
        // The demuxer never sets a stream duration; ffprobe may estimate one.
        assert_eq!(
            st.duration, AV_NOPTS_VALUE,
            "{}: duration untouched",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start untouched", f.name);
        assert_eq!(
            st.codecpar.extradata.len(),
            expect.extradata_len,
            "{}: extradata",
            f.name
        );
        assert_eq!(
            r.stream_field_i64(0, "extradata_size"),
            Some(expect.extradata_len as i64)
        );
        assert_eq!(
            Some(md5_hex(&st.codecpar.extradata)),
            r.stream_field(0, "extradata_hash")
                .and_then(|v| v.strip_prefix("MD5:"))
                .map(str::to_string),
            "{}: extradata hash",
            f.name
        );

        if let Some(audio) = &expect.audio {
            let ast = &ctx.streams[1];
            assert_eq!(
                ast.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                "{}: a type",
                f.name
            );
            assert_eq!(r.stream_field(1, "codec_type"), Some("audio"));
            assert_eq!(
                codec_name(ast.codecpar.codec_id),
                "pcm_u8",
                "{}: a codec",
                f.name
            );
            assert_eq!(r.stream_field(1, "codec_name"), Some("pcm_u8"));
            assert_eq!(ast.codecpar.codec_tag, 0, "{}: a codec tag", f.name);
            assert_eq!(
                ast.codecpar.sample_rate, audio.sample_rate,
                "{}: a rate",
                f.name
            );
            assert_eq!(
                r.stream_field_i64(1, "sample_rate"),
                Some(i64::from(audio.sample_rate))
            );
            assert_eq!(
                ast.codecpar.ch_layout.nb_channels, 1,
                "{}: a channels",
                f.name
            );
            assert_eq!(r.stream_field_i64(1, "channels"), Some(1));
            assert_eq!(ast.codecpar.ch_layout.mask, 0x4, "{}: a layout", f.name);
            assert_eq!(
                layout_mask_from_name(r.stream_field(1, "channel_layout").unwrap_or("unknown")),
                0x4,
                "{}: ffprobe a layout",
                f.name
            );
            assert_eq!(ast.time_base, audio.time_base, "{}: a time base", f.name);
            assert_eq!(
                parse_rational(r.stream_field(1, "time_base").unwrap()),
                audio.time_base
            );
            assert_eq!(
                ast.codecpar.block_align, audio.block_align,
                "{}: a align",
                f.name
            );
            assert_eq!(ast.codecpar.bits_per_coded_sample, 8, "{}: a bits", f.name);
            // Upstream bug: bit_rate is derived from the video stream's
            // sample rate (0), so it stays 0.
            assert_eq!(ast.codecpar.bit_rate, 0, "{}: a bit rate", f.name);
            assert_eq!(ast.codecpar.extradata.len(), 0, "{}: a extradata", f.name);
            assert_eq!(
                ast.duration, AV_NOPTS_VALUE,
                "{}: a duration untouched",
                f.name
            );
        }

        assert_eq!(
            run.packets.len(),
            r.packets.len(),
            "{}: packet count",
            f.name
        );
        for (idx, (p, rp)) in run.packets.iter().zip(&r.packets).enumerate() {
            check_packet_common(f.name, idx, p, rp);
            if p.stream_index == 0 {
                // FLIC sets pts = frame number itself.
                assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            } else {
                // TFTD audio: the demuxer leaves pts unset.
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} a pts", f.name);
            }
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key flag",
                f.name
            );
        }
        assert_eq!(run.end, f.end, "{}: end of stream", f.name);
    }
}

// ---------------------------------------------------------------------------
// MM
// ---------------------------------------------------------------------------

struct MmStreamExpect {
    width: i32,
    height: i32,
    time_base: AVRational,
    audio: bool,
}

struct MmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
    streams: Option<&'static [MmStreamExpect]>,
}

const MM_STREAMS_VIDEO: &[MmStreamExpect] = &[MmStreamExpect {
    width: 320,
    height: 200,
    time_base: AVRational::new(1, 15),
    audio: false,
}];

const MM_STREAMS_AV: &[MmStreamExpect] = &[
    MmStreamExpect {
        width: 320,
        height: 200,
        time_base: AVRational::new(1, 15),
        audio: false,
    },
    MmStreamExpect {
        width: 0,
        height: 0,
        time_base: AVRational::new(1, 8000),
        audio: true,
    },
];

const MM_STREAMS_AV2: &[MmStreamExpect] = &[
    MmStreamExpect {
        width: 320,
        height: 200,
        time_base: AVRational::new(1, 24),
        audio: false,
    },
    MmStreamExpect {
        width: 0,
        height: 0,
        time_base: AVRational::new(1, 8000),
        audio: true,
    },
];

const MM_FIXTURES: &[MmFixture] = &[
    MmFixture {
        name: "mm_video",
        input: "tests/mm/mm_video.mm.hex",
        reference: "tests/mm/mm_video.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_VIDEO),
    },
    MmFixture {
        name: "mm_av",
        input: "tests/mm/mm_av.mm.hex",
        reference: "tests/mm/mm_av.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_av2",
        input: "tests/mm/mm_av2.mm.hex",
        reference: "tests/mm/mm_av2.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV2),
    },
    MmFixture {
        name: "mm_skip",
        input: "tests/mm/mm_skip.mm.hex",
        reference: "tests/mm/mm_skip.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_audio_no_stream",
        input: "tests/mm/mm_audio_no_stream.mm.hex",
        reference: "tests/mm/mm_audio_no_stream.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        // read_packet rejects an audio chunk without a second stream;
        // demux.c swallows the error during find_stream_info (ffprobe rc 0).
        end: AVERROR_INVALIDDATA,
        streams: Some(MM_STREAMS_VIDEO),
    },
    MmFixture {
        name: "mm_bad_header",
        input: "tests/mm/mm_bad_header.mm.hex",
        reference: "tests/mm/mm_bad_header.mm.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        streams: None,
    },
    MmFixture {
        name: "mm_len_small",
        input: "tests/mm/mm_len_small.mm.hex",
        reference: "tests/mm/mm_len_small.mm.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        streams: None,
    },
    MmFixture {
        name: "mm_hdr_only",
        input: "tests/mm/mm_hdr_only.mm.hex",
        reference: "tests/mm/mm_hdr_only.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_short_payload",
        input: "tests/mm/mm_short_payload.mm.hex",
        reference: "tests/mm/mm_short_payload.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_audio_short",
        input: "tests/mm/mm_audio_short.mm.hex",
        reference: "tests/mm/mm_audio_short.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_unknown_only",
        input: "tests/mm/mm_unknown_only.mm.hex",
        reference: "tests/mm/mm_unknown_only.mm.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_probe_short",
        input: "tests/mm/mm_probe_short.mm.hex",
        reference: "tests/mm/mm_probe_short.mm.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(MM_STREAMS_AV),
    },
    MmFixture {
        name: "mm_fps0",
        input: "tests/mm/mm_fps0.mm.hex",
        reference: "tests/mm/mm_fps0.mm.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        // Invalid frame rate: avpriv_set_pts_info leaves the upstream
        // default 1/90000 in place.
        streams: Some(&[
            MmStreamExpect {
                width: 320,
                height: 200,
                time_base: AVRational::new(1, 90000),
                audio: false,
            },
            MmStreamExpect {
                width: 0,
                height: 0,
                time_base: AVRational::new(1, 8000),
                audio: true,
            },
        ]),
    },
    MmFixture {
        name: "mm_fps61",
        input: "tests/mm/mm_fps61.mm.hex",
        reference: "tests/mm/mm_fps61.mm.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        streams: Some(&[
            MmStreamExpect {
                width: 320,
                height: 200,
                time_base: AVRational::new(1, 61),
                audio: false,
            },
            MmStreamExpect {
                width: 0,
                height: 0,
                time_base: AVRational::new(1, 8000),
                audio: true,
            },
        ]),
    },
];

#[test]
fn mm_demux_oracle() {
    for f in MM_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = MmDemuxer::new();
        let probe = demux.probe(&data);
        let run = run_demux(&mut demux, f.name, &data);
        check_open(
            f.name,
            probe,
            f.probe,
            f.forced,
            &run,
            f.header_error,
            &r,
            "mm",
            "American Laser Games MM",
        );
        let Some(streams) = f.streams else { continue };
        let ctx = run.ctx.as_ref().unwrap();
        assert_eq!(ctx.streams.len(), streams.len(), "{}: stream count", f.name);
        for (i, expect) in streams.iter().enumerate() {
            let st = &ctx.streams[i];
            if expect.audio {
                assert_eq!(
                    st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                    "{}: st {i} type",
                    f.name
                );
                assert_eq!(r.stream_field(i, "codec_type"), Some("audio"));
                assert_eq!(codec_name(st.codecpar.codec_id), "pcm_u8");
                assert_eq!(r.stream_field(i, "codec_name"), Some("pcm_u8"));
                assert_eq!(st.codecpar.sample_rate, 8000, "{}: st {i} rate", f.name);
                assert_eq!(r.stream_field_i64(i, "sample_rate"), Some(8000));
                assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
                assert_eq!(r.stream_field_i64(i, "channels"), Some(1));
                assert_eq!(st.codecpar.ch_layout.mask, 0x4);
                assert_eq!(
                    layout_mask_from_name(r.stream_field(i, "channel_layout").unwrap_or("unknown")),
                    0x4
                );
            } else {
                assert_eq!(
                    st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
                    "{}: st {i} type",
                    f.name
                );
                assert_eq!(r.stream_field(i, "codec_type"), Some("video"));
                assert_eq!(codec_name(st.codecpar.codec_id), "mmvideo");
                assert_eq!(r.stream_field(i, "codec_name"), Some("mmvideo"));
                assert_eq!(st.codecpar.width, expect.width, "{}: st {i} w", f.name);
                assert_eq!(st.codecpar.height, expect.height, "{}: st {i} h", f.name);
                assert_eq!(
                    r.stream_field_i64(i, "width"),
                    Some(i64::from(expect.width))
                );
                assert_eq!(
                    r.stream_field_i64(i, "height"),
                    Some(i64::from(expect.height))
                );
            }
            assert_eq!(st.codecpar.codec_tag, 0, "{}: st {i} tag", f.name);
            assert_eq!(st.time_base, expect.time_base, "{}: st {i} tb", f.name);
            assert_eq!(
                parse_rational(r.stream_field(i, "time_base").unwrap()),
                expect.time_base,
                "{}: st {i} ffprobe tb",
                f.name
            );
            // The demuxer never sets a stream duration; ffprobe estimates one
            // from the bit rate.
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: st {i} duration", f.name);
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: st {i} start", f.name);
        }

        assert_eq!(
            run.packets.len(),
            r.packets.len(),
            "{}: packet count",
            f.name
        );
        for (idx, (p, rp)) in run.packets.iter().zip(&r.packets).enumerate() {
            check_packet_common(f.name, idx, p, rp);
            // The demuxer never sets pts/dts.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts default", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            if p.stream_index == 1 {
                // Audio: duration = the chunk length (even when av_get_packet
                // returned a short, corrupt packet); the KEY flag ffprobe
                // shows is added by demux.c for audio packets.
                assert_eq!(Some(p.duration), rp.duration, "{}: pkt {idx} a dur", f.name);
                assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} a key", f.name);
            } else {
                // Video: duration 1 except palette chunks, which carry their
                // type in the first two payload bytes.
                let chunk_type = u16::from_le_bytes([p.data()[0], p.data()[1]]);
                let expect_dur = if chunk_type == 0x31 { 0 } else { 1 };
                assert_eq!(p.duration, expect_dur, "{}: pkt {idx} dur", f.name);
                assert_eq!(
                    p.flags & pkt_flag::KEY != 0,
                    rp.flags.contains('K'),
                    "{}: pkt {idx} key flag",
                    f.name
                );
            }
        }
        assert_eq!(run.end, f.end, "{}: end of stream", f.name);
    }
}
