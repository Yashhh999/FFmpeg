//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers newly ported from release/9.1 into this crate: HCOM
//! (`hcom.c`), raw OSQ (`osq.c`) and LVF (`lvfdec.c`).
//!
//! Fixture bytes are embedded as hex under `tests/hcom/`, `tests/osq/` and
//! `tests/lvf/`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time (`ffprobe -show_format -show_streams
//! -show_packets -show_data_hash md5`, add `-f <fmt>` when the crafted file
//! does not probe). Every fixture is demuxed by the Rust port and compared
//! field by field against that reference: container name, stream fields the
//! demuxer owns, and the packet list (stream, size, pos, pts where the
//! demuxer sets it, payload MD5).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * `dts`/`duration` (and HCOM/OSQ `pts`) are interpolated by
//!   `compute_pkt_fields()`; the demuxers do not set them, so the tests
//!   assert they stay at the AVPacket defaults.
//! * `AV_PKT_FLAG_KEY` is added by demux.c for intra-only codecs; only LVF
//!   sets it itself (chunk flag bit 12), so LVF tests compare it exactly.
//! * Stream `bit_rate`, `sample_fmt`, `bits_per_sample`, `r_frame_rate`,
//!   `avg_frame_rate`, `start_time` estimates and `duration` estimates are
//!   filled by `avformat_find_stream_info`, not by these demuxers.
//! * No HCOM, OSQ or LVF muxer exists in FFmpeg 9.1, so there is no
//!   byte-exact mux replay to check; fixtures are crafted from the C header
//!   logic.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_HCOM, AV_CODEC_ID_NONE, AV_CODEC_ID_OSQ, AV_CODEC_ID_PCM_ALAW,
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_RAWVIDEO, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{HcomDemuxer, LvfDemuxer, OsqDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, pkt_flag,
};

// ---------------------------------------------------------------------------
// Fixture loading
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

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }

    fn key(&self) -> bool {
        self.flags.contains('K')
    }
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

fn parse_rational(v: &str) -> AVRational {
    let (n, d) = v.split_once('/').unwrap_or_else(|| panic!("rational {v}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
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
        let line = line.trim_end_matches('\r');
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
            "[stderr]" => break,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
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

    fn stream_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn stream_rational(&self, idx: usize, key: &str) -> AVRational {
        parse_rational(self.stream_field(idx, key).unwrap())
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn compare_format(label: &str, r: &Reference, ctx: &AVFormatContext, name: &str, long: &str) {
    assert_eq!(ctx.format_name, name, "{label}: format name");
    assert_eq!(ctx.format_long_name, long, "{label}: long name");
    assert_eq!(
        r.format_field("format_name"),
        Some(name),
        "{label}: ref format name"
    );
    assert_eq!(
        r.format_field("format_long_name"),
        Some(long),
        "{label}: ref long name"
    );
}

fn compare_probe(label: &str, r: &Reference, forced: bool, probe: i32) {
    if !forced {
        let want = probe.to_string();
        assert_eq!(
            r.format_field("probe_score"),
            Some(want.as_str()),
            "{label}: probe score"
        );
    }
}

fn compare_payload(label: &str, idx: usize, p: &rustmpeg_util::AVPacket, rp: &RefPacket) {
    if let Some(hash) = &rp.data_hash {
        assert_eq!(md5_hex(p.data()), *hash, "{label}: pkt {idx} md5");
    }
}

/// `extradata_size` / `extradata_hash` as printed by ffprobe.
fn compare_extradata(label: &str, r: &Reference, idx: usize, extradata: &[u8]) {
    let hash = r.stream_field(idx, "extradata_hash");
    let size = r.stream_i64(idx, "extradata_size");
    if extradata.is_empty() {
        assert_eq!(hash, None, "{label}: unexpected ref extradata");
        assert_eq!(size, None, "{label}: unexpected ref extradata size");
    } else {
        assert_eq!(
            size,
            Some(extradata.len() as i64),
            "{label}: extradata size"
        );
        assert_eq!(
            hash,
            Some(format!("MD5:{}", md5_hex(extradata)).as_str()),
            "{label}: extradata hash"
        );
    }
}

// ---------------------------------------------------------------------------
// HCOM (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct HcomFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// Reference was captured with `-f hcom` (probe_score not meaningful).
    forced: bool,
    header_error: Option<i32>,
    end: i32,
}

const HCOM_FIXTURES: &[HcomFixture] = &[
    HcomFixture {
        name: "hcom_basic",
        input: "tests/hcom/hcom_basic.hcom.hex",
        reference: "tests/hcom/hcom_basic.hcom.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    HcomFixture {
        name: "hcom_div4",
        input: "tests/hcom/hcom_div4.hcom.hex",
        reference: "tests/hcom/hcom_div4.hcom.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    HcomFixture {
        name: "hcom_no_payload",
        input: "tests/hcom/hcom_no_payload.hcom.hex",
        reference: "tests/hcom/hcom_no_payload.hcom.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    HcomFixture {
        name: "hcom_bad_comp",
        input: "tests/hcom/hcom_bad_comp.hcom.hex",
        reference: "tests/hcom/hcom_bad_comp.hcom.ffprobe.txt",
        probe: 100,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    HcomFixture {
        name: "hcom_bad_div0",
        input: "tests/hcom/hcom_bad_div0.hcom.hex",
        reference: "tests/hcom/hcom_bad_div0.hcom.ffprobe.txt",
        probe: 100,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    HcomFixture {
        name: "hcom_bad_div5",
        input: "tests/hcom/hcom_bad_div5.hcom.hex",
        reference: "tests/hcom/hcom_bad_div5.hcom.ffprobe.txt",
        probe: 100,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    HcomFixture {
        name: "hcom_short_dict",
        input: "tests/hcom/hcom_short_dict.hcom.hex",
        reference: "tests/hcom/hcom_short_dict.hcom.ffprobe.txt",
        probe: 100,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    HcomFixture {
        name: "hcom_probe132",
        input: "tests/hcom/hcom_probe132.hcom.hex",
        reference: "tests/hcom/hcom_probe132.hcom.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    HcomFixture {
        name: "hcom_tiny",
        input: "tests/hcom/hcom_tiny.hcom.hex",
        reference: "tests/hcom/hcom_tiny.hcom.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
];

#[test]
fn oracle_hcom_demux() {
    for f in HCOM_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = HcomDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "hcom", "Macintosh HCOM");
        compare_probe(f.name, &r, f.forced, f.probe);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_type"),
            Some("audio"),
            "{}: ref codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_HCOM,
            "{}: codec id",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some("hcom"),
            "{}: ref codec name",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            r.stream_field(0, "codec_tag"),
            Some("0x0000"),
            "{}: ref codec tag",
            f.name
        );
        assert_eq!(
            Some(i64::from(st.codecpar.sample_rate)),
            r.stream_i64(0, "sample_rate"),
            "{}: sample rate",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: channels", f.name);
        assert_eq!(
            r.stream_i64(0, "channels"),
            Some(1),
            "{}: ref channels",
            f.name
        );
        // hcom.c assigns nb_channels directly; the mask stays 0.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("unknown"),
            "{}: ref channel layout",
            f.name
        );
        assert_eq!(st.codecpar.block_align, 4, "{}: block align", f.name);
        assert_eq!(
            st.time_base,
            r.stream_rational(0, "time_base"),
            "{}: time base",
            f.name
        );
        assert_eq!(
            st.start_time, AV_NOPTS_VALUE,
            "{}: start time untouched",
            f.name
        );
        assert_eq!(
            r.stream_i64(0, "start_pts"),
            None,
            "{}: ref start pts N/A",
            f.name
        );
        assert_eq!(
            st.duration, AV_NOPTS_VALUE,
            "{}: duration untouched",
            f.name
        );
        compare_extradata(f.name, &r, 0, &st.codecpar.extradata);
        let stream_tb = st.time_base;

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            // ff_pcm_read_packet clears CORRUPT after av_get_packet.
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt",
                f.name
            );
            // KEY is added by demux.c (intra-only codec), not the demuxer.
            assert!(rp.key(), "{}: pkt {idx} ref key", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY,
                0,
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts left to demux.c",
                f.name
            );
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration left to demux.c",
                f.name
            );
            assert_eq!(p.time_base, stream_tb, "{}: pkt {idx} time base", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}

// ---------------------------------------------------------------------------
// OSQ (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct OsqFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
}

const OSQ_FIXTURES: &[OsqFixture] = &[
    OsqFixture {
        name: "osq_basic",
        input: "tests/osq/osq_basic.osq.hex",
        reference: "tests/osq/osq_basic.osq.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    OsqFixture {
        name: "osq_stereo",
        input: "tests/osq/osq_stereo.osq.hex",
        reference: "tests/osq/osq_stereo.osq.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    OsqFixture {
        name: "osq_extra_chunk",
        input: "tests/osq/osq_extra_chunk.osq.hex",
        reference: "tests/osq/osq_extra_chunk.osq.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    OsqFixture {
        name: "osq_no_payload",
        input: "tests/osq/osq_no_payload.osq.hex",
        reference: "tests/osq/osq_no_payload.osq.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
    },
    OsqFixture {
        name: "osq_bad_magic",
        input: "tests/osq/osq_bad_magic.osq.hex",
        reference: "tests/osq/osq_bad_magic.osq.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    OsqFixture {
        name: "osq_bad_size",
        input: "tests/osq/osq_bad_size.osq.hex",
        reference: "tests/osq/osq_bad_size.osq.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    OsqFixture {
        name: "osq_no_data",
        input: "tests/osq/osq_no_data.osq.hex",
        reference: "tests/osq/osq_no_data.osq.ffprobe.txt",
        probe: 100,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    OsqFixture {
        name: "osq_trunc",
        input: "tests/osq/osq_trunc.osq.hex",
        reference: "tests/osq/osq_trunc.osq.ffprobe.txt",
        probe: 100,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
];

#[test]
fn oracle_osq_demux() {
    for f in OSQ_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = OsqDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "osq", "raw OSQ");
        compare_probe(f.name, &r, f.forced, f.probe);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_type"),
            Some("audio"),
            "{}: ref codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_OSQ,
            "{}: codec id",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some("osq"),
            "{}: ref codec name",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            Some(i64::from(st.codecpar.sample_rate)),
            r.stream_i64(0, "sample_rate"),
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            Some(i64::from(st.codecpar.ch_layout.nb_channels)),
            r.stream_i64(0, "channels"),
            "{}: channels",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("unknown"),
            "{}: ref channel layout",
            f.name
        );
        assert_eq!(
            st.time_base,
            r.stream_rational(0, "time_base"),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            r.stream_i64(0, "start_pts"),
            Some(0),
            "{}: ref start pts",
            f.name
        );
        assert_eq!(
            Some(st.duration),
            r.stream_i64(0, "duration_ts"),
            "{}: stream duration",
            f.name
        );
        // ff_get_extradata copies the 48-byte OSQ header verbatim.
        assert_eq!(st.codecpar.extradata, data[8..56], "{}: extradata", f.name);
        compare_extradata(f.name, &r, 0, &st.codecpar.extradata);
        let stream_tb = st.time_base;

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert!(rp.key(), "{}: pkt {idx} ref key", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY,
                0,
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts left to demux.c",
                f.name
            );
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration left to demux.c",
                f.name
            );
            assert_eq!(p.time_base, stream_tb, "{}: pkt {idx} time base", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}

// ---------------------------------------------------------------------------
// LVF (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct LvfFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
    /// (codec id, codec tag) per stream created by read_header.
    streams: &'static [(i32, u32)],
    /// Expected demuxer-set KEY flag per packet.
    keys: &'static [bool],
}

const LVF_FIXTURES: &[LvfFixture] = &[
    LvfFixture {
        name: "lvf_av",
        input: "tests/lvf/lvf_av.lvf.hex",
        reference: "tests/lvf/lvf_av.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: &[
            (AV_CODEC_ID_RAWVIDEO, 0x3259_5559),
            (AV_CODEC_ID_PCM_S16LE, 1),
        ],
        keys: &[true, false, false, true],
    },
    LvfFixture {
        name: "lvf_audio",
        input: "tests/lvf/lvf_audio.lvf.hex",
        reference: "tests/lvf/lvf_audio.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        streams: &[(AV_CODEC_ID_PCM_ALAW, 6)],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_bad_pkt_size",
        input: "tests/lvf/lvf_bad_pkt_size.lvf.hex",
        reference: "tests/lvf/lvf_bad_pkt_size.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        streams: &[
            (AV_CODEC_ID_RAWVIDEO, 0x3259_5559),
            (AV_CODEC_ID_PCM_S16LE, 1),
        ],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_audio_no_stream",
        input: "tests/lvf/lvf_audio_no_stream.lvf.hex",
        reference: "tests/lvf/lvf_audio_no_stream.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        streams: &[(AV_CODEC_ID_RAWVIDEO, 0x3259_5559)],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_no_streams",
        input: "tests/lvf/lvf_no_streams.lvf.hex",
        reference: "tests/lvf/lvf_no_streams.lvf.ffprobe.txt",
        probe: 12,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        streams: &[],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_three_streams",
        input: "tests/lvf/lvf_three_streams.lvf.hex",
        reference: "tests/lvf/lvf_three_streams.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        streams: &[],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_bad_chunk",
        input: "tests/lvf/lvf_bad_chunk.lvf.hex",
        reference: "tests/lvf/lvf_bad_chunk.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        streams: &[],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_unknown_tag",
        input: "tests/lvf/lvf_unknown_tag.lvf.hex",
        reference: "tests/lvf/lvf_unknown_tag.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: &[(AV_CODEC_ID_NONE, 0x5a5a_5a5a)],
        keys: &[false],
    },
    LvfFixture {
        name: "lvf_eof_marker",
        input: "tests/lvf/lvf_eof_marker.lvf.hex",
        reference: "tests/lvf/lvf_eof_marker.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: &[(AV_CODEC_ID_PCM_S16LE, 1)],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_truncated",
        input: "tests/lvf/lvf_truncated.lvf.hex",
        reference: "tests/lvf/lvf_truncated.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: &[(AV_CODEC_ID_PCM_S16LE, 1)],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_short",
        input: "tests/lvf/lvf_short.lvf.hex",
        reference: "tests/lvf/lvf_short.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: &[(AV_CODEC_ID_PCM_S16LE, 1)],
        keys: &[],
    },
    LvfFixture {
        name: "lvf_no_terminator",
        input: "tests/lvf/lvf_no_terminator.lvf.hex",
        reference: "tests/lvf/lvf_no_terminator.lvf.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        streams: &[(AV_CODEC_ID_PCM_S16LE, 1)],
        keys: &[],
    },
];

fn stream_type_name(codec_type: i32) -> &'static str {
    match codec_type {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        other => panic!("unexpected codec type {other}"),
    }
}

#[test]
fn oracle_lvf_demux() {
    for f in LVF_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = LvfDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "lvf", "LVF");
        compare_probe(f.name, &r, f.forced, f.probe);
        assert_eq!(
            ctx.streams.len(),
            f.streams.len(),
            "{}: stream count",
            f.name
        );
        assert_eq!(
            ctx.streams.len(),
            r.streams.len(),
            "{}: ref stream count",
            f.name
        );
        for (idx, st) in ctx.streams.iter().enumerate() {
            let (codec_id, codec_tag) = f.streams[idx];
            assert_eq!(
                st.codecpar.codec_id, codec_id,
                "{}: stream {idx} codec",
                f.name
            );
            assert_eq!(
                st.codecpar.codec_tag, codec_tag,
                "{}: stream {idx} tag",
                f.name
            );
            assert_eq!(
                r.stream_field(idx, "codec_type"),
                Some(stream_type_name(st.codecpar.codec_type)),
                "{}: stream {idx} type",
                f.name
            );
            assert_eq!(
                st.time_base,
                r.stream_rational(idx, "time_base"),
                "{}: stream {idx} time base",
                f.name
            );
            assert_eq!(
                st.time_base,
                AVRational::new(1, 1000),
                "{}: stream {idx} tb is 1/1000",
                f.name
            );
            match st.codecpar.codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(
                        Some(i64::from(st.codecpar.width)),
                        r.stream_i64(idx, "width"),
                        "{}: stream {idx} width",
                        f.name
                    );
                    assert_eq!(
                        Some(i64::from(st.codecpar.height)),
                        r.stream_i64(idx, "height"),
                        "{}: stream {idx} height",
                        f.name
                    );
                }
                AVMEDIA_TYPE_AUDIO => {
                    assert_eq!(
                        Some(i64::from(st.codecpar.sample_rate)),
                        r.stream_i64(idx, "sample_rate"),
                        "{}: stream {idx} rate",
                        f.name
                    );
                    assert_eq!(
                        Some(i64::from(st.codecpar.ch_layout.nb_channels)),
                        r.stream_i64(idx, "channels"),
                        "{}: stream {idx} channels",
                        f.name
                    );
                    // 01fm assigns nb_channels directly; the mask stays 0.
                    assert_eq!(
                        st.codecpar.ch_layout.mask, 0,
                        "{}: stream {idx} mask",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "channel_layout"),
                        Some("unknown"),
                        "{}: stream {idx} ref layout",
                        f.name
                    );
                    // For these PCM codecs av_get_bits_per_sample() equals
                    // the bits-per-coded-sample byte read from the file.
                    assert_eq!(
                        Some(i64::from(st.codecpar.bits_per_coded_sample)),
                        r.stream_i64(idx, "bits_per_sample"),
                        "{}: stream {idx} bits",
                        f.name
                    );
                }
                other => panic!("{}: stream {idx} unexpected type {other}", f.name),
            }
            assert_eq!(
                st.start_time, AV_NOPTS_VALUE,
                "{}: stream {idx} start untouched",
                f.name
            );
            assert_eq!(
                st.duration, AV_NOPTS_VALUE,
                "{}: stream {idx} duration untouched",
                f.name
            );
        }

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(
            packets.len(),
            f.keys.len(),
            "{}: expected packet count",
            f.name
        );
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, ((p, rp), &key)) in packets.iter().zip(&r.packets).zip(f.keys).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            // lvfdec sets pkt->pts from the chunk timestamp.
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration left to demux.c",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                key,
                "{}: pkt {idx} key",
                f.name
            );
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(
                p.time_base,
                AVRational::new(0, 1),
                "{}: pkt {idx} time base untouched",
                f.name
            );
            compare_payload(f.name, idx, p, rp);
        }
    }
}
