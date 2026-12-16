//! Oracle tests for the `dca_core` and `prores_metadata` bitstream filters
//! in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/<case>/` were produced at development time
//! with the system FFmpeg 9.1 and are fully embedded here: the tests never
//! invoke ffmpeg/ffprobe.
//!
//! Fixture layout (payload bytes hex-encoded, same convention as
//! `oracle_vp9_bsf.rs`):
//! * `in.hex`   – concatenated input packet payloads (as seen by the filter)
//! * `in.meta`  – first line: `codec_id=.. codec_type=.. time_base=num/den
//!   extradata=<hex>`; then one `pkt size=.. pts=.. dts=.. duration=..
//!   flags=.. pos=..` line per input packet
//! * `out.hex`  – concatenated expected output packet payloads
//! * `out.meta` – one `pkt ...` line per expected output packet
//!
//! Input metadata comes from `ffprobe -show_packets`; output metadata from the
//! `framecrc` muxer (dts, pts, duration, size) of the same `-c copy` run that
//! produced `out.hex` through `-f data`. Both filters are 1:1 and keep every
//! packet property (only the payload bytes change), so the output flags are
//! the input flags.
//!
//! Fixture matrix:
//! * `dca_core_basic`  – DTS core from the FFmpeg `dca` encoder (passthrough,
//!   core size equals packet size)
//! * `dca_core_exthd`  – fabricated DTS-HD style packets: valid DTS core frame
//!   followed by an extension substream (EXSS sync `0x64582025`), which the
//!   raw DTS demuxer's parser combines into one 1924-byte packet; the filter
//!   must truncate them back to the 1884-byte core
//! * `prores_metadata_*` – ProRes frames encoded by the FFmpeg `prores`
//!   encoder, filtered with all / no / bt2020 / primaries-only options

use rustmpeg_bsf::{DcaCoreBsf, ProresMetadataBsf};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DTS, AV_CODEC_ID_H264, AV_CODEC_ID_PRORES, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AV_PROFILE_UNKNOWN, AVCodecParameters};
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket, AVRational,
    error::{AVERROR_INVALIDDATA, averror},
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const AV_NOPTS_VALUE: i64 = i64::MIN;

fn read(name: &str, file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {name}/{file}: {e}"))
}

fn read_str(name: &str, file: &str) -> String {
    String::from_utf8(read(name, file)).expect("utf8 fixture")
}

fn read_hex(name: &str, file: &str) -> Vec<u8> {
    let text: String = read_str(name, file)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert!(text.len() % 2 == 0, "{name}/{file}: odd hex length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn hex_to_bytes(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0);
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
struct PktMeta {
    size: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: i32,
    pos: i64,
    side: Vec<(i32, Vec<u8>)>,
}

fn parse_pkt_line(line: &str) -> PktMeta {
    let mut m = PktMeta {
        size: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        flags: 0,
        pos: -1,
        side: Vec::new(),
    };
    for tok in line.trim().strip_prefix("pkt ").unwrap_or(line).split(' ') {
        if tok.is_empty() {
            continue;
        }
        let (k, v) = tok.split_once('=').expect("key=value");
        match k {
            "size" => m.size = v.parse().unwrap(),
            "pts" => m.pts = v.parse().unwrap(),
            "dts" => m.dts = v.parse().unwrap(),
            "duration" => m.duration = v.parse().unwrap(),
            "flags" => m.flags = v.parse().unwrap(),
            "pos" => m.pos = v.parse().unwrap(),
            "side" => {
                let (t, hex) = v.split_once(':').expect("side=type:hex");
                m.side.push((t.parse().unwrap(), hex_to_bytes(hex)));
            }
            other => panic!("unknown meta key {other}"),
        }
    }
    m
}

struct Fixture {
    codec_id: i32,
    codec_type: i32,
    time_base: AVRational,
    extradata: Vec<u8>,
    in_meta: Vec<PktMeta>,
    in_data: Vec<u8>,
    out_meta: Vec<PktMeta>,
    out_data: Vec<u8>,
}

fn load(name: &str) -> Fixture {
    let in_meta_text = read_str(name, "in.meta");
    let mut lines = in_meta_text.lines();
    let head = lines.next().unwrap();
    let mut codec_id = 0;
    let mut codec_type = 0;
    let mut time_base = AVRational::new(0, 1);
    let mut extradata = Vec::new();
    for tok in head.split(' ') {
        let (k, v) = tok.split_once('=').unwrap();
        match k {
            "codec_id" => codec_id = v.parse().unwrap(),
            "codec_type" => codec_type = v.parse().unwrap(),
            "time_base" => {
                let (n, d) = v.split_once('/').unwrap();
                time_base = AVRational::new(n.parse().unwrap(), d.parse().unwrap());
            }
            "extradata" => extradata = hex_to_bytes(v),
            other => panic!("unknown header key {other}"),
        }
    }
    let out_meta = read_str(name, "out.meta")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_pkt_line)
        .collect();
    Fixture {
        codec_id,
        codec_type,
        time_base,
        extradata,
        in_meta: lines
            .filter(|l| !l.trim().is_empty())
            .map(parse_pkt_line)
            .collect(),
        in_data: read_hex(name, "in.hex"),
        out_meta,
        out_data: read_hex(name, "out.hex"),
    }
}

fn split_packets(meta: &[PktMeta], data: &[u8], time_base: AVRational) -> Vec<AVPacket> {
    let mut out = Vec::new();
    let mut off = 0;
    for m in meta {
        let payload = &data[off..off + m.size];
        off += m.size;
        let mut p = AVPacket::new(payload);
        p.pts = m.pts;
        p.dts = m.dts;
        p.duration = m.duration;
        p.flags = m.flags;
        p.pos = m.pos;
        p.time_base = time_base;
        p.side_data = m.side.clone();
        out.push(p);
    }
    assert_eq!(off, data.len());
    out
}

fn codec_par(f: &Fixture) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(f.codec_type, f.codec_id);
    par.extradata = f.extradata.clone();
    par
}

/// Initialises `bsf` and feeds every fixture packet (both filters are 1:1).
fn run<F: BitstreamFilter>(bsf: &mut F, f: &Fixture) -> Vec<AVPacket> {
    bsf.init(&codec_par(f)).expect("init");
    let mut out = Vec::new();
    for pkt in split_packets(&f.in_meta, &f.in_data, f.time_base) {
        let o = bsf
            .filter(&pkt)
            .expect("filter")
            .expect("1:1 filter always outputs a packet");
        out.push(o);
    }
    out
}

/// Byte-exact comparison of payloads, timing, flags and side data.
fn assert_output(f: &Fixture, out: &[AVPacket]) {
    assert_eq!(out.len(), f.out_meta.len(), "packet count");
    let mut off = 0;
    for (i, (pkt, m)) in out.iter().zip(f.out_meta.iter()).enumerate() {
        let expected = &f.out_data[off..off + m.size];
        off += m.size;
        assert_eq!(pkt.data(), expected, "packet {i} payload");
        assert_eq!(pkt.size(), m.size, "packet {i} size");
        assert_eq!(pkt.pts, m.pts, "packet {i} pts");
        assert_eq!(pkt.dts, m.dts, "packet {i} dts");
        assert_eq!(pkt.duration, m.duration, "packet {i} duration");
        assert_eq!(pkt.flags, m.flags, "packet {i} flags");
        assert_eq!(pkt.side_data, m.side, "packet {i} side data");
        assert_eq!(pkt.time_base, f.time_base, "packet {i} time base");
        assert_eq!(pkt.pos, f.in_meta[i].pos, "packet {i} pos");
    }
    assert_eq!(off, f.out_data.len(), "expected data fully consumed");
}

// ----------------------------------------------------------------- dca_core

#[test]
fn dca_core_oracle() {
    for name in ["dca_core_basic", "dca_core_exthd"] {
        let f = load(name);
        assert_eq!(f.codec_id, AV_CODEC_ID_DTS);
        let mut bsf = DcaCoreBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "dca_core");
        assert_eq!(bsf.profile_out(), AV_PROFILE_UNKNOWN);
    }
}

#[test]
fn dca_core_exthd_fixture_really_truncates() {
    // Guard against a degenerate fixture: the extension-substream case must
    // shrink packets (1924 -> 1884), and each output is the core prefix.
    let f = load("dca_core_exthd");
    assert!(
        f.in_meta
            .iter()
            .zip(f.out_meta.iter())
            .any(|(i, o)| i.size > o.size)
    );
    let in_pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    let mut bsf = DcaCoreBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    for pkt in &in_pkts {
        let out = bsf.filter(pkt).unwrap().unwrap();
        assert_eq!(out.data(), &pkt.data()[..out.size()]);
        assert_eq!(out.size(), 1884);
    }
}

#[test]
fn dca_core_edge_cases() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS);
    let mut bsf = DcaCoreBsf::new();
    bsf.init(&par).unwrap();

    // Empty packet: syncword reads as 0, nothing is truncated.
    let out = bsf.filter(&AVPacket::new(&[])).unwrap().unwrap();
    assert_eq!(out.size(), 0);

    // Non-core sync word (EXSS only) is passed through.
    let exss = [0x64u8, 0x58, 0x20, 0x25, 0, 0, 0, 0];
    let out = bsf.filter(&AVPacket::new(&exss)).unwrap().unwrap();
    assert_eq!(out.data(), &exss);

    // Core sync word with no size field: bytestream2_get_be24 clamps to 0,
    // so core_size becomes 1 and the 4-byte packet is truncated to 1 byte.
    let hdr_only = [0x7Fu8, 0xFE, 0x80, 0x01];
    let out = bsf.filter(&AVPacket::new(&hdr_only)).unwrap().unwrap();
    assert_eq!(out.data(), &[0x7F]);

    // Core sync word whose size field exceeds the packet: unchanged.
    let mut big = vec![0x7Fu8, 0xFE, 0x80, 0x01, 0x00, 0xFF, 0xFF, 0xF0];
    big.extend_from_slice(&[0xAA; 16]);
    let out = bsf.filter(&AVPacket::new(&big)).unwrap().unwrap();
    assert_eq!(out.data(), &big[..]);

    // A valid small core size truncates exactly.
    let mut small = vec![0x7Fu8, 0xFE, 0x80, 0x01, 0x00, 0x00, 0x00, 0x20];
    small.extend_from_slice(&[0xBB; 100]);
    let out = bsf.filter(&AVPacket::new(&small)).unwrap().unwrap();
    assert_eq!(out.size(), 3); // ((0x20 >> 4) & 0x3fff) + 1

    // Wrong codec at init (the framework's codec_ids check).
    let mut bsf = DcaCoreBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    assert_eq!(bsf.init(&par).unwrap_err(), averror(22));
}

// ---------------------------------------------------------- prores_metadata

#[test]
fn prores_metadata_oracle() {
    let cases: [(&str, ProresMetadataBsf); 4] = [
        (
            "prores_metadata_all",
            ProresMetadataBsf::new()
                .color_primaries(1)
                .color_trc(1)
                .colorspace(1),
        ),
        ("prores_metadata_none", ProresMetadataBsf::new()),
        (
            "prores_metadata_bt2020",
            ProresMetadataBsf::new()
                .color_primaries(9)
                .color_trc(16)
                .colorspace(9),
        ),
        (
            "prores_metadata_primaries_only",
            ProresMetadataBsf::new().color_primaries(12),
        ),
    ];
    for (name, mut bsf) in cases {
        let f = load(name);
        assert_eq!(f.codec_id, AV_CODEC_ID_PRORES);
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "prores_metadata");
    }
}

#[test]
fn prores_metadata_none_is_identity() {
    let f = load("prores_metadata_none");
    let in_pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    let mut bsf = ProresMetadataBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    for pkt in &in_pkts {
        let out = bsf.filter(pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data());
    }
}

#[test]
fn prores_metadata_patches_exactly_three_bytes_per_frame() {
    let f = load("prores_metadata_all");
    let in_pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    let mut bsf = ProresMetadataBsf::new()
        .color_primaries(9)
        .color_trc(16)
        .colorspace(9);
    bsf.init(&codec_par(&f)).unwrap();
    for pkt in &in_pkts {
        let out = bsf.filter(pkt).unwrap().unwrap();
        assert_eq!(out.size(), pkt.size());
        let (a, b) = (pkt.data(), out.data());
        let diff: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
        assert_eq!(diff, vec![8 + 14, 8 + 15, 8 + 16]);
        assert_eq!(&b[22..25], &[9, 16, 9]);
    }
}

#[test]
fn prores_metadata_errors() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PRORES);

    let mut bsf = ProresMetadataBsf::new();
    bsf.init(&par).unwrap();

    // shorter than 28 bytes
    assert_eq!(
        bsf.filter(&AVPacket::new(&[0u8; 27])).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // no "icpf" at offset 4
    let mut bad = vec![0u8; 32];
    bad[8] = 0;
    bad[9] = 28;
    assert_eq!(
        bsf.filter(&AVPacket::new(&bad)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // icpf but header size < 28
    let mut bad = vec![0u8; 32];
    bad[4..8].copy_from_slice(b"icpf");
    bad[8] = 0;
    bad[9] = 27;
    assert_eq!(
        bsf.filter(&AVPacket::new(&bad)).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // init validates color_primaries (2 = unspecified is not accepted)
    let mut bsf = ProresMetadataBsf::new().color_primaries(2);
    assert_eq!(bsf.init(&par).unwrap_err(), averror(22));
    // ... and colorspace
    let mut bsf = ProresMetadataBsf::new().colorspace(2);
    assert_eq!(bsf.init(&par).unwrap_err(), averror(22));
    // color_trc is an AVOption range in C: -1..AVCOL_TRC_NB-1
    let mut bsf = ProresMetadataBsf::new().color_trc(19);
    assert_eq!(bsf.init(&par).unwrap_err(), averror(22));
    let mut bsf = ProresMetadataBsf::new().color_trc(18);
    assert!(bsf.init(&par).is_ok());

    // wrong codec at init
    let mut bsf = ProresMetadataBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS);
    assert_eq!(bsf.init(&par).unwrap_err(), averror(22));
}
