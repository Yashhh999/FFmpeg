//! Oracle tests for the VP9 bitstream filters in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/<case>/` were produced at development time
//! with the system FFmpeg 9.1 and are fully embedded here: the tests never
//! invoke ffmpeg/ffprobe.
//!
//! Fixture layout (all payload bytes hex-encoded):
//! * `in.hex`   – concatenated input packet payloads (as seen by the filter)
//! * `in.meta`  – first line: `codec_id=.. codec_type=.. time_base=num/den
//!   extradata=<hex>`; then one `pkt size=.. pts=.. dts=.. duration=..
//!   flags=.. pos=..` line per input packet
//! * `out.hex`  – concatenated expected output packet payloads
//! * `out.meta` – one `pkt ...` line per expected output packet
//!
//! The reference packet properties come from FFmpeg's `-debug_ts` muxer log
//! (the packet exactly as handed to the muxer by the bitstream filter,
//! before the muxer guesses missing durations) and the payload bytes from a
//! `-f data` run of the same filter; both runs used `-c copy`.
//!
//! The driver mirrors the `av_bsf_send_packet` / `av_bsf_receive_packet`
//! loop: after every packet the filter is drained until it reports EAGAIN,
//! and at end of stream the EOF drain is executed (`drain_eof`, the
//! `vp9_raw_reorder` flush path).

use rustmpeg_bsf::{Vp9MetadataBsf, Vp9RawReorderBsf, Vp9SuperframeBsf, Vp9SuperframeSplitBsf};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VP9, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{AVPacket, AVRational};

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
    side: Vec<(i32, Vec<u8>)>,
}

fn parse_pkt_line(line: &str) -> PktMeta {
    let mut m = PktMeta {
        size: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        flags: 0,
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
            "pos" => {}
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
        p.pos = -1;
        p.time_base = time_base;
        p.side_data = m.side.clone();
        out.push(p);
    }
    assert_eq!(off, data.len());
    out
}

/// Extra receive-loop hooks of the multi-output filters.
trait Vp9Bsf: BitstreamFilter {
    /// `av_bsf_receive_packet` with no new input (EAGAIN ends the loop).
    fn drain(&mut self) -> Result<Option<AVPacket>, i32>;
    /// End-of-stream drain (`AVERROR_EOF` ends the loop).
    fn drain_eof(&mut self) -> Result<Option<AVPacket>, i32> {
        Ok(None)
    }
}

impl Vp9Bsf for Vp9MetadataBsf {
    fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        Ok(None)
    }
}

impl Vp9Bsf for Vp9SuperframeBsf {
    fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        Vp9SuperframeBsf::drain(self)
    }
}

impl Vp9Bsf for Vp9SuperframeSplitBsf {
    fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        Vp9SuperframeSplitBsf::drain(self)
    }
}

impl Vp9Bsf for Vp9RawReorderBsf {
    fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        // No new input: continues only if a frame is mid-processing; the
        // filter reports EAGAIN otherwise.
        self.receive()
    }

    fn drain_eof(&mut self) -> Result<Option<AVPacket>, i32> {
        Vp9RawReorderBsf::drain(self)
    }
}

fn run<F: Vp9Bsf>(bsf: &mut F, f: &Fixture) -> Vec<AVPacket> {
    let mut par = AVCodecParameters::new(f.codec_type, f.codec_id);
    par.extradata = f.extradata.clone();
    bsf.init(&par).expect("init");

    let mut out = Vec::new();
    for pkt in split_packets(&f.in_meta, &f.in_data, f.time_base) {
        match bsf.filter(&pkt) {
            Ok(Some(p)) => out.push(p),
            Ok(None) => {}
            Err(e) if e == AVERROR_EAGAIN => {}
            Err(e) => panic!("filter error {e}"),
        }
        loop {
            match bsf.drain() {
                Ok(Some(p)) => out.push(p),
                Ok(None) => break,
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("drain error {e}"),
            }
        }
    }
    loop {
        match bsf.drain_eof() {
            Ok(Some(p)) => out.push(p),
            Ok(None) => break,
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("eof drain error {e}"),
        }
    }
    bsf.flush();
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
    }
    assert_eq!(off, f.out_data.len(), "expected data fully consumed");
}

// ------------------------------------------------------------- vp9_metadata

#[test]
fn vp9_metadata_oracle() {
    let cases: [(&str, Vp9MetadataBsf); 9] = [
        (
            "vp9_metadata_bt709",
            Vp9MetadataBsf::new().color_space(2).color_range(0),
        ),
        (
            "vp9_metadata_ivf",
            Vp9MetadataBsf::new().color_space(1).color_range(0),
        ),
        (
            "vp9_metadata_unknown",
            Vp9MetadataBsf::new().color_space(0).color_range(1),
        ),
        (
            "vp9_metadata_rgb_profile0",
            Vp9MetadataBsf::new().color_space(7),
        ),
        (
            "vp9_metadata_profile1_bt2020",
            Vp9MetadataBsf::new().color_space(5).color_range(1),
        ),
        (
            "vp9_metadata_profile1_rgb",
            Vp9MetadataBsf::new().color_space(7),
        ),
        (
            "vp9_metadata_superframe",
            Vp9MetadataBsf::new().color_space(2).color_range(0),
        ),
        (
            "vp9_metadata_show_existing",
            Vp9MetadataBsf::new().color_space(2).color_range(0),
        ),
        (
            "vp9_metadata_tiles",
            Vp9MetadataBsf::new().color_space(2).color_range(0),
        ),
    ];
    for (name, mut bsf) in cases {
        let f = load(name);
        assert_eq!(f.codec_id, AV_CODEC_ID_VP9);
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "vp9_metadata");
    }
}

#[test]
fn vp9_metadata_without_options_is_identity() {
    for name in [
        "vp9_metadata_bt709",
        "vp9_metadata_ivf",
        "vp9_metadata_profile1_bt2020",
        "vp9_metadata_superframe",
        "vp9_metadata_show_existing",
        "vp9_metadata_tiles",
    ] {
        let f = load(name);
        let mut bsf = Vp9MetadataBsf::new();
        let out = run(&mut bsf, &f);
        assert_eq!(out.len(), f.in_meta.len(), "{name}: packet count");
        for (o, m) in out.iter().zip(f.in_meta.iter()) {
            assert_eq!(o.pts, m.pts, "{name}: pts");
            assert_eq!(o.dts, m.dts, "{name}: dts");
            assert_eq!(o.duration, m.duration, "{name}: duration");
            assert_eq!(o.flags, m.flags, "{name}: flags");
        }
        // Payload identity (parse + rewrite is a no-op without options).
        let in_pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
        for (o, i) in out.iter().zip(in_pkts.iter()) {
            assert_eq!(o.data(), i.data(), "{name}: payload");
        }
    }
}

#[test]
fn vp9_metadata_rejects_other_codecs() {
    let mut bsf = Vp9MetadataBsf::new();
    let par = AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264,
    );
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}

// ------------------------------------------------------------ vp9_superframe

#[test]
fn vp9_superframe_oracle() {
    for name in [
        "vp9_superframe_merge",
        "vp9_superframe_passthrough",
        "vp9_superframe_passthrough_sf",
    ] {
        let f = load(name);
        let mut bsf = Vp9SuperframeBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "vp9_superframe");
    }
}

#[test]
fn vp9_superframe_merge_is_split_inverse() {
    // The merge fixture's payloads are the split fixture's outputs: feeding
    // the merged packets to the splitter must recover the naked frames.
    let naked = load("vp9_superframe_merge");
    let mut merge = Vp9SuperframeBsf::new();
    let merged_out = run(&mut merge, &naked);

    let mut split = Vp9SuperframeSplitBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    split.init(&par).unwrap();
    let mut recovered = Vec::new();
    for pkt in &merged_out {
        if let Some(p) = split.filter(pkt).unwrap() {
            recovered.push(p);
        }
        while let Some(p) = split.drain().unwrap() {
            recovered.push(p);
        }
    }

    let in_pkts = split_packets(&naked.in_meta, &naked.in_data, naked.time_base);
    assert_eq!(recovered.len(), in_pkts.len());
    for (r, i) in recovered.iter().zip(in_pkts.iter()) {
        assert_eq!(r.data(), i.data());
    }
}

// ------------------------------------------------------ vp9_superframe_split

#[test]
fn vp9_superframe_split_oracle() {
    for name in ["vp9_superframe_split_2pass", "vp9_superframe_split_webm"] {
        let f = load(name);
        let mut bsf = Vp9SuperframeSplitBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "vp9_superframe_split");
    }
}

// ---------------------------------------------------------- vp9_raw_reorder

#[test]
fn vp9_raw_reorder_oracle() {
    for name in [
        "vp9_raw_reorder_naked",
        "vp9_raw_reorder_reorder",
        "vp9_raw_reorder_webm",
    ] {
        let f = load(name);
        let mut bsf = Vp9RawReorderBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "vp9_raw_reorder");
    }
}

#[test]
fn vp9_raw_reorder_show_existing_input() {
    // show_existing_frame packet: frame_marker=2, profile 0,
    // show_existing=1, frame_to_show_map_idx=2 -> 0x8a 0x00.
    let mut bsf = Vp9RawReorderBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    bsf.init(&par).unwrap();

    let mut pkt = AVPacket::new(&[0x8a, 0x00]);
    pkt.pts = 5;
    pkt.dts = 5;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.data(), &[0x8a, 0x00]);
    assert_eq!(out.pts, 5);
    assert_eq!(out.dts, 5);
    assert!(bsf.drain().unwrap().is_none());

    // Invalid frame marker -> AVERROR_INVALIDDATA.
    let bad = AVPacket::new(&[0x00, 0x00]);
    assert_eq!(
        bsf.filter(&bad).unwrap_err(),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
}

#[test]
fn vp9_raw_reorder_rejects_superframes() {
    let f = load("vp9_superframe_passthrough_sf");
    let mut bsf = Vp9RawReorderBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    bsf.init(&par).unwrap();
    let pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    // The stream contains superframe packets: AVERROR(ENOSYS).
    let mut err = None;
    for pkt in &pkts {
        match bsf.filter(pkt) {
            Err(e) if e != AVERROR_EAGAIN => {
                err = Some(e);
                break;
            }
            _ => {}
        }
    }
    assert_eq!(err, Some(-38));
}

// ------------------------------------------------------------ error paths

fn vp9_par() -> AVCodecParameters {
    AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9)
}

/// Naked invisible frame (frame marker, profile 0, show_frame = 0).
fn invisible_frame() -> Vec<u8> {
    vec![0x84, 0x00, 0x40, 0x92, 0x9c, 0x08, 0x50, 0x00]
}

/// One-frame superframe: payload || 0xc0 || size || 0xc0.
fn one_frame_superframe(payload: &[u8]) -> Vec<u8> {
    let mut v = payload.to_vec();
    v.push(0xc0);
    v.push(payload.len() as u8);
    v.push(0xc0);
    v
}

#[test]
fn vp9_superframe_error_paths() {
    // Empty packet with an empty cache is passed through.
    let mut bsf = Vp9SuperframeBsf::new();
    bsf.init(&vp9_par()).unwrap();
    let out = bsf.filter(&AVPacket::new(&[])).unwrap().unwrap();
    assert_eq!(out.size(), 0);

    // Empty packet with a cached invisible frame is invalid.
    let mut bsf = Vp9SuperframeBsf::new();
    bsf.init(&vp9_par()).unwrap();
    assert_eq!(
        bsf.filter(&AVPacket::new(&invisible_frame())).unwrap_err(),
        AVERROR_EAGAIN
    );
    assert_eq!(
        bsf.filter(&AVPacket::new(&[])).unwrap_err(),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );

    // Mixing superframe syntax with cached naked frames is ENOSYS.
    let mut bsf = Vp9SuperframeBsf::new();
    bsf.init(&vp9_par()).unwrap();
    assert_eq!(
        bsf.filter(&AVPacket::new(&invisible_frame())).unwrap_err(),
        AVERROR_EAGAIN
    );
    let sf = one_frame_superframe(&[0x82, 0x00, 0x10]);
    assert_eq!(bsf.filter(&AVPacket::new(&sf)).unwrap_err(), -38);

    // At most MAX_CACHE - 1 invisible frames can be cached.
    let mut bsf = Vp9SuperframeBsf::new();
    bsf.init(&vp9_par()).unwrap();
    for _ in 0..7 {
        assert_eq!(
            bsf.filter(&AVPacket::new(&invisible_frame())).unwrap_err(),
            AVERROR_EAGAIN
        );
    }
    assert_eq!(
        bsf.filter(&AVPacket::new(&invisible_frame())).unwrap_err(),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );

    // flush drops the cache.
    bsf.flush();
    assert_eq!(bsf.filter(&AVPacket::new(&[])).unwrap().unwrap().size(), 0);
}

#[test]
fn vp9_superframe_split_edge_cases() {
    // Invalid component size -> AVERROR(EINVAL).
    let mut bsf = Vp9SuperframeSplitBsf::new();
    bsf.init(&vp9_par()).unwrap();
    let bad = [0xc1, 0x05, 0x00, 0xc1];
    assert_eq!(bsf.filter(&AVPacket::new(&bad)).unwrap_err(), -22);

    // A one-frame superframe is split into the single component.
    let mut bsf = Vp9SuperframeSplitBsf::new();
    bsf.init(&vp9_par()).unwrap();
    let payload = [0x82u8, 0x00, 0x10];
    let sf = one_frame_superframe(&payload);
    let mut pkt = AVPacket::new(&sf);
    pkt.pts = 7;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.data(), &payload);
    assert_eq!(out.pts, 7);
    assert!(bsf.drain().unwrap().is_none());

    // Invisible component frames get pts = AV_NOPTS_VALUE.
    let mut bsf = Vp9SuperframeSplitBsf::new();
    bsf.init(&vp9_par()).unwrap();
    let sf = one_frame_superframe(&invisible_frame());
    let mut pkt = AVPacket::new(&sf);
    pkt.pts = 9;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.pts, AV_NOPTS_VALUE);
}

#[test]
fn vp9_metadata_extradata_and_side_data_roundtrip() {
    // Use a real superframe (nested) as extradata: with no options the
    // rewritten bytes must be identical.
    let f = load("vp9_metadata_superframe");
    let pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    // Packet 21 of this stream is a nested superframe.
    let sf = pkts[21].data().to_vec();

    let mut par = vp9_par();
    par.extradata = sf.clone();
    let mut bsf = Vp9MetadataBsf::new();
    bsf.init(&par).unwrap();
    assert_eq!(bsf.extradata_out(), &sf[..]);

    // NEW_EXTRADATA side data is rewritten and appended (C appends a new
    // side data entry with av_packet_new_side_data).
    let mut pkt = pkts[0].clone();
    pkt.side_data.push((1, sf.clone()));
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.side_data.len(), 2);
    assert_eq!(out.side_data[0], (1, sf.clone()));
    assert_eq!(out.side_data[1], (1, sf));
}
