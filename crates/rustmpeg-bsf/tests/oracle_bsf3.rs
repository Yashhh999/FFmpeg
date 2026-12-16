//! Oracle tests for `setts`, `showinfo`, `side_data`, `remove_extra`,
//! `text2movsub`/`mov2textsub` and `imxdump` in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/<case>/` were produced at development time
//! with the system FFmpeg 9.1 and are fully embedded here: the tests never
//! invoke ffmpeg/ffprobe.
//!
//! Fixture layout (payload bytes hex-encoded, same convention as
//! `oracle_bsf2.rs`):
//! * `in.hex`   – concatenated input packet payloads (as seen by the filter)
//! * `in.meta`  – first line: `codec_id=.. codec_type=.. time_base=num/den
//!   extradata=<hex>`; then one `pkt size=.. pts=.. dts=.. duration=..
//!   flags=.. pos=.. [side=type:hex]` line per input packet
//! * `out.hex`  – concatenated expected output packet payloads
//! * `out.meta` – one `pkt ...` line per expected output packet (timestamps
//!   and sizes from the framecrc muxer, properties from the input packet,
//!   side data after the filter)
//! * `log.txt`  – (showinfo only) the expected log lines
//!
//! Timestamps of `out.meta` are in the filter's output time base
//! (`setts_tb` uses `time_base=1/500`); `AVPacket.time_base` itself is not
//! modified by the filters, so it is compared against the fixture's input
//! time base.
//!
//! Fixture matrix:
//! * `setts_basic`    – h264/mp4, `setts=pts=PTS+10/TB:dts=DTS-5`
//! * `setts_tb`       – h264/mp4, `setts=time_base=1/500:ts=TS+1`
//! * `showinfo`       – h264/mp4, passthrough + log lines
//! * `side_data_remove` – mpegts (packets carry AV_PKT_DATA_MPEGTS_STREAM_ID),
//!   `side_data=remove=mpegts_stream_id`
//! * `side_data_select` – same input, `side_data=select=mpegts_stream_id`
//! * `remove_extra_h264` / `remove_extra_h264_all` – raw h264, default
//!   (keyframe) and `freq=all`
//! * `remove_extra_mpeg4` – raw mpeg4 elementary stream
//! * `remove_extra_mpeg2` – raw mpeg2 elementary stream
//! * `imx_dump_header` – mpeg2 elementary stream, `imxdump`
//! * `mov2textsub`    – mov_text subtitle packets -> text
//! * `text2movsub`    – subrip text packets -> mov_text
//!
//! The mov rotation (displaymatrix) case is a documented limit: the mov
//! demuxer exports rotation as *coded* side data on the stream parameters,
//! and `AVCodecParameters` in this workspace has no `coded_side_data` field,
//! so `side_data_init`'s stream-level removal cannot be modeled here; the
//! packet-level removal/selection is covered by the mpegts fixtures.

use rustmpeg_bsf::{
    ImxDumpHeaderBsf, Mov2TextSubBsf, RemoveExtradataBsf, SetTsBsf, ShowInfoBsf, SideDataBsf,
    Text2MovSubBsf,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::{
    AVPacket, AVRational,
    error::{AV_NOPTS_VALUE, AVERROR_INVALIDDATA},
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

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
    hex_to_bytes(&text)
}

fn hex_to_bytes(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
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

/// Initialises `bsf` and feeds every fixture packet (1:1 filters).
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

/// Byte-exact comparison of payloads, timing, flags, position and side data.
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
        assert_eq!(pkt.pos, m.pos, "packet {i} pos");
        assert_eq!(pkt.side_data, m.side, "packet {i} side data");
        assert_eq!(pkt.time_base, f.time_base, "packet {i} time base");
    }
    assert_eq!(off, f.out_data.len(), "expected data fully consumed");
}

// -------------------------------------------------------------------- setts

#[test]
fn setts_oracle() {
    let cases: [(&str, SetTsBsf); 2] = [
        (
            "setts_basic",
            SetTsBsf::new().pts("PTS+10/TB").dts("DTS-5"),
        ),
        (
            "setts_tb",
            SetTsBsf::new()
                .time_base(AVRational::new(1, 500))
                .ts("TS+1"),
        ),
    ];
    for (name, mut bsf) in cases {
        let f = load(name);
        bsf = bsf.input_time_base(f.time_base);
        bsf.init(&codec_par(&f)).expect("init");
        assert_eq!(
            bsf.output_time_base(),
            if name == "setts_tb" {
                AVRational::new(1, 500)
            } else {
                f.time_base
            }
        );
        let mut out = Vec::new();
        for pkt in split_packets(&f.in_meta, &f.in_data, f.time_base) {
            match bsf.filter(&pkt) {
                Ok(Some(o)) => out.push(o),
                Ok(None) => panic!("unexpected empty output"),
                Err(e) if e == AVERROR_EAGAIN => {}
                Err(e) => panic!("filter error {e}"),
            }
        }
        while let Some(o) = bsf.drain().expect("drain") {
            out.push(o);
        }
        assert!(bsf.drain().expect("drained").is_none());
        assert_output(&f, &out);
    }
}

#[test]
fn setts_init_errors() {
    let par = AVCodecParameters::new(0, 27);
    // invalid output time base: 0/0
    let mut bsf = SetTsBsf::new().time_base(AVRational::new(0, 0));
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);
    // invalid expression
    let mut bsf = SetTsBsf::new().ts("PTS+");
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}

// ----------------------------------------------------------------- showinfo

#[test]
fn showinfo_oracle() {
    let f = load("showinfo");
    let expected: Vec<String> = read_str("showinfo", "log.txt")
        .lines()
        .map(ToString::to_string)
        .collect();
    let mut bsf = ShowInfoBsf::new();
    bsf.init(&codec_par(&f)).expect("init");
    let in_pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    assert_eq!(in_pkts.len(), expected.len());
    for (i, (pkt, line)) in in_pkts.iter().zip(expected.iter()).enumerate() {
        let out = bsf.filter(pkt).expect("filter").expect("passthrough");
        // Payload and every timing/property field are unchanged.
        assert_eq!(out.data(), pkt.data(), "packet {i} payload");
        assert_eq!(out.pts, pkt.pts);
        assert_eq!(out.dts, pkt.dts);
        assert_eq!(out.duration, pkt.duration);
        assert_eq!(out.flags, pkt.flags);
        assert_eq!(out.side_data, pkt.side_data);
        assert_eq!(bsf.last_line().map(|l| l.trim_end_matches('\n')), Some(line.as_str()), "packet {i} log");
    }
    assert_eq!(bsf.nb_packets(), expected.len() as u64);
    assert_output(&f, &{
        // out is the input, packet for packet
        let mut out = Vec::new();
        for pkt in &in_pkts {
            out.push(pkt.clone());
        }
        out
    });
}

// ---------------------------------------------------------------- side_data

#[test]
fn side_data_oracle() {
    // remove
    let f = load("side_data_remove");
    assert!(f.in_meta.iter().all(|p| !p.side.is_empty()));
    assert!(f.out_meta.iter().all(|p| p.side.is_empty()));
    let mut bsf = SideDataBsf::new().remove(&[rustmpeg_bsf::side_data::AV_PKT_DATA_MPEGTS_STREAM_ID]);
    let out = run(&mut bsf, &f);
    assert_output(&f, &out);

    // select (all packets carry the selected type -> all kept)
    let f = load("side_data_select");
    let mut bsf = SideDataBsf::new().select(&[rustmpeg_bsf::side_data::AV_PKT_DATA_MPEGTS_STREAM_ID]);
    let out = run(&mut bsf, &f);
    assert_output(&f, &out);
}

#[test]
fn side_data_select_drops_unmatched_packets() {
    let par = AVCodecParameters::new(0, 27);
    let mut bsf = SideDataBsf::new().select(&[rustmpeg_bsf::side_data::AV_PKT_DATA_PALETTE]);
    bsf.init(&par).unwrap();
    let mut pkt = AVPacket::new(&[1, 2, 3]);
    pkt.side_data = vec![(rustmpeg_bsf::side_data::AV_PKT_DATA_MPEGTS_STREAM_ID, vec![0xE0])];
    assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_EAGAIN);
}

// ----------------------------------------------------------- remove_extra

#[test]
fn remove_extradata_oracle() {
    let cases: [(&str, RemoveExtradataBsf); 4] = [
        ("remove_extra_h264", RemoveExtradataBsf::new()),
        (
            "remove_extra_h264_all",
            RemoveExtradataBsf::new().freq(rustmpeg_bsf::REMOVE_FREQ_ALL),
        ),
        ("remove_extra_mpeg4", RemoveExtradataBsf::new()),
        ("remove_extra_mpeg2", RemoveExtradataBsf::new()),
    ];
    for (name, mut bsf) in cases {
        let f = load(name);
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
    }
}

#[test]
fn remove_extradata_strips_parameter_sets() {
    // Guard against a degenerate fixture: some packets must shrink and the
    // h264 output starts at a NAL start code (SEI/slice), not at SPS.
    let f = load("remove_extra_h264");
    assert!(
        f.in_meta
            .iter()
            .zip(f.out_meta.iter())
            .any(|(i, o)| i.size > o.size)
    );
    let in_pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    let mut bsf = RemoveExtradataBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    for pkt in &in_pkts {
        let out = bsf.filter(pkt).unwrap().unwrap();
        assert_eq!(out.data(), &pkt.data()[pkt.size() - out.size()..]);
        assert_eq!(out.pts, pkt.pts);
        assert_eq!(out.dts, pkt.dts);
    }
}

// -------------------------------------------------------- movsub / imxdump

#[test]
fn movsub_oracle() {
    let f = load("mov2textsub");
    let out = run(&mut Mov2TextSubBsf::new(), &f);
    assert_output(&f, &out);

    let f = load("text2movsub");
    let out = run(&mut Text2MovSubBsf::new(), &f);
    assert_output(&f, &out);
}

#[test]
fn movsub_errors() {
    let par = AVCodecParameters::new(3, 510);
    let mut bsf = Mov2TextSubBsf::new();
    bsf.init(&par).unwrap();
    assert_eq!(
        bsf.filter(&AVPacket::new(&[0x00])).unwrap_err(),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );

    let mut bsf = Text2MovSubBsf::new();
    bsf.init(&par).unwrap();
    assert_eq!(
        bsf.filter(&AVPacket::new(&vec![0u8; 0x10000]))
            .unwrap_err(),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
}

#[test]
fn imx_dump_header_oracle() {
    let f = load("imx_dump_header");
    let out = run(&mut ImxDumpHeaderBsf::new(), &f);
    assert_output(&f, &out);
    // Every output = 16-byte key + 0x83 + be24(size) + payload; out.meta
    // already records the post-filter size.
    for (pkt, m) in out.iter().zip(f.out_meta.iter()) {
        assert_eq!(pkt.size(), m.size);
        assert_eq!(&pkt.data()[16], &0x83);
        let sz = ((pkt.data()[17] as usize) << 16)
            | ((pkt.data()[18] as usize) << 8)
            | pkt.data()[19] as usize;
        assert_eq!(sz, m.size - 20);
    }
}

#[test]
fn imx_dump_header_rejects_non_mpeg2() {
    let par = AVCodecParameters::new(0, 27); // h264
    let mut bsf = ImxDumpHeaderBsf::new();
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}
