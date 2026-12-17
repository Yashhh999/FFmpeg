//! Oracle tests for the `extract_extradata` bitstream filter in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/extract_extradata/` were produced at
//! development time with the system FFmpeg 9.1 and are fully embedded here:
//! the tests never invoke ffmpeg/ffprobe.
//!
//! Generation pipeline (all runs use FFmpeg 9.1):
//! 1. `<media>` -> `in.nut` with `setts=pts=N:dts=N` (a NUT input packet list
//!    with deterministic timestamps);
//! 2. `in.nut` -> `out0.nut` with `extract_extradata` (`remove=0`);
//! 3. `in.nut` -> `out1.nut` with `extract_extradata=remove=1`;
//! 4. packet payloads are dumped verbatim through the raw `data` muxer
//!    (`-map 0 -c copy -f data`), packet fields come from `ffprobe -show_packets
//!    -show_data -of json`, and the NEW_EXTRADATA payloads are read from the
//!    NUT v4 binary itself (NUT stores side data as `Extradata` bin metadata;
//!    ffprobe only reports its presence, not the bytes).
//!
//! Fixture layout:
//! * `<input>/in.meta` – first line: `codec_id=.. codec_type=..
//!   time_base=num/den extradata=<hex>`; then one `pkt size=.. pts=.. dts=..
//!   duration=.. flags=..` line per input packet.
//! * `<input>/in.hex` – concatenated input packet payloads.
//! * `cases.txt` – one `name|input|opts` line per case (`opts` is
//!   `remove=0` or `remove=1`).
//! * `<name>.out.meta` – one `pkt ... [side=type:hex]` line per expected
//!   output packet (side data after the filter).
//! * `<name>.out.hex` – concatenated expected output packet payloads.
//! * `<name>.par_out.hex` – expected `AVBSFContext.par_out.extradata` after
//!   `init` (for this filter a copy of `par_in.extradata`).
//!
//! Fixture matrix:
//! * `h264` (x264 testsrc2 64x48) -> keep/remove
//! * `h264_multi` (x264 with `-g 2`: SPS/PPS repeated in every keyframe
//!   packet, i.e. several NEW_EXTRADATA side data entries) -> keep/remove
//! * `h264_global` (MP4 with `-flags +global_header`, converted to Annex B
//!   with `h264_mp4toannexb`: parameter sets come from the container
//!   extradata) -> keep/remove
//! * `hevc` (x265) -> keep/remove
//! * `mpeg2` (mpeg2video) -> keep/remove
//! * `mpeg1` (mpeg1video) -> keep/remove
//! * `mpeg4` (mpeg4) -> keep/remove
//! * `av1` (libaom-av1, raw OBU) -> keep/remove
//! * `av1_md` (the same stream with HDR_CLL / HDR_MDCV / ITU-T T.35 metadata
//!   OBUs injected after the sequence header: the first two go to
//!   extradata, the last one stays in the packet) -> keep/remove
//!
//! Compared byte-identically: every output packet payload, every
//! NEW_EXTRADATA side data payload, packet count, sizes, duration and flags.
//! `par_out.extradata` is compared with the oracle-captured `par_in`
//! extradata (the C `init` only copies it).
//!
//! Documented limits:
//! * `pts`/`dts` are not compared against the oracle: the FFmpeg CLI
//!   NUT demuxer normalises timestamps differently in the two runs (a
//!   constant +2-frame shift for streams with B-frames), which is outside the
//!   bsf. The test instead checks that the filter copies `pts`, `dts`,
//!   `duration`, `flags` and pre-existing side data from each input packet.
//! * `pos` is not stored: the NUT demuxer position differs between runs.
//! * LCEVC has no encoder in the system FFmpeg (decoder only), VVC cannot be
//!   muxed into NUT ("no codec tag"), and VC-1/AVS3/CAVS have no encoder:
//!   those codec paths are covered by the hand-computed unit tests in
//!   `src/extract_extradata.rs` only.
//! * VP9 and JPEG are not in the C filter's codec list (`av_bsf_init` returns
//!   `AVERROR(EINVAL)`), so there is nothing to compare.
//! * `-flags +global_header` output of a raw muxer is not demuxable (the
//!   parameter sets live only in extradata, which the raw muxer drops), and
//!   MP4 packets are length-prefixed while the C filter always splits with
//!   `is_nalff = 0` (it logs "No start code is found" and returns
//!   `AVERROR_INVALIDDATA`). `h264_global` therefore captures the MP4
//!   stream after `h264_mp4toannexb`; the length-prefixed rejection is
//!   covered by a unit test.

use rustmpeg_bsf::ExtractExtradataBsf;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, AVRational, error::AV_NOPTS_VALUE};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/extract_extradata"
);

fn read(name: &str, file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {name}/{file}: {e}"))
}

fn read_root(file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {file}: {e}"))
}

fn read_str(name: &str, file: &str) -> String {
    String::from_utf8(read(name, file)).expect("utf8 fixture")
}

fn read_root_str(file: &str) -> String {
    String::from_utf8(read_root(file)).expect("utf8 fixture")
}

fn read_hex(name: &str, file: &str) -> Vec<u8> {
    let text: String = read_str(name, file)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    hex_to_bytes(&text)
}

fn read_root_hex(file: &str) -> Vec<u8> {
    let text: String = read_root_str(file)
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
            "side" => {
                let (t, hex) = v.split_once(':').expect("side=type:hex");
                m.side.push((t.parse().unwrap(), hex_to_bytes(hex)));
            }
            other => panic!("unknown meta key {other}"),
        }
    }
    m
}

struct Input {
    codec_id: i32,
    codec_type: i32,
    time_base: AVRational,
    extradata: Vec<u8>,
    meta: Vec<PktMeta>,
    data: Vec<u8>,
}

fn load_input(name: &str) -> Input {
    let text = read_str(name, "in.meta");
    let mut lines = text.lines();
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
    Input {
        codec_id,
        codec_type,
        time_base,
        extradata,
        meta: lines
            .filter(|l| !l.trim().is_empty())
            .map(parse_pkt_line)
            .collect(),
        data: read_hex(name, "in.hex"),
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
        p.time_base = time_base;
        p.side_data = m.side.clone();
        out.push(p);
    }
    assert_eq!(off, data.len());
    out
}

fn make_filter(opts: &str) -> ExtractExtradataBsf {
    let mut bsf = ExtractExtradataBsf::new();
    for opt in opts.split(':').filter(|s| !s.is_empty()) {
        let (k, v) = opt.split_once('=').expect("option=value");
        bsf = match k {
            "remove" => bsf.remove(v.parse().unwrap()),
            other => panic!("unknown option {other}"),
        };
    }
    bsf
}

fn assert_case(name: &str, input: &Input, opts: &str) {
    let expected_meta: Vec<PktMeta> = read_root_str(&format!("{name}.out.meta"))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_pkt_line)
        .collect();
    let expected_data = read_root_hex(&format!("{name}.out.hex"));
    let expected_par_out = read_root_hex(&format!("{name}.par_out.hex"));

    let mut bsf = make_filter(opts);
    let mut par = AVCodecParameters::new(input.codec_type, input.codec_id);
    par.extradata = input.extradata.clone();
    bsf.init(&par).expect("init");
    assert_eq!(
        bsf.extradata_out(),
        expected_par_out.as_slice(),
        "{name}: par_out extradata"
    );

    let packets = split_packets(&input.meta, &input.data, input.time_base);
    let mut out = Vec::new();
    for pkt in &packets {
        out.push(bsf.filter(pkt).expect("filter").expect("packet"));
    }

    assert_eq!(out.len(), expected_meta.len(), "{name}: packet count");
    let mut off = 0;
    for (i, (pkt, m)) in out.iter().zip(expected_meta.iter()).enumerate() {
        let expected = &expected_data[off..off + m.size];
        off += m.size;
        assert_eq!(pkt.data(), expected, "{name}: packet {i} payload");
        assert_eq!(pkt.size(), m.size, "{name}: packet {i} size");
        assert_eq!(pkt.side_data, m.side, "{name}: packet {i} side data");
        assert_eq!(pkt.duration, m.duration, "{name}: packet {i} duration");
        assert_eq!(pkt.flags, m.flags, "{name}: packet {i} flags");
        // The bsf neither reads nor writes timestamps or the position: they
        // are copied from the input packet (the CLI normalises them between
        // the two NUT runs, so the oracle files do not carry them).
        assert_eq!(pkt.pts, packets[i].pts, "{name}: packet {i} pts copied");
        assert_eq!(pkt.dts, packets[i].dts, "{name}: packet {i} dts copied");
        assert_eq!(pkt.pos, packets[i].pos, "{name}: packet {i} pos copied");
        assert_eq!(
            pkt.time_base, packets[i].time_base,
            "{name}: packet {i} time_base copied"
        );
    }
    assert_eq!(off, expected_data.len(), "{name}: trailing expected data");
}

#[test]
fn extract_extradata_matches_oracle() {
    let cases = read_root_str("cases.txt");
    let mut inputs: Vec<(String, Input)> = Vec::new();
    let mut ran = 0;
    for line in cases.lines().filter(|l| !l.trim().is_empty()) {
        let mut it = line.split('|');
        let name = it.next().unwrap();
        let input_name = it.next().unwrap();
        let opts = it.next().unwrap_or("");
        if !inputs.iter().any(|(n, _)| n == input_name) {
            inputs.push((input_name.to_owned(), load_input(input_name)));
        }
        let input = &inputs.iter().find(|(n, _)| n == input_name).unwrap().1;
        assert_case(name, input, opts);
        ran += 1;
    }
    assert!(ran >= 18, "expected the full fixture matrix, ran {ran}");
}

#[test]
fn extract_extradata_zero_size_packets_are_kept() {
    // The C filter always returns the packet, even when it is empty.
    let input = load_input("h264");
    let mut bsf = ExtractExtradataBsf::new().remove(1);
    let mut par = AVCodecParameters::new(input.codec_type, input.codec_id);
    par.extradata = input.extradata.clone();
    bsf.init(&par).unwrap();
    let out = bsf.filter(&AVPacket::new(&[])).unwrap().unwrap();
    assert_eq!(out.size(), 0);
    assert!(out.side_data.is_empty());
}
