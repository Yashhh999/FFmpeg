//! Oracle tests for the small bitstream filters added in `rustmpeg-bsf`
//! (`ahx_to_mp2`, `apv_metadata`, `evc_frame_merge`, `h264_redundant_pps`).
//!
//! Fixtures under `tests/fixtures/bsf13/` were produced at development time
//! with FFmpeg release/9.1 (system ffmpeg 9.1) and are fully embedded here:
//! the tests never invoke ffmpeg.  Every case directory contains:
//!
//! * `meta.txt` - `filter=<name>`, `codec=h264|apv|evc`, optional
//!   `extradata=<hex>` (AVCodecParameters extradata of the input) and
//!   `extradata_out=<hex>` (expected par_out extradata), then one
//!   `in=<size>:<pts>,<dts>,<duration>,<flags>` line per input packet and one
//!   `out=<size>:<pts>,<dts>,<duration>,<flags>` line per expected output
//!   packet (`N/A` = AV_NOPTS_VALUE, flags as printed by ffprobe);
//! * `in.hex` - concatenated input packet payloads;
//! * `out.hex` - concatenated expected output packet payloads.
//!
//! For every packet the tests compare the output payload byte-identically,
//! and check that pts/dts/duration/flags are preserved.

use std::collections::BTreeMap;

use rustmpeg_bsf::{AhxToMp2Bsf, ApvMetadataBsf, EvcFrameMergeBsf, H264RedundantPpsBsf};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AHX, AV_CODEC_ID_APV, AV_CODEC_ID_EVC, AV_CODEC_ID_H264, AV_CODEC_ID_MP2,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::frame::pkt_flag;
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bsf13");

fn hex_to_bytes(text: &str) -> Vec<u8> {
    let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn parse_ts(text: &str) -> i64 {
    if text == "N/A" {
        AV_NOPTS_VALUE
    } else {
        text.parse().unwrap()
    }
}

fn parse_flags(text: &str) -> i32 {
    let mut flags = 0;
    for (i, c) in text.chars().enumerate() {
        match (i, c) {
            (0, 'K') => flags |= pkt_flag::KEY,
            (1, 'C') => flags |= pkt_flag::CORRUPT,
            (2, 'D') => flags |= pkt_flag::DISCARD,
            (_, '_') => {}
            _ => panic!("unknown packet flag {c} at {i}"),
        }
    }
    flags
}

#[derive(Clone, Debug)]
struct PacketSpec {
    data: Vec<u8>,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: i32,
}

struct Case {
    filter: String,
    codec: String,
    extradata: Vec<u8>,
    extradata_out: Vec<u8>,
    inputs: Vec<PacketSpec>,
    outputs: Vec<PacketSpec>,
}

fn load_case(name: &str) -> Case {
    let dir = format!("{FIXTURES}/{name}");
    let text = std::fs::read_to_string(format!("{dir}/meta.txt"))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e}"));

    let mut meta: BTreeMap<String, String> = BTreeMap::new();
    let mut in_lines = Vec::new();
    let mut out_lines = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (k, v) = line.split_once('=').expect("key=value");
        match k {
            "in" => in_lines.push(v.to_owned()),
            "out" => out_lines.push(v.to_owned()),
            _ => {
                meta.insert(k.to_owned(), v.to_owned());
            }
        }
    }

    let input = hex_to_bytes(&std::fs::read_to_string(format!("{dir}/in.hex")).unwrap());
    let output = hex_to_bytes(&std::fs::read_to_string(format!("{dir}/out.hex")).unwrap());

    let parse_list = |lines: &[String], bytes: &[u8]| -> Vec<PacketSpec> {
        let mut off = 0usize;
        let mut list = Vec::new();
        for line in lines {
            let (size, props) = line.split_once(':').unwrap_or((line.as_str(), ""));
            let size: usize = size.parse().unwrap();
            let p: Vec<&str> = props.split(',').collect();
            list.push(PacketSpec {
                data: bytes[off..off + size].to_vec(),
                pts: parse_ts(p.first().copied().unwrap_or("N/A")),
                dts: parse_ts(p.get(1).copied().unwrap_or("N/A")),
                duration: p.get(2).and_then(|v| v.parse().ok()).unwrap_or(0),
                flags: parse_flags(p.get(3).copied().unwrap_or("___")),
            });
            off += size;
        }
        assert_eq!(
            off,
            bytes.len(),
            "{name}: packet sizes do not cover the file"
        );
        list
    };

    Case {
        filter: meta.get("filter").cloned().unwrap_or_default(),
        codec: meta.get("codec").cloned().unwrap_or_default(),
        extradata: meta
            .get("extradata")
            .map(|v| hex_to_bytes(v))
            .unwrap_or_default(),
        extradata_out: meta
            .get("extradata_out")
            .map(|v| hex_to_bytes(v))
            .unwrap_or_default(),
        inputs: parse_list(&in_lines, &input),
        outputs: parse_list(&out_lines, &output),
    }
}

fn make_packet(spec: &PacketSpec) -> AVPacket {
    let mut pkt = AVPacket::new(&spec.data);
    pkt.pts = spec.pts;
    pkt.dts = spec.dts;
    pkt.duration = spec.duration;
    pkt.flags = spec.flags;
    pkt
}

fn check_props(actual: &AVPacket, expected: &PacketSpec, what: &str) {
    assert_eq!(actual.pts, expected.pts, "{what} pts");
    assert_eq!(actual.dts, expected.dts, "{what} dts");
    assert_eq!(actual.duration, expected.duration, "{what} duration");
    assert_eq!(actual.flags, expected.flags, "{what} flags");
}

fn run_h264_case(name: &str) {
    let case = load_case(name);
    assert_eq!(case.filter, "h264_redundant_pps");
    assert_eq!(case.codec, "h264");
    assert_eq!(case.inputs.len(), case.outputs.len(), "{name}: 1:1 packets");

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata.clone_from(&case.extradata);
    let mut bsf = H264RedundantPpsBsf::new();
    bsf.init(&par)
        .unwrap_or_else(|e| panic!("{name}: init failed {e}"));
    assert_eq!(
        bsf.extradata_out(),
        &case.extradata_out[..],
        "{name}: extradata"
    );

    for (i, (inp, expected)) in case.inputs.iter().zip(&case.outputs).enumerate() {
        let input = make_packet(inp);
        let out = bsf
            .filter(&input)
            .unwrap_or_else(|e| panic!("{name}: packet {i} failed {e}"))
            .unwrap_or_else(|| panic!("{name}: packet {i} dropped"));

        assert_eq!(out.data(), &expected.data[..], "{name}: packet {i} payload");
        check_props(&out, expected, &format!("{name}: packet {i}"));
    }
}

fn run_evc_case(name: &str) {
    let case = load_case(name);
    assert_eq!(case.filter, "evc_frame_merge");
    assert_eq!(case.codec, "evc");

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_EVC);
    par.extradata.clone_from(&case.extradata);
    let mut bsf = EvcFrameMergeBsf::new();
    bsf.init(&par)
        .unwrap_or_else(|e| panic!("{name}: init failed {e}"));

    let mut produced = Vec::new();
    for (i, inp) in case.inputs.iter().enumerate() {
        let input = make_packet(inp);
        if let Some(out) = bsf
            .filter(&input)
            .unwrap_or_else(|e| panic!("{name}: packet {i} failed {e}"))
        {
            produced.push(out);
        }
    }
    if let Some(out) = bsf.flush_packet() {
        produced.push(out);
    }

    assert_eq!(produced.len(), case.outputs.len(), "{name}: output count");
    for (i, (out, expected)) in produced.iter().zip(&case.outputs).enumerate() {
        assert_eq!(out.data(), &expected.data[..], "{name}: output {i} payload");
        check_props(out, expected, &format!("{name}: output {i}"));
    }
}

fn run_apv_case(name: &str, configure: impl FnOnce(ApvMetadataBsf) -> ApvMetadataBsf) {
    let case = load_case(name);
    assert_eq!(case.filter, "apv_metadata");
    assert_eq!(case.codec, "apv");
    assert_eq!(case.inputs.len(), case.outputs.len(), "{name}: 1:1 packets");

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_APV);
    par.extradata.clone_from(&case.extradata);
    let mut bsf = configure(ApvMetadataBsf::new());
    bsf.init(&par)
        .unwrap_or_else(|e| panic!("{name}: init failed {e}"));
    assert_eq!(
        bsf.extradata_out(),
        &case.extradata_out[..],
        "{name}: extradata"
    );

    for (i, (inp, expected)) in case.inputs.iter().zip(&case.outputs).enumerate() {
        let input = make_packet(inp);
        let out = bsf
            .filter(&input)
            .unwrap_or_else(|e| panic!("{name}: packet {i} failed {e}"))
            .unwrap_or_else(|| panic!("{name}: packet {i} dropped"));

        assert_eq!(out.data(), &expected.data[..], "{name}: packet {i} payload");
        check_props(&out, expected, &format!("{name}: packet {i}"));
    }
}

#[test]
fn h264_redundant_pps_annexb() {
    run_h264_case("h264_redundant_pps_annexb");
}

#[test]
fn h264_redundant_pps_cabac() {
    run_h264_case("h264_redundant_pps_cabac");
}

#[test]
fn h264_redundant_pps_mp4_extradata() {
    run_h264_case("h264_redundant_pps_mp4_extradata");
}

#[test]
fn evc_frame_merge_raw() {
    run_evc_case("evc_frame_merge_raw");
}

#[test]
fn apv_metadata_roundtrip() {
    run_apv_case("apv_metadata_roundtrip", |b| b);
}

#[test]
fn apv_metadata_color() {
    run_apv_case("apv_metadata_color", |b| {
        b.color_primaries(9)
            .transfer_characteristics(16)
            .matrix_coefficients(9)
            .full_range_flag(0)
    });
}

#[test]
fn apv_metadata_delete_filler() {
    run_apv_case("apv_metadata_delete_filler", |b| b.delete_filler(1));
}

#[test]
fn apv_metadata_color_delete_filler() {
    run_apv_case("apv_metadata_color_delete_filler", |b| {
        b.color_primaries(1).full_range_flag(1).delete_filler(1)
    });
}

#[test]
fn apv_metadata_gray() {
    run_apv_case("apv_metadata_gray", |b| {
        b.color_primaries(2).delete_filler(1)
    });
}

#[test]
fn apv_metadata_4444() {
    run_apv_case("apv_metadata_4444", |b| {
        b.color_primaries(2).delete_filler(1)
    });
}

fn run_ahx_case(name: &str) {
    let case = load_case(name);
    assert_eq!(case.filter, "ahx_to_mp2");
    assert_eq!(case.codec, "ahx");

    // The ADX demuxer carries AHX in the oracle; the AVCodecParameters are
    // audio with the AHX codec id and the demuxer extradata.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AHX);
    par.extradata.clone_from(&case.extradata);
    let mut bsf = AhxToMp2Bsf::new();
    bsf.init(&par)
        .unwrap_or_else(|e| panic!("{name}: init failed {e}"));
    // ahx_to_mp2_init: ctx->par_out->codec_id = AV_CODEC_ID_MP2;
    assert_eq!(bsf.codec_id_out(), AV_CODEC_ID_MP2);

    for (i, (inp, expected)) in case.inputs.iter().zip(&case.outputs).enumerate() {
        let input = make_packet(inp);
        let out = bsf
            .filter(&input)
            .unwrap_or_else(|e| panic!("{name}: packet {i} failed {e}"))
            .unwrap_or_else(|| panic!("{name}: packet {i} dropped"));

        assert_eq!(out.data(), &expected.data[..], "{name}: packet {i} payload");
        assert_eq!(out.data().len(), 1044, "{name}: packet {i} size");
        check_props(&out, expected, &format!("{name}: packet {i}"));
    }
}

#[test]
fn ahx_to_mp2_adx_header() {
    run_ahx_case("ahx_to_mp2_adx_header");
}
