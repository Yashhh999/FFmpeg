//! Oracle tests for the `trim` bitstream filter (`libavcodec/bsf/trim.c`,
//! release/9.1) against `FFmpeg` 9.1.
//!
//! Fixtures under `tests/fixtures/bsf14/` were produced at development time
//! with the system ffmpeg 9.1 CLI and are fully embedded here: the tests never
//! invoke ffmpeg. Every case directory contains `meta.txt`, `in.hex` and
//! `out.hex`:
//!
//! * `codec=h264|pcm_s16le|aac`, `time_base=<num>/<den>`,
//!   `sample_rate=<n>` and `options=<key=value>[:...]` (the trim private
//!   options);
//! * one `in=` line per input packet and one `out=` line per expected output
//!   packet: `<size>:<pts>,<dts>,<duration>,<flags>[|<sd_type>:<hex>...]`,
//!   with `N/A` for `AV_NOPTS_VALUE`, decimal `AV_PKT_FLAG_*` flags and the
//!   side data entries as raw bytes.
//!
//! The expected properties, flags and side data are the exact packets the C
//! filter produced (the framecrc muxer prints them, and the adler32 of every
//! payload and side data entry is cross-checked by the generator). Payloads
//! are concatenated in `in.hex` / `out.hex`; the tests compare them
//! byte-identically, plus pts/dts/duration/flags/side data.

use std::collections::BTreeMap;

use rustmpeg_bsf::TrimBsf;
use rustmpeg_bsf::trim::TrimType;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AV_CODEC_ID_PCM_S16LE, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bsf14");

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

#[derive(Clone, Debug)]
struct PacketSpec {
    data: Vec<u8>,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: i32,
    side: Vec<(i32, Vec<u8>)>,
}

struct Case {
    codec: String,
    time_base: AVRational,
    sample_rate: i32,
    options: BTreeMap<String, String>,
    inputs: Vec<PacketSpec>,
    outputs: Vec<PacketSpec>,
}

fn parse_spec(line: &str, bytes: &[u8], off: &mut usize) -> PacketSpec {
    let (size_str, rest) = line.split_once(':').expect("size:props");
    let size: usize = size_str.parse().unwrap();
    let mut parts = rest.split('|');
    let props: Vec<&str> = parts.next().unwrap().split(',').collect();
    assert!(props.len() >= 4, "packet props");
    let side_data = parts
        .map(|entry| {
            let (ty, hex) = entry.split_once(':').expect("side entry");
            (ty.parse().unwrap(), hex_to_bytes(hex))
        })
        .collect();
    let data = bytes[*off..*off + size].to_vec();
    *off += size;
    PacketSpec {
        data,
        pts: parse_ts(props[0]),
        dts: parse_ts(props[1]),
        duration: props[2].parse().unwrap(),
        flags: props[3].parse().unwrap(),
        side: side_data,
    }
}

fn load_case(name: &str) -> Case {
    let dir = format!("{FIXTURES}/{name}");
    let text = std::fs::read_to_string(format!("{dir}/meta.txt"))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e}"));

    let mut codec = String::new();
    let mut time_base = AVRational::new(0, 1);
    let mut sample_rate = 0i32;
    let mut options = BTreeMap::new();
    let mut in_lines = Vec::new();
    let mut out_lines = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (k, v) = line.split_once('=').expect("key=value");
        match k {
            "filter" => assert_eq!(v, "trim", "{name}: filter"),
            "codec" => v.clone_into(&mut codec),
            "time_base" => {
                let (num, den) = v.split_once('/').unwrap();
                time_base = AVRational::new(num.parse().unwrap(), den.parse().unwrap());
            }
            "sample_rate" => sample_rate = v.parse().unwrap(),
            "options" => {
                for opt in v.split(':').filter(|o| !o.is_empty()) {
                    let (key, val) = opt.split_once('=').unwrap();
                    options.insert(key.to_owned(), val.to_owned());
                }
            }
            "in" => in_lines.push(v.to_owned()),
            "out" => out_lines.push(v.to_owned()),
            _ => panic!("{name}: unknown meta key {k}"),
        }
    }

    let input = hex_to_bytes(&std::fs::read_to_string(format!("{dir}/in.hex")).unwrap());
    let output = hex_to_bytes(&std::fs::read_to_string(format!("{dir}/out.hex")).unwrap());

    let mut off = 0usize;
    let inputs = in_lines
        .iter()
        .map(|l| parse_spec(l, &input, &mut off))
        .collect::<Vec<_>>();
    assert_eq!(off, input.len(), "{name}: input sizes cover in.hex");
    let mut off = 0usize;
    let outputs = out_lines
        .iter()
        .map(|l| parse_spec(l, &output, &mut off))
        .collect::<Vec<_>>();
    assert_eq!(off, output.len(), "{name}: output sizes cover out.hex");

    Case {
        codec,
        time_base,
        sample_rate,
        options,
        inputs,
        outputs,
    }
}

fn make_par(codec: &str, sample_rate: i32) -> AVCodecParameters {
    match codec {
        "h264" => AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
        "pcm_s16le" => {
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            par.sample_rate = sample_rate;
            par.ch_layout = ChannelLayout::from_mask(0x4); // AV_CH_LAYOUT_MONO
            par.block_align = 2;
            par.bits_per_coded_sample = 16;
            par
        }
        "aac" => {
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
            par.sample_rate = sample_rate;
            par.ch_layout = ChannelLayout::from_mask(0x4);
            // avformat_find_stream_info() copies the AAC decoder's frame size
            // back into par; the oracle fixtures show the C trim saw it.
            par.frame_size = 1024;
            par
        }
        other => panic!("unknown fixture codec {other}"),
    }
}

fn make_packet(spec: &PacketSpec) -> AVPacket {
    let mut pkt = AVPacket::new(&spec.data);
    pkt.pts = spec.pts;
    pkt.dts = spec.dts;
    pkt.duration = spec.duration;
    pkt.flags = spec.flags;
    pkt.side_data.clone_from(&spec.side);
    pkt
}

fn make_filter(case: &Case) -> TrimBsf {
    let mut bsf = TrimBsf::new().input_time_base(case.time_base);
    for (key, value) in &case.options {
        bsf = match key.as_str() {
            "start" => bsf.start(value.parse().unwrap()),
            "start_type" => bsf.start_type(trim_type(value)),
            "start_rel" => bsf.start_rel(value != "0"),
            "end" => bsf.end(value.parse().unwrap()),
            "end_type" => bsf.end_type(trim_type(value)),
            "end_rel" => bsf.end_rel(value != "0"),
            "trim_packets" => bsf.trim_packets(value != "0"),
            "preroll" => bsf.preroll(value != "0"),
            "preroll_size" => bsf.preroll_size(value.parse().unwrap()),
            other => panic!("unknown fixture option {other}"),
        };
    }
    bsf
}

fn trim_type(name: &str) -> TrimType {
    match name {
        "pts" => TrimType::Pts,
        "dts" => TrimType::Dts,
        "pkt_index" => TrimType::PktIndex,
        "msec_pt" => TrimType::MsecPt,
        "msec_dt" => TrimType::MsecDt,
        "dur_ts" => TrimType::DurTs,
        "dur_t_msec" => TrimType::DurTMsec,
        other => panic!("unknown trim type {other}"),
    }
}

fn check_props(actual: &AVPacket, expected: &PacketSpec, what: &str) {
    assert_eq!(actual.pts, expected.pts, "{what} pts");
    assert_eq!(actual.dts, expected.dts, "{what} dts");
    assert_eq!(actual.duration, expected.duration, "{what} duration");
    assert_eq!(actual.flags, expected.flags, "{what} flags");
    assert_eq!(actual.side_data, expected.side, "{what} side data");
}

fn run_trim_case(name: &str) {
    let case = load_case(name);
    let par = make_par(&case.codec, case.sample_rate);
    let mut bsf = make_filter(&case);
    bsf.init(&par)
        .unwrap_or_else(|e| panic!("{name}: init failed {e}"));

    let mut outputs = Vec::new();
    let mut eof = false;
    for (i, inp) in case.inputs.iter().enumerate() {
        if eof {
            break;
        }
        let pkt = make_packet(inp);
        loop {
            match bsf.filter(&pkt) {
                Ok(Some(out)) => outputs.push(out),
                Ok(None) => break,
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) if e == rustmpeg_util::AVERROR_EOF => {
                    eof = true;
                    break;
                }
                Err(e) => panic!("{name}: packet {i} failed {e}"),
            }
        }
    }
    if !eof {
        let empty = rustmpeg_codec_core::packet::av_packet_alloc();
        loop {
            match bsf.filter(&empty) {
                Ok(Some(out)) => outputs.push(out),
                Ok(None) | Err(AVERROR_EAGAIN | rustmpeg_util::AVERROR_EOF) => break,
                Err(e) => panic!("{name}: drain failed {e}"),
            }
        }
    }

    assert_eq!(
        outputs.len(),
        case.outputs.len(),
        "{name}: output packet count"
    );
    for (i, (out, expected)) in outputs.iter().zip(&case.outputs).enumerate() {
        assert_eq!(out.data(), &expected.data[..], "{name}: packet {i} payload");
        check_props(out, expected, &format!("{name}: packet {i}"));
    }
}

const CASES: &[&str] = &[
    "h264_start_end",
    "h264_start_only",
    "h264_end_only",
    "h264_no_trim_packets",
    "h264_start_rel",
    "h264_end_rel",
    "h264_index",
    "h264_msec",
    "h264_dts",
    "h264_dur_ts",
    "h264_dur_msec",
    "h264_preroll",
    "h264_preroll_size",
    "pcm_start_end",
    "pcm_start_only",
    "pcm_end_only",
    "pcm_no_trim_packets",
    "pcm_msec",
    "pcm_index",
    "pcm_dur_ts",
    "pcm_dur_msec",
    "aac_priming_start_neg",
    "aac_priming_mid",
];

#[test]
fn trim_matches_oracle() {
    for name in CASES {
        run_trim_case(name);
    }
}
