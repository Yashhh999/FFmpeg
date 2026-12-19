//! Oracle tests for the `dts2pts` bitstream filter in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/bsf12/` were produced at development time
//! with FFmpeg release/9.1 and are fully embedded here: the tests never invoke
//! ffmpeg. Each case is a real H.264 or HEVC elementary stream; the input
//! packets are the ones the raw demuxer delivered to
//! `ffmpeg -i in -c copy -bsf:v dts2pts`, with the DTS the CLI synthesises from
//! `video_delay` and the packet durations from the parser.
//!
//! Fixture layout, per case `<name>`:
//! * `<name>.meta` - `codec=h264|hevc`, `video_delay=<n>` (the
//!   `AVCodecParameters.video_delay` of the input), `extradata=<hex>`, then one
//!   `pkt=<size>:<dts>:<duration>:<pts>:<flags>` line per input packet, where
//!   `<pts>` is the timestamp the C dts2pts filter assigned (captured from its
//!   `Returning frame ... pts` debug log, i.e. before the ffmpeg CLI rewrites
//!   non-monotonic timestamps);
//! * `<name>.in.hex` - the concatenated input packet payloads;
//! * `<name>.out.hex` - the concatenated expected output packet payloads.
//!
//! Compared byte-identically: every output packet payload, and the
//! reconstructed PTS of every output packet (plus DTS/duration preservation).

use rustmpeg_bsf::Dts2PtsBsf;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264, AV_CODEC_ID_HEVC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bsf12");

fn read_str(file: &str) -> String {
    std::fs::read_to_string(format!("{FIXTURES}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {file}: {e}"))
}

fn hex_to_bytes(text: &str) -> Vec<u8> {
    let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn read_hex(file: &str) -> Vec<u8> {
    hex_to_bytes(&read_str(file))
}

struct Packet {
    size: usize,
    dts: i64,
    duration: i64,
    pts_in: i64,
    pts: i64,
    flags: i32,
}

struct Case {
    codec_id: i32,
    video_delay: i32,
    extradata: Vec<u8>,
    packets: Vec<Packet>,
    input: Vec<u8>,
    output: Vec<u8>,
}

fn load_case(name: &str) -> Case {
    let text = read_str(&format!("{name}.meta"));
    let mut codec_id = 0;
    let mut video_delay = 0;
    let mut extradata = Vec::new();
    let mut packets = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (k, v) = line.split_once('=').expect("key=value");
        match k {
            "codec" => {
                codec_id = match v {
                    "h264" => AV_CODEC_ID_H264,
                    "hevc" => AV_CODEC_ID_HEVC,
                    other => panic!("unknown codec {other}"),
                }
            }
            "video_delay" => video_delay = v.parse().unwrap(),
            "extradata" => extradata = hex_to_bytes(v),
            "pkt" => {
                let f: Vec<&str> = v.split(':').collect();
                packets.push(Packet {
                    size: f[0].parse().unwrap(),
                    dts: f[1].parse().unwrap(),
                    duration: f[2].parse().unwrap(),
                    pts_in: f[3].parse().unwrap(),
                    pts: f[4].parse().unwrap(),
                    flags: f[5].parse().unwrap(),
                });
            }
            other => panic!("unknown meta key {other}"),
        }
    }
    Case {
        codec_id,
        video_delay,
        extradata,
        packets,
        input: read_hex(&format!("{name}.in.hex")),
        output: read_hex(&format!("{name}.out.hex")),
    }
}

fn assert_case(name: &str) {
    let case = load_case(name);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, case.codec_id);
    par.extradata.clone_from(&case.extradata);
    par.video_delay = case.video_delay;

    let mut bsf = Dts2PtsBsf::new();
    bsf.init(&par)
        .unwrap_or_else(|e| panic!("{name}: init failed {e}"));

    let mut off = 0usize;
    let mut out_payload = Vec::new();
    let mut got: Vec<(i64, i64, i64)> = Vec::new(); // pts, dts, duration
    for p in &case.packets {
        let mut pkt = AVPacket::new(&case.input[off..off + p.size]);
        off += p.size;
        pkt.dts = p.dts;
        pkt.pts = p.pts_in;
        pkt.duration = p.duration;
        pkt.flags = p.flags;
        if let Some(out) = bsf
            .filter(&pkt)
            .unwrap_or_else(|e| panic!("{name}: filter failed {e}"))
        {
            out_payload.extend_from_slice(out.data());
            got.push((out.pts, out.dts, out.duration));
        }
    }
    assert_eq!(off, case.input.len(), "{name}: trailing input");
    while let Some(out) = bsf
        .drain()
        .unwrap_or_else(|e| panic!("{name}: drain failed {e}"))
    {
        out_payload.extend_from_slice(out.data());
        got.push((out.pts, out.dts, out.duration));
    }

    assert_eq!(out_payload, case.output, "{name}: output payloads");
    assert_eq!(got.len(), case.packets.len(), "{name}: packet count");
    for (i, (p, g)) in case.packets.iter().zip(&got).enumerate() {
        assert_eq!(g.0, p.pts, "{name}: packet {i} pts");
        assert_eq!(g.1, p.dts, "{name}: packet {i} dts");
        assert_eq!(g.2, p.duration, "{name}: packet {i} duration");
    }
}

#[test]
fn bsf12_matches_oracle() {
    for name in [
        "h264_bframes",
        "h264_long",
        "h264_nob",
        "h264_slices",
        "h264_mp4",
        "h264_mbaff",
        "h264_opengop",
        "hevc_bframes",
        "hevc_long",
        "hevc_opengop",
        "hevc_mp4",
    ] {
        assert_case(name);
    }
}
