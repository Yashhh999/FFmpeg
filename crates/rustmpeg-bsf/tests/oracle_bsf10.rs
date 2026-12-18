//! Oracle tests for the `lcevc_merge` bitstream filter in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/bsf10/` were produced at development time
//! with `FFmpeg` release/9.1 and are fully embedded here: the tests never
//! invoke ffmpeg.  `lcevc_merge` is a dual-input bitstream filter which the
//! `FFmpeg` CLI cannot instantiate (its `-bsf` option builds a single-input
//! chain), so the oracle was a small C harness linked against a minimal
//! `FFmpeg` release/9.1 build that sets up the same filter graph the CLI uses
//! for LCEVC stream groups (`source` -> `lcevc_merge` -> `sink`,
//! `ffmpeg_demux.c`) and dumps every output packet (payload, timestamps,
//! flags and `AV_PKT_DATA_LCEVC` side data) plus the sink `par_out`/time base.
//!
//! Fixture layout:
//! * `cases.txt` - one `name|input|filter[=opts]` line per case;
//! * `<input>/in.meta` - `base_tb=n/d enh_tb=n/d`, `par0`/`par1` lines
//!   (`codec_id`, `codec_type`, `extradata`), then one `B size=.. pts=..
//!   dts=.. duration=.. flags=..` or `E ...` line per input packet and
//!   `BEOF pts=..` / `EEOF pts=..` end statuses;
//! * `<input>/in_base.hex` / `in_enh.hex` - concatenated input payloads;
//! * `<name>.out.meta` - `par_out time_base=n/d`, then one `pkt size=.. pts=..
//!   dts=.. duration=.. flags=.. [sd=37:<hex>]` line per expected packet;
//! * `<name>.out.hex` - concatenated expected output payloads.
//!
//! Compared byte-identically: every output packet payload and size, its
//! timestamps and flags, the `AV_PKT_DATA_LCEVC` side data and the output time
//! base.  Documented limit: `par_out` other than the time base (codec
//! parameters are copied from the base input in C) is not checked.

use rustmpeg_bsf::LcevcMergeBsf;
use rustmpeg_bsf::lcevc_merge::{INPUT_BASE, INPUT_ENHANCEMENT};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, AVRational, error::AVERROR_EOF};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bsf10");

fn read(file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {file}: {e}"))
}

fn read_str(file: &str) -> String {
    String::from_utf8(read(file)).expect("utf8 fixture")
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

fn parse_tb(text: &str) -> AVRational {
    let (n, d) = text.split_once('/').expect("n/d");
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

#[derive(Debug, Clone, PartialEq)]
struct PktMeta {
    size: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: i32,
}

fn parse_fields(line: &str) -> (String, Vec<(String, String)>) {
    let mut it = line.split(' ');
    let tag = it.next().unwrap().to_owned();
    let mut fields = Vec::new();
    for tok in it {
        if tok.is_empty() {
            continue;
        }
        let (k, v) = tok.split_once('=').expect("key=value");
        fields.push((k.to_owned(), v.to_owned()));
    }
    (tag, fields)
}

fn parse_pkt(fields: &[(String, String)]) -> PktMeta {
    let mut m = PktMeta {
        size: 0,
        pts: rustmpeg_util::error::AV_NOPTS_VALUE,
        dts: rustmpeg_util::error::AV_NOPTS_VALUE,
        duration: 0,
        flags: 0,
    };
    for (k, v) in fields {
        match k.as_str() {
            "size" => m.size = v.parse().unwrap(),
            "pts" => m.pts = v.parse().unwrap(),
            "dts" => m.dts = v.parse().unwrap(),
            "duration" => m.duration = v.parse().unwrap(),
            "flags" => m.flags = v.parse().unwrap(),
            other => panic!("unknown packet field {other}"),
        }
    }
    m
}

struct Par {
    codec_id: i32,
    codec_type: i32,
    extradata: Vec<u8>,
}

struct Input {
    base_tb: AVRational,
    enh_tb: AVRational,
    par0: Par,
    par1: Par,
    /// `(input index, packet metadata)` in file order.
    events: Vec<(usize, PktMeta)>,
    /// `(input index, pts)` end statuses.
    eof: Vec<(usize, i64)>,
    base_data: Vec<u8>,
    enh_data: Vec<u8>,
}

fn load_input(name: &str) -> Input {
    let text = read_str(&format!("{name}/in.meta"));
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head = lines.next().unwrap();
    let mut base_tb = AVRational::new(0, 1);
    let mut enh_tb = AVRational::new(0, 1);
    for tok in head.split(' ') {
        let (k, v) = tok.split_once('=').unwrap();
        match k {
            "base_tb" => base_tb = parse_tb(v),
            "enh_tb" => enh_tb = parse_tb(v),
            other => panic!("unknown header key {other}"),
        }
    }
    let mut par0 = Par {
        codec_id: 0,
        codec_type: 0,
        extradata: Vec::new(),
    };
    let mut par1 = Par {
        codec_id: 0,
        codec_type: 0,
        extradata: Vec::new(),
    };
    let mut events = Vec::new();
    let mut eof = Vec::new();
    for line in lines {
        let (tag, fields) = parse_fields(line);
        match tag.as_str() {
            "par0" | "par1" => {
                let par = if tag == "par0" { &mut par0 } else { &mut par1 };
                for (k, v) in &fields {
                    match k.as_str() {
                        "codec_id" => par.codec_id = v.parse().unwrap(),
                        "codec_type" => par.codec_type = v.parse().unwrap(),
                        "extradata" => par.extradata = hex_to_bytes(v),
                        other => panic!("unknown par field {other}"),
                    }
                }
            }
            "B" | "E" => {
                let idx = if tag == "B" {
                    INPUT_BASE
                } else {
                    INPUT_ENHANCEMENT
                };
                events.push((idx, parse_pkt(&fields)));
            }
            "BEOF" | "EEOF" => {
                let idx = if tag == "BEOF" {
                    INPUT_BASE
                } else {
                    INPUT_ENHANCEMENT
                };
                let pts = fields
                    .iter()
                    .find(|(k, _)| k == "pts")
                    .map(|(_, v)| v.parse().unwrap())
                    .unwrap();
                eof.push((idx, pts));
            }
            other => panic!("unknown meta tag {other}"),
        }
    }
    Input {
        base_tb,
        enh_tb,
        par0,
        par1,
        events,
        eof,
        base_data: read_hex(&format!("{name}/in_base.hex")),
        enh_data: read_hex(&format!("{name}/in_enh.hex")),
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
        out.push(p);
    }
    assert_eq!(off, data.len());
    out
}

fn apply_options(bsf: LcevcMergeBsf, spec: &str) -> LcevcMergeBsf {
    let mut bsf = bsf;
    let opts = spec.split_once(':').map_or("", |(_, o)| o);
    for opt in opts.split(':').filter(|s| !s.is_empty()) {
        let (k, v) = opt.split_once('=').unwrap();
        bsf = match k {
            "eof_action" => bsf.eof_action(match v {
                "endall" => 0,
                "pass" => 1,
                other => panic!("unknown eof_action {other}"),
            }),
            "ts_sync_mode" => bsf.ts_sync_mode(match v {
                "default" => 0,
                "nearest" => 1,
                other => panic!("unknown ts_sync_mode {other}"),
            }),
            other => panic!("unknown lcevc_merge option {other}"),
        };
    }
    bsf
}

fn assert_case(name: &str, input: &Input, spec: &str) {
    // Expected output.
    let out_text = read_str(&format!("{name}.out.meta"));
    let mut out_lines = out_text.lines().filter(|l| !l.trim().is_empty());
    let par_out_line = out_lines.next().unwrap();
    let expected_tb = par_out_line
        .split(' ')
        .find_map(|t| t.strip_prefix("time_base="))
        .map(parse_tb)
        .unwrap();
    let mut expected_meta = Vec::new();
    let mut expected_sd: Vec<Vec<(i32, Vec<u8>)>> = Vec::new();
    for line in out_lines {
        let (tag, fields) = parse_fields(line);
        assert_eq!(tag, "pkt");
        let pkt_fields: Vec<(String, String)> =
            fields.iter().filter(|(k, _)| k != "sd").cloned().collect();
        expected_meta.push(parse_pkt(&pkt_fields));
        let mut sd = Vec::new();
        for (k, v) in &fields {
            if k == "sd" {
                let (ty, hex) = v.split_once(':').unwrap();
                sd.push((ty.parse().unwrap(), hex_to_bytes(hex)));
            }
        }
        expected_sd.push(sd);
    }
    let expected_data = read_hex(&format!("{name}.out.hex"));

    // Filter.
    let mut bsf = LcevcMergeBsf::new();
    bsf = apply_options(bsf, spec);
    let par0 = {
        let mut p = AVCodecParameters::new(input.par0.codec_type, input.par0.codec_id);
        p.extradata.clone_from(&input.par0.extradata);
        p
    };
    let par1 = {
        let mut p = AVCodecParameters::new(input.par1.codec_type, input.par1.codec_id);
        p.extradata.clone_from(&input.par1.extradata);
        p
    };
    bsf.init(&par0).expect("init");
    bsf.config_enhancement(&par1);
    let tb_out = bsf
        .configure(input.base_tb, input.enh_tb)
        .expect("configure");
    assert_eq!(tb_out, expected_tb, "{name}: output time base");

    let base_meta: Vec<PktMeta> = input
        .events
        .iter()
        .filter(|(i, _)| *i == INPUT_BASE)
        .map(|(_, m)| m.clone())
        .collect();
    let enh_meta: Vec<PktMeta> = input
        .events
        .iter()
        .filter(|(i, _)| *i == INPUT_ENHANCEMENT)
        .map(|(_, m)| m.clone())
        .collect();
    let base_pkts = split_packets(&base_meta, &input.base_data, input.base_tb);
    let enh_pkts = split_packets(&enh_meta, &input.enh_data, input.enh_tb);

    let mut bi = 0;
    let mut ei = 0;
    for (idx, _) in &input.events {
        if *idx == INPUT_BASE {
            bsf.push_packet(INPUT_BASE, base_pkts[bi].clone());
            bi += 1;
        } else {
            bsf.push_packet(INPUT_ENHANCEMENT, enh_pkts[ei].clone());
            ei += 1;
        }
    }
    assert_eq!(bi, base_pkts.len());
    assert_eq!(ei, enh_pkts.len());
    for (idx, pts) in &input.eof {
        bsf.push_status(*idx, AVERROR_EOF, *pts);
    }

    let out = bsf.drain().expect("drain");

    assert_eq!(out.len(), expected_meta.len(), "{name}: packet count");
    let mut off = 0;
    for (i, (pkt, m)) in out.iter().zip(expected_meta.iter()).enumerate() {
        let expected = &expected_data[off..off + m.size];
        off += m.size;
        assert_eq!(pkt.data(), expected, "{name}: packet {i} payload");
        assert_eq!(pkt.size(), m.size, "{name}: packet {i} size");
        assert_eq!(pkt.pts, m.pts, "{name}: packet {i} pts");
        assert_eq!(pkt.dts, m.dts, "{name}: packet {i} dts");
        assert_eq!(pkt.duration, m.duration, "{name}: packet {i} duration");
        assert_eq!(pkt.flags, m.flags, "{name}: packet {i} flags");
        assert_eq!(
            pkt.side_data, expected_sd[i],
            "{name}: packet {i} side data"
        );
    }
    assert_eq!(off, expected_data.len(), "{name}: trailing expected data");
}

#[test]
fn bsf10_matches_oracle() {
    let cases = read_str("cases.txt");
    let mut inputs: Vec<(String, Input)> = Vec::new();
    let mut ran = 0;
    for line in cases.lines().filter(|l| !l.trim().is_empty()) {
        let mut it = line.split('|');
        let name = it.next().unwrap();
        let input_name = it.next().unwrap();
        let spec = it.next().unwrap_or("");
        if !inputs.iter().any(|(n, _)| n == input_name) {
            inputs.push((input_name.to_owned(), load_input(input_name)));
        }
        let input = &inputs.iter().find(|(n, _)| n == input_name).unwrap().1;
        assert_case(name, input, spec);
        ran += 1;
    }
    assert!(ran >= 8, "expected the full fixture matrix, ran {ran}");
}
