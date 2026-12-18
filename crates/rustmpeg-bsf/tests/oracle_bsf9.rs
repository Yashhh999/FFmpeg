//! Oracle tests for the `dovi_split`, `vvc_mp4toannexb`, `vvc_metadata`
//! (`h266_metadata`) and `lcevc_metadata` bitstream filters in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/bsf9/` were produced at development time
//! with the system FFmpeg 9.1 and are fully embedded here: the tests never
//! invoke ffmpeg/ffprobe.
//!
//! Generation pipeline (all runs use FFmpeg 9.1):
//! * input VVC/HEVC/LCEVC streams come from libvvenc / libx265 / a crafted
//!   MPEG-TS (LCEVC has no encoder in the system build);
//! * the input side is captured from `ffprobe -show_packets -show_data`
//!   (exact demuxer packets, timestamps and flags);
//! * the filter is run with `ffmpeg -i <input> -c copy -copyinkf -bsf:v
//!   <filter> -f mpegts`, and the output packets are extracted from the PES
//!   payloads of the resulting TS (a `setts=pts=0:dts=0` filter is chained
//!   before the tested one when the raw demuxer provides no timestamps).
//!
//! Fixture layout:
//! * `cases.txt` - one `name|input|filter[=opts]` line per case;
//! * `<input>/in.meta` - `codec_id=.. codec_type=.. time_base=n/d
//!   extradata=<hex> width=.. height=..`, then one `pkt size=.. pts=..
//!   dts=.. duration=.. flags=..` line per input packet;
//! * `<input>/in.hex` - concatenated input packet payloads;
//! * `<name>.out.meta` - `par_out extradata=<hex>`, then one `pkt size=..`
//!   line per expected output packet;
//! * `<name>.out.hex` - concatenated expected output packet payloads.
//!
//! Compared byte-identically: every output packet payload and size.  The
//! tests also check that `pts`, `dts`, `duration`, `flags` and `time_base`
//! are copied from the input packet, and that the packet count matches.
//!
//! Documented limits:
//! * `par_out` fields that the FFmpeg CLI does not expose are empty in the
//!   fixtures and only checked by unit tests in the filter modules
//!   (`dovi_split` coded side data / dimensions, `vvc_metadata` extradata).
//! * packet side data is not stored: the TS oracle consumes it (and the
//!   tested filters do not modify it, except the `NEW_EXTRADATA` rewrite
//!   which is covered by unit tests).
//! * LCEVC fixtures are crafted NAL units (no encoder exists); they were
//!   still run through the real FFmpeg filter via MPEG-TS, so all expected
//!   payloads are oracle output.

use rustmpeg_bsf::{
    DoviSplitBsf, H266MetadataBsf, LcevcMetadataBsf, VvcMp4ToAnnexBBsf,
    dovi_split::mode as dovi_mode, h266_metadata::bsf_element,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, AVRational, error::AV_NOPTS_VALUE};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bsf9");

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

#[derive(Debug, Clone, PartialEq)]
struct PktMeta {
    size: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: i32,
}

fn parse_pkt_line(line: &str) -> PktMeta {
    let mut m = PktMeta {
        size: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        flags: 0,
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
    width: i32,
    height: i32,
    meta: Vec<PktMeta>,
    data: Vec<u8>,
}

fn load_input(name: &str) -> Input {
    let text = read_str(&format!("{name}/in.meta"));
    let mut lines = text.lines();
    let head = lines.next().unwrap();
    let mut codec_id = 0;
    let mut codec_type = 0;
    let mut time_base = AVRational::new(0, 1);
    let mut extradata = Vec::new();
    let mut width = 0;
    let mut height = 0;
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
            "width" => width = v.parse().unwrap(),
            "height" => height = v.parse().unwrap(),
            other => panic!("unknown header key {other}"),
        }
    }
    Input {
        codec_id,
        codec_type,
        time_base,
        extradata,
        width,
        height,
        meta: lines
            .filter(|l| !l.trim().is_empty())
            .map(parse_pkt_line)
            .collect(),
        data: read_hex(&format!("{name}/in.hex")),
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

/// All four filters behind one enum (the fixture selects by name).
enum Filter {
    Dovi(DoviSplitBsf),
    VvcMp4ToAnnexB(VvcMp4ToAnnexBBsf),
    VvcMetadata(H266MetadataBsf),
    LcevcMetadata(LcevcMetadataBsf),
}

impl Filter {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match self {
            Filter::Dovi(f) => f.init(par),
            Filter::VvcMp4ToAnnexB(f) => f.init(par),
            Filter::VvcMetadata(f) => f.init(par),
            Filter::LcevcMetadata(f) => f.init(par),
        }
    }

    fn filter(&mut self, pkt: &AVPacket) -> Result<Option<AVPacket>, i32> {
        match self {
            Filter::Dovi(f) => f.filter(pkt),
            Filter::VvcMp4ToAnnexB(f) => f.filter(pkt),
            Filter::VvcMetadata(f) => f.filter(pkt),
            Filter::LcevcMetadata(f) => f.filter(pkt),
        }
    }

    fn par_out_extradata(&self) -> &[u8] {
        match self {
            Filter::Dovi(f) => f.extradata_out(),
            Filter::VvcMp4ToAnnexB(f) => f.extradata_out(),
            Filter::VvcMetadata(f) => f.extradata_out(),
            Filter::LcevcMetadata(f) => f.extradata_out(),
        }
    }
}

fn make_filter(spec: &str) -> Filter {
    let (name, opts) = match spec.split_once('=') {
        Some((n, o)) => (n, o),
        None => (spec, ""),
    };
    match name {
        "dovi_split" => {
            let mut f = DoviSplitBsf::new();
            for opt in opts.split(':').filter(|s| !s.is_empty()) {
                let (k, v) = opt.split_once('=').unwrap();
                match k {
                    "mode" => {
                        let m = match v {
                            "bl" => dovi_mode::BL,
                            "bl_rpu" => dovi_mode::BL_RPU,
                            "el" => dovi_mode::EL,
                            "el_rpu" => dovi_mode::EL_RPU,
                            other => panic!("unknown mode {other}"),
                        };
                        f = f.mode(m);
                    }
                    other => panic!("unknown dovi_split option {other}"),
                }
            }
            Filter::Dovi(f)
        }
        "vvc_mp4toannexb" => Filter::VvcMp4ToAnnexB(VvcMp4ToAnnexBBsf::new()),
        "vvc_metadata" => {
            let mut f = H266MetadataBsf::new();
            for opt in opts.split(':').filter(|s| !s.is_empty()) {
                let (k, v) = opt.split_once('=').unwrap();
                match k {
                    "aud" => {
                        let a = match v {
                            "pass" => bsf_element::PASS,
                            "insert" => bsf_element::INSERT,
                            "remove" => bsf_element::REMOVE,
                            other => panic!("unknown aud {other}"),
                        };
                        f = f.aud(a);
                    }
                    other => panic!("unknown vvc_metadata option {other}"),
                }
            }
            Filter::VvcMetadata(f)
        }
        "lcevc_metadata" => {
            let mut f = LcevcMetadataBsf::new();
            for opt in opts.split(':').filter(|s| !s.is_empty()) {
                let (k, v) = opt.split_once('=').unwrap();
                let v: i32 = v.parse().unwrap();
                f = match k {
                    "overscan_appropriate_flag" => f.overscan_appropriate_flag(v),
                    "video_format" => f.video_format(v),
                    "video_full_range_flag" => f.video_full_range_flag(v),
                    "colour_primaries" => f.colour_primaries(v),
                    "transfer_characteristics" => f.transfer_characteristics(v),
                    "matrix_coefficients" => f.matrix_coefficients(v),
                    "chroma_sample_loc_type" => f.chroma_sample_loc_type(v),
                    "delete_filler" => f.delete_filler(v),
                    other => panic!("unknown lcevc_metadata option {other}"),
                };
            }
            Filter::LcevcMetadata(f)
        }
        other => panic!("unknown filter {other}"),
    }
}

fn assert_case(name: &str, input: &Input, spec: &str) {
    let out_text = read_str(&format!("{name}.out.meta"));
    let mut out_lines = out_text.lines().filter(|l| !l.trim().is_empty());
    let par_out_line = out_lines.next().unwrap();
    let expected_meta: Vec<PktMeta> = out_lines.map(parse_pkt_line).collect();
    let expected_data = read_hex(&format!("{name}.out.hex"));

    let mut par_out_extradata = None;
    for tok in par_out_line.trim().strip_prefix("par_out").unwrap_or(par_out_line).split(' ') {
        if tok.is_empty() {
            continue;
        }
        let (k, v) = tok.split_once('=').expect("key=value");
        match k {
            "extradata" => par_out_extradata = Some(hex_to_bytes(v)),
            other => panic!("unknown par_out key {other}"),
        }
    }

    let mut bsf = make_filter(spec);
    let mut par = AVCodecParameters::new(input.codec_type, input.codec_id);
    par.extradata = input.extradata.clone();
    par.width = input.width;
    par.height = input.height;
    bsf.init(&par).expect("init");

    if let Some(expected) = par_out_extradata {
        assert_eq!(bsf.par_out_extradata(), expected.as_slice(), "{name}: par_out extradata");
    }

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
        // The filters never change these packet properties.
        assert_eq!(pkt.pts, packets[i].pts, "{name}: packet {i} pts copied");
        assert_eq!(pkt.dts, packets[i].dts, "{name}: packet {i} dts copied");
        assert_eq!(pkt.duration, packets[i].duration, "{name}: packet {i} duration copied");
        assert_eq!(pkt.flags, packets[i].flags, "{name}: packet {i} flags copied");
        assert_eq!(pkt.time_base, packets[i].time_base, "{name}: packet {i} time_base copied");
    }
    assert_eq!(off, expected_data.len(), "{name}: trailing expected data");
}

#[test]
fn bsf9_matches_oracle() {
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
    assert!(ran >= 16, "expected the full fixture matrix, ran {ran}");
}

/// `cbs_bsf_update_side_data`: the NEW_EXTRADATA side data is rewritten with
/// the same CBS path as the extradata and appended as a new side data entry.
/// For `vvc_metadata` the rewritten side data equals the `par_out` extradata
/// captured from the oracle (`vvc_md_pass`).
#[test]
fn vvc_metadata_rewrites_new_extradata_side_data() {
    use rustmpeg_bsf::AV_PKT_DATA_NEW_EXTRADATA;

    let input = load_input("vvc_annexb");
    let out_text = read_str("vvc_md_pass.out.meta");
    let par_out = hex_to_bytes(
        out_text
            .lines()
            .next()
            .unwrap()
            .split(' ')
            .find_map(|t| t.strip_prefix("extradata="))
            .unwrap(),
    );

    let mut bsf = H266MetadataBsf::new();
    let mut par = AVCodecParameters::new(input.codec_type, input.codec_id);
    par.extradata = Vec::new();
    bsf.init(&par).unwrap();

    let mut pkt = AVPacket::new(&input.data[..input.meta[0].size]);
    pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, input.extradata.clone()));
    let out = bsf.filter(&pkt).unwrap().unwrap();

    let new_side: Vec<&(i32, Vec<u8>)> = out
        .side_data
        .iter()
        .filter(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
        .collect();
    assert_eq!(new_side.len(), 2, "original + appended entry");
    assert_eq!(new_side[1].1, par_out, "rewritten side data");
}
