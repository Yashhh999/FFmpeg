//! Oracle tests for the `h264_metadata` bitstream filter in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/h264_metadata/` were produced at
//! development time with the system FFmpeg 9.1 and are fully embedded here:
//! the tests never invoke ffmpeg/ffprobe.
//!
//! Fixture layout:
//! * `<input>/in.meta` – first line: `codec_id=.. codec_type=..
//!   time_base=num/den extradata=<hex>`; then one `pkt size=.. pts=.. dts=..
//!   duration=.. flags=.. pos=..` line per input packet.
//! * `<input>/in.hex` – concatenated input packet payloads.
//! * `cases.txt` – one `name|input|options` line per case (`options` is the
//!   `h264_metadata` option string, `:` separated; values must not contain
//!   `:`; an empty string means no options).
//! * `<name>.out.meta` – one `pkt ...` line per expected output packet
//!   (timestamps/duration/flags copied from the input packet by the 1:1
//!   filter, sizes from the `-debug_ts` muxer log of the oracle run, side
//!   data after the filter).
//! * `<name>.out.hex` – concatenated expected output packet payloads.
//! * `<name>.par_out.hex` – expected `AVBSFContext.par_out.extradata` after
//!   `init` (captured from the oracle through a NUT remux).
//!
//! Timestamps are compared in the input time base; `pos` is parsed but not
//! compared (no FFmpeg CLI muxer exposes the packet position, as in
//! `oracle_bsf3.rs`). Display matrix side data is stored in native byte
//! order like C; the embedded fixture is little-endian (x86-64) and was
//! cross-checked against the C `av_display_rotation_set` /
//! `av_display_matrix_flip` math.
//!
//! Fixture matrix (input -> cases):
//! * `base` (x264 testsrc2 64x48) -> passthrough, aud_insert, sar,
//!   sar_custom, colour, chroma_loc, tick_rate, level, crop, overscan,
//!   zero_constraint, display_insert
//! * `base_aud` (same with AUD NAL units) -> aud_remove
//! * `hrd` (x264 CBR/HRD) -> level_auto
//! * `filler` (injected filler NAL + filler payload SEI) -> delete_filler
//! * `nosei` (SEI removed) -> sei_user_data
//! * `high444` (yuv444p) -> high444_sar
//! * `interlaced` -> interlaced_sar
//! * `baseline` -> baseline_level9 (constraint_set3 handling)
//! * `disp` (display orientation SEI inserted by the oracle) ->
//!   display_extract, display_remove
//! * `mp4` (avcC extradata, length-prefixed packets) -> mp4_passthrough
//! * combined options -> combo_sps (all SPS VUI/crop/level fields at once),
//!   combo_sei (AUD + user data + display orientation insertion),
//!   combo_delete (filler deletion + AUD insertion)

use rustmpeg_bsf::h264_metadata::H264MetadataBsf;
use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket, AVRational,
    error::{AV_NOPTS_VALUE, AVERROR_INVALIDDATA, averror},
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/h264_metadata");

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
        p.pos = m.pos;
        p.time_base = time_base;
        p.side_data = m.side.clone();
        out.push(p);
    }
    assert_eq!(off, data.len());
    out
}

/// Parse the `h264_metadata` option string into a configured filter.
fn make_filter(opts: &str) -> H264MetadataBsf {
    let mut bsf = H264MetadataBsf::new();
    for opt in opts.split(':').filter(|s| !s.is_empty()) {
        let (k, v) = opt.split_once('=').expect("option=value");
        let iv = || v.parse::<i32>().unwrap();
        let rv = || {
            let (n, d) = v.split_once('/').unwrap();
            AVRational::new(n.parse().unwrap(), d.parse().unwrap())
        };
        bsf = match k {
            "aud" => bsf.aud(match v {
                "pass" => 0,
                "insert" => 1,
                "remove" => 2,
                _ => panic!("aud"),
            }),
            "sample_aspect_ratio" => bsf.sample_aspect_ratio(rv()),
            "overscan_appropriate_flag" => bsf.overscan_appropriate_flag(iv()),
            "video_format" => bsf.video_format(iv()),
            "video_full_range_flag" => bsf.video_full_range_flag(iv()),
            "colour_primaries" => bsf.colour_primaries(iv()),
            "transfer_characteristics" => bsf.transfer_characteristics(iv()),
            "matrix_coefficients" => bsf.matrix_coefficients(iv()),
            "chroma_sample_loc_type" => bsf.chroma_sample_loc_type(iv()),
            "tick_rate" => bsf.tick_rate(rv()),
            "fixed_frame_rate_flag" => bsf.fixed_frame_rate_flag(iv()),
            "zero_new_constraint_set_flags" => bsf.zero_new_constraint_set_flags(iv()),
            "crop_left" => bsf.crop_left(iv()),
            "crop_right" => bsf.crop_right(iv()),
            "crop_top" => bsf.crop_top(iv()),
            "crop_bottom" => bsf.crop_bottom(iv()),
            "sei_user_data" => bsf.sei_user_data(v),
            "delete_filler" => bsf.delete_filler(iv()),
            "display_orientation" => bsf.display_orientation(match v {
                "pass" => 0,
                "insert" => 1,
                "remove" => 2,
                "extract" => 3,
                _ => panic!("display_orientation"),
            }),
            "rotate" => bsf.rotate(v.parse().unwrap()),
            "flip" => bsf.flip(iv()),
            "level" => bsf.level(match v {
                "auto" => -1,
                "unset" => -2,
                other => other.parse().unwrap(),
            }),
            other => panic!("unknown option {other}"),
        };
    }
    bsf
}

fn codec_par(input: &Input) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(input.codec_type, input.codec_id);
    par.extradata = input.extradata.clone();
    par
}

fn run(bsf: &mut H264MetadataBsf, input: &Input) -> Vec<AVPacket> {
    bsf.init(&codec_par(input)).expect("init");
    let mut out = Vec::new();
    for pkt in split_packets(&input.meta, &input.data, input.time_base) {
        if let Some(o) = bsf.filter(&pkt).expect("filter") {
            out.push(o);
        }
    }
    out
}

fn assert_case(name: &str, input: &Input, opts: &str) {
    let expected_meta: Vec<PktMeta> = read_root_str(&format!("{name}.out.meta"))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_pkt_line)
        .collect();
    let expected_data = read_root_hex(&format!("{name}.out.hex"));
    let expected_extradata = read_root_hex(&format!("{name}.par_out.hex"));

    let mut bsf = make_filter(opts);
    let out = run(&mut bsf, input);
    assert_eq!(
        bsf.extradata_out(),
        expected_extradata.as_slice(),
        "{name}: par_out extradata"
    );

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
        assert_eq!(pkt.side_data, m.side, "{name}: packet {i} side data");
    }
    assert_eq!(off, expected_data.len(), "{name}: trailing expected data");
}

#[test]
fn h264_metadata_matches_oracle() {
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
    assert!(ran >= 20, "expected the full fixture matrix, ran {ran}");
}

#[test]
fn h264_metadata_rejects_invalid_options() {
    let input = load_input("base");

    // Invalid "UUID+string": no '+' after the UUID.
    let mut bsf = H264MetadataBsf::new().sei_user_data("112233445566778899aabbccddeeff00");
    assert_eq!(bsf.init(&codec_par(&input)), Err(averror(22)));

    // crop_left must be a multiple of the 4:2:0 crop unit (2).
    let mut bsf = H264MetadataBsf::new().crop_left(3);
    assert_eq!(bsf.init(&codec_par(&input)), Err(averror(22)));

    // The filter is H.264 only.
    let mut bsf = H264MetadataBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 2); // AV_CODEC_ID_MPEG2VIDEO
    par.extradata = input.extradata.clone();
    assert_eq!(bsf.init(&par), Err(averror(22)));
}

#[test]
fn h264_metadata_new_extradata_side_data() {
    let input = load_input("mp4");
    let mut bsf = H264MetadataBsf::new();
    bsf.init(&codec_par(&input)).expect("init");
    let expected_extradata = bsf.extradata_out().to_vec();

    let packets = split_packets(&input.meta, &input.data, input.time_base);
    let mut first = packets[0].clone();
    first.side_data = vec![(1, input.extradata.clone())]; // AV_PKT_DATA_NEW_EXTRADATA
    let out = bsf.filter(&first).expect("filter").expect("packet");

    assert_eq!(
        out.side_data,
        vec![(1, expected_extradata)],
        "NEW_EXTRADATA is rewritten as Annex B extradata"
    );
    assert!(
        out.data().starts_with(&[0, 0, 0, 1]),
        "packets are assembled as Annex B"
    );
    let second = bsf.filter(&packets[1]).unwrap().unwrap();
    assert!(second.side_data.is_empty());
}

// Keep the INVALIDDATA import meaningful: the empty-packet error path.
#[test]
fn h264_metadata_rejects_empty_packet() {
    let input = load_input("base");
    let mut bsf = H264MetadataBsf::new();
    bsf.init(&codec_par(&input)).expect("init");
    let pkt = AVPacket::new(&[]);
    assert_eq!(bsf.filter(&pkt).err(), Some(AVERROR_INVALIDDATA));
}
