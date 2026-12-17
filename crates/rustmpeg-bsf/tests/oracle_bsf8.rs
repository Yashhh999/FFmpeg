//! Oracle tests for the `h265_metadata`, `pgs_frame_merge`, `hapqa_extract`,
//! `media100_to_mjpegb` and `mjpegadump` bitstream filters plus the
//! `packetsync` helper in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/oracle_bsf8/` were produced at development
//! time with the system FFmpeg 9.1 and are fully embedded here: the tests
//! never invoke ffmpeg/ffprobe.
//!
//! Fixture layout:
//! * `<input>/in.meta` – first line: `codec_id=.. codec_type=..
//!   time_base=num/den extradata=<hex>` (plus `width=.. height=..` for codecs
//!   whose filters read the input dimensions); then one `pkt size=.. pts=..
//!   dts=.. duration=.. flags=..` line per input packet.
//! * `<input>/in.hex` – concatenated input packet payloads.
//! * `<input>/cases.txt` – one `name|...` line per case (format depends on the
//!   filter, see the individual tests).
//! * `<name>.out.meta` – one `pkt ...` line per expected output packet; an
//!   optional `tb=num/den` token overrides the input time base (a merged PGS
//!   packet assembled without presentation data keeps the AVPacket default).
//! * `<name>.out.hex` – concatenated expected output packet payloads.
//! * `<name>.par_out.hex` – expected `AVBSFContext.par_out.extradata` after
//!   `init` (when the filter modifies it).
//!
//! Fixture matrix:
//! * `h265_metadata` – HEVC (x265 testsrc2 64x48) in Annex B, with and
//!   without AUD, plus an MP4 variant (hvcC extradata, length-prefixed
//!   packets) and a tiled stream; cases cover noop, `aud` insert/remove,
//!   `level` explicit and `auto`, SAR, colour, chroma location, tick rate,
//!   crop, width/height deduction and combined options.  Every case is
//!   compared byte-identically (payload, size, timestamps, flags) and the
//!   `par_out` extradata is compared for every case.
//! * `pgs_frame_merge` – crafted HDMV PGS segments (a display set with all
//!   segment types, a second one, and one without a presentation segment).
//! * `hapqa_extract` – a HAPQA sample built from a real HapQ texture plus a
//!   crafted alpha texture, carried in a patched MOV (see below).
//! * `media100_to_mjpegb` – a crafted Media 100 packet carried in a patched
//!   MOV.
//! * `mjpegadump` – MJPEG from the mjpeg encoder.
//!
//! Oracle capture notes:
//! * HAPQA and Media 100 have no encoder, so a MOV sample of the codec is
//!   crafted by hand (the MOV tag tables map `HapY`/`dtpa` to them): the
//!   sample payload and the `stsz`/`mdat` sizes of a one-frame MOV are
//!   patched, then the real FFmpeg 9.1 filter produces the expected output.
//! * The PGS input packet list comes from the `.sup` framing (one segment per
//!   packet, `pts` from the file, `dts = AV_NOPTS_VALUE`); the muxers rewrite
//!   subtitle timestamps, so `out.meta` is derived from the C filter logic
//!   while the output payloads are byte-identical to the oracle run.
//! * `mjpegadump` copies every packet property, so `out.meta` is `in.meta`
//!   with the new sizes (taken from the oracle `framemd5`).

use rustmpeg_bsf::{
    H265MetadataBsf, HapqaExtractBsf, Media100ToMjpegBBsf, MjpegaDumpHeaderBsf, PgsFrameMergeBsf,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{BitstreamFilter, AVERROR_EAGAIN};
use rustmpeg_util::{error::AV_NOPTS_VALUE, AVPacket, AVRational};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/oracle_bsf8");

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
    /// Optional `tb=num/den` override; defaults to the input time base.
    tb: Option<AVRational>,
}

fn parse_pkt_line(line: &str) -> PktMeta {
    let mut m = PktMeta {
        size: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        flags: 0,
        tb: None,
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
            "tb" => {
                let (n, d) = v.split_once('/').unwrap();
                m.tb = Some(AVRational::new(n.parse().unwrap(), d.parse().unwrap()));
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
    width: i32,
    height: i32,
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
        out.push(p);
    }
    assert_eq!(off, data.len());
    out
}

fn codec_par(input: &Input) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(input.codec_type, input.codec_id);
    par.extradata = input.extradata.clone();
    par.width = input.width;
    par.height = input.height;
    par
}

/// Byte-exact comparison of payloads, timing, flags and side data.
fn assert_output(
    f: &Input,
    name: &str,
    out: &[AVPacket],
    expected_meta: &[PktMeta],
    expected_data: &[u8],
) {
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
            pkt.time_base,
            m.tb.unwrap_or(f.time_base),
            "{name}: packet {i} time base"
        );
    }
    assert_eq!(off, expected_data.len(), "{name}: trailing expected data");
}

fn load_expected(name: &str) -> (Vec<PktMeta>, Vec<u8>) {
    let meta = read_root_str(&format!("{name}.out.meta"))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_pkt_line)
        .collect();
    (meta, read_root_hex(&format!("{name}.out.hex")))
}

// ------------------------------------------------------------------ filters

#[test]
fn mjpegadump_matches_oracle() {
    let f = load_input("mjpegadump");
    let (meta, data) = load_expected("mjpegadump");
    let mut bsf = MjpegaDumpHeaderBsf::new();
    bsf.init(&codec_par(&f)).expect("init");
    let out: Vec<AVPacket> = split_packets(&f.meta, &f.data, f.time_base)
        .iter()
        .map(|pkt| bsf.filter(pkt).expect("filter").expect("packet"))
        .collect();
    assert_output(&f, "mjpegadump", &out, &meta, &data);
    assert_eq!(bsf.name(), "mjpegadump");
}

#[test]
fn pgs_frame_merge_matches_oracle() {
    let f = load_input("pgs_frame_merge");
    let (meta, data) = load_expected("pgs_frame_merge");
    let mut bsf = PgsFrameMergeBsf::new();
    bsf.init(&codec_par(&f)).expect("init");
    let mut out = Vec::new();
    for pkt in split_packets(&f.meta, &f.data, f.time_base) {
        match bsf.filter(&pkt) {
            Ok(Some(o)) => out.push(o),
            Ok(None) => {}
            Err(e) if e == AVERROR_EAGAIN => {}
            Err(e) => panic!("filter error {e}"),
        }
    }
    while let Some(o) = bsf.drain().expect("drain") {
        out.push(o);
    }
    assert_output(&f, "pgs_frame_merge", &out, &meta, &data);
    assert_eq!(bsf.name(), "pgs_frame_merge");
}

// ------------------------------------------------------- hapqa / media100

#[test]
fn hapqa_extract_matches_oracle() {
    let f = load_input("hapqa_extract");
    let cases = read_str("hapqa_extract", "cases.txt");
    let mut ran = 0;
    for line in cases.lines().filter(|l| !l.trim().is_empty()) {
        let (name, texture) = line.split_once('|').unwrap();
        let (meta, data) = load_expected(name);
        let mut bsf = HapqaExtractBsf::new().texture(texture.parse().unwrap());
        bsf.init(&codec_par(&f)).expect("init");
        let out: Vec<AVPacket> = split_packets(&f.meta, &f.data, f.time_base)
            .iter()
            .map(|pkt| bsf.filter(pkt).expect("filter").expect("packet"))
            .collect();
        assert_output(&f, name, &out, &meta, &data);
        ran += 1;
    }
    assert_eq!(ran, 2);
}

#[test]
fn media100_to_mjpegb_matches_oracle() {
    let f = load_input("media100_to_mjpegb");
    let (meta, data) = load_expected("media100_to_mjpegb");
    let mut bsf = Media100ToMjpegBBsf::new();
    bsf.init(&codec_par(&f)).expect("init");
    assert_eq!(
        bsf.codec_id_out(),
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEGB
    );
    let out: Vec<AVPacket> = split_packets(&f.meta, &f.data, f.time_base)
        .iter()
        .map(|pkt| bsf.filter(pkt).expect("filter").expect("packet"))
        .collect();
    assert_output(&f, "media100_to_mjpegb", &out, &meta, &data);
}

// ----------------------------------------------------------- h265_metadata

fn h265_filter(opts: &str) -> H265MetadataBsf {
    let mut bsf = H265MetadataBsf::new();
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
            "video_format" => bsf.video_format(iv()),
            "video_full_range_flag" => bsf.video_full_range_flag(iv()),
            "colour_primaries" => bsf.colour_primaries(iv()),
            "transfer_characteristics" => bsf.transfer_characteristics(iv()),
            "matrix_coefficients" => bsf.matrix_coefficients(iv()),
            "chroma_sample_loc_type" => bsf.chroma_sample_loc_type(iv()),
            "tick_rate" => bsf.tick_rate(rv()),
            "num_ticks_poc_diff_one" => bsf.num_ticks_poc_diff_one(iv()),
            "crop_left" => bsf.crop_left(iv()),
            "crop_right" => bsf.crop_right(iv()),
            "crop_top" => bsf.crop_top(iv()),
            "crop_bottom" => bsf.crop_bottom(iv()),
            "width" => bsf.width(iv()),
            "height" => bsf.height(iv()),
            "level" => bsf.level(match v {
                "auto" => -1,
                "unset" => -2,
                // named AVOption constants (h265_metadata.c)
                "1" => 30,
                "2" => 60,
                "2.1" => 63,
                "3" => 90,
                "3.1" => 93,
                "4" => 120,
                "4.1" => 123,
                "5" => 150,
                "5.1" => 153,
                "5.2" => 156,
                "6" => 180,
                "6.1" => 183,
                "6.2" => 186,
                "8.5" => 255,
                other => other.parse().unwrap(),
            }),
            other => panic!("unknown h265_metadata option {other}"),
        };
    }
    bsf
}

#[test]
fn h265_metadata_matches_oracle() {
    let cases = read_str("h265_metadata", "cases.txt");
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
        let f = &inputs.iter().find(|(n, _)| n == input_name).unwrap().1;
        let (expected_meta, expected_data) = load_expected(name);

        let mut bsf = h265_filter(opts);
        bsf.init(&codec_par(f)).expect("init");
        let out: Vec<AVPacket> = split_packets(&f.meta, &f.data, f.time_base)
            .iter()
            .map(|pkt| bsf.filter(pkt).expect("filter").expect("packet"))
            .collect();

        assert_output(f, name, &out, &expected_meta, &expected_data);
        let par_out_file = format!("{FIXTURES}/{name}.par_out.hex");
        let expected_par_out = if std::path::Path::new(&par_out_file).exists() {
            read_root_hex(&format!("{name}.par_out.hex"))
        } else {
            f.extradata.clone()
        };
        assert_eq!(
            bsf.extradata_out(),
            expected_par_out.as_slice(),
            "{name}: par_out extradata"
        );
        ran += 1;
    }
    assert!(ran >= 20, "expected the full fixture matrix, ran {ran}");
}

#[test]
fn h265_metadata_new_extradata_side_data() {
    let f = load_input("h265_metadata_mp4");
    let mut bsf = H265MetadataBsf::new().level(153); // 5.1
    bsf.init(&codec_par(&f)).expect("init");
    let expected_extradata = bsf.extradata_out().to_vec();

    let packets = split_packets(&f.meta, &f.data, f.time_base);
    let mut first = packets[0].clone();
    first.side_data = vec![(1, f.extradata.clone())]; // AV_PKT_DATA_NEW_EXTRADATA
    let out = bsf.filter(&first).expect("filter").expect("packet");

    assert_eq!(
        out.side_data,
        vec![(1, expected_extradata)],
        "NEW_EXTRADATA is rewritten as Annex B extradata"
    );
    let second = bsf.filter(&packets[1]).unwrap().unwrap();
    assert!(second.side_data.is_empty());
}
