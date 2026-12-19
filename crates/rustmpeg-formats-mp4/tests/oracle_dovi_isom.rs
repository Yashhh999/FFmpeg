//! Oracle tests for the `dovi_isom.c` port (`FFmpeg` release/9.1) against the
//! system `FFmpeg` 9.1.
//!
//! Each `tests/dovi_isom/<case>.in.mp4` is a real 64x64 HEVC MP4 produced by
//! the system `ffmpeg` 9.1 with a `dvcC` box injected into the sample entry;
//! `<case>.expected` records the `ffprobe` DOVI side data and the 24-byte
//! payload the system `ffmpeg` wrote back after remuxing with
//! `ffmpeg -i <case>.in.mp4 -c copy -strict unofficial` (movenc then calls
//! the C `ff_isom_put_dvcc_dvvc`). `bad_s3` is the error case: a 3-byte
//! payload makes the C parser return `AVERROR_INVALIDDATA` and ffprobe fails
//! with "Invalid data found when processing input".

use std::collections::HashMap;
use std::path::PathBuf;

use rustmpeg_formats_mp4::dovi_isom::{
    AV_PKT_DATA_DOVI_CONF, DoviDecoderConfigurationRecord, ISOM_DVCC_DVVC_SIZE,
    ff_isom_parse_dvcc_dvvc, ff_isom_put_dvcc_dvvc, parse_dvcc_dvvc,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

const CASES: &[&str] = &[
    "p5_l9",
    "p7_dual_l4_c6_z1",
    "p8_l6",
    "p10_l6_c1_z3",
    "p12_l10_c2",
    "size4",
    "size5",
    "size9_tail_ignored",
];

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("dovi_isom")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> HashMap<String, String> {
    let text = String::from_utf8(fixture(name)).expect("utf8 expectation");
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (k, v) = l.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;

    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").expect("writing to a String cannot fail");
        s
    })
}

/// First `dvcC`/`dvvC`/`dvwC` box in an MP4: (fourcc, payload).
fn find_dovi_box(data: &[u8]) -> ([u8; 4], &[u8]) {
    let mut p = 4usize;
    while p + 4 <= data.len() {
        if matches!(&data[p..p + 4], b"dvcC" | b"dvvC" | b"dvwC") {
            let size = u32::from_be_bytes(data[p - 4..p].try_into().unwrap()) as usize;
            assert!(size >= 8 && p - 4 + size <= data.len(), "bad box size");
            let fourcc: [u8; 4] = data[p..p + 4].try_into().unwrap();
            return (fourcc, &data[p + 4..p - 4 + size]);
        }
        p += 1;
    }
    panic!("no dvcC/dvvC/dvwC box found");
}

fn field_u8(exp: &HashMap<String, String>, key: &str) -> u8 {
    exp.get(key)
        .unwrap_or_else(|| panic!("expectation misses {key}"))
        .parse()
        .unwrap()
}

fn assert_record(exp: &HashMap<String, String>, rec: &DoviDecoderConfigurationRecord) {
    assert_eq!(rec.dv_version_major, field_u8(exp, "dv_version_major"));
    assert_eq!(rec.dv_version_minor, field_u8(exp, "dv_version_minor"));
    assert_eq!(rec.dv_profile, field_u8(exp, "dv_profile"));
    assert_eq!(rec.dv_level, field_u8(exp, "dv_level"));
    assert_eq!(rec.rpu_present_flag, field_u8(exp, "rpu_present_flag"));
    assert_eq!(rec.el_present_flag, field_u8(exp, "el_present_flag"));
    assert_eq!(rec.bl_present_flag, field_u8(exp, "bl_present_flag"));
    assert_eq!(
        rec.dv_bl_signal_compatibility_id,
        field_u8(exp, "dv_bl_signal_compatibility_id")
    );
    assert_eq!(rec.dv_md_compression, field_u8(exp, "dv_md_compression"));
}

/// The nine-byte `AVDOVIDecoderConfigurationRecord` C image, assembled from
/// the expected (unpacked) fields.
fn expected_record_bytes(exp: &HashMap<String, String>) -> Vec<u8> {
    let rec = DoviDecoderConfigurationRecord {
        dv_version_major: field_u8(exp, "dv_version_major"),
        dv_version_minor: field_u8(exp, "dv_version_minor"),
        dv_profile: field_u8(exp, "dv_profile"),
        dv_level: field_u8(exp, "dv_level"),
        rpu_present_flag: field_u8(exp, "rpu_present_flag"),
        el_present_flag: field_u8(exp, "el_present_flag"),
        bl_present_flag: field_u8(exp, "bl_present_flag"),
        dv_bl_signal_compatibility_id: field_u8(exp, "dv_bl_signal_compatibility_id"),
        dv_md_compression: field_u8(exp, "dv_md_compression"),
    };
    rec.to_bytes().to_vec()
}

/// Parse every ffmpeg-produced box and re-serialise it byte-identically with
/// the payload the system ffmpeg 9.1 wrote back.
#[test]
fn parse_and_write_match_ffmpeg_oracle() {
    for case in CASES {
        let mp4 = fixture(&format!("{case}.in.mp4"));
        let exp = expected(&format!("{case}.expected"));
        let (box_in, payload_in) = find_dovi_box(&mp4);

        assert_eq!(String::from_utf8_lossy(&box_in), exp["box_in"], "{case}");
        assert_eq!(hex(payload_in), exp["payload_in"], "{case}");

        let rec = parse_dvcc_dvvc(payload_in).unwrap_or_else(|e| panic!("{case}: {e}"));
        assert_record(&exp, &rec);

        let mut out = [0u8; ISOM_DVCC_DVVC_SIZE];
        ff_isom_put_dvcc_dvvc(&mut out, &rec);
        assert_eq!(hex(&out), exp["payload_out"], "case {case}");

        // The written payload is exactly what the box carries: 24 bytes.
        assert_eq!(out.len(), 24);
    }
}

/// `av_packet_side_data_add()` semantics: replace an existing
/// `AV_PKT_DATA_DOVI_CONF` entry, keep other entries, append when absent.
#[test]
fn side_data_matches_av_packet_side_data_add() {
    let mp4 = fixture("p8_l6.in.mp4");
    let exp = expected("p8_l6.expected");
    let (_, payload) = find_dovi_box(&mp4);

    let mut sd = vec![(1i32, vec![0xaa]), (AV_PKT_DATA_DOVI_CONF, vec![0xbb])];
    ff_isom_parse_dvcc_dvvc(&mut sd, payload).unwrap();
    assert_eq!(sd.len(), 2);
    assert_eq!(sd[0], (1, vec![0xaa]));
    assert_eq!(sd[1].0, AV_PKT_DATA_DOVI_CONF);
    assert_eq!(sd[1].1, expected_record_bytes(&exp));

    let mut empty: Vec<(i32, Vec<u8>)> = Vec::new();
    ff_isom_parse_dvcc_dvvc(&mut empty, payload).unwrap();
    assert_eq!(empty.len(), 1);
    assert_eq!(empty[0].0, AV_PKT_DATA_DOVI_CONF);
    assert_eq!(empty[0].1, expected_record_bytes(&exp));
    assert_eq!(empty[0].1.len(), 9);
}

/// The 3-byte payload the C parser rejects (ffprobe: invalid data).
#[test]
fn invalid_payloads_match_ffmpeg_error() {
    let mp4 = fixture("bad_s3.in.mp4");
    let exp = expected("bad_s3.expected");
    let (_, payload) = find_dovi_box(&mp4);

    assert_eq!(hex(payload), exp["payload_in"]);
    assert_eq!(exp["error"], "invalid_data");
    assert_eq!(parse_dvcc_dvvc(payload), Err(AVERROR_INVALIDDATA));

    let mut sd = Vec::new();
    assert_eq!(
        ff_isom_parse_dvcc_dvvc(&mut sd, payload),
        Err(AVERROR_INVALIDDATA)
    );
    assert_eq!(sd, [] as [(i32, Vec<u8>); 0]);

    // size < 4 is rejected before any record is allocated.
    for n in 0..4 {
        assert_eq!(parse_dvcc_dvvc(&vec![0xffu8; n]), Err(AVERROR_INVALIDDATA));
    }
}

/// Reserved bits past the 38 meaningful bits are ignored on parse and
/// written as zero, exactly like the C code.
#[test]
fn reserved_bits_are_canonicalised() {
    let mut payload = [0xffu8; ISOM_DVCC_DVVC_SIZE];
    payload[0] = 1;
    payload[1] = 0;

    let rec = parse_dvcc_dvvc(&payload).unwrap();
    assert_eq!(rec.dv_profile, 0x7f);
    assert_eq!(rec.dv_level, 0x3f);
    assert_eq!(rec.rpu_present_flag, 1);
    assert_eq!(rec.el_present_flag, 1);
    assert_eq!(rec.bl_present_flag, 1);
    assert_eq!(rec.dv_bl_signal_compatibility_id, 0x0f);
    assert_eq!(rec.dv_md_compression, 0x03);

    let mut out = [0u8; ISOM_DVCC_DVVC_SIZE];
    ff_isom_put_dvcc_dvvc(&mut out, &rec);
    assert_eq!(&out[..4], &payload[..4]);
    // compatibility id 0xf and compression 3 survive; the rest of the byte
    // and all reserved bits are zero.
    assert_eq!(out[4], 0xfc);
    assert_eq!(&out[5..], &[0u8; ISOM_DVCC_DVVC_SIZE - 5]);
}
