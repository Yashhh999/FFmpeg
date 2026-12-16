//! Oracle tests for the `rustmpeg-bsf` bitstream filters.
//!
//! Fixtures under `tests/fixtures/<case>/` were produced with the system
//! FFmpeg 9.1 (dev-time only) and are fully embedded here: the tests never
//! invoke ffmpeg/ffprobe.
//!
//! Fixture layout:
//! * `in.bin`   – concatenated input packet payloads
//! * `in.meta`  – first line: `codec_id=.. codec_type=.. time_base=num/den
//!   extradata=<hex>`; then one `pkt size=.. pts=.. dts=.. duration=..
//!   flags=.. pos=.. [side=<type>:<hex>]` line per packet
//! * `out.bin`  – concatenated expected output packet payloads
//! * `out.meta` – one `pkt ...` line per expected output packet
//! * `par_out.bin` / `par_out.adler` – expected `AVBSFContext.par_out`
//!   extradata bytes and their Adler-32 as printed by the framecrc muxer
//!   (`#extradata` line), when the filter produces one.

use rustmpeg_bsf::{
    AacAdtsToAscBsf, ChompBsf, DumpExtradataBsf, H264Mp4ToAnnexBBsf, HevcMp4ToAnnexBBsf,
    Mjpeg2JpegBsf, NoiseBsf, NullBsf, DUMP_FREQ_ALL,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_MJPEG, AV_CODEC_ID_PCM_S16LE,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    av_adler32_update, error::AVERROR_INVALIDDATA, pkt_flag, AVPacket, AVRational,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const AV_NOPTS_VALUE: i64 = i64::MIN;

fn read(name: &str, file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {name}/{file}: {e}"))
}

fn read_opt(name: &str, file: &str) -> Option<Vec<u8>> {
    std::fs::read(format!("{FIXTURES}/{name}/{file}")).ok()
}

fn read_str(name: &str, file: &str) -> String {
    String::from_utf8(read(name, file)).expect("utf8 meta")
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

struct Fixture {
    codec_id: i32,
    codec_type: i32,
    time_base: AVRational,
    extradata: Vec<u8>,
    in_meta: Vec<PktMeta>,
    in_data: Vec<u8>,
    out_meta: Vec<PktMeta>,
    out_data: Vec<u8>,
    par_out: Option<Vec<u8>>,
    par_out_adler: Option<u32>,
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

fn hex_to_bytes(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0);
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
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
        in_meta: lines.filter(|l| !l.trim().is_empty()).map(parse_pkt_line).collect(),
        in_data: read(name, "in.bin"),
        out_meta,
        out_data: read(name, "out.bin"),
        par_out: read_opt(name, "par_out.bin"),
        par_out_adler: read_opt(name, "par_out.adler")
            .map(|v| u32::from_str_radix(String::from_utf8(v).unwrap().trim().trim_start_matches("0x"), 16).unwrap()),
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

/// Initialises `bsf` and feeds every fixture packet; panics on filter
/// errors (used by the cases whose oracle output is complete).
fn run<F: BitstreamFilter>(bsf: &mut F, f: &Fixture) -> Vec<AVPacket> {
    bsf.init(&codec_par(f)).expect("init");
    let mut out = Vec::new();
    for pkt in split_packets(&f.in_meta, &f.in_data, f.time_base) {
        if let Some(o) = bsf.filter(&pkt).expect("filter") {
            out.push(o);
        }
    }
    out
}

/// Byte-exact comparison of payloads, timing, flags and side data.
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
        assert_eq!(pkt.side_data, m.side, "packet {i} side data");
        assert_eq!(pkt.time_base, f.time_base, "packet {i} time base");
        if f.in_meta.len() == f.out_meta.len() {
            assert_eq!(pkt.pos, f.in_meta[i].pos, "packet {i} pos");
        }
    }
    assert_eq!(off, f.out_data.len(), "expected data fully consumed");
}

fn assert_par_out(f: &Fixture, actual: &[u8]) {
    let expected = f.par_out.as_deref().unwrap_or(&[]);
    assert_eq!(actual, expected, "par_out extradata bytes");
    if let Some(adler) = f.par_out_adler {
        assert_eq!(av_adler32_update(0, actual), adler, "par_out extradata adler32");
    }
}

// ---------------------------------------------------------------- null

#[test]
fn null_passes_packet_through() {
    let mut bsf = NullBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    bsf.init(&par).unwrap();
    let mut pkt = AVPacket::new(b"\x00\x00\x00\x01\x65\x88");
    pkt.pts = 7;
    pkt.dts = 5;
    pkt.duration = 2;
    pkt.flags = pkt_flag::KEY;
    pkt.pos = 42;
    pkt.side_data.push((1, vec![0xde, 0xad]));
    let out = bsf.filter(&pkt).unwrap().expect("packet passes through");
    assert_eq!(out.data(), pkt.data());
    assert_eq!(out.pts, 7);
    assert_eq!(out.dts, 5);
    assert_eq!(out.duration, 2);
    assert_eq!(out.flags, pkt_flag::KEY);
    assert_eq!(out.pos, 42);
    assert_eq!(out.side_data, vec![(1, vec![0xde, 0xad])]);
    assert_eq!(bsf.name(), "null");
}

// ---------------------------------------------------------------- chomp

#[test]
fn chomp_oracle() {
    let f = load("chomp_wav");
    let out = run(&mut ChompBsf::new(), &f);
    assert_output(&f, &out);
}

#[test]
fn chomp_edge_cases() {
    let mut bsf = ChompBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    bsf.init(&par).unwrap();
    // all zero -> empty packet, properties preserved
    let mut pkt = AVPacket::new(&[0, 0, 0, 0]);
    pkt.pts = 9;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.data(), b"");
    assert_eq!(out.pts, 9);
    // no trailing zero -> unchanged
    let out = bsf.filter(&AVPacket::new(&[1, 2, 0, 3])).unwrap().unwrap();
    assert_eq!(out.data(), &[1, 2, 0, 3]);
    // interior zeros kept
    let out = bsf.filter(&AVPacket::new(&[0, 5, 0, 0, 0])).unwrap().unwrap();
    assert_eq!(out.data(), &[0, 5]);
}

// ---------------------------------------------------------------- dump_extra

#[test]
fn dump_extra_oracle() {
    for (name, freq) in [
        ("dump_extra_keyframe", rustmpeg_bsf::DUMP_FREQ_KEYFRAME),
        ("dump_extra_all", DUMP_FREQ_ALL),
    ] {
        let f = load(name);
        let out = run(&mut DumpExtradataBsf::new(freq), &f);
        assert_output(&f, &out);
    }
}

#[test]
fn dump_extra_edge_cases() {
    // empty extradata -> pass-through
    let mut bsf = DumpExtradataBsf::keyframe();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    bsf.init(&par).unwrap();
    let pkt = AVPacket::new(b"abc");
    assert_eq!(bsf.filter(&pkt).unwrap().unwrap().data(), b"abc");

    // packet already starts with the extradata -> pass-through (memcmp guard)
    let mut bsf = DumpExtradataBsf::new(DUMP_FREQ_ALL);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = b"EX".to_vec();
    bsf.init(&par).unwrap();
    let mut pkt = AVPacket::new(b"EXdata");
    pkt.flags = pkt_flag::KEY;
    assert_eq!(bsf.filter(&pkt).unwrap().unwrap().data(), b"EXdata");

    // shorter than extradata -> prepended
    let out = bsf.filter(&AVPacket::new(b"E")).unwrap().unwrap();
    assert_eq!(out.data(), b"EXE");
}

// ---------------------------------------------------------------- mjpeg2jpeg

#[test]
fn mjpeg2jpeg_oracle() {
    let f = load("mjpeg_basic");
    let out = run(&mut Mjpeg2JpegBsf::new(), &f);
    assert_output(&f, &out);
}

#[test]
fn mjpeg2jpeg_errors() {
    let mut bsf = Mjpeg2JpegBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG);
    bsf.init(&par).unwrap();
    // truncated (< 12 bytes)
    assert_eq!(bsf.filter(&AVPacket::new(&[0xff, 0xd8, 0])).unwrap_err(), AVERROR_INVALIDDATA);
    // not MJPEG
    assert_eq!(bsf.filter(&AVPacket::new(&[0; 12])).unwrap_err(), AVERROR_INVALIDDATA);
    // APP0 segment longer than the packet
    let mut p = vec![0xff, 0xd8, 0xff, 0xe0, 0xff, 0xff];
    p.extend_from_slice(&[0; 8]);
    assert_eq!(bsf.filter(&AVPacket::new(&p)).unwrap_err(), AVERROR_INVALIDDATA);
    // wrong codec at init
    let mut bsf = Mjpeg2JpegBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}

// ---------------------------------------------------------------- h264

#[test]
fn h264_mp4toannexb_oracle() {
    for name in ["h264_basic", "h264_repeat", "h264_annexb", "h264_side_extradata"] {
        let f = load(name);
        let mut bsf = H264Mp4ToAnnexBBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_par_out(&f, bsf.extradata_out());
        assert_eq!(bsf.name(), "h264_mp4toannexb");
    }
}

#[test]
fn h264_mp4toannexb_flush_and_missing_ps() {
    let f = load("h264_basic");
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    let pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    // process one packet so the IDR state advances, then flush
    let _ = bsf.filter(&pkts[0]).unwrap();
    bsf.flush();
    // after flush the state is as freshly initialised: the first packet
    // produces the same output as the very first run.
    let again = bsf.filter(&pkts[0]).unwrap().unwrap();
    assert_eq!(again.data().len(), f.out_meta[0].size);
}

#[test]
fn h264_mp4toannexb_avcc_without_sps_or_pps() {
    // avcC with zero SPS and one PPS: pps_offset stays 0 -> no SPS stored,
    // the output extradata is just the PPS with its start code.
    let pps = [0x68u8, 0xCE, 0x3C, 0x80];
    let mut extra = vec![1, 0x42, 0x00, 0x0a, 0xff, 0x00, 0x01, 0x00, pps.len() as u8];
    extra.extend_from_slice(&pps);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = extra;
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&par).unwrap();
    let mut expected = vec![0, 0, 0, 1];
    expected.extend_from_slice(&pps);
    assert_eq!(bsf.extradata_out(), &expected);

    // avcC with one SPS and zero PPS: pps_offset == total_size -> no PPS.
    let sps = [0x67u8, 0x42, 0x00, 0x0a, 0xAA];
    let mut extra = vec![1, 0x42, 0x00, 0x0a, 0xff, 0xe1, 0x00, sps.len() as u8];
    extra.extend_from_slice(&sps);
    extra.push(0x00);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = extra;
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&par).unwrap();
    let mut expected = vec![0, 0, 0, 1];
    expected.extend_from_slice(&sps);
    assert_eq!(bsf.extradata_out(), &expected);
}

#[test]
fn h264_mp4toannexb_errors() {
    // extradata too short for avcC
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = vec![0; 6];
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // truncated avcC: one SPS declared but no payload
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = vec![1, 0x64, 0, 0x0a, 0xff, 0xe1, 0x00];
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // valid extradata, truncated packet length prefix
    let f = load("h264_basic");
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    let mut pkt = AVPacket::new(&[0x00, 0x00, 0x00, 0x10, 0x65, 0x88]);
    pkt.flags = pkt_flag::KEY;
    assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_INVALIDDATA);

    // wrong codec at init
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}

#[test]
fn h264_non_avcc_side_extradata_is_preserved() {
    // Side data whose first byte is not 1 is left alone (and the packet is
    // passed through unchanged).
    let f = load("h264_basic");
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    let mut pkt = AVPacket::new(&[0, 0, 0, 2, 0x65, 0x88]);
    pkt.side_data.push((1, vec![0, 0xaa]));
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.side_data, vec![(1, vec![0, 0xaa])]);
}

#[test]
fn h264_mp4toannexb_length_size_variants() {
    // avcC with length_size 1..4 and a single SPS; the payload is one NAL.
    for ls in 1..=4u8 {
        let sps = [0x67u8, 0x42, 0x00, 0x0a, 0xAA];
        let mut extra = vec![1, 0x42, 0x00, 0x0a, 0xfc | (ls - 1), 0xe1, 0x00, sps.len() as u8];
        extra.extend_from_slice(&sps);
        extra.extend_from_slice(&[0x00]); // no PPS
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        par.extradata = extra;
        let mut bsf = H264Mp4ToAnnexBBsf::new();
        bsf.init(&par).unwrap();

        let nal = [0x65u8, 0x88, 0x84];
        let mut payload = (nal.len() as u32).to_be_bytes()[4 - ls as usize..].to_vec();
        payload.extend_from_slice(&nal);
        let mut pkt = AVPacket::new(&payload);
        pkt.flags = pkt_flag::KEY;
        let out = bsf.filter(&pkt).unwrap().unwrap();
        // SPS prepended (4-byte start code) then the IDR: since the output
        // is no longer empty, the in-band NAL gets a 3-byte start code
        // (count_or_copy: `ps == PS_IN_BAND || *out_size == 0` -> 4 else 3).
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(&sps);
        expected.extend_from_slice(&[0, 0, 1]);
        expected.extend_from_slice(&nal);
        assert_eq!(out.data(), &expected, "length_size {ls}");
    }
}

#[test]
fn h264_mp4toannexb_inband_ps_branches() {
    let sps = [0x67u8, 0x42, 0x00, 0x0a, 0xAA];
    let pps = [0x68u8, 0xCE, 0x3C, 0x80];
    let avcc = |sps: &[u8], pps: &[u8]| {
        let mut e = vec![1, 0x42, 0x00, 0x0a, 0xff, 0xe1, 0x00, sps.len() as u8];
        e.extend_from_slice(sps);
        e.push(1);
        e.push(0x00);
        e.push(pps.len() as u8);
        e.extend_from_slice(pps);
        e
    };

    // PPS in-band before any SPS: the stored AVCC SPS is prepended to it.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = avcc(&sps, &pps);
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&par).unwrap();
    let mut pkt = AVPacket::new(&[0, 0, 0, 2, 0x68, 0xCE]);
    pkt.flags = pkt_flag::KEY;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    let mut expected = vec![0, 0, 0, 1];
    expected.extend_from_slice(&sps);
    expected.extend_from_slice(&[0, 0, 0, 1]); // in-band PPS
    expected.extend_from_slice(&[0x68, 0xCE]);
    assert_eq!(out.data(), &expected);

    // In-band SPS then IDR without PPS: the stored PPS is inserted before
    // the IDR (new_idr && sps_seen && !pps_seen branch).
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&par).unwrap();
    let mut payload = vec![0, 0, 0, sps.len() as u8];
    payload.extend_from_slice(&sps);
    payload.extend_from_slice(&[0, 0, 0, 2, 0x65, 0x88]);
    let mut pkt = AVPacket::new(&payload);
    pkt.flags = pkt_flag::KEY;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    let mut expected = vec![0, 0, 0, 1]; // in-band SPS: 4-byte start code
    expected.extend_from_slice(&sps);
    expected.extend_from_slice(&[0, 0, 0, 1]); // out-of-band PPS
    expected.extend_from_slice(&pps);
    expected.extend_from_slice(&[0, 0, 1, 0x65, 0x88]); // IDR: 3-byte start code
    assert_eq!(out.data(), &expected);

    // Buffering-period SEI with no SPS/PPS seen yet: both are prepended.
    let mut bsf = H264Mp4ToAnnexBBsf::new();
    bsf.init(&par).unwrap();
    let mut pkt = AVPacket::new(&[0, 0, 0, 3, 0x06, 0x00, 0x80]);
    pkt.flags = pkt_flag::KEY;
    let out = bsf.filter(&pkt).unwrap().unwrap();
    let mut expected = vec![0, 0, 0, 1];
    expected.extend_from_slice(&sps);
    expected.extend_from_slice(&[0, 0, 0, 1]);
    expected.extend_from_slice(&pps);
    expected.extend_from_slice(&[0, 0, 1, 0x06, 0x00, 0x80]);
    assert_eq!(out.data(), &expected);
}

// ---------------------------------------------------------------- hevc

#[test]
fn hevc_mp4toannexb_oracle() {
    for name in ["hevc_basic", "hevc_repeat", "hevc_annexb", "hevc_side_extradata"] {
        let f = load(name);
        let mut bsf = HevcMp4ToAnnexBBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_par_out(&f, bsf.extradata_out());
        assert_eq!(bsf.name(), "hevc_mp4toannexb");
    }
}

#[test]
fn hevc_mp4toannexb_errors() {
    // invalid NAL type in an hvcC array
    let mut bsf = HevcMp4ToAnnexBBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    let mut extra = vec![0u8; 23];
    extra[0] = 1;
    extra[21] = 0x01; // length_size_minus_one = 0
    extra[22] = 1; // num_of_arrays
    extra.extend_from_slice(&[0x00, 0x00, 0x01]); // type 0 (invalid), count 1
    par.extradata = extra;
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // truncated NAL length in array
    let mut bsf = HevcMp4ToAnnexBBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    let mut extra = vec![0u8; 23];
    extra[0] = 1;
    extra[21] = 0x01;
    extra[22] = 1;
    extra.extend_from_slice(&[0x20, 0x00, 0x01, 0x00, 0x02]); // VPS, count 1, len 2, no bytes
    par.extradata = extra;
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // NAL length smaller than 2 is rejected by the hvcC validator
    let mut bsf = HevcMp4ToAnnexBBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    let mut extra = vec![0u8; 23];
    extra[0] = 1;
    extra[21] = 0x01;
    extra[22] = 1;
    extra.extend_from_slice(&[0x20, 0x00, 0x01, 0x00, 0x01, 0x40]); // VPS, count 1, len 1
    par.extradata = extra;
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // valid extradata, truncated packet
    let f = load("hevc_basic");
    let mut bsf = HevcMp4ToAnnexBBsf::new();
    bsf.init(&codec_par(&f)).unwrap();
    let mut pkt = AVPacket::new(&[0x00, 0x00, 0x00, 0x05, 0x26, 0x01]);
    pkt.flags = pkt_flag::KEY;
    assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn hevc_mp4toannexb_empty_arrays() {
    // hvcC without any array: valid, but no parameter sets are produced.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    let mut extra = vec![0u8; 23];
    extra[0] = 1;
    extra[21] = 0x01;
    extra[22] = 0;
    par.extradata = extra;
    let mut bsf = HevcMp4ToAnnexBBsf::new();
    bsf.init(&par).unwrap();
    assert_eq!(bsf.extradata_out(), b"");
}

// ---------------------------------------------------------------- aac

#[test]
fn aac_adtstoasc_oracle() {
    for name in ["aac_basic", "aac_crc", "aac_pce"] {
        let f = load(name);
        let mut bsf = AacAdtsToAscBsf::new();
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
        assert_eq!(bsf.name(), "aac_adtstoasc");
    }
}

#[test]
fn aac_adtstoasc_with_extradata() {
    // par_in already carries an AudioSpecificConfig: non-ADTS packets pass
    // through untouched, ADTS packets are still converted (and the first one
    // gets the NEW_EXTRADATA side data).
    let f = load("aac_basic");
    let mut bsf = AacAdtsToAscBsf::new();
    let mut par = codec_par(&f);
    par.extradata = vec![0x12, 0x08];
    bsf.init(&par).unwrap();

    let pkts = split_packets(&f.in_meta, &f.in_data, f.time_base);
    let mut raw = AVPacket::new(b"\x12\x08not adts");
    raw.pts = 3;
    let out = bsf.filter(&raw).unwrap().unwrap();
    assert_eq!(out.data(), b"\x12\x08not adts");
    assert_eq!(out.pts, 3);

    let mut first = pkts[0].clone();
    first.side_data.push((2, vec![9, 9]));
    let out = bsf.filter(&first).unwrap().unwrap();
    assert_eq!(out.data().len(), f.out_meta[0].size);
    // pre-existing side data is preserved; NEW_EXTRADATA is appended
    assert_eq!(out.side_data[0], (2, vec![9, 9]));
    assert_eq!(out.side_data[1], f.out_meta[0].side[0]);
}

#[test]
fn aac_adtstoasc_errors() {
    let mut bsf = AacAdtsToAscBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
    bsf.init(&par).unwrap();

    // shorter than the 7-byte ADTS header
    assert_eq!(bsf.filter(&AVPacket::new(&[0xff; 6])).unwrap_err(), AVERROR_INVALIDDATA);
    // bad sync word
    assert_eq!(bsf.filter(&AVPacket::new(&[0; 16])).unwrap_err(), AVERROR_INVALIDDATA);

    // multiple raw data blocks with CRC -> PATCHWELCOME
    let hdr = adts_header(0, 1, 7, 1);
    assert_eq!(bsf.filter(&AVPacket::new(&hdr)).unwrap_err(), rustmpeg_util::error::AVERROR_PATCHWELCOME);

    // header-only packet: after stripping 7 bytes nothing is left
    let hdr = adts_header(1, 1, 7, 0);
    assert_eq!(bsf.filter(&AVPacket::new(&hdr)).unwrap_err(), AVERROR_INVALIDDATA);

    // chan_config 0 but the payload does not start with a PCE -> PATCHWELCOME
    let mut bsf = AacAdtsToAscBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
    bsf.init(&par).unwrap();
    let mut frame = adts_header(1, 0, 12, 0).to_vec();
    frame.extend_from_slice(&[0x00; 5]);
    assert_eq!(
        bsf.filter(&AVPacket::new(&frame)).unwrap_err(),
        rustmpeg_util::error::AVERROR_PATCHWELCOME
    );

    // invalid AudioSpecificConfig extradata at init (chan_config 15)
    let mut bsf = AacAdtsToAscBsf::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
    par.extradata = vec![0x12, 0xf8];
    assert_eq!(bsf.init(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // wrong codec at init
    let mut bsf = AacAdtsToAscBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}

/// Builds a 7-byte ADTS header: `prot_absent`, `chan`, `frame_len`, `rdb`.
fn adts_header(prot_absent: u32, chan: u32, frame_len: u32, rdb: u32) -> [u8; 7] {
    let v: u64 = (0xFFFu64 << 44)
        | (0 << 43) // MPEG-4
        | (0 << 41) // layer
        | ((prot_absent as u64) << 40)
        | (1 << 38) // AAC-LC
        | (4 << 34) // 44100
        | (0 << 33) // private
        | ((chan as u64) << 30)
        | (0 << 29)
        | (0 << 28)
        | (0 << 27)
        | (0 << 26)
        | ((frame_len as u64) << 13)
        | (0x7FF << 2)
        | (rdb as u64);
    let b = v.to_be_bytes();
    [b[1], b[2], b[3], b[4], b[5], b[6], b[7]]
}

#[test]
fn aac_adtstoasc_multiple_rdb_without_crc_is_accepted() {
    // rdb=1 with protection_absent=1 is allowed (no CRC case).
    let mut bsf = AacAdtsToAscBsf::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
    bsf.init(&par).unwrap();
    let mut frame = adts_header(1, 1, 12, 1).to_vec();
    frame.extend_from_slice(&[0xAA; 5]);
    let out = bsf.filter(&AVPacket::new(&frame)).unwrap().unwrap();
    assert_eq!(out.data(), &[0xAA; 5]);
    assert_eq!(out.side_data[0].0, 1);
    assert_eq!(out.side_data[0].1, vec![0x12, 0x08]);
}

// ---------------------------------------------------------------- noise

#[test]
fn noise_oracle() {
    let cases: [(&str, NoiseBsf); 8] = [
        ("noise_amount5", NoiseBsf::new().amount("5")),
        ("noise_default", NoiseBsf::new()),
        ("noise_expr", NoiseBsf::new().amount("mod(n,5)+2")),
        ("noise_dropamount", NoiseBsf::new().dropamount(3)),
        ("noise_drop_expr", NoiseBsf::new().drop("n")),
        ("noise_neg_amount", NoiseBsf::new().amount("-2")),
        ("noise_neg_drop", NoiseBsf::new().drop("-3")),
        ("noise_random", NoiseBsf::new().amount("st(0,random(0))*10")),
    ];
    for (name, mut bsf) in cases {
        let f = load(name);
        bsf.set_time_base(f.time_base);
        let out = run(&mut bsf, &f);
        assert_output(&f, &out);
    }
}

#[test]
fn noise_options_and_state() {
    // amount=5: deterministic state accumulation, no drops.
    let f = load("noise_amount5");
    let mut bsf = NoiseBsf::new().amount("5");
    let out = run(&mut bsf, &f);
    assert_output(&f, &out);
    assert!(bsf.state() != 0);

    // dropamount=3 drops every third packet (state is 0 at the start).
    let f = load("noise_dropamount");
    let mut bsf = NoiseBsf::new().dropamount(3);
    let out = run(&mut bsf, &f);
    assert_output(&f, &out);
    assert!(out.len() < f.in_meta.len());

    // invalid expression -> AVERROR(EINVAL)
    let mut bsf = NoiseBsf::new().amount("(");
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    assert_eq!(bsf.init(&par).unwrap_err(), -22);

    // empty amount string is a parse error -> AVERROR(EINVAL)
    let mut bsf = NoiseBsf::new().amount("");
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}

#[test]
fn noise_time_base_and_nopts() {
    // `tb` and `nopts` variables are visible to the expression.
    let mut bsf = NoiseBsf::new().amount("tb*1000+nopts/1e18");
    bsf.set_time_base(AVRational::new(1, 25));
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    bsf.init(&par).unwrap();
    let mut pkt = AVPacket::new(&[0u8; 8]);
    pkt.pts = i64::MIN;
    pkt.dts = i64::MIN;
    // amount = 40 + (-9.22...) -> 30 (int cast); just ensure no panic and output.
    let out = bsf.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.data().len(), 8);
}
