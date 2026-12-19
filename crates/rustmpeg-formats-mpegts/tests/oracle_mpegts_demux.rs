//! Differential tests for the MPEG-TS demuxer against FFmpeg 9.1.
//!
//! Fixtures in `tests/demux/` are transport streams produced by the system
//! FFmpeg 9.1 (`ffmpeg -version` -> gyan.dev 9.1-full_build) together with the
//! oracle expectations captured by `tests/demux/generate.ps1`:
//!
//! - `<base>.streams.txt` - `index|codec_name|codec_type|id|time_base|
//!   codec_tag_string|language|dispositions` from `ffprobe -analyzeduration 0
//!   -probesize 32 -show_streams` (no parser/decoder runs, so the codec ids are
//!   exactly the ones `mpegts.c` assigns).
//! - `<base>.programs.txt` - `program_id|pmt_pid|pcr_pid|service_name|
//!   service_provider|stream_indices` from `ffprobe -show_programs`.
//! - `<base>.packets.txt` - `stream|pts|dts|size|pos|flags|md5` for every
//!   packet ffprobe returns (`-show_packets -show_data_hash md5`), i.e. after
//!   the `AVSTREAM_PARSE_FULL` parser stage.
//!
//! Fixture matrix: mpeg2/mp2 (+language descriptor), h264/aac, hevc, ac3,
//! multi-stream (mpeg2 + mp2 + ac3) and M2TS (192-byte packets).
//!
//! The packet comparison is per stream: FFmpeg's parsers add a
//! one-frame delay to some streams, so the cross-stream interleaving of
//! `ffprobe -show_packets` differs from the raw PES order. Within each stream
//! every field (size, PTS, DTS, position, flags, payload MD5) must match.
//!
//! Documented limits (also covered by unit tests in `src/demux/`):
//! - MPEG-audio codec id refinement done by `mpegaudio_parser`
//!   (`avctx->codec_id`), timestamp interpolation for frames without PTS and
//!   the exact parser reordering delay are parser-stage behaviour outside
//!   `mpegts.c` and are not compared here (the raw codec id is).
//! - DVB string conversion (iconv) and MPEG-4 SL decoder-config extradata are
//!   not ported (see `demux` module docs).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mpegts::{MpegTsDemuxer, MpegTsMuxer, MpegTsRawDemuxer};
use rustmpeg_util::{av_md5_digest, pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF};

const CASES: &[&str] = &[
    "mpeg2_mp2.ts",
    "h264_aac.ts",
    "hevc_only.ts",
    "ac3_only.ts",
    "multi_stream.ts",
    "mpeg2_ac3.m2ts",
    "raw_pcr.ts",
];

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/demux")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn expectation(name: &str) -> Vec<String> {
    let p = fixture_dir().join(name);
    let text = std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("read expectation {}: {e}", p.display()));
    text.lines().map(str::to_string).collect()
}

/// Demux a transport stream completely.
fn demux_all(data: &[u8]) -> (AVFormatContext, MpegTsDemuxer, Vec<AVPacket>) {
    let mut demux = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("fixture.ts");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    (ctx, demux, pkts)
}

// ---------------------------------------------------------------------------
// Field formatting (must match ffprobe's textual representation)
// ---------------------------------------------------------------------------

fn codec_name(codec_id: i32) -> &'static str {
    match codec_id {
        AV_CODEC_ID_MPEG2VIDEO => "mpeg2video",
        AV_CODEC_ID_MPEG1VIDEO => "mpeg1video",
        AV_CODEC_ID_MP3 => "mp3",
        AV_CODEC_ID_MP2 => "mp2",
        AV_CODEC_ID_AAC => "aac",
        AV_CODEC_ID_AAC_LATM => "latm",
        AV_CODEC_ID_AC3 => "ac3",
        AV_CODEC_ID_EAC3 => "eac3",
        AV_CODEC_ID_AC4 => "ac4",
        AV_CODEC_ID_DTS => "dts",
        AV_CODEC_ID_TRUEHD => "truehd",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_H264 => "h264",
        AV_CODEC_ID_HEVC => "hevc",
        AV_CODEC_ID_VVC => "vvc",
        AV_CODEC_ID_MPEG4 => "mpeg4",
        AV_CODEC_ID_AVS2 => "avs2",
        AV_CODEC_ID_AVS3 => "avs3",
        AV_CODEC_ID_CAVS => "cavs",
        AV_CODEC_ID_VC1 => "vc1",
        AV_CODEC_ID_DIRAC => "dirac",
        AV_CODEC_ID_JPEG2000 => "jpeg2000",
        AV_CODEC_ID_JPEGXS => "jpegxs",
        AV_CODEC_ID_LCEVC => "lcevc",
        AV_CODEC_ID_PCM_BLURAY => "pcm_bluray",
        AV_CODEC_ID_HDMV_PGS_SUBTITLE => "hdmv_pgs_subtitle",
        AV_CODEC_ID_HDMV_TEXT_SUBTITLE => "hdmv_text_subtitle",
        AV_CODEC_ID_DVB_SUBTITLE => "dvb_subtitle",
        AV_CODEC_ID_DVB_TELETEXT => "dvb_teletext",
        AV_CODEC_ID_S302M => "s302m",
        AV_CODEC_ID_SCTE_35 => "scte_35",
        AV_CODEC_ID_EPG => "epg",
        AV_CODEC_ID_SMPTE_KLV => "klv",
        AV_CODEC_ID_SMPTE_2038 => "smpte_2038",
        AV_CODEC_ID_TIMED_ID3 => "timed_id3",
        AV_CODEC_ID_BIN_DATA => "bin_data",
        AV_CODEC_ID_ARIB_CAPTION => "arib_caption",
        AV_CODEC_ID_MPEG4SYSTEMS => "mpeg4systems",
        _ => panic!("codec id {codec_id} has no ffprobe name mapping"),
    }
}

fn codec_type_name(codec_type: i32) -> &'static str {
    match codec_type {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_DATA => "data",
        AVMEDIA_TYPE_SUBTITLE => "subtitle",
        AVMEDIA_TYPE_ATTACHMENT => "attachment",
        _ => "unknown",
    }
}

/// `av_fourcc_make_string`: printable ASCII as-is, everything else `[N]`.
fn codec_tag_string(tag: u32) -> String {
    let mut out = String::new();
    for i in 0..4 {
        let c = ((tag >> (i * 8)) & 0xff) as u8;
        if (0x20..=0x7e).contains(&c) {
            out.push(c as char);
        } else {
            out.push_str(&format!("[{c}]"));
        }
    }
    out
}

const DISPOSITION_NAMES: &[(i32, &str)] = &[
    (disposition::DEFAULT, "default"),
    (disposition::DUB, "dub"),
    (disposition::ORIGINAL, "original"),
    (disposition::COMMENT, "comment"),
    (disposition::LYRICS, "lyrics"),
    (disposition::KARAOKE, "karaoke"),
    (disposition::FORCED, "forced"),
    (disposition::HEARING_IMPAIRED, "hearing_impaired"),
    (disposition::VISUAL_IMPAIRED, "visual_impaired"),
    (disposition::CLEAN_EFFECTS, "clean_effects"),
    (disposition::ATTACHED_PIC, "attached_pic"),
    (disposition::TIMED_THUMBNAILS, "timed_thumbnails"),
    (disposition::CAPTIONS, "captions"),
    (disposition::DESCRIPTIONS, "descriptions"),
    (disposition::METADATA, "metadata"),
    (disposition::DEPENDENT, "dependent"),
    (disposition::STILL_IMAGE, "still_image"),
    (disposition::MULTIPLE, "multiple"),
];

fn disposition_names(disp: i32) -> String {
    let mut names: Vec<&str> = DISPOSITION_NAMES
        .iter()
        .filter(|(bit, _)| disp & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    names.sort_unstable();
    names.join(",")
}

fn language(st: &rustmpeg_format_core::context::AVStream) -> String {
    st.metadata
        .iter()
        .find(|(k, _)| k == "language")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
}

fn stream_lines(ctx: &AVFormatContext) -> Vec<String> {
    ctx.streams
        .iter()
        .enumerate()
        .map(|(i, st)| {
            format!(
                "{}|{}|{}|0x{:x}|{}/{}|{}|{}|{}",
                i,
                codec_name(st.codecpar.codec_id),
                codec_type_name(st.codecpar.codec_type),
                st.id,
                st.time_base.num,
                st.time_base.den,
                codec_tag_string(st.codecpar.codec_tag),
                language(st),
                disposition_names(st.disposition)
            )
        })
        .collect()
}

fn program_lines(demux: &MpegTsDemuxer) -> Vec<String> {
    demux
        .programs()
        .iter()
        .map(|p| {
            let service_name = p
                .metadata
                .iter()
                .find(|(k, _)| k == "service_name")
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            let service_provider = p
                .metadata
                .iter()
                .find(|(k, _)| k == "service_provider")
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            let idxs: Vec<String> = p.stream_indexes.iter().map(i32::to_string).collect();
            format!(
                "{}|{}|{}|{}|{}|{}",
                p.id,
                p.pmt_pid,
                p.pcr_pid,
                service_name,
                service_provider,
                idxs.join(",")
            )
        })
        .collect()
}

fn ts_str(v: i64) -> String {
    if v == AV_NOPTS_VALUE {
        "N/A".to_string()
    } else {
        v.to_string()
    }
}

fn pos_str(v: i64) -> String {
    if v < 0 {
        "N/A".to_string()
    } else {
        v.to_string()
    }
}

fn flags_str(flags: i32) -> String {
    let mut s = String::new();
    s.push(if flags & pkt_flag::KEY != 0 { 'K' } else { '_' });
    s.push(if flags & pkt_flag::CORRUPT != 0 { 'C' } else { '_' });
    s.push(if flags & pkt_flag::DISCARD != 0 { 'D' } else { '_' });
    s
}

fn md5_hex(data: &[u8]) -> String {
    av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn packet_lines(pkts: &[AVPacket]) -> Vec<String> {
    pkts.iter()
        .map(|p| {
            format!(
                "{}|{}|{}|{}|{}|{}|{}",
                p.stream_index,
                ts_str(p.pts),
                ts_str(p.dts),
                p.size(),
                pos_str(p.pos),
                flags_str(p.flags),
                md5_hex(p.data())
            )
        })
        .collect()
}

/// Group packet lines by stream index, preserving per-stream order.
fn group_by_stream(lines: &[String]) -> BTreeMap<i32, Vec<String>> {
    let mut map: BTreeMap<i32, Vec<String>> = BTreeMap::new();
    for l in lines {
        let stream: i32 = l
            .split('|')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("bad packet line: {l}"));
        map.entry(stream).or_default().push(l.clone());
    }
    map
}

fn assert_lines_eq(label: &str, ours: &[String], expected: &[String]) {
    if ours == expected {
        return;
    }
    let n = ours.len().min(expected.len());
    let first = (0..n).find(|&i| ours[i] != expected[i]);
    let msg = match first {
        Some(i) => format!(
            "{label}: first difference at line {i}:\n  ours:     {}\n  expected: {}",
            ours[i], expected[i]
        ),
        None => format!(
            "{label}: line count differs: ours {} expected {}",
            ours.len(),
            expected.len()
        ),
    };
    panic!("{msg}");
}

fn assert_packets_match(name: &str, ours: &[String], expected: &[String]) {
    let a = group_by_stream(ours);
    let b = group_by_stream(expected);
    assert_eq!(
        a.keys().collect::<Vec<_>>(),
        b.keys().collect::<Vec<_>>(),
        "{name}: stream set differs"
    );
    for (stream, exp) in &b {
        let got = &a[stream];
        if got.len() != exp.len() {
            let extra: Vec<&String> = got.iter().filter(|l| !exp.contains(l)).collect();
            let missing: Vec<&String> = exp.iter().filter(|l| !got.contains(l)).collect();
            panic!(
                "{name}: stream {stream} packet count (ours {} vs oracle {})\n  extra:   {extra:?}\n  missing: {missing:?}",
                got.len(),
                exp.len()
            );
        }
        for (i, (x, y)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(
                x, y,
                "{name}: stream {stream} packet {i} differs\n  ours:     {x}\n  oracle:   {y}"
            );
        }
    }
}

/// Stream fields, program table and every packet of one fixture.
fn check_case(name: &str) {
    let data = fixture(name);
    let score = MpegTsDemuxer::probe_bytes(&data);
    assert!(score >= 50, "{name}: probe score {score} should be >= 50");
    let (ctx, demux, pkts) = demux_all(&data);
    let base = Path::new(name).file_stem().unwrap().to_str().unwrap().to_string();

    assert_eq!(ctx.format_name, "mpegts");
    // M2TS is 192-byte packets, everything else 188.
    let expected_size = if name.ends_with(".m2ts") { 192 } else { 188 };
    assert_eq!(demux.ts_packet_size(), expected_size, "{name}: packet size");
    assert_eq!(demux.ts_id(), 1, "{name}: ts_id");

    assert_lines_eq(
        &format!("{name}: streams"),
        &stream_lines(&ctx),
        &expectation(&format!("{base}.streams.txt")),
    );
    assert_lines_eq(
        &format!("{name}: programs"),
        &program_lines(&demux),
        &expectation(&format!("{base}.programs.txt")),
    );
    assert_packets_match(
        name,
        &packet_lines(&pkts),
        &expectation(&format!("{base}.packets.txt")),
    );
}

// ---------------------------------------------------------------------------
// Oracle fixture matrix
// ---------------------------------------------------------------------------

/// Every case in the matrix has its fixture and all expectation files.
#[test]
fn fixture_matrix_is_complete() {
    for name in CASES {
        assert!(!fixture(name).is_empty(), "{name}: fixture missing");
        let base = Path::new(name).file_stem().unwrap().to_str().unwrap();
        for ext in [".streams.txt", ".programs.txt", ".packets.txt"] {
            let p = fixture_dir().join(format!("{base}{ext}"));
            assert!(p.exists(), "{name}: missing expectation {ext}");
        }
    }
    assert!(fixture_dir().join("raw_pcr.raw.txt").exists());
}

#[test]
fn demux_mpeg2_mp2() {
    check_case("mpeg2_mp2.ts");
}

#[test]
fn demux_h264_aac() {
    check_case("h264_aac.ts");
}

#[test]
fn demux_hevc_only() {
    check_case("hevc_only.ts");
}

#[test]
fn demux_ac3_only() {
    check_case("ac3_only.ts");
}

#[test]
fn demux_multi_stream() {
    check_case("multi_stream.ts");
}

#[test]
fn demux_m2ts() {
    check_case("mpeg2_ac3.m2ts");
}

#[test]
fn demux_raw_pcr() {
    check_case("raw_pcr.ts");
}

// ---------------------------------------------------------------------------
// mpegtsraw demuxer
// ---------------------------------------------------------------------------

/// `mpegtsraw` emits one packet per TS packet with an interpolated PCR as
/// PTS/DTS (compute_pcr=1). The oracle file is
/// `pts|dts|duration|size|pos|flags|md5`, one line per TS packet.
#[test]
fn raw_demuxer_matches_oracle() {
    let data = fixture("raw_pcr.ts");
    let mut demux = MpegTsRawDemuxer::new();
    demux.set_compute_pcr(true);
    let mut ctx = AVFormatContext::new("raw.ts");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("raw read_header");
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG2TS);
    assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_DATA);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 27_000_000));
    assert!(ctx.bit_rate > 0, "raw bitrate estimated from PCRs");

    let mut lines = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => lines.push(format!(
                "{}|{}|{}|{}|{}|{}|{}",
                ts_str(p.pts),
                ts_str(p.dts),
                p.duration,
                p.size(),
                pos_str(p.pos),
                flags_str(p.flags),
                md5_hex(p.data())
            )),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "raw: expected clean EOF");
                break;
            }
        }
    }
    assert_lines_eq(
        "raw_pcr.ts: raw packets",
        &lines,
        &expectation("raw_pcr.raw.txt"),
    );
}

// ---------------------------------------------------------------------------
// Muxer roundtrip
// ---------------------------------------------------------------------------

/// Demux -> mux -> demux: each stream's packet sequence (payload, PTS, DTS,
/// key flags) must survive the roundtrip through our own muxer.
fn roundtrip(name: &str) {
    let data = fixture(name);
    let (ctx, _demux, pkts) = demux_all(&data);
    assert!(!pkts.is_empty(), "{name}: no packets demuxed");

    let mut octx = AVFormatContext::new("out.ts");
    for st in &ctx.streams {
        let ost = octx.new_stream();
        ost.id = st.id;
        ost.codecpar = st.codecpar.clone();
        ost.metadata = st.metadata.clone();
        ost.disposition = st.disposition;
        if ost.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            ost.avg_frame_rate = rustmpeg_util::AVRational::new(25, 1);
        }
        ost.time_base = rustmpeg_util::AVRational::new(1, 90000);
    }
    let mut mux = MpegTsMuxer::new();
    mux.set_max_delay(0);
    let mut io = MemoryIo::new_writable();
    OutputFormat::write_header(&mut mux, &mut octx, &mut io).expect("write_header");
    // av_interleaved_write_frame order: by DTS, ties by stream index.
    let mut ordered: Vec<&AVPacket> = pkts.iter().collect();
    ordered.sort_by_key(|p| (p.dts, p.stream_index));
    for p in &ordered {
        OutputFormat::write_packet(&mut mux, &mut octx, &mut io, p).expect("write_packet");
    }
    OutputFormat::write_trailer(&mut mux, &mut octx, &mut io).expect("write_trailer");
    let out = io.into_bytes();
    assert_eq!(out.len() % 188, 0, "{name}: muxed length aligned");
    assert!(out.chunks(188).all(|c| c[0] == 0x47), "{name}: sync bytes");

    let (ctx2, _d2, pkts2) = demux_all(&out);
    assert_eq!(ctx2.streams.len(), ctx.streams.len(), "{name}: stream count");
    for (i, (a, b)) in ctx.streams.iter().zip(ctx2.streams.iter()).enumerate() {
        assert_eq!(a.codecpar.codec_id, b.codecpar.codec_id, "{name}: stream {i} codec");
        assert_eq!(a.codecpar.codec_type, b.codecpar.codec_type, "{name}: stream {i} type");
    }
    for stream in 0..ctx.streams.len() as i32 {
        let a: Vec<&AVPacket> = pkts.iter().filter(|p| p.stream_index == stream).collect();
        let b: Vec<&AVPacket> = pkts2.iter().filter(|p| p.stream_index == stream).collect();
        assert_eq!(a.len(), b.len(), "{name}: stream {stream} roundtrip count");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.pts, y.pts, "{name}: stream {stream} pkt {i} pts");
            assert_eq!(x.dts, y.dts, "{name}: stream {stream} pkt {i} dts");
            assert_eq!(x.data(), y.data(), "{name}: stream {stream} pkt {i} payload");
            assert_eq!(
                x.flags & pkt_flag::KEY,
                y.flags & pkt_flag::KEY,
                "{name}: stream {stream} pkt {i} key"
            );
        }
    }
}

#[test]
fn roundtrip_mpeg2_mp2() {
    roundtrip("mpeg2_mp2.ts");
}

#[test]
fn roundtrip_h264_aac() {
    roundtrip("h264_aac.ts");
}

#[test]
fn roundtrip_hevc_only() {
    roundtrip("hevc_only.ts");
}

#[test]
fn roundtrip_ac3_only() {
    roundtrip("ac3_only.ts");
}

#[test]
fn roundtrip_multi_stream() {
    roundtrip("multi_stream.ts");
}

#[test]
fn roundtrip_m2ts() {
    roundtrip("mpeg2_ac3.m2ts");
}

#[test]
fn roundtrip_raw_pcr() {
    roundtrip("raw_pcr.ts");
}

// ---------------------------------------------------------------------------
// Seek by byte position
// ---------------------------------------------------------------------------

/// Seek to a TS packet boundary in the middle of the file and continue
/// demuxing: the packets from there on must match the tail of a full run.
#[test]
fn seek_by_byte_position() {
    let name = "mpeg2_mp2.ts";
    let data = fixture(name);
    let (_, _, full) = demux_all(&data);

    // Pick the start of a PES packet past the middle of the file.
    let half = data.len() as i64 / 2;
    let target = full
        .iter()
        .map(|p| p.pos)
        .find(|&p| p > half)
        .expect("a PES start past the middle");
    let align = target - target % 188;
    assert!(align > 0);

    let mut demux = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.ts");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    demux
        .read_seek(&mut ctx, &mut io, align, true)
        .expect("byte seek");
    let mut tail = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => tail.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    // Compare per stream the packets at/after the seek point: find the first
    // full-run packet with pos >= align and require the tail to match.
    for stream in 0..ctx.streams.len() as i32 {
        let a: Vec<&AVPacket> = full
            .iter()
            .filter(|p| p.stream_index == stream && p.pos >= align)
            .collect();
        let b: Vec<&AVPacket> = tail.iter().filter(|p| p.stream_index == stream).collect();
        assert_eq!(a.len(), b.len(), "stream {stream}: tail length after seek");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.pts, y.pts, "stream {stream} tail {i} pts");
            assert_eq!(x.data(), y.data(), "stream {stream} tail {i} payload");
        }
    }
}
