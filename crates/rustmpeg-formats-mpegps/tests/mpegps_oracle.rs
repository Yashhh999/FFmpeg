//! Differential tests against the Gyan FFmpeg 9.1 oracle binary.
//!
//! Fixtures under `tests/fixtures/` were generated with (system ffmpeg 9.1):
//!   ffmpeg -f lavfi -i testsrc=size=64x48:rate=10:duration=0.6 \
//!          -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.6 \
//!          -c:v mpeg2video -b:v 300k -c:a mp2 -b:a 128k -f mpeg oracle_mpeg2_mp2.mpg
//!   ffmpeg -f lavfi -i testsrc=size=64x48:rate=10:duration=0.6 \
//!          -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.6 \
//!          -c:v mpeg2video -b:v 300k -c:a ac3 -b:a 128k -f vob oracle_mpeg2_ac3.vob
//!   ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=0.4 \
//!          -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.4 \
//!          -c:v mpeg1video -b:v 300k -c:a mp2 -b:a 128k -f mpeg oracle_mpeg1_mp2.mpg
//!
//! Two comparisons per fixture:
//! - raw PES chunks (`set_parsing(false)`) vs
//!   `ffprobe -fflags +noparse+nofillin -show_packets`: exact port of
//!   `mpegps_read_packet` output (stream, pts, dts, size, pos, flags).
//! - default ffprobe `-show_packets` (parser output) vs our
//!   elementary packetization (`AVSTREAM_PARSE_FULL` mirror).
//! Finally the concatenated elementary payloads are remuxed/decoded with the
//! oracle ffmpeg binary.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mpegps::MpegPsDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, pkt_flag};

fn is_oracle_binary(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    match Command::new(candidate).arg("-version").output() {
        Ok(o) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            o.status.success()
                && text.contains("version")
                && text.contains("FFmpeg developers")
                && !text.contains("rustmpeg")
        }
        Err(_) => false,
    }
}

fn oracle_bin(name: &str) -> PathBuf {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(&exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(&exe));
        }
        candidates.push(p);
    }
    if let Ok(paths) = std::env::var("PATH") {
        for dir in paths.split(';') {
            if !dir.is_empty() {
                candidates.push(Path::new(dir).join(&exe));
            }
        }
    }
    candidates.push(
        PathBuf::from(r"C:\Users\gupta\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin")
            .join(&exe),
    );
    for c in &candidates {
        if is_oracle_binary(c) {
            return c.clone();
        }
    }
    candidates.pop().unwrap()
}

fn ffprobe_path() -> PathBuf {
    oracle_bin("ffprobe")
}

fn ffmpeg_path() -> PathBuf {
    oracle_bin("ffmpeg")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    pos: Option<i64>,
    key: bool,
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s.is_empty() {
        None
    } else {
        s.parse().ok()
    }
}

/// Parse `ffprobe -show_entries packet=codec_type,stream_index,pts,dts,size,pos,flags -of csv=p=0`.
fn oracle_packets(path: &Path, raw: bool) -> Vec<PktRec> {
    let mut cmd = Command::new(ffprobe_path());
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if raw {
        cmd.args(["-fflags", "+noparse+nofillin"]);
    }
    let out = cmd
        .args([
            "-show_entries",
            "packet=codec_type,stream_index,pts,dts,size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        assert!(f.len() >= 7, "unexpected ffprobe csv line: {line}");
        res.push(PktRec {
            stream: f[1].parse().unwrap(),
            pts: parse_opt_i64(f[2]),
            dts: parse_opt_i64(f[3]),
            size: f[4].parse().unwrap(),
            pos: parse_opt_i64(f[5]),
            key: f[6].starts_with('K'),
        });
    }
    res
}

/// Parse `ffprobe -show_entries stream=index,codec_name,codec_type,id,time_base -of csv=p=0`.
fn oracle_streams(path: &Path) -> Vec<(String, String, String, String)> {
    let out = Command::new(ffprobe_path())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "stream=index,codec_name,codec_type,id,time_base",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            assert!(f.len() >= 5, "unexpected stream csv line: {l}");
            (
                f[1].to_string(), // codec_name
                f[2].to_string(), // codec_type
                f[3].to_string(), // id
                f[4].to_string(), // time_base
            )
        })
        .collect()
}

fn our_packets(data: &[u8], parsing: bool) -> (MpegPsDemuxer, AVFormatContext, Vec<AVPacket>) {
    let mut demux = MpegPsDemuxer::new();
    demux.set_parsing(parsing);
    let mut ctx = AVFormatContext::new("test.mpg");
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
    (demux, ctx, pkts)
}

fn rec_of(p: &AVPacket) -> PktRec {
    PktRec {
        stream: p.stream_index,
        pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
        dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
        size: p.size(),
        pos: (p.pos >= 0).then_some(p.pos),
        key: p.flags & pkt_flag::KEY != 0,
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn assert_streams_match(name: &str, ctx: &AVFormatContext, expected: &[(&str, i32, i32, i32)]) {
    assert_eq!(ctx.streams.len(), expected.len(), "{name}: stream count");
    for (i, (codec_name, codec_type, codec_id, id)) in expected.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(
            st.codecpar.codec_id, *codec_id,
            "{name}: stream {i} codec_id ({codec_name})"
        );
        assert_eq!(
            st.codecpar.codec_type, *codec_type,
            "{name}: stream {i} codec_type"
        );
        assert_eq!(st.id, *id, "{name}: stream {i} id ({codec_name})");
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(1, 90000),
            "{name}: stream {i} time_base"
        );
    }
    let osp = oracle_streams(&Path::new("tests/fixtures").join(name));
    assert_eq!(osp.len(), expected.len(), "{name}: oracle stream count");
    for (i, (codec_name, codec_type, _codec_id, id)) in expected.iter().enumerate() {
        assert_eq!(
            osp[i].0, *codec_name,
            "{name}: oracle codec_name stream {i}"
        );
        let want_type = match *codec_type {
            AVMEDIA_TYPE_VIDEO => "video",
            AVMEDIA_TYPE_AUDIO => "audio",
            AVMEDIA_TYPE_SUBTITLE => "subtitle",
            _ => "data",
        };
        assert_eq!(osp[i].1, want_type, "{name}: oracle codec_type stream {i}");
        assert_eq!(
            osp[i].2,
            format!("0x{id:x}"),
            "{name}: oracle stream id stream {i}"
        );
        assert_eq!(osp[i].3, "1/90000", "{name}: oracle time_base stream {i}");
    }
}

fn assert_packet_lists(name: &str, ours: &[PktRec], oracle: &[PktRec], per_stream: bool) {
    if !per_stream {
        assert_eq!(
            ours.len(),
            oracle.len(),
            "{name}: packet count mismatch (ours {} vs oracle {})",
            ours.len(),
            oracle.len()
        );
        let mut mismatches = Vec::new();
        for (i, (a, b)) in ours.iter().zip(oracle.iter()).enumerate() {
            if a != b {
                mismatches.push(format!("  pkt {i}: ours={a:?} oracle={b:?}"));
                if mismatches.len() >= 8 {
                    break;
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "{name}: packet mismatches:\n{}",
            mismatches.join("\n")
        );
        return;
    }
    let streams = ours
        .iter()
        .map(|p| p.stream)
        .max()
        .unwrap_or(-1)
        .max(oracle.iter().map(|p| p.stream).max().unwrap_or(-1));
    let mut mismatches = Vec::new();
    for stream in 0..=streams {
        let a: Vec<&PktRec> = ours.iter().filter(|p| p.stream == stream).collect();
        let b: Vec<&PktRec> = oracle.iter().filter(|p| p.stream == stream).collect();
        assert_eq!(
            a.len(),
            b.len(),
            "{name}: stream {stream} packet count mismatch (ours {} vs oracle {})",
            a.len(),
            b.len()
        );
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x != y {
                mismatches.push(format!(
                    "  stream {stream} pkt {i}: ours={x:?} oracle={y:?}"
                ));
                if mismatches.len() >= 8 {
                    break;
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{name}: packet mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn probe_scores() {
    for name in [
        "oracle_mpeg2_mp2.mpg",
        "oracle_mpeg2_ac3.vob",
        "oracle_mpeg1_mp2.mpg",
    ] {
        let data = fixture(name);
        let score = MpegPsDemuxer::probe_bytes(&data);
        assert!(score >= 50, "{name}: probe score {score} should be >= 50");
        assert_eq!(
            MpegPsDemuxer::probe_bytes(&vec![0u8; 4096]),
            0,
            "{name}: garbage probe"
        );
    }
}

fn raw_matches_oracle(name: &str, expected: &[(&str, i32, i32, i32)]) {
    let data = fixture(name);
    let (_demux, ctx, pkts) = our_packets(&data, false);
    assert_streams_match(name, &ctx, expected);
    let ours: Vec<PktRec> = pkts.iter().map(rec_of).collect();
    let oracle = oracle_packets(&Path::new("tests/fixtures").join(name), true);
    assert_packet_lists(name, &ours, &oracle, false);
}

#[test]
fn raw_pes_chunks_match_oracle_mpeg2_mp2() {
    raw_matches_oracle(
        "oracle_mpeg2_mp2.mpg",
        &[
            (
                "mpeg2video",
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_MPEG2VIDEO,
                0x1e0,
            ),
            ("mp2", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2, 0x1c0),
        ],
    );
}

#[test]
fn raw_pes_chunks_match_oracle_mpeg2_ac3_vob() {
    raw_matches_oracle(
        "oracle_mpeg2_ac3.vob",
        &[
            (
                "mpeg2video",
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_MPEG2VIDEO,
                0x1e0,
            ),
            ("ac3", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3, 0x80),
        ],
    );
}

#[test]
fn raw_pes_chunks_match_oracle_mpeg1_mp2() {
    raw_matches_oracle(
        "oracle_mpeg1_mp2.mpg",
        &[
            (
                "mpeg1video",
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_MPEG1VIDEO,
                0x1e0,
            ),
            ("mp2", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2, 0x1c0),
        ],
    );
}

fn parsed_matches_oracle(name: &str, expected: &[(&str, i32, i32, i32)], per_stream: bool) {
    let data = fixture(name);
    let (_demux, ctx, pkts) = our_packets(&data, true);
    assert_streams_match(name, &ctx, expected);
    let ours: Vec<PktRec> = pkts.iter().map(rec_of).collect();
    let oracle = oracle_packets(&Path::new("tests/fixtures").join(name), false);
    assert_packet_lists(name, &ours, &oracle, per_stream);
}

#[test]
fn parsed_packets_match_oracle_mpeg2_mp2() {
    parsed_matches_oracle(
        "oracle_mpeg2_mp2.mpg",
        &[
            (
                "mpeg2video",
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_MPEG2VIDEO,
                0x1e0,
            ),
            ("mp2", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2, 0x1c0),
        ],
        true,
    );
}

#[test]
fn parsed_packets_match_oracle_mpeg2_ac3_vob() {
    parsed_matches_oracle(
        "oracle_mpeg2_ac3.vob",
        &[
            (
                "mpeg2video",
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_MPEG2VIDEO,
                0x1e0,
            ),
            ("ac3", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3, 0x80),
        ],
        true,
    );
}

#[test]
fn parsed_packets_match_oracle_mpeg1_mp2() {
    parsed_matches_oracle(
        "oracle_mpeg1_mp2.mpg",
        &[
            (
                "mpeg1video",
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_MPEG1VIDEO,
                0x1e0,
            ),
            ("mp2", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2, 0x1c0),
        ],
        true,
    );
}

/// Extract the elementary payloads with our demuxer and verify:
/// - concatenation equals the oracle's `-c copy` elementary stream bytes
/// - the oracle ffmpeg decodes them (and the whole file) without errors.
fn payload_roundtrip(name: &str, codecs: &[(&str, &str, &str)]) {
    let data = fixture(name);
    let (_demux, ctx, pkts) = our_packets(&data, false);
    let tmpdir = std::env::temp_dir();
    for (stream, (mux_format, demux_format, ext)) in codecs.iter().enumerate() {
        let payload: Vec<u8> = pkts
            .iter()
            .filter(|p| p.stream_index == stream as i32)
            .flat_map(|p| p.data().to_vec())
            .collect();
        assert!(!payload.is_empty(), "{name}: stream {stream} payload empty");
        let raw = tmpdir.join(format!(
            "rustmpeg_mpegps_{}_{}_{}.{ext}",
            std::process::id(),
            name.replace('.', "_"),
            stream
        ));
        std::fs::write(&raw, &payload).expect("write raw es");

        // Oracle's copy of the same elementary stream from the container.
        let oracle_raw = tmpdir.join(format!(
            "rustmpeg_mpegps_oracle_{}_{}_{}.{ext}",
            std::process::id(),
            name.replace('.', "_"),
            stream
        ));
        let out = Command::new(ffmpeg_path())
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(Path::new("tests/fixtures").join(name))
            .args([
                "-map",
                &format!("0:{stream}"),
                "-c",
                "copy",
                "-f",
                mux_format,
            ])
            .arg(&oracle_raw)
            .output()
            .expect("run oracle ffmpeg copy");
        assert!(
            out.status.success(),
            "{name}: oracle copy failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let oracle_bytes = std::fs::read(&oracle_raw).expect("read oracle raw");
        assert_eq!(
            payload, oracle_bytes,
            "{name}: stream {stream} elementary payload differs from oracle copy"
        );

        // Decode our extracted elementary stream with the oracle.
        let dec = Command::new(ffmpeg_path())
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                demux_format,
                "-i",
            ])
            .arg(&raw)
            .args(["-f", "null", "-"])
            .output()
            .expect("run oracle decode");
        assert!(
            dec.status.success() && String::from_utf8_lossy(&dec.stderr).trim().is_empty(),
            "{name}: decode of extracted {demux_format} stream {stream} failed: {}",
            String::from_utf8_lossy(&dec.stderr)
        );
        let _ = std::fs::remove_file(&raw);
        let _ = std::fs::remove_file(&oracle_raw);
    }
    let _ = &ctx;
}

#[test]
fn payload_roundtrip_mpeg2_mp2() {
    payload_roundtrip(
        "oracle_mpeg2_mp2.mpg",
        &[("mpeg2video", "mpegvideo", "m2v"), ("mp2", "mp3", "mp2")],
    );
}

#[test]
fn payload_roundtrip_mpeg2_ac3_vob() {
    payload_roundtrip(
        "oracle_mpeg2_ac3.vob",
        &[("mpeg2video", "mpegvideo", "m2v"), ("ac3", "ac3", "ac3")],
    );
}

#[test]
fn payload_roundtrip_mpeg1_mp2() {
    payload_roundtrip(
        "oracle_mpeg1_mp2.mpg",
        &[("mpeg1video", "mpegvideo", "m1v"), ("mp2", "mp3", "mp2")],
    );
}
