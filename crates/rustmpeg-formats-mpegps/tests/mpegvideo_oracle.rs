//! Oracle test for the raw MPEG-1/2 video demuxer
//! (`libavformat/mpegvideodec.c` + `rawdec.c`).
//!
//! The fixture `tests/fixtures/oracle_raw_mpeg2.m2v` is the MPEG-2 video
//! elementary stream extracted from `oracle_mux_vob.vob` with
//! `ffmpeg -i oracle_mux_vob.vob -map 0:v -c copy -f mpeg2video`.
//!
//! Our demuxer is compared packet by packet against `ffprobe 9.1` (the same
//! oracle binary selection as `mpegps_oracle.rs`): stream index, PTS/DTS,
//! size and key flag.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mpegps::MpegVideoDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF};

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    key: bool,
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s.is_empty() {
        None
    } else {
        s.parse().ok()
    }
}

fn oracle_packets(path: &Path) -> Vec<PktRec> {
    let out = Command::new(oracle_bin("ffprobe"))
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "packet=stream_index,pts,dts,size,flags",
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
            assert!(f.len() >= 5, "unexpected ffprobe csv line: {l}");
            PktRec {
                stream: f[0].parse().unwrap(),
                pts: parse_opt_i64(f[1]),
                dts: parse_opt_i64(f[2]),
                size: f[3].parse().unwrap(),
                key: f[4].starts_with('K'),
            }
        })
        .collect()
}

fn our_packets(data: &[u8]) -> Vec<PktRec> {
    let mut demux = MpegVideoDemuxer::new();
    let mut ctx = AVFormatContext::new("test.m2v");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(
        ctx.streams[0].time_base,
        rustmpeg_util::AVRational::new(1, 1_200_000)
    );
    let mut out = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => out.push(PktRec {
                stream: p.stream_index,
                pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                size: p.size(),
                key: p.flags & rustmpeg_util::pkt_flag::KEY != 0,
            }),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    out
}

#[test]
fn raw_mpegvideo_packets_match_oracle() {
    let path = Path::new("tests/fixtures/oracle_raw_mpeg2.m2v");
    let data = std::fs::read(path).expect("read fixture");
    let ours = our_packets(&data);
    let oracle = oracle_packets(path);
    assert_eq!(ours.len(), oracle.len(), "packet count");
    for (i, (a, b)) in ours.iter().zip(oracle.iter()).enumerate() {
        assert_eq!(a, b, "packet {i}");
    }
}
