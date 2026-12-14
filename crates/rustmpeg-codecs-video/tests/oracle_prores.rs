//! ProRes oracle: system ffmpeg encodes testsrc with prores_ks, we decode
//! packets (extracted via our... no demuxer for raw prores here: use MOV
//! container via ffmpeg mux to .mov then parse packets with our demuxer?
//! Simpler: ffmpeg encodes raw prores frames to a .mov, and we demux with
//! rustmpeg_formats_mov? That crate may not exist; fallback: decode raw
//! frame bytes by splitting on the icpf frame size prefix.
//!
//! Format: [BE32 frame_size][b"icpf"][frame header][picture...]
//! frame_size covers the whole packet including the 4 size bytes.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::prores::ProresDecoder;
use rustmpeg_util::AVPacket;
use std::process::Command;

fn system_ffmpeg() -> std::ffi::OsString {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return p;
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH");
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
}

fn par(codec: i32, w: i32, h: i32, tag: u32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, codec);
    p.width = w;
    p.height = h;
    p.codec_tag = tag;
    p
}

fn split_frames<'a>(data: &'a [u8], _mov_path: &std::path::Path) -> Vec<&'a [u8]> {
    // Samples are stored contiguously as [BE32 size]["icpf"]...; find each.
    let mut frames = Vec::new();
    let mut i = 0usize;
    while i + 8 <= data.len() {
        if &data[i + 4..i + 8] == b"icpf" {
            let sz = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
            if sz >= 8 && i + sz <= data.len() {
                frames.push(&data[i..i + sz]);
                i += sz;
                continue;
            }
        }
        i += 1;
    }
    frames
}

fn check(profile: &str, fourcc: &[u8; 4], pix_fmt: &str) {
    // 4444/4444XQ profiles encode at 12-bit (ap4h/ap4x); oracle raw is 12-bit.
    let dir = std::env::temp_dir().join(format!("rustmpeg_prores_{profile}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bin_path = dir.join("enc.mov");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", pix_fmt, "-c:v", "prores_ks", "-profile", profile, "-tag:v", std::str::from_utf8(fourcc).unwrap(), "-f", "mov"])
            .arg(&bin_path),
        "encode prores",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&bin_path)
            .args(["-f", "rawvideo", "-pix_fmt", pix_fmt])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&bin_path).unwrap();
    let frames = split_frames(&data, &bin_path);
    assert!(!frames.is_empty(), "no frames split from {}", data.len());
    let tag = u32::from_le_bytes(*fourcc);
    let mut dec = ProresDecoder::new();
    dec.open(&par(AV_CODEC_ID_PRORES, 64, 48, tag)).unwrap();
    let mut ours: Vec<u8> = Vec::new();
    for f in frames {
        dec.send_packet(Some(&AVPacket::new(f))).unwrap();
        let fr = dec.receive_frame().unwrap();
        for p in 0..3 {
            ours.extend_from_slice(fr.plane(p));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(ours.len(), raw.len(), "size ours={} raw={} profile={profile}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("prores {profile} mismatch at {fd}: ours={:?} expect={:?}", &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
}

#[test]
fn prores_hq_422() {
    check("hq", b"apch", "yuv422p10le");
}

#[test]
fn prores_standard_422() {
    check("standard", b"apcn", "yuv422p10le");
}

#[test]
fn prores_lt_422() {
    check("lt", b"apcs", "yuv422p10le");
}

#[test]
fn prores_proxy_422() {
    check("proxy", b"apco", "yuv422p10le");
}

#[test]
fn prores_4444_444() {
    check("4444", b"ap4h", "yuv444p12le");
}
