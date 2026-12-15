//! End-to-end APE test: demux a real APE file with `rustmpeg-formats-ape`
//! and decode the packets with `rustmpeg-codecs-audio::ApeDecoder`,
//! comparing against the system FFmpeg 9.1 decode of the same file.
//!
//! The oracle is invoked at test time (like the magicyuv oracle); if
//! ffmpeg is unavailable the test is skipped.

use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::ApeDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _};
use rustmpeg_formats_ape::ApeDemuxer;
use rustmpeg_util::AVERROR_EOF;
use std::process::Command;

fn fixture(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(p).unwrap()
}

fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return Some(c.into_os_string());
        }
    }
    None
}

fn oracle_pcm(file: &std::path::Path) -> Vec<i16> {
    let out = Command::new(system_ffmpeg().unwrap())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(file)
        .args(["-f", "s16le", "-c:a", "pcm_s16le", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(out.status.success(), "ffmpeg decode failed: {}", String::from_utf8_lossy(&out.stderr));
    out.stdout
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn check(name: &str) {
    if system_ffmpeg().is_none() {
        eprintln!("system ffmpeg not found; skipping {name}");
        return;
    }
    let data = fixture(name);
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();

    let mut packets: Vec<Vec<u8>> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p.data().to_vec()),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }

    let mut dec = ApeDecoder::new();
    dec.open(&par).expect("open APE decoder");
    let mut got: Vec<i16> = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        dec.send_packet(Some(&rustmpeg_util::AVPacket::new(p)))
            .unwrap_or_else(|e| panic!("send packet {i}: {e}"));
        while let Ok(f) = dec.receive_frame() {
            assert_eq!(f.channels, 1, "fixture {name} is expected mono");
            let plane = f.plane(0);
            got.extend(plane.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
        }
    }

    // Oracle decode of the same file.
    let dir = std::env::temp_dir().join(format!("rustmpeg_ape_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, &data).unwrap();
    let want = oracle_pcm(&path);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(got.len(), want.len(), "{name}: sample count");
    let mism = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
    eprintln!("{name}: {} samples, mismatches {}", got.len(), mism);
    assert_eq!(mism, 0, "{name}: APE e2e mismatch vs ffmpeg");
}

#[test]
fn ape_e2e_new20() {
    check("new20.ape");
}

#[test]
fn ape_e2e_new400() {
    check("new400.ape");
}

#[test]
fn ape_e2e_seed1() {
    check("seed1.ape");
}
