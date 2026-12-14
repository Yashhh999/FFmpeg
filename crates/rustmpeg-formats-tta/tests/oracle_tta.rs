//! Oracle differential for TTA end-to-end (demuxer + decoder): encode
//! with system ffmpeg (`tta` encoder), decode with ours and with
//! system ffmpeg to WAV; TTA is lossless integer — samples must be
//! bit-exact.

use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::tta::TtaDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::InputFormat as _;
use rustmpeg_formats_tta::TtaDemuxer;
use rustmpeg_util::AVERROR_EOF;
use std::process::Command;

fn system_ffmpeg() -> std::ffi::OsString {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return p;
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if !in_target && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH");
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
}

fn wav_data(path: &std::path::Path) -> Vec<u8> {
    let d = std::fs::read(path).unwrap();
    let i = d.windows(4).position(|w| w == b"data").expect("no data chunk");
    let sz = u32::from_le_bytes(d[i + 4..i + 8].try_into().unwrap()) as usize;
    d[i + 8..i + 8 + sz].to_vec()
}

fn check(name: &str, lavfi: &str, channels: usize) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_tta_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tta_path = dir.join("in.tta");
    let wav_path = dir.join("ref.wav");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", lavfi])
            .args(["-ac", &channels.to_string(), "-c:a", "tta"])
            .arg(&tta_path),
        "encode tta",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&tta_path)
            .args(["-c:a", "pcm_s16le"])
            .arg(&wav_path),
        "oracle decode",
    );
    let data = std::fs::read(&tta_path).unwrap();
    let mut demux = TtaDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut dec = TtaDecoder::new();
    dec.open(&par).unwrap();
    let mut ours: Vec<i16> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                dec.send_packet(Some(&p)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => {
                            assert_eq!(f.format, rustmpeg_util::AV_SAMPLE_FMT_S16);
                            let plane = f.plane(0);
                            for chunk in plane.chunks_exact(2) {
                                ours.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                            }
                        }
                        Err(e) if e == AVERROR_EAGAIN => break,
                        Err(e) => panic!("decode error {e}"),
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(_) => {}
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }
    let raw = wav_data(&wav_path);
    let oracle: Vec<i16> = raw
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(ours, oracle, "{name}: samples not bit-exact");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tta_mono_sine_exact() {
    check("mono", "sine=frequency=880:sample_rate=44100:duration=0.6", 1);
}

#[test]
fn tta_stereo_exact() {
    check("stereo", "sine=frequency=440:sample_rate=48000:duration=0.6", 2);
}
