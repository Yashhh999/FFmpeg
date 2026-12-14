//! Oracle differential for DFPWM decoder: encode sine with system
//! ffmpeg to raw dfpwm, decode whole file as one packet with ours,
//! compare all samples bit-exact vs system ffmpeg decode to u8.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::dfpwm::DfpwmDecoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF};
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

#[test]
fn dfpwm_mono() {
    let dir = std::env::temp_dir().join(format!("rustmpeg_dfpwm_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw_path = dir.join("in.dfpwm");
    let ref_path = dir.join("ref.u8");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.5"])
            .args(["-ac", "1", "-f", "dfpwm", "-c:a", "dfpwm"])
            .arg(&raw_path),
        "encode dfpwm",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "dfpwm", "-i"])
            .arg(&raw_path)
            .args(["-f", "u8"])
            .arg(&ref_path),
        "oracle decode",
    );
    let expect = std::fs::read(&ref_path).unwrap();
    let data = std::fs::read(&raw_path).unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DFPWM);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 1;
    let mut dec = DfpwmDecoder::new();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(&data);
    dec.send_packet(Some(&pkt)).unwrap();
    dec.send_packet(None).unwrap();
    let mut ours = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(f) => ours.extend_from_slice(f.plane(0)),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    assert_eq!(ours, expect, "dfpwm samples mismatch ({} vs {} bytes)", ours.len(), expect.len());
    let _ = std::fs::remove_dir_all(&dir);
}
