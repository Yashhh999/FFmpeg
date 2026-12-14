//! Oracle differential for the G.722 decoder: encode with system
//! ffmpeg (`g722` encoder), decode raw with our decoder and with
//! system ffmpeg; samples must be bit-exact (integer codec, all
//! three codeword widths via `-bits_per_codeword`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::g722::G722Decoder;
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

fn check(name: &str, bitrate: &str, codeword: i32) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_g722_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw_path = dir.join("in.g722");
    let wav_path = dir.join("ref.wav");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.5", "-ac", "1", "-f", "g722", "-c:a", "g722", "-b:a", bitrate])
            .arg(&raw_path),
        "encode g722",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "g722", "-bits_per_codeword", &codeword.to_string(), "-i"])
            .arg(&raw_path)
            .args(["-c:a", "pcm_s16le"])
            .arg(&wav_path),
        "oracle decode",
    );
    let data = std::fs::read(&raw_path).unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_G722);
    par.sample_rate = 16000;
    par.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
    let mut dec = G722Decoder::new();
    dec.set_bits_per_codeword(codeword);
    dec.open(&par).unwrap();
    let mut ours: Vec<i16> = Vec::new();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                let plane = f.plane(0);
                for c in plane.chunks_exact(2) {
                    ours.push(i16::from_le_bytes([c[0], c[1]]));
                }
            }
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("decode error {e}"),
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
    let wav = std::fs::read(&wav_path).unwrap();
    let i = wav.windows(4).position(|w| w == b"data").unwrap();
    let sz = u32::from_le_bytes(wav[i + 4..i + 8].try_into().unwrap()) as usize;
    let oracle: Vec<i16> = wav[i + 8..i + 8 + sz].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(ours, oracle, "{name}: samples not bit-exact (ours {} oracle {})", ours.len(), oracle.len());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g722_64k_exact() {
    check("64k", "64k", 8);
}

#[test]
fn g722_56k_exact() {
    check("56k", "56k", 7);
}

#[test]
fn g722_48k_exact() {
    check("48k", "48k", 6);
}
