//! Oracle differential for the G.726 decoder: encode sine with system
//! ffmpeg (`g726` / `g726le` encoders at several bitrates), decode the
//! raw ADPCM with our decoder and with system ffmpeg; samples must be
//! bit-exact (integer codec).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::g726::G726Decoder;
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

fn check(name: &str, codec: &str, codec_id: i32, bitrate: &str, code_size: i32) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_g726_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw_path = dir.join("in.g726");
    let wav_path = dir.join("ref.wav");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=0.5", "-ac", "1", "-f", codec, "-c:a", codec, "-b:a", bitrate])
            .arg(&raw_path),
        "encode g726",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", codec, "-code_size", &code_size.to_string(), "-ar", "8000", "-i"])
            .arg(&raw_path)
            .args(["-c:a", "pcm_s16le"])
            .arg(&wav_path),
        "oracle decode",
    );
    let data = std::fs::read(&raw_path).unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    par.sample_rate = 8000;
    par.bits_per_coded_sample = code_size;
    par.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
    let mut dec = G726Decoder::new(codec_id);
    dec.open(&par).unwrap();
    let mut ours: Vec<i16> = Vec::new();
    // feed in chunks that align to code_size (whole bytes are fine:
    // decoder consumes size*8/code_size per packet; use 2048-sample
    // packets like the encoder frame cadence is unnecessary — state is
    // continuous; split at byte boundaries that are also sample-aligned)
    let chunk = 1020usize; // upstream raw packet size (divisible by all code sizes)
    for piece in data.chunks(chunk) {
        dec.send_packet(Some(&AVPacket::new(piece))).unwrap();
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
    let oracle: Vec<i16> = wav[i + 8..i + 8 + sz]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    if ours != oracle {
        let n = ours.len().min(oracle.len());
        let first = (0..n).find(|&i| ours[i] != oracle[i]);
        eprintln!("{name}: first_diff={first:?} ours={:?} oracle={:?}", first.map(|i| &ours[i..(i + 8).min(n)]), first.map(|i| &oracle[i..(i + 8).min(n)]));
    }
    assert_eq!(ours, oracle, "{name}: samples not bit-exact (ours {} oracle {})", ours.len(), oracle.len());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g726_be_32k_exact() {
    check("be32", "g726", AV_CODEC_ID_ADPCM_G726, "32k", 4);
}

#[test]
fn g726_le_32k_exact() {
    check("le32", "g726le", AV_CODEC_ID_ADPCM_G726LE, "32k", 4);
}

#[test]
fn g726_be_16k_exact() {
    check("be16", "g726", AV_CODEC_ID_ADPCM_G726, "16k", 2);
}

#[test]
fn g726_le_40k_exact() {
    check("le40", "g726le", AV_CODEC_ID_ADPCM_G726LE, "40k", 5);
}
