//! Oracle differential for ADX decoder: encode sine with system
//! ffmpeg to .adx, decode whole file as one packet with ours,
//! compare all samples bit-exact vs system ffmpeg decode to s16le.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::adx::AdxDecoder;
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

fn check(name: &str, lavfi: &str, channels: &str) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_adx_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let adx_path = dir.join("in.adx");
    let raw_path = dir.join("ref.s16le");
    let nch: usize = channels.parse().unwrap();
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", lavfi])
            .args(["-ac", channels, "-c:a", "adpcm_adx"])
            .arg(&adx_path),
        "encode adx",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&adx_path)
            .args(["-f", "s16le"])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let mut data = std::fs::read(&adx_path).unwrap();
    // Upstream demuxer packetizes per block group and delivers the
    // trailing 18B EOF block as its own packet; a single whole-file
    // packet must be trimmed to a whole number of channel blocks.
    {
        let hdr = u16::from_be_bytes([data[2], data[3]]) as usize + 4;
        let fs = 18 * nch;
        let body = (data.len() - hdr) / fs * fs;
        data.truncate(hdr + body);
    }
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_ADX);
    let mut dec = AdxDecoder::new();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(&data);
    dec.send_packet(Some(&pkt)).unwrap();
    dec.send_packet(None).unwrap();
    let mut ours: Vec<u8> = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels as usize, nch, "{name} channels");
                for c in 0..nch {
                    let plane = f.plane(c);
                    let n = f.nb_samples as usize * 2;
                    if c == 0 {
                        ours.extend_from_slice(&plane[..n]);
                    } else {
                        // interleave handled below via per-channel collect
                        let _ = plane;
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    if nch == 1 {
        assert_eq!(ours, raw, "{name} samples mismatch ({} vs {} bytes)", ours.len(), raw.len());
    } else {
        // stereo: re-decode collecting interleaved
        let mut dec = AdxDecoder::new();
        dec.open(&par).unwrap();
        dec.send_packet(Some(&pkt)).unwrap();
        dec.send_packet(None).unwrap();
        let mut inter: Vec<u8> = Vec::new();
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    let n = f.nb_samples as usize;
                    let p0 = f.plane(0);
                    let p1 = f.plane(1);
                    for i in 0..n {
                        inter.extend_from_slice(&p0[i * 2..i * 2 + 2]);
                        inter.extend_from_slice(&p1[i * 2..i * 2 + 2]);
                    }
                }
                Err(e) if e == AVERROR_EOF => break,
                Err(e) => panic!("decode error {e}"),
            }
        }
        assert_eq!(inter, raw, "{name} samples mismatch ({} vs {} bytes)", inter.len(), raw.len());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adx_mono() {
    check("mono", "sine=frequency=440:sample_rate=44100:duration=0.5", "1");
}

#[test]
fn adx_stereo() {
    check("stereo", "sine=frequency=330:sample_rate=44100:duration=0.5", "2");
}
