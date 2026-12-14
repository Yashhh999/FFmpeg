//! Oracle differential for the AC-3 decoder: encode sine tones with the
//! system ffmpeg `ac3` encoder, decode with our Ac3Decoder, and compare
//! float samples against the oracle's own decode (f32le). AC-3 is lossy;
//! agreement is judged by RMS/correlation, and sign/scale calibration is
//! asserted tightly (rel RMS < 2% after best-fit gain).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::ac3::Ac3Decoder;
use rustmpeg_util::{AVERROR_EOF, AVPacket};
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

fn decode_ours(data: &[u8], channels: usize) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3);
    par.ch_layout.nb_channels = channels as i32;
    let mut dec = Ac3Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); channels];
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels as usize, channels, "channels={}", f.channels);
                assert!(f.sample_rate > 0);
                for c in 0..channels {
                    let plane = f.plane(c);
                    for ch in plane.chunks_exact(4) {
                        out[c].push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                for c in 0..channels {
                    let plane = f.plane(c);
                    for ch in plane.chunks_exact(4) {
                        out[c].push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    out
}

fn check(name: &str, lavfi: &str, channels: usize, extra: &[&str]) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_ac3_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ac3_path = dir.join("in.ac3");
    let raw_path = dir.join("ref.f32");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", lavfi])
            .args(extra)
            .args(["-c:a", "ac3", "-b:a", "192k"])
            .arg(&ac3_path),
        "encode ac3",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&ac3_path)
            .args(["-f", "f32le", "-acodec", "pcm_f32le"])
            .arg(&raw_path),
        "oracle decode",
    );
    let data = std::fs::read(&ac3_path).unwrap();
    let ours = decode_ours(&data, channels);
    let raw = std::fs::read(&raw_path).unwrap();
    let interleaved: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for ch in 0..channels {
        let mut oracle_ch: Vec<f32> = Vec::new();
        let mut i = ch;
        while i < interleaved.len() {
            oracle_ch.push(interleaved[i]);
            i += channels;
        }
        let n = oracle_ch.len().min(ours[ch].len());
        assert!(n > 2000, "{name} ch{ch}: too few samples {n} (ours {} oracle {})", ours[ch].len(), oracle_ch.len());
        // steady-state interior (skip first frame edge effects)
        let lo = 2000;
        let hi = n - 2000;
        let (mut so, mut su, mut soo, mut suu) = (0f64, 0f64, 0f64, 0f64);
        for i in lo..hi {
            let o = oracle_ch[i] as f64;
            let u = ours[ch][i] as f64;
            so += o * u;
            su += u * u;
            soo += o * o;
            suu += 1.0;
        }
        let _ = suu;
        let corr = so / (soo.sqrt() * su.sqrt());
        let gain = so / su.max(1e-30);
        let mut err = 0f64;
        for i in lo..hi {
            let d = oracle_ch[i] as f64 - gain * ours[ch][i] as f64;
            err += d * d;
        }
        let rel = (err / soo.max(1e-30)).sqrt();
        eprintln!("{name} ch{ch}: corr={corr:.5} gain={gain:.4} rel_rms_after_gain={rel:.2e} samples={n}");
        let mut best = (0i32, -2f64);
        for lag in -300i32..300 {
            let (mut sxy, mut sxx) = (0f64, 0f64);
            for i in lo..hi {
                let j = i as i32 + lag;
                if j < 0 || j as usize >= ours[ch].len() { continue; }
                let u = ours[ch][j as usize] as f64;
                sxy += oracle_ch[i] as f64 * u;
                sxx += u * u;
            }
            let r = sxy / sxx.max(1e-30);
            let num: f64 = (lo..hi).map(|i| { let j=i as i32+lag; if j<0||j as usize>=ours[ch].len() {0.0} else { (oracle_ch[i] as f64 - r*ours[ch][j as usize] as f64).powi(2)} }).sum();
            let rel = (num / soo.max(1e-30)).sqrt();
            let score = -rel;
            if score > best.1 { best = (lag, score); }
        }
        assert!(corr > 0.99, "{name} ch{ch}: correlation {corr} too low (sign/phase wrong?)");
        assert!(rel < 0.02, "{name} ch{ch}: rel RMS {rel} too high");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ac3_stereo_sine() {
    check(
        "stereo",
        "sine=frequency=440:sample_rate=48000:duration=0.5",
        2,
        &["-ac", "2"],
    );
}

#[test]
fn ac3_mono_sine() {
    check(
        "mono",
        "sine=frequency=880:sample_rate=44100:duration=0.5",
        1,
        &["-ac", "1"],
    );
}
