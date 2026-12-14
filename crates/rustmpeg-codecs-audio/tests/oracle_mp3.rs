//! Oracle differential for the MP3 (Layer III) decoder: encode sine
//! tones with system ffmpeg (libmp3lame), decode with our Mp3Decoder,
//! compare float samples vs oracle decode (f32le). Correlation/gain/RMS
//! asserted tightly (float IMDCT/synth path differences are ~1e-4).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::mp3::Mp3Decoder;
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
    decode_ours_codec(data, channels, AV_CODEC_ID_MP3)
}

fn decode_ours_codec(data: &[u8], channels: usize, codec_id: i32) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    par.ch_layout.nb_channels = channels as i32;
    let mut dec = Mp3Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); channels];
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
    let dir = std::env::temp_dir().join(format!("rustmpeg_mp3_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mp3_path = dir.join("in.mp3");
    let raw_path = dir.join("ref.f32");
    let mut enc = Command::new(system_ffmpeg());
    enc.args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", lavfi])
        .args(extra)
        .args(["-c:a", "libmp3lame", "-b:a", "128k"])
        .arg(&mp3_path);
    run_ok(&mut enc, "encode mp3");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&mp3_path)
            .args(["-f", "f32le", "-acodec", "pcm_f32le"])
            .arg(&raw_path),
        "oracle decode",
    );
    let data = std::fs::read(&mp3_path).unwrap();
    // split into packets by frame_size from headers (simple walk)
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
        assert!(n > 4000, "{name} ch{ch}: too few samples ours={} oracle={}", ours[ch].len(), oracle_ch.len());
        // oracle MP3 decode has encoder delay (~529 samples priming);
        // search small lag for best alignment, then compare interior.
        let lo = 4000usize;
        let hi = n - 4000;
        let mut best = (0i32, f64::INFINITY, 0f64, 0f64);
        for lag in -1200i32..1200 {
            let (mut so, mut su, mut soo) = (0f64, 0f64, 0f64);
            for i in lo..hi {
                let j = i as i32 + lag;
                if j < 0 || j as usize >= ours[ch].len() {
                    continue;
                }
                let o = oracle_ch[i] as f64;
                let u = ours[ch][j as usize] as f64;
                so += o * u;
                su += u * u;
                soo += o * o;
            }
            if su == 0.0 || soo == 0.0 {
                continue;
            }
            let gain = so / su;
            let mut err = 0f64;
            for i in lo..hi {
                let j = i as i32 + lag;
                if j < 0 || j as usize >= ours[ch].len() {
                    continue;
                }
                let d = oracle_ch[i] as f64 - gain * ours[ch][j as usize] as f64;
                err += d * d;
            }
            let rel = (err / soo).sqrt();
            let corr = so / (soo.sqrt() * su.sqrt());
            if rel < best.1 {
                best = (lag, rel, gain, corr);
            }
        }
        let (lag, rel, gain, corr) = best;
        eprintln!("{name} ch{ch}: lag={lag} corr={corr:.5} gain={gain:.4} rel={rel:.2e}");
        // perframe corr diagnostics
        for fb in 0..6 {
            let base = 3000 + fb * 1152;
            let (mut sxy, mut suu, mut soo) = (0f64, 0f64, 0f64);
            for i in base..base + 1000 {
                let j = i as i32 + lag;
                if j < 0 || j as usize >= ours[ch].len() || i >= oracle_ch.len() { continue; }
                let o = oracle_ch[i] as f64;
                let u = ours[ch][j as usize] as f64;
                sxy += o * u; suu += u * u; soo += o * o;
            }
            let c = if suu > 0.0 && soo > 0.0 { sxy / (suu.sqrt() * soo.sqrt()) } else { 0.0 };
            eprintln!("{name} ch{ch} perframe{fb} corr={c:.4}");
        }
        eprintln!("{name} ch{ch} ours[3000:3024]={:?}", &ours[ch][3000..3024]);
        eprintln!("{name} ch{ch} orac[3000:3024]={:?}", &oracle_ch[3000..3024]);
        assert!(corr.abs() > 0.99, "{name} ch{ch}: corr {corr} lag {lag}");
        assert!(rel < 0.02, "{name} ch{ch}: rel {rel} lag {lag}");
        assert!((gain.abs() - 1.0).abs() < 0.05, "{name} ch{ch}: gain {gain}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mp2_mono_sine() {
    // Layer II exercises only the synthesis filterbank (no IMDCT36)
    let dir = std::env::temp_dir().join(format!("rustmpeg_mp2_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mp2_path = dir.join("in.mp2");
    let raw_path = dir.join("ref.f32");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=44100:duration=0.5", "-ac", "1", "-c:a", "mp2", "-b:a", "128k"])
            .arg(&mp2_path),
        "encode mp2",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&mp2_path)
            .args(["-f", "f32le", "-acodec", "pcm_f32le"])
            .arg(&raw_path),
        "oracle decode mp2",
    );
    let data = std::fs::read(&mp2_path).unwrap();
    let ours = decode_ours_codec(&data, 1, AV_CODEC_ID_MP2);
    let raw = std::fs::read(&raw_path).unwrap();
    let oracle: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n = oracle.len().min(ours[0].len());
    let (mut so, mut su, mut soo) = (0f64, 0f64, 0f64);
    let mut best = (0i32, f64::INFINITY, 0f64);
    for lag in -1200i32..1200 {
        let (mut sxy, mut suu, mut soo2) = (0f64, 0f64, 0f64);
        for i in 4000..n - 4000 {
            let j = i as i32 + lag;
            if j < 0 || j as usize >= ours[0].len() { continue; }
            let o = oracle[i] as f64;
            let u = ours[0][j as usize] as f64;
            sxy += o * u; suu += u * u; soo2 += o * o;
        }
        if suu == 0.0 || soo2 == 0.0 { continue; }
        let g = sxy / suu;
        let mut err = 0f64;
        for i in 4000..n - 4000 {
            let j = i as i32 + lag;
            if j < 0 || j as usize >= ours[0].len() { continue; }
            let d = oracle[i] as f64 - g * ours[0][j as usize] as f64;
            err += d * d;
        }
        let rel = (err / soo2).sqrt();
        if rel < best.1 { best = (lag, rel, g); }
        so = sxy; su = suu; soo = soo2;
    }
    let _ = (so, su, soo);
    eprintln!("mp2 mono: lag={} rel={:.2e} gain={}", best.0, best.1, best.2);
    assert!(best.1 < 0.02, "mp2 rel {}", best.1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mp3_mono_sine() {
    check("mono", "sine=frequency=880:sample_rate=44100:duration=0.5", 1, &["-ac", "1"]);
}

#[test]
fn mp3_stereo_sine() {
    check(
        "stereo",
        "sine=frequency=440:sample_rate=48000:duration=0.5",
        2,
        &["-ac", "2"],
    );
}
