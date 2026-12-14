//! Oracle differential test for the FLAC *encoder*: encode generated
//! signals with `FlacEncoder`, then decode (1) with the system `ffmpeg`
//! binary (on PATH) to s16le raw and (2) with our own `FlacDecoder`,
//! asserting sample-exact equality in both cases. No fixtures needed.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{ChannelLayout, AVCodecParameters};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::flac::FlacDecoder;
use rustmpeg_codecs_audio::FlacEncoder;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn sine(n: usize, freq: f64, sample_rate: i32, amp: f64, phase: f64) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let t = (i as f64) * 2.0 * std::f64::consts::PI * freq / sample_rate as f64 + phase;
            (amp * t.sin()).round().clamp(-32768.0, 32767.0) as i16
        })
        .collect()
}

fn decode_own(stream: &[u8], channels: usize, sample_rate: i32) -> Vec<Vec<i16>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC);
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout {
        mask: if channels == 1 { 0x4 } else { 0x3 },
        nb_channels: channels as i32,
    };
    let mut dec = FlacDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(stream))).unwrap();
    let mut out: Vec<Vec<i16>> = vec![Vec::new(); channels];
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels as usize, channels);
                for c in 0..channels {
                    let plane = f.plane(c);
                    for chunk in plane.chunks_exact(2) {
                        out[c].push(i16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("own decoder error {e}"),
        }
    }
    out
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolve the *system* ffmpeg: `cargo test` puts the workspace target
/// directory on the search path and this workspace builds its own
/// `ffmpeg`-named CLI there, shadowing the system tool. `$FFMPEG` wins;
/// otherwise take the first PATH hit outside any `target` directory.
fn system_ffmpeg() -> std::ffi::OsString {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return p;
    }
    let exe_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(exe_name);
        let in_target = candidate.components().any(|c| c.as_os_str() == "target");
        if !in_target && candidate.is_file() {
            return candidate.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH (or set $FFMPEG)");
}

fn decode_ffmpeg(stream: &[u8], channels: usize, sample_rate: i32) -> Vec<i16> {
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir();
    let stem = format!(
        "rustmpeg_flac_enc_{}_{}",
        std::process::id(),
        id
    );
    let flac_path = dir.join(format!("{stem}.flac"));
    let raw_path = dir.join(format!("{stem}.raw"));
    std::fs::write(&flac_path, stream).unwrap();
    let output = Command::new(system_ffmpeg())
        .args([
            "-v",
            "error",
            "-y",
            "-i",
        ])
        .arg(&flac_path)
        .args(["-f", "s16le", "-acodec", "pcm_s16le", "-ac"])
        .arg(channels.to_string())
        .arg("-ar")
        .arg(sample_rate.to_string())
        .arg(&raw_path)
        .output()
        .expect("system ffmpeg must be on PATH");
    assert!(
        output.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let _ = std::fs::remove_file(&flac_path);
    let _ = std::fs::remove_file(&raw_path);
    raw.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn interleave(planar: &[Vec<i16>]) -> Vec<i16> {
    let channels = planar.len();
    let n = planar.first().map_or(0, Vec::len);
    let mut out = Vec::with_capacity(n * channels);
    for i in 0..n {
        for c in 0..channels {
            out.push(planar[c][i]);
        }
    }
    out
}

fn assert_both_exact(stream: &[u8], planar: &[Vec<i16>], sample_rate: i32) {
    assert_eq!(&stream[0..4], b"fLaC");
    let own = decode_own(stream, planar.len(), sample_rate);
    assert_eq!(own, planar, "own decoder mismatch");
    let via_ffmpeg = decode_ffmpeg(stream, planar.len(), sample_rate);
    assert_eq!(via_ffmpeg, interleave(planar), "ffmpeg decode mismatch");
}

#[test]
fn mono_sine_exact() {
    let sr = 44100;
    let left = sine(10_000, 440.0, sr, 12_000.0, 0.0);
    let stream = FlacEncoder::new().encode(&left, 1, sr);
    // Lossless compression of a sine must actually shrink.
    assert!(stream.len() < left.len() * 2, "stream not compressed: {} bytes", stream.len());
    assert_both_exact(&stream, &[left], sr);
}

#[test]
fn stereo_sine_exact() {
    let sr = 48000;
    let n = 9000;
    let left = sine(n, 440.0, sr, 10_000.0, 0.0);
    let right = sine(n, 659.25, sr, 8_000.0, 0.7);
    let mut planar = left.clone();
    planar.extend_from_slice(&right);
    let stream = FlacEncoder::new().encode(&planar, 2, sr);
    assert!(stream.len() < planar.len() * 2, "stream not compressed: {} bytes", stream.len());
    assert_both_exact(&stream, &[left, right], sr);
}

#[test]
fn silence_noise_and_tiny_exact() {
    let sr = 22050;
    // Silence (constant-subframe path).
    let silence = vec![0i16; 5000];
    let stream = FlacEncoder::new().encode(&silence, 1, sr);
    assert_both_exact(&stream, &[silence], sr);

    // Deterministic full-range pseudo-noise (Rice escape path territory).
    let mut state: u32 = 0x1234_5678;
    let noise: Vec<i16> = (0..5000)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as u16 as i16
        })
        .collect();
    let stream = FlacEncoder::new().encode(&noise, 1, sr);
    assert_both_exact(&stream, &[noise], sr);

    // Tiny inputs: odd block sizes exercise the explicit-blocksize codes.
    for n in [1usize, 2, 3, 17, 100, 4097] {
        let sig: Vec<i16> = (0..n)
            .map(|i| ((i as i32 * 997) % 20001 - 10000) as i16)
            .collect();
        let stream = FlacEncoder::new().encode(&sig, 1, sr);
        assert_both_exact(&stream, &[sig], sr);
    }
}

#[test]
fn encoder_trait_roundtrip() {
    use rustmpeg_codec_core::traits::Encoder as _;
    let sr = 44100;
    let source = sine(4500, 330.0, sr, 9000.0, 0.0);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC);
    par.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
    par.sample_rate = sr;
    par.ch_layout = ChannelLayout {
        mask: 0x4,
        nb_channels: 1,
    };
    let mut enc = FlacEncoder::new();
    enc.open(&par).unwrap();
    assert_eq!(enc.codec_id(), AV_CODEC_ID_FLAC);
    assert_eq!(enc.name(), "flac");

    let mut stream: Vec<u8> = Vec::new();
    let drain = |enc: &mut FlacEncoder, stream: &mut Vec<u8>, done: bool| loop {
        match enc.receive_packet() {
            Ok(p) => stream.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EAGAIN && !done => break,
            Err(e) if e == AVERROR_EOF && done => break,
            Err(e) => panic!("encoder receive_packet error {e}"),
        }
    };
    for chunk in source.chunks(1000) {
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
        frame.channels = 1;
        frame.sample_rate = sr;
        frame.nb_samples = chunk.len() as i32;
        let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        enc.send_frame(Some(&frame)).unwrap();
        drain(&mut enc, &mut stream, false);
    }
    enc.send_frame(None).unwrap();
    drain(&mut enc, &mut stream, true);
    assert_both_exact(&stream, &[source], sr);
}
