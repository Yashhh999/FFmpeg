//! End-to-end oracle tests: run the rustmpeg `ffmpeg` binary and the system
//! FFmpeg 9.1 binary with the *same argv* on the same generated inputs, then
//! compare output files.
//!
//! Comparison policy (documented limits of the current port):
//! - rawvideo round-trips and RGB24 -> PPM are byte-identical.
//! - WAV PCM output differs from the oracle only by the muxer-written
//!   `LIST/INFO` chunk (and, for float PCM, the `fact` chunk payload), so the
//!   `fmt `/`data` chunk payloads are compared byte-identically and the
//!   s16 file is compared after stripping `LIST` from the oracle.
//! - PNG output is not byte-identical (different deflate/filter choices),
//!   but the decoded pixels must match for an RGB24 input.
//! - `-vf scale` output has the same dimensions but different pixels until
//!   the swscale port is bit-exact; only geometry is asserted.
//!
//! System `ffmpeg` is located on PATH; when it is unavailable the oracle
//! tests print a note and return without failing so the suite stays usable
//! on machines without the reference binary.

use std::path::{Path, PathBuf};
use std::process::Command;

fn oracle_ffmpeg() -> Option<PathBuf> {
    let out = Command::new("ffmpeg").arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    // Echo the version once so the test log records the oracle build.
    let text = String::from_utf8_lossy(&out.stdout);
    eprintln!("oracle: {}", text.lines().next().unwrap_or("ffmpeg"));
    Some(PathBuf::from("ffmpeg"))
}

fn our_ffmpeg() -> &'static str {
    env!("CARGO_BIN_EXE_ffmpeg")
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-oracle-{}", std::process::id()));
    let dir = dir.join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(exe: &Path, args: &[&str]) -> std::process::Output {
    let out = Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()));
    out
}

/// Clone an argv and swap the output file (always the last argument) so the
/// oracle runs the exact same command as our CLI.
fn replace_last<'a>(args: &[&'a str], new_last: &'a str) -> Vec<&'a str> {
    let mut v = args.to_vec();
    let n = v.len();
    v[n - 1] = new_last;
    v
}

// ------------------------------------------------------------------ fixtures

/// Minimal canonical PCM WAV writer (RIFF/WAVE, fmt 16 bytes, data).
fn write_wav(path: &Path, samples: &[i16], rate: u32, channels: u16) {
    let data_len = (samples.len() * 2) as u32;
    let block_align = channels * 2;
    let byte_rate = rate * u32::from(block_align);
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&byte_rate.to_le_bytes());
    b.extend_from_slice(&block_align.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes()); // bits
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

/// Deterministic YUV420P frame data (flat planes with a gradient).
fn yuv420p_data(w: usize, h: usize, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(w * h * 3 / 2 * n);
    for k in 0..n {
        for y in 0..h {
            for x in 0..w {
                v.push(((x * 3 + y * 5 + k * 7) % 256) as u8);
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                v.push((128 + (x + y + k) % 32) as u8);
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                v.push((64 + (x * 2 + y + k) % 32) as u8);
            }
        }
    }
    v
}

fn rgb24_data(w: usize, h: usize, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(w * h * 3 * n);
    for k in 0..n {
        for y in 0..h {
            for x in 0..w {
                v.push(((x * 9 + k) % 256) as u8);
                v.push(((y * 7 + k) % 256) as u8);
                v.push(((x + y) % 256) as u8);
            }
        }
    }
    v
}

// ------------------------------------------------------------------ WAV chunk parsing

#[derive(Debug, Clone)]
struct Chunk {
    tag: [u8; 4],
    payload: Vec<u8>,
}

fn parse_wav_chunks(data: &[u8]) -> Vec<Chunk> {
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let mut pos = 12usize;
    let mut out = Vec::new();
    while pos + 8 <= data.len() {
        let tag: [u8; 4] = data[pos..pos + 4].try_into().unwrap();
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let end = (pos + 8 + size).min(data.len());
        out.push(Chunk {
            tag,
            payload: data[pos + 8..end].to_vec(),
        });
        pos += 8 + size + (size & 1);
    }
    out
}

fn chunk<'a>(chunks: &'a [Chunk], tag: &[u8; 4]) -> Option<&'a Chunk> {
    chunks.iter().find(|c| &c.tag == tag)
}

/// Rebuild a RIFF/WAVE file without LIST chunks (the oracle's INFO metadata).
fn strip_list(data: &[u8]) -> Vec<u8> {
    let chunks = parse_wav_chunks(data);
    let mut body = Vec::new();
    for c in &chunks {
        if &c.tag == b"LIST" {
            continue;
        }
        body.extend_from_slice(&c.tag);
        body.extend_from_slice(&(c.payload.len() as u32).to_le_bytes());
        body.extend_from_slice(&c.payload);
        if c.payload.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&body);
    out
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .or_else(|| {
            if a.len() != b.len() {
                Some(a.len().min(b.len()))
            } else {
                None
            }
        })
}

fn assert_bytes_eq(what: &str, ours: &[u8], oracle: &[u8]) {
    if let Some(i) = first_diff(ours, oracle) {
        panic!(
            "{what}: first difference at byte {i} (ours len {}, oracle len {}): ours={:02x?} oracle={:02x?}",
            ours.len(),
            oracle.len(),
            &ours[i.saturating_sub(4)..(i + 8).min(ours.len())],
            &oracle[i.saturating_sub(4)..(i + 8).min(oracle.len())]
        );
    }
}

// ------------------------------------------------------------------ tests

#[test]
fn wav_to_wav_pcm_s16_matches_oracle_after_list_strip() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("wav_s16");
    let input = dir.join("in.wav");
    let samples: Vec<i16> = (0..800)
        .map(|i| (((i as f64) * 0.1).sin() * 12000.0) as i16)
        .collect();
    write_wav(&input, &samples, 8000, 1);
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.wav"),
        dir.join("oracle.wav"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        inp,
        "-c:a",
        "pcm_s16le",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let ours = std::fs::read(&ours_out).unwrap();
    let oracle_data = std::fs::read(&oracle_out).unwrap();
    // The oracle muxer writes a LIST/INFO metadata chunk ours does not.
    assert_bytes_eq("wav_s16 after LIST strip", &ours, &strip_list(&oracle_data));
    // And the sample payloads agree regardless of container metadata.
    let oc = parse_wav_chunks(&oracle_data);
    let uc = parse_wav_chunks(&ours);
    assert_eq!(
        chunk(&uc, b"fmt ").unwrap().payload,
        chunk(&oc, b"fmt ").unwrap().payload
    );
    assert_eq!(
        chunk(&uc, b"data").unwrap().payload,
        chunk(&oc, b"data").unwrap().payload
    );
}

#[test]
fn wav_to_wav_pcm_f32_matches_oracle_sample_payload() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("wav_f32");
    let input = dir.join("in.wav");
    let samples: Vec<i16> = (0..400).map(|i| ((i * 37) % 1000) as i16 - 500).collect();
    write_wav(&input, &samples, 8000, 1);
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.wav"),
        dir.join("oracle.wav"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        inp,
        "-c:a",
        "pcm_f32le",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let oc = parse_wav_chunks(&std::fs::read(&oracle_out).unwrap());
    let uc = parse_wav_chunks(&std::fs::read(&ours_out).unwrap());
    assert_bytes_eq(
        "wav_f32 fmt payload",
        &chunk(&uc, b"fmt ").unwrap().payload,
        &chunk(&oc, b"fmt ").unwrap().payload,
    );
    assert_bytes_eq(
        "wav_f32 data payload",
        &chunk(&uc, b"data").unwrap().payload,
        &chunk(&oc, b"data").unwrap().payload,
    );
}

#[test]
fn rawvideo_yuv420p_roundtrip_is_byte_identical() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("rt420");
    let input = dir.join("in.yuv");
    std::fs::write(&input, yuv420p_data(64, 48, 3)).unwrap();
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.yuv"),
        dir.join("oracle.yuv"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "64x48",
        "-r",
        "10",
        "-i",
        inp,
        "-f",
        "rawvideo",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_bytes_eq(
        "rawvideo yuv420p",
        &std::fs::read(&ours_out).unwrap(),
        &std::fs::read(&oracle_out).unwrap(),
    );
}

#[test]
fn rawvideo_rgb24_to_ppm_is_byte_identical() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("ppm");
    let input = dir.join("in.rgb");
    std::fs::write(&input, rgb24_data(32, 24, 1)).unwrap();
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.ppm"),
        dir.join("oracle.ppm"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "32x24",
        "-r",
        "10",
        "-i",
        inp,
        "-frames:v",
        "1",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_bytes_eq(
        "rgb24 -> ppm",
        &std::fs::read(&ours_out).unwrap(),
        &std::fs::read(&oracle_out).unwrap(),
    );
}

#[test]
fn rawvideo_rgb24_to_png_decodes_to_same_pixels() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("png_rgb");
    let input = dir.join("in.rgb");
    std::fs::write(&input, rgb24_data(32, 24, 1)).unwrap();
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.png"),
        dir.join("oracle.png"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "32x24",
        "-r",
        "10",
        "-i",
        inp,
        "-frames:v",
        "1",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    // PNG bytes are not identical (encoder implementation choices), but PNG
    // is lossless so the decoded pixels must match exactly.
    let ours = rustmpeg_codecs_image::decode_png(&std::fs::read(&ours_out).unwrap()).unwrap();
    let oracle = rustmpeg_codecs_image::decode_png(&std::fs::read(&oracle_out).unwrap()).unwrap();
    assert_eq!((ours.width, ours.height), (oracle.width, oracle.height));
    assert_eq!(ours.format, oracle.format);
    assert_bytes_eq("png decoded pixels", ours.plane(0), oracle.plane(0));
}

#[test]
fn rawvideo_yuv420p_to_png_negotiates_rgb24() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("png_neg");
    let input = dir.join("in.yuv");
    std::fs::write(&input, yuv420p_data(64, 48, 1)).unwrap();
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.png"),
        dir.join("oracle.png"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "64x48",
        "-r",
        "10",
        "-i",
        inp,
        "-frames:v",
        "1",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed (format negotiation): {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    // Format negotiation must reach RGB24 like the oracle's auto-inserted
    // scale. Pixel values are not compared: the yuv->rgb colour conversion is
    // in rustmpeg-swscale, which is not bit-exact with libswscale yet.
    let ours = rustmpeg_codecs_image::decode_png(&std::fs::read(&ours_out).unwrap()).unwrap();
    let oracle = rustmpeg_codecs_image::decode_png(&std::fs::read(&oracle_out).unwrap()).unwrap();
    assert_eq!((ours.width, ours.height), (64, 48));
    assert_eq!((oracle.width, oracle.height), (64, 48));
    assert_eq!(ours.format, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24);
}

#[test]
fn vf_null_roundtrip_is_byte_identical() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("vf_null");
    let input = dir.join("in.yuv");
    std::fs::write(&input, yuv420p_data(32, 16, 2)).unwrap();
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.yuv"),
        dir.join("oracle.yuv"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "32x16",
        "-r",
        "5",
        "-i",
        inp,
        "-vf",
        "null",
        "-f",
        "rawvideo",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_bytes_eq(
        "vf null",
        &std::fs::read(&ours_out).unwrap(),
        &std::fs::read(&oracle_out).unwrap(),
    );
}

#[test]
fn vf_scale_geometry_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("vf_scale");
    let input = dir.join("in.yuv");
    std::fs::write(&input, yuv420p_data(64, 48, 2)).unwrap();
    let (inp, ours_out, oracle_out) = (
        input.to_str().unwrap(),
        dir.join("ours.yuv"),
        dir.join("oracle.yuv"),
    );
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "64x48",
        "-r",
        "10",
        "-i",
        inp,
        "-vf",
        "scale=32:24",
        "-f",
        "rawvideo",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let oargs = replace_last(&args, oracle_out.to_str().unwrap());
    let r = run(&oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let ours = std::fs::read(&ours_out).unwrap();
    let oracle_data = std::fs::read(&oracle_out).unwrap();
    // Same frame geometry (2 frames of 32x24 yuv420p); pixel bytes are not
    // compared because the swscale port is not bit-exact with libswscale.
    assert_eq!(ours.len(), oracle_data.len());
    assert_eq!(ours.len(), 2 * 32 * 24 * 3 / 2);
}
