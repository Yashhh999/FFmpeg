//! Oracle test for the baseline JPEG encoder: encode synthetic
//! frames, decode with system ffmpeg into rawvideo and assert
//! per-plane mean absolute difference < 8, then decode with our
//! own `MjpegDecoder` and assert the Y-plane MAD < 8.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_video::mjpeg::MjpegDecoder;
use rustmpeg_codecs_video::mjpeg_enc::JpegEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::io::Write;
use std::process::{Command, Stdio};

fn mad(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "plane length mismatch");
    let sum: usize = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (i32::from(x) - i32::from(y)).unsigned_abs() as usize)
        .sum();
    sum as f64 / a.len().max(1) as f64
}

fn plane_sizes(w: i32, h: i32) -> [usize; 3] {
    let cw = ((w + 1) / 2) as usize;
    let ch = ((h + 1) / 2) as usize;
    [(w * h) as usize, cw * ch, cw * ch]
}

/// Build a smooth-gradient frame in `format` (yuvj420p or yuv420p).
/// Returns the frame and its three tight planes.
fn synthetic_frame(w: i32, h: i32, format: i32) -> (AVFrame, Vec<u8>, Vec<u8>, Vec<u8>) {
    let limited = format == AV_PIX_FMT_YUV420P;
    let (wu, hu) = (((w + 1) / 2) as usize, ((h + 1) / 2) as usize);
    let mut y = vec![0u8; (w * h) as usize];
    for row in 0..h as usize {
        for col in 0..w as usize {
            // Smooth diagonal gradient, no wrap-around discontinuities.
            let v = if limited {
                32 + col * 160 / w as usize + row * 32 / h as usize // <= 231
            } else {
                (24 + col * 180 / w as usize + row * 48 / h as usize).min(255)
            };
            y[row * w as usize + col] = v as u8;
        }
    }
    let mut u = vec![0u8; wu * hu];
    let mut v = vec![0u8; wu * hu];
    for row in 0..hu {
        for col in 0..wu {
            u[row * wu + col] = if limited {
                (112 + col * 32 / wu.max(1)) as u8
            } else {
                (96 + col * 40 / wu.max(1)) as u8
            };
            v[row * wu + col] = if limited {
                (144 - row * 32 / hu.max(1)) as u8
            } else {
                (180 - row * 48 / hu.max(1)) as u8
            };
        }
    }
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = format;
    f.linesize[0] = w;
    f.linesize[1] = wu as i32;
    f.linesize[2] = wu as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&y));
    f.buf[1] = Some(AVBuffer::from_bytes(&u));
    f.buf[2] = Some(AVBuffer::from_bytes(&v));
    (f, y, u, v)
}

/// Decode `encoded` with the system ffmpeg to raw `pix_fmt`.
/// Returns None when no system ffmpeg is available.
fn ffmpeg_decode(encoded: &[u8], pix_fmt: &str) -> Option<Vec<u8>> {
    // Resolve the *system* ffmpeg explicitly: `cargo test` puts the
    // workspace target directory on PATH/search paths, and this
    // workspace builds its own `ffmpeg`-named CLI there, which would
    // shadow the system tool. An $FFMPEG override wins; otherwise
    // take the first PATH hit outside any `target` directory.
    let ffmpeg_prog = std::env::var_os("FFMPEG").unwrap_or_else(|| {
        let exe_name = if cfg!(windows) {
            "ffmpeg.exe"
        } else {
            "ffmpeg"
        };
        for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
            let candidate = dir.join(exe_name);
            let in_target = candidate.components().any(|c| c.as_os_str() == "target");
            if !in_target && candidate.is_file() {
                return candidate.into_os_string();
            }
        }
        std::ffi::OsString::from("ffmpeg")
    });
    let mut child = match Command::new(&ffmpeg_prog)
        .args([
            "-v", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("ffmpeg not found on PATH; skipping external oracle decode");
            return None;
        }
        Err(e) => panic!("failed to spawn ffmpeg: {e}"),
    };
    {
        let mut stdin = child.stdin.take().expect("ffmpeg stdin");
        stdin.write_all(encoded).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "ffmpeg failed ({}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    Some(out.stdout)
}

/// Assert each plane of `raw` is within MAD 8 of the reference planes.
fn assert_planes_close(raw: &[u8], w: i32, h: i32, refs: [&[u8]; 3]) {
    let sizes = plane_sizes(w, h);
    let expected: usize = sizes.iter().sum();
    assert!(
        raw.len() >= expected,
        "decoded {} bytes < one frame ({expected})",
        raw.len()
    );
    let mut off = 0usize;
    for (name, (src, &sz)) in ["Y", "U", "V"].iter().zip(refs.iter().zip(&sizes)) {
        let m = mad(src, &raw[off..off + sz]);
        assert!(m < 8.0, "{name} MAD {m} >= 8");
        off += sz;
    }
}

fn decode_ours(encoded: &[u8], w: i32, h: i32) -> AVFrame {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG);
    par.width = w;
    par.height = h;
    par.format = AV_PIX_FMT_YUVJ420P;
    let mut dec = MjpegDecoder::new();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(encoded);
    dec.send_packet(Some(&pkt)).unwrap();
    dec.receive_frame().unwrap()
}

#[test]
fn jpeg_encode_ffmpeg_oracle() {
    let (w, h) = (64i32, 48i32);
    let (frame, y, u, v) = synthetic_frame(w, h, AV_PIX_FMT_YUVJ420P);
    let enc = JpegEncoder::with_quality(90);
    let encoded = enc.encode(&frame);
    assert!(!encoded.is_empty(), "encoder produced no output");
    assert_eq!(&encoded[..2], &[0xFF, 0xD8], "missing SOI");
    assert_eq!(&encoded[encoded.len() - 2..], &[0xFF, 0xD9], "missing EOI");

    // --- decode with our own MjpegDecoder: Y-plane MAD < 8 -----------
    let dec = decode_ours(&encoded, w, h);
    assert_eq!((dec.width, dec.height), (w, h));
    let m = mad(&y, dec.plane(0));
    assert!(m < 8.0, "our decoder Y MAD {m} >= 8");

    // --- decode with system ffmpeg: per-plane MAD < 8 -----------------
    if let Some(raw) = ffmpeg_decode(&encoded, "yuvj420p") {
        assert_planes_close(&raw, w, h, [&y, &u, &v]);
    }

    // Encoder trait path also yields a valid stream.
    let mut enc2 = JpegEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG);
    par.width = w;
    par.height = h;
    par.format = AV_PIX_FMT_YUVJ420P;
    enc2.open(&par).unwrap();
    enc2.send_frame(Some(&frame)).unwrap();
    let pkt = enc2.receive_packet().unwrap();
    assert_eq!(&pkt.data()[..2], &[0xFF, 0xD8]);
}

#[test]
fn jpeg_encode_quality_extremes_ffmpeg_accepts() {
    let (w, h) = (64i32, 48i32);
    let (frame, y, u, v) = synthetic_frame(w, h, AV_PIX_FMT_YUVJ420P);
    for quality in [1u8, 100u8] {
        let encoded = JpegEncoder::with_quality(quality).encode(&frame);
        assert_eq!(&encoded[..2], &[0xFF, 0xD8], "q{quality} missing SOI");
        if let Some(raw) = ffmpeg_decode(&encoded, "yuvj420p") {
            if quality == 100 {
                assert_planes_close(&raw, w, h, [&y, &u, &v]);
            } else {
                // q1 is maximally lossy; ffmpeg must still accept the
                // stream and produce a full frame.
                let expected: usize = plane_sizes(w, h).iter().sum();
                assert!(raw.len() >= expected, "q1 output too short");
            }
        }
    }
}

#[test]
fn jpeg_encode_odd_dims_ffmpeg() {
    let (w, h) = (13i32, 11i32);
    let (frame, y, u, v) = synthetic_frame(w, h, AV_PIX_FMT_YUVJ420P);
    let encoded = JpegEncoder::with_quality(90).encode(&frame);
    let dec = decode_ours(&encoded, w, h);
    assert_eq!((dec.width, dec.height), (w, h));
    assert!(mad(&y, dec.plane(0)) < 8.0);
    if let Some(raw) = ffmpeg_decode(&encoded, "yuvj420p") {
        assert_planes_close(&raw, w, h, [&y, &u, &v]);
    }
}

#[test]
fn jpeg_encode_limited_range_ffmpeg() {
    let (w, h) = (64i32, 48i32);
    let (frame, y, u, v) = synthetic_frame(w, h, AV_PIX_FMT_YUV420P);
    let encoded = JpegEncoder::with_quality(90).encode(&frame);
    assert_eq!(&encoded[..2], &[0xFF, 0xD8]);
    // Decoding back to limited-range yuv420p must land close to the
    // limited-range input (the encoder level-shifts to full range
    // for the JPEG stream, ffmpeg shifts back on output here).
    if let Some(raw) = ffmpeg_decode(&encoded, "yuv420p") {
        assert_planes_close(&raw, w, h, [&y, &u, &v]);
    }
}
