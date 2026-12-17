//! Dirac oracle tests: Dirac/VC-2 streams decoded by this crate vs. FFmpeg
//! 9.1's native `dirac` decoder (`-cpuflags 0`, rawvideo output), compared
//! pixel-exact on every plane of every frame.
//!
//! The fixtures are embedded (`include_bytes!`), so the tests are
//! standalone: no ffmpeg binary is needed at test time.
//!
//! Covered:
//! * `vts_profile_main` - the FATE `dirac/vts.profile-main.drc` sample:
//!   core-syntax arithmetic coding, intra and inter pictures, B pictures,
//!   reference frame reordering and delayed output (320x240 4:2:0, 30 frames).
//! * `vts_vc2_low_delay` - the FATE `dirac/vts.profile-vc2-low-delay.drc`
//!   sample: VC-2 low-delay slices with DC prediction (320x240 4:2:0,
//!   30 frames).
//! * `vc2_420p`, `vc2_422p`, `vc2_444p10`, `vc2_420p12` - small streams made
//!   with the FFmpeg VC-2 encoder at 64x48: high-quality (Golomb-coded
//!   slices) syntax, 4:2:0 / 4:2:2 / 4:4:4 chroma, 8 / 10 / 12 bit.
//!
//! Note on `vc2_422p`: the reference is FFmpeg's C output (`-cpuflags 0`);
//! FFmpeg 9.1's own x86 SIMD build differs from its C code by up to 12 on
//! that stream (an upstream SIMD/C discrepancy), and this decoder follows
//! the C reference.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::dirac::DiracDecoder;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{AVFrame, AVPacket};

const AV_PIX_FMT_YUV420P12: i32 = 123;
const AV_PIX_FMT_YUV422P10LE: i32 = 64;

/// (chroma_x_shift, chroma_y_shift, bytes per sample) for the formats the
/// Dirac decoder outputs.
fn plane_layout(format: i32) -> ((usize, usize), usize) {
    match format {
        AV_PIX_FMT_YUV420P => ((1, 1), 1),
        AV_PIX_FMT_YUV422P => ((1, 0), 1),
        AV_PIX_FMT_YUV444P => ((0, 0), 1),
        AV_PIX_FMT_YUV420P10LE => ((1, 1), 2),
        AV_PIX_FMT_YUV422P10LE => ((1, 0), 2),
        AV_PIX_FMT_YUV444P10LE => ((0, 0), 2),
        AV_PIX_FMT_YUV420P12 => ((1, 1), 2),
        other => panic!("unexpected output format {other}"),
    }
}

/// Visible bytes of one decoded frame, plane by plane (row-major, tightly
/// packed).
fn frame_bytes(f: &AVFrame) -> Vec<u8> {
    let ((csx, csy), bps) = plane_layout(f.format);
    let mut out = Vec::new();
    for plane in 0..3 {
        let (sx, sy) = if plane > 0 { (csx, csy) } else { (0, 0) };
        let pw = (f.width as usize >> sx) * bps;
        let ph = f.height as usize >> sy;
        let ls = f.linesize[plane] as usize;
        assert!(ls >= pw);
        let data = f.plane(plane);
        assert!(data.len() >= ls * ph.max(1));
        for y in 0..ph {
            out.extend_from_slice(&data[y * ls..y * ls + pw]);
        }
    }
    out
}

fn frame_size(w: usize, h: usize, format: i32) -> usize {
    let ((csx, csy), bps) = plane_layout(format);
    let luma = w * h * bps;
    let chroma = (w >> csx) * (h >> csy) * bps;
    luma + 2 * chroma
}

/// Split the raw Dirac stream into data units (each starts with a `BBCD`
/// parse-info header) and feed them one by one, draining every output.
fn decode_stream(drc: &[u8]) -> Result<Vec<AVFrame>, i32> {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
    let mut d = DiracDecoder::new();
    d.open(&par)?;
    let mut frames = Vec::new();

    let mut i = 0usize;
    while i + 13 <= drc.len() {
        if drc.get(i..i + 4) != Some(b"BBCD") {
            i += 1;
            continue;
        }
        let size = u32::from_be_bytes([drc[i + 5], drc[i + 6], drc[i + 7], drc[i + 8]]) as usize;
        if size == 0 || i + size > drc.len() {
            i += 4;
            continue;
        }
        d.send_packet(Some(&AVPacket::new(&drc[i..i + size])))?;
        while let Ok(f) = d.receive_frame() {
            frames.push(f);
        }
        i += size;
    }
    d.send_packet(None)?;
    while let Ok(f) = d.receive_frame() {
        frames.push(f);
    }
    Ok(frames)
}

fn compare(frames: &[AVFrame], reference: &[u8], expected_frames: usize) {
    assert_eq!(frames.len(), expected_frames, "frame count");
    let first = &frames[0];
    let fsz = frame_size(first.width as usize, first.height as usize, first.format);
    assert_eq!(reference.len(), fsz * expected_frames, "reference size");

    for (i, f) in frames.iter().enumerate() {
        let got = frame_bytes(f);
        let want = &reference[i * fsz..(i + 1) * fsz];
        assert_eq!(got.len(), want.len(), "frame {i} size");
        let mut first_diff = None;
        let mut maxdiff = 0i32;
        for (k, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            let diff = (*a as i32 - *b as i32).unsigned_abs() as i32;
            if diff != 0 && first_diff.is_none() {
                first_diff = Some((k, *a, *b));
            }
            maxdiff = maxdiff.max(diff);
        }
        assert_eq!(maxdiff, 0, "frame {i} not pixel-exact, first diff {first_diff:?}");
    }
}

#[test]
fn dirac_fate_main_profile() {
    let frames = decode_stream(include_bytes!("dirac/vts_profile_main.drc")).expect("decode");
    compare(&frames, include_bytes!("dirac/vts_profile_main_ref.yuv"), 30);
}

#[test]
fn dirac_fate_vc2_low_delay() {
    let frames = decode_stream(include_bytes!("dirac/vts_vc2_low_delay.drc")).expect("decode");
    compare(&frames, include_bytes!("dirac/vts_vc2_low_delay_ref.yuv"), 30);
}

#[test]
fn dirac_vc2_420p_hq() {
    let frames = decode_stream(include_bytes!("dirac/vc2_420p.drc")).expect("decode");
    compare(&frames, include_bytes!("dirac/vc2_420p_ref.yuv"), 2);
}

#[test]
fn dirac_vc2_422p() {
    let frames = decode_stream(include_bytes!("dirac/vc2_422p.drc")).expect("decode");
    compare(&frames, include_bytes!("dirac/vc2_422p_ref.yuv"), 2);
}

#[test]
fn dirac_vc2_444p10() {
    let frames = decode_stream(include_bytes!("dirac/vc2_444p10.drc")).expect("decode");
    compare(&frames, include_bytes!("dirac/vc2_444p10_ref.yuv"), 2);
}

#[test]
fn dirac_vc2_420p12() {
    let frames = decode_stream(include_bytes!("dirac/vc2_420p12.drc")).expect("decode");
    compare(&frames, include_bytes!("dirac/vc2_420p12_ref.yuv"), 2);
}

#[test]
fn dirac_garbage_and_truncation() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
    let mut d = DiracDecoder::new();
    d.open(&par).unwrap();
    // Garbage must be rejected (or ignored), never panic.
    let garbage = [0xdeu8, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33];
    let _ = d.send_packet(Some(&AVPacket::new(&garbage)));
    let _ = d.receive_frame();

    // Truncated valid stream: every prefix cut must be survivable.
    let drc = include_bytes!("dirac/vc2_420p.drc");
    let mut s = 0x1234_5678u32;
    for _ in 0..8 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let cut = (s as usize) % drc.len();
        let mut d = DiracDecoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&drc[..cut])));
        let _ = d.receive_frame();
        let _ = d.send_packet(None);
        let _ = d.receive_frame();
    }
}

#[test]
fn dirac_flush_semantics() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
    let mut d = DiracDecoder::new();
    d.open(&par).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);
    let drc = include_bytes!("dirac/vc2_420p.drc");
    let mut i = 0usize;
    let mut n = 0;
    while i + 13 <= drc.len() {
        if drc.get(i..i + 4) != Some(b"BBCD") {
            i += 1;
            continue;
        }
        let size = u32::from_be_bytes([drc[i + 5], drc[i + 6], drc[i + 7], drc[i + 8]]) as usize;
        if size == 0 || i + size > drc.len() {
            i += 4;
            continue;
        }
        d.send_packet(Some(&AVPacket::new(&drc[i..i + size]))).unwrap();
        while d.receive_frame().is_ok() {
            n += 1;
        }
        i += size;
        if n >= 1 {
            break;
        }
    }
    assert!(n >= 1);
    d.send_packet(None).unwrap();
    while d.receive_frame().is_ok() {}
    assert_eq!(d.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}
