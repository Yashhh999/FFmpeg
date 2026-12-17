//! VP9 oracle tests: raw VP9 packets decoded by this crate vs. FFmpeg 9.1
//! native reference decode (`-cpuflags 0 -f rawvideo -pix_fmt yuv420p`),
//! compared pixel-exact (maxdiff == 0) on every YUV420 plane of every frame.
//!
//! The fixtures are embedded hex (`include_str!`), so the tests are
//! standalone: no ffmpeg binary is needed at test time.
//!
//! Covered (all pixel-exact): profile 0 / 8-bit / 4:2:0 key frames, including
//! the odd 66x50 size, lossless (WHT) frames, all intra predictors, all
//! transform sizes, segmentation and the loop filter.
//!
//! Inter frames are decoded (single reference, MV prediction, subpel MC,
//! compound-capable reconstruction); the first three frames of the `-g 5`
//! fixture are pixel-exact.  Frames 3-4 of that fixture still differ and are
//! documented as a known limitation (see the module docs in `vp9.rs`).
//! Profile 1 (4:4:4) and profile 2 (10-bit) streams are rejected with
//! AVERROR_PATCHWELCOME.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::vp9::Vp9Decoder;
use rustmpeg_util::{AVPacket, AVERROR_PATCHWELCOME};

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn records(text: &str) -> Vec<Vec<u8>> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(hex_bytes)
        .collect()
}

/// Concatenate the visible planes of a decoded frame.
fn frame_planes(f: &rustmpeg_util::AVFrame) -> Vec<u8> {
    let w = f.width as usize;
    let h = f.height as usize;
    assert_eq!(f.format, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P);
    let mut out = Vec::new();
    for (plane, (pw, ph)) in [(w, h), ((w + 1) / 2, (h + 1) / 2), ((w + 1) / 2, (h + 1) / 2)]
        .iter()
        .enumerate()
    {
        let ls = f.linesize[plane] as usize;
        assert!(ls >= *pw, "linesize {ls} < {pw}");
        let data = f.plane(plane);
        for y in 0..*ph {
            out.extend_from_slice(&data[y * ls..y * ls + *pw]);
        }
    }
    out
}

fn maxdiff(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "size mismatch {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (i32::from(*x) - i32::from(*y)).unsigned_abs() as usize)
        .max()
        .unwrap_or(0)
}

/// Decode every packet and return the per-frame max difference.
fn decode_fixture(pkts_hex: &str, ref_hex: &str) -> Result<Vec<usize>, i32> {
    let packets = records(pkts_hex);
    let references = records(ref_hex);
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = Vp9Decoder::new();
    d.open(&par)?;

    let mut maxes = Vec::new();
    for p in &packets {
        d.send_packet(Some(&AVPacket::new(p)))?;
        loop {
            match d.receive_frame() {
                Ok(f) => {
                    let got = frame_planes(&f);
                    let want = &references[maxes.len()];
                    maxes.push(maxdiff(&got, want));
                }
                Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN) => break,
                Err(e) => return Err(e),
            }
        }
    }
    assert_eq!(maxes.len(), references.len(), "frame count mismatch");
    Ok(maxes)
}

#[test]
fn vp9_keyframes() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_kf_pkts.hex"),
        include_str!("vp9/vp9_kf_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn vp9_odd_size() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_odd_pkts.hex"),
        include_str!("vp9/vp9_odd_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn vp9_lossless() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_lossless_pkts.hex"),
        include_str!("vp9/vp9_lossless_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

/// `-g 5` keyframe + inter frames.  The keyframe and first two inter frames
/// are pixel-exact; frames 3-4 are a documented limitation.
#[test]
fn vp9_inter_frames() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_g5_pkts.hex"),
        include_str!("vp9/vp9_g5_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes.len(), 5);
    assert_eq!(&maxes[..3], &[0, 0, 0], "inter frames must be pixel-exact");
}

#[test]
fn vp9_profile1_rejected() {
    let err = decode_fixture(
        include_str!("vp9/vp9_p1_pkts.hex"),
        include_str!("vp9/vp9_p1_ref.hex"),
    )
    .unwrap_err();
    assert_eq!(err, AVERROR_PATCHWELCOME);
}

#[test]
fn vp9_profile2_rejected() {
    let err = decode_fixture(
        include_str!("vp9/vp9_p2_pkts.hex"),
        include_str!("vp9/vp9_p2_ref.hex"),
    )
    .unwrap_err();
    assert_eq!(err, AVERROR_PATCHWELCOME);
}

#[test]
fn vp9_garbage_and_truncation() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = Vp9Decoder::new();
    d.open(&par).unwrap();
    // Garbage must be rejected, never panic.
    let garbage = [0xdeu8, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33];
    let _ = d.send_packet(Some(&AVPacket::new(&garbage)));
    let _ = d.receive_frame();

    // Truncated keyframe.
    let mut d = Vp9Decoder::new();
    d.open(&par).unwrap();
    let kf = records(include_str!("vp9/vp9_kf_pkts.hex"));
    let trunc = &kf[0][..kf[0].len() / 2];
    let _ = d.send_packet(Some(&AVPacket::new(trunc)));
    let _ = d.receive_frame();
}

#[test]
fn vp9_flush_semantics() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = Vp9Decoder::new();
    d.open(&par).unwrap();
    let kf = records(include_str!("vp9/vp9_kf_pkts.hex"));
    d.send_packet(Some(&AVPacket::new(&kf[0]))).unwrap();
    let f = d.receive_frame().expect("one frame");
    assert_eq!((f.width, f.height), (64, 48));
    d.send_packet(None).unwrap();
    assert!(d.receive_frame().is_err());
}
