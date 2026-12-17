//! AV1 oracle tests: AV1 packets decoded by this crate vs. FFmpeg 9.1
//! software decode (`libdav1d`, `-cpuflags 0 -f rawvideo`), compared
//! pixel-exact (maxdiff == 0) on every plane of every frame.
//!
//! The fixtures are embedded hex (`include_str!`), so the tests are
//! standalone: no ffmpeg binary is needed at test time.
//!
//! Covered (all pixel-exact): 8-bit 4:2:0 key frames, inter frames
//! (`-g 5`), odd 66x50 frames and 10-bit 4:2:0 frames.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::av1::Av1Decoder;
use rustmpeg_util::AVPacket;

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

/// Concatenate the visible planes of a decoded frame (respecting linesize).
fn frame_planes(f: &rustmpeg_util::AVFrame) -> Vec<u8> {
    let w = f.width as usize;
    let h = f.height as usize;
    let bps = if f.format == rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE { 2 } else { 1 };
    let mut out = Vec::new();
    for (plane, (pw, ph)) in [(w, h), ((w + 1) / 2, (h + 1) / 2), ((w + 1) / 2, (h + 1) / 2)]
        .iter()
        .enumerate()
    {
        let ls = f.linesize[plane] as usize;
        assert!(ls >= pw * bps, "linesize {ls} < {}", pw * bps);
        let data = f.plane(plane);
        for y in 0..*ph {
            out.extend_from_slice(&data[y * ls..y * ls + pw * bps]);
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
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1);
    let mut d = Av1Decoder::new();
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
fn av1_keyframes() {
    let maxes = decode_fixture(
        include_str!("av1/av1_kf_pkts.hex"),
        include_str!("av1/av1_kf_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn av1_inter_g5() {
    let maxes = decode_fixture(
        include_str!("av1/av1_g5_pkts.hex"),
        include_str!("av1/av1_g5_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn av1_odd_size() {
    let maxes = decode_fixture(
        include_str!("av1/av1_odd_pkts.hex"),
        include_str!("av1/av1_odd_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn av1_10bit() {
    let maxes = decode_fixture(
        include_str!("av1/av1_10bit_pkts.hex"),
        include_str!("av1/av1_10bit_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn av1_garbage_and_truncation() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1);
    // Garbage must be rejected, never panic.
    for garbage in [
        &[0xdeu8, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33][..],
        &[0x0a, 0x0b][..],
        &[0x12, 0x00, 0x0a, 0x09, 0x00, 0x00][..],
    ] {
        let mut d = Av1Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(garbage)));
        let _ = d.receive_frame();
    }

    // Truncated keyframe packets.
    let kf = records(include_str!("av1/av1_kf_pkts.hex"));
    for cut in [1, 4, 8, 16, kf[0].len() / 2] {
        let mut d = Av1Decoder::new();
        d.open(&par).unwrap();
        let trunc = &kf[0][..cut.min(kf[0].len())];
        let _ = d.send_packet(Some(&AVPacket::new(trunc)));
        let _ = d.receive_frame();
    }

    // Truncation at every length of the first inter stream packet.
    let g5 = records(include_str!("av1/av1_g5_pkts.hex"));
    for cut in 0..g5[0].len() {
        let mut d = Av1Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&g5[0][..cut])));
        let _ = d.receive_frame();
    }

    // Deterministic mutations of a real keyframe packet.
    let mut seed = 0x1234_5678u32;
    for _ in 0..300 {
        let mut bad = kf[0].clone();
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let nmut = 1 + (seed as usize >> 13) % 6;
        for _ in 0..nmut {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let pos = (seed as usize >> 5) % bad.len();
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bad[pos] ^= ((seed >> 11) as u8) | 1;
        }
        let mut d = Av1Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&bad)));
        let _ = d.receive_frame();
    }

    // Random data of assorted lengths.
    let mut seed = 0x9e37_79b9u32;
    for len in [1usize, 2, 3, 5, 9, 17, 64, 257] {
        let mut data = vec![0u8; len];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (seed >> 16) as u8;
        }
        let mut d = Av1Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        let _ = d.receive_frame();
    }
}
