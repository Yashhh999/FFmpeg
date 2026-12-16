//! ATRAC3+ oracle tests: bitstreams decoded by this port vs the FFmpeg
//! 9.1 reference decode (f32le, interleaved).
//!
//! Fixtures:
//! - `at3p_s1_*`: 44.1 kHz stereo, block_align 1488, two packets from
//!   `at3p_sample1.oma` (samples.ffmpeg.org A-codecs/ATRAC3+),
//! - `at3p_mono_*`: 44.1 kHz mono crafted stream (system ffmpeg reference),
//! - `at3p_s2p_*`: 39-packet prefix of `sonateno14op27-2-cut.aa3`,
//!   block_align 280; only frames 37-38 are compared, after the prefix has
//!   built the decoder state (full code tables, power compensation, steep
//!   windows, gain control).
//!
//! The decoder output is FLTP; the reference is interleaved f32le, so the
//! comparison interleaves the channel planes.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC3P;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::atrac3plus::Atrac3PlusDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn ref_samples(s: &str) -> Vec<f32> {
    let b = hex_bytes(s);
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn plane_f32(p: &[u8]) -> Vec<f32> {
    p.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn run_fixture(pkts_hex: &str, ref_hex: &str, block_align: i32) -> f32 {
    let want = ref_samples(ref_hex);
    assert_eq!(want.len(), 2 * 2 * 2048);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3P);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = block_align;

    let mut d = Atrac3PlusDecoder::new();
    d.open(&par).unwrap();

    let mut got: Vec<f32> = Vec::new();
    for line in pkts_hex.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let pkt = hex_bytes(line);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 2048);
        assert_eq!(f.channels, 2);
        let l = plane_f32(f.plane(0));
        let r = plane_f32(f.plane(1));
        for i in 0..2048 {
            got.push(l[i]);
            got.push(r[i]);
        }
    }

    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxerr = maxerr.max((a - b).abs());
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!(
        "atrac3plus maxerr {maxerr}; rms got {} want {}",
        rms(&got),
        rms(&want)
    );
    assert!(rms(&want) > 0.0);
    maxerr
}

#[test]
fn atrac3plus_oracle_sample1() {
    let maxerr = run_fixture(
        include_str!("at3p_s1_pkts.hex"),
        include_str!("at3p_s1_ref.hex"),
        1488,
    );
    assert!(maxerr < 1e-5, "maxerr {maxerr}");
}

fn run_mono_fixture(pkts_hex: &str, ref_hex: &str, block_align: i32) -> f32 {
    let want = ref_samples(ref_hex);
    assert_eq!(want.len(), 2 * 2048);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3P);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x4); // mono
    par.block_align = block_align;

    let mut d = Atrac3PlusDecoder::new();
    d.open(&par).unwrap();

    let mut got: Vec<f32> = Vec::new();
    for line in pkts_hex.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let pkt = hex_bytes(line);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 2048);
        assert_eq!(f.channels, 1);
        got.extend(plane_f32(f.plane(0)));
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxerr = maxerr.max((a - b).abs());
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!(
        "atrac3plus mono maxerr {maxerr}; rms got {} want {}",
        rms(&got),
        rms(&want)
    );
    assert!(rms(&want) > 0.0);
    maxerr
}

#[test]
fn atrac3plus_oracle_mono() {
    let maxerr = run_mono_fixture(
        include_str!("at3p_mono_pkts.hex"),
        include_str!("at3p_mono_ref.hex"),
        1488,
    );
    assert!(maxerr < 1e-5, "maxerr {maxerr}");
}

/// Decode a packet prefix and compare only the last two frames. This is how
/// the richer bitstream features (full code tables, power compensation,
/// steep MDCT windows, gain control) get oracle coverage without embedding
/// the entire prefix reference: the decoder state must be built by the
/// preceding packets.
fn run_prefix_fixture(pkts_hex: &str, ref_hex: &str, block_align: i32, skip: usize) -> f32 {
    let want = ref_samples(ref_hex);
    assert_eq!(want.len(), 2 * 2 * 2048);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3P);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = block_align;

    let mut d = Atrac3PlusDecoder::new();
    d.open(&par).unwrap();

    let mut frames: Vec<Vec<f32>> = Vec::new();
    for line in pkts_hex.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let pkt = hex_bytes(line);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        let l = plane_f32(f.plane(0));
        let r = plane_f32(f.plane(1));
        let mut v = Vec::with_capacity(4096);
        for i in 0..2048 {
            v.push(l[i]);
            v.push(r[i]);
        }
        frames.push(v);
    }

    let mut got: Vec<f32> = Vec::new();
    for f in frames.iter().skip(skip).take(2) {
        got.extend_from_slice(f);
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxerr = maxerr.max((a - b).abs());
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!(
        "atrac3plus prefix maxerr {maxerr}; rms got {} want {}",
        rms(&got),
        rms(&want)
    );
    assert!(rms(&want) > 0.0);
    maxerr
}

#[test]
fn atrac3plus_oracle_rich_prefix() {
    let maxerr = run_prefix_fixture(
        include_str!("at3p_s2p_pkts.hex"),
        include_str!("at3p_s2p_ref.hex"),
        280,
        37,
    );
    assert!(maxerr < 1e-5, "maxerr {maxerr}");
}

#[test]
fn atrac3plus_rejects_bad_start_bit() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3P);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = 1488;
    let mut d = Atrac3PlusDecoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0x80, 0, 0, 0]))).is_err());
    // truncation/garbage must never panic
    let _ = d.send_packet(Some(&AVPacket::new(&[0u8; 64])));
}

#[test]
fn atrac3plus_never_panics_on_garbage() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3P);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = 1488;
    let mut d = Atrac3PlusDecoder::new();
    d.open(&par).unwrap();
    let mut seed = 0x1234_5678u32;
    for _ in 0..64 {
        let mut pkt = vec![0u8; 200];
        for b in pkt.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        pkt[0] &= 0x7F; // valid start bit sometimes
        let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = d.receive_frame();
    }
}
