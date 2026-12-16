//! ATRAC3 oracle tests: bitstreams decoded by this port vs the FFmpeg 9.1
//! reference decode (f32le, interleaved).
//!
//! Fixtures come from the official FATE suite (`fate-suite.ffmpeg.org/atrac3`):
//! - `at3_js066_*`: `mc_sich_at3_066_small.wav`, 44.1 kHz stereo, JOINT_STEREO,
//!   block_align 192 (4 frames compared in full, plus a 60-packet prefix whose
//!   last two frames are compared after the decoder state has settled),
//! - `at3_s105_*`: `mc_sich_at3_105_small.wav`, 44.1 kHz stereo, SINGLE,
//!   block_align 304 (40-packet prefix, last two frames compared),
//! - `at3_s132_*`: `mc_sich_at3_132_small.wav`, 44.1 kHz stereo, SINGLE,
//!   block_align 384 (40-packet prefix, last two frames compared).
//!
//! The reference is produced by system `ffmpeg` 9.1 with
//! `-f f32le -acodec pcm_f32le`. The C decoder is float (FLTP output and a
//! float FFT-based MDCT), and this port evaluates the IMDCT as a direct f64
//! cosine sum, so the comparison is not bit-exact: `maxerr` stays far below
//! 1e-5, which is the tolerance asserted here.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC3;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::atrac3::Atrac3Decoder;
use rustmpeg_util::AVPacket;

const EXTRADATA_JS: [u8; 14] = [
    0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00,
];
const EXTRADATA_SINGLE: [u8; 14] = [
    0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
];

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

fn open_decoder(block_align: i32, extradata: &[u8]) -> Atrac3Decoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = block_align;
    par.extradata = extradata.to_vec();
    let mut d = Atrac3Decoder::new();
    d.open(&par).unwrap();
    d
}

fn decode_packets(d: &mut Atrac3Decoder, pkts_hex: &str) -> Vec<Vec<f32>> {
    let mut frames = Vec::new();
    for line in pkts_hex.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let pkt = hex_bytes(line);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 1024);
        assert_eq!(f.channels, 2);
        let l = plane_f32(f.plane(0));
        let r = plane_f32(f.plane(1));
        let mut v = Vec::with_capacity(2048);
        for i in 0..1024 {
            v.push(l[i]);
            v.push(r[i]);
        }
        frames.push(v);
    }
    frames
}

fn maxerr(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want.iter())
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
}

/// Compare every frame of a short fixture.
fn run_full(pkts_hex: &str, ref_hex: &str, block_align: i32, extradata: &[u8]) -> f32 {
    let want = ref_samples(ref_hex);
    let mut d = open_decoder(block_align, extradata);
    let frames = decode_packets(&mut d, pkts_hex);
    let got: Vec<f32> = frames.concat();
    let e = maxerr(&got, &want);
    eprintln!(
        "atrac3 full maxerr {e}; rms got {} want {}",
        rms(&got),
        rms(&want)
    );
    assert!(rms(&want) > 0.0);
    e
}

/// Decode a packet prefix and compare only the last two frames, so that the
/// decoder state (QMF delay lines, IMDCT overlap, gain control, joint-stereo
/// matrix/weighting history) is built by the preceding packets.
fn run_prefix(
    pkts_hex: &str,
    ref_hex: &str,
    block_align: i32,
    extradata: &[u8],
    skip: usize,
) -> f32 {
    let want = ref_samples(ref_hex);
    let mut d = open_decoder(block_align, extradata);
    let frames = decode_packets(&mut d, pkts_hex);
    let got: Vec<f32> = frames
        .iter()
        .skip(skip)
        .take(2)
        .flatten()
        .copied()
        .collect();
    let e = maxerr(&got, &want);
    eprintln!(
        "atrac3 prefix maxerr {e}; rms got {} want {}",
        rms(&got),
        rms(&want)
    );
    assert!(rms(&want) > 0.0);
    e
}

#[test]
fn atrac3_oracle_joint_stereo_full() {
    let e = run_full(
        include_str!("at3_js066_full_pkts.hex"),
        include_str!("at3_js066_full_ref.hex"),
        192,
        &EXTRADATA_JS,
    );
    assert!(e < 1e-6, "maxerr {e}");
}

#[test]
fn atrac3_oracle_joint_stereo_prefix() {
    let e = run_prefix(
        include_str!("at3_js066_prefix_pkts.hex"),
        include_str!("at3_js066_prefix_ref.hex"),
        192,
        &EXTRADATA_JS,
        58,
    );
    assert!(e < 1e-6, "maxerr {e}");
}

#[test]
fn atrac3_oracle_single_105_prefix() {
    let e = run_prefix(
        include_str!("at3_s105_prefix_pkts.hex"),
        include_str!("at3_s105_prefix_ref.hex"),
        304,
        &EXTRADATA_SINGLE,
        38,
    );
    assert!(e < 1e-6, "maxerr {e}");
}

#[test]
fn atrac3_oracle_single_132_prefix() {
    let e = run_prefix(
        include_str!("at3_s132_prefix_pkts.hex"),
        include_str!("at3_s132_prefix_ref.hex"),
        384,
        &EXTRADATA_SINGLE,
        38,
    );
    assert!(e < 1e-6, "maxerr {e}");
}

#[test]
fn atrac3_rejects_unknown_extradata() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = 192;
    par.extradata = vec![0u8; 7];
    let mut d = Atrac3Decoder::new();
    assert_eq!(d.open(&par), Err(-22));

    // joint stereo with an odd channel count is rejected
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x1);
    par.block_align = 192;
    par.extradata = EXTRADATA_JS.to_vec();
    assert_eq!(d.open(&par), Err(rustmpeg_util::AVERROR_INVALIDDATA));
}

#[test]
fn atrac3_truncated_packet_is_rejected() {
    let mut d = open_decoder(192, &EXTRADATA_JS);
    let pkt = AVPacket::new(&[0u8; 20]);
    assert_eq!(
        d.send_packet(Some(&pkt)),
        Err(rustmpeg_util::AVERROR_INVALIDDATA)
    );
}

#[test]
fn atrac3_realmedia_extradata_opens() {
    // RM extradata: version 4, 2048 samples/frame, delay 0x88E, joint stereo.
    let rm = [0u8, 0, 0, 4, 0x08, 0x00, 0x08, 0x8E, 0x00, 0x12];
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC3);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.block_align = 192;
    par.extradata = rm.to_vec();
    let mut d = Atrac3Decoder::new();
    d.open(&par).unwrap();
    // The RM stream is descrambled first; garbled data must never panic.
    for line in include_str!("at3_js066_full_pkts.hex").lines() {
        let pkt = hex_bytes(line);
        let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = d.receive_frame();
    }
}

#[test]
fn atrac3_never_panics_on_garbage() {
    let mut d = open_decoder(192, &EXTRADATA_JS);
    let mut seed = 0x1234_5678u32;
    for _ in 0..64 {
        let mut pkt = vec![0u8; 192];
        for b in pkt.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = d.receive_frame();
    }

    // Garbage in SINGLE mode as well (block_align 384, two channels).
    let mut d = open_decoder(384, &EXTRADATA_SINGLE);
    for _ in 0..64 {
        let mut pkt = vec![0u8; 384];
        for b in pkt.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = d.receive_frame();
    }
}
