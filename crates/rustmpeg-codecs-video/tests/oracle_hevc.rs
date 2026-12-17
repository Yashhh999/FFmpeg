//! HEVC oracle tests.
//!
//! Fixtures were produced with the system FFmpeg 9.1 (libx265 encoder) and the
//! reference frames decoded by the same FFmpeg with `-cpuflags 0` (the pure C
//! decoder). Packets and reference planes are embedded under `tests/hevc/`
//! so the test is standalone.
//!
//! Covered:
//! - 64x48 `keyint=5`, P frames: 1..3 reference frames, temporal MVP,
//!   weighted prediction, SAO + deblocking, WPP off.
//! - 64x48 `keyint=1`: five I frames (IDR + non-IDR), WPP off.
//! - 66x50 (non-CTB-multiple), P frames: conformance window cropping, WPP on,
//!   32x32 CTBs.
//! - 320x192 `keyint=1`: 64x64 CTBs, WPP on, five I frames.
//! - 320x192 `keyint=5`, P frames: 64x64 CTBs, several CTB rows/columns,
//!   deblocking across CTB edges.
//! - 64x48 B frames (`bframes=3`, weighted bipred): L0/L1 lists, bi-prediction,
//!   temporal MVP, merge with combined bi-pred candidates, display-order output.
//! - 64x48 B-pyramid (`bframes=4`, `b-pyramid=1`, `ref=4`, weighted bipred).
//! - 66x50 B frames: odd size with B slices.
//! - 10-bit 4:2:0 stream: rejected with AVERROR_PATCHWELCOME.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{AVPacket, AVERROR_PATCHWELCOME};

#[path = "../src/hevc.rs"]
mod hevc;

use hevc::HevcDecoder;

const BASE_PKT: &[u8] = include_bytes!("hevc/base_64x48.hevc");
const BASE_REF: &[u8] = include_bytes!("hevc/base_64x48.yuv");
const KEYINT1_PKT: &[u8] = include_bytes!("hevc/keyint1_64x48.hevc");
const KEYINT1_REF: &[u8] = include_bytes!("hevc/keyint1_64x48.yuv");
const ODD_PKT: &[u8] = include_bytes!("hevc/odd_66x50.hevc");
const ODD_REF: &[u8] = include_bytes!("hevc/odd_66x50.yuv");
const W320_I_PKT: &[u8] = include_bytes!("hevc/w320x192_i.hevc");
const W320_I_REF: &[u8] = include_bytes!("hevc/w320x192_i.yuv");
const W320_P_PKT: &[u8] = include_bytes!("hevc/w320x192_p.hevc");
const W320_P_REF: &[u8] = include_bytes!("hevc/w320x192_p.yuv");
const B_PKT: &[u8] = include_bytes!("hevc/b_64x48.hevc");
const B_REF: &[u8] = include_bytes!("hevc/b_64x48.yuv");
const B2_PKT: &[u8] = include_bytes!("hevc/b2_64x48.hevc");
const B2_REF: &[u8] = include_bytes!("hevc/b2_64x48.yuv");
const B_ODD_PKT: &[u8] = include_bytes!("hevc/b_odd_66x50.hevc");
const B_ODD_REF: &[u8] = include_bytes!("hevc/b_odd_66x50.yuv");
const TENBIT_PKT: &[u8] = include_bytes!("hevc/tenbit_64x48.hevc");

/// One decoded frame: visible width/height and packed yuv420p planes.
struct Frame {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

fn decode(stream: &[u8]) -> Vec<Frame> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    par.extradata = Vec::new();
    let mut d = HevcDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(stream))).unwrap();
    d.send_packet(None).unwrap();
    let mut out = Vec::new();
    while let Ok(f) = d.receive_frame() {
        let w = f.width as usize;
        let h = f.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut data = Vec::new();
        for (p, (pw, ph)) in [(0usize, (w, h)), (1, (cw, ch)), (2, (cw, ch))] {
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                data.extend_from_slice(&plane[y * ls..y * ls + pw]);
            }
        }
        out.push(Frame {
            width: w,
            height: h,
            data,
        });
    }
    out
}

/// Decode and assert every frame is pixel-identical to the oracle.
fn check(name: &str, stream: &[u8], reference: &[u8]) {
    let frames = decode(stream);
    assert!(!frames.is_empty(), "{name}: no frames decoded");
    let w = frames[0].width;
    let h = frames[0].height;
    let fsize = frames[0].data.len();
    assert_eq!(reference.len() % fsize, 0, "{name}: reference size");
    assert_eq!(frames.len(), reference.len() / fsize, "{name}: frame count");
    for (i, f) in frames.iter().enumerate() {
        assert_eq!((f.width, f.height), (w, h), "{name}: frame {i} dimensions");
        let exp = &reference[i * fsize..(i + 1) * fsize];
        let mut ndiff = 0usize;
        let mut maxdiff = 0i32;
        for (a, b) in f.data.iter().zip(exp.iter()) {
            let d = (*a as i32 - *b as i32).abs();
            if d != 0 {
                ndiff += 1;
            }
            maxdiff = maxdiff.max(d);
        }
        assert_eq!(
            (maxdiff, ndiff),
            (0, 0),
            "{name}: frame {i} is not pixel-exact (maxdiff={maxdiff}, ndiff={ndiff})"
        );
    }
}

#[test]
fn base_64x48_p_frames() {
    check("base_64x48", BASE_PKT, BASE_REF);
}

#[test]
fn keyint1_64x48_all_intra() {
    check("keyint1_64x48", KEYINT1_PKT, KEYINT1_REF);
}

#[test]
fn odd_66x50_p_frames() {
    check("odd_66x50", ODD_PKT, ODD_REF);
}

#[test]
fn w320x192_all_intra() {
    check("w320x192_i", W320_I_PKT, W320_I_REF);
}

#[test]
fn w320x192_p_frames() {
    check("w320x192_p", W320_P_PKT, W320_P_REF);
}

#[test]
fn b_64x48_b_frames() {
    check("b_64x48", B_PKT, B_REF);
}

#[test]
fn b2_64x48_b_pyramid() {
    check("b2_64x48", B2_PKT, B2_REF);
}

#[test]
fn b_odd_66x50() {
    check("b_odd_66x50", B_ODD_PKT, B_ODD_REF);
}

/// Decode ignoring errors; a malformed stream must never panic.
fn try_decode(stream: &[u8]) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    par.extradata = Vec::new();
    let mut d = HevcDecoder::new();
    if d.open(&par).is_err() {
        return;
    }
    let _ = d.send_packet(Some(&AVPacket::new(stream)));
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
}

#[test]
fn corrupt_streams_do_not_panic() {
    for stream in [BASE_PKT, B_PKT, W320_P_PKT] {
        for frac in [1, 10, 50, 90] {
            let n = stream.len() * frac / 100;
            try_decode(&stream[..n]);
        }
        // Flip bytes at pseudo-random positions.
        let mut seed = 0x1234_5678u32;
        for _ in 0..8 {
            let mut p = stream.to_vec();
            for _ in 0..4 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let pos = (seed as usize) % p.len();
                p[pos] ^= (seed >> 16) as u8;
            }
            try_decode(&p);
        }
    }
}

#[test]
fn ten_bit_rejected() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
    par.extradata = Vec::new();
    let mut d = HevcDecoder::new();
    d.open(&par).unwrap();
    let err = d.send_packet(Some(&AVPacket::new(TENBIT_PKT))).unwrap_err();
    assert_eq!(
        err, AVERROR_PATCHWELCOME,
        "10-bit must be rejected as unsupported"
    );
}
