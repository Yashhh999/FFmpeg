//! AIC oracle tests.
//!
//! Fixtures were produced with the system `FFmpeg` 9.1 (`aic` decoder) from the
//! FATE AIC samples at <https://fate-suite.ffmpeg.org/aic/>:
//!
//! * `aic_odd_dimensions.mov` - 481x241, 57 frames, progressive: all 57
//!   packets and per-frame reference hashes are embedded, plus frame 0 as a
//!   full raw YUV420P reference for a byte-level comparison.
//! * `small_apple_intermediate_codec.mov` - 1440x1080, interlaced (the
//!   `src[16] >> 4 == 3` path), 3 slices per row.  The FATE file is served
//!   truncated to 5 MiB, so only its first 4 complete packets are embedded;
//!   the remaining packets of the file are incomplete and rejected by
//!   upstream as well.
//!
//! Per-frame references are FNV-1a-64 hashes over the visible Y, U and V
//! planes (tightly packed, chroma dimensions `ceil(w/2) x ceil(h/2)`), which
//! is equivalent to a pixel-exact comparison of every visible sample.
//!
//! References were decoded with `-apply_cropping 0`: the MOV container
//! carries a clean aperture (12/12/9/9), and the default ffmpeg CLI crops to
//! 1416x1062, while the AIC decoder itself produces the full 1440x1080
//! picture.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AIC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_codecs_video::aic::AicDecoder;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

const ODD_W: usize = 481;
const ODD_H: usize = 241;
const SMALL_W: usize = 1440;
const SMALL_H: usize = 1080;

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Split the length-prefixed packet fixture into packets.
fn packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let n = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        out.push(&data[off + 4..off + 4 + n]);
        off += 4 + n;
    }
    out
}

fn parse_hashes(s: &str) -> Vec<u64> {
    s.lines()
        .map(|l| u64::from_str_radix(l.trim(), 16).unwrap())
        .collect()
}

/// Visible pixels of a decoded frame, planes in Y/U/V order.
fn visible(f: &AVFrame, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for pi in 0..3 {
        let (pw, ph) = if pi == 0 {
            (w, h)
        } else {
            (w.div_ceil(2), h.div_ceil(2))
        };
        let ls = f.linesize[pi] as usize;
        let pl = f.plane(pi);
        for y in 0..ph {
            out.extend_from_slice(&pl[y * ls..y * ls + pw]);
        }
    }
    out
}

fn open_decoder(w: i32, h: i32) -> AicDecoder {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_AIC);
    par.width = w;
    par.height = h;
    let mut d = AicDecoder::new();
    d.open(&par).unwrap();
    d
}

fn check_frames(w: usize, h: usize, pkts: &[&[u8]], hashes: &[u64]) -> Vec<Vec<u8>> {
    let mut d = open_decoder(w as i32, h as i32);
    let mut frames = Vec::new();
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.width, w as i32);
        assert_eq!(f.height, h as i32);
        assert_eq!(f.format, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P);
        let vis = visible(&f, w, h);
        assert_eq!(fnv1a64(&vis), hashes[i], "frame {i} mismatch");
        frames.push(vis);
    }
    // Drained decoder reports EAGAIN until a flush.
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    frames
}

#[test]
fn aic_odd_dimensions_all_57_frames_pixel_exact() {
    let data = include_bytes!("aic/odd_packets.bin");
    let hashes = parse_hashes(include_str!("aic/odd_hashes.txt"));
    let pkts = packets(data);
    assert_eq!(pkts.len(), 57);
    assert_eq!(hashes.len(), 57);
    let frames = check_frames(ODD_W, ODD_H, &pkts, &hashes);

    // Frame 0 is also embedded in full: direct byte comparison.
    let ref0 = include_bytes!("aic/odd_frame0.yuv");
    assert_eq!(frames[0].as_slice(), &ref0[..]);
    assert_eq!(
        frames[0].len(),
        ODD_W * ODD_H + 2 * ODD_W.div_ceil(2) * ODD_H.div_ceil(2)
    );
}

#[test]
fn aic_interlaced_1440x1080_prefix_pixel_exact() {
    let data = include_bytes!("aic/small_packets.bin");
    let hashes = parse_hashes(include_str!("aic/small_hashes.txt"));
    let pkts = packets(data);
    assert_eq!(pkts.len(), 4);
    assert_eq!(hashes.len(), 4);
    check_frames(SMALL_W, SMALL_H, &pkts, &hashes);
}

#[test]
fn aic_same_packet_decodes_identically_twice() {
    let data = include_bytes!("aic/odd_packets.bin");
    let pkts = packets(data);
    let mut d = open_decoder(ODD_W as i32, ODD_H as i32);
    d.send_packet(Some(&AVPacket::new(pkts[1]))).unwrap();
    let a = visible(&d.receive_frame().unwrap(), ODD_W, ODD_H);
    d.send_packet(Some(&AVPacket::new(pkts[1]))).unwrap();
    let b = visible(&d.receive_frame().unwrap(), ODD_W, ODD_H);
    assert_eq!(a, b);
}

#[test]
fn aic_rejects_invalid_headers() {
    let data = include_bytes!("aic/odd_packets.bin");
    let pkts = packets(data);
    let good = pkts[0];
    let mut d = open_decoder(ODD_W as i32, ODD_H as i32);

    // Empty / too small for the 24-byte header plus slice table.
    assert!(d.send_packet(Some(&AVPacket::new(&[]))).is_err());
    assert!(d.send_packet(Some(&AVPacket::new(&good[..23]))).is_err());
    assert!(d.send_packet(Some(&AVPacket::new(&good[..24]))).is_err());

    let mut bad = good.to_vec();
    bad[0] = 2; // version
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());

    let mut bad = good.to_vec();
    bad[1] = 21; // header size
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());

    let mut bad = good.to_vec();
    bad[6] ^= 0x01; // width
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());

    let mut bad = good.to_vec();
    bad[9] ^= 0x01; // height
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());

    let mut bad = good.to_vec();
    bad[2..6].copy_from_slice(&u32::MAX.to_be_bytes()); // frame_size
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());

    // Zero slice size in the table.
    let mut bad = good.to_vec();
    bad[24] = 0;
    bad[25] = 0;
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());
}

#[test]
fn aic_wrong_dimensions_are_rejected() {
    let data = include_bytes!("aic/odd_packets.bin");
    let pkts = packets(data);
    let mut d = open_decoder(480, ODD_H as i32);
    assert!(d.send_packet(Some(&AVPacket::new(pkts[0]))).is_err());
    let mut d = open_decoder(ODD_W as i32, 240);
    assert!(d.send_packet(Some(&AVPacket::new(pkts[0]))).is_err());
}

#[test]
fn aic_never_panics_on_truncation_or_garbage() {
    let data = include_bytes!("aic/odd_packets.bin");
    let pkts = packets(data);
    let pkt = pkts[0];
    let mut d = open_decoder(ODD_W as i32, ODD_H as i32);

    // Every short truncation plus a coarse sweep of the whole packet.  Some
    // cuts only remove bytes the slice table does not use, so both Ok and
    // Err are acceptable: the assertion is that none of them panics.
    let mut lens: Vec<usize> = (0..=160).collect();
    let mut l = 161;
    while l < pkt.len() {
        lens.push(l);
        l += 997;
    }
    lens.push(pkt.len());
    for l in lens {
        let _ = d.send_packet(Some(&AVPacket::new(&pkt[..l])));
        let _ = d.receive_frame();
    }

    // Deterministic garbage.
    let mut state: u32 = 0x1234_5678;
    for len in 0..200usize {
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (state >> 16) as u8;
        }
        let _ = d.send_packet(Some(&AVPacket::new(&buf)));
        let _ = d.receive_frame();
    }
}

#[test]
fn aic_basic_api() {
    let mut d = AicDecoder::new();
    assert_eq!(d.codec_id(), AV_CODEC_ID_AIC);
    assert_eq!(d.name(), "aic");
    // Not opened yet.
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 32]))).is_err());
    // Flush then receive -> EOF.
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    d.flush();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
}
