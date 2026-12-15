//! SpeedHQ oracle tests.
//!
//! Packets are real `speedhq` encoder output from FFmpeg 9.1 and the
//! reference frames are FFmpeg 9.1 decoder output (`-f rawvideo`). Both are
//! embedded as hex, so the tests run standalone without ffmpeg.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_SPEEDHQ, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::speedhq::SpeedHqDecoder;
use rustmpeg_util::{AVFrame, AVPacket};

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn open_decoder(tag: u32, width: i32, height: i32) -> SpeedHqDecoder {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SPEEDHQ);
    par.width = width;
    par.height = height;
    par.codec_tag = tag;
    let mut d = SpeedHqDecoder::new();
    d.open(&par).unwrap();
    d
}

fn decode(tag: u32, width: i32, height: i32, pkt_hex: &str) -> AVFrame {
    let mut d = open_decoder(tag, width, height);
    let pkt = hex_bytes(pkt_hex);
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    d.receive_frame().unwrap()
}

/// Copy the visible region of one plane out of the (possibly padded) frame.
fn visible(f: &AVFrame, plane: usize, w: usize, h: usize) -> Vec<u8> {
    let stride = f.linesize[plane] as usize;
    assert!(stride >= w, "stride {stride} < width {w}");
    let p = f.plane(plane);
    let mut out = Vec::with_capacity(w * h);
    for r in 0..h {
        out.extend_from_slice(&p[r * stride..r * stride + w]);
    }
    out
}

fn check(tag: u32, w: usize, h: usize, cw: usize, ch: usize, pkt_hex: &str, ref_hex: &str) {
    let f = decode(tag, w as i32, h as i32, pkt_hex);
    assert_eq!((f.width as usize, f.height as usize), (w, h));
    let want = hex_bytes(ref_hex);
    assert_eq!(want.len(), w * h + 2 * cw * ch);
    let mut got = visible(&f, 0, w, h);
    got.extend(visible(&f, 1, cw, ch));
    got.extend(visible(&f, 2, cw, ch));
    assert_eq!(got.len(), want.len());
    let mut first = None;
    for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
        if a != b && first.is_none() {
            first = Some((i, a, b));
        }
    }
    assert_eq!(first, None, "first mismatching sample (index, got, want)");
}

#[test]
fn speedhq_420_progressive_64x48() {
    check(
        0x30514853, // 'SHQ0'
        64,
        48,
        32,
        24,
        include_str!("shq64_420_pkt.hex"),
        include_str!("shq64_420_ref.hex"),
    );
}

#[test]
fn speedhq_422_progressive_64x48() {
    check(
        0x32514853, // 'SHQ2'
        64,
        48,
        32,
        48,
        include_str!("shq64_422_pkt.hex"),
        include_str!("shq64_422_ref.hex"),
    );
}

#[test]
fn speedhq_444_progressive_64x48() {
    check(
        0x34514853, // 'SHQ4'
        64,
        48,
        64,
        48,
        include_str!("shq64_444_pkt.hex"),
        include_str!("shq64_444_ref.hex"),
    );
}

#[test]
fn speedhq_rejects_missing_slice_data() {
    // .tools/probe/shq.avi (32x16): slices 1-3 are empty, so the length read
    // for slice 1 is zero and upstream speedhqdec.c rejects the packet. The
    // Gyan 9.1 binary instead outputs a blank frame (documented quirk).
    let mut d = open_decoder(0x30514853, 32, 16);
    let pkt = hex_bytes(include_str!("shq_pkts.hex"));
    assert!(d.send_packet(Some(&AVPacket::new(&pkt))).is_err());
}

#[test]
fn speedhq_rejects_garbage() {
    let mut d = open_decoder(0x30514853, 32, 16);
    for bad in [&b""[..], &b"\x00"[..], &b"\x00\x00\x00\x00"[..], &[0x64; 64][..]] {
        assert!(d.send_packet(Some(&AVPacket::new(bad))).is_err());
    }
}

#[test]
fn speedhq_rejects_truncated_packet() {
    let full = hex_bytes(include_str!("shq64_420_pkt.hex"));
    let mut d = open_decoder(0x30514853, 64, 48);
    assert!(d
        .send_packet(Some(&AVPacket::new(&full[..full.len() / 2])))
        .is_err());
    // A full packet still decodes after the rejected one.
    assert!(d.send_packet(Some(&AVPacket::new(&full))).is_ok());
    assert!(d.receive_frame().is_ok());
}

#[test]
fn speedhq_survives_bit_flips() {
    // Malformed input must never panic: decode the valid packet with each of
    // a few bytes corrupted and accept either a clean error or a frame.
    let full = hex_bytes(include_str!("shq64_420_pkt.hex"));
    for seed in 0..24usize {
        let mut bad = full.clone();
        let pos = 4 + (seed * 37) % (bad.len() - 4);
        bad[pos] ^= 0x5a;
        let mut d = open_decoder(0x30514853, 64, 48);
        match d.send_packet(Some(&AVPacket::new(&bad))) {
            Ok(()) => {
                let _ = d.receive_frame();
            }
            Err(_) => {}
        }
    }
}
