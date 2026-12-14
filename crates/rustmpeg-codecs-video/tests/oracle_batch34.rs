//! Wave-34 batch tests: bintext, screenpresso, pgx, hdr (synthetic).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{BinTextDecoder, HdrDecoder, PgxDecoder, ScreenpressoDecoder};
use rustmpeg_util::AVPacket;

fn hexpkt(name: &str) -> Vec<u8> {
    let hex = match name { "sp_pkt.hex" => include_str!("sp_pkt.hex"), "bt_pkt.hex" => include_str!("bt_pkt.hex"), "pgx_pkt.hex" => include_str!("pgx_pkt.hex"), _ => include_str!("hdr_pkt.hex") };
    (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect()
}

fn par(id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, id);
    p.width = w;
    p.height = h;
    p
}

#[test]
fn bintext_plain_pairs() {
    let pkt = hexpkt("bt_pkt.hex");
    let mut d = BinTextDecoder::new();
    d.open(&par(AV_CODEC_ID_BINTEXT, 16, 8)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    assert_eq!(f.plane(0).len(), 16 * 8);
}

#[test]
fn screenpresso_keyframe_bgr24() {
    let pkt = hexpkt("sp_pkt.hex");
    let mut d = ScreenpressoDecoder::new();
    d.open(&par(AV_CODEC_ID_SCREENPRESSO, 8, 1)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 2);
    assert_eq!(f.plane(0), &(0..24).collect::<Vec<u8>>()[..]);
}

#[test]
fn pgx_gray8() {
    let pkt = hexpkt("pgx_pkt.hex");
    let mut d = PgxDecoder::new();
    d.open(&par(AV_CODEC_ID_PGX, 0, 0)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 4);
    assert_eq!(f.height, 2);
    assert_eq!(f.plane(0), &[11u8, 20, 30, 40, 50, 60, 70, 80][..]);
}

#[test]
fn hdr_flat_pixels() {
    let pkt = hexpkt("hdr_pkt.hex");
    let mut d = HdrDecoder::new();
    d.open(&par(AV_CODEC_ID_RADIANCE_HDR, 0, 0)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 2);
    assert_eq!(f.height, 1);
    let g = f.plane(0);
    let v0 = f32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    assert!((v0 - 0.25).abs() < 1e-6, "g0 {v0}");
}
