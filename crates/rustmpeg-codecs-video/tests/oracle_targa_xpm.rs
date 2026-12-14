//! Targa (oracle-encoded) + XPM synthetic tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{TargaDecoder, XpmDecoder};
use rustmpeg_util::AVPacket;

#[test]
fn targa_oracle_rle_red() {
    let hex = include_str!("tga_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut d = TargaDecoder::new();
    d.open(&AVCodecParameters::new(0, AV_CODEC_ID_TARGA)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 16);
    assert_eq!(f.height, 16);
    assert_eq!(f.format, 2);
    assert!(f.plane(0).chunks(3).all(|px| px == [0, 0, 253]), "px {:?}", &f.plane(0)[..12]);
}

#[test]
fn xpm_two_colors() {
    let xpm = b"/* XPM */\nstatic char *x[] = {\n\"2 1 2 1\",\n\"a c #FF0000\",\n\"b c Blue\",\n\"ab\"\n};\n";
    let mut d = XpmDecoder::new();
    d.open(&AVCodecParameters::new(0, AV_CODEC_ID_XPM)).unwrap();
    d.send_packet(Some(&AVPacket::new(xpm))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 2);
    assert_eq!(f.height, 1);
    // BGRA: red pixel = (0,0,255,255), blue = (255,0,0,255) in memory order
    assert_eq!(&f.plane(0)[..8], &[0u8, 0, 255, 255, 255, 0, 0, 255][..]);
}
