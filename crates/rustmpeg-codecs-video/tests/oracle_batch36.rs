//! Wave-36 batch: yuv4, pdv synthetic tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{PdvDecoder, Yuv4Decoder};
use rustmpeg_util::AVPacket;

#[test]
fn yuv4_unpack() {
    // 2x2: one chroma pair: u,v,y00,y01,y10,y11 with u/v XOR 0x80 in stream
    let pkt = [0x80u8 ^ 10, 0x80 ^ 20, 1, 2, 3, 4];
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_YUV4);
    par.width = 2;
    par.height = 2;
    let mut d = Yuv4Decoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.plane(1), &[10u8][..]);
    assert_eq!(f.plane(2), &[20u8][..]);
    assert_eq!(f.plane(0), &[1u8, 2, 3, 4][..]);
}

#[test]
fn pdv_keyframe_zlib() {
    // Build zlib stream of one row (width 8 -> 1 byte/row), height 1, keyframe flag in packet via flags field hack:
    // Our decoder reads pkt.flags bit0 as key. AVPacket::new zeroes flags; set manually.
    let hex = "789c6301200000040001";
    let pktb: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut pkt = AVPacket::new(&pktb);
    pkt.flags = 1;
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_PDV);
    par.width = 8;
    par.height = 1;
    let mut d = PdvDecoder::new();
    d.open(&par).unwrap();
    let r = d.send_packet(Some(&pkt));
    assert!(r.is_ok(), "pdv send: {r:?}");
    let f = d.receive_frame().unwrap();
    assert_eq!(f.plane(0)[0], 4);
}
