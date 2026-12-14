//! DDS synthetic uncompressed BGR24 test.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DDS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::dds::DdsDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn dds_bgr24_raw() {
    let hex = include_str!("dds_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut d = DdsDecoder::new();
    d.open(&AVCodecParameters::new(0, AV_CODEC_ID_DDS)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 2);
    assert_eq!(f.height, 1);
    assert_eq!(f.format, 2);
    assert_eq!(f.plane(0), &[10u8, 20, 30, 40, 50, 60][..]);
}

#[test]
fn dds_bad_magic_errors() {
    let mut d = DdsDecoder::new();
    d.open(&AVCodecParameters::new(0, AV_CODEC_ID_DDS)).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 128]))).is_err());
}
