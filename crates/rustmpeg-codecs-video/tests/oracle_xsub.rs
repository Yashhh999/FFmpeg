//! XSub synthetic test.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XSUB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::xsub::XsubDecoder;
use rustmpeg_util::{mktag, AVPacket};

#[test]
fn xsub_synthetic() {
    let hex = include_str!("xsub_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(3, AV_CODEC_ID_XSUB);
    par.codec_tag = mktag(b'D', b'X', b'S', b'U') as u32;
    let mut d = XsubDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    assert_eq!(f.width, 4);
    assert_eq!(f.height, 2);
}

#[test]
fn xsub_bad_header_errors() {
    let mut d = XsubDecoder::new();
    d.open(&AVCodecParameters::new(3, AV_CODEC_ID_XSUB)).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 8]))).is_err());
}
