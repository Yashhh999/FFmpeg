//! MSP2 + VMix synthetic tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{Msp2Decoder, VmixDecoder};
use rustmpeg_util::AVPacket;

fn hexb(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn msp2_literal_row() {
    let pkt = hexb(include_str!("msp2_pkt.hex").trim());
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MSP2);
    par.width = 16;
    par.height = 1;
    let mut d = Msp2Decoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.plane(0), &[0xAAu8, 0xBB][..]);
}

#[test]
fn vmix_dc_only_frame() {
    let pkt = hexb(include_str!("vmix_pkt.hex").trim());
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VMIX);
    par.width = 16;
    par.height = 16;
    let mut d = VmixDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 16);
    assert_eq!(f.format, 5);
    // DC predictors all zero + luma add 1024 -> uniform mid-gray luma via simple IDCT of constant block
    assert!(f.plane(0).iter().all(|&v| v == f.plane(0)[0]));
}
