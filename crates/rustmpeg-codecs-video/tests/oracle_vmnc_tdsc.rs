//! VMNC raw-chunk + TDSC raw-tile synthetic tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{TdscDecoder, VmncDecoder};
use rustmpeg_util::AVPacket;

#[test]
fn vmnc_raw_32bpp() {
    let pkt: Vec<u8> = vec![
        0, 0, 0, 1, // skip2 + chunks=1 (BE)
        0, 0, 0, 0, 0, 2, 0, 1, // dx dy w h
        0, 0, 0, 0, // enc raw
        0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55,
    ];
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VMNC);
    par.width = 2;
    par.height = 1;
    par.bits_per_coded_sample = 32;
    let mut d = VmncDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 2);
    assert_eq!(f.plane(0), &[0x44u8, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55][..]);
}

#[test]
fn tdsc_raw_tile() {
    let hex = include_str!("tdsc_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_TDSC);
    par.width = 4;
    par.height = 2;
    let mut d = TdscDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 4);
    assert_eq!(f.height, 2);
    assert_eq!(f.format, 2);
    assert_eq!(f.plane(0), &(0..24).collect::<Vec<u8>>()[..]);
}

#[test]
fn vmnc_bad_bpp_errors() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VMNC);
    par.width = 2;
    par.height = 1;
    par.bits_per_coded_sample = 12;
    let mut d = VmncDecoder::new();
    assert!(d.open(&par).is_err());
}
