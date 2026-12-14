//! Indeo2 synthetic intra test (solid 0x80 planes via run codes).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INDEO2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::indeo2::Indeo2Decoder;
use rustmpeg_util::AVPacket;

#[test]
fn indeo2_intra_solid() {
    let hex = include_str!("indeo2_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INDEO2);
    par.width = 32;
    par.height = 16;
    let mut dec = Indeo2Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 6);
    let y = f.plane(0);
    assert_eq!(y.len(), 32 * 16);
    assert!(y.iter().all(|&v| v == 0x80), "y uniq {:?}", { let mut u: Vec<u8> = y.to_vec(); u.sort_unstable(); u.dedup(); u });
    let u = f.plane(1);
    assert_eq!(u.len(), 8 * 4);
    assert!(u.iter().all(|&v| v == 0x80));
}

#[test]
fn indeo2_short_packet_errors() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INDEO2);
    par.width = 32;
    par.height = 16;
    let mut dec = Indeo2Decoder::new();
    dec.open(&par).unwrap();
    assert!(dec.send_packet(Some(&AVPacket::new(&[0u8; 10]))).is_err());
}
