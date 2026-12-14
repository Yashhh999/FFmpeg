//! FlashSV v1 oracle test: oracle-encoded packet, pixel-identical decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLASHSV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::flashsv::FlashSvDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn flashsv_red_frame() {
    let pkt_hex = "304030300022789cedc2010900000c04a1ebdf79b01c0f8a75a9aaaaaaaaaaaaaaaa9b1fb862dca6";
    let pkt: Vec<u8> = (0..pkt_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(pkt_hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FLASHSV);
    par.width = 64;
    par.height = 48;
    let mut dec = FlashSvDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.width, 64);
    assert_eq!(f.height, 48);
    let plane = f.plane(0);
    assert_eq!(plane.len(), 64 * 48 * 3);
    // red in BGR24 = 00 00 FF per pixel (oracle-verified value below)
    assert!(plane.chunks(3).all(|px| px == [0, 0, 253]), "first px {:?}", &plane[..12]);
}
