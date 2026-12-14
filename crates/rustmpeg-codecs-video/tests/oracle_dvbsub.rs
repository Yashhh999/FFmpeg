//! DVBSUB synthetic test.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVB_SUBTITLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::dvbsub::DvbSubDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn dvbsub_synthetic_rect() {
    let hex = include_str!("dvbsub_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut d = DvbSubDecoder::new();
    d.open(&AVCodecParameters::new(3, AV_CODEC_ID_DVB_SUBTITLE)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    assert_eq!(f.width, 4);
    assert_eq!(f.height, 2);
    assert_eq!(f.plane(0), &[1u8, 1, 1, 1, 2, 2, 2, 2][..]);
}
