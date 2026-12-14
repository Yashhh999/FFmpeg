//! G728 synthetic test: zero-index frames decode without panic, 20 samples/frame.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G728;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::g728::G728Decoder;
use rustmpeg_util::AVPacket;

#[test]
fn g728_zero_frames() {
    let mut d = G728Decoder::new();
    d.open(&AVCodecParameters::new(1, AV_CODEC_ID_G728)).unwrap();
    // 4 vectors per frame * 10 bits = 40 bits = 5 bytes per frame; two frames of zeros
    d.send_packet(Some(&AVPacket::new(&[0u8; 10]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 40);
    assert_eq!(f.plane(0).len(), 40 * 4);
}

#[test]
fn g728_short_packet_errors() {
    let mut d = G728Decoder::new();
    d.open(&AVCodecParameters::new(1, AV_CODEC_ID_G728)).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 3]))).is_err());
}
