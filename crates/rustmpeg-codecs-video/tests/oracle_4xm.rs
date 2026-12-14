//! 4XM synthetic test: ifr2 frame with two base colors and zero indices.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_4XM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::fourxm::FourXDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn fourxm_ifr2_synthetic() {
    let pkt: [u8; 20] = [105, 102, 114, 50, 12, 0, 0, 0, 0, 248, 224, 7, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_4XM);
    par.width = 16;
    par.height = 16;
    par.extradata = vec![0, 0, 2, 0]; // version = LE32>>16 = 2
    let mut dec = FourXDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 43); // BGR555LE for version<=2... version computed as >>16 of LE = 2 -> version 2 -> pix_fmt BGR555 (43)
    // all pixels color0 = 0xF800 (LE bytes 00 F8) since index bits are 0
    assert!(f.plane(0).chunks_exact(2).all(|c| c == [0u8, 0xF8]), "first bytes: {:?}", &f.plane(0)[..8]);
}

#[test]
fn fourxm_bad_extradata() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_4XM);
    par.width = 16;
    par.height = 16;
    par.extradata = vec![0u8; 3];
    let mut dec = FourXDecoder::new();
    assert!(dec.open(&par).is_err());
}
