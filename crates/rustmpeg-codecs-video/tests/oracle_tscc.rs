//! TSCC synthetic test: zlib(MSRLE) packet, cross-checked against the
//! oracle ffmpeg decoder on AVI (pixel-identical).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TSCC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::tscc::TsccDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn tscc_pal8_zlib_msrle() {
    // zlib.compress([0,4,1,2,3,4, 0,0, 0,4,5,6,7,8, 0,0, 0,1])
    let pkt: [u8; 26] = [
        120, 156, 99, 96, 97, 100, 98, 102, 97, 96, 96, 96, 97, 101, 99, 231, 96, 96, 96, 96, 4, 0,
        1, 171, 0, 46,
    ];
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TSCC);
    par.width = 4;
    par.height = 2;
    par.bits_per_coded_sample = 8;
    let mut dec = TsccDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 11); // PAL8
    assert_eq!(&f.plane(0)[..8], &[5, 6, 7, 8, 1, 2, 3, 4]);
}

#[test]
fn tscc_unknown_bpp_errors() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TSCC);
    par.width = 4;
    par.height = 2;
    par.bits_per_coded_sample = 12;
    let mut dec = TsccDecoder::new();
    assert!(dec.open(&par).is_err());
}
