//! Interplay format 0x11 synthetic test (solid-color blocks).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INTERPLAY_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::interplay::InterplayDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn interplay_fmt11_solid_blocks() {
    let hex = include_str!("ipv_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INTERPLAY_VIDEO);
    par.width = 16;
    par.height = 8;
    par.bits_per_coded_sample = 8;
    let mut d = InterplayDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    let y = f.plane(0);
    assert_eq!(y.len(), 16 * 8);
    assert!(y[..8].iter().all(|&v| v == 0xAA), "left {:?}", &y[..8]);
    assert!(y[8..16].iter().all(|&v| v == 0xBB), "right {:?}", &y[8..16]);
}

#[test]
fn interplay_bad_format_errors() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INTERPLAY_VIDEO);
    par.width = 16;
    par.height = 8;
    let mut d = InterplayDecoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0x99u8, 1, 0, 0, 0, 0, 0, 0]))).is_err());
}
