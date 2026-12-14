//! MovText oracle test: MP4-encoded sample packet.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MOV_TEXT;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::movtext::MovTextDecoder;
use rustmpeg_util::AVPacket;

fn hexb(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn movtext_oracle_packet() {
    let pkt = hexb(include_str!("movtext_pkt.hex").trim());
    let extra = hexb(include_str!("movtext_extra.hex").trim());
    let mut par = AVCodecParameters::new(3, AV_CODEC_ID_MOV_TEXT);
    par.extradata = extra;
    let mut d = MovTextDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    let out = String::from_utf8_lossy(f.plane(0));
    assert!(out.contains("Hello XSub"), "movtext out: {out}");
}

#[test]
fn movtext_empty_packet() {
    let mut d = MovTextDecoder::new();
    d.open(&AVCodecParameters::new(3, AV_CODEC_ID_MOV_TEXT)).unwrap();
    d.send_packet(Some(&AVPacket::new(&[0u8, 0]))).unwrap();
    assert!(d.receive_frame().is_err());
}
