//! DV Audio oracle test: hand-crafted NTSC packet vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVAUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::dvaudio::DvAudioDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn dvaudio_ntsc_16bit() {
    let want_b = hex_bytes(include_str!("dv16_ref.hex").trim());
    let want: Vec<i16> = want_b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DVAUDIO);
    par.codec_tag = 0x0215;
    par.ch_layout.nb_channels = 2;
    let mut d = DvAudioDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&hex_bytes(include_str!("dv16_pkts.hex").trim())))).unwrap();
    let f = d.receive_frame().unwrap();
    let got: Vec<i16> = f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got, want);
}

#[test]
fn dvaudio_pal_16bit() {
    let want_b = hex_bytes(include_str!("dvpal_ref.hex").trim());
    let want: Vec<i16> = want_b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DVAUDIO);
    par.codec_tag = 0x0216;
    par.ch_layout.nb_channels = 2;
    let mut d = DvAudioDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&hex_bytes(include_str!("dvpal_pkts.hex").trim())))).unwrap();
    let f = d.receive_frame().unwrap();
    let got: Vec<i16> = f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got, want);
}

#[test]
fn dvaudio_ntsc_12bit() {
    let want_b = hex_bytes(include_str!("dv12_ref.hex").trim());
    let want: Vec<i16> = want_b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DVAUDIO);
    par.codec_tag = 0x0215;
    par.bits_per_coded_sample = 12;
    par.ch_layout.nb_channels = 2;
    let mut d = DvAudioDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&hex_bytes(include_str!("dv12_pkts.hex").trim())))).unwrap();
    let f = d.receive_frame().unwrap();
    let got: Vec<i16> = f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got, want);
}
