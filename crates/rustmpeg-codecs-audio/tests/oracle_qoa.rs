//! QOA oracle test: hand-crafted packets vs oracle decode (sample-exact).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QOA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::qoa::QoaDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn run(pkt_hex: &str, ref_hex: &str, channels: i32) {
    let want_b = hex_bytes(ref_hex.trim());
    let want: Vec<i16> = want_b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QOA);
    par.ch_layout.nb_channels = channels;
    let mut d = QoaDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&hex_bytes(pkt_hex.trim())))).unwrap();
    let f = d.receive_frame().unwrap();
    let got: Vec<i16> = f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got, want);
}

#[test]
fn qoa_mono_240() {
    let pkts: Vec<&str> = include_str!("qoa_pkts.hex").lines().collect();
    run(pkts[0], include_str!("qoa_ref0.hex"), 1);
}

#[test]
fn qoa_stereo_100() {
    let pkts: Vec<&str> = include_str!("qoa_pkts.hex").lines().collect();
    run(pkts[1], include_str!("qoa_ref1.hex"), 2);
}

#[test]
fn qoa_mono_extreme() {
    let pkts: Vec<&str> = include_str!("qoa_pkts.hex").lines().collect();
    run(pkts[2], include_str!("qoa_ref2.hex"), 1);
}
