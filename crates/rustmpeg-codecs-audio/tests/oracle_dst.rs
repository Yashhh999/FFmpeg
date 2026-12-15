//! DST oracle test: Python-encoded arithmetic frames (mirrors dstdec.c
//! ac_get exactly) + raw path, decoded by Rust decoder. Byte-exact.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DST;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::dst::DstDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn run(pkt_hex: &str, ref_hex: &str, channels: i32) {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DST);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = channels;
    let mut d = DstDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&hex_bytes(pkt_hex.trim())))).unwrap();
    let f = d.receive_frame().unwrap();
    let want = hex_bytes(ref_hex.trim());
    assert_eq!(f.plane(0), want.as_slice());
}

#[test]
fn dst_arith_mono() {
    let pkts: Vec<&str> = include_str!("dst_pkts.hex").lines().collect();
    run(pkts[0], include_str!("dst_ref0.hex"), 1);
}

#[test]
fn dst_arith_stereo() {
    let pkts: Vec<&str> = include_str!("dst_pkts.hex").lines().collect();
    run(pkts[1], include_str!("dst_ref1.hex"), 2);
}

#[test]
fn dst_raw_path() {
    let pkts: Vec<&str> = include_str!("dst_pkts.hex").lines().collect();
    run(pkts[2], include_str!("dst_ref2.hex"), 1);
}

#[test]
fn dst_arith_coded_tables() {
    let pkts: Vec<&str> = include_str!("dst_pkts.hex").lines().collect();
    run(pkts[3], include_str!("dst_ref3.hex"), 1);
}
