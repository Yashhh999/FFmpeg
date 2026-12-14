//! SIPR tests: synthetic packets (oracle container path is RealMedia with
//! subpacket interleaving; packet-level decode verified for shape/sanity,
//! exact oracle comparison pending an RM interleaver fixture).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIPR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::sipr::SiprDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn sipr_8k5_smoke() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SIPR);
    par.block_align = 19; // MODE_8k5
    par.sample_rate = 8000;
    let mut d = SiprDecoder::new();
    d.open(&par).unwrap();
    for line in include_str!("sipr_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 144);
        assert!(f.plane(0).iter().any(|&b| b != 0), "silent frame");
    }
}

#[test]
fn sipr_bad_packet_too_small() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SIPR);
    par.block_align = 19;
    let mut d = SiprDecoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 5]))).is_err());
}
