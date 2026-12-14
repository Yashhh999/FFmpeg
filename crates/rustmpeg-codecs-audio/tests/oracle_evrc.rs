//! EVRC oracle test: synthetic QCP RATE_FULL frames vs oracle FFmpeg decode.
//! Float comparison gated at 1e-4 (f32 synthesis-order rounding only).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EVRC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::evrc::EvrcDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn evrc_full_oracle() {
    let want_b = hex_bytes(include_str!("evrc_ref.hex").trim());
    let want: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(want.len(), 960);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_EVRC);
    par.sample_rate = 8000;
    let mut d = EvrcDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("evrc_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxerr = maxerr.max((a - b).abs());
    }
    eprintln!("evrc maxerr {maxerr}");
    assert!(maxerr < 1e-4, "maxerr {maxerr}");
}

#[test]
fn evrc_erasure_silence() {
    // SILENCE rate byte (0) with size 1: first byte 0 = SILENCE -> erasure path,
    // still produces a 160-sample frame.
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_EVRC);
    par.sample_rate = 8000;
    let mut d = EvrcDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&[0u8]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 160);
}
