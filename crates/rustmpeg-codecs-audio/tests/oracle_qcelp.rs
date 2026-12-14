//! QCELP oracle test: synthetic QCP RATE_FULL packets vs oracle FFmpeg decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QCELP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::qcelp::QcelpDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn qcelp_full_oracle() {
    let want_b = hex_bytes(include_str!("qcelp_ref.hex").trim());
    let want: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(want.len(), 960);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QCELP);
    par.sample_rate = 8000;
    let mut d = QcelpDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("qcelp_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        assert_eq!(pkt.len(), 35);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    let mut maxi = 0usize;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        let e = (a - b).abs();
        if e > maxerr {
            maxerr = e;
            maxi = i;
        }
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!("qcelp maxerr {maxerr} at {maxi} got {} want {} rms {} {}", got[maxi], want[maxi], rms(&got), rms(&want));
    assert!(maxerr < 1e-3, "maxerr {maxerr}");
}

#[test]
fn qcelp_erasure_bad_size() {
    // Unknown packet size -> I_F_Q erasure path still yields a frame.
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QCELP);
    par.sample_rate = 8000;
    let mut d = QcelpDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&[7u8; 13]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 160);
}
