//! AMR-NB oracle test: libopencore-encoded 12.2k tone vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AMR_NB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::amrnb::AmrNbDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn amrnb_12k2_oracle_close() {
    let want_b = hex_bytes(include_str!("amr_ref.hex").trim());
    let want: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(want.len() % 160, 0);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_AMR_NB);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = AmrNbDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("amr_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    assert_eq!(got.len(), want.len(), "got {} want {}", got.len(), want.len());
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
    eprintln!("amrnb maxerr {maxerr} at {maxi} got {} want {} rms {} {}", got[maxi], want[maxi], rms(&got), rms(&want));
    assert!(maxerr < 1e-2, "maxerr {maxerr}");
}
