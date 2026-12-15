//! AMR-WB oracle test: libvo_amrwbenc 23.85k tone vs oracle (native) decode
//! via raw .awb framing (identical priming). Maxerr ~6e-6 (1 ULP).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AMR_WB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::amrwb::AmrWbDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn amrwb_oracle_tone() {
    let ref_b = hex_bytes(include_str!("amrwb_ref.hex").trim());
    let want: Vec<f32> = ref_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_AMR_WB);
    par.sample_rate = 16000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = AmrWbDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("amrwb_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 320);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    assert_eq!(got.len(), want.len());
    let maxerr = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("amrwb maxerr={maxerr}");
    assert!(maxerr <= 1e-4, "sample mismatch, maxerr {maxerr}");
}
