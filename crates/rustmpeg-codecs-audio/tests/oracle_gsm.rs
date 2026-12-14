//! GSM oracle test: libgsm-encoded sine, sample-exact vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GSM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::gsm::GsmDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn gsm_oracle_frames_sample_exact() {
    let all_hex = include_str!("gsm_all.hex");
    let data: Vec<u8> = (0..all_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(all_hex.get(i..i + 2)?, 16).ok()).collect();
    let ref_hex = include_str!("gsm_ref.hex");
    let want: Vec<u8> = (0..ref_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(ref_hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM);
    par.sample_rate = 8000;
    let mut d = GsmDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<u8> = Vec::new();
    for chunk in data.chunks(33) {
        if chunk.len() < 33 {
            break;
        }
        d.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        assert_eq!(f.format, 1);
        got.extend_from_slice(f.plane(0));
    }
    assert_eq!(got.len(), want.len());
    if got != want {
        let g16: Vec<i16> = got.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let w16: Vec<i16> = want.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        for (i, (g, w)) in g16.iter().zip(w16.iter()).enumerate() {
            if g != w {
                panic!("sample {i}: got {g} want {w}");
            }
        }
    }
}
