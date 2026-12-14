//! aptX oracle test: oracle-encoded sine, sample-exact vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APTX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::aptx::AptxDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn aptx_oracle_sample_exact() {
    let all_hex = include_str!("aptx_all.hex");
    let data: Vec<u8> = (0..all_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(all_hex.get(i..i + 2)?, 16).ok()).collect();
    let ref_hex = include_str!("aptx_ref.hex");
    let want: Vec<u8> = (0..ref_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(ref_hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_APTX);
    par.sample_rate = 44100;
    let mut d = AptxDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let mut got: Vec<u8> = Vec::new();
    loop {
        match d.receive_frame() {
            Ok(f) => {
                let n = f.nb_samples as usize;
                for i in 0..n {
                    for c in 0..2 {
                        let p = f.plane(c);
                        got.extend_from_slice(&p[i * 4..i * 4 + 4]);
                    }
                }
            }
            Err(_) => break,
        }
    }
    assert_eq!(got.len(), want.len(), "len got {} want {}", got.len(), want.len());
    if got != want {
        let g: Vec<i32> = got.chunks_exact(4).map(|c| i32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        let w: Vec<i32> = want.chunks_exact(4).map(|c| i32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        for (i,(a,b)) in g.iter().zip(w.iter()).enumerate() {
            if a!=b { panic!("sample {i}: got {a} want {b}; ctx got {:?} want {:?}", &g[i.saturating_sub(4)..(i+5).min(g.len())], &w[i.saturating_sub(4)..(i+5).min(w.len())]); }
        }
    }
}
