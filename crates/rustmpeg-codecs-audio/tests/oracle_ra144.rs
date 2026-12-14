//! RA144 oracle test: real_144-encoded sine, sample-exact vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RA_144;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::ra144::Ra144Decoder;
use rustmpeg_util::AVPacket;

#[test]
fn ra144_oracle_sample_exact() {
    let hex = include_str!("ra144_all.hex");
    let data: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let ref_hex = include_str!("ra144_ref.hex");
    let want: Vec<u8> = (0..ref_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(ref_hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RA_144);
    par.sample_rate = 8000;
    let mut d = Ra144Decoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<u8> = Vec::new();
    for chunk in data.chunks(20) {
        d.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        got.extend_from_slice(f.plane(0));
    }
    assert_eq!(got.len(), want.len());
    if got != want {
        let g: Vec<i16> = got.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let w: Vec<i16> = want.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let diffs: Vec<usize> = g.iter().zip(w.iter()).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
        panic!("ndiff {} first {:?} got {:?} want {:?}", diffs.len(), &diffs[..diffs.len().min(10)], &g[118..128], &w[118..128]);
    }
}
