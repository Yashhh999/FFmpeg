//! Escape130 oracle test: synthetic LE-bitstream packets vs oracle decode
//! (AVI 'E130' tag). Exact YUV420P comparison.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ESCAPE130;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::escape130::Escape130Decoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn escape130_oracle_exact() {
    let want = hex_bytes(include_str!("esc_ref.hex").trim());
    assert_eq!(want.len(), 384); // 16x16 yuv420p

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ESCAPE130);
    par.width = 16;
    par.height = 16;
    let mut d = Escape130Decoder::new();
    d.open(&par).unwrap();
    for line in include_str!("esc_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.width, 16);
        let mut got = Vec::new();
        for ch in 0..3 {
            got.extend_from_slice(f.plane(ch));
        }
        assert_eq!(got, want);
    }
}

#[test]
fn escape130_too_small() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ESCAPE130);
    par.width = 16;
    par.height = 16;
    let mut d = Escape130Decoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 16]))).is_err());
}
