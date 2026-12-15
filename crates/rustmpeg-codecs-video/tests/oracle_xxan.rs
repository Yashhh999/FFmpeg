//! XXAN (xan_wc4) oracle test: synthetic type-0 frame vs oracle decode
//! (AVI 'XXAN' tag). Exact YUV420P comparison.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XAN_WC4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::xxan::XxanDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn xxan_type0_oracle_exact() {
    let want = hex_bytes(include_str!("xx_ref.hex").trim());
    assert_eq!(want.len(), 384);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_XAN_WC4);
    par.width = 16;
    par.height = 16;
    let mut d = XxanDecoder::new();
    d.open(&par).unwrap();
    for line in include_str!("xx_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        let mut got = Vec::new();
        for ch in 0..3 {
            got.extend_from_slice(f.plane(ch));
        }
        assert_eq!(got, want);
    }
}

#[test]
fn xxan_bad_ftype() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_XAN_WC4);
    par.width = 16;
    par.height = 16;
    let mut d = XxanDecoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[9u8, 0, 0, 0]))).is_err());
}
