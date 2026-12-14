//! MotionPixels oracle test: synthetic packet (single-code table) vs oracle
//! decode (forced motionpixels in AVI). Exact RGB555 comparison.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MOTIONPIXELS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::motionpixels::MotionPixelsDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn motionpixels_oracle_exact() {
    let want = hex_bytes(include_str!("mp_ref.hex").trim());
    assert_eq!(want.len(), 512);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MOTIONPIXELS);
    par.width = 16;
    par.height = 16;
    par.extradata = vec![5, 0];
    let mut d = MotionPixelsDecoder::new();
    d.open(&par).unwrap();
    for line in include_str!("mp_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.width, 16);
        assert_eq!(f.plane(0), &want[..]);
    }
}

#[test]
fn motionpixels_bad_extradata() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MOTIONPIXELS);
    par.width = 16;
    par.height = 16;
    par.extradata = vec![5];
    let mut d = MotionPixelsDecoder::new();
    assert!(d.open(&par).is_err());
}
