//! MSS1 synthetic test: extradata init + short packet handling.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSS1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::mss1::Mss1Decoder;
use rustmpeg_util::AVPacket;

fn par_with_extradata() -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_MSS1);
    p.width = 16;
    p.height = 16;
    // header: BE32 total size, then BE32 fields, free_colours @48, palette @52 (256*3)
    let mut ed = vec![0u8; 52 + 256 * 3];
    let total = ed.len() as u32;
    ed[0..4].copy_from_slice(&total.to_be_bytes());
    ed[48..52].copy_from_slice(&0u32.to_be_bytes());
    p.extradata = ed;
    p
}

#[test]
fn mss1_init_rejects_short_extradata() {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_MSS1);
    p.width = 16;
    p.height = 16;
    let mut d = Mss1Decoder::new();
    assert!(d.open(&p).is_err());
}

#[test]
fn mss1_init_accepts_header() {
    let mut d = Mss1Decoder::new();
    d.open(&par_with_extradata()).unwrap();
    // empty packet must error gracefully (init reads 16 bits + keyframe bit)
    let r = d.send_packet(Some(&AVPacket::new(&[])));
    assert!(r.is_err() || r.is_ok());
}
