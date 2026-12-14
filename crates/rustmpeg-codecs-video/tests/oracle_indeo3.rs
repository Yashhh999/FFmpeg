//! Indeo3 synthetic test: minimal keyframe, whole-plane INTRA cell with
//! RLE-FD copies of the prediction line (0x40 -> output 0x80).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INDEO3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::indeo3::Indeo3Decoder;
use rustmpeg_util::AVPacket;

#[test]
fn indeo3_minimal_keyframe() {
    let pkt: [u8; 116] = [
        0, 0, 0, 0, 0, 0, 0, 0, 60, 82, 77, 70, 116, 0, 0, 0,
        32, 0, 4, 0, 32, 3, 0, 0, 0, 0, 0, 0, 16, 0, 16, 0,
        48, 0, 0, 0, 77, 0, 0, 0, 70, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 176, 0, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253,
        253, 253, 253, 253, 253, 253, 0, 0, 0, 0, 176, 0, 253, 0, 0, 0,
        0, 176, 0, 253, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INDEO3);
    par.width = 16;
    par.height = 16;
    let mut dec = Indeo3Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 6); // YUV410P
    let p0=f.plane(0); for r in 0..16 { assert!(p0[r*16..(r+1)*16].iter().all(|&v| v == 0x80), "row {}: {:?}", r, &p0[r*16..(r+1)*16]); }
    assert!(f.plane(1).iter().all(|&v| v == 0x80));
    assert!(f.plane(2).iter().all(|&v| v == 0x80));
}
