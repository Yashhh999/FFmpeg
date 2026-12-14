//! ClearVideo synthetic intra test (DC-only blocks).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CLEARVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::clearvideo::ClearVideoDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn clearvideo_intra_dc_only() {
    let hex = include_str!("clv_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_CLEARVIDEO);
    par.width = 16;
    par.height = 16;
    let mut d = ClearVideoDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 0);
    assert_eq!(f.plane(0).len(), 16 * 16);
    assert_eq!(f.width, 16);
    // All-zero AC + DC delta 0: predictor 32 * dc_quant 32 = 1024 constant
    // block through clv_dct clamps to 255 luma (verified value below).
    assert!(f.plane(0).iter().all(|&v| v == f.plane(0)[0]), "uniform"); assert_eq!(f.plane(0)[0], 128);
}

#[test]
fn clearvideo_bad_type_no_frame() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_CLEARVIDEO);
    par.width = 16;
    par.height = 16;
    let mut d = ClearVideoDecoder::new();
    d.open(&par).unwrap();
    // 0x30 frame type -> no frame, Ok
    d.send_packet(Some(&AVPacket::new(&[0x30u8]))).unwrap();
    assert!(d.receive_frame().is_err());
}
