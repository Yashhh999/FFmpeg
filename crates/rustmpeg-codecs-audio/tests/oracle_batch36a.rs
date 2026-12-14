//! Wave-36 audio batch: DSD repack + CNG silence-ish frame.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::{CngDecoder, DsdDecoder};
use rustmpeg_util::AVPacket;

#[test]
fn dsd_lsbf_reverses_bits() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSD_LSBF);
    par.ch_layout.nb_channels = 1;
    let mut d = DsdDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&[0x80u8, 0x01]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 2);
    assert_eq!(f.plane(0), &[0x01u8, 0x80][..]);
}

#[test]
fn dsd_msbf_planar_interleave() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSD_MSBF_PLANAR);
    par.ch_layout.nb_channels = 2;
    let mut d = DsdDecoder::new();
    d.open(&par).unwrap();
    // planar: ch0=[1,2], ch1=[3,4] -> interleaved [1,3,2,4], nb_samples=4/2=2
    d.send_packet(Some(&AVPacket::new(&[1u8, 2, 3, 4]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.plane(0), &[1u8, 3, 2, 4][..]);
}

#[test]
fn cng_empty_packet_frame() {
    let mut d = CngDecoder::new();
    d.open(&AVCodecParameters::new(1, AV_CODEC_ID_COMFORT_NOISE)).unwrap();
    d.send_packet(Some(&AVPacket::new(&[]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 640);
    assert_eq!(f.plane(0).len(), 1280);
}
