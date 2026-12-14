//! Wave-32 batch 2: aasc (raw), wnv1, zerocodec, mmvideo.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::{AascDecoder, MmVideoDecoder, Wnv1Decoder, ZeroCodecDecoder};
use rustmpeg_util::{mktag, AVPacket};

fn par(id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, id);
    p.width = w;
    p.height = h;
    p
}

#[test]
fn aasc_raw24() {
    let mut p = par(AV_CODEC_ID_AASC, 4, 2);
    p.bits_per_coded_sample = 24;
    p.codec_tag = mktag(b'A', b'A', b'S', b'C') as u32;
    // compr=0, body rows bottom-up: row1=[16..28], row0=[0..12], stride=(4*3+3)&~3=12
    let mut pkt = vec![0u8, 0, 0, 0];
    pkt.extend(16..28);
    pkt.extend(0..12);
    let mut d = AascDecoder::new();
    d.open(&p).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.width, 4);
    assert_eq!(&f.plane(0)[..12], &(0..12).collect::<Vec<u8>>()[..]);
    assert_eq!(&f.plane(0)[12..24], &(16..28).collect::<Vec<u8>>()[..]);
}

#[test]
fn wnv1_solid128() {
    let hex = include_str!("wnv_pkt.hex");
    let pkt: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let mut d = Wnv1Decoder::new();
    d.open(&par(AV_CODEC_ID_WNV1, 4, 1)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 5);
    assert!(f.plane(0).iter().all(|&v| v == 128), "y {:?}", f.plane(0));
    assert!(f.plane(1).iter().all(|&v| v == 128));
    assert!(f.plane(2).iter().all(|&v| v == 128));
}

#[test]
fn zerocodec_key_then_inter() {
    let key_hex = include_str!("zc_key.hex");
    let inter_hex = include_str!("zc_inter.hex");
    let dec = |h: &str| -> Vec<u8> { (0..h.len()).step_by(2).filter_map(|i| u8::from_str_radix(h.get(i..i + 2)?, 16).ok()).collect() };
    let mut d = ZeroCodecDecoder::new();
    d.open(&par(AV_CODEC_ID_ZEROCODEC, 4, 2)).unwrap();
    let mut k = AVPacket::new(&dec(key_hex));
    k.flags = 1;
    d.send_packet(Some(&k)).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.plane(0), &[(1..=8).collect::<Vec<u8>>(), (9..=16).collect::<Vec<u8>>()].concat()[..]);
    let mut p2 = AVPacket::new(&dec(inter_hex));
    p2.flags = 0;
    d.send_packet(Some(&p2)).unwrap();
    let f2 = d.receive_frame().unwrap();
    // bottom row first byte 0 -> copy prev bottom first byte (9); top row first byte 0 -> copy prev top first byte (1)
    assert_eq!(f2.plane(0)[8], 9);
    assert_eq!(f2.plane(0)[0], 1);
}

#[test]
fn mmvideo_intra_runs() {
    // type 0x8, preamble 6 bytes: [08 00, pad4]; body: color|0x80 single px 0x55, then run: len_code=2 (run 4) color 0xAA, width 8 height 2
    let mut pkt = vec![0x08u8, 0x00, 0, 0, 0, 0];
    pkt.extend([0x80 | 0x55, 2, 0xAA]); // 1px + 4px run = 5 ... need fill 8: another run len_code=1 (run3) color 0xBB? total 1+4+3=8
    pkt.extend([1, 0xBB]);
    // second row via more codes? decoder continues until data end or y>=height; leave rest zero
    let mut d = MmVideoDecoder::new();
    d.open(&par(AV_CODEC_ID_MMVIDEO, 8, 2)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    assert_eq!(&f.plane(0)[..8], &[0xD5, 0xAA, 0xAA, 0xAA, 0xAA, 0xBB, 0xBB, 0xBB]);
}
