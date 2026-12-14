//! VMD synthetic tests: method-2 raw frames, method-1 literal runs,
//! extradata palette.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VMDVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::vmd::VmdDecoder;
use rustmpeg_util::AVPacket;

fn extra(unpack_size: u32) -> Vec<u8> {
    let mut e = vec![0u8; 0x330];
    // palette at +28: entry i = (i, i, i) pre-scale
    for i in 0..256usize {
        let i = i as u8;
        e[28 + i as usize * 3] = i;
        e[28 + i as usize * 3 + 1] = i;
        e[28 + i as usize * 3 + 2] = i;
    }
    e[800..804].copy_from_slice(&unpack_size.to_le_bytes());
    e
}

fn par(w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_VMDVIDEO);
    p.width = w;
    p.height = h;
    p.extradata = extra(0);
    p
}

fn frame_pkt(x: u16, y: u16, xe: u16, ye: u16, flags: u8, body: &[u8]) -> Vec<u8> {
    let mut pkt = vec![0u8; 16];
    pkt[6..8].copy_from_slice(&x.to_le_bytes());
    pkt[8..10].copy_from_slice(&y.to_le_bytes());
    pkt[10..12].copy_from_slice(&xe.to_le_bytes());
    pkt[12..14].copy_from_slice(&ye.to_le_bytes());
    pkt[15] = flags;
    pkt.extend_from_slice(body);
    pkt
}

#[test]
fn vmd_method2_raw() {
    // 4x2: meth=2 raw rows [1,2,3,4],[5,6,7,8]
    let body: &[u8] = &[2, 1, 2, 3, 4, 5, 6, 7, 8];
    let pkt = frame_pkt(0, 0, 3, 1, 0, body);
    let mut dec = VmdDecoder::new();
    dec.open(&par(4, 2)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    assert_eq!(&f.plane(0)[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    // palette[1]: r=g=b=1*4=4 | (v>>6 & 0x30303): v=0xFF040404 -> v>>6=0x03FC1011 &0x30303=0x00010001? compute in test via formula mirror:
    let mut v: u32 = 0xFF00_0000 | (4 << 16) | (4 << 8) | 4;
    v |= (v >> 6) & 0x30303;
    assert_eq!(&f.plane(1)[4..8], &v.to_le_bytes());
}

#[test]
fn vmd_method1_literal_then_inter() {
    // frame1 meth1: row: [0x83, 9,9,9] literal 4? len byte 0x80|3 -> len 4 copy [9,9,9,9]... use 0x83 len4
    let b1: &[u8] = &[1, 0x83, 9, 9, 9, 9, 0x83, 8, 8, 8, 8];
    let pkt1 = frame_pkt(0, 0, 3, 1, 0, b1);
    let mut dec = VmdDecoder::new();
    dec.open(&par(4, 2)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt1))).unwrap();
    let f1 = dec.receive_frame().unwrap();
    assert_eq!(&f1.plane(0)[..8], &[9, 9, 9, 9, 8, 8, 8, 8]);
    // frame2 meth1 interframe: len byte 0x03 -> copy len+1=4 from prev
    let b2: &[u8] = &[1, 0x03, 0x03];
    let pkt2 = frame_pkt(0, 0, 3, 1, 0, b2);
    dec.send_packet(Some(&AVPacket::new(&pkt2))).unwrap();
    let f2 = dec.receive_frame().unwrap();
    assert_eq!(&f2.plane(0)[..8], &[9, 9, 9, 9, 8, 8, 8, 8]);
}

#[test]
fn vmd_extradata_size_required() {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_VMDVIDEO);
    p.width = 4;
    p.height = 2;
    p.extradata = vec![0u8; 10];
    let mut dec = VmdDecoder::new();
    assert!(dec.open(&p).is_err());
}
