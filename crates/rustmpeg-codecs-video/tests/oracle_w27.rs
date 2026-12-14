//! Batch tests for wave-27 video decoders:
//! - KGV1: synthetic packet (raw1111 pixels) vs hand-computed plane.
//! - LSCR: synthetic packet (deflate via our bitstream deflate +
//!   filter-type rows) vs hand-computed plane.
//! - SGI/SunRaster/XBM live in the image crate tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::kgv1::Kgv1Decoder;
use rustmpeg_codecs_video::lscr::LscrDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn kgv1_synthetic_raw() {
    // 8x8 frame: header (w-1)=0,(h-1)=0 then 64 raw rgb555 LE16 pixels
    let mut pkt: Vec<u8> = vec![0, 0];
    let mut expect: Vec<u8> = Vec::new();
    for i in 0..64u16 {
        let v = 0x1000 + i * 37;
        pkt.extend_from_slice(&v.to_le_bytes());
        expect.extend_from_slice(&v.to_le_bytes());
    }
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_KGV1);
    par.width = 8;
    par.height = 8;
    let mut dec = Kgv1Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..expect.len()], &expect[..], "kgv1 raw mismatch");
}

#[test]
fn kgv1_synthetic_backref() {
    // 16x8: first pixel raw 0x1234, then intra-copy count=2 offset=1:
    // code = 0x8000 | (0<<13) | (offset-1=0) = 0x8000... wait count2 path:
    // (code & 0x6000)==0 -> count 2, offset=(code&0x1FFF)+1.
    // pixel0=0x1234 (raw), then code 0x8000 (offset1,count2) repeats it twice,
    // then raw pixels to fill 128.
    let mut pkt: Vec<u8> = vec![1, 0]; // w=16,h=8
    pkt.extend_from_slice(&0x1234u16.to_le_bytes());
    pkt.extend_from_slice(&0x8000u16.to_le_bytes());
    let mut expect: Vec<u8> = Vec::new();
    for _ in 0..3 {
        expect.extend_from_slice(&0x1234u16.to_le_bytes());
    }
    for i in 0..125u16 {
        let v = 0x2000 + i;
        pkt.extend_from_slice(&v.to_le_bytes());
        expect.extend_from_slice(&v.to_le_bytes());
    }
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_KGV1);
    par.width = 16;
    par.height = 8;
    let mut dec = Kgv1Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..expect.len()], &expect[..], "kgv1 backref mismatch");
}

#[test]
fn lscr_synthetic() {
    // 8x2 BGR24, one block covering full frame. Rows in stream are
    // PNG-filtered (filter 0) in BLOCK order (top row of block first);
    // decoder writes bottom-up (block row0 -> frame bottom row).
    let (w, h) = (8usize, 2usize);
    let row0: Vec<u8> = (0..w * 3).map(|i| (i * 3 + 1) as u8).collect();
    let row1: Vec<u8> = (0..w * 3).map(|i| (i * 5 + 2) as u8).collect();
    let mut raw: Vec<u8> = Vec::new();
    raw.push(0);
    raw.extend_from_slice(&row0);
    raw.push(0);
    raw.extend_from_slice(&row1);
    let zdata = rustmpeg_bitstream::inflate::deflate_zlib_fixed(&raw);
    // IDAT chunk: BE32 len, 'IDAT', payload, CRC(4 zero bytes - decoder ignores CRC)
    let mut idat: Vec<u8> = Vec::new();
    idat.extend_from_slice(&(zdata.len() as u32).to_be_bytes());
    idat.extend_from_slice(b"IDAT");
    idat.extend_from_slice(&zdata);
    idat.extend_from_slice(&[0, 0, 0, 0]);
    // packet: nb_blocks LE16=1, rect x,y,x2,y2 LE16, size LE32, then idat
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&1u16.to_le_bytes());
    pkt.extend_from_slice(&0u16.to_le_bytes());
    pkt.extend_from_slice(&0u16.to_le_bytes());
    pkt.extend_from_slice(&(w as u16).to_le_bytes());
    pkt.extend_from_slice(&(h as u16).to_le_bytes());
    pkt.extend_from_slice(&(idat.len() as u32).to_le_bytes());
    pkt.extend_from_slice(&idat);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LSCR);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = LscrDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    // bottom-up: frame row0 = block row1, frame row1 = block row0
    let mut expect: Vec<u8> = Vec::new();
    expect.extend_from_slice(&row1);
    expect.extend_from_slice(&row0);
    assert_eq!(&frame.plane(0)[..expect.len()], &expect[..], "lscr mismatch");
}
