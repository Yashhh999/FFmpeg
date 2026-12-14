//! Fraps synthetic tests (no oracle encoder): hand-built v0/v1 packets
//! with independently computed expectations.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FRAPS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::fraps::FrapsDecoder;
use rustmpeg_util::AVPacket;

fn par(w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_FRAPS);
    p.width = w;
    p.height = h;
    p
}

#[test]
fn fraps_v1_bgr24_flip() {
    // 4x2 BGR24 upside-down: rows stored bottom-first
    let mut pkt: Vec<u8> = vec![1, 0, 0, 0];
    // stored row0 = image bottom row: bytes 0..12 = [1..12]
    // stored row1 = image top row: [13..24]
    pkt.extend_from_slice(&(1u8..=24).collect::<Vec<u8>>());
    let mut dec = FrapsDecoder::new();
    dec.open(&par(4, 2)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 3); // BGR24
    assert_eq!(&f.plane(0)[..12], &(13u8..=24).collect::<Vec<u8>>()[..]);
    assert_eq!(&f.plane(0)[12..24], &(1u8..=12).collect::<Vec<u8>>()[..]);
}

#[test]
fn fraps_v0_yuv420_reorder() {
    // 8x2: one group. luma1 = 8B of 1, luma2 = 8B of 2, cr = 4B of 3, cb = 4B of 4.
    let mut pkt: Vec<u8> = vec![0, 0, 0, 0];
    pkt.extend_from_slice(&[1u8; 8]);
    pkt.extend_from_slice(&[2u8; 8]);
    pkt.extend_from_slice(&[3u8; 4]);
    pkt.extend_from_slice(&[4u8; 4]);
    let mut dec = FrapsDecoder::new();
    dec.open(&par(8, 2)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 12); // YUVJ420P
    assert!(f.plane(0)[..8].iter().all(|&v| v == 1));
    assert!(f.plane(0)[8..16].iter().all(|&v| v == 2));
    // cr plane is data[1] in frame but stored third -> C puts cr at data[1], cb at data[2]
    assert!(f.plane(1).iter().all(|&v| v == 3));
    assert!(f.plane(2).iter().all(|&v| v == 4));
}

#[test]
fn fraps_v2_huffman() {
    // Balanced tree (all counts 1): code(sym) = 8-bit sym (verified against
    // the oracle decoder on the same bytes via AVI). Y deltas [10..17,1...],
    // chroma deltas 0 -> +0x80 offset gives 128.
    fn plane(syms: &[u8]) -> Vec<u8> {
        let mut v: Vec<u8> = Vec::new();
        for _ in 0..256 {
            v.extend_from_slice(&1u32.to_le_bytes());
        }
        let mut payload = syms.to_vec();
        while payload.len() % 4 != 0 {
            payload.push(0);
        }
        for c in payload.chunks_exact_mut(4) {
            c.reverse();
        }
        v.extend_from_slice(&payload);
        v
    }
    let mut yp_syms = vec![0u8; 32];
    for x in 0..8 {
        yp_syms[x] = 10 + x as u8;
    }
    for s in yp_syms.iter_mut().skip(8) {
        *s = 1;
    }
    let yp = plane(&yp_syms);
    let cp = plane(&[0u8; 8]);
    let o0 = 16usize;
    let o1 = o0 + yp.len();
    let o2 = o1 + cp.len();
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&2u32.to_le_bytes());
    pkt.extend_from_slice(b"FPSx");
    pkt.extend_from_slice(&(o0 as u32).to_le_bytes());
    pkt.extend_from_slice(&(o1 as u32).to_le_bytes());
    pkt.extend_from_slice(&(o2 as u32).to_le_bytes());
    pkt.extend_from_slice(&yp);
    pkt.extend_from_slice(&cp);
    pkt.extend_from_slice(&cp);
    let mut dec = FrapsDecoder::new();
    dec.open(&par(8, 4)).unwrap();
    dec.send_packet(Some(&rustmpeg_util::AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 12);
    let exp: Vec<u8> = (0..32u8).map(|i| {
        let (y, x) = (i / 8, i % 8);
        let s = if y == 0 { 10 + x } else { 1 };
        // cumulative via above-row predictor: value(y,x) = s + value(y-1,x)
        let mut v = s;
        let mut yy = y;
        while yy > 0 {
            yy -= 1;
            v += if yy == 0 { 10 + x } else { 1 };
        }
        v
    }).collect();
    assert_eq!(&f.plane(0)[..32], &exp[..]);
    assert!(f.plane(1).iter().all(|&v| v == 128));
    assert!(f.plane(2).iter().all(|&v| v == 128));
}

#[test]
fn fraps_v1_pal8() {
    // header [1,2,0,0], palette 256*4, pixels w*h
    let mut pkt: Vec<u8> = vec![1, 2, 0, 0];
    for i in 0..256u32 {
        pkt.extend_from_slice(&i.to_le_bytes());
    }
    pkt.extend_from_slice(&[10, 20, 30, 40]);
    let mut dec = FrapsDecoder::new();
    dec.open(&par(2, 2)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 11); // PAL8
    assert_eq!(&f.plane(0)[..4], &[10, 20, 30, 40]);
    assert_eq!(f.plane(1)[4 * 4], 4); // palette[4] low byte
    assert_eq!(f.plane(1)[4 * 4 + 3], 0xFF);
}
