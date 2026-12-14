//! Xan WC3 synthetic test: PALT+VGA tagged packet with hand-built
//! Huffman opcode stream and raw imagedata.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XAN_WC3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::xan::XanDecoder;
use rustmpeg_util::AVPacket;

fn build_packet() -> Vec<u8> {
    // PALT: palette entry i = (i, i+1, i+2) mod 256 (pre-gamma)
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(b"PALT");
    pkt.extend_from_slice(&768u32.to_be_bytes());
    for i in 0..768u32 {
        pkt.push((i % 256) as u8);
    }
    // body: header(8) + huffman([1,1,3,0x40]) + image([0,9,8,7])
    let huff: [u8; 4] = [1, 1, 3, 0x40];
    let image: [u8; 4] = [0, 9, 8, 7];
    let h_off = 8usize;
    let s_off = h_off + 4;
    let v_off = s_off;
    let i_off = v_off; // size/vector segments empty
    let mut body: Vec<u8> = Vec::new();
    for v in [h_off, s_off, v_off, i_off] {
        body.extend_from_slice(&(v as u16).to_le_bytes());
    }
    body.extend_from_slice(&huff);
    body.extend_from_slice(&image);
    pkt.extend_from_slice(b"VGA ");
    pkt.extend_from_slice(&(body.len() as u32).to_be_bytes());
    pkt.extend_from_slice(&body);
    pkt
}

#[test]
fn xan_wc3_synthetic() {
    let pkt = build_packet();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_XAN_WC3);
    par.width = 4;
    par.height = 1;
    let mut dec = XanDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 11); // PAL8
    // opcode1: flag 0->1, copy prev 1px (=0); opcode3: flag 1->0, output [9,8,7]
    assert_eq!(&f.plane(0)[..4], &[0, 9, 8, 7]);
    // palette[0] u32 = 0xFF<<24 | gamma(0)<<16 | gamma(1)<<8 | gamma(2), LE bytes:
    assert_eq!(&f.plane(1)[..4], &[0x10, 0x09, 0x00, 0xFF]);
}
