//! 012v synthetic test: hand-packed 6-pixel group.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_012V;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::zero12v::Zero12vDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn zero12v_unpack_group() {
    // One group: words w0..w3 (LE32). Decoder extracts (>>4, <<6-ish masks):
    // w0: U=(w0<<6)&0xFFC0, Y0=(w0>>4)&0xFFC0, V=(w0>>14)&0xFFC0
    // Choose w0 = 0 (all zero) -> U0=Y0=V0=0; w1: Y1=(w1<<6)&0xFFC0 etc.
    // Use w1 = 0x00000400: Y1=(0x400<<6)&0xFFC0 = 0x10000&0xFFC0=0; U1=(0x400>>4)&0xFFC0=0x40&0xFFC0=64; Y2=(0x400>>14)=0
    // Simpler distinctive: w0=0x00010000: U0=0; Y0=(0x10000>>4)&0xFFC0=0x1000&0xFFC0=0x1000; V0=(0x10000>>14)&0xFFC0=4&0xFFC0=0
    let mut pkt: Vec<u8> = Vec::new();
    for w in [0x0001_0000u32, 0x0000_0400, 0, 0] {
        pkt.extend_from_slice(&w.to_le_bytes());
    }
    // pad to stride = width*8/3 = 16 for width 6 (one group = 16 bytes exactly)
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_012V);
    par.width = 6;
    par.height = 1;
    par.codec_tag = u32::from_le_bytes(*b"012v");
    let mut dec = Zero12vDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 47);
    let y: Vec<u16> = f.plane(0).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let u: Vec<u16> = f.plane(1).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(y[0], 0x1000);
    assert_eq!(u[1], 64);
    assert_eq!(y[1], 0);
}
