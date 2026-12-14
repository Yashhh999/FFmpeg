//! TSCC2 synthetic tests: skip-frame marker + raw-fill macroblock.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TSCC2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::tscc2::Tscc2Decoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

fn par(w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_TSCC2);
    p.width = w;
    p.height = h;
    p
}

#[test]
fn tscc2_skip_frame_type0() {
    let mut dec = Tscc2Decoder::new();
    dec.open(&par(16, 8)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&[0u8; 4]))).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
}

#[test]
fn tscc2_raw_fill_mb() {
    // Frame: type=1, quant0=2, quant1=2, skip1, propsize=1 (val: q=1,len=1 -> 0x41), props=[0x41]
    // slice size byte: odd form: size byte = 0x03 -> size=2? peek&1: size = byte-1 = 2 bytes slice data.
    // Slice bits (LE): mb0 q=1: bits: 1(fill flag),1(fill type?) C: get_bits1=1 -> get_bits1=1 -> fill val byte (LE bits)
    // Write bits: [1,1] then val 0xAB as 8 bits LE (LSB first): bytes: bit0=1,bit1=1,then 0xAB bits lsb-first...
    // LE bitstream byte packing: bit i -> byte i/8 bit i%8. bits: 1,1, then 0xAB LSB-first bits: 1,1,0,1,0,1,0,1
    // byte0 bits: [1,1,1,1,0,1,0,1] = 0b10101111 = 0xAF; remaining bits none.
    // slice size must be 1 byte data but header form (byte-1) with byte=3 gives size 2 -- use LE32 form instead:
    // size LE32 = slice_len<<1 (even peek): slice data 1 byte -> size field = 1<<1 = 2 -> LE32 bytes [02,00,00,00]
    let pkt: [u8; 17] = [1, 2, 2, 0, 1, 0, 0, 0, 65, 8, 0, 0, 0, 175, 190, 250, 42];
    let mut dec = Tscc2Decoder::new();
    dec.open(&par(16, 8)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 5);
    // MB is 16x8: fill writes 8 rows x 16 cols of 0xAB in each plane
    assert!(f.plane(0)[..16].iter().all(|&v| v == 0xAB), "plane0 first row: {:?}", &f.plane(0)[..8]);
    assert!(f.plane(1)[..16].iter().all(|&v| v == 0xAB));
    assert!(f.plane(2)[..16].iter().all(|&v| v == 0xAB));
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}
