//! Synthetic MSZH packet tests (no mszh encoder in oracle ffmpeg):
//! hand-built COMP_MSZH literal/backref streams; expected planes are
//! computed independently from the stream semantics.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::lcl::LclDecoder;
use rustmpeg_util::AVPacket;

fn par_rgb24(w: i32, h: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSZH);
    par.width = w;
    par.height = h;
    // extradata: [4]=IMGTYPE_RGB24(2), [5]=COMP_MSZH(0), [6]=flags(0), [7]=CODEC_MSZH(1)
    par.extradata = vec![0, 0, 0, 0, 2, 0, 0, 1];
    par
}

#[test]
fn mszh_literal_rgb24() {
    let (w, h) = (64usize, 48usize);
    // decomp stream rows are bottom-up, tight 3*w bytes (3*w % 4 == 0)
    let mut raw = vec![0u8; w * 3 * h];
    for i in 0..raw.len() {
        raw[i] = ((i * 37 + 11) % 251) as u8;
    }
    // MSZH literal stream: mask byte 0x00 followed by literal bytes.
    let mut pkt_data: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        pkt_data.push(0x00);
        let take = (raw.len() - i).min(32);
        pkt_data.extend_from_slice(&raw[i..i + take]);
        i += take;
        if take < 32 {
            break;
        }
    }
    let mut dec = LclDecoder::new(AV_CODEC_ID_MSZH);
    dec.open(&par_rgb24(w as i32, h as i32)).unwrap();
    let pkt = AVPacket::new(&pkt_data);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.format, rustmpeg_util::AV_PIX_FMT_BGR24);
    let plane = frame.plane(0);
    let mut expect = vec![0u8; w * 3 * h];
    for row in 0..h {
        let srow = h - 1 - row;
        expect[row * w * 3..(row + 1) * w * 3]
            .copy_from_slice(&raw[srow * w * 3..(srow + 1) * w * 3]);
    }
    assert_eq!(&plane[..w * 3 * h], &expect[..], "mszh literal rgb24 mismatch");
}

#[test]
fn mszh_backref_rgb24() {
    // 4x1 RGB24, decomp_size = FFALIGN(12,4)*1 = 12.
    // mask 0b01000000: op1 literal "ABCD", op2 backref ofs=4 cnt=4
    // ("ABCD"), op3 literal "EFGH".
    let pkt_data: Vec<u8> = vec![
        0x40, b'A', b'B', b'C', b'D', 0x04, 0x00, b'E', b'F', b'G', b'H',
    ];
    let mut dec = LclDecoder::new(AV_CODEC_ID_MSZH);
    dec.open(&par_rgb24(4, 1)).unwrap();
    let pkt = AVPacket::new(&pkt_data);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    let plane = frame.plane(0);
    let expect: [u8; 12] = [
        b'A', b'B', b'C', b'D', b'A', b'B', b'C', b'D', b'E', b'F', b'G', b'H',
    ];
    assert_eq!(&plane[..12], &expect, "mszh backref mismatch");
}
