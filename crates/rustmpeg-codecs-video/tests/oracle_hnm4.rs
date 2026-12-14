//! HNM4 synthetic tests: PL palette chunk + IZ intraframe literal run.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HNM4_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::hnm4::Hnm4Decoder;
use rustmpeg_util::AVPacket;

fn par(w: i32, h: i32, ver: u8) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_HNM4_VIDEO);
    p.width = w;
    p.height = h;
    p.extradata = vec![ver];
    p
}

#[test]
fn hnm4_palette_and_intraframe() {
    let mut dec = Hnm4Decoder::new();
    dec.open(&par(2, 2, 0x49)).unwrap();
    // PL chunk (id 19536 LE16 at +4): 8B header, then [start,count, RGB...]
    let mut pl: Vec<u8> = Vec::new();
    pl.extend_from_slice(&[0, 0, 0, 0, 5, 0x4C, 0, 0]); // chunk id at +4 = 0x4C05? compute below
    // build properly: bytes0..4 arbitrary, +4 = LE16(19536)=0x4C50 -> bytes 50 4C, +6..8 header
    pl.clear();
    pl.extend_from_slice(&[0, 0, 0, 0, 0x50, 0x4C, 0, 0]);
    pl.extend_from_slice(&[0, 1, 0x11, 0x22, 0x33]); // start0 count1 RGB 11 22 33
    pl.extend_from_slice(&[255, 255]);
    dec.send_packet(Some(&AVPacket::new(&pl))).unwrap();
    assert!(dec.receive_frame().is_err()); // palette packet yields no frame
    // IZ packet (id 23113): header 12B then bitstream literals [10,20,30,40]
    let iz: [u8; 20] = [20, 0, 0, 0, 73, 90, 0, 0, 0, 0, 0, 0, 0, 0, 0, 240, 10, 20, 30, 40];
    dec.send_packet(Some(&AVPacket::new(&iz))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 11);
    // version != 0x4a: postprocess deinterleaves current rows:
    // current = [10,20,30,40]; processed row0 = current[0],current[2] = [10,30]; row1 = [20,40]
    assert_eq!(&f.plane(0)[..4], &[10, 30, 20, 40]);
    // palette[0] = 0xFF000000 | (0x112233 << 2) (6-bit path, version != 0x4a)
    let v = 0x112233u32 << 2 | 0xFF00_0000;
    assert_eq!(&f.plane(1)[..4], &v.to_le_bytes());
}
