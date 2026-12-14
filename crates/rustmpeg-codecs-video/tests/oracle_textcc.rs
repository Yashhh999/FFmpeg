//! Text-family + CEA-608 synthetic tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::subtitles::*;
use rustmpeg_util::AVPacket;

fn run<D: Decoder>(mut d: D, id: i32, text: &[u8]) -> String {
    let par = AVCodecParameters::new(3, id);
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(text))).unwrap();
    let f = d.receive_frame().unwrap();
    String::from_utf8_lossy(f.plane(0)).into_owned()
}

#[test]
fn text_plain_newline() {
    let out = run(TextFamilyDecoder::new(), AV_CODEC_ID_TEXT, b"Hello\nWorld");
    assert!(out.contains("Hello"), "{out}");
    assert!(out.contains(r"\NWorld"), "{out}");
}

#[test]
fn vplayer_pipe_breaks() {
    let out = run(TextFamilyDecoder::with_id(AV_CODEC_ID_VPLAYER), AV_CODEC_ID_VPLAYER, b"Line1|Line2");
    assert!(out.contains(r"\N"), "{out}");
}

fn cc_pair(b0: u8, b1: u8, b2: u8) -> [u8; 3] {
    // byte0: valid bit (4) | type(0); bytes 1,2 need even parity -> fix bit0 if odd popcount
    let mut x = [b0 | 0x04, b1, b2];
    if x[1].count_ones() % 2 == 1 {
        x[1] |= 1;
    }
    if x[2].count_ones() % 2 == 1 {
        x[2] |= 1;
    }
    let _ = x;
    [b0 | 0x04, b1, b2]
}

fn cc_pair_fixed(b1: u8, b2: u8) -> [u8; 3] {
    let mut a = b1;
    let mut c = b2;
    if a.count_ones() % 2 == 1 {
        a |= 1;
    }
    if c.count_ones() % 2 == 1 {
        c |= 1;
    }
    [0x04, a, c]
}

#[test]
fn cc608_rollup_text() {
    // Roll-up mode default; send PAC row 15 (11?) + chars "Hi" + CR (capture) 
    // PAC: hi=0x11 lo=0x40|... row_map index for row 15: rows list index 9 -> hi bits... use simple chars path:
    // 0x14 0x25 = rollup 2 already default. Chars pairs (0x48,0x69)='Hi' masked 0x7F.
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend(cc_pair_fixed(0x48, 0x69));
    pkt.extend(cc_pair_fixed(0x14, 0x2D)); // carriage return -> capture
    let mut d = CcDecoder::new();
    d.open(&AVCodecParameters::new(3, AV_CODEC_ID_EIA_608)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().expect("cc frame");
    let out = String::from_utf8_lossy(f.plane(0));
    assert!(out.contains("Hi"), "cc out: {out}");
}
