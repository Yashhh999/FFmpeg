//! Lagarith synthetic tests (no oracle encoder): solid-color frames and
//! raw/zero-run arith planes with hand-computed expectations.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LAGARITH;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::lagarith::LagarithDecoder;
use rustmpeg_util::AVPacket;

fn par(w: i32, h: i32, bpp: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(1, AV_CODEC_ID_LAGARITH);
    p.width = w;
    p.height = h;
    p.bits_per_coded_sample = bpp;
    p
}

#[test]
fn lagarith_solid_gray() {
    // FRAME_SOLID_GRAY=5, value byte 200, bpp 32 -> GBRAP, 4 planes
    let pkt = [5u8, 200, 0, 0, 0, 0, 0, 0, 0];
    let mut dec = LagarithDecoder::new();
    dec.open(&par(4, 2, 32)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 111);
    for i in 0..4 {
        assert!(f.plane(i).iter().all(|&v| v == 200), "plane {i}");
    }
}

#[test]
fn lagarith_solid_color() {
    // FRAME_SOLID_COLOR=6: [6, G=10, B=20, R=30], bpp24 -> GBRP
    // C: data0=buf[2]=20, data1=buf[1]=10, data2=buf[3]=30
    let pkt = [6u8, 10, 20, 30, 0, 0, 0, 0, 0];
    let mut dec = LagarithDecoder::new();
    dec.open(&par(4, 2, 24)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 71);
    assert!(f.plane(0).iter().all(|&v| v == 20));
    assert!(f.plane(1).iter().all(|&v| v == 10));
    assert!(f.plane(2).iter().all(|&v| v == 30));
}

#[test]
fn lagarith_solid_rgba() {
    // FRAME_SOLID_RGBA=9: [9, G, B, R, A]; data0=B? C: data0=buf2, data1=buf1, data2=buf3, data3=buf4
    let pkt = [9u8, 10, 20, 30, 40, 0, 0, 0, 0];
    let mut dec = LagarithDecoder::new();
    dec.open(&par(4, 2, 32)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 111);
    assert!(f.plane(0).iter().all(|&v| v == 20));
    assert!(f.plane(1).iter().all(|&v| v == 10));
    assert!(f.plane(2).iter().all(|&v| v == 30));
    assert!(f.plane(3).iter().all(|&v| v == 40));
}

#[test]
fn lagarith_yv12_raw_planes() {
    // FRAME_ARITH_YV12=10. Offsets: gu at 1, bv at 5, ry=9.
    // Y plane raw: esc=4 (8? esc<8 branch: esc_count-4=0 -> stored uncompressed)
    // offsets: ry=9, gu and bv point past.
    let w = 2usize;
    let h = 2usize;
    let mut pkt: Vec<u8> = vec![10];
    // gu offset (plane V in C data[2]) later; place: Y at 9 (2*2=4 bytes raw: [4, 1,2,3,4])
    // bv offset (plane U data[1], 1x1) [4, 9]; gu offset (plane V data[2]) [4, 8]
    // layout: [0]=10, [1..5]=gu, [5..9]=bv, [9..]=Y(5B) V(2B) U(2B)... careful C order:
    // Y from offset_ry, data[2] (V) from offset_gu, data[1] (U) from offset_bv
    let y_off = 9u32;
    let v_off = y_off + 5;
    let u_off = v_off + 2;
    pkt.extend_from_slice(&v_off.to_le_bytes()); // gu
    pkt.extend_from_slice(&u_off.to_le_bytes()); // bv
    assert_eq!(pkt.len(), 9);
    pkt.extend_from_slice(&[4, 10, 20, 30, 40]); // Y raw esc=4
    pkt.extend_from_slice(&[4, 80]); // V
    pkt.extend_from_slice(&[4, 90]); // U
    let mut dec = LagarithDecoder::new();
    dec.open(&par(w as i32, h as i32, 24)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 0); // YUV420P
    // Y predictor on [[10,20],[30,40]]: row0 leftpred [10,30]; row1: L=30,
    // TL=buf[-stride]=10 -> x0 mid(30,10,30)=30 +30=60; x1 mid(60,30,80)=60 +40=100
    assert_eq!(&f.plane(0)[..4], &[10, 30, 60, 100]);
    assert_eq!(f.plane(1)[0], 90);
    assert_eq!(f.plane(2)[0], 80);
}
