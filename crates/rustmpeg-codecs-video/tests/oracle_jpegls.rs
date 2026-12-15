//! JPEG-LS oracle tests.
//!
//! Each case is a `.jls` stream plus the raw frame produced by oracle
//! FFmpeg 9.1 decoding it. JPEG-LS is lossless (or near-lossless, where the
//! oracle output is the reconstructed frame), so comparisons are byte-exact.
//!
//! Most streams were encoded by the oracle `jpegls` encoder; the ILV=0 RGB,
//! restart-interval, point-transform and explicit-LSE streams were produced
//! by a reference encoder (a port of libavcodec/jpeglsenc.c extended with
//! those features) and validated by decoding them with the oracle.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEGLS};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::jpegls::JpegLsDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn hex_lines(s: &str) -> Vec<&str> {
    s.lines().map(str::trim).filter(|l| !l.is_empty()).collect()
}

/// (name, width, height, rgb24 output)
const CASES: &[(&str, i32, i32, bool)] = &[
    ("gray_grad", 48, 32, false),
    ("rgb_grad", 48, 32, true),
    ("gray_noise", 32, 24, false),
    ("rgb_noise", 16, 16, true),
    ("gray_flat", 64, 8, false),
    ("rgb_flat", 8, 8, true),
    ("gray_1x1", 1, 1, false),
    ("rgb_1x1", 1, 1, true),
    ("gray_3x1", 3, 1, false),
    ("gray_1x3", 1, 3, false),
    ("rgb_5x1", 5, 1, true),
    ("gray_near1", 48, 32, false),
    ("rgb_near1", 48, 32, true),
    ("gray_near2", 32, 24, false),
    ("gray_near1_hand", 24, 20, false),
    ("rgb_big", 128, 96, true),
    ("rgb_ilv0", 16, 12, true),
    ("gray_restart4", 16, 16, false),
    ("rgb_restart2", 8, 8, true),
    ("gray_pt2", 16, 16, false),
    ("gray_lse", 48, 32, false),
    ("gray_lse_first", 48, 32, false),
    ("rgb_pt3", 20, 16, true),
];

#[test]
fn jpegls_oracle_exact() {
    let pkts = hex_lines(include_str!("jls_cases_pkt.hex"));
    let refs = hex_lines(include_str!("jls_cases_ref.hex"));
    assert_eq!(pkts.len(), CASES.len());
    assert_eq!(refs.len(), CASES.len());

    for (i, &(name, w, h, rgb)) in CASES.iter().enumerate() {
        let want = hex_bytes(refs[i]);
        let bpp = if rgb { 3 } else { 1 };
        assert_eq!(want.len(), w as usize * h as usize * bpp, "{name}: reference size");

        let pkt = hex_bytes(pkts[i]);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEGLS);
        par.width = w;
        par.height = h;
        let mut d = JpegLsDecoder::new();
        d.open(&par).unwrap();
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();

        assert_eq!((f.width, f.height), (w, h), "{name}: dimensions");
        let got = f.plane(0);
        if got != want.as_slice() {
            let nd = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
            let first = got.iter().zip(want.iter()).position(|(a, b)| a != b);
            panic!("{name}: {nd}/{} samples differ, first at {first:?}", want.len());
        }
    }
}

#[test]
fn jpegls_rejects_truncated_and_garbage() {
    // SOI + truncated SOF55 (no components), SOI + SOS only, and arbitrary
    // bytes: all must fail cleanly instead of panicking.
    let cases: &[&[u8]] = &[
        &[],
        &[0xFF],
        &[0xFF, 0xD8],
        &[0xFF, 0xD8, 0xFF, 0xF7, 0x00, 0x04, 0x08, 0x00],
        &[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00],
        &[0xFF, 0xD8, 0xFF, 0xF7, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03,
          0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xFF, 0xD9],
        b"not a jpeg stream at all",
        &[0xFF; 64],
    ];
    for data in cases {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEGLS);
        par.width = 16;
        par.height = 16;
        let mut d = JpegLsDecoder::new();
        d.open(&par).unwrap();
        assert!(
            d.send_packet(Some(&AVPacket::new(data))).is_err(),
            "expected error for {} bytes",
            data.len()
        );
    }
}
