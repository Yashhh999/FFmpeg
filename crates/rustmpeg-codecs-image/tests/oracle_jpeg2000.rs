//! Oracle differential tests for the JPEG 2000 decoder.
//!
//! Fixtures were produced with the system FFmpeg 9.1 JPEG 2000 encoder and
//! decoded to raw pixel planes with FFmpeg's native `jpeg2000` decoder (no
//! libopenjpeg involved). Lossless (5/3, `-pred 1`) fixtures must be
//! byte-exact; 9/7 fixtures are compared with a tight tolerance and the
//! maximum absolute difference is reported.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_image::jpeg2000::Jpeg2000Decoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket};

fn decode(jp2: &[u8]) -> AVFrame {
    let mut dec = Jpeg2000Decoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000);
    dec.open(&par).expect("open");
    dec.send_packet(Some(&AVPacket::new(jp2))).expect("send");
    dec.receive_frame().expect("receive")
}

fn assert_exact(out: &[u8], reference: &[u8], what: &str) {
    assert_eq!(out.len(), reference.len(), "{what}: plane size");
    let mut mism = 0usize;
    for (i, (&a, &b)) in out.iter().zip(reference.iter()).enumerate() {
        if a != b {
            if mism < 10 {
                eprintln!("{what}: mismatch at {i}: got {a} want {b}");
            }
            mism += 1;
        }
    }
    assert_eq!(mism, 0, "{what}: {mism} mismatching bytes");
}

fn max_abs_diff(out: &[u8], reference: &[u8]) -> (u32, usize) {
    assert_eq!(out.len(), reference.len());
    let mut maxd = 0u32;
    let mut ndiff = 0usize;
    for (&a, &b) in out.iter().zip(reference.iter()) {
        let d = u32::from(a.abs_diff(b));
        if d != 0 {
            ndiff += 1;
        }
        maxd = maxd.max(d);
    }
    (maxd, ndiff)
}

fn check_lossless(jp2: &[u8], reference: &[u8], width: i32, height: i32, fmt: i32, what: &str) {
    let frame = decode(jp2);
    assert_eq!((frame.width, frame.height), (width, height), "{what}");
    assert_eq!(frame.format, fmt, "{what} pix_fmt");
    assert_exact(frame.plane(0), reference, what);
}

fn check_lossy(jp2: &[u8], reference: &[u8], width: i32, height: i32, fmt: i32, what: &str, tol: u32) {
    let frame = decode(jp2);
    assert_eq!((frame.width, frame.height), (width, height), "{what}");
    assert_eq!(frame.format, fmt, "{what} pix_fmt");
    let (maxd, ndiff) = max_abs_diff(frame.plane(0), reference);
    eprintln!("{what}: 9/7 max abs diff {maxd}, {ndiff} differing bytes");
    assert!(maxd <= tol, "{what}: 9/7 max abs diff {maxd} > {tol}");
}

#[test]
fn rgb64_lossless_exact() {
    check_lossless(
        include_bytes!("fixtures/rgb64_lossless.jp2"),
        include_bytes!("fixtures/rgb64_lossless.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 lossless",
    );
}

#[test]
fn gray64_lossless_exact() {
    check_lossless(
        include_bytes!("fixtures/gray64_lossless.jp2"),
        include_bytes!("fixtures/gray64_lossless.gray8.raw"),
        64,
        64,
        AV_PIX_FMT_GRAY8,
        "gray64 lossless",
    );
}

#[test]
fn rgb64_sop_eph_lossless_exact() {
    // SOP/EPH marker segments in the packet stream.
    check_lossless(
        include_bytes!("fixtures/rgb64_sop_eph_lossless.jp2"),
        include_bytes!("fixtures/rgb64_sop_eph_lossless.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 sop/eph lossless",
    );
}

#[test]
fn yuv420_lossless_exact() {
    let frame = decode(include_bytes!("fixtures/yuv420_lossless.jp2"));
    assert_eq!((frame.width, frame.height), (48, 32));
    assert_eq!(frame.format, AV_PIX_FMT_YUV420P);
    let mut out = Vec::new();
    for p in 0..3 {
        out.extend_from_slice(frame.plane(p));
    }
    assert_exact(
        &out,
        include_bytes!("fixtures/yuv420_lossless.yuv420p.raw"),
        "yuv420 lossless",
    );
}

#[test]
fn rgb_odd_lossless_exact() {
    // 37x23 exercises odd dimensions at every DWT level.
    check_lossless(
        include_bytes!("fixtures/rgb_odd_lossless.jp2"),
        include_bytes!("fixtures/rgb_odd_lossless.rgb24.raw"),
        37,
        23,
        AV_PIX_FMT_RGB24,
        "rgb odd lossless",
    );
}

#[test]
fn gray_odd_lossless_exact() {
    check_lossless(
        include_bytes!("fixtures/gray_odd_lossless.jp2"),
        include_bytes!("fixtures/gray_odd_lossless.gray.raw"),
        37,
        23,
        AV_PIX_FMT_GRAY8,
        "gray odd lossless",
    );
}

#[test]
fn raw_j2k_codestream_exact() {
    // Raw codestream (no JP2 container boxes).
    check_lossless(
        include_bytes!("fixtures/gray_raw_lossless.j2k"),
        include_bytes!("fixtures/gray_raw_lossless.gray8.raw"),
        48,
        32,
        AV_PIX_FMT_GRAY8,
        "raw j2k gray lossless",
    );
}

#[test]
fn rgb_tiled_lossless_exact() {
    // 64x64 image split into 4 tiles of 32x32 (multiple SOT tile-parts).
    check_lossless(
        include_bytes!("fixtures/rgb_tiled_lossless.jp2"),
        include_bytes!("fixtures/rgb_tiled_lossless.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb tiled lossless",
    );
}

#[test]
fn progression_orders_lossless_exact() {
    for (name, jp2, reference) in [
        (
            "RLCP",
            &include_bytes!("fixtures/rgb_rlcp_lossless.jp2")[..],
            &include_bytes!("fixtures/rgb_rlcp_lossless.rgb24.raw")[..],
        ),
        (
            "RPCL",
            &include_bytes!("fixtures/rgb_rpcl_lossless.jp2")[..],
            &include_bytes!("fixtures/rgb_rpcl_lossless.rgb24.raw")[..],
        ),
        (
            "PCRL",
            &include_bytes!("fixtures/rgb_pcrl_lossless.jp2")[..],
            &include_bytes!("fixtures/rgb_pcrl_lossless.rgb24.raw")[..],
        ),
        (
            "CPRL",
            &include_bytes!("fixtures/rgb_cprl_lossless.jp2")[..],
            &include_bytes!("fixtures/rgb_cprl_lossless.rgb24.raw")[..],
        ),
    ] {
        check_lossless(jp2, reference, 64, 64, AV_PIX_FMT_RGB24, name);
    }
}

#[test]
fn rgb64_lossy_97_tolerance() {
    check_lossy(
        include_bytes!("fixtures/rgb64_lossy.jp2"),
        include_bytes!("fixtures/rgb64_lossy.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 lossy 9/7",
        2,
    );
}

#[test]
fn mct_rct_lossless_exact() {
    // COD mct flag patched to 1 on a lossless RGB codestream: exercises the
    // reversible colour transform (RCT) inverse.
    check_lossless(
        include_bytes!("fixtures/rgb64_mct53.jp2"),
        include_bytes!("fixtures/rgb64_mct53.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 mct rct",
    );
}

#[test]
fn mct_ict_lossy_tolerance() {
    // COD mct flag patched to 1 on a 9/7 RGB codestream: exercises the
    // irreversible colour transform (ICT) inverse.
    check_lossy(
        include_bytes!("fixtures/rgb64_mct97.jp2"),
        include_bytes!("fixtures/rgb64_mct97.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 mct ict",
        2,
    );
}

#[test]
fn int97_lossy_tolerance() {
    // COD transform byte patched to FF_DWT97_INT (the internal value FFmpeg
    // uses for -bitexact): exercises the integer 9/7 inverse DWT path.
    check_lossy(
        include_bytes!("fixtures/rgb64_int97.jp2"),
        include_bytes!("fixtures/rgb64_int97.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 9/7 int",
        2,
    );
}

#[test]
fn int97_mct_lossy_tolerance() {
    // transform = FF_DWT97_INT and mct = 1: exercises ict_int.
    check_lossy(
        include_bytes!("fixtures/rgb64_int97_mct.jp2"),
        include_bytes!("fixtures/rgb64_int97_mct.rgb24.raw"),
        64,
        64,
        AV_PIX_FMT_RGB24,
        "rgb64 9/7 int mct",
        2,
    );
}

#[test]
fn unsupported_16bit_rejected() {
    let jp2 = include_bytes!("fixtures/gray16_lossless.jp2");
    let mut dec = Jpeg2000Decoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000);
    dec.open(&par).expect("open");
    let err = dec
        .send_packet(Some(&AVPacket::new(jp2)))
        .expect_err("16-bit output is unsupported");
    assert_eq!(err, rustmpeg_util::AVERROR_PATCHWELCOME);
}

#[test]
fn truncated_input_does_not_panic() {
    let jp2 = include_bytes!("fixtures/rgb64_lossless.jp2");
    for len in [
        0usize,
        1,
        2,
        4,
        8,
        12,
        20,
        40,
        60,
        80,
        100,
        200,
        500,
        1000,
        2000,
        4000,
        jp2.len() - 1,
    ] {
        let mut dec = Jpeg2000Decoder::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000);
        dec.open(&par).expect("open");
        let _ = dec.send_packet(Some(&AVPacket::new(&jp2[..len])));
    }
}

#[test]
fn garbage_input_does_not_panic() {
    let mut state = 0x1234_5678u32;
    for _ in 0..64 {
        let mut data = vec![0u8; 128];
        for b in &mut data {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (state >> 16) as u8;
        }
        let mut dec = Jpeg2000Decoder::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000);
        dec.open(&par).expect("open");
        let _ = dec.send_packet(Some(&AVPacket::new(&data)));
    }
}
