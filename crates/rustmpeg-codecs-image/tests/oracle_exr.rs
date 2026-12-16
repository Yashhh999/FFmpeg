//! Oracle differential tests for the OpenEXR decoder.
//!
//! Fixtures were produced by the system FFmpeg 9.1 `exr` encoder from a
//! `testsrc` frame (`-pix_fmt gbrpf32le|gbrapf32le|grayf32le`, optional
//! `-format half`, `-compression none|rle|zip1|zip16`) and decoded with the
//! same FFmpeg to `rawvideo` of the pixel format the decoder reports. The
//! decode is lossless, so the comparison is byte-exact for every plane.
//!
//! `synthetic_fixtures` covers what the FFmpeg encoder cannot emit (UINT
//! pixel data, packed luma+alpha, data-window offsets, a zeroed offset
//! table) with tiny hand-built files, and one real PIZ image from the
//! OpenEXR images repository is included because FFmpeg has no PIZ encoder.

use rustmpeg_codecs_image::exr::decode_exr;
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_RGB48LE};

// Pixel formats used by the fixtures (upstream AVPixelFormat values; the
// native-endian aliases resolve to the LE values on this target).
const AV_PIX_FMT_GBRPF32LE: i32 = 175;
const AV_PIX_FMT_GBRAPF32LE: i32 = 177;
const AV_PIX_FMT_GRAYF32LE: i32 = 183;
const AV_PIX_FMT_GBRPF16LE: i32 = 244;
const AV_PIX_FMT_GBRAPF16LE: i32 = 246;
const AV_PIX_FMT_YAF16LE: i32 = 255;
const AV_PIX_FMT_YAF32LE: i32 = 253;
const AV_PIX_FMT_RGBA64LE: i32 = 105;

fn check(exr: &[u8], reference: &[u8], fmt: i32, width: i32, height: i32, what: &str) {
    let frame = decode_exr(exr).unwrap_or_else(|e| panic!("{what}: decode error {e}"));
    assert_eq!(
        (frame.width, frame.height),
        (width, height),
        "{what}: dimensions"
    );
    assert_eq!(frame.format, fmt, "{what}: pix_fmt {}", frame.format);

    let linesizes = av_image_fill_linesizes(fmt, width).expect("linesizes");
    let sizes = av_image_fill_plane_sizes(fmt, height, &linesizes).expect("plane sizes");

    let mut pos = 0usize;
    for p in 0..4 {
        let n = sizes[p] as usize;
        if n == 0 {
            continue;
        }
        let plane = frame.plane(p);
        assert!(
            plane.len() >= n,
            "{what}: plane {p} too short ({} < {n})",
            plane.len()
        );
        let mism = plane[..n]
            .iter()
            .zip(&reference[pos..pos + n])
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(mism, 0, "{what}: plane {p} has {mism} mismatching bytes");
        pos += n;
    }
    assert_eq!(pos, reference.len(), "{what}: reference size");
}

#[test]
fn float_rgb_rgba_gray_all_compressions() {
    let cases: &[(&str, &[u8], &[u8], i32, i32, i32)] = &[
        (
            "rgb f32 none",
            include_bytes!("fixtures/exr/rgb_f32_none.exr"),
            include_bytes!("fixtures/exr/rgb_f32_none.raw"),
            AV_PIX_FMT_GBRPF32LE,
            48,
            32,
        ),
        (
            "rgb f32 rle",
            include_bytes!("fixtures/exr/rgb_f32_rle.exr"),
            include_bytes!("fixtures/exr/rgb_f32_rle.raw"),
            AV_PIX_FMT_GBRPF32LE,
            48,
            32,
        ),
        (
            "rgb f32 zip1",
            include_bytes!("fixtures/exr/rgb_f32_zip1.exr"),
            include_bytes!("fixtures/exr/rgb_f32_zip1.raw"),
            AV_PIX_FMT_GBRPF32LE,
            48,
            32,
        ),
        (
            "rgb f32 zip16",
            include_bytes!("fixtures/exr/rgb_f32_zip16.exr"),
            include_bytes!("fixtures/exr/rgb_f32_zip16.raw"),
            AV_PIX_FMT_GBRPF32LE,
            48,
            32,
        ),
        (
            "rgb f32 zip16 odd",
            include_bytes!("fixtures/exr/rgb_f32_zip16_odd.exr"),
            include_bytes!("fixtures/exr/rgb_f32_zip16_odd.raw"),
            AV_PIX_FMT_GBRPF32LE,
            45,
            31,
        ),
        (
            "rgba f32 none",
            include_bytes!("fixtures/exr/rgba_f32_none.exr"),
            include_bytes!("fixtures/exr/rgba_f32_none.raw"),
            AV_PIX_FMT_GBRAPF32LE,
            48,
            32,
        ),
        (
            "rgba f32 zip1",
            include_bytes!("fixtures/exr/rgba_f32_zip1.exr"),
            include_bytes!("fixtures/exr/rgba_f32_zip1.raw"),
            AV_PIX_FMT_GBRAPF32LE,
            48,
            32,
        ),
        (
            "gray f32 none",
            include_bytes!("fixtures/exr/gray_f32_none.exr"),
            include_bytes!("fixtures/exr/gray_f32_none.raw"),
            AV_PIX_FMT_GRAYF32LE,
            48,
            32,
        ),
        (
            "gray f32 zip1",
            include_bytes!("fixtures/exr/gray_f32_zip1.exr"),
            include_bytes!("fixtures/exr/gray_f32_zip1.raw"),
            AV_PIX_FMT_GRAYF32LE,
            48,
            32,
        ),
    ];
    for (what, exr, raw, fmt, w, h) in cases {
        check(exr, raw, *fmt, *w, *h, what);
    }
}

#[test]
fn half_rgb_rgba_all_compressions() {
    let cases: &[(&str, &[u8], &[u8], i32, i32, i32)] = &[
        (
            "rgb half none",
            include_bytes!("fixtures/exr/rgb_half_none.exr"),
            include_bytes!("fixtures/exr/rgb_half_none.raw"),
            AV_PIX_FMT_GBRPF16LE,
            48,
            32,
        ),
        (
            "rgb half rle",
            include_bytes!("fixtures/exr/rgb_half_rle.exr"),
            include_bytes!("fixtures/exr/rgb_half_rle.raw"),
            AV_PIX_FMT_GBRPF16LE,
            48,
            32,
        ),
        (
            "rgb half zip1",
            include_bytes!("fixtures/exr/rgb_half_zip1.exr"),
            include_bytes!("fixtures/exr/rgb_half_zip1.raw"),
            AV_PIX_FMT_GBRPF16LE,
            48,
            32,
        ),
        (
            "rgb half zip16",
            include_bytes!("fixtures/exr/rgb_half_zip16.exr"),
            include_bytes!("fixtures/exr/rgb_half_zip16.raw"),
            AV_PIX_FMT_GBRPF16LE,
            48,
            32,
        ),
        (
            "rgb half zip16 odd",
            include_bytes!("fixtures/exr/rgb_half_zip16_odd.exr"),
            include_bytes!("fixtures/exr/rgb_half_zip16_odd.raw"),
            AV_PIX_FMT_GBRPF16LE,
            45,
            31,
        ),
        (
            "rgba half zip16",
            include_bytes!("fixtures/exr/rgba_half_zip16.exr"),
            include_bytes!("fixtures/exr/rgba_half_zip16.raw"),
            AV_PIX_FMT_GBRAPF16LE,
            48,
            32,
        ),
        // PIZ cannot be produced by the FFmpeg EXR encoder; this fixture is
        // TestImages/stripes.exr from the OpenEXR images repository
        // (BSD-3-Clause, (c) Industrial Light & Magic), decoded by FFmpeg 9.1.
        (
            "piz rgba half",
            include_bytes!("fixtures/exr/piz_rgba_half.exr"),
            include_bytes!("fixtures/exr/piz_rgba_half.raw"),
            AV_PIX_FMT_GBRAPF16LE,
            100,
            50,
        ),
    ];
    for (what, exr, raw, fmt, w, h) in cases {
        check(exr, raw, *fmt, *w, *h, what);
    }
}

#[test]
fn synthetic_fixtures() {
    let cases: &[(&str, &[u8], &[u8], i32, i32, i32)] = &[
        (
            "ya half",
            include_bytes!("fixtures/exr/hand_ya_half.exr"),
            include_bytes!("fixtures/exr/hand_ya_half.raw"),
            AV_PIX_FMT_YAF16LE,
            8,
            4,
        ),
        (
            "ya half offset window",
            include_bytes!("fixtures/exr/hand_ya_offset.exr"),
            include_bytes!("fixtures/exr/hand_ya_offset.raw"),
            AV_PIX_FMT_YAF16LE,
            12,
            6,
        ),
        (
            "ya float",
            include_bytes!("fixtures/exr/hand_ya_float.exr"),
            include_bytes!("fixtures/exr/hand_ya_float.raw"),
            AV_PIX_FMT_YAF32LE,
            8,
            4,
        ),
        (
            "rgb uint",
            include_bytes!("fixtures/exr/hand_rgb_uint.exr"),
            include_bytes!("fixtures/exr/hand_rgb_uint.raw"),
            AV_PIX_FMT_RGB48LE,
            8,
            4,
        ),
        (
            "y uint",
            include_bytes!("fixtures/exr/hand_y_uint.exr"),
            include_bytes!("fixtures/exr/hand_y_uint.raw"),
            AV_PIX_FMT_GRAY16LE,
            8,
            4,
        ),
        (
            "rgba uint",
            include_bytes!("fixtures/exr/hand_rgba_uint.exr"),
            include_bytes!("fixtures/exr/hand_rgba_uint.raw"),
            AV_PIX_FMT_RGBA64LE,
            8,
            4,
        ),
        (
            "offset window",
            include_bytes!("fixtures/exr/hand_rgb_offset.exr"),
            include_bytes!("fixtures/exr/hand_rgb_offset.raw"),
            AV_PIX_FMT_GBRPF16LE,
            12,
            10,
        ),
        (
            "negative window",
            include_bytes!("fixtures/exr/hand_rgb_neg.exr"),
            include_bytes!("fixtures/exr/hand_rgb_neg.raw"),
            AV_PIX_FMT_GBRPF16LE,
            6,
            5,
        ),
        (
            "zero offset table",
            include_bytes!("fixtures/exr/zero_offset.exr"),
            include_bytes!("fixtures/exr/zero_offset.raw"),
            AV_PIX_FMT_GBRPF32LE,
            48,
            32,
        ),
    ];
    for (what, exr, raw, fmt, w, h) in cases {
        check(exr, raw, *fmt, *w, *h, what);
    }
}

#[test]
fn decoder_trait_send_receive() {
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
    use rustmpeg_codecs_image::exr::ExrDecoder;
    use rustmpeg_util::AVPacket;

    let data: &[u8] = include_bytes!("fixtures/exr/rgb_f32_zip1.exr");
    let mut dec = ExrDecoder::new();
    let par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_EXR,
    );
    dec.open(&par).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    let pkt = AVPacket::new(data);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!((frame.width, frame.height, frame.format), (48, 32, AV_PIX_FMT_GBRPF32LE));
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

#[test]
fn malformed_input_never_panics() {
    let valid: &[u8] = include_bytes!("fixtures/exr/rgb_f32_zip16.exr");
    // every truncation returns an error (or a short frame) without panicking
    for n in 0..valid.len() {
        let _ = decode_exr(&valid[..n]);
    }
    // bit flips all over the packet must not panic
    for i in (0..valid.len()).step_by(97) {
        let mut corrupt = valid.to_vec();
        corrupt[i] ^= 0xA5;
        let _ = decode_exr(&corrupt);
    }

    // Same for the PIZ and UINT paths (sampled to keep the test fast).
    for fixture in [
        &include_bytes!("fixtures/exr/piz_rgba_half.exr")[..],
        &include_bytes!("fixtures/exr/hand_rgba_uint.exr")[..],
        &include_bytes!("fixtures/exr/hand_rgb_neg.exr")[..],
    ] {
        for n in (0..fixture.len()).step_by(7) {
            let _ = decode_exr(&fixture[..n]);
        }
        for i in (0..fixture.len()).step_by(53) {
            let mut corrupt = fixture.to_vec();
            corrupt[i] ^= 0x5A;
            let _ = decode_exr(&corrupt);
        }
    }

    // garbage
    let garbage: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    assert!(decode_exr(&garbage).is_err());
    assert!(decode_exr(&[]).is_err());
    assert!(decode_exr(b"not an exr file").is_err());
}

#[test]
fn unsupported_features_are_rejected() {
    let valid: &[u8] = include_bytes!("fixtures/exr/rgb_f32_zip16.exr");

    // deep-data flag (version flags bit 3 => 0x08 in the 24-bit flags)
    let mut deep = valid.to_vec();
    deep[5] |= 0x08;
    assert_eq!(decode_exr(&deep).unwrap_err(), rustmpeg_util::AVERROR_PATCHWELCOME);

    // unknown compression: find the "compression\0compression\0" attribute
    let pat = b"compression\0compression\0";
    let pos = valid.windows(pat.len()).position(|w| w == pat).unwrap() + pat.len() + 4;
    let mut bad_comp = valid.to_vec();
    bad_comp[pos] = 42;
    assert_eq!(
        decode_exr(&bad_comp).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );

    // wrong magic
    let mut bad_magic = valid.to_vec();
    bad_magic[0] = 0;
    assert_eq!(
        decode_exr(&bad_magic).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // unsupported version
    let mut bad_version = valid.to_vec();
    bad_version[4] = 3;
    assert_eq!(
        decode_exr(&bad_version).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
}
