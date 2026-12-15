//! Oracle differential tests for the TIFF decoder.
//!
//! Fixtures were produced by the system FFmpeg 9.1 `tiff` encoder (lossless)
//! from a `testsrc` 48x32 frame and decoded with FFmpeg's native `tiff`
//! decoder to `rawvideo` (tightly packed planes; the rawvideo muxer writes
//! the 256-entry palette before the index plane for `pal8`). The decode is
//! lossless for every supported format, so the comparison is byte-exact -
//! any mismatch is a decoder bug, not a tolerance question.

use rustmpeg_codecs_image::tiff::decode_tiff;
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::pixfmt::*;

/// `AV_PIX_FMT_RGBA64LE` (105) - not declared by `rustmpeg-util`.
const AV_PIX_FMT_RGBA64LE: i32 = 105;
/// Further upstream pixel formats not declared by `rustmpeg-util`.
const AV_PIX_FMT_GRAY12LE: i32 = 166;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_RGB0: i32 = 119;
const AV_PIX_FMT_RGBF32LE: i32 = 218;

fn check(tif: &[u8], reference: &[u8], width: i32, height: i32, fmt: i32, what: &str) {
    let frame = decode_tiff(tif).unwrap_or_else(|e| panic!("{what}: decode error {e}"));
    assert_eq!(
        (frame.width, frame.height),
        (width, height),
        "{what}: dimensions"
    );
    assert_eq!(
        frame.format, fmt,
        "{what}: pix_fmt {} (expected {})",
        frame.format, fmt
    );

    let linesizes = av_image_fill_linesizes(fmt, width).expect("linesizes");
    let sizes = av_image_fill_plane_sizes(fmt, height, &linesizes).expect("plane sizes");

    if fmt == AV_PIX_FMT_PAL8 {
        // rawvideo writes the index plane first, then the 256-entry palette.
        let n = sizes[0] as usize;
        assert_eq!(frame.plane(0), &reference[..n], "{what}: indices");
        assert_eq!(
            &reference[n..n + 1024],
            &frame.plane(1)[..1024],
            "{what}: palette"
        );
        assert_eq!(n + 1024, reference.len(), "{what}: reference size");
        return;
    }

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
fn rgb_and_gray_compressions() {
    let cases: [(&str, &[u8], &[u8], i32); 8] = [
        (
            "rgb24 packbits",
            include_bytes!("fixtures/tiff/rgb24_packbits.tif"),
            include_bytes!("fixtures/tiff/rgb24_packbits.raw"),
            AV_PIX_FMT_RGB24,
        ),
        (
            "rgb24 raw",
            include_bytes!("fixtures/tiff/rgb24_raw.tif"),
            include_bytes!("fixtures/tiff/rgb24_raw.raw"),
            AV_PIX_FMT_RGB24,
        ),
        (
            "rgb24 lzw",
            include_bytes!("fixtures/tiff/rgb24_lzw.tif"),
            include_bytes!("fixtures/tiff/rgb24_lzw.raw"),
            AV_PIX_FMT_RGB24,
        ),
        (
            "rgb24 deflate",
            include_bytes!("fixtures/tiff/rgb24_deflate.tif"),
            include_bytes!("fixtures/tiff/rgb24_deflate.raw"),
            AV_PIX_FMT_RGB24,
        ),
        (
            "gray packbits",
            include_bytes!("fixtures/tiff/gray_packbits.tif"),
            include_bytes!("fixtures/tiff/gray_packbits.raw"),
            AV_PIX_FMT_GRAY8,
        ),
        (
            "gray raw",
            include_bytes!("fixtures/tiff/gray_raw.tif"),
            include_bytes!("fixtures/tiff/gray_raw.raw"),
            AV_PIX_FMT_GRAY8,
        ),
        (
            "gray lzw",
            include_bytes!("fixtures/tiff/gray_lzw.tif"),
            include_bytes!("fixtures/tiff/gray_lzw.raw"),
            AV_PIX_FMT_GRAY8,
        ),
        (
            "gray deflate",
            include_bytes!("fixtures/tiff/gray_deflate.tif"),
            include_bytes!("fixtures/tiff/gray_deflate.raw"),
            AV_PIX_FMT_GRAY8,
        ),
    ];
    for (what, tif, raw, fmt) in cases {
        check(tif, raw, 48, 32, fmt, what);
    }
}

#[test]
fn palette_and_mono() {
    check(
        include_bytes!("fixtures/tiff/pal8_packbits.tif"),
        include_bytes!("fixtures/tiff/pal8_packbits.raw"),
        48,
        32,
        AV_PIX_FMT_PAL8,
        "pal8 packbits",
    );
    check(
        include_bytes!("fixtures/tiff/monob_packbits.tif"),
        include_bytes!("fixtures/tiff/monob_packbits.raw"),
        48,
        32,
        AV_PIX_FMT_MONOBLACK,
        "monob packbits",
    );
    // WhiteIsZero is inverted by the decoder, so the output is monob too.
    check(
        include_bytes!("fixtures/tiff/monow_packbits.tif"),
        include_bytes!("fixtures/tiff/monow_packbits.raw"),
        48,
        32,
        AV_PIX_FMT_MONOBLACK,
        "monow packbits",
    );
}

#[test]
fn high_bit_depth_and_alpha() {
    let cases: [(&str, &[u8], &[u8], i32); 5] = [
        (
            "rgba packbits",
            include_bytes!("fixtures/tiff/rgba_packbits.tif"),
            include_bytes!("fixtures/tiff/rgba_packbits.raw"),
            AV_PIX_FMT_RGBA,
        ),
        (
            "gray16 packbits",
            include_bytes!("fixtures/tiff/gray16_packbits.tif"),
            include_bytes!("fixtures/tiff/gray16_packbits.raw"),
            AV_PIX_FMT_GRAY16LE,
        ),
        (
            "ya8 packbits",
            include_bytes!("fixtures/tiff/ya8_packbits.tif"),
            include_bytes!("fixtures/tiff/ya8_packbits.raw"),
            AV_PIX_FMT_YA8,
        ),
        (
            "ya16 packbits",
            include_bytes!("fixtures/tiff/ya16_packbits.tif"),
            include_bytes!("fixtures/tiff/ya16_packbits.raw"),
            AV_PIX_FMT_YA16LE,
        ),
        (
            "rgba64 packbits",
            include_bytes!("fixtures/tiff/rgba64_packbits.tif"),
            include_bytes!("fixtures/tiff/rgba64_packbits.raw"),
            AV_PIX_FMT_RGBA64LE,
        ),
    ];
    for (what, tif, raw, fmt) in cases {
        check(tif, raw, 48, 32, fmt, what);
    }
    // rgb48le is declared in rustmpeg-util under its own name.
    check(
        include_bytes!("fixtures/tiff/rgb48_packbits.tif"),
        include_bytes!("fixtures/tiff/rgb48_packbits.raw"),
        48,
        32,
        AV_PIX_FMT_RGB48LE,
        "rgb48 packbits",
    );
}

#[test]
fn ycbcr_subsampling() {
    let cases: [(&str, &[u8], &[u8], i32); 6] = [
        (
            "yuv420p",
            include_bytes!("fixtures/tiff/yuv420p_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv420p_packbits.raw"),
            AV_PIX_FMT_YUV420P,
        ),
        (
            "yuv422p",
            include_bytes!("fixtures/tiff/yuv422p_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv422p_packbits.raw"),
            AV_PIX_FMT_YUV422P,
        ),
        (
            "yuv444p",
            include_bytes!("fixtures/tiff/yuv444p_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv444p_packbits.raw"),
            AV_PIX_FMT_YUV444P,
        ),
        (
            "yuv410p",
            include_bytes!("fixtures/tiff/yuv410p_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv410p_packbits.raw"),
            AV_PIX_FMT_YUV410P,
        ),
        (
            "yuv411p",
            include_bytes!("fixtures/tiff/yuv411p_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv411p_packbits.raw"),
            AV_PIX_FMT_YUV411P,
        ),
        (
            "yuv440p",
            include_bytes!("fixtures/tiff/yuv440p_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv440p_packbits.raw"),
            AV_PIX_FMT_YUV440P,
        ),
    ];
    for (what, tif, raw, fmt) in cases {
        check(tif, raw, 48, 32, fmt, what);
    }
}

#[test]
fn handcrafted_paths() {
    // Not producible with the FFmpeg tiff encoder: hand-built files, decoded
    // by the native FFmpeg decoder as reference.
    let cases: [(&str, &[u8], &[u8], i32, i32, i32); 8] = [
        (
            "predictor gray8",
            include_bytes!("fixtures/tiff/predictor_gray8.tif"),
            include_bytes!("fixtures/tiff/predictor_gray8.raw"),
            16,
            8,
            AV_PIX_FMT_GRAY8,
        ),
        (
            "predictor gray16be",
            include_bytes!("fixtures/tiff/predictor_gray16be.tif"),
            include_bytes!("fixtures/tiff/predictor_gray16be.raw"),
            16,
            8,
            AV_PIX_FMT_GRAY16BE,
        ),
        (
            "planar rgb",
            include_bytes!("fixtures/tiff/planar_rgb.tif"),
            include_bytes!("fixtures/tiff/planar_rgb.raw"),
            8,
            6,
            AV_PIX_FMT_GBRP,
        ),
        (
            "fill order 2",
            include_bytes!("fixtures/tiff/fillorder2_gray8.tif"),
            include_bytes!("fixtures/tiff/fillorder2_gray8.raw"),
            16,
            8,
            AV_PIX_FMT_GRAY8,
        ),
        (
            "4-bit gray palette",
            include_bytes!("fixtures/tiff/gray4_no_palette.tif"),
            include_bytes!("fixtures/tiff/gray4_no_palette.raw"),
            10,
            3,
            AV_PIX_FMT_PAL8,
        ),
        (
            "2-bit palette",
            include_bytes!("fixtures/tiff/pal2.tif"),
            include_bytes!("fixtures/tiff/pal2.raw"),
            12,
            4,
            AV_PIX_FMT_PAL8,
        ),
        (
            "multi strip rgb24",
            include_bytes!("fixtures/tiff/multistrip_rgb24.tif"),
            include_bytes!("fixtures/tiff/multistrip_rgb24.raw"),
            10,
            9,
            AV_PIX_FMT_RGB24,
        ),
        (
            "white is zero",
            include_bytes!("fixtures/tiff/whiteiszero_gray8.tif"),
            include_bytes!("fixtures/tiff/whiteiszero_gray8.raw"),
            16,
            8,
            AV_PIX_FMT_GRAY8,
        ),
    ];
    for (what, tif, raw, w, h, fmt) in cases {
        check(tif, raw, w, h, fmt, what);
    }
}

#[test]
fn odd_dimensions() {
    let cases: [(&str, &[u8], &[u8], i32, i32, i32); 6] = [
        (
            "rgb odd packbits",
            include_bytes!("fixtures/tiff/rgb_odd_packbits.tif"),
            include_bytes!("fixtures/tiff/rgb_odd_packbits.raw"),
            37,
            23,
            AV_PIX_FMT_RGB24,
        ),
        (
            "rgb odd lzw",
            include_bytes!("fixtures/tiff/rgb_odd_lzw.tif"),
            include_bytes!("fixtures/tiff/rgb_odd_lzw.raw"),
            37,
            23,
            AV_PIX_FMT_RGB24,
        ),
        (
            "gray odd packbits",
            include_bytes!("fixtures/tiff/gray_odd_packbits.tif"),
            include_bytes!("fixtures/tiff/gray_odd_packbits.raw"),
            33,
            19,
            AV_PIX_FMT_GRAY8,
        ),
        (
            "rgb 1x1",
            include_bytes!("fixtures/tiff/rgb_tiny.tif"),
            include_bytes!("fixtures/tiff/rgb_tiny.raw"),
            1,
            1,
            AV_PIX_FMT_RGB24,
        ),
        (
            "pal8 odd packbits",
            include_bytes!("fixtures/tiff/pal8_odd_packbits.tif"),
            include_bytes!("fixtures/tiff/pal8_odd_packbits.raw"),
            35,
            21,
            AV_PIX_FMT_PAL8,
        ),
        (
            "yuv422p odd",
            include_bytes!("fixtures/tiff/yuv422p_odd_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv422p_odd_packbits.raw"),
            39,
            27,
            AV_PIX_FMT_YUV422P,
        ),
    ];
    for (what, tif, raw, w, h, fmt) in cases {
        check(tif, raw, w, h, fmt, what);
    }
}

#[test]
fn odd_dimensions_subsampled() {
    // Odd widths exercise the clamp branches in unpack_yuv; the FFmpeg
    // encoder rejects odd heights for subsampled YCbCr (rps % sub_v), so
    // only widths are odd here.
    let cases: [(&str, &[u8], &[u8], i32, i32, i32); 4] = [
        (
            "yuv411p odd",
            include_bytes!("fixtures/tiff/yuv411p_odd_packbits.tif"),
            include_bytes!("fixtures/tiff/yuv411p_odd_packbits.raw"),
            39,
            27,
            AV_PIX_FMT_YUV411P,
        ),
        (
            "yuv420p odd width",
            include_bytes!("fixtures/tiff/yuv420p_oddw.tif"),
            include_bytes!("fixtures/tiff/yuv420p_oddw.raw"),
            39,
            26,
            AV_PIX_FMT_YUV420P,
        ),
        (
            "yuv440p odd width",
            include_bytes!("fixtures/tiff/yuv440p_oddw.tif"),
            include_bytes!("fixtures/tiff/yuv440p_oddw.raw"),
            39,
            26,
            AV_PIX_FMT_YUV440P,
        ),
        (
            "yuv410p odd width",
            include_bytes!("fixtures/tiff/yuv410p_oddw.tif"),
            include_bytes!("fixtures/tiff/yuv410p_oddw.raw"),
            39,
            28,
            AV_PIX_FMT_YUV410P,
        ),
    ];
    for (what, tif, raw, w, h, fmt) in cases {
        check(tif, raw, w, h, fmt, what);
    }
}

#[test]
fn handcrafted_paths_extra() {
    // GRAY12, 10-bit Bayer, CMYK -> RGB0 and the floating-point predictor.
    let cases: [(&str, &[u8], &[u8], i32, i32, i32); 4] = [
        (
            "gray12",
            include_bytes!("fixtures/tiff/gray12.tif"),
            include_bytes!("fixtures/tiff/gray12.raw"),
            8,
            2,
            AV_PIX_FMT_GRAY12LE,
        ),
        (
            "bayer10",
            include_bytes!("fixtures/tiff/bayer10.tif"),
            include_bytes!("fixtures/tiff/bayer10.raw"),
            8,
            2,
            AV_PIX_FMT_BAYER_RGGB16LE,
        ),
        (
            "cmyk32 -> rgb0",
            include_bytes!("fixtures/tiff/cmyk32.tif"),
            include_bytes!("fixtures/tiff/cmyk32.raw"),
            4,
            2,
            AV_PIX_FMT_RGB0,
        ),
        (
            "rgbf32 predictor 3",
            include_bytes!("fixtures/tiff/rgbf32_predictor3.tif"),
            include_bytes!("fixtures/tiff/rgbf32_predictor3.raw"),
            4,
            2,
            AV_PIX_FMT_RGBF32LE,
        ),
    ];
    for (what, tif, raw, w, h, fmt) in cases {
        check(tif, raw, w, h, fmt, what);
    }
}

#[test]
fn malformed_inputs_never_panic() {
    // Truncations and byte flips of a valid file must error, not panic.
    let tif = include_bytes!("fixtures/tiff/rgb24_lzw.tif");
    for cut in [0usize, 7, 8, 15, 100, tif.len() - 1] {
        let _ = decode_tiff(&tif[..cut.min(tif.len())]);
    }
    let mut flipped = tif.to_vec();
    flipped[4] ^= 0xFF; // IFD offset high byte
    let _ = decode_tiff(&flipped);
    let mut flipped = tif.to_vec();
    flipped[tif.len() - 1] ^= 0x5A;
    let _ = decode_tiff(&flipped);
}
