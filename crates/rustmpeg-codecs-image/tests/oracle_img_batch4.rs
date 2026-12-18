//! Oracle differential tests for the wave-80 image batch:
//! PSD, QuickDraw (qdraw), TXD and VQC decoders.
//!
//! Samples come from the FATE suite (`fate-suite.ffmpeg.org`) and the
//! reference outputs were produced with system FFmpeg 9.1 (`-cpuflags 0`)
//! by decoding each sample to its native pixel format and writing rawvideo:
//! * `tests/psd/*.psd` + `*.raw`
//! * `tests/qdraw/*.pct` + `*.raw`
//! * `tests/txd/*.pkt` + `*.raw` (texture packets from the TXD demuxer)
//! * `tests/vqc/*.pkt` + `*.raw` (packets extracted from the FATE AVI)
//!
//! Every codec additionally gets never-panic tests on truncated packets and
//! on random junk.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_image::PsdDecoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket};

fn read_fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn first_diff(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: size got={} want={}",
        got.len(),
        want.len()
    );
    if got != want {
        let fd = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!(
            "{what}: first mismatch at {fd}: got {:02x?} want {:02x?}",
            &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
            &want[fd.saturating_sub(4)..(fd + 8).min(want.len())]
        );
    }
}

/// Concatenate planes `0..n` (each `linesize * height` bytes, clamped to the
/// plane buffer) the way `ffmpeg -f rawvideo` writes them.
fn frame_planes(f: &AVFrame, n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..n {
        let p = f.plane(i);
        let need = (f.linesize[i].max(0) as usize)
            .saturating_mul(f.height.max(0) as usize)
            .min(p.len());
        out.extend_from_slice(&p[..need]);
    }
    out
}

fn decode_one<D: rustmpeg_codec_core::traits::Decoder>(
    dec: &mut D,
    id: i32,
    data: &[u8],
) -> AVFrame {
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, id))
        .unwrap();
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    dec.receive_frame().unwrap()
}

// -------------------------------------------------------------------- qdraw

fn check_qdraw(name: &str, raw_suffix: &str, fmt: i32, nplanes: usize) {
    let data = read_fixture("qdraw", name);
    let raw = read_fixture("qdraw", &format!("{name}.{raw_suffix}.raw"));
    let f = decode_one(
        &mut rustmpeg_codecs_image::QdrwDecoder::new(),
        AV_CODEC_ID_QDRAW,
        &data,
    );
    assert_eq!(f.format, fmt, "{name}: pix fmt");
    first_diff(&format!("qdraw {name}"), &frame_planes(&f, nplanes), &raw);
}

#[test]
fn qdraw_decoder_pixel_exact() {
    check_qdraw("TRU256.pct", "rgb24", AV_PIX_FMT_RGB24, 1);
    check_qdraw("tess19.pct", "pal8", AV_PIX_FMT_PAL8, 2);
    // Crafted files covering the other PackBits / DirectBits flavours.
    check_qdraw("packbits8.pct", "pal8", AV_PIX_FMT_PAL8, 2);
    check_qdraw("packbits4.pct", "pal8", AV_PIX_FMT_PAL8, 2);
    check_qdraw("packbits2.pct", "pal8", AV_PIX_FMT_PAL8, 2);
    check_qdraw("direct555.pct", "rgb555le", AV_PIX_FMT_RGB555, 1);
    check_qdraw("directargb.pct", "argb", AV_PIX_FMT_ARGB, 1);
}

#[test]
fn qdraw_decoder_truncated_never_panics() {
    for name in ["TRU256.pct", "tess19.pct"] {
        let data = read_fixture("qdraw", name);
        for cut in [
            0usize,
            1,
            4,
            40,
            512,
            530,
            600,
            data.len() / 2,
            data.len() - 1,
        ] {
            let cut = cut.min(data.len());
            let mut dec = rustmpeg_codecs_image::QdrwDecoder::new();
            dec.open(&AVCodecParameters::new(
                AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_QDRAW,
            ))
            .unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
            let _ = dec.receive_frame();
        }
    }
}

// ---------------------------------------------------------------------- txd

fn check_txd(base: &str, nframes: usize, fmt: i32, nplanes: usize) {
    for i in 0..nframes {
        let data = read_fixture("txd", &format!("{base}_{i}.pkt"));
        let raw = read_fixture("txd", &format!("{base}_{i}.raw"));
        let f = decode_one(
            &mut rustmpeg_codecs_image::TxdDecoder::new(),
            AV_CODEC_ID_TXD,
            &data,
        );
        assert_eq!(f.format, fmt, "{base}_{i}: pix fmt");
        first_diff(&format!("txd {base}_{i}"), &frame_planes(&f, nplanes), &raw);
    }
}

#[test]
fn txd_decoder_pixel_exact() {
    // Packets come from the TXD dictionary demuxer; one frame per packet.
    check_txd("misc", 11, AV_PIX_FMT_RGBA, 1);
    check_txd("odd", 1, AV_PIX_FMT_RGBA, 1);
    check_txd("outro", 1, AV_PIX_FMT_PAL8, 2);
    // Crafted depth-32 (raw RGBA) packet.
    check_txd("crafted32", 1, AV_PIX_FMT_RGBA, 1);
}

#[test]
fn txd_decoder_truncated_never_panics() {
    for name in ["misc_0.pkt", "odd_0.pkt", "outro_0.pkt"] {
        let data = read_fixture("txd", name);
        for cut in [
            0usize,
            1,
            87,
            88,
            92,
            100,
            1000,
            data.len() / 2,
            data.len() - 1,
        ] {
            let cut = cut.min(data.len());
            let mut dec = rustmpeg_codecs_image::TxdDecoder::new();
            dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_TXD))
                .unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
            let _ = dec.receive_frame();
        }
    }
}

// ---------------------------------------------------------------------- vqc

#[test]
fn vqc_decoder_pixel_exact() {
    let data = read_fixture("vqc", "samp1_0.pkt");
    let raw = read_fixture("vqc", "samp1_0.raw");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VQC);
    par.width = 320;
    par.height = 240;
    let mut dec = rustmpeg_codecs_image::VqcDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    first_diff("vqc samp1", &frame_planes(&f, 3), &raw);
}

#[test]
fn vqc_decoder_truncated_never_panics() {
    let data = read_fixture("vqc", "samp1_0.pkt");
    for cut in [
        0usize,
        1,
        6,
        7,
        8,
        100,
        4096,
        data.len() / 2,
        data.len() - 1,
    ] {
        let cut = cut.min(data.len());
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VQC);
        par.width = 320;
        par.height = 240;
        let mut dec = rustmpeg_codecs_image::VqcDecoder::new();
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
        let _ = dec.receive_frame();
    }
    // width not a multiple of 16 is rejected at open()
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VQC);
    par.width = 321;
    par.height = 240;
    assert!(rustmpeg_codecs_image::VqcDecoder::new().open(&par).is_err());
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VQC);
    par.width = 0;
    par.height = 240;
    assert!(rustmpeg_codecs_image::VqcDecoder::new().open(&par).is_err());
}

#[test]
fn junk_packets_never_panic() {
    // Deterministic pseudo-random input of several sizes fed to every
    // decoder in this batch: none may panic.
    let mut seed = 0xdead_beef_0bad_f00du64;
    for len in [0usize, 1, 7, 40, 88, 200, 1024, 5000] {
        let mut junk = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            junk.push((seed >> 33) as u8);
        }
        let mut d = PsdDecoder::new();
        d.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PSD))
            .unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&junk)));
        let _ = d.receive_frame();

        let mut d = rustmpeg_codecs_image::QdrwDecoder::new();
        d.open(&AVCodecParameters::new(
            AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_QDRAW,
        ))
        .unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&junk)));
        let _ = d.receive_frame();

        let mut d = rustmpeg_codecs_image::TxdDecoder::new();
        d.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_TXD))
            .unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&junk)));
        let _ = d.receive_frame();

        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VQC);
        par.width = 64;
        par.height = 64;
        let mut d = rustmpeg_codecs_image::VqcDecoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&junk)));
        let _ = d.receive_frame();
    }
}

fn check_psd(name: &str, raw_suffix: &str, fmt: i32, nplanes: usize) {
    let data = read_fixture("psd", name);
    let raw = read_fixture("psd", &format!("{name}.{raw_suffix}.raw"));
    let f = decode_one(&mut PsdDecoder::new(), AV_CODEC_ID_PSD, &data);
    assert_eq!(f.format, fmt, "{name}: pix fmt");
    first_diff(&format!("psd {name}"), &frame_planes(&f, nplanes), &raw);
}

#[test]
fn psd_decoder_pixel_exact() {
    // (sample, native pix_fmt name, pix_fmt id, planes)
    check_psd("lena-127x127_rgb24.psd", "gbrp", AV_PIX_FMT_GBRP, 3);
    check_psd("lena-rgb_rle_127x127_8b.psd", "gbrp", AV_PIX_FMT_GBRP, 3);
    check_psd("lena-rgba_rle_128x128_8b.psd", "gbrap", AV_PIX_FMT_GBRAP, 4);
    check_psd("lena-gray8.psd", "gray", AV_PIX_FMT_GRAY8, 1);
    check_psd("lena-gray16.psd", "gray16be", AV_PIX_FMT_GRAY16BE, 1);
    check_psd("lena-rgb48.psd", "gbrp16be", 76 /* gbrp16be */, 3);
    check_psd("lena-256c.psd", "pal8", AV_PIX_FMT_PAL8, 2);
    check_psd("lena-bitmap.psd", "monow", AV_PIX_FMT_MONOWHITE, 1);
    check_psd("lena-ya8.psd", "ya8", AV_PIX_FMT_YA8, 1);
    check_psd("duotone-color.psd", "gray", AV_PIX_FMT_GRAY8, 1);
    // Crafted files covering the CMYK / 16-bit alpha / RLE-4-plane paths.
    check_psd("crafted-cmyk8.psd", "gbrp", AV_PIX_FMT_GBRP, 3);
    check_psd("crafted-cmyka8.psd", "gbrap", AV_PIX_FMT_GBRAP, 4);
    check_psd(
        "crafted-rgba16.psd",
        "gbrap16be",
        112, /* gbrap16be */
        4,
    );
    check_psd("crafted-cmyk8-rle.psd", "gbrp", AV_PIX_FMT_GBRP, 3);
}

#[test]
fn psd_decoder_truncated_never_panics() {
    for name in [
        "lena-127x127_rgb24.psd",
        "lena-rgb_rle_127x127_8b.psd",
        "lena-256c.psd",
        "lena-bitmap.psd",
    ] {
        let data = read_fixture("psd", name);
        for cut in [
            0usize,
            1,
            4,
            26,
            30,
            100,
            512,
            data.len() / 2,
            data.len() - 1,
        ] {
            let cut = cut.min(data.len());
            let mut dec = PsdDecoder::new();
            dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PSD))
                .unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
            let _ = dec.receive_frame();
        }
    }
    // random junk
    let mut seed = 0x1234_5678_9abc_def0u64;
    for len in [0usize, 3, 30, 64, 1000, 4096] {
        let mut junk = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            junk.push((seed >> 33) as u8);
        }
        let mut dec = PsdDecoder::new();
        dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PSD))
            .unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
        let _ = dec.receive_frame();
    }
}
