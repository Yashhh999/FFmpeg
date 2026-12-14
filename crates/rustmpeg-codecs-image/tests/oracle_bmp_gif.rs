//! Oracle differential for BMP/GIF decoders vs system ffmpeg.
//!
//! Fixtures in `tests/` were generated with system ffmpeg 9.1:
//!   ffmpeg -f lavfi -i testsrc=size=32x24:rate=1:duration=1 -frames:v 1 t.bmp / t.gif
//!   (plus odd.bmp 37x23 for row padding, t32.bmp -pix_fmt bgra,
//!    pal8.bmp -pix_fmt pal8, interlaced.gif via Pillow interlace=True)
//! Reference raws beside them came from decoding the fixtures with
//! the same ffmpeg to the stated pix_fmt, e.g.
//!   ffmpeg -i t.bmp -frames:v 1 -f rawvideo -pix_fmt rgb24 t.bmp.rgb24.raw
//!
//! Upstream decoder pix_fmts may differ from the rgb24 reference
//! (BMP24 -> bgr24, GIF -> bgra/RGB32); those frames are converted to
//! rgb24 here by swapping R/B (and dropping alpha), which is exact.

use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_image::bmp::{BmpDecoder, decode_bmp};
use rustmpeg_codecs_image::gif::{GifDecoder, decode_gif};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/{}", name)).unwrap_or_else(|e| panic!("{}: {}", name, e))
}

/// Packed plane at tight stride (rows concatenated, padding trimmed).
fn packed(frame: &AVFrame, plane: usize, bpp: usize) -> Vec<u8> {
    let stride = frame.linesize[plane].unsigned_abs() as usize;
    let row_bytes = frame.width as usize * bpp;
    let src = frame.plane(plane);
    let mut out = Vec::with_capacity(row_bytes * frame.height as usize);
    for y in 0..frame.height as usize {
        out.extend_from_slice(&src[y * stride..y * stride + row_bytes]);
    }
    out
}

fn bgr24_to_rgb24(frame: &AVFrame) -> Vec<u8> {
    let px = packed(frame, 0, 3);
    let mut out = px.clone();
    for tri in out.chunks_exact_mut(3) {
        tri.swap(0, 2);
    }
    out
}

fn bgra_to_rgb24(frame: &AVFrame) -> Vec<u8> {
    let px = packed(frame, 0, 4);
    let mut out = Vec::with_capacity(px.len() / 4 * 3);
    for p in px.chunks_exact(4) {
        out.extend_from_slice(&[p[2], p[1], p[0]]); // BGRA -> RGB
    }
    out
}

#[test]
fn bmp24_oracle_exact() {
    let data = fixture("t.bmp");
    let frame = decode_bmp(&data).unwrap();
    // Upstream bmp.c: 24-bit -> BGR24 (ffprobe on the fixture: bgr24).
    assert_eq!(frame.format, AV_PIX_FMT_BGR24);
    assert_eq!((frame.width, frame.height), (32, 24));
    assert_eq!(frame.linesize[0], 32 * 3);
    let expect = fixture("t.bmp.rgb24.raw");
    assert_eq!(expect.len(), 32 * 24 * 3);
    assert_eq!(
        bgr24_to_rgb24(&frame),
        expect,
        "bmp24 pixels vs ffmpeg rgb24"
    );
}

#[test]
fn bmp24_odd_width_padding_oracle() {
    let data = fixture("odd.bmp");
    let frame = decode_bmp(&data).unwrap();
    assert_eq!(frame.format, AV_PIX_FMT_BGR24);
    assert_eq!((frame.width, frame.height), (37, 23));
    // Tight packing: 37*3=111 (file rows are padded to 112).
    assert_eq!(frame.linesize[0], 37 * 3);
    let expect = fixture("odd.bmp.rgb24.raw");
    assert_eq!(bgr24_to_rgb24(&frame), expect, "odd bmp24 vs ffmpeg rgb24");
}

#[test]
fn bmp24_top_down_oracle() {
    // Runtime-transform the bottom-up fixture into a top-down one:
    // negate the height field and reverse the (96-byte) file rows.
    let mut data = fixture("t.bmp");
    let h_off = 22;
    let h = i32::from_le_bytes(data[h_off..h_off + 4].try_into().unwrap());
    assert!(h > 0);
    data[h_off..h_off + 4].copy_from_slice(&(-h).to_le_bytes());
    let pix_off = 54usize; // 14 + 40 header, no palette for 24-bit
    let row_bytes = 32 * 3;
    let rows: Vec<Vec<u8>> = (0..24)
        .map(|i| data[pix_off + i * row_bytes..pix_off + (i + 1) * row_bytes].to_vec())
        .collect();
    for (i, row) in rows.iter().rev().enumerate() {
        data[pix_off + i * row_bytes..pix_off + (i + 1) * row_bytes].copy_from_slice(row);
    }
    let frame = decode_bmp(&data).unwrap();
    assert_eq!(frame.format, AV_PIX_FMT_BGR24);
    let expect = fixture("t.bmp.rgb24.raw");
    assert_eq!(
        bgr24_to_rgb24(&frame),
        expect,
        "top-down bmp24 vs ffmpeg rgb24"
    );
    // And identical to the bottom-up decode, byte for byte.
    let up = decode_bmp(&fixture("t.bmp")).unwrap();
    assert_eq!(frame.plane(0), up.plane(0));
}

#[test]
fn bmp32_oracle_exact() {
    let data = fixture("t32.bmp");
    let frame = decode_bmp(&data).unwrap();
    // Alpha is all 0xFF in this fixture, so upstream keeps BGRA
    // (the all-zero-alpha downgrade to BGR0 is unit-tested in bmp.rs).
    assert_eq!(frame.format, AV_PIX_FMT_BGRA);
    assert_eq!((frame.width, frame.height), (32, 24));
    assert_eq!(frame.linesize[0], 32 * 4);
    let expect = fixture("t32.bmp.bgra.raw");
    assert_eq!(packed(&frame, 0, 4), expect, "bmp32 pixels vs ffmpeg bgra");
}

#[test]
fn bmp8_pal8_oracle() {
    let data = fixture("pal8.bmp");
    let frame = decode_bmp(&data).unwrap();
    assert_eq!(frame.format, AV_PIX_FMT_PAL8);
    assert_eq!((frame.width, frame.height), (32, 24));
    assert_eq!(frame.linesize[0], 32);
    assert_eq!(frame.linesize[1], 1024);
    // ffmpeg pal8 raw = index plane followed by the 1024-byte palette plane.
    let raw = fixture("pal8.bmp.pal8.raw");
    assert_eq!(raw.len(), 32 * 24 + 1024);
    assert_eq!(
        packed(&frame, 0, 1),
        raw[..32 * 24],
        "pal8 indices vs ffmpeg pal8"
    );
    assert_eq!(
        frame.plane(1),
        &raw[32 * 24..],
        "pal8 palette plane vs ffmpeg"
    );
    // Expand indices through our palette: palette entries are [B,G,R,A].
    let pal = frame.plane(1);
    let idx = packed(&frame, 0, 1);
    let mut rgb = Vec::with_capacity(idx.len() * 3);
    for &i in &idx {
        let e = &pal[i as usize * 4..i as usize * 4 + 4];
        rgb.extend_from_slice(&[e[2], e[1], e[0]]);
    }
    let expect = fixture("pal8.bmp.rgb24.raw");
    assert_eq!(rgb, expect, "pal8 expanded RGB vs ffmpeg rgb24");
}

#[test]
fn gif_oracle_exact() {
    let data = fixture("t.gif");
    let frame = decode_gif(&data).unwrap();
    // Upstream gifdec: AV_PIX_FMT_RGB32 == BGRA on little-endian
    // (ffprobe on the fixture: bgra).
    assert_eq!(frame.format, AV_PIX_FMT_BGRA);
    assert_eq!((frame.width, frame.height), (32, 24));
    assert_eq!(frame.linesize[0], 32 * 4);
    let expect_bgra = fixture("t.gif.bgra.raw");
    assert_eq!(packed(&frame, 0, 4), expect_bgra, "gif vs ffmpeg bgra");
    // Expanded-RGB comparison (palette indices -> RGB), exact:
    let expect_rgb = fixture("t.gif.rgb24.raw");
    assert_eq!(
        bgra_to_rgb24(&frame),
        expect_rgb,
        "gif expanded RGB vs ffmpeg rgb24"
    );
}

#[test]
fn gif_interlaced_oracle() {
    let data = fixture("interlaced.gif");
    let frame = decode_gif(&data).unwrap();
    assert_eq!(frame.format, AV_PIX_FMT_BGRA);
    assert_eq!((frame.width, frame.height), (16, 16));
    let expect = fixture("interlaced.gif.rgb24.raw");
    assert_eq!(
        bgra_to_rgb24(&frame),
        expect,
        "interlaced gif vs ffmpeg rgb24"
    );
}

#[test]
fn decoder_trait_smoke() {
    // BMP through the Decoder trait, png.rs-style send/receive semantics.
    let mut dec = BmpDecoder::new();
    let pkt = AVPacket::new(&fixture("t.bmp"));
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (32, 24));
    dec.send_packet(None).unwrap();
    assert!(dec.receive_frame().is_err());

    let mut dec = GifDecoder::new();
    let pkt = AVPacket::new(&fixture("t.gif"));
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (32, 24));
    assert_eq!(
        dec.codec_id(),
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_GIF
    );
    dec.send_packet(None).unwrap();
    assert!(dec.receive_frame().is_err());
}
