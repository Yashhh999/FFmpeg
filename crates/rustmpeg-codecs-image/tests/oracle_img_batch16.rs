//! Batch 16 oracle tests: LCL zlib encoder (`lclenc.c`), PNG common helpers
//! (`png.c`), standard MJPEG Huffman tables (`jpegtables.c`), MJPEG
//! quantization tables (`jpegquanttables.c`) and the JPEG CBS
//! (`cbs_jpeg.c` + `cbs_jpeg_syntax_template.c`).
//!
//! Fixtures live under `tests/<codec>/` and were produced with system
//! FFmpeg 9.1 (`-cpuflags 0`):
//! * `lcl/` - one BGR24 64x48 frame, FFmpeg's `zlib` encoder packet at
//!   `-compression_level 0` and FFmpeg's decoded output. At level 0 zlib
//!   emits a single stored block, which our deflate port reproduces
//!   byte-for-byte.
//! * `png_common/` - a hand-written Adam7 interlaced 13x11 RGB PNG and
//!   FFmpeg's RGB24 decode.
//! * `jpegtables/` - an MJPEG encoded with `-huffman default`, i.e. the
//!   standard JPEG tables.
//! * `cbs_jpeg/` - the same MJPEG and the syntax trace printed by
//!   `-bsf:v trace_headers` (prefix stripped).

// Fixture geometry comes from the C-style int fields used by the codecs.
#![allow(
    clippy::assert_is_empty,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::len_zero,
    clippy::similar_names
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ZLIB, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_image::cbs_jpeg::{
    assemble_fragment, read_unit, split_fragment, write_unit, JpegUnitContent,
};
use rustmpeg_codecs_image::decode_png;
use rustmpeg_codecs_image::jpegquanttables::{
    FF_MJPEG_STD_CHROMINANCE_QUANT_TBL, FF_MJPEG_STD_LUMINANCE_QUANT_TBL,
};
use rustmpeg_codecs_image::jpegtables::{
    FF_MJPEG_BITS_AC_CHROMINANCE, FF_MJPEG_BITS_AC_LUMINANCE, FF_MJPEG_BITS_DC_CHROMINANCE,
    FF_MJPEG_BITS_DC_LUMINANCE, FF_MJPEG_VAL_AC_CHROMINANCE, FF_MJPEG_VAL_AC_LUMINANCE,
    FF_MJPEG_VAL_DC,
};
use rustmpeg_codecs_image::lclenc::LclEncoder;
use rustmpeg_codecs_image::png_common::{
    ff_png_get_nb_channels, ff_png_pass_row_size, FF_PNG_PASS_YMASK, NB_PASSES,
};
use rustmpeg_codecs_video::jpeg_tables::{STD_CHR_Q, STD_LUM_Q};
use rustmpeg_codecs_video::lcl::LclDecoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVBuffer, AVFrame};

fn fixture(path: &str) -> Vec<u8> {
    let p = format!("{}/tests/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {p}: {e}"))
}

// ------------------------------------------------------------------- LCL

fn bgr_frame(w: i32, h: i32, data: &[u8]) -> AVFrame {
    let stride = (w * 3) as usize;
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_BGR24;
    f.width = w;
    f.height = h;
    f.linesize[0] = stride as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(data));
    f
}

fn lcl_par(extra: &[u8]) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_ZLIB);
    par.width = 64;
    par.height = 48;
    par.format = AV_PIX_FMT_BGR24;
    par.extradata = extra.to_vec();
    par
}

fn decode_lcl(pkt: &[u8], extra: &[u8]) -> AVFrame {
    let mut dec = LclDecoder::new(AV_CODEC_ID_ZLIB);
    dec.open(&lcl_par(extra)).unwrap();
    dec.send_packet(Some(&rustmpeg_util::AVPacket::new(pkt)))
        .unwrap();
    dec.receive_frame().unwrap()
}

fn frame_plane(f: &AVFrame) -> Vec<u8> {
    let stride = f.linesize[0].max(0) as usize;
    let row = (f.width as usize) * 3;
    let mut out = Vec::with_capacity(row * f.height as usize);
    let plane = f.plane(0);
    for y in 0..f.height as usize {
        out.extend_from_slice(&plane[y * stride..y * stride + row]);
    }
    out
}

#[test]
fn lclenc_level0_byte_identical() {
    let input = fixture("lcl/frame64x48.bgr");
    let ff_pkt = fixture("lcl/ffmpeg_pkt.bin");
    let oracle = fixture("lcl/oracle64x48.bgr");
    assert_eq!(input.len(), 64 * 48 * 3);

    let mut enc = LclEncoder::new();
    enc.set_compression_level(0);
    enc.open(&lcl_par(&[])).unwrap();
    // encode_init: imgtype RGB24, compression 0, flags 0, codec ZLIB.
    assert_eq!(enc.extradata(), &[4, 0, 0, 0, 2, 0, 0, 3]);
    assert_eq!(enc.bits_per_coded_sample(), 24);

    enc.send_frame(Some(&bgr_frame(64, 48, &input))).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(
        pkt.data(),
        ff_pkt.as_slice(),
        "level-0 stored deflate is byte-identical to zlib's"
    );

    // Our packet decodes to FFmpeg's decoded output through the LCL decoder.
    // (The LCL decoder rejects extradata compression byte 0, an upstream
    // quirk of the Rust decoder port: C accepts Z_NO_COMPRESSION. Decode the
    // level-0 packet by inflating it directly instead.)
    let raw = rustmpeg_bitstream::inflate::inflate_zlib(pkt.data()).unwrap();
    let mut bottom_up = Vec::with_capacity(input.len());
    for y in (0..48usize).rev() {
        bottom_up.extend_from_slice(&input[y * 64 * 3..(y + 1) * 64 * 3]);
    }
    assert_eq!(raw, bottom_up);
    // FFmpeg's own packet decodes to the same pixels (compression byte 0xff:
    // the Rust LCL decoder rejects 0, see above).
    let dec = decode_lcl(&ff_pkt, &[4, 0, 0, 0, 2, 0xff, 0, 3]);
    assert_eq!(frame_plane(&dec), oracle);
}

#[test]
fn lclenc_default_level_pixel_exact() {
    let input = fixture("lcl/frame64x48.bgr");
    let oracle = fixture("lcl/oracle64x48.bgr");

    let mut enc = LclEncoder::new();
    enc.open(&lcl_par(&[])).unwrap();
    assert_eq!(enc.extradata(), &[4, 0, 0, 0, 2, 0xff, 0, 3]);
    enc.send_frame(Some(&bgr_frame(64, 48, &input))).unwrap();
    let pkt = enc.receive_packet().unwrap();

    // Compression differs from zlib (no match finder), pixels do not.
    let dec = decode_lcl(pkt.data(), enc.extradata());
    assert_eq!(frame_plane(&dec), oracle);
}

#[test]
fn lclenc_rejects_non_bgr24() {
    let mut enc = LclEncoder::new();
    enc.open(&lcl_par(&[])).unwrap();
    let mut f = bgr_frame(64, 48, &fixture("lcl/frame64x48.bgr"));
    f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
    // C returns -1 for unsupported pixel formats.
    assert_eq!(enc.send_frame(Some(&f)), Err(-1));
}

// ------------------------------------------------------------------- PNG

#[test]
fn png_common_pass_geometry() {
    // Adam7 xmin/xshift are reflected by ff_png_pass_row_size.
    let bits = 24;
    let width = 13;
    let expected = [6, 6, 12, 9, 21, 18, 39];
    for (pass, want) in expected.iter().enumerate() {
        assert_eq!(
            ff_png_pass_row_size(pass as i32, bits, width),
            *want,
            "pass {pass}"
        );
    }
    assert_eq!(ff_png_pass_row_size(0, 24, 0), 0);
    // Out-of-range pass: safe port returns 0 (C indexes OOB).
    assert_eq!(ff_png_pass_row_size(7, 24, 13), 0);
    assert_eq!(ff_png_pass_row_size(-1, 24, 13), 0);

    assert_eq!(NB_PASSES, 7);
    assert_eq!(FF_PNG_PASS_YMASK, [0x80, 0x80, 0x08, 0x88, 0x22, 0xaa, 0x55]);
}

#[test]
fn png_common_nb_channels() {
    assert_eq!(ff_png_get_nb_channels(0), 1); // gray
    assert_eq!(ff_png_get_nb_channels(2), 3); // rgb
    assert_eq!(ff_png_get_nb_channels(3), 1); // palette
    assert_eq!(ff_png_get_nb_channels(4), 2); // gray+alpha
    assert_eq!(ff_png_get_nb_channels(6), 4); // rgba
    // C behavior for arbitrary masks: colour bit alone -> 3, alpha adds 1.
    assert_eq!(ff_png_get_nb_channels(1), 1);
    assert_eq!(ff_png_get_nb_channels(5), 2);
    assert_eq!(ff_png_get_nb_channels(7), 2);
}

#[test]
fn png_common_adam7_oracle_decode() {
    let png = fixture("png_common/adam7_13x11.png");
    let oracle = fixture("png_common/adam7_13x11.rgb24.raw");
    let frame = decode_png(&png).unwrap();
    assert_eq!(frame.width, 13);
    assert_eq!(frame.height, 11);
    let stride = frame.linesize[0].max(0) as usize;
    let mut got = Vec::new();
    let plane = frame.plane(0);
    for y in 0..11usize {
        got.extend_from_slice(&plane[y * stride..y * stride + 13 * 3]);
    }
    assert_eq!(got, oracle);
}

// -------------------------------------------------------------- JPEG tables

/// Walk a JPEG byte stream and return (marker, payload) pairs up to SOS.
fn jpeg_segments(data: &[u8]) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    let mut i;
    assert_eq!(&data[..2], [0xff, 0xd8]);
    i = 2;
    while i + 1 < data.len() {
        if data[i] != 0xff {
            i += 1;
            continue;
        }
        let m = data[i + 1];
        if m == 0xff {
            i += 1;
            continue;
        }
        if m == 0xd8 || m == 0xd9 {
            i += 2;
            if m == 0xd9 {
                break;
            }
            continue;
        }
        let len = usize::from(u16::from_be_bytes([data[i + 2], data[i + 3]]));
        out.push((m, &data[i + 4..i + 2 + len]));
        if m == 0xda {
            break;
        }
        i += 2 + len;
    }
    out
}

#[test]
fn jpegtables_match_ffmpeg_dht() {
    let jpg = fixture("jpegtables/std_huffman.jpg");
    let segs = jpeg_segments(&jpg);
    let dht: Vec<&[u8]> = segs
        .iter()
        .filter(|(m, _)| *m == 0xc4)
        .map(|(_, d)| *d)
        .collect();
    assert!(!dht.is_empty());

    let mut tables = Vec::new();
    for payload in dht {
        let mut p = 0;
        while p < payload.len() {
            let tc = payload[p] >> 4;
            let th = payload[p] & 15;
            let bits = &payload[p + 1..p + 17];
            let n: usize = bits.iter().map(|&b| usize::from(b)).sum();
            let vals = &payload[p + 17..p + 17 + n];
            tables.push((tc, th, bits.to_vec(), vals.to_vec()));
            p += 17 + n;
        }
    }
    assert_eq!(tables.len(), 4);

    let expect: [(u8, u8, &[u8], &[u8]); 4] = [
        (0, 0, &FF_MJPEG_BITS_DC_LUMINANCE[1..], &FF_MJPEG_VAL_DC),
        (0, 1, &FF_MJPEG_BITS_DC_CHROMINANCE[1..], &FF_MJPEG_VAL_DC),
        (1, 0, &FF_MJPEG_BITS_AC_LUMINANCE[1..], &FF_MJPEG_VAL_AC_LUMINANCE),
        (1, 1, &FF_MJPEG_BITS_AC_CHROMINANCE[1..], &FF_MJPEG_VAL_AC_CHROMINANCE),
    ];
    for (i, (tc, th, bits, vals)) in tables.iter().enumerate() {
        let (etc, eth, ebits, evals) = expect[i];
        assert_eq!((*tc, *th), (etc, eth), "table {i} class/id");
        assert_eq!(bits.as_slice(), ebits, "table {i} bit counts");
        assert_eq!(vals.as_slice(), evals, "table {i} values");
        // The 0-based arrays are the 1-based DHT payload prefixed with 0.
        let mut full = vec![0u8];
        full.extend_from_slice(bits);
        assert_eq!(full.len(), 17);
    }
    assert_eq!(FF_MJPEG_BITS_DC_LUMINANCE[0], 0);
    assert_eq!(FF_MJPEG_BITS_DC_CHROMINANCE[0], 0);
    assert_eq!(FF_MJPEG_BITS_AC_LUMINANCE[0], 0);
    assert_eq!(FF_MJPEG_BITS_AC_CHROMINANCE[0], 0);
}

#[test]
fn jpegquanttables_match_consumers() {
    // These constants are the ones `mss4.rs` now imports, and the MSS4
    // decoder is validated pixel-exactly against FFmpeg 9.1 in
    // `oracle_img_batch13` (`mss4_sample_frames_pixel_exact`). The copies in
    // the video crate's JPEG/VP3 tables are checked here too. FFmpeg exposes
    // no encoder that emits the standard JPEG quantization tables directly,
    // so this is the available oracle path.
    let lum: Vec<u16> = FF_MJPEG_STD_LUMINANCE_QUANT_TBL
        .iter()
        .map(|&v| u16::from(v))
        .collect();
    let chr: Vec<u16> = FF_MJPEG_STD_CHROMINANCE_QUANT_TBL
        .iter()
        .map(|&v| u16::from(v))
        .collect();
    assert_eq!(lum, STD_LUM_Q.to_vec());
    assert_eq!(chr, STD_CHR_Q.to_vec());
}

// --------------------------------------------------------------- CBS JPEG

fn cbs_read(data: &[u8], trace: bool) -> Result<(Vec<rustmpeg_codecs_image::JpegUnit>, String), i32> {
    let mut units = split_fragment(data)?;
    let mut tr = String::new();
    for unit in &mut units {
        tr.push_str(&read_unit(unit, trace)?);
    }
    Ok((units, tr))
}

#[test]
fn cbs_jpeg_trace_matches_ffmpeg() {
    let jpg = fixture("cbs_jpeg/std_huffman.jpg");
    let golden = String::from_utf8(fixture("cbs_jpeg/trace.txt")).unwrap();
    let (_, trace) = cbs_read(&jpg, true).unwrap();
    assert_eq!(trace, golden);
}

#[test]
fn cbs_jpeg_roundtrip() {
    let jpgs = [
        fixture("cbs_jpeg/std_huffman.jpg"),
        fixture("cbs_jpeg/odd_17x9_420.jpg"),
        fixture("cbs_jpeg/gray_8x8.jpg"),
    ];
    for jpg in jpgs {
        let (mut units, _) = cbs_read(&jpg, false).unwrap();
        for unit in &mut units {
            let read_trace = read_unit(unit, true).unwrap();
            let (payload, write_trace) = write_unit(unit, true).unwrap();
            assert_eq!(read_trace, write_trace, "write trace mirrors read trace");
            unit.data = payload;
        }
        assert_eq!(assemble_fragment(&units).unwrap(), jpg);
    }
}

#[test]
fn cbs_jpeg_content_fields() {
    let jpg = fixture("cbs_jpeg/std_huffman.jpg");
    let (units, _) = cbs_read(&jpg, false).unwrap();
    let mut saw_sof = false;
    let mut saw_sos = false;
    for u in &units {
        match &u.content {
            JpegUnitContent::FrameHeader(h) => {
                assert_eq!((h.x, h.y), (16, 16));
                assert_eq!(h.nf, 3);
                saw_sof = true;
            }
            JpegUnitContent::Scan(s) => {
                assert_eq!(s.header.ns, 3);
                assert!(!s.data.is_empty());
                saw_sos = true;
            }
            _ => {}
        }
    }
    assert!(saw_sof && saw_sos);
}

#[test]
fn cbs_jpeg_unsupported_markers() {
    let mut unit = rustmpeg_codecs_image::JpegUnit {
        marker: 0xc8,
        data: vec![0, 2],
        content: rustmpeg_codecs_image::JpegUnitContent::None,
    };
    assert_eq!(read_unit(&mut unit, false), Err(-38)); // AVERROR(ENOSYS)
    assert_eq!(
        write_unit(&unit, false).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
    // Splitter rejects junk / too-short input.
    assert_eq!(split_fragment(b"junk"), Err(rustmpeg_util::AVERROR_INVALIDDATA));
    assert_eq!(split_fragment(&[]), Err(rustmpeg_util::AVERROR_INVALIDDATA));
}

#[test]
fn cbs_jpeg_truncation_never_panics() {
    let jpgs = [
        fixture("cbs_jpeg/std_huffman.jpg"),
        fixture("cbs_jpeg/odd_17x9_420.jpg"),
        fixture("cbs_jpeg/gray_8x8.jpg"),
    ];
    for jpg in &jpgs {
        for len in 0..jpg.len() {
            let part = &jpg[..len];
            if let Ok(mut units) = split_fragment(part) {
                for unit in &mut units {
                    let _ = read_unit(unit, false);
                    let _ = write_unit(unit, false);
                }
                let _ = assemble_fragment(&units);
            }
        }
        // Corrupt the length fields too.
        for i in 0..jpg.len().saturating_sub(2) {
            let mut bad = jpg.clone();
            bad[i] ^= 0xff;
            if let Ok(mut units) = split_fragment(&bad) {
                for unit in &mut units {
                    let _ = read_unit(unit, false);
                }
            }
        }
    }
}
