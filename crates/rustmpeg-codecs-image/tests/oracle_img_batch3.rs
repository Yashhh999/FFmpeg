//! Oracle differential tests for the wave-77 image batch:
//! WBMP encoder, HDR encoder, OpenEXR encoder, VBN encoder.
//!
//! Fixtures were produced with system FFmpeg 9.1 from deterministic rawvideo
//! input (`tests/<codec>_enc/*.hex`, keys `w`, `h`, `pix`, plus encoder
//! options and the raw input frame `in` / the oracle packet `pkt`).
//! * `wbmp_enc`: `monow` frames -> `-c:v wbmp`.
//! * `hdr_enc`: `gbrpf32le` frames -> `-c:v hdr` (one case with `-aspect 16:9`
//!   so the `PIXASPECT` attribute is exercised).
//! * `exr_enc`: `gbrpf32le`/`gbrapf32le`/`grayf32le` frames -> `-c:v exr`
//!   with `-compression none|rle|zip1|zip16`, `-format float|half`.
//!   NONE/RLE packets are compared byte-identically. ZIP1/ZIP16 are compared
//!   by decoding both the oracle and the produced packet with the in-tree EXR
//!   decoder: upstream compresses with zlib, while this crate's encoder uses
//!   its fixed-Huffman zlib writer, so the bytes legitimately differ while
//!   the image is identical.
//! * `vbn_enc`: `rgb24`/`rgba` frames -> `-c:v vbn -format raw`.
//!
//! Every codec additionally gets a never-panic test on malformed frames and
//! on truncated packets.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_image::exr::decode_exr;
use rustmpeg_codecs_image::{
    ExrEncoder, ExrEncoderOptions, HdrEncoder, VbnDecoder, VbnEncoder, WbmpDecoder, WbmpEncoder,
};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational};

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

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

struct HexCase {
    w: i32,
    h: i32,
    fmt: i32,
    sar: AVRational,
    fps: AVRational,
    compr: i32,
    ptype: i32,
    gamma: f32,
    vbn_format: i32,
    input: Vec<u8>,
    pkt: Vec<u8>,
}

fn load_hex(dir: &str, name: &str) -> HexCase {
    let path = format!("{}/tests/{dir}/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = HexCase {
        w: 0,
        h: 0,
        fmt: -1,
        sar: AVRational { num: 0, den: 1 },
        fps: AVRational { num: 25, den: 1 },
        compr: 0,
        ptype: 2,
        gamma: 1.0,
        vbn_format: 3,
        input: Vec::new(),
        pkt: Vec::new(),
    };
    for line in txt.lines() {
        if line.starts_with('#') {
            continue;
        }
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "pix" => c.fmt = av_pix_fmt_from_name(v).unwrap(),
            "sar" => {
                let (n, d) = v.split_once('/').unwrap();
                c.sar = AVRational {
                    num: n.parse().unwrap(),
                    den: d.parse().unwrap(),
                };
            }
            "fps" => {
                let (n, d) = v.split_once('/').unwrap();
                c.fps = AVRational {
                    num: n.parse().unwrap(),
                    den: d.parse().unwrap(),
                };
            }
            "compr" => {
                c.compr = match v {
                    "none" => 0,
                    "rle" => 1,
                    "zip1" => 2,
                    "zip16" => 3,
                    other => panic!("bad compression {other}"),
                }
            }
            "ptype" => {
                c.ptype = match v {
                    "half" => 1,
                    "float" => 2,
                    other => panic!("bad pixel type {other}"),
                }
            }
            "gamma" => c.gamma = v.parse().unwrap(),
            "fmt" => {
                c.vbn_format = match v {
                    "raw" => 0,
                    "dxt1" => 2,
                    "dxt5" => 3,
                    other => panic!("bad vbn format {other}"),
                }
            }
            "in" => c.input = unhex(v),
            "pkt" => c.pkt = unhex(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.h > 0 && c.fmt >= 0 && !c.input.is_empty() && !c.pkt.is_empty());
    c
}

fn plane_count(fmt: i32) -> usize {
    match fmt {
        175 => 3, // GBRPF32
        177 => 4, // GBRAPF32
        _ => 1,   // GRAYF32
    }
}

fn bpp(fmt: i32) -> usize {
    match fmt {
        AV_PIX_FMT_MONOBLACK => 0, // row padded, computed by caller
        AV_PIX_FMT_RGB24 => 3,
        AV_PIX_FMT_RGBA => 4,
        _ => 4, // all f32 formats
    }
}

/// Build a frame from concatenated planes. `plane_bytes[p]` gives the size
/// of plane p in the fixture; `linesizes[p]` the stride.
fn build_frame(c: &HexCase, linesizes: &[i32], plane_bytes: &[usize]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    let mut pos = 0usize;
    for p in 0..plane_bytes.len() {
        f.linesize[p] = linesizes[p];
        f.buf[p] = Some(AVBuffer::from_bytes(
            &c.input[pos..pos + plane_bytes[p]],
        ));
        pos += plane_bytes[p];
    }
    assert_eq!(pos, c.input.len(), "fixture plane sizes");
    f
}

fn encode_one<E: rustmpeg_codec_core::traits::Encoder>(
    enc: &mut E,
    par: &AVCodecParameters,
    frame: &AVFrame,
) -> Vec<u8> {
    enc.open(par).unwrap();
    enc.send_frame(Some(frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    pkt.data().to_vec()
}

// -------------------------------------------------------------------- wbmp

fn check_wbmp(name: &str) {
    let c = load_hex("wbmp_enc", name);
    let w = c.w as usize;
    let h = c.h as usize;
    let rowbytes = (w + 7) / 8;
    let frame = build_frame(&c, &[rowbytes as i32], &[rowbytes * h]);
    let mut enc = WbmpEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WBMP);
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let got = encode_one(&mut enc, &par, &frame);
    first_diff(&format!("wbmp {name}"), &got, &c.pkt);
}

#[test]
fn wbmp_encoder_byte_exact() {
    for name in [
        "wbmp_37x23",
        "wbmp_64x48",
        "wbmp_1x1",
        "wbmp_8x1",
        "wbmp_300x2",
        "wbmp_17x5",
    ] {
        check_wbmp(name);
    }
}

// --------------------------------------------------------------------- hdr

fn check_hdr(name: &str) {
    let c = load_hex("hdr_enc", name);
    let w = c.w as usize;
    let h = c.h as usize;
    let frame = build_frame(
        &c,
        &[(w * 4) as i32, (w * 4) as i32, (w * 4) as i32],
        &[w * h * 4, w * h * 4, w * h * 4],
    );
    let mut enc = HdrEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RADIANCE_HDR);
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.sample_aspect_ratio = c.sar;
    let got = encode_one(&mut enc, &par, &frame);
    first_diff(&format!("hdr {name}"), &got, &c.pkt);
}

#[test]
fn hdr_encoder_byte_exact() {
    for name in [
        "hdr_37x23",
        "hdr_8x1",
        "hdr_7x3_raw",
        "hdr_64x48",
        "hdr_8x1_sar",
        "hdr_200x3_runs",
    ] {
        check_hdr(name);
    }
}

// --------------------------------------------------------------------- exr

fn check_exr(name: &str) {
    let c = load_hex("exr_enc", name);
    let w = c.w as usize;
    let h = c.h as usize;
    let nplanes = plane_count(c.fmt);
    let linesizes = vec![(w * 4) as i32; nplanes];
    let plane_bytes = vec![w * h * 4; nplanes];
    let frame = build_frame(&c, &linesizes, &plane_bytes);
    let opts = ExrEncoderOptions {
        compression: c.compr,
        pixel_type: c.ptype,
        gamma: c.gamma,
    };
    let mut enc = ExrEncoder::with_options(opts);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_EXR);
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.sample_aspect_ratio = c.sar;
    par.framerate = c.fps;
    let got = encode_one(&mut enc, &par, &frame);
    if c.compr >= 2 {
        // ZIP uses our own deflate: compare decoded images instead of bytes.
        let a = decode_exr(&got).unwrap_or_else(|e| panic!("{name}: decode own packet: {e}"));
        let b = decode_exr(&c.pkt).unwrap_or_else(|e| panic!("{name}: decode oracle packet: {e}"));
        assert_eq!((a.width, a.height, a.format), (b.width, b.height, b.format));
        for p in 0..4 {
            if !a.plane_exists(p) {
                continue;
            }
            assert_eq!(a.plane(p), b.plane(p), "{name}: plane {p} differs");
        }
    } else {
        first_diff(&format!("exr {name}"), &got, &c.pkt);
    }
}

#[test]
fn exr_encoder_byte_exact() {
    for name in [
        "exr_17x13_gbrp_float_none",
        "exr_17x13_gbrp_half_none",
        "exr_9x5_gray_float_none",
        "exr_7x3_gbrap_float_none",
        "exr_33x17_gbrp_float_rle",
        "exr_33x17_gray_half_rle",
        "exr_1x1_gbrp_float_none",
        "exr_8x1_gbrp_float_sar",
        "exr_200x5_gbrp_float_rle_runs",
        "exr_200x5_gray_half_rle_runs",
    ] {
        check_exr(name);
    }
}

#[test]
fn exr_encoder_zip_roundtrips() {
    // Byte comparison is impossible (different deflate implementation), but
    // the packet must decode to exactly the same image as the oracle packet.
    check_exr("exr_17x13_gbrp_float_zip1");
    check_exr("exr_17x13_gbrp_half_zip16");
}

// --------------------------------------------------------------------- vbn

fn check_vbn(name: &str) {
    let c = load_hex("vbn_enc", name);
    let w = c.w as usize;
    let h = c.h as usize;
    let stride = w * bpp(c.fmt);
    let frame = build_frame(&c, &[stride as i32], &[stride * h]);
    let mut enc = VbnEncoder::with_format(c.vbn_format);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBN);
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let got = encode_one(&mut enc, &par, &frame);
    first_diff(&format!("vbn {name}"), &got, &c.pkt);

    if c.vbn_format == 0 {
        // The in-tree decoder must recover the original frame exactly.
        let mut dec = VbnDecoder::new();
        dec.open(&par).unwrap();
        dec.send_packet(Some(&AVPacket::new(&got))).unwrap();
        let out = dec.receive_frame().unwrap();
        assert_eq!((out.width, out.height), (c.w, c.h));
        assert_eq!(out.plane(0)[..stride * h], c.input[..]);
    } else {
        // DXT is lossy: the in-tree decoder must at least accept it.
        let mut dec = VbnDecoder::new();
        dec.open(&par).unwrap();
        dec.send_packet(Some(&AVPacket::new(&got))).unwrap();
        let out = dec.receive_frame().unwrap();
        assert_eq!((out.width, out.height), (c.w, c.h));
    }
}

#[test]
fn vbn_encoder_byte_exact() {
    for name in [
        "vbn_37x23_rgb24",
        "vbn_33x17_rgba",
        "vbn_64x48_rgb24",
        "vbn_32x24_rgba_dxt1",
        "vbn_32x24_rgba_dxt5",
        "vbn_16x16_rgba_dxt5",
        "vbn_4x4_rgba_dxt1",
        "vbn_4x4_rgba_dxt5",
    ] {
        check_vbn(name);
    }
}

// ------------------------------------------------- truncation: never panic

fn lcg(seed: &mut u64) -> u8 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u8
}

fn junk(seed: &mut u64, len: usize) -> Vec<u8> {
    (0..len).map(|_| lcg(seed)).collect()
}

#[test]
fn wbmp_encoder_malformed_never_panics() {
    let mut seed = 0x1111_2222_3333_4444u64;
    // frames whose planes are too short / strides are bogus
    for &(w, h, ls, len) in &[
        (37i32, 23i32, 5i32, 10usize),
        (37, 23, 0, 100),
        (37, 23, -5, 100),
        (1, 1, 1, 0),
        (100000, 1, 12500, 4),
        (8, 8, 1, 8),
    ] {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_MONOBLACK;
        f.width = w;
        f.height = h;
        f.linesize[0] = ls;
        f.buf[0] = Some(AVBuffer::from_bytes(&junk(&mut seed, len)));
        let mut enc = WbmpEncoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WBMP);
        par.width = w;
        par.height = h;
        par.format = AV_PIX_FMT_MONOBLACK;
        enc.open(&par).unwrap();
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }
    // unsupported format / dimensions are rejected by open()
    for &(w, h, fmt) in &[
        (0i32, 4i32, AV_PIX_FMT_MONOBLACK),
        (4, 0, AV_PIX_FMT_MONOBLACK),
        (4, 4, AV_PIX_FMT_RGB24),
    ] {
        let mut enc = WbmpEncoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WBMP);
        par.width = w;
        par.height = h;
        par.format = fmt;
        assert!(enc.open(&par).is_err());
    }
}

#[test]
fn hdr_encoder_malformed_never_panics() {
    let mut seed = 0x5555_6666_7777_8888u64;
    for &(w, h, ls, len) in &[
        (37i32, 23i32, 4i32, 8usize),
        (37, 23, 0, 100),
        (37, 23, -4, 100),
        (8, 1, 32, 32),
        (100000, 1, 4, 4),
    ] {
        let mut f = AVFrame::new();
        f.format = 175;
        f.width = w;
        f.height = h;
        for p in 0..3 {
            f.linesize[p] = ls;
            f.buf[p] = Some(AVBuffer::from_bytes(&junk(&mut seed, len)));
        }
        let mut enc = HdrEncoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RADIANCE_HDR);
        par.width = w;
        par.height = h;
        par.format = 175;
        enc.open(&par).unwrap();
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RADIANCE_HDR);
    par.width = 4;
    par.height = 4;
    par.format = AV_PIX_FMT_RGB24;
    assert!(HdrEncoder::new().open(&par).is_err());
}

#[test]
fn exr_encoder_malformed_never_panics() {
    let mut seed = 0x9999_aaaa_bbbb_ccccu64;
    for &compr in &[0i32, 1, 2, 3] {
        for &(w, h, ls, len) in &[
            (17i32, 13i32, 4i32, 8usize),
            (17, 13, 0, 100),
            (17, 13, -8, 100),
            (1, 1, 4, 4),
            (100000, 1, 4, 4),
        ] {
            let mut f = AVFrame::new();
            f.format = 175;
            f.width = w;
            f.height = h;
            for p in 0..3 {
                f.linesize[p] = ls;
                f.buf[p] = Some(AVBuffer::from_bytes(&junk(&mut seed, len)));
            }
            let opts = ExrEncoderOptions {
                compression: compr,
                pixel_type: 2,
                gamma: 1.0,
            };
            let mut enc = ExrEncoder::with_options(opts);
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_EXR);
            par.width = w;
            par.height = h;
            par.format = 175;
            enc.open(&par).unwrap();
            let _ = enc.send_frame(Some(&f));
            let _ = enc.receive_packet();
        }
    }
    // invalid options
    for opts in [
        ExrEncoderOptions { compression: 4, pixel_type: 2, gamma: 1.0 },
        ExrEncoderOptions { compression: 0, pixel_type: 0, gamma: 1.0 },
        ExrEncoderOptions { compression: 0, pixel_type: 3, gamma: 1.0 },
    ] {
        let mut enc = ExrEncoder::with_options(opts);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_EXR);
        par.width = 4;
        par.height = 4;
        par.format = 175;
        assert!(enc.open(&par).is_err());
    }
}

#[test]
fn vbn_encoder_malformed_never_panics() {
    let mut seed = 0xdddd_eeee_ffff_0000u64;
    for &(w, h, fmt, ls, len) in &[
        (37i32, 23i32, AV_PIX_FMT_RGB24, 4i32, 8usize),
        (37, 23, AV_PIX_FMT_RGB24, 0, 100),
        (37, 23, AV_PIX_FMT_RGB24, -3, 100),
        (1, 1, AV_PIX_FMT_RGBA, 4, 4),
        (100000, 1, AV_PIX_FMT_RGB24, 4, 4),
    ] {
        let mut f = AVFrame::new();
        f.format = fmt;
        f.width = w;
        f.height = h;
        f.linesize[0] = ls;
        f.buf[0] = Some(AVBuffer::from_bytes(&junk(&mut seed, len)));
        let mut enc = VbnEncoder::with_format(rustmpeg_codecs_image::vbn::VBN_FORMAT_RAW);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBN);
        par.width = w;
        par.height = h;
        par.format = fmt;
        enc.open(&par).unwrap();
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }
    // DXT paths with malformed frames (short plane, bogus stride) never panic.
    for &fmt in &[2i32, 3] {
        for &(ls, len) in &[(0i32, 100usize), (-16, 100), (16, 3), (16, 16)] {
            let mut f = AVFrame::new();
            f.format = AV_PIX_FMT_RGBA;
            f.width = 8;
            f.height = 8;
            f.linesize[0] = ls;
            f.buf[0] = Some(AVBuffer::from_bytes(&junk(&mut seed, len)));
            let mut enc = VbnEncoder::with_format(fmt);
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBN);
            par.width = 8;
            par.height = 8;
            par.format = AV_PIX_FMT_RGBA;
            enc.open(&par).unwrap();
            let _ = enc.send_frame(Some(&f));
            let _ = enc.receive_packet();
        }
    }
    // DXT (the default format) requires RGBA and multiple-of-4 dimensions.
    for &(w, h, fmt, ok) in &[
        (8i32, 8i32, AV_PIX_FMT_RGBA, true),
        (8, 8, AV_PIX_FMT_RGB24, false),
        (6, 8, AV_PIX_FMT_RGBA, false),
        (8, 6, AV_PIX_FMT_RGBA, false),
    ] {
        let mut enc = VbnEncoder::new(); // default format dxt5
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBN);
        par.width = w;
        par.height = h;
        par.format = fmt;
        assert_eq!(enc.open(&par).is_ok(), ok, "{w}x{h} fmt {fmt}");
    }
}

#[test]
fn encoded_packets_truncated_never_panic() {
    let c = load_hex("exr_enc", "exr_1x1_gbrp_float_none");
    for cut in 0..c.pkt.len() {
        let _ = decode_exr(&c.pkt[..cut]);
    }
    let c = load_hex("exr_enc", "exr_33x17_gbrp_float_rle");
    for cut in [0usize, 1, 4, 16, 100, c.pkt.len() / 2, c.pkt.len() - 1] {
        let _ = decode_exr(&c.pkt[..cut]);
    }

    let c = load_hex("wbmp_enc", "wbmp_37x23");
    for cut in [0usize, 1, 2, 4, 8, c.pkt.len() / 2, c.pkt.len() - 1] {
        let mut dec = WbmpDecoder::new();
        dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WBMP))
            .unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&c.pkt[..cut])));
        let _ = dec.receive_frame();
    }

    let c = load_hex("vbn_enc", "vbn_37x23_rgb24");
    for cut in [0usize, 1, 64, 191, 192, 200, c.pkt.len() / 2, c.pkt.len() - 1] {
        let mut dec = VbnDecoder::new();
        dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBN))
            .unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&c.pkt[..cut])));
        let _ = dec.receive_frame();
    }
}
