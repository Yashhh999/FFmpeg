//! Standalone oracle tests for the DPX / JPEG-LS encoders.
//!
//! Inputs are raw frames in the encoders' accepted pixel formats and the
//! references are the packets produced by system FFmpeg 9.1. Even fixtures
//! come from `testsrc2=64x48`; odd fixtures are 37x23 frames (scaled from a
//! 64x48 source) fed through the rawvideo demuxer. Asserted: full packet
//! bytes/size, pts/dts/duration/time_base and the KEY flag, plus reject paths.
//! No ffmpeg at test time.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DPX, AV_CODEC_ID_JPEGLS};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::dpx::DpxEncoder;
use rustmpeg_codecs_image::jpegls::JpeglsEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    pkt_flag, AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA,
};

const AVERROR_EINVAL: i32 = -22;
const AVERROR_ERANGE: i32 = -34;

// Formats named in the pixfmt table but not exported as constants.
const AV_PIX_FMT_GBRP10BE: i32 = 74;
const AV_PIX_FMT_GBRP12BE: i32 = 134;
const AV_PIX_FMT_GBRP12LE: i32 = 135;
const AV_PIX_FMT_RGBA64LE: i32 = 105;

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

struct Case {
    w: i32,
    h: i32,
    fmt: i32,
    input: Vec<u8>,
    pkt: Vec<u8>,
    sar: AVRational,
    pred: i32,
    bprs: i32,
    ctrc: i32,
    cpri: i32,
}

fn load(dir: &str, name: &str) -> Case {
    let path = format!("{}/tests/{dir}/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        w: 0,
        h: 0,
        fmt: -1,
        input: Vec::new(),
        pkt: Vec::new(),
        sar: AVRational::new(0, 1),
        pred: 0,
        bprs: 0,
        ctrc: 2,
        cpri: 2,
    };
    for line in txt.lines() {
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "pix" => c.fmt = av_pix_fmt_from_name(v).unwrap_or_else(|| panic!("pix {v}")),
            "in" => c.input = unhex(v),
            "pkt" => c.pkt = unhex(v),
            "pred" => c.pred = v.parse().unwrap(),
            "bprs" => c.bprs = v.parse().unwrap(),
            "ctrc" => c.ctrc = v.parse().unwrap(),
            "cpri" => c.cpri = v.parse().unwrap(),
            "sar" => {
                let (n, d) = v.split_once('/').unwrap();
                c.sar = AVRational::new(n.parse().unwrap(), d.parse().unwrap());
            }
            _ => {}
        }
    }
    c
}

/// Packed plane layout `(row bytes, rows)` of a raw fixture frame.
fn plane_layout(fmt: i32, w: usize, h: usize) -> Vec<(usize, usize)> {
    if fmt == AV_PIX_FMT_GBRP10LE
        || fmt == AV_PIX_FMT_GBRP10BE
        || fmt == AV_PIX_FMT_GBRP12LE
        || fmt == AV_PIX_FMT_GBRP12BE
    {
        return vec![(w * 2, h), (w * 2, h), (w * 2, h)];
    }
    let bpp = match fmt {
        f if f == AV_PIX_FMT_GRAY8 => 1,
        f if f == AV_PIX_FMT_GRAY16LE || f == AV_PIX_FMT_GRAY16BE => 2,
        f if f == AV_PIX_FMT_RGB24 || f == AV_PIX_FMT_BGR24 => 3,
        f if f == AV_PIX_FMT_RGBA || f == AV_PIX_FMT_ABGR => 4,
        f if f == AV_PIX_FMT_RGB48LE || f == AV_PIX_FMT_RGB48BE => 6,
        f if f == AV_PIX_FMT_RGBA64LE || f == AV_PIX_FMT_RGBA64BE => 8,
        _ => panic!("no layout for {fmt}"),
    };
    vec![(w * bpp, h)]
}

fn make_frame(c: &Case) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    f.pts = 3;
    f.pkt_duration = 1;
    f.time_base = AVRational::new(1, 1);
    let layout = plane_layout(c.fmt, c.w as usize, c.h as usize);
    let mut pos = 0usize;
    for (p, (row, rows)) in layout.iter().enumerate() {
        let len = row * rows;
        assert!(pos + len <= c.input.len(), "input too small for plane {p}");
        f.linesize[p] = *row as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&c.input[pos..pos + len]));
        pos += len;
    }
    assert_eq!(pos, c.input.len(), "input has trailing bytes");
    f
}

fn check(enc: &mut dyn Encoder, c: &Case, name: &str) {
    check_with(enc, c, name, &c.pkt);
}

fn check_with(enc: &mut dyn Encoder, c: &Case, name: &str, expected: &[u8]) {
    let frame = make_frame(c);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt: AVPacket = enc.receive_packet().unwrap();
    assert_eq!(pkt.data(), expected, "{name}: payload mismatch");
    assert_eq!(pkt.pts, 3, "{name}: pts");
    assert_eq!(pkt.dts, 3, "{name}: dts");
    assert_eq!(pkt.duration, 1, "{name}: duration");
    assert_eq!(pkt.time_base, AVRational::new(1, 1), "{name}: time_base");
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY, "{name}: KEY");
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

fn dpx_params(c: &Case) -> AVCodecParameters {
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_DPX;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.sample_aspect_ratio = c.sar;
    par.color_trc = c.ctrc;
    par.color_primaries = c.cpri;
    par.bits_per_raw_sample = c.bprs;
    par
}

fn run_dpx(dir: &str, name: &str) {
    let c = load(dir, name);
    let mut enc = DpxEncoder::new();
    enc.open(&dpx_params(&c)).unwrap();
    check(&mut enc, &c, name);
}

fn run_jls(dir: &str, name: &str) {
    let c = load(dir, name);
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_JPEGLS;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let mut enc = JpeglsEncoder::new();
    enc.set_pred(c.pred).unwrap();
    enc.open(&par).unwrap();
    check(&mut enc, &c, name);
}

macro_rules! dpx_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_dpx("dpx_enc", $name);
        }
    };
}

macro_rules! jls_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_jls("jpegls_enc", $name);
        }
    };
}

// DPX 64x48 ----------------------------------------------------------------
dpx_case!(dpx_64x48_gray, "dpx_64x48_gray");
dpx_case!(dpx_64x48_rgb24, "dpx_64x48_rgb24");
dpx_case!(dpx_64x48_rgba, "dpx_64x48_rgba");
dpx_case!(dpx_64x48_abgr, "dpx_64x48_abgr");
dpx_case!(dpx_64x48_gray16le, "dpx_64x48_gray16le");
dpx_case!(dpx_64x48_gray16be, "dpx_64x48_gray16be");
dpx_case!(dpx_64x48_rgb48le, "dpx_64x48_rgb48le");
dpx_case!(dpx_64x48_rgb48be, "dpx_64x48_rgb48be");
dpx_case!(dpx_64x48_rgba64le, "dpx_64x48_rgba64le");
dpx_case!(dpx_64x48_rgba64be, "dpx_64x48_rgba64be");
dpx_case!(dpx_64x48_gbrp10le, "dpx_64x48_gbrp10le");
dpx_case!(dpx_64x48_gbrp10be, "dpx_64x48_gbrp10be");
dpx_case!(dpx_64x48_gbrp12le, "dpx_64x48_gbrp12le");
dpx_case!(dpx_64x48_gbrp12be, "dpx_64x48_gbrp12be");

// DPX 37x23 (odd stride/alignment) ----------------------------------------
dpx_case!(dpx_37x23_gray_odd, "dpx_37x23_gray_odd");
dpx_case!(dpx_37x23_rgb24_odd, "dpx_37x23_rgb24_odd");
dpx_case!(dpx_37x23_rgba_odd, "dpx_37x23_rgba_odd");
dpx_case!(dpx_37x23_abgr_odd, "dpx_37x23_abgr_odd");
dpx_case!(dpx_37x23_gray16le_odd, "dpx_37x23_gray16le_odd");
dpx_case!(dpx_37x23_gray16be_odd, "dpx_37x23_gray16be_odd");
dpx_case!(dpx_37x23_rgb48le_odd, "dpx_37x23_rgb48le_odd");
dpx_case!(dpx_37x23_rgb48be_odd, "dpx_37x23_rgb48be_odd");
dpx_case!(dpx_37x23_rgba64le_odd, "dpx_37x23_rgba64le_odd");
dpx_case!(dpx_37x23_rgba64be_odd, "dpx_37x23_rgba64be_odd");
dpx_case!(dpx_37x23_gbrp10le_odd, "dpx_37x23_gbrp10le_odd");
dpx_case!(dpx_37x23_gbrp10be_odd, "dpx_37x23_gbrp10be_odd");
dpx_case!(dpx_37x23_gbrp12le_odd, "dpx_37x23_gbrp12le_odd");
dpx_case!(dpx_37x23_gbrp12be_odd, "dpx_37x23_gbrp12be_odd");

// DPX tiny frames ----------------------------------------------------------
dpx_case!(dpx_1x1_gray, "dpx_1x1_gray");
dpx_case!(dpx_1x1_rgb24, "dpx_1x1_rgb24");
dpx_case!(dpx_3x1_rgb24, "dpx_3x1_rgb24");
dpx_case!(dpx_1x1_gray16le, "dpx_1x1_gray16le");

// DPX special option paths -------------------------------------------------
dpx_case!(dpx_rgb48le_bits_per_raw_sample_10, "dpx_64x48_rgb48le_bprs10");
dpx_case!(dpx_gray_color_bt709, "dpx_64x48_gray_color_bt709");
dpx_case!(dpx_gray_color_gamma28_pal, "dpx_64x48_gray_color_gamma28_pal");
dpx_case!(dpx_gray_color_smpte170m, "dpx_64x48_gray_color_smpte170m");
dpx_case!(dpx_gray_color_linear, "dpx_64x48_gray_color_linear");

// JPEG-LS ------------------------------------------------------------------
jls_case!(jls_64x48_bgr24, "jls_64x48_bgr24");
jls_case!(jls_64x48_rgb24, "jls_64x48_rgb24");
jls_case!(jls_64x48_gray, "jls_64x48_gray");
jls_case!(jls_64x48_gray16le, "jls_64x48_gray16le");
jls_case!(jls_37x23_bgr24_odd, "jls_37x23_bgr24_odd");
jls_case!(jls_37x23_rgb24_odd, "jls_37x23_rgb24_odd");
jls_case!(jls_37x23_gray_odd, "jls_37x23_gray_odd");
jls_case!(jls_37x23_gray16le_odd, "jls_37x23_gray16le_odd");
jls_case!(jls_gray_pred1, "jls_64x48_gray_pred1");
jls_case!(jls_gray_pred2, "jls_64x48_gray_pred2");
jls_case!(jls_rgb24_pred1, "jls_64x48_rgb24_pred1");
jls_case!(jls_rgb24_pred2, "jls_64x48_rgb24_pred2");
jls_case!(jls_gray16le_pred1, "jls_64x48_gray16le_pred1");
jls_case!(jls_gray16le_pred2, "jls_64x48_gray16le_pred2");
jls_case!(jls_1x1_gray, "jls_1x1_gray");
jls_case!(jls_1x1_rgb24, "jls_1x1_rgb24");
jls_case!(jls_3x1_rgb24, "jls_3x1_rgb24");
jls_case!(jls_1x1_gray16le, "jls_1x1_gray16le");

// Option / header details --------------------------------------------------

#[test]
fn dpx_bitexact_leaves_creator_zeroed() {
    // AV_CODEC_FLAG_BITEXACT skips the LIBAVCODEC_IDENT memcpy at offset 160.
    let c = load("dpx_enc", "dpx_64x48_gray");
    let mut enc = DpxEncoder::new();
    enc.bitexact = true;
    enc.open(&dpx_params(&c)).unwrap();
    let mut expected = c.pkt.clone();
    expected[160..260].fill(0);
    check_with(&mut enc, &c, "dpx_bitexact", &expected);
}

#[test]
fn dpx_writes_sample_aspect_ratio() {
    // Offsets 1628/1632 carry avctx->sample_aspect_ratio (LE header here).
    let c = load("dpx_enc", "dpx_64x48_gray");
    let mut p = dpx_params(&c);
    p.sample_aspect_ratio = AVRational::new(4, 3);
    let mut enc = DpxEncoder::new();
    enc.open(&p).unwrap();
    let mut expected = c.pkt.clone();
    expected[1628..1632].copy_from_slice(&4u32.to_le_bytes());
    expected[1632..1636].copy_from_slice(&3u32.to_le_bytes());
    check_with(&mut enc, &c, "dpx_sar", &expected);
}

#[test]
fn dpx_honors_linesize_padding() {
    // Same packed frame stored with a wider stride and garbage padding: the
    // encoder must read exactly the nominal row bytes (both the
    // av_image_copy_to_buffer path and the odd-width memcpy+pad path).
    for name in ["dpx_64x48_rgb24", "dpx_37x23_rgb24_odd"] {
        let c = load("dpx_enc", name);
        let mut enc = DpxEncoder::new();
        enc.open(&dpx_params(&c)).unwrap();

        let row = c.w as usize * 3;
        let stride = row + 8;
        let mut buf = vec![0xAAu8; stride * c.h as usize];
        for y in 0..c.h as usize {
            buf[y * stride..y * stride + row].copy_from_slice(&c.input[y * row..(y + 1) * row]);
        }
        let mut f = AVFrame::new();
        f.format = c.fmt;
        f.width = c.w;
        f.height = c.h;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data(), &c.pkt[..], "{name}: padded-stride payload");
    }
}

#[test]
fn jls_honors_linesize_padding() {
    let c = load("jpegls_enc", "jls_64x48_gray");
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_JPEGLS;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let mut enc = JpeglsEncoder::new();
    enc.open(&par).unwrap();

    let row = c.w as usize;
    let stride = row + 16;
    let mut buf = vec![0xAAu8; stride * c.h as usize];
    for y in 0..c.h as usize {
        buf[y * stride..y * stride + row].copy_from_slice(&c.input[y * row..(y + 1) * row]);
    }
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    f.linesize[0] = stride as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&buf));
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data(), &c.pkt[..]);
}

// Reject paths -------------------------------------------------------------

fn par(w: i32, h: i32, fmt: i32, codec: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::default();
    p.width = w;
    p.height = h;
    p.format = fmt;
    p.codec_id = codec;
    p
}

#[test]
fn dpx_rejects_unsupported() {
    assert_eq!(
        DpxEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_YUV420P, AV_CODEC_ID_DPX))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    assert_eq!(
        DpxEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_PAL8, AV_CODEC_ID_DPX))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    assert_eq!(
        DpxEncoder::new()
            .open(&par(0, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_DPX))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    assert_eq!(
        DpxEncoder::new()
            .open(&par(64, 0, AV_PIX_FMT_GRAY8, AV_CODEC_ID_DPX))
            .unwrap_err(),
        AVERROR_EINVAL
    );
}

#[test]
fn dpx_rejects_bad_bits_per_raw_sample_for_rgb48() {
    let mut p = par(64, 48, AV_PIX_FMT_RGB48LE, AV_CODEC_ID_DPX);
    p.bits_per_raw_sample = 12;
    assert_eq!(DpxEncoder::new().open(&p).unwrap_err(), AVERROR_EINVAL);
    p.bits_per_raw_sample = 10;
    assert!(DpxEncoder::new().open(&p).is_ok());
    p.bits_per_raw_sample = 16;
    assert!(DpxEncoder::new().open(&p).is_ok());
    // Other formats ignore bits_per_raw_sample.
    let mut p = par(64, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_DPX);
    p.bits_per_raw_sample = 12;
    assert!(DpxEncoder::new().open(&p).is_ok());
}

#[test]
fn jls_rejects_unsupported() {
    assert_eq!(
        JpeglsEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_RGBA, AV_CODEC_ID_JPEGLS))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    assert_eq!(
        JpeglsEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_PAL8, AV_CODEC_ID_JPEGLS))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    assert_eq!(
        JpeglsEncoder::new()
            .open(&par(0, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_JPEGLS))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    // Dimensions exceeding 65535x65535.
    assert_eq!(
        JpeglsEncoder::new()
            .open(&par(65536, 1, AV_PIX_FMT_GRAY8, AV_CODEC_ID_JPEGLS))
            .unwrap_err(),
        AVERROR_EINVAL
    );
    // PutBit-API range guard.
    assert_eq!(
        JpeglsEncoder::new()
            .open(&par(65535, 65535, AV_PIX_FMT_GRAY8, AV_CODEC_ID_JPEGLS))
            .unwrap_err(),
        AVERROR_ERANGE
    );
}

#[test]
fn jls_rejects_bad_pred() {
    assert_eq!(JpeglsEncoder::new().set_pred(-1).unwrap_err(), AVERROR_EINVAL);
    assert_eq!(JpeglsEncoder::new().set_pred(3).unwrap_err(), AVERROR_EINVAL);
    let mut enc = JpeglsEncoder::new();
    enc.set_pred(0).unwrap();
    enc.set_pred(1).unwrap();
    enc.set_pred(2).unwrap();
}

#[test]
fn encoders_reject_unopened_send() {
    let f = AVFrame::new();
    assert_eq!(
        DpxEncoder::new().send_frame(Some(&f)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        JpeglsEncoder::new().send_frame(Some(&f)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn encoders_reject_mismatched_frame() {
    let mut dpx = DpxEncoder::new();
    dpx.open(&par(64, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_DPX))
        .unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGB24;
    f.width = 64;
    f.height = 48;
    assert_eq!(dpx.send_frame(Some(&f)).unwrap_err(), AVERROR_EINVAL);

    let mut jls = JpeglsEncoder::new();
    jls.open(&par(64, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_JPEGLS))
        .unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GRAY8;
    f.width = 63;
    f.height = 48;
    assert_eq!(jls.send_frame(Some(&f)).unwrap_err(), AVERROR_EINVAL);
}
