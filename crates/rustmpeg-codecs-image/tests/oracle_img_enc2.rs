//! Standalone oracle tests for the PNM/PAM/QOI/LJPEG encoders.
//!
//! Inputs are raw frames in the encoders' accepted pixel formats and the
//! references are the packets produced by system FFmpeg 9.1. Even fixtures
//! come from `testsrc2=64x48`; odd fixtures are fed through the rawvideo
//! demuxer. Asserted: full packet bytes/size, pts/dts/duration/time_base and
//! the KEY flag, plus reject paths. No ffmpeg at test time.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_LJPEG, AV_CODEC_ID_PAM, AV_CODEC_ID_PBM, AV_CODEC_ID_PFM, AV_CODEC_ID_PGM,
    AV_CODEC_ID_PGMYUV, AV_CODEC_ID_PHM, AV_CODEC_ID_PPM, AV_CODEC_ID_QOI,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::ljpeg::LjpegEncoder;
use rustmpeg_codecs_image::pnm::{PamEncoder, PnmEncoder};
use rustmpeg_codecs_image::qoi::QoiEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    pkt_flag, AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA,
};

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
    trc: i32,
    pred: i32,
    strict: Option<i32>,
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
        trc: 2,
        pred: 1,
        strict: None,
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
            "trc" => c.trc = v.parse().unwrap(),
            "pred" => c.pred = v.parse().unwrap(),
            "strict" => c.strict = Some(v.parse().unwrap()),
            "sar" => {
                let (n, d) = v.split_once('/').unwrap();
                c.sar = AVRational::new(n.parse().unwrap(), d.parse().unwrap());
            }
            _ => {}
        }
    }
    c
}

// Formats not exported as constants by rustmpeg-util::pixfmt.
const AV_PIX_FMT_GBRPF32BE: i32 = 174;
const AV_PIX_FMT_GBRPF32LE: i32 = 175;
const AV_PIX_FMT_GRAYF32BE: i32 = 182;
const AV_PIX_FMT_GRAYF32LE: i32 = 183;
const AV_PIX_FMT_YUV420P16BE: i32 = 46;
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_BGR0: i32 = 121;
const AV_PIX_FMT_YA8: i32 = 56;
const AV_PIX_FMT_YA16BE: i32 = 109;
const AV_PIX_FMT_RGBA64BE: i32 = 104;

/// Packed plane layout `(row bytes, rows)` of a raw fixture frame.
fn plane_layout(fmt: i32, w: usize, h: usize) -> Vec<(usize, usize)> {
    let cw = (w + 1) / 2;
    let ch = (h + 1) / 2;
    if fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P {
        vec![(w, h), (cw, ch), (cw, ch)]
    } else if fmt == AV_PIX_FMT_YUV422P || fmt == AV_PIX_FMT_YUVJ422P {
        vec![(w, h), (cw, h), (cw, h)]
    } else if fmt == AV_PIX_FMT_YUV444P || fmt == AV_PIX_FMT_YUVJ444P {
        vec![(w, h), (w, h), (w, h)]
    } else if fmt == AV_PIX_FMT_YUV420P16BE {
        vec![(w * 2, h), (cw * 2, ch), (cw * 2, ch)]
    } else if fmt == AV_PIX_FMT_GBRPF32BE || fmt == AV_PIX_FMT_GBRPF32LE {
        vec![(w * 4, h), (w * 4, h), (w * 4, h)]
    } else if fmt == AV_PIX_FMT_GRAYF32BE || fmt == AV_PIX_FMT_GRAYF32LE {
        vec![(w * 4, h)]
    } else {
        let bpp = match fmt {
            f if f == AV_PIX_FMT_MONOWHITE || f == AV_PIX_FMT_MONOBLACK => {
                return vec![((w + 7) / 8, h)]
            }
            f if f == AV_PIX_FMT_GRAY8 => 1,
            f if f == AV_PIX_FMT_GRAY16BE => 2,
            f if f == AV_PIX_FMT_RGB24 || f == AV_PIX_FMT_BGR24 => 3,
            f if f == AV_PIX_FMT_RGBA || f == AV_PIX_FMT_BGRA || f == AV_PIX_FMT_BGR0 => 4,
            f if f == AV_PIX_FMT_RGB48BE => 6,
            f if f == AV_PIX_FMT_RGBA64BE => 8,
            f if f == AV_PIX_FMT_YA8 => 2,
            f if f == AV_PIX_FMT_YA16BE => 4,
            _ => panic!("no layout for {fmt}"),
        };
        vec![(w * bpp, h)]
    }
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

fn run_pnm(codec: i32, dir: &str, name: &str) {
    let c = load(dir, name);
    let mut par = AVCodecParameters::default();
    par.codec_id = codec;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let mut enc = PnmEncoder::new(codec);
    enc.open(&par).unwrap();
    check(&mut enc, &c, name);
}

fn run_pam(dir: &str, name: &str) {
    let c = load(dir, name);
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_PAM;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let mut enc = PamEncoder::new();
    enc.open(&par).unwrap();
    check(&mut enc, &c, name);
}

fn run_qoi(dir: &str, name: &str) {
    let c = load(dir, name);
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_QOI;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.color_trc = c.trc;
    let mut enc = QoiEncoder::new();
    enc.open(&par).unwrap();
    check(&mut enc, &c, name);
}

fn run_ljpeg(dir: &str, name: &str) {
    let c = load(dir, name);
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_LJPEG;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.sample_aspect_ratio = c.sar;
    let mut enc = LjpegEncoder::new();
    enc.set_pred(c.pred).unwrap();
    if let Some(s) = c.strict {
        enc.set_strict_std_compliance(s);
    }
    enc.open(&par).unwrap();
    check(&mut enc, &c, name);
}

macro_rules! pnm_case {
    ($fn:ident, $codec:expr, $dir:literal, $name:literal) => {
        #[test]
        fn $fn() {
            run_pnm($codec, $dir, $name);
        }
    };
}

macro_rules! pam_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_pam("pam_enc", $name);
        }
    };
}

macro_rules! qoi_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_qoi("qoi_enc", $name);
        }
    };
}

macro_rules! ljpeg_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_ljpeg("ljpeg_enc", $name);
        }
    };
}

// PNM family
pnm_case!(pgm_gray8, AV_CODEC_ID_PGM, "pgm_enc", "pgm_gray8");
pnm_case!(pgm_gray16be, AV_CODEC_ID_PGM, "pgm_enc", "pgm_gray16be");
pnm_case!(
    pgmyuv_yuv420p,
    AV_CODEC_ID_PGMYUV,
    "pgmyuv_enc",
    "pgmyuv_yuv420p"
);
pnm_case!(
    pgmyuv_yuv420p16be,
    AV_CODEC_ID_PGMYUV,
    "pgmyuv_enc",
    "pgmyuv_yuv420p16be"
);
pnm_case!(ppm_rgb24, AV_CODEC_ID_PPM, "ppm_enc", "ppm_rgb24");
pnm_case!(ppm_rgb48be, AV_CODEC_ID_PPM, "ppm_enc", "ppm_rgb48be");
pnm_case!(pbm_monow, AV_CODEC_ID_PBM, "pbm_enc", "pbm_monow");
pnm_case!(pfm_gbrpf32le, AV_CODEC_ID_PFM, "pfm_enc", "pfm_gbrpf32le");
pnm_case!(pfm_grayf32le, AV_CODEC_ID_PFM, "pfm_enc", "pfm_grayf32le");
pnm_case!(pfm_gbrpf32be, AV_CODEC_ID_PFM, "pfm_enc", "pfm_gbrpf32be");
pnm_case!(pfm_grayf32be, AV_CODEC_ID_PFM, "pfm_enc", "pfm_grayf32be");
pnm_case!(phm_gbrpf32le, AV_CODEC_ID_PHM, "phm_enc", "phm_gbrpf32le");
pnm_case!(phm_grayf32le, AV_CODEC_ID_PHM, "phm_enc", "phm_grayf32le");

// PNM family, odd 37x23
pnm_case!(pgm_gray8_odd, AV_CODEC_ID_PGM, "pgm_enc", "pgm_gray8_odd");
pnm_case!(ppm_rgb24_odd, AV_CODEC_ID_PPM, "ppm_enc", "ppm_rgb24_odd");
pnm_case!(pbm_monow_odd, AV_CODEC_ID_PBM, "pbm_enc", "pbm_monow_odd");
pnm_case!(
    pfm_grayf32le_odd,
    AV_CODEC_ID_PFM,
    "pfm_enc",
    "pfm_grayf32le_odd"
);
pnm_case!(
    pfm_gbrpf32le_odd,
    AV_CODEC_ID_PFM,
    "pfm_enc",
    "pfm_gbrpf32le_odd"
);
pnm_case!(
    phm_grayf32le_odd,
    AV_CODEC_ID_PHM,
    "phm_enc",
    "phm_grayf32le_odd"
);
pnm_case!(
    pgmyuv_yuv420p16be_odd,
    AV_CODEC_ID_PGMYUV,
    "pgmyuv_enc",
    "pgmyuv_yuv420p16be_odd"
);

// PAM
pam_case!(pam_rgb24, "pam_rgb24");
pam_case!(pam_rgba, "pam_rgba");
pam_case!(pam_rgb48be, "pam_rgb48be");
pam_case!(pam_rgba64be, "pam_rgba64be");
pam_case!(pam_gray8, "pam_gray8");
pam_case!(pam_gray8a, "pam_gray8a");
pam_case!(pam_gray16be, "pam_gray16be");
pam_case!(pam_ya16be, "pam_ya16be");
pam_case!(pam_monob, "pam_monob");
pam_case!(pam_rgb24_odd, "pam_rgb24_odd");
pam_case!(pam_monob_odd, "pam_monob_odd");
pam_case!(pam_ya8_odd, "pam_ya8_odd");

// QOI
qoi_case!(qoi_rgb24, "qoi_rgb24");
qoi_case!(qoi_rgba, "qoi_rgba");
qoi_case!(qoi_rgb24_odd, "qoi_rgb24_odd");
qoi_case!(qoi_rgba_odd, "qoi_rgba_odd");
qoi_case!(qoi_rgba_solid, "qoi_rgba_solid");
qoi_case!(qoi_rgb24_pattern, "qoi_rgb24_pattern");

// LJPEG
ljpeg_case!(lj_bgr24, "lj_bgr24");
ljpeg_case!(lj_bgra, "lj_bgra");
ljpeg_case!(lj_bgr0, "lj_bgr0");
ljpeg_case!(lj_yuvj420p, "lj_yuvj420p");
ljpeg_case!(lj_yuvj444p, "lj_yuvj444p");
ljpeg_case!(lj_yuvj422p, "lj_yuvj422p");
ljpeg_case!(lj_yuv420p, "lj_yuv420p");
ljpeg_case!(lj_yuv444p, "lj_yuv444p");
ljpeg_case!(lj_yuv422p, "lj_yuv422p");
ljpeg_case!(lj_bgr24_odd, "lj_bgr24_odd");
ljpeg_case!(lj_bgra_odd, "lj_bgra_odd");
ljpeg_case!(lj_bgr0_odd, "lj_bgr0_odd");
ljpeg_case!(lj_bgr24_pred2, "lj_bgr24_pred2");
ljpeg_case!(lj_bgr24_pred3, "lj_bgr24_pred3");
ljpeg_case!(lj_bgra_pred3, "lj_bgra_pred3");
ljpeg_case!(lj_yuv420p_pred3, "lj_yuv420p_pred3");
ljpeg_case!(lj_yuvj420p_pred2, "lj_yuvj420p_pred2");
ljpeg_case!(lj_bgr24_sar11, "lj_bgr24_sar11");

#[test]
fn qoi_linear_colorspace_byte() {
    // `-color_trc linear` cannot be delivered through the ffmpeg CLI without
    // side effects, so this anchors on the oracle packet and flips only the
    // colorspace byte that qoienc.c derives from avctx->color_trc.
    let c = load("qoi_enc", "qoi_rgb24");
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_QOI;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.color_trc = 8; // AVCOL_TRC_LINEAR
    let mut enc = QoiEncoder::new();
    enc.open(&par).unwrap();
    let frame = make_frame(&c);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    let mut expected = c.pkt.clone();
    expected[13] = 1;
    assert_eq!(pkt.data(), &expected[..]);
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[test]
fn qoi_honors_linesize_padding() {
    // Same packed frame, but stored with a 128-byte stride and garbage padding:
    // the encoder must read exactly width*3 bytes per row.
    let c = load("qoi_enc", "qoi_rgb24_odd");
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_QOI;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    let mut enc = QoiEncoder::new();
    enc.open(&par).unwrap();

    let row = c.w as usize * 3;
    let stride = 128usize;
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

#[test]
fn ljpeg_color_range_jpeg_drops_cs_comment() {
    // With AVCOL_RANGE_JPEG the `CS=ITU601` COM segment is omitted; every
    // other byte is the oracle yuv420p packet.
    let c = load("ljpeg_enc", "lj_yuv420p");
    let cs: &[u8] = b"\xff\xfe\x00\x0cCS=ITU601\x00";
    let pos = find_sub(&c.pkt, cs).expect("CS comment in oracle packet");
    let mut expected = c.pkt.clone();
    expected.drain(pos..pos + cs.len());

    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_LJPEG;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.sample_aspect_ratio = c.sar;
    par.color_range = 2; // AVCOL_RANGE_JPEG
    let mut enc = LjpegEncoder::new();
    enc.open(&par).unwrap();
    check_with(&mut enc, &c, "ljpeg_range_jpeg", &expected);
}

#[test]
fn ljpeg_color_range_mpeg_adds_cs_comment() {
    // AVCOL_RANGE_MPEG forces the `CS=ITU601` COM segment even for YUVJ.
    let c = load("ljpeg_enc", "lj_yuvj420p");
    let lavc_com: &[u8] = b"\xff\xfe\x00\x10Lavc63.24.100\x00";
    let cs: &[u8] = b"\xff\xfe\x00\x0cCS=ITU601\x00";
    let pos = find_sub(&c.pkt, lavc_com).expect("Lavc comment") + lavc_com.len();
    let mut expected = c.pkt.clone();
    for (i, b) in cs.iter().enumerate() {
        expected.insert(pos + i, *b);
    }

    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_LJPEG;
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.sample_aspect_ratio = c.sar;
    par.color_range = 1; // AVCOL_RANGE_MPEG
    let mut enc = LjpegEncoder::new();
    enc.set_strict_std_compliance(-1);
    enc.open(&par).unwrap();
    check_with(&mut enc, &c, "ljpeg_range_mpeg", &expected);
}

#[test]
fn ljpeg_odd_yuv_is_rejected_instead_of_reading_padding() {
    // Upstream reads one row/column past the frame for odd YUV dimensions
    // (mb loops round up); the safe port reports INVALIDDATA instead of
    // touching uninitialized padding.
    let mut par = AVCodecParameters::default();
    par.codec_id = AV_CODEC_ID_LJPEG;
    par.width = 37;
    par.height = 23;
    par.format = AV_PIX_FMT_YUV420P;
    par.color_range = 2;
    let mut enc = LjpegEncoder::new();
    enc.open(&par).unwrap();
    let cw = 19usize;
    let ch = 12usize;
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 37;
    f.height = 23;
    f.linesize[0] = 37;
    f.linesize[1] = cw as i32;
    f.linesize[2] = cw as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&vec![0u8; 37 * 23]));
    f.buf[1] = Some(AVBuffer::from_bytes(&vec![0u8; cw * ch]));
    f.buf[2] = Some(AVBuffer::from_bytes(&vec![0u8; cw * ch]));
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);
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
fn pnm_rejects_foreign_pix_fmt() {
    assert_eq!(
        PnmEncoder::new(AV_CODEC_ID_PGM)
            .open(&par(64, 48, AV_PIX_FMT_RGB24, AV_CODEC_ID_PGM))
            .unwrap_err(),
        -22
    );
    assert_eq!(
        PnmEncoder::new(AV_CODEC_ID_PPM)
            .open(&par(64, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_PPM))
            .unwrap_err(),
        -22
    );
    // No PNM encoder takes a palette format.
    assert_eq!(
        PnmEncoder::new(AV_CODEC_ID_PPM)
            .open(&par(64, 48, AV_PIX_FMT_PAL8, AV_CODEC_ID_PPM))
            .unwrap_err(),
        -22
    );
    // PHM registers only the native-endian float formats.
    let be = if cfg!(target_endian = "big") { 175 } else { 174 };
    assert_eq!(
        PnmEncoder::new(AV_CODEC_ID_PHM)
            .open(&par(64, 48, be, AV_CODEC_ID_PHM))
            .unwrap_err(),
        -22
    );
}

#[test]
fn pnm_rejects_nonpositive_dims() {
    assert_eq!(
        PnmEncoder::new(AV_CODEC_ID_PGM)
            .open(&par(0, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_PGM))
            .unwrap_err(),
        -22
    );
}

#[test]
fn pgmyuv_rejects_odd_dims_at_encode_time() {
    let mut p = par(37, 23, AV_PIX_FMT_YUV420P, AV_CODEC_ID_PGMYUV);
    p.format = AV_PIX_FMT_YUV420P;
    let mut enc = PnmEncoder::new(AV_CODEC_ID_PGMYUV);
    enc.open(&p).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 37;
    f.height = 23;
    f.linesize[0] = 37;
    f.linesize[1] = 19;
    f.linesize[2] = 19;
    f.buf[0] = Some(AVBuffer::from_bytes(&vec![0u8; 37 * 23]));
    f.buf[1] = Some(AVBuffer::from_bytes(&vec![0u8; 19 * 12]));
    f.buf[2] = Some(AVBuffer::from_bytes(&vec![0u8; 19 * 12]));
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), -22);
}

#[test]
fn pam_rejects_unsupported() {
    assert_eq!(
        PamEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_BGR24, AV_CODEC_ID_PAM))
            .unwrap_err(),
        -22
    );
    assert_eq!(
        PamEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_PAL8, AV_CODEC_ID_PAM))
            .unwrap_err(),
        -22
    );
}

#[test]
fn qoi_rejects_unsupported() {
    assert_eq!(
        QoiEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_GRAY8, AV_CODEC_ID_QOI))
            .unwrap_err(),
        -22
    );
}

#[test]
fn ljpeg_rejects_unsupported() {
    assert_eq!(
        LjpegEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_RGB24, AV_CODEC_ID_LJPEG))
            .unwrap_err(),
        -22
    );
    assert_eq!(
        LjpegEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_PAL8, AV_CODEC_ID_LJPEG))
            .unwrap_err(),
        -22
    );
}

#[test]
fn ljpeg_rejects_non_full_range_yuv_by_default() {
    // avctx->strict_std_compliance defaults to normal (0), color_range to
    // unspecified: YUV420P is refused (matches FFmpeg without -strict).
    assert_eq!(
        LjpegEncoder::new()
            .open(&par(64, 48, AV_PIX_FMT_YUV420P, AV_CODEC_ID_LJPEG))
            .unwrap_err(),
        -22
    );
    // JPEG range is accepted.
    let mut p = par(64, 48, AV_PIX_FMT_YUV420P, AV_CODEC_ID_LJPEG);
    p.color_range = 2;
    assert!(LjpegEncoder::new().open(&p).is_ok());
    // ... and so is -strict unofficial.
    let p = par(64, 48, AV_PIX_FMT_YUV420P, AV_CODEC_ID_LJPEG);
    let mut enc = LjpegEncoder::new();
    enc.set_strict_std_compliance(-1);
    assert!(enc.open(&p).is_ok());
}

#[test]
fn ljpeg_rejects_bad_pred() {
    assert_eq!(LjpegEncoder::new().set_pred(0).unwrap_err(), -22);
    assert_eq!(LjpegEncoder::new().set_pred(4).unwrap_err(), -22);
}

#[test]
fn encoders_reject_unopened_send() {
    let f = AVFrame::new();
    assert_eq!(
        PnmEncoder::new(AV_CODEC_ID_PGM)
            .send_frame(Some(&f))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        PamEncoder::new().send_frame(Some(&f)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        QoiEncoder::new().send_frame(Some(&f)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        LjpegEncoder::new().send_frame(Some(&f)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}
