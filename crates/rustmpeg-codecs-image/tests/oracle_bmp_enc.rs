//! Standalone oracle tests for the BMP encoder (`libavcodec/bmpenc.c`,
//! FFmpeg release/9.1).
//!
//! Fixtures in `tests/bmp_enc/` were produced with system ffmpeg 9.1. Even
//! 64x48 cases follow the documented lavfi pipeline
//! (`testsrc2 -> -pix_fmt <pf> -> bmp`); odd 37x23 cases feed deterministic
//! synthetic bytes through the rawvideo demuxer (testsrc2 rounds odd sizes
//! down to even for yuv420p, which would silently change the geometry).
//! PAL8 raw frames carry the 1024-byte palette plane after the index plane
//! (exactly the frame palette the encoder saw). Each fixture records the
//! command in a `# cmd` comment; `in`/`pal` are the raw frame planes and
//! `pkt` is FFmpeg's raw BMP packet.
//!
//! Per fixture: full packet bytes and size, pts/dts/duration/time_base,
//! `AV_PKT_FLAG_KEY`, BITMAPFILEHEADER/BITMAPINFOHEADER fields, and
//! EAGAIN/EOF send/receive semantics. No ffmpeg binary is needed at test
//! time.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BMP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_codecs_image::bmp::BmpEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, AVRational,
    av_pix_fmt_from_name, pkt_flag,
};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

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

fn le16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}

fn le32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

struct Case {
    w: i32,
    h: i32,
    fmt: i32,
    input: Vec<u8>,
    pal: Vec<u8>,
    pkt: Vec<u8>,
}

fn load(name: &str) -> Case {
    let path = format!("{}/tests/bmp_enc/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        w: 0,
        h: 0,
        fmt: -1,
        input: Vec::new(),
        pal: Vec::new(),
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
            "in" => c.input = unhex(v),
            "pal" => c.pal = unhex(v),
            "pkt" => c.pkt = unhex(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.h > 0 && c.fmt >= 0 && !c.input.is_empty() && !c.pkt.is_empty());
    c
}

fn make_frame(c: &Case) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    f.pts = 3;
    f.pkt_duration = 1;
    f.time_base = AVRational::new(1, 1);
    assert_eq!(c.input.len() % c.h as usize, 0, "tight raw plane");
    f.linesize[0] = (c.input.len() / c.h as usize) as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&c.input));
    if c.fmt == AV_PIX_FMT_PAL8 {
        assert_eq!(c.pal.len(), 1024, "palette fixture");
        f.linesize[1] = 1024;
        f.buf[1] = Some(AVBuffer::from_bytes(&c.pal));
    }
    f
}

fn par(c: &Case) -> AVCodecParameters {
    let mut p = AVCodecParameters::default();
    p.width = c.w;
    p.height = c.h;
    p.format = c.fmt;
    p.codec_id = AV_CODEC_ID_BMP;
    p
}

fn encode(c: &Case) -> AVPacket {
    let mut enc = BmpEncoder::new();
    enc.open(&par(c))
        .unwrap_or_else(|e| panic!("open failed {e}"));
    let frame = make_frame(c);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    pkt
}

/// Header structure per bmpenc.c (independent of the full byte compare).
fn check_header(c: &Case, d: &[u8]) {
    let bit_count: usize = match c.fmt {
        x if x == AV_PIX_FMT_BGRA => 32,
        x if x == AV_PIX_FMT_BGR24 => 24,
        x if x == AV_PIX_FMT_RGB555 || x == AV_PIX_FMT_RGB565 || x == 52 => 16,
        x if x == AV_PIX_FMT_MONOBLACK => 1,
        _ => 8,
    };
    let pal_entries = match c.fmt {
        x if x == AV_PIX_FMT_BGRA || x == AV_PIX_FMT_BGR24 || x == AV_PIX_FMT_RGB555 => 0,
        x if x == AV_PIX_FMT_RGB565 || x == 52 => 3,
        x if x == AV_PIX_FMT_MONOBLACK => 2,
        _ => 256,
    };
    let compression = if c.fmt == AV_PIX_FMT_RGB565 || c.fmt == 52 {
        3 // BMP_BITFIELDS
    } else {
        0 // BMP_RGB
    };
    let row = (c.w as usize * bit_count + 7) / 8;
    let image = c.h as usize * ((row + 3) & !3);

    assert_eq!(&d[0..2], b"BM", "bfType");
    assert_eq!(le32(d, 2), d.len() as u32, "bfSize");
    assert_eq!(le16(d, 6), 0, "bfReserved1");
    assert_eq!(le16(d, 8), 0, "bfReserved2");
    assert_eq!(le32(d, 10) as usize, 54 + pal_entries * 4, "bfOffBits");
    assert_eq!(le32(d, 14), 40, "biSize");
    assert_eq!(le32(d, 18) as i32, c.w, "biWidth");
    assert_eq!(le32(d, 22) as i32, c.h, "biHeight (bottom-up, positive)");
    assert_eq!(le16(d, 26), 1, "biPlanes");
    assert_eq!(le16(d, 28) as usize, bit_count, "biBitCount");
    assert_eq!(le32(d, 30) as usize, compression, "biCompression");
    assert_eq!(le32(d, 34) as usize, image, "biSizeImage");
    assert_eq!(le32(d, 38), 0, "biXPelsPerMeter");
    assert_eq!(le32(d, 42), 0, "biYPelsPerMeter");
    assert_eq!(le32(d, 46), 0, "biClrUsed");
    assert_eq!(le32(d, 50), 0, "biClrImportant");
    assert_eq!(d.len(), 54 + pal_entries * 4 + image, "total size");
}

fn run_case(name: &str) {
    let c = load(name);
    let pkt = encode(&c);
    assert_eq!(
        pkt.data(),
        &c.pkt[..],
        "{name}: payload mismatch (ours {} bytes, ref {} bytes)",
        pkt.data().len(),
        c.pkt.len()
    );
    assert_eq!(pkt.size(), c.pkt.len(), "{name}: packet size");
    check_header(&c, pkt.data());
    assert_eq!(pkt.pts, 3, "{name}: pts");
    assert_eq!(pkt.dts, 3, "{name}: dts");
    assert_eq!(pkt.duration, 1, "{name}: duration");
    assert_eq!(pkt.time_base, AVRational::new(1, 1), "{name}: time_base");
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY, "{name}: KEY flag");
}

macro_rules! bmp_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_case($name);
        }
    };
}

// 64x48, lavfi testsrc2 -> -pix_fmt <pf>
bmp_case!(bmp_enc_bgra, "bmp_64x48_bgra");
bmp_case!(bmp_enc_bgr24, "bmp_64x48_bgr24");
bmp_case!(bmp_enc_rgb565le, "bmp_64x48_rgb565le");
bmp_case!(bmp_enc_rgb555le, "bmp_64x48_rgb555le");
bmp_case!(bmp_enc_rgb444le, "bmp_64x48_rgb444le");
bmp_case!(bmp_enc_rgb8, "bmp_64x48_rgb8");
bmp_case!(bmp_enc_bgr8, "bmp_64x48_bgr8");
bmp_case!(bmp_enc_rgb4_byte, "bmp_64x48_rgb4_byte");
bmp_case!(bmp_enc_bgr4_byte, "bmp_64x48_bgr4_byte");
bmp_case!(bmp_enc_gray8, "bmp_64x48_gray8");
bmp_case!(bmp_enc_pal8, "bmp_64x48_pal8");
bmp_case!(bmp_enc_monob, "bmp_64x48_monob");

// 37x23 (odd: stride padding), synthetic raw bytes through rawvideo
bmp_case!(bmp_enc_odd_bgra, "bmp_37x23_bgra");
bmp_case!(bmp_enc_odd_bgr24, "bmp_37x23_bgr24");
bmp_case!(bmp_enc_odd_rgb565le, "bmp_37x23_rgb565le");
bmp_case!(bmp_enc_odd_rgb555le, "bmp_37x23_rgb555le");
bmp_case!(bmp_enc_odd_rgb444le, "bmp_37x23_rgb444le");
bmp_case!(bmp_enc_odd_rgb8, "bmp_37x23_rgb8");
bmp_case!(bmp_enc_odd_bgr8, "bmp_37x23_bgr8");
bmp_case!(bmp_enc_odd_rgb4_byte, "bmp_37x23_rgb4_byte");
bmp_case!(bmp_enc_odd_bgr4_byte, "bmp_37x23_bgr4_byte");
bmp_case!(bmp_enc_odd_gray8, "bmp_37x23_gray8");
bmp_case!(bmp_enc_odd_pal8, "bmp_37x23_pal8");
bmp_case!(bmp_enc_odd_monob, "bmp_37x23_monob");

#[test]
fn bmp_enc_rejects_formats_outside_codec_pixfmts() {
    // CODEC_PIXFMTS: bgra bgr24 rgb565le rgb555le rgb444le rgb8 bgr8
    // rgb4_byte bgr4_byte gray8 pal8 monob. Everything else is EINVAL.
    let rejected = [
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_RGB24, // BMP encoder only takes bgr24
        AV_PIX_FMT_RGBA,
        AV_PIX_FMT_ARGB,
        AV_PIX_FMT_0RGB,
        AV_PIX_FMT_MONOWHITE, // only monoblack
        121,                  // bgr0
        38,                   // rgb555be
        36,                   // rgb565be
        AV_PIX_FMT_BGR555LE,
        AV_PIX_FMT_GRAY16LE,
    ];
    for fmt in rejected {
        let mut p = AVCodecParameters::default();
        p.width = 16;
        p.height = 16;
        p.format = fmt;
        assert_eq!(
            BmpEncoder::new().open(&p).unwrap_err(),
            AVERROR_EINVAL,
            "fmt {fmt} must be rejected"
        );
    }
}

#[test]
fn bmp_enc_rejects_bad_dimensions() {
    for (w, h) in [(0, 16), (16, 0), (-4, 16), (16, -4)] {
        let mut p = AVCodecParameters::default();
        p.width = w;
        p.height = h;
        p.format = AV_PIX_FMT_BGR24;
        assert_eq!(BmpEncoder::new().open(&p).unwrap_err(), AVERROR_EINVAL);
    }
}

#[test]
fn bmp_enc_pal8_requires_frame_palette() {
    let mut p = AVCodecParameters::default();
    p.width = 4;
    p.height = 2;
    p.format = AV_PIX_FMT_PAL8;
    let mut enc = BmpEncoder::new();
    enc.open(&p).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_PAL8;
    f.width = 4;
    f.height = 2;
    f.linesize[0] = 4;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 8]));
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);
}
