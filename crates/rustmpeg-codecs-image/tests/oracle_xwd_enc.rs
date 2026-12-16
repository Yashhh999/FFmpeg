//! Standalone oracle tests for the XWD encoder (`libavcodec/xwdenc.c`).
//!
//! Inputs are raw frames in the encoder's accepted pixel formats; references
//! are the packets produced by system FFmpeg 9.1 (`-c:v xwd -f rawvideo`).
//! Even fixtures come from `testsrc2`; odd fixtures are synthetic bytes fed
//! through the rawvideo demuxer (avoids swscale dimension rounding).
//! Asserted: full payload bytes/size, pts/dts/duration/time_base and KEY flag.
//! No ffmpeg at test time.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XWD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::xwd::XwdEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_from_name, pkt_flag, AVBuffer, AVFrame, AVERROR_EOF};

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
    pal: Vec<u8>,
    pkt: Vec<u8>,
}

fn load(name: &str) -> Case {
    let path = format!(
        "{}/tests/xwd_enc/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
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
    c
}

// BE packed formats have no exported constants in rustmpeg-util::pixfmt.
const AV_PIX_FMT_RGB565BE: i32 = 36;
const AV_PIX_FMT_RGB555BE: i32 = 38;
const AV_PIX_FMT_BGR565BE: i32 = 40;
const AV_PIX_FMT_BGR555BE: i32 = 42;

fn bytes_per_pixel(fmt: i32) -> usize {
    match fmt {
        AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR | AV_PIX_FMT_BGRA | AV_PIX_FMT_RGBA => 4,
        AV_PIX_FMT_BGR24 | AV_PIX_FMT_RGB24 => 3,
        AV_PIX_FMT_RGB565LE | AV_PIX_FMT_RGB565BE | AV_PIX_FMT_BGR565LE
        | AV_PIX_FMT_BGR565BE | AV_PIX_FMT_RGB555LE | AV_PIX_FMT_RGB555BE
        | AV_PIX_FMT_BGR555LE | AV_PIX_FMT_BGR555BE => 2,
        _ => 1,
    }
}

fn make_frame(c: &Case) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    f.pts = 3;
    f.pkt_duration = 1;
    f.time_base = rustmpeg_util::AVRational::new(1, 1);
    let row = if c.fmt == AV_PIX_FMT_MONOWHITE {
        (c.w as usize + 7) / 8
    } else {
        c.w as usize * bytes_per_pixel(c.fmt)
    };
    assert_eq!(c.input.len(), row * c.h as usize, "raw input size");
    f.linesize[0] = row as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&c.input));
    if c.fmt == AV_PIX_FMT_PAL8 {
        assert_eq!(c.pal.len(), 1024, "palette fixture");
        f.buf[1] = Some(AVBuffer::from_bytes(&c.pal));
    }
    f
}

fn run_case(name: &str) {
    let c = load(name);
    let mut par = AVCodecParameters::default();
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    par.codec_id = AV_CODEC_ID_XWD;
    let mut enc = XwdEncoder::new();
    enc.open(&par).unwrap();
    let frame = make_frame(&c);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data(), &c.pkt[..], "{name}: payload mismatch");
    assert_eq!(pkt.pts, 3);
    assert_eq!(pkt.dts, 3);
    assert_eq!(pkt.duration, 1);
    assert_eq!(pkt.time_base, rustmpeg_util::AVRational::new(1, 1));
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

macro_rules! xwd_case {
    ($fn:ident, $name:literal) => {
        #[test]
        fn $fn() {
            run_case($name);
        }
    };
}

xwd_case!(xwd_bgra, "bgra");
xwd_case!(xwd_rgba, "rgba");
xwd_case!(xwd_argb, "argb");
xwd_case!(xwd_abgr, "abgr");
xwd_case!(xwd_bgr24, "bgr24");
xwd_case!(xwd_rgb24, "rgb24");
xwd_case!(xwd_rgb565le, "rgb565le");
xwd_case!(xwd_rgb565be, "rgb565be");
xwd_case!(xwd_bgr565le, "bgr565le");
xwd_case!(xwd_bgr565be, "bgr565be");
xwd_case!(xwd_rgb555le, "rgb555le");
xwd_case!(xwd_rgb555be, "rgb555be");
xwd_case!(xwd_bgr555le, "bgr555le");
xwd_case!(xwd_bgr555be, "bgr555be");
xwd_case!(xwd_rgb8, "rgb8");
xwd_case!(xwd_bgr8, "bgr8");
xwd_case!(xwd_rgb4_byte, "rgb4_byte");
xwd_case!(xwd_bgr4_byte, "bgr4_byte");
xwd_case!(xwd_pal8, "pal8");
xwd_case!(xwd_gray8, "gray8");
xwd_case!(xwd_gray8_odd, "gray8_odd");
xwd_case!(xwd_monow, "monow");
xwd_case!(xwd_monow_odd, "monow_odd");
xwd_case!(xwd_bgr24_odd, "bgr24_odd");
xwd_case!(xwd_rgb565le_odd, "rgb565le_odd");
xwd_case!(xwd_rgb8_odd, "rgb8_odd");

#[test]
fn xwd_rejects_unknown_format() {
    let mut par = AVCodecParameters::default();
    par.width = 64;
    par.height = 48;
    par.format = AV_PIX_FMT_YUV420P;
    assert!(XwdEncoder::new().open(&par).is_err());
}
