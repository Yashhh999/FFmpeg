//! Standalone oracle tests for the small image encoders: sunrast, xbm, xface.
//!
//! Every fixture in `tests/img_small/` was produced with system ffmpeg 9.1.
//! The raw input frames (`-f rawvideo`) are the exact bytes fed back to
//! FFmpeg's encoder, so no pixel-format conversion can hide a difference; the
//! `cmd` lines record the commands that produced the packets.
//!
//! Each case asserts packet payload bytes and size, packet flags
//! (`AV_PKT_FLAG_KEY`, set for intra-only codecs by libavcodec/encode.c) and
//! the pts/dts/duration/time_base carried from the frame. None of these six
//! encoders sets `avctx->extradata`, so there is no extradata to compare.
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_SUNRAST, AV_CODEC_ID_XBM, AV_CODEC_ID_XFACE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::sunrast::SunrastEncoder;
use rustmpeg_codecs_image::xbm::XbmEncoder;
use rustmpeg_codecs_image::xface::XfaceEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, av_pix_fmt_from_name, AVBuffer, AVFrame, AVERROR_EOF};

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

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

struct Case {
    name: String,
    w: usize,
    h: usize,
    pix: i32,
    codec_id: i32,
    rle: Option<bool>,
    input: Vec<Vec<u8>>,
    pkts: Vec<Vec<u8>>,
}

fn load(name: &str) -> Case {
    let path = format!("{}/tests/img_small/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        w: 0,
        h: 0,
        pix: -1,
        codec_id: 0,
        rle: None,
        input: Vec::new(),
        pkts: Vec::new(),
    };
    for line in txt.lines() {
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "pix" => c.pix = av_pix_fmt_from_name(v).unwrap(),
            "codec" => {
                c.codec_id = match v {
                    "sunrast" => AV_CODEC_ID_SUNRAST,
                    "xbm" => AV_CODEC_ID_XBM,
                    "xface" => AV_CODEC_ID_XFACE,
                    other => panic!("{name}: unknown codec {other}"),
                }
            }
            "rle" => c.rle = Some(v == "1"),
            "in" => c.input.push(unhex(v)),
            "pkt" => c.pkts.push(unhex(v)),
            _ => {}
        }
    }
    assert!(!c.input.is_empty(), "{name}: no input");
    assert_eq!(c.input.len(), c.pkts.len(), "{name}: input/packet count");
    c
}

/// Build an `AVFrame` from tight-packed raw bytes (the rawvideo layout).
fn frame_from_raw(pix: i32, w: usize, h: usize, raw: &[u8]) -> AVFrame {
    let desc = av_pix_fmt_desc_get(pix).unwrap();
    let mut f = AVFrame::new();
    f.format = pix;
    f.width = w as i32;
    f.height = h as i32;
    let mut off = 0usize;
    if pix == AV_PIX_FMT_PAL8 {
        let n = w * h;
        f.linesize[0] = w as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..n]));
        f.linesize[1] = 1024;
        f.buf[1] = Some(AVBuffer::from_bytes(&raw[n..n + 1024]));
        off = n + 1024;
    } else if pix == AV_PIX_FMT_MONOWHITE || pix == AV_PIX_FMT_MONOBLACK {
        let stride = (w + 7) / 8;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[off..off + stride * h]));
        off += stride * h;
    } else if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
        for p in 0..8usize {
            if !desc
                .comp
                .iter()
                .take(desc.nb_components as usize)
                .any(|c| c.plane as usize == p)
            {
                continue;
            }
            let shift_w = if p == 1 || p == 2 { desc.log2_chroma_w as usize } else { 0 };
            let shift_h = if p == 1 || p == 2 { desc.log2_chroma_h as usize } else { 0 };
            let stride = (w >> shift_w) * bytes;
            let n = stride * (h >> shift_h);
            f.linesize[p] = stride as i32;
            f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + n]));
            off += n;
        }
    } else {
        let stride = w * desc.max_step[0] as usize;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[off..off + stride * h]));
        off += stride * h;
    }
    assert_eq!(off, raw.len(), "raw input size mismatch");
    f
}

fn check(c: &Case, enc: &mut dyn Encoder) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, c.codec_id);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = c.pix;
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    for (fi, raw) in c.input.iter().enumerate() {
        let mut frame = frame_from_raw(c.pix, c.w, c.h, raw);
        frame.pts = fi as i64;
        frame.pkt_duration = 1;
        frame.time_base = rustmpeg_util::AVRational::new(1, 5);
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(
            hex(pkt.data()),
            hex(&c.pkts[fi]),
            "{}: packet {fi} mismatch (ours {} bytes, ref {} bytes)",
            c.name,
            pkt.data().len(),
            c.pkts[fi].len()
        );
        assert_eq!(pkt.data().len(), c.pkts[fi].len(), "{}: packet size", c.name);
        assert_eq!(
            pkt.flags,
            rustmpeg_util::pkt_flag::KEY,
            "{}: packet flags",
            c.name
        );
        assert_eq!(pkt.pts, fi as i64, "{}: pts", c.name);
        assert_eq!(pkt.dts, fi as i64, "{}: dts", c.name);
        assert_eq!(pkt.duration, 1, "{}: duration", c.name);
        assert_eq!(pkt.time_base, rustmpeg_util::AVRational::new(1, 5));
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn sunrast_gray8_rle() {
    let c = load("sunrast_gray_rle");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn sunrast_gray8_raw() {
    let c = load("sunrast_gray_raw");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn sunrast_bgr24_rle() {
    let c = load("sunrast_bgr24_rle");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn sunrast_bgr24_raw() {
    let c = load("sunrast_bgr24_raw");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn sunrast_pal8_rle() {
    let c = load("sunrast_pal8_rle");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn sunrast_monow_rle() {
    let c = load("sunrast_monow_rle");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn xbm_monow_64x48() {
    let c = load("xbm_monow_64x48");
    check(&c, &mut XbmEncoder::new());
}

#[test]
fn xbm_monow_37x23() {
    let c = load("xbm_monow_37x23");
    check(&c, &mut XbmEncoder::new());
}

#[test]
fn xbm_monow_700x4_wide_rows() {
    let c = load("xbm_monow_700x4");
    check(&c, &mut XbmEncoder::new());
}

#[test]
fn sunrast_gray8_odd_raw() {
    let c = load("sunrast_gray_odd_raw");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn sunrast_gray8_odd_rle() {
    let c = load("sunrast_gray_odd_rle");
    check(&c, &mut SunrastEncoder::with_rle(c.rle.unwrap()));
}

#[test]
fn xface_monow_48x48() {
    let c = load("xface_monow_48x48");
    check(&c, &mut XfaceEncoder::new());
}
