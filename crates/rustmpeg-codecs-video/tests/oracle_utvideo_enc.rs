//! Standalone oracle test for the Ut Video encoder.
//!
//! Fixtures in `tests/utvideo_enc/` were produced with system ffmpeg 9.1
//! (`utvideo` encoder) from the raw frames embedded in the fixture (the
//! `cmd` line records the command). Checks: extradata, codec tag and every
//! packet byte-identical to FFmpeg, then a decode roundtrip through
//! [`UtvideoDecoder`] comparing all planes with the input.
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::utvideo::{UtVideoEncoder, UtvideoDecoder};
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
    #[allow(dead_code)]
    cmd: String,
    w: usize,
    h: usize,
    frames: usize,
    pix: i32,
    pred: i32,
    slices: usize,
    extra: Vec<u8>,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
}

fn load(name: &str) -> Case {
    let path = format!("{}/tests/utvideo_enc/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        cmd: String::new(),
        w: 0,
        h: 0,
        frames: 0,
        pix: -1,
        pred: 0,
        slices: 0,
        extra: Vec::new(),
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
            "frames" => c.frames = v.parse().unwrap(),
            "pix" => c.pix = av_pix_fmt_from_name(v).unwrap(),
            "predn" => c.pred = v.parse().unwrap(),
            "slices" => c.slices = v.parse().unwrap(),
            "cmd" => c.cmd = v.to_string(),
            "extra" => c.extra = unhex(v),
            "in" => c.input = unhex(v),
            "pkt" => c.pkts.push(unhex(v)),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.frames > 0 && !c.pkts.is_empty(), "{name}: bad fixture");
    c
}

fn frame_from_raw(pix: i32, w: usize, h: usize, raw: &[u8]) -> AVFrame {
    let desc = av_pix_fmt_desc_get(pix).unwrap();
    let mut f = AVFrame::new();
    f.format = pix;
    f.width = w as i32;
    f.height = h as i32;
    let mut off = 0usize;
    if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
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

fn compare_decoded(c: &Case, fi: usize, dec: &AVFrame) {
    let desc = av_pix_fmt_desc_get(c.pix).unwrap();
    let frame_bytes = c.input.len() / c.frames;
    let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
    let mut off = 0usize;
    for p in 0..8usize {
        if !desc
            .comp
            .iter()
            .take(desc.nb_components as usize)
            .any(|x| x.plane as usize == p)
        {
            continue;
        }
        let shift_w = if p == 1 || p == 2 { desc.log2_chroma_w as usize } else { 0 };
        let shift_h = if p == 1 || p == 2 { desc.log2_chroma_h as usize } else { 0 };
        let n = (c.w >> shift_w) * (c.h >> shift_h);
        let expect = &raw[off..off + n];
        let got = &dec.plane(p)[..n];
        if got != expect {
            let d = got.iter().zip(expect).position(|(a, b)| a != b).unwrap();
            panic!(
                "{} frame {fi} plane {p} mismatch at {d}: got {:?} expect {:?}",
                c.name,
                &got[d.saturating_sub(4)..(d + 4).min(n)],
                &expect[d.saturating_sub(4)..(d + 4).min(n)]
            );
        }
        off += n;
    }
}

fn check(name: &str) {
    let c = load(name);
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_UTVIDEO);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = c.pix;

    let mut enc = UtVideoEncoder::with_options(c.pred, c.slices);
    enc.open(&par).unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    assert_eq!(hex(enc.extradata()), hex(&c.extra), "{}: extradata", c.name);

    let mut dpar = par.clone();
    dpar.extradata = enc.extradata().to_vec();
    dpar.codec_tag = enc.codec_tag();
    let mut dec = UtvideoDecoder::new();
    dec.open(&dpar)
        .unwrap_or_else(|e| panic!("{}: decoder open failed {e}", c.name));

    let frame_bytes = c.input.len() / c.frames;
    for fi in 0..c.frames {
        let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
        let frame = frame_from_raw(c.pix, c.w, c.h, raw);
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
        dec.send_packet(Some(&pkt)).unwrap();
        let df = dec
            .receive_frame()
            .unwrap_or_else(|e| panic!("{}: decode frame {fi} failed {e}", c.name));
        compare_decoded(&c, fi, &df);
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn utvideo_enc_yuv420p_left() {
    check("u420_left");
}

#[test]
fn utvideo_enc_yuv420p_median() {
    check("u420_median");
}

#[test]
fn utvideo_enc_yuv420p_none() {
    check("u420_none");
}

#[test]
fn utvideo_enc_yuv422p_left() {
    check("u422_left");
}

#[test]
fn utvideo_enc_yuv444p_median() {
    check("u444_median");
}

#[test]
fn utvideo_enc_gbrp_left() {
    check("ugbrp_left");
}

#[test]
fn utvideo_enc_gbrap_median() {
    check("ugbrap_median");
}

#[test]
fn utvideo_enc_yuv420p_slices2() {
    check("u420_slices2");
}

#[test]
fn utvideo_enc_yuv422p_slices3() {
    check("u422_slices3");
}

#[test]
fn utvideo_enc_gbrp_width70() {
    check("ugbrp70");
}
