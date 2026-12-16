//! Standalone oracle tests for the small AVUI / Bitpacked / MSRLE encoders.
//!
//! Every fixture under `tests/avui_enc/`, `tests/bitpacked_enc/` and
//! `tests/msrle_enc/` was produced with system ffmpeg 9.1. Each fixture
//! stores the exact raw input frames fed to FFmpeg's encoder (rawvideo
//! input, no pixel conversion at test time) together with the encoded
//! packets, so payloads are compared byte-identically. The `cmd` lines
//! record the commands that produced the data.
//!
//! Per packet we assert: payload bytes, payload size, `AV_PKT_FLAG_KEY`
//! (`AV_PKT_FLAG_KEY` is set generically by encode.c for the intra-only
//! descriptors of AVUI/Bitpacked, while MSRLE sets it only when its
//! delta encoder produced a complete keyframe), the `pts`/`dts`/
//! `duration`/`time_base` fields, and for MSRLE the `AV_PKT_DATA_PALETTE`
//! side data. AVUI additionally compares the 144-byte extradata built by
//! `avui_encode_init`.
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AVUI, AV_CODEC_ID_BITPACKED, AV_CODEC_ID_MSRLE, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_video::avui_enc::AvuiEncoder;
use rustmpeg_codecs_video::bitpacked_enc::BitpackedEncoder;
use rustmpeg_codecs_video::msrle_enc::{MsrleEncoder, AV_PKT_DATA_PALETTE, AVPALETTE_SIZE};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV422P10LE};
use rustmpeg_util::{pkt_flag, AVBuffer, AVFrame, AVRational, AVERROR_EOF};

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

fn read_fixture(dir: &str, name: &str) -> Vec<(String, String)> {
    let path = format!(
        "{}/tests/{dir}/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    txt.lines()
        .map(|line| {
            let mut it = line.splitn(2, ' ');
            let k = it.next().unwrap().to_string();
            let v = it.next().unwrap_or("").to_string();
            (k, v)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// AVUI
// ---------------------------------------------------------------------------

struct AvuiCase {
    name: String,
    w: usize,
    h: usize,
    field_order: i32,
    extra: Vec<u8>,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
    flags: Vec<i32>,
    #[allow(dead_code)]
    cmds: Vec<String>,
}

fn load_avui(name: &str) -> AvuiCase {
    let mut c = AvuiCase {
        name: name.to_string(),
        w: 0,
        h: 0,
        field_order: 0,
        extra: Vec::new(),
        input: Vec::new(),
        pkts: Vec::new(),
        flags: Vec::new(),
        cmds: Vec::new(),
    };
    for (k, v) in read_fixture("avui_enc", name) {
        match k.as_str() {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "field_order" => c.field_order = v.parse().unwrap(),
            "extra" => c.extra = unhex(&v),
            "in" => c.input = unhex(&v),
            "pkt" => c.pkts.push(unhex(&v)),
            "flags" => c.flags.push(v.parse().unwrap()),
            k if k.starts_with("cmd") => c.cmds.push(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && !c.input.is_empty() && !c.pkts.is_empty(), "{name}: bad fixture");
    assert_eq!(c.pkts.len(), 1, "{name}: single packet expected");
    assert_eq!(c.pkts.len(), c.flags.len(), "{name}: pkt/flags");
    c
}

/// UYVY422 frame with `stride` bytes per row (`w*2` = tight).
fn uyvy_frame(w: usize, h: usize, stride: usize, raw: &[u8]) -> AVFrame {
    assert!(stride >= w * 2);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_UYVY422;
    f.width = w as i32;
    f.height = h as i32;
    f.linesize[0] = stride as i32;
    if stride == w * 2 {
        f.buf[0] = Some(AVBuffer::from_bytes(raw));
    } else {
        let mut padded = Vec::with_capacity(stride * h);
        for y in 0..h {
            padded.extend_from_slice(&raw[y * w * 2..(y + 1) * w * 2]);
            padded.resize((y + 1) * stride, 0xA5);
        }
        f.buf[0] = Some(AVBuffer::from_bytes(&padded));
    }
    f
}

fn check_avui(name: &str, frame_stride: usize) {
    let c = load_avui(name);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVUI);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = AV_PIX_FMT_UYVY422;
    par.field_order = c.field_order;
    let mut enc = AvuiEncoder::new();
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    assert_eq!(hex(enc.extradata()), hex(&c.extra), "{}: extradata", c.name);
    assert_eq!(enc.extradata().len(), 144, "{}: extradata size", c.name);

    let stride = if frame_stride == 0 { c.w * 2 } else { frame_stride };
    let mut frame = uyvy_frame(c.w, c.h, stride, &c.input);
    frame.pts = 0;
    frame.pkt_duration = 1;
    frame.time_base = AVRational::new(1, 1);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    let reference = &c.pkts[0];
    assert_eq!(
        hex(pkt.data()),
        hex(reference),
        "{}: packet mismatch (ours {} bytes, ref {} bytes)",
        c.name,
        pkt.data().len(),
        reference.len()
    );
    assert_eq!(pkt.data().len(), reference.len(), "{}: packet size", c.name);
    assert_eq!(pkt.flags, c.flags[0], "{}: flags", c.name);
    assert_eq!(pkt.flags, pkt_flag::KEY, "{}: KEY", c.name);
    assert_eq!(pkt.pts, 0, "{}: pts", c.name);
    assert_eq!(pkt.dts, 0, "{}: dts", c.name);
    assert_eq!(pkt.duration, 1, "{}: duration", c.name);
    assert_eq!(pkt.time_base, AVRational::new(1, 1), "{}: time_base", c.name);
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn avui_720x486_progressive() {
    check_avui("avui_720x486", 0);
}

#[test]
fn avui_720x486_interlaced() {
    check_avui("avui_720x486i", 0);
}

#[test]
fn avui_720x576_progressive() {
    check_avui("avui_720x576", 0);
}

#[test]
fn avui_padded_linesize() {
    // the C encoder copies width*2 bytes per row from pic->data[0] with
    // pic->linesize[0] stride; padding must not leak into the packet
    check_avui("avui_720x486", 720 * 2 + 64);
}

// ---------------------------------------------------------------------------
// Bitpacked
// ---------------------------------------------------------------------------

struct BitpackedCase {
    name: String,
    w: usize,
    h: usize,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
    flags: Vec<i32>,
    #[allow(dead_code)]
    cmds: Vec<String>,
}

fn load_bitpacked(name: &str) -> BitpackedCase {
    let mut c = BitpackedCase {
        name: name.to_string(),
        w: 0,
        h: 0,
        input: Vec::new(),
        pkts: Vec::new(),
        flags: Vec::new(),
        cmds: Vec::new(),
    };
    for (k, v) in read_fixture("bitpacked_enc", name) {
        match k.as_str() {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "in" => c.input = unhex(&v),
            "pkt" => c.pkts.push(unhex(&v)),
            "flags" => c.flags.push(v.parse().unwrap()),
            k if k.starts_with("cmd") => c.cmds.push(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.w % 2 == 0, "{name}: bad width");
    assert!(!c.input.is_empty() && !c.pkts.is_empty(), "{name}: bad fixture");
    assert_eq!(c.input.len(), c.w * c.h * 2 * 2, "{name}: input size");
    c
}

/// YUV422P10LE frame, tight or padded per-plane strides.
fn yuv422p10_frame(w: usize, h: usize, pad: usize, raw: &[u8]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV422P10LE;
    f.width = w as i32;
    f.height = h as i32;
    let mut off = 0usize;
    for (plane, pw) in [(0usize, w), (1, w / 2), (2, w / 2)] {
        let stride = pw * 2 + pad;
        f.linesize[plane] = stride as i32;
        if pad == 0 {
            f.buf[plane] = Some(AVBuffer::from_bytes(&raw[off..off + pw * 2 * h]));
        } else {
            let mut padded = Vec::with_capacity(stride * h);
            for y in 0..h {
                padded.extend_from_slice(&raw[off + y * pw * 2..off + (y + 1) * pw * 2]);
                padded.resize((y + 1) * stride, 0x5A);
            }
            f.buf[plane] = Some(AVBuffer::from_bytes(&padded));
        }
        off += pw * 2 * h;
    }
    f
}

fn check_bitpacked(name: &str, pad: usize) {
    let c = load_bitpacked(name);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BITPACKED);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = AV_PIX_FMT_YUV422P10LE;
    let mut enc = BitpackedEncoder::new();
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    assert_eq!(enc.bits_per_coded_sample, 20, "{}: bpp", c.name);

    let mut frame = yuv422p10_frame(c.w, c.h, pad, &c.input);
    frame.pts = 3;
    frame.pkt_duration = 1;
    frame.time_base = AVRational::new(1, 1);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(
        hex(pkt.data()),
        hex(&c.pkts[0]),
        "{}: packet mismatch (ours {} bytes, ref {} bytes)",
        c.name,
        pkt.data().len(),
        c.pkts[0].len()
    );
    assert_eq!(pkt.data().len(), c.pkts[0].len(), "{}: packet size", c.name);
    assert_eq!(pkt.data().len(), c.w * c.h * 20 / 8, "{}: buf_size", c.name);
    assert_eq!(pkt.flags, c.flags[0], "{}: flags", c.name);
    assert_eq!(pkt.flags, pkt_flag::KEY, "{}: KEY", c.name);
    assert_eq!(pkt.pts, 3, "{}: pts", c.name);
    assert_eq!(pkt.dts, 3, "{}: dts", c.name);
    assert_eq!(pkt.duration, 1, "{}: duration", c.name);
    assert_eq!(pkt.time_base, AVRational::new(1, 1), "{}: time_base", c.name);
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn bitpacked_yuv422p10_64x48() {
    check_bitpacked("bitpacked_64x48", 0);
}

#[test]
fn bitpacked_yuv422p10_66x50() {
    check_bitpacked("bitpacked_66x50", 0);
}

#[test]
fn bitpacked_yuv422p10_50x32() {
    check_bitpacked("bitpacked_50x32", 0);
}

#[test]
fn bitpacked_clip_above_10bit() {
    // sample values > 1023 exercise av_clip_uintp2
    check_bitpacked("bitpacked_clip_16x8", 0);
}

#[test]
fn bitpacked_padded_linesize() {
    check_bitpacked("bitpacked_64x48", 32);
}

// ---------------------------------------------------------------------------
// MSRLE
// ---------------------------------------------------------------------------

struct MsrleCase {
    name: String,
    w: usize,
    h: usize,
    gop: i32,
    frames: Vec<(Vec<u8>, Vec<u8>, i32)>,
    #[allow(dead_code)]
    cmds: Vec<String>,
}

fn load_msrle(name: &str) -> MsrleCase {
    let mut c = MsrleCase {
        name: name.to_string(),
        w: 0,
        h: 0,
        gop: 12,
        frames: Vec::new(),
        cmds: Vec::new(),
    };
    let mut ins: Vec<Vec<u8>> = Vec::new();
    let mut pkts: Vec<Vec<u8>> = Vec::new();
    let mut flags: Vec<i32> = Vec::new();
    for (k, v) in read_fixture("msrle_enc", name) {
        match k.as_str() {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "gop" => c.gop = v.parse().unwrap(),
            "in" => ins.push(unhex(&v)),
            "pkt" => pkts.push(unhex(&v)),
            "flags" => flags.push(v.parse().unwrap()),
            k if k.starts_with("cmd") => c.cmds.push(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && !ins.is_empty(), "{name}: bad fixture");
    assert_eq!(ins.len(), pkts.len(), "{name}: in/pkt");
    assert_eq!(pkts.len(), flags.len(), "{name}: pkt/flags");
    for (input, pkt, flag) in ins.into_iter().zip(pkts).zip(flags).map(|((i, p), f)| (i, p, f)) {
        c.frames.push((input, pkt, flag));
    }
    c
}

/// PAL8 frame: pixel plane + 1024-byte palette.
fn pal8_frame(w: usize, h: usize, raw: &[u8], pad: usize) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_PAL8;
    f.width = w as i32;
    f.height = h as i32;
    let n = w * h;
    let stride = w + pad;
    assert!(stride >= w);
    f.linesize[0] = stride as i32;
    if pad == 0 {
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..n]));
    } else {
        let mut padded = Vec::with_capacity(stride * h);
        for y in 0..h {
            padded.extend_from_slice(&raw[y * w..(y + 1) * w]);
            padded.resize((y + 1) * stride, 0xEE);
        }
        f.buf[0] = Some(AVBuffer::from_bytes(&padded));
    }
    f.linesize[1] = AVPALETTE_SIZE as i32;
    f.buf[1] = Some(AVBuffer::from_bytes(&raw[n..n + AVPALETTE_SIZE]));
    f
}

fn check_msrle(name: &str, pad: usize) {
    let c = load_msrle(name);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSRLE);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = AV_PIX_FMT_PAL8;
    let mut enc = MsrleEncoder::with_gop_size(c.gop);
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));

    for (fi, (raw, reference, flags)) in c.frames.iter().enumerate() {
        assert_eq!(raw.len(), c.w * c.h + AVPALETTE_SIZE, "{}: frame size", c.name);
        let mut frame = pal8_frame(c.w, c.h, raw, pad);
        frame.pts = fi as i64;
        frame.pkt_duration = 1;
        frame.time_base = AVRational::new(1, 5);
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(
            hex(pkt.data()),
            hex(reference),
            "{}: packet {fi} mismatch (ours {} bytes, ref {} bytes)",
            c.name,
            pkt.data().len(),
            reference.len()
        );
        assert_eq!(pkt.data().len(), reference.len(), "{}: packet {fi} size", c.name);
        assert_eq!(pkt.flags, *flags, "{}: packet {fi} flags", c.name);
        assert_eq!(pkt.flags & pkt_flag::KEY != 0, *flags != 0, "{}: KEY", c.name);
        assert_eq!(pkt.pts, fi as i64, "{}: pts", c.name);
        assert_eq!(pkt.dts, fi as i64, "{}: dts", c.name);
        assert_eq!(pkt.duration, 1, "{}: duration", c.name);
        assert_eq!(pkt.time_base, AVRational::new(1, 5), "{}: time_base", c.name);
        // palette side data: AV_PKT_DATA_PALETTE, AVPALETTE_SIZE bytes
        assert_eq!(pkt.side_data.len(), 1, "{}: side data count", c.name);
        assert_eq!(pkt.side_data[0].0, AV_PKT_DATA_PALETTE, "{}: side data type", c.name);
        assert_eq!(
            hex(&pkt.side_data[0].1),
            hex(&raw[c.w * c.h..]),
            "{}: palette side data",
            c.name
        );
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn msrle_64x48_14_frames() {
    // 14 frames: exercises delta mode and the gop_size=12 keyframe reset
    check_msrle("msrle_64x48_14f", 0);
}

#[test]
fn msrle_static_frames_yskip() {
    check_msrle("msrle_static_64x48_3f", 0);
}

#[test]
fn msrle_16x16_3_frames() {
    check_msrle("msrle_pal8_16x16_3f", 0);
}

#[test]
fn msrle_static_320x300_yskip_chunks() {
    // 300 identical lines: write_yskip rewinds 600 bytes and emits a
    // 255-line delta chunk; the keyframe hits absolute-254 and run-255.
    check_msrle("msrle_320x300_static_2f", 0);
}

#[test]
fn msrle_320x300_delta_chunks() {
    // 320-wide rows: write_delta chunks of 255 matching pixels occur
    check_msrle("msrle_320x300_3f", 0);
}

#[test]
fn msrle_solid_runs_255_chunks() {
    // solid 300-pixel rows: write_run chunks of 255
    check_msrle("msrle_solid_300x8_1f", 0);
}

#[test]
fn msrle_padded_linesize() {
    check_msrle("msrle_64x48_14f", 48);
}

// ---------------------------------------------------------------------------
// error paths (open-time validation of the CODEC_PIXFMTS / init checks)
// ---------------------------------------------------------------------------

const AVERROR_EINVAL: i32 = -22;

#[test]
fn avui_enc_rejects_bad_size_and_pixfmt() {
    let mut enc = AvuiEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVUI);
    par.width = 64;
    par.height = 48;
    par.format = AV_PIX_FMT_UYVY422;
    assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);

    par.width = 720;
    par.height = 480;
    assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);

    par.height = 576;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUYV422;
    assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);

    par.format = AV_PIX_FMT_UYVY422;
    assert!(enc.open(&par).is_ok());
}

#[test]
fn bitpacked_enc_rejects_odd_width_and_pixfmt() {
    let mut enc = BitpackedEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BITPACKED);
    par.width = 65;
    par.height = 48;
    par.format = AV_PIX_FMT_YUV422P10LE;
    assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);

    par.width = 64;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
    assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);

    par.format = AV_PIX_FMT_YUV422P10LE;
    assert!(enc.open(&par).is_ok());
}

#[test]
fn msrle_enc_rejects_non_pal8() {
    let mut enc = MsrleEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSRLE);
    par.width = 16;
    par.height = 16;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
    assert_eq!(enc.open(&par).unwrap_err(), AVERROR_EINVAL);
    par.format = AV_PIX_FMT_PAL8;
    assert!(enc.open(&par).is_ok());
}
