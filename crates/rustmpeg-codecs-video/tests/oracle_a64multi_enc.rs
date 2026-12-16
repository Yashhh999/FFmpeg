//! Standalone oracle test for the A64 multicolor encoder
//! (`libavcodec/a64multienc.c`, FFmpeg release/9.1).
//!
//! Every fixture in `tests/a64multi_enc/` was produced with system ffmpeg 9.1
//! (`a64multi` / `a64multi5`). The `cmd` line records the command; the raw
//! input frames are the bytes fed to FFmpeg's encoder (`-f rawvideo`,
//! `AV_PIX_FMT_GRAY8`), so no pixel-format conversion can hide a difference.
//!
//! The encoder only accepts `AV_PIX_FMT_GRAY8` in 9.1 (`CODEC_PIXFMTS`), so a
//! `-pix_fmt pal8` request on the CLI is discarded by format negotiation and
//! the source is converted straight to gray; `multi_pal8src_160x200_4f`
//! records that command and the gray frame actually delivered.
//!
//! Checks per fixture:
//! * every encoded packet is byte-identical to FFmpeg's (payload and size);
//! * packet count, pts, dts and `AV_PKT_FLAG_KEY` match;
//! * the 32-byte extradata "header" starts as `lifetime, 0, 0, 0, ..., 1`
//!   and its size fields are updated on every emitted packet.
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_A64_MULTI, AV_CODEC_ID_A64_MULTI5};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder as _};
use rustmpeg_codecs_video::a64multi_enc::A64MultiEncoder;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_PAL8};
use rustmpeg_util::{AV_NOPTS_VALUE, AVBuffer, AVERROR_EOF, AVFrame, AVRational, pkt_flag};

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
    codec: i32,
    w: i32,
    h: i32,
    frames: usize,
    global_quality: i32,
    lifetime: i32,
    frame_pts: Vec<i64>,
    time_base: AVRational,
    input: Vec<u8>,
    pkt_pts: Vec<i64>,
    pkt_dts: Vec<i64>,
    flags: Vec<i32>,
    pkts: Vec<Vec<u8>>,
}

fn load(name: &str) -> Case {
    let path = format!(
        "{}/tests/a64multi_enc/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        cmd: String::new(),
        codec: AV_CODEC_ID_A64_MULTI,
        w: 0,
        h: 0,
        frames: 0,
        global_quality: -1,
        lifetime: 0,
        frame_pts: Vec::new(),
        time_base: AVRational::new(1, 25),
        input: Vec::new(),
        pkt_pts: Vec::new(),
        pkt_dts: Vec::new(),
        flags: Vec::new(),
        pkts: Vec::new(),
    };
    for line in txt.lines() {
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "name" => c.name = v.to_string(),
            "cmd" => c.cmd = v.to_string(),
            "codec" => {
                c.codec = match v {
                    "a64multi" => AV_CODEC_ID_A64_MULTI,
                    "a64multi5" => AV_CODEC_ID_A64_MULTI5,
                    other => panic!("{name}: unknown codec {other}"),
                }
            }
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "frames" => c.frames = v.parse().unwrap(),
            "global_quality" => c.global_quality = v.parse().unwrap(),
            "lifetime" => c.lifetime = v.parse().unwrap(),
            "frame_pts" => {
                c.frame_pts = v.split(' ').map(|x| x.parse().unwrap()).collect();
            }
            "time_base" => {
                let mut p = v.split(' ');
                let n = p.next().unwrap().parse().unwrap();
                let d = p.next().unwrap().parse().unwrap();
                c.time_base = AVRational::new(n, d);
            }
            "in" => c.input = unhex(v),
            "pkt_pts" => c.pkt_pts.push(v.parse().unwrap()),
            "pkt_dts" => c.pkt_dts.push(v.parse().unwrap()),
            "flags" => c.flags.push(v.parse().unwrap()),
            "pkt" => c.pkts.push(unhex(v)),
            _ => {}
        }
    }
    assert!(
        c.w > 0 && c.h > 0 && c.frames > 0 && !c.pkts.is_empty(),
        "{name}: bad fixture"
    );
    assert_eq!(c.frame_pts.len(), c.frames, "{name}: frame_pts");
    assert_eq!(c.pkt_pts.len(), c.pkts.len(), "{name}: pkt_pts");
    assert_eq!(c.pkt_dts.len(), c.pkts.len(), "{name}: pkt_dts");
    assert_eq!(c.flags.len(), c.pkts.len(), "{name}: flags");
    c
}

fn frame_from_raw(c: &Case, raw: &[u8], pts: i64) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GRAY8;
    f.width = c.w;
    f.height = c.h;
    f.linesize[0] = c.w;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f.pts = pts;
    f.time_base = c.time_base;
    f
}

fn check(name: &str) {
    let c = load(name);
    let mut par = AVCodecParameters::new(0, c.codec);
    par.width = c.w;
    par.height = c.h;
    par.format = AV_PIX_FMT_GRAY8;

    let mut enc = if c.codec == AV_CODEC_ID_A64_MULTI5 {
        A64MultiEncoder::new_5col()
    } else {
        A64MultiEncoder::new()
    };
    enc.set_global_quality(c.global_quality);
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    assert_eq!(enc.lifetime(), c.lifetime, "{}: lifetime", c.name);

    // Extradata "header" right after init: lifetime BE at 0, everything else
    // zero except INTERLACED (1) at offset 16.
    let extra = enc.extradata();
    assert_eq!(extra.len(), 32, "{}: extradata size", c.name);
    assert_eq!(
        &extra[0..4],
        &(c.lifetime as u32).to_be_bytes(),
        "{}: extradata[0..4]",
        c.name
    );
    assert_eq!(&extra[4..16], &[0u8; 12], "{}: extradata[4..16]", c.name);
    assert_eq!(
        &extra[16..20],
        &1u32.to_be_bytes(),
        "{}: extradata[16..20] (INTERLACED)",
        c.name
    );
    assert_eq!(&extra[20..32], &[0u8; 12], "{}: extradata[20..32]", c.name);

    let screen = ((c.w.min(320) >> 3) * (c.h.min(200) >> 3)) as usize;
    let colram = if c.codec == AV_CODEC_ID_A64_MULTI5 {
        256
    } else {
        0
    };
    let per_frame = screen + colram;

    let frame_bytes = c.input.len() / c.frames;
    assert_eq!(frame_bytes, (c.w * c.h) as usize, "{}: input size", c.name);

    let mut pkt_i = 0usize;
    let drain = |enc: &mut A64MultiEncoder, pkt_i: &mut usize| {
        loop {
            match enc.receive_packet() {
                Ok(pkt) => {
                    let i = *pkt_i;
                    assert!(i < c.pkts.len(), "{}: extra packet {i}", c.name);
                    assert_eq!(
                        hex(pkt.data()),
                        hex(&c.pkts[i]),
                        "{}: packet {i} mismatch (ours {} bytes, ref {} bytes)",
                        c.name,
                        pkt.size(),
                        c.pkts[i].len()
                    );
                    assert_eq!(pkt.size(), c.pkts[i].len(), "{}: packet {i} size", c.name);
                    assert_eq!(pkt.pts, c.pkt_pts[i], "{}: packet {i} pts", c.name);
                    assert_eq!(pkt.dts, c.pkt_dts[i], "{}: packet {i} dts", c.name);
                    assert_eq!(pkt.flags, c.flags[i], "{}: packet {i} flags", c.name);
                    assert_eq!(
                        pkt.flags & pkt_flag::KEY,
                        pkt_flag::KEY,
                        "{}: packet {i} KEY",
                        c.name
                    );
                    assert_eq!(
                        pkt.time_base, c.time_base,
                        "{}: packet {i} time_base",
                        c.name
                    );
                    // Extradata patched by a64multi_encode_frame: batch length,
                    // charset size, screen+colram size.
                    let n_frames = (pkt.size() - 4096) / per_frame;
                    let extra = enc.extradata();
                    assert_eq!(
                        &extra[4..8],
                        &(n_frames as u32).to_be_bytes(),
                        "{}: packet {i} extradata[4..8]",
                        c.name
                    );
                    assert_eq!(
                        &extra[8..12],
                        &4096u32.to_be_bytes(),
                        "{}: packet {i} extradata[8..12]",
                        c.name
                    );
                    assert_eq!(
                        &extra[12..16],
                        &(per_frame as u32).to_be_bytes(),
                        "{}: packet {i} extradata[12..16]",
                        c.name
                    );
                    // extradata[0..4] is never rewritten and [16..20] stays 1.
                    assert_eq!(&extra[0..4], &(c.lifetime as u32).to_be_bytes());
                    assert_eq!(&extra[16..20], &1u32.to_be_bytes());
                    *pkt_i += 1;
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EAGAIN, "{}: unexpected receive error", c.name);
                    break;
                }
            }
        }
    };

    for fi in 0..c.frames {
        let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
        let frame = frame_from_raw(&c, raw, c.frame_pts[fi]);
        enc.send_frame(Some(&frame)).unwrap();
        drain(&mut enc, &mut pkt_i);
    }

    enc.send_frame(None).unwrap();
    loop {
        match enc.receive_packet() {
            Ok(pkt) => {
                let i = pkt_i;
                assert!(i < c.pkts.len(), "{}: extra flush packet {i}", c.name);
                assert_eq!(
                    hex(pkt.data()),
                    hex(&c.pkts[i]),
                    "{}: flush packet {i}",
                    c.name
                );
                assert_eq!(pkt.pts, c.pkt_pts[i], "{}: flush packet {i} pts", c.name);
                assert_eq!(pkt.dts, c.pkt_dts[i], "{}: flush packet {i} dts", c.name);
                assert_eq!(pkt.flags, c.flags[i], "{}: flush packet {i} flags", c.name);
                assert_eq!(
                    pkt.time_base, c.time_base,
                    "{}: flush packet {i} time_base",
                    c.name
                );
                pkt_i += 1;
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{}: flush drain error", c.name);
                break;
            }
        }
    }
    assert_eq!(pkt_i, c.pkts.len(), "{}: packet count", c.name);

    // A second flush is a no-op (C: `if (!c->mc_lifetime) return 0;`).
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn a64multi_160x200_4f() {
    check("multi_160x200_4f");
}

#[test]
fn a64multi5_160x200_4f() {
    check("multi5_160x200_4f");
}

#[test]
fn a64multi_160x200_5f_dropped_trigger_frame() {
    check("multi_160x200_5f");
}

#[test]
fn a64multi_160x200_6f_partial_flush() {
    check("multi_160x200_6f");
}

#[test]
fn a64multi5_160x200_8f() {
    check("multi5_160x200_8f");
}

#[test]
fn a64multi_64x64_q2_lifetime() {
    check("multi_64x64_q2_8f");
}

#[test]
fn a64multi5_32x32_q8_elbg_recursion() {
    check("multi5_32x32_q8_8f");
}

#[test]
fn a64multi_odd_161x201() {
    check("multi_odd_161x201_q1");
}

#[test]
fn a64multi_big_352x240_cropped() {
    check("multi_big_352x240_q1");
}

#[test]
fn a64multi_tiny_16x16() {
    check("multi_tiny_16x16_q1");
}

#[test]
fn a64multi_pal8_source() {
    check("multi_pal8src_160x200_4f");
}

#[test]
fn a64multi_rejects_pal8_and_bad_geometry() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_A64_MULTI);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_PAL8;
    let mut enc = A64MultiEncoder::new();
    assert_eq!(enc.open(&par).unwrap_err(), -22); // AVERROR(EINVAL)

    par.format = AV_PIX_FMT_GRAY8;
    par.width = 0;
    assert_eq!(enc.open(&par).unwrap_err(), -22);

    par.width = 16;
    par.height = -1;
    assert_eq!(enc.open(&par).unwrap_err(), -22);

    // Not opened yet: send_frame reports invalid data.
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GRAY8;
    f.width = 16;
    f.height = 16;
    f.linesize[0] = 16;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 256]));
    f.pts = AV_NOPTS_VALUE;
    assert_eq!(
        enc.send_frame(Some(&f)).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

#[test]
fn a64multi_frame_mismatch_is_einval() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_A64_MULTI);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_GRAY8;
    let mut enc = A64MultiEncoder::new();
    enc.open(&par).unwrap();

    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GRAY8;
    f.width = 8;
    f.height = 16;
    f.linesize[0] = 8;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 128]));
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), -22);

    f.width = 16;
    f.linesize[0] = 16;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 256]));
    f.format = AV_PIX_FMT_PAL8;
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), -22);
}

#[test]
fn a64multi_extradata_codec_tag() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_A64_MULTI5);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_GRAY8;
    let mut enc = A64MultiEncoder::new_5col();
    enc.open(&par).unwrap();
    assert_eq!(enc.codec_tag(), u32::from_le_bytes(*b"a64m"));
    // 5col palette has 5 luma entries: the dither table is built for them.
    assert_eq!(enc.extradata()[..4], 4u32.to_be_bytes());
    par.codec_tag = u32::from_le_bytes(*b"test");
    let mut enc = A64MultiEncoder::new_5col();
    enc.open(&par).unwrap();
    assert_eq!(enc.codec_tag(), u32::from_le_bytes(*b"test"));
}
