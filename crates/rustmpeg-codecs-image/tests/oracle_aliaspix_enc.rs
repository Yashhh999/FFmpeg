//! Standalone oracle test for the Alias/Wavefront PIX encoder port
//! (`libavcodec/aliaspixenc.c`, `FFmpeg` release/9.1).
//!
//! Every fixture in `tests/aliaspix_enc/` was produced with system ffmpeg 9.1:
//! the `in` bytes are the raw frame handed to the encoder (`-f rawvideo`) and
//! the `pkt` bytes are the exact encoder output (`-f image2pipe`). The `cmd`
//! line records the encode command.
//!
//! Per fixture the test asserts:
//! * the full packet bytes and size are identical to FFmpeg's;
//! * `pts`, `dts`, `duration`, `time_base` are carried over from the frame;
//! * `AV_PKT_FLAG_KEY` is set (the codec is intra-only);
//! * the row structure parses: each row is a sequence of `count (1..=255)`
//!   runs that cover exactly `width` pixels (no literal-run escape exists).
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ALIAS_PIX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_image::aliaspix::AliasPixEncoder;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24};
use rustmpeg_util::{av_pix_fmt_from_name, pkt_flag, AVBuffer, AVFrame, AVRational, AVERROR_EOF};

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
    pix: i32,
    frames: usize,
    pts: i64,
    tb: AVRational,
    flags: Vec<i32>,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
}

fn load(name: &str) -> Case {
    let path = format!(
        "{}/tests/aliaspix_enc/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        cmd: String::new(),
        w: 0,
        h: 0,
        pix: -1,
        frames: 0,
        pts: 0,
        tb: AVRational::new(1, 1),
        flags: Vec::new(),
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
            "pts" => c.pts = v.parse().unwrap(),
            "tb" => {
                let (n, d) = v.split_once('/').unwrap();
                c.tb = AVRational::new(n.parse().unwrap(), d.parse().unwrap());
            }
            "cmd" => c.cmd = v.to_string(),
            "flags" => c.flags.push(v.parse().unwrap()),
            "in" => c.input = unhex(v),
            "pkt" => c.pkts.push(unhex(v)),
            _ => {}
        }
    }
    assert!(
        c.w > 0 && c.h > 0 && c.frames > 0 && !c.pkts.is_empty(),
        "{name}: bad fixture"
    );
    c
}

fn frame_from_raw(c: &Case, raw: &[u8], linesize: usize) -> AVFrame {
    let bpp = if c.pix == AV_PIX_FMT_BGR24 { 3 } else { 1 };
    let mut f = AVFrame::new();
    f.format = c.pix;
    f.width = c.w as i32;
    f.height = c.h as i32;
    f.pts = c.pts;
    f.time_base = c.tb;
    f.pkt_duration = 0;
    f.linesize[0] = linesize as i32;
    if linesize == c.w * bpp {
        f.buf[0] = Some(AVBuffer::from_bytes(raw));
    } else {
        let mut padded = vec![0u8; linesize * c.h];
        for y in 0..c.h {
            padded[y * linesize..y * linesize + c.w * bpp]
                .copy_from_slice(&raw[y * c.w * bpp..(y + 1) * c.w * bpp]);
        }
        f.buf[0] = Some(AVBuffer::from_bytes(&padded));
    }
    f
}

fn par(c: &Case) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_ALIAS_PIX);
    p.width = c.w as i32;
    p.height = c.h as i32;
    p.format = c.pix;
    p
}

fn be16(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}

fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// Independent structural parse of a packet: header + per-row runs.
fn check_layout(c: &Case, d: &[u8]) {
    let bpp = if c.pix == AV_PIX_FMT_BGR24 { 3 } else { 1 };
    let bits = (bpp * 8) as u16;
    assert_eq!(be16(d, 0) as usize, c.w, "{}: header width", c.name);
    assert_eq!(be16(d, 2) as usize, c.h, "{}: header height", c.name);
    assert_eq!(be32(d, 4), 0, "{}: header X/Y offset", c.name);
    assert_eq!(be16(d, 8), bits, "{}: header bits_pixel", c.name);
    let mut pos = 10;
    for y in 0..c.h {
        let mut x = 0;
        while x < c.w {
            assert!(pos < d.len(), "{}: row {y} truncated", c.name);
            let count = d[pos] as usize;
            assert!(count > 0 && count <= 255, "{}: row {y} bad count", c.name);
            assert!(x + count <= c.w, "{}: row {y} run overflows", c.name);
            pos += 1 + bpp;
            x += count;
        }
        assert_eq!(x, c.w, "{}: row {y} pixel count", c.name);
    }
    assert_eq!(pos, d.len(), "{}: trailing bytes", c.name);
}

fn check(name: &str) {
    let c = load(name);
    let bpp = if c.pix == AV_PIX_FMT_BGR24 { 3 } else { 1 };
    let mut enc = AliasPixEncoder::new();
    enc.open(&par(&c))
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    for fi in 0..c.frames {
        let frame_bytes = c.input.len() / c.frames;
        let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
        let frame = frame_from_raw(&c, raw, c.w * bpp);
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
        assert_eq!(pkt.data().len(), c.pkts[fi].len(), "{}: size", c.name);
        assert_eq!(pkt.flags, c.flags[fi], "{}: flags", c.name);
        assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY, "{}: KEY", c.name);
        assert_eq!(pkt.pts, c.pts, "{}: pts", c.name);
        assert_eq!(pkt.dts, c.pts, "{}: dts", c.name);
        assert_eq!(pkt.duration, 0, "{}: duration", c.name);
        assert_eq!(pkt.time_base, c.tb, "{}: time_base", c.name);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        check_layout(&c, pkt.data());
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn aliaspix_enc_64x48_bgr24() {
    check("aliaspix_64x48_bgr24");
}

#[test]
fn aliaspix_enc_64x48_gray8() {
    check("aliaspix_64x48_gray8");
}

#[test]
fn aliaspix_enc_37x23_bgr24() {
    check("aliaspix_37x23_bgr24");
}

#[test]
fn aliaspix_enc_37x23_gray8() {
    check("aliaspix_37x23_gray8");
}

#[test]
fn aliaspix_enc_300x2_gray8_run255() {
    check("aliaspix_300x2_gray8_run255");
}

#[test]
fn aliaspix_enc_256x2_bgr24_run255() {
    check("aliaspix_256x2_bgr24_run255");
}

#[test]
fn aliaspix_enc_128x1_gray8_count80() {
    // count byte 0x80 is a plain run of 128, not a literal-run escape.
    check("aliaspix_128x1_gray8_count80");
}

#[test]
fn aliaspix_enc_1x1_bgr24() {
    check("aliaspix_1x1_bgr24");
}

#[test]
fn aliaspix_enc_1x1_gray8() {
    check("aliaspix_1x1_gray8");
}

#[test]
fn aliaspix_enc_padded_linesize() {
    // Same pixels, padded rows: the encoder follows linesize like upstream.
    let c = load("aliaspix_37x23_bgr24");
    let padded = c.w * 3 + 13;
    let mut enc = AliasPixEncoder::new();
    enc.open(&par(&c)).unwrap();
    let frame = frame_from_raw(&c, &c.input, padded);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(hex(pkt.data()), hex(&c.pkts[0]));
}

#[test]
fn aliaspix_enc_rejects_pal8() {
    // pal8 is not in CODEC_PIXFMTS(AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8).
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_ALIAS_PIX);
    p.width = 16;
    p.height = 16;
    p.format = AV_PIX_FMT_PAL8;
    let mut enc = AliasPixEncoder::new();
    assert_eq!(enc.open(&p).unwrap_err(), -22);
}

#[test]
fn aliaspix_enc_rejects_rgb24() {
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_ALIAS_PIX);
    p.width = 16;
    p.height = 16;
    p.format = AV_PIX_FMT_RGB24;
    let mut enc = AliasPixEncoder::new();
    assert_eq!(enc.open(&p).unwrap_err(), -22);
}

#[test]
fn aliaspix_enc_rejects_bad_dimensions() {
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_ALIAS_PIX);
    p.width = 0;
    p.height = 16;
    p.format = AV_PIX_FMT_GRAY8;
    let mut enc = AliasPixEncoder::new();
    assert_eq!(enc.open(&p).unwrap_err(), -22);
}

#[test]
fn aliaspix_enc_rejects_too_wide() {
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_ALIAS_PIX);
    p.width = 65536;
    p.height = 1;
    p.format = AV_PIX_FMT_GRAY8;
    let mut enc = AliasPixEncoder::new();
    enc.open(&p).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GRAY8;
    f.width = 65536;
    f.height = 1;
    f.linesize[0] = 65536;
    f.buf[0] = Some(AVBuffer::from_bytes(&vec![0u8; 65536]));
    assert_eq!(
        enc.send_frame(Some(&f)).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

#[test]
fn aliaspix_enc_rejects_area_too_large() {
    // width * height >= INT_MAX / 4 - ALIAS_HEADER_SIZE -> INVALIDDATA
    let w = 65535i32;
    let h = 8193i32;
    assert!(w * h >= i32::MAX / 4 - 10);
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_ALIAS_PIX);
    p.width = w;
    p.height = h;
    p.format = AV_PIX_FMT_GRAY8;
    let mut enc = AliasPixEncoder::new();
    enc.open(&p).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GRAY8;
    f.width = w;
    f.height = h;
    f.linesize[0] = w;
    f.buf[0] = Some(AVBuffer::from_bytes(&vec![0u8; w as usize]));
    assert_eq!(
        enc.send_frame(Some(&f)).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

#[test]
fn aliaspix_enc_rejects_mismatched_frame() {
    let c = load("aliaspix_64x48_gray8");
    let mut enc = AliasPixEncoder::new();
    enc.open(&par(&c)).unwrap();
    let mut f = frame_from_raw(&c, &c.input, c.w);
    f.width = 32;
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), -22);
}

#[test]
fn aliaspix_enc_rejects_short_plane() {
    let c = load("aliaspix_64x48_bgr24");
    let mut enc = AliasPixEncoder::new();
    enc.open(&par(&c)).unwrap();
    let mut f = frame_from_raw(&c, &c.input, c.w * 3);
    f.buf[0] = Some(AVBuffer::from_bytes(&c.input[..c.input.len() - 3]));
    assert_eq!(
        enc.send_frame(Some(&f)).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

#[test]
fn aliaspix_enc_rejects_negative_linesize() {
    let c = load("aliaspix_64x48_gray8");
    let mut enc = AliasPixEncoder::new();
    enc.open(&par(&c)).unwrap();
    let mut f = frame_from_raw(&c, &c.input, c.w);
    f.linesize[0] = -(c.w as i32);
    assert_eq!(
        enc.send_frame(Some(&f)).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}
