//! Standalone oracle test for the SGI and GIF encoder ports.
//!
//! Every fixture in `tests/sgi_gif_enc/` was produced with system ffmpeg 9.1
//! (`sgi` / `gif` encoders). The `cmd` line inside each fixture records the
//! exact command that produced it; the raw input frames are the bytes fed to
//! FFmpeg's encoder (`-f rawvideo`), so no pixel-format conversion can hide a
//! difference.
//!
//! Checks per fixture:
//! * every encoded packet is byte-identical to FFmpeg's;
//! * packet count and `AV_PKT_FLAG_KEY` bits match;
//! * SGI header fields (magic/rle/bpc/dimension/width/height/depth), pixmax
//!   and the RLE table start offset are structurally validated;
//! * GIF signatures/logical screen descriptor, the fixed GCE delay of 5
//!   (the encoder always writes 5; the `gif` muxer's `-loop`/delay rewriting
//!   happens outside the encoder), and the image-block terminator are
//!   validated.
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_image::gif::GifEncoder;
use rustmpeg_codecs_image::sgi::SgiEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_from_name, AVBuffer, AVFrame, AVERROR_EOF};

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
    codec: String,
    w: usize,
    h: usize,
    pix: i32,
    frames: usize,
    rle: bool,
    gifflags: i32,
    gifimage: bool,
    global_palette: bool,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
    flags: Vec<i32>,
}

fn load(name: &str) -> Case {
    let path = format!("{}/tests/sgi_gif_enc/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        cmd: String::new(),
        codec: String::new(),
        w: 0,
        h: 0,
        pix: -1,
        frames: 0,
        rle: true,
        gifflags: 3,
        gifimage: false,
        global_palette: true,
        input: Vec::new(),
        pkts: Vec::new(),
        flags: Vec::new(),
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
            "codec" => c.codec = v.to_string(),
            "rle" => c.rle = v == "1",
            "gifflags" => c.gifflags = v.parse().unwrap(),
            "gifimage" => c.gifimage = v == "1",
            "global_palette" => c.global_palette = v == "1",
            "cmd" => c.cmd = v.to_string(),
            "in" => c.input = unhex(v),
            "pkt" => c.pkts.push(unhex(v)),
            "flags" => c.flags.push(v.parse().unwrap()),
            _ => {}
        }
    }
    assert!(
        c.w > 0 && c.frames > 0 && !c.pkts.is_empty() && !c.codec.is_empty(),
        "{name}: bad fixture"
    );
    c
}

/// Split tight-packed raw frames into `AVFrame`s. PAL8 raw frames carry
/// the index plane followed by the 1024-byte palette plane.
fn frames_from_raw(c: &Case) -> Vec<AVFrame> {
    let frame_bytes = c.input.len() / c.frames;
    let mut out = Vec::new();
    for fi in 0..c.frames {
        let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
        let mut f = AVFrame::new();
        f.format = c.pix;
        f.width = c.w as i32;
        f.height = c.h as i32;
        if c.pix == AV_PIX_FMT_PAL8 {
            let idx = c.w * c.h;
            f.linesize[0] = c.w as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(&raw[..idx]));
            f.linesize[1] = 1024;
            f.buf[1] = Some(AVBuffer::from_bytes(&raw[idx..idx + 1024]));
        } else {
            f.linesize[0] = (frame_bytes / c.h) as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(raw));
        }
        out.push(f);
    }
    out
}

fn par(c: &Case, codec_id: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, codec_id);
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

fn check_sgi(name: &str) {
    let c = load(name);
    let mut enc = SgiEncoder::with_rle(c.rle);
    enc.open(&par(&c, AV_CODEC_ID_SGI))
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));

    for (fi, frame) in frames_from_raw(&c).iter().enumerate() {
        enc.send_frame(Some(frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(
            hex(pkt.data()),
            hex(&c.pkts[fi]),
            "{}: packet {fi} mismatch (ours {} bytes, ref {} bytes)",
            c.name,
            pkt.data().len(),
            c.pkts[fi].len()
        );
        assert_eq!(pkt.flags, c.flags[fi], "{}: packet {fi} flags", c.name);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);

        // header structure
        let d = pkt.data();
        assert_eq!(be16(d, 0), 474, "{}: magic", c.name);
        assert_eq!(d[2], u8::from(c.rle), "{}: rle byte", c.name);
        let bpc = if d[3] == 2 { 2 } else { 1 };
        assert!(d[3] == 1 || d[3] == 2, "{}: bpc", c.name);
        let dimension = be16(d, 4);
        assert_eq!(be16(d, 6) as usize, c.w, "{}: width", c.name);
        assert_eq!(be16(d, 8) as usize, c.h, "{}: height", c.name);
        let depth = be16(d, 10) as usize;
        assert!(depth >= 1 && depth <= 4, "{}: depth", c.name);
        assert_eq!(dimension as usize, if depth == 1 { 2 } else { 3 }, "{}: dimension", c.name);
        assert_eq!(be32(d, 12), 0, "{}: pixmin", c.name);
        assert_eq!(be32(d, 16), if bpc == 2 { 0xFFFF } else { 0xFF }, "{}: pixmax", c.name);
        if c.rle {
            // offset table entry 0 is the first RLE row, right after the tables
            let tables = depth * c.h * 4;
            assert_eq!(
                be32(d, 512) as usize,
                512 + 2 * tables,
                "{}: first row offset",
                c.name
            );
        } else {
            assert_eq!(d.len(), 512 + c.w * c.h * depth * bpc, "{}: raw size", c.name);
        }
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn sgi_enc_rgb24_rle() {
    check_sgi("sgi_64x48_rgb24_rle");
}

#[test]
fn sgi_enc_rgb24_raw() {
    check_sgi("sgi_64x48_rgb24_raw");
}

#[test]
fn sgi_enc_rgb24_odd_size() {
    check_sgi("sgi_33x17_rgb24_rle");
}

#[test]
fn sgi_enc_rgba_rle() {
    check_sgi("sgi_64x48_rgba_rle");
}

#[test]
fn sgi_enc_gray8_rle() {
    check_sgi("sgi_64x48_gray8_rle");
}

#[test]
fn sgi_enc_rgb48le_rle() {
    check_sgi("sgi_64x48_rgb48le_rle");
}

#[test]
fn sgi_enc_rgb48be_rle() {
    check_sgi("sgi_64x48_rgb48be_rle");
}

#[test]
fn sgi_enc_rgb48le_raw() {
    check_sgi("sgi_64x48_rgb48le_raw");
}

#[test]
fn sgi_enc_gray16le_rle() {
    check_sgi("sgi_64x48_gray16le_rle");
}

#[test]
fn sgi_enc_rgba64le_rle() {
    check_sgi("sgi_64x48_rgba64le_rle");
}

#[test]
fn sgi_enc_rejects_planar() {
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_SGI);
    p.width = 16;
    p.height = 16;
    p.format = AV_PIX_FMT_GBRP;
    let mut enc = SgiEncoder::new();
    assert_eq!(enc.open(&p).unwrap_err(), rustmpeg_util::AVERROR_INVALIDDATA);
}

fn le16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}

fn check_gif(name: &str) {
    let c = load(name);
    let mut enc = GifEncoder::new();
    enc.flags = c.gifflags;
    enc.image = c.gifimage;
    enc.use_global_palette = c.global_palette;
    enc.open(&par(&c, AV_CODEC_ID_GIF))
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));

    for (fi, frame) in frames_from_raw(&c).iter().enumerate() {
        enc.send_frame(Some(frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(
            hex(pkt.data()),
            hex(&c.pkts[fi]),
            "{}: packet {fi} mismatch (ours {} bytes, ref {} bytes)",
            c.name,
            pkt.data().len(),
            c.pkts[fi].len()
        );
        assert_eq!(pkt.flags, c.flags[fi], "{}: packet {fi} flags", c.name);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);

        let d = pkt.data();
        // every packet ends with the image block terminator
        assert_eq!(*d.last().unwrap(), 0x00, "{}: block terminator", c.name);
        if fi == 0 || c.gifimage {
            // gifimage=1 writes a full header per frame
            assert_eq!(&d[0..6], b"GIF89a", "{}: signature", c.name);
            assert_eq!(le16(d, 6) as usize, c.w, "{}: width", c.name);
            assert_eq!(le16(d, 8) as usize, c.h, "{}: height", c.name);
            let expect_packed = if c.global_palette { 0xF7 } else { 0x70 };
            assert_eq!(d[10], expect_packed, "{}: packed field", c.name);
        } else {
            assert_eq!(d[0], 0x21, "{}: packet {fi} starts with an extension", c.name);
        }
        // GCE delay field is the fixed encoder default 5
        let gce = d
            .windows(3)
            .position(|w| w == [0x21, 0xF9, 0x04])
            .expect("GCE");
        assert_eq!(le16(d, gce + 4), 5, "{}: GCE delay", c.name);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn gif_enc_rgb8_5f() {
    check_gif("gif_64x48_rgb8_5f");
}

#[test]
fn gif_enc_bgr8_5f() {
    check_gif("gif_64x48_bgr8_5f");
}

#[test]
fn gif_enc_gray8_5f() {
    check_gif("gif_64x48_gray8_5f");
}

#[test]
fn gif_enc_rgb4byte_5f() {
    check_gif("gif_64x48_rgb4byte_5f");
}

#[test]
fn gif_enc_bgr4byte_5f() {
    check_gif("gif_64x48_bgr4byte_5f");
}

#[test]
fn gif_enc_no_global_palette() {
    check_gif("gif_64x48_rgb8_noglobal");
}

#[test]
fn gif_enc_no_offsetting_transdiff() {
    check_gif("gif_64x48_rgb8_noflags");
}

#[test]
fn gif_enc_gifimage() {
    check_gif("gif_64x48_rgb8_image");
}

#[test]
fn gif_enc_static_frames_crop() {
    check_gif("gif_32x24_static_2f");
}

#[test]
fn gif_enc_pal8_5f() {
    check_gif("gif_64x48_pal8_5f");
}

#[test]
fn gif_enc_pal8_changing_palette() {
    check_gif("gif_64x48_pal8_altpal");
}

#[test]
fn gif_enc_rgb8_odd_size() {
    check_gif("gif_64x48_rgb8_odd");
}

#[test]
fn gif_enc_pal8_translucent() {
    // alpha-0 palette entry: transparent-index crop + BACKGROUND disposal
    check_gif("gif_64x48_pal8_alpha");
}

#[test]
fn gif_enc_pal8_translucent_no_global_palette() {
    // same, plus local palette shrinking and map[] remapping
    check_gif("gif_64x48_pal8_alpha_noglobal");
}

#[test]
fn gif_enc_rejects_unsupported() {
    let mut p = AVCodecParameters::new(0, AV_CODEC_ID_GIF);
    p.width = 16;
    p.height = 16;
    p.format = AV_PIX_FMT_RGB24;
    let mut enc = GifEncoder::new();
    assert_eq!(enc.open(&p).unwrap_err(), rustmpeg_util::AVERROR_INVALIDDATA);
}
