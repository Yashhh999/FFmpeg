//! Standalone oracle test for the RPZA encoder.
//!
//! Every fixture in `tests/rpza_enc/` was produced with system ffmpeg 9.1
//! (`rpza` encoder). The `cmd` line inside each fixture records the exact
//! command that produced it; the raw input frames are the bytes fed to
//! FFmpeg's encoder (`-f rawvideo`, `AV_PIX_FMT_RGB555`), so no pixel-format
//! conversion can hide a difference.
//!
//! Checks per fixture:
//! * every encoded packet is byte-identical to FFmpeg's;
//! * packet count and `AV_PKT_FLAG_KEY` bits match (rpza never sets KEY);
//! * the 4-byte chunk header is `0xe1` + big-endian 24-bit total size.
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RPZA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::rpza::RpzaEncoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{AVBuffer, AVFrame, AVERROR_EOF};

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
    skip: i32,
    start: i32,
    cont: i32,
    sixteen: i32,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
    flags: Vec<i32>,
}

fn load(name: &str) -> Case {
    let path = format!("{}/tests/rpza_enc/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        cmd: String::new(),
        w: 0,
        h: 0,
        frames: 0,
        skip: 1,
        start: 1,
        cont: 0,
        sixteen: 1,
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
            "skip_frame_thresh" => c.skip = v.parse().unwrap(),
            "start_one_color_thresh" => c.start = v.parse().unwrap(),
            "continue_one_color_thresh" => c.cont = v.parse().unwrap(),
            "sixteen_color_thresh" => c.sixteen = v.parse().unwrap(),
            "cmd" => c.cmd = v.to_string(),
            "in" => c.input = unhex(v),
            "pkt" => c.pkts.push(unhex(v)),
            "flags" => c.flags.push(v.parse().unwrap()),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.frames > 0 && !c.pkts.is_empty(), "{name}: bad fixture");
    c
}

/// One tightly packed RGB555 frame (native u16 words, LE on this host).
fn frame_from_raw(w: usize, h: usize, raw: &[u8]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGB555;
    f.width = w as i32;
    f.height = h as i32;
    f.linesize[0] = (w * 2) as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f
}

fn check(name: &str) {
    let c = load(name);
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_RPZA);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = AV_PIX_FMT_RGB555;

    let mut enc = RpzaEncoder::with_thresholds(c.skip, c.start, c.cont, c.sixteen);
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));

    let frame_bytes = c.input.len() / c.frames;
    assert_eq!(frame_bytes, c.w * c.h * 2, "{}: input size", c.name);
    for fi in 0..c.frames {
        let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
        let frame = frame_from_raw(c.w, c.h, raw);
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
        assert_eq!(pkt.flags, c.flags[fi], "{}: packet {fi} flags", c.name);
        // chunk header: opcode 0xe1 + big-endian 24-bit length (self-inclusive)
        let d = pkt.data();
        assert_eq!(d[0], 0xe1, "{}: chunk opcode", c.name);
        let len = (u32::from(d[1]) << 16) | (u32::from(d[2]) << 8) | u32::from(d[3]);
        assert_eq!(len as usize, d.len(), "{}: chunk length field", c.name);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn rpza_enc_64x48() {
    check("rpza_64x48");
}

#[test]
fn rpza_enc_32x32() {
    check("rpza_32x32");
}

#[test]
fn rpza_enc_20x14_edge_blocks() {
    check("rpza_20x14");
}

#[test]
fn rpza_enc_solid_one_color() {
    check("rpza_solid");
}

#[test]
fn rpza_enc_static_skip_runs() {
    check("rpza_static");
}

#[test]
fn rpza_enc_gradient() {
    check("rpza_gradient");
}

#[test]
fn rpza_enc_22x19_edge_blocks() {
    check("rpza_22x19");
}

#[test]
fn rpza_enc_big_320x240() {
    check("rpza_big_320x240");
}

#[test]
fn rpza_enc_four_color_threshold_24() {
    // sixteen_color_thresh=24 makes the FOUR COLOR opcode reachable
    check("rpza_64x48_t24");
}

#[test]
fn rpza_enc_custom_thresholds() {
    check("rpza_64x48_thresholds");
}

#[test]
fn rpza_enc_rejects_other_formats() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_RPZA);
    par.width = 16;
    par.height = 16;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
    let mut enc = RpzaEncoder::new();
    assert_eq!(
        enc.open(&par).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}
