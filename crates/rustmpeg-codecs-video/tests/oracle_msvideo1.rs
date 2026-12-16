//! Standalone oracle tests for the MS Video-1 decoder and encoder.
//!
//! Every fixture under `tests/msvideo1/` was produced with system ffmpeg 9.1
//! and stores the exact bytes on both sides of the comparison, so no ffmpeg
//! binary is needed at test time:
//!
//! * `enc_*.hex`   raw RGB555 input frames fed to FFmpeg's `msvideo1`
//!   encoder plus the encoded packets and `AV_PKT_FLAG_KEY` bits. The
//!   `enc_64x48` fixture was cross-checked against the task's
//!   `-pix_fmt pal8 -c:v msvideo1` command: the CLI auto-selects RGB555 for
//!   this encoder, and re-encoding the captured RGB555 frames reproduces
//!   those packets byte-identically.
//! * `dec_*.hex`   packets plus the exact frames system ffmpeg 9.1 decoded
//!   (RGB555 for 16-bit streams; for PAL8 streams the rawvideo output is
//!   `plane + 1024-byte palette` per frame, so the palette is compared too).
//!
//! The PAL8 streams are hand-crafted AVIs (8 bpp `MSVC` with a palette in
//! `strf`) covering skip / 1-colour / 2-colour / 8-colour blocks, skips that
//! cross block rows, a fully skipped frame and a packet truncated inside a
//! block. AVI demuxing supplies the raw palette as extradata and the first
//! packet as `AV_PKT_DATA_PALETTE` side data (alpha forced to 0xFF), exactly
//! as system ffmpeg saw them.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MSVIDEO1, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::msvideo1::{Msvideo1Decoder, AV_PKT_DATA_PALETTE, AVPALETTE_SIZE};
use rustmpeg_codecs_video::msvideo1_enc::Msvideo1Encoder;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555};
use rustmpeg_util::{
    pkt_flag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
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

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn read_fixture(name: &str) -> Vec<(String, String)> {
    let path = format!(
        "{}/tests/msvideo1/{name}.hex",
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
// Encoder
// ---------------------------------------------------------------------------

struct EncCase {
    name: String,
    w: usize,
    h: usize,
    frames: usize,
    keyint_min: i32,
    input: Vec<u8>,
    pkts: Vec<Vec<u8>>,
    flags: Vec<i32>,
    #[allow(dead_code)]
    cmds: Vec<String>,
}

fn load_enc(name: &str) -> EncCase {
    let mut c = EncCase {
        name: name.to_string(),
        w: 0,
        h: 0,
        frames: 0,
        keyint_min: 0,
        input: Vec::new(),
        pkts: Vec::new(),
        flags: Vec::new(),
        cmds: Vec::new(),
    };
    for (k, v) in read_fixture(name) {
        match k.as_str() {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "frames" => c.frames = v.parse().unwrap(),
            "keyint_min" => c.keyint_min = v.parse().unwrap(),
            "in" => c.input = unhex(&v),
            "pkt" => c.pkts.push(unhex(&v)),
            "flags" => c.flags.push(v.parse().unwrap()),
            k if k.starts_with("cmd") => c.cmds.push(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.h > 0 && c.frames > 0, "{name}: bad fixture");
    assert_eq!(c.pkts.len(), c.frames, "{name}: pkt count");
    assert_eq!(c.flags.len(), c.frames, "{name}: flags count");
    assert_eq!(c.input.len(), c.frames * c.w * c.h * 2, "{name}: in size");
    c
}

/// One RGB555 frame with `stride` bytes per row (tight when `stride == w*2`).
fn rgb555_frame(w: usize, h: usize, stride: usize, raw: &[u8]) -> AVFrame {
    assert!(stride >= w * 2);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGB555;
    f.width = w as i32;
    f.height = h as i32;
    f.linesize[0] = stride as i32;
    if stride == w * 2 {
        f.buf[0] = Some(AVBuffer::from_bytes(raw));
    } else {
        let mut padded = vec![0xEEu8; stride * h];
        for y in 0..h {
            padded[y * stride..y * stride + w * 2].copy_from_slice(&raw[y * w * 2..(y + 1) * w * 2]);
        }
        f.buf[0] = Some(AVBuffer::from_bytes(&padded));
    }
    f
}

fn check_enc(name: &str, pad: usize) {
    let c = load_enc(name);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSVIDEO1);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = AV_PIX_FMT_RGB555;
    let mut enc = Msvideo1Encoder::with_keyint_min(c.keyint_min);
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    assert_eq!(enc.bits_per_coded_sample, 16, "{}: bpp", c.name);

    let frame_bytes = c.w * c.h * 2;
    for fi in 0..c.frames {
        let raw = &c.input[fi * frame_bytes..(fi + 1) * frame_bytes];
        let mut frame = rgb555_frame(c.w, c.h, c.w * 2 + pad, raw);
        frame.pts = fi as i64;
        frame.pkt_duration = 1;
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
        assert_eq!(
            pkt.flags & pkt_flag::KEY != 0,
            c.flags[fi] != 0,
            "{}: packet {fi} KEY",
            c.name
        );
        assert_eq!(pkt.pts, fi as i64, "{}: pts", c.name);
        assert_eq!(pkt.dts, fi as i64, "{}: dts", c.name);
        assert_eq!(pkt.duration, 1, "{}: duration", c.name);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn msvideo1_enc_64x48() {
    check_enc("enc_64x48", 0);
}

#[test]
fn msvideo1_enc_68x52_non_aligned_width() {
    check_enc("enc_68x52", 0);
}

#[test]
fn msvideo1_enc_20x12() {
    check_enc("enc_20x12", 0);
}

#[test]
fn msvideo1_enc_gradient() {
    check_enc("enc_gradient_64x48", 0);
}

#[test]
fn msvideo1_enc_static_skip_runs() {
    // 192x144 = 1728 blocks: a fully skipped frame emits one SKIPS_MAX run.
    check_enc("enc_static_192x144", 0);
}

#[test]
fn msvideo1_enc_keyint_min() {
    check_enc("enc_keyint_64x48", 0);
}

#[test]
fn msvideo1_enc_padded_linesize() {
    check_enc("enc_64x48", 32);
}

#[test]
fn msvideo1_enc_rejects_bad_params() {
    let mut enc = Msvideo1Encoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSVIDEO1);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_PAL8;
    assert_eq!(enc.open(&par).unwrap_err(), -22, "non-RGB555 input");

    par.format = AV_PIX_FMT_RGB555;
    par.width = 0;
    assert_eq!(enc.open(&par).unwrap_err(), -22, "zero width");

    par.width = 17; // not a multiple of 4 -> encode_init returns -1
    assert_eq!(enc.open(&par).unwrap_err(), -1);

    par.width = 16;
    par.height = 18;
    assert_eq!(enc.open(&par).unwrap_err(), -1);

    // av_image_check_size failure -> -1
    par.width = 100_000;
    par.height = 92_000;
    assert_eq!(enc.open(&par).unwrap_err(), -1);

    par.width = 16;
    par.height = 16;
    assert!(enc.open(&par).is_ok());
}

#[test]
fn msvideo1_enc_rejects_bad_linesize() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSVIDEO1);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_RGB555;
    let mut enc = Msvideo1Encoder::new();
    enc.open(&par).unwrap();

    let mut f = rgb555_frame(16, 16, 32, &[0u8; 16 * 16 * 2]);
    f.linesize[0] = -32;
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);

    let mut f = rgb555_frame(16, 16, 32, &[0u8; 16 * 16 * 2]);
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 16])); // too short
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

struct DecCase {
    name: String,
    w: usize,
    h: usize,
    bpp: i32,
    frames: usize,
    pkts: Vec<Vec<u8>>,
    pal: Vec<u8>,
    palside: Vec<u8>,
    refdata: Vec<u8>,
}

fn load_dec(name: &str) -> DecCase {
    let mut c = DecCase {
        name: name.to_string(),
        w: 0,
        h: 0,
        bpp: 0,
        frames: 0,
        pkts: Vec::new(),
        pal: Vec::new(),
        palside: Vec::new(),
        refdata: Vec::new(),
    };
    for (k, v) in read_fixture(name) {
        match k.as_str() {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "bpp" => c.bpp = v.parse().unwrap(),
            "frames" => c.frames = v.parse().unwrap(),
            "pkt" => c.pkts.push(unhex(&v)),
            "pal" => c.pal = unhex(&v),
            "palside" => c.palside = unhex(&v),
            "ref" => c.refdata = unhex(&v),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.h > 0 && c.frames > 0, "{name}: bad fixture");
    assert_eq!(c.pkts.len(), c.frames, "{name}: pkt count");
    let frame_bytes = if c.bpp == 8 {
        c.w * c.h + AVPALETTE_SIZE
    } else {
        c.w * c.h * 2
    };
    assert_eq!(c.refdata.len(), frame_bytes * c.frames, "{name}: ref size");
    c
}

fn decoder_par(c: &DecCase) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSVIDEO1);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.bits_per_coded_sample = c.bpp;
    if c.bpp == 8 {
        par.extradata = c.pal.clone();
        par.format = AV_PIX_FMT_PAL8;
    } else {
        par.format = AV_PIX_FMT_RGB555;
    }
    par
}

fn check_dec(name: &str) {
    let c = load_dec(name);
    let mut dec = Msvideo1Decoder::new();
    dec.open(&decoder_par(&c))
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    assert_eq!(
        dec.pix_fmt(),
        if c.bpp == 8 {
            AV_PIX_FMT_PAL8
        } else {
            AV_PIX_FMT_RGB555
        },
        "{}: pix_fmt",
        c.name
    );

    let frame_bytes = if c.bpp == 8 {
        c.w * c.h + AVPALETTE_SIZE
    } else {
        c.w * c.h * 2
    };
    for fi in 0..c.frames {
        let mut pkt = AVPacket::new(&c.pkts[fi]);
        pkt.pts = fi as i64;
        pkt.duration = 1;
        if c.bpp == 8 && fi == 0 {
            // AVI demuxer: first packet carries the palette side data.
            pkt.side_data.push((AV_PKT_DATA_PALETTE, c.palside.clone()));
        }
        dec.send_packet(Some(&pkt)).unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(frame.width, c.w as i32, "{}: width", c.name);
        assert_eq!(frame.height, c.h as i32, "{}: height", c.name);
        assert_eq!(
            frame.format,
            if c.bpp == 8 {
                AV_PIX_FMT_PAL8
            } else {
                AV_PIX_FMT_RGB555
            },
            "{}: format",
            c.name
        );
        assert_eq!(frame.pts, fi as i64, "{}: pts", c.name);

        let reference = &c.refdata[fi * frame_bytes..(fi + 1) * frame_bytes];
        let stride = if c.bpp == 8 { c.w } else { c.w * 2 };
        assert_eq!(frame.linesize[0] as usize, stride, "{}: linesize", c.name);
        let plane = frame.plane(0);
        for y in 0..c.h {
            assert_eq!(
                hex(&plane[y * stride..(y + 1) * stride]),
                hex(&reference[y * stride..(y + 1) * stride]),
                "{}: frame {fi} row {y}",
                c.name
            );
        }
        if c.bpp == 8 {
            assert_eq!(frame.linesize[1] as usize, AVPALETTE_SIZE, "{}: pal ls", c.name);
            assert_eq!(
                hex(&frame.plane(1)[..AVPALETTE_SIZE]),
                hex(&reference[c.w * c.h..]),
                "{}: frame {fi} palette",
                c.name
            );
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn msvideo1_dec_64x48() {
    check_dec("dec_64x48");
}

#[test]
fn msvideo1_dec_68x52_non_aligned_width() {
    check_dec("dec_68x52");
}

#[test]
fn msvideo1_dec_20x12() {
    check_dec("dec_20x12");
}

#[test]
fn msvideo1_dec_gradient() {
    check_dec("dec_gradient_64x48");
}

#[test]
fn msvideo1_dec_static_skip_runs() {
    check_dec("dec_static_192x144");
}

#[test]
fn msvideo1_dec_keyint_min() {
    check_dec("dec_keyint_64x48");
}

#[test]
fn msvideo1_dec_rgb555_truncated_packet() {
    check_dec("dec_rgb555_trunc_64x48");
}

#[test]
fn msvideo1_dec_pal8_all_block_modes() {
    check_dec("dec_pal8_mixed_16x16");
}

#[test]
fn msvideo1_dec_pal8_20x12() {
    check_dec("dec_pal8_20x12");
}

#[test]
fn msvideo1_dec_pal8_truncated_packet() {
    check_dec("dec_pal8_trunc_16x16");
}

#[test]
fn msvideo1_dec_rejects_small_dimensions() {
    let mut dec = Msvideo1Decoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSVIDEO1);
    par.width = 2;
    par.height = 16;
    assert_eq!(dec.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    par.width = 16;
    par.height = 3;
    assert_eq!(dec.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    par.height = 4;
    assert!(dec.open(&par).is_ok());
}

#[test]
fn msvideo1_dec_packet_too_small() {
    // (256/4)*(128/4)/512 = 4: a 3-byte packet is rejected, 4 bytes decode.
    let mut dec = Msvideo1Decoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSVIDEO1);
    par.width = 256;
    par.height = 128;
    par.bits_per_coded_sample = 16;
    dec.open(&par).unwrap();

    let pkt = AVPacket::new(&[0x11, 0x80, 0x22]);
    assert_eq!(dec.send_packet(Some(&pkt)).unwrap_err(), AVERROR_INVALIDDATA);

    let pkt = AVPacket::new(&[0x11, 0x80, 0x22, 0x33]);
    assert!(dec.send_packet(Some(&pkt)).is_ok());
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.plane(0).len(), 256 * 128 * 2);
}

#[test]
fn msvideo1_dec_palette_side_data() {
    // p1 from the mixed fixture: 16x16, all block modes.
    let c = load_dec("dec_pal8_mixed_16x16");
    let p1 = &c.pkts[0];

    // Correct side data wins over extradata.
    let mut dec = Msvideo1Decoder::new();
    dec.open(&decoder_par(&c)).unwrap();
    let mut pkt = AVPacket::new(p1);
    pkt.side_data.push((AV_PKT_DATA_PALETTE, c.palside.clone()));
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(hex(&f.plane(1)[..AVPALETTE_SIZE]), hex(&c.palside));

    // Wrong size: ff_copy_palette logs and changes nothing.
    let mut dec = Msvideo1Decoder::new();
    dec.open(&decoder_par(&c)).unwrap();
    let mut pkt = AVPacket::new(p1);
    pkt.side_data.push((AV_PKT_DATA_PALETTE, vec![0xAB; 100]));
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(hex(&f.plane(1)[..AVPALETTE_SIZE]), hex(&c.pal));

    // Unknown side data type is ignored, and no side data keeps extradata.
    let mut dec = Msvideo1Decoder::new();
    dec.open(&decoder_par(&c)).unwrap();
    let mut pkt = AVPacket::new(p1);
    pkt.side_data.push((5, c.palside.clone()));
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(hex(&f.plane(1)[..AVPALETTE_SIZE]), hex(&c.pal));
}

#[test]
fn msvideo1_dec_truncation_never_panics() {
    let c = load_dec("dec_64x48");
    let pkt = &c.pkts[0];
    let mut par = decoder_par(&c);
    par.width = 64;
    par.height = 48;
    for cut in [0usize, 1, 2, 3, 5, 7, 11, 17, 31, 63, 100, pkt.len() / 2, pkt.len() - 1] {
        let mut dec = Msvideo1Decoder::new();
        dec.open(&par).unwrap();
        let p = AVPacket::new(&pkt[..cut.min(pkt.len())]);
        // No panic: either a frame or an error is fine.
        if dec.send_packet(Some(&p)).is_ok() {
            let _ = dec.receive_frame();
        }
    }
    // Arbitrary bytes, PAL8 path included.
    let mut dec = Msvideo1Decoder::new();
    let mut par = decoder_par(&load_dec("dec_pal8_mixed_16x16"));
    par.width = 16;
    par.height = 16;
    dec.open(&par).unwrap();
    let garbage: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37)).collect();
    for len in [1usize, 2, 3, 8, 16, 64] {
        let p = AVPacket::new(&garbage[..len]);
        if dec.send_packet(Some(&p)).is_ok() {
            let _ = dec.receive_frame();
        }
    }
}
