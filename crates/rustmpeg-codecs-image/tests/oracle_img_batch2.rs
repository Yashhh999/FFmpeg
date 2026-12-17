//! Oracle differential tests for the wave-74 image batch:
//! BRender PIX decoder, VBLE decoder, YUV4 encoder, FITS encoder.
//!
//! Fixtures were produced with system FFmpeg 9.1 (`-cpuflags 0` for the
//! decoders):
//! * `tests/brenderpix/*.pix` are the FATE `brenderpix/` samples plus crafted
//!   packets covering every pixel format; `*.raw` is the oracle `-f rawvideo`
//!   output in the decoder's native format (PAL8 raw includes the 1024-byte
//!   palette after the index plane).
//! * `tests/vble/frameN.pkt` are AVI packets extracted from the FATE sample
//!   `vble/flowers-partial-2MB.avi`; `frameN.yuv420p.raw` is the oracle
//!   decode of the first two frames.
//! * `tests/yuv4/*.hex` / `tests/fits/*.hex` carry the raw input frame and
//!   FFmpeg's encoder packet (`w`, `h`, `pix`, `in`, `pkt` keys).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_image::{BrenderPixDecoder, FitsEncoder, VbleDecoder, Yuv4Encoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

const RGB555BE: i32 = 40;
const RGB565BE: i32 = 38;

fn fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn first_diff(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: size got={} want={}", got.len(), want.len());
    if got != want {
        let fd = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!(
            "{what}: first mismatch at {fd}: got {:02x?} want {:02x?}",
            &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
            &want[fd.saturating_sub(4)..(fd + 8).min(want.len())]
        );
    }
}

// --------------------------------------------------------------- brenderpix

fn decode_brenderpix(data: &[u8]) -> AVFrame {
    let mut dec = BrenderPixDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BRENDER_PIX))
        .unwrap();
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    dec.receive_frame().unwrap()
}

fn check_brenderpix(
    name: &str,
    expected_fmt: i32,
    w: usize,
    h: usize,
    bpp: usize,
    pal: bool,
    raw_suffix: &str,
) {
    let frame = decode_brenderpix(&fixture("brenderpix", &format!("{name}.pix")));
    assert_eq!(frame.format, expected_fmt, "{name}: pixel format");
    assert_eq!(frame.width, w as i32, "{name}: width");
    assert_eq!(frame.height, h as i32, "{name}: height");
    let mut got = Vec::new();
    got.extend_from_slice(&frame.plane(0)[..w * h * bpp]);
    if pal {
        got.extend_from_slice(&frame.plane(1)[..1024]);
    }
    first_diff(
        name,
        &got,
        &fixture("brenderpix", &format!("{name}.{raw_suffix}")),
    );
}

#[test]
fn brenderpix_fate_samples() {
    check_brenderpix("gears", AV_PIX_FMT_YA8, 16, 96, 2, false, "ya8.raw");
    check_brenderpix("maximafront", RGB565BE, 128, 128, 2, false, "rgb565be.raw");
    check_brenderpix("sbwheel", RGB565BE, 128, 128, 2, false, "rgb565be.raw");
    check_brenderpix("rivrock1", AV_PIX_FMT_PAL8, 256, 256, 1, true, "pal8.raw");
    check_brenderpix("testtex", AV_PIX_FMT_PAL8, 256, 256, 1, true, "pal8.raw");
}

#[test]
fn brenderpix_all_formats_crafted() {
    check_brenderpix("crafted_f4_rgb555be", RGB555BE, 37, 23, 2, false, "raw");
    check_brenderpix("crafted_f6_rgb24", AV_PIX_FMT_RGB24, 37, 23, 3, false, "raw");
    check_brenderpix("crafted_f7_0rgb", AV_PIX_FMT_0RGB, 33, 17, 4, false, "raw");
    check_brenderpix("crafted_f8_argb", AV_PIX_FMT_ARGB, 33, 17, 4, false, "raw");
    check_brenderpix("crafted_f18_ya8", AV_PIX_FMT_YA8, 37, 23, 2, false, "raw");
    check_brenderpix("crafted_f3_pal_default", AV_PIX_FMT_PAL8, 37, 23, 1, true, "raw");
    check_brenderpix("crafted_f3_pal_explicit", AV_PIX_FMT_PAL8, 37, 23, 1, true, "raw");
}

// --------------------------------------------------------------------- vble

#[test]
fn vble_fate_sample_pixel_exact() {
    let mut dec = VbleDecoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBLE);
    par.width = 1280;
    par.height = 720;
    dec.open(&par).unwrap();
    for i in 0..2 {
        let pkt = fixture("vble", &format!("frame{i}.pkt"));
        let raw = fixture("vble", &format!("frame{i}.yuv420p.raw"));
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV420P);
        assert_eq!((f.width, f.height), (1280, 720));
        let mut got = Vec::new();
        for p in 0..3 {
            got.extend_from_slice(f.plane(p));
        }
        first_diff(&format!("vble frame {i}"), &got, &raw);
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

// ---------------------------------------------------------------- encoders

struct HexCase {
    w: i32,
    h: i32,
    fmt: i32,
    input: Vec<u8>,
    pkt: Vec<u8>,
}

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

fn load_hex(dir: &str, name: &str) -> HexCase {
    let path = format!("{}/tests/{dir}/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = HexCase {
        w: 0,
        h: 0,
        fmt: -1,
        input: Vec::new(),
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
            "pkt" => c.pkt = unhex(v),
            _ => {}
        }
    }
    assert!(c.w > 0 && c.h > 0 && c.fmt >= 0 && !c.input.is_empty() && !c.pkt.is_empty());
    c
}

fn check_yuv4(name: &str) {
    let c = load_hex("yuv4", name);
    let w = c.w as usize;
    let h = c.h as usize;
    let cw = (w + 1) / 2;
    let ch = (h + 1) / 2;
    // Single-buffer layout like av_frame_get_buffer: Y, U, V contiguous, so
    // the encoder's odd-width overreads land in the same bytes as upstream.
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    f.linesize[0] = w as i32;
    f.linesize[1] = cw as i32;
    f.linesize[2] = cw as i32;
    f.data_offset[1] = w * h;
    f.data_offset[2] = w * h + cw * ch;
    f.buf[0] = Some(AVBuffer::from_bytes(&c.input));
    let mut enc = Yuv4Encoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_YUV4);
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    enc.open(&par).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    first_diff(&format!("yuv4 {name}"), pkt.data(), &c.pkt);
}

#[test]
fn yuv4_encoder_byte_exact() {
    check_yuv4("yuv4_64x48");
    check_yuv4("yuv4_37x23");
    check_yuv4("yuv4_2x3");
    check_yuv4("yuv4_1x1");
}

fn plane_count(pix: i32) -> usize {
    match pix {
        AV_PIX_FMT_GBRP | AV_PIX_FMT_GBRP16BE_LOCAL => 3,
        AV_PIX_FMT_GBRAP | AV_PIX_FMT_GBRAP16BE_LOCAL => 4,
        _ => 1,
    }
}

const AV_PIX_FMT_GBRP16BE_LOCAL: i32 = 76;
const AV_PIX_FMT_GBRAP16BE_LOCAL: i32 = 112;

fn check_fits(name: &str) {
    let c = load_hex("fits", name);
    let w = c.w as usize;
    let h = c.h as usize;
    let nplanes = plane_count(c.fmt);
    let bits = if c.fmt == AV_PIX_FMT_GRAY16BE
        || c.fmt == AV_PIX_FMT_GBRP16BE_LOCAL
        || c.fmt == AV_PIX_FMT_GBRAP16BE_LOCAL
    {
        16
    } else {
        8
    };
    let plane_size = w * h * (bits / 8);
    assert_eq!(c.input.len(), plane_size * nplanes);
    let mut f = AVFrame::new();
    f.format = c.fmt;
    f.width = c.w;
    f.height = c.h;
    for p in 0..nplanes {
        f.linesize[p] = (w * (bits / 8)) as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&c.input[p * plane_size..(p + 1) * plane_size]));
    }
    let mut enc = FitsEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FITS);
    par.width = c.w;
    par.height = c.h;
    par.format = c.fmt;
    enc.open(&par).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    first_diff(&format!("fits {name}"), pkt.data(), &c.pkt);
}

#[test]
fn fits_encoder_byte_exact() {
    check_fits("gray8_64x48");
    check_fits("gray16be_37x23");
    check_fits("gbrp_64x48");
    check_fits("gbrap_33x17");
    check_fits("gbrp16be_33x17");
}

// ------------------------------------------------- truncation: never panic

fn lcg(seed: &mut u64) -> u8 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u8
}

#[test]
fn brenderpix_truncation_never_panics() {
    let names = [
        "gears",
        "maximafront",
        "rivrock1",
        "crafted_f3_pal_explicit",
        "crafted_f4_rgb555be",
        "crafted_f8_argb",
    ];
    for name in names {
        let data = fixture("brenderpix", &format!("{name}.pix"));
        let mut cuts: Vec<usize> = vec![0, 1, 4, 15, 16, 17, 20, 21, 24, 25, 28, 40];
        cuts.push(data.len() / 2);
        cuts.push(data.len() - 1);
        for cut in cuts {
            let mut dec = BrenderPixDecoder::new();
            dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BRENDER_PIX))
                .unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
            let _ = dec.receive_frame();
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        for _ in 0..32 {
            let len = (lcg(&mut seed) as usize) * 4;
            let mut junk: Vec<u8> = Vec::with_capacity(len);
            for _ in 0..len {
                junk.push(lcg(&mut seed));
            }
            if junk.len() >= 16 {
                junk[0..4].copy_from_slice(&0x12u32.to_be_bytes());
                junk[4..8].copy_from_slice(&0x08u32.to_be_bytes());
                junk[8..12].copy_from_slice(&0x02u32.to_be_bytes());
                junk[12..16].copy_from_slice(&0x02u32.to_be_bytes());
            }
            let mut dec = BrenderPixDecoder::new();
            dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BRENDER_PIX))
                .unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
            let _ = dec.receive_frame();
        }
    }
}

#[test]
fn vble_truncation_never_panics() {
    let data = fixture("vble", "frame0.pkt");
    let mut cuts: Vec<usize> = vec![0, 1, 3, 4, 5, 16, 64, 256, 1024];
    cuts.push(data.len() / 2);
    cuts.push(data.len() - 1);
    for cut in cuts {
        let mut dec = VbleDecoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBLE);
        par.width = 1280;
        par.height = 720;
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
        let _ = dec.receive_frame();
    }
    // garbage payloads
    let mut seed = 0xdead_beef_cafe_babeu64;
    for len in [4usize, 5, 100, 2048] {
        let mut junk = vec![1u8, 0, 0, 0];
        for _ in 0..len {
            junk.push(lcg(&mut seed));
        }
        let mut dec = VbleDecoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBLE);
        par.width = 64;
        par.height = 48;
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
        let _ = dec.receive_frame();
    }
}

#[test]
fn encoder_invalid_input_never_panics() {
    // YUV4: an empty plane set encodes as zeros (safe overread) but must not
    // panic; FITS: a plane shorter than the header promises is an error.
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 37;
    f.height = 23;
    f.linesize[0] = 37;
    f.linesize[1] = 19;
    f.linesize[2] = 19;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 4]));
    let mut enc = Yuv4Encoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_YUV4);
    par.width = 37;
    par.height = 23;
    par.format = AV_PIX_FMT_YUV420P;
    enc.open(&par).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    assert_eq!(enc.receive_packet().unwrap().data().len(), 6 * 19 * 12);

    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GBRP;
    f.width = 64;
    f.height = 48;
    f.linesize[0] = 64;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 16]));
    let mut enc = FitsEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FITS);
    par.width = 64;
    par.height = 48;
    par.format = AV_PIX_FMT_GBRP;
    enc.open(&par).unwrap();
    assert!(enc.send_frame(Some(&f)).is_err());
}
