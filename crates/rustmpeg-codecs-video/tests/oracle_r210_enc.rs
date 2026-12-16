//! Standalone oracle tests for the R210 / R10K / AVRP encoders
//! (`libavcodec/r210enc.c`).
//!
//! Inputs are raw `gbrp10le` frames; references are the byte streams produced
//! by system FFmpeg 9.1 with `-c:v r210|r10k|avrp -f rawvideo`. Each case
//! asserts payload bytes, size, pts/dts/duration/time_base and KEY flag.
//! None of these encoders sets extradata. No ffmpeg at test time.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AVRP, AV_CODEC_ID_R10K, AV_CODEC_ID_R210};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_video::r210::R210Encoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP10;
use rustmpeg_util::{pkt_flag, AVBuffer, AVFrame, AVERROR_EOF};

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

fn load(name: &str) -> (i32, i32, i32, Vec<u8>, Vec<u8>) {
    let path = format!(
        "{}/tests/r210_enc/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let (mut w, mut h, mut codec, mut inp, mut pkt) = (0, 0, 0, Vec::new(), Vec::new());
    for line in txt.lines() {
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "w" => w = v.parse().unwrap(),
            "h" => h = v.parse().unwrap(),
            "codec" => {
                codec = match v {
                    "r210" => AV_CODEC_ID_R210,
                    "r10k" => AV_CODEC_ID_R10K,
                    "avrp" => AV_CODEC_ID_AVRP,
                    other => panic!("unknown codec {other}"),
                }
            }
            "in" => inp = unhex(v),
            "pkt" => pkt = unhex(v),
            _ => {}
        }
    }
    (w, h, codec, inp, pkt)
}

fn make_frame(w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let plane = (w * h * 2) as usize;
    assert_eq!(raw.len(), plane * 3);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_GBRP10;
    f.width = w;
    f.height = h;
    f.pts = 7;
    f.pkt_duration = 1;
    f.time_base = rustmpeg_util::AVRational::new(1, 5);
    for p in 0..3 {
        f.linesize[p] = w * 2;
        f.buf[p] = Some(AVBuffer::from_bytes(&raw[p * plane..(p + 1) * plane]));
    }
    f
}

fn run_case(name: &str) {
    let (w, h, codec, inp, want) = load(name);
    let mut par = AVCodecParameters::default();
    par.width = w;
    par.height = h;
    par.format = AV_PIX_FMT_GBRP10;
    par.codec_id = codec;
    let mut enc = R210Encoder::new(codec);
    enc.open(&par).unwrap();
    let frame = make_frame(w, h, &inp);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data(), &want[..], "{name}: payload mismatch");
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    assert_eq!(pkt.pts, 7, "{name}: pts");
    assert_eq!(pkt.dts, 7, "{name}: dts");
    assert_eq!(pkt.duration, 1, "{name}: duration");
    assert_eq!(pkt.time_base, rustmpeg_util::AVRational::new(1, 5));
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY, "{name}: key flag");
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    assert_eq!(enc.codec_id(), codec);
}

#[test]
fn r210_64x48() {
    run_case("r210_64x48");
}

#[test]
fn r210_50x32_aligned_padding() {
    run_case("r210_50x32");
}

#[test]
fn r10k_64x48() {
    run_case("r10k_64x48");
}

#[test]
fn avrp_64x48() {
    run_case("avrp_64x48");
}

#[test]
fn rejects_non_gbrp10_and_bad_geometry() {
    let mut par = AVCodecParameters::default();
    par.width = 64;
    par.height = 48;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    assert!(R210Encoder::new(AV_CODEC_ID_R210).open(&par).is_err());
    par.format = AV_PIX_FMT_GBRP10;
    par.height = 0;
    assert!(R210Encoder::new(AV_CODEC_ID_R210).open(&par).is_err());
}
