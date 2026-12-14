//! Oracle differential for the filters2 filters.
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg
//! (9.1) from a single `testsrc=size=16x12:rate=1` yuv420p frame:
//!
//! * `oracle_in_yuv420p.raw`     — the input frame (16x12, 288 bytes)
//! * `oracle_crop.raw`           — `-vf crop=8:6:4:3`       (8x6)
//! * `oracle_hflip.raw`          — `-vf hflip`              (16x12)
//! * `oracle_vflip.raw`          — `-vf vflip`              (16x12)
//! * `oracle_pad.raw`            — `-vf pad=20:16:2:2:color=black` (20x16)
//! * `oracle_transpose1.raw`     — `-vf transpose=1`        (12x16)
//!
//! Comparison is byte-exact (tolerance 0) on rawvideo planes.

use rustmpeg_filter::create_filter;
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame};

const IN_RAW: &[u8] = include_bytes!("fixtures/oracle_in_yuv420p.raw");
const CROP_RAW: &[u8] = include_bytes!("fixtures/oracle_crop.raw");
const HFLIP_RAW: &[u8] = include_bytes!("fixtures/oracle_hflip.raw");
const VFLIP_RAW: &[u8] = include_bytes!("fixtures/oracle_vflip.raw");
const PAD_RAW: &[u8] = include_bytes!("fixtures/oracle_pad.raw");
const TRANSPOSE1_RAW: &[u8] = include_bytes!("fixtures/oracle_transpose1.raw");

fn input_frame() -> AVFrame {
    // 16x12 yuv420p: Y 16x12, U/V 8x6 each.
    assert_eq!(IN_RAW.len(), 16 * 12 + 8 * 6 * 2);
    let mut f = AVFrame::new();
    f.width = 16;
    f.height = 12;
    f.format = AV_PIX_FMT_YUV420P;
    f.linesize[0] = 16;
    f.linesize[1] = 8;
    f.linesize[2] = 8;
    f.buf[0] = Some(AVBuffer::from_bytes(&IN_RAW[0..192]));
    f.buf[1] = Some(AVBuffer::from_bytes(&IN_RAW[192..240]));
    f.buf[2] = Some(AVBuffer::from_bytes(&IN_RAW[240..288]));
    f
}

/// Concatenate plane rows (respecting linesize) into rawvideo bytes for
/// a yuv420p frame.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    let mut out = Vec::new();
    let planes = [
        (f.width as usize, f.height as usize),
        (
            (f.width as usize).div_ceil(2),
            (f.height as usize).div_ceil(2),
        ),
        (
            (f.width as usize).div_ceil(2),
            (f.height as usize).div_ceil(2),
        ),
    ];
    for (i, (pw, ph)) in planes.iter().enumerate() {
        let ls = f.linesize[i] as usize;
        let data = f.plane(i);
        for r in 0..*ph {
            out.extend_from_slice(&data[r * ls..r * ls + *pw]);
        }
    }
    out
}

fn run(spec: &str, frame: AVFrame) -> AVFrame {
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = frame.width;
    link.h = frame.height;
    link.format = frame.format;
    flt.configure(&link).expect("configure");
    flt.filter_frame(&link, frame).expect("filter_frame")
}

#[test]
fn oracle_crop_exact() {
    let out = run("crop=8:6:4:3", input_frame());
    assert_eq!((out.width, out.height), (8, 6));
    assert_eq!(frame_to_raw(&out), CROP_RAW);
}

#[test]
fn oracle_hflip_exact() {
    let out = run("hflip", input_frame());
    assert_eq!((out.width, out.height), (16, 12));
    assert_eq!(frame_to_raw(&out), HFLIP_RAW);
}

#[test]
fn oracle_vflip_exact() {
    let out = run("vflip", input_frame());
    assert_eq!((out.width, out.height), (16, 12));
    assert_eq!(frame_to_raw(&out), VFLIP_RAW);
}

#[test]
fn oracle_pad_black_exact() {
    let out = run("pad=20:16:2:2:color=black", input_frame());
    assert_eq!((out.width, out.height), (20, 16));
    assert_eq!(frame_to_raw(&out), PAD_RAW);
}

#[test]
fn oracle_transpose_clock_exact() {
    let out = run("transpose=1", input_frame());
    assert_eq!((out.width, out.height), (12, 16));
    assert_eq!(frame_to_raw(&out), TRANSPOSE1_RAW);
}

#[test]
fn oracle_chain_crop_then_hflip() {
    // Chained through the graph parser: crop (with its odd y masked
    // downstream) followed by hflip must match applying hflip to the
    // oracle crop output by hand.
    let mut seed = Link::new(MEDIA_VIDEO);
    seed.w = 16;
    seed.h = 12;
    seed.format = AV_PIX_FMT_YUV420P;
    let mut graph = rustmpeg_filter::parse_chain("crop=8:6:4:3,hflip", seed).expect("parse chain");
    let out = graph.push_frame(input_frame()).expect("push frame");
    assert_eq!((out.width, out.height), (8, 6));
    // Expected: hflip of the oracle crop frame.
    let mut cf = AVFrame::new();
    cf.width = 8;
    cf.height = 6;
    cf.format = AV_PIX_FMT_YUV420P;
    cf.linesize[0] = 8;
    cf.linesize[1] = 4;
    cf.linesize[2] = 4;
    cf.buf[0] = Some(AVBuffer::from_bytes(&CROP_RAW[0..48]));
    cf.buf[1] = Some(AVBuffer::from_bytes(&CROP_RAW[48..60]));
    cf.buf[2] = Some(AVBuffer::from_bytes(&CROP_RAW[60..72]));
    let expected = frame_to_raw(&run("hflip", cf));
    assert_eq!(frame_to_raw(&out), expected.as_slice());
}
