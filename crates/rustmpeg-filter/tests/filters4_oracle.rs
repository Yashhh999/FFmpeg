//! Oracle differential for the filters4 filters (eq/hue/hqdn3d/atempo).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg (9.1)
//! in `C:\Users\gupta\AppData\Local\Temp\opencode\w55_filters`:
//!
//! * video: `testsrc=size=16x12:rate=1` converted to the yuv420p / gray /
//!   yuv420p10le input, then the matching `-vf` run to rawvideo.
//! * audio: 0.2 s 440 Hz sine at 44100 Hz (f32le / s16le), then the matching
//!   `-af atempo` run (f32le in/out, s16le in/out).
//!
//! Video comparisons are byte-exact; atempo f32 is max-abs-error <= 1e-5 and
//! atempo s16 is byte-exact.

use rustmpeg_filter::create_filter;
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

// ---------------------------------------------------------------- video

const IN_YUV420P: &[u8] = include_bytes!("fixtures/f4_in_yuv420p.raw");
const IN_GRAY: &[u8] = include_bytes!("fixtures/f4_in_gray.raw");
const IN_YUV420P10: &[u8] = include_bytes!("fixtures/f4_in_yuv420p10le.raw");
const IN_YUV420P_2F: &[u8] = include_bytes!("fixtures/f4_in_yuv420p_2f.raw");
const IN_YUV444P: &[u8] = include_bytes!("fixtures/f4_in_yuv444p.raw");
const IN_YUVA420P: &[u8] = include_bytes!("fixtures/f4_in_yuva420p.raw");

const EQ_PROCESS_YUV420P: &[u8] = include_bytes!("fixtures/f4_eq_process_yuv420p.raw");
const EQ_LUT_YUV420P: &[u8] = include_bytes!("fixtures/f4_eq_lut_yuv420p.raw");
const EQ_GRAY: &[u8] = include_bytes!("fixtures/f4_eq_gray.raw");
const EQ_NEGCONTRAST_YUV420P: &[u8] = include_bytes!("fixtures/f4_eq_negcontrast_yuv420p.raw");
const EQ_YUVA420P: &[u8] = include_bytes!("fixtures/f4_eq_yuva420p.raw");
const HUE_YUV420P: &[u8] = include_bytes!("fixtures/f4_hue_yuv420p.raw");
const HUE_YUV444P: &[u8] = include_bytes!("fixtures/f4_hue_yuv444p.raw");
const HUE_10BIT: &[u8] = include_bytes!("fixtures/f4_hue_10bit.raw");
const HQDN3D_YUV420P: &[u8] = include_bytes!("fixtures/f4_hqdn3d_yuv420p.raw");
const HQDN3D_10BIT: &[u8] = include_bytes!("fixtures/f4_hqdn3d_10bit.raw");
const HQDN3D_2F: &[u8] = include_bytes!("fixtures/f4_hqdn3d_2f.raw");

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

fn plane_dims(d: &rustmpeg_util::PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !alpha {
        if d.log2_chroma_w > 0 {
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

fn plane_step(d: &rustmpeg_util::PixDesc, p: usize) -> usize {
    (((d.comp[p].depth + 7) / 8).max(1)) as usize
}

/// Build a frame from tightly-packed rawvideo bytes (plane order).
fn video_frame(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(d) {
        let (pw, ph) = plane_dims(d, w, h, p);
        let row = pw * plane_step(d, p);
        let size = row * ph;
        f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + size]));
        f.linesize[p] = row as i32;
        off += size;
    }
    assert_eq!(off, raw.len(), "rawvideo size mismatch");
    f
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let mut out = Vec::new();
    for p in 0..plane_count(d) {
        let (pw, ph) = plane_dims(d, f.width, f.height, p);
        let step = plane_step(d, p);
        let ls = if f.linesize[p] > 0 {
            f.linesize[p] as usize
        } else {
            pw * step
        };
        let data = f.plane(p);
        for r in 0..ph {
            out.extend_from_slice(&data[r * ls..r * ls + pw * step]);
        }
    }
    out
}

fn run_video(spec: &str, frame: AVFrame) -> AVFrame {
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = frame.width;
    link.h = frame.height;
    link.format = frame.format;
    flt.configure(&link).expect("configure");
    flt.filter_frame(&link, frame).expect("filter_frame")
}

fn run_video_many(spec: &str, frames: &[AVFrame]) -> Vec<AVFrame> {
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = frames[0].width;
    link.h = frames[0].height;
    link.format = frames[0].format;
    flt.configure(&link).expect("configure");
    frames
        .iter()
        .map(|f| flt.filter_frame(&link, f.clone()).expect("filter_frame"))
        .collect()
}

// ---------------------------------------------------------------- audio

const IN_SINE44K_F32: &[u8] = include_bytes!("fixtures/f4_in_sine44k_f32.raw");
const IN_SINE44K_S16: &[u8] = include_bytes!("fixtures/f4_in_sine44k_s16.raw");
const ATEMPO_08_F32: &[u8] = include_bytes!("fixtures/f4_atempo_08_f32.raw");
const ATEMPO_15_F32: &[u8] = include_bytes!("fixtures/f4_atempo_15_f32.raw");
const ATEMPO_08_S16: &[u8] = include_bytes!("fixtures/f4_atempo_08_s16.raw");

fn audio_frame(raw: &[u8], fmt: i32, rate: i32) -> AVFrame {
    let bps = rustmpeg_util::av_get_bytes_per_sample(fmt) as usize;
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = 1;
    f.channel_layout = 1 << 2;
    f.sample_rate = rate;
    f.nb_samples = (raw.len() / bps) as i32;
    f.pts = 0;
    f.time_base = AVRational::new(1, rate);
    f.linesize[0] = raw.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f
}

/// Filter the whole input, then drain with an empty frame (upstream
/// request_frame/EOF flush), concatenating the output planes.
fn run_atempo(spec: &str, raw: &[u8], fmt: i32, rate: i32) -> Vec<u8> {
    let bps = rustmpeg_util::av_get_bytes_per_sample(fmt) as usize;
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = fmt;
    link.sample_rate = rate;
    link.channels = 1;
    link.time_base = AVRational::new(1, rate);
    flt.configure(&link).expect("configure");

    let f = audio_frame(raw, fmt, rate);
    let o1 = flt.filter_frame(&link, f).expect("filter_frame");

    let mut e = AVFrame::new();
    e.format = fmt;
    e.channels = 1;
    e.channel_layout = 1 << 2;
    e.sample_rate = rate;
    e.nb_samples = 0;
    e.pts = o1.nb_samples as i64;
    e.time_base = AVRational::new(1, rate);
    let o2 = flt.filter_frame(&link, e).expect("drain");

    let mut out = Vec::new();
    for o in [&o1, &o2] {
        out.extend_from_slice(&o.plane(0)[..o.nb_samples as usize * bps]);
    }
    out
}

fn max_abs_err_f32(out: &[u8], expected: &[u8]) -> f64 {
    assert_eq!(out.len(), expected.len(), "f32 output length");
    let mut maxe = 0f64;
    for i in 0..out.len() / 4 {
        let a = f32::from_le_bytes([out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]]);
        let b = f32::from_le_bytes([
            expected[4 * i],
            expected[4 * i + 1],
            expected[4 * i + 2],
            expected[4 * i + 3],
        ]);
        maxe = maxe.max((a as f64 - b as f64).abs());
    }
    maxe
}

// ---------------------------------------------------------------- tests

#[test]
fn oracle_eq_process_yuv420p_exact() {
    let out = run_video(
        "eq=contrast=1.5:brightness=0.1",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), EQ_PROCESS_YUV420P);
}

#[test]
fn oracle_eq_lut_yuv420p_exact() {
    let out = run_video(
        "eq=contrast=1.3:brightness=0.08:saturation=1.4:gamma=1.2:gamma_weight=0.7",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), EQ_LUT_YUV420P);
}

#[test]
fn oracle_eq_negcontrast_yuv420p_exact() {
    let out = run_video(
        "eq=contrast=-1",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), EQ_NEGCONTRAST_YUV420P);
}

#[test]
fn eq_and_hue_defaults_are_identity() {
    let f = video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P);
    assert_eq!(frame_to_raw(&run_video("eq", f.clone())), IN_YUV420P);
    assert_eq!(frame_to_raw(&run_video("hue", f)), IN_YUV420P);
}

#[test]
fn hqdn3d_defaults_match_explicit() {
    let out = run_video(
        "hqdn3d",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), HQDN3D_YUV420P);
}

#[test]
fn oracle_eq_gray_exact() {
    let out = run_video(
        "eq=contrast=0.8:brightness=-0.05",
        video_frame(AV_PIX_FMT_GRAY8, 16, 12, IN_GRAY),
    );
    assert_eq!(frame_to_raw(&out), EQ_GRAY);
}

#[test]
fn oracle_eq_yuva_alpha_copy_exact() {
    let out = run_video(
        "eq=contrast=1.4:brightness=0.05:saturation=1.2",
        video_frame(AV_PIX_FMT_YUVA420P, 16, 12, IN_YUVA420P),
    );
    assert_eq!(frame_to_raw(&out), EQ_YUVA420P);
}

#[test]
fn oracle_hue_yuv420p_exact() {
    let out = run_video(
        "hue=h=60:s=1.5:b=0.1",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), HUE_YUV420P);
}

#[test]
fn oracle_hue_yuv444p_exact() {
    let out = run_video(
        "hue=h=30:s=0.8:b=-0.05",
        video_frame(AV_PIX_FMT_YUV444P, 16, 12, IN_YUV444P),
    );
    assert_eq!(frame_to_raw(&out), HUE_YUV444P);
}

#[test]
fn oracle_hue_10bit_exact() {
    let out = run_video(
        "hue=h=45:s=1.2:b=0.05",
        video_frame(AV_PIX_FMT_YUV420P10LE, 16, 12, IN_YUV420P10),
    );
    assert_eq!(frame_to_raw(&out), HUE_10BIT);
}

#[test]
fn oracle_hqdn3d_yuv420p_exact() {
    let out = run_video(
        "hqdn3d=4:3:6:4.5",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), HQDN3D_YUV420P);
}

#[test]
fn oracle_hqdn3d_10bit_exact() {
    let out = run_video(
        "hqdn3d=4:3:6:4.5",
        video_frame(AV_PIX_FMT_YUV420P10LE, 16, 12, IN_YUV420P10),
    );
    assert_eq!(frame_to_raw(&out), HQDN3D_10BIT);
}

#[test]
fn oracle_hqdn3d_two_frames_exact() {
    let per = IN_YUV420P_2F.len() / 2;
    let frames = [
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, &IN_YUV420P_2F[..per]),
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, &IN_YUV420P_2F[per..]),
    ];
    let outs = run_video_many(
        "hqdn3d=luma_spatial=10:chroma_spatial=8:luma_tmp=12:chroma_tmp=9",
        &frames,
    );
    let mut got = Vec::new();
    for o in &outs {
        got.extend_from_slice(&frame_to_raw(o));
    }
    assert_eq!(got, HQDN3D_2F);
}

#[test]
fn oracle_atempo_08_f32() {
    let out = run_atempo("atempo=0.8", IN_SINE44K_F32, AV_SAMPLE_FMT_FLT, 44100);
    let e = max_abs_err_f32(&out, ATEMPO_08_F32);
    assert!(e <= 1e-5, "atempo 0.8 f32 max abs err {e}");
}

#[test]
fn oracle_atempo_08_f32_planar() {
    // mono FLTP takes the planar gather/scatter path
    let out = run_atempo("atempo=0.8", IN_SINE44K_F32, AV_SAMPLE_FMT_FLTP, 44100);
    let e = max_abs_err_f32(&out, ATEMPO_08_F32);
    assert!(e <= 1e-5, "atempo 0.8 fltp max abs err {e}");
}

#[test]
fn oracle_atempo_15_f32() {
    let out = run_atempo("atempo=1.5", IN_SINE44K_F32, AV_SAMPLE_FMT_FLT, 44100);
    let e = max_abs_err_f32(&out, ATEMPO_15_F32);
    assert!(e <= 1e-5, "atempo 1.5 f32 max abs err {e}");
}

#[test]
fn oracle_atempo_08_s16_exact() {
    let out = run_atempo("atempo=0.8", IN_SINE44K_S16, AV_SAMPLE_FMT_S16, 44100);
    assert_eq!(out, ATEMPO_08_S16);
}
