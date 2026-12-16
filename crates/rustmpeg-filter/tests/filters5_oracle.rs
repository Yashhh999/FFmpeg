//! Oracle differential for the filters5 filters (unsharp/gblur/compand/aecho).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg (9.1)
//! in `C:\Users\gupta\AppData\Local\Temp\opencode\w56_filters`:
//!
//! * video: `testsrc=size=16x12:rate=1` converted to the yuv420p / yuv422p /
//!   yuva420p / yuv420p10le / gbrp / gray / grayf32 input, then the matching
//!   `-vf` run to rawvideo. gblur fixtures are generated with `-cpuflags 0`:
//!   the system build's x86 SIMD blur path differs from the C reference in
//!   the first 8 columns of every row, and the port follows the C code.
//! * audio: 0.2 s 440 Hz sine at 44100 Hz (f32le), then the matching
//!   `-af compand` / `-af aecho` run to f32le; a 0.05 s s16le sine for the
//!   s16 echo path.
//!
//! Video comparisons are byte-exact; audio is compared as max-abs-error
//! (f32 target <= 1e-6, s16 byte-exact).

use rustmpeg_filter::create_filter;
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

// ---------------------------------------------------------------- video

const IN_YUV420P: &[u8] = include_bytes!("fixtures/f5_in_yuv420p.raw");
const IN_YUV422P: &[u8] = include_bytes!("fixtures/f5_in_yuv422p.raw");
const IN_YUVA420P: &[u8] = include_bytes!("fixtures/f5_in_yuva420p.raw");
const IN_YUV420P10: &[u8] = include_bytes!("fixtures/f5_in_yuv420p10le.raw");
const IN_GBRP: &[u8] = include_bytes!("fixtures/f5_in_gbrp.raw");
const IN_GRAY: &[u8] = include_bytes!("fixtures/f5_in_gray.raw");
const IN_GRAYF32: &[u8] = include_bytes!("fixtures/f5_in_grayf32.raw");

const UNSHARP_YUV420P: &[u8] = include_bytes!("fixtures/f5_unsharp_yuv420p.raw");
const UNSHARP_YUV422P: &[u8] = include_bytes!("fixtures/f5_unsharp_yuv422p.raw");
const UNSHARP_YUVA420P: &[u8] = include_bytes!("fixtures/f5_unsharp_yuva420p.raw");
const UNSHARP_10BIT: &[u8] = include_bytes!("fixtures/f5_unsharp_10bit.raw");

const GBLUR_YUV420P: &[u8] = include_bytes!("fixtures/f5_gblur_yuv420p.raw");
const GBLUR_YUV422P: &[u8] = include_bytes!("fixtures/f5_gblur_yuv422p.raw");
const GBLUR_GRAY: &[u8] = include_bytes!("fixtures/f5_gblur_gray.raw");
const GBLUR_GBRP: &[u8] = include_bytes!("fixtures/f5_gblur_gbrp.raw");
const GBLUR_10BIT: &[u8] = include_bytes!("fixtures/f5_gblur_10bit.raw");
const GBLUR_GRAYF32: &[u8] = include_bytes!("fixtures/f5_gblur_grayf32.raw");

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
    (((d.comp[p.min(3)].depth + 7) / 8).max(1)) as usize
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

// ---------------------------------------------------------------- audio

const IN_SINE_F32: &[u8] = include_bytes!("fixtures/f5_in_sine44k_f32.raw");
const IN_SINE_S16: &[u8] = include_bytes!("fixtures/f5_in_sine44k_s16.raw");
const COMPAND_OUT: &[u8] = include_bytes!("fixtures/f5_compand_out.raw");
const COMPAND_DELAY_OUT: &[u8] = include_bytes!("fixtures/f5_compand_delay_out.raw");
const AECHO_OUT: &[u8] = include_bytes!("fixtures/f5_aecho_out.raw");
const AECHO_S16_OUT: &[u8] = include_bytes!("fixtures/f5_aecho_s16_out.raw");

fn audio_frame(raw: &[u8], fmt: i32, rate: i32, channels: i32) -> AVFrame {
    let bps = rustmpeg_util::av_get_bytes_per_sample(fmt) as usize;
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = channels;
    f.channel_layout = (1u64 << channels) - 1;
    f.sample_rate = rate;
    f.nb_samples = (raw.len() / (bps * channels as usize)) as i32;
    f.pts = 0;
    f.time_base = AVRational::new(1, rate);
    f.linesize[0] = raw.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f
}

/// Filter the whole input, then drain with an empty frame (upstream
/// request_frame/EOF flush), concatenating the output.
fn run_audio(spec: &str, raw: &[u8], fmt: i32, rate: i32) -> Vec<u8> {
    let bps = rustmpeg_util::av_get_bytes_per_sample(fmt) as usize;
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = fmt;
    link.sample_rate = rate;
    link.channels = 1;
    link.time_base = AVRational::new(1, rate);
    flt.configure(&link).expect("configure");

    let f = audio_frame(raw, fmt, rate, 1);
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

/// Filter a whole input split into several frames, then drain with an empty
/// frame, concatenating the output (delay-line state must persist).
fn run_audio_frames(spec: &str, frames: &[&[u8]], fmt: i32, rate: i32) -> Vec<u8> {
    let bps = rustmpeg_util::av_get_bytes_per_sample(fmt) as usize;
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = fmt;
    link.sample_rate = rate;
    link.channels = 1;
    link.time_base = AVRational::new(1, rate);
    flt.configure(&link).expect("configure");

    let mut out = Vec::new();
    let mut pts = 0i64;
    for raw in frames {
        let mut f = audio_frame(raw, fmt, rate, 1);
        f.pts = pts;
        pts += f.nb_samples as i64;
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&o.plane(0)[..o.nb_samples as usize * bps]);
    }

    let mut e = AVFrame::new();
    e.format = fmt;
    e.channels = 1;
    e.channel_layout = 1 << 2;
    e.sample_rate = rate;
    e.nb_samples = 0;
    e.pts = pts;
    e.time_base = AVRational::new(1, rate);
    let o2 = flt.filter_frame(&link, e).expect("drain");
    out.extend_from_slice(&o2.plane(0)[..o2.nb_samples as usize * bps]);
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
fn oracle_unsharp_yuv420p_exact() {
    let out = run_video(
        "unsharp=5:5:1.0:5:5:0.5",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), UNSHARP_YUV420P);
}

#[test]
fn oracle_unsharp_yuv422p_exact() {
    let out = run_video(
        "unsharp=luma_msize_x=7:luma_msize_y=5:luma_amount=1.2:chroma_msize_x=5:chroma_msize_y=7:chroma_amount=1.0",
        video_frame(AV_PIX_FMT_YUV422P, 16, 12, IN_YUV422P),
    );
    assert_eq!(frame_to_raw(&out), UNSHARP_YUV422P);
}

#[test]
fn oracle_unsharp_yuva_alpha_exact() {
    let out = run_video(
        "unsharp=5:5:1.0:5:5:0.5:5:5:1.2",
        video_frame(AV_PIX_FMT_YUVA420P, 16, 12, IN_YUVA420P),
    );
    assert_eq!(frame_to_raw(&out), UNSHARP_YUVA420P);
}

#[test]
fn oracle_unsharp_10bit_exact() {
    let out = run_video(
        "unsharp=5:5:1.0:3:3:0.4",
        video_frame(AV_PIX_FMT_YUV420P10LE, 16, 12, IN_YUV420P10),
    );
    assert_eq!(frame_to_raw(&out), UNSHARP_10BIT);
}

#[test]
fn unsharp_defaults_blur_only_luma() {
    // chroma_amount defaults to 0: chroma planes are copied untouched.
    let f = video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P);
    let out = run_video("unsharp", f.clone());
    let i = 16 * 12;
    assert_eq!(&frame_to_raw(&out)[i..], &IN_YUV420P[i..]);
}

#[test]
fn oracle_gblur_yuv420p_exact() {
    let out = run_video(
        "gblur=sigma=1.5",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), GBLUR_YUV420P);
}

#[test]
fn oracle_gblur_yuv422p_steps_exact() {
    let out = run_video(
        "gblur=sigma=2.0:sigmaV=0.8:steps=2",
        video_frame(AV_PIX_FMT_YUV422P, 16, 12, IN_YUV422P),
    );
    assert_eq!(frame_to_raw(&out), GBLUR_YUV422P);
}

#[test]
fn oracle_gblur_gray_exact() {
    let out = run_video(
        "gblur=sigma=1.2:steps=3",
        video_frame(AV_PIX_FMT_GRAY8, 16, 12, IN_GRAY),
    );
    assert_eq!(frame_to_raw(&out), GBLUR_GRAY);
}

#[test]
fn oracle_gblur_gbrp_planes_exact() {
    let out = run_video(
        "gblur=sigma=1.5:planes=5",
        video_frame(AV_PIX_FMT_GBRP, 16, 12, IN_GBRP),
    );
    assert_eq!(frame_to_raw(&out), GBLUR_GBRP);
}

#[test]
fn oracle_gblur_10bit_exact() {
    let out = run_video(
        "gblur=sigma=1.5",
        video_frame(AV_PIX_FMT_YUV420P10LE, 16, 12, IN_YUV420P10),
    );
    assert_eq!(frame_to_raw(&out), GBLUR_10BIT);
}

#[test]
fn oracle_gblur_grayf32_exact() {
    let out = run_video(
        "gblur=sigma=1.5",
        video_frame(rustmpeg_util::av_pix_fmt_from_name("grayf32le").unwrap(), 16, 12, IN_GRAYF32),
    );
    assert_eq!(frame_to_raw(&out), GBLUR_GRAYF32);
}

#[test]
fn oracle_compand_f32() {
    let out = run_audio(
        "compand=attacks=0.02:decays=0.1:points=-70/-70|-50/-15|1/0",
        IN_SINE_F32,
        AV_SAMPLE_FMT_FLTP,
        44100,
    );
    let e = max_abs_err_f32(&out, COMPAND_OUT);
    eprintln!("compand f32 max abs err {e}");
    assert!(e <= 1e-6, "compand f32 max abs err {e}");
}

#[test]
fn oracle_compand_delay_f32() {
    let out = run_audio(
        "compand=attacks=0.02:decays=0.1:points=-70/-70|-50/-15|1/0:soft-knee=6:delay=0.005",
        IN_SINE_F32,
        AV_SAMPLE_FMT_FLTP,
        44100,
    );
    let e = max_abs_err_f32(&out, COMPAND_DELAY_OUT);
    eprintln!("compand delay f32 max abs err {e}");
    assert!(e <= 1e-6, "compand delay f32 max abs err {e}");
}

#[test]
fn oracle_aecho_f32() {
    let out = run_audio(
        "aecho=0.6:0.3:10|25:0.5|0.3",
        IN_SINE_F32,
        AV_SAMPLE_FMT_FLTP,
        44100,
    );
    let e = max_abs_err_f32(&out, AECHO_OUT);
    eprintln!("aecho f32 max abs err {e}");
    assert!(e <= 1e-6, "aecho f32 max abs err {e}");
}

#[test]
fn oracle_aecho_f32_multiframe() {
    // same delay-line result when the input arrives in several frames
    let mid = IN_SINE_F32.len() / 3 / 4 * 4; // multiple of the f32 sample size
    let frames: [&[u8]; 3] = [
        &IN_SINE_F32[..mid],
        &IN_SINE_F32[mid..2 * mid],
        &IN_SINE_F32[2 * mid..],
    ];
    let out = run_audio_frames("aecho=0.6:0.3:10|25:0.5|0.3", &frames, AV_SAMPLE_FMT_FLTP, 44100);
    let e = max_abs_err_f32(&out, AECHO_OUT);
    eprintln!("aecho f32 multiframe max abs err {e}");
    assert!(e <= 1e-6, "aecho f32 multiframe max abs err {e}");
}

#[test]
fn oracle_compand_delay_f32_multiframe() {
    let mid = IN_SINE_F32.len() / 2 / 4 * 4;
    let frames: [&[u8]; 2] = [&IN_SINE_F32[..mid], &IN_SINE_F32[mid..]];
    let out = run_audio_frames(
        "compand=attacks=0.02:decays=0.1:points=-70/-70|-50/-15|1/0:soft-knee=6:delay=0.005",
        &frames,
        AV_SAMPLE_FMT_FLTP,
        44100,
    );
    let e = max_abs_err_f32(&out, COMPAND_DELAY_OUT);
    eprintln!("compand delay f32 multiframe max abs err {e}");
    assert!(e <= 1e-6, "compand delay f32 multiframe max abs err {e}");
}

#[test]
fn oracle_aecho_s16_exact() {
    let out = run_audio(
        "aecho=0.6:0.3:10|25:0.5|0.3",
        IN_SINE_S16,
        AV_SAMPLE_FMT_S16,
        44100,
    );
    assert_eq!(out, AECHO_S16_OUT);
}
