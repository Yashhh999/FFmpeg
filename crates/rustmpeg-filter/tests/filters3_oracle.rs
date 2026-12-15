//! Oracle differential for the filters3 filters.
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg
//! (9.1) in `C:\Users\gupta\AppData\Local\Temp\opencode\w54_filters`:
//!
//! * video: one `testsrc=size=16x12:rate=1` frame converted to the
//!   yuv420p/rgb24/rgba/gray/gbrp input, then the matching `-vf` run.
//! * audio: 0.1 s 1 kHz sine at 8000 Hz (s16le) / 44100 Hz (f32le), then
//!   the matching `-af` run.
//!
//! Video comparisons are byte-exact; audio is byte-exact for s16 and
//! max-abs-error <= 1e-5 for f32.

use rustmpeg_filter::create_filter;
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

// ---------------------------------------------------------------- video

const IN_YUV420P: &[u8] = include_bytes!("fixtures/f3_in_yuv420p.raw");
const IN_RGB24: &[u8] = include_bytes!("fixtures/f3_in_rgb24.raw");
const IN_RGBA: &[u8] = include_bytes!("fixtures/f3_in_rgba.raw");
const IN_GRAY: &[u8] = include_bytes!("fixtures/f3_in_gray.raw");
const IN_GBRP: &[u8] = include_bytes!("fixtures/f3_in_gbrp.raw");

const NEG_YUV420P: &[u8] = include_bytes!("fixtures/f3_negate_yuv420p.raw");
const NEG_RGB24: &[u8] = include_bytes!("fixtures/f3_negate_rgb24.raw");
const NEG_RGBA_A1: &[u8] = include_bytes!("fixtures/f3_negate_rgba_a1.raw");
const NEG_GRAY: &[u8] = include_bytes!("fixtures/f3_negate_gray.raw");
const NEG_COMP_Y: &[u8] = include_bytes!("fixtures/f3_negate_components_y.raw");

const CLEV_RGB24: &[u8] = include_bytes!("fixtures/f3_colorlevels_rgb24.raw");
const CLEV_GBRP: &[u8] = include_bytes!("fixtures/f3_colorlevels_gbrp.raw");
const CLEV_PRESERVE_RGB24: &[u8] =
    include_bytes!("fixtures/f3_colorlevels_preserve_rgb24.raw");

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
    d.max_step[p].max(1) as usize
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

const IN_SINE8K_S16: &[u8] = include_bytes!("fixtures/f3_in_sine8k_s16.raw");
const IN_SINE44K_F32: &[u8] = include_bytes!("fixtures/f3_in_sine44k_f32.raw");

const HP_Q_S16: &[u8] = include_bytes!("fixtures/f3_highpass_q_s16.raw");
const LP_Q_S16: &[u8] = include_bytes!("fixtures/f3_lowpass_q_s16.raw");
const HP_HZ_S16: &[u8] = include_bytes!("fixtures/f3_highpass_hz_s16.raw");
const LP_OCT_S16: &[u8] = include_bytes!("fixtures/f3_lowpass_oct_s16.raw");
const HP_Q_F32: &[u8] = include_bytes!("fixtures/f3_highpass_q_f32.raw");
const LP_Q_F32: &[u8] = include_bytes!("fixtures/f3_lowpass_q_f32.raw");

const AFADE_IN_CURVES: &[(&str, &[u8])] = &[
    ("tri", include_bytes!("fixtures/f3_afade_in_tri.raw")),
    ("qsin", include_bytes!("fixtures/f3_afade_in_qsin.raw")),
    ("esin", include_bytes!("fixtures/f3_afade_in_esin.raw")),
    ("hsin", include_bytes!("fixtures/f3_afade_in_hsin.raw")),
    ("log", include_bytes!("fixtures/f3_afade_in_log.raw")),
    ("ipar", include_bytes!("fixtures/f3_afade_in_ipar.raw")),
    ("qua", include_bytes!("fixtures/f3_afade_in_qua.raw")),
    ("cub", include_bytes!("fixtures/f3_afade_in_cub.raw")),
    ("squ", include_bytes!("fixtures/f3_afade_in_squ.raw")),
    ("cbr", include_bytes!("fixtures/f3_afade_in_cbr.raw")),
    ("par", include_bytes!("fixtures/f3_afade_in_par.raw")),
    ("exp", include_bytes!("fixtures/f3_afade_in_exp.raw")),
    ("iqsin", include_bytes!("fixtures/f3_afade_in_iqsin.raw")),
    ("ihsin", include_bytes!("fixtures/f3_afade_in_ihsin.raw")),
    ("dese", include_bytes!("fixtures/f3_afade_in_dese.raw")),
    ("desi", include_bytes!("fixtures/f3_afade_in_desi.raw")),
    ("losi", include_bytes!("fixtures/f3_afade_in_losi.raw")),
    ("sinc", include_bytes!("fixtures/f3_afade_in_sinc.raw")),
    ("isinc", include_bytes!("fixtures/f3_afade_in_isinc.raw")),
    ("quat", include_bytes!("fixtures/f3_afade_in_quat.raw")),
    ("quatr", include_bytes!("fixtures/f3_afade_in_quatr.raw")),
    ("qsin2", include_bytes!("fixtures/f3_afade_in_qsin2.raw")),
    ("hsin2", include_bytes!("fixtures/f3_afade_in_hsin2.raw")),
];
const AFADE_OUT_HSIN: &[u8] = include_bytes!("fixtures/f3_afade_out_hsin.raw");
const AFADE_IN_HSIN_F32: &[u8] = include_bytes!("fixtures/f3_afade_in_hsin_f32.raw");

fn audio_frame_s16(raw: &[u8], rate: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.channels = 1;
    f.channel_layout = 1 << 2;
    f.sample_rate = rate;
    f.nb_samples = (raw.len() / 2) as i32;
    f.pts = 0;
    f.time_base = AVRational::new(1, rate);
    f.linesize[0] = raw.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f
}

fn audio_frame_f32(raw: &[u8], rate: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_FLT;
    f.channels = 1;
    f.channel_layout = 1 << 2;
    f.sample_rate = rate;
    f.nb_samples = (raw.len() / 4) as i32;
    f.pts = 0;
    f.time_base = AVRational::new(1, rate);
    f.linesize[0] = raw.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f
}

fn run_audio(spec: &str, frame: AVFrame) -> AVFrame {
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = frame.format;
    link.sample_rate = frame.sample_rate;
    link.channels = frame.channels;
    link.time_base = frame.time_base;
    flt.configure(&link).expect("configure");
    flt.filter_frame(&link, frame).expect("filter_frame")
}

fn s16_bytes(f: &AVFrame) -> &[u8] {
    &f.plane(0)[..f.nb_samples as usize * 2]
}

/// Run afade over the same framing as the oracle pipeline: the s16le
/// demuxer delivers 512-sample frames, so the second frame starts past
/// the fade region and takes the exact-unity branch upstream.
fn run_afade_s16_split(spec: &str, raw: &[u8]) -> Vec<u8> {
    let rate = 8000;
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = AV_SAMPLE_FMT_S16;
    link.sample_rate = rate;
    link.channels = 1;
    link.time_base = AVRational::new(1, rate);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    let mut pos = 0i64;
    for chunk in raw.chunks(512) {
        let mut f = audio_frame_s16(chunk, rate);
        f.pts = pos;
        pos += (chunk.len() / 2) as i64;
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(s16_bytes(&o));
    }
    out
}

fn max_abs_err_f32(out: &AVFrame, expected: &[u8]) -> f64 {
    let o = &out.plane(0)[..out.nb_samples as usize * 4];
    assert_eq!(o.len(), expected.len());
    let mut maxe = 0f64;
    for i in 0..o.len() / 4 {
        let a = f32::from_le_bytes([o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]]);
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
fn oracle_negate_yuv420p_exact() {
    let out = run_video("negate", video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P));
    assert_eq!(frame_to_raw(&out), NEG_YUV420P);
}

#[test]
fn oracle_negate_rgb24_exact() {
    let out = run_video("negate", video_frame(AV_PIX_FMT_RGB24, 16, 12, IN_RGB24));
    assert_eq!(frame_to_raw(&out), NEG_RGB24);
}

#[test]
fn oracle_negate_rgba_alpha_exact() {
    let out = run_video(
        "negate=negate_alpha=1",
        video_frame(AV_PIX_FMT_RGBA, 16, 12, IN_RGBA),
    );
    assert_eq!(frame_to_raw(&out), NEG_RGBA_A1);
}

#[test]
fn oracle_negate_gray_exact() {
    let out = run_video("negate", video_frame(AV_PIX_FMT_GRAY8, 16, 12, IN_GRAY));
    assert_eq!(frame_to_raw(&out), NEG_GRAY);
}

#[test]
fn oracle_negate_components_y_exact() {
    let out = run_video(
        "negate=components=y",
        video_frame(AV_PIX_FMT_YUV420P, 16, 12, IN_YUV420P),
    );
    assert_eq!(frame_to_raw(&out), NEG_COMP_Y);
}

const CLEV_ARGS: &str = "colorlevels=rimin=0.1:rimax=0.85:gimin=0.2:gimax=0.75:bimin=0.05:bimax=0.9:romin=0.1:romax=0.9:gomin=0.15:gomax=0.8:bomin=0.2:bomax=0.95";

#[test]
fn oracle_colorlevels_rgb24_exact() {
    let out = run_video(CLEV_ARGS, video_frame(AV_PIX_FMT_RGB24, 16, 12, IN_RGB24));
    assert_eq!(frame_to_raw(&out), CLEV_RGB24);
}

#[test]
fn oracle_colorlevels_gbrp_exact() {
    let out = run_video(CLEV_ARGS, video_frame(AV_PIX_FMT_GBRP, 16, 12, IN_GBRP));
    assert_eq!(frame_to_raw(&out), CLEV_GBRP);
}

#[test]
fn oracle_colorlevels_preserve_exact() {
    let spec = "colorlevels=rimin=0.05:rimax=0.8:gimin=0.1:gimax=0.9:bimin=0.2:bimax=0.7:romin=0.15:romax=0.85:gomin=0.05:gomax=0.75:bomin=0.1:bomax=0.95:preserve=lum";
    let out = run_video(spec, video_frame(AV_PIX_FMT_RGB24, 16, 12, IN_RGB24));
    assert_eq!(frame_to_raw(&out), CLEV_PRESERVE_RGB24);
}

#[test]
fn oracle_highpass_q_s16_exact() {
    let out = run_audio(
        "highpass=f=300:width_type=q:width=0.7",
        audio_frame_s16(IN_SINE8K_S16, 8000),
    );
    assert_eq!(s16_bytes(&out), HP_Q_S16);
}

#[test]
fn oracle_lowpass_q_s16_exact() {
    let out = run_audio(
        "lowpass=f=1000:width_type=q:width=0.7",
        audio_frame_s16(IN_SINE8K_S16, 8000),
    );
    assert_eq!(s16_bytes(&out), LP_Q_S16);
}

#[test]
fn oracle_highpass_hz_s16_exact() {
    let out = run_audio(
        "highpass=f=300:width_type=h:width=200",
        audio_frame_s16(IN_SINE8K_S16, 8000),
    );
    assert_eq!(s16_bytes(&out), HP_HZ_S16);
}

#[test]
fn oracle_lowpass_oct_s16_exact() {
    let out = run_audio(
        "lowpass=f=1000:width_type=o:width=2",
        audio_frame_s16(IN_SINE8K_S16, 8000),
    );
    assert_eq!(s16_bytes(&out), LP_OCT_S16);
}

#[test]
fn oracle_highpass_q_f32() {
    let out = run_audio(
        "highpass=f=300:width_type=q:width=0.7",
        audio_frame_f32(IN_SINE44K_F32, 44100),
    );
    let e = max_abs_err_f32(&out, HP_Q_F32);
    assert!(e <= 1e-5, "highpass f32 max abs err {e}");
}

#[test]
fn oracle_lowpass_q_f32() {
    let out = run_audio(
        "lowpass=f=1000:width_type=q:width=0.7",
        audio_frame_f32(IN_SINE44K_F32, 44100),
    );
    let e = max_abs_err_f32(&out, LP_Q_F32);
    assert!(e <= 1e-5, "lowpass f32 max abs err {e}");
}

#[test]
fn oracle_afade_in_curves_s16_exact() {
    for (curve, expected) in AFADE_IN_CURVES {
        let out = run_afade_s16_split(
            &format!("afade=t=in:st=0:d=0.05:curve={curve}"),
            IN_SINE8K_S16,
        );
        assert_eq!(out, *expected, "curve {curve}");
    }
}

#[test]
fn oracle_afade_out_s16_exact() {
    let out = run_afade_s16_split("afade=t=out:st=0.02:d=0.05:curve=hsin", IN_SINE8K_S16);
    assert_eq!(out, AFADE_OUT_HSIN);
}

#[test]
fn oracle_afade_in_hsin_f32() {
    let out = run_audio(
        "afade=t=in:st=0:d=0.01:curve=hsin",
        audio_frame_f32(IN_SINE44K_F32, 44100),
    );
    let e = max_abs_err_f32(&out, AFADE_IN_HSIN_F32);
    assert!(e <= 1e-5, "afade f32 max abs err {e}");
}
