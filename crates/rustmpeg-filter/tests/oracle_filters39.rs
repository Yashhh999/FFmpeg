//! Oracle differential for the filters39 filters (hsvkey/hsvhold,
//! vaguedenoiser, deshake, ciescope).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w97_filters39` from pinned
//! rawvideo inputs (testsrc2, rate 5), every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and an explicit `-vf` chain.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters39::{CiescopeFilter, DeshakeFilter, HsvKeyFilter, HsvKind, VagueDenoiserFilter};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational, av_image_fill_linesizes, av_pix_fmt_desc_get};

// ------------------------------------------------------------------ hex IO

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

/// Byte-exact comparison with a compact first-mismatch report.
fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    assert_eq!(got.len(), want.len(), "{name}: output length");
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: first mismatch at byte {i}: got {:?} want {:?}",
        &got[lo..hi],
        &want[lo..hi]
    );
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

macro_rules! text_fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> String {
            String::from_utf8(unhex(include_str!(concat!("fixtures/", $file)))).expect("utf8")
        }
    };
}

// inputs (testsrc2)
fixture!(in_yuva420p_8f, "f39_in_yuva420p_8f.hex");
fixture!(in_yuv420p_8f, "f39_in_yuv420p_8f.hex");
fixture!(in_gray_8f, "f39_in_gray_8f.hex");
fixture!(in_gbrp_8f, "f39_in_gbrp_8f.hex");
fixture!(in_yuv444p_8f, "f39_in_yuv444p_8f.hex");

// hsvkey / hsvhold
fixture!(hk_default_yuva420p, "f39_hk_default_yuva420p.hex");
fixture!(hk_h120_s05_v08, "f39_hk_h120_s05_v08.hex");
fixture!(hk_neg, "f39_hk_neg.hex");
fixture!(hold_default_yuv420p, "f39_hold_default_yuv420p.hex");
fixture!(hold_h200_s03_v07, "f39_hold_h200_s03_v07.hex");

// vaguedenoiser
fixture!(vd_default_yuv420p, "f39_vd_default_yuv420p.hex");
fixture!(vd_soft_n2_t5, "f39_vd_soft_n2_t5.hex");
fixture!(vd_planes1, "f39_vd_planes1.hex");
fixture!(vd_bayes, "f39_vd_bayes.hex");
fixture!(vd_gray_hard, "f39_vd_gray_hard.hex");
fixture!(vd_gbrp, "f39_vd_gbrp.hex");
fixture!(vd_yuv444p, "f39_vd_yuv444p.hex");

// deshake
fixture!(in_deshake, "f39_in_deshake.hex");
fixture!(ds_default_yuv420p, "f39_ds_default_yuv420p.hex");
fixture!(ds_blank, "f39_ds_blank.hex");
fixture!(ds_orig, "f39_ds_orig.hex");
fixture!(ds_less, "f39_ds_less.hex");
fixture!(ds_box, "f39_ds_box.hex");
text_fixture!(ds_motionlog, "f39_ds_motionlog.txt.hex");

// ciescope
fixture!(in_rgb24_1f, "f39_in_rgb24_1f.hex");
fixture!(in_rgba_1f, "f39_in_rgba_1f.hex");
fixture!(ci_default_rgb24, "f39_ci_default_rgb24.hex");
fixture!(ci_luv_gamuts_rgba, "f39_ci_luv_gamuts_rgba.hex");
fixture!(ci_ucs_rgb24, "f39_ci_ucs_rgb24.hex");

// extra format coverage
fixture!(in_yuva444p_4f, "f39_in_yuva444p_8f.hex");
fixture!(in_yuv422p_8f, "f39_in_yuv422p_8f.hex");
fixture!(in_yuv410p_8f, "f39_in_yuv410p_8f.hex");
fixture!(in_deshake444, "f39_in_deshake444.hex");
fixture!(hk_yuva444p, "f39_hk_yuva444p.hex");
fixture!(hold_yuv422p, "f39_hold_yuv422p.hex");
fixture!(vd_yuv410p, "f39_vd_yuv410p.hex");
fixture!(ds_yuv444p, "f39_ds_yuv444p.hex");
fixture!(vd_yuva420p, "f39_vd_yuva420p.hex");

// ------------------------------------------------------- frame plumbing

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

fn frame_bytes(fmt: i32, w: i32, h: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let linesizes = av_image_fill_linesizes(fmt, w).expect("linesizes");
    let mut n = 0;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        n += linesizes[p] as usize * ph;
    }
    n
}

/// Build a frame from tightly-packed rawvideo bytes (plane order).
fn video_frame(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let linesizes = av_image_fill_linesizes(fmt, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let row = linesizes[p] as usize;
        let size = row * ph;
        f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + size]));
        f.linesize[p] = row as i32;
        off += size;
    }
    assert_eq!(off, raw.len(), "rawvideo size mismatch");
    f
}

/// Split a concatenated rawvideo stream into frames.
fn frames_from_raw(fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let n = frame_bytes(fmt, w, h);
    assert_eq!(raw.len() % n, 0, "rawvideo stream not frame aligned");
    raw.chunks(n).map(|c| video_frame(fmt, w, h, c)).collect()
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let active = av_image_fill_linesizes(f.format, f.width).expect("linesizes");
    let mut out = Vec::new();
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, f.width, f.height, p);
        let ls = if f.linesize[p] > 0 {
            f.linesize[p] as usize
        } else {
            active[p] as usize
        };
        let n = active[p] as usize;
        let data = f.plane(p);
        for r in 0..ph {
            out.extend_from_slice(&data[r * ls..r * ls + n]);
        }
    }
    out
}

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 5);
    link
}

/// Run a 1:1 filter over a rawvideo stream, returning the output stream.
fn run_1to1(f: &mut dyn FilterInstance, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let of = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend(frame_to_raw(&of));
    }
    out
}

// ================================================================== hsvkey

#[test]
fn hsvkey_default_yuva420p() {
    let mut f = HsvKeyFilter::parse("").unwrap();
    assert_eq!(f.kind, HsvKind::Key);
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_8f());
    assert_bytes_eq("hsvkey default", &got, &hk_default_yuva420p());
}

#[test]
fn hsvkey_h120_s05_v08() {
    let mut f = HsvKeyFilter::parse("hue=120:sat=0.5:val=0.8:similarity=0.05:blend=0.5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_8f());
    assert_bytes_eq("hsvkey hue=120", &got, &hk_h120_s05_v08());
}

#[test]
fn hsvkey_negative_options() {
    let mut f = HsvKeyFilter::parse("hue=-200:sat=-0.3:val=-0.6:similarity=0.2:blend=1").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_8f());
    assert_bytes_eq("hsvkey negative", &got, &hk_neg());
}

#[test]
fn hsvhold_default_yuv420p() {
    let mut f = HsvKeyFilter::parse_hold("").unwrap();
    assert_eq!(f.kind, HsvKind::Hold);
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("hsvhold default", &got, &hold_default_yuv420p());
}

#[test]
fn hsvhold_h200_s03_v07() {
    let mut f = HsvKeyFilter::parse_hold("hue=200:sat=0.3:val=0.7:similarity=0.1:blend=0.3").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("hsvhold hue=200", &got, &hold_h200_s03_v07());
}

// ========================================================== vaguedenoiser

#[test]
fn vaguedenoiser_default_yuv420p() {
    let mut f = VagueDenoiserFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("vaguedenoiser default", &got, &vd_default_yuv420p());
}

#[test]
fn vaguedenoiser_soft_n2_t5() {
    let mut f = VagueDenoiserFilter::parse("threshold=5:nsteps=2:method=soft").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("vaguedenoiser soft n2 t5", &got, &vd_soft_n2_t5());
}

#[test]
fn vaguedenoiser_planes1() {
    let mut f = VagueDenoiserFilter::parse("planes=1:threshold=3").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("vaguedenoiser planes=1", &got, &vd_planes1());
}

#[test]
fn vaguedenoiser_bayes() {
    let mut f = VagueDenoiserFilter::parse("type=bayes:percent=50").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("vaguedenoiser bayes", &got, &vd_bayes());
}

#[test]
fn vaguedenoiser_gray_hard() {
    let mut f = VagueDenoiserFilter::parse("method=hard:threshold=1.5:percent=30").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_8f());
    assert_bytes_eq("vaguedenoiser gray hard", &got, &vd_gray_hard());
}

#[test]
fn vaguedenoiser_gbrp() {
    let mut f = VagueDenoiserFilter::parse("nsteps=2:threshold=2.5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_8f());
    assert_bytes_eq("vaguedenoiser gbrp", &got, &vd_gbrp());
}

#[test]
fn vaguedenoiser_yuv444p_planes6() {
    let mut f = VagueDenoiserFilter::parse("planes=6:nsteps=3:percent=70").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_8f());
    assert_bytes_eq("vaguedenoiser yuv444p planes=6", &got, &vd_yuv444p());
}

// ================================================================= deshake

#[test]
fn deshake_default_yuv420p() {
    let mut f = DeshakeFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 96, 64, &in_deshake());
    assert_bytes_eq("deshake default", &got, &ds_default_yuv420p());
}

#[test]
fn deshake_edge_blank() {
    let mut f = DeshakeFilter::parse("edge=blank").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 96, 64, &in_deshake());
    assert_bytes_eq("deshake edge=blank", &got, &ds_blank());
}

#[test]
fn deshake_edge_original() {
    let mut f = DeshakeFilter::parse("edge=original").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 96, 64, &in_deshake());
    assert_bytes_eq("deshake edge=original", &got, &ds_orig());
}

#[test]
fn deshake_less_search() {
    let mut f = DeshakeFilter::parse("blocksize=16:contrast=100:search=less").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 96, 64, &in_deshake());
    assert_bytes_eq("deshake search=less", &got, &ds_less());
}

#[test]
fn deshake_search_box() {
    let mut f = DeshakeFilter::parse("x=16:y=16:w=32:h=32").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 96, 64, &in_deshake());
    assert_bytes_eq("deshake search box", &got, &ds_box());
}

#[test]
fn deshake_motion_log() {
    let mut f = DeshakeFilter::parse("filename=f39_ds_log.txt:edge=clamp").unwrap();
    let _ = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 96, 64, &in_deshake());
    // `%f` prints -0.0 as "-0.000000" with Rust's formatter, while the
    // Windows ucrt printf of the oracle prints "0.000000": only the sign of
    // exact zero differs.
    let norm = |s: &str| s.replace("-0.000000", "0.000000");
    assert_eq!(norm(&f.motion_log.join("\n")), norm(&ds_motionlog()));
}

// ================================================================ ciescope

#[test]
fn ciescope_default_rgb24() {
    let mut f = CiescopeFilter::parse("s=256").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_1f());
    assert_bytes_eq("ciescope default", &got, &ci_default_rgb24());
}

#[test]
fn ciescope_luv_gamuts_rgba() {
    let mut f = CiescopeFilter::parse(
        "system=ebu:cie=luv:gamuts=ebu+smpte:showwhite=1:s=256:contrast=0.5:corrgamma=0:fill=0",
    )
    .unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGBA, 32, 24, &in_rgba_1f());
    assert_bytes_eq("ciescope luv gamuts", &got, &ci_luv_gamuts_rgba());
}

#[test]
fn ciescope_ucs_rgb24() {
    let mut f = CiescopeFilter::parse(
        "cie=ucs:gamuts=hdtv+dcip3:intensity=0.5:s=256:gamma=2.0",
    )
    .unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_1f());
    assert_bytes_eq("ciescope ucs", &got, &ci_ucs_rgb24());
}

// ------------------------------------------------- extra format coverage

#[test]
fn hsvkey_yuva444p() {
    let mut f = HsvKeyFilter::parse("hue=60:sat=0.4:val=0.6").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA444P, 32, 24, &in_yuva444p_4f());
    assert_bytes_eq("hsvkey yuva444p", &got, &hk_yuva444p());
}

#[test]
fn hsvhold_yuv422p() {
    let mut f = HsvKeyFilter::parse_hold("hue=120").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV422P, 32, 24, &in_yuv422p_8f());
    assert_bytes_eq("hsvhold yuv422p", &got, &hold_yuv422p());
}

#[test]
fn vaguedenoiser_yuv410p() {
    let mut f = VagueDenoiserFilter::parse("nsteps=2").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV410P, 32, 24, &in_yuv410p_8f());
    assert_bytes_eq("vaguedenoiser yuv410p", &got, &vd_yuv410p());
}

#[test]
fn deshake_yuv444p() {
    let mut f = DeshakeFilter::parse("edge=clamp").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV444P, 96, 64, &in_deshake444());
    assert_bytes_eq("deshake yuv444p", &got, &ds_yuv444p());
}

#[test]
fn vaguedenoiser_yuva420p() {
    let mut f = VagueDenoiserFilter::parse("planes=9:nsteps=2").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_8f());
    assert_bytes_eq("vaguedenoiser yuva420p", &got, &vd_yuva420p());
}
