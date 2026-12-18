//! Oracle differential for the filters40 filters (alphamerge, displace,
//! freezeframes, framepack, removelogo).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w98_filters40` from pinned
//! rawvideo inputs (testsrc2, rate 5), every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and explicit filter chains.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Reproducing commands (all inputs `testsrc2=size=32x24:rate=5`):
//!
//! * alphamerge: `-vf "split[a][b];[a]format=yuva420p[a2];[b]format=gray[b2];[a2][b2]alphamerge"`
//!   (same with `gbrap`, `rgba`).
//! * displace: `-f rawvideo -pix_fmt yuv420p -s 32x24 -i src -i xmap -i ymap
//!   -filter_complex "[0][1][2]displace=edge=<edge>"` where the maps are
//!   `hflip`/`vflip` of the source (same for `rgb24`/`gray`).
//! * freezeframes: `-vf "split[a][b];[a][b]freezeframes=first=F:last=L:replace=R"`.
//! * framepack: `-vf "split[a][b];[b]hflip[b2];[a][b2]framepack=<fmt>"`.
//! * removelogo: `-vf "removelogo=f=mask.pgm"` with a binary PGM mask.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::redundant_clone
)]

use rustmpeg_filter::filters40::{
    AlphaMergeFilter, DisplaceFilter, FramepackFilter, FreezeFramesFilter, RemoveLogoFilter,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVRational, av_pix_fmt_desc_get};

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

// inputs (testsrc2, 32x24)
fixture!(in_yuv420p_4f, "f40_in_yuv420p_4f.hex");
fixture!(in_yuv420p_8f, "f40_in_yuv420p_8f.hex");
fixture!(in_yuva420p_4f, "f40_in_yuva420p_4f.hex");
fixture!(in_gray_4f, "f40_in_gray_4f.hex");
fixture!(in_rgb24_4f, "f40_in_rgb24_4f.hex");
fixture!(in_gbrap_4f, "f40_in_gbrap_4f.hex");
fixture!(in_rgba_4f, "f40_in_rgba_4f.hex");
fixture!(in_yuva444p_4f, "f40_in_yuva444p_4f.hex");
fixture!(in_bgra_4f, "f40_in_bgra_4f.hex");
fixture!(in_argb_4f, "f40_in_argb_4f.hex");
fixture!(in_yuv444p_4f, "f40_in_yuv444p_4f.hex");

// displace maps (hflip / vflip of the source)
fixture!(mapx_yuv420p, "f40_mapx_yuv420p.hex");
fixture!(mapy_yuv420p, "f40_mapy_yuv420p.hex");
fixture!(mapx_rgb24, "f40_mapx_rgb24.hex");
fixture!(mapy_rgb24, "f40_mapy_rgb24.hex");
fixture!(mapx_gray, "f40_mapx_gray.hex");
fixture!(mapy_gray, "f40_mapy_gray.hex");
fixture!(mapx_yuv444p, "f40_mapx_yuv444p.hex");
fixture!(mapy_yuv444p, "f40_mapy_yuv444p.hex");
fixture!(mapx_yuva420p, "f40_mapx_yuva420p.hex");
fixture!(mapy_yuva420p, "f40_mapy_yuva420p.hex");

// alphamerge
fixture!(am_yuva420p, "f40_am_yuva420p.hex");
fixture!(am_gbrap, "f40_am_gbrap.hex");
fixture!(am_rgba, "f40_am_rgba.hex");
fixture!(am_yuva444p, "f40_am_yuva444p.hex");
fixture!(am_bgra, "f40_am_bgra.hex");
fixture!(am_argb, "f40_am_argb.hex");

// displace
fixture!(dp_blank, "f40_dp2_yuv420p_blank.hex");
fixture!(dp_smear, "f40_dp2_yuv420p_smear.hex");
fixture!(dp_wrap, "f40_dp2_yuv420p_wrap.hex");
fixture!(dp_mirror, "f40_dp2_yuv420p_mirror.hex");
fixture!(dp_rgb24, "f40_dp2_rgb24_smear.hex");
fixture!(dp_gray, "f40_dp2_gray_smear.hex");
fixture!(dp_yuv444p, "f40_dp2_yuv444p_smear.hex");
fixture!(dp_yuva420p, "f40_dp2_yuva420p_smear.hex");

// freezeframes
fixture!(fz_1_3_r0, "f40_fz_1_3_r0.hex");
fixture!(fz_0_1_r3, "f40_fz_0_1_r3.hex");
fixture!(fz_2_4_r2, "f40_fz_2_4_r2.hex");

// framepack
fixture!(fp_sbs_yuv420p, "f40_fp_sbs_yuv420p.hex");
fixture!(fp_tab_yuv420p, "f40_fp_tab_yuv420p.hex");
fixture!(fp_lines_yuv420p, "f40_fp_lines_yuv420p.hex");
fixture!(fp_columns_yuv420p, "f40_fp_columns_yuv420p.hex");
fixture!(fp_frameseq_yuv420p, "f40_fp_frameseq_yuv420p.hex");
fixture!(fp_sbs_yuva420p, "f40_fp_sbs_yuva420p.hex");
fixture!(fp_columns_gray, "f40_fp_columns_gray.hex");
fixture!(fp_sbs_yuv444p, "f40_fp_sbs_yuv444p.hex");
fixture!(fp_columns_yuva420p, "f40_fp_columns_yuva420p.hex");

// removelogo
fixture!(rl_disc, "f40_rl_disc.hex");
fixture!(rl_rect, "f40_rl_rect.hex");
fixture!(rl_mask_disc, "f40_mask_disc.pgm.hex");
fixture!(rl_mask_rect, "f40_mask_rect.pgm.hex");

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
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt, w).expect("linesizes");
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
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let row = linesizes[p] as usize;
        let size = row * ph;
        f.buf[p] = Some(rustmpeg_util::AVBuffer::from_bytes(&raw[off..off + size]));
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
    let active = rustmpeg_util::av_image_fill_linesizes(f.format, f.width).expect("linesizes");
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

/// Horizontal flip of a tightly-packed 8-bit rawvideo stream (test plumbing;
/// the oracle's map/right-view inputs were produced with ffmpeg's `hflip`).
fn hflip_raw(fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt, w).expect("linesizes");
    let n = frame_bytes(fmt, w, h);
    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw.chunks(n) {
        let mut off = 0usize;
        for p in 0..plane_count(&d) {
            let (pw, ph) = plane_dims(&d, w, h, p);
            let step = d.max_step[p].max(1) as usize;
            let row = pw * step;
            let ls = linesizes[p] as usize;
            for y in 0..ph {
                let src = &chunk[off + y * ls..off + y * ls + row];
                for x in 0..pw {
                    out.extend_from_slice(&src[(pw - 1 - x) * step..(pw - x) * step]);
                }
            }
            off += ls * ph;
        }
    }
    out
}

// ================================================================== tests

// -------------------------------------------------------------- alphamerge

fn run_alphamerge(
    f: &mut AlphaMergeFilter,
    fmt: i32,
    w: i32,
    h: i32,
    main_raw: &[u8],
    alpha_raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt, w, h, main_raw);
    let alphas = frames_from_raw(AV_PIX_FMT_GRAY8, w, h, alpha_raw);
    assert_eq!(mains.len(), alphas.len());
    let mut out = Vec::new();
    for (m, a) in mains.into_iter().zip(alphas) {
        let o = f.filter_pair(m, Some(&a)).expect("filter_pair");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn alphamerge_yuva420p() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let got = run_alphamerge(
        &mut f,
        AV_PIX_FMT_YUVA420P,
        32,
        24,
        &in_yuva420p_4f(),
        &in_gray_4f(),
    );
    assert_bytes_eq("alphamerge yuva420p", &got, &am_yuva420p());
}

#[test]
fn alphamerge_gbrap() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let got = run_alphamerge(
        &mut f,
        AV_PIX_FMT_GBRAP,
        32,
        24,
        &in_gbrap_4f(),
        &in_gray_4f(),
    );
    assert_bytes_eq("alphamerge gbrap", &got, &am_gbrap());
}

#[test]
fn alphamerge_rgba() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let got = run_alphamerge(
        &mut f,
        AV_PIX_FMT_RGBA,
        32,
        24,
        &in_rgba_4f(),
        &in_gray_4f(),
    );
    assert_bytes_eq("alphamerge rgba", &got, &am_rgba());
}

#[test]
fn alphamerge_bgra() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let got = run_alphamerge(
        &mut f,
        AV_PIX_FMT_BGRA,
        32,
        24,
        &in_bgra_4f(),
        &in_gray_4f(),
    );
    assert_bytes_eq("alphamerge bgra", &got, &am_bgra());
}

#[test]
fn alphamerge_yuva444p() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let got = run_alphamerge(
        &mut f,
        AV_PIX_FMT_YUVA444P,
        32,
        24,
        &in_yuva444p_4f(),
        &in_gray_4f(),
    );
    assert_bytes_eq("alphamerge yuva444p", &got, &am_yuva444p());
}

#[test]
fn alphamerge_argb() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let got = run_alphamerge(
        &mut f,
        AV_PIX_FMT_ARGB,
        32,
        24,
        &in_argb_4f(),
        &in_gray_4f(),
    );
    assert_bytes_eq("alphamerge argb", &got, &am_argb());
}

#[test]
fn alphamerge_option_errors() {
    assert!(AlphaMergeFilter::parse("foo").is_err());
    assert!(AlphaMergeFilter::parse("foo=1").is_err());
}

#[test]
fn alphamerge_no_alpha_input_passthrough() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let link = link_for(AV_PIX_FMT_YUVA420P, 32, 24);
    f.configure(&link).unwrap();
    let fr = video_frame(AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_4f()[..1920]);
    let want = frame_to_raw(&fr);
    let out = f.filter_pair(fr, None).unwrap();
    assert_bytes_eq("alphamerge passthrough", &frame_to_raw(&out), &want);
    assert_eq!(out.alpha_mode, 1);
}

#[test]
fn alphamerge_rejects_unknown_format() {
    let mut f = AlphaMergeFilter::parse("").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    assert!(f.configure(&link).is_err());
}

// ---------------------------------------------------------------- displace

fn run_displace(
    f: &mut DisplaceFilter,
    fmt: i32,
    w: i32,
    h: i32,
    src_raw: &[u8],
    x_raw: &[u8],
    y_raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let srcs = frames_from_raw(fmt, w, h, src_raw);
    let xs = frames_from_raw(fmt, w, h, x_raw);
    let ys = frames_from_raw(fmt, w, h, y_raw);
    assert_eq!(srcs.len(), xs.len());
    assert_eq!(srcs.len(), ys.len());
    let mut out = Vec::new();
    for ((s, x), y) in srcs.into_iter().zip(xs).zip(ys) {
        let o = f.filter_triple(&s, &x, &y).expect("filter_triple");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn displace_yuv420p_blank() {
    let mut f = DisplaceFilter::parse("edge=blank").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_4f(),
        &mapx_yuv420p(),
        &mapy_yuv420p(),
    );
    assert_bytes_eq("displace blank", &got, &dp_blank());
}

#[test]
fn displace_yuv420p_smear_default() {
    let mut f = DisplaceFilter::parse("").unwrap();
    assert_eq!(f.edge, rustmpeg_filter::filters40::EdgeMode::Smear);
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_4f(),
        &mapx_yuv420p(),
        &mapy_yuv420p(),
    );
    assert_bytes_eq("displace smear", &got, &dp_smear());
}

#[test]
fn displace_yuv420p_wrap() {
    let mut f = DisplaceFilter::parse("wrap").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_4f(),
        &mapx_yuv420p(),
        &mapy_yuv420p(),
    );
    assert_bytes_eq("displace wrap", &got, &dp_wrap());
}

#[test]
fn displace_yuv420p_mirror() {
    let mut f = DisplaceFilter::parse("edge=mirror").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_4f(),
        &mapx_yuv420p(),
        &mapy_yuv420p(),
    );
    assert_bytes_eq("displace mirror", &got, &dp_mirror());
}

#[test]
fn displace_rgb24() {
    let mut f = DisplaceFilter::parse("").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_RGB24,
        32,
        24,
        &in_rgb24_4f(),
        &mapx_rgb24(),
        &mapy_rgb24(),
    );
    assert_bytes_eq("displace rgb24", &got, &dp_rgb24());
}

#[test]
fn displace_gray() {
    let mut f = DisplaceFilter::parse("").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_GRAY8,
        32,
        24,
        &in_gray_4f(),
        &mapx_gray(),
        &mapy_gray(),
    );
    assert_bytes_eq("displace gray", &got, &dp_gray());
}

#[test]
fn displace_yuv444p() {
    let mut f = DisplaceFilter::parse("").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_YUV444P,
        32,
        24,
        &in_yuv444p_4f(),
        &mapx_yuv444p(),
        &mapy_yuv444p(),
    );
    assert_bytes_eq("displace yuv444p", &got, &dp_yuv444p());
}

#[test]
fn displace_yuva420p() {
    let mut f = DisplaceFilter::parse("").unwrap();
    let got = run_displace(
        &mut f,
        AV_PIX_FMT_YUVA420P,
        32,
        24,
        &in_yuva420p_4f(),
        &mapx_yuva420p(),
        &mapy_yuva420p(),
    );
    assert_bytes_eq("displace yuva420p", &got, &dp_yuva420p());
}

#[test]
fn displace_option_errors() {
    assert!(DisplaceFilter::parse("edge=4").is_err());
    assert!(DisplaceFilter::parse("nope=1").is_err());
    assert_eq!(
        DisplaceFilter::parse("2").unwrap().edge,
        rustmpeg_filter::filters40::EdgeMode::Wrap
    );
}

// ------------------------------------------------------------ freezeframes

fn run_freezeframes(first: i64, last: i64, replace: i64, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let fmt = AV_PIX_FMT_YUV420P;
    let args = format!("first={first}:last={last}:replace={replace}");
    let mut f = FreezeFramesFilter::parse(&args).unwrap();
    let link = link_for(fmt, w, h);
    f.configure(&link).unwrap();
    let frames = frames_from_raw(fmt, w, h, raw);
    let mut out = Vec::new();
    for fr in frames {
        let rep = fr.clone_ref();
        if let Some(o) = f.filter_pair(fr, rep).expect("filter_pair") {
            out.extend_from_slice(&frame_to_raw(&o));
        }
    }
    // drain: the C keeps being activated after the last input frame and
    // consumes the frames queued on input 0.
    while let Some(o) = f.push(None, None).expect("push") {
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn freezeframes_1_3_r0() {
    let got = run_freezeframes(1, 3, 0, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("freezeframes 1..3 r0", &got, &fz_1_3_r0());
}

#[test]
fn freezeframes_0_1_r3() {
    let got = run_freezeframes(0, 1, 3, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("freezeframes 0..1 r3", &got, &fz_0_1_r3());
}

#[test]
fn freezeframes_2_4_r2() {
    let got = run_freezeframes(2, 4, 2, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("freezeframes 2..4 r2", &got, &fz_2_4_r2());
}

#[test]
fn freezeframes_option_errors() {
    assert!(FreezeFramesFilter::parse("first=-1").is_err());
    assert!(FreezeFramesFilter::parse("bogus=1").is_err());
    let f = FreezeFramesFilter::parse("1:2:3").unwrap();
    assert_eq!((f.first, f.last, f.replace), (1, 2, 3));
}

// --------------------------------------------------------------- framepack

fn run_framepack(
    f: &mut FramepackFilter,
    fmt: i32,
    w: i32,
    h: i32,
    left_raw: &[u8],
    right_raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let lefts = frames_from_raw(fmt, w, h, left_raw);
    let rights = frames_from_raw(fmt, w, h, right_raw);
    assert_eq!(
        lefts.len(),
        rights.len(),
        "left {} right {}",
        left_raw.len(),
        right_raw.len()
    );
    let mut out = Vec::new();
    for (l, r) in lefts.into_iter().zip(rights) {
        for o in f.filter_pair(l, r).expect("filter_pair") {
            out.extend_from_slice(&frame_to_raw(&o));
        }
    }
    out
}

#[test]
fn framepack_sbs_yuv420p() {
    let mut f = FramepackFilter::parse("sbs").unwrap();
    let l = in_yuv420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack sbs", &got, &fp_sbs_yuv420p());
}

#[test]
fn framepack_tab_yuv420p() {
    let mut f = FramepackFilter::parse("tab").unwrap();
    let l = in_yuv420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack tab", &got, &fp_tab_yuv420p());
}

#[test]
fn framepack_lines_yuv420p() {
    let mut f = FramepackFilter::parse("lines").unwrap();
    let l = in_yuv420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack lines", &got, &fp_lines_yuv420p());
}

#[test]
fn framepack_columns_yuv420p() {
    let mut f = FramepackFilter::parse("columns").unwrap();
    let l = in_yuv420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack columns", &got, &fp_columns_yuv420p());
}

#[test]
fn framepack_frameseq_yuv420p() {
    let mut f = FramepackFilter::parse("frameseq").unwrap();
    let l = in_yuv420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack frameseq", &got, &fp_frameseq_yuv420p());
}

#[test]
fn framepack_sbs_yuva420p() {
    let mut f = FramepackFilter::parse("sbs").unwrap();
    let l = in_yuva420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUVA420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack sbs yuva420p", &got, &fp_sbs_yuva420p());
}

#[test]
fn framepack_columns_gray() {
    let mut f = FramepackFilter::parse("columns").unwrap();
    let l = in_gray_4f();
    let r = hflip_raw(AV_PIX_FMT_GRAY8, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_GRAY8, 32, 24, &l, &r);
    assert_bytes_eq("framepack columns gray", &got, &fp_columns_gray());
}

#[test]
fn framepack_sbs_yuv444p() {
    let mut f = FramepackFilter::parse("sbs").unwrap();
    let l = in_yuv444p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV444P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV444P, 32, 24, &l, &r);
    assert_bytes_eq("framepack sbs yuv444p", &got, &fp_sbs_yuv444p());
}

#[test]
fn framepack_columns_yuva420p() {
    let mut f = FramepackFilter::parse("columns").unwrap();
    let l = in_yuva420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUVA420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack columns yuva420p", &got, &fp_columns_yuva420p());
}

#[test]
fn framepack_default_is_sbs() {
    let mut f = FramepackFilter::parse("").unwrap();
    assert_eq!(f.pack_format, 1);
    let l = in_yuv420p_4f();
    let r = hflip_raw(AV_PIX_FMT_YUV420P, 32, 24, &l);
    let got = run_framepack(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &l, &r);
    assert_bytes_eq("framepack default", &got, &fp_sbs_yuv420p());
}

#[test]
fn framepack_frameseq_timestamps() {
    let mut f = FramepackFilter::parse("frameseq").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();
    let raws = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f());
    let mut l = raws[0].clone_ref();
    let mut r = raws[1].clone_ref();
    l.pts = 100;
    r.pts = 100;
    let outs = f.filter_pair(l, r).unwrap();
    assert_eq!(outs.len(), 2);
    assert_eq!(outs[0].pts, 200);
    assert_eq!(outs[1].pts, 201);
    assert_eq!(outs[0].duration, 1);
    assert_eq!(outs[1].duration, 1);
}

#[test]
fn framepack_option_errors() {
    // `format=99` is inside the AVOption range (0..INT_MAX); config_output
    // rejects the unknown packing mode.
    let mut f = FramepackFilter::parse("format=99").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).is_err());
    assert!(FramepackFilter::parse("bogus=1").is_err());
    assert_eq!(FramepackFilter::parse("lines").unwrap().pack_format, 6);
}

// -------------------------------------------------------------- removelogo

fn run_removelogo(mask: &[u8], w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let fmt = AV_PIX_FMT_YUV420P;
    let mut f = RemoveLogoFilter::parse_with_mask("", mask).unwrap();
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn removelogo_disc() {
    let got = run_removelogo(&rl_mask_disc(), 32, 24, &in_yuv420p_4f());
    assert_bytes_eq("removelogo disc", &got, &rl_disc());
}

#[test]
fn removelogo_rect() {
    let got = run_removelogo(&rl_mask_rect(), 32, 24, &in_yuv420p_4f());
    assert_bytes_eq("removelogo rect", &got, &rl_rect());
}

#[test]
fn removelogo_parse_from_file() {
    let path =
        std::env::temp_dir().join(format!("f40_mask_{}_{}.pgm", std::process::id(), line!()));
    std::fs::write(&path, rl_mask_disc()).unwrap();
    let f = RemoveLogoFilter::parse(&format!(
        "f={}",
        path.display()
            .to_string()
            .replace('\\', "/")
            .replace(':', "\\:")
    ))
    .unwrap();
    assert_eq!((f.mask_w, f.mask_h), (32, 24));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn removelogo_rejects_wrong_size_and_format() {
    let mut f = RemoveLogoFilter::parse_with_mask("", &rl_mask_disc()).unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)).is_err());
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV444P, 32, 24)).is_err());
    assert!(RemoveLogoFilter::parse("").is_err());
    let bad = b"P6\n32 24\n255\n".to_vec();
    assert!(RemoveLogoFilter::parse_with_mask("", &bad).is_err());
}
