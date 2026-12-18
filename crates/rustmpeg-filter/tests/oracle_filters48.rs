//! Oracle differential for the filters48 filters (convolve, deconvolve,
//! xcorrelate, fftfilt, fftdnoiz).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w126_filters48` from pinned
//! rawvideo inputs, every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and explicit filter graphs. `-cpuflags 0` disables
//! the x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job.
//!
//! Every case compares the full rawvideo output stream byte-exactly.
//!
//! `convolve`/`xcorrelate` with `planes` masking out a plane are not covered:
//! upstream writes only the selected planes into a fresh, uninitialized
//! output frame, so the remaining plane bytes are nondeterministic.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::redundant_clone,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use rustmpeg_filter::filters48::{ConvolveFilter, ConvolveMode, FftDnoizFilter, FftFiltFilter};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, av_pix_fmt_desc_get};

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

// inputs
fixture!(in_yuv420p, "f48_in_yuv420p_64x48_4f.hex");
fixture!(in_imp_yuv420p, "f48_in_imp_yuv420p_64x48_4f.hex");
fixture!(in_sec_yuv420p, "f48_in_sec_yuv420p_32x24_4f.hex");
fixture!(in_gray, "f48_in_gray_64x48_4f.hex");
fixture!(in_imp_gray, "f48_in_imp_gray_64x48_4f.hex");
fixture!(in_yuv444p, "f48_in_yuv444p_64x48_4f.hex");
fixture!(in_yuva, "f48_in_yuva_64x48_4f.hex");

// convolve family
fixture!(cv_default, "f48_cv_default.hex");
fixture!(cv_impfirst, "f48_cv_impfirst.hex");
fixture!(cv_noise, "f48_cv_noise.hex");
fixture!(cv_gray, "f48_cv_gray.hex");
fixture!(dc_default, "f48_dc_default.hex");
fixture!(xc_default, "f48_xc_default.hex");
fixture!(xc_secfirst, "f48_xc_secfirst.hex");

// fftfilt
fixture!(ff_default, "f48_ff_default.hex");
fixture!(ff_expr, "f48_ff_expr.hex");
fixture!(ff_dc, "f48_ff_dc.hex");
fixture!(ff_evalframe, "f48_ff_evalframe.hex");
fixture!(ff_gray, "f48_ff_gray.hex");
fixture!(ff_yuv444, "f48_ff_yuv444.hex");
fixture!(ff_func, "f48_ff_func.hex");

// fftdnoiz
fixture!(fd_default, "f48_fd_default.hex");
fixture!(fd_block16, "f48_fd_block16.hex");
fixture!(fd_block64, "f48_fd_block64.hex");
fixture!(fd_overlap08, "f48_fd_overlap08.hex");
fixture!(fd_hard, "f48_fd_hard.hex");
fixture!(fd_sigma, "f48_fd_sigma.hex");
fixture!(fd_prev, "f48_fd_prev.hex");
fixture!(fd_next, "f48_fd_next.hex");
fixture!(fd_prevnext, "f48_fd_prevnext.hex");
fixture!(fd_window, "f48_fd_window.hex");
fixture!(fd_planes1, "f48_fd_planes1.hex");
fixture!(fd_yuva, "f48_fd_yuva.hex");

// ------------------------------------------------------- frame plumbing

fn fmt(name: &str) -> i32 {
    av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown format {name}"))
}

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for comp in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(comp.plane as usize + 1);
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

fn frame_bytes(fmt_id: i32, w: i32, h: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt_id).expect("pixdesc");
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt_id, w).expect("linesizes");
    let mut n = 0;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        n += linesizes[p] as usize * ph;
    }
    n
}

/// Build a frame with `av_frame_get_buffer`'s aligned linesizes (what the
/// rawvideo decoder produces in the oracle) from tightly-packed bytes.
fn video_frame(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt_id).expect("pixdesc");
    let tight = rustmpeg_util::av_image_fill_linesizes(fmt_id, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt_id;
    rustmpeg_util::av_frame_get_buffer(&mut f, 0);
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let tl = tight[p] as usize;
        let ls = f.linesize[p] as usize;
        let plane = f.plane_mut(p);
        for r in 0..ph {
            plane[r * ls..r * ls + tl].copy_from_slice(&raw[off + r * tl..off + (r + 1) * tl]);
        }
        off += tl * ph;
    }
    assert_eq!(off, raw.len(), "rawvideo size mismatch");
    f
}

/// Split a concatenated rawvideo stream into frames (pts = frame index,
/// time base 1/5 like the rawvideo demuxer at `-r 5`).
fn frames_from_raw(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let n = frame_bytes(fmt_id, w, h);
    assert_eq!(raw.len() % n, 0, "rawvideo stream not frame aligned");
    raw.chunks(n)
        .enumerate()
        .map(|(i, c)| {
            let mut f = video_frame(fmt_id, w, h, c);
            f.pts = i as i64;
            f.time_base = rustmpeg_util::AVRational::new(1, 5);
            f
        })
        .collect()
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let active = rustmpeg_util::av_image_fill_linesizes(f.format, f.width).expect("linesizes");
    let mut out = Vec::new();
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, f.width, f.height, p);
        let ls = f.linesize[p].max(0) as usize;
        let n = active[p] as usize;
        let data = f.plane(p);
        for r in 0..ph {
            out.extend_from_slice(&data[r * ls..r * ls + n]);
        }
    }
    out
}

fn link_for(fmt_id: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt_id;
    link.time_base = rustmpeg_util::AVRational::new(1, 5);
    link
}

// ------------------------------------------------------- convolve family

fn run_convolve(
    mode: ConvolveMode,
    opts: &str,
    fmt_name: &str,
    main: &[u8],
    imp: &[u8],
    w: i32,
    h: i32,
    sw: i32,
    sh: i32,
) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let link = link_for(fmt_id, w, h);
    let slink = link_for(fmt_id, sw, sh);
    let mut f = ConvolveFilter::parse(opts, mode).expect("parse");
    f.config_input(&link).expect("config input");
    f.config_output(&link, &slink).expect("config output");
    let frames = frames_from_raw(fmt_id, w, h, main);
    let imps = frames_from_raw(fmt_id, sw, sh, imp);
    let mut out = Vec::new();
    for (i, frame) in frames.into_iter().enumerate() {
        let imp = &imps[i.min(imps.len() - 1)];
        let r = f.process(frame, Some(imp)).expect("process");
        out.extend_from_slice(&frame_to_raw(&r));
    }
    out
}

fn run_yuv420p(
    mode: ConvolveMode,
    opts: &str,
    main: &[u8],
    imp: &[u8],
    sw: i32,
    sh: i32,
) -> Vec<u8> {
    run_convolve(mode, opts, "yuv420p", main, imp, 64, 48, sw, sh)
}

#[test]
fn convolve_default() {
    assert_bytes_eq(
        "convolve",
        &run_yuv420p(
            ConvolveMode::Convolve,
            "planes=7",
            &in_yuv420p(),
            &in_imp_yuv420p(),
            64,
            48,
        ),
        &cv_default(),
    );
}

#[test]
fn convolve_impulse_first() {
    assert_bytes_eq(
        "convolve impulse=first",
        &run_yuv420p(
            ConvolveMode::Convolve,
            "impulse=first",
            &in_yuv420p(),
            &in_imp_yuv420p(),
            64,
            48,
        ),
        &cv_impfirst(),
    );
}

#[test]
fn convolve_noise() {
    assert_bytes_eq(
        "convolve noise=0.5",
        &run_yuv420p(
            ConvolveMode::Convolve,
            "noise=0.5",
            &in_yuv420p(),
            &in_imp_yuv420p(),
            64,
            48,
        ),
        &cv_noise(),
    );
}

#[test]
fn convolve_gray() {
    assert_bytes_eq(
        "convolve gray",
        &run_convolve(
            ConvolveMode::Convolve,
            "planes=7",
            "gray",
            &in_gray(),
            &in_imp_gray(),
            64,
            48,
            64,
            48,
        ),
        &cv_gray(),
    );
}

#[test]
fn deconvolve_default() {
    assert_bytes_eq(
        "deconvolve",
        &run_yuv420p(
            ConvolveMode::Deconvolve,
            "planes=7",
            &in_yuv420p(),
            &in_imp_yuv420p(),
            64,
            48,
        ),
        &dc_default(),
    );
}

#[test]
fn xcorrelate_default() {
    assert_bytes_eq(
        "xcorrelate",
        &run_yuv420p(
            ConvolveMode::XCorrelate,
            "planes=7",
            &in_yuv420p(),
            &in_sec_yuv420p(),
            32,
            24,
        ),
        &xc_default(),
    );
}

#[test]
fn xcorrelate_secondary_first() {
    assert_bytes_eq(
        "xcorrelate secondary=first",
        &run_yuv420p(
            ConvolveMode::XCorrelate,
            "secondary=first",
            &in_yuv420p(),
            &in_sec_yuv420p(),
            32,
            24,
        ),
        &xc_secfirst(),
    );
}

// --------------------------------------------------------------- fftfilt

fn run_fftfilt(opts: &str, fmt_name: &str, raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let link = link_for(fmt_id, 64, 48);
    let mut f = FftFiltFilter::parse(opts).expect("parse");
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for frame in frames_from_raw(fmt_id, 64, 48, raw) {
        let r = f.process(frame).expect("process");
        out.extend_from_slice(&frame_to_raw(&r));
    }
    out
}

#[test]
fn fftfilt_default() {
    assert_bytes_eq(
        "fftfilt",
        &run_fftfilt("weight_Y=1", "yuv420p", &in_yuv420p()),
        &ff_default(),
    );
}

#[test]
fn fftfilt_weight_expressions() {
    assert_bytes_eq(
        "fftfilt weight_Y=X+Y:weight_U=X-Y:weight_V=X*0.5",
        &run_fftfilt(
            "weight_Y=X+Y:weight_U=X-Y:weight_V=X*0.5",
            "yuv420p",
            &in_yuv420p(),
        ),
        &ff_expr(),
    );
}

#[test]
fn fftfilt_dc() {
    assert_bytes_eq(
        "fftfilt dc",
        &run_fftfilt("dc_Y=100:dc_U=50:dc_V=25", "yuv420p", &in_yuv420p()),
        &ff_dc(),
    );
}

#[test]
fn fftfilt_eval_frame() {
    assert_bytes_eq(
        "fftfilt eval=frame",
        &run_fftfilt("weight_Y=N:eval=frame", "yuv420p", &in_yuv420p()),
        &ff_evalframe(),
    );
}

#[test]
fn fftfilt_gray() {
    assert_bytes_eq(
        "fftfilt gray",
        &run_fftfilt("weight_Y=1", "gray", &in_gray()),
        &ff_gray(),
    );
}

#[test]
fn fftfilt_yuv444p() {
    assert_bytes_eq(
        "fftfilt yuv444p",
        &run_fftfilt("weight_Y=1", "yuv444p", &in_yuv444p()),
        &ff_yuv444(),
    );
}

#[test]
fn fftfilt_weight_functions() {
    assert_bytes_eq(
        "fftfilt weight_Y()/weight_U()",
        &run_fftfilt(
            "weight_Y=weight_Y(X,Y):weight_U=weight_U(X,Y)",
            "yuv420p",
            &in_yuv420p(),
        ),
        &ff_func(),
    );
}

// -------------------------------------------------------------- fftdnoiz

fn run_fftdnoiz(opts: &str, raw: &[u8]) -> Vec<u8> {
    run_fftdnoiz_fmt(opts, "yuv420p", raw)
}

fn run_fftdnoiz_fmt(opts: &str, fmt_name: &str, raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let link = link_for(fmt_id, 64, 48);
    let mut f = FftDnoizFilter::parse(opts).expect("parse");
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for frame in frames_from_raw(fmt_id, 64, 48, raw) {
        if let Some(r) = f.push_frame(frame).expect("push") {
            out.extend_from_slice(&frame_to_raw(&r));
        }
    }
    for r in f.flush().expect("flush") {
        out.extend_from_slice(&frame_to_raw(&r));
    }
    out
}

#[test]
fn fftdnoiz_default() {
    assert_bytes_eq(
        "fftdnoiz",
        &run_fftdnoiz("planes=7", &in_yuv420p()),
        &fd_default(),
    );
}

#[test]
fn fftdnoiz_block_sizes() {
    assert_bytes_eq(
        "fftdnoiz block=16",
        &run_fftdnoiz("block=16", &in_yuv420p()),
        &fd_block16(),
    );
    assert_bytes_eq(
        "fftdnoiz block=64",
        &run_fftdnoiz("block=64", &in_yuv420p()),
        &fd_block64(),
    );
}

#[test]
fn fftdnoiz_overlap() {
    assert_bytes_eq(
        "fftdnoiz overlap=0.8",
        &run_fftdnoiz("overlap=0.8", &in_yuv420p()),
        &fd_overlap08(),
    );
}

#[test]
fn fftdnoiz_hard_threshold() {
    assert_bytes_eq(
        "fftdnoiz method=hard:sigma=5",
        &run_fftdnoiz("method=hard:sigma=5", &in_yuv420p()),
        &fd_hard(),
    );
}

#[test]
fn fftdnoiz_sigma_amount() {
    assert_bytes_eq(
        "fftdnoiz sigma=100:amount=0.5",
        &run_fftdnoiz("sigma=100:amount=0.5", &in_yuv420p()),
        &fd_sigma(),
    );
}

#[test]
fn fftdnoiz_temporal_prev() {
    assert_bytes_eq(
        "fftdnoiz prev=1",
        &run_fftdnoiz("prev=1", &in_yuv420p()),
        &fd_prev(),
    );
}

#[test]
fn fftdnoiz_temporal_next() {
    assert_bytes_eq(
        "fftdnoiz next=1",
        &run_fftdnoiz("next=1", &in_yuv420p()),
        &fd_next(),
    );
}

#[test]
fn fftdnoiz_temporal_prev_next() {
    assert_bytes_eq(
        "fftdnoiz prev=1:next=1",
        &run_fftdnoiz("prev=1:next=1", &in_yuv420p()),
        &fd_prevnext(),
    );
}

#[test]
fn fftdnoiz_window() {
    assert_bytes_eq(
        "fftdnoiz window=blackman",
        &run_fftdnoiz("window=blackman", &in_yuv420p()),
        &fd_window(),
    );
}

#[test]
fn fftdnoiz_planes() {
    assert_bytes_eq(
        "fftdnoiz planes=1",
        &run_fftdnoiz("planes=1", &in_yuv420p()),
        &fd_planes1(),
    );
}

#[test]
fn fftdnoiz_yuva() {
    assert_bytes_eq(
        "fftdnoiz planes=15 yuva420p",
        &run_fftdnoiz_fmt("planes=15", "yuva420p", &in_yuva()),
        &fd_yuva(),
    );
}
