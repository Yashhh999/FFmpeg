//! Oracle differential for the filters50 filters (reverse, trim, loop,
//! select, drawgraph).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w149_filters50` from pinned
//! rawvideo inputs (testsrc2, 64x48, rate 5, 6 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! `-vf` chain. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single job; `-fps_mode passthrough` keeps timestamps.
//!
//! Every pixel-filter case compares the full rawvideo output stream
//! byte-exactly. The `select` scene-detection case additionally compares the
//! `lavfi.scene_score` metadata strings (a metadata comparison, like the C
//! `metadata=mode=print` log).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters36::SignalStatsFilter;
use rustmpeg_filter::filters50::{
    DrawGraphVideoFilter, LoopVideoFilter, ReverseVideoFilter, SelectVideoFilter, TrimVideoFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVRational, av_dict_get, av_pix_fmt_desc_get};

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
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}",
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

// ------------------------------------------------------------------ plumbing

fn nb_planes(fmt: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt).unwrap();
    let mut n = 1usize;
    for c in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(c.plane as usize + 1);
    }
    n
}

/// Active (w, h) of plane `p`, matching av_pix_fmt_desc_get geometry.
fn plane_dims(fmt: i32, w: i32, h: i32, p: usize) -> (usize, usize) {
    let d = av_pix_fmt_desc_get(fmt).unwrap();
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let mut pw = w as usize;
    let mut ph = h as usize;
    if p > 0 && !alpha {
        pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
    }
    (pw, ph)
}

/// Active row bytes of plane `p` (packed formats included).
fn plane_rowbytes(fmt: i32, w: i32, p: usize) -> usize {
    rustmpeg_util::av_image_get_linesize(fmt, w, p).unwrap() as usize
}

/// Build an allocated frame and copy compact input planes into it.
fn frame_from_raw(raw: &[u8], fmt: i32, w: i32, h: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    assert_eq!(rustmpeg_util::av_frame_get_buffer(&mut f, 0), 0);
    let mut off = 0usize;
    for p in 0..nb_planes(fmt) {
        let (pw, ph) = plane_dims(fmt, w, h, p);
        let row = plane_rowbytes(fmt, w, p);
        let _ = pw;
        let ls = f.linesize[p] as usize;
        for y in 0..ph {
            f.plane_mut(p)[y * ls..y * ls + row].copy_from_slice(&raw[off..off + row]);
            off += row;
        }
    }
    assert_eq!(off, raw.len());
    f
}

/// Compact the active area of every plane.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let mut out = Vec::new();
    for p in 0..nb_planes(fmt) {
        let (_pw, ph) = plane_dims(fmt, f.width, f.height, p);
        let row = plane_rowbytes(fmt, f.width, p);
        let ls = f.linesize[p] as usize;
        for y in 0..ph {
            out.extend_from_slice(&f.plane(p)[y * ls..y * ls + row]);
        }
    }
    out
}

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut l = Link::new(MEDIA_VIDEO);
    l.format = fmt;
    l.w = w;
    l.h = h;
    l.time_base = AVRational::new(1, 5);
    l
}

/// Split a compact multi-frame stream into frames of `fsz` bytes with
/// pts = 0, 1, 2, ... and duration = 1 (the rawvideo CLI timestamps).
fn frames_from_raw(raw: &[u8], fmt: i32, w: i32, h: i32, fsz: usize) -> Vec<AVFrame> {
    raw.chunks(fsz)
        .enumerate()
        .map(|(i, chunk)| {
            let mut f = frame_from_raw(chunk, fmt, w, h);
            f.pts = i as i64;
            f.duration = 1;
            f
        })
        .collect()
}

// ------------------------------------------------------------------ inputs

fixture!(in_yuv420p, "f50_in_yuv420p_64x48_6f.hex");
fixture!(in_rgb24, "f50_in_rgb24_64x48_6f.hex");
fixture!(in_gray, "f50_in_gray_64x48_6f.hex");

const W: i32 = 64;
const H: i32 = 48;

fn yuv420p_size() -> usize {
    W as usize * H as usize * 3 / 2
}

// ------------------------------------------------------------------ reverse

fixture!(rev_yuv420p, "f50_rev_yuv420p.hex");
fixture!(rev_rgb24, "f50_rev_rgb24.hex");
fixture!(rev_gray, "f50_rev_gray.hex");

#[test]
fn reverse_oracle() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let frames = frames_from_raw(&in_yuv420p(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size());
    let mut f = ReverseVideoFilter::parse("").unwrap();
    let out = rustmpeg_filter::filters50::run_stream(
        f.as_mut(),
        &link,
        frames,
        usize::MAX,
    )
    .unwrap();
    let raw: Vec<u8> = out.iter().flat_map(frame_to_raw).collect();
    assert_bytes_eq("rev_yuv420p", &raw, &rev_yuv420p());

    let link = link_for(AV_PIX_FMT_RGB24, W, H);
    let frames = frames_from_raw(&in_rgb24(), AV_PIX_FMT_RGB24, W, H, (W * H * 3) as usize);
    let mut f = ReverseVideoFilter::parse("").unwrap();
    let out = rustmpeg_filter::filters50::run_stream(f.as_mut(), &link, frames, usize::MAX).unwrap();
    let raw: Vec<u8> = out.iter().flat_map(frame_to_raw).collect();
    assert_bytes_eq("rev_rgb24", &raw, &rev_rgb24());

    let link = link_for(AV_PIX_FMT_GRAY8, W, H);
    let frames = frames_from_raw(&in_gray(), AV_PIX_FMT_GRAY8, W, H, (W * H) as usize);
    let mut f = ReverseVideoFilter::parse("").unwrap();
    let out = rustmpeg_filter::filters50::run_stream(f.as_mut(), &link, frames, usize::MAX).unwrap();
    let raw: Vec<u8> = out.iter().flat_map(frame_to_raw).collect();
    assert_bytes_eq("rev_gray", &raw, &rev_gray());
}

// --------------------------------------------------------------------- trim

fixture!(trim_frames, "f50_trim_frames.hex");
fixture!(trim_start, "f50_trim_start.hex");
fixture!(trim_endpts, "f50_trim_endpts.hex");
fixture!(trim_duration, "f50_trim_duration.hex");
fixture!(trim_endframe, "f50_trim_endframe.hex");
fixture!(trim_positional, "f50_trim_positional.hex");

fn run_trim(args: &str) -> Vec<u8> {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let frames = frames_from_raw(&in_yuv420p(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size());
    let mut f = TrimVideoFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        if let Some(of) = f.filter_frame(fr).unwrap() {
            out.extend_from_slice(&frame_to_raw(&of));
        }
    }
    out
}

#[test]
fn trim_oracle() {
    assert_bytes_eq("trim_frames", &run_trim("start_frame=1:end_frame=4"), &trim_frames());
    assert_bytes_eq("trim_start", &run_trim("start=0.4"), &trim_start());
    assert_bytes_eq("trim_endpts", &run_trim("end_pts=3"), &trim_endpts());
    assert_bytes_eq("trim_duration", &run_trim("duration=0.6"), &trim_duration());
    assert_bytes_eq("trim_endframe", &run_trim("end_frame=2"), &trim_endframe());
    assert_bytes_eq("trim_positional", &run_trim("1:4"), &trim_positional());
}

// --------------------------------------------------------------------- loop

fixture!(loop_231, "f50_loop_231.hex");
fixture!(loop_12, "f50_loop_12.hex");
fixture!(loop_time, "f50_loop_time.hex");
fixture!(loop_inf, "f50_loop_inf.hex");

fn run_loop_limit(args: &str, eof_limit: usize) -> Vec<u8> {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let frames = frames_from_raw(&in_yuv420p(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size());
    let mut f = LoopVideoFilter::parse(args).unwrap();
    let out =
        rustmpeg_filter::filters50::run_stream(f.as_mut(), &link, frames, eof_limit).unwrap();
    out.iter().flat_map(frame_to_raw).collect()
}

fn run_loop(args: &str) -> Vec<u8> {
    run_loop_limit(args, usize::MAX)
}

#[test]
fn loop_oracle() {
    assert_bytes_eq("loop_231", &run_loop("loop=2:size=3:start=1"), &loop_231());
    assert_bytes_eq("loop_12", &run_loop("loop=1:size=2"), &loop_12());
    assert_bytes_eq("loop_time", &run_loop("loop=3:size=2:time=0.4"), &loop_time());
    // loop=-1 is infinite: the CLI run was capped with -frames:v 10, so the
    // EOF drain is capped at the 4 remaining frames.
    assert_bytes_eq("loop_inf", &run_loop_limit("loop=-1:size=2", 4), &loop_inf());
}

// ------------------------------------------------------------------- select

fixture!(sel_mod, "f50_sel_mod.hex");
fixture!(sel_scene, "f50_sel_scene.hex");
fixture!(sel_between, "f50_sel_between.hex");
fixture!(sel_scene_rgb, "f50_sel_scene_rgb.hex");
fixture!(sel_gray_n, "f50_sel_gray_n.hex");

fn run_select_fmt(args: &str, raw: &[u8], fmt: i32, fsz: usize) -> Vec<u8> {
    let link = link_for(fmt, W, H);
    let frames = frames_from_raw(raw, fmt, W, H, fsz);
    let mut f = SelectVideoFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        if let Some(of) = f.filter_frame(&link, fr).unwrap() {
            out.extend_from_slice(&frame_to_raw(&of));
        }
    }
    out
}

fn run_select(args: &str) -> Vec<u8> {
    run_select_fmt(args, &in_yuv420p(), AV_PIX_FMT_YUV420P, yuv420p_size())
}

fn run_select_scores() -> Vec<String> {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let frames = frames_from_raw(&in_yuv420p(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size());
    let mut f = SelectVideoFilter::parse("expr=gte(scene\\,0)").unwrap();
    f.configure(&link).unwrap();
    let mut scores = Vec::new();
    for fr in frames {
        let of = f.filter_frame(&link, fr).unwrap().unwrap();
        let v = av_dict_get(of.metadata.as_ref(), "lavfi.scene_score", None, 0)
            .and_then(|e| e.value.clone())
            .unwrap_or_default();
        scores.push(v);
    }
    scores
}

#[test]
fn select_oracle() {
    assert_bytes_eq("sel_mod", &run_select("expr=not(mod(n\\,2))"), &sel_mod());
    assert_bytes_eq("sel_scene", &run_select("expr=gt(scene\\,0.0005)"), &sel_scene());
    assert_bytes_eq(
        "sel_between",
        &run_select("expr=between(t\\,0.2\\,0.8)"),
        &sel_between(),
    );
    // rgb24 goes through the three-plane scene SAD path.
    assert_bytes_eq(
        "sel_scene_rgb",
        &run_select_fmt(
            "expr=gt(scene\\,0.0005)",
            &in_rgb24(),
            AV_PIX_FMT_RGB24,
            (W * H * 3) as usize,
        ),
        &sel_scene_rgb(),
    );
    assert_bytes_eq(
        "sel_gray_n",
        &run_select_fmt("expr=lt(n\\,3)", &in_gray(), AV_PIX_FMT_GRAY8, (W * H) as usize),
        &sel_gray_n(),
    );
}

#[test]
fn select_scene_scores() {
    let want = String::from_utf8(unhex(include_str!(
        "fixtures/f50_sel_scene_scores.txt.hex"
    )))
    .unwrap();
    let want: Vec<&str> = want.lines().collect();
    let got = run_select_scores();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "scene score {i}");
    }
}

// ---------------------------------------------------------------- drawgraph

fixture!(dg_line, "f50_dg_line.hex");
fixture!(dg_bar, "f50_dg_bar.hex");
fixture!(dg_dot, "f50_dg_dot.hex");
fixture!(dg_picture, "f50_dg_picture.hex");
fixture!(dg_scroll, "f50_dg_scroll.hex");
fixture!(dg_rscroll, "f50_dg_rscroll.hex");
fixture!(dg_rate5, "f50_dg_rate5.hex");
fixture!(dg_barpic, "f50_dg_barpic.hex");

fn run_drawgraph(args: &str) -> Vec<u8> {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let frames = frames_from_raw(&in_yuv420p(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size());
    let mut stats = SignalStatsFilter::parse("").unwrap();
    stats.configure(&link).unwrap();
    let mut f = DrawGraphVideoFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        let sf = stats.filter_frame(&link, fr).unwrap();
        if let Some(of) = f.filter_frame(&link, sf).unwrap() {
            out.extend_from_slice(&frame_to_raw(&of));
        }
    }
    if let Some(of) = f.flush_frame().unwrap() {
        out.extend_from_slice(&frame_to_raw(&of));
    }
    out
}

#[test]
fn drawgraph_oracle() {
    assert_bytes_eq("dg_line", &run_drawgraph("size=48x24:m1=lavfi.signalstats.YAVG"), &dg_line());
    assert_bytes_eq(
        "dg_bar",
        &run_drawgraph(
            "size=48x24:m1=lavfi.signalstats.YAVG:m2=lavfi.signalstats.UAVG:mode=bar:slide=replace",
        ),
        &dg_bar(),
    );
    assert_bytes_eq(
        "dg_dot",
        &run_drawgraph("size=48x24:m1=lavfi.signalstats.SATAVG:mode=dot:fg1=0xff00ffff"),
        &dg_dot(),
    );
    assert_bytes_eq(
        "dg_picture",
        &run_drawgraph("size=48x24:m1=lavfi.signalstats.YAVG:slide=picture"),
        &dg_picture(),
    );
    assert_bytes_eq(
        "dg_scroll",
        &run_drawgraph(
            "size=48x24:m1=lavfi.signalstats.YAVG:m2=lavfi.signalstats.VAVG:slide=scroll",
        ),
        &dg_scroll(),
    );
    assert_bytes_eq(
        "dg_rscroll",
        &run_drawgraph(
            "size=48x24:m1=lavfi.signalstats.YAVG:mode=bar:slide=rscroll:bg=black",
        ),
        &dg_rscroll(),
    );
    assert_bytes_eq(
        "dg_rate5",
        &run_drawgraph("size=48x24:m1=lavfi.signalstats.YAVG:rate=5:min=-2:max=2"),
        &dg_rate5(),
    );
    assert_bytes_eq(
        "dg_barpic",
        &run_drawgraph(
            "size=48x24:m1=lavfi.signalstats.YAVG:m2=lavfi.signalstats.SATAVG:mode=bar:slide=picture",
        ),
        &dg_barpic(),
    );
}
