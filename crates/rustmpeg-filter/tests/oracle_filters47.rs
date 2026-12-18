//! Oracle differential for the filters47 filters (feedback, codecview,
//! mestimate, minterpolate, format).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w123_filters47` from pinned
//! rawvideo inputs, every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and explicit filter graphs. `-cpuflags 0` disables
//! the x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata cases compare the frame side data / colour properties.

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

use rustmpeg_filter::filters3::NegateFilter;
use rustmpeg_filter::filters47::{create_filter, FeedbackFilter};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVFrame, AVRational};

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
fixture!(in_yuv420p_64x48_6f, "f47_in_yuv420p_64x48_6f.hex");
fixture!(in_yuv444p_64x48_4f, "f47_in_yuv444p_64x48_4f.hex");
fixture!(in_rgb24_64x48_4f, "f47_in_rgb24_64x48_4f.hex");
fixture!(in_gray_64x48_4f, "f47_in_gray_64x48_4f.hex");
fixture!(in_yuva420p_64x48_4f, "f47_in_yuva420p_64x48_4f.hex");

// feedback (negate loop) outputs
fixture!(fb_neg_8_8_16_16, "f47_fb_neg_8_8_16_16.hex");
fixture!(fb_neg_full, "f47_fb_neg_full.hex");
fixture!(fb_neg_odd, "f47_fb_neg_odd.hex");
fixture!(fb_neg_clamp, "f47_fb_neg_clamp.hex");
fixture!(fb_neg_default, "f47_fb_neg_default.hex");
fixture!(fb_neg_rgb24, "f47_fb_neg_rgb24.hex");
fixture!(fb_neg_gray, "f47_fb_neg_gray.hex");
fixture!(fb_neg_yuv444p, "f47_fb_neg_yuv444p.hex");

// mestimate,codecview outputs
fixture!(mecv_mvtype, "f47_mecv_mvtype.hex");
fixture!(mecv_umh, "f47_mecv_umh.hex");
fixture!(mecv_ds, "f47_mecv_ds.hex");
fixture!(mecv_mvflags, "f47_mecv_mvflags.hex");
fixture!(mecv_tss, "f47_mecv_tss.hex");
fixture!(mecv_tdls, "f47_mecv_tdls.hex");
fixture!(mecv_ntss, "f47_mecv_ntss.hex");
fixture!(mecv_fss, "f47_mecv_fss.hex");
fixture!(mecv_hexbs, "f47_mecv_hexbs.hex");
fixture!(mecv_epzs, "f47_mecv_epzs.hex");
fixture!(mecv_mb8sp4, "f47_mecv_mb8sp4.hex");
fixture!(mecv_esa_sp4, "f47_mecv_esa_sp4.hex");

// minterpolate outputs
fixture!(mi_mci, "f47_mi_mci.hex");
fixture!(mi_blend, "f47_mi_blend.hex");
fixture!(mi_dup, "f47_mi_dup.hex");
fixture!(mi_bidir, "f47_mi_bidir.hex");
fixture!(mi_aobmc, "f47_mi_aobmc.hex");
fixture!(mi_vsbmc, "f47_mi_vsbmc.hex");
fixture!(mi_mb8, "f47_mi_mb8.hex");
fixture!(mi_umh, "f47_mi_umh.hex");
fixture!(mi_scd0, "f47_mi_scd0.hex");
fixture!(mi_fps7, "f47_mi_fps7.hex");
fixture!(mi_meds, "f47_mi_meds.hex");
fixture!(mi_yuva, "f47_mi_yuva.hex");

// format negotiation + auto-inserted scale outputs
fixture!(fmt_gray, "f47_fmt_gray.hex");
fixture!(fmt_yuv444p, "f47_fmt_yuv444p.hex");
fixture!(fmt_rgb24, "f47_fmt_rgb24.hex");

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

/// Build a frame from tightly-packed rawvideo bytes (plane order).
fn video_frame(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt_id).expect("pixdesc");
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt_id, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt_id;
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

/// Build a frame with `av_frame_get_buffer`'s aligned linesizes (what the
/// rawvideo decoder produces in the oracle) from tightly-packed bytes.
fn video_frame_aligned(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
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
            f.time_base = AVRational::new(1, 5);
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

fn link_for(fmt_id: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt_id;
    link.time_base = AVRational::new(1, 5);
    link
}

// ------------------------------------------------------------- feedback

/// The oracle graph `[0:v][blurin]feedback=...[out][blurout];[blurout]negate[blurin]`
/// with a single-threaded synchronous loop: for each main frame, take the crop,
/// negate it (the crate's `NegateFilter`), paste it back.
fn run_feedback_negate(opts: &str, raw: &[u8]) -> Vec<u8> {
    run_feedback_negate_fmt(opts, "yuv420p", raw)
}

/// The same loop for an arbitrary pixel format.
fn run_feedback_negate_fmt(opts: &str, fmt_name: &str, raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let (w, h) = (64, 48);
    let link = link_for(fmt_id, w, h);
    let mut fb = FeedbackFilter::parse(opts).expect("parse feedback");
    fb.config_input(&link).expect("configure feedback");
    let mut neg = NegateFilter::parse("").expect("parse negate");
    neg.configure(&link).expect("configure negate");

    let mut out = Vec::new();
    for f in frames_from_raw(fmt_id, w, h, raw) {
        let crop = fb.push_main(f).expect("feedout");
        let negated = neg.filter_frame(&link, crop).expect("negate");
        let main = fb
            .combine(negated)
            .expect("combine")
            .expect("delayed frame");
        out.extend_from_slice(&frame_to_raw(&main));
    }
    out
}

#[test]
fn feedback_negate_region() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "feedback x=8:y=8:w=16:h=16",
        &run_feedback_negate("x=8:y=8:w=16:h=16", &input),
        &fb_neg_8_8_16_16(),
    );
}

#[test]
fn feedback_negate_full_frame() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "feedback x=0:y=0:w=64:h=48",
        &run_feedback_negate("x=0:y=0:w=64:h=48", &input),
        &fb_neg_full(),
    );
}

#[test]
fn feedback_negate_odd_region() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "feedback x=3:y=5:w=7:h=9",
        &run_feedback_negate("x=3:y=5:w=7:h=9", &input),
        &fb_neg_odd(),
    );
}

#[test]
fn feedback_negate_clamped_position() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "feedback x=60:y=40:w=16:h=16",
        &run_feedback_negate("x=60:y=40:w=16:h=16", &input),
        &fb_neg_clamp(),
    );
}

#[test]
fn feedback_negate_defaults() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "feedback defaults",
        &run_feedback_negate("", &input),
        &fb_neg_default(),
    );
}

#[test]
fn feedback_negate_other_formats() {
    for (name, input, want) in [
        ("rgb24", in_rgb24_64x48_4f(), fb_neg_rgb24()),
        ("gray", in_gray_64x48_4f(), fb_neg_gray()),
        ("yuv444p", in_yuv444p_64x48_4f(), fb_neg_yuv444p()),
    ] {
        assert_bytes_eq(
            &format!("feedback x=5:y=7:w=11:h=9 on {name}"),
            &run_feedback_negate_fmt("x=5:y=7:w=11:h=9", name, &input),
            &want,
        );
    }
}

#[test]
fn feedback_fifo_order() {
    let fmt_id = fmt("yuv420p");
    let link = link_for(fmt_id, 64, 48);
    let mut fb = FeedbackFilter::parse("w=8:h=8").expect("parse");
    fb.config_input(&link).expect("configure");
    let frames = frames_from_raw(fmt_id, 64, 48, &in_yuv420p_64x48_6f());
    let f0 = frames[0].clone();
    let f1 = frames[1].clone();
    let c0 = fb.push_main(f0.clone()).expect("crop0");
    let _c1 = fb.push_main(f1.clone()).expect("crop1");
    assert_eq!(fb.fifo_len(), 2);
    let o0 = fb.combine(c0).expect("combine0").expect("out0");
    assert!(o0.is_writable());
    assert_eq!(fb.fifo_len(), 1);
}

// ----------------------------------------------------- mestimate+codecview

/// Run `mestimate=<me_args>,codecview=<cv_args>` over a rawvideo stream
/// (the C chain, driven frame by frame with the EOF flush).
fn run_mestimate_codecview(raw: &[u8], me_args: &str, cv_args: &str) -> Vec<u8> {
    let fmt_id = fmt("yuv420p");
    let link = link_for(fmt_id, 64, 48);
    let mut mef =
        rustmpeg_filter::filters47::MestimateFilter::parse(me_args).expect("parse mestimate");
    mef.config_input(&link).expect("configure mestimate");
    let mut cv =
        rustmpeg_filter::filters47::CodecviewFilter::parse(cv_args).expect("parse codecview");
    cv.config_input(&link).expect("configure codecview");

    let mut out_frames = Vec::new();
    for f in frames_from_raw(fmt_id, 64, 48, raw) {
        if let Some(o) = mef.filter_frame(Some(f)).expect("mestimate") {
            out_frames.push(o);
        }
    }
    if let Some(o) = mef.filter_frame(None).expect("mestimate flush") {
        out_frames.push(o);
    }

    let mut bytes = Vec::new();
    for f in out_frames {
        let o = cv.filter(f).expect("codecview");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

#[test]
fn mestimate_codecview_mv_type() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "mestimate,codecview=mv_type=fp+bp",
        &run_mestimate_codecview(&input, "", "mv_type=fp+bp"),
        &mecv_mvtype(),
    );
}

#[test]
fn mestimate_codecview_umh() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "mestimate=method=umh,codecview=mv_type=fp+bp",
        &run_mestimate_codecview(&input, "method=umh", "mv_type=fp+bp"),
        &mecv_umh(),
    );
}

#[test]
fn mestimate_codecview_ds() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "mestimate=method=ds,codecview=mv_type=fp+bp",
        &run_mestimate_codecview(&input, "method=ds", "mv_type=fp+bp"),
        &mecv_ds(),
    );
}

#[test]
fn mestimate_codecview_all_methods() {
    let input = in_yuv420p_64x48_6f();
    for (method, want) in [
        ("tss", mecv_tss()),
        ("tdls", mecv_tdls()),
        ("ntss", mecv_ntss()),
        ("fss", mecv_fss()),
        ("hexbs", mecv_hexbs()),
        ("epzs", mecv_epzs()),
    ] {
        assert_bytes_eq(
            &format!("mestimate=method={method}"),
            &run_mestimate_codecview(&input, &format!("method={method}"), "mv_type=fp+bp"),
            &want,
        );
    }
}

#[test]
fn mestimate_codecview_mb8_search4() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "mestimate=mb_size=8:search_param=4",
        &run_mestimate_codecview(&input, "mb_size=8:search_param=4", "mv_type=fp+bp"),
        &mecv_mb8sp4(),
    );
}

#[test]
fn mestimate_codecview_esa_search4() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "mestimate=method=esa:search_param=4",
        &run_mestimate_codecview(&input, "method=esa:search_param=4", "mv_type=fp+bp"),
        &mecv_esa_sp4(),
    );
}

#[test]
fn mestimate_codecview_mv_flags() {
    // pict_type is NONE on rawvideo input, so the `mv` option draws nothing.
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "mestimate,codecview=mv=pf+bf+bb",
        &run_mestimate_codecview(&input, "", "mv=pf+bf+bb"),
        &mecv_mvflags(),
    );
}

// ------------------------------------------------------------ minterpolate

/// Run `minterpolate=<args>` over a rawvideo stream, concatenating every
/// emitted frame.
fn run_minterpolate(raw: &[u8], args: &str) -> Vec<u8> {
    let fmt_id = fmt("yuv420p");
    let link = link_for(fmt_id, 64, 48);
    let mut mi =
        rustmpeg_filter::filters47::MinterpolateFilter::parse(args).expect("parse minterpolate");
    mi.config_input(&link).expect("configure minterpolate");
    let mut bytes = Vec::new();
    let n = frame_bytes(fmt_id, 64, 48);
    for (i, c) in raw.chunks(n).enumerate() {
        let mut f = video_frame_aligned(fmt_id, 64, 48, c);
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 5);
        for o in mi.filter_frame(f).expect("minterpolate") {
            bytes.extend_from_slice(&frame_to_raw(&o));
        }
    }
    bytes
}

#[test]
fn minterpolate_dup() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "minterpolate=fps=10:mi_mode=dup",
        &run_minterpolate(&input, "fps=10:mi_mode=dup"),
        &mi_dup(),
    );
}

#[test]
fn minterpolate_blend() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "minterpolate=fps=10:mi_mode=blend",
        &run_minterpolate(&input, "fps=10:mi_mode=blend"),
        &mi_blend(),
    );
}

#[test]
fn minterpolate_mci() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "minterpolate=fps=10",
        &run_minterpolate(&input, "fps=10"),
        &mi_mci(),
    );
}

#[test]
fn minterpolate_options() {
    let input = in_yuv420p_64x48_6f();
    for (args, want) in [
        ("fps=10:me_mode=bidir", mi_bidir()),
        ("fps=10:mc_mode=aobmc", mi_aobmc()),
        ("fps=10:vsbmc=1", mi_vsbmc()),
        ("fps=10:mb_size=8", mi_mb8()),
        ("fps=10:me=umh", mi_umh()),
        ("fps=10:scd_threshold=0", mi_scd0()),
        ("fps=7", mi_fps7()),
        ("fps=10:me=ds", mi_meds()),
    ] {
        assert_bytes_eq(
            &format!("minterpolate={args}"),
            &run_minterpolate(&input, args),
            &want,
        );
    }
}

// ----------------------------------------------------------------- format

/// The CLI chain `format=pix_fmts=<name>` followed by the auto-inserted
/// `scale`: negotiate the format for a yuv420p input, then convert.
fn run_format(raw: &[u8], pix_fmts: &str) -> Vec<u8> {
    let fmt_id = fmt("yuv420p");
    let link = link_for(fmt_id, 64, 48);
    let mut f =
        rustmpeg_filter::filters47::FormatSpecFilter::parse(&format!("pix_fmts={pix_fmts}"), false)
            .expect("parse format");
    f.configure(&link).expect("configure format");
    let out_fmts = f.query_formats(link.format);
    let best = rustmpeg_filter::graph::best_video_format(&out_fmts, link.format);
    let mut bytes = Vec::new();
    for fr in frames_from_raw(fmt_id, 64, 48, raw) {
        let converted = rustmpeg_swscale::convert_frame(&fr, best).expect("convert");
        bytes.extend_from_slice(&frame_to_raw(&converted));
    }
    bytes
}

#[test]
fn format_negotiates_gray() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "format=pix_fmts=gray",
        &run_format(&input, "gray"),
        &fmt_gray(),
    );
}

#[test]
fn format_negotiates_yuv444p() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "format=pix_fmts=yuv444p",
        &run_format(&input, "yuv444p"),
        &fmt_yuv444p(),
    );
}

#[test]
fn format_negotiates_rgb24() {
    let input = in_yuv420p_64x48_6f();
    assert_bytes_eq(
        "format=pix_fmts=rgb24",
        &run_format(&input, "rgb24"),
        &fmt_rgb24(),
    );
}

#[test]
fn minterpolate_yuva420p() {
    // Alpha plane (plane 3) goes through the same motion field as luma.
    let input = in_yuva420p_64x48_4f();
    let fmt_id = fmt("yuva420p");
    let link = link_for(fmt_id, 64, 48);
    let mut mi = rustmpeg_filter::filters47::MinterpolateFilter::parse("fps=10").expect("parse");
    mi.config_input(&link).expect("configure");
    let n = frame_bytes(fmt_id, 64, 48);
    let mut bytes = Vec::new();
    for (i, c) in input.chunks(n).enumerate() {
        let mut f = video_frame_aligned(fmt_id, 64, 48, c);
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 5);
        for o in mi.filter_frame(f).expect("minterpolate") {
            bytes.extend_from_slice(&frame_to_raw(&o));
        }
    }
    assert_bytes_eq("minterpolate=fps=10 on yuva420p", &bytes, &mi_yuva());
}

#[test]
fn filters47_factory() {
    assert!(create_filter("feedback=x=1:y=2:w=3:h=4").is_ok());
    assert!(create_filter("mestimate=method=epzs").is_ok());
    assert!(create_filter("codecview=mv=pf+bf+bb").is_ok());
    assert!(create_filter("minterpolate=fps=10").is_ok());
    assert!(create_filter("format=pix_fmts=gray").is_ok());
    assert!(create_filter("noformat=pix_fmts=yuv420p").is_ok());
    assert!(create_filter("nope").is_err());
}
