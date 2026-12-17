//! Oracle differential for the filters24 filters (maskedthreshold, phase,
//! pseudocolor, selectivecolor, weave/doubleweave).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w76_filters24` from pinned
//! rawvideo inputs at 32x24, rate 1, every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo`; the
//! `_b_` companions are the same stream after `hflip` (the `reference`
//! input of maskedthreshold). All rawvideo comparisons are byte-exact.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters24::{
    MaskedThresholdFilter, PhaseFilter, PseudoColorFilter, SelectiveColorFilter, WeaveFilter,
};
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

// inputs
fixture!(in_yuv420p_6f, "f24_in_yuv420p_6f.hex");
fixture!(in_yuv420p_b_6f, "f24_in_yuv420p_b_6f.hex");
fixture!(in_yuv422p_6f, "f24_in_yuv422p_6f.hex");
fixture!(in_yuv444p_6f, "f24_in_yuv444p_6f.hex");
fixture!(in_yuv440p_6f, "f24_in_yuv440p_6f.hex");
fixture!(in_yuv440p_b_6f, "f24_in_yuv440p_b_6f.hex");
fixture!(in_gray_6f, "f24_in_gray_6f.hex");
fixture!(in_gray_b_6f, "f24_in_gray_b_6f.hex");
fixture!(in_gbrp_6f, "f24_in_gbrp_6f.hex");
fixture!(in_gbrp_b_6f, "f24_in_gbrp_b_6f.hex");
fixture!(in_rgb24_4f, "f24_in_rgb24_4f.hex");
fixture!(in_bgr24_4f, "f24_in_bgr24_4f.hex");
fixture!(in_rgba_4f, "f24_in_rgba_4f.hex");
fixture!(in_0rgb_4f, "f24_in_0rgb_4f.hex");
fixture!(in_yuva420p_4f, "f24_in_yuva420p_4f.hex");
fixture!(in_yuva420p_b_4f, "f24_in_yuva420p_b_4f.hex");
fixture!(in_yuv420p_23h_4f, "f24_in_yuv420p_23h_4f.hex");

// phase outputs
fixture!(phase_default_yuv420p, "f24_phase_default_yuv420p.hex");
fixture!(
    phase_progressive_yuv420p,
    "f24_phase_progressive_yuv420p.hex"
);
fixture!(phase_top_yuv420p, "f24_phase_top_yuv420p.hex");
fixture!(phase_bottom_yuv420p, "f24_phase_bottom_yuv420p.hex");
fixture!(
    phase_top_analyze_yuv420p,
    "f24_phase_top_analyze_yuv420p.hex"
);
fixture!(
    phase_bottom_analyze_yuv420p,
    "f24_phase_bottom_analyze_yuv420p.hex"
);
fixture!(phase_analyze_yuv420p, "f24_phase_analyze_yuv420p.hex");
fixture!(
    phase_full_analyze_yuv420p,
    "f24_phase_full_analyze_yuv420p.hex"
);
fixture!(phase_auto_yuv420p, "f24_phase_auto_yuv420p.hex");
fixture!(
    phase_auto_analyze_yuv420p,
    "f24_phase_auto_analyze_yuv420p.hex"
);
fixture!(phase_positional_yuv420p, "f24_phase_positional_yuv420p.hex");
fixture!(phase_default_gray, "f24_phase_default_gray.hex");
fixture!(phase_default_gbrp, "f24_phase_default_gbrp.hex");
fixture!(phase_default_yuv422p, "f24_phase_default_yuv422p.hex");
fixture!(phase_default_yuva420p, "f24_phase_default_yuva420p.hex");

// weave outputs
fixture!(weave_default_yuv420p, "f24_weave_default_yuv420p.hex");
fixture!(weave_top_yuv420p, "f24_weave_top_yuv420p.hex");
fixture!(weave_bottom_yuv420p, "f24_weave_bottom_yuv420p.hex");
fixture!(weave_pos_yuv420p, "f24_weave_pos_yuv420p.hex");
fixture!(doubleweave_yuv420p, "f24_doubleweave_yuv420p.hex");
fixture!(doubleweave_top_yuv420p, "f24_doubleweave_top_yuv420p.hex");
fixture!(weave_rgb24, "f24_weave_rgb24.hex");
fixture!(weave_gray, "f24_weave_gray.hex");
fixture!(weave_yuv422p, "f24_weave_yuv422p.hex");
fixture!(weave_oddh_yuv420p, "f24_weave_oddh_yuv420p.hex");
fixture!(doubleweave_oddh_yuv420p, "f24_doubleweave_oddh_yuv420p.hex");
fixture!(phase_oddh_yuv420p, "f24_phase_oddh_yuv420p.hex");

// maskedthreshold outputs
fixture!(mt_default, "f24_mt_default.hex");
fixture!(mt_t50, "f24_mt_t50.hex");
fixture!(mt_t0, "f24_mt_t0.hex");
fixture!(mt_t65535, "f24_mt_t65535.hex");
fixture!(mt_planes1, "f24_mt_planes1.hex");
fixture!(mt_planes2, "f24_mt_planes2.hex");
fixture!(mt_mode_diff, "f24_mt_mode_diff.hex");
fixture!(mt_mode_diff_planes1, "f24_mt_mode_diff_planes1.hex");
fixture!(mt_gray, "f24_mt_gray.hex");
fixture!(mt_gbrp, "f24_mt_gbrp.hex");
fixture!(mt_yuva420p, "f24_mt_yuva420p.hex");
fixture!(mt_yuv440p, "f24_mt_yuv440p.hex");

// selectivecolor outputs
fixture!(sc_default, "f24_sc_default.hex");
fixture!(sc_reds, "f24_sc_reds.hex");
fixture!(sc_reds_yellows, "f24_sc_reds_yellows.hex");
fixture!(sc_relative, "f24_sc_relative.hex");
fixture!(sc_multi, "f24_sc_multi.hex");
fixture!(sc_negative, "f24_sc_negative.hex");
fixture!(sc_rgba, "f24_sc_rgba.hex");
fixture!(sc_bgr24, "f24_sc_bgr24.hex");
fixture!(sc_0rgb, "f24_sc_0rgb.hex");
fixture!(sc_psfile_input, "f24_sc_psfile_input.hex");
fixture!(sc_psfile, "f24_sc_psfile.hex");

// pseudocolor outputs
fixture!(pc_default_yuv420p, "f24_pc_default_yuv420p.hex");
fixture!(pc_magma_gray, "f24_pc_magma_gray.hex");
fixture!(pc_magma_yuv420p, "f24_pc_magma_yuv420p.hex");
fixture!(pc_solar_yuv420p, "f24_pc_solar_yuv420p.hex");
fixture!(pc_cool_yuv420p, "f24_pc_cool_yuv420p.hex");
fixture!(pc_cool_gbrp, "f24_pc_cool_gbrp.hex");
fixture!(pc_magma_gbrp, "f24_pc_magma_gbrp.hex");
fixture!(pc_range1_yuv420p, "f24_pc_range1_yuv420p.hex");
fixture!(pc_range1_gbrp, "f24_pc_range1_gbrp.hex");
fixture!(pc_shadows_yuv420p, "f24_pc_shadows_yuv420p.hex");
fixture!(pc_index1_yuv420p, "f24_pc_index1_yuv420p.hex");
fixture!(pc_index1_yuv422p, "f24_pc_index1_yuv422p.hex");
fixture!(pc_index0_yuv422p, "f24_pc_index0_yuv422p.hex");
fixture!(pc_expr_yuva420p, "f24_pc_expr_yuva420p.hex");
fixture!(pc_expr_clip, "f24_pc_expr_clip.hex");
fixture!(pc_opacity_yuv420p, "f24_pc_opacity_yuv420p.hex");
fixture!(pc_helix_yuv420p, "f24_pc_helix_yuv420p.hex");
fixture!(pc_turbo_yuv420p, "f24_pc_turbo_yuv420p.hex");
fixture!(pc_heat_gray, "f24_pc_heat_gray.hex");
fixture!(pc_cividis_yuv444p, "f24_pc_cividis_yuv444p.hex");
fixture!(pc_inferno_yuv420p, "f24_pc_inferno_yuv420p.hex");
fixture!(pc_plasma_yuv420p, "f24_pc_plasma_yuv420p.hex");
fixture!(pc_viridis_yuv420p, "f24_pc_viridis_yuv420p.hex");
fixture!(pc_spectral_yuv420p, "f24_pc_spectral_yuv420p.hex");
fixture!(pc_range2_yuv420p, "f24_pc_range2_yuv420p.hex");
fixture!(pc_highlights_yuv420p, "f24_pc_highlights_yuv420p.hex");
fixture!(pc_nominal_yuv420p, "f24_pc_nominal_yuv420p.hex");
fixture!(pc_total_yuv420p, "f24_pc_total_yuv420p.hex");
fixture!(pc_blues_yuv420p, "f24_pc_blues_yuv420p.hex");
fixture!(pc_green_yuv420p, "f24_pc_green_yuv420p.hex");
fixture!(pc_fiery_yuv420p, "f24_pc_fiery_yuv420p.hex");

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
    link.time_base = AVRational::new(1, 1);
    link
}

/// Run 1:1 filters over the whole stream.
fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for (i, mut fr) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run a stream filter (frame delay) over the whole stream.
fn run_stream_video<F: rustmpeg_filter::filters15::StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut frames = frames_from_raw(fmt, w, h, raw);
    for (i, fr) in frames.iter_mut().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
    }
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

/// Run maskedthreshold over two streams paired by index.
fn run_masked(
    flt: &mut MaskedThresholdFilter,
    fmt: i32,
    w: i32,
    h: i32,
    src_raw: &[u8],
    ref_raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let srcs = frames_from_raw(fmt, w, h, src_raw);
    let refs = frames_from_raw(fmt, w, h, ref_raw);
    let mut bytes = Vec::new();
    for (i, (mut s, mut r)) in srcs.into_iter().zip(refs).enumerate() {
        s.pts = i as i64;
        r.pts = i as i64;
        s.time_base = link.time_base;
        r.time_base = link.time_base;
        flt.set_reference(r);
        let o = flt.filter_frame(&link, s).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

// ------------------------------------------------------------------ phase

#[test]
fn oracle_phase() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_default_yuv420p(),
            "phase default",
        ),
        (
            "mode=p",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_progressive_yuv420p(),
            "phase p",
        ),
        (
            "mode=t",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_top_yuv420p(),
            "phase t",
        ),
        (
            "mode=b",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_bottom_yuv420p(),
            "phase b",
        ),
        (
            "mode=T",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_top_analyze_yuv420p(),
            "phase T",
        ),
        (
            "mode=B",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_bottom_analyze_yuv420p(),
            "phase B",
        ),
        (
            "mode=u",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_analyze_yuv420p(),
            "phase u",
        ),
        (
            "mode=U",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_full_analyze_yuv420p(),
            "phase U",
        ),
        (
            "mode=a",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_auto_yuv420p(),
            "phase a",
        ),
        (
            "mode=A",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_auto_analyze_yuv420p(),
            "phase A",
        ),
        (
            "2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            phase_positional_yuv420p(),
            "phase positional",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            phase_default_gray(),
            "phase gray",
        ),
        (
            "",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            phase_default_gbrp(),
            "phase gbrp",
        ),
        (
            "",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            phase_default_yuv422p(),
            "phase yuv422p",
        ),
        (
            "",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            phase_default_yuva420p(),
            "phase yuva420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = PhaseFilter::parse(args).expect("parse phase");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }

    // odd height: chroma plane height is ceil(h/2) and the analysis loop
    // sees h - 3 rows
    let mut f = PhaseFilter::parse("mode=U").expect("parse phase");
    let got = run_video(f.as_mut(), AV_PIX_FMT_YUV420P, 32, 23, &in_yuv420p_23h_4f());
    assert_bytes_eq("phase odd height", &got, &phase_oddh_yuv420p());
}

// ------------------------------------------------------------------ weave

#[test]
fn oracle_weave() {
    for (args, double, fmt, raw, want, name) in [
        (
            "",
            false,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            weave_default_yuv420p(),
            "weave default",
        ),
        (
            "first_field=top",
            false,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            weave_top_yuv420p(),
            "weave top",
        ),
        (
            "first_field=bottom",
            false,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            weave_bottom_yuv420p(),
            "weave bottom",
        ),
        (
            "1",
            false,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            weave_pos_yuv420p(),
            "weave positional",
        ),
        (
            "",
            true,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            doubleweave_yuv420p(),
            "doubleweave",
        ),
        (
            "first_field=1",
            true,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            doubleweave_top_yuv420p(),
            "doubleweave top",
        ),
        (
            "",
            false,
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            weave_rgb24(),
            "weave rgb24",
        ),
        (
            "",
            false,
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            weave_gray(),
            "weave gray",
        ),
        (
            "",
            false,
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            weave_yuv422p(),
            "weave yuv422p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = WeaveFilter::parse_named(args, double).expect("parse weave");
        let got = run_stream_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }

    // odd height: the half-height chroma planes hit the `compensation`
    // row-drop (`2 * end > outheight`)
    for (args, double, want, name) in [
        ("", false, weave_oddh_yuv420p(), "weave odd height"),
        (
            "first_field=1",
            true,
            doubleweave_oddh_yuv420p(),
            "doubleweave odd height",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = WeaveFilter::parse_named(args, double).expect("parse weave");
        let got = run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 32, 23, &in_yuv420p_23h_4f());
        assert_bytes_eq(name, &got, &want);
    }
}

// -------------------------------------------------------- maskedthreshold

#[test]
fn oracle_maskedthreshold() {
    for (args, fmt, src, reference, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_default(),
            "maskedthreshold default",
        ),
        (
            "threshold=50",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_t50(),
            "maskedthreshold 50",
        ),
        (
            "0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_t0(),
            "maskedthreshold 0",
        ),
        (
            "65535",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_t65535(),
            "maskedthreshold 65535",
        ),
        (
            "planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_planes1(),
            "maskedthreshold planes=1",
        ),
        (
            "planes=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_planes2(),
            "maskedthreshold planes=2",
        ),
        (
            "mode=diff",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_mode_diff(),
            "maskedthreshold diff",
        ),
        (
            "30:1:diff",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            in_yuv420p_b_6f(),
            mt_mode_diff_planes1(),
            "maskedthreshold 30:1:diff",
        ),
        (
            "10",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            in_gray_b_6f(),
            mt_gray(),
            "maskedthreshold gray",
        ),
        (
            "20",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            in_gbrp_b_6f(),
            mt_gbrp(),
            "maskedthreshold gbrp",
        ),
        (
            "5",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            in_yuva420p_b_4f(),
            mt_yuva420p(),
            "maskedthreshold yuva420p",
        ),
        (
            "12",
            AV_PIX_FMT_YUV440P,
            in_yuv440p_6f(),
            in_yuv440p_b_6f(),
            mt_yuv440p(),
            "maskedthreshold yuv440p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = MaskedThresholdFilter::parse(args).expect("parse maskedthreshold");
        let got = run_masked(f.as_mut(), fmt, 32, 24, &src, &reference);
        assert_bytes_eq(name, &got, &want);
    }
}

// --------------------------------------------------------- selectivecolor

#[test]
fn oracle_selectivecolor() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            sc_default(),
            "selectivecolor default",
        ),
        (
            "reds='1 0 0 0'",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            sc_reds(),
            "selectivecolor reds",
        ),
        (
            "reds='1 0 0 0':yellows='0 1 0 0'",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            sc_reds_yellows(),
            "selectivecolor reds+yellows",
        ),
        (
            "correction_method=relative:reds='0.5 0 0 0'",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            sc_relative(),
            "selectivecolor relative",
        ),
        (
            "cyans='0 0.2 0 0':whites='0.1 0 0 0':neutrals='0 0 0.2 0':blacks='0 0 0 0.3'",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            sc_multi(),
            "selectivecolor multi",
        ),
        (
            "reds='-1 0 0 0'",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            sc_negative(),
            "selectivecolor negative",
        ),
        (
            "reds='0.5 0 0 0':blues='0 0 0.5 0'",
            AV_PIX_FMT_RGBA,
            in_rgba_4f(),
            sc_rgba(),
            "selectivecolor rgba",
        ),
        (
            "greens='0 0.5 0 0'",
            AV_PIX_FMT_BGR24,
            in_bgr24_4f(),
            sc_bgr24(),
            "selectivecolor bgr24",
        ),
        (
            "reds='0.5 0 0 0'",
            AV_PIX_FMT_0RGB,
            in_0rgb_4f(),
            sc_0rgb(),
            "selectivecolor 0rgb",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = SelectiveColorFilter::parse(args).expect("parse selectivecolor");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }

    // psfile option: the fixture bytes are written to a temp file and the
    // path is passed with the graphparser's colon escape (`C\:/...`).
    let dir = std::env::temp_dir().join("rustmpeg_f24_tests");
    std::fs::create_dir_all(&dir).expect("create dir");
    let path = dir.join("sel.ps");
    std::fs::write(&path, sc_psfile_input()).expect("write psfile");
    let escaped = path
        .display()
        .to_string()
        .replace('\\', "/")
        .replace(':', "\\:");
    let mut f = SelectiveColorFilter::parse(&format!("psfile='{escaped}'")).expect("parse psfile");
    let got = run_video(f.as_mut(), AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_4f());
    assert_bytes_eq("selectivecolor psfile", &got, &sc_psfile());
}

// ------------------------------------------------------------- pseudocolor

#[test]
fn oracle_pseudocolor() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_default_yuv420p(),
            "pseudocolor default",
        ),
        (
            "preset=magma",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            pc_magma_gray(),
            "pseudocolor magma gray",
        ),
        (
            "preset=magma",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_magma_yuv420p(),
            "pseudocolor magma yuv420p",
        ),
        (
            "preset=solar",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_solar_yuv420p(),
            "pseudocolor solar",
        ),
        (
            "preset=cool",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_cool_yuv420p(),
            "pseudocolor cool yuv420p",
        ),
        (
            "preset=cool",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            pc_cool_gbrp(),
            "pseudocolor cool gbrp",
        ),
        (
            "preset=magma",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            pc_magma_gbrp(),
            "pseudocolor magma gbrp",
        ),
        (
            "preset=range1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_range1_yuv420p(),
            "pseudocolor range1 yuv420p",
        ),
        (
            "preset=range1",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            pc_range1_gbrp(),
            "pseudocolor range1 gbrp",
        ),
        (
            "preset=shadows",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_shadows_yuv420p(),
            "pseudocolor shadows",
        ),
        (
            "index=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_index1_yuv420p(),
            "pseudocolor index=1 yuv420p",
        ),
        (
            "index=1",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            pc_index1_yuv422p(),
            "pseudocolor index=1 yuv422p",
        ),
        (
            "index=0",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            pc_index0_yuv422p(),
            "pseudocolor index=0 yuv422p",
        ),
        (
            "c0='val*2':c1='val/2':c2='255-val':c3='val'",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            pc_expr_yuva420p(),
            "pseudocolor expr yuva420p",
        ),
        (
            "c0='clip(val*3,0,255)':c1='if(gt(val,128),255,0)'",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_expr_clip(),
            "pseudocolor expr clip",
        ),
        (
            "preset=magma:opacity=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_opacity_yuv420p(),
            "pseudocolor opacity",
        ),
        (
            "preset=helix",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_helix_yuv420p(),
            "pseudocolor helix",
        ),
        (
            "preset=turbo",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_turbo_yuv420p(),
            "pseudocolor turbo",
        ),
        (
            "preset=heat",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            pc_heat_gray(),
            "pseudocolor heat gray",
        ),
        (
            "preset=cividis",
            AV_PIX_FMT_YUV444P,
            in_yuv444p_6f(),
            pc_cividis_yuv444p(),
            "pseudocolor cividis yuv444p",
        ),
        (
            "preset=inferno",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_inferno_yuv420p(),
            "pseudocolor inferno",
        ),
        (
            "preset=plasma",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_plasma_yuv420p(),
            "pseudocolor plasma",
        ),
        (
            "preset=viridis",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_viridis_yuv420p(),
            "pseudocolor viridis",
        ),
        (
            "preset=spectral",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_spectral_yuv420p(),
            "pseudocolor spectral",
        ),
        (
            "preset=range2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_range2_yuv420p(),
            "pseudocolor range2",
        ),
        (
            "preset=highlights",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_highlights_yuv420p(),
            "pseudocolor highlights",
        ),
        (
            "preset=nominal",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_nominal_yuv420p(),
            "pseudocolor nominal",
        ),
        (
            "preset=total",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_total_yuv420p(),
            "pseudocolor total",
        ),
        (
            "preset=blues",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_blues_yuv420p(),
            "pseudocolor blues",
        ),
        (
            "preset=green",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_green_yuv420p(),
            "pseudocolor green",
        ),
        (
            "preset=fiery",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            pc_fiery_yuv420p(),
            "pseudocolor fiery",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = PseudoColorFilter::parse(args).expect("parse pseudocolor");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}
