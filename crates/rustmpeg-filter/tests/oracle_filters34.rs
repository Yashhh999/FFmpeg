//! Oracle differential for the filters34 filters (blockdetect, blurdetect,
//! scdet, readvitc, photosensitivity).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w90_filters34` from pinned
//! rawvideo inputs at 32x24 (rate 5), every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and an explicit `-vf` chain.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream
//! byte-exactly. Metadata-only cases (blockdetect, blurdetect, scdet,
//! readvitc, and the metadata side of photosensitivity) are captured through
//! `metadata=mode=print` and compared line by line, together with the final
//! `block mean`/`blur mean` log values where the C prints them.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v 6 -pix_fmt F -f rawvideo`.

use rustmpeg_filter::filters34::{
    BlockDetectFilter, BlurDetectFilter, PhotoSensitivityFilter, ReadVitcFilter, SCDetFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_filter::FilterInstance;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_image_fill_linesizes, av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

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

/// Line-by-line text comparison with a compact first-mismatch report.
fn assert_text_eq(name: &str, got: &str, want: &str) {
    if got == want {
        return;
    }
    let g: Vec<&str> = got.lines().collect();
    let w: Vec<&str> = want.lines().collect();
    for i in 0..g.len().max(w.len()) {
        let (a, b) = (
            g.get(i).copied().unwrap_or("<missing>"),
            w.get(i).copied().unwrap_or("<missing>"),
        );
        if a != b {
            panic!("{name}: first mismatch at line {i}: got {a:?} want {b:?}");
        }
    }
    panic!("{name}: text mismatch");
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

// inputs (testsrc2, 6 frames, 32x24, rate 5)
fixture!(in_yuv420p_6f, "f34_in_yuv420p_6f.hex");
fixture!(in_rgb24_6f, "f34_in_rgb24_6f.hex");
fixture!(in_bgr24_6f, "f34_in_bgr24_6f.hex");
fixture!(in_gray_6f, "f34_in_gray_6f.hex");
fixture!(in_yuv444p_6f, "f34_in_yuv444p_6f.hex");
fixture!(in_gbrp_6f, "f34_in_gbrp_6f.hex");
fixture!(in_yuva420p_6f, "f34_in_yuva420p_6f.hex");
fixture!(in_nv12_6f, "f34_in_nv12_6f.hex");
fixture!(in_yuv410p_6f, "f34_in_yuv410p_6f.hex");
fixture!(in_yuv440p_6f, "f34_in_yuv440p_6f.hex");
fixture!(in_yuv411p_6f, "f34_in_yuv411p_6f.hex");
fixture!(in_yuvj420p_6f, "f34_in_yuvj420p_6f.hex");
fixture!(in_bgra_6f, "f34_in_bgra_6f.hex");
// crafted VITC frames (288x32, one frame each)
fixture!(in_vitc_gray, "f34_in_vitc_gray_1f.hex");
fixture!(in_vitc_gray_row10, "f34_in_vitc_gray_row10_1f.hex");
fixture!(in_vitc_gray_drop, "f34_in_vitc_gray_drop_1f.hex");
fixture!(in_vitc_gray_badcrc, "f34_in_vitc_gray_badcrc_1f.hex");
fixture!(in_vitc_yuv420p, "f34_in_vitc_yuv420p_1f.hex");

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

fn tagged_frames(fmt: i32, w: i32, h: i32, raw: &[u8], link: &Link) -> Vec<AVFrame> {
    frames_from_raw(fmt, w, h, raw)
        .into_iter()
        .enumerate()
        .map(|(i, mut fr)| {
            fr.pts = i as i64;
            fr.time_base = link.time_base;
            fr
        })
        .collect()
}

/// Run a 1:1 filter over tagged frames.
fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<AVFrame> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    tagged_frames(fmt, w, h, raw, &link)
        .into_iter()
        .map(|fr| flt.filter_frame(&link, fr).expect("filter_frame"))
        .collect()
}

/// Metadata dictionary as ordered `key=value` lines.
fn metadata_lines(f: &AVFrame) -> Vec<String> {
    match &f.metadata {
        Some(m) => m
            .entries()
            .iter()
            .map(|e| format!("{}={}", e.key, e.value.clone().unwrap_or_default()))
            .collect(),
        None => Vec::new(),
    }
}

/// Concatenate metadata lines of every output frame plus an optional final
/// summary line (`%.7f` of `total / frames`).
fn metadata_text(frames: &[AVFrame], summary: Option<(&str, f64)>) -> String {
    let mut lines = Vec::new();
    for f in frames {
        lines.extend(metadata_lines(f));
    }
    if let Some((name, v)) = summary {
        lines.push(format!("{name}={v:.7}"));
    }
    lines.join("\n") + "\n"
}

// ------------------------------------------------------------------ tests

// ============================================================ blockdetect

text_fixture!(block_default_yuv420p, "f34_block_default_yuv420p.hex");
text_fixture!(block_planes7_yuv420p, "f34_block_planes7_yuv420p.hex");
text_fixture!(block_period_yuv420p, "f34_block_period_yuv420p.hex");
text_fixture!(block_yuv444p, "f34_block_yuv444p.hex");
text_fixture!(block_gbrp, "f34_block_gbrp.hex");
text_fixture!(block_yuva420p, "f34_block_yuva420p.hex");
text_fixture!(block_yuv410p, "f34_block_yuv410p.hex");
text_fixture!(block_gray, "f34_block_gray.hex");
text_fixture!(block_yuvj420p, "f34_block_yuvj420p.hex");
text_fixture!(block_yuv440p, "f34_block_yuv440p.hex");
text_fixture!(block_yuv411p, "f34_block_yuv411p.hex");
text_fixture!(block_planes0_yuv420p, "f34_block_planes0_yuv420p.hex");

fn run_block(args: &str, fmt: i32, raw: &[u8]) -> String {
    let mut f = BlockDetectFilter::parse(args).expect("parse");
    let out = run_video(f.as_mut(), fmt, 32, 24, raw);
    let mean = f.block_total / f.nb_frames as f64;
    metadata_text(&out, Some(("mean", mean)))
}

#[test]
fn blockdetect_default_yuv420p() {
    let got = run_block("", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("blockdetect default", &got, &block_default_yuv420p());
}

#[test]
fn blockdetect_planes7_yuv420p() {
    let got = run_block("planes=7", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("blockdetect planes=7", &got, &block_planes7_yuv420p());
}

#[test]
fn blockdetect_period_yuv420p() {
    let got = run_block(
        "period_min=2:period_max=6",
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_6f(),
    );
    assert_text_eq("blockdetect period", &got, &block_period_yuv420p());
}

#[test]
fn blockdetect_yuv444p() {
    let got = run_block("", AV_PIX_FMT_YUV444P, &in_yuv444p_6f());
    assert_text_eq("blockdetect yuv444p", &got, &block_yuv444p());
}

#[test]
fn blockdetect_gbrp() {
    let got = run_block("planes=15", AV_PIX_FMT_GBRP, &in_gbrp_6f());
    assert_text_eq("blockdetect gbrp", &got, &block_gbrp());
}

#[test]
fn blockdetect_yuva420p() {
    let got = run_block("planes=15", AV_PIX_FMT_YUVA420P, &in_yuva420p_6f());
    assert_text_eq("blockdetect yuva420p", &got, &block_yuva420p());
}

#[test]
fn blockdetect_yuv410p() {
    let got = run_block("", AV_PIX_FMT_YUV410P, &in_yuv410p_6f());
    assert_text_eq("blockdetect yuv410p", &got, &block_yuv410p());
}

#[test]
fn blockdetect_gray() {
    let got = run_block("", AV_PIX_FMT_GRAY8, &in_gray_6f());
    assert_text_eq("blockdetect gray", &got, &block_gray());
}

#[test]
fn blockdetect_yuvj420p() {
    let got = run_block("", AV_PIX_FMT_YUVJ420P, &in_yuvj420p_6f());
    assert_text_eq("blockdetect yuvj420p", &got, &block_yuvj420p());
}

#[test]
fn blockdetect_yuv440p() {
    let got = run_block("", AV_PIX_FMT_YUV440P, &in_yuv440p_6f());
    assert_text_eq("blockdetect yuv440p", &got, &block_yuv440p());
}

#[test]
fn blockdetect_yuv411p() {
    let got = run_block("", AV_PIX_FMT_YUV411P, &in_yuv411p_6f());
    assert_text_eq("blockdetect yuv411p", &got, &block_yuv411p());
}

#[test]
fn blockdetect_planes0_yuv420p() {
    let got = run_block("planes=0", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("blockdetect planes=0", &got, &block_planes0_yuv420p());
}

// ============================================================= blurdetect

text_fixture!(blur_default_yuv420p, "f34_blur_default_yuv420p.hex");
text_fixture!(blur_gray, "f34_blur_gray.hex");
text_fixture!(blur_gbrp, "f34_blur_gbrp.hex");
text_fixture!(blur_block_yuv420p, "f34_blur_block_yuv420p.hex");
text_fixture!(blur_planes_yuv420p, "f34_blur_planes_yuv420p.hex");
text_fixture!(blur_thresh_yuv420p, "f34_blur_thresh_yuv420p.hex");
text_fixture!(blur_yuv411p, "f34_blur_yuv411p.hex");
text_fixture!(blur_planes0_yuv420p, "f34_blur_planes0_yuv420p.hex");

fn run_blur(args: &str, fmt: i32, raw: &[u8]) -> String {
    let mut f = BlurDetectFilter::parse(args).expect("parse");
    let out = run_video(f.as_mut(), fmt, 32, 24, raw);
    let mean = f.blur_total / f.nb_frames as f64;
    metadata_text(&out, Some(("mean", mean)))
}

#[test]
fn blurdetect_default_yuv420p() {
    let got = run_blur("", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("blurdetect default", &got, &blur_default_yuv420p());
}

#[test]
fn blurdetect_gray() {
    let got = run_blur("", AV_PIX_FMT_GRAY8, &in_gray_6f());
    assert_text_eq("blurdetect gray", &got, &blur_gray());
}

#[test]
fn blurdetect_gbrp() {
    let got = run_blur("planes=15", AV_PIX_FMT_GBRP, &in_gbrp_6f());
    assert_text_eq("blurdetect gbrp", &got, &blur_gbrp());
}

#[test]
fn blurdetect_block_yuv420p() {
    let got = run_blur(
        "block_width=16:block_height=8",
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_6f(),
    );
    assert_text_eq("blurdetect block", &got, &blur_block_yuv420p());
}

#[test]
fn blurdetect_planes_yuv420p() {
    let got = run_blur("planes=7", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("blurdetect planes", &got, &blur_planes_yuv420p());
}

#[test]
fn blurdetect_thresh_yuv420p() {
    let got = run_blur(
        "high=0.5:low=0.1:radius=10:block_pct=50",
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_6f(),
    );
    assert_text_eq("blurdetect thresh", &got, &blur_thresh_yuv420p());
}

#[test]
fn blurdetect_yuv411p() {
    let got = run_blur("", AV_PIX_FMT_YUV411P, &in_yuv411p_6f());
    assert_text_eq("blurdetect yuv411p", &got, &blur_yuv411p());
}

#[test]
fn blurdetect_planes0_yuv420p() {
    let got = run_blur("planes=0", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("blurdetect planes=0", &got, &blur_planes0_yuv420p());
}

// ================================================================= scdet

text_fixture!(scd_yuv420p, "f34_scd_yuv420p.hex");
text_fixture!(scd_rgb24, "f34_scd_rgb24.hex");
text_fixture!(scd_gbrp, "f34_scd_gbrp.hex");
text_fixture!(scd_nv12, "f34_scd_nv12.hex");
text_fixture!(scd_bgra, "f34_scd_bgra.hex");
text_fixture!(scd_threshold, "f34_scd_threshold.hex");
text_fixture!(scd_gray, "f34_scd_gray.hex");
text_fixture!(scd_yuvj420p, "f34_scd_yuvj420p.hex");
text_fixture!(scd_yuv444p, "f34_scd_yuv444p.hex");
fixture!(scd_pass_rgb24, "f34_scd_pass_rgb24.hex");
fixture!(scd_pass_zero_rgb24, "f34_scd_pass_zero_rgb24.hex");
fixture!(scd_pass_none_yuv420p, "f34_scd_pass_none_yuv420p.hex");

/// Run scdet, keeping only forwarded frames' metadata lines.
fn run_scd_meta(args: &str, fmt: i32, raw: &[u8]) -> String {
    let mut f = SCDetFilter::parse(args).expect("parse");
    let link = link_for(fmt, 32, 24);
    f.configure(&link).expect("configure");
    let mut lines = Vec::new();
    for fr in tagged_frames(fmt, 32, 24, raw, &link) {
        if let Some(o) = f.process(&link, fr).expect("process") {
            lines.extend(metadata_lines(&o));
        }
    }
    lines.join("\n") + "\n"
}

/// Run scdet, concatenating the forwarded frames' pixels.
fn run_scd_pixels(args: &str, fmt: i32, raw: &[u8]) -> Vec<u8> {
    let mut f = SCDetFilter::parse(args).expect("parse");
    let link = link_for(fmt, 32, 24);
    f.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for fr in tagged_frames(fmt, 32, 24, raw, &link) {
        if let Some(o) = f.process(&link, fr).expect("process") {
            bytes.extend_from_slice(&frame_to_raw(&o));
        }
    }
    bytes
}

#[test]
fn scdet_yuv420p() {
    let got = run_scd_meta("", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_text_eq("scdet yuv420p", &got, &scd_yuv420p());
}

#[test]
fn scdet_rgb24() {
    let got = run_scd_meta("", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_text_eq("scdet rgb24", &got, &scd_rgb24());
}

#[test]
fn scdet_gbrp() {
    let got = run_scd_meta("", AV_PIX_FMT_GBRP, &in_gbrp_6f());
    assert_text_eq("scdet gbrp", &got, &scd_gbrp());
}

#[test]
fn scdet_nv12() {
    let got = run_scd_meta("", AV_PIX_FMT_NV12, &in_nv12_6f());
    assert_text_eq("scdet nv12", &got, &scd_nv12());
}

#[test]
fn scdet_bgra() {
    let got = run_scd_meta("", AV_PIX_FMT_BGRA, &in_bgra_6f());
    assert_text_eq("scdet bgra", &got, &scd_bgra());
}

#[test]
fn scdet_threshold() {
    let got = run_scd_meta("threshold=0.1", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_text_eq("scdet threshold", &got, &scd_threshold());
}

#[test]
fn scdet_gray() {
    let got = run_scd_meta("", AV_PIX_FMT_GRAY8, &in_gray_6f());
    assert_text_eq("scdet gray", &got, &scd_gray());
}

#[test]
fn scdet_yuvj420p() {
    let got = run_scd_meta("", AV_PIX_FMT_YUVJ420P, &in_yuvj420p_6f());
    assert_text_eq("scdet yuvj420p", &got, &scd_yuvj420p());
}

#[test]
fn scdet_yuv444p() {
    let got = run_scd_meta("", AV_PIX_FMT_YUV444P, &in_yuv444p_6f());
    assert_text_eq("scdet yuv444p", &got, &scd_yuv444p());
}

#[test]
fn scdet_pass_rgb24() {
    let got = run_scd_pixels("sc_pass=1:threshold=0.1", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_bytes_eq("scdet sc_pass", &got, &scd_pass_rgb24());
}

#[test]
fn scdet_pass_zero_rgb24() {
    let got = run_scd_pixels("s=1:t=0", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_bytes_eq("scdet sc_pass=1 threshold=0", &got, &scd_pass_zero_rgb24());
}

#[test]
fn scdet_pass_none_yuv420p() {
    let got = run_scd_pixels("s=1:t=100", AV_PIX_FMT_YUV420P, &in_yuv420p_6f());
    assert_bytes_eq("scdet sc_pass=1 threshold=100", &got, &scd_pass_none_yuv420p());
}

// =============================================================== readvitc

text_fixture!(vitc_gray, "f34_vitc_gray.hex");
text_fixture!(vitc_gray_row10, "f34_vitc_gray_row10.hex");
text_fixture!(vitc_scan5, "f34_vitc_scan5.hex");
text_fixture!(vitc_scan_negs, "f34_vitc_scan_negs.hex");
text_fixture!(vitc_drop, "f34_vitc_drop.hex");
text_fixture!(vitc_badcrc, "f34_vitc_badcrc.hex");
text_fixture!(vitc_thrw, "f34_vitc_thrw.hex");
text_fixture!(vitc_thrb, "f34_vitc_thrb.hex");
text_fixture!(vitc_yuv420p, "f34_vitc_yuv420p.hex");
text_fixture!(vitc_scan0, "f34_vitc_scan0.hex");

/// Run readvitc over a rawvideo stream of the given geometry.
fn run_vitc(args: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> String {
    let mut f = ReadVitcFilter::parse(args).expect("parse");
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut lines = Vec::new();
    for fr in tagged_frames(fmt, w, h, raw, &link) {
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        lines.extend(metadata_lines(&o));
    }
    lines.join("\n") + "\n"
}

#[test]
fn readvitc_gray_no_vitc() {
    let got = run_vitc("", AV_PIX_FMT_GRAY8, 32, 24, &in_gray_6f());
    assert_text_eq("readvitc gray", &got, &vitc_gray());
}

#[test]
fn readvitc_finds_row10() {
    let got = run_vitc("", AV_PIX_FMT_GRAY8, 288, 32, &in_vitc_gray_row10());
    assert_text_eq("readvitc row10", &got, &vitc_gray_row10());
}

#[test]
fn readvitc_scan_max5() {
    let got = run_vitc(
        "scan_max=5",
        AV_PIX_FMT_GRAY8,
        288,
        32,
        &in_vitc_gray_row10(),
    );
    assert_text_eq("readvitc scan5", &got, &vitc_scan5());
}

#[test]
fn readvitc_scan_max_neg1() {
    let got = run_vitc(
        "scan_max=-1",
        AV_PIX_FMT_GRAY8,
        288,
        32,
        &in_vitc_gray_row10(),
    );
    assert_text_eq("readvitc scan -1", &got, &vitc_scan_negs());
}

#[test]
fn readvitc_drop_flag() {
    let got = run_vitc("", AV_PIX_FMT_GRAY8, 288, 32, &in_vitc_gray_drop());
    assert_text_eq("readvitc drop", &got, &vitc_drop());
}

#[test]
fn readvitc_bad_crc() {
    let got = run_vitc("", AV_PIX_FMT_GRAY8, 288, 32, &in_vitc_gray_badcrc());
    assert_text_eq("readvitc badcrc", &got, &vitc_badcrc());
}

#[test]
fn readvitc_thr_w() {
    let got = run_vitc("thr_w=0.9", AV_PIX_FMT_GRAY8, 288, 32, &in_vitc_gray());
    assert_text_eq("readvitc thr_w", &got, &vitc_thrw());
}

#[test]
fn readvitc_thr_b() {
    let got = run_vitc("thr_b=0.3", AV_PIX_FMT_GRAY8, 288, 32, &in_vitc_gray());
    assert_text_eq("readvitc thr_b", &got, &vitc_thrb());
}

#[test]
fn readvitc_yuv420p() {
    let got = run_vitc("", AV_PIX_FMT_YUV420P, 288, 32, &in_vitc_yuv420p());
    assert_text_eq("readvitc yuv420p", &got, &vitc_yuv420p());
}

#[test]
fn readvitc_scan_max0() {
    let got = run_vitc("scan_max=0", AV_PIX_FMT_GRAY8, 288, 32, &in_vitc_gray());
    assert_text_eq("readvitc scan0", &got, &vitc_scan0());
}

// ====================================================== photosensitivity

text_fixture!(photo_meta_rgb24, "f34_photo_meta_rgb24.hex");
fixture!(photo_rgb24, "f34_photo_rgb24.hex");
fixture!(photo_bgr24, "f34_photo_bgr24.hex");
fixture!(photo_thresh_rgb24, "f34_photo_thresh_rgb24.hex");
fixture!(photo_bypass_rgb24, "f34_photo_bypass_rgb24.hex");
fixture!(photo_blend0_rgb24, "f34_photo_blend0_rgb24.hex");
fixture!(photo_frames2_rgb24, "f34_photo_frames2_rgb24.hex");

fn run_photo_raw(args: &str, fmt: i32, raw: &[u8]) -> Vec<u8> {
    let mut f = PhotoSensitivityFilter::parse(args).expect("parse");
    let link = link_for(fmt, 32, 24);
    f.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for fr in tagged_frames(fmt, 32, 24, raw, &link) {
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

fn run_photo_meta(args: &str, fmt: i32, raw: &[u8]) -> String {
    let mut f = PhotoSensitivityFilter::parse(args).expect("parse");
    let link = link_for(fmt, 32, 24);
    f.configure(&link).expect("configure");
    let mut lines = Vec::new();
    for fr in tagged_frames(fmt, 32, 24, raw, &link) {
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        lines.extend(metadata_lines(&o));
    }
    lines.join("\n") + "\n"
}

#[test]
fn photosensitivity_rgb24() {
    let got = run_photo_raw("", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_bytes_eq("photosensitivity rgb24", &got, &photo_rgb24());
}

#[test]
fn photosensitivity_bgr24() {
    let got = run_photo_raw("", AV_PIX_FMT_BGR24, &in_bgr24_6f());
    assert_bytes_eq("photosensitivity bgr24", &got, &photo_bgr24());
}

#[test]
fn photosensitivity_threshold_rgb24() {
    let got = run_photo_raw(
        "threshold=0.1:blend=0.5:skip=3",
        AV_PIX_FMT_RGB24,
        &in_rgb24_6f(),
    );
    assert_bytes_eq("photosensitivity threshold", &got, &photo_thresh_rgb24());
}

#[test]
fn photosensitivity_bypass_rgb24() {
    let got = run_photo_raw("bypass=1", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_bytes_eq("photosensitivity bypass", &got, &photo_bypass_rgb24());
}

#[test]
fn photosensitivity_metadata_rgb24() {
    let got = run_photo_meta("", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_text_eq("photosensitivity metadata", &got, &photo_meta_rgb24());
}

#[test]
fn photosensitivity_blend0_rgb24() {
    let got = run_photo_raw("blend=0", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_bytes_eq("photosensitivity blend=0", &got, &photo_blend0_rgb24());
}

#[test]
fn photosensitivity_frames2_rgb24() {
    let got = run_photo_raw("frames=2", AV_PIX_FMT_RGB24, &in_rgb24_6f());
    assert_bytes_eq("photosensitivity frames=2", &got, &photo_frames2_rgb24());
}

// -------------------------------------------- format lists & option ranges

#[test]
fn format_lists_accept_and_reject() {
    let link = |fmt| link_for(fmt, 32, 24);

    // blockdetect/blurdetect: planar 8-bit list only (no packed RGB).
    assert!(BlockDetectFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_YUV420P))
        .is_ok());
    assert!(BlockDetectFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_RGB24))
        .is_err());
    assert!(BlurDetectFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_YUVA420P))
        .is_ok());
    assert!(BlurDetectFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_YUV420P10LE))
        .is_err());

    // scdet accepts packed RGB and many planar formats, not 10-bit.
    assert!(SCDetFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_RGB24))
        .is_ok());
    assert!(SCDetFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_NV12))
        .is_ok());
    assert!(SCDetFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_YUV420P10LE))
        .is_err());

    // readvitc: YUV-ish 8-bit list; rgba not in it.
    assert!(ReadVitcFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_YUV420P))
        .is_ok());
    assert!(ReadVitcFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_RGBA))
        .is_err());

    // photosensitivity: rgb24/bgr24 only.
    assert!(PhotoSensitivityFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_BGR24))
        .is_ok());
    assert!(PhotoSensitivityFilter::parse("")
        .unwrap()
        .configure(&link(AV_PIX_FMT_YUV420P))
        .is_err());
}

#[test]
fn option_ranges_are_enforced() {
    assert!(BlockDetectFilter::parse("period_min=2:period_max=64:planes=15").is_ok());
    assert!(BlockDetectFilter::parse("period_min=1").is_err());
    assert!(BlockDetectFilter::parse("period_max=65").is_err());
    assert!(BlockDetectFilter::parse("planes=16").is_err());

    assert!(BlurDetectFilter::parse("high=0:low=0:radius=1:block_pct=1").is_ok());
    assert!(BlurDetectFilter::parse("radius=0").is_err());
    assert!(BlurDetectFilter::parse("high=1.5").is_err());
    assert!(BlurDetectFilter::parse("block_pct=101").is_err());

    assert!(SCDetFilter::parse("threshold=0").is_ok());
    assert!(SCDetFilter::parse("t=100:s=1").is_ok());
    assert!(SCDetFilter::parse("threshold=101").is_err());
    assert!(SCDetFilter::parse("threshold=-1").is_err());

    assert!(ReadVitcFilter::parse("scan_max=-1:thr_b=0:thr_w=1").is_ok());
    assert!(ReadVitcFilter::parse("scan_max=-2").is_err());
    assert!(ReadVitcFilter::parse("thr_w=1.5").is_err());
    // black threshold above white threshold is an init error.
    assert!(ReadVitcFilter::parse("thr_b=0.8:thr_w=0.2").is_err());

    assert!(PhotoSensitivityFilter::parse("frames=2:skip=1024:blend=1").is_ok());
    assert!(PhotoSensitivityFilter::parse("frames=1").is_err());
    assert!(PhotoSensitivityFilter::parse("frames=241").is_err());
    assert!(PhotoSensitivityFilter::parse("skip=0").is_err());
    assert!(PhotoSensitivityFilter::parse("blend=2").is_err());
    assert!(PhotoSensitivityFilter::parse("threshold=0").is_err());
}
