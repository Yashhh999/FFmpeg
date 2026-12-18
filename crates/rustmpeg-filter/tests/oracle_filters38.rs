//! Oracle differential for the filters38 filters (hqx, fspp, idet, pullup,
//! palettegen).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w96_filters38` from pinned
//! rawvideo inputs at 32x24 (rate 5, 8 frames; the interlaced pullup/idet
//! input has 16 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! `-vf` chain. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-only cases (idet) are compared value by value: per-frame
//! `lavfi.idet.*` metadata plus the uninit summary lines.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v 8 -pix_fmt F -f rawvideo` (the
//! interlaced input goes through `tinterlace=mode=interleave_top`; the
//! oracle chains prepend `setfield=tff|bff` to exercise the field flags).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::StreamFilter;
use rustmpeg_filter::filters38::{
    AV_PIX_FMT_BGR0, FsppFilter, HqxFilter, IdetFilter, PaletteGenFilter, PullupFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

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

// inputs (testsrc2)
fixture!(in_bgr0_8f, "f38_in_bgr0_8f.hex");
fixture!(in_yuv420p_8f, "f38_in_yuv420p_8f.hex");
fixture!(in_yuv444p_8f, "f38_in_yuv444p_8f.hex");
fixture!(in_gray_8f, "f38_in_gray_8f.hex");
fixture!(in_interlaced_yuv420p, "f38_in_interlaced_yuv420p.hex");

// idet
fixture!(idet_prog_meta, "f38_idet_prog_meta.hex");
fixture!(idet_prog_raw, "f38_idet_prog_raw.hex");
fixture!(idet_tff_meta, "f38_idet_tff_meta.hex");
fixture!(idet_tff_raw, "f38_idet_tff_raw.hex");
fixture!(idet_tff_hl25_meta, "f38_idet_tff_hl25_meta.hex");
fixture!(idet_tff_hl25_raw, "f38_idet_tff_hl25_raw.hex");
fixture!(idet_gray_meta, "f38_idet_gray_meta.hex");
fixture!(idet_gray_raw, "f38_idet_gray_raw.hex");
fixture!(idet_anlz_meta, "f38_idet_anlz_meta.hex");
fixture!(idet_anlz_raw, "f38_idet_anlz_raw.hex");

// pullup
fixture!(pullup_prog, "f38_pullup_prog.hex");
fixture!(pullup_tff, "f38_pullup_tff.hex");
fixture!(pullup_tff_jl0, "f38_pullup_tff_jl0.hex");
fixture!(pullup_bff, "f38_pullup_bff.hex");
fixture!(pullup_sb_neg, "f38_pullup_sb_neg.hex");
fixture!(pullup_sb_pos, "f38_pullup_sb_pos.hex");
fixture!(pullup_mp_u, "f38_pullup_mp_u.hex");

// palettegen
fixture!(pal_def, "f38_palettegen_def.hex");
fixture!(pal_16, "f38_palettegen_16.hex");
fixture!(pal_diff, "f38_palettegen_diff.hex");
fixture!(pal_notrans, "f38_palettegen_notrans.hex");
fixture!(pal_single, "f38_palettegen_single.hex");
fixture!(pal_red8, "f38_palettegen_red8.hex");

// hqx
fixture!(hqx_n3, "f38_hqx_n3.hex");
fixture!(hqx_n2, "f38_hqx_n2.hex");
fixture!(hqx_n4, "f38_hqx_n4.hex");

// fspp
fixture!(fspp_qp8, "f38_fspp_qp8.hex");

fixture!(fspp_qp4_s8, "f38_fspp_qp4_s8.hex");
fixture!(fspp_default, "f38_fspp_default.hex");
fixture!(fspp_qp10_444, "f38_fspp_qp10_444.hex");
fixture!(fspp_qp12_gray, "f38_fspp_qp12_gray.hex");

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
    let d = rustmpeg_util::av_pix_fmt_desc_get(fmt).expect("pixdesc");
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
    let d = rustmpeg_util::av_pix_fmt_desc_get(fmt).expect("pixdesc");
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
    let d = rustmpeg_util::av_pix_fmt_desc_get(f.format).expect("pixdesc");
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

fn frames_to_raw(frames: &[AVFrame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        out.extend_from_slice(&frame_to_raw(f));
    }
    out
}

fn video_link(fmt: i32, w: i32, h: i32) -> Link {
    let mut l = Link::new(MEDIA_VIDEO);
    l.format = fmt;
    l.w = w;
    l.h = h;
    l.time_base = AVRational::new(1, 5);
    l
}

// ================================================================== hqx

fn run_hqx(n: i32, input: Vec<AVFrame>) -> Vec<AVFrame> {
    let args = if n == 3 {
        String::new()
    } else {
        format!("n={n}")
    };
    let mut f = HqxFilter::parse(&args).unwrap();
    let link = video_link(AV_PIX_FMT_BGR0, 32, 24);
    f.configure(&link).unwrap();
    input
        .into_iter()
        .map(|fr| f.filter_frame(&link, fr).unwrap())
        .collect()
}

#[test]
fn hqx_n3_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_hqx(3, input);
    assert_bytes_eq("hqx n=3", &frames_to_raw(&out), &hqx_n3());
}

#[test]
fn hqx_n2_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_hqx(2, input);
    assert_bytes_eq("hqx n=2", &frames_to_raw(&out), &hqx_n2());
}

#[test]
fn hqx_n4_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_hqx(4, input);
    assert_bytes_eq("hqx n=4", &frames_to_raw(&out), &hqx_n4());
}

// ================================================================= fspp

fn run_fspp(args: &str, fmt: i32, w: i32, h: i32, input: Vec<AVFrame>) -> Vec<AVFrame> {
    let mut f = FsppFilter::parse(args).unwrap();
    let link = video_link(fmt, w, h);
    f.configure(&link).unwrap();
    input
        .into_iter()
        .map(|fr| f.filter_frame(&link, fr).unwrap())
        .collect()
}

#[test]
fn fspp_qp8_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    let out = run_fspp("qp=8", AV_PIX_FMT_YUV420P, 32, 24, input);
    assert_bytes_eq("fspp qp=8", &frames_to_raw(&out), &fspp_qp8());
}

#[test]
fn fspp_qp4_strength8_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    let out = run_fspp("qp=4:strength=8", AV_PIX_FMT_YUV420P, 32, 24, input);
    assert_bytes_eq("fspp qp=4 strength=8", &frames_to_raw(&out), &fspp_qp4_s8());
}

#[test]
fn fspp_default_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    let out = run_fspp("", AV_PIX_FMT_YUV420P, 32, 24, input);
    assert_bytes_eq("fspp default", &frames_to_raw(&out), &fspp_default());
}

#[test]
fn fspp_qp10_yuv444p_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_8f());
    let out = run_fspp("qp=10", AV_PIX_FMT_YUV444P, 32, 24, input);
    assert_bytes_eq("fspp qp=10 yuv444p", &frames_to_raw(&out), &fspp_qp10_444());
}

#[test]
fn fspp_qp12_gray_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_GRAY8, 32, 24, &in_gray_8f());
    let out = run_fspp("qp=12", AV_PIX_FMT_GRAY8, 32, 24, input);
    assert_bytes_eq("fspp qp=12 gray", &frames_to_raw(&out), &fspp_qp12_gray());
}
// ================================================================= idet

/// Parse a combined idet fixture: `frame:` headers delimit per-frame metadata,
/// `###` separates the uninit summary lines.
fn parse_idet_fixture(text: &str) -> (Vec<Vec<(String, String)>>, Vec<String>) {
    let mut frames: Vec<Vec<(String, String)>> = Vec::new();
    let mut summary = Vec::new();
    let mut in_summary = false;
    for line in text.lines() {
        if line == "###" {
            in_summary = true;
            continue;
        }
        if in_summary {
            if !line.trim().is_empty() {
                summary.push(line.to_string());
            }
            continue;
        }
        if line.starts_with("frame:") {
            frames.push(Vec::new());
        } else if let Some((k, v)) = line.split_once('=') {
            frames
                .last_mut()
                .expect("metadata before frame header")
                .push((k.to_string(), v.to_string()));
        }
    }
    (frames, summary)
}

#[allow(clippy::too_many_arguments)]
fn check_idet(
    name: &str,
    args: &str,
    fmt: i32,
    input_raw: &[u8],
    interlaced: bool,
    meta_hex: &[u8],
    raw_hex: &[u8],
) {
    let mut f = IdetFilter::parse(args).unwrap();
    let link = video_link(fmt, 32, 24);
    f.configure(&link).unwrap();
    let mut frames = frames_from_raw(fmt, 32, 24, input_raw);
    if interlaced {
        for fr in &mut frames {
            fr.flags |= rustmpeg_util::frame::frame_flag::INTERLACED
                | rustmpeg_util::frame::frame_flag::TOP_FIELD_FIRST;
        }
    }
    let mut out = Vec::new();
    for fr in frames {
        out.extend(f.push_frame(&link, fr).unwrap());
    }
    out.extend(f.flush(&link).unwrap());

    assert_bytes_eq(&format!("{name} raw"), &frames_to_raw(&out), raw_hex);

    let meta_text = String::from_utf8(meta_hex.to_vec()).unwrap();
    let (want_meta, want_summary) = parse_idet_fixture(&meta_text);
    assert_eq!(
        f.metadata_log.len(),
        want_meta.len(),
        "{name}: metadata frame count"
    );
    for (i, (got, want)) in f.metadata_log.iter().zip(&want_meta).enumerate() {
        assert_eq!(got, want, "{name}: metadata of frame {i}");
    }
    assert_eq!(f.summary_lines(), want_summary, "{name}: summary");
}

#[test]
fn idet_progressive_matches_ffmpeg() {
    check_idet(
        "idet prog",
        "",
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_8f(),
        false,
        &idet_prog_meta(),
        &idet_prog_raw(),
    );
}

#[test]
fn idet_tff_matches_ffmpeg() {
    check_idet(
        "idet tff",
        "",
        AV_PIX_FMT_YUV420P,
        &in_interlaced_yuv420p(),
        true,
        &idet_tff_meta(),
        &idet_tff_raw(),
    );
}

#[test]
fn idet_tff_half_life_matches_ffmpeg() {
    check_idet(
        "idet tff half_life=25",
        "half_life=25",
        AV_PIX_FMT_YUV420P,
        &in_interlaced_yuv420p(),
        true,
        &idet_tff_hl25_meta(),
        &idet_tff_hl25_raw(),
    );
}

#[test]
fn idet_gray_matches_ffmpeg() {
    check_idet(
        "idet gray",
        "",
        AV_PIX_FMT_GRAY8,
        &in_gray_8f(),
        false,
        &idet_gray_meta(),
        &idet_gray_raw(),
    );
}

#[test]
fn idet_analyze_interlaced_flag_matches_ffmpeg() {
    check_idet(
        "idet analyze_interlaced_flag=4",
        "analyze_interlaced_flag=4",
        AV_PIX_FMT_YUV420P,
        &in_interlaced_yuv420p(),
        true,
        &idet_anlz_meta(),
        &idet_anlz_raw(),
    );
}
// =============================================================== pullup

fn run_pullup(args: &str, input_raw: &[u8], interlaced: bool, bottom_first: bool) -> Vec<AVFrame> {
    use rustmpeg_util::frame::frame_flag;
    let mut f = PullupFilter::parse(args).unwrap();
    let link = video_link(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();
    let frames = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, input_raw);
    let mut out = Vec::new();
    for mut fr in frames {
        if interlaced {
            fr.flags |= frame_flag::INTERLACED;
            if bottom_first {
                fr.flags &= !frame_flag::TOP_FIELD_FIRST;
            } else {
                fr.flags |= frame_flag::TOP_FIELD_FIRST;
            }
        }
        out.extend(f.push_frame(&link, fr).unwrap());
    }
    out.extend(f.flush(&link).unwrap());
    out
}

#[test]
fn pullup_progressive_matches_ffmpeg() {
    let out = run_pullup("", &in_yuv420p_8f(), false, false);
    assert_bytes_eq("pullup prog", &frames_to_raw(&out), &pullup_prog());
}

#[test]
fn pullup_tff_matches_ffmpeg() {
    let out = run_pullup("", &in_interlaced_yuv420p(), true, false);
    assert_bytes_eq("pullup tff", &frames_to_raw(&out), &pullup_tff());
}

#[test]
fn pullup_tff_junk_matches_ffmpeg() {
    let out = run_pullup("jl=0:jr=0:jt=1:jb=1", &in_interlaced_yuv420p(), true, false);
    assert_bytes_eq("pullup tff jl=0", &frames_to_raw(&out), &pullup_tff_jl0());
}

#[test]
fn pullup_bff_matches_ffmpeg() {
    let out = run_pullup("", &in_interlaced_yuv420p(), true, true);
    assert_bytes_eq("pullup bff", &frames_to_raw(&out), &pullup_bff());
}
// ============================================================ palettegen

fn run_palettegen(args: &str, input: Vec<AVFrame>) -> Vec<AVFrame> {
    let mut f = PaletteGenFilter::parse(args).unwrap();
    let link = video_link(AV_PIX_FMT_BGR0, 32, 24);
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in input {
        out.extend(f.push_frame(&link, fr).unwrap());
    }
    out.extend(f.flush(&link).unwrap());
    out
}

#[test]
fn palettegen_default_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_palettegen("", input);
    assert_bytes_eq("palettegen default", &frames_to_raw(&out), &pal_def());
}

#[test]
fn palettegen_max_colors16_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_palettegen("max_colors=16", input);
    assert_bytes_eq("palettegen max_colors=16", &frames_to_raw(&out), &pal_16());
}

#[test]
fn palettegen_stats_diff_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_palettegen("stats_mode=diff", input);
    assert_bytes_eq(
        "palettegen stats_mode=diff",
        &frames_to_raw(&out),
        &pal_diff(),
    );
}

#[test]
fn palettegen_no_transparency_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_palettegen("reserve_transparent=0", input);
    assert_bytes_eq(
        "palettegen reserve_transparent=0",
        &frames_to_raw(&out),
        &pal_notrans(),
    );
}

#[test]
fn palettegen_stats_single_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_palettegen("stats_mode=single", input);
    assert_bytes_eq(
        "palettegen stats_mode=single",
        &frames_to_raw(&out),
        &pal_single(),
    );
}

#[test]
fn pullup_strict_breaks_matches_ffmpeg() {
    let out = run_pullup("sb=-1", &in_interlaced_yuv420p(), true, false);
    assert_bytes_eq("pullup sb=-1", &frames_to_raw(&out), &pullup_sb_neg());
    let out = run_pullup("sb=1", &in_interlaced_yuv420p(), true, false);
    assert_bytes_eq("pullup sb=1", &frames_to_raw(&out), &pullup_sb_pos());
}

#[test]
fn pullup_metric_plane_u_matches_ffmpeg() {
    let out = run_pullup("mp=u", &in_interlaced_yuv420p(), true, false);
    assert_bytes_eq("pullup mp=u", &frames_to_raw(&out), &pullup_mp_u());
}

#[test]
fn palettegen_transparency_color_matches_ffmpeg() {
    let input = frames_from_raw(AV_PIX_FMT_BGR0, 32, 24, &in_bgr0_8f());
    let out = run_palettegen("max_colors=8:transparency_color=red", input);
    assert_bytes_eq(
        "palettegen transparency_color=red",
        &frames_to_raw(&out),
        &pal_red8(),
    );
}
