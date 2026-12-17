//! Oracle differential for the filters15 filters (floodfill, gradfun,
//! histeq, hqdn3d, hysteresis).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w64_filters15` from pinned
//! lavfi sources at 64x48, rate 1, 1 or 2 frames, every run with
//! `-cpuflags 0 -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables
//! the x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`-f lavfi -i testsrc2=size=64x48:rate=1 -frames:v N -pix_fmt F
//! -f rawvideo`): `in_yuv420p`, `in_yuv420p_2f`, `in_yuv444p`, `in_yuva444p`,
//! `in_gbrp`, `in_gbrap`, `in_gray`, `in_rgb24`, `in_bgr24`, `in_rgba`,
//! `in_argb`, `in_abgr`, `in_bgra`, `in_yuv410p`, `in_yuv411p`, `in_yuv440p`,
//! `in_yuv422p`. Hysteresis second streams (`smptebars`/`rgbtestsrc`):
//! `in_alt_yuv420p`, `in_alt_gray`, `in_alt_gbrp`, `in_alt_yuva444p`,
//! `in_alt_yuv410p`. The `yuvj*` runs reuse the matching `yuv*` raw bytes
//! (identical layout).
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`)
//! and apply the matching `-vf` chain (for hysteresis
//! `-filter_complex "[0:v][1:v]hysteresis=..."` with two rawvideo inputs).
//! All rawvideo comparisons are byte-exact (`assert_eq` on the whole stream /
//! [`assert_bytes_eq`] with a first-mismatch report).
//!
//! `vf_gate.c` does not exist in FFmpeg release/9.1, so `gradfun` was
//! substituted as the next small deterministic `vf_*` filter.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::{HysteresisFilter, create_stream_filter};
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
fixture!(in_yuv420p, "f15_in_yuv420p.hex");
fixture!(in_yuv420p_2f, "f15_in_yuv420p_2f.hex");
fixture!(in_yuv444p, "f15_in_yuv444p.hex");
fixture!(in_yuva444p, "f15_in_yuva444p.hex");
fixture!(in_gbrp, "f15_in_gbrp.hex");
fixture!(in_gbrap, "f15_in_gbrap.hex");
fixture!(in_gray, "f15_in_gray.hex");
fixture!(in_rgb24, "f15_in_rgb24.hex");
fixture!(in_bgr24, "f15_in_bgr24.hex");
fixture!(in_rgba, "f15_in_rgba.hex");
fixture!(in_argb, "f15_in_argb.hex");
fixture!(in_abgr, "f15_in_abgr.hex");
fixture!(in_bgra, "f15_in_bgra.hex");
fixture!(in_yuv410p, "f15_in_yuv410p.hex");
fixture!(in_yuv411p, "f15_in_yuv411p.hex");
fixture!(in_yuv440p, "f15_in_yuv440p.hex");
fixture!(in_yuv422p, "f15_in_yuv422p.hex");
fixture!(in_alt_yuv420p, "f15_in_alt_yuv420p.hex");
fixture!(in_alt_yuv420p_2f, "f15_in_alt_yuv420p_2f.hex");
fixture!(in_alt_gray, "f15_in_alt_gray.hex");
fixture!(in_alt_gbrp, "f15_in_alt_gbrp.hex");
fixture!(in_alt_yuva444p, "f15_in_alt_yuva444p.hex");
fixture!(in_alt_yuv410p, "f15_in_alt_yuv410p.hex");

// floodfill
fixture!(ff_yuv444_seed, "f15_ff_yuv444_seed.hex");
fixture!(ff_yuva_seed, "f15_ff_yuva_seed.hex");
fixture!(ff_gbrp_seed, "f15_ff_gbrp_seed.hex");
fixture!(ff_gbrap_seed, "f15_ff_gbrap_seed.hex");
fixture!(ff_gray_seed, "f15_ff_gray_seed.hex");
fixture!(ff_yuv444_pos, "f15_ff_yuv444_pos.hex");
fixture!(ff_outside, "f15_ff_outside.hex");
fixture!(ff_explicit_same, "f15_ff_explicit_same.hex");
fixture!(ff_explicit_fill, "f15_ff_explicit_fill.hex");

// gradfun
fixture!(gf_default, "f15_gf_default.hex");
fixture!(gf_s3_r8, "f15_gf_s3_r8.hex");
fixture!(gf_min, "f15_gf_min.hex");
fixture!(gf_max, "f15_gf_max.hex");
fixture!(gf_r5, "f15_gf_r5.hex");
fixture!(gf_copy, "f15_gf_copy.hex");
fixture!(gf_gray, "f15_gf_gray.hex");
fixture!(gf_gbrp, "f15_gf_gbrp.hex");
fixture!(gf_yuv410p, "f15_gf_yuv410p.hex");
fixture!(gf_yuv440p, "f15_gf_yuv440p.hex");
fixture!(gf_yuv411p, "f15_gf_yuv411p.hex");
fixture!(gf_pos, "f15_gf_pos.hex");

// histeq
fixture!(he_rgba_default, "f15_he_rgba_default.hex");
fixture!(he_rgba_s03, "f15_he_rgba_s03.hex");
fixture!(he_rgba_i05, "f15_he_rgba_i05.hex");
fixture!(he_rgba_weak, "f15_he_rgba_weak.hex");
fixture!(he_rgba_strong, "f15_he_rgba_strong.hex");
fixture!(he_rgba_combo, "f15_he_rgba_combo.hex");
fixture!(he_rgba_s0, "f15_he_rgba_s0.hex");
fixture!(he_rgba_i0, "f15_he_rgba_i0.hex");
fixture!(he_rgba_pos, "f15_he_rgba_pos.hex");
fixture!(he_rgb24_default, "f15_he_rgb24_default.hex");
fixture!(he_bgr24_s05, "f15_he_bgr24_s05.hex");
fixture!(he_argb_default, "f15_he_argb_default.hex");
fixture!(he_abgr_default, "f15_he_abgr_default.hex");
fixture!(he_bgra_default, "f15_he_bgra_default.hex");

// hqdn3d
fixture!(hd_default, "f15_hd_default.hex");
fixture!(hd_explicit, "f15_hd_explicit.hex");
fixture!(hd_ls10, "f15_hd_ls10.hex");
fixture!(hd_2132, "f15_hd_2132.hex");
fixture!(hd_cs8ct2, "f15_hd_cs8ct2.hex");
fixture!(hd_yuv444p, "f15_hd_yuv444p.hex");
fixture!(hd_yuv422p, "f15_hd_yuv422p.hex");
fixture!(hd_yuv410p, "f15_hd_yuv410p.hex");
fixture!(hd_yuv411p, "f15_hd_yuv411p.hex");
fixture!(hd_yuv440p, "f15_hd_yuv440p.hex");

// hysteresis
fixture!(hy_default, "f15_hy_default.hex");
fixture!(hy_thr100, "f15_hy_thr100.hex");
fixture!(hy_planes1, "f15_hy_planes1.hex");
fixture!(hy_planes2, "f15_hy_planes2.hex");
fixture!(hy_planes0, "f15_hy_planes0.hex");
fixture!(hy_thr_max, "f15_hy_thr_max.hex");
fixture!(hy_pos, "f15_hy_pos.hex");
fixture!(hy_gray, "f15_hy_gray.hex");
fixture!(hy_gbrp, "f15_hy_gbrp.hex");
fixture!(hy_yuva444p, "f15_hy_yuva444p.hex");
fixture!(hy_yuv410p, "f15_hy_yuv410p.hex");
fixture!(hy_2f, "f15_hy_2f.hex");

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

/// Same as [`video_frame`] but with `pad` bytes of garbage at the end of
/// every row (linesize > active width), like ffmpeg's aligned buffers.
fn video_frame_padded(fmt: i32, w: i32, h: i32, raw: &[u8], pad: usize) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let linesizes = av_image_fill_linesizes(fmt, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let active = linesizes[p] as usize;
        let row = active + pad;
        let mut data = vec![0x7Fu8; row * ph];
        for r in 0..ph {
            data[r * row..r * row + active]
                .copy_from_slice(&raw[off + r * active..off + (r + 1) * active]);
        }
        f.buf[p] = Some(AVBuffer::from_bytes(&data));
        f.linesize[p] = row as i32;
        off += active * ph;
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

// ------------------------------------------------------- stream driver

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 1);
    link
}

fn run_stream_frames(spec: &str, fmt: i32, frames: Vec<AVFrame>) -> Vec<u8> {
    let mut flt = create_stream_filter(spec).expect("create filter");
    let link = link_for(
        fmt,
        frames.first().map_or(0, |f| f.width),
        frames.first().map_or(0, |f| f.height),
    );
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames.into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
        for o in flt.push_frame(&link, f).expect("push_frame") {
            out.extend_from_slice(&frame_to_raw(&o));
        }
    }
    for o in flt.flush(&link).expect("flush") {
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

/// Feed a whole rawvideo stream through a filters15 filter, concatenating
/// the output streams.
fn run_video(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    run_stream_frames(spec, fmt, frames_from_raw(fmt, w, h, raw))
}

fn run_video_padded(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8], pad: usize) -> Vec<u8> {
    let n = frame_bytes(fmt, w, h);
    let frames: Vec<AVFrame> = raw
        .chunks(n)
        .map(|c| video_frame_padded(fmt, w, h, c, pad))
        .collect();
    run_stream_frames(spec, fmt, frames)
}

/// Pair the frames of both streams through [`HysteresisFilter::filter_pair`]
/// (the framesync `sync=1` behaviour) and concatenate the outputs.
fn run_hysteresis(spec: &str, fmt: i32, w: i32, h: i32, base: &[u8], alt: &[u8]) -> Vec<u8> {
    let mut flt = HysteresisFilter::parse(spec).expect("parse hysteresis");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let bases = frames_from_raw(fmt, w, h, base);
    let alts = frames_from_raw(fmt, w, h, alt);
    assert_eq!(bases.len(), alts.len());
    let mut out = Vec::new();
    for (i, (b, a)) in bases.into_iter().zip(alts).enumerate() {
        let mut b = b;
        b.pts = i as i64;
        let o = flt.filter_pair(&b, &a).expect("filter_pair");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

fn run_hysteresis_padded(
    spec: &str,
    fmt: i32,
    w: i32,
    h: i32,
    base: &[u8],
    alt: &[u8],
    pad: usize,
) -> Vec<u8> {
    let nb = frame_bytes(fmt, w, h);
    let mut flt = HysteresisFilter::parse(spec).expect("parse hysteresis");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (b, a) in base.chunks(nb).zip(alt.chunks(nb)) {
        let b = video_frame_padded(fmt, w, h, b, pad);
        let a = video_frame_padded(fmt, w, h, a, pad);
        let o = flt.filter_pair(&b, &a).expect("filter_pair");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn padded_linesize_matches_tight() {
    // Real ffmpeg buffers are aligned; linesize > width must not change the
    // active pixels.
    for (spec, fmt, raw) in [
        (
            "floodfill=x=10:y=10:s0=-1:s1=-1:s2=-1:d0=235",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
        ),
        ("gradfun", AV_PIX_FMT_YUV420P, in_yuv420p()),
        ("histeq=strength=0.3", AV_PIX_FMT_RGBA, in_rgba()),
        ("hqdn3d", AV_PIX_FMT_YUV420P, in_yuv420p_2f()),
    ] {
        let tight = run_video(spec, fmt, 64, 48, &raw);
        for pad in [1usize, 7, 16] {
            assert_bytes_eq(
                &format!("{spec} pad={pad}"),
                &run_video_padded(spec, fmt, 64, 48, &raw, pad),
                &tight,
            );
        }
    }
    let tight = run_hysteresis(
        "",
        AV_PIX_FMT_YUV420P,
        64,
        48,
        &in_yuv420p(),
        &in_alt_yuv420p(),
    );
    for pad in [1usize, 7, 16] {
        assert_bytes_eq(
            &format!("hysteresis pad={pad}"),
            &run_hysteresis_padded(
                "",
                AV_PIX_FMT_YUV420P,
                64,
                48,
                &in_yuv420p(),
                &in_alt_yuv420p(),
                pad,
            ),
            &tight,
        );
    }
}

// -------------------------------------------------------------- floodfill

#[test]
fn oracle_ff_seed_formats() {
    for (spec, fmt, raw, want, name) in [
        (
            "floodfill=x=10:y=10:s0=-1:s1=-1:s2=-1:d0=235:d1=128:d2=128",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            ff_yuv444_seed(),
            "yuv444p",
        ),
        (
            "floodfill=x=20:y=10:s0=-1:s1=-1:s2=-1:s3=-1:d0=16:d1=240:d2=16:d3=255",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            ff_yuva_seed(),
            "yuva444p",
        ),
        (
            "floodfill=x=5:y=5:s0=-1:s1=-1:s2=-1:d0=255:d1=0:d2=0",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            ff_gbrp_seed(),
            "gbrp",
        ),
        (
            "floodfill=x=40:y=30:s0=-1:s1=-1:s2=-1:s3=-1:d0=0:d1=255:d2=0:d3=128",
            AV_PIX_FMT_GBRAP,
            in_gbrap(),
            ff_gbrap_seed(),
            "gbrap",
        ),
        (
            "floodfill=x=10:y=10:s0=-1:d0=255",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            ff_gray_seed(),
            "gray",
        ),
    ] {
        assert_bytes_eq(
            &format!("ff {name}"),
            &run_video(spec, fmt, 64, 48, &raw),
            &want,
        );
    }
}

#[test]
fn oracle_ff_options() {
    // positional shorthand: x y s0 s1 s2 s3 d0 d1 d2 d3
    assert_bytes_eq(
        "ff positional",
        &run_video(
            "floodfill=10:10:-1:-1:-1:200:100:50",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p(),
        ),
        &ff_yuv444_pos(),
    );
    // seed outside the frame -> pass-through
    assert_bytes_eq(
        "ff outside",
        &run_video(
            "floodfill=x=100:y=100:s0=-1:d0=255",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p(),
        ),
        &ff_outside(),
    );
    // explicit s values: matching seed colour
    assert_bytes_eq(
        "ff explicit same",
        &run_video(
            "floodfill=x=30:y=20:s0=64:s1=95:s2=133:d0=64:d1=95:d2=133",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p(),
        ),
        &ff_explicit_same(),
    );
    assert_bytes_eq(
        "ff explicit fill",
        &run_video(
            "floodfill=x=30:y=20:s0=64:s1=95:s2=133:d0=16:d1=140:d2=200",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p(),
        ),
        &ff_explicit_fill(),
    );
}

// ---------------------------------------------------------------- gradfun

#[test]
fn oracle_gf_default() {
    assert_bytes_eq(
        "gf default",
        &run_video("gradfun", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &gf_default(),
    );
    // positional shorthand: strength radius
    assert_bytes_eq(
        "gf positional",
        &run_video("gradfun=2.5:8", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &gf_pos(),
    );
}

#[test]
fn oracle_gf_options() {
    for (spec, want, name) in [
        ("gradfun=strength=3:radius=8", gf_s3_r8(), "s3 r8"),
        ("gradfun=strength=0.51:radius=4", gf_min(), "min"),
        ("gradfun=strength=64:radius=32", gf_max(), "max"),
        // odd radius is rounded to even in init()
        ("gradfun=radius=5", gf_r5(), "r5"),
        // FFMIN(w, h) <= 2 * radius -> plain copy
        ("gradfun=radius=32", gf_copy(), "copy"),
    ] {
        assert_bytes_eq(
            &format!("gf {name}"),
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
            &want,
        );
    }
}

#[test]
fn oracle_gf_formats() {
    for (spec, fmt, raw, want, name) in [
        ("gradfun", AV_PIX_FMT_GRAY8, in_gray(), gf_gray(), "gray"),
        ("gradfun", AV_PIX_FMT_GBRP, in_gbrp(), gf_gbrp(), "gbrp"),
        (
            "gradfun",
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            gf_yuv410p(),
            "yuv410p",
        ),
        (
            "gradfun",
            AV_PIX_FMT_YUV440P,
            in_yuv440p(),
            gf_yuv440p(),
            "yuv440p",
        ),
        (
            "gradfun",
            AV_PIX_FMT_YUV411P,
            in_yuv411p(),
            gf_yuv411p(),
            "yuv411p",
        ),
    ] {
        assert_bytes_eq(
            &format!("gf {name}"),
            &run_video(spec, fmt, 64, 48, &raw),
            &want,
        );
    }
}

// ----------------------------------------------------------------- histeq

#[test]
fn oracle_he_default() {
    assert_bytes_eq(
        "he rgba default",
        &run_video("histeq", AV_PIX_FMT_RGBA, 64, 48, &in_rgba()),
        &he_rgba_default(),
    );
    // positional shorthand: strength intensity antibanding
    assert_bytes_eq(
        "he positional",
        &run_video("histeq=0.5:0.3:weak", AV_PIX_FMT_RGBA, 64, 48, &in_rgba()),
        &he_rgba_pos(),
    );
}

#[test]
fn oracle_he_options() {
    for (spec, want, name) in [
        ("histeq=strength=0.3", he_rgba_s03(), "s03"),
        ("histeq=intensity=0.5", he_rgba_i05(), "i05"),
        ("histeq=antibanding=weak", he_rgba_weak(), "weak"),
        ("histeq=antibanding=strong", he_rgba_strong(), "strong"),
        (
            "histeq=strength=0.7:intensity=0.4:antibanding=strong",
            he_rgba_combo(),
            "combo",
        ),
        ("histeq=strength=0", he_rgba_s0(), "s0"),
        ("histeq=intensity=0", he_rgba_i0(), "i0"),
    ] {
        assert_bytes_eq(
            &format!("he {name}"),
            &run_video(spec, AV_PIX_FMT_RGBA, 64, 48, &in_rgba()),
            &want,
        );
    }
}

#[test]
fn oracle_he_formats() {
    for (spec, fmt, raw, want, name) in [
        (
            "histeq",
            AV_PIX_FMT_RGB24,
            in_rgb24(),
            he_rgb24_default(),
            "rgb24",
        ),
        (
            "histeq=strength=0.5",
            AV_PIX_FMT_BGR24,
            in_bgr24(),
            he_bgr24_s05(),
            "bgr24",
        ),
        (
            "histeq",
            AV_PIX_FMT_ARGB,
            in_argb(),
            he_argb_default(),
            "argb",
        ),
        (
            "histeq",
            AV_PIX_FMT_ABGR,
            in_abgr(),
            he_abgr_default(),
            "abgr",
        ),
        (
            "histeq",
            AV_PIX_FMT_BGRA,
            in_bgra(),
            he_bgra_default(),
            "bgra",
        ),
    ] {
        assert_bytes_eq(
            &format!("he {name}"),
            &run_video(spec, fmt, 64, 48, &raw),
            &want,
        );
    }
}

// ----------------------------------------------------------------- hqdn3d

#[test]
fn oracle_hd_default() {
    assert_bytes_eq(
        "hd default",
        &run_video("hqdn3d", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_2f()),
        &hd_default(),
    );
    // explicit 4:3:6:4.5 is the same as the derived defaults
    assert_bytes_eq(
        "hd explicit",
        &run_video(
            "hqdn3d=4:3:6:4.5",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p_2f(),
        ),
        &hd_explicit(),
    );
}

#[test]
fn oracle_hd_options() {
    for (spec, want, name) in [
        ("hqdn3d=luma_spatial=10", hd_ls10(), "ls10"),
        ("hqdn3d=2:1:3:2", hd_2132(), "2132"),
        (
            "hqdn3d=chroma_spatial=8:chroma_tmp=2",
            hd_cs8ct2(),
            "cs8 ct2",
        ),
    ] {
        assert_bytes_eq(
            &format!("hd {name}"),
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_2f()),
            &want,
        );
    }
}

#[test]
fn oracle_hd_formats() {
    for (fmt, raw, want, name) in [
        (AV_PIX_FMT_YUV444P, in_yuv444p(), hd_yuv444p(), "yuv444p"),
        (AV_PIX_FMT_YUV422P, in_yuv422p(), hd_yuv422p(), "yuv422p"),
        (AV_PIX_FMT_YUV410P, in_yuv410p(), hd_yuv410p(), "yuv410p"),
        (AV_PIX_FMT_YUV411P, in_yuv411p(), hd_yuv411p(), "yuv411p"),
        (AV_PIX_FMT_YUV440P, in_yuv440p(), hd_yuv440p(), "yuv440p"),
    ] {
        assert_bytes_eq(
            &format!("hd {name}"),
            &run_video("hqdn3d", fmt, 64, 48, &raw),
            &want,
        );
    }
}

#[test]
fn hd_yuvj_alias_matches_yuv() {
    // yuvj420p has the same layout as yuv420p; hqdn3d ignores range.
    assert_bytes_eq(
        "hd yuvj420p",
        &run_video("hqdn3d", AV_PIX_FMT_YUVJ420P, 64, 48, &in_yuv420p_2f()),
        &hd_default(),
    );
}

// -------------------------------------------------------------- hysteresis

#[test]
fn oracle_hy_default() {
    assert_bytes_eq(
        "hy default",
        &run_hysteresis(
            "",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in_alt_yuv420p(),
        ),
        &hy_default(),
    );
    // positional shorthand: planes threshold
    assert_bytes_eq(
        "hy positional",
        &run_hysteresis(
            "3:50",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in_alt_yuv420p(),
        ),
        &hy_pos(),
    );
    // yuvj420p alias
    assert_bytes_eq(
        "hy yuvj420p",
        &run_hysteresis(
            "",
            AV_PIX_FMT_YUVJ420P,
            64,
            48,
            &in_yuv420p(),
            &in_alt_yuv420p(),
        ),
        &hy_default(),
    );
}

#[test]
fn oracle_hy_multi_frame() {
    // Two frames through the same instance: the fill map and stack are
    // reset for every plane of every frame.
    assert_bytes_eq(
        "hy 2f",
        &run_hysteresis(
            "",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p_2f(),
            &in_alt_yuv420p_2f(),
        ),
        &hy_2f(),
    );
}

#[test]
fn oracle_hy_threshold() {
    for (spec, want, name) in [
        ("threshold=100", hy_thr100(), "thr100"),
        ("threshold=65535", hy_thr_max(), "thr max"),
    ] {
        assert_bytes_eq(
            &format!("hy {name}"),
            &run_hysteresis(
                spec,
                AV_PIX_FMT_YUV420P,
                64,
                48,
                &in_yuv420p(),
                &in_alt_yuv420p(),
            ),
            &want,
        );
    }
}

#[test]
fn oracle_hy_planes() {
    for (spec, want, name) in [
        ("planes=1", hy_planes1(), "planes1"),
        ("planes=2", hy_planes2(), "planes2"),
        ("planes=0", hy_planes0(), "planes0"),
    ] {
        assert_bytes_eq(
            &format!("hy {name}"),
            &run_hysteresis(
                spec,
                AV_PIX_FMT_YUV420P,
                64,
                48,
                &in_yuv420p(),
                &in_alt_yuv420p(),
            ),
            &want,
        );
    }
}

#[test]
fn oracle_hy_formats() {
    for (fmt, base, alt, want, name) in [
        (
            AV_PIX_FMT_GRAY8,
            in_gray(),
            in_alt_gray(),
            hy_gray(),
            "gray",
        ),
        (AV_PIX_FMT_GBRP, in_gbrp(), in_alt_gbrp(), hy_gbrp(), "gbrp"),
        (
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            in_alt_yuva444p(),
            hy_yuva444p(),
            "yuva444p",
        ),
        (
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            in_alt_yuv410p(),
            hy_yuv410p(),
            "yuv410p planes3",
        ),
    ] {
        let spec = if name.starts_with("yuv410p") {
            "planes=3"
        } else {
            ""
        };
        assert_bytes_eq(
            &format!("hy {name}"),
            &run_hysteresis(spec, fmt, 64, 48, &base, &alt),
            &want,
        );
    }
}

// ------------------------------------------------------------- graph path

#[test]
fn factory_registers_all_five() {
    for spec in [
        "floodfill=x=1:y=1:s0=-1:d0=9",
        "gradfun",
        "histeq=strength=0.3",
        "hqdn3d",
        "hysteresis=planes=1",
    ] {
        assert!(
            rustmpeg_filter::filters15::create_filter(spec).is_ok(),
            "{spec}"
        );
        assert!(
            rustmpeg_filter::filters15::create_stream_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(rustmpeg_filter::filters15::create_filter("notafilter").is_err());
    assert!(rustmpeg_filter::filters15::create_filter("histeq=bogus=1").is_err());
    assert!(rustmpeg_filter::filters15::create_filter("hysteresis=planes=16").is_err());
    assert!(rustmpeg_filter::filters15::create_filter("floodfill=x=65536").is_err());
    assert!(rustmpeg_filter::filters15::create_filter("hqdn3d=luma_spatial=-1").is_err());
    assert!(rustmpeg_filter::filters15::create_filter("gradfun=strength=0.5").is_err());
    assert!(rustmpeg_filter::filters15::create_filter("histeq=antibanding=3").is_err());
}

#[test]
fn graph_path_floodfill() {
    use rustmpeg_filter::filters15::create_filter;
    use rustmpeg_filter::graph::FilterGraph;

    let mut g = FilterGraph::new();
    g.add(
        create_filter("floodfill=x=10:y=10:s0=-1:s1=-1:s2=-1:d0=235:d1=128:d2=128")
            .expect("create"),
        "floodfill",
    );
    g.config(link_for(AV_PIX_FMT_YUV444P, 64, 48))
        .expect("config");
    let n = frame_bytes(AV_PIX_FMT_YUV444P, 64, 48);
    let frame = video_frame(AV_PIX_FMT_YUV444P, 64, 48, &in_yuv444p()[..n]);
    let out = g.push_frame(frame).expect("push");
    assert_bytes_eq(
        "graph floodfill",
        &frame_to_raw(&out),
        &ff_yuv444_seed()[..n],
    );
}

// ------------------------------------------------------- configure errors

#[test]
fn configure_errors() {
    // floodfill: 16-bit format is listed upstream but not ported
    let mut flt = create_stream_filter("floodfill").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_GRAY16LE, 64, 48)),
        Err(-22)
    );
    // floodfill: yuv420p is not in its 4:4:4-only list
    let mut flt = create_stream_filter("floodfill").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)),
        Err(-22)
    );
    // histeq: packed RGB only
    let mut flt = create_stream_filter("histeq").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)),
        Err(-22)
    );
    // hqdn3d: YUV only (gray is not listed)
    let mut flt = create_stream_filter("hqdn3d").expect("create");
    assert_eq!(flt.configure(&link_for(AV_PIX_FMT_GRAY8, 64, 48)), Err(-22));
    // hqdn3d: 10-bit format is listed upstream but not ported
    let mut flt = create_stream_filter("hqdn3d").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48)),
        Err(-22)
    );
    // gradfun: rgba is not listed
    let mut flt = create_stream_filter("gradfun").expect("create");
    assert_eq!(flt.configure(&link_for(AV_PIX_FMT_RGBA, 64, 48)), Err(-22));
    // gradfun: yuvj formats are not in the list either
    let mut flt = create_stream_filter("gradfun").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUVJ420P, 64, 48)),
        Err(-22)
    );
    // hysteresis: 16-bit format is listed upstream but not ported
    let mut flt = create_stream_filter("hysteresis").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48)),
        Err(-22)
    );
    // hysteresis: mismatched input sizes are rejected by filter_pair
    let mut flt = HysteresisFilter::parse("").expect("create");
    let link = link_for(AV_PIX_FMT_YUV420P, 64, 48);
    flt.configure(&link).expect("configure");
    let a = video_frame(
        AV_PIX_FMT_YUV420P,
        64,
        48,
        &in_yuv420p()[..frame_bytes(AV_PIX_FMT_YUV420P, 64, 48)],
    );
    let b = video_frame(
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p()[..frame_bytes(AV_PIX_FMT_YUV420P, 32, 24)],
    );
    assert_eq!(flt.filter_pair(&a, &b).err(), Some(-22));
}
