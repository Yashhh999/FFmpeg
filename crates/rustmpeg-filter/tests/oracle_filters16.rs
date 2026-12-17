//! Oracle differential for the filters16 filters (lenscorrection, limiter,
//! maskedclamp, maskedmin/max, median).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w66_filters16` from pinned
//! rawvideo inputs at 64x48, rate 1, one frame, every run with
//! `-cpuflags 0 -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables
//! the x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`ffmpeg -f lavfi -i SRC=size=64x48:rate=1 -frames:v 1 -pix_fmt F
//! -f rawvideo`): `testsrc2` for `in_*`, `smptebars` for `alt_*` and
//! `rgbtestsrc` for `alt2_*` in yuv420p/gbrp/gray/yuva444p. Filter runs re-read
//! the raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`) and apply the
//! matching `-vf` chain (for the three-input filters
//! `-filter_complex "[0:v][1:v][2:v]maskedclamp=..."` with three rawvideo
//! inputs). All rawvideo comparisons are byte-exact.
//!
//! `limiter`'s `min`/`max` = `auto` depend on `AVFrame.color_range`; the port's
//! [`LimiterFilter`] has a `color_range` field instead. The rawvideo decoder
//! leaves the range unspecified, so every fixture uses
//! `AVCOL_RANGE_UNSPECIFIED` except `lim_auto_mpeg_yuv420p`, whose oracle chain
//! starts with `setrange=mpeg` (tagged MPEG range -> MPEG 16..235/240).

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters16::{
    AVCOL_RANGE_MPEG, AVCOL_RANGE_UNSPECIFIED, LenscorrectionFilter, LimiterFilter,
    MaskedClampFilter, MaskedMinMaxFilter, MedianFilter, create_stream_filter,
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
fixture!(in_yuv420p, "f16_in_yuv420p.hex");
fixture!(in_yuv444p, "f16_in_yuv444p.hex");
fixture!(in_yuva444p, "f16_in_yuva444p.hex");
fixture!(in_gbrp, "f16_in_gbrp.hex");
fixture!(in_gray, "f16_in_gray.hex");
fixture!(in_yuv410p, "f16_in_yuv410p.hex");
fixture!(in_yuv440p, "f16_in_yuv440p.hex");
fixture!(in_yuvj420p, "f16_in_yuvj420p.hex");
fixture!(alt_yuv420p, "f16_alt_yuv420p.hex");
fixture!(alt_gbrp, "f16_alt_gbrp.hex");
fixture!(alt2_yuv420p, "f16_alt2_yuv420p.hex");
fixture!(alt2_gbrp, "f16_alt2_gbrp.hex");
fixture!(alt_yuva444p, "f16_alt_yuva444p.hex");
fixture!(alt2_yuva444p, "f16_alt2_yuva444p.hex");
fixture!(alt_gray, "f16_alt_gray.hex");
fixture!(alt2_gray, "f16_alt2_gray.hex");

// lenscorrection
fixture!(lc_default_yuv420p, "f16_lc_default_yuv420p.hex");
fixture!(lc_k05_yuv420p, "f16_lc_k05_yuv420p.hex");
fixture!(lc_pos_gbrp, "f16_lc_pos_gbrp.hex");
fixture!(lc_bilin_yuv420p, "f16_lc_bilin_yuv420p.hex");
fixture!(lc_bilin_gbrp, "f16_lc_bilin_gbrp.hex");
fixture!(lc_fc_red_yuv420p, "f16_lc_fc_red_yuv420p.hex");
fixture!(lc_fc_yellow_gbrp, "f16_lc_fc_yellow_gbrp.hex");
fixture!(lc_fc_yellow_yuva444p, "f16_lc_fc_yellow_yuva444p.hex");
fixture!(lc_gray, "f16_lc_gray.hex");
fixture!(lc_yuva444p, "f16_lc_yuva444p.hex");
fixture!(lc_yuv410p, "f16_lc_yuv410p.hex");
fixture!(lc_yuv440p, "f16_lc_yuv440p.hex");

// limiter
fixture!(lim_default_yuv420p, "f16_lim_default_yuv420p.hex");
fixture!(lim_16_235_yuv420p, "f16_lim_16_235_yuv420p.hex");
fixture!(lim_0_128_yuv420p, "f16_lim_0_128_yuv420p.hex");
fixture!(lim_planes1_yuv420p, "f16_lim_planes1_yuv420p.hex");
fixture!(lim_planes4_yuv420p, "f16_lim_planes4_yuv420p.hex");
fixture!(lim_planes0_yuv420p, "f16_lim_planes0_yuv420p.hex");
fixture!(lim_min_auto_yuv420p, "f16_lim_min_auto_yuv420p.hex");
fixture!(lim_max_auto_yuv420p, "f16_lim_max_auto_yuv420p.hex");
fixture!(lim_auto_mpeg_yuv420p, "f16_lim_auto_mpeg_yuv420p.hex");
fixture!(lim_auto_yuvj420p, "f16_lim_auto_yuvj420p.hex");
fixture!(lim_gbrp, "f16_lim_gbrp.hex");
fixture!(lim_yuva444p, "f16_lim_yuva444p.hex");
fixture!(lim_gray, "f16_lim_gray.hex");
fixture!(lim_yuv410p, "f16_lim_yuv410p.hex");

// maskedclamp
fixture!(mc_default_yuv420p, "f16_mc_default_yuv420p.hex");
fixture!(mc_under_over_yuv420p, "f16_mc_under_over_yuv420p.hex");
fixture!(mc_planes1_yuv420p, "f16_mc_planes1_yuv420p.hex");
fixture!(mc_planes2_yuv420p, "f16_mc_planes2_yuv420p.hex");
fixture!(mc_planes0_yuv420p, "f16_mc_planes0_yuv420p.hex");
fixture!(mc_big_yuv420p, "f16_mc_big_yuv420p.hex");
fixture!(mc_gbrp, "f16_mc_gbrp.hex");
fixture!(mc_gray, "f16_mc_gray.hex");
fixture!(mc_yuva444p, "f16_mc_yuva444p.hex");

// maskedmin / maskedmax
fixture!(mm_min_default_yuv420p, "f16_mm_min_default_yuv420p.hex");
fixture!(mm_min_planes1_yuv420p, "f16_mm_min_planes1_yuv420p.hex");
fixture!(mm_min_gbrp, "f16_mm_min_gbrp.hex");
fixture!(mm_min_gray, "f16_mm_min_gray.hex");
fixture!(mm_max_default_yuv420p, "f16_mm_max_default_yuv420p.hex");
fixture!(mm_max_planes2_yuv420p, "f16_mm_max_planes2_yuv420p.hex");
fixture!(mm_max_gbrp, "f16_mm_max_gbrp.hex");

// median
fixture!(md_default_yuv420p, "f16_md_default_yuv420p.hex");
fixture!(md_r2_yuv420p, "f16_md_r2_yuv420p.hex");
fixture!(md_r3_p25_yuv420p, "f16_md_r3_p25_yuv420p.hex");
fixture!(md_planes1_yuv420p, "f16_md_planes1_yuv420p.hex");
fixture!(md_rv2_yuv420p, "f16_md_rv2_yuv420p.hex");
fixture!(md_rv0_yuv420p, "f16_md_rv0_yuv420p.hex");
fixture!(md_p0_yuv420p, "f16_md_p0_yuv420p.hex");
fixture!(md_p1_yuv420p, "f16_md_p1_yuv420p.hex");
fixture!(md_gbrp, "f16_md_gbrp.hex");
fixture!(md_gray, "f16_md_gray.hex");
fixture!(md_yuv444p, "f16_md_yuv444p.hex");
fixture!(md_yuva444p, "f16_md_yuva444p.hex");
fixture!(md_yuv410p, "f16_md_yuv410p.hex");
fixture!(md_clip_yuv410p, "f16_md_clip_yuv410p.hex");
fixture!(md_r127_yuv420p, "f16_md_r127_yuv420p.hex");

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

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 1);
    link
}

// ------------------------------------------------------- drivers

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

/// Strip the filter name from a `name=args` spec (`parse` takes args only).
fn filter_args(spec: &str) -> &str {
    spec.split_once('=').map_or("", |(_, a)| a)
}

/// limiter with the frame color-range tag the rawvideo decoder would attach
/// (the port has no color_range on AVFrame, see the module docs).
fn run_limiter(spec: &str, color_range: i32, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let mut flt = LimiterFilter::parse(filter_args(spec)).expect("parse limiter");
    flt.color_range = color_range;
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

fn run_masked_clamp(
    spec: &str,
    fmt: i32,
    w: i32,
    h: i32,
    base: &[u8],
    dark: &[u8],
    bright: &[u8],
) -> Vec<u8> {
    let mut flt = MaskedClampFilter::parse(filter_args(spec)).expect("parse maskedclamp");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let bases = frames_from_raw(fmt, w, h, base);
    let darks = frames_from_raw(fmt, w, h, dark);
    let brights = frames_from_raw(fmt, w, h, bright);
    assert_eq!(bases.len(), darks.len());
    assert_eq!(bases.len(), brights.len());
    let mut out = Vec::new();
    for ((b, d), br) in bases.into_iter().zip(darks).zip(brights) {
        let o = flt.filter_triple(&b, &d, &br).expect("filter_triple");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

fn run_masked_minmax(
    spec: &str,
    maskedmin: bool,
    fmt: i32,
    w: i32,
    h: i32,
    src: &[u8],
    f1: &[u8],
    f2: &[u8],
) -> Vec<u8> {
    let mut flt =
        MaskedMinMaxFilter::parse(filter_args(spec), maskedmin).expect("parse maskedminmax");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let srcs = frames_from_raw(fmt, w, h, src);
    let f1s = frames_from_raw(fmt, w, h, f1);
    let f2s = frames_from_raw(fmt, w, h, f2);
    assert_eq!(srcs.len(), f1s.len());
    assert_eq!(srcs.len(), f2s.len());
    let mut out = Vec::new();
    for ((s, a), b) in srcs.into_iter().zip(f1s).zip(f2s) {
        let o = flt.filter_triple(&s, &a, &b).expect("filter_triple");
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
            "lenscorrection=k1=0.5:k2=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        (
            "lenscorrection=i=bilinear:k1=0.5",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
        ),
        ("limiter=min=16:max=235", AV_PIX_FMT_YUV420P, in_yuv420p()),
        ("median=radius=2", AV_PIX_FMT_YUV420P, in_yuv420p()),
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
}

// -------------------------------------------------------- lenscorrection

#[test]
fn unsupported_formats_rejected() {
    // rgb24 is in none of the five pix_fmts lists and the 10-bit formats only
    // exist for the unported 16-bit template paths: configure fails with
    // EINVAL (the C graph would auto-insert a conversion instead).
    for fmt in [AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P10LE] {
        let link = link_for(fmt, 64, 48);
        let mut f = LenscorrectionFilter::parse("").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "lenscorrection {fmt}");
        let mut f = LimiterFilter::parse("").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "limiter {fmt}");
        let mut f = MaskedClampFilter::parse("").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "maskedclamp {fmt}");
        let mut f = MaskedMinMaxFilter::parse("", true).unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "maskedmin {fmt}");
        let mut f = MedianFilter::parse("").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "median {fmt}");
    }
}

#[test]
fn oracle_lenscorrection() {
    for (spec, fmt, raw, want, name) in [
        (
            "lenscorrection",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lc_default_yuv420p(),
            "default yuv420p",
        ),
        (
            "lenscorrection=k1=0.5:k2=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lc_k05_yuv420p(),
            "k1=0.5 k2=0.5 yuv420p",
        ),
        (
            "lenscorrection=k1=-0.5:k2=0.25:cx=0.3:cy=0.7",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            lc_pos_gbrp(),
            "center gbrp",
        ),
        (
            "lenscorrection=i=bilinear:k1=0.5:k2=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lc_bilin_yuv420p(),
            "bilinear yuv420p",
        ),
        (
            "lenscorrection=i=1:cx=0.25:cy=0.75:k1=0.3:k2=-0.2",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            lc_bilin_gbrp(),
            "bilinear center gbrp",
        ),
        (
            "lenscorrection=fc=red:k1=0.4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lc_fc_red_yuv420p(),
            "fc=red yuv420p",
        ),
        (
            "lenscorrection=fc=yellow@0.5:k1=0.4",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            lc_fc_yellow_gbrp(),
            "fc=yellow@0.5 gbrp",
        ),
        (
            "lenscorrection=fc=yellow@0.5:k1=0.4",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            lc_fc_yellow_yuva444p(),
            "fc=yellow@0.5 yuva444p (alpha 127)",
        ),
        (
            "lenscorrection=k1=0.5",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            lc_gray(),
            "gray",
        ),
        (
            "lenscorrection=k1=0.5",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            lc_yuva444p(),
            "yuva444p",
        ),
        (
            "lenscorrection=k1=0.5",
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            lc_yuv410p(),
            "yuv410p",
        ),
        (
            "lenscorrection=k1=0.5:k2=-0.3",
            AV_PIX_FMT_YUV440P,
            in_yuv440p(),
            lc_yuv440p(),
            "yuv440p",
        ),
    ] {
        assert_bytes_eq(
            &format!("lenscorrection {name}"),
            &run_video(spec, fmt, 64, 48, &raw),
            &want,
        );
    }
}

// --------------------------------------------------------------- limiter

#[test]
fn oracle_limiter() {
    for (spec, cr, fmt, raw, want, name) in [
        (
            "limiter",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_default_yuv420p(),
            "default yuv420p",
        ),
        (
            "limiter=min=16:max=235",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_16_235_yuv420p(),
            "16..235 yuv420p",
        ),
        (
            "limiter=min=0:max=128",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_0_128_yuv420p(),
            "0..128 yuv420p",
        ),
        (
            "limiter=min=16:max=235:planes=1",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_planes1_yuv420p(),
            "planes=1 yuv420p",
        ),
        (
            "limiter=min=16:max=235:planes=4",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_planes4_yuv420p(),
            "planes=4 yuv420p",
        ),
        (
            "limiter=min=16:max=235:planes=0",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_planes0_yuv420p(),
            "planes=0 yuv420p",
        ),
        (
            "limiter=min=auto:max=235",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_min_auto_yuv420p(),
            "min=auto yuv420p",
        ),
        (
            "limiter=min=16:max=auto",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_max_auto_yuv420p(),
            "max=auto yuv420p",
        ),
        (
            "limiter=min=auto:max=auto",
            AVCOL_RANGE_MPEG,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lim_auto_mpeg_yuv420p(),
            "auto mpeg-tagged yuv420p",
        ),
        (
            "limiter=min=auto:max=auto",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUVJ420P,
            in_yuvj420p(),
            lim_auto_yuvj420p(),
            "auto yuvj420p",
        ),
        (
            "limiter=min=16:max=235",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            lim_gbrp(),
            "gbrp",
        ),
        (
            "limiter=min=10:max=200:planes=8",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            lim_yuva444p(),
            "planes=8 yuva444p",
        ),
        (
            "limiter=min=32:max=200",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_GRAY8,
            in_gray(),
            lim_gray(),
            "gray",
        ),
        (
            "limiter=min=16:max=240",
            AVCOL_RANGE_UNSPECIFIED,
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            lim_yuv410p(),
            "yuv410p",
        ),
    ] {
        assert_bytes_eq(
            &format!("limiter {name}"),
            &run_limiter(spec, cr, fmt, 64, 48, &raw),
            &want,
        );
    }
}

#[test]
fn limiter_invalid_minmax_is_rejected() {
    let mut flt = LimiterFilter::parse("min=200:max=100").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 64, 48);
    flt.configure(&link).unwrap();
    let f = video_frame(AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p());
    assert_eq!(flt.filter_frame(&link, f).unwrap_err(), -22);
    // planes=0 skips every plane, so the same limits are not an error.
    let mut flt = LimiterFilter::parse("min=200:max=100:planes=0").unwrap();
    flt.configure(&link).unwrap();
    let f = video_frame(AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p());
    assert!(flt.filter_frame(&link, f).is_ok());
}

// ----------------------------------------------------------- maskedclamp

#[test]
fn stored_inputs_match_filter_triple() {
    // The single-input `FilterInstance::filter_frame` path uses the frames
    // stored by the setters (maskedmerge-style convenience).
    let fmt = AV_PIX_FMT_YUV420P;
    let link = link_for(fmt, 64, 48);

    let mut flt = MaskedClampFilter::parse("").unwrap();
    flt.configure(&link).unwrap();
    // No stored frames yet -> EINVAL.
    assert_eq!(
        flt.filter_frame(&link, video_frame(fmt, 64, 48, &in_yuv420p()))
            .unwrap_err(),
        -22
    );
    flt.set_dark(video_frame(fmt, 64, 48, &alt_yuv420p()));
    flt.set_bright(video_frame(fmt, 64, 48, &alt2_yuv420p()));
    let out = flt
        .filter_frame(&link, video_frame(fmt, 64, 48, &in_yuv420p()))
        .unwrap();
    assert_bytes_eq(
        "maskedclamp stored",
        &frame_to_raw(&out),
        &mc_default_yuv420p(),
    );

    let mut flt = MaskedMinMaxFilter::parse("", false).unwrap();
    flt.configure(&link).unwrap();
    flt.set_f1(video_frame(fmt, 64, 48, &alt_yuv420p()));
    flt.set_f2(video_frame(fmt, 64, 48, &alt2_yuv420p()));
    let out = flt
        .filter_frame(&link, video_frame(fmt, 64, 48, &in_yuv420p()))
        .unwrap();
    assert_bytes_eq(
        "maskedmax stored",
        &frame_to_raw(&out),
        &mm_max_default_yuv420p(),
    );
}

#[test]
fn oracle_maskedclamp() {
    for (spec, fmt, base, dark, bright, want, name) in [
        (
            "maskedclamp",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mc_default_yuv420p(),
            "default yuv420p",
        ),
        (
            "maskedclamp=undershoot=10:overshoot=20",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mc_under_over_yuv420p(),
            "undershoot/overshoot yuv420p",
        ),
        (
            "maskedclamp=planes=1:undershoot=10",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mc_planes1_yuv420p(),
            "planes=1 yuv420p",
        ),
        (
            "maskedclamp=planes=2:overshoot=10",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mc_planes2_yuv420p(),
            "planes=2 yuv420p",
        ),
        (
            "maskedclamp=planes=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mc_planes0_yuv420p(),
            "planes=0 yuv420p",
        ),
        (
            "maskedclamp=undershoot=300:overshoot=300",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mc_big_yuv420p(),
            "clipped undershoot/overshoot yuv420p",
        ),
        (
            "maskedclamp=undershoot=5:overshoot=10",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            alt_gbrp(),
            alt2_gbrp(),
            mc_gbrp(),
            "gbrp",
        ),
        (
            "maskedclamp",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            alt_gray(),
            alt2_gray(),
            mc_gray(),
            "gray",
        ),
        (
            "maskedclamp=planes=8",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            alt_yuva444p(),
            alt2_yuva444p(),
            mc_yuva444p(),
            "planes=8 yuva444p",
        ),
    ] {
        assert_bytes_eq(
            &format!("maskedclamp {name}"),
            &run_masked_clamp(spec, fmt, 64, 48, &base, &dark, &bright),
            &want,
        );
    }
}

// ------------------------------------------------------- maskedmin/max

#[test]
fn oracle_maskedminmax() {
    for (spec, maskedmin, fmt, src, f1, f2, want, name) in [
        (
            "maskedmin",
            true,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mm_min_default_yuv420p(),
            "maskedmin default yuv420p",
        ),
        (
            "maskedmin=planes=1",
            true,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mm_min_planes1_yuv420p(),
            "maskedmin planes=1 yuv420p",
        ),
        (
            "maskedmin",
            true,
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            alt_gbrp(),
            alt2_gbrp(),
            mm_min_gbrp(),
            "maskedmin gbrp",
        ),
        (
            "maskedmin",
            true,
            AV_PIX_FMT_GRAY8,
            in_gray(),
            alt_gray(),
            alt2_gray(),
            mm_min_gray(),
            "maskedmin gray",
        ),
        (
            "maskedmax",
            false,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mm_max_default_yuv420p(),
            "maskedmax default yuv420p",
        ),
        (
            "maskedmax=planes=2",
            false,
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            alt_yuv420p(),
            alt2_yuv420p(),
            mm_max_planes2_yuv420p(),
            "maskedmax planes=2 yuv420p",
        ),
        (
            "maskedmax",
            false,
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            alt_gbrp(),
            alt2_gbrp(),
            mm_max_gbrp(),
            "maskedmax gbrp",
        ),
    ] {
        assert_bytes_eq(
            &format!("{name}"),
            &run_masked_minmax(spec, maskedmin, fmt, 64, 48, &src, &f1, &f2),
            &want,
        );
    }
}

// ---------------------------------------------------------------- median

#[test]
fn oracle_median() {
    for (spec, fmt, raw, want, name) in [
        (
            "median",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_default_yuv420p(),
            "default yuv420p",
        ),
        (
            "median=radius=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_r2_yuv420p(),
            "radius=2 yuv420p",
        ),
        (
            "median=radius=3:percentile=0.25",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_r3_p25_yuv420p(),
            "radius=3 percentile=0.25 yuv420p",
        ),
        (
            "median=planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_planes1_yuv420p(),
            "planes=1 yuv420p",
        ),
        (
            "median=radiusV=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_rv2_yuv420p(),
            "radiusV=2 yuv420p",
        ),
        (
            "median=radiusV=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_rv0_yuv420p(),
            "radiusV=0 yuv420p",
        ),
        (
            "median=percentile=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_p0_yuv420p(),
            "percentile=0 yuv420p",
        ),
        (
            "median=percentile=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_p1_yuv420p(),
            "percentile=1 yuv420p",
        ),
        (
            "median=radius=2",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            md_gbrp(),
            "radius=2 gbrp",
        ),
        (
            "median=radius=2",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            md_gray(),
            "radius=2 gray",
        ),
        (
            "median=radius=2:percentile=0.75",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            md_yuv444p(),
            "radius=2 percentile=0.75 yuv444p",
        ),
        (
            "median=radius=2:planes=8",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            md_yuva444p(),
            "radius=2 planes=8 yuva444p",
        ),
        (
            "median=radius=2",
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            md_yuv410p(),
            "radius=2 yuv410p",
        ),
        (
            "median=radius=10",
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            md_clip_yuv410p(),
            "radius=10 (clipped) yuv410p",
        ),
        (
            "median=radius=127",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            md_r127_yuv420p(),
            "radius=127 (clipped) yuv420p",
        ),
    ] {
        assert_bytes_eq(
            &format!("median {name}"),
            &run_video(spec, fmt, 64, 48, &raw),
            &want,
        );
    }
}
