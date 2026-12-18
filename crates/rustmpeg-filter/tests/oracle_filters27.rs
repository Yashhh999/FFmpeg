//! Oracle differential for the filters27 filters (swaprect, pixelize, cas,
//! chromanr, amplify).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w80_filters27` from pinned
//! rawvideo inputs at 32x24, rate 1, every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo`.
//! Every case is a byte-exact comparison of the full rawvideo output stream.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters27::{
    AmplifyFilter, CasFilter, ChromaNRFilter, PixelizeFilter, SwapRectFilter,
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
fixture!(in_yuv420p_4f, "f27_in_yuv420p_4f.hex");
fixture!(in_yuv420p_8f, "f27_in_yuv420p_8f.hex");
fixture!(in_rgb24_4f, "f27_in_rgb24_4f.hex");
fixture!(in_rgba_4f, "f27_in_rgba_4f.hex");
fixture!(in_gray_4f, "f27_in_gray_4f.hex");
fixture!(in_gbrp_4f, "f27_in_gbrp_4f.hex");
fixture!(in_yuva420p_4f, "f27_in_yuva420p_4f.hex");
fixture!(in_yuv444p_4f, "f27_in_yuv444p_4f.hex");
fixture!(in_yuv422p_4f, "f27_in_yuv422p_4f.hex");
fixture!(in_yuv411p_4f, "f27_in_yuv411p_4f.hex");

// swaprect
fixture!(swaprect_default_yuv420p, "f27_swaprect_default_yuv420p.hex");
fixture!(swaprect_rect_yuv420p, "f27_swaprect_rect_yuv420p.hex");
fixture!(swaprect_overlap_yuv420p, "f27_swaprect_overlap_yuv420p.hex");
fixture!(swaprect_expr_yuv420p, "f27_swaprect_expr_yuv420p.hex");
fixture!(swaprect_clip_yuv420p, "f27_swaprect_clip_yuv420p.hex");
fixture!(swaprect_t_expr_yuv420p, "f27_swaprect_t_expr_yuv420p.hex");
fixture!(swaprect_default_rgb24, "f27_swaprect_default_rgb24.hex");
fixture!(swaprect_rect_rgb24, "f27_swaprect_rect_rgb24.hex");
fixture!(swaprect_default_rgba, "f27_swaprect_default_rgba.hex");
fixture!(swaprect_rect_yuv444p, "f27_swaprect_rect_yuv444p.hex");

// pixelize
fixture!(pixelize_default_yuv420p, "f27_pixelize_default_yuv420p.hex");
fixture!(pixelize_min_yuv420p, "f27_pixelize_min_yuv420p.hex");
fixture!(pixelize_max_odd_yuv420p, "f27_pixelize_max_odd_yuv420p.hex");
fixture!(pixelize_planes1_yuv420p, "f27_pixelize_planes1_yuv420p.hex");
fixture!(pixelize_planes0_yuv420p, "f27_pixelize_planes0_yuv420p.hex");
fixture!(
    pixelize_positional_yuv420p,
    "f27_pixelize_positional_yuv420p.hex"
);
fixture!(pixelize_default_gray, "f27_pixelize_default_gray.hex");
fixture!(pixelize_default_gbrp, "f27_pixelize_default_gbrp.hex");
fixture!(pixelize_default_yuv422p, "f27_pixelize_default_yuv422p.hex");
fixture!(pixelize_odd_yuv411p, "f27_pixelize_odd_yuv411p.hex");
fixture!(pixelize_big_yuv420p, "f27_pixelize_big_yuv420p.hex");
fixture!(
    pixelize_planes6_yuva420p,
    "f27_pixelize_planes6_yuva420p.hex"
);

// cas
fixture!(cas_default_yuv420p, "f27_cas_default_yuv420p.hex");
fixture!(cas_s05_yuv420p, "f27_cas_s05_yuv420p.hex");
fixture!(cas_s1_yuv420p, "f27_cas_s1_yuv420p.hex");
fixture!(cas_planes1_yuv420p, "f27_cas_planes1_yuv420p.hex");
fixture!(cas_planes5_yuv420p, "f27_cas_planes5_yuv420p.hex");
fixture!(cas_gray, "f27_cas_gray.hex");
fixture!(cas_gbrp, "f27_cas_gbrp.hex");
fixture!(cas_default_yuv444p, "f27_cas_default_yuv444p.hex");
fixture!(cas_planes2_yuva420p, "f27_cas_planes2_yuva420p.hex");

// chromanr
fixture!(chromanr_default_yuv420p, "f27_chromanr_default_yuv420p.hex");
fixture!(chromanr_sizes_yuv420p, "f27_chromanr_sizes_yuv420p.hex");
fixture!(chromanr_thres10_yuv420p, "f27_chromanr_thres10_yuv420p.hex");
fixture!(chromanr_the_yuv420p, "f27_chromanr_the_yuv420p.hex");
fixture!(
    chromanr_euclidean_yuv420p,
    "f27_chromanr_euclidean_yuv420p.hex"
);
fixture!(
    chromanr_euclidean_e_yuv420p,
    "f27_chromanr_euclidean_e_yuv420p.hex"
);
fixture!(
    chromanr_default_yuva420p,
    "f27_chromanr_default_yuva420p.hex"
);
fixture!(chromanr_default_yuv444p, "f27_chromanr_default_yuv444p.hex");
fixture!(chromanr_step3_yuv422p, "f27_chromanr_step3_yuv422p.hex");
fixture!(
    chromanr_thres200_yuv420p,
    "f27_chromanr_thres200_yuv420p.hex"
);

// amplify
fixture!(amplify_default_yuv420p, "f27_amplify_default_yuv420p.hex");
fixture!(amplify_r1_yuv420p, "f27_amplify_r1_yuv420p.hex");
fixture!(amplify_r3_yuv420p, "f27_amplify_r3_yuv420p.hex");
fixture!(amplify_planes1_yuv420p, "f27_amplify_planes1_yuv420p.hex");
fixture!(amplify_tol_yuv420p, "f27_amplify_tol_yuv420p.hex");
fixture!(amplify_gray, "f27_amplify_gray.hex");
fixture!(amplify_default_gbrp, "f27_amplify_default_gbrp.hex");
fixture!(amplify_yuva420p, "f27_amplify_yuva420p.hex");
fixture!(amplify_empty_yuv420p, "f27_amplify_empty_yuv420p.hex");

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
    for fr in tagged_frames(fmt, w, h, raw, &link) {
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run a stream filter (possibly many outputs per input) and flush at EOF.
fn run_stream_video<F: rustmpeg_filter::filters15::StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames = tagged_frames(fmt, w, h, raw, &link);
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for fr in &out {
        bytes.extend_from_slice(&frame_to_raw(fr));
    }
    bytes
}

// ------------------------------------------------------------------ tests

#[test]
fn option_ranges_and_defaults() {
    // defaults
    let p = PixelizeFilter::parse("").expect("pixelize");
    assert_eq!((p.block_w, p.block_h, p.mode, p.planes), (16, 16, 0, 15));
    assert_eq!(PixelizeFilter::parse("mode=max").unwrap().mode, 2);
    assert_eq!(PixelizeFilter::parse("w=7:h=5").unwrap().block_w, 7);
    let c = CasFilter::parse("").expect("cas");
    assert_eq!((c.strength, c.planes), (0.0, 7));
    let n = ChromaNRFilter::parse("").expect("chromanr");
    assert_eq!(
        (n.threshold, n.sizew, n.sizeh, n.stepw, n.steph, n.distance),
        (30.0, 5, 5, 1, 1, 0)
    );
    assert_eq!(
        ChromaNRFilter::parse("distance=euclidean")
            .unwrap()
            .distance,
        1
    );
    let a = AmplifyFilter::parse("").expect("amplify");
    assert_eq!(
        (a.radius, a.factor, a.threshold, a.planes),
        (2, 2.0, 10.0, 7)
    );
    let s = SwapRectFilter::parse("").expect("swaprect");
    assert_eq!((s.w_expr.as_str(), s.x2_expr.as_str()), ("w/2", "0"));

    // out-of-range / unknown options are rejected like av_opt_set
    assert!(PixelizeFilter::parse("w=0").is_err());
    assert!(PixelizeFilter::parse("w=1025").is_err());
    assert!(PixelizeFilter::parse("mode=3").is_err());
    assert!(PixelizeFilter::parse("planes=16").is_err());
    assert!(CasFilter::parse("strength=1.5").is_err());
    assert!(CasFilter::parse("strength=-0.1").is_err());
    assert!(CasFilter::parse("planes=16").is_err());
    assert!(ChromaNRFilter::parse("thres=0").is_err());
    assert!(ChromaNRFilter::parse("thres=201").is_err());
    assert!(ChromaNRFilter::parse("sizew=101").is_err());
    assert!(ChromaNRFilter::parse("stepw=0").is_err());
    assert!(ChromaNRFilter::parse("distance=2").is_err());
    assert!(AmplifyFilter::parse("radius=0").is_err());
    assert!(AmplifyFilter::parse("radius=64").is_err());
    assert!(AmplifyFilter::parse("factor=65536").is_err());
    assert!(AmplifyFilter::parse("planes=16").is_err());
    assert!(SwapRectFilter::parse("x1=1:bogus=2").is_err());
}

#[test]
fn oracle_swaprect() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            swaprect_default_yuv420p(),
            "swaprect default",
        ),
        (
            "w=8:h=6:x1=2:y1=3:x2=20:y2=10",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            swaprect_rect_yuv420p(),
            "swaprect rect",
        ),
        (
            "w=16:h=10:x1=4:y1=2:x2=8:y2=6",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            swaprect_overlap_yuv420p(),
            "swaprect overlap",
        ),
        (
            "w=w/4:h=h/3:x1=n*2:y1=n:x2=w/2:y2=h/2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            swaprect_expr_yuv420p(),
            "swaprect expr",
        ),
        (
            "",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            swaprect_default_rgb24(),
            "swaprect rgb24 default",
        ),
        (
            "w=6:h=4:x1=1:y1=1:x2=17:y2=9",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            swaprect_rect_rgb24(),
            "swaprect rgb24 rect",
        ),
        (
            "w=100:h=100:x1=5:y1=5:x2=0:y2=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            swaprect_clip_yuv420p(),
            "swaprect clipped",
        ),
        (
            "x1=t:x2=3:w=4:h=4:y1=1:y2=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            swaprect_t_expr_yuv420p(),
            "swaprect t expr",
        ),
        (
            "",
            AV_PIX_FMT_RGBA,
            in_rgba_4f(),
            swaprect_default_rgba(),
            "swaprect rgba default",
        ),
        (
            "w=w/2:h=h/2:x1=0:y1=0:x2=w/2:y2=h/2",
            AV_PIX_FMT_YUV444P,
            in_yuv444p_4f(),
            swaprect_rect_yuv444p(),
            "swaprect yuv444p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = SwapRectFilter::parse(args).expect("parse swaprect");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_pixelize() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_default_yuv420p(),
            "pixelize default",
        ),
        (
            "w=8:h=6:mode=min",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_min_yuv420p(),
            "pixelize min",
        ),
        (
            "w=5:h=5:mode=max",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_max_odd_yuv420p(),
            "pixelize max odd",
        ),
        (
            "w=7:h=9:mode=avg:planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_planes1_yuv420p(),
            "pixelize planes=1",
        ),
        (
            "planes=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_planes0_yuv420p(),
            "pixelize planes=0",
        ),
        (
            "8:6:max:7",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_positional_yuv420p(),
            "pixelize positional",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            pixelize_default_gray(),
            "pixelize gray",
        ),
        (
            "w=10:h=8:mode=min",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            pixelize_default_gbrp(),
            "pixelize gbrp",
        ),
        (
            "",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_4f(),
            pixelize_default_yuv422p(),
            "pixelize yuv422p",
        ),
        (
            "w=3:h=3:mode=max",
            AV_PIX_FMT_YUV411P,
            in_yuv411p_4f(),
            pixelize_odd_yuv411p(),
            "pixelize odd yuv411p",
        ),
        (
            "w=64:h=64",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pixelize_big_yuv420p(),
            "pixelize big blocks",
        ),
        (
            "mode=min:planes=6",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            pixelize_planes6_yuva420p(),
            "pixelize planes=6 yuva420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = PixelizeFilter::parse(args).expect("parse pixelize");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_cas() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            cas_default_yuv420p(),
            "cas default",
        ),
        (
            "strength=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            cas_s05_yuv420p(),
            "cas strength=0.5",
        ),
        (
            "strength=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            cas_s1_yuv420p(),
            "cas strength=1",
        ),
        (
            "planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            cas_planes1_yuv420p(),
            "cas planes=1",
        ),
        (
            "planes=5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            cas_planes5_yuv420p(),
            "cas planes=5",
        ),
        (
            "strength=0.7",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            cas_gray(),
            "cas gray",
        ),
        (
            "strength=0.35",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            cas_gbrp(),
            "cas gbrp",
        ),
        (
            "",
            AV_PIX_FMT_YUV444P,
            in_yuv444p_4f(),
            cas_default_yuv444p(),
            "cas yuv444p",
        ),
        (
            "strength=0.8:planes=2",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            cas_planes2_yuva420p(),
            "cas planes=2 yuva420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = CasFilter::parse(args).expect("parse cas");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_chromanr() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_default_yuv420p(),
            "chromanr default",
        ),
        (
            "sizew=2:sizeh=2:stepw=2:steph=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_sizes_yuv420p(),
            "chromanr sizes",
        ),
        (
            "thres=10",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_thres10_yuv420p(),
            "chromanr thres=10",
        ),
        (
            "threy=5:threu=5:threv=5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_the_yuv420p(),
            "chromanr threy/theu/threv",
        ),
        (
            "distance=euclidean",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_euclidean_yuv420p(),
            "chromanr euclidean",
        ),
        (
            "distance=euclidean:threy=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_euclidean_e_yuv420p(),
            "chromanr euclidean _e",
        ),
        (
            "",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            chromanr_default_yuva420p(),
            "chromanr yuva420p",
        ),
        (
            "",
            AV_PIX_FMT_YUV444P,
            in_yuv444p_4f(),
            chromanr_default_yuv444p(),
            "chromanr yuv444p",
        ),
        (
            "sizew=1:sizeh=1:stepw=3:steph=3",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_4f(),
            chromanr_step3_yuv422p(),
            "chromanr step3 yuv422p",
        ),
        (
            "thres=200",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            chromanr_thres200_yuv420p(),
            "chromanr thres=200",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ChromaNRFilter::parse(args).expect("parse chromanr");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_amplify() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            amplify_default_yuv420p(),
            "amplify default",
        ),
        (
            "radius=1:factor=4:threshold=20",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            amplify_r1_yuv420p(),
            "amplify r=1",
        ),
        (
            "radius=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            amplify_r3_yuv420p(),
            "amplify r=3",
        ),
        (
            "planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            amplify_planes1_yuv420p(),
            "amplify planes=1",
        ),
        (
            "tolerance=2:low=40:high=100",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            amplify_tol_yuv420p(),
            "amplify tolerance/limits",
        ),
        (
            "radius=1",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            amplify_gray(),
            "amplify gray",
        ),
        (
            "radius=1",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            amplify_default_gbrp(),
            "amplify gbrp",
        ),
        (
            "radius=1",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            amplify_yuva420p(),
            "amplify yuva420p",
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            amplify_empty_yuv420p(),
            "amplify window not filled",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = AmplifyFilter::parse(args).expect("parse amplify");
        let got = run_stream_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}
