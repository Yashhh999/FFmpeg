//! Oracle differential for the filters20 filters (spp, stereo3d, swapuv,
//! telecine, thumbnail).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w72_filters20` from pinned
//! rawvideo inputs at 64x48, rate 1, every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and `-f rawvideo`.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job. `-fps_mode passthrough` is required because `telecine`,
//! `thumbnail` and `stereo3d` output frames out of pts order / with
//! duplicated or changed timestamps, which the CLI's default vsync would
//! drop.
//!
//! Inputs (`ffmpeg -f lavfi -i testsrc2=size=64x48:rate=1 -frames:v N
//! -pix_fmt F -f rawvideo`) use `testsrc2`. Filter runs re-read the raw
//! input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`) and apply the matching
//! `-vf` chain:
//!
//! * `spp=...` with constant qp (quality, mode);
//! * `stereo3d=<in>:<out>` conversions;
//! * `swapuv`;
//! * `telecine=...` patterns;
//! * `thumbnail=n=...` batches.
//!
//! All rawvideo comparisons are byte-exact.

use rustmpeg_filter::filters15::{run_stream, StreamFilter};
use rustmpeg_filter::filters20::{
    SppFilter, Stereo3dFilter, SwapUvFilter, TelecineFilter, ThumbnailFilter,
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

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_yuv420p_6f, "f20_in_yuv420p_6f.hex");
fixture!(in_yuv420p_10f, "f20_in_yuv420p_10f.hex");
fixture!(in_rgb24_6f, "f20_in_rgb24_6f.hex");
fixture!(in_gray_8f, "f20_in_gray_8f.hex");
fixture!(in_yuva420p_6f, "f20_in_yuva420p_6f.hex");
fixture!(in_gbrp_6f, "f20_in_gbrp_6f.hex");
fixture!(in_yuv420p10le_6f, "f20_in_yuv420p10le_6f.hex");
fixture!(in_yuv420p_odd_4f, "f20_in_yuv420p_odd_4f.hex");

// spp
fixture!(spp_qp2_yuv420p, "f20_spp_qp2_yuv420p.hex");
fixture!(spp_qp4_soft_yuv420p, "f20_spp_qp4_soft_yuv420p.hex");
fixture!(spp_q1_yuv420p, "f20_spp_q1_yuv420p.hex");
fixture!(spp_q6_yuv420p, "f20_spp_q6_yuv420p.hex");
fixture!(spp_q0_yuv420p, "f20_spp_q0_yuv420p.hex");
fixture!(spp_qp2_gray, "f20_spp_qp2_gray.hex");
fixture!(spp_qp2_gbrp, "f20_spp_qp2_gbrp.hex");
fixture!(spp_qp2_yuv420p_odd, "f20_spp_qp2_yuv420p_odd.hex");

// swapuv
fixture!(swapuv_yuv420p, "f20_swapuv_yuv420p.hex");
fixture!(swapuv_yuva420p, "f20_swapuv_yuva420p.hex");

// telecine
fixture!(telecine_default_yuv420p, "f20_telecine_default_yuv420p.hex");
fixture!(telecine_p5_yuv420p, "f20_telecine_p5_yuv420p.hex");
fixture!(telecine_p32_rgb24, "f20_telecine_p32_rgb24.hex");
fixture!(telecine_bottom_yuv420p, "f20_telecine_bottom_yuv420p.hex");
fixture!(telecine_p02_yuv420p, "f20_telecine_p02_yuv420p.hex");

// thumbnail
fixture!(thumb_n3_yuv420p, "f20_thumb_n3_yuv420p.hex");
fixture!(thumb_n2_rgb24, "f20_thumb_n2_rgb24.hex");
fixture!(thumb_n4_gray, "f20_thumb_n4_gray.hex");
fixture!(thumb_n3_yuva420p, "f20_thumb_n3_yuva420p.hex");
fixture!(thumb_n2_yuv420p10le, "f20_thumb_n2_yuv420p10le.hex");
fixture!(thumb_default_yuv420p, "f20_thumb_default_yuv420p.hex");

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

/// Run frames through a filter's `filter_frame` entry point.
fn run_frames<F: FilterInstance + ?Sized>(
    flt: &mut F,
    link: &Link,
    frames: Vec<AVFrame>,
) -> Vec<u8> {
    flt.configure(link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames.into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
        let o = flt.filter_frame(link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    run_frames(flt, &link_for(fmt, w, h), frames_from_raw(fmt, w, h, raw))
}

/// Run frames through the exact streaming interface (multi-output filters).
fn run_stream_video<F: StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut frames = frames_from_raw(fmt, w, h, raw);
    for (i, f) in frames.iter_mut().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
    }
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

// -------------------------------------------------------------------- spp

#[test]
fn oracle_spp() {
    for (args, fmt, raw, want, name) in [
        (
            "qp=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            spp_qp2_yuv420p(),
            "spp qp=2 yuv420p",
        ),
        (
            "qp=4:mode=soft",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            spp_qp4_soft_yuv420p(),
            "spp qp=4 soft yuv420p",
        ),
        (
            "quality=1:qp=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            spp_q1_yuv420p(),
            "spp quality=1 qp=2 yuv420p",
        ),
        (
            "quality=6:qp=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            spp_q6_yuv420p(),
            "spp quality=6 qp=2 yuv420p",
        ),
        (
            "quality=0:qp=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            spp_q0_yuv420p(),
            "spp quality=0 (passthrough)",
        ),
        (
            "qp=2",
            AV_PIX_FMT_GRAY8,
            in_gray_8f(),
            spp_qp2_gray(),
            "spp qp=2 gray",
        ),
        (
            "qp=2",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            spp_qp2_gbrp(),
            "spp qp=2 gbrp",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = SppFilter::parse(args).expect("parse spp");
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
    }
}

/// 62x46 input: both dimensions are not multiples of 8, so spp allocates an
/// aligned output frame (FFALIGN(62,8) = 64 linesize) like the C.
#[test]
fn oracle_spp_odd_dimensions() {
    let mut f = SppFilter::parse("qp=2").expect("parse spp");
    assert_bytes_eq(
        "spp qp=2 yuv420p 62x46",
        &run_video(f.as_mut(), AV_PIX_FMT_YUV420P, 62, 46, &in_yuv420p_odd_4f()),
        &spp_qp2_yuv420p_odd(),
    );
}

// ----------------------------------------------------------------- swapuv
#[test]
fn oracle_swapuv() {
    for (fmt, raw, want, name) in [
        (
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            swapuv_yuv420p(),
            "swapuv yuv420p",
        ),
        (
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            swapuv_yuva420p(),
            "swapuv yuva420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = SwapUvFilter::parse("").expect("parse swapuv");
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
    }
}

// ---------------------------------------------------------------- telecine

fn run_telecine(f: &mut TelecineFilter, fmt: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, 64, 48);
    f.configure(&link).expect("configure");
    let mut frames = frames_from_raw(fmt, 64, 48, raw);
    for (i, fr) in frames.iter_mut().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
    }
    let out = run_stream(f, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

#[test]
fn oracle_telecine() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            telecine_default_yuv420p(),
            "telecine default",
        ),
        (
            "pattern=5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            telecine_p5_yuv420p(),
            "telecine pattern=5",
        ),
        (
            "pattern=32",
            AV_PIX_FMT_RGB24,
            in_rgb24_6f(),
            telecine_p32_rgb24(),
            "telecine pattern=32 rgb24",
        ),
        (
            "first_field=bottom",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            telecine_bottom_yuv420p(),
            "telecine first_field=bottom",
        ),
        (
            "pattern=02",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            telecine_p02_yuv420p(),
            "telecine pattern=02",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = TelecineFilter::parse(args).expect("parse telecine");
        f.frame_rate = AVRational::new(1, 1);
        assert_bytes_eq(name, &run_telecine(f.as_mut(), fmt, &raw), &want);
    }
}

// --------------------------------------------------------------- thumbnail

#[test]
fn oracle_thumbnail() {
    for (args, fmt, raw, want, name) in [
        (
            "n=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            thumb_n3_yuv420p(),
            "thumbnail n=3 yuv420p",
        ),
        (
            "n=2",
            AV_PIX_FMT_RGB24,
            in_rgb24_6f(),
            thumb_n2_rgb24(),
            "thumbnail n=2 rgb24",
        ),
        (
            "n=4",
            AV_PIX_FMT_GRAY8,
            in_gray_8f(),
            thumb_n4_gray(),
            "thumbnail n=4 gray",
        ),
        (
            "n=3",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            thumb_n3_yuva420p(),
            "thumbnail n=3 yuva420p",
        ),
        (
            "n=2",
            AV_PIX_FMT_YUV420P10LE,
            in_yuv420p10le_6f(),
            thumb_n2_yuv420p10le(),
            "thumbnail n=2 yuv420p10le",
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            thumb_default_yuv420p(),
            "thumbnail default (n=100, flush)",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ThumbnailFilter::parse(args).expect("parse thumbnail");
        assert_bytes_eq(
            name,
            &run_stream_video(f.as_mut(), fmt, 64, 48, &raw),
            &want,
        );
    }
}

// ---------------------------------------------------------------- stereo3d

fixture!(s3d_sbs2l_abl_yuv420p, "f20_s3d_sbs2l_abl_yuv420p.hex");
fixture!(s3d_sbsl_ml_yuv420p, "f20_s3d_sbsl_ml_yuv420p.hex");
fixture!(s3d_ab2l_sbsl_yuv420p, "f20_s3d_ab2l_sbsl_yuv420p.hex");
fixture!(s3d_icl_icr_yuv420p, "f20_s3d_icl_icr_yuv420p.hex");
fixture!(s3d_irl_irr_yuv420p, "f20_s3d_irl_irr_yuv420p.hex");
fixture!(s3d_sbsl_al_yuv420p, "f20_s3d_sbsl_al_yuv420p.hex");
fixture!(s3d_al_ar_yuv420p, "f20_s3d_al_ar_yuv420p.hex");
fixture!(s3d_sbs2r_abr_yuv420p, "f20_s3d_sbs2r_abr_yuv420p.hex");
fixture!(s3d_sbsl_arcg_rgb24, "f20_s3d_sbsl_arcg_rgb24.hex");
fixture!(s3d_default_rgb24, "f20_s3d_default_rgb24.hex");
fixture!(s3d_sbsl_chl_yuv420p, "f20_s3d_sbsl_chl_yuv420p.hex");
fixture!(s3d_al_ml_yuv420p, "f20_s3d_al_ml_yuv420p.hex");
fixture!(s3d_ab2l_abl_yuv420p, "f20_s3d_ab2l_abl_yuv420p.hex");
fixture!(s3d_sbs2l_sbs2r_yuv420p, "f20_s3d_sbs2l_sbs2r_yuv420p.hex");
fixture!(s3d_al_arcg_rgb24, "f20_s3d_al_arcg_rgb24.hex");
fixture!(s3d_sbsl_chl_rgb24, "f20_s3d_sbsl_chl_rgb24.hex");
fixture!(s3d_ab2l_al_yuv420p, "f20_s3d_ab2l_al_yuv420p.hex");

fn run_stereo3d(f: &mut Stereo3dFilter, fmt: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, 64, 48);
    f.configure(&link).expect("configure");
    let mut frames = frames_from_raw(fmt, 64, 48, raw);
    for (i, fr) in frames.iter_mut().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
    }
    let out = run_stream(f, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

#[test]
fn oracle_stereo3d() {
    for (args, fmt, raw, want, name) in [
        (
            "sbs2l:abl",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_sbs2l_abl_yuv420p(),
            "stereo3d sbs2l:abl yuv420p",
        ),
        (
            "sbsl:ml",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_sbsl_ml_yuv420p(),
            "stereo3d sbsl:ml yuv420p",
        ),
        (
            "ab2l:sbsl",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_ab2l_sbsl_yuv420p(),
            "stereo3d ab2l:sbsl yuv420p",
        ),
        (
            "icl:icr",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_icl_icr_yuv420p(),
            "stereo3d icl:icr yuv420p",
        ),
        (
            "irl:irr",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_irl_irr_yuv420p(),
            "stereo3d irl:irr yuv420p",
        ),
        (
            "sbsl:al",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_sbsl_al_yuv420p(),
            "stereo3d sbsl:al yuv420p",
        ),
        (
            "al:ar",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_al_ar_yuv420p(),
            "stereo3d al:ar yuv420p",
        ),
        (
            "sbs2r:abr",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_sbs2r_abr_yuv420p(),
            "stereo3d sbs2r:abr yuv420p",
        ),
        (
            "sbsl:arcg",
            AV_PIX_FMT_RGB24,
            in_rgb24_6f(),
            s3d_sbsl_arcg_rgb24(),
            "stereo3d sbsl:arcg rgb24",
        ),
        (
            "",
            AV_PIX_FMT_RGB24,
            in_rgb24_6f(),
            s3d_default_rgb24(),
            "stereo3d default rgb24",
        ),
        (
            "sbsl:chl",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_sbsl_chl_yuv420p(),
            "stereo3d sbsl:chl yuv420p",
        ),
        (
            "al:ml",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_al_ml_yuv420p(),
            "stereo3d al:ml yuv420p",
        ),
        (
            "ab2l:abl",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_ab2l_abl_yuv420p(),
            "stereo3d ab2l:abl yuv420p",
        ),
        (
            "sbs2l:sbs2r",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_sbs2l_sbs2r_yuv420p(),
            "stereo3d sbs2l:sbs2r yuv420p",
        ),
        (
            "al:arcg",
            AV_PIX_FMT_RGB24,
            in_rgb24_6f(),
            s3d_al_arcg_rgb24(),
            "stereo3d al:arcg rgb24",
        ),
        (
            "sbsl:chl",
            AV_PIX_FMT_RGB24,
            in_rgb24_6f(),
            s3d_sbsl_chl_rgb24(),
            "stereo3d sbsl:chl rgb24",
        ),
        (
            "ab2l:al",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            s3d_ab2l_al_yuv420p(),
            "stereo3d ab2l:al yuv420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = Stereo3dFilter::parse(args).expect("parse stereo3d");
        f.frame_rate = AVRational::new(1, 1);
        assert_bytes_eq(name, &run_stereo3d(f.as_mut(), fmt, &raw), &want);
    }
}

// -------------------------------------------------------- option handling

#[test]
fn filter_registration_and_rejections() {
    for spec in [
        "spp=qp=2",
        "stereo3d=sbsl:ml",
        "swapuv",
        "telecine=pattern=23",
        "thumbnail=n=2",
    ] {
        assert!(
            rustmpeg_filter::filters20::create_filter(spec).is_ok(),
            "{spec}"
        );
        assert!(
            rustmpeg_filter::filters20::create_stream_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(rustmpeg_filter::filters20::create_filter("nope").is_err());

    // spp rejects packed RGB (not in pix_fmts[]).
    let mut f = SppFilter::parse("qp=2").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    // spp rejects 10-bit (8-bit path only).
    let mut f = SppFilter::parse("qp=2").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48))
            .unwrap_err(),
        -22
    );
    // swapuv rejects packed RGB and gbrp.
    let mut f = SwapUvFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    let mut f = SwapUvFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_GBRP, 64, 48)).unwrap_err(),
        -22
    );
    // telecine needs a constant frame rate.
    let mut f = TelecineFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48))
            .unwrap_err(),
        -22
    );
    // thumbnail rejects palette formats.
    let mut f = ThumbnailFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_PAL8, 64, 48)).unwrap_err(),
        -22
    );
    // ... and semi-planar formats (U/V share plane 1).
    let mut f = ThumbnailFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_NV12, 64, 48)).unwrap_err(),
        -22
    );
    // option ranges
    assert_eq!(SppFilter::parse("quality=7").err(), Some(-22));
    assert_eq!(SppFilter::parse("qp=64").err(), Some(-22));
    assert_eq!(SppFilter::parse("mode=nope").err(), Some(-22));
    assert_eq!(ThumbnailFilter::parse("n=1").err(), Some(-22));
    assert_eq!(
        TelecineFilter::parse("pattern=2a").err(),
        Some(rustmpeg_util::error::AVERROR_INVALIDDATA)
    );
}
