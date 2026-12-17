//! Oracle differential for the filters18 filters (normalize, ocr, pad,
//! overlay, premultiply/unpremultiply).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w69_filters18` from pinned
//! rawvideo inputs at 64x48 (32x24 overlay inputs), rate 1, every run with
//! `-cpuflags 0 -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables
//! the x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`ffmpeg -f lavfi -i SRC=size=64x48:rate=1 -frames:v N -pix_fmt F
//! -f rawvideo`) use `testsrc2` (`in_t2_*`) and `rgbtestsrc` (`in_rg_*`);
//! the overlay inputs `in_ov_*` are hand-patterned 32x24 frames with a
//! varying alpha plane. Filter runs re-read the raw input (`-f rawvideo
//! -pix_fmt F -s WxH -r 1`) and apply the matching `-vf` chain; two-input
//! filters use `-filter_complex "[0:v][1:v]..."`.
//!
//! All rawvideo comparisons are byte-exact.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters18::{NormalizeFilter, OcrFilter, OverlayFilter, PadFilter, PreMultiplyFilter, PreMultiplyKind};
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
fixture!(in_t2_yuv420p, "f18_in_t2_yuv420p.hex");
fixture!(in_t2_rgb24, "f18_in_t2_rgb24.hex");
fixture!(in_t2_rgb24_4f, "f18_in_t2_rgb24_4f.hex");
fixture!(in_t2_gbrp, "f18_in_t2_gbrp.hex");
fixture!(in_t2_yuva420p, "f18_in_t2_yuva420p.hex");
fixture!(in_t2_yuv422p, "f18_in_t2_yuv422p.hex");
fixture!(in_t2_yuv444p, "f18_in_t2_yuv444p.hex");
fixture!(in_t2_yuva444p, "f18_in_t2_yuva444p.hex");
fixture!(in_t2_gray, "f18_in_t2_gray.hex");
fixture!(in_t2_gbrap, "f18_in_t2_gbrap.hex");
fixture!(in_t2_bgra, "f18_in_t2_bgra.hex");
fixture!(in_t2_rgba, "f18_in_t2_rgba.hex");
fixture!(in_t2_nv12, "f18_in_t2_nv12.hex");
fixture!(in_rg_yuv444p, "f18_in_rg_yuv444p.hex");
fixture!(in_rg_gray, "f18_in_rg_gray.hex");
fixture!(in_rg_gbrp, "f18_in_rg_gbrp.hex");
fixture!(in_ov_yuva420p, "f18_in_ov_yuva420p.hex");
fixture!(in_ov_yuva422p, "f18_in_ov_yuva422p.hex");
fixture!(in_ov_yuva444p, "f18_in_ov_yuva444p.hex");
fixture!(in_ov_gbrap, "f18_in_ov_gbrap.hex");
fixture!(in_ov_rgba, "f18_in_ov_rgba.hex");

// normalize
fixture!(norm_default_rgb24, "f18_norm_default_rgb24.hex");
fixture!(norm_bw_rgb24, "f18_norm_bw_rgb24.hex");
fixture!(norm_indep05_rgb24, "f18_norm_indep05_rgb24.hex");
fixture!(norm_strength05_rgb24, "f18_norm_strength05_rgb24.hex");
fixture!(norm_smooth2_rgb24, "f18_norm_smooth2_rgb24.hex");
fixture!(norm_default_gbrp, "f18_norm_default_gbrp.hex");
fixture!(norm_bgra, "f18_norm_bgra.hex");
fixture!(norm_gbrap, "f18_norm_gbrap.hex");

// pad
fixture!(pad_80x60_8_6_red_yuv420p, "f18_pad_80x60_8_6_red_yuv420p.hex");
fixture!(pad_default_yuv420p, "f18_pad_default_yuv420p.hex");
fixture!(pad_center_yuv420p, "f18_pad_center_yuv420p.hex");
fixture!(pad_odd_xy_yuv420p, "f18_pad_odd_xy_yuv420p.hex");
fixture!(pad_rgb24_color, "f18_pad_rgb24_color.hex");
fixture!(pad_rgba_alpha_color, "f18_pad_rgba_alpha_color.hex");
fixture!(pad_gbrp, "f18_pad_gbrp.hex");
fixture!(pad_aspect, "f18_pad_aspect.hex");
fixture!(pad_gray, "f18_pad_gray.hex");
fixture!(pad_nv12, "f18_pad_nv12.hex");

// overlay
fixture!(ov_xy_yuv420, "f18_ov_xy_yuv420.hex");
fixture!(ov_center_yuv420, "f18_ov_center_yuv420.hex");
fixture!(ov_neg_yuv420, "f18_ov_neg_yuv420.hex");
fixture!(ov_partial_yuv420, "f18_ov_partial_yuv420.hex");
fixture!(ov_evalinit_yuv420, "f18_ov_evalinit_yuv420.hex");
fixture!(ov_rgb, "f18_ov_rgb.hex");
fixture!(ov_rgba_main, "f18_ov_rgba_main.hex");
fixture!(ov_pm_overlay_rgba, "f18_ov_pm_overlay_rgba.hex");
fixture!(ov_pm_main_rgba, "f18_ov_pm_main_rgba.hex");
fixture!(ov_gbrp, "f18_ov_gbrp.hex");
fixture!(ov_gbrap_main, "f18_ov_gbrap_main.hex");
fixture!(ov_auto_yuva420p, "f18_ov_auto_yuva420p.hex");
fixture!(ov_yuv422, "f18_ov_yuv422.hex");
fixture!(ov_yuv444, "f18_ov_yuv444.hex");
fixture!(in_t2_yuv420p_2f, "f18_in_t2_yuv420p_2f.hex");
fixture!(in_ov_yuva420p_2f, "f18_in_ov_yuva420p_2f.hex");
fixture!(ov_multi_yuv420, "f18_ov_multi_yuv420.hex");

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

// -------------------------------------------------------------- normalize

#[test]
fn oracle_normalize() {
    for (args, fmt, raw, want, name) in [
        ("", AV_PIX_FMT_RGB24, in_t2_rgb24(), norm_default_rgb24(), "normalize default rgb24"),
        ("blackpt=red:whitept=blue", AV_PIX_FMT_RGB24, in_t2_rgb24(), norm_bw_rgb24(), "normalize blackpt/whitept"),
        ("independence=0.5", AV_PIX_FMT_RGB24, in_t2_rgb24(), norm_indep05_rgb24(), "normalize independence=0.5"),
        ("strength=0.5", AV_PIX_FMT_RGB24, in_t2_rgb24(), norm_strength05_rgb24(), "normalize strength=0.5"),
        ("smoothing=2", AV_PIX_FMT_RGB24, in_t2_rgb24_4f(), norm_smooth2_rgb24(), "normalize smoothing=2"),
        ("", AV_PIX_FMT_GBRP, in_t2_gbrp(), norm_default_gbrp(), "normalize gbrp"),
        ("", AV_PIX_FMT_BGRA, in_t2_bgra(), norm_bgra(), "normalize bgra"),
        ("", AV_PIX_FMT_GBRAP, in_t2_gbrap(), norm_gbrap(), "normalize gbrap"),
    ] {
        eprintln!("case: {name}");
        let mut f = NormalizeFilter::parse(args).expect("parse normalize");
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
    }
}

// -------------------------------------------------------------------- pad

#[test]
fn oracle_pad() {
    for (args, fmt, raw, sar, want, name) in [
        ("w=80:h=60:x=8:y=6:color=red", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), (0, 1), pad_80x60_8_6_red_yuv420p(), "pad 80x60+8+6 red yuv420p"),
        ("w=80:h=60", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), (0, 1), pad_default_yuv420p(), "pad default yuv420p"),
        ("w=80:h=60:x=(ow-iw)/2:y=(oh-ih)/2", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), (0, 1), pad_center_yuv420p(), "pad center yuv420p"),
        ("w=81:h=61:x=5:y=3:color=blue", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), (0, 1), pad_odd_xy_yuv420p(), "pad odd x/y yuv420p"),
        ("w=80:h=60:x=8:y=6:color=0x336699", AV_PIX_FMT_RGB24, in_t2_rgb24(), (0, 1), pad_rgb24_color(), "pad rgb24 color"),
        ("w=80:h=60:x=8:y=6:color=red@0.5", AV_PIX_FMT_RGBA, in_t2_rgba(), (0, 1), pad_rgba_alpha_color(), "pad rgba color alpha"),
        ("w=80:h=60:x=8:y=6:color=green", AV_PIX_FMT_GBRP, in_t2_gbrp(), (0, 1), pad_gbrp(), "pad gbrp"),
        ("w=100:h=60:aspect=4/3:color=red", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), (1, 1), pad_aspect(), "pad aspect"),
        ("w=80:h=60:x=8:y=6:color=yellow", AV_PIX_FMT_NV12, in_t2_nv12(), (0, 1), pad_nv12(), "pad nv12"),
    ] {
        eprintln!("case: {name}");
        let mut f = PadFilter::parse(args).expect("parse pad");
        f.sar = AVRational::new(sar.0, sar.1);
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
        let (ow, oh) = f.dims();
        assert_eq!((ow, oh), (want_want_dims(name)), "{name}: output dims");
    }
}

/// Expected output dimensions for the pad oracle cases.
fn want_want_dims(name: &str) -> (i32, i32) {
    match name {
        "pad aspect" => (100, 74),
        "pad odd x/y yuv420p" => (80, 60),
        _ => (80, 60),
    }
}

// -------------------------------------------------------------------- ocr

#[test]
fn ocr_passthrough_and_options() {
    let mut f = OcrFilter::parse("").unwrap();
    assert_eq!(f.language, "eng");
    assert_eq!(f.whitelist, rustmpeg_filter::filters18::OCR_WHITELIST_DEFAULT);
    assert_eq!(f.blacklist, "");
    assert!(f.datapath.is_none());
    let f2 = OcrFilter::parse("datapath=/tmp/lang:language=deu:whitelist=abc:blacklist=xyz").unwrap();
    assert_eq!(f2.datapath.as_deref(), Some("/tmp/lang"));
    assert_eq!(f2.language, "deu");
    assert_eq!(f2.whitelist, "abc");
    assert_eq!(f2.blacklist, "xyz");
    assert!(OcrFilter::parse("bogus=1").is_err());

    // The frame passes through unchanged (tesseract is not embedded).
    let raw = in_t2_yuv420p();
    let got = run_video(f.as_mut(), AV_PIX_FMT_YUV420P, 64, 48, &raw);
    assert_bytes_eq("ocr passthrough yuv420p", &got, &raw);
    // Only the listed formats are accepted.
    let mut f = OcrFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
        -22
    );
    let mut f = OcrFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUVA444P, 64, 48)).is_ok());
}

/// The rawvideo demuxer tags `gray` frames as full range (`pc`), so pad's
/// colour for gray is computed with `AVCOL_RANGE_JPEG`; every other input is
/// untagged.
#[test]
fn oracle_pad_gray_pc_range() {
    let mut f = PadFilter::parse("w=80:h=60:x=8:y=6:color=white").expect("parse pad");
    f.color_range = rustmpeg_filter::filters18::AVCOL_RANGE_JPEG;
    assert_bytes_eq(
        "pad gray white (pc range)",
        &run_video(f.as_mut(), AV_PIX_FMT_GRAY8, 64, 48, &in_t2_gray()),
        &pad_gray(),
    );
}

// ---------------------------------------------------------------- overlay

/// One overlay run: main 64x48, overlay 32x24, one frame each.
fn run_overlay(
    args: &str,
    main_fmt: i32,
    main_raw: &[u8],
    ov_fmt: i32,
    ov_raw: &[u8],
    main_alpha_mode: i32,
    overlay_alpha_mode: i32,
) -> Vec<u8> {
    let mut f = OverlayFilter::parse(args).expect("parse overlay");
    f.main_alpha_mode = main_alpha_mode;
    f.overlay_alpha_mode = overlay_alpha_mode;
    let main = video_frame(main_fmt, 64, 48, main_raw);
    let ov = video_frame(ov_fmt, 32, 24, ov_raw);
    let link = link_for(main_fmt, 64, 48);
    let o = f.filter_pair(&main, &ov).expect("overlay pair");
    let _ = link;
    frame_to_raw(&o)
}

#[test]
fn oracle_overlay() {
    use rustmpeg_filter::filters18::{AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_UNSPECIFIED};
    for (args, main_fmt, main_raw, ov_fmt, ov_raw, mam, oam, want, name) in [
        ("x=8:y=6", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), AV_PIX_FMT_YUVA420P, in_ov_yuva420p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_xy_yuv420(), "overlay x=8 y=6 yuv420"),
        ("x=(W-w)/2:y=(H-h)/2", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), AV_PIX_FMT_YUVA420P, in_ov_yuva420p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_center_yuv420(), "overlay center yuv420"),
        ("x=-4:y=-3", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), AV_PIX_FMT_YUVA420P, in_ov_yuva420p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_neg_yuv420(), "overlay negative x/y yuv420"),
        ("x=56:y=44", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), AV_PIX_FMT_YUVA420P, in_ov_yuva420p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_partial_yuv420(), "overlay partially outside yuv420"),
        ("x=8:y=6:eval=init", AV_PIX_FMT_YUV420P, in_t2_yuv420p(), AV_PIX_FMT_YUVA420P, in_ov_yuva420p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_evalinit_yuv420(), "overlay eval=init yuv420"),
        ("format=rgb:x=5:y=4", AV_PIX_FMT_RGB24, in_t2_rgb24(), AV_PIX_FMT_RGBA, in_ov_rgba(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_rgb(), "overlay rgb24 main rgba overlay"),
        ("format=rgb:x=5:y=4", AV_PIX_FMT_RGBA, in_t2_rgba(), AV_PIX_FMT_RGBA, in_ov_rgba(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_rgba_main(), "overlay rgba main"),
        ("format=rgb:alpha=premultiplied:x=5:y=4", AV_PIX_FMT_RGBA, in_t2_rgba(), AV_PIX_FMT_RGBA, in_ov_rgba(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_PREMULTIPLIED, ov_pm_overlay_rgba(), "overlay premultiplied overlay"),
        ("format=rgb:alpha=premultiplied:x=5:y=4", AV_PIX_FMT_RGBA, in_t2_rgba(), AV_PIX_FMT_RGBA, in_ov_rgba(), AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_PREMULTIPLIED, ov_pm_main_rgba(), "overlay premultiplied main+overlay"),
        ("format=gbrp:x=5:y=4", AV_PIX_FMT_GBRP, in_t2_gbrp(), AV_PIX_FMT_GBRAP, in_ov_gbrap(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_gbrp(), "overlay gbrp"),
        ("format=gbrp:x=5:y=4", AV_PIX_FMT_GBRAP, in_t2_gbrap(), AV_PIX_FMT_GBRAP, in_ov_gbrap(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_gbrap_main(), "overlay gbrap main"),
        ("format=auto:x=8:y=6", AV_PIX_FMT_YUVA420P, in_t2_yuva420p(), AV_PIX_FMT_YUVA420P, in_ov_yuva420p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_auto_yuva420p(), "overlay auto yuva420p"),
        ("format=yuv422:x=5:y=4", AV_PIX_FMT_YUV422P, in_t2_yuv422p(), AV_PIX_FMT_YUVA422P, in_ov_yuva422p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_yuv422(), "overlay yuv422"),
        ("format=yuv444:x=5:y=4", AV_PIX_FMT_YUV444P, in_t2_yuv444p(), AV_PIX_FMT_YUVA444P, in_ov_yuva444p(), AVALPHA_MODE_UNSPECIFIED, AVALPHA_MODE_UNSPECIFIED, ov_yuv444(), "overlay yuv444"),
    ] {
        eprintln!("case: {name}");
        let got = run_overlay(args, main_fmt, &main_raw, ov_fmt, &ov_raw, mam, oam);
        assert_bytes_eq(name, &got, &want);
    }
}

// ----------------------------------------------------------- premultiply
fixture!(pm_yuv444p, "f18_pm_yuv444p.hex");
fixture!(pm_yuva444p_full, "f18_pm_yuva444p_full.hex");
fixture!(pm_yuv444p_planes1, "f18_pm_yuv444p_planes1.hex");
fixture!(pm_gbrp, "f18_pm_gbrp.hex");
fixture!(pm_gbrap_limited, "f18_pm_gbrap_limited.hex");
fixture!(pm_gray, "f18_pm_gray.hex");
fixture!(pm_inplace_yuva444p, "f18_pm_inplace_yuva444p.hex");
fixture!(pm_inplace_gbrap, "f18_pm_inplace_gbrap.hex");
fixture!(upm_yuv444p, "f18_upm_yuv444p.hex");
fixture!(upm_yuva444p_full, "f18_upm_yuva444p_full.hex");
fixture!(upm_gbrp, "f18_upm_gbrp.hex");
fixture!(upm_inplace_yuva444p, "f18_upm_inplace_yuva444p.hex");

/// One premultiply run on a single frame (inplace) or a base/alpha pair.
fn run_premultiply(
    kind: PreMultiplyKind,
    args: &str,
    base_fmt: i32,
    base_raw: &[u8],
    alpha_fmt: i32,
    alpha_raw: &[u8],
    color_range: i32,
    alpha_mode: i32,
) -> Vec<u8> {
    let mut f = PreMultiplyFilter::parse(kind, args).expect("parse premultiply");
    f.color_range = color_range;
    f.alpha_mode = alpha_mode;
    let base = video_frame(base_fmt, 64, 48, base_raw);
    let o = if f.inplace {
        f.filter_one(&base).expect("inplace")
    } else {
        let alpha = video_frame(alpha_fmt, 64, 48, alpha_raw);
        f.filter_pair(&base, &alpha).expect("pair")
    };
    frame_to_raw(&o)
}

#[test]
fn oracle_premultiply() {
    use rustmpeg_filter::filters18::AVCOL_RANGE_JPEG;
    use rustmpeg_filter::filters18::AVCOL_RANGE_MPEG;
    use rustmpeg_filter::filters18::AVCOL_RANGE_UNSPECIFIED;
    use rustmpeg_filter::filters18::AVALPHA_MODE_PREMULTIPLIED;
    use rustmpeg_filter::filters18::AVALPHA_MODE_STRAIGHT;
    use rustmpeg_filter::filters18::AVALPHA_MODE_UNSPECIFIED;
    for (kind, args, bfmt, braw, afmt, araw, cr, want, name) in [
        (PreMultiplyKind::Premultiply, "", AV_PIX_FMT_YUV444P, in_t2_yuv444p(), AV_PIX_FMT_YUV444P, in_rg_yuv444p(), AVCOL_RANGE_UNSPECIFIED, pm_yuv444p(), "premultiply yuv444p"),
        (PreMultiplyKind::Premultiply, "inplace=1", AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AVCOL_RANGE_JPEG, pm_yuva444p_full(), "premultiply inplace yuva444p full range"),
        (PreMultiplyKind::Premultiply, "planes=1", AV_PIX_FMT_YUV444P, in_t2_yuv444p(), AV_PIX_FMT_YUV444P, in_rg_yuv444p(), AVCOL_RANGE_UNSPECIFIED, pm_yuv444p_planes1(), "premultiply planes=1"),
        (PreMultiplyKind::Premultiply, "", AV_PIX_FMT_GBRP, in_t2_gbrp(), AV_PIX_FMT_GBRP, in_rg_gbrp(), AVCOL_RANGE_UNSPECIFIED, pm_gbrp(), "premultiply gbrp"),
        (PreMultiplyKind::Premultiply, "inplace=1", AV_PIX_FMT_GBRAP, in_t2_gbrap(), AV_PIX_FMT_GBRAP, in_t2_gbrap(), AVCOL_RANGE_MPEG, pm_gbrap_limited(), "premultiply inplace gbrap limited range"),
        (PreMultiplyKind::Premultiply, "", AV_PIX_FMT_GRAY8, in_t2_gray(), AV_PIX_FMT_GRAY8, in_rg_gray(), AVCOL_RANGE_UNSPECIFIED, pm_gray(), "premultiply gray"),
        (PreMultiplyKind::Premultiply, "inplace=1", AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AVCOL_RANGE_UNSPECIFIED, pm_inplace_yuva444p(), "premultiply inplace yuva444p"),
        (PreMultiplyKind::Premultiply, "inplace=1", AV_PIX_FMT_GBRAP, in_t2_gbrap(), AV_PIX_FMT_GBRAP, in_t2_gbrap(), AVCOL_RANGE_UNSPECIFIED, pm_inplace_gbrap(), "premultiply inplace gbrap"),
        (PreMultiplyKind::Unpremultiply, "", AV_PIX_FMT_YUV444P, in_t2_yuv444p(), AV_PIX_FMT_YUV444P, in_rg_yuv444p(), AVCOL_RANGE_UNSPECIFIED, upm_yuv444p(), "unpremultiply yuv444p"),
        (PreMultiplyKind::Unpremultiply, "inplace=1", AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AVCOL_RANGE_JPEG, upm_yuva444p_full(), "unpremultiply inplace yuva444p full range"),
        (PreMultiplyKind::Unpremultiply, "", AV_PIX_FMT_GBRP, in_t2_gbrp(), AV_PIX_FMT_GBRP, in_rg_gbrp(), AVCOL_RANGE_UNSPECIFIED, upm_gbrp(), "unpremultiply gbrp"),
        (PreMultiplyKind::Unpremultiply, "inplace=1", AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AV_PIX_FMT_YUVA444P, in_t2_yuva444p(), AVCOL_RANGE_UNSPECIFIED, upm_inplace_yuva444p(), "unpremultiply inplace yuva444p"),
    ] {
        eprintln!("case: {name}");
        let am = match kind {
            PreMultiplyKind::Premultiply => {
                if args.contains("inplace") { AVALPHA_MODE_UNSPECIFIED } else { AVALPHA_MODE_STRAIGHT }
            }
            PreMultiplyKind::Unpremultiply => {
                if args.contains("inplace") { AVALPHA_MODE_UNSPECIFIED } else { AVALPHA_MODE_PREMULTIPLIED }
            }
            PreMultiplyKind::Dynamic => AVALPHA_MODE_STRAIGHT,
        };
        let got = run_premultiply(kind, args, bfmt, &braw, afmt, &araw, cr, am);
        assert_bytes_eq(name, &got, &want);
    }
}



#[test]
fn oracle_overlay_multi_frame_eval() {
    // x=4*n+2*t with n counting overlaid frames from 1 and t = pts seconds.
    let mut f = OverlayFilter::parse("x=4*n+2*t:y=2").expect("parse overlay");
    let mains = frames_from_raw(AV_PIX_FMT_YUV420P, 64, 48, &in_t2_yuv420p_2f());
    let ovs = frames_from_raw(AV_PIX_FMT_YUVA420P, 32, 24, &in_ov_yuva420p_2f());
    let mut got = Vec::new();
    for (i, (m, o)) in mains.iter().zip(&ovs).enumerate() {
        let mut m = m.clone_ref();
        m.pts = i as i64;
        m.time_base = AVRational::new(1, 1);
        let out = f.filter_pair(&m, o).expect("pair");
        got.extend_from_slice(&frame_to_raw(&out));
    }
    assert_bytes_eq("overlay multi-frame eval", &got, &ov_multi_yuv420());
}
