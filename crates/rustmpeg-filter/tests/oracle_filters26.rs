//! Oracle differential for the filters26 filters (scroll, vibrance, guided,
//! edgedetect, morpho).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w78_filters26` from pinned
//! rawvideo inputs at 32x24, rate 1, every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v 4 -pix_fmt F -f rawvideo`; the `_b_`
//! companion is the same stream after `hflip`. Every case is a byte-exact
//! comparison of the full rawvideo output stream.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters26::{
    EdgeDetectFilter, GuidedFilter, MorphoFilter, ScrollFilter, VibranceFilter,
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
fixture!(in_yuv420p_4f, "f26_in_yuv420p_4f.hex");
fixture!(in_yuv420p_b_4f, "f26_in_yuv420p_b_4f.hex");
fixture!(in_gbrp_4f, "f26_in_gbrp_4f.hex");
fixture!(in_gray_4f, "f26_in_gray_4f.hex");
fixture!(in_rgb24_4f, "f26_in_rgb24_4f.hex");
fixture!(in_gbrap_4f, "f26_in_gbrap_4f.hex");
fixture!(in_rgba_4f, "f26_in_rgba_4f.hex");
fixture!(in_rgb0_4f, "f26_in_rgb0_4f.hex");

// scroll
fixture!(scroll_default_yuv420p, "f26_scroll_default_yuv420p.hex");
fixture!(scroll_h01_yuv420p, "f26_scroll_h01_yuv420p.hex");
fixture!(scroll_vneg01_yuv420p, "f26_scroll_vneg01_yuv420p.hex");
fixture!(scroll_hpos_vpos_yuv420p, "f26_scroll_hpos_vpos_yuv420p.hex");
fixture!(scroll_hv_gbrp, "f26_scroll_hv_gbrp.hex");
fixture!(scroll_positional_yuv420p, "f26_scroll_positional_yuv420p.hex");
fixture!(scroll_gbrap, "f26_scroll_gbrap.hex");
fixture!(scroll_gray, "f26_scroll_gray.hex");

// vibrance
fixture!(vibrance_default_gbrp, "f26_vibrance_default_gbrp.hex");
fixture!(vibrance_i1_gbrp, "f26_vibrance_i1_gbrp.hex");
fixture!(vibrance_ialt_gbrp, "f26_vibrance_ialt_gbrp.hex");
fixture!(vibrance_opts_gbrp, "f26_vibrance_opts_gbrp.hex");
fixture!(vibrance_default_rgb24, "f26_vibrance_default_rgb24.hex");
fixture!(vibrance_i1_rgb24, "f26_vibrance_i1_rgb24.hex");
fixture!(vibrance_default_rgba, "f26_vibrance_default_rgba.hex");
fixture!(vibrance_i1_rgb0, "f26_vibrance_i1_rgb0.hex");

// guided
fixture!(guided_default_yuv420p, "f26_guided_default_yuv420p.hex");
fixture!(guided_r1_eps01_yuv420p, "f26_guided_r1_eps01_yuv420p.hex");
fixture!(guided_fast_sub2_yuv420p, "f26_guided_fast_sub2_yuv420p.hex");
fixture!(guided_planes7_yuv420p, "f26_guided_planes7_yuv420p.hex");
fixture!(guided_planes0_yuv420p, "f26_guided_planes0_yuv420p.hex");
fixture!(guided_gray, "f26_guided_gray.hex");
fixture!(guided_guidance_on_yuv420p, "f26_guided_guidance_on_yuv420p.hex");

// edgedetect
fixture!(edgedetect_canny_yuv420p, "f26_edgedetect_canny_yuv420p.hex");
fixture!(
    edgedetect_canny_thresh_yuv420p,
    "f26_edgedetect_canny_thresh_yuv420p.hex"
);
fixture!(
    edgedetect_canny_planes1_yuv420p,
    "f26_edgedetect_canny_planes1_yuv420p.hex"
);
fixture!(edgedetect_canny_gbrp, "f26_edgedetect_canny_gbrp.hex");
fixture!(edgedetect_wires_gray, "f26_edgedetect_wires_gray.hex");
fixture!(edgedetect_colormix_gbrp, "f26_edgedetect_colormix_gbrp.hex");

// morpho
fixture!(morpho_erode_yuv420p, "f26_morpho_erode_yuv420p.hex");
fixture!(morpho_dilate_yuv420p, "f26_morpho_dilate_yuv420p.hex");
fixture!(morpho_open_yuv420p, "f26_morpho_open_yuv420p.hex");
fixture!(morpho_close_yuv420p, "f26_morpho_close_yuv420p.hex");
fixture!(morpho_gradient_yuv420p, "f26_morpho_gradient_yuv420p.hex");
fixture!(morpho_tophat_yuv420p, "f26_morpho_tophat_yuv420p.hex");
fixture!(morpho_blackhat_yuv420p, "f26_morpho_blackhat_yuv420p.hex");
fixture!(morpho_erode_planes1_yuv420p, "f26_morpho_erode_planes1_yuv420p.hex");
fixture!(morpho_open_planes4_yuv420p, "f26_morpho_open_planes4_yuv420p.hex");
fixture!(
    morpho_erode_structures_all_yuv420p,
    "f26_morpho_erode_structures_all_yuv420p.hex"
);
fixture!(
    morpho_erode_structures_first_yuv420p,
    "f26_morpho_erode_structures_first_yuv420p.hex"
);
fixture!(morpho_erode_gray, "f26_morpho_erode_gray.hex");
fixture!(morpho_erode_gbrap, "f26_morpho_erode_gbrap.hex");
fixture!(
    morpho_erode_planes0_yuv420p,
    "f26_morpho_erode_planes0_yuv420p.hex"
);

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

/// Run a two-input (main + secondary) filter pairing frames by index.
fn run_two<F, S>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    main_raw: &[u8],
    second_raw: &[u8],
    set_second: S,
) -> Vec<u8>
where
    F: FilterInstance + ?Sized,
    S: Fn(&mut F, AVFrame),
{
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mains = tagged_frames(fmt, w, h, main_raw, &link);
    let seconds = tagged_frames(fmt, w, h, second_raw, &link);
    let mut bytes = Vec::new();
    for (m, s) in mains.into_iter().zip(seconds) {
        set_second(flt, s);
        let o = flt.filter_frame(&link, m).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

// ------------------------------------------------------------------ tests

#[test]
fn oracle_scroll() {
    for (args, fmt, raw, want, name) in [
        ("", AV_PIX_FMT_YUV420P, in_yuv420p_4f(), scroll_default_yuv420p(), "scroll default"),
        ("h=0.1", AV_PIX_FMT_YUV420P, in_yuv420p_4f(), scroll_h01_yuv420p(), "scroll h=0.1"),
        ("v=-0.1", AV_PIX_FMT_YUV420P, in_yuv420p_4f(), scroll_vneg01_yuv420p(), "scroll v=-0.1"),
        (
            "hpos=0.3:vpos=0.2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            scroll_hpos_vpos_yuv420p(),
            "scroll hpos/vpos",
        ),
        ("h=0.25:v=0.5", AV_PIX_FMT_GBRP, in_gbrp_4f(), scroll_hv_gbrp(), "scroll gbrp"),
        (
            "0.1:0.2:0.3:0.4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            scroll_positional_yuv420p(),
            "scroll positional",
        ),
        (
            "h=0.1:v=0.1",
            AV_PIX_FMT_GBRAP,
            in_gbrap_4f(),
            scroll_gbrap(),
            "scroll gbrap",
        ),
        (
            "h=0.3:v=-0.2",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            scroll_gray(),
            "scroll gray",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ScrollFilter::parse(args).expect("parse scroll");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_vibrance() {
    for (args, fmt, raw, want, name) in [
        ("", AV_PIX_FMT_GBRP, in_gbrp_4f(), vibrance_default_gbrp(), "vibrance gbrp default"),
        (
            "intensity=1",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            vibrance_i1_gbrp(),
            "vibrance gbrp i=1",
        ),
        (
            "intensity=-1:alternate=1",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            vibrance_ialt_gbrp(),
            "vibrance gbrp i=-1 alt",
        ),
        (
            "intensity=0.5:rbal=2:gbal=-1:bbal=0.5:rlum=0.3:glum=0.5:blum=0.2",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            vibrance_opts_gbrp(),
            "vibrance gbrp opts",
        ),
        (
            "",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            vibrance_default_rgb24(),
            "vibrance rgb24 default",
        ),
        (
            "intensity=1",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            vibrance_i1_rgb24(),
            "vibrance rgb24 i=1",
        ),
        (
            "",
            av_pix_fmt_from_name("rgba").unwrap(),
            in_rgba_4f(),
            vibrance_default_rgba(),
            "vibrance rgba default",
        ),
        (
            "intensity=1",
            av_pix_fmt_from_name("rgb0").unwrap(),
            in_rgb0_4f(),
            vibrance_i1_rgb0(),
            "vibrance rgb0 i=1",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = VibranceFilter::parse(args).expect("parse vibrance");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_guided() {
    for (args, want, name) in [
        ("", guided_default_yuv420p(), "guided default"),
        ("radius=1:eps=0.1", guided_r1_eps01_yuv420p(), "guided r=1 eps=.1"),
        ("mode=fast:sub=2", guided_fast_sub2_yuv420p(), "guided fast sub=2"),
        ("planes=7", guided_planes7_yuv420p(), "guided planes=7"),
        ("planes=0", guided_planes0_yuv420p(), "guided planes=0"),
    ] {
        eprintln!("case: {name}");
        let mut f = GuidedFilter::parse(args).expect("parse guided");
        let got = run_video(f.as_mut(), AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f());
        assert_bytes_eq(name, &got, &want);
    }

    eprintln!("case: guided gray");
    let mut f = GuidedFilter::parse("").expect("parse guided");
    let got = run_video(f.as_mut(), AV_PIX_FMT_GRAY8, 32, 24, &in_gray_4f());
    assert_bytes_eq("guided gray", &got, &guided_gray());

    eprintln!("case: guided guidance=on");
    let mut f = GuidedFilter::parse("guidance=on").expect("parse guided");
    let got = run_two(
        f.as_mut(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_4f(),
        &in_yuv420p_b_4f(),
        |flt, fr| flt.set_guidance(fr),
    );
    assert_bytes_eq("guided guidance=on", &got, &guided_guidance_on_yuv420p());
}

#[test]
fn oracle_edgedetect() {
    for (args, fmt, raw, want, name) in [
        (
            "mode=canny",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            edgedetect_canny_yuv420p(),
            "edgedetect canny",
        ),
        (
            "mode=canny:low=0.05:high=0.2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            edgedetect_canny_thresh_yuv420p(),
            "edgedetect canny thresholds",
        ),
        (
            "mode=canny:planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            edgedetect_canny_planes1_yuv420p(),
            "edgedetect canny planes=1",
        ),
        (
            "mode=canny",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            edgedetect_canny_gbrp(),
            "edgedetect canny gbrp",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            edgedetect_wires_gray(),
            "edgedetect wires",
        ),
        (
            "mode=colormix",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            edgedetect_colormix_gbrp(),
            "edgedetect colormix",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = EdgeDetectFilter::parse(args).expect("parse edgedetect");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_morpho() {
    for (args, fmt, want, name) in [
        ("mode=erode", AV_PIX_FMT_YUV420P, morpho_erode_yuv420p(), "morpho erode"),
        ("mode=dilate", AV_PIX_FMT_YUV420P, morpho_dilate_yuv420p(), "morpho dilate"),
        ("mode=open", AV_PIX_FMT_YUV420P, morpho_open_yuv420p(), "morpho open"),
        ("mode=close", AV_PIX_FMT_YUV420P, morpho_close_yuv420p(), "morpho close"),
        ("mode=gradient", AV_PIX_FMT_YUV420P, morpho_gradient_yuv420p(), "morpho gradient"),
        ("mode=tophat", AV_PIX_FMT_YUV420P, morpho_tophat_yuv420p(), "morpho tophat"),
        ("mode=blackhat", AV_PIX_FMT_YUV420P, morpho_blackhat_yuv420p(), "morpho blackhat"),
        (
            "mode=erode:planes=1",
            AV_PIX_FMT_YUV420P,
            morpho_erode_planes1_yuv420p(),
            "morpho erode planes=1",
        ),
        (
            "mode=open:planes=4",
            AV_PIX_FMT_YUV420P,
            morpho_open_planes4_yuv420p(),
            "morpho open planes=4",
        ),
        (
            "mode=erode:structure=all",
            AV_PIX_FMT_YUV420P,
            morpho_erode_structures_all_yuv420p(),
            "morpho structures all",
        ),
        (
            "mode=erode:structure=first",
            AV_PIX_FMT_YUV420P,
            morpho_erode_structures_first_yuv420p(),
            "morpho structures first",
        ),
        ("mode=erode", AV_PIX_FMT_GRAY8, morpho_erode_gray(), "morpho gray"),
        ("mode=erode", AV_PIX_FMT_GBRAP, morpho_erode_gbrap(), "morpho gbrap"),
        (
            "mode=erode:planes=0",
            AV_PIX_FMT_YUV420P,
            morpho_erode_planes0_yuv420p(),
            "morpho erode planes=0",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = MorphoFilter::parse(args).expect("parse morpho");
        let (main, structure) = match fmt {
            AV_PIX_FMT_GRAY8 => (in_gray_4f(), in_gray_4f()),
            AV_PIX_FMT_GBRAP => (in_gbrap_4f(), in_gbrap_4f()),
            _ => (in_yuv420p_4f(), in_yuv420p_b_4f()),
        };
        let got = run_two(f.as_mut(), fmt, 32, 24, &main, &structure, |flt, fr| {
            flt.set_structure(fr)
        });
        assert_bytes_eq(name, &got, &want);
    }
}
