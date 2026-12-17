//! Oracle differential for the filters25 filters (threshold, super2xsai,
//! xmedian/tmedian, vfrdet, ssim).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w77_filters25` from pinned
//! rawvideo inputs at 32x24, rate 1, every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo`; the
//! `_b_`/`_c_`/`_d_` companions are the same stream after
//! `hflip`/`vflip`/`negate`. All rawvideo comparisons are byte-exact; the
//! metadata-only filters (vfrdet, ssim) compare the exact oracle log/stats
//! text stored as text fixtures.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters25::{
    Super2xSaiFilter, SsimFilter, TMedianFilter, ThresholdFilter, VfrdetFilter, XMedianFilter,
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

macro_rules! text_fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> String {
            String::from_utf8(unhex(include_str!(concat!("fixtures/", $file))))
                .expect("fixture is UTF-8")
        }
    };
}

// inputs
fixture!(in_yuv420p_6f, "f25_in_yuv420p_6f.hex");
fixture!(in_yuv420p_b_6f, "f25_in_yuv420p_b_6f.hex");
fixture!(in_yuv420p_c_6f, "f25_in_yuv420p_c_6f.hex");
fixture!(in_yuv420p_d_6f, "f25_in_yuv420p_d_6f.hex");
fixture!(in_yuv420p_8f, "f25_in_yuv420p_8f.hex");
fixture!(in_gray_6f, "f25_in_gray_6f.hex");
fixture!(in_gray_b_6f, "f25_in_gray_b_6f.hex");
fixture!(in_gray_c_6f, "f25_in_gray_c_6f.hex");
fixture!(in_gray_d_6f, "f25_in_gray_d_6f.hex");
fixture!(in_rgba_4f, "f25_in_rgba_4f.hex");
fixture!(in_rgb24_4f, "f25_in_rgb24_4f.hex");
fixture!(in_bgr24_4f, "f25_in_bgr24_4f.hex");
fixture!(in_rgb565le_4f, "f25_in_rgb565le_4f.hex");
fixture!(in_rgb555be_4f, "f25_in_rgb555be_4f.hex");
fixture!(in_gbrp_6f, "f25_in_gbrp_6f.hex");
fixture!(in_gbrp_b_6f, "f25_in_gbrp_b_6f.hex");
fixture!(in_yuv440p_6f, "f25_in_yuv440p_6f.hex");
fixture!(in_yuv440p_b_6f, "f25_in_yuv440p_b_6f.hex");

// threshold outputs
fixture!(threshold_default, "f25_threshold_default_yuv420p.hex");
fixture!(threshold_planes1, "f25_threshold_planes1_yuv420p.hex");
fixture!(threshold_planes5, "f25_threshold_planes5_yuv420p.hex");
fixture!(threshold_gray, "f25_threshold_gray.hex");

// super2xsai outputs
fixture!(super2xsai_rgba, "f25_super2xsai_rgba.hex");
fixture!(super2xsai_rgb24, "f25_super2xsai_rgb24.hex");
fixture!(super2xsai_bgr24, "f25_super2xsai_bgr24.hex");
fixture!(super2xsai_rgb565le, "f25_super2xsai_rgb565le.hex");
fixture!(super2xsai_rgb555be, "f25_super2xsai_rgb555be.hex");

// xmedian outputs
fixture!(xmedian_default, "f25_xmedian_default.hex");
fixture!(xmedian_p02, "f25_xmedian_p02.hex");
fixture!(xmedian_planes1, "f25_xmedian_planes1.hex");
fixture!(xmedian_p10, "f25_xmedian_p10.hex");
fixture!(xmedian_4in_p05, "f25_xmedian_4in_p05.hex");
fixture!(xmedian_4in_p09, "f25_xmedian_4in_p09.hex");

// tmedian outputs
fixture!(tmedian_r1, "f25_tmedian_r1.hex");
fixture!(tmedian_r2, "f25_tmedian_r2.hex");
fixture!(tmedian_opts, "f25_tmedian_opts.hex");

// vfrdet log lines
text_fixture!(vfrdet_cfr, "f25_vfrdet_cfr.hex");
text_fixture!(vfrdet_vfr1, "f25_vfrdet_vfr1.hex");
text_fixture!(vfrdet_vfr2, "f25_vfrdet_vfr2.hex");

// ssim summary and stats text
text_fixture!(ssim_summary_yuv420p, "f25_ssim_summary_yuv420p.hex");
text_fixture!(ssim_stats_yuv420p, "f25_ssim_stats_yuv420p.hex");
text_fixture!(ssim_summary_gbrp, "f25_ssim_summary_gbrp.hex");
text_fixture!(ssim_stats_gbrp, "f25_ssim_stats_gbrp.hex");
text_fixture!(ssim_summary_gray, "f25_ssim_summary_gray.hex");
text_fixture!(ssim_stats_gray, "f25_ssim_stats_gray.hex");
text_fixture!(ssim_summary_yuv440p, "f25_ssim_summary_yuv440p.hex");
text_fixture!(ssim_stats_yuv440p, "f25_ssim_stats_yuv440p.hex");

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

/// Run threshold over four streams paired by index.
fn run_threshold(
    flt: &mut ThresholdFilter,
    fmt: i32,
    w: i32,
    h: i32,
    streams: [&[u8]; 4],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames: Vec<Vec<AVFrame>> = streams
        .iter()
        .map(|raw| frames_from_raw(fmt, w, h, raw))
        .collect();
    let n = frames[0].len();
    let mut bytes = Vec::new();
    for i in 0..n {
        for (k, stream) in frames.iter().enumerate().skip(1) {
            let mut fr = stream[i].clone_ref();
            fr.pts = i as i64;
            fr.time_base = link.time_base;
            match k {
                1 => flt.set_threshold(fr),
                2 => flt.set_min(fr),
                3 => flt.set_max(fr),
                _ => unreachable!(),
            }
        }
        let mut fr = frames[0][i].clone_ref();
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run xmedian over `n` streams paired by index.
fn run_xmedian(
    flt: &mut XMedianFilter,
    fmt: i32,
    w: i32,
    h: i32,
    streams: &[&[u8]],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames: Vec<Vec<AVFrame>> = streams
        .iter()
        .map(|raw| frames_from_raw(fmt, w, h, raw))
        .collect();
    let n = frames[0].len();
    let mut bytes = Vec::new();
    for i in 0..n {
        for (k, stream) in frames.iter().enumerate().skip(1) {
            let mut fr = stream[i].clone_ref();
            fr.pts = i as i64;
            fr.time_base = link.time_base;
            flt.set_input(k, fr);
        }
        let mut fr = frames[0][i].clone_ref();
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run ssim over main/reference streams paired by index, comparing the
/// summary line and the per-frame stats text.
fn run_ssim(
    flt: &mut SsimFilter,
    fmt: i32,
    w: i32,
    h: i32,
    main_raw: &[u8],
    ref_raw: &[u8],
    summary: &str,
    stats: &str,
    name: &str,
) {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt, w, h, main_raw);
    let refs = frames_from_raw(fmt, w, h, ref_raw);
    for (i, (mut m, mut r)) in mains.into_iter().zip(refs).enumerate() {
        m.pts = i as i64;
        r.pts = i as i64;
        m.time_base = link.time_base;
        r.time_base = link.time_base;
        flt.set_reference(r);
        let o = flt.filter_frame(&link, m).expect("filter_frame");
        // metadata carries the per-frame component scores
        let meta = o.metadata.expect("metadata");
        assert!(meta.get("lavfi.ssim.All", None, 0).is_some());
        assert!(meta.get("lavfi.ssim.dB", None, 0).is_some());
    }
    assert_eq!(flt.summary(), summary, "{name}: summary");
    assert_eq!(flt.stats_text(), stats, "{name}: stats");
}

// ------------------------------------------------------------- threshold

#[test]
fn oracle_threshold() {
    for (args, fmt, streams, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            [
                in_yuv420p_6f(),
                in_yuv420p_b_6f(),
                in_yuv420p_c_6f(),
                in_yuv420p_d_6f(),
            ],
            threshold_default(),
            "threshold default",
        ),
        (
            "planes=1",
            AV_PIX_FMT_YUV420P,
            [
                in_yuv420p_6f(),
                in_yuv420p_b_6f(),
                in_yuv420p_c_6f(),
                in_yuv420p_d_6f(),
            ],
            threshold_planes1(),
            "threshold planes=1",
        ),
        (
            "planes=5",
            AV_PIX_FMT_YUV420P,
            [
                in_yuv420p_6f(),
                in_yuv420p_b_6f(),
                in_yuv420p_c_6f(),
                in_yuv420p_d_6f(),
            ],
            threshold_planes5(),
            "threshold planes=5",
        ),
        (
            // positional shorthand for `planes`
            "5",
            AV_PIX_FMT_YUV420P,
            [
                in_yuv420p_6f(),
                in_yuv420p_b_6f(),
                in_yuv420p_c_6f(),
                in_yuv420p_d_6f(),
            ],
            threshold_planes5(),
            "threshold positional 5",
        ),
        (
            "planes=1",
            AV_PIX_FMT_GRAY8,
            [in_gray_6f(), in_gray_b_6f(), in_gray_c_6f(), in_gray_d_6f()],
            threshold_gray(),
            "threshold gray",
        ),
        (
            // every plane copied from the first input
            "planes=0",
            AV_PIX_FMT_YUV420P,
            [
                in_yuv420p_6f(),
                in_yuv420p_b_6f(),
                in_yuv420p_c_6f(),
                in_yuv420p_d_6f(),
            ],
            in_yuv420p_6f(),
            "threshold planes=0",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ThresholdFilter::parse(args).expect("parse threshold");
        let refs: Vec<&[u8]> = streams.iter().map(Vec::as_slice).collect();
        let got = run_threshold(f.as_mut(), fmt, 32, 24, [refs[0], refs[1], refs[2], refs[3]]);
        assert_bytes_eq(name, &got, &want);
    }
}

// ------------------------------------------------------------ super2xsai

#[test]
fn oracle_super2xsai() {
    for (fmt, raw, want, name) in [
        (
            AV_PIX_FMT_RGBA,
            in_rgba_4f(),
            super2xsai_rgba(),
            "super2xsai rgba",
        ),
        (
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            super2xsai_rgb24(),
            "super2xsai rgb24",
        ),
        (
            AV_PIX_FMT_BGR24,
            in_bgr24_4f(),
            super2xsai_bgr24(),
            "super2xsai bgr24",
        ),
        (
            AV_PIX_FMT_RGB565LE,
            in_rgb565le_4f(),
            super2xsai_rgb565le(),
            "super2xsai rgb565le",
        ),
        (
            av_pix_fmt_from_name("rgb555be").expect("rgb555be"),
            in_rgb555be_4f(),
            super2xsai_rgb555be(),
            "super2xsai rgb555be",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = Super2xSaiFilter::parse("").expect("parse super2xsai");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

// --------------------------------------------------------------- xmedian

#[test]
fn oracle_xmedian() {
    let a = in_yuv420p_6f();
    let b = in_yuv420p_b_6f();
    let c = in_yuv420p_c_6f();
    let d = in_yuv420p_d_6f();
    for (args, streams, want, name) in [
        (
            "",
            vec![a.as_slice(), b.as_slice(), c.as_slice()],
            xmedian_default(),
            "xmedian default",
        ),
        (
            "percentile=0.2",
            vec![a.as_slice(), b.as_slice(), c.as_slice()],
            xmedian_p02(),
            "xmedian percentile=0.2",
        ),
        (
            // positional shorthand: inputs planes percentile
            "3:15:0.2",
            vec![a.as_slice(), b.as_slice(), c.as_slice()],
            xmedian_p02(),
            "xmedian positional 3:15:0.2",
        ),
        (
            "planes=1",
            vec![a.as_slice(), b.as_slice(), c.as_slice()],
            xmedian_planes1(),
            "xmedian planes=1",
        ),
        (
            // planes=0 copies input[radius] (the second of three inputs)
            "planes=0",
            vec![a.as_slice(), b.as_slice(), c.as_slice()],
            b.clone(),
            "xmedian planes=0",
        ),
        (
            "percentile=1.0",
            vec![a.as_slice(), b.as_slice(), c.as_slice()],
            xmedian_p10(),
            "xmedian percentile=1",
        ),
        (
            "inputs=4:percentile=0.5",
            vec![a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice()],
            xmedian_4in_p05(),
            "xmedian 4 inputs p=0.5",
        ),
        (
            "inputs=4:percentile=0.9",
            vec![a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice()],
            xmedian_4in_p09(),
            "xmedian 4 inputs p=0.9",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = XMedianFilter::parse(args).expect("parse xmedian");
        let got = run_xmedian(f.as_mut(), AV_PIX_FMT_YUV420P, 32, 24, &streams);
        assert_bytes_eq(name, &got, &want);
    }
}

// --------------------------------------------------------------- tmedian

#[test]
fn oracle_tmedian() {
    let raw = in_yuv420p_8f();
    for (args, want, name) in [
        ("radius=1", tmedian_r1(), "tmedian radius=1"),
        ("radius=2", tmedian_r2(), "tmedian radius=2"),
        ("2", tmedian_r2(), "tmedian positional 2"),
        (
            "radius=1:percentile=0.9:planes=1",
            tmedian_opts(),
            "tmedian radius=1 p=0.9 planes=1",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = TMedianFilter::parse(args).expect("parse tmedian");
        let got = run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

// ---------------------------------------------------------------- vfrdet

#[test]
fn oracle_vfrdet() {
    for (pts, want, name) in [
        (vec![0i64, 1, 2, 3, 4, 5], vfrdet_cfr(), "vfrdet cfr"),
        (vec![0i64, 1, 7, 8, 9, 10], vfrdet_vfr1(), "vfrdet vfr1"),
        (vec![0i64, 4, 2, 3, 11, 5], vfrdet_vfr2(), "vfrdet vfr2"),
    ] {
        eprintln!("case: {name}");
        let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
        let mut f = VfrdetFilter::parse("").expect("parse vfrdet");
        f.configure(&link).expect("configure");
        for p in pts {
            let mut fr = AVFrame::new();
            fr.pts = p;
            let o = f.filter_frame(&link, fr).expect("filter_frame");
            assert_eq!(o.pts, p, "{name}: pass-through pts");
        }
        assert_eq!(f.log_line(), want, "{name}: log line");
    }
}

// ------------------------------------------------------------------ ssim

#[test]
fn oracle_ssim() {
    eprintln!("case: ssim yuv420p");
    let mut f = SsimFilter::parse("").expect("parse ssim");
    run_ssim(
        f.as_mut(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_6f(),
        &in_yuv420p_b_6f(),
        &ssim_summary_yuv420p(),
        &ssim_stats_yuv420p(),
        "ssim yuv420p",
    );

    eprintln!("case: ssim gbrp");
    let mut f = SsimFilter::parse("").expect("parse ssim");
    run_ssim(
        f.as_mut(),
        AV_PIX_FMT_GBRP,
        32,
        24,
        &in_gbrp_6f(),
        &in_gbrp_b_6f(),
        &ssim_summary_gbrp(),
        &ssim_stats_gbrp(),
        "ssim gbrp",
    );

    eprintln!("case: ssim gray");
    let mut f = SsimFilter::parse("").expect("parse ssim");
    run_ssim(
        f.as_mut(),
        AV_PIX_FMT_GRAY8,
        32,
        24,
        &in_gray_6f(),
        &in_gray_b_6f(),
        &ssim_summary_gray(),
        &ssim_stats_gray(),
        "ssim gray",
    );

    eprintln!("case: ssim yuv440p");
    let mut f = SsimFilter::parse("").expect("parse ssim");
    run_ssim(
        f.as_mut(),
        AV_PIX_FMT_YUV440P,
        32,
        24,
        &in_yuv440p_6f(),
        &in_yuv440p_b_6f(),
        &ssim_summary_yuv440p(),
        &ssim_stats_yuv440p(),
        "ssim yuv440p",
    );
}
