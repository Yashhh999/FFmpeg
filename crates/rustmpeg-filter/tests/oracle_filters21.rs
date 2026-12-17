//! Oracle differential for the filters21 filters (tinterlace/interlace,
//! untile, w3fdif, xbr, yaepblur).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w73_filters21\oracle` from
//! pinned rawvideo inputs, every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and `-f rawvideo`.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job. `-fps_mode passthrough` is required because tinterlace,
//! untile and w3fdif change the frame count and timestamps, which the CLI's
//! default vsync would otherwise drop or duplicate.
//!
//! Inputs are `testsrc2` rawvideo (`ffmpeg -f lavfi -i
//! testsrc2=size=WxH:rate=1 -frames:v N -pix_fmt F -f rawvideo`), re-read
//! with `-f rawvideo -pix_fmt F -s WxH -r 1` and filtered:
//!
//! * `tinterlace=mode=...` / `interlace=...`;
//! * `untile=<layout>`;
//! * `w3fdif=filter=...:mode=...:parity=...:deint=...`;
//! * `xbr=n=...`;
//! * `yaepblur=radius=...:sigma=...:planes=...`.
//!
//! All rawvideo comparisons are byte-exact.

use rustmpeg_filter::filters15::{run_stream, StreamFilter};
use rustmpeg_filter::filters21::{
    TInterlaceFilter, UntileFilter, W3fdifFilter, XbrFilter, YaepblurFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_filter::FilterInstance;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_image_fill_linesizes, av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

// AV_PIX_FMT_BGR0 (== AV_PIX_FMT_0RGB32 on little-endian) is not exported by pixfmt.
const AV_PIX_FMT_BGR0: i32 = 121;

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
fixture!(in_yuv420p_6f, "f21_in_yuv420p_6f.hex");
fixture!(in_yuv420p_60x40_4f, "f21_in_yuv420p_60x40_4f.hex");
fixture!(in_rgb24_4f, "f21_in_rgb24_4f.hex");
fixture!(in_gray_6f, "f21_in_gray_6f.hex");
fixture!(in_yuva420p_4f, "f21_in_yuva420p_4f.hex");
fixture!(in_bgr0_4f, "f21_in_bgr0_4f.hex");
fixture!(in_bgr0_16x12_2f, "f21_in_bgr0_16x12_2f.hex");
fixture!(in_yuv420p_smooth_4f, "f21_in_yuv420p_smooth_4f.hex");
fixture!(in_gbrp_6f, "f21_in_gbrp_6f.hex");
fixture!(in_yuvj420p_4f, "f21_in_yuvj420p_4f.hex");

// tinterlace
fixture!(tinterlace_m0_yuv420p, "f21_tinterlace_m0_yuv420p.hex");
fixture!(tinterlace_m1_yuv420p, "f21_tinterlace_m1_yuv420p.hex");
fixture!(tinterlace_m2_yuv420p, "f21_tinterlace_m2_yuv420p.hex");
fixture!(tinterlace_m3_yuv420p, "f21_tinterlace_m3_yuv420p.hex");
fixture!(tinterlace_m4_yuv420p, "f21_tinterlace_m4_yuv420p.hex");
fixture!(tinterlace_m5_yuv420p, "f21_tinterlace_m5_yuv420p.hex");
fixture!(tinterlace_m6_yuv420p, "f21_tinterlace_m6_yuv420p.hex");
fixture!(tinterlace_m7_yuv420p, "f21_tinterlace_m7_yuv420p.hex");
fixture!(
    tinterlace_m4_vlpf_yuv420p,
    "f21_tinterlace_m4_vlpf_yuv420p.hex"
);
fixture!(
    tinterlace_m4_cvlpf_yuv420p,
    "f21_tinterlace_m4_cvlpf_yuv420p.hex"
);
fixture!(tinterlace_m3_gray, "f21_tinterlace_m3_gray.hex");
fixture!(tinterlace_m3_yuva420p, "f21_tinterlace_m3_yuva420p.hex");
fixture!(tinterlace_m3_yuvj420p, "f21_tinterlace_m3_yuvj420p.hex");
fixture!(
    interlace_default_yuv420p,
    "f21_interlace_default_yuv420p.hex"
);
fixture!(
    interlace_bff_complex_yuv420p,
    "f21_interlace_bff_complex_yuv420p.hex"
);

// untile
fixture!(untile_2x2_yuv420p, "f21_untile_2x2_yuv420p.hex");
fixture!(untile_4x3_yuv420p, "f21_untile_4x3_yuv420p.hex");
fixture!(untile_2x2_gray, "f21_untile_2x2_gray.hex");
fixture!(untile_2x2_yuva420p, "f21_untile_2x2_yuva420p.hex");
fixture!(untile_default_yuv420p, "f21_untile_default_yuv420p.hex");
fixture!(untile_2x2_rgb24, "f21_untile_2x2_rgb24.hex");

// w3fdif
fixture!(
    w3fdif_frame_complex_yuv420p,
    "f21_w3fdif_frame_complex_yuv420p.hex"
);
fixture!(
    w3fdif_field_complex_yuv420p,
    "f21_w3fdif_field_complex_yuv420p.hex"
);
fixture!(
    w3fdif_field_simple_yuv420p,
    "f21_w3fdif_field_simple_yuv420p.hex"
);
fixture!(
    w3fdif_frame_simple_yuv420p,
    "f21_w3fdif_frame_simple_yuv420p.hex"
);
fixture!(w3fdif_tff_yuv420p, "f21_w3fdif_tff_yuv420p.hex");
fixture!(w3fdif_bff_yuv420p, "f21_w3fdif_bff_yuv420p.hex");
fixture!(
    w3fdif_deint_interlaced_yuv420p,
    "f21_w3fdif_deint_interlaced_yuv420p.hex"
);
fixture!(
    w3fdif_field_complex_gray,
    "f21_w3fdif_field_complex_gray.hex"
);
fixture!(
    w3fdif_field_complex_gbrp,
    "f21_w3fdif_field_complex_gbrp.hex"
);

// xbr
fixture!(xbr_n2_bgr0, "f21_xbr_n2_bgr0.hex");
fixture!(xbr_n3_bgr0, "f21_xbr_n3_bgr0.hex");
fixture!(xbr_n4_bgr0, "f21_xbr_n4_bgr0.hex");

// yaepblur
fixture!(yaepblur_r2_s15_yuv420p, "f21_yaepblur_r2_s15_yuv420p.hex");
fixture!(yaepblur_default_yuv420p, "f21_yaepblur_default_yuv420p.hex");
fixture!(yaepblur_r2_p7_yuv420p, "f21_yaepblur_r2_p7_yuv420p.hex");
fixture!(yaepblur_r2_p0_yuv420p, "f21_yaepblur_r2_p0_yuv420p.hex");
fixture!(yaepblur_r0_yuv420p, "f21_yaepblur_r0_yuv420p.hex");
fixture!(yaepblur_r2_gray, "f21_yaepblur_r2_gray.hex");
fixture!(
    yaepblur_s1_smooth_yuv420p,
    "f21_yaepblur_s1_smooth_yuv420p.hex"
);
fixture!(
    yaepblur_s128_smooth_yuv420p,
    "f21_yaepblur_s128_smooth_yuv420p.hex"
);
fixture!(yaepblur_r2_yuva420p, "f21_yaepblur_r2_yuva420p.hex");
fixture!(yaepblur_r2_p7_yuva420p, "f21_yaepblur_r2_p7_yuva420p.hex");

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

fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
        // libavcodec/rawdec.c tags gray frames as full range (JPEG).
        if fmt == AV_PIX_FMT_GRAY8 {
            f.color_range = 2;
        }
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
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
        // libavcodec/rawdec.c tags gray frames as full range (JPEG).
        if fmt == AV_PIX_FMT_GRAY8 {
            f.color_range = 2;
        }
    }
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

// ---------------------------------------------------------------- tinterlace

#[test]
fn oracle_tinterlace() {
    for (args, fmt, raw, want, name) in [
        (
            "mode=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m0_yuv420p(),
            "tinterlace merge",
        ),
        (
            "mode=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m1_yuv420p(),
            "tinterlace drop_even",
        ),
        (
            "mode=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m2_yuv420p(),
            "tinterlace drop_odd",
        ),
        (
            "mode=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m3_yuv420p(),
            "tinterlace pad",
        ),
        (
            "mode=4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m4_yuv420p(),
            "tinterlace interleave_top",
        ),
        (
            "mode=5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m5_yuv420p(),
            "tinterlace interleave_bottom",
        ),
        (
            "mode=6",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m6_yuv420p(),
            "tinterlace interlacex2",
        ),
        (
            "mode=7",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m7_yuv420p(),
            "tinterlace mergex2",
        ),
        (
            "mode=4:flags=vlpf",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m4_vlpf_yuv420p(),
            "tinterlace interleave_top vlpf",
        ),
        (
            "mode=4:flags=cvlpf",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            tinterlace_m4_cvlpf_yuv420p(),
            "tinterlace interleave_top cvlpf",
        ),
        (
            "mode=pad",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            tinterlace_m3_gray(),
            "tinterlace pad gray",
        ),
        (
            "mode=pad",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            tinterlace_m3_yuva420p(),
            "tinterlace pad yuva420p",
        ),
        (
            "mode=pad",
            AV_PIX_FMT_YUVJ420P,
            in_yuvj420p_4f(),
            tinterlace_m3_yuvj420p(),
            "tinterlace pad yuvj420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = TInterlaceFilter::parse(args).expect("parse tinterlace");
        f.frame_rate = AVRational::new(1, 1);
        assert_bytes_eq(
            name,
            &run_stream_video(f.as_mut(), fmt, 64, 48, &raw),
            &want,
        );
    }
}

#[test]
fn oracle_interlace_alias() {
    for (args, want, name) in [
        ("", interlace_default_yuv420p(), "interlace default"),
        (
            "scan=bff:lowpass=complex",
            interlace_bff_complex_yuv420p(),
            "interlace bff complex",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = TInterlaceFilter::parse_interlace(args).expect("parse interlace");
        f.frame_rate = AVRational::new(1, 1);
        assert_bytes_eq(
            name,
            &run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_6f()),
            &want,
        );
    }
}

// ------------------------------------------------------------------- untile

#[test]
fn oracle_untile() {
    for (args, fmt, w, h, raw, want, name) in [
        (
            "2x2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            in_yuv420p_6f(),
            untile_2x2_yuv420p(),
            "untile 2x2 yuv420p",
        ),
        (
            "4x3",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            in_yuv420p_6f(),
            untile_4x3_yuv420p(),
            "untile 4x3 yuv420p",
        ),
        (
            "2x2",
            AV_PIX_FMT_GRAY8,
            64,
            48,
            in_gray_6f(),
            untile_2x2_gray(),
            "untile 2x2 gray",
        ),
        (
            "2x2",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            in_yuva420p_4f(),
            untile_2x2_yuva420p(),
            "untile 2x2 yuva420p",
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            60,
            40,
            in_yuv420p_60x40_4f(),
            untile_default_yuv420p(),
            "untile default 6x5",
        ),
        (
            "2x2",
            AV_PIX_FMT_RGB24,
            64,
            48,
            in_rgb24_4f(),
            untile_2x2_rgb24(),
            "untile 2x2 rgb24",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = UntileFilter::parse(args).expect("parse untile");
        f.frame_rate = AVRational::new(1, 1);
        assert_bytes_eq(name, &run_stream_video(f.as_mut(), fmt, w, h, &raw), &want);
    }
}

// ------------------------------------------------------------------ w3fdif

#[test]
fn oracle_w3fdif() {
    for (args, fmt, raw, want, name) in [
        (
            "filter=complex:deint=all:mode=frame",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_frame_complex_yuv420p(),
            "w3fdif frame complex",
        ),
        (
            "filter=complex:deint=all",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_field_complex_yuv420p(),
            "w3fdif field complex",
        ),
        (
            "filter=simple:deint=all",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_field_simple_yuv420p(),
            "w3fdif field simple",
        ),
        (
            "filter=simple:deint=all:mode=frame",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_frame_simple_yuv420p(),
            "w3fdif frame simple",
        ),
        (
            "parity=tff:deint=all",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_tff_yuv420p(),
            "w3fdif parity tff",
        ),
        (
            "parity=bff:deint=all",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_bff_yuv420p(),
            "w3fdif parity bff",
        ),
        (
            "deint=interlaced",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            w3fdif_deint_interlaced_yuv420p(),
            "w3fdif deint interlaced",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            w3fdif_field_complex_gray(),
            "w3fdif default gray",
        ),
        (
            "",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            w3fdif_field_complex_gbrp(),
            "w3fdif default gbrp",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = W3fdifFilter::parse(args).expect("parse w3fdif");
        assert_bytes_eq(
            name,
            &run_stream_video(f.as_mut(), fmt, 64, 48, &raw),
            &want,
        );
    }
}

// ---------------------------------------------------------------------- xbr

#[test]
fn oracle_xbr() {
    for (args, w, h, raw, want, name) in [
        ("n=2", 64, 48, in_bgr0_4f(), xbr_n2_bgr0(), "xbr n=2 bgr0"),
        (
            "n=3",
            16,
            12,
            in_bgr0_16x12_2f(),
            xbr_n3_bgr0(),
            "xbr n=3 bgr0",
        ),
        (
            "n=4",
            16,
            12,
            in_bgr0_16x12_2f(),
            xbr_n4_bgr0(),
            "xbr n=4 bgr0",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = XbrFilter::parse(args).expect("parse xbr");
        assert_bytes_eq(
            name,
            &run_video(f.as_mut(), AV_PIX_FMT_BGR0, w, h, &raw),
            &want,
        );
    }
}

// ----------------------------------------------------------------- yaepblur

#[test]
fn oracle_yaepblur() {
    for (args, fmt, raw, want, name) in [
        (
            "radius=2:sigma=1.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yaepblur_r2_s15_yuv420p(),
            "yaepblur radius=2 sigma=1.5",
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yaepblur_default_yuv420p(),
            "yaepblur default",
        ),
        (
            "radius=2:planes=7",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yaepblur_r2_p7_yuv420p(),
            "yaepblur planes=7",
        ),
        (
            "radius=2:planes=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yaepblur_r2_p0_yuv420p(),
            "yaepblur planes=0",
        ),
        (
            "radius=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yaepblur_r0_yuv420p(),
            "yaepblur radius=0",
        ),
        (
            "radius=2",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            yaepblur_r2_gray(),
            "yaepblur gray",
        ),
        (
            "radius=3:sigma=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_smooth_4f(),
            yaepblur_s1_smooth_yuv420p(),
            "yaepblur sigma=1 smooth",
        ),
        (
            "radius=3:sigma=128",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_smooth_4f(),
            yaepblur_s128_smooth_yuv420p(),
            "yaepblur sigma=128 smooth",
        ),
        (
            "radius=2",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            yaepblur_r2_yuva420p(),
            "yaepblur yuva420p",
        ),
        (
            "radius=2:planes=7",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            yaepblur_r2_p7_yuva420p(),
            "yaepblur planes=7 yuva420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = YaepblurFilter::parse(args).expect("parse yaepblur");
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
    }
}

// ----------------------------------------------------------- registration

#[test]
fn filter_registration_and_rejections() {
    for spec in [
        "tinterlace=mode=2",
        "interlace=scan=bff",
        "untile=2x2",
        "w3fdif=filter=simple",
        "xbr=n=2",
        "yaepblur=radius=2",
    ] {
        assert!(
            rustmpeg_filter::filters21::create_filter(spec).is_ok(),
            "{spec}"
        );
        assert!(
            rustmpeg_filter::filters21::create_stream_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(rustmpeg_filter::filters21::create_filter("nope").is_err());
    assert!(rustmpeg_filter::filters21::create_stream_filter("nope").is_err());
    // xbr only accepts 0RGB32.
    let mut f = XbrFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    // w3fdif rejects formats outside pix_fmts[] (rgb24).
    let mut f = W3fdifFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    // yaepblur rejects packed RGB.
    let mut f = YaepblurFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    // tinterlace rejects rgb24 (not in pix_fmts[]).
    let mut f = TInterlaceFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    // option ranges
    assert_eq!(W3fdifFilter::parse("mode=2").err(), Some(-22));
    assert_eq!(XbrFilter::parse("n=1").err(), Some(-22));
    assert_eq!(YaepblurFilter::parse("radius=-1").err(), Some(-22));
    assert_eq!(UntileFilter::parse("x").err(), Some(-22));
}
