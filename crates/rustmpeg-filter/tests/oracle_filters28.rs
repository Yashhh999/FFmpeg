//! Oracle differential for the filters28 filters (lut2/tlut2, tpad,
//! huesaturation, pp7, vectorscope).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w82_filters28` from pinned
//! rawvideo inputs at 32x24, rate 1, every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Every case is a byte-exact comparison of the full rawvideo output stream.
//! The oracle runs were:
//!
//! * `lut2`: two rawvideo inputs (`-f rawvideo -pix_fmt X -s 32x24
//!   -framerate 1 -i x.raw -f rawvideo -pix_fmt Y ... -i y.raw
//!   -filter_complex lut2=...`);
//! * `tlut2`, `tpad`, `huesaturation`, `pp7`, `vectorscope`: one rawvideo
//!   input with `-vf "<filter>=..."`.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v 4 -pix_fmt F -f rawvideo` (the second
//! `lut2` input is the same stream passed through `negate`). The `tpad`
//! duration case uses the 1 fps input rate. The vectorscope output is the
//! filter's 256x256 `yuv444p`/`yuva444p`/`gbrp` frame. The one non-obvious
//! input property: the rawvideo path tags the gray-family formats as full
//! range (`AVCOL_RANGE_JPEG`), which `tpad`'s drawing reads from the link.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters28::{
    HueSaturationFilter, Lut2Filter, PP7Filter, TPadFilter, VectorscopeFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational, av_image_fill_linesizes, av_pix_fmt_desc_get};

// Not all of these have named constants in rustmpeg-util yet.
const AV_PIX_FMT_0BGR: i32 = 120;
const AV_PIX_FMT_RGB0: i32 = 119;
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
fixture!(in_yuv420p_4f, "f28_in_yuv420p_4f.hex");
fixture!(in2_yuv420p_4f, "f28_in2_yuv420p_4f.hex");
fixture!(in_yuv444p_4f, "f28_in_yuv444p_4f.hex");
fixture!(in_gray_4f, "f28_in_gray_4f.hex");
fixture!(in_gbrap_4f, "f28_in_gbrap_4f.hex");

// lut2 / tlut2
fixture!(lut2_default_yuv420p, "f28_lut2_default_yuv420p.hex");
fixture!(lut2_sum_yuv420p, "f28_lut2_sum_yuv420p.hex");
fixture!(lut2_expr_yuv420p, "f28_lut2_expr_yuv420p.hex");
fixture!(lut2_d8_yuv420p, "f28_lut2_d8_yuv420p.hex");
fixture!(lut2_default_gray, "f28_lut2_default_gray.hex");
fixture!(lut2_expr_gbrap, "f28_lut2_expr_gbrap.hex");
fixture!(lut2_default_yuv444p, "f28_lut2_default_yuv444p.hex");
fixture!(tlut2_expr_yuv420p, "f28_tlut2_expr_yuv420p.hex");
fixture!(tlut2_default_yuv420p, "f28_tlut2_default_yuv420p.hex");

// tpad
fixture!(in_rgb24_4f, "f28_in_rgb24_4f.hex");
fixture!(in_rgba_4f, "f28_in_rgba_4f.hex");
fixture!(in_yuva420p_4f, "f28_in_yuva420p_4f.hex");
fixture!(in_yuvj420p_4f, "f28_in_yuvj420p_4f.hex");
fixture!(tpad_start2_yuv420p, "f28_tpad_start2_yuv420p.hex");
fixture!(
    tpad_start2_stop3_red_yuv420p,
    "f28_tpad_start2_stop3_red_yuv420p.hex"
);
fixture!(
    tpad_start2_clone_yuv420p,
    "f28_tpad_start2_clone_yuv420p.hex"
);
fixture!(tpad_stop2_clone_yuv420p, "f28_tpad_stop2_clone_yuv420p.hex");
fixture!(
    tpad_start1_stop1_blue_rgb24,
    "f28_tpad_start1_stop1_blue_rgb24.hex"
);
fixture!(
    tpad_start1_stop1_white_gray,
    "f28_tpad_start1_stop1_white_gray.hex"
);
fixture!(tpad_duration_yuv420p, "f28_tpad_duration_yuv420p.hex");
fixture!(
    tpad_start1_stop1_red_yuvj420p,
    "f28_tpad_start1_stop1_red_yuvj420p.hex"
);
fixture!(
    tpad_start1_stop1_clone_yuv420p,
    "f28_tpad_start1_stop1_clone_yuv420p.hex"
);
fixture!(
    tpad_start1_stop1_halfred_rgba,
    "f28_tpad_start1_stop1_halfred_rgba.hex"
);
fixture!(
    tpad_start1_stop1_green_yuva420p,
    "f28_tpad_start1_stop1_green_yuva420p.hex"
);
fixture!(
    tpad_start1_stop1_hex_yuv420p,
    "f28_tpad_start1_stop1_hex_yuv420p.hex"
);
fixture!(tpad_start3_stop2_rgb24, "f28_tpad_start3_stop2_rgb24.hex");

// huesaturation
fixture!(in_bgr24_4f, "f28_in_bgr24_4f.hex");
fixture!(in_bgra_4f, "f28_in_bgra_4f.hex");
fixture!(in_abgr_4f, "f28_in_abgr_4f.hex");
fixture!(in_argb_4f, "f28_in_argb_4f.hex");
fixture!(in_0bgr_4f, "f28_in_0bgr_4f.hex");
fixture!(in_0rgb_4f, "f28_in_0rgb_4f.hex");
fixture!(in_rgb0_4f, "f28_in_rgb0_4f.hex");
fixture!(in_bgr0_4f, "f28_in_bgr0_4f.hex");
fixture!(hs_default_rgb24, "f28_hs_default_rgb24.hex");
fixture!(hs_hue90_rgb24, "f28_hs_hue90_rgb24.hex");
fixture!(hs_colors_rg_rgba, "f28_hs_colors_rg_rgba.hex");
fixture!(hs_strength100_bgra, "f28_hs_strength100_bgra.hex");
fixture!(hs_light45_argb, "f28_hs_light45_argb.hex");
fixture!(hs_hue30_0rgb, "f28_hs_hue-30_0rgb.hex");
fixture!(hs_sat05_bgr0, "f28_hs_sat-05_bgr0.hex");
fixture!(hs_int05_abgr, "f28_hs_int05_abgr.hex");
fixture!(hs_weights_rgb0, "f28_hs_weights_rgb0.hex");
fixture!(hs_hue180_bgr24, "f28_hs_hue180_bgr24.hex");
fixture!(hs_colors0_rgb24, "f28_hs_colors0_rgb24.hex");
fixture!(hs_xall_rgba, "f28_hs_xall_rgba.hex");
fixture!(hs_hue30_0bgr, "f28_hs_hue30_0bgr.hex");

// pp7
fixture!(in_yuv422p_4f, "f28_in_yuv422p_4f.hex");
fixture!(in_yuv411p_4f, "f28_in_yuv411p_4f.hex");
fixture!(in_yuv410p_4f, "f28_in_yuv410p_4f.hex");
fixture!(in_yuv440p_4f, "f28_in_yuv440p_4f.hex");
fixture!(in_gbrp_4f, "f28_in_gbrp_4f.hex");
fixture!(in_odd_yuv420p_4f, "f28_in_odd_yuv420p_4f.hex");
fixture!(pp7_qp1_yuv420p, "f28_pp7_qp1_yuv420p.hex");
fixture!(pp7_qp4hard_yuv420p, "f28_pp7_qp4hard_yuv420p.hex");
fixture!(pp7_qp8soft_yuv420p, "f28_pp7_qp8soft_yuv420p.hex");
fixture!(pp7_qp2_yuv444p, "f28_pp7_qp2_yuv444p.hex");
fixture!(pp7_qp5_yuv422p, "f28_pp7_qp5_yuv422p.hex");
fixture!(pp7_qp3_gray, "f28_pp7_qp3_gray.hex");
fixture!(pp7_qp2_gbrp, "f28_pp7_qp2_gbrp.hex");
fixture!(pp7_qp3_yuv410p, "f28_pp7_qp3_yuv410p.hex");
fixture!(pp7_qp2_yuv411p, "f28_pp7_qp2_yuv411p.hex");
fixture!(pp7_qp6_yuv440p, "f28_pp7_qp6_yuv440p.hex");
fixture!(pp7_qp2_odd_yuv420p, "f28_pp7_qp2_odd_yuv420p.hex");
fixture!(pp7_qp0_yuv420p, "f28_pp7_qp0_yuv420p.hex");

// vectorscope
fixture!(in_yuva444p_4f, "f28_in_yuva444p_4f.hex");
fixture!(vs_default_yuv420p, "f28_vs_default_yuv420p.hex");
fixture!(vs_color_yuv420p, "f28_vs_color_yuv420p.hex");
fixture!(vs_color2_yuv420p, "f28_vs_color2_yuv420p.hex");
fixture!(vs_color3_yuv420p, "f28_vs_color3_yuv420p.hex");
fixture!(vs_color4_yuv444p, "f28_vs_color4_yuv444p.hex");
fixture!(vs_color5_yuv444p, "f28_vs_color5_yuv444p.hex");
fixture!(vs_grat_green_yuv444p, "f28_vs_grat_green_yuv444p.hex");
fixture!(vs_grat_color_yuv444p, "f28_vs_grat_color_yuv444p.hex");
fixture!(vs_grat_invert_yuv444p, "f28_vs_grat_invert_yuv444p.hex");
fixture!(
    vs_grat_color_flags0_yuv444p,
    "f28_vs_grat_color_flags0_yuv444p.hex"
);
fixture!(vs_xy01_color_yuv444p, "f28_vs_xy01_color_yuv444p.hex");
fixture!(vs_default_gbrp, "f28_vs_default_gbrp.hex");
fixture!(vs_tint_yuv420p, "f28_vs_tint_yuv420p.hex");
fixture!(vs_opts_yuv420p, "f28_vs_opts_yuv420p.hex");
fixture!(vs_peak_yuv420p, "f28_vs_peak_yuv420p.hex");
fixture!(vs_peakinst_yuv420p, "f28_vs_peakinst_yuv420p.hex");
fixture!(vs_default_yuva444p, "f28_vs_default_yuva444p.hex");
fixture!(vs_cs601_color2_yuv420p, "f28_vs_cs601_color2_yuv420p.hex");
fixture!(
    vs_grat_green_op1_yuv444p,
    "f28_vs_grat_green_op1_yuv444p.hex"
);
fixture!(vs_color5_hthr_yuv420p, "f28_vs_color5_hthr_yuv420p.hex");
fixture!(vs_grat_color_yuva444p, "f28_vs_grat_color_yuva444p.hex");
fixture!(vs_color2_gbrp, "f28_vs_color2_gbrp.hex");
fixture!(vs_instant_yuv420p, "f28_vs_instant_yuv420p.hex");
fixture!(lut2_pos_yuv420p, "f28_lut2_pos_yuv420p.hex");
fixture!(tpad_pos_yuv420p, "f28_tpad_pos_yuv420p.hex");
fixture!(hs_pos_rgb24, "f28_hs_pos_rgb24.hex");
fixture!(pp7_pos_yuv420p, "f28_pp7_pos_yuv420p.hex");
fixture!(vs_pos_yuv444p, "f28_vs_pos_yuv444p.hex");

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
    run_video_n(flt, fmt, w, h, raw, usize::MAX)
}

/// Run 1:1 filters over the first `nframes` frames of the stream.
fn run_video_n<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    nframes: usize,
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for fr in tagged_frames(fmt, w, h, raw, &link)
        .into_iter()
        .take(nframes)
    {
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

/// Run a two-input filter over matching-length rawvideo streams.
fn run_video2(
    flt: &mut Lut2Filter,
    xfmt: i32,
    yfmt: i32,
    w: i32,
    h: i32,
    xraw: &[u8],
    yraw: &[u8],
) -> Vec<u8> {
    let xlink = link_for(xfmt, w, h);
    let ylink = link_for(yfmt, w, h);
    flt.configure_pair(&xlink, &ylink).expect("configure_pair");
    let xs = tagged_frames(xfmt, w, h, xraw, &xlink);
    let ys = tagged_frames(yfmt, w, h, yraw, &ylink);
    assert_eq!(xs.len(), ys.len());
    let mut bytes = Vec::new();
    for (x, y) in xs.into_iter().zip(ys) {
        let o = flt.merge_frames(&x, &y).expect("merge_frames");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

// ------------------------------------------------------------------ tests

#[test]
fn option_ranges_and_defaults() {
    let l = Lut2Filter::parse("").expect("lut2");
    assert_eq!(l.odepth, 0);
    assert_eq!(
        l.comp_expr_str,
        [
            "x".to_string(),
            "x".to_string(),
            "x".to_string(),
            "x".to_string()
        ]
    );
    assert_eq!(Lut2Filter::parse("c0=y:d=8").unwrap().odepth, 8);
    assert!(Lut2Filter::parse("d=17").is_err());
    assert!(Lut2Filter::parse("d=-1").is_err());
    assert!(Lut2Filter::parse("d=11").is_err());
    assert!(Lut2Filter::parse("bogus=1").is_err());
    let t = Lut2Filter::parse_tlut2("c0=x-y").expect("tlut2");
    assert!(t.tlut2);
    assert!(Lut2Filter::parse_tlut2("d=8").is_err());

    // tpad
    let p = TPadFilter::parse("").expect("tpad");
    assert_eq!(
        (p.pad_start, p.pad_stop, p.start_mode, p.stop_mode),
        (0, 0, 0, 0)
    );
    assert_eq!((p.start_duration, p.stop_duration), (0, 0));
    assert_eq!(p.rgba_color, [0, 0, 0, 255]);
    assert_eq!(p.frame_rate, AVRational::new(25, 1));
    let p = TPadFilter::parse("start=3:stop=-1:start_mode=clone:stop_mode=clone:color=red")
        .expect("tpad opts");
    assert_eq!(
        (p.pad_start, p.pad_stop, p.start_mode, p.stop_mode),
        (3, -1, 1, 1)
    );
    assert_eq!(p.rgba_color, [255, 0, 0, 255]);
    assert_eq!(
        TPadFilter::parse("color=red@0.5").unwrap().rgba_color,
        [255, 0, 0, 127]
    );
    assert_eq!(
        TPadFilter::parse("start_duration=1.5")
            .unwrap()
            .start_duration,
        1_500_000
    );
    assert!(TPadFilter::parse("start=-1").is_err());
    assert!(TPadFilter::parse("stop=-2").is_err());
    assert!(TPadFilter::parse("start_mode=2").is_err());
    assert!(TPadFilter::parse("color=bogus").is_err());
    assert!(TPadFilter::parse("bogus=1").is_err());

    // huesaturation
    let h = HueSaturationFilter::parse("").expect("huesaturation");
    assert_eq!(
        (h.hue, h.saturation, h.intensity, h.strength),
        (0.0, 0.0, 0.0, 1.0)
    );
    assert_eq!((h.rlw, h.glw, h.blw), (0.333, 0.334, 0.333));
    assert_eq!((h.colors, h.lightness), (0x3F, 0));
    assert_eq!(HueSaturationFilter::parse("colors=none").unwrap().colors, 0);
    assert_eq!(HueSaturationFilter::parse("colors=r+g").unwrap().colors, 5);
    assert_eq!(HueSaturationFilter::parse("colors=all").unwrap().colors, -1);
    assert_eq!(
        HueSaturationFilter::parse("colors=+b").unwrap().colors,
        0x3F | 16
    );
    assert_eq!(
        HueSaturationFilter::parse("colors=-y").unwrap().colors,
        0x3F & !2
    );
    assert_eq!(
        HueSaturationFilter::parse("hue=90:strength=99")
            .unwrap()
            .hue,
        90.0
    );
    assert!(HueSaturationFilter::parse("hue=181").is_err());
    assert!(HueSaturationFilter::parse("saturation=-1.5").is_err());
    assert!(HueSaturationFilter::parse("strength=101").is_err());
    assert!(HueSaturationFilter::parse("lightness=2").is_err());

    // pp7
    let p = PP7Filter::parse("").expect("pp7");
    assert_eq!((p.qp, p.mode), (0, 2));
    assert_eq!(PP7Filter::parse("mode=hard").unwrap().mode, 0);
    assert_eq!(PP7Filter::parse("mode=soft").unwrap().mode, 1);
    assert_eq!(PP7Filter::parse("qp=64").unwrap().qp, 64);
    assert!(PP7Filter::parse("qp=65").is_err());
    assert!(PP7Filter::parse("mode=medium2").is_err());

    // vectorscope
    let v = VectorscopeFilter::parse("").expect("vectorscope");
    assert_eq!((v.mode, v.x, v.y), (0, 1, 2));
    assert_eq!((v.fintensity, v.opacity, v.bgopacity), (0.004, 0.75, 0.3));
    assert_eq!(
        (v.envelope, v.graticule, v.flags, v.colorspace),
        (0, 0, 4, 0)
    );
    assert_eq!((v.lthreshold, v.hthreshold), (0.0, 1.0));
    assert_eq!(v.ftint, [0.0, 0.0]);
    let v = VectorscopeFilter::parse(
        "m=color5:x=0:y=1:e=peak:g=invert:f=white+black:o=1:b=0:l=0.1:h=0.9:c=709:t0=-1:t1=1",
    )
    .expect("vectorscope opts");
    assert_eq!((v.mode, v.x, v.y, v.envelope, v.graticule), (5, 0, 1, 2, 3));
    assert_eq!((v.flags, v.colorspace), (3, 2));
    assert_eq!((v.opacity, v.bgopacity), (1.0, 0.0));
    assert_eq!((v.lthreshold, v.hthreshold), (0.1, 0.9));
    assert_eq!(v.ftint, [-1.0, 1.0]);
    assert!(VectorscopeFilter::parse("mode=6").is_err());
    assert!(VectorscopeFilter::parse("x=3").is_err());
    assert!(VectorscopeFilter::parse("intensity=1.5").is_err());
    assert!(VectorscopeFilter::parse("flags=1.5").is_err());
    assert!(VectorscopeFilter::parse("tint0=-2").is_err());
    assert!(VectorscopeFilter::parse("bogus=1").is_err());
}

#[test]
fn configure_errors() {
    // lut2: only 8-bit output depths are ported.
    let mut f = Lut2Filter::parse("d=10").expect("lut2");
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    assert!(f.configure_pair(&link, &link).is_err());
    // lut2 without `d`: the two inputs must have the same pixel format.
    let mut f = Lut2Filter::parse("").expect("lut2");
    let y = link_for(AV_PIX_FMT_YUVJ420P, 32, 24);
    assert!(f.configure_pair(&link, &y).is_err());
    // ... but `d` lifts that restriction (same geometry still required).
    let mut f = Lut2Filter::parse("d=8").expect("lut2");
    assert!(f.configure_pair(&link, &y).is_ok());

    // pp7 rejects non-listed formats.
    let mut f = PP7Filter::parse("qp=1").expect("pp7");
    let rgb = link_for(AV_PIX_FMT_RGB24, 32, 24);
    assert!(f.configure(&rgb).is_err());

    // huesaturation rejects YUV formats.
    let mut f = HueSaturationFilter::parse("").expect("hs");
    assert!(f.configure(&link).is_err());

    // vectorscope threshold ordering and format restrictions.
    let mut f = VectorscopeFilter::parse("lthreshold=1:hthreshold=0").expect("vs");
    assert!(f.configure(&link).is_err());
    let mut f = VectorscopeFilter::parse("").expect("vs");
    let gray = link_for(AV_PIX_FMT_GRAY8, 32, 24);
    assert!(f.configure(&gray).is_err());
    let mut f = VectorscopeFilter::parse("").expect("vs");
    assert!(f.configure(&link).is_ok());
}

#[test]
fn oracle_lut2() {
    for (args, xfmt, yfmt, xraw, yraw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            in2_yuv420p_4f(),
            lut2_default_yuv420p(),
            "lut2 default",
        ),
        (
            "c0=x+y",
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            in2_yuv420p_4f(),
            lut2_sum_yuv420p(),
            "lut2 sum",
        ),
        (
            "c0=255-x:c1=y:c2=x-y",
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            in2_yuv420p_4f(),
            lut2_expr_yuv420p(),
            "lut2 expr",
        ),
        (
            "d=8:c0=x*2",
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_YUVJ420P,
            in_yuv420p_4f(),
            in2_yuv420p_4f(),
            lut2_d8_yuv420p(),
            "lut2 d=8",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            in_gray_4f(),
            lut2_default_gray(),
            "lut2 gray",
        ),
        (
            "c0=x/2:c3=y",
            AV_PIX_FMT_GBRAP,
            AV_PIX_FMT_GBRAP,
            in_gbrap_4f(),
            in_gbrap_4f(),
            lut2_expr_gbrap(),
            "lut2 gbrap",
        ),
        (
            "",
            AV_PIX_FMT_YUV444P,
            AV_PIX_FMT_YUV444P,
            in_yuv444p_4f(),
            in_yuv444p_4f(),
            lut2_default_yuv444p(),
            "lut2 yuv444p",
        ),
        (
            "255-x",
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            in2_yuv420p_4f(),
            lut2_pos_yuv420p(),
            "lut2 positional",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = Lut2Filter::parse(args).expect("parse lut2");
        let got = run_video2(f.as_mut(), xfmt, yfmt, 32, 24, &xraw, &yraw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_tlut2() {
    for (args, want, name) in [
        ("", tlut2_default_yuv420p(), "tlut2 default"),
        ("c0=x:c1=x-y", tlut2_expr_yuv420p(), "tlut2 expr"),
    ] {
        eprintln!("case: {name}");
        let mut f = Lut2Filter::parse_tlut2(args).expect("parse tlut2");
        let got = run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f());
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_huesaturation() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            hs_default_rgb24(),
            "hs default rgb24",
        ),
        (
            "hue=90:saturation=0.5:intensity=0.2",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            hs_hue90_rgb24(),
            "hs hue90 rgb24",
        ),
        (
            "colors=r+g",
            AV_PIX_FMT_RGBA,
            in_rgba_4f(),
            hs_colors_rg_rgba(),
            "hs colors r+g rgba",
        ),
        (
            "strength=100",
            AV_PIX_FMT_BGRA,
            in_bgra_4f(),
            hs_strength100_bgra(),
            "hs strength100 bgra",
        ),
        (
            "hue=45:lightness=1",
            AV_PIX_FMT_ARGB,
            in_argb_4f(),
            hs_light45_argb(),
            "hs lightness argb",
        ),
        (
            "hue=-30",
            AV_PIX_FMT_0RGB,
            in_0rgb_4f(),
            hs_hue30_0rgb(),
            "hs hue-30 0rgb",
        ),
        (
            "saturation=-0.5",
            AV_PIX_FMT_BGR0,
            in_bgr0_4f(),
            hs_sat05_bgr0(),
            "hs sat-0.5 bgr0",
        ),
        (
            "intensity=0.5",
            AV_PIX_FMT_ABGR,
            in_abgr_4f(),
            hs_int05_abgr(),
            "hs intensity abgr",
        ),
        (
            "rw=0.5:gw=0.2:bw=0.3:hue=120",
            AV_PIX_FMT_RGB0,
            in_rgb0_4f(),
            hs_weights_rgb0(),
            "hs weights rgb0",
        ),
        (
            "hue=180:saturation=1:strength=50",
            AV_PIX_FMT_BGR24,
            in_bgr24_4f(),
            hs_hue180_bgr24(),
            "hs hue180 bgr24",
        ),
        (
            "colors=none",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            hs_colors0_rgb24(),
            "hs colors none",
        ),
        (
            "hue=90:strength=99",
            AV_PIX_FMT_RGBA,
            in_rgba_4f(),
            hs_xall_rgba(),
            "hs xall rgba",
        ),
        (
            "hue=30",
            AV_PIX_FMT_0BGR,
            in_0bgr_4f(),
            hs_hue30_0bgr(),
            "hs hue30 0bgr",
        ),
        (
            "30:0.5:0.2:r+g:50:0.5:0.2:0.3:1",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            hs_pos_rgb24(),
            "hs positional",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = HueSaturationFilter::parse(args).expect("parse huesaturation");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_pp7() {
    for (args, fmt, raw, want, name) in [
        (
            "qp=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pp7_qp1_yuv420p(),
            "pp7 qp1",
        ),
        (
            "qp=4:mode=hard",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pp7_qp4hard_yuv420p(),
            "pp7 qp4 hard",
        ),
        (
            "qp=8:mode=soft",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pp7_qp8soft_yuv420p(),
            "pp7 qp8 soft",
        ),
        (
            "qp=2",
            AV_PIX_FMT_YUV444P,
            in_yuv444p_4f(),
            pp7_qp2_yuv444p(),
            "pp7 yuv444p",
        ),
        (
            "qp=5",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_4f(),
            pp7_qp5_yuv422p(),
            "pp7 yuv422p",
        ),
        (
            "qp=3",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            pp7_qp3_gray(),
            "pp7 gray",
        ),
        (
            "qp=2",
            AV_PIX_FMT_GBRP,
            in_gbrp_4f(),
            pp7_qp2_gbrp(),
            "pp7 gbrp",
        ),
        (
            "qp=3",
            AV_PIX_FMT_YUV410P,
            in_yuv410p_4f(),
            pp7_qp3_yuv410p(),
            "pp7 yuv410p",
        ),
        (
            "qp=2",
            AV_PIX_FMT_YUV411P,
            in_yuv411p_4f(),
            pp7_qp2_yuv411p(),
            "pp7 yuv411p",
        ),
        (
            "qp=6",
            AV_PIX_FMT_YUV440P,
            in_yuv440p_4f(),
            pp7_qp6_yuv440p(),
            "pp7 yuv440p",
        ),
        (
            "qp=2",
            AV_PIX_FMT_YUV420P,
            in_odd_yuv420p_4f(),
            pp7_qp2_odd_yuv420p(),
            "pp7 odd",
        ),
        (
            "qp=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pp7_qp0_yuv420p(),
            "pp7 qp0",
        ),
        (
            "4:hard",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            pp7_pos_yuv420p(),
            "pp7 positional",
        ),
    ] {
        eprintln!("case: {name}");
        let (w, h) = if name == "pp7 odd" {
            (30, 20)
        } else {
            (32, 24)
        };
        let mut f = PP7Filter::parse(args).expect("parse pp7");
        let got = run_video(f.as_mut(), fmt, w, h, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_vectorscope() {
    for (args, fmt, nframes, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_default_yuv420p(),
            "vs default",
        ),
        (
            "mode=color",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_color_yuv420p(),
            "vs color",
        ),
        (
            "mode=color2",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_color2_yuv420p(),
            "vs color2",
        ),
        (
            "mode=color3",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_color3_yuv420p(),
            "vs color3",
        ),
        (
            "mode=color4",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_color4_yuv444p(),
            "vs color4",
        ),
        (
            "mode=color5",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_color5_yuv444p(),
            "vs color5",
        ),
        (
            "graticule=green",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_grat_green_yuv444p(),
            "vs graticule green",
        ),
        (
            "graticule=color",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_grat_color_yuv444p(),
            "vs graticule color",
        ),
        (
            "graticule=invert",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_grat_invert_yuv444p(),
            "vs graticule invert",
        ),
        (
            "graticule=color:flags=0",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_grat_color_flags0_yuv444p(),
            "vs graticule color flags0",
        ),
        (
            "x=0:y=1:mode=color",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_xy01_color_yuv444p(),
            "vs x0 y1",
        ),
        (
            "",
            AV_PIX_FMT_GBRP,
            1,
            in_gbrp_4f(),
            vs_default_gbrp(),
            "vs default gbrp",
        ),
        (
            "mode=tint:tint0=0.5:tint1=-0.5",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_tint_yuv420p(),
            "vs tint",
        ),
        (
            "mode=color:intensity=0.5:bgopacity=0:lthreshold=0.2:hthreshold=0.8",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_opts_yuv420p(),
            "vs opts",
        ),
        (
            "envelope=peak",
            AV_PIX_FMT_YUV420P,
            3,
            in_yuv420p_4f(),
            vs_peak_yuv420p(),
            "vs peak",
        ),
        (
            "envelope=peak+instant",
            AV_PIX_FMT_YUV420P,
            3,
            in_yuv420p_4f(),
            vs_peakinst_yuv420p(),
            "vs peak+instant",
        ),
        (
            "",
            AV_PIX_FMT_YUVA444P,
            1,
            in_yuva444p_4f(),
            vs_default_yuva444p(),
            "vs default yuva444p",
        ),
        (
            "colorspace=601:mode=color2",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_cs601_color2_yuv420p(),
            "vs cs601 color2",
        ),
        (
            "graticule=green:opacity=1",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_grat_green_op1_yuv444p(),
            "vs graticule green opacity1",
        ),
        (
            "mode=color5:hthreshold=0.5",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_color5_hthr_yuv420p(),
            "vs color5 hthr",
        ),
        (
            "graticule=color",
            AV_PIX_FMT_YUVA444P,
            1,
            in_yuva444p_4f(),
            vs_grat_color_yuva444p(),
            "vs graticule color yuva444p",
        ),
        (
            "mode=color2",
            AV_PIX_FMT_GBRP,
            1,
            in_gbrp_4f(),
            vs_color2_gbrp(),
            "vs color2 gbrp",
        ),
        (
            "envelope=instant",
            AV_PIX_FMT_YUV420P,
            1,
            in_yuv420p_4f(),
            vs_instant_yuv420p(),
            "vs instant",
        ),
        (
            "color:0:1:0.5:peak:invert:1:0:0:0.5:1:709:0.5:-0.5",
            AV_PIX_FMT_YUV444P,
            1,
            in_yuv444p_4f(),
            vs_pos_yuv444p(),
            "vs positional",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = VectorscopeFilter::parse(args).expect("parse vectorscope");
        let got = run_video_n(f.as_mut(), fmt, 32, 24, &raw, nframes);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_tpad() {
    for (args, fmt, raw, want, name) in [
        (
            "start=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_start2_yuv420p(),
            "tpad start2",
        ),
        (
            "start=2:stop=3:color=red",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_start2_stop3_red_yuv420p(),
            "tpad start2 stop3 red",
        ),
        (
            "start=2:start_mode=clone",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_start2_clone_yuv420p(),
            "tpad start2 clone",
        ),
        (
            "stop=2:stop_mode=clone",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_stop2_clone_yuv420p(),
            "tpad stop2 clone",
        ),
        (
            "start=1:stop=1:color=blue",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            tpad_start1_stop1_blue_rgb24(),
            "tpad rgb24 blue",
        ),
        (
            "start=1:stop=1:color=white",
            AV_PIX_FMT_GRAY8,
            in_gray_4f(),
            tpad_start1_stop1_white_gray(),
            "tpad gray white",
        ),
        (
            "start_duration=2:stop_duration=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_duration_yuv420p(),
            "tpad duration",
        ),
        (
            "start=1:stop=1:color=red",
            AV_PIX_FMT_YUVJ420P,
            in_yuvj420p_4f(),
            tpad_start1_stop1_red_yuvj420p(),
            "tpad yuvj420p red",
        ),
        (
            "start=1:stop=1:start_mode=clone:stop_mode=clone",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_start1_stop1_clone_yuv420p(),
            "tpad clone both",
        ),
        (
            "start=1:stop=1:color=red@0.5",
            AV_PIX_FMT_RGBA,
            in_rgba_4f(),
            tpad_start1_stop1_halfred_rgba(),
            "tpad rgba half red",
        ),
        (
            "start=1:stop=1:color=green",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            tpad_start1_stop1_green_yuva420p(),
            "tpad yuva green",
        ),
        (
            "start=1:stop=1:color=0x123456",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_start1_stop1_hex_yuv420p(),
            "tpad hex color",
        ),
        (
            "2:3:clone:clone",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_4f(),
            tpad_pos_yuv420p(),
            "tpad positional",
        ),
        (
            "start=3:stop=2",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            tpad_start3_stop2_rgb24(),
            "tpad start3 stop2 rgb24",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = TPadFilter::parse(args).expect("parse tpad");
        f.frame_rate = AVRational::new(1, 1);
        // The rawvideo path tags gray frames as full range (AVCOL_RANGE_JPEG);
        // the filter reads the range from its link.
        if fmt == AV_PIX_FMT_GRAY8 {
            f.color_range = 2;
        }
        let got = run_stream_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}
