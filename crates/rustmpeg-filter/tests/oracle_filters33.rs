//! Oracle differential for the filters33 filters (geq, fps, decimate,
//! backgroundkey, setparams/setrange/setfield).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w89_filters33` from pinned
//! rawvideo inputs at 32x24 (16x12 for the fps cases), rate 5, every run
//! with `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo` (setparams runs use a null output and `showinfo`).
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Every pixel-filter case is a byte-exact comparison of the full rawvideo
//! output stream. The metadata-only cases (setparams/setrange/setfield) are
//! compared field by field against `showinfo` oracle lines, and the fps /
//! decimate cases additionally compare the C debug-log event text.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v N -pix_fmt F -f rawvideo`.

use rustmpeg_filter::filters15::{run_stream, StreamFilter};
use rustmpeg_filter::filters33::{
    BackgroundKeyFilter, DecimateFilter, FpsFilter, GeqFilter, SetParamsFilter, SetParamsKind,
    BACKGROUNDKEY_FORMATS8, DECIMATE_FORMATS8, GEQ_RGB_FORMATS8, GEQ_YUV_FORMATS8,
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

macro_rules! text_fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> String {
            String::from_utf8(unhex(include_str!(concat!("fixtures/", $file)))).expect("utf8")
        }
    };
}

// inputs
fixture!(in_yuv420p_2f, "f33_in_yuv420p_2f.hex");
fixture!(in_yuv420p_6f, "f33_in_yuv420p_6f.hex");
fixture!(in_yuv420p_12f, "f33_in_yuv420p_12f.hex");
fixture!(in_yuv420p_small_12f, "f33_in_yuv420p_small_12f.hex");
fixture!(in_yuva420p_2f, "f33_in_yuva420p_2f.hex");
fixture!(in_yuva420p_6f, "f33_in_yuva420p_6f.hex");
fixture!(in_gbrp_2f, "f33_in_gbrp_2f.hex");
fixture!(in_gray_2f, "f33_in_gray_2f.hex");
fixture!(in_gray_6f, "f33_in_gray_6f.hex");
fixture!(in_yuv410p_2f, "f33_in_yuv410p_2f.hex");
fixture!(in_yuv444p_6f, "f33_in_yuv444p_6f.hex");
fixture!(in_yuvj420p_6f, "f33_in_yuvj420p_6f.hex");
fixture!(in_gbrap_6f, "f33_in_gbrap_6f.hex");
fixture!(in_yuva422p_6f, "f33_in_yuva422p_6f.hex");
fixture!(in_yuva444p_6f, "f33_in_yuva444p_6f.hex");
fixture!(in_rgb24_2f, "f33_in_rgb24_2f.hex");
fixture!(in_gbrap_2f, "f33_in_gbrap_2f.hex");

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

/// Run a 1:1 filter with an explicit input time base.
fn run_video_tb<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    tb: AVRational,
    raw: &[u8],
) -> Vec<u8> {
    let mut link = link_for(fmt, w, h);
    link.time_base = tb;
    flt.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for fr in tagged_frames(fmt, w, h, raw, &link) {
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

// ------------------------------------------------------------------ tests

// ==================================================================== geq

fixture!(geq_lum_x, "f33_geq_lum_x.hex");
fixture!(geq_cb_cr, "f33_geq_cb_cr.hex");
fixture!(geq_nearest_clip, "f33_geq_nearest_clip.hex");
fixture!(geq_bilinear_clip, "f33_geq_bilinear_clip.hex");
fixture!(geq_wh_sw_sh, "f33_geq_wh_sw_sh.hex");
fixture!(geq_n_t, "f33_geq_n_t.hex");
fixture!(geq_p_fn, "f33_geq_p_fn.hex");
fixture!(geq_sum, "f33_geq_sum.hex");
fixture!(geq_sum_diff, "f33_geq_sum_diff.hex");
fixture!(geq_sum_neg, "f33_geq_sum_neg.hex");
fixture!(geq_clip_conv, "f33_geq_clip_conv.hex");
fixture!(geq_trunc, "f33_geq_trunc.hex");
fixture!(geq_rgb, "f33_geq_rgb.hex");
fixture!(geq_rgb_self, "f33_geq_rgb_self.hex");
fixture!(geq_rgb_sum, "f33_geq_rgb_sum.hex");
fixture!(geq_alpha, "f33_geq_alpha.hex");
fixture!(geq_alpha_sum, "f33_geq_alpha_sum.hex");
fixture!(geq_alpha_default, "f33_geq_alpha_default.hex");
fixture!(geq_gray, "f33_geq_gray.hex");
fixture!(geq_yuv410p, "f33_geq_yuv410p.hex");
fixture!(geq_pos, "f33_geq_pos.hex");
fixture!(geq_gbrap_alpha, "f33_geq_gbrap_alpha.hex");

#[test]
fn geq_options() {
    assert!(GeqFilter::parse("").is_err());
    // A luminance or RGB expression is mandatory.
    assert!(GeqFilter::parse("interpolation=0").is_err());
    // Either YCbCr or RGB, not both.
    assert!(GeqFilter::parse("lum='X':red_expr='Y'").is_err());
    let f = GeqFilter::parse("lum='X'").expect("geq");
    assert_eq!(f.expression(0), Some("X"));
    // Chroma falls back on luma.
    assert_eq!(f.expression(1), Some("X"));
    assert_eq!(f.expression(2), Some("X"));
    // bps is 0 at init time (config_props runs later): alpha defaults to 0.
    assert_eq!(f.expression(3), Some("0"));
    assert!(!f.needs_sum(0));
    let f = GeqFilter::parse("lum='lumsum(X,Y)'").unwrap();
    assert!(f.needs_sum(0));
    let f = GeqFilter::parse("lum='X':cb='Y'").unwrap();
    assert_eq!(f.expression(1), Some("Y"));
    assert_eq!(f.expression(2), Some("Y"));
    let f = GeqFilter::parse("lum='X':cr='H'").unwrap();
    assert_eq!(f.expression(1), Some("H"));
    let f = GeqFilter::parse("r='X':g='Y':b='128'").unwrap();
    assert!(f.is_rgb);
    assert_eq!(f.expression(4), Some("Y"));
    assert_eq!(f.expression(5), Some("128"));
    assert_eq!(f.expression(6), Some("X"));
    // Aliases and named interpolation constants.
    assert_eq!(
        GeqFilter::parse("lum='X':i=nearest").unwrap().interpolation,
        0
    );
    assert_eq!(GeqFilter::parse("lum='X':i=n").unwrap().interpolation, 0);
    assert_eq!(
        GeqFilter::parse("lum='X':interpolation=b")
            .unwrap()
            .interpolation,
        1
    );
    assert!(GeqFilter::parse("lum='X':interpolation=2").is_err());
    assert!(GeqFilter::parse("lum='X':interpolation=-1").is_err());
    assert!(GeqFilter::parse("bogus=1").is_err());
    // Positional shorthand: lum cb cr alpha red green blue interpolation.
    let f = GeqFilter::parse("X:Y:H").unwrap();
    assert_eq!(f.expression(0), Some("X"));
    assert_eq!(f.expression(1), Some("Y"));
    assert_eq!(f.expression(2), Some("H"));
    let f = GeqFilter::parse("X::H").unwrap();
    assert_eq!(f.expression(2), Some("H"));
    assert_eq!(f.interpolation, 1);
    assert!(GeqFilter::parse("X:Y:H:0:0:0:0").is_err());
    // Invalid expression syntax.
    assert!(GeqFilter::parse("lum='X+'").is_err());
    assert!(GeqFilter::parse("lum='nosuch(X)'").is_err());
}

#[test]
fn geq_formats() {
    for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
        let Some(d) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let is8 = d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0;
        let mut yuv = GeqFilter::parse("lum='X'").unwrap();
        assert_eq!(
            yuv.configure(&link_for(fmt, 32, 24)).is_ok(),
            GEQ_YUV_FORMATS8.contains(&d.name) && is8,
            "geq yuv {}",
            d.name
        );
        let mut rgb = GeqFilter::parse("r='X':g='Y':b='128'").unwrap();
        assert_eq!(
            rgb.configure(&link_for(fmt, 32, 24)).is_ok(),
            GEQ_RGB_FORMATS8.contains(&d.name) && is8,
            "geq rgb {}",
            d.name
        );
    }
}

#[test]
fn oracle_geq() {
    // (args, format, w, h, input, expected)
    let cases: &[(&str, i32, i32, i32, Vec<u8>, Vec<u8>)] = &[
        (
            "lum='X'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_lum_x(),
        ),
        (
            "lum='Y*2':cb='X':cr='255-X'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_cb_cr(),
        ),
        (
            "lum='lum(X-1.4,Y+0.6)':interpolation=nearest",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_nearest_clip(),
        ),
        (
            "lum='lum(X-1.4,Y+0.6)':interpolation=bilinear",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_bilinear_clip(),
        ),
        (
            "lum='W+H':cb='SW*100':cr='SH*100'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_wh_sw_sh(),
        ),
        (
            "lum='N*10+T'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_n_t(),
        ),
        (
            "lum='p(X,Y)':cb='p(X*2,Y*2)'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_p_fn(),
        ),
        (
            "lum='lumsum(X,Y)'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_sum(),
        ),
        (
            "lum='lumsum(X,Y)-lumsum(X-4,Y-4)'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_sum_diff(),
        ),
        (
            "lum='lumsum(-3,-5)+lumsum(W+4,H+4)'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_sum_neg(),
        ),
        (
            "lum='-5':cb='300.7':cr='1e10'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_clip_conv(),
        ),
        (
            "lum='128.9':cb='-1.5'",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_trunc(),
        ),
        (
            "r='X':g='Y':b='128'",
            AV_PIX_FMT_GBRP,
            32,
            24,
            in_gbrp_2f(),
            geq_rgb(),
        ),
        (
            "r='r(X,Y)+g(X,Y)+b(X,Y)':g='0':b='0'",
            AV_PIX_FMT_GBRP,
            32,
            24,
            in_gbrp_2f(),
            geq_rgb_self(),
        ),
        (
            "r='rsum(X,Y)':g='gsum(0,0)'",
            AV_PIX_FMT_GBRP,
            32,
            24,
            in_gbrp_2f(),
            geq_rgb_sum(),
        ),
        (
            "lum='X'",
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            in_yuva420p_2f(),
            geq_alpha_default(),
        ),
        (
            "lum='X':a='255-Y'",
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            in_yuva420p_2f(),
            geq_alpha(),
        ),
        (
            "lum='lumsum(X,Y)':a='alphasum(X,Y)'",
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            in_yuva420p_2f(),
            geq_alpha_sum(),
        ),
        (
            "lum='X*2'",
            AV_PIX_FMT_GRAY8,
            32,
            24,
            in_gray_2f(),
            geq_gray(),
        ),
        (
            "lum='X'",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p_2f(),
            geq_yuv410p(),
        ),
        (
            "X:255-Y:128",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            geq_pos(),
        ),
        (
            "r='X':g='Y':b='128':a='255-X'",
            AV_PIX_FMT_GBRAP,
            32,
            24,
            in_gbrap_2f(),
            geq_gbrap_alpha(),
        ),
    ];
    for (i, (args, fmt, w, h, input, want)) in cases.iter().enumerate() {
        let mut f = GeqFilter::parse(args).expect("parse");
        let got = run_video_tb(&mut *f, *fmt, *w, *h, AVRational::new(1, 5), input);
        assert_bytes_eq(&format!("geq case {i} ({args})"), &got, want);
    }
}

// ========================================================== backgroundkey

fixture!(bgk_default, "f33_bgk_default.hex");
fixture!(bgk_sim05, "f33_bgk_sim05.hex");
fixture!(bgk_sim0, "f33_bgk_sim0.hex");
fixture!(bgk_blend05, "f33_bgk_blend05.hex");
fixture!(bgk_blend_sim, "f33_bgk_blend_sim.hex");
fixture!(bgk_thr0, "f33_bgk_thr0.hex");
fixture!(bgk_thr1, "f33_bgk_thr1.hex");
fixture!(bgk_gbrap, "f33_bgk_gbrap.hex");
fixture!(bgk_yuva422p, "f33_bgk_yuva422p.hex");
fixture!(bgk_yuva444p, "f33_bgk_yuva444p.hex");

#[test]
fn backgroundkey_options() {
    let f = BackgroundKeyFilter::parse("").expect("backgroundkey");
    assert_eq!((f.threshold, f.similarity, f.blend), (0.08, 0.1, 0.0));
    let f = BackgroundKeyFilter::parse("0.5:0.25:0.125").unwrap();
    assert_eq!((f.threshold, f.similarity, f.blend), (0.5, 0.25, 0.125));
    let f = BackgroundKeyFilter::parse("similarity=1:blend=1:threshold=0").unwrap();
    assert_eq!((f.threshold, f.similarity, f.blend), (0.0, 1.0, 1.0));
    assert!(BackgroundKeyFilter::parse("threshold=1.1").is_err());
    assert!(BackgroundKeyFilter::parse("similarity=-0.1").is_err());
    assert!(BackgroundKeyFilter::parse("blend=2").is_err());
    assert!(BackgroundKeyFilter::parse("bogus=1").is_err());
}

#[test]
fn backgroundkey_formats() {
    for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
        let Some(d) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let is8 = d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0;
        let mut f = BackgroundKeyFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&link_for(fmt, 32, 24)).is_ok(),
            BACKGROUNDKEY_FORMATS8.contains(&d.name) && is8,
            "backgroundkey {}",
            d.name
        );
    }
}

#[test]
fn oracle_backgroundkey() {
    // (args, format, input, expected)
    let cases: &[(&str, i32, Vec<u8>, Vec<u8>)] = &[
        ("", AV_PIX_FMT_YUVA420P, in_yuva420p_6f(), bgk_default()),
        (
            "similarity=0.5",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            bgk_sim05(),
        ),
        (
            "similarity=0",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            bgk_sim0(),
        ),
        (
            "blend=0.5",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            bgk_blend05(),
        ),
        (
            "blend=0.5:similarity=0.2",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            bgk_blend_sim(),
        ),
        (
            "threshold=0",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            bgk_thr0(),
        ),
        (
            "threshold=1",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            bgk_thr1(),
        ),
        ("", AV_PIX_FMT_GBRAP, in_gbrap_6f(), bgk_gbrap()),
        ("", AV_PIX_FMT_YUVA422P, in_yuva422p_6f(), bgk_yuva422p()),
        (
            "blend=0.25",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p_6f(),
            bgk_yuva444p(),
        ),
    ];
    for (i, (args, fmt, input, want)) in cases.iter().enumerate() {
        let mut f = BackgroundKeyFilter::parse(args).expect("parse");
        let got = run_video_tb(&mut *f, *fmt, 32, 24, AVRational::new(1, 5), input);
        assert_bytes_eq(&format!("backgroundkey case {i} ({args})"), &got, want);
    }
}

// ============================================================== setparams

text_fixture!(sp_default, "f33_sp_default.hex");
text_fixture!(sp_tff, "f33_sp_tff.hex");
text_fixture!(sp_bff, "f33_sp_bff.hex");
text_fixture!(sp_prog_after_tff, "f33_sp_prog_after_tff.hex");
text_fixture!(sp_full, "f33_sp_full.hex");
text_fixture!(sp_limited, "f33_sp_limited.hex");
text_fixture!(sp_numeric, "f33_sp_numeric.hex");
text_fixture!(sp_setrange_pc, "f33_sp_setrange_pc.hex");
text_fixture!(sp_setrange_tv, "f33_sp_setrange_tv.hex");
text_fixture!(sp_setfield_tff, "f33_sp_setfield_tff.hex");
text_fixture!(sp_setfield_bff, "f33_sp_setfield_bff.hex");
text_fixture!(sp_setfield_prog, "f33_sp_setfield_prog.hex");
text_fixture!(sp_setfield_auto, "f33_sp_setfield_auto.hex");
text_fixture!(sp_alpha, "f33_sp_alpha.hex");

// libavutil/pixdesc.c name tables (the strings showinfo logs).
fn chroma_location_name(v: i32) -> &'static str {
    match v {
        1 => "left",
        2 => "center",
        3 => "topleft",
        4 => "top",
        5 => "bottomleft",
        6 => "bottom",
        _ => "unspecified",
    }
}

fn color_range_name(v: i32) -> &'static str {
    match v {
        1 => "tv",
        2 => "pc",
        _ => "unknown",
    }
}

fn color_space_name(v: i32) -> &'static str {
    match v {
        0 => "gbr",
        1 => "bt709",
        4 => "fcc",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "ycgco",
        9 => "bt2020nc",
        10 => "bt2020c",
        11 => "smpte2085",
        12 => "chroma-derived-nc",
        13 => "chroma-derived-c",
        14 => "ictcp",
        15 => "ipt-c2",
        16 => "ycgco-re",
        17 => "ycgco-ro",
        _ => "unknown",
    }
}

fn color_primaries_name(v: i32) -> &'static str {
    match v {
        1 => "bt709",
        4 => "bt470m",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "film",
        9 => "bt2020",
        10 => "smpte428",
        11 => "smpte431",
        12 => "smpte432",
        22 => "jedec-p22",
        23 => "ebu3213",
        _ => "unknown",
    }
}

fn color_trc_name(v: i32) -> &'static str {
    match v {
        1 => "bt709",
        4 => "bt470m",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "linear",
        9 => "log100",
        10 => "log316",
        11 => "iec61966-2-4",
        12 => "bt1361e",
        13 => "iec61966-2-1",
        14 => "bt2020-10",
        15 => "bt2020-12",
        16 => "smpte2084",
        17 => "smpte428",
        18 => "arib-std-b67",
        _ => "unknown",
    }
}

fn field_char(flags: i32) -> &'static str {
    if flags & rustmpeg_util::frame_flag::INTERLACED == 0 {
        "P"
    } else if flags & rustmpeg_util::frame_flag::TOP_FIELD_FIRST != 0 {
        "T"
    } else {
        "B"
    }
}

/// Run setparams/setrange/setfield over 6 yuv420p frames and format the
/// same fields showinfo logs.
fn run_setparams(f: &mut SetParamsFilter, raw: &[u8]) -> String {
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).expect("configure");
    let mut lines = Vec::new();
    for fr in tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, raw, &link) {
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        lines.push(format!("cl={}", chroma_location_name(o.chroma_location)));
        lines.push(format!("s={}x{}", o.width, o.height));
        lines.push(format!("i={}", field_char(o.flags)));
        lines.push(format!(
            "color_range:{} color_space:{} color_primaries:{} color_trc:{}",
            color_range_name(o.color_range),
            color_space_name(o.colorspace),
            color_primaries_name(o.color_primaries),
            color_trc_name(o.color_trc),
        ));
    }
    lines.join("\n")
}

#[test]
fn setparams_options() {
    let f = SetParamsFilter::parse("").expect("setparams");
    assert_eq!(
        (
            f.field_mode,
            f.color_range,
            f.color_primaries,
            f.color_trc,
            f.colorspace,
            f.chroma_location,
            f.alpha_mode
        ),
        (-1, -1, -1, -1, -1, -1, -1)
    );
    let f = SetParamsFilter::parse("field_mode=tff:range=full:color_primaries=bt709:color_trc=smpte2084:colorspace=bt2020nc:chroma_location=center:alpha_mode=straight").unwrap();
    assert_eq!(
        (
            f.field_mode,
            f.color_range,
            f.color_primaries,
            f.color_trc,
            f.colorspace,
            f.chroma_location,
            f.alpha_mode
        ),
        (1, 2, 1, 16, 9, 2, 2)
    );
    // Positional: field_mode range color_primaries color_trc colorspace
    // chroma_location alpha_mode.
    let f = SetParamsFilter::parse("2:2:9:16:9:2:1").unwrap();
    assert_eq!(
        (
            f.field_mode,
            f.color_range,
            f.color_primaries,
            f.color_trc,
            f.colorspace,
            f.chroma_location,
            f.alpha_mode
        ),
        (2, 2, 9, 16, 9, 2, 1)
    );
    assert!(SetParamsFilter::parse("field_mode=2").is_ok());
    assert!(SetParamsFilter::parse("field_mode=3").is_err());
    assert!(SetParamsFilter::parse("range=3").is_err());
    assert!(SetParamsFilter::parse("chroma_location=7").is_err());
    assert!(SetParamsFilter::parse("alpha_mode=3").is_err());
    assert!(SetParamsFilter::parse("bogus=1").is_err());

    let r = SetParamsFilter::parse_range("").unwrap();
    assert_eq!(r.kind(), SetParamsKind::SetRange);
    assert_eq!(r.color_range, -1);
    assert_eq!(SetParamsFilter::parse_range("pc").unwrap().color_range, 2);
    assert!(SetParamsFilter::parse_range("color_primaries=bt709").is_err());

    let d = SetParamsFilter::parse_field("tff").unwrap();
    assert_eq!(d.kind(), SetParamsKind::SetField);
    assert_eq!(d.field_mode, 1);
    assert_eq!(SetParamsFilter::parse_field("").unwrap().field_mode, -1);
    assert!(SetParamsFilter::parse_field("mode=tff").is_ok());
    assert!(SetParamsFilter::parse_field("field_mode=tff").is_err());
}

#[test]
fn oracle_setparams() {
    let raw = in_yuv420p_6f();
    // (kind, args, expected text)
    let cases: &[(SetParamsKind, &str, String)] = &[
        (SetParamsKind::SetParams, "", sp_default()),
        (SetParamsKind::SetParams, "field_mode=tff", sp_tff()),
        (SetParamsKind::SetParams, "field_mode=bff", sp_bff()),
        (
            SetParamsKind::SetParams,
            "range=full:color_primaries=bt709:color_trc=smpte2084:colorspace=bt2020nc:chroma_location=center",
            sp_full(),
        ),
        (
            SetParamsKind::SetParams,
            "range=limited:color_primaries=bt470bg:color_trc=bt470m:colorspace=bt470bg:chroma_location=left",
            sp_limited(),
        ),
        (
            SetParamsKind::SetParams,
            "2:2:9:16:9:2",
            sp_numeric(),
        ),
        (SetParamsKind::SetRange, "range=pc", sp_setrange_pc()),
        (SetParamsKind::SetRange, "range=tv", sp_setrange_tv()),
        (SetParamsKind::SetField, "tff", sp_setfield_tff()),
        (SetParamsKind::SetField, "bff", sp_setfield_bff()),
        (SetParamsKind::SetField, "prog", sp_setfield_prog()),
        (SetParamsKind::SetField, "auto", sp_setfield_auto()),
    ];
    for (kind, args, want) in cases {
        let mut f = match kind {
            SetParamsKind::SetParams => SetParamsFilter::parse(args).expect("setparams"),
            SetParamsKind::SetRange => SetParamsFilter::parse_range(args).expect("setrange"),
            SetParamsKind::SetField => SetParamsFilter::parse_field(args).expect("setfield"),
        };
        let got = run_setparams(&mut f, &raw);
        assert_eq!(&got, want, "{kind:?} {args}");
    }

    // setfield=tff then setparams=field_mode=prog clears the interlaced flag.
    let mut f = SetParamsFilter::parse_field("tff").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();
    let fr = tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, &raw, &link).remove(0);
    let o = f.filter_frame(&link, fr).unwrap();
    assert!(o.flags & rustmpeg_util::frame_flag::INTERLACED != 0);
    let mut g = SetParamsFilter::parse("field_mode=prog").unwrap();
    g.configure(&link).unwrap();
    let o = g.filter_frame(&link, o).unwrap();
    assert!(o.flags & rustmpeg_util::frame_flag::INTERLACED == 0);
    let _ = sp_prog_after_tff();

    // alpha_mode is not printed by showinfo: checked directly.
    let mut a = SetParamsFilter::parse("alpha_mode=straight").unwrap();
    a.configure(&link).unwrap();
    let fr = tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, &raw, &link).remove(0);
    let o = a.filter_frame(&link, fr).unwrap();
    assert_eq!(o.alpha_mode, 2);
    let _ = sp_alpha();

    // Any format is forwarded untouched.
    let mut f = SetParamsFilter::parse("range=full").unwrap();
    let link = link_for(AV_PIX_FMT_RGB24, 32, 24);
    f.configure(&link).unwrap();
    let fr = tagged_frames(AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_2f(), &link).remove(0);
    let o = f.filter_frame(&link, fr).unwrap();
    assert_eq!(o.color_range, 2);
    assert_eq!(
        frame_to_raw(&o),
        in_rgb24_2f()[..frame_bytes(AV_PIX_FMT_RGB24, 32, 24)].to_vec()
    );
}

// ==================================================================== fps

fixture!(fps_2, "f33_fps_2.hex");
fixture!(fps_10, "f33_fps_10.hex");
fixture!(fps_5, "f33_fps_5.hex");
fixture!(fps_7, "f33_fps_7.hex");
fixture!(fps_2_start, "f33_fps_2_start.hex");
fixture!(fps_2_pass, "f33_fps_2_pass.hex");
fixture!(fps_2_zero, "f33_fps_2_zero.hex");
fixture!(fps_2_up, "f33_fps_2_up.hex");
fixture!(fps_2_down, "f33_fps_2_down.hex");
fixture!(fps_25, "f33_fps_25.hex");
fixture!(fps_ntsc, "f33_fps_ntsc.hex");
fixture!(fps_2_5, "f33_fps_2_5.hex");
fixture!(fps_1, "f33_fps_1.hex");
fixture!(fps_10_start, "f33_fps_10_start.hex");
fixture!(fps_expr, "f33_fps_expr.hex");
fixture!(fps_neg_start_pass, "f33_fps_neg_start_pass.hex");
text_fixture!(fps_2_log, "f33_fps_2_log.hex");
text_fixture!(fps_10_log, "f33_fps_10_log.hex");
text_fixture!(fps_2_start_log, "f33_fps_2_start_log.hex");

#[test]
fn fps_options() {
    let f = FpsFilter::parse("").expect("fps");
    assert_eq!(f.framerate, "25");
    assert_eq!(f.start_time, f64::MAX);
    assert_eq!(f.rounding, 5);
    assert_eq!(f.eof_action, 0);
    let f = FpsFilter::parse("10:0.5:up:pass").unwrap();
    assert_eq!(f.framerate, "10");
    assert_eq!(f.start_time, 0.5);
    assert_eq!(f.rounding, 3);
    assert_eq!(f.eof_action, 1);
    assert_eq!(FpsFilter::parse("round=zero").unwrap().rounding, 0);
    assert_eq!(FpsFilter::parse("round=inf").unwrap().rounding, 1);
    assert_eq!(FpsFilter::parse("round=down").unwrap().rounding, 2);
    assert_eq!(FpsFilter::parse("round=near").unwrap().rounding, 5);
    assert_eq!(FpsFilter::parse("eof_action=round").unwrap().eof_action, 0);
    assert!(FpsFilter::parse("round=4").is_ok()); // range allows 4 (invalid enum value, like C)
    assert!(FpsFilter::parse("round=6").is_err());
    assert!(FpsFilter::parse("eof_action=2").is_err());
    assert!(FpsFilter::parse("bogus=1").is_err());
    // fps accepts any video format: it never touches the pixels.
    for fmt in [
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_RGB24,
        AV_PIX_FMT_YUV420P10LE,
        AV_PIX_FMT_GBRAP,
    ] {
        let mut f = FpsFilter::parse("25").unwrap();
        assert!(f.configure(&link_for(fmt, 32, 24)).is_ok());
    }
}

fn run_fps(f: &mut FpsFilter, raw: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut link = link_for(AV_PIX_FMT_YUV420P, 16, 12);
    link.time_base = AVRational::new(1, 5);
    f.source_frame_rate = AVRational::new(5, 1);
    f.configure(&link).expect("configure");
    let frames = tagged_frames(AV_PIX_FMT_YUV420P, 16, 12, raw, &link);
    let out = run_stream(f, &link, frames).expect("stream");
    let per: Vec<Vec<u8>> = out.iter().map(frame_to_raw).collect();
    let flat: Vec<u8> = per.concat();
    (flat, per)
}

#[test]
fn oracle_fps() {
    let raw = in_yuv420p_small_12f();
    // (args, expected raw stream)
    let cases: &[(&str, Vec<u8>)] = &[
        ("fps=2", fps_2()),
        ("fps=10", fps_10()),
        ("fps=5", fps_5()),
        ("fps=7", fps_7()),
        ("fps=2:start_time=0.2", fps_2_start()),
        ("fps=2:eof_action=pass", fps_2_pass()),
        ("fps=2:round=zero", fps_2_zero()),
        ("fps=2:round=up", fps_2_up()),
        ("fps=2:round=down", fps_2_down()),
        ("fps=25", fps_25()),
        ("fps=ntsc", fps_ntsc()),
        ("fps=2.5", fps_2_5()),
        ("fps=1", fps_1()),
        ("fps=10:start_time=0.1", fps_10_start()),
        ("fps='source_fps*2'", fps_expr()),
        (
            "fps=2:start_time=-0.2:eof_action=pass",
            fps_neg_start_pass(),
        ),
    ];
    for (args, want) in cases {
        let mut f = FpsFilter::parse(args).expect("parse");
        let (got, _) = run_fps(&mut f, &raw);
        assert_bytes_eq(&format!("fps {args}"), &got, want);
    }

    // Debug-log parity for the frame-selection state machine.
    for (args, want_text) in [
        ("fps=2", fps_2_log()),
        ("fps=10", fps_10_log()),
        ("fps=2:start_time=0.2", fps_2_start_log()),
    ] {
        let mut f = FpsFilter::parse(args).expect("parse");
        let (_, per) = run_fps(&mut f, &raw);
        let want: Vec<String> = want_text.lines().map(str::to_string).collect();
        assert_eq!(f.log, want, "fps log {args}");
        assert_eq!(per.len(), f.frames_out as usize);
    }
}

// =============================================================== decimate

fixture!(dec_default, "f33_dec_default.hex");
fixture!(dec_cycle3, "f33_dec_cycle3.hex");
fixture!(dec_cycle2, "f33_dec_cycle2.hex");
fixture!(dec_dup0, "f33_dec_dup0.hex");
fixture!(dec_dup100, "f33_dec_dup100.hex");
fixture!(dec_sc0, "f33_dec_sc0.hex");
fixture!(dec_block8, "f33_dec_block8.hex");
fixture!(dec_block4, "f33_dec_block4.hex");
fixture!(dec_chroma0, "f33_dec_chroma0.hex");
fixture!(dec_mixed, "f33_dec_mixed.hex");
fixture!(dec_gray, "f33_dec_gray.hex");
fixture!(dec_yuv444p, "f33_dec_yuv444p.hex");
fixture!(dec_yuva420p, "f33_dec_yuva420p.hex");
fixture!(dec_yuvj420p, "f33_dec_yuvj420p.hex");
fixture!(dec_small, "f33_dec_small.hex");
text_fixture!(dec_default_log, "f33_dec_default_log.hex");
text_fixture!(dec_dup0_log, "f33_dec_dup0_log.hex");

#[test]
fn decimate_options() {
    let f = DecimateFilter::parse("").expect("decimate");
    assert_eq!(
        (
            f.cycle,
            f.dupthresh_flt,
            f.scthresh_flt,
            f.blockx,
            f.blocky,
            f.ppsrc,
            f.chroma,
            f.mixed
        ),
        (5, 1.1, 15.0, 32, 32, false, true, false)
    );
    let f = DecimateFilter::parse("3:2.5:30:8:16:1:0:1").unwrap();
    assert_eq!(
        (
            f.cycle,
            f.dupthresh_flt,
            f.scthresh_flt,
            f.blockx,
            f.blocky,
            f.ppsrc,
            f.chroma,
            f.mixed
        ),
        (3, 2.5, 30.0, 8, 16, true, false, true)
    );
    assert!(DecimateFilter::parse("cycle=2").is_ok());
    assert!(DecimateFilter::parse("cycle=25").is_ok());
    assert!(DecimateFilter::parse("cycle=1").is_err());
    assert!(DecimateFilter::parse("cycle=26").is_err());
    assert!(DecimateFilter::parse("dupthresh=101").is_err());
    assert!(DecimateFilter::parse("scthresh=-1").is_err());
    assert!(DecimateFilter::parse("blockx=3").is_err());
    assert!(DecimateFilter::parse("blockx=1024").is_err());
    assert!(DecimateFilter::parse("blockx=4").is_ok());
    assert!(DecimateFilter::parse("bogus=1").is_err());

    // decimate_init: block sizes must be powers of two.
    assert!(DecimateFilter::parse("blockx=6").is_err());

    // Chroma block size must be at least one chroma sample.
    let mut f = DecimateFilter::parse("blockx=4:blocky=4").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).is_ok());
    let mut f = DecimateFilter::parse("blockx=4:blocky=4").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV410P, 32, 24)).is_err());
    let mut f = DecimateFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).is_err());
}

#[test]
fn decimate_formats() {
    for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
        let Some(d) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let is8 = d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0;
        let mut f = DecimateFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&link_for(fmt, 32, 24)).is_ok(),
            DECIMATE_FORMATS8.contains(&d.name) && is8,
            "decimate {}",
            d.name
        );
    }
}

fn run_decimate(f: &mut DecimateFilter, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let mut link = link_for(fmt, w, h);
    link.time_base = AVRational::new(1, 5);
    f.frame_rate = AVRational::new(5, 1);
    f.configure(&link).expect("configure");
    let frames = tagged_frames(fmt, w, h, raw, &link);
    let out = run_stream(f, &link, frames).expect("stream");
    out.iter().flat_map(frame_to_raw).collect()
}

#[test]
fn oracle_decimate() {
    // (args, format, w, h, input, expected)
    let cases: &[(&str, i32, i32, i32, Vec<u8>, Vec<u8>)] = &[
        (
            "",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_default(),
        ),
        (
            "cycle=3",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_cycle3(),
        ),
        (
            "cycle=2",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_cycle2(),
        ),
        (
            "dupthresh=0",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_dup0(),
        ),
        (
            "dupthresh=100",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_dup100(),
        ),
        (
            "scthresh=0",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_sc0(),
        ),
        (
            "blockx=8:blocky=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_block8(),
        ),
        (
            "blockx=4:blocky=4",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_block4(),
        ),
        (
            "chroma=0",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_chroma0(),
        ),
        (
            "mixed=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            dec_mixed(),
        ),
        ("", AV_PIX_FMT_GRAY8, 32, 24, in_gray_6f(), dec_gray()),
        (
            "",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p_6f(),
            dec_yuv444p(),
        ),
        (
            "",
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            in_yuva420p_6f(),
            dec_yuva420p(),
        ),
        (
            "",
            AV_PIX_FMT_YUVJ420P,
            32,
            24,
            in_yuvj420p_6f(),
            dec_yuvj420p(),
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            16,
            12,
            in_yuv420p_small_12f(),
            dec_small(),
        ),
    ];
    for (i, (args, fmt, w, h, input, want)) in cases.iter().enumerate() {
        let mut f = DecimateFilter::parse(args).expect("parse");
        let got = run_decimate(&mut *f, *fmt, *w, *h, input);
        assert_bytes_eq(&format!("decimate case {i} ({args})"), &got, want);
    }

    // Debug-log parity (metrics, lowest/dup/sc markers and drops).
    for (args, want_text) in [("", dec_default_log()), ("dupthresh=0", dec_dup0_log())] {
        let mut f = DecimateFilter::parse(args).expect("parse");
        let _ = run_decimate(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_12f());
        let want: Vec<String> = want_text.lines().map(str::to_string).collect();
        assert_eq!(f.log, want, "decimate log {args}");
    }
}

#[test]
fn decimate_ppsrc_clean_src() {
    // The second input is not reachable from the single-link graph path; the
    // queue is fed explicitly. Output frames come from the clean source.
    let mut f = DecimateFilter::parse("cycle=2:ppsrc=1").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();
    let frames = tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_12f(), &link);
    let mut out = Vec::new();
    for (i, fr) in frames.into_iter().take(4).enumerate() {
        assert!(f.push_frame(&link, fr).unwrap().is_empty());
        // clean source frames are byte-inverted-ish copies: just tag them.
        let mut c = tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_12f(), &link).remove(i);
        c.pts = 100 + i as i64;
        out.extend(f.push_clean_src_frame(c));
    }
    // Each completed cycle drops exactly one frame: the first cycle sees an
    // infinite totdiff on frame 0, which becomes scpos, so it is dropped.
    assert_eq!(out.len(), 2);
}
