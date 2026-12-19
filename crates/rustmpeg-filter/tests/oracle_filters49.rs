//! Oracle differential for the filters49 filters (null, bm3d).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w133_filters49` from pinned
//! rawvideo inputs, every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and explicit filter graphs. `-cpuflags 0` disables
//! the x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job.
//!
//! Every case compares the full rawvideo output stream byte-exactly.
//!
//! `estim=final` combined with `group>1` is a documented limit: the group DCT
//! feedback of upstream's stale scratch buffer amplifies last-bit rounding, so
//! only `estim=final` with `group=1` is oracle-tested here.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::redundant_clone,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use rustmpeg_filter::filters49::{Bm3dFilter, NullVideoFilter};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, av_pix_fmt_desc_get};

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
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}",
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

// ------------------------------------------------------------------ helpers

/// Active (w, h) of plane `p`, matching av_pix_fmt_desc_get geometry.
fn plane_dims(fmt: i32, w: i32, h: i32, p: usize) -> (usize, usize) {
    let d = av_pix_fmt_desc_get(fmt).unwrap();
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let mut pw = w as usize;
    let mut ph = h as usize;
    if p > 0 && !alpha {
        pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
    }
    (pw, ph)
}

fn nb_planes(fmt: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt).unwrap();
    let mut n = 1usize;
    for c in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(c.plane as usize + 1);
    }
    n
}

/// Build an allocated frame and copy compact input planes into it.
fn frame_from_raw(raw: &[u8], fmt: i32, w: i32, h: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    assert_eq!(rustmpeg_util::av_frame_get_buffer(&mut f, 0), 0);
    let mut off = 0usize;
    for p in 0..nb_planes(fmt) {
        let (pw, ph) = plane_dims(fmt, w, h, p);
        let ls = f.linesize[p] as usize;
        for y in 0..ph {
            f.plane_mut(p)[y * ls..y * ls + pw].copy_from_slice(&raw[off..off + pw]);
            off += pw;
        }
    }
    assert_eq!(off, raw.len());
    f
}

/// Compact the active area of every plane.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let mut out = Vec::new();
    for p in 0..nb_planes(fmt) {
        let (pw, ph) = plane_dims(fmt, f.width, f.height, p);
        let ls = f.linesize[p] as usize;
        for y in 0..ph {
            out.extend_from_slice(&f.plane(p)[y * ls..y * ls + pw]);
        }
    }
    out
}

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut l = Link::new(MEDIA_VIDEO);
    l.format = fmt;
    l.w = w;
    l.h = h;
    l
}

// ------------------------------------------------------------------ inputs

fixture!(in_yuv420p, "f49_in_yuv420p_64x48_4f.hex");
fixture!(in_gray, "f49_in_gray_64x48_4f.hex");
fixture!(in_96x64, "f49_in_yuv420p_96x64_3f.hex");

// ------------------------------------------------------------------ null

#[test]
fn null_passthrough() {
    let raw = in_yuv420p();
    let one = &raw[..64 * 48 * 3 / 2];
    let mut f = NullVideoFilter::new();
    let link = link_for(AV_PIX_FMT_YUV420P, 64, 48);
    let frame = frame_from_raw(one, AV_PIX_FMT_YUV420P, 64, 48);
    let out = f.filter_frame(&link, frame).unwrap();
    assert_bytes_eq("null", &frame_to_raw(&out), one);
}

// ------------------------------------------------------------------ bm3d

fn run_bm3d(args: &str, raw: &[u8], fmt: i32, w: i32, h: i32, nframes: usize) -> Vec<u8> {
    run_bm3d_ref(args, raw, fmt, w, h, nframes, false)
}

fn run_bm3d_ref(
    args: &str,
    raw: &[u8],
    fmt: i32,
    w: i32,
    h: i32,
    nframes: usize,
    with_ref: bool,
) -> Vec<u8> {
    let mut f = Bm3dFilter::parse(args).unwrap();
    let link = link_for(fmt, w, h);
    f.configure(&link).unwrap();
    let fsz = raw.len() / nframes;
    let mut out = Vec::new();
    for i in 0..nframes {
        let frame = frame_from_raw(&raw[i * fsz..(i + 1) * fsz], fmt, w, h);
        let of = if with_ref {
            f.process(&frame, Some(&frame)).unwrap()
        } else {
            f.process(&frame, None).unwrap()
        };
        out.extend_from_slice(&frame_to_raw(&of));
    }
    out
}

fixture!(bm_default, "f49_bm_default.hex");
fixture!(bm_sigma10, "f49_bm_sigma10.hex");
fixture!(bm_block8, "f49_bm_block8.hex");
fixture!(bm_group4, "f49_bm_group4.hex");
fixture!(bm_hdthr, "f49_bm_hdthr.hex");
fixture!(bm_planes1, "f49_bm_planes1.hex");
fixture!(bm_mstep2, "f49_bm_mstep2.hex");
fixture!(bm_thmse, "f49_bm_thmse.hex");
fixture!(bm_planes6, "f49_bm_planes6.hex");
fixture!(bm_final, "f49_bm_final.hex");
fixture!(bm_gray, "f49_bm_gray.hex");
fixture!(bm_block32, "f49_bm_block32.hex");
fixture!(checker_final_g1, "f49_checker_final_g1.hex");
fixture!(checker_basic_g4, "f49_checker_basic_g4.hex");
fixture!(in_checker, "f49_in_checker_yuv420p_64x48_4f.hex");

#[test]
fn bm3d_oracle_cases() {
    let raw = in_yuv420p();
    let cases: &[(&str, fn() -> Vec<u8>, &str)] = &[
        ("", bm_default, "bm_default"),
        ("sigma=10", bm_sigma10, "bm_sigma10"),
        ("block=8:bstep=2", bm_block8, "bm_block8"),
        ("group=4:thmse=500", bm_group4, "bm_group4"),
        ("hdthr=1.5:sigma=5", bm_hdthr, "bm_hdthr"),
        ("planes=1", bm_planes1, "bm_planes1"),
        ("range=5:mstep=2", bm_mstep2, "bm_mstep2"),
        ("thmse=1000", bm_thmse, "bm_thmse"),
        ("sigma=3:planes=6", bm_planes6, "bm_planes6"),
    ];
    for (args, want, name) in cases {
        let got = run_bm3d(args, &raw, AV_PIX_FMT_YUV420P, 64, 48, 4);
        assert_bytes_eq(name, &got, &want());
    }
}

#[test]
fn bm3d_gray_and_block32() {
    let gray = in_gray();
    let got = run_bm3d("sigma=4", &gray, AV_PIX_FMT_GRAY8, 64, 48, 4);
    assert_bytes_eq("bm_gray", &got, &bm_gray());

    let big = in_96x64();
    let got = run_bm3d("block=32:bstep=8", &big, AV_PIX_FMT_YUV420P, 96, 64, 3);
    assert_bytes_eq("bm_block32", &got, &bm_block32());
}

/// `estim=final` with an explicit reference input (framesync pairs them).
#[test]
fn bm3d_final_with_ref() {
    let raw = in_yuv420p();
    let got = run_bm3d_ref("estim=final", &raw, AV_PIX_FMT_YUV420P, 64, 48, 4, true);
    assert_bytes_eq("bm_final", &got, &bm_final());
}

#[test]
fn bm3d_final_constant_input() {
    // 64x48 yuv420p: Y=100, U=V=128; upstream keeps a constant input constant.
    let mut raw = vec![100u8; 64 * 48];
    raw.extend(std::iter::repeat_n(128u8, 2 * 32 * 24));
    let got = run_bm3d_ref("estim=final:group=4", &raw, AV_PIX_FMT_YUV420P, 64, 48, 1, true);
    assert_bytes_eq("bm_final_const", &got, &raw);
}

#[test]
fn bm3d_checker_group1_final_and_basic() {
    let raw = in_checker();
    let got = run_bm3d_ref("estim=final", &raw, AV_PIX_FMT_YUV420P, 64, 48, 4, true);
    assert_bytes_eq("checker_final_g1", &got, &checker_final_g1());
    let got = run_bm3d("group=4", &raw, AV_PIX_FMT_YUV420P, 64, 48, 4);
    assert_bytes_eq("checker_basic_g4", &got, &checker_basic_g4());
}

// ------------------------------------------------------------------ gainmap

use rustmpeg_filter::filters49::{
    AVCOL_PRI_BT709, AVCOL_TRC_LINEAR, AVCOL_TRC_UNSPECIFIED, GainMapFilter, av_csp_itu_eotf,
    av_csp_primaries_desc_from_id,
};

fn f32_fmt(name: &str) -> i32 {
    av_pix_fmt_from_name(name).unwrap()
}

/// Build a float32 frame; every plane is full size (gbrpf32/grayf32).
fn frame_from_raw_f32(raw: &[u8], fmt: i32, w: i32, h: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    assert_eq!(rustmpeg_util::av_frame_get_buffer(&mut f, 0), 0);
    let nplanes = nb_planes(fmt);
    let mut off = 0usize;
    for p in 0..nplanes {
        let ls = f.linesize[p] as usize;
        let row = w as usize * 4;
        for y in 0..h as usize {
            f.plane_mut(p)[y * ls..y * ls + row].copy_from_slice(&raw[off..off + row]);
            off += row;
        }
    }
    assert_eq!(off, raw.len());
    f
}

fn frame_to_raw_f32(f: &AVFrame) -> Vec<u8> {
    let mut out = Vec::new();
    for p in 0..nb_planes(f.format) {
        let ls = f.linesize[p] as usize;
        let row = f.width as usize * 4;
        for y in 0..f.height as usize {
            out.extend_from_slice(&f.plane(p)[y * ls..y * ls + row]);
        }
    }
    out
}

fixture!(gm_base, "f49_gm_base.hex");
fixture!(gm_alt, "f49_gm_alt.hex");
fixture!(gm_rgb, "f49_gm_rgb.hex");
fixture!(gm_luma, "f49_gm_luma.hex");
fixture!(gm_maxrgb, "f49_gm_maxrgb.hex");

fn run_gainmap(args: &str, want_fmt: i32) -> (Vec<u8>, i32) {
    run_gainmap_meta(args, want_fmt, AVCOL_TRC_LINEAR, AVCOL_TRC_LINEAR, AVCOL_PRI_BT709, AVCOL_PRI_BT709)
}

fn run_gainmap_meta(
    args: &str,
    want_fmt: i32,
    btrc: i32,
    atrc: i32,
    bpri: i32,
    apri: i32,
) -> (Vec<u8>, i32) {
    let in_fmt = f32_fmt("gbrpf32le");
    let base_raw = gm_base();
    let alt_raw = gm_alt();
    let fsz = base_raw.len() / 2;
    let mut f = GainMapFilter::parse(args).unwrap();
    let mut out = Vec::new();
    let mut out_fmt = -1;
    for i in 0..2 {
        let mut base = frame_from_raw_f32(&base_raw[i * fsz..(i + 1) * fsz], in_fmt, 32, 24);
        let mut alt = frame_from_raw_f32(&alt_raw[i * fsz..(i + 1) * fsz], in_fmt, 32, 24);
        base.color_trc = btrc;
        base.color_primaries = bpri;
        alt.color_trc = atrc;
        alt.color_primaries = apri;
        let of = f.process(&base, &alt).unwrap();
        out_fmt = of.format;
        out.extend_from_slice(&frame_to_raw_f32(&of));
    }
    assert_eq!(out_fmt, want_fmt);
    (out, out_fmt)
}

#[test]
fn gainmap_oracle_cases() {
    let gbr = f32_fmt("gbrpf32le");
    let gray = f32_fmt("grayf32le");
    let (got, _) = run_gainmap("base_nits=203:alt_nits=1000", gbr);
    assert_bytes_eq("gm_rgb", &got, &gm_rgb());
    let (got, _) = run_gainmap(
        "mode=luma:min=-2:max=2:gamma=1:base_nits=203:alt_nits=1000",
        gray,
    );
    assert_bytes_eq("gm_luma", &got, &gm_luma());
    let (got, _) = run_gainmap(
        "mode=maxrgb:min=-3:max=1:gamma=1.5:colorspace=alternate:base_nits=203:alt_nits=1000",
        gray,
    );
    assert_bytes_eq("gm_maxrgb", &got, &gm_maxrgb());
}

fixture!(gm_bt709_pq, "f49_gm_bt709_pq.hex");
fixture!(gm_hlg, "f49_gm_hlg.hex");
fixture!(gm_convert, "f49_gm_convert.hex");
fixture!(gm_noop, "f49_gm_noop.hex");

#[test]
fn gainmap_transfer_and_primaries() {
    use rustmpeg_filter::filters49::{
        AVCOL_PRI_BT2020, AVCOL_TRC_ARIB_STD_B67, AVCOL_TRC_BT709, AVCOL_TRC_SMPTE2084,
    };
    let gbr = f32_fmt("gbrpf32le");
    let gray = f32_fmt("grayf32le");
    let (got, _) = run_gainmap_meta(
        "min=-2:max=2:gamma=1:base_nits=203:alt_nits=1000",
        gbr,
        AVCOL_TRC_BT709,
        AVCOL_TRC_SMPTE2084,
        AVCOL_PRI_BT709,
        AVCOL_PRI_BT709,
    );
    assert_bytes_eq("gm_bt709_pq", &got, &gm_bt709_pq());
    let (got, _) = run_gainmap_meta(
        "mode=luma:min=-2:max=2:gamma=1:base_nits=203:alt_nits=1000",
        gray,
        AVCOL_TRC_BT709,
        AVCOL_TRC_ARIB_STD_B67,
        AVCOL_PRI_BT709,
        AVCOL_PRI_BT709,
    );
    assert_bytes_eq("gm_hlg", &got, &gm_hlg());
    let (got, _) = run_gainmap_meta(
        "min=-2:max=2:gamma=1:base_nits=203:alt_nits=1000",
        gbr,
        AVCOL_TRC_BT709,
        AVCOL_TRC_BT709,
        AVCOL_PRI_BT709,
        AVCOL_PRI_BT2020,
    );
    assert_bytes_eq("gm_convert", &got, &gm_convert());
    let (got, _) = run_gainmap_meta(
        "base_nits=203:alt_nits=203",
        gbr,
        AVCOL_TRC_BT709,
        AVCOL_TRC_BT709,
        AVCOL_PRI_BT709,
        AVCOL_PRI_BT709,
    );
    assert_bytes_eq("gm_noop", &got, &gm_noop());
}

#[test]
fn gainmap_csp_tables() {
    // Spot-check the primaries table and EOTF lookup against upstream values.
    let d = av_csp_primaries_desc_from_id(AVCOL_PRI_BT709).unwrap();
    assert!((d.wp.0.q2d() - 0.3127).abs() < 1e-9);
    assert!((d.prim[0].1.q2d() - 0.33).abs() < 1e-9);
    assert!(av_csp_primaries_desc_from_id(2).is_none()); // AVCOL_PRI_UNSPECIFIED
    assert!(av_csp_itu_eotf(AVCOL_TRC_LINEAR).is_some());
    assert!(av_csp_itu_eotf(AVCOL_TRC_UNSPECIFIED).is_none());
}

// ------------------------------------------------------------------ ssim360

use rustmpeg_filter::filters49::{Map2D, Ssim360Filter};

fixture!(in_yuv420p_blur, "f49_in_yuv420p_blur_64x48_4f.hex");
fixture!(in_yuv420p_32x24, "f49_in_yuv420p_32x24_4f.hex");

fn text_fixture(name: &str) -> Vec<String> {
    name.lines().map(str::to_string).collect()
}

/// Run ssim360 over 4 frames and return (log lines, stats lines).
fn run_ssim360(
    args: &str,
    main_raw: &[u8],
    ref_raw: &[u8],
    w: i32,
    h: i32,
    ref_w: i32,
    ref_h: i32,
) -> (Vec<String>, Vec<String>) {
    let mut f = Ssim360Filter::parse(args).unwrap();
    let mut main_link = link_for(AV_PIX_FMT_YUV420P, w, h);
    main_link.format = AV_PIX_FMT_YUV420P;
    let mut ref_link = link_for(AV_PIX_FMT_YUV420P, ref_w, ref_h);
    ref_link.format = AV_PIX_FMT_YUV420P;
    f.config_ref(&ref_link).unwrap();
    f.config_main(&main_link).unwrap();
    f.config_output(&main_link, &ref_link).unwrap();
    let fsz = main_raw.len() / 4;
    let rsz = ref_raw.len() / 4;
    for i in 0..4 {
        let main = frame_from_raw(&main_raw[i * fsz..(i + 1) * fsz], AV_PIX_FMT_YUV420P, w, h);
        let ref_ = frame_from_raw(&ref_raw[i * rsz..(i + 1) * rsz], AV_PIX_FMT_YUV420P, ref_w, ref_h);
        let out = f.process(&main, &ref_).unwrap();
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
    }
    (f.log_lines(), f.stats_lines().to_vec())
}

#[test]
fn ssim360_plane_path() {
    let main = in_yuv420p();
    let ref_ = in_yuv420p_blur();
    let (log, stats) = run_ssim360("", &main, &ref_, 64, 48, 64, 48);
    assert_eq!(log, text_fixture(include_str!("fixtures/f49_ssim_a_summary.txt")));
    assert!(stats.is_empty());
}

#[test]
fn ssim360_tape_path() {
    let main = in_yuv420p();
    let ref_ = in_yuv420p_32x24();
    let (log, stats) = run_ssim360("stats_file=-", &main, &ref_, 64, 48, 32, 24);
    assert_eq!(log, text_fixture(include_str!("fixtures/f49_ssim_b_summary.txt")));
    assert_eq!(stats, text_fixture(include_str!("fixtures/f49_ssim_b_stats.txt")));
}

#[test]
fn ssim360_options() {
    let o = Ssim360Filter::parse("compute_chroma=0:ref_projection=c3x2:main_projection=barrel:ref_stereo=tb:ref_pad=1.5:use_tape=1").unwrap();
    assert_eq!(o.opts.compute_chroma, 0);
    assert_eq!(o.opts.ref_projection, 0);
    assert_eq!(o.opts.main_projection, 2);
    assert_eq!(o.opts.ref_stereo_format, 0);
    assert_eq!(o.opts.ref_pad, 1.5);
    assert_eq!(o.opts.use_tape, 1);
    assert!(Ssim360Filter::parse("ref_projection=99").is_err());
    let m = Map2D { w: 2, h: 2, value: vec![1.0, 2.0, 3.0, 4.0] };
    assert_eq!(m.value[3], 4.0);
}

// ------------------------------------------------------------------ v360

use rustmpeg_filter::filters49::V360Filter;

fn run_v360(args: &str, raw: &[u8], w: i32, h: i32, nframes: usize) -> Vec<u8> {
    let mut f = V360Filter::parse(args).unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, w, h);
    f.configure(&link).unwrap();
    let fsz = raw.len() / nframes;
    let mut out = Vec::new();
    for i in 0..nframes {
        let frame = frame_from_raw(&raw[i * fsz..(i + 1) * fsz], AV_PIX_FMT_YUV420P, w, h);
        let of = f.filter_frame(&frame).unwrap();
        out.extend_from_slice(&frame_to_raw(&of));
    }
    out
}

macro_rules! v360_case {
    ($test:ident, $args:literal, $file:literal) => {
        #[test]
        fn $test() {
            fixture!(want, $file);
            let raw = in_yuv420p();
            let got = run_v360($args, &raw, 64, 48, 4);
            assert_bytes_eq(stringify!($test), &got, &want());
        }
    };
}

v360_case!(v360_ee, "e:e", "f49_v360_ee.hex");
v360_case!(v360_e_flat, "e:flat:h_fov=100:v_fov=60", "f49_v360_e_flat.hex");
v360_case!(v360_flat_e, "flat:e:ih_fov=90:iv_fov=60", "f49_v360_flat_e.hex");
v360_case!(v360_rot, "e:e:yaw=30:pitch=-10:roll=5", "f49_v360_rot.hex");
v360_case!(v360_lanczos, "e:e:interp=lanczos", "f49_v360_lanczos.hex");
v360_case!(v360_nearest, "e:e:interp=nearest", "f49_v360_nearest.hex");
v360_case!(v360_ihflip, "e:e:ih_flip=1:iv_flip=1", "f49_v360_ihflip.hex");
v360_case!(v360_hflip, "e:e:h_flip=1:v_flip=1", "f49_v360_hflip.hex");
v360_case!(v360_trans, "e:e:in_trans=1:out_trans=1", "f49_v360_trans.hex");
v360_case!(v360_lagrange, "e:e:interp=lagrange9", "f49_v360_lagrange.hex");
v360_case!(v360_mitchell, "e:e:interp=mitchell", "f49_v360_mitchell.hex");
v360_case!(v360_sbs, "e:e:out_stereo=sbs", "f49_v360_sbs.hex");
v360_case!(v360_flat90, "e:flat:h_fov=90:v_fov=90:interp=cubic:yaw=10", "f49_v360_flat90.hex");

#[test]
fn v360_unsupported_projection() {
    let mut f = V360Filter::parse("e:c3x2").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(f.configure(&link), Err(-38));
}
