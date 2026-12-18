//! Oracle differential for the filters46 filters (fieldmatch, colorspace,
//! lut3d, waveform, xfade).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w115_filters46` from pinned
//! rawvideo inputs, every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and explicit filter graphs. `-cpuflags 0`
//! disables the x86 SIMD paths so the scalar C reference is what the port is
//! compared against; `-filter_threads 1` forces a single slice job.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata cases compare the logged values / frame properties.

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

use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVFrame, AVRational};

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

// ------------------------------------------------------- frame plumbing

fn fmt(name: &str) -> i32 {
    av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown format {name}"))
}

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for comp in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(comp.plane as usize + 1);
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

fn frame_bytes(fmt_id: i32, w: i32, h: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt_id).expect("pixdesc");
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt_id, w).expect("linesizes");
    let mut n = 0;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        n += linesizes[p] as usize * ph;
    }
    n
}

/// Build a frame from tightly-packed rawvideo bytes (plane order).
fn video_frame(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt_id).expect("pixdesc");
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt_id, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt_id;
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let row = linesizes[p] as usize;
        let size = row * ph;
        f.buf[p] = Some(rustmpeg_util::AVBuffer::from_bytes(&raw[off..off + size]));
        f.linesize[p] = row as i32;
        off += size;
    }
    assert_eq!(off, raw.len(), "rawvideo size mismatch");
    f
}

/// Split a concatenated rawvideo stream into frames (pts = frame index,
/// time base 1/5 like the rawvideo demuxer at `-r 5`).
fn frames_from_raw(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let n = frame_bytes(fmt_id, w, h);
    assert_eq!(raw.len() % n, 0, "rawvideo stream not frame aligned");
    raw.chunks(n)
        .enumerate()
        .map(|(i, c)| {
            let mut f = video_frame(fmt_id, w, h, c);
            f.pts = i as i64;
            f.time_base = AVRational::new(1, 5);
            f
        })
        .collect()
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let active = rustmpeg_util::av_image_fill_linesizes(f.format, f.width).expect("linesizes");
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

fn link_for(fmt_id: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt_id;
    link.time_base = AVRational::new(1, 5);
    link
}

// ============================================================== fieldmatch

use rustmpeg_filter::filters46::FieldMatchFilter;

fixture!(fm_in, "f46_fm_in.hex");
fixture!(fm_default, "f46_fm_default.hex");
fixture!(fm_full, "f46_fm_full.hex");
fixture!(fm_bff, "f46_fm_bff.hex");
fixture!(fm_clean_in, "f46_fm_clean_in.hex");
fixture!(fm_ppsrc, "f46_fm_ppsrc.hex");

/// Push a whole stream through `fieldmatch` and collect every output frame.
/// Returns `(raw bytes, pts list, logged lines)`.
fn run_fieldmatch(
    spec: &str,
    main: &[u8],
    clean: Option<&[u8]>,
) -> (Vec<u8>, Vec<i64>, Vec<String>) {
    let fmt_id = fmt("yuv420p");
    let w = 64;
    let h = 48;
    let mut flt = FieldMatchFilter::parse(spec).expect("parse");
    flt.init().expect("init");
    let link = link_for(fmt_id, w, h);
    flt.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt_id, w, h, main);
    let cleans = clean.map(|c| frames_from_raw(fmt_id, w, h, c));
    let mut out = Vec::new();
    let mut pts = Vec::new();
    for (i, f) in mains.into_iter().enumerate() {
        if let Some(o) = flt.filter_frame(0, Some(f)).expect("filter") {
            pts.push(o.pts);
            out.extend_from_slice(&frame_to_raw(&o));
        }
        if let Some(cs) = &cleans {
            if let Some(o) = flt.filter_frame(1, Some(cs[i].clone_ref())).expect("filter") {
                pts.push(o.pts);
                out.extend_from_slice(&frame_to_raw(&o));
            }
        }
    }
    // EOF: the C activate() calls filter_frame(input, NULL) on the first
    // input that acknowledges EOF, then sets the output status.
    if let Some(o) = flt.filter_frame(0, None).expect("eof main") {
        pts.push(o.pts);
        out.extend_from_slice(&frame_to_raw(&o));
    }
    (out, pts, flt.logs.clone())
}

#[test]
fn fieldmatch_default() {
    let (got, pts, _logs) = run_fieldmatch("", &fm_in(), None);
    assert_bytes_eq("fieldmatch default", &got, &fm_default());
    assert_eq!(pts, (0..12).collect::<Vec<_>>());
}

#[test]
fn fieldmatch_full_mode() {
    let (got, _, _logs) = run_fieldmatch(
        "mode=pc_n_ub:combmatch=full:chroma=1:blockx=8:blocky=8:combpel=40",
        &fm_in(),
        None,
    );
    assert_bytes_eq("fieldmatch full", &got, &fm_full());
}

#[test]
fn fieldmatch_bff_pcn() {
    let (got, _, _logs) = run_fieldmatch(
        "order=bff:field=bottom:mode=pcn:combmatch=none",
        &fm_in(),
        None,
    );
    assert_bytes_eq("fieldmatch bff", &got, &fm_bff());
}

#[test]
fn fieldmatch_ppsrc() {
    let (got, pts, _logs) = run_fieldmatch("ppsrc=1", &fm_in(), Some(&fm_clean_in()));
    assert_bytes_eq("fieldmatch ppsrc", &got, &fm_ppsrc());
    assert_eq!(pts, (0..11).collect::<Vec<_>>());
}

#[test]
fn fieldmatch_options() {
    assert!(FieldMatchFilter::parse("").is_ok());
    assert!(FieldMatchFilter::parse("foo=1").is_err());
    assert!(FieldMatchFilter::parse("mode=bogus").is_err());
    assert!(FieldMatchFilter::parse("blockx=6").is_ok()); // power of two checked in init()
    let mut f = FieldMatchFilter::parse("blockx=6").unwrap();
    assert!(f.init().is_err());
    let mut f2 = FieldMatchFilter::parse("combpel=1000").unwrap();
    assert_eq!(f2.combpel, 1000);
    assert!(f2.init().is_err());
    let f3 = FieldMatchFilter::parse("mode=pcn_ub:order=tff:field=top").unwrap();
    assert_eq!((f3.mode, f3.order, f3.field), (5, 1, 1));
    let f4 = FieldMatchFilter::parse("ppsrc=1").unwrap();
    assert_eq!(f4.inputs().len(), 2);
}

// ============================================================= colorspace

use rustmpeg_filter::filters46::ColorSpaceFilter;

fixture!(cs_in, "f46_cs_in.hex");
fixture!(cs_709, "f46_cs_709.hex");
fixture!(cs_2020_444, "f46_cs_2020_444.hex");
fixture!(cs_fast, "f46_cs_fast.hex");
fixture!(cs_fsb, "f46_cs_fsb.hex");
fixture!(cs_clip, "f46_cs_clip.hex");
fixture!(cs_yuv2yuv, "f46_cs_yuv2yuv.hex");
fixture!(cs_prim, "f46_cs_prim.hex");
fixture!(cs_yuvj, "f46_cs_yuvj.hex");

const PRI_UNSPEC: i32 = 2;
const TRC_UNSPEC: i32 = 2;
const SPC_UNSPEC: i32 = 2;
const RNG_UNSPEC: i32 = 0;
const RNG_TV: i32 = 1;
const RNG_PC: i32 = 2;
const PRI_BT709: i32 = 1;
const PRI_BT470BG: i32 = 5;
const PRI_BT2020: i32 = 9;
const TRC_BT709: i32 = 1;
const TRC_GAMMA22: i32 = 4;
const TRC_BT470BG: i32 = 5;
const TRC_BT2020_10: i32 = 14;
const SPC_BT709: i32 = 1;
const SPC_BT470BG: i32 = 5;
const SPC_BT2020_NCL: i32 = 9;

/// Run `colorspace` over a rawvideo stream with the given input tags.
fn run_colorspace(
    spec: &str,
    in_fmt: &str,
    raw: &[u8],
    pri: i32,
    trc: i32,
    spc: i32,
    rng: i32,
) -> Vec<u8> {
    let fmt_id = fmt(in_fmt);
    let mut f = ColorSpaceFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, 64, 48);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for mut fr in frames_from_raw(fmt_id, 64, 48, raw) {
        fr.color_primaries = pri;
        fr.color_trc = trc;
        fr.colorspace = spc;
        fr.color_range = rng;
        let o = f.filter_frame(&link, fr).expect("filter");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn colorspace_to_bt709() {
    let got = run_colorspace("all=bt709", "yuv420p", &cs_in(), PRI_BT470BG, TRC_BT470BG, SPC_BT470BG, RNG_TV);
    assert_bytes_eq("colorspace bt709", &got, &cs_709());
}

#[test]
fn colorspace_to_bt2020_yuv444() {
    let got = run_colorspace("all=bt2020:format=yuv444p", "yuv420p", &cs_in(), PRI_BT709, TRC_BT709, SPC_BT709, RNG_TV);
    assert_bytes_eq("colorspace bt2020 444", &got, &cs_2020_444());
}

#[test]
fn colorspace_fast() {
    let got = run_colorspace("all=bt709:fast=1", "yuv420p", &cs_in(), PRI_BT470BG, TRC_BT470BG, SPC_BT470BG, RNG_TV);
    assert_bytes_eq("colorspace fast", &got, &cs_fast());
}

#[test]
fn colorspace_dither_fsb() {
    let got = run_colorspace("all=bt709:dither=fsb", "yuv420p", &cs_in(), PRI_BT470BG, TRC_BT470BG, SPC_BT470BG, RNG_TV);
    assert_bytes_eq("colorspace fsb", &got, &cs_fsb());
}

#[test]
fn colorspace_clip_gamut() {
    let got = run_colorspace("all=bt709:clipgamut=rgb", "yuv420p", &cs_in(), PRI_BT2020, TRC_BT2020_10, SPC_BT2020_NCL, RNG_TV);
    assert_bytes_eq("colorspace clip", &got, &cs_clip());
}

#[test]
fn colorspace_yuv2yuv_fastmode() {
    let got = run_colorspace(
        "space=bt709:range=pc:primaries=bt709:trc=bt709",
        "yuv420p",
        &cs_in(),
        PRI_BT709,
        TRC_BT709,
        SPC_BT709,
        RNG_TV,
    );
    assert_bytes_eq("colorspace yuv2yuv", &got, &cs_yuv2yuv());
}

#[test]
fn colorspace_primaries_only() {
    let got = run_colorspace(
        "primaries=bt709:space=bt470bg:trc=gamma22:range=tv",
        "yuv420p",
        &cs_in(),
        PRI_BT470BG,
        TRC_GAMMA22,
        SPC_BT470BG,
        RNG_TV,
    );
    assert_bytes_eq("colorspace primaries", &got, &cs_prim());
}

#[test]
fn colorspace_yuvj_input() {
    let got = run_colorspace("all=bt709", "yuvj420p", &cs_in(), PRI_BT470BG, TRC_BT470BG, SPC_BT470BG, RNG_PC);
    assert_bytes_eq("colorspace yuvj", &got, &cs_yuvj());
}

#[test]
fn colorspace_options() {
    assert!(ColorSpaceFilter::parse("").is_ok());
    assert!(ColorSpaceFilter::parse("foo=1").is_err());
    assert!(ColorSpaceFilter::parse("all=bogus").is_err());
    assert!(ColorSpaceFilter::parse("range=3").is_err());
    assert!(ColorSpaceFilter::parse("dither=bogus").is_err());
    assert!(ColorSpaceFilter::parse("format=bogus").is_err());
    // no output colorspace: init() fails
    let mut f = ColorSpaceFilter::parse("").unwrap();
    let link = link_for(fmt("yuv420p"), 64, 48);
    assert!(f.configure(&link).is_err());
    // odd size is rejected with PATCHWELCOME
    let mut f2 = ColorSpaceFilter::parse("all=bt709").unwrap();
    let link2 = link_for(fmt("yuv420p"), 63, 48);
    assert_eq!(f2.configure(&link2), Err(-0x4557_4150));
    // named constants and defaults
    let f3 = ColorSpaceFilter::parse("all=bt2020:wpadapt=identity:clipgamut=rgb").unwrap();
    assert_eq!((f3.user_all, f3.wp_adapt, f3.clip_gamut), (8, 2, 1));
    let f4 = ColorSpaceFilter::parse("space=gbr:range=pc:format=yuv444p").unwrap();
    assert_eq!((f4.user_csp, f4.user_rng, f4.user_format), (0, 2, fmt("yuv444p")));
    let _ = (PRI_UNSPEC, TRC_UNSPEC, SPC_UNSPEC, RNG_UNSPEC);
}

// =================================================================== lut3d

use rustmpeg_filter::filters46::Lut3dFilter;

macro_rules! text_fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> &'static str {
            include_str!(concat!("fixtures/", $file))
        }
    };
}

fixture!(l3d_rgb_in, "f46_l3d_rgb_in.hex");
fixture!(l3d_gbrp_in, "f46_l3d_gbrp_in.hex");
fixture!(l3d_rgba_in, "f46_l3d_rgba_in.hex");
fixture!(l3d_tetra, "f46_l3d_tetra.hex");
fixture!(l3d_nearest, "f46_l3d_nearest.hex");
fixture!(l3d_trilinear, "f46_l3d_trilinear.hex");
fixture!(l3d_pyramid, "f46_l3d_pyramid.hex");
fixture!(l3d_prism, "f46_l3d_prism.hex");
fixture!(l3d_gbrp, "f46_l3d_gbrp.hex");
fixture!(l3d_rgba, "f46_l3d_rgba.hex");
fixture!(l3d_dat, "f46_l3d_dat.hex");
fixture!(l3d_m3d, "f46_l3d_m3d.hex");
fixture!(l3d_csp, "f46_l3d_csp.hex");
fixture!(l3d_3dl, "f46_l3d_3dl.hex");
fixture!(l3d_identity, "f46_l3d_identity.hex");
text_fixture!(lut_cube, "f46_lut_cube.cube");
text_fixture!(lut_dat, "f46_lut_dat.dat");
text_fixture!(lut_m3d, "f46_lut_m3d.m3d");
text_fixture!(lut_csp, "f46_lut_csp.csp");
text_fixture!(lut_3dl, "f46_lut_3dl.3dl");

/// Run `lut3d` over a rawvideo stream.
fn run_lut3d(
    spec: &str,
    file: Option<(&str, &str)>,
    in_fmt: &str,
    raw: &[u8],
) -> Vec<u8> {
    let fmt_id = fmt(in_fmt);
    let mut f = Lut3dFilter::parse(spec).expect("parse");
    if let Some((name, data)) = file {
        f.load_lut(name, data.as_bytes()).expect("load lut");
    }
    let link = link_for(fmt_id, 64, 48);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt_id, 64, 48, raw) {
        let o = f.filter_frame(&link, fr).expect("filter");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn lut3d_tetrahedral_default() {
    let got = run_lut3d("file=test.cube", Some(("test.cube", lut_cube())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d tetra", &got, &l3d_tetra());
}

#[test]
fn lut3d_nearest() {
    let got = run_lut3d("file=test.cube:interp=nearest", Some(("test.cube", lut_cube())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d nearest", &got, &l3d_nearest());
}

#[test]
fn lut3d_trilinear() {
    let got = run_lut3d("file=test.cube:interp=trilinear", Some(("test.cube", lut_cube())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d trilinear", &got, &l3d_trilinear());
}

#[test]
fn lut3d_pyramid() {
    let got = run_lut3d("file=test.cube:interp=pyramid", Some(("test.cube", lut_cube())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d pyramid", &got, &l3d_pyramid());
}

#[test]
fn lut3d_prism() {
    let got = run_lut3d("file=test.cube:interp=prism", Some(("test.cube", lut_cube())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d prism", &got, &l3d_prism());
}

#[test]
fn lut3d_planar_gbrp() {
    let got = run_lut3d("file=test.cube", Some(("test.cube", lut_cube())), "gbrp", &l3d_gbrp_in());
    assert_bytes_eq("lut3d gbrp", &got, &l3d_gbrp());
}

#[test]
fn lut3d_packed_rgba() {
    let got = run_lut3d("file=test.cube", Some(("test.cube", lut_cube())), "rgba", &l3d_rgba_in());
    assert_bytes_eq("lut3d rgba", &got, &l3d_rgba());
}

#[test]
fn lut3d_dat_format() {
    let got = run_lut3d("file=test.dat", Some(("test.dat", lut_dat())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d dat", &got, &l3d_dat());
}

#[test]
fn lut3d_m3d_format() {
    let got = run_lut3d("file=test.m3d", Some(("test.m3d", lut_m3d())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d m3d", &got, &l3d_m3d());
}

#[test]
fn lut3d_csp_format() {
    let got = run_lut3d("file=test.csp", Some(("test.csp", lut_csp())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d csp", &got, &l3d_csp());
}

#[test]
fn lut3d_3dl_format() {
    let got = run_lut3d("file=test.3dl", Some(("test.3dl", lut_3dl())), "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d 3dl", &got, &l3d_3dl());
}

#[test]
fn lut3d_identity_no_file() {
    let got = run_lut3d("", None, "rgb24", &l3d_rgb_in());
    assert_bytes_eq("lut3d identity", &got, &l3d_identity());
}

#[test]
fn lut3d_options() {
    assert!(Lut3dFilter::parse("").is_ok());
    assert!(Lut3dFilter::parse("foo=1").is_err());
    assert!(Lut3dFilter::parse("interp=bogus").is_err());
    assert!(Lut3dFilter::parse("interp=5").is_err());
    let f = Lut3dFilter::parse("interp=pyramid:clut=first").unwrap();
    assert_eq!((f.interpolation, f.clut), (3, 0));
    // bad extension
    let mut f2 = Lut3dFilter::parse("file=x.txt").unwrap();
    assert!(f2.load_lut("x.txt", b"1 2 3").is_err());
}

// ================================================================= waveform

use rustmpeg_filter::filters46::WaveformFilter;

fixture!(wf_in, "f46_wf_in.hex");
fixture!(wf_in_gbrp, "f46_wf_in_gbrp.hex");
fixture!(wf_in_gray, "f46_wf_in_gray.hex");
fixture!(wf_default_out, "f46_wf_default.hex");
fixture!(wf_row_out, "f46_wf_row.hex");
fixture!(wf_flat_grat_out, "f46_wf_flat_grat.hex");
fixture!(wf_color_out, "f46_wf_color.hex");
fixture!(wf_aflat_inv_out, "f46_wf_aflat_inv.hex");
fixture!(wf_chroma_ire_out, "f46_wf_chroma_ire.hex");
fixture!(wf_xflat_out, "f46_wf_xflat.hex");
fixture!(wf_yflat_out, "f46_wf_yflat.hex");
fixture!(wf_acolor_peak_out, "f46_wf_acolor_peak.hex");
fixture!(wf_nomirror_instant_out, "f46_wf_nomirror_instant.hex");
fixture!(wf_gbrp_out, "f46_wf_gbrp.hex");
fixture!(wf_gray_out, "f46_wf_gray.hex");

/// Run `waveform` over a rawvideo stream.
fn run_waveform(spec: &str, in_fmt: &str, raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt(in_fmt);
    let mut f = WaveformFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, 32, 24);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt_id, 32, 24, raw) {
        let o = f.filter_frame(&link, fr).expect("filter");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn waveform_default() {
    let got = run_waveform("", "yuv420p", &wf_in());
    assert_bytes_eq("waveform default", &got, &wf_default_out());
}

#[test]
fn waveform_row_mode() {
    let got = run_waveform("mode=row", "yuv420p", &wf_in());
    assert_bytes_eq("waveform row", &got, &wf_row_out());
}

#[test]
fn waveform_flat_graticule() {
    let got = run_waveform("filter=flat:display=overlay:graticule=green", "yuv420p", &wf_in());
    assert_bytes_eq("waveform flat grat", &got, &wf_flat_grat_out());
}

#[test]
fn waveform_color_components() {
    let got = run_waveform("filter=color:components=7", "yuv420p", &wf_in());
    assert_bytes_eq("waveform color", &got, &wf_color_out());
}

#[test]
fn waveform_aflat_invert() {
    let got = run_waveform("filter=aflat:graticule=invert:flags=numbers+dots", "yuv420p", &wf_in());
    assert_bytes_eq("waveform aflat inv", &got, &wf_aflat_inv_out());
}

#[test]
fn waveform_chroma_ire_parade() {
    let got = run_waveform("filter=chroma:scale=ire:display=parade", "yuv420p", &wf_in());
    assert_bytes_eq("waveform chroma ire", &got, &wf_chroma_ire_out());
}

#[test]
fn waveform_xflat() {
    let got = run_waveform("filter=xflat:components=3", "yuv420p", &wf_in());
    assert_bytes_eq("waveform xflat", &got, &wf_xflat_out());
}

#[test]
fn waveform_yflat() {
    let got = run_waveform("filter=yflat:components=3", "yuv420p", &wf_in());
    assert_bytes_eq("waveform yflat", &got, &wf_yflat_out());
}

#[test]
fn waveform_acolor_peak() {
    let got = run_waveform("filter=acolor:components=3:envelope=peak", "yuv420p", &wf_in());
    assert_bytes_eq("waveform acolor peak", &got, &wf_acolor_peak_out());
}

#[test]
fn waveform_no_mirror_instant() {
    let got = run_waveform("mirror=0:envelope=instant", "yuv420p", &wf_in());
    assert_bytes_eq("waveform nomirror", &got, &wf_nomirror_instant_out());
}

#[test]
fn waveform_gbrp_input() {
    let got = run_waveform("", "gbrp", &wf_in_gbrp());
    assert_bytes_eq("waveform gbrp", &got, &wf_gbrp_out());
}

#[test]
fn waveform_gray_input() {
    let got = run_waveform("", "gray", &wf_in_gray());
    assert_bytes_eq("waveform gray", &got, &wf_gray_out());
}

#[test]
fn waveform_options() {
    assert!(WaveformFilter::parse("").is_ok());
    assert!(WaveformFilter::parse("foo=1").is_err());
    assert!(WaveformFilter::parse("mode=bogus").is_err());
    assert!(WaveformFilter::parse("components=0").is_err());
    assert!(WaveformFilter::parse("components=16").is_err());
    let f = WaveformFilter::parse("m=row:i=0.5:d=parade:c=7:e=peak:f=flat:g=orange:o=0.1:fl=numbers+dots:s=ire:b=0.2:t0=0.5:t1=-0.5:fm=size:input=all").unwrap();
    assert_eq!(f.mode, 0);
    assert_eq!(f.display, 2);
    assert_eq!(f.pcomp, 7);
    assert_eq!(f.envelope, 2);
    assert_eq!(f.filter, 1);
    assert_eq!(f.graticule, 2);
    assert_eq!(f.flags, 3);
    assert_eq!(f.scale, 2);
    assert_eq!(f.fitmode, 1);
    assert_eq!(f.input, 0);
    assert_eq!(f.ftint, [0.5, -0.5]);
    // formats follow the filter selection
    let g = WaveformFilter::parse("filter=color").unwrap();
    assert!(g.in_formats().contains(&fmt("gbrp")));
    let h = WaveformFilter::parse("filter=flat").unwrap();
    assert!(!h.in_formats().contains(&fmt("gbrp")));
}

fixture!(wf_aflat_plain_out, "f46_wf_aflat_plain.hex");

#[test]
fn waveform_aflat_plain() {
    let got = run_waveform("filter=aflat", "yuv420p", &wf_in());
    assert_bytes_eq("waveform aflat plain", &got, &wf_aflat_plain_out());
}

// =================================================================== xfade

use rustmpeg_filter::filters46::{XfadeFilter, XFADE_TRANSITION_NAMES};

fixture!(xf_a, "f46_xf_a.hex");
fixture!(xf_b, "f46_xf_b.hex");
fixture!(xf_fade, "f46_xf_fade.hex");
fixture!(xf_wipeleft, "f46_xf_wipeleft.hex");
fixture!(xf_slideleft, "f46_xf_slideleft.hex");
fixture!(xf_circlecrop, "f46_xf_circlecrop.hex");
fixture!(xf_distance, "f46_xf_distance.hex");
fixture!(xf_fadeblack, "f46_xf_fadeblack.hex");
fixture!(xf_radial, "f46_xf_radial.hex");
fixture!(xf_circleopen, "f46_xf_circleopen.hex");
fixture!(xf_dissolve, "f46_xf_dissolve.hex");
fixture!(xf_pixelize, "f46_xf_pixelize.hex");
fixture!(xf_hlslice, "f46_xf_hlslice.hex");
fixture!(xf_hblur, "f46_xf_hblur.hex");
fixture!(xf_fadegrays, "f46_xf_fadegrays.hex");
fixture!(xf_wipetl, "f46_xf_wipetl.hex");
fixture!(xf_squeezeh, "f46_xf_squeezeh.hex");
fixture!(xf_zoomin, "f46_xf_zoomin.hex");
fixture!(xf_fadefast, "f46_xf_fadefast.hex");
fixture!(xf_hlwind, "f46_xf_hlwind.hex");
fixture!(xf_coverleft, "f46_xf_coverleft.hex");
fixture!(xf_revealup, "f46_xf_revealup.hex");

/// Run `xfade` over two rawvideo streams.
fn run_xfade(spec: &str, a_raw: &[u8], b_raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt("yuv444p");
    let mut f = XfadeFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, 32, 24);
    f.configure(&link).expect("configure");
    let a = frames_from_raw(fmt_id, 32, 24, a_raw);
    let b = frames_from_raw(fmt_id, 32, 24, b_raw);
    let out = f.run(a, b).expect("run");
    let mut bytes = Vec::new();
    for fr in out {
        bytes.extend_from_slice(&frame_to_raw(&fr));
    }
    bytes
}

fn xfade_case(tr: &str, want: &[u8]) {
    let spec = format!("transition={tr}:duration=0.6:offset=0.4");
    let got = run_xfade(&spec, &xf_a(), &xf_b());
    assert_bytes_eq(&format!("xfade {tr}"), &got, want);
}

#[test]
fn xfade_fade() {
    xfade_case("fade", &xf_fade());
}

#[test]
fn xfade_wipeleft() {
    xfade_case("wipeleft", &xf_wipeleft());
}

#[test]
fn xfade_slideleft() {
    xfade_case("slideleft", &xf_slideleft());
}

#[test]
fn xfade_circlecrop() {
    xfade_case("circlecrop", &xf_circlecrop());
}

#[test]
fn xfade_distance() {
    xfade_case("distance", &xf_distance());
}

#[test]
fn xfade_fadeblack() {
    xfade_case("fadeblack", &xf_fadeblack());
}

#[test]
fn xfade_radial() {
    xfade_case("radial", &xf_radial());
}

#[test]
fn xfade_circleopen() {
    xfade_case("circleopen", &xf_circleopen());
}

#[test]
fn xfade_dissolve() {
    xfade_case("dissolve", &xf_dissolve());
}

#[test]
fn xfade_pixelize() {
    xfade_case("pixelize", &xf_pixelize());
}

#[test]
fn xfade_hlslice() {
    xfade_case("hlslice", &xf_hlslice());
}

#[test]
fn xfade_hblur() {
    xfade_case("hblur", &xf_hblur());
}

#[test]
fn xfade_fadegrays() {
    xfade_case("fadegrays", &xf_fadegrays());
}

#[test]
fn xfade_wipetl() {
    xfade_case("wipetl", &xf_wipetl());
}

#[test]
fn xfade_squeezeh() {
    xfade_case("squeezeh", &xf_squeezeh());
}

#[test]
fn xfade_zoomin() {
    xfade_case("zoomin", &xf_zoomin());
}

#[test]
fn xfade_fadefast() {
    xfade_case("fadefast", &xf_fadefast());
}

#[test]
fn xfade_hlwind() {
    xfade_case("hlwind", &xf_hlwind());
}

#[test]
fn xfade_coverleft() {
    xfade_case("coverleft", &xf_coverleft());
}

#[test]
fn xfade_revealup() {
    xfade_case("revealup", &xf_revealup());
}

#[test]
fn xfade_options() {
    assert!(XfadeFilter::parse("").is_ok());
    assert!(XfadeFilter::parse("foo=1").is_err());
    assert!(XfadeFilter::parse("transition=bogus").is_err());
    assert!(XfadeFilter::parse("transition=60").is_err());
    assert!(XfadeFilter::parse("duration=1s").is_ok());
    let f = XfadeFilter::parse("transition=wipeleft:duration=0.5:offset=0.25").unwrap();
    assert_eq!(f.transition, 1);
    assert_eq!((f.duration, f.offset), (500_000, 250_000));
    assert_eq!(XFADE_TRANSITION_NAMES.len(), 58);
}

fixture!(xf_custom1, "f46_xf_custom1.hex");
fixture!(xf_custom2, "f46_xf_custom2.hex");

#[test]
fn xfade_custom_expr() {
    let spec = "transition=custom:duration=0.6:offset=0.4:expr='if(gt(a0(X,Y),b0(X,Y)),A,B)'";
    let got = run_xfade(spec, &xf_a(), &xf_b());
    assert_bytes_eq("xfade custom1", &got, &xf_custom1());
    let spec = "transition=custom:duration=0.6:offset=0.4:expr='A*P+B*(1-P)'";
    let got = run_xfade(spec, &xf_a(), &xf_b());
    assert_bytes_eq("xfade custom2", &got, &xf_custom2());
}

fixture!(cs_in444, "f46_cs_in444.hex");
fixture!(cs_passthrough, "f46_cs_passthrough.hex");

#[test]
fn colorspace_yuv2yuv_passthrough() {
    let got = run_colorspace(
        "all=bt709",
        "yuv444p",
        &cs_in444(),
        PRI_BT709,
        TRC_BT709,
        SPC_BT709,
        RNG_TV,
    );
    assert_bytes_eq("colorspace passthrough", &got, &cs_passthrough());
}
