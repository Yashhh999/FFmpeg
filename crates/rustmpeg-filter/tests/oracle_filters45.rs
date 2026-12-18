//! Oracle differential for the filters45 filters (zoompan, tonemap, sab,
//! signature, datascope/pixscope/oscilloscope).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w106_filters45` from pinned
//! rawvideo inputs (testsrc2, rate 5), every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and explicit filter graphs.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata/file-export cases (`signature`) compare the exported payload.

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

use rustmpeg_filter::filters45::{run_stream, StreamFilter, ZoompanFilter};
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

macro_rules! text_fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> &'static str {
            include_str!(concat!("fixtures/", $file))
        }
    };
}

// inputs
fixture!(in_yuv420p_64, "f45_in_yuv420p_64x48_4f.hex");
fixture!(in_yuv444p_64, "f45_in_yuv444p_64x48_4f.hex");


// zoompan outputs
fixture!(zp_1, "f45_zp_1.hex");
fixture!(zp_2, "f45_zp_2.hex");
fixture!(zp_3, "f45_zp_3.hex");
fixture!(zp_444in, "f45_zp_444in.hex");

fixture!(zp_fix, "f45_zp_fix.hex");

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

/// Run a stream filter over a rawvideo input stream and concatenate output.
fn run_raw<F: StreamFilter + ?Sized>(
    f: &mut F,
    in_fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(in_fmt, w, h);
    f.configure(&link).expect("configure");
    let frames = frames_from_raw(in_fmt, w, h, raw);
    let out = run_stream(f, &link, frames).expect("run");
    let mut bytes = Vec::new();
    for fr in out {
        bytes.extend_from_slice(&frame_to_raw(&fr));
    }
    bytes
}

// ================================================================ zoompan

fn run_zoompan(spec: &str, out_fmt: Option<i32>, raw: &[u8]) -> Vec<u8> {
    run_zoompan_fmt(spec, out_fmt, fmt("yuv420p"), raw)
}

fn run_zoompan_fmt(spec: &str, out_fmt: Option<i32>, in_fmt: i32, raw: &[u8]) -> Vec<u8> {
    let mut f = ZoompanFilter::parse(spec).expect("parse");
    f.out_format = out_fmt;
    run_raw(&mut *f, in_fmt, 64, 48, raw)
}

#[test]
fn zoompan_defaults_and_vars() {
    let got = run_zoompan("z=1.2:x=10:y=5:d=2:s=32x24:fps=5", None, &in_yuv420p_64());
    assert_bytes_eq("zoompan basic", &got, &zp_1());
}

#[test]
fn zoompan_expression_state() {
    let got = run_zoompan(
        "z='if(lte(on,1),1,min(zoom+0.0015,1.5))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=3:s=32x24:fps=5",
        None,
        &in_yuv420p_64(),
    );
    assert_bytes_eq("zoompan state", &got, &zp_2());
}

#[test]
fn zoompan_upscale() {
    let got = run_zoompan("z=1.5:x=20:y=10:d=1:s=48x36:fps=5", None, &in_yuv420p_64());
    assert_bytes_eq("zoompan upscale", &got, &zp_3());
}

#[test]
fn zoompan_yuv444p() {
    let got = run_zoompan_fmt("z=1.3:x=5:y=5:d=2:s=32x24:fps=5", None, fmt("yuv444p"), &in_yuv444p_64());
    assert_bytes_eq("zoompan 444", &got, &zp_444in());
}

#[test]
fn zoompan_fixed_zoom_odd_source() {
    let got = run_zoompan("z=1.0015:x=0:y=0:d=1:s=32x24:fps=5", None, &in_yuv420p_64());
    assert_bytes_eq("zoompan fixed", &got, &zp_fix());
}

#[test]
fn zoompan_options() {
    assert!(ZoompanFilter::parse("").is_ok());
    assert!(ZoompanFilter::parse("foo=1").is_err());
    assert!(ZoompanFilter::parse("s=bogus").is_err());
    assert!(ZoompanFilter::parse("fps=0").is_err());
    let f = ZoompanFilter::parse("s=hd720:fps=30000/1001").unwrap();
    assert_eq!((f.w, f.h), (1280, 720));
    assert_eq!(f.framerate, AVRational::new(30000, 1001));
    assert_eq!(ZoompanFilter::formats().len(), 17);
}

// ================================================================ tonemap

use rustmpeg_filter::filters45::TonemapFilter;

fixture!(in_gbrpf32_32, "f45_in_gbrpf32_32x24_3f.hex");
fixture!(in_gbrapf32_32, "f45_in_gbrapf32_32x24_3f.hex");
fixture!(tm_none, "f45_tm_none.hex");
fixture!(tm_lin, "f45_tm_lin.hex");
fixture!(tm_hable, "f45_tm_hable.hex");
fixture!(tm_rein, "f45_tm_rein.hex");
fixture!(tm_rein05, "f45_tm_rein05.hex");
fixture!(tm_mob, "f45_tm_mob.hex");
fixture!(tm_clip, "f45_tm_clip.hex");
fixture!(tm_gamma, "f45_tm_gamma.hex");
fixture!(tm_peak, "f45_tm_peak.hex");
fixture!(tm_desat_nocsp, "f45_tm_desat_nocsp.hex");
fixture!(tm_desat709, "f45_tm_desat709.hex");
fixture!(tm_alpha, "f45_tm_alpha.hex");

fn run_tonemap(
    spec: &str,
    fmt_name: &str,
    raw: &[u8],
    colorspace: i32,
    color_trc: i32,
) -> (Vec<u8>, Vec<String>) {
    let fmt_id = fmt(fmt_name);
    let mut flt = TonemapFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, 32, 24);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for mut f in frames_from_raw(fmt_id, 32, 24, raw) {
        f.colorspace = colorspace;
        f.color_trc = color_trc;
        let o = flt.filter_frame(&link, f).expect("filter");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    (out, flt.logs.clone())
}

const TRC_UNSPEC: i32 = 2;
const TRC_LINEAR: i32 = 8;
const SPC_UNSPEC: i32 = 2;
const SPC_GBR: i32 = 0;
const SPC_BT709: i32 = 1;

#[test]
fn tonemap_default_none() {
    let (got, logs) = run_tonemap("", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap none", &got, &tm_none());
    // AV_LOG_SKIP_REPEATED collapses the per-frame repeats.
    let mut collapsed: Vec<String> = Vec::new();
    for l in logs {
        if collapsed.last() != Some(&l) {
            collapsed.push(l);
        }
    }
    assert_eq!(collapsed, vec!["Untagged transfer, assuming linear light."]);
}

#[test]
fn tonemap_linear() {
    let (got, _) = run_tonemap("linear:param=2", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap linear", &got, &tm_lin());
}

#[test]
fn tonemap_hable() {
    let (got, _) = run_tonemap("hable", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap hable", &got, &tm_hable());
}

#[test]
fn tonemap_reinhard_default_param() {
    let (got, _) = run_tonemap("reinhard", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap reinhard", &got, &tm_rein());
}

#[test]
fn tonemap_reinhard_param() {
    let (got, _) = run_tonemap("reinhard:param=0.5", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap reinhard param", &got, &tm_rein05());
}

#[test]
fn tonemap_mobius() {
    let (got, _) = run_tonemap("mobius", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap mobius", &got, &tm_mob());
}

#[test]
fn tonemap_clip() {
    let (got, _) = run_tonemap("clip:param=1.5", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap clip", &got, &tm_clip());
}

#[test]
fn tonemap_gamma() {
    let (got, _) = run_tonemap("gamma:param=2", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap gamma", &got, &tm_gamma());
}

#[test]
fn tonemap_peak_override() {
    let (got, _) = run_tonemap("linear:peak=4:desat=0", "gbrpf32le", &in_gbrpf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap peak", &got, &tm_peak());
}

#[test]
fn tonemap_desat_without_colorspace() {
    let (got, _) = run_tonemap("linear:desat=1", "gbrpf32le", &in_gbrpf32_32(), SPC_UNSPEC, TRC_UNSPEC);
    assert_bytes_eq("tonemap desat no csp", &got, &tm_desat_nocsp());
}

#[test]
fn tonemap_desat_bt709() {
    let (got, _) = run_tonemap("linear:param=2:desat=1", "gbrpf32le", &in_gbrpf32_32(), SPC_BT709, TRC_LINEAR);
    assert_bytes_eq("tonemap desat 709", &got, &tm_desat709());
}

#[test]
fn tonemap_alpha() {
    let (got, _) = run_tonemap("linear:param=2", "gbrapf32le", &in_gbrapf32_32(), SPC_GBR, TRC_UNSPEC);
    assert_bytes_eq("tonemap alpha", &got, &tm_alpha());
}

#[test]
fn tonemap_options() {
    assert!(TonemapFilter::parse("").is_ok());
    assert!(TonemapFilter::parse("foo=1").is_err());
    assert!(TonemapFilter::parse("tonemap=bogus").is_err());
    assert!(TonemapFilter::parse("param=0").is_err());
    assert_eq!(TonemapFilter::formats(), vec![fmt("gbrpf32le"), fmt("gbrapf32le")]);
}

// ==================================================================== sab

use rustmpeg_filter::filters45::SabFilter;

fixture!(sab_default, "f45_sab_default.hex");
fixture!(sab_opts, "f45_sab_opts.hex");
fixture!(sab_lpfr2, "f45_sab_lpfr2.hex");
fixture!(sab_lpfr01, "f45_sab_lpfr01.hex");

fn run_sab(spec: &str, raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt("yuv420p");
    let mut flt = SabFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, 64, 48);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for f in frames_from_raw(fmt_id, 64, 48, raw) {
        let o = flt.filter_frame(&link, f).expect("filter");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn sab_default_case() {
    let got = run_sab("", &in_yuv420p_64());
    assert_bytes_eq("sab default", &got, &sab_default());
}

#[test]
fn sab_all_options_case() {
    let got = run_sab("lr=2:lpfr=1.5:ls=30:cr=1.2:cpfr=0.8:cs=20", &in_yuv420p_64());
    assert_bytes_eq("sab options", &got, &sab_opts());
}

#[test]
fn sab_prefilter_radius_2_case() {
    let got = run_sab("lpfr=2.0", &in_yuv420p_64());
    assert_bytes_eq("sab lpfr2", &got, &sab_lpfr2());
}

#[test]
fn sab_prefilter_radius_01_case() {
    let got = run_sab("lpfr=0.1", &in_yuv420p_64());
    assert_bytes_eq("sab lpfr01", &got, &sab_lpfr01());
}

#[test]
fn sab_option_parse() {
    assert!(SabFilter::parse("").is_ok());
    assert!(SabFilter::parse("foo=1").is_err());
    assert!(SabFilter::parse("lr=0").is_err());
    assert!(SabFilter::parse("cs=101").is_err());
    assert_eq!(SabFilter::formats().len(), 5);
}

fixture!(sab_l1_p01_s1, "f45_sab_l1_p01_s1.hex");
fixture!(sab_l01_p1_s1, "f45_sab_l01_p1_s1.hex");
fixture!(sab_l1_p1_s1, "f45_sab_l1_p1_s1.hex");

#[test]
fn sab_pre_identity() {
    let got = run_sab("lr=1:lpfr=0.1:ls=1", &in_yuv420p_64());
    assert_bytes_eq("sab l1 p01 s1", &got, &sab_l1_p01_s1());
}

#[test]
fn sab_radius_identity() {
    let got = run_sab("lr=0.1:lpfr=1:ls=1", &in_yuv420p_64());
    assert_bytes_eq("sab l01 p1 s1", &got, &sab_l01_p1_s1());
}

#[test]
fn sab_l1p1s1() {
    let got = run_sab("lr=1:lpfr=1:ls=1", &in_yuv420p_64());
    assert_bytes_eq("sab l1 p1 s1", &got, &sab_l1_p1_s1());
}

// =============================================================== signature

use rustmpeg_filter::filters45::SignatureFilter;

fixture!(in_gray_48, "f45_in_gray_48x40_50f.hex");
fixture!(sig_bin_48, "f45_sig_bin_48x40.hex");
text_fixture!(sig_xml_48, "f45_sig_xml_48x40.txt");
fixture!(sig_bin_yuv, "f45_sig_bin_yuv.hex");

fn run_signature(spec: &str, fmt_name: &str, w: i32, h: i32, raw: &[u8]) -> SignatureFilter {
    let fmt_id = fmt(fmt_name);
    let mut flt = SignatureFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, w, h);
    flt.configure(&link).expect("configure");
    for f in frames_from_raw(fmt_id, w, h, raw) {
        let _ = flt.filter_frame(&link, f).expect("filter");
    }
    flt.finish().expect("finish");
    *flt
}

#[test]
fn signature_binary_48x40() {
    let f = run_signature(
        "detectmode=full:filename=out.dat",
        "gray",
        48,
        40,
        &in_gray_48(),
    );
    assert_bytes_eq("signature bin", f.binary_payload.as_ref().unwrap(), &sig_bin_48());
}

#[test]
fn signature_xml_48x40() {
    let f = run_signature(
        "detectmode=full:filename=out.xml:format=xml",
        "gray",
        48,
        40,
        &in_gray_48(),
    );
    // The oracle file was written in C text mode on Windows (CRLF); the
    // in-memory payload uses the LF the format string contains.
    assert_eq!(
        f.xml_payload.as_deref().unwrap(),
        sig_xml_48().replace("\r\n", "\n")
    );
}

#[test]
fn signature_binary_yuv420p() {
    let f = run_signature(
        "detectmode=full:filename=out.dat",
        "yuv420p",
        64,
        48,
        &in_yuv420p_64(),
    );
    assert_bytes_eq("signature yuv", f.binary_payload.as_ref().unwrap(), &sig_bin_yuv());
}

#[test]
fn signature_options() {
    assert!(SignatureFilter::parse("").is_ok());
    assert!(SignatureFilter::parse("foo=1").is_err());
    assert!(SignatureFilter::parse("detectmode=bogus").is_err());
    assert!(SignatureFilter::parse("th_it=2").is_err());
    assert!(SignatureFilter::parse("nb_inputs=2:filename=out.dat").is_err());
    assert!(SignatureFilter::parse("nb_inputs=2:filename=out%d.dat").is_ok());
    assert_eq!(SignatureFilter::formats().len(), 14);
}





#[test]
fn signature_lookup_full() {
    let base = in_gray_48();
    // second stream: frames 5..49 followed by five copies of frame 49
    let fs = 48 * 40;
    let n = base.len() / fs;
    let mut shifted = Vec::with_capacity(base.len());
    for i in 5..n {
        shifted.extend_from_slice(&base[i * fs..(i + 1) * fs]);
    }
    for _ in 0..5 {
        shifted.extend_from_slice(&base[(n - 1) * fs..n * fs]);
    }
    let a = run_signature("detectmode=full", "gray", 48, 40, &base);
    let b = run_signature("detectmode=full", "gray", 48, 40, &shifted);
    let m = a.lookup_signatures(&b.sc, 1);
    assert_ne!(m.score, 0);
    assert_eq!(m.whole, 1);
    assert_eq!(m.matchframes, 45);
    // the oracle log prints pts * time_base (1/5 here)
    assert_eq!(a.sc.finesiglist[m.first].pts, 6);
    assert_eq!(b.sc.finesiglist[m.second].pts, 1);
}

// ============================================================= datascope

use rustmpeg_filter::filters45::{
    DatascopeFilter, OscilloscopeFilter, PixscopeFilter,
};

fixture!(in_rgb24_64, "f45_in_rgb24_64x48_2f.hex");
fixture!(ds_mono, "f45_ds_mono.hex");
fixture!(ds_color, "f45_ds_color.hex");
fixture!(ds_color2, "f45_ds_color2.hex");
fixture!(ds_axis, "f45_ds_axis.hex");
fixture!(ds_dec, "f45_ds_dec.hex");
fixture!(ds_comp1, "f45_ds_comp1.hex");
fixture!(ds_xy, "f45_ds_xy.hex");
fixture!(ds_rgb_color, "f45_ds_rgb_color.hex");
fixture!(os_default, "f45_os_default.hex");
fixture!(os_custom, "f45_os_custom.hex");
fixture!(os_rgb, "f45_os_rgb.hex");

fn run_one<F: rustmpeg_filter::graph::FilterInstance>(
    f: &mut F,
    fmt_name: &str,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let link = link_for(fmt_id, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt_id, w, h, raw) {
        let o = f.filter_frame(&link, fr).expect("filter");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

fn run_datascope(spec: &str, fmt_name: &str, raw: &[u8]) -> Vec<u8> {
    let mut f = DatascopeFilter::parse(spec).expect("parse");
    run_one(&mut *f, fmt_name, 64, 48, raw)
}

fn run_oscilloscope(spec: &str, fmt_name: &str, raw: &[u8]) -> Vec<u8> {
    let mut f = OscilloscopeFilter::parse(spec).expect("parse");
    run_one(&mut *f, fmt_name, 64, 48, raw)
}

#[test]
fn datascope_mono() {
    let got = run_datascope("s=64x48", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope mono", &got, &ds_mono());
}

#[test]
fn datascope_color() {
    let got = run_datascope("s=64x48:mode=color", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope color", &got, &ds_color());
}

#[test]
fn datascope_color2() {
    let got = run_datascope("s=64x48:mode=color2", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope color2", &got, &ds_color2());
}

#[test]
fn datascope_axis() {
    let got = run_datascope("s=64x48:axis=1", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope axis", &got, &ds_axis());
}

#[test]
fn datascope_dec() {
    let got = run_datascope("s=64x48:format=dec", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope dec", &got, &ds_dec());
}

#[test]
fn datascope_components() {
    let got = run_datascope("s=64x48:components=1", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope comp1", &got, &ds_comp1());
}

#[test]
fn datascope_xy_opacity() {
    let got = run_datascope("s=64x48:x=3:y=2:opacity=0.4", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("datascope xy", &got, &ds_xy());
}

#[test]
fn datascope_rgb24() {
    let got = run_datascope("s=64x48:mode=color", "rgb24", &in_rgb24_64());
    assert_bytes_eq("datascope rgb24", &got, &ds_rgb_color());
}

#[test]
fn oscilloscope_default() {
    let got = run_oscilloscope("", "yuv420p", &in_yuv420p_64());
    assert_bytes_eq("oscilloscope default", &got, &os_default());
}

#[test]
fn oscilloscope_custom() {
    let got = run_oscilloscope(
        "x=0.2:y=0.3:s=0.5:t=0.2:o=0.5:tx=0.1:ty=0.7:tw=0.5:th=0.2:c=3:g=0:st=0:sc=0",
        "yuv420p",
        &in_yuv420p_64(),
    );
    assert_bytes_eq("oscilloscope custom", &got, &os_custom());
}

#[test]
fn oscilloscope_rgb24() {
    let got = run_oscilloscope("", "rgb24", &in_rgb24_64());
    assert_bytes_eq("oscilloscope rgb24", &got, &os_rgb());
}

#[test]
fn datascope_options() {
    assert!(DatascopeFilter::parse("").is_ok());
    assert!(DatascopeFilter::parse("foo=1").is_err());
    assert!(DatascopeFilter::parse("mode=bogus").is_err());
    assert!(DatascopeFilter::parse("components=0").is_err());
    assert!(OscilloscopeFilter::parse("c=16").is_err());
    assert!(PixscopeFilter::parse("w=0").is_err());
}

fixture!(ps_default, "f45_ps_default.hex");

/// The synthetic 640x480 GRAY8 input the pixscope oracle was generated from.
fn synth_640x480() -> Vec<u8> {
    let (w, h) = (640usize, 480usize);
    let mut b = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            b[y * w + x] = (((x * 3 + y * 5) ^ (x >> 3)) & 0xFF) as u8;
        }
    }
    b
}

#[test]
fn pixscope_default() {
    let fmt_id = fmt("gray");
    let mut f = PixscopeFilter::parse("").expect("parse");
    let link = link_for(fmt_id, 640, 480);
    f.configure(&link).expect("configure");
    let frame = video_frame(fmt_id, 640, 480, &synth_640x480());
    let out = f.filter_frame(&link, frame).expect("filter");
    assert_bytes_eq("pixscope", &frame_to_raw(&out), &ps_default());
}
