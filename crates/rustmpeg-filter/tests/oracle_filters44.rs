//! Oracle differential for the filters44 filters (grayworld, find_rect,
//! cover_rect, paletteuse, latticepal).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w105_filters44` from pinned
//! rawvideo inputs (testsrc2, rate 5, 4 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and explicit
//! filter graphs. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly
//! (PAL8 streams include the 1024-byte palette after every index plane).
//! Metadata-filter cases (`find_rect`) compare every `lavfi.rect.*` frame
//! metadata entry and the collapsed `av_log` lines.
//!
//! Reproducing commands (the rawvideo demuxer options are `-f rawvideo
//! -pix_fmt F -s WxH -r 5`):
//!
//! * grayworld: `-i in -vf grayworld -f rawvideo -pix_fmt gbrpf32le -`.
//! * find_rect: `-i in -vf "find_rect=object=obj.pgm[,metadata=mode=print]"
//!   -f null -` (the object is a GRAY8 crop of the first frame).
//! * cover_rect: `-i in -vf
//!   "find_rect=object=obj.pgm,cover_rect[=cover=cover.jpg]:mode=MODE"
//!   -f rawvideo -pix_fmt yuv420p -` (cover.jpg decodes to YUVJ420P).
//! * paletteuse: `-i main.rgb32 -i pal.rgb32 -filter_complex
//!   "[0][1]paletteuse=..." -f rawvideo -pix_fmt pal8 -` (the palette is a
//!   16x16 RGB32 frame).
//! * latticepal: `-i in -vf "latticepal=..." -f rawvideo -pix_fmt pal8 -`.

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

use rustmpeg_filter::filters44::{
    run_stream, CoverRectFilter, FindRectFilter, GrayWorldFilter, LatticePalFilter, PaletteUseFilter,
    DIFF_MODE_RECTANGLE, DITHERING_ATKINSON, DITHERING_BAYER, DITHERING_BURKES,
    DITHERING_HECKBERT, DITHERING_NONE, DITHERING_SIERRA2, DITHERING_SIERRA3,
    LATTICE_DITHERING_BAYER, LATTICE_DITHERING_FLOYD_STEINBERG, LATTICE_DITHERING_NONE,
    REFINE_BATCHED, REFINE_FULL, REFINE_RESIDUAL,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVRational, av_pix_fmt_desc_get};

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
fixture!(in_yuv420p_56, "f44_in_yuv420p_56x44_4f.hex");
fixture!(in_rgb24_64, "f44_in_rgb24_64x48_4f.hex");
fixture!(in_rgba_64, "f44_in_rgba_64x48_4f.hex");
fixture!(in_bgra_64, "f44_in_bgra_64x48_4f.hex");
fixture!(in_gbrpf32_32, "f44_in_gbrpf32_32x24_3f.hex");
fixture!(in_gbrapf32_32, "f44_in_gbrapf32_32x24_3f.hex");
fixture!(obj2_gray, "f44_obj2_gray_16x12.hex");
fixture!(wrong_gray, "f44_wrong_gray_16x12.hex");
fixture!(cover_yuvj420p, "f44_cover_yuvj420p_16x12.hex");
fixture!(pal_bgra, "f44_pal_bgra.hex");
fixture!(pal_trans_bgra, "f44_pal_trans_bgra.hex");
fixture!(pal_unique_bgra, "f44_pal_unique_bgra.hex");

// grayworld outputs
fixture!(gw_default, "f44_gw_default.hex");
fixture!(gw_alpha, "f44_gw_alpha.hex");

// rect outputs
fixture!(cover_blur, "f44_cover_blur.hex");
fixture!(cover_cover, "f44_cover_cover.hex");
text_fixture!(find_default, "f44_find_default.txt");
text_fixture!(find_mipmaps1, "f44_find_mipmaps1.txt");
text_fixture!(find_box, "f44_find_box.txt");
text_fixture!(find_wrong, "f44_find_wrong.txt");
text_fixture!(find_badbox, "f44_find_badbox.txt");
text_fixture!(find_discard, "f44_find_discard.txt");

// paletteuse outputs
fixture!(pu_default, "f44_pu_default.hex");
fixture!(pu_none, "f44_pu_none.hex");
fixture!(pu_bayer0, "f44_pu_bayer0.hex");
fixture!(pu_bayer5, "f44_pu_bayer5.hex");
fixture!(pu_fs, "f44_pu_fs.hex");
fixture!(pu_s2, "f44_pu_s2.hex");
fixture!(pu_s3, "f44_pu_s3.hex");
fixture!(pu_burkes, "f44_pu_burkes.hex");
fixture!(pu_atk, "f44_pu_atk.hex");
fixture!(pu_heck, "f44_pu_heck.hex");
fixture!(pu_new, "f44_pu_new.hex");
fixture!(pu_diffrect, "f44_pu_diffrect.hex");
fixture!(pu_trans, "f44_pu_trans.hex");
fixture!(pu_trans0u, "f44_pu_trans0u.hex");

// latticepal outputs
fixture!(lp_default, "f44_lp_default.hex");
fixture!(lp_d10, "f44_lp_d10.hex");
fixture!(lp_mc8, "f44_lp_mc8.hex");
fixture!(lp_bayer, "f44_lp_bayer.hex");
fixture!(lp_blue, "f44_lp_blue.hex");
fixture!(lp_fs, "f44_lp_fs.hex");
fixture!(lp_ref_full, "f44_lp_ref_full.hex");
fixture!(lp_ref_res, "f44_lp_ref_res.hex");
fixture!(lp_ref_bat, "f44_lp_ref_bat.hex");
fixture!(lp_alpha, "f44_lp_alpha.hex");
fixture!(lp_f1_single, "f44_lp_f1_single.hex");
fixture!(lp_none, "f44_lp_none.hex");
fixture!(in_rgb_f0, "f44_in_rgb_f0.hex");
fixture!(in_rgb_f1, "f44_in_rgb_f1.hex");
fixture!(lp_f0_rf, "f44_lp_f0_rf.hex");
fixture!(lp_f1_rf, "f44_lp_f1_rf.hex");

// ------------------------------------------------------- frame plumbing

fn fmt(name: &str) -> i32 {
    av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown format {name}"))
}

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
    if f.format == AV_PIX_FMT_PAL8 {
        return pal8_to_raw(f);
    }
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

/// PAL8 rawvideo: index rows ++ the 1024-byte palette.
fn pal8_to_raw(f: &AVFrame) -> Vec<u8> {
    assert_eq!(f.format, AV_PIX_FMT_PAL8);
    let w = f.width.max(0) as usize;
    let h = f.height.max(0) as usize;
    let ls = f.linesize[0].max(0) as usize;
    let idx = f.plane(0);
    let mut out = Vec::new();
    for y in 0..h {
        out.extend_from_slice(&idx[y * ls..y * ls + w]);
    }
    out.extend_from_slice(&f.plane(1)[..1024]);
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

fn metadata_entries(f: &AVFrame) -> Vec<(String, String)> {
    f.metadata
        .as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

/// Collapse consecutive duplicate log lines (the AV_LOG_SKIP_REPEATED view).
fn collapse(logs: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in logs {
        if out.last() != Some(l) {
            out.push(l.clone());
        }
    }
    out
}

// =============================================================== grayworld

fn run_grayworld(spec: &str, fmt_name: &str, w: i32, h: i32, raw: &[u8], shared: bool) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let mut flt = GrayWorldFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for f in frames_from_raw(fmt_id, w, h, raw) {
        if shared {
            // Keep a second reference so the frame is not writable, forcing
            // the copy path (`in != out`).
            let keep = f.clone_ref();
            let o = flt.filter_frame(&link, f).expect("filter");
            out.extend_from_slice(&frame_to_raw(&o));
            drop(keep);
        } else {
            let o = flt.filter_frame(&link, f).expect("filter");
            out.extend_from_slice(&frame_to_raw(&o));
        }
    }
    out
}

#[test]
fn grayworld_default() {
    let got = run_grayworld("", "gbrpf32le", 32, 24, &in_gbrpf32_32(), false);
    assert_bytes_eq("grayworld", &got, &gw_default());
}

#[test]
fn grayworld_alpha_copy_path() {
    let got = run_grayworld("", "gbrapf32le", 32, 24, &in_gbrapf32_32(), true);
    assert_bytes_eq("grayworld alpha", &got, &gw_alpha());
}

#[test]
fn grayworld_options() {
    assert!(GrayWorldFilter::parse("").is_ok());
    assert!(GrayWorldFilter::parse("foo=1").is_err());
    let mut f = GrayWorldFilter::parse("").unwrap();
    assert!(f.configure(&link_for(fmt("yuv420p"), 32, 24)).is_err());
    assert!(f.configure(&link_for(fmt("gbrpf32le"), 32, 24)).is_ok());
    assert_eq!(GrayWorldFilter::formats(), vec![fmt("gbrpf32le"), fmt("gbrapf32le")]);
}

// ================================================================ find_rect

#[derive(Debug, Default)]
struct FindFixture {
    nframes: usize,
    summary: Vec<String>,
    meta: Vec<Vec<(String, String)>>,
}

fn parse_find_fixture(s: &str) -> FindFixture {
    let mut fx = FindFixture::default();
    for line in s.lines() {
        if let Some(r) = line.strip_prefix("NFRAMES ") {
            fx.nframes = r.parse().expect("nframes");
            fx.meta = vec![Vec::new(); fx.nframes];
        } else if let Some(r) = line.strip_prefix("SUMMARY ") {
            fx.summary.push(r.to_string());
        } else if let Some(r) = line.strip_prefix("META ") {
            let (idx, kv) = r.split_once(' ').expect("meta idx");
            let (k, v) = kv.split_once('=').expect("meta kv");
            fx.meta[idx.parse::<usize>().expect("meta index")]
                .push((k.to_string(), v.to_string()));
        }
    }
    fx
}

fn make_find(spec: &str, obj: &[u8]) -> FindRectFilter {
    let mut f = *FindRectFilter::parse(spec).expect("parse");
    let object = video_frame(fmt("gray"), 16, 12, obj);
    f.set_object(object).expect("set_object");
    f
}

fn run_find(f: &mut FindRectFilter, raw: &[u8]) -> (Vec<Vec<(String, String)>>, Vec<String>) {
    let link = link_for(fmt("yuv420p"), 56, 44);
    f.configure(&link).expect("configure");
    let mut metas = Vec::new();
    for frame in frames_from_raw(fmt("yuv420p"), 56, 44, raw) {
        let out = f.filter(frame).expect("filter");
        metas.push(out.as_ref().map(metadata_entries).unwrap_or_default());
    }
    (metas, collapse(&f.logs))
}

fn check_find(name: &str, spec: &str, obj: &[u8], fx: &str) {
    let parsed = parse_find_fixture(fx);
    let mut f = make_find(spec, obj);
    let (metas, logs) = run_find(&mut f, &in_yuv420p_56());
    assert_eq!(metas.len(), parsed.nframes, "{name}: frame count");
    assert_eq!(logs, parsed.summary, "{name}: summary lines");
    for (i, (got, want)) in metas.iter().zip(&parsed.meta).enumerate() {
        assert_eq!(got, want, "{name}: frame {i} metadata");
    }
}

#[test]
fn find_rect_default() {
    check_find("find default", "object=x", &obj2_gray(), find_default());
}

#[test]
fn find_rect_mipmaps1() {
    check_find("find mipmaps1", "mipmaps=1", &obj2_gray(), find_mipmaps1());
}

#[test]
fn find_rect_box() {
    check_find("find box", "xmin=0:ymin=0:xmax=24:ymax=20", &obj2_gray(), find_box());
}

#[test]
fn find_rect_wrong_object() {
    check_find("find wrong", "threshold=0.1", &wrong_gray(), find_wrong());
}

#[test]
fn find_rect_bad_box() {
    check_find("find badbox", "xmin=40:xmax=10", &obj2_gray(), find_badbox());
}

#[test]
fn find_rect_discard_stream() {
    // Matching object with discard=1: every frame is emitted.
    let mut f = make_find("threshold=0.5:discard=1", &obj2_gray());
    let link = link_for(fmt("yuv420p"), 56, 44);
    f.configure(&link).expect("configure");
    let frames = frames_from_raw(fmt("yuv420p"), 56, 44, &in_yuv420p_56());
    let out = run_stream(&mut f, &link, frames).expect("run");
    assert_eq!(out.len(), 4);
    let parsed = parse_find_fixture(find_discard());
    assert_eq!(collapse(&f.logs), parsed.summary);

    // Non-matching object with discard=1: nothing is emitted.
    let mut f = make_find("threshold=0.1:discard=1", &wrong_gray());
    let frames = frames_from_raw(fmt("yuv420p"), 56, 44, &in_yuv420p_56());
    let out = run_stream(&mut f, &link, frames).expect("run");
    assert!(out.is_empty());
}

#[test]
fn find_rect_options() {
    assert!(FindRectFilter::parse("").is_ok());
    assert!(FindRectFilter::parse("mipmaps=0").is_err());
    assert!(FindRectFilter::parse("mipmaps=6").is_err());
    assert!(FindRectFilter::parse("threshold=2").is_err());
    assert!(FindRectFilter::parse("discard=maybe").is_err());
    assert!(FindRectFilter::parse("1:0.25:2:0:0:40:40:1").is_ok());
    let f = FindRectFilter::parse("mipmaps=2:xmin=3:xmax=9:discard=1").unwrap();
    assert_eq!(f.mipmaps, 2);
    assert_eq!(f.xmin, 3);
    assert_eq!(f.discard, true);
}

#[test]
fn find_rect_requires_object() {
    let mut f = FindRectFilter::parse("").unwrap();
    let link = link_for(fmt("yuv420p"), 56, 44);
    f.configure(&link).unwrap();
    let frame = frames_from_raw(fmt("yuv420p"), 56, 44, &in_yuv420p_56())[0].clone_ref();
    assert!(f.filter(frame).is_err());
}

// ============================================================== cover_rect

fn run_cover(spec: &str, with_cover: bool) -> Vec<u8> {
    let mut fr = make_find("", &obj2_gray());
    let mut cr = CoverRectFilter::parse(spec).expect("parse");
    if with_cover {
        let cover = video_frame(fmt("yuvj420p"), 16, 12, &cover_yuvj420p());
        cr.set_cover(cover).expect("set_cover");
    }
    let link = link_for(fmt("yuv420p"), 56, 44);
    fr.configure(&link).expect("configure");
    cr.configure(&link).expect("configure");
    let mut out = Vec::new();
    for frame in frames_from_raw(fmt("yuv420p"), 56, 44, &in_yuv420p_56()) {
        let found = fr.filter(frame).expect("find").expect("found");
        let covered = cr.filter(found).expect("cover");
        out.extend_from_slice(&frame_to_raw(&covered));
    }
    out
}

#[test]
fn cover_rect_blur() {
    let got = run_cover("mode=blur", false);
    assert_bytes_eq("cover blur", &got, &cover_blur());
}

#[test]
fn cover_rect_cover() {
    let got = run_cover("cover=cover.jpg:mode=cover", true);
    assert_bytes_eq("cover cover", &got, &cover_cover());
}

#[test]
fn cover_rect_passthrough_without_metadata() {
    let mut cr = CoverRectFilter::parse("mode=blur").unwrap();
    let link = link_for(fmt("yuv420p"), 56, 44);
    cr.configure(&link).unwrap();
    let input = frames_from_raw(fmt("yuv420p"), 56, 44, &in_yuv420p_56());
    let out = cr.filter(input[0].clone_ref()).expect("filter");
    assert_eq!(frame_to_raw(&out), frame_to_raw(&input[0]));
}

#[test]
fn cover_rect_options() {
    assert_eq!(CoverRectFilter::parse("").unwrap().mode, 1);
    assert_eq!(CoverRectFilter::parse("blur").unwrap().mode, 1);
    assert_eq!(CoverRectFilter::parse("mode=cover").unwrap().mode, 0);
    assert_eq!(CoverRectFilter::parse("cover").unwrap().mode, 1);
    assert_eq!(
        CoverRectFilter::parse("x.jpg:cover").unwrap().cover_filename.as_deref(),
        Some("x.jpg")
    );
    assert!(CoverRectFilter::parse("mode=2").is_err());
    assert!(CoverRectFilter::parse("nope=1").is_err());
}

// ================================================================ paletteuse

fn run_paletteuse(spec: &str, main_raw: &[u8], pal_raw: &[u8]) -> Vec<u8> {
    let mut flt = PaletteUseFilter::parse(spec).expect("parse");
    let link = link_for(fmt("bgra"), 64, 48);
    flt.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt("bgra"), 64, 48, main_raw);
    let pals = frames_from_raw(fmt("bgra"), 16, 16, pal_raw);
    let mut out = Vec::new();
    for m in mains {
        let o = flt.filter_frames(&[m, pals[0].clone_ref()]).expect("filter");
        assert_eq!(o.format, AV_PIX_FMT_PAL8);
        out.extend_from_slice(&pal8_to_raw(&o));
    }
    out
}

#[test]
fn paletteuse_default() {
    assert_bytes_eq("paletteuse default", &run_paletteuse("", &in_bgra_64(), &pal_bgra()), &pu_default());
}

#[test]
fn paletteuse_none() {
    assert_bytes_eq("paletteuse none", &run_paletteuse("dither=none", &in_bgra_64(), &pal_bgra()), &pu_none());
}

#[test]
fn paletteuse_bayer() {
    assert_bytes_eq("paletteuse bayer0", &run_paletteuse("dither=bayer:bayer_scale=0", &in_bgra_64(), &pal_bgra()), &pu_bayer0());
    assert_bytes_eq("paletteuse bayer5", &run_paletteuse("dither=bayer:bayer_scale=5", &in_bgra_64(), &pal_bgra()), &pu_bayer5());
}

#[test]
fn paletteuse_error_diffusion_modes() {
    assert_bytes_eq("paletteuse fs", &run_paletteuse("dither=floyd_steinberg", &in_bgra_64(), &pal_bgra()), &pu_fs());
    assert_bytes_eq("paletteuse s2", &run_paletteuse("dither=sierra2", &in_bgra_64(), &pal_bgra()), &pu_s2());
    assert_bytes_eq("paletteuse s3", &run_paletteuse("dither=sierra3", &in_bgra_64(), &pal_bgra()), &pu_s3());
    assert_bytes_eq("paletteuse burkes", &run_paletteuse("dither=burkes", &in_bgra_64(), &pal_bgra()), &pu_burkes());
    assert_bytes_eq("paletteuse atk", &run_paletteuse("dither=atkinson", &in_bgra_64(), &pal_bgra()), &pu_atk());
    assert_bytes_eq("paletteuse heck", &run_paletteuse("dither=heckbert", &in_bgra_64(), &pal_bgra()), &pu_heck());
}

#[test]
fn paletteuse_new() {
    assert_bytes_eq("paletteuse new", &run_paletteuse("new=1", &in_bgra_64(), &pal_bgra()), &pu_new());
}

#[test]
fn paletteuse_diff_rectangle() {
    assert_bytes_eq(
        "paletteuse diffrect",
        &run_paletteuse("diff_mode=rectangle", &in_bgra_64(), &pal_bgra()),
        &pu_diffrect(),
    );
}

#[test]
fn paletteuse_transparency() {
    assert_bytes_eq(
        "paletteuse trans",
        &run_paletteuse("alpha_threshold=128", &in_bgra_64(), &pal_trans_bgra()),
        &pu_trans(),
    );
    assert_bytes_eq(
        "paletteuse trans0",
        &run_paletteuse("alpha_threshold=0", &in_bgra_64(), &pal_unique_bgra()),
        &pu_trans0u(),
    );
}

#[test]
fn paletteuse_options() {
    let f = PaletteUseFilter::parse("").unwrap();
    assert_eq!(f.dither, DITHERING_SIERRA2_4A_DEFAULT);
    assert_eq!(f.diff_mode, 0);
    assert_eq!(PaletteUseFilter::parse("bayer").unwrap().dither, DITHERING_BAYER);
    assert_eq!(PaletteUseFilter::parse("sierra2").unwrap().dither, DITHERING_SIERRA2);
    assert_eq!(PaletteUseFilter::parse("sierra3").unwrap().dither, DITHERING_SIERRA3);
    assert_eq!(PaletteUseFilter::parse("burkes").unwrap().dither, DITHERING_BURKES);
    assert_eq!(PaletteUseFilter::parse("atkinson").unwrap().dither, DITHERING_ATKINSON);
    assert_eq!(PaletteUseFilter::parse("heckbert").unwrap().dither, DITHERING_HECKBERT);
    assert_eq!(PaletteUseFilter::parse("none").unwrap().dither, DITHERING_NONE);
    assert_eq!(
        PaletteUseFilter::parse("diff_mode=rectangle").unwrap().diff_mode,
        DIFF_MODE_RECTANGLE
    );
    assert!(PaletteUseFilter::parse("dither=9").is_err());
    assert!(PaletteUseFilter::parse("bayer_scale=6").is_err());
    assert!(PaletteUseFilter::parse("alpha_threshold=256").is_err());
    assert!(PaletteUseFilter::parse("bogus=1").is_err());
}

#[test]
fn paletteuse_palette_size_checked() {
    let mut flt = PaletteUseFilter::parse("").unwrap();
    let link = link_for(fmt("bgra"), 64, 48);
    flt.configure(&link).unwrap();
    let mains = frames_from_raw(fmt("bgra"), 64, 48, &in_bgra_64());
    let bad_pal = frames_from_raw(fmt("bgra"), 16, 8, &pal_bgra()[..16 * 8 * 4]);
    assert!(flt.filter_frames(&[mains[0].clone_ref(), bad_pal[0].clone_ref()]).is_err());
}

// =============================================================== latticepal

fn run_lattice(spec: &str, fmt_name: &str, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let fmt_id = fmt(fmt_name);
    let mut flt = LatticePalFilter::parse(spec).expect("parse");
    let link = link_for(fmt_id, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for frame in frames_from_raw(fmt_id, w, h, raw) {
        let o = flt.filter(frame).expect("filter");
        assert_eq!(o.format, AV_PIX_FMT_PAL8);
        out.extend_from_slice(&pal8_to_raw(&o));
    }
    out
}

#[test]
fn latticepal_default() {
    assert_bytes_eq("latticepal", &run_lattice("", "rgb24", 64, 48, &in_rgb24_64()), &lp_default());
}

#[test]
fn latticepal_density10() {
    assert_bytes_eq("latticepal d10", &run_lattice("density=10", "rgb24", 64, 48, &in_rgb24_64()), &lp_d10());
}

#[test]
fn latticepal_max_colors8() {
    assert_bytes_eq("latticepal mc8", &run_lattice("max_colors=8", "rgb24", 64, 48, &in_rgb24_64()), &lp_mc8());
}

#[test]
fn latticepal_dither_bayer() {
    assert_bytes_eq("latticepal bayer", &run_lattice("dither=bayer", "rgb24", 64, 48, &in_rgb24_64()), &lp_bayer());
}

#[test]
fn latticepal_dither_blue_noise() {
    assert_bytes_eq("latticepal blue", &run_lattice("dither=blue_noise", "rgb24", 64, 48, &in_rgb24_64()), &lp_blue());
}

#[test]
fn latticepal_dither_floyd_steinberg() {
    assert_bytes_eq("latticepal fs", &run_lattice("dither=floyd_steinberg", "rgb24", 64, 48, &in_rgb24_64()), &lp_fs());
}

#[test]
fn latticepal_refine_full() {
    assert_bytes_eq("latticepal ref full", &run_lattice("max_colors=8:refine=full", "rgb24", 64, 48, &in_rgb24_64()), &lp_ref_full());
}

#[test]
fn latticepal_refine_residual() {
    assert_bytes_eq("latticepal ref res", &run_lattice("max_colors=8:refine=residual", "rgb24", 64, 48, &in_rgb24_64()), &lp_ref_res());
}

#[test]
fn latticepal_refine_batched() {
    assert_bytes_eq("latticepal ref bat", &run_lattice("max_colors=8:refine=batched", "rgb24", 64, 48, &in_rgb24_64()), &lp_ref_bat());
}

#[test]
fn latticepal_alpha() {
    assert_bytes_eq(
        "latticepal alpha",
        &run_lattice("alpha=1:density=8", "rgba", 64, 48, &in_rgba_64()),
        &lp_alpha(),
    );
}

#[test]
fn latticepal_options() {
    let f = LatticePalFilter::parse("").unwrap();
    assert_eq!(f.density, 20);
    assert_eq!(f.max_colors, 256);
    assert!(!f.alpha);
    assert_eq!(f.refine, 0);
    assert_eq!(f.dither, LATTICE_DITHERING_FLOYD_STEINBERG);
    assert_eq!(LatticePalFilter::parse("50:100:1:full:blue_noise").unwrap().density, 50);
    assert_eq!(LatticePalFilter::parse("dither=none").unwrap().dither, LATTICE_DITHERING_NONE);
    assert_eq!(LatticePalFilter::parse("dither=bayer").unwrap().dither, LATTICE_DITHERING_BAYER);
    assert_eq!(LatticePalFilter::parse("refine=batched").unwrap().refine, REFINE_BATCHED);
    assert_eq!(LatticePalFilter::parse("refine=full").unwrap().refine, REFINE_FULL);
    assert_eq!(LatticePalFilter::parse("refine=residual").unwrap().refine, REFINE_RESIDUAL);
    assert!(LatticePalFilter::parse("density=0").is_err());
    assert!(LatticePalFilter::parse("density=256").is_err());
    assert!(LatticePalFilter::parse("max_colors=1").is_err());
    assert!(LatticePalFilter::parse("max_colors=257").is_err());
    assert!(LatticePalFilter::parse("dither=4").is_err());
    assert!(LatticePalFilter::parse("refine=4").is_err());
    assert!(LatticePalFilter::parse("bogus=1").is_err());
}

#[test]
fn latticepal_alpha_density_limit() {
    let mut f = LatticePalFilter::parse("alpha=1:density=65").unwrap();
    let link = link_for(fmt("rgba"), 64, 48);
    assert!(f.configure(&link).is_err());
}

// `paletteuse` default dither constant (sierra2_4a) for the options test.
const DITHERING_SIERRA2_4A_DEFAULT: i32 = 5;

text_fixture!(kdtree_dot, "f44_kdtree.dot.txt");
text_fixture!(kdtree_t0u_dot, "f44_kdtree_t0u.dot.txt");

/// Parse a Graphviz KD-tree dump line into its meaningful fields: node id,
/// lab triple, srgb, or an edge pair. The bracket *characters* around the
/// split component are cosmetic and differ between the release/9.1 branch
/// text and the 9.1 oracle build, so they are not compared.
fn dot_fields(line: &str) -> Option<String> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("node") {
        if let Some(arrow) = rest.find("->") {
            let a: String = rest[..arrow].chars().take_while(char::is_ascii_digit).collect();
            let b: String = rest[arrow + 2..]
                .trim_start()
                .strip_prefix("node")?
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            return Some(format!("edge {a}->{b}"));
        }
        let id: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let label_start = rest.find("label=\"")? + 7;
        let label_end = rest[label_start..].find('"')? + label_start;
        let label = &rest[label_start..label_end];
        let nums: Vec<&str> = label
            .split(|c: char| !(c.is_ascii_digit() || c == '-'))
            .filter(|x| !x.is_empty() && *x != "-")
            .collect();
        let fill_start = rest.find("fillcolor=\"#")? + 12;
        let fill = &rest[fill_start..fill_start + 6];
        return Some(format!("node {id} {:?} #{fill}", nums));
    }
    None
}

fn assert_dot_eq(name: &str, got: &str, want: &str) {
    let gf: Vec<String> = got.lines().filter_map(dot_fields).collect();
    let wf: Vec<String> = want.lines().filter_map(dot_fields).collect();
    assert_eq!(gf.len(), wf.len(), "{name}: node count");

    for (i, (g, w)) in gf.iter().zip(&wf).enumerate() {
        if g != w { for k in i.saturating_sub(4)..(i+5).min(gf.len()) { println!("{k} GOT  {}", gf[k]); println!("{k} WANT {}", wf[k]); } } assert_eq!(g, w, "{name}: entry {i}");
    }
}

#[test]
fn paletteuse_debug_kdtree() {
    let mut flt = PaletteUseFilter::parse("debug_kdtree=x.dot").unwrap();
    let link = link_for(fmt("bgra"), 64, 48);
    flt.configure(&link).unwrap();
    let mains = frames_from_raw(fmt("bgra"), 64, 48, &in_bgra_64());
    let pals = frames_from_raw(fmt("bgra"), 16, 16, &pal_bgra());
    let _ = flt
        .filter_frames(&[mains[0].clone_ref(), pals[0].clone_ref()])
        .unwrap();
    assert_dot_eq("kdtree", flt.dot_text().unwrap(), kdtree_dot());

    let mut flt = PaletteUseFilter::parse("alpha_threshold=0:debug_kdtree=x.dot").unwrap();
    flt.configure(&link).unwrap();
    let pals = frames_from_raw(fmt("bgra"), 16, 16, &pal_unique_bgra());
    let _ = flt
        .filter_frames(&[mains[0].clone_ref(), pals[0].clone_ref()])
        .unwrap();
    assert_dot_eq("kdtree t0u", flt.dot_text().unwrap(), kdtree_t0u_dot());
}


#[test]
fn latticepal_frame1_standalone() {
    let raw = &in_rgb24_64()[9216..18432];
    let got = run_lattice("", "rgb24", 64, 48, raw);
    assert_bytes_eq("lp f1 single", &got, &lp_f1_single());
}
#[test]
fn latticepal_dither_none() {
    assert_bytes_eq("latticepal none", &run_lattice("dither=none", "rgb24", 64, 48, &in_rgb24_64()), &lp_none());
}
#[test]
fn latticepal_refine_single_frames() {
    assert_bytes_eq(
        "lp f0 rf",
        &run_lattice("max_colors=8:refine=full", "rgb24", 64, 48, &in_rgb_f0()),
        &lp_f0_rf(),
    );
    assert_bytes_eq(
        "lp f1 rf",
        &run_lattice("max_colors=8:refine=full", "rgb24", 64, 48, &in_rgb_f1()),
        &lp_f1_rf(),
    );
}