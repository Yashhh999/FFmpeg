//! Oracle differential for the filters42 filters (exposure, multiply, remap,
//! psnr, colormap).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w100_filters42` from pinned
//! rawvideo inputs (testsrc2, 32x24, rate 5, 4 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and explicit
//! filter graphs. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-filter cases (`psnr`) compare every `lavfi.psnr.*` frame
//! metadata entry (captured with `metadata=mode=print`), the `uninit()`
//! summary log line, and the optional stats-file text.
//!
//! Reproducing commands (inputs are the embedded `f42_in_*` fixtures; the
//! rawvideo demuxer options are `-f rawvideo -pix_fmt F -s 32x24 -r 5`):
//!
//! * exposure: `-i main -vf exposure=exposure=E:black=B -f rawvideo -`.
//! * multiply: `-i main -i factor -filter_complex
//!   "[0][1]multiply=scale=S:offset=O:planes=P" -f rawvideo -`.
//! * remap: `-i main -i xmap -i ymap -filter_complex
//!   "[0][1][2]remap=format=F:fill=C" -f rawvideo -` with `24x16` gray16
//!   maps.
//! * psnr: `-i main -i reference -filter_complex
//!   "[0][1]psnr[:stats_file=...],metadata=mode=print" -f null -` (stderr
//!   captured).
//! * colormap: `-i main -i source -i target -filter_complex
//!   "[0][1][2]colormap=patch_size=WxH[:nb_patches=N][:type=T][:kernel=K]"
//!   -f rawvideo -`.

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

use rustmpeg_filter::filters42::{
    ColorMapFilter, ExposureFilter, MultiplyFilter, PsnrFilter, RemapFilter,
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
fixture!(in_yuv420p_4f, "f42_in_yuv420p_4f.hex");
fixture!(in_gbrpf32le_4f, "f42_in_gbrpf32le_4f.hex");
fixture!(in_gbrapf32le_4f, "f42_in_gbrapf32le_4f.hex");
fixture!(in_yuv444p_4f, "f42_in_yuv444p_4f.hex");
fixture!(in_rgb24_4f, "f42_in_rgb24_4f.hex");
fixture!(in_rgb48le_4f, "f42_in_rgb48le_4f.hex");
fixture!(in_gray_4f, "f42_in_gray_4f.hex");
fixture!(in_yuv420p10le_4f, "f42_in_yuv420p10le_4f.hex");
fixture!(in_yuv444p10le_4f, "f42_in_yuv444p10le_4f.hex");
fixture!(in_gbrp_4f, "f42_in_gbrp_4f.hex");
fixture!(in_gbrap_4f, "f42_in_gbrap_4f.hex");
fixture!(hflip_yuv420p_4f, "f42_hflip_yuv420p_4f.hex");
fixture!(hflip_gbrpf32le_4f, "f42_hflip_gbrpf32le_4f.hex");
fixture!(hflip_gbrapf32le_4f, "f42_hflip_gbrapf32le_4f.hex");
fixture!(vflip_gbrp_4f, "f42_vflip_gbrp_4f.hex");
fixture!(vflip_gbrap_4f, "f42_vflip_gbrap_4f.hex");
fixture!(hflip_yuv420p10le_4f, "f42_hflip_yuv420p10le_4f.hex");
fixture!(xmap_a_4f, "f42_xmapA_4f.hex");
fixture!(ymap_a_4f, "f42_ymapA_4f.hex");
fixture!(xmap_b_4f, "f42_xmapB_4f.hex");
fixture!(ymap_b_4f, "f42_ymapB_4f.hex");

// exposure
fixture!(exp1, "f42_exp1_default.hex");
fixture!(exp2, "f42_exp2_exposure_neg1.hex");
fixture!(exp3, "f42_exp3_exposure3_black1.hex");
fixture!(exp4, "f42_exp4_gbrap_exposure_neg2.hex");

// multiply
fixture!(mul1, "f42_mul1_default.hex");
fixture!(mul2, "f42_mul2_scale_offset_planes.hex");
fixture!(mul3, "f42_mul3_scale0.hex");
fixture!(mul4, "f42_mul4_gbrap_planes7.hex");

// remap
fixture!(rem1, "f42_rem1_yuv444p.hex");
fixture!(rem2, "f42_rem2_yuv444p_fill_red.hex");
fixture!(rem3, "f42_rem3_rgb24_fill_blue.hex");
fixture!(rem4, "f42_rem4_gray.hex");
fixture!(rem5, "f42_rem5_yuv444p10le.hex");
fixture!(rem6, "f42_rem6_yuv444p_fill_white_half.hex");
fixture!(rem7, "f42_rem7_rgb48le_fill_blue.hex");

// colormap
fixture!(cmap1, "f42_cmap1_patch16.hex");
fixture!(cmap2, "f42_cmap2_patch8_nb2.hex");
fixture!(cmap3, "f42_cmap3_relative.hex");
fixture!(cmap4, "f42_cmap4_weuclidean.hex");
fixture!(cmap5, "f42_cmap5_nopatches.hex");
fixture!(cmap6, "f42_cmap6_nb64.hex");

// psnr metadata
text_fixture!(psnr1_txt, "f42_psnr1_yuv420p.txt");
text_fixture!(psnr2_txt, "f42_psnr2_gbrp.txt");
text_fixture!(psnr3_txt, "f42_psnr3_yuv420p10le.txt");
text_fixture!(psnr4_txt, "f42_psnr4_gbrap.txt");
text_fixture!(psnr5_txt, "f42_psnr5_identical.txt");
text_fixture!(psnr6_txt, "f42_psnr6_statsv1.txt");
text_fixture!(psnr7_txt, "f42_psnr7_statsv2max.txt");
text_fixture!(stats1_txt, "f42_stats1.txt");
text_fixture!(stats2_txt, "f42_stats2.txt");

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

/// Split a concatenated rawvideo stream into frames.
fn frames_from_raw(fmt_id: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let n = frame_bytes(fmt_id, w, h);
    assert_eq!(raw.len() % n, 0, "rawvideo stream not frame aligned");
    raw.chunks(n)
        .map(|c| video_frame(fmt_id, w, h, c))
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

/// Pair frames of several rawvideo streams and run `f` on each tuple.
fn run_multi<F>(f: &mut F, fmts: &[i32], w: i32, h: i32, raws: &[&[u8]]) -> Vec<u8>
where
    F: FnMut(&[AVFrame]) -> AVFrame,
{
    let streams: Vec<Vec<AVFrame>> = raws
        .iter()
        .zip(fmts)
        .map(|(raw, fmt_id)| frames_from_raw(*fmt_id, w, h, raw))
        .collect();
    let n = streams[0].len();
    assert!(streams.iter().all(|s| s.len() == n));
    let mut out = Vec::new();
    for i in 0..n {
        let frames: Vec<AVFrame> = streams.iter().map(|s| s[i].clone_ref()).collect();
        out.extend_from_slice(&frame_to_raw(&f(&frames)));
    }
    out
}

// ------------------------------------------------------- metadata plumbing

#[derive(Debug, Default)]
struct MetaFixture {
    frames: Vec<Vec<(String, String)>>,
    summary: String,
}

fn parse_meta_fixture(s: &str) -> MetaFixture {
    let mut fx = MetaFixture::default();
    for line in s.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("SUMMARY ") {
            fx.summary = rest.to_string();
            continue;
        }
        let (idx, kv) = line.split_once(' ').expect("frame index");
        let idx: usize = idx.parse().expect("frame index");
        let (k, v) = kv.split_once('=').expect("key=value");
        while fx.frames.len() <= idx {
            fx.frames.push(Vec::new());
        }
        fx.frames[idx].push((k.to_string(), v.to_string()));
    }
    fx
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

fn check_meta(fx: &MetaFixture, frames: &[Vec<(String, String)>], summary: &str, name: &str) {
    assert_eq!(frames.len(), fx.frames.len(), "{name}: frame count");
    for (i, (got, want)) in frames.iter().zip(&fx.frames).enumerate() {
        assert_eq!(got, want, "{name}: frame {i} metadata");
    }
    assert_eq!(summary, fx.summary, "{name}: summary line");
}

// ================================================================== tests

// -------------------------------------------------------------- exposure

fn run_exposure(f: &mut ExposureFilter, fmt_id: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt_id, 32, 24);
    f.configure(&link).expect("configure");
    let frames = frames_from_raw(fmt_id, 32, 24, raw);
    let mut out = Vec::new();
    for fr in frames {
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn exposure_default_gbrpf32le() {
    let mut f = ExposureFilter::parse("").unwrap();
    assert_eq!(f.exposure, 0.0);
    assert_eq!(f.black, 0.0);
    let got = run_exposure(&mut f, fmt("gbrpf32le"), &in_gbrpf32le_4f());
    assert_eq!(f.scale, 1.0);
    assert_bytes_eq("exposure default", &got, &exp1());
}

#[test]
fn exposure_neg1() {
    let mut f = ExposureFilter::parse("exposure=-1").unwrap();
    let got = run_exposure(&mut f, fmt("gbrpf32le"), &in_gbrpf32le_4f());
    assert_eq!(f.scale, 0.5);
    assert_bytes_eq("exposure=-1", &got, &exp2());
}

#[test]
fn exposure_three_black_one() {
    let mut f = ExposureFilter::parse("3:1").unwrap();
    assert_eq!(f.exposure, 3.0);
    assert_eq!(f.black, 1.0);
    let got = run_exposure(&mut f, fmt("gbrpf32le"), &in_gbrpf32le_4f());
    assert_bytes_eq("exposure=3:black=1", &got, &exp3());
}

#[test]
fn exposure_gbrap_neg2() {
    let mut f = ExposureFilter::parse("exposure=-2").unwrap();
    let got = run_exposure(&mut f, fmt("gbrapf32le"), &in_gbrapf32le_4f());
    assert_bytes_eq("exposure gbrap", &got, &exp4());
}

#[test]
fn exposure_option_errors() {
    assert!(ExposureFilter::parse("exposure=4").is_err());
    assert!(ExposureFilter::parse("black=-2").is_err());
    assert!(ExposureFilter::parse("nope=1").is_err());
}

// -------------------------------------------------------------- multiply

fn run_multiply(
    f: &mut MultiplyFilter,
    fmt_id: i32,
    main_raw: &[u8],
    factor_raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt_id, 32, 24);
    f.configure(&link).expect("configure");
    run_multi(
        &mut |frames| f.filter_frames(frames).expect("filter_frames"),
        &[fmt_id, fmt_id],
        32,
        24,
        &[main_raw, factor_raw],
    )
}

#[test]
fn multiply_default() {
    let mut f = MultiplyFilter::parse("").unwrap();
    assert_eq!(f.scale, 1.0);
    assert_eq!(f.offset, 0.5);
    assert_eq!(f.planes, 0xF);
    let got = run_multiply(
        &mut f,
        fmt("gbrpf32le"),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_bytes_eq("multiply default", &got, &mul1());
}

#[test]
fn multiply_scale_offset_planes() {
    let mut f = MultiplyFilter::parse("scale=2.5:offset=-0.25:planes=1").unwrap();
    let got = run_multiply(
        &mut f,
        fmt("gbrpf32le"),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_bytes_eq("multiply scale/offset/planes", &got, &mul2());
}

#[test]
fn multiply_scale_zero() {
    let mut f = MultiplyFilter::parse("0:1").unwrap();
    assert_eq!(f.scale, 0.0);
    assert_eq!(f.offset, 1.0);
    let got = run_multiply(
        &mut f,
        fmt("gbrpf32le"),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_bytes_eq("multiply scale=0", &got, &mul3());
}

#[test]
fn multiply_gbrap_planes7() {
    let mut f = MultiplyFilter::parse("planes=7").unwrap();
    let got = run_multiply(
        &mut f,
        fmt("gbrapf32le"),
        &in_gbrapf32le_4f(),
        &hflip_gbrapf32le_4f(),
    );
    assert_bytes_eq("multiply gbrap planes=7", &got, &mul4());
}

#[test]
fn multiply_option_errors() {
    assert!(MultiplyFilter::parse("scale=10").is_err());
    assert!(MultiplyFilter::parse("offset=-2").is_err());
    assert!(MultiplyFilter::parse("planes=16").is_err());
    assert!(MultiplyFilter::parse("nope=1").is_err());
}

// ----------------------------------------------------------------- remap

fn run_remap(
    f: &mut RemapFilter,
    main_fmt: i32,
    main_raw: &[u8],
    xmap_raw: &[u8],
    ymap_raw: &[u8],
) -> Vec<u8> {
    let link = link_for(main_fmt, 32, 24);
    f.configure(&link).expect("configure");
    let map_fmt = fmt("gray16le");
    let streams = [
        frames_from_raw(main_fmt, 32, 24, main_raw),
        frames_from_raw(map_fmt, 24, 16, xmap_raw),
        frames_from_raw(map_fmt, 24, 16, ymap_raw),
    ];
    let mut out = Vec::new();
    for i in 0..streams[0].len() {
        let frames: Vec<AVFrame> = streams.iter().map(|s| s[i].clone_ref()).collect();
        let o = f.filter_frames(&frames).expect("filter_frames");
        assert_eq!((o.width, o.height), (24, 16));
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn remap_yuv444p() {
    let mut f = RemapFilter::parse("").unwrap();
    assert_eq!(f.format, 0);
    assert_eq!(f.fill_rgba, [0, 0, 0, 255]);
    let got = run_remap(
        &mut f,
        AV_PIX_FMT_YUV444P,
        &in_yuv444p_4f(),
        &xmap_b_4f(),
        &ymap_b_4f(),
    );
    assert_bytes_eq("remap yuv444p", &got, &rem1());
}

#[test]
fn remap_yuv444p_fill_red() {
    let mut f = RemapFilter::parse("fill=red").unwrap();
    assert_eq!(f.fill_rgba, [255, 0, 0, 255]);
    let got = run_remap(
        &mut f,
        AV_PIX_FMT_YUV444P,
        &in_yuv444p_4f(),
        &xmap_a_4f(),
        &ymap_a_4f(),
    );
    assert_bytes_eq("remap yuv444p fill=red", &got, &rem2());
}

#[test]
fn remap_rgb24_fill_blue() {
    let mut f = RemapFilter::parse("fill=blue").unwrap();
    let got = run_remap(
        &mut f,
        AV_PIX_FMT_RGB24,
        &in_rgb24_4f(),
        &xmap_a_4f(),
        &ymap_a_4f(),
    );
    assert_bytes_eq("remap rgb24 fill=blue", &got, &rem3());
}

#[test]
fn remap_gray() {
    let mut f = RemapFilter::parse("format=gray:fill=green").unwrap();
    assert_eq!(f.format, 1);
    let got = run_remap(
        &mut f,
        AV_PIX_FMT_GRAY8,
        &in_gray_4f(),
        &xmap_b_4f(),
        &ymap_b_4f(),
    );
    assert_bytes_eq("remap gray", &got, &rem4());
}

#[test]
fn remap_yuv444p10le() {
    let mut f = RemapFilter::parse("format=color").unwrap();
    let got = run_remap(
        &mut f,
        AV_PIX_FMT_YUV444P10LE,
        &in_yuv444p10le_4f(),
        &xmap_b_4f(),
        &ymap_b_4f(),
    );
    assert_bytes_eq("remap 10-bit", &got, &rem5());
}

#[test]
fn remap_yuv444p_fill_white_half() {
    let mut f = RemapFilter::parse("fill=white@0.5").unwrap();
    assert_eq!(f.fill_rgba, [255, 255, 255, 127]);
    let got = run_remap(
        &mut f,
        AV_PIX_FMT_YUV444P,
        &in_yuv444p_4f(),
        &xmap_a_4f(),
        &ymap_a_4f(),
    );
    assert_bytes_eq("remap white@0.5", &got, &rem6());
}

#[test]
fn remap_rgb48le_fill_blue() {
    let mut f = RemapFilter::parse("fill=blue").unwrap();
    let got = run_remap(
        &mut f,
        fmt("rgb48le"),
        &in_rgb48le_4f(),
        &xmap_a_4f(),
        &ymap_a_4f(),
    );
    assert_bytes_eq("remap rgb48le fill=blue", &got, &rem7());
}

#[test]
fn remap_option_errors() {
    let mut f = RemapFilter::parse("format=gray").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).is_err());
    let mut f = RemapFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_GRAY8, 32, 24)).is_err());
    assert!(RemapFilter::parse("format=2").is_err());
    assert!(RemapFilter::parse("nope=1").is_err());
}

// ------------------------------------------------------------------ psnr

fn run_psnr(
    f: &mut PsnrFilter,
    fmt_id: i32,
    main_raw: &[u8],
    ref_raw: &[u8],
) -> (Vec<Vec<(String, String)>>, String) {
    let link = link_for(fmt_id, 32, 24);
    f.configure(&link).unwrap();
    let mains = frames_from_raw(fmt_id, 32, 24, main_raw);
    let refs = frames_from_raw(fmt_id, 32, 24, ref_raw);
    let mut out = Vec::new();
    for (m, r) in mains.into_iter().zip(refs) {
        let o = f.filter_pair(m, &r).unwrap();
        out.push(metadata_entries(&o));
    }
    (out, f.log_line())
}

#[test]
fn psnr_yuv420p() {
    let mut f = PsnrFilter::parse("").unwrap();
    assert_eq!(f.stats_version, 1);
    assert!(!f.output_max);
    let (frames, summary) = run_psnr(
        &mut f,
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_4f(),
        &hflip_yuv420p_4f(),
    );
    check_meta(
        &parse_meta_fixture(psnr1_txt()),
        &frames,
        &summary,
        "psnr yuv420p",
    );
}

#[test]
fn psnr_gbrp() {
    let mut f = PsnrFilter::parse("").unwrap();
    let (frames, summary) = run_psnr(&mut f, AV_PIX_FMT_GBRP, &in_gbrp_4f(), &vflip_gbrp_4f());
    check_meta(
        &parse_meta_fixture(psnr2_txt()),
        &frames,
        &summary,
        "psnr gbrp",
    );
}

#[test]
fn psnr_yuv420p10le() {
    let mut f = PsnrFilter::parse("").unwrap();
    let (frames, summary) = run_psnr(
        &mut f,
        AV_PIX_FMT_YUV420P10LE,
        &in_yuv420p10le_4f(),
        &hflip_yuv420p10le_4f(),
    );
    check_meta(
        &parse_meta_fixture(psnr3_txt()),
        &frames,
        &summary,
        "psnr yuv420p10le",
    );
}

#[test]
fn psnr_gbrap() {
    let mut f = PsnrFilter::parse("").unwrap();
    let (frames, summary) = run_psnr(&mut f, AV_PIX_FMT_GBRAP, &in_gbrap_4f(), &vflip_gbrap_4f());
    check_meta(
        &parse_meta_fixture(psnr4_txt()),
        &frames,
        &summary,
        "psnr gbrap",
    );
}

#[test]
fn psnr_identical_is_inf() {
    let mut f = PsnrFilter::parse("").unwrap();
    let (frames, summary) = run_psnr(
        &mut f,
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_4f(),
        &in_yuv420p_4f(),
    );
    check_meta(
        &parse_meta_fixture(psnr5_txt()),
        &frames,
        &summary,
        "psnr identical",
    );
}

#[test]
fn psnr_stats_v1() {
    let mut f = PsnrFilter::parse("stats_file=-").unwrap();
    let (frames, summary) = run_psnr(
        &mut f,
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_4f(),
        &hflip_yuv420p_4f(),
    );
    check_meta(
        &parse_meta_fixture(psnr6_txt()),
        &frames,
        &summary,
        "psnr stats v1",
    );
    assert_eq!(f.stats_text(), stats1_txt().replace("\r\n", "\n"));
}

#[test]
fn psnr_stats_v2_max() {
    let mut f = PsnrFilter::parse("stats_file=-:stats_version=2:output_max=1").unwrap();
    let (frames, summary) = run_psnr(&mut f, AV_PIX_FMT_GBRP, &in_gbrp_4f(), &vflip_gbrp_4f());
    check_meta(
        &parse_meta_fixture(psnr7_txt()),
        &frames,
        &summary,
        "psnr stats v2",
    );
    assert_eq!(f.stats_text(), stats2_txt().replace("\r\n", "\n"));
}

#[test]
fn psnr_option_errors() {
    // output_max needs stats_version 2.
    assert!(PsnrFilter::parse("stats_file=-:output_max=1").is_err());
    assert!(PsnrFilter::parse("stats_version=3").is_err());
    assert!(PsnrFilter::parse("nope=1").is_err());
}

// -------------------------------------------------------------- colormap

fn run_colormap(
    f: &mut ColorMapFilter,
    main_raw: &[u8],
    source_raw: &[u8],
    target_raw: &[u8],
) -> Vec<u8> {
    let fmt_id = fmt("gbrpf32le");
    let link = link_for(fmt_id, 32, 24);
    f.configure(&link).expect("configure");
    run_multi(
        &mut |frames| f.filter_frames(frames).expect("filter_frames"),
        &[fmt_id, fmt_id, fmt_id],
        32,
        24,
        &[main_raw, source_raw, target_raw],
    )
}

#[test]
fn colormap_patch16() {
    let mut f = ColorMapFilter::parse("patch_size=16x16").unwrap();
    assert_eq!((f.patch_w, f.patch_h), (16, 16));
    let got = run_colormap(
        &mut f,
        &in_gbrpf32le_4f(),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_eq!(f.nb_maps, 2);
    assert_bytes_eq("colormap patch16", &got, &cmap1());
}

#[test]
fn colormap_patch8_nb2() {
    let mut f = ColorMapFilter::parse("patch_size=8x8:nb_patches=2").unwrap();
    assert_eq!(f.size, 2);
    let got = run_colormap(
        &mut f,
        &in_gbrpf32le_4f(),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_eq!(f.nb_maps, 2);
    assert_bytes_eq("colormap patch8 nb2", &got, &cmap2());
}

#[test]
fn colormap_relative() {
    let mut f = ColorMapFilter::parse("patch_size=16x16:type=relative").unwrap();
    assert_eq!(f.target_type, 0);
    let got = run_colormap(
        &mut f,
        &in_gbrpf32le_4f(),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_bytes_eq("colormap relative", &got, &cmap3());
}

#[test]
fn colormap_weuclidean() {
    let mut f = ColorMapFilter::parse("patch_size=8x8:kernel=weuclidean").unwrap();
    assert_eq!(f.kernel_type, 1);
    let got = run_colormap(
        &mut f,
        &in_gbrpf32le_4f(),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert!(f.nb_maps > 4);
    assert_bytes_eq("colormap weuclidean", &got, &cmap4());
}

#[test]
fn colormap_no_patches() {
    let mut f = ColorMapFilter::parse("patch_size=64x64").unwrap();
    let got = run_colormap(
        &mut f,
        &in_gbrpf32le_4f(),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_eq!((f.size, f.nb_maps), (0, 0));
    assert_bytes_eq("colormap no patches", &got, &cmap5());
}

#[test]
fn colormap_nb64() {
    let mut f = ColorMapFilter::parse("patch_size=8x8:nb_patches=64").unwrap();
    assert_eq!(f.size, 64);
    let got = run_colormap(
        &mut f,
        &in_gbrpf32le_4f(),
        &in_gbrpf32le_4f(),
        &hflip_gbrpf32le_4f(),
    );
    assert_eq!(f.nb_maps, 12);
    assert_bytes_eq("colormap nb64", &got, &cmap6());
}

#[test]
fn colormap_option_errors() {
    assert!(ColorMapFilter::parse("nb_patches=65").is_err());
    assert!(ColorMapFilter::parse("type=2").is_err());
    assert!(ColorMapFilter::parse("kernel=2").is_err());
    assert!(ColorMapFilter::parse("patch_size=64").is_err());
    assert!(ColorMapFilter::parse("nope=1").is_err());
}
