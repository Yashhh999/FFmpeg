//! Oracle differential for the filters41 filters (limitdiff, mergeplanes,
//! varblur, identity/msad, corr).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w99_filters41` from pinned
//! rawvideo inputs (testsrc2, 32x24, rate 5), every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and explicit filter graphs.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job (for `-filter_complex` graphs the option that actually applies
//! is `-filter_complex_threads 1`, used for the float-accumulating `corr`
//! metadata cases - with several slices its per-slice sums are reassociated
//! and the last printed digit changes).
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-filter cases (`identity`, `msad`, `corr`) compare every
//! `lavfi.*` frame metadata entry (captured with `metadata=mode=print`) and
//! the `uninit()` summary log line.
//!
//! Reproducing commands (inputs are the embedded `f41_in_*` fixtures):
//!
//! * limitdiff: `-f rawvideo -pix_fmt F -s 32x24 -r 5 -i main -i hflip
//!   [-i vflip] -filter_complex "[0][1]limitdiff=threshold=T:elasticity=E[:reference=1]"
//!   -f rawvideo -pix_fmt F -`.
//! * mergeplanes: same input plumbing, `-filter_complex
//!   "[0][1]mergeplanes=format=F:map0s=A:map0p=B:..."`.
//! * varblur: `-i main -i radius -filter_complex "[0][1]varblur=min_r=A:max_r=B:planes=P"`.
//! * identity/msad/corr: `-i main -i reference -filter_complex
//!   "[0][1]identity,metadata=mode=print" -f null -` (stderr captured).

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

use rustmpeg_filter::filters41::{
    CorrFilter, IdentityFilter, LimitDiffFilter, MergePlanesFilter, VarBlurFilter,
};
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
fixture!(in_yuv420p_4f, "f41_in_yuv420p_4f.hex");
fixture!(in_yuv444p_4f, "f41_in_yuv444p_4f.hex");
fixture!(in_gbrp_4f, "f41_in_gbrp_4f.hex");
fixture!(in_gray_4f, "f41_in_gray_4f.hex");
fixture!(in_yuva420p_4f, "f41_in_yuva420p_4f.hex");
fixture!(in_yuva444p_4f, "f41_in_yuva444p_4f.hex");
fixture!(vflip_yuva444p_4f, "f41_vflip_yuva444p_4f.hex");
fixture!(vflip_yuv444p_4f, "f41_vflip_yuv444p_4f.hex");
fixture!(negate_yuv444p_4f, "f41_negate_yuv444p_4f.hex");
fixture!(in_yuv420p10le_4f, "f41_in_yuv420p10le_4f.hex");
fixture!(in_gbrpf32le_2f, "f41_in_gbrpf32le_2f.hex");
fixture!(hflip_yuv420p_4f, "f41_hflip_yuv420p_4f.hex");
fixture!(hflip_yuv444p_4f, "f41_hflip_yuv444p_4f.hex");
fixture!(hflip_gbrp_4f, "f41_hflip_gbrp_4f.hex");

fixture!(hflip_yuv420p10le_4f, "f41_hflip_yuv420p10le_4f.hex");
fixture!(vflip_yuv420p_4f, "f41_vflip_yuv420p_4f.hex");
fixture!(vflip_gbrp_4f, "f41_vflip_gbrp_4f.hex");
fixture!(vflip_yuva420p_4f, "f41_vflip_yuva420p_4f.hex");
fixture!(vflip_yuv420p10le_4f, "f41_vflip_yuv420p10le_4f.hex");
fixture!(rad_yuv420p_4f, "f41_rad_yuv420p_4f.hex");
fixture!(rad_yuv444p_4f, "f41_rad_yuv444p_4f.hex");
fixture!(rad_gbrp_4f, "f41_rad_gbrp_4f.hex");
fixture!(rad_gray_4f, "f41_rad_gray_4f.hex");
fixture!(rad_yuv420p10le_4f, "f41_rad_yuv420p10le_4f.hex");
fixture!(rad_gbrpf32le_2f, "f41_rad_gbrpf32le_2f.hex");

// limitdiff
fixture!(ld1, "f41_ld1_yuv420p_default.hex");
fixture!(ld2, "f41_ld2_yuv420p_opts.hex");
fixture!(ld3, "f41_ld3_yuv420p_ref.hex");
fixture!(ld4, "f41_ld4_yuv444p_planes1.hex");
fixture!(ld5, "f41_ld5_gbrp_default.hex");
fixture!(ld6, "f41_ld6_yuv420p10le_opts.hex");

// mergeplanes
fixture!(mp1, "f41_mp1_default.hex");
fixture!(mp2, "f41_mp2_gbrap.hex");
fixture!(mp3, "f41_mp3_yuv420p.hex");
fixture!(mp4, "f41_mp4_mapping.hex");
fixture!(mp5, "f41_mp5_alpha.hex");
fixture!(mp6, "f41_mp6_four.hex");
fixture!(mp7, "f41_mp7_yuv420p10le.hex");

// varblur
fixture!(vb1, "f41_vb1_yuv420p_default.hex");
fixture!(vb2, "f41_vb2_yuv420p_r2_6_p1.hex");
fixture!(vb3, "f41_vb3_yuv444p_r1_4.hex");
fixture!(vb4, "f41_vb4_gbrp_default.hex");
fixture!(vb5, "f41_vb5_yuv420p10le_r0_12.hex");
fixture!(vb6, "f41_vb6_gbrpf32le_default.hex");
fixture!(vb7, "f41_vb7_gray_p1.hex");
fixture!(vb8, "f41_vb8_yuv420p_r4_4.hex");

// metadata filters
text_fixture!(id1_txt, "f41_id1_yuv420p.txt");
text_fixture!(id2_txt, "f41_id2_gbrp.txt");
text_fixture!(id3_txt, "f41_id3_yuva420p.txt");
text_fixture!(id4_txt, "f41_id4_yuv420p10le.txt");
text_fixture!(id5_txt, "f41_id5_self.txt");
text_fixture!(msad1_txt, "f41_msad1_yuv420p.txt");
text_fixture!(corr1_txt, "f41_corr1_yuv420p.txt");
text_fixture!(corr2_txt, "f41_corr2_gbrp.txt");
text_fixture!(corr3_txt, "f41_corr3_self.txt");
text_fixture!(corr4_txt, "f41_corr4_yuv420p10le.txt");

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
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt, w).expect("linesizes");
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
    let linesizes = rustmpeg_util::av_image_fill_linesizes(fmt, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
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
fn frames_from_raw(fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let n = frame_bytes(fmt, w, h);
    assert_eq!(raw.len() % n, 0, "rawvideo stream not frame aligned");
    raw.chunks(n).map(|c| video_frame(fmt, w, h, c)).collect()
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

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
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
        .map(|(raw, fmt)| frames_from_raw(*fmt, w, h, raw))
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

// ================================================================== tests

// -------------------------------------------------------------- limitdiff

fn run_limitdiff(f: &mut LimitDiffFilter, fmts: &[i32], raw: &[&[u8]]) -> Vec<u8> {
    let link = link_for(fmts[0], 32, 24);
    f.configure(&link).expect("configure");
    run_multi(&mut |frames| f.filter_frames(frames).expect("filter_frames"), fmts, 32, 24, raw)
}

#[test]
fn limitdiff_yuv420p_default() {
    let mut f = LimitDiffFilter::parse("").unwrap();
    assert_eq!(f.threshold, 1.0 / 255.0);
    assert_eq!(f.elasticity, 2.0);
    assert!(!f.reference);
    assert_eq!(f.planes, 0xF);
    let got = run_limitdiff(
        &mut f,
        &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P],
        &[&in_yuv420p_4f(), &hflip_yuv420p_4f()],
    );
    assert_bytes_eq("limitdiff default", &got, &ld1());
}

#[test]
fn limitdiff_yuv420p_options() {
    let mut f = LimitDiffFilter::parse("threshold=0.2:elasticity=3").unwrap();
    assert_eq!(f.threshold, 0.2f32);
    assert_eq!(f.elasticity, 3.0);
    let got = run_limitdiff(
        &mut f,
        &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P],
        &[&in_yuv420p_4f(), &hflip_yuv420p_4f()],
    );
    assert_bytes_eq("limitdiff opts", &got, &ld2());
}

#[test]
fn limitdiff_yuv420p_reference() {
    let mut f = LimitDiffFilter::parse("threshold=0.5:elasticity=1.5:reference=1").unwrap();
    assert!(f.reference);
    assert_eq!(f.inputs().len(), 3);
    let got = run_limitdiff(
        &mut f,
        &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P],
        &[&in_yuv420p_4f(), &hflip_yuv420p_4f(), &vflip_yuv420p_4f()],
    );
    assert_bytes_eq("limitdiff reference", &got, &ld3());
}

#[test]
fn limitdiff_yuv444p_planes1() {
    let mut f = LimitDiffFilter::parse("planes=1").unwrap();
    let got = run_limitdiff(
        &mut f,
        &[AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P],
        &[&in_yuv444p_4f(), &hflip_yuv444p_4f()],
    );
    assert_bytes_eq("limitdiff planes=1", &got, &ld4());
}

#[test]
fn limitdiff_gbrp_default() {
    let mut f = LimitDiffFilter::parse("").unwrap();
    let got = run_limitdiff(
        &mut f,
        &[AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP],
        &[&in_gbrp_4f(), &hflip_gbrp_4f()],
    );
    assert_bytes_eq("limitdiff gbrp", &got, &ld5());
}

#[test]
fn limitdiff_yuv420p10le() {
    let mut f = LimitDiffFilter::parse("threshold=0.1:elasticity=2.5").unwrap();
    let got = run_limitdiff(
        &mut f,
        &[AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P10LE],
        &[&in_yuv420p10le_4f(), &hflip_yuv420p10le_4f()],
    );
    assert_bytes_eq("limitdiff 10-bit", &got, &ld6());
}

#[test]
fn limitdiff_option_errors() {
    assert!(LimitDiffFilter::parse("threshold=-0.1").is_err());
    assert!(LimitDiffFilter::parse("threshold=1.1").is_err());
    assert!(LimitDiffFilter::parse("elasticity=11").is_err());
    assert!(LimitDiffFilter::parse("planes=16").is_err());
    assert!(LimitDiffFilter::parse("reference=2").is_err());
    assert!(LimitDiffFilter::parse("nope=1").is_err());
    // positional shorthand follows the AVOption table order
    let f = LimitDiffFilter::parse("0.2:3:1:15").unwrap();
    assert_eq!(f.threshold, 0.2f32);
    assert_eq!(f.elasticity, 3.0);
    assert!(f.reference);
    assert_eq!(f.planes, 15);
    // numeric values are expressions (write_number path)
    let f = LimitDiffFilter::parse("threshold=1/2").unwrap();
    assert_eq!(f.threshold, 0.5f32);
    assert_eq!(f.thr1, 0);
}

#[test]
fn limitdiff_rejects_format_and_inputs() {
    let mut f = LimitDiffFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).is_err());
    let mut f = LimitDiffFilter::parse("").unwrap();
    f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    let fr = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f()[..1152]);
    assert!(f.filter_frames(&[fr]).is_err());
}

// ------------------------------------------------------------- mergeplanes

fn run_mergeplanes(
    f: &mut MergePlanesFilter,
    fmts: &[i32],
    raw: &[&[u8]],
    out_fmt: i32,
) -> Vec<u8> {
    let link = link_for(fmts[0], 32, 24);
    f.configure(&link).expect("configure");
    let out = run_multi(
        &mut |frames| f.filter_frames(frames).expect("filter_frames"),
        fmts,
        32,
        24,
        raw,
    );
    assert_eq!(out.len() % frame_bytes(out_fmt, 32, 24), 0);
    out
}

#[test]
fn mergeplanes_default() {
    let mut f = MergePlanesFilter::parse("format=yuv444p").unwrap();
    assert_eq!(f.out_fmt, AV_PIX_FMT_YUV444P);
    assert_eq!(f.nb_inputs, 1);
    assert_eq!(f.map[0], rustmpeg_filter::filters41::Mapping { input: 0, plane: 0 });
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_YUV444P],
        &[&in_yuv444p_4f()],
        AV_PIX_FMT_YUV444P,
    );
    assert_bytes_eq("mergeplanes default", &got, &mp1());
}

#[test]
fn mergeplanes_gbrap() {
    let mut f = MergePlanesFilter::parse(
        "format=gbrap:map0s=0:map0p=0:map1s=0:map1p=1:map2s=0:map2p=2:map3s=0:map3p=0",
    )
    .unwrap();
    assert_eq!(f.nb_inputs, 1);
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_GBRP],
        &[&in_gbrp_4f()],
        AV_PIX_FMT_GBRAP,
    );
    assert_bytes_eq("mergeplanes gbrap", &got, &mp2());
}

#[test]
fn mergeplanes_yuv420p() {
    let mut f = MergePlanesFilter::parse(
        "format=yuv420p:map0s=0:map0p=0:map1s=1:map1p=1:map2s=0:map2p=2",
    )
    .unwrap();
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P],
        &[&in_yuv420p_4f(), &vflip_yuv420p_4f()],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("mergeplanes yuv420p", &got, &mp3());
}

#[test]
fn mergeplanes_mapping_option() {
    let mut f = MergePlanesFilter::parse("format=yuv444p:mapping=0x10").unwrap();
    assert_eq!(f.map[2], rustmpeg_filter::filters41::Mapping { input: 1, plane: 0 });
    assert_eq!(f.nb_inputs, 2);
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P],
        &[&in_yuv444p_4f(), &hflip_yuv444p_4f()],
        AV_PIX_FMT_YUV444P,
    );
    assert_bytes_eq("mergeplanes mapping", &got, &mp4());
    // `mapping` is applied after mapNs/mapNp and overrides them.
    let f = MergePlanesFilter::parse("format=yuv444p:mapping=0x10:map2p=3").unwrap();
    assert_eq!(f.map[2], rustmpeg_filter::filters41::Mapping { input: 1, plane: 0 });
}

#[test]
fn mergeplanes_alpha() {
    let mut f = MergePlanesFilter::parse(
        "format=yuva444p:map0s=0:map0p=0:map1s=0:map1p=1:map2s=0:map2p=2:map3s=1:map3p=3",
    )
    .unwrap();
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_YUVA444P, AV_PIX_FMT_YUVA444P],
        &[&in_yuva444p_4f(), &vflip_yuva444p_4f()],
        AV_PIX_FMT_YUVA444P,
    );
    assert_bytes_eq("mergeplanes alpha", &got, &mp5());
}

#[test]
fn mergeplanes_four_inputs() {
    let mut f = MergePlanesFilter::parse(
        "format=yuva444p:map0s=0:map0p=0:map1s=1:map1p=0:map2s=2:map2p=0:map3s=3:map3p=0",
    )
    .unwrap();
    assert_eq!(f.nb_inputs, 4);
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_YUV444P; 4],
        &[
            &in_yuv444p_4f(),
            &hflip_yuv444p_4f(),
            &vflip_yuv444p_4f(),
            &negate_yuv444p_4f(),
        ],
        AV_PIX_FMT_YUVA444P,
    );
    assert_bytes_eq("mergeplanes four", &got, &mp6());
}

#[test]
fn mergeplanes_yuv420p10le() {
    let mut f = MergePlanesFilter::parse(
        "format=yuv420p10le:map0s=0:map0p=0:map1s=1:map1p=1:map2s=0:map2p=2",
    )
    .unwrap();
    let got = run_mergeplanes(
        &mut f,
        &[AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P10LE],
        &[&in_yuv420p10le_4f(), &hflip_yuv420p10le_4f()],
        AV_PIX_FMT_YUV420P10LE,
    );
    assert_bytes_eq("mergeplanes 10-bit", &got, &mp7());
}

#[test]
fn mergeplanes_option_errors() {
    assert!(MergePlanesFilter::parse("map0p=4").is_err());
    assert!(MergePlanesFilter::parse("mapping=0x33333334").is_err());
    assert!(MergePlanesFilter::parse("format=rgb24").is_err()); // packed
    assert!(MergePlanesFilter::parse("format=gray").is_err()); // <2 components
    assert!(MergePlanesFilter::parse("nope=1").is_err());
    // positional order: mapping format map0s map0p ...
    let f = MergePlanesFilter::parse("0x10:yuv444p:0:0:0:0:0:0:0:0").unwrap();
    assert_eq!(f.out_fmt, AV_PIX_FMT_YUV444P);
    assert_eq!(f.map[2], rustmpeg_filter::filters41::Mapping { input: 1, plane: 0 });
}

#[test]
fn mergeplanes_rejects_bad_inputs() {
    let mut f = MergePlanesFilter::parse("format=yuva444p").unwrap();
    f.configure(&link_for(AV_PIX_FMT_YUV444P, 32, 24)).unwrap();
    // depth mismatch: 8-bit output mapped from a 16-bit input plane
    let fr8 = video_frame(AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_4f()[..2304]);
    let fmt16 = av_pix_fmt_from_name("yuv444p16le").unwrap();
    let fr16 = video_frame(fmt16, 32, 24, &{
        let mut raw = vec![0u8; 32 * 24 * 3 * 2];
        raw[1] = 1;
        raw
    });
    assert!(f.filter_frames(&[fr16]).is_err());
    // input count mismatch
    assert!(f.filter_frames(&[fr8.clone_ref(), fr8]).is_err());
}

// ----------------------------------------------------------------- varblur

fn run_varblur(f: &mut VarBlurFilter, fmt: i32, main_raw: &[u8], rad_raw: Option<&[u8]>) -> Vec<u8> {
    let link = link_for(fmt, 32, 24);
    f.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt, 32, 24, main_raw);
    let rads = rad_raw.map(|r| frames_from_raw(fmt, 32, 24, r));
    let mut out = Vec::new();
    for (i, m) in mains.into_iter().enumerate() {
        let rad = rads.as_ref().map(|r| r[i].clone_ref());
        let o = f.filter_pair(m, rad.as_ref()).expect("filter_pair");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn varblur_yuv420p_default() {
    let mut f = VarBlurFilter::parse("").unwrap();
    assert_eq!((f.min_radius, f.max_radius, f.planes), (0, 8, 0xF));
    let got = run_varblur(&mut f, AV_PIX_FMT_YUV420P, &in_yuv420p_4f(), Some(&rad_yuv420p_4f()));
    assert_bytes_eq("varblur default", &got, &vb1());
}

#[test]
fn varblur_yuv420p_radius_planes() {
    let mut f = VarBlurFilter::parse("min_r=2:max_r=6:planes=1").unwrap();
    let got = run_varblur(&mut f, AV_PIX_FMT_YUV420P, &in_yuv420p_4f(), Some(&rad_yuv420p_4f()));
    assert_bytes_eq("varblur min/max/planes", &got, &vb2());
}

#[test]
fn varblur_yuv444p() {
    let mut f = VarBlurFilter::parse("min_r=1:max_r=4").unwrap();
    let got = run_varblur(&mut f, AV_PIX_FMT_YUV444P, &in_yuv444p_4f(), Some(&rad_yuv444p_4f()));
    assert_bytes_eq("varblur yuv444p", &got, &vb3());
}

#[test]
fn varblur_gbrp() {
    let mut f = VarBlurFilter::parse("").unwrap();
    let got = run_varblur(&mut f, AV_PIX_FMT_GBRP, &in_gbrp_4f(), Some(&rad_gbrp_4f()));
    assert_bytes_eq("varblur gbrp", &got, &vb4());
}

#[test]
fn varblur_yuv420p10le() {
    let mut f = VarBlurFilter::parse("min_r=0:max_r=12").unwrap();
    let got = run_varblur(
        &mut f,
        AV_PIX_FMT_YUV420P10LE,
        &in_yuv420p10le_4f(),
        Some(&rad_yuv420p10le_4f()),
    );
    assert_bytes_eq("varblur 10-bit", &got, &vb5());
}

#[test]
fn varblur_gbrpf32le() {
    let mut f = VarBlurFilter::parse("").unwrap();
    let fmt = av_pix_fmt_from_name("gbrpf32le").unwrap();
    let got = run_varblur(&mut f, fmt, &in_gbrpf32le_2f(), Some(&rad_gbrpf32le_2f()));
    assert_bytes_eq("varblur gbrpf32le", &got, &vb6());
}

#[test]
fn varblur_gray_planes1() {
    let mut f = VarBlurFilter::parse("planes=1").unwrap();
    let got = run_varblur(&mut f, AV_PIX_FMT_GRAY8, &in_gray_4f(), Some(&rad_gray_4f()));
    assert_bytes_eq("varblur gray", &got, &vb7());
}

#[test]
fn varblur_min_equals_max_is_repaired() {
    let mut f = VarBlurFilter::parse("min_r=4:max_r=4").unwrap();
    let got = run_varblur(&mut f, AV_PIX_FMT_YUV420P, &in_yuv420p_4f(), Some(&rad_yuv420p_4f()));
    assert_eq!(f.max_radius, 5); // repaired at frame time
    assert_bytes_eq("varblur min==max", &got, &vb8());
}

#[test]
fn varblur_option_errors() {
    assert!(VarBlurFilter::parse("min_r=255").is_err());
    assert!(VarBlurFilter::parse("max_r=0").is_err());
    assert!(VarBlurFilter::parse("planes=16").is_err());
    assert!(VarBlurFilter::parse("nope=1").is_err());
    // max_r <= min_r is repaired at frame time, not at parse time
    let f = VarBlurFilter::parse("min_r=5:max_r=3").unwrap();
    assert_eq!((f.min_radius, f.max_radius), (5, 3));
}

#[test]
fn varblur_rejects_format_and_mismatch() {
    let mut f = VarBlurFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).is_err());
    let mut f = VarBlurFilter::parse("").unwrap();
    f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    let main = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f()[..1152]);
    // no radius frame: main passes through
    let out = f.filter_pair(main.clone_ref(), None).unwrap();
    assert_bytes_eq("varblur passthrough", &frame_to_raw(&out), &frame_to_raw(&main));
    // radius with a different size
    let rad = video_frame(AV_PIX_FMT_YUV420P, 16, 12, &{
        let mut raw = vec![0u8; 16 * 12 + 2 * 8 * 6];
        raw[0] = 5;
        raw
    });
    assert!(f.filter_pair(main, Some(&rad)).is_err());
}

// ------------------------------------------------------- identity / msad

fn check_meta(fx: &MetaFixture, frames: &[Vec<(String, String)>], summary: &str, name: &str) {
    assert_eq!(frames.len(), fx.frames.len(), "{name}: frame count");
    for (i, (got, want)) in frames.iter().zip(&fx.frames).enumerate() {
        assert_eq!(got, want, "{name}: frame {i} metadata");
    }
    assert_eq!(summary, fx.summary, "{name}: summary line");
}

fn run_identity(f: &mut IdentityFilter, fmt: i32, a: &[u8], b: &[u8]) -> (Vec<Vec<(String, String)>>, String) {
    let link = link_for(fmt, 32, 24);
    f.configure(&link).unwrap();
    let mains = frames_from_raw(fmt, 32, 24, a);
    let refs = frames_from_raw(fmt, 32, 24, b);
    let mut out = Vec::new();
    for (m, r) in mains.into_iter().zip(refs) {
        let o = f.filter_pair(m, Some(&r)).unwrap();
        out.push(metadata_entries(&o));
    }
    (out, f.log_line())
}

#[test]
fn identity_yuv420p() {
    let mut f = IdentityFilter::parse("").unwrap();
    let (frames, summary) = run_identity(
        &mut f,
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_4f(),
        &vflip_yuv420p_4f(),
    );
    check_meta(&parse_meta_fixture(id1_txt()), &frames, &summary, "identity yuv420p");
}

#[test]
fn identity_gbrp() {
    let mut f = IdentityFilter::parse("").unwrap();
    let (frames, summary) =
        run_identity(&mut f, AV_PIX_FMT_GBRP, &in_gbrp_4f(), &vflip_gbrp_4f());
    check_meta(&parse_meta_fixture(id2_txt()), &frames, &summary, "identity gbrp");
}

#[test]
fn identity_yuva420p() {
    let mut f = IdentityFilter::parse("").unwrap();
    let (frames, summary) = run_identity(
        &mut f,
        AV_PIX_FMT_YUVA420P,
        &in_yuva420p_4f(),
        &vflip_yuva420p_4f(),
    );
    check_meta(&parse_meta_fixture(id3_txt()), &frames, &summary, "identity yuva420p");
}

#[test]
fn identity_yuv420p10le() {
    let mut f = IdentityFilter::parse("").unwrap();
    let (frames, summary) = run_identity(
        &mut f,
        AV_PIX_FMT_YUV420P10LE,
        &in_yuv420p10le_4f(),
        &vflip_yuv420p10le_4f(),
    );
    check_meta(&parse_meta_fixture(id4_txt()), &frames, &summary, "identity 10-bit");
}

#[test]
fn identity_self() {
    let mut f = IdentityFilter::parse("").unwrap();
    let (frames, summary) = run_identity(
        &mut f,
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_4f(),
        &in_yuv420p_4f(),
    );
    check_meta(&parse_meta_fixture(id5_txt()), &frames, &summary, "identity self");
}

#[test]
fn msad_yuv420p() {
    let mut f = IdentityFilter::parse_msad("").unwrap();
    assert!(f.is_msad);
    let (frames, summary) = run_identity(
        &mut f,
        AV_PIX_FMT_YUV420P,
        &in_yuv420p_4f(),
        &vflip_yuv420p_4f(),
    );
    check_meta(&parse_meta_fixture(msad1_txt()), &frames, &summary, "msad yuv420p");
}

#[test]
fn identity_option_and_format_errors() {
    assert!(IdentityFilter::parse("nope=1").is_err());
    assert!(IdentityFilter::parse_msad("nope=1").is_err());
    let mut f = IdentityFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).is_err());
}

#[test]
fn identity_no_reference_passthrough() {
    let mut f = IdentityFilter::parse("").unwrap();
    f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    let fr = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f()[..1152]);
    let want = frame_to_raw(&fr);
    let out = f.filter_pair(fr, None).unwrap();
    assert_bytes_eq("identity passthrough", &frame_to_raw(&out), &want);
    assert!(metadata_entries(&out).is_empty());
    assert_eq!(f.nb_frames, 0);
}

// -------------------------------------------------------------------- corr

fn run_corr(f: &mut CorrFilter, fmt: i32, a: &[u8], b: &[u8]) -> (Vec<Vec<(String, String)>>, String) {
    let link = link_for(fmt, 32, 24);
    f.configure(&link).unwrap();
    let mains = frames_from_raw(fmt, 32, 24, a);
    let refs = frames_from_raw(fmt, 32, 24, b);
    let mut out = Vec::new();
    for (m, r) in mains.into_iter().zip(refs) {
        let o = f.filter_pair(m, Some(&r)).unwrap();
        out.push(metadata_entries(&o));
    }
    (out, f.log_line())
}

#[test]
fn corr_yuv420p() {
    let mut f = CorrFilter::parse("").unwrap();
    let (frames, summary) =
        run_corr(&mut f, AV_PIX_FMT_YUV420P, &in_yuv420p_4f(), &vflip_yuv420p_4f());
    check_meta(&parse_meta_fixture(corr1_txt()), &frames, &summary, "corr yuv420p");
}

#[test]
fn corr_gbrp() {
    let mut f = CorrFilter::parse("").unwrap();
    let (frames, summary) = run_corr(&mut f, AV_PIX_FMT_GBRP, &in_gbrp_4f(), &vflip_gbrp_4f());
    check_meta(&parse_meta_fixture(corr2_txt()), &frames, &summary, "corr gbrp");
}

#[test]
fn corr_yuv420p10le() {
    let mut f = CorrFilter::parse("").unwrap();
    let (frames, summary) = run_corr(
        &mut f,
        AV_PIX_FMT_YUV420P10LE,
        &in_yuv420p10le_4f(),
        &vflip_yuv420p10le_4f(),
    );
    check_meta(
        &parse_meta_fixture(corr4_txt()),
        &frames,
        &summary,
        "corr 10-bit",
    );
}

#[test]
fn corr_self() {
    let mut f = CorrFilter::parse("").unwrap();
    let (frames, summary) =
        run_corr(&mut f, AV_PIX_FMT_YUV420P, &in_yuv420p_4f(), &in_yuv420p_4f());
    check_meta(&parse_meta_fixture(corr3_txt()), &frames, &summary, "corr self");
}

#[test]
fn corr_option_and_format_errors() {
    assert!(CorrFilter::parse("nope=1").is_err());
    let mut f = CorrFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).is_err());
    let mut f = CorrFilter::parse("").unwrap();
    f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    let fr = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_4f()[..1152]);
    let want = frame_to_raw(&fr);
    let out = f.filter_pair(fr, None).unwrap();
    assert_bytes_eq("corr passthrough", &frame_to_raw(&out), &want);
    assert!(metadata_entries(&out).is_empty());
}
