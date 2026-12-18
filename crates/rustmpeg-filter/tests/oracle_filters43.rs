//! Oracle differential for the filters43 filters (stack, vif, xpsnr,
//! vmafmotion, fsync).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w103_filters43` from pinned
//! rawvideo inputs (testsrc2/testsrc, rate 5, 4 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and explicit
//! filter graphs. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job.
//!
//! Pixel-filter cases (`stack`) compare the full rawvideo output stream
//! byte-exactly. Metadata-filter cases (`vif`, `xpsnr`, `vmafmotion`)
//! compare every `lavfi.*` frame metadata entry (captured with
//! `metadata=mode=print`), the `uninit()` summary log lines and the optional
//! stats-file text. `fsync` compares the output frame sequence byte-exactly
//! plus the `showinfo` pts sequence.
//!
//! Reproducing commands (inputs are the embedded `f43_in_*` fixtures; the
//! rawvideo demuxer options are `-f rawvideo -pix_fmt F -s WxH -r 5`):
//!
//! * stack: `-i a -i b ... -filter_complex "[0][1]hstack=inputs=2"` (or
//!   `vstack`, `xstack=...`) `-f rawvideo -`.
//! * vif: `-i main -i ref -filter_complex "[0][1]vif,metadata=mode=print"
//!   -f null -`.
//! * xpsnr: `-i main -i ref -filter_complex
//!   "[0][1]xpsnr[:stats_file=...],metadata=mode=print" -f null -`.
//! * vmafmotion: `-i main -vf
//!   "vmafmotion[:stats_file=...],metadata=mode=print" -f null -`.
//! * fsync: `-i main -vf "fsync=file=MAP,showinfo" -f rawvideo -`.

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

use rustmpeg_filter::filters43::{
    FsyncFilter, StackFilter, VifFilter, VmafMotionFilter, XpsnrFilter, draw_supported_formats,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVFrame, AVRational, av_pix_fmt_desc_get};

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
fixture!(in_yuv420p_32, "f43_in_yuv420p_32_4f.hex");
fixture!(in_yuv420p_b_32, "f43_in_yuv420p_b_32_4f.hex");
fixture!(in_gray_32, "f43_in_gray_32_4f.hex");
fixture!(in_gray_b_32, "f43_in_gray_b_32_4f.hex");
fixture!(in_yuv444p_32, "f43_in_yuv444p_32_4f.hex");
fixture!(in_yuv444p_b_32, "f43_in_yuv444p_b_32_4f.hex");
fixture!(in_yuv420p_16, "f43_in_yuv420p_16_4f.hex");
fixture!(in_yuv420p_b_16, "f43_in_yuv420p_b_16_4f.hex");
fixture!(in_yuv420p_20, "f43_in_yuv420p_20_4f.hex");
fixture!(in_rgb24_16, "f43_in_rgb24_16_4f.hex");
fixture!(in_rgb24_b_16, "f43_in_rgb24_b_16_4f.hex");
fixture!(in_yuv420p10_32, "f43_in_yuv420p10_32_4f.hex");
fixture!(in_yuv420p10_b_32, "f43_in_yuv420p10_b_32_4f.hex");
fixture!(in_yuv420p_64, "f43_in_yuv420p_64_4f.hex");
fixture!(in_yuv420p_b_64, "f43_in_yuv420p_b_64_4f.hex");
fixture!(in_gbrp_64, "f43_in_gbrp_64_4f.hex");
fixture!(in_gbrp_b_64, "f43_in_gbrp_b_64_4f.hex");
fixture!(in_gray_16, "f43_in_gray_16_4f.hex");
fixture!(in_gray_b_16, "f43_in_gray_b_16_4f.hex");
fixture!(in_yuyv422_16, "f43_in_yuyv422_16_4f.hex");
fixture!(in_yuyv422_b_16, "f43_in_yuyv422_b_16_4f.hex");
fixture!(in_yuv422p_64, "f43_in_yuv422p_64_4f.hex");
fixture!(in_yuv422p_b_64, "f43_in_yuv422p_b_64_4f.hex");

// stack
fixture!(st1, "f43_st1_hstack.hex");
fixture!(st2, "f43_st2_vstack.hex");
fixture!(st3, "f43_st3_xstack_grid.hex");
fixture!(st4, "f43_st4_xstack_layout.hex");
fixture!(st5, "f43_st5_xstack_fill.hex");
fixture!(st6, "f43_st6_hstack_rgb24.hex");
fixture!(st7, "f43_st7_xstack_h.hex");
fixture!(st8, "f43_st8_xstack_fill_rgb.hex");
fixture!(st9, "f43_st9_hstack_gray.hex");
fixture!(st10, "f43_st10_xstack_fill_gray.hex");
fixture!(st11, "f43_st11_hstack_yuyv422.hex");
fixture!(st12, "f43_st12_hstack3.hex");

// metadata
text_fixture!(vif1_txt, "f43_vif1_yuv420p.txt");
text_fixture!(vif2_txt, "f43_vif2_gray.txt");
text_fixture!(vif3_txt, "f43_vif3_yuv444p.txt");
text_fixture!(vif4_txt, "f43_vif4_identical.txt");
text_fixture!(vif5_txt, "f43_vif5_yuv420p10.txt");
text_fixture!(x1_txt, "f43_x1_yuv420p.txt");
text_fixture!(x2_txt, "f43_x2_gbrp.txt");
text_fixture!(x3_txt, "f43_x3_identical.txt");
text_fixture!(x4_txt, "f43_x4_yuv420p10.txt");
text_fixture!(x5_txt, "f43_x5_yuv420p_stats.txt");
text_fixture!(x6_txt, "f43_x6_yuv422p.txt");
text_fixture!(vm1_txt, "f43_vm1_yuv420p.txt");
text_fixture!(vm2_txt, "f43_vm2_gray.txt");
text_fixture!(vm3_txt, "f43_vm3_yuv420p10.txt");
text_fixture!(vm4_txt, "f43_vm4_stats.txt");
text_fixture!(vm5_txt, "f43_vm5_yuv444p.txt");

// fsync
fixture!(fs1, "f43_fs1_dupdrop.hex");
fixture!(fs2, "f43_fs2_dups.hex");
fixture!(fs4, "f43_fs4_tb.hex");
text_fixture!(fs1_pts, "f43_fs1_dupdrop_pts.txt");
text_fixture!(fs2_pts, "f43_fs2_dups_pts.txt");
text_fixture!(fs4_pts, "f43_fs4_tb_pts.txt");

const MAP1: &str = "0 0 1/5\n0 10 1/5\n1 20 1/5\n2 30 1/5\n3 40 1/5\n4 50 1/5\n";
const MAP2: &str = "0 0 1/5\n0 1 1/5\n0 2 1/5\n0 3 1/5\n0 4 1/5\n0 5 1/5\n";
const MAP3: &str = "0 0 1/5\nx y z\n";
const MAP4: &str = "0 0 1/5\n2 7 1/10\n";
const MAP5: &str = concat!(
    "0 0 1/5\n",
    "                                                                                                                                                                                                                                                                                                        ",
    "0 10 1/5\n"
);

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

// ------------------------------------------------------- metadata plumbing

#[derive(Debug, Default)]
struct MetaFixture {
    frames: Vec<Vec<(String, String)>>,
    summary: Vec<String>,
    stats: String,
}

fn parse_meta_fixture(s: &str) -> MetaFixture {
    let mut fx = MetaFixture::default();
    for line in s.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("SUMMARY ") {
            fx.summary.push(rest.to_string());
            continue;
        }
        if let Some(rest) = line.strip_prefix("STATS ") {
            fx.stats = rest.replace("\\n", "\n");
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

fn check_meta(name: &str, fx: &MetaFixture, frames: &[Vec<(String, String)>], summary: &[String]) {
    assert_eq!(frames.len(), fx.frames.len(), "{name}: frame count");
    for (i, (got, want)) in frames.iter().zip(&fx.frames).enumerate() {
        assert_eq!(got, want, "{name}: frame {i} metadata");
    }
    assert_eq!(summary, fx.summary.as_slice(), "{name}: summary lines");
}

// ================================================================== stack

fn run_stack(f: &mut StackFilter, fmts: &[i32], dims: &[(i32, i32)], raws: &[&[u8]]) -> Vec<u8> {
    let link = link_for(fmts[0], dims[0].0, dims[0].1);
    f.configure(&link).expect("configure");
    let streams: Vec<Vec<AVFrame>> = raws
        .iter()
        .zip(fmts)
        .zip(dims)
        .map(|((raw, fmt_id), (w, h))| frames_from_raw(*fmt_id, *w, *h, raw))
        .collect();
    let n = streams[0].len();
    assert!(streams.iter().all(|s| s.len() == n));
    let mut out = Vec::new();
    for i in 0..n {
        let frames: Vec<AVFrame> = streams.iter().map(|s| s[i].clone_ref()).collect();
        out.extend_from_slice(&frame_to_raw(
            &f.filter_frames(&frames).expect("filter_frames"),
        ));
    }
    out
}

#[test]
fn stack_hstack() {
    let mut f = StackFilter::parse("hstack", "").unwrap();
    assert_eq!(f.nb_inputs, 2);
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"), fmt("yuv420p")],
        &[(16, 12), (16, 12)],
        &[&in_yuv420p_16(), &in_yuv420p_b_16()],
    );
    assert_bytes_eq("hstack", &got, &st1());
}

#[test]
fn stack_vstack() {
    let mut f = StackFilter::parse("vstack", "inputs=2").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"), fmt("yuv420p")],
        &[(16, 12), (16, 12)],
        &[&in_yuv420p_16(), &in_yuv420p_b_16()],
    );
    assert_bytes_eq("vstack", &got, &st2());
}

#[test]
fn stack_xstack_grid() {
    let mut f = StackFilter::parse("xstack", "inputs=4:grid=2x2").unwrap();
    assert_eq!((f.nb_grid_rows, f.nb_grid_columns), (2, 2));
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"); 4],
        &[(16, 12); 4],
        &[
            &in_yuv420p_16(),
            &in_yuv420p_b_16(),
            &in_yuv420p_16(),
            &in_yuv420p_b_16(),
        ],
    );
    assert_bytes_eq("xstack grid", &got, &st3());
}

#[test]
fn stack_xstack_layout() {
    let mut f = StackFilter::parse("xstack", "inputs=2:layout=0_0|w0_0").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"), fmt("yuv420p")],
        &[(16, 12), (16, 12)],
        &[&in_yuv420p_16(), &in_yuv420p_b_16()],
    );
    assert_bytes_eq("xstack layout", &got, &st4());
}

#[test]
fn stack_xstack_fill() {
    let mut f = StackFilter::parse("xstack", "inputs=2:layout=0_0|w0_h0:fill=red").unwrap();
    assert!(f.fillcolor_enable);
    assert_eq!(f.fillcolor, [255, 0, 0, 255]);
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"), fmt("yuv420p")],
        &[(16, 12), (16, 12)],
        &[&in_yuv420p_16(), &in_yuv420p_b_16()],
    );
    assert_bytes_eq("xstack fill", &got, &st5());
}

#[test]
fn stack_hstack_rgb24() {
    let mut f = StackFilter::parse("hstack", "").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("rgb24"), fmt("rgb24")],
        &[(16, 12), (16, 12)],
        &[&in_rgb24_16(), &in_rgb24_b_16()],
    );
    assert_bytes_eq("hstack rgb24", &got, &st6());
}

#[test]
fn stack_xstack_layout_h() {
    let mut f = StackFilter::parse("xstack", "inputs=2:layout=0_0|0_h0").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"), fmt("yuv420p")],
        &[(16, 12), (16, 12)],
        &[&in_yuv420p_16(), &in_yuv420p_b_16()],
    );
    assert_bytes_eq("xstack layout h0", &got, &st7());
}

#[test]
fn stack_xstack_fill_rgb() {
    let mut f = StackFilter::parse("xstack", "inputs=2:layout=0_0|w0_h0:fill=0x336699").unwrap();
    assert!(f.fillcolor_enable);
    assert_eq!(f.fillcolor, [0x33, 0x66, 0x99, 255]);
    let got = run_stack(
        &mut f,
        &[fmt("rgb24"), fmt("rgb24")],
        &[(16, 12), (16, 12)],
        &[&in_rgb24_16(), &in_rgb24_b_16()],
    );
    assert_bytes_eq("xstack fill rgb", &got, &st8());
}

#[test]
fn stack_hstack_gray() {
    let mut f = StackFilter::parse("hstack", "").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("gray"), fmt("gray")],
        &[(16, 12), (16, 12)],
        &[&in_gray_16(), &in_gray_b_16()],
    );
    assert_bytes_eq("hstack gray", &got, &st9());
}

#[test]
fn stack_xstack_fill_gray() {
    let mut f = StackFilter::parse("xstack", "inputs=2:layout=0_0|w0_h0:fill=red").unwrap();
    // The rawvideo decoder tags gray input as full range ("pc"), which the
    // graph propagates to the link; this crate's Link has no colour fields,
    // so the caller supplies them on the filter.
    f.color_range = 2; // AVCOL_RANGE_JPEG
    let got = run_stack(
        &mut f,
        &[fmt("gray"), fmt("gray")],
        &[(16, 12), (16, 12)],
        &[&in_gray_16(), &in_gray_b_16()],
    );
    assert_bytes_eq("xstack fill gray", &got, &st10());
}

#[test]
fn stack_hstack_yuyv422() {
    let mut f = StackFilter::parse("hstack", "").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("yuyv422"), fmt("yuyv422")],
        &[(16, 12), (16, 12)],
        &[&in_yuyv422_16(), &in_yuyv422_b_16()],
    );
    assert_bytes_eq("hstack yuyv422", &got, &st11());
}

#[test]
fn stack_hstack3() {
    let mut f = StackFilter::parse("hstack", "inputs=3").unwrap();
    let got = run_stack(
        &mut f,
        &[fmt("yuv420p"); 3],
        &[(16, 12), (20, 12), (16, 12)],
        &[&in_yuv420p_16(), &in_yuv420p_20(), &in_yuv420p_b_16()],
    );
    assert_bytes_eq("hstack 3 inputs", &got, &st12());
}

#[test]
fn stack_options() {
    let f = StackFilter::parse("hstack", "").unwrap();
    assert_eq!(f.nb_inputs, 2);
    assert!(!f.shortest);
    assert_eq!(f.fillcolor_str, "none");
    assert!(!f.fillcolor_enable);
    let f = StackFilter::parse("hstack", "shortest=1").unwrap();
    assert!(f.shortest);
    let f = StackFilter::parse("xstack", "inputs=2:grid=2x1").unwrap();
    assert_eq!((f.nb_grid_rows, f.nb_grid_columns), (1, 2));
    assert_eq!(f.nb_inputs, 2);
    // draw-supported list used when fill is enabled
    let fmts = draw_supported_formats();
    assert!(fmts.contains(&fmt("yuv420p")));
    assert!(fmts.contains(&fmt("rgb24")));
    assert!(!fmts.contains(&fmt("pal8")));
}

#[test]
fn stack_option_errors() {
    assert!(StackFilter::parse("hstack", "inputs=1").is_err());
    assert!(StackFilter::parse("xstack", "inputs=2:grid=2x2:layout=0_0|w0_0").is_err());
    assert!(StackFilter::parse("xstack", "inputs=3").is_err());
    assert!(StackFilter::parse("hstack", "nope=1").is_err());
    // A layout with fewer entries than inputs fails at config time.
    let mut f = StackFilter::parse("xstack", "inputs=2:layout=0_0").unwrap();
    let link = link_for(fmt("yuv420p"), 16, 12);
    f.configure(&link).unwrap();
    let frames = frames_from_raw(fmt("yuv420p"), 16, 12, &in_yuv420p_16());
    assert!(
        f.filter_frames(&[frames[0].clone_ref(), frames[1].clone_ref()])
            .is_err()
    );
    // An unparsable fill silently disables filling.
    let f = StackFilter::parse("xstack", "inputs=2:grid=1x2:fill=notacolor").unwrap();
    assert!(!f.fillcolor_enable);
}

// ==================================================================== vif

fn run_vif_meta(
    f: &mut VifFilter,
    main: &AVFrame,
    reference: &AVFrame,
) -> (AVFrame, Vec<(String, String)>) {
    let out = f
        .filter_frames(&[main.clone_ref(), reference.clone_ref()])
        .expect("vif");
    let meta = metadata_entries(&out);
    (out, meta)
}

fn run_vif_case(
    f: &mut VifFilter,
    fmt_id: i32,
    w: i32,
    h: i32,
    main_raw: &[u8],
    ref_raw: &[u8],
) -> Vec<Vec<(String, String)>> {
    let link = link_for(fmt_id, w, h);
    f.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt_id, w, h, main_raw);
    let refs = frames_from_raw(fmt_id, w, h, ref_raw);
    mains
        .iter()
        .zip(&refs)
        .map(|(m, r)| run_vif_meta(f, m, r).1)
        .collect()
}

#[test]
fn vif_yuv420p() {
    let mut f = VifFilter::parse("").unwrap();
    let got = run_vif_case(
        &mut f,
        fmt("yuv420p"),
        32,
        24,
        &in_yuv420p_32(),
        &in_yuv420p_b_32(),
    );
    check_meta(
        "vif yuv420p",
        &parse_meta_fixture(vif1_txt()),
        &got,
        &f.log_lines(),
    );
}

#[test]
fn vif_gray() {
    let mut f = VifFilter::parse("").unwrap();
    let got = run_vif_case(&mut f, fmt("gray"), 32, 24, &in_gray_32(), &in_gray_b_32());
    check_meta(
        "vif gray",
        &parse_meta_fixture(vif2_txt()),
        &got,
        &f.log_lines(),
    );
}

#[test]
fn vif_yuv444p() {
    let mut f = VifFilter::parse("").unwrap();
    let got = run_vif_case(
        &mut f,
        fmt("yuv444p"),
        32,
        24,
        &in_yuv444p_32(),
        &in_yuv444p_b_32(),
    );
    check_meta(
        "vif yuv444p",
        &parse_meta_fixture(vif3_txt()),
        &got,
        &f.log_lines(),
    );
}

#[test]
fn vif_identical() {
    let mut f = VifFilter::parse("").unwrap();
    let got = run_vif_case(
        &mut f,
        fmt("yuv420p"),
        32,
        24,
        &in_yuv420p_32(),
        &in_yuv420p_32(),
    );
    check_meta(
        "vif identical",
        &parse_meta_fixture(vif4_txt()),
        &got,
        &f.log_lines(),
    );
}

#[test]
fn vif_10bit() {
    let mut f = VifFilter::parse("").unwrap();
    let got = run_vif_case(
        &mut f,
        fmt("yuv420p10le"),
        32,
        24,
        &in_yuv420p10_32(),
        &in_yuv420p10_b_32(),
    );
    check_meta(
        "vif yuv420p10",
        &parse_meta_fixture(vif5_txt()),
        &got,
        &f.log_lines(),
    );
}

#[test]
fn vif_options() {
    let f = VifFilter::parse("").unwrap();
    assert_eq!(f.nb_frames, 0);
    assert_eq!(f.factor, 1.0);
    assert!(VifFilter::formats().contains(&fmt("yuv420p")));
    assert!(VifFilter::formats().contains(&fmt("gray16le")));
    assert!(!VifFilter::formats().contains(&fmt("rgb24")));
    assert_eq!(f.log_lines().len(), 0);
}

#[test]
fn vif_errors() {
    assert!(VifFilter::parse("foo=1").is_err());
    let mut f = VifFilter::parse("").unwrap();
    let link = link_for(fmt("rgb24"), 32, 24);
    assert!(f.configure(&link).is_err());
}

// ================================================================== xpsnr

fn run_xpsnr_case(
    f: &mut XpsnrFilter,
    fmt_id: i32,
    w: i32,
    h: i32,
    main_raw: &[u8],
    ref_raw: &[u8],
) -> Vec<Vec<(String, String)>> {
    let link = link_for(fmt_id, w, h);
    f.configure(&link).expect("configure");
    let mains = frames_from_raw(fmt_id, w, h, main_raw);
    let refs = frames_from_raw(fmt_id, w, h, ref_raw);
    mains
        .iter()
        .zip(&refs)
        .map(|(m, r)| {
            let out = f
                .filter_frames(&[m.clone_ref(), r.clone_ref()])
                .expect("xpsnr");
            metadata_entries(&out)
        })
        .collect()
}

#[test]
fn xpsnr_yuv420p() {
    let mut f = XpsnrFilter::parse("").unwrap();
    let got = run_xpsnr_case(
        &mut f,
        fmt("yuv420p"),
        64,
        36,
        &in_yuv420p_64(),
        &in_yuv420p_b_64(),
    );
    check_meta(
        "xpsnr yuv420p",
        &parse_meta_fixture(x1_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn xpsnr_gbrp() {
    let mut f = XpsnrFilter::parse("").unwrap();
    let got = run_xpsnr_case(&mut f, fmt("gbrp"), 64, 36, &in_gbrp_64(), &in_gbrp_b_64());
    check_meta(
        "xpsnr gbrp",
        &parse_meta_fixture(x2_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn xpsnr_identical() {
    let mut f = XpsnrFilter::parse("").unwrap();
    let got = run_xpsnr_case(
        &mut f,
        fmt("yuv420p"),
        64,
        36,
        &in_yuv420p_64(),
        &in_yuv420p_64(),
    );
    check_meta(
        "xpsnr identical",
        &parse_meta_fixture(x3_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn xpsnr_yuv420p10() {
    let mut f = XpsnrFilter::parse("").unwrap();
    let got = run_xpsnr_case(
        &mut f,
        fmt("yuv420p10le"),
        32,
        24,
        &in_yuv420p10_32(),
        &in_yuv420p10_b_32(),
    );
    check_meta(
        "xpsnr yuv420p10",
        &parse_meta_fixture(x4_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn xpsnr_stats() {
    let mut f = XpsnrFilter::parse("stats_file=out.txt").unwrap();
    assert_eq!(f.stats_file.as_deref(), Some("out.txt"));
    let got = run_xpsnr_case(
        &mut f,
        fmt("yuv420p"),
        64,
        36,
        &in_yuv420p_64(),
        &in_yuv420p_b_64(),
    );
    let fx = parse_meta_fixture(x5_txt());
    check_meta("xpsnr stats", &fx, &got, &[f.log_line().unwrap()]);
    assert_eq!(f.stats_text(), fx.stats, "xpsnr stats text");
}

#[test]
fn xpsnr_yuv422p() {
    let mut f = XpsnrFilter::parse("").unwrap();
    let got = run_xpsnr_case(
        &mut f,
        fmt("yuv422p"),
        64,
        36,
        &in_yuv422p_64(),
        &in_yuv422p_b_64(),
    );
    check_meta(
        "xpsnr yuv422p",
        &parse_meta_fixture(x6_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn xpsnr_options() {
    let f = XpsnrFilter::parse("").unwrap();
    assert_eq!(f.stats_file, None);
    let f = XpsnrFilter::parse("f=stats.txt").unwrap();
    assert_eq!(f.stats_file.as_deref(), Some("stats.txt"));
    assert!(f.log_line().is_none());
}

#[test]
fn xpsnr_errors() {
    assert!(XpsnrFilter::parse("foo=1").is_err());
    let mut f = XpsnrFilter::parse("").unwrap();
    let link = link_for(fmt("yuv420p"), 64, 36);
    f.configure(&link).unwrap();
    let frames = frames_from_raw(fmt("yuv420p"), 64, 36, &in_yuv420p_64());
    // reference of a different size/format is rejected
    let mut other = frames[0].clone_ref();
    other.width -= 2;
    assert!(f.filter_frames(&[frames[0].clone_ref(), other]).is_err());
}

// ============================================================= vmafmotion

fn run_vmaf_case(
    f: &mut VmafMotionFilter,
    fmt_id: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<Vec<(String, String)>> {
    let link = link_for(fmt_id, w, h);
    f.configure(&link).expect("configure");
    frames_from_raw(fmt_id, w, h, raw)
        .iter()
        .map(|fr| {
            let out = f.filter_frame(&link, fr.clone_ref()).expect("vmafmotion");
            metadata_entries(&out)
        })
        .collect()
}

#[test]
fn vmafmotion_yuv420p() {
    let mut f = VmafMotionFilter::parse("").unwrap();
    let got = run_vmaf_case(&mut f, fmt("yuv420p"), 32, 24, &in_yuv420p_32());
    check_meta(
        "vmafmotion yuv420p",
        &parse_meta_fixture(vm1_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn vmafmotion_gray() {
    let mut f = VmafMotionFilter::parse("").unwrap();
    let got = run_vmaf_case(&mut f, fmt("gray"), 32, 24, &in_gray_32());
    check_meta(
        "vmafmotion gray",
        &parse_meta_fixture(vm2_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn vmafmotion_yuv420p10() {
    let mut f = VmafMotionFilter::parse("").unwrap();
    let got = run_vmaf_case(&mut f, fmt("yuv420p10le"), 32, 24, &in_yuv420p10_32());
    check_meta(
        "vmafmotion yuv420p10",
        &parse_meta_fixture(vm3_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn vmafmotion_stats() {
    let mut f = VmafMotionFilter::parse("stats_file=m.txt").unwrap();
    let got = run_vmaf_case(&mut f, fmt("yuv420p"), 32, 24, &in_yuv420p_32());
    let fx = parse_meta_fixture(vm4_txt());
    check_meta("vmafmotion stats", &fx, &got, &[f.log_line().unwrap()]);
    assert_eq!(f.stats_text(), fx.stats, "vmafmotion stats text");
}

#[test]
fn vmafmotion_yuv444p() {
    let mut f = VmafMotionFilter::parse("").unwrap();
    let got = run_vmaf_case(&mut f, fmt("yuv444p"), 32, 24, &in_yuv444p_32());
    check_meta(
        "vmafmotion yuv444p",
        &parse_meta_fixture(vm5_txt()),
        &got,
        &[f.log_line().unwrap()],
    );
}

#[test]
fn vmafmotion_options() {
    let f = VmafMotionFilter::parse("").unwrap();
    assert_eq!(f.stats_file, None);
    let f = VmafMotionFilter::parse("stats_file=m.txt").unwrap();
    assert_eq!(f.stats_file.as_deref(), Some("m.txt"));
    assert!(f.log_line().is_none());
}

#[test]
fn vmafmotion_errors() {
    assert!(VmafMotionFilter::parse("foo=1").is_err());
    let mut f = VmafMotionFilter::parse("").unwrap();
    // RGB is rejected by query_formats/config.
    assert!(f.configure(&link_for(fmt("rgb24"), 32, 24)).is_err());
    // too small (w < 3 || h < 3)
    assert!(f.configure(&link_for(fmt("yuv420p"), 2, 2)).is_err());
}

// ================================================================== fsync

fn run_fsync(f: &mut FsyncFilter, map: &str, raw: &[u8]) -> (Vec<u8>, Vec<i64>) {
    f.init_map(map).expect("init_map");
    let frames = frames_from_raw(fmt("yuv420p"), 32, 24, raw);
    let mut outs = Vec::new();
    for fr in frames {
        outs.extend(f.push(fr).expect("push"));
    }
    outs.extend(f.flush().expect("flush"));
    let pts = outs.iter().map(|o| o.pts).collect();
    let mut bytes = Vec::new();
    for o in &outs {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    (bytes, pts)
}

fn pts_fixture(s: &str) -> Vec<i64> {
    s.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

#[test]
fn fsync_dupdrop() {
    let mut f = FsyncFilter::parse("").unwrap();
    assert_eq!(f.filename, "");
    let (bytes, pts) = run_fsync(&mut f, MAP1, &in_yuv420p_32());
    assert_bytes_eq("fsync dupdrop", &bytes, &fs1());
    assert_eq!(pts, pts_fixture(fs1_pts()));
}

#[test]
fn fsync_dups() {
    let mut f = FsyncFilter::parse("f=map.txt").unwrap();
    assert_eq!(f.filename, "map.txt");
    let (bytes, pts) = run_fsync(&mut f, MAP2, &in_yuv420p_32());
    assert_bytes_eq("fsync dups", &bytes, &fs2());
    assert_eq!(pts, pts_fixture(fs2_pts()));
}

#[test]
fn fsync_timebase() {
    let mut f = FsyncFilter::parse("").unwrap();
    let (bytes, pts) = run_fsync(&mut f, MAP4, &in_yuv420p_32());
    assert_bytes_eq("fsync tb", &bytes, &fs4());
    assert_eq!(pts, pts_fixture(fs4_pts()));
}

#[test]
fn fsync_invalid_map() {
    // first line is bad: config_props fails
    let mut f = FsyncFilter::parse("").unwrap();
    assert_eq!(f.init_map("garbage\n"), Err(AVERROR_INVALIDDATA));
    assert_eq!(f.init_map(""), Err(rustmpeg_util::AVERROR_EOF));
    // later line is bad: activate fails after the first output
    let mut f = FsyncFilter::parse("").unwrap();
    f.init_map(MAP3).unwrap();
    let frames = frames_from_raw(fmt("yuv420p"), 32, 24, &in_yuv420p_32());
    let mut err = None;
    for fr in frames {
        match f.push(fr) {
            Ok(_) => {}
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    assert_eq!(err, Some(AVERROR_INVALIDDATA));
}

#[test]
fn fsync_long_line() {
    // A map line longer than the 256-byte buffer makes buf_reload fail and the
    // filter returns -1 (EPERM), exactly like the C.
    let mut f = FsyncFilter::parse("").unwrap();
    f.init_map(MAP5).unwrap();
    let frames = frames_from_raw(fmt("yuv420p"), 32, 24, &in_yuv420p_32());
    let mut err = None;
    for fr in frames {
        match f.push(fr) {
            Ok(_) => {}
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    assert_eq!(err, Some(-1));
}

#[test]
fn fsync_no_trailing_newline() {
    // The last map line is terminated by EOF instead of '\n'.
    let mut f = FsyncFilter::parse("").unwrap();
    let (bytes, pts) = run_fsync(&mut f, "0 0 1/5\n0 10 1/5", &in_yuv420p_32());
    let want = &fs1()[..2 * frame_bytes(fmt("yuv420p"), 32, 24)];
    assert_bytes_eq("fsync no newline", &bytes, want);
    assert_eq!(pts, vec![0, 10]);
}

#[test]
fn fsync_options() {
    let f = FsyncFilter::parse("").unwrap();
    assert_eq!(f.filename, "");
    let f = FsyncFilter::parse("file=x.map").unwrap();
    assert_eq!(f.filename, "x.map");
}

#[test]
fn fsync_option_errors() {
    assert!(FsyncFilter::parse("nope=1").is_err());
}
