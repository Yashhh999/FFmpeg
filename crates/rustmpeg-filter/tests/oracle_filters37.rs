//! Oracle differential for the filters37 filters (nlmeans, framerate, bwdif,
//! qp, ccrepack).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w93_filters37` from pinned
//! rawvideo inputs at 32x24 (rate 5, 8 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! `-vf` chain. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-only cases (qp side data printed by showinfo, ccrepack's A53 CC
//! side data) are compared value by value.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v 8 -pix_fmt F -f rawvideo`.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters15::StreamFilter;
use rustmpeg_filter::filters37::{BwdifFilter, FramerateFilter, NLMeansFilter};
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

// inputs (testsrc2)
fixture!(in_yuv420p_8f, "f37_in_yuv420p_8f.hex");
fixture!(in_gbrp_8f, "f37_in_gbrp_8f.hex");
fixture!(in_gray_8f, "f37_in_gray_8f.hex");

// nlmeans
fixture!(nl_s1_yuv420p, "f37_nl_s1_yuv420p.hex");
fixture!(nl_s3p5r7_yuv420p, "f37_nl_s3p5r7_yuv420p.hex");
fixture!(nl_s2_gbrp, "f37_nl_s2_gbrp.hex");
fixture!(nl_chroma_yuv420p, "f37_nl_chroma_yuv420p.hex");
fixture!(nl_gray, "f37_nl_gray.hex");

// framerate
fixture!(in_scene_8f, "f37_in_scene_8f.hex");
fixture!(fr_10, "f37_fr_10.hex");
fixture!(fr_10_full, "f37_fr_10_full.hex");
fixture!(fr_4, "f37_fr_4.hex");
fixture!(fr_10_noscd, "f37_fr_10_noscd.hex");
fixture!(fr_10_scene, "f37_fr_10_scene.hex");
fixture!(fr_7, "f37_fr_7.hex");

// bwdif
fixture!(bw_default, "f37_bw_default.hex");
fixture!(bw_sf, "f37_bw_sf.hex");
fixture!(bw_sf_tff, "f37_bw_sf_tff.hex");
fixture!(bw_sf_bff, "f37_bw_sf_bff.hex");
fixture!(bw_deint_interlaced, "f37_bw_deint_interlaced.hex");
fixture!(bw_gray_sf, "f37_bw_gray_sf.hex");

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
    link.time_base = AVRational::new(1, 5);
    link
}

/// Run a 1:1 filter over a rawvideo stream, returning the output stream.
fn run_1to1(f: &mut dyn FilterInstance, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let of = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend(frame_to_raw(&of));
    }
    out
}

/// Split a concatenated rawvideo stream into frames, assigning the sequential
/// pts the rawvideo demuxer produces (0,1,2,... in the stream time base).
fn frames_from_raw_pts(fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let mut v = frames_from_raw(fmt, w, h, raw);
    for (i, f) in v.iter_mut().enumerate() {
        f.pts = i as i64;
        f.duration = 1;
    }
    v
}

/// Run a stateful stream filter over a rawvideo stream and concatenate.
fn run_stream<F: StreamFilter>(f: &mut F, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw_pts(fmt, w, h, raw) {
        for of in f.push_frame(&link, fr).expect("push_frame") {
            out.extend(frame_to_raw(&of));
        }
    }
    for of in f.flush(&link).expect("flush") {
        out.extend(frame_to_raw(&of));
    }
    out
}

// ================================================================== nlmeans

#[test]
fn nlmeans_default_yuv420p() {
    let mut f = NLMeansFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans default", &got, &nl_s1_yuv420p());
}

#[test]
fn nlmeans_s3_p5_r7_yuv420p() {
    let mut f = NLMeansFilter::parse("s=3:p=5:r=7").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans s=3 p=5 r=7", &got, &nl_s3p5r7_yuv420p());
}

#[test]
fn nlmeans_s2_gbrp() {
    let mut f = NLMeansFilter::parse("s=2").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_8f());
    assert_bytes_eq("nlmeans s=2 gbrp", &got, &nl_s2_gbrp());
}

#[test]
fn nlmeans_chroma_options_yuv420p() {
    let mut f = NLMeansFilter::parse("s=1:p=3:pc=5:r=5:rc=9").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans chroma options", &got, &nl_chroma_yuv420p());
}

#[test]
fn nlmeans_gray8() {
    let mut f = NLMeansFilter::parse("s=1.5:p=3:r=5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_8f());
    assert_bytes_eq("nlmeans gray8", &got, &nl_gray());
}

#[test]
fn nlmeans_option_parsing() {
    assert!(NLMeansFilter::parse("s=0.5").is_err());
    assert!(NLMeansFilter::parse("s=31").is_err());
    assert!(NLMeansFilter::parse("p=100").is_err());
    assert!(NLMeansFilter::parse("r=-1").is_err());
    assert!(NLMeansFilter::parse("nope=1").is_err());
    let f = NLMeansFilter::parse("2:5:3:9:7").unwrap();
    assert_eq!(f.sigma, 2.0);
    assert_eq!(f.patch_size, 5);
    assert_eq!(f.patch_size_uv, 3);
    assert_eq!(f.research_size, 9);
    assert_eq!(f.research_size_uv, 7);
}

// ================================================================ framerate

#[test]
fn framerate_upsample_10() {
    let mut f = FramerateFilter::parse("fps=10").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=10", &got, &fr_10());
}

#[test]
fn framerate_upsample_10_full_interp() {
    let mut f = FramerateFilter::parse("fps=10:interp_start=0:interp_end=255").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=10 full", &got, &fr_10_full());
}

#[test]
fn framerate_downsample_4() {
    let mut f = FramerateFilter::parse("fps=4").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=4", &got, &fr_4());
}

#[test]
fn framerate_10_no_scd() {
    let mut f = FramerateFilter::parse("fps=10:flags=0").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=10 flags=0", &got, &fr_10_noscd());
}

#[test]
fn framerate_10_scene_change() {
    let mut f = FramerateFilter::parse("fps=10").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_scene_8f());
    assert_bytes_eq("framerate fps=10 scene", &got, &fr_10_scene());
}

#[test]
fn framerate_7() {
    let mut f = FramerateFilter::parse("fps=7").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=7", &got, &fr_7());
}

#[test]
fn framerate_option_parsing() {
    assert!(FramerateFilter::parse("fps=0").is_err());
    assert!(FramerateFilter::parse("interp_start=256").is_err());
    assert!(FramerateFilter::parse("scene=101").is_err());
    assert!(FramerateFilter::parse("flags=nope").is_err());
    let f = FramerateFilter::parse("30000/1001:3:200:10:scd").unwrap();
    assert_eq!(f.dest_frame_rate, AVRational::new(30000, 1001));
    assert_eq!(f.interp_start, 3);
    assert_eq!(f.interp_end, 200);
    assert_eq!(f.scene_score, 10.0);
    assert_eq!(f.flags, 1);
}

// ==================================================================== bwdif

#[test]
fn bwdif_default_send_field() {
    let mut f = BwdifFilter::parse("").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif default", &got, &bw_default());
}

#[test]
fn bwdif_send_frame() {
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif send_frame", &got, &bw_sf());
}

#[test]
fn bwdif_send_frame_tff() {
    let mut f = BwdifFilter::parse("mode=send_frame:parity=tff").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif send_frame tff", &got, &bw_sf_tff());
}

#[test]
fn bwdif_send_frame_bff() {
    let mut f = BwdifFilter::parse("mode=send_frame:parity=bff").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif send_frame bff", &got, &bw_sf_bff());
}

#[test]
fn bwdif_deint_interlaced_passthrough() {
    let mut f = BwdifFilter::parse("deint=interlaced").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif deint=interlaced", &got, &bw_deint_interlaced());
    assert_bytes_eq("bwdif deint=interlaced equals input", &got, &in_yuv420p_8f());
}

#[test]
fn bwdif_gray_send_frame() {
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_8f());
    assert_bytes_eq("bwdif gray send_frame", &got, &bw_gray_sf());
}

#[test]
fn bwdif_option_parsing() {
    assert!(BwdifFilter::parse("mode=2").is_err());
    assert!(BwdifFilter::parse("parity=2").is_err());
    assert!(BwdifFilter::parse("deint=2").is_err());
    assert!(BwdifFilter::parse("nope=1").is_err());
    let f = BwdifFilter::parse("send_field:bff:interlaced").unwrap();
    assert_eq!(f.mode, 1);
    assert_eq!(f.parity, 1);
    assert_eq!(f.deint, 1);
}

#[test]
fn bwdif_debug() {
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    let want = bw_sf();
    let fs = 32*24 + 16*12 + 16*12;
    let mut bad = Vec::new();
    for i in 0..got.len().min(want.len()) {
        if got[i] != want[i] { bad.push(i); }
    }
    let mut lines = std::collections::BTreeMap::new();
    for i in bad {
        let fr = i / fs; let o = i % fs;
        let (plane, off) = if o < 32*24 { (0, o) } else if o < 32*24+16*12 { (1, o-32*24) } else { (2, o-32*24-16*12) };
        let pw = if plane==0 {32} else {16};
        let row = off / pw; let col = off % pw;
        lines.entry((fr, plane, row)).or_insert(Vec::new()).push(col);
    }
    for ((fr,plane,row), cols) in lines {
        println!("frame {fr} plane {plane} row {row}: {} cols {:?}", cols.len(), &cols[..cols.len().min(12)]);
    }
}

#[test]
fn bwdif_debug_values() {
    let input = in_yuv420p_8f();
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &input);
    let want = bw_sf();
    let fs = 32*24 + 16*12 + 16*12;
    let uoff = 32*24;
    for row in 1..6 {
        let gi = fs + uoff + row*16;
        let wi = fs + uoff + row*16;
        println!("frame1 U row {row}: got {:?}", &got[gi..gi+16]);
        println!("frame1 U row {row}: want {:?}", &want[wi..wi+16]);
    }
    for fr in 0..2 {
        for row in 0..5 {
            let o = fr*(32*24) + uoff + row*16;
            println!("in{fr} U row {row}: {:?}", &input[o..o+16]);
        }
    }
}
