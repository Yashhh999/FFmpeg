//! Oracle differential for the filters35 filters (owdenoise, showpalette,
//! tmidequalizer, colordetect, addroi).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w91_filters35` from pinned
//! rawvideo inputs at 32x24 (rate 5), every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and an explicit `-vf` chain.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-only cases (colordetect log lines, addroi side data printed by
//! showinfo) are compared value by value against the oracle log lines.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v N -pix_fmt F -f rawvideo`.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::format_push_string
)]

use rustmpeg_filter::filters35::{
    AddRoiFilter, ColorDetectFilter, OwDenoiseFilter, ShowPaletteFilter, TMidEqualizerFilter,
};
use rustmpeg_filter::filters15::StreamFilter;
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

// inputs (testsrc2, 32x24, rate 5)
fixture!(in_yuv420p_6f, "f35_in_yuv420p_6f.hex");
fixture!(in_yuv444p_6f, "f35_in_yuv444p_6f.hex");
fixture!(in_yuva420p_6f, "f35_in_yuva420p_6f.hex");
fixture!(in_yuv411p_6f, "f35_in_yuv411p_6f.hex");
fixture!(in_yuv420p_14f, "f35_in_yuv420p_14f.hex");
fixture!(in_gray_6f, "f35_in_gray_6f.hex");
fixture!(in_gbrp_6f, "f35_in_gbrp_6f.hex");
fixture!(in_yuva_y240_a250, "f35_in_yuva_y240_a250.hex");
fixture!(in_yuva_y100_a250, "f35_in_yuva_y100_a250.hex");
fixture!(in_yuva_y100_a64, "f35_in_yuva_y100_a64.hex");

// owdenoise
fixture!(owd_default_yuv420p, "f35_owd_default_yuv420p.hex");
fixture!(owd_strength_yuv420p, "f35_owd_strength_yuv420p.hex");
fixture!(owd_depth9_yuv444p, "f35_owd_depth9_yuv444p.hex");
fixture!(owd_yuva420p, "f35_owd_yuva420p.hex");
fixture!(owd_yuv411p, "f35_owd_yuv411p.hex");
fixture!(owd_luma0_yuv420p, "f35_owd_luma0_yuv420p.hex");
fixture!(owd_chroma0_yuv420p, "f35_owd_chroma0_yuv420p.hex");

// showpalette (pal8 input, rgb32/bgra output)
fixture!(in_pal8_6f, "f35_in_pal8_6f.hex");
fixture!(sp_s1, "f35_sp_s1.hex");
fixture!(sp_s2, "f35_sp_s2.hex");
fixture!(sp_s3, "f35_sp_s3.hex");

// tmidequalizer
fixture!(tme_default14_yuv420p, "f35_tme_default14_yuv420p.hex");
fixture!(tme_r1_yuv420p, "f35_tme_r1_yuv420p.hex");
fixture!(tme_r2_p1_yuv444p, "f35_tme_r2_p1_yuv444p.hex");
fixture!(tme_r1_gray, "f35_tme_r1_gray.hex");
fixture!(tme_r1_yuva420p, "f35_tme_r1_yuva420p.hex");
fixture!(tme_r1_gbrp, "f35_tme_r1_gbrp.hex");

// colordetect (text: the lines the C logs at EOF)
text_fixture!(cd_default_yuv420p, "f35_cd_default_yuv420p.txt.hex");
text_fixture!(cd_default_gbrp, "f35_cd_default_gbrp.txt.hex");
text_fixture!(cd_default_yuva420p, "f35_cd_default_yuva420p.txt.hex");
text_fixture!(cd_range_yuv420p, "f35_cd_range_yuv420p.txt.hex");
text_fixture!(cd_alpha_yuva420p, "f35_cd_alpha_yuva420p.txt.hex");
text_fixture!(cd_threshold_yuv420p, "f35_cd_threshold_yuv420p.txt.hex");
text_fixture!(cd_yuva_y240_a250, "f35_cd_yuva_y240_a250.txt.hex");
text_fixture!(cd_yuva_y240_a250_full, "f35_cd_yuva_y240_a250_full.txt.hex");
text_fixture!(cd_yuva_y100_a250, "f35_cd_yuva_y100_a250.txt.hex");
text_fixture!(cd_yuva_y100_a64, "f35_cd_yuva_y100_a64.txt.hex");

// addroi (text: ROI entries as showinfo prints them)
text_fixture!(roi_basic_yuv420p, "f35_roi_basic_yuv420p.txt.hex");
text_fixture!(roi_expr_yuv420p, "f35_roi_expr_yuv420p.txt.hex");
text_fixture!(roi_two_yuv420p, "f35_roi_two_yuv420p.txt.hex");
text_fixture!(roi_clear_yuv420p, "f35_roi_clear_yuv420p.txt.hex");
text_fixture!(roi_clamp_yuv420p, "f35_roi_clamp_yuv420p.txt.hex");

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
    if fmt == AV_PIX_FMT_PAL8 {
        return (w.max(0) * h.max(0)) as usize + 1024;
    }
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
    if fmt == AV_PIX_FMT_PAL8 {
        // pal8 rawvideo: index plane followed by the 256-entry palette.
        let n = (w * h) as usize;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..n]));
        f.linesize[0] = w;
        f.buf[1] = Some(AVBuffer::from_bytes(&raw[n..n + 1024]));
        return f;
    }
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

/// Run a stream filter over a rawvideo stream (push + flush), returning the
/// concatenated output stream.
fn run_stream_filter<F: StreamFilter + ?Sized>(
    f: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        for of in f.push_frame(&link, fr).expect("push_frame") {
            out.extend(frame_to_raw(&of));
        }
    }
    for of in f.flush(&link).expect("flush") {
        out.extend(frame_to_raw(&of));
    }
    out
}

// ================================================================ owdenoise

#[test]
fn owdenoise_default_yuv420p() {
    let mut f = OwDenoiseFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("owdenoise default", &got, &owd_default_yuv420p());
}

#[test]
fn owdenoise_strength_yuv420p() {
    let mut f = OwDenoiseFilter::parse("luma_strength=3:chroma_strength=0.5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("owdenoise strength", &got, &owd_strength_yuv420p());
}

#[test]
fn owdenoise_depth9_yuv444p() {
    let mut f = OwDenoiseFilter::parse("depth=9").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_6f());
    assert_bytes_eq("owdenoise depth9", &got, &owd_depth9_yuv444p());
}

#[test]
fn owdenoise_yuva420p() {
    let mut f = OwDenoiseFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_6f());
    assert_bytes_eq("owdenoise yuva420p", &got, &owd_yuva420p());
}

#[test]
fn owdenoise_yuv411p() {
    let mut f = OwDenoiseFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV411P, 32, 24, &in_yuv411p_6f());
    assert_bytes_eq("owdenoise yuv411p", &got, &owd_yuv411p());
}

#[test]
fn owdenoise_luma0_yuv420p() {
    let mut f = OwDenoiseFilter::parse("ls=0").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("owdenoise ls=0", &got, &owd_luma0_yuv420p());
}

#[test]
fn owdenoise_chroma0_yuv420p() {
    let mut f = OwDenoiseFilter::parse("cs=0").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("owdenoise cs=0", &got, &owd_chroma0_yuv420p());
}

// ============================================================== showpalette

#[test]
fn showpalette_s1() {
    let mut f = ShowPaletteFilter::parse("s=1").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_PAL8, 32, 24, &in_pal8_6f());
    assert_bytes_eq("showpalette s=1", &got, &sp_s1());
}

#[test]
fn showpalette_s2() {
    let mut f = ShowPaletteFilter::parse("s=2").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_PAL8, 32, 24, &in_pal8_6f());
    assert_bytes_eq("showpalette s=2", &got, &sp_s2());
}

#[test]
fn showpalette_s3() {
    let mut f = ShowPaletteFilter::parse("s=3").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_PAL8, 32, 24, &in_pal8_6f());
    assert_bytes_eq("showpalette s=3", &got, &sp_s3());
}

// ============================================================ tmidequalizer

#[test]
fn tmidequalizer_default14_yuv420p() {
    let mut f = TMidEqualizerFilter::parse("").unwrap();
    let got = run_stream_filter(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_14f());
    assert_bytes_eq("tmidequalizer default", &got, &tme_default14_yuv420p());
}

#[test]
fn tmidequalizer_r1_yuv420p() {
    let mut f = TMidEqualizerFilter::parse("radius=1").unwrap();
    let got = run_stream_filter(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("tmidequalizer r1", &got, &tme_r1_yuv420p());
}

#[test]
fn tmidequalizer_r2_planes1_yuv444p() {
    let mut f = TMidEqualizerFilter::parse("radius=2:planes=1").unwrap();
    let got = run_stream_filter(&mut *f, AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_6f());
    assert_bytes_eq("tmidequalizer r2 p1", &got, &tme_r2_p1_yuv444p());
}

#[test]
fn tmidequalizer_r1_gray() {
    let mut f = TMidEqualizerFilter::parse("radius=1").unwrap();
    let got = run_stream_filter(&mut *f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_6f());
    assert_bytes_eq("tmidequalizer gray", &got, &tme_r1_gray());
}

#[test]
fn tmidequalizer_r1_yuva420p() {
    let mut f = TMidEqualizerFilter::parse("radius=1:planes=7").unwrap();
    let got = run_stream_filter(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_6f());
    assert_bytes_eq("tmidequalizer yuva420p", &got, &tme_r1_yuva420p());
}

#[test]
fn tmidequalizer_r1_gbrp() {
    let mut f = TMidEqualizerFilter::parse("radius=1:sigma=0.3").unwrap();
    let got = run_stream_filter(&mut *f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_6f());
    assert_bytes_eq("tmidequalizer gbrp", &got, &tme_r1_gbrp());
}

// =============================================================== colordetect

/// Feed a stream through colordetect and return the normalized report text
/// (the exact lines the C logs at EOF, without the ffmpeg log prefix).
fn run_colordetect(
    f: &mut ColorDetectFilter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> String {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    for fr in frames_from_raw(fmt, w, h, raw) {
        f.filter_frame(&link, fr).expect("filter_frame");
    }
    let mut s = f.report().join("\n");
    if !s.is_empty() {
        s.push('\n');
    }
    s
}

#[test]
fn colordetect_default_yuv420p() {
    let mut f = ColorDetectFilter::parse("").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, cd_default_yuv420p());
}

#[test]
fn colordetect_default_gbrp() {
    let mut f = ColorDetectFilter::parse("").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_6f());
    assert_eq!(got, cd_default_gbrp());
}

#[test]
fn colordetect_default_yuva420p() {
    let mut f = ColorDetectFilter::parse("").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_6f());
    assert_eq!(got, cd_default_yuva420p());
}

#[test]
fn colordetect_mode_color_range() {
    let mut f = ColorDetectFilter::parse("mode=color_range").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, cd_range_yuv420p());
}

#[test]
fn colordetect_mode_alpha_mode() {
    let mut f = ColorDetectFilter::parse("mode=alpha_mode").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_6f());
    assert_eq!(got, cd_alpha_yuva420p());
}

#[test]
fn colordetect_threshold() {
    let mut f = ColorDetectFilter::parse("threshold=0.05").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, cd_threshold_yuv420p());
}

#[test]
fn colordetect_alpha_limited() {
    let mut f = ColorDetectFilter::parse("mode=alpha_mode").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva_y240_a250());
    assert_eq!(got, cd_yuva_y240_a250());
}

#[test]
fn colordetect_alpha_full_range() {
    let mut f = ColorDetectFilter::parse("mode=alpha_mode").unwrap();
    f.color_range = 2; // AVCOL_RANGE_JPEG
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva_y240_a250());
    assert_eq!(got, cd_yuva_y240_a250_full());
}

#[test]
fn colordetect_alpha_transparent() {
    let mut f = ColorDetectFilter::parse("mode=alpha_mode").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva_y100_a250());
    assert_eq!(got, cd_yuva_y100_a250());
}

#[test]
fn colordetect_alpha_straight() {
    let mut f = ColorDetectFilter::parse("mode=alpha_mode").unwrap();
    let got = run_colordetect(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva_y100_a64());
    assert_eq!(got, cd_yuva_y100_a64());
}

// ===================================================================== addroi

fn roi_read_i32(d: &[u8], off: usize) -> i32 {
    i32::from_ne_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

/// Format the frame's ROI side data exactly like showinfo does.
fn roi_lines(frame: &AVFrame) -> String {
    let sd = rustmpeg_util::av_frame_get_side_data(
        frame,
        rustmpeg_util::frame_side_data::REGIONS_OF_INTEREST,
    )
    .expect("ROI side data");
    let data = sd.data();
    assert!(data.len() >= 4);
    let size = u32::from_ne_bytes([data[0], data[1], data[2], data[3]]) as usize;
    assert!(size >= 28 && data.len() % size == 0);
    let mut s = String::new();
    for i in 0..data.len() / size {
        let o = &data[i * size..];
        s.push_str(&format!(
            "index: {}, region: ({}, {}) -> ({}, {}), qp offset: {}/{}.\n",
            i,
            roi_read_i32(o, 12),
            roi_read_i32(o, 4),
            roi_read_i32(o, 16),
            roi_read_i32(o, 8),
            roi_read_i32(o, 20),
            roi_read_i32(o, 24)
        ));
    }
    s
}

/// Run an addroi chain over the first frame of a stream.
fn run_addroi_chain(fs: &mut [AddRoiFilter], fmt: i32, w: i32, h: i32, raw: &[u8]) -> String {
    let link = link_for(fmt, w, h);
    for f in fs.iter_mut() {
        f.configure(&link).expect("configure");
    }
    let mut cur = frames_from_raw(fmt, w, h, raw).remove(0);
    for f in fs.iter_mut() {
        cur = f.filter_frame(&link, cur).expect("filter_frame");
    }
    roi_lines(&cur)
}

#[test]
fn addroi_basic() {
    let f = AddRoiFilter::parse("x=1:y=2:w=3:h=4").unwrap();
    let got = run_addroi_chain(&mut [*f], AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, roi_basic_yuv420p());
}

#[test]
fn addroi_expr() {
    let f = AddRoiFilter::parse("x=iw-8:y=ih/2:w=4:h=ih-2:qoffset=0.5").unwrap();
    let got = run_addroi_chain(&mut [*f], AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, roi_expr_yuv420p());
}

#[test]
fn addroi_two_filters() {
    let a = AddRoiFilter::parse("x=1:y=2:w=3:h=4").unwrap();
    let b = AddRoiFilter::parse("x=5:y=1:w=2:h=2:qoffset=0.25").unwrap();
    let got = run_addroi_chain(&mut [*a, *b], AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, roi_two_yuv420p());
}

#[test]
fn addroi_clear() {
    let a = AddRoiFilter::parse("x=1:y=2:w=3:h=4").unwrap();
    let b = AddRoiFilter::parse("clear=1:x=2:y=2:w=2:h=2").unwrap();
    let got = run_addroi_chain(&mut [*a, *b], AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, roi_clear_yuv420p());
}

#[test]
fn addroi_clamp() {
    let mut f = AddRoiFilter::parse("x=-5:y=100:w=1000:h=7").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).expect("configure");
    assert_eq!(
        f.warnings,
        vec![
            "Calculated value -5 for x is less than zero - using zero instead.".to_string(),
            "Calculated value 100 for y is greater than maximum allowed value 24 - using 24 instead.".to_string(),
            "Calculated value 1000 for w is greater than maximum allowed value 32 - using 32 instead.".to_string(),
            "Calculated value 7 for h is greater than maximum allowed value 0 - using 0 instead.".to_string(),
        ]
    );
    let got = run_addroi_chain(&mut [*f], AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(got, roi_clamp_yuv420p());
}
