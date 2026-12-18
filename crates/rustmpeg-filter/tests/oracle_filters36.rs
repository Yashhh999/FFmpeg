//! Oracle differential for the filters36 filters (pixdesctest, showinfo,
//! signalstats, readeia608, dctdnoiz).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w92_filters36` from pinned
//! rawvideo inputs at 32x24 (rate 5, 6 frames; the dctdnoiz `n=4` case uses
//! 64x48, 4 frames), every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and an explicit `-vf` chain. `-cpuflags 0`
//! disables the x86 SIMD paths so the scalar C reference is what the port is
//! compared against; `-filter_threads 1` forces a single slice job;
//! `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-only cases (showinfo log lines, signalstats metadata keys,
//! readeia608 metadata keys) are compared value by value against the oracle
//! log lines.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v 6 -pix_fmt F -f rawvideo`.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::format_push_string
)]

use rustmpeg_filter::filters36::{
    DctDnoizFilter, PixdescTestFilter, ReadEia608Filter, ShowInfoFilter, SignalStatsFilter,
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

// inputs (testsrc2)
fixture!(in_yuv420p_6f, "f36_in_yuv420p_6f.hex");
fixture!(in_rgb24_6f, "f36_in_rgb24_6f.hex");
fixture!(in_gbrp_6f, "f36_in_gbrp_6f.hex");
fixture!(in_yuva420p_6f, "f36_in_yuva420p_6f.hex");
fixture!(in_gray_6f, "f36_in_gray_6f.hex");
fixture!(in_yuv444p_6f, "f36_in_yuv444p_6f.hex");
fixture!(in_rgb24_64x48_4f, "f36_in_rgb24_64x48_4f.hex");
fixture!(in_yuv420p_shift_6f, "f36_in_yuv420p_shift_6f.hex");
fixture!(in_rgb24_30x20_5f, "f36_in_rgb24_30x20_5f.hex");
fixture!(in_yuv420p_30x18_5f, "f36_in_yuv420p_30x18_5f.hex");

// pixdesctest
fixture!(pix_yuv420p, "f36_pix_yuv420p.hex");
fixture!(pix_rgb24, "f36_pix_rgb24.hex");
fixture!(pix_gbrp, "f36_pix_gbrp.hex");
fixture!(pix_yuva420p, "f36_pix_yuva420p.hex");

// showinfo (log lines)
text_fixture!(show_yuv420p, "f36_show_yuv420p.txt.hex");
text_fixture!(show_rgb24, "f36_show_rgb24.txt.hex");
text_fixture!(show_nocrc, "f36_show_nocrc.txt.hex");
text_fixture!(show_config, "f36_show_config.txt.hex");
text_fixture!(show_yuva420p, "f36_show_yuva420p.txt.hex");

// signalstats metadata
text_fixture!(sig_default_yuv420p, "f36_sig_default_yuv420p.txt.hex");
text_fixture!(sig_default_yuv444p, "f36_sig_default_yuv444p.txt.hex");
text_fixture!(sig_stat_yuv420p, "f36_sig_stat_yuv420p.txt.hex");
text_fixture!(sig_stat_shift, "f36_sig_stat_shift.txt.hex");
text_fixture!(sig_default_30x18, "f36_sig_default_30x18.txt.hex");

// signalstats burned output
fixture!(sig_out_tout, "f36_sig_out_tout.hex");
fixture!(sig_out_vrep, "f36_sig_out_vrep.hex");
fixture!(sig_out_brng_shift, "f36_sig_out_brng_shift.hex");
fixture!(sig_out_brng_shift_red, "f36_sig_out_brng_shift_red.hex");
fixture!(sig_out_vrep_30x18, "f36_sig_out_vrep_30x18.hex");

// readeia608 metadata (empty on testsrc2)
text_fixture!(re608_yuv420p, "f36_re608_yuv420p.txt.hex");
text_fixture!(re608_gray_opts, "f36_re608_gray_opts.txt.hex");

// dctdnoiz
fixture!(dct_default_rgb24, "f36_dct_default_rgb24.hex");
fixture!(dct_sigma_rgb24, "f36_dct_sigma_rgb24.hex");
fixture!(dct_sigma_gbrp, "f36_dct_sigma_gbrp.hex");
fixture!(dct_expr_rgb24, "f36_dct_expr_rgb24.hex");
fixture!(dct_n4_rgb24, "f36_dct_n4_rgb24.hex");
fixture!(dct_ov0_rgb24, "f36_dct_ov0_rgb24.hex");
fixture!(dct_expr_c_rgb24, "f36_dct_expr_c_rgb24.hex");
fixture!(dct_sigma_30x20_rgb24, "f36_dct_sigma_30x20_rgb24.hex");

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
    if fmt == AV_PIX_FMT_PAL8 {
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

fn signalstats_meta(f: &SignalStatsFilter) -> Vec<String> {
    f.metadata()
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect()
}

fn readeia608_meta(f: &ReadEia608Filter) -> Vec<String> {
    f.metadata()
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect()
}

fn run_signalstats(
    f: &mut SignalStatsFilter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> (Vec<u8>, Vec<String>) {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    let mut lines = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let of = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend(frame_to_raw(&of));
        lines.extend(signalstats_meta(f));
    }
    (out, lines)
}

fn run_readeia608(
    f: &mut ReadEia608Filter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> (Vec<u8>, Vec<String>) {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    let mut lines = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let of = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend(frame_to_raw(&of));
        lines.extend(readeia608_meta(f));
    }
    (out, lines)
}

// =============================================================== pixdesctest

#[test]
fn pixdesctest_yuv420p() {
    let mut f = PixdescTestFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("pixdesctest yuv420p", &got, &pix_yuv420p());
}

#[test]
fn pixdesctest_rgb24() {
    let mut f = PixdescTestFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("pixdesctest rgb24", &got, &pix_rgb24());
}

#[test]
fn pixdesctest_gbrp() {
    let mut f = PixdescTestFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_6f());
    assert_bytes_eq("pixdesctest gbrp", &got, &pix_gbrp());
}

#[test]
fn pixdesctest_yuva420p() {
    let mut f = PixdescTestFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_6f());
    assert_bytes_eq("pixdesctest yuva420p", &got, &pix_yuva420p());
}

// =================================================================== showinfo

fn showinfo_input(fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let mut frames = frames_from_raw(fmt, w, h, raw);
    for (i, fr) in frames.iter_mut().enumerate() {
        fr.pts = i as i64;
        fr.duration = 1;
        fr.flags = 1; // AV_FRAME_FLAG_KEY
        fr.pict_type = 1; // AV_PICTURE_TYPE_I
        fr.sample_aspect_ratio = AVRational::new(0, 1);
        if fmt == AV_PIX_FMT_RGB24 {
            fr.color_range = 2; // AVCOL_RANGE_JPEG
            fr.colorspace = 0; // AVCOL_SPC_RGB
        }
    }
    frames
}

fn run_showinfo(
    f: &mut ShowInfoFilter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> (Vec<u8>, Vec<String>) {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in showinfo_input(fmt, w, h, raw) {
        let of = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend(frame_to_raw(&of));
    }
    (out, f.report().to_vec())
}

#[test]
fn showinfo_config_lines() {
    let got = ShowInfoFilter::config_lines(
        AVRational::new(1, 5),
        AVRational::new(5, 1),
        AVRational::new(0, 0),
        AVRational::new(0, 0),
    );
    assert_eq!(got.join("\n"), show_config());
}

#[test]
fn showinfo_yuv420p() {
    let mut f = ShowInfoFilter::parse("").unwrap();
    let (out, lines) = run_showinfo(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("showinfo yuv420p passthrough", &out, &in_yuv420p_6f());
    assert_eq!(lines.join("\n"), show_yuv420p());
}

#[test]
fn showinfo_rgb24() {
    let mut f = ShowInfoFilter::parse("").unwrap();
    let (out, lines) = run_showinfo(&mut f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("showinfo rgb24 passthrough", &out, &in_rgb24_6f());
    assert_eq!(lines.join("\n"), show_rgb24());
}

#[test]
fn showinfo_nocrc() {
    let mut f = ShowInfoFilter::parse("checksum=0").unwrap();
    let (_out, lines) = run_showinfo(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_eq!(lines.join("\n"), show_nocrc());
}

// =============================================================== signalstats

#[test]
fn signalstats_default_yuv420p() {
    let mut f = SignalStatsFilter::parse("").unwrap();
    let (out, lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("signalstats default passthrough", &out, &in_yuv420p_6f());
    assert_eq!(lines.join("\n"), sig_default_yuv420p());
}

#[test]
fn signalstats_default_yuv444p() {
    let mut f = SignalStatsFilter::parse("").unwrap();
    let (out, lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_6f());
    assert_bytes_eq("signalstats yuv444p passthrough", &out, &in_yuv444p_6f());
    assert_eq!(lines.join("\n"), sig_default_yuv444p());
}

#[test]
fn signalstats_stat_yuv420p() {
    let mut f = SignalStatsFilter::parse("stat=tout+vrep+brng").unwrap();
    let (out, lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("signalstats stat passthrough", &out, &in_yuv420p_6f());
    assert_eq!(lines.join("\n"), sig_stat_yuv420p());
}

#[test]
fn signalstats_stat_shift() {
    let mut f = SignalStatsFilter::parse("stat=brng").unwrap();
    let (_out, lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_shift_6f());
    assert_eq!(lines.join("\n"), sig_stat_shift());
}

#[test]
fn signalstats_out_tout() {
    let mut f = SignalStatsFilter::parse("out=tout").unwrap();
    let (out, _lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("signalstats out=tout", &out, &sig_out_tout());
}

#[test]
fn signalstats_out_vrep() {
    let mut f = SignalStatsFilter::parse("out=vrep").unwrap();
    let (out, _lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("signalstats out=vrep", &out, &sig_out_vrep());
}

#[test]
fn signalstats_out_brng_shift() {
    let mut f = SignalStatsFilter::parse("out=brng").unwrap();
    let (out, _lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_shift_6f());
    assert_bytes_eq("signalstats out=brng", &out, &sig_out_brng_shift());
}

#[test]
fn signalstats_out_brng_shift_red() {
    let mut f = SignalStatsFilter::parse("out=brng:c=red").unwrap();
    let (out, _lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_shift_6f());
    assert_bytes_eq(
        "signalstats out=brng c=red",
        &out,
        &sig_out_brng_shift_red(),
    );
}

// ================================================================ readeia608

#[test]
fn readeia608_yuv420p() {
    let mut f = ReadEia608Filter::parse("").unwrap();
    let (out, lines) = run_readeia608(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    assert_bytes_eq("readeia608 passthrough", &out, &in_yuv420p_6f());
    assert_eq!(lines.join("\n"), re608_yuv420p());
}

#[test]
fn readeia608_gray_opts() {
    let mut f = ReadEia608Filter::parse("scan_min=2:scan_max=20:spw=0.3:chp=1:lp=0").unwrap();
    let (out, lines) = run_readeia608(&mut f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_6f());
    assert_bytes_eq("readeia608 gray passthrough", &out, &in_gray_6f());
    assert_eq!(lines.join("\n"), re608_gray_opts());
}

// ================================================================= dctdnoiz

#[test]
fn dctdnoiz_default_rgb24() {
    let mut f = DctDnoizFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("dctdnoiz default", &got, &dct_default_rgb24());
}

#[test]
fn dctdnoiz_sigma_rgb24() {
    let mut f = DctDnoizFilter::parse("sigma=1.5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("dctdnoiz sigma", &got, &dct_sigma_rgb24());
}

#[test]
fn dctdnoiz_sigma_gbrp() {
    let mut f = DctDnoizFilter::parse("sigma=1.0:overlap=3").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_6f());
    assert_bytes_eq("dctdnoiz gbrp", &got, &dct_sigma_gbrp());
}

#[test]
fn dctdnoiz_expr_rgb24() {
    let mut f = DctDnoizFilter::parse("expr=c*0.5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("dctdnoiz expr", &got, &dct_expr_rgb24());
}

#[test]
fn dctdnoiz_n4_rgb24() {
    let mut f = DctDnoizFilter::parse("n=4:sigma=1.0").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 64, 48, &in_rgb24_64x48_4f());
    assert_bytes_eq("dctdnoiz n=4", &got, &dct_n4_rgb24());
}

#[test]
fn dctdnoiz_overlap0_rgb24() {
    let mut f = DctDnoizFilter::parse("overlap=0").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("dctdnoiz overlap=0", &got, &dct_ov0_rgb24());
}

#[test]
fn dctdnoiz_expr_c_rgb24() {
    let mut f = DctDnoizFilter::parse("expr=c").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24_6f());
    assert_bytes_eq("dctdnoiz expr=c", &got, &dct_expr_c_rgb24());
}

#[test]
fn showinfo_yuva420p() {
    let mut f = ShowInfoFilter::parse("").unwrap();
    let (out, lines) = run_showinfo(&mut f, AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_6f());
    assert_bytes_eq("showinfo yuva420p passthrough", &out, &in_yuva420p_6f());
    assert_eq!(lines.join("\n"), show_yuva420p());
}

#[test]
fn signalstats_default_30x18() {
    let mut f = SignalStatsFilter::parse("").unwrap();
    let (out, lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 30, 18, &in_yuv420p_30x18_5f());
    assert_bytes_eq(
        "signalstats 30x18 passthrough",
        &out,
        &in_yuv420p_30x18_5f(),
    );
    assert_eq!(lines.join("\n"), sig_default_30x18());
}

#[test]
fn signalstats_out_vrep_30x18() {
    let mut f = SignalStatsFilter::parse("out=vrep").unwrap();
    let (out, _lines) = run_signalstats(&mut f, AV_PIX_FMT_YUV420P, 30, 18, &in_yuv420p_30x18_5f());
    assert_bytes_eq("signalstats out=vrep 30x18", &out, &sig_out_vrep_30x18());
}

#[test]
fn dctdnoiz_sigma_30x20() {
    let mut f = DctDnoizFilter::parse("sigma=1.5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_RGB24, 30, 20, &in_rgb24_30x20_5f());
    assert_bytes_eq("dctdnoiz sigma 30x20", &got, &dct_sigma_30x20_rgb24());
}
