//! Oracle differential for the filters32 filters (siti, mpdecimate,
//! shufflepixels, estdif, histogram/thistogram).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w88_filters32` from pinned
//! rawvideo inputs at 32x24 (18x10 for one siti case), rate 1 (rate 2 for the
//! small siti case), every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and `-f rawvideo` (metadata cases with a null
//! output). `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Every pixel case is a byte-exact comparison of the full rawvideo output
//! stream. Metadata-only cases (`siti`) compare the `%0.2f` metadata strings
//! and the summary values against the oracle log lines.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo` (the
//! duplicate-frame mpdecimate inputs repeat frames 0,1,1,2,2,3; the small
//! siti input is a 18x10 crop of a rate-2 source).
//!
//! `thistogram` keeps one persistent output frame and emits clones of it.
//! Upstream, those clones share the same buffer, so with the default
//! (frame-threaded) rawvideo encoder every emitted frame ends up containing
//! the final state - an aliasing artifact, not the filter's per-frame result
//! (verified: the bare filter emits four identical frames, while `-threads 1`
//! emits one true snapshot followed by the final state). The oracle chains
//! therefore append `,copy`, which snapshots each logical output frame before
//! the next input is filtered. This is the content the port produces (its
//! AVBuffer copy-on-write keeps emitted frames stable).

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::{StreamFilter, run_stream};
use rustmpeg_filter::filters32::{
    ESTDIF_FORMATS8, EstdifFilter, HISTOGRAM_FORMATS8, HistogramFilter, MPDECIMATE_FORMATS8,
    MpDecimateFilter, SHUFFLEPIXELS_FORMATS8, SITI_FORMATS8, ShufflePixelsFilter, SitiFilter,
    THISTOGRAM_FORMATS8,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational, av_image_fill_linesizes, av_pix_fmt_desc_get};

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

// inputs
fixture!(in_yuv420p_3f, "f32_in_yuv420p_3f.hex");
fixture!(in_yuv422p_3f, "f32_in_yuv422p_3f.hex");
fixture!(in_yuvj420p_3f, "f32_in_yuvj420p_3f.hex");
fixture!(in_yuv420p_small_3f, "f32_in_yuv420p_small_3f.hex");
fixture!(in_dup6_yuv420p, "f32_in_dup6_yuv420p.hex");
fixture!(in_dup6_yuva420p, "f32_in_dup6_yuva420p.hex");
fixture!(in_dup6_gbrp, "f32_in_dup6_gbrp.hex");
fixture!(in_yuv444p_3f, "f32_in_yuv444p_3f.hex");
fixture!(in_gray_3f, "f32_in_gray_3f.hex");
fixture!(in_gbrp_3f, "f32_in_gbrp_3f.hex");
fixture!(in_yuva444p_3f, "f32_in_yuva444p_3f.hex");
fixture!(in_yuva420p_3f, "f32_in_yuva420p_3f.hex");
fixture!(in_yuv410p_3f, "f32_in_yuv410p_3f.hex");
fixture!(in_yuv420p_6f, "f32_in_yuv420p_6f.hex");
fixture!(in_yuv420p_1f, "f32_in_yuv420p_1f.hex");
fixture!(in_yuv420p_2f, "f32_in_yuv420p_2f.hex");
fixture!(in_yuv420p_4f, "f32_in_yuv420p_4f.hex");
fixture!(in_gbrp_1f, "f32_in_gbrp_1f.hex");
fixture!(in_gbrap_1f, "f32_in_gbrap_1f.hex");
fixture!(in_yuva444p_1f, "f32_in_yuva444p_1f.hex");
fixture!(in_gray_1f, "f32_in_gray_1f.hex");
fixture!(in_yuv422p_1f, "f32_in_yuv422p_1f.hex");
fixture!(in_yuv410p_1f, "f32_in_yuv410p_1f.hex");
fixture!(in_yuvj420p_1f, "f32_in_yuvj420p_1f.hex");
fixture!(in_gbrp_2f, "f32_in_gbrp_2f.hex");
fixture!(in_yuv420p_16x4_3f, "f32_in_yuv420p_16x4_3f.hex");

// siti (hex-encoded text: per-frame `si=`/`ti=` plus summary values)
text_fixture!(siti_default_yuv420p, "f32_siti_default_yuv420p.hex");
text_fixture!(siti_yuv422p, "f32_siti_yuv422p.hex");
text_fixture!(siti_yuvj420p, "f32_siti_yuvj420p.hex");
text_fixture!(siti_full_range, "f32_siti_full_range.hex");
text_fixture!(siti_small, "f32_siti_small.hex");
text_fixture!(siti_limited_on_yuvj, "f32_siti_limited_on_yuvj.hex");

// mpdecimate
fixture!(mpdec_default, "f32_mpdec_default.hex");
fixture!(mpdec_hi_lo, "f32_mpdec_hi_lo.hex");
fixture!(mpdec_max1, "f32_mpdec_max1.hex");
fixture!(mpdec_maxneg2, "f32_mpdec_maxneg2.hex");
fixture!(mpdec_keep2, "f32_mpdec_keep2.hex");
fixture!(mpdec_frac005, "f32_mpdec_frac005.hex");
fixture!(mpdec_mode1, "f32_mpdec_mode1.hex");
fixture!(mpdec_mode1_min2, "f32_mpdec_mode1_min2.hex");
fixture!(mpdec_mode1_min3, "f32_mpdec_mode1_min3.hex");
fixture!(mpdec_yuva420p, "f32_mpdec_yuva420p.hex");
fixture!(mpdec_gbrp, "f32_mpdec_gbrp.hex");

// shufflepixels
fixture!(shuf_default_seed42, "f32_shuf_default_seed42.hex");
fixture!(shuf_inverse_seed42, "f32_shuf_inverse_seed42.hex");
fixture!(shuf_vertical_seed7, "f32_shuf_vertical_seed7.hex");
fixture!(shuf_vert_inv_seed7, "f32_shuf_vert_inv_seed7.hex");
fixture!(shuf_block_seed9, "f32_shuf_block_seed9.hex");
fixture!(shuf_block_inv_seed3, "f32_shuf_block_inv_seed3.hex");
fixture!(shuf_block_odd_seed11, "f32_shuf_block_odd_seed11.hex");
fixture!(shuf_gray_seed5, "f32_shuf_gray_seed5.hex");
fixture!(shuf_gbrp_seed5, "f32_shuf_gbrp_seed5.hex");
fixture!(shuf_yuva444p_seed5, "f32_shuf_yuva444p_seed5.hex");
fixture!(shuf_seed0, "f32_shuf_seed0.hex");
fixture!(shuf_block_inv_odd, "f32_shuf_block_inv_odd.hex");
fixture!(shuf_h_inv_w7, "f32_shuf_h_inv_w7.hex");
fixture!(shuf_v_inv_h7, "f32_shuf_v_inv_h7.hex");

// estdif
fixture!(estdif_default, "f32_estdif_default.hex");
fixture!(estdif_frame, "f32_estdif_frame.hex");
fixture!(estdif_parity_tff, "f32_estdif_parity_tff.hex");
fixture!(estdif_parity_bff, "f32_estdif_parity_bff.hex");
fixture!(estdif_interp_2p, "f32_estdif_interp_2p.hex");
fixture!(estdif_interp_6p, "f32_estdif_interp_6p.hex");
fixture!(estdif_r3_e4, "f32_estdif_r3_e4.hex");
fixture!(estdif_costs, "f32_estdif_costs.hex");
fixture!(estdif_deint_interlaced, "f32_estdif_deint_interlaced.hex");
fixture!(
    estdif_deint_interlaced_bff,
    "f32_estdif_deint_interlaced_bff.hex"
);
fixture!(estdif_gray, "f32_estdif_gray.hex");
fixture!(estdif_yuv444p, "f32_estdif_yuv444p.hex");
fixture!(estdif_gbrp, "f32_estdif_gbrp.hex");
fixture!(estdif_yuva420p, "f32_estdif_yuva420p.hex");
fixture!(estdif_yuv410p, "f32_estdif_yuv410p.hex");
fixture!(estdif_6f, "f32_estdif_6f.hex");
fixture!(estdif_deint_progressive, "f32_estdif_deint_progressive.hex");
fixture!(estdif_h4, "f32_estdif_h4.hex");

// histogram / thistogram
fixture!(hg_stack_default, "f32_hg_stack_default.hex");
fixture!(hg_overlay_d0, "f32_hg_overlay_d0.hex");
fixture!(hg_parade_d1, "f32_hg_parade_d1.hex");
fixture!(hg_log, "f32_hg_log.hex");
fixture!(hg_comp1, "f32_hg_comp1.hex");
fixture!(hg_comp13, "f32_hg_comp13.hex");
fixture!(hg_scale, "f32_hg_scale.hex");
fixture!(hg_colors_1, "f32_hg_colors_1.hex");
fixture!(hg_colors_2, "f32_hg_colors_2.hex");
fixture!(hg_colors_3, "f32_hg_colors_3.hex");
fixture!(hg_colors_4, "f32_hg_colors_4.hex");
fixture!(hg_colors_5, "f32_hg_colors_5.hex");
fixture!(hg_colors_6, "f32_hg_colors_6.hex");
fixture!(hg_colors_7, "f32_hg_colors_7.hex");
fixture!(hg_colors_8, "f32_hg_colors_8.hex");
fixture!(hg_colors_9, "f32_hg_colors_9.hex");
fixture!(hg_opacity, "f32_hg_opacity.hex");
fixture!(hg_gbrp, "f32_hg_gbrp.hex");
fixture!(hg_gbrap, "f32_hg_gbrap.hex");
fixture!(hg_yuva444p, "f32_hg_yuva444p.hex");
fixture!(hg_gray, "f32_hg_gray.hex");
fixture!(hg_yuv422p, "f32_hg_yuv422p.hex");
fixture!(hg_yuv410p, "f32_hg_yuv410p.hex");
fixture!(hg_yuvj420p, "f32_hg_yuvj420p.hex");
fixture!(hg_2frames, "f32_hg_2frames.hex");
fixture!(hg_alpha, "f32_hg_alpha.hex");
fixture!(th_replace, "f32_th_replace.hex");
fixture!(th_frame, "f32_th_frame.hex");
fixture!(th_scroll, "f32_th_scroll.hex");
fixture!(th_rscroll, "f32_th_rscroll.hex");
fixture!(th_picture, "f32_th_picture.hex");
fixture!(th_envelope, "f32_th_envelope.hex");
fixture!(th_overlay, "f32_th_overlay.hex");
fixture!(th_parade, "f32_th_parade.hex");
fixture!(th_log, "f32_th_log.hex");
fixture!(th_gbrp, "f32_th_gbrp.hex");
fixture!(th_width_default, "f32_th_width_default.hex");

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
    link.time_base = AVRational::new(1, 1);
    link
}

fn tagged_frames(fmt: i32, w: i32, h: i32, raw: &[u8], link: &Link) -> Vec<AVFrame> {
    frames_from_raw(fmt, w, h, raw)
        .into_iter()
        .enumerate()
        .map(|(i, mut fr)| {
            fr.pts = i as i64;
            fr.time_base = link.time_base;
            fr
        })
        .collect()
}

/// Run a 1:1 filter over the whole stream.
fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for fr in tagged_frames(fmt, w, h, raw, &link) {
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run a stream filter (possibly many outputs per input) and flush at EOF.
fn run_stream_video<F: StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames = tagged_frames(fmt, w, h, raw, &link);
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for fr in &out {
        bytes.extend_from_slice(&frame_to_raw(fr));
    }
    bytes
}

// ------------------------------------------------------------------ tests

/// Run a stream filter with a frame `flags` mask applied to every input.
fn run_stream_video_flags<F: StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    flags: i32,
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames: Vec<AVFrame> = frames_from_raw(fmt, w, h, raw)
        .into_iter()
        .enumerate()
        .map(|(i, mut fr)| {
            fr.pts = i as i64;
            fr.time_base = link.time_base;
            fr.flags |= flags;
            fr
        })
        .collect();
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for fr in &out {
        bytes.extend_from_slice(&frame_to_raw(fr));
    }
    bytes
}

#[test]
fn option_ranges_and_defaults() {
    // siti
    let s = SitiFilter::parse("").expect("siti");
    assert!(!s.print_summary);
    assert!(SitiFilter::parse("print_summary=1").unwrap().print_summary);
    assert!(
        SitiFilter::parse("print_summary=true")
            .unwrap()
            .print_summary
    );
    assert!(SitiFilter::parse("print_summary=2").is_err());
    assert!(SitiFilter::parse("bogus=1").is_err());

    // mpdecimate
    let m = MpDecimateFilter::parse("").expect("mpdecimate");
    assert_eq!(
        (
            m.max_drop_count,
            m.max_keep_count,
            m.hi,
            m.lo,
            m.frac,
            m.mode,
            m.min_dup_count
        ),
        (0, 0, 768, 320, 0.33f32, 0, 1)
    );
    let m = MpDecimateFilter::parse("1:2:3:4:0.5:1:5").unwrap();
    assert_eq!(
        (
            m.max_drop_count,
            m.max_keep_count,
            m.hi,
            m.lo,
            m.frac,
            m.mode,
            m.min_dup_count
        ),
        (1, 2, 3, 4, 0.5f32, 1, 5)
    );
    assert!(MpDecimateFilter::parse("frac=1").is_ok());
    assert!(MpDecimateFilter::parse("frac=1.5").is_err());
    assert!(MpDecimateFilter::parse("mode=2").is_err());
    assert!(MpDecimateFilter::parse("min=0").is_err());
    assert!(MpDecimateFilter::parse("bogus=1").is_err());

    // shufflepixels
    let p = ShufflePixelsFilter::parse("").expect("shufflepixels");
    assert_eq!(
        (p.block_w, p.block_h, p.mode, p.direction, p.seed),
        (10, 10, 0, 0, -1)
    );
    let p = ShufflePixelsFilter::parse("inverse:block:8:6:42").unwrap();
    assert_eq!(
        (p.block_w, p.block_h, p.mode, p.direction, p.seed),
        (8, 6, 2, 1, 42)
    );
    let p = ShufflePixelsFilter::parse("d=1:m=1:w=1:h=8000:s=0").unwrap();
    assert_eq!(
        (p.block_w, p.block_h, p.mode, p.direction, p.seed),
        (1, 8000, 1, 1, 0)
    );
    assert!(ShufflePixelsFilter::parse("w=0").is_err());
    assert!(ShufflePixelsFilter::parse("h=8001").is_err());
    assert!(ShufflePixelsFilter::parse("mode=3").is_err());
    assert!(ShufflePixelsFilter::parse("seed=-2").is_err());
    assert!(ShufflePixelsFilter::parse("bogus=1").is_err());

    // estdif
    let e = EstdifFilter::parse("").expect("estdif");
    assert_eq!(
        (
            e.mode, e.parity, e.deint, e.rslope, e.redge, e.ecost, e.mcost, e.dcost, e.interp
        ),
        (1, -1, 0, 1, 2, 2, 1, 1, 1)
    );
    let e = EstdifFilter::parse("frame:auto:interlaced:15:15:50:50:50:6p").unwrap();
    assert_eq!(
        (
            e.mode, e.parity, e.deint, e.rslope, e.redge, e.ecost, e.mcost, e.dcost, e.interp
        ),
        (0, -1, 1, 15, 15, 50, 50, 50, 2)
    );
    assert_eq!(
        EstdifFilter::parse("field:tff:all:1:0:0:0:0:2p")
            .unwrap()
            .parity,
        0
    );
    assert_eq!(EstdifFilter::parse("field:bff").unwrap().parity, 1);
    assert!(EstdifFilter::parse("rslope=0").is_err());
    assert!(EstdifFilter::parse("redge=16").is_err());
    assert!(EstdifFilter::parse("interp=3").is_err());
    assert!(EstdifFilter::parse("bogus=1").is_err());

    // histogram
    let h = HistogramFilter::parse("").expect("histogram");
    assert_eq!(
        (
            h.level_height,
            h.scale_height,
            h.display_mode,
            h.levels_mode,
            h.components,
            h.fgopacity,
            h.bgopacity,
            h.colors_mode
        ),
        (200, 12, 2, 0, 7, 0.7f32, 0.5f32, 0)
    );
    let h = HistogramFilter::parse("50:0:overlay:logarithmic:1:0.3:0.8:9").unwrap();
    assert_eq!(
        (
            h.level_height,
            h.scale_height,
            h.display_mode,
            h.levels_mode,
            h.components,
            h.fgopacity,
            h.bgopacity,
            h.colors_mode
        ),
        (50, 0, 0, 1, 1, 0.3f32, 0.8f32, 9)
    );
    assert!(HistogramFilter::parse("level_height=49").is_err());
    assert!(HistogramFilter::parse("level_height=2049").is_err());
    assert!(HistogramFilter::parse("scale_height=41").is_err());
    assert!(HistogramFilter::parse("components=0").is_err());
    assert!(HistogramFilter::parse("components=16").is_err());
    assert!(HistogramFilter::parse("d=3").is_err());
    assert!(HistogramFilter::parse("l=10").is_err());
    assert!(HistogramFilter::parse("f=1.5").is_err());

    // thistogram
    let t = HistogramFilter::parse_thistogram("").expect("thistogram");
    assert_eq!(
        (
            t.width,
            t.display_mode,
            t.levels_mode,
            t.components,
            t.bgopacity,
            t.envelope,
            t.slide
        ),
        (0, 2, 0, 7, 0.9f32, false, 1)
    );
    assert_eq!(
        t.envelope_rgba,
        rustmpeg_util::av_parse_color("gold").unwrap()
    );
    assert_eq!(t.fgopacity, 0.0);
    assert_eq!(t.colors_mode, 0);
    let t = HistogramFilter::parse_thistogram("16:1:1:3:0.5:1:blue:2").unwrap();
    assert_eq!(
        (
            t.width,
            t.display_mode,
            t.levels_mode,
            t.components,
            t.bgopacity,
            t.envelope,
            t.slide
        ),
        (16, 1, 1, 3, 0.5f32, true, 2)
    );
    assert_eq!(
        t.envelope_rgba,
        rustmpeg_util::av_parse_color("blue").unwrap()
    );
    assert!(HistogramFilter::parse_thistogram("width=8193").is_err());
    assert!(HistogramFilter::parse_thistogram("slide=5").is_err());
    assert!(HistogramFilter::parse_thistogram("ec=notacolor").is_err());
    assert!(HistogramFilter::parse_thistogram("bogus=1").is_err());
}

// ---------------------------------------------------------------- siti

fn siti_check(
    name: &str,
    fixture: String,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    force_range: Option<i32>,
) {
    let mut si_expected: Vec<String> = Vec::new();
    let mut ti_expected: Vec<String> = Vec::new();
    let mut summary_expected: Vec<String> = Vec::new();
    for line in fixture.lines() {
        if let Some(v) = line.strip_prefix("si=") {
            si_expected.push(v.to_string());
        } else if let Some(v) = line.strip_prefix("ti=") {
            ti_expected.push(v.to_string());
        } else if let Some(v) = line
            .strip_prefix("avg_si=")
            .or_else(|| line.strip_prefix("max_si="))
            .or_else(|| line.strip_prefix("min_si="))
            .or_else(|| line.strip_prefix("avg_ti="))
            .or_else(|| line.strip_prefix("max_ti="))
            .or_else(|| line.strip_prefix("min_ti="))
        {
            summary_expected.push(v.to_string());
        }
    }
    let mut f = SitiFilter::parse("print_summary=1").expect("siti");
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let n = frame_bytes(fmt, w, h);
    for (idx, mut fr) in tagged_frames(fmt, w, h, raw, &link).into_iter().enumerate() {
        if let Some(r) = force_range {
            fr.color_range = r;
        }
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        // metadata-only: the frame is forwarded untouched
        assert_eq!(
            frame_to_raw(&o),
            frame_to_raw(&video_frame(fmt, w, h, &raw[idx * n..(idx + 1) * n]))
        );
        // and the %0.2f strings are attached to the frame dictionary
        let got_si = rustmpeg_util::av_dict_get(o.metadata.as_ref(), "lavfi.siti.si", None, 0)
            .and_then(|e| e.value.clone());
        let got_ti = rustmpeg_util::av_dict_get(o.metadata.as_ref(), "lavfi.siti.ti", None, 0)
            .and_then(|e| e.value.clone());
        assert_eq!(
            got_si.as_deref(),
            Some(si_expected[idx].as_str()),
            "{name}: meta si"
        );
        assert_eq!(
            got_ti.as_deref(),
            Some(ti_expected[idx].as_str()),
            "{name}: meta ti"
        );
    }
    assert_eq!(f.si_strings, si_expected, "{name}: si");
    assert_eq!(f.ti_strings, ti_expected, "{name}: ti");
    let summary = f.summary().expect("summary");
    let nums: Vec<String> = summary
        .lines()
        .filter_map(|l| {
            l.strip_prefix("Average: ")
                .or_else(|| l.strip_prefix("Max: "))
                .or_else(|| l.strip_prefix("Min: "))
        })
        .map(str::to_string)
        .collect();
    assert_eq!(nums, summary_expected, "{name}: summary");
}

#[test]
fn siti_oracle() {
    siti_check(
        "default_yuv420p",
        siti_default_yuv420p(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_3f(),
        None,
    );
    siti_check(
        "yuv422p",
        siti_yuv422p(),
        AV_PIX_FMT_YUV422P,
        32,
        24,
        &in_yuv422p_3f(),
        None,
    );
    siti_check(
        "yuvj420p",
        siti_yuvj420p(),
        AV_PIX_FMT_YUVJ420P,
        32,
        24,
        &in_yuvj420p_3f(),
        None,
    );
    siti_check(
        "full_range",
        siti_full_range(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        &in_yuv420p_3f(),
        Some(2),
    );
    siti_check(
        "small",
        siti_small(),
        AV_PIX_FMT_YUV420P,
        18,
        10,
        &in_yuv420p_small_3f(),
        None,
    );
    siti_check(
        "limited_on_yuvj",
        siti_limited_on_yuvj(),
        AV_PIX_FMT_YUVJ420P,
        32,
        24,
        &in_yuvj420p_3f(),
        Some(1),
    );
}

// ----------------------------------------------------------- mpdecimate

#[test]
fn mpdecimate_oracle() {
    let run = |args: &str, fmt: i32, w: i32, h: i32, raw: &[u8]| {
        let mut f = MpDecimateFilter::parse(args).expect("mpdecimate");
        run_stream_video(f.as_mut(), fmt, w, h, raw)
    };
    assert_bytes_eq(
        "default",
        &run("", AV_PIX_FMT_YUV420P, 32, 24, &in_dup6_yuv420p()),
        &mpdec_default(),
    );
    assert_bytes_eq(
        "hi_lo",
        &run(
            "hi=100:lo=50",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            &in_dup6_yuv420p(),
        ),
        &mpdec_hi_lo(),
    );
    assert_bytes_eq(
        "max1",
        &run("max=1", AV_PIX_FMT_YUV420P, 32, 24, &in_dup6_yuv420p()),
        &mpdec_max1(),
    );
    assert_bytes_eq(
        "maxneg2",
        &run("max=-2", AV_PIX_FMT_YUV420P, 32, 24, &in_dup6_yuv420p()),
        &mpdec_maxneg2(),
    );
    assert_bytes_eq(
        "keep2",
        &run("keep=2", AV_PIX_FMT_YUV420P, 32, 24, &in_dup6_yuv420p()),
        &mpdec_keep2(),
    );
    assert_bytes_eq(
        "frac005",
        &run("frac=0.05", AV_PIX_FMT_YUV420P, 32, 24, &in_dup6_yuv420p()),
        &mpdec_frac005(),
    );
    assert_bytes_eq(
        "mode1",
        &run("mode=1", AV_PIX_FMT_YUV420P, 32, 24, &in_dup6_yuv420p()),
        &mpdec_mode1(),
    );
    assert_bytes_eq(
        "mode1_min2",
        &run(
            "mode=1:min=2",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            &in_dup6_yuv420p(),
        ),
        &mpdec_mode1_min2(),
    );
    assert_bytes_eq(
        "mode1_min3",
        &run(
            "mode=1:min=3",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            &in_dup6_yuv420p(),
        ),
        &mpdec_mode1_min3(),
    );
    assert_bytes_eq(
        "yuva420p",
        &run("", AV_PIX_FMT_YUVA420P, 32, 24, &in_dup6_yuva420p()),
        &mpdec_yuva420p(),
    );
    assert_bytes_eq(
        "gbrp",
        &run("mode=1", AV_PIX_FMT_GBRP, 32, 24, &in_dup6_gbrp()),
        &mpdec_gbrp(),
    );
}

// -------------------------------------------------------- shufflepixels

#[test]
fn shufflepixels_oracle() {
    let run = |args: &str, fmt: i32, w: i32, h: i32, raw: &[u8]| {
        let mut f = ShufflePixelsFilter::parse(args).expect("shufflepixels");
        run_video(f.as_mut(), fmt, w, h, raw)
    };
    assert_bytes_eq(
        "default_seed42",
        &run("seed=42", AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_3f()),
        &shuf_default_seed42(),
    );
    assert_bytes_eq(
        "inverse_seed42",
        &run(
            "direction=inverse:seed=42",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_inverse_seed42(),
    );
    assert_bytes_eq(
        "vertical_seed7",
        &run(
            "mode=vertical:seed=7",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_vertical_seed7(),
    );
    assert_bytes_eq(
        "vert_inv_seed7",
        &run(
            "mode=vertical:direction=inverse:seed=7",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_vert_inv_seed7(),
    );
    assert_bytes_eq(
        "block_seed9",
        &run(
            "mode=block:seed=9",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_block_seed9(),
    );
    assert_bytes_eq(
        "block_inv_seed3",
        &run(
            "mode=block:direction=inverse:width=8:height=6:seed=3",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_block_inv_seed3(),
    );
    assert_bytes_eq(
        "block_odd_seed11",
        &run(
            "w=7:h=5:seed=11",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_block_odd_seed11(),
    );
    assert_bytes_eq(
        "gray_seed5",
        &run("seed=5", AV_PIX_FMT_GRAY8, 32, 24, &in_gray_3f()),
        &shuf_gray_seed5(),
    );
    assert_bytes_eq(
        "gbrp_seed5",
        &run("mode=block:seed=5", AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_3f()),
        &shuf_gbrp_seed5(),
    );
    assert_bytes_eq(
        "yuva444p_seed5",
        &run("seed=5", AV_PIX_FMT_YUVA444P, 32, 24, &in_yuva444p_3f()),
        &shuf_yuva444p_seed5(),
    );
    assert_bytes_eq(
        "seed0",
        &run("seed=0", AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_3f()),
        &shuf_seed0(),
    );
    assert_bytes_eq(
        "block_inv_odd",
        &run(
            "mode=block:direction=inverse:w=7:h=5:seed=11",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_block_inv_odd(),
    );
    assert_bytes_eq(
        "h_inv_w7",
        &run(
            "direction=inverse:w=7:seed=13",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_h_inv_w7(),
    );
    assert_bytes_eq(
        "v_inv_h7",
        &run(
            "mode=vertical:direction=inverse:h=7:seed=13",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            &in_yuv444p_3f(),
        ),
        &shuf_v_inv_h7(),
    );
}

// ------------------------------------------------------------ estdif

#[test]
fn estdif_oracle() {
    let run = |args: &str, fmt: i32, w: i32, h: i32, raw: &[u8]| {
        let mut f = EstdifFilter::parse(args).expect("estdif");
        run_stream_video(f.as_mut(), fmt, w, h, raw)
    };
    assert_bytes_eq(
        "default",
        &run("", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_3f()),
        &estdif_default(),
    );
    assert_bytes_eq(
        "frame",
        &run("mode=frame", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_3f()),
        &estdif_frame(),
    );
    assert_bytes_eq(
        "parity_tff",
        &run("parity=tff", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_3f()),
        &estdif_parity_tff(),
    );
    assert_bytes_eq(
        "parity_bff",
        &run("parity=bff", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_3f()),
        &estdif_parity_bff(),
    );
    assert_bytes_eq(
        "interp_2p",
        &run("interp=2p", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_3f()),
        &estdif_interp_2p(),
    );
    assert_bytes_eq(
        "interp_6p",
        &run("interp=6p", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_3f()),
        &estdif_interp_6p(),
    );
    assert_bytes_eq(
        "r3_e4",
        &run(
            "rslope=3:redge=4",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            &in_yuv420p_3f(),
        ),
        &estdif_r3_e4(),
    );
    assert_bytes_eq(
        "costs",
        &run(
            "ecost=10:mcost=5:dcost=3",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            &in_yuv420p_3f(),
        ),
        &estdif_costs(),
    );
    assert_bytes_eq(
        "deint_interlaced",
        &{
            let mut f = EstdifFilter::parse("deint=interlaced").expect("estdif");
            run_stream_video_flags(
                f.as_mut(),
                AV_PIX_FMT_YUV420P,
                32,
                24,
                &in_yuv420p_3f(),
                frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
            )
        },
        &estdif_deint_interlaced(),
    );
    assert_bytes_eq(
        "deint_interlaced_bff",
        &{
            let mut f = EstdifFilter::parse("deint=interlaced:parity=auto").expect("estdif");
            run_stream_video_flags(
                f.as_mut(),
                AV_PIX_FMT_YUV420P,
                32,
                24,
                &in_yuv420p_3f(),
                frame_flag::INTERLACED,
            )
        },
        &estdif_deint_interlaced_bff(),
    );
    assert_bytes_eq(
        "gray",
        &run("", AV_PIX_FMT_GRAY8, 32, 24, &in_gray_3f()),
        &estdif_gray(),
    );
    assert_bytes_eq(
        "yuv444p",
        &run("", AV_PIX_FMT_YUV444P, 32, 24, &in_yuv444p_3f()),
        &estdif_yuv444p(),
    );
    assert_bytes_eq(
        "gbrp",
        &run("mode=frame", AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_3f()),
        &estdif_gbrp(),
    );
    assert_bytes_eq(
        "yuva420p",
        &run("", AV_PIX_FMT_YUVA420P, 32, 24, &in_yuva420p_3f()),
        &estdif_yuva420p(),
    );
    assert_bytes_eq(
        "yuv410p",
        &run("", AV_PIX_FMT_YUV410P, 32, 24, &in_yuv410p_3f()),
        &estdif_yuv410p(),
    );
    assert_bytes_eq(
        "6f",
        &run("mode=frame", AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f()),
        &estdif_6f(),
    );
    assert_bytes_eq(
        "deint_progressive",
        &run(
            "deint=interlaced",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            &in_yuv420p_3f(),
        ),
        &estdif_deint_progressive(),
    );
    assert_bytes_eq(
        "h4",
        &run(
            "mode=frame",
            AV_PIX_FMT_YUV420P,
            16,
            4,
            &in_yuv420p_16x4_3f(),
        ),
        &estdif_h4(),
    );
}

// ------------------------------------------------------------ histogram

#[test]
fn histogram_oracle() {
    let run = |args: &str, fmt: i32, raw: &[u8]| {
        let mut f = HistogramFilter::parse(args).expect("histogram");
        run_video(f.as_mut(), fmt, 32, 24, raw)
    };
    let lh50 = "level_height=50:scale_height=0";
    assert_bytes_eq(
        "stack_default",
        &run(
            "level_height=50:scale_height=0",
            AV_PIX_FMT_YUV420P,
            &in_yuv420p_1f(),
        ),
        &hg_stack_default(),
    );
    assert_bytes_eq(
        "overlay_d0",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_YUV420P, &in_yuv420p_1f()),
        &hg_overlay_d0(),
    );
    assert_bytes_eq(
        "parade_d1",
        &run(&format!("{lh50}:d=1"), AV_PIX_FMT_YUV420P, &in_yuv420p_1f()),
        &hg_parade_d1(),
    );
    assert_bytes_eq(
        "log",
        &run(
            &format!("{lh50}:m=1:d=0"),
            AV_PIX_FMT_YUV420P,
            &in_yuv420p_1f(),
        ),
        &hg_log(),
    );
    assert_bytes_eq(
        "comp1",
        &run(
            &format!("{lh50}:c=1:d=0"),
            AV_PIX_FMT_YUV420P,
            &in_yuv420p_1f(),
        ),
        &hg_comp1(),
    );
    assert_bytes_eq(
        "comp13",
        &run(
            &format!("{lh50}:c=13:d=0"),
            AV_PIX_FMT_YUV420P,
            &in_yuv420p_1f(),
        ),
        &hg_comp13(),
    );
    assert_bytes_eq(
        "scale",
        &run(
            "level_height=60:scale_height=5:d=0",
            AV_PIX_FMT_YUV420P,
            &in_yuv420p_1f(),
        ),
        &hg_scale(),
    );
    for (name, args, want) in [
        ("colors_1", "l=1:d=0", hg_colors_1 as fn() -> Vec<u8>),
        ("colors_2", "l=2:d=0", hg_colors_2),
        ("colors_3", "l=3:d=0", hg_colors_3),
        ("colors_4", "l=4:d=0", hg_colors_4),
        ("colors_5", "l=5:d=0", hg_colors_5),
        ("colors_6", "l=6:d=0", hg_colors_6),
        ("colors_7", "l=7:d=0", hg_colors_7),
        ("colors_8", "l=8:d=0", hg_colors_8),
        ("colors_9", "l=9:d=0", hg_colors_9),
    ] {
        assert_bytes_eq(
            name,
            &run(
                &format!("{lh50}:{args}"),
                AV_PIX_FMT_YUV420P,
                &in_yuv420p_1f(),
            ),
            &want(),
        );
    }
    assert_bytes_eq(
        "opacity",
        &run(
            &format!("{lh50}:f=0.3:b=0.8:d=0"),
            AV_PIX_FMT_YUV420P,
            &in_yuv420p_1f(),
        ),
        &hg_opacity(),
    );
    assert_bytes_eq(
        "gbrp",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_GBRP, &in_gbrp_1f()),
        &hg_gbrp(),
    );
    assert_bytes_eq(
        "gbrap",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_GBRAP, &in_gbrap_1f()),
        &hg_gbrap(),
    );
    assert_bytes_eq(
        "yuva444p",
        &run(
            &format!("{lh50}:d=0"),
            AV_PIX_FMT_YUVA444P,
            &in_yuva444p_1f(),
        ),
        &hg_yuva444p(),
    );
    assert_bytes_eq(
        "gray",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_GRAY8, &in_gray_1f()),
        &hg_gray(),
    );
    assert_bytes_eq(
        "yuv422p",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_YUV422P, &in_yuv422p_1f()),
        &hg_yuv422p(),
    );
    assert_bytes_eq(
        "yuv410p",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_YUV410P, &in_yuv410p_1f()),
        &hg_yuv410p(),
    );
    assert_bytes_eq(
        "yuvj420p",
        &run(
            &format!("{lh50}:d=0"),
            AV_PIX_FMT_YUVJ420P,
            &in_yuvj420p_1f(),
        ),
        &hg_yuvj420p(),
    );
    assert_bytes_eq(
        "2frames",
        &run(&format!("{lh50}:d=0"), AV_PIX_FMT_YUV420P, &in_yuv420p_2f()),
        &hg_2frames(),
    );
    assert_bytes_eq(
        "alpha",
        &run(
            &format!("{lh50}:c=8:d=0"),
            AV_PIX_FMT_YUVA444P,
            &in_yuva444p_1f(),
        ),
        &hg_alpha(),
    );
}

#[test]
fn thistogram_oracle() {
    let run = |args: &str, fmt: i32, raw: &[u8]| {
        let mut f = HistogramFilter::parse_thistogram(args).expect("thistogram");
        run_stream_video(f.as_mut(), fmt, 32, 24, raw)
    };
    assert_bytes_eq(
        "replace",
        &run("width=8", AV_PIX_FMT_YUV420P, &in_yuv420p_4f()),
        &th_replace(),
    );
    assert_bytes_eq(
        "frame",
        &run("width=8:slide=0", AV_PIX_FMT_YUV420P, &in_yuv420p_4f()),
        &th_frame(),
    );
    assert_bytes_eq(
        "scroll",
        &run("width=8:slide=2", AV_PIX_FMT_YUV420P, &in_yuv420p_4f()),
        &th_scroll(),
    );
    assert_bytes_eq(
        "rscroll",
        &run("width=8:slide=3", AV_PIX_FMT_YUV420P, &in_yuv420p_4f()),
        &th_rscroll(),
    );
    assert_bytes_eq(
        "picture",
        &run("width=4:slide=4", AV_PIX_FMT_YUV420P, &in_yuv420p_4f()),
        &th_picture(),
    );
    assert_bytes_eq(
        "envelope",
        &run("width=8:e=1:ec=red", AV_PIX_FMT_YUV420P, &in_yuv420p_2f()),
        &th_envelope(),
    );
    assert_bytes_eq(
        "overlay",
        &run("width=8:d=0", AV_PIX_FMT_YUV420P, &in_yuv420p_2f()),
        &th_overlay(),
    );
    assert_bytes_eq(
        "parade",
        &run("width=8:d=1", AV_PIX_FMT_YUV420P, &in_yuv420p_2f()),
        &th_parade(),
    );
    assert_bytes_eq(
        "log",
        &run("width=8:m=1", AV_PIX_FMT_YUV420P, &in_yuv420p_2f()),
        &th_log(),
    );
    assert_bytes_eq(
        "gbrp",
        &run("width=8", AV_PIX_FMT_GBRP, &in_gbrp_2f()),
        &th_gbrp(),
    );
    assert_bytes_eq(
        "width_default",
        &run("", AV_PIX_FMT_YUV420P, &in_yuv420p_2f()),
        &th_width_default(),
    );
}

#[test]
fn single_frame_api_paths() {
    // estdif queues one frame: the first push yields EAGAIN, the second a frame.
    let mut e = EstdifFilter::parse("mode=frame").expect("estdif");
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    e.configure(&link).expect("configure");
    let n = frame_bytes(AV_PIX_FMT_YUV420P, 32, 24);
    let raw = in_yuv420p_3f();
    let mut f0 = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &raw[..n]);
    f0.pts = 0;
    assert_eq!(e.filter_frame(&link, f0).unwrap_err(), -11);
    let mut f1 = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &raw[n..2 * n]);
    f1.pts = 1;
    assert!(e.filter_frame(&link, f1).is_ok());

    // mpdecimate reports a dropped duplicate as EAGAIN (hi=lo=0 makes any
    // differing block count as different, and identical frames as similar).
    let mut m = MpDecimateFilter::parse("hi=0:lo=0").expect("mpdecimate");
    m.configure(&link).expect("configure");
    let mut f0 = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &raw[..n]);
    f0.pts = 0;
    assert!(m.filter_frame(&link, f0).is_ok());
    let mut f1 = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &raw[n..2 * n]);
    f1.pts = 1;
    assert!(m.filter_frame(&link, f1).is_ok());
    let mut f1dup = video_frame(AV_PIX_FMT_YUV420P, 32, 24, &raw[n..2 * n]);
    f1dup.pts = 2;
    assert_eq!(m.filter_frame(&link, f1dup).unwrap_err(), -11);
}

// ------------------------------------------------------------ format lists

#[test]
fn rejects_unsupported_formats() {
    // 8-bit lists are closed: other formats (including the skipped
    // higher-bit/float paths) are rejected at configure time.
    let mut f = SitiFilter::parse("").unwrap();
    assert_eq!(f.configure(&link_for(AV_PIX_FMT_YUV444P, 32, 24)), Err(-22));
    let mut f = MpDecimateFilter::parse("").unwrap();
    assert_eq!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)), Err(-22));
    let mut f = ShufflePixelsFilter::parse("").unwrap();
    assert_eq!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)), Err(-22));
    let mut f = ShufflePixelsFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV444P10LE, 32, 24)),
        Err(-22)
    );
    let mut f = EstdifFilter::parse("").unwrap();
    assert_eq!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)), Err(-22));
    let mut f = EstdifFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24)),
        Err(-22)
    );
    let mut f = EstdifFilter::parse("").unwrap();
    assert_eq!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 2)), Err(-22));
    let mut f = HistogramFilter::parse("").unwrap();
    assert_eq!(f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)), Err(-22));
    let mut f = HistogramFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24)),
        Err(-22)
    );

    // Output format negotiation of histogram follows query_formats.
    let mut h = HistogramFilter::parse("level_height=50:scale_height=0").unwrap();
    h.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    assert_eq!(
        (h.out_fmt, h.out_w, h.out_h),
        (AV_PIX_FMT_YUV444P, 256, 150)
    );
    let mut h = HistogramFilter::parse("level_height=50:scale_height=0").unwrap();
    h.configure(&link_for(AV_PIX_FMT_YUVA420P, 32, 24)).unwrap();
    assert_eq!(
        (h.out_fmt, h.out_w, h.out_h),
        (AV_PIX_FMT_YUVA444P, 256, 150)
    );
    let mut h = HistogramFilter::parse("level_height=50:scale_height=0").unwrap();
    h.configure(&link_for(AV_PIX_FMT_GBRP, 32, 24)).unwrap();
    assert_eq!((h.out_fmt, h.out_w, h.out_h), (AV_PIX_FMT_GBRP, 256, 150));
    let mut h = HistogramFilter::parse("level_height=50:scale_height=0").unwrap();
    h.configure(&link_for(AV_PIX_FMT_GBRAP, 32, 24)).unwrap();
    assert_eq!((h.out_fmt, h.out_w, h.out_h), (AV_PIX_FMT_GBRAP, 256, 150));
    // parade triples the width, stack triples the height
    let mut h = HistogramFilter::parse("level_height=50:scale_height=0:d=1").unwrap();
    h.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    assert_eq!((h.out_w, h.out_h), (768, 50));
    let mut h = HistogramFilter::parse("level_height=50:scale_height=0:c=1").unwrap();
    h.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24)).unwrap();
    assert_eq!((h.out_w, h.out_h), (256, 50));
}

#[test]
fn format_lists() {
    assert!(SITI_FORMATS8.contains(&"yuv420p"));
    assert_eq!(SITI_FORMATS8.len(), 4);
    assert_eq!(MPDECIMATE_FORMATS8.len(), 14);
    assert_eq!(SHUFFLEPIXELS_FORMATS8.len(), 5);
    assert_eq!(ESTDIF_FORMATS8.len(), 17);
    assert_eq!(HISTOGRAM_FORMATS8.len(), 16);
    assert_eq!(THISTOGRAM_FORMATS8.len(), 16);
}
