//! Oracle differential for the filters22 filters (atadenoise, bbox,
//! bitplanenoise, blackframe, yadif).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w73_filters22` from pinned
//! rawvideo inputs at 32x24 (31x23 for the odd-dimension cases), rate 1,
//! every run with `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough`
//! and `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the
//! scalar C reference is what the port is compared against;
//! `-filter_threads 1` forces a single slice job; `-fps_mode passthrough`
//! keeps the delayed/multi-output frames of `atadenoise` and `yadif`.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo` (the odd
//! case is forced through `scale=31:23` because testsrc2 rounds odd sizes
//! down), plus two hand-built streams: `bbox_yuv420p_4f` (black frames with a
//! white box / a single white pixel / a full top row) and
//! `blackframe_mix_7f` (2 testsrc2 frames + 3 black + 2 dark frames).
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s WxH -r 1`)
//! and apply the matching `-vf` chain. Metadata expectations (`*.meta.hex`,
//! hex-encoded UTF-8 text) come from the oracle's own log lines:
//!
//! * `bitplanenoise`: one line per frame with the `lavfi.bitplanenoise.*`
//!   values of each plane (captured through `metadata=print`);
//! * `bbox`: one line per frame, `x1 x2 y1 y2 w h` or `-`;
//! * `blackframe`: the `pblack` values of every frame (captured with
//!   `amount=0` so the oracle logs all frames).
//!
//! All rawvideo comparisons are byte-exact.

use rustmpeg_filter::filters15::{run_stream, StreamFilter};
use rustmpeg_filter::filters22::{
    AtaDenoiseFilter, BBoxFilter, BitPlaneNoiseFilter, BlackFrameFilter, YadifFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_filter::FilterInstance;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_image_fill_linesizes, av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational,
};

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

fn text(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes).expect("fixture is UTF-8")
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_bbox_yuv420p_4f, "f22_in_bbox_yuv420p_4f.hex");
fixture!(in_blackframe_mix_7f, "f22_in_blackframe_mix_7f.hex");
fixture!(in_gbrp_6f, "f22_in_gbrp_6f.hex");
fixture!(in_gray_8f, "f22_in_gray_8f.hex");
fixture!(in_nv12_6f, "f22_in_nv12_6f.hex");
fixture!(in_yuv420p_10f, "f22_in_yuv420p_10f.hex");
fixture!(in_yuv420p_6f, "f22_in_yuv420p_6f.hex");
fixture!(in_yuv420p_odd_6f, "f22_in_yuv420p_odd_6f.hex");
fixture!(in_yuv422p_6f, "f22_in_yuv422p_6f.hex");
fixture!(in_yuva420p_6f, "f22_in_yuva420p_6f.hex");

// bitplanenoise outputs + metadata
fixture!(bpn_default_yuv420p, "f22_bpn_default_yuv420p.hex");
fixture!(bpn_default_yuv420p_meta, "f22_bpn_default_yuv420p.meta.hex");
fixture!(bpn_bp4_filter_yuv420p, "f22_bpn_bp4_filter_yuv420p.hex");
fixture!(bpn_bp4_filter_yuv420p_meta, "f22_bpn_bp4_filter_yuv420p.meta.hex");
fixture!(bpn_filter_gbrp, "f22_bpn_filter_gbrp.hex");
fixture!(bpn_filter_gbrp_meta, "f22_bpn_filter_gbrp.meta.hex");
fixture!(bpn_bp8_gray, "f22_bpn_bp8_gray.hex");
fixture!(bpn_bp8_gray_meta, "f22_bpn_bp8_gray.meta.hex");
fixture!(bpn_filter_yuv422p, "f22_bpn_filter_yuv422p.hex");
fixture!(bpn_filter_yuv422p_meta, "f22_bpn_filter_yuv422p.meta.hex");

// bbox outputs + metadata
fixture!(bbox_default_bboxin, "f22_bbox_default_bboxin.hex");
fixture!(bbox_default_bboxin_meta, "f22_bbox_default_bboxin.meta.hex");
fixture!(bbox_min100_bboxin, "f22_bbox_min100_bboxin.hex");
fixture!(bbox_min100_bboxin_meta, "f22_bbox_min100_bboxin.meta.hex");
fixture!(bbox_default_testsrc, "f22_bbox_default_testsrc.hex");
fixture!(bbox_default_testsrc_meta, "f22_bbox_default_testsrc.meta.hex");

// blackframe outputs + metadata
fixture!(bf_default_mix, "f22_bf_default_mix.hex");
fixture!(bf_default_mix_meta, "f22_bf_default_mix.meta.hex");
fixture!(bf_amount50_mix, "f22_bf_amount50_mix.hex");
fixture!(bf_amount50_mix_meta, "f22_bf_amount50_mix.meta.hex");
fixture!(bf_thresh100_mix, "f22_bf_thresh100_mix.hex");
fixture!(bf_thresh100_mix_meta, "f22_bf_thresh100_mix.meta.hex");
fixture!(bf_thresh_alias_mix, "f22_bf_thresh_alias_mix.hex");
fixture!(bf_thresh_alias_mix_meta, "f22_bf_thresh_alias_mix.meta.hex");
fixture!(bf_default_testsrc, "f22_bf_default_testsrc.hex");
fixture!(bf_default_testsrc_meta, "f22_bf_default_testsrc.meta.hex");
fixture!(bf_nv12, "f22_bf_nv12.hex");
fixture!(bf_nv12_meta, "f22_bf_nv12.meta.hex");

// atadenoise outputs
fixture!(ata_default_yuv420p, "f22_ata_default_yuv420p.hex");
fixture!(ata_s5_yuv420p, "f22_ata_s5_yuv420p.hex");
fixture!(ata_serial_yuv420p, "f22_ata_serial_yuv420p.hex");
fixture!(ata_sigma100_yuv420p, "f22_ata_sigma100_yuv420p.hex");
fixture!(ata_p1_yuv420p, "f22_ata_p1_yuv420p.hex");
fixture!(ata_gbrp, "f22_ata_gbrp.hex");
fixture!(ata_gray, "f22_ata_gray.hex");
fixture!(ata_yuva420p, "f22_ata_yuva420p.hex");
fixture!(ata_a_thresholds, "f22_ata_a_thresholds.hex");
fixture!(ata_odd_yuv420p, "f22_ata_odd_yuv420p.hex");
fixture!(ata_sigma_serial, "f22_ata_sigma_serial.hex");

// yadif outputs
fixture!(yd_default_yuv420p, "f22_yd_default_yuv420p.hex");
fixture!(yd_field_yuv420p, "f22_yd_field_yuv420p.hex");
fixture!(yd_frame_nospatial, "f22_yd_frame_nospatial.hex");
fixture!(yd_field_nospatial, "f22_yd_field_nospatial.hex");
fixture!(yd_tff, "f22_yd_tff.hex");
fixture!(yd_bff, "f22_yd_bff.hex");
fixture!(yd_deint_interlaced, "f22_yd_deint_interlaced.hex");
fixture!(yd_gray, "f22_yd_gray.hex");
fixture!(yd_gbrp, "f22_yd_gbrp.hex");
fixture!(yd_yuva420p, "f22_yd_yuva420p.hex");
fixture!(yd_odd, "f22_yd_odd.hex");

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

/// Run frames through the exact streaming interface (multi-output filters).
fn run_stream_video<F: StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut frames = frames_from_raw(fmt, w, h, raw);
    for (i, f) in frames.iter_mut().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
    }
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

// --------------------------------------------------------- bitplanenoise

/// Run bitplanenoise and collect the metadata values per frame (one line
/// per frame, in plane order - exactly the format of the `.meta.hex`
/// fixtures).
fn run_bpn(
    f: &mut BitPlaneNoiseFilter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> (Vec<u8>, String) {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let mut bytes = Vec::new();
    let mut meta = String::new();
    for (i, mut fr) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
        let mut line = Vec::new();
        for p in 0..d.nb_components.max(0) as usize {
            let key = format!("lavfi.bitplanenoise.{p}.{}", f.bitplane);
            let e = o
                .metadata
                .as_ref()
                .and_then(|m| m.get(&key, None, 0))
                .unwrap_or_else(|| panic!("missing metadata {key}"));
            line.push(e.value.clone().unwrap_or_default());
        }
        meta.push_str(&line.join(" "));
        meta.push('\n');
    }
    (bytes, meta)
}

#[test]
fn oracle_bitplanenoise() {
    for (args, fmt, raw, want, meta, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            bpn_default_yuv420p(),
            bpn_default_yuv420p_meta(),
            "bitplanenoise default yuv420p",
        ),
        (
            "bitplane=4:filter=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            bpn_bp4_filter_yuv420p(),
            bpn_bp4_filter_yuv420p_meta(),
            "bitplanenoise bitplane=4 filter yuv420p",
        ),
        (
            "filter=1",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            bpn_filter_gbrp(),
            bpn_filter_gbrp_meta(),
            "bitplanenoise filter gbrp",
        ),
        (
            "bitplane=8",
            AV_PIX_FMT_GRAY8,
            in_gray_8f(),
            bpn_bp8_gray(),
            bpn_bp8_gray_meta(),
            "bitplanenoise bitplane=8 gray",
        ),
        (
            "filter=1:bitplane=2",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            bpn_filter_yuv422p(),
            bpn_filter_yuv422p_meta(),
            "bitplanenoise filter bitplane=2 yuv422p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = BitPlaneNoiseFilter::parse(args).expect("parse bitplanenoise");
        let (got, got_meta) = run_bpn(&mut f, fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
        assert_eq!(got_meta, text(meta), "{name}: metadata");
    }
}

// ------------------------------------------------------------------ bbox

fn run_bbox(f: &mut BBoxFilter, fmt: i32, w: i32, h: i32, raw: &[u8]) -> (Vec<u8>, String) {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    let mut meta = String::new();
    for (i, mut fr) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
        if f.has_bbox {
            meta.push_str(&format!(
                "{} {} {} {} {} {}\n",
                f.x1, f.x2, f.y1, f.y2, f.w, f.h
            ));
            let m = o.metadata.as_ref().expect("metadata");
            let e = m.get("lavfi.bbox.x1", None, 0).expect("x1 metadata");
            assert_eq!(e.value.as_deref(), Some(f.x1.to_string().as_str()));
        } else {
            assert!(o.metadata.is_none());
            meta.push_str("-\n");
        }
    }
    (bytes, meta)
}

#[test]
fn oracle_bbox() {
    for (args, raw, want, meta, name) in [
        (
            "",
            in_bbox_yuv420p_4f(),
            bbox_default_bboxin(),
            bbox_default_bboxin_meta(),
            "bbox default",
        ),
        (
            "min_val=100",
            in_bbox_yuv420p_4f(),
            bbox_min100_bboxin(),
            bbox_min100_bboxin_meta(),
            "bbox min_val=100",
        ),
        (
            "",
            in_yuv420p_6f(),
            bbox_default_testsrc(),
            bbox_default_testsrc_meta(),
            "bbox testsrc2",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = BBoxFilter::parse(args).expect("parse bbox");
        let (got, got_meta) = run_bbox(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
        assert_eq!(got_meta, text(meta), "{name}: metadata");
    }
}

// ------------------------------------------------------------ blackframe

fn run_blackframe(
    f: &mut BlackFrameFilter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> (Vec<u8>, String) {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    let mut meta = Vec::new();
    for (i, mut fr) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        // The rawvideo demuxer flags every frame as a key frame.
        fr.flags |= rustmpeg_util::frame_flag::KEY;
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
        meta.push(f.pblack.to_string());
        let e = o
            .metadata
            .as_ref()
            .and_then(|m| m.get("lavfi.blackframe.pblack", None, 0));
        if f.black {
            let want = f.pblack.to_string();
            assert_eq!(
                e.and_then(|x| x.value.clone()).as_deref(),
                Some(want.as_str()),
                "blackframe metadata"
            );
        } else {
            assert!(e.is_none(), "blackframe metadata must be absent");
        }
    }
    (bytes, meta.join(" ") + " ")
}

#[test]
fn oracle_blackframe() {
    for (args, fmt, raw, want, meta, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_blackframe_mix_7f(),
            bf_default_mix(),
            bf_default_mix_meta(),
            "blackframe default",
        ),
        (
            "amount=50",
            AV_PIX_FMT_YUV420P,
            in_blackframe_mix_7f(),
            bf_amount50_mix(),
            bf_amount50_mix_meta(),
            "blackframe amount=50",
        ),
        (
            "threshold=100",
            AV_PIX_FMT_YUV420P,
            in_blackframe_mix_7f(),
            bf_thresh100_mix(),
            bf_thresh100_mix_meta(),
            "blackframe threshold=100",
        ),
        (
            "thresh=8",
            AV_PIX_FMT_YUV420P,
            in_blackframe_mix_7f(),
            bf_thresh_alias_mix(),
            bf_thresh_alias_mix_meta(),
            "blackframe thresh=8",
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            bf_default_testsrc(),
            bf_default_testsrc_meta(),
            "blackframe testsrc2",
        ),
        (
            "amount=10",
            AV_PIX_FMT_NV12,
            in_nv12_6f(),
            bf_nv12(),
            bf_nv12_meta(),
            "blackframe nv12",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = BlackFrameFilter::parse(args).expect("parse blackframe");
        let (got, got_meta) = run_blackframe(&mut f, fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
        assert_eq!(got_meta.trim_end(), text(meta).trim_end(), "{name}: metadata");
    }
}

// ------------------------------------------------------------ atadenoise

#[test]
fn oracle_atadenoise() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_default_yuv420p(),
            "atadenoise default yuv420p",
        ),
        (
            "s=5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_s5_yuv420p(),
            "atadenoise s=5 yuv420p",
        ),
        (
            "a=s",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_serial_yuv420p(),
            "atadenoise serial yuv420p",
        ),
        (
            "0s=100:1s=100:2s=100",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_sigma100_yuv420p(),
            "atadenoise sigma=100 yuv420p",
        ),
        (
            "p=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_p1_yuv420p(),
            "atadenoise planes=1 yuv420p",
        ),
        (
            "s=5",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ata_gbrp(),
            "atadenoise gbrp",
        ),
        (
            "s=5",
            AV_PIX_FMT_GRAY8,
            in_gray_8f(),
            ata_gray(),
            "atadenoise gray",
        ),
        (
            "s=5",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            ata_yuva420p(),
            "atadenoise yuva420p",
        ),
        (
            "0a=0.1:0b=0.2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_a_thresholds(),
            "atadenoise thresholds yuv420p",
        ),
        (
            "s=5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_odd_6f(),
            ata_odd_yuv420p(),
            "atadenoise odd dimensions",
        ),
        (
            "a=s:0s=50",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_10f(),
            ata_sigma_serial(),
            "atadenoise serial sigma yuv420p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = AtaDenoiseFilter::parse(args).expect("parse atadenoise");
        let (w, h) = if name.contains("odd") { (31, 23) } else { (32, 24) };
        assert_bytes_eq(name, &run_stream_video(f.as_mut(), fmt, w, h, &raw), &want);
    }
}

// ----------------------------------------------------------------- yadif

#[test]
fn oracle_yadif() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_default_yuv420p(),
            "yadif default yuv420p",
        ),
        (
            "mode=send_field",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_field_yuv420p(),
            "yadif send_field yuv420p",
        ),
        (
            "mode=send_frame_nospatial",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_frame_nospatial(),
            "yadif send_frame_nospatial yuv420p",
        ),
        (
            "mode=send_field_nospatial",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_field_nospatial(),
            "yadif send_field_nospatial yuv420p",
        ),
        (
            "parity=tff",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_tff(),
            "yadif parity=tff yuv420p",
        ),
        (
            "parity=bff",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_bff(),
            "yadif parity=bff yuv420p",
        ),
        (
            "deint=interlaced",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            yd_deint_interlaced(),
            "yadif deint=interlaced yuv420p",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            in_gray_8f(),
            yd_gray(),
            "yadif gray",
        ),
        (
            "",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            yd_gbrp(),
            "yadif gbrp",
        ),
        (
            "",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_6f(),
            yd_yuva420p(),
            "yadif yuva420p",
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_odd_6f(),
            yd_odd(),
            "yadif odd dimensions",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = YadifFilter::parse(args).expect("parse yadif");
        let (w, h) = if name.contains("odd") { (31, 23) } else { (32, 24) };
        assert_bytes_eq(name, &run_stream_video(f.as_mut(), fmt, w, h, &raw), &want);
    }
}

// -------------------------------------------------------- option handling

#[test]
fn filter_registration_and_rejections() {
    for spec in [
        "atadenoise=s=5",
        "bbox",
        "bitplanenoise=bitplane=3",
        "blackframe=50",
        "yadif=mode=send_field",
    ] {
        assert!(
            rustmpeg_filter::filters22::create_filter(spec).is_ok(),
            "{spec}"
        );
        assert!(
            rustmpeg_filter::filters22::create_stream_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(rustmpeg_filter::filters22::create_filter("nope").is_err());

    // 8-bit formats only: 10-bit input is rejected by every filter.
    let mut f = BitPlaneNoiseFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .unwrap_err(),
        -22
    );
    let mut f = AtaDenoiseFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .unwrap_err(),
        -22
    );
    let mut f = YadifFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .unwrap_err(),
        -22
    );
    let mut f = BBoxFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).unwrap_err(),
        -22
    );
    // blackframe rejects packed formats (not in its pix_fmts list).
    let mut f = BlackFrameFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 32, 24)).unwrap_err(),
        -22
    );
    // ... but accepts nv12 (chroma planes share plane 1).
    let mut f = BlackFrameFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_NV12, 32, 24)).is_ok());
    // yadif refuses frames smaller than 3x3.
    let mut f = YadifFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P, 2, 24))
            .unwrap_err(),
        -22
    );
    // option ranges
    assert_eq!(AtaDenoiseFilter::parse("s=4").err(), Some(-22));
    assert_eq!(AtaDenoiseFilter::parse("s=130").err(), Some(-22));
    assert_eq!(BitPlaneNoiseFilter::parse("bitplane=0").err(), Some(-22));
    assert_eq!(BitPlaneNoiseFilter::parse("bitplane=17").err(), Some(-22));
    assert_eq!(BlackFrameFilter::parse("amount=101").err(), Some(-22));
    assert_eq!(BlackFrameFilter::parse("threshold=256").err(), Some(-22));
    assert_eq!(YadifFilter::parse("mode=4").err(), Some(-22));
}
