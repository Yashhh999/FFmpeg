//! Oracle differential for the filters23 filters (cropdetect, fieldhint,
//! freezedetect, greyedge, il).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w75_filters23` from pinned
//! rawvideo inputs at 32x24, rate 1, every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo`, plus
//! hand-built streams: `f23_in_border_yuv420p_4f` (16x8 testsrc2 padded to
//! 32x24 with black borders) and `f23_in_freeze_yuv420p_8f` (testsrc2 frames
//! in the order 0 1 2 2 2 2 5 6, so frame 2 is frozen).
//!
//! Metadata expectations (`*.meta.hex`, hex-encoded UTF-8 text, one line per
//! input frame) come from the oracle's own `metadata=print` output:
//!
//! * `freezedetect`: `freeze_start freeze_duration freeze_end` or `-`;
//! * `cropdetect`: `x1 x2 y1 y2 w h x y limit` or `-`.
//!
//! All rawvideo comparisons are byte-exact.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters23::{
    CropDetectFilter, FieldHintFilter, FreezeDetectFilter, GreyEdgeFilter, IlFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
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
fixture!(in_yuv420p_6f, "f23_in_yuv420p_6f.hex");
fixture!(in_gbrp_6f, "f23_in_gbrp_6f.hex");
fixture!(in_rgb24_4f, "f23_in_rgb24_4f.hex");
fixture!(in_yuva420p_4f, "f23_in_yuva420p_4f.hex");
fixture!(in_gray_6f, "f23_in_gray_6f.hex");
fixture!(in_nv12_6f, "f23_in_nv12_6f.hex");
fixture!(in_yuv422p_6f, "f23_in_yuv422p_6f.hex");
fixture!(in_border_yuv420p_4f, "f23_in_border_yuv420p_4f.hex");
fixture!(in_freeze_yuv420p_8f, "f23_in_freeze_yuv420p_8f.hex");

// il outputs
fixture!(il_default_yuv420p, "f23_il_default_yuv420p.hex");
fixture!(il_mixed_yuv420p, "f23_il_mixed_yuv420p.hex");
fixture!(il_mixed2_yuv420p, "f23_il_mixed2_yuv420p.hex");
fixture!(il_luma_swap_yuv420p, "f23_il_luma_swap_yuv420p.hex");
fixture!(il_positional_yuv420p, "f23_il_positional_yuv420p.hex");
fixture!(il_yuva420p, "f23_il_yuva420p.hex");
fixture!(il_rgb24, "f23_il_rgb24.hex");
fixture!(il_gray, "f23_il_gray.hex");
fixture!(il_yuv422p, "f23_il_yuv422p.hex");

// freezedetect metadata
fixture!(fz_default_meta, "f23_fz_default.meta.hex");
fixture!(fz_d1_meta, "f23_fz_d1.meta.hex");
fixture!(fz_n0_d1_meta, "f23_fz_n0_d1.meta.hex");
fixture!(fz_n001_d1_meta, "f23_fz_n001_d1.meta.hex");
fixture!(fz_n0_testsrc_meta, "f23_fz_n0_testsrc.meta.hex");
fixture!(fz_positional_meta, "f23_fz_positional.meta.hex");

// cropdetect metadata
fixture!(cd_default_testsrc_meta, "f23_cd_default_testsrc.meta.hex");
fixture!(cd_round8_border_meta, "f23_cd_round8_border.meta.hex");
fixture!(cd_limit10_border_meta, "f23_cd_limit10_border.meta.hex");
fixture!(
    cd_skip0_reset2_round4_meta,
    "f23_cd_skip0_reset2_round4.meta.hex"
);
fixture!(cd_max_outliers2_meta, "f23_cd_max_outliers2.meta.hex");
fixture!(cd_mvedges_meta, "f23_cd_mvedges.meta.hex");
fixture!(cd_nv12_meta, "f23_cd_nv12.meta.hex");
fixture!(cd_rgb24_meta, "f23_cd_rgb24.meta.hex");
fixture!(cd_limit05_testsrc_meta, "f23_cd_limit05_testsrc.meta.hex");
fixture!(cd_round3_testsrc_meta, "f23_cd_round3_testsrc.meta.hex");

// fieldhint outputs
fixture!(fh_relative, "f23_fh_relative.hex");
fixture!(fh_pattern, "f23_fh_pattern.hex");
fixture!(fh_absolute, "f23_fh_absolute.hex");
fixture!(fh_default_mode, "f23_fh_default_mode.hex");
fixture!(fh_yuv422p, "f23_fh_yuv422p.hex");

// greyedge outputs
fixture!(ge_default_gbrp, "f23_ge_default_gbrp.hex");
fixture!(ge_d0_gbrp, "f23_ge_d0_gbrp.hex");
fixture!(ge_d0_s0_gbrp, "f23_ge_d0_s0_gbrp.hex");
fixture!(ge_d2_k3_s05_gbrp, "f23_ge_d2_k3_s05_gbrp.hex");
fixture!(ge_k0_gbrp, "f23_ge_k0_gbrp.hex");
fixture!(ge_d1_k2_s2_gbrp, "f23_ge_d1_k2_s2_gbrp.hex");
fixture!(ge_positional_gbrp, "f23_ge_positional_gbrp.hex");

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

/// Run 1:1 filters over the whole stream.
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
    for (i, mut fr) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run a filter and collect metadata lines (keys joined by spaces, `-` when
/// the key is absent).
fn run_meta<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    keys: &[&str],
) -> String {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut meta = String::new();
    for (i, mut fr) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        let vals: Vec<String> = keys
            .iter()
            .map(|k| {
                o.metadata
                    .as_ref()
                    .and_then(|m| m.get(k, None, 0))
                    .and_then(|e| e.value.clone())
                    .unwrap_or_else(|| "-".to_string())
            })
            .collect();
        meta.push_str(&vals.join(" "));
        meta.push('\n');
    }
    meta
}

// -------------------------------------------------------------------- il

#[test]
fn oracle_il() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            il_default_yuv420p(),
            "il default yuv420p",
        ),
        (
            "luma_mode=interleave:chroma_mode=deinterleave:luma_swap=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            il_mixed_yuv420p(),
            "il mixed yuv420p",
        ),
        (
            // short aliases of the case above
            "l=i:c=d:ls=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            il_mixed_yuv420p(),
            "il short aliases yuv420p",
        ),
        (
            "luma_mode=deinterleave:chroma_mode=interleave:chroma_swap=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            il_mixed2_yuv420p(),
            "il mixed2 yuv420p",
        ),
        (
            "luma_mode=interleave:luma_swap=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            il_luma_swap_yuv420p(),
            "il luma interleave swap yuv420p",
        ),
        (
            "1:2:0:0:1:0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            il_positional_yuv420p(),
            "il positional yuv420p",
        ),
        (
            "deinterleave:interleave:deinterleave:1:0:1",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p_4f(),
            il_yuva420p(),
            "il yuva420p",
        ),
        (
            "luma_mode=deinterleave:luma_swap=1",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            il_rgb24(),
            "il rgb24",
        ),
        (
            "luma_mode=interleave:luma_swap=1",
            AV_PIX_FMT_GRAY8,
            in_gray_6f(),
            il_gray(),
            "il gray",
        ),
        (
            "luma_mode=interleave:chroma_mode=interleave:chroma_swap=1",
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            il_yuv422p(),
            "il yuv422p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = IlFilter::parse(args).expect("parse il");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

// ---------------------------------------------------------- freezedetect

const FZ_KEYS: &[&str] = &[
    "lavfi.freezedetect.freeze_start",
    "lavfi.freezedetect.freeze_duration",
    "lavfi.freezedetect.freeze_end",
];

#[test]
fn oracle_freezedetect() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_freeze_yuv420p_8f(),
            fz_default_meta(),
            "freezedetect default",
        ),
        (
            "d=1s",
            AV_PIX_FMT_YUV420P,
            in_freeze_yuv420p_8f(),
            fz_d1_meta(),
            "freezedetect d=1s",
        ),
        (
            "n=0:d=1",
            AV_PIX_FMT_YUV420P,
            in_freeze_yuv420p_8f(),
            fz_n0_d1_meta(),
            "freezedetect n=0 d=1",
        ),
        (
            "d=1s:n=0.01",
            AV_PIX_FMT_YUV420P,
            in_freeze_yuv420p_8f(),
            fz_n001_d1_meta(),
            "freezedetect n=0.01",
        ),
        (
            "n=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            fz_n0_testsrc_meta(),
            "freezedetect n=0 testsrc2",
        ),
        (
            "0:1000000",
            AV_PIX_FMT_YUV420P,
            in_freeze_yuv420p_8f(),
            fz_positional_meta(),
            "freezedetect positional",
        ),
        (
            // alias spelling of n=0:d=1
            "noise=0:duration=1s",
            AV_PIX_FMT_YUV420P,
            in_freeze_yuv420p_8f(),
            fz_n0_d1_meta(),
            "freezedetect noise/duration aliases",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = FreezeDetectFilter::parse(args).expect("parse freezedetect");
        let got = run_meta(f.as_mut(), fmt, 32, 24, &raw, FZ_KEYS);
        assert_eq!(got, text(want), "{name}: metadata");
    }
}

// ------------------------------------------------------------ cropdetect

const CD_KEYS: &[&str] = &[
    "lavfi.cropdetect.x1",
    "lavfi.cropdetect.x2",
    "lavfi.cropdetect.y1",
    "lavfi.cropdetect.y2",
    "lavfi.cropdetect.w",
    "lavfi.cropdetect.h",
    "lavfi.cropdetect.x",
    "lavfi.cropdetect.y",
    "lavfi.cropdetect.limit",
];

#[test]
fn oracle_cropdetect() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_default_testsrc_meta(),
            "cropdetect default testsrc2",
        ),
        (
            "round=8",
            AV_PIX_FMT_YUV420P,
            in_border_yuv420p_4f(),
            cd_round8_border_meta(),
            "cropdetect round=8 border",
        ),
        (
            "limit=10",
            AV_PIX_FMT_YUV420P,
            in_border_yuv420p_4f(),
            cd_limit10_border_meta(),
            "cropdetect limit=10 border",
        ),
        (
            "skip=0:reset=2:round=4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_skip0_reset2_round4_meta(),
            "cropdetect skip=0 reset=2 round=4",
        ),
        (
            "max_outliers=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_max_outliers2_meta(),
            "cropdetect max_outliers=2",
        ),
        (
            "mode=mvedges",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_mvedges_meta(),
            "cropdetect mvedges (no motion vectors)",
        ),
        (
            "",
            AV_PIX_FMT_NV12,
            in_nv12_6f(),
            cd_nv12_meta(),
            "cropdetect nv12",
        ),
        (
            "skip=0",
            AV_PIX_FMT_RGB24,
            in_rgb24_4f(),
            cd_rgb24_meta(),
            "cropdetect rgb24",
        ),
        (
            "limit=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_limit05_testsrc_meta(),
            "cropdetect limit=0.5 (negative crop arithmetic)",
        ),
        (
            "round=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_round3_testsrc_meta(),
            "cropdetect round=3 (odd round doubles)",
        ),
        (
            // alias spelling of skip=0:reset=2:round=4
            "skip=0:reset_count=2:round=4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            cd_skip0_reset2_round4_meta(),
            "cropdetect reset_count alias",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = CropDetectFilter::parse(args).expect("parse cropdetect");
        let got = run_meta(f.as_mut(), fmt, 32, 24, &raw, CD_KEYS);
        assert_eq!(got, text(want), "{name}: metadata");
    }
}

// ------------------------------------------------------------- fieldhint

const HINT_RELATIVE: &str = "# relative hint file\n; second comment\n0,0 + =\n0,0 = t\n-1,1 t b\n1,-1 b t\n0,0\n-1,-1\n0,0 + =\n0,0\n";
const HINT_PATTERN: &str = "0,0\n1,-1 t\n";
const HINT_ABSOLUTE: &str = "0,0\n1,1\n2,2\n3,3\n4,4\n5,5\n";

fn hint_file(name: &str, content: &str) -> String {
    let dir = std::env::temp_dir().join("rustmpeg_f23_tests");
    std::fs::create_dir_all(&dir).expect("create hint dir");
    let path = dir.join(name);
    std::fs::write(&path, content).expect("write hint file");
    path.display().to_string().replace('\\', "/")
}

fn run_fieldhint(args: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let mut f = FieldHintFilter::parse(args).expect("parse fieldhint");
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut frames = frames_from_raw(fmt, w, h, raw);
    for (i, f) in frames.iter_mut().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
    }
    let out = run_stream(f.as_mut(), &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for o in &out {
        bytes.extend_from_slice(&frame_to_raw(o));
    }
    bytes
}

#[test]
fn oracle_fieldhint() {
    let rel = hint_file("relative.txt", HINT_RELATIVE);
    let pat = hint_file("pattern.txt", HINT_PATTERN);
    let abs = hint_file("absolute.txt", HINT_ABSOLUTE);
    for (args, fmt, raw, want, name) in [
        (
            format!("hint='{rel}':mode=relative"),
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            fh_relative(),
            "fieldhint relative",
        ),
        (
            format!("hint='{pat}':mode=pattern"),
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            fh_pattern(),
            "fieldhint pattern",
        ),
        (
            format!("hint='{abs}':mode=absolute"),
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            fh_absolute(),
            "fieldhint absolute",
        ),
        (
            format!("hint='{abs}'"),
            AV_PIX_FMT_YUV420P,
            in_yuv420p_6f(),
            fh_default_mode(),
            "fieldhint default mode",
        ),
        (
            format!("hint='{rel}':mode=relative"),
            AV_PIX_FMT_YUV422P,
            in_yuv422p_6f(),
            fh_yuv422p(),
            "fieldhint yuv422p",
        ),
    ] {
        eprintln!("case: {name}");
        let got = run_fieldhint(&args, fmt, 32, 24, &raw);
        assert_bytes_eq(&name, &got, &want);
    }
}

#[test]
fn fieldhint_rejects_bad_hint() {
    // absolute mode entry 5,5 is only valid from output frame 4 on.
    let bad = hint_file("bad.txt", "5,5\n");
    let mut f = FieldHintFilter::parse(&format!("hint='{bad}':mode=absolute")).unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();
    let frames = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_6f());
    let mut saw_err = false;
    for (i, mut fr) in frames.into_iter().enumerate() {
        fr.pts = i as i64;
        fr.time_base = link.time_base;
        if f.filter_frame(&link, fr).is_err() {
            saw_err = true;
            break;
        }
    }
    assert!(saw_err, "out-of-range absolute hint must be rejected");
}

// --------------------------------------------------------------- greyedge

#[test]
fn oracle_greyedge() {
    for (args, fmt, raw, want, name) in [
        (
            "",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_default_gbrp(),
            "greyedge default",
        ),
        (
            "difford=0",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_d0_gbrp(),
            "greyedge difford=0",
        ),
        (
            "difford=0:sigma=0",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_d0_s0_gbrp(),
            "greyedge difford=0 sigma=0",
        ),
        (
            "difford=2:minknorm=3:sigma=0.5",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_d2_k3_s05_gbrp(),
            "greyedge difford=2 minknorm=3 sigma=0.5",
        ),
        (
            "minknorm=0",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_k0_gbrp(),
            "greyedge minknorm=0",
        ),
        (
            "difford=1:minknorm=2:sigma=2",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_d1_k2_s2_gbrp(),
            "greyedge difford=1 minknorm=2 sigma=2",
        ),
        (
            "2:2:1",
            AV_PIX_FMT_GBRP,
            in_gbrp_6f(),
            ge_positional_gbrp(),
            "greyedge positional",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = GreyEdgeFilter::parse(args).expect("parse greyedge");
        let got = run_video(f.as_mut(), fmt, 32, 24, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

// -------------------------------------------------------- option handling

#[test]
fn filter_registration_and_rejections() {
    let hint = hint_file("registration.txt", HINT_ABSOLUTE);
    for spec in [
        "cropdetect=round=8",
        "freezedetect=d=1s",
        "greyedge=difford=2",
        "il=deinterleave",
        &format!("fieldhint=hint='{hint}'"),
    ] {
        assert!(
            rustmpeg_filter::filters23::create_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(
        rustmpeg_filter::filters23::create_stream_filter(&format!("fieldhint=hint='{hint}'"))
            .is_ok()
    );
    assert!(rustmpeg_filter::filters23::create_filter("nope").is_err());

    // 8-bit formats only: 10-bit input is rejected.
    let mut f = FreezeDetectFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .unwrap_err(),
        -22
    );
    let mut f = CropDetectFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .unwrap_err(),
        -22
    );
    // greyedge accepts gbrp only.
    let mut f = GreyEdgeFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .unwrap_err(),
        -22
    );
    // il / fieldhint reject palette formats.
    let mut f = IlFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_PAL8, 32, 24)).unwrap_err(),
        -22
    );
    let mut f = FieldHintFilter::parse(&format!("hint='{hint}'")).unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_PAL8, 32, 24)).unwrap_err(),
        -22
    );
    // fieldhint's plane copies are bytewise: any non-palette/hw/bitstream
    // format is accepted (16-bit included; only 8-bit is oracle-tested).
    for fmt in [
        AV_PIX_FMT_NV12,
        AV_PIX_FMT_RGBA,
        AV_PIX_FMT_GBRP,
        AV_PIX_FMT_YUV420P10LE,
    ] {
        let mut f = FieldHintFilter::parse(&format!("hint='{hint}'")).unwrap();
        assert!(
            f.configure(&link_for(fmt, 32, 24)).is_ok(),
            "fieldhint {fmt}"
        );
    }
    // fieldhint requires a hint file.
    assert_eq!(FieldHintFilter::parse("").err(), Some(-22));
    // ... and configure fails when the file cannot be opened.
    let mut f = FieldHintFilter::parse("hint=does/not/exist.txt").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .unwrap_err(),
        -22
    );
}
